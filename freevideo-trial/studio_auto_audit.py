"""Automatic auditor pass when an image job completes.

PR #52 installed the PC identity/anatomy auditor (studio_auditor) and
PR #53 made a *running* audit visible (AUD heartbeat rows), but nothing
ever fired one: per-shot verdicts still needed an agent or a runner to
invoke the auditor by hand after every generation. This module is the
missing wire. When an image job reaches its terminal completed state,
the Studio itself runs the auditor on that job's single output image
and attaches the verdict to the job record as ``row['audit']``:

    status          "ok" | "audit_failed"
    verdict         PASS | FLAG | FAIL (absent when audit_failed)
    character       the character the audit ran as, or None
    mode            "identity" when refs are enrolled for the
                    character, else "unverified" -- in unverified mode
                    the anatomy pass still runs in full, identity
                    scores come back None and the verdict can never
                    be a clean PASS on the identity axis; no identity
                    score is ever fabricated
    identity_score  float | None    best face cosine vs the refs
    faces           int | None      detected face count
    persons         int | None      detected person count
    limbs           {arms, legs}    pose-accounted limb counts
    hands           [{finger_count_extended}] per detected hand
    flags           [str]           the auditor's anomaly flags
    semantic        dict            only when the auditor's ledger
                                    entry carries one (PR 3): the
                                    VLM semantic stage's section
                                    ({status, model, answers,
                                    mismatches, ...}) merged beside
                                    the geometry verdict, unchanged
    summary         {total, PASS, FLAG, FAIL} from the auditor ledger
    ledger          str             path of the auditor's ledger file
    error           str             only when status is audit_failed

Contracts, mirroring studio_media / studio_library completion hooks:
- NEVER raises and NEVER fails or blocks the generation job. The job
  is already completed before this runs (studio.py fires it on a
  daemon thread after the completion write); any failure -- auditor
  missing, venv broken, timeout, undecodable ledger -- lands on the
  job as status "audit_failed" with the error, and that is all.
- The auditor runs as a subprocess through its own CLI, exactly as
  the on-PC runners and the installer hook invoke it: the CLI
  re-execs into the auditor venv when the backend's env lacks the
  heavy detectors, and its activity registration is what makes the
  run appear as an AUD row (PR #53) while it works.
- Character selection: the job's registered character wins -- row or
  settings identity_profile / character_profile / character, else the
  first character named in the job's character_snapshot. When none
  can be determined the audit still runs, as UNVERIFIED_CHARACTER:
  a name that is never enrolled, so load_refs finds nothing and
  identity stays unscored rather than skipped or invented.
- CPU only. No GPU, no generation, no model downloads at runtime
  (the auditor's models were pinned and installed by PR #52).

Disable with the environment variable STUDIO_AUTO_AUDIT=off
(or 0/false/no), mirroring STUDIO_AUDIT_GATE / STUDIO_LIBRARY.
"""
import json, os, shutil, subprocess, sys
from pathlib import Path

# Placeholder character for jobs that name none: deliberately never
# enrolled in the auditor refs, so identity is reported unverified.
UNVERIFIED_CHARACTER = 'unverified'

# One image, but the auditor loads its full detector stack per run;
# the bound is generous so a slow cold start is not read as a hang.
DEFAULT_TIMEOUT = 900.0


def auto_audit_enabled():
    """Master switch: STUDIO_AUTO_AUDIT env, default on."""
    value = os.environ.get('STUDIO_AUTO_AUDIT', 'on').strip().lower()
    return value not in ('off', '0', 'false', 'no')


def job_character(row):
    """The character a job meant to depict, or None.

    Same precedence the Library indexer uses for its character tag,
    plus the job's character snapshot (image jobs carry one).
    """
    settings = row.get('settings') or {}
    for value in (row.get('identity_profile'),
                  settings.get('identity_profile'),
                  settings.get('character_profile'),
                  settings.get('character')):
        if isinstance(value, str) and value.strip():
            return value.strip()
    snapshot = settings.get('character_snapshot') or {}
    characters = snapshot.get('characters') or []
    if characters and isinstance(characters[0], dict):
        name = characters[0].get('name')
        if isinstance(name, str) and name.strip():
            return name.strip()
    return None


def _auditor_script():
    return Path(__file__).resolve().with_name('studio_auditor.py')


def _default_root():
    try:
        from studio_auditor import default_root
        return default_root()
    except Exception:
        return None


def audit_completed_image(row, image_path, folder=None, root=None,
                          runner=subprocess.run, python=None,
                          timeout=DEFAULT_TIMEOUT, enabled=None):
    """Run the auditor on one completed image job's output.

    Sets row['audit'] and returns the row. Never raises: every
    failure mode is recorded on the row as an audit_failed entry so
    the generation job that produced the image is untouched.
    """
    if enabled is None:
        enabled = auto_audit_enabled()
    if not enabled:
        return row
    try:
        if row.get('status') != 'completed':
            return row
        image_path = Path(image_path)
        if not image_path.is_file():
            row['audit'] = {'status': 'audit_failed',
                            'error': 'output image not found: %s'
                                     % image_path}
            return row
        root = Path(root) if root is not None else _default_root()
        character = job_character(row)
        run_as = character or UNVERIFIED_CHARACTER
        # The auditor CLI audits a folder; stage this job's single
        # output into its own folder under the job folder so the run
        # (and its AUD activity row) covers exactly this image.
        if folder is not None:
            stage = Path(folder) / 'auto-audit'
        else:
            stage = image_path.parent / ('auto-audit-' + image_path.stem)
        stage.mkdir(parents=True, exist_ok=True)
        staged = stage / image_path.name
        if staged.resolve() != image_path.resolve():
            shutil.copyfile(image_path, staged)
        ledger_path = stage / 'ledger.json'
        command = [python or sys.executable, str(_auditor_script()),
                   str(stage), '--character', run_as,
                   '--out', str(ledger_path)]
        if root is not None:
            command += ['--root', str(root)]
        result = runner(command, capture_output=True, text=True,
                        timeout=timeout)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or '').strip()
            raise RuntimeError('auditor exited %d: %s'
                               % (result.returncode, detail[-400:]))
        ledger = json.loads(ledger_path.read_text(encoding='utf-8'))
        entries = ledger.get('entries') or []
        entry = next((e for e in entries
                      if e.get('file') == image_path.name), None)
        if entry is None and entries:
            entry = entries[0]
        if entry is None:
            raise RuntimeError('auditor ledger has no entry for %s'
                               % image_path.name)
        refs = ledger.get('references') or 0
        row['audit'] = {
            'status': 'ok',
            'verdict': entry.get('verdict'),
            'character': character,
            'mode': 'identity' if (character and refs) else 'unverified',
            'identity_score': entry.get('identity_score'),
            'faces': entry.get('face_count'),
            'persons': entry.get('person_count'),
            'limbs': entry.get('limbs'),
            'hands': entry.get('hands'),
            'flags': entry.get('flags') or [],
            'summary': ledger.get('summary'),
            'ledger': str(ledger_path),
        }
        # PR 3: the auditor's semantic section rides along when the
        # ledger entry carries one -- additive only, so pre-PR-3
        # ledgers (and a disabled stage) keep the row's exact shape.
        if entry.get('semantic') is not None:
            row['audit']['semantic'] = entry['semantic']
    except Exception as exc:
        row['audit'] = {'status': 'audit_failed',
                        'error': str(exc)[:500]}
    return row
