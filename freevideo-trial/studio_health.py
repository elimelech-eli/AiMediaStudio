"""Deep health (PR #79, audit 4.1): the checks /api/health cannot make.

/api/health is liveness-only by design -- it answers for the Electron
launcher and must not fail on fresh-install gaps. This module is the
other question, asked locally and on demand: is the Studio actually
whole? Each check is individually fail-soft (it reports its own
failure as data, with the underlying error text, and never raises),
so one broken corner cannot blank the whole report:

 (a) pinned generation-stack versions: the installed distributions
     (transformers / tokenizers / diffusers / torch) against the
     pins the unified constraints file declares -- catches pin
     drift (PR #64's class) before a job dies inside a tokenizer.
 (b) torch flavor per provisioned venv: torch.version.cuda non-null,
     probed by running that venv's own interpreter -- catches
     flavor-blind installs (PR #62/#78's class) as a standing probe,
     reusing the installer's own criterion.
 (c) catalog truth: every model the registry marks installed has
     its declared files present at declared sizes -- Models
     .verify_installation(), the voice-base-06 check, standing.
 (d) the download worker script exists (Downloads PR: downloads are
     never run in-process; a missing worker must be named here, not
     discovered at the first download).
 (e) free disk on the data volume.
 (f) the EFFECTIVE global DiT mode (PR #83): the mode a model-less
     Qwen job would execute under right now -- env STUDIO_IMAGE_DIT
     > the pack's dit-choice.json toggle > 'turbo', resolved by the
     engine's own dit_choice. A stale toggle sat on 'base' for two
     days while job records said nothing; this line makes the
     standing default visible at a glance. (/api/settings also
     exposes the toggle via Models.image_dit(); the health line is
     the deploy canary's surface and resolves the ENGINE's
     precedence, which is the one generation actually obeys.)

deep_health() assembles the report from a roots dict so tests drive
it against fixtures:
  models       a studio_models.Models instance (or None)
  models_root  the models root Path (disk + worker checks anchor here
               when no instance is given)
  data_root    Path whose volume's free disk is reported
  venvs        {name: python executable Path} to flavor-probe
  constraints  Path of the pins file (default: the unified
               constraints beside this module)
  pack_dir     the installed image pack directory (the DiT-mode
               check resolves the pack's dit-choice.json there)
"""
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STACK = ('transformers', 'tokenizers', 'diffusers', 'torch')
# The pins live split across the provisioning files (PR #64 set
# them in several places at once): the runtime extras in
# pyproject.toml (transformers), the unified constraints
# (tokenizers, torch), and the windows-portable constraints
# (diffusers -- the vendored tree's pin). First source to name a
# package wins; the report says which file each pin came from.
DEFAULT_PIN_SOURCES = (ROOT / 'FreeVideo' / 'pyproject.toml',
                       ROOT / 'FreeVideo' / 'constraints' / 'unified.txt',
                       ROOT / 'FreeVideo' / 'constraints'
                       / 'windows-portable.txt')
PROBE_TIMEOUT = 60


def _check(status, **fields):
    row = dict(status=status)
    row.update(fields)
    return row


def pinned_stack(constraints=None):
    """(a) Installed vs pinned versions for the generation stack.
    Versions come from distribution metadata -- no heavy import is
    performed for a health question. A package that is not installed
    in this interpreter reports 'unavailable', not a failure of the
    check itself; a version that disagrees with the pin is a fail
    WITH both values named."""
    pins = {}
    sources = (Path(constraints),) if constraints else DEFAULT_PIN_SOURCES
    for path in sources:
        try:
            text = path.read_text(encoding='utf-8')
        except OSError as exc:
            return _check('fail', error='pins file unreadable: %s: %s'
                          % (path, exc), packages={})
        for match in re.finditer(r'([A-Za-z0-9_.-]+)==([^\s;",\]]+)', text):
            name = match.group(1).lower()
            if name in STACK and name not in pins:
                pins[name] = match.group(2)
                pins[name + '@source'] = path.name
    packages = {}
    drift = []
    for name in STACK:
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        except Exception as exc:  # metadata itself is broken: say so
            installed = None
            packages[name] = dict(pinned=pins.get(name), installed=None,
                                  error='%s: %s' % (type(exc).__name__, exc))
            drift.append(name)
            continue
        packages[name] = dict(pinned=pins.get(name), installed=installed,
                              pin_source=pins.get(name + '@source'))
        if installed is not None and pins.get(name) \
                and installed != pins[name]:
            drift.append(name)
    if drift:
        return _check('fail', packages=packages,
                      error='version drift vs the pinned stack: %s'
                      % ', '.join('%s installed=%s pinned=%s'
                                  % (n, packages[n]['installed'],
                                     packages[n]['pinned'])
                                  for n in drift))
    return _check('ok', packages=packages)


def venv_torch_flavor(name, python):
    """(b) One venv's torch flavor, probed with its own interpreter:
    the value of torch.version.cuda, or the reason there is none.
    Missing interpreter = 'unavailable' (the venv is not provisioned
    here); an interpreter that cannot import torch, or whose torch
    is a CPU build, = 'fail' with the probe's own words."""
    python = Path(python)
    if not python.is_file():
        return _check('unavailable', venv=name, python=str(python),
                      error='interpreter not present; venv not provisioned')
    try:
        result = subprocess.run(
            [str(python), '-c',
             'import torch; print(torch.__version__); '
             'print(torch.version.cuda)'],
            capture_output=True, text=True, timeout=PROBE_TIMEOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.SubprocessError) as exc:
        return _check('fail', venv=name, python=str(python),
                      error='probe could not run: %s: %s'
                      % (type(exc).__name__, exc))
    lines = [line.strip() for line in (result.stdout or '').splitlines()
             if line.strip()]
    if result.returncode != 0 or len(lines) < 2:
        tail = (result.stderr or '').strip()[-500:]
        return _check('fail', venv=name, python=str(python),
                      error='torch probe failed (exit %s): %s'
                      % (result.returncode, tail or 'no output'))
    version, cuda = lines[0], lines[1]
    if cuda in ('None', ''):
        return _check('fail', venv=name, python=str(python),
                      torch=version, cuda=None,
                      error='torch %s is a CPU-only build '
                            '(torch.version.cuda is None)' % version)
    return _check('ok', venv=name, python=str(python),
                  torch=version, cuda=cuda)


def venv_flavors(venvs):
    rows = {}
    for name, python in (venvs or {}).items():
        try:
            rows[name] = venv_torch_flavor(name, python)
        except Exception as exc:  # fail-soft, per venv, always
            rows[name] = _check('fail', venv=name, python=str(python),
                                error='%s: %s' % (type(exc).__name__, exc))
    failed = [n for n, r in rows.items() if r['status'] == 'fail']
    if failed:
        return _check('fail', venvs=rows,
                      error='torch flavor probe failed for: %s'
                      % ', '.join(failed))
    return _check('ok', venvs=rows)


def catalog_files(models):
    """(c) The registry's installed claims vs the disk, via Models
    .verify_installation() -- the install-time self-check, standing."""
    if models is None:
        return _check('unavailable', error='no model registry in this process')
    try:
        problems = models.verify_installation()
    except Exception as exc:
        return _check('fail', error='catalog check could not run: %s: %s'
                      % (type(exc).__name__, exc))
    if problems:
        return _check('fail', problems=list(problems),
                      error='%d installed-catalog problem(s)' % len(problems))
    return _check('ok', problems=[])


def worker_script():
    """(d) The detached download worker must exist on disk."""
    try:
        import studio_downloads
        script = studio_downloads.worker_script()
    except Exception as exc:
        return _check('fail', error='worker lookup failed: %s: %s'
                      % (type(exc).__name__, exc))
    if script.is_file():
        return _check('ok', script=str(script))
    return _check('fail', script=str(script),
                  error='Download worker is not installed (%s is '
                        'missing) -- run Update-Studio.ps1 / the '
                        'Studio installer first' % script)


def disk_free(data_root):
    """(e) Free bytes on the data volume."""
    try:
        usage = shutil.disk_usage(str(data_root))
    except OSError as exc:
        return _check('fail', error='disk probe failed: %s: %s'
                      % (type(exc).__name__, exc))
    return _check('ok', path=str(data_root), free_bytes=usage.free,
                  total_bytes=usage.total)


def dit_global_mode(pack_dir):
    """(f) The effective global DiT mode, resolved by the engine's
    own dit_choice with no explicit mode (env > pack toggle file >
    'turbo') -- the mode every model-less Qwen job executes under.
    Read-only: nothing is written, no weights are touched. 'ok'
    when the resolution yields a real mode; a pack directory that
    is not there, or a resolved value that is not a mode at all
    (a garbage env override sails through dit_mode unchecked and
    only dies inside dit_path at job start), is a named fail."""
    if pack_dir is None:
        return _check('unavailable',
                      error='no image pack directory in this process')
    pack_dir = Path(pack_dir)
    if not pack_dir.is_dir():
        return _check('fail', pack=str(pack_dir),
                      error='image pack directory is missing: %s'
                            % pack_dir)
    try:
        from freevideo_engine.image_gen.dit_choice import dit_mode
        mode = dit_mode(pack_dir)
    except Exception as exc:
        return _check('fail', pack=str(pack_dir),
                      error='DiT mode resolution failed: %s: %s'
                            % (type(exc).__name__, exc))
    env = os.environ.get('STUDIO_IMAGE_DIT', '').strip().lower()
    toggle = None
    try:
        saved = json.loads((pack_dir / 'dit-choice.json')
                           .read_text(encoding='utf-8'))
        if isinstance(saved, dict):
            toggle = saved.get('mode')
    except (OSError, ValueError):
        toggle = None
    source = 'env' if env else ('toggle' if toggle else 'default')
    if mode not in ('turbo', 'base'):
        return _check('fail', pack=str(pack_dir), mode=mode,
                      source=source, env_override=env or None,
                      toggle=toggle,
                      error='effective DiT mode %r is not a valid '
                            'mode (source: %s); the engine would '
                            'refuse it at job start' % (mode, source))
    return _check('ok', pack=str(pack_dir), mode=mode, source=source,
                  env_override=env or None, toggle=toggle)


def deep_health(roots):
    """Assemble the report. Never raises: every check is guarded,
    and the assembly itself degrades to a named failure."""
    roots = roots or {}
    checks = {}
    for key, fn in (('pinned_stack', lambda: pinned_stack(
                        roots.get('constraints'))),
                    ('venv_torch', lambda: venv_flavors(
                        roots.get('venvs'))),
                    ('catalog_files', lambda: catalog_files(
                        roots.get('models'))),
                    ('download_worker', worker_script),
                    ('disk', lambda: disk_free(
                        roots.get('data_root') or Path.cwd())),
                    ('dit_global_mode', lambda: dit_global_mode(
                        roots.get('pack_dir')))):
        try:
            checks[key] = fn()
        except Exception as exc:  # a check must never blank the report
            checks[key] = _check('fail', error='%s: %s'
                                 % (type(exc).__name__, exc))
    failed = [k for k, r in checks.items() if r.get('status') == 'fail']
    return dict(ok=not failed, checks=checks,
                failed=failed or None)
