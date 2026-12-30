"""Native skin color-match stage for video jobs (PR #123).

Step 5 of Eli's anti-drift long-video spec (2026-12-30):
per segment, nudge the skin palette statistics back
toward the character's anchor baseline -- the baseline
the skin-drift gate (PR #122) enrolled into the auditor
refs. Where the gate JUDGES drift, this stage CORRECTS
the cheap part of it: palette (CIELAB means) and contrast
spread (stds), via a Reinhard-style transfer restricted
to the skin mask, clamped so it stays a nudge. Texture
energy is not editable by a color transfer and the stage
does not pretend to fix it -- a segment too far gone is
the gate's re-roll, not this stage's repaint.

The stage mirrors the face swap (PR #120) in shape and
contract, because it sits in the same place: it hooks the
video finish paths AFTER the face swap (the swap repaints
face skin last before this stage harmonizes the whole
frame's skin), runs inside the job's finish thread, and
replaces the delivered file only after the matched output
verifies against the pre-match file (same dimensions,
frame count and duration within the polish stage's own
tolerances). A failed match leaves the pre-match file in
place and the job visibly marked; a match crash never
fails the video job. A job that names no character, or
whose character has no enrolled skin baseline, skips
cleanly ('skipped'); a missing auditor venv marks
'unavailable'. Already-delivered clips are never
reprocessed -- creation time only.

The match itself runs in a worker subprocess
(skin_match_worker.py) under the AUDITOR's venv python:
that venv carries opencv + numpy and the auditor's own
skin measurement, so the stage adds no new environment
and no downloads -- ffmpeg is the Studio's bundled one.
"""
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

from studio_face_swap import auditor_runtime
from studio_video_polish import (
    DURATION_TOLERANCE_S, FRAME_TOLERANCE, FRAME_TOLERANCE_ABS,
    probe)

WORKER = Path(__file__).resolve().with_name('skin_match_worker.py')


class MatchError(Exception):
    """A named skin-match failure; the pre-match file survives."""


def ffmpeg_path():
    """The Studio's bundled ffmpeg, or None when missing."""
    from studio import FFMPEG
    ffmpeg = Path(FFMPEG)
    return ffmpeg if ffmpeg.is_file() else None


def load_baseline(character, root):
    """The character's enrolled skin baseline (mean, std,
    count), or None -- refs enrolled before PR #122 carry
    none until build-refs is re-run for the character."""
    import studio_auditor
    return studio_auditor.load_skin_baseline(root, character)


def verify_match(source_info, matched_info):
    """The failure contract's gate, with the POLISH stage's
    tolerances: dimensions exactly equal (the match changes
    color, never geometry), frame count within tolerance,
    duration within tolerance. None on pass, else reason."""
    if (matched_info['width'] != source_info['width']
            or matched_info['height'] != source_info['height']):
        return 'matched dimensions differ from the source'
    expected = source_info['frames']
    tolerance = max(FRAME_TOLERANCE_ABS,
                    round(expected * FRAME_TOLERANCE))
    if abs(matched_info['frames'] - expected) > tolerance:
        return 'matched frame count %d differs from the source %d' % (
            matched_info['frames'], source_info['frames'])
    if (source_info['duration'] is not None
            and matched_info['duration'] is not None
            and abs(matched_info['duration'] - source_info['duration'])
            > DURATION_TOLERANCE_S):
        return 'matched duration drifted from the source'
    return None


def _run(command, stage):
    done = subprocess.run(
        [str(part) for part in command], capture_output=True,
        text=True, timeout=7200,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if done.returncode != 0:
        tail = (done.stderr or done.stdout or '').strip()[-500:]
        raise MatchError('%s failed (exit %d): %s'
                         % (stage, done.returncode, tail))
    return done


def match_video(source, character, baseline, ffmpeg=None,
                python=None, guard=None, probe_fn=probe,
                run=_run):
    """Run the match on `source` and, on verified success,
    replace it in place. Returns the row['skin_match']
    stamp. Raises MatchError on any failure; the source is
    untouched in that case. Frames with no measurable skin
    pass through unmodified -- the verify gate's frame
    count is what proves the worker passed them instead of
    dropping them."""
    if ffmpeg is None:
        raise MatchError('ffmpeg is not resolved')
    if python is None:
        raise MatchError('skin-match worker python is not resolved')
    mean, std, count = baseline
    source = Path(source)
    info = probe_fn(source, ffmpeg)
    work = source.parent / ('skinmatch-work-' + uuid.uuid4().hex[:12])
    frames = work / 'frames'
    matched = work / 'matched'
    try:
        frames.mkdir(parents=True)
        matched.mkdir(parents=True)
        if guard:
            guard('extract')
        run([ffmpeg, '-y', '-v', 'error', '-i', source,
             '-frames:v', info['frames'], frames / '%06d.png'],
            'frame extraction')
        extracted = len(list(frames.glob('*.png')))
        if extracted != info['frames']:
            raise MatchError('extracted %d frames, source has %d'
                             % (extracted, info['frames']))
        baseline_json = work / 'baseline.json'
        baseline_json.write_text(json.dumps(dict(
            mean=[float(v) for v in mean],
            std=[float(v) for v in std])), encoding='utf-8')
        report_path = work / 'report.json'
        if guard:
            guard('match')
        run([python, WORKER, '--baseline', baseline_json,
             '--frames', frames, '--out', matched,
             '--report', report_path], 'skin match')
        try:
            report = json.loads(
                report_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            raise MatchError('skin-match worker wrote no report')
        produced = len(list(matched.glob('*.png')))
        if produced != extracted:
            raise MatchError('worker produced %d of %d frames'
                             % (produced, extracted))
        if guard:
            guard('assemble')
        out = work / 'matched.mp4'
        run([ffmpeg, '-y', '-v', 'error',
             '-framerate', '%g' % info['fps'],
             '-i', matched / '%06d.png', '-i', source,
             '-map', '0:v', '-map', '1:a?', '-c:v', 'libx264',
             '-pix_fmt', 'yuv420p', '-crf', '17', '-c:a', 'aac',
             '-b:a', '192k', '-shortest', out], 'assembly')
        out_info = probe_fn(out, ffmpeg)
        reason = verify_match(info, out_info)
        if reason:
            raise MatchError('verification failed: ' + reason)
        os.replace(out, source)
        return dict(status='matched', character=character,
                    baseline_refs=count, frames=info['frames'],
                    frames_matched=report.get('matched'))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def match_stamp_for(source, character=None, **kwargs):
    """The finish paths' seam: never raises. Returns the
    row['skin_match'] stamp -- 'matched', 'skipped' (no
    character named, or no skin baseline enrolled), 
    'unavailable' (ffmpeg or the auditor venv missing), or
    'failed' with the reason (pre-match file delivered)."""
    if not character:
        return dict(status='skipped',
                    reason='job names no character')
    ffmpeg = kwargs.get('ffmpeg', ffmpeg_path())
    if ffmpeg is None:
        return dict(status='unavailable',
                    reason='the Studio ffmpeg is not installed')
    python = kwargs.get('python')
    root = kwargs.get('auditor_root')
    if python is None or root is None:
        python, root = auditor_runtime()
    if python is None:
        return dict(
            status='unavailable',
            reason='auditor venv is not installed (the '
                   'skin-match worker runs in it)')
    baseline = kwargs.get('baseline')
    if baseline is None:
        baseline = load_baseline(character, root)
    if baseline is None:
        return dict(status='skipped',
                    reason='no skin baseline enrolled for %s '
                           '(re-run build-refs)' % character)
    try:
        return match_video(source, character, baseline,
                           ffmpeg=ffmpeg, python=python,
                           guard=kwargs.get('guard'),
                           probe_fn=kwargs.get('probe_fn', probe),
                           run=kwargs.get('run', _run))
    except MatchError as exc:
        return dict(status='failed', reason=str(exc))
    except Exception as exc:  # the seam never raises
        return dict(status='failed',
                    reason='%s: %s' % (type(exc).__name__, exc))
