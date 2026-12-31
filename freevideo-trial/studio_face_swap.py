"""Native face-swap stage for video jobs (PR #120).

Step 5 of the house video pipeline (Eli's codification,
2026-12-29): H3 generate -> native sound -> polish ->
locked-voice VO -> face swap. H3 faces drift toward generic
in motion; the proven rescue (Eli, on the Vexia and Maya
clips: "Holy shit, it worked!! Thats our Vexia!!") is a
post-generation swap: insightface inswapper_128, source
identity = the averaged face embeddings of the character's
enrolled auditor refs, applied per frame to the largest
detected face, audio untouched.

The stage mirrors the video polish (PR #108) in shape and
contract, because it sits in the same place: it hooks the
video finish paths AFTER polish, runs inside the job's
finish thread, and replaces the delivered file only after
the swapped output verifies against the pre-swap file
(decodable, same dimensions, frame count and duration
within the polish stage's own tolerances -- one definition
of "same shape" across both stages). A failed swap leaves
the pre-swap file in place and the job visibly marked; a
swap crash never fails the video job. A job that names no
character, or whose character has too few enrolled refs,
skips the stage cleanly ('skipped'); missing tools or a
missing auditor venv mark 'unavailable'. Already-delivered
clips are never reprocessed -- the stage runs at creation
time only.

The swap itself runs in a worker subprocess
(face_swap_worker.py) under the AUDITOR's venv python: that
venv already carries insightface + onnxruntime and the
buffalo_l detection/recognition models the refs were built
with, so the stage adds no new environment. v1 rescues the
job's PRIMARY character (the auditor's own job_character
resolution) -- the shape Eli proved on solo clips.
Multi-character per-face assignment is a named follow-up,
not v1: matching drifted faces to sources by cosine is
weakest exactly where drift is worst.

Tools: inswapper_128.onnx has NO official public
distribution (deepinsight's Hugging Face repo is gated).
The manifest pin was measured 2026-12-30 from two
independent community mirrors (ezioruan/inswapper_128.onnx
and the ReActor dataset repo), which served byte-identical
files: 554,253,681 bytes, sha256 e4a3f08c...16af.
ensure_tools runs at install/update time and in the deploy
canary only -- never from a job.
"""
import hashlib
import json
import math
import os
import shutil
import subprocess
import uuid
from pathlib import Path

from studio_video_polish import (
    DURATION_TOLERANCE_S, FRAME_TOLERANCE, FRAME_TOLERANCE_ABS,
    PolishError, _default_download, probe, thermal_guard)

MODEL = dict(
    id='inswapper-128',
    file='inswapper_128.onnx',
    url='https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx',
    bytes=554253681,
    sha256='e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af')
MODEL_NAME = 'inswapper_128'
# The proven recipe's floor: the source identity is an
# average over the character's enrolled refs, and an
# average of one or two faces is not the recipe. House
# enrollments run 4-6 refs per girl.
MIN_REFS = 3
WORKER = Path(__file__).resolve().with_name('face_swap_worker.py')


class SwapError(Exception):
    """A named face-swap failure; the pre-swap file survives."""


def tools_root():
    from studio_config import paths
    return Path(paths().runtime_root) / 'face-swap'


def tool_paths():
    """The resolved tool locations, or None when missing."""
    model = tools_root() / MODEL['file']
    from studio import FFMPEG
    ffmpeg = Path(FFMPEG)
    if not (model.is_file() and ffmpeg.is_file()):
        return None
    return dict(model=model, ffmpeg=ffmpeg)


def ensure_tools(download=None):
    """Install the pinned model file, verified by size +
    SHA-256. Called at install/update time and by the deploy
    canary -- never from a job. The transport is the polish
    stage's own default (urllib, with the Windows curl retry
    on certificate failure); a caller may supply its own
    download(url, dest)."""
    if download is None:
        download = _default_download
    target = tools_root() / MODEL['file']
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        staged = target.with_suffix('.part')
        try:
            download(MODEL['url'], str(staged))
        except PolishError as exc:
            raise SwapError(str(exc))
        data = staged.read_bytes()
        if (len(data) != MODEL['bytes']
                or hashlib.sha256(data).hexdigest().lower()
                != str(MODEL['sha256']).lower()):
            staged.unlink(missing_ok=True)
            raise SwapError('face-swap model failed verification: '
                            + MODEL['id'])
        os.replace(staged, target)
    return tool_paths()


def auditor_runtime():
    """(venv_python, auditor_root) for the swap worker, or
    (None, root) when the auditor venv is not installed. The
    worker runs in the auditor's own venv: insightface,
    onnxruntime and the buffalo_l models live there."""
    import studio_auditor
    root = studio_auditor.default_root()
    python = studio_auditor.venv_python(root)
    if not python.is_file():
        return None, root
    return python, root


def load_vectors(character, root):
    """The character's enrolled ref embeddings, or None."""
    import studio_auditor
    refs = studio_auditor.load_refs(root, character)
    if refs is None:
        return None
    return refs[0]


def average_embedding(vectors):
    """The recipe's source identity: the component-wise mean
    of the ref embeddings, renormalized to unit length.
    Returns None when the mean has no direction (degenerate
    refs) -- the caller treats that as no usable source."""
    if not vectors:
        return None
    dims = len(vectors[0])
    mean = [0.0] * dims
    for vector in vectors:
        if len(vector) != dims:
            return None
        for index, value in enumerate(vector):
            mean[index] += float(value)
    mean = [value / len(vectors) for value in mean]
    norm = math.sqrt(sum(value * value for value in mean))
    if norm == 0:
        return None
    return [value / norm for value in mean]


def verify_swap(source_info, swapped_info):
    """The failure contract's gate, with the POLISH stage's
    tolerances (one definition of 'same shape'): dimensions
    exactly equal (the swap changes faces, never geometry),
    frame count within tolerance of the source's, duration
    within tolerance. Returns None on pass, else the reason."""
    if (swapped_info['width'] != source_info['width']
            or swapped_info['height'] != source_info['height']):
        return 'swapped dimensions differ from the source'
    expected = source_info['frames']
    tolerance = max(FRAME_TOLERANCE_ABS,
                    round(expected * FRAME_TOLERANCE))
    if abs(swapped_info['frames'] - expected) > tolerance:
        return 'swapped frame count %d differs from the source %d' % (
            swapped_info['frames'], source_info['frames'])
    if (source_info['duration'] is not None
            and swapped_info['duration'] is not None
            and abs(swapped_info['duration'] - source_info['duration'])
            > DURATION_TOLERANCE_S):
        return 'swapped duration drifted from the source'
    return None


def _run(command, stage):
    done = subprocess.run(
        [str(part) for part in command], capture_output=True,
        text=True, timeout=7200,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if done.returncode != 0:
        tail = (done.stderr or done.stdout or '').strip()[-500:]
        raise SwapError('%s failed (exit %d): %s'
                        % (stage, done.returncode, tail))
    return done


def swap_video(source, character, vectors, tools=None,
               python=None, auditor_root=None, guard=None,
               probe_fn=probe, run=_run):
    """Run the swap on `source` and, on verified success,
    replace it in place. Returns the row['face_swap'] stamp.
    Raises SwapError on any failure; the source is untouched
    in that case. Frames with no detected face pass through
    unswapped -- the verify gate's frame count is what proves
    the worker passed them instead of dropping them."""
    tools = tools if tools is not None else tool_paths()
    if tools is None:
        raise SwapError('face-swap tools are not installed')
    if python is None:
        raise SwapError('face-swap worker python is not resolved')
    embedding = average_embedding(vectors)
    if embedding is None:
        raise SwapError('refs for %s carry no usable embedding'
                        % character)
    source = Path(source)
    ffmpeg = tools['ffmpeg']
    info = probe_fn(source, ffmpeg)
    work = source.parent / ('faceswap-work-' + uuid.uuid4().hex[:12])
    frames = work / 'frames'
    swapped = work / 'swapped'
    try:
        frames.mkdir(parents=True)
        swapped.mkdir(parents=True)
        if guard:
            guard('extract')
        run([ffmpeg, '-y', '-v', 'error', '-i', source,
             '-frames:v', info['frames'], frames / '%06d.png'],
            'frame extraction')
        extracted = len(list(frames.glob('*.png')))
        if extracted != info['frames']:
            raise SwapError('extracted %d frames, source has %d'
                            % (extracted, info['frames']))
        source_json = work / 'source.json'
        source_json.write_text(json.dumps(dict(
            character=character, sources=len(vectors),
            embedding=embedding)), encoding='utf-8')
        report_path = work / 'report.json'
        if guard:
            guard('swap')
        run([python, WORKER, '--model', tools['model'],
             '--auditor-root', auditor_root,
             '--source', source_json,
             '--frames', frames, '--out', swapped,
             '--report', report_path], 'face swap')
        try:
            report = json.loads(
                report_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            raise SwapError('face-swap worker wrote no report')
        produced = len(list(swapped.glob('*.png')))
        if produced != extracted:
            raise SwapError('worker produced %d of %d frames'
                            % (produced, extracted))
        if guard:
            guard('assemble')
        out = work / 'swapped.mp4'
        run([ffmpeg, '-y', '-v', 'error',
             '-framerate', '%g' % info['fps'],
             '-i', swapped / '%06d.png', '-i', source,
             '-map', '0:v', '-map', '1:a?', '-c:v', 'libx264',
             '-pix_fmt', 'yuv420p', '-crf', '17', '-c:a', 'aac',
             '-b:a', '192k', '-shortest', out], 'assembly')
        out_info = probe_fn(out, ffmpeg)
        reason = verify_swap(info, out_info)
        if reason:
            raise SwapError('verification failed: ' + reason)
        os.replace(out, source)
        stamp = dict(status='swapped', character=character,
                     model=MODEL_NAME, sources=len(vectors),
                     provider=report.get('provider'),
                     frames=info['frames'],
                     frames_swapped=report.get('swapped'))
        # A degraded swap is a valid swap, but it is never a
        # QUIET one (PR #132): when the worker reports its
        # CUDA session fell back, the stamp names the
        # degradation (and the seam logs it at error level),
        # so a CPU-speed proof can never again pass as a
        # GPU success by nobody noticing the provider field.
        if report.get('fallback'):
            stamp['degraded'] = report['fallback']
            if report.get('preload') not in (None, 'ok'):
                stamp['ort_preload'] = report['preload']
        # PR #133: the worker's stage split and the
        # detector's own provider ride the stamp, so the
        # next speed fix is chosen from the record of a
        # real swap, not from another assumption about
        # where the seconds live.
        if report.get('timings'):
            stamp['timings'] = report['timings']
        if report.get('detector_provider'):
            stamp['detector_provider'] = \
                report['detector_provider']
        if report.get('swap_modes'):
            stamp['swap_modes'] = report['swap_modes']
        return stamp
    finally:
        shutil.rmtree(work, ignore_errors=True)


def swap_stamp_for(source, character=None, **kwargs):
    """The finish paths' seam: never raises. Returns the
    row['face_swap'] stamp -- 'swapped', 'skipped' (no
    character named, or too few refs enrolled: the stage
    does not apply), 'unavailable' (tools or the auditor
    venv not installed), or 'failed' with the reason (the
    pre-swap file is delivered untouched)."""
    if not character:
        return dict(status='skipped',
                    reason='job names no character')
    tools = kwargs.get('tools', tool_paths())
    if tools is None:
        return dict(status='unavailable',
                    reason='face-swap tools are not installed')
    python = kwargs.get('python')
    root = kwargs.get('auditor_root')
    if python is None or root is None:
        python, root = auditor_runtime()
    if python is None:
        return dict(
            status='unavailable',
            reason='auditor venv is not installed (the '
                   'face-swap worker runs in it)')
    vectors = kwargs.get('vectors')
    if vectors is None:
        vectors = load_vectors(character, root)
    if vectors is None:
        return dict(status='skipped',
                    reason='no refs enrolled for %s' % character)
    if len(vectors) < MIN_REFS:
        return dict(status='skipped',
                    reason='only %d refs enrolled for %s; the '
                           'recipe needs %d+'
                           % (len(vectors), character, MIN_REFS))
    try:
        return swap_video(source, character, vectors,
                          tools=tools, python=python,
                          auditor_root=root,
                          guard=kwargs.get('guard'),
                          probe_fn=kwargs.get('probe_fn', probe),
                          run=kwargs.get('run', _run))
    except SwapError as exc:
        return dict(status='failed', reason=str(exc))
    except Exception as exc:  # a swap crash must not fail the job
        return dict(status='failed',
                    reason='unexpected face-swap error: %s' % exc)
