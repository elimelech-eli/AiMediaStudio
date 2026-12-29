"""Automatic video polish (PR #108): every generated video is
upscaled 2x and frame-interpolated to 2x fps before it is
delivered, by the recipe Eli settled on 2026-12-28 after the
outside-Studio experiment (workspace/video-polish-exp/NOTES.md):

  extract PNG frames -> realesr-animevideov3-x2 upscale ->
  RIFE v4.6 single-pass interpolation -> ffmpeg reassembly at
  2x fps with the source's audio passed through.

The experiment's landmines are load-bearing here, not trivia:

* realesrgan-ncnn-vulkan MUST be passed '-s 2' explicitly. The
  binary defaults to scale 4; with the 2x model and no flag it
  reads the pixel-shuffle output at 4x geometry and every frame
  comes out a color-shredded mosaic. The first av3 audition
  shipped exactly that corruption. The flag is pinned by test.
* The photo model (realesrgan-x4plus) is REJECTED for video:
  per-frame detail invention flickers, and tmix stabilization
  does not save it (Eli-verdicted twice). The video-trained
  animevideov3-x2 is the model; Lanczos 2x is the documented
  fallback if the av3 route ever breaks.
* RIFE runs SINGLE PASS over the whole sequence. Chunking
  over-produces frames (249 out for 241 expected on the test
  clip); a single pass writes exactly 2n frames for n inputs.

Failure contract (Nyxie, from the same night's lessons): the
original is replaced ONLY after the polished output verifies --
decodable, dimensions exactly 2x, frame count 2n within
tolerance, duration approximately the source's. A failed polish
leaves the original in place and the job visibly marked
(row['polish']); a polish problem NEVER fails the video job
itself. Tools not installed likewise marks the job
('unavailable') instead of blocking generation.

The tools ship with the Studio: TOOLS below pins the two
release archives by URL, byte size and SHA-256, and
ensure_tools() installs them under the runtime root -- the
same verified-download posture as the model components. The
ffmpeg binary is the one the Studio already bundles.

ONE CALL SITE RULE (Kavya's review, PR #108): polish_video is
the ONLY place the ncnn binaries are invoked, and its '-s 2'
is pinned by test. Any future second invocation site owes
its own explicit scale flag and its own pin -- a corrupting
default must never be reachable from a call site that forgot
it. The frame work directory is removed on every outcome
(success, stage failure, verification failure, heat abort)
by the try/finally in polish_video; the cleanup is pinned
by test too, because a per-job frame dump left behind by a
failed polish would be a silent disk leak in a feature whose
whole design language is "never silent".
"""
import hashlib
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path

# Pinned tool archives (GitHub releases, hashes measured from
# the official release files 2026-12-28). The realesrgan zip
# carries the models/ folder the binary selects from with -n;
# the rife zip carries the rife-v4.6 model directory.
TOOLS = [
    dict(id='realesrgan-ncnn-vulkan',
         url='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip',
         bytes=45474481, sha256='abc02804e17982a3be33675e4d471e91ea374e65b70167abc09e31acb412802d',
         exe='realesrgan-ncnn-vulkan.exe'),
    # The rife archive is 431 MB of model variants; the Studio
    # extracts only the executable and the rife-v4.6 model it
    # runs ('extract' prefixes), the rest never leaves the zip.
    dict(id='rife-ncnn-vulkan',
         url='https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip',
         bytes=431540241, sha256='d8e4d772d26cd8006ef0ad0bc82eb191b53c68677d1ae2f42506d74cbbbea606',
         exe='rife-ncnn-vulkan-20221029-windows/rife-ncnn-vulkan.exe',
         extract=['rife-ncnn-vulkan-20221029-windows/rife-ncnn-vulkan.exe',
                  'rife-ncnn-vulkan-20221029-windows/rife-v4.6/']),
]
ESRGAN_MODEL = 'realesr-animevideov3-x2'
RIFE_MODEL = 'rife-v4.6'
FRAME_TOLERANCE = 0.01  # fraction of 2n the count may miss by
FRAME_TOLERANCE_ABS = 2
DURATION_TOLERANCE_S = 0.15


class PolishError(Exception):
    """A named polish failure; the original always survives it."""


def tools_root():
    from studio_config import paths
    return Path(paths().runtime_root) / 'video-polish'


def _tool_dir(row):
    return tools_root() / row['id']


def tool_paths():
    """The resolved tool locations, or None when any is missing."""
    root = tools_root()
    esrgan = root / 'realesrgan-ncnn-vulkan' / 'realesrgan-ncnn-vulkan.exe'
    rife_dir = root / 'rife-ncnn-vulkan' / 'rife-ncnn-vulkan-20221029-windows'
    rife = rife_dir / 'rife-ncnn-vulkan.exe'
    rife_model = rife_dir / RIFE_MODEL
    from studio import FFMPEG
    ffmpeg = Path(FFMPEG)
    if not (esrgan.is_file() and rife.is_file() and rife_model.is_dir() and ffmpeg.is_file()):
        return None
    return dict(esrgan=esrgan, rife=rife, rife_model=rife_model, ffmpeg=ffmpeg)


def _cert_failure(exc):
    """A URLError that is specifically certificate verification
    failing (the reason is an SSLCertVerificationError, or the
    CERTIFICATE_VERIFY_FAILED marker rides the text)."""
    return isinstance(getattr(exc, 'reason', None),
                      ssl.SSLCertVerificationError) \
        or 'CERTIFICATE_VERIFY_FAILED' in str(exc)


def _default_download(url, dest):
    """Fetch one pinned archive. urllib first; on a
    certificate-verification failure under Windows -- the
    #108 deploy finding: the unified env's bundled cert store
    rejects github.com ('certificate has expired') while the
    machine's own store is fine -- retry through curl.exe,
    which verifies against the Windows certificate store, and
    judge it by its exit code. Every other failure, and a curl
    failure, is a PolishError: a fallback that swallowed other
    errors would be a silent-downgrade machine, and the size +
    SHA-256 verification in ensure_tools remains the bar either
    transport must clear."""
    try:
        urllib.request.urlretrieve(url, dest)
        return
    except urllib.error.URLError as exc:
        if not _cert_failure(exc):
            raise PolishError('tool download failed: %s' % (exc,))
        if sys.platform != 'win32':
            raise PolishError(
                'tool download failed: certificate verification '
                'failed (%s); the curl retry is Windows-only' % (exc,))
    curl = shutil.which('curl.exe') or shutil.which('curl')
    if not curl:
        raise PolishError(
            'tool download failed: certificate verification failed '
            'and no curl is available to retry through the Windows '
            'certificate store')
    result = subprocess.run(
        [curl, '-fL', '-o', str(dest), url],
        capture_output=True, text=True, timeout=3600,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode != 0:
        raise PolishError('tool download failed: curl exited %d (%s)'
                          % (result.returncode,
                             (result.stderr or '').strip()[:200]))


def ensure_tools(download=None):
    """Install any missing pinned tool archive, verified by
    size + SHA-256 before extraction. Returns the tool paths.
    Called at install/update time and by the deploy canary --
    never from a job (a job that finds no tools marks itself
    'unavailable' instead of stalling on a download). The
    default transport is _default_download; a caller may still
    supply its own download(url, dest) (the seam the #108
    deploy used)."""
    if download is None:
        download = _default_download
    for row in TOOLS:
        folder = _tool_dir(row)
        exe = folder / row['exe']
        if exe.is_file():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / 'tool.zip'
        download(row['url'], str(archive))
        data = archive.read_bytes()
        if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest().lower() != str(row['sha256']).lower():
            archive.unlink(missing_ok=True)
            raise PolishError('tool archive failed verification: ' + row['id'])
        with zipfile.ZipFile(archive) as bundle:
            prefixes = row.get('extract')
            if prefixes:
                for member in bundle.namelist():
                    if any(member == p or member.startswith(p) for p in prefixes):
                        bundle.extract(member, folder)
            else:
                bundle.extractall(folder)
        archive.unlink(missing_ok=True)
        if not exe.is_file():
            raise PolishError('tool archive lacks its executable: ' + row['id'])
    return tool_paths()


# --- probing (ffmpeg only; the Studio bundles no ffprobe) ---

_STREAM = re.compile(r'Stream #\d+:\d+.*Video:.*?\s(\d+)x(\d+)[,\s].*?(\d+(?:\.\d+)?)\s*fps')
_DURATION = re.compile(r'Duration: (\d+):(\d+):(\d+(?:\.\d+)?)')
_FRAMES = re.compile(r'frame=\s*(\d+)')


def probe(path, ffmpeg):
    """Width/height/fps/duration/frames for a video file, from
    the bundled ffmpeg's own output. Frames are counted with a
    null decode (which also proves the file decodes): the
    decode's final status line carries the frame total.

    The count run's shape is load-bearing (PR #116, the first
    real job's finding): NO '-v error' -- it suppresses the
    status line this parses -- and NO '-count_frames' -- the
    option was removed in ffmpeg 7, where the run dies on an
    unrecognized option before decoding anything. The shipped
    probe carried both, so it failed on every real file while
    every unit test stubbed it; the real-ffmpeg test in
    test_studio_video_polish now stands where the stub stood."""
    banner = subprocess.run([str(ffmpeg), '-hide_banner', '-i', str(path)],
                            capture_output=True, text=True, timeout=120,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    text = banner.stderr or ''
    stream = _STREAM.search(text)
    if not stream:
        raise PolishError('probe found no video stream')
    duration = _DURATION.search(text)
    seconds = None
    if duration:
        seconds = int(duration.group(1)) * 3600 + int(duration.group(2)) * 60 + float(duration.group(3))
    count = subprocess.run([str(ffmpeg), '-i', str(path), '-map', '0:v:0',
                            '-f', 'null', '-'],
                           capture_output=True, text=True, timeout=3600,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    frames = _FRAMES.findall(count.stderr or '')
    if count.returncode != 0 or not frames:
        raise PolishError('probe could not decode/count frames')
    return dict(width=int(stream.group(1)), height=int(stream.group(2)),
                fps=float(stream.group(3)), duration=seconds,
                frames=int(frames[-1]))


def verify(source_info, polished_info):
    """The failure contract's gate. Returns None when the
    polished output is what the recipe promises, else the
    reason it is not."""
    if (polished_info['width'] != source_info['width'] * 2
            or polished_info['height'] != source_info['height'] * 2):
        return 'polished dimensions are not exactly 2x the source'
    expected = source_info['frames'] * 2
    tolerance = max(FRAME_TOLERANCE_ABS, round(expected * FRAME_TOLERANCE))
    if abs(polished_info['frames'] - expected) > tolerance:
        return 'polished frame count %d is not 2x the source %d' % (
            polished_info['frames'], source_info['frames'])
    if (source_info['duration'] is not None and polished_info['duration'] is not None
            and abs(polished_info['duration'] - source_info['duration']) > DURATION_TOLERANCE_S):
        return 'polished duration drifted from the source'
    return None


def _run(command, stage):
    done = subprocess.run([str(part) for part in command], capture_output=True, text=True,
                          timeout=7200, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if done.returncode != 0:
        tail = (done.stderr or done.stdout or '').strip()[-500:]
        raise PolishError('%s failed (exit %d): %s' % (stage, done.returncode, tail))
    return done


def polish_video(source, tools=None, guard=None, probe_fn=probe, run=_run):
    """Run the full recipe on `source` and, on verified
    success, replace it in place with the polished file.
    Returns the row['polish'] stamp. Raises PolishError on any
    failure; the source is untouched in that case. `guard`, when
    given, is called with each stage name before the stage runs
    and may raise PolishError to stop on heat."""
    tools = tools if tools is not None else tool_paths()
    if tools is None:
        raise PolishError('polish tools are not installed')
    source = Path(source)
    ffmpeg = tools['ffmpeg']
    info = probe_fn(source, ffmpeg)
    work = source.parent / ('polish-work-' + uuid.uuid4().hex[:12])
    frames = work / 'frames'
    upscaled = work / 'up2'
    interpolated = work / 'rife-out'
    try:
        for folder in (frames, upscaled, interpolated):
            folder.mkdir(parents=True)
        if guard:
            guard('extract')
        run([ffmpeg, '-y', '-v', 'error', '-i', source,
             '-frames:v', info['frames'], frames / '%06d.png'], 'frame extraction')
        extracted = len(list(frames.glob('*.png')))
        if extracted != info['frames']:
            raise PolishError('extracted %d frames, source has %d' % (extracted, info['frames']))
        if guard:
            guard('upscale')
        # -s 2 is EXPLICIT and pinned by test: without it the
        # binary's default scale 4 shreds every frame (see the
        # module docstring). No -t: whole frames, as proven.
        run([tools['esrgan'], '-i', frames, '-o', upscaled,
             '-n', ESRGAN_MODEL, '-s', '2', '-f', 'png'], 'upscale')
        if len(list(upscaled.glob('*.png'))) != extracted:
            raise PolishError('upscale produced the wrong frame count')
        if guard:
            guard('interpolate')
        # Single pass, whole sequence (chunking over-produces).
        run([tools['rife'], '-i', upscaled, '-o', interpolated,
             '-m', tools['rife_model']], 'interpolation')
        if guard:
            guard('assemble')
        polished = work / 'polished.mp4'
        run([ffmpeg, '-y', '-v', 'error', '-framerate', '%g' % (info['fps'] * 2),
             '-i', interpolated / '%08d.png', '-i', source,
             '-map', '0:v', '-map', '1:a?', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
             '-crf', '17', '-c:a', 'aac', '-b:a', '192k', '-shortest', polished], 'assembly')
        polished_info = probe_fn(polished, ffmpeg)
        reason = verify(info, polished_info)
        if reason:
            raise PolishError('verification failed: ' + reason)
        os.replace(polished, source)
        return dict(status='polished',
                    **{'from': dict(width=info['width'], height=info['height'],
                                    fps=info['fps'], frames=info['frames']),
                       'to': dict(width=polished_info['width'], height=polished_info['height'],
                                  fps=polished_info['fps'], frames=polished_info['frames'])})
    finally:
        shutil.rmtree(work, ignore_errors=True)


HEAT_ABORT_C = 88        # the experiment's hard abort (polish.ps1)
HEAT_WAIT_BOUND_S = 1800  # a polish stage never waits on heat longer


def thermal_guard(governor=None):
    """The between-stages heat guard, on the queue Governor's
    own thresholds (studio_thermal: warn 78 / pause 83 / resume
    74 by default, or the user's saved settings file when one
    exists) -- no second threshold table. Returns a callable
    taking a stage name; it waits out a cooling pause and
    raises PolishError past the hard abort or the wait bound,
    leaving the original in place like any polish failure."""
    if governor is None:
        from studio_thermal import Governor
        settings = None
        try:
            from studio_config import paths
            candidate = Path(paths().workspaces_root) / 'thermal.json'
            if candidate.is_file():
                settings = candidate
        except Exception:
            settings = None
        governor = Governor(settings)
    import threading

    def guard(stage):
        state = governor.refresh()
        temp = state.get('temp_c')
        if temp is not None and temp >= HEAT_ABORT_C:
            raise PolishError('heat abort before %s: GPU at %s C' % (stage, temp))
        if state.get('cooling'):
            cancel = threading.Event()
            timer = threading.Timer(HEAT_WAIT_BOUND_S, cancel.set)
            timer.daemon = True
            timer.start()
            try:
                cooled = governor.wait_until_cool(cancel=cancel)
            finally:
                timer.cancel()
            if not cooled:
                raise PolishError('heat pause before %s exceeded %ds' % (stage, HEAT_WAIT_BOUND_S))
            state = governor.refresh()
            if state.get('temp_c') is not None and state['temp_c'] >= HEAT_ABORT_C:
                raise PolishError('heat abort before %s: GPU at %s C' % (stage, state['temp_c']))
    return guard


def polish_stamp_for(source, **kwargs):
    """The finish paths' seam: never raises. Returns the
    row['polish'] stamp -- 'polished', 'failed' with the reason,
    or 'unavailable' when the tools are not installed."""
    if tool_paths() is None and 'tools' not in kwargs:
        return dict(status='unavailable', reason='polish tools are not installed')
    try:
        return polish_video(source, **kwargs)
    except PolishError as exc:
        return dict(status='failed', reason=str(exc))
    except Exception as exc:  # a polish crash must not fail the job
        return dict(status='failed', reason='unexpected polish error: %s' % exc)
