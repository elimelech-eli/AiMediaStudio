"""Server-side media metadata for completed Studio jobs.

Jobs used to report nothing about their output file, so consumers (the
Remote Space harvester, Eli's reject triage) had to probe every file
themselves just to learn duration, dimensions, or whether a video's
audio track exists / is silent. Studio now probes each output once, at
job completion, and stores the result on the job row as ``media``:

    duration_seconds  float | None   (None for still images)
    has_audio         bool  | None   (audio stream present)
    audio_silent      bool  | None   (audio present but silent or
                                      near-silent; None when unknown or
                                      not applicable)
    width, height     int   | None
    file_size_bytes   int   | None

Probing uses the ffmpeg binary Studio already bundles (the same one
``studio.video_seconds`` and the join code parse), stdlib only. If
ffmpeg is unavailable or a probe fails, the affected fields are None:
metadata must never fail a job. ``file_size_bytes`` comes from the
filesystem and is reported even when ffmpeg is missing.
"""
import os, re, shutil, subprocess
from pathlib import Path

# A volumedetect max_volume at or below this is silence / near-silence
# for triage purposes (digital silence reports -inf).
SILENCE_MAX_DB = -50.0

_FIELDS = ('duration_seconds', 'has_audio', 'audio_silent',
           'width', 'height', 'file_size_bytes')

# Suffixes the audit gate (studio_audit) runs on: still images only.
_IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}


def empty_media():
    return {name: None for name in _FIELDS}


def find_ffmpeg():
    """Locate the bundled ffmpeg, mirroring studio.py's FFMPEG path."""
    override = os.environ.get('STUDIO_FFMPEG')
    if override:
        return Path(override)
    try:
        from studio_config import resolve_paths
        candidate = resolve_paths().runtime_root / 'ffmpeg' / 'ffmpeg.exe'
        if candidate.is_file():
            return candidate
    except Exception:
        pass
    found = shutil.which('ffmpeg')
    return Path(found) if found else None


def _run(runner, args, timeout=30):
    return runner(args, capture_output=True, timeout=timeout,
                  creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def _parse_probe(stderr):
    """Parse `ffmpeg -i` stderr: duration, stream kinds, video size."""
    text = stderr.decode('utf-8', errors='replace') if isinstance(stderr, bytes) else str(stderr)
    media = {}
    match = re.search(r'Duration: (\d+):(\d+):(\d+(?:\.\d+)?)', text)
    media['duration_seconds'] = (round(int(match[1]) * 3600 + int(match[2]) * 60
                                       + float(match[3]), 2) if match else None)
    media['has_audio'] = None
    media['width'] = media['height'] = None
    for line in text.splitlines():
        if 'Stream #' not in line:
            continue
        if ': Audio:' in line:
            media['has_audio'] = True
        elif ': Video:' in line:
            if media['has_audio'] is None:
                media['has_audio'] = False
            size = re.search(r'(\d{2,5})x(\d{2,5})', line)
            if size and media['width'] is None:
                media['width'], media['height'] = int(size[1]), int(size[2])
    return media


def _silence(ffmpeg, path, runner):
    """True/False from volumedetect max_volume; None when undetectable."""
    try:
        result = _run(runner, [str(ffmpeg), '-hide_banner', '-i', str(path),
                               '-vn', '-af', 'volumedetect', '-f', 'null', '-'])
        text = result.stderr.decode('utf-8', errors='replace') if isinstance(result.stderr, bytes) else str(result.stderr)
    except Exception:
        return None
    if 'max_volume:' not in text:
        return None
    if 'max_volume: -inf' in text:
        return True
    match = re.search(r'max_volume: (-?\d+(?:\.\d+)?) dB', text)
    return float(match[1]) <= SILENCE_MAX_DB if match else None


def probe_media(path, ffmpeg=None, runner=None, audit=True,
                identity_profile=None):
    """Probe one media file. Never raises; unknown fields stay None.

    Still images additionally get ``media['audit']`` from the local
    audit gate (studio_audit) unless audit=False: detector flags for
    face/person/hand/limb counts, stored with the rest of the media
    metadata. The gate flags only and never fails a job; see
    studio_audit's docstring for the report shape and its limits.
    """
    media = empty_media()
    try:
        target = Path(path)
        if not target.is_file():
            return media
        media['file_size_bytes'] = target.stat().st_size
        if audit and target.suffix.lower() in _IMAGE_SUFFIXES:
            try:
                from studio_audit import audit_image
                media['audit'] = audit_image(
                    target, intended_profile=identity_profile)
            except Exception:
                pass
        ffmpeg = Path(ffmpeg) if ffmpeg is not None else find_ffmpeg()
        if ffmpeg is None or not Path(ffmpeg).is_file():
            return media
        runner = runner or subprocess.run
        try:
            result = _run(runner, [str(ffmpeg), '-hide_banner', '-i', str(target)])
            media.update(_parse_probe(result.stderr))
        except Exception:
            return media
        if media['has_audio']:
            media['audio_silent'] = _silence(ffmpeg, target, runner)
    except Exception:
        pass
    return media


def job_output(folder, row, workspace=None):
    """Resolve a completed job row's primary output file, if it exists."""
    folder = Path(folder)
    candidates = []
    if row.get('combined'):
        candidates.append(folder / 'combined.mp4')
    candidates += [folder / 'video.mp4', folder / 'audio.wav',
                   folder / 'combined.wav']
    if row.get('image') and workspace is not None:
        candidates.append(Path(workspace) / 'uploads' / row['image'])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def media_for_job(folder, row, workspace=None, **probe_kwargs):
    """Probed media dict for a job's output, or None when no output."""
    output = job_output(folder, row, workspace)
    if output is None:
        return None
    if 'identity_profile' not in probe_kwargs:
        # A job may name the character it meant to depict (dataset
        # jobs do) via settings; the identity gate scores against it.
        settings = row.get('settings') or {}
        intended = (row.get('identity_profile')
                    or settings.get('identity_profile')
                    or settings.get('character_profile'))
        if intended:
            probe_kwargs['identity_profile'] = intended
    return probe_media(output, **probe_kwargs)


def attach_media(row, folder, workspace=None, **probe_kwargs):
    """Set row['media'] for a completed job. Never raises.

    Also the live-indexing point for the Studio Library (PR #22): the
    same completion moment that probes metadata and runs the audit
    gate hashes the output into the library index. The library hook
    has its own never-raise contract and reports row['library_error']
    instead of ever failing the job.
    """
    try:
        if row.get('status') == 'completed':
            media = media_for_job(folder, row, workspace, **probe_kwargs)
            if media is not None:
                row['media'] = media
            output = job_output(folder, row, workspace)
            if output is not None:
                from studio_library import index_job_output
                index_job_output(row, output, media)
    except Exception:
        pass
    return row
