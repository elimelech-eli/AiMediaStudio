"""Which Qwen-Image 2.1 DiT an image job loads: Turbo or base.

``turbo`` (default) is the pack's distilled 8-step DiT; nothing changes
until Eli opts in. ``base`` selects the official non-Turbo DiT
(Comfy-Org/Qwen-Image-2.1 diffusion_models/qwen_image_2.1_int8_convrot,
same int8-convrot format/layout), downloaded side-by-side through the
model manager. Base runs the 25-step schedule (see qwen_pipeline.BASE_SIGMAS);
Turbo keeps its checkpoint 8-step grid. Both files coexist in the pack.

Base is fail-loud, never a silent fallback: catalog SHA256 pin, presence,
size and hash are verified at image-job start, like the Heretic encoder.
"""
import hashlib
import json
import os
from pathlib import Path

DIT_CHOICE_FILE = 'dit-choice.json'  # written by Studio Settings (model manager)
TURBO_DIT = 'diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors'
BASE_DIT = 'diffusion_models/qwen_image_2.1_int8_convrot.safetensors'
BASE_STEPS = 25


def _base_row():
    spec = json.loads(Path(__file__).with_name('image_models.json').read_text(encoding='utf-8'))
    for row in spec.get('groups', {}).get('optional', []):
        if row.get('file') == BASE_DIT:
            return row
    return None


def dit_mode(pack_dir, mode=None):
    """Resolve the DiT mode for one job.

    Precedence (PR #82): an explicit per-job mode wins over
    everything; else the STUDIO_IMAGE_DIT env var; else the
    Settings toggle persisted in the pack; else 'turbo'. The
    explicit mode is how the Studio's queue asks for the base DiT
    for a single job (model_id 'image-dit-base') without touching
    the global toggle -- the toggle stays a default, not a destiny.
    """
    if mode is not None:
        mode = str(mode).strip().lower()
        if mode not in ('turbo', 'base'):
            raise ValueError(
                f"DiT mode {mode!r} is not valid; use 'turbo' (default) or 'base' "
                '(Settings → Images, or STUDIO_IMAGE_DIT)')
        return mode
    env = os.environ.get('STUDIO_IMAGE_DIT', '').strip().lower()
    if env:
        return env
    try:
        saved = json.loads((Path(pack_dir) / DIT_CHOICE_FILE).read_text(encoding='utf-8'))
        return str(saved.get('mode', 'turbo')).strip().lower() or 'turbo'
    except (OSError, ValueError, AttributeError):
        return 'turbo'


def dit_path(pack_dir, mode=None):
    """Resolve DiT file for this job -> (path, mode), or raise with fix."""
    pack_dir = Path(pack_dir)
    mode = dit_mode(pack_dir, mode)
    if mode == 'turbo':
        nested = pack_dir / TURBO_DIT
        return (nested if nested.exists() else pack_dir / Path(TURBO_DIT).name), mode
    if mode != 'base':
        raise ValueError(
            f"DiT mode {mode!r} is not valid; use 'turbo' (default) or 'base' "
            '(Settings → Images, or STUDIO_IMAGE_DIT)')
    row = _base_row()
    if row is None or not row.get('sha256'):
        raise RuntimeError('Base DiT selected but no pinned SHA256 in image_models.json '
                           '(groups.optional); refusing to load unverified weights.')
    path = pack_dir / BASE_DIT
    if not path.is_file():
        raise RuntimeError(f'Base DiT selected but {path} is missing. Download it in '
                           'Settings → Images, or switch back to Turbo.')
    if path.stat().st_size != row['bytes']:
        raise RuntimeError(f"Base DiT size mismatch: {path.stat().st_size} != catalog "
                           f"{row['bytes']}. Re-download; refusing to load.")
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 2**20), b''):
            digest.update(block)
    if digest.hexdigest() != row['sha256']:
        raise RuntimeError('Base DiT SHA256 mismatch vs catalog pin. Re-download; refusing.')
    return path, mode
