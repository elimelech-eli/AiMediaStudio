"""Which Qwen3-VL text encoder an image job loads.

``stock`` (default) is the official encoder from the model pack; nothing
changes until Eli opts in. ``heretic`` selects the community
refusal-ablated encoder (pottokao/Qwen-Image-2.1-Text-Encoder-Heretic-
int8-convrot, same int8-convrot format and tensor layout as stock).

Heretic is fail-loud, never a silent fallback: it refuses to load unless the
catalog pins a SHA256 for the file, the file is present in the pack, its size
matches the catalog, and its hash matches the pin. Any problem raises at
image-job start with the fix in the message; Studio itself keeps running.
"""
import hashlib
import json
import os
from pathlib import Path

TE_CHOICE_FILE = 'te-choice.json'  # written by Studio Settings (model manager)
STOCK_TE = 'text_encoders/qwen3vl_8b_int8_convrot.safetensors'
HERETIC_TE = 'text_encoders/qwen3vl_8b_int8_convrot_heretic.safetensors'


def _heretic_row():
    spec = json.loads(Path(__file__).with_name('image_models.json').read_text(encoding='utf-8'))
    for row in spec.get('groups', {}).get('optional', []):
        if row.get('file') == HERETIC_TE:
            return row
    return None


def encoder_mode(pack_dir):
    """Env var wins; else the Settings toggle persisted in the pack; else stock."""
    env = os.environ.get('STUDIO_IMAGE_TE', '').strip().lower()
    if env:
        return env
    try:
        saved = json.loads((Path(pack_dir) / TE_CHOICE_FILE).read_text(encoding='utf-8'))
        return str(saved.get('mode', 'stock')).strip().lower() or 'stock'
    except (OSError, ValueError, AttributeError):
        return 'stock'


def text_encoder_path(pack_dir):
    """Resolve the encoder file for this job, or raise with a clear fix."""
    pack_dir = Path(pack_dir)
    mode = encoder_mode(pack_dir)
    if mode == 'stock':
        nested = pack_dir / STOCK_TE
        return nested if nested.exists() else pack_dir / Path(STOCK_TE).name
    if mode != 'heretic':
        raise ValueError(
            f"Text encoder mode {mode!r} is not valid; use 'stock' (default) or 'heretic' "
            '(Settings → Images, or STUDIO_IMAGE_TE)')
    row = _heretic_row()
    if row is None or not row.get('sha256'):
        raise RuntimeError(
            'Heretic encoder selected but it has no pinned SHA256 in '
            'image_models.json (groups.optional). Pin the verified hash from the '
            'HuggingFace repo metadata before enabling it; refusing to load '
            'unverified community weights.')
    path = pack_dir / HERETIC_TE
    if not path.is_file():
        raise RuntimeError(
            f'Heretic encoder selected but {path} is missing. Download it in '
            'Settings → Images, or manually: '
            'qwen3vl_8b_int8_convrot_heretic.safetensors from '
            'pottokao/Qwen-Image-2.1-Text-Encoder-Heretic-int8-convrot into '
            'text_encoders/, or switch back to the stock encoder in Settings.')
    if path.stat().st_size != row['bytes']:
        raise RuntimeError(
            f'Heretic encoder size mismatch: {path} is {path.stat().st_size} bytes, '
            f"catalog pins {row['bytes']}. Re-download it; refusing to load.")
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 2**20), b''):
            digest.update(block)
    if digest.hexdigest() != row['sha256']:
        raise RuntimeError(
            f'Heretic encoder SHA256 mismatch for {path}: file does not match the '
            'catalog pin. Re-download from the named HuggingFace repo; refusing to load.')
    return path
