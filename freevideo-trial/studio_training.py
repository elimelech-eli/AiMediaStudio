"""LoRA training as a Studio job: AI-Toolkit under the global queue.

The trainer is a managed subprocess (never Studio's own runtime): it runs
in an isolated venv under <data>/lora-training, from a pinned AI-Toolkit
commit, with a YAML recipe generated from the job params. The queue's
thermal governor suspends/resumes the trainer process tree at the same
thresholds as generation, and training refuses to start when the GPU
temperature sensor is unreadable (fail-closed, unlike generation).
Training with breaks: a full run may continue from a prior job (true
resume inside that job's output folder) or warm-start from a promoted
catalog LoRA (network pretrained_lora_path); see _resolve_resume.
The wrapper is engine-shaped, so architectures enter as PROFILES --
a build_yaml template plus per-arch defaults -- never as a second
training machine: the Qwen-Image profile is the incumbent, and the
SDXL profile (PR #76) trains from the installed RealVisXL single
file through the same queue, governor, smoke gate and catalog.
Hardware stays marginal on an 8GB card: the 20-step smoke test is the
go/no-go gate for a full run, in the UI copy and in the job report.
"""
import hashlib, io, json, os, re, shutil, struct, subprocess, sys, threading, time, zipfile
from pathlib import Path

try:
    from workspace_store import atomic, contained, digest
except ImportError:  # unit tests load this module standalone
    import tempfile
    def atomic(path, value):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(value), encoding='utf-8'); os.replace(tmp, path)
    def contained(root, path):
        root = Path(root).resolve(); path = Path(path)
        if not path.resolve().is_relative_to(root): raise ValueError('Path escapes its root')
        return path
    def digest(path):
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
        return h.hexdigest()

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp'}
SMOKE_STEPS = 20
# _finish joins the reader thread before it reports (see there): the
# bound past which a still-draining reader (e.g. a trainer descendant
# holding the output pipe open) stops blocking the terminal record.
READER_DRAIN_SECONDS = 60
# Recipe defaults: the proven Nyxie config (config/nyxie-ai-toolkit.yaml).
DEFAULTS = dict(trigger='nyxieprime', rank=32, lr=1e-4, batch=1, steps=1500,
                save_every=250, sample_every=250, buckets=[512, 768],
                model='Comfy-Org/Qwen-Image-2.1', arch='qwen_image_2',
                sample_seed=1667432369)
# Trainer arch profiles (PR #76): per-arch defaults for the two
# caller-facing recipe choices that differ by architecture -- the
# base model and the resolution buckets. The Qwen profile's model is
# the HF repo id the toolkit fetches itself; the SDXL profile's
# model names a Studio catalog checkpoint id, which
# TrainingService.start resolves to the installed single file (the
# pinned toolkit's legacy SDXL loader calls from_single_file when
# name_or_path is an existing file -- see _resolve_sdxl_model).
PROFILES = {
    'qwen_image_2': dict(model='Comfy-Org/Qwen-Image-2.1', buckets=[512, 768]),
    'sdxl': dict(model='image-sdxl-realvis', buckets=[512, 768]),
}
# AI-Toolkit pinned by commit (verified on GitHub 2026-12-21); the stamp
# records the downloaded archive's SHA256 so later runs verify against it.
TOOLKIT = dict(repo='ostris/ai-toolkit', commit='8aec1735c5db768e4f186093c6391dd565238c50',
               url='https://github.com/ostris/ai-toolkit/archive/8aec1735c5db768e4f186093c6391dd565238c50.zip')
STEP_RE = re.compile(r'(\d{1,7})\s*/\s*(\d{1,7})(?=\s*(?:steps?\b|\[|$))')
NAME_RE = re.compile(r'[a-z0-9][a-z0-9_-]{0,63}')
# INSTALL_FIXLIST #14: the mutually-compatible torch stack for the
# training venv, from the CUDA index -- the same 2.9.1 line the voice
# runtime pins (PR #26). AI-Toolkit's own requirements pin timm /
# torchao / torchcodec but never torch itself and omit torchaudio
# entirely, so an unpinned resolve lands a torch the pinned timm
# cannot import (torch.jit.interface is gone in 2.10) or no
# torchaudio at all; both failures surface at first training, not
# at install.
TORCH_STACK = ('torch==2.9.1', 'torchaudio==2.9.1', 'torchvision==0.24.1')
TORCH_INDEX = 'https://download.pytorch.org/whl/cu126'
TRAINING_IMPORT_CHECK = 'import torch, torchaudio, torchvision, timm'
# The stack pin is a promise about FLAVOR, not just version: pip
# judges torch==2.9.1 "already satisfied" by a CPU-only build of
# the same version (the PR #62 voice-venv no-op), which imports
# cleanly and only fails at the first CUDA training step. The
# flavor probe reads the build's own report -- torch.version.cuda
# is None on CPU-only wheels, the cu126 version string on CUDA
# builds -- and needs no GPU, so it judges the build itself,
# never the machine it happens to run on.
TORCH_FLAVOR_CHECK = 'import torch,sys; sys.exit(0 if torch.version.cuda else 1)'


def _torch_flavor_ok(python, runner):
    """True when the venv's torch is the CUDA build TORCH_STACK
    promises. A probe that cannot run or exits non-zero (no torch,
    broken venv, CPU-only build) answers False: not the promised
    flavor. A runner result of None (the test fakes' no-op) reads
    as pass, matching verify_training_imports' contract."""
    try:
        result = runner([str(python), '-c', TORCH_FLAVOR_CHECK], check=False)
    except Exception:
        return False
    return result is None or not getattr(result, 'returncode', 0)


def _install_torch_stack(python, runner, force=False):
    """The pinned stack install. force adds --force-reinstall:
    the only pip mode that replaces a same-version wrong-flavor
    build instead of reporting the pin satisfied."""
    args = [str(python), '-m', 'pip', 'install', '--disable-pip-version-check']
    if force: args.append('--force-reinstall')
    args += ['--index-url', TORCH_INDEX, *TORCH_STACK]
    runner(args, check=True)


def validate_params(value, smoke=False):
    if not isinstance(value, dict): raise ValueError('Training request must be an object')
    params = dict(DEFAULTS)
    dataset = value.get('dataset')
    if not isinstance(dataset, str) or not NAME_RE.fullmatch(dataset or ''):
        raise ValueError('Choose a dataset folder under lora-training/datasets')
    params['dataset'] = dataset
    trigger = value.get('trigger', params['trigger'])
    if not isinstance(trigger, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}', trigger or ''):
        raise ValueError('Trigger word must be letters/digits/underscore, starting with a letter')
    params['trigger'] = trigger
    # Arch profile selector (PR #76): the one new caller-facing
    # choice; everything else about a run stays shared across
    # profiles. An unknown arch is a stated refusal, never a silent
    # fall back to the incumbent profile.
    arch = value.get('arch', params['arch'])
    if arch not in PROFILES:
        raise ValueError('arch must be one of: ' + ', '.join(sorted(PROFILES)))
    params['arch'] = arch
    profile = PROFILES[arch]
    model = value.get('model', profile['model'])
    if not isinstance(model, str) or not model.strip():
        raise ValueError('model must name the base checkpoint for the chosen arch')
    params['model'] = model.strip()
    buckets = value.get('buckets', profile['buckets'])
    if not isinstance(buckets, (list, tuple)) or not 1 <= len(buckets) <= 4 \
            or any(isinstance(b, bool) or not isinstance(b, int) or not 256 <= b <= 2048 for b in buckets):
        raise ValueError('buckets must be a list of 1 to 4 resolutions, each between 256 and 2048')
    params['buckets'] = [int(b) for b in buckets]
    def number(key, low, high, integer=False):
        raw = value.get(key, params[key])
        if isinstance(raw, bool) or not isinstance(raw, (int, float)): raise ValueError(f'{key} must be a number')
        if integer: raw = int(raw)
        if not low <= raw <= high: raise ValueError(f'{key} must be between {low} and {high}')
        return raw
    params['rank'] = number('rank', 4, 128, integer=True)
    params['lr'] = number('lr', 1e-6, 1e-2)
    requested_steps = number('steps', 20, 10000, integer=True)
    params['steps'] = SMOKE_STEPS if smoke else requested_steps
    params['save_every'] = number('save_every', 10, 5000, integer=True)
    params['sample_every'] = number('sample_every', 10, 5000, integer=True)
    params['full_steps'] = requested_steps
    params['smoke'] = bool(smoke)
    # Training with breaks: a full run may continue from a previous
    # checkpoint (a prior Studio training job, a promoted catalog
    # LoRA, or a checkpoint path). TrainingService.start resolves the
    # reference to the toolkit mechanism it maps to; validation here
    # only checks the shape. The smoke gate always starts fresh --
    # its report must stay comparable across runs.
    resume_from = value.get('resume_from')
    if resume_from is not None:
        if not isinstance(resume_from, str) or not resume_from.strip():
            raise ValueError('resume_from must name a training job, a catalog LoRA, or a checkpoint path')
        if smoke:
            raise ValueError('The smoke test always starts fresh; continue-from applies to full runs')
        params['resume_from'] = resume_from.strip()
    return params


def inspect_dataset(root, name):
    """Keeper/caption census for one dataset folder; never raises on gaps."""
    folder = Path(root) / 'datasets' / name
    images, missing = [], []
    if folder.is_dir():
        for file in sorted(folder.iterdir()):
            if file.suffix.lower() in IMAGE_EXTS:
                images.append(file.name)
                if not file.with_suffix('.txt').is_file(): missing.append(file.name)
    return dict(name=name, path=str(folder), images=len(images), captioned=len(images) - len(missing),
                missing_captions=missing, ok=bool(images) and not missing)


def list_datasets(root):
    base = Path(root) / 'datasets'
    if not base.is_dir(): return []
    return [inspect_dataset(root, p.name) for p in sorted(base.iterdir()) if p.is_dir()]


def build_yaml(params, dataset_path, output_path):
    """The AI-Toolkit recipe as data, one template per trainer arch.

    The Qwen template is the incumbent profile and its output is
    byte-locked by a golden regression test: a new arch enters as
    its own template, never by editing the proven text.
    """
    if params.get('arch') == 'sdxl':
        return _build_yaml_sdxl(params, dataset_path, output_path)
    return _build_yaml_qwen(params, dataset_path, output_path)


def _build_yaml_qwen(params, dataset_path, output_path):
    """The proven Qwen-Image recipe; mirrors nyxie-ai-toolkit.yaml.

    Sampling is DISABLED in every run this template writes,
    production and smoke alike (train.disable_sampling -- the
    pinned toolkit's native switch, config_modules.py:567).
    Diagnosis (2026-12-25, job 24860df0): the toolkit generates
    sample batches on the training-resident model -- a baseline
    batch before the loop, a batch at every sample_every boundary,
    and a final batch after the last save that ignores
    sample_every -- and on a fully committed 8GB card those batches
    crawl through offload/paging (~78 min/sample at a boundary vs
    ~10 min on a fresh card), reading exactly like a wedged run.
    The switch suppresses all three batches at once. Samples are
    not a deliverable -- checkpoints are -- and no report reads
    them: the smoke verdict is steps/time/temp/OOM plus the
    checkpoint the run wrote, and a 20-step LoRA's samples carry
    no identity signal anyway (2026-12-22 A/B/C test). One
    sampling posture for every Studio run also keeps the smoke
    exercising the recipe production actually runs.
    """
    trigger = params['trigger']; buckets = ', '.join(str(b) for b in params['buckets'])
    # Warm start (continue-from a LoRA file): the toolkit's network
    # config takes pretrained_lora_path and initializes the network
    # from that file. A true resume does NOT appear in the YAML --
    # it works by pointing training_folder at the prior job's output
    # folder (start() passes it as output_path), where the toolkit
    # finds its own latest checkpoint and optimizer state.
    pretrained = ''
    if params.get('resume_mode') == 'pretrained':
        pretrained = f"\n        pretrained_lora_path: {params['resume_path']}"
    prompts = [f'{trigger}, nude, hands behind back, neon streamer room, photorealistic',
               f'{trigger}, tight red dress, hands behind back, photorealistic',
               'a woman in a red dress, photorealistic']
    prompt_lines = '\n'.join(f'          - "{p}"' for p in prompts)
    return f"""job: extension
config:
  name: {trigger}-qwen21
  process:
    - type: sd_trainer
      training_folder: {output_path}
      device: cuda:0
      trigger_word: {trigger}
      network:
        type: lora
        linear: {params['rank']}
        linear_alpha: {params['rank']}{pretrained}
      save:
        dtype: float16
        save_every: {params['save_every']}
        max_step_saves_to_keep: 8
      datasets:
        - folder_path: {dataset_path}
          caption_ext: txt
          caption_dropout_rate: 0.05
          shuffle_tokens: false
          cache_latents_to_disk: true
          resolution: [{buckets}]
      train:
        batch_size: {params['batch']}
        steps: {params['steps']}
        disable_sampling: true
        gradient_accumulation: 1
        train_unet: true
        train_text_encoder: false
        gradient_checkpointing: true
        noise_scheduler: flowmatch
        timestep_type: shift
        optimizer: adamw8bit
        lr: {params['lr']}
        ema_config: {{use_ema: false}}
        dtype: bf16
        cache_text_embeddings: true
      model:
        name_or_path: {params['model']}
        arch: {params['arch']}
        quantize: true
        qtype: convrot8
        quantize_te: true
        qtype_te: convrot8
        low_vram: true
        model_kwargs: {{rgba: false}}
      sample:
        sampler: flowmatch
        sample_every: {params['sample_every']}
        width: 832
        height: 1216
        prompts:
{prompt_lines}
        seed: {params['sample_seed']}
        walk_seed: false
        guidance_scale: 3
        sample_steps: 25
"""


def _build_yaml_sdxl(params, dataset_path, output_path):
    """The SDXL profile (PR #76): the house recipe retargeted at the
    pinned toolkit's legacy SDXL trainer (arch: sdxl).

    Every difference from the Qwen template is the arch's own, from
    the pinned toolkit source (2026-12-25 spike, SPIKE.md): the base
    is the installed RealVisXL single file, which the legacy model
    loads via from_single_file because name_or_path is an existing
    file; SDXL is epsilon-prediction, so noise_scheduler and the
    sampler take the pinned ddpm defaults (config_modules.py:383,84)
    instead of the Qwen profile's flowmatch/shift overrides; and the
    Qwen-only model keys (quantize/qtype convrot8, quantize_te,
    model_kwargs rgba) are absent -- the legacy SDXL model does not
    consume them. The shared recipe rides along unchanged: low_vram,
    adamw8bit, cached latents + cached text embeddings, gradient
    checkpointing, UNet-only (train_text_encoder: false), warm start
    via network.pretrained_lora_path. Saves land in the same
    <name>_<step> + bare-final forms the checkpoint collection
    already parses, under the '-sdxl' config name so Qwen and SDXL
    checkpoints never collide. Sampling is disabled exactly as in
    the Qwen template (train.disable_sampling, same toolkit switch)
    -- the crawl the 2026-12-25 diagnosis measured is profile-
    independent: same toolkit sample path, same 8GB card. For this
    profile it matters even more in the smoke, whose stepping is
    seconds-scale: an enabled sample batch would dominate the
    gate's wall time while answering nothing the verdict asks.
    """
    trigger = params['trigger']; buckets = ', '.join(str(b) for b in params['buckets'])
    pretrained = ''
    if params.get('resume_mode') == 'pretrained':
        pretrained = f"\n        pretrained_lora_path: {params['resume_path']}"
    prompts = [f'{trigger}, nude, hands behind back, neon streamer room, photorealistic',
               f'{trigger}, tight red dress, hands behind back, photorealistic',
               'a woman in a red dress, photorealistic']
    prompt_lines = '\n'.join(f'          - "{p}"' for p in prompts)
    return f"""job: extension
config:
  name: {trigger}-sdxl
  process:
    - type: sd_trainer
      training_folder: {output_path}
      device: cuda:0
      trigger_word: {trigger}
      network:
        type: lora
        linear: {params['rank']}
        linear_alpha: {params['rank']}{pretrained}
      save:
        dtype: float16
        save_every: {params['save_every']}
        max_step_saves_to_keep: 8
      datasets:
        - folder_path: {dataset_path}
          caption_ext: txt
          caption_dropout_rate: 0.05
          shuffle_tokens: false
          cache_latents_to_disk: true
          resolution: [{buckets}]
      train:
        batch_size: {params['batch']}
        steps: {params['steps']}
        disable_sampling: true
        gradient_accumulation: 1
        train_unet: true
        train_text_encoder: false
        gradient_checkpointing: true
        noise_scheduler: ddpm
        optimizer: adamw8bit
        lr: {params['lr']}
        ema_config: {{use_ema: false}}
        dtype: bf16
        cache_text_embeddings: true
      model:
        name_or_path: {params['model']}
        arch: sdxl
        low_vram: true
      sample:
        sampler: ddpm
        sample_every: {params['sample_every']}
        width: 832
        height: 1216
        prompts:
{prompt_lines}
        seed: {params['sample_seed']}
        walk_seed: false
        guidance_scale: 7
        sample_steps: 25
"""


def parse_progress(line, expected_total=None):
    """The last credible (step, total) in a trainer output chunk, or None.

    The trainer's progress bar (tqdm) rewrites one terminal line with
    carriage returns, so a single chunk read from the pipe holds many
    bar states back to back; the FIRST match in it is the stalest, not
    the newest. The original search() anchored on that first match and
    the 2026-12-22 smoke report froze at step 3 of 20 (sec_per_step
    6337.91 against a 19,014 s wall). Take the last match instead, and
    when the caller knows the run's configured total, reject bars
    with any other total: sampling (25 steps) and latent caching
    (dataset-sized totals) interleave with the training bar and would
    otherwise clobber the step count.
    """
    found = None
    for match in STEP_RE.finditer(line or ''):
        step, total = int(match.group(1)), int(match.group(2))
        if 0 < total and step <= total and (expected_total is None or total == expected_total):
            found = (step, total)
    return found


def safetensors_training_step(path):
    """The step AI-Toolkit embedded in a checkpoint's metadata, or None.

    Every save stamps the file with training_info.step in the
    safetensors header. It is the only step a bare-named final save
    carries, and the ground truth the smoke report reconciles
    against. Reads just the header; never raises.
    """
    try:
        with open(path, 'rb') as handle:
            raw = handle.read(8)
            if len(raw) < 8: return None
            (size,) = struct.unpack('<Q', raw)
            if size <= 0 or size > 64 * 1024 * 1024: return None
            header = json.loads(handle.read(size))
        info = (header.get('__metadata__') or {}).get('training_info')
        if not info: return None
        step = json.loads(info).get('step')
        return int(step) if isinstance(step, (int, float)) and not isinstance(step, bool) else None
    except Exception:
        return None


def safetensors_metadata(path):
    """The __metadata__ dict stamped into a safetensors header
    ({} when the file is not a readable safetensors or carries
    none). Header-only read in the safetensors_training_step
    pattern: never raises."""
    try:
        with open(path, 'rb') as handle:
            raw = handle.read(8)
            if len(raw) < 8: return {}
            (size,) = struct.unpack('<Q', raw)
            if size <= 0 or size > 64 * 1024 * 1024: return {}
            header = json.loads(handle.read(size))
        meta = header.get('__metadata__')
        return meta if isinstance(meta, dict) else {}
    except Exception:
        return {}


def checkpoint_step(path):
    """A checkpoint's training step: the _NNNNNNNNN filename suffix
    when the save carried one, else the embedded training metadata.
    Never guess from other trailing digits -- the bare final save of
    the proven recipe is named '<trigger>-qwen21', whose '21' is the
    model name, not a step (the old trailing-digit parse reported
    exactly that as 'step 21')."""
    match = re.search(r'_(\d+)$', Path(path).stem)
    if match: return int(match.group(1))
    if Path(path).suffix.lower() == '.safetensors': return safetensors_training_step(path)
    return None


def latest_checkpoint_step(output):
    steps = [row['step'] for row in collect_outputs(output)['checkpoints'] if row['step'] is not None]
    return max(steps) if steps else None


def collect_outputs(output):
    """Checkpoints (.safetensors) + sample previews found under a job output."""
    output = Path(output); checkpoints, samples = [], []
    if output.is_dir():
        for file in sorted(output.rglob('*.safetensors')):
            checkpoints.append(dict(name=file.name, path=str(file), rel=str(file.relative_to(output)), step=checkpoint_step(file),
                                    bytes=file.stat().st_size))
        for file in sorted(output.rglob('*')):
            if file.is_file() and file.suffix.lower() in IMAGE_EXTS and 'sample' in str(file.parent).lower():
                match = re.search(r'_(\d+)$', file.stem)
                samples.append(dict(name=file.name, path=str(file), rel=str(file.relative_to(output)), step=int(match.group(1)) if match else None))
    for row in checkpoints: row['samples'] = [s for s in samples if s['step'] == row['step']]
    return dict(checkpoints=checkpoints, samples=samples)


def toolkit_status(root):
    root = Path(root); stamp_file = root / 'toolkit' / 'install-stamp.json'
    stamp = None
    if stamp_file.is_file():
        try: stamp = json.loads(stamp_file.read_text(encoding='utf-8'))
        except ValueError: stamp = None
    installed = bool(stamp and stamp.get('commit') == TOOLKIT['commit']
                     and (root / 'toolkit' / 'run.py').is_file()
                     and (root / 'venv').exists())
    return dict(installed=installed, commit=TOOLKIT['commit'], repo=TOOLKIT['repo'],
                archive_sha256=stamp.get('archive_sha256') if stamp else None,
                venv=str(root / 'venv'), toolkit=str(root / 'toolkit'))


def install_toolkit(root, opener=None, runner=subprocess.run):
    """Idempotent install hook: pinned archive -> toolkit/, venv beside it.

    Downloads only when the stamp/commit do not already match; the archive
    SHA256 is recorded in the stamp and re-verified on every later call.
    """
    root = Path(root); status = toolkit_status(root)
    if status['installed']:
        stamp = json.loads((root / 'toolkit' / 'install-stamp.json').read_text(encoding='utf-8'))
        archive = root / 'downloads' / 'ai-toolkit.zip'
        if archive.is_file() and digest(archive) != stamp['archive_sha256']:
            raise ValueError('AI-Toolkit archive no longer matches its install stamp; refusing to run it')
        python = Path(status['venv']) / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        if not _torch_flavor_ok(python, runner):
            # The stamp matches but the venv's torch is not the
            # pinned CUDA flavor -- a CPU-only build satisfied the
            # version pin on some earlier install and nothing ever
            # re-judged it. Repair it in place (the functional-
            # satisfaction pattern, same as the install path below)
            # instead of returning already-installed over a venv
            # whose first CUDA step would fail.
            _install_torch_stack(python, runner, force=True)
            verify_training_imports(python, runner)
            if not _torch_flavor_ok(python, runner):
                raise ValueError('Training venv torch is not the pinned CUDA build '
                                 '(torch.version.cuda is empty) even after a forced '
                                 'reinstall of the pinned stack; refusing to call '
                                 'the install done')
        return dict(status, state='already-installed')
    import urllib.request
    opener = opener or urllib.request.urlopen
    archive = root / 'downloads' / 'ai-toolkit.zip'; archive.parent.mkdir(parents=True, exist_ok=True)
    with opener(TOOLKIT['url'], timeout=120) as response: data = response.read()
    sha = hashlib.sha256(data).hexdigest(); archive.write_bytes(data)
    stage = root / 'toolkit.partial'
    if stage.exists(): shutil.rmtree(stage)
    stage.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf: zf.extractall(stage)
    inner = next((p for p in stage.iterdir() if p.is_dir()), None)
    if inner is None or not (inner / 'run.py').is_file(): raise ValueError('AI-Toolkit archive has no run.py')
    target = root / 'toolkit'
    if target.exists(): shutil.rmtree(target)
    os.replace(inner, target); shutil.rmtree(stage, ignore_errors=True)
    atomic(target / 'install-stamp.json', dict(commit=TOOLKIT['commit'], archive_sha256=sha, installed_at=time.time()))
    venv = root / 'venv'
    if not venv.exists():
        runner([sys.executable, '-m', 'venv', str(venv)], check=True)
    python = venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    runner([str(python), '-m', 'pip', 'install', '--disable-pip-version-check',
            '-r', str(target / 'requirements.txt'), 'psutil'], check=True)
    # INSTALL_FIXLIST #14: the requirements resolve above cannot be
    # trusted to land a working torch stack (unpinned torch, missing
    # torchaudio -- see TORCH_STACK). Pin the stack from the CUDA
    # index AFTER the requirements, exactly as the field fix did,
    # then prove the venv imports before calling the install done.
    _install_torch_stack(python, runner)
    if not _torch_flavor_ok(python, runner):
        # pip judged the pin by version alone: the requirements
        # resolve (or a pre-existing venv) already held a CPU-only
        # torch of the pinned version, so the plain stack install
        # above was a no-op and the wrong flavor is still in place
        # -- the PR #62 deployment defect, second site. Force the
        # reinstall so the CUDA build actually lands.
        _install_torch_stack(python, runner, force=True)
    verify_training_imports(python, runner)
    if not _torch_flavor_ok(python, runner):
        raise ValueError('Training venv torch is not the pinned CUDA build '
                         '(torch.version.cuda is empty) even after a forced '
                         'reinstall of the pinned stack; refusing to call '
                         'the install done')
    return dict(toolkit_status(root), state='installed', archive_sha256=sha)


def verify_training_imports(python, runner=subprocess.run):
    """Fail the install, not the first training run, on a broken venv.

    Runs the imports the trainer itself needs (INSTALL_FIXLIST #14)
    in the new venv; a non-zero exit raises, so the installer marks
    the training runtime degraded with this message attached.
    """
    result = runner([str(python), '-c', TRAINING_IMPORT_CHECK], check=False)
    if result is not None and getattr(result, 'returncode', 0):
        raise ValueError(f'Training venv failed its import check ({TRAINING_IMPORT_CHECK}); '
                         'the pinned torch stack did not land cleanly')


def catalog(root):
    path = Path(root) / 'catalog.json'
    try: return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError): return []


def act_registry(root):
    """The act registry (PR #141): act name -> an ordered
    list of {id, scale} LoRA entries, held as DATA in
    acts.json beside the LoRA catalog in the same
    training root -- a new act is a registry edit, never
    a code change. A missing file is an empty registry
    (no acts named yet). A file that exists but cannot
    be read, or is not a JSON object, is a stated
    ValueError: a broken registry must not masquerade
    as 'every act is unknown'."""
    path = Path(root) / 'acts.json'
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ValueError('the act registry (%s) could not be read: %s' % (path, exc))
    if not isinstance(data, dict):
        raise ValueError('the act registry (%s) must be a JSON object mapping act names to ordered {id, scale} lists' % (path))
    return data


def resolve_act(root, name):
    """The ordered {id, scale} entries a registered act
    names, or a stated ValueError naming the act and the
    registry's own names. Entry-level validation (shape,
    scales, catalog resolution, SHA) is the queue's
    stack resolver's job, downstream of the expansion
    this feeds -- the registry is data, the resolver
    here only vouches that the act exists."""
    registry = act_registry(root)
    if name not in registry:
        names = ', '.join(sorted(registry))
        raise ValueError('unknown act %r (the act registry names: %s)' % (name, names if names else 'none yet'))
    return registry[name]


def _job_folder_for(checkpoint):
    """The training job folder a checkpoint belongs to: checkpoints
    live in <job>/output/, so the job folder is the parent of an
    'output' directory, else the checkpoint's own folder."""
    folder = Path(checkpoint).parent
    return folder.parent if folder.name == 'output' else folder


def _recorded_arch(checkpoint):
    """The trainer arch that produced a checkpoint, from the
    producing job's own records -- never guessed.

    A Studio training job writes two records that name its profile:
    the generated config.yaml in the job folder (its model block
    carries 'arch: <profile>') and the job row (settings / training
    params carry the same key). When neither survives, the
    checkpoint file's own ai-toolkit metadata is the last witness:
    ss_base_model_version 'qwen_image_2' is the value the real
    Qwen saves carry (verified against the promoted nyxieprime-500
    file's header, 2026-12-25); any other value is NOT mapped --
    an arch that cannot be evidenced stays None.
    """
    job_folder = _job_folder_for(checkpoint)
    try:
        text = (job_folder / 'config.yaml').read_text(encoding='utf-8')
        match = re.search(r'^\s*arch:\s*([A-Za-z0-9_]+)\s*$', text, re.M)
        if match: return match.group(1)
    except OSError:
        pass
    try:
        from studio_files import read_json
        row = read_json(job_folder / 'job.json')
        arch = (row.get('settings') or {}).get('arch') \
            or ((row.get('training') or {}).get('params') or {}).get('arch')
        if arch: return arch
    except (OSError, ValueError):
        pass
    if safetensors_metadata(checkpoint).get('ss_base_model_version') == 'qwen_image_2':
        return 'qwen_image_2'
    return None


def _entry_arch(entry):
    """A catalog entry's arch: the value promote() recorded, else
    inferred from the producing job's records via the entry's
    source checkpoint, else from the promoted file's own header
    metadata (the copy is byte-identical, so its stamped metadata
    survives even when the job folder is gone). None when no
    record anywhere evidences it."""
    if entry.get('arch'): return entry['arch']
    if entry.get('source'):
        arch = _recorded_arch(entry['source'])
        if arch: return arch
    if entry.get('path'):
        if safetensors_metadata(entry['path']).get('ss_base_model_version') == 'qwen_image_2':
            return 'qwen_image_2'
    return None


def promote(root, checkpoint, name=None, arch=None):
    """Copy one job checkpoint into the Studio LoRA catalog, SHA-pinned.

    The entry records the trainer arch that produced it (PR #81):
    an explicit arch wins, else the producing job's own records
    name it (see _recorded_arch). Generation resolves per route
    and refuses a cross-arch LoRA by name, so the record is what
    keeps a Qwen LoRA out of an SDXL job (and vice versa) at
    dispatch instead of inside an attachment. An arch that no
    record evidences is stored as None, honestly unrecorded --
    resolve_catalog_lora states the legacy rule for those.
    """
    root = Path(root); source = Path(checkpoint)
    if source.suffix.lower() != '.safetensors' or not source.is_file():
        raise ValueError('Choose an existing .safetensors checkpoint')
    if not source.resolve().is_relative_to(root.parent.resolve()):
        raise ValueError('Checkpoint must come from a Studio training job')
    if arch is not None and arch not in PROFILES:
        raise ValueError('arch must be one of: ' + ', '.join(sorted(PROFILES)))
    name = name or source.stem
    if not NAME_RE.fullmatch(name): raise ValueError('Catalog name must be lowercase letters, digits, - or _')
    target_dir = root / 'loras'; target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / (name + '.safetensors')
    if target.exists() and digest(target) != digest(source):
        raise ValueError('A different LoRA already uses this catalog name; no overwrite performed')
    if not target.exists(): shutil.copyfile(source, target)
    entry = dict(id=name, name=name, path=str(target), sha256=digest(target),
                 bytes=target.stat().st_size, source=str(source), promoted_at=time.time(),
                 arch=arch or _recorded_arch(source))
    rows = [r for r in catalog(root) if r['id'] != name] + [entry]
    atomic(root / 'catalog.json', rows)
    return entry


def resolve_catalog_lora(root, lora_id, arch=None):
    """Resolve a promoted catalog LoRA id to its file, SHA-verified.

    The generation side (SDXL trained-LoRA jobs, PR #77; Qwen
    trained-LoRA jobs, PR #81) names a LoRA by catalog id ONLY --
    never a raw path from a job payload. The resolver reads the
    same catalog promote() writes: an unknown id, a recorded file
    that has gone missing, or a file whose bytes no longer hash
    to the SHA promote() pinned are stated ValueErrors, raised
    before any generation is attempted. A LoRA whose provenance
    cannot be verified is never loaded quietly on the catalog's
    say-so; the returned entry is the catalog row itself (id,
    path, sha256, bytes, source).

    When the caller names its route's trainer arch, the entry's
    arch must match it (PR #81 arch guard): a recorded or
    job-record-inferred arch that differs is a stated refusal --
    a Qwen-trained LoRA named on an SDXL job (or the reverse)
    dies here, named, instead of late inside an attachment.
    Entries promoted before the arch record existed carry none:
    inference from the producing job's records runs first (see
    _entry_arch), and what stays unknown after that is read as
    LEGACY QWEN -- every pre-guard catalog entry in existence was
    promoted from a Qwen run, the only trainer that had shipped
    when those entries were made -- so the Qwen route resolves
    it, while the SDXL route refuses it by name: an SDXL-trained
    LoRA always has a producing record to infer from, and an
    unrecorded one is fixed by re-promoting its checkpoint (the
    promote records the arch) or by recording "arch" in the
    catalog entry. Callers that pass no arch keep the pre-#81
    behavior exactly.
    """
    if not isinstance(lora_id, str) or not lora_id:
        raise ValueError('lora must name a training-catalog LoRA id')
    for entry in catalog(root):
        if entry.get('id') == lora_id:
            if arch is not None:
                known = _entry_arch(entry)
                if known is not None and known != arch:
                    raise ValueError(
                        'catalog LoRA %r was trained for arch %r, not %r; '
                        'refusing to load it on the wrong route'
                        % (lora_id, known, arch))
                if known is None and arch != 'qwen_image_2':
                    raise ValueError(
                        'catalog LoRA %r records no architecture and none '
                        'can be inferred from its training job; refusing '
                        'it on the %r route -- re-promote the checkpoint '
                        'from its training job folder (promote records '
                        'the arch) or record "arch" in the catalog entry'
                        % (lora_id, arch))
            path = Path(entry['path'])
            if not path.is_file():
                raise ValueError(
                    'catalog LoRA %r is recorded but its file is '
                    'missing: %s' % (lora_id, path))
            actual = digest(path)
            # Case-normalized on both sides (Eli's ruling,
            # 2026-12-29): a hex digest is the same bytes in
            # either case, and hand-written catalog rows arrive
            # pasted from tools like Get-FileHash that print
            # UPPERCASE -- the check keeps its teeth (the bytes
            # must BE the pinned hash) and loses the case trap.
            if actual.lower() != str(entry.get('sha256') or '').lower():
                raise ValueError(
                    'catalog LoRA %r failed SHA-256 verification '
                    '(catalog pins %s, the file hashes %s); refusing '
                    'to load bytes the catalog did not pin'
                    % (lora_id, entry.get('sha256'), actual))
            return dict(entry)
    raise ValueError(
        'unknown training-catalog LoRA id %r (promote a training '
        'checkpoint into the catalog first)' % (lora_id,))


class TrainingService:
    def __init__(self, root, thermal=None, log=None, popen=subprocess.Popen, psutil_module='auto', models=None):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self.thermal = thermal; self.log = log or (lambda *a, **k: None)
        self.popen = popen
        # The Studio model registry (studio_models.Models), used only
        # to resolve the SDXL profile's catalog-id base model to its
        # installed file at start; the Qwen profile never touches it.
        self.models = models
        if psutil_module == 'auto':
            try: import psutil; psutil_module = psutil
            except ImportError: psutil_module = None
        self.psutil = psutil_module
        self.jobs = {}; self.lock = threading.RLock()

    def status(self):
        # Act registry (PR #142): the client read path --
        # the same data dispatch resolves (PR #141), in
        # the registry's own shape, so the act picker
        # binds to the live definitions instead of a
        # page-local copy that would drift. Status is
        # fail-soft everywhere, so a broken registry
        # degrades HERE to an empty map plus a stated
        # marker naming the fault; dispatch keeps the
        # hard edge (resolve_act raises there, as built)
        # -- refusal belongs at dispatch, the status read
        # names the fault and serves the rest.
        try:
            acts = act_registry(self.root); acts_error = None
        except ValueError as exc:
            acts = {}; acts_error = str(exc)
        result = dict(defaults=dict(DEFAULTS), smoke_steps=SMOKE_STEPS,
                    gate='Smoke test (20 steps) is the go/no-go gate for a full run: 8GB VRAM is marginal and no full run should start without a clean smoke report.',
                    datasets=list_datasets(self.root), toolkit=toolkit_status(self.root),
                    catalog=catalog(self.root), acts=acts,
                    active={id: dict(status=j['row'].get('status'), step=j['step'], total=j['total'])
                            for id, j in self.jobs.items()})
        if acts_error is not None:
            result['acts_error'] = acts_error
        return result

    def _sensor_temp(self, force=False):
        if self.thermal is None: return None
        reading = self.thermal.sensor.read(force=force)
        return reading['temp_c'] if reading else None

    def _resolve_resume(self, resume_from, job_file):
        """Map a continue-from reference to (mode, target).

        'resume' -- a prior Studio training job (by job id): the new
        run points its training_folder at that job's output folder,
        where AI-Toolkit finds its own latest checkpoint and restores
        weights, step count and optimizer state (optimizer.pt) from
        it; train.steps is then the TOTAL step target, so nightly
        chunks are just runs with a growing total.
        'pretrained' -- a promoted catalog LoRA (by id) or a
        checkpoint path inside the Studio data tree: the generated
        config carries network.pretrained_lora_path, so the network
        initializes from those weights and step counting restarts at
        zero. The toolkit deliberately loads no training metadata
        from a pretrained LoRA, so this is a warm start, not a
        resume -- the job params record which mode a run used.
        """
        sibling = Path(job_file).parent.parent / resume_from / 'output'
        if re.fullmatch(r'[0-9a-f]{32}', resume_from) and sibling.is_dir():
            return 'resume', sibling
        for entry in catalog(self.root):
            if entry['id'] == resume_from:
                return 'pretrained', Path(entry['path'])
        source = Path(resume_from)
        if source.suffix.lower() == '.safetensors' and source.is_file() \
                and source.resolve().is_relative_to(self.root.parent.resolve()):
            return 'pretrained', source
        raise ValueError(f'Cannot continue from {resume_from!r}: not a Studio training job id, '
                         'a catalog LoRA, or a checkpoint inside the Studio data tree')

    def _resolve_sdxl_model(self, model):
        """Resolve the SDXL profile's base model to a checkpoint file.

        The pinned toolkit's legacy SDXL loader calls
        StableDiffusionXLPipeline.from_single_file when
        model.name_or_path is an existing file (and from_pretrained
        otherwise), so the recipe must carry the installed RealVisXL
        file itself -- never a catalog id or an HF repo name. An
        explicit checkpoint file passes as-is; a catalog id resolves
        through the Studio model registry, strict like generation
        (a row that is not installed, or whose file is gone, raises
        there naming the model). Anything else is refused here,
        before any config is written.
        """
        if Path(model).is_file(): return str(Path(model))
        if self.models is None:
            raise ValueError(f'SDXL base model {model!r} names a catalog checkpoint but the training '
                             'service has no model registry to resolve it against')
        from studio_models import CATALOG
        entry = CATALOG.get(model)
        if entry is None or entry.get('adapter') != 'sdxl-diffusers' or entry.get('component') != 'checkpoint':
            raise ValueError(f'SDXL training base must be an SDXL checkpoint (a catalog id such as '
                             f"'image-sdxl-realvis', or a checkpoint file path), not {model!r}")
        return self.models.resolved_entry(model)['paths'][0]

    def start(self, row, settings, job_file):
        params = validate_params(settings, smoke=bool(settings.get('smoke')))
        dataset = inspect_dataset(self.root, params['dataset'])
        if not dataset['ok']:
            raise ValueError('Dataset is not training-ready: %d images, %d missing captions'
                             % (dataset['images'], len(dataset['missing_captions'])))
        status = toolkit_status(self.root)
        if not status['installed']:
            raise ValueError('AI-Toolkit is not installed yet; run the training install first (Settings → Training)')
        temp = self._sensor_temp(force=True)
        if temp is None:
            raise ValueError('GPU temperature sensor is unreadable (nvidia-smi); training refuses to start unprotected')
        job_file = Path(job_file); folder = job_file.parent; folder.mkdir(parents=True, exist_ok=True)
        output = folder / 'output'
        if params.get('resume_from'):
            mode, target = self._resolve_resume(params['resume_from'], job_file)
            params['resume_mode'] = mode
            if mode == 'resume':
                # The toolkit resumes inside the prior job's output
                # folder; this job's own folder keeps only its
                # config + log, and its row scans the shared output
                # (checkpoints there carry absolute step numbers, so
                # old and new saves stay distinguishable).
                output = target
                start_step = latest_checkpoint_step(output)
                if start_step is None:
                    raise ValueError('The continue-from job has no checkpoint to resume from yet')
                if params['steps'] <= start_step:
                    raise ValueError(f'That run already reached step {start_step}; '
                                     'a continued run needs a larger total step target')
                params['resume_start_step'] = start_step
            else:
                params['resume_path'] = str(target)
        if params['arch'] == 'sdxl':
            # The SDXL profile's model names a catalog checkpoint;
            # the recipe needs the installed file itself (see
            # _resolve_sdxl_model). The job params record the
            # resolved path, so the job row shows what trained.
            params['model'] = self._resolve_sdxl_model(params['model'])
        config = folder / 'config.yaml'
        config.write_text(build_yaml(params, dataset['path'], str(output)), encoding='utf-8')
        python = Path(status['venv']) / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        command = [str(python), str(Path(status['toolkit']) / 'run.py'), str(config)]
        log_file = open(folder / 'trainer.log', 'ab')
        # Action correlation (PR #79): the queue row's GUID, adopted
        # from the dispatch context when the row lacks one. It rides
        # the job record and the trainer subprocess's environment,
        # and the reader/watcher threads re-enter its scope -- a
        # training run's lines stay one greppable flow.
        from studio_diagnostics import current_action
        action = row.get('action') or current_action()
        spawn_kw = {}
        if action:
            spawn_kw['env'] = dict(os.environ, STUDIO_ACTION_GUID=action)
        proc = self.popen(command, cwd=status['toolkit'], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1, **spawn_kw)
        job = dict(row=dict(id=row['id'], action=action, status='running', started=time.time(), settings=settings,
                            phase='Training', message='', progress=0),
                   action=action,
                   proc=proc, params=params, folder=folder, output=output, job_file=job_file,
                   step=params.get('resume_start_step', 0),
                   total=params['steps'], started=time.time(), peak_temp=temp,
                   suspended=False, cancelled=False, step_marks=[])
        with self.lock: self.jobs[row['id']] = job
        self._write(job)
        job['reader'] = threading.Thread(target=self._reader, args=(job, log_file), daemon=True)
        job['reader'].start()
        threading.Thread(target=self._watcher, args=(job,), daemon=True).start()
        return job['row']

    def _write(self, job):
        row = job['row']
        row['progress'] = round(100 * job['step'] / job['total'], 1) if job['total'] else 0
        row['elapsed'] = round(time.time() - job['started'])
        row['training'] = dict(step=job['step'], total=job['total'], peak_temp_c=job.get('peak_temp'),
                               suspended=job['suspended'], params=job['params'],
                               **collect_outputs(job['output']))
        atomic(job['job_file'], row)

    def _reader(self, job, log_file):
        from studio_diagnostics import action_scope
        with action_scope(job.get('action')):
            self._read(job, log_file)

    def _read(self, job, log_file):
        try:
            for line in job['proc'].stdout:
                log_file.write(line.encode('utf-8', 'replace')); log_file.flush()
                parsed = parse_progress(line, expected_total=job['total'])
                if parsed:
                    job['step'], job['total'] = parsed
                    job['step_marks'].append((time.time(), parsed[0])); self._write(job)
        except Exception as exc:
            # A dead reader loses the run's remaining progress AND its
            # log tail; silently passing made that loss invisible
            # (PR #79 logging rule: a swallowed failure is a defect).
            self.log('error', 'training',
                     'Trainer output reader failed: %s: %s' % (type(exc).__name__, exc),
                     job=job['row']['id'])
        finally: log_file.close()

    def _tree(self, job):
        if self.psutil is None: return []
        try:
            proc = self.psutil.Process(job['proc'].pid)
            return proc.children(recursive=True) + [proc]
        except Exception: return []

    def _suspend(self, job, on):
        done = False
        for proc in self._tree(job):
            try: proc.suspend() if on else proc.resume(); done = True
            except Exception: pass
        if done: job['suspended'] = on
        elif on: self.log('warning', 'training', 'GPU hot but trainer could not be suspended (psutil unavailable); letting it run', job=job['row']['id'])
        return done

    def thermal_suspend(self, job_id):
        job = self.jobs.get(job_id)
        return bool(job and not job['suspended'] and self._suspend(job, True))

    def thermal_resume(self, job_id):
        job = self.jobs.get(job_id)
        if job and job['suspended']: self._suspend(job, False)
        return bool(job)

    def _watcher(self, job):
        # Own thread: re-enter the run's action scope so the finish
        # record's lines carry the submission's GUID.
        from studio_diagnostics import action_scope
        with action_scope(job.get('action')):
            proc = job['proc']
            while proc.poll() is None:
                state = self.thermal.refresh() if self.thermal else None
                if state:
                    if state.get('temp_c') is not None:
                        job['peak_temp'] = max(job['peak_temp'] or 0, state['temp_c'])
                    if state.get('cooling') and not job['suspended']: self._suspend(job, True)
                    elif not state.get('cooling') and job['suspended']: self._suspend(job, False)
                time.sleep(2)
            self._finish(job)

    def _finish(self, job):
        # Settle before reporting: the watcher saw the process exit,
        # but the reader thread may not have drained the pipe yet --
        # the final progress lines can still be in flight, and the
        # log's tail with them. The terminal record and the smoke
        # report below read job['step'] and trainer.log, so they are
        # only truthful once the reader has reached EOF; join it
        # first. Bounded: a trainer descendant holding the pipe open
        # must not hang the finish forever -- past the bound the
        # report proceeds as it did before, with the lag logged
        # rather than silent. (PR #78 push leg, run 51732946880: a
        # completed 20-step smoke finalized at step 10 because the
        # watcher won this race on a loaded runner.)
        reader = job.get('reader')
        if reader is not None and reader is not threading.current_thread():
            reader.join(READER_DRAIN_SECONDS)
            if reader.is_alive():
                self.log('warning', 'training',
                         'Trainer output still draining %ds after exit; final report may lag the last progress line'
                         % READER_DRAIN_SECONDS, job=job['row']['id'])
        code = job['proc'].returncode
        log_text = ''
        try: log_text = (job['folder'] / 'trainer.log').read_text(encoding='utf-8', errors='replace')[-20000:]
        except OSError: pass
        elapsed = time.time() - job['started']
        row = job['row']
        if job['cancelled']: row.update(status='cancelled', message='Training cancelled')
        elif code == 0: row.update(status='completed', message='Training complete')
        else:
            row.update(status='failed', message=('GPU out of memory' if 'out of memory' in log_text.lower() else f'Trainer exited with code {code}'))
            # The failure record carries the evidence (PR #79): the
            # trainer log's tail, end-preserved -- 'exited with code
            # N' alone sent the reader digging through trainer.log
            # hoping for a miracle. The same tail rides the log event.
            tail = log_text[-4096:]
            if tail: row['error_detail'] = tail
            self.log('error', 'training', row['message'], job=row['id'],
                     details=tail or None)
        if job['params']['smoke']:
            # Reconcile the log-parsed step against the checkpoint the
            # run actually wrote: its embedded training_info step is
            # ground truth, the log parse is the fallback for runs
            # that died before any save.
            done = max(job['step'], latest_checkpoint_step(job['output']) or 0)
            per_step = elapsed / max(done, 1)
            row['training_report'] = dict(smoke=True, steps_done=done, seconds=round(elapsed, 1),
                                          # 4 decimals, not 2 (PR #97): a sub-0.005
                                          # rate rounded to 2 places files as exactly
                                          # 0.0 -- the fast-runner smoke failure. Four
                                          # places keep the zeroing threshold at
                                          # 50us/step, below any real trainer's life.
                                          sec_per_step=round(per_step, 4), peak_temp_c=job.get('peak_temp'),
                                          oom='out of memory' in log_text.lower(),
                                          projected_full_seconds=round(per_step * job['params']['full_steps']),
                                          projected_full_steps=job['params']['full_steps'],
                                          verdict='clean' if code == 0 and not job['cancelled'] else 'failed')
            row['training'].update(row['training_report'])
        row['finished'] = time.time(); self._write(job)
        with self.lock: self.jobs.pop(row['id'], None)

    def cancel(self, job_id):
        job = self.jobs.get(job_id)
        if not job: raise ValueError('Training job is not running')
        job['cancelled'] = True
        tree = self._tree(job)
        if tree:
            for proc in tree:
                try: proc.kill()
                except Exception: pass
        else:
            try: job['proc'].kill()
            except Exception: pass
        return {'ok': True}


if __name__ == '__main__':
    # Installer hook: Install-Studio.ps1 calls this with the training root
    # under Studio data; it only downloads when the stamp is stale.
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['install'])
    parser.add_argument('--root', required=True)
    args = parser.parse_args()
    print(json.dumps(install_toolkit(Path(args.root))))
