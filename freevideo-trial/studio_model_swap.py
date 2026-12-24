"""One-resident-model swap protocol for pluggable generation models.

PR 1 of the Pluggable Models Program (SPEC:
~/workspace/studio-plugin-models/SPEC.md). The Studio's 8GB card can
hold exactly one generation model at a time. A job names a model_id;
before the job runs, ModelResidency.ensure() guarantees that model --
and only that model -- is resident:

  1. If the requested model is already resident and ready, do nothing
     (swap on demand only; reloads cost minutes, gratuitous swapping
     is its own bug).
  2. If a different model is resident, unload it.
  3. Probe free VRAM (nvidia-smi, the same discipline as
     studio_queue.available_gpu) and require footprint + safety
     margin. The unload is never assumed to have worked: if the VRAM
     did not come back, the job fails clean here, before any load.
  4. Load the requested model through its engine adapter.
  5. Cheap readiness check. A model that loads but is not ready is
     unloaded again and the job fails clean with the reason.

Any failure raises SwapError with a stated reason; the queue turns it
into a clean job failure. Nothing here ever lets a job start against
an unverified residency, so a swap can never OOM mid-generation.

Adapters: an adapter knows how to load/unload one engine family's
model and answer ready(). ManagedAdapter covers engines whose packs
load inside their own service (the Qwen image route, H3 video): the
residency bookkeeping applies, the service keeps loading its own
weights exactly as before -- the champion route is untouched.
SdxlAdapter is the diffusers-class SDXL plugin from PR 1.

CPU only in tests: residency is exercised with lightweight fake
adapters at the adapter boundary and an injected VRAM probe; the
state machine, VRAM gating, readiness and fail-clean paths are real.
"""
import subprocess

SAFETY_MIB = 1024


class SwapError(RuntimeError):
    """A model swap that failed clean, with the reason stated."""


def probe_free_vram_mib():
    """Free VRAM in MiB via nvidia-smi; SwapError when unprobeable."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.total,memory.used',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        total, used = map(float, result.stdout.strip().splitlines()[0]
                          .split(','))
    except Exception as exc:
        raise SwapError('cannot probe free VRAM: %s' % exc)
    return int(total - used)


def build_prompt(prompt, style='natural', prefix=None):
    """Normalize a prompt for the SDXL adapter's two prompt styles.

    'tags': comma-separated tag list -- whitespace collapsed, empty
    tags dropped, duplicates removed keeping order. 'natural': the
    sentence passes through with whitespace collapsed. Tag style is
    half the SDXL adherence win (Pony/Illustrious-class checkpoints
    are trained on it); natural language stays first-class for
    photoreal finetunes that read sentences.

    prefix is a DECLARED per-entry prompt-style option (the catalog
    entry's prompt_defaults.prefix -- e.g. Pony's score_9..score_4
    string): in tags mode, its tags are prepended when not already
    present. It comes from the catalog, is surfaced via the
    registry, and is applied only when the caller passes the loaded
    entry's declared defaults -- never hard-coded here and never
    applied silently to a caller's own style choice.
    """
    text = ' '.join(str(prompt or '').split())
    if style == 'tags':
        tags = []
        for tag in text.split(','):
            tag = tag.strip()
            if tag and tag not in tags:
                tags.append(tag)
        if prefix:
            head = []
            for tag in str(prefix).split(','):
                tag = ' '.join(tag.split())
                if tag and tag not in head:
                    head.append(tag)
            tags = head + [tag for tag in tags if tag not in head]
        return ', '.join(tags)
    if style != 'natural':
        raise SwapError('unknown prompt style: %r' % (style,))
    return text


# The FaceID Plus v2 component's two files (catalog-pinned names in
# h94/IP-Adapter-FaceID): the adapter weights and the companion LoRA
# that ships WITH the component (diffusers loads Plus v2 with it).
FACEID_WEIGHT = 'ip-adapter-faceid-plusv2_sdxl.bin'
FACEID_LORA = 'ip-adapter-faceid-plusv2_sdxl_lora.safetensors'


def ip_adapter_target(path):
    """Resolve an installed IP-Adapter FaceID component path to
    (folder, weight_name, companion_lora_name_or_None).

    The component's installed record path is its primary weights
    file; the companion LoRA is its sibling in the same install
    folder. A folder path (multi-file install rooted at the folder)
    resolves the same way. Pure path logic -- unit-testable with no
    torch/diffusers present.
    """
    from pathlib import Path
    p = Path(path)
    if p.is_dir():
        lora = p / FACEID_LORA
        return str(p), FACEID_WEIGHT, (FACEID_LORA if lora.is_file()
                                       else None)
    lora = p.parent / FACEID_LORA
    return str(p.parent), p.name, (FACEID_LORA if lora.is_file()
                                   else None)


class ManagedAdapter:
    """Engines whose packs load inside their own service (champion
    routes). Residency bookkeeping only; load/unload are no-ops so
    existing behavior is bit-for-bit unchanged."""

    def __init__(self):
        self.loaded = None

    def load(self, model_id, entry):
        self.loaded = model_id

    def unload(self, model_id):
        if self.loaded == model_id:
            self.loaded = None

    def ready(self, model_id):
        return self.loaded == model_id


class SdxlAdapter:
    """diffusers-class SDXL plugin (PR 1).

    Loads a single-file or diffusers-folder SDXL checkpoint with
    model CPU offload and text encoders pinned to CPU first, the
    combination that fits SDXL fp16 on an 8GB card. Identity is
    reference-driven: IP-Adapter FaceID weights load when the job
    supplies a reference image (phase-1 identity; Qwen LoRAs do not
    transfer to SDXL and are never consulted here). Pose comes from
    the OpenPose ControlNet when a pose image is supplied. No LoRA
    support, by program scope.

    All heavy imports are lazy, inside load(): this module imports
    clean on machines (and CI) with no torch/diffusers installed, and
    a missing checkpoint or missing stack fails as a SwapError with
    the remedy stated, never as an import-time crash.
    """

    def __init__(self):
        self.pipe = None
        self.loaded = None
        self.ip_loaded = False
        self.controlnet_loaded = False
        self.prompt_defaults = {}
        self.clip_skip = None

    def _checkpoint_path(self, entry):
        for path in entry.get('paths') or []:
            if path:
                return path
        raise SwapError(
            'SDXL checkpoint is not installed: this entry carries no '
            'installed checkpoint path (generation-time resolution '
            'supplies it from the catalog install records; install '
            'the checkpoint in Settings → Models first)')

    def load(self, model_id, entry):
        checkpoint = self._checkpoint_path(entry)
        from pathlib import Path
        if not Path(checkpoint).exists():
            raise SwapError('SDXL checkpoint path is missing: %s'
                            % checkpoint)
        try:
            import torch
            from diffusers import (StableDiffusionXLPipeline,
                                   StableDiffusionXLControlNetPipeline,
                                   ControlNetModel)
        except Exception as exc:
            raise SwapError('SDXL stack unavailable (torch/diffusers): '
                            '%s' % exc)
        loader = (entry.get('loader') or {})
        try:
            controlnet = None
            cn_path = (entry.get('components') or {}).get(
                'controlnet-openpose')
            if cn_path and Path(cn_path).exists():
                controlnet = ControlNetModel.from_pretrained(
                    cn_path, torch_dtype=torch.float16)
            pipe_cls = (StableDiffusionXLControlNetPipeline
                        if controlnet else StableDiffusionXLPipeline)
            kwargs = dict(torch_dtype=torch.float16, use_safetensors=True)
            if controlnet:
                kwargs['controlnet'] = controlnet
            if Path(checkpoint).is_file():
                self.pipe = pipe_cls.from_single_file(checkpoint,
                                                      **kwargs)
            else:
                self.pipe = pipe_cls.from_pretrained(checkpoint,
                                                     **kwargs)
            # 8GB discipline: text encoders stay on CPU, the rest of
            # the model offloads per-module instead of all-resident.
            if loader.get('text_encoders') == 'cpu':
                self.pipe.text_encoder.to('cpu')
                self.pipe.text_encoder_2.to('cpu')
            self.pipe.enable_model_cpu_offload()
            self.controlnet_loaded = controlnet is not None
            ip_path = (entry.get('components') or {}).get(
                'ip-adapter-faceid')
            if ip_path and Path(ip_path).exists():
                folder, weight_name, lora_name = ip_adapter_target(
                    ip_path)
                self.pipe.load_ip_adapter(
                    folder, subfolder='', weight_name=weight_name)
                if lora_name:
                    # The companion LoRA ships with the FaceID
                    # component itself; Plus v2 loads with it.
                    self.pipe.load_lora_weights(
                        folder, weight_name=lora_name)
                self.ip_loaded = True
            self.prompt_defaults = entry.get('prompt_defaults') or {}
            loader_opts = entry.get('loader') or {}
            self.clip_skip = loader_opts.get('clip_skip')
        except SwapError:
            raise
        except Exception as exc:
            self.pipe = None
            raise SwapError('SDXL load failed: %s' % exc)
        self.loaded = model_id

    def unload(self, model_id):
        self.pipe = None
        self.ip_loaded = False
        self.controlnet_loaded = False
        self.prompt_defaults = {}
        self.clip_skip = None
        if self.loaded == model_id:
            self.loaded = None
        try:
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def ready(self, model_id):
        return self.pipe is not None and self.loaded == model_id

    def generate(self, prompt, negative_prompt='', style=None,
                 reference_image=None, pose_image=None, steps=25,
                 seed=None, width=1024, height=1024):
        """One SDXL generation through the resident pipeline.

        reference_image -> IP-Adapter FaceID identity (the adapter
        must have its FaceID weights installed; a reference with no
        weights is a stated failure, never a silent identity-less
        generation). pose_image -> OpenPose ControlNet conditioning.

        style=None means the loaded entry's declared prompt defaults
        are in force (prompt_defaults from the catalog: RealVisXL is
        natural-first; Pony is tags-first with its declared score
        prefix, applied by build_prompt in tags mode). An explicit
        style is the caller's own choice and gets NO entry prefix.
        The entry's loader clip_skip (Pony requires 2) is forwarded
        to the pipeline call.
        """
        if not self.ready(self.loaded):
            raise SwapError('SDXL generate called with no resident '
                            'pipeline')
        prefix = None
        if style is None:
            style = self.prompt_defaults.get('style') or 'natural'
            prefix = self.prompt_defaults.get('prefix')
        kwargs = dict(prompt=build_prompt(prompt, style, prefix=prefix),
                      negative_prompt=negative_prompt,
                      num_inference_steps=steps, width=width,
                      height=height)
        if self.clip_skip:
            kwargs['clip_skip'] = int(self.clip_skip)
        if reference_image is not None:
            if not self.ip_loaded:
                raise SwapError('reference image supplied but the '
                                'IP-Adapter FaceID weights are not '
                                'installed for this checkpoint')
            kwargs['ip_adapter_image'] = reference_image
        if pose_image is not None:
            if not self.controlnet_loaded:
                raise SwapError('pose image supplied but the OpenPose '
                                'ControlNet is not installed for this '
                                'checkpoint')
            kwargs['image'] = pose_image
        if seed is not None:
            import torch
            kwargs['generator'] = torch.Generator(
                device='cpu').manual_seed(int(seed))
        return self.pipe(**kwargs).images[0]


def default_adapters():
    managed = ManagedAdapter()
    return {'sdxl-diffusers': SdxlAdapter(),
            'image': managed, 'video': managed, 'voice-read': managed,
            'voice-design': managed, 'sound-effects': managed,
            'writing': managed, 'vision': managed}


class ModelResidency:
    """The swap state machine. One instance per process (the queue
    owns it); adapters and the VRAM probe are injectable for tests."""

    def __init__(self, adapters=None, probe=None, safety_mib=SAFETY_MIB):
        self.adapters = adapters if adapters is not None \
            else default_adapters()
        self.probe = probe or probe_free_vram_mib
        self.safety_mib = safety_mib
        self.resident = None

    def _adapter(self, entry):
        adapter = self.adapters.get(entry.get('adapter'))
        if adapter is None:
            raise SwapError('no adapter registered for engine %r'
                            % (entry.get('adapter'),))
        return adapter

    def ensure(self, model_id, entry):
        """Guarantee model_id is the one resident model, ready.

        Returns a residency report dict. Raises SwapError with the
        reason on any failure, leaving residency empty (never a
        half-loaded or stale model presented as resident).
        """
        if self.resident == model_id:
            adapter = self._adapter(entry)
            if adapter.ready(model_id):
                return {'model_id': model_id, 'swapped': False,
                        'reason': 'already resident'}
            self.resident = None  # resident in name only; reload below
        if self.resident is not None:
            old = self.resident
            self._adapter({'adapter': self._resident_adapter}).unload(old)
            self.resident = None
            self._resident_adapter = None
        needed = int(entry.get('vram_mib') or entry.get('gpu_mib') or 0)
        free = self.probe()
        if needed and free < needed + self.safety_mib:
            raise SwapError(
                'insufficient free VRAM for %s after unload: need '
                '%d MiB (footprint %d + safety %d), have %d MiB'
                % (model_id, needed + self.safety_mib, needed,
                   self.safety_mib, free))
        adapter = self._adapter(entry)
        try:
            adapter.load(model_id, entry)
        except SwapError:
            raise
        except Exception as exc:
            raise SwapError('load failed for %s: %s' % (model_id, exc))
        if not adapter.ready(model_id):
            try:
                adapter.unload(model_id)
            except Exception:
                pass
            raise SwapError('readiness check failed for %s' % model_id)
        self.resident = model_id
        self._resident_adapter = entry.get('adapter')
        return {'model_id': model_id, 'swapped': True,
                'free_vram_mib': free}

    def release(self):
        if self.resident is not None:
            self._adapter({'adapter': self._resident_adapter}).unload(
                self.resident)
            self.resident = None
            self._resident_adapter = None

    _resident_adapter = None
