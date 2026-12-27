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
     margin (the residency-wide SAFETY_MIB, or the row's own
     safety_mib where the catalog declares one). The unload is
     never assumed to have worked: if the VRAM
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
import hashlib
import json
import logging
import os
import subprocess
import tempfile
import threading
from pathlib import Path

LOG = logging.getLogger(__name__)

SAFETY_MIB = 1024


class SwapError(RuntimeError):
    """A model swap that failed clean, with the reason stated."""


class WanAbortError(Exception):
    """A cooperative abort reached a Wan generation (PR #88):
    raised inside the pipeline's step callback when the resident
    adapter's abort event is set, unwinding the synchronous pipe
    call so the finish path can settle the job 'cancelled'. A
    native death cannot be caught this way -- this exists so a
    LIVE generation has a throat; the heartbeat (the same
    callback's progress reports) is what names a dead one's
    last stage."""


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


# ------------------------------------------------------------------
# FaceID embeddings (PR: generate-contract fix)
#
# With image_encoder_folder=None (the FaceID exemption, PR #65),
# diffusers 0.40's FaceID path is EMBEDS-ONLY: load_ip_adapter warns
# that ip_adapter_image is unusable without an image encoder, and
# the pipeline's encode_image dereferences the None encoder. The
# contract is ip_adapter_image_embeds carrying the reference face's
# InsightFace buffalo_l normed_embedding -- the exact vector FaceID
# was trained on (w600k_r50). The Studio already owns that embedder
# twice over (studio_identity, studio_auditor); the buffalo_l pack
# lives under the AUDITOR root, installed by studio_auditor -- use
# THAT root explicitly, never studio_identity's ~/.insightface
# default (which downloads at first use).

def auditor_root():
    """The auditor root, resolved exactly as the repo resolves it
    (studio_auditor.default_root: $STUDIO_AUDITOR_ROOT, else
    <repo>/data/media-workspaces/auditor). The buffalo_l pack lives
    at <root>/models/buffalo_l/."""
    try:
        from studio_auditor import default_root
        return Path(default_root())
    except Exception:
        pass
    env = os.environ.get('STUDIO_AUDITOR_ROOT')
    if env:
        return Path(env)
    return (Path(__file__).resolve().parent.parent / 'data'
            / 'media-workspaces' / 'auditor')


def auditor_venv_python(root):
    """The auditor venv's interpreter (studio_auditor.venv_python's
    path convention, mirrored so the fallback needs no import of
    the auditor module itself)."""
    root = Path(root)
    if os.name == 'nt':
        return root / 'venv' / 'Scripts' / 'python.exe'
    return root / 'venv' / 'bin' / 'python'


# ------------------------------------------------------------------
# FaceID Plus v2 projection swap (PR: plain-projection downgrade)
#
# diffusers 0.40 ships IPAdapterFaceIDPlusImageProjection half-wired:
# its forward dereferences self.clip_embeds (embeddings.py in the
# pinned wheel), an attribute initialized to None and assigned
# NOWHERE in the wheel, so the first UNet call on the embeds path
# dies with AttributeError. The missing half is a CLIP ViT-H/14
# image encoder the caller is expected to supply and assign by hand
# -- and zeros are NOT an honest substitute (a reference-independent
# context vector is an ablation wearing Plus's clothes).
#
# The installed Plus v2 .bin, however, ALSO carries the plain FaceID
# ID-path weights (norm + proj.0/proj.2 -- Plus's own ID path, the
# same tensors the loader's plain branch consumes). The honest
# downgrade the installed weights already support: rebuild the
# projection as the PLAIN IPAdapterFaceIDImageProjection from those
# weights, using the loader's own plain-branch construction
# formulas and renames (loaders/unet.py, the "norm.weight" branch),
# strict-loaded. What is surrendered is stated, never hidden: the
# Plus resampler's CLIP global-appearance refinement and the v2
# shortcut boost. True Plus arrived as the deluxe build (next
# section): when the optional CLIP encoder component is
# installed, the Plus projection is kept and wired instead.

FACEID_PROJECTION_PLAIN = (
    'plain (plus-v2 clip half unavailable in diffusers 0.40)')

# ------------------------------------------------------------------
# FaceID Plus v2 DELUXE wiring (PR: deluxe FaceID build)
#
# The plain downgrade above generates, but its live identity grip
# proved WEAK (2026-12-24 canary pair: the same stranger at the
# default scale and at ip_adapter_scale 0.9, the knob verified in
# the job record -- the scale alone is not an identity fix on the
# plain path). Eli approved building the deluxe branch the same
# day: the CLIP ViT-H/14 image encoder the Plus design expects
# (catalog row 'image-sdxl-faceid-clip-vith', an OPTIONAL
# component), wired by hand the way the working community usage
# does it (HF diffusers discussion #8595): per reference job, the
# reference's penultimate CLIP hidden states are assigned to every
# Plus layer's clip_embeds and shortcut is set True.
#
# Both identity paths are NAMED on the job record (the adapter's
# faceid_projection state, copied onto the job row by
# studio.finish_sdxl_image): FACEID_PROJECTION_PLUS when the
# deluxe wiring ran, FACEID_PROJECTION_PLAIN when it did not. A
# job never silently changes identity paths: with the encoder
# installed, a deluxe failure is a stated SwapError BEFORE
# generation, never a quiet mid-job fall back to plain.

FACEID_PROJECTION_PLUS = 'plus (deluxe clip wired)'

# ------------------------------------------------------------------
# Reference-less builds carry NO FaceID (PR #70)
#
# Attaching FaceID at build time (load_ip_adapter) flips the
# UNet's config to encoder_hid_dim_type='ip_image_proj', which
# makes EVERY subsequent call require image_embeds in
# added_cond_kwargs -- including jobs that bring no reference and
# have no embeds to pass (live defect, job fea7a91d: an empty
# dive-bar scene on RealVis died on exactly that requirement).
# Under the ratified split, SDXL's job is scenes/environments:
# reference-less generation is its home turf, so FaceID
# attachment is part of the per-job build decision, exactly like
# the pipeline class (PR #66). A build is keyed (variant,
# faceid): reference jobs get a faceid build (the historical
# behavior, PR #67/#68/#69 paths included); reference-less jobs
# get a build on which load_ip_adapter was never called, so the
# UNet never flips and no embeds kwarg exists to require.
#
# The tempting shortcut -- passing an all-zeros embeds entry on
# reference-less jobs -- is REJECTED by design: the projection's
# FeedForward carries biases and a norm, so zeros in does not
# mean nothing out; every scene would be conditioned on a
# constant phantom face. The honest fix is the absent attach.
#
# The build names its FaceID state on the adapter (and thereby
# the job record): FACEID_PROJECTION_NONE for a reference-less
# build when the component IS installed (FaceID exists, this job
# does not use it), vs the PLAIN/PLUS values on faceid builds.

FACEID_PROJECTION_NONE = 'none (no reference)'

# ------------------------------------------------------------------
# PuLID identity (PR #91): the second SDXL identity route, added
# BESIDE FaceID under Eli's side-by-side law -- nothing above is
# modified in behavior, and a job selects exactly one route
# (settings.identity_route: 'faceid', the historical default when
# a reference rides, or 'pulid').
#
# Why PuLID is wired so differently from FaceID: FaceID's attach
# (load_ip_adapter) flips the UNet's config to require image
# embeds on every call, so it is BUILD state (PR #70). PuLID
# flips nothing -- it adds a per-layer cross-attention
# contribution through attention processors -- so it is CALL
# state: generate() arms the resident pipe's attn2 processors
# for one call and restores them in a finally, exactly the
# reference port's model-patch shape (cubiq/PuLID_ComfyUI).
# Mutual exclusion is structural, not a courtesy: a pulid build
# is keyed faceid=False (the UNet never flips, no FaceID embeds
# exist), a faceid job never arms a processor, and each route
# REFUSES the other route's parameters by name (ip_adapter_scale
# on a pulid job; pulid_weight/start/end on a faceid job) -- a
# parameter with nothing to weight is a stated failure, the
# lora_scale precedent from PR #77.
#
# Residency (the 8GB story, studio_pulid's docstring carries the
# full account): the PuLID encoders are CPU-resident and
# short-lived per job -- InsightFace through the route's OWN
# antelopev2 entry point (PR #92: PR #91 ran PuLID's ArcFace
# half through FaceID's buffalo_l plumbing and fed the NORMED
# vector; both were wrong -- PuLID was trained on antelopev2's
# RAW glintr100 embedding, and the two packs' spaces are
# unrelated, cross-space cosine 0.0071 at the PR #91 canary.
# The PuLID entry point never falls back to buffalo_l; FaceID
# keeps buffalo_l untouched), the EVA tower + IDEncoder + To_KV
# on CPU computing the job's per-layer K/V once; only those K/V
# tensors ride the card during sampling. The components are
# OPTIONAL catalog rows (the deluxe-CLIP precedent): a job that
# selects PuLID without them installed gets the house-standard
# refusal at job time -- named, never a crash, never a silent
# fallback to FaceID.

PULID_COMPONENT = 'pulid'
PULID_EVA_COMPONENT = 'pulid-eva-clip'

# The identity path a job took, named on the record by the
# adapter (finish_sdxl_image copies adapter.pulid_used onto the
# row, the faceid_projection precedent): None on a non-PuLID
# job; on a PuLID job the full effective spec {method, weight,
# start, end} AFTER defaults and the LoRA-stack guidance, so
# the record states what ran, not what was asked.

# ------------------------------------------------------------------
# Trained-LoRA loading (PR #77)
#
# A job may name a TRAINING-CATALOG LoRA (settings.lora, an id in
# the catalog studio_training.promote writes). The queue resolves
# the id to the promoted file + its catalog-pinned SHA-256 and
# verifies the bytes at dispatch (studio_queue._resolve_job_lora);
# the adapter receives the resolved triple (id, path, SHA) and
# loads the file through the SAME load_lora_weights entry point
# the FaceID companion LoRA already uses -- under a NAME, because
# the bake-off's third arm stacks the trained LoRA with the
# FaceID companion at independent weights, and diffusers blends
# named adapters via set_adapters (loaders/lora_base.py in the
# pinned 0.40: set_adapters(adapter_names, adapter_weights)).
#
# Named-adapter discipline, reconciled minimally: a build that
# carries a trained LoRA names BOTH LoRAs (the companion as
# 'faceid', the trained as 'trained_lora') and sets the active
# set + weights explicitly after loading. A build WITHOUT a
# trained LoRA keeps the historical surface byte-for-byte: the
# companion loads unnamed, exactly as PRs #66-#70 left it, and
# set_adapters is never called.
#
# The LoRA is a third BUILD dimension beside (pipeline class,
# faceid): the key is (variant, faceid, (lora id, scale) | None),
# named like 'plain+lora[nyxie-sdxl-500@0.7]'. A job with a LoRA
# and a job without never share a resident build, and a scale
# change is a build switch -- a resident pipe's adapter weights
# are build state, not call state, so they are never mutated
# under a job that did not ask for them.

TRAINED_LORA_ADAPTER = 'trained_lora'
FACEID_LORA_ADAPTER = 'faceid'

# The kohya key dialect's prefixes, exactly the set diffusers
# 0.40's SDXL lora_state_dict detection accepts (loaders/
# lora_pipeline.py: conversion runs iff EVERY key starts with
# one of these). The pinned ai-toolkit saves this dialect
# (SPIKE.md Q2); the adapter asserts it once, at build time,
# from the file's own header -- a file outside the dialect
# would die inside diffusers' converter with a leftover-keys
# error, and failing named here is the same honesty one layer
# earlier. ('lora_te_' does not prefix-match 'lora_te1_' --
# position 7 differs -- so all four are listed.)
KOHYA_LORA_PREFIXES = ('lora_unet_', 'lora_te1_', 'lora_te2_',
                       'lora_te_')


def safetensors_keys(path):
    """The tensor keys of a .safetensors file, from its header
    alone: 8-byte little-endian header length + the JSON header
    (key -> {dtype, shape, data_offsets}, plus an optional
    '__metadata__' entry that is not a tensor). No tensor data
    is read and no safetensors library is needed, so the check
    runs anywhere the adapter does. A malformed or truncated
    file is a stated SwapError."""
    path = Path(path)
    try:
        with path.open('rb') as handle:
            raw_len = handle.read(8)
            if len(raw_len) < 8:
                raise SwapError(
                    'LoRA file %s is too small to be a safetensors '
                    'file (no header length)' % path)
            header_len = int.from_bytes(raw_len, 'little')
            # The claimed header must fit inside the file itself;
            # a corrupt length prefix is refused BEFORE the read,
            # never trusted as an allocation size.
            file_size = path.stat().st_size
            if header_len > file_size - 8:
                raise SwapError(
                    'LoRA file %s is malformed: its header length '
                    'prefix claims %d bytes in a %d-byte file'
                    % (path, header_len, file_size))
            header = handle.read(header_len)
            if len(header) < header_len:
                raise SwapError(
                    'LoRA file %s is truncated: its header promises '
                    '%d bytes, the file carries %d'
                    % (path, header_len, len(header)))
    except SwapError:
        raise
    except OSError as exc:
        raise SwapError('LoRA file %s is unreadable: %s'
                        % (path, exc))
    try:
        parsed = json.loads(header.decode('utf-8'))
    except (ValueError, UnicodeDecodeError) as exc:
        raise SwapError(
            'LoRA file %s carries a malformed safetensors header: '
            '%s' % (path, exc))
    if not isinstance(parsed, dict):
        raise SwapError(
            'LoRA file %s carries a malformed safetensors header '
            '(not a JSON object)' % path)
    return [key for key in parsed if key != '__metadata__']


def assert_kohya_lora_dialect(path):
    """Refuse (stated SwapError) a trained-LoRA file outside the
    kohya key dialect diffusers 0.40 converts: detection is
    all-keys-prefixed, so ONE foreign key defeats it. Returns
    the key list on success. An empty file (no tensor keys at
    all) is refused too -- there is nothing to load, and loading
    nothing quietly is the silent skip this PR exists to ban."""
    keys = safetensors_keys(path)
    if not keys:
        raise SwapError(
            'LoRA file %s carries no tensor keys; there is no '
            'LoRA to load' % path)
    foreign = [key for key in keys
               if not key.startswith(KOHYA_LORA_PREFIXES)]
    if foreign:
        raise SwapError(
            'LoRA file %s is not in the kohya key dialect '
            'diffusers 0.40 converts (every key must start with '
            'lora_unet_/lora_te1_/lora_te2_/lora_te_); first '
            'foreign key: %r' % (path, foreign[0]))
    return keys

FACEID_CLIP_COMPONENT = 'faceid-clip-encoder'
# The Plus resampler's expected CLIP token width: proj_in of the
# installed Plus v2 checkpoint is (2048, 1280) -- the ViT-H/14
# penultimate hidden size. The wiring refuses any encoder whose
# tokens do not match the resident projection's proj_in.
FACEID_CLIP_HIDDEN = 1280


def clip_encoder_folder(path):
    """Resolve an installed FaceID CLIP encoder component path to
    the folder CLIPVisionModelWithProjection.from_pretrained
    consumes (the one holding config.json). The installed record
    path is the primary weights file (models/image_encoder/
    model.safetensors under the install root), whose parent IS
    the encoder folder; a folder record resolves to itself, or
    to its models/image_encoder subfolder when the record roots
    at the component install folder. None when no config.json is
    found at any candidate -- a stated failure at wiring time,
    never a guessed path. Pure path logic, unit-testable."""
    p = Path(path)
    candidates = []
    if p.is_dir():
        candidates += [p, p / 'models' / 'image_encoder']
    else:
        candidates += [p.parent, p.parent.parent]
    for folder in candidates:
        if (folder / 'config.json').is_file():
            return folder
    return None


def faceid_clip_embeds(tokens, torch, dtype=None, device=None):
    """Build the 4D clip_embeds the Plus projection's forward
    consumes from ONE reference's penultimate CLIP hidden states.

    tokens is (1, seq, hidden) -- batch 1, the encoder's
    hidden_states[-2] for the reference image. The result is
    (2, 1, seq, hidden): dim 0 is the CFG row pair the ID entry
    already established (row 0 unconditional, row 1 conditional),
    dim 1 is num_images=1. Row 0 is ZEROS -- the same convention
    as the ID entry's negative half (encode_image's uncond
    treatment) -- and row 1 is the reference's real tokens; the
    resampler blocks attend to these as their cross-attention
    context (embeddings.py in the pinned diffusers). Cast to the
    projection's dtype/device by the caller via dtype/device.
    """
    if tokens.dim() == 2:
        tokens = tokens.unsqueeze(0)
    if tokens.dim() != 3 or tokens.shape[0] != 1:
        raise SwapError(
            'FaceID CLIP tokens must be one reference\'s hidden '
            'states (1, seq, hidden), got shape %s'
            % (tuple(tokens.shape),))
    tokens = tokens.unsqueeze(1)
    cast = {}
    if dtype is not None:
        cast['dtype'] = dtype
    if device is not None:
        cast['device'] = device
    if cast:
        tokens = tokens.to(**cast)
    return torch.cat([torch.zeros_like(tokens), tokens], dim=0)


def _align_clip_embeds_hook(module, args):
    """Forward pre-hook (the torch hook contract: (module,
    args), return None to leave the call's args untouched) that
    aligns a Plus layer's clip_embeds to the incoming ID embeds
    at CALL time -- device AND dtype.

    Why this exists (PR #69; live defect, job ea7a04dc):
    _wire_deluxe_projection assigns clip_embeds as a PLAIN
    tensor attribute, cast to wherever the layer's parameters
    sit at wiring time. The SDXL pipeline runs under model CPU
    offload, and accelerate's offload hooks move a module's
    parameters and buffers to the execution device as the
    module runs -- a plain attribute is not module state they
    track, so it never rides along: at the first UNet call
    proj_in's weight was on cuda:0 while clip_embeds still sat
    on CPU, and proj_in's addmm died on the device mismatch
    ('mat1 is on cpu, different from other tensors on cuda:0').
    Cast-at-wiring cannot fix that: at wiring time the layer
    legitimately lives on CPU.

    The pre-hook survives this by construction: it fires
    inside the module's own __call__, before forward, and keys
    off the incoming id_embeds argument -- a tensor the
    pipeline has already placed on the execution device/dtype
    -- so clip_embeds is aligned to exactly where forward is
    about to execute, regardless of ordering relative to
    accelerate's own pre-hooks (everyone moves toward the
    argument's device). The register_buffer alternative was
    rejected: clip_embeds is per-reference JOB data assigned
    by hand (the HF #8595 pattern), not model state -- as a
    buffer it would enter the module's state_dict surface and
    be treated as weights by .to()/offload bookkeeping, and
    the class already carries clip_embeds as a plain attribute
    initialized to None, so register_buffer raises until that
    attribute is deleted: a fight with the class's own
    contract for no benefit over the hook.

    An alignment failure raises SwapError inside the hook: the
    job fails named, never a silent CPU/GPU mix fed into the
    projection math.
    """
    embeds = getattr(module, 'clip_embeds', None)
    if embeds is None or not args:
        return None
    target = args[0]
    device = getattr(target, 'device', None)
    dtype = getattr(target, 'dtype', None)
    if device is None and dtype is None:
        return None
    want_device = device if device is not None \
        else getattr(embeds, 'device', None)
    want_dtype = dtype if dtype is not None \
        else getattr(embeds, 'dtype', None)
    if getattr(embeds, 'device', None) == want_device \
            and getattr(embeds, 'dtype', None) == want_dtype:
        return None
    try:
        module.clip_embeds = embeds.to(device=want_device,
                                       dtype=want_dtype)
    except Exception as exc:
        raise SwapError(
            'deluxe FaceID clip_embeds could not be aligned '
            'to the generation device/dtype (%s / %s): %s'
            % (want_device, want_dtype, exc))
    return None

_FACEID_ID_PATH_KEYS = ('proj.0.weight', 'proj.0.bias',
                        'proj.2.weight', 'proj.2.bias',
                        'norm.weight', 'norm.bias')


def faceid_plain_projection_spec(image_proj_sd):
    """Derive (constructor_kwargs, renamed_state_dict) for the plain
    IPAdapterFaceIDImageProjection from a FaceID image_proj state
    dict, using diffusers 0.40's own plain-branch formulas
    (loaders/unet.py): dims read off proj.0 / proj.2 / norm shapes,
    renames proj.0 -> ff.net.0.proj and proj.2 -> ff.net.2.

    Only the ID-path keys are carried over; the perceiver_resampler
    keys belong to the surrendered CLIP half and are excluded BY
    DESIGN (the downgrade, logged at swap time). A dict missing any
    ID-path key, or with shapes the formulas cannot divide, is a
    stated SwapError -- never a partial swap. Pure shape/dict logic
    over tensor-likes with .shape -- unit-testable with no torch.
    """
    missing = [k for k in _FACEID_ID_PATH_KEYS
               if k not in image_proj_sd]
    if missing:
        raise SwapError(
            'FaceID weights are missing the plain ID-path tensors '
            '%s; refusing a partial projection swap'
            % ', '.join(missing))
    try:
        in_dim = image_proj_sd['proj.0.weight'].shape[1]
        out_dim = image_proj_sd['proj.0.weight'].shape[0]
        cross_dim = image_proj_sd['norm.weight'].shape[0]
        proj2_rows = image_proj_sd['proj.2.weight'].shape[0]
    except (AttributeError, IndexError, TypeError) as exc:
        raise SwapError(
            'FaceID ID-path tensors have unreadable shapes: %s'
            % exc)
    if (not in_dim or not cross_dim or out_dim % in_dim
            or proj2_rows % cross_dim):
        raise SwapError(
            'FaceID ID-path tensor shapes do not fit the plain '
            'projection formulas (proj.0 %sx%s, norm %s, proj.2 '
            'rows %s); refusing the swap'
            % (out_dim, in_dim, cross_dim, proj2_rows))
    ctor = dict(cross_attention_dim=cross_dim,
                image_embed_dim=in_dim,
                mult=out_dim // in_dim,
                num_tokens=proj2_rows // cross_dim)
    renamed = {}
    for key in _FACEID_ID_PATH_KEYS:
        name = (key.replace('proj.0', 'ff.net.0.proj')
                   .replace('proj.2', 'ff.net.2'))
        renamed[name] = image_proj_sd[key]
    return ctor, renamed


def faceid_embeds_entry(pos, torch, dtype=None):
    """Build ONE ip_adapter_image_embeds entry from a buffalo_l
    normed_embedding (512 floats).

    Entry shape (2, 1, 512): row 0 is the UNCONDITIONAL half, row 1
    the conditional -- the pipeline's CFG chunk(2) order in
    diffusers 0.40. The negative half is zeros, mirroring
    encode_image's own convention for the uncond embeds when a
    negative adapter image is absent. pos is built fp32 (the
    normed_embedding's native precision) and cast to the pipeline
    dtype when one is given.
    """
    values = [float(v) for v in pos]
    if len(values) != 512:
        raise SwapError(
            'FaceID embedding must be 512 floats (buffalo_l '
            'normed_embedding), got %d' % len(values))
    pos_t = torch.tensor([[values]], dtype=torch.float32)
    if dtype is not None:
        pos_t = pos_t.to(dtype)
    return torch.cat([torch.zeros_like(pos_t), pos_t], dim=0)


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
    the OpenPose ControlNet when a pose image is supplied. Trained
    LoRAs are supported (PR #77): a job may carry a training-catalog
    LoRA the queue resolved + SHA-verified at dispatch, loaded
    under a named adapter at the job's scale and stacked with the
    FaceID companion LoRA when both ride -- see the PR #77 section
    above and _load_trained_loras.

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
        # Pipeline-variant state (generate-contract fix): the
        # ControlNet pipeline class REQUIRES a conditioning `image`
        # on every call (its check_inputs), so a reference-only job
        # can never run on it -- pose-less jobs need the PLAIN
        # pipeline class, pose jobs the ControlNet one. load() keeps
        # everything a rebuild needs in _load_ctx; generate() builds
        # the variant the job's shape demands, on demand.
        self.pipe_variant = None      # 'plain' | 'controlnet' | None
        # The build key's second dimension (PR #70): whether the
        # resident build has FaceID attached. A build is
        # (pipe_variant, _build_faceid); generate() re-keys both
        # dimensions per job shape.
        self._build_faceid = False
        # The build key's third dimension (PR #77): the trained
        # LoRA in force on the resident build, as (catalog id,
        # scale), or None. Plus lora_used: the same pair as a
        # record dict, stamped by generate() per job and copied
        # onto the job row by studio.finish_sdxl_image (the
        # faceid_projection precedent -- what was loaded is on
        # the record, not assumed). None on a LoRA-less job.
        # The two-LoRA stack keeps the same discipline in the
        # plural: _build_lora is a tuple of (id, scale) pairs
        # (one pair for a singular job, so the key shape is
        # uniform), and loras_used is the stack's record list.
        self._build_lora = None
        self.lora_used = None
        self.loras_used = None
        self._load_ctx = None
        self._controlnet_installed = False
        self.variant_switches = []    # stated record of every switch
        self._face_app = None
        # Per-pack InsightFace apps (PR #92): FaceID's buffalo_l
        # and PuLID's antelopev2 are separate FaceAnalysis
        # instances, cached apart -- one pack's app must never
        # serve the other route. _face_app above stays as the
        # historical attribute (the buffalo_l app, when built).
        self._face_apps = {}
        # Embedding cache keys carry (reference, pack, kind)
        # since PR #92: a PuLID job (antelopev2, raw) and a
        # FaceID job (buffalo_l, normed) sharing one reference
        # must never read each other's vector.
        self._embedding_cache = {}
        # The full LoRA dict of the most recent generate() (PR
        # #92): the detailer re-keys to a faceid=False build of
        # the SAME job LoRA, and the triple (path/SHA) lives
        # only in the job's dict, not in the build key.
        self._job_lora = None
        self._job_loras = None
        # Which alignment path produced the latest PuLID EVA
        # crop ('norm_crop2' | 'bbox_fallback'; PR #92) --
        # stamped onto the job record via pulid_used.
        self._pulid_alignment = None
        # FaceID projection state, readable off the adapter (the
        # job record's window onto the swap): None until a build
        # decides, FACEID_PROJECTION_NONE on a reference-less
        # build when the component is installed (PR #70: FaceID
        # exists, this job does not use it), 'plain' when the
        # loaded projection already is the plain class,
        # FACEID_PROJECTION_PLAIN when a Plus v2 projection was
        # downgraded by _swap_plus_projection,
        # FACEID_PROJECTION_PLUS when the deluxe wiring ran for a
        # reference job (stamped by _wire_deluxe_projection).
        self.faceid_projection = None
        self._faceid_sd_cache = {}
        # Deluxe FaceID state: _deluxe_available is set per build
        # by _apply_faceid_projection (Plus layers present AND
        # the optional CLIP encoder component installed); the
        # per-reference CLIP tokens are cached like the ID
        # embeddings -- a battery on one anchor encodes once.
        self._deluxe_available = False
        self._clip_tokens_cache = {}
        # PuLID state (PR #91): the loaded weights module and the
        # EVA tower are built lazily on first PuLID job and held
        # CPU-side until unload; per-reference EVA features are
        # cached like the FaceID embeddings (a battery on one
        # anchor encodes once). pulid_used is the per-job record
        # stamp (see the PR #91 section above); face_detail_report
        # is the detailer pass's stamp, same precedent.
        self._pulid_model = None
        self._eva_clip = None
        self._pulid_feature_cache = {}
        self.pulid_used = None
        self.face_detail_report = None
        # Call-time clip_embeds alignment hooks (PR #69): one
        # forward pre-hook per wired Plus layer, handles kept
        # here so re-wire / plain swap / pipe rebuild / unload
        # remove exactly the hooks this adapter registered --
        # never stacked, never leaked.
        self._deluxe_hooks = []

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
        if not Path(checkpoint).exists():
            raise SwapError('SDXL checkpoint path is missing: %s'
                            % checkpoint)
        try:
            import torch  # noqa: F401 -- stack probe, as before
            import diffusers  # noqa: F401
        except Exception as exc:
            raise SwapError('SDXL stack unavailable (torch/diffusers): '
                            '%s' % exc)
        components = entry.get('components') or {}
        cn_path = components.get('controlnet-openpose')
        if not (cn_path and Path(cn_path).exists()):
            cn_path = None
        ip_path = components.get('ip-adapter-faceid')
        if not (ip_path and Path(ip_path).exists()):
            ip_path = None
        clip_path = components.get(FACEID_CLIP_COMPONENT)
        if not (clip_path and Path(clip_path).exists()):
            clip_path = None
        pulid_path = components.get(PULID_COMPONENT)
        if not (pulid_path and Path(pulid_path).exists()):
            pulid_path = None
        eva_path = components.get(PULID_EVA_COMPONENT)
        if not (eva_path and Path(eva_path).exists()):
            eva_path = None
        self._load_ctx = {'checkpoint': checkpoint,
                          'loader': entry.get('loader') or {},
                          'controlnet_path': cn_path,
                          'ip_path': ip_path,
                          'clip_path': clip_path,
                          'pulid_path': pulid_path,
                          'eva_path': eva_path}
        self._controlnet_installed = cn_path is not None
        # Initial build preserves the historical load behavior
        # (the ControlNet variant when the component is installed,
        # FaceID attached when installed); generate() re-keys the
        # build per job shape from here.
        initial = 'controlnet' if cn_path else 'plain'
        try:
            self.pipe = self._build_pipe(initial, faceid=True)
        except SwapError:
            self.pipe = None
            self._load_ctx = None
            raise
        except Exception as exc:
            self.pipe = None
            self._load_ctx = None
            raise SwapError('SDXL load failed: %s' % exc)
        self.pipe_variant = initial
        self.prompt_defaults = entry.get('prompt_defaults') or {}
        self.clip_skip = (entry.get('loader') or {}).get('clip_skip')
        self.loaded = model_id

    def _build_pipe(self, variant, faceid=True, lora=None):
        """Construct ONE pipeline build -- (variant, faceid,
        lora) -- from the stored load context. The FaceID weights
        (and companion LoRA) attach only on a faceid build: the
        attach sequence is per-build, so a build switch
        re-attaches to the new pipe, and a reference-less build
        never calls load_ip_adapter at all (its UNet config
        never flips to ip_image_proj, so no call on it can
        require image_embeds -- PR #70). A trained LoRA (PR #77)
        attaches per build the same way, after the FaceID
        attach, through _load_trained_loras. Sets ip_loaded /
        controlnet_loaded / _build_faceid / _build_lora for the
        pipe actually built. lora is None, one queue-resolved
        spec dict {id, path, sha256, scale}, or the stack's
        list of one or two such specs in composition order."""
        # A (re)build discards the previous pipe's layers, so
        # the previous wiring's alignment hooks (PR #69) die
        # with it -- cleared here, at the one funnel every
        # build passes through; generate() re-wires (and
        # re-registers) per reference job before any call.
        self._clear_deluxe_hooks()
        specs = [lora] if isinstance(lora, dict) else list(lora or [])
        ctx = self._load_ctx or {}
        checkpoint = ctx.get('checkpoint')
        loader = ctx.get('loader') or {}
        try:
            import torch
            from diffusers import (StableDiffusionXLPipeline,
                                   StableDiffusionXLControlNetPipeline,
                                   ControlNetModel)
        except Exception as exc:
            raise SwapError('SDXL stack unavailable (torch/diffusers): '
                            '%s' % exc)
        controlnet = None
        if variant == 'controlnet':
            cn_path = ctx.get('controlnet_path')
            if not cn_path:
                raise SwapError(
                    'OpenPose ControlNet variant requested but the '
                    'component is not installed for this checkpoint')
            controlnet = ControlNetModel.from_pretrained(
                cn_path, torch_dtype=torch.float16)
        pipe_cls = (StableDiffusionXLControlNetPipeline
                    if controlnet else StableDiffusionXLPipeline)
        kwargs = dict(torch_dtype=torch.float16, use_safetensors=True)
        if controlnet:
            kwargs['controlnet'] = controlnet
        if Path(checkpoint).is_file():
            pipe = pipe_cls.from_single_file(checkpoint, **kwargs)
        else:
            pipe = pipe_cls.from_pretrained(checkpoint, **kwargs)
        # 8GB discipline: text encoders stay on CPU, the rest of
        # the model offloads per-module instead of all-resident.
        if loader.get('text_encoders') == 'cpu':
            pipe.text_encoder.to('cpu')
            pipe.text_encoder_2.to('cpu')
        pipe.enable_model_cpu_offload()
        self.controlnet_loaded = controlnet is not None
        self.ip_loaded = False
        self.faceid_projection = None
        self._deluxe_available = False
        self._build_lora = None
        ip_path = ctx.get('ip_path')
        self._build_faceid = bool(faceid and ip_path)
        if ip_path and not faceid:
            # The component is installed but THIS build omits it
            # (a reference-less job): name that on the record --
            # FaceID exists, this job does not use it.
            self.faceid_projection = FACEID_PROJECTION_NONE
            LOG.info(
                'SDXL FaceID not attached for this build: the '
                'job supplies no reference image, so the UNet '
                'keeps its plain text-to-image config '
                '(faceid_projection=%s)', FACEID_PROJECTION_NONE)
        companion_named = False
        if self._build_faceid:
            folder, weight_name, lora_name = ip_adapter_target(ip_path)
            # FaceID consumes InsightFace embeddings, NOT a CLIP
            # image encoder -- and diffusers 0.40's
            # IPAdapterMixin.load_ip_adapter defaults
            # image_encoder_folder='image_encoder', which makes it
            # CLIPVisionModelWithProjection.from_pretrained() the
            # component folder and die seeking model.safetensors
            # in it (the folder holds only the FaceID .bin + its
            # LoRA). image_encoder_folder=None is the API's own
            # FaceID exemption (loaders/ip_adapter.py in the
            # pinned diffusers: the None branch exists for exactly
            # this; its feature-extractor fallback even comments
            # that FaceID adapters don't need the image encoder).
            pipe.load_ip_adapter(
                folder, subfolder='', weight_name=weight_name,
                image_encoder_folder=None)
            if lora_name:
                # The companion LoRA ships with the FaceID
                # component itself; Plus v2 loads with it. It
                # loads UNNAMED -- the historical surface -- unless
                # this build also carries a trained LoRA: stacking
                # two LoRAs at independent weights is the one
                # place named-adapter discipline is required, so
                # only there is the companion named 'faceid' and
                # the active set stated via set_adapters (PR #77).
                if specs:
                    pipe.load_lora_weights(
                        folder, weight_name=lora_name,
                        adapter_name=FACEID_LORA_ADAPTER)
                    companion_named = True
                else:
                    pipe.load_lora_weights(folder,
                                           weight_name=lora_name)
            self.ip_loaded = True
            self._apply_faceid_projection(pipe, ip_path)
        if specs:
            self._load_trained_loras(pipe, specs,
                                     companion_named=companion_named)
        return pipe

    def _load_trained_loras(self, pipe, loras, companion_named=False):
        """Attach the job's trained LoRAs to a fresh build
        (PR #77; the two-LoRA stack extends it).

        loras is the list of queue-resolved specs {id, path,
        sha256, scale} in composition order -- one entry for a
        singular job, N for a stack: the catalog ids were
        resolved to these files and their bytes SHA-verified
        against the catalog pins at dispatch, so what remains
        here is build-time honesty -- each file must still
        exist, and its keys must be the kohya dialect diffusers
        0.40 converts (asserted from the header, once, before
        the load). Each LoRA loads through the existing
        load_lora_weights path under its own adapter name --
        TRAINED_LORA_ADAPTER for the first (the historical
        name a singular job's build carries), '<name>_2' for
        the second -- and the active adapter set + weights are
        then stated explicitly via ONE set_adapters call whose
        parallel lists are built in the same loop, so a name
        and its weight can never drift out of alignment:
        [trained] at the job's scale alone, [faceid, trained]
        at [1.0, scale] when the FaceID companion was named for
        the stack (the bake-off's third arm: trained LoRA +
        FaceID at ip_adapter_scale, the two dials independent),
        or [faceid?, trained, trained_2] for a stack. Any
        failure is a stated SwapError BEFORE generation --
        never a partial or silent load."""
        names = []
        weights = []
        if companion_named:
            names.append(FACEID_LORA_ADAPTER)
            weights.append(1.0)
        for index, lora in enumerate(loras):
            adapter_name = TRAINED_LORA_ADAPTER if index == 0 \
                else '%s_%d' % (TRAINED_LORA_ADAPTER, index + 1)
            path = Path(lora['path'])
            if not path.is_file():
                raise SwapError(
                    'trained LoRA file is missing: %s (catalog id %r '
                    'resolved to it at dispatch; the file vanished '
                    'before the build)' % (path, lora['id']))
            assert_kohya_lora_dialect(path)
            try:
                pipe.load_lora_weights(str(path.parent),
                                       weight_name=path.name,
                                       adapter_name=adapter_name)
            except Exception as exc:
                raise SwapError(
                    'trained LoRA %r (catalog id %r) failed to load '
                    'through load_lora_weights: %s'
                    % (path.name, lora['id'], exc))
            names.append(adapter_name)
            weights.append(float(lora['scale']))
            LOG.info(
                'SDXL trained LoRA loaded: catalog id %r from %s '
                'under adapter %r at weight %s',
                lora['id'], path, adapter_name, float(lora['scale']))
        pipe.set_adapters(names, adapter_weights=weights)
        self._build_lora = tuple(
            (lora['id'], float(lora['scale'])) for lora in loras)
        LOG.info(
            'SDXL trained LoRA set active: adapters %s at '
            'weights %s', names, weights)

    def _faceid_image_proj_state_dict(self, folder, weight_name):
        """The installed FaceID .bin's image_proj state dict,
        cached per file identity (path + size + mtime). The .bin
        is a torch checkpoint {'image_proj': ..., 'ip_adapter':
        ...}; loading it whole is the only way in. Any failure is
        a stated SwapError -- the swap never guesses at weights."""
        path = Path(folder) / weight_name
        try:
            stat = path.stat()
            key = (str(path), stat.st_size, stat.st_mtime_ns)
        except OSError as exc:
            raise SwapError(
                'FaceID weights unreadable for the projection '
                'check: %s' % exc)
        if key in self._faceid_sd_cache:
            return self._faceid_sd_cache[key]
        try:
            import torch
            try:
                raw = torch.load(str(path), map_location='cpu',
                                 weights_only=True)
            except TypeError:
                raw = torch.load(str(path), map_location='cpu')
        except Exception as exc:
            raise SwapError(
                'FaceID weights failed to load for the projection '
                'check: %s' % exc)
        sd = raw.get('image_proj') if isinstance(raw, dict) else None
        if not isinstance(sd, dict):
            raise SwapError(
                'FaceID weights carry no image_proj state dict; '
                'cannot verify the projection branch')
        self._faceid_sd_cache[key] = sd
        return sd

    def _apply_faceid_projection(self, pipe, ip_path):
        """Decide, per pipe build, which FaceID identity path is
        in force -- and record it. Plus layers present AND the
        deluxe CLIP encoder component installed: the Plus
        projection is KEPT and _deluxe_available is set; the
        clip_embeds wiring itself happens per reference job in
        generate() (the tokens are the reference's, not the
        pipe's), and faceid_projection is stamped
        FACEID_PROJECTION_PLUS only when that wiring actually
        runs. Plus layers without the encoder: the PR #67 plain
        downgrade, exactly as before. No Plus layers: the plain
        recording _swap_plus_projection already makes."""
        self._deluxe_available = False
        unet = getattr(pipe, 'unet', None)
        hid = getattr(unet, 'encoder_hid_proj', None)
        layers = getattr(hid, 'image_projection_layers', None)
        clip_path = (self._load_ctx or {}).get('clip_path')
        if layers is not None and clip_path and any(
                type(layer).__name__
                == 'IPAdapterFaceIDPlusImageProjection'
                for layer in layers):
            self._deluxe_available = True
            self.faceid_projection = None
            LOG.info(
                'SDXL FaceID projection: Plus kept -- the deluxe '
                'CLIP ViT-H encoder is installed (%s); clip_embeds '
                'will be wired per reference job and recorded as '
                '%s', clip_path, FACEID_PROJECTION_PLUS)
            return
        self._swap_plus_projection(pipe, ip_path)

    def _swap_plus_projection(self, pipe, ip_path):
        """Downgrade a Plus v2 FaceID projection to the plain one,
        in place, right after load_ip_adapter attached it.

        diffusers 0.40's IPAdapterFaceIDPlusImageProjection.forward
        dereferences a clip_embeds attribute nothing in the wheel
        ever assigns, so a Plus layer can only crash the first UNet
        call. The same .bin carries the plain ID-path weights; this
        rebuilds the layer as IPAdapterFaceIDImageProjection from
        them (the loader's own plain-branch formulas, strict load)
        and records the downgrade on self.faceid_projection + the
        log. The UNet IP processors and the companion LoRA are
        untouched. Already-plain projections are a no-op. Any
        detection/construction failure is a stated SwapError
        BEFORE any generation -- never a partial swap."""
        # The Plus layers this swap replaces are exactly the
        # layers deluxe wiring arms with alignment hooks
        # (PR #69); a swap retires any such hooks with them.
        self._clear_deluxe_hooks()
        self.faceid_projection = None
        unet = getattr(pipe, 'unet', None)
        hid = getattr(unet, 'encoder_hid_proj', None)
        layers = getattr(hid, 'image_projection_layers', None)
        if layers is None:
            return
        plus = [i for i, layer in enumerate(layers)
                if type(layer).__name__
                == 'IPAdapterFaceIDPlusImageProjection']
        if not plus:
            if any(type(layer).__name__
                   == 'IPAdapterFaceIDImageProjection'
                   for layer in layers):
                self.faceid_projection = 'plain'
            return
        folder, weight_name, _lora = ip_adapter_target(ip_path)
        sd = self._faceid_image_proj_state_dict(folder, weight_name)
        ctor, renamed = faceid_plain_projection_spec(sd)
        try:
            from diffusers.models.embeddings import (
                IPAdapterFaceIDImageProjection)
        except Exception as exc:
            raise SwapError(
                'plain FaceID projection class unavailable in the '
                'installed diffusers: %s' % exc)
        for i in plus:
            old = layers[i]
            plain = IPAdapterFaceIDImageProjection(**ctor)
            try:
                plain.load_state_dict(renamed, strict=True)
            except Exception as exc:
                raise SwapError(
                    'FaceID plain-projection swap refused: the '
                    'installed ID-path weights do not strict-load '
                    'into the plain projection (%s)' % exc)
            try:
                param = next(old.parameters())
                plain.to(device=param.device, dtype=param.dtype)
            except Exception:
                pass
            layers[i] = plain
        self.faceid_projection = FACEID_PROJECTION_PLAIN
        LOG.warning(
            'SDXL FaceID projection downgraded: %s -- the Plus v2 '
            'CLIP resampler half cannot run in diffusers 0.40 '
            '(its forward dereferences a clip_embeds attribute '
            'nothing assigns); the ArcFace ID path and the '
            'companion LoRA are fully in force',
            FACEID_PROJECTION_PLAIN)

    # --------------------------------------------------------------
    # Deluxe FaceID: the CLIP ViT-H encode + Plus wiring.
    #
    # Placement choice, stated: the encoder is NOT resident and
    # never joins ModelResidency (it must not evict the SDXL
    # checkpoint, and gpu_mib=0 on its catalog row is literal).
    # It loads CPU-side, per NEW reference, inside _clip_tokens,
    # and is released as soon as that reference's tokens exist;
    # the tokens themselves are cached per reference on the
    # adapter, so a battery reusing one anchor pays the encode
    # exactly once. The cost per new reference: one ~2.5 GB read
    # plus a CPU forward at 224px -- seconds-to-a-minute of CPU,
    # zero VRAM, against a generation measured in minutes.

    def _clip_tokens(self, reference):
        """The reference image's penultimate CLIP ViT-H hidden
        states, (1, seq, hidden) fp32 on CPU, cached per
        reference. Any failure -- component path unresolvable,
        stack missing, encode error, unexpected output shape --
        is a stated SwapError: with the deluxe path chosen, a
        failed encode fails the job, it never degrades the job
        to the plain path mid-flight."""
        key, image_path, is_temp = self._reference_file(reference)
        try:
            if key in self._clip_tokens_cache:
                return self._clip_tokens_cache[key]
            clip_path = (self._load_ctx or {}).get('clip_path')
            if not clip_path:
                raise SwapError(
                    'deluxe FaceID wiring requested but the CLIP '
                    'ViT-H encoder component is not installed for '
                    'this checkpoint (install '
                    'image-sdxl-faceid-clip-vith in Settings → '
                    'Models)')
            folder = clip_encoder_folder(clip_path)
            if folder is None:
                raise SwapError(
                    'deluxe FaceID encoder folder cannot be '
                    'resolved from the installed component path '
                    '%s (no config.json at the encoder folder)'
                    % clip_path)
            try:
                import torch
                from transformers import (
                    CLIPImageProcessor, CLIPVisionModelWithProjection)
            except Exception as exc:
                raise SwapError(
                    'deluxe FaceID encoder stack unavailable '
                    '(transformers): %s' % exc)
            try:
                # fp32 on CPU deliberately: the encode is
                # short-lived and precision is worth more than
                # the seconds fp16 would save.
                model = CLIPVisionModelWithProjection.from_pretrained(
                    str(folder), torch_dtype=torch.float32)
                model.eval()
                # The pinned folder ships no
                # preprocessor_config.json; the processor is the
                # pinned config's image_size + the standard CLIP
                # normalization constants -- the exact values the
                # upstream ViT-H preprocessor carries.
                size = int(model.config.image_size)
                processor = CLIPImageProcessor(
                    size={'shortest_edge': size},
                    crop_size={'height': size, 'width': size},
                    image_mean=[0.48145466, 0.4578275, 0.40821073],
                    image_std=[0.26862954, 0.26130258, 0.27577711],
                    do_resize=True, do_center_crop=True,
                    do_normalize=True, do_convert_rgb=True)
                from PIL import Image
                with Image.open(image_path) as opened:
                    image = opened.convert('RGB')
                inputs = processor(images=image, return_tensors='pt')
                with torch.no_grad():
                    outputs = model(**inputs,
                                    output_hidden_states=True)
                tokens = outputs.hidden_states[-2].detach().to(
                    'cpu', torch.float32)
            except SwapError:
                raise
            except Exception as exc:
                raise SwapError(
                    'deluxe FaceID CLIP encode failed: %s' % exc)
            if tokens.dim() != 3 or tokens.shape[0] != 1:
                raise SwapError(
                    'deluxe FaceID CLIP encode produced an '
                    'unexpected hidden-state shape %s (expected '
                    '(1, seq, %d))'
                    % (tuple(tokens.shape), FACEID_CLIP_HIDDEN))
            self._clip_tokens_cache[key] = tokens
            return tokens
        finally:
            if is_temp:
                try:
                    image_path.unlink()
                except OSError:
                    pass

    def _clear_deluxe_hooks(self):
        """Remove every clip_embeds alignment hook this adapter
        registered (see _align_clip_embeds_hook). Called at
        every wiring boundary -- re-wire, plain swap, pipe
        (re)build, unload -- so a hook never outlives the
        wiring that created it and hooks never stack across
        rebuilds. Removal is defensive: a handle whose module
        is already gone must not turn teardown into a failure.
        """
        handles, self._deluxe_hooks = self._deluxe_hooks, []
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass

    def _wire_deluxe_projection(self, pipe, reference):
        """Assign the reference's CLIP tokens to every Plus
        layer on the resident pipe and switch its shortcut on --
        the two steps diffusers 0.40 never performs (community
        usage, HF discussion #8595, does them by hand). Runs per
        reference job, BEFORE the pipeline call; the tokens are
        cast to each layer's own dtype/device at assignment time.
        A pipe with no Plus layer to wire, or tokens whose hidden
        size disagrees with the layer's proj_in, is a stated
        SwapError -- the generation never starts on a half-wired
        projection.

        The assignment-time cast is only the wiring-time
        placement: the pipe runs under model CPU offload, so at
        generation the layer's weights travel to CUDA while a
        plain attribute would stay behind (PR #69). Each wired
        layer therefore also gets the call-time alignment
        pre-hook (_align_clip_embeds_hook), registered here and
        removed at every wiring boundary via _clear_deluxe_hooks
        -- re-wiring replaces the hooks, it never stacks them.
        A layer that cannot take a pre-hook cannot guarantee
        clip_embeds placement under offload, so it refuses the
        wiring as a stated SwapError instead of generating into
        the device mismatch."""
        unet = getattr(pipe, 'unet', None)
        hid = getattr(unet, 'encoder_hid_proj', None)
        layers = getattr(hid, 'image_projection_layers', None) \
            or []
        plus = [layer for layer in layers
                if type(layer).__name__
                == 'IPAdapterFaceIDPlusImageProjection']
        if not plus:
            raise SwapError(
                'deluxe FaceID wiring: the resident pipeline '
                'carries no Plus projection to wire (the build '
                'recorded the deluxe path, the pipe does not '
                'have it)')
        tokens = self._clip_tokens(reference)
        import torch
        # Pass 1: every check that can refuse the wiring runs
        # BEFORE anything is mutated, so a stated failure never
        # leaves a half-wired projection (or a stray hook)
        # behind.
        plan = []
        for layer in plus:
            proj_in = getattr(layer, 'proj_in', None)
            expected = getattr(proj_in, 'in_features', None)
            if expected is not None \
                    and int(tokens.shape[-1]) != int(expected):
                raise SwapError(
                    'deluxe FaceID CLIP tokens have hidden size '
                    '%d but the Plus projection expects %d '
                    '(proj_in) -- the installed encoder is not '
                    'the ViT-H/14 this checkpoint\'s Plus half '
                    'consumes'
                    % (int(tokens.shape[-1]), int(expected)))
            dtype = device = None
            try:
                param = next(layer.parameters())
                dtype, device = param.dtype, param.device
            except Exception:
                pass
            register = getattr(layer,
                               'register_forward_pre_hook', None)
            if register is None:
                raise SwapError(
                    'deluxe FaceID wiring: the Plus projection '
                    'layer exposes no register_forward_pre_hook, '
                    'so clip_embeds device placement under CPU '
                    'offload cannot be guaranteed (PR #69)')
            plan.append((layer, register, dtype, device))
        # Pass 2: drop any previous wiring's hooks, then assign
        # + arm the call-time alignment on each layer.
        self._clear_deluxe_hooks()
        for layer, register, dtype, device in plan:
            layer.clip_embeds = faceid_clip_embeds(
                tokens, torch, dtype=dtype, device=device)
            layer.shortcut = True
            self._deluxe_hooks.append(
                register(_align_clip_embeds_hook))
        self.faceid_projection = FACEID_PROJECTION_PLUS
        LOG.info(
            'SDXL FaceID projection: %s -- clip_embeds wired from '
            'the deluxe CLIP ViT-H encoder (tokens %s), shortcut '
            'on, on %d Plus layer(s)',
            FACEID_PROJECTION_PLUS, tuple(tokens.shape), len(plus))

    @staticmethod
    def _build_name(variant, faceid, lora=None):
        """The stated name of one build key: the pipeline class
        plus '+faceid' when the build carries the FaceID attach,
        plus '+lora[<id>@<scale>]' when it carries a trained LoRA
        (PR #77). variant_switches and the switch log line speak
        in these names, so a switch on ANY dimension reads
        honestly. LoRA-less names are exactly the PR #70 names --
        the third dimension is invisible until it is in force."""
        name = variant + ('+faceid' if faceid else '')
        if lora:
            name += '+lora[%s]' % '+'.join(
                '%s@%s' % (pair[0], '%g' % pair[1]) for pair in lora)
        return name

    def _faceid_installed(self):
        """Whether the FaceID component is installed for the
        resident checkpoint (its resolved path is in the load
        context). Direct-injected pipes (no load context) answer
        from the attach state they were handed."""
        if self._load_ctx is not None:
            return bool(self._load_ctx.get('ip_path'))
        return self.ip_loaded

    def _ensure_variant(self, needed, faceid=None, lora=None):
        """Make the resident pipe the BUILD this job's shape
        demands: (pipeline class, FaceID attach, trained LoRA).
        All three dimensions are per job. A pipeline class's
        conditioning contract is per job:
        StableDiffusionXLControlNetPipeline REQUIRES an `image`
        on every call, so reference-only jobs must run the plain
        class and pose jobs the ControlNet class. The FaceID
        attach is likewise per job (PR #70): attaching it flips
        the UNet to requiring image_embeds on every call, so
        only reference jobs may pay for a faceid build. The
        trained LoRA is per job the same way (PR #77): a LoRA is
        build state (loaded adapters + their weights), so a job
        carrying one and a job without must never share a build,
        and a scale change rebuilds. Unlike faceid, lora=None
        means NO LoRA in force -- never "keep the resident's" --
        because a job that did not ask for a LoRA must not
        generate under the previous job's. One pipe resident at
        a time: the other build is dropped (GC + CUDA cache
        release) as the new one is built. A switch is a stated,
        logged event -- never a silent reload. Pipes not built
        by load() (no load context -- direct injection in tests)
        are left exactly as they are. faceid=None keeps the
        resident build's attach dimension (class-only switches
        by legacy callers)."""
        if self._load_ctx is None or self.pipe is None:
            return
        if faceid is None:
            faceid = self._build_faceid
        faceid = bool(faceid)
        # The LoRA dimension accepts the singular spec dict
        # (legacy callers, the detailer re-key) or the stack's
        # spec list; the build key is the tuple of (id, scale)
        # pairs in composition order, None when no LoRA rides.
        specs = [] if lora is None else \
            [lora] if isinstance(lora, dict) else list(lora)
        lora_key = tuple((spec['id'], float(spec['scale']))
                         for spec in specs) or None
        if self.pipe_variant == needed \
                and self._build_faceid == faceid \
                and self._build_lora == lora_key:
            return
        old = self._build_name(self.pipe_variant,
                               self._build_faceid, self._build_lora)
        new = self._build_name(needed, faceid, lora_key)
        LOG.info('SDXL pipeline build switch: %s -> %s', old, new)
        self.variant_switches.append(new)
        try:
            new_pipe = self._build_pipe(needed, faceid=faceid,
                                        lora=specs)
        except SwapError:
            raise
        except Exception as exc:
            raise SwapError(
                'SDXL pipeline build switch to %s failed: %s'
                % (new, exc))
        self.pipe = new_pipe
        self.pipe_variant = needed
        try:
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # --------------------------------------------------------------
    # FaceID embeddings: in-process InsightFace first (auditor
    # root's buffalo_l pack), the auditor venv subprocess as the
    # fallback, a stated SwapError when both routes fail -- never a
    # silent identity-less generation.

    def _reference_file(self, reference):
        """Normalize a reference (path or PIL image) to
        (cache_key, image_path, is_temp). Paths key on
        path+size+mtime (references repeat across a battery); PIL
        images are written to a temp file and key on its bytes."""
        if isinstance(reference, (str, os.PathLike)):
            p = Path(reference)
            if not p.is_file():
                raise SwapError('reference image path is missing: %s'
                                % p)
            stat = p.stat()
            return (('path', str(p), stat.st_size,
                     stat.st_mtime_ns), p, False)
        if hasattr(reference, 'save'):
            fd, name = tempfile.mkstemp(suffix='.png')
            os.close(fd)
            p = Path(name)
            reference.save(str(p))
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            return (('bytes', digest), p, True)
        raise SwapError(
            'reference image must be a file path or a PIL image, '
            'got %s' % type(reference).__name__)

    def _insightface_app(self, pack_name):
        """The cached FaceAnalysis for one InsightFace pack
        under the auditor root (PR #92: per-pack cache -- the
        PuLID route's antelopev2 app and FaceID's buffalo_l app
        are separate instances; neither serves the other route).
        Raises when the pack is not installed."""
        app = self._face_apps.get(pack_name)
        if app is not None:
            return app
        root = auditor_root()
        pack = root / 'models' / pack_name
        if not pack.is_dir():
            raise RuntimeError(
                '%s pack not installed under the auditor root: %s'
                % (pack_name, pack))
        import insightface
        app = insightface.app.FaceAnalysis(
            name=pack_name, root=str(root),
            providers=['CPUExecutionProvider'])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        self._face_apps[pack_name] = app
        if pack_name == 'buffalo_l':
            self._face_app = app
        return app

    def _largest_face(self, pack_name, image_path):
        """The largest detected face of one image under one
        pack's analysis, or None when no face is detected.
        Raises when the stack, the pack, or the image is
        unavailable."""
        import cv2
        app = self._insightface_app(pack_name)
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError('reference image unreadable: %s'
                               % image_path)
        faces = app.get(image)
        if not faces:
            return None
        return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0])
                   * (f.bbox[3] - f.bbox[1]))

    def _embedding_inprocess(self, image_path):
        """buffalo_l normed_embedding of the largest face, or None
        when no face is detected. Raises when the stack or the
        pack is unavailable in this process."""
        face = self._largest_face('buffalo_l', image_path)
        if face is None:
            return None
        return [float(v) for v in face.normed_embedding]

    def _embedding_subprocess(self, image_path):
        """The same embedding via the auditor's own provisioned
        environment (studio_faceid_embed.py under the auditor venv
        interpreter). Returns the vector, or None for no-face;
        raises on any helper failure."""
        root = auditor_root()
        python = auditor_venv_python(root)
        helper = Path(__file__).with_name('studio_faceid_embed.py')
        if not python.is_file():
            raise RuntimeError(
                'auditor venv interpreter not found: %s' % python)
        if not helper.is_file():
            raise RuntimeError('embed helper missing: %s' % helper)
        result = subprocess.run(
            [str(python), str(helper), str(image_path),
             '--root', str(root)],
            capture_output=True, text=True, timeout=600)
        data = None
        for line in reversed((result.stdout or '').splitlines()):
            line = line.strip()
            if line.startswith('{'):
                try:
                    data = json.loads(line)
                except Exception:
                    data = None
                break
        if data is None:
            raise RuntimeError(
                'auditor embed helper produced no verdict (exit %s): '
                '%s' % (result.returncode,
                        (result.stderr or '')[-300:]))
        if data.get('error'):
            raise RuntimeError('auditor embed helper: %s'
                               % data['error'])
        return data.get('embedding')

    def _face_embedding(self, reference):
        """The reference face's buffalo_l normed_embedding (512
        floats), cached per (reference, pack, kind). In-process
        first, auditor venv subprocess on failure; both failing,
        or no face in the reference, is a stated SwapError."""
        key, image_path, is_temp = self._reference_file(reference)
        cache_key = (key, 'buffalo_l', 'normed')
        try:
            if cache_key in self._embedding_cache:
                return self._embedding_cache[cache_key]
            errors = []
            pos = None
            try:
                pos = self._embedding_inprocess(image_path)
            except Exception as exc:
                errors.append('in-process InsightFace: %s' % exc)
                try:
                    pos = self._embedding_subprocess(image_path)
                except Exception as exc2:
                    errors.append('auditor-venv subprocess: %s'
                                  % exc2)
                    raise SwapError(
                        'FaceID embedding failed for the reference '
                        'image (%s)' % '; '.join(errors))
            if pos is None:
                raise SwapError(
                    'no face found in the reference image; FaceID '
                    'identity cannot be computed (a reference with '
                    'no detectable face is a stated failure, never '
                    'a silent identity-less generation)')
            pos = [float(v) for v in pos]
            if len(pos) != 512:
                raise SwapError(
                    'FaceID embedding must be 512 floats (buffalo_l '
                    'normed_embedding), got %d' % len(pos))
            self._embedding_cache[cache_key] = pos
            return pos
        finally:
            if is_temp:
                try:
                    image_path.unlink()
                except OSError:
                    pass

    def _pulid_embedding(self, reference):
        """The PuLID route's ArcFace half (PR #92): the largest
        face's RAW antelopev2 embedding (face.embedding, NOT
        normed_embedding), cached per (reference, pack, kind).

        PuLID was trained on exactly this vector: both reference
        implementations feed `face.embedding` from an
        antelopev2 FaceAnalysis (official pulid/pipeline.py,
        cubiq pulid.py), and only the EVA half is normalized
        before the concat. PR #91 fed buffalo_l's normed vector
        instead -- wrong pack AND wrong scale, an
        out-of-distribution input by construction (the packs'
        spaces are unrelated; the PR #91 canary measured a
        cross-space cosine of 0.0071, which is what unrelated
        bases produce and carries no identity information).

        In-process ONLY, and NO buffalo_l fallback, ever: the
        fallback is precisely the bug class this entry point
        exists to close. A missing pack, a failed analysis, or
        no face in the reference is a stated SwapError."""
        key, image_path, is_temp = self._reference_file(reference)
        cache_key = (key, 'antelopev2', 'raw')
        try:
            if cache_key in self._embedding_cache:
                return self._embedding_cache[cache_key]
            try:
                face = self._largest_face('antelopev2', image_path)
            except Exception as exc:
                raise SwapError(
                    'PuLID antelopev2 embedding failed for the '
                    'reference image (%s); the PuLID route never '
                    'falls back to buffalo_l' % exc)
            if face is None:
                raise SwapError(
                    'no face found in the reference image; PuLID '
                    'identity cannot be computed (a reference with '
                    'no detectable face is a stated failure, never '
                    'a silent identity-less generation)')
            pos = [float(v) for v in face.embedding]
            if len(pos) != 512:
                raise SwapError(
                    'PuLID embedding must be 512 floats '
                    '(antelopev2 raw embedding), got %d' % len(pos))
            self._embedding_cache[cache_key] = pos
            return pos
        finally:
            if is_temp:
                try:
                    image_path.unlink()
                except OSError:
                    pass

    # --------------------------------------------------------------
    # PuLID (PR #91): installed-state, lazy CPU encoders, per-job
    # arming, and the face-detailer post-pass. The mechanism lives
    # in studio_pulid / studio_face_detailer; what lives here is
    # the adapter's side of the contracts.

    def _pulid_installed(self):
        """Whether the PuLID weights component is installed for
        the resident checkpoint. Direct-injected pipes (no load
        context) answer from the built state they were handed."""
        if self._load_ctx is not None:
            return bool(self._load_ctx.get('pulid_path'))
        return self._pulid_model is not None

    def _pulid_eva_installed(self):
        if self._load_ctx is not None:
            return bool(self._load_ctx.get('eva_path'))
        return self._eva_clip is not None

    def _get_pulid_model(self):
        if self._pulid_model is None:
            path = (self._load_ctx or {}).get('pulid_path')
            if not path:
                raise SwapError(
                    'PuLID weights are not installed for this '
                    "checkpoint (catalog 'image-sdxl-pulid')")
            import torch
            import studio_pulid
            try:
                self._pulid_model = studio_pulid.load_pulid_model(
                    path, torch)
            except studio_pulid.PulidError as exc:
                raise SwapError(str(exc))
        return self._pulid_model

    def _get_eva_clip(self):
        if self._eva_clip is None:
            path = (self._load_ctx or {}).get('eva_path')
            if not path:
                raise SwapError(
                    'the PuLID EVA-CLIP encoder is not installed '
                    "for this checkpoint (catalog "
                    "'image-sdxl-pulid-eva-clip')")
            import torch
            import studio_pulid
            try:
                self._eva_clip, self._eva_report = \
                    studio_pulid.load_eva_vision(path, torch)
            except studio_pulid.PulidError as exc:
                raise SwapError(str(exc))
        return self._eva_clip

    def _aligned_face_crop(self, image_path, pack='buffalo_l'):
        """The largest face's 512px landmark-aligned crop as
        (PIL RGB image, alignment), or None when no face is
        detected. alignment names the path that produced the
        crop: 'norm_crop2' (InsightFace's own landmark
        alignment) or 'bbox_fallback' (the margin crop) -- the
        caller stamps it on the job record, because a silent
        alignment downgrade is the same landmine family as a
        silent pack fallback (PR #92, PLAN T4).

        The pack selects the analysis the landmarks come from:
        the PuLID route passes 'antelopev2' so its crop and its
        embedding come from the SAME analysis (the references
        align from antelopev2 detection); the default keeps the
        historical buffalo_l behavior for any other caller.

        PR #92 fix: the pinned insightface's face_align.
        norm_crop2 returns a TUPLE (warped, M) -- PR #91 passed
        the return value straight into cv2.cvtColor and every
        PuLID job would have died on it (the PR #91 canary's
        leg 2 found it in production code, not in its harness).
        """
        import cv2
        app = self._insightface_app(pack)
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError('reference image unreadable: %s'
                               % image_path)
        faces = app.get(image)
        if not faces:
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0])
                   * (f.bbox[3] - f.bbox[1]))
        from PIL import Image
        try:
            from insightface.utils import face_align
            crop, _matrix = face_align.norm_crop2(
                image, landmark=face.kps, image_size=512)
            alignment = 'norm_crop2'
        except Exception as exc:
            LOG.warning(
                'face alignment via norm_crop2 failed (%s); '
                'falling back to the bbox margin crop -- the '
                'downgrade is stamped on the job record', exc)
            x1, y1, x2, y2 = (int(v) for v in face.bbox)
            margin = int(0.35 * max(x2 - x1, y2 - y1))
            crop = image[max(0, y1 - margin):y2 + margin,
                         max(0, x1 - margin):x2 + margin]
            alignment = 'bbox_fallback'
        return Image.fromarray(
            cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), alignment

    def _pulid_eva_features(self, reference):
        """The reference's EVA-CLIP features: (pooled, hidden) --
        pooled a 768-float list, L2-normalized (the reference
        port normalizes id_cond_vit before the concat), hidden
        the tower's 5 intermediate states, CPU tensors. Cached
        per reference like the FaceID embeddings."""
        key, image_path, is_temp = self._reference_file(reference)
        try:
            if key in self._pulid_feature_cache:
                return self._pulid_feature_cache[key]
            aligned = self._aligned_face_crop(
                image_path, pack='antelopev2')
            if aligned is None:
                raise SwapError(
                    'no face found in the reference image; '
                    'PuLID identity cannot be computed (a '
                    'reference with no detectable face is a '
                    'stated failure, never a silent identity-'
                    'less generation)')
            crop, alignment = aligned
            # The alignment path is part of the record (PLAN
            # T4): stamped on the adapter for generate() to
            # copy onto pulid_used, and logged when it is the
            # fallback -- never a silent downgrade.
            self._pulid_alignment = alignment
            if alignment != 'norm_crop2':
                LOG.warning(
                    'PuLID EVA crop for %s used alignment %s',
                    image_path, alignment)
            import numpy as np
            import torch
            import studio_pulid
            tower = self._get_eva_clip()
            from PIL import Image as _Image
            resized = crop.resize(
                (studio_pulid.EVA_IMAGE_SIZE,
                 studio_pulid.EVA_IMAGE_SIZE), _Image.BICUBIC)
            # Whole-crop GRAYSCALE before EVA (PR #92, PLAN
            # T5.1): both references feed EVA a grayscale face
            # (their BiSeNet parse whites the background and
            # grays everything else, and the IDEncoder was
            # trained on features of exactly that input). The
            # face region of an aligned crop -- the semantically
            # dominant region -- now matches the reference
            # exactly; the background stays natural-gray instead
            # of white (full BiSeNet parity is the named
            # follow-up in the fixture, not this PR).
            resized = resized.convert('L').convert('RGB')
            array = np.asarray(resized).astype('float32') / 255.0
            tensor = torch.from_numpy(array).permute(
                2, 0, 1).unsqueeze(0)
            mean = torch.tensor(studio_pulid.EVA_MEAN).view(
                1, 3, 1, 1)
            std = torch.tensor(studio_pulid.EVA_STD).view(
                1, 3, 1, 1)
            tensor = (tensor - mean) / std
            with torch.no_grad():
                pooled, hidden = tower(tensor)
            pooled = pooled / pooled.norm(dim=-1, keepdim=True)
            result = ([float(v) for v in pooled[0]], hidden)
            self._pulid_feature_cache[key] = result
            return result
        finally:
            if is_temp:
                try:
                    image_path.unlink()
                except OSError:
                    pass

    def _arm_pulid(self, reference_image, spec, steps):
        """Compute one PuLID job's ID tokens + per-layer K/V on
        CPU, move the K/V to the pipeline's device, and install
        the wrapping processors on the resident UNet. Returns
        (restore, state): restore() removes the processors and
        disarms the state, and generate() calls it in a finally
        -- a PuLID job leaves the pipe exactly as it found it."""
        import torch
        import studio_pulid
        model = self._get_pulid_model()
        arcface = self._pulid_embedding(reference_image)
        pooled, hidden = self._pulid_eva_features(reference_image)
        id_cond = torch.tensor([list(arcface) + list(pooled)],
                               dtype=torch.float32)
        with torch.no_grad():
            cond = model.image_embeds(id_cond, hidden)
            uncond = model.image_embeds(
                torch.zeros_like(id_cond),
                [torch.zeros_like(h) for h in hidden])
        cond = model.padded(cond, spec['num_zero'], torch)
        uncond = model.padded(uncond, spec['num_zero'], torch)
        kv_cond = model.project(cond)
        kv_uncond = model.project(uncond)
        device = getattr(self.pipe, 'device', None)
        dtype = getattr(self.pipe, 'dtype', None)
        if device is not None:
            def move(pair):
                k, v = pair
                if dtype is not None:
                    return (k.to(device=device, dtype=dtype),
                            v.to(device=device, dtype=dtype))
                return (k.to(device=device), v.to(device=device))
            kv_cond = {i: move(p) for i, p in kv_cond.items()}
            kv_uncond = {i: move(p)
                         for i, p in kv_uncond.items()}
        processors = self.pipe.unet.attn_processors
        names = [name for name in processors
                 if name.endswith('attn2.processor')]
        indices = list(model.layer_indices)
        if len(names) != len(indices):
            raise SwapError(
                'PuLID weights carry %d ip layers but the '
                'resident UNet exposes %d cross-attention '
                'modules; the layer-enumeration contract in '
                'pulid_pinned_api.json does not hold for this '
                'build, so no processor was armed'
                % (len(indices), len(names)))
        # The SHAPE SEQUENCE rides the count (PR #92, PLAN
        # T5.5): count equality cannot detect a same-dimension
        # permutation between the weights' index order and the
        # UNet's processor order, so each weights index's
        # projection output dim must equal the resident attn2
        # module's inner dim, in order. Unverifiable only
        # against a test double (no get_submodule); a real
        # diffusers UNet always introspects.
        unet_dims = studio_pulid.unet_attn2_inner_dims(
            self.pipe.unet)
        if unet_dims is not None:
            shapes = {
                name: tuple(linear.weight.shape)
                for name, linear in model.to_kvs.items()}
            problems = studio_pulid.pulid_shape_problems(
                shapes, unet_dims)
            if problems:
                raise SwapError(
                    'the PuLID layer-enumeration shape sequence '
                    'does not hold for this build, so no '
                    'processor was armed: %s'
                    % '; '.join(problems))
        state = studio_pulid.PulidApplyState(spec, kv_cond,
                                             kv_uncond)
        armed = dict(processors)
        for name, index in zip(names, indices):
            armed[name] = studio_pulid.PulidAttnProcessor(
                processors[name], state, index, torch)
        self.pipe.unet.set_attn_processor(armed)

        def restore():
            state.enabled = False
            try:
                self.pipe.unet.set_attn_processor(processors)
            except Exception:
                pass
        return restore, state

    # --------------------------------------------------------------
    # Face detailer (PR #91): the post-pass studio.finish_sdxl_
    # image invokes when a job asks for it. The pass itself is
    # studio_face_detailer (PIL core, house detector); the redraw
    # is the resident SDXL route's img2img form.

    def _ensure_detailer_build(self):
        """Make the resident build the one the detailer may
        redraw through (PR #92, PLAN T3): the SAME variant and
        the SAME job LoRA, with faceid=False.

        Why: attaching FaceID flips the UNet's config to
        encoder_hid_dim_type='ip_image_proj', and ANY later
        call through that UNet without image_embeds raises
        (diffusers' process_encoder_hidden_states check; the
        PR #91 canary's leg 3 died on exactly this, calling the
        detailer on the load-default faceid build). A FaceID
        job that asks for the detailer hits the same wall in
        production (the finish path runs the pass AFTER the
        job's own generate(), on the job's build). The redraw
        must not inherit that UNet state: the detailer is
        conceptually base model + job LoRA + trigger prompt
        with NO identity adapter (ADetailer's own model -- a
        dedicated base-model pass), so re-keying through the
        same funnel generate() uses is the semantically correct
        build, not just the safe one. The two alternatives stay
        rejected for the plan's stated reasons: dummy embeds
        (the FaceID projection of a zero vector is not zero --
        phantom identity conditioning in a neutral pass) and
        unload_ip_adapter around the pass (mutates the resident
        build's wiring amid the PR #69/#77 state).

        Cost: one rebuild, only when the resident build is a
        faceid build, and only after the job's own generate()
        has produced its image -- nothing in flight is
        disturbed, and the next generate() re-keys for itself
        anyway. A plain build is NOT rebuilt (no-op path)."""
        if self.pipe is None or self._load_ctx is None:
            return
        if not self._build_faceid:
            return
        if self._build_lora is not None \
                and self._job_lora is None \
                and self._job_loras is None:
            raise SwapError(
                'face detailer cannot re-key: the resident '
                'build carries LoRA %r but the job that '
                'produced this image left no LoRA record to '
                'rebuild it with' % (self._build_lora,))
        self._ensure_variant(
            self.pipe_variant, faceid=False,
            lora=self._job_loras if self._job_loras is not None
            else self._job_lora)

    def detail_faces(self, image, trigger=None, prompt=None,
                     denoise=None, seed=None, steps=None):
        """Redraw each detected face of a finished generation
        through the resident route at low denoise and blend it
        back. Returns (image, report) and stamps the report on
        self.face_detail_report for the job record. A no-face
        image comes back untouched with status 'no_face'."""
        import studio_face_detailer as detailer
        self._ensure_detailer_build()
        if denoise is None:
            denoise = detailer.DEFAULT_DENOISE
        text = detailer.detail_prompt(trigger=trigger,
                                      prompt=prompt)

        def redraw(crop, prompt_, denoise_, seed_):
            return self._detail_redraw(crop, prompt_, denoise_,
                                       seed_, steps)
        # Face parsing (PR #106): when the managed BiSeNet
        # component is installed, the detailer blends through
        # the parsing mask; when it is not, installed_parsing
        # returns None and the pass is today's feather blend,
        # byte-identical (side-by-side).
        import studio_face_parsing
        out, report = detailer.detail_faces(
            image, redraw, text, denoise=float(denoise),
            seed=seed,
            parsing=studio_face_parsing.installed_parsing())
        report = dict(report, prompt=text)
        self.face_detail_report = report
        return out, report

    def _detail_redraw(self, crop, prompt, denoise, seed, steps):
        """One crop redrawn as img2img through the resident
        pipeline's OWN components (the documented diffusers
        component-sharing construction): the same checkpoint,
        the same LoRA/build state the job generated under --
        'the same SDXL route' in the brief's words. strength
        IS the img2img denoise."""
        if self.pipe is None:
            raise SwapError('face detailer called with no '
                            'resident pipeline')
        try:
            from diffusers import StableDiffusionXLImg2ImgPipeline
        except Exception as exc:
            raise SwapError('SDXL stack unavailable '
                            '(diffusers): %s' % exc)
        components = dict(self.pipe.components)
        # A ControlNet build's components carry the pose net;
        # the img2img class does not consume it.
        components.pop('controlnet', None)
        pipe = StableDiffusionXLImg2ImgPipeline(**components)
        kwargs = dict(prompt=prompt, negative_prompt='',
                      image=crop, strength=float(denoise),
                      num_inference_steps=int(steps) if steps
                      else 20,
                      guidance_scale=5.0)
        if seed is not None:
            import torch
            kwargs['generator'] = torch.Generator(
                device='cpu').manual_seed(int(seed))
        return pipe(**kwargs).images[0]

    def unload(self, model_id):
        self._clear_deluxe_hooks()
        self.pipe = None
        self.pipe_variant = None
        self._build_faceid = False
        self._build_lora = None
        self.lora_used = None
        self.loras_used = None
        self._pulid_model = None
        self._eva_clip = None
        self._pulid_feature_cache = {}
        self.pulid_used = None
        self.face_detail_report = None
        self._load_ctx = None
        self._controlnet_installed = False
        self._face_app = None
        self._face_apps = {}
        self._job_lora = None
        self._job_loras = None
        self._pulid_alignment = None
        self.ip_loaded = False
        self.faceid_projection = None
        self._deluxe_available = False
        self._clip_tokens_cache = {}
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
                 seed=None, width=1024, height=1024,
                 ip_adapter_scale=None, lora_id=None, lora_path=None,
                 lora_sha256=None, lora_scale=None, loras=None,
                 identity_route=None, pulid_weight=None,
                 pulid_start=None, pulid_end=None):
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

        ip_adapter_scale is the job-level FaceID strength knob
        (settings.ip_adapter_scale, Pluggable Models last-hop PR):
        when a reference image is used and a scale is given, it is
        applied via pipe.set_ip_adapter_scale before the call; when
        absent, the pipeline's own default stands untouched.

        lora_id/lora_path/lora_sha256/lora_scale are the job's
        trained LoRA (PR #77, settings.lora): the queue-resolved
        triple (training-catalog id, promoted file, catalog-pinned
        SHA-256 -- the SHA itself was verified against the file at
        dispatch) plus the job's scale (default 1.0). The triple
        arrives together or not at all: a partial triple, or a
        scale with no LoRA, is a stated SwapError -- a LoRA is
        never silently skipped and never taken from a raw path a
        payload made up. The LoRA is build state (see
        _ensure_variant), and the pair actually in force is
        recorded on self.lora_used for the job record.

        loras is the LoRA stack (settings.loras): a list of
        complete queue-resolved specs, composed in
        the order named, each under its own adapter name at its
        own scale. It is exclusive with the singular triple --
        both in one call is a stated SwapError -- and the specs
        actually in force are recorded on self.loras_used for
        the job record, every entry with its SHA.

        identity_route is the job's identity selection (PR #91,
        settings.identity_route): 'faceid' or 'pulid'; None keeps
        the historical default (FaceID when a reference rides, no
        identity route without one). The routes are mutually
        exclusive per job, structurally and parametrically: a
        pulid job builds faceid=False, and each route refuses
        the other's parameters by name. pulid_weight/pulid_start/
        pulid_end are the PuLID knobs (studio_pulid.validate_
        pulid_params owns their defaults and ranges, including
        the combined-strength guidance when a LoRA rides: PuLID
        0.85 and LoRA 0.8 by default, never both at full). The
        effective spec is recorded on self.pulid_used.
        """
        if not self.ready(self.loaded):
            raise SwapError('SDXL generate called with no resident '
                            'pipeline')
        lora = None
        if lora_id is not None or lora_path is not None \
                or lora_sha256 is not None:
            if not (lora_id and lora_path and lora_sha256):
                raise SwapError(
                    'a trained LoRA must arrive as the '
                    'queue-resolved triple (catalog id, file path, '
                    'recorded SHA-256); got id=%r path=%r sha=%r '
                    '-- SDXL LoRA jobs resolve settings.lora '
                    'through the training catalog at dispatch, '
                    'never by raw path' % (lora_id, lora_path,
                                           lora_sha256))
            if self._load_ctx is None:
                raise SwapError(
                    'trained LoRA %r cannot be applied: the '
                    'resident pipeline was not built by load(), '
                    'and LoRA loading is a build-time attach'
                    % (lora_id,))
            try:
                scale = 1.0 if lora_scale is None \
                    else float(lora_scale)
            except (TypeError, ValueError):
                raise SwapError(
                    'lora_scale must be a number, got %r'
                    % (lora_scale,))
            lora = {'id': lora_id, 'path': lora_path,
                    'sha256': lora_sha256, 'scale': scale}
        elif lora_scale is not None:
            raise SwapError(
                'lora_scale was supplied without a LoRA; a scale '
                'with nothing to weight is a stated failure, not '
                'a silent no-op')
        stack = None
        if loras is not None:
            # The two-LoRA stack (settings.loras): the queue-
            # resolved spec list, in the order the job named
            # them. The surfaces are exclusive -- a job arrives
            # with the singular triple OR the stack, never both
            # (the queue refuses the combination at dispatch;
            # this refusal is the adapter's own backstop for a
            # direct caller). Every spec arrives complete or
            # the stack is refused whole: a partial stack is a
            # stated failure, never a silent single-LoRA job.
            if lora is not None:
                raise SwapError(
                    'a job names its trained LoRAs through the '
                    'singular triple or the loras stack, never '
                    'both; the surfaces are exclusive')
            if not isinstance(loras, list) \
                    or not 1 <= len(loras) <= 8:
                raise SwapError(
                    'the loras stack must be a list of one to '
                    'eight queue-resolved LoRA specs (the eight '
                    'is the dispatch payload-sanity bound), got %r'
                    % (loras,))
            if self._load_ctx is None:
                raise SwapError(
                    'trained LoRA stack %r cannot be applied: '
                    'the resident pipeline was not built by '
                    'load(), and LoRA loading is a build-time '
                    'attach'
                    % ([spec.get('id') if isinstance(spec, dict)
                        else spec for spec in loras],))
            stack = []
            for spec in loras:
                if not isinstance(spec, dict) or not (
                        spec.get('id') and spec.get('path')
                        and spec.get('sha256')):
                    raise SwapError(
                        'every LoRA in the stack must arrive as '
                        'the queue-resolved spec (catalog id, '
                        'file path, recorded SHA-256); got %r -- '
                        'SDXL LoRA jobs resolve settings.loras '
                        'through the training catalog at dispatch, '
                        'never by raw path' % (spec,))
                try:
                    scale = 1.0 if spec.get('scale') is None \
                        else float(spec['scale'])
                except (TypeError, ValueError):
                    raise SwapError(
                        'the loras stack scale for %r must be a '
                        'number, got %r'
                        % (spec.get('id'), spec.get('scale')))
                stack.append({'id': spec['id'], 'path': spec['path'],
                              'sha256': spec['sha256'],
                              'scale': scale})
        # The detailer's re-key (PR #92) needs THIS job's full
        # LoRA dict after the job completes; the build key only
        # retains (id, scale). Stated per job, like lora_used.
        self._job_lora = lora
        self._job_loras = stack
        # Identity route selection (PR #91): resolved BEFORE the
        # build, because the route is a build input (a pulid job
        # builds faceid=False) and a parameter input (each route
        # refuses the other's knobs). See the PR #91 section.
        route = identity_route
        if route is None:
            route = 'faceid' if reference_image is not None \
                else None
        elif route not in ('faceid', 'pulid'):
            raise SwapError(
                "unknown identity_route %r (a job selects "
                "'faceid' or 'pulid'; omitting it keeps the "
                'historical FaceID default)' % (identity_route,))
        pulid_spec = None
        self.pulid_used = None
        if route == 'pulid':
            if reference_image is None:
                raise SwapError(
                    'PuLID identity was selected but the job '
                    'supplies no reference image; PuLID identity '
                    'cannot be computed (a stated failure, never '
                    'a silent identity-less generation)')
            if ip_adapter_scale is not None:
                raise SwapError(
                    'ip_adapter_scale was supplied on a PuLID '
                    'job; that knob belongs to the FaceID route '
                    'and has nothing to weight here -- the '
                    'routes are mutually exclusive per job')
            if not self._pulid_installed():
                raise SwapError(
                    'PuLID identity was selected but the PuLID '
                    'weights are not installed for this '
                    "checkpoint (catalog 'image-sdxl-pulid') -- "
                    'install them in Settings → Models; a PuLID '
                    'job never falls back to FaceID')
            if not self._pulid_eva_installed():
                raise SwapError(
                    'PuLID identity was selected but the '
                    'EVA-CLIP encoder is not installed for this '
                    "checkpoint (catalog "
                    "'image-sdxl-pulid-eva-clip') -- install it "
                    'in Settings → Models')
            import studio_pulid
            try:
                pulid_spec = studio_pulid.validate_pulid_params(
                    pulid_weight, pulid_start, pulid_end,
                    lora_rides=lora is not None or stack is not None)
            except studio_pulid.PulidError as exc:
                raise SwapError(str(exc))
            if lora is not None and lora_scale is None:
                # Combined-strength guidance (study 4.4/4.8):
                # an explicitly scaled LoRA is the job's own
                # choice; an unscaled one takes the stack scale
                # so the pair never runs both at full by default.
                lora = dict(lora, scale=studio_pulid.
                            LORA_STACK_LORA_SCALE)
        elif pulid_weight is not None or pulid_start is not None \
                or pulid_end is not None:
            raise SwapError(
                'PuLID parameters (pulid_weight/pulid_start/'
                'pulid_end) were supplied on a %s job; they '
                'belong to the PuLID route and have nothing to '
                'weight here -- the routes are mutually '
                'exclusive per job'
                % (route or 'reference-less'))
        # The build is a per-job contract, on both dimensions.
        # Pipeline class: the ControlNet class REQUIRES a
        # conditioning `image` on every call (check_inputs in
        # the pinned diffusers), so a reference-only job on that
        # class dies before IP-Adapter ever runs -- pose jobs
        # build the ControlNet variant, everything else the
        # plain one. FaceID attach: load_ip_adapter flips the
        # UNet to encoder_hid_dim_type='ip_image_proj', which
        # requires image_embeds on EVERY call -- a reference-less
        # job has no embeds to pass and dies on the requirement
        # (live defect fea7a91d, PR #70), so only a job carrying
        # a reference (with the component installed) builds with
        # FaceID attached. A reference with NO component keeps
        # the stated failure below, exactly as before.
        if pose_image is not None and not self._controlnet_installed \
                and self._load_ctx is not None:
            raise SwapError('pose image supplied but the OpenPose '
                            'ControlNet is not installed for this '
                            'checkpoint')
        self._ensure_variant(
            'controlnet' if pose_image is not None else 'plain',
            faceid=route == 'faceid'
            and reference_image is not None
            and self._faceid_installed(),
            lora=stack if stack is not None else lora)
        # The build in force IS the LoRA usage: stamp it for the
        # job record (finish_sdxl_image copies it onto the row,
        # the faceid_projection precedent). Stamped after the
        # ensure so a failed build switch never claims a LoRA the
        # pipe does not carry; None on a LoRA-less job, exactly
        # the resident build's truth either way.
        self.lora_used = {'id': lora['id'],
                          'scale': float(lora['scale'])} \
            if lora else None
        self.loras_used = [
            {'id': spec['id'], 'scale': float(spec['scale']),
             'sha256': spec['sha256']} for spec in stack] \
            if stack else None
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
        if reference_image is not None and route == 'faceid':
            if not self.ip_loaded:
                raise SwapError('reference image supplied but the '
                                'IP-Adapter FaceID weights are not '
                                'installed for this checkpoint')
            if self._deluxe_available:
                # Deluxe path, chosen at build time: wire the
                # Plus projection with THIS reference's CLIP
                # tokens before anything else touches the pipe.
                # A wiring failure is a stated SwapError here --
                # the job fails named, it never falls back to the
                # plain path mid-job.
                self._wire_deluxe_projection(self.pipe,
                                             reference_image)
            if ip_adapter_scale is not None:
                self.pipe.set_ip_adapter_scale(
                    float(ip_adapter_scale))
            # FaceID is embeds-only under image_encoder_folder=None:
            # ip_adapter_image (a picture) is unusable without the
            # CLIP encoder -- the pipeline dereferences the None
            # encoder. What the adapter gets is the reference face's
            # buffalo_l normed_embedding, precomputed, in the
            # [uncond-zeros, cond] entry the CFG chunk expects.
            import torch
            pos = self._face_embedding(reference_image)
            dtype = getattr(self.pipe, 'dtype', None)
            kwargs['ip_adapter_image_embeds'] = [
                faceid_embeds_entry(pos, torch, dtype=dtype)]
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
        if pulid_spec is not None:
            # PuLID is call state (PR #91): arm the processors,
            # advance the window state from the pipeline's own
            # step callback, and restore the pipe in a finally --
            # a failed PuLID job leaves no processor armed for
            # the next job on this resident build.
            restore, state = self._arm_pulid(
                reference_image, pulid_spec, steps)
            self.pulid_used = {
                'method': pulid_spec['method'],
                'weight': pulid_spec['weight'],
                'start': pulid_spec['start'],
                'end': pulid_spec['end']}
            if self._pulid_alignment is not None:
                # Which alignment produced the EVA crop is part
                # of what ran (PR #92, PLAN T4).
                self.pulid_used['alignment'] = \
                    self._pulid_alignment

            def _pulid_step(pipe, step_index, timestep,
                            callback_kwargs, _state=state,
                            _steps=steps):
                # Sigma gating (PR #92): read THIS step's sigma
                # from the resident scheduler's own table (set
                # for this call by the time the callback fires);
                # a pipe double without a scheduler leaves the
                # state on its fraction fallback.
                table = None
                scheduler = getattr(pipe, 'scheduler', None)
                sigmas = getattr(scheduler, 'sigmas', None) \
                    if scheduler is not None else None
                if sigmas is not None and len(sigmas):
                    table = [float(s) for s in sigmas]
                sigma = None
                if table is not None \
                        and step_index < len(table):
                    sigma = table[step_index]
                _state.advance(step_index, _steps, sigma=sigma,
                               sigmas=table)
                return callback_kwargs
            kwargs['callback_on_step_end'] = _pulid_step
            kwargs['callback_on_step_end_tensor_inputs'] = \
                ['latents']
            try:
                return self.pipe(**kwargs).images[0]
            finally:
                restore()
        return self.pipe(**kwargs).images[0]


class WanAdapter:
    """diffusers-class Wan 2.2 TI2V-5B video plugin (PR 2).

    Loads the official diffusers distribution (a folder model) the
    8GB way, per the catalog entry's declared loader options: the
    DiT (transformer) loads in bf16 and, when the loader declares
    it, is put under diffusers' layerwise casting with fp8-e4m3
    as a STORAGE-ONLY dtype (PR #89; the Dtype paragraph below --
    there is no official quantized artifact, and the GGUF/FP8-file
    builds that exist target loaders the Studio does not have;
    see the catalog row's decision note) -- the umt5-xxl text
    encoder stays bf16 pinned to CPU, the VAE decodes tiled +
    sliced, and the pipeline runs under sequential CPU offload
    (PR #88; the Offload paragraph below). Heavy imports are lazy,
    exactly like SdxlAdapter: this module imports clean with no
    torch/diffusers present, and a missing install or missing stack
    is a stated SwapError, never an import-time crash.

    Segment contract: generate_segment() produces ONE 5-second
    segment's frames through the resident pipeline (text-to-video,
    or image-to-video when the job supplies a first frame) and
    write_segment() exports them to <job folder>/video.mp4 -- the
    exact artifact the existing segment workflow (generate segment
    -> audit -> chain, settings.continue_from joining in
    studio.finish) already consumes. The workflow's contract, the
    queue's priorities and the audit surfaces are untouched; this
    adapter only changes WHICH engine renders the segment.

    Pipeline class (PR #85): the class is chosen at load from the
    installed folder's OWN model_index.json -- and the field that
    decides is expand_timesteps, NOT _class_name. The TI2V-5B
    folder's index names _class_name 'WanPipeline', and PR #59
    followed it: in the pinned diffusers 0.40.0 that class's
    __call__ has NO frame parameter at all, so the first live TI2V
    job (e86fd040, 2026-12-25) died in 3 seconds with "WanPipeline
    .__call__() got an unexpected keyword argument 'image'". The
    checkpoint's image-to-video surface in the pinned stack is
    WanImageToVideoPipeline with expand_timesteps=True -- the flag
    the same model_index.json declares -- built from the same
    components, with image_encoder/image_processor None (the
    folder ships neither, and the TI2V transformer's image_dim is
    None, so no CLIP embeds are consumed). A folder without the
    TI2V flag keeps WanPipeline: the text-to-video class stays the
    route for text-only Wan entries, side by side. Both classes'
    __call__ surfaces are pinned in wan_pinned_api.json
    (call_surface) and walked by the test suite.

    Offload (PR #88): SEQUENTIAL CPU offload is the only offload
    this adapter applies, and the fp8 DiT is why no stronger
    residency exists: the official bf16 DiT shards total
    19,999,224,632 bytes (the catalog's verified figure), so the
    fp8-e4m3 cast still leaves ~9.31 GiB (~9,536 MiB) of weight
    bytes -- more than the whole 8,192 MiB card, before the VAE,
    activations or the CUDA context. Fully resident is
    arithmetically impossible. Model CPU offload's unit is the
    whole DiT module, and job 258b0fbf (2026-12-25) died
    NATIVELY inside that hook's first-forward device move
    (CpuOffload.pre_forward -> UserCpuOffloadHook.init_hook ->
    PreTrainedModel.to() -> the CPU allocator's unhandled hard
    error; proven by py-spy stacks), leaving a zombie process
    wearing 'running' for ~20 minutes. Sequential offload hooks
    each submodule individually, so the largest single device
    move is one transformer block and no whole-model init move
    is ever performed. A loader dict still naming
    'model-cpu-offload' for this adapter is refused by name at
    load. The decision and its numbers are pinned in
    wan_pinned_api.json (offload_contract); the live peak under
    sequential offload is measured by no repo record -- the
    acceptance job is its canary.

    Dtype (PR #89): fp8 is a STORAGE format on this adapter,
    never a compute dtype. Before PR #89 the loader's fp8-e4m3
    declaration was honored as a whole-module load-time cast
    (torch_dtype=torch.float8_e4m3fn), which made
    transformer.dtype REPORT fp8 -- and the pinned pipeline
    believes that report: pipeline_wan_i2v.py reads
    transformer.dtype and casts its prompt embeds, image embeds
    and latents to it, so fp8 latents reached patch_embedding (a
    Conv3d) and cuDNN refused them (acceptance attempt six,
    2026-12-25: "getCudnnDataTypeFromScalarType() not supported
    for Float8_e4m3fn"). On this card (Ampere) no PyTorch kernel
    executes fp8 at all; fp8 can only ever be how weights REST.
    The load now always builds the transformer in bf16 and, for
    the catalog's 'fp8-e4m3' declaration, calls
    transformer.enable_layerwise_casting(storage_dtype=fp8,
    compute_dtype=bf16): upstream's hooks (pinned diffusers
    0.40.0) keep each hooked leaf's weights in fp8 at rest and
    upcast per forward, skipping patch_embedding /
    condition_embedder / norm modules (the model's own declared
    skip lists), and get_parameter_dtype is hook-aware, so
    transformer.dtype reads bf16 and the pipeline keeps its
    latents bf16. The loader key keeps its name and value; its
    MEANING is redefined by this paragraph: 'fp8-e4m3' now names
    the storage dtype under layerwise casting, never a load
    cast. 'bf16' loads plain bf16 with no casting. Any other
    value is refused by name before anything loads, exactly
    like the offload refusal below. The propagation rule, the
    hook rule and the model's skip lists are pinned in
    wan_pinned_api.json (dtype_propagation).

    Export (PR #89): write_segment's default exporter is
    diffusers' encode_video -- the PyAV path (av==18.1.0 is
    pinned house-wide), the same writer the H3 engine's
    decode_to_file already uses. The previous default,
    export_to_video, requires imageio+imageio-ffmpeg (or an
    OpenCV fallback); NEITHER exists anywhere in this repo, so
    the first successful generation would have died at the mp4
    write. The retired surface is recorded in
    wan_pinned_api.json (export_surface).

    Heartbeat + throat (PR #88): generate_segment always passes
    a callback_on_step_end to the pipeline. The callback reports
    each denoising step through self.progress (a callable the
    Studio wires to its events log per job; None leaves the
    reports silent) and checks self.abort_event: request_abort()
    -- called by Studio.cancel() through the residency -- makes
    the next step boundary raise WanAbortError, unwinding the
    call so the finish path settles the job 'cancelled'. Before
    PR #88 the Wan branch wrote no progress records at all (a
    running Wan job wore the queue phase() default, 'Starting
    local engine', for its whole life) and queue cancel could
    not reach an in-process Wan job at all (Studio.cancel acted
    only on the H3 subprocess handle).
    """

    # The 8GB segment envelope: 832x480 at 24fps, 121 frames is
    # 5.04s and satisfies the Wan VAE's 4n+1 frame rule. The
    # model's native 720p does not fit an 8GB card under offload
    # alongside the fp8 DiT; jobs may narrow further via settings,
    # never widen past what residency already gated.
    SEGMENT_DEFAULTS = {'width': 832, 'height': 480,
                        'num_frames': 121, 'fps': 24,
                        'steps': 30, 'guidance': 5.0}

    def __init__(self):
        self.pipe = None
        self.loaded = None
        self.pipeline_class = None
        self.loader_options = {}
        # PR #88 heartbeat + throat state: the abort event is
        # per-generation (generate_segment clears it on entry;
        # request_abort sets it from any thread), and progress
        # is the Studio's per-job events-log callable or None.
        self.abort_event = threading.Event()
        self.progress = None

    def request_abort(self):
        """Cooperative cancel for a running generation (PR #88):
        the step callback raises WanAbortError at the next step
        boundary. Setting the event on an idle adapter is
        harmless -- the next generate_segment clears it on
        entry, so an abort is scoped to the generation running
        when it lands."""
        self.abort_event.set()

    def _report(self, message):
        """One heartbeat line through the Studio's progress
        hook. A failing hook must never fail a generation: the
        heartbeat is evidence, not machinery."""
        hook = self.progress
        if hook is None:
            return
        try:
            hook(message)
        except Exception:
            pass

    def _model_path(self, entry):
        for path in entry.get('paths') or []:
            if path:
                return path
        raise SwapError(
            'Wan 2.2 model is not installed: this entry carries no '
            'installed model path (generation-time resolution '
            'supplies it from the catalog install records; install '
            'the model in Settings → Models first)')

    def load(self, model_id, entry):
        path = self._model_path(entry)
        from pathlib import Path
        if not Path(path).exists():
            raise SwapError('Wan 2.2 model path is missing: %s' % path)
        try:
            import torch
            from diffusers import (AutoencoderKLWan,
                                   WanImageToVideoPipeline, WanPipeline,
                                   WanTransformer3DModel)
            # UMT5EncoderModel is a transformers class -- diffusers
            # has never exported it (its own Wan pipeline imports it
            # from transformers). PR #59 sourced it from diffusers
            # and the first real Wan job died at swap on the import
            # (PR #72); the pinned surface is recorded in
            # wan_pinned_api.json and walked by the test suite.
            from transformers import UMT5EncoderModel
        except Exception as exc:
            raise SwapError('Wan stack unavailable (torch/diffusers): '
                            '%s' % exc)
        # Pipeline class from the model's own declaration (PR #85;
        # see the class docstring): the TI2V folder's
        # model_index.json declares expand_timesteps=true, which is
        # the Wan2.2 TI2V marker in the pinned stack -- its frame
        # surface is WanImageToVideoPipeline. The index's
        # _class_name ('WanPipeline') is the text-to-video class and
        # has no frame parameter; following it was the e86fd040
        # defect. An unreadable or flag-less index keeps the
        # text-to-video class, exactly the pre-#85 behavior.
        ti2v = False
        try:
            index = json.loads(
                (Path(path) / 'model_index.json').read_text(
                    encoding='utf-8'))
            ti2v = bool(index.get('expand_timesteps'))
        except (OSError, ValueError, AttributeError):
            ti2v = False
        pipeline_class = (WanImageToVideoPipeline if ti2v
                          else WanPipeline)
        loader = entry.get('loader') or {}
        # The offload contract (PR #88; see the class docstring
        # and wan_pinned_api.json's offload_contract): sequential
        # CPU offload is the only offload this adapter applies,
        # decided and refused HERE, before any component loads --
        # a refused load builds nothing. The fp8 DiT's ~9,536
        # MiB of weight bytes exceed the whole 8,192 MiB card,
        # so no resident placement exists; model CPU offload --
        # whose unit is the whole DiT module, moved by its hook
        # in one init alignment -- is the configuration that
        # died natively in job 258b0fbf, and a loader dict still
        # naming it for this adapter is refused by name rather
        # than silently honored or silently replaced.
        offload = loader.get('offload') or \
            'sequential-cpu-offload'
        if offload == 'model-cpu-offload':
            raise SwapError(
                'Wan 2.2 load refused: model CPU offload is '
                'not supported by this adapter since job '
                '258b0fbf (its whole-module device move died '
                'natively inside the offload hook); the '
                'catalog entry must declare sequential CPU '
                'offload')
        if offload != 'sequential-cpu-offload':
            raise SwapError(
                'Wan 2.2 load refused: unknown offload mode '
                '%r (this adapter applies sequential CPU '
                'offload only)' % (offload,))
        # The dtype contract (PR #89; see the class docstring's
        # Dtype paragraph): the transformer ALWAYS loads in
        # bf16. The loader's transformer_dtype names a STORAGE
        # policy, never a load cast: 'fp8-e4m3' puts the loaded
        # transformer under layerwise casting (fp8 at rest,
        # bf16 per forward, transformer.dtype reading bf16);
        # 'bf16' (or an absent key) loads plain bf16. Before
        # PR #89 'fp8-e4m3' was a whole-module fp8 load cast
        # and any other value silently meant bf16; an unknown
        # value is now refused by name here, beside the offload
        # refusal, before any component loads.
        dtype_mode = loader.get('transformer_dtype') or 'bf16'
        if dtype_mode not in ('bf16', 'fp8-e4m3'):
            raise SwapError(
                'Wan 2.2 load refused: unknown transformer '
                'dtype mode %r (this adapter loads bf16 and '
                'optionally stores fp8 under layerwise casting; '
                'a load-time fp8 cast is the PR #89 defect)'
                % (dtype_mode,))
        try:
            text_encoder = UMT5EncoderModel.from_pretrained(
                path, subfolder='text_encoder',
                torch_dtype=torch.bfloat16)
            transformer = WanTransformer3DModel.from_pretrained(
                path, subfolder='transformer',
                torch_dtype=torch.bfloat16)
            if dtype_mode == 'fp8-e4m3':
                # Storage-only fp8 (PR #89): upstream's hooks
                # keep each hooked leaf's weights fp8 at rest
                # and upcast to bf16 per forward; the model's
                # own skip lists keep patch_embedding,
                # condition_embedder and the norms in bf16.
                # Applied to the loaded transformer BEFORE
                # pipeline assembly and before sequential
                # offload is enabled -- the documented order.
                transformer.enable_layerwise_casting(
                    storage_dtype=torch.float8_e4m3fn,
                    compute_dtype=torch.bfloat16)
            vae = AutoencoderKLWan.from_pretrained(
                path, subfolder='vae', torch_dtype=torch.float32)
            # from_pretrained reads the folder's model_index.json
            # for the pipeline config (expand_timesteps, scheduler,
            # tokenizer), so the I2V class is built with the
            # checkpoint's declared TI2V config and no image_encoder
            # (the folder ships none; it is an optional component
            # and the TI2V transformer consumes no CLIP embeds).
            self.pipe = pipeline_class.from_pretrained(
                path, text_encoder=text_encoder,
                transformer=transformer, vae=vae,
                torch_dtype=torch.bfloat16)
            self.pipeline_class = pipeline_class.__name__
            # 8GB discipline: the 11GB text encoder rests on
            # the CPU; everything else moves per-submodule
            # under sequential offload (below).
            if loader.get('text_encoders') == 'cpu':
                self.pipe.text_encoder.to('cpu')
            # The offload decided (and refused, where named
            # wrong) before the try: sequential only (PR #88).
            self.pipe.enable_sequential_cpu_offload()
            if loader.get('vae_tiling'):
                self.pipe.vae.enable_tiling()
            if loader.get('vae_slicing'):
                self.pipe.vae.enable_slicing()
            self.loader_options = dict(loader)
        except SwapError:
            raise
        except Exception as exc:
            self.pipe = None
            self.pipeline_class = None
            raise SwapError('Wan 2.2 load failed: %s' % exc)
        self.loaded = model_id

    def unload(self, model_id):
        self.pipe = None
        self.pipeline_class = None
        self.loader_options = {}
        self.progress = None
        self.abort_event.clear()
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

    def generate_segment(self, prompt, image=None,
                         negative_prompt='', seed=None, **overrides):
        """One segment's frames through the resident pipeline.

        image=None is text-to-video; an image makes it
        image-to-video (the TI2V route's first-frame conditioning,
        e.g. a chained segment's anchor frame). Which of the two
        the resident pipeline accepts is the load-time class
        decision (see the class docstring): the TI2V pipeline
        requires the frame, the text-to-video pipeline refuses
        one -- both as stated SwapErrors here, never a raw
        TypeError from inside the pipe. Frame counts must
        satisfy the Wan VAE's temporal rule (4n+1); anything else
        is a stated failure here, not a surprise inside the pipe.

        Frame-mode contract (PR #87): the adapter accepts a
        frame in ANY PIL mode and always hands the pipeline an
        RGB frame. The conversion is the adapter's own, at this
        seam, so every caller is covered -- the Studio's Wan
        branch today, chained-segment anchor frames tomorrow;
        callers keep their own opens and never pre-convert. The
        Wan VAE is built for patchified RGB and the vendored
        video processor never converts modes (see the seam
        comment below), so an unconverted alpha channel is a
        generation-time death inside the VAE, not a choice the
        caller gets to make.

        Returns the frame list; write_segment() puts them on disk
        as the workflow's video.mp4.
        """
        if not self.ready(self.loaded):
            raise SwapError('Wan 2.2 generate called with no '
                            'resident pipeline')
        # Per-generation abort scope (PR #88): an abort belongs
        # to the generation running when it lands; clearing here
        # keeps a stale request (an idle adapter poked by a
        # cancel that arrived after its job settled) from
        # poisoning the next segment.
        self.abort_event.clear()
        opts = dict(self.SEGMENT_DEFAULTS)
        for key in opts:
            if key in overrides:
                opts[key] = overrides[key]
        if (int(opts['num_frames']) - 1) % 4 != 0:
            raise SwapError(
                'Wan 2.2 frame count must be 4n+1 (the VAE temporal '
                'stride), got %s' % (opts['num_frames'],))
        # The frame contract follows the resident class (PR #85):
        # WanImageToVideoPipeline REQUIRES the frame -- its
        # check_inputs raises without one -- and WanPipeline has no
        # image parameter at all, so a frame forwarded to it dies
        # inside the pipe with the raw TypeError job e86fd040 died
        # of. Both mismatches are stated failures here, at the
        # adapter, before any GPU work. A pipe injected without a
        # load() (pipeline_class None, the test seam) keeps the
        # historical forward-what-you-are-given behavior.
        if (self.pipeline_class == 'WanImageToVideoPipeline'
                and image is None):
            raise SwapError(
                'Wan 2.2 TI2V generation requires a first frame: '
                'the resident WanImageToVideoPipeline takes the '
                'frame as its image argument and refuses a '
                'frame-less call; a text-only run belongs to a '
                'text-to-video Wan entry (WanPipeline)')
        if (self.pipeline_class == 'WanPipeline'
                and image is not None):
            raise SwapError(
                'Wan 2.2 text-to-video pipeline (WanPipeline) has '
                'no image parameter; a job carrying a first frame '
                'names the TI2V entry, whose resident pipeline is '
                'WanImageToVideoPipeline')
        # Frame-mode normalization (PR #87; the frame contract in
        # the docstring above): any non-RGB PIL frame is converted
        # to RGB HERE, after the class/frame refusals (a frame
        # offered to the text-to-video class still refuses by
        # name, unconverted) and before the pipeline kwargs are
        # built. The vendored Wan VideoProcessor never converts:
        # it has no __init__ override and its do_convert_rgb
        # defaults False, so a frame's own channels are exactly
        # what prepare_latents hands the VAE as the video
        # condition. Job 5aab6af0's keeper frame is an RGBA PNG
        # (alpha 237-255): its 4 channels patchify (patch_size 2)
        # to 16, and AutoencoderKLWan's conv_in -- built
        # faithfully from the checkpoint's own vae/config.json,
        # in_channels 12 = patchified RGB (3 x 2 x 2) -- refused
        # them. The checkpoint is innocent; the frame wore a
        # fourth channel. An RGB frame passes through as the
        # identical object (no copy, no conversion), and a
        # non-PIL frame (no .mode -- the historical forward-what-
        # you-are-given seam) is untouched.
        if image is not None and getattr(image, 'mode', None) \
                not in (None, 'RGB'):
            image = image.convert('RGB')
        kwargs = dict(prompt=prompt,
                      negative_prompt=negative_prompt or None,
                      height=int(opts['height']),
                      width=int(opts['width']),
                      num_frames=int(opts['num_frames']),
                      num_inference_steps=int(opts['steps']),
                      guidance_scale=float(opts['guidance']))
        if image is not None:
            kwargs['image'] = image
        if seed is not None:
            import torch
            kwargs['generator'] = torch.Generator(
                device='cpu').manual_seed(int(seed))
        # Heartbeat + throat (PR #88): the step callback is
        # ALWAYS passed -- it is the generation's only pulse
        # and its only reachable cancel. Per-step is the
        # pipeline's natural cadence at this envelope (30
        # steps), so the reports are per-step with no further
        # throttling; the lines around the call bound the
        # stages the callback cannot see (conditioning before
        # step 1, decode after the last step), so a stall or
        # a native death leaves its last stage on the record
        # instead of the silence job 258b0fbf left.
        steps_total = int(opts['steps'])

        def _step_end(pipe, step_index, timestep,
                      callback_kwargs):
            if self.abort_event.is_set():
                raise WanAbortError(
                    'Wan generation aborted at denoising step '
                    '%d of %d (cooperative cancel)'
                    % (step_index + 1, steps_total))
            self._report('denoising step %d/%d'
                         % (step_index + 1, steps_total))
            return callback_kwargs

        kwargs['callback_on_step_end'] = _step_end
        self._report(
            'pipeline call started: conditioning, then %d '
            'denoising steps at %dx%d, %d frames'
            % (steps_total, int(opts['width']),
               int(opts['height']), int(opts['num_frames'])))
        frames = self.pipe(**kwargs).frames[0]
        self._report('pipeline call returned: sampling and '
                     'decode complete')
        return frames

    def write_segment(self, frames, folder, fps=None,
                      exporter=None):
        """Export segment frames to <folder>/video.mp4 -- the
        artifact name the segment workflow's finish/join/audit
        stages already read. Returns the file path.

        The default exporter (PR #89) is diffusers'
        encode_video -- the PyAV writer (av==18.1.0 is pinned
        house-wide), the same function the H3 engine's
        decode_to_file writes its segments through. The previous
        default, export_to_video, requires imageio +
        imageio-ffmpeg (or an OpenCV fallback); neither exists
        anywhere in this repo, so a successful generation would
        have died at this write. encode_video's own call shape
        is (video, fps, output_path) and it returns None, so the
        default is adapted through a closure that keeps THIS
        method's injected-exporter seam -- exporter(frames,
        target, fps=...) -- byte-identical for existing callers
        and tests."""
        from pathlib import Path
        target = Path(folder) / 'video.mp4'
        if exporter is None:
            from diffusers.utils import encode_video

            def exporter(frames_, target_, fps):
                encode_video(frames_, fps=int(fps),
                             output_path=str(target_))
        exporter(frames, str(target),
                 fps=int(fps or self.SEGMENT_DEFAULTS['fps']))
        return str(target)


def pinned_api_problems(module_path=None, fixture_path=None):
    """The PR #72 pinned-API surface check, as a startup self-test
    (audit 4.3, folded into PR #79): walk WanAdapter's ACTUAL imports
    (AST over this module's real source) against the recorded pinned
    surface in wan_pinned_api.json and return the problems found --
    empty means every adapter import resolves in the pinned
    libraries' real exports and none imports a name verified absent
    (the UMT5-from-diffusers defect). The test suite walks the same
    surface at test time; running it once at backend start turns a
    mid-job SwapError into a boot-time diagnosis in the log. Cheap
    and import-free: nothing here imports torch/diffusers."""
    import ast as _ast
    module_path = Path(module_path) if module_path else Path(__file__)
    fixture_path = Path(fixture_path) if fixture_path else \
        module_path.parent / 'wan_pinned_api.json'
    try:
        surface = json.loads(fixture_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        return ['pinned API fixture unreadable: %s: %s'
                % (fixture_path, exc)]
    try:
        tree = _ast.parse(module_path.read_text(encoding='utf-8'))
    except (OSError, SyntaxError) as exc:
        return ['adapter module unreadable: %s: %s' % (module_path, exc)]
    pairs = set()
    for node in _ast.walk(tree):
        if isinstance(node, _ast.ClassDef) and node.name == 'WanAdapter':
            for sub in _ast.walk(node):
                if isinstance(sub, _ast.ImportFrom) and sub.module:
                    for alias in sub.names:
                        pairs.add((sub.module, alias.name))
                elif isinstance(sub, _ast.Import):
                    for alias in sub.names:
                        pairs.add((alias.name.split('.')[0], None))
    if not pairs:
        return ['WanAdapter imports not found in %s -- the surface '
                'walk is vacuous' % module_path]
    modules = surface.get('modules') or {}
    stdlib = set((surface.get('stdlib') or {}).get('modules') or [])
    absent = surface.get('absent') or {}
    problems = []
    for module, name in sorted(pairs):
        if module in stdlib:
            continue  # stdlib: recorded, not a stack surface
        if module not in modules:
            problems.append(
                'WanAdapter imports from unrecorded module %r -- '
                'verify it against the pinned source and record it '
                'in wan_pinned_api.json before trusting it' % (module,))
            continue
        if name is None:
            continue  # bare module import; declared in the fixture
        if name in (absent.get(module) or []):
            problems.append(
                'WanAdapter imports %s from %s, where the pinned '
                'surface verifiably does NOT carry it (the PR #72 '
                'defect)' % (name, module))
            continue
        exports = modules[module].get('exports')
        if exports is None:
            problems.append(
                'module %r is recorded without an export surface; '
                'record one in wan_pinned_api.json' % (module,))
        elif name not in exports:
            problems.append(
                'WanAdapter imports %s from %s, which is not in the '
                'recorded pinned surface for that module -- verify '
                'against the pinned source and record it, or fix '
                'the import' % (name, module))
    return problems


def default_adapters():
    managed = ManagedAdapter()
    return {'sdxl-diffusers': SdxlAdapter(),
            'wan-diffusers': WanAdapter(),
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
        # Per-row safety margin: a catalog row may declare its
        # own safety_mib, resolved through registry_entry; the
        # residency-wide margin is the default for every row
        # that does not. The Wan row declares 512 (see its
        # catalog comment): footprint 6800 + the global 1024
        # demanded all but 368 MiB of the card, which a live
        # desktop cannot reliably give, while 512 still guards
        # the probe-to-load gap the margin exists for.
        safety = entry.get('safety_mib')
        safety = self.safety_mib if safety is None else int(safety)
        free = self.probe()
        if needed and free < needed + safety:
            raise SwapError(
                'insufficient free VRAM for %s after unload: need '
                '%d MiB (footprint %d + safety %d), have %d MiB'
                % (model_id, needed + safety, needed,
                   safety, free))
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

    def resident_adapter(self, model_id):
        """The adapter holding model_id, or None when model_id is
        not the verified resident model. The generation hop
        (studio.start_image's SDXL branch) goes through here so it
        can only ever reach the pipeline ensure() verified -- never
        a second load, never a stale adapter."""
        if self.resident != model_id:
            return None
        adapter = self.adapters.get(self._resident_adapter)
        if adapter is None or not adapter.ready(model_id):
            return None
        return adapter

    def release(self):
        if self.resident is not None:
            self._adapter({'adapter': self._resident_adapter}).unload(
                self.resident)
            self.resident = None
            self._resident_adapter = None

    _resident_adapter = None
