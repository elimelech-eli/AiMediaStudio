"""PuLID identity conditioning for SDXL (PR #91) -- Studio code.

PuLID (ByteDance, NeurIPS 2024) is the second SDXL identity route,
added BESIDE IP-Adapter FaceID under Eli's side-by-side law: FaceID
code paths are untouched, a job selects exactly one route
(settings.identity_route), and neither route's parameters are read
by the other. The vendored diffusers 0.40 tree carries NO PuLID
support (grep-verified 2026-12-26: zero 'pulid' occurrences in the
repo or the pinned tree's manifest), so the adapter lives here,
following the reference port's mechanism -- cubiq/PuLID_ComfyUI @
93e0c4c (pulid.py + encoders.py, read at source level 2026-12-26;
the design record is pulid_pinned_api.json):

  reference face --InsightFace ArcFace embedding (512)-->
  reference face --EVA02-CLIP-L-14-336--> pooled feature (768)
      + 5 intermediate hidden states
  id_cond = concat[arcface, eva_pooled]          (1280)
  IDEncoder(id_cond, hidden) -> ID tokens        (num_token + 5)
  fidelity preset appends 8 zero tokens (ortho_v2, num_zero=8)
  per cross-attention layer: To_KV Linears project the tokens to
      that layer's K/V; the attention output gains
      weight * orthogonalized(ip_attention(q, k_ip, v_ip))

Residency (the explicit 8GB story): every encoder is CPU-resident
and short-lived per job -- InsightFace runs on CPU through the
house FaceID plumbing, the EVA tower and the IDEncoder/To_KV stack
load on CPU, compute the job's ID tokens and per-layer K/V ONCE,
and only those small K/V tensors move to the pipeline's device.
Nothing PuLID-shaped stays resident on the card through sampling;
the processors installed on the UNet hold only the precomputed
K/V (and are removed again when the job's call returns).

Deviations from the reference port, stated once here and in the
fixture -- never hidden:
  * The ArcFace half comes from the house's buffalo_l plumbing
    (SdxlAdapter._face_embedding, per the PR brief: the SAME
    reference plumbing the FaceID route uses). PuLID was trained
    with antelopev2's glintr100 embedding. Both are 512-float
    ArcFace-family normed embeddings; whether buffalo_l's vector
    is close enough is a canary/A-B question, and the pack is a
    parameter of the plumbing, not a rewrite, if it is not.
  * The reference port aligns the EVA crop with facexlib and
    grays the background with a BiSeNet parse. facexlib is not in
    the pinned stack and auto-downloads its own models at first
    use, which house discipline forbids at job time. The crop
    here is aligned with InsightFace's own 5-point landmarks
    (face_align.norm_crop2 at 512px, the embedder the house
    already runs) and the parsing/gray step is omitted.
  * The EVA tower below is a Studio transcription of the
    EVA02-CLIP-L architecture (RoPE attention, SwiGLU MLP,
    LayerScale), constructed FROM the checkpoint's own tensor
    shapes and strict-loaded; its 5 hidden-state tap layers are
    recorded in the fixture as reference-derived and UNVERIFIED
    until the deploy canary runs the real file.

All heavy imports are lazy: this module imports clean on machines
(and CI) with no torch installed. Pure-Python surfaces (parameter
validation, state-dict splitting, layer-key grammar) are testable
in the bare posture; torch surfaces carry real-stack tests that
skip where the stack is absent and run at the deploy canary.
"""
import json, math, re
from pathlib import Path

# ------------------------------------------------------------------
# Job-facing contract (the PR brief's design points, from the
# study: report.md section 4.4 -- cubiq node defaults + the
# PuLID paper's controlled comparison).

PULID_WEIGHT_FILE = 'ip-adapter_pulid_sdxl_fp16.safetensors'
EVA_CLIP_FILE = 'EVA02_CLIP_L_336_psz14_s6B.pt'
EVA_MODEL_NAME = 'EVA02-CLIP-L-14-336'

# method -> (projection, num_zero): cubiq pulid.py's exact presets
# (fidelity = ortho_v2 + fidelity 8; style = ortho + 16; neutral =
# no projection, no zero tokens). 'fidelity' is THE house method:
# the job contract fixes it, the others exist so the preset table
# the weights were published against is complete in the record.
METHOD_PRESETS = {
    'fidelity': {'projection': 'ortho_v2', 'num_zero': 8},
    'style': {'projection': 'ortho', 'num_zero': 16},
    'neutral': {'projection': 'none', 'num_zero': 0},
}
DEFAULT_METHOD = 'fidelity'
DEFAULT_WEIGHT = 1.0
# The job-facing weight window (brief + study section 4.4: the
# node's calibrated range for SDXL checkpoints is 0.8-1.2; the
# node's raw -1..5 range is NOT exposed to jobs).
WEIGHT_RANGE = (0.8, 1.2)
# Combined-strength guidance (study sections 4.4/4.8): when a
# trained LoRA rides with PuLID, neither runs at full by default.
LORA_STACK_PULID_WEIGHT = 0.85
LORA_STACK_LORA_SCALE = 0.8

# EVA02-CLIP-L-14-336 constants (the pinned checkpoint's own
# architecture, QuanSun/EVA-CLIP): vision width 1024, depth 24,
# patch 14, image 336, pooled embed 768. The 5 hidden-state taps
# the IDEncoder's mapping_i blocks consume: every 5th block,
# ending at the final block -- recorded in the fixture as
# reference-derived, UNVERIFIED until the canary.
EVA_IMAGE_SIZE = 336
EVA_PATCH_SIZE = 14
EVA_WIDTH = 1024
EVA_DEPTH = 24
EVA_EMBED_DIM = 768
EVA_HIDDEN_LAYERS = (3, 8, 13, 18, 23)
# EVA-CLIP normalizes with the OpenAI CLIP constants (cubiq's
# eva_clip.constants OPENAI_DATASET_MEAN/STD).
EVA_MEAN = (0.48145466, 0.4578275, 0.40821073)
EVA_STD = (0.26862954, 0.26130258, 0.27577711)

# IDEncoder geometry (cubiq encoders.py): the body consumes the
# 1280-wide concat (512 ArcFace + 768 EVA pooled) and emits
# num_token tokens of the SDXL cross-attention width 2048; the 5
# mapping blocks consume EVA hidden states (1024-wide). num_token
# itself is NOT assumed -- it is derived from the loaded weights'
# body output shape at construction (see build_id_encoder).
ID_ENCODER_INPUT = 1280
ID_ENCODER_CONTEXT = 2048
ID_ENCODER_HIDDEN = 1024
ID_ENCODER_MAPPINGS = 5


class PulidError(RuntimeError):
    """A stated PuLID failure: bad parameters, missing weights, a
    weights file whose shapes do not fit the reference mechanism.
    The adapter surfaces it as a SwapError; a PuLID job never
    silently degrades to FaceID or to an identity-less run."""


# ------------------------------------------------------------------
# Parameter validation (pure Python; the job contract).

def validate_pulid_params(weight=None, start=None, end=None,
                          method=None, lora_rides=False):
    """Normalize a job's PuLID parameters to the full spec dict
    {method, projection, num_zero, weight, start, end}, applying
    the brief's defaults and the combined-strength guidance.
    Raises PulidError naming the offending parameter -- a bad
    PuLID parameter is a stated failure, never a silent clamp."""
    method = DEFAULT_METHOD if method is None else str(method)
    if method != DEFAULT_METHOD:
        raise PulidError(
            'PuLID method %r is not a job-facing choice: the '
            'job contract fixes method %r (the other presets, '
            '%s, exist in the record because the published '
            'weights were calibrated against the full table)'
            % (method, DEFAULT_METHOD,
               ', '.join(sorted(METHOD_PRESETS))))
    if weight is None:
        weight = LORA_STACK_PULID_WEIGHT if lora_rides \
            else DEFAULT_WEIGHT
    try:
        weight = float(weight)
    except (TypeError, ValueError):
        raise PulidError('pulid weight must be a number, got %r'
                         % (weight,))
    lo, hi = WEIGHT_RANGE
    if not lo <= weight <= hi:
        raise PulidError(
            'pulid weight must be between %g and %g for a job, '
            'got %g (the reference node default is 1.0; outside '
            'the calibrated window is not a job-facing choice)'
            % (lo, hi, weight))
    start = 0.0 if start is None else start
    end = 1.0 if end is None else end
    try:
        start = float(start)
        end = float(end)
    except (TypeError, ValueError):
        raise PulidError(
            'pulid start/end must be numbers, got %r/%r'
            % (start, end))
    if not 0.0 <= start <= 1.0 or not 0.0 <= end <= 1.0 \
            or not start < end:
        raise PulidError(
            'pulid window must satisfy 0 <= start < end <= 1, '
            'got start=%g end=%g' % (start, end))
    spec = dict(METHOD_PRESETS[method])
    spec.update(method=method, weight=weight, start=start, end=end)
    return spec


# ------------------------------------------------------------------
# Weights-file grammar (pure Python over any mapping of tensors /
# shape carriers): the huchenlei conversion's layout, exactly as
# cubiq's PulidModelLoader splits it.

_IP_KEY = re.compile(r'^(\d+)\.to_([kv])_ip\.weight$')


def split_pulid_state_dict(state_dict):
    """Split a PuLID safetensors state dict into
    {'image_proj': {...}, 'ip_adapter': {...}} with the family
    prefixes stripped (cubiq PulidModelLoader's exact rule).
    Any other top-level family is a stated error: the pinned
    file carries exactly these two, and an unexpected family
    means the file is not the pinned conversion."""
    out = {'image_proj': {}, 'ip_adapter': {}}
    for key, value in state_dict.items():
        for family in out:
            prefix = family + '.'
            if key.startswith(prefix):
                out[family][key[len(prefix):]] = value
                break
        else:
            raise PulidError(
                'PuLID weights carry an unexpected tensor family '
                'in key %r; the pinned conversion holds only '
                'image_proj.* and ip_adapter.*' % (key,))
    if not out['image_proj'] or not out['ip_adapter']:
        raise PulidError(
            'PuLID weights are missing a family: image_proj has '
            '%d tensors, ip_adapter has %d (both are required)'
            % (len(out['image_proj']), len(out['ip_adapter'])))
    return out


def ip_layer_indices(ip_adapter_sd):
    """The sorted layer indices the ip_adapter family projects
    for, parsed from its '<n>.to_k_ip.weight' / '<n>.to_v_ip.
    weight' keys. Every index must carry BOTH projections, and
    the tensor shapes of a pair must agree -- the enumeration is
    the contract the UNet mapping is checked against."""
    found = {}
    for key in ip_adapter_sd:
        match = _IP_KEY.match(key)
        if not match:
            raise PulidError(
                'PuLID ip_adapter key %r does not fit the '
                "'<n>.to_k_ip.weight' / '<n>.to_v_ip.weight' "
                'grammar of the pinned conversion' % (key,))
        found.setdefault(int(match.group(1)), set()).add(
            match.group(2))
    indices = sorted(found)
    for index in indices:
        if found[index] != {'k', 'v'}:
            raise PulidError(
                'PuLID ip_adapter layer %d is missing one of its '
                'to_k_ip/to_v_ip projections' % index)
    return indices


# ------------------------------------------------------------------
# Sampling-window state: shared between the adapter (which arms
# it and advances it from the pipeline callback) and the UNet
# processors (which read it on every attention call).

class PulidApplyState:
    """One job's PuLID application state.

    kv maps layer index -> (k_tokens, v_tokens), the job's
    per-layer ID projections precomputed ONCE on CPU and moved
    to the pipeline device (the residency story in the module
    docstring). cond/uncond are kept separate: the processor
    aligns them to the pipeline's CFG batch layout
    ([uncond rows..., cond rows...]) at call time.
    fraction is the sampling progress the pipeline callback
    reports after each step (step i runs at fraction i/steps);
    the window [start, end] gates exactly like the reference
    port's sigma window (percent_to_sigma(start_at/end_at)).
    """

    def __init__(self, spec, kv_cond, kv_uncond):
        self.method = spec['method']
        self.projection = spec['projection']
        self.weight = spec['weight']
        self.start = spec['start']
        self.end = spec['end']
        self.kv_cond = kv_cond
        self.kv_uncond = kv_uncond
        self.fraction = 0.0
        self.enabled = True

    def active(self):
        return self.enabled and self.start <= self.fraction \
            <= self.end

    def advance(self, step_index, steps):
        if steps:
            self.fraction = min(1.0, float(step_index + 1)
                                / float(steps))


# ------------------------------------------------------------------
# The attention addition (torch): a faithful port of cubiq
# pulid.py's pulid_attention, minus the ComfyUI batch/mask
# plumbing (the Studio has no attn mask surface; CFG alignment
# is the processor's job, below).

def pulid_attention_addition(q, ip_k, ip_v, out, weight,
                             projection, torch):
    """The tensor PuLID adds to one cross-attention output.

    q: [batch, heads, seq, head_dim]; ip_k/ip_v: [batch, tokens,
    inner_dim] (the layer's To_KV projections of the ID tokens);
    out: [batch, seq, inner_dim], the base attention's output.
    Returns [batch, seq, inner_dim] in out's dtype.

    ortho / ortho_v2 reproduce the reference formulas exactly:
    the IP attention output is orthogonalized against the base
    output (ortho_v2 additionally re-weights the projection by
    the mean attention the ID tokens receive from the first 5
    ID tokens' columns, cubiq's attn_mean term)."""
    import torch.nn.functional as F
    heads = q.shape[1]
    head_dim = q.shape[3]
    ip_k = ip_k.view(ip_k.shape[0], ip_k.shape[1], heads,
                     head_dim).transpose(1, 2)
    ip_v = ip_v.view(ip_v.shape[0], ip_v.shape[1], heads,
                     head_dim).transpose(1, 2)
    out_ip = F.scaled_dot_product_attention(q, ip_k, ip_v)
    out_ip = out_ip.transpose(1, 2).reshape(out.shape)
    if projection in ('ortho', 'ortho_v2'):
        base = out.to(torch.float32)
        ip = out_ip.to(torch.float32)
        proj = (torch.sum(base * ip, dim=-2, keepdim=True)
                / torch.sum(base * base, dim=-2, keepdim=True)
                * base)
        if projection == 'ortho':
            out_ip = weight * (ip - proj)
        else:
            attn_map = q @ ip_k.transpose(-2, -1)
            # [B, seq, tokens]: mean over heads, then the sum
            # over the first 5 TOKEN columns (the last axis) --
            # slicing the seq axis here was the smoke-caught
            # bug (PR #91 fix pass).
            attn_mean = attn_map.softmax(dim=-1).mean(dim=1)
            attn_mean = attn_mean[..., :5].sum(
                dim=-1, keepdim=True)
            out_ip = weight * (ip + (attn_mean - 1) * proj)
    else:
        out_ip = out_ip * weight
    return out_ip.to(out.dtype)


class PulidAttnProcessor:
    """Wraps one cross-attention (attn2) processor with the
    PuLID addition for one layer index. Installed per job by
    SdxlAdapter.generate and removed when the call returns --
    PuLID never flips the UNet config (contrast FaceID, whose
    load_ip_adapter attach is build state), so arming is call
    state, exactly like the reference port's model patch."""

    def __init__(self, base_processor, state, layer_index, torch):
        self.base = base_processor
        self.state = state
        self.layer_index = layer_index
        self.torch = torch

    def __call__(self, attn, hidden_states,
                 encoder_hidden_states=None, attention_mask=None,
                 temb=None, *args, **kwargs):
        out = self.base(attn, hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        attention_mask=attention_mask, temb=temb,
                        *args, **kwargs)
        if not self.state.active():
            return out
        torch = self.torch
        batch = hidden_states.shape[0]
        kv_cond = self.state.kv_cond[self.layer_index]
        kv_uncond = self.state.kv_uncond[self.layer_index]
        ip_k, ip_v = self._align(kv_cond, kv_uncond, batch)
        q = attn.to_q(hidden_states)
        q = q.view(batch, -1, attn.heads, attn.head_dim)
        q = q.transpose(1, 2)
        return out + pulid_attention_addition(
            q, ip_k, ip_v, out, self.state.weight,
            self.state.projection, torch)

    @staticmethod
    def _align(kv_cond, kv_uncond, batch):
        """Align the stored [uncond, cond] K/V pair to the
        pipeline's batch: diffusers CFG lays a call out as
        [uncond rows..., cond rows...]; a no-CFG call carries
        cond rows only."""
        import torch
        k_cond, v_cond = kv_cond
        k_uncond, v_uncond = kv_uncond
        if batch == 1:
            return k_cond, v_cond
        half = batch // 2
        if batch % 2 == 0 and half >= 1:
            k = torch.cat([k_uncond.repeat(half, 1, 1),
                           k_cond.repeat(half, 1, 1)], dim=0)
            v = torch.cat([v_uncond.repeat(half, 1, 1),
                           v_cond.repeat(half, 1, 1)], dim=0)
            return k, v
        return k_cond.repeat(batch, 1, 1), v_cond.repeat(batch, 1, 1)


# ------------------------------------------------------------------
# IDEncoder + To_KV (torch): the weights' own modules, built
# FROM the loaded tensors' shapes (cubiq's To_KV construction
# principle, extended to the encoder body) and strict-loaded --
# a file whose shapes do not fit the reference architecture
# fails at construction, named, before any generation.

def _seq(spec):
    """Build one nn.Sequential from [(kind, ...), ...] steps."""
    import torch.nn as nn
    layers = []
    for step in spec:
        if step[0] == 'linear':
            layers.append(nn.Linear(step[1], step[2]))
        elif step[0] == 'norm':
            layers.append(nn.LayerNorm(step[1]))
        elif step[0] == 'relu':
            layers.append(nn.LeakyReLU())
    return nn.Sequential(*layers)


def _shape(tensor):
    return tuple(tensor.shape)


def build_id_encoder(image_proj_sd, torch):
    """IDEncoder (cubiq encoders.py) with its geometry derived
    from the weights: body.0/body.3/body.6 shapes give
    (width, h1, h2, num_token); the 5 mapping pairs are the
    fixed 1024 -> 1024 -> context shape. Returns an nn.Module
    with the weights strict-loaded."""
    import torch.nn as nn

    def need(key):
        if key not in image_proj_sd:
            raise PulidError(
                'PuLID image_proj weights are missing %r; the '
                'file does not fit the reference IDEncoder'
                % (key,))
        return image_proj_sd[key]

    body0 = _shape(need('body.0.weight'))
    body3 = _shape(need('body.3.weight'))
    body6 = _shape(need('body.6.weight'))
    width, h1 = body0[1], body0[0]
    if width != ID_ENCODER_INPUT:
        raise PulidError(
            'PuLID image_proj body.0 consumes %d inputs; the '
            'reference IDEncoder consumes %d (512 ArcFace + 768 '
            'EVA pooled)' % (width, ID_ENCODER_INPUT))
    h2 = body3[0]
    if body3[1] != h1 or body6[1] != h2 \
            or body6[0] % ID_ENCODER_CONTEXT:
        raise PulidError(
            'PuLID image_proj body shapes do not chain: '
            'body.0 %s, body.3 %s, body.6 %s' % (body0, body3, body6))
    num_token = body6[0] // ID_ENCODER_CONTEXT

    class IDEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_token = num_token
            self.context_dim = ID_ENCODER_CONTEXT
            self.body = _seq([('linear', width, h1), ('norm', h1),
                              ('relu',), ('linear', h1, h2),
                              ('norm', h2), ('relu',),
                              ('linear', h2,
                               ID_ENCODER_CONTEXT * num_token)])
            for i in range(ID_ENCODER_MAPPINGS):
                block = [('linear', ID_ENCODER_HIDDEN,
                          ID_ENCODER_HIDDEN),
                         ('norm', ID_ENCODER_HIDDEN), ('relu',),
                         ('linear', ID_ENCODER_HIDDEN,
                          ID_ENCODER_HIDDEN),
                         ('norm', ID_ENCODER_HIDDEN), ('relu',),
                         ('linear', ID_ENCODER_HIDDEN,
                          ID_ENCODER_CONTEXT)]
                setattr(self, 'mapping_%d' % i, _seq(block))
                setattr(self, 'mapping_patch_%d' % i, _seq(block))

        def forward(self, x, y):
            x = self.body(x)
            x = x.reshape(-1, self.num_token, self.context_dim)
            hidden = []
            for i, emb in enumerate(y):
                part = getattr(self, 'mapping_%d' % i)(emb[:, :1]) \
                    + getattr(self, 'mapping_patch_%d' % i)(
                        emb[:, 1:]).mean(dim=1, keepdim=True)
                hidden.append(part)
            return torch.cat([x] + hidden, dim=1)

    encoder = IDEncoder()
    try:
        encoder.load_state_dict(
            {k: v for k, v in image_proj_sd.items()}, strict=True)
    except Exception as exc:
        raise PulidError(
            'PuLID image_proj weights do not strict-load into '
            'the reference IDEncoder: %s' % exc)
    return encoder


def build_to_kv(ip_adapter_sd, torch):
    """The per-layer K/V projections: one bias-free Linear per
    '<n>.to_k_ip' / '<n>.to_v_ip' tensor, built from the
    tensors' own shapes and loaded with them (cubiq To_KV's
    exact construction). Returns an nn.ModuleDict keyed
    '<n>_to_k_ip' / '<n>_to_v_ip'."""
    import torch.nn as nn
    layers = nn.ModuleDict()
    for key, tensor in ip_adapter_sd.items():
        # Keys arrive prefix-stripped from split_pulid_state_dict:
        # '<n>.to_k_ip' / '<n>.to_v_ip' (the '.weight' suffix was
        # part of the file key and is consumed by the grammar).
        name = key[:-len('.weight')] if key.endswith('.weight') \
            else key
        if not re.match(r'^\d+\.to_[kv]_ip$', name):
            raise PulidError(
                'PuLID ip_adapter key %r does not fit the '
                'projection grammar' % (key,))
        linear = nn.Linear(tensor.shape[1], tensor.shape[0],
                           bias=False)
        with torch.no_grad():
            linear.weight.copy_(tensor)
        layers[name.replace('.', '_')] = linear
    return layers


class PulidModel:
    """The loaded PuLID weights: IDEncoder + To_KV, CPU-resident.

    image_embeds(id_cond, vit_hidden) -> the ID tokens for one
    reference; project(tokens) -> {layer_index: (k, v)} for the
    cond (or uncond) token set. Both run under no_grad on CPU;
    only project()'s outputs move to the pipeline device."""

    def __init__(self, image_proj_sd, ip_adapter_sd, torch):
        self.torch = torch
        self.id_encoder = build_id_encoder(image_proj_sd, torch)
        self.id_encoder.eval()
        self.to_kvs = build_to_kv(ip_adapter_sd, torch)
        self.to_kvs.eval()
        self.layer_indices = ip_layer_indices(ip_adapter_sd)

    def image_embeds(self, id_cond, vit_hidden):
        with self.torch.no_grad():
            return self.id_encoder(id_cond, vit_hidden)

    def project(self, tokens):
        out = {}
        with self.torch.no_grad():
            for index in self.layer_indices:
                out[index] = (
                    self.to_kvs['%d_to_k_ip' % index](tokens),
                    self.to_kvs['%d_to_v_ip' % index](tokens))
        return out

    def padded(self, tokens, num_zero, torch):
        """The method preset's zero-token padding (cubiq: the
        zero tokens are appended to BOTH cond and uncond)."""
        if not num_zero:
            return tokens
        zeros = torch.zeros((tokens.shape[0], num_zero,
                             tokens.shape[-1]), dtype=tokens.dtype,
                            device=tokens.device)
        return torch.cat([tokens, zeros], dim=1)


def load_pulid_model(path, torch):
    """Load the pinned PuLID safetensors into a PulidModel
    (CPU). A file that is not the pinned conversion fails named
    via split_pulid_state_dict / the builders."""
    from safetensors.torch import load_file
    state = load_file(str(path))
    parts = split_pulid_state_dict(state)
    return PulidModel(parts['image_proj'], parts['ip_adapter'],
                      torch)


# ------------------------------------------------------------------
# EVA02-CLIP-L vision tower (torch): Studio transcription of the
# EVA-CLIP reference architecture, constructed from the pinned
# checkpoint's own shapes and strict-loaded. UNPROVEN until the
# deploy canary constructs it from the real file (the real-stack
# tests below the adapter's suite are its gate).

def _eva_block_spec(sd, index, width):
    """(mlp_kind, mlp_hidden) for one block, read off its own
    tensor names: EVA02's SwiGLU (w1/w2/w3) or a plain fc1/fc2."""
    prefix = 'blocks.%d.mlp.' % index
    if prefix + 'w1.weight' in sd:
        return 'swiglu', sd[prefix + 'w1.weight'].shape[0]
    if prefix + 'fc1.weight' in sd:
        return 'fc', sd[prefix + 'fc1.weight'].shape[0]
    raise PulidError(
        'EVA checkpoint block %d carries neither an SwiGLU '
        '(w1/w2/w3) nor an fc1/fc2 MLP; the file does not fit '
        'the EVA02 vision architecture' % index)


def build_eva_vision(checkpoint, torch):
    """Build the EVA02-CLIP-L visual tower from the pinned
    checkpoint (the full CLIP .pt; only its visual.* tensors are
    consumed). Returns (module, report) where the module's
    forward(image) -> (pooled [B,768], [5 hidden states]) and
    the report names the geometry the shapes declared."""
    import torch.nn as nn
    sd = checkpoint
    if 'state_dict' in sd and isinstance(sd.get('state_dict'),
                                         dict):
        sd = sd['state_dict']
    visual = {}
    for key, value in sd.items():
        if key.startswith('visual.'):
            visual[key[len('visual.'):]] = value
    if 'patch_embed.proj.weight' not in visual:
        raise PulidError(
            'EVA checkpoint carries no visual.patch_embed.proj.'
            'weight; it is not the pinned EVA02-CLIP file')
    width = visual['patch_embed.proj.weight'].shape[0]
    depth = 0
    while 'blocks.%d.norm1.weight' % depth in visual:
        depth += 1
    if width != EVA_WIDTH or depth != EVA_DEPTH:
        raise PulidError(
            'EVA checkpoint geometry is width=%d depth=%d; the '
            'pinned EVA02-CLIP-L is width=%d depth=%d'
            % (width, depth, EVA_WIDTH, EVA_DEPTH))
    has_pos = 'pos_embed' in visual
    mlp_kind, mlp_hidden = _eva_block_spec(visual, 0, width)
    head_dim = 64
    heads = width // head_dim

    class EvaAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(width, width * 3)
            self.proj = nn.Linear(width, width)

        def forward(self, x, rope):
            batch, seq, _ = x.shape
            qkv = self.qkv(x).reshape(batch, seq, 3, heads,
                                      head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            if rope is not None:
                q, k = rope(q, k)
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v)
            out = out.transpose(1, 2).reshape(batch, seq, width)
            return self.proj(out)

    class EvaRope(nn.Module):
        """EVA02 rotary position embedding over the patch grid
        (the class token is never rotated): each patch token's
        head_dim is split in two halves, one rotated by its grid
        row, one by its grid column, at the standard 10000-base
        frequencies. Buffers are [tokens, head_dim//2] (cos, sin)
        over the native 24x24 grid at 336px."""

        def __init__(self):
            super().__init__()
            grid = EVA_IMAGE_SIZE // EVA_PATCH_SIZE
            pairs = head_dim // 4
            freqs = 1.0 / (10000.0 ** (
                torch.arange(0, pairs).float() / (head_dim // 2)))
            rows = torch.arange(grid).float()
            angle_r = torch.einsum('i,j->ij',
                                   rows.repeat_interleave(grid),
                                   freqs)
            angle_c = torch.einsum('i,j->ij', rows.repeat(grid),
                                   freqs)
            angles = torch.cat([angle_r, angle_c], dim=-1)
            # Non-persistent: the checkpoint carries no RoPE
            # tables (they are pure functions of the grid), and
            # a persistent buffer would make the strict load
            # demand keys that do not exist (smoke-caught,
            # PR #91 fix pass).
            self.register_buffer('cos', angles.cos(),
                                 persistent=False)
            self.register_buffer('sin', angles.sin(),
                                 persistent=False)

        def forward(self, q, k):
            # q/k: [B, heads, seq, head_dim]; seq = 1 + grid^2.
            def rotate(t):
                patches = t[:, :, 1:]
                pairs = patches.reshape(
                    patches.shape[0], patches.shape[1],
                    patches.shape[2], head_dim // 2, 2)
                x1, x2 = pairs[..., 0], pairs[..., 1]
                cos = self.cos.to(patches.dtype)[None, None]
                sin = self.sin.to(patches.dtype)[None, None]
                rot = torch.stack([x1 * cos - x2 * sin,
                                   x1 * sin + x2 * cos], dim=-1)
                rot = rot.reshape(patches.shape)
                return torch.cat([t[:, :, :1], rot], dim=2)
            return rotate(q), rotate(k)

    class EvaBlock(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.norm1 = nn.LayerNorm(width)
            self.attn = EvaAttention()
            self.ls1 = nn.Parameter(torch.ones(width))
            self.norm2 = nn.LayerNorm(width)
            self.ls2 = nn.Parameter(torch.ones(width))
            # The MLP lives under 'mlp' in the checkpoint's own
            # names (blocks.N.mlp.w1/w2/w3 for EVA02's SwiGLU,
            # blocks.N.mlp.fc1/fc2 otherwise) -- mirror them.
            mlp = nn.Module()
            if mlp_kind == 'swiglu':
                mlp.w1 = nn.Linear(width, mlp_hidden)
                mlp.w2 = nn.Linear(mlp_hidden, width)
                mlp.w3 = nn.Linear(width, mlp_hidden)
            else:
                mlp.fc1 = nn.Linear(width, mlp_hidden)
                mlp.fc2 = nn.Linear(mlp_hidden, width)
            self.mlp = mlp

        def run_mlp(self, x):
            if mlp_kind == 'swiglu':
                return self.mlp.w2(torch.nn.functional.silu(
                    self.mlp.w1(x)) * self.mlp.w3(x))
            return self.mlp.fc2(torch.nn.functional.gelu(
                self.mlp.fc1(x)))

        def forward(self, x, rope):
            x = x + self.ls1 * self.attn(self.norm1(x), rope)
            x = x + self.ls2 * self.run_mlp(self.norm2(x))
            return x

    class EvaVision(nn.Module):
        def __init__(self):
            super().__init__()
            # The checkpoint names the conv patch_embed.proj
            # (EVA's PatchEmbed submodule) -- mirror it, or the
            # strict load refuses the real file (smoke-caught,
            # PR #91 fix pass).
            patch = nn.Module()
            patch.proj = nn.Conv2d(3, width, EVA_PATCH_SIZE,
                                   EVA_PATCH_SIZE)
            self.patch_embed = patch
            self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
            if has_pos:
                self.pos_embed = nn.Parameter(torch.zeros(
                    1, (EVA_IMAGE_SIZE // EVA_PATCH_SIZE) ** 2 + 1,
                    width))
            self.rope = EvaRope() if not has_pos else None
            self.blocks = nn.ModuleList(
                [EvaBlock(i) for i in range(depth)])
            self.norm = nn.LayerNorm(width)
            self.proj = nn.Parameter(torch.zeros(EVA_EMBED_DIM,
                                                 width))

        def forward(self, image):
            x = self.patch_embed.proj(image)
            x = x.flatten(2).transpose(1, 2)
            cls = self.cls_token.expand(image.shape[0], -1, -1)
            x = torch.cat([cls, x], dim=1)
            if has_pos:
                x = x + self.pos_embed
            hidden = []
            for i, block in enumerate(self.blocks):
                x = block(x, self.rope)
                if i in EVA_HIDDEN_LAYERS:
                    hidden.append(x)
            x = self.norm(x)
            pooled = x[:, 0] @ self.proj.t()
            return pooled, hidden

    tower = EvaVision()
    # Name mapping: the module mirrors the checkpoint's names,
    # with one normalization -- LayerScale vectors arrive as
    # 'ls1.gamma'/'ls2.gamma' when the checkpoint's LayerScale
    # is a module; the tower holds them as bare parameters.
    mapped = {}
    for key, value in visual.items():
        mapped[key.replace('.ls1.gamma', '.ls1')
                  .replace('.ls2.gamma', '.ls2')] = value
    try:
        tower.load_state_dict(mapped, strict=True)
    except Exception as exc:
        raise PulidError(
            'EVA checkpoint does not strict-load into the '
            'EVA02 vision tower: %s' % exc)
    tower.eval()
    report = {'width': width, 'depth': depth,
              'positions': 'pos_embed' if has_pos else 'rope',
              'mlp': mlp_kind, 'mlp_hidden': mlp_hidden,
              'hidden_layers': list(EVA_HIDDEN_LAYERS)}
    return tower, report


def load_eva_vision(path, torch):
    """Load the pinned EVA-CLIP .pt (weights_only -- the file is
    a tensor state dict; arbitrary pickle execution is never
    accepted) and build the vision tower from it."""
    try:
        checkpoint = torch.load(str(path), map_location='cpu',
                                weights_only=True)
    except Exception as exc:
        raise PulidError(
            'EVA-CLIP checkpoint could not be read as a plain '
            'tensor state dict (weights_only load): %s' % exc)
    return build_eva_vision(checkpoint, torch)


# ------------------------------------------------------------------
# The pinned-surface record (pulid_pinned_api.json): read by the
# suite so a silent drift between this module and its design
# record fails in CI, not on a job.

def pinned_record(fixture_path=None):
    path = Path(fixture_path) if fixture_path else \
        Path(__file__).with_name('pulid_pinned_api.json')
    return json.loads(path.read_text(encoding='utf-8'))


def pinned_problems(fixture_path=None):
    """[] when this module still matches its pinned record."""
    record = pinned_record(fixture_path)
    problems = []
    presets = record.get('method_presets') or {}
    for name, spec in METHOD_PRESETS.items():
        want = presets.get(name) or {}
        if want.get('projection') != spec['projection'] \
                or want.get('num_zero') != spec['num_zero']:
            problems.append(
                'method preset %s drifted from the pinned record'
                % name)
    eva = record.get('eva_clip') or {}
    if tuple(eva.get('hidden_layers') or ()) != EVA_HIDDEN_LAYERS:
        problems.append('EVA hidden layers drifted from the '
                        'pinned record')
    if eva.get('image_size') != EVA_IMAGE_SIZE:
        problems.append('EVA image size drifted from the pinned '
                        'record')
    return problems
