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
fixture -- never hidden. PR #92 closed the three that the PR #91
deploy canary proved were defects, not questions (research plan:
~/workspace/pr92-pulid-fix/PLAN.md):
  * The ArcFace half is antelopev2's glintr100 embedding, RAW
    (face.embedding, NOT normed_embedding), exactly as both
    references feed it -- PR #91's buffalo_l + normed vector was
    wrong twice (wrong pack, wrong normalization: the IDEncoder
    was trained on the raw glintr100 scale). The PuLID route has
    its own entry point on the adapter (SdxlAdapter.
    _pulid_embedding) with NO buffalo_l fallback, ever; FaceID
    and the auditor keep buffalo_l untouched (side-by-side).
    CLOSED in PR #92.
  * The EVA tower is the EVA-CLIP repo's own
    EVAVisionTransformer, VENDORED (pulid_eva/ package) --
    PR #91's Studio transcription was the wrong architecture
    family (fused qkv, LayerScale, custom RoPE) and the real
    checkpoint refused its strict load at the canary. The
    vendored class strict-loads the real file; its hidden-state
    taps are the reference's own forward_features captures
    (outputs of blocks 3, 7, 11, 15, 19). CLOSED in PR #92.
  * The reference port aligns the EVA crop with facexlib and
    grays the background with a BiSeNet parse (background ->
    white, everything else grayscale). facexlib is not in the
    pinned stack and auto-downloads its own models at first
    use, which house discipline forbids at job time. The crop
    here is aligned with InsightFace's own 5-point landmarks
    (face_align.norm_crop2 at 512px, from the SAME antelopev2
    analysis as the embedding) and, since PR #92, converted to
    GRAYSCALE over the whole crop before EVA -- the face region
    then matches the reference exactly; the background stays
    natural-gray instead of white. Full BiSeNet parity is a
    NAMED FOLLOW-UP (needs its own catalog component + Eli's
    download approval); it is recorded in the fixture, not
    smuggled in here.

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
# The job-facing weight window, re-decided in PR #99 against
# the reference implementation's id_scale semantics: the
# official SDXL recommendation is 0.8 (demo schema range
# 0-5) and documented LoRA-stack recipes run PuLID at
# 0.65-0.8. The original 0.8 floor was calibrated against
# this port's own defective (pre-projection) addition scale
# and forbade the documented band outright -- a floor that
# bans the recipe is a defect, not a guardrail. With the
# addition routed through to_out (PR #99) the weight means
# what the reference's means: floor 0.4 (below the stack
# band, above the near-zero zone where the term is noise),
# ceiling 1.2 (headroom over the 1.0 default; no documented
# job recipe runs higher).
WEIGHT_RANGE = (0.4, 1.2)
# Combined-strength guidance (study sections 4.4/4.8): when a
# trained LoRA rides with PuLID, neither runs at full by default.
LORA_STACK_PULID_WEIGHT = 0.85
LORA_STACK_LORA_SCALE = 0.8

# EVA02-CLIP-L-14-336 constants (the pinned checkpoint's own
# architecture, QuanSun/EVA-CLIP): vision width 1024, depth 24,
# patch 14, image 336, pooled embed 768. The 5 hidden states the
# IDEncoder's mapping_i blocks consume are the vendored
# reference's own forward_features captures: it appends the
# block INPUT at loop indices {4, 8, 12, 16, 20} (0 < idx <= 20
# and idx % 4 == 0), i.e. the OUTPUTS of blocks 3, 7, 11, 15,
# 19 (0-based) -- PR #91's (3, 8, 13, 18, 23) tapped wrong
# depths and a final block the reference never taps (PLAN T1).
EVA_IMAGE_SIZE = 336
EVA_PATCH_SIZE = 14
EVA_WIDTH = 1024
EVA_DEPTH = 24
EVA_EMBED_DIM = 768
EVA_HIDDEN_LAYERS = (3, 7, 11, 15, 19)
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
    silently degrades to an identity-less run. (It once also
    promised never to degrade to FaceID; that route was removed
    in PR #107 and there is nothing left to degrade to.)"""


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

    The window [start, end] gates on SIGMA (PR #92, PLAN T5.4):
    the pipeline callback reports each step's sigma, read from
    the resident scheduler's own sigma table, and start/end are
    mapped onto that table by fraction of index -- the window
    in sigma space is [table[round(end*(n-1))],
    table[round(start*(n-1))]] (the table descends). For the
    default 0.0/1.0 window this is the whole table, identical
    to PR #91's behavior. The reference port gates on sigma
    too, but maps start/end through the TRAINING sampling
    curve's percent_to_sigma; ours is the job-relative sigma
    window -- arguably more correct for a job-facing control,
    with the equivalence to the reference mapping recorded as
    INFERRED in the fixture, not claimed. (PR #91 gated on step
    fraction while its docstring claimed sigma equivalence --
    the wording was false; the mechanism now matches the
    words.) When no sigma table is reachable (a pipe double in
    tests), advance() keeps the fraction updated and active()
    falls back to it, so the state is never gate-dead.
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
        # Sigma gating (PR #92): the scheduler table the
        # callback first reports, this step's sigma, and the
        # [lo, hi] sigma window mapped from [start, end].
        self.sigmas = None
        self.sigma = None
        self._sigma_window = None

    def set_sigmas(self, sigmas):
        """Record the resident scheduler's sigma table (a
        descending sequence of floats) and map the [start, end]
        window onto it by fraction of index. Called by the
        adapter's step callback with the table the scheduler
        built for THIS call; a later table replaces an earlier
        one only when it is the same length (a mid-call table
        swap would move the window under a running job)."""
        table = [float(s) for s in sigmas]
        if not table:
            return
        if self.sigmas is not None \
                and len(table) != len(self.sigmas):
            return
        self.sigmas = table
        last = len(table) - 1
        hi = table[int(round(self.start * last))]
        lo = table[int(round(self.end * last))]
        self._sigma_window = (lo, hi)

    def active(self):
        if not self.enabled:
            return False
        if self._sigma_window is not None:
            if self.sigma is None:
                return False
            lo, hi = self._sigma_window
            return lo <= self.sigma <= hi
        return self.start <= self.fraction <= self.end

    def advance(self, step_index, steps, sigma=None, sigmas=None):
        if steps:
            self.fraction = min(1.0, float(step_index + 1)
                                / float(steps))
        if sigmas is not None:
            self.set_sigmas(sigmas)
        if sigma is not None:
            self.sigma = float(sigma)
        elif self.sigmas is not None:
            index = min(max(int(step_index), 0),
                        len(self.sigmas) - 1)
            self.sigma = self.sigmas[index]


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
    # The stored K/V pair is computed once per job from the
    # ID embeds, on whatever device they live on (CPU when
    # the apply state was built off-GPU); q rides the UNet's
    # device. Align the pair to q's device AND dtype before
    # any math -- SDPA and the ortho_v2 matmul both refuse
    # mixed devices (PR #98: the #94 deploy canary's leg 2
    # died here with q on cuda:0 and ip_k/ip_v on cpu). This
    # function is the choke point: every PuLID addition,
    # from every caller, passes through it.
    ip_k = ip_k.to(device=q.device, dtype=q.dtype)
    ip_v = ip_v.to(device=q.device, dtype=q.dtype)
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


def attn_head_dim(attn):
    """Per-head width of a diffusers Attention module. The
    PuLID reference port reads attn.head_dim because the
    ComfyUI attention classes it was written against carry
    that attribute; the vendored diffusers 0.40 Attention
    does NOT (verified against the real class on the unified
    stack, 2026-12-26: it exposes heads and inner_dim, and
    hasattr(attn, 'head_dim') is False -- the ported read
    killed the PR #93 deploy canary's leg 2 mid-generate
    with AttributeError). Honor an explicit head_dim when a
    class provides one; otherwise derive inner_dim // heads,
    which is exactly the width the q projection's view
    requires (to_q emits inner_dim columns across heads)."""
    head_dim = getattr(attn, 'head_dim', None)
    if head_dim:
        return int(head_dim)
    return int(attn.inner_dim) // int(attn.heads)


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
        q = q.view(batch, -1, attn.heads, attn_head_dim(attn))
        q = q.transpose(1, 2)
        addition = pulid_attention_addition(
            q, ip_k, ip_v, out, self.state.weight,
            self.state.projection, torch)
        # The reference mechanism adds this term in attention
        # space, BEFORE the attention's output projection, so
        # to_out contracts it together with the base term. The
        # base processor's `out` here is already post-to_out;
        # adding the raw term beside it skipped the contraction
        # (measured gain ~0.35 on SDXL attn2) and tripled the
        # term's effective size -- weight-1.0 production
        # generates collapsed to static while a 1-step canary
        # cell passed (PR #99). to_out is linear at inference,
        # so projecting the term alone is exactly the
        # reference placement: to_out(base + ip) equals
        # to_out(base) + to_out(ip).
        for layer in attn.to_out:
            addition = layer(addition)
        return out + addition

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
# EVA02-CLIP-L vision tower (torch): the EVA-CLIP repo's own
# EVAVisionTransformer, VENDORED in the pulid_eva package (PR
# #92, PLAN T1) -- PR #91's Studio transcription of this tower
# was the wrong architecture family and the real checkpoint
# refused its strict load at the deploy canary. What lives here
# is only the construction GLUE: the exact argument set
# EVA-CLIP's _build_vision_tower (eva_clip/model.py) passes for
# the EVA02-CLIP-L-14-336 config (the model's own config JSON
# values + the CLIPVisionCfg dataclass defaults for the fields
# the JSON does not carry), a strict load, and a callable
# wrapper matching the surface the adapter already consumes.
# strict=True is non-negotiable: a strict=False "fix" would
# silently zero-init the missing pieces and convert a loud
# failure into silent identity garbage.

# The pinned config (eva_clip/model_configs/
# EVA02-CLIP-L-14-336.json + CLIPVisionCfg defaults):
EVA_VISION_CFG = {
    'image_size': 336,          # vision_cfg.image_size
    'patch_size': 14,           # vision_cfg.patch_size
    'embed_dim': 1024,          # vision_cfg.width
    'depth': 24,                # vision_cfg.layers
    'head_width': 64,           # vision_cfg.head_width
    'mlp_ratio': 2.6667,        # vision_cfg.mlp_ratio
    'drop_path_rate': 0,        # vision_cfg.drop_path_rate
    'pt_hw_seq_len': 16,        # vision_cfg.pt_hw_seq_len
    'intp_freq': True,          # vision_cfg.intp_freq
    'naiveswiglu': True,        # vision_cfg.naiveswiglu
    'subln': True,              # vision_cfg.subln
    # CLIPVisionCfg defaults the JSON does not carry:
    'qkv_bias': True,           # dataclass default True
    'ls_init_value': None,      # -> no LayerScale gammas
    'patch_dropout': 0.0,       # -> nn.Identity
    'global_average_pool': False,   # -> use_mean_pooling False
    'postnorm': False,
    'fusedLN': True,            # vision_cfg.fusedLN (see glue)
    'xattn': True,              # config value; inert -- the
                                # vendored copy drops xformers
                                # and forces it off, exactly as
                                # the reference does when
                                # xformers is unavailable
}


def _vendored_eva_tower(torch):
    """Construct the bare vendored EVAVisionTransformer with
    the pinned config's exact argument set (no weights loaded).
    norm_layer is partial(EVA-CLIP transformer.LayerNorm,
    eps=1e-6): _build_vision_tower passes FusedLayerNorm with
    eps=1e-6 for this config, and EVA-CLIP's own fallback when
    Nvidia APEX is absent (the pinned stack has none) is that
    LayerNorm subclass."""
    from functools import partial
    from pulid_eva.eva_vit_model import EVAVisionTransformer
    from pulid_eva.transformer import LayerNorm
    cfg = EVA_VISION_CFG
    return EVAVisionTransformer(
        img_size=cfg['image_size'],
        patch_size=cfg['patch_size'],
        num_classes=EVA_EMBED_DIM,
        embed_dim=cfg['embed_dim'],
        depth=cfg['depth'],
        num_heads=cfg['embed_dim'] // cfg['head_width'],
        mlp_ratio=cfg['mlp_ratio'],
        qkv_bias=cfg['qkv_bias'],
        drop_path_rate=cfg['drop_path_rate'],
        norm_layer=partial(LayerNorm, eps=1e-6),
        init_values=cfg['ls_init_value'],
        patch_dropout=cfg['patch_dropout'],
        use_abs_pos_emb=True,
        use_mean_pooling=cfg['global_average_pool'],
        xattn=False,
        postnorm=cfg['postnorm'],
        rope=True,
        pt_hw_seq_len=cfg['pt_hw_seq_len'],
        intp_freq=cfg['intp_freq'],
        naiveswiglu=cfg['naiveswiglu'],
        subln=cfg['subln'])


class _EvaTower:
    """The loaded vendored tower behind the surface the
    adapter consumes: tower(image) -> (pooled [B, 768], [the 5
    hidden states]) -- EVAVisionTransformer.forward with
    return_hidden=True, whose pooled half is head(norm(CLS))
    and whose hidden half is forward_features' own captures
    (outputs of blocks 3, 7, 11, 15, 19)."""

    def __init__(self, visual):
        self.visual = visual

    def __call__(self, image):
        pooled, hidden = self.visual(
            image, return_all_features=False, return_hidden=True,
            shuffle=False)
        return pooled, hidden


def build_eva_vision(checkpoint, torch):
    """Build the EVA02-CLIP-L visual tower for the pinned
    checkpoint (the full CLIP .pt; only its visual.* tensors
    are consumed) by strict-loading it into the vendored
    reference class. Returns (module, report): the module's
    forward(image) -> (pooled [B,768], [5 hidden states]) and
    the report names the geometry the shapes declared. The
    checkpoint's declared geometry is verified BEFORE the
    load, so a file that is not the pinned EVA02-CLIP-L fails
    with its own name, not a load dump."""
    sd = checkpoint
    if isinstance(sd, dict) and 'state_dict' in sd \
            and isinstance(sd.get('state_dict'), dict):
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
    tower = _vendored_eva_tower(torch)
    try:
        tower.load_state_dict(visual, strict=True)
    except Exception as exc:
        raise PulidError(
            'EVA checkpoint does not strict-load into the '
            'vendored EVA02 vision tower: %s' % exc)
    tower.eval()
    report = {'width': width, 'depth': depth,
              'tower': 'vendored EVA-CLIP EVAVisionTransformer '
                       '(pulid_eva)',
              'hidden_layers': list(EVA_HIDDEN_LAYERS),
              'hidden_source_blocks': list(EVA_HIDDEN_LAYERS)}
    return _EvaTower(tower), report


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
# The layer-enumeration contract's SHAPE SEQUENCE (PR #92, PLAN
# T5.5): the count check in the adapter cannot detect a
# same-dimension permutation between the weights' index order
# and diffusers' processor order, so arming ALSO asserts, in
# order, that each weights index's to_k/to_v output dim equals
# the resident attn2 module's own inner dim (its to_q output
# dim). A residual same-dim permutation risk is inherent to
# the file format and shared by every implementation of this
# route; it is named in the fixture, not hidden.

def unet_attn2_inner_dims(unet):
    """[inner dim per attn2 module] in the UNet's own
    attn_processors enumeration order (down -> mid -> up, the
    order the adapter arms by), read from each module's to_q
    weight. Returns None when the modules cannot be
    introspected (a test double without get_submodule) -- the
    caller treats None as 'unverifiable here', never as a
    pass; a real diffusers UNet always introspects."""
    processors = getattr(unet, 'attn_processors', None)
    get_submodule = getattr(unet, 'get_submodule', None)
    if processors is None or get_submodule is None:
        return None
    dims = []
    for name in processors:
        if not name.endswith('attn2.processor'):
            continue
        module = get_submodule(name[:-len('.processor')])
        dims.append(int(module.to_q.weight.shape[0]))
    return dims


def pulid_shape_problems(to_kv_shapes, unet_dims):
    """[] when the PuLID projections' shape sequence matches
    the UNet's attn2 sequence. to_kv_shapes maps '<n>_to_k_ip'
    / '<n>_to_v_ip' -> tensor shape (the loaded To_KV linears'
    weight shapes); unet_dims is unet_attn2_inner_dims' list.
    The comparison runs in ASCENDING weights-index order --
    the same order the adapter zips processors by."""
    def index_of(name):
        return int(name.split('_')[0])
    problems = []
    indices = sorted({index_of(name) for name in to_kv_shapes})
    if len(indices) != len(unet_dims):
        problems.append(
            'PuLID weights carry %d ip layers but the resident '
            'UNet exposes %d cross-attention modules'
            % (len(indices), len(unet_dims)))
        return problems
    for position, index in enumerate(indices):
        want = unet_dims[position]
        for kind in ('to_k_ip', 'to_v_ip'):
            shape = to_kv_shapes.get('%d_%s' % (index, kind))
            if shape is None:
                problems.append(
                    'PuLID layer %d is missing its %s projection'
                    % (index, kind))
            elif int(shape[0]) != want:
                problems.append(
                    'PuLID layer %d %s outputs %d dims but the '
                    'resident UNet attn2 module at position %d '
                    'has inner dim %d -- the layer-enumeration '
                    'shape sequence does not hold for this build'
                    % (index, kind, int(shape[0]), position, want))
    return problems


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
    vendored = eva.get('vendored_files') or {}
    for name, blob in (
            ('eva_vit_model.py',
             '51db88cf0c7b5d7a43f2be80bc59abb6c859c4b4'),
            ('rope.py',
             '69030c35ea7b6b4f298daebbee5717f3fa1254ab')):
        entry = vendored.get(name) or {}
        if entry.get('source_blob_sha') != blob:
            problems.append(
                'vendored %s source blob record drifted from '
                'the pinned record' % name)
    return problems
