"""Vendored EVA-CLIP vision subset for the PuLID route (PR #92).

Why this package exists: PR #91's Studio transcription of the
EVA02-CLIP-L vision tower was the WRONG ARCHITECTURE FAMILY
(timm-style fused qkv, LayerScale, custom RoPE) and the pinned
checkpoint EVA02_CLIP_L_336_psz14_s6B.pt refused its strict load
at the PR #91 deploy canary (leg 1) -- the file was saved from
the EVA-CLIP repo's own EVAVisionTransformer (BEiT-derived),
which both PuLID reference implementations vendor verbatim.
PR #92 replaces the transcription with the reference class
itself, per the research plan (~/workspace/pr92-pulid-fix/
PLAN.md, T1): patching the transcription into the reference
would have meant rewriting every block internal with drift
risk at each step.

Provenance (also recorded in pulid_pinned_api.json, with the
source git blob SHAs so a future re-audit can diff byte-for-
byte):
  * rope.py -- VERBATIM from cubiq/PuLID_ComfyUI @ 93e0c4c
    (eva_clip/rope.py, blob 69030c35ea7b6b4f298daebbee5717f3
    fa1254ab). einops is a pinned stack dependency, so no shim
    is needed.
  * eva_vit_model.py -- EVA-CLIP's eva_vit_model.py as
    vendored IDENTICALLY by ToTheBeginning/PuLID and
    cubiq/PuLID_ComfyUI (blob 51db88cf0c7b5d7a43f2be80bc59a
    bb6c859c4b4), with three stated deviations (timm import ->
    local shim; xformers branch dropped; .transformer ->
    local shim), each marked at the site and recorded in the
    fixture. Everything else is byte-identical.
  * transformer.py -- a SHIM carrying only what
    eva_vit_model.py imports from EVA-CLIP's transformer.py:
    PatchDropout (vendored from that file, blob 33e89ff7aa8f
    f60ae65dcfc5d21cf9af4d214510; inert in the pinned config,
    patch_dropout = 0) and the LayerNorm subclass the
    EVA-CLIP factory falls back to when Nvidia APEX is absent
    (the pinned stack has no APEX), used by studio_pulid's
    construction glue with eps=1e-6 exactly as
    _build_vision_tower passes it.
  * timm_layers.py -- a SHIM carrying faithful copies of the
    three timm helpers eva_vit_model.py imports (to_2tuple,
    trunc_normal_, drop_path): timm is not in the pinned
    stack. trunc_normal_ only affects weight INIT, which the
    strict checkpoint load overwrites; drop_path is inert at
    drop_path_rate = 0.

Licenses: EVA-CLIP is MIT; timm is Apache-2.0; PuLID is
Apache-2.0. Attribution headers ride the vendored files.
"""
