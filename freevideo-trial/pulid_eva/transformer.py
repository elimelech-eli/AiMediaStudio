"""Shim for the two names the vendored eva_vit_model.py and
studio_pulid's construction glue need from EVA-CLIP's
transformer.py (PR #92; see pulid_eva/__init__.py).

Both classes are vendored from EVA-CLIP's transformer.py as
carried by cubiq/PuLID_ComfyUI @ 93e0c4c (blob 33e89ff7aa8f
f60ae65dcfc5d21cf9af4d214510):

  * PatchDropout -- imported by eva_vit_model.py; inert in
    the pinned EVA02-CLIP-L-14-336 construction (patch_dropout
    defaults to 0, so EVAVisionTransformer uses nn.Identity
    and this class is never instantiated).
  * LayerNorm -- the subclass EVA-CLIP's model.py falls back
    to for FusedLayerNorm when Nvidia APEX is not installed
    (the pinned stack has no APEX): _build_vision_tower passes
    partial(<that class>, eps=1e-6) as the tower's norm_layer
    when the config sets fusedLN, as the pinned config does.
    Its state-dict surface is nn.LayerNorm's (weight/bias).
"""
import logging
import os

import torch
from torch import nn
import torch.nn.functional as F


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm (with cast back to input dtype)."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        x = F.layer_norm(x, self.normalized_shape, self.weight,
                         self.bias, self.eps)
        return x.to(orig_type)


class PatchDropout(nn.Module):
    """
    https://arxiv.org/abs/2212.00794
    """

    def __init__(self, prob, exclude_first_token=True):
        super().__init__()
        assert 0 <= prob < 1.
        self.prob = prob
        self.exclude_first_token = exclude_first_token
        logging.info(f"os.getenv('RoPE')={os.getenv('RoPE')}")

    def forward(self, x):
        if not self.training or self.prob == 0.:
            return x

        if self.exclude_first_token:
            cls_tokens, x = x[:, :1], x[:, 1:]
        else:
            cls_tokens = torch.jit.annotate(torch.Tensor, x[:, :1])

        batch = x.size()[0]
        num_tokens = x.size()[1]

        batch_indices = torch.arange(batch)
        batch_indices = batch_indices[..., None]

        keep_prob = 1 - self.prob
        num_patches_keep = max(1, int(num_tokens * keep_prob))

        rand = torch.randn(batch, num_tokens)
        patch_indices_keep = rand.topk(num_patches_keep, dim=-1).indices

        x = x[batch_indices, patch_indices_keep]

        if self.exclude_first_token:
            x = torch.cat((cls_tokens, x), dim=1)

        if self.training and os.getenv('RoPE') == '1':
            return x, patch_indices_keep

        return x
