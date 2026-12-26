"""Faithful copies of the three timm helpers the vendored
EVA-CLIP eva_vit_model.py imports (PR #92 shim -- timm is not
in the Studio's pinned stack; see pulid_eva/__init__.py).

The implementations follow timm's own (timm/layers/helpers.py
for to_2tuple, timm/layers/weight_init.py for trunc_normal_,
timm/layers/drop.py for drop_path; timm is Apache-2.0). Their
roles in the pinned EVA02-CLIP-L-14-336 construction:
to_2tuple normalizes PatchEmbed's size arguments;
trunc_normal_ only initializes weights the strict checkpoint
load then overwrites; drop_path is inert (drop_path_rate = 0
in the pinned config, so Block uses nn.Identity instead).
"""
import math

import torch
from torch import nn


def to_2tuple(x):
    if isinstance(x, tuple):
        assert len(x) == 2
        return x
    return (x, x)


def _trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        raise ValueError(
            'mean is more than 2 std from [a, b] in trunc_normal_')

    with torch.no_grad():
        low = norm_cdf((a - mean) / std)
        up = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * low - 1, 2 * up - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    return _trunc_normal_(tensor, mean, std, a, b)


def drop_path(x, drop_prob=0.0, training=False, scale_by_keep=True):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor
