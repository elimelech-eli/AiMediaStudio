"""Runtime LoRA branches for the Qwen-Image 2.1 DiT.

The DiT's big linears are ConvRot int8 wrappers streamed layer-by-layer by
``LayerOffloader``; their layout is captured when the stack is built, so LoRA
matrices cannot join the streamed weights after the fact. Instead each LoRA
attaches as a forward hook on the target module: the int8 base projection
runs untouched, then the hook adds ``strength * alpha/rank * (x @ A.T) @ B.T``
in the activation dtype. Hooks survive weight rebinding because module
identity never changes, and removing every hook restores the exact stock
path. LoRA tensors live on the GPU only for the job that selected them.

Accepted key formats (safetensors): PEFT/Diffusers
``transformer.transformer_blocks.0.attn.to_q.lora_A.weight`` (+ optional
``.alpha``), ComfyUI ``diffusion_model.transformer_blocks.0.attn.to_q.lora_down.weight``
/ ``lora_up``, and kohya ``lora_unet_transformer_blocks_0_attn_to_q.lora_down.weight``.
Fused ``img_mlp.gate_up`` LoRAs are split gate-first onto ``gate_layer``/``proj``,
matching the checkpoint loader. Unknown or unmatched keys are an error, never
a silent no-op.
"""
import math
import re
from pathlib import Path

import torch

_SUFFIXES = ((".lora_A.weight", "down"), (".lora_B.weight", "up"),
             (".lora_down.weight", "down"), (".lora_up.weight", "up"))
_PREFIXES = ("base_model.model.transformer.", "base_model.model.",
             "model.diffusion_model.", "diffusion_model.", "transformer.", "model.")


def _module_name(key):
    for suffix, kind in _SUFFIXES:
        if key.endswith(suffix):
            name = key[:-len(suffix)]
            break
    else:
        if key.endswith(".alpha"):
            return key[:-len(".alpha")], "alpha"
        return None, None
    if name.startswith("lora_unet_"):
        # kohya: underscores encode dots, but module names contain them too
        # (to_q, gate_up); rebuild only the known structural joins.
        name = name[len("lora_unet_"):]
        name = re.sub(r"transformer_blocks_(\d+)_", r"transformer_blocks.\1.", name)
        name = name.replace("attn_to_", "attn.to_").replace("attn_to_out_0", "attn.to_out.0")
        name = name.replace("img_mlp_gate_up", "img_mlp.gate_up").replace("img_mlp_out", "img_mlp.out")
        name = name.replace("txt_in_", "txt_in.").replace("img_in", "img_in")
    for prefix in _PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    return name, kind


def _pairs(path):
    """Read a LoRA safetensors file into {module: (down, up, alpha)} on CPU."""
    from safetensors import safe_open

    found = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            name, kind = _module_name(key)
            if name is None:
                raise ValueError(f"Unrecognized LoRA tensor key in {Path(path).name}: {key}")
            found.setdefault(name, {})[kind] = handle.get_tensor(key)
    pairs = {}
    for name, parts in found.items():
        if "down" not in parts or "up" not in parts:
            raise ValueError(f"LoRA module {name} in {Path(path).name} lacks a down/up pair")
        down, up = parts["down"], parts["up"]
        if down.ndim != 2 or up.ndim != 2 or down.shape[0] != up.shape[1]:
            raise ValueError(f"LoRA module {name} has incompatible shapes {tuple(down.shape)} / {tuple(up.shape)}")
        alpha = parts.get("alpha")
        alpha = float(alpha) if alpha is not None else float(down.shape[0])
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError(f"LoRA module {name} has invalid alpha {alpha}")
        pairs[name] = (down, up, alpha)
    if not pairs:
        raise ValueError(f"No LoRA modules found in {Path(path).name}")
    return pairs


def _targets(model, name):
    """Resolve a LoRA module name to [(module, row_slice)] on the DiT."""
    if name.endswith("img_mlp.gate_up"):
        prefix = name[:-len("gate_up")]
        gate = model.get_submodule(prefix + "gate_layer")
        proj = model.get_submodule(prefix + "proj")
        rows = gate.out_features
        return [(gate, slice(0, rows)), (proj, slice(rows, rows + proj.out_features))]
    try:
        return [(model.get_submodule(name), None)]
    except AttributeError:
        raise ValueError(f"LoRA targets unknown DiT module: {name}") from None


class LoRAAttachment:
    """Hooks + GPU tensors for one job; ``close`` restores the stock model."""

    def __init__(self, model, specs, device):
        """specs: iterable of (path, strength). Empty specs attach nothing."""
        self.handles = []
        self.bytes = 0
        try:
            for path, strength in specs:
                if not math.isfinite(strength) or not 0 < strength <= 2:
                    raise ValueError(f"LoRA strength must be in (0, 2], got {strength}")
                for name, (down, up, alpha) in _pairs(path).items():
                    scale = strength * alpha / down.shape[0]
                    for module, rows in _targets(model, name):
                        up_part = up if rows is None else up[rows]
                        if up_part.shape[0] != module.out_features or down.shape[1] != module.in_features:
                            raise ValueError(
                                f"LoRA {name} shape {tuple(up_part.shape)}x{tuple(down.shape)} does not fit "
                                f"DiT module ({module.out_features}x{module.in_features})")
                        a = down.to(device=device, dtype=torch.bfloat16).contiguous()
                        b = up_part.to(device=device, dtype=torch.bfloat16).contiguous()
                        self.bytes += a.numel() * 2 + b.numel() * 2
                        self.handles.append(module.register_forward_hook(self._hook(a, b, scale)))
        except Exception:
            self.close()
            raise

    @staticmethod
    def _hook(a, b, scale):
        def hook(module, args, output):
            x = args[0]
            delta = torch.nn.functional.linear(
                torch.nn.functional.linear(x, a.to(x.dtype)), b.to(x.dtype))
            return output + delta * scale
        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
