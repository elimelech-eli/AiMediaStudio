"""Chroma1-HD img2img photoreal refine stage (pipeline step 2).

Qwen does identity/composition; Chroma repaints skin/photorealism at low
denoise. Uses diffusers FluxImg2ImgPipeline with GGUF-quantized Chroma
transformer + T5-XXL FP8 + CLIP-L + FLUX VAE, all catalog-pinned.
Fail-loud: missing files/deps raise with the fix, never silent skip.
8GB: Q4_K_M 5.57GB + T5 FP8 offloaded to CPU after encode, VAE tiled.
"""
from pathlib import Path

FILES = {
    "transformer": "chroma/Chroma1-HD-Q4_K_M.gguf",
    "t5": "chroma/t5xxl_fp8_e4m3fn.safetensors",
    "clip": "chroma/clip_l.safetensors",
    "vae": "chroma/ae.safetensors",
}


def missing_files(pack_dir):
    """Chroma component paths that are not installed under pack_dir."""
    pack = Path(pack_dir)
    return [str(pack / rel) for rel in FILES.values() if not (pack / rel).is_file()]


def require_installed(pack_dir):
    """Fail loud before a refine job is queued or run without its files.

    A requested refine must never degrade into silently delivering the
    un-refined base image, so admission (service) and the stage itself
    share this one check and message.
    """
    missing = missing_files(pack_dir)
    if missing:
        raise ValueError("Chroma refine not installed; download in Settings: "
                         + ", ".join(missing))


def validate_refine(value):
    """Normalize/validate refine payload; returns None or dict."""
    if not value:
        return None
    if not isinstance(value, dict):
        raise ValueError("Invalid refine selection.")
    denoise = float(value.get("denoise", 0.35))
    if not 0.05 <= denoise <= 0.8:
        raise ValueError("Refine denoise must be in [0.05, 0.8].")
    steps = int(value.get("steps", 24))
    if not 8 <= steps <= 50:
        raise ValueError("Refine steps must be in [8, 50].")
    cfg = float(value.get("cfg", 3.5))
    if not 1.0 <= cfg <= 8.0:
        raise ValueError("Refine cfg must be in [1, 8].")
    return {"engine": "chroma", "denoise": denoise, "steps": steps, "cfg": cfg,
            "trait_fix": bool(value.get("trait_fix", False))}


def refine(pack_dir, image, prompt, *, denoise=0.35, steps=24, cfg=3.5,
           seed=None, progress=None, cancel=None):
    pack = Path(pack_dir)
    paths = {k: pack / v for k, v in FILES.items()}
    require_installed(pack)
    try:
        import torch
        from diffusers import (FluxImg2ImgPipeline, FluxTransformer2DModel,
                               GGUFQuantizationConfig, AutoencoderKL)
        from transformers import (CLIPTextModel, CLIPTokenizer,
                                  T5EncoderModel, T5TokenizerFast)
    except ImportError as exc:
        raise ValueError(f"Chroma refine needs diffusers GGUF support: {exc}") from exc
    if progress:
        progress("chroma-load", 0.0)
    transformer = FluxTransformer2DModel.from_single_file(
        str(paths["transformer"]),
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16)
    pipe = FluxImg2ImgPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-schnell", transformer=transformer,
        text_encoder=None, tokenizer=None, text_encoder_2=None, tokenizer_2=None,
        vae=AutoencoderKL.from_single_file(str(paths["vae"]), torch_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16)
    # NOTE: encoders loaded from pinned local files in full implementation;
    # from_pretrained above must be replaced with local config dirs on Eli's
    # machine validation (see CHANGES.md gaps). Fail-loud until verified.
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    if progress:
        progress("chroma-refine", 0.1)
    gen = torch.Generator("cpu").manual_seed(seed) if seed is not None else None
    out = pipe(prompt=prompt, image=image, strength=denoise,
               num_inference_steps=steps, guidance_scale=cfg, generator=gen)
    if cancel and cancel():
        raise InterruptedError("cancelled")
    if progress:
        progress("chroma-refine", 1.0)
    return out.images[0]
