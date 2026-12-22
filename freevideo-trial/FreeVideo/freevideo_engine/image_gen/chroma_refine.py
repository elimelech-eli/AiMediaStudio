"""Chroma1-HD img2img photoreal refine stage (pipeline step 2).

Qwen does identity/composition; Chroma repaints skin/photorealism at low
denoise. GGUF-quantized Chroma transformer + T5-XXL FP8 + CLIP-L + FLUX
VAE, all catalog-pinned. Fail-loud: missing files/deps raise with the
fix, never silent skip.

Memory choreography (8 GiB card, 32 GiB host) -- the reason this module
is staged the way it is. The first live refine job (2026-12-22, after
the refine field was threaded through) died with no_memory: the Qwen
runner's close() left its ~16 GiB of host weights and pinned planes
resident (the offloaders retain every CPU weight by design, and the
runner sat in a generator/placement reference cycle), and refine() then
loaded everything at once on top of them. The stages below never
overlap:

- Handoff (process recycle): the Qwen worker closes its runner, saves
  the base image, and EXITS; the Service spawns a fresh worker for the
  refine, and that worker calls release_resident_memory before Chroma
  loads. The round-2 in-process gate measured honestly and still
  failed two live jobs (11.7 and 10.7 GiB found against the 13 GiB
  budget on an otherwise idle 32 GiB machine): close() + gc freed the
  weights, but the worker process kept its heap arenas committed, and
  the memory only returned to the OS minutes later, when the worker
  idled out and died. Process exit is the one release the OS
  guarantees, so the gate now measures a machine the Qwen stage no
  longer occupies -- gc + CUDA cache trim for the fresh process's own
  residue, then MEASURED free memory must clear the stage budgets
  below, else MemoryError -- the job fails loud with no_memory and
  saves nothing, as before.
- Stage 1, encode (host only, VRAM 0): T5-XXL (4.56 GiB FP8 file,
  dequantized to bf16 at load: 9.4 GiB) + CLIP-L (bf16, 0.5 GiB) encode
  the prompt on the CPU. Peak added host memory ~10.1 GiB. Both
  encoders are freed before stage 2 opens the transformer file.
- Stage 2, denoise: GGUF transformer resident on the host (5.2 GiB);
  model CPU offload keeps one module on the card at a time -- VAE
  (tiled) ~0.9 GiB peak, transformer 5.18 GiB + ~0.8 GiB activations
  at 832x1216. VRAM peak ~6.0 GiB.

Whole-job host peak is stage 1's ~12 GiB including the worker base,
against 32 GiB -- with Qwen's worker process gone, not merely closed.

Skeleton: both stages resolve every config, tokenizer and the
scheduler from the vendored pack skeleton (SKELETON_FILES) with
local_files_only=True -- never from the hub. The first post-choreography
live refine (2026-12-22) died ~1 s into stage 1: the skeleton was
still the black-forest-labs/FLUX.1-schnell hub repo, that repo is
gated, and the Studio's credential-free downloads never gave the
worker a HuggingFace token, so the first from_pretrained was refused
outright.

Encoder keys (round 6, 2026-12-22): an early audit compared key SETS
and reported CLIP 196/196, T5 220/220 -- true as sets of names modulo
a wrapper prefix it never modelled, and the load path does no such
normalization. The pinned clip_l.safetensors is a full-CLIP
checkpoint: every one of its 196 keys carries the `text_model.`
prefix, while the bare CLIPTextModel stage 1 builds expects
unprefixed keys, so the strict check refused the encoder and stage 1
died on the first canary after the recycle. _load_text_encoder now
strips CLIP_TEXT_PREFIX for the CLIP load; verified against the real
pinned file's header and the skeleton config's model, the stripped
set matches exactly (196/196). The pinned T5 file's keys match
T5EncoderModel exactly as shipped (220/220, no remap) -- verified the
same way, not assumed by analogy. PinnedEncoderKeyTests re-checks
both against the real files' headers whenever the pack is present.

Tokenizer construction (round 7, 2026-12-22): with both encoders
loading, the #46 canary ran ~3 minutes into stage 1's text phase and
died: TypeError: RobertaProcessing.__new__() got an unexpected
keyword argument 'cls'. The pinned tokenizers (0.23.0rc0,
constraints/unified.txt) ships a RobertaProcessing whose __new__
accepts its (sep, cls) pair positionally only, while the pinned
transformers 5.15 CLIP tokenizer passes them as keywords
(tokenization_clip.py) -- so CLIPTokenizer.from_pretrained raises
inside its own __init__, on the fast AND the slow class (in 5.15
both are tokenizers-backed). _load_clip_tokenizer installs a narrow
kwargs-forwarding shim on tokenizers.processors.RobertaProcessing,
only when a probe shows the pinned build rejects the kwargs, and
transformers then builds the tokenizer by its own exact path -- no
hand-rolled BPE, so no tokenization drift. The T5 tokenizer was
verified the same way against the real skeleton: its tokenizer.json
deserializes through the tokenizers library's serde path, never the
Python __new__, and it constructs and encodes unpatched.
PinnedTokenizerTests constructs BOTH tokenizers from the real
vendored skeleton and encodes a probe string through each.

GGUF load (round 8, 2026-12-22): with stage 1 completing end to end,
the next canary died at stage 2's load with the generic OSError:
Unable to load weights from checkpoint file for the pinned GGUF.
Reproduced standalone against the real file, the chained cause is an
ImportError -- 'Please install torch and gguf>=0.10.0 to load a GGUF
checkpoint in PyTorch' -- which diffusers' loader first buries under
a UnicodeDecodeError fallback (it retries the GGUF as a text
checkpoint) and then wraps in that OSError, so the live log named
everything except the cause. The unified env has no gguf package:
diffusers is vendored from pinned source and installed without its
dependency closure, and the runtime extras that mirror its core
deps never included the GGUF reader. gguf is now pinned with the
rest (pyproject runtime extras + the constraints files), the
transformer construction is factored into _load_transformer, and
PinnedTransformerLoadTests performs the real load of the real
pinned GGUF through it whenever the pack and pinned stack are
present -- red with the live OSError chain while gguf was missing,
green once the pin is installed. The reproduction also exposed the
layer behind it: with the reader restored, from_single_file tried
to resolve the transformer config from the gated FLUX.1-schnell
repo (diffusers' hardcoded default pipeline path) and died on the
401. The skeleton never carried a transformer config -- stage 2
had simply never lived long enough to need one. It is vendored
now (thirteenth skeleton row), _load_transformer passes the
skeleton as the config source with local_files_only=True, and
the config's values were verified against the pinned GGUF's own
tensor shapes before being trusted. The reproduction then found
the deepest layer, in stage 2's assumptions rather than its
environment: stage 2 was written against vanilla FLUX classes,
but Chroma1-HD is a pruned derivative -- its GGUF has no time_in
or vector_in tensors, carrying a distilled_guidance_layer
approximator instead -- so the FLUX checkpoint converter dies on
it (KeyError: time_in) and only the pinned build's
ChromaTransformer2DModel + convert_chroma fit it. _denoise now
builds ChromaImg2ImgPipeline (which takes the T5 embeds alone:
no pooled, no text ids), and the VAE's config is vendored too
(fourteenth skeleton row) after the bare single-file VAE load
built the wrong VAE from another hub default. Stage 2's whole
construction -- transformer, VAE, pipeline -- is factored into
_load_transformer / _load_vae / _build_pipeline and exercised
against the real files by PinnedTransformerLoadTests.

Prompt attention mask (round 9, 2026-12-22): with stage 2's whole
construction live, the next canary died at the denoise invocation,
~63 s after the load began: ValueError: Cannot provide
`prompt_embeds` without also providing `prompt_attention_mask`.
ChromaImg2ImgPipeline.check_inputs -- step 1 of its __call__ --
refuses pre-encoded embeds without their mask; the FLUX pipeline
stage 1 encodes with never exposes one (the FLUX transformer takes
none), so the handoff simply never carried it. Stage 1 now derives
the mask with _chroma_prompt_mask, mirroring the pinned Chroma
pipeline's own _get_t5_prompt_embeds derivation line for line
(max-length tokenization at the encode length, per-token lengths
from the tokenizer mask, positions marked up to AND INCLUDING that
length in the embeds' dtype) -- verified element-equal against the
pipeline's own derivation on the real skeleton tokenizer. The
handoff tuple gains the mask as its fourth element and _denoise
forwards it as prompt_attention_mask. PinnedDenoiseCallTests runs
the production encode for its handoff and drives the production
_denoise against the pinned build's real ChromaImg2ImgPipeline
(tiny real-class components), so the validation that killed the
canary is the test's seam: red with the exact live ValueError on
pre-fix code, green once the mask is forwarded.

Negative prompt handoff (round 10, 2026-12-22): with the mask
forwarded, the pipeline call passes check_inputs and reaches
encode_prompt's classifier-free-guidance branch (the refine runs
at cfg 3.5 > 1), which encodes the NEGATIVE prompt on the spot
through self.text_encoder / self.tokenizer -- both None in stage
2's encoder-free pipeline, so the call dies there with
AttributeError: 'NoneType' object has no attribute 'dtype' in
_get_t5_prompt_embeds (prototype-verified against the pinned
build in round 9, past the mask fix). The production refine path
specifies no negative prompt (refine() takes none, _denoise
forwards none), so the string the pipeline would encode is its
own default: `negative_prompt or ""` in the pinned
encode_prompt. Stage 1 now encodes exactly that string through
the same production encode call at the same length as the
positive, derives its mask with the same _chroma_prompt_mask,
and hands both off as the tuple's fifth and sixth elements;
_denoise forwards them as negative_prompt_embeds /
negative_prompt_attention_mask (check_inputs refuses negative
embeds without their mask too). With both pairs handed off,
encode_prompt never touches an encoder: it builds its text ids
from the embeds' shapes and falls back to the transformer's
dtype. PinnedDenoiseCallTests now fails on BOTH seams -- the
round-9 mask ValueError and this AttributeError -- and passes
only once the call is past check_inputs AND the CFG branch.

Embed device placement (round 11, 2026-12-22): past the CFG
branch at last, the walk-forward probe (real GGUF + VAE +
pipeline, tiny 256x256 / 8-step refine on the PC) completed
latent prep and the conditional transformer pass, then died in
the UNCONDITIONAL pass (pipeline line 955 -> transformer
context_embedder -> GGUF linear): RuntimeError: Expected all
tensors to be on the same device, but got mat1 is on cpu,
different from other tensors on cuda:0. Stage 1 hands its embeds
off on the CPU by design (they cross a process boundary), and
the pinned pipeline never moves PROVIDED embeds: encode_prompt
only device-places embeds it encodes itself, and __call__ hands
both pairs to the transformer as given. The offloaded GGUF
weights execute on cuda:0, so the handed-off tensors must
already live there. _denoise now moves all four handed-off
tensors -- both embed pairs and both masks -- onto the
pipeline's execution device before the call.
PinnedTinyRefineTests runs the whole production refine (real
pack, real GGUF, real pipeline, 256x256 / 8 steps) whenever the
pack, the pinned stack, and a CUDA device are present: red with
this RuntimeError on pre-fix code, green -- a completed refined
image -- once the embeds are placed. The same probe exposed a
silent companion defect: the call passed no height/width, and
the pinned pipeline defaults both to 1024 and resizes the input
to fit, so the 256x256 probe image came back 1024x1024 -- every
production refine would have been handed back square. _denoise
now passes the base image's own dimensions.
"""
import gc
from pathlib import Path

FILES = {
    "transformer": "chroma/Chroma1-HD-Q4_K_M.gguf",
    "t5": "chroma/t5xxl_fp8_e4m3fn.safetensors",
    "clip": "chroma/clip_l.safetensors",
    "vae": "chroma/ae.safetensors",
}

# Config/tokenizer/scheduler skeleton only; every weight comes from the
# pinned local files above (the skeleton's own weights are never used).
# The skeleton is vendored into the pack as catalog rows (component
# chroma_skeleton, sourced from the project's ModelScope mirror of the
# FLUX.1-schnell tree -- the HuggingFace repo itself is gated and the
# Studio carries no HF credential to resolve it with).
SKELETON_DIR = "chroma/skeleton"
SKELETON_FILES = (
    "chroma/skeleton/model_index.json",
    "chroma/skeleton/scheduler/scheduler_config.json",
    "chroma/skeleton/text_encoder/config.json",
    "chroma/skeleton/text_encoder_2/config.json",
    "chroma/skeleton/transformer/config.json",
    "chroma/skeleton/vae/config.json",
    "chroma/skeleton/tokenizer/merges.txt",
    "chroma/skeleton/tokenizer/special_tokens_map.json",
    "chroma/skeleton/tokenizer/tokenizer_config.json",
    "chroma/skeleton/tokenizer/vocab.json",
    "chroma/skeleton/tokenizer_2/special_tokens_map.json",
    "chroma/skeleton/tokenizer_2/spiece.model",
    "chroma/skeleton/tokenizer_2/tokenizer.json",
    "chroma/skeleton/tokenizer_2/tokenizer_config.json",
)

GiB = 2**30
# Handoff gate: free memory the two stages need, with margin. Stage 2's
# VRAM peak is ~6.0 GiB; stage 1's host peak is ~12 GiB including the
# worker's own base, so 13 GiB free at the gate keeps it off the floor.
HANDOFF_MIN_VRAM_FREE = int(6.5 * GiB)
HANDOFF_MIN_RAM_FREE = int(13 * GiB)


def missing_files(pack_dir):
    """Chroma component paths that are not installed under pack_dir:
    the four weights plus the vendored pipeline skeleton."""
    pack = Path(pack_dir)
    wanted = list(FILES.values()) + list(SKELETON_FILES)
    return [str(pack / rel) for rel in wanted if not (pack / rel).is_file()]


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


def _ram_available_bytes():
    try:
        from ..system import system_memory
        memory = system_memory()
    except Exception:
        return None
    return memory.get('physical_available_bytes') or memory.get('available_bytes')


def _vram_free_bytes():
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        free, _total = torch.cuda.mem_get_info()
        return int(free)
    except Exception:
        return None


def _trim_cuda_cache():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def release_resident_memory():
    """Handoff gate between the Qwen stage and the Chroma stage.

    Runs in the fresh refine worker, after the Qwen worker's process
    has exited and the OS has reclaimed its heap (see the module
    docstring): gc + CUDA cache trim for this process's own residue,
    then the measured free memory is verified against the stage
    budgets. Unmeasurable memory (no torch, no platform probe) skips
    that half of the gate rather than guessing; a measured shortfall
    raises MemoryError, which the worker reports as no_memory -- fail
    loud, nothing saved.
    """
    gc.collect()
    _trim_cuda_cache()
    vram_free = _vram_free_bytes()
    ram_free = _ram_available_bytes()
    if vram_free is not None and vram_free < HANDOFF_MIN_VRAM_FREE:
        raise MemoryError(
            f"Chroma refine needs {HANDOFF_MIN_VRAM_FREE / GiB:.1f} GiB of free "
            f"GPU memory after the Qwen stage, found {vram_free / GiB:.1f} GiB; "
            "the previous stage did not release the card.")
    if ram_free is not None and ram_free < HANDOFF_MIN_RAM_FREE:
        raise MemoryError(
            f"Chroma refine needs {HANDOFF_MIN_RAM_FREE / GiB:.0f} GiB of free "
            f"system memory after the Qwen stage, found {ram_free / GiB:.1f} GiB; "
            "the previous stage did not release the host.")
    return {'vram_free_bytes': vram_free, 'ram_free_bytes': ram_free}


# The pinned CLIP-L checkpoint is a full-CLIP file: all 196 keys carry
# the text tower's `text_model.` wrapper prefix. The bare CLIPTextModel
# built from the skeleton's text_encoder config expects the same keys
# unprefixed, so the CLIP load strips this prefix (see the module
# docstring; PinnedEncoderKeyTests verifies the strip against the real
# file's header). The pinned T5 file needs no remap.
CLIP_TEXT_PREFIX = "text_model."


def _strip_key_prefix(key, prefix):
    return key[len(prefix):] if prefix and key.startswith(prefix) else key


def _load_text_encoder(model_cls, config, path, dtype, strip_prefix=None):
    """Build an encoder from its config and pour the pinned single-file
    checkpoint into it. FP8 weights land in a bf16 model (the state-dict
    copy casts); any key mismatch means the pinned file is not the
    config's model, which must fail loud rather than refine with a
    half-loaded encoder.

    Construction goes through _from_config: the pinned transformers
    (5.15.0, constraints/unified.txt) exposes no public from_config on
    PreTrainedModel -- live stage 1 died on exactly that AttributeError
    -- and _from_config is that version's path that instantiates the
    weights directly under `dtype` (local_torch_dtype), the same call
    the Qwen3-VL loader uses (prompt_vlm/load.py). Plain
    model_cls(config) would build in the config's default fp32 and
    double the T5 stage's host footprint before any cast.

    strip_prefix remaps checkpoint keys before the strict check: the
    pinned CLIP-L file's keys all carry the full-CLIP `text_model.`
    wrapper prefix the bare CLIPTextModel does not expect (round 6:
    the strict check refused the very first canary load). Only the
    CLIP load passes it; the T5 file's keys already match as shipped.
    """
    from safetensors.torch import load_file
    model = model_cls._from_config(config, dtype=dtype)
    state = load_file(str(path))
    if strip_prefix:
        state = {_strip_key_prefix(key, strip_prefix): tensor
                 for key, tensor in state.items()}
    try:
        incompatible = model.load_state_dict(state, strict=False)
    finally:
        del state
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        raise ValueError(
            f"Chroma text encoder {path.name} does not match its config "
            f"(missing: {missing[:3]}, unexpected: {unexpected[:3]}); "
            "the pinned encoder files need re-verifying.")
    return model


def _ensure_roberta_processing_kwargs():
    """Shim tokenizers' RobertaProcessing for the pinned stack, if --
    and only if -- that build rejects keyword construction.

    tokenizers 0.23.0rc0 (constraints/unified.txt) defines
    RobertaProcessing.__new__ to take its (sep, cls) pair positionally
    only; transformers 5.15's CLIP tokenizer calls it as
    RobertaProcessing(sep=..., cls=...), so CLIPTokenizer construction
    raises TypeError inside transformers' own __init__ (round 7: the
    first canary to get both encoders loaded died on exactly this,
    ~3 minutes into stage 1). The shim forwards the two keyword
    arguments positionally and passes everything else through, so
    transformers still builds the tokenizer by its own exact path.
    A build that accepts the kwargs (a fixed tokenizers release) is
    probed first and left untouched.
    """
    try:
        from tokenizers import processors
    except ImportError:
        return
    original = processors.RobertaProcessing
    if getattr(original, "_freevideo_kwargs_shim", False):
        return
    try:
        original(sep=("<|endoftext|>", 1), cls=("<|startoftext|>", 0))
        return  # kwargs accepted; nothing to fix
    except TypeError:
        pass

    def _shim(*args, **kwargs):
        if kwargs:
            sep = kwargs.pop("sep")
            cls = kwargs.pop("cls")
            return original(sep, cls, **kwargs)
        return original(*args)

    _shim._freevideo_kwargs_shim = True
    processors.RobertaProcessing = _shim


def _load_clip_tokenizer(skeleton):
    """The CLIP tokenizer from the vendored skeleton's tokenizer/
    files, built by transformers' own path (see
    _ensure_roberta_processing_kwargs for the one pinned-stack shim
    that path needs)."""
    from transformers import CLIPTokenizer
    _ensure_roberta_processing_kwargs()
    return CLIPTokenizer.from_pretrained(
        str(skeleton), subfolder="tokenizer", local_files_only=True)


def _load_t5_tokenizer(skeleton):
    """The T5 tokenizer from the vendored skeleton's tokenizer_2/
    files. Its tokenizer.json loads through the tokenizers library's
    serde path, which the round-7 kwargs break never touched --
    verified constructing and encoding against the real skeleton."""
    from transformers import T5TokenizerFast
    return T5TokenizerFast.from_pretrained(
        str(skeleton), subfolder="tokenizer_2", local_files_only=True)


def _chroma_prompt_mask(tokenizer, prompt, max_sequence_length, dtype):
    """The prompt attention mask stage 2's pipeline requires alongside
    prompt_embeds, derived exactly as the pinned Chroma pipeline's
    own _get_t5_prompt_embeds derives it -- NOT the tokenizer's raw
    attention mask: tokenize with max-length padding at the encode
    length (so the mask's sequence dimension matches the embeds'),
    take each row's real-token count from the tokenizer mask, and
    mark every position up to AND INCLUDING that count (the pinned
    derivation's `<=`: one past the last real token), cast to the
    embeds' dtype. Verified element-equal against the pinned
    pipeline's own output on the real skeleton tokenizer
    (PinnedDenoiseCallTests).
    """
    import torch
    text_inputs = tokenizer(
        [prompt] if isinstance(prompt, str) else prompt,
        padding="max_length", max_length=max_sequence_length,
        truncation=True, return_length=False,
        return_overflowing_tokens=False, return_tensors="pt")
    tokenizer_mask = text_inputs.attention_mask
    seq_lengths = tokenizer_mask.sum(dim=1)
    mask_indices = torch.arange(
        tokenizer_mask.size(1),
        device=tokenizer_mask.device).unsqueeze(0).expand(
            tokenizer_mask.size(0), -1)
    return (mask_indices <= seq_lengths.unsqueeze(1)).to(dtype=dtype)


# The negative prompt stage 1 encodes for stage 2's CFG branch.
# The production refine path specifies none (refine() takes no
# negative and _denoise forwards none), so the string stage 2's
# pipeline would encode for itself -- if it still had encoders --
# is its own default: `negative_prompt or ""` in the pinned
# ChromaImg2ImgPipeline.encode_prompt. Stage 1 encodes exactly
# that string, through the same encode call at the same length
# as the positive (round 10).
CHROMA_NEGATIVE_PROMPT = ""


def _encode_prompt(paths, prompt, progress=None, cancel=None):
    """Stage 1: encode the prompt with the pinned T5-XXL + CLIP-L.

    Host-only and alone: the encoders are the fattest host residents of
    the whole refine (T5 is 9.4 GiB in bf16), so they load, encode on
    the CPU, and are freed before the transformer file is even opened.
    Returns (prompt_embeds, pooled_prompt_embeds, text_ids,
    prompt_attention_mask, negative_prompt_embeds,
    negative_prompt_attention_mask) on the CPU. The masks are stage
    2's, not stage 1's: the FLUX encode path neither produces nor
    uses one, but ChromaImg2ImgPipeline refuses embeds without it
    (round 9), so each is derived here -- while the T5 tokenizer is
    still loaded -- by _chroma_prompt_mask and handed off with its
    embeds. The negative pair exists because stage 2's pipeline has
    no encoders left to make it with: at cfg > 1 its encode_prompt
    would encode the negative prompt on the spot and die on the
    None text encoder (round 10). The negative encoded here is the
    pipeline's own default, CHROMA_NEGATIVE_PROMPT -- the refine
    path specifies no other.
    """
    try:
        import torch
        from transformers import (CLIPTextConfig, CLIPTextModel,
                                  T5Config, T5EncoderModel)
        from diffusers import FluxImg2ImgPipeline
    except ImportError as exc:
        raise ValueError(f"Chroma refine needs transformers/diffusers: {exc}") from exc
    if progress:
        progress("text", 0.0)
    clip = t5 = encoder_pipe = None
    skeleton = str(paths["skeleton"])
    try:
        clip = _load_text_encoder(
            CLIPTextModel, CLIPTextConfig.from_pretrained(
                skeleton, subfolder="text_encoder", local_files_only=True),
            paths["clip"], torch.bfloat16, strip_prefix=CLIP_TEXT_PREFIX)
        t5 = _load_text_encoder(
            T5EncoderModel, T5Config.from_pretrained(
                skeleton, subfolder="text_encoder_2", local_files_only=True),
            paths["t5"], torch.bfloat16)
        encoder_pipe = FluxImg2ImgPipeline.from_pretrained(
            skeleton, transformer=None, vae=None,
            text_encoder=clip, tokenizer=_load_clip_tokenizer(skeleton),
            text_encoder_2=t5, tokenizer_2=_load_t5_tokenizer(skeleton),
            torch_dtype=torch.bfloat16, local_files_only=True)
        with torch.no_grad():
            prompt_embeds, pooled, text_ids = encoder_pipe.encode_prompt(
                prompt, prompt, device="cpu", max_sequence_length=256)
            prompt_mask = _chroma_prompt_mask(
                encoder_pipe.tokenizer_2, prompt, 256, prompt_embeds.dtype)
            negative_embeds, _neg_pooled, _neg_ids = \
                encoder_pipe.encode_prompt(
                    CHROMA_NEGATIVE_PROMPT, CHROMA_NEGATIVE_PROMPT,
                    device="cpu", max_sequence_length=256)
            negative_mask = _chroma_prompt_mask(
                encoder_pipe.tokenizer_2, CHROMA_NEGATIVE_PROMPT, 256,
                negative_embeds.dtype)
        return (prompt_embeds.cpu(), pooled.cpu(), text_ids.cpu(),
                prompt_mask.cpu(), negative_embeds.cpu(),
                negative_mask.cpu())
    finally:
        # Freed here, before stage 2: rebinding drops the only
        # references, then the collect makes it deterministic.
        clip = t5 = encoder_pipe = None
        gc.collect()
        _trim_cuda_cache()


def _load_transformer(paths):
    """Stage 2's transformer: the pinned GGUF DiT through diffusers'
    single-file GGUF loader, bf16 compute dtype.

    Factored out of _denoise so the loader path itself -- the real
    file, the quantization config, the pinned diffusers build, and
    its gguf reader dependency -- is the unit the pinned regression
    test exercises. Round 8's live death was inside this call, and
    nothing upstream of it could see it coming: with the gguf
    package absent, diffusers raised an ImportError naming the fix,
    then masked it under a fallback UnicodeDecodeError and a generic
    OSError ('Unable to load weights from checkpoint file').

    The model class is ChromaTransformer2DModel, the pinned build's
    own class for this checkpoint -- NOT FluxTransformer2DModel.
    Chroma1-HD is a pruned FLUX derivative: the GGUF carries no
    time_in or vector_in tensors at all, and instead a
    distilled_guidance_layer approximator (5 layers), so the FLUX
    checkpoint converter dies on it (KeyError: time_in) and only
    the Chroma converter + class fit. Stage 2 was originally
    written against vanilla FLUX classes throughout; every part of
    that assumption is corrected in this stage, not just here.

    The config is the vendored skeleton, passed explicitly with
    local_files_only: left to itself, from_single_file resolves
    the model config from DIFFUSERS_DEFAULT_PIPELINE_PATHS -- the
    gated black-forest-labs/FLUX.1-schnell repo for FLUX (and a
    nonsense SD1.5 default for the unclassifiable GGUF) -- and the
    credential-free load dies on a 401 (round 8's second layer,
    exposed only once gguf was installed). The skeleton's
    transformer/config.json carries the schnell values, which are
    Chroma's architecture values: verified against the pinned
    GGUF's own tensor shapes (19 double blocks, 38 single blocks,
    hidden 3072 = 24 heads x 128, joint dim 4096, in_channels 64),
    and the Chroma class's approximator defaults (64 channels,
    5120 hidden, 5 layers) match the checkpoint's
    distilled_guidance_layer shapes exactly.
    """
    try:
        import torch
        from diffusers import ChromaTransformer2DModel, GGUFQuantizationConfig
    except ImportError as exc:
        raise ValueError(f"Chroma refine needs diffusers GGUF support: {exc}") from exc
    return ChromaTransformer2DModel.from_single_file(
        str(paths["transformer"]),
        config=str(paths["skeleton"]), subfolder="transformer",
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16, local_files_only=True)


def _load_vae(paths):
    """Stage 2's VAE: the pinned FLUX ae.safetensors, config from the
    vendored skeleton. Bare from_single_file resolved the config
    from a hub default here too and built the wrong VAE (latent
    shape mismatch against the real file); the skeleton's
    vae/config.json is the file's own config (latent_channels 16).
    """
    try:
        import torch
        from diffusers import AutoencoderKL
    except ImportError as exc:
        raise ValueError(f"Chroma refine needs diffusers GGUF support: {exc}") from exc
    return AutoencoderKL.from_single_file(
        str(paths["vae"]),
        config=str(paths["skeleton"]), subfolder="vae",
        torch_dtype=torch.bfloat16, local_files_only=True)


def _build_pipeline(paths, transformer, vae):
    """Stage 2's pipeline: ChromaImg2ImgPipeline around the loaded
    transformer + VAE, scheduler from the vendored skeleton, no
    text encoders (stage 1 already encoded the prompt; Chroma
    conditions on the T5 embeds alone -- there is no pooled/CLIP
    input to wire). The FLUX pipeline class cannot drive the
    Chroma transformer: its call passes pooled embeds and text ids
    the Chroma model does not take.
    """
    try:
        import torch
        from diffusers import ChromaImg2ImgPipeline
    except ImportError as exc:
        raise ValueError(f"Chroma refine needs diffusers GGUF support: {exc}") from exc
    return ChromaImg2ImgPipeline.from_pretrained(
        str(paths["skeleton"]), transformer=transformer, vae=vae,
        text_encoder=None, tokenizer=None,
        torch_dtype=torch.bfloat16, local_files_only=True)


def _denoise(paths, image, embeds, *, denoise, steps, cfg, seed,
             progress=None, cancel=None):
    """Stage 2: the GGUF Chroma transformer + FLUX VAE repaint the
    base image.

    Runs on the pre-encoded embeds from stage 1 -- the pipeline is
    built with no text encoders at all, so nothing from stage 1 can
    still be resident. Model CPU offload keeps one module on the card
    at a time; the VAE is tiled. Of stage 1's embeds the T5
    prompt_embeds and their attention mask are forwarded, plus the
    negative pair: the Chroma pipeline takes no pooled embeds and
    no text ids (it derives its own ids from the embeds' shape),
    but it refuses prompt_embeds without prompt_attention_mask
    (round 9), and at cfg > 1 its encode_prompt encodes the
    negative prompt itself unless negative_prompt_embeds are
    handed over -- through a text encoder this pipeline does not
    have (round 10).

    The handed-off tensors arrive on the CPU (stage 1's side of
    the process boundary) and the pipeline never device-places
    PROVIDED embeds -- encode_prompt only moves embeds it encodes
    itself -- while the offloaded GGUF weights execute on the
    pipeline's device. All four tensors are moved onto that
    device before the call; on CPU tensors the unconditional
    pass died inside the transformer's context embedder against
    a cuda:0 GGUF weight (round 11).

    The call also passes the base image's own height/width: the
    pinned pipeline defaults both to 1024 (its
    default_sample_size x vae_scale_factor) and RESIZES the
    input to match, so an un-sized call would hand back a
    square repaint of whatever it was given -- the walk-forward
    probe's 256x256 input came back 1024x1024 (round 11).
    """
    (prompt_embeds, _pooled, _text_ids, prompt_attention_mask,
     negative_prompt_embeds, negative_prompt_attention_mask) = embeds
    try:
        import torch
    except ImportError as exc:
        raise ValueError(f"Chroma refine needs diffusers GGUF support: {exc}") from exc
    if progress:
        progress("load", 0.0)
    transformer = _load_transformer(paths)
    pipe = _build_pipeline(paths, transformer, _load_vae(paths))
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    device = pipe._execution_device
    prompt_embeds = prompt_embeds.to(device)
    prompt_attention_mask = prompt_attention_mask.to(device)
    negative_prompt_embeds = negative_prompt_embeds.to(device)
    negative_prompt_attention_mask = negative_prompt_attention_mask.to(device)
    if progress:
        progress("denoise", 0.1)
    gen = torch.Generator("cpu").manual_seed(seed) if seed is not None else None
    kwargs = dict(prompt_embeds=prompt_embeds,
                  prompt_attention_mask=prompt_attention_mask,
                  negative_prompt_embeds=negative_prompt_embeds,
                  negative_prompt_attention_mask=negative_prompt_attention_mask,
                  image=image, height=image.height, width=image.width,
                  strength=denoise, num_inference_steps=steps,
                  guidance_scale=cfg, generator=gen)
    out = pipe(**kwargs)
    if cancel and cancel():
        raise InterruptedError("cancelled")
    if progress:
        progress("denoise", 1.0)
    return out.images[0]


def refine(pack_dir, image, prompt, *, denoise=0.35, steps=24, cfg=3.5,
           seed=None, progress=None, cancel=None):
    pack = Path(pack_dir)
    paths = {k: pack / v for k, v in FILES.items()}
    paths["skeleton"] = pack / SKELETON_DIR
    require_installed(pack)
    embeds = _encode_prompt(paths, prompt, progress=progress, cancel=cancel)
    if cancel and cancel():
        raise InterruptedError("cancelled")
    return _denoise(paths, image, embeds, denoise=denoise, steps=steps,
                    cfg=cfg, seed=seed, progress=progress, cancel=cancel)
