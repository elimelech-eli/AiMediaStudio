"""Adapter-specific local model catalog and verified downloads; never installs executable model code."""
import hashlib,json,os,shutil,threading,time,urllib.request,urllib.parse
from pathlib import Path
from workspace_store import atomic,digest,contained
import studio_downloads
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
CATALOG={
 'sfx-audioldm2':dict(engine='sound-effects',name='AudioLDM 2 · local sound effects',repo='cvssp/audioldm2',revision='c8e7e189d324425c05c4c2f81214041ef4107983',license='CC-BY-NC-SA-4.0',gpu_mib=4500),
 'cydonia-heretic-q4':dict(engine='writing',name='Cydonia Heretic · 24B · Q4_K_M',repo='mradermacher/Cydonia-24B-v4.3-heretic-GGUF',revision='7b7b06cf73df212fcbe9bc4385adf71afff2b4b0',file='Cydonia-24B-v4.3-heretic.Q4_K_M.gguf',license='See upstream Cydonia/Mistral license',gpu_mib=18000,chat_template='embedded'),
 'vision-qwen25-3b':dict(engine='vision',name='Qwen2.5-VL · 3B · Q4_K_M',repo='ggml-org/Qwen2.5-VL-3B-Instruct-GGUF',revision='5037fcf163dd95d1e41d1974465f0898ed108ca2',file='Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf',projector='mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf',license='See Qwen2.5-VL-3B upstream license',gpu_mib=5000,chat_template='embedded'),
 'rocinante-q4':dict(engine='writing',name='Rocinante-X · 12B · Q4_K_M',repo='bartowski/TheDrummer_Rocinante-X-12B-v1-GGUF',revision='4302599a9fecd0e250c3790d77a38f3bd791fdd4',file='TheDrummer_Rocinante-X-12B-v1-Q4_K_M.gguf',license='See upstream Mistral Nemo license',gpu_mib=9500,chat_template='embedded'),
 'hermes-q4':dict(engine='writing',name='Hermes 3 · 8B · Q4_K_M',repo='NousResearch/Hermes-3-Llama-3.1-8B-GGUF',revision='307a5dfb59aa38d88b6cfd32f44b8ad7c1da9fb8',file='Hermes-3-Llama-3.1-8B.Q4_K_M.gguf',license='Llama 3',gpu_mib=5500),
 'hermes-q5':dict(engine='writing',name='Hermes 3 · 8B · Q5_K_M',repo='NousResearch/Hermes-3-Llama-3.1-8B-GGUF',revision='307a5dfb59aa38d88b6cfd32f44b8ad7c1da9fb8',file='Hermes-3-Llama-3.1-8B.Q5_K_M.gguf',license='Llama 3',gpu_mib=7000),
 # The voice slots already run Qwen3-TTS (2026-01-22, Apache 2.0): these
 # repos ARE the Qwen3-TTS 12Hz family and the pinned qwen-tts package
 # (requirements-voice.txt) is its SDK; the names now say so.
 'voice-base-06':dict(engine='voice-read',name='Qwen3-TTS Base · 0.6B',repo='Qwen/Qwen3-TTS-12Hz-0.6B-Base',license='Apache 2.0',gpu_mib=2800),
 'voice-base-17':dict(engine='voice-read',name='Qwen3-TTS Base · 1.7B',repo='Qwen/Qwen3-TTS-12Hz-1.7B-Base',license='Apache 2.0',gpu_mib=4300),
 'voice-design-17':dict(engine='voice-design',name='Qwen3-TTS VoiceDesign · 1.7B',repo='Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign',license='Apache 2.0',gpu_mib=4300),
 'image-qwen':dict(engine='image',name='Qwen Image 2.1 Turbo · FreeVideo pack',license='See installed pack notices',managed=True),
 # Per-job Base DiT (PR #82): the pack's base (non-Turbo) Qwen DiT is
 # a MODE of the Qwen route, not a separate engine -- its file is the
 # image pack's optional 'dit' component (id 'image-dit-base' in
 # image_models.json groups.optional, downloaded via Settings ->
 # Images). This row exists so a job can NAME the mode through the
 # normal route (settings.model_id='image-dit-base'): CATALOG.get
 # succeeds, residency is the ManagedAdapter bookkeeping the
 # 'image-qwen' row gets (the engine Service loads the pack itself),
 # and the queue stamps the per-job DiT mode from this id alone.
 # Install state lives in image_optional() (the pack component), not
 # in an installed record here; plan() refuses it as managed, exactly
 # like 'image-qwen'. Turbo stays the default everywhere: the global
 # toggle (image_dit/set_image_dit), the STUDIO_IMAGE_DIT env
 # override and every model-less job are untouched.
 'image-dit-base':dict(engine='image',name='Qwen Image 2.1 Base · FreeVideo pack',license='See installed pack notices',managed=True),
 'video-h3':dict(engine='video',name='VDN-H3 · installed FreeVideo profile',license='See installed engine/model notices',managed=True),
 # HyperFlow H3 Flash (Video Rebirth, 2026-11-04): catalogued for tracking
 # only. The build is a GGUF for ComfyUI-style loaders; the Studio video
 # engine runs the VDN AdaLN FP8-slim format and has no GGUF loader, and
 # the vendor's offload testing used ~69 GB of system RAM against this
 # machine's 32 GB, so runtime viability is unverified. plan()/install()
 # refuse it with the reason in 'unsupported'; gpu_mib is the Q4_K_M
 # file size in MiB, not a measured runtime footprint.
 'video-h3-flash-gguf':dict(engine='video',name='HyperFlow H3 Flash · 14B · Q4_K_M GGUF (EXPERIMENTAL — unsupported)',repo='VideoRebirthAI/hyperflow-h3-flash',revision='6834923e1a9ca4d15a2349a622b6677bea1404cb',file='fl2va_gguf/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf',license='MiniMax H3 Community License',gpu_mib=8634,unsupported='HyperFlow H3 Flash is a GGUF build for ComfyUI-style loaders; the Studio video engine runs the VDN AdaLN FP8-slim format and has no GGUF loader, so this model cannot be downloaded or run here yet. Vendor offload testing also used ~69 GB of system RAM (this machine has 32 GB), so runtime viability is unverified. Catalogued for tracking only.'),
 # --- SDXL content pack (Pluggable Models PR 1 + content-pack step) ---
 # PR 1 landed the engine (studio_model_swap.SdxlAdapter), registry
 # and swap protocol with every SDXL row 'unsupported'. Eli's
 # decision at the checkpoint approval point (2026-12-24): TEST
 # BOTH checkpoints. Both are first-class rows below, selectable
 # per job via settings.model_id ('image-sdxl-realvis' /
 # 'image-sdxl-pony'), sharing the sdxl-diffusers adapter; each
 # carries its own loader options and prompt defaults. Every pin
 # (repo, revision, file, size, SHA256 via plan()) was verified
 # against the repo's own HF API listing on 2026-12-24. Downloads
 # happen ONLY through plan()/install() into the Studio data tree
 # at install time -- never at import, never in CI/tests.
 # gpu_mib is the fp16 runtime footprint under the adapter's
 # CPU-offload loader options, not the file size.
 # PONY SOURCE NOTE: the repo name circulated during PR 1 research,
 # 'AstraliteHeart/PonyDiffusionV6XL', does NOT resolve on HF (the
 # API answers its not-found error). The author's own repo is
 # 'AstraliteHeart/pony-diffusion-v6', pinned below; it ships
 # exactly one checkpoint file, v6.safetensors (6,938,041,050
 # bytes, SHA256 67ab2fd8ec439a89b3fedb15cc65f54336af163c7eb5e4f2
 # acc98f090a29b0b3). Pony's tag grammar is a declared per-entry
 # prompt-style option (prompt_defaults): style 'tags' with the
 # score prefix applied by the adapter when the entry's defaults
 # are in force -- explicit in this catalog, surfaced via
 # registry/info(), never silently hard-coded into user prompts.
 # The rating tag stays the job's own choice, not a default.
 'image-sdxl-realvis':dict(engine='image-sdxl',name='SDXL · RealVisXL V5.0 (photoreal)',repo='SG161222/RealVisXL_V5.0',revision='ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc',file='RealVisXL_V5.0_fp16.safetensors',license='CreativeML OpenRAIL++ (see upstream model card)',gpu_mib=6500,kind='image',adapter='sdxl-diffusers',precision='fp16',loader={'offload':'model-cpu-offload','text_encoders':'cpu'},component='checkpoint',prompt_styles=['natural','tags'],prompt_defaults={'style':'natural'}),
 'image-sdxl-pony':dict(engine='image-sdxl',name='SDXL · Pony Diffusion V6 XL (adherence)',repo='AstraliteHeart/pony-diffusion-v6',revision='5ec9c05863255568f1b59753e3838107befaa712',file='v6.safetensors',license='Fair AI Public License 1.0-SD (modified; see upstream model card — monetized inference prohibited without author permission)',gpu_mib=6500,kind='image',adapter='sdxl-diffusers',precision='fp16',loader={'offload':'model-cpu-offload','text_encoders':'cpu','clip_skip':2},component='checkpoint',prompt_styles=['tags','natural'],prompt_defaults={'style':'tags','prefix':'score_9, score_8_up, score_7_up, score_6_up, score_5_up, score_4_up'}),
 # FaceID weights no longer live in h94/IP-Adapter (verified
 # 2026-12-24: that repo's sdxl_models tree lists no FaceID file);
 # they are published from h94/IP-Adapter-FaceID, pinned below.
 # The Plus v2 component is TWO files: the adapter bin plus its
 # companion LoRA, which is part of the FaceID component itself
 # (diffusers loads Plus v2 with it) -- not a character LoRA; the
 # program's no-SDXL-LoRA scope is about identity/training LoRAs.
 # 'file' names the primary weights file (the installed record
 # path); 'files' pins the exact download set for plan().
 'image-sdxl-ipadapter-faceid':dict(engine='image-sdxl',name='SDXL · IP-Adapter FaceID Plus v2 (identity)',repo='h94/IP-Adapter-FaceID',revision='43907e6f44d079bf1a9102d9a6e56aef7a219bae',file='ip-adapter-faceid-plusv2_sdxl.bin',files=['ip-adapter-faceid-plusv2_sdxl.bin','ip-adapter-faceid-plusv2_sdxl_lora.safetensors'],license='Apache 2.0 (adapter code); checkpoint terms per model card',gpu_mib=1200,kind='image',adapter='sdxl-diffusers',precision='fp16',loader={'offload':'model-cpu-offload','text_encoders':'cpu'},component='ip-adapter-faceid'),
 # The DELUXE half of FaceID Plus v2 (PR: deluxe FaceID build,
 # Eli-approved 2026-12-24 after the plain projection's live
 # identity grip proved weak): the CLIP ViT-H/14 image encoder
 # whose penultimate hidden states the Plus projection's
 # resampler attends to (its clip_embeds -- the attribute
 # diffusers 0.40 never assigns; the adapter wires it per
 # reference job in studio_model_swap). SOURCE VERIFIED against
 # the repo's own HF API listing + the pinned config.json on
 # 2026-12-24: h94/IP-Adapter @ 018e4027, subfolder
 # models/image_encoder -- CLIPVisionModelWithProjection,
 # hidden_size 1280, 32 layers, patch 14, image 224 (the
 # clip_config declared below, asserted by the catalog tests).
 # The sibling sdxl_models/image_encoder was REJECTED as the
 # source: its config is hidden_size 1664 (the ViT-bigG text-side
 # tower), which the Plus proj_in (2048x1280) cannot consume.
 # 'files' pins exactly the pair CLIPVisionModelWithProjection
 # .from_pretrained consumes: models/image_encoder/config.json
 # (560 B) + models/image_encoder/model.safetensors
 # (2,528,373,448 B, sha256 6ca9667da1ca9e0b0f75e46bb030f7e01
 # 1f44f86cbfb8d5a36590fcd7507b030); total 2,528,374,008 B.
 # The folder ships NO preprocessor_config.json, so the adapter
 # builds its CLIPImageProcessor from the pinned config's
 # image_size + the standard CLIP normalization constants --
 # deterministic, no extra download. OPTIONAL component: SDXL
 # jobs resolve and run without it (the PR #67 plain-projection
 # downgrade stands); resolved_entry omits it from the resolved
 # components when no install record exists, and the adapter
 # records on every job which identity path it took. It runs
 # CPU-side and short-lived (encode once per reference, tokens
 # cached), never through ModelResidency, so gpu_mib=0 is
 # literal; its real footprint is system RAM (fp32 weights),
 # declared ram_mib.
 'image-sdxl-faceid-clip-vith':dict(engine='image-sdxl',name='SDXL · FaceID Plus CLIP ViT-H/14 image encoder (deluxe identity)',repo='h94/IP-Adapter',revision='018e402774aeeddd60609b4ecdb7e298259dc729',file='models/image_encoder/model.safetensors',files=['models/image_encoder/config.json','models/image_encoder/model.safetensors'],license='Apache 2.0 (adapter code); checkpoint terms per model card',gpu_mib=0,ram_mib=3072,kind='image',adapter='sdxl-diffusers',precision='fp32',loader={'offload':'cpu','runtime':'clip-image-encoder'},component='faceid-clip-encoder',optional=True,clip_config={'hidden_size':1280,'image_size':224,'patch_size':14,'num_hidden_layers':32,'projection_dim':1024}),
 # --- PuLID identity (PR #91, 2026-12-26): the SECOND SDXL
 # identity route, added beside FaceID under Eli's side-by-side
 # law -- FaceID's rows and paths are untouched, a job selects
 # exactly one route (settings.identity_route), and the study
 # behind the choice is research_notes/sdxl-proper-use-study-
 # 20261226-1103/report.md section 4.4 (PuLID: top-tier identity
 # with the least collateral damage of the tuning-free routes;
 # method 'fidelity', weight 1.0, window 0.0-1.0). Both rows are
 # OPTIONAL components (the deluxe FaceID CLIP precedent above):
 # SDXL jobs resolve and run without them, and a job that
 # SELECTS PuLID without them installed gets the adapter's
 # named 'not installed' refusal at job time -- never a crash,
 # never a silent fallback to FaceID. Both run CPU-side and
 # short-lived per job (the residency story is studio_pulid's
 # docstring), so gpu_mib=0 is literal, like the CLIP row; the
 # real footprints are system RAM, declared as ram_mib.
 # The adapter weights are the huchenlei conversion of the
 # official PuLID SDXL release into IP-Adapter format (the file
 # the reference port, cubiq/PuLID_ComfyUI, loads). SOURCE
 # VERIFIED against the repo's own HF API listing on
 # 2026-12-26: huchenlei/ipadapter_pulid @ 810eab2a, exactly one
 # weights file, ip-adapter_pulid_sdxl_fp16.safetensors,
 # 791,372,856 bytes, sha256 b258a5cd2c0c7d35f4d3e59909d764
 # 8498686afae4d0c74917e9c47d7704fbf5, license Apache 2.0 (the
 # repo's own cardData). plan() re-pins size+SHA from that same
 # listing at install time, as for every row.
 'image-sdxl-pulid':dict(engine='image-sdxl',name='SDXL · PuLID identity adapter (fidelity)',repo='huchenlei/ipadapter_pulid',revision='810eab2a6746efb73ed7f2502bf46b1c453d5cf1',file='ip-adapter_pulid_sdxl_fp16.safetensors',files=['ip-adapter_pulid_sdxl_fp16.safetensors'],license='Apache 2.0',gpu_mib=0,ram_mib=1024,kind='image',adapter='sdxl-diffusers',precision='fp16',loader={'offload':'cpu','runtime':'pulid-id-encoder'},component='pulid',optional=True),
 # The EVA-CLIP half of PuLID's encoder pair: EVA02-CLIP-L-14-
 # 336's vision tower produces the pooled feature and the 5
 # intermediate hidden states the IDEncoder consumes. SOURCE
 # VERIFIED against the repo's own HF API listing on
 # 2026-12-26: QuanSun/EVA-CLIP @ 11afd202, file
 # EVA02_CLIP_L_336_psz14_s6B.pt, 856,461,210 bytes, sha256
 # 84c3a17a228c567a155259b2245b0b59072bf7da510260a0a02ec54
 # de6d50b05, license MIT (the repo's cardData). The .pt is a
 # plain tensor state dict; the adapter loads it weights_only
 # (studio_pulid.load_eva_vision) -- arbitrary pickle execution
 # is never accepted. eva_config declares the architecture the
 # adapter asserts at construction (width/depth/embed from the
 # checkpoint's own shapes; a mismatch fails named there).
 'image-sdxl-pulid-eva-clip':dict(engine='image-sdxl',name='SDXL · PuLID EVA-CLIP L-14-336 image encoder',repo='QuanSun/EVA-CLIP',revision='11afd202f2ae80869d6cef18b1ec775e79bd8d12',file='EVA02_CLIP_L_336_psz14_s6B.pt',files=['EVA02_CLIP_L_336_psz14_s6B.pt'],license='MIT',gpu_mib=0,ram_mib=2048,kind='image',adapter='sdxl-diffusers',precision='fp32',loader={'offload':'cpu','runtime':'pulid-eva-clip'},component='pulid-eva-clip',optional=True,eva_config={'image_size':336,'patch_size':14,'width':1024,'depth':24,'embed_dim':768}),
 # A diffusers folder model: 'files' pins exactly the pair
 # ControlNetModel.from_pretrained consumes (config.json + the
 # weights bin) out of the repo's several weight files.
 'image-sdxl-controlnet-openpose':dict(engine='image-sdxl',name='SDXL · ControlNet OpenPose (pose)',repo='thibaud/controlnet-openpose-sdxl-1.0',revision='1db673ed3dad75181fcf2e24f827597fe34e97b7',files=['diffusion_pytorch_model.bin','config.json'],license='OpenRAIL++',gpu_mib=1400,kind='image',adapter='sdxl-diffusers',precision='fp16',loader={'offload':'model-cpu-offload','text_encoders':'cpu'},component='controlnet-openpose'),
 # --- Wan 2.2 TI2V-5B video plugin (Pluggable Models PR 2) ---
 # A first-class video plugin beside the H3 champion route (which
 # stays the 'video' engine default, untouched): engine 'video-wan',
 # adapter 'wan-diffusers' (studio_model_swap.WanAdapter), selected
 # per job via settings.model_id='video-wan22-ti2v-5b' under the
 # same one-resident swap protocol as SDXL.
 # SOURCE + QUANTIZATION DECISION (verified 2026-12-24 against the
 # repos' own HF API listings): the pin is the OFFICIAL diffusers
 # distribution, Wan-AI/Wan2.2-TI2V-5B-Diffusers @ b8fff731 --
 # 'files' pins exactly the 20 model files WanPipeline consumes
 # (transformer + text_encoder shards/indexes/configs, VAE,
 # tokenizer, scheduler, model_index), excluding assets/examples/
 # README. The distribution ships bf16 weights (DiT shards alone
 # are 19,999,224,632 bytes); there is NO official quantized
 # artifact, and the quantized builds that do exist are loader-
 # foreign here: GGUF quants (QuantStack/unsloth Wan2.2-TI2V-5B-
 # GGUF, Q4_K_M DiT 3,433,116,000 bytes) need a ComfyUI-GGUF-class
 # loader the Studio does not have -- the same reason the H3 Flash
 # GGUF row above is 'unsupported' -- and the FP8 single-file
 # builds (e.g. unsloth/Wan2.2-TI2V-5B-FP8's .pt) target the
 # original Wan/Comfy checkpoints format, not diffusers folders.
 # So fp8 is an ADAPTER-APPLIED, STORAGE-ONLY policy: the DiT
 # loads in bf16 and is then put under diffusers' layerwise
 # casting with fp8-e4m3 storage (weights rest in fp8, compute
 # runs in bf16), the umt5-xxl text encoder stays bf16 on CPU,
 # the VAE decodes tiled + sliced, and the pipeline runs under
 # sequential CPU offload (PR #88, below). CORRECTION (PR #89,
 # 2026-12-26): this note originally described the fp8 as "a
 # LOAD-TIME cast in the adapter: the DiT loads as fp8-e4m3".
 # That cast is what killed acceptance attempts five and six --
 # a whole-module fp8 load makes transformer.dtype report fp8,
 # the pinned pipeline propagates that dtype into its latents,
 # and no kernel on this card (Ampere) executes fp8: cuDNN
 # refused the patch_embedding convolution outright. The
 # checkpoint was never an fp8 build; fp8 is only ever how the
 # weights REST here, never the dtype they compute in. That is
 # the combination that makes the 5B an 8GB citizen; the honest
 # costs are the install size
 # (34,201,418,400 bytes total, mostly the bf16 DiT + umt5-xxl on
 # disk) and the segment envelope the adapter defaults to
 # (832x480, 121 frames = 5s @ 24fps -- the model's native 720p
 # does not fit 8GB alongside a resident anything). gpu_mib is
 # that load profile's footprint, not the file size. Downloads
 # happen ONLY through plan()/install() into the Studio data
 # tree at install time (a later approved step, like SDXL's) --
 # never at import, never in CI/tests.
 # OFFLOAD DECISION (PR #88, 2026-12-25): the loader originally
 # declared model CPU offload. Job 258b0fbf -- the first Wan job
 # to clear every earlier wall -- died NATIVELY inside that
 # hook's first-forward whole-module device move (py-spy stacks:
 # CpuOffload.pre_forward -> UserCpuOffloadHook.init_hook ->
 # PreTrainedModel.to() -> the CPU allocator's unhandled hard
 # error), and the process lived on as a zombie wearing
 # 'running'. No stronger residency exists to retreat to: the
 # fp8 DiT alone is ~9,536 MiB of weight bytes against the
 # card's 8,192 MiB. Sequential CPU offload hooks each submodule
 # individually -- the largest single device move is one
 # transformer block and no whole-model init move is ever
 # performed -- so the row now declares it, the adapter applies
 # only it (a loader dict naming model CPU offload for this
 # adapter is refused by name at load), and the derivation is
 # pinned in wan_pinned_api.json's offload_contract. gpu_mib
 # stays 6800: the conservative admission bound from the
 # original profile. PR #89 closes the measurement gap the
 # sentence used to end on: the Wan finish path now records
 # peak_vram_mib (the generation window's peak device
 # allocation) into every Wan job record, success and failure
 # alike, so the acceptance job's report is a filed number,
 # not an impression.
 # safety_mib 512 (Eli's ruling through the loop, 2026-12-27):
 # the residency-wide 1024 margin makes this row's swap gate
 # 7824 MiB -- all but 368 MiB of the card, which a live
 # Windows desktop (400-550 MiB of shell and idle backend)
 # cannot reliably give: the 2026-12-26/27 refire attempts
 # read 7574 / 7785 / 7646 MiB free and all failed, one by
 # 39 MiB, while the model's true footprint is the 6800 below
 # and a completed generation already ran inside it (attempt
 # 7, 2026-12-26). At 512 the gate is 7312 and every one of
 # those readings passes with headroom. The 512 is not zero:
 # gpu_mib is an admission estimate, not a measurement, and
 # the margin still guards the probe-to-load gap (an
 # nvidia-smi read is stale the moment it lands),
 # fragmentation, and desktop jitter. Only this row declares
 # it; every other row keeps the global margin, side by side
 # -- the SDXL rows (7524 with it) pass in practice and stay
 # untouched.
 'video-wan22-ti2v-5b':dict(engine='video-wan',name='Wan 2.2 TI2V · 5B · official bf16 (fp8 storage-only)',repo='Wan-AI/Wan2.2-TI2V-5B-Diffusers',revision='b8fff7315c768468a5333511427288870b2e9635',files=['model_index.json','scheduler/scheduler_config.json','text_encoder/config.json','text_encoder/model-00001-of-00003.safetensors','text_encoder/model-00002-of-00003.safetensors','text_encoder/model-00003-of-00003.safetensors','text_encoder/model.safetensors.index.json','tokenizer/special_tokens_map.json','tokenizer/spiece.model','tokenizer/tokenizer.json','tokenizer/tokenizer_config.json','transformer/config.json','transformer/diffusion_pytorch_model-00001-of-00005.safetensors','transformer/diffusion_pytorch_model-00002-of-00005.safetensors','transformer/diffusion_pytorch_model-00003-of-00005.safetensors','transformer/diffusion_pytorch_model-00004-of-00005.safetensors','transformer/diffusion_pytorch_model-00005-of-00005.safetensors','transformer/diffusion_pytorch_model.safetensors.index.json','vae/config.json','vae/diffusion_pytorch_model.safetensors'],license='Apache 2.0',gpu_mib=6800,safety_mib=512,kind='video',adapter='wan-diffusers',precision='bf16+fp8-e4m3-storage',loader={'offload':'sequential-cpu-offload','text_encoders':'cpu','transformer_dtype':'fp8-e4m3','vae_tiling':True,'vae_slicing':True},component='checkpoint',prompt_styles=['natural']),
 # --- Auditor semantic stage VLM (Pluggable Models PR 3) ---
 # A small quantized VLM that answers the per-character audit
 # checklist (studio_audit_semantic) as the PC auditor's semantic
 # stage, beside its geometry/identity checks. NOT a generation
 # model: role='audit', its engine key 'vision-audit' is claimed
 # by no generation surface and appears in no DEFAULTS selection,
 # select() refuses it outright, and its adapter key 'vlm-audit'
 # is deliberately NOT registered with the swap protocol
 # (studio_model_swap.default_adapters) -- a generation job naming
 # this id fails clean in residency instead of loading anything.
 # It is also a SEPARATE install from 'vision-qwen25-3b' above
 # (same repo/revision/files, verified against the repo's own HF
 # API listing 2026-12-24): the chat vision model is user-
 # selectable and swappable, the audit stage needs a pinned model
 # whose behaviour cannot change because someone re-pointed chat.
 # PINS (ggml-org/Qwen2.5-VL-3B-Instruct-GGUF @ 5037fcf1):
 # Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf 1,929,901,056 B sha256
 # d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12;
 # mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf 844,757,728 B sha256
 # 980c9b2f78c04e6cff93d277ada09e768394f112d75db3b4e9dea8a69f9fb904.
 # Total download 2,774,658,784 B (~2.58 GiB) via plan()/install()
 # (the detached worker since the Downloads PR) -- a future
 # approved step, like every other pack; this PR downloads nothing.
 # RESIDENCY: CPU-only inference via the conversation engine's
 # llama.cpp CPU runtime (the build the chat vision route already
 # forces to CPU mode), started by the auditor at audit time and
 # killed when the audit ends. gpu_mib=0 is literal: the stage
 # never touches VRAM, never joins ModelResidency, and cannot
 # contend with a resident generation model; its real footprint
 # is system RAM (~2.6 GiB weights + KV cache, declared ram_mib).
 'audit-vlm-qwen25-3b':dict(engine='vision-audit',name='Auditor VLM · Qwen2.5-VL 3B · Q4_K_M (semantic audit stage)',repo='ggml-org/Qwen2.5-VL-3B-Instruct-GGUF',revision='5037fcf163dd95d1e41d1974465f0898ed108ca2',file='Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf',projector='mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf',license='Apache 2.0',gpu_mib=0,kind='vision',adapter='vlm-audit',role='audit',precision='gguf-q4_k_m',loader={'offload':'cpu-only','runtime':'llama.cpp'},ram_mib=4096,chat_template='embedded'),
}
# --- Pluggable-model registry (PR 1) ---
# Every catalog entry normalizes to one registry shape: id, kind,
# adapter (engine adapter key), paths (on-disk file(s) the entry
# names, relative to its install folder), vram_mib, precision and
# loader options. NAMING DECISION: the catalog's long-standing
# footprint field is gpu_mib and every existing consumer (queue GPU
# gate, settings, shell) reads it, so gpu_mib stays canonical and
# vram_mib is its registry alias -- registry_entry() always emits
# both, always equal. The spec's 'vram_mib' and the catalog's
# 'gpu_mib' are the same number; nothing was renamed under existing
# consumers.
ENGINE_KIND={'image':'image','image-sdxl':'image','video':'video','video-wan':'video','voice-read':'voice','voice-design':'voice','sound-effects':'voice','vision':'vision','vision-audit':'vision','writing':'writing'}
def _precision(entry):
 if entry.get('precision'):return entry['precision']
 text=(entry.get('file') or '')+' '+(entry.get('name') or '')
 for token in ('Q4_K_M','Q5_K_M','Q8_0','Q4','Q5'):
  if token in text:return 'gguf-'+token.lower()
 if entry.get('managed'):return 'managed-pack'
 return 'unknown'
def registry_entry(id,entry=None):
 entry=CATALOG[id] if entry is None else entry
 paths=[p for p in (entry.get('file'),entry.get('projector')) if p]
 components={}
 for cid,centry in CATALOG.items():
  if centry.get('engine')==entry.get('engine') and centry.get('component') and centry.get('component')!='checkpoint':
   components[centry['component']]=cid
 return dict(id=id,kind=entry.get('kind') or ENGINE_KIND.get(entry['engine'],'writing'),engine=entry['engine'],adapter=entry.get('adapter') or entry['engine'],role=entry.get('role'),paths=paths,components=components,vram_mib=entry.get('vram_mib',entry.get('gpu_mib')),gpu_mib=entry.get('gpu_mib'),safety_mib=entry.get('safety_mib'),precision=_precision(entry),loader=entry.get('loader') or {'offload':'managed' if entry.get('managed') else 'none'},prompt_styles=entry.get('prompt_styles') or ['natural'],prompt_defaults=entry.get('prompt_defaults'),unsupported=entry.get('unsupported'))
def registry():
 return [registry_entry(id) for id in CATALOG]
DEFAULTS={'writing':'hermes-q4','voice-read':'voice-base-06','voice-design':'voice-design-17','image':'image-qwen','video':'video-h3'}
class SafeRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,req,fp,code,msg,headers,newurl):
  parsed=urllib.parse.urlparse(newurl);host=parsed.hostname or ''
  source=urllib.parse.urlparse(req.full_url).hostname or ''
  # A redirect may stay on the source's own property -- the host itself or a
  # subdomain of its registrable domain: both approved sources serve large
  # files from CDN subdomains (HF's LFS/xethub hosts; ModelScope's likewise,
  # whose spiece.model redirect this check refused, so that pinned skeleton
  # row could never install). Downloads are still verified against their
  # pinned size+SHA256 before anything lands, so this check only has to keep
  # the fetch from wandering off the source's own domain or off https.
  domain='.'.join(source.split('.')[-2:]) if source.count('.') else source
  own=bool(source) and (host==source or host.endswith('.'+domain))
  if parsed.scheme!='https' or not (own or host=='huggingface.co' or host.endswith(('.huggingface.co','.hf.co','.xethub.hf.co'))):raise ValueError('Unapproved model download redirect')
  return super().redirect_request(req,fp,code,msg,headers,newurl)
class Models:
 def __init__(self,root,busy=lambda:False,opener=None):
  self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.path=self.root/'registry.json';self.lock=threading.RLock();self.busy=busy;self.opener=opener or urllib.request.build_opener(SafeRedirect());self.cancel=threading.Event();self.download=None;self.worker=None;self.verification=None
  try:self.state=json.loads(self.path.read_text(encoding='utf-8'))
  except FileNotFoundError:self.state=dict(selected=DEFAULTS.copy(),installed={})
  defaults={'hermes-q4':PROJECT/'conversation-engine/models/Hermes-3-Llama-3.1-8B.Q4_K_M.gguf','voice-base-06':PROJECT/'media-runtime/voice/models/Base','voice-design-17':PROJECT/'media-runtime/voice/models/VoiceDesign','image-qwen':ROOT/'runtime/models/vdn/image_gen','video-h3':ROOT/'runtime/models/vdn/h3-base'}
  for id,path in defaults.items():
   if path.exists() and id not in self.state['installed']:
    record=dict(path=str(path),verified=True,origin='previously verified project installer',adapter=CATALOG[id]['engine'])
    if id=='hermes-q4':record.update(json.loads((PROJECT/'conversation-engine/installation.json').read_text(encoding='utf-8')));record['path']=str(path)
    self.state['installed'][id]=record
  self.recover_removal()
  for id,entry in CATALOG.items():
   record=self.state['installed'].get(id)
   if record is not None and Path(record.get('path') or '').exists():continue
   # Voice Fix PR: a record whose path no longer exists must not stay
   # authoritative. On 2026-12-24 the live registry marked
   # voice-base-06 installed at a folder on the wrong root while the
   # verified publication sat under this root; selected() handed the
   # dead path to the voice job, which died on it. The verified
   # publication under THIS root is the verifiable truth (the same
   # source the recovery scan always used): re-resolve from it, and
   # if there is none, drop the record -- the row is not installed,
   # and claiming otherwise is how the defect stayed invisible.
   recovered=self._recovered_record(id,entry)
   if recovered is not None:self.state['installed'][id]=recovered
   elif record is not None:del self.state['installed'][id]
  if 'vision-qwen25-3b' in self.state['installed']:self.state['selected'].setdefault('vision','vision-qwen25-3b')
  if 'sfx-audioldm2' in self.state['installed']:self.state['selected'].setdefault('sound-effects','sfx-audioldm2')
  atomic(self.path,self.state)
  status=self.root/'download-state.json'
  if status.exists():
   self.download=json.loads(status.read_text(encoding='utf-8'))
   if self.download.get('state')=='downloading':self.download['state']='complete' if self.download.get('id') in self.state['installed'] else 'interrupted'
  self._sync_downloads()
 _download=None
 @property
 def download(self):
  # Downloads PR: every read syncs from the worker's status file
  # first, so surfaces that poll models.download (settings, hub
  # busy/pins) see the detached worker's truth, not a stale snapshot.
  self._sync_downloads()
  return self._download
 @download.setter
 def download(self,value):self._download=value
 def _download_busy(self):
  """A download is in flight when the local-import thread runs
  (the one remaining in-process path) or the detached worker
  reports an active download under a live heartbeat (Downloads
  PR; optional components ride the worker since PR #79)."""
  if self.worker and self.worker.is_alive():return True
  return studio_downloads.downloads_active(self.root)
 def _sync_downloads(self):
  """Downloads PR: truth about downloads lives in the worker's
  status file (download-worker-state.json), judged by download id +
  the installed flag -- never by the legacy aggregate state, which
  read 'complete' from a previous download while idle. Syncing
  adopts worker-finalized installs from registry.json into memory
  and mirrors the latest download row for the settings surfaces."""
  with self.lock:
   try:disk=json.loads(self.path.read_text(encoding='utf-8'))
   except (OSError,ValueError):disk=None
   if isinstance(disk,dict):
    for id,record in (disk.get('installed') or {}).items():
     if id not in self.state['installed']:self.state['installed'][id]=record
    # The worker also writes optional_verified records (PR #79:
    # optional components finalize in the worker); adopt them so
    # image_optional() sees a worker-completed install without a
    # backend restart.
    for oid,sha in (disk.get('optional_verified') or {}).items():
     self.state.setdefault('optional_verified',{})[oid]=sha
   latest=studio_downloads.latest_download(self.root)
   if latest:
    row=dict(latest)
    if row.get('state') in studio_downloads.ACTIVE_STATES and not studio_downloads.worker_alive(self.root):
     row['state']='complete' if row.get('id') in self.state['installed'] else 'interrupted'
    current=self.__dict__.get('_download')
    # Mirror the worker row unless an in-process download (local
    # import) is the newer story.
    if current is None or current.get('download_id')==row.get('download_id') or not (self.worker and self.worker.is_alive()) and (row.get('finished') or row.get('started') or 0)>=(current.get('started') or 0):
     self._download=row
 def info(self):
  self._sync_downloads()
  return dict(image_optional=self.image_optional(),image_te=self.image_te(),image_dit=self.image_dit(),catalog=[dict(id=id,**{**{k:v for k,v in registry_entry(id,entry).items() if k!='id'},**entry},installed=id in self.state['installed'],available=(id in self.state['installed'] and self.state['installed'][id].get('verified',False) and Path(self.state['installed'][id]['path']).exists() and (not entry.get('projector') or (Path(self.state['installed'][id]['path']).parent/entry['projector']).is_file())),selected=self.state['selected'].get(entry['engine'])==id) for id,entry in CATALOG.items()],selected=self.state['selected'],download=dict(self.download) if self.download else None,verification=self.verification,free_disk_bytes=shutil.disk_usage(self.root).free,storage=str(self.root))
 def selected(self,engine):
  id=self.state['selected'][engine];record=self.state['installed'].get(id)
  # Fail clean, here, with the model and the path named -- never hand
  # a job a path that does not exist and let it die deep inside a
  # worker (the 2026-12-24 voice-base-06 failure mode).
  if record is None:raise ValueError('Selected model %s is not installed; install it in Settings → Models first' % id)
  if not Path(record['path']).exists():raise ValueError('Selected model %s resolves to %s, which does not exist; reinstall it in Settings → Models or re-run Install-Studio.ps1' % (id,record['path']))
  reg=registry_entry(id);return dict(projector=str(Path(record['path']).parent/CATALOG[id]['projector']) if CATALOG[id].get('projector') else None,id=id,path=record['path'],verified=record.get('verified',False),bytes=record.get('bytes'),sha256=record.get('sha256'),revision=record.get('revision'),gpu_mib=CATALOG[id].get('gpu_mib'),vram_mib=reg['vram_mib'],kind=reg['kind'],adapter=reg['adapter'],precision=reg['precision'],loader=reg['loader'],name=CATALOG[id]['name'],chat_template=CATALOG[id].get('chat_template','chatml'))
 def resolved_entry(self,id):
  """Generation-time wiring (content-pack step): the registry entry
  for an SDXL checkpoint with every catalog id replaced by the
  installed file path from this root's install records (the Studio
  data tree). paths becomes the checkpoint's own installed path;
  each declared component (IP-Adapter FaceID, OpenPose ControlNet)
  resolves to its component row's installed path. Strict: a
  component that is not installed, or whose installed file is gone,
  raises ValueError naming the component and its catalog id, so the
  caller fails the job clean before any load -- nothing ever falls
  back to a catalog id or a guessed path. The one exception is a
  component row marked optional (the deluxe FaceID CLIP encoder):
  with no install record it is OMITTED from the resolved components
  -- the adapter reads the omission as 'deluxe unavailable' and
  records the fallback identity path on the job; a record whose
  file is gone still raises. Non-SDXL entries (and
  non-checkpoint SDXL rows) return the plain registry entry; their
  adapters manage their own packs exactly as before."""
  reg=registry_entry(id)
  if reg.get('adapter')!='sdxl-diffusers' or CATALOG[id].get('component')!='checkpoint':return reg
  def installed_path(cid,component):
   record=self.state['installed'].get(cid)
   if not record:
    # An OPTIONAL component (the deluxe FaceID CLIP encoder) is
    # simply absent from the resolved entry when it has no
    # install record: the adapter reads that absence as 'deluxe
    # unavailable' and takes the named fallback path. A record
    # that exists but whose file is gone is a corrupt install
    # and still fails strict, optional or not.
    if CATALOG[cid].get('optional'):return None
    raise ValueError('SDXL component not installed: %s (%s) — install it in Settings → Models' % (component,cid))
   path=Path(record['path'])
   if not path.exists():raise ValueError('SDXL component file missing: %s (%s) at %s' % (component,cid,path))
   return str(path)
  reg=dict(reg);reg['paths']=[installed_path(id,'checkpoint')]
  reg['components']={name:path for name,cid in reg['components'].items() if (path:=installed_path(cid,name)) is not None}
  return reg
 def resolved_wan_entry(self,id):
  """Generation-time wiring for the Wan 2.2 plugin (PR 2): the
  registry entry with paths resolved to the model's installed
  folder in the data tree (the row is a diffusers folder model --
  its installed record path IS the folder WanPipeline loads).
  Strict, like resolved_entry: not installed, or the folder gone,
  raises ValueError naming the model, so the queue fails the job
  clean before any load. Called by studio_queue._ensure_model for
  adapter 'wan-diffusers' checkpoint rows."""
  reg=registry_entry(id)
  record=self.state['installed'].get(id)
  if not record:raise ValueError('Wan 2.2 model not installed: %s — install it in Settings → Models' % id)
  path=Path(record['path'])
  if not path.exists():raise ValueError('Wan 2.2 model folder missing: %s at %s' % (id,path))
  reg=dict(reg);reg['paths']=[str(path)]
  return reg
 def select(self,id):
  with self.lock:
   if CATALOG.get(id,{}).get('role')=='audit':raise ValueError('%s is an audit-stage model, not a selectable generation model' % id)
   if self.busy() or self._download_busy() or self.download and self.download['state']=='downloading':raise ValueError('Wait for active jobs/downloads before switching models')
   if id not in CATALOG or id not in self.state['installed']:raise ValueError('Install and verify this compatible model first')
   if not Path(self.state['installed'][id]['path']).exists():raise ValueError('Installed model path is missing')
   if not self.state['installed'][id].get('verified'):self.verify_recovered(id)
   self.state['selected'][CATALOG[id]['engine']]=id;atomic(self.path,self.state);return self.info()
 def fetch_json(self,url):
  with self.opener.open(url,timeout=30) as r:return json.loads(r.read(8*1024*1024))
 def plan(self,id):
  entry=CATALOG.get(id)
  if entry and entry.get('unsupported'):raise ValueError(entry['unsupported'])
  cached=self.root/'plans'/(str(id)+'.json')
  if id in CATALOG and cached.is_file():return json.loads(cached.read_text(encoding='utf-8'))
  if id not in CATALOG:raise ValueError('Unsupported model')
  entry=CATALOG[id]
  if entry.get('managed'):raise ValueError('This engine uses its installed managed pack; a different architecture needs an adapter')
  api='https://huggingface.co/api/models/'+entry['repo'];revision=entry.get('revision')
  meta=self.fetch_json(api+('/revision/'+revision if revision else '')+'?blobs=true');revision=meta['sha'];rows=[]
  wanted=entry.get('files')
  for file in meta['siblings']:
   name=file['rfilename']
   if wanted is not None and name not in wanted:continue
   if wanted is None and entry.get('file') and name not in (entry['file'],entry.get('projector')):continue
   if wanted is None and not entry.get('file') and Path(name).suffix.lower() not in ('.safetensors','.json','.txt','.md','.model'):continue
   if name.startswith('/') or '\\' in name or '..' in Path(name).parts or ':' in name:raise ValueError('Unsafe remote model filename')
   lfs=file.get('lfs') or {};size=lfs.get('size',file.get('size'));sha=lfs.get('sha256') or lfs.get('oid');blob=file.get('blobId')
   if not isinstance(size,int) or size<0 or not (sha or blob):raise ValueError('Repository did not supply a verifiable file manifest')
   rows.append(dict(file=name,bytes=size,sha256=sha,blob=blob,url='https://huggingface.co/'+entry['repo']+'/resolve/'+revision+'/'+urllib.parse.quote(name,safe='/')))
  if wanted is not None:
   missing=[name for name in wanted if name not in {row['file'] for row in rows}]
   if missing:raise ValueError('Pinned files missing from the repository: '+', '.join(missing))
  if not rows:raise ValueError('No compatible model files found')
  rows.sort(key=lambda row:row['file']!=entry.get('file'))
  if entry.get('projector') and not any(row['file']==entry['projector'] for row in rows):raise ValueError('Vision projector is missing from the repository')
  plan=dict(id=id,revision=revision,files=rows,bytes=sum(x['bytes'] for x in rows),license=entry['license'],name=entry['name']);atomic(cached,plan);return plan
 def install(self,plan,source=None,cleanup_source=False,workspace=None):
  # Source is an app-owned upload containing an exact official GGUF; public API never accepts filesystem paths.
  with self.lock:
   id=plan['id']
   entry=CATALOG.get(id)
   if entry and entry.get('unsupported'):raise ValueError(entry['unsupported'])
   if source and len(plan['files'])!=1:raise ValueError('This model requires multiple files; use the verified download')
   if id in self.state['installed']:raise ValueError('Model is already installed; its active copy is never overwritten')
   if shutil.disk_usage(self.root).free<plan['bytes']+128*1024**2:raise ValueError('Not enough storage for this model')
   if source:
    # Local import only: an app-owned upload, copied + verified in
    # this process (no network). Unchanged pre-PR behavior.
    if self.busy() or self._download_busy() or self.download and self.download['state']=='downloading':raise ValueError('Wait for the active job/download')
    self.cancel.clear();self.download=dict(id=id,state='downloading',done=0,total=plan['bytes'],started=time.time(),workspace=workspace)
    atomic(self.root/'download-plan.json',plan);atomic(self.root/'download-state.json',self.download)
    self.worker=threading.Thread(target=self._install,args=(plan,source,cleanup_source),daemon=True);self.worker.start();return self.download
   # Network download (Downloads PR): enqueue the verified manifest
   # for the DETACHED worker and return immediately -- no download
   # I/O happens in the backend process, a backend restart cannot
   # kill the download, and generation jobs are never blocked by it.
   # If the worker is not installed this fails loudly with the
   # remedy; there is deliberately no in-process fallback.
   if not studio_downloads.worker_script().is_file():
    raise ValueError('Download worker is not installed (%s is missing) -- run Update-Studio.ps1 / the Studio installer first; downloads are never run inside the Studio process' % studio_downloads.worker_script())
   manifest=dict(plan);manifest['file']=entry.get('file') if entry else None;manifest['engine']=entry['engine'] if entry else None
   row=studio_downloads.enqueue(self.root,manifest,workspace=workspace)
   studio_downloads.ensure_worker(self.root)
   self.download=dict(row);return dict(row)
 def _install(self,plan,source,cleanup_source=False):
  id=plan['id'];stage=self.root/(id+'.partial');stage.mkdir(exist_ok=True)
  try:
   for row in plan['files']:
    path=contained(stage,stage/row['file']);path.parent.mkdir(parents=True,exist_ok=True)
    sha=hashlib.sha256();git=hashlib.sha1();git.update(('blob '+str(row['bytes'])+'\0').encode())
    incoming=Path(source).open('rb') if source else self.opener.open(row['url'],timeout=30)
    with incoming,path.open('wb') as outgoing:
     for block in iter(lambda:incoming.read(1024*1024),b''):
      if self.cancel.is_set():raise InterruptedError('Model download cancelled')
      outgoing.write(block);sha.update(block);git.update(block);self.download['done']+=len(block)
     outgoing.flush();os.fsync(outgoing.fileno())
    if path.stat().st_size!=row['bytes'] or (row.get('sha256') and sha.hexdigest()!=row['sha256']) or (not row.get('sha256') and git.hexdigest()!=row['blob']):raise ValueError('Model checksum or size verification failed')
   target=self.root/id
   if target.exists():raise ValueError('Model destination already exists; no overwrite performed')
   atomic(stage/'verified-model.json',plan);os.replace(stage,target)
   entry=CATALOG[id];model_path=target/entry['file'] if entry.get('file') else target
   record=dict(path=str(model_path),verified=True,revision=plan['revision'],adapter=entry['engine'],bytes=plan['files'][0]['bytes'] if entry.get('file') else plan['bytes'],sha256=plan['files'][0].get('sha256') if entry.get('file') else None)
   with self.lock:self.state['installed'][id]=record;atomic(self.path,self.state)
   self.download['state']='complete'
   if source and cleanup_source:Path(source).unlink(missing_ok=True)
  except InterruptedError:self.download['state']='cancelled'
  except Exception as exc:self.download.update(state='failed',error=str(exc))
  finally:atomic(self.root/'download-state.json',self.download)
 def cancel_download(self):
  self.cancel.set()
  # Downloads PR: a worker download is cancelled via its signal
  # file; the worker stops between chunks and KEEPS the partial, so
  # a later download of the same model resumes where this stopped.
  studio_downloads.request_cancel(self.root)
  return {'ok':True}

 def clear_partial(self):
  with self.lock:
   self._sync_downloads()
   if not self.download or self._download_busy() or self.download['state']=='downloading':raise ValueError('No inactive model download to clean')
   id=self.download['id']
   if id.startswith('image-optional:'):
    row=self._optional_row(id.split(':',1)[1]);partial=self._optional_target(row).with_suffix('.partial')
    if partial.exists():partial.unlink()
    # PR #79: the partial now stages in the worker's folder too.
    stage=contained(self.root,self.root/('image-optional-'+row['id']+'.partial'))
    if stage.exists():shutil.rmtree(stage)
    return {'ok':True}
   if id not in CATALOG:raise ValueError('Unknown staged model')
   stage=contained(self.root,self.root/(id+'.partial'))
   if stage.exists():shutil.rmtree(stage)
   return {'ok':True}
 def remove(self,id):
  with self.lock:
   if self.busy() or id in self.state['selected'].values():raise ValueError('Selected/active models cannot be removed')
   if id not in self.state['installed'] or id not in CATALOG:raise ValueError('Unknown installed model')
   folder=contained(self.root,self.root/id)
   if not (folder/'verified-model.json').exists():raise ValueError('Original managed models are retained; only downloaded models can be removed here')
   atomic(self.root/'removal.json',{'id':id,'state':'removing'});self.state['installed'].pop(id,None);atomic(self.path,self.state);shutil.rmtree(folder);atomic(self.root/'removal.json',{'id':id,'state':'complete'});return {'ok':True}

 def recover_removal(self):
  marker=self.root/'removal.json'
  if not marker.exists():return
  removal=json.loads(marker.read_text(encoding='utf-8'));id=removal.get('id')
  if removal.get('state')!='removing':return
  if id not in CATALOG or id in self.state['selected'].values():raise ValueError('Pending removal conflicts with the selected model; no file removed')
  folder=contained(self.root,self.root/id)
  if folder.exists():shutil.rmtree(folder)
  self.state['installed'].pop(id,None);atomic(self.path,self.state);removal['state']='complete';atomic(marker,removal)
 def _recovered_record(self,id,entry):
  """The install record implied by the verified publication under
  this root (<root>/<id>/verified-model.json), or None when there is
  no usable publication. The record starts unverified: select()
  checksum-verifies it via verify_recovered before activation."""
  folder=self.root/id;manifest=folder/'verified-model.json'
  if not manifest.is_file():return None
  plan=json.loads(manifest.read_text(encoding='utf-8'))
  if plan.get('id')!=id:return None
  model_path=folder/entry['file'] if entry.get('file') else folder
  return dict(path=str(model_path),verified=False,revision=plan.get('revision'),adapter=entry['engine'],bytes=plan['files'][0]['bytes'] if entry.get('file') else plan['bytes'],sha256=plan['files'][0].get('sha256') if entry.get('file') else None,origin='Recovered publication; verification required before activation')
 def verify_installation(self):
  """Install-time catalog self-check (Voice Fix PR), run by
  Install-Studio.ps1 via the CLI below: every catalog row this root
  marks installed must have its declared files present, at the
  declared sizes, at the resolved path. Returns named problems;
  empty means clean. Presence + size only -- the checksum proof
  stays with verify_recovered at select() time, so this check is
  cheap enough to run on every install. This is the check that
  would have caught the 2026-12-24 voice-base-06 defect (marked
  installed at a nonexistent folder on another root) at install
  time instead of inside a voice job."""
  problems=[]
  for id,record in sorted(self.state['installed'].items()):
   path=Path(record.get('path') or '')
   if not path.exists():
    problems.append('%s: installed path does not exist: %s' % (id,path))
    continue
   if id not in CATALOG:continue
   folder=self.root/id;manifest=folder/'verified-model.json'
   if not manifest.is_file():continue
   plan=json.loads(manifest.read_text(encoding='utf-8'))
   if plan.get('id')!=id:continue
   for row in plan.get('files') or []:
    file=folder/row['file']
    if not file.is_file():problems.append('%s: declared file missing: %s' % (id,file))
    elif file.stat().st_size!=row['bytes']:problems.append('%s: declared file is %d bytes, expected %d: %s' % (id,file.stat().st_size,row['bytes'],file))
  return problems
 def verify_recovered(self,id):
  self.verification=id
  try:
   folder=contained(self.root,self.root/id);plan=json.loads((folder/'verified-model.json').read_text(encoding='utf-8'))
   for row in plan['files']:
    file=contained(folder,folder/row['file'])
    if not file.is_file() or file.stat().st_size!=row['bytes']:raise ValueError('Recovered model is incomplete; do not activate it')
    if row.get('sha256'):
     if digest(file)!=row['sha256']:raise ValueError('Recovered model checksum mismatch')
    else:
     h=hashlib.sha1();h.update(('blob '+str(row['bytes'])+'\0').encode());h.update(file.read_bytes())
     if h.hexdigest()!=row['blob']:raise ValueError('Recovered model metadata mismatch')
   self.state['installed'][id]['verified']=True;atomic(self.path,self.state)
  finally:self.verification=None

 # --- Optional image-pack components (e.g. Heretic text encoder) ---
 # Catalog source of truth is the image pack's image_models.json groups.optional;
 # files land inside the installed image pack, verified against pinned size+SHA256.
 def _image_pack(self):
  record=self.state['installed'].get('image-qwen')
  return Path(record['path']) if record and record.get('path') else ROOT/'runtime/models/vdn/image_gen'
 def _optional_catalog(self):
  try:spec=json.loads((ROOT/'FreeVideo/freevideo_engine/image_gen/image_models.json').read_text(encoding='utf-8'))
  except (OSError,ValueError):return []
  return [row for row in spec.get('groups',{}).get('optional',[]) if row.get('id')]
 def _optional_row(self,id):
  for row in self._optional_catalog():
   if row['id']==id:return row
  raise ValueError('Unsupported optional model')
 def _optional_target(self,row):
  return contained(self._image_pack(),self._image_pack()/row['file'])
 def optional_target(self,id):
  # The public read of _optional_target for consumers outside
  # the download machinery (the face-parsing resolver): where
  # an optional component's file lives IF its row exists.
  return self._optional_target(self._optional_row(id))
 def image_optional(self):
  rows=[]
  for row in self._optional_catalog():
   target=self._optional_target(row);partial=target.with_suffix('.partial')
   installed=target.is_file() and target.stat().st_size==row['bytes']
   status='installed' if installed else 'size-mismatch' if target.is_file() else 'partial' if partial.is_file() else 'not-installed'
   rows.append(dict(id=row['id'],name=row.get('name',row['file']),license=row.get('license',''),description=row.get('description',''),component=row.get('component'),bytes=row['bytes'],sha256=row.get('sha256'),status=status,installed=installed,verified=installed and self.state.get('optional_verified',{}).get(row['id'])==row.get('sha256'),partial_bytes=partial.stat().st_size if partial.is_file() else 0))
  return rows
 def image_te(self):
  env=os.environ.get('STUDIO_IMAGE_TE','').strip().lower()
  return dict(mode=env or self.state.get('image_te','stock'),persisted=self.state.get('image_te','stock'),env_override=env or None)
 def set_image_te(self,mode):
  with self.lock:
   if mode not in ('stock','heretic'):raise ValueError('Text encoder must be stock or heretic')
   if self.busy() or self._download_busy():raise ValueError('Wait for active jobs/downloads before switching the text encoder')
   if mode=='heretic':
    row=next((r for r in self.image_optional() if r['component']=='text_encoder'),None)
    if not row or not row['installed']:raise ValueError('Download the Heretic text encoder first (Settings → Images)')
    if not row['sha256']:raise ValueError('Heretic encoder has no pinned SHA256; refusing to enable unverified weights')
   self.state['image_te']=mode;atomic(self.path,self.state)
   pack=self._image_pack();pack.mkdir(parents=True,exist_ok=True);atomic(pack/'te-choice.json',dict(mode=mode))
   return self.info()
 def image_dit(self):
  env=os.environ.get('STUDIO_IMAGE_DIT','').strip().lower()
  return dict(mode=env or self.state.get('image_dit','turbo'),persisted=self.state.get('image_dit','turbo'),env_override=env or None)
 def set_image_dit(self,mode):
  with self.lock:
   if mode not in ('turbo','base'):raise ValueError('DiT must be turbo or base')
   if self.busy() or self._download_busy():raise ValueError('Wait for active jobs/downloads before switching the DiT')
   if mode=='base':
    row=next((r for r in self.image_optional() if r['id']=='image-dit-base'),None)
    if not row or not row['installed']:raise ValueError('Download the base DiT first (Settings → Images)')
    if not row['sha256']:raise ValueError('Base DiT has no pinned SHA256; refusing unverified weights')
   self.state['image_dit']=mode;atomic(self.path,self.state)
   pack=self._image_pack();pack.mkdir(parents=True,exist_ok=True);atomic(pack/'dit-choice.json',dict(mode=mode))
   return self.info()
 def download_optional(self,id):
  # Detached-worker path (PR #79, audit 3.2): optional image-pack
  # components ride the SAME worker as every model download --
  # resumable, size+sha256 verified, bandwidth-capped, surviving
  # backend restarts -- instead of the in-process thread this method
  # used to spawn (the PR #61 leftover: it could stall or die with
  # the backend and needed an agent to notice). The user-visible
  # behavior is unchanged (request -> eventually installed, tracked
  # in the same download state); the in-process path is retired
  # ONLY because this worker path covers it end to end, worker
  # finalize included (studio_downloads._finalize_optional writes
  # the optional_verified record). Side-by-side law, stated: no
  # other download route changes; install()'s local-import path
  # (an app-owned upload, no network) is a different capability
  # and stays in-process exactly as before.
  with self.lock:
   if self.busy() or self._download_busy() or self.download and self.download['state']=='downloading':raise ValueError('Wait for the active job/download')
   row=self._optional_row(id)
   if not row.get('sha256'):raise ValueError('Optional model has no pinned SHA256; refusing to download unverified weights')
   target=self._optional_target(row)
   if target.is_file() and target.stat().st_size==row['bytes']:raise ValueError('Already installed; the active copy is never overwritten')
   if shutil.disk_usage(self.root).free<row['bytes']+128*1024**2:raise ValueError('Not enough storage for this model')
   if not studio_downloads.worker_script().is_file():
    raise ValueError('Download worker is not installed (%s is missing) -- run Update-Studio.ps1 / the Studio installer first; downloads are never run inside the Studio process' % studio_downloads.worker_script())
   plan=dict(id='image-optional:'+id,kind='optional-file',
             stage_name='image-optional-'+id+'.partial',
             files=[dict(file=row['file'],bytes=row['bytes'],sha256=row['sha256'],blob=None,url=row['sources'][0]['url'])],
             bytes=row['bytes'],license=row.get('license',''),name=row.get('name',row['file']),
             target_file=str(target),optional_id=id)
   # Adopt a legacy in-process partial (target.with_suffix
   # ('.partial')) into the worker's staging folder, so a download
   # interrupted by the old path resumes instead of restarting.
   stage=self.root/plan['stage_name'];staged=stage/row['file']
   legacy=target.with_suffix('.partial')
   if legacy.is_file() and not staged.is_file():
    staged.parent.mkdir(parents=True,exist_ok=True)
    os.replace(legacy,staged)
   result=studio_downloads.enqueue(self.root,plan,workspace=None)
   studio_downloads.ensure_worker(self.root)
   self.download=dict(result);return dict(result)


if __name__=='__main__':
 # Installer self-check entry (Voice Fix PR), mirroring the
 # studio_auditor.py install --root hook: Install-Studio.ps1 runs
 # `studio_models.py verify-install --root <models root>` with the
 # unified Python and treats a non-zero exit as a loud, named
 # degraded component. Constructing Models first applies the
 # stale-record re-resolution, so the check verifies the same state
 # the backend will see.
 import sys
 if sys.argv[1:2]==['verify-install'] and '--root' in sys.argv:
  problems=Models(Path(sys.argv[sys.argv.index('--root')+1])).verify_installation()
  for problem in problems:print('MODEL CATALOG CHECK FAILED: '+problem)
  if problems:sys.exit(1)
  print('Model catalog check passed: every installed model has its declared files at the resolved path.')
 else:
  print('usage: studio_models.py verify-install --root <models root>');sys.exit(2)
