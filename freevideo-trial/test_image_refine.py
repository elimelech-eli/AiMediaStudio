"""Chroma refine threading: the refine selection must reach the worker,
the refined image must be what gets saved, and an un-runnable refine must
fail loud instead of silently delivering the base image.

Regression (2026-12-22): studio.py start_image validated and stored the
refine selection, but Service.request() rebuilt the job dict without the
refine key, so the worker never saw it. Three live refine submissions
returned byte-identical copies of the un-refined job (same sha256, same
library asset) while reporting success. A second, latent break waited
behind the first: worker.serve read runner.stats() after the refine
stage closed the runner, so threading the field through alone would have
turned every refine job into a failure.

Round 3 (2026-12-22): with the choreography in place, the first live
refine died ~1 s into stage 1 as a bare generation_failed. The stage's
config/tokenizer/scheduler skeleton was still resolved from the
black-forest-labs/FLUX.1-schnell hub repo at job time; that repo is
gated and the worker carries no HuggingFace credential, so the first
from_pretrained was refused outright. The skeleton is now vendored
into the pack (catalog component chroma_skeleton) and loaded with
local_files_only=True, and a stage failure now carries the exception's
type + message from the worker through the Service into the Studio's
event log, so a bare code is never the only evidence again.

Round 4 (2026-12-22): with the skeleton in place, the refine passed
stage 1 and died at the handoff gate on both live attempts (13 GiB
required, 11.7 then 10.7 GiB found, the second on a machine verified
idle-clean at 24.5 GiB free minutes before). The retention was
structural: close() + gc freed Qwen's weights, but the worker process
kept its heap arenas committed, and the memory only returned to the
OS when the worker idled out and exited minutes later. The handoff is
now a process recycle: the Qwen worker closes the runner, saves the
base image, reports 'handoff' and exits; the Service waits for the
exit, spawns a fresh worker and dispatches the 'refine' action to it.
The gate runs only in the fresh process, where it measures a machine
Qwen no longer occupies -- and still fails loud when the memory
genuinely is not there.

Round 5 (2026-12-22): the recycle worked -- the fresh refine worker
passed the gate and began stage 1 -- then died instantly:
AttributeError: type object 'CLIPTextModel' has no attribute
'from_config'. The pinned transformers 5.15.0 exposes no public
from_config on PreTrainedModel (verified in the wheel's own source:
modeling_utils.py defines only _from_config); the round-3 boundary
fake had offered from_config, so the tests blessed a call shape the
real library refuses. _load_text_encoder now constructs through
_from_config(config, dtype=...) -- the pinned version's path that
builds weights directly in dtype, already used by the Qwen3-VL loader
-- the fake mirrors the real surface, and
RealEncoderConstructionTests runs the production loader against the
real transformers whenever it is importable, so a version-shaped
mismatch fails here instead of live.

Round 6 (2026-12-22): stage 1 then died at the strict key check on
the first canary after the recycle: the pinned clip_l.safetensors is
a full-CLIP checkpoint whose 196 keys all carry the `text_model.`
wrapper prefix, and the bare CLIPTextModel expects them unprefixed.
The round-3 audit had compared key SETS (196/196) without modelling
the prefix, and the load path never remapped it. The CLIP load now
strips CLIP_TEXT_PREFIX before the strict check; the pinned T5 file
was audited the same way and needs no remap (220/220 exact against
the real header). PinnedEncoderKeyTests asserts both against the
REAL pinned files' safetensors headers -- header reads only, no
weights loaded -- whenever a pack is present (CHROMA_TEST_PACK_DIR).

Round 7 (2026-12-22): the #46 canary got both encoders loaded and
ran ~3 minutes into stage 1's text phase, then died:
TypeError: RobertaProcessing.__new__() got an unexpected keyword
argument 'cls'. The pinned tokenizers 0.23.0rc0 takes
RobertaProcessing's (sep, cls) pair positionally only, while the
pinned transformers 5.15 CLIP tokenizer passes them as keywords --
and in 5.15 the fast and slow CLIP tokenizers are both
tokenizers-backed, so use_fast=False hits the same wall.
_load_clip_tokenizer now installs a narrow kwargs-forwarding shim,
probed so a fixed tokenizers build is left untouched, and
transformers builds the tokenizer by its own exact path (no
hand-rolled BPE, no tokenization drift). The T5 tokenizer was
verified against the real skeleton the same way: its tokenizer.json
loads through the serde path and encodes unpatched.
PinnedTokenizerTests constructs BOTH tokenizers from the real
vendored skeleton via the production loaders and encodes a probe
string through each; a synthetic key set would not have caught the
round-6 break, so none is offered for either round.

Round 8 (2026-12-22): stage 1 then completed end to end live, and
stage 2 died at its load with the generic OSError 'Unable to load
weights from checkpoint file' for the pinned Chroma GGUF. The
standalone reproduction against the real file showed the chain the
live log hid: diffusers' load_gguf_checkpoint raises ImportError
('Please install torch and gguf>=0.10.0') because the unified env
has no gguf package -- diffusers is vendored from pinned source and
installed without its dependency closure, and the runtime extras
mirroring its core deps never included the GGUF reader -- and the
loader masks that under a UnicodeDecodeError fallback and the
OSError. gguf is now pinned with the other runtime deps (pyproject
extras + constraints), the transformer construction is factored
into chroma._load_transformer, and PinnedTransformerLoadTests
performs that REAL load of the REAL pinned GGUF file whenever the
pack and the pinned stack are present: red with the live OSError
chain while gguf was missing from the target env, green after the
pin was installed there. The same reproduction exposed the layer
behind the missing reader: with gguf in place, from_single_file
resolved the transformer config from diffusers' hardcoded default
-- the gated FLUX.1-schnell repo -- and died on the 401, because
the vendored skeleton had never carried a transformer config.
It does now (thirteenth skeleton row, values verified against
the GGUF's tensor shapes), and _load_transformer passes the
skeleton as the config source with local_files_only=True.
Behind even that, the reproduction found stage 2's model family
was wrong throughout: Chroma1-HD is a pruned FLUX derivative
(no time_in/vector_in tensors; a distilled_guidance_layer
approximator instead), so the FLUX checkpoint converter dies on
it and only the pinned build's ChromaTransformer2DModel fits;
the bare VAE load built the wrong VAE from another hub default
(its config is vendored as the fourteenth skeleton row); and
_denoise now builds ChromaImg2ImgPipeline, forwarding only the
T5 embeds. PinnedTransformerLoadTests constructs all three --
transformer, VAE, pipeline -- through the production helpers.

Round 9 (2026-12-22): stage 2's construction then survived live,
and the canary died at the denoise invocation itself (~63 s after
the load began): ValueError: Cannot provide `prompt_embeds`
without also providing `prompt_attention_mask`.
ChromaImg2ImgPipeline.check_inputs refuses pre-encoded embeds
without their mask, and the handoff never carried one -- the FLUX
encode path stage 1 uses neither produces nor exposes a mask.
Stage 1 now derives it via chroma._chroma_prompt_mask, mirroring
the pinned Chroma pipeline's own _get_t5_prompt_embeds derivation
(max-length tokenization at the encode length; positions marked
up to AND INCLUDING each row's real-token count, in the embeds'
dtype) -- not the tokenizer's raw attention mask, which differs
by that one position. The handoff tuple gains the mask as its
fourth element; _denoise forwards it. PinnedDenoiseCallTests runs
the production _encode_prompt against the real pack and drives
the production _denoise against the pinned build's REAL
ChromaImg2ImgPipeline (tiny real-class components, only the
heavyweight loaders seamed out): pre-fix, the call dies at the
pipeline's own check_inputs with the exact live ValueError;
post-fix it passes validation and dies later, on a different
error, inside the encoder-free pipeline. The boundary fakes grew
the matching surface (a callable fake T5 tokenizer and a
list-backed index tensor) so StageBoundaryTests still runs the
real stage functions end to end.

Round 10 (2026-12-22): that "later, different error" was found
and prototype-verified in round 9, past the mask fix: the call
reaches encode_prompt's classifier-free-guidance branch (refine
cfg is 3.5 > 1), which encodes the negative prompt through
self.text_encoder / self.tokenizer -- both None in stage 2's
encoder-free pipeline -- and dies with AttributeError:
'NoneType' object has no attribute 'dtype' in
_get_t5_prompt_embeds. The production refine path specifies no
negative prompt, so the pipeline's own default applies
(`negative_prompt or ""` in the pinned encode_prompt). Stage 1
now encodes that string through the same production encode call
at the same length, derives its mask the same way, and hands
the pair off as the tuple's fifth and sixth elements; _denoise
forwards both (check_inputs refuses negative embeds without
their mask, the round-9 error's negative twin). The pinned
denoise-call test now fails on EITHER seam -- the mask
ValueError or the CFG AttributeError -- and passes only once
the call is past both.

Round 11 (2026-12-22): the walk-forward probe then ran the
tiny refine with REAL components (real GGUF transformer + VAE
+ pipeline, 256x256 / 8 steps) and got past latent prep and
the conditional transformer pass, dying in the UNCONDITIONAL
pass (pipeline line 955 -> context_embedder -> GGUF linear):
RuntimeError: Expected all tensors to be on the same device,
but got mat1 is on cpu, different from other tensors on
cuda:0. Stage 1 hands its embeds off on the CPU (they cross a
process boundary), and the pinned pipeline never moves
PROVIDED embeds -- encode_prompt device-places only embeds it
encodes itself. _denoise now moves all four handed-off tensors
onto the pipeline's execution device before the call.
PinnedTinyRefineTests runs the whole production refine end to
end -- real pack, real GGUF, real pipeline, 256x256 / 8 steps,
CUDA required -- red with that RuntimeError on pre-fix code,
green (a completed refined image) once the embeds are placed.
The same probe exposed a silent companion defect: the call
passed no height/width, the pinned pipeline defaults both to
1024 and resizes the input to fit (the 256x256 probe came
back 1024x1024), so _denoise now passes the base image's own
dimensions; the boundary fakes grew the matching surface
(_FakeTensor.to recording its target, an _execution_device on
the fake pipe) and the boundary test asserts both the
placement and the dimensions.

The suite loads service.py / worker.py / chroma_refine.py by file path
under a synthetic package (the test_image_pack_catalog.py pattern), with
the engine siblings stubbed and the GPU modules faked at the worker
factory seam -- stdlib only, no torch, no GPU.
"""
import gc
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

IMAGE_GEN = Path(__file__).parent / 'FreeVideo/freevideo_engine/image_gen'


def _load():
    pkg = types.ModuleType('refinetest')
    pkg.__path__ = []
    gen = types.ModuleType('refinetest.image_gen')
    gen.__path__ = []
    sys.modules['refinetest'] = pkg
    sys.modules['refinetest.image_gen'] = gen
    pkg.image_gen = gen
    for name in ('disk_space', 'model_repair', 'network', 'provision'):
        stub = types.ModuleType(f'refinetest.{name}')
        sys.modules[f'refinetest.{name}'] = stub
        setattr(pkg, name, stub)
    locking = types.ModuleType('refinetest.locking')
    locking.runtime_lock = None
    sys.modules['refinetest.locking'] = locking
    pkg.locking = locking
    monitoring = types.ModuleType('refinetest.monitoring')
    monitoring.save = None
    sys.modules['refinetest.monitoring'] = monitoring
    pkg.monitoring = monitoring
    loaded = {}
    for name in ('chroma_refine', 'image_pack', 'service', 'worker'):
        full = f'refinetest.image_gen.{name}'
        spec = importlib.util.spec_from_file_location(full, IMAGE_GEN / f'{name}.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        setattr(gen, name, module)
        spec.loader.exec_module(module)
        loaded[name] = module
    return loaded


MOD = _load()
chroma = MOD['chroma_refine']
image_pack = MOD['image_pack']
service_module = MOD['service']
worker = MOD['worker']

def _pil_stub():
    """Scoped PIL stand-in for worker.serve, which imports PIL to load
    reference images. The suite passes no references, so Image.open is
    never called; the stub exists only for the duration of a serve()
    call and sys.modules is restored afterwards -- a module-level stub
    would poison sibling suites that import the real PIL (ImageOps)."""
    pil = types.ModuleType('PIL')
    pil_image = types.ModuleType('PIL.Image')
    pil_image.open = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError('this suite passes no reference images'))
    pil.Image = pil_image
    return {'PIL': pil, 'PIL.Image': pil_image}

NORMALIZED = {'engine': 'chroma', 'denoise': 0.35, 'steps': 24, 'cfg': 3.5,
              'trait_fix': False}
JOB = {'prompt': 'a portrait', 'width': 832, 'height': 1216, 'seed': 424242}


def make_service(input_dir, model_root):
    machine = {'model_root': str(model_root), 'device_backend': 'cpu'}
    return service_module.Service(lambda: (Path(model_root), machine),
                                  lambda: str(input_dir),
                                  video_busy=lambda: False)


class RequestThreadingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.service = make_service(self.tmp.name, self.tmp.name)

    def test_refine_is_threaded_and_normalized(self):
        value = self.service.request(dict(JOB, refine={'denoise': 0.35}))
        self.assertEqual(value['refine'], NORMALIZED)

    def test_refine_absent_or_null_stays_none(self):
        self.assertIsNone(self.service.request(dict(JOB))['refine'])
        self.assertIsNone(self.service.request(dict(JOB, refine=None))['refine'])

    def test_invalid_refine_is_rejected_at_request(self):
        with self.assertRaises(ValueError):
            self.service.request(dict(JOB, refine={'denoise': 2.0}))
        with self.assertRaises(ValueError):
            self.service.request(dict(JOB, refine='chroma'))


class AdmissionTests(unittest.TestCase):
    """start(): refine + missing components fails loud before queueing."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'inputs').mkdir()
        self.service = make_service(self.root / 'inputs', self.root)
        self.service.work = lambda root, machine: None  # never spawn a worker
        self._ready = image_pack.ready
        image_pack.ready = lambda root=None: True
        self.addCleanup(setattr, image_pack, 'ready', self._ready)

    def install_chroma_files(self):
        base = image_pack.base(str(self.root))
        for rel in list(chroma.FILES.values()) + list(chroma.SKELETON_FILES):
            path = base / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'component')

    def test_refine_with_missing_components_fails_loud(self):
        with self.assertRaises(ValueError) as caught:
            self.service.start('generate', dict(JOB, refine={'denoise': 0.35}))
        self.assertIn('Chroma refine not installed', str(caught.exception))
        self.assertIn('download in Settings', str(caught.exception))
        self.assertFalse(self.service.busy())

    def test_refine_admitted_when_components_installed(self):
        self.install_chroma_files()
        started = self.service.start('generate', dict(JOB, refine={'denoise': 0.35}))
        self.assertIn('job', started)
        self.service.thread.join(timeout=5)
        queued = self.service.requests.get_nowait()
        self.assertEqual(queued['refine'], NORMALIZED)

    def test_plain_job_admitted_without_chroma_components(self):
        started = self.service.start('generate', dict(JOB))
        self.assertIn('job', started)
        self.service.thread.join(timeout=5)
        self.assertIsNone(self.service.requests.get_nowait()['refine'])


class LineStream:
    """One request line, then an open pipe: serve's inbox reader must not
    see EOF (and set closed) before the job is processed, as it would with
    a StringIO whose whole content is consumed instantly."""

    def __init__(self, line):
        self.line = line
        self.gate = threading.Event()

    def readline(self, size=-1):
        if self.line is not None:
            line, self.line = self.line, None
            return line
        self.gate.wait(30)
        return ''

    def release(self):
        self.gate.set()


class FakeImage:
    def __init__(self, marker):
        self.marker = marker

    def save(self, target, format=None):
        target.write(self.marker)


class FakeRunner:
    def __init__(self):
        self.closed = False
        self.prompts = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return FakeImage(b'BASE-IMAGE')

    def stats(self):
        return {'plan': {'fake': True}}

    def close(self):
        self.closed = True


def _forbidden_factory(pack_dir, device, progress=None):
    raise AssertionError('the refine phase must not build a Qwen runner')


try:
    from PIL import Image as _PILImage
except ImportError:
    _PILImage = None


def _write_png(path, size=(16, 16), color=(200, 30, 30)):
    _PILImage.new('RGB', size, color).save(path)
    return path


class WorkerRefineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.runner = FakeRunner()
        self.calls = []
        self._refine = chroma.refine
        self.addCleanup(setattr, chroma, 'refine', self._refine)

    def fake_refine(self, pack_dir, image, prompt, **kwargs):
        self.calls.append((pack_dir, image, prompt, kwargs, self.runner.closed))
        return FakeImage(b'REFINED-IMAGE')

    def serve_request(self, request, factory=None):
        stream = LineStream(json.dumps(request) + '\n')
        output = io.StringIO()
        try:
            import PIL.Image  # noqa: F401 -- real Pillow: no stub needed
            stub = {}
        except ImportError:
            stub = _pil_stub()
        saved = {name: sys.modules.get(name) for name in stub}
        sys.modules.update(stub)
        try:
            worker.serve(str(self.tmp.name), device='cpu', idle_seconds=0.2,
                         stream=stream, output=output,
                         factory=factory or (lambda pack_dir, device, progress=None: self.runner))
        finally:
            for name, previous in saved.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous
        stream.release()
        return [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]

    def serve(self, refine_value, target):
        value = dict(JOB, images=[], loras=[], path=str(target))
        if refine_value is not None:
            value['refine'] = refine_value
        return self.serve_request(dict(action='generate', **value))

    def serve_refine(self, base_path, target, plan=None):
        value = dict(JOB, path=str(target), base_path=str(base_path),
                     refine=NORMALIZED, plan=plan)
        return self.serve_request(dict(action='refine', **value),
                                  factory=_forbidden_factory)

    def test_refine_job_hands_off_and_saves_base(self):
        chroma.refine = self.fake_refine
        target = Path(self.tmp.name) / 'out.png'
        rows = self.serve(chroma.validate_refine({'denoise': 0.35}), target)
        # The Qwen worker does NOT refine in-process any more: it closes
        # the runner, saves the base image next to the target, reports
        # the handoff (with the plan, read before the close -- the latent
        # stats() crash) and exits for the Service to recycle.
        self.assertEqual([row.get('phase') for row in rows], ['handoff'])
        handoff = rows[0]
        base_path = Path(str(target) + '.base.png')
        self.assertEqual(handoff['path'], str(base_path))
        self.assertEqual(handoff['plan'], {'fake': True})
        self.assertEqual(base_path.read_bytes(), b'BASE-IMAGE')
        self.assertFalse(target.exists())
        self.assertTrue(self.runner.closed)
        self.assertEqual(self.calls, [])

    def test_no_refine_saves_base_and_never_calls_chroma(self):
        chroma.refine = self.fake_refine
        target = Path(self.tmp.name) / 'out.png'
        rows = self.serve(None, target)
        self.assertEqual([row.get('phase') for row in rows], ['result'])
        self.assertEqual(target.read_bytes(), b'BASE-IMAGE')
        self.assertEqual(self.calls, [])


class HandoffGateTests(unittest.TestCase):
    """release_resident_memory: the Qwen -> Chroma handoff must verify
    the previous stage actually freed the card and the host, and fail
    loud (MemoryError -> the worker's no_memory) when it did not."""

    def setUp(self):
        self._vram = chroma._vram_free_bytes
        self._ram = chroma._ram_available_bytes
        self.addCleanup(setattr, chroma, '_vram_free_bytes', self._vram)
        self.addCleanup(setattr, chroma, '_ram_available_bytes', self._ram)

    def test_gate_passes_with_headroom_and_reports_snapshot(self):
        chroma._vram_free_bytes = lambda: 8 * chroma.GiB
        chroma._ram_available_bytes = lambda: 20 * chroma.GiB
        snapshot = chroma.release_resident_memory()
        self.assertEqual(snapshot, {'vram_free_bytes': 8 * chroma.GiB,
                                    'ram_free_bytes': 20 * chroma.GiB})

    def test_gate_fails_loud_when_card_still_held(self):
        chroma._vram_free_bytes = lambda: 4 * chroma.GiB
        chroma._ram_available_bytes = lambda: 20 * chroma.GiB
        with self.assertRaises(MemoryError) as caught:
            chroma.release_resident_memory()
        self.assertIn('did not release the card', str(caught.exception))

    def test_gate_fails_loud_when_host_still_held(self):
        chroma._vram_free_bytes = lambda: 8 * chroma.GiB
        chroma._ram_available_bytes = lambda: 8 * chroma.GiB
        with self.assertRaises(MemoryError) as caught:
            chroma.release_resident_memory()
        self.assertIn('did not release the host', str(caught.exception))

    def test_unmeasurable_memory_skips_the_gate(self):
        chroma._vram_free_bytes = lambda: None
        chroma._ram_available_bytes = lambda: None
        snapshot = chroma.release_resident_memory()
        self.assertEqual(snapshot, {'vram_free_bytes': None, 'ram_free_bytes': None})


class StagingOrderTests(unittest.TestCase):
    """refine() runs its two stages strictly in sequence: the encoders
    encode (and are gone) before the transformer stage starts, and a
    stage failure stops the job instead of degrading it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pack = Path(self.tmp.name)
        for rel in list(chroma.FILES.values()) + list(chroma.SKELETON_FILES):
            path = self.pack / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'component')
        self.events = []
        self._encode = chroma._encode_prompt
        self._denoise = chroma._denoise
        self.addCleanup(setattr, chroma, '_encode_prompt', self._encode)
        self.addCleanup(setattr, chroma, '_denoise', self._denoise)

    def test_encode_runs_before_denoise_and_feeds_it(self):
        embeds = object()

        def fake_encode(paths, prompt, progress=None, cancel=None):
            self.events.append(('encode', prompt))
            return embeds

        def fake_denoise(paths, image, got_embeds, **kwargs):
            self.events.append(('denoise', got_embeds is embeds, kwargs))
            return 'REFINED'

        chroma._encode_prompt = fake_encode
        chroma._denoise = fake_denoise
        result = chroma.refine(str(self.pack), 'BASE', 'a portrait',
                               denoise=0.35, steps=24, cfg=3.5, seed=424242)
        self.assertEqual(result, 'REFINED')
        self.assertEqual([event[0] for event in self.events], ['encode', 'denoise'])
        self.assertTrue(self.events[1][1])
        kwargs = self.events[1][2]
        self.assertEqual((kwargs['denoise'], kwargs['steps'], kwargs['cfg'], kwargs['seed']),
                         (0.35, 24, 3.5, 424242))

    def test_encode_failure_never_reaches_denoise(self):
        def broken(paths, prompt, progress=None, cancel=None):
            raise ValueError('encoder file does not match its config')
        chroma._encode_prompt = broken
        chroma._denoise = lambda *a, **k: self.events.append('denoise')
        with self.assertRaises(ValueError):
            chroma.refine(str(self.pack), 'BASE', 'a portrait')
        self.assertEqual(self.events, [])

    def test_missing_components_fail_before_any_stage(self):
        (self.pack / chroma.FILES['t5']).unlink()
        chroma._encode_prompt = lambda *a, **k: self.events.append('encode')
        with self.assertRaises(ValueError) as caught:
            chroma.refine(str(self.pack), 'BASE', 'a portrait')
        self.assertIn('Chroma refine not installed', str(caught.exception))
        self.assertEqual(self.events, [])


@unittest.skipIf(_PILImage is None, 'the refine phase loads the base with PIL')
class WorkerHandoffTests(WorkerRefineTests):
    """The worker's refine phase, dispatched to a fresh process: the
    verified handoff gate runs first, and only then may Chroma spend
    memory. The base image crosses over as a real PNG file, as live."""

    def setUp(self):
        super().setUp()
        self.events = []
        self._release = chroma.release_resident_memory
        self.addCleanup(setattr, chroma, 'release_resident_memory', self._release)

    def recording_release(self):
        self.events.append('release')
        return {'vram_free_bytes': None, 'ram_free_bytes': None}

    def recording_refine(self, pack_dir, image, prompt, **kwargs):
        self.events.append('refine')
        self.calls.append((pack_dir, image, prompt, kwargs, True))
        return FakeImage(b'REFINED-IMAGE')

    def base_png(self, target):
        return _write_png(Path(str(target) + '.base.png'))

    def test_refined_output_is_what_gets_saved(self):
        chroma.release_resident_memory = self.recording_release
        chroma.refine = self.recording_refine
        target = Path(self.tmp.name) / 'out.png'
        base_path = self.base_png(target)
        rows = self.serve_refine(base_path, target, plan={'fake': True})
        results = [row for row in rows if row.get('phase') == 'result']
        self.assertEqual(len(results), 1, rows)
        self.assertEqual(results[0]['path'], str(target))
        self.assertEqual(results[0]['plan'], {'fake': True})
        # Provenance: the bytes on disk are the refine stage's return
        # value, and the refine phase consumed the base file.
        self.assertEqual(target.read_bytes(), b'REFINED-IMAGE')
        self.assertFalse(base_path.exists())
        # The gate ran before Chroma in this fresh process.
        self.assertEqual(self.events, ['release', 'refine'])
        _, base_image, prompt, kwargs, _ = self.calls[0]
        self.assertEqual(base_image.getpixel((0, 0)), (200, 30, 30))
        self.assertEqual(prompt, JOB['prompt'])
        self.assertEqual((kwargs['denoise'], kwargs['steps'], kwargs['cfg']),
                         (0.35, 24, 3.5))

    def test_refine_failure_fails_job_and_saves_nothing(self):
        def broken(pack_dir, image, prompt, **kwargs):
            raise ValueError('Chroma refine not installed; download in Settings: x')
        chroma.release_resident_memory = self.recording_release
        chroma.refine = broken
        target = Path(self.tmp.name) / 'out.png'
        base_path = self.base_png(target)
        rows = self.serve_refine(base_path, target)
        self.assertIn('error', [row.get('phase') for row in rows])
        self.assertNotIn('result', [row.get('phase') for row in rows])
        self.assertFalse(target.exists())
        self.assertFalse(base_path.exists())

    def test_gate_failure_is_no_memory_and_saves_nothing(self):
        def starved():
            raise MemoryError('the previous stage did not release the host')
        chroma.release_resident_memory = starved
        chroma.refine = self.recording_refine
        target = Path(self.tmp.name) / 'out.png'
        base_path = self.base_png(target)
        rows = self.serve_refine(base_path, target)
        errors = [row for row in rows if row.get('phase') == 'error']
        self.assertEqual(len(errors), 1, rows)
        self.assertEqual(errors[0].get('code'), 'no_memory')
        self.assertNotIn('result', [row.get('phase') for row in rows])
        self.assertFalse(target.exists())
        self.assertFalse(base_path.exists())
        self.assertEqual(self.events, [])

    def test_gate_failure_error_row_carries_exception_detail(self):
        def starved():
            raise MemoryError('the previous stage did not release the host')
        chroma.release_resident_memory = starved
        chroma.refine = self.recording_refine
        target = Path(self.tmp.name) / 'out.png'
        rows = self.serve_refine(self.base_png(target), target)
        errors = [row for row in rows if row.get('phase') == 'error']
        self.assertEqual(len(errors), 1, rows)
        self.assertEqual(errors[0].get('error_type'), 'MemoryError')
        self.assertIn('did not release the host',
                      errors[0].get('error_detail', ''))


@unittest.skipIf(_PILImage is None, 'the refine phase loads the base with PIL')
class RetentionRegressionTests(WorkerRefineTests):
    """Round 4 regression: a Qwen stage whose heap never returns to the
    OS -- the live failure, where close() freed the weights but the
    worker process kept ~13 GiB of arenas committed until it idled out
    -- must not be able to fail the refine, because the retaining
    process is never the one that runs the gate or Chroma."""

    def setUp(self):
        super().setUp()
        self._vram = chroma._vram_free_bytes
        self._ram = chroma._ram_available_bytes
        self.addCleanup(setattr, chroma, '_vram_free_bytes', self._vram)
        self.addCleanup(setattr, chroma, '_ram_available_bytes', self._ram)

    def test_gate_and_chroma_never_run_in_the_qwen_process(self):
        def forbidden_gate():
            raise AssertionError('the gate ran in the Qwen process')

        def forbidden_refine(*args, **kwargs):
            raise AssertionError('Chroma ran in the Qwen process')

        self._release = chroma.release_resident_memory
        self.addCleanup(setattr, chroma, 'release_resident_memory', self._release)
        chroma.release_resident_memory = forbidden_gate
        chroma.refine = forbidden_refine
        target = Path(self.tmp.name) / 'out.png'
        rows = self.serve(chroma.validate_refine({'denoise': 0.35}), target)
        self.assertEqual([row.get('phase') for row in rows], ['handoff'])
        self.assertTrue(self.runner.closed)

    def test_gate_passes_with_memory_the_exit_reclaimed(self):
        # The real gate, with the probes reporting what the OS reported
        # live once the Qwen worker had exited (24.5 GiB free).
        chroma._vram_free_bytes = lambda: 8 * chroma.GiB
        chroma._ram_available_bytes = lambda: 24 * chroma.GiB
        chroma.refine = lambda pack_dir, image, prompt, **kwargs: FakeImage(b'REFINED-IMAGE')
        target = Path(self.tmp.name) / 'out.png'
        base_path = _write_png(Path(str(target) + '.base.png'))
        rows = self.serve_refine(base_path, target)
        self.assertIn('result', [row.get('phase') for row in rows])
        self.assertEqual(target.read_bytes(), b'REFINED-IMAGE')

    def test_gate_still_fails_loud_when_memory_genuinely_short(self):
        # The live shortfall value, but measured in the fresh process:
        # if the machine really has only 10.7 GiB free, the refine
        # still refuses -- the recycle is not a gate bypass.
        chroma._vram_free_bytes = lambda: 8 * chroma.GiB
        chroma._ram_available_bytes = lambda: int(10.7 * chroma.GiB)
        chroma.refine = lambda *args, **kwargs: FakeImage(b'REFINED-IMAGE')
        target = Path(self.tmp.name) / 'out.png'
        base_path = _write_png(Path(str(target) + '.base.png'))
        rows = self.serve_refine(base_path, target)
        errors = [row for row in rows if row.get('phase') == 'error']
        self.assertEqual(len(errors), 1, rows)
        self.assertEqual(errors[0].get('code'), 'no_memory')
        self.assertIn('found 10.7 GiB', errors[0].get('error_detail', ''))
        self.assertFalse(target.exists())


@unittest.skipIf(_PILImage is None, 'Service.infer validates results with PIL')
class ServiceRecycleTests(unittest.TestCase):
    """Service.infer and the handoff row: the refine request may only
    be dispatched to the session the recycle callback returns, after
    the Qwen session is done, and the job's seconds span both halves."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.service = make_service(self.tmp.name, self.tmp.name)
        self.service._busy = True
        self.events = []

    def fake_session(self, rows):
        import queue as queue_module
        session = types.SimpleNamespace(
            rows=queue_module.Queue(), sent=[],
            process=types.SimpleNamespace(exited=False))

        def send(**kwargs):
            session.sent.append(kwargs)
            self.events.append(('send', kwargs.get('action')))

        session.send = send
        session.close = lambda: None
        for row in rows:
            session.rows.put(row)
        return session

    def test_handoff_recycles_and_dispatches_refine(self):
        target = Path(self.tmp.name) / 'out.png'
        base = Path(str(target) + '.base.png')
        base.write_bytes(b'base')
        first = self.fake_session([{'phase': 'handoff', 'path': str(base),
                                    'plan': {'fake': True}, 'seconds': 12.5}])
        second = self.fake_session([{'phase': 'result', 'path': str(target),
                                     'seconds': 30.0, 'plan': {'fake': True}}])

        def recycle(old):
            self.events.append(('recycle', old is first))
            old.process.exited = True
            _write_png(target, size=(JOB['width'], JOB['height']))
            return second

        value = dict(JOB, images=[], loras=[], path=str(target), refine=NORMALIZED)
        returned = self.service.infer(first, value, recycle=recycle)
        self.assertIs(returned, second)
        self.assertEqual(self.events, [('send', 'generate'),
                                       ('recycle', True),
                                       ('send', 'refine')])
        self.assertTrue(first.process.exited)
        self.assertEqual(len(second.sent), 1)
        dispatch = second.sent[0]
        self.assertEqual(dispatch['base_path'], str(base))
        self.assertEqual(dispatch['refine'], NORMALIZED)
        self.assertEqual(dispatch['prior_seconds'], 12.5)
        state = self.service.state
        self.assertEqual(state['phase'], 'complete')
        self.assertEqual(state['seconds'], 42.5)
        self.assertEqual(state['plan'], {'fake': True})

    def test_handoff_without_recycle_is_a_protocol_error(self):
        target = Path(self.tmp.name) / 'out.png'
        base = Path(str(target) + '.base.png')
        base.write_bytes(b'base')
        first = self.fake_session([{'phase': 'handoff', 'path': str(base),
                                    'plan': None, 'seconds': 1.0}])
        value = dict(JOB, images=[], loras=[], path=str(target), refine=NORMALIZED)
        with self.assertRaises(RuntimeError):
            self.service.infer(first, value)

    def test_plain_result_never_recycles(self):
        target = Path(self.tmp.name) / 'out.png'
        _write_png(target, size=(JOB['width'], JOB['height']))
        first = self.fake_session([{'phase': 'result', 'path': str(target),
                                    'seconds': 5.0, 'plan': None}])
        value = dict(JOB, images=[], loras=[], path=str(target))
        returned = self.service.infer(
            first, value,
            recycle=lambda old: self.fail('recycle on a plain job'))
        self.assertIs(returned, first)
        self.assertEqual(self.service.state['phase'], 'complete')
        self.assertEqual(self.service.state['seconds'], 5.0)


class _ExplodingRunner(FakeRunner):
    def generate(self, prompt, **kwargs):
        raise RuntimeError('skeleton went missing')


class WorkerErrorDetailTests(WorkerRefineTests):
    """A stage failure must reach the parent with the exception's type
    and message attached: the mapped code alone ('generation_failed')
    is not diagnosable evidence in the Studio's event log."""

    def test_error_row_carries_exception_type_and_message(self):
        self.runner = _ExplodingRunner()
        target = Path(self.tmp.name) / 'out.png'
        rows = self.serve(None, target)
        errors = [row for row in rows if row.get('phase') == 'error']
        self.assertEqual(len(errors), 1, rows)
        self.assertEqual(errors[0].get('code'), 'generation_failed')
        self.assertEqual(errors[0].get('error_type'), 'RuntimeError')
        self.assertIn('skeleton went missing',
                      errors[0].get('error_detail', ''))
        self.assertNotIn('result', [row.get('phase') for row in rows])
        self.assertFalse(target.exists())


class ServiceErrorDetailTests(unittest.TestCase):
    """Service.infer threads the worker's exception detail into the job
    state whose message finish_image writes to the event log."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.service = make_service(self.tmp.name, self.tmp.name)

    def infer_error(self, row):
        import queue as queue_module
        session = types.SimpleNamespace(rows=queue_module.Queue(), sent=[])
        session.send = lambda **kwargs: session.sent.append(kwargs)
        session.rows.put(row)
        value = dict(JOB, images=[], loras=[],
                     path=str(Path(self.tmp.name) / 'out.png'))
        self.service.infer(session, value)
        return self.service.state

    def test_error_detail_reaches_job_state(self):
        state = self.infer_error({'phase': 'error', 'code': 'generation_failed',
                                  'error_type': 'GatedRepoError',
                                  'error_detail': '401 Client Error: gated repo'})
        self.assertEqual(state['phase'], 'failed')
        self.assertEqual(state['error'], 'generation_failed')
        self.assertEqual(state['error_detail'],
                         'GatedRepoError: 401 Client Error: gated repo')

    def test_error_without_detail_stays_bare(self):
        state = self.infer_error({'phase': 'error', 'code': 'generation_failed'})
        self.assertEqual(state['error'], 'generation_failed')
        self.assertNotIn('error_detail', state)


class LeaseHonestyTests(unittest.TestCase):
    """The first image job after a deploy/restart died as 'busy_video'
    with no video job in existence (2026-12-22, twice): the worker
    thread mapped EVERY BlockingIOError to busy_video, including the
    runtime lease's 'Another process holds the installation lease'
    from a straggler of the restart itself. The failure must be named
    for what held the machine, and the lease take gets a bounded wait
    for the straggler to clear instead of a dead job."""

    def test_deliberate_busy_video_keeps_its_name(self):
        self.assertEqual(
            service_module._blocking_failure(BlockingIOError('busy_video')),
            'busy_video')

    def test_lease_contention_is_not_called_busy_video(self):
        error = BlockingIOError('Another process holds the installation lease')
        self.assertEqual(service_module._blocking_failure(error), 'lease_held')
        self.assertEqual(service_module._blocking_failure(BlockingIOError()),
                         'lease_held')

    def _fake_locking(self, failures):
        """A runtime_lock stand-in whose take refuses `failures` times
        (or forever when failures is None) before yielding a lease."""
        attempts = []

        class FakeLease:
            def __enter__(self):
                attempts.append(1)
                if failures is None or len(attempts) <= failures:
                    raise BlockingIOError(
                        'Another process holds the installation lease')
                return 'descriptor'

            def __exit__(self, *exc):
                return False

        def fake_runtime_lock(path, inherit=False):
            return FakeLease()

        locking = sys.modules['refinetest.locking']
        previous = locking.runtime_lock
        locking.runtime_lock = fake_runtime_lock
        self.addCleanup(setattr, locking, 'runtime_lock', previous)
        return attempts

    def test_lease_wait_rides_out_a_transient_holder(self):
        attempts = self._fake_locking(failures=2)
        with service_module._runtime_lease('root', wait_seconds=30.) as lease:
            self.assertEqual(lease, 'descriptor')
        self.assertEqual(len(attempts), 3)

    def test_lease_wait_gives_up_after_the_deadline(self):
        self._fake_locking(failures=None)
        with self.assertRaises(BlockingIOError):
            with service_module._runtime_lease('root', wait_seconds=0.):
                pass

    def test_lease_body_refusal_is_never_retried(self):
        attempts = self._fake_locking(failures=0)
        with self.assertRaises(BlockingIOError):
            with service_module._runtime_lease('root', wait_seconds=30.):
                raise BlockingIOError('busy_video')
        self.assertEqual(len(attempts), 1)


class SkeletonInstallTests(unittest.TestCase):
    """The vendored skeleton is part of the refine install contract:
    admission must refuse without it, and every skeleton file must be
    a pinned catalog row (the pack is the only way files arrive)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pack = Path(self.tmp.name)

    def install(self, rels):
        for rel in rels:
            path = self.pack / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'component')

    def test_missing_files_cover_weights_and_skeleton(self):
        missing = chroma.missing_files(str(self.pack))
        wanted = {str(self.pack / rel) for rel in
                  list(chroma.FILES.values()) + list(chroma.SKELETON_FILES)}
        self.assertEqual(set(missing), wanted)

    def test_require_installed_names_missing_skeleton_file(self):
        self.install(chroma.FILES.values())
        with self.assertRaises(ValueError) as caught:
            chroma.require_installed(str(self.pack))
        self.assertIn('Chroma refine not installed', str(caught.exception))
        self.assertIn('model_index.json', str(caught.exception))

    def test_skeleton_files_are_pinned_catalog_rows(self):
        rows = {row['file']: row for row in image_pack.optional_rows()}
        for rel in chroma.SKELETON_FILES:
            row = rows[rel]
            self.assertEqual(row['component'], 'chroma_skeleton')
            self.assertRegex(row['sha256'], r'^[0-9a-f]{64}$')
            suffix = rel[len('chroma/skeleton/'):]
            self.assertEqual(row['sources'], [{
                'id': 'modelscope',
                'url': 'https://www.modelscope.cn/models/black-forest-labs/'
                       'FLUX.1-schnell/resolve/master/' + suffix}])


class _NoGrad:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


class _FakeTensor:
    dtype = 'bf16'

    def cpu(self):
        return self

    def to(self, *args, **kwargs):
        # Round 11: _denoise device-places the handed-off tensors;
        # record the target so the boundary test can assert the
        # placement happened, on this object.
        self.moved_to = args[0] if args else kwargs.get('device')
        return self


class _FakeIndexTensor:
    """List-backed stand-in for the small index tensors stage 1's
    attention-mask derivation manipulates (round 9): just enough
    real semantics -- sum over rows, arange, the broadcast `<=`,
    dtype/device no-ops -- for _chroma_prompt_mask to run at the
    fake boundary. The derivation itself is verified against the
    real tokenizer and the real pipeline by PinnedDenoiseCallTests;
    this fake only keeps the boundary suite's end-to-end run of the
    real stage functions possible without torch."""

    device = 'cpu'

    def __init__(self, rows):
        self.rows = rows

    def _is_2d(self):
        return bool(self.rows) and isinstance(self.rows[0], list)

    def size(self, dim):
        if dim == 0:
            return len(self.rows)
        return len(self.rows[0]) if self._is_2d() else 1

    def sum(self, dim=1):
        return _FakeIndexTensor([sum(row) for row in self.rows])

    def unsqueeze(self, dim):
        if dim == 0:
            return _FakeIndexTensor([self.rows])
        return _FakeIndexTensor([[value] for value in self.rows])

    def expand(self, *shape):
        if len(self.rows) == 1 and shape and shape[0] > 1:
            return _FakeIndexTensor(
                [list(self.rows[0]) for _ in range(shape[0])])
        return self

    def __le__(self, other):
        left, right = self.rows, other.rows
        out = []
        for b in range(max(len(left), len(right))):
            lrow = left[min(b, len(left) - 1)]
            rrow = right[min(b, len(right) - 1)]
            width = max(len(lrow), len(rrow))
            out.append([1 if lrow[min(i, len(lrow) - 1)]
                        <= rrow[min(i, len(rrow) - 1)] else 0
                        for i in range(width)])
        return _FakeIndexTensor(out)

    def to(self, *args, **kwargs):
        return self

    def cpu(self):
        return self


def _fake_t5_tokenizer():
    """Callable fake for the T5 tokenizer: stage 1's mask derivation
    tokenizes through it, so it must answer with an attention_mask
    (four real tokens, then padding) like the real one's
    max-length-padded result."""
    def tokenize(prompts, **kwargs):
        return types.SimpleNamespace(
            attention_mask=_FakeIndexTensor([[1, 1, 1, 1, 0, 0, 0, 0]]))
    return tokenize


class _FakeEncoderModel:
    def load_state_dict(self, state, strict=False):
        return types.SimpleNamespace(missing_keys=[], unexpected_keys=[])


def _fake_library_boundary():
    """Fake torch/transformers/diffusers/safetensors modules that record
    every from_pretrained / from_single_file call, so the real stage
    functions can run end to end with no GPU and no hub."""
    calls = []

    torch = types.ModuleType('torch')
    torch.bfloat16 = 'bf16'
    torch.no_grad = _NoGrad
    torch.arange = lambda n, device=None: _FakeIndexTensor(
        list(range(n)))

    class _Generator:
        def __init__(self, device=None):
            pass

        def manual_seed(self, seed):
            return self
    torch.Generator = _Generator

    def config_cls(name):
        def from_pretrained(cls, *args, **kwargs):
            calls.append((name, args, kwargs))
            return object()
        return type(name, (), {'from_pretrained': classmethod(from_pretrained)})

    def model_cls(name):
        # Mirror the pinned transformers 5.15.0 surface exactly:
        # PreTrainedModel has _from_config and NO public from_config.
        # The round-3 fake offered from_config, so the boundary tests
        # blessed a call shape the real library refuses -- the mismatch
        # only surfaced live in round 5 as an AttributeError.
        def _from_config(cls, *args, **kwargs):
            calls.append((name, args, kwargs))
            return _FakeEncoderModel()
        return type(name, (), {'_from_config': classmethod(_from_config)})

    def tokenizer_cls(name, factory=None):
        def from_pretrained(cls, *args, **kwargs):
            calls.append((name, args, kwargs))
            return factory() if factory is not None else object()
        return type(name, (), {'from_pretrained': classmethod(from_pretrained)})

    transformers = types.ModuleType('transformers')
    transformers.CLIPTextConfig = config_cls('CLIPTextConfig')
    transformers.T5Config = config_cls('T5Config')
    transformers.CLIPTextModel = model_cls('CLIPTextModel')
    transformers.T5EncoderModel = model_cls('T5EncoderModel')
    transformers.CLIPTokenizer = tokenizer_cls('CLIPTokenizer')
    transformers.T5TokenizerFast = tokenizer_cls(
        'T5TokenizerFast', factory=_fake_t5_tokenizer)

    class FakeEncodePipe:
        def __init__(self, tokenizer_2=None):
            self.tokenizer_2 = tokenizer_2

        def encode_prompt(self, prompt, prompt_2, device=None,
                          max_sequence_length=None):
            calls.append(('encode_prompt', (prompt, prompt_2),
                          {'device': device,
                           'max_sequence_length': max_sequence_length}))
            return _FakeTensor(), _FakeTensor(), _FakeTensor()

    class FakeVae:
        def enable_tiling(self):
            calls.append(('vae.enable_tiling', (), {}))

    class FakeDenoisePipe:
        # Round 11: _denoise reads the pipeline's execution device
        # to place the handed-off embeds; the fake's is 'cpu'.
        _execution_device = 'cpu'

        def __init__(self, vae):
            self.vae = vae

        def enable_model_cpu_offload(self):
            calls.append(('enable_model_cpu_offload', (), {}))

        def __call__(self, **kwargs):
            calls.append(('denoise_call', (), kwargs))
            return types.SimpleNamespace(images=['REFINED-IMG'])

    def pipe_from_pretrained(kind):
        def load(cls, *args, **kwargs):
            calls.append((kind, args, kwargs))
            if kwargs.get('transformer') is None:
                return FakeEncodePipe(kwargs.get('tokenizer_2'))
            return FakeDenoisePipe(kwargs.get('vae'))
        return classmethod(load)

    def single_file(name, factory):
        def load(cls, *args, **kwargs):
            calls.append((name, args, kwargs))
            return factory()
        return classmethod(load)

    diffusers = types.ModuleType('diffusers')
    diffusers.FluxImg2ImgPipeline = type(
        'FluxImg2ImgPipeline', (),
        {'from_pretrained': pipe_from_pretrained('FluxImg2ImgPipeline')})
    diffusers.ChromaImg2ImgPipeline = type(
        'ChromaImg2ImgPipeline', (),
        {'from_pretrained': pipe_from_pretrained('ChromaImg2ImgPipeline')})
    diffusers.ChromaTransformer2DModel = type(
        'ChromaTransformer2DModel', (),
        {'from_single_file': single_file('ChromaTransformer2DModel.from_single_file',
                                         object)})
    diffusers.AutoencoderKL = type(
        'AutoencoderKL', (),
        {'from_single_file': single_file('AutoencoderKL.from_single_file',
                                         FakeVae)})
    diffusers.GGUFQuantizationConfig = type(
        'GGUFQuantizationConfig', (),
        {'__init__': lambda self, compute_dtype=None: None})

    safetensors = types.ModuleType('safetensors')
    safetensors_torch = types.ModuleType('safetensors.torch')
    safetensors_torch.load_file = lambda path: {}
    safetensors.torch = safetensors_torch

    modules = {'torch': torch, 'transformers': transformers,
               'diffusers': diffusers, 'safetensors': safetensors,
               'safetensors.torch': safetensors_torch}
    return calls, modules


class _FakeModules:
    def __init__(self, mapping):
        self.mapping = mapping

    def __enter__(self):
        self.saved = {name: sys.modules.get(name) for name in self.mapping}
        sys.modules.update(self.mapping)

    def __exit__(self, *exc):
        for name, previous in self.saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
        return False


class StageBoundaryTests(unittest.TestCase):
    """The REAL stage functions with fakes only at the library boundary:
    every config, tokenizer and pipeline resolution must target the
    vendored pack skeleton with local_files_only=True -- never the
    gated hub repo whose refusal killed stage 1 live."""

    RESOLVERS = ('CLIPTextConfig', 'T5Config', 'CLIPTokenizer',
                 'T5TokenizerFast', 'FluxImg2ImgPipeline')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pack = Path(self.tmp.name)
        self.skeleton = self.pack / 'chroma' / 'skeleton'
        self.paths = {
            'transformer': self.pack / 'chroma' / 'Chroma1-HD-Q4_K_M.gguf',
            't5': self.pack / 'chroma' / 't5xxl_fp8_e4m3fn.safetensors',
            'clip': self.pack / 'chroma' / 'clip_l.safetensors',
            'vae': self.pack / 'chroma' / 'ae.safetensors',
            'skeleton': self.skeleton,
        }
        self.calls, self.modules = _fake_library_boundary()

    def assert_all_local(self):
        self.assertTrue(self.calls)
        for kind, args, kwargs in self.calls:
            for arg in args:
                self.assertNotIn('black-forest-labs', str(arg), kind)
            if kind in self.RESOLVERS:
                self.assertEqual(args[0], str(self.skeleton), kind)
                self.assertIs(kwargs.get('local_files_only'), True, kind)

    def test_encode_prompt_resolves_only_the_local_skeleton(self):
        with _FakeModules(self.modules):
            embeds = chroma._encode_prompt(self.paths, 'a portrait')
        self.assert_all_local()
        kinds = [call[0] for call in self.calls]
        for kind in self.RESOLVERS:
            self.assertIn(kind, kinds)
        encode_call = next(c for c in self.calls if c[0] == 'encode_prompt')
        self.assertEqual(encode_call[1], ('a portrait', 'a portrait'))
        self.assertEqual(encode_call[2], {'device': 'cpu',
                                          'max_sequence_length': 256})
        # The handoff carries the Chroma attention mask as its
        # fourth element (round 9), derived through the pipe's T5
        # tokenizer at the same encode length -- and, since round
        # 10, the negative prompt's embeds and mask as its fifth
        # and sixth: stage 2's encoder-free pipeline cannot encode
        # the negative itself for its CFG branch. The negative is
        # the pipeline's own default (the refine path specifies
        # none), encoded through the same call at the same length.
        self.assertEqual(len(embeds), 6)
        self.assertIsInstance(embeds[3], _FakeIndexTensor)
        self.assertIsInstance(embeds[5], _FakeIndexTensor)
        encode_calls = [c for c in self.calls if c[0] == 'encode_prompt']
        self.assertEqual(len(encode_calls), 2)
        self.assertEqual(encode_calls[1][1],
                         (chroma.CHROMA_NEGATIVE_PROMPT,
                          chroma.CHROMA_NEGATIVE_PROMPT))
        self.assertEqual(encode_calls[1][2], {'device': 'cpu',
                                              'max_sequence_length': 256})
        # Both encoders are CONSTRUCTED, in dtype, through the pinned
        # transformers' _from_config -- the only from-config
        # construction 5.15.0 exposes (see RealEncoderConstructionTests
        # for the same call shape against the real library).
        for kind in ('CLIPTextModel', 'T5EncoderModel'):
            build = next(c for c in self.calls if c[0] == kind)
            self.assertEqual(build[2].get('dtype'), 'bf16', kind)

    def test_denoise_resolves_only_the_local_skeleton(self):
        mask = _FakeTensor()
        negative_embeds = _FakeTensor()
        negative_mask = _FakeTensor()
        prompt_embeds = _FakeTensor()
        embeds = (prompt_embeds, _FakeTensor(), _FakeTensor(), mask,
                  negative_embeds, negative_mask)
        base = types.SimpleNamespace(height=1216, width=832)
        with _FakeModules(self.modules):
            image = chroma._denoise(self.paths, base, embeds,
                                    denoise=0.35, steps=24, cfg=3.5,
                                    seed=424242)
        self.assertEqual(image, 'REFINED-IMG')
        self.assert_all_local()
        kinds = [call[0] for call in self.calls]
        self.assertIn('ChromaTransformer2DModel.from_single_file', kinds)
        self.assertIn('AutoencoderKL.from_single_file', kinds)
        self.assertIn('ChromaImg2ImgPipeline', kinds)
        self.assertIn('denoise_call', kinds)
        # Stage 2's construction resolves every config from the
        # vendored skeleton, local files only (round 8): the
        # transformer and VAE single-file loads take the skeleton
        # as their config source, and the pipeline builds from it.
        for kind in ('ChromaTransformer2DModel.from_single_file',
                     'AutoencoderKL.from_single_file'):
            call = next(c for c in self.calls if c[0] == kind)
            self.assertEqual(call[2].get('config'), str(self.skeleton),
                             kind)
            self.assertIs(call[2].get('local_files_only'), True, kind)
        pipe_call = next(c for c in self.calls
                         if c[0] == 'ChromaImg2ImgPipeline')
        self.assertEqual(pipe_call[1][0], str(self.skeleton))
        self.assertIs(pipe_call[2].get('local_files_only'), True)
        # The Chroma call takes the T5 embeds and their attention
        # mask, plus the negative pair stage 2 cannot encode for
        # itself: no pooled embeds, no text ids (rounds 8, 9, 10).
        denoise_call = next(c for c in self.calls
                            if c[0] == 'denoise_call')
        self.assertIn('prompt_embeds', denoise_call[2])
        self.assertIs(denoise_call[2].get('prompt_attention_mask'), mask)
        self.assertIs(denoise_call[2].get('negative_prompt_embeds'),
                      negative_embeds)
        self.assertIs(denoise_call[2].get('negative_prompt_attention_mask'),
                      negative_mask)
        self.assertNotIn('pooled_prompt_embeds', denoise_call[2])
        self.assertNotIn('text_ids', denoise_call[2])
        # Round 11: all four handed-off tensors are placed on the
        # pipeline's execution device before the call (the fake
        # pipe's is 'cpu'; .to returns self, so the call still
        # carries the same objects), and the call carries the base
        # image's own dimensions -- the real pipeline defaults to
        # 1024x1024 and resizes when they are absent.
        for tensor in (prompt_embeds, mask, negative_embeds,
                       negative_mask):
            self.assertEqual(tensor.moved_to, 'cpu')
        self.assertIs(denoise_call[2].get('prompt_embeds'),
                      prompt_embeds)
        self.assertEqual(denoise_call[2].get('height'), 1216)
        self.assertEqual(denoise_call[2].get('width'), 832)


def _load_image_runner():
    """Load image_runner.py with torch and the engine offloader stubbed:
    close() touches neither at runtime, but both are module-level
    imports. sys.modules entries are restored afterwards."""
    saved = {}

    def stash(name, module):
        saved[name] = sys.modules.get(name)
        sys.modules[name] = module

    torch = types.ModuleType('torch')
    torch.device = lambda *a, **k: None
    torch.cuda = types.SimpleNamespace(is_available=lambda: False,
                                       empty_cache=lambda: None)
    stash('torch', torch)
    offload = types.ModuleType('refinetest.offload')
    offload.LayerOffloader = object
    offload.pin_layer_weights = lambda layers, max_bytes=None: 0
    stash('refinetest.offload', offload)
    sys.modules['refinetest'].offload = offload
    gen = sys.modules['refinetest.image_gen']
    module = None
    for name in ('image_policy', 'te_choice', 'dit_choice', 'image_stream', 'image_runner'):
        full = f'refinetest.image_gen.{name}'
        spec = importlib.util.spec_from_file_location(full, IMAGE_GEN / f'{name}.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        setattr(gen, name, module)
        spec.loader.exec_module(module)
    for name, previous in saved.items():
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module


class _FakeClosable:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class RunnerCloseTests(unittest.TestCase):
    """ImageRunner.close() must drop the generator and the stacks, not
    just the modules: the offloaders retain every CPU weight, so a
    close() that keeps them reachable leaves Qwen's ~16 GiB resident
    for the next stage to die against."""

    def test_close_drops_generator_stacks_and_modules(self):
        image_runner = _load_image_runner()
        runner = image_runner.ImageRunner.__new__(image_runner.ImageRunner)
        runner._embed_hooks = []
        runner.generator = _FakeClosable()
        runner.dit_stack = _FakeClosable()
        runner.te_stack = _FakeClosable()
        runner.transformer = runner.vae = runner.text_model = object()
        parts = (runner.generator, runner.dit_stack, runner.te_stack)
        runner.close()
        for part in parts:
            self.assertTrue(part.closed)
        self.assertIsNone(runner.generator)
        self.assertIsNone(runner.dit_stack)
        self.assertIsNone(runner.te_stack)
        self.assertIsNone(runner.transformer)
        self.assertIsNone(runner.vae)
        self.assertIsNone(runner.text_model)


class RealEncoderConstructionTests(unittest.TestCase):
    """The production _load_text_encoder against the REAL pinned
    transformers, whenever it is importable (the unified env): tiny
    configs, a synthetic FP8 checkpoint written from a plainly
    constructed fixture, and the loader must return a bf16 model whose
    keys check out strict. Skipped -- never faked -- when the library
    is absent, so a version-shaped construction mismatch fails in
    tests on any machine that has the library, not live."""

    def setUp(self):
        try:
            import torch
            import transformers
            from safetensors.torch import save_file
        except ImportError as exc:
            self.skipTest(f'real encoder construction needs the pinned '
                          f'library stack: {exc}')
        self.torch = torch
        self.transformers = transformers
        self.save_file = save_file
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write_checkpoint(self, model_cls, config, prefix=''):
        fixture = model_cls(config)
        state = {}
        for key, tensor in fixture.state_dict().items():
            tensor = tensor.detach().clone()
            if tensor.is_floating_point():
                tensor = tensor.to(self.torch.float8_e4m3fn)
            state[prefix + key] = tensor
        path = Path(self.tmp.name) / 'encoder.safetensors'
        self.save_file(state, str(path), metadata={'format': 'pt'})
        return path

    def _check(self, model_cls, config, prefix='', strip_prefix=None):
        path = self._write_checkpoint(model_cls, config, prefix=prefix)
        model = chroma._load_text_encoder(model_cls, config, path,
                                          self.torch.bfloat16,
                                          strip_prefix=strip_prefix)
        params = list(model.parameters())
        self.assertTrue(params)
        for param in params:
            self.assertEqual(param.dtype, self.torch.bfloat16)

    def test_clip_text_model_constructs_and_loads(self):
        config = self.transformers.CLIPTextConfig(
            vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=2,
            max_position_embeddings=32)
        self._check(self.transformers.CLIPTextModel, config)

    def test_clip_checkpoint_with_wrapper_prefix_loads(self):
        # The pinned CLIP-L file carries the full-CLIP `text_model.`
        # prefix on every key; a checkpoint written that way must load
        # through the loader's strip_prefix path, strict check intact
        # (PinnedEncoderKeyTests proves the same against the real file).
        config = self.transformers.CLIPTextConfig(
            vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=2,
            max_position_embeddings=32)
        self._check(self.transformers.CLIPTextModel, config,
                    prefix=chroma.CLIP_TEXT_PREFIX,
                    strip_prefix=chroma.CLIP_TEXT_PREFIX)

    def test_t5_encoder_model_constructs_and_loads(self):
        config = self.transformers.T5Config(
            vocab_size=128, d_model=32, d_kv=16, d_ff=64,
            num_layers=1, num_heads=2)
        self._check(self.transformers.T5EncoderModel, config)


class PinnedEncoderKeyTests(unittest.TestCase):
    """The loader's key handling against the REAL pinned encoder files.

    Round 6: the round-3 audit compared key sets (CLIP 196/196) and
    blessed a load that the strict check then refused live, because
    the pinned clip_l.safetensors prefixes every key with the
    full-CLIP `text_model.` wrapper and the load path never remapped
    it. A synthetic key set cannot catch that class of break, so this
    class reads the actual files' safetensors headers (header only --
    no weights are loaded) and asserts the loader's remapped key set
    exactly satisfies the model built from the pack's real skeleton
    config. It runs only when a real pack is present
    (CHROMA_TEST_PACK_DIR=<pack dir>, the directory missing_files()
    takes) and skips -- never fakes -- otherwise.
    """

    def setUp(self):
        try:
            import torch
            import transformers
            from safetensors import safe_open
        except ImportError as exc:
            self.skipTest(f'pinned key checks need the pinned library '
                          f'stack: {exc}')
        pack = os.environ.get('CHROMA_TEST_PACK_DIR', '').strip()
        if not pack:
            self.skipTest('CHROMA_TEST_PACK_DIR is not set; no real '
                          'pack to verify the pinned encoder keys '
                          'against')
        self.pack = Path(pack)
        self.skeleton = self.pack / chroma.SKELETON_DIR
        self.clip_path = self.pack / chroma.FILES['clip']
        self.t5_path = self.pack / chroma.FILES['t5']
        for needed in (self.clip_path, self.t5_path,
                       self.skeleton / 'text_encoder' / 'config.json',
                       self.skeleton / 'text_encoder_2' / 'config.json'):
            if not needed.is_file():
                self.skipTest(f'pinned pack is incomplete: {needed} '
                              'is not installed')
        self.torch = torch
        self.transformers = transformers
        self.safe_open = safe_open

    def _header_keys(self, path):
        with self.safe_open(str(path), framework='pt',
                            device='cpu') as handle:
            return set(handle.keys())

    def _model_keys(self, model_cls, config):
        with self.torch.device('meta'):
            model = model_cls._from_config(config)
        return set(model.state_dict())

    def test_clip_header_keys_match_after_prefix_strip(self):
        header = self._header_keys(self.clip_path)
        self.assertTrue(header)
        self.assertTrue(
            all(key.startswith(chroma.CLIP_TEXT_PREFIX)
                for key in header),
            'the pinned CLIP file no longer carries the text_model. '
            'prefix on every key; re-audit before trusting the remap')
        remapped = {chroma._strip_key_prefix(key, chroma.CLIP_TEXT_PREFIX)
                    for key in header}
        config = self.transformers.CLIPTextConfig.from_pretrained(
            str(self.skeleton), subfolder='text_encoder',
            local_files_only=True)
        self.assertEqual(remapped,
                         self._model_keys(self.transformers.CLIPTextModel,
                                          config))

    def test_t5_header_keys_match_unprefixed(self):
        header = self._header_keys(self.t5_path)
        self.assertTrue(header)
        config = self.transformers.T5Config.from_pretrained(
            str(self.skeleton), subfolder='text_encoder_2',
            local_files_only=True)
        self.assertEqual(header,
                         self._model_keys(self.transformers.T5EncoderModel,
                                          config))


class RobertaKwargsShimTests(unittest.TestCase):
    """The round-7 compat shim, wherever the real tokenizers library
    is importable: after chroma._ensure_roberta_processing_kwargs(),
    RobertaProcessing must accept the keyword construction the pinned
    transformers 5.15 CLIP tokenizer uses. On the pinned tokenizers
    0.23.0rc0 the un-shimmed call raises TypeError ('cls'); on a fixed
    tokenizers build the probe leaves the class untouched and the
    call works natively. Skipped -- never faked -- without the
    library."""

    def setUp(self):
        try:
            from tokenizers import processors
        except ImportError as exc:
            self.skipTest(f'kwargs shim check needs the real '
                          f'tokenizers library: {exc}')
        self.processors = processors

    def test_roberta_processing_accepts_transformers_kwargs(self):
        chroma._ensure_roberta_processing_kwargs()
        post = self.processors.RobertaProcessing(
            sep=("<|endoftext|>", 49407), cls=("<|startoftext|>", 49406))
        self.assertIsNotNone(post)


class PinnedTokenizerTests(unittest.TestCase):
    """Both stage-1 tokenizers, constructed by the PRODUCTION loaders
    from the REAL vendored skeleton and encoding a probe string.

    Round 7: the round-6 tests proved the encoder MODELS' keys, but
    nothing ever constructed a tokenizer, so the first canary to load
    both encoders died ~3 minutes into stage 1 --
    RobertaProcessing.__new__() rejected the 'cls' kwarg the pinned
    transformers passes on the pinned tokenizers (0.23.0rc0). A fake
    tokenizer cannot catch that class of break, so this class builds
    the real thing from the pack's actual skeleton files
    (CHROMA_TEST_PACK_DIR, same gate as PinnedEncoderKeyTests) and
    runs a real encode through each: CLIP ids must open with the
    49406 start token and close with the 49407 end token, T5 ids
    must close with its 1 end token. The T5 construction is asserted
    too, even though its serde load path was never the broken one --
    it does not get to be the next live surprise.
    """

    PROBE = 'a photograph of a woman'

    def setUp(self):
        try:
            import tokenizers  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:
            self.skipTest(f'pinned tokenizer checks need the pinned '
                          f'library stack: {exc}')
        pack = os.environ.get('CHROMA_TEST_PACK_DIR', '').strip()
        if not pack:
            self.skipTest('CHROMA_TEST_PACK_DIR is not set; no real '
                          'pack to verify the pinned tokenizers '
                          'against')
        self.skeleton = Path(pack) / chroma.SKELETON_DIR
        for needed in (self.skeleton / 'tokenizer' / 'vocab.json',
                       self.skeleton / 'tokenizer' / 'merges.txt',
                       self.skeleton / 'tokenizer' / 'tokenizer_config.json',
                       self.skeleton / 'tokenizer_2' / 'tokenizer.json',
                       self.skeleton / 'tokenizer_2' / 'spiece.model',
                       self.skeleton / 'tokenizer_2' / 'tokenizer_config.json'):
            if not needed.is_file():
                self.skipTest(f'pinned pack is incomplete: {needed} '
                              'is not installed')

    def test_clip_tokenizer_constructs_and_encodes(self):
        tokenizer = chroma._load_clip_tokenizer(self.skeleton)
        ids = tokenizer(self.PROBE)['input_ids']
        self.assertGreaterEqual(len(ids), 4)
        self.assertEqual(ids[0], 49406)
        self.assertEqual(ids[-1], 49407)

    def test_t5_tokenizer_constructs_and_encodes(self):
        tokenizer = chroma._load_t5_tokenizer(self.skeleton)
        ids = tokenizer(self.PROBE)['input_ids']
        self.assertGreaterEqual(len(ids), 3)
        self.assertEqual(ids[-1], 1)


class PinnedTransformerLoadTests(unittest.TestCase):
    """Stage 2's DiT construction: the REAL pinned GGUF file loaded
    through the PRODUCTION loader (chroma._load_transformer) with the
    REAL pinned diffusers stack.

    Round 8: every upstream surface had been live-verified and
    test-covered -- admission, lease, Qwen, recycle, gate, encoders,
    tokenizers, encode -- and the one surface no test had ever
    touched, the GGUF load itself, is where the next canary died.
    The env was missing the gguf package outright, and diffusers
    masked its own ImportError (which names the fix) under a
    UnicodeDecodeError fallback and a generic OSError, so the live
    evidence pointed everywhere except the cause. A synthetic GGUF
    fixture cannot catch that class of break -- the failure lives in
    the real loader path, the real quantization handling and the
    real env -- so this class loads the actual 5.57 GB pinned file
    (CHROMA_TEST_PACK_DIR, same gate as PinnedEncoderKeyTests) and
    skips -- never fakes -- when the pack or the pinned stack is
    absent. No denoise runs; construction is the surface under test.
    The load also exercises the round-8 config fix end to end: the
    production loader takes its transformer config from the
    vendored skeleton (thirteenth skeleton file), so the pack must
    carry it -- a pack predating the vendoring skips rather than
    half-testing the path. And it pins the deepest round-8 finding:
    the checkpoint is Chroma, not FLUX -- the loaded model must be
    the pinned build's ChromaTransformer2DModel carrying the
    distilled-guidance approximator the GGUF actually contains,
    with the architecture the tensor shapes dictate. The VAE and
    the assembled pipeline are constructed through their
    production helpers the same way, so stage 2's whole load phase
    -- not just the transformer -- is the covered surface. No
    denoise runs; construction is the surface under test.
    """

    def setUp(self):
        try:
            import diffusers  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:
            self.skipTest(f'pinned transformer load needs the pinned '
                          f'library stack: {exc}')
        pack = os.environ.get('CHROMA_TEST_PACK_DIR', '').strip()
        if not pack:
            self.skipTest('CHROMA_TEST_PACK_DIR is not set; no real '
                          'pack to load the pinned GGUF transformer '
                          'from')
        self.pack = Path(pack)
        self.transformer_file = self.pack / chroma.FILES['transformer']
        if not self.transformer_file.is_file():
            self.skipTest(f'pinned pack is incomplete: '
                          f'{self.transformer_file} is not installed')
        for rel in ('transformer/config.json', 'vae/config.json'):
            needed = self.pack / chroma.SKELETON_DIR / rel
            if not needed.is_file():
                self.skipTest(f'pinned pack is incomplete: {needed} '
                              'is not installed')
        self.vae_file = self.pack / chroma.FILES['vae']
        if not self.vae_file.is_file():
            self.skipTest(f'pinned pack is incomplete: '
                          f'{self.vae_file} is not installed')
        self.paths = {key: self.pack / rel
                      for key, rel in chroma.FILES.items()}
        self.paths['skeleton'] = self.pack / chroma.SKELETON_DIR

    def test_real_gguf_transformer_loads_through_production_loader(self):
        self.assertGreater(self.transformer_file.stat().st_size, 5 * 2**30,
                           'the pinned transformer file is not the real '
                           '5.57 GB GGUF; refusing to bless a stand-in')
        transformer = chroma._load_transformer(self.paths)
        try:
            self.assertEqual(type(transformer).__name__,
                             'ChromaTransformer2DModel',
                             'stage 2 must build the pinned build\'s '
                             'Chroma class; the FLUX class cannot hold '
                             'this checkpoint')
            self.assertGreater(
                sum(p.numel() for p in transformer.parameters()), 10**9,
                'the loaded transformer is far smaller than the '
                'pinned Chroma1-HD DiT; the load did not build the '
                'real model')
            self.assertEqual(transformer.config['num_layers'], 19)
            self.assertEqual(transformer.config['num_single_layers'], 38)
            self.assertTrue(hasattr(transformer,
                                    'distilled_guidance_layer'),
                            'the loaded model lacks the distilled '
                            'guidance approximator the pinned GGUF '
                            'carries; the wrong model was built')
            self.assertEqual(
                len(transformer.distilled_guidance_layer.layers), 5)
            dtypes = {p.dtype for p in transformer.parameters()}
            self.assertTrue(dtypes, 'the loaded transformer has no '
                                    'parameters at all')
        finally:
            del transformer
            gc.collect()

    def test_real_vae_loads_through_production_loader(self):
        vae = chroma._load_vae(self.paths)
        try:
            self.assertEqual(vae.config['latent_channels'], 16,
                             'the VAE was built from the wrong config; '
                             'the pinned ae.safetensors has 16 latent '
                             'channels')
            self.assertGreater(
                sum(p.numel() for p in vae.parameters()), 10**6)
        finally:
            del vae
            gc.collect()

    def test_stage2_pipeline_constructs_from_real_components(self):
        transformer = chroma._load_transformer(self.paths)
        vae = chroma._load_vae(self.paths)
        pipe = chroma._build_pipeline(self.paths, transformer, vae)
        try:
            self.assertEqual(type(pipe).__name__,
                             'ChromaImg2ImgPipeline')
            self.assertIs(pipe.transformer, transformer)
            self.assertIs(pipe.vae, vae)
            self.assertIsNotNone(pipe.scheduler)
        finally:
            del pipe, transformer, vae
            gc.collect()


class PinnedDenoiseCallTests(unittest.TestCase):
    """The stage 1 -> stage 2 handoff against the REAL pinned stack:
    the production _encode_prompt must hand off the prompt attention
    mask AND the negative prompt's embeds + mask, and the production
    _denoise call assembled from that handoff must pass the REAL
    ChromaImg2ImgPipeline's own input validation AND its
    classifier-free-guidance encode branch.

    Round 9: stage 2's whole construction was live-verified, and
    the canary died at the denoise invocation itself: ValueError:
    Cannot provide `prompt_embeds` without also providing
    `prompt_attention_mask` -- check_inputs, step 1 of the pinned
    pipeline's __call__. The handoff carried no mask because the
    FLUX encode path stage 1 uses neither produces nor exposes
    one. A fake pipeline cannot catch that class of break (its
    __call__ accepts whatever it is handed), so this class encodes
    the probe through the production stage 1 against the real pack
    (CHROMA_TEST_PACK_DIR, same gate as PinnedEncoderKeyTests) and
    drives the production _denoise with only the heavyweight
    loaders seamed out -- the construction PinnedTransformerLoadTests
    already covers. The pipeline object is the pinned build's real
    ChromaImg2ImgPipeline around tiny real-class components, so
    its check_inputs is the production validation itself. On
    round-9-pre-fix code the call dies at that validation with the
    exact live ValueError; after the mask fix it passes validation
    and dies later, on a different error, inside the encoder-free
    pipeline.

    Round 10: that later error is this round's seam -- found and
    prototype-verified in round 9, past the mask fix. At cfg 3.5
    the call reaches encode_prompt's CFG branch, which encodes
    the negative prompt through self.text_encoder / self.tokenizer
    -- both None in the encoder-free pipeline -- and dies with
    AttributeError: 'NoneType' object has no attribute 'dtype' in
    _get_t5_prompt_embeds. The refine path specifies no negative
    prompt, so the pipeline's own default (`negative_prompt or
    ""`) is what stage 1 must encode; it now hands off the
    negative embeds + mask alongside the positive pair. The
    denoise test therefore fails on EITHER seam -- the mask
    ValueError (either mask's twin) or the CFG AttributeError --
    and any other outcome is the pass: past check_inputs AND past
    encode_prompt, into the machinery only a real denoise can
    exercise. No GPU denoise runs; the pipeline's own validation
    and encode branch are the seams under test. Skips -- never
    fakes -- when the pack or the pinned stack is absent.
    """

    PROBE = 'a photograph of a woman'

    @classmethod
    def setUpClass(cls):
        try:
            import diffusers  # noqa: F401
            import torch  # noqa: F401
            import transformers  # noqa: F401
            from PIL import Image  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(
                f'pinned denoise-call checks need the pinned library '
                f'stack: {exc}')
        pack = os.environ.get('CHROMA_TEST_PACK_DIR', '').strip()
        if not pack:
            raise unittest.SkipTest(
                'CHROMA_TEST_PACK_DIR is not set; no real pack to '
                'encode the probe prompt against')
        cls.pack = Path(pack)
        cls.skeleton = cls.pack / chroma.SKELETON_DIR
        for key in ('t5', 'clip'):
            needed = cls.pack / chroma.FILES[key]
            if not needed.is_file():
                raise unittest.SkipTest(
                    f'pinned pack is incomplete: {needed} is not '
                    'installed')
        for rel in ('model_index.json',
                    'text_encoder/config.json',
                    'text_encoder_2/config.json',
                    'tokenizer/vocab.json', 'tokenizer/merges.txt',
                    'tokenizer/tokenizer_config.json',
                    'tokenizer_2/tokenizer.json',
                    'tokenizer_2/spiece.model',
                    'tokenizer_2/tokenizer_config.json'):
            needed = cls.skeleton / rel
            if not needed.is_file():
                raise unittest.SkipTest(
                    f'pinned pack is incomplete: {needed} is not '
                    'installed')
        cls.paths = {key: cls.pack / rel
                     for key, rel in chroma.FILES.items()}
        cls.paths['skeleton'] = cls.skeleton
        cls.embeds = chroma._encode_prompt(cls.paths, cls.PROBE)

    @classmethod
    def tearDownClass(cls):
        cls.embeds = None
        gc.collect()

    def _assert_pipeline_mask(self, mask, embeds, prompt):
        """The handed-off mask must be the pinned pipeline's own
        derivation for `prompt` -- positions 0..non_pad marked (its
        `<=` leaves one past the last real token), nothing beyond;
        the tokenizer's raw mask (non_pad ones) would be wrong."""
        self.assertEqual(mask.shape, embeds.shape[:2])
        self.assertEqual(mask.dtype, embeds.dtype)
        tokenizer = chroma._load_t5_tokenizer(self.skeleton)
        inputs = tokenizer([prompt], padding='max_length',
                           max_length=256, truncation=True,
                           return_tensors='pt')
        non_pad = int(inputs.attention_mask.sum())
        row = mask[0]
        self.assertEqual(int(row.sum()), non_pad + 1)
        self.assertTrue(bool((row[:non_pad + 1] == 1).all()))
        self.assertTrue(bool((row[non_pad + 1:] == 0).all()))

    def test_stage1_handoff_carries_the_chroma_attention_mask(self):
        (prompt_embeds, _pooled, _text_ids, mask,
         negative_embeds, negative_mask) = self.embeds
        self._assert_pipeline_mask(mask, prompt_embeds, self.PROBE)
        # Round 10: the negative pair rides along, encoded from
        # the pipeline's own default negative (the refine path
        # specifies none) through the same encode -- same shape
        # and dtype as the positive embeds, mask derived the
        # same way. On pre-fix code the handoff has four elements
        # and this unpacking itself errors.
        self.assertEqual(negative_embeds.shape, prompt_embeds.shape)
        self.assertEqual(negative_embeds.dtype, prompt_embeds.dtype)
        self._assert_pipeline_mask(negative_mask, negative_embeds,
                                   chroma.CHROMA_NEGATIVE_PROMPT)

    def _tiny_real_pipeline(self):
        from diffusers import (AutoencoderKL, ChromaImg2ImgPipeline,
                               ChromaTransformer2DModel,
                               FlowMatchEulerDiscreteScheduler)
        skeleton = str(self.skeleton)
        config = dict(ChromaTransformer2DModel.load_config(
            skeleton, subfolder='transformer', local_files_only=True))
        config.update(num_layers=1, num_single_layers=1,
                      attention_head_dim=8, num_attention_heads=2,
                      joint_attention_dim=32)
        transformer = ChromaTransformer2DModel.from_config(config)
        vae_config = dict(AutoencoderKL.load_config(
            skeleton, subfolder='vae', local_files_only=True))
        vae_config.update(block_out_channels=[32, 64, 64, 64])
        vae = AutoencoderKL.from_config(vae_config)
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            skeleton, subfolder='scheduler', local_files_only=True)
        pipe = ChromaImg2ImgPipeline(
            scheduler=scheduler, vae=vae, text_encoder=None,
            tokenizer=None, transformer=transformer)
        # Offload placement is a deployment concern, not the seam
        # under test; the validation below is the real __call__'s.
        pipe.enable_model_cpu_offload = lambda *a, **k: None
        return pipe

    def test_production_denoise_call_passes_pipeline_validation(self):
        from PIL import Image
        pipe = self._tiny_real_pipeline()
        image = Image.new('RGB', (64, 64))
        with mock.patch.object(chroma, '_load_transformer',
                               lambda paths: None), \
                mock.patch.object(chroma, '_load_vae',
                                  lambda paths: None), \
                mock.patch.object(chroma, '_build_pipeline',
                                  lambda paths, t, v: pipe):
            try:
                chroma._denoise(self.paths, image, self.embeds,
                                denoise=0.35, steps=24, cfg=3.5,
                                seed=424242)
            except ValueError as exc:
                # check_inputs, either mask's twin of the round-9
                # death: an embeds/mask pair was not handed off.
                self.assertNotIn(
                    'attention_mask', str(exc),
                    'the production denoise call still dies at the '
                    f'Chroma pipeline mask validation: {exc}')
            except AttributeError as exc:
                # Round 10's seam: encode_prompt's CFG branch
                # reaching for the encoder-free pipeline's None
                # text encoder to encode the negative prompt --
                # 'NoneType' object has no attribute 'dtype' in
                # _get_t5_prompt_embeds. Only that AttributeError
                # is the fail; any other is past the branch.
                self.assertNotIn(
                    "'NoneType' object has no attribute 'dtype'",
                    str(exc),
                    'the production denoise call still dies in the '
                    'Chroma pipeline CFG branch, encoding the '
                    f'negative prompt through a None encoder: {exc}')
            except Exception:
                pass  # past both seams; a later failure is the pass


class PinnedTinyRefineTests(unittest.TestCase):
    """The whole refine, end to end, on the REAL pinned stack:
    the production chroma.refine over a tiny 256x256 image at 8
    steps -- real pack, real stage-1 encode, real 5.57 GB GGUF
    transformer, real VAE, real ChromaImg2ImgPipeline, real
    denoise loop, real decode.

    Round 11: every earlier pinned class covered a stage
    boundary -- keys, tokenizers, construction, the call's
    validation -- and the tiny refine still died inside the
    diffusion loop itself, in the unconditional pass:
    RuntimeError: Expected all tensors to be on the same device,
    but got mat1 is on cpu, different from other tensors on
    cuda:0 (pipeline line 955 -> context_embedder -> GGUF
    linear). Stage 1 hands its embeds off on the CPU and the
    pinned pipeline never device-places PROVIDED embeds, so the
    negative embeds met the offloaded cuda:0 GGUF weight from
    the CPU. No boundary fake can catch that: it needs the real
    model executing on a real device. This class therefore runs
    the production refine whole, gated on the real pack
    (CHROMA_TEST_PACK_DIR, admission-checked through production
    require_installed), the pinned stack, AND a CUDA device --
    the seam cannot occur without one. Skips -- never fakes --
    when any of the three is absent. On pre-fix code the refine
    raises the device RuntimeError and the test fails; after
    _denoise places the handed-off tensors on the pipeline's
    execution device, the refine completes and returns the
    repainted image.
    """

    PROBE = 'a photograph of a woman'

    def setUp(self):
        try:
            import diffusers  # noqa: F401
            import torch
            import transformers  # noqa: F401
            from PIL import Image  # noqa: F401
        except ImportError as exc:
            self.skipTest(f'pinned tiny-refine checks need the '
                          f'pinned library stack: {exc}')
        pack = os.environ.get('CHROMA_TEST_PACK_DIR', '').strip()
        if not pack:
            self.skipTest('CHROMA_TEST_PACK_DIR is not set; no real '
                          'pack to refine against')
        self.pack = Path(pack)
        try:
            chroma.require_installed(self.pack)
        except Exception as exc:
            self.skipTest(f'pinned pack is incomplete: {exc}')
        if not torch.cuda.is_available():
            self.skipTest('the embed device seam needs a CUDA '
                          'execution device; none is available')

    def test_tiny_real_refine_completes_end_to_end(self):
        from PIL import Image
        image = Image.new('RGB', (256, 256), (120, 90, 60))
        out = chroma.refine(str(self.pack), image, self.PROBE,
                            denoise=0.35, steps=8, cfg=3.5,
                            seed=424242)
        self.assertEqual(out.size, (256, 256),
                         'the refine did not return an image of '
                         'the input size')
        self.assertNotEqual(out.tobytes(), image.tobytes(),
                            'the refine returned the base image '
                            'untouched; no denoise ran')


if __name__ == '__main__':
    unittest.main()
