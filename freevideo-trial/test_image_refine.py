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

The suite loads service.py / worker.py / chroma_refine.py by file path
under a synthetic package (the test_image_pack_catalog.py pattern), with
the engine siblings stubbed and the GPU modules faked at the worker
factory seam -- stdlib only, no torch, no GPU.
"""
import importlib.util
import io
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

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
        for rel in chroma.FILES.values():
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

    def serve(self, refine_value, target):
        value = dict(JOB, images=[], loras=[], path=str(target))
        if refine_value is not None:
            value['refine'] = refine_value
        stream = LineStream(json.dumps(dict(action='generate', **value)) + '\n')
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
                         factory=lambda pack_dir, device, progress=None: self.runner)
        finally:
            for name, previous in saved.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous
        stream.release()
        return [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]

    def test_refined_output_is_what_gets_saved(self):
        chroma.refine = self.fake_refine
        target = Path(self.tmp.name) / 'out.png'
        rows = self.serve(chroma.validate_refine({'denoise': 0.35}), target)
        results = [row for row in rows if row.get('phase') == 'result']
        self.assertEqual(len(results), 1, rows)
        self.assertEqual(results[0]['path'], str(target))
        # Provenance: the bytes on disk are the refine stage's return value,
        # not the base image the Qwen runner produced.
        self.assertEqual(target.read_bytes(), b'REFINED-IMAGE')
        self.assertEqual(len(self.calls), 1)
        _, base_image, prompt, kwargs, runner_closed = self.calls[0]
        self.assertEqual(base_image.marker, b'BASE-IMAGE')
        self.assertEqual(prompt, JOB['prompt'])
        self.assertEqual((kwargs['denoise'], kwargs['steps'], kwargs['cfg']),
                         (0.35, 24, 3.5))
        # The runner was already closed to free VRAM when Chroma loaded,
        # and the job still completed -- the plan is read before the
        # close, not after (the latent stats() crash).
        self.assertTrue(runner_closed)

    def test_no_refine_saves_base_and_never_calls_chroma(self):
        chroma.refine = self.fake_refine
        target = Path(self.tmp.name) / 'out.png'
        rows = self.serve(None, target)
        self.assertEqual([row.get('phase') for row in rows], ['result'])
        self.assertEqual(target.read_bytes(), b'BASE-IMAGE')
        self.assertEqual(self.calls, [])

    def test_refine_failure_fails_job_and_saves_nothing(self):
        def broken(pack_dir, image, prompt, **kwargs):
            raise ValueError('Chroma refine not installed; download in Settings: x')
        chroma.refine = broken
        target = Path(self.tmp.name) / 'out.png'
        rows = self.serve(chroma.validate_refine({'denoise': 0.35}), target)
        self.assertIn('error', [row.get('phase') for row in rows])
        self.assertNotIn('result', [row.get('phase') for row in rows])
        self.assertFalse(target.exists())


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
        for rel in chroma.FILES.values():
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


class WorkerHandoffTests(WorkerRefineTests):
    """The worker's refine branch: close the runner, run the verified
    handoff gate, and only then let Chroma spend memory."""

    def setUp(self):
        super().setUp()
        self.events = []
        self._release = chroma.release_resident_memory
        self.addCleanup(setattr, chroma, 'release_resident_memory', self._release)

    def recording_release(self):
        self.events.append(('release', self.runner.closed))
        return {'vram_free_bytes': None, 'ram_free_bytes': None}

    def recording_refine(self, pack_dir, image, prompt, **kwargs):
        self.events.append(('refine', self.runner.closed))
        return FakeImage(b'REFINED-IMAGE')

    def test_handoff_order_close_gate_refine(self):
        chroma.release_resident_memory = self.recording_release
        chroma.refine = self.recording_refine
        target = Path(self.tmp.name) / 'out.png'
        rows = self.serve(chroma.validate_refine({'denoise': 0.35}), target)
        self.assertIn('result', [row.get('phase') for row in rows])
        self.assertEqual(target.read_bytes(), b'REFINED-IMAGE')
        # The gate ran after the runner closed and before Chroma.
        self.assertEqual(self.events, [('release', True), ('refine', True)])

    def test_gate_failure_is_no_memory_and_saves_nothing(self):
        def starved():
            raise MemoryError('the previous stage did not release the host')
        chroma.release_resident_memory = starved
        chroma.refine = self.recording_refine
        target = Path(self.tmp.name) / 'out.png'
        rows = self.serve(chroma.validate_refine({'denoise': 0.35}), target)
        errors = [row for row in rows if row.get('phase') == 'error']
        self.assertEqual(len(errors), 1, rows)
        self.assertEqual(errors[0].get('code'), 'no_memory')
        self.assertNotIn('result', [row.get('phase') for row in rows])
        self.assertFalse(target.exists())
        self.assertEqual(self.events, [])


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


if __name__ == '__main__':
    unittest.main()
