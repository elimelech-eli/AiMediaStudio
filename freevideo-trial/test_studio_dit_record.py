"""PR #83 tests: the record states the executed DiT mode, always.

Origin (2026-12-25, the PR #82 acceptance investigation): #82's
per-job path was correct, but the pack's persisted DiT toggle
(dit-choice.json) had read {"mode": "base"} since 2026-12-23, so
model-less Qwen jobs silently ran Base for two days while their
records carried NO dit_mode at all -- and Base runs were filed
and compared against as "Turbo". The absence was the defect:
finish_image stamps only what the Service state offers, the
Service took the mode from a fallback chain whose last leg echoed
the REQUEST (row or value.get('dit_mode') or value.get('dit')),
and the worker's refine-phase and error rows carried no mode.

Design under test (records assert executions, never requests):
the worker's result row ALWAYS carries the runner's resolved
dit_mode -- the mode dit_path actually loaded, post-verification
-- for every job the Qwen runner serves, requested or not, on
success and on failure alike; the refine-phase row repeats the
stage-1 runner's executed mode it was handed across the recycle;
Service.infer() takes the mode from the worker's row ALONE (a row
without one yields a state without one, even when the request
asked for a mode by name); finish_image stamps row['dit_mode']
on completed AND failed Qwen jobs whenever the state carries an
executed mode; deep health surfaces the EFFECTIVE global mode
(env > toggle file > default, the engine's own resolution) as
its own check line; and the queue strips the four server-side
internal keys (_lora_path, _lora_sha256, _trained_lora,
_dit_mode) from every payload at enqueue -- the single capture
point, upstream of the dispatch that mints the queue's own.
"""
import importlib.util
import json
import os
import queue as queue_module
import sys
import tempfile
import threading
import time as _time
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).parent
IMAGE_GEN = HERE / 'FreeVideo/freevideo_engine/image_gen'
for _p in (str(HERE), str(HERE / 'FreeVideo')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PNG_1PX = bytes.fromhex(
    '89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489'
    '0000000a49444154789c63000100000500010d0a2db40000000049454e44ae426082')


def _pil_absent():
    try:
        return importlib.util.find_spec('PIL') is None
    except (ImportError, ValueError):
        return True


if _pil_absent():
    # Same import-only stand-in as test_studio_base_dit (PR #82):
    # importing the real studio pulls PIL in transitively; the bare
    # CI interpreter has none.
    _pil = types.ModuleType('PIL')
    _pil.Image = types.ModuleType('PIL.Image')
    _pil.ImageOps = types.ModuleType('PIL.ImageOps')
    sys.modules.setdefault('PIL', _pil)
    sys.modules.setdefault('PIL.Image', _pil.Image)
    sys.modules.setdefault('PIL.ImageOps', _pil.ImageOps)

import studio  # noqa: E402
import studio_health  # noqa: E402
from studio_queue import JobQueue  # noqa: E402
from workspace_store import WorkspaceStore  # noqa: E402

try:
    from PIL import Image as _PILImage
    HAVE_PIL = hasattr(_PILImage, 'open')
except ImportError:
    HAVE_PIL = False


# ------------------------------------------------------- engine loading

def _load_engine():
    """The REAL image_pack + chroma_refine + dit_choice + service +
    worker under a synthetic package (the test_studio_base_dit
    pattern): image_pack's heavy siblings stubbed, the rest
    genuine."""
    pkg_name = 'ditrecord'
    if pkg_name + '.image_gen.service' in sys.modules:
        gen = sys.modules[pkg_name + '.image_gen']
        return gen.dit_choice, gen.service, gen.worker
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = []
    gen = types.ModuleType(pkg_name + '.image_gen')
    gen.__path__ = []
    sys.modules[pkg_name] = pkg
    sys.modules[pkg_name + '.image_gen'] = gen
    pkg.image_gen = gen
    for name in ('disk_space', 'model_repair', 'network', 'provision'):
        stub = types.ModuleType('%s.%s' % (pkg_name, name))
        sys.modules['%s.%s' % (pkg_name, name)] = stub
        setattr(pkg, name, stub)
    locking = types.ModuleType(pkg_name + '.locking')
    locking.runtime_lock = None
    sys.modules[pkg_name + '.locking'] = locking
    setattr(pkg, 'locking', locking)
    monitoring = types.ModuleType(pkg_name + '.monitoring')
    monitoring.save = None
    sys.modules[pkg_name + '.monitoring'] = monitoring
    setattr(pkg, 'monitoring', monitoring)

    def load(modname, filename):
        spec = importlib.util.spec_from_file_location(
            '%s.image_gen.%s' % (pkg_name, modname), IMAGE_GEN / filename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        setattr(gen, modname, module)
        spec.loader.exec_module(module)
        return module

    load('image_pack', 'image_pack.py')
    load('chroma_refine', 'chroma_refine.py')
    dit_choice = load('dit_choice', 'dit_choice.py')
    service = load('service', 'service.py')
    worker = load('worker', 'worker.py')
    return dit_choice, service, worker


dit_choice, engine_service, engine_worker = _load_engine()


# ------------------------------------------------------- engine worker

class _FakeImage:
    def save(self, target, format=None):
        target.write(b'IMG-BYTES')


class _FakeRunner:
    def __init__(self, mode):
        self.dit_mode = mode
        self.closed = False

    def generate(self, prompt, **kwargs):
        return _FakeImage()

    def stats(self):
        return {'plan': {'fake': True}}

    def close(self):
        self.closed = True


class _ExplodingRunner(_FakeRunner):
    def generate(self, prompt, **kwargs):
        raise RuntimeError('runner died mid-generation')


class _Pipe:
    """serve()'s stdin/stdout pair (the PR #82 harness): request
    lines in via a queue, output lines collected under a lock."""

    def __init__(self):
        self.inbox = queue_module.Queue()
        self.chunks = []
        self.lock = threading.Lock()

    def readline(self, size=-1):
        try:
            return self.inbox.get(timeout=30)
        except queue_module.Empty:
            return ''

    def write(self, text):
        with self.lock:
            self.chunks.append(text)

    def flush(self):
        pass

    def send(self, row):
        self.inbox.put(json.dumps(row) + '\n')

    def release(self):
        self.inbox.put('')

    def rows(self):
        with self.lock:
            text = ''.join(self.chunks)
        return [json.loads(line) for line in text.splitlines()
                if line.strip()]


class _WorkerHarness:
    """serve() against a _Pipe with a fake-runner factory whose
    runners resolve their mode exactly as ImageRunner does:
    the explicit mode when one is requested, else dit_choice's
    global resolution (env > pack toggle > turbo)."""

    runner_class = _FakeRunner

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.pack = Path(self.temp.name) / 'pack'
        self.pack.mkdir()
        self._env = os.environ.pop('STUDIO_IMAGE_DIT', None)
        self.addCleanup(self._restore_env)
        self.pipe = _Pipe()
        self.thread = threading.Thread(
            target=engine_worker.serve,
            kwargs=dict(pack_dir=str(self.pack), device='cpu',
                        idle_seconds=30., stream=self.pipe,
                        output=self.pipe, factory=self._factory),
            daemon=True)
        self.thread.start()
        self.addCleanup(self._stop)
        self.seen = 0
        self.count = 0

    def _restore_env(self):
        if self._env is None:
            os.environ.pop('STUDIO_IMAGE_DIT', None)
        else:
            os.environ['STUDIO_IMAGE_DIT'] = self._env

    def _stop(self):
        self.pipe.release()
        self.thread.join(timeout=30)

    def _factory(self, pack_dir, device, progress=None, dit_mode=None):
        mode = dit_mode if dit_mode is not None else \
            dit_choice.dit_mode(pack_dir)
        return self.runner_class(mode)

    def _toggle(self, mode):
        (self.pack / 'dit-choice.json').write_text(
            json.dumps({'mode': mode}), encoding='utf-8')

    def request(self, **extra):
        self.count += 1
        value = dict(action='generate', prompt='A portrait',
                     width=256, height=256, seed=7, images=[],
                     loras=[], path=str(
                         Path(self.temp.name) / ('out%d.png' % self.count)))
        value.update(extra)
        self.pipe.send(value)
        deadline = _time.time() + 30
        while _time.time() < deadline:
            rows = [r for r in self.pipe.rows()
                    if r.get('phase') in ('result', 'error')]
            if len(rows) > self.seen:
                self.seen += 1
                return rows[-1]
            _time.sleep(0.01)
        self.fail('worker produced no result row')

class WorkerDitRecordTests(_WorkerHarness, unittest.TestCase):
    """The worker's result row states the executed mode for a
    model-less job -- the D-incident posture -- in both modes."""

    def test_model_less_job_reports_turbo_by_default(self):
        row = self.request()
        self.assertEqual(row['phase'], 'result')
        self.assertEqual(row['dit_mode'], 'turbo')

    def test_model_less_job_reports_the_toggle_mode(self):
        """No mode named anywhere in the job, the pack toggle on
        Base -- the row must say 'base', because that is what
        executed."""
        self._toggle('base')
        row = self.request()
        self.assertEqual(row['phase'], 'result')
        self.assertEqual(row['dit_mode'], 'base')


class WorkerErrorDitRecordTests(_WorkerHarness, unittest.TestCase):
    """Failure rows carry the built runner's executed mode too,
    so a failed job's record states its mode on the same terms
    as a completed one's."""

    runner_class = _ExplodingRunner

    def test_error_row_carries_the_requested_runners_mode(self):
        row = self.request(dit='base')
        self.assertEqual(row['phase'], 'error')
        self.assertEqual(row['dit_mode'], 'base')

    def test_error_row_carries_a_model_less_runners_mode(self):
        self._toggle('base')
        row = self.request()
        self.assertEqual(row['phase'], 'error')
        self.assertEqual(row['dit_mode'], 'base')


# ------------------------------------------------------- engine Service

class ServiceDitRecordTests(unittest.TestCase):
    """infer() takes the mode from the worker's row ALONE: the
    request can neither supply it nor echo it."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.inputs = Path(self.temp.name) / 'inputs'
        self.inputs.mkdir(parents=True)
        self.service = engine_service.Service(
            lambda: (Path(self.temp.name), {'model_root': 'unused'}),
            lambda: str(self.inputs))
        self.service._busy = True

    def fake_session(self, rows):
        session = types.SimpleNamespace(
            rows=queue_module.Queue(), sent=[],
            process=types.SimpleNamespace(exited=False))

        def send(**kwargs):
            session.sent.append(kwargs)

        session.send = send
        session.close = lambda: None
        for row in rows:
            session.rows.put(row)
        return session

    def value(self, target, **extra):
        value = dict(prompt='A portrait', width=256, height=256,
                     seed=7, images=[], loras=[], path=str(target))
        value.update(extra)
        return value

    def _write_png(self, target):
        with _PILImage.new('RGB', (256, 256)) as image:
            image.save(str(target), format='PNG')

    def test_error_state_carries_the_rows_mode(self):
        session = self.fake_session([
            {'phase': 'error', 'code': 'generation_failed',
             'error_type': 'RuntimeError', 'error_detail': 'boom',
             'dit_mode': 'base'}])
        target = Path(self.temp.name) / 'out.png'
        self.service.infer(session, self.value(target, dit='turbo'))
        self.assertEqual(self.service.state['phase'], 'failed')
        self.assertEqual(self.service.state['dit_mode'], 'base')

    def test_error_state_without_a_row_mode_stays_unstamped(self):
        session = self.fake_session([
            {'phase': 'error', 'code': 'generation_failed',
             'error_type': 'RuntimeError', 'error_detail': 'boom'}])
        target = Path(self.temp.name) / 'out.png'
        self.service.infer(session, self.value(target, dit='base'))
        self.assertEqual(self.service.state['phase'], 'failed')
        self.assertNotIn('dit_mode', self.service.state)

    @unittest.skipIf(not HAVE_PIL, 'infer validates results with PIL')
    def test_row_mode_is_the_recorded_mode_not_the_request(self):
        target = Path(self.temp.name) / 'out.png'
        self._write_png(target)
        session = self.fake_session([
            {'phase': 'result', 'path': str(target), 'seconds': 5.0,
             'plan': None, 'dit_mode': 'base'}])
        # The request asked for turbo; the runner ran base. The
        # record states the execution.
        self.service.infer(session, self.value(target, dit='turbo'))
        self.assertEqual(self.service.state['phase'], 'complete')
        self.assertEqual(self.service.state['dit_mode'], 'base')

    @unittest.skipIf(not HAVE_PIL, 'infer validates results with PIL')
    def test_missing_row_mode_is_never_echoed_from_the_request(self):
        """The anti-echo regression: a worker row lacking the
        executed mode yields a state with NO dit_mode, even when
        the request named one twice over ('dit' and 'dit_mode').
        The pre-#83 fallback chain would have stamped the asked
        mode onto a job that may have run another."""
        target = Path(self.temp.name) / 'out.png'
        self._write_png(target)
        session = self.fake_session([
            {'phase': 'result', 'path': str(target), 'seconds': 5.0,
             'plan': None}])
        self.service.infer(session, self.value(
            target, dit='base', dit_mode='base'))
        self.assertEqual(self.service.state['phase'], 'complete')
        self.assertNotIn('dit_mode', self.service.state)

    @unittest.skipIf(not HAVE_PIL, 'infer validates results with PIL')
    def test_handoff_chain_carries_the_executed_mode(self):
        """Refine jobs: the stage-1 handoff row's executed mode
        crosses the recycle (Service-built phase-2 value) and the
        refine worker's result row states it again -- the final
        state takes it from that row, not from the request."""
        target = Path(self.temp.name) / 'out.png'
        base = Path(str(target) + '.base.png')
        base.write_bytes(b'base')
        first = self.fake_session([
            {'phase': 'handoff', 'path': str(base), 'plan': None,
             'seconds': 12.5, 'dit_mode': 'base'}])
        second = self.fake_session([
            {'phase': 'result', 'path': str(target), 'seconds': 30.0,
             'plan': None, 'dit_mode': 'base'}])

        def recycle(old):
            old.process.exited = True
            self._write_png(target)
            return second

        value = self.value(target, refine={'denoise': 0.35})
        returned = self.service.infer(first, value, recycle=recycle)
        self.assertIs(returned, second)
        self.assertEqual(second.sent[0]['dit_mode'], 'base')
        self.assertEqual(self.service.state['phase'], 'complete')
        self.assertEqual(self.service.state['dit_mode'], 'base')


# ------------------------------------------------------- studio finish

class _RecordingDitService:
    """Stand-in at the engine boundary whose status() replays a
    scripted terminal state -- including, or deliberately without,
    an executed dit_mode."""

    def __init__(self, folder, terminal):
        self.calls = []
        self.terminal = terminal
        result = Path(folder) / 'uploads' / 'freevideo-image' / 'result.png'
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_bytes(PNG_1PX)

    def start(self, action, value, checkpoint_directory=None):
        self.calls.append(json.loads(json.dumps(value)))
        return {'job': 'fake-job-%d' % len(self.calls)}

    def status(self, key):
        return dict(self.terminal)

    def busy(self):
        return False

    def cancel(self, key):
        pass

    def stop_for_generation(self):
        pass


def _engine_stub_modules():
    pkg = types.ModuleType('freevideo_engine')
    pkg.__path__ = []
    gen = types.ModuleType('freevideo_engine.image_gen')
    gen.__path__ = []
    service = types.ModuleType('freevideo_engine.image_gen.service')
    service.Service = type('Service', (), {})
    chroma = types.ModuleType('freevideo_engine.image_gen.chroma_refine')
    chroma.validate_refine = lambda value: value
    pkg.image_gen = gen
    gen.service = service
    gen.chroma_refine = chroma
    return {'freevideo_engine': pkg,
            'freevideo_engine.image_gen': gen,
            'freevideo_engine.image_gen.service': service,
            'freevideo_engine.image_gen.chroma_refine': chroma}


def _drain_studio(app):
    # PR #89 (Item 3) teardown discipline: join the Studio's
    # background writers (the finish threads and their auto-audit
    # tails) BEFORE the suite's TemporaryDirectory is removed.
    # Suites register this with addCleanup AFTER temp.cleanup, so
    # LIFO runs the drain first. A writer still holding files
    # inside the tree while Windows removes it was this suite's
    # WinError 145 (ERROR_DIR_NOT_EMPTY) in the PR #83/#85 CI
    # runs. The drain is deterministic -- it joins the tracked
    # threads, it does not wait a fixed time -- and a writer that
    # outlives it fails the teardown loudly here instead of
    # corrupting the cleanup.
    if not app.drain_job_threads(timeout=120):
        raise AssertionError(
            'Studio job threads still alive at teardown')


class StudioFinishDitRecordTests(unittest.TestCase):
    """finish_image stamps the executed mode on model-less jobs
    and on failures alike; a state without one stamps nothing."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name) / 'root')
        self.w = self.store.create('DiT record test')['id']
        self.folder = self.store.folder(self.w)
        self.app = studio.Studio(self.folder)
        self.addCleanup(_drain_studio, self.app)
        self.app.image_info = lambda: {'ready': True, 'model': 'qwen',
                                       'install': {}}

    def run_job(self, terminal, settings=None):
        service = _RecordingDitService(self.folder, terminal)
        self.app.image_service = service
        with mock.patch.dict(sys.modules, _engine_stub_modules()):
            row = self.app.start_image(
                dict(settings or {'prompt': 'A portrait', 'seed': 3}))
            deadline = _time.time() + 30
            while self.app.image_current and _time.time() < deadline:
                _time.sleep(0.01)
        saved = json.loads(
            (self.folder / 'image-jobs' / row['id'] / 'job.json')
            .read_text(encoding='utf-8'))
        return saved

    def test_model_less_completion_stamps_the_executed_mode(self):
        """The D incident at the Studio level: the job named no
        model and no mode; the runner executed under the pack
        toggle's Base; the record must say 'base'."""
        saved = self.run_job({'phase': 'complete',
                              'file': 'freevideo-image/result.png',
                              'dit_mode': 'base'})
        self.assertEqual(saved['status'], 'completed')
        self.assertEqual(saved['dit_mode'], 'base')

    def test_failed_job_stamps_the_executed_mode(self):
        saved = self.run_job({'phase': 'failed',
                              'error': 'generation_failed',
                              'error_detail': 'RuntimeError: boom',
                              'dit_mode': 'base'})
        self.assertEqual(saved['status'], 'failed')
        self.assertEqual(saved['dit_mode'], 'base')

    def test_state_without_a_mode_stamps_nothing(self):
        saved = self.run_job({'phase': 'complete',
                              'file': 'freevideo-image/result.png'})
        self.assertEqual(saved['status'], 'completed')
        self.assertNotIn('dit_mode', saved)
        saved = self.run_job({'phase': 'failed',
                              'error': 'generation_failed'})
        self.assertEqual(saved['status'], 'failed')
        self.assertNotIn('dit_mode', saved)


# ------------------------------------------------------- deep health

class DeepHealthDitTests(unittest.TestCase):
    """The effective global DiT mode as a health line: the
    engine's own resolution (env > toggle file > default),
    fail-soft like every other check."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.pack = Path(self.temp.name) / 'pack'
        self.pack.mkdir()
        self._env = os.environ.pop('STUDIO_IMAGE_DIT', None)
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        if self._env is None:
            os.environ.pop('STUDIO_IMAGE_DIT', None)
        else:
            os.environ['STUDIO_IMAGE_DIT'] = self._env

    def _toggle(self, mode):
        (self.pack / 'dit-choice.json').write_text(
            json.dumps({'mode': mode}), encoding='utf-8')

    def check(self, pack=None):
        result = studio_health.deep_health(
            {'pack_dir': self.pack if pack is None else pack})
        return result['checks']['dit_global_mode']

    def test_toggle_mode_is_reported(self):
        self._toggle('base')
        row = self.check()
        self.assertEqual(row['status'], 'ok')
        self.assertEqual(row['mode'], 'base')
        self.assertEqual(row['source'], 'toggle')
        self.assertEqual(row['toggle'], 'base')
        self.assertIsNone(row['env_override'])

    def test_env_override_is_reported(self):
        self._toggle('turbo')
        with mock.patch.dict(os.environ, {'STUDIO_IMAGE_DIT': 'base'}):
            row = self.check()
        self.assertEqual(row['status'], 'ok')
        self.assertEqual(row['mode'], 'base')
        self.assertEqual(row['source'], 'env')
        self.assertEqual(row['env_override'], 'base')

    def test_default_is_turbo(self):
        row = self.check()
        self.assertEqual(row['status'], 'ok')
        self.assertEqual(row['mode'], 'turbo')
        self.assertEqual(row['source'], 'default')

    def test_broken_pack_dir_fails_soft(self):
        broken = Path(self.temp.name) / 'a-file-not-a-pack'
        broken.write_bytes(b'not a directory')
        result = studio_health.deep_health({'pack_dir': broken})
        row = result['checks']['dit_global_mode']
        self.assertEqual(row['status'], 'fail')
        self.assertIn('missing', row['error'])
        # The assembly survives its own failing check.
        self.assertIn('pinned_stack', result['checks'])
        self.assertIn('dit_global_mode', result['failed'])

    def test_missing_pack_dir_root_is_unavailable_not_failed(self):
        result = studio_health.deep_health({})
        row = result['checks']['dit_global_mode']
        self.assertEqual(row['status'], 'unavailable')
        self.assertNotIn('dit_global_mode', result['failed'] or [])

    def test_garbage_env_mode_is_a_named_fail(self):
        with mock.patch.dict(os.environ,
                             {'STUDIO_IMAGE_DIT': 'distilled'}):
            row = self.check()
        self.assertEqual(row['status'], 'fail')
        self.assertEqual(row['mode'], 'distilled')
        self.assertIn('not a valid mode', row['error'])


# ------------------------------------------------------- queue strip

class _FakeModels:
    def __init__(self, installed):
        self.installed = installed

    def image_optional(self):
        return [dict(id='image-dit-base', component='dit',
                     installed=self.installed,
                     status='installed' if self.installed
                     else 'not-installed')]


class QueueStripTests(unittest.TestCase):
    """Enqueue is the trust boundary: the four internal keys a
    payload carries in are gone before the row exists; the
    queue's own dispatch stamps are minted afterwards, by the
    queue, from the model_id alone."""

    FORGED = {'_lora_path': '/evil/weights.safetensors',
              '_lora_sha256': 'f' * 64,
              '_trained_lora': {'id': 'forged', 'path': '/evil',
                                'strength': 1.0},
              '_dit_mode': 'turbo'}

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name) / 'root')
        self.w = self.store.create('DiT strip test')['id']
        self.folder = self.store.folder(self.w)
        self.app = studio.Studio(self.folder)
        self.addCleanup(_drain_studio, self.app)
        self.models = _FakeModels(installed=True)
        hub = types.SimpleNamespace(
            store=self.store, gate=threading.RLock(), reserved=False,
            instances={}, busy=lambda **kw: False, models=self.models)
        hub.studio = lambda w: self.app
        self.queue = JobQueue(hub)

    def test_enqueue_strips_all_four_internal_keys(self):
        settings = dict(prompt='A portrait', seed=3)
        settings.update(self.FORGED)
        returned = self.queue.enqueue(self.w, 'image', settings)
        for key in self.FORGED:
            self.assertNotIn(key, returned['settings'])
        row = next(j for j in self.queue.doc['jobs']
                   if j['id'] == returned['id'])
        for key in self.FORGED:
            self.assertNotIn(key, row['settings'])
        # The caller's own dict is not mutated by the strip.
        for key in self.FORGED:
            self.assertIn(key, settings)

    def test_enqueue_strips_on_other_engines_too(self):
        returned = self.queue.enqueue(
            self.w, 'video', dict(prompt='A clip', _dit_mode='base',
                                  _lora_path='/evil'))
        self.assertNotIn('_dit_mode', returned['settings'])
        self.assertNotIn('_lora_path', returned['settings'])

    def test_dispatch_stamps_the_queues_own_mode_after_the_strip(self):
        """A forged '_dit_mode': 'turbo' riding beside model_id
        'image-dit-base' is stripped at enqueue; dispatch then
        stamps the mode the job earned from the model_id alone --
        'base', the queue's value, never the payload's."""
        from studio_model_swap import ModelResidency
        self.queue.available_gpu = lambda row: True
        self.queue.residency = ModelResidency(probe=lambda: 8192)
        service = _RecordingDitService(
            self.folder, {'phase': 'complete',
                          'file': 'freevideo-image/result.png',
                          'dit_mode': 'base'})
        self.app.image_service = service
        self.app.image_info = lambda: {'ready': True, 'model': 'qwen',
                                       'install': {}}
        settings = dict(prompt='A portrait',
                        model_id='image-dit-base', seed=3)
        settings.update(self.FORGED)
        with mock.patch.dict(sys.modules, _engine_stub_modules()):
            row = self.queue.enqueue(self.w, 'image', settings)
            self.assertNotIn('_dit_mode', row['settings'])
            deadline = _time.time() + 30
            while _time.time() < deadline:
                self.queue.tick()
                queued = next(j for j in self.queue.doc['jobs']
                              if j['id'] == row['id'])
                if queued['settings'].get('_dit_mode') == 'base':
                    break
                if not self.app.image_current and service.calls:
                    break
                _time.sleep(0.01)
        queued = next(j for j in self.queue.doc['jobs']
                      if j['id'] == row['id'])
        self.assertEqual(queued['settings']['_dit_mode'], 'base')
        self.assertEqual(len(service.calls), 1)
        self.assertEqual(service.calls[0]['dit'], 'base')


if __name__ == '__main__':
    unittest.main()
