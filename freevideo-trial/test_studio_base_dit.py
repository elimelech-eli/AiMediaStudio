"""PR #82 tests: per-job Base DiT selection on the Qwen route.

Origin (2026-12-25): the base (non-Turbo) Qwen DiT -- the 25-step
schedule every Studio LoRA was trained on -- was reachable only as
a GLOBAL mode of the Qwen route: the engine's dit_choice resolved
env STUDIO_IMAGE_DIT > the pack's dit-choice.json > 'turbo', and
the runner's DiT is fixed at construction. A job could not name
it: studio_models.CATALOG had no 'image-dit-base' row, so
settings.model_id='image-dit-base' died in the queue with "Model
swap failed: unknown model_id", and the only way to generate on
Base was flipping the global toggle for every job.

Design under test (side by side; Turbo stays the default and the
global toggle, the env override and every model-less job behave
exactly as before): the catalog gains a managed 'image-dit-base'
row (the Base file is the image pack's optional 'dit' component;
residency is the same ManagedAdapter bookkeeping 'image-qwen'
gets); the queue verifies the Base pack file is installed at
dispatch (presence + declared size, the image_optional check) and
stamps the mode into the row settings as '_dit_mode' -- minted
from the model_id alone, in the _lora_path convention, so a
payload-carried stamp is overwritten or removed at every
dispatch; start_image mints the engine value's 'dit' from that
stamp alone (a payload 'dit' key is never read) and refuses a
direct, unstamped 'image-dit-base' call by name; the engine
Service validates the mode and carries it on its own key;
dit_choice/dit_path take an explicit mode with precedence
explicit > env > pack toggle file > 'turbo'; the worker builds
its runner for the requested mode and REBUILDS on a mismatch --
a Base job never rides a warm Turbo runner, nor the reverse --
and reports the mode the runner actually loaded on its result
row, which the Service and finish_image carry onto the finished
record. A job naming both 'image-dit-base' and a trained LoRA
resolves the LoRA through the training catalog (PR #81) and
attaches it on the Base route in the same generation.
"""
import importlib.util
import io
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

PNG_1PX = bytes.fromhex(
    '89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489'
    '0000000a49444154789c63000100000500010d0a2db40000000049454e44ae426082')


def _pil_absent():
    try:
        return importlib.util.find_spec('PIL') is None
    except (ImportError, ValueError):
        return True


if _pil_absent():
    # Same import-only stand-in as test_studio_qwen_lora (PR #81):
    # importing the real studio pulls PIL in transitively; the bare
    # CI interpreter has none.
    _pil = types.ModuleType('PIL')
    _pil.Image = types.ModuleType('PIL.Image')
    _pil.ImageOps = types.ModuleType('PIL.ImageOps')
    sys.modules.setdefault('PIL', _pil)
    sys.modules.setdefault('PIL.Image', _pil.Image)
    sys.modules.setdefault('PIL.ImageOps', _pil.ImageOps)

import studio  # noqa: E402
import studio_training as tr  # noqa: E402
from studio_models import CATALOG, registry_entry  # noqa: E402
from studio_model_swap import ModelResidency  # noqa: E402
from studio_queue import JobQueue, TERMINAL  # noqa: E402
from workspace_store import WorkspaceStore  # noqa: E402


# ------------------------------------------------------- engine loading

def _load_engine():
    """The REAL image_pack + chroma_refine + dit_choice + service +
    worker under a synthetic package (the test_studio_qwen_lora
    pattern): image_pack's heavy siblings stubbed, the rest
    genuine."""
    pkg_name = 'basedit'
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

try:
    from PIL import Image as _PILImage
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False


# ------------------------------------------------------- dit_choice

class DitChoiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.pack = Path(self.temp.name)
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

    def test_default_is_turbo(self):
        self.assertEqual(dit_choice.dit_mode(self.pack), 'turbo')

    def test_pack_toggle_beats_default(self):
        self._toggle('base')
        self.assertEqual(dit_choice.dit_mode(self.pack), 'base')

    def test_env_beats_pack_toggle(self):
        self._toggle('turbo')
        with mock.patch.dict(os.environ, {'STUDIO_IMAGE_DIT': 'base'}):
            self.assertEqual(dit_choice.dit_mode(self.pack), 'base')

    def test_explicit_beats_env_and_toggle(self):
        self._toggle('base')
        with mock.patch.dict(os.environ, {'STUDIO_IMAGE_DIT': 'base'}):
            self.assertEqual(
                dit_choice.dit_mode(self.pack, mode='turbo'), 'turbo')
        self._toggle('turbo')
        with mock.patch.dict(os.environ, {'STUDIO_IMAGE_DIT': 'turbo'}):
            self.assertEqual(
                dit_choice.dit_mode(self.pack, mode='base'), 'base')

    def test_explicit_invalid_mode_is_refused(self):
        with self.assertRaises(ValueError):
            dit_choice.dit_mode(self.pack, mode='distilled')

    def test_turbo_path_resolves_flat_and_nested(self):
        flat = self.pack / 'qwen_image_2.1_turbo_int8_convrot.safetensors'
        flat.write_bytes(b'turbo')
        path, mode = dit_choice.dit_path(self.pack)
        self.assertEqual((path, mode), (flat, 'turbo'))
        nested_dir = self.pack / 'diffusion_models'
        nested_dir.mkdir()
        nested = nested_dir / flat.name
        nested.write_bytes(b'turbo')
        path, mode = dit_choice.dit_path(self.pack)
        self.assertEqual((path, mode), (nested, 'turbo'))

    def test_base_path_verifies_the_pinned_file(self):
        import hashlib
        body = b'base-dit-bytes'
        target = self.pack / 'diffusion_models' / \
            'qwen_image_2.1_int8_convrot.safetensors'
        target.parent.mkdir(parents=True)
        target.write_bytes(body)
        row = {'bytes': len(body),
               'sha256': hashlib.sha256(body).hexdigest()}
        with mock.patch.object(dit_choice, '_base_row', lambda: row):
            path, mode = dit_choice.dit_path(self.pack, mode='base')
        self.assertEqual((path, mode), (target, 'base'))

    def test_base_path_missing_file_fails_loud(self):
        row = {'bytes': 3, 'sha256': 'x' * 64}
        with mock.patch.object(dit_choice, '_base_row', lambda: row):
            with self.assertRaises(RuntimeError) as caught:
                dit_choice.dit_path(self.pack, mode='base')
        self.assertIn('missing', str(caught.exception))


# ------------------------------------------------------- engine Service

class ServiceDitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.inputs = Path(self.temp.name) / 'inputs'
        self.inputs.mkdir(parents=True)
        self.service = engine_service.Service(
            lambda: (Path(self.temp.name), {'model_root': 'unused'}),
            lambda: str(self.inputs))

    def request(self, **extra):
        value = dict(prompt='A portrait', width=256, height=256, seed=7)
        value.update(extra)
        return self.service.request(value)

    def test_dit_is_carried_when_named(self):
        self.assertEqual(self.request(dit='base')['dit'], 'base')
        self.assertEqual(self.request(dit='turbo')['dit'], 'turbo')

    def test_no_dit_keeps_the_pre82_shape(self):
        request = self.request()
        self.assertNotIn('dit', request)

    def test_invalid_dit_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            self.request(dit='distilled')
        self.assertEqual(str(caught.exception), 'invalid_dit')


# ------------------------------------------------------- engine worker

class _FakeImage:
    def save(self, target, format=None):
        target.write(b'IMG-BYTES')


class _FakeRunner:
    def __init__(self, mode):
        self.dit_mode = mode
        self.closed = False
        self.calls = []

    def generate(self, prompt, **kwargs):
        self.calls.append(kwargs)
        return _FakeImage()

    def stats(self):
        return {'plan': {'fake': True}}

    def close(self):
        self.closed = True


class _Pipe:
    """serve()'s stdin/stdout pair: request lines in via a queue
    (the pipe stays open between requests, like a live parent),
    output lines collected under a lock."""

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


class WorkerDitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.pack = Path(self.temp.name) / 'pack'
        self.pack.mkdir()
        self._env = os.environ.pop('STUDIO_IMAGE_DIT', None)
        self.addCleanup(self._restore_env)
        self.builds = []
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
        runner = _FakeRunner(mode)
        self.builds.append((dit_mode, runner))
        return runner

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

    def test_base_request_builds_a_base_runner(self):
        row = self.request(dit='base')
        self.assertEqual(row['phase'], 'result')
        self.assertEqual(row['dit_mode'], 'base')
        self.assertEqual([b[0] for b in self.builds], ['base'])

    def test_mode_change_rebuilds_in_both_directions(self):
        modes = [self.request()['dit_mode'],
                 self.request(dit='base')['dit_mode'],
                 self.request()['dit_mode']]
        self.assertEqual(modes, ['turbo', 'base', 'turbo'])
        self.assertEqual([b[0] for b in self.builds],
                         [None, 'base', None])
        self.assertTrue(self.builds[0][1].closed)
        self.assertTrue(self.builds[1][1].closed)
        self.assertFalse(self.builds[2][1].closed)

    def test_same_mode_requests_share_the_warm_runner(self):
        self.request(dit='base')
        self.request(dit='base')
        self.assertEqual(len(self.builds), 1)
        self.request()
        self.request()
        self.assertEqual(len(self.builds), 2)

    def test_explicit_mode_matching_the_global_build_is_reused(self):
        self.request()
        row = self.request(dit='turbo')
        self.assertEqual(row['dit_mode'], 'turbo')
        self.assertEqual(len(self.builds), 1)

    def test_explicit_mode_beats_the_env_override(self):
        os.environ['STUDIO_IMAGE_DIT'] = 'base'
        row = self.request()
        self.assertEqual(row['dit_mode'], 'base')
        row = self.request(dit='turbo')
        self.assertEqual(row['dit_mode'], 'turbo')
        self.assertEqual([b[0] for b in self.builds], [None, 'turbo'])
        self.assertTrue(self.builds[0][1].closed)


# ------------------------------------------------------- queue + studio hop

class FakeDitService:
    """Recording stand-in at the engine boundary, like PR #81's
    FakeImageService; its status reports the DiT mode the value it
    received implies (the real worker reports the runner's own
    loaded mode on its result row)."""

    def __init__(self, folder):
        self.calls = []
        result = Path(folder) / 'uploads' / 'freevideo-image' / 'result.png'
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_bytes(PNG_1PX)

    def start(self, action, value, checkpoint_directory=None):
        self.calls.append(json.loads(json.dumps(value)))
        return {'job': 'fake-job-%d' % len(self.calls)}

    def status(self, key):
        dit = self.calls[-1].get('dit', 'turbo') if self.calls else 'turbo'
        return {'phase': 'complete', 'file': 'freevideo-image/result.png',
                'dit_mode': dit}

    def busy(self):
        return False

    def cancel(self, key):
        pass

    def stop_for_generation(self):
        pass


class FakeModels:
    """The hub's model manager, reduced to the one surface the
    queue's DiT stamp consults: image_optional() install state."""

    def __init__(self, installed):
        self.installed = installed

    def image_optional(self):
        return [dict(id='image-dit-base', component='dit',
                     installed=self.installed,
                     status='installed' if self.installed
                     else 'not-installed')]


def _engine_stub_modules():
    """start_image imports the engine Service + validate_refine at
    call time (the PR #81 pattern; the real engine is covered by
    the engine test classes above)."""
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


def _job_source(base, arch=None, name='ckpt_000000500.safetensors',
                body=b'trained-lora-bytes'):
    folder = Path(base)
    out = folder / 'output'
    out.mkdir(parents=True, exist_ok=True)
    source = out / name
    source.write_bytes(body)
    if arch is not None:
        (folder / 'config.yaml').write_text(
            '        arch: %s\n' % arch, encoding='utf-8')
    return source


def _drain_studio(app):
    # PR #89 (Item 3) teardown discipline, same as the dit-record
    # suites: join the Studio's background writers (finish +
    # auto-audit threads) BEFORE the TemporaryDirectory is
    # removed -- registered after temp.cleanup, so LIFO runs the
    # drain first. Caught in this suite's own verification runs:
    # test_resume_reattaches_the_base_dit errored in cleanup with
    # Errno 39 (Directory not empty), the POSIX form of the
    # dit-record suites' WinError 145, while an audit writer was
    # still live in the tree.
    if not app.drain_job_threads(timeout=120):
        raise AssertionError(
            'Studio job threads still alive at teardown')


class QueueDitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name) / 'root')
        self.w = self.store.create('Base DiT hop test')['id']
        self.folder = self.store.folder(self.w)
        self.app = studio.Studio(self.folder)
        self.addCleanup(_drain_studio, self.app)
        self.models = FakeModels(installed=True)
        hub = types.SimpleNamespace(
            store=self.store, gate=threading.RLock(), reserved=False,
            instances={}, busy=lambda **kw: False, models=self.models)
        hub.studio = lambda w: self.app
        self.queue = JobQueue(hub)
        self.queue.available_gpu = lambda row: True
        self.queue.residency = ModelResidency(probe=lambda: 8192)
        self.service = FakeDitService(self.folder)
        self.app.image_service = self.service
        self.app.image_info = lambda: {'ready': True, 'model': 'qwen',
                                       'install': {}}

    def dispatch(self, settings, engine='image'):
        with mock.patch.dict(sys.modules, _engine_stub_modules()):
            row = self.queue.enqueue(self.w, engine, settings)
            deadline = _time.time() + 30
            while _time.time() < deadline:
                # Tick through the wait: a tick that reconciles
                # the PREVIOUS job's terminal row returns without
                # dispatching, so a second dispatch in one test
                # needs the loop to tick again.
                self.queue.tick()
                # The queue row's terminal settle is the drain
                # point (PR #89): the row settles only from a
                # terminal record the queue itself consumed --
                # the finish thread's landed write, or the
                # record tick drained from the producer's
                # retained row when that write was lost -- so a
                # test that observes the settle and then reads
                # the saved record reads the producer's stamps
                # by construction, never by winning a poll race
                # against the finish thread (the PR #85 CI
                # KeyError: 'lora' was exactly that race).
                if self.queue_row(row)['status'] in TERMINAL:
                    break
                if not self.app.image_current:
                    try:
                        saved = self.saved_job(row)
                    except (OSError, ValueError):
                        saved = {}
                    if saved.get('status') in ('completed', 'failed'):
                        break
                _time.sleep(0.01)
            return row

    def queue_row(self, row):
        return next(j for j in self.queue.doc['jobs']
                    if j['id'] == row['id'])

    def saved_job(self, row):
        return json.loads(
            (self.folder / 'image-jobs' / row['id'] / 'job.json')
            .read_text(encoding='utf-8'))

    def test_catalog_row_resolves_as_a_managed_qwen_model(self):
        entry = CATALOG['image-dit-base']
        self.assertEqual(entry['engine'], 'image')
        self.assertTrue(entry['managed'])
        resolved = registry_entry('image-dit-base', entry)
        self.assertEqual(resolved['adapter'], 'image')
        self.assertEqual(resolved['kind'], 'image')

    def test_base_job_stamps_verifies_and_reaches_the_engine(self):
        row = self.dispatch(dict(
            prompt='A portrait', model_id='image-dit-base', seed=3,
            model_spec={'id': 'image-qwen',
                        'name': 'Qwen Image 2.1 Turbo · FreeVideo pack',
                        'gpu_mib': 1500}))
        self.assertEqual(len(self.service.calls), 1)
        value = self.service.calls[0]
        self.assertEqual(value['dit'], 'base')
        self.assertEqual(value['_dit_mode'], 'base')
        queued = self.queue_row(row)
        self.assertEqual(queued['settings']['_dit_mode'], 'base')
        self.assertEqual(queued['settings']['model_spec']['name'],
                         'Qwen Image 2.1 Base · FreeVideo pack')
        saved = self.saved_job(row)
        self.assertEqual(saved['status'], 'completed')
        self.assertEqual(saved['dit_mode'], 'base')
        self.assertEqual(saved['settings']['model_spec']['name'],
                         'Qwen Image 2.1 Base · FreeVideo pack')

    def test_base_not_installed_fails_clean_before_generation(self):
        self.models.installed = False
        row = self.dispatch(dict(prompt='A portrait',
                                 model_id='image-dit-base'))
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('Base DiT failed', failed['message'])
        self.assertIn('not installed', failed['message'])

    def test_payload_stamp_never_survives_dispatch(self):
        """The forge posture: a payload-carried '_dit_mode' is
        removed at dispatch for every job that did not earn it
        from model_id 'image-dit-base' -- the engine value of a
        forged job carries no DiT selection at all."""
        for settings in (dict(prompt='A portrait', _dit_mode='base'),
                         dict(prompt='A portrait',
                              model_id='image-qwen', _dit_mode='base')):
            self.service.calls.clear()
            row = self.dispatch(settings)
            value = self.service.calls[0]
            self.assertNotIn('dit', value)
            self.assertNotIn('_dit_mode', value)
            self.assertNotIn('_dit_mode',
                             self.queue_row(row)['settings'])

    def test_payload_dit_key_is_never_read(self):
        self.dispatch(dict(prompt='A portrait', dit='base', seed=3))
        value = self.service.calls[0]
        self.assertNotIn('dit', value)
        self.assertNotIn('_dit_mode', value)

    def test_turbo_jobs_keep_the_pre82_engine_shape(self):
        for settings in (dict(prompt='A portrait', seed=3),
                         dict(prompt='A portrait',
                              model_id='image-qwen', seed=3)):
            self.service.calls.clear()
            self.dispatch(settings)
            value = self.service.calls[0]
            self.assertEqual(set(value), {'refine', 'prompt', 'width',
                                          'height', 'images', 'seed'})

    def test_unknown_model_id_is_still_refused(self):
        row = self.dispatch(dict(prompt='A portrait',
                                 model_id='no-such-model'))
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('unknown model_id', failed['message'])

    def test_unstamped_base_call_is_refused_in_start_image(self):
        with self.assertRaises(ValueError) as caught:
            self.app.start_image(dict(prompt='A portrait',
                                      model_id='image-dit-base'))
        self.assertIn('not resolved', str(caught.exception))
        self.assertEqual(self.service.calls, [])

    def test_resume_reattaches_the_base_dit(self):
        row = self.dispatch(dict(prompt='A portrait',
                                 model_id='image-dit-base', seed=11))
        self.assertEqual(len(self.service.calls), 1)
        with mock.patch.dict(sys.modules, _engine_stub_modules()):
            self.app.start_image({'_queued_id': row['id'],
                                  '_resume': True})
            deadline = _time.time() + 30
            while self.app.image_current and _time.time() < deadline:
                _time.sleep(0.01)
        self.assertEqual(len(self.service.calls), 2)
        self.assertEqual(self.service.calls[1]['dit'], 'base')
        self.assertEqual(self.service.calls[1]['_dit_mode'], 'base')

    def test_base_composes_with_a_trained_lora(self):
        """The bake-off combination: the LoRA was trained on Base,
        so the job that finally exercises it names both -- the
        queue resolves the LoRA through the training catalog
        (PR #81) and stamps the DiT (PR #82), and the engine value
        carries both in one generation."""
        root = self.queue.training.root
        source = _job_source(Path(self.store.root) / 'job-q',
                             arch='qwen_image_2',
                             name='nyxieprime-qwen_000000500.safetensors',
                             body=b'qwen-lora-bytes')
        entry = tr.promote(root, str(source), 'nyxie-qwen-500')
        row = self.dispatch(dict(
            prompt='A portrait', model_id='image-dit-base',
            lora='nyxie-qwen-500', lora_scale=0.9, seed=5))
        self.assertEqual(len(self.service.calls), 1)
        value = self.service.calls[0]
        self.assertEqual(value['dit'], 'base')
        self.assertEqual(value['_trained_lora'], {
            'id': 'nyxie-qwen-500', 'path': entry['path'],
            'sha256': entry['sha256'], 'strength': 0.9})
        saved = self.saved_job(row)
        self.assertEqual(saved['lora'],
                         {'id': 'nyxie-qwen-500', 'scale': 0.9})
        self.assertEqual(saved['dit_mode'], 'base')

    def test_terminal_record_survives_a_lost_finish_write(self):
        """PR #89 (Item 2), the PR #85 CI failure reproduced
        deterministically: the finish thread stamps its terminal
        record in memory and makes ONE durable write; here that
        write's every os.replace is denied (a sharing-denial
        storm outliving atomic_json's 12-attempt budget, counted
        in replace attempts -- not wall time), so the finish
        flags persistence_error and dies with the file still
        holding the pre-finish 'running' record. Before the fix
        nothing ever rewrote the record: the queue mirrored
        'running' forever and this suite's reader, having
        outwaited its deadline, asserted the LoRA stamp on the
        stamp-less record (KeyError: 'lora'). The queue now
        drains the producer's retained record (Studio.
        image_states) into the file and settles from it."""
        root = self.queue.training.root
        source = _job_source(Path(self.store.root) / 'job-s',
                             arch='qwen_image_2',
                             name='nyxieprime-qwen_000000500.safetensors',
                             body=b'qwen-lora-bytes')
        entry = tr.promote(root, str(source), 'nyxie-qwen-500')
        real_replace = os.replace
        denials = {'count': 0}

        def denying_replace(src, dst):
            # Deny exactly the finish write's budget: the first
            # 12 replaces whose payload is this job's terminal
            # record. Every other replace (the queued/running
            # records, the drain's own write) goes through.
            if denials['count'] < 12 and \
                    Path(dst).name == 'job.json' and \
                    'image-jobs' in str(dst):
                try:
                    payload = Path(src).read_bytes()
                except OSError:
                    payload = b''
                if b'"status": "completed"' in payload:
                    denials['count'] += 1
                    raise PermissionError(
                        13, 'Permission denied (injected storm)')
            return real_replace(src, dst)

        settings = dict(prompt='A portrait',
                        model_id='image-dit-base',
                        lora='nyxie-qwen-500', lora_scale=0.9,
                        seed=5)
        with mock.patch.object(os, 'replace', denying_replace):
            with mock.patch.dict(sys.modules,
                                 _engine_stub_modules()):
                row = self.queue.enqueue(self.w, 'image', settings)
                self.queue.tick()  # dispatch
                # The harness's fake service pre-writes a
                # completed record at dispatch; the production
                # runner's progress records leave the file at
                # 'running' until the finish thread's one
                # terminal write -- restore that production
                # shape. The finish thread's write is denied by
                # the storm whenever it fires, and no settle tick
                # runs until the loop below, so the drain is the
                # only path to terminal from here.
                job_file = self.queue.file(self.queue_row(row))
                running = json.loads(
                    job_file.read_text(encoding='utf-8'))
                running['status'] = 'running'
                for stamp in ('lora', 'dit_mode', 'media',
                              'elapsed'):
                    running.pop(stamp, None)
                job_file.write_text(json.dumps(running),
                                    encoding='utf-8')
                deadline = _time.time() + 15
                while _time.time() < deadline:
                    self.queue.tick()
                    if self.queue_row(row)['status'] in TERMINAL:
                        break
                    _time.sleep(0.01)
        # The storm really bit: the finish write burned its
        # whole 12-attempt budget and lost.
        self.assertEqual(denials['count'], 12)
        self.assertEqual(self.queue_row(row)['status'],
                         'completed')
        saved = self.saved_job(row)
        self.assertEqual(saved['status'], 'completed')
        self.assertEqual(saved['lora'],
                         {'id': 'nyxie-qwen-500', 'scale': 0.9})
        self.assertEqual(saved['dit_mode'], 'base')
        self.assertEqual(entry['path'], saved['settings']
                         ['_lora_path'])

    def test_stamp_leaves_a_foreign_model_spec_name_alone(self):
        row = {'engine': 'image',
               'settings': {'model_spec': {'id': 'image-sdxl-realvis',
                                           'name': 'SDXL · RealVisXL'}}}
        self.assertIsNone(self.queue._stamp_job_dit(row, self.models))
        self.assertEqual(row['settings']['_dit_mode'], 'base')
        self.assertEqual(row['settings']['model_spec']['name'],
                         'SDXL · RealVisXL')

    def test_stamp_refuses_a_non_image_engine_by_name(self):
        row = {'engine': 'video', 'settings': {}}
        error = self.queue._stamp_job_dit(row, self.models)
        self.assertIn("applies to image jobs, not 'video' jobs", error)
        self.assertNotIn('_dit_mode', row['settings'])


if __name__ == '__main__':
    unittest.main()
