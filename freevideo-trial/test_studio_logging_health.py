"""PR #79 tests: the no-more-guessing PR.

Two halves, one rule each. Logging: an error log or failure record
that does not carry the underlying exception/failure text is a
defect -- forced failures at the queue, the trainer, the download
worker and the prompt_vlm worker must land on their records WITH
the words that explain them (studio_diagnostics.record_error is the
one surface; every worker keeps a bounded stderr tail, PR #75's
pattern, prompt_vlm included). Agent usage: /api/health/deep
answers the standing questions in one call (and refuses remotely),
the pinned-API surface check runs as production code, optional
downloads ride the detached worker, and ci-local's posture blocks
heavy deps the way CI's bare interpreter lacks them.

The prompt_vlm suite loads the engine service by file path under a
synthetic package with its engine siblings stubbed (the
test_studio_image_stderr pattern) and drives REAL subprocess
children -- the pipe behavior under test is the operating system's.
"""
import hashlib
import http.client
import importlib.util
import json
import ntpath
import os
import posixpath
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


def _pil_absent():
    try:
        return importlib.util.find_spec('PIL') is None
    except (ImportError, ValueError):
        return True


if _pil_absent():
    # Guarded PIL stand-in (PR #71 pattern): the studio import chain
    # reaches PIL at module level; install the stub ONLY when the
    # real PIL is absent (the CI node-tests interpreter).
    _pil = types.ModuleType('PIL')
    _pil.Image = types.ModuleType('PIL.Image')
    _pil.ImageOps = types.ModuleType('PIL.ImageOps')
    sys.modules.setdefault('PIL', _pil)
    sys.modules.setdefault('PIL.Image', _pil.Image)
    sys.modules.setdefault('PIL.ImageOps', _pil.ImageOps)

HERE = Path(__file__).parent
for _p in (str(HERE), str(HERE / 'FreeVideo')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import studio_diagnostics
import studio_downloads
import studio_health
import studio_model_swap
import studio_models
import studio_training
from studio_diagnostics import Diagnostics


# ------------------------------------------------------------ diagnostics

class DiagnosticsHelperTests(unittest.TestCase):
    def test_format_error_walks_the_cause_chain(self):
        try:
            try:
                raise KeyError('inner-79')
            except KeyError as inner:
                raise ValueError('outer-79') from inner
        except ValueError as exc:
            text = studio_diagnostics.format_error(exc)
        self.assertIn('ValueError: outer-79', text)
        self.assertIn('KeyError', text)
        self.assertIn('inner-79', text)
        self.assertIn('caused by', text)

    def test_record_error_carries_type_text_and_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Diagnostics(Path(tmp))
            try:
                raise RuntimeError('kaput-79')
            except RuntimeError as exc:
                log.record_error('queue', 'dispatch failed', exc,
                                 job='job-79')
            rows = log.events()
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row['level'], 'error')
            self.assertEqual(row['component'], 'queue')
            self.assertEqual(row['job'], 'job-79')
            self.assertIn('RuntimeError: kaput-79', row['details'])
            self.assertIn('Traceback', row['details'])

    def test_record_error_with_explicit_details_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Diagnostics(Path(tmp))
            log.record_error('startup', 'check failed', details='named context')
            self.assertEqual(log.events()[0]['details'], 'named context')


# ------------------------------------------------------------ queue records

class _FakeStore:
    def __init__(self, root):
        self.root = Path(root)
        self.lock = threading.RLock()
        self.operation_pins = set()
        self.pins = set()

    def listing(self):
        return []

    def get(self, workspace):
        return {'name': 'Free', 'archived': False, 'deleted': False}

    def folder(self, workspace):
        path = self.root / 'ws' / workspace
        path.mkdir(parents=True, exist_ok=True)
        return path


class _FakeStudio:
    def __init__(self):
        self.chat = SimpleNamespace(stop=lambda: None)
        self.image_service = None
        # tick's dispatch dict reads all three engine entry points
        # eagerly; only .start is called for a video job.
        self.voice = SimpleNamespace(start=lambda settings: None)

    def start(self, settings):
        raise RuntimeError('dispatch boom 79')

    def start_image(self, settings):
        raise RuntimeError('dispatch boom 79')


class _FakeHub:
    def __init__(self, root):
        self.store = _FakeStore(root)
        self.gate = threading.RLock()
        self.instances = {}
        self.reserved = False
        self.models = None
        self._studio = _FakeStudio()

    def studio(self, workspace):
        return self._studio

    def busy(self, include_queue=True):
        return False


class QueueFailureRecordTests(unittest.TestCase):
    def test_dispatch_failure_record_and_log_carry_the_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_log = Diagnostics(root / 'logs')
            with mock.patch.object(studio_diagnostics, 'LOG', fake_log):
                from studio_queue import JobQueue
                queue = JobQueue(_FakeHub(root))
                queue.available_gpu = lambda row: True
                row = queue.enqueue('free-work', 'video', {'prompt': 'x', 'owner': 'user'})
                queue.tick()
            failed = next(j for j in queue.doc['jobs']
                          if j['id'] == row['id'])
            self.assertEqual(failed['status'], 'failed')
            self.assertIn('dispatch boom 79', failed['message'])
            on_disk = json.loads(queue.file(failed).read_text(
                encoding='utf-8'))
            self.assertIn('dispatch boom 79', on_disk['message'])
            errors = [r for r in fake_log.events()
                      if r['level'] == 'error' and r['component'] == 'queue']
            self.assertEqual(len(errors), 1)
            self.assertIn('RuntimeError: dispatch boom 79',
                          errors[0]['details'])
            self.assertIn('Traceback', errors[0]['details'])
            self.assertEqual(errors[0]['job'], row['id'])


# ------------------------------------------------------------ training records

class TrainingFailureRecordTests(unittest.TestCase):
    def test_failed_trainer_record_carries_the_log_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []
            service = studio_training.TrainingService(
                root / 'lora-training', thermal=None,
                log=lambda *a, **k: calls.append((a, k)),
                psutil_module=None)
            folder = root / 'job1'
            output = folder / 'output'
            output.mkdir(parents=True)
            (folder / 'trainer.log').write_text(
                'step 1 ok\nstep 2 ok\n'
                'ValueError: bad batch shape at step 7\n',
                encoding='utf-8')
            row = dict(id='job1', status='running', started=1000.0,
                       settings={}, phase='Training', message='',
                       progress=0)
            job = dict(row=row, proc=SimpleNamespace(returncode=3),
                       params={'smoke': False}, folder=folder,
                       output=output, job_file=folder / 'job.json',
                       step=5, total=100, started=1000.0,
                       peak_temp=None, suspended=False, cancelled=False,
                       step_marks=[], reader=None)
            service.jobs['job1'] = job
            service._finish(job)
            self.assertEqual(row['status'], 'failed')
            self.assertIn('bad batch shape at step 7',
                          row.get('error_detail', ''))
            errors = [c for c in calls if c[0] and c[0][0] == 'error']
            self.assertEqual(len(errors), 1)
            self.assertIn('bad batch shape at step 7',
                          errors[0][1].get('details') or '')


# ------------------------------------------------------------ prompt_vlm worker

def _load_vlm_service():
    pkg = types.ModuleType('vlmtest')
    pkg.__path__ = []
    sub = types.ModuleType('vlmtest.prompt_vlm')
    sub.__path__ = []
    sys.modules['vlmtest'] = pkg
    sys.modules['vlmtest.prompt_vlm'] = sub
    pkg.prompt_vlm = sub

    assets = types.ModuleType('vlmtest.prompt_vlm.assets')
    assets.ready = lambda root: True
    assets.catalog = lambda: {'repo': 'fixture/vlm', 'revision': 'rev1',
                              'files': []}
    assets.install = lambda root, progress, check: None
    assets.directory = lambda root: Path('.')
    sys.modules['vlmtest.prompt_vlm.assets'] = assets
    sub.assets = assets

    rules = types.ModuleType('vlmtest.prompt_vlm.rules')
    rules.request = lambda value: value
    rules.ask_request = lambda value: value
    rules.validate_output = lambda *a: None
    rules.validate_answers = lambda *a: None
    sys.modules['vlmtest.prompt_vlm.rules'] = rules
    sub.rules = rules

    worker = types.ModuleType('vlmtest.prompt_vlm.worker')
    worker.process_memory = lambda pid: {'rss_bytes': 0,
                                         'private_bytes': 0,
                                         'metric': 'test'}
    worker.PRESTART_ENV = 'VLMTEST_PRESTART'
    worker.MAPPED_RAM = 1
    worker.RESIDENT_RAM = 1
    sys.modules['vlmtest.prompt_vlm.worker'] = worker
    sub.worker = worker

    def stub(name, **attrs):
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module
        return module

    from contextlib import contextmanager

    @contextmanager
    def _runtime_lock(*a, **k):
        yield 0

    stub('vlmtest.locking', runtime_lock=_runtime_lock)
    saved = []
    stub('vlmtest.monitoring', save=lambda path, data: saved.append(
        (Path(path), data)))
    stub('vlmtest.background_compile',
         COMPILE=SimpleNamespace(stop=lambda: None))

    def _stop(process, grace=5):
        if process.poll() is None:
            process.terminate()

    stub('vlmtest.processes', stop=_stop, popen=subprocess.Popen,
         module_command=lambda *a: [], HANDLE_ENV='VLMTEST_HANDLE')
    owner = SimpleNamespace(process=None, active=False,
                            record=lambda **k: None)
    stub('vlmtest.resident_process', OWNER=owner, ENV='VLMTEST_RESIDENT',
         release_idle_cache=lambda *a: None,
         SessionRestarted=type('SessionRestarted', (Exception,), {}))
    stub('vlmtest.ram', ProcessMemory=type(
        'ProcessMemory', (), {'sample': lambda self, pid: None,
                              'result': lambda self: {}}))
    stub('vlmtest.comfy_environment',
         isolated_environment=lambda root, src: {})
    stub('vlmtest.comfy_bridge', source_root=lambda: Path('.'))

    psutil = types.ModuleType('psutil')
    psutil.Error = type('Error', (Exception,), {})
    psutil.NoSuchProcess = type('NoSuchProcess', (psutil.Error,), {})

    class _Process:
        def __init__(self, pid):
            self.pid = pid

        def children(self, recursive=True):
            return []

    psutil.Process = _Process
    sys.modules.setdefault('psutil', psutil)

    spec = importlib.util.spec_from_file_location(
        'vlmtest.prompt_vlm.service',
        HERE / 'FreeVideo/freevideo_engine/prompt_vlm/service.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['vlmtest.prompt_vlm.service'] = module
    sub.service = module
    spec.loader.exec_module(module)
    module._test_saved = saved
    return module


VLM = _load_vlm_service()


def _child(script):
    return subprocess.Popen([sys.executable, '-c', script],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True,
                            encoding='utf-8', errors='replace')


class PromptVlmWorkerTailTests(unittest.TestCase):
    def test_tail_bounded_end_preserved_flags_intact(self):
        script = ("import sys\n"
                  "for i in range(5000):\n"
                  "    sys.stderr.write('line %05d filler\\n' % i)\n"
                  "sys.stderr.write('FINAL MARKER out of memory\\n')\n"
                  "sys.exit(3)\n")
        worker = VLM.Worker(_child(script))
        worker.process.wait()
        worker.close()
        tail = worker.stderr_tail()
        self.assertLessEqual(len(tail), VLM.STDERR_TAIL_CHARS)
        self.assertIn('FINAL MARKER out of memory', tail)
        self.assertNotIn('line 00000', tail)
        self.assertTrue(worker.native['out_of_memory'])
        self.assertGreater(worker.native['stderr_characters'],
                           VLM.STDERR_TAIL_CHARS)

    def test_tail_small_stream_verbatim(self):
        worker = VLM.Worker(_child(
            "import sys; sys.stderr.write('CUDA error: fake boom\\n');"
            " sys.exit(1)"))
        worker.process.wait()
        worker.close()
        self.assertEqual(worker.stderr_tail(), 'CUDA error: fake boom\n')
        self.assertTrue(worker.native['cuda_error'])

    def test_infer_failure_state_carries_the_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = VLM.Service(installation=lambda: (root, {}),
                                  input_directory=lambda: root)
            script = ("import sys, time\n"
                      "sys.stderr.write('CUDA error: infer boom 79\\n')\n"
                      "sys.stderr.flush()\n"
                      "time.sleep(0.2)\n"
                      "sys.exit(3)\n")
            VLM.Service.spawn = staticmethod(
                lambda root_, machine, env, descriptor=None: _child(script))
            try:
                with self.assertRaises(RuntimeError) as caught:
                    service.infer(root, {}, None, {'mode': 'rewrite'})
                self.assertEqual(str(caught.exception), 'worker_exit')
            finally:
                del VLM.Service.spawn
            self.assertIn('infer boom 79',
                          service.state.get('worker_stderr_tail', ''))

    def test_work_report_carries_the_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = VLM.Service(installation=lambda: (root, {}),
                                  input_directory=lambda: root)
            assets = sys.modules['vlmtest.prompt_vlm.assets']

            def install(root_, progress, check):
                progress(dict(worker_stderr_tail='TAIL-TEXT-79'))
                raise RuntimeError('worker_exit')

            original = assets.install
            assets.install = install
            try:
                with mock.patch.dict(
                        os.environ,
                        {'STUDIO_ACTION_GUID': 'guid-79-test'}):
                    service.work(root, {}, 'install', {})
            finally:
                assets.install = original
            self.assertEqual(service.state.get('error'), 'worker_exit')
            self.assertEqual(service.report.get('worker_stderr_tail'),
                             'TAIL-TEXT-79')
            # The Studio action GUID rides the report under its own
            # key -- the report's `action` is the VLM operation and
            # is not overwritten.
            self.assertEqual(service.report.get('studio_action'),
                             'guid-79-test')
            self.assertEqual(service.report.get('action'), 'install')
            saved = [data for _path, data in VLM._test_saved]
            self.assertTrue(any(
                row.get('worker_stderr_tail') == 'TAIL-TEXT-79'
                for row in saved))

    def test_environment_forwards_the_action_guid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = VLM.Service(installation=lambda: (root, {}),
                                  input_directory=lambda: root)
            with mock.patch.dict(
                    os.environ, {'STUDIO_ACTION_GUID': 'guid-79-test'}):
                env = service.environment(root)
            self.assertEqual(env.get('STUDIO_ACTION_GUID'),
                             'guid-79-test')
            env = service.environment(root)
            self.assertNotIn('STUDIO_ACTION_GUID', env)


# ------------------------------------------------------------ deep health

class DeepHealthTests(unittest.TestCase):
    def test_pinned_stack_reads_the_real_pins(self):
        row = studio_health.pinned_stack()
        self.assertEqual(row['packages']['transformers']['pinned'],
                         '5.16.1')
        self.assertEqual(row['packages']['tokenizers']['pinned'],
                         '0.23.2')
        self.assertEqual(row['packages']['diffusers']['pinned'],
                         '0.40.0')
        self.assertIn(row['status'], ('ok', 'fail'))

    def test_pinned_stack_missing_pins_file_fails_soft(self):
        row = studio_health.pinned_stack(
            constraints=Path(tempfile.gettempdir()) / 'no-such-pins.txt')
        self.assertEqual(row['status'], 'fail')
        self.assertIn('unreadable', row['error'])

    def test_venv_flavor_missing_interpreter_is_unavailable(self):
        row = studio_health.venv_torch_flavor(
            'gone', Path(tempfile.gettempdir()) / 'nope/bin/python')
        self.assertEqual(row['status'], 'unavailable')

    def test_venv_flavor_probe_failure_carries_words(self):
        # This interpreter has no torch: the probe must fail WITH the
        # probe's own error text, never as a bare flag.
        row = studio_health.venv_torch_flavor('self', sys.executable)
        self.assertEqual(row['status'], 'fail')
        self.assertIn('torch', row['error'])

    @unittest.skipIf(os.name == 'nt',
                     'fake interpreter is a POSIX shell script')
    def test_venv_flavor_fake_cuda_python_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            python = Path(tmp) / 'venv/bin/python'
            python.parent.mkdir(parents=True)
            python.write_text('#!/bin/sh\necho "2.9.1+cu126"\n'
                              'echo "12.6"\n', encoding='utf-8')
            python.chmod(0o755)
            row = studio_health.venv_torch_flavor('fake', python)
            self.assertEqual(row['status'], 'ok', row)
            self.assertEqual(row['cuda'], '12.6')
            self.assertEqual(row['torch'], '2.9.1+cu126')

    @unittest.skipIf(os.name == 'nt',
                     'fake interpreter is a POSIX shell script')
    def test_venv_flavor_cpu_only_torch_fails_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            python = Path(tmp) / 'venv/bin/python'
            python.parent.mkdir(parents=True)
            python.write_text('#!/bin/sh\necho "2.9.1+cpu"\n'
                              'echo "None"\n', encoding='utf-8')
            python.chmod(0o755)
            row = studio_health.venv_torch_flavor('fake', python)
            self.assertEqual(row['status'], 'fail')
            self.assertIn('CPU-only', row['error'])

    def test_catalog_files_reports_named_problems(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'models'
            folder = root / 'hermes-q4'
            folder.mkdir(parents=True)
            (folder / 'model.gguf').write_bytes(b'abc')
            (folder / 'verified-model.json').write_text(json.dumps(
                {'id': 'hermes-q4',
                 'files': [{'file': 'model.gguf', 'bytes': 999}]}),
                encoding='utf-8')
            (root / 'registry.json').write_text(json.dumps(
                {'selected': {},
                 'installed': {'hermes-q4': {
                     'path': str(folder / 'model.gguf'),
                     'verified': True}}}), encoding='utf-8')
            models = studio_models.Models(root)
            row = studio_health.catalog_files(models)
            self.assertEqual(row['status'], 'fail')
            self.assertTrue(any('hermes-q4' in p
                                for p in row['problems']))

    def test_catalog_files_without_registry_is_unavailable(self):
        row = studio_health.catalog_files(None)
        self.assertEqual(row['status'], 'unavailable')

    def test_deep_health_a_raising_check_reports_fail_not_blank(self):
        # The assembly's fail-soft promise, forced: a check that
        # RAISES must land as a named fail with the error's words,
        # never blank the report or pass as ok.
        with mock.patch.object(studio_health, 'disk_free',
                               side_effect=RuntimeError('disk boom')):
            result = studio_health.deep_health(
                {'models': None,
                 'data_root': Path(tempfile.gettempdir()),
                 'venvs': {}})
        self.assertFalse(result['ok'])
        self.assertEqual(result['checks']['disk']['status'], 'fail')
        self.assertIn('disk boom',
                      result['checks']['disk']['error'])
        self.assertIn('disk', result['failed'])

    def test_deep_health_assembly_shape_and_fail_soft(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = studio_health.deep_health(
                {'models': None, 'data_root': Path(tmp),
                 'venvs': {'gone': Path(tmp) / 'nope/bin/python'}})
            self.assertEqual(set(result['checks']),
                             {'pinned_stack', 'venv_torch',
                              'catalog_files', 'download_worker', 'disk',
                              'dit_global_mode'})
            self.assertEqual(result['checks']['disk']['status'], 'ok')
            self.assertEqual(
                result['checks']['download_worker']['status'], 'ok')
            self.assertEqual(result['checks']['venv_torch']['status'],
                             'ok')  # unavailable venvs do not fail it
            self.assertGreater(
                result['checks']['disk']['free_bytes'], 0)


# ------------------------------------------------------------ deep health route

import studio  # noqa: E402  (after the PIL guard above)

TOKEN = 'ci-local-parity-token-0123456789abcdef-entropy-check'
GATE_HOST = 'gate.example.ts.net:8443'
TAILNET_SOURCE = '100.64.0.5'


class _RouteStudio:
    def __init__(self, directory):
        self.workspace_id = 'free-work'
        self.directory = directory


class _RouteHub:
    def __init__(self, root):
        self.models = studio_models.Models(root / 'models')
        self.queue = SimpleNamespace(
            training=SimpleNamespace(root=root / 'lora-training'))
        self._studio = _RouteStudio(str(root))

    def studio(self, workspace):
        return self._studio


class DeepHealthRouteTests(unittest.TestCase):
    def setUp(self):
        (studio.ROOT / 'tmp').mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=studio.ROOT / 'tmp')
        self.root = Path(self.temp.name)
        self.hub = _RouteHub(self.root)
        self.config = [
            mock.patch.object(studio, 'REMOTE_ENABLE', True),
            mock.patch.object(studio, 'REMOTE_TOKEN', TOKEN),
            mock.patch.object(studio, 'REMOTE_BIND', '100.64.0.1'),
            mock.patch.object(studio, 'REMOTE_HOST',
                              'gate.example.ts.net'),
            mock.patch.object(studio, 'REMOTE_SERVE_PORT', '8443'),
            mock.patch.object(studio, 'REMOTE_ALLOW_IPS', set()),
            mock.patch.object(studio, 'REMOTE_WORKSPACES', set()),
        ]
        for patcher in self.config:
            patcher.start()
        self.server = studio.ThreadingHTTPServer(('127.0.0.1', 0),
                                                 studio.Handler)
        self.server.remote = False
        self.server.hub = self.hub
        self.server.studio = self.hub._studio
        self.port = self.server.server_address[1]
        self.port_patch = mock.patch.object(studio, 'PORT', self.port)
        self.port_patch.start()
        threading.Thread(target=self.server.serve_forever,
                         daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.port_patch.stop()
        for patcher in self.config:
            patcher.stop()
        self.temp.cleanup()

    def get(self, path, headers):
        conn = http.client.HTTPConnection('127.0.0.1', self.port,
                                          timeout=30)
        conn.request('GET', path, headers=headers)
        response = conn.getresponse()
        payload = response.read()
        status = response.status
        conn.close()
        return status, json.loads(payload) if payload else {}

    def test_local_deep_health_answers(self):
        status, payload = self.get(
            '/api/health/deep',
            {'Host': '127.0.0.1:%d' % self.port})
        self.assertEqual(status, 200, payload)
        self.assertIn('checks', payload)
        self.assertEqual(payload['checks']['disk']['status'], 'ok')
        self.assertIn('pinned_stack', payload['checks'])

    def test_liveness_contract_untouched(self):
        status, payload = self.get(
            '/api/health', {'Host': '127.0.0.1:%d' % self.port})
        self.assertEqual(status, 200)
        self.assertEqual(payload, {'ok': True, 'version': 53})

    def test_deep_health_refused_remotely(self):
        self.assertNotIn('/api/health/deep', studio.REMOTE_GET_PATHS)
        headers = {'Host': GATE_HOST, 'Tailscale-User-Login': 'eli',
                   'X-Forwarded-For': TAILNET_SOURCE,
                   'Authorization': 'Bearer ' + TOKEN}
        status, payload = self.get('/api/health/deep', headers)
        self.assertEqual(status, 403, payload)
        self.assertEqual(payload.get('error'), 'Not available remotely')


# ------------------------------------------------------------ pinned API check

class PinnedApiStartupTests(unittest.TestCase):
    def test_clean_on_the_real_tree(self):
        self.assertEqual(studio_model_swap.pinned_api_problems(), [])

    def _doctored_fixture(self, tmp, mutate):
        fixture = json.loads((HERE / 'wan_pinned_api.json').read_text(
            encoding='utf-8'))
        mutate(fixture)
        path = Path(tmp) / 'wan_pinned_api.json'
        path.write_text(json.dumps(fixture), encoding='utf-8')
        return path

    def test_missing_export_is_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            def mutate(fixture):
                fixture['modules']['diffusers']['exports'].remove(
                    'WanPipeline')
            path = self._doctored_fixture(tmp, mutate)
            problems = studio_model_swap.pinned_api_problems(
                fixture_path=path)
            self.assertTrue(any('WanPipeline' in p for p in problems),
                            problems)

    def test_verified_absent_import_is_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            def mutate(fixture):
                fixture['absent']['transformers'] = ['UMT5EncoderModel']
            path = self._doctored_fixture(tmp, mutate)
            problems = studio_model_swap.pinned_api_problems(
                fixture_path=path)
            self.assertTrue(any('UMT5EncoderModel' in p
                                for p in problems), problems)


# ------------------------------------------------------------ optional downloads

CONTENT = b'fixture-optional-bytes-' + bytes(range(256)) * 8
CONTENT_SHA = hashlib.sha256(CONTENT).hexdigest()


class _ServeContent(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Length', str(len(CONTENT)))
        self.end_headers()
        self.wfile.write(CONTENT)

    def log_message(self, *args):
        pass


class DownloadOptionalWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'models'
        self.pack = Path(self.temp.name) / 'pack'
        self.pack.mkdir(parents=True)
        self.root.mkdir(parents=True)
        (self.root / 'registry.json').write_text(json.dumps(
            {'selected': {},
             'installed': {'image-qwen': {'path': str(self.pack),
                                          'verified': True}}}),
            encoding='utf-8')
        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), _ServeContent)
        threading.Thread(target=self.httpd.serve_forever,
                         daemon=True).start()
        self.url = 'http://127.0.0.1:%d/file.bin' % (
            self.httpd.server_address[1],)
        self.models = studio_models.Models(self.root)
        self.row = {'id': 'image-te-fixture', 'name': 'Fixture TE',
                    'license': 'test',
                    'file': 'text_encoders/fixture.safetensors',
                    'component': 'text_encoder', 'bytes': len(CONTENT),
                    'sha256': CONTENT_SHA,
                    'sources': [{'id': 'local', 'url': self.url}]}
        self.catalog_patch = mock.patch.object(
            studio_models.Models, '_optional_catalog',
            lambda self_: [self.row])
        self.catalog_patch.start()
        self.worker_patch = mock.patch.object(
            studio_downloads, 'ensure_worker', lambda root: False)
        self.worker_patch.start()

    def tearDown(self):
        self.worker_patch.stop()
        self.catalog_patch.stop()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.temp.cleanup()

    def target(self):
        return self.pack / 'text_encoders/fixture.safetensors'

    def test_enqueue_then_worker_completes_and_registers(self):
        self.assertFalse(hasattr(self.models, '_install_optional'))
        result = self.models.download_optional('image-te-fixture')
        self.assertEqual(result['id'],
                         'image-optional:image-te-fixture')
        self.assertEqual(result['state'], 'queued')
        self.assertIsNone(self.models.worker)  # no in-process thread
        studio_downloads.Worker(self.root).run()
        self.assertEqual(self.target().read_bytes(), CONTENT)
        status = studio_downloads.read_status(self.root)
        row = status['downloads'][-1]
        self.assertEqual(row['state'], 'complete')
        # The download is one action: its GUID was minted at enqueue
        # and survives onto the worker-written completion row.
        self.assertTrue(row.get('action'))
        self.assertEqual(len(row['action']), 32)
        self.models._sync_downloads()
        entry = next(r for r in self.models.image_optional()
                     if r['id'] == 'image-te-fixture')
        self.assertEqual(entry['status'], 'installed')
        self.assertTrue(entry['verified'])

    def test_legacy_partial_is_adopted_into_worker_staging(self):
        legacy = self.target().with_suffix('.partial')
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.write_bytes(CONTENT[:100])
        self.models.download_optional('image-te-fixture')
        self.assertFalse(legacy.exists())
        staged = (self.root / 'image-optional-image-te-fixture.partial'
                  / 'text_encoders/fixture.safetensors')
        self.assertEqual(staged.read_bytes(), CONTENT[:100])
        studio_downloads.Worker(self.root).run()
        self.assertEqual(self.target().read_bytes(), CONTENT)

    def test_bad_sha_fails_with_words_and_installs_nothing(self):
        self.row = dict(self.row, sha256='0' * 64)
        self.models.download_optional('image-te-fixture')
        studio_downloads.Worker(self.root).run()
        status = studio_downloads.read_status(self.root)
        row = status['downloads'][-1]
        self.assertEqual(row['state'], 'failed')
        self.assertIn('verification failed', row['error'])
        self.assertFalse(self.target().exists())

    def test_wrong_size_existing_target_is_repaired(self):
        # BLOCKING-3 regression (Kavya's review): a component in
        # the explicit size-mismatch state must be repairable by
        # re-downloading -- the pre-worker path replaced a
        # wrong-size target at finalize, and the first worker cut
        # refused ANY existing target, dropping the repair.
        target = self.target()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'stale-wrong-size-bytes')
        self.models.download_optional('image-te-fixture')
        studio_downloads.Worker(self.root).run()
        self.assertEqual(target.read_bytes(), CONTENT)
        status = studio_downloads.read_status(self.root)
        self.assertEqual(status['downloads'][-1]['state'],
                         'complete')

    def test_equal_size_existing_target_refuses(self):
        # The other half of the contract: an existing target AT
        # the declared size is already installed and is never
        # overwritten -- refused at enqueue...
        target = self.target()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'x' * len(CONTENT))
        with self.assertRaisesRegex(ValueError, 'Already installed'):
            self.models.download_optional('image-te-fixture')
        self.assertEqual(target.read_bytes(), b'x' * len(CONTENT))

    def test_finalize_refuses_equal_size_and_replaces_wrong_size(self):
        # ...and at the worker's finalize itself, where the repair
        # semantics live (a target can also appear between enqueue
        # and finalize).
        worker = studio_downloads.Worker(self.root)
        stage = Path(self.temp.name) / 'stage'
        stage.mkdir()
        (stage / 'fixture.bin').write_bytes(CONTENT)
        target = Path(self.temp.name) / 'pack2/fixture.bin'
        target.parent.mkdir(parents=True)
        plan = dict(files=[{'file': 'fixture.bin',
                            'bytes': len(CONTENT),
                            'sha256': CONTENT_SHA}],
                    target_file=str(target),
                    optional_id='image-te-fixture')
        target.write_bytes(b'x' * len(CONTENT))
        with self.assertRaisesRegex(ValueError, 'already exists'):
            worker._finalize_optional(plan, stage)
        self.assertEqual(target.read_bytes(), b'x' * len(CONTENT))
        (stage / 'fixture.bin').write_bytes(CONTENT)
        target.write_bytes(b'short')
        worker._finalize_optional(plan, stage)
        self.assertEqual(target.read_bytes(), CONTENT)


# ------------------------------------------------------------ ci-local posture

def _load_ci_local():
    spec = importlib.util.spec_from_file_location(
        'ci_local', HERE.parent / 'ci-local.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CiLocalPostureTests(unittest.TestCase):
    @unittest.skipIf(os.name == 'nt',
                     'executes the POSIX sh wrapper; the Windows '
                     'wrapper selection is proven by construction '
                     'in test_windows_posture_uses_cmd_wrappers')
    def test_posture_makes_heavy_deps_genuinely_absent(self):
        ci_local = _load_ci_local()
        with tempfile.TemporaryDirectory() as tmp:
            bindir = ci_local.build_posture(
                Path(tmp), sys.executable, provision_pillow=False)
            wrapper = str(bindir / ci_local.wrapper_filename(
                'python3'))
            # Absence, not a block: import raises ModuleNotFoundError
            # and find_spec returns None -- the runner's exact
            # posture, which find_spec-guarded suites depend on.
            blocked = subprocess.run(
                [wrapper, '-c', 'import torch'],
                capture_output=True, text=True)
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn('No module named', blocked.stderr)
            probe = subprocess.run(
                [wrapper, '-c',
                 'import importlib.util, sys; '
                 'sys.exit(0 if importlib.util.find_spec("cv2") '
                 'is None else 1)'],
                capture_output=True, text=True)
            self.assertEqual(probe.returncode, 0, probe.stderr)
            fine = subprocess.run(
                [wrapper, '-c', 'import json; print("ok")'],
                capture_output=True, text=True)
            self.assertEqual(fine.returncode, 0, fine.stderr)
            self.assertEqual(fine.stdout.strip(), 'ok')

    def test_windows_posture_uses_cmd_wrappers(self):
        # BLOCKING-4 (Kavya's review): build_posture used to write
        # extensionless #!/bin/sh wrappers named python/python3/py
        # on EVERY platform, and the posture test above executed
        # one via subprocess with no Windows guard -- on
        # windows-latest CreateProcess cannot run such a file
        # (WinError 193), so the suite built to cure the
        # CI-posture disease carried it. The fix is Windows-honest
        # by construction: on 'nt' the wrapper NAME carries .cmd
        # (PATHEXT-resolvable) and the BODY is a batch script; the
        # ci-local script itself therefore produces a working
        # posture on Windows -- build_posture selects these same
        # helpers with the live os.name, so a Windows run writes
        # exactly what is asserted here.
        ci_local = _load_ci_local()
        for name in ('python', 'python3', 'py'):
            self.assertEqual(
                ci_local.wrapper_filename(name, platform='nt'),
                name + '.cmd')
            self.assertEqual(
                ci_local.wrapper_filename(name, platform='posix'),
                name)
        # Expectations for a SIMULATED platform are built with that
        # platform's own path library, never the host's: the first
        # version of this test passed Path('C:/posture/...') and
        # asserted the forward-slash rendering, which is what the
        # POSIX host's Path produces -- on the real Windows runner
        # the same literal becomes C:\posture\... and the assertion
        # died in both CI legs (PR #79, runs 51765334697 /
        # 51765379994) while ci-local stayed green. The posix branch
        # below carried the same disease in mirror image, masked
        # only because the 'nt' assertion failed first.
        nt_exe = ntpath.join('C:\\', 'posture', 'Scripts',
                             'python.exe')
        body = ci_local.wrapper_text(nt_exe, platform='nt')
        self.assertTrue(body.startswith('@echo off'), body)
        self.assertIn(nt_exe, body)
        self.assertIn('%*', body)
        self.assertNotIn('#!/bin/sh', body)
        posix_exe = posixpath.join('/posture', 'bin', 'python')
        posix = ci_local.wrapper_text(posix_exe, platform='posix')
        self.assertTrue(posix.startswith('#!/bin/sh'), posix)
        self.assertIn('exec "%s" "$@"' % posix_exe, posix)

    def test_posture_wrapper_assertion_rejects_wrong_separator(self):
        # Negative control for the test above: its assertions must
        # FAIL against a body built with the wrong separator for
        # the simulated platform -- otherwise they prove nothing
        # about which interpreter the wrapper names. Built entirely
        # through ntpath/posixpath, so the control holds on any
        # host, including the Windows runner.
        ci_local = _load_ci_local()
        nt_exe = ntpath.join('C:\\', 'posture', 'Scripts',
                             'python.exe')
        wrong_nt_body = ci_local.wrapper_text(
            posixpath.join('C:/posture', 'Scripts', 'python.exe'),
            platform='nt')
        self.assertNotIn(nt_exe, wrong_nt_body)
        posix_exe = posixpath.join('/posture', 'bin', 'python')
        wrong_posix_body = ci_local.wrapper_text(
            ntpath.join('\\posture', 'bin', 'python'),
            platform='posix')
        self.assertNotIn('exec "%s" "$@"' % posix_exe,
                         wrong_posix_body)


if __name__ == '__main__':
    unittest.main()


# ------------------------------------------------- site + action correlation

class SiteAndActionTests(unittest.TestCase):
    def test_site_names_the_caller_not_the_helper(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Diagnostics(Path(tmp))
            log.record('info', 'test', 'hello')
            row = log.events()[0]
            self.assertTrue(
                row['site'].startswith('test_studio_logging_health.py:'),
                row['site'])
            self.assertIn('test_site_names_the_caller_not_the_helper',
                          row['site'])

    def test_record_error_site_is_the_caller_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Diagnostics(Path(tmp))
            try:
                raise RuntimeError('site boom')
            except RuntimeError as exc:
                log.record_error('test', 'failed', exc)
            row = log.events()[0]
            self.assertIn('test_studio_logging_health.py', row['site'])

    def test_action_is_null_without_context_and_set_inside_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Diagnostics(Path(tmp))
            token = studio_diagnostics.ACTION.set(None)
            try:
                log.record('info', 'test', 'outside')
                with studio_diagnostics.action_scope('guid-fixed-1'):
                    log.record('info', 'test', 'inside')
                log.record('info', 'test', 'outside again')
            finally:
                studio_diagnostics.ACTION.reset(token)
            rows = log.events()
            self.assertIsNone(rows[0]['action'])
            self.assertEqual(rows[1]['action'], 'guid-fixed-1')
            self.assertIsNone(rows[2]['action'])

    def test_ensure_action_adopts_within_one_context(self):
        token = studio_diagnostics.ACTION.set(None)
        try:
            first = studio_diagnostics.ensure_action()
            second = studio_diagnostics.ensure_action()
            self.assertEqual(first, second)
            self.assertEqual(len(first), 32)
            self.assertEqual(studio_diagnostics.new_action() != first,
                             True)
        finally:
            studio_diagnostics.ACTION.reset(token)

    def test_new_action_mints_without_setting_and_scope_restores(self):
        # BLOCKING-1 regression (Kavya's review, reproduced by
        # execution): new_action() used to SET the contextvar and
        # discard the token, so action_scope(new_action()) exited
        # by "restoring" the very GUID it had scoped -- the GUID
        # survived the request in the handler thread, and a later
        # ensure_action() mint point adopted the dead action's id.
        # The mint must not touch the context, and a scope's exit
        # must restore the PRIOR value, whatever it was.
        token = studio_diagnostics.ACTION.set('prior-guid')
        try:
            guid = studio_diagnostics.new_action()
            self.assertTrue(guid)
            self.assertNotEqual(guid, 'prior-guid')
            self.assertEqual(studio_diagnostics.current_action(),
                             'prior-guid')
            with studio_diagnostics.action_scope(guid):
                self.assertEqual(
                    studio_diagnostics.current_action(), guid)
            self.assertEqual(studio_diagnostics.current_action(),
                             'prior-guid')
        finally:
            studio_diagnostics.ACTION.reset(token)
        token = studio_diagnostics.ACTION.set(None)
        try:
            with studio_diagnostics.action_scope(
                    studio_diagnostics.new_action()):
                self.assertTrue(studio_diagnostics.current_action())
            self.assertIsNone(studio_diagnostics.current_action())
            # And the next mint point starts clean, not adopted:
            self.assertNotEqual(studio_diagnostics.ensure_action(),
                                guid)
        finally:
            studio_diagnostics.ACTION.reset(token)


class _FakeResidency:
    resident = None

    def ensure(self, model_id, entry):
        return None

    def release(self):
        return None


class _WorkerStudio:
    """The engine boundary behind the HTTP hub: its image start
    runs a REAL worker subprocess, which fails -- the failure the
    queue must record under the submitting action's GUID."""

    def __init__(self, root):
        # The Handler resolves self.studio through the hub, so this
        # object is also the request's studio: workspace_id and
        # directory ride along with the engine entry points.
        self.workspace_id = 'free-work'
        self.directory = str(root)
        self.chat = SimpleNamespace(stop=lambda: None)
        self.image_service = None
        self.voice = SimpleNamespace(start=lambda settings: None)

    def start(self, settings):
        raise RuntimeError('dispatch boom 79')

    def start_image(self, settings):
        proc = subprocess.run(
            [sys.executable, '-c',
             'import sys; sys.stderr.write("worker boom 79\n"); '
             'sys.exit(3)'],
            capture_output=True, text=True)
        raise RuntimeError('worker exited %s: %s'
                           % (proc.returncode,
                              proc.stderr.strip()))


class _HttpHub:
    """The hub surface the real Handler touches for a generate
    route: capture/admission passthroughs and the REAL JobQueue,
    so a POST flows request -> enqueue -> job row exactly as in
    production (no in-thread fake queue)."""

    def __init__(self, root):
        self.store = _FakeStore(root)
        self.gate = threading.RLock()
        self.instances = {}
        self.reserved = False
        self.models = None
        self._studio = _WorkerStudio(root)
        from studio_queue import JobQueue
        self.queue = JobQueue(self)

    @contextmanager
    def admission(self, path, workspace=None):
        yield

    def capture(self, workspace, engine, value):
        return value

    def studio(self, workspace):
        return self._studio

    def busy(self, include_queue=True):
        return False


class ActionCorrelationTests(unittest.TestCase):
    """One forced multi-stage action -- a real HTTP submit through
    the real Handler (the do_POST mint point), queue dispatch on
    another thread, the model swap, and a real worker subprocess
    failing -- whose captured log lines ALL carry the same GUID
    beside the job id; a second action proves GUIDs do not bleed.

    BLOCKING-5 rewrite (Kavya's review): the first cut ran both
    actions sequentially on one thread against an in-thread fake
    queue and cleared the ACTION contextvar by hand before each
    submission, which masked the BLOCKING-1 mint leak and never
    exercised do_POST at all. This version clears NOTHING: the
    mint discipline (new_action mints without setting;
    action_scope restores the prior context) must make manual
    clearing unnecessary, and the ambient-context assertions at
    the end fail if it does not."""

    def _submit(self, port):
        conn = http.client.HTTPConnection('127.0.0.1', port,
                                          timeout=30)
        conn.request('POST', '/api/image/generate',
                     body=json.dumps(
                         {'prompt': 'x', 'owner': 'user',
                          'model_id': 'image-sdxl-realvis'}),
                     headers={'Host': '127.0.0.1:%d' % port,
                              'Origin': 'http://127.0.0.1:%d' % port,
                              'X-Studio-Token': studio.TOKEN,
                              'Content-Type': 'application/json'})
        response = conn.getresponse()
        payload = json.loads(response.read())
        status = response.status
        conn.close()
        self.assertEqual(status, 202, payload)
        return payload

    def test_multi_stage_action_shares_one_guid(self):
        self.assertIsNone(studio_diagnostics.current_action())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_log = Diagnostics(root / 'logs')
            with mock.patch.object(studio_diagnostics, 'LOG',
                                   fake_log):
                hub = _HttpHub(root)
                queue = hub.queue
                queue.available_gpu = lambda row: True
                queue.residency = _FakeResidency()
                server = studio.ThreadingHTTPServer(
                    ('127.0.0.1', 0), studio.Handler)
                server.hub = hub
                server.studio = hub._studio
                port = server.server_address[1]
                threading.Thread(target=server.serve_forever,
                                 daemon=True).start()
                try:
                    with mock.patch.object(studio, 'PORT', port):
                        first = self._submit(port)
                        second = self._submit(port)
                finally:
                    server.shutdown()
                    server.server_close()
                # Dispatch crosses a real thread boundary, as the
                # queue's own runner thread does in production.
                for _ in range(2):
                    tick = threading.Thread(target=queue.tick)
                    tick.start()
                    tick.join()
                row_a, row_b = queue.doc['jobs']
                fake_log.record('info', 'startup', 'no action here')
                # Nothing leaked into THIS thread's context either:
                # no manual clearing was done or needed.
                self.assertIsNone(
                    studio_diagnostics.current_action())
            self.assertEqual(row_a['id'], first['id'])
            self.assertEqual(row_b['id'], second['id'])
            guid_a, guid_b = first['action'], second['action']
            self.assertTrue(guid_a)
            self.assertTrue(guid_b)
            self.assertNotEqual(guid_a, guid_b)
            self.assertEqual(row_a['action'], guid_a)
            self.assertEqual(row_b['action'], guid_b)
            # The job record itself carries the GUID beside the id.
            on_disk = json.loads(queue.file(row_a).read_text(
                encoding='utf-8'))
            self.assertEqual(on_disk['action'], guid_a)
            self.assertEqual(row_a['status'], 'failed')
            self.assertIn('worker boom 79', row_a['message'])
            events = fake_log.events()
            for row, guid in ((row_a, guid_a), (row_b, guid_b)):
                lines = [e for e in events if e.get('job') == row['id']]
                self.assertGreaterEqual(len(lines), 3, lines)
                self.assertTrue(any('Job queued' in e['message']
                                    for e in lines), lines)
                self.assertTrue(any('Model resident' in e['message']
                                    for e in lines), lines)
                self.assertTrue(any(e['level'] == 'error'
                                    for e in lines), lines)
                for line in lines:
                    self.assertEqual(line['action'], guid, line)
                    self.assertTrue(line['site'].startswith(
                        'studio_queue.py:'), line)
            # No bleed: no line of one action carries the other's id.
            for line in events:
                if line.get('job') == row_a['id']:
                    self.assertNotEqual(line['action'], guid_b)
                if line.get('job') == row_b['id']:
                    self.assertNotEqual(line['action'], guid_a)
            # Lines with no action context carry the null marker.
            orphan = [e for e in events
                      if e['message'] == 'no action here']
            self.assertEqual(len(orphan), 1)
            self.assertIsNone(orphan[0]['action'])
