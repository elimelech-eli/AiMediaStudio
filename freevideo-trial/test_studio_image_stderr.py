"""PR #75 tests: the image worker's stderr tail survives its failure.

Origin (2026-12-24 dual-backend incident): three image jobs failed
identically under a mislaunched backend -- workers hung before first
progress and were killed by the infer deadline as `worker_exit`. The
exact block point was UNPROVABLE because image_gen's Worker drained
the worker subprocess's stderr and discarded it by design. The drain
exists for a reason (a worker writing more than a pipe buffer of
diagnostics must never block), but discarding made every worker_exit
a failure without evidence.

Design under test: the drain keeps a bounded tail (STDERR_TAIL_CHARS,
front-trimmed at a line boundary, the END never cut); the Service
state for a failed job carries it as `worker_stderr_tail`; studio's
finish_image copies it onto the job record (job.json) beside
error_detail. Success records never carry it.

Part A loads image_gen/service.py by file path under a synthetic
package (the test_image_refine.py pattern) with the engine siblings
stubbed, and drives REAL subprocess children -- the pipe behavior
under test (draining, blocking, EOF) is the operating system's, so
no fake is offered at that seam. Part B drives the real
studio.finish_image with a Mock image service (the
test_studio_diagnostics.py pattern): the state -> job.json hand-off
is the production one.
"""
import importlib.util
import json
import queue as queue_module
import re
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

HERE = Path(__file__).parent
IMAGE_GEN = HERE / 'FreeVideo/freevideo_engine/image_gen'


# ---------------------------------------------------------------- Part A

def _load_service():
    pkg = types.ModuleType('stderrtest')
    pkg.__path__ = []
    gen = types.ModuleType('stderrtest.image_gen')
    gen.__path__ = []
    sys.modules['stderrtest'] = pkg
    sys.modules['stderrtest.image_gen'] = gen
    pkg.image_gen = gen

    image_pack = types.ModuleType('stderrtest.image_gen.image_pack')
    sys.modules['stderrtest.image_gen.image_pack'] = image_pack
    gen.image_pack = image_pack

    locking = types.ModuleType('stderrtest.locking')

    class _Lease:
        def __enter__(self):
            return 0

        def __exit__(self, *exc):
            return False

    locking.runtime_lock = lambda *a, **k: _Lease()
    sys.modules['stderrtest.locking'] = locking
    pkg.locking = locking

    background_compile = types.ModuleType('stderrtest.background_compile')
    background_compile.COMPILE = types.SimpleNamespace(stop=lambda: None)
    sys.modules['stderrtest.background_compile'] = background_compile
    pkg.background_compile = background_compile

    encoder_prewarm = types.ModuleType('stderrtest.encoder_prewarm')
    encoder_prewarm.IDLE = types.SimpleNamespace(stop=lambda: None)
    sys.modules['stderrtest.encoder_prewarm'] = encoder_prewarm
    pkg.encoder_prewarm = encoder_prewarm

    resident_process = types.ModuleType('stderrtest.resident_process')
    resident_process.OWNER = types.SimpleNamespace(
        active=False, process=None, endpoint=None,
        stop_prewarm=lambda: None, record=lambda **kw: None)
    resident_process.ENV = 'FREEVIDEO_RESIDENT_TEST'
    resident_process.SessionRestarted = type(
        'SessionRestarted', (Exception,), {})
    resident_process.release_idle_cache = lambda env, fd: None
    sys.modules['stderrtest.resident_process'] = resident_process
    pkg.resident_process = resident_process

    processes = types.ModuleType('stderrtest.processes')
    processes.HANDLE_ENV = 'FREEVIDEO_HANDLE_TEST'

    def _stop(process, grace=5.):
        if process.poll() is None:
            process.kill()
        process.wait()

    processes.stop = _stop
    sys.modules['stderrtest.processes'] = processes
    pkg.processes = processes

    comfy_bridge = types.ModuleType('stderrtest.comfy_bridge')
    comfy_bridge.source_root = lambda: Path('.')
    sys.modules['stderrtest.comfy_bridge'] = comfy_bridge
    pkg.comfy_bridge = comfy_bridge

    comfy_environment = types.ModuleType('stderrtest.comfy_environment')
    comfy_environment.isolated_environment = lambda root, src: {}
    sys.modules['stderrtest.comfy_environment'] = comfy_environment
    pkg.comfy_environment = comfy_environment

    spec = importlib.util.spec_from_file_location(
        'stderrtest.image_gen.service', IMAGE_GEN / 'service.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['stderrtest.image_gen.service'] = module
    gen.service = module
    spec.loader.exec_module(module)
    return module


service_module = _load_service()
Worker = service_module.Worker
STDERR_TAIL_CHARS = service_module.STDERR_TAIL_CHARS

FAIL_TEXT = (
    'worker boot: loading the picture engine\n'
    'Traceback (most recent call last):\n'
    '  File "worker.py", line 991, in <module>\n'
    '    raise RuntimeError("bang")\n'
    'RuntimeError: DISTINCTIVE-FAILURE-MARKER-7f3a\n'
)
FAIL_CHILD = (
    'import sys\n'
    f'sys.stderr.write({FAIL_TEXT!r})\n'
    'sys.stderr.flush()\n'
    'sys.exit(3)\n'
)
FLOOD_LINES = 4096
FLOOD_CHILD = (
    'import sys, json\n'
    f'for i in range({FLOOD_LINES}):\n'
    "    sys.stderr.write('flood %06d ' % i + 'x' * 100 + '\\n')\n"
    'sys.stderr.flush()\n'
    "print(json.dumps({'phase': 'progress', 'stage': 'load', 'fraction': 0.5}), flush=True)\n"
)
SINGLE_LINE = 'A' * (1024 * 1024) + 'END-OF-LINE-MARKER'
SINGLE_LINE_CHILD = (
    'import sys\n'
    # Built inside the child: a 1 MiB literal cannot ride in argv.
    "sys.stderr.write('A' * (1024 * 1024) + 'END-OF-LINE-MARKER')\n"
    'sys.stderr.flush()\n'
    'sys.exit(1)\n'
)
HANG_CHILD = (
    'import sys\n'
    'i = 0\n'
    'while True:\n'
    '    i += 1\n'
    "    sys.stderr.write('CHUNK %06d ' % i + 'y' * 4000 + '\\n')\n"
    '    sys.stderr.flush()\n'
)


def spawn_child(script):
    """A real worker-shaped subprocess: text pipes, like Service.spawn."""
    return subprocess.Popen(
        [sys.executable, '-c', script],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding='utf-8',
        errors='replace')


def make_service():
    machine = {'model_root': '.', 'device_backend': 'cpu'}
    return service_module.Service(lambda: (Path('.'), machine),
                                  lambda: '.',
                                  video_busy=lambda: False)


class WorkerTailTests(unittest.TestCase):
    """(i) at the pipe: a dying worker's stderr tail is kept verbatim."""

    def test_failure_tail_verbatim(self):
        process = spawn_child(FAIL_CHILD)
        worker = Worker(process)
        self.assertEqual(process.wait(timeout=15), 3)
        worker.close()
        self.assertEqual(worker.stderr_tail(), FAIL_TEXT)

    def test_flood_never_blocks_and_tail_is_the_end(self):
        """(ii) at the pipe: ~460 KiB of stderr (7x a pipe buffer) must
        not stall the worker -- it still delivers its stdout row --
        and the retained tail is the END of the stream, bounded."""
        process = spawn_child(FLOOD_CHILD)
        worker = Worker(process)
        row = worker.rows.get(timeout=30)
        self.assertEqual(row['phase'], 'progress')
        self.assertEqual(process.wait(timeout=15), 0)
        worker.close()
        tail = worker.stderr_tail()
        self.assertLessEqual(len(tail), STDERR_TAIL_CHARS)
        last_line = ('flood %06d ' % (FLOOD_LINES - 1)) + 'x' * 100
        self.assertTrue(tail.endswith(last_line + '\n'), tail[-200:])
        self.assertNotIn('flood 000000', tail)

    def test_oversized_single_line_stays_in_budget(self):
        """(iv): one 1 MiB line with no newline -- the budget holds and
        the tail is the line's last STDERR_TAIL_CHARS characters."""
        process = spawn_child(SINGLE_LINE_CHILD)
        worker = Worker(process)
        self.assertEqual(process.wait(timeout=15), 1)
        worker.close()
        tail = worker.stderr_tail()
        self.assertEqual(len(tail), STDERR_TAIL_CHARS)
        self.assertEqual(tail, SINGLE_LINE[-STDERR_TAIL_CHARS:])
        self.assertTrue(tail.endswith('END-OF-LINE-MARKER'))


class InferDeadlineTests(unittest.TestCase):
    """(ii): a worker that floods stderr and hangs is killed at the
    infer deadline WITH its tail captured -- and the flood proves the
    drain never let the pipe back up while it hung."""

    def test_deadline_kill_keeps_tail(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        service = make_service()
        process = spawn_child(HANG_CHILD)
        session = Worker(process)
        value = dict(prompt='a portrait', width=256, height=256, seed=1,
                     images=[], loras=[], path=str(Path(tmp.name) / 'out.png'))
        with mock.patch.object(service_module, 'INFER_DEADLINE_SECONDS', 2.):
            with self.assertRaises(TimeoutError):
                service.infer(session, value)
        if process.poll() is None:
            process.kill()
        process.wait(timeout=15)
        session.close()
        tail = session.stderr_tail()
        self.assertLessEqual(len(tail), STDERR_TAIL_CHARS)
        chunks = [int(n) for n in re.findall(r'CHUNK (\d+)', tail)]
        self.assertTrue(chunks, 'no chunk markers in the captured tail')
        # Each chunk is ~4 KiB; chunk 25 alone means >100 KiB crossed
        # the pipe -- more than its buffer -- while the worker hung.
        self.assertGreaterEqual(max(chunks), 25)


class WorkFailureTests(unittest.TestCase):
    """(i) at the service: a worker that dies before first progress
    fails the job as worker_exit AND the state carries its stderr
    tail verbatim -- the dual-backend incident's missing evidence."""

    def test_work_failure_state_carries_tail(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        service = make_service()
        service.spawn = lambda root, machine, env, descriptor: spawn_child(FAIL_CHILD)
        service._busy = True
        service.requests.put(dict(
            prompt='a portrait', width=256, height=256, seed=1,
            images=[], loras=[], path=str(Path(tmp.name) / 'out.png')))
        service.work(Path(tmp.name), {'model_root': tmp.name,
                                      'device_backend': 'cpu'})
        state = service.state
        self.assertEqual(state['phase'], 'failed')
        self.assertEqual(state['error'], 'worker_exit')
        self.assertEqual(state['worker_stderr_tail'], FAIL_TEXT)


PROGRESS_THEN_HANG_CHILD = (
    'import json, sys, time\n'
    "print(json.dumps({'phase': 'progress', 'stage': 'decode', 'fraction': 0.9}), flush=True)\n"
    'while True:\n'
    '    time.sleep(60)\n'
)
PROGRESS_THEN_DIE_CHILD = (
    'import json, sys\n'
    "print(json.dumps({'phase': 'progress', 'stage': 'denoise', 'fraction': 0.5}), flush=True)\n"
    'sys.exit(3)\n'
)


class FailureRecordTests(unittest.TestCase):
    """PR-1: a failure record names its own mechanism.

    The 2026-12-28 job 665884a8 died DURING DECODE at 608 s on the
    infer deadline's signature and filed as a bare 'worker_exit' --
    the deadline impersonating a death, the live progress
    discarded, the exit code never read. These pins drive work()
    with real children (the WorkFailureTests posture): the
    deadline kill files as worker_timeout WITH its evidence, a
    genuine mid-job death files as worker_exit WITH its evidence,
    and a death before any progress stamps no progress at all.
    """

    def _run_work(self, child, **patches):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        service = make_service()
        service.spawn = lambda root, machine, env, descriptor: spawn_child(child)
        service._busy = True
        service.requests.put(dict(
            prompt='a portrait', width=256, height=256, seed=1,
            images=[], loras=[], path=str(Path(tmp.name) / 'out.png')))
        with mock.patch.object(service_module, 'INFER_DEADLINE_SECONDS',
                               patches.get('deadline', 600.)):
            service.work(Path(tmp.name), {'model_root': tmp.name,
                                          'device_backend': 'cpu'})
        return service.state

    def test_deadline_kill_files_as_worker_timeout_with_evidence(self):
        state = self._run_work(PROGRESS_THEN_HANG_CHILD, deadline=2.)
        self.assertEqual(state['phase'], 'failed')
        self.assertEqual(state['error'], 'worker_timeout')
        self.assertIn('decode', state['error_detail'])
        self.assertIn('90%', state['error_detail'])
        self.assertEqual(state['last_progress'],
                         {'stage': 'decode', 'fraction': 0.9, 'at_deadline': True})
        self.assertIsInstance(state['worker_exit_code'], int)
        self.assertNotEqual(state['worker_exit_code'], 0)

    def test_genuine_death_files_as_worker_exit_with_evidence(self):
        state = self._run_work(PROGRESS_THEN_DIE_CHILD)
        self.assertEqual(state['phase'], 'failed')
        self.assertEqual(state['error'], 'worker_exit')
        self.assertEqual(state['last_progress'],
                         {'stage': 'denoise', 'fraction': 0.5, 'at_deadline': False})
        self.assertEqual(state['worker_exit_code'], 3)

    def test_death_before_progress_stamps_no_progress(self):
        state = self._run_work(FAIL_CHILD)
        self.assertEqual(state['error'], 'worker_exit')
        self.assertEqual(state['worker_exit_code'], 3)
        self.assertNotIn('last_progress', state)


class ErrorRowTests(unittest.TestCase):
    """A worker-reported error row gains the tail beside error_detail;
    sessions that keep no tail (the pre-#75 shape) gain nothing."""

    def _session(self, rows, **extra):
        session = types.SimpleNamespace(
            rows=queue_module.Queue(), sent=[],
            process=types.SimpleNamespace(poll=lambda: None), **extra)
        session.send = lambda **kwargs: session.sent.append(kwargs)
        for row in rows:
            session.rows.put(row)
        return session

    def test_error_row_state_carries_tail(self):
        service = make_service()
        session = self._session(
            [{'phase': 'error', 'code': 'generation_failed',
              'error_detail': 'skeleton went missing'}],
            stderr_tail=lambda: 'TAIL-TEXT-9b')
        value = dict(prompt='a portrait', width=256, height=256, seed=1,
                     images=[], loras=[], path='out.png')
        service.infer(session, value)
        self.assertEqual(service.state['phase'], 'failed')
        self.assertEqual(service.state['error'], 'generation_failed')
        self.assertEqual(service.state['worker_stderr_tail'], 'TAIL-TEXT-9b')

    def test_error_row_without_tail_stays_shapeless(self):
        service = make_service()
        session = self._session(
            [{'phase': 'error', 'code': 'generation_failed',
              'error_detail': 'skeleton went missing'}])
        value = dict(prompt='a portrait', width=256, height=256, seed=1,
                     images=[], loras=[], path='out.png')
        service.infer(session, value)
        self.assertEqual(service.state['phase'], 'failed')
        self.assertNotIn('worker_stderr_tail', service.state)


try:
    from PIL import Image as _PILImage
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False


@unittest.skipUnless(HAVE_PIL, 'real PIL needed for infer result verification')
class SuccessShapeServiceTests(unittest.TestCase):
    """(iii) at the service: a successful job's state carries NO tail,
    even when the worker printed to stderr the whole way."""

    def test_success_state_has_no_tail(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / 'out.png'
        _PILImage.new('RGB', (256, 256), (10, 20, 30)).save(target)
        service = make_service()
        session = types.SimpleNamespace(
            rows=queue_module.Queue(), sent=[],
            process=types.SimpleNamespace(poll=lambda: None),
            stderr_tail=lambda: 'harmless worker warnings\n')
        session.send = lambda **kwargs: session.sent.append(kwargs)
        session.rows.put({'phase': 'result', 'path': str(target),
                          'seconds': 5.0, 'plan': None})
        value = dict(prompt='a portrait', width=256, height=256, seed=1,
                     images=[], loras=[], path=str(target))
        service.infer(session, value)
        self.assertEqual(service.state['phase'], 'complete')
        self.assertNotIn('worker_stderr_tail', service.state)


# ---------------------------------------------------------------- Part B

def _pil_absent():
    try:
        return importlib.util.find_spec('PIL') is None
    except (ImportError, ValueError):
        return True


if _pil_absent():
    # Same import-only stand-in as test_studio_remote_parity (PR #71):
    # importing the real studio pulls PIL in transitively; the bare CI
    # interpreter has none. finish_image's failure hand-off exercised
    # below never calls PIL; the real PIL is used whenever present.
    _pil = types.ModuleType('PIL')
    _pil.Image = types.ModuleType('PIL.Image')
    _pil.ImageOps = types.ModuleType('PIL.ImageOps')
    sys.modules.setdefault('PIL', _pil)
    sys.modules.setdefault('PIL.Image', _pil.Image)
    sys.modules.setdefault('PIL.ImageOps', _pil.ImageOps)

import studio  # noqa: E402
from studio_diagnostics import Diagnostics  # noqa: E402


class FinishImageRecordTests(unittest.TestCase):
    """(i)/(iii) at the record: finish_image writes the tail into
    job.json on failure, and success/failure-without-tail records
    keep their exact pre-#75 shape."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=HERE / 'tmp')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # PR #95 (the shared teardown contract, studio_test_support):
        # finish_image spawns the tracked finish_auto_audit thread,
        # which merges the audit into job.json AFTER the test's
        # assertions -- this suite's WinError 145 teardown flake
        # (PRs #93/#94) was that writer still holding the tree when
        # cleanup removed it. Registered after tmp.cleanup, so LIFO
        # drains the Studio's threads first; _app records each
        # per-method Studio on self.app for the resolver.
        from studio_test_support import arm_studio_teardown
        arm_studio_teardown(self, lambda: getattr(self, 'app', None))

    def _app(self, status_rows):
        app = studio.Studio.__new__(studio.Studio)
        app.directory = self.root
        app.lock = threading.RLock()
        app.image_current = 'job'
        app.image_states = {}
        app.image_service = mock.Mock()
        app.image_service.status.side_effect = status_rows
        app.image_service.busy.return_value = False
        self.app = app
        return app

    def _run(self, app, row):
        folder = self.root / 'image-jobs' / 'job'
        folder.mkdir(parents=True)
        log = Diagnostics(self.root / 'logs')
        with mock.patch.object(studio, 'write_json',
                               wraps=studio.write_json) as _w, \
                mock.patch.object(studio.time, 'sleep'), \
                mock.patch.object(studio, 'LOG', log):
            # write_json wraps the real one: the record on disk is the
            # assertion target, not a call log.
            app.finish_image(folder, row, 'worker-key')
        return json.loads((folder / 'job.json').read_text(encoding='utf-8'))

    def test_failed_job_record_carries_tail_verbatim(self):
        app = self._app([{'phase': 'failed', 'error': 'worker_exit',
                          'worker_stderr_tail': FAIL_TEXT}])
        row = dict(id='job', status='running', started=0,
                   settings={'workspace_id': 'fixture'})
        record = self._run(app, row)
        self.assertEqual(record['status'], 'failed')
        self.assertEqual(record['worker_stderr_tail'], FAIL_TEXT)

    def test_failed_job_record_without_tail_keeps_shape(self):
        app = self._app([{'phase': 'failed', 'error': 'generation_failed',
                          'error_detail': 'RuntimeError: bang'}])
        row = dict(id='job', status='running', started=0,
                   settings={'workspace_id': 'fixture'})
        record = self._run(app, row)
        self.assertEqual(record['status'], 'failed')
        self.assertEqual(record['error_detail'], 'RuntimeError: bang')
        self.assertNotIn('worker_stderr_tail', record)

    def test_failed_record_carries_progress_and_exit_code(self):
        # PR-1 at the record: the service state's failure evidence
        # (last progress + exit code) lands on job.json beside
        # error_detail, and a worker_timeout keeps its own name as
        # the record's message instead of impersonating a death.
        app = self._app([{'phase': 'failed', 'error': 'worker_timeout',
                          'error_detail': 'Inference deadline of 600s expired during decode',
                          'last_progress': {'stage': 'decode', 'fraction': 0.9,
                                            'at_deadline': True},
                          'worker_exit_code': -9}])
        row = dict(id='job', status='running', started=0,
                   settings={'workspace_id': 'fixture'})
        record = self._run(app, row)
        self.assertEqual(record['status'], 'failed')
        self.assertEqual(record['message'], 'worker_timeout')
        self.assertEqual(record['last_progress'],
                         {'stage': 'decode', 'fraction': 0.9, 'at_deadline': True})
        self.assertEqual(record['worker_exit_code'], -9)

    def test_completed_job_record_has_no_tail(self):
        output = self.root / 'uploads/freevideo-image/result.png'
        output.parent.mkdir(parents=True)
        output.write_bytes(b'local fixture image')
        app = self._app([{'phase': 'complete',
                          'file': 'freevideo-image/result.png'}])
        row = dict(id='job', status='running', started=0,
                   settings={'workspace_id': 'fixture'})
        record = self._run(app, row)
        self.assertEqual(record['status'], 'completed')
        self.assertNotIn('worker_stderr_tail', record)


class GpuHolderTests(unittest.TestCase):
    """PR-1 (Eli's addition): /api/state names the card's holder.

    The query machinery (NVML via background_room.Gpu) is faked at
    the module seam; the classification under test is studio's:
    the largest process on the card, named 'studio' when it is the
    image worker's own family, 'external' otherwise -- and None
    whenever the card is free or the query cannot run, because the
    state response must never break over a holder it cannot name.
    """

    def _app(self, rows, worker_pid=None, gpu_error=False):
        app = studio.Studio.__new__(studio.Studio)
        process = None
        if worker_pid is not None:
            process = types.SimpleNamespace(pid=worker_pid, poll=lambda: None)
        app.image_service = types.SimpleNamespace(process=process)
        room = types.ModuleType('freevideo_engine.background_room')

        class _Gpu:
            def __init__(self, uuid):
                pass

            def processes(self):
                if gpu_error:
                    raise RuntimeError('nvml gone')
                return rows

        room.Gpu = _Gpu
        room.family = lambda pid: {pid, pid + 1000}
        self._room = room
        return app

    def _holder(self, app):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        app.directory = root
        (root / 'runtime').mkdir(parents=True)
        (root / 'runtime' / 'machine.json').write_text(
            json.dumps({'gpu_uuid': 'GPU-fixture'}), encoding='utf-8')
        with mock.patch.dict(sys.modules,
                             {'freevideo_engine.background_room': self._room}), \
                mock.patch.object(studio, 'ROOT', root):
            return app.gpu_holder()

    def test_external_holder_named_with_size(self):
        app = self._app({4242: 3 * 1024 ** 3, 777: 128 * 1024 ** 2})
        self.assertEqual(self._holder(app),
                         {'pid': 4242, 'mib': 3072, 'kind': 'external'})

    def test_studio_worker_named_as_studio(self):
        app = self._app({222: 512 * 1024 ** 2}, worker_pid=222)
        self.assertEqual(self._holder(app),
                         {'pid': 222, 'mib': 512, 'kind': 'studio'})

    def test_free_card_names_nobody(self):
        app = self._app({})
        self.assertIsNone(self._holder(app))

    def test_query_failure_names_nobody(self):
        app = self._app(None, gpu_error=True)
        self.assertIsNone(self._holder(app))


if __name__ == '__main__':
    unittest.main()
