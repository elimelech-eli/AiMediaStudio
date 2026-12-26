"""PR #95 tests: the shared Studio teardown drain.

The disease these tests pin, deterministically and on any OS:
a Studio finish path spawns the tracked finish_auto_audit
thread, which merges the audit verdict into job.json AFTER the
test body returns. A suite that removes its TemporaryDirectory
without draining that thread races a live writer -- on Windows
the race surfaces as the WinError 145/32 teardown flake that
wore four suites across PRs #93/#94; here the writer is parked
on a test-owned gate, so the race is not timed but PROVEN:
the thread is alive, the drain blocks while it is parked, and
its write lands in job.json before any cleanup may proceed.

The harness mirrors test_studio_image_stderr's
FinishImageRecordTests (a __new__ Studio with a Mock image
service driving the real finish_image); the auditor itself is
replaced at the studio_auto_audit seam with the gated fake, so
no auditor stack is needed.
"""
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import studio  # noqa: E402
import studio_auto_audit  # noqa: E402
from studio_diagnostics import Diagnostics  # noqa: E402
from studio_test_support import arm_studio_teardown, drain_studio  # noqa: E402


class _FakeApp:
    """Duck-typed drain target for the arming contract tests."""

    def __init__(self, record):
        self.record = record

    def drain_job_threads(self, timeout=None):
        self.record.append('drain')
        return True


class ArmContractTests(unittest.TestCase):
    """arm_studio_teardown's ordering + tolerance contract."""

    def test_drain_runs_before_the_temp_cleanup(self):
        order = []
        fake = _FakeApp(order)

        class Inner(unittest.TestCase):
            def setUp(self):
                # The suite shape under contract: temp cleanup
                # registered FIRST, the drain armed after it.
                self.addCleanup(lambda: order.append('temp'))
                arm_studio_teardown(self, lambda: fake)

            def test_nothing(self):
                pass

        suite = unittest.TestLoader().loadTestsFromTestCase(Inner)
        result = unittest.TextTestRunner(
            stream=io.StringIO()).run(suite)
        self.assertTrue(result.wasSuccessful())
        self.assertEqual(order, ['drain', 'temp'])

    def test_resolver_returning_none_is_a_noop(self):
        case = unittest.TestCase()
        drain = arm_studio_teardown(case, lambda: None)
        drain()  # must not raise

    def test_drain_studio_tolerates_none_and_empty_registry(self):
        drain_studio(None)
        app = studio.Studio.__new__(studio.Studio)
        app.directory = HERE
        app.lock = threading.RLock()
        drain_studio(app, timeout=5)


class GatedAuditDrainTests(unittest.TestCase):
    """The flake itself, with the writer parked on a gate."""

    def setUp(self):
        (HERE / 'tmp').mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=HERE / 'tmp')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _app(self, status_rows):
        app = studio.Studio.__new__(studio.Studio)
        app.directory = self.root
        app.lock = threading.RLock()
        app.image_current = 'job'
        app.image_states = {}
        app.image_service = mock.Mock()
        app.image_service.status.side_effect = status_rows
        app.image_service.busy.return_value = False
        return app

    def test_drain_joins_the_parked_audit_writer_before_cleanup(self):
        output = self.root / 'uploads/freevideo-image/result.png'
        output.parent.mkdir(parents=True)
        output.write_bytes(b'local fixture image')
        app = self._app([{'phase': 'complete',
                          'file': 'freevideo-image/result.png'}])
        row = dict(id='job', status='running', started=0,
                   settings={'workspace_id': 'fixture'})
        folder = self.root / 'image-jobs' / 'job'
        folder.mkdir(parents=True)

        entered = threading.Event()
        gate = threading.Event()

        def gated_audit(audited, image, folder=None, root=None):
            audited['audit'] = {'verdict': 'gated'}
            entered.set()
            gate.wait(timeout=120)

        log = Diagnostics(self.root / 'logs')
        with mock.patch.object(
                studio_auto_audit, 'audit_completed_image',
                gated_audit), mock.patch.object(studio, 'LOG', log):
            app.finish_image(folder, row, 'worker-key')

            # The writer is spawned and PARKED inside the audit:
            # alive at exactly the moment an undrained suite
            # would remove this tree. This is the flake, named.
            self.assertTrue(entered.wait(timeout=10))
            alive = [t for t in app._job_threads if t.is_alive()]
            self.assertTrue(
                alive, 'finish_auto_audit thread should be live')

            done = threading.Event()
            outcome = {}

            def run_drain():
                try:
                    drain_studio(app, timeout=60)
                    outcome['ok'] = True
                except Exception as exc:  # noqa: BLE001
                    outcome['error'] = exc
                finally:
                    done.set()

            drainer = threading.Thread(target=run_drain)
            drainer.start()
            # While the writer is parked, the drain must NOT
            # complete: joining is the mechanism, not a wait.
            self.assertFalse(
                done.wait(timeout=1.0),
                'drain completed while the audit writer was '
                'still parked -- teardown would race it')
            gate.set()
            self.assertTrue(done.wait(timeout=15))
            drainer.join(timeout=15)
            self.assertTrue(outcome.get('ok'), outcome)

            # The writer's merge LANDED before cleanup may run:
            # the record on disk carries the audit verdict.
            record = json.loads(
                (folder / 'job.json').read_text(encoding='utf-8'))
            self.assertEqual(record['status'], 'completed')
            self.assertEqual(record['audit'], {'verdict': 'gated'})
        # setUp's cleanup now removes a tree no writer touches.


if __name__ == '__main__':
    unittest.main()
