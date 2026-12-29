"""PR-2 tests: the supervisor recovers from a worker death.

Origin (2026-12-28 evening, the stability research): image job
665884a8 was killed at the 600 s deadline during decode; the two
jobs behind it then failed in PREFLIGHT at +10s and +29s with
'no_memory', because the killed worker's memory still read as
used and preflight read the budget once and failed the job
outright -- no reap verification, no wait, no retry. The same
evening's timings showed the second defect: the 600 s clock
started at SEND, so a 2m23s cold load ate the job's own budget.

Design under test (service.py): the infer deadline from send is
the load bound only -- the inference clock starts at the
worker's first non-load progress; a session that ends failed or
cancelled is remembered as a death, and the next admission reaps
the corpse's tree, then retries the memory verdict inside a
bounded wait (a job fails no_memory only if the memory genuinely
never returns); and once per Service, the first admission reaps
orphaned workers of a previous backend incarnation, identified
by the worker module's EXACT command-line token -- with decoys
pinned, because a process that merely resembles a worker is
Eli's own business and must survive.

The service harness (synthetic-package loader, real subprocess
children) is test_studio_image_stderr's; this file imports it
rather than duplicating it.
"""
import queue as queue_module
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import test_studio_image_stderr as harness

service_module = harness.service_module
make_service = harness.make_service
spawn_child = harness.spawn_child
FAIL_CHILD = harness.FAIL_CHILD

try:
    import psutil
    HAVE_PSUTIL = True
except ImportError:
    HAVE_PSUTIL = False

SLEEPY_CHILD = 'import time\ntime.sleep(60)\n'


def fake_session():
    session = types.SimpleNamespace(
        rows=queue_module.Queue(), sent=[],
        process=types.SimpleNamespace(poll=lambda: None))
    session.send = lambda **kwargs: session.sent.append(kwargs)
    return session


def feed(session, script, stop):
    """Put (delay, row) pairs onto the session's row queue."""
    def run():
        for delay, row in script:
            if stop.wait(delay):
                return
            session.rows.put(row)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


class ClockStartTests(unittest.TestCase):
    """The inference clock starts at load-complete; the load
    itself stays bounded by the same flat deadline from send."""

    def _value(self, tmp):
        return dict(prompt='a portrait', width=256, height=256, seed=1,
                    images=[], loras=[], path=str(Path(tmp) / 'out.png'))

    def test_clock_starts_at_load_complete(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        service = make_service()
        session = fake_session()
        stop = threading.Event()
        self.addCleanup(stop.set)
        feed(session, [
            (0., {'phase': 'progress', 'stage': 'load', 'fraction': 0.5}),
            (2., {'phase': 'progress', 'stage': 'text', 'fraction': 0.1}),
        ], stop)
        started = time.monotonic()
        with mock.patch.object(service_module, 'INFER_DEADLINE_SECONDS', 3.):
            with self.assertRaises(service_module._InferTimeout) as caught:
                service.infer(session, self._value(tmp.name))
        elapsed = time.monotonic() - started
        # Load completed at ~2s, so the 3s inference clock expires
        # at ~5s -- NOT at 3s from send (the pre-PR-2 behavior).
        self.assertGreaterEqual(elapsed, 4.4)
        self.assertEqual(caught.exception.stage, 'text')

    def test_load_itself_stays_bounded(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        service = make_service()
        session = fake_session()
        stop = threading.Event()
        self.addCleanup(stop.set)
        feed(session, [
            (0., {'phase': 'progress', 'stage': 'load', 'fraction': 0.1}),
            (0.5, {'phase': 'progress', 'stage': 'load', 'fraction': 0.6}),
            (0.5, {'phase': 'progress', 'stage': 'load', 'fraction': 0.9}),
        ], stop)
        started = time.monotonic()
        with mock.patch.object(service_module, 'INFER_DEADLINE_SECONDS', 2.):
            with self.assertRaises(service_module._InferTimeout) as caught:
                service.infer(session, self._value(tmp.name))
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 3.5)
        self.assertEqual(caught.exception.stage, 'load')


class DeathRecoveryTests(unittest.TestCase):
    """A death is remembered; the next admission reaps, waits,
    and retries the memory verdict instead of failing the job."""

    def test_failed_work_marks_the_death(self):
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
        self.assertEqual(service.state['error'], 'worker_exit')
        self.assertTrue(service._session_died)
        self.assertIsNotNone(service._dead_process)

    def _service_with_preflight(self, outcomes):
        service = make_service()
        calls = []

        def preflight(machine, value):
            calls.append(1)
            outcome = outcomes[min(len(calls) - 1, len(outcomes) - 1)]
            if outcome is not None:
                raise outcome

        service.preflight = preflight
        return service, calls

    def test_admission_retries_until_memory_returns(self):
        service, calls = self._service_with_preflight(
            [ValueError('no_memory'), ValueError('no_memory'), None])
        service._session_died = True
        with mock.patch.object(service_module, 'RECOVERY_POLL_SECONDS', 0.01):
            service._admit_preflight({}, {})
        self.assertEqual(len(calls), 3)
        # The death is consumed: a later admission with a failing
        # preflight keeps the immediate verdict.
        service.preflight = lambda machine, value: (_ for _ in ()).throw(
            ValueError('no_memory'))
        with self.assertRaises(ValueError):
            service._admit_preflight({}, {})

    def test_admission_gives_up_after_the_bound(self):
        service, calls = self._service_with_preflight(
            [ValueError('no_memory')])
        service._session_died = True
        with mock.patch.object(service_module, 'RECOVERY_WAIT_SECONDS', 0.05), \
                mock.patch.object(service_module, 'RECOVERY_POLL_SECONDS', 0.01):
            with self.assertRaises(ValueError) as caught:
                service._admit_preflight({}, {})
        self.assertEqual(caught.exception.args, ('no_memory',))
        self.assertGreater(len(calls), 1)

    def test_no_death_keeps_the_immediate_verdict(self):
        service, calls = self._service_with_preflight(
            [ValueError('no_memory')])
        with self.assertRaises(ValueError):
            service._admit_preflight({}, {})
        self.assertEqual(len(calls), 1)

    def test_non_memory_verdict_is_never_retried(self):
        service, calls = self._service_with_preflight(
            [ValueError('pack_missing')])
        service._session_died = True
        with self.assertRaises(ValueError):
            service._admit_preflight({}, {})
        self.assertEqual(len(calls), 1)

    def test_reap_kills_a_live_corpse(self):
        process = subprocess.Popen(
            [sys.executable, '-c', SLEEPY_CHILD],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, start_new_session=True)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        service = make_service()
        service._dead_process = process
        service._reap_dead_worker()
        self.assertIsNotNone(process.poll())
        self.assertIsNone(service._dead_process)


class OrphanReapTests(unittest.TestCase):
    """The startup reap's boundary: exact token, not ours, or it
    survives. Kavya's condition: the decoy is pinned, in test."""

    # The token as spawn() mints it (processes.module_command's
    # module argument): spelled out here so the pins fail one by
    # one on code that lacks the reap, not at collection.
    MODULE = 'freevideo_engine.image_gen.worker'

    def test_worker_module_constant_is_the_spawned_module(self):
        self.assertEqual(service_module.WORKER_MODULE, self.MODULE)

    def test_matcher_accepts_only_the_exact_token(self):
        candidates = [
            (101, ['python', '-c', 'code', 'src', self.MODULE, '--device', 'cuda']),
            (102, ['python', '-c', 'code', 'src', self.MODULE + '2']),
            (103, ['python', '/srv/image_gen/worker.py']),
            (104, ['editor', '--open', 'xx' + self.MODULE + 'yy']),
            (105, []),
            (106, None),
        ]
        self.assertEqual(
            service_module._orphan_worker_pids(candidates, own_pids=set()),
            [101])

    def test_matcher_never_takes_our_own(self):
        candidates = [(200, ['python', '-c', 'code', 'src', self.MODULE])]
        self.assertEqual(
            service_module._orphan_worker_pids(candidates, own_pids={200}),
            [])

    def test_startup_reap_runs_once_at_first_admission(self):
        service = make_service()
        calls = []
        service._reap_orphaned_workers = lambda: calls.append(1)
        # start() proceeds past the reap into the pack check, which
        # the synthetic image_pack stub cannot answer -- the reap's
        # wiring is what is pinned here, not the pack path.
        with self.assertRaises(AttributeError):
            service.start('generate', {})
        with self.assertRaises(AttributeError):
            service.start('generate', {})
        self.assertEqual(len(calls), 1)

    @unittest.skipUnless(HAVE_PSUTIL, 'psutil is a Studio-side dependency')
    def test_live_decoy_survives_and_orphan_dies(self):
        def spawn():
            return subprocess.Popen(
                [sys.executable, '-c', SLEEPY_CHILD],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
        orphan, decoy = spawn(), spawn()
        self.addCleanup(lambda: orphan.poll() is None and orphan.kill())
        self.addCleanup(lambda: decoy.poll() is None and decoy.kill())
        service = make_service()
        service._reap_orphaned_workers([
            (orphan.pid, ['python', '-c', 'code', 'src', self.MODULE]),
            (decoy.pid, ['python', '-c', 'code', 'src', self.MODULE + '2']),
        ])
        self.assertIsNotNone(orphan.poll())
        self.assertIsNone(decoy.poll())


if __name__ == '__main__':
    unittest.main()
