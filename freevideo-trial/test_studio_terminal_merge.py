"""PR #96: the terminal-record merge contract.

finish_auto_audit is spawned BEFORE the finish path's terminal
write and merges its verdict into the job record as it stands on
disk. Unguarded, its read-modify-write reverted completed records
to 'running' whenever it straddled the terminal write -- measured
at 19/20 reversions in the fast-auditor posture (a 1ms watcher
recorded ['queued','running','completed','running']; the record
then sat at 'running' forever, audit attached). That is the
queue-hop suites' 'running' != 'completed' CI failure.

The fix serializes the two writers on the Studio lock:
finish_auto_audit re-reads and merges INSIDE the lock, and the
terminal write (Studio._write_terminal_record) preserves an audit
that landed first. These tests gate a writer between its read and
its write with a test-owned event -- the straddle is FORCED, not
timed -- and assert the record ends completed WITH the audit
merged, in both orders.
"""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
for _path in (HERE, HERE / 'FreeVideo'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import studio  # noqa: E402
import studio_auto_audit  # noqa: E402

REAL_WRITE_JSON = studio.write_json


def _app():
    app = studio.Studio.__new__(studio.Studio)
    app.lock = threading.RLock()
    # scoped_method re-enters the workspace scope on every call;
    # the teardown suite's harness learned the same requirement.
    app.directory = HERE
    return app


def _folder(temp, status='running'):
    folder = Path(temp) / 'job'
    folder.mkdir(parents=True)
    row = {'id': 'job-1', 'status': status,
           'settings': {'workspace_id': 'ws'}}
    (folder / 'job.json').write_text(json.dumps(row),
                                     encoding='utf-8')
    return folder


def _disk(folder):
    return json.loads((folder / 'job.json').read_text(
        encoding='utf-8'))


def _terminal_row():
    return {'id': 'job-1', 'status': 'completed',
            'image': 'result.png',
            'settings': {'workspace_id': 'ws'}}


class _Gate:
    """Parks one named thread inside studio.write_json until the
    test releases it; every other call passes through."""

    def __init__(self):
        self.target = None
        self.entered = threading.Event()
        self.release = threading.Event()

    def write_json(self, path, value):
        if threading.current_thread() is self.target:
            self.entered.set()
            if not self.release.wait(timeout=30):
                raise AssertionError('gate never released')
        return REAL_WRITE_JSON(path, value)


class TerminalMergeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.app = _app()
        self.folder = _folder(self.temp.name)
        self.gate = _Gate()
        audit_patch = mock.patch.object(
            studio_auto_audit, 'audit_completed_image',
            lambda row, image, folder=None, root=None:
                row.update(audit={'verdict': 'gated'}))
        audit_patch.start()
        self.addCleanup(audit_patch.stop)
        write_patch = mock.patch.object(
            studio, 'write_json', self.gate.write_json)
        write_patch.start()
        self.addCleanup(write_patch.stop)

    def _audit_thread(self):
        row = _terminal_row()
        return threading.Thread(
            target=self.app.finish_auto_audit,
            args=(self.folder, row, self.folder / 'result.png'))

    def test_audit_straddle_cannot_revert_the_record(self):
        # The measured defect, forced: the audit thread reads the
        # 'running' record and parks inside its write. The
        # terminal write must BLOCK on the lock (not land, not
        # interleave); once the audit's merge is in, the terminal
        # write preserves it and completes the record.
        audit = self._audit_thread()
        self.gate.target = audit
        audit.start()
        self.assertTrue(self.gate.entered.wait(timeout=10))
        finish = threading.Thread(
            target=self.app._write_terminal_record,
            args=(self.folder, _terminal_row()))
        finish.start()
        finish.join(timeout=1.0)
        self.assertTrue(
            finish.is_alive(),
            'terminal write did not serialize behind the audit '
            'merge -- the straddle is open')
        self.assertEqual(_disk(self.folder)['status'], 'running')
        self.gate.release.set()
        audit.join(timeout=10)
        finish.join(timeout=10)
        self.assertFalse(audit.is_alive())
        self.assertFalse(finish.is_alive())
        saved = _disk(self.folder)
        self.assertEqual(saved['status'], 'completed')
        self.assertEqual(saved['audit'], {'verdict': 'gated'})

    def test_terminal_first_audit_merges_into_completed(self):
        # The mirror order: the terminal write parks inside its
        # write (holding the lock); the audit merge must wait,
        # then merge into the completed record it re-reads.
        finish = threading.Thread(
            target=self.app._write_terminal_record,
            args=(self.folder, _terminal_row()))
        self.gate.target = finish
        finish.start()
        self.assertTrue(self.gate.entered.wait(timeout=10))
        audit = self._audit_thread()
        audit.start()
        audit.join(timeout=1.0)
        self.assertTrue(
            audit.is_alive(),
            'audit merge did not serialize behind the terminal '
            'write -- the straddle is open')
        self.assertEqual(_disk(self.folder)['status'], 'running')
        self.gate.release.set()
        finish.join(timeout=10)
        audit.join(timeout=10)
        self.assertFalse(finish.is_alive())
        self.assertFalse(audit.is_alive())
        saved = _disk(self.folder)
        self.assertEqual(saved['status'], 'completed')
        self.assertEqual(saved['audit'], {'verdict': 'gated'})

    def test_plain_order_still_merges(self):
        # The production-normal order, ungated: terminal write,
        # then the audit merge lands on the completed record.
        self.gate.target = None
        self.app._write_terminal_record(self.folder,
                                        _terminal_row())
        audit = self._audit_thread()
        audit.start()
        audit.join(timeout=10)
        self.assertFalse(audit.is_alive())
        saved = _disk(self.folder)
        self.assertEqual(saved['status'], 'completed')
        self.assertEqual(saved['audit'], {'verdict': 'gated'})

    def test_audit_without_terminal_write_keeps_fallback(self):
        # The finish write never landed (worker died): the audit
        # merge still files its verdict against the record as it
        # stands -- the pre-existing fallback behavior, preserved.
        self.gate.target = None
        audit = self._audit_thread()
        audit.start()
        audit.join(timeout=10)
        self.assertFalse(audit.is_alive())
        saved = _disk(self.folder)
        self.assertEqual(saved['audit'], {'verdict': 'gated'})


if __name__ == '__main__':
    unittest.main()
