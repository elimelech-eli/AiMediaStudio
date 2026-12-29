"""Owner attribution (Eli's order, 2026-12-29): a job without
an owner does not launch.

Origin: three jobs completed on the Studio on 2026-12-28
(20:32, 22:34, 00:33) with owner absent from every record --
nobody could say whose they were. Eli's words: "make it
impossible to launch a job without an owner. If I'm manually
doing it (via space, or UI) say 'user', otherwise it should
have the name of the girl who kicked it off."

Design under test: the refusal lives in JobQueue.enqueue --
the single capture point every submission (Space, UI, API,
scripts) funnels through, and the point every retry re-enters
carrying its stored settings, so a retry inherits its parent
row's owner by construction. The server never invents an
owner; the value recorded is the submitter's own statement,
stripped. Training submissions keep the owner through
validate_params' fresh dict. No backfill: historical rows
keep their blank (nothing here rewrites them).
"""
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from studio_queue import JobQueue
from studio_workspaces import WorkspaceStore


class OwnerEnforcementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name) / 'root')
        self.w = self.store.create('Owner test')['id']
        fake_studio = SimpleNamespace(
            chat=SimpleNamespace(stop=lambda: None),
            start=lambda settings: None,
            start_image=lambda settings: None,
            voice=SimpleNamespace(start=lambda settings: None),
            cancel=lambda: None, cancel_image=lambda: None,
            image_service=None)
        hub = SimpleNamespace(store=self.store, gate=threading.RLock(),
                              reserved=False, instances={},
                              busy=lambda **kw: False,
                              studio=lambda w: fake_studio)
        self.queue = JobQueue(hub)

    def test_ownerless_refuses_by_name(self):
        with self.assertRaises(ValueError) as caught:
            self.queue.enqueue(self.w, 'video', dict(prompt='a clip'))
        self.assertIn('Jobs require an owner', str(caught.exception))
        self.assertEqual(self.queue.doc['jobs'], [])

    def test_empty_and_nonsense_owners_refuse(self):
        for bad in ('', '   ', 7, None, ['Nyxie']):
            with self.assertRaises(ValueError):
                self.queue.enqueue(self.w, 'video',
                                   dict(prompt='a clip', owner=bad))
        self.assertEqual(self.queue.doc['jobs'], [])

    def _rows(self):
        return self.queue.doc['jobs']

    def test_user_and_girl_owners_launch_and_are_recorded(self):
        for owner in ('user', 'Nyxie'):
            self.queue.enqueue(self.w, 'video',
                               dict(prompt='a clip', owner=owner))
        self.assertEqual([r['settings']['owner'] for r in self._rows()],
                         ['user', 'Nyxie'])

    def test_owner_is_recorded_stripped(self):
        self.queue.enqueue(self.w, 'video',
                           dict(prompt='a clip', owner='  Maya  '))
        self.assertEqual(self._rows()[0]['settings']['owner'], 'Maya')

    def test_training_owner_rides_through_validation(self):
        self.queue.enqueue(self.w, 'training', dict(
            dataset='some-dataset', trigger='tokword', owner='Maya'))
        row = self._rows()[0]
        self.assertEqual(row['settings']['owner'], 'Maya')
        self.assertEqual(row['settings']['dataset'], 'some-dataset')

    def test_retry_reentry_inherits_the_owner(self):
        # The queue's retry action re-enters enqueue with the
        # stored row settings (studio_queue's action handler);
        # a post-order row's settings carry its owner, so the
        # retry launches under the same name by construction.
        self.queue.enqueue(self.w, 'video',
                           dict(prompt='a clip', owner='Vexia'))
        stored = dict(self._rows()[0]['settings'])
        self.queue.enqueue(self.w, 'video', stored)
        self.assertEqual(self._rows()[1]['settings']['owner'], 'Vexia')


if __name__ == '__main__':
    unittest.main()
