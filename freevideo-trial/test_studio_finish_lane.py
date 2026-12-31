"""Parallel finish lane (PR #130).

Generation settles its generation: the finish paths stamp
a completed video row 'finishing' and hand it to the
Studio's finish lane; the queue frees the dispatch slot
while the lane drains polish -> swap -> skin match FIFO.
These tests pin: the handoff frees the generation slot
while a stage is still running (the acceptance shape --
segment 2 can start while segment 1 finishes); stage
order, timestamps, and the terminal settle; admission
(polish waits for the card, swap waits for VRAM headroom,
bounded); cancel between stages; boot recovery's
skip-success rule; and the queue-side mirrors (finishing
frees dispatch, terminal mirror at finish-settle,
continuation holds for a finishing parent, cancel writes
the flag the lane reads).
"""
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import studio
import studio_queue
from studio_queue import JobQueue
from workspace_store import WorkspaceStore, atomic

if not hasattr(subprocess, 'CREATE_NO_WINDOW'):
    subprocess.CREATE_NO_WINDOW = 0


class RootPatchMixin:
    def patch_roots(self):
        self.temp = tempfile.TemporaryDirectory(dir=studio.ROOT / 'tmp')
        self.root = Path(self.temp.name)
        self.patches = [
            patch.object(studio, 'UPLOADS', self.root / 'uploads'),
            patch.object(studio, 'JOBS', self.root / 'jobs'),
            patch.object(studio, 'IMAGE_JOBS', self.root / 'image-jobs'),
            patch.object(studio, 'VOICE_DATA', self.root / 'voices')]
        import shutil
        if not Path(studio.FFMPEG).exists() and shutil.which('ffmpeg'):
            self.patches.append(
                patch.object(studio, 'FFMPEG', shutil.which('ffmpeg')))
        for p in self.patches:
            p.start()
        studio.UPLOADS.mkdir()
        studio.JOBS.mkdir()
        self.addCleanup(self._unpatch)

    def _unpatch(self):
        for p in self.patches:
            p.stop()
        self.temp.cleanup()


def stamp_seam(order, name, stamp):
    def seam(instance, folder, row):
        order.append(name)
        row[stamp[0]] = {'status': stamp[1]}
    return seam


class LaneTests(RootPatchMixin, unittest.TestCase):
    def setUp(self):
        self.patch_roots()
        self.order = []
        self.patches += [
            patch.object(studio.Studio, '_polish_completed_video',
                         stamp_seam(self.order, 'polish',
                                    ('polish', 'polished'))),
            patch.object(studio.Studio, '_swap_completed_video',
                         stamp_seam(self.order, 'swap',
                                    ('face_swap', 'swapped'))),
            patch.object(studio.Studio, '_match_completed_video',
                         stamp_seam(self.order, 'match',
                                    ('skin_match', 'matched'))),
            patch('studio_media.attach_media', lambda row, folder: None)]
        for p in self.patches[4:]:
            p.start()

    def make_job(self, job_id='seg1', **row_extra):
        folder = studio.JOBS / job_id
        folder.mkdir()
        (folder / 'video.mp4').write_bytes(b'video')
        row = dict(id=job_id, status='finishing',
                   started=time.time() - 5, elapsed_base=0,
                   finish={'queued_at': time.time(), 'stages': {}},
                   settings={}, **row_extra)
        studio.write_json(folder / 'job.json', row)
        return folder, row

    def test_lane_drains_in_order_and_settles(self):
        from studio_test_support import wait_for_job
        app = studio.Studio()
        folder, row = self.make_job()
        app.finish_lane.submit(folder, row)
        wait_for_job(app)
        self.assertEqual(self.order, ['polish', 'swap', 'match'])
        saved = json.loads((folder / 'job.json').read_text())
        self.assertEqual(saved['status'], 'completed')
        stages = saved['finish']['stages']
        for name in ('polish', 'swap', 'match'):
            self.assertLessEqual(stages[name]['started_at'],
                                 stages[name]['finished_at'])
        self.assertIn('completed_at', saved['finish'])

    def test_handoff_frees_the_slot_while_a_stage_runs(self):
        # The acceptance shape: finish() returns with the
        # generation slot free and the row 'finishing' WHILE
        # a finish stage is still blocked -- segment 2's
        # generation can start during segment 1's tail.
        from studio_test_support import wait_for_job
        release = threading.Event()
        entered = threading.Event()

        def blocking_swap(instance, folder, row):
            entered.set()
            release.wait(10)
            row['face_swap'] = {'status': 'swapped'}

        with patch.object(studio.Studio, '_swap_completed_video',
                          blocking_swap):
            app = studio.Studio()
            folder = studio.JOBS / 'seg1'
            folder.mkdir()
            (folder / 'video.mp4').write_bytes(b'video')
            studio.write_json(folder / 'job.json',
                              dict(id='seg1', status='running'))
            row = dict(id='seg1', started=time.time(),
                       elapsed_base=0, settings={})
            process = Mock()
            process.wait = Mock(return_value=0)
            app.current = 'seg1'
            app.finish(folder, row, process)
            self.assertTrue(entered.wait(10))
            self.assertIsNone(app.current)
            saved = json.loads((folder / 'job.json').read_text())
            self.assertEqual(saved['status'], 'finishing')
            release.set()
            wait_for_job(app)
        saved = json.loads((folder / 'job.json').read_text())
        self.assertEqual(saved['status'], 'completed')

    def test_cancel_between_stages_settles_cancelled(self):
        from studio_test_support import wait_for_job

        def polish_then_cancel(instance, folder, row):
            self.order.append('polish')
            row['polish'] = {'status': 'polished'}
            current = studio.read_json(folder / 'job.json')
            current['finish_cancel'] = True
            studio.write_json(folder / 'job.json', current)

        with patch.object(studio.Studio, '_polish_completed_video',
                          polish_then_cancel):
            app = studio.Studio()
            folder, row = self.make_job()
            app.finish_lane.submit(folder, row)
            wait_for_job(app)
        self.assertEqual(self.order, ['polish'])
        saved = json.loads((folder / 'job.json').read_text())
        self.assertEqual(saved['status'], 'cancelled')

    def test_resume_skips_successful_stages(self):
        from studio_test_support import wait_for_job
        app = studio.Studio()
        folder, row = self.make_job(polish={'status': 'polished'})
        self.assertTrue(app.resume_finishing('seg1'))
        wait_for_job(app)
        self.assertEqual(self.order, ['swap', 'match'])
        saved = json.loads((folder / 'job.json').read_text())
        self.assertEqual(saved['status'], 'completed')
        self.assertEqual(saved['finish']['stages']['polish'],
                         {'skipped': 'already polished'})
        self.assertFalse(app.resume_finishing('seg1'))

    def test_swap_admission_waits_for_vram_headroom(self):
        probes = []

        def fake_free():
            probes.append(1)
            return 100 if len(probes) < 3 else 8000

        app = studio.Studio()
        app.current = 'a-generation'  # slot held: only the VRAM rule can admit
        with patch.object(studio, 'free_vram_mib', fake_free), \
                patch.object(studio, 'FINISH_POLL_S', 0.01):
            app._finish_admission('swap')
        self.assertGreaterEqual(len(probes), 3)

    def test_admission_bails_on_finish_cancel(self):
        # A cancelled job must not sit in a long admission
        # wait holding the FIFO lane hostage.
        app = studio.Studio()
        folder, _row = self.make_job()
        studio.write_json(folder / 'job.json',
                          dict(id='seg1', status='finishing',
                               finish_cancel=True))
        with patch.object(studio, 'free_vram_mib', lambda: 100), \
                patch.object(studio, 'FINISH_POLL_S', 0.01):
            self.assertFalse(app._finish_admission('swap', folder))

    def test_swap_admission_uses_a_free_slot(self):
        # Between generations the slot is free: admit on
        # that alone, without waiting for the driver's
        # memory release to show up in the probe.
        probes = []

        def fake_free():
            probes.append(1)
            return 100

        app = studio.Studio()
        with patch.object(studio, 'free_vram_mib', fake_free), \
                patch.object(studio, 'FINISH_POLL_S', 0.01):
            self.assertTrue(app._finish_admission('swap'))
        self.assertEqual(len(probes), 1)

    def test_polish_admission_waits_for_the_card(self):
        app = studio.Studio()
        app.current = 'a-generation'
        done = threading.Event()

        def admit():
            app._finish_admission('polish')
            done.set()

        with patch.object(studio, 'FINISH_POLL_S', 0.01):
            thread = threading.Thread(target=admit)
            thread.start()
            time.sleep(0.1)
            self.assertFalse(done.is_set())
            app.current = None
            self.assertTrue(done.wait(5))
            thread.join(5)


class QueueLaneTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name))
        self.w = self.store.create('Lane queue test')['id']
        self.launched = []
        self.hub = SimpleNamespace(
            store=self.store, gate=threading.RLock(), reserved=False,
            instances={}, busy=lambda **kw: False)

        def start(engine, value):
            self.launched.append(value['_queued_id'])
            row = next(j for j in self.queue.doc['jobs']
                       if j['id'] == value['_queued_id'])
            atomic(self.queue.file(row),
                   dict(id=row['id'], status='completed',
                        settings=value))

        st = SimpleNamespace(
            chat=SimpleNamespace(stop=lambda: None),
            start=lambda v: start('video', v),
            start_image=lambda v: start('image', v),
            voice=SimpleNamespace(start=lambda v: start('voice', v),
                                  cancel=lambda: None),
            cancel=lambda: None, cancel_image=lambda: None,
            image_service=None,
            resume_finishing=lambda row_id: False)
        self.hub.studio = lambda w: st
        self.queue = JobQueue(self.hub)
        self.queue.available_gpu = lambda row: True

    def submit(self, **settings):
        value = dict(owner='user', prompt='clip', **settings)
        return self.queue.enqueue(self.w, 'video', value)

    def set_file(self, row, **fields):
        current = {}
        path = self.queue.file(row)
        if path.exists():
            current = json.loads(path.read_text())
        current.update(id=row['id'], settings=row['settings'], **fields)
        atomic(path, current)

    def test_finishing_mirror_frees_dispatch(self):
        a = self.submit()
        b = self.submit()
        row_a = next(j for j in self.queue.doc['jobs'] if j['id'] == a['id'])
        row_a['status'] = 'running'
        self.set_file(row_a, status='running')
        self.queue.save()
        self.set_file(row_a, status='finishing',
                      phase='Finishing · face swap (identity rescue)')
        self.queue.tick()
        row_a = next(j for j in self.queue.doc['jobs'] if j['id'] == a['id'])
        self.assertEqual(row_a['status'], 'finishing')
        self.queue.tick()
        self.assertIn(b['id'], self.launched)

    def test_finishing_terminal_mirror_settles(self):
        a = self.submit()
        row_a = next(j for j in self.queue.doc['jobs'] if j['id'] == a['id'])
        row_a['status'] = 'finishing'
        self.set_file(row_a, status='finishing')
        self.queue.save()
        self.set_file(row_a, status='completed', elapsed=42)
        self.queue.tick()
        row_a = next(j for j in self.queue.doc['jobs'] if j['id'] == a['id'])
        self.assertEqual(row_a['status'], 'completed')
        self.assertEqual(row_a['elapsed'], 42)

    def test_continuation_holds_for_a_finishing_parent(self):
        parent_folder = (self.store.folder(self.w) / 'jobs' / 'parent1')
        parent_folder.mkdir(parents=True)
        atomic(parent_folder / 'job.json',
               dict(id='parent1', status='finishing', settings={}))
        child = self.submit(continue_from='parent1')
        self.queue.tick()
        self.assertNotIn(child['id'], self.launched)
        row = next(j for j in self.queue.doc['jobs']
                   if j['id'] == child['id'])
        self.assertEqual(row['phase'],
                         'Waiting for the previous segment to finish')
        atomic(parent_folder / 'job.json',
               dict(id='parent1', status='completed', settings={}))
        self.queue.tick()
        self.assertIn(child['id'], self.launched)

    def test_finishing_row_with_a_vanished_record_settles(self):
        a = self.submit()
        row_a = next(j for j in self.queue.doc['jobs'] if j['id'] == a['id'])
        row_a['status'] = 'finishing'
        self.queue.save()
        self.queue.file(row_a).unlink(missing_ok=True)
        self.queue.tick()
        row_a = next(j for j in self.queue.doc['jobs'] if j['id'] == a['id'])
        self.assertEqual(row_a['status'], 'interrupted')

    def test_cancel_finishing_writes_the_flag(self):
        a = self.submit()
        row_a = next(j for j in self.queue.doc['jobs'] if j['id'] == a['id'])
        row_a['status'] = 'finishing'
        self.set_file(row_a, status='finishing')
        self.queue.save()
        self.queue.action({'action': 'cancel', 'id': a['id']})
        saved = json.loads(self.queue.file(row_a).read_text())
        self.assertTrue(saved['finish_cancel'])


if __name__ == '__main__':
    unittest.main()
