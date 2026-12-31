"""FL2VA seam-bridge tests (PR #127).

The engine's media contract has always carried 'first'
and 'last' keyframes (task_for infers fl2va); no Studio
payload could name a last frame, so nothing could submit
a first+last-frame job. prepare() gains the 'last_image'
slot. These tests pin the produced media against the
REAL engine contract (media_request.read + task_for) and
enter through hub capture end to end -- the #126 lesson:
a bridge that capture strips is not a bridge.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import studio

# The Studio's media helpers pass CREATE_NO_WINDOW to
# subprocess (the production host is Windows; CI is
# Windows). On a POSIX dev box the constant does not
# exist and every media call errors before it starts --
# shim it so these tests exercise the join logic in both
# postures. Inert where the constant exists.
if not hasattr(subprocess, 'CREATE_NO_WINDOW'):
    subprocess.CREATE_NO_WINDOW = 0

sys.path.insert(0, str(Path(__file__).parent / 'FreeVideo'))
from freevideo_engine import media_request  # noqa: E402


class PrepareFl2vaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=studio.ROOT / 'tmp')
        self.root = Path(self.temp.name)
        self.patches = [
            patch.object(studio, 'UPLOADS', self.root / 'uploads'),
            patch.object(studio, 'JOBS', self.root / 'jobs'),
            patch.object(studio, 'IMAGE_JOBS', self.root / 'image-jobs'),
            patch.object(studio, 'VOICE_DATA', self.root / 'voices')]
        for p in self.patches:
            p.start()
        studio.UPLOADS.mkdir()
        studio.JOBS.mkdir()
        for name in ('first.png', 'last.png', 'face.png', 'motion.mp4'):
            (studio.UPLOADS / name).write_bytes(b'frame bytes')

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.temp.cleanup()

    def options(self, **extra):
        return dict(prompt='She crosses the room.', quality='high',
                    size='source', seconds=3, **extra)

    def engine_task(self, folder):
        media = media_request.read(folder / 'media.json')
        return media_request.task_for(media), media

    def test_first_and_last_make_fl2va(self):
        command, settings = studio.prepare(
            self.options(image='first.png', last_image='last.png'),
            studio.JOBS / 'bridge')
        self.assertEqual(settings['task'], 'fl2va')
        self.assertEqual(settings['last_image'], 'last.png')
        self.assertIn('--task', command)
        self.assertEqual(command[command.index('--task') + 1], 'fl2va')
        self.assertIn('--media', command)
        task, media = self.engine_task(studio.JOBS / 'bridge')
        self.assertEqual(task, 'fl2va')
        self.assertIn('first', media)
        self.assertIn('last', media)

    def test_last_alone_makes_l2va(self):
        _command, settings = studio.prepare(
            self.options(last_image='last.png'), studio.JOBS / 'lastonly')
        self.assertEqual(settings['task'], 'l2va')
        task, media = self.engine_task(studio.JOBS / 'lastonly')
        self.assertEqual(task, 'l2va')
        self.assertNotIn('first', media)

    def test_existing_tasks_unchanged(self):
        _c, settings = studio.prepare(
            self.options(image='first.png'), studio.JOBS / 'plain-i')
        self.assertEqual(settings['task'], 'i2va')
        _c, settings = studio.prepare(
            self.options(), studio.JOBS / 'plain-t')
        self.assertEqual(settings['task'], 't2va')
        self.assertIsNone(settings['last_image'])

    def test_keyframe_and_reference_layouts_refuse_by_name(self):
        with self.assertRaisesRegex(ValueError, 'cannot be combined'):
            studio.prepare(self.options(
                image='first.png', last_image='last.png',
                character_guidance=[dict(image='face.png',
                                         character='Alice')]),
                studio.JOBS / 'mix-guidance')
        with self.assertRaisesRegex(ValueError, 'cannot be combined'):
            studio.prepare(self.options(
                last_image='last.png', video='motion.mp4'),
                studio.JOBS / 'mix-video')
        with self.assertRaisesRegex(ValueError, 'cannot be combined'):
            studio.prepare(self.options(
                image='first.png', last_image='last.png',
                identity_image='face.png', identity_mode=True),
                studio.JOBS / 'mix-identity')

    def test_continuation_refuses_a_last_frame(self):
        job = studio.JOBS / ('a' * 32)
        job.mkdir(parents=True)
        (job / 'job.json').write_text(json.dumps(dict(
            status='completed',
            settings=dict(size='source', audio_mode='silent'))))
        (job / 'video.mp4').write_bytes(b'video')
        with self.assertRaisesRegex(ValueError, 'continuation'):
            studio.prepare(self.options(
                continue_from='a' * 32, last_image='last.png'),
                studio.JOBS / 'continued')


class CaptureFl2vaTests(unittest.TestCase):
    """Through the REAL hub capture, then prepare: the
    payload slot survives the route submissions take."""

    def setUp(self):
        from studio_workspaces import StudioHub
        from workspace_store import WorkspaceStore, atomic
        self.temp = tempfile.TemporaryDirectory(dir=studio.ROOT / 'tmp')
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name) / 'hub-root'
        root.mkdir(parents=True)
        self.store = WorkspaceStore(root)
        atomic(root / 'migration.json', {'state': 'complete'})
        self.hub = StudioHub(root)
        self.hub.models.state['installed']['video-h3'] = dict(
            path=str(root), verified=True)
        self.w = self.store.create('Fl2va e2e')['id']
        self.store.context(self.w, dict(revision=0, references=[]))
        self.patches = [
            patch.object(studio, 'UPLOADS', Path(self.temp.name) / 'uploads'),
            patch.object(studio, 'JOBS', Path(self.temp.name) / 'jobs'),
            patch.object(studio, 'IMAGE_JOBS',
                         Path(self.temp.name) / 'image-jobs'),
            patch.object(studio, 'VOICE_DATA',
                         Path(self.temp.name) / 'voices')]
        for p in self.patches:
            p.start()
        self.addCleanup(self._stop_patches)
        studio.UPLOADS.mkdir(parents=True)
        studio.JOBS.mkdir(parents=True)
        for name in ('seg-a-last.png', 'seg-b-first.png'):
            (studio.UPLOADS / name).write_bytes(b'frame bytes')

    def _stop_patches(self):
        for p in self.patches:
            p.stop()

    def test_capture_to_prepare_fl2va(self):
        captured = self.hub.capture(self.w, 'video', dict(
            owner='Nyxie', prompt='bridge the seam', seconds=3,
            image='seg-a-last.png', last_image='seg-b-first.png'))
        self.assertEqual(captured['last_image'], 'seg-b-first.png')
        command, settings = studio.prepare(
            captured, studio.JOBS / 'bridge-e2e')
        self.assertEqual(settings['task'], 'fl2va')
        self.assertEqual(command[command.index('--task') + 1], 'fl2va')
        media = media_request.read(studio.JOBS / 'bridge-e2e' / 'media.json')
        self.assertEqual(media_request.task_for(media), 'fl2va')


class AttachBridgeTests(unittest.TestCase):
    """The join-side bridge (PR #127 amendment): /api/join
    with bridge_seams generates one FL2VA job per seam
    through the caller's submitter, splices the delivered
    bridges in, and falls back to the plain cut -- never a
    lost join -- when a bridge fails."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=studio.ROOT / 'tmp')
        self.root = Path(self.temp.name)
        self.patches = [
            patch.object(studio, 'UPLOADS', self.root / 'uploads'),
            patch.object(studio, 'JOBS', self.root / 'jobs'),
            patch.object(studio, 'IMAGE_JOBS', self.root / 'image-jobs'),
            patch.object(studio, 'VOICE_DATA', self.root / 'voices')]
        # Where the bundled ffmpeg is not installed (a dev
        # checkout), fall back to the system ffmpeg so the
        # join logic still executes; where it exists (the
        # production host, CI) nothing is patched.
        import shutil
        if not Path(studio.FFMPEG).exists() and shutil.which('ffmpeg'):
            self.patches.append(
                patch.object(studio, 'FFMPEG', shutil.which('ffmpeg')))
        for p in self.patches:
            p.start()
        studio.UPLOADS.mkdir()
        studio.JOBS.mkdir()
        self.addCleanup(self._teardown)
        for name, color, settings in (
                ('seg-a', 'red', dict(prompt='A leaves the room.',
                                      size='source')),
                ('seg-b', 'blue', dict(
                    prompt='Vexia crosses the room.', size='source',
                    audio_mode='generated', lora='hmnsfw-v4-h3',
                    lora_scale=0.7,
                    character_snapshot={'version': 1, 'characters': [
                        {'name': 'Vexia'}]}))):
            folder = studio.JOBS / name
            folder.mkdir()
            studio.run_media(['-y', '-f', 'lavfi', '-i',
                              f'color={color}:s=32x32:r=24:d=1',
                              '-c:v', 'libx264', '-threads', '2',
                              str(folder / 'video.mp4')])
            studio.write_json(folder / 'job.json', dict(
                status='completed', settings=settings))
        self.submitted = []

    def _teardown(self):
        for p in self.patches:
            p.stop()
        self.temp.cleanup()

    def fake_submitter(self, terminal='completed'):
        def submit(options):
            self.submitted.append(options)
            bridge_id = 'bridge-%d' % len(self.submitted)
            folder = studio.JOBS / bridge_id
            folder.mkdir()
            if terminal == 'completed':
                studio.run_media(['-y', '-f', 'lavfi', '-i',
                                  'color=green:s=32x32:r=24:d=1',
                                  '-c:v', 'libx264', '-threads', '2',
                                  str(folder / 'video.mp4')])
            studio.write_json(folder / 'job.json', dict(
                status=terminal, settings={}))
            return {'id': bridge_id}
        return submit

    def attach_and_wait(self, options, submitter):
        from studio_test_support import wait_for_job
        app = studio.Studio()
        row = app.attach(options, bridge_submitter=submitter)
        wait_for_job(app)
        return json.loads(
            (studio.JOBS / row['id'] / 'job.json').read_text())

    def clips(self):
        return [{'kind': 'job', 'id': 'seg-a'},
                {'kind': 'job', 'id': 'seg-b'}]

    def test_bridged_join_splices_the_bridge(self):
        saved = self.attach_and_wait(
            dict(clips=self.clips(), bridge_seams=True, owner='Nyxie'),
            self.fake_submitter())
        self.assertEqual(saved['status'], 'completed',
                         saved.get('message'))
        self.assertEqual(saved['seam_bridges'][0]['status'], 'bridged')
        self.assertAlmostEqual(saved['settings']['seconds'], 3,
                               delta=.35)
        options = self.submitted[0]
        self.assertEqual(options['owner'], 'Nyxie')
        self.assertEqual(options['prompt'], 'Vexia crosses the room.')
        self.assertEqual(options['lora'], 'hmnsfw-v4-h3')
        self.assertEqual(options['lora_scale'], 0.7)
        self.assertEqual(options['seconds'], 3)
        self.assertTrue(options['image'].endswith('-a.png'))
        self.assertTrue(options['last_image'].endswith('-b.png'))
        self.assertEqual(
            options['character_snapshot']['characters'][0]['name'],
            'Vexia')

    def test_failed_bridge_falls_back_to_the_cut(self):
        saved = self.attach_and_wait(
            dict(clips=self.clips(), bridge_seams=True, owner='Nyxie'),
            self.fake_submitter(terminal='failed'))
        self.assertEqual(saved['status'], 'completed',
                         saved.get('message'))
        self.assertEqual(saved['seam_bridges'][0]['status'], 'fallback')
        self.assertAlmostEqual(saved['settings']['seconds'], 2,
                               delta=.35)

    def test_bridging_requires_an_owner(self):
        app = studio.Studio()
        with self.assertRaisesRegex(ValueError, 'must name an owner'):
            app.attach(dict(clips=self.clips(), bridge_seams=True),
                       bridge_submitter=self.fake_submitter())
        self.assertEqual(self.submitted, [])

    def test_bridging_requires_the_queue_route(self):
        app = studio.Studio()
        with self.assertRaisesRegex(ValueError, 'not available'):
            app.attach(dict(clips=self.clips(), bridge_seams=True,
                            owner='Nyxie'))

    def test_plain_join_is_unchanged(self):
        saved = self.attach_and_wait(dict(clips=self.clips()), None)
        self.assertEqual(saved['status'], 'completed',
                         saved.get('message'))
        self.assertNotIn('seam_bridges', saved)
        self.assertAlmostEqual(saved['settings']['seconds'], 2,
                               delta=.35)


if __name__ == '__main__':
    unittest.main()
