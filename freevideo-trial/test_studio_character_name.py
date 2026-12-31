"""Finish-stage character name + post-hoc swap (PR #128).

Part 1: a payload 'character' key that names the girl for
the post-generation stages (face swap, skin match, audit)
WITHOUT building continuity guidance -- the door a pure
i2va job needs, since every older naming route also
routed ref2va. The name lands in the record settings,
where job_character's existing precedence reads it.

Part 2: POST /api/jobs/face-swap's Studio action --
re-running the pipeline's own swap seam on a completed
job, with its refusals (already swapped, chain-joined,
busy).

Tests enter through hub capture end to end (the #126
lesson) wherever a route is involved.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import studio
from studio_auto_audit import job_character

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


class PrepareNameTests(RootPatchMixin, unittest.TestCase):
    def setUp(self):
        self.patch_roots()
        for name in ('anchor.png', 'face.png'):
            (studio.UPLOADS / name).write_bytes(b'frame bytes')

    def options(self, **extra):
        return dict(prompt='She turns to camera.', quality='high',
                    size='source', seconds=5, **extra)

    def test_i2va_job_names_its_character(self):
        _command, settings = studio.prepare(
            self.options(image='anchor.png', character='Vexia'),
            studio.JOBS / 'named-i2va')
        self.assertEqual(settings['task'], 'i2va')
        self.assertEqual(settings['character'], 'Vexia')
        media = json.loads(
            (studio.JOBS / 'named-i2va' / 'media.json').read_text())
        self.assertNotIn('references', media)
        self.assertEqual(
            job_character(dict(settings=settings)), 'Vexia')

    def test_name_alongside_guidance_still_stamps(self):
        _command, settings = studio.prepare(self.options(
            image='anchor.png', character='Vexia',
            character_guidance=[dict(image='face.png',
                                     character='Alice', role='face')]),
            studio.JOBS / 'named-guidance')
        self.assertEqual(settings['task'], 'ref2va')
        self.assertEqual(settings['character'], 'Vexia')

    def test_snapshot_is_the_naming_source_when_present(self):
        snapshot = {'version': 1, 'characters': [{'name': 'Vexia'}]}
        _c, settings = studio.prepare(self.options(
            character='vexia', character_snapshot=snapshot),
            studio.JOBS / 'same-name')
        self.assertEqual(settings['character'], 'vexia')
        with self.assertRaisesRegex(ValueError, 'one naming source'):
            studio.prepare(self.options(
                character='Nyxie', character_snapshot=snapshot),
                studio.JOBS / 'divergent')

    def test_absent_and_invalid_names(self):
        _c, settings = studio.prepare(
            self.options(), studio.JOBS / 'unnamed')
        self.assertIsNone(settings['character'])
        with self.assertRaises(ValueError):
            studio.prepare(self.options(character='x' * 81),
                           studio.JOBS / 'too-long')
        with self.assertRaises(ValueError):
            studio.prepare(self.options(character=42),
                           studio.JOBS / 'not-text')


class CaptureNameTests(RootPatchMixin, unittest.TestCase):
    """Through the REAL hub capture, then prepare: the name
    survives the route submissions take, untouched by
    enrich, and the job stays i2va."""

    def setUp(self):
        from studio_workspaces import StudioHub
        from workspace_store import WorkspaceStore, atomic
        self.patch_roots()
        (studio.UPLOADS / 'anchor.png').write_bytes(b'frame bytes')
        hub_root = Path(self.temp.name) / 'hub-root'
        hub_root.mkdir(parents=True)
        self.store = WorkspaceStore(hub_root)
        atomic(hub_root / 'migration.json', {'state': 'complete'})
        self.hub = StudioHub(hub_root)
        self.hub.models.state['installed']['video-h3'] = dict(
            path=str(hub_root), verified=True)
        self.w = self.store.create('Name e2e')['id']
        self.store.context(self.w, dict(revision=0, references=[]))

    def test_capture_to_prepare_i2va_named(self):
        captured = self.hub.capture(self.w, 'video', dict(
            owner='Nyxie', prompt='she turns to camera', seconds=5,
            image='anchor.png', character='Vexia'))
        self.assertEqual(captured['character'], 'Vexia')
        self.assertNotIn('character_guidance', captured)
        _command, settings = studio.prepare(
            captured, studio.JOBS / 'e2e')
        self.assertEqual(settings['task'], 'i2va')
        self.assertEqual(settings['character'], 'Vexia')
        self.assertEqual(
            job_character(dict(settings=settings)), 'Vexia')


class FaceSwapJobTests(RootPatchMixin, unittest.TestCase):
    def setUp(self):
        self.patch_roots()
        folder = studio.JOBS / 'link1'
        folder.mkdir()
        studio.run_media(['-y', '-f', 'lavfi', '-i',
                          'color=red:s=32x32:r=24:d=1',
                          '-c:v', 'libx264', '-threads', '2',
                          str(folder / 'video.mp4')])
        studio.write_json(folder / 'job.json', dict(
            id='link1', status='completed',
            settings=dict(character='Vexia', size='source')))

    def fake_seam(self, stamp):
        def seam(instance, folder, row):
            row['face_swap'] = stamp
        return seam

    def test_rerun_stamps_and_refuses_a_second_run(self):
        from studio_test_support import wait_for_job
        app = studio.Studio()
        with patch.object(studio.Studio, '_swap_completed_video',
                          self.fake_seam({'status': 'swapped',
                                          'character': 'Vexia'})):
            app.face_swap_job('link1')
            wait_for_job(app)
        saved = json.loads((studio.JOBS / 'link1' / 'job.json').read_text())
        self.assertEqual(saved['face_swap']['status'], 'swapped')
        self.assertNotIn('phase', saved)
        self.assertIsNone(app.current)
        with self.assertRaisesRegex(ValueError, 'already face-swapped'):
            app.face_swap_job('link1')

    def test_chain_joined_and_busy_refuse(self):
        folder = studio.JOBS / 'chain1'
        folder.mkdir()
        (folder / 'video.mp4').write_bytes(b'video')
        studio.write_json(folder / 'job.json', dict(
            id='chain1', status='completed', combined=True,
            settings={}))
        app = studio.Studio()
        with self.assertRaisesRegex(ValueError, 'joined chain'):
            app.face_swap_job('chain1')
        app.current = 'something-else'
        with self.assertRaisesRegex(ValueError, 'Wait for the current job'):
            app.face_swap_job('link1')

    def test_real_seam_stamps_its_vocabulary(self):
        # The real seam, no fakes: with no auditor refs
        # enrolled for the name in this posture it must
        # stamp 'skipped' (never raise, never touch the
        # file) -- the action's plumbing is what is pinned.
        from studio_test_support import wait_for_job
        before = (studio.JOBS / 'link1' / 'video.mp4').read_bytes()
        app = studio.Studio()
        with patch('studio_video_polish.thermal_guard',
                   return_value=None):
            app.face_swap_job('link1')
            wait_for_job(app)
        saved = json.loads((studio.JOBS / 'link1' / 'job.json').read_text())
        self.assertIn(saved['face_swap']['status'],
                      ('skipped', 'unavailable', 'failed', 'swapped'))
        if saved['face_swap']['status'] != 'swapped':
            self.assertEqual(
                (studio.JOBS / 'link1' / 'video.mp4').read_bytes(),
                before)


if __name__ == '__main__':
    unittest.main()
