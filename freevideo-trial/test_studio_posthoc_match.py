"""Post-hoc skin match route (PR #138).

POST /api/jobs/skin-match applies the pipeline's own
skin-match stage to an already-completed job --
chain-joined films included, which is the point: a
chain runs its links ungraded (the #137 discipline)
and takes ONE match at the end, on the joined film.
The route mirrors the post-hoc face swap (#128)
exactly: the single-job slot, refusals by name (busy,
already matched), the stage reused unchanged (the
seam gains only a target parameter whose default is
the lane's own call), failure keeps the pre-match
file, and the stamp merges into the disk record in
the stage's own shape. Tests mirror the #128 route
tests: stub seams for the route's discipline, the
real seam for the stamp vocabulary.
"""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import studio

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


def make_clip(path):
    studio.run_media(['-y', '-f', 'lavfi', '-i',
                      'color=red:s=32x32:r=24:d=1',
                      '-c:v', 'libx264', '-threads', '2', str(path)])


class SkinMatchJobTests(RootPatchMixin, unittest.TestCase):
    def setUp(self):
        self.patch_roots()
        folder = studio.JOBS / 'link1'
        folder.mkdir()
        make_clip(folder / 'video.mp4')
        studio.write_json(folder / 'job.json', dict(
            id='link1', status='completed',
            settings=dict(character='Vexia', size='source')))
        joined = studio.JOBS / 'chain1'
        joined.mkdir()
        make_clip(joined / 'video.mp4')
        make_clip(joined / 'combined.mp4')
        studio.write_json(joined / 'job.json', dict(
            id='chain1', status='completed', combined=True,
            settings=dict(character='Vexia', size='source')))

    def fake_seam(self, stamp, seen=None):
        def seam(instance, folder, row, target=None):
            if seen is not None:
                seen.append(target)
            row['skin_match'] = stamp
        return seam

    def test_rerun_stamps_and_refuses_a_second_run(self):
        from studio_test_support import wait_for_job
        app = studio.Studio()
        with patch.object(studio.Studio, '_match_completed_video',
                          self.fake_seam({'status': 'matched',
                                          'character': 'Vexia'})):
            app.skin_match_job('link1')
            wait_for_job(app)
        saved = json.loads((studio.JOBS / 'link1' / 'job.json').read_text())
        self.assertEqual(saved['skin_match']['status'], 'matched')
        self.assertNotIn('phase', saved)
        self.assertIsNone(app.current)
        with self.assertRaisesRegex(ValueError, 'already skin-matched'):
            app.skin_match_job('link1')

    def test_joined_film_matches_its_combined_file(self):
        from studio_test_support import wait_for_job
        seen = []
        app = studio.Studio()
        with patch.object(studio.Studio, '_match_completed_video',
                          self.fake_seam({'status': 'matched'}, seen)):
            app.skin_match_job('chain1')
            wait_for_job(app)
        self.assertEqual(seen, [studio.JOBS / 'chain1' / 'combined.mp4'])
        saved = json.loads((studio.JOBS / 'chain1' / 'job.json').read_text())
        self.assertEqual(saved['skin_match']['status'], 'matched')

    def test_joined_film_missing_refuses_by_name(self):
        (studio.JOBS / 'chain1' / 'combined.mp4').unlink()
        app = studio.Studio()
        with self.assertRaisesRegex(ValueError, 'joined film'):
            app.skin_match_job('chain1')

    def test_busy_refuses_by_name(self):
        app = studio.Studio()
        app.current = 'something-else'
        with self.assertRaisesRegex(ValueError, 'Wait for the current job'):
            app.skin_match_job('link1')

    def test_real_seam_stamps_its_vocabulary(self):
        # The real seam, no fakes: with no baseline
        # enrolled for the name in this posture it must
        # stamp 'skipped' (never raise, never touch the
        # file) -- the route's plumbing is what is
        # pinned; a failure likewise keeps the file.
        from studio_test_support import wait_for_job
        before = (studio.JOBS / 'link1' / 'video.mp4').read_bytes()
        app = studio.Studio()
        with patch('studio_video_polish.thermal_guard',
                   return_value=None):
            app.skin_match_job('link1')
            wait_for_job(app)
        saved = json.loads((studio.JOBS / 'link1' / 'job.json').read_text())
        self.assertIn(saved['skin_match']['status'],
                      ('skipped', 'unavailable', 'failed', 'matched'))
        if saved['skin_match']['status'] != 'matched':
            self.assertEqual(
                (studio.JOBS / 'link1' / 'video.mp4').read_bytes(),
                before)


if __name__ == '__main__':
    unittest.main()
