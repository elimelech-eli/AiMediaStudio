"""Chain anchor: the pre-match last frame (PR #137).

continue_from used to extract the next segment's
anchor from the parent's FINISHED file -- post skin
match -- so every chain link was generated from an
already palette-graded frame and graded again;
saturation stacked link over link. The finish lane
now snapshots the working file's last frame just
BEFORE the match stage runs (post-polish, post-swap,
whatever toggles ran) as the job's chain anchor, and
prepare() sources a continuation from the parent's
anchor when it carries one, falling back to the
finished file exactly as before when it doesn't.
Tests enter through the real seams: the lane itself
(real ffmpeg extraction, stub stage seams that change
the file at match time) and prepare() against real
parent job folders.
"""
import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import studio

if not hasattr(subprocess, 'CREATE_NO_WINDOW'):
    subprocess.CREATE_NO_WINDOW = 0


def make_clip(path, color):
    subprocess.run(
        [str(studio.FFMPEG), '-y', '-hide_banner', '-loglevel', 'error',
         '-f', 'lavfi', '-i',
         'color=c=%s:s=64x64:r=24:d=0.34' % color,
         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path)],
        check=True, capture_output=True, timeout=60)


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


class LaneAnchorTests(RootPatchMixin, unittest.TestCase):
    def setUp(self):
        self.patch_roots()
        self.order = []
        self.anchor_seen_at_match = []
        blue = self.root / 'blue.mp4'
        red = self.root / 'red.mp4'
        make_clip(blue, 'blue')
        make_clip(red, 'red')
        self.blue_bytes = blue.read_bytes()
        self.red_bytes = red.read_bytes()

        def match_seam(instance, folder, row):
            self.order.append('match')
            # The anchor must already exist when the
            # match stage is entered -- it is the frame
            # from BEFORE this stage touches the file.
            self.anchor_seen_at_match.append(
                (folder / 'chain-anchor.png').is_file())
            (folder / 'video.mp4').write_bytes(self.red_bytes)
            row['skin_match'] = {'status': 'matched'}

        self.patches += [
            patch.object(studio.Studio, '_polish_completed_video',
                         stamp_seam(self.order, 'polish',
                                    ('polish', 'polished'))),
            patch.object(studio.Studio, '_swap_completed_video',
                         stamp_seam(self.order, 'swap',
                                    ('face_swap', 'swapped'))),
            patch.object(studio.Studio, '_match_completed_video',
                         match_seam),
            patch('studio_media.attach_media', lambda row, folder: None)]
        for p in self.patches[4:]:
            p.start()

    def make_job(self, job_id='seg1', settings=None):
        folder = studio.JOBS / job_id
        folder.mkdir()
        (folder / 'video.mp4').write_bytes(self.blue_bytes)
        row = dict(id=job_id, status='finishing',
                   started=time.time() - 5, elapsed_base=0,
                   finish={'queued_at': time.time(), 'stages': {}},
                   settings=settings or {})
        studio.write_json(folder / 'job.json', row)
        return folder, row

    def drain(self, folder, row):
        from studio_test_support import wait_for_job
        app = studio.Studio()
        app.finish_lane.submit(folder, row)
        wait_for_job(app)
        return json.loads((folder / 'job.json').read_text())

    def test_anchor_is_the_pre_match_frame(self):
        folder, row = self.make_job()
        saved = self.drain(folder, row)
        self.assertEqual(self.anchor_seen_at_match, [True])
        self.assertEqual(saved['chain_anchor']['image'], 'chain-anchor.png')
        self.assertEqual(saved['chain_anchor']['stage'], 'pre-match')
        anchor = (folder / 'chain-anchor.png').read_bytes()
        # The delivered file is the red (post-match)
        # file; the anchor is the blue (pre-match) one:
        # their last frames differ, and the anchor
        # equals the extraction from the pre-match clip.
        final_frame = self.root / 'final-frame.png'
        studio.last_frame(folder / 'video.mp4', final_frame)
        self.assertNotEqual(anchor, final_frame.read_bytes())
        blue_clip = self.root / 'blue-again.mp4'
        blue_clip.write_bytes(self.blue_bytes)
        blue_frame = self.root / 'blue-frame.png'
        studio.last_frame(blue_clip, blue_frame)
        self.assertEqual(anchor, blue_frame.read_bytes())
        self.assertEqual(saved['status'], 'completed')

    def test_anchor_stamped_even_when_match_toggled_off(self):
        folder, row = self.make_job(
            settings={'finish_toggles': {'skin_match': False}})
        saved = self.drain(folder, row)
        self.assertNotIn('match', self.order)
        self.assertEqual(saved['chain_anchor']['image'], 'chain-anchor.png')
        self.assertTrue((folder / 'chain-anchor.png').is_file())
        self.assertEqual(saved['skin_match'],
                         {'status': 'skipped',
                          'reason': 'disabled by finish toggle'})

    def test_snapshot_failure_stamps_failed_and_never_raises(self):
        folder = studio.JOBS / 'broken'
        folder.mkdir()
        row = dict(id='broken', settings={})
        app = studio.Studio()
        app._snapshot_chain_anchor(folder, row)
        self.assertEqual(row['chain_anchor']['status'], 'failed')
        self.assertIn('reason', row['chain_anchor'])


class PrepareAnchorTests(RootPatchMixin, unittest.TestCase):
    def setUp(self):
        self.patch_roots()
        self.parent = studio.JOBS / 'parent1'
        self.parent.mkdir()
        make_clip(self.parent / 'video.mp4', 'blue')
        studio.write_json(self.parent / 'job.json', dict(
            id='parent1', status='completed',
            settings=dict(size='source', audio_mode='generated')))
        red = self.root / 'red.mp4'
        make_clip(red, 'red')
        studio.first_frame(red, self.parent / 'chain-anchor.png')
        self.anchor_bytes = (self.parent / 'chain-anchor.png').read_bytes()

    def options(self, **extra):
        return dict(prompt='She keeps walking.', quality='high',
                    seconds=3, **extra)

    def test_continuation_sources_the_chain_anchor(self):
        studio.write_json(self.parent / 'job.json', dict(
            id='parent1', status='completed',
            settings=dict(size='source', audio_mode='generated'),
            chain_anchor={'image': 'chain-anchor.png',
                          'stage': 'pre-match', 'created_at': 1.0}))
        _c, settings = studio.prepare(
            self.options(continue_from='parent1'), studio.JOBS / 'child1')
        self.assertEqual(settings['continue_anchor'], 'chain_anchor')
        copied = (studio.JOBS / 'child1' / 'last-frame.png').read_bytes()
        self.assertEqual(copied, self.anchor_bytes)

    def test_parent_without_anchor_falls_back_unchanged(self):
        _c, settings = studio.prepare(
            self.options(continue_from='parent1'), studio.JOBS / 'child2')
        self.assertEqual(settings['continue_anchor'], 'finished_file')
        self.assertTrue(
            (studio.JOBS / 'child2' / 'last-frame.png').is_file())

    def test_anchor_stamp_without_the_file_falls_back(self):
        studio.write_json(self.parent / 'job.json', dict(
            id='parent1', status='completed',
            settings=dict(size='source', audio_mode='generated'),
            chain_anchor={'image': 'gone.png', 'stage': 'pre-match'}))
        _c, settings = studio.prepare(
            self.options(continue_from='parent1'), studio.JOBS / 'child3')
        self.assertEqual(settings['continue_anchor'], 'finished_file')

    def test_no_parent_stamps_no_anchor_source(self):
        _c, settings = studio.prepare(
            self.options(), studio.JOBS / 'plain')
        self.assertIsNone(settings['continue_anchor'])


if __name__ == '__main__':
    unittest.main()
