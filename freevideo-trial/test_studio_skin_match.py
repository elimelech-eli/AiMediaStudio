"""Skin color-match stage tests (PR #123).

The stage mirrors the face swap's contract: the seam
never raises, the pre-match file survives every failure,
the stamp is its own row field, and verified success --
and only verified success -- replaces the delivered
file. The subprocess seam is faked (the face-swap test
pattern); the worker's cv2 math is guarded on cv2, which
lives in the auditor venv, and runs at the deploy canary.
"""
import json
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import studio
import studio_skin_match
from studio_skin_match import (
    MatchError, match_stamp_for, verify_match)

SOURCE_INFO = dict(width=640, height=576, fps=24.0,
                   duration=5.17, frames=124)
BASELINE = ([62.5, 14.2, 18.2, 8.2, 4.1, 5.1, 12.25],
            [1.3, 0.6, 0.7, 0.7, 0.3, 0.4, 0.6], 4)


def fake_probe(path, ffmpeg):
    return dict(SOURCE_INFO)


class MatchFakeRun:
    """Extraction writes the source's frame count, the
    worker writes the same count plus its report, assembly
    writes the matched file."""

    def __init__(self, fail_stage=None, drop_frames=0):
        self.commands = []
        self.fail_stage = fail_stage
        self.drop_frames = drop_frames

    def __call__(self, command, stage):
        command = [str(part) for part in command]
        self.commands.append((stage, command))
        if self.fail_stage == stage:
            raise MatchError('%s blew up' % stage)
        if any('skin_match_worker.py' in part for part in command):
            out = Path(command[command.index('--out') + 1])
            frames = Path(command[command.index('--frames') + 1])
            names = sorted(p.name for p in frames.glob('*.png'))
            for name in names[:len(names) - self.drop_frames]:
                (out / name).write_bytes(b'png')
            report = Path(command[command.index('--report') + 1])
            report.write_text(json.dumps(dict(
                frames=len(names), matched=110)),
                encoding='utf-8')
        elif '-framerate' in command:
            Path(command[-1]).write_bytes(b'matched-video')
        else:
            pattern = Path(command[-1])
            for index in range(1, SOURCE_INFO['frames'] + 1):
                (pattern.parent / ('%06d.png' % index)).write_bytes(
                    b'png')
        return None


class VerifyMatchTests(unittest.TestCase):
    def test_same_shape_passes(self):
        self.assertIsNone(verify_match(SOURCE_INFO, dict(SOURCE_INFO)))

    def test_dimensions_must_match_exactly(self):
        out = dict(SOURCE_INFO, width=1280)
        self.assertIn('dimensions', verify_match(SOURCE_INFO, out))

    def test_frame_count_and_duration_tolerances(self):
        out = dict(SOURCE_INFO, frames=SOURCE_INFO['frames'] + 10)
        self.assertIn('frame count', verify_match(SOURCE_INFO, out))
        out = dict(SOURCE_INFO, duration=SOURCE_INFO['duration'] + 1.0)
        self.assertIn('duration', verify_match(SOURCE_INFO, out))


class MatchStampTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.source = self.folder / 'video.mp4'
        self.source.write_bytes(b'original-video')

    def stamp(self, **kwargs):
        kwargs.setdefault('character', 'Nyxie')
        kwargs.setdefault('ffmpeg', Path('ffmpeg'))
        kwargs.setdefault('python', Path('python'))
        kwargs.setdefault('auditor_root', self.folder)
        kwargs.setdefault('baseline', BASELINE)
        kwargs.setdefault('probe_fn', fake_probe)
        kwargs.setdefault('run', MatchFakeRun())
        return match_stamp_for(self.source, **kwargs)

    def test_no_character_skips(self):
        stamp = match_stamp_for(self.source, character=None)
        self.assertEqual(stamp['status'], 'skipped')

    def test_no_baseline_skips_named(self):
        stamp = self.stamp(baseline=None)
        self.assertEqual(stamp['status'], 'skipped')
        self.assertIn('no skin baseline', stamp['reason'])
        self.assertEqual(self.source.read_bytes(), b'original-video')

    def test_missing_ffmpeg_unavailable(self):
        stamp = self.stamp(ffmpeg=None)
        self.assertEqual(stamp['status'], 'unavailable')

    def test_success_replaces_and_stamps(self):
        stamp = self.stamp()
        self.assertEqual(stamp['status'], 'matched')
        self.assertEqual(stamp['character'], 'Nyxie')
        self.assertEqual(stamp['baseline_refs'], 4)
        self.assertEqual(stamp['frames_matched'], 110)
        self.assertEqual(self.source.read_bytes(), b'matched-video')
        # Work dir cleaned: only the delivered file remains.
        self.assertEqual([p.name for p in self.folder.iterdir()],
                         ['video.mp4'])

    def test_worker_failure_keeps_original(self):
        stamp = self.stamp(run=MatchFakeRun(fail_stage='skin match'))
        self.assertEqual(stamp['status'], 'failed')
        self.assertIn('blew up', stamp['reason'])
        self.assertEqual(self.source.read_bytes(), b'original-video')
        self.assertEqual([p.name for p in self.folder.iterdir()],
                         ['video.mp4'])

    def test_dropped_frames_keep_original(self):
        stamp = self.stamp(run=MatchFakeRun(drop_frames=3))
        self.assertEqual(stamp['status'], 'failed')
        self.assertIn('produced', stamp['reason'])
        self.assertEqual(self.source.read_bytes(), b'original-video')

    def test_unverified_output_keeps_original(self):
        def bad_probe(path, ffmpeg):
            if Path(path).name == 'matched.mp4':
                return dict(SOURCE_INFO, width=999)
            return dict(SOURCE_INFO)
        stamp = self.stamp(probe_fn=bad_probe)
        self.assertEqual(stamp['status'], 'failed')
        self.assertIn('verification', stamp['reason'])
        self.assertEqual(self.source.read_bytes(), b'original-video')


class WorkerContractTests(unittest.TestCase):
    def test_worker_compiles(self):
        py_compile.compile(
            str(Path(studio_skin_match.WORKER)), doraise=True)

    def test_worker_refuses_named_without_dependencies(self):
        done = subprocess.run(
            [sys.executable, str(studio_skin_match.WORKER),
             '--baseline', 'x.json', '--frames', 'f',
             '--out', 'o', '--report', 'r'],
            capture_output=True, text=True, timeout=60)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('missing dependency', done.stderr)


class FinishHookTests(unittest.TestCase):
    def test_hook_stamps_its_own_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'video.mp4').write_bytes(b'video')
            instance = studio.Studio.__new__(studio.Studio)
            instance.directory = folder
            row = dict(id='job1', settings=dict(
                character='Nyxie', workspace_id='w'),
                face_swap=dict(status='swapped'))
            fake = dict(status='matched', character='Nyxie',
                        baseline_refs=6, frames=10,
                        frames_matched=9)
            with mock.patch.object(studio_skin_match,
                                   'match_stamp_for',
                                   lambda *a, **k: fake), \
                    mock.patch('studio_video_polish.thermal_guard',
                               lambda: None):
                instance._match_completed_video(folder, row)
            self.assertEqual(row['skin_match'], fake)
            self.assertEqual(row['face_swap'],
                             dict(status='swapped'))


if __name__ == '__main__':
    unittest.main()
