"""Face-swap stage tests (PR #120).

The stage mirrors the video polish: it hooks the video
finish paths after polish, verifies before it swaps, keeps
the pre-swap file on any failure, and stamps its own
row['face_swap'] field. The worker subprocess runs under
the auditor's venv python in production; here a fake runner
stands at the subprocess seam (the polish suite's pattern)
and the worker script itself is exercised for its named
refusal when its dependencies are absent.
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
import studio_face_swap
from studio_face_swap import (
    MODEL, SwapError, average_embedding, swap_stamp_for,
    verify_swap)

SOURCE_INFO = dict(width=640, height=576, fps=24.0,
                   duration=5.17, frames=124)
VECTORS = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]]


def fake_probe(path, ffmpeg):
    if Path(path).name == 'swapped.mp4':
        return dict(SOURCE_INFO)
    return dict(SOURCE_INFO)


class SwapFakeRun:
    """Stands at the subprocess seam: extraction writes the
    source's frame count, the worker writes the same count
    plus its report, assembly writes the swapped file."""

    def __init__(self, fail_stage=None, drop_frames=0,
                 report_extra=None):
        self.commands = []
        self.fail_stage = fail_stage
        self.drop_frames = drop_frames
        self.report_extra = report_extra or {}

    def __call__(self, command, stage):
        command = [str(part) for part in command]
        self.commands.append((stage, command))
        if self.fail_stage == stage:
            raise SwapError('%s blew up' % stage)
        if any('face_swap_worker.py' in part for part in command):
            out = Path(command[command.index('--out') + 1])
            frames = Path(command[command.index('--frames') + 1])
            names = sorted(p.name for p in frames.glob('*.png'))
            for name in names[:len(names) - self.drop_frames]:
                (out / name).write_bytes(b'png')
            report = Path(command[command.index('--report') + 1])
            report.write_text(json.dumps(dict(
                frames=len(names), swapped=100,
                provider='CPUExecutionProvider',
                **self.report_extra)), encoding='utf-8')
        elif '-framerate' in command:
            Path(command[-1]).write_bytes(b'swapped-video')
        else:
            pattern = Path(command[-1])
            for index in range(1, SOURCE_INFO['frames'] + 1):
                (pattern.parent / ('%06d.png' % index)).write_bytes(
                    b'png')
        return None


class WorkerLoopTests(unittest.TestCase):
    """PR #134: the worker module's top level is stdlib
    only (its heavy stack loads inside main()), so the new
    per-frame logic is exercised for real, with fakes at
    the model seams and real numpy arrays."""

    def setUp(self):
        import importlib.util
        import numpy as np
        self.np = np
        spec = importlib.util.spec_from_file_location(
            'face_swap_worker',
            Path(__file__).parent / 'face_swap_worker.py')
        self.worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.worker)

    def _face(self, bbox):
        np = self.np
        return self.worker.SimpleNamespace(
            bbox=np.array(bbox, dtype=np.float32),
            kps=np.zeros((5, 2), dtype=np.float32))

    def test_region_pads_by_the_larger_side_and_clamps(self):
        region = self.worker._frame_region(
            1280, 1152, [600, 500, 700, 620])
        self.assertEqual(region, (480, 380, 820, 740))
        edge = self.worker._frame_region(
            1280, 1152, [0, 0, 100, 80])
        self.assertEqual(edge, (0, 0, 200, 180))

    def test_detect_faces_shapes_detector_output(self):
        np = self.np

        class Det:
            def detect(self, image, max_num=0, metric='default'):
                return (np.array([[10, 10, 50, 50, 0.9],
                                  [100, 100, 300, 300, 0.8]],
                                 dtype=np.float32),
                        np.zeros((2, 5, 2), dtype=np.float32))

        class App:
            det_model = Det()

        faces = self.worker._detect_faces(
            App(), np.zeros((10, 10, 3)), np)
        self.assertEqual(len(faces), 2)
        self.assertEqual(list(faces[1].bbox),
                         [100, 100, 300, 300])

    def test_detect_faces_without_landmarks_yields_nothing(self):
        np = self.np

        class Det:
            def detect(self, image, max_num=0, metric='default'):
                return (np.array([[10, 10, 50, 50, 0.9]],
                                 dtype=np.float32), None)

        class App:
            det_model = Det()

        self.assertEqual(self.worker._detect_faces(
            App(), np.zeros((10, 10, 3)), np), [])

    def test_swap_runs_on_the_region_canvas(self):
        np = self.np
        seen = []

        class Swapper:
            def get(self, img, target, source, paste_back=True):
                seen.append(img.shape)
                return np.full_like(img, 7)

        image = np.zeros((1152, 1280, 3), dtype=np.uint8)
        out, mode = self.worker._swap_largest(
            image, [self._face([600, 500, 700, 620])],
            Swapper(), object(), np)
        self.assertEqual(mode, 'region')
        self.assertEqual(seen, [(360, 340, 3)])
        self.assertEqual(out[500, 600].tolist(), [7, 7, 7])
        self.assertEqual(out[0, 0].tolist(), [0, 0, 0])

    def test_frame_filling_face_goes_full_frame(self):
        np = self.np
        seen = []

        class Swapper:
            def get(self, img, target, source, paste_back=True):
                seen.append(img.shape)
                return img

        image = np.zeros((200, 200, 3), dtype=np.uint8)
        out, mode = self.worker._swap_largest(
            image, [self._face([10, 10, 190, 190])],
            Swapper(), object(), np)
        self.assertEqual(mode, 'full')
        self.assertEqual(seen, [(200, 200, 3)])

    def test_region_failure_falls_back_to_full_frame(self):
        np = self.np
        calls = []

        class Swapper:
            def get(self, img, target, source, paste_back=True):
                calls.append(img.shape)
                if img.shape[0] < 1152:
                    raise RuntimeError('region blew up')
                return np.full_like(img, 3)

        image = np.zeros((1152, 1280, 3), dtype=np.uint8)
        out, mode = self.worker._swap_largest(
            image, [self._face([600, 500, 700, 620])],
            Swapper(), object(), np)
        self.assertEqual(mode, 'full-fallback')
        self.assertEqual(calls, [(360, 340, 3), (1152, 1280, 3)])
        self.assertEqual(out[0, 0].tolist(), [3, 3, 3])


class WorkerHonestyTests(unittest.TestCase):
    """The worker cannot execute here (its stack is the
    auditor venv's), so its two honesty mechanisms are
    pinned in source: the DLL preload runs BEFORE any
    session is created, and the report carries the
    fallback field the parent stamps from."""

    def test_preload_precedes_session_creation(self):
        source = (Path(__file__).parent / 'face_swap_worker.py') \
            .read_text(encoding='utf-8')
        self.assertLess(source.index('preload_dlls'),
                        source.index('FaceAnalysis('))
        self.assertIn('fallback=fallback', source)
        self.assertIn("providers[0] == 'CUDAExecutionProvider'",
                      source)

    def test_worker_reports_the_stage_split(self):
        # PR #133: the four timed stages and the detector's
        # own provider are the report's -- pinned in source
        # for the same reason as the preload (the worker's
        # stack cannot execute here).
        source = (Path(__file__).parent / 'face_swap_worker.py') \
            .read_text(encoding='utf-8')
        for stage in ('read', 'face_analysis', 'swap', 'write'):
            self.assertIn("totals['%s']" % stage, source)
        self.assertIn('timings=timings', source)
        self.assertIn('detector_provider=detector_provider',
                      source)


class ManifestTests(unittest.TestCase):
    def test_inswapper_pin(self):
        # Measured 2026-12-30 from two independent community
        # mirrors serving byte-identical files (no official
        # public distribution exists).
        self.assertEqual(MODEL['file'], 'inswapper_128.onnx')
        self.assertEqual(MODEL['bytes'], 554253681)
        self.assertEqual(
            MODEL['sha256'],
            'e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af')


class AverageEmbeddingTests(unittest.TestCase):
    def test_mean_is_renormalized(self):
        result = average_embedding([[3.0, 0.0], [0.0, 4.0],
                                    [3.0, 4.0], [0.0, 0.0]])
        self.assertAlmostEqual(result[0], 0.6)
        self.assertAlmostEqual(result[1], 0.8)

    def test_degenerate_inputs(self):
        self.assertIsNone(average_embedding([]))
        self.assertIsNone(average_embedding([[0.0, 0.0]]))
        self.assertIsNone(average_embedding([[1.0], [1.0, 2.0]]))


class VerifySwapTests(unittest.TestCase):
    def test_same_shape_passes(self):
        self.assertIsNone(verify_swap(SOURCE_INFO, dict(SOURCE_INFO)))

    def test_dimensions_must_match_exactly(self):
        other = dict(SOURCE_INFO, width=1280)
        self.assertIn('dimensions', verify_swap(SOURCE_INFO, other))

    def test_frame_count_uses_polish_tolerances(self):
        within = dict(SOURCE_INFO, frames=SOURCE_INFO['frames'] - 2)
        self.assertIsNone(verify_swap(SOURCE_INFO, within))
        beyond = dict(SOURCE_INFO, frames=SOURCE_INFO['frames'] - 5)
        self.assertIn('frame count', verify_swap(SOURCE_INFO, beyond))

    def test_duration_drift_fails(self):
        other = dict(SOURCE_INFO, duration=SOURCE_INFO['duration'] + 1)
        self.assertIn('duration', verify_swap(SOURCE_INFO, other))


class SwapStampTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / 'video.mp4'
        self.source.write_bytes(b'original-video')
        self.tools = dict(model=Path(self.temp.name) / 'inswapper_128.onnx',
                          ffmpeg=Path('/fake/ffmpeg'))

    def stamp(self, run=None, **kwargs):
        kwargs.setdefault('tools', self.tools)
        kwargs.setdefault('python', '/auditor-venv/python')
        kwargs.setdefault('auditor_root', '/auditor')
        kwargs.setdefault('vectors', VECTORS)
        kwargs.setdefault('probe_fn', fake_probe)
        kwargs.setdefault('run', run or SwapFakeRun())
        return swap_stamp_for(self.source, character='Vexia',
                              **kwargs)

    def test_success_replaces_and_stamps(self):
        stages = []
        run = SwapFakeRun()
        stamp = self.stamp(run=run,
                           guard=lambda stage: stages.append(stage))
        self.assertEqual(stamp['status'], 'swapped')
        self.assertEqual(stamp['character'], 'Vexia')
        self.assertEqual(stamp['model'], 'inswapper_128')
        self.assertEqual(stamp['sources'], 4)
        self.assertEqual(stamp['provider'], 'CPUExecutionProvider')
        self.assertEqual(stamp['frames'], SOURCE_INFO['frames'])
        self.assertEqual(stamp['frames_swapped'], 100)
        self.assertEqual(self.source.read_bytes(), b'swapped-video')
        self.assertEqual(stages, ['extract', 'swap', 'assemble'])
        worker = next(cmd for stage, cmd in run.commands
                      if stage == 'face swap')
        self.assertEqual(worker[0], '/auditor-venv/python')
        self.assertTrue(any('face_swap_worker.py' in part
                            for part in worker))
        self.assertIn(str(self.tools['model']), worker)

    def test_fallback_report_stamps_the_degradation(self):
        # PR #132: a worker whose CUDA session fell back
        # still delivers its swap -- but the stamp NAMES
        # the degradation (and the preload failure that
        # rode with it), so a CPU proof can never again
        # pass as a GPU success unnoticed.
        run = SwapFakeRun(report_extra=dict(
            fallback='CUDA was requested first and listed as '
                     'available, but the swapper session was '
                     'created on CPUExecutionProvider',
            preload='failed: cudnn not found'))
        stamp = self.stamp(run=run)
        self.assertEqual(stamp['status'], 'swapped')
        self.assertEqual(stamp['provider'], 'CPUExecutionProvider')
        self.assertIn('CUDA was requested first', stamp['degraded'])
        self.assertIn('CPUExecutionProvider', stamp['degraded'])
        self.assertEqual(stamp['ort_preload'],
                         'failed: cudnn not found')

    def test_clean_report_carries_no_degradation(self):
        stamp = self.stamp(run=SwapFakeRun())
        self.assertNotIn('degraded', stamp)
        self.assertNotIn('ort_preload', stamp)

    def test_timings_and_detector_provider_ride_the_stamp(self):
        # PR #133: the split the worker measured is the
        # stamp's, verbatim -- the record a real swap
        # leaves is what the next fix gets chosen from.
        timings = dict(read=12.5, face_analysis=300.0,
                       swap=40.0, write=150.0, total=510.0,
                       other=7.5)
        run = SwapFakeRun(report_extra=dict(
            timings=timings,
            detector_provider='CPUExecutionProvider'))
        stamp = self.stamp(run=run)
        self.assertEqual(stamp['timings'], timings)
        self.assertEqual(stamp['detector_provider'],
                         'CPUExecutionProvider')

    def test_report_without_timings_stamps_without_them(self):
        stamp = self.stamp(run=SwapFakeRun())
        self.assertNotIn('timings', stamp)
        self.assertNotIn('detector_provider', stamp)

    def test_no_character_skips_without_running(self):
        run = SwapFakeRun()
        stamp = swap_stamp_for(self.source, character=None,
                               run=run)
        self.assertEqual(stamp['status'], 'skipped')
        self.assertEqual(run.commands, [])

    def test_no_refs_skips(self):
        with mock.patch.object(studio_face_swap, 'load_vectors',
                               lambda character, root: None):
            stamp = swap_stamp_for(
                self.source, character='Vexia', tools=self.tools,
                python='/venv/python', auditor_root='/auditor')
        self.assertEqual(stamp['status'], 'skipped')
        self.assertIn('no refs enrolled', stamp['reason'])

    def test_too_few_refs_skips_naming_the_count(self):
        stamp = self.stamp(vectors=VECTORS[:2])
        self.assertEqual(stamp['status'], 'skipped')
        self.assertIn('only 2 refs', stamp['reason'])
        self.assertEqual(self.source.read_bytes(), b'original-video')

    def test_tools_missing_is_unavailable(self):
        stamp = swap_stamp_for(self.source, character='Vexia',
                               tools=None)
        self.assertEqual(stamp['status'], 'unavailable')

    def test_worker_failure_keeps_original(self):
        stamp = self.stamp(run=SwapFakeRun(fail_stage='face swap'))
        self.assertEqual(stamp['status'], 'failed')
        self.assertIn('blew up', stamp['reason'])
        self.assertEqual(self.source.read_bytes(), b'original-video')

    def test_dropped_frames_fail_verification(self):
        # Watch-point 2: faceless frames pass through, but a
        # worker that DROPS frames instead is caught -- here
        # by the produced-count check before assembly.
        stamp = self.stamp(run=SwapFakeRun(drop_frames=3))
        self.assertEqual(stamp['status'], 'failed')
        self.assertIn('produced', stamp['reason'])
        self.assertEqual(self.source.read_bytes(), b'original-video')

    def test_unverified_output_keeps_original(self):
        def bad_probe(path, ffmpeg):
            if Path(path).name == 'swapped.mp4':
                return dict(SOURCE_INFO, width=320)
            return dict(SOURCE_INFO)
        stamp = self.stamp(probe_fn=bad_probe)
        self.assertEqual(stamp['status'], 'failed')
        self.assertIn('verification', stamp['reason'])
        self.assertEqual(self.source.read_bytes(), b'original-video')


class EnsureToolsTests(unittest.TestCase):
    def test_installs_a_verified_file_and_rejects_a_corrupt_one(self):
        import hashlib
        body = b'model-bytes'
        row = dict(MODEL, bytes=len(body),
                   sha256=hashlib.sha256(body).hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'face-swap'
            with mock.patch.object(studio_face_swap, 'MODEL', row), \
                    mock.patch.object(studio_face_swap, 'tools_root',
                                      lambda: root):
                studio_face_swap.ensure_tools(
                    download=lambda url, dest: Path(dest).write_bytes(body))
                self.assertEqual(
                    (root / MODEL['file']).read_bytes(), body)
                (root / MODEL['file']).unlink()
                with self.assertRaises(SwapError):
                    studio_face_swap.ensure_tools(
                        download=lambda url, dest:
                        Path(dest).write_bytes(b'corrupt'))


class WorkerContractTests(unittest.TestCase):
    def test_worker_compiles(self):
        py_compile.compile(str(studio_face_swap.WORKER), doraise=True)

    def test_worker_refuses_named_without_its_dependencies(self):
        # The VM python has no insightface: the worker must
        # exit nonzero with the reason named, not a traceback
        # the stage cannot summarize.
        done = subprocess.run(
            [sys.executable, str(studio_face_swap.WORKER),
             '--model', 'm', '--auditor-root', 'r', '--source', 's',
             '--frames', 'f', '--out', 'o', '--report', 'rep'],
            capture_output=True, text=True, timeout=60)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('missing dependency', done.stderr)


class FinishHookTests(unittest.TestCase):
    def test_hook_stamps_its_own_field(self):
        # Watch-point 3: face_swap is its own row field; the
        # hook adds nothing to polish's.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'video.mp4').write_bytes(b'video')
            instance = studio.Studio.__new__(studio.Studio)
            instance.directory = folder
            row = dict(id='job1', settings=dict(
                character='Vexia', workspace_id='w'))
            fake = dict(status='swapped', character='Vexia',
                        model='inswapper_128', sources=5,
                        provider='CPUExecutionProvider',
                        frames=10, frames_swapped=9)
            with mock.patch.object(studio_face_swap,
                                   'swap_stamp_for',
                                   lambda *a, **k: fake), \
                    mock.patch('studio_video_polish.thermal_guard',
                               lambda: None):
                instance._swap_completed_video(folder, row)
            self.assertEqual(row['face_swap'], fake)
            self.assertNotIn('polish', row)


if __name__ == '__main__':
    unittest.main()
