"""Skin-drift gate tests (PR #122).

The gate's judgment math (baseline aggregation, distances,
median verdict) is pure numpy and pinned directly. The
cv2-bound measurement (skin_stats over real pixels, the
video sampler) is guarded on cv2 being importable -- the
auditor venv carries it; a bare CI python may not, and the
deploy canary exercises it there.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import studio_auditor as auditor

try:
    import cv2
    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False

# A plausible anchor distribution: warm skin, moderate
# spread, gentle texture.
BASE_ROWS = [
    [62.0, 14.0, 18.0, 8.0, 4.0, 5.0, 12.0],
    [64.0, 15.0, 19.0, 9.0, 4.5, 5.5, 13.0],
    [63.0, 14.5, 18.5, 8.5, 4.2, 5.2, 12.5],
    [61.0, 13.5, 17.5, 7.5, 3.8, 4.8, 11.5],
]
NAN_ROW = [float('nan')] * 7


def clean_stats():
    return [62.5, 14.2, 18.2, 8.2, 4.1, 5.1, 12.2]


class BaselineTests(unittest.TestCase):
    def test_aggregates_and_excludes_nan_rows(self):
        baseline = auditor.skin_baseline(BASE_ROWS + [NAN_ROW])
        self.assertIsNotNone(baseline)
        mean, std, count = baseline
        self.assertEqual(count, 4)
        self.assertAlmostEqual(mean[0], 62.5)
        self.assertAlmostEqual(mean[6], 12.25)

    def test_no_measurable_refs_no_baseline(self):
        self.assertIsNone(auditor.skin_baseline([NAN_ROW]))
        self.assertIsNone(auditor.skin_baseline([]))


class DistanceTests(unittest.TestCase):
    def setUp(self):
        self.baseline = auditor.skin_baseline(BASE_ROWS)

    def test_anchor_like_frame_scores_near_zero(self):
        tone, spread, ratio = auditor.skin_distances(
            clean_stats(), self.baseline)
        self.assertLess(tone, 1.0)
        self.assertLess(spread, 1.0)
        self.assertAlmostEqual(ratio, 1.0, delta=0.1)

    def test_tone_shift_scores_in_sigmas(self):
        stats = clean_stats()
        stats[0] += 10.0  # five Lab L units past the floor
        tone, _spread, _ratio = auditor.skin_distances(
            stats, self.baseline)
        self.assertGreater(tone, auditor.SKIN_TONE_Z_MAX)

    def test_texture_ratio_reads_both_ways(self):
        stats = clean_stats()
        stats[6] *= 2.5
        _t, _s, ratio = auditor.skin_distances(stats, self.baseline)
        self.assertGreater(ratio, auditor.SKIN_TEXTURE_MAX)
        stats = clean_stats()
        stats[6] *= 0.3
        _t, _s, ratio = auditor.skin_distances(stats, self.baseline)
        self.assertLess(ratio, auditor.SKIN_TEXTURE_MIN)


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.baseline = auditor.skin_baseline(BASE_ROWS)

    def test_no_baseline_is_reported_not_guessed(self):
        verdict = auditor.evaluate_skin([clean_stats()] * 8, None)
        self.assertEqual(verdict['status'], 'no-baseline')

    def test_unmeasurable_frames_do_not_pass(self):
        verdict = auditor.evaluate_skin(
            [None] * 6 + [clean_stats()] * 2, self.baseline)
        self.assertEqual(verdict['status'], 'unmeasurable')
        self.assertEqual(verdict['frames_measurable'], 2)

    def test_clean_segment_passes(self):
        verdict = auditor.evaluate_skin(
            [clean_stats()] * 8, self.baseline)
        self.assertEqual(verdict['status'], 'pass')

    def test_drifted_segment_flags(self):
        stats = clean_stats()
        stats[6] *= 2.2  # leathery/cheetah texture energy
        verdict = auditor.evaluate_skin([stats] * 8, self.baseline)
        self.assertEqual(verdict['status'], 'flag')
        stats = clean_stats()
        stats[1] += 12.0  # tone swung
        verdict = auditor.evaluate_skin([stats] * 8, self.baseline)
        self.assertEqual(verdict['status'], 'flag')

    def test_video_clean_texture_passes(self):
        # Calibration regression pin (PR #125): clean VIDEO
        # frames read texture_ratio 0.41-0.51 against a
        # stills baseline -- the old 0.55 floor flagged a
        # chain's first clean segment on texture alone.
        stats = clean_stats()
        stats[6] *= 0.45
        verdict = auditor.evaluate_skin([stats] * 8, self.baseline)
        self.assertEqual(verdict['status'], 'pass')

    def test_plastic_texture_still_flags(self):
        # A true over-smoothing collapse loses nearly all
        # micro-texture (~0.1-0.2) -- far under the video
        # floor, so the min side keeps its teeth.
        stats = clean_stats()
        stats[6] *= 0.2
        verdict = auditor.evaluate_skin([stats] * 8, self.baseline)
        self.assertEqual(verdict['status'], 'flag')

    def test_median_judges_not_the_worst_frame(self):
        wild = clean_stats()
        wild[6] *= 3.0
        verdict = auditor.evaluate_skin(
            [clean_stats()] * 7 + [wild], self.baseline)
        self.assertEqual(verdict['status'], 'pass')
        self.assertEqual(len(verdict['per_frame']), 8)


class LoadBaselineTests(unittest.TestCase):
    def test_npz_round_trip_and_legacy_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'refs').mkdir()
            np.savez(root / 'refs' / 'vexia.npz',
                     vectors=np.zeros((4, 3), dtype=np.float32),
                     sources=np.array(['a.jpg'] * 4),
                     skin=np.array(BASE_ROWS, dtype=np.float32))
            baseline = auditor.load_skin_baseline(root, 'Vexia')
            self.assertIsNotNone(baseline)
            self.assertEqual(baseline[2], 4)
            np.savez(root / 'refs' / 'nyxie.npz',
                     vectors=np.zeros((2, 3), dtype=np.float32),
                     sources=np.array(['a.jpg'] * 2))
            self.assertIsNone(
                auditor.load_skin_baseline(root, 'Nyxie'))
            self.assertIsNone(
                auditor.load_skin_baseline(root, 'Nobody'))


@unittest.skipUnless(HAVE_CV2, 'cv2 lives in the auditor venv')
class SkinStatsTests(unittest.TestCase):
    def test_skin_tone_image_measures(self):
        # A flat skin-tone field (BGR) with a whisper of
        # noise: measurable skin, near-zero texture.
        rng = np.random.default_rng(7)
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        image[:, :] = (110, 155, 200)
        noise = rng.integers(-4, 5, image.shape[:2])
        image = np.clip(image.astype(np.int16)
                        + noise[:, :, None], 0, 255).astype(np.uint8)
        stats = auditor.skin_stats(image)
        self.assertIsNotNone(stats)
        self.assertGreater(stats[0], 40)  # Lab L of skin
        self.assertLess(stats[6], 5.0)    # flat field texture

    def test_gray_image_has_no_skin(self):
        image = np.full((240, 320, 3), 128, dtype=np.uint8)
        self.assertIsNone(auditor.skin_stats(image))

    def test_speckle_explodes_texture(self):
        rng = np.random.default_rng(7)
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        image[:, :] = (110, 155, 200)
        speckle = rng.integers(0, 2, image.shape[:2]) * 120
        image = np.clip(image.astype(np.int16)
                        + speckle[:, :, None], 0, 255).astype(np.uint8)
        stats = auditor.skin_stats(image)
        self.assertIsNotNone(stats)
        flat = auditor.skin_stats(
            np.tile(np.array([110, 155, 200], dtype=np.uint8),
                    (240, 320, 1)))
        self.assertGreater(stats[6], flat[6] * 3)


if __name__ == '__main__':
    unittest.main()
