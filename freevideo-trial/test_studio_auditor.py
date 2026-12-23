"""Unit tests for studio_auditor's pure decision logic.

No heavy packages required: the verdict assembly, finger counting,
YOLO decode/NMS and leave-one-out identity scoring are all plain
python over lists. Run: python -m unittest test_studio_auditor
"""
import unittest

import studio_auditor as auditor


def face(area=0.2, confidence=0.9, yaw=5.0, identity=0.8):
    return {'area_fraction': area, 'confidence': confidence,
            'yaw': yaw, 'identity': identity}


def checks(**overrides):
    base = {'threshold': 0.40, 'faces': [face()], 'persons': 1,
            'pose_found': True, 'missing_limb': False,
            'head_mismatch': False, 'ratio': 1.6,
            'ratio_applicable': True, 'hands': [5, 5],
            'hands_expected': True}
    base.update(overrides)
    return base


class DecideTests(unittest.TestCase):
    def test_clean_shot_passes(self):
        verdict, flags = auditor.decide(checks())
        self.assertEqual(verdict, 'PASS')
        self.assertEqual(flags, [])

    def test_identity_below_threshold_fails(self):
        verdict, flags = auditor.decide(
            checks(faces=[face(identity=0.31)]))
        self.assertEqual(verdict, 'FAIL')
        self.assertIn('IDENTITY_MISMATCH', flags)

    def test_turned_face_is_unverified_not_failed(self):
        verdict, flags = auditor.decide(
            checks(faces=[face(yaw=80.0, identity=0.1)]))
        self.assertEqual(verdict, 'FLAG')
        self.assertIn('IDENTITY_UNVERIFIED', flags)

    def test_no_face_flags_never_passes(self):
        verdict, flags = auditor.decide(checks(faces=[]))
        self.assertEqual(verdict, 'FLAG')
        self.assertIn('NO_FACE', flags)

    def test_extra_person_fails(self):
        verdict, flags = auditor.decide(checks(persons=2))
        self.assertEqual(verdict, 'FAIL')
        self.assertIn('EXTRA_PERSON', flags)

    def test_second_full_face_fails_as_duplicate(self):
        verdict, flags = auditor.decide(checks(
            faces=[face(area=0.2), face(area=0.1)]))
        self.assertEqual(verdict, 'FAIL')
        self.assertIn('DUPLICATE_FACE', flags)

    def test_small_second_face_only_flags(self):
        verdict, flags = auditor.decide(checks(
            faces=[face(area=0.2), face(area=0.01)]))
        self.assertEqual(verdict, 'FLAG')
        self.assertIn('BACKGROUND_FACE', flags)

    def test_third_hand_fails(self):
        verdict, flags = auditor.decide(checks(hands=[5, 5, 3]))
        self.assertEqual(verdict, 'FAIL')
        self.assertIn('EXTRA_HAND', flags)

    def test_missing_limb_flags_not_fails(self):
        # Calibration v1: pose visibility on generated images is too
        # noisy for limb accounting to carry a FAIL alone.
        verdict, flags = auditor.decide(checks(missing_limb=True))
        self.assertEqual(verdict, 'FLAG')
        self.assertIn('LIMB_UNACCOUNTED', flags)

    def test_unrun_checks_flag(self):
        verdict, flags = auditor.decide(checks(persons=None,
                                               pose_found=False))
        self.assertEqual(verdict, 'FLAG')
        self.assertIn('PERSON_UNVERIFIED', flags)
        self.assertIn('POSE_UNVERIFIED', flags)

    def test_proportion_outlier_flags_not_fails(self):
        verdict, flags = auditor.decide(checks(ratio=0.7))
        self.assertEqual(verdict, 'FLAG')
        self.assertIn('PROPORTION_OUTLIER', flags)

    def test_hands_out_of_frame_not_flagged(self):
        verdict, flags = auditor.decide(
            checks(hands=[], hands_expected=False))
        self.assertEqual(verdict, 'PASS')

    def test_expected_hands_missing_flags(self):
        verdict, flags = auditor.decide(
            checks(hands=None, hands_expected=True))
        self.assertEqual(verdict, 'FLAG')
        self.assertIn('HANDS_UNVERIFIED', flags)

    def test_head_mismatch_flags(self):
        verdict, flags = auditor.decide(checks(head_mismatch=True))
        self.assertEqual(verdict, 'FLAG')
        self.assertIn('HEAD_ORIENTATION_MISMATCH', flags)


class FingerCountTests(unittest.TestCase):
    def hand(self, extended):
        # Synthetic hand radiating from the wrist at origin: each
        # finger is a 4-joint chain along its own direction. Extended
        # fingers keep reaching (tip farthest); folded fingers curl
        # back so the tip lands nearer the wrist than the PIP joint.
        landmarks = [(0.0, 0.0)] * 21
        directions = [(1, -1), (1, -2), (0, -2), (-1, -2), (-1, -1)]
        bases = [1, 5, 9, 13, 17]
        for finger, (base, (dx, dy)) in enumerate(
                zip(bases, directions)):
            norm = (dx * dx + dy * dy) ** 0.5
            ux, uy = dx / norm, dy / norm
            profile = ([0.2, 0.4, 0.6, 0.85] if finger in extended
                       else [0.2, 0.38, 0.3, 0.18])
            for j, reach in enumerate(profile):
                landmarks[base + j] = (ux * reach, uy * reach)
        return landmarks

    def test_open_hand_counts_five(self):
        self.assertEqual(
            auditor.count_extended_fingers(self.hand({0, 1, 2, 3, 4})),
            5)

    def test_fist_counts_zero(self):
        self.assertEqual(
            auditor.count_extended_fingers(self.hand(set())), 0)

    def test_two_fingers(self):
        self.assertEqual(
            auditor.count_extended_fingers(self.hand({1, 2})), 2)

    def test_short_landmarks_unverifiable(self):
        self.assertIsNone(auditor.count_extended_fingers([(0, 0)] * 5))


class YoloDecodeTests(unittest.TestCase):
    def test_person_decoded_and_unletterboxed(self):
        # One candidate: person score 0.9 at the letterbox centre of
        # a 640x640 image (no padding for a square source).
        rows = [[0.0] * 84 for _ in range(8400)]
        rows[0][0:4] = [320.0, 320.0, 200.0, 400.0]
        rows[0][4] = 0.9
        output = [[rows[r][c] for r in range(8400)] for c in range(84)]
        found = auditor.decode_yolo(output, (640, 640),
                                    conf_threshold=0.35)
        self.assertEqual(len(found), 1)
        (x1, y1, x2, y2), score = found[0]
        self.assertAlmostEqual(score, 0.9)
        self.assertAlmostEqual(x1, 220.0)
        self.assertAlmostEqual(y2, 520.0)

    def test_below_threshold_dropped(self):
        rows = [[0.0] * 84 for _ in range(8400)]
        rows[0][0:4] = [320.0, 320.0, 100.0, 100.0]
        rows[0][4] = 0.2
        output = [[rows[r][c] for r in range(8400)] for c in range(84)]
        self.assertEqual(auditor.decode_yolo(output, (640, 640)), [])

    def test_nms_suppresses_overlap(self):
        boxes = [(0, 0, 100, 100), (5, 5, 105, 105),
                 (300, 300, 350, 350)]
        kept = auditor.nms(boxes, [0.9, 0.8, 0.7])
        self.assertEqual(sorted(kept), [0, 2])


class IdentityScoreTests(unittest.TestCase):
    def test_leave_one_out_skips_self(self):
        refs = ([[1.0, 0.0], [0.0, 1.0]], ['self.png', 'other.png'])
        # The audited image IS self.png: its perfect self-match must
        # be excluded, leaving only the orthogonal other reference.
        self.assertAlmostEqual(
            auditor.identity_score([1.0, 0.0], refs, 'self.png'), 0.0)
        self.assertAlmostEqual(
            auditor.identity_score([1.0, 0.0], refs, 'new.png'), 1.0)

    def test_no_refs_is_none(self):
        self.assertIsNone(auditor.identity_score([1.0], None, 'x.png'))
        self.assertIsNone(auditor.identity_score([1.0], ([], []), 'x'))


class PoseAnalysisTests(unittest.TestCase):
    def landmarks(self):
        lm = [(0.5, 0.5, 0.0)] * 33
        # Standing figure, everything visible.
        coords = {0: (0.5, 0.1), 2: (0.48, 0.1), 5: (0.52, 0.1),
                  11: (0.4, 0.3), 12: (0.6, 0.3), 13: (0.35, 0.5),
                  14: (0.65, 0.5), 15: (0.3, 0.7), 16: (0.7, 0.7),
                  23: (0.42, 0.55), 24: (0.58, 0.55), 25: (0.42, 0.8),
                  26: (0.58, 0.8), 27: (0.42, 1.0), 28: (0.58, 1.0)}
        for idx, (x, y) in coords.items():
            lm[idx] = (x, y, 0.9)
        return lm

    def test_full_figure_accounts_all_limbs(self):
        info = auditor.analyse_pose(self.landmarks())
        self.assertEqual(info['arms'], 2)
        self.assertEqual(info['legs'], 2)
        self.assertFalse(info['missing_limb'])
        self.assertIsNotNone(info['ratio'])
        # leg 0.45 (0.55->1.0) / torso 0.25 (0.3->0.55) = 1.8
        self.assertAlmostEqual(info['ratio'], 1.8, places=2)

    def test_vanished_forearm_is_missing_limb(self):
        lm = self.landmarks()
        # Left elbow + wrist: coordinates in frame, visibility gone.
        lm[13] = (0.35, 0.5, 0.05)
        lm[15] = (0.3, 0.7, 0.05)
        info = auditor.analyse_pose(lm)
        self.assertTrue(info['missing_limb'])
        self.assertEqual(info['arms'], 1)


if __name__ == '__main__':
    unittest.main()
