"""Audit gate: report building, flag rules, backend fallback, and the
studio_media hook. Detectors are faked throughout -- these tests prove
flag semantics and fail-closed behaviour, never detector accuracy
(that is what the post-merge smoke test on Eli's PC is for).
"""
import os, tempfile, unittest
from pathlib import Path
from unittest import mock

import studio_audit, studio_media


def clean_counts(**over):
    counts = {'faces': 1, 'persons': 1, 'hands': 2,
              'hand_landmarks': [21, 21], 'arms': 2, 'legs': 2,
              'confidence': 0.9}
    counts.update(over)
    return counts


class BuildReportTests(unittest.TestCase):
    def test_clean_counts_report_no_anomalies(self):
        report = studio_audit.build_report(clean_counts(), 'mediapipe')
        self.assertEqual(report['status'], 'ok')
        self.assertEqual(report['flags'], [])
        self.assertEqual(report['summary'], 'no anomalies detected')
        self.assertEqual(report['confidence'], 0.9)

    def test_two_faces_flag_multi_face(self):
        report = studio_audit.build_report(clean_counts(faces=2), 'mediapipe')
        self.assertIn('MULTI_FACE', report['flags'])

    def test_zero_faces_flag_no_face(self):
        report = studio_audit.build_report(clean_counts(faces=0), 'mediapipe')
        self.assertIn('NO_FACE', report['flags'])

    def test_extra_hand_and_person_and_limb(self):
        report = studio_audit.build_report(
            clean_counts(hands=3, persons=2, arms=3), 'mediapipe')
        for flag in ('EXTRA_HAND', 'EXTRA_PERSON', 'EXTRA_LIMB'):
            self.assertIn(flag, report['flags'])

    def test_partial_hand_landmarks_flagged(self):
        report = studio_audit.build_report(
            clean_counts(hand_landmarks=[21, 14]), 'mediapipe')
        self.assertIn('HAND_LANDMARKS_INCOMPLETE', report['flags'])

    def test_uncovered_checks_are_unverified_never_clean(self):
        # The OpenCV backend only counts faces; the report must not
        # claim "no anomalies" for checks it never ran.
        report = studio_audit.build_report({'faces': 1, 'confidence': None},
                                           'opencv')
        self.assertEqual(report['flags'], ['UNVERIFIED'])
        self.assertNotEqual(report['summary'], 'no anomalies detected')
        self.assertIn('hands', report['summary'])

    def test_low_confidence_marks_everything_unverified(self):
        report = studio_audit.build_report(clean_counts(confidence=0.2),
                                           'mediapipe')
        self.assertEqual(report['flags'], ['UNVERIFIED'])
        self.assertIn('confidence', report['summary'])


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.image = Path(self.tmp.name) / 'still.png'
        self.image.write_bytes(b'fake-png')

    def tearDown(self):
        self.tmp.cleanup()

    def fake_backend(self, counts):
        return lambda path: counts

    def test_no_backend_reports_unavailable_not_clean(self):
        report = studio_audit.audit_image(self.image, backends=[])
        self.assertEqual(report['status'], 'unavailable')
        self.assertEqual(report['flags'], ['UNVERIFIED'])

    def test_backend_import_error_falls_through(self):
        def missing(path):
            raise ImportError('no mediapipe')
        report = studio_audit.audit_image(
            self.image,
            backends=(('mediapipe', missing),
                      ('opencv', self.fake_backend({'faces': 2,
                                                    'confidence': None}))))
        self.assertEqual(report['backend'], 'opencv')
        self.assertIn('MULTI_FACE', report['flags'])
        self.assertIn('UNVERIFIED', report['flags'])

    def test_detector_crash_is_audit_error_not_exception(self):
        def boom(path):
            raise RuntimeError('cascade exploded')
        report = studio_audit.audit_image(
            self.image, backends=(('opencv', boom),))
        self.assertEqual(report['status'], 'audit_error')
        self.assertIn('cascade exploded', report['summary'])

    def test_missing_file_is_audit_error(self):
        report = studio_audit.audit_image(Path(self.tmp.name) / 'gone.png')
        self.assertEqual(report['status'], 'audit_error')

    def test_env_var_disables_gate(self):
        with mock.patch.dict(os.environ, {'STUDIO_AUDIT_GATE': 'off'}):
            self.assertFalse(studio_audit.gate_enabled())
            report = studio_audit.audit_image(
                self.image,
                backends=(('opencv', self.fake_backend({'faces': 1})),))
            self.assertEqual(report['status'], 'unavailable')
            self.assertIn('disabled', report['summary'])
        with mock.patch.dict(os.environ, {'STUDIO_AUDIT_GATE': 'on'}):
            self.assertTrue(studio_audit.gate_enabled())


class MediaHookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.ffmpeg = self.dir / 'ffmpeg.exe'
        self.ffmpeg.write_bytes(b'fake')

    def tearDown(self):
        self.tmp.cleanup()

    def test_image_probe_carries_audit_report(self):
        still = self.dir / 'still.png'
        still.write_bytes(b'y' * 10)
        fake = {'status': 'ok', 'backend': 'fake', 'faces': 2,
                'persons': None, 'hands': None, 'hand_landmarks': None,
                'arms': None, 'legs': None, 'confidence': None,
                'flags': ['MULTI_FACE'], 'summary': 'flags: MULTI_FACE'}
        with mock.patch.object(studio_audit, 'audit_image',
                               return_value=fake) as call:
            media = studio_media.probe_media(still, ffmpeg=self.ffmpeg,
                                             runner=lambda a, **k: mock.Mock(stderr=b''))
        self.assertEqual(media['audit'], fake)
        call.assert_called_once()

    def test_video_probe_has_no_audit(self):
        video = self.dir / 'video.mp4'
        video.write_bytes(b'v' * 10)
        with mock.patch.object(studio_audit, 'audit_image') as call:
            studio_media.probe_media(video, ffmpeg=self.ffmpeg,
                                     runner=lambda a, **k: mock.Mock(stderr=b''))
        call.assert_not_called()

    def test_audit_can_be_disabled_per_call(self):
        still = self.dir / 'still.png'
        still.write_bytes(b'y' * 10)
        with mock.patch.object(studio_audit, 'audit_image') as call:
            media = studio_media.probe_media(
                still, ffmpeg=self.ffmpeg, audit=False,
                runner=lambda a, **k: mock.Mock(stderr=b''))
        call.assert_not_called()
        self.assertNotIn('audit', media)


if __name__ == '__main__':
    unittest.main()
