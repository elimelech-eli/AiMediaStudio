"""Identity scoring: profiles, enrollment cache, cross-profile flags.

The embedder is faked with synthetic vectors keyed by filename, so
these tests prove scoring/flag semantics and fail-closed behaviour --
never model accuracy (calibration on Eli's PC is a spec step, not a
unit test).
"""
import json, tempfile, unittest
from pathlib import Path
from unittest import mock

import studio_audit, studio_identity


# Two orthogonal-ish "girls" in 3D toy space.
NYXIE = [1.0, 0.0, 0.0]
VIXEN = [0.0, 1.0, 0.0]
NYXIE_ISH = [0.9, 0.1, 0.0]


class FakeEmbedder:
    """embed() answers from a filename -> (vector, quality) table."""

    def __init__(self, table, quality=None):
        self.table = table
        self.quality = quality or {'confidence': 0.95, 'yaw': 5.0}
        self.calls = []

    def embed(self, path):
        name = Path(path).name
        self.calls.append(name)
        vector = self.table.get(name)
        if vector is None:
            return None
        return (vector, dict(self.quality))


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.nyxie_refs = self.root / 'nyxie'
        self.vixen_refs = self.root / 'vixen'
        for folder, names in ((self.nyxie_refs, ('n1.png', 'n2.png')),
                              (self.vixen_refs, ('v1.png',))):
            folder.mkdir()
            for name in names:
                (folder / name).write_bytes(b'x')
        self.config = self.root / 'audit-profiles.json'
        self.config.write_text(json.dumps({'profiles': [
            {'name': 'Nyxie', 'references': str(self.nyxie_refs),
             'threshold': 0.4, 'enabled': True},
            {'name': 'Vixen', 'references': str(self.vixen_refs),
             'threshold': 0.4, 'enabled': True},
            {'name': 'Ghost', 'references': str(self.root / 'gone'),
             'threshold': 0.4, 'enabled': False},
        ]}), encoding='utf-8')
        self.table = {'n1.png': NYXIE, 'n2.png': NYXIE_ISH, 'v1.png': VIXEN}
        self.embedder = FakeEmbedder(self.table)

    def tearDown(self):
        self.tmp.cleanup()

    def report(self, name, vector, intended=None, quality=None):
        self.table[name] = vector
        embedder = FakeEmbedder(self.table, quality)
        shot = self.root / name
        shot.write_bytes(b'x')
        return studio_identity.identity_report(
            shot, intended=intended, config_path=self.config,
            embedder=embedder)

    def test_load_profiles_skips_disabled(self):
        profiles = studio_identity.load_profiles(self.config)
        self.assertEqual([p['name'] for p in profiles], ['Nyxie', 'Vixen'])
        self.assertEqual(profiles[0]['threshold'], 0.4)

    def test_enroll_and_cache_avoids_reembedding(self):
        profiles = studio_identity.load_profiles(self.config)
        enrolled = studio_identity.enroll(profiles, self.config, self.embedder)
        self.assertEqual(len(enrolled['Nyxie']), 2)
        self.assertEqual(len(enrolled['Vixen']), 1)
        calls = len(self.embedder.calls)
        again = studio_identity.enroll(profiles, self.config, self.embedder)
        self.assertEqual(len(self.embedder.calls), calls)  # all cached
        self.assertEqual(len(again['Nyxie']), 2)

    def test_scores_report_best_and_mean_per_profile(self):
        report = self.report('shot.png', NYXIE_ISH)
        self.assertEqual(report['status'], 'ok')
        self.assertEqual(report['best_match'], 'Nyxie')
        self.assertGreater(report['scores']['Nyxie']['best'], 0.9)
        self.assertLess(report['scores']['Vixen']['best'], 0.2)
        self.assertEqual(report['scores']['Nyxie']['references'], 2)
        self.assertEqual(report['flags'], [])  # no intended -> no suspect

    def test_cross_girl_swap_flags_suspect_for_intended(self):
        # A Vixen face in a job that intended Nyxie.
        report = self.report('swap.png', VIXEN, intended='Nyxie')
        self.assertEqual(report['best_match'], 'Vixen')
        self.assertEqual(report['flags'], ['IDENTITY_SUSPECT'])

    def test_below_threshold_flags_suspect(self):
        stranger = [0.0, 0.0, 1.0]
        report = self.report('stranger.png', stranger, intended='Nyxie')
        self.assertEqual(report['flags'], ['IDENTITY_SUSPECT'])

    def test_matching_intended_is_quiet(self):
        report = self.report('her.png', NYXIE, intended='Nyxie')
        self.assertEqual(report['flags'], [])
        self.assertEqual(report['best_match'], 'Nyxie')

    def test_no_face_is_not_a_failure_or_suspect(self):
        report = self.report('back.png', None, intended='Nyxie')
        self.assertEqual(report['status'], 'no_face')
        self.assertEqual(report['flags'], ['NO_FACE'])

    def test_angled_or_weak_face_is_unverified(self):
        report = self.report('profile.png', NYXIE, intended='Nyxie',
                             quality={'confidence': 0.95, 'yaw': 80.0})
        self.assertEqual(report['status'], 'unverified')
        self.assertEqual(report['flags'], ['IDENTITY_UNVERIFIED'])
        report = self.report('dim.png', NYXIE,
                             quality={'confidence': 0.3, 'yaw': 0.0})
        self.assertEqual(report['flags'], ['IDENTITY_UNVERIFIED'])

    def test_unavailable_embedder_reports_unavailable(self):
        shot = self.root / 'any.png'
        shot.write_bytes(b'x')
        report = studio_identity.identity_report(
            shot, config_path=self.config, embedder=None)
        self.assertEqual(report['status'], 'identity_unavailable')
        self.assertEqual(report['flags'], [])

    def test_no_profiles_reports_unavailable(self):
        shot = self.root / 'any.png'
        shot.write_bytes(b'x')
        report = studio_identity.identity_report(
            shot, config_path=self.root / 'missing.json',
            embedder=self.embedder)
        self.assertEqual(report['status'], 'identity_unavailable')

    def test_audit_image_gains_identity_section_when_configured(self):
        shot = self.root / 'face.png'
        shot.write_bytes(b'x')
        fake = {'status': 'ok', 'intended': 'Nyxie', 'best_match': 'Nyxie',
                'scores': {}, 'flags': []}
        with mock.patch.object(studio_identity, 'find_config',
                               return_value=self.config), \
             mock.patch.object(studio_identity, 'identity_report',
                               return_value=fake) as call:
            report = studio_audit.audit_image(
                shot, backends=[], intended_profile='Nyxie')
        self.assertEqual(report['identity'], fake)
        self.assertEqual(call.call_args.kwargs['intended'], 'Nyxie')

    def test_audit_image_has_no_identity_section_unconfigured(self):
        shot = self.root / 'face.png'
        shot.write_bytes(b'x')
        with mock.patch.object(studio_identity, 'find_config',
                               return_value=None):
            report = studio_audit.audit_image(shot, backends=[])
        self.assertNotIn('identity', report)


if __name__ == '__main__':
    unittest.main()
