"""Tests for studio_auto_audit (PR #54): the completion -> auditor wire.

Two layers, same split as the rest of the Studio suites:

- Plumbing tests use a fake *runner* (the subprocess boundary) that
  writes a real ledger file the way the auditor CLI does. They pin
  this module's own contract: character precedence, audit-field
  assembly, unverified mode, and the never-fail-the-job behaviour.
  The auditor itself is NOT mocked here -- its logic has its own
  suite (test_studio_auditor).

- The integration layer runs the REAL auditor end to end, CPU only,
  no GPU, no generation: a pre-existing character image from the
  workspace pretends to be a finished job's output (Eli's explicit
  testing instruction, 2026-12-23). It activates only when
  STUDIO_AUTO_AUDIT_TEST_ROOT points at an installed auditor root
  (studio_auditor.py install) whose venv python exists; everywhere
  else it skips -- CI has no auditor install, and downloading one
  there is not this suite's job. STUDIO_AUTO_AUDIT_TEST_IMAGES is a
  path-list of pre-existing images of ONE character used to build
  real refs; STUDIO_AUTO_AUDIT_TEST_FIXTURE is the mimicked output.
"""
import json, os, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

import studio_auto_audit as auto


def ledger(entry, references=2):
    return {'tool': 'studio_auditor', 'version': 1,
            'character': 'whoever', 'threshold': 0.40,
            'references': references,
            'summary': {'total': 1, 'PASS': 1, 'FLAG': 0, 'FAIL': 0},
            'entries': [entry]}


def entry(**overrides):
    base = {'file': 'shot.png', 'face_count': 1, 'identity_score': 0.83,
            'person_count': 1, 'limbs': {'arms': 2, 'legs': 2},
            'leg_torso_ratio': 1.6,
            'hands': [{'finger_count_extended': 5},
                      {'finger_count_extended': 5}],
            'flags': [], 'verdict': 'PASS'}
    base.update(overrides)
    return base


class FakeResult:
    def __init__(self, returncode=0, stdout='', stderr=''):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def fake_runner(payload, calls, returncode=0):
    def run(command, **kwargs):
        calls.append(command)
        out = Path(command[command.index('--out') + 1])
        if payload is not None:
            out.write_text(json.dumps(payload), encoding='utf-8')
        return FakeResult(returncode, stderr='boom' if returncode else '')
    return run


class CharacterTests(unittest.TestCase):
    def test_settings_precedence(self):
        row = {'settings': {'identity_profile': 'nyxie',
                            'character_profile': 'vexia',
                            'character': 'vixen'}}
        self.assertEqual(auto.job_character(row), 'nyxie')
        row = {'identity_profile': 'lexi', 'settings': {}}
        self.assertEqual(auto.job_character(row), 'lexi')
        row = {'settings': {'character_profile': 'vexia'}}
        self.assertEqual(auto.job_character(row), 'vexia')

    def test_snapshot_name(self):
        row = {'settings': {'character_snapshot':
                            {'characters': [{'name': 'Maya'}]}}}
        self.assertEqual(auto.job_character(row), 'Maya')

    def test_no_character(self):
        self.assertIsNone(auto.job_character({'settings': {}}))
        self.assertIsNone(auto.job_character({}))


class PlumbingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.image = self.base / 'shot.png'
        self.image.write_bytes(b'not-really-a-png')
        self.folder = self.base / 'job'
        self.folder.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def row(self, **settings):
        return {'id': 'job1', 'status': 'completed', 'settings': settings}

    def test_completed_job_gets_verdict(self):
        calls = []
        row = self.row(identity_profile='maya')
        auto.audit_completed_image(
            row, self.image, folder=self.folder, root=self.base,
            runner=fake_runner(ledger(entry()), calls))
        audit = row['audit']
        self.assertEqual(audit['status'], 'ok')
        self.assertEqual(audit['verdict'], 'PASS')
        self.assertEqual(audit['character'], 'maya')
        self.assertEqual(audit['mode'], 'identity')
        self.assertEqual(audit['identity_score'], 0.83)
        self.assertEqual(audit['faces'], 1)
        self.assertEqual(audit['persons'], 1)
        self.assertEqual(audit['limbs'], {'arms': 2, 'legs': 2})
        self.assertEqual(len(audit['hands']), 2)
        self.assertEqual(audit['flags'], [])
        command = calls[0]
        self.assertEqual(command[command.index('--character') + 1],
                         'maya')
        self.assertTrue((self.folder / 'auto-audit'
                         / 'shot.png').is_file())

    def test_unverified_mode_never_fabricates_identity(self):
        calls = []
        row = self.row()
        payload = ledger(entry(identity_score=None, verdict='FLAG',
                               flags=['IDENTITY_UNVERIFIED']),
                         references=0)
        auto.audit_completed_image(
            row, self.image, folder=self.folder, root=self.base,
            runner=fake_runner(payload, calls))
        audit = row['audit']
        self.assertEqual(audit['mode'], 'unverified')
        self.assertIsNone(audit['character'])
        self.assertIsNone(audit['identity_score'])
        command = calls[0]
        self.assertEqual(command[command.index('--character') + 1],
                         auto.UNVERIFIED_CHARACTER)

    def test_character_without_refs_is_unverified(self):
        row = self.row(character='ghost')
        auto.audit_completed_image(
            row, self.image, folder=self.folder, root=self.base,
            runner=fake_runner(ledger(entry(identity_score=None),
                                      references=0), []))
        self.assertEqual(row['audit']['mode'], 'unverified')
        self.assertEqual(row['audit']['character'], 'ghost')

    def test_auditor_failure_records_audit_failed_only(self):
        row = self.row(identity_profile='maya')
        auto.audit_completed_image(
            row, self.image, folder=self.folder, root=self.base,
            runner=fake_runner(None, [], returncode=3))
        self.assertEqual(row['status'], 'completed')
        self.assertEqual(row['audit']['status'], 'audit_failed')
        self.assertIn('auditor exited 3', row['audit']['error'])

    def test_missing_ledger_records_audit_failed(self):
        row = self.row(identity_profile='maya')
        auto.audit_completed_image(
            row, self.image, folder=self.folder, root=self.base,
            runner=fake_runner(None, []))
        self.assertEqual(row['audit']['status'], 'audit_failed')

    def test_missing_image_records_audit_failed(self):
        row = self.row()
        auto.audit_completed_image(row, self.base / 'nope.png',
                                   folder=self.folder, root=self.base,
                                   runner=fake_runner(None, []))
        self.assertEqual(row['audit']['status'], 'audit_failed')

    def test_unfinished_job_untouched(self):
        row = {'id': 'j', 'status': 'running', 'settings': {}}
        auto.audit_completed_image(row, self.image, folder=self.folder,
                                   root=self.base,
                                   runner=fake_runner(None, []))
        self.assertNotIn('audit', row)

    def test_disabled_untouched(self):
        row = self.row()
        auto.audit_completed_image(row, self.image, folder=self.folder,
                                   root=self.base, enabled=False,
                                   runner=fake_runner(None, []))
        self.assertNotIn('audit', row)


class StudioWiringTests(unittest.TestCase):
    def test_finish_image_fires_auto_audit(self):
        source = (Path(__file__).parent / 'studio.py').read_text(
            encoding='utf-8')
        self.assertIn('finish_auto_audit', source)
        self.assertIn('studio_auto_audit', source)
        self.assertIn("row.get('status')=='completed'", source)


TEST_ROOT = os.environ.get('STUDIO_AUTO_AUDIT_TEST_ROOT')
TEST_IMAGES = [p for p in os.environ.get(
    'STUDIO_AUTO_AUDIT_TEST_IMAGES', '').split(os.pathsep) if p]
TEST_FIXTURE = os.environ.get('STUDIO_AUTO_AUDIT_TEST_FIXTURE')


@unittest.skipUnless(
    TEST_ROOT and TEST_IMAGES and TEST_FIXTURE
    and Path(TEST_ROOT or '').is_dir(),
    'needs STUDIO_AUTO_AUDIT_TEST_ROOT + pre-existing images')
class RealAuditorIntegrationTests(unittest.TestCase):
    """Real auditor, real refs, mimicked completed job. CPU only."""

    @classmethod
    def setUpClass(cls):
        import studio_auditor as auditor
        cls.root = Path(TEST_ROOT)
        cls.python = str(auditor.venv_python(cls.root))
        if not Path(cls.python).is_file():
            raise unittest.SkipTest('auditor venv not installed')
        cls.temp = tempfile.TemporaryDirectory()
        base = Path(cls.temp.name)
        refs_folder = base / 'refs-source'
        refs_folder.mkdir()
        for index, source in enumerate(TEST_IMAGES):
            target = refs_folder / ('ref%02d%s'
                                    % (index, Path(source).suffix))
            shutil.copyfile(source, target)
        result = subprocess.run(
            [cls.python, str(Path(__file__).with_name(
                'studio_auditor.py')), 'build-refs',
             '--character', 'maya', '--from', str(refs_folder),
             '--root', str(cls.root), '--no-activity'],
            capture_output=True, text=True, timeout=1200)
        assert result.returncode == 0, result.stderr[-2000:]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def _mimic_job(self, settings):
        base = Path(self.temp.name)
        folder = base / ('job-' + os.urandom(3).hex())
        folder.mkdir()
        output = base / (folder.name + Path(TEST_FIXTURE).suffix)
        shutil.copyfile(TEST_FIXTURE, output)
        row = {'id': folder.name, 'status': 'completed',
               'settings': settings}
        auto.audit_completed_image(row, output, folder=folder,
                                   root=self.root, python=self.python,
                                   timeout=1200)
        return row

    def test_identity_mode_real_verdict(self):
        row = self._mimic_job({'character_snapshot':
                               {'characters': [{'name': 'Maya'}]}})
        audit = row['audit']
        self.assertEqual(audit['status'], 'ok', audit)
        self.assertIn(audit['verdict'], ('PASS', 'FLAG', 'FAIL'))
        self.assertEqual(audit['character'], 'Maya')
        self.assertEqual(audit['mode'], 'identity')
        self.assertIsNotNone(audit['identity_score'])
        self.assertGreaterEqual(audit['faces'], 1)
        self.assertTrue(Path(audit['ledger']).is_file())

    def test_unverified_mode_real_verdict(self):
        row = self._mimic_job({})
        audit = row['audit']
        self.assertEqual(audit['status'], 'ok', audit)
        self.assertEqual(audit['mode'], 'unverified')
        self.assertIsNone(audit['character'])
        self.assertIsNone(audit['identity_score'])
        self.assertIn(audit['verdict'], ('FLAG', 'FAIL'))


if __name__ == '__main__':
    unittest.main()
