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

- ISOLATION (Eli, 2026-12-24): TEST_ROOT may name a LIVE auditor
  root, whose refs/<character>.npz holds enrolled embeddings that
  build-refs overwrites unconditionally. The integration layer
  therefore NEVER builds refs into TEST_ROOT: setUpClass builds an
  isolated root (see isolated_root) that overlays the installed
  venv/models from TEST_ROOT but owns a private, empty refs/ dir,
  and assert_isolated hard-fails the setup BEFORE any build-refs
  call if that separation cannot be proven. The original images
  were never at risk (the suite only copies them); the embeddings
  file was, and now structurally cannot be.
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

import studio_auto_audit as auto


# Entries an installed auditor root carries besides refs/: the
# isolated root reuses them in place (symlink, copy fallback) and
# never writes through them -- every write the auditor makes with
# --root <isolated> (refs npz, audit ledgers, activity heartbeats)
# lands under the isolated root's own directories.
AUDITOR_OVERLAY = ('venv', 'models', 'downloads', 'install-stamp.json')


def assert_isolated(source_root, iso_root):
    """Prove iso_root cannot write into source_root's refs.

    Raises RuntimeError unless iso_root is a different directory
    whose refs/ is a real (non-symlink) directory resolving inside
    iso_root and outside source_root. Called BEFORE any build-refs
    run; a failure here aborts the integration setup loudly instead
    of ever falling back to the source root.
    """
    source = Path(source_root).resolve()
    iso = Path(iso_root).resolve()
    if iso == source:
        raise RuntimeError('isolated root IS the source root: %s' % iso)
    refs = Path(iso_root) / 'refs'
    if not refs.is_dir() or refs.is_symlink():
        raise RuntimeError('isolated refs dir missing or linked: %s'
                           % refs)
    resolved_refs = refs.resolve()
    if resolved_refs != iso / 'refs':
        raise RuntimeError('isolated refs dir escapes its root: %s'
                           % resolved_refs)
    source_refs = Path(source_root) / 'refs'
    if source_refs.exists() \
            and resolved_refs == source_refs.resolve():
        raise RuntimeError('isolated refs dir IS the source refs dir')
    if source in resolved_refs.parents:
        raise RuntimeError('isolated refs dir lives inside the '
                           'source root: %s' % resolved_refs)


def isolated_root(source_root, base):
    """A throwaway auditor root overlaid on source_root's install.

    venv/models/downloads/install-stamp are symlinked (copied where
    symlinks are unavailable) from the installed root; refs/ is a
    brand-new empty directory owned by the isolated root, so a
    build-refs against it can only ever write there. Verified by
    assert_isolated before returning.
    """
    source = Path(source_root)
    iso = Path(base) / 'auditor-root'
    iso.mkdir(parents=True)
    for name in AUDITOR_OVERLAY:
        entry = source / name
        if not entry.exists():
            continue
        target = iso / name
        try:
            os.symlink(entry, target,
                       target_is_directory=entry.is_dir())
        except (OSError, NotImplementedError):
            if entry.is_dir():
                shutil.copytree(entry, target, symlinks=True)
            else:
                shutil.copyfile(entry, target)
    (iso / 'refs').mkdir()
    assert_isolated(source, iso)
    return iso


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


class IsolationGuardTests(unittest.TestCase):
    """The integration layer must be incapable of harming a live
    auditor root (Eli, 2026-12-24). Stdlib only, no auditor install
    needed: a dummy source root stands in for the live one, with a
    sentinel refs/maya.npz whose bytes must survive a simulated
    build-refs against the isolated root byte-for-byte."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        base = Path(self.temp.name)
        self.source = base / 'live-auditor'
        (self.source / 'refs').mkdir(parents=True)
        self.sentinel = self.source / 'refs' / 'maya.npz'
        self.sentinel_bytes = b'SENTINEL-EMBEDDINGS-DO-NOT-TOUCH'
        self.sentinel.write_bytes(self.sentinel_bytes)
        self.sentinel_hash = hashlib.sha256(
            self.sentinel_bytes).hexdigest()
        (self.source / 'models').mkdir()
        (self.source / 'models' / 'yolo11n.onnx').write_bytes(b'model')
        venv_bin = self.source / 'venv' / (
            'Scripts' if os.name == 'nt' else 'bin')
        venv_bin.mkdir(parents=True)
        (venv_bin / ('python.exe' if os.name == 'nt'
                     else 'python')).write_bytes(b'python')

    def tearDown(self):
        self.temp.cleanup()

    def test_build_into_isolated_root_leaves_sentinel_untouched(self):
        iso = isolated_root(self.source, Path(self.temp.name) / 'iso')
        # Exactly what studio_auditor.build_refs writes, at exactly
        # its target path refs/<character>.npz -- against the
        # isolated root, as the integration setup now does.
        target = iso / 'refs' / 'maya.npz'
        target.write_bytes(b'NEW-TEST-EMBEDDINGS')
        self.assertEqual(target.read_bytes(), b'NEW-TEST-EMBEDDINGS')
        self.assertEqual(self.sentinel.read_bytes(),
                         self.sentinel_bytes)
        self.assertEqual(
            hashlib.sha256(self.sentinel.read_bytes()).hexdigest(),
            self.sentinel_hash)
        # The overlay still reaches the installed venv/models.
        import studio_auditor as auditor
        self.assertTrue(auditor.venv_python(iso).is_file())
        self.assertTrue((iso / 'models' / 'yolo11n.onnx').is_file())

    def test_guard_rejects_the_source_root_itself(self):
        with self.assertRaises(RuntimeError):
            assert_isolated(self.source, self.source)

    def test_guard_rejects_symlinked_refs(self):
        iso = Path(self.temp.name) / 'bad-root'
        iso.mkdir()
        try:
            os.symlink(self.source / 'refs', iso / 'refs',
                       target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest('symlinks unavailable')
        with self.assertRaises(RuntimeError):
            assert_isolated(self.source, iso)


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
        cls.temp = tempfile.TemporaryDirectory()
        try:
            # NEVER build refs into TEST_ROOT: it may be the live
            # auditor root, and build-refs overwrites its enrolled
            # refs/<character>.npz unconditionally. Build into an
            # isolated root instead; isolated_root() hard-fails via
            # assert_isolated BEFORE any build-refs call when the
            # separation cannot be proven -- there is no fallback
            # path that writes into TEST_ROOT.
            cls.root = isolated_root(Path(TEST_ROOT),
                                     Path(cls.temp.name))
        except Exception:
            cls.temp.cleanup()
            raise
        cls.python = str(auditor.venv_python(cls.root))
        if not Path(cls.python).is_file():
            cls.temp.cleanup()
            raise unittest.SkipTest('auditor venv not installed')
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
