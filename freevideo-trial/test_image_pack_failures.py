"""Failure reporting: the pack status must name the chained cause.

Regression (2026-12-21, INSTALL_FIXLIST #13): after the library/data
separation moved the engine trees, image_pack.install died in
adaln_assets._download_plan on a corrupt machine.json -- and the
status file reported only reason 'download_failed'. install() wraps
every unexpected failure in PackError('download_failed') from error,
but the Installer thread recorded only PackError.details, so the
chained JSONDecodeError (the actual diagnosis) never reached the
status file and the failure cost an hour of manual diagnosis. These
tests pin the fix: the status state carries the chained exception's
type and message, for PackError failures and for the Installer
thread's generic failure path alike.
"""
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path

IMAGE_GEN = Path(__file__).parent / 'FreeVideo/freevideo_engine/image_gen'


def _load_pack():
    """Exec image_pack.py with its heavy engine siblings stubbed.

    Same loader pattern as test_image_pack_catalog.py: the Installer
    thread machinery is stdlib (threading/time/collections); the
    sibling imports serve the download paths these tests replace.
    """
    pkg = types.ModuleType('packfailtest')
    pkg.__path__ = []
    gen = types.ModuleType('packfailtest.image_gen')
    gen.__path__ = []
    sys.modules.setdefault('packfailtest', pkg)
    sys.modules.setdefault('packfailtest.image_gen', gen)
    for name in ('disk_space', 'model_repair', 'network', 'provision'):
        stub = types.ModuleType(f'packfailtest.{name}')
        sys.modules.setdefault(f'packfailtest.{name}', stub)
        setattr(pkg, name, stub)
    locking = types.ModuleType('packfailtest.locking')
    locking.runtime_lock = None
    sys.modules.setdefault('packfailtest.locking', locking)
    setattr(pkg, 'locking', locking)
    monitoring = types.ModuleType('packfailtest.monitoring')
    monitoring.save = None
    sys.modules.setdefault('packfailtest.monitoring', monitoring)
    setattr(pkg, 'monitoring', monitoring)
    spec = importlib.util.spec_from_file_location(
        'packfailtest.image_gen.image_pack', IMAGE_GEN / 'image_pack.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PACK = _load_pack()


def _run_installer(**options):
    installer = PACK.Installer()
    installer.start('install')
    installer.thread.join(timeout=30)
    assert not installer.thread.is_alive(), 'installer thread did not finish'
    return installer.state()


class ChainedCauseTest(unittest.TestCase):
    def test_helper_formats_chained_cause(self):
        try:
            raise json.JSONDecodeError('Invalid \\escape', 'doc', 48)
        except json.JSONDecodeError as error:
            try:
                raise PACK.PackError('download_failed') from error
            except PACK.PackError as pack_error:
                cause = PACK._chained_cause(pack_error)
        self.assertIn('JSONDecodeError', cause)
        self.assertIn('Invalid \\escape', cause)

    def test_helper_returns_none_without_a_chain(self):
        self.assertIsNone(PACK._chained_cause(PACK.PackError('busy')))


class InstallerFailureStateTest(unittest.TestCase):
    def setUp(self):
        self._real_install = PACK.install

    def tearDown(self):
        PACK.install = self._real_install

    def test_pack_error_records_chained_cause_in_status(self):
        def fake_install(**options):
            try:
                raise json.JSONDecodeError('Invalid \\escape', '{"setup_run": "x"}', 48)
            except json.JSONDecodeError as error:
                raise PACK.PackError('download_failed') from error
        PACK.install = fake_install
        state = _run_installer()
        self.assertEqual(state['state'], 'failed')
        self.assertEqual(state['reason'], 'download_failed')
        self.assertIn('JSONDecodeError', state['cause'])
        self.assertIn('Invalid \\escape', state['cause'])

    def test_pack_error_details_survive_and_cause_is_added(self):
        def fake_install(**options):
            try:
                raise OSError('permission denied')
            except OSError as error:
                raise PACK.PackError('disk_space', needed_bytes=10, free_bytes=3) from error
        PACK.install = fake_install
        state = _run_installer()
        self.assertEqual(state['state'], 'failed')
        self.assertEqual(state['reason'], 'disk_space')
        self.assertEqual(state['needed_bytes'], 10)
        self.assertEqual(state['free_bytes'], 3)
        self.assertIn('OSError', state['cause'])

    def test_explicit_cause_detail_wins_over_the_chain(self):
        def fake_install(**options):
            try:
                raise ValueError('inner')
            except ValueError as error:
                raise PACK.PackError('failed', cause='curated explanation') from error
        PACK.install = fake_install
        state = _run_installer()
        self.assertEqual(state['cause'], 'curated explanation')

    def test_generic_exception_records_cause_in_status(self):
        def fake_install(**options):
            raise ValueError('machine.json is corrupt')
        PACK.install = fake_install
        state = _run_installer()
        self.assertEqual(state['state'], 'failed')
        self.assertEqual(state['reason'], 'failed')
        self.assertEqual(state['cause'], 'ValueError: machine.json is corrupt')


if __name__ == '__main__':
    unittest.main()
