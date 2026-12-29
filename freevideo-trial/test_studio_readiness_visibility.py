"""PR-3 tests: readiness answers with its evidence.

Origin (stability research, finding (a)): on 2026-12-28 the
image pack read not-ready for ~40 minutes and every record in
existence said only 'ready: False' -- image_info() swallowed
status()'s exception into the same False a genuinely missing
file produces, and the missing-files list status() already
computed was thrown away. Hypotheses about ledger drift and
mis-pointed roots had to be chased by hand because the state
itself named nothing.

Design under test: image_pack.problems() classifies each
not-intact file (missing / size / drift / error -- _intact's own
checks, one at a time); image_info() surfaces the list in
/api/state and LOGS + names a pack check that itself fails
(pack_error); start_image's refusal carries the evidence, so a
job that dies on readiness dies saying why.
"""
import importlib.util
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

IMAGE_GEN = Path(__file__).parent / 'FreeVideo/freevideo_engine/image_gen'


def _load_pack():
    """image_pack.py by file path, engine siblings stubbed --
    the test_image_pack_catalog loader pattern."""
    pkg = types.ModuleType('readinesstest')
    pkg.__path__ = []
    gen = types.ModuleType('readinesstest.image_gen')
    gen.__path__ = []
    sys.modules.setdefault('readinesstest', pkg)
    sys.modules.setdefault('readinesstest.image_gen', gen)
    for name in ('disk_space', 'model_repair', 'network'):
        stub = types.ModuleType(f'readinesstest.{name}')
        sys.modules.setdefault(f'readinesstest.{name}', stub)
        setattr(pkg, name, stub)
    provision = types.ModuleType('readinesstest.provision')
    provision.fail_identity = False

    def file_identity(path, row):
        if provision.fail_identity:
            raise RuntimeError('identity exploded')
        stat = Path(path).stat()
        return {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}

    provision.file_identity = file_identity
    sys.modules.setdefault('readinesstest.provision', provision)
    setattr(pkg, 'provision', provision)
    locking = types.ModuleType('readinesstest.locking')
    locking.runtime_lock = None
    sys.modules.setdefault('readinesstest.locking', locking)
    setattr(pkg, 'locking', locking)
    monitoring = types.ModuleType('readinesstest.monitoring')
    monitoring.save = None
    sys.modules.setdefault('readinesstest.monitoring', monitoring)
    setattr(pkg, 'monitoring', monitoring)
    spec = importlib.util.spec_from_file_location(
        'readinesstest.image_gen.image_pack', IMAGE_GEN / 'image_pack.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, provision


PACK, PROVISION = _load_pack()


class ProblemsClassificationTests(unittest.TestCase):
    """missing / size / drift / error, per file, from the real
    image_pack module with its catalog rows pointed at a tmp
    pack: the classes are _intact's checks named one by one."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ledger = {}
        rows = [
            {'file': 'ok.bin', 'bytes': 4},
            {'file': 'gone.bin', 'bytes': 4},
            {'file': 'short.bin', 'bytes': 8},
            {'file': 'moved.bin', 'bytes': 4},
            {'file': 'unstamped.bin', 'bytes': 4},
        ]
        (self.root / 'ok.bin').write_bytes(b'1234')
        (self.root / 'short.bin').write_bytes(b'12')
        (self.root / 'moved.bin').write_bytes(b'abcd')
        (self.root / 'unstamped.bin').write_bytes(b'wxyz')
        ok = self.root / 'ok.bin'
        stat = ok.stat()
        self.ledger[str(ok)] = {'bytes': 4, 'mtime_ns': stat.st_mtime_ns}
        moved = self.root / 'moved.bin'
        self.ledger[str(moved)] = {'bytes': 4, 'mtime_ns': 1}
        PACK.rows = lambda: rows
        PACK.base = lambda root=None: Path(root)
        PACK.target = lambda row, root=None: Path(root) / row['file']
        PACK._read = lambda folder, name: self.ledger

    def test_each_class_named_and_intact_excluded(self):
        found = {p['file']: p['reason'] for p in PACK.problems(self.root)}
        self.assertEqual(found, {
            'gone.bin': 'missing',
            'short.bin': 'size',
            'moved.bin': 'drift',
            'unstamped.bin': 'drift',
        })

    def test_check_failure_is_error_not_silence(self):
        PROVISION.fail_identity = True
        self.addCleanup(setattr, PROVISION, 'fail_identity', False)
        found = {p['file']: p['reason'] for p in PACK.problems(self.root)}
        self.assertEqual(found['ok.bin'], 'error')
        self.assertEqual(found['gone.bin'], 'missing')


import studio  # noqa: E402
import studio_diagnostics  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent / 'FreeVideo'))
from freevideo_engine.image_gen import image_pack as REAL_PACK  # noqa: E402


class ImageInfoVisibilityTests(unittest.TestCase):
    """image_info(): the problems list reaches the state, and a
    pack check that throws is logged and named -- never another
    bare False."""

    def _app(self, root):
        app = studio.Studio.__new__(studio.Studio)
        app.directory = root
        return app

    def _info(self, app, root, status, problems=None, error=None):
        (root / 'runtime').mkdir(parents=True, exist_ok=True)
        (root / 'runtime' / 'machine.json').write_text(
            json.dumps({'model_root': 'pack-root'}), encoding='utf-8')
        if error is not None:
            status_mock = mock.Mock(side_effect=error)
        else:
            status_mock = mock.Mock(return_value=status)
        with mock.patch.object(studio, 'ROOT', root), \
                mock.patch.object(studio, 'DATA', root), \
                mock.patch.object(REAL_PACK, 'status', status_mock), \
                mock.patch.object(REAL_PACK, 'problems',
                                  mock.Mock(return_value=problems)), \
                mock.patch.object(REAL_PACK, 'catalog',
                                  mock.Mock(return_value={'repo': 'org/model'})):
            return app.image_info()

    def test_ready_pack_carries_no_problems(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        info = self._info(self._app(Path(tmp.name)), Path(tmp.name),
                          {'ready': True})
        self.assertTrue(info['ready'])
        self.assertIsNone(info['problems'])
        self.assertIsNone(info['pack_error'])

    def test_not_ready_surfaces_the_problems(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        problems = [{'file': 'a.safetensors', 'reason': 'size'},
                    {'file': 'b.safetensors', 'reason': 'drift'}]
        info = self._info(self._app(Path(tmp.name)), Path(tmp.name),
                          {'ready': False}, problems=problems)
        self.assertFalse(info['ready'])
        self.assertEqual(info['problems'], problems)
        self.assertIsNone(info['pack_error'])

    def test_pack_failure_is_logged_and_named(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        records = []
        fake_log = types.SimpleNamespace(
            record=lambda *a, **kw: records.append((a, kw)))
        with mock.patch.object(studio_diagnostics, 'LOG', fake_log):
            info = self._info(self._app(Path(tmp.name)), Path(tmp.name),
                              None, error=RuntimeError('ledger exploded'))
        self.assertFalse(info['ready'])
        self.assertEqual(info['pack_error'], 'RuntimeError: ledger exploded')
        self.assertTrue(any('readiness check failed' in a[2]
                            for a, _ in records if len(a) > 2))


class StartImageRefusalTests(unittest.TestCase):
    """The dispatch refusal carries image_info's evidence."""

    def _app(self, info):
        app = studio.Studio.__new__(studio.Studio)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        app.directory = Path(tmp.name)
        app.lock = threading.RLock()
        app.current = None
        app.image_current = None
        app.voice = types.SimpleNamespace(current=None)
        app.image_info = lambda: info
        return app

    def test_refusal_names_files_and_reasons(self):
        app = self._app(dict(
            ready=False, model=None, install={}, pack_error=None,
            problems=[{'file': 'a.safetensors', 'reason': 'drift'},
                      {'file': 'b.safetensors', 'reason': 'missing'}]))
        with self.assertRaises(ValueError) as caught:
            app.start_image({})
        message = str(caught.exception)
        self.assertIn('still downloading or needs repair', message)
        self.assertIn('a.safetensors (drift)', message)
        self.assertIn('b.safetensors (missing)', message)

    def test_refusal_names_a_pack_failure(self):
        app = self._app(dict(
            ready=False, model=None, install={}, problems=None,
            pack_error='KeyError: \'model_root\''))
        with self.assertRaises(ValueError) as caught:
            app.start_image({})
        self.assertIn("Pack check failed: KeyError: 'model_root'",
                      str(caught.exception))


if __name__ == '__main__':
    unittest.main()
