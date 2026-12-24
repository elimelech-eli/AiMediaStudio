"""PR #53 tests: audit visibility + the gate-origin guard fix.

Real paths throughout, per the Studio process rule: the activity
module runs against real temp directories; the auditor's main()
wiring runs end to end with only the heavy detector entry points
stubbed (the wiring -- registration, progress, events -- is the unit
under test, not the detectors); the origin guard is exercised over
real HTTP against the real Handler, following test_studio.py's
server pattern.
"""
import http.client, importlib.util, json, tempfile, threading, time
import unittest
from pathlib import Path
from unittest.mock import patch

import studio
import studio_audit_activity as activity
import studio_auditor as auditor
from studio_diagnostics import Diagnostics


class ActivityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'auditor'

    def tearDown(self):
        self.temp.cleanup()

    def test_lifecycle_start_update_finish(self):
        act = activity.Activity(self.root, 'audit', 'vexia',
                                'D:/shots/batch0')
        act.start()
        rows = activity.active_audits(self.root)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['kind'], 'audit')
        self.assertEqual(rows[0]['character'], 'vexia')
        self.assertEqual(rows[0]['folder'], 'D:/shots/batch0')
        self.assertEqual(rows[0]['phase'], 'starting')
        self.assertIsNone(rows[0]['progress'])
        act.update(phase='auditing', done=2, total=5)
        rows = activity.active_audits(self.root)
        self.assertEqual(rows[0]['phase'], 'auditing')
        self.assertEqual(rows[0]['progress'], {'done': 2, 'total': 5})
        act.finish(summary={'PASS': 5})
        self.assertEqual(activity.active_audits(self.root), [])

    def test_context_manager_marks_failed_on_exception(self):
        with self.assertRaises(RuntimeError):
            with activity.Activity(self.root, 'build-refs', 'nyxie',
                                   'refs-src'):
                raise RuntimeError('detector died')
        files = list(activity.activity_dir(self.root).glob('*.json'))
        self.assertEqual(len(files), 1)
        row = json.loads(files[0].read_text(encoding='utf-8'))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('detector died', row['error'])
        self.assertEqual(activity.active_audits(self.root), [])

    def test_stale_running_entry_is_pruned_not_shown(self):
        act = activity.Activity(self.root, 'audit', 'vexia', 'folder')
        act.start()
        row = json.loads(act.file.read_text(encoding='utf-8'))
        row['heartbeat_at'] = time.time() - activity.STALE_AFTER - 60
        act.file.write_text(json.dumps(row), encoding='utf-8')
        self.assertEqual(activity.active_audits(self.root), [])
        self.assertFalse(act.file.exists())

    def test_done_tombstone_expires(self):
        act = activity.Activity(self.root, 'audit', 'vexia', 'folder')
        act.start()
        act.finish()
        self.assertTrue(act.file.exists())
        self.assertEqual(activity.active_audits(self.root), [])
        row = json.loads(act.file.read_text(encoding='utf-8'))
        row['finished_at'] = time.time() - activity.DONE_RETENTION - 60
        act.file.write_text(json.dumps(row), encoding='utf-8')
        activity.active_audits(self.root)
        self.assertFalse(act.file.exists())

    def test_corrupt_and_foreign_files_are_ignored(self):
        folder = activity.activity_dir(self.root)
        folder.mkdir(parents=True)
        (folder / 'junk.json').write_text('not json', encoding='utf-8')
        (folder / 'other.json').write_text('{"x": 1}', encoding='utf-8')
        self.assertEqual(activity.active_audits(self.root), [])

    def test_unknown_kind_rejected(self):
        with self.assertRaises(ValueError):
            activity.Activity(self.root, 'video', 'vexia', 'folder')


class AuditorWiringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / 'auditor'
        self.logs = self.base / 'logs'
        self.shots = self.base / 'shots'
        self.shots.mkdir()
        (self.shots / 'a.png').write_bytes(b'x')
        (self.shots / 'b.png').write_bytes(b'x')

    def tearDown(self):
        self.temp.cleanup()

    def _events(self):
        return Diagnostics(self.logs).events()

    def _run_main(self, fake_folder):
        with patch.object(auditor, 'Diagnostics',
                          lambda: Diagnostics(self.logs)), \
                patch.object(auditor, '_maybe_relaunch',
                             lambda argv, root: None), \
                patch.object(auditor, 'audit_folder', fake_folder):
            return auditor.main([str(self.shots), '--character', 'vexia',
                                 '--out', str(self.base / 'ledger.json'),
                                 '--root', str(self.root)])

    def test_main_registers_activity_and_events(self):
        seen = {}

        def fake_folder(folder, character, out, root, threshold,
                        detectors=None, progress=None, semantic=True):
            progress('auditing', 1, 2)
            rows = activity.active_audits(root)
            seen['rows'] = rows
            return {'summary': {'total': 2, 'PASS': 1, 'FLAG': 1,
                                'FAIL': 0}}

        self.assertEqual(self._run_main(fake_folder), 0)
        # Mid-run the Studio would have seen exactly one WIP entry.
        self.assertEqual(len(seen['rows']), 1)
        self.assertEqual(seen['rows'][0]['character'], 'vexia')
        self.assertEqual(seen['rows'][0]['phase'], 'auditing')
        self.assertEqual(seen['rows'][0]['progress'],
                         {'done': 1, 'total': 2})
        # After the run: no longer active, tombstone says done.
        self.assertEqual(activity.active_audits(self.root), [])
        files = list(activity.activity_dir(self.root).glob('*.json'))
        self.assertEqual(len(files), 1)
        row = json.loads(files[0].read_text(encoding='utf-8'))
        self.assertEqual(row['status'], 'done')
        self.assertEqual(row['summary']['PASS'], 1)
        events = [e for e in self._events() if e['component'] == 'audit']
        self.assertEqual(len(events), 2)
        self.assertTrue(any('Audit started' in e['message']
                            for e in events))
        self.assertTrue(any('Audit finished' in e['message']
                            and 'PASS 1' in e['message']
                            for e in events))

    def test_main_failure_marks_activity_failed(self):
        def fake_folder(*args, **kwargs):
            raise RuntimeError('boom')

        with self.assertRaises(RuntimeError):
            self._run_main(fake_folder)
        files = list(activity.activity_dir(self.root).glob('*.json'))
        self.assertEqual(len(files), 1)
        row = json.loads(files[0].read_text(encoding='utf-8'))
        self.assertEqual(row['status'], 'failed')
        events = [e for e in self._events() if e['component'] == 'audit']
        self.assertTrue(any(e['level'] == 'error' for e in events))

    def test_no_activity_flag_skips_registration(self):
        def fake_folder(folder, character, out, root, threshold,
                        detectors=None, progress=None, semantic=True):
            return {'summary': {'total': 0, 'PASS': 0, 'FLAG': 0,
                                'FAIL': 0}}

        with patch.object(auditor, 'Diagnostics',
                          lambda: Diagnostics(self.logs)), \
                patch.object(auditor, '_maybe_relaunch',
                             lambda argv, root: None), \
                patch.object(auditor, 'audit_folder', fake_folder):
            code = auditor.main([str(self.shots), '--character', 'vexia',
                                 '--out', str(self.base / 'ledger.json'),
                                 '--root', str(self.root),
                                 '--no-activity'])
        self.assertEqual(code, 0)
        self.assertFalse(activity.activity_dir(self.root).exists())

    def test_audit_folder_reports_progress_and_writes_ledger(self):
        calls = []

        def fake_image(path, character, refs, detectors, threshold,
                       semantic_stage=None):
            return {'file': path.name, 'face_count': 1,
                    'identity_score': 0.9, 'person_count': 1,
                    'limbs': {'arms': 2, 'legs': 2},
                    'leg_torso_ratio': 1.5, 'hands': [],
                    'flags': [], 'verdict': 'PASS'}

        out = self.base / 'ledger.json'
        with patch.object(auditor, 'Detectors', lambda root: object()), \
                patch.object(auditor, 'audit_image', fake_image):
            ledger = auditor.audit_folder(
                self.shots, 'vexia', out, self.root, 0.4,
                progress=lambda ph, d, t: calls.append((ph, d, t)))
        self.assertEqual(calls, [('auditing', 0, 2), ('auditing', 1, 2)])
        self.assertEqual(ledger['summary']['total'], 2)
        self.assertTrue(out.is_file())

    @unittest.skipUnless(importlib.util.find_spec('cv2'),
                         'cv2 not installed in this environment')
    def test_build_refs_reports_progress(self):
        import cv2
        import numpy as np
        src = self.base / 'refs-src'
        src.mkdir()
        for name in ('one.png', 'two.png'):
            cv2.imwrite(str(src / name),
                        np.zeros((8, 8, 3), dtype=np.uint8))

        class FakeDetectors:
            def faces(self, image):
                return [{'bbox': (0, 0, 4, 4), 'confidence': 0.9,
                         'yaw': 0.0, 'embedding': [1.0, 0.0]}]

        calls = []
        result = auditor.build_refs(
            self.root, 'vexia', src, detectors=FakeDetectors(),
            progress=lambda ph, d, t: calls.append((ph, d, t)))
        self.assertEqual(result['references'], 2)
        self.assertEqual(calls, [('building-refs', 0, 2),
                                 ('building-refs', 1, 2)])


class PublicOriginTests(unittest.TestCase):
    def test_normalize_origin(self):
        self.assertEqual(studio._normalize_origin('https://Host.Example/'),
                         'https://host.example')
        self.assertEqual(studio._normalize_origin('https://h:8443'),
                         'https://h:8443')
        self.assertIsNone(studio._normalize_origin('https://h/path'))
        self.assertIsNone(studio._normalize_origin('ftp://h'))
        self.assertIsNone(studio._normalize_origin(''))
        self.assertIsNone(studio._normalize_origin(None))
        self.assertIsNone(studio._normalize_origin('not a url'))

    def test_public_origin_from_file_and_env_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'public-origin.json'
            file.write_text(json.dumps(
                {'origin': 'https://gate.example.ts.net'}),
                encoding='utf-8')
            with patch.object(studio, 'PUBLIC_ORIGIN_FILE', file), \
                    patch.object(studio, 'PUBLIC_ORIGIN_ENV', ''):
                studio._public_origin_cache.update(key=None, value=None)
                self.assertEqual(studio.public_origin(),
                                 'https://gate.example.ts.net')
                with patch.object(studio, 'PUBLIC_ORIGIN_ENV',
                                  'https://env.example.ts.net'):
                    self.assertEqual(studio.public_origin(),
                                     'https://env.example.ts.net')
            file.write_text('garbage', encoding='utf-8')
            with patch.object(studio, 'PUBLIC_ORIGIN_FILE', file), \
                    patch.object(studio, 'PUBLIC_ORIGIN_ENV', ''):
                studio._public_origin_cache.update(key=None, value=None)
                self.assertIsNone(studio.public_origin())


class GuardHttpTests(unittest.TestCase):
    """The gate-origin fix, proven over real HTTP (test_studio pattern)."""

    GATE = 'https://gate.example.ts.net'

    def setUp(self):
        # freevideo-trial/tmp is gitignored and absent in a fresh
        # checkout; it only existed when studio-warmup's suite won the
        # parallel race to create it. Create it deterministically.
        (studio.ROOT / 'tmp').mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=studio.ROOT / 'tmp')
        self.root = Path(self.temp.name)
        self.patches = [patch.object(studio, 'UPLOADS', self.root / 'uploads'),
                        patch.object(studio, 'JOBS', self.root / 'jobs'),
                        patch.object(studio, 'IMAGE_JOBS', self.root / 'image-jobs'),
                        patch.object(studio, 'VOICE_DATA', self.root / 'voices')]
        for p in self.patches:
            p.start()
        studio.UPLOADS.mkdir()
        studio.JOBS.mkdir()
        origin_file = self.root / 'public-origin.json'
        origin_file.write_text(json.dumps({'origin': self.GATE}),
                               encoding='utf-8')
        self.config = [patch.object(studio, 'PUBLIC_ORIGIN_FILE', origin_file),
                       patch.object(studio, 'PUBLIC_ORIGIN_ENV', '')]
        for p in self.config:
            p.start()
        studio._public_origin_cache.update(key=None, value=None)
        self.server = studio.ThreadingHTTPServer(('127.0.0.1', 0),
                                                 studio.Handler)
        self.server.studio = studio.Studio()
        self.port = self.server.server_address[1]
        self.port_patch = patch.object(studio, 'PORT', self.port)
        self.port_patch.start()
        threading.Thread(target=self.server.serve_forever,
                         daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.port_patch.stop()
        for p in self.config + self.patches:
            p.stop()
        self.temp.cleanup()

    def upload(self, origin=None, token=True):
        headers = {'X-Media-Kind': 'image', 'X-File-Extension': '.png'}
        if token:
            headers['X-Studio-Token'] = studio.TOKEN
        if origin is not None:
            headers['Origin'] = origin
        # Bounded timeout (hardened 2026-12-24): with no timeout a
        # stalled accept/read under parallel CI load hung until the
        # Node shim's own kill, failing the whole suite opaquely; a
        # 30s bound surfaces the stall as a diagnosable error instead.
        conn = http.client.HTTPConnection('127.0.0.1', self.port,
                                          timeout=30)
        conn.request('POST', '/api/upload', body=b'local-image',
                     headers=headers)
        response = conn.getresponse()
        status = response.status
        response.read()
        conn.close()
        return status

    def test_gate_origin_with_token_passes(self):
        self.assertEqual(self.upload(origin=self.GATE), 200)

    def test_gate_origin_without_token_rejected(self):
        self.assertEqual(self.upload(origin=self.GATE, token=False), 403)

    def test_arbitrary_origin_with_token_rejected(self):
        self.assertEqual(self.upload(origin='https://evil.example.com'),
                         403)

    def test_local_origin_unchanged(self):
        local = 'http://127.0.0.1:%d' % self.port
        self.assertEqual(self.upload(origin=local), 200)
        self.assertEqual(self.upload(origin=local, token=False), 403)

    def test_no_configured_origin_gate_stays_rejected(self):
        with patch.object(studio, 'PUBLIC_ORIGIN_FILE',
                          self.root / 'absent.json'):
            studio._public_origin_cache.update(key=None, value=None)
            self.assertEqual(self.upload(origin=self.GATE), 403)


class StateExposureTests(unittest.TestCase):
    def test_active_audits_helper_reads_auditor_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspaces = Path(tmp)
            act = activity.Activity(workspaces / 'auditor', 'audit',
                                    'vexia', 'folder')
            act.start()
            with patch.object(studio, 'WORKSPACES', workspaces):
                rows = studio._active_audits()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['character'], 'vexia')
            act.finish()


if __name__ == '__main__':
    unittest.main()
