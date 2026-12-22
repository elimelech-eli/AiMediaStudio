"""Studio Library tests: DB lifecycle, ingest dedup, rescan reconcile,
two-stage delete, kill switch, and library_root config resolution.

Temp dirs only (tempfile, never POSIX literals — see PR #19's Windows
CI lesson). ffmpeg probing is incidental here: files are tiny fake
media whose suffixes drive kind classification; probe failures leave
fields None by design and never fail indexing.
"""
import os, tempfile, unittest
from pathlib import Path
from unittest import mock

import studio_library
from studio_library import Library


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / 'AiStudioMedia'
        self.library = Library(self.root)
        self.addCleanup(self.library.close)

    def stage(self, name, data):
        staged = self.root / 'library' / 'inbox' / name
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(data)
        return staged

    def test_db_autocreate_and_idempotent_reinit(self):
        info = self.library.init()
        self.assertTrue((self.root / 'library.db').is_file())
        self.assertEqual(info['assets'], 0)
        self.library.init()
        again = self.library.init()
        self.assertEqual(again['schema_version'],
                         studio_library.SCHEMA_VERSION)
        self.assertEqual(again['assets'], 0)

    def test_ingest_places_in_taxonomy_with_metadata(self):
        self.library.init()
        receipt = self.library.ingest_file(
            self.stage('a.png', b'png-bytes-1'), 'a.png',
            {'character': 'Nyxie', 'keeper_status': 'keeper',
             'caption': 'red dress closeup', 'dataset': 'nyxie-v1'})
        self.assertFalse(receipt['duplicate'])
        placed = Path(receipt['path'])
        self.assertTrue(placed.is_file())
        # A dataset-tagged ingest files into datasets/<character>/.
        self.assertEqual(placed.parent.name, 'Nyxie')
        self.assertEqual(placed.parent.parent.name, 'datasets')
        asset = self.library.get_asset(receipt['asset_id'])
        self.assertEqual(asset['character'], 'Nyxie')
        self.assertEqual(asset['keeper_status'], 'keeper')
        self.assertEqual(asset['dataset'], 'nyxie-v1')
        found = self.library.list_assets(search='dress')
        self.assertEqual(found['total'], 1)

    def test_ingest_dedup_returns_existing_without_second_copy(self):
        self.library.init()
        first = self.library.ingest_file(
            self.stage('a.png', b'same-bytes'), 'a.png',
            {'character': 'Nyxie'})
        second = self.library.ingest_file(
            self.stage('b.png', b'same-bytes'), 'b.png',
            {'character': 'Nyxie'})
        self.assertTrue(second['duplicate'])
        self.assertEqual(second['asset_id'], first['asset_id'])
        self.assertEqual(second['path'], first['path'])
        images = list((self.root / 'library' / 'Nyxie' / 'images')
                      .glob('*.png'))
        self.assertEqual(len(images), 1)
        self.assertEqual(self.library.info()['assets'], 1)

    def test_rescan_adopt_vanish_relink(self):
        self.library.init()
        loose = self.root / 'library' / 'inbox' / 'loose.png'
        loose.write_bytes(b'loose-bytes')
        counts = self.library.rescan()
        self.assertEqual(counts['adopted'], 1)
        asset = self.library.list_assets()['assets'][0]
        moved = self.root / 'library' / 'inbox' / 'moved.png'
        loose.rename(moved)
        counts = self.library.rescan()
        self.assertGreaterEqual(counts['relinked'], 1)
        asset = self.library.get_asset(asset['id'])
        paths = {loc['path'] for loc in asset['locations'] if loc['present']}
        # Locations are canonical since PR #40, so the expectation is
        # stated in the index's spelling (as in the rescan tests
        # below): str(moved) is this test's own raw spelling of the
        # root, which no library code can own, and it names a
        # different string than the stored location whenever the two
        # spellings of the temp tree diverge (Windows 8.3).
        self.assertIn(studio_library.canonical_path(moved), paths)
        moved.unlink()
        counts = self.library.rescan()
        self.assertGreaterEqual(counts['vanished'], 1)
        asset = self.library.get_asset(asset['id'])
        self.assertEqual(asset['state'], 'missing')

    def test_rescan_heals_stale_location_when_file_in_tree(self):
        # The 2026-12-22 rot in miniature: the asset's only recorded
        # location is a dead pre-move spelling, while the file itself
        # sits in the library tree. Rescan must return the row to
        # active with the correct path -- 'missing' may only mean the
        # file is genuinely absent.
        self.library.init()
        receipt = self.library.ingest_file(
            self.stage('keeper.png', b'keeper-bytes'), 'keeper.png',
            {'character': 'Nyxie', 'keeper_status': 'keeper'})
        asset_id = receipt['asset_id']
        real = Path(receipt['path'])
        conn = self.library._connect()
        conn.execute('UPDATE locations SET path=? WHERE asset_id=?',
                     (str(self.root / 'library' / 'old-layout' / 'gone.png'),
                      asset_id))
        conn.commit()
        counts = self.library.rescan()
        asset = self.library.get_asset(asset_id)
        self.assertEqual(asset['state'], 'active')
        present = {loc['path'] for loc in asset['locations']
                   if loc['present']}
        self.assertEqual(present, {studio_library.canonical_path(real)})
        self.assertGreaterEqual(counts['relinked'], 1)

    def test_rescan_reconciles_job_outputs_via_scan_roots(self):
        # Job outputs live under the workspaces tree (data root), not
        # the library root. After a tree move their stored location is
        # a dead string; only a rescan that also walks the workspaces
        # root can heal them by hash.
        self.library.init()
        workspaces = Path(self._tmp.name) / 'data' / 'media-workspaces'
        job_dir = workspaces / 'free-work' / 'jobs' / 'job1'
        job_dir.mkdir(parents=True)
        output = job_dir / 'out.png'
        output.write_bytes(b'job-output-bytes')
        asset, _new = self.library.index_file(output, 'studio-data')
        moved = workspaces / 'free-work-moved'
        (workspaces / 'free-work').rename(moved)
        counts = self.library.rescan()
        self.assertEqual(self.library.get_asset(asset['id'])['state'],
                         'missing')
        counts = self.library.rescan(scan_roots=[workspaces])
        healed = self.library.get_asset(asset['id'])
        self.assertEqual(healed['state'], 'active')
        present = {loc['path'] for loc in healed['locations']
                   if loc['present']}
        self.assertEqual(present, {studio_library.canonical_path(
            moved / 'jobs' / 'job1' / 'out.png')})
        self.assertGreaterEqual(counts['relinked'], 1)

    def test_rescan_follows_linked_subtree(self):
        # A subtree reached only through a directory link (junction)
        # must still be walked: with followlinks off, os.walk lists
        # the link but never descends, and the asset behind it rots
        # as 'missing' while its file serves fine by direct path.
        self.library.init()
        vault = Path(self._tmp.name) / 'vault'
        vault.mkdir()
        kept = vault / 'linked.png'
        kept.write_bytes(b'linked-bytes')
        asset, _new = self.library.index_file(kept, 'studio-data')
        link = self.root / 'library' / 'vault-link'
        try:
            os.symlink(vault, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest('directory links unavailable on this platform')
        moved = Path(self._tmp.name) / 'vault-moved'
        vault.rename(moved)
        link.unlink()
        try:
            os.symlink(moved, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest('directory links unavailable on this platform')
        counts = self.library.rescan()
        healed = self.library.get_asset(asset['id'])
        self.assertEqual(healed['state'], 'active')
        present = {loc['path'] for loc in healed['locations']
                   if loc['present']}
        self.assertEqual(present, {studio_library.canonical_path(
            moved / 'linked.png')})
        self.assertGreaterEqual(counts['relinked'], 1)

    def test_rescan_consolidate_copies_and_keeps_original(self):
        self.library.init()
        external = Path(self._tmp.name) / 'elsewhere'
        external.mkdir()
        source = external / 'clip.mp4'
        source.write_bytes(b'video-bytes')
        counts = self.library.rescan(extra_folder=external,
                                     mode='consolidate',
                                     character='Vixen')
        self.assertEqual(counts['adopted'], 1)
        self.assertTrue(source.is_file())
        assets = self.library.list_assets(kind='video')['assets']
        self.assertEqual(len(assets), 1)
        placed = Path(self.library.get_asset(
            assets[0]['id'])['locations'][0]['path'])
        self.assertTrue(placed.is_file())
        self.assertIn('vixen', str(placed).lower())

    def test_two_stage_delete_trash_restore_purge(self):
        self.library.init()
        receipt = self.library.ingest_file(
            self.stage('a.png', b'delete-me'), 'a.png',
            {'character': 'Nyxie'})
        asset_id = receipt['asset_id']
        placed = Path(receipt['path'])
        trashed = self.library.trash_asset(asset_id)
        self.assertEqual(trashed['state'], 'trashed')
        self.assertFalse(placed.exists())
        trash_files = list((self.root / 'trash').glob('*'))
        self.assertEqual(len(trash_files), 1)
        restored = self.library.restore_asset(asset_id)
        self.assertEqual(restored['state'], 'active')
        self.assertTrue(Path(restored['locations'][0]['path']).is_file())
        self.library.trash_asset(asset_id)
        result = self.library.purge_asset(asset_id)
        self.assertTrue(result['purged'])
        self.assertEqual(list((self.root / 'trash').glob('*')), [])
        self.assertEqual(self.library.info()['assets'], 0)
        with self.assertRaises(ValueError):
            self.library.get_asset(asset_id)

    def test_update_and_move_through_index(self):
        self.library.init()
        receipt = self.library.ingest_file(
            self.stage('a.png', b'move-me'), 'a.png',
            {'character': 'Nyxie'})
        updated = self.library.update_asset(
            receipt['asset_id'], {'keeper_status': 'keeper',
                                  'caption': 'new caption'})
        self.assertEqual(updated['keeper_status'], 'keeper')
        moved = self.library.move_asset(receipt['asset_id'],
                                        character='Vexia')
        path = Path(moved['locations'][0]['path'])
        self.assertTrue(path.is_file())
        self.assertIn('vexia', str(path).lower())

    def test_kill_switch_disables_hook(self):
        self.library.init()
        target = Path(self._tmp.name) / 'out.png'
        target.write_bytes(b'x')
        with mock.patch.object(studio_library, 'default_library',
                               lambda: self.library):
            row = {'status': 'completed', 'id': 'job1', 'settings': {}}
            result = studio_library.index_job_output(row, target)
            self.assertIs(result, row)
            self.assertIn('library', row)
            self.assertEqual(self.library.info()['assets'], 1)
        with mock.patch.dict(os.environ, {'STUDIO_LIBRARY': 'off'}):
            self.assertFalse(studio_library.enabled())
            row2 = {'status': 'completed', 'id': 'job2', 'settings': {}}
            studio_library.index_job_output(row2, target)
            self.assertNotIn('library', row2)
            self.assertNotIn('library_error', row2)


class LibraryConfigTests(unittest.TestCase):
    def test_library_root_config_env_and_default(self):
        from studio_config import resolve_paths
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / 'AiStudio'
            media = Path(tmp) / 'AiStudioMedia'
            resolved = resolve_paths({}, app_hint=app,
                                     config={'library_root': str(media)},
                                     config_path=None)
            self.assertEqual(resolved.library_root, media)
            env = {'STUDIO_LIBRARY_ROOT': str(Path(tmp) / 'Elsewhere')}
            resolved = resolve_paths(env, app_hint=app,
                                     config={'library_root': str(media)},
                                     config_path=None)
            self.assertEqual(resolved.library_root,
                             Path(tmp) / 'Elsewhere')
            resolved = resolve_paths({}, app_hint=app, config={},
                                     config_path=None)
            self.assertEqual(resolved.library_root,
                             app.parent / 'AiStudioMedia')
            self.assertEqual(resolved.resolved_library_root,
                             resolved.library_root)

    def test_library_root_bom_config_file(self):
        # A studio.local.json hand-edited in PowerShell carries a BOM;
        # the library key must survive the same utf-8-sig read as the
        # rest of the config (PR #21).
        import json
        from studio_config import resolve_paths
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / 'AiStudio'
            app.mkdir()
            media = Path(tmp) / 'AiStudioMedia'
            (app / 'studio.local.json').write_bytes(
                b'\xef\xbb\xbf' + json.dumps(
                    {'library_root': str(media)}).encode())
            resolved = resolve_paths({}, app_hint=app)
            self.assertEqual(resolved.library_root, media)


if __name__ == '__main__':
    unittest.main()
