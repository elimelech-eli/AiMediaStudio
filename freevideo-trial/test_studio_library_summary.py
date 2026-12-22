"""Studio Library UI/sync surface tests (PR #23): list enrichment and
the summary() snapshot that /api/state carries for the Space Sync.

Temp dirs only (tempfile, never POSIX literals — PR #19's Windows CI
lesson). Files are tiny fake media; suffixes drive kind classification.
"""
import tempfile, unittest
from pathlib import Path

from studio_library import Library


class LibrarySummaryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / 'AiStudioMedia'
        self.library = Library(self.root)
        self.addCleanup(self.library.close)
        self.library.init()

    def stage(self, name, data):
        staged = self.root / 'library' / 'inbox' / name
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(data)
        return staged

    def ingest(self, name, data, **metadata):
        return self.library.ingest_file(self.stage(name, data), name,
                                        metadata)

    def test_list_assets_enriches_primary_and_relative_path(self):
        receipt = self.ingest('a.png', b'png-bytes-1', character='Nyxie')
        result = self.library.list_assets()
        self.assertEqual(result['total'], 1)
        asset = result['assets'][0]
        self.assertEqual(asset['id'], receipt['asset_id'])
        self.assertEqual(asset['path'], receipt['path'])
        self.assertEqual(asset['rel_path'],
                         'library/Nyxie/images/a.png')
        self.assertTrue((self.root / asset['rel_path']).is_file())

    def test_paths_agree_when_root_reached_through_alias(self):
        # Two spellings, one tree: the root is reached through an
        # alias (a symlink here; an 8.3 short name or a junction on
        # Windows), so its raw spelling differs from the resolved
        # one. The index stores canonical paths only (PR #40), so the
        # ingest receipt and the listing must agree anyway -- on the
        # Windows runner, whose %TEMP% carries the RUNNER~1 short
        # spelling, the raw receipt disagreed with the stored
        # location and the first test in this suite failed.
        import os
        import studio_library
        with tempfile.TemporaryDirectory() as tmp:
            real = Path(tmp) / 'real'
            real.mkdir()
            alias = Path(tmp) / 'alias'
            try:
                os.symlink(real, alias, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest('directory links unavailable here')
            library = Library(alias / 'AiStudioMedia')
            self.addCleanup(library.close)
            try:
                library.init()
                inbox = alias / 'AiStudioMedia' / 'library' / 'inbox'
                inbox.mkdir(parents=True, exist_ok=True)
                staged = inbox / 'a.png'
                staged.write_bytes(b'png-alias')
                receipt = library.ingest_file(staged, 'a.png',
                                              {'character': 'Nyxie'})
                self.assertEqual(
                    receipt['path'],
                    studio_library.canonical_path(receipt['path']))
                asset = library.list_assets()['assets'][0]
                self.assertEqual(asset['path'], receipt['path'])
                dupe_stage = inbox / 'b.png'
                dupe_stage.write_bytes(b'png-alias')
                dupe = library.ingest_file(dupe_stage, 'b.png',
                                            {'character': 'Nyxie'})
                self.assertTrue(dupe['duplicate'])
                self.assertEqual(dupe['path'], receipt['path'])
            finally:
                # Close before the TemporaryDirectory cleanup runs:
                # addCleanup fires only after this method returns, and
                # on Windows an open SQLite handle makes the rmtree of
                # library.db fail (WinError 32). close() is idempotent,
                # so the addCleanup backstop above stays harmless.
                library.close()

    def test_summary_counts_facets_and_assets(self):
        self.ingest('a.png', b'png-1', character='Nyxie',
                    keeper_status='keeper', dataset='nyxie-lora',
                    caption='rainbow hair portrait')
        self.ingest('b.mp4', b'mp4-1', character='Vixen')
        self.ingest('c.wav', b'wav-1', character='Nyxie')
        summary = self.library.summary()
        self.assertEqual(summary['total'], 3)
        self.assertEqual(summary['info']['assets'], 3)
        self.assertEqual(summary['by_kind'],
                         {'image': 1, 'video': 1, 'audio': 1})
        self.assertEqual(summary['by_character'],
                         {'Nyxie': 2, 'Vixen': 1})
        self.assertEqual(summary['by_state'], {'active': 3})
        self.assertEqual(summary['characters'], ['Nyxie', 'Vixen'])
        self.assertEqual(summary['datasets'], ['nyxie-lora'])
        self.assertEqual(len(summary['assets']), 3)
        for asset in summary['assets']:
            self.assertIn('rel_path', asset)
            self.assertTrue(asset['rel_path'])

    def test_summary_limit_caps_assets_not_total(self):
        for i in range(3):
            self.ingest(f'f{i}.png', f'bytes-{i}'.encode(),
                        character='Nyxie')
        summary = self.library.summary(limit=2)
        self.assertEqual(summary['total'], 3)
        self.assertEqual(len(summary['assets']), 2)

    def test_missing_asset_rel_path_is_none(self):
        receipt = self.ingest('gone.png', b'png-gone', character='Nyxie')
        Path(receipt['path']).unlink()
        self.library.rescan()
        asset = self.library.list_assets()['assets'][0]
        self.assertEqual(asset['state'], 'missing')
        self.assertIsNone(asset['rel_path'])


if __name__ == '__main__':
    unittest.main()
