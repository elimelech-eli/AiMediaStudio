"""studio_config: BOM tolerance and config-load failure behaviour.

Windows PowerShell's Set-Content -Encoding UTF8 writes a UTF-8 BOM by
default, so a studio.local.json hand-edited in PowerShell used to brick
startup with "Unexpected UTF-8 BOM" (json.loads under plain utf-8).
_load_config reads utf-8-sig, which accepts both. These tests pin that:
a BOM'd config loads and resolves, a plain config still loads, and a
genuinely broken config still fails loud (never a silent fallback to
defaults, which could point Studio at an empty data root).
"""
import json, tempfile, unittest
from pathlib import Path

import studio_config


def _write_config(app_dir, payload, bom=False):
    raw = json.dumps(payload).encode('utf-8')
    if bom:
        raw = b'\xef\xbb\xbf' + raw
    path = Path(app_dir) / studio_config.CONFIG_NAME
    path.write_bytes(raw)
    return path


class LoadConfigTests(unittest.TestCase):
    def test_plain_utf8_config_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_config(tmp, {'dataRoot': 'D:\\StudioData'})
            self.assertEqual(studio_config._load_config(path)['dataRoot'],
                             'D:\\StudioData')

    def test_bom_config_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_config(tmp, {'dataRoot': 'D:\\StudioData'}, bom=True)
            config = studio_config._load_config(path)
            self.assertEqual(config['dataRoot'], 'D:\\StudioData')

    def test_bom_config_resolves_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_root = str(Path(tmp) / 'data')
            _write_config(tmp, {'dataRoot': data_root}, bom=True)
            resolved = studio_config.resolve_paths(env={}, app_hint=Path(tmp))
            self.assertEqual(str(resolved.data_root), data_root)
            self.assertEqual(str(resolved.workspaces_root),
                             str(Path(data_root) / 'media-workspaces'))

    def test_invalid_json_still_fails_loud(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / studio_config.CONFIG_NAME
            path.write_bytes(b'\xef\xbb\xbf{not json')
            with self.assertRaises(ValueError) as ctx:
                studio_config._load_config(path)
            self.assertIn('Cannot read', str(ctx.exception))

    def test_non_object_config_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_config(tmp, ['not', 'an', 'object'], bom=True)
            with self.assertRaises(ValueError):
                studio_config._load_config(path)


class ResolveDefaultsTests(unittest.TestCase):
    """INSTALL_FIXLIST #11: the separated standard layout.

    Fresh install (no env, no config, no legacy marker): engine data
    defaults to <app>/data, and the library root defaults to the
    sibling AiStudioMedia folder -- two different roots, so a
    library rescan walks media only. A configured data_root is still
    respected exactly, and the legacy in-tree marker still wins.
    """

    def _resolve(self, app):
        return studio_config.resolve_paths(
            env={}, app_hint=app, config={}, config_path=None,
            is_dir=lambda p: False)

    def test_fresh_default_data_root_is_under_the_app(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / 'AiStudio'
            resolved = self._resolve(app)
            self.assertEqual(Path(resolved.data_root), app / 'data')

    def test_fresh_default_library_root_is_the_sibling_media_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / 'AiStudio'
            resolved = self._resolve(app)
            self.assertEqual(Path(resolved.resolved_library_root),
                             Path(tmp) / 'AiStudioMedia')
            self.assertNotEqual(Path(resolved.data_root),
                                Path(resolved.resolved_library_root))

    def test_configured_data_root_still_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / 'AiStudio'
            custom = Path(tmp) / 'Elsewhere'
            resolved = studio_config.resolve_paths(
                env={}, app_hint=app, config={'data_root': str(custom)},
                config_path=None, is_dir=lambda p: False)
            self.assertEqual(Path(resolved.data_root), custom)

    def test_legacy_marker_still_selects_in_tree_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / 'AiStudio'
            resolved = studio_config.resolve_paths(
                env={}, app_hint=app, config={}, config_path=None,
                is_dir=lambda p: Path(p) == app / 'media-workspaces')
            self.assertEqual(Path(resolved.data_root), app)
            self.assertTrue(resolved.legacy_data)


if __name__ == '__main__':
    unittest.main()
