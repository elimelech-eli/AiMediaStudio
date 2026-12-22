"""Catalog contract: the shipped image_models.json must pass validate_catalog.

Regression (2026-12-21): the optional Chroma rows (components chroma_dit /
chroma_te / chroma_vae) were missing from the validator's component
allowlist, so a FRESH install died with PackError('invalid_catalog')
during FreeVideo engine setup -- the unified env never built and the
image pack, AI-Toolkit, OpenCV, InsightFace and PDF components all
degraded. Every update dodged it because engine setup is skipped when
the env already exists. This suite runs the REAL validator against the
REAL shipped catalog, plus negative controls so the validator keeps
its teeth.
"""
import copy
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path

IMAGE_GEN = Path(__file__).parent / 'FreeVideo/freevideo_engine/image_gen'


def _load_pack():
    """Exec image_pack.py with its heavy engine siblings stubbed.

    validate_catalog/catalog/rows/optional_rows are pure (json, re,
    pathlib, urllib); the module's sibling imports serve the download
    and install paths this suite never calls. Stubbing them keeps the
    catalog contract testable with the stdlib alone, in the spirit of
    test_lora.py's file-path loading.
    """
    pkg = types.ModuleType('catalogtest')
    pkg.__path__ = []
    gen = types.ModuleType('catalogtest.image_gen')
    gen.__path__ = []
    sys.modules.setdefault('catalogtest', pkg)
    sys.modules.setdefault('catalogtest.image_gen', gen)
    for name in ('disk_space', 'model_repair', 'network', 'provision'):
        stub = types.ModuleType(f'catalogtest.{name}')
        sys.modules.setdefault(f'catalogtest.{name}', stub)
        setattr(pkg, name, stub)
    locking = types.ModuleType('catalogtest.locking')
    locking.runtime_lock = None
    sys.modules.setdefault('catalogtest.locking', locking)
    setattr(pkg, 'locking', locking)
    monitoring = types.ModuleType('catalogtest.monitoring')
    monitoring.save = None
    sys.modules.setdefault('catalogtest.monitoring', monitoring)
    setattr(pkg, 'monitoring', monitoring)
    spec = importlib.util.spec_from_file_location(
        'catalogtest.image_gen.image_pack', IMAGE_GEN / 'image_pack.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PACK = _load_pack()
SPEC = json.loads((IMAGE_GEN / 'image_models.json').read_text(encoding='utf-8'))


class ShippedCatalogTest(unittest.TestCase):
    def test_shipped_catalog_validates(self):
        PACK.validate_catalog(copy.deepcopy(SPEC))

    def test_catalog_loader_reads_shipped_file(self):
        spec = PACK.catalog()
        self.assertEqual(spec['model_id'], SPEC['model_id'])

    def test_rows_and_optional_rows(self):
        self.assertEqual(len(PACK.rows()), len(SPEC['groups']['image']))
        optional = PACK.optional_rows()
        self.assertEqual(len(optional), len(SPEC['groups'].get('optional', [])))
        components = {row['component'] for row in optional}
        # The Chroma refine family is part of the shipped contract.
        self.assertTrue({'chroma_dit', 'chroma_te', 'chroma_vae'} <= components)
        # So is the Z-Image-Turbo family (catalogued + downloadable;
        # generation wiring is a separate engine step).
        self.assertTrue({'zimage_dit', 'zimage_te', 'zimage_vae'} <= components)
        zimage = [row for row in optional
                  if row['component'].startswith('zimage_')]
        self.assertEqual(len(zimage), 3)
        for row in zimage:
            self.assertIsNotNone(row['sha256'])
            self.assertTrue(row['sources'][0]['url'].startswith(
                'https://huggingface.co/Comfy-Org/Z-Image-Turbo/'))
        # The Chroma pipeline skeleton is vendored too: its upstream
        # repo is gated on HuggingFace, so its rows are the catalog's
        # one ModelScope-sourced family (see image_pack.validate_catalog).
        skeleton = [row for row in optional
                    if row['component'] == 'chroma_skeleton']
        self.assertEqual(len(skeleton), 12)
        for row in skeleton:
            self.assertIsNotNone(row['sha256'])
            self.assertEqual([s['id'] for s in row['sources']], ['modelscope'])
            self.assertTrue(row['sources'][0]['url'].startswith(
                'https://www.modelscope.cn/models/black-forest-labs/'
                'FLUX.1-schnell/resolve/master/'))
            self.assertTrue(row['file'].startswith('chroma/skeleton/'))


class ValidatorTeethTest(unittest.TestCase):
    def test_unknown_optional_component_rejected(self):
        spec = copy.deepcopy(SPEC)
        spec['groups']['optional'][0]['component'] = 'bogus'
        with self.assertRaises(PACK.PackError):
            PACK.validate_catalog(spec)

    def test_chroma_component_still_rejected_for_required_rows(self):
        spec = copy.deepcopy(SPEC)
        spec['groups']['image'][0]['component'] = 'chroma_dit'
        with self.assertRaises(PACK.PackError):
            PACK.validate_catalog(spec)

    def test_zimage_component_still_rejected_for_required_rows(self):
        spec = copy.deepcopy(SPEC)
        spec['groups']['image'][0]['component'] = 'zimage_dit'
        with self.assertRaises(PACK.PackError):
            PACK.validate_catalog(spec)

    def test_unpinned_required_hash_rejected(self):
        spec = copy.deepcopy(SPEC)
        spec['groups']['image'][0]['sha256'] = None
        with self.assertRaises(PACK.PackError):
            PACK.validate_catalog(spec)

    def _skeleton_row(self, spec):
        return next(row for row in spec['groups']['optional']
                    if row['component'] == 'chroma_skeleton')

    def test_skeleton_source_host_enforced(self):
        spec = copy.deepcopy(SPEC)
        row = self._skeleton_row(spec)
        row['sources'][0]['url'] = ('https://modelscope.cn/models/'
                                    'black-forest-labs/FLUX.1-schnell/'
                                    'resolve/master/model_index.json')
        with self.assertRaises(PACK.PackError):
            PACK.validate_catalog(spec)

    def test_skeleton_source_id_enforced(self):
        spec = copy.deepcopy(SPEC)
        row = self._skeleton_row(spec)
        row['sources'][0]['id'] = 'official'
        with self.assertRaises(PACK.PackError):
            PACK.validate_catalog(spec)

    def test_optional_row_with_two_sources_rejected(self):
        spec = copy.deepcopy(SPEC)
        row = spec['groups']['optional'][0]
        row['sources'] = row['sources'] + [dict(row['sources'][0])]
        with self.assertRaises(PACK.PackError):
            PACK.validate_catalog(spec)

    def test_community_row_with_modelscope_url_rejected(self):
        spec = copy.deepcopy(SPEC)
        row = spec['groups']['optional'][0]
        row['sources'][0]['url'] = ('https://www.modelscope.cn/models/'
                                    'lodestones/Chroma/resolve/master/'
                                    'ae.safetensors')
        with self.assertRaises(PACK.PackError):
            PACK.validate_catalog(spec)


if __name__ == '__main__':
    unittest.main()
