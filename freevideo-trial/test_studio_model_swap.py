"""Tests for the Pluggable Models PR 1: registry generalization,
one-resident swap protocol, SDXL adapter surface, queue wiring.

Real construction throughout: the real CATALOG/registry code, the
real ModelResidency state machine, the real JobQueue. Residency is
exercised with lightweight fake adapters at the adapter boundary and
an injected VRAM probe (a real SDXL load is impossible before the
checkpoint approval point, and GPU testing is banned by house law);
the state machine, VRAM gating, readiness and fail-clean paths under
test are the production code paths, not mocks of them.
"""
import tempfile, threading, unittest
from pathlib import Path
from types import SimpleNamespace

from studio_models import CATALOG, Models, registry, registry_entry
from studio_model_swap import (ManagedAdapter, ModelResidency,
                               SdxlAdapter, SwapError, build_prompt)


class FakeAdapter:
    def __init__(self, ready_after_load=True, fail_load=None):
        self.loaded = None
        self.loads = []
        self.unloads = []
        self.ready_after_load = ready_after_load
        self.fail_load = fail_load

    def load(self, model_id, entry):
        self.loads.append(model_id)
        if self.fail_load:
            raise RuntimeError(self.fail_load)
        self.loaded = model_id

    def unload(self, model_id):
        self.unloads.append(model_id)
        if self.loaded == model_id:
            self.loaded = None

    def ready(self, model_id):
        return self.ready_after_load and self.loaded == model_id


def entry(adapter='fake', vram=2000):
    return {'adapter': adapter, 'vram_mib': vram, 'gpu_mib': vram}


class RegistryTests(unittest.TestCase):
    def test_every_entry_normalizes(self):
        rows = registry()
        self.assertEqual(len(rows), len(CATALOG))
        for row in rows:
            for key in ('id', 'kind', 'engine', 'adapter', 'paths',
                        'vram_mib', 'gpu_mib', 'precision', 'loader'):
                self.assertIn(key, row, row['id'])
            self.assertEqual(row['vram_mib'], row['gpu_mib'], row['id'])
            self.assertIn(row['kind'], ('image', 'video', 'voice',
                                         'vision', 'writing'))

    def test_legacy_entries_keep_consumers_shape(self):
        row = registry_entry('hermes-q4')
        self.assertEqual(row['kind'], 'writing')
        self.assertEqual(row['adapter'], 'writing')
        self.assertEqual(row['paths'],
                         ['Hermes-3-Llama-3.1-8B.Q4_K_M.gguf'])
        self.assertEqual(row['precision'], 'gguf-q4_k_m')
        qwen = registry_entry('image-qwen')
        self.assertEqual(qwen['kind'], 'image')
        self.assertEqual(qwen['adapter'], 'image')

    def test_sdxl_plugin_entries_catalogued_not_downloadable(self):
        ckpt = registry_entry('image-sdxl-checkpoint')
        self.assertEqual(ckpt['kind'], 'image')
        self.assertEqual(ckpt['adapter'], 'sdxl-diffusers')
        self.assertEqual(ckpt['precision'], 'fp16')
        self.assertEqual(ckpt['loader']['text_encoders'], 'cpu')
        self.assertIn('tags', ckpt['prompt_styles'])
        self.assertIn('ip-adapter-faceid', ckpt['components'])
        self.assertIn('controlnet-openpose', ckpt['components'])
        for mid in ('image-sdxl-checkpoint',
                    'image-sdxl-ipadapter-faceid',
                    'image-sdxl-controlnet-openpose'):
            self.assertTrue(CATALOG[mid].get('unsupported'), mid)
        with tempfile.TemporaryDirectory() as tmp:
            models = Models(Path(tmp))
            with self.assertRaisesRegex(ValueError, 'not selected'):
                models.plan('image-sdxl-checkpoint')

    def test_info_rows_are_additive(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Models(Path(tmp))
            rows = {r['id']: r for r in models.info()['catalog']}
            legacy = rows['hermes-q4']
            for key in ('id', 'engine', 'name', 'license', 'gpu_mib',
                        'installed', 'available', 'selected'):
                self.assertIn(key, legacy)
            for key in ('kind', 'adapter', 'vram_mib', 'precision',
                        'loader', 'paths'):
                self.assertIn(key, legacy)
            self.assertEqual(rows['image-sdxl-checkpoint']['engine'],
                             'image-sdxl')


class SwapProtocolTests(unittest.TestCase):
    def make(self, free=8000, **kw):
        adapter = FakeAdapter(**kw)
        residency = ModelResidency(adapters={'fake': adapter},
                                   probe=lambda: free)
        return residency, adapter

    def test_first_load_and_already_resident_no_reload(self):
        residency, adapter = self.make()
        report = residency.ensure('a', entry())
        self.assertTrue(report['swapped'])
        report = residency.ensure('a', entry())
        self.assertFalse(report['swapped'])
        self.assertEqual(adapter.loads, ['a'])

    def test_swap_unloads_old_then_loads_new(self):
        residency, adapter = self.make()
        residency.ensure('a', entry())
        residency.ensure('b', entry())
        self.assertEqual(adapter.unloads, ['a'])
        self.assertEqual(adapter.loads, ['a', 'b'])
        self.assertEqual(residency.resident, 'b')

    def test_unload_that_does_not_free_vram_fails_clean(self):
        residency, adapter = self.make()
        residency.ensure('a', entry())
        residency.probe = lambda: 1000  # VRAM never came back
        with self.assertRaisesRegex(SwapError, 'insufficient free VRAM'):
            residency.ensure('b', entry())
        self.assertEqual(adapter.loads, ['a'])  # b never loaded
        self.assertIsNone(residency.resident)

    def test_safety_margin_is_enforced(self):
        residency, adapter = self.make(free=2900)
        with self.assertRaisesRegex(SwapError, 'insufficient'):
            residency.ensure('a', entry(vram=2000))  # 2000+1024 > 2900
        self.assertEqual(adapter.loads, [])

    def test_load_failure_fails_clean(self):
        residency, adapter = self.make(fail_load='boom')
        with self.assertRaisesRegex(SwapError, 'load failed'):
            residency.ensure('a', entry())
        self.assertIsNone(residency.resident)

    def test_readiness_failure_unloads_and_fails_clean(self):
        residency, adapter = self.make(ready_after_load=False)
        with self.assertRaisesRegex(SwapError, 'readiness check failed'):
            residency.ensure('a', entry())
        self.assertEqual(adapter.unloads, ['a'])
        self.assertIsNone(residency.resident)

    def test_unknown_adapter_fails_clean(self):
        residency, _ = self.make()
        with self.assertRaisesRegex(SwapError, 'no adapter registered'):
            residency.ensure('a', entry(adapter='nope'))


class PromptStyleTests(unittest.TestCase):
    def test_tags_normalized(self):
        self.assertEqual(
            build_prompt('  red hair, , green eyes, red hair ,abs ',
                         'tags'),
            'red hair, green eyes, abs')

    def test_natural_passthrough(self):
        self.assertEqual(build_prompt('a  woman   smiling', 'natural'),
                         'a woman smiling')

    def test_unknown_style_rejected(self):
        with self.assertRaisesRegex(SwapError, 'unknown prompt style'):
            build_prompt('x', 'haiku')


class SdxlAdapterTests(unittest.TestCase):
    def test_no_checkpoint_installed_fails_clean(self):
        adapter = SdxlAdapter()
        with self.assertRaisesRegex(SwapError, 'not installed'):
            adapter.load('image-sdxl-checkpoint',
                         registry_entry('image-sdxl-checkpoint'))

    def test_missing_checkpoint_path_fails_clean(self):
        adapter = SdxlAdapter()
        with self.assertRaisesRegex(SwapError, 'path is missing'):
            adapter.load('x', {'paths': ['/no/such/checkpoint.safetensors'],
                               'loader': {}, 'components': {}})

    def test_generate_guards_identity_and_pose(self):
        adapter = SdxlAdapter()
        adapter.pipe = lambda **kw: SimpleNamespace(images=['img'])
        adapter.loaded = 'x'
        self.assertEqual(adapter.generate('a portrait'), 'img')
        self.assertEqual(
            adapter.generate('red hair, abs', style='tags'), 'img')
        with self.assertRaisesRegex(SwapError, 'IP-Adapter FaceID'):
            adapter.generate('x', reference_image='ref.png')
        with self.assertRaisesRegex(SwapError, 'OpenPose ControlNet'):
            adapter.generate('x', pose_image='pose.png')

    def test_managed_adapter_is_bookkeeping_only(self):
        adapter = ManagedAdapter()
        adapter.load('image-qwen', registry_entry('image-qwen'))
        self.assertTrue(adapter.ready('image-qwen'))
        adapter.unload('image-qwen')
        self.assertFalse(adapter.ready('image-qwen'))


class QueueSwapWiringTests(unittest.TestCase):
    def setUp(self):
        from workspace_store import WorkspaceStore
        from studio_queue import JobQueue
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name))
        self.w = self.store.create('Swap test')['id']
        self.launched = []
        hub = SimpleNamespace(store=self.store, gate=threading.RLock(),
                              reserved=False, instances={},
                              busy=lambda **kw: False)
        def start(engine, value):
            self.launched.append((engine, value))
        st = SimpleNamespace(
            chat=SimpleNamespace(stop=lambda: None),
            start=lambda v: start('video', v),
            start_image=lambda v: start('image', v),
            voice=SimpleNamespace(start=lambda v: start('voice', v),
                                  cancel=lambda: None),
            cancel=lambda: None, cancel_image=lambda: None,
            image_service=None)
        hub.studio = lambda w: st
        self.queue = JobQueue(hub)
        self.queue.available_gpu = lambda row: True

    def submit_image(self, **settings):
        value = dict(prompt='A portrait', **settings)
        return self.queue.enqueue(self.w, 'image', value)

    def test_job_without_model_id_dispatches_as_before(self):
        self.submit_image()
        self.queue.tick()
        self.assertEqual(len(self.launched), 1)

    def test_unknown_model_id_fails_clean_never_dispatches(self):
        row = self.submit_image(model_id='no-such-model')
        self.queue.tick()
        job = next(j for j in self.queue.doc['jobs']
                   if j['id'] == row['id'])
        self.assertEqual(job['status'], 'failed')
        self.assertIn('unknown model_id', job['message'])
        self.assertFalse(self.launched)

    def test_swap_failure_fails_clean_with_reason(self):
        self.submit_image(model_id='image-qwen')
        failing = SimpleNamespace(
            ensure=lambda mid, e: (_ for _ in ()).throw(
                SwapError('insufficient free VRAM for x')))
        self.queue.residency = failing
        self.queue.tick()
        job = self.queue.doc['jobs'][0]
        self.assertEqual(job['status'], 'failed')
        self.assertIn('Model swap failed', job['message'])
        self.assertFalse(self.launched)

    def test_verified_swap_dispatches(self):
        self.submit_image(model_id='image-qwen')
        seen = []
        self.queue.residency = SimpleNamespace(
            ensure=lambda mid, e: seen.append(mid))
        self.queue.tick()
        self.assertEqual(seen, ['image-qwen'])
        self.assertEqual(len(self.launched), 1)


if __name__ == '__main__':
    unittest.main()
