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
import io, json, tempfile, threading, unittest
from pathlib import Path
from types import SimpleNamespace

from studio_models import CATALOG, Models, registry, registry_entry
from studio_model_swap import (FACEID_CLIP_COMPONENT,
                               FACEID_LORA, FACEID_LORA_ADAPTER,
                               FACEID_PROJECTION_NONE,
                               FACEID_PROJECTION_PLAIN,
                               FACEID_PROJECTION_PLUS, FACEID_WEIGHT,
                               TRAINED_LORA_ADAPTER,
                               ManagedAdapter, ModelResidency,
                               SdxlAdapter, SwapError,
                               _align_clip_embeds_hook,
                               assert_kohya_lora_dialect, build_prompt,
                               clip_encoder_folder, faceid_clip_embeds,
                               faceid_embeds_entry,
                               faceid_plain_projection_spec,
                               ip_adapter_target, safetensors_keys)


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


def entry(adapter='fake', vram=2000, **kw):
    row = {'adapter': adapter, 'vram_mib': vram, 'gpu_mib': vram}
    row.update(kw)
    return row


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

    def test_wan_row_declares_its_own_safety_margin(self):
        # The per-row margin must survive registry resolution --
        # the queue's ensure() reads the RESOLVED entry, so a
        # catalog field that normalization drops would be a
        # silent no-op (the exact failure shape this pins).
        row = registry_entry('video-wan22-ti2v-5b')
        self.assertEqual(row['safety_mib'], 512)
        self.assertIsNone(registry_entry('hermes-q4')['safety_mib'])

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

    def test_sdxl_content_pack_entries_pinned_and_installable(self):
        # Eli's approval-point decision (2026-12-24): TEST BOTH
        # checkpoints. Both rows are pinned and plan()/install()
        # accept them; the 'unsupported' refusal is lifted for the
        # SDXL content pack only -- every other unsupported row
        # stays refused (asserted at the end, and by
        # test_studio_models for install()).
        for mid in ('image-sdxl-realvis', 'image-sdxl-pony'):
            row = registry_entry(mid)
            self.assertEqual(row['kind'], 'image', mid)
            self.assertEqual(row['adapter'], 'sdxl-diffusers', mid)
            self.assertEqual(row['precision'], 'fp16', mid)
            self.assertEqual(row['loader']['text_encoders'], 'cpu', mid)
            self.assertIn('tags', row['prompt_styles'], mid)
            self.assertIn('ip-adapter-faceid', row['components'], mid)
            self.assertIn('controlnet-openpose', row['components'],
                          mid)
            self.assertFalse(CATALOG[mid].get('unsupported'), mid)
            self.assertTrue(CATALOG[mid].get('revision'), mid)
            self.assertTrue(CATALOG[mid].get('file'), mid)
        pony = registry_entry('image-sdxl-pony')
        self.assertEqual(pony['loader'].get('clip_skip'), 2)
        self.assertEqual(pony['prompt_defaults']['style'], 'tags')
        self.assertIn('score_9', pony['prompt_defaults']['prefix'])
        realvis = registry_entry('image-sdxl-realvis')
        self.assertEqual(realvis['prompt_defaults']['style'],
                         'natural')
        self.assertNotIn('clip_skip', realvis['loader'])
        for mid in ('image-sdxl-ipadapter-faceid',
                    'image-sdxl-controlnet-openpose'):
            self.assertFalse(CATALOG[mid].get('unsupported'), mid)
            self.assertTrue(CATALOG[mid].get('revision'), mid)
        with tempfile.TemporaryDirectory() as tmp:
            models = Models(Path(tmp))
            with self.assertRaisesRegex(ValueError, 'GGUF'):
                models.plan('video-h3-flash-gguf')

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
            self.assertEqual(rows['image-sdxl-realvis']['engine'],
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

    def test_entry_safety_mib_overrides_the_global_margin(self):
        # The Wan disease (2026-12-27): footprint 6800 + the
        # global 1024 = 7824 -- all but 368 MiB of an 8 GB card,
        # which a live desktop cannot reliably give (measured
        # gate failures at 7574 / 7785 / 7646 MiB free, one by
        # 39 MiB). A row declaring its own safety_mib is gated
        # on THAT margin, and the refusal names it.
        residency, adapter = self.make(free=6800 + 512 - 1)
        with self.assertRaisesRegex(SwapError, 'safety 512'):
            residency.ensure('a', entry(vram=6800, safety_mib=512))
        self.assertEqual(adapter.loads, [])
        residency, adapter = self.make(free=6800 + 512)
        residency.ensure('a', entry(vram=6800, safety_mib=512))
        self.assertEqual(adapter.loads, ['a'])

    def test_entry_without_safety_mib_keeps_the_global_margin(self):
        # Side by side: a row declaring nothing is gated on the
        # residency-wide 1024 exactly as before this change.
        residency, adapter = self.make(free=2000 + 1024 - 1)
        with self.assertRaisesRegex(SwapError, 'insufficient'):
            residency.ensure('a', entry(vram=2000))
        self.assertEqual(adapter.loads, [])
        residency, adapter = self.make(free=2000 + 1024)
        residency.ensure('a', entry(vram=2000))
        self.assertEqual(adapter.loads, ['a'])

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

    def test_declared_prefix_prepended_in_tags_mode(self):
        prefix = 'score_9, score_8_up, score_7_up'
        self.assertEqual(
            build_prompt('red hair, abs', 'tags', prefix=prefix),
            'score_9, score_8_up, score_7_up, red hair, abs')
        # Already present (or partly): never duplicated.
        self.assertEqual(
            build_prompt('score_9, red hair', 'tags', prefix=prefix),
            'score_9, score_8_up, score_7_up, red hair')
        # The prefix is a tags-mode option only; natural is untouched.
        self.assertEqual(
            build_prompt('a woman smiling', 'natural', prefix=prefix),
            'a woman smiling')


class SdxlAdapterTests(unittest.TestCase):
    def test_no_checkpoint_installed_fails_clean(self):
        adapter = SdxlAdapter()
        with self.assertRaisesRegex(SwapError, 'not installed'):
            adapter.load('image-sdxl-realvis',
                         {'paths': [], 'loader': {}, 'components': {}})
        with self.assertRaisesRegex(SwapError, 'path is missing'):
            adapter.load('image-sdxl-realvis',
                         registry_entry('image-sdxl-realvis'))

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


# --- Content pack (2026-12-24): pinned plans, generation-time
# resolution, adapter prompt defaults. All offline: plan() runs
# against canned HF manifests carrying the values verified from the
# real repos on 2026-12-24; installs are stub files in a temp data
# tree (right names, content irrelevant); no downloads, no GPU.

REALVIS_META = {'sha': 'ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc',
                'siblings': [
                    {'rfilename': 'RealVisXL_V5.0_fp16.safetensors',
                     'lfs': {'size': 6938065488,
                             'sha256': '6a35a7855770ae9820a3c931d4964c3817b6d9e3c6f9c4dabb5b3a94e5643b80'}},
                    {'rfilename': 'RealVisXL_V5.0_fp32.safetensors',
                     'lfs': {'size': 13875783240,
                             'sha256': '49527024b637885df831335102f0b167f40ebb0c6b7599fab585c7fdc98a007b'}},
                    {'rfilename': 'model_index.json', 'size': 708,
                     'blobId': 'a' * 40}]}
PONY_META = {'sha': '5ec9c05863255568f1b59753e3838107befaa712',
             'siblings': [
                 {'rfilename': 'v6.safetensors',
                  'lfs': {'size': 6938041050,
                          'sha256': '67ab2fd8ec439a89b3fedb15cc65f54336af163c7eb5e4f2acc98f090a29b0b3'}},
                 {'rfilename': 'README.md', 'size': 39,
                  'blobId': 'b' * 40}]}
FACEID_META = {'sha': '43907e6f44d079bf1a9102d9a6e56aef7a219bae',
               'siblings': [
                   {'rfilename': 'ip-adapter-faceid-plusv2_sdxl.bin',
                    'lfs': {'size': 1487555181,
                            'sha256': 'c6945d82b543700cc3ccbb98d363b837e9c596281607857c74b713a876daf5fb'}},
                   {'rfilename': 'ip-adapter-faceid-plusv2_sdxl_lora.safetensors',
                    'lfs': {'size': 371842896,
                            'sha256': 'f24b4bb2dad6638a09c00f151cde84991baf374409385bcbab53c1871a30cb7b'}},
                   {'rfilename': 'ip-adapter-faceid_sdxl.bin',
                    'lfs': {'size': 1071149741,
                            'sha256': 'f455fed24e207c878ec1e0466b34a969d37bab857c5faa4e8d259a0b4ff63d7e'}},
                   {'rfilename': 'ip-adapter-faceid-plus_sd15.bin',
                    'lfs': {'size': 156558503,
                            'sha256': '252fb53e0d018489d9e7f9b9e2001a52ff700e491894011ada7cfb471e0fadf2'}}]}
CONTROLNET_META = {'sha': '1db673ed3dad75181fcf2e24f827597fe34e97b7',
                   'siblings': [
                       {'rfilename': 'diffusion_pytorch_model.bin',
                        'lfs': {'size': 5004438321,
                                'sha256': '7bbc89bdf2c4176ec58c65b0dbd9106976eb6d784ea65c3c1fb9a3f3fb62f922'}},
                       {'rfilename': 'config.json', 'size': 1235,
                        'blobId': 'c' * 40},
                       {'rfilename': 'OpenPoseXL2.safetensors',
                        'lfs': {'size': 5004167829,
                                'sha256': '5a4b928cb1e93748217900cb66d4135bf70d932d2924232f925910fad9e43a92'}},
                       {'rfilename': 'control-lora-openposeXL2-rank256.safetensors',
                        'lfs': {'size': 774423024,
                                'sha256': '8afa079285bf9384eaf8f6322884cb4f24bbe405da490f91f5540d3bff585e75'}}]}


class FakeHF:
    """Canned HF API opener: plan()'s fetch_json reads the manifest
    exactly as it would from huggingface.co; no network, no bytes
    of model data ever move."""

    def __init__(self, meta):
        self.meta = meta

    def open(self, url, timeout=30):
        return io.BytesIO(json.dumps(self.meta).encode())


class ContentPackPlanTests(unittest.TestCase):
    def plan(self, mid, meta):
        with tempfile.TemporaryDirectory() as tmp:
            models = Models(Path(tmp), opener=FakeHF(meta))
            return models.plan(mid)

    def test_realvis_plan_is_the_pinned_fp16_file_only(self):
        plan = self.plan('image-sdxl-realvis', REALVIS_META)
        self.assertEqual(plan['revision'],
                         'ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc')
        self.assertEqual([f['file'] for f in plan['files']],
                         ['RealVisXL_V5.0_fp16.safetensors'])
        self.assertEqual(plan['bytes'], 6938065488)
        self.assertEqual(
            plan['files'][0]['sha256'],
            '6a35a7855770ae9820a3c931d4964c3817b6d9e3c6f9c4dabb5b3a94e'
            '5643b80')

    def test_pony_plan_is_the_pinned_author_repo_file(self):
        plan = self.plan('image-sdxl-pony', PONY_META)
        self.assertEqual(plan['revision'],
                         '5ec9c05863255568f1b59753e3838107befaa712')
        self.assertEqual([f['file'] for f in plan['files']],
                         ['v6.safetensors'])
        self.assertEqual(plan['bytes'], 6938041050)

    def test_faceid_plan_is_exactly_the_two_component_files(self):
        plan = self.plan('image-sdxl-ipadapter-faceid', FACEID_META)
        self.assertEqual({f['file'] for f in plan['files']},
                         {'ip-adapter-faceid-plusv2_sdxl.bin',
                          'ip-adapter-faceid-plusv2_sdxl_lora.safetensors'})
        self.assertEqual(plan['bytes'], 1487555181 + 371842896)

    def test_controlnet_plan_is_exactly_config_plus_weights(self):
        plan = self.plan('image-sdxl-controlnet-openpose',
                         CONTROLNET_META)
        self.assertEqual({f['file'] for f in plan['files']},
                         {'diffusion_pytorch_model.bin', 'config.json'})
        self.assertEqual(plan['bytes'], 5004438321 + 1235)

    def test_missing_pinned_file_fails_the_plan(self):
        meta = {'sha': CONTROLNET_META['sha'],
                'siblings': [s for s in CONTROLNET_META['siblings']
                             if s['rfilename'] != 'config.json']}
        with tempfile.TemporaryDirectory() as tmp:
            models = Models(Path(tmp), opener=FakeHF(meta))
            with self.assertRaisesRegex(ValueError,
                                        'Pinned files missing'):
                models.plan('image-sdxl-controlnet-openpose')

    def test_whole_pack_download_size_is_known(self):
        # The number Eli sees before deploy: sum of the four pinned
        # plans (both checkpoints + FaceID + ControlNet).
        total = 0
        for mid, meta in (('image-sdxl-realvis', REALVIS_META),
                          ('image-sdxl-pony', PONY_META),
                          ('image-sdxl-ipadapter-faceid', FACEID_META),
                          ('image-sdxl-controlnet-openpose',
                           CONTROLNET_META)):
            total += self.plan(mid, meta)['bytes']
        self.assertEqual(total, 20739944171)


def stub_install(root, mid, filenames):
    """Register a stub install the way a recovered publication does:
    files + verified-model.json under the data root, then the real
    Models recovery path picks the record up."""
    from workspace_store import atomic
    folder = Path(root) / mid
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for name in filenames:
        payload = b'stub:' + name.encode()
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        files.append({'file': name, 'bytes': len(payload),
                      'sha256': None})
    atomic(folder / 'verified-model.json',
           {'id': mid, 'revision': CATALOG[mid]['revision'],
            'bytes': sum(f['bytes'] for f in files), 'files': files})


PACK_STUBS = {
    'image-sdxl-realvis': ['RealVisXL_V5.0_fp16.safetensors'],
    'image-sdxl-pony': ['v6.safetensors'],
    'image-sdxl-ipadapter-faceid': [
        'ip-adapter-faceid-plusv2_sdxl.bin',
        'ip-adapter-faceid-plusv2_sdxl_lora.safetensors'],
    'image-sdxl-controlnet-openpose': ['diffusion_pytorch_model.bin',
                                       'config.json'],
}


class ResolvedEntryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def models_with(self, *mids):
        for mid in mids:
            stub_install(self.root, mid, PACK_STUBS[mid])
        return Models(self.root)

    def test_realvis_resolves_checkpoint_and_components(self):
        models = self.models_with(*PACK_STUBS)
        reg = models.resolved_entry('image-sdxl-realvis')
        self.assertEqual(
            reg['paths'],
            [str(self.root / 'image-sdxl-realvis'
                 / 'RealVisXL_V5.0_fp16.safetensors')])
        self.assertEqual(
            reg['components']['ip-adapter-faceid'],
            str(self.root / 'image-sdxl-ipadapter-faceid'
                / 'ip-adapter-faceid-plusv2_sdxl.bin'))
        self.assertEqual(
            reg['components']['controlnet-openpose'],
            str(self.root / 'image-sdxl-controlnet-openpose'))
        self.assertEqual(reg['prompt_defaults']['style'], 'natural')

    def test_pony_resolves_with_its_own_loader_and_defaults(self):
        models = self.models_with(*PACK_STUBS)
        reg = models.resolved_entry('image-sdxl-pony')
        self.assertEqual(reg['paths'],
                         [str(self.root / 'image-sdxl-pony'
                              / 'v6.safetensors')])
        self.assertEqual(reg['loader']['clip_skip'], 2)
        self.assertEqual(reg['prompt_defaults']['style'], 'tags')
        self.assertIn('score_9', reg['prompt_defaults']['prefix'])

    def test_missing_component_fails_naming_it(self):
        models = self.models_with('image-sdxl-realvis',
                                  'image-sdxl-controlnet-openpose')
        with self.assertRaisesRegex(
                ValueError,
                r'ip-adapter-faceid \(image-sdxl-ipadapter-faceid\)'):
            models.resolved_entry('image-sdxl-realvis')

    def test_missing_checkpoint_fails_naming_it(self):
        models = Models(self.root)
        with self.assertRaisesRegex(
                ValueError, r'checkpoint \(image-sdxl-pony\)'):
            models.resolved_entry('image-sdxl-pony')

    def test_non_sdxl_entries_pass_through(self):
        models = Models(self.root)
        self.assertEqual(models.resolved_entry('hermes-q4'),
                         registry_entry('hermes-q4'))


class IpAdapterTargetTests(unittest.TestCase):
    def test_folder_and_file_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / FACEID_WEIGHT).write_bytes(b'x')
            (folder / FACEID_LORA).write_bytes(b'x')
            self.assertEqual(ip_adapter_target(folder),
                             (str(folder), FACEID_WEIGHT, FACEID_LORA))
            self.assertEqual(ip_adapter_target(folder / FACEID_WEIGHT),
                             (str(folder), FACEID_WEIGHT, FACEID_LORA))

    def test_missing_companion_lora_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            weight = Path(tmp) / FACEID_WEIGHT
            weight.write_bytes(b'x')
            self.assertEqual(ip_adapter_target(weight),
                             (str(Path(tmp)), FACEID_WEIGHT, None))


class RecordingLoadPipe:
    """Stand-in at the weight boundary for SdxlAdapter.load():
    records the exact load_ip_adapter / load_lora_weights calls the
    adapter makes, so the suite can assert them against the pinned
    diffusers 0.40 API (whose source demands image_encoder_folder=
    None for FaceID -- the default 'image_encoder' makes
    load_ip_adapter seek a CLIP model.safetensors inside the FaceID
    component folder and die)."""

    def __init__(self):
        self.ip_calls = []
        self.lora_calls = []
        self.text_encoder = SimpleNamespace(to=lambda *a, **k: None)
        self.text_encoder_2 = SimpleNamespace(to=lambda *a, **k: None)

    def enable_model_cpu_offload(self):
        pass

    def load_ip_adapter(self, *args, **kwargs):
        self.ip_calls.append((args, kwargs))

    def load_lora_weights(self, *args, **kwargs):
        self.lora_calls.append((args, kwargs))


class SdxlFaceIdLoadCallTests(unittest.TestCase):
    """SdxlAdapter.load() driven for real, with fake torch/diffusers
    modules at the import boundary and a RecordingLoadPipe as the
    constructed pipeline. Both ip_adapter_target shapes (component
    record = the .bin file, and = the install folder) must produce
    the diffusers-0.40-correct calls."""

    def run_load(self, component_path, tmp):
        pipe = RecordingLoadPipe()
        pipe_cls = type('FakeSDXLPipeline', (), {
            'from_single_file': classmethod(lambda cls, p, **k: pipe),
            'from_pretrained': classmethod(lambda cls, p, **k: pipe)})
        fake_torch = SimpleNamespace(float16='fp16')
        fake_diffusers = SimpleNamespace(
            StableDiffusionXLPipeline=pipe_cls,
            StableDiffusionXLControlNetPipeline=pipe_cls,
            ControlNetModel=type('FakeControlNet', (), {}))
        import sys
        from unittest import mock
        checkpoint = Path(tmp) / 'ckpt.safetensors'
        checkpoint.write_bytes(b'x')
        entry = {'paths': [str(checkpoint)], 'loader': {},
                 'components': {'ip-adapter-faceid': str(component_path)}}
        adapter = SdxlAdapter()
        with mock.patch.dict(sys.modules, {'torch': fake_torch,
                                           'diffusers': fake_diffusers}):
            adapter.load('image-sdxl-realvis', entry)
        self.assertTrue(adapter.ip_loaded)
        return pipe

    def assert_faceid_calls(self, pipe, folder):
        self.assertEqual(len(pipe.ip_calls), 1)
        args, kwargs = pipe.ip_calls[0]
        self.assertEqual(args, (str(folder),))
        # The 0.40 FaceID exemption: without image_encoder_folder=None
        # the call dies inside load_ip_adapter seeking a CLIP
        # model.safetensors in the component folder.
        self.assertEqual(kwargs, {'subfolder': '',
                                  'weight_name': FACEID_WEIGHT,
                                  'image_encoder_folder': None})
        self.assertEqual(pipe.lora_calls,
                         [((str(folder),), {'weight_name': FACEID_LORA})])

    def test_file_path_component(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / FACEID_WEIGHT).write_bytes(b'x')
            (folder / FACEID_LORA).write_bytes(b'x')
            pipe = self.run_load(folder / FACEID_WEIGHT, tmp)
            self.assert_faceid_calls(pipe, folder)

    def test_folder_path_component(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / FACEID_WEIGHT).write_bytes(b'x')
            (folder / FACEID_LORA).write_bytes(b'x')
            pipe = self.run_load(folder, tmp)
            self.assert_faceid_calls(pipe, folder)


class CapturePipe:
    def __init__(self):
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(images=['img'])


class SdxlGenerateDefaultsTests(unittest.TestCase):
    def make(self, defaults, clip_skip=None):
        adapter = SdxlAdapter()
        adapter.pipe = CapturePipe()
        adapter.loaded = 'm'
        adapter.prompt_defaults = defaults
        adapter.clip_skip = clip_skip
        return adapter

    def test_pony_defaults_apply_prefix_and_clip_skip(self):
        adapter = self.make(
            {'style': 'tags',
             'prefix': 'score_9, score_8_up, score_7_up'}, clip_skip=2)
        adapter.generate('red hair, abs')
        self.assertEqual(
            adapter.pipe.kwargs['prompt'],
            'score_9, score_8_up, score_7_up, red hair, abs')
        self.assertEqual(adapter.pipe.kwargs['clip_skip'], 2)

    def test_explicit_style_gets_no_entry_prefix(self):
        adapter = self.make(
            {'style': 'tags', 'prefix': 'score_9'}, clip_skip=2)
        adapter.generate('a woman smiling', style='natural')
        self.assertEqual(adapter.pipe.kwargs['prompt'],
                         'a woman smiling')

    def test_realvis_defaults_are_natural_no_clip_skip(self):
        adapter = self.make({'style': 'natural'})
        adapter.generate('a  woman   smiling')
        self.assertEqual(adapter.pipe.kwargs['prompt'],
                         'a woman smiling')
        self.assertNotIn('clip_skip', adapter.pipe.kwargs)


class QueueContentPackWiringTests(unittest.TestCase):
    """The real JobQueue + a real Models registry over a temp data
    tree: an SDXL job reaches residency with resolved installed
    paths; a missing component fails the job clean, named, before
    dispatch."""

    def setUp(self):
        from workspace_store import WorkspaceStore
        from studio_queue import JobQueue
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.store = WorkspaceStore(base / 'workspaces')
        self.w = self.store.create('SDXL wiring test')['id']
        self.models_root = base / 'models'
        self.launched = []
        hub = SimpleNamespace(store=self.store, gate=threading.RLock(),
                              reserved=False, instances={},
                              busy=lambda **kw: False,
                              models=Models(self.models_root))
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
        self.hub = hub
        self.queue = JobQueue(hub)
        self.queue.available_gpu = lambda row: True

    def install_pack(self, *mids):
        for mid in mids:
            stub_install(self.models_root, mid, PACK_STUBS[mid])
        self.hub.models = Models(self.models_root)

    def submit(self, model_id):
        return self.queue.enqueue(self.w, 'image',
                                  dict(prompt='A portrait',
                                       model_id=model_id))

    def job(self, row):
        return next(j for j in self.queue.doc['jobs']
                    if j['id'] == row['id'])

    def test_sdxl_job_reaches_residency_with_resolved_paths(self):
        self.install_pack(*PACK_STUBS)
        seen = []
        self.queue.residency = SimpleNamespace(
            ensure=lambda mid, e: seen.append((mid, e)))
        row = self.submit('image-sdxl-pony')
        self.queue.tick()
        self.assertEqual(len(self.launched), 1)
        mid, reg = seen[0]
        self.assertEqual(mid, 'image-sdxl-pony')
        self.assertEqual(reg['paths'],
                         [str(self.models_root / 'image-sdxl-pony'
                              / 'v6.safetensors')])
        self.assertTrue(
            reg['components']['ip-adapter-faceid'].endswith(
                'ip-adapter-faceid-plusv2_sdxl.bin'))
        self.assertEqual(reg['loader']['clip_skip'], 2)

    def test_missing_component_fails_clean_named_no_dispatch(self):
        self.install_pack('image-sdxl-realvis',
                          'image-sdxl-controlnet-openpose')
        seen = []
        self.queue.residency = SimpleNamespace(
            ensure=lambda mid, e: seen.append(mid))
        row = self.submit('image-sdxl-realvis')
        self.queue.tick()
        job = self.job(row)
        self.assertEqual(job['status'], 'failed')
        self.assertIn('ip-adapter-faceid', job['message'])
        self.assertIn('image-sdxl-ipadapter-faceid', job['message'])
        self.assertFalse(self.launched)
        self.assertFalse(seen)


# --- Wan 2.2 TI2V-5B plugin (Pluggable Models PR 2) ---
# Same discipline as the SDXL sections: real CATALOG/registry/
# residency/JobQueue construction; canned HF manifest carrying the
# values verified from Wan-AI/Wan2.2-TI2V-5B-Diffusers on
# 2026-12-24; stub folder installs in a temp data tree; the real
# pipe boundary is faked only where model weights would be needed.
# No downloads, no GPU.

from studio_model_swap import (WanAbortError, WanAdapter,
                               default_adapters)

WAN_ID = 'video-wan22-ti2v-5b'
WAN_FILES = [
    ('model_index.json', 499, None, 'fe52bfbdc8e5bbc8a6a607dd301f6e1ab0889cd1'),
    ('scheduler/scheduler_config.json', 820, None, '950d26faea717c8902ee197982026cb9c1b6463e'),
    ('text_encoder/config.json', 855, None, 'ab4a73bce055c6e32e66133032dcb3adfb26ee8d'),
    ('text_encoder/model-00001-of-00003.safetensors', 4935812536, 'a8e861969c7433e707cc5a74065d795d36cca07ec96eb6763eb4083df7248f58', None),
    ('text_encoder/model-00002-of-00003.safetensors', 4983103192, 'd57d948ece4837d850b7a859a4415121d57cacf8b9ee1d4db200c67f592902d7', None),
    ('text_encoder/model-00003-of-00003.safetensors', 1442935480, '0da9ee284e21d1406df708788db1d502d95d75f69faa25cd26151bf8829b7c5f', None),
    ('text_encoder/model.safetensors.index.json', 22476, None, 'f3d3d4da90eb33e14c92d88ea346370fa3c0b5b2'),
    ('tokenizer/special_tokens_map.json', 7079, None, '2ed25bf989a28d20b5d4b5822fbc24666d12a6f7'),
    ('tokenizer/spiece.model', 4548313, 'e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458', None),
    ('tokenizer/tokenizer.json', 16837459, '20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef', None),
    ('tokenizer/tokenizer_config.json', 61758, None, '09d434f9457238f697f4c208aab47f58caa15bfe'),
    ('transformer/config.json', 495, None, '8180887e8ed86e4fd842824fb15fcabf43d19512'),
    ('transformer/diffusion_pytorch_model-00001-of-00005.safetensors', 4978254344, '511bec832a201caa410d09c5ce7dbbf8ad2708c345d82038f684fc74cce982be', None),
    ('transformer/diffusion_pytorch_model-00002-of-00005.safetensors', 4846784976, '7c42724912b1911429125dc50c0e9a49ccbada5a601b657d4ed2e15e7597c193', None),
    ('transformer/diffusion_pytorch_model-00003-of-00005.safetensors', 4972658392, 'e9c3d0c76de786566382f8258101fea973ae37681c6e9fe0e5fe1fb93b806424', None),
    ('transformer/diffusion_pytorch_model-00004-of-00005.safetensors', 4846785080, 'a331121771790939678db6f585553fd5184609f7d02593c699a4d241b0d834c5', None),
    ('transformer/diffusion_pytorch_model-00005-of-00005.safetensors', 354751840, '78b655685c47efdb2349f36826bb101264e9f212a16325d584aeb5f53c88e719', None),
    ('transformer/diffusion_pytorch_model.safetensors.index.json', 73297, None, '4ced518ff3eb023a0477eeab55f2a4d45d6fd43a'),
    ('vae/config.json', 1701, None, '29f65bc63e9daadb95e4c1a8344d162be4b7d533'),
    ('vae/diffusion_pytorch_model.safetensors', 2818777808, '62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b', None),
]
WAN_TOTAL_BYTES = 34201418400


def wan_meta():
    siblings = []
    for name, size, sha, blob in WAN_FILES:
        row = {'rfilename': name}
        if sha:
            row['lfs'] = {'size': size, 'sha256': sha}
        else:
            row['size'] = size
            row['blobId'] = blob
        siblings.append(row)
    # A decoy the pinned 'files' set must exclude.
    siblings.append({'rfilename': 'assets/logo.png', 'size': 56322,
                     'blobId': 'd' * 40})
    return {'sha': 'b8fff7315c768468a5333511427288870b2e9635',
            'siblings': siblings}


class WanCatalogTests(unittest.TestCase):
    def test_registry_row_normalizes_as_video_plugin(self):
        row = registry_entry(WAN_ID)
        self.assertEqual(row['kind'], 'video')
        self.assertEqual(row['engine'], 'video-wan')
        self.assertEqual(row['adapter'], 'wan-diffusers')
        # PR #89: the row stops calling the checkpoint an fp8
        # build -- it is the official bf16 distribution; fp8 is
        # the adapter's storage-only policy (the loader key
        # below keeps its name/value with that redefined
        # meaning; WanDtypePropagationTests holds the record).
        self.assertEqual(row['precision'], 'bf16+fp8-e4m3-storage')
        self.assertNotIn('FP8 load-time', CATALOG[WAN_ID]['name'])
        self.assertIn('bf16', CATALOG[WAN_ID]['name'])
        self.assertEqual(row['vram_mib'], row['gpu_mib'])
        self.assertEqual(row['loader']['transformer_dtype'],
                         'fp8-e4m3')
        self.assertTrue(row['loader']['vae_tiling'])
        self.assertTrue(row['loader']['vae_slicing'])
        self.assertEqual(row['loader']['text_encoders'], 'cpu')
        self.assertFalse(CATALOG[WAN_ID].get('unsupported'))
        # The H3 champion route is untouched and stays the default.
        self.assertEqual(registry_entry('video-h3')['adapter'],
                         'video')

    def test_plan_pins_exactly_the_diffusers_model_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Models(Path(tmp), opener=FakeHF(wan_meta()))
            plan = models.plan(WAN_ID)
        self.assertEqual(plan['revision'],
                         'b8fff7315c768468a5333511427288870b2e9635')
        self.assertEqual({f['file'] for f in plan['files']},
                         {name for name, *_ in WAN_FILES})
        self.assertEqual(plan['bytes'], WAN_TOTAL_BYTES)
        shard = next(f for f in plan['files']
                     if f['file'].endswith(
                         'diffusion_pytorch_model-00001-of-00005'
                         '.safetensors'))
        self.assertEqual(
            shard['sha256'],
            '511bec832a201caa410d09c5ce7dbbf8ad2708c345d82038f684fc'
            '74cce982be')

    def test_plan_missing_pinned_file_fails(self):
        meta = wan_meta()
        meta['siblings'] = [s for s in meta['siblings']
                            if s['rfilename']
                            != 'vae/diffusion_pytorch_model.safetensors']
        with tempfile.TemporaryDirectory() as tmp:
            models = Models(Path(tmp), opener=FakeHF(meta))
            with self.assertRaisesRegex(ValueError,
                                        'Pinned files missing'):
                models.plan(WAN_ID)


class WanCapturePipe:
    def __init__(self):
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(frames=[['frame0', 'frame1']])


class WanAdapterTests(unittest.TestCase):
    def test_no_install_fails_clean_named(self):
        adapter = WanAdapter()
        with self.assertRaisesRegex(SwapError, 'not installed'):
            adapter.load(WAN_ID, {'paths': [], 'loader': {}})
        with self.assertRaisesRegex(SwapError, 'path is missing'):
            adapter.load(WAN_ID,
                         {'paths': ['/no/such/wan-folder'],
                          'loader': {}})

    def test_default_adapters_register_wan(self):
        adapters = default_adapters()
        self.assertIsInstance(adapters['wan-diffusers'], WanAdapter)
        self.assertIsInstance(adapters['video'], ManagedAdapter)

    def make_resident(self):
        adapter = WanAdapter()
        adapter.pipe = WanCapturePipe()
        adapter.loaded = WAN_ID
        return adapter

    def test_segment_defaults_are_the_8gb_envelope(self):
        adapter = self.make_resident()
        frames = adapter.generate_segment('a woman dancing')
        self.assertEqual(frames, ['frame0', 'frame1'])
        kwargs = adapter.pipe.kwargs
        self.assertEqual(kwargs['num_frames'], 121)  # 5s @ 24fps
        self.assertEqual(kwargs['width'], 832)
        self.assertEqual(kwargs['height'], 480)
        self.assertNotIn('image', kwargs)  # text-to-video

    def test_segment_image_to_video_forwards_first_frame(self):
        adapter = self.make_resident()
        adapter.generate_segment('continue the motion',
                                 image='anchor.png')
        self.assertEqual(adapter.pipe.kwargs['image'], 'anchor.png')

    def test_segment_frame_rule_fails_clean(self):
        adapter = self.make_resident()
        with self.assertRaisesRegex(SwapError, r'4n\+1'):
            adapter.generate_segment('x', num_frames=120)

    def test_generate_without_residency_fails_clean(self):
        with self.assertRaisesRegex(SwapError, 'no resident'):
            WanAdapter().generate_segment('x')

    def test_write_segment_exports_the_workflow_artifact(self):
        adapter = WanAdapter()
        seen = {}
        def exporter(frames, target, fps):
            seen.update(frames=frames, target=target, fps=fps)
        with tempfile.TemporaryDirectory() as tmp:
            out = adapter.write_segment(['f'], tmp, exporter=exporter)
            self.assertEqual(out, str(Path(tmp) / 'video.mp4'))
        self.assertEqual(seen['fps'], 24)
        self.assertEqual(seen['frames'], ['f'])

    def test_residency_swaps_managed_video_for_wan(self):
        wan = FakeAdapter()
        managed = FakeAdapter()
        residency = ModelResidency(
            adapters={'wan-diffusers': wan, 'video': managed},
            probe=lambda: 8000)
        residency.ensure('video-h3', entry(adapter='video'))
        report = residency.ensure(
            WAN_ID, entry(adapter='wan-diffusers', vram=6800))
        self.assertTrue(report['swapped'])
        self.assertEqual(managed.unloads, ['video-h3'])
        self.assertEqual(wan.loads, [WAN_ID])
        self.assertEqual(residency.resident, WAN_ID)


class WanFrameModeTests(unittest.TestCase):
    """PR #87: the frame-mode contract. Job 5aab6af0's keeper
    frame is an RGBA PNG; generate_segment forwarded it
    unchanged, the vendored Wan VideoProcessor never converts
    to RGB (do_convert_rgb defaults False), and the VAE's
    patchify quadrupled its 4 channels to 16 against a conv_in
    built for patchified RGB (12). The adapter -- not the
    caller -- owns the normalization: any non-RGB PIL frame is
    RGB by the time it reaches the pipe, and an RGB frame is
    the identical object (no gratuitous copy). On the pre-#87
    code the RGBA tests below fail by assertion: the pipe
    receives the frame still wearing its alpha channel."""

    def make_resident(self, pipeline_class=None):
        adapter = WanAdapter()
        adapter.pipe = WanCapturePipe()
        adapter.loaded = WAN_ID
        adapter.pipeline_class = pipeline_class
        return adapter

    def test_rgba_frame_is_rgb_at_the_pipe_seam(self):
        from PIL import Image
        adapter = self.make_resident()
        frame = Image.new('RGBA', (8, 8), (10, 20, 30, 128))
        adapter.generate_segment('continue the motion', image=frame)
        forwarded = adapter.pipe.kwargs['image']
        self.assertEqual(forwarded.mode, 'RGB')
        # The conversion produces a new image; the caller's
        # original is not mutated behind its back.
        self.assertIsNot(forwarded, frame)
        self.assertEqual(frame.mode, 'RGBA')

    def test_rgba_frame_converts_on_the_ti2v_class_too(self):
        # The production seam: the resident class is the TI2V
        # pipeline (PR #85's load decision), and the frame job
        # 5aab6af0 carried died behind exactly this class.
        from PIL import Image
        adapter = self.make_resident('WanImageToVideoPipeline')
        frame = Image.new('RGBA', (8, 8), (10, 20, 30, 255))
        adapter.generate_segment('continue the motion', image=frame)
        self.assertEqual(adapter.pipe.kwargs['image'].mode, 'RGB')

    def test_other_modes_normalize_too(self):
        # The contract is any-mode -> RGB, not an RGBA special
        # case: a palette frame off a chained segment's export
        # is covered by the same seam.
        from PIL import Image
        adapter = self.make_resident()
        frame = Image.new('P', (8, 8))
        adapter.generate_segment('continue the motion', image=frame)
        self.assertEqual(adapter.pipe.kwargs['image'].mode, 'RGB')

    def test_rgb_frame_is_the_identical_object_at_the_pipe(self):
        from PIL import Image
        adapter = self.make_resident()
        frame = Image.new('RGB', (8, 8), (10, 20, 30))
        adapter.generate_segment('continue the motion', image=frame)
        self.assertIs(adapter.pipe.kwargs['image'], frame)


# --- Wan import surface (PR #72) ---
# The PR #59 adapter imported UMT5EncoderModel from diffusers. The
# class is a TRANSFORMERS export; diffusers has never carried it --
# diffusers' own Wan pipeline imports it from transformers. No test
# had ever exercised WanAdapter.load's import block (the Wan tests
# above stop at the not-installed guards), so the defect slept until
# the first real Wan job (ffde508e, 2026-12-25) died at swap with
# "cannot import name 'UMT5EncoderModel' from 'diffusers'". These
# tests walk the adapter's ACTUAL imports (AST over the real
# studio_model_swap.py) against the recorded pinned-API surface
# (wan_pinned_api.json -- derived mechanically from the pinned
# libraries' published source, see the fixture's 'derivation'), and
# drive load() against a fake stack that mirrors that surface
# faithfully: UMT5 lives in fake transformers ONLY, so a mis-sourced
# import fails here exactly as it failed live.

import ast as _ast
import studio_model_swap as _swap_module

WAN_PINNED_API = json.loads(
    (Path(__file__).parent / 'wan_pinned_api.json').read_text(
        encoding='utf-8'))


def wan_adapter_imports():
    """Every (module, name) the WanAdapter class imports, read from
    the real source. name is None for a bare 'import module'."""
    tree = _ast.parse(Path(_swap_module.__file__).read_text(
        encoding='utf-8'))
    pairs = set()
    for node in _ast.walk(tree):
        if isinstance(node, _ast.ClassDef) and node.name == 'WanAdapter':
            for sub in _ast.walk(node):
                if isinstance(sub, _ast.ImportFrom) and sub.module:
                    for alias in sub.names:
                        pairs.add((sub.module, alias.name))
                elif isinstance(sub, _ast.Import):
                    for alias in sub.names:
                        pairs.add((alias.name.split('.')[0], None))
    return pairs


class WanImportSurfaceTests(unittest.TestCase):
    def test_every_adapter_import_resolves_in_the_pinned_surface(self):
        modules = WAN_PINNED_API['modules']
        stdlib = set(WAN_PINNED_API['stdlib']['modules'])
        absent = WAN_PINNED_API['absent']
        pairs = wan_adapter_imports()
        self.assertTrue(pairs)
        for module, name in sorted(pairs):
            if module in stdlib:
                continue  # stdlib: recorded, not a stack surface
            self.assertIn(
                module, modules,
                'WanAdapter imports from unrecorded module %r -- '
                'verify it against the pinned source and record it '
                'in wan_pinned_api.json before trusting it' % (module,))
            if name is None:
                continue  # bare module import; declared in the fixture
            self.assertNotIn(
                name, absent.get(module, []),
                'WanAdapter imports %s from %s, where the pinned '
                'surface verifiably does NOT carry it (the PR #72 '
                'defect)' % (name, module))
            exports = modules[module].get('exports')
            self.assertIsNotNone(
                exports,
                'module %r is recorded without an export surface; '
                'record one in wan_pinned_api.json' % (module,))
            self.assertIn(
                name, exports,
                'WanAdapter imports %s from %s, which is not in the '
                'recorded pinned surface for that module -- verify '
                'against the pinned source and record it, or fix '
                'the import' % (name, module))

    def test_the_walk_is_not_vacuous(self):
        # The load-bearing imports of the adapter as built; if a
        # refactor removes or reroutes one, this test -- not a GPU
        # job at 2 AM -- is where that surfaces.
        pairs = wan_adapter_imports()
        for expected in (('diffusers', 'WanPipeline'),
                         ('diffusers', 'WanImageToVideoPipeline'),
                         ('diffusers', 'WanTransformer3DModel'),
                         ('diffusers', 'AutoencoderKLWan'),
                         ('diffusers.utils', 'encode_video'),
                         ('transformers', 'UMT5EncoderModel'),
                         ('torch', None)):
            self.assertIn(expected, pairs)

    def test_umt5_never_comes_from_diffusers(self):
        # The PR #72 defect as a named regression.
        self.assertIn('UMT5EncoderModel',
                      WAN_PINNED_API['absent']['diffusers'])
        self.assertNotIn(('diffusers', 'UMT5EncoderModel'),
                         wan_adapter_imports())
        self.assertIn('UMT5EncoderModel',
                      WAN_PINNED_API['modules']['transformers']
                      ['exports'])

    def test_fixture_pins_match_the_provisioning_pins(self):
        # The fixture is only meaningful while it describes the
        # stack the repo actually provisions (the same constraint
        # files the studio-runtime-pins guard reads).
        root = Path(__file__).parent / 'FreeVideo' / 'constraints'
        unified = (root / 'unified.txt').read_text(encoding='utf-8')
        portable = (root / 'windows-portable.txt').read_text(
            encoding='utf-8')
        self.assertIn('transformers==%s'
                      % WAN_PINNED_API['pins']['transformers'],
                      unified)
        self.assertIn('diffusers==%s'
                      % WAN_PINNED_API['pins']['diffusers'], portable)


# --- Signature-faithful fake Wan pipelines (PR #85) ---
# Module-level and named exactly as the pinned classes, so a
# wrong-kwarg call dies with the pinned stack's own TypeError
# wording ("WanPipeline.__call__() got an unexpected keyword
# argument 'image'" -- the e86fd040 live error, verbatim). Their
# __call__ parameter lists are copied from the pinned diffusers
# v0.40.0 sources and held against wan_pinned_api.json's
# call_surface record by WanCallSurfaceTests: drift in either the
# fakes or the fixture fails the suite until the pinned source
# has been re-read.

class _FakeWanPipeBase:
    sink = None

    def __init__(self, path, **kwargs):
        self.load_call = (path, kwargs)
        self.text_encoder = kwargs['text_encoder']
        self.transformer = kwargs['transformer']
        self.vae = kwargs['vae']
        self.model_offloaded = False
        self.sequential_offloaded = False
        self.kwargs = None

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        pipe = cls(path, **kwargs)
        if cls.sink is not None:
            cls.sink['pipeline'] = pipe
            cls.sink['pipeline_class'] = cls.__name__
        return pipe

    def enable_model_cpu_offload(self):
        self.model_offloaded = True

    def enable_sequential_cpu_offload(self):
        self.sequential_offloaded = True

    def _record(self, recorded):
        self.kwargs = recorded
        return SimpleNamespace(frames=[['frame0', 'frame1']])


class WanPipeline(_FakeWanPipeBase):
    """The pinned text-to-video class's __call__ surface
    (pipeline_wan.py line 714): NO image parameter."""

    def __call__(self, prompt=None, negative_prompt=None,
                 height=480, width=832, num_frames=81,
                 num_inference_steps=50, guidance_scale=5.0,
                 guidance_scale_2=None, num_videos_per_prompt=1,
                 generator=None, latents=None, prompt_embeds=None,
                 negative_prompt_embeds=None, output_type='np',
                 return_dict=True, attention_kwargs=None,
                 callback_on_step_end=None,
                 callback_on_step_end_tensor_inputs=['latents'],
                 max_sequence_length=512):
        return self._record(
            {k: v for k, v in locals().items() if k != 'self'})


class WanImageToVideoPipeline(_FakeWanPipeBase):
    """The pinned image-to-video class's __call__ surface
    (pipeline_wan_i2v.py line 951): image is a REQUIRED first
    parameter (PipelineImageInput; the real class preprocesses
    the PIL image itself via its video_processor)."""

    def __call__(self, image, prompt=None, negative_prompt=None,
                 height=480, width=832, num_frames=81,
                 num_inference_steps=50, guidance_scale=5.0,
                 guidance_scale_2=None, num_videos_per_prompt=1,
                 generator=None, latents=None, prompt_embeds=None,
                 negative_prompt_embeds=None, image_embeds=None,
                 last_image=None, output_type='np', return_dict=True,
                 attention_kwargs=None, callback_on_step_end=None,
                 callback_on_step_end_tensor_inputs=['latents'],
                 max_sequence_length=512):
        return self._record(
            {k: v for k, v in locals().items() if k != 'self'})


def fake_wan_stack():
    """sys.modules stand-ins mirroring the recorded pinned surface:
    the Wan classes in fake diffusers, the text encoder class in
    fake transformers ONLY. Returns (modules, sink); sink records
    every built component by role."""
    sink = {}
    _FakeWanPipeBase.sink = sink

    class Component:
        def __init__(self, label):
            self.label = label
            self.load_call = None
            self.to_calls = []
            self.tiling = False
            self.slicing = False

        def to(self, device):
            self.to_calls.append(device)
            return self

        def enable_tiling(self):
            self.tiling = True

        def enable_slicing(self):
            self.slicing = True

        def enable_layerwise_casting(self, storage_dtype=None,
                                     compute_dtype=None, **kwargs):
            # PR #89: records the adapter's layerwise-casting
            # call (storage/compute dtypes) so the load-sequence
            # tests can assert WHO was cast and HOW.
            self.layerwise_calls = getattr(
                self, 'layerwise_calls', [])
            self.layerwise_calls.append(
                {'storage_dtype': storage_dtype,
                 'compute_dtype': compute_dtype})

    def component_class(label):
        class C(Component):
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                comp = cls(label)
                comp.load_call = (path, kwargs)
                sink[label] = comp
                return comp
        return C

    class FakeGenerator:
        def __init__(self, device=None):
            self.device = device
            self.seed = None

        def manual_seed(self, seed):
            self.seed = seed
            return self

    torch = SimpleNamespace(
        bfloat16='bf16', float32='f32', float8_e4m3fn='fp8-e4m3',
        Generator=FakeGenerator,
        cuda=SimpleNamespace(is_available=lambda: False,
                             empty_cache=lambda: None))
    diffusers = SimpleNamespace(
        AutoencoderKLWan=component_class('vae'),
        WanTransformer3DModel=component_class('transformer'),
        WanPipeline=WanPipeline,
        WanImageToVideoPipeline=WanImageToVideoPipeline)
    transformers = SimpleNamespace(
        UMT5EncoderModel=component_class('text_encoder'))
    modules = {'torch': torch, 'diffusers': diffusers,
               'transformers': transformers}
    return modules, sink


class WanLoadStackTests(unittest.TestCase):
    def test_load_against_the_faithful_fake_stack(self):
        import sys
        from unittest import mock
        modules, sink = fake_wan_stack()
        adapter = WanAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(sys.modules, modules):
                adapter.load(WAN_ID, {'paths': [tmp], 'loader': {
                    'transformer_dtype': 'fp8-e4m3',
                    'text_encoders': 'cpu', 'vae_tiling': True,
                    'vae_slicing': True}})
        self.assertTrue(adapter.ready(WAN_ID))
        te_path, te_kwargs = sink['text_encoder'].load_call
        self.assertEqual(te_kwargs['subfolder'], 'text_encoder')
        self.assertEqual(te_kwargs['torch_dtype'], 'bf16')
        tr_kwargs = sink['transformer'].load_call[1]
        self.assertEqual(tr_kwargs['subfolder'], 'transformer')
        # PR #89: the transformer ALWAYS loads in bf16 -- the
        # pre-#89 whole-module fp8 load cast (torch_dtype
        # 'fp8-e4m3' here) is the attempt-six defect and must
        # never come back. fp8 arrives as STORAGE under
        # layerwise casting, applied to the transformer ONLY.
        self.assertEqual(tr_kwargs['torch_dtype'], 'bf16')
        self.assertEqual(
            sink['transformer'].layerwise_calls,
            [{'storage_dtype': 'fp8-e4m3',
              'compute_dtype': 'bf16'}])
        self.assertEqual(
            getattr(sink['text_encoder'], 'layerwise_calls', []),
            [])
        self.assertEqual(
            getattr(sink['vae'], 'layerwise_calls', []), [])
        vae_kwargs = sink['vae'].load_call[1]
        self.assertEqual(vae_kwargs['subfolder'], 'vae')
        self.assertEqual(vae_kwargs['torch_dtype'], 'f32')
        pipe_kwargs = sink['pipeline'].load_call[1]
        self.assertIs(pipe_kwargs['text_encoder'],
                      sink['text_encoder'])
        self.assertIs(pipe_kwargs['transformer'],
                      sink['transformer'])
        self.assertIs(pipe_kwargs['vae'], sink['vae'])
        self.assertEqual(sink['text_encoder'].to_calls, ['cpu'])
        self.assertTrue(sink['vae'].tiling)
        self.assertTrue(sink['vae'].slicing)
        # PR #88: the applied offload is sequential; the model
        # offload that died natively in job 258b0fbf is never
        # applied (WanOffloadContractTests holds the decision).
        self.assertTrue(sink['pipeline'].sequential_offloaded)
        self.assertFalse(sink['pipeline'].model_offloaded)

    def test_absent_stack_is_the_stated_swap_error(self):
        import sys
        from unittest import mock
        adapter = WanAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(
                    sys.modules, {'torch': None, 'diffusers': None,
                                  'transformers': None}):
                with self.assertRaisesRegex(SwapError,
                                            'Wan stack unavailable'):
                    adapter.load(WAN_ID, {'paths': [tmp],
                                          'loader': {}})


class WanPipelineClassTests(unittest.TestCase):
    """PR #85: the pipeline class is the checkpoint's own
    declaration (model_index.json's expand_timesteps), and
    generate_segment's call conforms to the loaded class's real
    signature. The TI2V tests are the e86fd040 regression: on the
    pre-#85 code load() built the text-to-video class for a TI2V
    folder, so the segment call below dies with the verbatim live
    TypeError -- WanPipeline.__call__() got an unexpected keyword
    argument 'image' -- against these signature-faithful fakes."""

    # The installed TI2V-5B folder's model_index.json, as read on
    # Eli's PC (2026-12-25): _class_name names the text-to-video
    # class; expand_timesteps is the TI2V declaration.
    TI2V_INDEX = {'_class_name': 'WanPipeline',
                  '_diffusers_version': '0.35.0.dev0',
                  'boundary_ratio': None, 'expand_timesteps': True,
                  'scheduler': ['diffusers', 'UniPCMultistepScheduler'],
                  'text_encoder': ['transformers', 'UMT5EncoderModel'],
                  'tokenizer': ['transformers', 'T5TokenizerFast'],
                  'transformer': ['diffusers', 'WanTransformer3DModel'],
                  'transformer_2': [None, None],
                  'vae': ['diffusers', 'AutoencoderKLWan']}

    def load_adapter(self, index):
        import sys
        from unittest import mock
        modules, sink = fake_wan_stack()
        adapter = WanAdapter()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        if index is not None:
            (Path(tmp.name) / 'model_index.json').write_text(
                json.dumps(index), encoding='utf-8')
        with mock.patch.dict(sys.modules, modules):
            adapter.load(WAN_ID, {'paths': [tmp.name], 'loader': {
                'transformer_dtype': 'fp8-e4m3',
                'text_encoders': 'cpu', 'vae_tiling': True,
                'vae_slicing': True}})
        return adapter, sink, modules

    def test_ti2v_folder_loads_the_image_to_video_pipeline(self):
        adapter, sink, modules = self.load_adapter(self.TI2V_INDEX)
        self.assertEqual(adapter.pipeline_class,
                         'WanImageToVideoPipeline')
        self.assertEqual(sink['pipeline_class'],
                         'WanImageToVideoPipeline')
        self.assertTrue(adapter.ready(WAN_ID))
        # The 8GB loader discipline is unchanged on the new
        # class -- with PR #88's offload: sequential applied,
        # model offload (the 258b0fbf configuration) never.
        self.assertTrue(sink['pipeline'].sequential_offloaded)
        self.assertFalse(sink['pipeline'].model_offloaded)
        self.assertEqual(sink['text_encoder'].to_calls, ['cpu'])
        self.assertTrue(sink['vae'].tiling)
        self.assertTrue(sink['vae'].slicing)

    def test_ti2v_segment_forwards_the_frame_and_conforms(self):
        # The incident regression itself: the exact call job
        # e86fd040 made (prompt + PIL frame + seed through the
        # segment envelope) completes against the loaded class.
        import sys
        from unittest import mock
        adapter, sink, modules = self.load_adapter(self.TI2V_INDEX)
        frame = object()  # the PIL stand-in; forwarded unchanged
        with mock.patch.dict(sys.modules, modules):
            frames = adapter.generate_segment('continue the motion',
                                              image=frame,
                                              seed=424242)
        self.assertEqual(frames, ['frame0', 'frame1'])
        kwargs = sink['pipeline'].kwargs
        self.assertIs(kwargs['image'], frame)
        self.assertEqual(kwargs['prompt'], 'continue the motion')
        self.assertEqual(kwargs['num_frames'], 121)
        self.assertEqual(kwargs['width'], 832)
        self.assertEqual(kwargs['height'], 480)
        self.assertEqual(kwargs['num_inference_steps'], 30)
        self.assertEqual(kwargs['guidance_scale'], 5.0)
        self.assertEqual(kwargs['generator'].seed, 424242)

    def test_ti2v_segment_without_a_frame_fails_stated(self):
        adapter, sink, modules = self.load_adapter(self.TI2V_INDEX)
        with self.assertRaisesRegex(SwapError,
                                    'requires a first frame'):
            adapter.generate_segment('a woman dancing')
        self.assertIsNone(sink['pipeline'].kwargs)

    def test_text_only_folder_keeps_the_t2v_pipeline(self):
        index = dict(self.TI2V_INDEX, expand_timesteps=False)
        adapter, sink, modules = self.load_adapter(index)
        self.assertEqual(adapter.pipeline_class, 'WanPipeline')
        frames = adapter.generate_segment('a woman dancing')
        self.assertEqual(frames, ['frame0', 'frame1'])
        self.assertNotIn('image', sink['pipeline'].kwargs)

    def test_frame_offered_to_a_t2v_pipeline_fails_stated(self):
        index = dict(self.TI2V_INDEX, expand_timesteps=False)
        adapter, sink, modules = self.load_adapter(index)
        with self.assertRaisesRegex(SwapError, 'no image parameter'):
            adapter.generate_segment('x', image=object())
        self.assertIsNone(sink['pipeline'].kwargs)

    def test_folder_without_an_index_keeps_the_t2v_pipeline(self):
        adapter, sink, modules = self.load_adapter(None)
        self.assertEqual(adapter.pipeline_class, 'WanPipeline')
        self.assertEqual(sink['pipeline_class'], 'WanPipeline')


class WanFrameChannelContractTests(unittest.TestCase):
    """PR #87: the channel agreement job 5aab6af0 died for lack
    of, held as a construction test. The checkpoint's own
    configs (recorded in wan_pinned_api.json's
    frame_channel_contract from the installed folder) declare
    the VAE's conv_in at in_channels=12 -- patchified RGB,
    3 channels x patch_size^2 -- and the latent width three
    ways in agreement (vae z_dim == transformer in_channels
    == len(latents_mean) == 48). The vendored VideoProcessor
    never converts a frame, so the frame's mode decides the
    condition's channels: RGB satisfies the agreement, RGBA
    breaks it by exactly the alpha channel (4 x 4 = 16 != 12).

    WHAT EACH LEG PROVES, stated exactly:
    - The fixture legs (always on, pure stdlib reads): the
      recorded config values still satisfy -- and the recorded
      RGBA value still violates -- the agreement above. A
      future checkpoint whose configs drift from this record
      fails here until the record is re-read from the real
      folder.
    - The adapter leg (always on; PIL per the suite's existing
      posture): the frame generate_segment actually forwards
      for an RGBA input carries the channel count the
      agreement requires -- the fixture is tied to the code's
      real output, not just to itself.
    - The processor leg (posture-limited): where the pinned
      stack is importable, the REAL VideoProcessor's own
      do_convert_rgb default is False and an RGBA frame keeps
      4 channels through its preprocess while an RGB frame
      keeps 3 -- the premise the adapter's normalization rests
      on, proven against the library instead of the record.
      Where diffusers/torch are absent (the bare CI
      interpreter, this VM) the leg SKIPS: absence there is
      the runner's posture, not the defect. Its first real
      run is the provisioned unified env (the deploy canary's
      surface), the same honest limit PRs #85/#86 recorded.
    """

    def contract(self):
        return WAN_PINNED_API['frame_channel_contract']

    def test_fixture_configs_agree_on_the_latent_width(self):
        contract = self.contract()
        vae = contract['vae_config']
        self.assertEqual(vae['z_dim'],
                         contract['transformer_config']
                         ['in_channels'])
        self.assertEqual(vae['z_dim'], vae['latents_mean_len'])

    def test_fixture_rgb_satisfies_and_rgba_breaks_the_agreement(self):
        contract = self.contract()
        vae = contract['vae_config']
        patch_area = vae['patch_size'] ** 2
        channels = contract['frame_channels']
        self.assertEqual(channels['RGB'] * patch_area,
                         vae['in_channels'])
        # The 5aab6af0 death, as arithmetic: the alpha channel
        # is the whole defect, and it is exactly one channel
        # too many before the patchify multiplies it by four.
        self.assertEqual(channels['RGBA'] * patch_area, 16)
        self.assertNotEqual(channels['RGBA'] * patch_area,
                            vae['in_channels'])
        # The premise: nobody downstream converts, so the
        # adapter's seam is the only place the mode can change.
        self.assertIs(contract['video_processor']
                      ['do_convert_rgb_default'], False)

    def test_adapter_forwarded_frame_satisfies_the_agreement(self):
        from PIL import Image
        contract = self.contract()
        vae = contract['vae_config']
        adapter = WanAdapter()
        adapter.pipe = WanCapturePipe()
        adapter.loaded = WAN_ID
        adapter.generate_segment(
            'continue the motion',
            image=Image.new('RGBA', (8, 8), (10, 20, 30, 128)))
        forwarded = adapter.pipe.kwargs['image']
        self.assertEqual(forwarded.mode, 'RGB')
        self.assertEqual(len(forwarded.getbands()),
                         contract['frame_channels']['RGB'])
        self.assertEqual(len(forwarded.getbands())
                         * vae['patch_size'] ** 2,
                         vae['in_channels'])

    def test_real_video_processor_never_converts_where_importable(self):
        import importlib.util
        if importlib.util.find_spec('diffusers') is None \
                or importlib.util.find_spec('torch') is None:
            self.skipTest(
                'diffusers/torch are not importable in this '
                'posture (bare CI interpreter / this VM): the '
                'fixture and adapter legs above are the '
                'always-on proof here; this leg runs for real '
                'in the provisioned unified env')
        from PIL import Image
        from diffusers.video_processor import VideoProcessor
        processor = VideoProcessor()
        self.assertIs(processor.do_convert_rgb, False)
        rgba = processor.preprocess(
            [Image.new('RGBA', (32, 32), (10, 20, 30, 128))])
        self.assertEqual(rgba.shape[1],
                         self.contract()['frame_channels']['RGBA'])
        rgb = processor.preprocess(
            [Image.new('RGB', (32, 32), (10, 20, 30))])
        self.assertEqual(rgb.shape[1],
                         self.contract()['frame_channels']['RGB'])


class WanOffloadContractTests(unittest.TestCase):
    """PR #88: the offload decision. Job 258b0fbf's generation
    thread died natively inside model CPU offload's
    first-forward whole-module device move; the adapter now
    applies sequential CPU offload only, refuses a loader dict
    naming the old mode by name, and the arithmetic that
    forbids the resident alternative (the fp8 DiT's weight
    bytes exceed the whole card) is pinned in the fixture's
    offload_contract and held against the catalog row here.
    On the pre-#88 adapter every test in this class fails: the
    load applied model offload (these fakes record it), and no
    refusal existed."""

    def load_with_loader(self, loader):
        import sys
        from unittest import mock
        modules, sink = fake_wan_stack()
        adapter = WanAdapter()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.dict(sys.modules, modules):
            adapter.load(WAN_ID, {'paths': [tmp.name],
                                  'loader': loader})
        return adapter, sink

    def test_catalog_loader_applies_sequential_never_model(self):
        loader = dict(CATALOG[WAN_ID]['loader'])
        adapter, sink = self.load_with_loader(loader)
        self.assertTrue(adapter.ready(WAN_ID))
        self.assertEqual(loader['offload'],
                         'sequential-cpu-offload')
        self.assertTrue(sink['pipeline'].sequential_offloaded)
        self.assertFalse(sink['pipeline'].model_offloaded)
        self.assertEqual(adapter.loader_options['offload'],
                         'sequential-cpu-offload')

    def test_model_cpu_offload_loader_is_refused_by_name(self):
        import sys
        from unittest import mock
        modules, sink = fake_wan_stack()
        adapter = WanAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(
                        SwapError, 'model CPU offload'):
                    adapter.load(WAN_ID, {
                        'paths': [tmp],
                        'loader': {'offload': 'model-cpu-offload',
                                   'transformer_dtype': 'fp8-e4m3',
                                   'text_encoders': 'cpu'}})
        self.assertIsNone(adapter.pipe)
        # The refusal lands before any component loads: no
        # pipeline was ever built against this loader.
        self.assertNotIn('pipeline', sink)

    def test_unknown_offload_mode_is_refused_by_name(self):
        import sys
        from unittest import mock
        modules, sink = fake_wan_stack()
        adapter = WanAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(
                        SwapError, 'unknown offload mode'):
                    adapter.load(WAN_ID, {
                        'paths': [tmp],
                        'loader': {'offload': 'resident',
                                   'transformer_dtype': 'fp8-e4m3'}})
        self.assertIsNone(adapter.pipe)

    def test_fixture_arithmetic_forbids_residency(self):
        contract = WAN_PINNED_API['offload_contract']
        # The derivation, recomputed from the pinned numbers:
        # fp8 stores one byte per parameter where bf16 stores
        # two, so the cast's weight bytes are the catalog's
        # verified bf16 total halved.
        self.assertEqual(contract['dit_bf16_bytes'],
                         19999224632)
        self.assertEqual(
            contract['dit_fp8_mib'],
            round(contract['dit_bf16_bytes']
                  / contract['bytes_per_parameter']['bf16']
                  * contract['bytes_per_parameter']['fp8-e4m3']
                  / 1048576))
        # The whole point: the fp8 DiT alone exceeds the card,
        # so sequential offload is a derivation, not a taste.
        self.assertGreater(contract['dit_fp8_mib'],
                           contract['card_mib'])
        self.assertEqual(contract['decision'],
                         contract['catalog_loader_offload'])
        self.assertEqual(contract['decision'],
                         CATALOG[WAN_ID]['loader']['offload'])
        self.assertEqual(contract['refused'], 'model-cpu-offload')
        self.assertEqual(contract['catalog_gpu_mib_admission'],
                         CATALOG[WAN_ID]['gpu_mib'])


class WanDtypePropagationTests(unittest.TestCase):
    """PR #89: the dtype contract. fp8 is a STORAGE format on
    this adapter, never a compute dtype: the pinned pipeline
    reads transformer.dtype and casts its prompt embeds, image
    embeds and latents to it (wan_pinned_api.json's
    dtype_propagation), so the pre-#89 whole-module fp8 load
    cast poisoned every tensor the pipeline touched, and cuDNN
    refused the fp8 latents at patch_embedding (acceptance
    attempt six, 2026-12-25). These tests hold the fixture
    record, the catalog row and the adapter's load sequence
    against each other in bare posture; the real mechanism is
    exercised by WanLayerwiseRealStackTests where the stack is
    importable."""

    def test_fixture_records_the_propagation_rule(self):
        section = WAN_PINNED_API['dtype_propagation']
        self.assertEqual(
            section['pipeline_dtype_rule']['rule_line'], 1298)
        declarations = (section['layerwise_casting']
                        ['wan_model_declarations'])
        self.assertEqual(
            declarations['_skip_layerwise_casting_patterns']
            ['value'],
            ['patch_embedding', 'condition_embedder', 'norm'])
        self.assertEqual(
            declarations['_keep_in_fp32_modules']['value'],
            ['rope', 'time_embedder', 'scale_shift_table',
             'norm1', 'norm2', 'norm3'])
        self.assertIn('enable_layerwise_casting',
                      section['layerwise_casting']['adapter_call'])
        self.assertTrue(
            section['offload_composition']['decision'].startswith(
                'sequential-cpu-offload'))
        self.assertEqual(
            WAN_PINNED_API['offload_contract']['decision'],
            'sequential-cpu-offload')

    def test_catalog_loader_value_matches_the_record(self):
        section = WAN_PINNED_API['dtype_propagation']
        self.assertEqual(
            CATALOG[WAN_ID]['loader']['transformer_dtype'],
            'fp8-e4m3')
        self.assertIn('storage-only',
                      section['loader_semantics']['fp8-e4m3'])

    def load_with_dtype(self, dtype_marker):
        import sys
        from unittest import mock
        modules, sink = fake_wan_stack()
        adapter = WanAdapter()
        loader = {'text_encoders': 'cpu'}
        if dtype_marker is not None:
            loader['transformer_dtype'] = dtype_marker
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(sys.modules, modules):
                adapter.load(WAN_ID, {'paths': [tmp],
                                      'loader': loader})
        return adapter, sink

    def test_bf16_loader_loads_plain_no_casting(self):
        for marker in ('bf16', None):
            adapter, sink = self.load_with_dtype(marker)
            self.assertTrue(adapter.ready(WAN_ID))
            self.assertEqual(
                sink['transformer'].load_call[1]['torch_dtype'],
                'bf16')
            self.assertEqual(
                getattr(sink['transformer'], 'layerwise_calls',
                        []), [])

    def test_unknown_dtype_mode_is_refused_by_name(self):
        import sys
        from unittest import mock
        modules, sink = fake_wan_stack()
        adapter = WanAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(
                        SwapError, 'unknown transformer dtype'):
                    adapter.load(WAN_ID, {
                        'paths': [tmp],
                        'loader': {'transformer_dtype': 'fp16'}})
        self.assertIsNone(adapter.pipe)
        # The refusal lands beside the offload refusal, before
        # any component loads: nothing was built against it.
        self.assertNotIn('transformer', sink)
        self.assertNotIn('pipeline', sink)


class WanExportSurfaceTests(unittest.TestCase):
    """PR #89 Part D: the default exporter. Shape (ii) taken:
    write_segment's default is diffusers' encode_video (the
    PyAV path; av==18.1.0 already pinned, no new dependency)
    instead of export_to_video, whose imageio/opencv dependency
    closure exists nowhere in this repo -- the first successful
    generation would have died at the mp4 write. The
    injected-exporter seam is unchanged (WanAdapterTests holds
    it); these tests hold the DEFAULT path and the fixture's
    export_surface record."""

    def test_fixture_records_exporter_and_retired_exporter(self):
        section = WAN_PINNED_API['export_surface']
        self.assertEqual(section['default_exporter']['name'],
                         'encode_video')
        self.assertEqual(section['retired_exporter']['name'],
                         'export_to_video')
        self.assertIn('encode_video',
                      WAN_PINNED_API['modules']['diffusers.utils']
                      ['exports'])

    def test_default_exporter_is_encode_video_shaped(self):
        import sys
        from types import ModuleType
        from unittest import mock
        seen = {}

        def encode_video(frames, fps=None, output_path=None,
                         **kwargs):
            seen.update(frames=frames, fps=fps,
                        output_path=output_path)

        utils = ModuleType('diffusers.utils')
        # ONLY encode_video exists on this fake surface: a
        # write_segment still importing export_to_video dies
        # here with ImportError, not a soft assertion.
        utils.encode_video = encode_video
        diffusers = ModuleType('diffusers')
        diffusers.utils = utils
        modules = {'diffusers': diffusers,
                   'diffusers.utils': utils}
        adapter = WanAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(sys.modules, modules):
                out = adapter.write_segment(['f0', 'f1'], tmp)
            self.assertEqual(out, str(Path(tmp) / 'video.mp4'))
        self.assertEqual(seen['frames'], ['f0', 'f1'])
        self.assertEqual(seen['fps'], 24)
        self.assertEqual(seen['output_path'],
                         str(Path(tmp) / 'video.mp4'))


def _real_wan_stack():
    try:
        import torch  # noqa: F401
        import diffusers  # noqa: F401
        from diffusers import WanTransformer3DModel  # noqa: F401
        return True
    except Exception:
        return False


@unittest.skipUnless(
    _real_wan_stack(),
    'pinned torch/diffusers stack not importable in this '
    'posture; runs for real in the unified env at the deploy '
    'canary (the ftfy/VideoProcessor leg pattern)')
class WanLayerwiseRealStackTests(unittest.TestCase):
    """The REAL-API construction test (house rule: a stage
    boundary is proven against the real installed libraries,
    CPU-only, no weights downloaded). A tiny-config
    WanTransformer3DModel goes through the adapter's exact load
    sequence -- bf16, then enable_layerwise_casting(storage
    fp8-e4m3, compute bf16) -- and the assertions ARE the T8
    fallback triggers, stated in advance:
      * a transformer block Linear's at-rest dtype is not fp8,
      * transformer.dtype is not bf16,
      * a hooked block's forward raises, or returns without
        restoring fp8 storage.
    A fired trigger takes the PRE-NAMED fallback -- group
    offload (block_level, 1 block/group) on the transformer
    instead of pipeline-wide sequential, with the catalog
    loader declaration and offload_contract moving together --
    recorded in wan_pinned_api.json's
    dtype_propagation.offload_composition. Posture honesty:
    this class skips where torch/diffusers are absent (bare
    CI) and runs for real in the unified env at the deploy
    canary. The composition leg composes with
    accelerate.cpu_offload -- the exact per-component call
    DiffusionPipeline.enable_sequential_cpu_offload performs
    (pipeline_utils.py:2565; the pipeline method itself
    refuses a CPU-only device) -- in the adapter's order,
    layerwise first, offload second: the device moves are CPU
    no-ops, but the hook ORDER and interplay under test are
    the real thing. The CUDA-device composition is the
    acceptance job's surface."""

    TINY = dict(patch_size=(1, 2, 2), num_attention_heads=2,
                attention_head_dim=32, in_channels=48,
                out_channels=48, text_dim=64, freq_dim=32,
                ffn_dim=64, num_layers=2)

    def build(self):
        import torch
        from diffusers import WanTransformer3DModel
        model = WanTransformer3DModel(**self.TINY)
        # The adapter's loaded state: from_pretrained with
        # torch_dtype=torch.bfloat16.
        model = model.to(torch.bfloat16)
        model.eval()
        return torch, model

    def apply_adapter_casting(self, torch, model):
        # The adapter's exact call (studio_model_swap.WanAdapter
        # .load, PR #89).
        model.enable_layerwise_casting(
            storage_dtype=torch.float8_e4m3fn,
            compute_dtype=torch.bfloat16)

    def block_linears(self, torch, model):
        linears = []
        for block in model.blocks:
            for module in block.modules():
                if isinstance(module, torch.nn.Linear):
                    linears.append(module)
        return linears

    def assert_storage_contract(self, torch, model):
        linears = self.block_linears(torch, model)
        self.assertTrue(linears)  # the walk is not vacuous
        for linear in linears:
            self.assertEqual(linear.weight.dtype,
                             torch.float8_e4m3fn)
        self.assertEqual(model.patch_embedding.weight.dtype,
                         torch.bfloat16)
        embedder_linears = [
            module for module
            in model.condition_embedder.modules()
            if isinstance(module, torch.nn.Linear)]
        self.assertTrue(embedder_linears)
        for linear in embedder_linears:
            self.assertEqual(linear.weight.dtype,
                             torch.bfloat16)
        self.assertEqual(model.dtype, torch.bfloat16)

    def forward(self, torch, model):
        hidden = torch.randn(1, 48, 1, 4, 4,
                             dtype=torch.bfloat16)
        timestep = torch.tensor([500])
        encoder = torch.randn(1, 4, 64,
                              dtype=torch.bfloat16)
        with torch.no_grad():
            out = model(hidden_states=hidden,
                        timestep=timestep,
                        encoder_hidden_states=encoder)
        sample = out.sample if hasattr(out, 'sample') else out[0]
        self.assertEqual(tuple(sample.shape), (1, 48, 1, 4, 4))
        self.assertEqual(sample.dtype, torch.bfloat16)

    def test_layerwise_contract_and_cpu_forward(self):
        torch, model = self.build()
        self.apply_adapter_casting(torch, model)
        # At rest, immediately after the call (the hook casts
        # on initialize): block weights are fp8 STORAGE, the
        # skipped surfaces stay bf16, and the dtype the
        # pipeline will read is bf16.
        self.assert_storage_contract(torch, model)
        # The op class that killed attempt six, exercised on
        # CPU: bf16 latents through patch_embedding and the
        # hooked blocks, and back out.
        self.forward(torch, model)
        # post_forward restored the storage dtype.
        self.assert_storage_contract(torch, model)

    def test_sequential_offload_composition(self):
        torch, model = self.build()
        self.apply_adapter_casting(torch, model)
        # The ONLY honest skip left at this point is genuine
        # absence: accelerate itself not importable (the class
        # guard already covers torch/diffusers). Kavya's review
        # of the first cut: the broad except converted ANY
        # composition failure -- exactly the hook-interplay
        # raise this leg exists to catch -- into a skip, so the
        # canary could record 'skipped' where a fired T8 trigger
        # belonged. Import absence skips; every other exception
        # from applying the composition FAILS, as a trigger.
        try:
            from accelerate import cpu_offload
        except ImportError as exc:
            self.skipTest(
                'accelerate is not importable in this posture '
                '(%s); the composition it stands for is the '
                'acceptance job surface' % (exc,))
        cpu_offload(model,
                    execution_device=torch.device('cpu'))
        # Once composed, the contract must hold THROUGH a
        # forward: a raise here, a non-fp8 block weight after
        # it, or a non-bf16 transformer.dtype is a fired T8
        # trigger and takes the group-offload fallback.
        self.forward(torch, model)
        for linear in self.block_linears(torch, model):
            self.assertEqual(linear.weight.dtype,
                             torch.float8_e4m3fn)
        self.assertEqual(model.dtype, torch.bfloat16)


def _real_export_stack():
    try:
        import av  # noqa: F401
        import diffusers  # noqa: F401
        from diffusers.utils import encode_video  # noqa: F401
        return True
    except Exception:
        return False


@unittest.skipUnless(
    _real_export_stack(),
    'pinned diffusers/av stack not importable in this posture; '
    'runs for real in the unified env at the deploy canary '
    '(the ftfy/VideoProcessor leg pattern)')
class WanRealExporterTests(unittest.TestCase):
    """The REAL-EXPORTER construction test: write_segment with
    NO injected exporter on ~3 tiny synthetic frames produces a
    real video.mp4 that re-opens (PyAV read-back: frame count
    and fps match the call). Same posture honesty as the
    layerwise class: skips without the stack, runs for real at
    the deploy canary. The H3 leg drives the same encode_video
    with the H3 engine's own call shape (decode.py's kwargs),
    proving the writer H3 segments already use is the writer
    the Wan default now shares -- side by side, one surface."""

    def read_back(self, path):
        import av
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            count = sum(1 for _ in container.decode(stream))
            rate = stream.average_rate
        return count, rate

    def test_write_segment_default_exporter_real_mp4(self):
        from PIL import Image
        frames = [Image.new('RGB', (64, 48), (i * 40, 20, 90))
                  for i in range(3)]
        adapter = WanAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            out = adapter.write_segment(frames, tmp, fps=24)
            count, rate = self.read_back(out)
        self.assertEqual(count, 3)
        self.assertEqual(rate, 24)

    def test_write_segment_numpy_frames_real_mp4(self):
        import numpy as np
        frames = np.zeros((3, 48, 64, 3), dtype=np.float32)
        frames[..., 0] = 0.5
        adapter = WanAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            out = adapter.write_segment(frames, tmp, fps=24)
            count, rate = self.read_back(out)
        self.assertEqual(count, 3)
        self.assertEqual(rate, 24)

    def test_h3_segment_writer_call_shape(self):
        # The H3 engine's decode_to_file writes its segments
        # via encode_video(frames, fps=FPS, output_path=str(p),
        # audio=..., audio_sample_rate=...)
        # (FreeVideo/freevideo_engine/decode.py:232,235). The
        # same function under H3's own kwargs writes a readable
        # mp4: the exporter Part D repoints Wan to is the one
        # H3 already proves every segment.
        from PIL import Image
        from diffusers.utils import encode_video
        frames = [Image.new('RGB', (64, 48), (10, 30, 50))
                  for _ in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            target = str(Path(tmp) / 'video.mp4')
            encode_video(frames, fps=24, output_path=target,
                         audio=None, audio_sample_rate=None)
            count, rate = self.read_back(target)
        self.assertEqual(count, 3)
        self.assertEqual(rate, 24)


class WanSteppingPipe:
    """A pipe stand-in that runs the pipeline's step cadence:
    it invokes kwargs['callback_on_step_end'] once per step,
    the way the pinned classes do inside their denoising loop,
    and counts the callbacks that RETURNED (a raise unwinds
    the call before the count moves, as in the real loop)."""

    def __init__(self, steps=3):
        self.steps = steps
        self.completed = 0
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        callback = kwargs.get('callback_on_step_end')
        for index in range(self.steps):
            if callback is not None:
                callback(self, index, None, {'latents': None})
            self.completed += 1
        return SimpleNamespace(frames=[['frame0', 'frame1']])


class WanProgressAbortTests(unittest.TestCase):
    """PR #88: the heartbeat and the throat. generate_segment
    always passes a step callback; the callback reports each
    step through the adapter's progress hook and raises
    WanAbortError at the first step boundary after
    request_abort(). On the pre-#88 adapter no callback was
    passed at all: the progress tests record nothing and the
    abort test's pipe runs to completion."""

    def make_resident(self, pipe):
        adapter = WanAdapter()
        adapter.pipe = pipe
        adapter.loaded = WAN_ID
        return adapter

    def test_step_callback_reports_every_step(self):
        pipe = WanSteppingPipe(steps=3)
        adapter = self.make_resident(pipe)
        records = []
        adapter.progress = records.append
        frames = adapter.generate_segment('a woman dancing',
                                          steps=3)
        self.assertEqual(frames, ['frame0', 'frame1'])
        self.assertEqual(records, [
            'pipeline call started: conditioning, then 3 '
            'denoising steps at 832x480, 121 frames',
            'denoising step 1/3',
            'denoising step 2/3',
            'denoising step 3/3',
            'pipeline call returned: sampling and decode '
            'complete'])
        self.assertTrue(callable(
            pipe.kwargs['callback_on_step_end']))

    def test_no_progress_hook_still_generates(self):
        pipe = WanSteppingPipe(steps=2)
        adapter = self.make_resident(pipe)
        self.assertIsNone(adapter.progress)
        frames = adapter.generate_segment('a woman dancing',
                                          steps=2)
        self.assertEqual(frames, ['frame0', 'frame1'])
        self.assertEqual(pipe.completed, 2)

    def test_abort_unwinds_at_the_next_step_boundary(self):
        pipe = WanSteppingPipe(steps=5)
        adapter = self.make_resident(pipe)
        records = []

        def hook(message):
            records.append(message)
            if message == 'denoising step 2/5':
                adapter.request_abort()

        adapter.progress = hook
        with self.assertRaises(WanAbortError):
            adapter.generate_segment('a woman dancing', steps=5)
        # Two steps completed; the third step's callback saw
        # the set event and raised before the pipe could count
        # or continue -- the call unwound mid-generation.
        self.assertEqual(pipe.completed, 2)
        self.assertEqual(records[-1], 'denoising step 2/5')

    def test_abort_is_scoped_to_one_generation(self):
        pipe = WanSteppingPipe(steps=5)
        adapter = self.make_resident(pipe)
        adapter.request_abort()
        # The stale request predates this generation: cleared
        # on entry, the segment runs clean. (A cancel that
        # lands DURING a generation is the abort test above.)
        adapter.pipe = WanSteppingPipe(steps=2)
        frames = adapter.generate_segment('a woman dancing',
                                          steps=2)
        self.assertEqual(frames, ['frame0', 'frame1'])

    def test_failing_progress_hook_never_fails_generation(self):
        pipe = WanSteppingPipe(steps=2)
        adapter = self.make_resident(pipe)

        def broken(message):
            raise RuntimeError('the log is down')

        adapter.progress = broken
        frames = adapter.generate_segment('a woman dancing',
                                          steps=2)
        self.assertEqual(frames, ['frame0', 'frame1'])
        self.assertEqual(pipe.completed, 2)


class WanCallSurfaceTests(unittest.TestCase):
    """The fixture's call_surface record, the fake pipelines'
    signatures, and generate_segment's kwargs are three writings
    of one fact; this suite holds them to each other, so the next
    drift fails here instead of on a live job."""

    def test_fixture_records_both_classes_and_the_frame(self):
        surface = WAN_PINNED_API['call_surface']
        t2v = surface['classes']['WanPipeline']
        i2v = surface['classes']['WanImageToVideoPipeline']
        self.assertIsNone(t2v['frame_parameter'])
        self.assertNotIn('image', t2v['call_params'])
        self.assertEqual(i2v['frame_parameter']['name'], 'image')
        self.assertTrue(i2v['frame_parameter']['required'])
        declaration = surface['model_declaration']
        self.assertEqual(declaration['expand_timesteps'], True)
        self.assertEqual(declaration['model_index_class_name'],
                         'WanPipeline')
        self.assertEqual(declaration['revision'],
                         'b8fff7315c768468a5333511427288870b2e9635')

    def test_fake_signatures_match_the_recorded_surface(self):
        import inspect
        surface = WAN_PINNED_API['call_surface']['classes']
        for cls in (WanPipeline, WanImageToVideoPipeline):
            params = [name for name in inspect.signature(
                cls.__call__).parameters if name != 'self']
            self.assertEqual(
                params, surface[cls.__name__]['call_params'],
                '%s fake signature drifted from the pinned record'
                % cls.__name__)

    def test_adapter_kwargs_fit_both_recorded_surfaces(self):
        surface = WAN_PINNED_API['call_surface']
        kwargs = set(surface['adapter_call_kwargs'])
        i2v = set(surface['classes']['WanImageToVideoPipeline']
                  ['call_params'])
        t2v = set(surface['classes']['WanPipeline']['call_params'])
        self.assertTrue(kwargs <= i2v)
        # The frame is the ONLY adapter kwarg the text-to-video
        # class cannot take -- the whole defect in one set.
        self.assertEqual(kwargs - t2v, {'image'})

    def test_the_fake_t2v_pipeline_dies_with_the_live_error(self):
        # The regression's teeth: the fake WanPipeline must reject
        # a frame with the pinned stack's verbatim TypeError, or
        # the class tests above could pass against a fake that
        # accepts anything.
        pipe = WanPipeline('unused', text_encoder=None,
                           transformer=None, vae=None)
        with self.assertRaisesRegex(
                TypeError,
                r"WanPipeline\.__call__\(\) got an unexpected "
                r"keyword argument 'image'"):
            pipe(prompt='x', image=object())


class WanResolvedEntryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_resolves_to_installed_folder(self):
        stub_install(self.root, WAN_ID, [])
        models = Models(self.root)
        reg = models.resolved_wan_entry(WAN_ID)
        self.assertEqual(reg['paths'], [str(self.root / WAN_ID)])
        self.assertEqual(reg['adapter'], 'wan-diffusers')
        self.assertEqual(reg['kind'], 'video')

    def test_not_installed_fails_naming_the_model(self):
        models = Models(self.root)
        with self.assertRaisesRegex(
                ValueError,
                r'Wan 2.2 model not installed: video-wan22-ti2v-5b'):
            models.resolved_wan_entry(WAN_ID)


class QueueWanWiringTests(unittest.TestCase):
    """The real JobQueue + a real Models registry over a temp data
    tree, engine 'video': a Wan job reaches residency with its
    installed folder resolved and its segment settings (including
    continue_from chaining) untouched; not installed fails the job
    clean, named, before the H3 route is ever dispatched."""

    def setUp(self):
        from workspace_store import WorkspaceStore
        from studio_queue import JobQueue
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.store = WorkspaceStore(base / 'workspaces')
        self.w = self.store.create('Wan wiring test')['id']
        self.models_root = base / 'models'
        self.launched = []
        hub = SimpleNamespace(store=self.store, gate=threading.RLock(),
                              reserved=False, instances={},
                              busy=lambda **kw: False,
                              models=Models(self.models_root))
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
        self.hub = hub
        self.queue = JobQueue(hub)
        self.queue.available_gpu = lambda row: True

    def job(self, row):
        return next(j for j in self.queue.doc['jobs']
                    if j['id'] == row['id'])

    def test_wan_segment_job_reaches_residency_settings_untouched(self):
        stub_install(self.models_root, WAN_ID, [])
        self.hub.models = Models(self.models_root)
        seen = []
        self.queue.residency = SimpleNamespace(
            ensure=lambda mid, e: seen.append((mid, e)))
        row = self.queue.enqueue(
            self.w, 'video',
            dict(prompt='she dances', model_id=WAN_ID,
                 continue_from='segment-prev'))
        self.queue.tick()
        self.assertEqual(len(self.launched), 1)
        engine, settings = self.launched[0]
        self.assertEqual(engine, 'video')
        self.assertEqual(settings['model_id'], WAN_ID)
        self.assertEqual(settings['continue_from'], 'segment-prev')
        mid, reg = seen[0]
        self.assertEqual(mid, WAN_ID)
        self.assertEqual(reg['paths'],
                         [str(self.models_root / WAN_ID)])

    def test_wan_not_installed_fails_clean_named_no_dispatch(self):
        row = self.queue.enqueue(self.w, 'video',
                                 dict(prompt='she dances',
                                      model_id=WAN_ID))
        self.queue.tick()
        job = self.job(row)
        self.assertEqual(job['status'], 'failed')
        self.assertIn('Wan 2.2 model not installed', job['message'])
        self.assertFalse(self.launched)

    def test_h3_job_without_model_id_dispatches_as_before(self):
        row = self.queue.enqueue(self.w, 'video',
                                 dict(prompt='she dances'))
        self.queue.tick()
        self.assertEqual(len(self.launched), 1)
        self.assertEqual(self.job(row)['status'], 'running')


# --- Last hop (2026-12-24): start_image actually generating
# through the resident SDXL adapter. The defect this PR fixes:
# PR 1/#58 wired residency and path resolution up to dispatch, but
# studio.start_image routed EVERY image job to the Qwen Service --
# an SDXL job loaded its pipeline, then generated with Qwen anyway.
# These tests cover the hop ITSELF: a model_id SDXL job driven
# through the real start_image (and, at the end, through the real
# JobQueue tick) produces a completed job whose image came from the
# ADAPTER, while Qwen jobs keep the Service path exactly. The heavy
# boundaries are the house-pattern ones: the adapter's pipeline is
# a fake at the residency boundary, the Qwen Service is a Mock --
# start_image, residency, queue dispatch and the completion tail
# are the real production code.
import time as _time


class FakeSdxlAdapter:
    """Residency-boundary stand-in for SdxlAdapter: load/ready are
    bookkeeping; generate records its call and returns a distinctive
    image (magenta, 16x12) no Qwen output could be mistaken for."""

    COLOR = (255, 0, 255)
    SIZE = (16, 12)

    def __init__(self, fail=None):
        self.loaded = None
        self.calls = []
        self.fail = fail

    def load(self, model_id, entry):
        self.loaded = model_id

    def unload(self, model_id):
        if self.loaded == model_id:
            self.loaded = None

    def ready(self, model_id):
        return self.loaded == model_id

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise SwapError(self.fail)
        from PIL import Image
        return Image.new('RGB', self.SIZE, self.COLOR)


def sdxl_residency(adapter):
    residency = ModelResidency(
        adapters={'sdxl-diffusers': adapter},
        probe=lambda: 1 << 20)
    residency.ensure('image-sdxl-realvis',
                     registry_entry('image-sdxl-realvis'))
    return residency


class FakeTensor:
    """Minimal nested-list tensor stand-in for the embeds-entry
    construction: carries data + dtype + a device tag, supports
    .to() and the shape readout the assertions need. The device
    tag is what the PR #69 placement tests move around: a tag
    flip on the incoming tensor models the pipeline placing its
    tensors on the execution device."""

    def __init__(self, data, dtype=None, device='cpu'):
        self.data = data
        self.dtype = dtype
        self.device = device

    @property
    def shape(self):
        dims = []
        node = self.data
        while isinstance(node, list):
            dims.append(len(node))
            node = node[0] if node else None
        return tuple(dims)

    def to(self, dtype=None, device=None):
        return FakeTensor(
            self.data,
            self.dtype if dtype is None else dtype,
            self.device if device is None else device)


def _zeros_like_data(data):
    if isinstance(data, list):
        return [_zeros_like_data(v) for v in data]
    return 0.0


class FakeTorch:
    """sys.modules stand-in for torch at the tensor boundary: just
    the operations faceid_embeds_entry and the seeded generator
    use, over FakeTensor."""

    float32 = 'float32'
    float16 = 'float16'

    @staticmethod
    def tensor(data, dtype=None):
        return FakeTensor(data, dtype)

    @staticmethod
    def zeros_like(tensor):
        return FakeTensor(_zeros_like_data(tensor.data),
                          tensor.dtype,
                          getattr(tensor, 'device', 'cpu'))

    @staticmethod
    def cat(tensors, dim=0):
        assert dim == 0
        data = []
        for tensor in tensors:
            data.extend(tensor.data)
        return FakeTensor(data, tensors[0].dtype,
                          getattr(tensors[0], 'device', 'cpu'))

    class Generator:
        def __init__(self, device=None):
            self.device = device

        def manual_seed(self, seed):
            self.seed = seed
            return self


class IpAdapterScaleTests(unittest.TestCase):
    def make(self):
        class ScalePipe:
            def __init__(self):
                self.kwargs = None
                self.scale = None

            def set_ip_adapter_scale(self, scale):
                self.scale = scale

            def __call__(self, **kwargs):
                self.kwargs = kwargs
                return SimpleNamespace(images=['img'])

        adapter = SdxlAdapter()
        adapter.pipe = ScalePipe()
        adapter.loaded = 'm'
        adapter.ip_loaded = True
        # The embedder is stubbed at the library boundary: the
        # generate contract under test is embeds-in, never a picture.
        adapter._face_embedding = lambda ref: [0.01] * 512
        return adapter

    def generate(self, adapter, **kwargs):
        import sys
        from unittest import mock
        with mock.patch.dict(sys.modules, {'torch': FakeTorch}):
            return adapter.generate('x', **kwargs)

    def test_scale_applied_when_reference_used(self):
        adapter = self.make()
        self.generate(adapter, reference_image=object(),
                      ip_adapter_scale=0.8)
        self.assertEqual(adapter.pipe.scale, 0.8)
        # Embeds-only contract: the entry rides, the picture does not.
        self.assertNotIn('ip_adapter_image', adapter.pipe.kwargs)
        embeds = adapter.pipe.kwargs['ip_adapter_image_embeds']
        self.assertEqual(len(embeds), 1)
        self.assertEqual(embeds[0].shape, (2, 1, 512))

    def test_no_scale_leaves_pipeline_default(self):
        adapter = self.make()
        self.generate(adapter, reference_image=object())
        self.assertIsNone(adapter.pipe.scale)

    def test_resident_adapter_accessor(self):
        fake = FakeAdapter()
        residency = ModelResidency(
            adapters={'fake': fake}, probe=lambda: 1 << 20)
        self.assertIsNone(residency.resident_adapter('m'))
        residency.ensure('m', entry())
        self.assertIs(residency.resident_adapter('m'), fake)
        self.assertIsNone(residency.resident_adapter('other'))
        residency.release()
        self.assertIsNone(residency.resident_adapter('m'))


class FaceIdEmbedsEntryTests(unittest.TestCase):
    """The embeds entry the FaceID contract demands: shape
    (2, 1, 512), unconditional half zeros FIRST (the CFG chunk(2)
    order), conditional half the reference vector, dtype cast to
    the pipeline's."""

    def test_entry_shape_order_and_dtype(self):
        pos = [i / 512.0 for i in range(512)]
        entry = faceid_embeds_entry(pos, FakeTorch, dtype='float16')
        self.assertEqual(entry.shape, (2, 1, 512))
        self.assertEqual(entry.dtype, 'float16')
        self.assertTrue(all(v == 0.0 for v in entry.data[0][0]))
        self.assertEqual(entry.data[1][0], pos)

    def test_entry_defaults_to_fp32(self):
        entry = faceid_embeds_entry([0.5] * 512, FakeTorch)
        self.assertEqual(entry.dtype, 'float32')

    def test_wrong_length_embedding_fails_clean(self):
        with self.assertRaisesRegex(SwapError, '512 floats'):
            faceid_embeds_entry([0.1] * 128, FakeTorch)


class FaceIdEmbeddingRouteTests(unittest.TestCase):
    """_face_embedding's route discipline: in-process InsightFace
    first, the auditor-venv subprocess on failure, a stated
    SwapError when both fail or no face is present -- and a cache
    so a battery's repeated reference embeds once."""

    def make(self, tmp, inprocess, subprocess_route):
        ref = Path(tmp) / 'ref.png'
        ref.write_bytes(b'fake-png-bytes')
        adapter = SdxlAdapter()
        adapter._embedding_inprocess = inprocess
        adapter._embedding_subprocess = subprocess_route
        return adapter, str(ref)

    def test_inprocess_route_wins(self):
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            adapter, ref = self.make(
                tmp,
                lambda p: [0.03] * 512,
                lambda p: calls.append(p) or [0.04] * 512)
            self.assertEqual(adapter._face_embedding(ref),
                             [0.03] * 512)
            self.assertEqual(calls, [])  # fallback never invoked

    def test_inprocess_failure_falls_back_to_subprocess(self):
        calls = []
        def broken(p):
            raise RuntimeError('insightface not importable here')
        with tempfile.TemporaryDirectory() as tmp:
            adapter, ref = self.make(
                tmp, broken,
                lambda p: calls.append(p) or [0.04] * 512)
            self.assertEqual(adapter._face_embedding(ref),
                             [0.04] * 512)
            self.assertEqual(len(calls), 1)

    def test_both_routes_failing_is_a_stated_swap_error(self):
        def broken(p):
            raise RuntimeError('nope')
        with tempfile.TemporaryDirectory() as tmp:
            adapter, ref = self.make(tmp, broken, broken)
            with self.assertRaisesRegex(SwapError,
                                        'FaceID embedding failed'):
                adapter._face_embedding(ref)

    def test_no_face_is_a_stated_swap_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter, ref = self.make(tmp, lambda p: None,
                                     lambda p: [0.0] * 512)
            with self.assertRaisesRegex(SwapError, 'no face found'):
                adapter._face_embedding(ref)

    def test_embedding_is_cached_per_reference(self):
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            adapter, ref = self.make(
                tmp,
                lambda p: calls.append(p) or [0.05] * 512,
                lambda p: [0.06] * 512)
            adapter._face_embedding(ref)
            adapter._face_embedding(ref)
            self.assertEqual(len(calls), 1)


class _VariantPipeBase:
    """Weight-boundary stand-in for a diffusers pipeline class:
    construction returns a fresh recording instance per build."""

    def __init__(self):
        self.kwargs = None
        self.ip_calls = []
        self.dtype = 'float16'
        self.text_encoder = SimpleNamespace(to=lambda *a, **k: None)
        self.text_encoder_2 = SimpleNamespace(to=lambda *a, **k: None)

    @classmethod
    def from_single_file(cls, path, **kwargs):
        return cls()

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return cls()

    def enable_model_cpu_offload(self):
        pass

    def load_ip_adapter(self, *args, **kwargs):
        self.ip_calls.append((args, kwargs))

    def load_lora_weights(self, *args, **kwargs):
        pass

    def set_ip_adapter_scale(self, scale):
        self.scale = scale

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(images=['img'])


class _PlainPipe(_VariantPipeBase):
    pass


class _ControlNetPipe(_VariantPipeBase):
    pass


class SdxlVariantSelectionTests(unittest.TestCase):
    """Real SdxlAdapter.load()/generate() with fake torch/diffusers
    at the import boundary and recording pipe classes at the weight
    boundary: the pipeline VARIANT follows the job shape -- plain
    for reference-only (the ControlNet class would demand an
    `image` the job does not have), ControlNet for pose jobs, one
    resident at a time, FaceID re-attached per build, embeds-only
    on the reference path."""

    def setUp(self):
        import sys
        from unittest import mock
        self.mock = mock
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        tmp = Path(self.temp.name)
        self.checkpoint = tmp / 'ckpt.safetensors'
        self.checkpoint.write_bytes(b'x')
        faceid = tmp / 'faceid'
        faceid.mkdir()
        (faceid / FACEID_WEIGHT).write_bytes(b'x')
        (faceid / FACEID_LORA).write_bytes(b'x')
        self.cn_dir = tmp / 'controlnet'
        self.cn_dir.mkdir()
        fake_diffusers = SimpleNamespace(
            StableDiffusionXLPipeline=_PlainPipe,
            StableDiffusionXLControlNetPipeline=_ControlNetPipe,
            ControlNetModel=type(
                'FakeControlNet', (),
                {'from_pretrained': classmethod(
                    lambda cls, p, **k: SimpleNamespace())}))
        self.modules = {'torch': FakeTorch, 'diffusers': fake_diffusers}
        self.faceid = faceid

    def load_adapter(self, with_controlnet=True):
        import sys
        components = {'ip-adapter-faceid':
                      str(self.faceid / FACEID_WEIGHT)}
        if with_controlnet:
            components['controlnet-openpose'] = str(self.cn_dir)
        entry = {'paths': [str(self.checkpoint)], 'loader': {},
                 'components': components}
        adapter = SdxlAdapter()
        adapter._face_embedding = lambda ref: [0.02] * 512
        with self.mock.patch.dict(sys.modules, self.modules):
            adapter.load('image-sdxl-realvis', entry)
        return adapter

    def generate(self, adapter, **kwargs):
        import sys
        with self.mock.patch.dict(sys.modules, self.modules):
            return adapter.generate('a portrait', **kwargs)

    def test_reference_only_job_runs_the_plain_variant(self):
        adapter = self.load_adapter()
        # Load preserves the historical initial variant...
        self.assertIsInstance(adapter.pipe, _ControlNetPipe)
        self.assertEqual(adapter.pipe_variant, 'controlnet')
        # ...but a reference-only job switches to plain: the
        # ControlNet class REQUIRES a conditioning image.
        self.generate(adapter, reference_image='ref.png')
        self.assertIsInstance(adapter.pipe, _PlainPipe)
        self.assertEqual(adapter.pipe_variant, 'plain')
        # Switch records name the whole build key (PR #70):
        # class + FaceID attach dimension.
        self.assertEqual(adapter.variant_switches, ['plain+faceid'])
        kwargs = adapter.pipe.kwargs
        self.assertNotIn('image', kwargs)
        self.assertNotIn('ip_adapter_image', kwargs)
        embeds = kwargs['ip_adapter_image_embeds']
        self.assertEqual(len(embeds), 1)
        self.assertEqual(embeds[0].shape, (2, 1, 512))
        # FaceID was re-attached to the rebuilt variant.
        self.assertEqual(len(adapter.pipe.ip_calls), 1)

    def test_pose_job_runs_the_controlnet_variant(self):
        adapter = self.load_adapter()
        self.generate(adapter, reference_image='ref.png')
        self.assertIsInstance(adapter.pipe, _PlainPipe)
        self.generate(adapter, pose_image='pose.png')
        self.assertIsInstance(adapter.pipe, _ControlNetPipe)
        self.assertEqual(adapter.pipe_variant, 'controlnet')
        self.assertEqual(adapter.pipe.kwargs['image'], 'pose.png')
        self.assertEqual(adapter.variant_switches,
                         ['plain+faceid', 'controlnet'])
        # The pose-only job carries no reference, so its build
        # never attached FaceID (PR #70).
        self.assertEqual(adapter.pipe.ip_calls, [])

    def test_pose_without_controlnet_installed_fails_clean(self):
        adapter = self.load_adapter(with_controlnet=False)
        self.assertIsInstance(adapter.pipe, _PlainPipe)
        with self.assertRaisesRegex(SwapError,
                                    'OpenPose ControlNet'):
            self.generate(adapter, pose_image='pose.png')


class SdxlNoRefFaceIdBuildTests(unittest.TestCase):
    """PR #70: FaceID attachment is part of the per-job build
    key -- (pipeline class, faceid). Attaching FaceID flips the
    UNet to encoder_hid_dim_type='ip_image_proj', which requires
    image_embeds on EVERY call; a reference-less job has no
    embeds and died on the requirement (live job fea7a91d: an
    empty dive-bar scene). Reference-less builds therefore never
    call load_ip_adapter at all. All four (pose x reference)
    combinations resolve to their own build, one resident at a
    time, and the build's FaceID state is named on the adapter.
    Same boundary discipline as SdxlVariantSelectionTests: real
    load()/generate(), recording pipes at the weight boundary."""

    def setUp(self):
        import sys
        from unittest import mock
        self.mock = mock
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        tmp = Path(self.temp.name)
        self.checkpoint = tmp / 'ckpt.safetensors'
        self.checkpoint.write_bytes(b'x')
        faceid = tmp / 'faceid'
        faceid.mkdir()
        (faceid / FACEID_WEIGHT).write_bytes(b'x')
        (faceid / FACEID_LORA).write_bytes(b'x')
        self.faceid = faceid
        self.cn_dir = tmp / 'controlnet'
        self.cn_dir.mkdir()
        fake_diffusers = SimpleNamespace(
            StableDiffusionXLPipeline=_PlainPipe,
            StableDiffusionXLControlNetPipeline=_ControlNetPipe,
            ControlNetModel=type(
                'FakeControlNet', (),
                {'from_pretrained': classmethod(
                    lambda cls, p, **k: SimpleNamespace())}))
        self.modules = {'torch': FakeTorch,
                        'diffusers': fake_diffusers}

    def load_adapter(self, with_faceid=True):
        components = {'controlnet-openpose': str(self.cn_dir)}
        if with_faceid:
            components['ip-adapter-faceid'] = \
                str(self.faceid / FACEID_WEIGHT)
        entry = {'paths': [str(self.checkpoint)], 'loader': {},
                 'components': components}
        adapter = SdxlAdapter()
        adapter._face_embedding = lambda ref: [0.02] * 512
        import sys
        with self.mock.patch.dict(sys.modules, self.modules):
            adapter.load('image-sdxl-realvis', entry)
        return adapter

    def generate(self, adapter, prompt='a scene', **kwargs):
        import sys
        with self.mock.patch.dict(sys.modules, self.modules):
            return adapter.generate(prompt, **kwargs)

    def test_all_four_pose_reference_combinations(self):
        adapter = self.load_adapter()
        # Historical initial build: controlnet + faceid.
        self.assertIsInstance(adapter.pipe, _ControlNetPipe)
        self.assertEqual(len(adapter.pipe.ip_calls), 1)
        self.assertTrue(adapter._build_faceid)

        # (no pose, no reference) -> plain build, NO FaceID:
        # load_ip_adapter is never called on the generating
        # pipe, so its UNet never flips to ip_image_proj.
        self.generate(adapter, prompt='an empty dive bar')
        self.assertIsInstance(adapter.pipe, _PlainPipe)
        self.assertEqual(adapter.pipe.ip_calls, [])
        self.assertNotIn('image', adapter.pipe.kwargs)
        self.assertNotIn('ip_adapter_image_embeds',
                         adapter.pipe.kwargs)
        self.assertFalse(adapter.ip_loaded)
        self.assertFalse(adapter._build_faceid)
        self.assertEqual(adapter.faceid_projection,
                         FACEID_PROJECTION_NONE)

        # (no pose, reference) -> plain + faceid: attached,
        # embeds ride, no conditioning image.
        self.generate(adapter, reference_image='ref.png')
        self.assertIsInstance(adapter.pipe, _PlainPipe)
        self.assertEqual(len(adapter.pipe.ip_calls), 1)
        self.assertIn('ip_adapter_image_embeds',
                      adapter.pipe.kwargs)
        self.assertNotIn('image', adapter.pipe.kwargs)
        self.assertTrue(adapter.ip_loaded)
        self.assertTrue(adapter._build_faceid)

        # (pose, reference) -> controlnet + faceid.
        self.generate(adapter, reference_image='ref.png',
                      pose_image='pose.png')
        self.assertIsInstance(adapter.pipe, _ControlNetPipe)
        self.assertEqual(len(adapter.pipe.ip_calls), 1)
        self.assertEqual(adapter.pipe.kwargs['image'], 'pose.png')
        self.assertIn('ip_adapter_image_embeds',
                      adapter.pipe.kwargs)
        self.assertTrue(adapter._build_faceid)

        # (pose, no reference) -> controlnet only.
        self.generate(adapter, pose_image='pose.png')
        self.assertIsInstance(adapter.pipe, _ControlNetPipe)
        self.assertEqual(adapter.pipe.ip_calls, [])
        self.assertEqual(adapter.pipe.kwargs['image'], 'pose.png')
        self.assertNotIn('ip_adapter_image_embeds',
                         adapter.pipe.kwargs)
        self.assertFalse(adapter._build_faceid)
        self.assertEqual(adapter.faceid_projection,
                         FACEID_PROJECTION_NONE)

        # Every switch named the whole build key, in order.
        self.assertEqual(adapter.variant_switches,
                         ['plain', 'plain+faceid',
                          'controlnet+faceid', 'controlnet'])

    def test_regression_fea7a91d_referenceless_first_job(self):
        # The live defect's exact shape: the FIRST job after load
        # is a reference-less scene (images: []) on a pack whose
        # load() build carries FaceID. It must complete on a
        # build that never attached FaceID -- no image_embeds
        # requirement is ever created for it to die on.
        adapter = self.load_adapter()
        image = self.generate(
            adapter,
            prompt='wide interior of an empty neon-lit dive bar, '
                   'no people')
        self.assertEqual(image, 'img')
        self.assertEqual(adapter.pipe.ip_calls, [])
        self.assertNotIn('ip_adapter_image_embeds',
                         adapter.pipe.kwargs)
        self.assertEqual(adapter.faceid_projection,
                         FACEID_PROJECTION_NONE)

    def test_no_faceid_component_referenceless_unchanged(self):
        # Component absent: reference-less jobs already worked
        # and keep the same build path (no attach exists to
        # omit, no NONE stamp -- the record stays as it was),
        # and a reference job keeps its stated failure.
        adapter = self.load_adapter(with_faceid=False)
        image = self.generate(adapter,
                              prompt='an empty dive bar')
        self.assertEqual(image, 'img')
        self.assertEqual(adapter.pipe.ip_calls, [])
        self.assertIsNone(adapter.faceid_projection)
        with self.assertRaisesRegex(SwapError,
                                    'IP-Adapter FaceID weights '
                                    'are not installed'):
            self.generate(adapter, reference_image='ref.png')

    def test_deluxe_hooks_do_not_leak_into_no_faceid_build(self):
        # A deluxe-wired reference job (PR #69 hooks armed on
        # the Plus layer), then a reference-less job: the build
        # switch must retire every hook with the old pipe, and
        # the no-faceid build must carry none. A following
        # reference job rebuilds the faceid build cleanly.
        plus = IPAdapterFaceIDPlusImageProjection()
        pipe = _RecordingGeneratePipe([plus])
        adapter = SdxlAdapter()
        adapter.pipe = pipe
        adapter.loaded = 'image-sdxl-realvis'
        adapter.pipe_variant = 'plain'
        adapter.ip_loaded = True
        adapter._build_faceid = True
        adapter._deluxe_available = True
        adapter._load_ctx = {
            'checkpoint': str(self.checkpoint), 'loader': {},
            'controlnet_path': str(self.cn_dir),
            'ip_path': str(self.faceid / FACEID_WEIGHT),
            'clip_path': 'enc'}
        adapter._face_embedding = lambda ref: [0.02] * 512
        adapter._clip_tokens = lambda ref: deluxe_tokens()
        self.generate(adapter, reference_image='ref.png')
        self.assertEqual(len(plus._forward_pre_hooks), 1)
        self.assertEqual(len(adapter._deluxe_hooks), 1)
        self.assertEqual(adapter.faceid_projection,
                         FACEID_PROJECTION_PLUS)

        self.generate(adapter, prompt='an empty dive bar')
        self.assertEqual(plus._forward_pre_hooks, [])
        self.assertEqual(adapter._deluxe_hooks, [])
        self.assertIsInstance(adapter.pipe, _PlainPipe)
        self.assertEqual(adapter.pipe.ip_calls, [])
        self.assertNotIn('ip_adapter_image_embeds',
                         adapter.pipe.kwargs)
        self.assertEqual(adapter.faceid_projection,
                         FACEID_PROJECTION_NONE)

        self.generate(adapter, reference_image='ref.png')
        self.assertIsInstance(adapter.pipe, _PlainPipe)
        self.assertEqual(len(adapter.pipe.ip_calls), 1)
        self.assertIn('ip_adapter_image_embeds',
                      adapter.pipe.kwargs)
        self.assertEqual(adapter._deluxe_hooks, [])


class ShapeTensor:
    """Tensor stand-in carrying only a shape: the projection spec
    reads shapes, and values are irrelevant at this boundary."""

    def __init__(self, shape):
        self.shape = tuple(shape)


def plus_shaped_image_proj_sd(**overrides):
    """A Plus v2 image_proj state dict at tiny dims: the plain
    ID-path tensors (proj.0 (16,8) -> mult 2, norm (4,) -> cross 4,
    proj.2 rows 12 -> 3 tokens) PLUS the perceiver_resampler keys
    of the CLIP half the downgrade surrenders by design."""
    sd = {
        'proj.0.weight': ShapeTensor((16, 8)),
        'proj.0.bias': ShapeTensor((16,)),
        'proj.2.weight': ShapeTensor((12, 16)),
        'proj.2.bias': ShapeTensor((12,)),
        'norm.weight': ShapeTensor((4,)),
        'norm.bias': ShapeTensor((4,)),
        'perceiver_resampler.proj_in.weight': ShapeTensor((6, 99)),
        'perceiver_resampler.proj_out.weight': ShapeTensor((4, 6)),
        'perceiver_resampler.layers.0.0.to_q.weight':
            ShapeTensor((64, 6)),
    }
    sd.update(overrides)
    return sd


class IPAdapterFaceIDImageProjection:
    """Stand-in for the diffusers PLAIN FaceID projection:
    strict-loads a state dict by key + shape (the real load's
    contract) and its forward passes embeds through WITHOUT any
    clip_embeds -- the behavior the swap is buying."""

    def __init__(self, cross_attention_dim=None, image_embed_dim=None,
                 mult=None, num_tokens=None):
        self.ctor = dict(cross_attention_dim=cross_attention_dim,
                         image_embed_dim=image_embed_dim, mult=mult,
                         num_tokens=num_tokens)
        self.loaded_sd = None

    def _expected(self):
        inner = self.ctor['image_embed_dim'] * self.ctor['mult']
        out = (self.ctor['cross_attention_dim']
               * self.ctor['num_tokens'])
        return {'ff.net.0.proj.weight':
                    (inner, self.ctor['image_embed_dim']),
                'ff.net.0.proj.bias': (inner,),
                'ff.net.2.weight': (out, inner),
                'ff.net.2.bias': (out,),
                'norm.weight': (self.ctor['cross_attention_dim'],),
                'norm.bias': (self.ctor['cross_attention_dim'],)}

    def load_state_dict(self, sd, strict=True):
        expected = self._expected()
        if strict:
            missing = [k for k in expected if k not in sd]
            unexpected = [k for k in sd if k not in expected]
            bad = [k for k in expected
                   if k in sd and tuple(sd[k].shape) != expected[k]]
            if missing or unexpected or bad:
                raise RuntimeError(
                    'strict load failed: missing=%s unexpected=%s '
                    'shape=%s' % (missing, unexpected, bad))
        self.loaded_sd = dict(sd)

    def forward(self, image_embeds):
        return ('plain-projected', image_embeds)

    __call__ = forward


class IPAdapterFaceIDPlusImageProjection:
    """Stand-in faithful to diffusers 0.40's Plus projection in
    the ways that matter: its forward dereferences clip_embeds,
    which is None and assigned nowhere; and -- the real class
    being an nn.Module -- it carries torch's forward-pre-hook
    surface (register_forward_pre_hook returning a removable
    handle, hooks firing in registration order inside __call__
    before forward) plus a weight device/dtype tag the PR #69
    tests flip between wiring and call to model CPU offload
    moving the module's parameters to the execution device.
    The forward enforces the device contract the live job
    died on: clip_embeds on a different device tag than the
    incoming ID embeds is the addmm mismatch, verbatim."""

    def __init__(self):
        self.clip_embeds = None
        self.shortcut = False
        self.weight_dtype = 'float32'
        self.weight_device = 'cpu'
        self._forward_pre_hooks = []

    def parameters(self):
        return iter([SimpleNamespace(dtype=self.weight_dtype,
                                     device=self.weight_device)])

    def register_forward_pre_hook(self, hook):
        self._forward_pre_hooks.append(hook)
        registry = self._forward_pre_hooks

        class _Handle:
            def remove(self):
                if hook in registry:
                    registry.remove(hook)

        return _Handle()

    def forward(self, image_embeds):
        if self.clip_embeds is None:
            return self.clip_embeds.dtype  # AttributeError, 0.40
        clip_device = getattr(self.clip_embeds, 'device', None)
        if clip_device is not None \
                and clip_device != image_embeds.device:
            raise RuntimeError(
                'Expected all tensors to be on the same device, '
                'but got mat1 is on %s, different from other '
                'tensors on %s (when checking argument in method '
                'wrapper_CUDA_addmm)'
                % (clip_device, image_embeds.device))
        return ('plus-projected', self.clip_embeds)

    def __call__(self, image_embeds):
        args = (image_embeds,)
        for hook in list(self._forward_pre_hooks):
            outcome = hook(self, args)
            if outcome is not None:
                args = outcome
        return self.forward(*args)


class MultiIPAdapterImageProjection:
    """Stand-in for the UNet's encoder_hid_proj wrapper: forwards
    each embeds entry through its own projection layer."""

    def __init__(self, layers):
        self.image_projection_layers = list(layers)

    def forward(self, image_embeds):
        return [layer(entry) for layer, entry
                in zip(self.image_projection_layers, image_embeds)]

    __call__ = forward


class FaceIdPlainProjectionSwapTests(unittest.TestCase):
    """The Plus->plain projection swap: the installed Plus v2
    weights load as a projection whose forward can only crash in
    diffusers 0.40 (clip_embeds is never assigned); the adapter
    rebuilds the layer as the plain projection from the SAME
    file's ID-path weights, strict-loaded, and records the
    downgrade. Stand-ins sit only at the weight/library boundary;
    the spec formulas and the swap logic are production code."""

    def setUp(self):
        import sys
        from unittest import mock
        self.mock = mock
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        folder = Path(self.temp.name) / 'faceid'
        folder.mkdir()
        (folder / FACEID_WEIGHT).write_bytes(b'x')
        (folder / FACEID_LORA).write_bytes(b'x')
        self.ip_path = str(folder / FACEID_WEIGHT)
        embeddings = SimpleNamespace(
            IPAdapterFaceIDImageProjection=
            IPAdapterFaceIDImageProjection)
        self.modules = {
            'diffusers': SimpleNamespace(),
            'diffusers.models': SimpleNamespace(),
            'diffusers.models.embeddings': embeddings}

    def make_pipe(self, layers):
        multi = MultiIPAdapterImageProjection(layers)
        return SimpleNamespace(
            unet=SimpleNamespace(encoder_hid_proj=multi)), multi

    def make_adapter(self, sd):
        adapter = SdxlAdapter()
        adapter._faceid_image_proj_state_dict = (
            lambda folder, weight_name: sd)
        return adapter

    def swap(self, adapter, pipe):
        import sys
        with self.mock.patch.dict(sys.modules, self.modules):
            adapter._swap_plus_projection(pipe, self.ip_path)

    def test_spec_formulas_and_renames(self):
        ctor, renamed = faceid_plain_projection_spec(
            plus_shaped_image_proj_sd())
        self.assertEqual(ctor, dict(cross_attention_dim=4,
                                    image_embed_dim=8, mult=2,
                                    num_tokens=3))
        self.assertEqual(
            set(renamed),
            {'ff.net.0.proj.weight', 'ff.net.0.proj.bias',
             'ff.net.2.weight', 'ff.net.2.bias',
             'norm.weight', 'norm.bias'})
        # The surrendered CLIP half is excluded by design.
        self.assertFalse(any('perceiver' in k for k in renamed))

    def test_swap_replaces_plus_and_embeds_flow(self):
        plus = IPAdapterFaceIDPlusImageProjection()
        pipe, multi = self.make_pipe([plus])
        entry = faceid_embeds_entry([0.01] * 512, FakeTorch)
        # Pre-swap, the Plus layer is the live third wall.
        with self.assertRaises(AttributeError):
            multi([entry])
        adapter = self.make_adapter(plus_shaped_image_proj_sd())
        with self.assertLogs('studio_model_swap', level='WARNING'):
            self.swap(adapter, pipe)
        layer = multi.image_projection_layers[0]
        self.assertIsInstance(layer, IPAdapterFaceIDImageProjection)
        self.assertEqual(layer.ctor, dict(cross_attention_dim=4,
                                          image_embed_dim=8, mult=2,
                                          num_tokens=3))
        self.assertEqual(set(layer.loaded_sd),
                         {'ff.net.0.proj.weight',
                          'ff.net.0.proj.bias', 'ff.net.2.weight',
                          'ff.net.2.bias', 'norm.weight',
                          'norm.bias'})
        # Post-swap the PR #66 embeds entry flows through the
        # Multi wrapper with no clip_embeds dereference.
        self.assertEqual(multi([entry]),
                         [('plain-projected', entry)])
        # The downgrade is recorded on the adapter state.
        self.assertEqual(adapter.faceid_projection,
                         FACEID_PROJECTION_PLAIN)
        self.assertIn('plus-v2 clip half unavailable',
                      adapter.faceid_projection)

    def test_no_plus_is_a_noop(self):
        plain = IPAdapterFaceIDImageProjection(
            cross_attention_dim=4, image_embed_dim=8, mult=2,
            num_tokens=3)
        pipe, multi = self.make_pipe([plain])
        adapter = self.make_adapter(plus_shaped_image_proj_sd())
        self.swap(adapter, pipe)
        self.assertIs(multi.image_projection_layers[0], plain)
        self.assertEqual(adapter.faceid_projection, 'plain')
        # A pipe with no projection surface at all: also a no-op.
        bare = SimpleNamespace()
        adapter._swap_plus_projection(bare, self.ip_path)
        self.assertIsNone(adapter.faceid_projection)

    def test_missing_id_path_tensor_refuses_and_keeps_plus(self):
        sd = plus_shaped_image_proj_sd()
        del sd['proj.2.weight']
        plus = IPAdapterFaceIDPlusImageProjection()
        pipe, multi = self.make_pipe([plus])
        adapter = self.make_adapter(sd)
        with self.assertRaisesRegex(SwapError, 'proj.2.weight'):
            self.swap(adapter, pipe)
        self.assertIs(multi.image_projection_layers[0], plus)
        self.assertIsNone(adapter.faceid_projection)

    def test_indivisible_shapes_refuse_and_keep_plus(self):
        sd = plus_shaped_image_proj_sd(
            **{'proj.2.weight': ShapeTensor((13, 16))})
        plus = IPAdapterFaceIDPlusImageProjection()
        pipe, multi = self.make_pipe([plus])
        adapter = self.make_adapter(sd)
        with self.assertRaisesRegex(SwapError, 'do not fit'):
            self.swap(adapter, pipe)
        self.assertIs(multi.image_projection_layers[0], plus)

    def test_strict_load_failure_refuses_and_keeps_plus(self):
        # proj.0.bias at a shape the spec never reads: the renamed
        # dict reaches load_state_dict, which refuses it strict.
        sd = plus_shaped_image_proj_sd(
            **{'proj.0.bias': ShapeTensor((99,))})
        plus = IPAdapterFaceIDPlusImageProjection()
        pipe, multi = self.make_pipe([plus])
        adapter = self.make_adapter(sd)
        with self.assertRaisesRegex(SwapError, 'strict-load'):
            self.swap(adapter, pipe)
        self.assertIs(multi.image_projection_layers[0], plus)
        self.assertIsNone(adapter.faceid_projection)


class SdxlLastHopTests(unittest.TestCase):
    """Real studio.Studio.start_image against patched roots (the
    test_studio.py pattern), a real ModelResidency holding a fake
    SDXL adapter, and a booby-trapped Qwen Service."""

    def setUp(self):
        import studio
        from unittest.mock import patch
        self.studio = studio
        self.patch = patch
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.patches = [
            patch.object(studio, 'UPLOADS', root / 'uploads'),
            patch.object(studio, 'JOBS', root / 'jobs'),
            patch.object(studio, 'IMAGE_JOBS', root / 'image-jobs'),
            patch.object(studio, 'VOICE_DATA', root / 'voices')]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in self.patches])
        studio.UPLOADS.mkdir(parents=True)
        studio.JOBS.mkdir(parents=True)
        self.app = studio.Studio()
        self.adapter = FakeSdxlAdapter()
        self.app.swap_residency = sdxl_residency(self.adapter)
        # PR #95 (the shared teardown contract, studio_test_support):
        # this Studio's roots are patched INTO the temp tree, so
        # its finish threads write there too. Registered after the
        # patch-stop cleanup, so LIFO drains the threads first,
        # then unpatches, then the tree is removed.
        from studio_test_support import arm_studio_teardown
        arm_studio_teardown(self, lambda: self.app)

    def wait_done(self):
        for _ in range(500):
            if not self.app.image_current:
                return
            _time.sleep(0.01)
        self.fail('image job never finished (lock still held)')

    def saved(self, row):
        return json.loads(
            (self.studio.IMAGE_JOBS / row['id'] / 'job.json')
            .read_text(encoding='utf-8'))

    def write_anchor(self, name='anchor.png', size=(20, 10)):
        from PIL import Image
        Image.new('RGB', size, (0, 0, 255)).save(
            self.studio.UPLOADS / name)
        return name

    def test_sdxl_job_generates_through_adapter_not_qwen(self):
        self.write_anchor()
        with self.patch(
                'freevideo_engine.image_gen.service.Service',
                side_effect=AssertionError('Qwen Service constructed')
        ) as service:
            row = self.app.start_image(dict(
                prompt='A portrait', negative_prompt='blurry',
                model_id='image-sdxl-realvis', images=['anchor.png'],
                seed=424242, width=832, height=1216,
                ip_adapter_scale=0.8))
            self.wait_done()
        service.assert_not_called()
        self.assertIsNone(self.app.image_service)
        saved = self.saved(row)
        self.assertEqual(saved['status'], 'completed',
                         saved.get('message'))
        self.assertEqual(saved['settings']['model_id'],
                         'image-sdxl-realvis')
        self.assertFalse(saved['checkpoint_capable'])
        # The job's image IS the adapter's distinctive output.
        from PIL import Image
        with Image.open(self.studio.UPLOADS / saved['image']) as im:
            self.assertEqual(im.size, FakeSdxlAdapter.SIZE)
            self.assertEqual(im.convert('RGB').getpixel((0, 0)),
                             FakeSdxlAdapter.COLOR)
        # The adapter got the job's fields, reference resolved from
        # its asset id to the actual image, scale passed through.
        self.assertEqual(len(self.adapter.calls), 1)
        call = self.adapter.calls[0]
        self.assertEqual(call['prompt'], 'A portrait')
        self.assertEqual(call['negative_prompt'], 'blurry')
        self.assertEqual(call['seed'], 424242)
        self.assertEqual((call['width'], call['height']), (832, 1216))
        self.assertEqual(call['ip_adapter_scale'], 0.8)
        self.assertEqual(call['reference_image'].size, (20, 10))

    def test_adapter_failure_fails_clean_and_releases_lock(self):
        self.adapter.fail = 'FaceID weights are not installed (fake)'
        row = self.app.start_image(dict(
            prompt='A portrait', model_id='image-sdxl-realvis',
            images=[], seed=1))
        self.wait_done()
        saved = self.saved(row)
        self.assertEqual(saved['status'], 'failed')
        self.assertIn('FaceID weights are not installed',
                      saved['message'])
        self.assertIsNone(self.app.image_current)
        # The lock is truly released: a follow-up job runs.
        self.adapter.fail = None
        row2 = self.app.start_image(dict(
            prompt='A portrait', model_id='image-sdxl-realvis',
            images=[], seed=2))
        self.wait_done()
        self.assertEqual(self.saved(row2)['status'], 'completed')

    def test_sdxl_model_id_without_residency_fails_named(self):
        self.app.swap_residency = None
        with self.assertRaisesRegex(ValueError, 'not resident'):
            self.app.start_image(dict(
                prompt='A portrait', model_id='image-sdxl-realvis',
                images=[], seed=1))
        self.assertFalse(list(self.studio.IMAGE_JOBS.glob('*/job.json')))

    def qwen_service(self):
        from unittest.mock import Mock
        produced = self.studio.UPLOADS / 'freevideo-image'
        produced.mkdir(exist_ok=True)
        (produced / 'result.png').write_bytes(b'qwen image')
        service = Mock()
        service.start.return_value = {'job': 'private-key'}
        service.status.return_value = {
            'phase': 'complete', 'file': 'freevideo-image/result.png',
            'seconds': 1}
        self.app.image_info = Mock(return_value={'ready': True})
        self.app.image_service = service
        return service

    def test_no_model_id_still_routes_to_qwen_service(self):
        service = self.qwen_service()
        row = self.app.start_image(dict(
            prompt='A green teapot', images=[], width=768,
            height=768, seed=None))
        self.wait_done()
        self.assertEqual(self.saved(row)['status'], 'completed')
        self.assertEqual(service.start.call_count, 1)
        value = service.start.call_args.args[1]
        self.assertNotIn('model_id', value)
        self.assertFalse(self.adapter.calls)

    def test_non_sdxl_model_id_still_routes_to_qwen_service(self):
        service = self.qwen_service()
        row = self.app.start_image(dict(
            prompt='A green teapot', model_id='image-qwen', images=[],
            width=768, height=768, seed=None))
        self.wait_done()
        self.assertEqual(self.saved(row)['status'], 'completed')
        self.assertEqual(service.start.call_count, 1)
        self.assertFalse(self.adapter.calls)


class SdxlQueueHopTests(unittest.TestCase):
    """End to end through the real JobQueue: enqueue an SDXL image
    job, tick, and the completed job's image is the resident
    adapter's output -- the queue's residency is the very instance
    start_image generated through."""

    def setUp(self):
        import studio
        from unittest.mock import patch
        from workspace_store import WorkspaceStore
        from studio_queue import JobQueue
        self.studio = studio
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name) / 'root')
        self.w = self.store.create('SDXL hop test')['id']
        folder = self.store.folder(self.w)
        self.app = studio.Studio(folder)
        self.adapter = FakeSdxlAdapter()
        hub = SimpleNamespace(
            store=self.store, gate=threading.RLock(), reserved=False,
            instances={}, busy=lambda **kw: False)
        hub.studio = lambda w: self.app
        self.queue = JobQueue(hub)
        self.queue.available_gpu = lambda row: True
        self.queue.residency = ModelResidency(
            adapters={'sdxl-diffusers': self.adapter},
            probe=lambda: 1 << 20)
        from PIL import Image
        (folder / 'uploads').mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (20, 10), (0, 0, 255)).save(
            folder / 'uploads' / 'anchor.png')
        self.folder = folder
        # PR #95 (the shared teardown contract, studio_test_support):
        # a completed hop leaves the Studio's finish_auto_audit
        # thread writing into this tree; drain it before the
        # TemporaryDirectory is removed (this suite wore the
        # WinError 145 form of the flake in PR #93's CI).
        from studio_test_support import arm_studio_teardown
        arm_studio_teardown(self, lambda: self.app)

    def test_queue_dispatched_sdxl_job_completes_via_adapter(self):
        row = self.queue.enqueue(self.w, 'image', dict(
            prompt='A portrait', model_id='image-sdxl-realvis',
            images=['anchor.png'], seed=424242))
        self.queue.tick()
        for _ in range(500):
            if not self.app.image_current:
                break
            _time.sleep(0.01)
        self.assertIsNone(self.app.image_current)
        saved = json.loads(
            (self.folder / 'image-jobs' / row['id'] / 'job.json')
            .read_text(encoding='utf-8'))
        self.assertEqual(saved['status'], 'completed',
                         saved.get('message'))
        self.assertEqual(saved['settings']['model_id'],
                         'image-sdxl-realvis')
        self.assertFalse(saved['checkpoint_capable'])
        from PIL import Image
        with Image.open(self.folder / 'uploads' / saved['image']) as im:
            self.assertEqual(im.size, FakeSdxlAdapter.SIZE)
            self.assertEqual(im.convert('RGB').getpixel((0, 0)),
                             FakeSdxlAdapter.COLOR)
        self.assertEqual(len(self.adapter.calls), 1)
        self.assertIsNone(self.app.image_service)
        self.queue.tick()
        job = next(j for j in self.queue.doc['jobs']
                   if j['id'] == row['id'])
        self.assertEqual(job['status'], 'completed')


def _write_lora_fixture(path, keys):
    """A minimal safetensors file carrying exactly `keys`: JSON
    header (8-byte little-endian length prefix) + zero payload.
    Enough for the header-only dialect check; no tensor data is
    ever read by the code under test."""
    header = {}
    offset = 0
    for key in keys:
        header[key] = {'dtype': 'F32', 'shape': [1],
                       'data_offsets': [offset, offset + 4]}
        offset += 4
    head = json.dumps(header).encode('utf-8')
    Path(path).write_bytes(len(head).to_bytes(8, 'little') + head
                           + b'\x00' * offset)


# The pinned ai-toolkit's SDXL save dialect (SPIKE.md Q2): kohya
# keys, lora_unet_-prefixed for a UNet-only network save.
KOHYA_FIXTURE_KEYS = [
    'lora_unet_down_blocks_1_attentions_1_transformer_blocks_0_'
    'attn1_to_q.lora_down.weight',
    'lora_unet_down_blocks_1_attentions_1_transformer_blocks_0_'
    'attn1_to_q.lora_up.weight',
    'lora_unet_down_blocks_1_attentions_1_transformer_blocks_0_'
    'attn1_to_q.alpha',
    'lora_unet_up_blocks_0_attentions_1_transformer_blocks_0_'
    'attn2_to_v.lora_down.weight']


class _LoraPlainPipe(_VariantPipeBase):
    """Recording pipe for the PR #77 tests: captures the LoRA
    surface (load_lora_weights calls with their kwargs, and every
    set_adapters call) the base stand-in discards."""

    def __init__(self):
        super().__init__()
        self.lora_calls = []
        self.adapters_set = []

    def load_lora_weights(self, *args, **kwargs):
        self.lora_calls.append((args, kwargs))

    def set_adapters(self, *args, **kwargs):
        self.adapters_set.append((args, kwargs))


class _LoraControlNetPipe(_LoraPlainPipe):
    pass


class SdxlTrainedLoraBuildTests(unittest.TestCase):
    """PR #77: the trained LoRA is a third build dimension --
    (pipeline class, faceid, (lora id, scale) | None). A LoRA job
    loads the queue-resolved file through load_lora_weights under
    the name 'trained_lora' and states its weight via
    set_adapters; the FaceID companion keeps its historical
    UNNAMED load on every build without a trained LoRA, and is
    named 'faceid' only on a stacked build, where both adapters
    must be independently weighted (the bake-off's third arm:
    trained LoRA + FaceID at ip_adapter_scale 0.8). Same boundary
    discipline as SdxlNoRefFaceIdBuildTests: real load()/
    generate(), recording pipes at the weight boundary."""

    LORA_ID = 'nyxie-sdxl-500'
    LORA_SHA = 'cd' * 32

    def setUp(self):
        import sys
        from unittest import mock
        self.mock = mock
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        tmp = Path(self.temp.name)
        self.checkpoint = tmp / 'ckpt.safetensors'
        self.checkpoint.write_bytes(b'x')
        faceid = tmp / 'faceid'
        faceid.mkdir()
        (faceid / FACEID_WEIGHT).write_bytes(b'x')
        (faceid / FACEID_LORA).write_bytes(b'x')
        self.faceid = faceid
        self.cn_dir = tmp / 'controlnet'
        self.cn_dir.mkdir()
        self.lora_dir = tmp / 'loras'
        self.lora_dir.mkdir()
        self.lora_file = self.lora_dir / 'nyxie-sdxl-500.safetensors'
        _write_lora_fixture(self.lora_file, KOHYA_FIXTURE_KEYS)
        fake_diffusers = SimpleNamespace(
            StableDiffusionXLPipeline=_LoraPlainPipe,
            StableDiffusionXLControlNetPipeline=_LoraControlNetPipe,
            ControlNetModel=type(
                'FakeControlNet', (),
                {'from_pretrained': classmethod(
                    lambda cls, p, **k: SimpleNamespace())}))
        self.modules = {'torch': FakeTorch,
                        'diffusers': fake_diffusers}

    def load_adapter(self):
        components = {'controlnet-openpose': str(self.cn_dir),
                      'ip-adapter-faceid':
                      str(self.faceid / FACEID_WEIGHT)}
        entry = {'paths': [str(self.checkpoint)], 'loader': {},
                 'components': components}
        adapter = SdxlAdapter()
        adapter._face_embedding = lambda ref: [0.02] * 512
        import sys
        with self.mock.patch.dict(sys.modules, self.modules):
            adapter.load('image-sdxl-realvis', entry)
        return adapter

    def generate(self, adapter, prompt='a scene', **kwargs):
        import sys
        with self.mock.patch.dict(sys.modules, self.modules):
            return adapter.generate(prompt, **kwargs)

    def gen_lora(self, adapter, scale=0.7, **kwargs):
        return self.generate(
            adapter, lora_id=self.LORA_ID,
            lora_path=str(self.lora_file),
            lora_sha256=self.LORA_SHA, lora_scale=scale, **kwargs)

    def test_initial_build_keeps_companion_unnamed(self):
        # Side by side: load()'s historical build is untouched --
        # companion loaded unnamed, set_adapters never called.
        adapter = self.load_adapter()
        self.assertIsInstance(adapter.pipe, _LoraControlNetPipe)
        self.assertEqual(len(adapter.pipe.lora_calls), 1)
        args, kwargs = adapter.pipe.lora_calls[0]
        self.assertEqual(kwargs, {'weight_name': FACEID_LORA})
        self.assertEqual(adapter.pipe.adapters_set, [])
        self.assertIsNone(adapter._build_lora)

    def test_lora_only_job_loads_named_at_scale(self):
        adapter = self.load_adapter()
        self.gen_lora(adapter, scale=0.7)
        pipe = adapter.pipe
        self.assertIsInstance(pipe, _LoraPlainPipe)
        self.assertEqual(pipe.ip_calls, [])
        self.assertEqual(
            pipe.lora_calls,
            [((str(self.lora_dir),),
              {'weight_name': 'nyxie-sdxl-500.safetensors',
               'adapter_name': TRAINED_LORA_ADAPTER})])
        self.assertEqual(
            pipe.adapters_set,
            [(([TRAINED_LORA_ADAPTER],),
              {'adapter_weights': [0.7]})])
        self.assertEqual(adapter.variant_switches,
                         ['plain+lora[nyxie-sdxl-500@0.7]'])
        self.assertEqual(adapter._build_lora,
                         (('nyxie-sdxl-500', 0.7),))
        self.assertEqual(adapter.lora_used,
                         {'id': 'nyxie-sdxl-500', 'scale': 0.7})

    def test_lora_job_and_plain_job_never_share_a_build(self):
        adapter = self.load_adapter()
        self.gen_lora(adapter, scale=0.7)
        lora_pipe = adapter.pipe
        # A following LoRA-less job switches OFF the LoRA build:
        # it must not generate under the previous job's LoRA.
        self.generate(adapter)
        self.assertIsNot(adapter.pipe, lora_pipe)
        self.assertIsInstance(adapter.pipe, _LoraPlainPipe)
        self.assertEqual(adapter.pipe.lora_calls, [])
        self.assertEqual(adapter.pipe.adapters_set, [])
        self.assertIsNone(adapter._build_lora)
        self.assertIsNone(adapter.lora_used)
        # And a scale change alone is a build switch too.
        self.gen_lora(adapter, scale=0.7)
        self.gen_lora(adapter, scale=0.9)
        self.assertEqual(
            adapter.variant_switches,
            ['plain+lora[nyxie-sdxl-500@0.7]', 'plain',
             'plain+lora[nyxie-sdxl-500@0.7]',
             'plain+lora[nyxie-sdxl-500@0.9]'])
        self.assertEqual(adapter.lora_used,
                         {'id': 'nyxie-sdxl-500', 'scale': 0.9})

    def test_stack_arm_lora_plus_faceid_independent_scales(self):
        # The bake-off's third arm at contract level: trained LoRA
        # + FaceID, FaceID strength on ip_adapter_scale (0.8), the
        # LoRA blend on set_adapters -- two dials, independent.
        adapter = self.load_adapter()
        self.gen_lora(adapter, scale=1.0, reference_image='ref.png',
                      ip_adapter_scale=0.8)
        pipe = adapter.pipe
        self.assertIsInstance(pipe, _LoraPlainPipe)
        self.assertEqual(adapter.variant_switches,
                         ['plain+faceid+lora[nyxie-sdxl-500@1]'])
        self.assertEqual(len(pipe.ip_calls), 1)
        self.assertEqual(len(pipe.lora_calls), 2)
        companion, trained = pipe.lora_calls
        self.assertEqual(companion[1],
                         {'weight_name': FACEID_LORA,
                          'adapter_name': FACEID_LORA_ADAPTER})
        self.assertEqual(trained[1],
                         {'weight_name': 'nyxie-sdxl-500.safetensors',
                          'adapter_name': TRAINED_LORA_ADAPTER})
        self.assertEqual(
            pipe.adapters_set,
            [(([FACEID_LORA_ADAPTER, TRAINED_LORA_ADAPTER],),
              {'adapter_weights': [1.0, 1.0]})])
        self.assertEqual(pipe.scale, 0.8)
        self.assertIn('ip_adapter_image_embeds', pipe.kwargs)
        self.assertEqual(adapter.lora_used,
                         {'id': 'nyxie-sdxl-500', 'scale': 1.0})

    def test_companion_stays_unnamed_without_trained_lora(self):
        # Byte-for-byte anchor for the pre-#77 reference path.
        adapter = self.load_adapter()
        self.generate(adapter, reference_image='ref.png')
        pipe = adapter.pipe
        self.assertEqual(len(pipe.lora_calls), 1)
        self.assertEqual(pipe.lora_calls[0][1],
                         {'weight_name': FACEID_LORA})
        self.assertEqual(pipe.adapters_set, [])
        self.assertIsNone(adapter.lora_used)

    def test_pose_plus_lora_build(self):
        adapter = self.load_adapter()
        self.gen_lora(adapter, scale=0.7, pose_image='pose.png')
        pipe = adapter.pipe
        self.assertIsInstance(pipe, _LoraControlNetPipe)
        self.assertEqual(pipe.kwargs['image'], 'pose.png')
        self.assertEqual(adapter.variant_switches,
                         ['controlnet+lora[nyxie-sdxl-500@0.7]'])
        self.assertEqual(len(pipe.lora_calls), 1)
        self.assertEqual(pipe.lora_calls[0][1]['adapter_name'],
                         TRAINED_LORA_ADAPTER)

    def test_partial_triple_and_orphan_scale_are_stated(self):
        adapter = self.load_adapter()
        with self.assertRaises(SwapError) as caught:
            self.generate(adapter, lora_id='nyxie-sdxl-500')
        self.assertIn('queue-resolved triple',
                      str(caught.exception))
        with self.assertRaises(SwapError) as caught:
            self.generate(adapter, lora_id='nyxie-sdxl-500',
                          lora_path=str(self.lora_file))
        self.assertIn('queue-resolved triple',
                      str(caught.exception))
        with self.assertRaises(SwapError) as caught:
            self.generate(adapter, lora_scale=0.5)
        self.assertIn('without a LoRA', str(caught.exception))

    def test_missing_lora_file_fails_the_build_named(self):
        adapter = self.load_adapter()
        with self.assertRaises(SwapError) as caught:
            self.generate(
                adapter, lora_id='nyxie-sdxl-500',
                lora_path=str(Path(self.temp.name) / 'gone.safetensors'),
                lora_sha256=self.LORA_SHA, lora_scale=1.0)
        self.assertIn('trained LoRA file is missing',
                      str(caught.exception))
        self.assertIsNone(adapter._build_lora)

    def test_wrong_dialect_fails_before_any_load(self):
        bad = self.lora_dir / 'diffusers-dialect.safetensors'
        _write_lora_fixture(bad, [
            'unet.down_blocks.0.attentions.0.to_q.lora_A.weight',
            'unet.down_blocks.0.attentions.0.to_q.lora_B.weight'])
        adapter = self.load_adapter()
        with self.assertRaises(SwapError) as caught:
            self.generate(adapter, lora_id='nyxie-sdxl-500',
                          lora_path=str(bad),
                          lora_sha256=self.LORA_SHA, lora_scale=1.0)
        self.assertIn('kohya', str(caught.exception))
        self.assertIsNone(adapter._build_lora)


class SdxlStackedLoraBuildTests(unittest.TestCase):
    """The two-LoRA stack on the SDXL adapter: each LoRA loads
    under its own adapter name, and ONE set_adapters call states
    the names and weights as parallel lists built in the same
    loop -- the alignment pin below fails if the scales ever
    swap between the two LoRAs. Same boundary discipline as
    SdxlTrainedLoraBuildTests: real load()/generate(), recording
    pipes at the weight boundary."""

    A_ID, B_ID = 'char-a', 'detail-b'
    A_SHA, B_SHA = 'aa' * 32, 'bb' * 32

    def setUp(self):
        from unittest import mock
        self.mock = mock
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        tmp = Path(self.temp.name)
        self.checkpoint = tmp / 'ckpt.safetensors'
        self.checkpoint.write_bytes(b'x')
        faceid = tmp / 'faceid'
        faceid.mkdir()
        (faceid / FACEID_WEIGHT).write_bytes(b'x')
        (faceid / FACEID_LORA).write_bytes(b'x')
        self.faceid = faceid
        self.cn_dir = tmp / 'controlnet'
        self.cn_dir.mkdir()
        self.lora_dir = tmp / 'loras'
        self.lora_dir.mkdir()
        self.a_file = self.lora_dir / 'char-a.safetensors'
        _write_lora_fixture(self.a_file, KOHYA_FIXTURE_KEYS)
        self.b_file = self.lora_dir / 'detail-b.safetensors'
        _write_lora_fixture(self.b_file, KOHYA_FIXTURE_KEYS)
        fake_diffusers = SimpleNamespace(
            StableDiffusionXLPipeline=_LoraPlainPipe,
            StableDiffusionXLControlNetPipeline=_LoraControlNetPipe,
            ControlNetModel=type(
                'FakeControlNet', (),
                {'from_pretrained': classmethod(
                    lambda cls, p, **k: SimpleNamespace())}))
        self.modules = {'torch': FakeTorch,
                        'diffusers': fake_diffusers}

    def load_adapter(self):
        import sys
        components = {'controlnet-openpose': str(self.cn_dir),
                      'ip-adapter-faceid':
                      str(self.faceid / FACEID_WEIGHT)}
        entry = {'paths': [str(self.checkpoint)], 'loader': {},
                 'components': components}
        adapter = SdxlAdapter()
        adapter._face_embedding = lambda ref: [0.02] * 512
        with self.mock.patch.dict(sys.modules, self.modules):
            adapter.load('image-sdxl-realvis', entry)
        return adapter

    def spec(self, which, scale):
        file = self.a_file if which == 'a' else self.b_file
        return {'id': self.A_ID if which == 'a' else self.B_ID,
                'path': str(file),
                'sha256': self.A_SHA if which == 'a' else self.B_SHA,
                'scale': scale}

    def gen_stack(self, adapter, specs, **kwargs):
        import sys
        with self.mock.patch.dict(sys.modules, self.modules):
            return adapter.generate('a scene', loras=specs, **kwargs)

    def test_two_adapters_named_and_weighted_in_payload_order(self):
        adapter = self.load_adapter()
        self.gen_stack(adapter, [self.spec('a', 0.5),
                                 self.spec('b', 1.5)])
        pipe = adapter.pipe
        self.assertIsInstance(pipe, _LoraPlainPipe)
        # Each LoRA loaded under its own name, from its own file.
        self.assertEqual(
            pipe.lora_calls,
            [((str(self.lora_dir),),
              {'weight_name': 'char-a.safetensors',
               'adapter_name': TRAINED_LORA_ADAPTER}),
             ((str(self.lora_dir),),
              {'weight_name': 'detail-b.safetensors',
               'adapter_name': TRAINED_LORA_ADAPTER + '_2'})])
        # THE alignment pin: one set_adapters call, names and
        # weights as parallel lists in payload order -- if the
        # scales swapped between the LoRAs, this fails.
        self.assertEqual(
            pipe.adapters_set,
            [(([TRAINED_LORA_ADAPTER, TRAINED_LORA_ADAPTER + '_2'],),
              {'adapter_weights': [0.5, 1.5]})])
        self.assertEqual(
            adapter.variant_switches,
            ['plain+lora[char-a@0.5+detail-b@1.5]'])
        self.assertEqual(adapter._build_lora,
                         (('char-a', 0.5), ('detail-b', 1.5)))
        self.assertEqual(adapter.loras_used, [
            {'id': 'char-a', 'scale': 0.5, 'sha256': self.A_SHA},
            {'id': 'detail-b', 'scale': 1.5, 'sha256': self.B_SHA}])
        self.assertIsNone(adapter.lora_used)

    def test_stack_with_faceid_companion_named_first(self):
        adapter = self.load_adapter()
        self.gen_stack(adapter, [self.spec('a', 0.5),
                                 self.spec('b', 1.5)],
                       reference_image='ref.png', ip_adapter_scale=0.8)
        pipe = adapter.pipe
        self.assertEqual(len(pipe.lora_calls), 3)
        companion = pipe.lora_calls[0]
        self.assertEqual(companion[1].get('adapter_name'),
                         FACEID_LORA_ADAPTER)
        self.assertEqual(
            pipe.adapters_set,
            [(([FACEID_LORA_ADAPTER, TRAINED_LORA_ADAPTER,
                TRAINED_LORA_ADAPTER + '_2'],),
              {'adapter_weights': [1.0, 0.5, 1.5]})])

    def test_stack_order_swap_is_a_new_build(self):
        adapter = self.load_adapter()
        self.gen_stack(adapter, [self.spec('a', 0.5),
                                 self.spec('b', 1.5)])
        first_pipe = adapter.pipe
        self.gen_stack(adapter, [self.spec('b', 1.5),
                                 self.spec('a', 0.5)])
        self.assertIsNot(adapter.pipe, first_pipe)
        self.assertEqual(
            adapter.variant_switches[-1],
            'plain+lora[detail-b@1.5+char-a@0.5]')

    def test_stack_and_singular_together_refused(self):
        import sys
        adapter = self.load_adapter()
        with self.mock.patch.dict(sys.modules, self.modules):
            with self.assertRaisesRegex(SwapError, 'never both'):
                adapter.generate(
                    'a scene', lora_id=self.A_ID,
                    lora_path=str(self.a_file),
                    lora_sha256=self.A_SHA,
                    loras=[self.spec('b', 1.0)])

    def test_partial_stack_spec_refused(self):
        import sys
        adapter = self.load_adapter()
        with self.mock.patch.dict(sys.modules, self.modules):
            with self.assertRaisesRegex(SwapError, 'queue-resolved spec'):
                adapter.generate('a scene', loras=[{'id': 'char-a'}])

    def test_stack_of_three_weights_align_by_adapter(self):
        # The generalized alignment pin: three entries at
        # distinct scales -- the exact set_adapters call fails
        # if ANY weight rotates onto the wrong adapter, not
        # just on a pairwise swap.
        adapter = self.load_adapter()
        third = {'id': 'hair-c', 'path': str(self.a_file),
                 'sha256': 'cc' * 32, 'scale': 1.5}
        self.gen_stack(adapter, [self.spec('a', 0.5),
                                 self.spec('b', 1.0), third])
        pipe = adapter.pipe
        self.assertEqual(
            [call[1]['adapter_name'] for call in pipe.lora_calls],
            [TRAINED_LORA_ADAPTER, TRAINED_LORA_ADAPTER + '_2',
             TRAINED_LORA_ADAPTER + '_3'])
        self.assertEqual(
            pipe.adapters_set,
            [(([TRAINED_LORA_ADAPTER, TRAINED_LORA_ADAPTER + '_2',
                TRAINED_LORA_ADAPTER + '_3'],),
              {'adapter_weights': [0.5, 1.0, 1.5]})])
        self.assertEqual(adapter._build_lora,
                         (('char-a', 0.5), ('detail-b', 1.0),
                          ('hair-c', 1.5)))

    def test_stack_over_the_sanity_bound_refused(self):
        import sys
        adapter = self.load_adapter()
        with self.mock.patch.dict(sys.modules, self.modules):
            with self.assertRaisesRegex(SwapError, 'one to eight'):
                adapter.generate(
                    'a scene',
                    loras=[self.spec('a', 1.0)] * 9)


class SdxlLoraDialectTests(unittest.TestCase):
    """The kohya all-keys-prefixed detection assertion (PR #77,
    test v): diffusers 0.40 converts a LoRA state dict iff EVERY
    key carries a kohya prefix; the adapter asserts the same
    dialect from the file header before loading. A toolkit
    network-only save (UNet keys + alpha) satisfies it;
    text-encoder keys (te1/te2) satisfy it; one foreign key
    defeats it."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)

    def fixture(self, name, keys):
        path = self.dir / name
        _write_lora_fixture(path, keys)
        return path

    def test_toolkit_unet_only_save_satisfies_detection(self):
        path = self.fixture('toolkit.safetensors', KOHYA_FIXTURE_KEYS)
        self.assertEqual(assert_kohya_lora_dialect(path),
                         KOHYA_FIXTURE_KEYS)

    def test_text_encoder_keys_satisfy_detection(self):
        keys = ['lora_te1_text_model_encoder_layers_0_self_attn_'
                'k_proj.lora_down.weight',
                'lora_te2_text_model_encoder_layers_0_self_attn_'
                'q_proj.lora_up.weight',
                'lora_te_text_model_encoder_layers_0_mlp_fc1.alpha']
        path = self.fixture('with-te.safetensors', keys)
        self.assertEqual(assert_kohya_lora_dialect(path), keys)

    def test_one_foreign_key_defeats_detection(self):
        path = self.fixture('mixed.safetensors',
                            KOHYA_FIXTURE_KEYS
                            + ['unet.something.lora_A.weight'])
        with self.assertRaises(SwapError) as caught:
            assert_kohya_lora_dialect(path)
        self.assertIn('kohya', str(caught.exception))

    def test_metadata_is_not_a_tensor_key(self):
        path = self.dir / 'meta.safetensors'
        header = {'__metadata__': {'format': 'pt'},
                  KOHYA_FIXTURE_KEYS[0]: {
                      'dtype': 'F32', 'shape': [1],
                      'data_offsets': [0, 4]}}
        head = json.dumps(header).encode('utf-8')
        path.write_bytes(len(head).to_bytes(8, 'little') + head
                         + b'\x00' * 4)
        self.assertEqual(safetensors_keys(path),
                         [KOHYA_FIXTURE_KEYS[0]])
        self.assertEqual(assert_kohya_lora_dialect(path),
                         [KOHYA_FIXTURE_KEYS[0]])

    def test_empty_and_malformed_files_are_stated(self):
        empty = self.fixture('empty.safetensors', [])
        with self.assertRaises(SwapError) as caught:
            assert_kohya_lora_dialect(empty)
        self.assertIn('no tensor keys', str(caught.exception))
        garbage = self.dir / 'garbage.safetensors'
        garbage.write_bytes(b'not a safetensors file at all')
        with self.assertRaises(SwapError):
            assert_kohya_lora_dialect(garbage)


class FakeLoraSdxlAdapter(FakeSdxlAdapter):
    """FakeSdxlAdapter + the lora_used record the real adapter
    stamps per job (PR #77): set from the generate kwargs exactly
    as SdxlAdapter.generate sets it from the build in force."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lora_used = None
        self.loras_used = None

    def generate(self, **kwargs):
        if kwargs.get('lora_id'):
            self.lora_used = {'id': kwargs['lora_id'],
                              'scale': kwargs.get('lora_scale', 1.0)}
        if kwargs.get('loras'):
            self.loras_used = [
                {'id': spec['id'], 'scale': spec['scale'],
                 'sha256': spec['sha256']}
                for spec in kwargs['loras']]
        return super().generate(**kwargs)


class SdxlLoraQueueHopTests(unittest.TestCase):
    """PR #77 end to end through the real JobQueue: settings.lora
    names a TRAINING-CATALOG id; the queue resolves it through
    the same catalog promote() writes, verifies the SHA at
    dispatch, and the resolved triple reaches the adapter. An
    unknown id, a tampered file (SHA mismatch) or an out-of-range
    scale fails the job clean with the reason BEFORE the adapter
    ever generates. A LoRA-less job is byte-for-byte the pre-#77
    hop."""

    def setUp(self):
        import studio
        from workspace_store import WorkspaceStore
        from studio_queue import JobQueue
        import studio_training as tr
        self.studio = studio
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name) / 'root')
        self.w = self.store.create('SDXL LoRA hop test')['id']
        folder = self.store.folder(self.w)
        self.app = studio.Studio(folder)
        self.adapter = FakeLoraSdxlAdapter()
        hub = SimpleNamespace(
            store=self.store, gate=threading.RLock(), reserved=False,
            instances={}, busy=lambda **kw: False)
        hub.studio = lambda w: self.app
        self.queue = JobQueue(hub)
        self.queue.available_gpu = lambda row: True
        self.queue.residency = ModelResidency(
            adapters={'sdxl-diffusers': self.adapter},
            probe=lambda: 1 << 20)
        self.folder = folder
        # The catalog fixture, written the way PR #76's promote
        # writes it: a real promote() of a training checkpoint
        # into the very catalog root the queue resolves through.
        # The source sits in a job-shaped folder (config.yaml in
        # the job root, checkpoint under output/) so promote()
        # records the producing profile's arch (PR #81's arch
        # guard refuses an arch-less entry on the SDXL route);
        # the fixture's assertions below are unchanged.
        source = (Path(self.store.root) / 'ckpt-src' / 'output'
                  / 'nyxieprime-sdxl_000000500.safetensors')
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b'trained-lora-bytes')
        (source.parent.parent / 'config.yaml').write_text(
            '  arch: sdxl\n', encoding='utf-8')
        self.entry = tr.promote(self.queue.training.root,
                                str(source), 'nyxie-sdxl-500')
        source2 = (Path(self.store.root) / 'ckpt-src2' / 'output'
                   / 'nyxiedetail-sdxl_000000300.safetensors')
        source2.parent.mkdir(parents=True, exist_ok=True)
        source2.write_bytes(b'trait-lora-bytes')
        (source2.parent.parent / 'config.yaml').write_text(
            '  arch: sdxl\n', encoding='utf-8')
        self.entry2 = tr.promote(self.queue.training.root,
                                 str(source2), 'nyxie-sdxl-detail')
        # PR #95 (the shared teardown contract, studio_test_support):
        # a completed hop leaves the Studio's finish_auto_audit
        # thread writing into this tree; drain it before the
        # TemporaryDirectory is removed (this suite wore the
        # WinError 32 form of the flake in PR #94's CI).
        from studio_test_support import arm_studio_teardown
        arm_studio_teardown(self, lambda: self.app)

    def dispatch(self, settings):
        row = self.queue.enqueue(self.w, 'image', settings)
        self.queue.tick()
        for _ in range(500):
            if not self.app.image_current:
                break
            _time.sleep(0.01)
        return row

    def queue_row(self, row):
        return next(j for j in self.queue.doc['jobs']
                    if j['id'] == row['id'])

    def saved_job(self, row):
        return json.loads(
            (self.folder / 'image-jobs' / row['id'] / 'job.json')
            .read_text(encoding='utf-8'))

    def test_lora_job_resolves_stamps_and_records(self):
        row = self.dispatch(dict(
            prompt='A portrait', model_id='image-sdxl-realvis',
            images=[], seed=424242, lora='nyxie-sdxl-500',
            lora_scale=0.8))
        saved = self.saved_job(row)
        self.assertEqual(saved['status'], 'completed',
                         saved.get('message'))
        self.assertEqual(len(self.adapter.calls), 1)
        call = self.adapter.calls[0]
        self.assertEqual(call['lora_id'], 'nyxie-sdxl-500')
        self.assertEqual(call['lora_path'], self.entry['path'])
        self.assertEqual(call['lora_sha256'], self.entry['sha256'])
        self.assertEqual(call['lora_scale'], 0.8)
        # The job record states the LoRA actually used.
        self.assertEqual(saved['lora'],
                         {'id': 'nyxie-sdxl-500', 'scale': 0.8})
        self.assertEqual(saved['settings']['_lora_path'],
                         self.entry['path'])
        self.assertEqual(saved['settings']['lora_scale'], 0.8)

    def test_unknown_lora_id_fails_clean_no_generation(self):
        row = self.dispatch(dict(
            prompt='A portrait', model_id='image-sdxl-realvis',
            images=[], seed=424242, lora='no-such-lora'))
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('unknown training-catalog LoRA id',
                      failed['message'])
        self.assertEqual(self.adapter.calls, [])

    def test_sha_mismatch_fails_clean_no_generation(self):
        Path(self.entry['path']).write_bytes(b'tampered bytes')
        row = self.dispatch(dict(
            prompt='A portrait', model_id='image-sdxl-realvis',
            images=[], seed=424242, lora='nyxie-sdxl-500'))
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('SHA-256', failed['message'])
        self.assertEqual(self.adapter.calls, [])

    def test_out_of_range_scale_fails_clean_no_generation(self):
        row = self.dispatch(dict(
            prompt='A portrait', model_id='image-sdxl-realvis',
            images=[], seed=424242, lora='nyxie-sdxl-500',
            lora_scale=3.5))
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('lora_scale', failed['message'])
        self.assertEqual(self.adapter.calls, [])

    def test_no_lora_job_is_the_pre_77_hop(self):
        row = self.dispatch(dict(
            prompt='A portrait', model_id='image-sdxl-realvis',
            images=[], seed=424242))
        saved = self.saved_job(row)
        self.assertEqual(saved['status'], 'completed',
                         saved.get('message'))
        self.assertEqual(len(self.adapter.calls), 1)
        self.assertNotIn('lora_id', self.adapter.calls[0])
        self.assertNotIn('lora', saved)
        self.assertIsNone(saved['settings'].get('_lora_path'))

    def test_direct_start_image_with_unresolved_lora_refused(self):
        self.app.swap_residency = sdxl_residency(self.adapter)
        with self.assertRaises(ValueError) as caught:
            self.app.start_image(dict(
                prompt='A portrait', model_id='image-sdxl-realvis',
                images=[], lora='nyxie-sdxl-500'))
        self.assertIn('not resolved', str(caught.exception))

    def test_stack_job_resolves_stamps_and_records(self):
        row = self.dispatch(dict(
            prompt='A portrait', model_id='image-sdxl-realvis',
            images=[], seed=424242,
            loras=[{'id': 'nyxie-sdxl-500', 'scale': 0.8},
                   {'id': 'nyxie-sdxl-detail', 'scale': 0.5}]))
        saved = self.saved_job(row)
        self.assertEqual(saved['status'], 'completed',
                         saved.get('message'))
        self.assertEqual(len(self.adapter.calls), 1)
        call = self.adapter.calls[0]
        self.assertEqual(call['loras'], [
            {'id': 'nyxie-sdxl-500', 'path': self.entry['path'],
             'sha256': self.entry['sha256'], 'scale': 0.8},
            {'id': 'nyxie-sdxl-detail', 'path': self.entry2['path'],
             'sha256': self.entry2['sha256'], 'scale': 0.5}])
        self.assertNotIn('lora_id', call)
        # The job record names every LoRA dispatched.
        self.assertEqual(saved['loras'], [
            {'id': 'nyxie-sdxl-500', 'scale': 0.8,
             'sha256': self.entry['sha256']},
            {'id': 'nyxie-sdxl-detail', 'scale': 0.5,
             'sha256': self.entry2['sha256']}])
        self.assertNotIn('lora', saved)

    def test_both_surfaces_refuse_by_name_no_generation(self):
        row = self.dispatch(dict(
            prompt='A portrait', model_id='image-sdxl-realvis',
            images=[], seed=424242, lora='nyxie-sdxl-500',
            loras=[{'id': 'nyxie-sdxl-detail'}]))
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('settings.lora and settings.loras',
                      failed['message'])
        self.assertEqual(self.adapter.calls, [])
        self.assertEqual(self.adapter.calls, [])


VITH_META = {'sha': '018e402774aeeddd60609b4ecdb7e298259dc729',
             'siblings': [
                 {'rfilename': 'models/image_encoder/config.json',
                  'size': 560, 'blobId': 'd' * 40},
                 {'rfilename': 'models/image_encoder/model.safetensors',
                  'lfs': {'size': 2528373448,
                          'sha256': '6ca9667da1ca9e0b0f75e46bb030f7e01'
                                    '1f44f86cbfb8d5a36590fcd7507b030'}},
                 {'rfilename': 'models/image_encoder/pytorch_model.bin',
                  'lfs': {'size': 2528481905,
                          'sha256': '3d3ec1e66737f77a4f3bc2df3c52eacefc'
                                    '69ce7825e2784183b1d4e9877d9193'}},
                 {'rfilename': 'sdxl_models/image_encoder/model.safetensors',
                  'lfs': {'size': 3689912664,
                          'sha256': '657723e09f46a7c3957df651601029f66'
                                    'b1748afb12b419816330f16ed45d64d'}}]}


class DeluxeFaceIdCatalogTests(unittest.TestCase):
    """The deluxe FaceID CLIP encoder catalog row: pinned to the
    verified ViT-H/14 source (h94/IP-Adapter models/image_encoder,
    hidden 1280), optional in resolution, exact in plan()."""

    def test_row_declares_the_verified_vith_config(self):
        row = CATALOG['image-sdxl-faceid-clip-vith']
        self.assertEqual(row['repo'], 'h94/IP-Adapter')
        self.assertEqual(row['revision'],
                         '018e402774aeeddd60609b4ecdb7e298259dc729')
        self.assertEqual(row['component'], FACEID_CLIP_COMPONENT)
        self.assertTrue(row['optional'])
        self.assertEqual(row['gpu_mib'], 0)
        # The pinned config values the row declares -- the Plus
        # proj_in is (2048, 1280); only the hidden-1280 encoder
        # can feed it. The sdxl_models sibling (hidden 1664) is
        # NOT the pinned source.
        self.assertEqual(row['clip_config'],
                         {'hidden_size': 1280, 'image_size': 224,
                          'patch_size': 14, 'num_hidden_layers': 32,
                          'projection_dim': 1024})
        self.assertEqual(row['file'],
                         'models/image_encoder/model.safetensors')
        reg = registry_entry('image-sdxl-realvis')
        self.assertEqual(reg['components'][FACEID_CLIP_COMPONENT],
                         'image-sdxl-faceid-clip-vith')

    def test_plan_pins_exactly_the_encoder_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Models(Path(tmp), opener=FakeHF(VITH_META))
            plan = models.plan('image-sdxl-faceid-clip-vith')
        self.assertEqual(plan['revision'],
                         '018e402774aeeddd60609b4ecdb7e298259dc729')
        self.assertEqual({f['file'] for f in plan['files']},
                         {'models/image_encoder/config.json',
                          'models/image_encoder/model.safetensors'})
        # The primary weights file sorts first; the pytorch bin
        # and the rejected bigG sibling tree are NOT in the plan.
        self.assertEqual(plan['files'][0]['file'],
                         'models/image_encoder/model.safetensors')
        self.assertEqual(
            plan['files'][0]['sha256'],
            '6ca9667da1ca9e0b0f75e46bb030f7e011f44f86cbfb8d5a36590'
            'fcd7507b030')
        self.assertEqual(plan['bytes'], 560 + 2528373448)

    def test_resolved_entry_omits_encoder_until_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mid, names in PACK_STUBS.items():
                stub_install(root, mid, names)
            reg = Models(root).resolved_entry('image-sdxl-realvis')
            self.assertNotIn(FACEID_CLIP_COMPONENT, reg['components'])
            self.assertIn('ip-adapter-faceid', reg['components'])
            stub_install(root, 'image-sdxl-faceid-clip-vith',
                         ['models/image_encoder/config.json',
                          'models/image_encoder/model.safetensors'])
            reg = Models(root).resolved_entry('image-sdxl-realvis')
            self.assertEqual(
                reg['components'][FACEID_CLIP_COMPONENT],
                str(root / 'image-sdxl-faceid-clip-vith'
                    / 'models' / 'image_encoder'
                    / 'model.safetensors'))


class DeluxeTokens:
    """Stand-in for one reference's penultimate CLIP hidden
    states, (1, seq, hidden) over nested lists: just the
    dim/shape/unsqueeze/to surface faceid_clip_embeds uses."""

    def __init__(self, data, dtype=None, device='cpu'):
        self.data = data
        self.dtype = dtype
        self.device = device

    @property
    def shape(self):
        dims = []
        node = self.data
        while isinstance(node, list):
            dims.append(len(node))
            node = node[0] if node else None
        return tuple(dims)

    def dim(self):
        return len(self.shape)

    def unsqueeze(self, dim):
        if dim == 0:
            return DeluxeTokens([self.data], self.dtype,
                                self.device)
        if dim == 1 and self.shape[0] == 1:
            return DeluxeTokens([[self.data[0]]], self.dtype,
                                self.device)
        raise AssertionError('stand-in unsqueeze(%d)' % dim)

    def to(self, dtype=None, device=None):
        return DeluxeTokens(
            self.data,
            self.dtype if dtype is None else dtype,
            self.device if device is None else device)


def deluxe_tokens(seq=5, hidden=16, value=0.5):
    return DeluxeTokens([[[value] * hidden for _ in range(seq)]])


class FaceIdClipEmbedsTests(unittest.TestCase):
    def test_row_rule_zeros_negative_real_positive(self):
        tokens = deluxe_tokens()
        clip = faceid_clip_embeds(tokens, FakeTorch)
        self.assertEqual(clip.shape, (2, 1, 5, 16))
        self.assertEqual(clip.data[0],
                         _zeros_like_data(tokens.data))
        self.assertEqual(clip.data[1], tokens.data)

    def test_bad_token_shape_is_a_stated_failure(self):
        with self.assertRaisesRegex(SwapError, 'hidden states'):
            faceid_clip_embeds(DeluxeTokens([0.1] * 16), FakeTorch)


class _RecordingGeneratePipe:
    """Pipe stand-in for the deluxe generate() drives: records
    calls, carries a Multi stand-in as its encoder_hid_proj."""

    def __init__(self, layers):
        self.unet = SimpleNamespace(
            encoder_hid_proj=MultiIPAdapterImageProjection(layers))
        self.calls = []
        self.dtype = None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(images=['img'])

    def set_ip_adapter_scale(self, scale):
        self.scale = scale


class FaceIdDeluxeWiringTests(unittest.TestCase):
    """The deluxe wiring at the adapter boundary: encoder
    installed -> the Plus projection is KEPT and wired per
    reference job (clip_embeds by the row rule, shortcut on, the
    path named on the adapter); encoder absent -> the PR #67
    plain swap, exactly as before; deluxe failure -> a stated
    SwapError and the pipe is never called."""

    def setUp(self):
        import sys
        from unittest import mock
        self.mock = mock
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        folder = Path(self.temp.name) / 'faceid'
        folder.mkdir()
        (folder / FACEID_WEIGHT).write_bytes(b'x')
        (folder / FACEID_LORA).write_bytes(b'x')
        self.ip_path = str(folder / FACEID_WEIGHT)
        embeddings = SimpleNamespace(
            IPAdapterFaceIDImageProjection=
            IPAdapterFaceIDImageProjection)
        self.modules = {
            'diffusers': SimpleNamespace(),
            'diffusers.models': SimpleNamespace(),
            'diffusers.models.embeddings': embeddings}

    def make_pipe(self, layers):
        multi = MultiIPAdapterImageProjection(layers)
        return SimpleNamespace(
            unet=SimpleNamespace(encoder_hid_proj=multi)), multi

    def make_adapter(self, clip_path=None, tokens=None):
        adapter = SdxlAdapter()
        adapter._load_ctx = {'checkpoint': 'ckpt', 'loader': {},
                             'controlnet_path': None,
                             'ip_path': self.ip_path,
                             'clip_path': clip_path}
        if tokens is not None:
            adapter._clip_tokens = lambda ref: tokens
        return adapter

    def test_clip_encoder_folder_resolution(self):
        root = Path(self.temp.name) / 'enc'
        folder = root / 'models' / 'image_encoder'
        folder.mkdir(parents=True)
        (folder / 'config.json').write_bytes(b'{}')
        weight = folder / 'model.safetensors'
        weight.write_bytes(b'x')
        self.assertEqual(clip_encoder_folder(weight), folder)
        self.assertEqual(clip_encoder_folder(folder), folder)
        self.assertEqual(clip_encoder_folder(root), folder)
        self.assertIsNone(
            clip_encoder_folder(Path(self.temp.name) / 'nope'))

    def test_deluxe_present_keeps_plus_and_wires(self):
        plus = IPAdapterFaceIDPlusImageProjection()
        pipe, multi = self.make_pipe([plus])
        tokens = deluxe_tokens()
        adapter = self.make_adapter(clip_path='enc', tokens=tokens)
        adapter._apply_faceid_projection(pipe, self.ip_path)
        # Kept, not swapped: the same Plus layer, deluxe armed,
        # nothing recorded yet (the record is per reference job).
        self.assertIs(multi.image_projection_layers[0], plus)
        self.assertTrue(adapter._deluxe_available)
        self.assertIsNone(adapter.faceid_projection)
        import sys
        with self.mock.patch.dict(sys.modules,
                                  {'torch': FakeTorch}):
            adapter._wire_deluxe_projection(pipe, 'ref.png')
        clip = plus.clip_embeds
        self.assertEqual(clip.shape, (2, 1, 5, 16))
        self.assertEqual(clip.data[0], _zeros_like_data(tokens.data))
        self.assertEqual(clip.data[1], tokens.data)
        self.assertTrue(plus.shortcut)
        self.assertEqual(adapter.faceid_projection,
                         FACEID_PROJECTION_PLUS)
        self.assertIn('deluxe clip wired', adapter.faceid_projection)

    def test_deluxe_absent_plain_swap_exactly_as_before(self):
        plus = IPAdapterFaceIDPlusImageProjection()
        pipe, multi = self.make_pipe([plus])
        adapter = self.make_adapter(clip_path=None)
        adapter._faceid_image_proj_state_dict = (
            lambda folder, weight_name:
            plus_shaped_image_proj_sd())
        import sys
        with self.mock.patch.dict(sys.modules, self.modules):
            with self.assertLogs('studio_model_swap',
                                 level='WARNING'):
                adapter._apply_faceid_projection(pipe, self.ip_path)
        self.assertIsInstance(multi.image_projection_layers[0],
                              IPAdapterFaceIDImageProjection)
        self.assertFalse(adapter._deluxe_available)
        self.assertEqual(adapter.faceid_projection,
                         FACEID_PROJECTION_PLAIN)

    def test_deluxe_shape_mismatch_is_a_stated_failure(self):
        plus = IPAdapterFaceIDPlusImageProjection()
        plus.proj_in = SimpleNamespace(in_features=99)
        plus.parameters = lambda: iter(
            [SimpleNamespace(dtype='fp16', device='cpu')])
        pipe, multi = self.make_pipe([plus])
        adapter = self.make_adapter(clip_path='enc',
                                    tokens=deluxe_tokens(hidden=16))
        import sys
        with self.mock.patch.dict(sys.modules,
                                  {'torch': FakeTorch}):
            with self.assertRaisesRegex(SwapError, 'expects 99'):
                adapter._wire_deluxe_projection(pipe, 'ref.png')
        self.assertIsNone(plus.clip_embeds)
        self.assertFalse(getattr(plus, 'shortcut', False))
        self.assertIsNone(adapter.faceid_projection)

    def make_generate_adapter(self, pipe, tokens=None,
                              tokens_error=None):
        adapter = SdxlAdapter()
        adapter.pipe = pipe
        adapter.loaded = 'image-sdxl-realvis'
        adapter.pipe_variant = 'plain'
        adapter.ip_loaded = True
        # The resident build this helper models IS a faceid
        # build (PR #70's build key): say so in the state field,
        # or generate() would re-key it and rebuild.
        adapter._build_faceid = True
        adapter._deluxe_available = True
        adapter._load_ctx = {'checkpoint': 'ckpt', 'loader': {},
                             'controlnet_path': None,
                             'ip_path': self.ip_path,
                             'clip_path': 'enc'}
        adapter._face_embedding = lambda ref: [0.02] * 512
        if tokens_error is not None:
            def boom(ref):
                raise SwapError(tokens_error)
            adapter._clip_tokens = boom
        elif tokens is not None:
            adapter._clip_tokens = lambda ref: tokens
        return adapter

    def test_deluxe_generate_wires_and_names_the_path(self):
        plus = IPAdapterFaceIDPlusImageProjection()
        pipe = _RecordingGeneratePipe([plus])
        adapter = self.make_generate_adapter(
            pipe, tokens=deluxe_tokens())
        import sys
        with self.mock.patch.dict(sys.modules,
                                  {'torch': FakeTorch}):
            image = adapter.generate('a portrait',
                                     reference_image='ref.png')
        self.assertEqual(image, 'img')
        self.assertEqual(len(pipe.calls), 1)
        self.assertIn('ip_adapter_image_embeds', pipe.calls[0])
        self.assertEqual(plus.clip_embeds.shape, (2, 1, 5, 16))
        self.assertTrue(plus.shortcut)
        self.assertEqual(adapter.faceid_projection,
                         FACEID_PROJECTION_PLUS)

    def test_deluxe_failure_in_generate_never_reaches_the_pipe(self):
        plus = IPAdapterFaceIDPlusImageProjection()
        pipe = _RecordingGeneratePipe([plus])
        adapter = self.make_generate_adapter(
            pipe, tokens_error='deluxe FaceID CLIP encode failed: '
                               'boom')
        import sys
        with self.mock.patch.dict(sys.modules,
                                  {'torch': FakeTorch}):
            with self.assertRaisesRegex(SwapError, 'CLIP encode '
                                                 'failed'):
                adapter.generate('a portrait',
                                 reference_image='ref.png')
        self.assertEqual(pipe.calls, [])
        self.assertIsNone(plus.clip_embeds)
        self.assertIsNone(adapter.faceid_projection)


class FaceIdDeluxeDevicePlacementTests(unittest.TestCase):
    """PR #69: clip_embeds must travel at CALL time. The pipe
    runs under model CPU offload -- the layer's parameters move
    to the execution device as the module runs, but a plain
    attribute never rides along, so the wiring-time cast left
    clip_embeds on CPU and proj_in's addmm died on the device
    mismatch (live job ea7a04dc). The stand-in Plus layer
    models exactly that choreography: its weight tag sits on
    'cpu' at wiring, the incoming ID entry arrives tagged
    'cuda:0', and the forward enforces the device contract
    verbatim. The adapter's alignment pre-hook is the only
    thing that can close the gap, and its lifecycle (re-wire /
    plain swap / unload) must never stack or leak hooks."""

    def setUp(self):
        import sys
        from unittest import mock
        self.mock = mock
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        folder = Path(self.temp.name) / 'faceid'
        folder.mkdir()
        (folder / FACEID_WEIGHT).write_bytes(b'x')
        (folder / FACEID_LORA).write_bytes(b'x')
        self.ip_path = str(folder / FACEID_WEIGHT)

    def make_pipe(self, layers):
        multi = MultiIPAdapterImageProjection(layers)
        return SimpleNamespace(
            unet=SimpleNamespace(encoder_hid_proj=multi)), multi

    def make_adapter(self, clip_path='enc'):
        adapter = SdxlAdapter()
        adapter._load_ctx = {'checkpoint': 'ckpt', 'loader': {},
                             'controlnet_path': None,
                             'ip_path': self.ip_path,
                             'clip_path': clip_path}
        adapter._clip_tokens = lambda ref: deluxe_tokens()
        return adapter

    def wire(self, adapter, pipe):
        import sys
        with self.mock.patch.dict(sys.modules,
                                  {'torch': FakeTorch}):
            adapter._wire_deluxe_projection(pipe, 'ref.png')

    def cuda_entry(self):
        import sys
        with self.mock.patch.dict(sys.modules,
                                  {'torch': FakeTorch}):
            entry = faceid_embeds_entry([0.01] * 512, FakeTorch)
        # The pipeline places its tensors on the execution
        # device/dtype before the UNet call: the entry arrives
        # on cuda:0 fp16 even though it was built on CPU.
        return entry.to(dtype='float16', device='cuda:0')

    def test_call_aligns_clip_embeds_after_the_offload_flip(self):
        plus = IPAdapterFaceIDPlusImageProjection()
        pipe, multi = self.make_pipe([plus])
        adapter = self.make_adapter()
        adapter._apply_faceid_projection(pipe, self.ip_path)
        self.assertTrue(adapter._deluxe_available)
        self.wire(adapter, pipe)
        # One hook, on the layer and on the adapter's books.
        self.assertEqual(len(plus._forward_pre_hooks), 1)
        self.assertEqual(len(adapter._deluxe_hooks), 1)
        # Wiring-time placement: the layer legitimately sits on
        # CPU under offload, so the cast lands there -- this is
        # the exact state the live job died in.
        self.assertEqual(plus.clip_embeds.device, 'cpu')
        # The call: forward is reached with clip_embeds aligned
        # to the incoming entry's device AND dtype.
        result = multi([self.cuda_entry()])
        self.assertEqual(result[0][0], 'plus-projected')
        self.assertIs(result[0][1], plus.clip_embeds)
        self.assertEqual(plus.clip_embeds.device, 'cuda:0')
        self.assertEqual(plus.clip_embeds.dtype, 'float16')

    def test_without_the_hook_the_flip_is_the_live_error(self):
        # Negative control at the stand-in boundary: assign the
        # way PR #68 did (no hook) and the flipped call dies
        # with the live job's error, verbatim.
        plus = IPAdapterFaceIDPlusImageProjection()
        import sys
        with self.mock.patch.dict(sys.modules,
                                  {'torch': FakeTorch}):
            plus.clip_embeds = faceid_clip_embeds(
                deluxe_tokens(), FakeTorch)
        plus.shortcut = True
        self.assertEqual(plus.clip_embeds.device, 'cpu')
        with self.assertRaisesRegex(RuntimeError,
                                    'same device.*mat1 is on '
                                    'cpu.*cuda:0'):
            plus(self.cuda_entry())

    def test_rewire_replaces_hooks_instead_of_stacking(self):
        plus = IPAdapterFaceIDPlusImageProjection()
        pipe, multi = self.make_pipe([plus])
        adapter = self.make_adapter()
        self.wire(adapter, pipe)
        self.wire(adapter, pipe)
        self.assertEqual(len(plus._forward_pre_hooks), 1)
        self.assertEqual(len(adapter._deluxe_hooks), 1)

    def test_unload_removes_every_hook(self):
        plus = IPAdapterFaceIDPlusImageProjection()
        pipe, multi = self.make_pipe([plus])
        adapter = self.make_adapter()
        adapter.loaded = 'image-sdxl-realvis'
        self.wire(adapter, pipe)
        self.assertEqual(len(plus._forward_pre_hooks), 1)
        adapter.unload('image-sdxl-realvis')
        self.assertEqual(plus._forward_pre_hooks, [])
        self.assertEqual(adapter._deluxe_hooks, [])

    def test_plain_swap_registers_no_hooks(self):
        plus = IPAdapterFaceIDPlusImageProjection()
        pipe, multi = self.make_pipe([plus])
        adapter = self.make_adapter(clip_path=None)
        adapter._faceid_image_proj_state_dict = (
            lambda folder, weight_name:
            plus_shaped_image_proj_sd())
        embeddings = SimpleNamespace(
            IPAdapterFaceIDImageProjection=
            IPAdapterFaceIDImageProjection)
        modules = {'diffusers': SimpleNamespace(),
                   'diffusers.models': SimpleNamespace(),
                   'diffusers.models.embeddings': embeddings}
        import sys
        with self.mock.patch.dict(sys.modules, modules):
            with self.assertLogs('studio_model_swap',
                                 level='WARNING'):
                adapter._apply_faceid_projection(pipe,
                                                 self.ip_path)
        self.assertEqual(adapter.faceid_projection,
                         FACEID_PROJECTION_PLAIN)
        self.assertEqual(adapter._deluxe_hooks, [])
        plain = multi.image_projection_layers[0]
        self.assertIsInstance(plain,
                              IPAdapterFaceIDImageProjection)
        self.assertEqual(
            getattr(plain, '_forward_pre_hooks', []), [])


class FaceIdDeluxeRealStackTests(unittest.TestCase):
    """REAL-API integration at the adapter<->diffusers boundary
    (house law for stage boundaries): the REAL diffusers 0.40
    Plus projection + Multi wrapper + the pipeline's real
    prepare_ip_adapter_image_embeds, driven by the production
    _wire_deluxe_projection -- no stand-ins for the library under
    test. CPU-only, tiny dims, no weights. Skips cleanly when the
    heavy stack is absent (CI provisions only Pillow)."""

    def setUp(self):
        try:
            import torch
            from diffusers.models.embeddings import (
                IPAdapterFaceIDPlusImageProjection,
                MultiIPAdapterImageProjection)
            from diffusers.pipelines.stable_diffusion_xl import (
                pipeline_stable_diffusion_xl as sdxl_pipeline)
        except Exception as exc:
            raise unittest.SkipTest(
                'heavy stack (torch/diffusers) absent: %s' % exc)
        self.torch = torch
        self.plus_cls = IPAdapterFaceIDPlusImageProjection
        self.multi_cls = MultiIPAdapterImageProjection
        self.pipeline_cls = sdxl_pipeline.StableDiffusionXLPipeline

    def make_plus(self):
        return self.plus_cls(
            embed_dims=32, output_dims=32, hidden_dims=16,
            id_embeddings_dim=512, depth=1, dim_head=16, heads=2,
            num_tokens=4, ffproj_ratio=2)

    def prepared(self):
        entry = faceid_embeds_entry([0.01] * 512, self.torch)
        return self.pipeline_cls.prepare_ip_adapter_image_embeds(
            object(), None, [entry], self.torch.device('cpu'), 1,
            True)

    def test_assignment_path_with_real_classes(self):
        torch = self.torch
        plus = self.make_plus()
        multi = self.multi_cls([plus])
        pipe = SimpleNamespace(
            unet=SimpleNamespace(encoder_hid_proj=multi))
        adapter = SdxlAdapter()
        adapter._load_ctx = {'clip_path': 'unused'}
        adapter._clip_tokens = lambda ref: torch.randn(1, 5, 16)
        adapter._wire_deluxe_projection(pipe, 'ref')
        self.assertEqual(tuple(plus.clip_embeds.shape),
                         (2, 1, 5, 16))
        self.assertEqual(int(torch.count_nonzero(
            plus.clip_embeds[0])), 0)
        self.assertTrue(plus.shortcut)
        self.assertEqual(adapter.faceid_projection,
                         FACEID_PROJECTION_PLUS)
        out = multi(self.prepared())
        self.assertEqual(tuple(out[0].shape), (2, 1, 4, 32))

    def test_call_time_alignment_hook_with_real_classes(self):
        # PR #69: the wiring also registers the call-time
        # alignment pre-hook on the real nn.Module. Invoked
        # directly with a meta-device argument, the hook moves
        # clip_embeds to the argument's device/dtype (the
        # travel a plain attribute never gets from accelerate's
        # offload hooks); invoked by torch's own __call__ path
        # on the prepared CPU entry, it aligns back and the
        # Plus forward completes through the real Multi.
        torch = self.torch
        plus = self.make_plus()
        multi = self.multi_cls([plus])
        pipe = SimpleNamespace(
            unet=SimpleNamespace(encoder_hid_proj=multi))
        adapter = SdxlAdapter()
        adapter._load_ctx = {'clip_path': 'unused'}
        adapter._clip_tokens = lambda ref: torch.randn(1, 5, 16)
        adapter._wire_deluxe_projection(pipe, 'ref')
        self.assertEqual(len(adapter._deluxe_hooks), 1)
        self.assertEqual(plus.clip_embeds.device.type, 'cpu')
        self.assertEqual(plus.clip_embeds.dtype, torch.float32)
        meta_arg = torch.empty((2, 512), device='meta',
                               dtype=torch.float16)
        _align_clip_embeds_hook(plus, (meta_arg,))
        self.assertEqual(plus.clip_embeds.device.type, 'meta')
        self.assertEqual(plus.clip_embeds.dtype, torch.float16)
        out = multi(self.prepared())
        self.assertEqual(tuple(out[0].shape), (2, 1, 4, 32))
        self.assertEqual(plus.clip_embeds.device.type, 'cpu')
        self.assertEqual(plus.clip_embeds.dtype, torch.float32)
        adapter.unload('image-sdxl-realvis')
        self.assertEqual(adapter._deluxe_hooks, [])

    def test_negative_control_without_assignment(self):
        plus = self.make_plus()
        multi = self.multi_cls([plus])
        with self.assertRaisesRegex(
                AttributeError,
                "'NoneType' object has no attribute 'dtype'"):
            multi(self.prepared())


if __name__ == '__main__':
    unittest.main()
