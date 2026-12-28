"""Tests for PR #91: the PuLID SDXL identity route (beside
FaceID, never replacing it) and the face-correction detailer
pass.

Posture mirrors the house suites: the real catalog / registry /
adapter state machines run for real; heavy stacks (torch,
diffusers, InsightFace) are faked at their import/call boundary
or injected, and the torch-surface constructions live in
PulidRealStackTests, which skip where the stack is absent and
run for real at the deploy canary on Eli's PC -- the PR #89/#90
pattern. No model bytes ever move in these tests: the catalog
plans are exercised against canned HF API manifests, exactly
like ContentPackPlanTests.
"""
import io, json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

HERE = Path(__file__).resolve().parent

import studio_pulid
from studio_pulid import (PulidError, ip_layer_indices,
                          split_pulid_state_dict,
                          validate_pulid_params)
import studio_face_detailer as detailer
from studio_models import CATALOG, Models, registry_entry
from studio_model_swap import SdxlAdapter, SwapError


def shape(*dims):
    return SimpleNamespace(shape=dims)


# ------------------------------------------------------------------
# Part A: the job contract (parameters, presets, guidance)

class PulidParamTests(unittest.TestCase):
    def test_unload_signature_requires_the_model_id(self):
        """PR #94 contract pin (CI-runnable half of the
        canary teardown fix): SdxlAdapter.unload must keep
        requiring exactly the model_id the canary helper
        passes to its cleanup registration. If this
        signature ever grows a default or changes shape,
        the teardown contract is re-decided here, in the
        PR -- not discovered in a canary teardown."""
        import inspect
        params = list(inspect.signature(
            SdxlAdapter.unload).parameters.values())
        self.assertEqual([p.name for p in params],
                         ['self', 'model_id'])
        self.assertIs(params[1].default,
                      inspect.Parameter.empty)

    def test_defaults_are_the_briefs(self):
        spec = validate_pulid_params()
        self.assertEqual(spec['method'], 'fidelity')
        self.assertEqual(spec['projection'], 'ortho_v2')
        self.assertEqual(spec['num_zero'], 8)
        self.assertEqual(spec['weight'], 1.0)
        self.assertEqual(spec['start'], 0.0)
        self.assertEqual(spec['end'], 1.0)

    def test_overrides_within_the_window(self):
        spec = validate_pulid_params(weight=0.9, start=0.1,
                                     end=0.9)
        self.assertEqual(spec['weight'], 0.9)
        self.assertEqual(spec['start'], 0.1)
        self.assertEqual(spec['end'], 0.9)

    def test_lora_stack_default_is_never_both_at_full(self):
        spec = validate_pulid_params(lora_rides=True)
        self.assertEqual(spec['weight'],
                         studio_pulid.LORA_STACK_PULID_WEIGHT)
        self.assertTrue(0.8 <= spec['weight'] <= 0.9)
        self.assertTrue(0.7 <= studio_pulid.LORA_STACK_LORA_SCALE
                        <= 0.85)

    def test_explicit_weight_beats_the_stack_default(self):
        spec = validate_pulid_params(weight=1.1, lora_rides=True)
        self.assertEqual(spec['weight'], 1.1)

    def test_weight_outside_the_job_window_refused(self):
        for bad in (0.39, 0.2, 0.0, 1.21, 2.0, -1.0):
            with self.assertRaisesRegex(PulidError, 'weight'):
                validate_pulid_params(weight=bad)

    def test_documented_stack_band_is_reachable(self):
        """PR #99 (the WEIGHT_RANGE re-decision): the
        documented LoRA-stack band (PuLID 0.65-0.8 under a
        LoRA) sat largely BELOW this port's original 0.8
        floor, which had been calibrated against the port's
        own defective addition scale -- Nyxie's first
        stacked job could not have been run at the
        recommended settings at any knowledge. The band is
        job-reachable now."""
        for good in (0.4, 0.5, 0.65, 0.8):
            spec = validate_pulid_params(weight=good)
            self.assertEqual(spec['weight'], good)

    def test_window_must_be_a_real_window(self):
        for start, end in ((0.5, 0.5), (0.9, 0.1), (-0.1, 1.0),
                           (0.0, 1.5)):
            with self.assertRaisesRegex(PulidError, 'window'):
                validate_pulid_params(start=start, end=end)

    def test_only_fidelity_is_job_facing(self):
        for method in ('style', 'neutral', 'bogus'):
            with self.assertRaisesRegex(PulidError, 'method'):
                validate_pulid_params(method=method)


# ------------------------------------------------------------------
# Part A: the weights-file grammar

class PulidStateDictTests(unittest.TestCase):
    def test_split_strips_prefixes(self):
        sd = {'image_proj.body.0.weight': shape(1024, 1280),
              'ip_adapter.1.to_k_ip.weight': shape(1280, 2048),
              'ip_adapter.1.to_v_ip.weight': shape(1280, 2048)}
        parts = split_pulid_state_dict(sd)
        self.assertIn('body.0.weight', parts['image_proj'])
        self.assertIn('1.to_k_ip.weight', parts['ip_adapter'])

    def test_unexpected_family_refused(self):
        with self.assertRaisesRegex(PulidError,
                                    'unexpected tensor family'):
            split_pulid_state_dict(
                {'text_encoder.x': shape(1),
                 'image_proj.a': shape(1),
                 'ip_adapter.1.to_k_ip.weight': shape(1, 1)})

    def test_missing_family_refused(self):
        with self.assertRaisesRegex(PulidError,
                                    'missing a family'):
            split_pulid_state_dict({'image_proj.a': shape(1)})

    def test_layer_indices_require_pairs(self):
        sd = {'1.to_k_ip.weight': shape(1280, 2048),
              '1.to_v_ip.weight': shape(1280, 2048),
              '3.to_k_ip.weight': shape(1280, 2048),
              '3.to_v_ip.weight': shape(1280, 2048)}
        self.assertEqual(ip_layer_indices(sd), [1, 3])
        with self.assertRaisesRegex(PulidError, 'missing one'):
            ip_layer_indices({'1.to_k_ip.weight': shape(1, 1)})

    def test_bad_key_grammar_refused(self):
        with self.assertRaisesRegex(PulidError, 'grammar'):
            ip_layer_indices({'x.to_k_ip.weight': shape(1, 1)})


class PulidPinnedRecordTests(unittest.TestCase):
    def test_code_matches_the_pinned_record(self):
        self.assertEqual(studio_pulid.pinned_problems(), [])


# ------------------------------------------------------------------
# Part C: catalog rows + installer wiring (plan over canned HF)

PULID_META = {'sha': '810eab2a6746efb73ed7f2502bf46b1c453d5cf1',
              'siblings': [
                  {'rfilename':
                   'ip-adapter_pulid_sdxl_fp16.safetensors',
                   'lfs': {'size': 791372856,
                           'sha256': 'b258a5cd2c0c7d35f4d3e59909d'
                                     '7648498686afae4d0c74917e9c4'
                                     '7d7704fbf5'}},
                  {'rfilename': 'README.md', 'size': 31,
                   'blobId': 'd' * 40}]}
EVA_META = {'sha': '11afd202f2ae80869d6cef18b1ec775e79bd8d12',
            'siblings': [
                {'rfilename': 'EVA02_CLIP_L_336_psz14_s6B.pt',
                 'lfs': {'size': 856461210,
                         'sha256': '84c3a17a228c567a155259b2245'
                                   'b0b59072bf7da510260a0a02ec5'
                                   '4de6d50b05'}},
                {'rfilename': 'EVA02_CLIP_L_psz14_224to336.pt',
                 'lfs': {'size': 856905827,
                         'sha256': '0' * 64}}]}


class FakeHF:
    def __init__(self, meta):
        self.meta = meta

    def open(self, url, timeout=30):
        return io.BytesIO(json.dumps(self.meta).encode())


class PulidCatalogTests(unittest.TestCase):
    def test_rows_are_pinned_optional_components(self):
        pulid = CATALOG['image-sdxl-pulid']
        self.assertEqual(pulid['repo'], 'huchenlei/ipadapter_pulid')
        self.assertEqual(pulid['revision'],
                         '810eab2a6746efb73ed7f2502bf46b1c453d5cf1')
        self.assertEqual(pulid['files'],
                         ['ip-adapter_pulid_sdxl_fp16.safetensors'])
        self.assertEqual(pulid['component'], 'pulid')
        self.assertTrue(pulid['optional'])
        self.assertEqual(pulid['gpu_mib'], 0)
        eva = CATALOG['image-sdxl-pulid-eva-clip']
        self.assertEqual(eva['repo'], 'QuanSun/EVA-CLIP')
        self.assertEqual(eva['revision'],
                         '11afd202f2ae80869d6cef18b1ec775e79bd8d12')
        self.assertEqual(eva['files'],
                         ['EVA02_CLIP_L_336_psz14_s6B.pt'])
        self.assertEqual(eva['component'], 'pulid-eva-clip')
        self.assertTrue(eva['optional'])
        self.assertEqual(eva['eva_config']['width'], 1024)
        self.assertEqual(eva['eva_config']['depth'], 24)

    def test_checkpoint_rows_carry_the_pulid_components(self):
        row = registry_entry('image-sdxl-realvis')
        self.assertEqual(row['components']['pulid'],
                         'image-sdxl-pulid')
        self.assertEqual(row['components']['pulid-eva-clip'],
                         'image-sdxl-pulid-eva-clip')
        # FaceID's rows were removed with its route (PR #107):
        # neither component ever appears in a resolved entry.
        self.assertNotIn('ip-adapter-faceid', row['components'])
        self.assertNotIn('faceid-clip-encoder', row['components'])

    def test_plans_are_exactly_the_pinned_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Models(Path(tmp), opener=FakeHF(PULID_META))
            plan = models.plan('image-sdxl-pulid')
            self.assertEqual([f['file'] for f in plan['files']],
                             ['ip-adapter_pulid_sdxl_fp16'
                              '.safetensors'])
            self.assertEqual(plan['bytes'], 791372856)
            self.assertEqual(
                plan['files'][0]['sha256'],
                'b258a5cd2c0c7d35f4d3e59909d7648498686afae4d0c7'
                '4917e9c47d7704fbf5')
        with tempfile.TemporaryDirectory() as tmp:
            models = Models(Path(tmp), opener=FakeHF(EVA_META))
            plan = models.plan('image-sdxl-pulid-eva-clip')
            self.assertEqual([f['file'] for f in plan['files']],
                             ['EVA02_CLIP_L_336_psz14_s6B.pt'])
            self.assertEqual(plan['bytes'], 856461210)


# ------------------------------------------------------------------
# Part A: adapter route selection, exclusion, refusal, arming

class FakeTensor:
    """Shape/arithmetic-free stand-in for the K/V tensors the
    fake PuLID model projects: records device moves."""

    def __init__(self, name):
        self.name = name

    def to(self, device=None, dtype=None):
        return self


class FakePulidModel:
    layer_indices = [1, 3]

    def __init__(self):
        self.embeds_calls = []
        self.padded_calls = []

    def image_embeds(self, id_cond, vit_hidden):
        self.embeds_calls.append((id_cond, vit_hidden))
        return 'tokens-%d' % len(self.embeds_calls)

    def padded(self, tokens, num_zero, torch):
        self.padded_calls.append((tokens, num_zero))
        return tokens

    def project(self, tokens):
        return {1: (FakeTensor('k1'), FakeTensor('v1')),
                3: (FakeTensor('k3'), FakeTensor('v3'))}


class FakeUnet:
    def __init__(self):
        self.attn_processors = {
            'down_blocks.1.attentions.0.transformer_blocks.0'
            '.attn1.processor': 'self-0',
            'down_blocks.1.attentions.0.transformer_blocks.0'
            '.attn2.processor': 'cross-0',
            'down_blocks.1.attentions.0.transformer_blocks.1'
            '.attn2.processor': 'cross-1'}
        self.set_calls = []

    def set_attn_processor(self, processors):
        self.set_calls.append(dict(processors))
        self.attn_processors = dict(processors)


class FakePipe:
    def __init__(self):
        self.unet = FakeUnet()
        self.kwargs = None
        self.ip_scales = []

    def set_ip_adapter_scale(self, scale):
        self.ip_scales.append(scale)

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        callback = kwargs.get('callback_on_step_end')
        if callback is not None:
            result = callback(self, 0, None,
                              {'latents': 'latent'})
            assert result == {'latents': 'latent'}
        return SimpleNamespace(images=['pulid-img'])


def pulid_adapter(with_weights=True):
    adapter = SdxlAdapter()
    adapter.pipe = FakePipe()
    adapter.loaded = 'image-sdxl-realvis'
    adapter.built = ('plain', False, None)
    if with_weights:
        adapter._pulid_model = FakePulidModel()
        adapter._eva_clip = object()
    adapter._pulid_embedding = lambda reference: [0.1] * 512
    adapter._pulid_eva_features = \
        lambda reference: ([0.2] * 768, ['hidden'] * 5)
    return adapter


class PulidRouteTests(unittest.TestCase):
    def test_pulid_job_arms_and_restores_processors(self):
        import sys
        fake_torch = SimpleNamespace(
            tensor=lambda data, dtype=None: ('tensor', data),
            zeros_like=lambda t: ('zeros', t),
            float32='fp32', no_grad=lambda: mock.MagicMock(
                __enter__=lambda s: None,
                __exit__=lambda s, *a: None))
        adapter = pulid_adapter()
        with mock.patch.dict(sys.modules,
                             {'torch': fake_torch}):
            out = adapter.generate(
                'a woman', reference_image='ref.png',
                identity_route='pulid')
        self.assertEqual(out, 'pulid-img')
        # The ID tokens were computed from the house embedding
        # (512) concatenated with the EVA pooled feature (768).
        model = adapter._pulid_model
        self.assertEqual(len(model.embeds_calls), 2)
        id_cond = model.embeds_calls[0][0]
        self.assertEqual(id_cond[0], 'tensor')
        self.assertEqual(len(id_cond[1][0]), 1280)
        self.assertEqual(model.padded_calls[0][1], 8)
        # Processors: armed during the call (attn2 wrapped,
        # attn1 untouched), restored after it.
        armed = adapter.pipe.unet.set_calls[0]
        names = [n for n in armed if n.endswith('attn2.processor')]
        self.assertEqual(len(names), 2)
        for name in names:
            self.assertIsInstance(
                armed[name], studio_pulid.PulidAttnProcessor)
        self.assertEqual(
            armed['down_blocks.1.attentions.0.transformer_blocks'
                  '.0.attn1.processor'], 'self-0')
        self.assertEqual(
            adapter.pipe.unet.attn_processors[names[0]],
            'cross-0')
        # No FaceID surface was touched: no embeds kwarg, no
        # ip scale call, and the spec is stamped for the record.
        self.assertNotIn('ip_adapter_image_embeds',
                         adapter.pipe.kwargs)
        self.assertEqual(adapter.pipe.ip_scales, [])
        self.assertEqual(adapter.pulid_used,
                         {'method': 'fidelity', 'weight': 1.0,
                          'start': 0.0, 'end': 1.0})

    def test_pulid_window_and_weight_overrides(self):
        import sys
        fake_torch = SimpleNamespace(
            tensor=lambda data, dtype=None: ('tensor', data),
            zeros_like=lambda t: ('zeros', t),
            float32='fp32', no_grad=lambda: mock.MagicMock(
                __enter__=lambda s: None,
                __exit__=lambda s, *a: None))
        adapter = pulid_adapter()
        with mock.patch.dict(sys.modules,
                             {'torch': fake_torch}):
            adapter.generate('a woman', reference_image='r.png',
                             identity_route='pulid',
                             pulid_weight=0.9, pulid_start=0.2,
                             pulid_end=0.8)
        self.assertEqual(adapter.pulid_used['weight'], 0.9)
        self.assertEqual(adapter.pulid_used['start'], 0.2)
        self.assertEqual(adapter.pulid_used['end'], 0.8)

    def test_missing_weights_refuse_named_no_fallback(self):
        adapter = pulid_adapter(with_weights=False)
        with self.assertRaisesRegex(SwapError, 'image-sdxl-pulid'):
            adapter.generate('a woman',
                             reference_image='ref.png',
                             identity_route='pulid')
        # And the refusal is the whole story: no generation ran.
        self.assertIsNone(adapter.pipe.kwargs)

    def test_missing_eva_refuses_named(self):
        adapter = pulid_adapter()
        adapter._eva_clip = None
        with self.assertRaisesRegex(SwapError,
                                    'image-sdxl-pulid-eva-clip'):
            adapter.generate('a woman',
                             reference_image='ref.png',
                             identity_route='pulid')

    def test_pulid_without_reference_refused(self):
        adapter = pulid_adapter()
        with self.assertRaisesRegex(SwapError, 'no reference'):
            adapter.generate('a scene', identity_route='pulid')

    def test_cross_contamination_refused_both_ways(self):
        adapter = pulid_adapter()
        # FaceID's knob refuses by name on ANY job now (PR
        # #107: its route is removed, the knob has nothing to
        # weight and is never silently ignored).
        with self.assertRaisesRegex(SwapError,
                                    'FaceID route, which was '
                                    'removed'):
            adapter.generate('a woman',
                             reference_image='ref.png',
                             identity_route='pulid',
                             ip_adapter_scale=0.8)
        # PuLID knobs on a route-less (reference-less) job keep
        # their mutual-exclusion refusal.
        with self.assertRaisesRegex(SwapError,
                                    'mutually exclusive'):
            adapter.generate('a woman', pulid_weight=0.9)
        with self.assertRaisesRegex(SwapError,
                                    'mutually exclusive'):
            adapter.generate('a woman', pulid_end=0.5)

    def test_unknown_route_refused(self):
        adapter = pulid_adapter()
        with self.assertRaisesRegex(SwapError,
                                    'unknown identity_route'):
            adapter.generate('a woman',
                             reference_image='ref.png',
                             identity_route='instantid')

    def test_faceid_route_refused_by_name(self):
        # PR #107 (Kavya watch-point 2): a persisted 'faceid'
        # value -- an old job record, a saved setting -- refuses
        # BY NAME at dispatch. It never silently reroutes onto
        # PuLID under the removed route's recorded name.
        adapter = pulid_adapter()
        with self.assertRaisesRegex(
                SwapError,
                "identity_route 'faceid' was removed"):
            adapter.generate('a woman',
                             reference_image='ref.png',
                             identity_route='faceid')

    def test_default_route_with_reference_is_pulid(self):
        # PR #107 (Kavya watch-point 2): an unspecified route
        # with a reference resolves to 'pulid' EXPLICITLY --
        # the historical FaceID default is gone with its route.
        import sys
        fake_torch = SimpleNamespace(
            tensor=lambda data, dtype=None: ('tensor', data),
            zeros_like=lambda t: ('zeros', t),
            float32='fp32', no_grad=lambda: mock.MagicMock(
                __enter__=lambda s: None,
                __exit__=lambda s, *a: None))
        adapter = pulid_adapter()
        with mock.patch.dict(sys.modules,
                             {'torch': fake_torch}):
            out = adapter.generate('a woman',
                                   reference_image='ref.png')
        self.assertEqual(out, 'pulid-img')
        self.assertIsNotNone(adapter.pulid_used)
        self.assertEqual(adapter.pulid_used['method'], 'fidelity')

    def test_layer_count_mismatch_refuses_unarmed(self):
        import sys
        fake_torch = SimpleNamespace(
            tensor=lambda data, dtype=None: ('tensor', data),
            zeros_like=lambda t: ('zeros', t),
            float32='fp32', no_grad=lambda: mock.MagicMock(
                __enter__=lambda s: None,
                __exit__=lambda s, *a: None))
        adapter = pulid_adapter()
        adapter.pipe.unet = FakeUnet()
        adapter.pipe.unet.attn_processors = {
            'only.attn2.processor': 'cross-only'}
        with mock.patch.dict(sys.modules,
                             {'torch': fake_torch}):
            with self.assertRaisesRegex(SwapError, 'ip layers'):
                adapter.generate('a woman',
                                 reference_image='ref.png',
                                 identity_route='pulid')
        self.assertEqual(adapter.pipe.unet.set_calls, [])


# ------------------------------------------------------------------
# Part B: the detailer pass

class DetailerTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new('RGB', (400, 400), (10, 20, 30))

    def detector(self, boxes):
        return lambda image: [{'bbox': b} for b in boxes]

    def test_no_face_is_a_clean_noop(self):
        calls = []
        out, report = detailer.detail_faces(
            self.image,
            lambda *a: calls.append(a),
            'prompt', detector=self.detector([]))
        self.assertIs(out, self.image)
        self.assertEqual(report['status'], 'no_face')
        self.assertEqual(report['faces_found'], 0)
        self.assertEqual(calls, [])

    def test_single_face_redraw_contract(self):
        calls = []

        def redraw(crop, prompt, denoise, seed):
            calls.append((crop.size, prompt, denoise, seed))
            return Image.new('RGB', crop.size, (200, 0, 0))

        out, report = detailer.detail_faces(
            self.image, redraw,
            detailer.detail_prompt(trigger='nyxieprime'),
            detector=self.detector([(100, 100, 200, 220)]),
            seed=42)
        self.assertEqual(report['status'], 'detailed')
        self.assertEqual(report['faces_detailed'], 1)
        self.assertEqual(len(calls), 1)
        crop_size, prompt, denoise, seed = calls[0]
        # Default denoise is the study's 0.35; the trigger word
        # rides VERBATIM at the head of the detailer prompt.
        self.assertEqual(denoise, 0.35)
        self.assertTrue(prompt.startswith('nyxieprime'))
        self.assertIn('nyxieprime', prompt)
        self.assertEqual(seed, 42)
        # Crop = bbox + 35% margin (120 * 0.35 = 42) clamped.
        self.assertEqual(crop_size, (100 + 84, 120 + 84))
        self.assertEqual(out.size, (400, 400))
        self.assertEqual(report['boxes'], [[58, 58, 242, 262]])

    def test_trigger_verbatim_even_with_odd_casing(self):
        text = detailer.detail_prompt(trigger='NyxiePrime_XL')
        self.assertTrue(text.startswith('NyxiePrime_XL, '))

    def test_multi_face_bounded_and_seeded_per_face(self):
        calls = []

        def redraw(crop, prompt, denoise, seed):
            calls.append(seed)
            return Image.new('RGB', crop.size, (0, 200, 0))

        boxes = [(i * 60, 0, i * 60 + 40, 40) for i in range(6)]
        out, report = detailer.detail_faces(
            self.image, redraw, 'p',
            detector=self.detector(boxes), seed=7)
        self.assertEqual(report['faces_found'], 6)
        self.assertEqual(report['faces_detailed'],
                         detailer.MAX_FACES)
        self.assertEqual(calls, [7, 8, 9, 10])

    def test_redraw_size_is_normalized_to_the_crop(self):
        def redraw(crop, prompt, denoise, seed):
            return Image.new('RGB', (32, 32), (0, 0, 200))

        out, report = detailer.detail_faces(
            self.image, redraw, 'p',
            detector=self.detector([(50, 50, 150, 150)]))
        self.assertEqual(report['status'], 'detailed')
        self.assertEqual(out.size, (400, 400))
        # The crop's heart took the redraw's color (feather mask
        # is full-strength away from the edges).
        self.assertEqual(out.getpixel((100, 100)), (0, 0, 200))

    def test_adapter_detail_faces_stamps_the_report(self):
        adapter = SdxlAdapter()
        redraws = []

        def fake_redraw(crop, prompt, denoise, seed, steps):
            redraws.append((prompt, denoise))
            return Image.new('RGB', crop.size, (1, 2, 3))
        adapter._detail_redraw = fake_redraw
        with mock.patch.object(
                detailer, 'house_detector',
                lambda: (lambda image: [
                    {'bbox': (10, 10, 60, 60)}])):
            out, report = adapter.detail_faces(
                Image.new('RGB', (200, 200)), trigger='vexia',
                denoise=0.4)
        self.assertEqual(report['status'], 'detailed')
        self.assertEqual(redraws[0][1], 0.4)
        self.assertIn('vexia', redraws[0][0])
        self.assertIs(adapter.face_detail_report, report)


# ------------------------------------------------------------------
# Real-stack constructions: skip in the bare posture, run at
# the deploy canary (the load-bearing proof for Part A).

def _stack_absent():
    try:
        import torch  # noqa: F401
        import diffusers  # noqa: F401
        return False
    except Exception:
        return True


@unittest.skipIf(_stack_absent(),
                 'torch/diffusers absent (bare CI posture); '
                 'runs at the deploy canary')
class PulidRealStackTests(unittest.TestCase):
    def test_id_encoder_builds_from_synthetic_weights(self):
        import torch
        # num_token=4 geometry, derived (not assumed) by the
        # builder from the body shapes.
        sd = {}
        sd['body.0.weight'] = torch.zeros(1024, 1280)
        sd['body.0.bias'] = torch.zeros(1024)
        sd['body.1.weight'] = torch.ones(1024)
        sd['body.1.bias'] = torch.zeros(1024)
        sd['body.3.weight'] = torch.zeros(1024, 1024)
        sd['body.3.bias'] = torch.zeros(1024)
        sd['body.4.weight'] = torch.ones(1024)
        sd['body.4.bias'] = torch.zeros(1024)
        sd['body.6.weight'] = torch.zeros(2048 * 4, 1024)
        sd['body.6.bias'] = torch.zeros(2048 * 4)
        for i in range(5):
            for kind in ('mapping_', 'mapping_patch_'):
                p = '%s%d.' % (kind, i)
                sd[p + '0.weight'] = torch.zeros(1024, 1024)
                sd[p + '0.bias'] = torch.zeros(1024)
                sd[p + '1.weight'] = torch.ones(1024)
                sd[p + '1.bias'] = torch.zeros(1024)
                sd[p + '3.weight'] = torch.zeros(1024, 1024)
                sd[p + '3.bias'] = torch.zeros(1024)
                sd[p + '4.weight'] = torch.ones(1024)
                sd[p + '4.bias'] = torch.zeros(1024)
                sd[p + '6.weight'] = torch.zeros(2048, 1024)
                sd[p + '6.bias'] = torch.zeros(2048)
        encoder = studio_pulid.build_id_encoder(sd, torch)
        out = encoder(torch.zeros(1, 1280),
                      [torch.zeros(1, 577, 1024)] * 5)
        self.assertEqual(tuple(out.shape), (1, 9, 2048))

    def test_to_kv_and_attention_addition(self):
        import torch
        ip = {'1.to_k_ip.weight': torch.randn(1280, 2048),
              '1.to_v_ip.weight': torch.randn(1280, 2048)}
        kv = studio_pulid.build_to_kv(ip, torch)
        tokens = torch.randn(1, 13, 2048)
        k = kv['1_to_k_ip'](tokens)
        self.assertEqual(tuple(k.shape), (1, 13, 1280))
        q = torch.randn(1, 8, 16, 160)
        out = torch.randn(1, 16, 1280)
        add = studio_pulid.pulid_attention_addition(
            q, k, k, out, 1.0, 'ortho_v2', torch)
        self.assertEqual(tuple(add.shape), (1, 16, 1280))

    def test_attention_addition_aligns_kv_to_q_device(self):
        """PR #98 (PR #94 deploy canary, leg 2 SUBJECT-FAIL):
        the stored PuLID K/V pair is computed once per job
        from the ID embeds, on the embeds' device (CPU when
        the apply state was built off-GPU), while q rides the
        UNet's device -- the widened canary's first real
        generate died inside pulid_attention_addition with q
        on cuda:0 and ip_k/ip_v on cpu, because nothing moved
        the pair before scaled_dot_product_attention. The
        addition is the choke point every caller passes
        through, so it aligns the pair to q's device/dtype
        itself. The meta device stands in for 'a device that
        is not the KV pair's': on the unfixed code SDPA
        refuses the mixed pair outright; on the fixed code
        the result lives on q's device with q's shape."""
        import torch
        ip = {'1.to_k_ip.weight': torch.randn(1280, 2048),
              '1.to_v_ip.weight': torch.randn(1280, 2048)}
        kv = studio_pulid.build_to_kv(ip, torch)
        tokens = torch.randn(1, 13, 2048)
        k = kv['1_to_k_ip'](tokens)
        self.assertEqual(k.device.type, 'cpu')
        q = torch.randn(1, 8, 16, 160, device='meta')
        out = torch.randn(1, 16, 1280, device='meta')
        add = studio_pulid.pulid_attention_addition(
            q, k, k, out, 1.0, 'ortho_v2', torch)
        self.assertEqual(tuple(add.shape), (1, 16, 1280))
        self.assertEqual(add.device.type, 'meta')

    def test_processor_runs_on_real_diffusers_attention(self):
        """PR #94 (PR #93 canary leg-2 SUBJECT-FAIL): the
        PuLID processor must run against the REAL diffusers
        Attention class from the vendored stack, not a
        stand-in grown to carry whatever attributes the
        processor reads. Every fake in this suite's history
        had a head_dim because the ported code asked for
        one; the real vendored Attention has none (heads +
        inner_dim only), so the first real generate died
        with AttributeError inside the canary. Construct
        the real class, wrap its real processor, and call
        the PuLID processor end to end on CPU tensors."""
        import torch
        from diffusers.models.attention_processor import \
            Attention
        attn = Attention(query_dim=32, cross_attention_dim=32,
                         heads=4, dim_head=8)
        self.assertFalse(hasattr(attn, 'head_dim'))
        self.assertEqual(studio_pulid.attn_head_dim(attn), 8)
        spec = validate_pulid_params()
        kv = [(torch.randn(1, 3, 32), torch.randn(1, 3, 32))]
        state = studio_pulid.PulidApplyState(spec, kv, kv)
        self.assertTrue(state.active())
        processor = studio_pulid.PulidAttnProcessor(
            attn.processor, state, 0, torch)
        hidden = torch.randn(2, 5, 32)
        encoder = torch.randn(2, 7, 32)
        out = processor(attn, hidden,
                        encoder_hidden_states=encoder)
        self.assertEqual(tuple(out.shape), (2, 5, 32))

    def test_processor_routes_addition_through_to_out(self):
        """PR #99 (the production collapse): the PuLID term
        is computed in attention space, where the reference
        mechanism adds it BEFORE the attention's output
        projection; the base processor's output is already
        post-projection, so adding the raw term beside it
        skipped to_out's contraction (measured ~0.35 gain)
        and tripled the term's effective size -- weight-1.0
        generates at production steps/resolution collapsed
        to crystalline static. Pin the placement: with
        to_out set to a known 0.5x identity, the processor's
        output must be the base output plus HALF the raw
        addition, exactly. On the unfixed code the raw term
        lands whole and this fails."""
        import torch
        from diffusers.models.attention_processor import \
            Attention
        attn = Attention(query_dim=32, cross_attention_dim=32,
                         heads=4, dim_head=8)
        attn.eval()
        with torch.no_grad():
            attn.to_out[0].weight.copy_(
                0.5 * torch.eye(32))
            attn.to_out[0].bias.zero_()
        spec = validate_pulid_params()
        kv = [(torch.randn(1, 3, 32), torch.randn(1, 3, 32))]
        state = studio_pulid.PulidApplyState(spec, kv, kv)
        base = attn.processor
        processor = studio_pulid.PulidAttnProcessor(
            base, state, 0, torch)
        hidden = torch.randn(2, 5, 32)
        encoder = torch.randn(2, 7, 32)
        expected_base = base(attn, hidden,
                             encoder_hidden_states=encoder)
        q = attn.to_q(hidden)
        q = q.view(2, -1, attn.heads,
                   studio_pulid.attn_head_dim(attn))
        q = q.transpose(1, 2)
        ip_k, ip_v = processor._align(kv[0], kv[0], 2)
        raw = studio_pulid.pulid_attention_addition(
            q, ip_k, ip_v, expected_base, state.weight,
            state.projection, torch)
        out = processor(attn, hidden,
                        encoder_hidden_states=encoder)
        self.assertTrue(torch.allclose(
            out, expected_base + 0.5 * raw, atol=1e-5))

    def test_real_adapter_unload_takes_the_model_id(self):
        """PR #94 (PR #93 canary legs 2/3 HARNESS-ERROR):
        the canary helper registered adapter.unload as a
        bare cleanup while the real SdxlAdapter.unload
        requires the model id, so teardown died with
        TypeError after the subjects ran. Exercise the
        exact call the fixed helper now registers, against
        the real adapter class: unload with the variant id
        on a never-loaded adapter is a clean no-op sweep."""
        adapter = SdxlAdapter()
        adapter.unload('image-sdxl-realvis')
        self.assertIsNone(adapter.pipe)
        self.assertIsNone(adapter.loaded)

    def test_eva_tower_strict_loads_reference_grammar(self):
        """PR #92 (PLAN T1): the synthetic checkpoint is built
        from the committed MANIFEST of the real checkpoint's
        names+shapes in the REFERENCE grammar (the vendored
        EVA-CLIP class's own state dict) -- never from our own
        construction code's imagination. PR #91's version of
        this test generated its fixture in the transcription's
        own key grammar and passed a tower the real file then
        refused at the canary; the manifest is the oracle now.
        """
        import json
        import torch
        manifest = json.loads(
            (HERE / 'pulid_eva_checkpoint_manifest.json')
            .read_text(encoding='utf-8'))['tensors']
        torch.manual_seed(11)
        checkpoint = {
            name: torch.randn(*shape) * 0.02
            for name, shape in manifest.items()}
        tower, report = studio_pulid.build_eva_vision(
            checkpoint, torch)
        self.assertEqual(report['hidden_layers'],
                         [3, 7, 11, 15, 19])
        pooled, hidden = tower(torch.zeros(1, 3, 336, 336))
        self.assertEqual(tuple(pooled.shape), (1, 768))
        self.assertEqual(len(hidden), 5)
        for state in hidden:
            self.assertEqual(tuple(state.shape), (1, 577, 1024))

    def test_eva_tower_refuses_wrong_grammar(self):
        """Negative (PR #92 fix pass, Kavya NOTE 3): a state
        dict written in PR #91's hand-transcribed grammar --
        fused attn.qkv, ls1/ls2 layer scales, mlp.fc1/fc2, a
        proj head instead of head.* -- must be refused by
        build_eva_vision as the NAMED PulidError strict-load
        failure, never silently absorbed. The dict carries
        just enough correct scaffolding (patch_embed.proj and
        24 blocks' norm1) to pass the geometry pre-check, so
        the refusal under test is the strict load itself."""
        import torch
        sd = {'visual.patch_embed.proj.weight':
              torch.zeros(1024, 3, 14, 14),
              'visual.patch_embed.proj.bias': torch.zeros(1024),
              'visual.pos_embed': torch.zeros(1, 577, 1024),
              'visual.cls_token': torch.zeros(1, 1, 1024),
              'visual.proj.weight': torch.zeros(768, 1024),
              'visual.norm.weight': torch.zeros(1024),
              'visual.norm.bias': torch.zeros(1024)}
        for i in range(24):
            p = 'visual.blocks.%d.' % i
            sd[p + 'norm1.weight'] = torch.zeros(1024)
            sd[p + 'norm1.bias'] = torch.zeros(1024)
            sd[p + 'attn.qkv.weight'] = torch.zeros(3072, 1024)
            sd[p + 'attn.qkv.bias'] = torch.zeros(3072)
            sd[p + 'attn.proj.weight'] = torch.zeros(1024, 1024)
            sd[p + 'attn.proj.bias'] = torch.zeros(1024)
            sd[p + 'ls1'] = torch.ones(1024)
            sd[p + 'norm2.weight'] = torch.zeros(1024)
            sd[p + 'norm2.bias'] = torch.zeros(1024)
            sd[p + 'mlp.fc1.weight'] = torch.zeros(4096, 1024)
            sd[p + 'mlp.fc1.bias'] = torch.zeros(4096)
            sd[p + 'mlp.fc2.weight'] = torch.zeros(1024, 4096)
            sd[p + 'mlp.fc2.bias'] = torch.zeros(1024)
            sd[p + 'ls2'] = torch.ones(1024)
        with self.assertRaisesRegex(PulidError, 'strict-load'):
            studio_pulid.build_eva_vision(sd, torch)

    def test_eva_manifest_matches_vendored_construction(self):
        """The manifest and the vendored construction cannot
        drift apart silently: the vendored tower's own state
        dict IS the manifest's key set and shapes."""
        import json
        import torch
        manifest = json.loads(
            (HERE / 'pulid_eva_checkpoint_manifest.json')
            .read_text(encoding='utf-8'))['tensors']
        tower = studio_pulid._vendored_eva_tower(torch)
        live = {'visual.' + k: list(v.shape)
                for k, v in tower.state_dict().items()}
        self.assertEqual(live, manifest)

    def test_eva_real_file_construction(self):
        """House real-API rule: where the pinned EVA checkpoint
        actually exists, strict-load the REAL file and run one
        forward; where it does not (CI, this VM), skip honestly
        instead of simulating it. The deploy canary (leg 1)
        runs this same construction on the PC."""
        import torch
        path = _pinned_component_path('image-sdxl-pulid-eva-clip')
        if path is None:
            self.skipTest(
                'pinned EVA checkpoint not present on this '
                'machine (real-stack test; runs at the deploy '
                'canary)')
        module, _report = studio_pulid.load_eva_vision(path, torch)
        pooled, hidden = module(torch.zeros(1, 3, 336, 336))
        self.assertEqual(tuple(pooled.shape), (1, 768))
        self.assertEqual(len(hidden), 5)


def _canary_models_root():
    """The Models root the canary reads its installs from: the
    SAME root the production hub is constructed with --
    studio_workspaces builds Models(store.root / 'models') and
    the store root is studio_config.paths().workspaces_root.
    Resolved through the config, never a hardcoded mirror of
    the layout: if the install's roots are re-pointed by env
    or config, the canary follows production instead of
    reading yesterday's tree (the reviewer's tightening)."""
    from studio_config import paths
    return paths().workspaces_root / 'models'


def _pinned_component_path(row_id):
    """Locate an installed pinned catalog component (the EVA
    checkpoint / the PuLID safetensors) on THIS machine, or
    None. Env override first (the deploy canary sets it), then
    the config-resolved Models root production itself uses."""
    import os
    env = {'image-sdxl-pulid-eva-clip': 'STUDIO_PULID_EVA',
           'image-sdxl-pulid': 'STUDIO_PULID_WEIGHTS'}[row_id]
    override = os.environ.get(env)
    if override and Path(override).is_file():
        return Path(override)
    folder = _canary_models_root() / row_id
    if folder.is_dir():
        for child in sorted(folder.rglob('*')):
            if child.is_file():
                return child
    return None




# ------------------------------------------------------------------
# PR #92: sigma window, shape sequence, embedding provenance,
# the crop tuple, and the detailer re-key.

class SigmaWindowTests(unittest.TestCase):
    def _state(self, start=0.0, end=1.0):
        import studio_pulid
        spec = {'method': 'fidelity', 'projection': 'ortho_v2',
                'weight': 1.0, 'start': start, 'end': end}
        return studio_pulid.PulidApplyState(spec, {}, {})

    def test_default_window_covers_whole_table(self):
        state = self._state()
        table = [14.6, 10.0, 5.0, 1.0, 0.1]
        for i, sigma in enumerate(table):
            state.advance(i, 5, sigma=sigma, sigmas=table)
            self.assertTrue(state.active(), (i, sigma))

    def test_window_maps_by_fraction_of_index(self):
        state = self._state(start=0.25, end=0.75)
        table = [10.0, 8.0, 6.0, 4.0, 2.0]
        # window = [table[round(.75*4)], table[round(.25*4)]]
        #        = [table[3], table[1]] = [4.0, 8.0]
        state.advance(0, 5, sigma=10.0, sigmas=table)
        self.assertFalse(state.active())
        state.advance(2, 5, sigma=6.0, sigmas=table)
        self.assertTrue(state.active())
        state.advance(4, 5, sigma=2.0, sigmas=table)
        self.assertFalse(state.active())

    def test_fraction_fallback_without_table(self):
        state = self._state(start=0.5, end=1.0)
        state.advance(0, 4)
        self.assertFalse(state.active())
        state.advance(3, 4)
        self.assertTrue(state.active())


class ShapeSequenceTests(unittest.TestCase):
    def _shapes(self, dims):
        shapes = {}
        for i, dim in enumerate(dims):
            shapes['%d_to_k_ip' % i] = (dim, 1280)
            shapes['%d_to_v_ip' % i] = (dim, 1280)
        return shapes

    def test_matching_sequence_passes(self):
        import studio_pulid
        self.assertEqual(
            studio_pulid.pulid_shape_problems(
                self._shapes([1280, 640, 1280]), [1280, 640, 1280]),
            [])

    def test_permuted_sequence_refused(self):
        import studio_pulid
        problems = studio_pulid.pulid_shape_problems(
            self._shapes([640, 1280]), [1280, 640])
        self.assertEqual(len(problems), 4)
        self.assertIn('shape sequence', problems[0])

    def test_count_mismatch_refused(self):
        import studio_pulid
        problems = studio_pulid.pulid_shape_problems(
            self._shapes([1280]), [1280, 1280])
        self.assertEqual(len(problems), 1)

    def test_unet_dims_none_for_doubles(self):
        import studio_pulid
        self.assertIsNone(
            studio_pulid.unet_attn2_inner_dims(SimpleNamespace()))


class _FakeFace:
    def __init__(self):
        # antelopev2-style RAW embedding: norm >> 1 by design.
        self.embedding = [3.0, 4.0] + [0.0] * 510
        self.normed_embedding = [1.0] + [0.0] * 511
        self.bbox = [0.0, 0.0, 100.0, 100.0]
        self.kps = [[0.0, 0.0]] * 5


class EmbeddingProvenanceTests(unittest.TestCase):
    def _adapter(self):
        adapter = SdxlAdapter()
        adapter._reference_file = lambda reference: (
            'ref-key', Path('ref.png'), False)
        return adapter

    def test_pulid_embedding_is_raw_antelopev2(self):
        adapter = self._adapter()
        seen = {}

        def largest(pack, path):
            seen['pack'] = pack
            return _FakeFace()
        adapter._largest_face = largest
        vector = adapter._pulid_embedding('ref')
        self.assertEqual(seen['pack'], 'antelopev2')
        self.assertEqual(vector[:2], [3.0, 4.0])
        import math
        self.assertAlmostEqual(
            math.sqrt(sum(v * v for v in vector)), 5.0)

    def test_pulid_embedding_never_falls_back(self):
        adapter = self._adapter()

        def boom(pack, path):
            raise RuntimeError('antelopev2 pack not installed')
        adapter._largest_face = boom
        with self.assertRaises(SwapError) as caught:
            adapter._pulid_embedding('ref')
        self.assertIn('never falls back', str(caught.exception))

    def test_pulid_cache_key_and_no_buffalo_path(self):
        # PR #107: the buffalo_l embedding entry (_face_embedding)
        # was FaceID's and is removed with its route -- the
        # cross-route cache separation this test used to pin is
        # now structural: only the (antelopev2, raw) entry exists.
        adapter = self._adapter()
        adapter._largest_face = lambda pack, path: _FakeFace()
        pulid = adapter._pulid_embedding('ref')
        self.assertEqual(pulid[0], 3.0)
        self.assertFalse(hasattr(adapter, '_face_embedding'))
        keys = set(adapter._embedding_cache)
        self.assertEqual(keys, {('ref-key', 'antelopev2', 'raw')})


class AlignedCropTests(unittest.TestCase):
    def setUp(self):
        try:
            import cv2  # noqa: F401
            import numpy  # noqa: F401
        except Exception:
            self.skipTest('cv2/numpy absent (bare CI posture); '
                          'the crop runs at the deploy canary')

    def _adapter(self, norm_crop2):
        import sys
        import types
        adapter = SdxlAdapter()
        face = _FakeFace()
        app = SimpleNamespace(get=lambda image: [face])
        seen = {}

        def insightface_app(pack):
            seen['pack'] = pack
            return app
        adapter._insightface_app = insightface_app
        face_align = types.ModuleType('insightface.utils.face_align')
        face_align.norm_crop2 = norm_crop2
        utils = types.ModuleType('insightface.utils')
        utils.face_align = face_align
        package = types.ModuleType('insightface')
        package.utils = utils
        self._modules = mock.patch.dict(sys.modules, {
            'insightface': package,
            'insightface.utils': utils,
            'insightface.utils.face_align': face_align})
        self._modules.start()
        self.addCleanup(self._modules.stop)
        import tempfile
        handle = tempfile.NamedTemporaryFile(
            suffix='.png', delete=False)
        handle.close()
        Image.new('RGB', (64, 64)).save(handle.name)
        self.addCleanup(lambda: Path(handle.name).unlink())
        return adapter, handle.name, seen

    def test_tuple_unpacked_and_stamped(self):
        import numpy as np

        def norm_crop2(image, landmark=None, image_size=512):
            return np.zeros((512, 512, 3), dtype=np.uint8), None
        adapter, path, seen = self._adapter(norm_crop2)
        result = adapter._aligned_face_crop(
            path, pack='antelopev2')
        self.assertEqual(seen['pack'], 'antelopev2')
        image, alignment = result
        self.assertEqual(alignment, 'norm_crop2')
        self.assertEqual(image.size, (512, 512))
        self.assertEqual(image.mode, 'RGB')

    def test_fallback_is_stamped_not_silent(self):
        def norm_crop2(image, landmark=None, image_size=512):
            raise RuntimeError('alignment exploded')
        adapter, path, _seen = self._adapter(norm_crop2)
        with self.assertLogs(level='WARNING'):
            image, alignment = adapter._aligned_face_crop(path)
        self.assertEqual(alignment, 'bbox_fallback')
        self.assertIsNotNone(image)


class DetailerBuildTests(unittest.TestCase):
    """The detailer redraws through the RESIDENT build (PR #107).

    Historically (PR #92) a faceid build had to be re-keyed to
    faceid=False before the redraw, because the FaceID attach
    flipped the UNet to require image_embeds on every call.
    FaceID is removed and no build carries an identity attach,
    so the pass runs on the job's own build as it stands --
    these pins assert _ensure_variant is never called by the
    detailer path, with or without a LoRA in force."""

    def _adapter(self, with_lora):
        adapter = SdxlAdapter()
        adapter.pipe = object()
        adapter._load_ctx = {}
        adapter.pipe_variant = 'plain'
        adapter._build_lora = (('some-lora', 0.8),) \
            if with_lora else None
        adapter._job_lora = {'id': 'some-lora'} if with_lora \
            else None
        calls = []

        def ensure(variant, lora=None):
            calls.append((variant, lora))
            return True
        adapter._ensure_variant = ensure
        return adapter, calls

    def _run_pass(self, adapter):
        with mock.patch.object(
                detailer, 'detail_faces',
                lambda image, redraw, prompt, **kw: (
                    image, {'status': 'no_face', 'faces': []})):
            _image, report = adapter.detail_faces(
                Image.new('RGB', (64, 64)))
        return report

    def test_detailer_never_rekeys_with_lora_in_force(self):
        adapter, calls = self._adapter(with_lora=True)
        report = self._run_pass(adapter)
        self.assertEqual(report['status'], 'no_face')
        self.assertEqual(calls, [])

    def test_detailer_never_rekeys_without_lora(self):
        adapter, calls = self._adapter(with_lora=False)
        report = self._run_pass(adapter)
        self.assertEqual(report['status'], 'no_face')
        self.assertEqual(calls, [])


# ------------------------------------------------------------------
# The hardened deploy canary, committed (PR #92): legs 0-4 as
# real-stack tests with THREE-VALUED outcomes. A leg's setup
# raising is a HARNESS-ERROR; the subject call raising (or an
# assertion inside it) is a SUBJECT-FAIL; neither may wear the
# other's name (the PR #91 canary's leg 2 wore a production bug
# as a harness bug for a full review cycle). Legs skip honestly
# where the canary environment (pinned files, packs, reference)
# is absent -- CI never runs them; the deploy canary does.

def _leg_outcome(setup, subject):
    import traceback
    try:
        ctx = setup()
    except unittest.SkipTest:
        raise
    except Exception:
        return 'HARNESS-ERROR', traceback.format_exc()
    try:
        subject(ctx)
    except Exception:
        return 'SUBJECT-FAIL', traceback.format_exc()
    return 'PASS', ''


class CanaryModelsRootTests(unittest.TestCase):
    """The canary's Models root follows the config resolution
    production uses (studio_config.paths().workspaces_root),
    never a hardcoded mirror of the layout: re-point the
    workspaces root and the canary reads the new tree."""

    def _patch_root(self, workspaces_root):
        import studio_config
        fake = SimpleNamespace(workspaces_root=workspaces_root)
        return mock.patch.object(studio_config, 'paths',
                                 lambda: fake)

    def test_root_follows_config_paths(self):
        with self._patch_root(Path('/elsewhere/ws')):
            self.assertEqual(_canary_models_root(),
                             Path('/elsewhere/ws') / 'models')

    def test_pinned_component_reads_the_config_root(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'ws'
            planted = (root / 'models' / 'image-sdxl-pulid'
                       / 'pulid.safetensors')
            planted.parent.mkdir(parents=True)
            planted.write_bytes(b'weights')
            env = {k: v for k, v in os.environ.items()
                   if k != 'STUDIO_PULID_WEIGHTS'}
            with self._patch_root(root), \
                    mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(
                    _pinned_component_path('image-sdxl-pulid'),
                    planted)
            with self._patch_root(Path(tmp) / 'empty'), \
                    mock.patch.dict(os.environ, env, clear=True):
                self.assertIsNone(
                    _pinned_component_path('image-sdxl-pulid'))


class PulidCanaryLegTests(unittest.TestCase):
    def _run(self, setup, subject):
        outcome, detail = _leg_outcome(setup, subject)
        self.assertEqual(outcome, 'PASS',
                         'canary leg outcome %s\n%s'
                         % (outcome, detail))

    def _canary_paths(self):
        eva = _pinned_component_path('image-sdxl-pulid-eva-clip')
        weights = _pinned_component_path('image-sdxl-pulid')
        if eva is None or weights is None:
            self.skipTest('pinned PuLID components not present '
                          'on this machine (deploy-canary leg)')
        import os
        reference = os.environ.get('STUDIO_CANARY_REFERENCE')
        if not reference or not Path(reference).is_file():
            self.skipTest('STUDIO_CANARY_REFERENCE not set to '
                          'an existing reference image')
        return eva, weights, Path(reference)

    def test_leg0_preflight(self):
        def setup():
            eva, weights, reference = self._canary_paths()
            import json
            record = json.loads(
                (HERE / 'pulid_pinned_api.json')
                .read_text(encoding='utf-8'))
            sizes = record['residency']['file_bytes']
            return eva, weights, reference, sizes

        def subject(ctx):
            eva, weights, reference, sizes = ctx
            self.assertEqual(
                eva.stat().st_size,
                sizes['image-sdxl-pulid-eva-clip'])
            self.assertEqual(
                weights.stat().st_size,
                sizes['image-sdxl-pulid'])
            Image.open(reference).load()
            import cv2
            self.assertIsNotNone(cv2.imread(str(reference)))
            from studio_model_swap import auditor_root
            root = auditor_root()
            self.assertTrue(
                (root / 'models' / 'buffalo_l').is_dir())
            self.assertTrue(
                (root / 'models' / 'antelopev2').is_dir())
        self._run(setup, subject)

    def test_leg1_eva_real_file(self):
        def setup():
            eva, _w, reference = self._canary_paths()
            return eva, reference

        def subject(ctx):
            eva, reference = ctx
            import torch
            import studio_pulid
            module, report = studio_pulid.load_eva_vision(
                eva, torch)
            self.assertEqual(report['hidden_layers'],
                             [3, 7, 11, 15, 19])
            adapter = SdxlAdapter()
            aligned = adapter._aligned_face_crop(
                reference, pack='antelopev2')
            self.assertIsNotNone(aligned)
            crop, alignment = aligned
            self.assertEqual(alignment, 'norm_crop2')
            import numpy as np
            import studio_pulid
            resized = crop.resize((336, 336), Image.BICUBIC)
            resized = resized.convert('L').convert('RGB')
            array = (np.asarray(resized, dtype=np.float32)
                     / 255.0)
            mean = np.array(studio_pulid.EVA_MEAN,
                            dtype=np.float32)
            std = np.array(studio_pulid.EVA_STD,
                           dtype=np.float32)
            tensor = torch.from_numpy(
                ((array - mean) / std)
                .transpose(2, 0, 1)[None])
            with torch.no_grad():
                pooled, hidden = module(tensor)
            self.assertEqual(tuple(pooled.shape), (1, 768))
            self.assertEqual(len(hidden), 5)
        self._run(setup, subject)

    def test_leg1b_pulid_weights_real_file(self):
        def setup():
            eva, weights, reference = self._canary_paths()
            return eva, weights

        def subject(ctx):
            eva, weights = ctx
            import torch
            import studio_pulid
            module, _report = studio_pulid.load_eva_vision(
                eva, torch)
            model = studio_pulid.load_pulid_model(weights, torch)
            with torch.no_grad():
                pooled, hidden = module(
                    torch.zeros(1, 3, 336, 336))
                id_cond = torch.cat(
                    [torch.zeros(1, 512), pooled], dim=-1)
                tokens = model.image_embeds(id_cond, hidden)
                kv = model.project(tokens)
            self.assertEqual(tokens.dim(), 3)
            self.assertEqual(tuple(tokens.shape)[0], 1)
            self.assertEqual(tuple(tokens.shape)[2], 2048)
            # The probe-verified count for the real pairing.
            self.assertEqual(len(model.layer_indices), 70)
            self.assertEqual(len(kv), 70)
        self._run(setup, subject)

    def _canary_adapter(self):
        """A production adapter loaded with the canary variant
        (env STUDIO_CANARY_VARIANT, e.g. image-sdxl-realvis).
        Legs 2-3 need a real resident pipe; they run only where
        the deploy canary sets the variant."""
        import os
        variant = os.environ.get('STUDIO_CANARY_VARIANT')
        if not variant:
            self.skipTest('STUDIO_CANARY_VARIANT not set '
                          '(deploy-canary leg)')
        self._canary_paths()
        # Production loads through ModelResidency.ensure, which
        # passes the Models hub's resolved entry for the id
        # (studio_model_swap.py; the entry is produced by
        # JobQueue._ensure_model in studio_queue.py). The bare
        # load(variant) this helper used before starved the
        # adapter of that 'entry' argument and died in setup, so
        # legs 2-3 classified HARNESS-ERROR at the PR #92 deploy
        # canary without ever reaching their subjects. Mirror
        # production: resolve the entry from the same Models root
        # the backend hub is constructed with (the
        # media-workspaces models dir whose registry.json carries
        # this machine's install records -- the same base
        # _canary_paths reads its component folders from).
        from studio_models import Models
        entry = Models(_canary_models_root()).resolved_entry(
            variant)
        adapter = SdxlAdapter()
        adapter.load(variant, entry)
        # PR #94: SdxlAdapter.unload requires the model id;
        # registering the bare method made every leg's
        # teardown call unload() with no argument and die
        # with TypeError AFTER the subject had run (PR #93
        # deploy canary, legs 2 and 3). Pass the variant.
        self.addCleanup(adapter.unload, variant)
        return adapter, variant

    def test_leg2_arming_end_to_end(self):
        def setup():
            adapter, variant = self._canary_adapter()
            _e, _w, reference = self._canary_paths()
            return adapter, variant, reference

        def subject(ctx):
            adapter, variant, reference = ctx
            # The production entry point: a generate-shaped
            # PuLID call. Arming asserts the count contract AND
            # the shape sequence against the resident UNet
            # before any processor is patched; a contract
            # failure raises out of generate() and lands here
            # as SUBJECT-FAIL, never a partial arm.
            image = adapter.generate(
                'canary portrait', reference_image=str(reference),
                identity_route='pulid', steps=1, seed=7,
                width=512, height=512)
            self.assertIsNotNone(image)
            self.assertEqual(adapter.pulid_used['method'],
                             'fidelity')
            self.assertEqual(adapter.pulid_used['alignment'],
                             'norm_crop2')
            import studio_pulid
            dims = studio_pulid.unet_attn2_inner_dims(
                adapter.pipe.unet)
            self.assertIsNotNone(dims)
            model = adapter._get_pulid_model()
            shapes = {name: tuple(linear.weight.shape)
                      for name, linear in model.to_kvs.items()}
            self.assertEqual(
                studio_pulid.pulid_shape_problems(shapes, dims),
                [])
        self._run(setup, subject)

    def test_leg3_detailer_against_both_builds(self):
        def setup():
            adapter, variant = self._canary_adapter()
            _e, _w, reference = self._canary_paths()
            return adapter, variant, reference

        def subject(ctx):
            adapter, variant, reference = ctx
            target = Image.open(reference).convert('RGB')
            # (a) the plain build the load produced.
            _img, report = adapter.detail_faces(target)
            self.assertEqual(report['status'], 'detailed')
            # (b) a FaceID build: the redraw must re-key to a
            # clean faceid=False build of the same LoRA instead
            # of dying on the UNet's ip_image_proj config (the
            # PR #91 canary's leg 3 failure).
            adapter._ensure_variant(variant, faceid=True,
                                    lora=None)
            self.assertTrue(adapter._build_faceid)
            _img, report = adapter.detail_faces(target)
            self.assertEqual(report['status'], 'detailed')
            self.assertFalse(adapter._build_faceid)
        self._run(setup, subject)

    def test_leg4_recognizer_provenance(self):
        def setup():
            _e, _w, reference = self._canary_paths()
            import insightface  # noqa: F401
            from studio_model_swap import auditor_root
            return reference, auditor_root()

        def subject(ctx):
            reference, root = ctx
            import insightface
            import numpy as np
            app = insightface.app.FaceAnalysis(
                name='antelopev2', root=str(root),
                providers=['CPUExecutionProvider'])
            app.prepare(ctx_id=-1, det_size=(640, 640))
            import cv2
            faces = app.get(cv2.imread(str(reference)))
            self.assertTrue(faces)
            face = max(faces, key=lambda f: (
                f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            adapter = SdxlAdapter()
            vector = adapter._pulid_embedding(reference)
            self.assertTrue(np.allclose(
                vector, [float(v) for v in face.embedding],
                atol=1e-5))
            # The raw vector is NOT unit-norm (that is the
            # point); and the FaceID route still serves its own
            # buffalo_l normed vector, untouched.
            norm = float(np.linalg.norm(vector))
            self.assertGreater(abs(norm - 1.0), 0.5)
            faceid = adapter._face_embedding(reference)
            self.assertAlmostEqual(
                float(np.linalg.norm(faceid)), 1.0, places=3)
        self._run(setup, subject)

    def _assert_stacked_image_healthy(self, adapter, image,
                                      label):
        """The two mechanical signatures of the PR #99
        collapse family. (1) Pixel-scale static: high-
        frequency energy (mean absolute neighbour difference,
        grayscale) measured 11.6-17.1 on fully collapsed
        frames and 5.8-8.3 on healthy ones -- asserted
        hf < 10. (2) The mosaic shape (field cell B2: the
        scene survived but the oversized identity term tiled
        the person in crystalline confetti and dissolved the
        face; its global hf read a healthy-looking 6.71, so
        hf alone cannot see it): the production recognizer
        must find a face in the frame -- B2's own job audit
        recorded NO_FACE. Both asserted, always together."""
        import numpy as np
        grey = np.asarray(image.convert('L'), dtype=np.float64)
        hf = float(np.abs(np.diff(grey, axis=0)).mean()
                   + np.abs(np.diff(grey, axis=1)).mean())
        self.assertLess(
            hf, 10.0,
            '%s reads as collapsed static (hf energy %.2f; '
            'healthy band 5.8-8.3, collapsed band 11.6-17.1)'
            % (label, hf))
        import tempfile
        with tempfile.NamedTemporaryFile(
                suffix='.png', delete=False) as tmp:
            path = tmp.name
        try:
            image.save(path)
            face = adapter._largest_face('antelopev2', path)
        finally:
            import os
            os.unlink(path)
        self.assertIsNotNone(
            face,
            '%s: no face detected -- the mosaic failure '
            'shape (field cell B2) is present' % label)

    def _stacked_setup(self):
        adapter, variant = self._canary_adapter()
        _e, _w, reference = self._canary_paths()
        lora_file = (HERE.parent / 'data' / 'media-workspaces'
                     / 'lora-training' / 'loras'
                     / 'nyxieprime-sdxl-700.safetensors')
        if not lora_file.is_file():
            self.skipTest('promoted nyxieprime-sdxl-700 LoRA '
                          'not present on this machine '
                          '(deploy-canary leg)')
        import hashlib
        sha = hashlib.sha256(lora_file.read_bytes()).hexdigest()
        return adapter, variant, reference, lora_file, sha

    _STACKED_PROMPT = (
        'nyxieprime, portrait of a woman laughing in a '
        'bright kitchen, holding a mug with both hands, '
        'chest-up framing, window daylight, photorealistic, '
        'natural skin texture')
    _STACKED_NEGATIVE = ('blurry, deformed, extra fingers, '
                         'bad anatomy, cartoon, anime, '
                         'painting')

    def test_leg5_stacked_generate_quality(self):
        """PR #99: the combination the widened canary missed.
        Leg 2 arms PuLID at 1 step / 512px with no quality
        assertion; Nyxie's first real A/B then collapsed to
        crystalline static in the STACKED configuration
        (LoRA + PuLID, production steps and resolution)
        because the port added the identity term after the
        output projection at ~3x its intended size. This leg
        runs that configuration -- the field failure's own
        recipe (25 steps, 832x1216, LoRA 0.8, PuLID weight
        1.0; the canary's standing close-up reference stands
        in for the field's full-body one, the collapse having
        been measured reference-independent) -- under both
        mechanical health assertions. Skips honestly where
        the promoted LoRA is absent."""
        def setup():
            return self._stacked_setup()

        def subject(ctx):
            adapter, variant, reference, lora_file, sha = ctx
            image = adapter.generate(
                self._STACKED_PROMPT,
                negative_prompt=self._STACKED_NEGATIVE,
                reference_image=str(reference),
                identity_route='pulid', pulid_weight=1.0,
                steps=25, seed=424242, width=832, height=1216,
                lora_id='nyxieprime-sdxl-700',
                lora_path=str(lora_file), lora_sha256=sha,
                lora_scale=0.8)
            self.assertIsNotNone(image)
            self.assertEqual(adapter.pulid_used['method'],
                             'fidelity')
            self._assert_stacked_image_healthy(
                adapter, image, 'leg 5 (stacked w1.0)')
        self._run(setup, subject)

    def test_leg5b_b2_recipe_quality(self):
        """PR #99, field cell B2 (Nyxie's corrected-recipe
        rerun, job 2d44e35d): PuLID 0.8, window 0.1-0.75,
        LoRA 0.6, tight close-up reference. On the broken
        code the scene survived but the person was tiled in
        crystalline mosaic and the face dissolved (the job's
        audit recorded NO_FACE) -- the same oversized-term
        defect at a partial dose, in a shape the global hf
        statistic cannot see (6.71, inside the healthy band).
        This leg runs B2's recipe (the canary's standing
        close-up reference IS B2's reference class) under
        both health assertions, the face check being the one
        that convicts this shape."""
        def setup():
            return self._stacked_setup()

        def subject(ctx):
            adapter, variant, reference, lora_file, sha = ctx
            image = adapter.generate(
                self._STACKED_PROMPT,
                negative_prompt=self._STACKED_NEGATIVE,
                reference_image=str(reference),
                identity_route='pulid', pulid_weight=0.8,
                pulid_start=0.1, pulid_end=0.75,
                steps=25, seed=424242, width=832, height=1216,
                lora_id='nyxieprime-sdxl-700',
                lora_path=str(lora_file), lora_sha256=sha,
                lora_scale=0.6)
            self.assertIsNotNone(image)
            self._assert_stacked_image_healthy(
                adapter, image, 'leg 5b (B2 recipe)')
        self._run(setup, subject)


if __name__ == '__main__':
    unittest.main()
