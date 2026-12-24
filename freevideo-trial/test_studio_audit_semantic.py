"""Tests for the auditor semantic stage (Pluggable Models PR 3).

Real construction throughout, per the house rule for stage
boundaries: the real checklist loader, prompt builder and answer
parser; the real SemanticStage and studio_auditor.audit_image
(driven with fake detectors and a stub image decoder -- the
detectors and cv2 are the auditor's own weight boundary, exactly
as test_studio_auditor treats them); the real catalog/plan/
registry code against a canned HF manifest carrying the values
verified from the repo's own listing on 2026-12-24; the real
ModelResidency refusing the audit model; and the real llama.cpp
runner logic against a fake server boundary (health + chat
completions HTTP shapes). The only things never real here are the
VLM weights themselves: no downloads, no GPU, no model bytes.
"""
import io, json, os, sys, tempfile, types, unittest
from pathlib import Path
from unittest import mock

import studio_audit_semantic as semantic
from studio_audit_semantic import (MODEL_ID, LlamaCppVlmRunner,
                                   SemanticStage)
import studio_auditor as auditor
import studio_auto_audit as auto
from studio_models import CATALOG, DEFAULTS, Models, registry_entry
from studio_model_swap import (ModelResidency, SwapError,
                               default_adapters)

ITEMS = [{'key': 'fork',
          'question': 'Is her tongue split into two separate '
                      'pointed tips?'},
         {'key': 'tail',
          'question': 'Does her tail grow from her tailbone?'}]
CHECKLISTS = {'testgirl': ITEMS}

ENV_KEYS = ('STUDIO_AUDIT_VLM_MODEL', 'STUDIO_AUDIT_VLM_PROJECTOR',
            'STUDIO_AUDIT_CHECKLISTS', 'STUDIO_AUDIT_SEMANTIC',
            'STUDIO_LLAMA_SERVER')


class EnvCleanTestCase(unittest.TestCase):
    def setUp(self):
        self._saved = {key: os.environ.get(key) for key in ENV_KEYS}
        for key in ENV_KEYS:
            os.environ.pop(key, None)
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.image = self.base / 'shot.png'
        self.image.write_bytes(b'fake-png-bytes')

    def tearDown(self):
        self.temp.cleanup()
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class ChecklistTests(EnvCleanTestCase):
    def test_loads_real_file_and_normalizes(self):
        path = self.base / 'checklists.json'
        path.write_text(json.dumps({
            '_notes': 'documentation, not a character',
            'TestGirl': ITEMS,
            'Broken': [{'key': 'x'}],
            'AlsoBroken': 'not-a-list',
        }), encoding='utf-8')
        loaded = semantic.load_checklists(path)
        self.assertEqual(set(loaded), {'testgirl'})
        self.assertEqual(loaded['testgirl'], ITEMS)

    def test_missing_file_is_empty_not_an_error(self):
        self.assertEqual(
            semantic.load_checklists(self.base / 'nope.json'), {})

    def test_lookup_is_case_insensitive(self):
        self.assertEqual(
            semantic.checklist_for('TestGirl', CHECKLISTS), ITEMS)
        self.assertEqual(
            semantic.checklist_for('TESTGIRL', CHECKLISTS), ITEMS)
        self.assertIsNone(semantic.checklist_for('Nobody',
                                                 CHECKLISTS))
        self.assertIsNone(semantic.checklist_for(None, CHECKLISTS))

    def test_shipped_checklists_parse(self):
        loaded = semantic.load_checklists(
            Path(__file__).with_name('audit-checklists.json'))
        self.assertIn('nyxie', loaded)
        keys = {item['key'] for item in loaded['nyxie']}
        self.assertIn('forked_tongue', keys)


class PromptTests(unittest.TestCase):
    def test_prompt_is_built_from_the_data(self):
        prompt = semantic.build_prompt('TestGirl', ITEMS)
        for item in ITEMS:
            self.assertIn(item['key'], prompt)
            self.assertIn(item['question'], prompt)
        self.assertIn('unverifiable', prompt)
        self.assertIn('TestGirl', prompt)

    def test_reworded_data_rewords_the_prompt(self):
        changed = [{'key': 'fork',
                    'question': 'ZZZ unique wording'}]
        self.assertIn('ZZZ unique wording',
                      semantic.build_prompt('TestGirl', changed))


class ParseAnswersTests(unittest.TestCase):
    KEYS = ('fork', 'tail')

    def test_clean_json(self):
        self.assertEqual(
            semantic.parse_answers('{"fork": "yes", "tail": "no"}',
                                   self.KEYS),
            {'fork': 'yes', 'tail': 'no'})

    def test_json_wrapped_in_prose_and_fences(self):
        text = ('Sure! Here is my answer:\n```json\n'
                '{"fork": "no", "tail": "yes"}\n```\nDone.')
        self.assertEqual(semantic.parse_answers(text, self.KEYS),
                         {'fork': 'no', 'tail': 'yes'})

    def test_synonyms_coerce_and_unknowns_are_ignored(self):
        parsed = semantic.parse_answers(
            '{"fork": "Yes, clearly visible", "tail": "present", '
            '"extra_key": "no"}', self.KEYS)
        self.assertEqual(parsed, {'fork': 'yes', 'tail': 'yes'})

    def test_not_visible_is_unverifiable_not_no(self):
        parsed = semantic.parse_answers(
            '{"fork": "not visible in this image", "tail": "no"}',
            self.KEYS)
        self.assertEqual(parsed['fork'], 'unverifiable')
        self.assertEqual(parsed['tail'], 'no')

    def test_missing_and_garbage_are_unverifiable(self):
        self.assertEqual(
            semantic.parse_answers('{"fork": "yes"}', self.KEYS),
            {'fork': 'yes', 'tail': 'unverifiable'})
        self.assertEqual(
            semantic.parse_answers('I cannot answer that.',
                                   self.KEYS),
            {'fork': 'unverifiable', 'tail': 'unverifiable'})
        self.assertEqual(
            semantic.parse_answers('["yes", "no"]', self.KEYS),
            {'fork': 'unverifiable', 'tail': 'unverifiable'})
        self.assertEqual(
            semantic.parse_answers(None, self.KEYS),
            {'fork': 'unverifiable', 'tail': 'unverifiable'})


class StubRunner:
    """The weight boundary: stands in for the VLM server process."""

    def __init__(self, text):
        self.text = text
        self.calls = []
        self.closed = False

    def __call__(self, image_path, prompt):
        self.calls.append((Path(image_path), prompt))
        if isinstance(self.text, Exception):
            raise self.text
        return self.text

    def close(self):
        self.closed = True


class SemanticSectionTests(EnvCleanTestCase):
    def test_ok_section_with_answers_and_mismatches(self):
        runner = StubRunner('{"fork": "yes", "tail": "no"}')
        section = semantic.semantic_section(
            self.image, 'TestGirl', runner=runner,
            checklists=CHECKLISTS)
        self.assertEqual(section['status'], 'ok')
        self.assertEqual(section['model'], MODEL_ID)
        self.assertEqual(
            {a['key']: a['answer'] for a in section['answers']},
            {'fork': 'yes', 'tail': 'no'})
        self.assertEqual(section['mismatches'], ['tail'])
        self.assertEqual(section['unverifiable'], [])
        self.assertIn('tailbone', runner.calls[0][1])

    def test_runner_failure_is_an_error_section_not_a_raise(self):
        section = semantic.semantic_section(
            self.image, 'TestGirl',
            runner=StubRunner(RuntimeError('server died')),
            checklists=CHECKLISTS)
        self.assertEqual(section['status'], 'error')
        self.assertIn('server died', section['error'])

    def test_no_checklist_is_unavailable(self):
        section = semantic.semantic_section(
            self.image, 'Stranger', runner=StubRunner('{}'),
            checklists=CHECKLISTS)
        self.assertEqual(section['status'], 'unavailable')
        self.assertIn('no audit checklist', section['reason'])

    def test_checklist_without_install_is_unavailable(self):
        section = semantic.semantic_section(
            self.image, 'TestGirl', checklists=CHECKLISTS,
            models_root=self.base / 'models')
        self.assertEqual(section['status'], 'unavailable')
        self.assertIn(MODEL_ID, section['reason'])

    def test_disabled(self):
        section = semantic.semantic_section(
            self.image, 'TestGirl', runner=StubRunner('{}'),
            checklists=CHECKLISTS, enabled=False)
        self.assertEqual(section['status'], 'disabled')


class ResolveInstallTests(EnvCleanTestCase):
    def publish(self):
        folder = self.base / 'models' / MODEL_ID
        folder.mkdir(parents=True)
        model = folder / CATALOG[MODEL_ID]['file']
        projector = folder / CATALOG[MODEL_ID]['projector']
        model.write_bytes(b'gguf')
        projector.write_bytes(b'mmproj')
        (self.base / 'models' / 'registry.json').write_text(
            json.dumps({'installed': {MODEL_ID: {
                'path': str(model), 'verified': True}}}),
            encoding='utf-8')
        return model, projector

    def test_resolves_from_the_catalog_record(self):
        model, projector = self.publish()
        self.assertEqual(
            semantic.resolve_install(
                models_root=self.base / 'models'),
            (model, projector))

    def test_missing_projector_is_unavailable(self):
        model, projector = self.publish()
        projector.unlink()
        self.assertIsNone(
            semantic.resolve_install(
                models_root=self.base / 'models'))

    def test_no_record_is_unavailable(self):
        (self.base / 'models').mkdir()
        self.assertIsNone(
            semantic.resolve_install(
                models_root=self.base / 'models'))


class FakeResponse:
    def __init__(self, payload, status=200):
        self._bytes = payload if isinstance(payload, bytes) \
            else json.dumps(payload).encode()
        self.status = status

    def read(self):
        return self._bytes

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakePopen:
    def __init__(self):
        self.args = None
        self.terminated = False

    def __call__(self, args, **kwargs):
        self.args = args
        return self

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True


class RunnerTests(EnvCleanTestCase):
    def test_server_round_trip_cpu_only(self):
        popen = FakePopen()
        seen = {}

        def urlopen(url, timeout=None, **kwargs):
            target = getattr(url, 'full_url', url)
            if target.endswith('/health'):
                return FakeResponse({'status': 'ok'})
            if target.endswith('/v1/chat/completions'):
                seen['body'] = json.loads(url.data.decode('utf-8'))
                return FakeResponse({'choices': [{'message': {
                    'content': '{"fork": "yes"}'}}]})
            raise AssertionError('unexpected url: %s' % target)

        runner = LlamaCppVlmRunner(
            self.base / 'model.gguf', self.base / 'mmproj.gguf',
            exe=Path(sys.executable), popen=popen, urlopen=urlopen,
            port=59999)
        text = runner(self.image, 'the prompt')
        self.assertEqual(text, '{"fork": "yes"}')
        self.assertEqual(popen.args[popen.args.index('-ngl') + 1],
                         '0')
        self.assertIn('--mmproj', popen.args)
        self.assertIn(str(self.base / 'model.gguf'), popen.args)
        content = seen['body']['messages'][0]['content']
        self.assertEqual(content[0]['text'], 'the prompt')
        self.assertTrue(content[1]['image_url']['url'].startswith(
            'data:image/png;base64,'))
        runner.close()
        self.assertTrue(popen.terminated)

    def test_missing_server_binary_is_a_named_error(self):
        runner = LlamaCppVlmRunner(
            self.base / 'model.gguf', self.base / 'mmproj.gguf',
            exe=self.base / 'no-such-server', popen=FakePopen(),
            urlopen=lambda *a, **k: FakeResponse({}))
        with self.assertRaisesRegex(RuntimeError, 'not found'):
            runner(self.image, 'prompt')


class StageTests(EnvCleanTestCase):
    def test_stage_reuses_runner_and_closes_it(self):
        runner = StubRunner('{"fork": "no", "tail": "yes"}')
        stage = SemanticStage(runner=runner, checklists=CHECKLISTS)
        section = stage.run(self.image, 'TestGirl')
        self.assertEqual(section['status'], 'ok')
        self.assertEqual(section['mismatches'], ['fork'])
        stage.close()
        self.assertTrue(runner.closed)

    def test_disabled_stage_adds_nothing(self):
        stage = SemanticStage(enabled=False,
                              runner=StubRunner('{}'),
                              checklists=CHECKLISTS)
        self.assertIsNone(stage.run(self.image, 'TestGirl'))


# --- Real audit-pipeline construction: audit_image with its own
# weight boundary faked (detectors + the cv2 decoder), the semantic
# stage real above its runner boundary.

class FakeImage:
    shape = (100, 80, 3)


def fake_cv2():
    return types.SimpleNamespace(
        imread=lambda path: FakeImage(),
        cvtColor=lambda image, code: image, COLOR_BGR2RGB=4)


def landmarks():
    lm = [(0.5, 0.5, 0.0)] * 33
    coords = {0: (0.5, 0.1), 2: (0.48, 0.1), 5: (0.52, 0.1),
              11: (0.4, 0.3), 12: (0.6, 0.3), 13: (0.35, 0.5),
              14: (0.65, 0.5), 15: (0.3, 0.7), 16: (0.7, 0.7),
              23: (0.42, 0.55), 24: (0.58, 0.55), 25: (0.42, 0.8),
              26: (0.58, 0.8), 27: (0.42, 1.0), 28: (0.58, 1.0)}
    for idx, (x, y) in coords.items():
        lm[idx] = (x, y, 0.9)
    return lm


class FakeDetectors:
    def faces(self, image):
        return [{'bbox': (10.0, 10.0, 50.0, 50.0),
                 'confidence': 0.9, 'yaw': 5.0,
                 'embedding': [1.0, 0.0]}]

    def persons(self, image):
        return [((0.0, 0.0, 10.0, 10.0), 0.9)]

    def pose(self, image_rgb):
        return landmarks()

    def hands(self, image_rgb):
        return []


class AuditorIntegrationTests(EnvCleanTestCase):
    def audit(self, stage):
        with mock.patch.dict(sys.modules, {'cv2': fake_cv2()}):
            return auditor.audit_image(
                self.image, 'TestGirl', None, FakeDetectors(), 0.40,
                semantic_stage=stage)

    def test_semantic_section_merges_beside_geometry_verdict(self):
        stage = SemanticStage(
            runner=StubRunner('{"fork": "yes", "tail": "no"}'),
            checklists=CHECKLISTS)
        entry = self.audit(stage)
        self.assertIn(entry['verdict'], ('PASS', 'FLAG', 'FAIL'))
        self.assertEqual(entry['semantic']['status'], 'ok')
        self.assertEqual(entry['semantic']['mismatches'], ['tail'])
        self.assertEqual(entry['face_count'], 1)
        self.assertEqual(entry['person_count'], 1)

    def test_no_stage_keeps_the_pre_pr3_shape(self):
        entry = self.audit(None)
        self.assertNotIn('semantic', entry)

    def test_stage_failure_never_breaks_the_audit(self):
        stage = SemanticStage(
            runner=StubRunner(RuntimeError('vlm exploded')),
            checklists=CHECKLISTS)
        entry = self.audit(stage)
        self.assertEqual(entry['semantic']['status'], 'error')
        self.assertIn(entry['verdict'], ('PASS', 'FLAG', 'FAIL'))


class AutoAuditMergeTests(EnvCleanTestCase):
    def base_entry(self, **overrides):
        entry = {'file': 'shot.png', 'face_count': 1,
                 'identity_score': 0.83, 'person_count': 1,
                 'limbs': {'arms': 2, 'legs': 2},
                 'leg_torso_ratio': 1.6, 'hands': [],
                 'flags': [], 'verdict': 'FLAG'}
        entry.update(overrides)
        return entry

    def run_job(self, entry):
        def fake_runner(command, **kwargs):
            out = Path(command[command.index('--out') + 1])
            out.write_text(json.dumps({
                'tool': 'studio_auditor', 'version': 1,
                'character': 'TestGirl', 'threshold': 0.40,
                'references': 2,
                'summary': {'total': 1, 'PASS': 0, 'FLAG': 1,
                            'FAIL': 0},
                'entries': [entry]}), encoding='utf-8')
            return types.SimpleNamespace(returncode=0, stdout='',
                                         stderr='')
        row = {'id': 'job1', 'status': 'completed',
               'settings': {'character': 'TestGirl'}}
        folder = self.base / 'job'
        folder.mkdir()
        auto.audit_completed_image(row, self.image, folder=folder,
                                   root=self.base, runner=fake_runner)
        return row

    def test_semantic_section_rides_into_the_job_record(self):
        section = {'status': 'ok', 'model': MODEL_ID,
                   'answers': [{'key': 'fork', 'question': 'q?',
                                'answer': 'no'}],
                   'mismatches': ['fork']}
        row = self.run_job(self.base_entry(semantic=section))
        self.assertEqual(row['audit']['status'], 'ok')
        self.assertEqual(row['audit']['semantic'], section)

    def test_ledger_without_semantic_keeps_the_old_shape(self):
        row = self.run_job(self.base_entry())
        self.assertNotIn('semantic', row['audit'])


# --- Catalog: the audit row's shape and pins, against a canned HF
# manifest carrying the values verified from the repo's own listing
# (ggml-org/Qwen2.5-VL-3B-Instruct-GGUF @ 5037fcf1, 2026-12-24).

VLM_META = {'sha': '5037fcf163dd95d1e41d1974465f0898ed108ca2',
            'siblings': [
                {'rfilename': 'Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf',
                 'lfs': {'size': 1929901056,
                         'sha256': 'd02fe9b69ad8cadbbd228e387667af'
                                   '66612c44bed29ffc8eb1e7caf9ac'
                                   '486c12'}},
                {'rfilename':
                 'mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf',
                 'lfs': {'size': 844757728,
                         'sha256': '980c9b2f78c04e6cff93d277ada09e'
                                   '768394f112d75db3b4e9dea8a69f9f'
                                   'b904'}},
                {'rfilename': 'Qwen2.5-VL-3B-Instruct-Q8_0.gguf',
                 'lfs': {'size': 3285474304,
                         'sha256': 'fa8aeb3b6bf6152774e87d13e09892a'
                                   'a065f4e0c4abe90806cd8ab18ff72d9fe'}},
                {'rfilename': 'Qwen2.5-VL-3B-Instruct-f16.gguf',
                 'lfs': {'size': 6178315264,
                         'sha256': '3704f8f2c56c8f6bbb1c079215a239a'
                                   '381542a3afc058cce89d9d63ba6003665'}},
                {'rfilename': 'README.md', 'size': 163,
                 'blobId': 'a' * 40}]}


class FakeHF:
    def __init__(self, meta):
        self.meta = meta

    def open(self, url, timeout=30):
        return io.BytesIO(json.dumps(self.meta).encode())


class CatalogTests(unittest.TestCase):
    def test_plan_is_exactly_the_pinned_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Models(Path(tmp), opener=FakeHF(VLM_META))
            plan = models.plan(MODEL_ID)
        self.assertEqual(plan['revision'],
                         '5037fcf163dd95d1e41d1974465f0898ed108ca2')
        self.assertEqual([f['file'] for f in plan['files']],
                         ['Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf',
                          'mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf'])
        self.assertEqual(plan['bytes'], 1929901056 + 844757728)
        self.assertEqual(
            plan['files'][0]['sha256'],
            'd02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7'
            'caf9ac486c12')
        self.assertEqual(
            plan['files'][1]['sha256'],
            '980c9b2f78c04e6cff93d277ada09e768394f112d75db3b4e9d'
            'ea8a69f9fb904')

    def test_registry_marks_an_audit_only_cpu_model(self):
        reg = registry_entry(MODEL_ID)
        self.assertEqual(reg['kind'], 'vision')
        self.assertEqual(reg['role'], 'audit')
        self.assertEqual(reg['gpu_mib'], 0)
        self.assertEqual(reg['vram_mib'], 0)
        self.assertEqual(reg['loader']['offload'], 'cpu-only')
        self.assertFalse(CATALOG[MODEL_ID].get('unsupported'))
        self.assertNotIn(CATALOG[MODEL_ID]['engine'], DEFAULTS)
        self.assertNotIn(MODEL_ID, DEFAULTS.values())
        with tempfile.TemporaryDirectory() as tmp:
            models = Models(Path(tmp))
            with self.assertRaisesRegex(ValueError, 'audit-stage'):
                models.select(MODEL_ID)

    def test_swap_protocol_refuses_the_audit_model(self):
        self.assertNotIn(CATALOG[MODEL_ID]['adapter'],
                         default_adapters())
        residency = ModelResidency(probe=lambda: 1 << 20)
        with self.assertRaises(SwapError):
            residency.ensure(MODEL_ID, registry_entry(MODEL_ID))
        self.assertIsNone(residency.resident)


if __name__ == '__main__':
    unittest.main()
