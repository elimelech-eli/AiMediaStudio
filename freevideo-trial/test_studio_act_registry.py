"""Act registry tests (PR #141).

An act is a named, ordered LoRA set held as DATA in
acts.json beside the LoRA catalog: a segment job
names its act, the queue expands it into the very
stack PR #140's resolver verifies, and the segment's
record names the act and every LoRA that dispatched
-- per segment by construction, since segments are
separate jobs. An explicit LoRA surface (the list,
or the singular) wins over the act and the act then
stamps nothing; an unknown act, a broken registry,
or a malformed registry entry refuses BY NAME at
dispatch and starts nothing.

The harness mirrors test_studio_video_loras.py's:
a real JobQueue over a hand-written catalog, a fake
studio capturing starts, prepare() called directly
for the record stamp.
"""
import hashlib
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import studio
import studio_training as tr
from studio_queue import JobQueue
from studio_workspaces import WorkspaceStore


class RegistryDataTests(unittest.TestCase):
    """The registry as data: read, resolve, and the
    stated failures that keep a broken registry from
    masquerading as an empty one."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, text):
        (self.root / 'acts.json').write_text(text, encoding='utf-8')

    def test_missing_file_is_an_empty_registry(self):
        self.assertEqual(tr.act_registry(self.root), {})
        with self.assertRaisesRegex(ValueError, 'none yet'):
            tr.resolve_act(self.root, 'doggy')

    def test_resolve_returns_the_ordered_entries(self):
        self.write(json.dumps(
            {'doggy': [{'id': 'doggy-h3', 'scale': 0.8},
                       {'id': 'hmnsfw-v4-h3', 'scale': 0.7}]}))
        self.assertEqual(tr.resolve_act(self.root, 'doggy'),
                         [{'id': 'doggy-h3', 'scale': 0.8},
                          {'id': 'hmnsfw-v4-h3', 'scale': 0.7}])

    def test_unknown_act_names_itself_and_the_registry(self):
        self.write(json.dumps({'doggy': [], 'blowjob': []}))
        with self.assertRaisesRegex(ValueError, 'unknown act'):
            tr.resolve_act(self.root, 'cowgirl')
        try:
            tr.resolve_act(self.root, 'cowgirl')
        except ValueError as exc:
            self.assertIn('cowgirl', str(exc))
            self.assertIn('doggy', str(exc))

    def test_broken_registry_refuses_as_broken_not_unknown(self):
        self.write('{not json')
        with self.assertRaisesRegex(ValueError, 'could not be read'):
            tr.resolve_act(self.root, 'doggy')
        self.write(json.dumps(['doggy']))
        with self.assertRaisesRegex(ValueError, 'must be a JSON object'):
            tr.act_registry(self.root)


class ActQueueTests(unittest.TestCase):
    """Dispatch: the expansion, the precedence, and
    every named refusal, through the real queue."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name) / 'root')
        self.w = self.store.create('Act registry test')['id']
        self.starts = []
        fake_studio = SimpleNamespace(
            chat=SimpleNamespace(stop=lambda: None),
            start=lambda settings: self.starts.append(settings),
            start_image=lambda settings: None,
            voice=SimpleNamespace(start=lambda settings: None),
            cancel=lambda: None, cancel_image=lambda: None,
            image_service=None)
        hub = SimpleNamespace(store=self.store, gate=threading.RLock(),
                              reserved=False, instances={},
                              busy=lambda **kw: False,
                              studio=lambda w: fake_studio)
        self.queue = JobQueue(hub)
        self.queue.available_gpu = lambda row: True
        self.queue.residency = SimpleNamespace(ensure=lambda *a: None)
        root = self.queue.training.root
        root.mkdir(parents=True, exist_ok=True)
        entries = []
        for lora_id, body in (('hmnsfw-v4-h3', b'h3-lora-bytes'),
                              ('doggy-h3', b'doggy-lora-bytes'),
                              ('audio-h3', b'audio-lora-bytes')):
            path = Path(self.temp.name) / (lora_id + '.safetensors')
            path.write_bytes(body)
            entries.append({'id': lora_id, 'name': lora_id,
                            'path': str(path), 'bytes': len(body),
                            'sha256': hashlib.sha256(body).hexdigest(),
                            'source': 'external', 'arch': 'minimax_h3'})
        (root / 'catalog.json').write_text(json.dumps(entries),
                                           encoding='utf-8')
        self.acts_path = root / 'acts.json'
        self.write_acts({
            'doggy': [{'id': 'doggy-h3', 'scale': 0.8},
                      {'id': 'hmnsfw-v4-h3', 'scale': 0.7}],
            'solo-audio': [{'id': 'audio-h3'}]})

    def write_acts(self, data):
        self.acts_path.write_text(json.dumps(data), encoding='utf-8')

    def dispatch(self, settings, engine='video'):
        settings = dict(settings); settings.setdefault('owner', 'user')
        row = self.queue.enqueue(self.w, engine, settings)
        self.queue.tick()
        return next(j for j in self.queue.doc['jobs'] if j['id'] == row['id'])

    def test_act_expands_through_the_stack_machinery(self):
        row = self.dispatch(dict(prompt='a clip', seed=1, act='doggy'))
        self.assertEqual(row['status'], 'running')
        self.assertEqual(len(self.starts), 1)
        settings = self.starts[0]
        self.assertEqual(settings['_act'], 'doggy')
        self.assertEqual([s['id'] for s in settings['_loras']],
                         ['doggy-h3', 'hmnsfw-v4-h3'])
        self.assertEqual([s['scale'] for s in settings['_loras']],
                         [0.8, 0.7])
        self.assertEqual(settings['loras'], [
            {'id': 'doggy-h3', 'scale': 0.8},
            {'id': 'hmnsfw-v4-h3', 'scale': 0.7}])

    def test_explicit_list_wins_over_the_act(self):
        row = self.dispatch(dict(
            prompt='a clip', seed=1, act='doggy',
            loras=[{'id': 'audio-h3', 'scale': 0.9}]))
        self.assertEqual(row['status'], 'running')
        settings = self.starts[0]
        self.assertEqual([s['id'] for s in settings['_loras']],
                         ['audio-h3'])
        self.assertNotIn('_act', settings)

    def test_singular_wins_over_the_act(self):
        row = self.dispatch(dict(
            prompt='a clip', seed=1, act='doggy', lora='hmnsfw-v4-h3'))
        self.assertEqual(row['status'], 'running')
        settings = self.starts[0]
        self.assertIn('_lora_path', settings)
        self.assertNotIn('_loras', settings)
        self.assertNotIn('_act', settings)

    def test_unknown_act_refuses_by_name(self):
        row = self.dispatch(dict(prompt='a clip', seed=1, act='cowgirl'))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('Video act failed', row['message'])
        self.assertIn('cowgirl', row['message'])
        self.assertEqual(self.starts, [])

    def test_non_string_act_refuses_by_name(self):
        row = self.dispatch(dict(prompt='a clip', seed=1, act=7))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('must be an act name', row['message'])
        self.assertEqual(self.starts, [])

    def test_act_on_an_image_job_refuses_by_name(self):
        row = self.dispatch(dict(prompt='a portrait', seed=1, act='doggy'),
                            engine='image')
        self.assertEqual(row['status'], 'failed')
        self.assertIn('settings.act applies to video jobs',
                      row['message'])

    def test_act_naming_an_unknown_lora_refuses_downstream(self):
        self.write_acts({'ghost': [{'id': 'no-such-lora'}]})
        row = self.dispatch(dict(prompt='a clip', seed=1, act='ghost'))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('no-such-lora', row['message'])
        self.assertEqual(self.starts, [])

    def test_act_with_a_bad_scale_refuses_downstream(self):
        self.write_acts({'zero': [{'id': 'audio-h3', 'scale': 0}]})
        row = self.dispatch(dict(prompt='a clip', seed=1, act='zero'))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('audio-h3', row['message'])
        self.assertEqual(self.starts, [])

    def test_empty_and_malformed_registry_entries_refuse(self):
        self.write_acts({'empty': [], 'weird': 'doggy-h3',
                         'baditem': [{'scale': 0.5}]})
        for act, needle in (('empty', 'names no LoRAs'),
                            ('weird', 'names no LoRAs'),
                            ('baditem', 'entry 1')):
            row = self.dispatch(dict(prompt='a clip', seed=1, act=act))
            self.assertEqual(row['status'], 'failed', act)
            self.assertIn(needle, row['message'], act)
        self.assertEqual(self.starts, [])

    def test_broken_registry_file_refuses_as_broken(self):
        self.acts_path.write_text('{not json', encoding='utf-8')
        row = self.dispatch(dict(prompt='a clip', seed=1, act='doggy'))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('could not be read', row['message'])
        self.assertEqual(self.starts, [])


class PrepareActStampTests(unittest.TestCase):
    """prepare(): the record names the act only when
    the queue's expansion stamped it."""

    def _prepare(self, options):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name) / 'job'
        _command, settings = studio.prepare(
            dict(prompt='a clip', seed=7, **options), folder)
        return settings

    def test_expanded_act_stamps_the_record(self):
        settings = self._prepare(dict(
            _act='doggy',
            loras=[{'id': 'doggy-h3', 'scale': 0.8}],
            _loras=[{'id': 'doggy-h3', 'path': 'D:/loras/D.safetensors',
                     'sha256': 'ab' * 32, 'scale': 0.8}]))
        self.assertEqual(settings['act'], 'doggy')
        self.assertEqual(settings['loras'],
                         [{'id': 'doggy-h3', 'scale': 0.8}])

    def test_no_act_stamp_is_byte_quiet(self):
        settings = self._prepare(dict())
        self.assertIsNone(settings['act'])


if __name__ == '__main__':
    unittest.main()
