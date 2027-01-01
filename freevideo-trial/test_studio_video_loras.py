"""Video-route LoRA stack tests (PR #140).

The H3 route took ONE LoRA: the movement LoRA
(HMNSFW V4) and a dedicated audio LoRA could never
ride the same job. settings.loras -- the image
routes' stack surface since PR #103 -- now resolves
on video rows too, under the H3 arch, with the image
stack's discipline carried over whole: entries are
{id, scale}, composed in order, each catalog-resolved
and SHA-verified at dispatch, the verified specs
riding '_loras', and prepare() writing every spec
into media.json's 'loras'. The singular surface is
byte-unchanged. Bad entries refuse BY NAME at
dispatch and start nothing: a malformed entry, an
unknown id, a cross-arch id, an out-of-range scale,
a duplicate, both surfaces at once, a ninth entry,
and a Wan-model job (its adapter loads one LoRA per
job, so the stack names its refusal).

The harness mirrors test_studio_video_lora.py's:
a real JobQueue over a hand-written catalog, a fake
studio capturing starts, prepare() called directly
for the media surface.
"""
import hashlib
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import studio
from studio_queue import JobQueue
from studio_workspaces import WorkspaceStore

WAN_ID = 'video-wan22-ti2v-5b'


class PrepareStackTests(unittest.TestCase):
    """prepare(): the queue-stamped stack rides
    media.json whole, in order, and the job record
    names every LoRA dispatched."""

    def _prepare(self, options):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name) / 'job'
        command, settings = studio.prepare(
            dict(prompt='a clip', seed=7, **options), folder)
        media = json.loads((folder / 'media.json').read_text(encoding='utf-8'))
        return command, settings, media

    def test_stamped_stack_rides_media_and_record(self):
        command, settings, media = self._prepare(dict(
            loras=[{'id': 'hmnsfw-v4-h3', 'scale': 0.7},
                   {'id': 'audio-h3', 'scale': 0.9}],
            _loras=[{'id': 'hmnsfw-v4-h3',
                     'path': 'D:/loras/HMNSFW.safetensors',
                     'sha256': 'ab' * 32, 'scale': 0.7},
                    {'id': 'audio-h3',
                     'path': 'D:/loras/AUDIO.safetensors',
                     'sha256': 'cd' * 32, 'scale': 0.9}]))
        self.assertEqual(media['loras'], [
            {'path': 'D:/loras/HMNSFW.safetensors', 'strength': 0.7},
            {'path': 'D:/loras/AUDIO.safetensors', 'strength': 0.9}])
        self.assertIn('--media', command)
        self.assertEqual(settings['loras'], [
            {'id': 'hmnsfw-v4-h3', 'scale': 0.7},
            {'id': 'audio-h3', 'scale': 0.9}])
        self.assertIsNone(settings['lora'])
        self.assertIsNone(settings['lora_scale'])
        self.assertIsNone(settings['lora_sha256'])

    def test_unstamped_stack_rides_nothing(self):
        # A payload list with no queue stamp (a start()
        # that bypassed dispatch resolution) names no
        # LoRA: unverified paths are never honored, and
        # none were even offered here.
        command, settings, media = self._prepare(dict(
            loras=[{'id': 'hmnsfw-v4-h3', 'scale': 0.7}]))
        self.assertNotIn('loras', media)
        self.assertIsNone(settings['loras'])

    def test_no_stack_is_byte_quiet(self):
        command, settings, media = self._prepare(dict())
        self.assertNotIn('loras', media)
        self.assertIsNone(settings['loras'])


class VideoQueueStackTests(unittest.TestCase):
    """Dispatch: a video job's settings.loras resolves
    through the training catalog under the H3 arch,
    verified and stamped, or the job fails clean with
    the reason naming the entry and the fault."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name) / 'root')
        self.w = self.store.create('Video LoRA stack test')['id']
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
        for lora_id, arch, body in (
                ('hmnsfw-v4-h3', 'minimax_h3', b'h3-lora-bytes'),
                ('audio-h3', 'minimax_h3', b'audio-lora-bytes'),
                ('lusty-5b', 'wan22_ti2v_5b', b'wan-lora-bytes'),
                ('nyxie-qwen-500', 'qwen_image_2', b'qwen-lora-bytes')):
            path = Path(self.temp.name) / (lora_id + '.safetensors')
            path.write_bytes(body)
            entries.append({'id': lora_id, 'name': lora_id,
                            'path': str(path), 'bytes': len(body),
                            'sha256': hashlib.sha256(body).hexdigest(),
                            'source': 'external', 'arch': arch})
        (root / 'catalog.json').write_text(json.dumps(entries),
                                           encoding='utf-8')
        self.entries = {e['id']: e for e in entries}

    def dispatch(self, settings, engine='video'):
        settings = dict(settings); settings.setdefault('owner', 'user')
        row = self.queue.enqueue(self.w, engine, settings)
        self.queue.tick()
        return next(j for j in self.queue.doc['jobs'] if j['id'] == row['id'])

    def stack(self, **over):
        payload = dict(
            prompt='a clip', seed=1,
            loras=[{'id': 'hmnsfw-v4-h3', 'scale': 0.7},
                   {'id': 'audio-h3', 'scale': 0.9}])
        payload.update(over)
        return payload

    def test_stack_resolves_and_stamps_every_entry(self):
        row = self.dispatch(self.stack())
        self.assertEqual(row['status'], 'running')
        self.assertEqual(len(self.starts), 1)
        settings = self.starts[0]
        specs = settings['_loras']
        self.assertEqual([s['id'] for s in specs],
                         ['hmnsfw-v4-h3', 'audio-h3'])
        for spec in specs:
            entry = self.entries[spec['id']]
            self.assertEqual(spec['path'], entry['path'])
            self.assertEqual(spec['sha256'], entry['sha256'])
        self.assertEqual([s['scale'] for s in specs], [0.7, 0.9])
        self.assertEqual(settings['loras'], [
            {'id': 'hmnsfw-v4-h3', 'scale': 0.7},
            {'id': 'audio-h3', 'scale': 0.9}])

    def test_unknown_id_refuses_naming_it(self):
        row = self.dispatch(self.stack(
            loras=[{'id': 'hmnsfw-v4-h3'}, {'id': 'no-such-lora'}]))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('Video LoRA failed', row['message'])
        self.assertIn('no-such-lora', row['message'])
        self.assertEqual(self.starts, [])

    def test_cross_arch_entry_refuses(self):
        row = self.dispatch(self.stack(
            loras=[{'id': 'nyxie-qwen-500'}]))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('Video LoRA failed', row['message'])
        self.assertEqual(self.starts, [])

    def test_malformed_entry_refuses_naming_its_position(self):
        row = self.dispatch(self.stack(loras=['hmnsfw-v4-h3']))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('entry 1', row['message'])
        self.assertEqual(self.starts, [])

    def test_out_of_range_scales_refuse_naming_the_entry(self):
        for scale in (0, 2.5):
            row = self.dispatch(self.stack(
                loras=[{'id': 'audio-h3', 'scale': scale}]))
            self.assertEqual(row['status'], 'failed')
            self.assertIn('audio-h3', row['message'])
            self.assertIn('greater than 0 and at most 2', row['message'])
        self.assertEqual(self.starts, [])

    def test_both_surfaces_refuse(self):
        row = self.dispatch(self.stack(lora='hmnsfw-v4-h3'))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('never both', row['message'])
        self.assertEqual(self.starts, [])

    def test_duplicate_id_refuses(self):
        row = self.dispatch(self.stack(
            loras=[{'id': 'audio-h3'}, {'id': 'audio-h3', 'scale': 0.5}]))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('twice', row['message'])
        self.assertEqual(self.starts, [])

    def test_nine_entries_refuse_at_the_sanity_bound(self):
        row = self.dispatch(self.stack(
            loras=[{'id': 'audio-h3'}] * 9))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('one to eight', row['message'])
        self.assertEqual(self.starts, [])

    def test_wan_model_stack_refuses_by_name(self):
        row = self.dispatch(self.stack(model_id=WAN_ID))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('Wan-model job takes the singular', row['message'])
        self.assertEqual(self.starts, [])

    def test_default_scale_is_one(self):
        row = self.dispatch(self.stack(loras=[{'id': 'audio-h3'}]))
        self.assertEqual(row['status'], 'running')
        self.assertEqual(self.starts[0]['_loras'][0]['scale'], 1.0)
        self.assertEqual(self.starts[0]['loras'],
                         [{'id': 'audio-h3', 'scale': 1.0}])


if __name__ == '__main__':
    unittest.main()
