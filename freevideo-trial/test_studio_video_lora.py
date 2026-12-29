"""Video-route LoRA tests (H3 first).

Origin: job 9e091eaba3694c1db3392c63cbf92e8d (2026-12-29) died
before generation with "settings.lora applies to image jobs,
not 'video' jobs" -- the queue's LoRA resolvers were built
image-only, so a video job could not name a LoRA at all, while
the FreeVideo engine's own LoRA surface (media.json 'loras' ->
lora_cache preparation -> generation against the prepared
cache) sat complete and unreachable from the Studio.

This PR wires the Studio side, with the image routes' discipline
carried over whole: the queue resolves a training-catalog id at
dispatch (arch checked, file SHA-verified against the catalog
pin), stamps the verified pair on the row, and prepare() writes
exactly that stamp into media.json. A payload can never mint
the stamp (enqueue strips it), and prepare() honors no LoRA
without it.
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


class PrepareLoraTests(unittest.TestCase):
    """prepare(): the queue-stamped LoRA rides media.json, the
    --media flag follows it even on a text-only job, and the job
    record names the LoRA. Without the stamp, nothing rides."""

    def _prepare(self, options):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name) / 'job'
        command, settings = studio.prepare(
            dict(prompt='a clip', seed=7, **options), folder)
        media = json.loads((folder / 'media.json').read_text(encoding='utf-8'))
        return command, settings, media

    def test_stamped_lora_rides_media_and_record(self):
        command, settings, media = self._prepare(dict(
            lora='hmnsfw-v4-h3', lora_scale=0.7,
            _lora_path='D:/loras/HMNSFW_V4_diffusers.safetensors',
            _lora_sha256='ab' * 32))
        self.assertEqual(media['loras'], [
            {'path': 'D:/loras/HMNSFW_V4_diffusers.safetensors',
             'strength': 0.7}])
        self.assertIn('--media', command)
        self.assertEqual(settings['lora'], 'hmnsfw-v4-h3')
        self.assertEqual(settings['lora_scale'], 0.7)
        self.assertEqual(settings['lora_sha256'], 'ab' * 32)

    def test_media_flag_follows_lora_on_text_only_job(self):
        # No image, no video, no identity: pre-PR the --media flag
        # (and with it any media.json content) never reached the
        # engine for a t2va job. The LoRA must not drop with it.
        command, settings, media = self._prepare(dict(
            lora='hmnsfw-v4-h3',
            _lora_path='D:/loras/x.safetensors', _lora_sha256='cd' * 32))
        self.assertIn('--media', command)
        self.assertEqual(media['loras'][0]['strength'], 1.0)

    def test_unstamped_lora_id_rides_nothing(self):
        # An id with no queue stamp (a start() that bypassed the
        # queue's resolution) names no LoRA: an unverified path is
        # never honored, and no path was even offered here.
        command, settings, media = self._prepare(dict(lora='hmnsfw-v4-h3'))
        self.assertNotIn('loras', media)
        self.assertIsNone(settings['lora'])

    def test_no_lora_is_byte_quiet(self):
        command, settings, media = self._prepare(dict())
        self.assertNotIn('loras', media)
        self.assertIsNone(settings['lora'])
        self.assertIsNone(settings['lora_scale'])
        self.assertIsNone(settings['lora_sha256'])


WAN_ID = 'video-wan22-ti2v-5b'


class VideoQueueLoraTests(unittest.TestCase):
    """Dispatch: a video job's settings.lora resolves through the
    training catalog under the H3 arch, verified and stamped, or
    the job fails clean with the reason -- the image routes'
    discipline on the video route, and the image routes
    themselves untouched."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name) / 'root')
        self.w = self.store.create('Video LoRA dispatch test')['id']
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
        # Residency is the swap layer's own concern (the WanVideoCase
        # posture): LoRA resolution runs before it in _ensure_model,
        # and these pins judge the resolution, not the swap.
        self.queue.residency = SimpleNamespace(ensure=lambda *a: None)
        root = self.queue.training.root
        root.mkdir(parents=True, exist_ok=True)
        entries = []
        for lora_id, arch, body in (
                ('hmnsfw-v4-h3', 'minimax_h3', b'h3-lora-bytes'),
                ('nyxie-qwen-500', 'qwen_image_2', b'qwen-lora-bytes'),
                ('mystery-lora', None, b'noarch-lora-bytes')):
            path = Path(self.temp.name) / (lora_id + '.safetensors')
            path.write_bytes(body)
            entry = {'id': lora_id, 'name': lora_id, 'path': str(path),
                     'bytes': len(body),
                     'sha256': hashlib.sha256(body).hexdigest(),
                     'source': 'external'}
            if arch is not None:
                entry['arch'] = arch
            entries.append(entry)
        (root / 'catalog.json').write_text(json.dumps(entries),
                                           encoding='utf-8')
        self.entries = {e['id']: e for e in entries}

    def dispatch(self, settings, engine='video'):
        settings = dict(settings); settings.setdefault('owner', 'user')
        row = self.queue.enqueue(self.w, engine, settings)
        self.queue.tick()
        return next(j for j in self.queue.doc['jobs'] if j['id'] == row['id'])

    def test_h3_lora_resolves_and_stamps(self):
        row = self.dispatch(dict(prompt='a clip', lora='hmnsfw-v4-h3',
                                 lora_scale=0.7, seed=1))
        self.assertEqual(row['status'], 'running')
        self.assertEqual(len(self.starts), 1)
        settings = self.starts[0]
        entry = self.entries['hmnsfw-v4-h3']
        self.assertEqual(settings['_lora_path'], entry['path'])
        self.assertEqual(settings['_lora_sha256'], entry['sha256'])
        self.assertEqual(settings['lora_scale'], 0.7)

    def _rewrite_catalog(self, lora_id, **changes):
        entries = [dict(e) for e in self.entries.values()]
        for entry in entries:
            if entry['id'] == lora_id:
                entry.update(changes)
        root = self.queue.training.root
        (root / 'catalog.json').write_text(json.dumps(entries),
                                           encoding='utf-8')

    def test_uppercase_pinned_hash_resolves(self):
        # Eli's ruling (2026-12-29, from Nyxie's first live fire):
        # a hand-written catalog row pasted from Get-FileHash
        # carries the pin in UPPERCASE. A hex digest is the same
        # bytes in either case -- the row resolves.
        entry = self.entries['hmnsfw-v4-h3']
        self._rewrite_catalog('hmnsfw-v4-h3',
                              sha256=entry['sha256'].upper())
        row = self.dispatch(dict(prompt='a clip', lora='hmnsfw-v4-h3',
                                 seed=1))
        self.assertEqual(row['status'], 'running')
        self.assertEqual(len(self.starts), 1)

    def test_wrong_hash_still_refuses_by_name(self):
        # The normalization forgives case, never content: a pin
        # naming DIFFERENT bytes refuses exactly as before.
        wrong = hashlib.sha256(b'not-the-lora').hexdigest().upper()
        self._rewrite_catalog('hmnsfw-v4-h3', sha256=wrong)
        row = self.dispatch(dict(prompt='a clip', lora='hmnsfw-v4-h3',
                                 seed=1))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('failed SHA-256 verification', row['message'])
        self.assertEqual(self.starts, [])

    def test_h3_lora_resolves_with_h3_model_id(self):
        row = self.dispatch(dict(prompt='a clip', lora='hmnsfw-v4-h3',
                                 model_id='video-h3', seed=1))
        self.assertEqual(row['status'], 'running')
        self.assertEqual(len(self.starts), 1)

    def test_wan_job_refuses_lora_by_name(self):
        row = self.dispatch(dict(prompt='a clip', lora='hmnsfw-v4-h3',
                                 model_id=WAN_ID, seed=1))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('Wan', row['message'])
        self.assertIn('refusing by name', row['message'])
        self.assertEqual(self.starts, [])

    def test_cross_arch_lora_refuses_by_name(self):
        row = self.dispatch(dict(prompt='a clip', lora='nyxie-qwen-500',
                                 seed=1))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('qwen_image_2', row['message'])
        self.assertIn('minimax_h3', row['message'])
        self.assertEqual(self.starts, [])

    def test_archless_entry_refuses_with_the_fix_named(self):
        row = self.dispatch(dict(prompt='a clip', lora='mystery-lora',
                                 seed=1))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('record "arch"', row['message'])
        self.assertEqual(self.starts, [])

    def test_unknown_id_refuses(self):
        row = self.dispatch(dict(prompt='a clip', lora='nope', seed=1))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('unknown training-catalog LoRA id', row['message'])

    def test_zero_and_overscale_refuse(self):
        for scale in (0, 2.5):
            row = self.dispatch(dict(prompt='a clip', lora='hmnsfw-v4-h3',
                                     lora_scale=scale, seed=1))
            self.assertEqual(row['status'], 'failed')
            self.assertIn('lora_scale', row['message'])
        self.assertEqual(self.starts, [])

    def test_stack_on_video_still_refuses(self):
        row = self.dispatch(dict(
            prompt='a clip', seed=1,
            loras=[{'id': 'hmnsfw-v4-h3', 'scale': 0.7}]))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('settings.loras applies to image jobs', row['message'])
        self.assertEqual(self.starts, [])

    def test_image_route_untouched_by_h3_entry(self):
        # The mirror: an H3-arch LoRA named on an image job still
        # dies at the image resolver's own arch guard.
        row = self.dispatch(dict(prompt='a portrait', lora='hmnsfw-v4-h3',
                                 seed=1), engine='image')
        self.assertEqual(row['status'], 'failed')
        self.assertIn('minimax_h3', row['message'])


if __name__ == '__main__':
    unittest.main()
