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
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import studio
from studio_model_swap import SwapError, WanAbortError, WanAdapter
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
                ('lusty-5b', 'wan22_ti2v_5b', b'wan-lora-bytes'),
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

    def test_wan_lora_resolves_and_stamps(self):
        # PR #118: a Wan-model job resolves under the Wan arch
        # and carries the same verified stamps the H3 route
        # carries -- the adapter consumes them per job.
        row = self.dispatch(dict(prompt='a clip', lora='lusty-5b',
                                 lora_scale=1.0, model_id=WAN_ID,
                                 seed=1))
        self.assertEqual(row['status'], 'running')
        self.assertEqual(len(self.starts), 1)
        settings = self.starts[0]
        entry = self.entries['lusty-5b']
        self.assertEqual(settings['_lora_path'], entry['path'])
        self.assertEqual(settings['_lora_sha256'], entry['sha256'])
        self.assertEqual(settings['lora_scale'], 1.0)

    def test_wan_job_refuses_h3_lora_by_name(self):
        row = self.dispatch(dict(prompt='a clip', lora='hmnsfw-v4-h3',
                                 model_id=WAN_ID, seed=1))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('minimax_h3', row['message'])
        self.assertIn('wan22_ti2v_5b', row['message'])
        self.assertEqual(self.starts, [])

    def test_h3_job_refuses_wan_lora_by_name(self):
        row = self.dispatch(dict(prompt='a clip', lora='lusty-5b',
                                 seed=1))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('wan22_ti2v_5b', row['message'])
        self.assertIn('minimax_h3', row['message'])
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

    def test_stack_on_video_resolves_since_pr140(self):
        # PR #140 superseded this pin: the stack surface
        # opened on the H3 video route (the movement LoRA
        # and an audio LoRA on one job). The refusal
        # vocabulary and the stack's full discipline live
        # in test_studio_video_loras.py; this pin records
        # the seam where the old refusal stood.
        row = self.dispatch(dict(
            prompt='a clip', seed=1,
            loras=[{'id': 'hmnsfw-v4-h3', 'scale': 0.7}]))
        self.assertEqual(row['status'], 'running')
        self.assertEqual(len(self.starts), 1)
        self.assertEqual(self.starts[0]['_loras'][0]['id'],
                         'hmnsfw-v4-h3')

    def test_image_route_untouched_by_h3_entry(self):
        # The mirror: an H3-arch LoRA named on an image job still
        # dies at the image resolver's own arch guard.
        row = self.dispatch(dict(prompt='a portrait', lora='hmnsfw-v4-h3',
                                 seed=1), engine='image')
        self.assertEqual(row['status'], 'failed')
        self.assertIn('minimax_h3', row['message'])


class FakeLoraParam:
    """A torch-parameter stand-in for the dtype tests:
    dtype reads through .data the way a real tensor's does,
    and .to() returns a new param of the target dtype."""

    def __init__(self, dtype):
        self._dtype = dtype

    @property
    def dtype(self):
        return self._dtype

    @property
    def data(self):
        return self

    @data.setter
    def data(self, value):
        self._dtype = value._dtype

    def to(self, dtype):
        return FakeLoraParam(dtype)


class FakeTransformer:
    def __init__(self, params):
        self._params = params

    def named_parameters(self):
        return iter(self._params)


class RecordingLoraPipe:
    """A fake diffusers pipeline for the Wan adapter tests:
    records the LoRA surface calls in order, returns one
    frame list, and can be told to fail at load or mid-call."""

    def __init__(self, fail_load=False, fail_call=None):
        self.calls = []
        self.fail_load = fail_load
        self.fail_call = fail_call
        self.transformer = None

    def load_lora_weights(self, path, adapter_name=None):
        self.calls.append(('load', path, adapter_name))
        if self.fail_load:
            raise ValueError('unexpected LoRA keys')

    def set_adapters(self, names, adapter_weights=None):
        self.calls.append(('set', list(names),
                           list(adapter_weights or [])))

    def unload_lora_weights(self):
        self.calls.append(('unload',))

    def __call__(self, **kwargs):
        self.calls.append(('call',))
        if self.fail_call is not None:
            raise self.fail_call
        return SimpleNamespace(frames=[['frame']])


class WanAdapterLoraTests(unittest.TestCase):
    """PR #118, adapter side: a job's LoRA loads onto the
    RESIDENT pipe for one generation and comes off in the
    finally on every terminal path -- Kavya's watch-point 1,
    pinned path by path, because a leaked adapter would
    silently contaminate the next job on the shared pipe."""

    def _adapter(self, pipe):
        adapter = WanAdapter()
        adapter.pipe = pipe
        adapter.loaded = 'video-wan22-ti2v-5b'
        adapter.pipeline_class = 'WanPipeline'
        return adapter

    def test_loads_scales_generates_unloads_in_order(self):
        pipe = RecordingLoraPipe()
        adapter = self._adapter(pipe)
        frames = adapter.generate_segment(
            'a clip', lora_path='/loras/lusty.safetensors',
            lora_scale=0.7)
        self.assertEqual(frames, ['frame'])
        self.assertEqual(
            pipe.calls,
            [('load', '/loras/lusty.safetensors', 'job_lora'),
             ('set', ['job_lora'], [0.7]),
             ('call',),
             ('unload',)])

    def test_generation_failure_still_unloads(self):
        pipe = RecordingLoraPipe(
            fail_call=RuntimeError('native death mid-segment'))
        adapter = self._adapter(pipe)
        with self.assertRaises(RuntimeError):
            adapter.generate_segment(
                'a clip', lora_path='/loras/lusty.safetensors')
        self.assertEqual(pipe.calls[-1], ('unload',))

    def test_abort_still_unloads(self):
        pipe = RecordingLoraPipe(
            fail_call=WanAbortError('cooperative cancel'))
        adapter = self._adapter(pipe)
        with self.assertRaises(WanAbortError):
            adapter.generate_segment(
                'a clip', lora_path='/loras/lusty.safetensors')
        self.assertEqual(pipe.calls[-1], ('unload',))

    def test_load_failure_refuses_named_and_cleans_up(self):
        pipe = RecordingLoraPipe(fail_load=True)
        adapter = self._adapter(pipe)
        with self.assertRaises(SwapError) as caught:
            adapter.generate_segment(
                'a clip', lora_path='/loras/dream.safetensors')
        self.assertIn('failed to load', str(caught.exception))
        self.assertIn('dream.safetensors', str(caught.exception))
        kinds = [c[0] for c in pipe.calls]
        self.assertNotIn('call', kinds)
        # The half-load cleanup ran before the refusal.
        self.assertIn('unload', kinds)

    def test_scale_is_per_job_never_inherited(self):
        pipe = RecordingLoraPipe()
        adapter = self._adapter(pipe)
        adapter.generate_segment('one', lora_path='/l.safetensors',
                                 lora_scale=0.5)
        adapter.generate_segment('two', lora_path='/l.safetensors',
                                 lora_scale=1.5)
        sets = [c for c in pipe.calls if c[0] == 'set']
        self.assertEqual([s[2] for s in sets], [[0.5], [1.5]])
        unloads = [c for c in pipe.calls if c[0] == 'unload']
        self.assertEqual(len(unloads), 2)

    def test_no_lora_no_lora_calls(self):
        pipe = RecordingLoraPipe()
        adapter = self._adapter(pipe)
        adapter.generate_segment('plain')
        self.assertEqual(pipe.calls, [('call',)])

    def _fp8_pipe(self):
        """A pipe whose transformer carries the canary's
        shape (PR #119): the fp8 storage casting swallowed
        the injected adapter weights, so the LoRA params sit
        at float8 beside fp8 base weights."""
        pipe = RecordingLoraPipe()
        self.params = {
            'blocks.0.attn1.lora_A.job_lora.weight':
                FakeLoraParam('float8_e4m3fn'),
            'blocks.0.attn1.lora_B.job_lora.weight':
                FakeLoraParam('float8_e4m3fn'),
            'blocks.0.attn2.lora_A.job_lora.weight':
                FakeLoraParam('BF16'),
            'blocks.0.attn1.to_q.weight':
                FakeLoraParam('float8_e4m3fn')}
        pipe.transformer = FakeTransformer(
            list(self.params.items()))
        return pipe

    def test_lora_weights_cast_to_bf16_base_untouched(self):
        pipe = self._fp8_pipe()
        adapter = self._adapter(pipe)
        with mock.patch.dict(
                sys.modules,
                {'torch': SimpleNamespace(bfloat16='BF16')}):
            adapter.generate_segment(
                'a clip', lora_path='/loras/lusty.safetensors')
        # Every adapter weight works in bf16 after the load...
        self.assertEqual(
            self.params['blocks.0.attn1.lora_A.job_lora.weight']
            .dtype, 'BF16')
        self.assertEqual(
            self.params['blocks.0.attn1.lora_B.job_lora.weight']
            .dtype, 'BF16')
        # ...and the base model's fp8 storage is NOT the
        # target: it stays exactly as the casting left it.
        self.assertEqual(
            self.params['blocks.0.attn1.to_q.weight'].dtype,
            'float8_e4m3fn')
        self.assertEqual(pipe.calls[-1], ('unload',))

    def test_cast_count_names_only_the_fp8_adapter_weights(self):
        pipe = self._fp8_pipe()
        adapter = self._adapter(pipe)
        with mock.patch.dict(
                sys.modules,
                {'torch': SimpleNamespace(bfloat16='BF16')}):
            cast = adapter._lora_params_to_bf16()
        self.assertEqual(cast, 2)


if __name__ == '__main__':
    unittest.main()
