"""PR #81 tests: Qwen-side trained-LoRA wiring.

Origin (2026-12-25): Nyxie's Qwen LoRA-only solo flight (job
ac032be2, the bake-off's Qwen arm) generated WITHOUT the promoted
LoRA and nothing said so -- the Qwen route dropped settings.lora
at three silent layers while the SDXL route (PR #77) resolved,
verified and stamped its LoRA. The queue resolved a LoRA only
under an sdxl-diffusers model_id; start_image's Qwen branch built
its engine value without the LoRA and had no unresolved-LoRA
refusal; finish_image stamped no row['lora']. Underneath, the
engine's LoRA mechanism was already complete -- but its Service
validates loras ids against the IMAGE PACK catalog, so a
training-catalog LoRA needs a server-side internal channel, not a
payload key.

Design under test (mirrors PR #77's discipline, side by side):
the queue resolves settings.lora through the training catalog at
dispatch on BOTH routes (id -> promoted file + pinned SHA,
verified against the file's bytes; the Qwen scale contract is the
engine's own (0, 2]); start_image's Qwen branch refuses an
unresolved LoRA by name and mints the internal '_trained_lora'
entry from the resolved pair alone (a payload can never forge
it); the engine Service validates that internal entry's shape and
carries it on its own 'trained_lora' key; the worker resolves it
as an absolute path -- never against the pack directory -- and
composes it after the pack entries in the same generate() call,
so the LoRAAttachment wraps reference images too; finish_image
stamps row['lora'] = {id, scale} exactly as finish_sdxl_image
does; the resolved pair persists in the job settings, so a
checkpoint resume re-attaches it.

The arch guard (the one genuine addition): promote() records the
trainer arch that produced a LoRA (explicit argument, else the
producing job's config.yaml / job row, else the file's own
ai-toolkit header metadata -- only the verified mapping
ss_base_model_version 'qwen_image_2'), and resolution checks it
per route. A known mismatch refuses by name in both directions.
An entry whose arch no record evidences is LEGACY: the Qwen
route resolves it (every pre-guard catalog entry was promoted
from a Qwen run -- the only trainer that had shipped), the SDXL
route refuses it by name with the fix stated.

The dialect fixture is faithful to the real promoted file
(nyxieprime-500.safetensors, header read on the PC 2026-12-25):
384 keys in exactly 12 patterns -- diffusion_model.transformer_
blocks.N.{attn.to_q, attn.to_k, attn.to_v, attn.to_out.0,
img_mlp.gate_up, img_mlp.out}.lora_A/lora_B.weight, F16, rank 32,
no .alpha keys, metadata ss_base_model_version 'qwen_image_2'.
"""
import importlib.util
import io
import json
import struct
import sys
import tempfile
import threading
import time as _time
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).parent
IMAGE_GEN = HERE / 'FreeVideo/freevideo_engine/image_gen'

PNG_1PX = bytes.fromhex(
    '89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489'
    '0000000a49444154789c63000100000500010d0a2db40000000049454e44ae426082')


def _pil_absent():
    try:
        return importlib.util.find_spec('PIL') is None
    except (ImportError, ValueError):
        return True


if _pil_absent():
    # Same import-only stand-in as test_studio_image_stderr (PR #75):
    # importing the real studio pulls PIL in transitively; the bare
    # CI interpreter has none. The queue/studio paths exercised here
    # never call PIL; the real PIL is used whenever present.
    _pil = types.ModuleType('PIL')
    _pil.Image = types.ModuleType('PIL.Image')
    _pil.ImageOps = types.ModuleType('PIL.ImageOps')
    sys.modules.setdefault('PIL', _pil)
    sys.modules.setdefault('PIL.Image', _pil.Image)
    sys.modules.setdefault('PIL.ImageOps', _pil.ImageOps)

import studio  # noqa: E402
import studio_training as tr  # noqa: E402
from studio_queue import JobQueue  # noqa: E402
from workspace_store import WorkspaceStore  # noqa: E402


# ------------------------------------------------------- fixture builders

def _job_source(base, arch=None, name='ckpt_000000500.safetensors',
                body=b'trained-lora-bytes'):
    """A training-job-shaped checkpoint source: <job>/output/<file>,
    with the generated config.yaml beside it when arch is given."""
    folder = Path(base)
    out = folder / 'output'
    out.mkdir(parents=True, exist_ok=True)
    source = out / name
    source.write_bytes(body)
    if arch is not None:
        (folder / 'config.yaml').write_text(
            '        arch: %s\n' % arch, encoding='utf-8')
    return source


DIALECT_METADATA = {
    'format': 'pt',
    'ss_base_model_version': 'qwen_image_2',
    'ss_output_name': 'nyxieprime-qwen21',
    'training_info': json.dumps({'step': 79, 'epoch': 1}),
}

_DIALECT_SHAPES = {
    'attn.to_q': ((32, 4096), (4096, 32)),
    'attn.to_k': ((32, 4096), (4096, 32)),
    'attn.to_v': ((32, 4096), (4096, 32)),
    'attn.to_out.0': ((32, 4096), (4096, 32)),
    'img_mlp.gate_up': ((32, 12288), (24576, 32)),
    'img_mlp.out': ((32, 12288), (4096, 32)),
}


def _dialect_tensors(blocks=(0, 31)):
    tensors = {}
    for n in blocks:
        base = 'diffusion_model.transformer_blocks.%d' % n
        for module, (a_shape, b_shape) in _DIALECT_SHAPES.items():
            tensors['%s.%s.lora_A.weight' % (base, module)] = ('F16', a_shape)
            tensors['%s.%s.lora_B.weight' % (base, module)] = ('F16', b_shape)
    return tensors


def _write_safetensors(path, tensors, metadata=None):
    """A real safetensors file: JSON header + sparse zero payload
    (seek-past-end), so the full-size dialect shapes cost no disk."""
    header = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        count = 1
        for dim in shape:
            count *= dim
        size = count * 2  # F16
        header[name] = {'dtype': dtype, 'shape': list(shape),
                        'data_offsets': [offset, offset + size]}
        offset += size
    if metadata is not None:
        header['__metadata__'] = metadata
    raw = json.dumps(header).encode('utf-8')
    with open(path, 'wb') as handle:
        handle.write(struct.pack('<Q', len(raw)))
        handle.write(raw)
        if offset:
            handle.seek(8 + len(raw) + offset - 1)
            handle.write(b'\0')
    return path


# ------------------------------------------------------- catalog arch guard

class CatalogArchTests(unittest.TestCase):
    """promote() records the producing arch; resolve_catalog_lora
    checks it per route; the legacy rule is stated, never silent."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / 'lora-training'

    def _strip_recorded_arch(self, lora_id):
        rows = json.loads((self.root / 'catalog.json')
                          .read_text(encoding='utf-8'))
        for row in rows:
            if row['id'] == lora_id:
                row.pop('arch', None)
        (self.root / 'catalog.json').write_text(
            json.dumps(rows), encoding='utf-8')

    def test_promote_records_arch_from_job_config(self):
        qwen = _job_source(self.base / 'job-q', arch='qwen_image_2')
        entry = tr.promote(self.root, str(qwen), 'qwen-one')
        self.assertEqual(entry['arch'], 'qwen_image_2')
        sdxl = _job_source(self.base / 'job-s', arch='sdxl')
        entry = tr.promote(self.root, str(sdxl), 'sdxl-one')
        self.assertEqual(entry['arch'], 'sdxl')

    def test_promote_explicit_arch_wins_and_is_validated(self):
        source = _job_source(self.base / 'job-q', arch='qwen_image_2')
        entry = tr.promote(self.root, str(source), 'named', arch='sdxl')
        self.assertEqual(entry['arch'], 'sdxl')
        with self.assertRaises(ValueError):
            tr.promote(self.root, str(source), 'other', arch='bogus')

    def test_promote_without_any_record_records_none(self):
        source = _job_source(self.base / 'job-bare')
        entry = tr.promote(self.root, str(source), 'bare-one')
        self.assertIn('arch', entry)
        self.assertIsNone(entry['arch'])

    def test_resolve_arch_match_and_mismatch_both_directions(self):
        qwen = _job_source(self.base / 'job-q', arch='qwen_image_2')
        tr.promote(self.root, str(qwen), 'qwen-one')
        sdxl = _job_source(self.base / 'job-s', arch='sdxl')
        tr.promote(self.root, str(sdxl), 'sdxl-one')
        self.assertEqual(
            tr.resolve_catalog_lora(self.root, 'qwen-one',
                                    arch='qwen_image_2')['id'], 'qwen-one')
        self.assertEqual(
            tr.resolve_catalog_lora(self.root, 'sdxl-one',
                                    arch='sdxl')['id'], 'sdxl-one')
        with self.assertRaises(ValueError) as caught:
            tr.resolve_catalog_lora(self.root, 'qwen-one', arch='sdxl')
        self.assertIn("'qwen_image_2'", str(caught.exception))
        self.assertIn("'sdxl'", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            tr.resolve_catalog_lora(self.root, 'sdxl-one',
                                    arch='qwen_image_2')
        self.assertIn("'sdxl'", str(caught.exception))
        self.assertIn("'qwen_image_2'", str(caught.exception))

    def test_resolve_without_arch_is_the_pre81_behavior(self):
        qwen = _job_source(self.base / 'job-q', arch='qwen_image_2')
        tr.promote(self.root, str(qwen), 'qwen-one')
        self.assertEqual(
            tr.resolve_catalog_lora(self.root, 'qwen-one')['id'], 'qwen-one')

    def test_legacy_unknown_arch_qwen_resolves_sdxl_refuses(self):
        """The disclosed legacy rule: an entry no record evidences
        (bare source, plain-bytes file) resolves on the Qwen route
        and refuses BY NAME on the SDXL route, with the fix stated."""
        source = _job_source(self.base / 'job-bare')
        tr.promote(self.root, str(source), 'legacy-one')
        got = tr.resolve_catalog_lora(self.root, 'legacy-one',
                                      arch='qwen_image_2')
        self.assertEqual(got['id'], 'legacy-one')
        with self.assertRaises(ValueError) as caught:
            tr.resolve_catalog_lora(self.root, 'legacy-one', arch='sdxl')
        self.assertIn('records no architecture', str(caught.exception))
        self.assertIn('re-promote', str(caught.exception))

    def test_legacy_entry_infers_arch_from_source_records(self):
        """A pre-#81 catalog row (no arch key) whose producing job
        folder survives: inference names the arch, so the entry is
        a KNOWN quantity on both routes -- not legacy at all."""
        source = _job_source(self.base / 'job-q', arch='qwen_image_2')
        tr.promote(self.root, str(source), 'old-qwen')
        self._strip_recorded_arch('old-qwen')
        got = tr.resolve_catalog_lora(self.root, 'old-qwen',
                                      arch='qwen_image_2')
        self.assertEqual(got['id'], 'old-qwen')
        with self.assertRaises(ValueError) as caught:
            tr.resolve_catalog_lora(self.root, 'old-qwen', arch='sdxl')
        self.assertIn('was trained for arch', str(caught.exception))

    def test_arch_infers_from_the_files_own_metadata(self):
        """The promoted nyxieprime-500 case: the file itself carries
        ss_base_model_version 'qwen_image_2'. promote() records it
        from the header even with no job records, and a stripped
        catalog row still infers it from the catalog copy's header."""
        folder = self.base / 'job-bare'
        out = folder / 'output'
        out.mkdir(parents=True)
        source = _write_safetensors(
            out / 'nyxieprime-qwen_000000500.safetensors',
            _dialect_tensors(blocks=(0,)), DIALECT_METADATA)
        entry = tr.promote(self.root, str(source), 'nyxieprime-500')
        self.assertEqual(entry['arch'], 'qwen_image_2')
        self._strip_recorded_arch('nyxieprime-500')
        got = tr.resolve_catalog_lora(self.root, 'nyxieprime-500',
                                      arch='qwen_image_2')
        self.assertEqual(got['id'], 'nyxieprime-500')
        with self.assertRaises(ValueError) as caught:
            tr.resolve_catalog_lora(self.root, 'nyxieprime-500', arch='sdxl')
        self.assertIn('was trained for arch', str(caught.exception))


# ------------------------------------------------------- queue + studio hop

class FakeImageService:
    """Recording stand-in at the engine boundary: start() captures
    the exact value start_image built; status() completes at once
    with a result file already sitting in the workspace uploads."""

    def __init__(self, folder):
        self.calls = []
        result = Path(folder) / 'uploads' / 'freevideo-image' / 'result.png'
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_bytes(PNG_1PX)

    def start(self, action, value, checkpoint_directory=None):
        self.calls.append(json.loads(json.dumps(value)))
        return {'job': 'fake-job-%d' % len(self.calls)}

    def status(self, key):
        return {'phase': 'complete', 'file': 'freevideo-image/result.png'}

    def busy(self):
        return False

    def cancel(self, key):
        pass

    def stop_for_generation(self):
        pass


def _engine_stub_modules():
    """start_image imports the engine Service + validate_refine at
    call time; the real package __init__ must not execute in test
    posture (the real engine is covered by EngineBridgeTests)."""
    pkg = types.ModuleType('freevideo_engine')
    pkg.__path__ = []
    gen = types.ModuleType('freevideo_engine.image_gen')
    gen.__path__ = []
    service = types.ModuleType('freevideo_engine.image_gen.service')
    service.Service = type('Service', (), {})
    chroma = types.ModuleType('freevideo_engine.image_gen.chroma_refine')
    chroma.validate_refine = lambda value: value
    pkg.image_gen = gen
    gen.service = service
    gen.chroma_refine = chroma
    return {'freevideo_engine': pkg,
            'freevideo_engine.image_gen': gen,
            'freevideo_engine.image_gen.service': service,
            'freevideo_engine.image_gen.chroma_refine': chroma}


class QwenQueueLoraTests(unittest.TestCase):
    """The full hop, mirroring SdxlLoraHopTests' harness: real
    Studio + real JobQueue + real catalog, a recording fake at the
    engine Service boundary."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name) / 'root')
        self.w = self.store.create('Qwen LoRA hop test')['id']
        self.folder = self.store.folder(self.w)
        self.app = studio.Studio(self.folder)
        hub = types.SimpleNamespace(
            store=self.store, gate=threading.RLock(), reserved=False,
            instances={}, busy=lambda **kw: False)
        hub.studio = lambda w: self.app
        self.queue = JobQueue(hub)
        self.queue.available_gpu = lambda row: True
        self.service = FakeImageService(self.folder)
        self.app.image_service = self.service
        self.app.image_info = lambda: {'ready': True, 'model': 'qwen',
                                       'install': {}}
        root = self.queue.training.root
        qwen = _job_source(Path(self.store.root) / 'job-q',
                           arch='qwen_image_2',
                           name='nyxieprime-qwen_000000500.safetensors',
                           body=b'qwen-lora-bytes')
        self.qwen_entry = tr.promote(root, str(qwen), 'nyxie-qwen-500')
        sdxl = _job_source(Path(self.store.root) / 'job-s', arch='sdxl',
                           name='nyxieprime-sdxl_000000500.safetensors',
                           body=b'sdxl-lora-bytes')
        self.sdxl_entry = tr.promote(root, str(sdxl), 'nyxie-sdxl-500')
        # PR #95 (the shared teardown contract, studio_test_support):
        # a completed hop leaves the Studio's finish_auto_audit
        # thread writing into this tree; drain it before the
        # TemporaryDirectory is removed (this suite wore the
        # WinError 32 form of the flake in PR #94's CI).
        from studio_test_support import arm_studio_teardown
        arm_studio_teardown(self, lambda: self.app)

    def dispatch(self, settings, engine='image'):
        with mock.patch.dict(sys.modules, _engine_stub_modules()):
            row = self.queue.enqueue(self.w, engine, settings)
            self.queue.tick()
            deadline = _time.time() + 30
            while _time.time() < deadline:
                if self.queue_row(row)['status'] == 'failed':
                    break
                if not self.app.image_current:
                    try:
                        saved = self.saved_job(row)
                    except (OSError, ValueError):
                        saved = {}
                    if saved.get('status') in ('completed', 'failed'):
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

    def test_lora_job_resolves_reaches_engine_and_stamps(self):
        row = self.dispatch(dict(
            prompt='A portrait', lora='nyxie-qwen-500', lora_scale=0.8,
            seed=424242))
        self.assertEqual(len(self.service.calls), 1)
        value = self.service.calls[0]
        self.assertEqual(value['_trained_lora'], {
            'id': 'nyxie-qwen-500', 'path': self.qwen_entry['path'],
            'sha256': self.qwen_entry['sha256'], 'strength': 0.8})
        self.assertEqual(value['lora'], 'nyxie-qwen-500')
        saved = self.saved_job(row)
        self.assertEqual(saved['status'], 'completed')
        self.assertEqual(saved['lora'],
                         {'id': 'nyxie-qwen-500', 'scale': 0.8})
        self.assertEqual(saved['settings']['_lora_path'],
                         self.qwen_entry['path'])
        self.assertEqual(saved['settings']['_lora_sha256'],
                         self.qwen_entry['sha256'])
        self.assertEqual(saved['settings']['_trained_lora']['path'],
                         self.qwen_entry['path'])

    def test_default_scale_is_1(self):
        self.dispatch(dict(prompt='A portrait', lora='nyxie-qwen-500'))
        value = self.service.calls[0]
        self.assertEqual(value['_trained_lora']['strength'], 1.0)

    def test_unknown_id_fails_clean_before_generation(self):
        row = self.dispatch(dict(prompt='A portrait', lora='no-such'))
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('Qwen LoRA failed', failed['message'])
        self.assertIn('unknown training-catalog LoRA id', failed['message'])

    def test_sha_mismatch_fails_clean_before_generation(self):
        Path(self.qwen_entry['path']).write_bytes(b'tampered bytes')
        row = self.dispatch(dict(prompt='A portrait',
                                 lora='nyxie-qwen-500'))
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('Qwen LoRA failed', failed['message'])
        self.assertIn('SHA-256', failed['message'])

    def test_zero_scale_is_refused_by_name(self):
        row = self.dispatch(dict(prompt='A portrait',
                                 lora='nyxie-qwen-500', lora_scale=0))
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('greater than 0 and at most 2', failed['message'])

    def test_arch_mismatch_fails_clean_before_generation(self):
        row = self.dispatch(dict(prompt='A portrait',
                                 lora='nyxie-sdxl-500'))
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('Qwen LoRA failed', failed['message'])
        self.assertIn("was trained for arch 'sdxl'", failed['message'])

    def test_lora_on_a_non_image_engine_is_refused_by_name(self):
        row = self.dispatch(dict(text='Say something',
                                 lora='nyxie-qwen-500'), engine='voice')
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn("applies to image jobs, not 'voice' jobs",
                      failed['message'])

    def test_unresolved_lora_is_refused_in_start_image(self):
        """A settings.lora that reaches start_image without the
        queue's resolved pair fails by name -- never silently
        dropped the way the pre-#81 Qwen branch dropped it."""
        with self.assertRaises(ValueError) as caught:
            self.app.start_image(dict(prompt='A portrait',
                                      lora='nyxie-qwen-500'))
        self.assertIn('not resolved', str(caught.exception))
        self.assertEqual(self.service.calls, [])

    def test_payload_cannot_forge_the_trained_lora_channel(self):
        """A payload carrying its own '_trained_lora' (or a raw
        '_lora_path') mints nothing: start_image builds the engine
        entry from the queue-resolved pair alone, and a job naming
        no LoRA sends no trained entry at all."""
        self.dispatch(dict(
            prompt='A portrait', seed=7,
            _trained_lora={'id': 'forged', 'path': '/etc/passwd',
                           'sha256': 'f' * 64, 'strength': 1.0}))
        value = self.service.calls[0]
        self.assertNotIn('_trained_lora', value)
        self.assertNotIn('lora', value)

    def test_forged_pair_is_overwritten_by_the_queue_resolution(self):
        self.dispatch(dict(
            prompt='A portrait', lora='nyxie-qwen-500',
            _lora_path='/forged/elsewhere.safetensors',
            _lora_sha256='f' * 64))
        value = self.service.calls[0]
        self.assertEqual(value['_trained_lora']['path'],
                         self.qwen_entry['path'])
        self.assertEqual(value['_trained_lora']['sha256'],
                         self.qwen_entry['sha256'])

    def test_resume_reattaches_from_the_saved_settings(self):
        row = self.dispatch(dict(prompt='A portrait',
                                 lora='nyxie-qwen-500', lora_scale=0.9,
                                 seed=11))
        self.assertEqual(len(self.service.calls), 1)
        with mock.patch.dict(sys.modules, _engine_stub_modules()):
            self.app.start_image({'_queued_id': row['id'],
                                  '_resume': True})
            deadline = _time.time() + 30
            while self.app.image_current and _time.time() < deadline:
                _time.sleep(0.01)
        self.assertEqual(len(self.service.calls), 2)
        self.assertEqual(self.service.calls[1]['_trained_lora'],
                         self.service.calls[0]['_trained_lora'])

    def test_lora_composes_with_a_reference_image(self):
        """The identity-champion combination: LoRA + reference in
        one job -- the engine value carries both, so the worker's
        LoRAAttachment wraps the reference generation."""
        (self.folder / 'uploads' / 'ref.png').write_bytes(PNG_1PX)
        self.dispatch(dict(prompt='A portrait', lora='nyxie-qwen-500',
                           images=['ref.png'], seed=5))
        value = self.service.calls[0]
        self.assertEqual(value['images'], ['ref.png'])
        self.assertEqual(value['_trained_lora']['id'], 'nyxie-qwen-500')

    def test_loraless_job_keeps_the_pre81_engine_shape(self):
        row = self.dispatch(dict(prompt='A plain portrait', seed=3))
        value = self.service.calls[0]
        self.assertEqual(set(value), {'refine', 'prompt', 'width',
                                      'height', 'images', 'seed'})
        self.assertNotIn('lora', self.saved_job(row))


# ------------------------------------------------------- engine bridge

def _load_engine():
    """The REAL image_pack + chroma_refine + service + worker under
    a synthetic package (the test_image_pack_catalog pattern):
    image_pack's heavy siblings stubbed, everything else genuine."""
    pkg_name = 'qwenbridge'
    if pkg_name + '.image_gen.service' in sys.modules:
        gen = sys.modules[pkg_name + '.image_gen']
        return gen.service, gen.worker
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = []
    gen = types.ModuleType(pkg_name + '.image_gen')
    gen.__path__ = []
    sys.modules[pkg_name] = pkg
    sys.modules[pkg_name + '.image_gen'] = gen
    pkg.image_gen = gen
    for name in ('disk_space', 'model_repair', 'network', 'provision'):
        stub = types.ModuleType('%s.%s' % (pkg_name, name))
        sys.modules['%s.%s' % (pkg_name, name)] = stub
        setattr(pkg, name, stub)
    locking = types.ModuleType(pkg_name + '.locking')
    locking.runtime_lock = None
    sys.modules[pkg_name + '.locking'] = locking
    setattr(pkg, 'locking', locking)
    monitoring = types.ModuleType(pkg_name + '.monitoring')
    monitoring.save = None
    sys.modules[pkg_name + '.monitoring'] = monitoring
    setattr(pkg, 'monitoring', monitoring)

    def load(modname, filename):
        spec = importlib.util.spec_from_file_location(
            '%s.image_gen.%s' % (pkg_name, modname), IMAGE_GEN / filename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        setattr(gen, modname, module)
        spec.loader.exec_module(module)
        return module

    load('image_pack', 'image_pack.py')
    load('chroma_refine', 'chroma_refine.py')
    service = load('service', 'service.py')
    worker = load('worker', 'worker.py')
    return service, worker


try:
    from PIL import Image as _PILImage
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False


class _HoldingStream(io.StringIO):
    """A worker stdin that stays OPEN after the request line, the
    way a live parent pipe does: at EOF the worker's Inbox marks
    itself closed, and a StringIO at EOF would win the race and
    make serve() exit before it ever processes the job."""

    def readline(self, size=-1):
        line = super().readline(size)
        if line == '':
            threading.Event().wait(30)
            return ''
        return line


class EngineBridgeTests(unittest.TestCase):
    """The Service's internal channel and the worker's resolution:
    a trained LoRA is not a pack citizen, cannot ride the pack
    'loras' list, and resolves as an absolute path in the worker."""

    def setUp(self):
        self.service_module, self.worker_module = _load_engine()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.input_dir = self.base / 'inputs'
        self.input_dir.mkdir()
        machine = {'model_root': str(self.base), 'device_backend': 'cpu'}
        self.service = self.service_module.Service(
            lambda: (self.base, machine), lambda: str(self.input_dir),
            video_busy=lambda: False)
        self.trained_path = str(self.base / 'nyxieprime-500.safetensors')
        Path(self.trained_path).write_bytes(b'trained-bytes')

    def _job(self, **extra):
        value = dict(prompt='a portrait', width=256, height=256, seed=1,
                     images=[])
        value.update(extra)
        return value

    def test_request_resolves_pack_and_trained_side_by_side(self):
        (self.input_dir / 'ref.png').write_bytes(PNG_1PX)
        got = self.service.request(self._job(
            images=['ref.png'],
            loras=[{'id': 'image-lora-quality', 'strength': 0.6}],
            _trained_lora={'id': 'nyxieprime-500',
                           'path': self.trained_path,
                           'sha256': 'a' * 64, 'strength': 0.9}))
        self.assertEqual(got['loras'], [{
            'id': 'image-lora-quality', 'strength': 0.6,
            'file': 'loras/Q2.1_Quality_lora.safetensors'}])
        self.assertEqual(got['trained_lora'], {
            'id': 'nyxieprime-500', 'strength': 0.9,
            'path': self.trained_path})
        self.assertEqual(len(got['images']), 1)

    def test_trained_id_is_not_a_pack_citizen(self):
        with self.assertRaises(ValueError) as caught:
            self.service.request(self._job(
                loras=[{'id': 'nyxieprime-500', 'strength': 1.0}]))
        self.assertEqual(str(caught.exception), 'invalid_lora')

    def test_malformed_trained_entries_are_refused(self):
        for bad in ({'path': self.trained_path, 'strength': 0},
                    {'path': self.trained_path, 'strength': 3},
                    {'strength': 1.0},
                    {'path': '', 'strength': 1.0},
                    'a-raw-path-string'):
            with self.assertRaises(ValueError) as caught:
                self.service.request(self._job(_trained_lora=bad))
            self.assertEqual(str(caught.exception), 'invalid_lora', bad)

    def test_no_trained_entry_keeps_the_pre81_shape(self):
        got = self.service.request(self._job())
        self.assertIsNone(got['trained_lora'])
        self.assertEqual(got['loras'], [])

    @unittest.skipUnless(HAVE_PIL, 'worker composition needs real PIL')
    def test_worker_composes_pack_then_trained_and_references(self):
        pack_dir = self.base / 'pack'
        (pack_dir / 'loras').mkdir(parents=True)
        pack_file = pack_dir / 'loras' / 'Q2.1_Quality_lora.safetensors'
        pack_file.write_bytes(b'pack-lora-bytes')
        (self.input_dir / 'ref.png').write_bytes(PNG_1PX)
        resolved = self.service.request(self._job(
            images=['ref.png'],
            loras=[{'id': 'image-lora-quality', 'strength': 0.6}],
            _trained_lora={'id': 'nyxieprime-500',
                           'path': self.trained_path, 'strength': 0.9}))
        seen = {}

        class FakeRunner:
            def generate(self, prompt, **kwargs):
                seen.update(kwargs)
                return _PILImage.new('RGB', (256, 256), (9, 9, 9))

            def stats(self):
                return {}

            def close(self):
                pass

        request = dict(resolved, action='generate')
        stream = _HoldingStream(json.dumps(request) + '\n')
        output = io.StringIO()
        self.worker_module.serve(
            pack_dir, device='cpu', idle_seconds=1., stream=stream,
            output=output, factory=lambda *a, **k: FakeRunner())
        rows = [json.loads(line) for line in output.getvalue().splitlines()
                if line.strip()]
        self.assertEqual(rows[-1]['phase'], 'result')
        self.assertEqual(seen['loras'], [(pack_file, 0.6),
                                         (Path(self.trained_path), 0.9)])
        self.assertEqual(len(seen['reference_images']), 1)

    @unittest.skipUnless(HAVE_PIL, 'worker composition needs real PIL')
    def test_worker_names_a_missing_trained_file(self):
        pack_dir = self.base / 'pack'
        pack_dir.mkdir()
        resolved = self.service.request(self._job(_trained_lora={
            'id': 'nyxieprime-500',
            'path': str(self.base / 'gone.safetensors'), 'strength': 1.0}))
        request = dict(resolved, action='generate')
        stream = _HoldingStream(json.dumps(request) + '\n')
        output = io.StringIO()
        self.worker_module.serve(
            pack_dir, device='cpu', idle_seconds=1., stream=stream,
            output=output, factory=lambda *a, **k: None)
        rows = [json.loads(line) for line in output.getvalue().splitlines()
                if line.strip()]
        self.assertEqual(rows[-1]['phase'], 'error')
        self.assertIn('Trained LoRA not installed: nyxieprime-500',
                      rows[-1]['error_detail'])


# ------------------------------------------------------- dialect fixture

def _load_lora_module():
    if importlib.util.find_spec('torch') is None:
        # lora.py imports torch at module level; _module_name (the
        # dialect mapping under test) never touches it. A minimal
        # stand-in keeps the mapping testable in the bare CI posture,
        # the test_lora.py skip posture's complement.
        stub = types.ModuleType('torch')
        stub.cuda = types.SimpleNamespace(is_available=lambda: False)
        stub.nn = types.SimpleNamespace(
            functional=types.SimpleNamespace())
        sys.modules.setdefault('torch', stub)
    spec = importlib.util.spec_from_file_location(
        'qwen81_lora', IMAGE_GEN / 'lora.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DialectFixtureTests(unittest.TestCase):
    """The fixture IS the real file's dialect (header verified on
    the PC): if ai-toolkit's Qwen save format ever drifts outside
    what lora.py accepts, these fail here instead of live."""

    def test_every_real_key_maps_to_a_complete_pair(self):
        lora = _load_lora_module()
        modules = {}
        for key in _dialect_tensors():
            name, kind = lora._module_name(key)
            self.assertIsNotNone(name, key)
            self.assertIn(kind, ('down', 'up'), key)
            modules.setdefault(name, set()).add(kind)
        expected = set()
        for n in (0, 31):
            for module in _DIALECT_SHAPES:
                expected.add('transformer_blocks.%d.%s' % (n, module))
        self.assertEqual(set(modules), expected)
        for name, kinds in modules.items():
            self.assertEqual(kinds, {'down', 'up'}, name)
        self.assertIn('transformer_blocks.0.img_mlp.gate_up', modules)

    def test_pairs_read_the_fixture_with_rank_default_alpha(self):
        try:
            import torch  # noqa: F401
            import safetensors  # noqa: F401
        except ImportError:
            self.skipTest('torch/safetensors not installed')
        lora = _load_lora_module()
        fixture = _write_safetensors(
            Path(self.temp_dir()) / 'nyxieprime-500.safetensors',
            _dialect_tensors(), DIALECT_METADATA)
        pairs = lora._pairs(fixture)
        self.assertEqual(len(pairs), 12)
        for name, (down, up, alpha) in pairs.items():
            self.assertEqual(alpha, 32.0, name)  # no .alpha keys: rank rules
            self.assertEqual(down.shape[0], 32, name)
            self.assertEqual(up.shape[1], 32, name)

    def temp_dir(self):
        if not hasattr(self, '_tmp'):
            self._tmp = tempfile.TemporaryDirectory()
            self.addCleanup(self._tmp.cleanup)
        return self._tmp.name

    def test_attachment_accepts_the_dialect_combination(self):
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest('torch/safetensors not installed')
        lora = _load_lora_module()
        model = torch.nn.Module()
        model.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
        block = model.transformer_blocks[0]
        block.attn = torch.nn.Module()
        block.attn.to_q = torch.nn.Linear(8, 8, bias=False)
        block.img_mlp = torch.nn.Module()
        block.img_mlp.gate_layer = torch.nn.Linear(8, 16, bias=False)
        block.img_mlp.proj = torch.nn.Linear(8, 16, bias=False)
        x = torch.randn(2, 8)
        base_q = block.attn.to_q(x)
        base_g = block.img_mlp.gate_layer(x)
        path = Path(self.temp_dir()) / 'dialect-toy.safetensors'
        save_file({
            'diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight':
                torch.randn(2, 8),
            'diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight':
                torch.randn(8, 2),
            'diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_A.weight':
                torch.randn(2, 8),
            'diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_B.weight':
                torch.randn(32, 2),
        }, str(path))
        with lora.LoRAAttachment(model, [(path, 0.5)], 'cpu'):
            self.assertFalse(torch.allclose(block.attn.to_q(x), base_q))
            self.assertFalse(torch.allclose(block.img_mlp.gate_layer(x),
                                            base_g))
        self.assertTrue(torch.allclose(block.attn.to_q(x), base_q))


class QwenStackLoraTests(unittest.TestCase):
    """The two-LoRA stack (settings.loras) on the Qwen route:
    the full hop through the real queue + real catalog, mirroring
    QwenQueueLoraTests' harness. The stack composes a character
    LoRA and a trait LoRA (Eli's nyxiedetail ask) in the order
    named, each resolved and SHA-verified at dispatch exactly
    like the singular surface, and the job record names every
    LoRA dispatched -- id, scale, and SHA."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name) / 'root')
        self.w = self.store.create('Qwen stack test')['id']
        self.folder = self.store.folder(self.w)
        self.app = studio.Studio(self.folder)
        hub = types.SimpleNamespace(
            store=self.store, gate=threading.RLock(), reserved=False,
            instances={}, busy=lambda **kw: False)
        hub.studio = lambda w: self.app
        self.queue = JobQueue(hub)
        self.queue.available_gpu = lambda row: True
        self.service = FakeImageService(self.folder)
        self.app.image_service = self.service
        self.app.image_info = lambda: {'ready': True, 'model': 'qwen',
                                       'install': {}}
        root = self.queue.training.root
        char = _job_source(Path(self.store.root) / 'job-c',
                           arch='qwen_image_2',
                           name='nyxieprime-qwen_000000800.safetensors',
                           body=b'character-lora-bytes')
        self.char_entry = tr.promote(root, str(char), 'nyxie-qwen-800')
        trait = _job_source(Path(self.store.root) / 'job-t',
                            arch='qwen_image_2',
                            name='nyxiedetail-qwen_000000500.safetensors',
                            body=b'trait-lora-bytes')
        self.trait_entry = tr.promote(root, str(trait),
                                      'nyxie-detail-500')
        sdxl = _job_source(Path(self.store.root) / 'job-s', arch='sdxl',
                           name='nyxieprime-sdxl_000000500.safetensors',
                           body=b'sdxl-lora-bytes')
        self.sdxl_entry = tr.promote(root, str(sdxl), 'nyxie-sdxl-500')
        hair = _job_source(Path(self.store.root) / 'job-h',
                           arch='qwen_image_2',
                           name='nyxiehair-qwen_000000300.safetensors',
                           body=b'hair-lora-bytes')
        self.hair_entry = tr.promote(root, str(hair), 'nyxie-hair-300')
        from studio_test_support import arm_studio_teardown
        arm_studio_teardown(self, lambda: self.app)

    def dispatch(self, settings, engine='image'):
        with mock.patch.dict(sys.modules, _engine_stub_modules()):
            row = self.queue.enqueue(self.w, engine, settings)
            self.queue.tick()
            deadline = _time.time() + 30
            while _time.time() < deadline:
                if self.queue_row(row)['status'] == 'failed':
                    break
                if not self.app.image_current:
                    try:
                        saved = self.saved_job(row)
                    except (OSError, ValueError):
                        saved = {}
                    if saved.get('status') in ('completed', 'failed'):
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

    def stack(self, **over):
        payload = dict(
            prompt='A portrait', seed=424242,
            loras=[{'id': 'nyxie-qwen-800', 'scale': 0.8},
                   {'id': 'nyxie-detail-500', 'scale': 0.5}])
        payload.update(over)
        return payload

    def test_stack_resolves_reaches_engine_and_stamps_the_record(self):
        row = self.dispatch(self.stack())
        self.assertEqual(len(self.service.calls), 1)
        value = self.service.calls[0]
        self.assertEqual(value['_trained_loras'], [
            {'id': 'nyxie-qwen-800', 'path': self.char_entry['path'],
             'sha256': self.char_entry['sha256'], 'strength': 0.8},
            {'id': 'nyxie-detail-500', 'path': self.trait_entry['path'],
             'sha256': self.trait_entry['sha256'], 'strength': 0.5}])
        # The surfaces are exclusive at the engine boundary too:
        # a stack job sends no singular trained entry.
        self.assertNotIn('_trained_lora', value)
        self.assertNotIn('lora', value)
        saved = self.saved_job(row)
        self.assertEqual(saved['status'], 'completed')
        self.assertEqual(saved['loras'], [
            {'id': 'nyxie-qwen-800', 'scale': 0.8,
             'sha256': self.char_entry['sha256']},
            {'id': 'nyxie-detail-500', 'scale': 0.5,
             'sha256': self.trait_entry['sha256']}])
        self.assertEqual(
            [spec['sha256'] for spec in saved['settings']['_loras']],
            [self.char_entry['sha256'], self.trait_entry['sha256']])
        # The queue's own record carries the normalized payload
        # list beside the verified stamp.
        self.assertEqual(self.queue_row(row)['settings']['loras'], [
            {'id': 'nyxie-qwen-800', 'scale': 0.8},
            {'id': 'nyxie-detail-500', 'scale': 0.5}])

    def test_stack_order_is_the_payload_order(self):
        # Composition order is the list order, end to end: the
        # reversed stack reaches the engine reversed -- a swap
        # anywhere in the chain fails this test.
        self.dispatch(self.stack(loras=[
            {'id': 'nyxie-detail-500', 'scale': 0.5},
            {'id': 'nyxie-qwen-800', 'scale': 0.8}]))
        value = self.service.calls[0]
        self.assertEqual(
            [(e['id'], e['strength']) for e in value['_trained_loras']],
            [('nyxie-detail-500', 0.5), ('nyxie-qwen-800', 0.8)])

    def test_stack_default_scales_are_1(self):
        self.dispatch(self.stack(loras=[{'id': 'nyxie-qwen-800'},
                                        {'id': 'nyxie-detail-500'}]))
        value = self.service.calls[0]
        self.assertEqual(
            [e['strength'] for e in value['_trained_loras']], [1.0, 1.0])

    def test_both_surfaces_refuse_by_name(self):
        row = self.dispatch(self.stack(lora='nyxie-qwen-800'))
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('settings.lora and settings.loras',
                      failed['message'])

    def test_three_entries_dispatch_and_record(self):
        # The list is general (Eli's scaling order): three LoRAs
        # through the real queue path, all three in the record --
        # two would prove a pair of slots; three proves a list.
        row = self.dispatch(self.stack(loras=[
            {'id': 'nyxie-qwen-800', 'scale': 0.8},
            {'id': 'nyxie-detail-500', 'scale': 0.5},
            {'id': 'nyxie-hair-300', 'scale': 1.2}]))
        value = self.service.calls[0]
        self.assertEqual(
            [(e['id'], e['strength']) for e in value['_trained_loras']],
            [('nyxie-qwen-800', 0.8), ('nyxie-detail-500', 0.5),
             ('nyxie-hair-300', 1.2)])
        saved = self.saved_job(row)
        self.assertEqual(saved['status'], 'completed')
        self.assertEqual(
            [(e['id'], e['scale']) for e in saved['loras']],
            [('nyxie-qwen-800', 0.8), ('nyxie-detail-500', 0.5),
             ('nyxie-hair-300', 1.2)])
        self.assertEqual(saved['loras'][2]['sha256'],
                         self.hair_entry['sha256'])

    def test_nine_entries_refuse_over_the_sanity_bound(self):
        row = self.dispatch(self.stack(loras=[
            {'id': 'nyxie-qwen-800'}] * 9))
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('payload-sanity bound', failed['message'])

    def test_duplicate_id_refuses_by_name(self):
        row = self.dispatch(self.stack(loras=[
            {'id': 'nyxie-qwen-800'}, {'id': 'nyxie-qwen-800'}]))
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('twice', failed['message'])

    def test_second_entry_arch_mismatch_fails_clean(self):
        row = self.dispatch(self.stack(loras=[
            {'id': 'nyxie-qwen-800'}, {'id': 'nyxie-sdxl-500'}]))
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn("was trained for arch 'sdxl'", failed['message'])

    def test_unknown_second_id_fails_clean(self):
        row = self.dispatch(self.stack(loras=[
            {'id': 'nyxie-qwen-800'}, {'id': 'no-such'}]))
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('unknown training-catalog LoRA id',
                      failed['message'])

    def test_stack_entry_zero_scale_is_refused_by_name(self):
        row = self.dispatch(self.stack(loras=[
            {'id': 'nyxie-qwen-800', 'scale': 0},
            {'id': 'nyxie-detail-500'}]))
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('greater than 0 and at most 2', failed['message'])

    def test_stack_on_a_non_image_engine_is_refused_by_name(self):
        row = self.dispatch(
            self.stack(text='Say something'), engine='voice')
        self.assertEqual(self.service.calls, [])
        failed = self.queue_row(row)
        self.assertEqual(failed['status'], 'failed')
        self.assertIn("applies to image jobs, not 'voice' jobs",
                      failed['message'])

    def test_unresolved_stack_is_refused_in_start_image(self):
        with self.assertRaises(ValueError) as caught:
            self.app.start_image(dict(
                prompt='A portrait',
                loras=[{'id': 'nyxie-qwen-800', 'scale': 0.8}]))
        self.assertIn('not resolved', str(caught.exception))
        self.assertEqual(self.service.calls, [])

    def test_payload_cannot_forge_the_stack(self):
        # A payload carrying its own '_loras' mints nothing: the
        # enqueue strip removes it, and a job naming no surface
        # sends no trained entries at all.
        self.dispatch(dict(
            prompt='A portrait', seed=7,
            _loras=[{'id': 'forged', 'path': '/etc/passwd',
                     'sha256': 'f' * 64, 'scale': 1.0}]))
        value = self.service.calls[0]
        self.assertNotIn('_trained_loras', value)
        self.assertNotIn('_trained_lora', value)

    def test_forged_stack_is_overwritten_by_the_queue_resolution(self):
        self.dispatch(self.stack(
            _loras=[{'id': 'forged', 'path': '/etc/passwd',
                     'sha256': 'f' * 64, 'scale': 9.9}]))
        value = self.service.calls[0]
        self.assertEqual(
            [e['path'] for e in value['_trained_loras']],
            [self.char_entry['path'], self.trait_entry['path']])

    def test_resume_reattaches_the_stack(self):
        row = self.dispatch(self.stack())
        self.assertEqual(len(self.service.calls), 1)
        with mock.patch.dict(sys.modules, _engine_stub_modules()):
            self.app.start_image({'_queued_id': row['id'],
                                  '_resume': True})
            deadline = _time.time() + 30
            while self.app.image_current and _time.time() < deadline:
                _time.sleep(0.01)
        self.assertEqual(len(self.service.calls), 2)
        self.assertEqual(self.service.calls[1]['_trained_loras'],
                         self.service.calls[0]['_trained_loras'])

    def test_legacy_job_carries_no_stack_keys(self):
        # Side by side: a singular-surface job's engine value and
        # record are exactly the pre-stack shapes.
        row = self.dispatch(dict(prompt='A portrait',
                                 lora='nyxie-qwen-800', lora_scale=0.8,
                                 seed=3))
        value = self.service.calls[0]
        self.assertNotIn('_trained_loras', value)
        self.assertEqual(value['_trained_lora']['id'], 'nyxie-qwen-800')
        saved = self.saved_job(row)
        self.assertNotIn('loras', saved)
        self.assertNotIn('_loras', saved['settings'])


class EngineServiceStackTests(unittest.TestCase):
    """The REAL engine Service.request() validation for the
    '_trained_loras' channel: the module is loaded from its real
    file (only its image_pack sibling is stubbed, the stderr
    suite's pattern -- the pack catalog is empty, so any trained
    id reaching the PACK 'loras' check would fail, which is the
    point: the stack must travel its own internal key). CPU-only,
    no worker is spawned: request() is the boundary the Studio's
    value crosses."""

    @classmethod
    def setUpClass(cls):
        pkg = types.ModuleType('stacktest')
        pkg.__path__ = []
        gen = types.ModuleType('stacktest.image_gen')
        gen.__path__ = [str(IMAGE_GEN)]
        sys.modules['stacktest'] = pkg
        sys.modules['stacktest.image_gen'] = gen
        pkg.image_gen = gen
        image_pack = types.ModuleType('stacktest.image_gen.image_pack')
        image_pack.catalog = lambda: {'groups': {'optional': []}}
        sys.modules['stacktest.image_gen.image_pack'] = image_pack
        gen.image_pack = image_pack
        spec = importlib.util.spec_from_file_location(
            'stacktest.image_gen.service', IMAGE_GEN / 'service.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules['stacktest.image_gen.service'] = module
        spec.loader.exec_module(module)
        cls.service_module = module

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        machine = {'model_root': '.', 'device_backend': 'cpu'}
        self.service = self.service_module.Service(
            lambda: (Path('.'), machine),
            lambda: str(Path(self.temp.name)),
            video_busy=lambda: False)

    def request(self, **over):
        value = dict(prompt='A portrait', width=832, height=1216,
                     seed=424242)
        value.update(over)
        return self.service.request(value)

    def test_stack_validates_and_rides_in_order(self):
        request = self.request(_trained_loras=[
            {'id': 'nyxie-qwen-800', 'path': '/loras/char.safetensors',
             'sha256': 'a' * 64, 'strength': 0.8},
            {'id': 'nyxie-detail-500', 'path': '/loras/trait.safetensors',
             'sha256': 'b' * 64, 'strength': 0.5}])
        self.assertEqual(request['trained_loras'], [
            {'id': 'nyxie-qwen-800', 'strength': 0.8,
             'path': '/loras/char.safetensors'},
            {'id': 'nyxie-detail-500', 'strength': 0.5,
             'path': '/loras/trait.safetensors'}])
        self.assertIsNone(request['trained_lora'])

    def test_legacy_request_has_no_stack_key(self):
        request = self.request(_trained_lora={
            'id': 'nyxie-qwen-800', 'path': '/loras/char.safetensors',
            'sha256': 'a' * 64, 'strength': 0.8})
        self.assertNotIn('trained_loras', request)
        self.assertEqual(request['trained_lora']['id'],
                         'nyxie-qwen-800')

    def test_both_trained_channels_refused(self):
        with self.assertRaises(ValueError):
            self.request(
                _trained_lora={'id': 'a', 'path': '/x.safetensors',
                               'strength': 1.0},
                _trained_loras=[{'id': 'b', 'path': '/y.safetensors',
                                 'strength': 1.0}])

    def test_stack_of_three_validates_in_order(self):
        request = self.request(_trained_loras=[
            {'id': str(i), 'path': '/%d.safetensors' % i,
             'strength': 0.5 + i * 0.5} for i in range(3)])
        self.assertEqual(
            [(e['id'], e['strength']) for e in request['trained_loras']],
            [('0', 0.5), ('1', 1.0), ('2', 1.5)])

    def test_stack_of_nine_refused(self):
        with self.assertRaises(ValueError):
            self.request(_trained_loras=[
                {'id': str(i), 'path': '/x.safetensors',
                 'strength': 1.0} for i in range(9)])

    def test_stack_entry_zero_strength_refused(self):
        with self.assertRaises(ValueError):
            self.request(_trained_loras=[
                {'id': 'a', 'path': '/x.safetensors', 'strength': 0}])


if __name__ == '__main__':
    unittest.main()
