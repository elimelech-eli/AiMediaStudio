"""Tests for PR #74: the queue gate/swap ordering fix.

Live defect replayed here: resident SDXL held 7605 MiB of the 8192 MiB
card; an incoming Wan model_id job (df901158) sat at 'Waiting for GPU
resources' forever because tick() consulted available_gpu BEFORE
_ensure_model, and the gate's legacy need (1500 MiB default -- it never
consults the catalog figure for model_id jobs) exceeded the 587 MiB
free, while the only operation that could free the card (the swap's
unload) sat behind the gate.

Real construction throughout: the real JobQueue.tick, the real
available_gpu reading a scripted nvidia-smi, the real ModelResidency
state machine with lightweight fake adapters at the adapter boundary
and an injected VRAM probe reading the same scripted card (a real GPU
load is impossible in CI and GPU testing is banned by house law). The
thermal governor is stubbed at the queue boundary so the dispatch
ordering under test is exercised deterministically; the cooling case
stubs it the other way.
"""
import tempfile, threading, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from workspace_store import WorkspaceStore
from studio_models import registry_entry
from studio_model_swap import ModelResidency
from studio_queue import JobQueue

TOTAL_MIB = 8192
SDXL = 'image-sdxl-realvis'
WAN = 'video-wan22-ti2v-5b'


class FakeCard:
    """A scripted GPU: external processes hold `external` MiB; each
    loaded fake adapter holds its footprint. nvidia-smi and the
    residency probe both read this one source of truth."""

    def __init__(self, external=100):
        self.external = external
        self.holds = {}

    def used(self):
        return self.external + sum(self.holds.values())

    def free(self):
        return TOTAL_MIB - self.used()

    def smi(self, *args, **kwargs):
        return SimpleNamespace(
            stdout='%d, %d, 0' % (TOTAL_MIB, self.used()))


class FakeAdapter:
    def __init__(self, card, footprint, events):
        self.card = card
        self.footprint = footprint
        self.events = events
        self.loaded = None

    def load(self, model_id, entry):
        self.events.append(('load', model_id))
        self.loaded = model_id
        self.card.holds[model_id] = self.footprint

    def unload(self, model_id):
        self.events.append(('unload', model_id))
        if self.loaded == model_id:
            self.loaded = None
        self.card.holds.pop(model_id, None)

    def ready(self, model_id):
        return self.loaded == model_id


class QueueGateSwapOrderingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = WorkspaceStore(Path(self.temp.name))
        self.w = self.store.create('Gate test')['id']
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
        self.queue.thermal = SimpleNamespace(
            refresh=lambda: {'cooling': False, 'temp_c': 55,
                             'resume_c': 74},
            state=lambda: {})
        self.card = FakeCard()
        self.events = []
        self.sdxl = FakeAdapter(self.card, 7505, self.events)
        self.wan = FakeAdapter(self.card, 6800, self.events)
        self.residency = ModelResidency(
            adapters={'sdxl-diffusers': self.sdxl,
                      'wan-diffusers': self.wan},
            probe=self.card.free)
        self.queue.residency = self.residency
        smi = patch('studio_queue.subprocess.run',
                    side_effect=lambda *a, **k: self.card.smi())
        smi.start()
        self.addCleanup(smi.stop)

    def preload_sdxl(self):
        self.residency.ensure(SDXL, registry_entry(SDXL))
        self.events.clear()

    def row(self, submitted):
        return next(j for j in self.queue.doc['jobs']
                    if j['id'] == submitted['id'])

    def test_cross_model_job_evicts_resident_then_dispatches(self):
        # (i) The live scenario: SDXL resident holds the card; the
        # gate alone would refuse the Wan job (587 free < 1500 legacy
        # need) -- yet one tick must dispatch it, because eviction now
        # precedes the gate.
        self.preload_sdxl()
        self.assertEqual(self.card.used(), 7605)
        submitted = self.queue.enqueue(
            self.w, 'video', dict(owner='user',prompt='A clip', model_id=WAN))
        self.assertFalse(JobQueue.available_gpu(self.queue,
                                                self.row(submitted)))
        self.queue.tick()
        job = self.row(submitted)
        self.assertEqual(job['status'], 'running')
        self.assertEqual([e for e, _ in self.launched], ['video'])
        self.assertEqual(self.events, [('unload', SDXL), ('load', WAN)])
        self.assertEqual(self.residency.resident, WAN)

    def test_matching_resident_dispatches_without_swap(self):
        # (ii) Same-model succession: no eviction, no reload, dispatch
        # exactly as before.
        self.sdxl.footprint = 6000  # gate's legacy need fits alongside
        self.preload_sdxl()
        submitted = self.queue.enqueue(
            self.w, 'image', dict(owner='user',prompt='A portrait', model_id=SDXL))
        self.queue.tick()
        job = self.row(submitted)
        self.assertEqual(job['status'], 'running')
        self.assertEqual([e for e, _ in self.launched], ['image'])
        self.assertEqual(self.events, [])
        self.assertEqual(self.residency.resident, SDXL)

    def test_external_pressure_without_resident_still_waits(self):
        # (iii) Nothing to evict and an external process holds the
        # card: the job waits with the message, tick after tick, and
        # dispatches once the pressure actually clears.
        self.card.external = 7605
        submitted = self.queue.enqueue(
            self.w, 'video', dict(owner='user',prompt='A clip', model_id=WAN))
        self.queue.tick()
        self.queue.tick()
        job = self.row(submitted)
        self.assertEqual(job['status'], 'queued')
        self.assertEqual(job['message'], 'Waiting for GPU resources')
        self.assertFalse(self.launched)
        self.assertIsNone(self.residency.resident)
        self.card.external = 100
        self.queue.tick()
        self.assertEqual(self.row(submitted)['status'], 'running')
        self.assertEqual(self.events, [('load', WAN)])

    def test_eviction_under_persistent_external_pressure_waits_empty(self):
        # (iii-b) Eviction happens, the gate still refuses on genuine
        # external pressure: residency stays honestly empty, the job
        # WAITS (never fails, never loads), and a later tick dispatches
        # it once the card actually frees.
        self.sdxl.footprint = 605
        self.preload_sdxl()
        self.card.external = 7000  # used 7605 before, 7000 after evict
        submitted = self.queue.enqueue(
            self.w, 'video', dict(owner='user',prompt='A clip', model_id=WAN))
        self.queue.tick()
        job = self.row(submitted)
        self.assertEqual(job['status'], 'queued')
        self.assertEqual(job['message'], 'Waiting for GPU resources')
        self.assertIsNone(self.residency.resident)
        self.assertEqual(self.events, [('unload', SDXL)])
        self.assertFalse(self.launched)
        self.card.external = 100
        self.queue.tick()
        self.assertEqual(self.row(submitted)['status'], 'running')
        self.assertEqual(self.events,
                         [('unload', SDXL), ('load', WAN)])

    def test_non_model_job_never_evicts(self):
        # (iv) A job without model_id keeps the pre-PR74 behavior
        # byte-for-byte: gated waits and dispatches alike leave the
        # resident model exactly where it was.
        self.preload_sdxl()
        self.queue.available_gpu = lambda row: False
        submitted = self.queue.enqueue(
            self.w, 'video', dict(owner='user',prompt='A clip'))
        self.queue.tick()
        job = self.row(submitted)
        self.assertEqual(job['status'], 'queued')
        self.assertEqual(job['message'], 'Waiting for GPU resources')
        self.assertEqual(self.residency.resident, SDXL)
        self.queue.available_gpu = lambda row: True
        self.queue.tick()
        self.assertEqual(self.row(submitted)['status'], 'running')
        self.assertEqual(self.events, [])
        self.assertEqual(self.residency.resident, SDXL)

    def test_thermal_cooling_preempts_dispatch_and_eviction(self):
        # (v) Cooling still wins over everything: the head job gets
        # the cooling phase, nothing dispatches, nothing evicts.
        self.preload_sdxl()
        self.queue.thermal = SimpleNamespace(
            refresh=lambda: {'cooling': True, 'temp_c': 90,
                             'resume_c': 74},
            state=lambda: {})
        submitted = self.queue.enqueue(
            self.w, 'video', dict(owner='user',prompt='A clip', model_id=WAN))
        self.queue.tick()
        job = self.row(submitted)
        self.assertEqual(job['status'], 'queued')
        self.assertEqual(job['phase'], 'Cooling GPU 90°C → 74°C')
        self.assertFalse(self.launched)
        self.assertEqual(self.events, [])
        self.assertEqual(self.residency.resident, SDXL)

    def test_unknown_model_id_never_evicts(self):
        # A job that can never run must not destroy state: the
        # resident survives and _ensure_model's own refusal lands.
        self.preload_sdxl()
        self.queue.available_gpu = lambda row: True
        submitted = self.queue.enqueue(
            self.w, 'image',
            dict(owner='user',prompt='A portrait', model_id='no-such-model'))
        self.queue.tick()
        job = self.row(submitted)
        self.assertEqual(job['status'], 'failed')
        self.assertIn('unknown model_id', job['message'])
        self.assertEqual(self.events, [])
        self.assertEqual(self.residency.resident, SDXL)
        self.assertFalse(self.launched)

    def test_eviction_failure_fails_clean_with_reason(self):
        # An unload that explodes is a swap failure, stated as one --
        # the same fail-clean contract _ensure_model already keeps --
        # never an eternal, misattributed wait at the gate.
        def explode():
            raise RuntimeError('unload exploded')

        self.queue.residency = SimpleNamespace(
            resident=SDXL, release=explode,
            ensure=lambda mid, e: None)
        self.queue.available_gpu = lambda row: True
        submitted = self.queue.enqueue(
            self.w, 'video', dict(owner='user',prompt='A clip', model_id=WAN))
        self.queue.tick()
        job = self.row(submitted)
        self.assertEqual(job['status'], 'failed')
        self.assertIn('Model swap failed', job['message'])
        self.assertIn('unload exploded', job['message'])
        self.assertFalse(self.launched)


if __name__ == '__main__':
    unittest.main()
