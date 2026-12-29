"""PR #84 tests: the video last hop -- a Wan-named video job
dispatches to the resident WanAdapter.

Origin (2026-12-25): job 9c86121b was submitted correctly --
POST /api/generate with model video-wan22-ti2v-5b, seed 424242 and
images[] carrying the Vexia keeper frame -- and reported
'completed', but its job.json recorded task 't2va', image null and
model_spec video-h3, and the clip was a text-invented stranger.
Two breaks, both in the last hop (the video twin of PR #60):

(1) MODEL: the queue honored model_id -- _ensure_model resolved
the Wan entry and residency.ensure() loaded the Wan pipeline --
but tick assigned st.swap_residency only for image rows, and
Studio.start never read model_id, took no residency, and called
prepare() unconditionally, which builds the legacy H3 command.
The Wan pipeline sat resident and was never asked to generate.
(2) IMAGE: prepare() reads only the singular image/video/
identity_image fields; the submitted images[] is read by nobody
on the video path, so with no singular image prepare derived
task='t2va', wrote a media.json with no first frame, and H3
invented the subject. The record then testified about the H3
default (capture stamps the GLOBAL video selection), not about
an execution.

Design under test (side by side, PR #83 testimony doctrine):
tick hands the residency to the video start path for rows naming
a wan-diffusers model, exactly as it does for image rows;
Studio.start gains a Wan branch mirroring start_image's SDXL
branch -- generate_segment + write_segment through the queue's
resident adapter, then a finish flow over the produced
video.mp4. A named Wan model the residency does not hold refuses
BY NAME; there is no fallthrough to prepare()/H3. The frame is
validated through the image route's own asset() and passed as
generate_segment(image=...).

THE FRAME RULING: a Wan TI2V-named job arriving WITHOUT a frame
refuses by name before generation. Basis: the catalog row is
Wan2.2-TI2V-5B -- an image-to-video model; WanAdapter.
generate_segment's image kwarg IS the TI2V first-frame
conditioning, and neither the catalog row nor the adapter names
a text-only mode for this entry (generate_segment's image=None
t2v capability is the adapter's generic shape, not this model's
contract). A frameless ti2v is a contradiction; the old code
resolved it by lying, this branch resolves it by refusing.

FIX PASS (Kavya's extra-hard review of the first #84 build --
two blockers, both the incident's own disease in other fields):
(1) THE SINGULAR FIELD: the branch read only images[0], but the
house's own capture writes a video job's context frame into the
SINGULAR image field (studio_workspaces.capture, engine
'video': context references land at result['image']) -- the
field prepare() itself treats as the first frame. A capture-
shaped Wan submission refused despite carrying its frame in the
route's canonical field, making Wan unreachable from the
Studio's own context flow. The branch now falls back to
options['image'] when images[] is absent/empty (images[0] wins
when both are present), validated through the same asset()
check and stamped identically; WanCaptureShapeTests drives the
REAL capture on a real StudioHub to prove the shape end to end.
(2) CROSS-ENGINE NAMES: a video row naming an image-route model
('image-sdxl-realvis', no LoRA) passed _ensure_model -- the
SDXL engine check inside _resolve_job_lora fires only when a
LoRA is named -- loaded the wrong residency and fell through to
prepare(): a named model silently replaced by the H3 default,
violating the rule this PR appends. The mirror held for an
image row naming the Wan id (fell through to the Qwen Service).
_ensure_model now refuses by name, beside the dit check and
before residency.ensure, any row whose named entry's route
(ENGINE_KIND) is not the row's engine -- both directions tested
with the residency provably unloaded and the start path
provably uncalled.

The job record for a Wan-branch job carries the EXECUTED task
('ti2v'), the EXECUTED spec id and the image reference actually
consumed, minted in the branch that ran; prepare()-path records
keep their existing shape untouched (the golden in
WanLegacyGoldenTests is byte-identical to the pre-#84 prepare
output for the same payload).

The integration test is REAL-API in the PR #71 parity pattern:
real HTTP against the real Handler, the real JobQueue and the
real Studio; the only stand-ins are the hub's workspace-context
capture (returns the submission, as the parity suite's does)
and a recording fake adapter at the residency seam -- the
house's established stand-in level for generation hops.

PR #86 addendum (the settle hardening): a thread-side Wan
failure used to reach the queue row ONLY through tick's
1-second job-file poll -- a silent mirror on the thread
dispatch, the thermal governor and the GPU gate share. (The
incident job's row in fact settled 0.2s after its failure; the
~20-minute 'running' Nyxie relayed came from a downstream
surface, and refuting it took forensics precisely because the
settle logged nothing.) The Wan finish thread now settles the
row DIRECTLY on failure via JobQueue.settle_terminal, and
every settle -- direct or polled -- emits a diagnostics line
under the job's action GUID. The poll stays as backstop and
remains the only settle for successes (it performs their
media carry): WanSettleTests pins all three behaviors. The
image finish paths share the thread-side pattern but are NOT
wired here: their terminal set is wider (paused/cancelled
states the thermal/pause machinery consumes), so the copy is
not consequence-identical -- a named follow-up, not a rider.
"""
import http.client
import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

WAN_ID = 'video-wan22-ti2v-5b'
PNG_1PX = bytes.fromhex(
    '89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489'
    '0000000a49444154789c63000100000500010d0a2db40000000049454e44ae426082')


def _pil_absent():
    try:
        return importlib.util.find_spec('PIL') is None
    except (ImportError, ValueError):
        return True


REAL_PIL = not _pil_absent()
if _pil_absent():
    # Import-only stand-in (the PR #79/#81 pattern): importing the
    # real studio pulls PIL in transitively; the bare CI python has
    # none. The frame-execution tests additionally need a REAL PIL
    # (the branch opens the frame), so they skip unless one is
    # present -- the Node shim provisions the pinned Pillow, so CI
    # runs them for real.
    import types
    _pil = types.ModuleType('PIL')
    _pil.Image = types.ModuleType('PIL.Image')
    _pil.ImageOps = types.ModuleType('PIL.ImageOps')
    sys.modules.setdefault('PIL', _pil)
    sys.modules.setdefault('PIL.Image', _pil.Image)
    sys.modules.setdefault('PIL.ImageOps', _pil.ImageOps)

import studio
import studio_diagnostics
from studio_diagnostics import Diagnostics
from studio_model_swap import WanAdapter
from studio_queue import JobQueue, _wan_video_target
from workspace_store import WorkspaceStore


class RecordingWanAdapter:
    """The residency seam's stand-in: records generate_segment
    calls and exports a real video.mp4 via write_segment."""

    def __init__(self):
        self.calls = []
        self.exports = []

    def ready(self, model_id):
        return True

    def generate_segment(self, **kwargs):
        self.calls.append(kwargs)
        return ['frame-0']

    def write_segment(self, frames, folder, fps=None):
        self.exports.append((frames, str(folder)))
        target = Path(folder) / 'video.mp4'
        target.write_bytes(b'fake-wan-segment')
        return str(target)


class FailingWanAdapter(RecordingWanAdapter):
    """The residency seam's failing stand-in: generate_segment
    dies the way a real adapter failure reaches finish_wan_video
    (an exception, whose text is the record's message)."""

    def generate_segment(self, **kwargs):
        self.calls.append(kwargs)
        raise RuntimeError('boom: the fake adapter died')


class FakeResidency:
    """ModelResidency's shape at the seams the queue and the start
    path touch: ensure() marks the model resident; resident_
    adapter() returns the adapter only for the resident model."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.resident = None
        self.ensured = []

    def ensure(self, model_id, resolved):
        self.ensured.append(model_id)
        self.resident = model_id

    def resident_adapter(self, model_id):
        if self.resident != model_id:
            return None
        if self.adapter is None or not self.adapter.ready(model_id):
            return None
        return self.adapter

    def release(self):
        self.resident = None


class FakeModels:
    def resolved_wan_entry(self, model_id):
        return {'paths': ['/fake/wan2.2-ti2v-5b']}

    def resolved_entry(self, model_id):
        # An INSTALLED SDXL model resolves cleanly -- deliberately:
        # Kavya's blocker-2 scenario is the installed case, where
        # resolution succeeds and only the route mismatch can
        # refuse the job. (An uninstalled one refuses earlier, in
        # this same call, with its own named reason.)
        return {'paths': ['/fake/sdxl-checkpoint']}


class FakeConversations:
    def busy(self, workspace=None):
        return False


class FakeHub:
    """The hub surface the Handler, the queue and the Studio
    share: the real WorkspaceStore, the real JobQueue and the
    real Studio; capture returns the submission unchanged (the
    parity suite's stand-in level -- workspace context enrichment
    is not the hop under test)."""

    def __init__(self, store, app):
        self.store = store
        self.gate = threading.RLock()
        self.models = FakeModels()
        self.conversations = FakeConversations()
        self.instances = {}
        self.reserved = False
        self.queue = None
        self.training = None
        self._app = app

    @contextmanager
    def admission(self, path, workspace=None):
        yield

    def capture(self, workspace, engine, value):
        return value

    def studio(self, workspace):
        return self._app

    def busy(self, include_queue=True):
        return False


class WanVideoCase(unittest.TestCase):
    def setUp(self):
        (studio.ROOT / 'tmp').mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=studio.ROOT / 'tmp')
        self.root = Path(self.temp.name)
        self.store = WorkspaceStore(self.root / 'store')
        doc = self.store.create('Wan Video')
        self.workspace = doc['id']
        self.folder = self.store.folder(self.workspace)
        self.app = studio.Studio(str(self.folder))
        # StudioHub.studio() stamps this on every instance it hands
        # out; the Handler and the queue read it.
        self.app.workspace_id = self.workspace
        self.adapter = RecordingWanAdapter()
        self.residency = FakeResidency(self.adapter)
        self.hub = FakeHub(self.store, self.app)
        self.queue = JobQueue(self.hub)
        self.hub.queue = self.queue
        self.queue.residency = self.residency
        self.gpu_patch = mock.patch.object(
            self.queue, 'available_gpu', lambda row: True)
        self.gpu_patch.start()
        (self.folder / 'uploads').mkdir(parents=True, exist_ok=True)
        (self.folder / 'uploads' / 'frame.png').write_bytes(PNG_1PX)

    def tearDown(self):
        self.gpu_patch.stop()
        # PR #95 (the shared teardown contract, studio_test_support):
        # this case tears down by hand (no addCleanup), so the
        # drain is called in line: a finished Wan job leaves the
        # Studio's tracked finish/auto-audit threads writing into
        # this tree, and they must be joined BEFORE it is removed.
        from studio_test_support import drain_studio
        drain_studio(self.app)
        self.temp.cleanup()

    def wait_job(self, job_id, timeout=15):
        file = self.folder / 'jobs' / job_id / 'job.json'
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                row = json.loads(file.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                row = {}
            if row.get('status') in ('completed', 'failed', 'cancelled'):
                return row
            time.sleep(0.05)
        self.fail('job %s never finished; last row: %r' % (job_id, row))


class WanTargetTests(unittest.TestCase):
    def test_wan_video_target_routing(self):
        self.assertEqual(
            _wan_video_target({'model_id': WAN_ID}), WAN_ID)
        self.assertIsNone(_wan_video_target({}))
        self.assertIsNone(_wan_video_target({'model_id': 'video-h3'}))
        self.assertIsNone(_wan_video_target({'model_id': 'nope'}))
        self.assertIsNone(_wan_video_target({'model_id': None}))
        self.assertIsNone(_wan_video_target('not-a-dict'))


@unittest.skipUnless(REAL_PIL, 'frame execution needs a real Pillow')
class WanHttpIntegrationTests(WanVideoCase):
    """(a) A Wan-named video POST with images[] enqueues and
    dispatches to the Wan branch: real HTTP, real Handler, real
    queue, real Studio; the recording fake adapter sits at the
    residency seam."""

    def setUp(self):
        super().setUp()
        self.server = studio.ThreadingHTTPServer(
            ('127.0.0.1', 0), studio.Handler)
        self.server.hub = self.hub
        self.server.studio = self.app
        self.port = self.server.server_address[1]
        self.port_patch = mock.patch.object(studio, 'PORT', self.port)
        self.port_patch.start()
        threading.Thread(target=self.server.serve_forever,
                         daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.port_patch.stop()
        super().tearDown()

    def post(self, path, body):
        conn = http.client.HTTPConnection('127.0.0.1', self.port,
                                          timeout=30)
        conn.request('POST', path, body=json.dumps(body), headers={
            'Host': '127.0.0.1:%d' % self.port,
            'X-Studio-Token': studio.TOKEN,
            'Origin': 'http://127.0.0.1:%d' % self.port,
            'Content-Type': 'application/json'})
        response = conn.getresponse()
        payload = response.read()
        status = response.status
        conn.close()
        return status, json.loads(payload) if payload else {}

    def test_wan_named_post_dispatches_to_wan_branch(self):
        body = {'owner': 'user', 'prompt': 'she turns to camera and smiles',
                'model_id': WAN_ID, 'images': ['frame.png'],
                'seed': 424242}
        status, payload = self.post('/api/generate', body)
        self.assertEqual(status, 202, payload)
        self.assertEqual(payload.get('status'), 'queued')
        job_id = payload['id']
        queued = next(j for j in self.queue.doc['jobs']
                      if j['id'] == job_id)
        self.assertTrue(queued.get('action'))
        self.queue.tick()
        row = self.wait_job(job_id)
        # The branch ran: the adapter was asked to generate, with
        # the validated frame as the TI2V image kwarg.
        self.assertEqual(self.residency.ensured, [WAN_ID])
        self.assertEqual(len(self.adapter.calls), 1)
        call = self.adapter.calls[0]
        self.assertEqual(call['prompt'], body['prompt'])
        self.assertEqual(call['seed'], 424242)
        self.assertIsNotNone(call.get('image'))
        self.assertEqual(call['image'].size, (1, 1))
        self.assertEqual(len(self.adapter.exports), 1)
        # finish() completed on the produced video.mp4.
        self.assertEqual(row['status'], 'completed')
        self.assertTrue((self.folder / 'jobs' / job_id
                         / 'video.mp4').is_file())
        # Testimony: the record states the EXECUTED task, spec and
        # consumed frame -- not the request's H3-shaped defaults.
        self.assertEqual(row['task'], 'ti2v')
        self.assertEqual(row['model_spec']['id'], WAN_ID)
        self.assertEqual(row['image'], 'frame.png')
        self.assertEqual(row['settings']['task'], 'ti2v')
        self.assertEqual(row['settings']['model_spec']['id'], WAN_ID)
        self.assertEqual(row['settings']['image'], 'frame.png')
        self.assertEqual(row['settings']['seed'], 424242)
        self.assertFalse(row['checkpoint_capable'])
        # The action GUID the queue established flows to the record.
        self.assertEqual(row['action'], queued['action'])
        # And the queue's own view of the job completes on the
        # next tick's reconciliation with the job file.
        self.queue.tick()
        done = next(j for j in self.queue.doc['jobs']
                    if j['id'] == job_id)
        self.assertEqual(done['status'], 'completed')


class WanRefusalTests(WanVideoCase):
    """(b)+(c): the refusals are by name, before generation, and
    prepare() -- the H3 fallthrough -- is provably never called."""

    def test_frameless_wan_job_refuses_by_name(self):
        self.residency.resident = WAN_ID
        self.app.swap_residency = self.residency
        with mock.patch.object(
                studio, 'prepare',
                side_effect=AssertionError('prepare must not run')):
            with self.assertRaises(ValueError) as caught:
                self.app.start({'owner': 'user', 'prompt': 'a stranger appears',
                                'model_id': WAN_ID, 'seed': 424242})
        message = str(caught.exception)
        self.assertIn(WAN_ID, message)
        self.assertIn('start frame', message)
        self.assertEqual(self.adapter.calls, [])
        self.assertEqual(list((self.folder / 'jobs').glob('*')), [])

    def test_empty_frame_fields_still_refuse_by_name(self):
        # The fallback widens WHERE a frame may ride, not WHETHER
        # one is required: images[] empty AND the singular field
        # empty is still the frameless contradiction, refused.
        self.residency.resident = WAN_ID
        self.app.swap_residency = self.residency
        with mock.patch.object(
                studio, 'prepare',
                side_effect=AssertionError('prepare must not run')):
            with self.assertRaises(ValueError) as caught:
                self.app.start({'owner': 'user', 'prompt': 'a stranger appears',
                                'model_id': WAN_ID, 'images': [],
                                'image': '', 'seed': 424242})
        message = str(caught.exception)
        self.assertIn(WAN_ID, message)
        self.assertIn('start frame', message)
        self.assertEqual(self.adapter.calls, [])
        self.assertEqual(list((self.folder / 'jobs').glob('*')), [])

    def test_residency_mismatch_refuses_by_name(self):
        # The residency holds a DIFFERENT model, and then no
        # residency at all: both refuse by name, neither falls
        # through to prepare().
        self.residency.resident = 'image-qwen-image-2'
        for residency in (self.residency, None):
            self.app.swap_residency = residency
            with mock.patch.object(
                    studio, 'prepare',
                    side_effect=AssertionError('prepare must not run')):
                with self.assertRaises(ValueError) as caught:
                    self.app.start(
                        {'owner': 'user', 'prompt': 'she turns to camera',
                         'model_id': WAN_ID, 'images': ['frame.png'],
                         'seed': 424242})
            message = str(caught.exception)
            self.assertIn(WAN_ID, message)
            self.assertIn('not resident', message)
        self.assertEqual(self.adapter.calls, [])
        self.assertEqual(list((self.folder / 'jobs').glob('*')), [])


@unittest.skipUnless(REAL_PIL, 'frame execution needs a real Pillow')
class WanSingularFrameTests(WanVideoCase):
    """(b1) The singular image field supplies the frame when
    images[] is absent/empty -- the shape the house's own capture
    produces for a video job -- and images[0] wins when both
    fields carry one (the incident's shape)."""

    def start_and_wait(self, options):
        self.residency.resident = WAN_ID
        self.app.swap_residency = self.residency
        row = self.app.start(options)
        return self.wait_job(row['id'])

    def test_singular_image_field_supplies_the_frame(self):
        row = self.start_and_wait(
            {'owner': 'user', 'prompt': 'she turns to camera and smiles',
             'model_id': WAN_ID, 'image': 'frame.png',
             'seed': 424242})
        self.assertEqual(row['status'], 'completed')
        self.assertEqual(len(self.adapter.calls), 1)
        call = self.adapter.calls[0]
        self.assertEqual(call['seed'], 424242)
        self.assertIsNotNone(call.get('image'))
        self.assertEqual(call['image'].size, (1, 1))
        # Stamped identically to an images[] frame: the record
        # names the consumed reference the same way regardless of
        # which field carried it.
        self.assertEqual(row['task'], 'ti2v')
        self.assertEqual(row['model_spec']['id'], WAN_ID)
        self.assertEqual(row['image'], 'frame.png')
        self.assertEqual(row['settings']['image'], 'frame.png')

    def test_images_list_wins_over_singular_image(self):
        (self.folder / 'uploads' / 'other.png').write_bytes(PNG_1PX)
        row = self.start_and_wait(
            {'owner': 'user', 'prompt': 'she turns to camera and smiles',
             'model_id': WAN_ID, 'images': ['other.png'],
             'image': 'frame.png', 'seed': 424242})
        self.assertEqual(row['status'], 'completed')
        self.assertEqual(len(self.adapter.calls), 1)
        self.assertEqual(row['image'], 'other.png')
        self.assertEqual(row['settings']['image'], 'other.png')


@unittest.skipUnless(REAL_PIL, 'frame execution needs a real Pillow')
class WanCaptureShapeTests(WanVideoCase):
    """(b1, integration) A Wan submission shaped the way the
    house's own capture ACTUALLY shapes it dispatches with its
    frame. The settings dict is produced by the real
    studio_workspaces.capture on a real StudioHub (the
    workspace-adapters idiom), not written by hand: for a video
    job, capture lands the project-context frame in the SINGULAR
    image field and stamps model_spec from the global video
    selection -- video-h3, the incident's exact record shape.
    Only the residency/models seams are this suite's fakes."""

    def test_capture_shaped_wan_submission_dispatches(self):
        from studio_workspaces import StudioHub
        from workspace_store import atomic
        hub_root = self.root / 'hub-root'
        hub_root.mkdir()
        hub_store = WorkspaceStore(hub_root)
        atomic(hub_root / 'migration.json', {'state': 'complete'})
        hub = StudioHub(hub_root)
        # The live machine's registry state, seeded as one record:
        # H3 installed (the path is this existing folder) and
        # selected by default for the video slot -- which is why
        # capture stamps model_spec video-h3 onto a Wan-named
        # submission. Everything downstream of the seed is the
        # real capture code.
        hub.models.state['installed']['video-h3'] = dict(
            path=str(hub_root), verified=True)
        w = hub_store.create('Capture-shaped Wan')['id']
        source = self.root / 'keeper.png'
        source.write_bytes(PNG_1PX)
        asset_row = hub_store.import_file(w, source)
        hub_store.context(w, dict(revision=0,
                                  references=[asset_row['id']]))
        captured = hub.capture(w, 'video', {
            'owner': 'user',
            'prompt': 'she turns to camera and smiles',
            'model_id': WAN_ID, 'seed': 424242})
        # The shape capture actually produces: no images[] key at
        # all, the frame in the singular field, and the H3 default
        # still stamped as model_spec.
        self.assertNotIn('images', captured)
        self.assertEqual(captured.get('image'),
                         asset_row['id'] + '.png')
        self.assertEqual(captured['model_spec']['id'], 'video-h3')
        self.assertEqual(captured['model_id'], WAN_ID)
        # The captured frame lives in the hub workspace's uploads;
        # stage the same upload in this harness's workspace so the
        # branch's asset() check resolves it. The VALUE under test
        # is capture's own output, untouched.
        staged = self.folder / 'uploads' / captured['image']
        staged.write_bytes(
            (hub_store.folder(w) / 'uploads'
             / captured['image']).read_bytes())
        submitted = self.queue.enqueue(self.workspace, 'video',
                                       captured)
        self.queue.tick()
        row = self.wait_job(submitted['id'])
        self.assertEqual(self.residency.ensured, [WAN_ID])
        self.assertEqual(len(self.adapter.calls), 1)
        self.assertEqual(self.adapter.calls[0]['image'].size, (1, 1))
        self.assertEqual(row['status'], 'completed')
        # Testimony: despite the H3-shaped capture stamp, the
        # record states the EXECUTED task, spec and frame.
        self.assertEqual(row['task'], 'ti2v')
        self.assertEqual(row['model_spec']['id'], WAN_ID)
        self.assertEqual(row['image'], captured['image'])
        self.assertEqual(row['settings']['image'], captured['image'])
        self.assertEqual(row['settings']['seed'], 424242)


class WanEngineMismatchTests(WanVideoCase):
    """(b2) A row naming a model of ANOTHER route refuses by name
    at dispatch -- before any residency load (ensured stays
    empty) and before the start path runs (start/start_image
    provably uncalled) -- in both directions. Same-route rows are
    untouched: the Wan and legacy suites above are that proof."""

    def failed_row(self, submitted):
        return next(j for j in self.queue.doc['jobs']
                    if j['id'] == submitted['id'])

    def test_video_row_naming_sdxl_model_refuses_by_name(self):
        with mock.patch.object(studio.Studio, 'start') as start_mock, \
                mock.patch.object(
                    studio, 'prepare',
                    side_effect=AssertionError('prepare must not run')):
            submitted = self.queue.enqueue(
                self.workspace, 'video',
                {'owner': 'user', 'prompt': 'a clip', 'model_id': 'image-sdxl-realvis',
                 'seed': 424242})
            self.queue.tick()
        start_mock.assert_not_called()
        row = self.failed_row(submitted)
        self.assertEqual(row['status'], 'failed')
        message = row['message']
        # The refusal names the requested model, its engine, and
        # the row's engine.
        self.assertIn('image-sdxl-realvis', message)
        self.assertIn("catalog engine 'image-sdxl'", message)
        self.assertIn("not 'video' jobs", message)
        self.assertEqual(self.residency.ensured, [])
        self.assertEqual(self.adapter.calls, [])

    def test_image_row_naming_wan_model_refuses_by_name(self):
        with mock.patch.object(
                studio.Studio, 'start_image') as start_image_mock:
            submitted = self.queue.enqueue(
                self.workspace, 'image',
                {'owner': 'user', 'prompt': 'a portrait', 'model_id': WAN_ID,
                 'seed': 424242})
            self.queue.tick()
        # start_image is the Qwen Service's only door: uncalled
        # means the mirror fallthrough is closed before it.
        start_image_mock.assert_not_called()
        row = self.failed_row(submitted)
        self.assertEqual(row['status'], 'failed')
        message = row['message']
        self.assertIn(WAN_ID, message)
        self.assertIn("catalog engine 'video-wan'", message)
        self.assertIn("not 'image' jobs", message)
        self.assertEqual(self.residency.ensured, [])
        self.assertEqual(self.adapter.calls, [])


class WanSettleTests(WanVideoCase):
    """PR #86: the direct settle. A Wan finish failure settles
    the queue row from the finish thread -- no tick required --
    with the error text and a diagnostics line under the job's
    action GUID; a success does NOT direct-settle (the poll
    remains its settle, media carry included) and its polled
    settle now leaves the same kind of line."""

    def setUp(self):
        super().setUp()
        # The settle lines are emitted through call-time imports
        # of studio_diagnostics.LOG (settle_terminal and tick's
        # running branch both import it inside the function), so
        # a patched Diagnostics in a temp folder captures exactly
        # the lines under test.
        self.fake_log = Diagnostics(self.root / 'diag-logs')
        self.log_patch = mock.patch.object(
            studio_diagnostics, 'LOG', self.fake_log)
        self.log_patch.start()
        self.addCleanup(self.log_patch.stop)

    def queue_row(self, job_id):
        return next(j for j in self.queue.doc['jobs']
                    if j['id'] == job_id)

    def wait_queue_row(self, job_id, status, timeout=10):
        deadline = time.time() + timeout
        row = self.queue_row(job_id)
        while time.time() < deadline:
            row = self.queue_row(job_id)
            if row['status'] == status:
                return row
            time.sleep(0.05)
        self.fail('queue row %s never became %s; last: %r'
                  % (job_id, status, row))

    def settle_lines(self, fragment):
        return [e for e in self.fake_log.events()
                if e.get('component') == 'queue'
                and fragment in e.get('message', '')]

    def test_wan_failure_settles_the_row_without_a_tick(self):
        self.queue.residency = FakeResidency(FailingWanAdapter())
        submitted = self.queue.enqueue(
            self.workspace, 'video',
            {'owner': 'user', 'prompt': 'she turns to camera and smiles',
             'model_id': WAN_ID, 'images': ['frame.png'],
             'seed': 424242})
        self.queue.tick()  # the dispatch tick alone
        # No further tick runs in this test: any settle from here
        # is the finish thread's direct settle, not the poll.
        row = self.wait_queue_row(submitted['id'], 'failed')
        self.assertEqual(row['message'],
                         'boom: the fake adapter died')
        self.assertIn('finished', row)
        filed = self.wait_job(submitted['id'])
        self.assertEqual(filed['status'], 'failed')
        self.assertEqual(filed['message'],
                         'boom: the fake adapter died')
        lines = self.settle_lines('settled directly')
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]['job'], submitted['id'])
        self.assertEqual(lines[0]['action'], row['action'])
        self.assertTrue(row['action'])

    def test_wan_success_keeps_the_poll_settle(self):
        submitted = self.queue.enqueue(
            self.workspace, 'video',
            {'owner': 'user', 'prompt': 'she turns to camera and smiles',
             'model_id': WAN_ID, 'images': ['frame.png'],
             'seed': 424242})
        self.queue.tick()
        filed = self.wait_job(submitted['id'])
        self.assertEqual(filed['status'], 'completed')
        # The finish thread wrote job.json and did NOT settle:
        # the row is still in flight until the poll mirrors it.
        self.assertEqual(self.queue_row(submitted['id'])['status'],
                         'running')
        self.assertEqual(self.settle_lines('settled directly'), [])
        self.queue.tick()
        row = self.queue_row(submitted['id'])
        self.assertEqual(row['status'], 'completed')
        lines = self.settle_lines('settled from the job file')
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]['job'], submitted['id'])
        self.assertEqual(lines[0]['action'], row['action'])

    def test_settle_terminal_only_settles_rows_in_flight(self):
        submitted = self.queue.enqueue(
            self.workspace, 'video',
            {'owner': 'user', 'prompt': 'a clip', 'model_id': WAN_ID,
             'images': ['frame.png'], 'seed': 424242})
        # A queued row is not in flight: refused, untouched.
        self.assertFalse(self.queue.settle_terminal(
            submitted['id'], 'failed', 'too early'))
        self.assertEqual(self.queue_row(submitted['id'])['status'],
                         'queued')
        # An unknown id is refused the same way.
        self.assertFalse(self.queue.settle_terminal(
            'no-such-job', 'failed', 'x'))
        # In flight it settles exactly once; a duplicate call
        # finds a terminal row and refuses.
        row = self.queue_row(submitted['id'])
        row['status'] = 'running'
        self.assertTrue(self.queue.settle_terminal(
            submitted['id'], 'failed', 'direct', 3))
        self.assertEqual(row['status'], 'failed')
        self.assertEqual(row['message'], 'direct')
        self.assertEqual(row['elapsed'], 3)
        self.assertIn('finished', row)
        self.assertFalse(self.queue.settle_terminal(
            submitted['id'], 'failed', 'again'))
        self.assertEqual(row['message'], 'direct')


@unittest.skipUnless(REAL_PIL, 'frame execution needs a real Pillow')
class WanPeakTelemetryTests(WanVideoCase):
    """PR #89 Part E: the Wan finish path files the generation
    window's peak VRAM as peak_vram_mib on the job record --
    success AND failure alike (the read lives in the finally,
    before the record is written) -- measured against a stubbed
    CUDA counter: reset immediately before generate_segment,
    read once at the end. In a posture with no measurable
    counter (no torch, no CUDA) the field is simply ABSENT and
    the job is unaffected: telemetry never fails a job. The gap
    this closes: before PR #89 no Wan record carried any peak,
    so the catalog's 6,800 MiB admission bound had never met a
    measurement; the acceptance job's filed number is the
    bound's first real check.

    The honesty fix (Kavya's review of the first cut): filing
    every non-None read filed LIES -- her probe drove the real
    finish path with an adapter that raises before any CUDA
    allocation and a counter reading 0, and the record filed
    peak_vram_mib: 0; a failed reset likewise let a stale
    baseline through, because the reset's outcome was
    discarded. The rule now: a peak is filed only when the
    reset succeeded AND the window provably did CUDA work --
    the counter advanced past its post-reset baseline, or the
    adapter's progress signal fired. The cases below pin each
    branch: advance-then-succeed, advance-then-fail and
    advance-then-cancel file the real number; failure before
    any CUDA work, a reading that never leaves the baseline,
    and a failed reset over a stale counter file NOTHING."""

    BASELINE_MIB = 2000
    PEAK_MIB = 6500

    def stub_cuda_counter(self, baseline_mib=None,
                          fail_reset=False, stale_mib=None):
        # A stateful stand-in for the torch.cuda peak counter,
        # shaped like the real one: the card already holds the
        # residency baseline when the window opens; a
        # successful reset returns the window peak to that
        # baseline; work inside the window raises it (the
        # allocating adapters below). A FAILED reset leaves
        # whatever stale peak a previous window left behind.
        # Returns (state, events): state['peak'] is the
        # counter in bytes; events records the helper calls
        # in order.
        if baseline_mib is None:
            baseline_mib = self.BASELINE_MIB
        state = {'peak': (stale_mib if stale_mib is not None
                          else baseline_mib) * 1048576}
        events = []

        def reset():
            events.append('reset')
            if fail_reset:
                raise RuntimeError('counter reset refused')
            state['peak'] = baseline_mib * 1048576

        def read():
            events.append('read')
            return state['peak']

        cuda = SimpleNamespace(
            is_available=lambda: True,
            reset_peak_memory_stats=reset,
            max_memory_allocated=read)
        patcher = mock.patch.dict(
            sys.modules, {'torch': SimpleNamespace(cuda=cuda)})
        patcher.start()
        self.addCleanup(patcher.stop)
        return state, events

    def allocating_adapter(self, state, fail=False):
        # A RecordingWanAdapter whose generation does the CUDA
        # work the counter exists to measure: it raises the
        # window peak to PEAK_MIB, then returns (or dies).
        peak_bytes = self.PEAK_MIB * 1048576

        class AllocatingWanAdapter(RecordingWanAdapter):
            def generate_segment(self, **kwargs):
                self.calls.append(kwargs)
                state['peak'] = max(state['peak'], peak_bytes)
                if fail:
                    raise RuntimeError('boom after allocating')
                return ['frame-0']

        return AllocatingWanAdapter()

    def submit(self):
        submitted = self.queue.enqueue(
            self.workspace, 'video',
            {'owner': 'user', 'prompt': 'she turns to camera and smiles',
             'model_id': WAN_ID, 'images': ['frame.png'],
             'seed': 424242})
        self.queue.tick()
        return submitted

    def test_success_files_the_peak(self):
        state, events = self.stub_cuda_counter()
        self.queue.residency = FakeResidency(
            self.allocating_adapter(state))
        submitted = self.submit()
        filed = self.wait_job(submitted['id'])
        self.assertEqual(filed['status'], 'completed')
        self.assertEqual(filed['peak_vram_mib'], self.PEAK_MIB)
        # The window discipline: one reset, the baseline read,
        # the final read -- in that order, around this
        # generation only.
        self.assertEqual(events, ['reset', 'read', 'read'])

    def test_failure_files_the_peak_too(self):
        state, events = self.stub_cuda_counter()
        self.queue.residency = FakeResidency(
            self.allocating_adapter(state, fail=True))
        submitted = self.submit()
        filed = self.wait_job(submitted['id'])
        self.assertEqual(filed['status'], 'failed')
        self.assertEqual(filed['peak_vram_mib'], self.PEAK_MIB)
        self.assertEqual(events, ['reset', 'read', 'read'])

    def test_failure_before_any_cuda_files_nothing(self):
        # Kavya's probe, as a test: the adapter raises before
        # any CUDA allocation and the counter sits at 0. The
        # first cut filed peak_vram_mib: 0 here -- a number the
        # job never made. Now: no advance past the baseline, no
        # progress signal, no field.
        state, events = self.stub_cuda_counter(baseline_mib=0)
        self.queue.residency = FakeResidency(FailingWanAdapter())
        submitted = self.submit()
        filed = self.wait_job(submitted['id'])
        self.assertEqual(filed['status'], 'failed')
        self.assertNotIn('peak_vram_mib', filed)

    def test_reading_that_never_leaves_baseline_files_nothing(self):
        # A completed generation whose counter never advances
        # past the post-reset baseline made no measurement
        # this window: the baseline is residency, not this
        # job's peak, and filing it would bill the load to
        # the job.
        state, events = self.stub_cuda_counter()
        submitted = self.submit()
        filed = self.wait_job(submitted['id'])
        self.assertEqual(filed['status'], 'completed')
        self.assertNotIn('peak_vram_mib', filed)

    def test_failed_reset_files_nothing(self):
        # The reset raised, so the counter still holds a stale
        # peak from a previous window (7,000 MiB) -- higher
        # than anything this job does. The first cut discarded
        # the reset's outcome and filed the stale number; now
        # a failed reset files nothing, and the job itself is
        # unaffected: telemetry never fails a job.
        state, events = self.stub_cuda_counter(
            fail_reset=True, stale_mib=7000)
        self.queue.residency = FakeResidency(
            self.allocating_adapter(state))
        submitted = self.submit()
        filed = self.wait_job(submitted['id'])
        self.assertEqual(filed['status'], 'completed')
        self.assertNotIn('peak_vram_mib', filed)

    def test_cancelled_with_real_peak_files_it(self):
        # The cancel path files too: the REAL adapter runs a
        # stepping pipe that does the window's CUDA work, the
        # queue cancel lands mid-generation, and the record
        # carries the real peak beside its 'cancelled' status.
        state, events = self.stub_cuda_counter()
        # The real adapter's seed path also touches torch:
        # lend the counter stub the WanCancelTests Generator.
        class FakeGenerator:
            def __init__(self, device=None):
                self.device = device

            def manual_seed(self, seed):
                self.seed = seed
                return self

        sys.modules['torch'].Generator = FakeGenerator
        peak_bytes = self.PEAK_MIB * 1048576

        class AllocatingPipe(SteppingWanPipe):
            def __call__(self, **kwargs):
                state['peak'] = max(state['peak'], peak_bytes)
                return super().__call__(**kwargs)

        pipe = AllocatingPipe(steps=60, delay=0.05)
        self.queue.residency = FakeResidency(
            SteppingWanAdapter(pipe))
        submitted = self.submit()
        self.assertTrue(pipe.started.wait(10))
        deadline = time.time() + 10
        while pipe.completed < 2 and time.time() < deadline:
            time.sleep(0.01)
        self.assertGreaterEqual(pipe.completed, 2)
        self.queue.action({'id': submitted['id'],
                           'action': 'cancel'})
        filed = self.wait_job(submitted['id'])
        self.assertEqual(filed['status'], 'cancelled')
        self.assertEqual(filed['peak_vram_mib'], self.PEAK_MIB)

    def test_no_counter_no_field_no_harm(self):
        # torch present but carrying no cuda surface at all:
        # the helpers must tolerate it (the WanCancelTests torch
        # stub has the same shape) and the job completes with
        # the field absent.
        patcher = mock.patch.dict(
            sys.modules, {'torch': SimpleNamespace()})
        patcher.start()
        self.addCleanup(patcher.stop)
        submitted = self.submit()
        filed = self.wait_job(submitted['id'])
        self.assertEqual(filed['status'], 'completed')
        self.assertNotIn('peak_vram_mib', filed)


class SteppingWanPipe:
    """The pipeline's step cadence as a stand-in: invokes the
    call's callback_on_step_end once per step (the pinned
    classes' own mechanism), pausing between steps so a cancel
    can land mid-generation, and counts the callbacks that
    returned -- a raise inside the callback unwinds the call
    before the count moves, as in the real denoising loop."""

    def __init__(self, steps=30, delay=0.05):
        self.steps = steps
        self.delay = delay
        self.completed = 0
        self.started = threading.Event()

    def __call__(self, **kwargs):
        callback = kwargs.get('callback_on_step_end')
        self.started.set()
        for index in range(self.steps):
            if callback is not None:
                callback(self, index, None, {'latents': None})
            self.completed += 1
            if self.delay:
                time.sleep(self.delay)
        return SimpleNamespace(frames=[['frame-0']])


class GatedWanPipe:
    """PR #89 (Item 5): the step cadence under the TEST's
    control. The pipe parks at every step boundary on a
    test-owned gate: it announces the boundary it is parked at
    (by step index, under a condition), then blocks until the
    test releases that step. A cancel issued while the pipe is
    parked is issued at a KNOWN boundary, and the adapter's
    callback must raise at that same boundary when the step is
    released. The pre-#89 cancel test shaped its window as
    step counts and wall-clock margins (60 steps x 50ms,
    cancel a few steps in, the rest of the run as margin) and
    flaked under load twice on record: under enough load the
    margin is not a mechanism. Here the gate is the mechanism;
    the step count only bounds how far the generation COULD
    run, never when the cancel lands. Parking is observed by
    index, not by a bare event, so the test can never run
    ahead of the pipe: wait_parked(n) returns only once steps
    0..n-1 have completed and the pipe sits at boundary n."""

    def __init__(self, steps=10):
        self.steps = steps
        self.completed = 0
        self.started = threading.Event()
        self._cond = threading.Condition()
        self._parked_at = -1  # step index parked at; -1 = moving
        self._released = -1   # highest step index released

    def __call__(self, **kwargs):
        callback = kwargs.get('callback_on_step_end')
        self.started.set()
        for index in range(self.steps):
            with self._cond:
                self._parked_at = index
                self._cond.notify_all()
                while self._released < index:
                    self._cond.wait()
                self._parked_at = -1
            if callback is not None:
                callback(self, index, None, {'latents': None})
            self.completed += 1
        return SimpleNamespace(frames=[['frame-0']])

    def wait_parked(self, index, timeout=10):
        """Block until the pipe is parked at step `index`'s
        boundary (steps before it have completed)."""
        deadline = time.time() + timeout
        with self._cond:
            while self._parked_at != index:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise AssertionError(
                        'pipe never parked at step %d' % index)
                self._cond.wait(remaining)

    def release_through(self, index):
        """Release the pipe's step `index` (and any before it
        not yet released)."""
        with self._cond:
            self._released = max(self._released, index)
            self._cond.notify_all()


class SteppingWanAdapter(WanAdapter):
    """The REAL WanAdapter -- generate_segment, the step
    callback, the abort event, the progress hook are all the
    production code under test -- with only the export seam
    faked, in the RecordingWanAdapter pattern above."""

    def __init__(self, pipe):
        super().__init__()
        self.pipe = pipe
        self.loaded = WAN_ID
        self.pipeline_class = 'WanImageToVideoPipeline'

    def write_segment(self, frames, folder, fps=None):
        target = Path(folder) / 'video.mp4'
        target.write_bytes(b'fake-wan-segment')
        return str(target)


@unittest.skipUnless(REAL_PIL, 'frame execution needs a real Pillow')
class WanCancelTests(WanVideoCase):
    """PR #88: the heartbeat and the throat, at the Studio
    level. Before PR #88 a Wan job wrote NO progress records
    (its row wore the phase() default, 'Starting local
    engine', for its whole life) and queue cancel could not
    reach it at all: Studio.cancel acted only on the H3
    subprocess handle, which is None for an in-process Wan
    job, so the row wore 'cancelling' forever. These tests
    drive the REAL queue cancel branch into the REAL
    Studio.cancel and the REAL adapter: the only stand-ins
    are the residency seam (FakeResidency) and the pipe's
    step cadence (SteppingWanPipe for progress, the
    test-gated GatedWanPipe for cancel, PR #89)."""

    def setUp(self):
        super().setUp()
        self.fake_log = Diagnostics(self.root / 'diag-logs')
        self.log_patch = mock.patch.object(
            studio, 'LOG', self.fake_log)
        self.log_patch.start()
        self.addCleanup(self.log_patch.stop)
        # The REAL adapter builds the job's seed generator from
        # torch; the bare test env has none. The stand-in covers
        # exactly the surface generate_segment touches
        # (Generator(device).manual_seed) -- the model_swap
        # suite's FakeGenerator pattern.
        class FakeGenerator:
            def __init__(self, device=None):
                self.device = device

            def manual_seed(self, seed):
                self.seed = seed
                return self

        self.torch_patch = mock.patch.dict(
            sys.modules,
            {'torch': SimpleNamespace(Generator=FakeGenerator)})
        self.torch_patch.start()
        self.addCleanup(self.torch_patch.stop)

    def queue_row(self, job_id):
        return next(j for j in self.queue.doc['jobs']
                    if j['id'] == job_id)

    def wait_queue_status(self, job_id, status, timeout=10):
        deadline = time.time() + timeout
        row = self.queue_row(job_id)
        while time.time() < deadline:
            row = self.queue_row(job_id)
            if row['status'] == status:
                return row
            time.sleep(0.05)
        self.fail('queue row %s never became %s; last: %r'
                  % (job_id, status, row))

    def submit(self, pipe):
        self.queue.residency = FakeResidency(
            SteppingWanAdapter(pipe))
        submitted = self.queue.enqueue(
            self.workspace, 'video',
            {'owner': 'user', 'prompt': 'she turns to camera and smiles',
             'model_id': WAN_ID, 'images': ['frame.png'],
             'seed': 424242})
        self.queue.tick()
        return submitted

    def test_wan_progress_lands_in_the_events_log(self):
        pipe = SteppingWanPipe(steps=3, delay=0)
        submitted = self.submit(pipe)
        row = self.wait_job(submitted['id'])
        self.assertEqual(row['status'], 'completed')
        self.assertEqual(pipe.completed, 3)
        progress = [e['message'] for e in self.fake_log.events()
                    if e.get('job') == submitted['id']
                    and e.get('component') == 'video'
                    and 'Wan generation progress' in
                    e.get('message', '')]
        self.assertTrue(any('pipeline call started' in m
                            for m in progress), progress)
        for step in (1, 2, 3):
            self.assertTrue(
                any(('denoising step %d/3' % step) in m
                    for m in progress), progress)
        self.assertTrue(any('pipeline call returned' in m
                            for m in progress), progress)
        # The hook was this job's: the resident adapter does
        # not keep it after the finish.
        self.assertIsNone(
            self.queue.residency.adapter.progress)

    def test_queue_cancel_reaches_the_wan_generation(self):
        # PR #89 (Item 5): gated, not timed. The test walks the
        # generation to a known step boundary, issues the
        # cancel while the pipe is parked there, then releases
        # the step: the adapter's callback raises at exactly
        # that boundary, and exactly the released steps have
        # completed -- no wall-clock window anywhere.
        pipe = GatedWanPipe(steps=10)
        submitted = self.submit(pipe)
        self.assertTrue(pipe.started.wait(10))
        for index in range(3):
            pipe.wait_parked(index)
            pipe.release_through(index)
        # Parked at the fourth boundary: exactly 3 steps done,
        # and the generation can advance no further until the
        # test releases it.
        pipe.wait_parked(3)
        self.assertEqual(pipe.completed, 3)
        # The real cancel branch: queue action -> Studio.
        # cancel() -> the resident adapter's abort event.
        self.queue.action({'id': submitted['id'],
                           'action': 'cancel'})
        pipe.release_through(3)
        row = self.wait_job(submitted['id'])
        self.assertEqual(row['status'], 'cancelled')
        self.assertIn('step boundary', row['message'])
        # The generation unwound at the boundary the cancel was
        # issued at: still exactly 3 completed steps.
        self.assertEqual(pipe.completed, 3)
        # And the queue row settled 'cancelled' from the
        # finish thread: no further tick has run in this test.
        qrow = self.wait_queue_status(submitted['id'],
                                      'cancelled')
        self.assertIn('finished', qrow)


class WanLegacyGoldenTests(WanVideoCase):
    """(d) A model-less video job keeps the legacy prepare() path
    byte-identically: the settings start() files for it equal
    prepare()'s own output for the same payload, golden-style."""

    def test_model_less_video_keeps_prepare_settings(self):
        payload = {'owner': 'user', 'prompt': 'a quiet lake at dawn', 'seed': 777,
                   'model_spec': {'id': 'video-h3',
                                  'name': 'VDN-H3 (legacy)'}}
        golden_folder = self.root / 'golden'
        golden_folder.mkdir()
        _, expected = studio.prepare(dict(payload), golden_folder)
        self.assertEqual(expected['task'], 't2va')
        try:
            # CREATE_NO_WINDOW is a Windows-only subprocess constant
            # the legacy start path references directly; lend it to
            # non-Windows test hosts so the launch attempt itself
            # (not the constant) is what fails there.
            with mock.patch.object(subprocess, 'CREATE_NO_WINDOW', 0,
                                   create=True):
                self.app.start(dict(payload, _queued_id='d' * 32))
        except OSError:
            # The legacy engine executable does not exist in the
            # test environment: start() files the job (with the
            # prepare settings) and fails the launch -- the filed
            # record is the evidence under test either way.
            pass
        row = json.loads((self.folder / 'jobs' / ('d' * 32)
                          / 'job.json').read_text(encoding='utf-8'))
        self.assertEqual(row['settings'], expected)
        self.assertEqual(row['settings']['task'], 't2va')
        self.assertEqual(row['settings']['model_spec']['id'],
                         'video-h3')
        # No Wan testimony leaks into a legacy record.
        self.assertNotIn('task', {k: v for k, v in row.items()
                                  if k != 'settings'})


class HopLoraPipe:
    """A recording pipe for the Wan LoRA hop: the LoRA surface
    plus a plain call returning one frame list."""

    def __init__(self):
        self.calls = []

    def load_lora_weights(self, path, adapter_name=None):
        self.calls.append(('load', path, adapter_name))

    def set_adapters(self, names, adapter_weights=None):
        self.calls.append(('set', list(names),
                           list(adapter_weights or [])))

    def unload_lora_weights(self):
        self.calls.append(('unload',))

    def __call__(self, **kwargs):
        self.calls.append(('call',))
        return SimpleNamespace(frames=[['frame']])


@unittest.skipUnless(REAL_PIL, 'frame execution needs a real Pillow')
class WanLoraHopTests(WanVideoCase):
    """PR #118, the full hop: a Wan job naming a catalog LoRA
    dispatches through the real queue and Studio, the REAL
    WanAdapter loads it onto the recording pipe at the job's
    scale and unloads it after, and the job record names the
    LoRA, its scale and the verified SHA."""

    def setUp(self):
        super().setUp()
        # The REAL adapter builds the job's seed generator from
        # torch; the bare test env has none. The stand-in covers
        # exactly that surface (the WanCancelTests pattern).
        class FakeGenerator:
            def __init__(self, device=None):
                self.device = device

            def manual_seed(self, seed):
                self.seed = seed
                return self

        self.torch_patch = mock.patch.dict(
            sys.modules,
            {'torch': SimpleNamespace(Generator=FakeGenerator)})
        self.torch_patch.start()
        self.addCleanup(self.torch_patch.stop)
        self.pipe = HopLoraPipe()
        self.residency.adapter = SteppingWanAdapter(self.pipe)
        import hashlib
        body = b'wan-lora-bytes'
        lora_file = self.root / 'lusty-5b.safetensors'
        lora_file.write_bytes(body)
        self.entry = {'id': 'lusty-5b', 'name': 'lusty-5b',
                      'path': str(lora_file), 'bytes': len(body),
                      'sha256': hashlib.sha256(body).hexdigest(),
                      'source': 'external',
                      'arch': 'wan22_ti2v_5b'}
        root = self.queue.training.root
        root.mkdir(parents=True, exist_ok=True)
        (root / 'catalog.json').write_text(
            json.dumps([self.entry]), encoding='utf-8')

    def test_wan_lora_job_rides_and_records(self):
        submitted = self.queue.enqueue(
            self.workspace, 'video',
            dict(owner='user', prompt='a clip', model_id=WAN_ID,
                 image='frame.png', seed=7, lora='lusty-5b',
                 lora_scale=1.0))
        self.queue.tick()
        row = self.wait_job(submitted['id'])
        self.assertEqual(row['status'], 'completed')
        self.assertEqual(
            self.pipe.calls,
            [('load', self.entry['path'], 'job_lora'),
             ('set', ['job_lora'], [1.0]),
             ('call',),
             ('unload',)])
        self.assertEqual(row['lora'], 'lusty-5b')
        self.assertEqual(row['lora_scale'], 1.0)
        self.assertEqual(row['lora_sha256'], self.entry['sha256'])


if __name__ == '__main__':
    unittest.main()
