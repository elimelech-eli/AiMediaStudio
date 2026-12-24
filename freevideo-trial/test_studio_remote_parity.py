"""PR #71 tests: remote submission parity for engine routes.

Real HTTP against the real Handler, following test_studio.py's server
pattern (as in test_studio_audit_activity's GuardHttpTests). The only
stand-ins sit BELOW the route: a recording hub/queue, so no GPU work
happens -- the gate, the route table and the enqueue hand-off under
test are the production ones.

The remote posture exercised is the connector's: Tailscale Serve
terminates HTTPS on the MagicDNS name and proxies to the local
listener, so a remote request arrives on the local server carrying
the Serve identity headers (see Handler.serve_request). The video
submission route (/api/generate) must cross that door exactly like
the image route (/api/image/generate) always has; the one documented
local-only route (/api/folder, an OS shell action) must keep
refusing; local submission must not move.
"""
import http.client, json, tempfile, threading, unittest
import importlib.util, sys, types
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


def _pil_absent():
    try:
        return importlib.util.find_spec('PIL') is None
    except (ImportError, ValueError):
        return True


if _pil_absent():
    # The node-tests CI job's bare python has no Pillow, but importing
    # the real studio pulls it in transitively (studio_attachments
    # does `from PIL import Image, ImageOps` at module level), so the
    # suite died at import there while passing everywhere PIL exists.
    # Install a minimal stand-in for the import only, in the spirit of
    # test_image_refine.py's scoped PIL stub: studio_attachments uses
    # Image/ImageOps solely inside its thumbnail helper, which these
    # tests never call (no uploads are exercised), and the real PIL is
    # used untouched whenever it is present.
    _pil = types.ModuleType('PIL')
    _pil.Image = types.ModuleType('PIL.Image')
    _pil.ImageOps = types.ModuleType('PIL.ImageOps')
    sys.modules.setdefault('PIL', _pil)
    sys.modules.setdefault('PIL.Image', _pil.Image)
    sys.modules.setdefault('PIL.ImageOps', _pil.ImageOps)

import studio

TOKEN = '<MASKED_SECRET_001>'
GATE_HOST = 'gate.example.ts.net:8443'
TAILNET_SOURCE = '100.64.0.5'


class FakeQueue:
    def __init__(self):
        self.enqueued = []

    def enqueue(self, workspace, engine, value):
        self.enqueued.append((workspace, engine, dict(value)))
        return {'id': 'b' * 32, 'status': 'queued', 'engine': engine}

    def protected_owners(self):
        return set()


class FakeStore:
    def __init__(self):
        self.pins = set()

    def get(self, workspace):
        return {'archived': False, 'deleted': False}


class FakeConversations:
    def busy(self, workspace=None):
        return False


class FakeStudio:
    def __init__(self, directory):
        self.workspace_id = 'free-work'
        self.directory = directory


class FakeHub:
    """The hub surface workspace_POST touches for generate routes."""

    def __init__(self, directory):
        self.queue = FakeQueue()
        self.store = FakeStore()
        self.conversations = FakeConversations()
        self.instances = {}
        self.reserved = False
        self._studio = FakeStudio(directory)

    @contextmanager
    def admission(self, path, workspace=None):
        yield

    def capture(self, workspace, engine, value):
        return value

    def studio(self, workspace):
        return self._studio


class RemoteParityHttpTests(unittest.TestCase):
    def setUp(self):
        # freevideo-trial/tmp is gitignored and absent in a fresh
        # checkout; create it deterministically (PR #53/#54 lesson).
        (studio.ROOT / 'tmp').mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=studio.ROOT / 'tmp')
        self.root = Path(self.temp.name)
        self.hub = FakeHub(str(self.root))
        self.config = [
            patch.object(studio, 'REMOTE_ENABLE', True),
            patch.object(studio, 'REMOTE_TOKEN', TOKEN),
            patch.object(studio, 'REMOTE_BIND', '100.64.0.1'),
            patch.object(studio, 'REMOTE_HOST', 'gate.example.ts.net'),
            patch.object(studio, 'REMOTE_SERVE_PORT', '8443'),
            patch.object(studio, 'REMOTE_ALLOW_IPS', set()),
            patch.object(studio, 'REMOTE_WORKSPACES', set()),
        ]
        for p in self.config:
            p.start()
        self.server = studio.ThreadingHTTPServer(('127.0.0.1', 0),
                                                 studio.Handler)
        self.server.remote = False  # Serve proxies to the local listener
        self.server.hub = self.hub
        self.server.studio = self.hub._studio
        self.port = self.server.server_address[1]
        self.port_patch = patch.object(studio, 'PORT', self.port)
        self.port_patch.start()
        threading.Thread(target=self.server.serve_forever,
                         daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.port_patch.stop()
        for p in self.config:
            p.stop()
        self.temp.cleanup()

    def post(self, path, body, headers):
        conn = http.client.HTTPConnection('127.0.0.1', self.port,
                                          timeout=30)
        conn.request('POST', path, body=json.dumps(body),
                     headers=headers)
        response = conn.getresponse()
        payload = response.read()
        status = response.status
        conn.close()
        return status, json.loads(payload) if payload else {}

    def remote_headers(self, source=TAILNET_SOURCE, bearer=True):
        headers = {'Host': GATE_HOST,
                   'Tailscale-User-Login': 'eli',
                   'X-Forwarded-For': source,
                   'Content-Type': 'application/json'}
        if bearer:
            headers['Authorization'] = 'Bearer ' + TOKEN
        return headers

    def test_remote_video_generate_accepted_and_enqueued(self):
        body = {'prompt': 'a neon-lit dive bar, slow push-in',
                'images': ['start-frame.png'],
                'model_id': 'video-wan22-ti2v-5b', 'seed': 424242}
        status, payload = self.post('/api/generate', body,
                                    self.remote_headers())
        self.assertEqual(status, 202, payload)
        self.assertEqual(payload.get('status'), 'queued')
        self.assertEqual(self.hub.queue.enqueued,
                         [('free-work', 'video', body)])

    def test_remote_image_generate_accepted_parity_anchor(self):
        body = {'prompt': 'a portrait', 'model_id': 'image-sdxl-realvis',
                'seed': 424242}
        status, payload = self.post('/api/image/generate', body,
                                    self.remote_headers())
        self.assertEqual(status, 202, payload)
        self.assertEqual(self.hub.queue.enqueued,
                         [('free-work', 'image', body)])

    def test_remote_local_only_route_still_refused(self):
        status, payload = self.post('/api/folder', {},
                                    self.remote_headers())
        self.assertEqual(status, 403, payload)
        self.assertEqual(payload.get('error'), 'Not available remotely')
        self.assertEqual(self.hub.queue.enqueued, [])

    def test_remote_video_without_bearer_rejected(self):
        status, payload = self.post(
            '/api/generate', {'prompt': 'x'},
            self.remote_headers(source='100.64.0.6', bearer=False))
        self.assertEqual(status, 401, payload)
        self.assertEqual(payload.get('error'), 'Unauthorized')
        self.assertEqual(self.hub.queue.enqueued, [])

    def test_local_video_generate_unchanged(self):
        headers = {'X-Studio-Token': studio.TOKEN,
                   'Origin': 'http://127.0.0.1:%d' % self.port,
                   'Content-Type': 'application/json'}
        body = {'prompt': 'a neon-lit dive bar, slow push-in',
                'images': ['start-frame.png'],
                'model_id': 'video-wan22-ti2v-5b', 'seed': 424242}
        status, payload = self.post('/api/generate', body, headers)
        self.assertEqual(status, 202, payload)
        self.assertEqual(self.hub.queue.enqueued,
                         [('free-work', 'video', body)])


class EngineParitySetTests(unittest.TestCase):
    def test_engine_submit_paths_are_remote_allowed_as_a_set(self):
        self.assertEqual(studio.ENGINE_SUBMIT_PATHS,
                         {'/api/generate', '/api/image/generate',
                          '/api/voice/start'})
        self.assertTrue(studio.ENGINE_SUBMIT_PATHS
                        <= studio.REMOTE_POST_PATHS)

    def test_documented_local_only_exception_stays_out(self):
        self.assertNotIn('/api/folder', studio.REMOTE_POST_PATHS)


if __name__ == '__main__':
    unittest.main()
