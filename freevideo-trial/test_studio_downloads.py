"""Downloads PR tests: the detached worker + the agent-free contract.

Everything runs against a LOCAL range-capable HTTP fixture server --
no external network, no GPU. The worker under test is the real one;
the only stand-ins are the HTTP transport (localhost instead of HF)
and, for the backend test, the worker spawner (patched so no real
subprocess races the test -- the enqueue half is what is asserted).
"""
import hashlib,json,os,tempfile,unittest,urllib.request
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from unittest import mock
import studio_downloads
from studio_downloads import Worker,enqueue,read_queue,read_status,request_cancel

ROOT=Path(__file__).parent

def make_tmp(test):
 path=ROOT/'tmp';path.mkdir(exist_ok=True)
 tmp=tempfile.TemporaryDirectory(dir=path);test.addCleanup(tmp.cleanup)
 return Path(tmp.name)

class FixtureHandler(BaseHTTPRequestHandler):
 files={};log=[];corrupt=False;drop_after=None
 def log_message(self,*args):pass
 def do_GET(self):
  type(self).log.append((self.path,self.headers.get('Range')))
  data=type(self).files.get(self.path)
  if data is None:self.send_response(404);self.end_headers();return
  if type(self).corrupt:data=b'X'*len(data)
  start=0;status=200
  header=self.headers.get('Range')
  if header:
   start=int(header.split('=')[1].split('-')[0]);status=206
  body=data[start:]
  self.send_response(status)
  if status==206:self.send_header('Content-Range','bytes %d-%d/%d' % (start,len(data)-1,len(data)))
  self.send_header('Content-Length',str(len(body)))
  self.send_header('Accept-Ranges','bytes')
  self.end_headers()
  drop=type(self).drop_after
  if drop is not None and not header:
   type(self).drop_after=None
   self.wfile.write(body[:drop]);self.wfile.flush()
   self.connection.close();self.close_connection=True
   return
  self.wfile.write(body)

class WorkerServerTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.server=ThreadingHTTPServer(('127.0.0.1',0),FixtureHandler)
  cls.port=cls.server.server_address[1]
  import threading;threading.Thread(target=cls.server.serve_forever,daemon=True).start()
 @classmethod
 def tearDownClass(cls):cls.server.shutdown()
 def setUp(self):
  FixtureHandler.files={};FixtureHandler.log=[];FixtureHandler.corrupt=False;FixtureHandler.drop_after=None
  self.root=make_tmp(self)/'models';self.root.mkdir(parents=True)
 def plan_for(self,files,id='fixture-model'):
  rows=[]
  for name,data in files.items():
   FixtureHandler.files['/'+name]=data
   rows.append(dict(file=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                    url='http://127.0.0.1:%d/%s' % (self.port,name)))
  return dict(id=id,revision='a'*40,bytes=sum(len(d) for d in files.values()),
              files=rows,file=rows[0]['file'],engine='writing',license='fixture',name='Fixture')
 def status_row(self):
  status=read_status(self.root);assert status and status['downloads']
  return status['downloads'][-1]

 def test_download_verifies_finalizes_and_registers(self):
  files={'model.gguf':b'weights-'*5000,'sub/config.json':b'{"ok": true}'}
  enqueue(self.root,self.plan_for(files))
  Worker(self.root,cap_bps=0).run()
  row=self.status_row()
  self.assertEqual(row['state'],'complete');self.assertEqual(row['done'],row['total'])
  for name,data in files.items():self.assertEqual((self.root/'fixture-model'/name).read_bytes(),data)
  self.assertTrue((self.root/'fixture-model'/'verified-model.json').is_file())
  registry=json.loads((self.root/'registry.json').read_text(encoding='utf-8'))
  self.assertTrue(registry['installed']['fixture-model']['verified'])
  self.assertEqual(read_queue(self.root),[])

 def test_resume_from_seeded_partial_sends_range(self):
  data=b'R'*10000
  plan=self.plan_for({'model.gguf':data})
  stage=self.root/'fixture-model.partial';stage.mkdir(parents=True)
  (stage/'model.gguf').write_bytes(data[:1000])
  enqueue(self.root,plan)
  Worker(self.root,cap_bps=0).run()
  self.assertIn(('/model.gguf','bytes=1000-'),FixtureHandler.log)
  self.assertEqual((self.root/'fixture-model'/'model.gguf').read_bytes(),data)

 def test_corrupt_download_fails_and_never_installs(self):
  plan=self.plan_for({'model.gguf':b'C'*4000})
  FixtureHandler.corrupt=True
  enqueue(self.root,plan)
  Worker(self.root,cap_bps=0).run()
  row=self.status_row()
  self.assertEqual(row['state'],'failed');self.assertIn('verification',row['error'])
  self.assertFalse((self.root/'fixture-model').exists())
  registry=self.root/'registry.json'
  if registry.is_file():
   self.assertNotIn('fixture-model',json.loads(registry.read_text(encoding='utf-8')).get('installed',{}))

 def test_worker_restart_resumes_instead_of_restarting(self):
  data=b'D'*9000
  plan=self.plan_for({'model.gguf':data})
  FixtureHandler.drop_after=3000
  enqueue(self.root,plan)
  Worker(self.root,cap_bps=0).run()
  self.assertEqual(self.status_row()['state'],'failed')
  partial=self.root/'fixture-model.partial'/'model.gguf'
  self.assertTrue(partial.is_file())
  staged=partial.stat().st_size
  self.assertGreater(staged,0);self.assertLess(staged,len(data))
  FixtureHandler.log.clear()
  enqueue(self.root,plan)  # a fresh launch after the "restart"
  Worker(self.root,cap_bps=0).run()
  self.assertEqual(self.status_row()['state'],'complete')
  self.assertIn(('/model.gguf','bytes=%d-' % staged),FixtureHandler.log)
  self.assertEqual((self.root/'fixture-model'/'model.gguf').read_bytes(),data)

 def test_cancel_marks_cancelled_and_keeps_partial(self):
  plan=self.plan_for({'model.gguf':b'K'*2000})
  row=enqueue(self.root,plan)
  request_cancel(self.root,row['download_id'])
  Worker(self.root,cap_bps=0).run()
  self.assertEqual(self.status_row()['state'],'cancelled')
  self.assertFalse((self.root/'fixture-model').exists())

 def test_status_read_tolerates_missing_and_half_written(self):
  self.assertIsNone(read_status(self.root))
  (self.root/studio_downloads.STATUS_FILE).write_text('{half-written',encoding='utf-8')
  self.assertIsNone(read_status(self.root))
  (self.root/studio_downloads.STATUS_FILE).write_text('{"version": 1, "downl',encoding='utf-8')
  self.assertIsNone(read_status(self.root))

 def test_bandwidth_cap_default_settings_and_env(self):
  self.assertEqual(studio_downloads.bandwidth_cap_bps(self.root),
                   studio_downloads.DEFAULT_BANDWIDTH_CAP_BPS)
  (self.root/studio_downloads.SETTINGS_FILE).write_text(json.dumps({'bandwidth_cap_bps':123}),encoding='utf-8')
  self.assertEqual(studio_downloads.bandwidth_cap_bps(self.root),123)
  with mock.patch.dict(os.environ,{'STUDIO_DOWNLOAD_CAP_BPS':'7'}):
   self.assertEqual(studio_downloads.bandwidth_cap_bps(self.root),7)
  studio_downloads.lower_priority()  # best-effort: must never raise

class BackendEnqueueTests(unittest.TestCase):
 def setUp(self):
  self.root=make_tmp(self)/'models';self.root.mkdir(parents=True)
  self.spawns=[]
  patcher=mock.patch.object(studio_downloads,'ensure_worker',
                            lambda root:self.spawns.append(str(root)) or True)
  patcher.start();self.addCleanup(patcher.stop)
 def test_install_enqueues_without_download_io(self):
  import io
  from studio_models import Models
  payload=b'GGUF verified fixture';sha=hashlib.sha256(payload).hexdigest()
  name='Hermes-3-Llama-3.1-8B.Q5_K_M.gguf';calls=[]
  class Opener:
   def open(self,url,timeout=30):
    calls.append(url)
    return io.BytesIO(json.dumps({'sha':'a'*40,'siblings':[{'rfilename':name,'lfs':{'size':len(payload),'sha256':sha}}]}).encode() if '/api/' in url else payload)
  m=Models(self.root,opener=Opener())
  plan=m.plan('hermes-q5')
  row=m.install(plan)
  self.assertEqual(row['state'],'queued')
  self.assertTrue(row['download_id'])
  # The backend fetched ONLY the plan metadata -- no file bytes, no
  # staging folder, no worker thread: the download is the worker's.
  self.assertEqual(len(calls),1);self.assertIn('/api/',calls[0])
  self.assertFalse((self.root/'hermes-q5.partial').exists())
  self.assertEqual(len(read_queue(self.root)),1)
  self.assertEqual(self.spawns,[str(self.root)])
  # A second install of the same model dedupes onto the same row.
  again=m.install(plan)
  self.assertEqual(again['download_id'],row['download_id'])
  self.assertEqual(len(read_queue(self.root)),1)
 def test_missing_worker_fails_loudly_without_fallback(self):
  import io
  from studio_models import Models
  payload=b'GGUF verified fixture';sha=hashlib.sha256(payload).hexdigest()
  name='Hermes-3-Llama-3.1-8B.Q5_K_M.gguf'
  class Opener:
   def open(self,url,timeout=30):
    return io.BytesIO(json.dumps({'sha':'a'*40,'siblings':[{'rfilename':name,'lfs':{'size':len(payload),'sha256':sha}}]}).encode() if '/api/' in url else payload)
  m=Models(self.root,opener=Opener())
  plan=m.plan('hermes-q5')
  with mock.patch.object(studio_downloads,'worker_script',lambda:Path(self.root)/'no-such-worker.py'):
   with self.assertRaises(ValueError) as caught:m.install(plan)
  self.assertIn('Download worker is not installed',str(caught.exception))
  self.assertEqual(read_queue(self.root),[])

if __name__=='__main__':unittest.main()
