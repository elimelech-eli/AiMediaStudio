"""Debts PR tests: the download worker's byte-exact transport.

The PR #61 worker verified every file (size + sha256) and caught
its own corruption -- but its transfer loop could CREATE the
corruption it then caught: it trusted a 206 status without ever
reading Content-Range, and it appended until EOF with no cap at
the manifest's remaining byte count. On Eli's network that
produced oversize, checksum-failing partials (a Wan shard twice,
the VLM GGUF three times) while curl.exe -- which validates the
range it resumes from -- delivered the same URLs byte-exact.

This suite is a fault-injecting LOCAL server: each test arms one
misbehavior (wrong range start, 206 without Content-Range, range
ignored, duplicated tail, redirect chains, a drop mid-range) and
asserts the worker either lands the file byte-exact or fails
loudly with the partial left honest -- never a silent finalize
of wrong bytes. Everything is localhost; no external network.
"""
import hashlib,tempfile,unittest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import studio_downloads
from studio_downloads import Worker,enqueue,read_status,_content_range_start

ROOT=Path(__file__).parent
DATA=b'0123456789abcdef'*600  # 9600 bytes of recognizable content

def make_tmp(test):
 path=ROOT/'tmp';path.mkdir(exist_ok=True)
 tmp=tempfile.TemporaryDirectory(dir=path);test.addCleanup(tmp.cleanup)
 return Path(tmp.name)

class FaultHandler(BaseHTTPRequestHandler):
 mode='honest';log=[];drop_armed=True
 def log_message(self,*args):pass
 def _send(self,status,body,content_range=None):
  self.send_response(status)
  if content_range is not None:
   self.send_header('Content-Range',content_range)
  self.send_header('Content-Length',str(len(body)))
  self.end_headers()
  self.wfile.write(body)
 def do_GET(self):
  type(self).log.append((self.path,self.headers.get('Range')))
  mode=type(self).mode
  if self.path=='/model.gguf' and mode=='redirect':
   self.send_response(302);self.send_header('Location','/hop');self.end_headers();return
  if self.path=='/hop' and mode=='redirect':
   self.send_response(302);self.send_header('Location','/real/model.gguf');self.end_headers();return
  data=DATA
  header=self.headers.get('Range')
  start=int(header.split('=')[1].split('-')[0]) if header else 0
  rng='bytes %d-%d/%d' % (start,len(data)-1,len(data))
  if mode=='corrupt':
   self._send(206 if header else 200,b'X'*len(data[start:]),
              rng if header else None);return
  if mode=='ignore-range':
   self._send(200,data);return
  if mode=='wrong-start' and header:
   bad=start+137
   self._send(206,data[bad:],'bytes %d-%d/%d' % (bad,len(data)-1,len(data)));return
  if mode=='start-zero-206' and header:
   self._send(206,data,'bytes 0-%d/%d' % (len(data)-1,len(data)));return
  if mode=='no-content-range' and header:
   self._send(206,data[start:]);return
  if mode=='dup-tail':
   body=data[start:]+data[-500:]
   self._send(206 if header else 200,body,rng if header else None);return
  if mode=='drop-range' and header and type(self).drop_armed:
   type(self).drop_armed=False
   self.send_response(206)
   self.send_header('Content-Range',rng)
   self.send_header('Content-Length',str(len(data)-start))
   self.end_headers()
   self.wfile.write(data[start:start+1000]);self.wfile.flush()
   self.connection.close();self.close_connection=True
   return
  # honest
  self._send(206 if header else 200,data[start:],rng if header else None)

class TransportTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.server=ThreadingHTTPServer(('127.0.0.1',0),FaultHandler)
  cls.port=cls.server.server_address[1]
  import threading;threading.Thread(target=cls.server.serve_forever,daemon=True).start()
 @classmethod
 def tearDownClass(cls):cls.server.shutdown()
 def setUp(self):
  FaultHandler.mode='honest';FaultHandler.log=[];FaultHandler.drop_armed=True
  self.root=make_tmp(self)/'models';self.root.mkdir(parents=True)
 def plan(self,path='/model.gguf'):
  return dict(id='fixture-model',revision='a'*40,bytes=len(DATA),
              files=[dict(file='model.gguf',bytes=len(DATA),
                          sha256=hashlib.sha256(DATA).hexdigest(),
                          url='http://127.0.0.1:%d%s' % (self.port,path))],
              file='model.gguf',engine='writing',license='fixture',name='Fixture')
 def seed_partial(self,count):
  stage=self.root/'fixture-model.partial';stage.mkdir(parents=True)
  (stage/'model.gguf').write_bytes(DATA[:count])
 def run_worker(self):
  enqueue(self.root,self.plan())
  Worker(self.root,cap_bps=0).run()
  return read_status(self.root)['downloads'][-1]
 def partial_bytes(self):
  path=self.root/'fixture-model.partial'/'model.gguf'
  return path.read_bytes() if path.is_file() else None
 def installed_bytes(self):
  return (self.root/'fixture-model'/'model.gguf').read_bytes()

 def test_wrong_range_start_is_refused_and_partial_untouched(self):
  FaultHandler.mode='wrong-start'
  self.seed_partial(1000)
  row=self.run_worker()
  self.assertEqual(row['state'],'failed')
  self.assertIn('range starting at byte',row['error'])
  # Not one foreign byte was spliced in: the seeded prefix is
  # byte-identical, so a later honest attempt resumes from it.
  self.assertEqual(self.partial_bytes(),DATA[:1000])
  self.assertFalse((self.root/'fixture-model').exists())

 def test_206_without_content_range_is_refused(self):
  FaultHandler.mode='no-content-range'
  self.seed_partial(1000)
  row=self.run_worker()
  self.assertEqual(row['state'],'failed')
  self.assertIn('Content-Range',row['error'])
  self.assertEqual(self.partial_bytes(),DATA[:1000])

 def test_range_body_starting_at_zero_restarts_the_file(self):
  FaultHandler.mode='start-zero-206'
  self.seed_partial(1000)
  row=self.run_worker()
  self.assertEqual(row['state'],'complete')
  self.assertEqual(self.installed_bytes(),DATA)

 def test_range_ignoring_200_restarts_the_file(self):
  FaultHandler.mode='ignore-range'
  self.seed_partial(1000)
  row=self.run_worker()
  self.assertEqual(row['state'],'complete')
  self.assertEqual(self.installed_bytes(),DATA)

 def test_duplicated_tail_never_inflates_a_fresh_download(self):
  FaultHandler.mode='dup-tail'
  row=self.run_worker()
  self.assertEqual(row['state'],'complete')
  self.assertEqual(self.installed_bytes(),DATA)

 def test_duplicated_tail_never_inflates_a_resume(self):
  FaultHandler.mode='dup-tail'
  self.seed_partial(4000)
  row=self.run_worker()
  self.assertEqual(row['state'],'complete')
  self.assertEqual(self.installed_bytes(),DATA)
  self.assertIn(('/model.gguf','bytes=4000-'),FaultHandler.log)

 def test_redirect_chain_downloads_byte_exact(self):
  FaultHandler.mode='redirect'
  enqueue(self.root,self.plan())
  Worker(self.root,cap_bps=0).run()
  row=read_status(self.root)['downloads'][-1]
  self.assertEqual(row['state'],'complete')
  self.assertEqual(self.installed_bytes(),DATA)
  paths=[p for p,_ in FaultHandler.log]
  self.assertEqual(paths,['/model.gguf','/hop','/real/model.gguf'])

 def test_drop_mid_range_response_resumes_from_salvage(self):
  FaultHandler.mode='drop-range'
  self.seed_partial(2000)
  row=self.run_worker()
  self.assertEqual(row['state'],'failed')
  staged=self.partial_bytes()
  # The salvaged bytes are an honest prefix: exactly the seeded
  # bytes plus the 1000 the server sent before dropping.
  self.assertEqual(staged,DATA[:3000])
  FaultHandler.mode='honest';FaultHandler.log=[]
  row=self.run_worker()
  self.assertEqual(row['state'],'complete')
  self.assertIn(('/model.gguf','bytes=3000-'),FaultHandler.log)
  self.assertEqual(self.installed_bytes(),DATA)

 def test_poisoned_complete_partial_is_discarded_and_redownloaded(self):
  FaultHandler.mode='corrupt'
  row=self.run_worker()
  self.assertEqual(row['state'],'failed')
  self.assertIn('verification',row['error'])
  # The wrong-but-full-length bytes are GONE: left in place they
  # would re-fail the identical check on every retry (the live
  # incident's manual-surgery loop).
  self.assertIsNone(self.partial_bytes())
  FaultHandler.mode='honest'
  row=self.run_worker()
  self.assertEqual(row['state'],'complete')
  self.assertEqual(self.installed_bytes(),DATA)

 def test_incomplete_partial_survives_a_failed_attempt(self):
  # Under-delivery (clean EOF, short body) keeps its honest
  # prefix for resume -- only complete-length failures are
  # discarded.
  FaultHandler.mode='ignore-range'
  plan=self.plan()
  plan['files'][0]['bytes']=len(DATA)+100
  plan['bytes']=len(DATA)+100
  enqueue(self.root,plan)
  Worker(self.root,cap_bps=0).run()
  row=read_status(self.root)['downloads'][-1]
  self.assertEqual(row['state'],'failed')
  self.assertEqual(self.partial_bytes(),DATA)

class ContentRangeParseTests(unittest.TestCase):
 def test_parses_the_start_offset(self):
  self.assertEqual(_content_range_start({'Content-Range':'bytes 100-199/2000'}),100)
  self.assertEqual(_content_range_start({'Content-Range':'bytes 0-199/2000'}),0)
  self.assertEqual(_content_range_start({'Content-Range':'bytes 42-*/2000'}),42)
 def test_unusable_headers_read_as_none(self):
  self.assertIsNone(_content_range_start({}))
  self.assertIsNone(_content_range_start(None))
  self.assertIsNone(_content_range_start({'Content-Range':'items 0-1/2'}))
  self.assertIsNone(_content_range_start({'Content-Range':'bytes x-y/z'}))
  self.assertIsNone(_content_range_start({'Content-Range':'nonsense'}))

if __name__=='__main__':unittest.main()
