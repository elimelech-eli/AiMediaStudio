import hashlib,io,json,tempfile,time,unittest,urllib.request
from pathlib import Path
from studio_models import Models,SafeRedirect
class ModelTests(unittest.TestCase):
 def wait(self,m):
  for _ in range(200):
   if m.download['state']!='downloading':
    if m.worker:m.worker.join(timeout=2)
    return
   time.sleep(.01)
  self.fail('Download worker did not finish')
 def test_verified_download_and_selection_without_network(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'tmp') as tmp:
   payload=b'GGUF verified fixture';sha=hashlib.sha256(payload).hexdigest();name='Hermes-3-Llama-3.1-8B.Q5_K_M.gguf'
   class Opener:
    def open(self,url,timeout=30):return io.BytesIO(json.dumps({'sha':'a'*40,'siblings':[{'rfilename':name,'lfs':{'size':len(payload),'sha256':sha}}]}).encode() if '/api/' in url else payload)
   m=Models(Path(tmp),opener=Opener());plan=m.plan('hermes-q5');self.assertEqual(plan['bytes'],len(payload));m.install(plan);self.wait(m);self.assertEqual(m.download['state'],'complete');m.select('hermes-q5');self.assertEqual(m.selected('writing')['sha256'],sha)
   with self.assertRaises(ValueError):m.plan('untrusted-repo')
 def test_corrupt_download_is_never_registered_and_busy_switch_rejected(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'tmp') as tmp:
   m=Models(Path(tmp));plan=dict(id='hermes-q5',revision='a'*40,bytes=4,files=[dict(file='Hermes-3-Llama-3.1-8B.Q5_K_M.gguf',bytes=4,sha256='0'*64,url='https://huggingface.co/fixture')])
   class Opener:
    def open(self,url,timeout=30):return io.BytesIO(b'GGUF')
   m.opener=Opener();m.install(plan);self.wait(m);self.assertEqual(m.download['state'],'failed');self.assertNotIn('hermes-q5',m.state['installed']);m.busy=lambda:True
   with self.assertRaises(ValueError):m.select('hermes-q4')
 def test_model_download_cancel_keeps_existing_selection(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'tmp') as tmp:
   m=Models(Path(tmp));plan=dict(id='hermes-q5',revision='a'*40,bytes=4,files=[dict(file='Hermes-3-Llama-3.1-8B.Q5_K_M.gguf',bytes=4,sha256=hashlib.sha256(b'GGUF').hexdigest(),url='https://huggingface.co/fixture')])
   class Incoming(io.BytesIO):
    def read(self,n=-1):m.cancel.set();return super().read(n)
   class Opener:
    def open(self,url,timeout=30):return Incoming(b'GGUF')
   m.opener=Opener();m.install(plan);self.wait(m);self.assertEqual(m.download['state'],'cancelled');self.assertEqual(m.state['selected']['writing'],'hermes-q4')
 def test_unsupported_catalog_entry_refuses_plan_and_install(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'tmp') as tmp:
   m=Models(Path(tmp))
   with self.assertRaises(ValueError) as caught:m.plan('video-h3-flash-gguf')
   self.assertIn('GGUF',str(caught.exception))
   with self.assertRaises(ValueError):m.install(dict(id='video-h3-flash-gguf',revision='a'*40,bytes=1,files=[dict(file='x.gguf',bytes=1,sha256='0'*64,url='https://huggingface.co/fixture')]))
   entry=[row for row in m.info()['catalog'] if row['id']=='video-h3-flash-gguf'][0]
   self.assertFalse(entry['installed']);self.assertFalse(entry['selected'])
 def test_recovered_publication_requires_checksum_verification(self):
  from workspace_store import atomic
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'tmp') as tmp:
   payload=b'GGUF recovered fixture';sha=hashlib.sha256(payload).hexdigest();name='Hermes-3-Llama-3.1-8B.Q5_K_M.gguf'
   m=Models(Path(tmp));folder=Path(tmp)/'hermes-q5';folder.mkdir();(folder/name).write_bytes(payload);atomic(folder/'verified-model.json',dict(id='hermes-q5',revision='a'*40,bytes=len(payload),files=[dict(file=name,bytes=len(payload),sha256=sha)]))
   m=Models(Path(tmp));self.assertFalse(m.state['installed']['hermes-q5']['verified']);m.select('hermes-q5');self.assertTrue(m.state['installed']['hermes-q5']['verified'])
class RedirectTests(unittest.TestCase):
 def redirect(self,source,target):
  return SafeRedirect().redirect_request(urllib.request.Request(source),None,302,'Found',{},target)
 def test_modelscope_cdn_subdomain_redirect_is_approved(self):
  # The pinned Chroma skeleton rows live on ModelScope, which serves
  # large files (tokenizer_2/spiece.model) from a CDN subdomain of its
  # own domain; the old HF-only allowlist refused that redirect, so
  # the row could never install through the Studio.
  followed=self.redirect('https://www.modelscope.cn/models/black-forest-labs/FLUX.1-schnell/resolve/master/tokenizer_2/spiece.model','https://cdn-lfs-cn-1.modelscope.cn/prod/lfs/spiece.model')
  self.assertEqual(followed.full_url,'https://cdn-lfs-cn-1.modelscope.cn/prod/lfs/spiece.model')
 def test_huggingface_redirects_stay_approved(self):
  followed=self.redirect('https://huggingface.co/repo/resolve/main/x.gguf','https://cas-bridge.xethub.hf.co/x')
  self.assertIsNotNone(followed)
 def test_unrelated_domain_and_downgrade_are_refused(self):
  with self.assertRaises(ValueError):self.redirect('https://www.modelscope.cn/models/x/resolve/master/f','https://cdn.example.net/f')
  with self.assertRaises(ValueError):self.redirect('https://huggingface.co/x','http://huggingface.co/x')
  with self.assertRaises(ValueError):self.redirect('https://huggingface.co/x','https://fakehuggingface.co/x')
