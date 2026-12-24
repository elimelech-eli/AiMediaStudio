import hashlib,io,json,shutil,tempfile,time,unittest,urllib.request
from pathlib import Path
from unittest import mock
import studio_downloads
from studio_models import DEFAULTS,Models,SafeRedirect
class ModelTests(unittest.TestCase):
 def setUp(self):
  # Downloads PR: install() enqueues for the detached worker. Tests
  # patch the spawner out (no real subprocess, no real network) and
  # then drive the real worker synchronously against fixture openers.
  patcher=mock.patch.object(studio_downloads,'ensure_worker',lambda root:True)
  patcher.start();self.addCleanup(patcher.stop)
 def run_worker(self,root,opener):
  studio_downloads.Worker(Path(root),opener=opener,cap_bps=0).run()
  status=studio_downloads.read_status(Path(root))
  return status['downloads'][-1]
 def test_verified_download_and_selection_without_network(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'tmp') as tmp:
   payload=b'GGUF verified fixture';sha=hashlib.sha256(payload).hexdigest();name='Hermes-3-Llama-3.1-8B.Q5_K_M.gguf'
   class Opener:
    def open(self,url,timeout=30):
     url=getattr(url,'full_url',url)  # the worker passes Request objects
     return io.BytesIO(json.dumps({'sha':'a'*40,'siblings':[{'rfilename':name,'lfs':{'size':len(payload),'sha256':sha}}]}).encode() if '/api/' in url else payload)
   m=Models(Path(tmp),opener=Opener());plan=m.plan('hermes-q5');self.assertEqual(plan['bytes'],len(payload))
   row=m.install(plan);self.assertEqual(row['state'],'queued')  # backend only enqueues now
   done=self.run_worker(tmp,Opener());self.assertEqual(done['state'],'complete')
   m=Models(Path(tmp));m.select('hermes-q5');self.assertEqual(m.selected('writing')['sha256'],sha)
   with self.assertRaises(ValueError):m.plan('untrusted-repo')
 def test_corrupt_download_is_never_registered_and_busy_switch_rejected(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'tmp') as tmp:
   m=Models(Path(tmp));plan=dict(id='hermes-q5',revision='a'*40,bytes=4,files=[dict(file='Hermes-3-Llama-3.1-8B.Q5_K_M.gguf',bytes=4,sha256='0'*64,url='https://huggingface.co/fixture')])
   class Opener:
    def open(self,url,timeout=30):return io.BytesIO(b'GGUF')
   m.install(plan);done=self.run_worker(tmp,Opener());self.assertEqual(done['state'],'failed')
   m=Models(Path(tmp));self.assertNotIn('hermes-q5',m.state['installed']);m.busy=lambda:True
   with self.assertRaises(ValueError):m.select('hermes-q4')
 def test_model_download_cancel_keeps_existing_selection(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'tmp') as tmp:
   m=Models(Path(tmp));plan=dict(id='hermes-q5',revision='a'*40,bytes=4,files=[dict(file='Hermes-3-Llama-3.1-8B.Q5_K_M.gguf',bytes=4,sha256=hashlib.sha256(b'GGUF').hexdigest(),url='https://huggingface.co/fixture')])
   class Opener:
    def open(self,url,timeout=30):return io.BytesIO(b'GGUF')
   m.install(plan);m.cancel_download()
   done=self.run_worker(tmp,Opener());self.assertEqual(done['state'],'cancelled');self.assertEqual(m.state['selected']['writing'],'hermes-q4')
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
class CatalogResolutionTests(unittest.TestCase):
 # Voice Fix PR (2026-12-24 live defect): the registry marked
 # voice-base-06 installed at a folder on the wrong root that did not
 # exist, while the verified publication sat under the models root;
 # selected() handed the dead path to the voice job. These tests pin
 # the repair: stale records re-resolve from the verified publication
 # under the root, dead records with no publication are dropped, and
 # selected()/verify_installation() fail clean with names.
 def setUp(self):
  (Path(__file__).parent/'tmp').mkdir(parents=True,exist_ok=True)
 def publish(self,root,id='voice-base-06'):
  from workspace_store import atomic
  folder=Path(root)/id;folder.mkdir(parents=True)
  payloads={'config.json':b'{"model_type":"qwen3_tts"}','model.safetensors':b'voice weights fixture','tokenizer.json':b'{"tokenizer":"fixture"}'}
  rows=[];total=0
  for name,payload in payloads.items():
   (folder/name).write_bytes(payload);rows.append(dict(file=name,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest()));total+=len(payload)
  atomic(folder/'verified-model.json',dict(id=id,revision='b'*40,bytes=total,files=rows))
  return folder
 def registry(self,root,installed):
  (Path(root)/'registry.json').write_text(json.dumps(dict(selected=dict(DEFAULTS),installed=installed)),encoding='utf-8')
 def test_stale_record_reresolves_to_publication_under_root(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'tmp') as tmp:
   folder=self.publish(tmp)
   dead=str(Path(tmp)/'elsewhere'/'voice-base-06')
   self.registry(tmp,{'voice-base-06':dict(path=dead,verified=True,adapter='voice-read')})
   m=Models(Path(tmp));record=m.state['installed']['voice-base-06']
   self.assertEqual(record['path'],str(folder))
   self.assertFalse(record['verified'])  # recovered records re-verify before activation
   m.select('voice-base-06')
   self.assertEqual(m.selected('voice-read')['path'],str(folder))
 def test_dead_record_without_publication_is_dropped_and_fails_clean(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'tmp') as tmp:
   dead=str(Path(tmp)/'elsewhere'/'voice-base-06')
   self.registry(tmp,{'voice-base-06':dict(path=dead,verified=True,adapter='voice-read')})
   m=Models(Path(tmp));self.assertNotIn('voice-base-06',m.state['installed'])
   with self.assertRaises(ValueError) as caught:m.selected('voice-read')
   self.assertIn('voice-base-06',str(caught.exception))
 def test_selected_fails_clean_when_installed_path_vanishes(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'tmp') as tmp:
   folder=self.publish(tmp)
   m=Models(Path(tmp));m.select('voice-base-06')
   shutil.rmtree(folder)
   with self.assertRaises(ValueError) as caught:m.selected('voice-read')
   self.assertIn(str(folder),str(caught.exception))
 def test_verify_installation_reports_missing_and_wrong_sized_files(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'tmp') as tmp:
   folder=self.publish(tmp)
   self.assertEqual(Models(Path(tmp)).verify_installation(),[])
   (folder/'tokenizer.json').unlink()
   problems=Models(Path(tmp)).verify_installation()
   self.assertEqual(len(problems),1);self.assertIn('voice-base-06',problems[0]);self.assertIn('tokenizer.json',problems[0])
   (folder/'model.safetensors').write_bytes(b'x')
   problems=Models(Path(tmp)).verify_installation()
   self.assertTrue(any('model.safetensors' in p for p in problems))
 def test_verify_install_cli_exit_codes(self):
  import os,subprocess,sys
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'tmp') as tmp:
   folder=self.publish(tmp)
   env=dict(os.environ);env['PYTHONPATH']=str(Path(__file__).parent)+os.pathsep+env.get('PYTHONPATH','')
   def run():return subprocess.run([sys.executable,'studio_models.py','verify-install','--root',tmp],cwd=Path(__file__).parent,env=env,capture_output=True,text=True,timeout=120)
   ok=run();self.assertEqual(ok.returncode,0,ok.stdout+ok.stderr);self.assertIn('passed',ok.stdout)
   (folder/'config.json').unlink()
   bad=run();self.assertEqual(bad.returncode,1,bad.stdout+bad.stderr);self.assertIn('MODEL CATALOG CHECK FAILED',bad.stdout);self.assertIn('voice-base-06',bad.stdout)
