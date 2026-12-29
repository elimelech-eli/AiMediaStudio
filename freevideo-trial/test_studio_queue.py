import json,tempfile,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from workspace_store import WorkspaceStore,atomic
from studio_queue import JobQueue

class QueueTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.store=WorkspaceStore(Path(self.temp.name));self.w=self.store.create('Queue test')['id'];self.launched=[]
  self.hub=SimpleNamespace(store=self.store,gate=threading.RLock(),reserved=False,instances={},busy=lambda **kw:False)
  def start(engine,value):
   self.launched.append((engine,value));row=next(j for j in self.queue.doc['jobs'] if j['id']==value['_queued_id']);atomic(self.queue.file(row),dict(id=row['id'],status='completed',settings=value))
  st=SimpleNamespace(chat=SimpleNamespace(stop=lambda:None),start=lambda v:start('video',v),start_image=lambda v:start('image',v),voice=SimpleNamespace(start=lambda v:start('voice',v),cancel=lambda:None),cancel=lambda:None,cancel_image=lambda:None,image_service=None)
  self.hub.studio=lambda w:st;self.queue=JobQueue(self.hub);self.queue.available_gpu=lambda row:True
 def submit(self,engine='video'):
  return self.queue.enqueue(self.w,engine,dict(owner='user',prompt='Original prompt',text='Original script',model_spec={'id':'original'},context_snapshot={'revision':2}))
 def _settle_order_events(self):
  # Shared recorder for the emit-order pins: wraps the
  # diagnostics record and the queue save with markers on one
  # timeline. Returns (events, patchers) -- start the
  # patchers, run the settle, stop them, read the timeline.
  from unittest import mock
  from studio_diagnostics import LOG
  events=[]
  def record(*a,**kw):
   events.append(('record',a[2] if len(a)>2 else kw.get('message','')))
   return 'event-id'
  def save():
   events.append(('save',''))
  return events,[mock.patch.object(LOG,'record',record),mock.patch.object(self.queue,'save',save)]
 def test_direct_settle_records_before_it_saves(self):
  # The emit-order defect (Wan hardening): settle_terminal
  # saved the row terminal and only then recorded its
  # diagnostics line, so a reader could observe the settle
  # while its evidence was still in flight -- the window
  # the Wan settle test caught under load. LOG.record
  # appends synchronously; recorded first, the line is a
  # precondition of the observable settle. Pin the order:
  # the record lands immediately before the save.
  self.submit();self.queue.tick()
  row=self.queue.doc['jobs'][0];self.assertEqual(row['status'],'running')
  events,patchers=self._settle_order_events()
  for p in patchers:p.start()
  try:self.assertTrue(self.queue.settle_terminal(row['id'],'failed','boom'))
  finally:
   for p in patchers:p.stop()
  kinds=[kind for kind,_ in events]
  self.assertEqual(kinds,['record','save'])
  self.assertIn('settled directly',events[0][1])
 def test_poll_settle_records_before_it_saves(self):
  # The same inversion lived in tick's poll settle (the
  # backstop every non-Wan finish relies on): save first,
  # record after. Same pin, driven through the poll: the
  # 'settled from the job file' record lands immediately
  # before the save that makes the settle observable.
  self.submit();self.queue.tick()
  events,patchers=self._settle_order_events()
  for p in patchers:p.start()
  try:self.queue.tick()
  finally:
   for p in patchers:p.stop()
  hits=[i for i,(kind,msg) in enumerate(events) if kind=='record' and 'settled from the job file' in msg]
  self.assertEqual(len(hits),1)
  self.assertEqual(events[hits[0]+1][0],'save')
 def test_snapshots_fifo_and_one_running(self):
  a=self.submit();b=self.submit('voice');self.assertEqual(a['status'],'queued');self.queue.tick();self.assertEqual(len(self.launched),1);self.queue.tick();self.assertEqual(len(self.launched),1);self.queue.tick();self.assertEqual(len(self.launched),2);self.assertEqual(self.launched[1][0],'voice');self.assertEqual(self.launched[0][1]['_queued_id'],a['id'])
 def _deny_job_reads(self,job_file,denials):
  # Deterministic stand-in for the Windows sharing denial: the
  # OS-level collision (a reader arriving while the worker's
  # atomic replace holds the job file) cannot be reproduced on
  # POSIX, so the denial is injected at the read seam and the
  # queue's retry CONTRACT is what is exercised. `denials` is how
  # many reads raise PermissionError before the real read runs;
  # None denies forever. Returns the attempt counter.
  from unittest import mock
  real_read=Path.read_text;attempts=[]
  def denying(path,*a,**kw):
   if path==job_file:
    attempts.append(1)
    if denials is None or len(attempts)<=denials:raise PermissionError(13,'Permission denied')
   return real_read(path,*a,**kw)
  return mock.patch.object(Path,'read_text',denying),attempts
 def test_tick_tolerates_transient_job_file_sharing_denial(self):
  # PR #88 CI failure (test_studio_base_dit, 3/3 runs): tick's
  # poll read of the running job's file met a Windows sharing
  # denial from the worker's own atomic-replace writes and the
  # bare read_text raised out of tick. The writer side of this
  # file's contract (atomic_json) already retries the same
  # denial; the queue's reads now carry the same bound.
  self.submit();self.queue.tick()
  row=self.queue.doc['jobs'][0];self.assertEqual(row['status'],'running')
  patcher,attempts=self._deny_job_reads(self.queue.file(row),2)
  with patcher:self.queue.tick()
  self.assertEqual(len(attempts),3)
  self.assertEqual(row['status'],'completed')
 def test_tick_job_file_denial_beyond_the_bound_still_raises(self):
  # The tolerance is bounded, not a swallow: a denial that
  # outlives the retry bound surfaces, and the queue loop's own
  # error logging (start()) is what carries it in production.
  from unittest import mock
  self.submit();self.queue.tick()
  row=self.queue.doc['jobs'][0]
  patcher,attempts=self._deny_job_reads(self.queue.file(row),None)
  with patcher,mock.patch('time.sleep',lambda s:None):
   with self.assertRaises(PermissionError):self.queue.tick()
  self.assertEqual(len(attempts),12)
  self.assertEqual(row['status'],'running')
 def test_tick_drains_a_finished_image_record_whose_write_was_lost(self):
  # PR #89 (Item 2): the image finish thread stamps its
  # terminal record in memory and makes ONE durable write.
  # When that write is lost (its bounded retry outlived by a
  # sharing-denial storm), the file keeps the pre-finish
  # 'running' record and the stamps exist only in the Studio's
  # retained row. The queue -- the settle authority -- drains
  # the producer's record into the file once the producer is
  # provably done (image_current cleared, its last act) and
  # settles from it. While the producer is still in flight, no
  # drain: the file's 'running' record stands.
  submitted=self.submit('image');self.queue.tick()
  row=lambda:next(j for j in self.queue.doc['jobs'] if j['id']==submitted['id'])
  self.assertEqual(row()['status'],'running')
  file=self.queue.file(row())
  atomic(file,{'id':submitted['id'],'status':'running','settings':{'prompt':'x'}})
  st=self.hub.studio(self.w)
  st.image_states={submitted['id']:{'id':submitted['id'],'status':'completed','settings':{'prompt':'x'},'dit_mode':'base','lora':{'id':'nyxie-qwen-500','scale':0.9},'media':{'kind':'image'}}}
  st.image_current=submitted['id']  # producer still in flight
  self.queue.tick()
  self.assertEqual(row()['status'],'running')
  self.assertEqual(json.loads(file.read_text(encoding='utf-8'))['status'],'running')
  st.image_current=None  # producer done; its terminal write lost
  self.queue.tick()
  self.assertEqual(row()['status'],'completed')
  saved=json.loads(file.read_text(encoding='utf-8'))
  self.assertEqual(saved['lora'],{'id':'nyxie-qwen-500','scale':0.9})
  self.assertEqual(saved['dit_mode'],'base')
 def test_reorder_uses_revision_and_full_pending_set(self):
  a=self.submit();b=self.submit('image');rev=self.queue.doc['revision'];self.queue.action(dict(action='reorder',ids=[b['id'],a['id']],revision=rev));self.queue.tick();self.assertEqual(self.launched[0][0],'image')
  with self.assertRaisesRegex(ValueError,'Queue changed'):self.queue.action(dict(action='reorder',ids=[],revision=rev))
 def test_cancel_pending_never_dispatches_and_retry_has_fresh_id(self):
  a=self.submit();self.queue.action(dict(action='cancel',id=a['id']));self.queue.tick();self.assertFalse(self.launched);b=self.queue.action(dict(action='retry',id=a['id']));self.assertNotEqual(a['id'],b['id']);self.assertEqual(b['settings']['context_snapshot']['revision'],2)
 def test_restart_keeps_pending_and_marks_running_interrupted(self):
  a=self.submit();b=self.submit();self.queue.doc['jobs'][0]['status']='running';atomic(self.queue.file(self.queue.doc['jobs'][0]),dict(status='running'));self.queue.save();recovered=JobQueue(self.hub);self.assertEqual([j['status'] for j in recovered.doc['jobs']],['interrupted','queued']);self.assertEqual(recovered.pending()[0]['id'],b['id'])
 def test_external_gpu_or_chat_activity_waits_and_failure_does_not_block_next(self):
  self.submit();self.submit();self.queue.available_gpu=lambda row:False;self.queue.tick();self.assertFalse(self.launched);self.queue.available_gpu=lambda row:True;self.hub.busy=lambda **kw:True;self.queue.tick();self.assertFalse(self.launched);self.hub.busy=lambda **kw:False
  self.hub.studio=lambda w:(_ for _ in ()).throw(ValueError('Input unavailable'));self.queue.tick();self.assertEqual(self.queue.doc['jobs'][0]['status'],'failed');self.assertEqual(self.queue.pending()[0]['status'],'queued')
 def test_pending_project_is_pinned_and_request_is_deep_copied(self):
  value=dict(owner='user',prompt='Before',model_spec={'id':'chosen'});a=self.queue.enqueue(self.w,'video',value);value['model_spec']['id']='later';self.assertEqual(a['settings']['model_spec']['id'],'chosen')
  with self.assertRaisesRegex(ValueError,'active job'):self.store.update(self.w,{'deleted':True})
 def test_pause_survives_restart_and_orphan_submission_is_recoverable(self):
  a=self.submit();self.queue.action({'action':'pause'});self.queue.tick();self.assertFalse(self.launched)
  self.queue.doc['jobs']=[];self.queue.save();recovered=JobQueue(self.hub)
  self.assertTrue(recovered.state()['paused']);self.assertEqual(recovered.doc['jobs'][0]['status'],'interrupted');self.assertEqual(recovered.doc['jobs'][0]['id'],a['id'])


 def test_training_engine_validates_dispatches_and_cancels(self):
  calls=[]
  self.queue.training=SimpleNamespace(start=lambda row,settings,file:calls.append(('start',row['id'],settings,file)),
   cancel=lambda id:calls.append(('cancel',id)))
  row=self.queue.enqueue(self.w,'training',dict(owner='user',dataset='nyxie',trigger='nyxieprime',smoke=True))
  self.assertEqual(row['settings']['steps'],20);self.assertEqual(row['settings']['full_steps'],1500)
  self.assertIn('smoke test',row['settings']['prompt'])
  with self.assertRaisesRegex(ValueError,'Trigger word'):
   self.queue.enqueue(self.w,'training',dict(owner='user',dataset='nyxie',trigger='1bad'))
  self.queue.tick();self.assertEqual(calls[0][0],'start');self.assertEqual(calls[0][2]['dataset'],'nyxie')
  # The fake worker left the job file queued; simulate the service running it.
  atomic(self.queue.file(self.queue.doc['jobs'][0]),dict(id=row['id'],status='running',settings=self.queue.doc['jobs'][0]['settings']))
  self.queue.doc['jobs'][0]['status']='running'
  self.queue.action(dict(action='cancel',id=row['id']));self.assertEqual(calls[-1],('cancel',row['id']))
  with self.assertRaisesRegex(ValueError,'cannot checkpoint-pause'):
   self.queue.action(dict(action='pause',id=row['id']))

 def test_training_engine_sdxl_profile_enqueues_and_dispatches(self):
  # PR #76: an SDXL training job rides the exact plumbing the Qwen
  # profile uses -- validate_params at enqueue (arch selector +
  # profile defaults ride the settings), then tick dispatches to
  # TrainingService.start unchanged.
  calls=[]
  self.queue.training=SimpleNamespace(start=lambda row,settings,file:calls.append(('start',row['id'],settings,file)),
   cancel=lambda id:calls.append(('cancel',id)))
  row=self.queue.enqueue(self.w,'training',dict(owner='user',dataset='nyxie',trigger='nyxieprime',arch='sdxl',steps=500,save_every=250))
  self.assertEqual(row['settings']['arch'],'sdxl');self.assertEqual(row['settings']['model'],'image-sdxl-realvis')
  self.assertEqual(row['settings']['model_spec']['name'],'AI-Toolkit · SDXL LoRA')
  self.queue.tick();self.assertEqual(calls[0][0],'start');self.assertEqual(calls[0][2]['arch'],'sdxl')
  with self.assertRaisesRegex(ValueError,'arch must be one of'):
   self.queue.enqueue(self.w,'training',dict(owner='user',dataset='nyxie',arch='flux'))

 def test_gpu_admission_accepts_null_model_memory(self):
  from unittest.mock import patch
  with patch('studio_queue.subprocess.run',return_value=SimpleNamespace(stdout='12000, 2000, 0')):
   for spec in ({'gpu_mib':None},{},{'gpu_mib':8000}):
    self.assertTrue(JobQueue.available_gpu(self.queue,{'settings':{'model_spec':spec}}))
   self.assertFalse(JobQueue.available_gpu(self.queue,{'settings':{'model_spec':{'gpu_mib':11000}}}))
   self.assertFalse(JobQueue.available_gpu(self.queue,{'settings':{'model_spec':None,'sound_model_spec':{'gpu_mib':11000}}}))
 def test_dispatch_failure_is_visible_in_job_and_logged(self):
  from unittest.mock import patch
  self.submit();self.hub.studio=lambda w:(_ for _ in ()).throw(ValueError('Cannot start engine'))
  with patch('studio_diagnostics.LOG.record') as log:
   self.queue.tick();self.assertTrue(any(c.args[1]=='queue' for c in log.call_args_list))  # thermal sensor warning may also log
  job=json.loads(self.queue.file(self.queue.doc['jobs'][0]).read_text(encoding='utf-8'))
  self.assertEqual(job['message'],'Cannot start engine');self.assertEqual(job['phase'],'Failed before generation started')

 def test_running_video_exposes_engine_stage_and_elapsed(self):
  from unittest.mock import patch
  self.submit();self.queue.tick();row=self.queue.doc['jobs'][0]
  atomic(self.queue.file(row),{'status':'running','started':row['started'],'settings':row['settings']})
  with patch('studio.phase',return_value=('Encoding reference and prompt: image encoder',None)):
   self.queue.tick()
  current=self.queue.state()['jobs'][0]
  self.assertEqual(current['phase'],'Encoding reference and prompt: image encoder');self.assertIsNone(current['progress']);self.assertGreaterEqual(current['elapsed'],0)
  with patch('studio.phase',return_value=('Sampling: 4 / 16 steps',25)):
   self.queue.tick()
  self.assertEqual(self.queue.state()['jobs'][0]['progress'],25)
 def test_running_image_preserves_worker_stage(self):
  self.submit('image');self.queue.tick();row=self.queue.doc['jobs'][0]
  atomic(self.queue.file(row),{'status':'running','phase':'Decoding image','progress':0.8})
  self.queue.tick();self.assertEqual(self.queue.state()['jobs'][0]['phase'],'Decoding image');self.assertEqual(row['progress'],0.8)

 def test_pause_continue_keeps_id_and_normalized_settings(self):
  from freevideo_engine.studio_checkpoint import atomic as write
  self.submit();self.submit('image');self.queue.tick();row=self.queue.doc['jobs'][0]
  actual={'id':row['id'],'status':'running','checkpoint_capable':True,'settings':dict(row['settings'],seed=12345),'elapsed':12}
  write(self.queue.file(row),actual)
  self.queue.action(dict(action='pause',id=row['id']));self.assertTrue(self.queue.doc['paused']);self.assertEqual(row['status'],'pausing')
  with self.assertRaisesRegex(ValueError,'Only a paused'):self.queue.action(dict(action='resume',id=row['id']))
  actual.update(status='paused',phase='Paused',elapsed=12);write(self.queue.file(row),actual);self.queue.tick();self.assertEqual(row['status'],'paused')
  self.assertNotIn(self.w,self.queue.owners());self.assertIn(self.w,self.queue.protected_owners())
  checkpoint=self.queue.file(row).parent/'checkpoint';write(checkpoint/'receipt.json',{'version':1})
  restored=JobQueue(self.hub);self.assertEqual(restored.doc['jobs'][0]['status'],'paused')
  self.queue.action(dict(action='resume',id=row['id']));self.assertEqual(row['status'],'queued');self.assertFalse(self.queue.doc['paused']);self.assertTrue(row['settings']['_resume'])
  persisted=json.loads(self.queue.file(row).read_text(encoding='utf-8'));self.assertEqual(persisted['settings']['seed'],12345)
  self.assertEqual(self.queue.pending()[-1]['id'],row['id'])
 def test_legacy_worker_and_missing_checkpoint_cannot_fake_pause(self):
  self.submit();self.queue.tick();row=self.queue.doc['jobs'][0];atomic(self.queue.file(row),dict(status='running',settings=row['settings']))
  with self.assertRaisesRegex(ValueError,'before checkpoint support'):self.queue.action(dict(action='pause',id=row['id']))
  row['status']='paused'
  with self.assertRaisesRegex(ValueError,'missing or invalid'):self.queue.action(dict(action='resume',id=row['id']))
 def test_retry_never_carries_resume_flag_to_a_new_job(self):
  self.submit();row=self.queue.doc['jobs'][0];row.update(status='failed');row['settings']['_resume']=True
  retry=self.queue.action(dict(action='retry',id=row['id']));self.assertNotIn('_resume',retry['settings'])

class StallWatchdogTests(unittest.TestCase):
 # PR-1 log-only stall watchdog: the 2026-12-29 wedge (rows
 # queued 01:12, nothing active, GPU idle, no dispatch for
 # ~1h05m, no record anywhere) must name itself next time. The
 # watchdog fires ONE error line per stalled row and takes NO
 # action on it -- the mechanism is still unnamed, and settling
 # or failing rows on an unnamed mechanism is how records lie.
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.store=WorkspaceStore(Path(self.temp.name));self.w=self.store.create('Watchdog test')['id']
  self.hub=SimpleNamespace(store=self.store,gate=threading.RLock(),reserved=False,instances={},busy=lambda **kw:False)
  st=SimpleNamespace(chat=SimpleNamespace(stop=lambda:None),start=lambda v:None,start_image=lambda v:None,voice=SimpleNamespace(start=lambda v:None,cancel=lambda:None),cancel=lambda:None,cancel_image=lambda:None,image_service=None)
  self.hub.studio=lambda w:st;self.queue=JobQueue(self.hub);self.queue.available_gpu=lambda row:False
 def _records(self):
  from unittest import mock
  from studio_diagnostics import LOG
  calls=[]
  patcher=mock.patch.object(LOG,'record',lambda *a,**kw:calls.append((a,kw)))
  patcher.start();self.addCleanup(patcher.stop)
  return calls
 def _stall_records(self,calls):
  return [c for c in calls if 'stall watchdog' in (c[0][2] if len(c[0])>2 else '')]
 def test_fires_once_past_bound_and_takes_no_action(self):
  import time
  self.queue.enqueue(self.w,'video',dict(owner='user',prompt='stuck'))
  row=self.queue.doc['jobs'][0];row['submitted']=time.time()-1001
  calls=self._records()
  for _ in range(3):self.queue.tick()
  stalls=self._stall_records(calls)
  self.assertEqual(len(stalls),1)
  self.assertEqual(stalls[0][0][0],'error');self.assertEqual(stalls[0][1].get('job'),row['id'])
  self.assertEqual(row['status'],'queued')
 def test_silent_before_bound(self):
  self.queue.enqueue(self.w,'video',dict(owner='user',prompt='fresh'))
  calls=self._records();self.queue.tick()
  self.assertEqual(self._stall_records(calls),[])
 def test_silent_while_a_row_is_running(self):
  import time
  self.queue.enqueue(self.w,'video',dict(owner='user',prompt='old'))
  self.queue.enqueue(self.w,'video',dict(owner='user',prompt='busy'))
  old,running=self.queue.doc['jobs'];old['submitted']=time.time()-1001;running['status']='running'
  self.queue._watch_stalled({'cooling':False})
  self.assertNotIn(old['id'],self.queue._stall_logged)
 def test_silent_when_paused_or_cooling(self):
  import time
  self.queue.enqueue(self.w,'video',dict(owner='user',prompt='held'))
  row=self.queue.doc['jobs'][0];row['submitted']=time.time()-1001
  self.queue.doc['paused']=True;self.queue._watch_stalled({'cooling':False})
  self.assertEqual(self.queue._stall_logged,set())
  self.queue.doc['paused']=False;self.queue._watch_stalled({'cooling':True})
  self.assertEqual(self.queue._stall_logged,set())
