"""Durable global media scheduling. Engine job IDs remain stable from submission."""
import json,threading,time,uuid,subprocess
from workspace_store import atomic
from studio_thermal import Governor

PATHS={'video':'jobs','image':'image-jobs','voice':'voices/jobs','training':'lora-training'}
TERMINAL={'paused','completed','failed','cancelled','canceled','interrupted'}
# PR-1 stall watchdog bound: a queued row older than this with
# nothing active and no dispatch earns ONE error line naming the
# state (log-only -- the watchdog never settles, fails or moves a
# row; the fix for a stall waits until the records name its
# mechanism). 900s sits far above every honest wait the queue
# knows (dispatch is seconds; thermal cooling has its own phase
# and is excluded below) and far below the ~1h05m the 2026-12-29
# wedge sat silent.
STALL_LOG_SECONDS=900
from studio_files import read_json as _read_job_file
# _read_job_file is the queue's name for the shared reader
# (studio_files.read_json): a job's worker thread rewrites its
# job.json through atomic_json for the job's whole life, and the
# queue's reads of the same worker-owned file carry the writer's
# exact bounded tolerance -- one transient denial used to raise
# out of tick() and the settle it was performing never happened
# that pass (CI, PR #88, 3 runs out of 3). The contract, its
# history and the settle-stays-on-the-file decision live in
# studio_files' module docstring (PR #89).
def _wan_video_target(settings):
 """The catalog id a VIDEO job's settings name for the Wan route, or
 None (PR #84). A video job naming a wan-diffusers catalog model is
 dispatched through the resident WanAdapter, never through the
 legacy prepare() engine: the queue hands the residency to the
 start path for these rows exactly as it does for image rows, and
 Studio.start refuses by name when the residency does not hold the
 named model. Any other video job (model-less, or naming a non-Wan
 model) keeps the legacy path byte-identically."""
 model_id=settings.get('model_id') if isinstance(settings,dict) else None
 if not isinstance(model_id,str) or not model_id:return None
 from studio_models import CATALOG
 entry=CATALOG.get(model_id)
 if entry and entry.get('adapter')=='wan-diffusers':return model_id
 return None
class JobQueue:
 def __init__(self,hub):
  self.hub=hub;self.lock=threading.RLock();self.path=hub.store.root/'queue.json';self.stopped=threading.Event()
  from studio_diagnostics import LOG
  self.thermal=Governor(hub.store.root/'thermal.json',log=lambda level,component,message:LOG.record(level,component,message))
  self.thermal_job=None;self.thermal_since=None;self.thermal_pause_failed=None
  self._stall_logged=set()
  from studio_training import TrainingService
  self.training=TrainingService(hub.store.root/'lora-training',thermal=self.thermal,log=lambda level,component,message,**kw:LOG.record(level,component,message,workspace=kw.get('workspace'),job=kw.get('job'),details=kw.get('details')),models=getattr(hub,'models',None))
  try:hub.training=self.training
  except Exception:pass
  self.residency=None  # studio_model_swap.ModelResidency, built lazily on the first model_id job
  self.doc=json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {'revision':0,'jobs':[]}
  for row in self.doc['jobs']:
   if row['status'] in ('running','cancelling','pausing'):
    file=self.file(row);actual=_read_job_file(file) if file.exists() else {}
    row.update(status=actual.get('status') if actual.get('status') in TERMINAL else 'interrupted',message=actual.get('message','') if actual.get('status') in TERMINAL else 'Studio stopped during this job. Retry starts a new generation.')
    if row['status']=='interrupted':self.write_job(row)
  known={j['id'] for j in self.doc['jobs']}
  # A power loss between placeholder publication and queue commit must not leave
  # an invisible pending item which can never dispatch.
  for project in hub.store.listing():
   for engine,sub in PATHS.items():
    for file in (hub.store.folder(project['id'])/sub).glob('*/job.json'):
     try:actual=_read_job_file(file)
     except (OSError,ValueError):continue
     if actual.get('status')=='queued' and actual['id'] not in known and actual.get('settings',{}).get('_queued_id')==actual['id']:
      row=dict(id=actual['id'],workspace=project['id'],project=project['name'],engine=engine,status='interrupted',submitted=actual.get('started',time.time()),settings=actual['settings'],message='Submission was interrupted before queue commit. Retry to generate.')
      self.doc['jobs'].append(row);self.write_job(row)
  self.save()
 def file(self,row):return self.hub.store.folder(row['workspace'])/PATHS[row['engine']]/row['id']/'job.json'
 def save(self):self.doc['revision']+=1;atomic(self.path,self.doc)
 def protected_owners(self):return {j['workspace'] for j in self.doc['jobs'] if j['status'] in ('queued','running','cancelling','pausing','paused')}
 def owners(self):return {j['workspace'] for j in self.doc['jobs'] if j['status'] in ('running','cancelling','pausing') or (j['status']=='queued' and not self.doc.get('paused'))}
 def pending(self):return [j for j in self.doc['jobs'] if j['status']=='queued']
 def write_job(self,row):
  file=self.file(row);file.parent.mkdir(parents=True,exist_ok=True)
  atomic(file,dict(id=row['id'],action=row.get('action'),status=row['status'],started=row.get('started',row['submitted']),phase=row.get('phase') or ('Failed before generation started' if row['status']=='failed' else row.get('message') or 'Pending in global queue'),message=row.get('message',''),settings=row['settings']))
 def settle_terminal(self,job_id,status,message,elapsed=None):
  """Direct settle (PR #86): a finish thread that has written
  its terminal job.json settles the queue row ITSELF, instead of
  leaving the row to tick's job-file poll alone. The poll is a
  1-second mirror on the queue thread -- the same thread
  dispatch, the thermal governor and the GPU gate share -- and
  it logged nothing, so when a downstream surface showed a
  settled job as still 'running' for ~20 minutes (job
  2d974020, 2026-12-25), refuting the report took forensics;
  the backend's own timestamps later proved the row had in
  fact settled 0.2s after the failure. This is hardening, not
  a lag fix: a thread-side failure now settles at its source,
  in the finish thread, the moment its record is written, and
  the settle emits a diagnostics line (the job's action GUID
  rides the finish thread's context, per PR #79) so the settle
  itself is evidence. The poll stays as the backstop for every
  other path -- and the only settle for successes, whose
  media carry it performs -- side by side; neither replaces
  the other. Returns True when this call settled the row; an
  unknown row, or one no longer in flight, was already settled
  (by the poll, a cancel, or a duplicate call) and is left
  untouched."""
  with self.lock:
   row=next((j for j in self.doc['jobs'] if j['id']==job_id),None)
   if row is None or row['status'] not in ('running','cancelling','pausing'):return False
   # Emit BEFORE the settle becomes observable (the emit-order
   # defect, Wan hardening): this saved the row first and
   # recorded after, so a reader could watch the row land
   # terminal while its diagnostics line was still in flight
   # -- the window the Wan settle test caught under load.
   # LOG.record appends synchronously, so recording first
   # makes the line a precondition of the observable settle.
   # If the save then fails, the finish path's own failed-
   # settle record keeps the line from standing alone, and
   # the poll remains the backstop.
   from studio_diagnostics import LOG
   LOG.record('info','queue','Queue row settled directly by the finish path (%s)' % status,workspace=row['workspace'],job=job_id,details=message or None)
   row.update(status=status,finished=time.time(),message=message,phase='')
   if elapsed is not None:row['elapsed']=elapsed
   self.save()
   return True
 def _drain_finished_image(self,row,actual):
  """Drain a finished image job's record from its producer
  (PR #89, the PR #85 CI KeyError: 'lora' root cause). An image
  finish thread stamps its terminal record -- status, the
  executed-DiT mode, the trained-LoRA stamp -- on an in-memory
  row and makes ONE durable write of it. When that write loses
  atomic_json's bounded retry to a sharing-denial storm, the
  finish catches the OSError, flags persistence_error on the
  in-memory row and dies: the file keeps the pre-finish
  'running' record, the stamps exist only in the discarded
  dict, and this poll would mirror 'running' forever (the
  base-dit suite's dispatch loop outwaited its whole deadline
  and asserted stamps on the stamp-less record). The Studio
  retains the producer's exact row in image_states, so when
  the producer is provably done (image_current cleared -- its
  last act) and its retained row is terminal while the file's
  is not, the queue writes the retained record to the file
  itself and settles from it. A denial of the drain's own
  write defers to the next tick at poll cadence, logged --
  the drain is a standing duty of the settle authority, not
  a one-shot retry. In the normal case the file is already
  terminal and this never runs."""
  if row['engine']!='image':return actual
  studio_getter=getattr(self.hub,'studio',None)
  if not callable(studio_getter):return actual
  st=studio_getter(row['workspace'])
  if getattr(st,'image_current',None):return actual
  memory=(getattr(st,'image_states',None) or {}).get(row['id'])
  if not memory or memory.get('status') not in TERMINAL:return actual
  drained=dict(memory)
  try:atomic(self.file(row),drained)
  except PermissionError as exc:
   from studio_diagnostics import LOG,action_scope
   with action_scope(row.get('action')):
    LOG.record('warning','queue','Image finish drain deferred by a sharing denial (%s); the next tick retries it' % exc,workspace=row['workspace'],job=row['id'])
   return actual
  from studio_diagnostics import LOG,action_scope
  with action_scope(row.get('action')):
   LOG.record('warning','queue','Image finish record drained from the Studio memory row (its own terminal write did not land)',workspace=row['workspace'],job=row['id'])
  return drained
 def enqueue(self,w,engine,value):
  if engine not in PATHS:raise ValueError('Unsupported queued engine')
  # Owner attribution (Eli's order, 2026-12-29): a job without
  # an owner does not launch. Three jobs completed on
  # 2026-12-28 with nobody able to say whose they were. The
  # refusal lives HERE, at the single capture point every
  # submission passes through -- Space, UI, API, scripts all
  # funnel into enqueue -- and every retry re-enters through
  # it carrying its stored settings, so a post-order row's
  # retry inherits its owner by construction. The owner is the
  # submitter's own statement: 'user' for a manual launch
  # through the Space or UI, the launching girl's name
  # otherwise. The server never invents one -- a client that
  # forgets doesn't launch. Historical rows keep their blank;
  # there is no backfill.
  owner=value.get('owner') if isinstance(value,dict) else None
  if not isinstance(owner,str) or not owner.strip():
   raise ValueError("Jobs require an owner: name who launched this job ('user' for a manual launch through the Space or UI, otherwise the launching girl's name); a job without an owner does not launch")
  owner=owner.strip()
  doc=self.hub.store.get(w)
  if doc.get('archived') or doc.get('deleted'):raise ValueError('Restore the project first')
  if w in self.hub.store.operation_pins:raise ValueError('Wait for the project file operation')
  if engine=='training':
   from studio_training import validate_params
   value=dict(validate_params(value,smoke=bool(value.get('smoke'))))
   # validate_params builds a fresh dict from its own fields;
   # the owner rides through it, not around it.
   value['owner']=owner
   value['prompt']='LoRA training · '+value['trigger']+(' · smoke test' if value['smoke'] else '')
   value['model_spec']={'name':'AI-Toolkit · SDXL LoRA' if value.get('arch')=='sdxl' else 'AI-Toolkit · Qwen Image 2.1 LoRA','gpu_mib':7168}
  if engine!='training':
   # The recorded owner is the stripped statement, whatever
   # padding the payload carried.
   value=dict(value);value['owner']=owner
  prompt=value.get('text' if engine=='voice' else 'prompt')
  if not isinstance(prompt,str) or not prompt.strip():raise ValueError('Enter a prompt or script')
  with self.hub.gate,self.lock,self.hub.store.lock:
   id=uuid.uuid4().hex;settings=json.loads(json.dumps(value));settings.pop('_resume',None)
   # Internal-key strip (PR #83; Kavya's #81/#82 follow-up): the
   # dispatch below mints '_lora_path'/'_lora_sha256' (PR #81) and
   # '_dit_mode' (PR #82) into the row settings, and start_image
   # mints '_trained_lora' -- all server-side bookkeeping in the
   # _queued_id convention, none of it a payload's business. The
   # reviews verified the queue overwrites or removes the stamps
   # it mints AT DISPATCH; stripping them HERE, at the single
   # capture point every submission (and every retry, whose
   # stored settings re-enter through enqueue) passes through,
   # closes the same door for every engine and caller, upstream
   # of dispatch: a payload carrying any of the four emerges from
   # enqueue with none of them, and whatever a job later carries
   # under these keys was minted by the queue itself.
   for _internal in ('_lora_path','_lora_sha256','_trained_lora','_dit_mode','_loras','_trained_loras','_act'):settings.pop(_internal,None)
   settings['_queued_id']=id
   # Action origin (PR #79): one GUID per submission, adopted from
   # the submitting request's context when it minted one (the
   # engine-submit routes do), else minted here. The row and
   # job.json carry it beside the job id; dispatch, the workers and
   # every log line of this action cross-reference both.
   from studio_diagnostics import LOG,ensure_action
   row=dict(id=id,action=ensure_action(),workspace=w,project=doc['name'],engine=engine,status='queued',submitted=time.time(),settings=settings)
   self.doc['jobs'].append(row);self.hub.store.pins.add(w);self.write_job(row);self.save()
   LOG.record('info','queue','Job queued (%s)' % engine,workspace=w,job=id)
   return _read_job_file(self.file(row))
 def state(self):
  with self.lock:
   return dict(checkpoint_support=True,paused=self.doc.get('paused',False),revision=self.doc['revision'],thermal=self.thermal.state(),jobs=[{k:v for k,v in j.items() if k!='settings'}|{'name':str(j['settings'].get('text') or j['settings'].get('prompt'))[:100],'model':(j['settings'].get('model_spec') or {}).get('name')} for j in self.doc['jobs']])
 def action(self,value):
  with self.hub.gate,self.lock:
   action=value.get('action')
   if action in ('pause','resume') and not value.get('id'):
    self.doc['paused']=action=='pause';self.save();return self.state()
   if action=='reorder':
    ids=value.get('ids');pending=[j['id'] for j in self.pending()]
    if value.get('revision')!=self.doc['revision'] or not isinstance(ids,list) or len(ids)!=len(set(ids)) or set(ids)!=set(pending):raise ValueError('Queue changed; refresh and reorder again')
    mapping={j['id']:j for j in self.pending()};self.doc['jobs']=[j for j in self.doc['jobs'] if j['status']!='queued']+[mapping[id] for id in ids];self.save();return self.state()
   row=next((j for j in self.doc['jobs'] if j['id']==value.get('id')),None)
   if not row:raise ValueError('Queue job not found')
   if action=='pause':
    if row['engine']=='training':raise ValueError('Training cannot checkpoint-pause; it suspends automatically for GPU heat, or cancel it')
    if row['status']!='running':raise ValueError('Only a running generation can pause')
    actual=_read_job_file(self.file(row))
    if actual.get('status')!='running':raise ValueError('Job changed; refresh before pausing')
    if not actual.get('checkpoint_capable'):raise ValueError('This worker started before checkpoint support. Let it finish; new jobs support Pause.')
    checkpoint=self.file(row).parent/'checkpoint';checkpoint.mkdir(exist_ok=True)
    atomic(checkpoint/'pause.request',{'requested':time.time()})
    self.doc['paused']=True
    row.update(status='pausing',phase='Pausing at next safe checkpoint',message='Saving progress before releasing GPU memory')
    actual.update(status='pausing',phase=row['phase']);atomic(self.file(row),actual);self.save();return self.state()
   if action=='resume':
    if row['status']!='paused':raise ValueError('Only a paused generation can continue')
    if self.thermal_job==row['id']:self.thermal_job=None;self.thermal_since=None
    from freevideo_engine.studio_checkpoint import ready
    if not ready(self.file(row).parent/'checkpoint'):raise ValueError('Saved checkpoint is missing or invalid; cannot resume')
    self.doc['paused']=False
    row.update(status='queued',phase='Resume queued',message='Waiting to reload saved progress',elapsed_base=row.get('elapsed',0))
    row['settings']['_resume']=True;row.pop('finished',None);row.pop('progress',None);row.pop('media',None)
    self.doc['jobs'].remove(row);self.doc['jobs'].append(row)
    actual=_read_job_file(self.file(row));actual.update(status='queued',phase='Resume queued',message=row['message']);atomic(self.file(row),actual);self.save();return self.state()
   if action=='dismiss':
    if row['status'] not in TERMINAL-{'paused'}:raise ValueError('Only finished jobs can be dismissed; cancel a paused job first')
    self.doc['jobs'].remove(row);self.save();return self.state()
   if action=='retry':
    if row['status'] not in TERMINAL-{'completed','paused'}:raise ValueError('Only failed, cancelled or interrupted jobs can retry')
    return self.enqueue(row['workspace'],row['engine'],row['settings'])
   if action!='cancel':raise ValueError('Unknown queue action')
   was_thermal=self.thermal_job==row['id']
   if was_thermal:self.thermal_job=None;self.thermal_since=None;self.doc['paused']=False
   if row['status'] in ('queued','paused'):row.update(status='cancelled',finished=time.time());self.write_job(row);self.save()
   elif row['status']=='finishing':
    # Cancel reaches the finish worker (PR #130): the flag
    # lands in the job file; the lane reads it between
    # stages and settles the row 'cancelled' itself.
    _actual=_read_job_file(self.file(row));_actual['finish_cancel']=True;atomic(self.file(row),_actual)
    row.update(phase='Cancelling after the current finish stage');self.save()
   elif row['status'] in ('running','pausing'):
    if row['engine']=='training':self.training.cancel(row['id'])
    else:
     st=self.hub.studio(row['workspace']);{'video':st.cancel,'image':st.cancel_image,'voice':st.voice.cancel}[row['engine']]()
    row['status']='cancelling';self.save()
   else:raise ValueError('Job is no longer pending or running')
   return self.state()
 def _ensure_model(self,row):
  """Swap protocol (Pluggable Models PR 1): a job may name a
  model_id; before it runs, residency must hold exactly that model.
  Returns None when no swap is needed or the swap verified, else the
  stated failure reason -- the caller fails the job clean with it,
  before any generation starts, so a swap can never OOM mid-job.
  Jobs without model_id keep the pre-PR1 behavior exactly."""
  model_id=row['settings'].get('model_id')
  if not model_id:
   # Per-job Base DiT (PR #82): the '_dit_mode' stamp is minted
   # ONLY from settings.model_id 'image-dit-base', in the branch
   # below. A model-less image job is a default (Turbo-resolution)
   # job, so a payload-carried stamp never survives dispatch --
   # the same forge posture as the queue-resolved LoRA pair.
   if row.get('engine')=='image':row['settings'].pop('_dit_mode',None)
   # Qwen-route trained LoRA (PR #81): a model-less image job is
   # a Qwen job, and a settings.lora it names resolves HERE, at
   # dispatch, through the same training catalog -- before
   # start_image, so an unknown id, a hash mismatch, a cross-arch
   # LoRA or a LoRA named on a non-image engine fails the job
   # clean with the reason instead of being silently dropped the
   # way the pre-#81 Qwen route dropped it. Jobs naming no LoRA
   # keep the pre-swap-protocol behavior exactly.
   if row['settings'].get('lora') or row['settings'].get('loras') is not None or row['settings'].get('act') is not None:
    return self._resolve_job_lora_any(row,'qwen')
   return None
  from studio_models import CATALOG,registry_entry
  from studio_model_swap import ModelResidency,SwapError
  entry=CATALOG.get(model_id)
  if entry is None:return 'Model swap failed: unknown model_id %r' % (model_id,)
  if self.residency is None:self.residency=ModelResidency()
  resolved=registry_entry(model_id,entry)
  models=getattr(self.hub,'models',None)
  if models is not None and entry.get('adapter')=='sdxl-diffusers':
   # Generation-time wiring: SDXL entries reach the adapter with
   # catalog component ids resolved to installed paths from the
   # data tree. A missing component fails the job clean here, with
   # the component named, before any load is attempted.
   try:resolved=models.resolved_entry(model_id)
   except ValueError as exc:return 'Model swap failed: %s' % exc
  if models is not None and entry.get('adapter')=='wan-diffusers':
   # Same wiring for the Wan 2.2 plugin (PR 2): the entry reaches
   # the adapter with its installed folder resolved from the data
   # tree. Not installed fails the job clean here, named, before
   # any load is attempted -- and before the H3 route is touched.
   try:resolved=models.resolved_wan_entry(model_id)
   except ValueError as exc:return 'Model swap failed: %s' % exc
  if entry.get('adapter')=='sdxl-diffusers':
   # Generation-side trained LoRA (PR #77): an SDXL image job may
   # name settings.lora -- a TRAINING-CATALOG id, never a path.
   # Resolution + SHA verification happen HERE, at dispatch,
   # beside the swap and BEFORE residency.ensure: an unknown id,
   # a missing file or a hash mismatch fails the job clean with
   # the reason, before any generation -- and before a model load
   # is spent on a job that can never run. Jobs naming no LoRA
   # pass through untouched (side by side: the pre-#77 dispatch
   # is byte-for-byte theirs).
   lora_error=self._resolve_job_lora_any(row)
   if lora_error:return lora_error
  elif row['settings'].get('lora') or row['settings'].get('loras') is not None or row['settings'].get('act') is not None:
   # A model_id whose entry is not sdxl-diffusers routes to Qwen
   # in start_image, so its LoRA resolves under the Qwen profile
   # (PR #81), in the same dispatch position: verified or refused
   # by name before the swap spends a load on the job.
   lora_error=self._resolve_job_lora_any(row,'qwen')
   if lora_error:return lora_error
  if model_id=='image-dit-base':
   # Per-job Base DiT (PR #82): verify the Base pack file is
   # installed and stamp the mode, BEFORE residency.ensure spends
   # the swap -- a Base job on a pack without the file fails clean
   # here, by name, instead of dying at runner construction. The
   # stamp is the ONLY source start_image mints the engine's 'dit'
   # value from; any payload-carried '_dit_mode' is overwritten
   # here (or removed, for every other model_id, just below).
   dit_error=self._stamp_job_dit(row,models)
   if dit_error:return dit_error
  elif row.get('engine')=='image':
   row['settings'].pop('_dit_mode',None)
  # Engine-mismatch refusal (PR #84 fix pass, Kavya blocker 2): a
  # row whose named catalog entry belongs to ANOTHER route refuses
  # by name here, beside the dit check and before residency.ensure
  # spends a load. The pre-fix construction let the mismatch slide
  # whenever no other check fired: a video row naming
  # 'image-sdxl-realvis' with no LoRA passed _resolve_job_lora (its
  # engine check fires only when a LoRA is named), loaded the wrong
  # residency, _wan_video_target returned None, and start() ran
  # prepare() -- a named model silently replaced by the H3 default,
  # the incident verbatim and a direct violation of the rule this
  # PR appends (a named model is honored by the start path or the
  # job refuses by name). The mirror held too: an image row naming
  # the Wan id fell through to the Qwen Service by the same
  # construction. An entry's route is its ENGINE_KIND kind -- the
  # same mapping registry_entry normalizes with: 'image' and
  # 'image-sdxl' entries serve image rows, 'video' and 'video-wan'
  # entries serve video rows, the voice engines serve voice rows.
  # 'image-dit-base' on a non-image row already refused inside
  # _stamp_job_dit above, so it never reaches here; video-h3 rows
  # and model-less rows are untouched (a model-less job returned
  # earlier; video-h3's kind IS 'video'), and every same-route row
  # passes through exactly as before.
  from studio_models import ENGINE_KIND
  route=ENGINE_KIND.get(entry.get('engine'),entry.get('engine'))
  if route!=row.get('engine'):
   return "Model swap failed: model_id %r applies to %s jobs (catalog engine %r), not %r jobs; refusing by name rather than running a default model" % (model_id,route,entry.get('engine'),row.get('engine'))
  try:self.residency.ensure(model_id,resolved)
  except SwapError as exc:return 'Model swap failed: %s' % exc
  from studio_diagnostics import LOG
  LOG.record('info','queue','Model resident for job: %s' % model_id,workspace=row['workspace'],job=row['id'])
  return None
 def _resolve_job_lora(self,row,route='sdxl'):
  """Resolve a job's settings.lora: a training-catalog LoRA id
  -> the promoted file + its catalog-pinned SHA, verified
  against the file's actual bytes at dispatch
  (studio_training.resolve_catalog_lora reads the same catalog
  the trainer's promote flow writes). The resolved pair rides
  the row settings as _lora_path/_lora_sha256 -- server-side
  bookkeeping in the _queued_id/_resume internal-key convention;
  the job payload itself only ever carries the id, so a payload
  can never point generation at an arbitrary file. Returns None
  when the job names no LoRA or the resolution verified, else
  the stated failure reason -- the caller fails the job clean
  with it, before any generation starts.

  route='sdxl' is the PR #77 original (an SDXL image job): its
  messages and its scale range are byte-for-byte the pre-#81
  text. route='qwen' (PR #81) is the same discipline on the
  Qwen route -- a model-less image job, or one whose model_id
  start_image routes to Qwen: the resolver additionally checks
  the entry's trainer arch against the route's profile, and
  the scale range is the Qwen engine's own attachment contract
  (0, 2] -- its LoRA hooks reject a zero strength outright, so
  a zero is refused here, named, instead of dying inside the
  worker; omitting lora is how a job asks for no LoRA.
  lora_scale defaults to 1.0 on both routes; an out-of-range
  scale is a stated refusal, never a clamped surprise."""
  settings=row['settings']
  lora_id=settings.get('lora')
  if not lora_id:return None
  label='SDXL' if route=='sdxl' else 'Qwen'
  if row.get('engine')!='image':
   return '%s LoRA failed: settings.lora applies to image jobs, not %r jobs' % (label,row.get('engine'),)
  scale=settings.get('lora_scale')
  if scale is None:scale=1.0
  if route=='qwen':
   if isinstance(scale,bool) or not isinstance(scale,(int,float)) or not 0<float(scale)<=2:
    return 'Qwen LoRA failed: lora_scale must be a number greater than 0 and at most 2, got %r (the Qwen engine attaches a LoRA at a positive strength; omit lora to generate without one)' % (scale,)
  elif isinstance(scale,bool) or not isinstance(scale,(int,float)) or not 0<=float(scale)<=2:
   return 'SDXL LoRA failed: lora_scale must be a number between 0 and 2, got %r' % (scale,)
  from studio_training import resolve_catalog_lora
  try:resolved=resolve_catalog_lora(self.training.root,lora_id,arch='sdxl' if route=='sdxl' else 'qwen_image_2')
  except ValueError as exc:return '%s LoRA failed: %s' % (label,exc)
  settings['_lora_path']=resolved['path'];settings['_lora_sha256']=resolved['sha256'];settings['lora_scale']=float(scale)
  return None
 def _resolve_job_lora_any(self,row,route='sdxl'):
  """Route a job's trained-LoRA surface: settings.loras (the
  two-LoRA stack) when the job names it, else the legacy
  settings.lora path, byte-for-byte the pre-stack dispatch.
  A video row's singular LoRA routes to the video resolver
  (the H3 media surface); the stack has its own video
  resolver (PR #140). A video row naming an act (PR #141)
  and no explicit LoRA surface expands the act here
  first, into the very list the stack resolver then
  verifies -- one machinery, however the set was named.
  An act on a non-video row refuses by name. A job
  naming nothing resolves nothing, exactly as before."""
  if row['settings'].get('act') is not None:
   if row.get('engine')!='video':
    return 'Video act failed: settings.act applies to video jobs, not %r jobs' % (row.get('engine'),)
   if row['settings'].get('loras') is None and not row['settings'].get('lora'):
    act_error=self._expand_job_act(row)
    if act_error:return act_error
  if row['settings'].get('loras') is not None:
   if row.get('engine')=='video':
    return self._resolve_job_video_loras(row)
   return self._resolve_job_loras(row,route)
  if row.get('engine')=='video':
   return self._resolve_job_video_lora(row)
  return self._resolve_job_lora(row,route)
 def _resolve_job_video_lora(self,row):
  """Resolve a VIDEO job's settings.lora: the same dispatch
  discipline as the image routes -- a training-catalog id
  only, never a payload path; the file's bytes are
  SHA-verified against the catalog pin by the same resolver.
  The verified pair rides the row settings as
  _lora_path/_lora_sha256. Returns None when the job names no
  LoRA or the resolution verified, else the stated failure
  reason.

  Two routes consume the stamp, by the job's model: the H3
  route (arch 'minimax_h3', PR #111) writes it into
  media.json's 'loras' -- the engine's own LoRA surface, which
  digest-verifies the file again at load and prepares the
  adapter cache before sampling. A Wan-model job (arch
  'wan22_ti2v_5b', PR #118) never sees media.json: the
  resident WanAdapter loads the file onto its pipeline per
  job (load_lora_weights + set_adapters at the job's scale)
  and unloads it in a finally, so the shared pipe carries no
  residue into the next job. Each route's arch refuses the
  other route's LoRAs by name at this resolver.

  Scope, stated: the singular surface (a video job naming
  settings.loras routes to the video stack resolver, PR
  #140). The scale contract is (0, 2]: the engines
  discard a zero-strength adapter without a word, so a zero
  here is a named refusal instead of a generation that
  quietly runs without the LoRA the job asked for."""
  settings=row['settings']
  lora_id=settings.get('lora')
  if not lora_id:return None
  arch='minimax_h3'
  model_id=settings.get('model_id')
  if model_id:
   from studio_models import CATALOG
   entry=CATALOG.get(model_id)
   if entry is not None and entry.get('adapter')=='wan-diffusers':
    arch='wan22_ti2v_5b'
  scale=settings.get('lora_scale')
  if scale is None:scale=1.0
  if isinstance(scale,bool) or not isinstance(scale,(int,float)) or not 0<float(scale)<=2:
   return 'Video LoRA failed: lora_scale must be a number greater than 0 and at most 2, got %r (a zero-strength adapter is discarded by the engine without a word; omit lora to generate without one)' % (scale,)
  from studio_training import resolve_catalog_lora
  try:resolved=resolve_catalog_lora(self.training.root,lora_id,arch=arch)
  except ValueError as exc:return 'Video LoRA failed: %s' % exc
  settings['_lora_path']=resolved['path'];settings['_lora_sha256']=resolved['sha256'];settings['lora_scale']=float(scale)
  return None
 def _expand_job_act(self,row):
  """Expand a video job's settings.act into settings.loras
  (PR #141): the act registry (acts.json beside the LoRA
  catalog, studio_training.resolve_act) maps the act name
  to an ordered {id, scale} list, and that list becomes
  the job's stack, verified by the stack resolver exactly
  as if the payload had named it -- same catalog
  resolution, same SHA verification, same record stamps,
  so a segment's record names what actually dispatched
  however the set was chosen. The expansion stamps
  '_act' (server-side, enqueue-stripped like the other
  internal keys) so prepare() can name the act on the
  record; an explicit surface (settings.lora or
  settings.loras) wins over the act and the caller never
  expands in that case, so '_act' on a record always
  means the act is what fed the job.

  The registry is DATA: this resolver vouches only that
  the act exists and its value is a non-empty list of
  id-naming dicts; entry scales, duplicates and catalog
  membership are the stack resolver's named refusals,
  downstream. A registry that cannot be read refuses
  with the registry's own stated reason -- never as a
  false 'unknown act'."""
  settings=row['settings']
  act=settings.get('act')
  if not isinstance(act,str) or not act:
   return 'Video act failed: settings.act must be an act name (a string), got %r' % (act,)
  from studio_training import resolve_act
  try:entries=resolve_act(self.training.root,act)
  except ValueError as exc:return 'Video act failed: %s' % exc
  if not isinstance(entries,list) or not entries:
   return 'Video act failed: act %r names no LoRAs in the registry (an act is a non-empty ordered list of {id, scale} entries)' % (act,)
  for position,entry in enumerate(entries):
   if not isinstance(entry,dict) or not isinstance(entry.get('id'),str) or not entry.get('id'):
    return 'Video act failed: act %r entry %d must be a dict naming a training-catalog LoRA id, got %r' % (act,position+1,entry)
  settings['loras']=[dict((key,entry[key]) for key in ('id','scale') if key in entry) for entry in entries]
  settings['_act']=act
  return None
 def _resolve_job_video_loras(self,row):
  """Resolve a VIDEO job's settings.loras: the stack surface
  on the H3 route (PR #140) -- the movement LoRA and a
  dedicated audio LoRA on one job, unnameable together
  under the singular surface. The image stack's discipline
  carried over whole: every entry is {id, scale} (scale
  optional, default 1.0), composed in the order named;
  every entry resolves through the same training catalog
  under the H3 arch ('minimax_h3') with its file's bytes
  SHA-verified at dispatch by the same resolver; the
  verified specs ride the row settings as '_loras' and
  settings.loras itself is normalized to the {id, scale}
  pairs, so the job record names every LoRA dispatched.
  prepare() writes every spec into media.json's 'loras',
  the engine's own surface, which prepares the adapter
  cache for each.

  The surfaces are exclusive: a job naming BOTH
  settings.lora and settings.loras refuses by name. A
  Wan-model job refuses by name too -- its resident
  adapter loads ONE LoRA per job (PR #118), so the
  stack is H3-only and says so. The scale contract is
  the video route's own (0, 2], as the singular surface:
  the engines discard a zero-strength adapter without a
  word, so a zero is a named refusal. Duplicate ids
  refuse by name. The bound is the image stack's
  payload-sanity bound of eight, for the same reason:
  dispatch SHA-verifies every named file's full bytes
  before any generation. An entry is read for its id
  and scale alone; resolution is by catalog id only,
  exactly the singular surface's trust posture."""
  settings=row['settings']
  if settings.get('lora'):
   return "Video LoRA failed: settings.lora and settings.loras name two different LoRA surfaces in one job; name the single 'lora' or the 'loras' stack, never both"
  model_id=settings.get('model_id')
  if model_id:
   from studio_models import CATALOG
   entry=CATALOG.get(model_id)
   if entry is not None and entry.get('adapter')=='wan-diffusers':
    return "Video LoRA failed: settings.loras applies to H3 video jobs; a Wan-model job takes the singular 'lora' surface (its adapter loads one LoRA per job)"
  stack=settings.get('loras')
  if not isinstance(stack,list) or not 1<=len(stack)<=8:
   return 'Video LoRA failed: settings.loras must be a list of one to eight {id, scale} entries (the eight is a payload-sanity bound, not a design limit), got %r' % (stack if not isinstance(stack,list) or len(stack)<=8 else '<%d entries>' % len(stack))
  from studio_training import resolve_catalog_lora
  seen=set();specs=[];normalized=[]
  for position,entry in enumerate(stack):
   if not isinstance(entry,dict) or not isinstance(entry.get('id'),str) or not entry.get('id'):
    return 'Video LoRA failed: settings.loras entry %d must be a dict naming a training-catalog LoRA id, got %r' % (position+1,entry)
   lora_id=entry['id']
   if lora_id in seen:
    return 'Video LoRA failed: settings.loras names %r twice; a stack composes different LoRAs' % (lora_id,)
   seen.add(lora_id)
   scale=entry.get('scale')
   if scale is None:scale=1.0
   if isinstance(scale,bool) or not isinstance(scale,(int,float)) or not 0<float(scale)<=2:
    return 'Video LoRA failed: the scale for %r must be a number greater than 0 and at most 2, got %r (a zero-strength adapter is discarded by the engine without a word; omit the entry to generate without it)' % (lora_id,scale)
   try:resolved=resolve_catalog_lora(self.training.root,lora_id,arch='minimax_h3')
   except ValueError as exc:return 'Video LoRA failed: %s' % exc
   specs.append(dict(id=lora_id,path=resolved['path'],sha256=resolved['sha256'],scale=float(scale)))
   normalized.append(dict(id=lora_id,scale=float(scale)))
  settings['_loras']=specs
  settings['loras']=normalized
  return None
 def _resolve_job_loras(self,row,route='sdxl'):
  """Resolve a job's settings.loras: a stack of trained
  catalog LoRAs, each {id, scale} (scale optional,
  default 1.0), composed in the order named -- the character
  LoRA and a trait LoRA riding on it (Eli's nyxiedetail ask:
  trained to stack on nyxieprime, unnameable together under
  the singular surface). Every entry resolves through the
  same training catalog as settings.lora, with the same
  per-route arch check and scale contract, and its file's
  bytes are SHA-verified at dispatch by the same resolver;
  the verified specs ride the row settings as '_loras'
  (server-side bookkeeping in the _lora_path convention),
  and settings.loras itself is normalized to the {id, scale}
  pairs, so the job record names every LoRA dispatched --
  id, scale, and (under _loras) the verified SHA. Returns
  None on success, else the stated failure reason.

  The surfaces are exclusive: a job naming BOTH settings.lora
  and settings.loras refuses by name -- silent precedence is
  how settings get lied about. The list is GENERAL (Eli's
  scaling order): any length composes, and the only bound is
  a payload-sanity bound of eight -- dispatch SHA-verifies
  every named file's full bytes before any generation, and
  eight keeps that pre-flight bounded to seconds while
  sitting 4x above the largest stack named to date (two).
  It is a sanity bound, not a design limit: the surface, the
  dispatch, and the record are list-general end to end.
  Duplicate ids refuse by name. A payload can never inject
  a path: an entry is read for its id and scale alone, and
  resolution is by catalog id only, exactly the singular
  surface's trust posture."""
  settings=row['settings']
  label='SDXL' if route=='sdxl' else 'Qwen'
  if settings.get('lora'):
   return "%s LoRA failed: settings.lora and settings.loras name two different LoRA surfaces in one job; name the single 'lora' or the 'loras' stack, never both" % label
  if row.get('engine')!='image':
   return '%s LoRA failed: settings.loras applies to image jobs, not %r jobs' % (label,row.get('engine'))
  stack=settings.get('loras')
  if not isinstance(stack,list) or not 1<=len(stack)<=8:
   return '%s LoRA failed: settings.loras must be a list of one to eight {id, scale} entries (the eight is a payload-sanity bound, not a design limit), got %r' % (label,stack if not isinstance(stack,list) or len(stack)<=8 else '<%d entries>' % len(stack))
  from studio_training import resolve_catalog_lora
  seen=set();specs=[];normalized=[]
  for position,entry in enumerate(stack):
   if not isinstance(entry,dict) or not isinstance(entry.get('id'),str) or not entry.get('id'):
    return '%s LoRA failed: settings.loras entry %d must be a dict naming a training-catalog LoRA id, got %r' % (label,position+1,entry)
   lora_id=entry['id']
   if lora_id in seen:
    return '%s LoRA failed: settings.loras names %r twice; a stack composes two different LoRAs' % (label,lora_id)
   seen.add(lora_id)
   scale=entry.get('scale')
   if scale is None:scale=1.0
   if route=='qwen':
    if isinstance(scale,bool) or not isinstance(scale,(int,float)) or not 0<float(scale)<=2:
     return 'Qwen LoRA failed: the scale for %r must be a number greater than 0 and at most 2, got %r (the Qwen engine attaches a LoRA at a positive strength; omit the entry to generate without it)' % (lora_id,scale)
   elif isinstance(scale,bool) or not isinstance(scale,(int,float)) or not 0<=float(scale)<=2:
    return 'SDXL LoRA failed: the scale for %r must be a number between 0 and 2, got %r' % (lora_id,scale)
   try:resolved=resolve_catalog_lora(self.training.root,lora_id,arch='sdxl' if route=='sdxl' else 'qwen_image_2')
   except ValueError as exc:return '%s LoRA failed: %s' % (label,exc)
   specs.append(dict(id=lora_id,path=resolved['path'],sha256=resolved['sha256'],scale=float(scale)))
   normalized.append(dict(id=lora_id,scale=float(scale)))
  settings['_loras']=specs
  settings['loras']=normalized
  return None
 def _stamp_job_dit(self,row,models):
  """Per-job Base DiT selection (PR #82): a job naming model_id
  'image-dit-base' generates on the Qwen route with the pack's
  base (non-Turbo) DiT -- the 25-step schedule the LoRAs were
  trained on -- instead of the global toggle's mode. The Base
  file is an image-pack optional component; its install state
  (presence + declared size, exactly the check Settings shows)
  is verified HERE, at dispatch: not installed fails the job
  clean with the remedy, before any generation. The SHA is
  verified by the engine's dit_path at job start, as it is for
  the global toggle today. On success the mode is stamped into
  the row settings as '_dit_mode' -- server-side bookkeeping in
  the _lora_path convention: start_image mints the engine value
  from this stamp alone, so a payload can never choose a DiT by
  smuggling the key. The job's model_spec name is restated to
  the Base name so the finished record says which DiT actually
  ran. Returns None on success, else the stated failure reason.
  """
  settings=row['settings']
  if row.get('engine')!='image':
   return "Base DiT failed: model_id 'image-dit-base' applies to image jobs, not %r jobs" % (row.get('engine'),)
  if models is not None:
   try:optional=models.image_optional()
   except Exception as exc:return 'Base DiT failed: could not verify the base DiT install state: %s' % exc
   entry=next((r for r in optional if r.get('id')=='image-dit-base'),None)
   if entry is None or not entry.get('installed'):
    return "Base DiT failed: the base DiT is not installed in the image pack; download 'image-dit-base' in Settings -> Images, or generate on the Turbo DiT (no model_id, or 'image-qwen')"
  settings['_dit_mode']='base'
  spec=settings.get('model_spec')
  if isinstance(spec,dict) and spec.get('id') in (None,'image-qwen'):
   settings['model_spec']=dict(spec,name='Qwen Image 2.1 Base · FreeVideo pack')
  return None
 def _evict_blocking_resident(self,row):
  """Gate/swap ordering (PR #74): when the head job names a model_id
  DIFFERENT from the resident model, unload the resident BEFORE
  available_gpu is consulted. The gate used to run first and demand
  free VRAM that only the swap behind it could create: with SDXL
  resident (~7.6 GB of the 8 GB card), an incoming Wan job's legacy
  need (1500 MiB default -- available_gpu never consults the catalog
  figure for model_id jobs) exceeded the ~0.6 GB free, so the job sat
  at 'Waiting for GPU resources' forever while the one operation that
  frees the card waited behind the gate. Eviction is the unload half
  of the swap ensure() performs moments later anyway; the load half
  still runs after the gate, and ensure() re-verifies free VRAM
  against the catalog footprint + safety margin before loading, so
  admission is unchanged -- only the false precondition is removed.
  Returns a stated failure reason (the caller fails the job clean,
  exactly as a swap failure) or None. No model_id, no residency, a
  matching resident, or an unknown model_id (_ensure_model is about
  to refuse it with its own reason, and a job that can never run must
  not destroy state) all leave residency untouched, so non-model and
  same-model jobs keep the pre-PR74 behavior exactly. If the gate
  still refuses after eviction (genuinely external VRAM pressure),
  residency stays empty -- an honest idle card -- and the job waits
  for the next tick like any other gated job."""
  model_id=row['settings'].get('model_id')
  if not model_id or self.residency is None:return None
  resident=getattr(self.residency,'resident',None)
  if resident is None or resident==model_id:return None
  from studio_models import CATALOG
  if model_id not in CATALOG:return None
  try:self.residency.release()
  except Exception as exc:return 'Model swap failed: could not unload resident %s before the GPU check: %s' % (resident,exc)
  return None
 def available_gpu(self,row):
  result=subprocess.run(['nvidia-smi','--query-gpu=memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  total,used,util=map(float,result.stdout.strip().splitlines()[0].split(','));needed=max((row['settings'].get('model_spec') or {}).get('gpu_mib') or 1500,(row['settings'].get('sound_model_spec') or {}).get('gpu_mib',0) or 0)
  return util<=30 and total-used>=needed
 def _cooling_phase(self,thermal):
  temp=thermal['temp_c']
  return "Cooling GPU %.0f°C → %s°C"%(temp,thermal["resume_c"]) if temp is not None else 'Cooling GPU'
 def _thermal_resume(self,row):
  from freevideo_engine.studio_checkpoint import ready
  if not ready(self.file(row).parent/'checkpoint'):
   from studio_diagnostics import LOG,action_scope
   with action_scope(row.get('action')):
    LOG.record('error','thermal','Thermal cooldown finished but checkpoint is missing; job left paused for manual review',workspace=row['workspace'],job=row['id'])
   self.thermal_job=None;self.thermal_since=None;return
  cooled=round(time.time()-self.thermal_since) if self.thermal_since else 0
  row.update(status='queued',phase='Resuming after GPU cooldown',message=f'GPU cooled; resuming saved progress after {cooled}s',elapsed_base=row.get('elapsed',0)+cooled)
  row['settings']['_resume']=True;row.pop('finished',None);row.pop('progress',None);row.pop('media',None)
  self.doc['paused']=False;self.thermal_job=None;self.thermal_since=None
  actual=_read_job_file(self.file(row));actual.update(status='queued',phase=row['phase'],message=row['message']);atomic(self.file(row),actual);self.save()
 def _thermal_tick(self,thermal):
  """Checkpoint-pause a hot running job; auto-resume it once cool.

  Returns True when dispatch must wait this tick. Cooling never fails a
  job, preserves queue order, and cancel stays available throughout.
  """
  if self.thermal_job:
   row=next((j for j in self.doc['jobs'] if j['id']==self.thermal_job),None)
   if row and row['engine']=='training' and row['status'] not in TERMINAL-{'paused'}:
    # The training service's own watcher suspends/resumes its process
    # tree from the same governor; the queue only mirrors its phase.
    if row.get('phase')!=self._cooling_phase(thermal) and thermal['cooling']:row.update(phase=self._cooling_phase(thermal),message='Trainer suspended; GPU released while cooling');self.save()
    return False
   if not row or row['status'] in TERMINAL-{'paused'}:
    self.thermal_job=None;self.thermal_since=None;self.doc['paused']=False
   elif row['status']=='paused':
    if not thermal['cooling']:self._thermal_resume(row)
    else:
     phase=self._cooling_phase(thermal)
     if row.get('phase')!=phase:
      row.update(phase=phase,message='Checkpoint saved; GPU released while cooling')
      actual=_read_job_file(self.file(row));actual.update(phase=phase,message=row['message']);atomic(self.file(row),actual);self.save()
     return True
   elif row['status'] in ('running','pausing'):
    return False  # pause already requested; normal tick shows progress
  if not thermal['cooling']:return False
  running=next((j for j in self.doc['jobs'] if j['status']=='running'),None)
  if running and running['engine']=='training':
   self.thermal_job=running['id'];self.thermal_since=self.thermal_since or time.time();return False
  if running and self.thermal_pause_failed!=running['id']:
   try:
    self.action(dict(action='pause',id=running['id']))
    self.thermal_job=running['id'];self.thermal_since=time.time()
    from studio_diagnostics import LOG,action_scope
    with action_scope(running.get('action')):
     LOG.record('warning','thermal',"GPU at %.0f C; checkpoint-pausing job to cool to %s C"%(thermal["temp_c"],thermal["resume_c"]),workspace=running['workspace'],job=running['id'])
   except Exception as exc:
    # Legacy/non-checkpoint worker: never kill the job for heat; log once.
    self.thermal_pause_failed=running['id']
    from studio_diagnostics import LOG,action_scope,exc_details
    with action_scope(running.get('action')):
     LOG.record('warning','thermal',f"GPU hot but job cannot checkpoint-pause ({exc}); letting it finish",workspace=running['workspace'],job=running['id'],details=exc_details(exc))
  return False
 def _watch_stalled(self,thermal):
  # PR-1 log-only stall watchdog. The 2026-12-29 wedge: two rows
  # queued at 01:12, nothing active, GPU idle, tick never
  # dispatched for ~1h05m until a backend restart -- and no record
  # anywhere named the state while it lasted. This watchdog is
  # that record: when every KNOWN legitimate blocker is absent
  # (not paused, not cooling, hub neither reserved nor busy, no
  # row running, workspace not pinned) yet a row has sat queued
  # past STALL_LOG_SECONDS, one error line names the state. It
  # takes NO action on the row -- no settle, no fail, no dispatch
  # -- because the stall's mechanism is still unnamed; the line
  # exists so its next occurrence names itself. Once per row per
  # stall: the id leaves the set when the row leaves the queue's
  # pending list.
  if self.doc.get('paused') or thermal['cooling'] or self.hub.reserved:return
  try:
   if self.hub.busy(include_queue=False):return
  except Exception:return
  if any(j['status'] in ('running','cancelling','pausing') for j in self.doc['jobs']):return
  pending=self.pending()
  self._stall_logged.intersection_update({j['id'] for j in pending})
  now=time.time()
  for row in pending:
   age=now-row.get('submitted',now)
   if age<STALL_LOG_SECONDS or row['id'] in self._stall_logged:continue
   if row['workspace'] in self.hub.store.operation_pins:continue
   self._stall_logged.add(row['id'])
   from studio_diagnostics import LOG,action_scope
   with action_scope(row.get('action')):
    LOG.record('error','queue','Job queued %ds with nothing active and no dispatch (stall watchdog: log-only, no action taken)'%age,workspace=row['workspace'],job=row['id'],details='engine=%s message=%r'%(row['engine'],row.get('message')))
 def _mirror_finishing(self):
  """Mirror 'finishing' rows (PR #130): generation has
  settled, the finish lane owns the tail. A terminal job
  file settles the queue row here -- including the media
  carry that used to happen at generation settle -- and a
  still-finishing file refreshes the displayed phase. Runs
  every tick, beside whatever generation is running: that
  beside-ness is the entire point of the lane."""
  for j in list(self.doc['jobs']):
   if j['status']!='finishing':continue
   if not self.file(j).exists():
    # Anti-stuck insurance (PR #130 race audit): a
    # finishing row whose record vanished (folder purged
    # mid-finish) would mirror nothing forever. Settle it
    # interrupted, the boot reconciliation's honest word,
    # instead of leaving the queue wedged on a ghost.
    j.update(status='interrupted',finished=time.time(),message='Finish record vanished mid-finish; settled as interrupted rather than left finishing forever.')
    self.save();continue
   actual=_read_job_file(self.file(j))
   if actual.get('status') in TERMINAL:
    j.update(status=actual['status'],finished=time.time(),message=actual.get('message',''),phase=actual.get('phase',''),elapsed=actual.get('elapsed',0))
    if actual['status']=='completed' and j['engine']!='training':
     media=actual.get('media')
     if not media:
      from studio_media import media_for_job
      media=media_for_job(self.file(j).parent,actual,self.hub.store.folder(j['workspace']))
      if media:actual['media']=media;atomic(self.file(j),actual)
     if media:j['media']=media
    from studio_diagnostics import LOG,action_scope
    with action_scope(j.get('action')):
     LOG.record('info','queue','Queue row settled from the job file (%s)' % actual['status'],workspace=j['workspace'],job=j['id'],details=actual.get('message') or None)
    self.save()
   elif actual.get('status')=='finishing' and actual.get('phase')!=j.get('phase'):
    j['phase']=actual.get('phase');self.save()
 def tick(self):
  with self.hub.gate,self.lock:
   thermal=self.thermal.refresh()
   self._watch_stalled(thermal)
   if self._thermal_tick(thermal):return
   if not getattr(self,'_finish_recovered',False):
    # Boot recovery for the finish lane (PR #130), once:
    # rows left 'finishing' by a backend stop are resumed
    # by their workspace's Studio (the lane's skip-success
    # rule makes the re-run safe). A broken resume must
    # never brick the tick.
    self._finish_recovered=True
    _studio=getattr(self.hub,'studio',None)
    if _studio is not None:
     for j in self.doc['jobs']:
      if j['status']=='finishing':
       try:_studio(j['workspace']).resume_finishing(j['id'])
       except Exception:pass
   self._mirror_finishing()
   running=next((j for j in self.doc['jobs'] if j['status'] in ('running','cancelling','pausing')),None)
   if running:
    actual=_read_job_file(self.file(running))
    if actual.get('status')=='finishing':
     # Generation settled its generation (PR #130): the
     # row leaves the running set, dispatch frees, and
     # _mirror_finishing owns the row from here.
     running.update(status='finishing',phase=actual.get('phase') or 'Finishing',message=actual.get('message',''))
     self.save()
     return
    if actual['status'] not in TERMINAL:
     actual=self._drain_finished_image(running,actual)
    if actual['status'] in TERMINAL:
     running.update(status=actual['status'],finished=time.time(),message=actual.get('message',''),phase=actual.get('phase',''),elapsed=actual.get('elapsed',0))
     if actual.get('training'):running['training']=actual['training']
     if actual.get('training_report'):running['training_report']=actual['training_report']
     if actual['status']=='completed' and running['engine']!='training':
      # Carry the job's server-side media metadata into the queue state;
      # probe here only when the worker did not already record it (e.g.
      # voice jobs), and persist it so /api/state sees it too.
      media=actual.get('media')
      if not media:
       from studio_media import media_for_job
       media=media_for_job(self.file(running).parent,actual,self.hub.store.folder(running['workspace']))
       if media:actual['media']=media;atomic(self.file(running),actual)
      if media:running['media']=media
     if self.thermal_job==running['id'] and actual['status']=='paused':running.update(phase=self._cooling_phase(thermal),message='Checkpoint saved; GPU released while cooling')
     # The polled settle speaks (PR #86): this mirror used to be
     # the ONLY settle for thread-side finishes and it logged
     # nothing, so a stale downstream read of a settled job
     # could not be refuted from the log. Every settle -- this
     # one and the finish paths' direct settle -- now leaves a
     # line under the job's action GUID. The line is recorded
     # BEFORE the save below, for the direct settle's reason
     # (the emit-order defect, Wan hardening): the evidence
     # is a precondition of the observable settle, never a
     # consequence racing behind it.
     from studio_diagnostics import LOG,action_scope
     with action_scope(running.get('action')):
      LOG.record('info','queue','Queue row settled from the job file (%s)' % actual['status'],workspace=running['workspace'],job=running['id'],details=actual.get('message') or None)
     self.save()
    else:
     stage,progress=actual.get('phase'),actual.get('progress')
     if running['engine']=='video' and not stage:
      from studio import phase
      stage,progress=phase(self.file(running).parent)
     phase=('Pausing at next safe checkpoint · '+(stage or 'Generating')) if running['status']=='pausing' else stage or 'Generating'
     if self.thermal_job==running['id']:phase=self._cooling_phase(thermal)+' · '+phase
     running.update(phase=phase,progress=progress,elapsed=running.get('elapsed_base',0)+max(0,round(time.time()-running['started'])))
    return
   if self.doc.get('paused'):return
   if self.hub.reserved or self.hub.busy(include_queue=False) or not self.pending():return
   row=self.pending()[0]
   _parent_id=row['settings'].get('continue_from')
   if _parent_id:
    # A continuation anchors on its parent's finished
    # pixels; while the parent is still in the finish lane
    # (PR #130) its video.mp4 is not final, so dispatch
    # holds -- the same wait the serial queue always
    # imposed, minus the parent's generation time.
    try:_parent_status=_read_job_file(self.hub.store.folder(row['workspace'])/PATHS['video']/_parent_id/'job.json').get('status')
    except (OSError,ValueError):_parent_status=None
    if _parent_status=='finishing':
     if row.get('phase')!='Waiting for the previous segment to finish':row.update(phase='Waiting for the previous segment to finish');self.save()
     return
   if thermal['cooling']:
    phase=self._cooling_phase(thermal)
    if row.get('message')!=phase:row.update(phase=phase,message=phase);self.save()
    return
   if row['workspace'] in self.hub.store.operation_pins:return
   from studio_diagnostics import action_scope
   try:
    # The whole dispatch -- swap, engine start, worker hand-off --
    # runs under the job's action GUID (contextvars do not follow
    # the queue thread's later ticks on their own), so every line
    # it produces joins the submission's flow.
    with action_scope(row.get('action')):
     st=self.hub.studio(row['workspace'])
     for instance in list(self.hub.instances.values()):
      if instance.image_service:instance.image_service.stop_for_generation()
     st.chat.stop()
     evict_error=self._evict_blocking_resident(row)
     if evict_error:raise ValueError(evict_error)
     if not self.available_gpu(row):row['message']='Waiting for GPU resources';return
     swap_error=self._ensure_model(row)
     if swap_error:raise ValueError(swap_error)
     if row['engine']=='image':
      # Last-hop wiring (Pluggable Models): start_image's SDXL branch
      # generates through THIS residency -- the same instance
      # _ensure_model just verified -- never a second load. Set fresh
      # on every image dispatch (None for non-model jobs).
      st.swap_residency=self.residency
     if row['engine']=='video' and _wan_video_target(row['settings']):
      # Video last-hop wiring (PR #84): a video job naming a
      # wan-diffusers model generates through THIS residency too --
      # the same instance _ensure_model just loaded and verified --
      # handed to Studio.start exactly as the image route hands it
      # to start_image. Loading the pipeline was never dispatch: the
      # pre-#84 tick left video rows without the residency, so
      # Studio.start fell into prepare() and the legacy H3 engine
      # invented a clip while the Wan pipeline sat resident, unused.
      # Non-Wan video rows are untouched: their start path never
      # reads swap_residency, byte-identical to before.
      st.swap_residency=self.residency
      # Direct settle (PR #86): the Wan finish thread settles its
      # own queue row on failure via this handle (see
      # settle_terminal), instead of leaving the row to the poll
      # alone. Set fresh on every Wan dispatch, exactly like
      # swap_residency; only the Wan finish path reads it.
      st.queue_settler=self
     self.hub.reserved=True;row.update(status='running',started=time.time());row.pop('message',None);self.save()
     if row['engine']=='training':self.training.start(row,dict(row['settings']),self.file(row))
     else:{'video':st.start,'image':st.start_image,'voice':st.voice.start}[row['engine']](dict(row['settings']))
   except Exception as exc:
    row.update(status='failed',finished=time.time(),message=str(exc));self.write_job(row);self.save()
    from studio_diagnostics import LOG
    with action_scope(row.get('action')):
     LOG.record_error('queue',str(exc),exc,workspace=row['workspace'],job=row['id'])
   finally:self.hub.reserved=False
 def start(self):
  def run():
   while not self.stopped.wait(1):
    try:self.tick()
    except Exception as exc:
     from studio_diagnostics import LOG
     LOG.record_error('queue',str(exc),exc)
  threading.Thread(target=run,daemon=True,name='studio-queue').start()
