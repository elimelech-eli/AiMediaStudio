"""Detached, agent-free model download worker (Downloads PR, 2026-12-24).

Eli's law (STUDIO_RULES.md, 2026-12-24): model downloads -- especially
multi-GB ones -- must not compromise running Studio work and must
consume NO agent usage beyond firing the installing script. So the
download itself no longer runs in the backend process (the pre-PR
design ran it on a daemon thread inside studio.py, where a backend
restart/deploy killed it mid-file and its state file lied about the
corpse). Instead:

- The backend (studio_models.Models.install) only ENQUEUES a manifest
  (the verified plan() output: pinned files with sizes + sha256) into
  download-queue.json and spawns this worker DETACHED, then returns.
  No download I/O ever happens in the backend process.
- The worker (studio_download_worker.py, this module's run_worker)
  is a standalone process: it survives backend restarts, deploys and
  SSH session deaths, and can equally be started by hand or by a
  Windows scheduled task with the same CLI. It processes the queue
  one model at a time, in request order.
- Downloads resume: each file lands in the same <id>.partial staging
  folder the old in-process path used, via HTTP Range against the
  persistent partial -- a killed/restarted worker resumes at the byte
  offset, never from zero (a server that answers 200 to a Range
  request is the one honest exception: that file restarts, stated in
  the status error trail). The transport is byte-exact by
  construction (Debts PR): a 206 body's declared Content-Range start
  must match the resume offset before a byte is appended, reads are
  capped at the manifest's remaining byte count so an over-long
  body can never inflate the partial, and a complete-length partial
  that fails verification is discarded (it could only ever re-fail)
  while an incomplete one -- an honest prefix -- stays for resume.
  Every file is verified (size + sha256, or
  the git blob hash when the pin carries no sha256 -- the exact
  semantics plan()/_install always used) BEFORE finalize; finalize
  is atomic (verified-model.json into the staging folder, then one
  os.replace into place, then and only then the installed record is
  written to registry.json).
- Truth lives in download-worker-state.json: per download -- id
  (model), download_id, state queued/downloading/verifying/complete/
  failed/cancelled, bytes done/total, current file, error. The
  backend reads THAT (keyed by download id + the installed flag),
  never a stale aggregate. Status reads tolerate a missing or
  half-written file.
- Coexistence: the worker never touches the GPU, drops its own
  priority below normal, and throttles to a bandwidth cap --
  download-settings.json 'bandwidth_cap_bps' in the models root,
  default DEFAULT_BANDWIDTH_CAP_BPS (20 MiB/s, sized for multi-GB
  pulls sharing the machine); 0 disables the cap.
"""
import hashlib,json,os,sys,time,urllib.request,uuid
from pathlib import Path
from workspace_store import atomic,contained

QUEUE_FILE='download-queue.json'
STATUS_FILE='download-worker-state.json'
CANCEL_FILE='download-cancel.json'
SETTINGS_FILE='download-settings.json'
LOG_FILE='download-worker.log'
DEFAULT_BANDWIDTH_CAP_BPS=20*1024*1024
CHUNK=256*1024
HEARTBEAT_STALE_SECONDS=60
ACTIVE_STATES=('queued','downloading','verifying')

def _read_json(path):
 try:return json.loads(Path(path).read_text(encoding='utf-8'))
 except (OSError,ValueError):return None

def read_status(root):
 """Tolerant status read: missing/corrupt/half-written -> None."""
 data=_read_json(Path(root)/STATUS_FILE)
 return data if isinstance(data,dict) else None

def read_queue(root):
 data=_read_json(Path(root)/QUEUE_FILE)
 return data if isinstance(data,list) else []

def bandwidth_cap_bps(root):
 """Settings value with a sane default; env wins for one-off runs."""
 env=os.environ.get('STUDIO_DOWNLOAD_CAP_BPS')
 if env:
  try:return max(0,int(env))
  except ValueError:pass
 data=_read_json(Path(root)/SETTINGS_FILE)
 if isinstance(data,dict) and isinstance(data.get('bandwidth_cap_bps'),int):
  return max(0,data['bandwidth_cap_bps'])
 return DEFAULT_BANDWIDTH_CAP_BPS

def worker_script():
 return Path(__file__).resolve().parent/'studio_download_worker.py'

def worker_alive(root):
 status=read_status(root)
 if not status:return False
 worker=status.get('worker') or {}
 return worker.get('state')=='running' and time.time()-float(worker.get('heartbeat') or 0)<HEARTBEAT_STALE_SECONDS

def downloads_active(root):
 """True while any download is in flight under a live worker."""
 if not worker_alive(root):return False
 status=read_status(root) or {}
 return any(d.get('state') in ACTIVE_STATES for d in status.get('downloads') or [])

def latest_download(root):
 status=read_status(root)
 rows=(status or {}).get('downloads') or []
 return rows[-1] if rows else None

def enqueue(root,plan,workspace=None):
 """Append a manifest to the queue (deduped per model while one is
 active/queued) and seed its status row. Returns the download row.
 Pure file I/O -- no network, no worker spawn (the caller spawns)."""
 root=Path(root);root.mkdir(parents=True,exist_ok=True)
 queue=read_queue(root)
 status=read_status(root) or {'version':1,'worker':{},'downloads':[]}
 for row in status.get('downloads') or []:
  if row.get('id')==plan['id'] and row.get('state') in ACTIVE_STATES:
   return row
 download_id=uuid.uuid4().hex
 # Action correlation (PR #79): a download is an action -- adopt the
 # caller's GUID when the request context minted one, else mint
 # here. The queue item and the status row carry it, and the worker
 # copies it from the item onto the status rows it writes: the
 # status file is the worker's truth, so that is where the GUID
 # joins the flow. No env var is set for the worker spawn -- the
 # worker is a long-lived process serving many actions, and
 # nothing in it reads STUDIO_ACTION_GUID.
 from studio_diagnostics import ensure_action
 action=ensure_action()
 row=dict(download_id=download_id,id=plan['id'],action=action,state='queued',done=0,
          total=plan['bytes'],file=None,error=None,started=None,
          finished=None,workspace=workspace)
 queue.append(dict(download_id=download_id,plan=plan,action=action,
                   workspace=workspace,enqueued=time.time()))
 atomic(root/QUEUE_FILE,queue)
 status.setdefault('downloads',[]).append(row)
 status['downloads']=status['downloads'][-20:]
 atomic(root/STATUS_FILE,status)
 return row

def request_cancel(root,download_id=None):
 """Backend -> worker cancel signal (a file: the worker polls it
 between chunks; partials stay on disk for a later resume)."""
 status=read_status(root) or {}
 rows=status.get('downloads') or []
 if download_id is None:
  active=[r for r in rows if r.get('state') in ACTIVE_STATES]
  if not active:return {'ok':True}
  download_id=active[-1]['download_id']
 atomic(Path(root)/CANCEL_FILE,{'download_id':download_id,'at':time.time()})
 return {'ok':True}

def _cancel_requested(root,download_id):
 data=_read_json(Path(root)/CANCEL_FILE)
 return bool(data and data.get('download_id')==download_id)

def _file_hashes(total):
 """Fresh (sha256, git-blob sha1) state for one manifest file --
 the git preimage is the blob header plan() pins for files that
 carry no sha256."""
 sha=hashlib.sha256();git=hashlib.sha1()
 git.update(('blob '+str(total)+'\0').encode())
 return sha,git

def _content_range_start(headers):
 """The start offset a 206 response's Content-Range declares, or
 None when the header is absent or unparseable -- in which case
 the body's alignment with the partial is unprovable and the
 caller must refuse the body. Only the start is judged here; the
 manifest's size + hash verification remains the gate for the
 rest of the bytes."""
 value=None
 try:value=headers.get('Content-Range')
 except AttributeError:value=None
 if not value:return None
 try:
  unit,span=str(value).split(None,1)
  if unit.lower()!='bytes':return None
  return int(span.split('-',1)[0])
 except (ValueError,IndexError):
  return None

def ensure_worker(root):
 """Spawn the worker detached if it is not already running. A second
 launch for a running worker is a no-op. Raises ValueError with the
 remedy when the worker script is not installed -- the backend must
 never silently fall back to in-process downloading."""
 root=Path(root)
 if worker_alive(root):return False
 script=worker_script()
 if not script.is_file():
  raise ValueError('Download worker is not installed (%s is missing) -- run Update-Studio.ps1 / the Studio installer first; downloads are never run inside the Studio process' % script)
 kwargs={}
 if os.name=='nt':
  DETACHED_PROCESS=0x00000008;CREATE_NEW_PROCESS_GROUP=0x00000200
  kwargs['creationflags']=DETACHED_PROCESS|CREATE_NEW_PROCESS_GROUP
 else:
  kwargs['start_new_session']=True
 log=open(root/LOG_FILE,'ab')
 try:
  import subprocess
  subprocess.Popen([sys.executable,str(script),'--root',str(root)],
                   stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                   close_fds=True,**kwargs)
 except OSError as exc:
  raise ValueError('Download worker could not be started: %s' % exc)
 return True

def lower_priority():
 """Below-normal priority, best effort, never fatal: Windows via
 SetPriorityClass(BELOW_NORMAL_PRIORITY_CLASS); POSIX via nice(5)."""
 try:
  if os.name=='nt':
   import ctypes
   ctypes.windll.kernel32.SetPriorityClass(
    ctypes.windll.kernel32.GetCurrentProcess(),0x00004000)
  else:
   os.nice(5)
 except Exception:
  pass

class _Status:
 def __init__(self,root):
  self.root=Path(root)
  self.data=read_status(self.root) or {'version':1,'worker':{},'downloads':[]}
  self.data.setdefault('downloads',[])
 def row(self,download_id):
  for row in self.data['downloads']:
   if row.get('download_id')==download_id:return row
  return None
 def write(self,worker_state='running'):
  self.data['worker']={'pid':os.getpid(),'state':worker_state,
                       'heartbeat':time.time()}
  atomic(self.root/STATUS_FILE,self.data)

class Worker:
 """Processes the queue one model at a time, in request order.
 opener is injectable for tests; production passes the Studio's
 SafeRedirect opener (built by the CLI entry point)."""
 def __init__(self,root,opener=None,cap_bps=None):
  self.root=Path(root)
  self.opener=opener or urllib.request.build_opener()
  self.cap=bandwidth_cap_bps(self.root) if cap_bps is None else cap_bps
  self.status=_Status(self.root)

 def run(self):
  lower_priority()
  while True:
   queue=read_queue(self.root)
   if not queue:
    self.status.write(worker_state='idle')
    return
   item=queue[0]
   try:self._process(item)
   finally:
    queue=read_queue(self.root)
    queue=[q for q in queue if q.get('download_id')!=item.get('download_id')]
    atomic(self.root/QUEUE_FILE,queue)

 def _stage_dir(self,plan):
  """The staging folder for a plan. Model plans stage at
  <id>.partial beside their destination; an optional-file plan
  (kind='optional-file', PR #79) names its own stage_name because
  its plan id ('image-optional:<row id>') is a state-file key, not
  a legal Windows folder name."""
  return self.root/(plan.get('stage_name') or plan['id']+'.partial')

 def _process(self,item):
  plan=item['plan'];id=plan['id'];download_id=item['download_id']
  row=self.status.row(download_id)
  if row is None:
   row=dict(download_id=download_id,id=id,action=item.get('action'),
            state='queued',done=0,
            total=plan['bytes'],file=None,error=None,started=None,
            finished=None,workspace=item.get('workspace'))
   self.status.data['downloads'].append(row)
  elif row.get('action') is None and item.get('action'):
   row['action']=item['action']
  row.update(state='downloading',started=row.get('started') or time.time(),
             error=None)
  row['done']=self._staged_bytes(plan)
  self.status.write()
  stage=self._stage_dir(plan);stage.mkdir(parents=True,exist_ok=True)
  try:
   for file_row in plan['files']:
    if _cancel_requested(self.root,download_id):
     raise InterruptedError('Model download cancelled')
    self._download_file(plan,stage,file_row,row)
   row['state']='verifying';self.status.write()
   if plan.get('kind')=='optional-file':
    self._finalize_optional(plan,stage)
   else:
    target=self.root/id
    if target.exists():
     raise ValueError('Model destination already exists; no overwrite performed')
    atomic(stage/'verified-model.json',plan)
    os.replace(stage,target)
    self._register_installed(plan,target)
   row.update(state='complete',done=plan['bytes'],file=None,
              finished=time.time())
  except InterruptedError:
   row.update(state='cancelled',finished=time.time())
  except Exception as exc:
   row.update(state='failed',error=str(exc),finished=time.time())
  self.status.write()

 def _finalize_optional(self,plan,stage):
  """Optional image-pack component finalize (PR #79): the plan's
  single file was downloaded into staging and verified by
  _download_file (size + pinned sha256 -- the same gate the retired
  in-process path applied); it lands at the plan's target_file
  inside the installed image pack, atomically, and the registry's
  optional_verified record -- the record Models.image_optional()
  reads -- is written here, by the worker, exactly as
  _register_installed writes model records. An existing target at
  the DECLARED size refuses (already installed -- the same refusal
  download_optional makes at enqueue); an existing target at any
  OTHER size is replaced: that is the explicit size-mismatch state
  the pre-worker path repaired by replacing at finalize, and the
  staged bytes here are verified, so the repair is safe. (The
  first worker cut refused ANY existing target, which made a
  wrong-size component unrepairable by re-downloading.)"""
  import shutil
  file_row=plan['files'][0]
  source=stage/file_row['file']
  target=Path(plan['target_file'])
  if target.exists() and target.stat().st_size==file_row['bytes']:
   raise ValueError('Optional component destination already exists; no overwrite performed')
  target.parent.mkdir(parents=True,exist_ok=True)
  os.replace(source,target)
  shutil.rmtree(stage,ignore_errors=True)
  registry_path=self.root/'registry.json'
  state=_read_json(registry_path)
  if not isinstance(state,dict):state={'selected':{},'installed':{}}
  state.setdefault('optional_verified',{})[plan['optional_id']]=file_row.get('sha256')
  atomic(registry_path,state)

 def _staged_bytes(self,plan):
  stage=self._stage_dir(plan);total=0
  for file_row in plan['files']:
   path=stage/file_row['file']
   if path.is_file():total+=min(path.stat().st_size,file_row['bytes'])
  return total

 def _register_installed(self,plan,target):
  entry_file=plan.get('file')
  model_path=target/entry_file if entry_file else target
  record=dict(path=str(model_path),verified=True,revision=plan['revision'],
              adapter=plan.get('engine'),bytes=plan['files'][0]['bytes'] if entry_file else plan['bytes'],
              sha256=plan['files'][0].get('sha256') if entry_file else None)
  registry_path=self.root/'registry.json'
  state=_read_json(registry_path)
  if not isinstance(state,dict):state={'selected':{},'installed':{}}
  state.setdefault('installed',{})[plan['id']]=record
  atomic(registry_path,state)

 def _download_file(self,plan,stage,file_row,row):
  path=contained(stage,stage/file_row['file'])
  path.parent.mkdir(parents=True,exist_ok=True)
  total=file_row['bytes']
  done=path.stat().st_size if path.is_file() else 0
  if done>total:path.unlink();done=0
  sha,git=_file_hashes(total)
  if done:
   with path.open('rb') as existing:
    for block in iter(lambda:existing.read(1024*1024),b''):
     sha.update(block);git.update(block)
  row['file']=file_row['file'];self.status.write()
  if done<total:
   headers={'Range':'bytes=%d-' % done} if done else {}
   request=urllib.request.Request(file_row['url'],headers=headers)
   incoming=self.opener.open(request,timeout=60)
   status_code=getattr(incoming,'status',200)
   def restart():
    # The body about to arrive starts at byte 0 whatever the resume
    # offset was: this one file restarts from zero (a 200 body
    # cannot be trusted as a continuation of the partial).
    nonlocal done,sha,git
    row['done']-=done
    done=0;sha,git=_file_hashes(total)
   if status_code==206:
    # A 206 is a promise about WHERE the body starts; check it
    # before a single byte is appended. The pre-fix loop trusted
    # the status alone, so a proxy/CDN answering 206 with a range
    # starting anywhere else spliced foreign bytes into the
    # partial at the resume offset -- the oversize, checksum-
    # failing partials of the 2026-12-24 deployment, which curl
    # (it validates Content-Range) never produced.
    start=_content_range_start(incoming.headers)
    if start is None:
     raise ValueError('Download server answered 206 without a usable Content-Range for %s; refusing to append unverifiable bytes to the partial' % file_row['file'])
    if start==0 and done:
     restart()
    elif start!=done:
     raise ValueError('Download server answered a range starting at byte %d for a resume at byte %d (%s); refusing to splice it into the partial' % (start,done,file_row['file']))
   elif done:
    # Server ignored the Range request: this one file restarts
    # from zero.
    restart()
   started=time.time();session=0
   def take(block):
    nonlocal done,session
    if _cancel_requested(self.root,row['download_id']):
     raise InterruptedError('Model download cancelled')
    outgoing.write(block);sha.update(block);git.update(block)
    done+=len(block);session+=len(block)
    row['done']+=len(block)
    if self.cap:
     lag=session/self.cap-(time.time()-started)
     if lag>0:time.sleep(min(lag,5))
    self.status.write()
   with incoming,path.open('ab' if done else 'wb') as outgoing:
    try:
     # The partial may only ever hold the bytes the server sent
     # for the declared range: reads are capped at the manifest's
     # remaining byte count, so an over-long body (a duplicated
     # tail, an inflated Content-Length) can never inflate the
     # partial past the declared size -- surplus bytes stay in
     # the socket, and size + hash verification judges the rest.
     while done<total:
      block=incoming.read(min(CHUNK,total-done))
      if not block:break
      take(block)
    except Exception as exc:
     # A dropped connection surfaces as IncompleteRead carrying the
     # bytes it did receive; salvage them into the partial so the
     # resume offset is honest, then let the failure stand.
     partial=getattr(exc,'partial',None)
     if isinstance(partial,(bytes,bytearray)) and partial:
      take(bytes(partial)[:total-done])
     raise
    outgoing.flush();os.fsync(outgoing.fileno())
  size=path.stat().st_size
  if size!=total or (file_row.get('sha256') and sha.hexdigest().lower()!=str(file_row['sha256']).lower()) or (not file_row.get('sha256') and git.hexdigest().lower()!=str(file_row['blob']).lower()):
   if size==total:
    # Complete-length but wrong bytes: no append can ever turn
    # this partial into the pinned file, and keeping it would
    # re-fail the identical check on every later attempt (a
    # retry starts from this same folder) -- the 2026-12-24
    # incident needed manual surgery for exactly this. Discard
    # it so a retry downloads the file fresh. An INCOMPLETE
    # partial is an honest prefix and stays for resume.
    path.unlink()
   raise ValueError('Model checksum or size verification failed')

def run_worker(root,opener=None):
 Worker(root,opener=opener).run()
