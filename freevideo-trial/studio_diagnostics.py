"""Local bounded diagnostic events; never records request bodies, prompts or tokens.

This module is the Studio's one logging surface (PR #79). Every event
is one JSON line: ISO-8601 UTC time, level, component, workspace/job
when the context has them, a message, and -- on error paths -- details
carrying the underlying exception's type, text and traceback (see
format_error / Diagnostics.record_error). The house rule, from the
2026-12-25 logging overhaul: an error log or failure record that does
not carry the underlying exception/failure text is a defect. Logs are
written for the 3 AM reader, who has no other evidence.

EXACTNESS: every line also carries `site` -- where in the code it
happened, captured automatically at record time as
'module.py:function:line' of the CALLER (frames inside this module
are skipped, and so are ALL lambda frames: a record made from
inside a lambda is attributed to the lambda's caller. Forwarder
lambdas are the common case; a genuine lambda and a forwarder
cannot be told apart at frame level, so the semantics are stated,
not guessed). A call point where automatic capture is misleading
may pass site= explicitly.

CORRELATION: every ACTION (a job submission/dispatch, a generation,
a swap, a download, a training run, an HTTP request that fans out)
gets ONE GUID, minted at its origin, and every line that action
produces carries it in `action`, across modules and workers:

  Mint points: JobQueue.enqueue (adopting the current context's GUID
  when the submitting request already minted one), the engine-submit
  HTTP routes in studio.py (one GUID per request), and
  studio_downloads.enqueue for downloads. ensure_action() adopts-or-
  mints (and sets, at origins whose context IS the action's own
  lifetime); new_action() only mints -- the caller enters
  action_scope(guid), whose exit restores the prior context, so a
  minted GUID can never leak into a thread's next action.
  Propagation: a contextvar (ACTION) inside the process; the queue
  row and job.json carry it as `action` beside the job id (both are
  cross-referenced on the lines -- the GUID never replaces the job
  id); queue dispatch and the training watcher run inside
  action_scope(row's GUID), and studio's finish threads are wrapped
  the same way, because contextvars do not cross threads on their
  own; worker subprocesses receive it as the STUDIO_ACTION_GUID env
  var (video worker, trainer, voice worker), and the engine's
  prompt_vlm service forwards it into its worker's env and stamps
  it on its run report. Downloads are the exception by design: the
  detached worker's truth is its status file, so a download's GUID
  rides the queue item and the status row (written by the worker
  from the item) -- no env var is set for it, and nothing in the
  worker reads one.
  No action context: `action` is null. Never fabricated.

Extract one action's whole flow with: grep '"action": "<guid>"'
over the events log (studio-data/logs/events*.jsonl).
"""
import datetime,json,re,sys,threading,traceback,uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ACTION=ContextVar('studio_action',default=None)
_UNSET=object()
def new_action():
 """Mint a fresh action GUID. Does NOT touch the context: the
 caller enters action_scope(guid) with it, so the scope's exit
 restores the context to whatever it held before -- never to the
 scoped GUID itself. (The first cut set the var here and discarded
 the token, so the scope "restored" to its own GUID and the id
 leaked into whatever the thread did next, where an ensure_action
 mint point could adopt a dead action's GUID.)"""
 return uuid.uuid4().hex
def ensure_action():
 """The current context's GUID, minting one when the action starts
 here. Mint points call this so a nested origin (a queue enqueue
 inside a submit request) adopts the request's GUID instead of
 forking the flow."""
 guid=ACTION.get()
 if guid is None:guid=uuid.uuid4().hex;ACTION.set(guid)
 return guid
def current_action():
 return ACTION.get()
@contextmanager
def action_scope(guid):
 """Run a block (often on a worker thread or in the queue's tick)
 under an existing action GUID; restores the prior context after.
 A falsy guid is a no-op: the block's lines carry null, honestly."""
 if not guid:
  yield None;return
 token=ACTION.set(guid)
 try:yield guid
 finally:ACTION.reset(token)
def _caller_site():
 """'module.py:function:line' of the first frame outside this
 module that is not a lambda frame -- the caller's site, never
 this helper's. Lambda frames are skipped wholesale (see the
 module header: forwarder and genuine lambdas are
 indistinguishable here). None when the stack is exhausted."""
 frame=sys._getframe(1)
 try:
  while frame is not None:
   code=frame.f_code
   if Path(code.co_filename)!=Path(__file__) and code.co_name!='<lambda>':
    return '%s:%s:%d' % (Path(code.co_filename).name,code.co_name,frame.f_lineno)
   frame=frame.f_back
  return None
 finally:
  del frame
def format_error(exc):
 """One-line 'TypeName: message' for an exception, walking the
 explicit/implicit cause chain so a wrapped failure still names the
 original sin ('SwapError: load failed: ... caused by OSError: ...').
 Bounded: at most 8 links, each message truncated."""
 parts=[];seen=set();current=exc
 while current is not None and len(parts)<8 and id(current) not in seen:
  seen.add(id(current))
  text=str(current)
  parts.append('%s: %s' % (type(current).__name__,text[:500]) if text else type(current).__name__)
  current=current.__cause__ or current.__context__
 return ' caused by '.join(parts)
def exc_details(exc):
 """Details payload for an error record: format_error's one line,
 then the full traceback (the record store bounds the total)."""
 if exc is None:return None
 try:trace=''.join(traceback.format_exception(type(exc),exc,exc.__traceback__)).rstrip()
 except Exception:trace=''
 return format_error(exc)+'\n'+trace if trace else format_error(exc)
class Diagnostics:
 def __init__(self,directory=None):self.directory=Path(directory or ROOT/'studio-data/logs');self.lock=threading.RLock();self.last_error=None
 def clean(self,value):
  text=str(value or '')[:16000]
  text=re.sub(r'(?i)(bearer\s+|api[-_ ]?key[=: ]+|token[=: ]+)[^\s,;\"\']+',r'\1[redacted]',text)
  return text
 def record(self,level,component,message,workspace=None,job=None,details=None,site=None,action=_UNSET):
  row=dict(id=uuid.uuid4().hex,time=datetime.datetime.now(datetime.timezone.utc).isoformat(),level=level,component=component,message=self.clean(message),workspace=workspace,job=job,site=site or _caller_site(),action=ACTION.get() if action is _UNSET else action)
  if details:row['details']=self.clean(details)
  try:
   with self.lock:
    self.directory.mkdir(parents=True,exist_ok=True);file=self.directory/'events.jsonl'
    if file.exists() and file.stat().st_size>5*1024**2:
     for index in (2,1):
      source=self.directory/f'events.{index}.jsonl'
      if source.exists():source.replace(self.directory/f'events.{index+1}.jsonl')
     file.replace(self.directory/'events.1.jsonl')
    with file.open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
   self.last_error=None
  except OSError as exc:self.last_error=str(exc)
  return row['id']
 def record_error(self,component,message,exc=None,workspace=None,job=None,details=None,level='error',site=None,action=_UNSET):
  """The error-path record: message plus the exception's type, text
  and traceback in details. Callers pass the exception they caught;
  a failure recorded without it is the defect this helper exists to
  end. `details` (extra context) rides ahead of the traceback."""
  parts=[]
  if details:parts.append(str(details))
  traced=exc_details(exc)
  if traced:parts.append(traced)
  return self.record(level,component,message,workspace,job,'\n'.join(parts) if parts else None,site=site,action=action)
 def events(self,limit=300):
  rows=[]
  with self.lock:
   for file in [*(self.directory/f'events.{i}.jsonl' for i in (3,2,1)),self.directory/'events.jsonl']:
    if not file.exists():continue
    try:
     with file.open(encoding='utf-8') as stream:
      from collections import deque
      lines=deque(stream,maxlen=limit)
     for line in lines:
      try:rows.append(json.loads(line))
      except ValueError:pass
    except OSError:continue
  return rows[-limit:]
 def view(self,store=None,source='events'):
  sources={'backend':ROOT/'logs/studio.err.log','chat':ROOT/'studio-data/chat-runtime/worker.log','backend-output':ROOT/'logs/studio.log'}
  if source!='events':
   if source not in sources:raise ValueError('Unknown log source')
   try:
    with sources[source].open('rb') as stream:stream.seek(max(0,sources[source].stat().st_size-65536));raw=stream.read(65536).decode('utf-8',errors='replace')
   except FileNotFoundError:raw='No log entries yet.'
   return dict(source=source,text=self.clean(raw[-16000:]),sources=list(sources),storage_error=self.last_error)
  rows=self.events()
  if store:
   for workspace in store.listing():
    for kind,sub in [('image','image-jobs'),('video','jobs'),('voice','voices/jobs')]:
     for file in (store.folder(workspace['id'])/sub).glob('*/job.json'):
      try:
       job=json.loads(file.read_text(encoding='utf-8'))
       if job.get('status') not in ('failed','interrupted','completed','cancelled','canceled'):continue
       rows.append(dict(id='history-'+job['id'],time=datetime.datetime.fromtimestamp(job.get('started',0),datetime.timezone.utc).isoformat(),level='error' if job.get('status') in ('failed','interrupted') else 'warning' if job.get('status') in ('cancelled','canceled') else 'info',component=kind,message=self.clean(job.get('message') or 'Generation '+job['status']),workspace=workspace['id'],job=job['id'],historical=True))
      except (OSError,ValueError,KeyError):continue
  return dict(source=source,events=sorted(rows,key=lambda r:r.get('time',''),reverse=True)[:500],sources=list(sources),storage_error=self.last_error)

LOG=Diagnostics()
