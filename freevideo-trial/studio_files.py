"""Atomic JSON writes resilient to brief Windows readers/scanners and concurrent writers.

THE SHARED-FILE CONTRACT (PR #89, the flake-elimination decision):
a worker-owned job file (job.json) is written ONLY through
atomic_json and read ONLY through read_json, house-wide. The two
sides carry the SAME bounded sharing tolerance -- 12 attempts,
.025*2^n backoff capped at .25 -- because on Windows a sharing
denial is a normal condition of these files' lifecycle, not an
error: a reader arriving mid-replace can be denied, and an open
reader blocks the replace in turn. A writer that retries beside
a reader that does not is a defect (PR #88's CI failure: the
queue's bare poll read raised out of tick and the settle never
happened that pass, 3 runs out of 3).

The alternative -- moving the queue's settle signal off the
file -- was considered and rejected in the same PR: the file's
durability IS the crash-recovery record (a restarted backend
re-reads job files to settle rows 'interrupted'), so the settle
keeps polling the file and every poll reads it under this
contract. A denial that outlives the bound still raises on both
sides; the caller's own cadence (the queue's next tick, a
request's error surface) is the recovery, never a silent
swallow."""
import json,os,tempfile,time
from pathlib import Path

def read_json(path):
 """Read a job file the reader does not own the pen for, under
 atomic_json's exact bounded discipline: 12 attempts on
 PermissionError with the writer's own backoff; a denial past
 the bound raises. Mirrors the helper PR #88 added privately
 to studio_queue (_read_job_file, now an alias of this)."""
 path=Path(path)
 for attempt in range(12):
  try:return json.loads(path.read_text(encoding='utf-8'))
  except PermissionError:
   if attempt==11:raise
   time.sleep(min(.025*2**attempt,.25))

def atomic_json(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 descriptor,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
 temporary=Path(name)
 try:
  with os.fdopen(descriptor,'w',encoding='utf-8') as stream:
   json.dump(value,stream,ensure_ascii=False,indent=2);stream.flush();os.fsync(stream.fileno())
  for attempt in range(12):
   try:os.replace(temporary,path);return
   except PermissionError:
    if attempt==11:raise
    time.sleep(min(.025*2**attempt,.25))
 finally:
  try:temporary.unlink(missing_ok=True)
  except OSError:pass
