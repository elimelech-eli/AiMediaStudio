from studio_attachments import DOCUMENTS as TEXT_FORMATS
"""Small loopback-only creation UI; uses the existing managed engine without ComfyUI."""
import traceback
from studio_diagnostics import LOG
import json, os, secrets, subprocess, threading, time, uuid, sys, shutil, re, ipaddress, math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from contextvars import ContextVar
from contextlib import contextmanager
from functools import wraps
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parent
# Path relocation (studio_config): env > studio.local.json beside the app
# > legacy in-tree layout > fresh-install defaults. With no config/env an
# existing install (media-workspaces/ in the app tree, e.g. D:\LEXI_App)
# resolves exactly as before; a fresh clone gets data under
# %USERPROFILE%\AiMediaStudio-data and runtime under <app>/media-runtime.
# Resolution only: no data is moved or copied here. Workspace-scoped
# roots below (ContextVar) are unchanged and still override DATA.
from studio_config import resolve_paths
from studio_files import read_json
PATHS = resolve_paths(app_hint=ROOT.parent)
PROJECT = PATHS.app_root
DATA = PATHS.studio_data_root
WORKSPACES = PATHS.workspaces_root
RUNTIME = PATHS.runtime_root
sys.path.insert(0,str(ROOT/'FreeVideo'))
IMAGE_JOBS = DATA / 'image-jobs'
VOICE_DATA = DATA / 'voices'
UPLOADS = DATA / 'uploads'
JOBS = DATA / 'jobs'
PORT = 57846
TOKEN = secrets.token_urlsafe(32)
# --- Trusted public origin for the local guard (PR #53) ---
# Eli's Studio is also reachable through a public gate (Tailscale
# Funnel -> Caddy -> this local listener). Browsers arriving through
# the gate send Origin: https://<public-host>, which the local-request
# guard in workspace_POST historically rejected, leaving the gated UI
# read-only in practice (every mutation 403'd). The guard now accepts
# ONE configured public origin in addition to the local origin; the
# per-boot token above stays required and arbitrary origins stay
# rejected. Configure via the STUDIO_PUBLIC_ORIGIN env var at boot, or
# a JSON file public-origin.json in the studio-data root:
# {"origin": "https://host"} (scheme + host, no path). The hostname is
# deployment configuration, never hard-coded here. The file is
# re-read when it changes, so the gate can be rewired without a
# backend restart.
PUBLIC_ORIGIN_ENV = os.environ.get('STUDIO_PUBLIC_ORIGIN', '').strip()
PUBLIC_ORIGIN_FILE = DATA / 'public-origin.json'
_public_origin_cache = {'key': None, 'value': None}
def _normalize_origin(value):
    # Canonical 'scheme://host[:port]' or None. An Origin has no path,
    # query or fragment; a trailing slash in config is tolerated.
    if not value or not isinstance(value, str):return None
    parts = urlparse(value.strip().rstrip('/'))
    if parts.scheme not in ('http', 'https') or not parts.netloc or parts.path or parts.query or parts.fragment:return None
    return '%s://%s' % (parts.scheme.lower(), parts.netloc.lower())
def public_origin():
    configured = _normalize_origin(PUBLIC_ORIGIN_ENV)
    if configured:return configured
    try:
        stat = PUBLIC_ORIGIN_FILE.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        if _public_origin_cache['key'] == key:return _public_origin_cache['value']
        data = json.loads(PUBLIC_ORIGIN_FILE.read_text(encoding='utf-8-sig'))
        value = _normalize_origin(data.get('origin') if isinstance(data, dict) else None)
    except (OSError, ValueError):
        key, value = None, None
    _public_origin_cache.update(key=key, value=value)
    return value
def _active_audits():
    # Audit WIP for /api/state and /api/queue (PR #53): the local
    # auditor registers runs as status files under the auditor root
    # (Install-Studio.ps1 installs it at <workspaces>/auditor, which
    # is also studio_auditor's default root). Guarded: a broken
    # activity directory must never break state.
    try:
        from studio_audit_activity import active_audits
        return active_audits(WORKSPACES / 'auditor')
    except Exception:
        return []
# --- Opt-in Tailscale remote access (off unless STUDIO_REMOTE_ENABLE=1) ---
# The remote listener binds only to the PC's Tailscale address, requires a
# bearer token, and serves a route allowlist. Localhost behavior is unchanged.
# Fail-closed means NO REMOTE LISTENER on misconfiguration or bind failure;
# it never locks Eli out of his own local Studio (see __main__).
REMOTE_ENABLE=os.environ.get('STUDIO_REMOTE_ENABLE')=='1'
REMOTE_BIND=os.environ.get('STUDIO_REMOTE_BIND','').strip()
REMOTE_TOKEN=os.environ.get('STUDIO_REMOTE_TOKEN','').strip()
REMOTE_HOST=os.environ.get('STUDIO_REMOTE_HOST','').strip().lower().rstrip('.')
REMOTE_ALLOW_IPS={x.strip() for x in os.environ.get('STUDIO_REMOTE_ALLOW_IPS','').split(',') if x.strip()}
REMOTE_ALLOW_CANCEL=os.environ.get('STUDIO_REMOTE_ALLOW_CANCEL','1')!='0'  # Eli opted in; set =0 to disable
REMOTE_STRICT=os.environ.get('STUDIO_REMOTE_STRICT')=='1'
REMOTE_SERVE_PORT=os.environ.get('STUDIO_REMOTE_SERVE_PORT','8443').strip()  # tailscale serve https port
# Eli 2026-12-19: Nyxie gets every Studio capability remotely, all
# workspaces included. STUDIO_REMOTE_WORKSPACES unset = all workspaces;
# set it (free-work / 32-hex IDs) only to opt back into pinning.
REMOTE_WORKSPACES={x.strip() for x in os.environ.get('STUDIO_REMOTE_WORKSPACES','').split(',') if x.strip()}
TAILNET=ipaddress.ip_network('100.64.0.0/10')
TAILNET6=ipaddress.ip_network('fd7a:115c:a1e0::/48')
def _in_tailnet(ip):
    try:return ipaddress.ip_address(ip) in TAILNET or ipaddress.ip_address(ip) in TAILNET6
    except ValueError:return False
REMOTE_CONFIG_ERROR=None
def _remote_token_ok(token):
    # Length alone accepts 'aaaa...'. Require distinctness + Shannon entropy;
    # a generated base64/hex token (48 random bytes recommended) passes easily.
    if len(token)<32 or any(c.isspace() for c in token):return False
    counts={}
    for c in token:counts[c]=counts.get(c,0)+1
    if len(counts)<10 or max(counts.values())>len(token)*0.4:return False
    if -sum((n/len(token))*math.log2(n/len(token)) for n in counts.values())<3.0:return False
    return not any(len(token)%p==0 and token==token[:p]*(len(token)//p) for p in range(1,17))
if REMOTE_ENABLE:
    _remote_errors=[]
    try:
        if ipaddress.ip_address(REMOTE_BIND) not in TAILNET:_remote_errors.append('STUDIO_REMOTE_BIND must be a Tailscale 100.64.0.0/10 address')
    except ValueError:_remote_errors.append('STUDIO_REMOTE_BIND must be a Tailscale 100.64.0.0/10 address')
    for _ip in REMOTE_ALLOW_IPS:
        if not _in_tailnet(_ip):_remote_errors.append('STUDIO_REMOTE_ALLOW_IPS must contain only Tailscale addresses');break
    if REMOTE_HOST and not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)+',REMOTE_HOST):
        _remote_errors.append('STUDIO_REMOTE_HOST must be a bare MagicDNS hostname (no scheme, port, path, or trailing junk)')
    if not _remote_token_ok(REMOTE_TOKEN):
        _remote_errors.append('STUDIO_REMOTE_TOKEN must be 32+ chars of high-entropy random text (generate 48 random bytes as base64/hex; repeated or low-variety tokens are rejected)')
    if any(not re.fullmatch(r'[0-9a-f]{32}|free-work',w) for w in REMOTE_WORKSPACES):
        _remote_errors.append('STUDIO_REMOTE_WORKSPACES entries must be free-work or 32-hex project IDs')
    if _remote_errors:
        REMOTE_CONFIG_ERROR='; '.join(_remote_errors);REMOTE_ENABLE=False
# Model-manager status/control is remote by Eli's explicit opt-in
# (2026-12-19): narrow optional-components status only, never the full
# /api/settings payload (it carries local storage paths). Bearer token,
# tailnet IP allowlist and workspace pinning still apply unchanged.
# Eli 2026-12-19: full remote capability. Every GET route Studio serves
# is remote, behind bearer token + tailnet IP allowlist + rate limit.
# '/' is served with the local mutation token redacted (see workspace_GET).
REMOTE_GET_PATHS={'/','/api/state','/api/job/status','/api/queue','/api/characters','/api/settings/models/optional','/api/logs','/api/tree','/api/settings','/api/settings/instructions','/api/chat/runtime','/api/chat/state','/api/health','/api/settings/thermal','/api/training','/api/library','/studio-training.js','/studio-library.js',
'/studio-scene.js','/studio-scene.css','/studio-characters.js','/studio-queue.js','/studio-images.js','/studio-video-tools.js','/studio-voice.js','/studio-chat.js','/studio-settings-view.js','/studio-settings-view.css','/studio-instructions.js','/studio-chat-layout.js','/studio-chat-layout.css','/studio-work-models.js','/studio-admin.js','/studio-projects.js','/studio-tree.js','/studio-chat-cards.js','/studio-diagnostics.js','/studio-shell.js','/studio-shell.css'}
REMOTE_GET_PREFIXES=('/image/','/video/','/combined/','/audio/','/audio-chain/','/voice-reference/','/asset/','/project-export/','/training-sample/','/library-file/')
# Join/frame (video stitching / last-frame export) are remote by default at
# Eli's direction (2026-12-19), no opt-in flag; bearer token, tailnet IP
# allowlist and workspace pinning still apply unchanged. Cancels stop
# whatever job is running in the workspace (including Eli's own local job),
# so they keep their separate opt-out above.
# Every POST route Studio serves is remote, incl. character/voice admin,
# settings + model manager, workspace/project admin (create/import/export/
# archive/purge/snapshot/branch), assets, delete, chat/writing, queue and
# operations. Sole exception: /api/folder (os.startfile opens Explorer on
# Eli's PC -- an OS shell action, not a Studio capability; stays local).
# Engine submission routes are a parity set (PR #71): video
# (/api/generate), image (/api/image/generate) and voice
# (/api/voice/start) cross the remote door together or not at all.
# A new engine's submission route is not done until it is added
# here AND covered by test_studio_remote_parity.py -- a route that
# only works on the local listener is a locked door, not a feature.
ENGINE_SUBMIT_PATHS={'/api/generate','/api/image/generate','/api/voice/start'}
REMOTE_POST_PATHS={'/api/upload','/api/assets/upload','/api/chat/upload','/api/voice/plan','/api/voice/join','/api/voice/save','/api/voice/import','/api/voices/action','/api/join','/api/frame','/api/jobs/face-swap','/api/jobs/skin-match','/api/characters/action','/api/delete','/api/jobs/hide','/api/assets/plan','/api/assets/action','/api/assets/import','/api/queue/action','/api/operations/cancel','/api/operations/recover','/api/logs/client','/api/chat/send','/api/chat/stop','/api/chat/clear','/api/chat/unload','/api/chat/preload','/api/chats/action','/api/settings/instructions','/api/settings/models/plan','/api/settings/models/select','/api/settings/models/download','/api/settings/models/import','/api/settings/models/remove','/api/settings/models/clear-partial','/api/settings/models/cancel','/api/settings/models/optional-download','/api/settings/image-te','/api/settings/image-dit','/api/settings/thermal','/api/training/start','/api/training/install','/api/training/promote','/api/library/ingest','/api/library/rescan','/api/library/update','/api/library/move','/api/library/trash','/api/library/restore','/api/library/purge','/api/workspace/archive','/api/workspace/reclaim','/api/workspace/preview','/api/workspace/portable-plan','/api/workspace/snapshot','/api/workspace/snapshot/delete','/api/workspace/branch','/api/workspace/export','/api/workspace/update','/api/workspace/context','/api/workspaces/create','/api/workspaces/import','/api/workspaces/purge','/api/workspaces/restore'}|ENGINE_SUBMIT_PATHS
if REMOTE_ALLOW_CANCEL:REMOTE_POST_PATHS|={'/api/cancel','/api/image/cancel','/api/voice/cancel'}
_remote_failures={}
_remote_failures_lock=threading.Lock()
REMOTE_FAILURE_LIMIT=10;REMOTE_FAILURE_WINDOW=300;REMOTE_FAILURE_MAX_SOURCES=1024
IMAGE = {'.png', '.jpg', '.jpeg', '.webp'}
VIDEO = {'.mp4', '.mov', '.webm', '.mkv'}
QUALITY = {'light': ['--two-pass', '--base-steps', '8', '--refine-steps', '3'],
           'high': ['--no-two-pass', '--base-steps', '16']}
SIZES = {'source': (640,576), 'portrait': (512,768), 'landscape': (768,512), 'large': (1024, 1024)}
FFMPEG = RUNTIME/'ffmpeg/ffmpeg.exe'

_workspace_directory=ContextVar('workspace_directory',default=None)
@contextmanager
def workspace_scope(directory):
    token=_workspace_directory.set(directory)
    try:yield
    finally:_workspace_directory.reset(token)
def jobs_root():return Path(_workspace_directory.get())/'jobs' if _workspace_directory.get() else JOBS
def uploads_root():return Path(_workspace_directory.get())/'uploads' if _workspace_directory.get() else UPLOADS
def image_jobs_root():return Path(_workspace_directory.get())/'image-jobs' if _workspace_directory.get() else IMAGE_JOBS
def voice_data_root():return Path(_workspace_directory.get())/'voices' if _workspace_directory.get() else VOICE_DATA
def scoped_method(fn):
    @wraps(fn)
    def run(self,*args,**kwargs):
        with workspace_scope(self.directory):return fn(self,*args,**kwargs)
    return run

def completed_job(identifier):
    if not isinstance(identifier,str) or not identifier or Path(identifier).name != identifier:
        raise ValueError('Invalid source video')
    folder=(jobs_root()/identifier).resolve()
    if not folder.is_relative_to(jobs_root().resolve()):
        raise ValueError('Invalid source video')
    try:
        row=read_json(folder/'job.json')
    except (OSError,ValueError):
        raise ValueError('Source video not found')
    if row.get('status')!='completed' or row.get('hidden') or not (folder/'video.mp4').is_file():
        raise ValueError('Choose a completed video to continue')
    return folder,row

def run_media(args):
    result=subprocess.run([str(FFMPEG),'-hide_banner','-loglevel','error','-nostdin',*args],
                          capture_output=True,timeout=120,creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise ValueError('Could not process video: '+result.stderr.decode('utf-8',errors='replace')[-1500:])

def last_frame(source, target):
    # Decode the tail, not a whole growing chain into the reverse buffer.
    run_media(['-y','-threads','2','-sseof','-3','-i',str(source),'-map','0:v:0','-an',
               '-vf','reverse','-frames:v','1','-threads','2',str(target)])
    if not target.is_file():
        raise ValueError('Could not extract the last frame')

def first_frame(source, target):
    run_media(['-y','-threads','2','-i',str(source),'-map','0:v:0','-an',
               '-frames:v','1','-threads','2',str(target)])
    if not target.is_file():
        raise ValueError('Could not extract the first frame')

# ------------------------------------------------------------------
# Parallel finish lane (PR #130)
#
# A completed generation used to run its finish stages
# (polish -> face swap -> skin match) inside its own finish
# thread, and the queue is strictly serial, so the whole
# queue waited out every job's tail -- on a 24-link chain,
# hours of dead time. Now generation settles its GENERATION:
# the finish paths stamp the row 'finishing' and hand it to
# this lane; the queue frees the dispatch slot (its mirror
# treats 'finishing' as generation-settled) and the next
# generation starts while the lane drains the tail FIFO.
#
# Stage admission is a headroom rule, measured live, never a
# hard-coded schedule (Eli's shape, from the telemetry):
# H3 generation peaks at ~6.0 of the card's 8 GB, leaving
# ~2 GB beside a running generation. The swap's working set
# (est. 1.2-1.8 GB) fits in that headroom, so the swap admits
# on free VRAM >= SWAP_FINISH_VRAM_MIB and overlaps
# generation. Polish's Vulkan working set (est. 2.5-4 GB)
# does NOT fit, so polish waits for the card itself (no
# generation slot held). CPU stages (skin match, and the
# ffmpeg inside every stage) never wait. Every admission
# wait is bounded; on timeout the stage proceeds -- the lane
# never wedges on admission, and each stage's own failure
# contract (verified replace, original kept) still applies.
FINISH_ADMISSION_WAIT_S=1800
FINISH_POLL_S=2.0
SWAP_FINISH_VRAM_MIB=1792


def free_vram_mib():
    """Live free VRAM from nvidia-smi, or None when the probe
    itself fails -- admission treats an unreadable card as
    admissible rather than wedging the lane on a broken
    probe."""
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return int(float(result.stdout.strip().splitlines()[0]))
    except Exception:
        return None


class FinishLane:
    """One FIFO worker draining 'finishing' rows for a Studio.

    The worker thread exists only while the deque is
    non-empty (spawned per drain through the tracked-thread
    registry, so tests and shutdown can drain it like any
    other job thread). Stage execution itself is
    Studio._run_finish; the lane is ordering + lifecycle.
    """

    def __init__(self,studio):
        self.studio=studio
        self.pending=[]
        self.lock=threading.Lock()
        self.worker_alive=False

    def submit(self,folder,row):
        with self.lock:
            self.pending.append((folder,row))
            if self.worker_alive:return
            self.worker_alive=True
        from studio_diagnostics import ensure_action
        self.studio._start_job_thread(ensure_action(),self._drain)

    def _drain(self):
        while True:
            with self.lock:
                if not self.pending:
                    self.worker_alive=False
                    return
                folder,row=self.pending.pop(0)
            try:
                self.studio._run_finish(folder,row)
            except Exception as exc:
                # _run_finish is built to settle its own row on
                # every path; this guard keeps one bad row from
                # stranding the rows behind it.
                LOG.record_error('video','Finish lane worker failed on a row',exc,row.get('settings',{}).get('workspace_id'),row.get('id'))


def wait_for_job(job_id, timeout=1800, poll=2.0):
    # Terminal-record wait for a queued job this process
    # submitted (seam bridges, PR #127): the job's own
    # job.json is the completion signal -- the same record
    # completed_job() reads -- so no queue handle is needed
    # to wait, only to submit. Returns the terminal row, or
    # None when the bound expires.
    deadline=time.time()+timeout
    while True:
        try:
            row=read_json(jobs_root()/job_id/'job.json')
            if row.get('status') in ('completed','failed','cancelled'):return row
        except (OSError,ValueError):pass
        if time.time()>=deadline:return None
        time.sleep(poll)

def silent_video_output(source):
    """Remove generated audio before publication, without re-encoding video."""
    target=source.with_name('silent-output.mp4')
    try:
        run_media(['-y','-i',str(source),'-map','0:v:0','-c:v','copy','-an','-movflags','+faststart',str(target)])
        if not target.is_file():raise ValueError('Silent video output was not created')
        os.replace(target,source)
    finally:target.unlink(missing_ok=True)

def join_continuation(folder, parent):
    source,record=completed_job(parent)
    previous=source/'combined.mp4' if record.get('combined',not bool(record.get('message'))) and (source/'combined.mp4').is_file() else source/'video.mp4'
    listing=folder/'join.txt'
    listing.write_text(''.join("file '"+str(p).replace('\\','/').replace("'","'\\''")+"'\n" for p in [previous,folder/'video.mp4']),encoding='utf-8')
    run_media(['-y','-f','concat','-safe','0','-i',str(listing),'-map','0','-c','copy',
               '-movflags','+faststart',str(folder/'combined.mp4')])

def join_clips(paths, output):
    # Normalize arbitrary clips: equal dimensions/FPS and silence only for
    # missing audio. Originals are preserved, never stream-copy
    # incompatible videos and hope the result plays.
    normalized=[]
    from PIL import Image
    probe=output.parent/'geometry.png';last_frame(paths[0],probe)
    with Image.open(probe) as image:width,height=image.size
    width+=width%2;height+=height%2
    try:
        for index,path in enumerate(paths):
            target=output.parent/f'join-part-{index}.mp4'
            probe_audio=subprocess.run([str(FFMPEG),'-hide_banner','-i',str(path)],capture_output=True,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
            audio='0:a:0' if b'Audio:' in probe_audio.stderr else '1:a:0'
            run_media(['-y','-threads','2','-i',str(path),'-f','lavfi','-i','anullsrc=r=48000:cl=stereo',
                       '-map','0:v:0','-map',audio,'-vf',f'scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24',
                       '-c:v','libx264','-crf','18','-preset','fast','-threads','2','-c:a','aac','-ar','48000','-ac','2','-af','apad','-shortest',str(target)])
            normalized.append(target)
        listing=output.parent/'join.txt'
        listing.write_text(''.join("file '"+str(p).replace('\\','/').replace("'","'\\''")+"'\n" for p in normalized),encoding='utf-8')
        run_media(['-y','-f','concat','-safe','0','-i',str(listing),'-c','copy','-movflags','+faststart',str(output)])
    finally:
        for path in normalized:path.unlink(missing_ok=True)
        probe.unlink(missing_ok=True)
    return [width,height]

def video_seconds(path):
    probe=subprocess.run([str(FFMPEG),'-hide_banner','-i',str(path)],capture_output=True,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
    match=re.search(rb'Duration: (\d+):(\d+):(\d+(?:\.\d+)?)',probe.stderr)
    return round(int(match[1])*3600+int(match[2])*60+float(match[3]),2) if match else 0

def write_json(path, value):
    from studio_files import atomic_json
    return atomic_json(path,value)

def _reset_peak_vram():
    # Peak-VRAM telemetry (PR #89): zero the CUDA peak-allocation
    # counter so the next read measures one generation window.
    # Telemetry never fails a job: any posture without a usable
    # counter (no torch, no CUDA, a stubbed torch) simply yields
    # no measurement, and the job record carries no peak field.
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            return True
    except Exception:
        pass
    return False

def _peak_vram_mib():
    # The generation window's peak device allocation in MiB, or
    # None when unmeasurable in this posture (see
    # _reset_peak_vram). Read in finish_wan_video's finally so
    # the number lands on the record on success, failure AND
    # cancel alike; it is the peak TOTAL device allocation
    # during the window (the load happened before the reset, so
    # residency is not billed to the job), comparable against
    # the catalog's gpu_mib admission bound.
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated()/1048576)
    except Exception:
        pass
    return None

def _thread_in_action(guid, fn, *args):
    # Worker/finish threads do not inherit the caller's contextvars;
    # re-enter the job's action scope explicitly so the thread's log
    # lines join the action's flow (PR #79 correlation).
    from studio_diagnostics import action_scope
    with action_scope(guid):
        return fn(*args)

def _queued_action(root, queued_id):
    # The queue wrote job.json (with the action GUID) at enqueue,
    # before dispatch; a queued start adopts it so the studio-side
    # job record and its worker env carry the same id.
    if not queued_id:return None
    try:return read_json(root/queued_id/'job.json').get('action')
    except (OSError,ValueError):return None

def asset(value, kind):
    if not value:
        return None
    if value in ('lexi','canonical') and kind=='image' and _workspace_directory.get():
        owned=uploads_root()/('legacy-reference-'+value+'.png')
        if owned.exists():value=owned.name
    if value == 'lexi' and kind == 'image':
        return PROJECT / 'Lexi-stills/Lexi.png'
    if value == 'canonical' and kind == 'image':
        return PROJECT/'references/canonical/Lexi-approved-2026-10-15.png'
    if not isinstance(value, str) or Path(value).name != value:
        raise ValueError('Invalid uploaded reference')
    directory=_workspace_directory.get()
    if directory and (Path(directory)/'workspace.json').is_file():
        document=json.loads((Path(directory)/'workspace.json').read_text(encoding='utf-8'))
        for candidate in document['assets'].values():
            if candidate.get('trashed') and value in (candidate['metadata'].get('legacy_name'),candidate['metadata'].get('legacy_alias'),candidate['id']+Path(candidate['path']).suffix):raise ValueError('Reference is in workspace trash; restore it first')
    path = (uploads_root() / value).resolve()
    if not path.is_relative_to(uploads_root().resolve()) or path.suffix.lower() not in (IMAGE if kind == 'image' else VIDEO) or not path.is_file():
        raise ValueError('Reference not found')
    return path

AUDIO_UPLOAD={'.wav','.mp3','.flac','.ogg','.m4a'}
def asset_audio(value):
    # An uploaded recording for voice-profile import (PR #121):
    # asset()'s containment discipline, with the audio suffix
    # set the upload route itself accepts for kind='audio'.
    if not isinstance(value,str) or Path(value).name!=value:
        raise ValueError('Invalid uploaded recording')
    path=(uploads_root()/value).resolve()
    if not path.is_relative_to(uploads_root().resolve()) or path.suffix.lower() not in AUDIO_UPLOAD or not path.is_file():
        raise ValueError('Uploaded recording not found')
    return path

# The stage-toggle contract (PR #136; Eli: "Every step
# in a pipeline (vid or otherwise) should be
# toggleable"). A pipeline stage is toggleable BY
# CONSTRUCTION when it plugs into this contract:
#   1. the stage has a NAME and a payload key of the
#      same name, carried per job as a boolean (absent
#      means the stage runs -- every stage defaults ON);
#   2. the submission path validates the payload's keys
#      for the pipeline's stage list through
#      stage_toggles_from and stamps the explicit set
#      into the job's settings;
#   3. the stage's runner checks the stamp before it
#      runs or waits, and a stage toggled off writes its
#      own stamp field {'status':'skipped','reason':
#      'disabled by finish toggle'} -- skipped BY NAME,
#      never silently absent (the #132 rule);
#   4. the generate form carries one checkbox per
#      stage, ticked by default, sending the keys.
# The finish lane's stages are the contract's first
# instances (FINISH_TOGGLE_KEYS below; the lane's
# stage->stamp-field registry is Studio._FINISH_STAGE_
# FIELDS). Other current pipeline steps fall under the
# same contract as the standing rule and are converted
# UNDER it, not beside it -- not in this PR: the image
# finish's auto-audit and SDXL face-detailer stages,
# the voice pipeline's sound-effects stage, and the
# join pipeline's seam bridging (already opt-in by
# flag) and continuation join. A stage that ships
# without a toggle after this PR is review-blocking
# at Kavya's gate.
FINISH_TOGGLE_KEYS=('polish','face_swap','skin_match')

def stage_toggles_from(options,stage_keys):
    """The contract's validator (PR #136): reads the
    payload's toggle keys for one pipeline's stage list
    -- booleans, absent means the stage runs. Returns
    the explicitly-set toggles as a dict, or None when
    the payload set none, so an untoggled job's record
    stays exactly what it was before the toggles
    existed. A non-boolean value refuses by name: a
    toggle that silently misread would be worse than
    no toggle."""
    toggles={}
    for key in stage_keys:
        value=options.get(key)
        if value is None:continue
        if type(value) is not bool:raise ValueError("Stage toggle '%s' must be true or false"%key)
        toggles[key]=value
    return toggles or None

def prepare(options, folder):
    prompt = options.get('prompt', '').strip()
    if not prompt or len(prompt) > 16000:
        raise ValueError('Enter a prompt of up to 16,000 characters')
    quality = options.get('quality', 'high')
    size = options.get('size', 'source')
    if quality not in QUALITY or size not in SIZES:
        raise ValueError('Invalid quality or framing')
    seconds = int(options.get('seconds', 5))
    if seconds not in (3,5,8,10,15,30):
        raise ValueError('Choose 3, 5, 8, 10, 15 or 30 seconds')
    seed_text = str(options.get('seed', '')).strip()
    seed = int(seed_text) if seed_text else secrets.randbelow(2147483647)
    if not 0 <= seed <= 2147483647:
        raise ValueError('Seed must be between 0 and 2147483647')
    parent=options.get('continue_from')
    previous={}
    continue_anchor=None
    if parent:
        source,previous=completed_job(parent)
        if options.get('image') or options.get('video') or options.get('last_image'):
            raise ValueError('A continuation uses the source last frame; clear other references first')
        size=previous['settings']['size']
    audio_mode=options.get('audio_mode',previous.get('settings',{}).get('audio_mode','generated'))
    if audio_mode not in ('silent','generated'):raise ValueError('Choose Silent or Generated sound')
    image, video = asset(options.get('image'), 'image'), asset(options.get('video'), 'video')
    # Last-frame anchor (PR #127, the seam bridge): the
    # engine's media contract carries 'first'/'last'
    # keyframes natively (task fl2va, l2va for last alone);
    # until now no Studio payload could name one. Resolved
    # here; the mixing refusal sits below, where the
    # identity locals exist.
    last_image = asset(options.get('last_image'), 'image')
    appearance=options.get('appearance',previous.get('settings',{}).get('appearance',''))
    if not isinstance(appearance,str) or len(appearance)>2000:raise ValueError('Appearance description limit is 2,000 characters')
    identity_id=options.get('identity_image') if 'identity_image' in options else previous.get('settings',{}).get('identity_image') or previous.get('settings',{}).get('image')
    if not parent and not identity_id:identity_id=options.get('image')
    identity=asset(identity_id,'image')
    identity_mode=options.get('identity_mode',previous.get('settings',{}).get('identity_mode',False))
    if type(identity_mode) is not bool:raise ValueError('Invalid identity mode')
    if identity_mode and not identity:raise ValueError('Select an identity image before enabling reference guidance')
    # Keyframe layouts and reference layouts cannot mix:
    # the engine's media contract refuses them in one
    # request ('Reference and keyframe layouts cannot be
    # mixed'), and prepare refuses them here first, by
    # name, at submit time instead of at engine read time.
    if last_image and (options.get('character_guidance') or identity_mode or video):
        raise ValueError('A last frame (first/last-frame job) cannot be combined with reference guidance; use separate jobs')
    # Finish-stage character name (PR #128): an explicit
    # name for the post-generation stages (face swap, skin
    # match, audit) that builds NO continuity guidance --
    # the door a pure i2va job needs, since every naming
    # route before this one also routed ref2va. Carried
    # into the record settings unchanged, where
    # job_character's existing precedence reads it
    # (settings['character'], before the snapshot). When
    # the job also carries a character snapshot, the
    # snapshot names the character for continuity AND the
    # finish stages alike; an explicit name that DIVERGES
    # from the snapshot's refuses by name rather than
    # letting two stages name two different girls.
    character_name=options.get('character')
    if character_name is not None:
        if not isinstance(character_name,str) or len(character_name.strip())>80:raise ValueError('Character name must be text of up to 80 characters')
        character_name=character_name.strip() or None
    if character_name:
        snapshot=options.get('character_snapshot') or {}
        snap_characters=snapshot.get('characters') or []
        snap_name=snap_characters[0].get('name') if snap_characters and isinstance(snap_characters[0],dict) else None
        if isinstance(snap_name,str) and snap_name.strip() and snap_name.strip().lower()!=character_name.lower():
            raise ValueError("The job's character snapshot names '%s' but the payload names '%s'; use one naming source"%(snap_name.strip(),character_name))
    finish_toggles=stage_toggles_from(options,FINISH_TOGGLE_KEYS)
    folder.mkdir(parents=True,exist_ok=True)
    if parent:
        image=folder/'last-frame.png'
        # Chain anchor (PR #137): a parent that carries
        # one hands down its PRE-MATCH last frame, so
        # the continuation is generated from the frame
        # before the palette grading the parent was
        # delivered with -- grading never stacks link
        # over link. The anchor name is record data, so
        # it must be a bare filename inside the parent's
        # own folder; anything else, a stamp without an
        # image, or a missing file falls back to
        # extracting from the finished file, exactly as
        # before (old jobs carry no anchor and are
        # unchanged). The settings name which source
        # fed the continuation.
        anchor_name=(previous.get('chain_anchor') or {}).get('image')
        anchor_file=source/anchor_name if isinstance(anchor_name,str) and Path(anchor_name).name==anchor_name else None
        if anchor_file is not None and anchor_file.is_file():
            shutil.copyfile(anchor_file,image)
            continue_anchor='chain_anchor'
        else:
            last_frame(source/'video.mp4',image)
            continue_anchor='finished_file'
    frames = max(39, 5 + 17 * ((seconds * 24 - 5 + 16) // 17))
    width, height = SIZES[size]
    media = {'version': 1}
    character_guidance=options.get('character_guidance',[])
    if character_guidance:
        if not isinstance(character_guidance,list) or len(character_guidance)>30:raise ValueError('Too many character reference descriptions')
        media['references']=([{'path':str(image),'kind':'image'}] if image else [])
        labels=[]
        for ref in character_guidance:
            path=asset(ref['image'],'image')
            if not any(r['path']==str(path) for r in media['references']):media['references'].append({'path':str(path),'kind':'image'})
            index=next(i for i,r in enumerate(media['references'],1) if r['path']==str(path));labels.append('Reference '+str(index)+' for '+ref['character']+'. Guidance: '+__import__('studio_characters').reference_description(ref)+'.')
        if identity_mode and identity and not any(r['path']==str(identity) for r in media['references']):
            media['references'].append({'path':str(identity),'kind':'image'});labels.append('Reference '+str(len(media['references']))+' is the additional explicit identity reference.')
        if len(media['references'])>4:raise ValueError('Combined starting frame and identity references exceed four images')
        if video:media['references'].append({'path':str(video),'kind':'video'})
        prompt+='\n'+' '.join(labels);task='ref2va'
    elif identity_mode and identity:
        media['references']=([{'path':str(image),'kind':'image'}] if image else [])+[{'path':str(identity),'kind':'image'}]+([{'path':str(video),'kind':'video'}] if video else [])
        task='ref2va'
    elif video:
        media['references'] = ([{'path': str(image), 'kind': 'image'}] if image else []) + [{'path': str(video), 'kind': 'video'}]
        task = 'ref2va'
    elif last_image and image:
        # Seam bridge (PR #127): a generated clip pinned
        # between segment A's last frame and segment B's
        # first frame. The engine infers fl2va from the
        # media and requires --task to match the inference.
        media['first'] = str(image);media['last'] = str(last_image)
        task = 'fl2va'
    elif last_image:
        media['last'] = str(last_image)
        task = 'l2va'
    elif image:
        media['first'] = str(image)
        task = 'i2va'
    else:
        task = 't2va'
    # Human prompt remains intact; the model's required wrapper is added locally.
    native_audio=any(r.get('speech',{}).get('mode')=='native' for r in (options.get('scene_snapshot') or {}).get('roles',[]))
    wrapped = 'integrated_multimodal_description: [Shot 1] ' + prompt.replace('\r', '').replace('\n', ' ') + ('\noverall_soundscape: Character speech and scene audio as directed above.\nnon_diegetic_music: None.\n' if native_audio else '\noverall_soundscape: Quiet ambience, no dialogue.\nnon_diegetic_music: None.\n')
    continuity=''
    if appearance:continuity='Character continuity: '+appearance.replace('\n',' ')+' Keep the same facial identity, body proportions, muscle definition, hairstyle, clothing and art style throughout. Do not redesign or normalize the character. '
    if identity_mode and image and not character_guidance:continuity+='Use reference image 1 for the starting pose and scene and reference image 2 for the fixed character identity and proportions. '
    wrapped=wrapped.replace('[Shot 1] ','[Shot 1] '+continuity,1)
    action=options.get('user_prompt')
    if isinstance(action,str) and action and len(action)<=2000:
        action=action.replace('\r','').replace('\n',' ')
        wrapped=wrapped.replace('[Shot 1] ','[Shot 1] Primary scene/action: '+action+'. Show this action visibly. Reference images and character descriptions guide appearance; their poses and body language must not replace the requested action. ',1)
        wrapped=wrapped.replace('\noverall_soundscape:', ' Main action throughout this shot: '+action+'.\noverall_soundscape:',1)
    # Video LoRA (this PR): a job whose settings.lora the queue
    # resolved at dispatch carries the verified stamp pair
    # (_lora_path/_lora_sha256, minted by the queue's resolver --
    # enqueue strips both from payloads, so their presence here
    # means the catalog resolution and SHA verification already
    # happened). The pair rides media.json's 'loras' field, the
    # engine's own LoRA surface: media_request verifies the file
    # by digest at load, and generate.py prepares the adapter
    # cache (lora_cache) and generates against it. The id alone
    # without the stamp (a direct start() call that bypassed the
    # queue) names NO LoRA here -- resolution is the queue's job,
    # and an unverified path is never honored.
    lora_id=options.get('lora');lora_path=options.get('_lora_path');lora_sha256=options.get('_lora_sha256')
    lora_scale=options.get('lora_scale',1.0)
    lora_specs=options.get('_loras')
    if lora_specs:
        # The stack (PR #140): every queue-verified spec
        # rides media.json's 'loras', in the order named
        # -- the movement LoRA and an audio LoRA on one
        # job. The stamp is the queue's stack resolver's
        # (_loras, same forge posture as the singular
        # pair: enqueue strips it, so its presence means
        # every entry was catalog-resolved and
        # SHA-verified at dispatch).
        media['loras']=[{'path':spec['path'],'strength':float(spec['scale'])} for spec in lora_specs]
    elif lora_id and lora_path and lora_sha256:
        media['loras']=[{'path':lora_path,'strength':float(lora_scale)}]
    (folder/'prompt.txt').write_text(wrapped, encoding='utf-8')
    write_json(folder/'media.json', media)
    command = [str(ROOT/'runtime/envs/unified/Scripts/python.exe'), '-B', '-u', '-m', 'freevideo_engine.managed',
               '--root', str(ROOT/'runtime'), 'generate', '--prompt-file', str(folder/'prompt.txt'),
               '--task', task, '--width', str(width), '--height', str(height), '--frames', str(frames),
               '--seed', str(seed), *QUALITY[quality], '--out', str(folder/'video.mp4')]
    if image or video or last_image or identity_mode or character_guidance or media.get('loras'):
        command += ['--media', str(folder/'media.json')]
    return command, dict(prompt=prompt, quality=quality, size=size, seed=seed, frames=frames,
                         seconds=round(frames/24,2), resolution=[width,height], task=task,
                         image=options.get('image'), video=options.get('video'),last_image=options.get('last_image'),character=character_name,finish_toggles=finish_toggles,continue_from=parent,continue_anchor=continue_anchor,
                         appearance=appearance,identity_image=identity_id,identity_mode=identity_mode,audio_mode=audio_mode,context_snapshot=options.get('context_snapshot'),workspace_id=options.get('workspace_id'),user_prompt=options.get('user_prompt'),model_spec=options.get('model_spec'),character_snapshot=options.get('character_snapshot'),character_guidance=character_guidance,character_guidance_unresolved=options.get('character_guidance_unresolved'),scene_snapshot=options.get('scene_snapshot'),
                         lora=lora_id if media.get('loras') and not lora_specs else None,lora_scale=float(lora_scale) if media.get('loras') and not lora_specs else None,lora_sha256=lora_sha256 if media.get('loras') and not lora_specs else None,loras=[dict(id=spec['id'],scale=float(spec['scale'])) for spec in lora_specs] if lora_specs else None,act=options.get('_act'))

def tail(path, limit=120000):
    if not path.is_file():
        return ''
    with path.open('rb') as file:
        file.seek(max(0,path.stat().st_size-limit))
        return file.read().decode('utf-8', errors='replace')

def phase(folder):
    event = None
    logs=[folder/name for name in ('video.engine.log','video.encoding.log','render.log') if (folder/name).is_file()]
    for name in sorted(logs,key=lambda path:path.stat().st_mtime,reverse=True):
        for line in reversed(tail(folder/name).splitlines()):
            try:
                row=json.loads(line)
                if row.get('event') in ('sampling_progress','sampling_start','step','decode_progress','decode_phase','model_load_phase','prepared_blocks','encoder_phase','encoding_start','video_start'):
                    event=row
                    break
            except (ValueError, AttributeError):
                pass
        if event:
            break
    if not event:
        return 'Starting local engine', None
    name=event['event']
    if name in ('sampling_progress','sampling_start','step'):
        done=event.get('completed_steps',0)
        return f'Sampling: {done} / {event.get("total",16)} steps', round(100*done/event.get('total',16))
    if name=='decode_progress':
        return f'Decoding: {event["done"]} / {event["total"]} frames', None
    if name=='encoder_phase':
        return 'Encoding reference and prompt: '+event.get('stage','').replace('_',' '), None
    return event.get('phase', 'Loading video model' if name in ('video_start','prepared_blocks') else 'Encoding reference and prompt'), None

def _library_state():
    # The library section of /api/state (PR #23): the sync payload the
    # Space gallery renders. Guarded like every library hook — a library
    # failure must never break /api/state; disabled reports as disabled.
    try:
        from studio_library import default_library,enabled as library_enabled
        if not library_enabled():return {'enabled':False}
        library=default_library();library.init()
        return {'enabled':True,**library.summary()}
    except Exception as exc:
        return {'enabled':False,'error':str(exc)}

def _venv_python(venv):
    return Path(venv)/('Scripts/python.exe' if os.name=='nt' else 'bin/python')

def _deep_health(hub):
    # Roots for studio_health.deep_health (PR #79): the live model
    # registry, the data volume, and the provisioned venvs whose
    # torch flavor decides whether voice/training/generation can run
    # at all. Assembly is guarded like _library_state -- a health
    # question must never break the handler that answers it.
    try:
        from studio_health import deep_health
        models=getattr(hub,'models',None) if hub else None
        training_root=None
        queue=getattr(hub,'queue',None) if hub else None
        if queue is not None and getattr(queue,'training',None) is not None:
            training_root=Path(queue.training.root)
        venvs={'unified':_venv_python(ROOT/'runtime/envs/unified'),
               'voice':_venv_python(PROJECT/'media-runtime'/'voice'/'.venv')}
        if training_root is not None:venvs['training']=_venv_python(training_root/'venv')
        return deep_health(dict(models=models,
                                data_root=models.root if models is not None else DATA,
                                pack_dir=models._image_pack() if models is not None else None,
                                venvs=venvs))
    except Exception as exc:
        return {'ok':False,'checks':{},'failed':['assembly'],
                'error':'%s: %s' % (type(exc).__name__,exc)}

class Studio:
    def __init__(self,directory=None,shared_profiles=None):
        self.directory=directory;self.shared_profiles=shared_profiles
        with workspace_scope(directory):self._initialize()
    def _initialize(self):
        uploads_root().mkdir(parents=True,exist_ok=True)
        jobs_root().mkdir(parents=True,exist_ok=True)
        image_jobs_root().mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock()
        from studio_chat import StudioChat
        self.chat=StudioChat(Path(self.directory)/'conversations/chat.json' if self.directory else None)
        self.process=None
        self.current=None
        self.image_current=None
        self.image_service=None
        self.swap_residency=None  # queue-owned ModelResidency, set by JobQueue.tick per image dispatch (Pluggable Models last hop)
        self.queue_settler=None  # queue-owned JobQueue, set by JobQueue.tick per Wan video dispatch (PR #86 direct settle)
        self.image_states={}
        self._job_threads=set()  # tracked background job threads (PR #89): see _start_job_thread/drain_job_threads
        self.finish_lane=FinishLane(self)  # PR #130: drains 'finishing' rows beside generation; see the lane's module note
        from voice_studio import VoiceStudio
        self.voice=VoiceStudio(voice_data_root(),profiles=self.shared_profiles,busy=lambda:bool(self.current or self.image_current),release=lambda:self.image_service.stop_for_generation() if self.image_service else None)
        for path in jobs_root().glob('*/job.json'):
            try:
                row=read_json(path)
                if row['status'] in ('running','cancelling','pausing'):
                    row.update(status='interrupted', message='Launcher stopped before this job finished.')
                    write_json(path,row)
            except (ValueError,KeyError):
                pass
        for path in image_jobs_root().glob('*/job.json'):
            try:
                row=read_json(path)
                if row['status']=='running':
                    row.update(status='interrupted',message='Studio stopped before this image finished.')
                    write_json(path,row)
            except (ValueError,KeyError):pass

    def images(self):
        rows=[]
        for path in sorted(image_jobs_root().glob('*/job.json'),reverse=True)[:50]:
            try:
                row=read_json(path)
                if not row.get('hidden'):rows.append(self.image_states.get(row['id'],row) if self.image_states.get(row['id'],{}).get('persistence_error') else row)
            except (OSError,ValueError):pass
        return rows

    def export_frame(self,identifier):
        with self.lock:
            if self.current or self.image_current or self.voice.current:raise ValueError('Wait for the current generation before extracting a frame.')
            folder,_=completed_job(identifier)
            name=uuid.uuid4().hex+'.png';last_frame(folder/'video.mp4',uploads_root()/name)
            return dict(image=name)

    def face_swap_job(self,identifier):
        # Post-hoc face swap (PR #128): apply the pipeline's
        # own swap stage to an already-completed video job --
        # the rescue for jobs generated before they could
        # name a character (or before the 'character'
        # settings key existed). Runs the SAME seam the
        # finish path runs (_swap_completed_video), on the
        # job's current video.mp4, under the single-job slot;
        # the seam's contract applies unchanged (verified
        # replace only, pre-swap file kept on failure,
        # row['face_swap'] stamped). An already-swapped job
        # refuses, and so does a chain-joined job: its
        # delivered film is combined.mp4, and swapping one
        # segment's video.mp4 would leave the film stale --
        # swap the segment jobs instead.
        with self.lock:
            if self.current or self.image_current or self.voice.current:raise ValueError('Wait for the current job before re-running a face swap.')
            folder,row=completed_job(identifier)
            if (row.get('face_swap') or {}).get('status')=='swapped':raise ValueError('This job is already face-swapped; refusing to swap it twice')
            if row.get('combined'):raise ValueError("This job's delivered film is a joined chain (combined.mp4); re-run the swap on its segment jobs instead")
            from studio_diagnostics import ensure_action
            self.current=row['id']
            self._start_job_thread(ensure_action(),self.finish_face_swap_job,folder,row)
            return row

    def skin_match_job(self,identifier):
        # Post-hoc skin match (PR #138): apply the
        # pipeline's own match stage to an already-
        # completed job -- INCLUDING a chain-joined film,
        # which is precisely the artifact this exists
        # for: tonight's chains run their links ungraded
        # (the #137 discipline) and take ONE match at the
        # end, on the joined film. Runs the SAME seam the
        # finish path runs (_match_completed_video), on
        # the job's delivered file -- combined.mp4 for a
        # joined chain row, video.mp4 otherwise (a manual
        # join's film IS its video.mp4) -- under the
        # single-job slot; the seam's contract applies
        # unchanged (verified replace only, pre-match
        # file kept on failure, row['skin_match']
        # stamped). An already-matched job refuses. Like
        # the post-hoc swap (#128), an explicit request
        # here is the operator's direct order and stands
        # outside the pipeline's per-job toggles (#136).
        with self.lock:
            if self.current or self.image_current or self.voice.current:raise ValueError('Wait for the current job before re-running a skin match.')
            folder,row=completed_job(identifier)
            if (row.get('skin_match') or {}).get('status')=='matched':raise ValueError('This job is already skin-matched; refusing to match it twice')
            target=folder/'video.mp4'
            if row.get('combined'):
                target=folder/'combined.mp4'
                if not target.is_file():raise ValueError('This job has no joined film (combined.mp4) to match')
            from studio_diagnostics import ensure_action
            self.current=row['id']
            self._start_job_thread(ensure_action(),self.finish_skin_match_job,folder,row,target)
            return row

    def finish_skin_match_job(self,folder,row,target):
        try:
            self._match_completed_video(folder,row,target)
        finally:
            # PR #96 discipline, as the post-hoc swap:
            # the stamp merges into the record as it
            # stands on disk, never over it; the
            # transient phase the seam wrote is cleared.
            try:
                current=read_json(folder/'job.json')
                current.pop('phase',None)
                if row.get('skin_match') is not None:current['skin_match']=row['skin_match']
                write_json(folder/'job.json',current)
            except (OSError,ValueError) as exc:
                LOG.record('error','video','Could not save skin-match re-run status',row.get('settings',{}).get('workspace_id'),row.get('id'),str(exc))
            with self.lock:
                if self.current==row['id']:self.current=None

    def finish_face_swap_job(self,folder,row):
        try:
            self._swap_completed_video(folder,row)
        finally:
            # PR #96 discipline: the stamp merges into the
            # record as it stands on disk (the seam's own
            # phase write included), never over it; the
            # transient phase the seam wrote is cleared.
            try:
                current=read_json(folder/'job.json')
                current.pop('phase',None)
                if row.get('face_swap') is not None:current['face_swap']=row['face_swap']
                write_json(folder/'job.json',current)
            except (OSError,ValueError) as exc:
                LOG.record('error','video','Could not save face-swap re-run status',row.get('settings',{}).get('workspace_id'),row.get('id'),str(exc))
            with self.lock:
                if self.current==row['id']:self.current=None

    def _start_job_thread(self,action,fn,*args):
        # Tracked spawn (PR #89): every background thread that
        # writes a job record (the finish paths and their audit
        # tails) is registered here, so a consumer can DRAIN the
        # producers -- join them deterministically -- instead of
        # inferring completion from flags while a writer is still
        # live (the PR #78 reader-drain lesson; test teardowns in
        # PR #89 join these before removing the job folders, where
        # an undrained audit thread writing into a deleting tree
        # was the dit-record suite's WinError 145). The thread
        # removes itself from the registry as its last act.
        def run():
            try:_thread_in_action(action,fn,*args)
            finally:
                with self.lock:self._thread_registry().discard(thread)
        thread=threading.Thread(target=run,daemon=True)
        with self.lock:self._thread_registry().add(thread)
        thread.start()
        return thread

    def _write_terminal_record(self,folder,row):
        # The terminal write of an image job record, serialized
        # with finish_auto_audit's merge on self.lock (PR #96).
        # The audit thread is spawned BEFORE this write and merges
        # its verdict into the record as it stands on disk; if its
        # read-modify-write straddled this write, the record
        # reverted to the pre-completion snapshot -- a completed
        # job filed as 'running' forever, measured at 19/20
        # reversions in the fast-auditor posture (the queue-hop
        # suites' 'running' != 'completed' CI failures). Under the
        # lock the two orders both end completed: the audit merge
        # re-reads inside the lock (finish_auto_audit), and this
        # write preserves an audit that landed first by carrying
        # the disk record's audit field into the row before
        # writing. Raises OSError through, exactly as write_json
        # did at the call sites this replaces; their guards are
        # unchanged.
        with self.lock:
            try:
                disk=read_json(folder/'job.json')
                if 'audit' in disk and 'audit' not in row:
                    row['audit']=disk['audit']
            except (OSError,ValueError):pass
            write_json(folder/'job.json',row)

    def _thread_registry(self):
        # The tracked-thread set, created on first use: suites
        # construct partial Studios via __new__ with only the
        # attributes their path needs, so the registry cannot
        # rely on __init__ having run. Callers hold self.lock.
        registry=getattr(self,'_job_threads',None)
        if registry is None:
            registry=self._job_threads=set()
        return registry

    def drain_job_threads(self,timeout=None):
        # Join every tracked job thread. An audit thread is
        # registered by the finish thread that spawns it, possibly
        # while a drain is already joining, so the scan repeats
        # until the registry holds no live thread. Returns True
        # when no tracked thread remains alive. Never call this
        # from a job thread (it would join itself).
        deadline=None if timeout is None else time.time()+timeout
        while True:
            with self.lock:alive=[t for t in self._thread_registry() if t.is_alive()]
            if not alive:return True
            for thread in alive:
                thread.join(timeout=None if deadline is None else max(0.0,deadline-time.time()))
            if deadline is not None and time.time()>=deadline:
                with self.lock:return not any(t.is_alive() for t in self._thread_registry())

    def attach(self,options,bridge_submitter=None):
        with self.lock:
            if self.current or self.image_current or self.voice.current:raise ValueError('Wait for the current job before joining videos.')
            clips=options.get('clips')
            if not isinstance(clips,list) or not 2<=len(clips)<=32:raise ValueError('Choose between two and 32 videos in playback order.')
            paths=[];settings=None;records=[]
            for clip in clips:
                if not isinstance(clip,dict):raise ValueError('Invalid video selection')
                if clip.get('kind')=='job':
                    source,row=completed_job(clip.get('id'))
                    paths.append(source/'combined.mp4' if clip.get('chain') and (source/'combined.mp4').is_file() else source/'video.mp4')
                    records.append(row)
                    if settings is None:settings=dict(row.get('settings',{}))
                elif clip.get('kind')=='upload':
                    path=asset(clip.get('id'),'video')
                    if not path:raise ValueError('Select a video file')
                    paths.append(path);records.append(None)
                else:raise ValueError('Invalid video selection')
            # Seam bridges (PR #127): with bridge_seams set,
            # the join itself generates an FL2VA bridge for
            # each seam -- an ordinary queued video job per
            # seam, submitted HERE through the caller's
            # submitter (the hub's queue), inheriting the
            # destination segment's prompt/LoRA/size/audio
            # and its character snapshot as a name. The join
            # row's thread waits for the bridges WITHOUT
            # holding the single-job slot (a held slot would
            # deadlock the bridges' own dispatch), then
            # splices and concatenates. A seam whose bridge
            # fails falls back to the plain cut, recorded --
            # a join is never lost over a bridge.
            bridges=None
            if options.get('bridge_seams'):
                if bridge_submitter is None:raise ValueError('Seam bridging is not available on this route')
                owner=options.get('owner')
                if not isinstance(owner,str) or not owner.strip():raise ValueError("Seam bridging launches generation jobs; the join must name an owner ('user' for a manual launch, otherwise the launching girl's name)")
                bridges=[]
                for seam in range(len(paths)-1):
                    source_settings=None
                    for record in (records[seam+1],records[seam]):
                        if record and record.get('settings',{}).get('prompt'):source_settings=record['settings'];break
                    if source_settings is None:
                        bridges.append(dict(seam=seam,status='skipped',reason='neither segment carries a generation record to inherit from'));continue
                    try:
                        first_name='seam-%s-a.png'%uuid.uuid4().hex;last_name='seam-%s-b.png'%uuid.uuid4().hex
                        last_frame(paths[seam],uploads_root()/first_name)
                        first_frame(paths[seam+1],uploads_root()/last_name)
                        bridge_options=dict(prompt=source_settings['prompt'],image=first_name,last_image=last_name,seconds=3,size=source_settings.get('size','source'),audio_mode=source_settings.get('audio_mode','generated'),owner=owner)
                        if source_settings.get('lora'):bridge_options.update(lora=source_settings['lora'],lora_scale=source_settings.get('lora_scale',1.0))
                        if source_settings.get('loras'):bridge_options.update(loras=source_settings['loras'])
                        source_toggles=source_settings.get('finish_toggles') or {}
                        for toggle_key in FINISH_TOGGLE_KEYS:
                            if toggle_key in source_toggles:bridge_options[toggle_key]=source_toggles[toggle_key]
                        if source_settings.get('character_snapshot'):bridge_options['character_snapshot']=source_settings['character_snapshot']
                        submitted=bridge_submitter(bridge_options)
                        bridges.append(dict(seam=seam,status='submitted',job=submitted['id']))
                    except Exception as exc:
                        bridges.append(dict(seam=seam,status='failed',reason=str(exc)))
            identifier=time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]
            folder=jobs_root()/identifier;folder.mkdir(parents=True)
            settings=dict(settings or {})
            settings.pop('imported_asset',None)
            settings.update(prompt='Manually joined video',quality='joined',seconds=0,resolution=[0,0],size=settings.get('size','source'),seed=settings.get('seed',0),joined_from=clips,continue_from=None)
            from studio_diagnostics import ensure_action
            row=dict(id=identifier,action=ensure_action(),status='running',started=time.time(),settings=settings,phase='Generating seam bridges' if bridges else 'Joining clips locally')
            if bridges is not None:row['seam_bridges']=bridges
            write_json(folder/'job.json',row)
            # A bridged join does NOT claim the single-job
            # slot up front: its bridges are queued jobs and
            # could never dispatch under a held slot. The
            # finish thread claims the slot only for the
            # final splice+concat.
            if bridges is None:self.current=identifier
            self._start_job_thread(row['action'],self.finish_attach,folder,row,paths,bridges)
            return row

    def finish_attach(self,folder,row,paths,bridges=None):
        claimed=False
        try:
            if bridges is not None:
                # Wait for the seam bridges (this thread does
                # not hold the single-job slot -- see attach),
                # splice the delivered bridge clips into the
                # path list, then claim the slot for the
                # concat itself.
                spliced=[]
                for index,path in enumerate(paths):
                    spliced.append(path)
                    if index<len(bridges):
                        bridge=bridges[index]
                        if bridge.get('status')=='submitted':
                            terminal=wait_for_job(bridge['job'])
                            if terminal is not None and terminal.get('status')=='completed' and (jobs_root()/bridge['job']/'video.mp4').is_file():
                                spliced.append(jobs_root()/bridge['job']/'video.mp4');bridge['status']='bridged'
                            else:
                                bridge['status']='fallback';bridge['reason']='bridge job '+(terminal.get('status') if terminal else 'timed out')
                        row['seam_bridges']=bridges
                        write_json(folder/'job.json',row)
                paths=spliced
                row['phase']='Joining clips locally';write_json(folder/'job.json',row)
                deadline=time.time()+600
                while time.time()<deadline:
                    with self.lock:
                        if not self.current:self.current=row['id'];claimed=True;break
                    time.sleep(2)
            row['settings']['resolution']=join_clips(paths,folder/'video.mp4')
            row['settings']['seconds']=video_seconds(folder/'video.mp4')
            try:os.link(folder/'video.mp4',folder/'combined.mp4')
            except OSError:shutil.copyfile(folder/'video.mp4',folder/'combined.mp4')
            row.update(status='completed',combined=True)
            from studio_media import attach_media;attach_media(row,folder)
        except Exception as exc:row.update(status='failed',message=str(exc))
        finally:
            row['elapsed']=row.get('elapsed_base',0)+round(time.time()-row['started']);row.pop('phase',None)
            # Guarded like every other finish path's terminal
            # write (PR #96): an OSError here previously raised
            # into the thread and left the record at 'running'
            # forever; now it files its evidence on the row and
            # in the log instead. finish_attach is the record's
            # only writer, so no lock ordering applies.
            try:write_json(folder/'job.json',row)
            except OSError as exc:
                row['persistence_error']=str(exc);LOG.record('error','video','Could not save final attach-job status',row['settings'].get('workspace_id'),row['id'],str(exc))
            # Ownership-checked clear (PR #127): a bridged
            # join claims the slot late or never, so this
            # thread may only clear a claim that is its own.
            # Plain joins claimed it in attach() under this
            # same id, so their behavior is unchanged.
            with self.lock:
                if self.current==row['id']:self.current=None

    def image_info(self):
        # Never throw: /api/state aggregates this, and a fresh install may
        # not have machine.json yet (engine setup incomplete). Report
        # not-ready instead of 400ing the whole state (which also made the
        # Electron launcher think the server never started).
        from freevideo_engine.image_gen import image_pack
        status={}
        try:status=json.loads((DATA/'image-install.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):pass
        # PR-3 (readiness visibility): a not-ready verdict now
        # carries its evidence -- which files are not intact and
        # why (missing / size / drift), via image_pack.problems --
        # and a pack check that itself fails is LOGGED and named
        # in pack_error, instead of the bare ready=False that made
        # the 2026-12-28 wedge indistinguishable from a genuine
        # not-ready in every record that existed.
        problems=None;pack_error=None
        try:
            machine=json.loads((ROOT/'runtime/machine.json').read_text(encoding='utf-8'))
            ready=image_pack.status(machine['model_root'])['ready']
            if not ready:problems=image_pack.problems(machine['model_root'])
        except Exception as exc:
            ready=False
            pack_error='%s: %s'%(type(exc).__name__,exc)
            try:
                from studio_diagnostics import LOG
                LOG.record('error','image','Image pack readiness check failed: '+pack_error)
            except Exception:pass
        try:model=image_pack.catalog()['repo']
        except Exception:model=None
        return dict(ready=ready,model=model,install=status,problems=problems,pack_error=pack_error)

    def gpu_holder(self):
        # PR-1 (Eli's addition): when the card reads occupied,
        # /api/state names the holder -- a Studio worker by pid and
        # MiB held, or an external process by pid -- instead of the
        # next job dying as no_memory confetti against an anonymous
        # card. Best-effort by construction: any failure to query
        # (no machine.json yet, NVML unavailable) reads as None --
        # no holder named -- and never an error in the state
        # response itself. Only the LARGEST holder is named: the
        # one a decision would be about.
        try:
            from freevideo_engine.background_room import Gpu,family
            machine=json.loads((ROOT/'runtime/machine.json').read_text(encoding='utf-8'))
            rows=Gpu(machine.get('gpu_uuid')).processes()
            if not rows:return None
            studio_pids=set()
            service=getattr(self,'image_service',None)
            process=getattr(service,'process',None) if service else None
            if process is not None and process.poll() is None:studio_pids.update(family(process.pid))
            pid,size=max(rows.items(),key=lambda item:item[1] or 0)
            return dict(pid=pid,mib=round(size/(1024*1024)) if size else None,kind='studio' if pid in studio_pids else 'external')
        except Exception:
            return None

    # --------------------------------------------------
    # Parallel finish lane (PR #130): the worker side.
    # _run_finish executes one 'finishing' row's stages in
    # the pipeline's order (polish -> face swap -> skin
    # match), then the continuation join and media attach
    # that used to ride the generation's finish thread, and
    # writes the terminal record. The delivered file is not
    # final until this settles: joins and continuations
    # refuse a 'finishing' job through completed_job's
    # existing completed-only contract, and the queue
    # carries the row's media metadata at THIS settle, not
    # at generation settle.
    _FINISH_STAGES=('polish','swap','match')
    # The finish pipeline's registration in the
    # stage-toggle contract (PR #136): stage name ->
    # its stamp field, which is also its payload
    # toggle key. A future finish stage registers
    # here and in FINISH_TOGGLE_KEYS and is
    # toggleable by construction.
    _FINISH_STAGE_FIELDS={'polish':'polish','swap':'face_swap','match':'skin_match'}

    def _finish_admission(self,stage,folder=None):
        """Wait out a stage's headroom rule (bounded).

        polish waits for the card itself (no generation
        slot held: video, image, or voice); swap waits for
        free VRAM >= SWAP_FINISH_VRAM_MIB OR a free
        generation slot (between generations the card is
        the desktop's alone, whatever a lagging driver
        release still shows as used); every other stage
        admits immediately. On timeout the stage proceeds
        -- admission never wedges the lane. Returns False
        when the job's finish-cancel landed while waiting:
        a cancelled job must not sit in admission holding
        the FIFO lane hostage (race audit, PR #130).
        """
        if stage not in ('polish','swap'):return True
        deadline=time.time()+FINISH_ADMISSION_WAIT_S
        while time.time()<deadline:
            if folder is not None and self._finish_cancel_requested(folder):return False
            if stage=='polish':
                if not self.current and not self.image_current and not self.voice.current:return True
            else:
                free=free_vram_mib()
                if free is None or free>=SWAP_FINISH_VRAM_MIB:return True
                if not self.current and not self.image_current:return True
            time.sleep(FINISH_POLL_S)
        return True

    def _finish_cancel_requested(self,folder):
        try:
            return bool(read_json(folder/'job.json').get('finish_cancel'))
        except (OSError,ValueError):
            return False

    def _snapshot_chain_anchor(self,folder,row):
        # Chain anchor (PR #137): the last frame of the
        # working file as it stands before the skin-match
        # stage grades it -- post-polish, post-swap,
        # whatever toggles ran. A continuation inherits
        # THIS frame (prepare() reads the parent's
        # stamp), so palette grading never stacks link
        # over link; the delivered file still gets its
        # match. Never raises, like the seams it sits
        # beside: a failed snapshot stamps itself failed
        # and continuations fall back to extracting from
        # the finished file, exactly as before this
        # existed.
        try:
            last_frame(folder/'video.mp4',folder/'chain-anchor.png')
            row['chain_anchor']={'image':'chain-anchor.png','stage':'pre-match','created_at':time.time()}
        except Exception as exc:
            row['chain_anchor']={'status':'failed','reason':str(exc)}
        try:write_json(folder/'job.json',row)
        except OSError:pass

    def _run_finish(self,folder,row):
        finish=row.setdefault('finish',{'queued_at':time.time(),'stages':{}})
        finish.setdefault('stages',{})
        finish['started_at']=time.time()
        seams={'polish':self._polish_completed_video,
               'swap':self._swap_completed_video,
               'match':self._match_completed_video}
        settled=None
        for stage in self._FINISH_STAGES:
            if self._finish_cancel_requested(folder):
                settled='cancelled'
                break
            if stage=='match' and not (row.get('chain_anchor') or {}).get('image'):
                # Chain anchor (PR #137): snapshot the
                # working file's last frame BEFORE the
                # match stage can grade it -- and before
                # the toggle check below, so the stamp
                # records the anchor even when the match
                # itself is toggled off (anchor and
                # finished file then coincide, and the
                # record still says which frame the next
                # link inherits). On a boot-recovery
                # re-run the first run's stamp stands:
                # re-snapshotting after the match landed
                # would capture the graded frame, the
                # exact thing the anchor exists to avoid.
                self._snapshot_chain_anchor(folder,row)
            success={'polish':'polished','swap':'swapped','match':'matched'}[stage]
            stamp=row.get(self._FINISH_STAGE_FIELDS[stage]) or {}
            if stamp.get('status')==success:
                # Boot recovery re-run: a stage that already
                # landed its success is not re-applied (a
                # second polish would upscale the polished
                # file again; a second swap would swap a
                # swapped face).
                finish['stages'][stage]={'skipped':'already '+success}
                continue
            toggles=row.get('settings',{}).get('finish_toggles') or {}
            if toggles.get(self._FINISH_STAGE_FIELDS[stage]) is False:
                # Toggled off for this job (PR #136): the
                # stage names its own skip on its own stamp
                # field -- no silent absence (the #132 rule)
                # -- and never waits for admission: a stage
                # that will not run must not hold the lane.
                # The stages left on compose on whatever the
                # skipped stage would have left them; no
                # stage requires another.
                row[self._FINISH_STAGE_FIELDS[stage]]={'status':'skipped','reason':'disabled by finish toggle'}
                finish['stages'][stage]={'skipped':'disabled by toggle'}
                try:write_json(folder/'job.json',row)
                except OSError:pass
                continue
            if not self._finish_admission(stage,folder):
                settled='cancelled'
                break
            record={'started_at':time.time()}
            finish['stages'][stage]=record
            row['phase']={'polish':'Finishing · polish (2x upscale + interpolation)','swap':'Finishing · face swap (identity rescue)','match':'Finishing · skin match (palette correction)'}[stage]
            try:write_json(folder/'job.json',row)
            except OSError:pass
            seams[stage](folder,row)
            record['finished_at']=time.time()
        if settled is None and self._finish_cancel_requested(folder):
            settled='cancelled'
        if settled=='cancelled':
            row['status']='cancelled'
            row['message']='Cancelled during finishing; stages already applied stand, the rest never ran.'
        else:
            if row.get('settings',{}).get('continue_from'):
                try:
                    join_continuation(folder,row['settings']['continue_from'])
                    row['combined']=True
                except (ValueError,OSError,subprocess.TimeoutExpired) as exc:
                    row['message']='New segment is ready, but joining failed: '+str(exc)
            from studio_media import attach_media;attach_media(row,folder)
            row['status']='completed'
        finish['completed_at']=time.time()
        row.pop('phase',None)
        row['elapsed']=row.get('elapsed_base',0)+round(time.time()-row['started']) if row.get('started') else row.get('elapsed',0)
        try:
            write_json(folder/'job.json',row)
        except OSError as exc:
            LOG.record('error','video','Could not save finished video-job status',row.get('settings',{}).get('workspace_id'),row.get('id'),str(exc))
        LOG.record('info','video','Finish lane settled job (%s)'%row['status'],row.get('settings',{}).get('workspace_id'),row.get('id'))

    def resume_finishing(self,row_id):
        """Boot recovery (PR #130): re-submit a job whose
        record still reads 'finishing' after a backend
        restart. The lane's skip-success rule makes the
        re-run safe on a partially finished row."""
        folder=jobs_root()/row_id
        try:
            row=read_json(folder/'job.json')
        except (OSError,ValueError):
            return False
        if row.get('status')!='finishing' or not (folder/'video.mp4').is_file():
            return False
        self.finish_lane.submit(folder,row)
        return True

    def start_image(self, options):
        with self.lock:
            if self.current or self.image_current or self.voice.current:raise ValueError('Wait for the current image or video to finish first.')
            resuming=options.get('_resume',False)
            previous=read_json(image_jobs_root()/options['_queued_id']/'job.json') if resuming else {}
            if resuming:options=dict(previous['settings'],_queued_id=options['_queued_id'],_resume=True)
            references=options.get('images',[])
            if not isinstance(references,list) or len(references)>4:raise ValueError('Choose up to four reference images, in order A–D.')
            for reference in references:asset(reference,'image')
            # Pluggable Models last hop: a job naming an SDXL catalog
            # entry generates through the queue's resident adapter --
            # until this branch existed, start_image routed EVERY
            # image job to the Qwen Service below and the pipeline
            # _ensure_model had loaded sat unused. Any other model_id
            # (or none) keeps the Qwen path below bit-for-bit.
            model_id=options.get('model_id')
            if model_id:
                from studio_models import CATALOG
                entry=CATALOG.get(model_id)
                if entry is not None and entry.get('adapter')=='sdxl-diffusers':
                    return self._start_sdxl_image(options,references,model_id)
            # Trained-LoRA wiring (PR #81): the Qwen route takes a
            # settings.lora exactly as the SDXL branch does -- the
            # queue resolved the training-catalog id at dispatch
            # into the verified _lora_path/_lora_sha256 pair. A
            # LoRA that reaches here unresolved is refused by name,
            # never silently dropped (the pre-#81 Qwen route built
            # its engine value without the LoRA at all, so a named
            # LoRA simply never drove the generation).
            if options.get('lora') and not options.get('_lora_path'):raise ValueError("Qwen LoRA '%s' is not resolved; LoRA jobs must run through the queue so the training-catalog id is resolved and SHA-verified at dispatch first."%options.get('lora'))
            if options.get('loras') and not options.get('_loras'):raise ValueError("Qwen LoRA stack '%s' is not resolved; stacked LoRA jobs must run through the queue so every training-catalog id is resolved and SHA-verified at dispatch first."%(', '.join(str(entry.get('id')) if isinstance(entry,dict) else str(entry) for entry in options.get('loras') or [])))
            # Per-job Base DiT (PR #82): naming 'image-dit-base'
            # without the queue's dispatch stamp is refused by
            # name, never silently served by the Turbo runner --
            # the queue verifies the Base pack file is installed
            # and stamps '_dit_mode' from the model_id alone.
            if model_id=='image-dit-base' and not options.get('_dit_mode'):raise ValueError("Base DiT model 'image-dit-base' is not resolved; per-job DiT jobs must run through the queue so the base DiT install is verified and the mode is stamped at dispatch first.")
            # PR-3: the refusal names the evidence image_info
            # surfaced -- the not-intact files with their reason
            # class, or the pack check's own failure -- instead of
            # a bare 'needs repair' the next wedge would have to
            # guess at.
            info=self.image_info()
            if not info['ready']:
                reason=''
                if info.get('pack_error'):reason=' Pack check failed: '+info['pack_error']
                elif info.get('problems'):
                    named=', '.join('%s (%s)'%(p['file'],p['reason']) for p in info['problems'][:5])
                    if len(info['problems'])>5:named+=' and %d more'%(len(info['problems'])-5)
                    reason=' Not intact: '+named+'.'
                raise ValueError('Image model is still downloading or needs repair.'+reason)
            from freevideo_engine.image_gen.service import Service
            if self.image_service is None:
                machine=json.loads((ROOT/'runtime/machine.json').read_text(encoding='utf-8'))
                upload_directory=uploads_root().resolve()
                self.image_service=Service(lambda:(ROOT/'runtime',machine),lambda:str(upload_directory),video_busy=lambda:bool(self.current),idle_seconds=30)
            from freevideo_engine.image_gen.chroma_refine import validate_refine
            refine=validate_refine(options.get('refine'))
            value=dict(refine=refine,prompt=options.get('prompt'),width=options.get('width',768),height=options.get('height',768),images=references,seed=options.get('seed') if options.get('seed') is not None else secrets.randbelow(2147483647))
            if options.get('lora'):
                # The engine request's trained-LoRA entry is built
                # HERE, from the queue-resolved fields alone: the
                # catalog id, its verified file + pinned SHA, the
                # job's scale. A '_trained_lora' key smuggled into
                # the job payload is never read, so the payload
                # cannot point the engine at an arbitrary file --
                # the internal channel is minted server-side, the
                # PR #77 trust posture carried to the Qwen route.
                # The fields also persist in the job row's settings
                # (below), so a checkpoint resume rebuilds the same
                # request from the saved settings and re-attaches.
                scale=options.get('lora_scale')
                scale=1.0 if scale is None else float(scale)
                value.update(lora=options['lora'],lora_scale=scale,_lora_path=options['_lora_path'],_lora_sha256=options.get('_lora_sha256'))
                value['_trained_lora']=dict(id=options['lora'],path=options['_lora_path'],sha256=options.get('_lora_sha256'),strength=scale)
            if options.get('_loras'):
                # The LoRA stack, minted HERE from the queue's
                # '_loras' stamp alone, in the order the job
                # named them -- the same server-side trust
                # posture as the singular entry above: the
                # payload's own list is never read for paths, so
                # it cannot point the engine at arbitrary files.
                # The stamp itself rides the value (as _lora_path
                # does for the singular), so it persists in the
                # row settings: a checkpoint resume rebuilds the
                # same stack from the saved settings, and the
                # finish stamp reads it there. The payload list
                # itself never enters the value -- the engine
                # Service reads a value 'loras' key as IMAGE PACK
                # entries, a different catalog entirely.
                value['_loras']=options['_loras']
                value['_trained_loras']=[dict(id=spec['id'],path=spec['path'],sha256=spec.get('sha256'),strength=float(spec['scale'])) for spec in options['_loras']]
            if options.get('_dit_mode'):
                # Per-job Base DiT (PR #82): the engine request's
                # DiT mode is minted HERE, from the queue's dispatch
                # stamp alone -- a 'dit' key in the job payload is
                # never read, so the payload cannot choose a DiT.
                # Both keys persist in the row settings (below), so
                # a checkpoint resume rebuilds the same request and
                # re-selects the same DiT. Jobs without the stamp
                # send no 'dit' at all: the engine keeps resolving
                # the global toggle (env > dit-choice.json > turbo)
                # exactly as before this PR.
                if options['_dit_mode'] not in ('base','turbo'):raise ValueError('Unknown per-job DiT mode %r; the queue stamps base or turbo.'%options['_dit_mode'])
                value['dit']=options['_dit_mode'];value['_dit_mode']=options['_dit_mode']
            identifier=options.get('_queued_id') or time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]
            folder=image_jobs_root()/identifier;folder.mkdir(parents=True,exist_ok=True)
            action=previous.get('action') or _queued_action(image_jobs_root(),options.get('_queued_id'))
            row=dict(id=identifier,action=action,status='running',checkpoint_capable=True,elapsed_base=previous.get('elapsed',0) if resuming else 0,started=time.time(),settings=dict(value,context_snapshot=options.get('context_snapshot'),workspace_id=options.get('workspace_id'),user_prompt=options.get('user_prompt'),model_spec=options.get('model_spec'),character_snapshot=options.get('character_snapshot')))
            # Establish writable durable metadata before launching any GPU work.
            write_json(folder/'job.json',row)
            checkpoint=folder/'checkpoint';checkpoint.mkdir(exist_ok=True);(checkpoint/'pause.request').unlink(missing_ok=True)
            try:started=self.image_service.start('generate',value,checkpoint_directory=checkpoint)
            except Exception as exc:
                row.update(status='failed',message=str(exc));write_json(folder/'job.json',row);raise
            self.image_current=identifier;self.image_states[identifier]=row
            LOG.record('info','image','Image generation started',options.get('workspace_id'),identifier)
            self._start_job_thread(action,self.finish_image,folder,row,started['job'])
            return row

    def finish_image(self,folder,row,key):
        last_phase=None
        try:
            while True:
                state=self.image_service.status(key)
                row.update(phase=state.get('stage',state.get('phase')),progress=state.get('fraction'),elapsed=row.get('elapsed_base',0)+round(time.time()-row['started']))
                if row.get('phase')!=last_phase:
                    last_phase=row.get('phase');LOG.record('info','image','Image stage: '+str(last_phase),row['settings'].get('workspace_id'),row['id'])
                if state['phase']=='paused':
                    self.image_service.stop_for_generation()
                    from freevideo_engine.studio_checkpoint import ready
                    if not ready(folder/'checkpoint'):raise ValueError('Image worker exited without a valid checkpoint')
                    row.update(status='paused',phase='Paused · GPU released',message='Saved image sampling step');break
                if (folder/'checkpoint/pause.request').is_file():row.update(status='pausing',phase='Pausing at next image step')
                if state['phase']=='complete':
                    source=(uploads_root()/state['file']).resolve()
                    if not source.is_relative_to(uploads_root().resolve()):raise ValueError('Invalid result path')
                    name=uuid.uuid4().hex+'.png';shutil.copyfile(source,uploads_root()/name)
                    row.update(status='completed',image=name)
                    # The DiT mode the runner actually loaded (PR
                    # #82), reported by the worker itself: the
                    # finished record states the mode that ran, not
                    # merely the mode that was asked for. Since PR
                    # #83 the worker reports it for EVERY Qwen job
                    # (requested or not) and the Service takes it
                    # from the worker's row alone, so a model-less
                    # job's record states its executed mode too --
                    # the two days of model-less jobs filed with
                    # no mode at all (while the pack toggle sat on
                    # Base) are the defect this closes.
                    if state.get('dit_mode'):row['dit_mode']=state['dit_mode']
                    break
                if state['phase'] in ('failed','cancelled'):
                    row.update(status=state['phase'],message=state.get('error','Image cancelled'))
                    if state.get('error_detail'):row['error_detail']=state['error_detail']
                    # The executed DiT mode on failure too (PR
                    # #83, Kavya's #82 NOTE 2): the completed
                    # branch above stamps it from the worker's
                    # report, and a failed job's record states it
                    # on the same terms -- parity with the PR #81
                    # LoRA stamp, which the finally block below
                    # applies on completion and failure alike. A
                    # state that carries no executed mode (the
                    # failure preceded any runner) stamps nothing.
                    if state.get('dit_mode'):row['dit_mode']=state['dit_mode']
                    # The image worker's stderr tail (PR #75): the
                    # failure's evidence, carried on the record itself
                    # -- a worker_exit without it is what left the
                    # 2026-12-24 dual-backend failures unprovable.
                    if state.get('worker_stderr_tail'):row['worker_stderr_tail']=state['worker_stderr_tail']
                    # The failure's last-progress and exit-code
                    # stamps (PR-1): where the worker had got to
                    # when it died or was stopped at the deadline,
                    # and the code its process actually exited
                    # with -- the pair that separates 'killed at
                    # 600s during decode' from 'crashed at load'
                    # in one read of the record.
                    if state.get('last_progress'):row['last_progress']=state['last_progress']
                    if state.get('worker_exit_code') is not None:row['worker_exit_code']=state['worker_exit_code']
                    break
                try:write_json(folder/'job.json',row)
                except PermissionError as exc:LOG.record('warning','image','Progress-file update delayed by Windows',row['settings'].get('workspace_id'),row['id'],str(exc))
                time.sleep(.4)
        except Exception as exc:
            row.update(status='failed',message=str(exc))
            if self.image_service and self.image_service.busy():
                try:self.image_service.cancel(key);self.image_service.stop_for_generation()
                except Exception as stop_error:LOG.record('error','image','Could not stop failed image worker',row['settings'].get('workspace_id'),row['id'],str(stop_error))
        finally:
            # The event details carry the worker's exception type + message
            # when the service passed one up: the mapped code alone
            # ('generation_failed') is not diagnosable evidence.
            detail=row.get('error_detail');message=row.get('message')
            LOG.record('error' if row.get('status')=='failed' else 'info','image','Image generation '+row.get('status','stopped'),row['settings'].get('workspace_id'),row['id'],message if not detail else f'{message}: {detail}')
            # The trained LoRA this job generated under (PR #81):
            # the catalog id + scale the queue resolved at dispatch
            # and the worker received, named on the record exactly
            # as finish_sdxl_image stamps the SDXL adapter's
            # report -- on completion and failure alike. A
            # LoRA-less job stamps nothing, exactly as before.
            if row['settings'].get('lora'):row['lora']=dict(id=row['settings']['lora'],scale=row['settings'].get('lora_scale',1.0))
            if row['settings'].get('_loras'):row['loras']=[dict(id=spec['id'],scale=spec['scale'],sha256=spec.get('sha256')) for spec in row['settings']['_loras']]
            if row.get('status')=='completed' and row.get('image'):
                from studio_media import probe_media;row['media']=probe_media(uploads_root()/row['image'])
                from studio_library import index_job_output;index_job_output(row,uploads_root()/row['image'],row.get('media'))
                # PR #54: the Studio itself now fires the PC auditor
                # (PR #52) on the finished image -- previously nothing
                # triggered one and verdicts needed a manual invoke per
                # shot. On a daemon thread so it can never block or
                # fail this job; the thread merges row['audit'] into
                # job.json when the auditor lands (AUD activity rows
                # from PR #53 show the run in the queue meanwhile).
                self._start_job_thread(row.get('action'),self.finish_auto_audit,folder,row,uploads_root()/row['image'])
            try:self._write_terminal_record(folder,row)
            except OSError as exc:
                row['persistence_error']=str(exc);LOG.record('error','image','Could not save final image-job status',row['settings'].get('workspace_id'),row['id'],str(exc))
            finally:
                with self.lock:self.image_current=None

    def _start_sdxl_image(self,options,references,model_id):
        # Called from start_image with self.lock held, references
        # already validated. The adapter comes ONLY from the queue's
        # residency (JobQueue.tick sets self.swap_residency to the
        # instance its _ensure_model verified for this job); there is
        # deliberately no fallback load here -- a direct call with no
        # verified residency fails clean, named, before any job
        # folder or GPU work exists.
        residency=getattr(self,'swap_residency',None)
        adapter=residency.resident_adapter(model_id) if residency is not None else None
        if adapter is None:raise ValueError("SDXL model '%s' is not resident; image jobs naming it must run through the queue so the swap protocol loads and verifies it first."%model_id)
        if options.get('lora') and not options.get('_lora_path'):raise ValueError("SDXL LoRA '%s' is not resolved; LoRA jobs must run through the queue so the training-catalog id is resolved and SHA-verified at dispatch first."%options.get('lora'))
        if options.get('loras') and not options.get('_loras'):raise ValueError("SDXL LoRA stack '%s' is not resolved; stacked LoRA jobs must run through the queue so every training-catalog id is resolved and SHA-verified at dispatch first."%(', '.join(str(entry.get('id')) if isinstance(entry,dict) else str(entry) for entry in options.get('loras') or [])))
        if options.get('pose_image') is not None:asset(options['pose_image'],'image')
        seed=options.get('seed') if options.get('seed') is not None else secrets.randbelow(2147483647)
        value=dict(prompt=options.get('prompt'),negative_prompt=options.get('negative_prompt',''),width=options.get('width',768),height=options.get('height',768),images=references,seed=seed,model_id=model_id,steps=options.get('steps'),style=options.get('style'),pose_image=options.get('pose_image'),ip_adapter_scale=options.get('ip_adapter_scale'),lora=options.get('lora'),lora_scale=options.get('lora_scale'),_lora_path=options.get('_lora_path'),_lora_sha256=options.get('_lora_sha256'),_loras=options.get('_loras'),identity_route=options.get('identity_route'),pulid_weight=options.get('pulid_weight'),pulid_start=options.get('pulid_start'),pulid_end=options.get('pulid_end'),face_detail=options.get('face_detail'))
        identifier=options.get('_queued_id') or time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]
        folder=image_jobs_root()/identifier;folder.mkdir(parents=True,exist_ok=True)
        # checkpoint_capable=False, honestly: the diffusers adapter
        # generates synchronously and cannot checkpoint-pause or
        # resume mid-sampling the way the Qwen worker can (SDXL jobs
        # are short). The queue's pause/thermal paths read this flag
        # and refuse rather than fake a checkpoint.
        action=_queued_action(image_jobs_root(),options.get('_queued_id'))
        row=dict(id=identifier,action=action,status='running',checkpoint_capable=False,elapsed_base=0,started=time.time(),settings=dict(value,context_snapshot=options.get('context_snapshot'),workspace_id=options.get('workspace_id'),user_prompt=options.get('user_prompt'),model_spec=options.get('model_spec'),character_snapshot=options.get('character_snapshot')))
        # Establish writable durable metadata before launching any GPU work.
        write_json(folder/'job.json',row)
        self.image_current=identifier;self.image_states[identifier]=row
        LOG.record('info','image','SDXL image generation started (%s)'%model_id,options.get('workspace_id'),identifier)
        self._start_job_thread(action,self.finish_sdxl_image,folder,row,adapter,value)
        return row

    def finish_sdxl_image(self,folder,row,adapter,value):
        # The SDXL hop's completion path: adapter.generate runs here
        # (its pipeline is already resident; generation is one
        # synchronous call), the result lands in uploads under a
        # fresh name, and the completion tail mirrors finish_image
        # exactly -- media probe, library index, PR #54 auto-audit --
        # so an SDXL job is indistinguishable downstream from a Qwen
        # job. An adapter failure fails the job clean with the
        # adapter's stated reason and releases the image lock.
        try:
            from PIL import Image
            def load_reference(name):
                with Image.open(asset(name,'image')) as opened:return opened.copy()
            call=dict(prompt=value['prompt'],negative_prompt=value['negative_prompt'],seed=value['seed'],width=value['width'],height=value['height'])
            if value.get('steps') is not None:call['steps']=value['steps']
            if value.get('style') is not None:call['style']=value['style']
            if value.get('ip_adapter_scale') is not None:call['ip_adapter_scale']=value['ip_adapter_scale']
            # The identity route (PR #91): the job's selection
            # and PuLID knobs ride to the adapter verbatim; the
            # adapter owns their validation and the mutual-
            # exclusion refusals, and stamps the effective spec
            # back (pulid_used, copied onto the row below).
            if value.get('identity_route') is not None:call['identity_route']=value['identity_route']
            if value.get('pulid_weight') is not None:call['pulid_weight']=value['pulid_weight']
            if value.get('pulid_start') is not None:call['pulid_start']=value['pulid_start']
            if value.get('pulid_end') is not None:call['pulid_end']=value['pulid_end']
            if value.get('lora'):
                # The queue-resolved trained LoRA (PR #77): the id
                # the job named, the promoted file + catalog-pinned
                # SHA the queue verified at dispatch, the job's
                # scale. The adapter takes the triple or nothing --
                # see SdxlAdapter.generate.
                call['lora_id']=value['lora'];call['lora_path']=value.get('_lora_path');call['lora_sha256']=value.get('_lora_sha256')
                if value.get('lora_scale') is not None:call['lora_scale']=value['lora_scale']
            if value.get('_loras'):
                # The queue-resolved LoRA stack: the verified
                # spec list, in the order the job named them. The
                # adapter takes the list or nothing -- a partial
                # or unresolved stack never reaches it (the
                # dispatch and the guard above see to that).
                call['loras']=value['_loras']
            if value['images']:call['reference_image']=load_reference(value['images'][0])
            if value.get('pose_image'):call['pose_image']=load_reference(value['pose_image'])
            # Per-job stamps start clean (PR #91): the finally
            # block copies the adapter's detailer report onto the
            # row, and a stale report from an earlier job on this
            # resident adapter must never leak into this record.
            try:adapter.face_detail_report=None
            except Exception:pass
            image=adapter.generate(**call)
            if value.get('face_detail'):
                # The face-correction post-pass (PR #91): an
                # OPTIONAL polish on the finished generation.
                # It runs here, on the generated image, before
                # the save -- and it can never fail the job: the
                # generation already succeeded, so a detailer
                # failure keeps the original image and names
                # itself on the record instead.
                fd=value['face_detail'] if isinstance(value['face_detail'],dict) else {}
                try:
                    image,report=adapter.detail_faces(image,trigger=fd.get('trigger'),prompt=fd.get('prompt'),denoise=fd.get('denoise'),seed=value['seed'],steps=value.get('steps'))
                except Exception as detail_error:
                    adapter.face_detail_report={'status':'error','error':str(detail_error)}
            name=uuid.uuid4().hex+'.png';image.save(uploads_root()/name)
            row.update(status='completed',image=name)
        except Exception as exc:
            row.update(status='failed',message=str(exc))
        finally:
            # (The faceid_projection stamp that stood here was
            # removed with the FaceID route, PR #107: new job
            # records carry no such field. Historical records
            # keep theirs -- records are history.)
            # The trained LoRA this job actually generated under
            # (catalog id + scale in force on the resident build),
            # named on the record by the adapter. A LoRA-less
            # job stamps nothing, exactly as before PR #77.
            lora_used=getattr(adapter,'lora_used',None)
            if lora_used:row['lora']=lora_used
            loras_used=getattr(adapter,'loras_used',None)
            if loras_used:row['loras']=loras_used
            # The PuLID spec this job actually ran (PR #91) and
            # the face-detailer report, named on the record by
            # the adapter -- the same precedent as lora above.
            # Non-PuLID / non-detailer jobs stamp nothing.
            pulid_used=getattr(adapter,'pulid_used',None)
            if pulid_used:row['pulid']=pulid_used
            face_detail_report=getattr(adapter,'face_detail_report',None)
            if face_detail_report:row['face_detail']=face_detail_report
            LOG.record('error' if row.get('status')=='failed' else 'info','image','SDXL image generation '+row.get('status','stopped'),row['settings'].get('workspace_id'),row['id'],row.get('message'))
            if row.get('status')=='completed' and row.get('image'):
                from studio_media import probe_media;row['media']=probe_media(uploads_root()/row['image'])
                from studio_library import index_job_output;index_job_output(row,uploads_root()/row['image'],row.get('media'))
                self._start_job_thread(row.get('action'),self.finish_auto_audit,folder,row,uploads_root()/row['image'])
            row['elapsed']=row.get('elapsed_base',0)+round(time.time()-row['started']);row.pop('phase',None)
            try:self._write_terminal_record(folder,row)
            except OSError as exc:
                row['persistence_error']=str(exc);LOG.record('error','image','Could not save final image-job status',row['settings'].get('workspace_id'),row['id'],str(exc))
            finally:
                with self.lock:self.image_current=None

    def finish_auto_audit(self,folder,row,image):
        # Daemon-thread tail of finish_image: run the auditor against a
        # copy, then merge ONLY the audit field into the job record as
        # it stands on disk (the completion write may have landed after
        # this thread started). Every failure is already recorded on
        # the copy as audit_failed by studio_auto_audit; a failure here
        # leaves the completed job exactly as it was.
        try:
            from studio_auto_audit import audit_completed_image
            audited=dict(row);audit_completed_image(audited,image,folder=folder,root=WORKSPACES/'auditor')
            if 'audit' not in audited:return
            row['audit']=audited['audit']
            # The merge, serialized with the finish path's
            # terminal write on self.lock (PR #96): the re-read
            # happens inside the lock, so the snapshot merged
            # into is never older than a terminal write that
            # already landed -- and a terminal write still to
            # come preserves this audit (see
            # _write_terminal_record). Without the lock this
            # read-modify-write reverted completed records to
            # 'running' whenever it straddled the finish write.
            with self.lock:
                try:current=read_json(folder/'job.json')
                except (OSError,ValueError):current=row
                current['audit']=audited['audit'];write_json(folder/'job.json',current)
        except Exception:pass

    def cancel_image(self):
        if self.image_current and self.image_service:self.image_service.cancel(self.image_service.key)

    def history(self):
        rows=[]
        for path in sorted(jobs_root().glob('*/job.json'),reverse=True)[:50]:
            try:
                row=read_json(path)
                if row['status'] in ('running','cancelling','pausing'):
                    row['elapsed']=row.get('elapsed_base',0)+round(time.time()-row['started'])
                    if not row.get('phase'):row['phase'],row['progress']=phase(path.parent)
                if row.get('status')=='completed' and not (path.parent/'video.mp4').is_file():continue
                if row.get('hidden'):continue
                rows.append(row)
            except ValueError:
                pass
        return rows

    def _start_wan_video(self,options,model_id,entry):
        # Called from start() with self.lock held. The adapter comes
        # ONLY from the queue's residency (JobQueue.tick sets
        # self.swap_residency to the instance its _ensure_model
        # verified for this job); there is deliberately no fallback
        # load here and NO fallthrough to prepare() -- a named Wan
        # model that is not resident fails clean, named, before any
        # job folder or GPU work exists. Loading a pipeline is not
        # dispatch; this branch is the dispatch.
        residency=getattr(self,'swap_residency',None)
        adapter=residency.resident_adapter(model_id) if residency is not None else None
        if adapter is None:raise ValueError("Wan video model '%s' is not resident; video jobs naming it must run through the queue so the swap protocol loads and verifies it first."%model_id)
        prompt=options.get('prompt')
        if not isinstance(prompt,str) or not prompt.strip():raise ValueError('Enter a prompt for the Wan video job')
        # The TI2V frame contract: the catalog row is Wan2.2-TI2V-5B
        # -- an image-to-video model whose generate_segment takes
        # the start frame as its image kwarg, and neither the row
        # nor the adapter names a text-only mode for it. A Wan-named
        # job arriving without a frame in EITHER field the house
        # sends one in is therefore refused by name, here, before
        # generation; the pre-#84 code resolved the same
        # contradiction by dropping the frame and letting the H3
        # engine invent the subject from text.
        references=options.get('images')
        frame_ref=references[0] if isinstance(references,list) and references else None
        if not isinstance(frame_ref,str) or not frame_ref:
            # The singular-field fallback (PR #84 fix pass, Kavya
            # blocker 1): the house's own capture writes a video
            # job's context frame into the SINGULAR image field
            # (studio_workspaces.capture, engine 'video': context
            # references land at result['image']), and prepare() --
            # the video route's own convention -- treats singular
            # image as the first frame. A branch reading only
            # images[0] refused that canonical shape, so the Wan
            # route was unreachable from the Studio's own context
            # flow. Precedence: images[0] wins when both fields are
            # present (the incident's shape); the singular field is
            # the fallback; neither refuses by name, below. The
            # fallback frame passes the same asset() check and is
            # stamped identically -- the record names the consumed
            # reference the same way regardless of which field
            # carried it.
            frame_ref=options.get('image')
        if not isinstance(frame_ref,str) or not frame_ref:raise ValueError("Wan TI2V model '%s' requires a start frame (images[0], or the singular image field capture fills from project context); a text-only run would invent the subject."%model_id)
        # The frame is validated through the image route's own
        # asset() check, so a Wan job's frame obeys exactly the
        # rules an image job's references obey.
        frame_path=asset(frame_ref,'image')
        seed=options.get('seed') if options.get('seed') is not None else secrets.randbelow(2147483647)
        try:seed=int(seed)
        except (TypeError,ValueError):raise ValueError('Seed must be an integer')
        value=dict(prompt=prompt,seed=seed,model_id=model_id,image=frame_ref,task='ti2v')
        for key in ('width','height','fps','steps','num_frames','guidance','negative_prompt'):
            if options.get(key) is not None:value[key]=options[key]
        # The LoRA stamps the queue resolver verified (PR #118)
        # ride value into finish_wan_video; value is built field
        # by field here, so they are threaded explicitly -- an
        # unstamped lora id in options rides nothing.
        if options.get('_lora_path'):
            value['_lora_path']=options['_lora_path'];value['_lora_sha256']=options.get('_lora_sha256');value['lora']=options.get('lora');value['lora_scale']=options.get('lora_scale',1.0)
        if value.get('num_frames') is None and options.get('frames') is not None:value['num_frames']=options['frames']
        if value.get('guidance') is None and options.get('guidance_scale') is not None:value['guidance']=options['guidance_scale']
        identifier=options.get('_queued_id') or time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]
        folder=jobs_root()/identifier;folder.mkdir(parents=True,exist_ok=True)
        action=_queued_action(jobs_root(),options.get('_queued_id'))
        # Testimony (PR #83 doctrine, carried to video): the record
        # states what EXECUTED -- the ti2v task, the Wan spec that
        # ran, the frame reference actually consumed -- minted here,
        # in the branch that runs, never copied from the request
        # (whose model_spec, stamped at capture from the global
        # video selection, named the H3 default for the incident
        # job). The prepare()-path records keep their shape.
        spec=dict(id=model_id,name=entry.get('name'),engine=entry.get('engine'),adapter=entry.get('adapter'),kind=entry.get('kind'))
        row=dict(id=identifier,action=action,status='running',checkpoint_capable=False,elapsed_base=0,started=time.time(),
                 task='ti2v',model_spec=spec,image=frame_ref,
                 settings=dict(value,context_snapshot=options.get('context_snapshot'),workspace_id=options.get('workspace_id'),user_prompt=options.get('user_prompt'),model_spec=spec,character_snapshot=options.get('character_snapshot'),finish_toggles=stage_toggles_from(options,FINISH_TOGGLE_KEYS)))
        # checkpoint_capable=False, honestly: the diffusers adapter
        # generates synchronously and cannot checkpoint-pause mid-
        # sampling the way the legacy worker can (same posture as
        # the SDXL image branch). The queue's pause/thermal paths
        # read this flag and refuse rather than fake a checkpoint.
        # Establish writable durable metadata before launching any GPU work.
        write_json(folder/'job.json',row)
        (folder/'prompt.txt').write_text(prompt,encoding='utf-8')
        self.current=identifier
        LOG.record('info','video','Wan video generation started (%s)'%model_id,options.get('workspace_id'),identifier)
        self._start_job_thread(action,self.finish_wan_video,folder,row,adapter,value,frame_path)
        return row

    def _settle_queue_failure(self,row,status='failed'):
        # Direct settle (PR #86): the Wan finish thread settles
        # its queue row itself on failure -- see
        # JobQueue.settle_terminal for the full rationale. PR #88
        # extends the same direct settle to 'cancelled': the
        # cooperative abort unwinds in this thread too, and a
        # cancelled row left to the poll would repeat the
        # 'cancelling' forever failure the throat exists to end.
        # The queue is tick's queue_settler; a start that never
        # came through the queue leaves it None and nothing
        # settles (the job was never the queue's). A settle
        # failure must never fail the finish path: tick's poll
        # remains the backstop, and the miss is logged, not
        # swallowed.
        queue=getattr(self,'queue_settler',None)
        if queue is None:return
        try:queue.settle_terminal(row['id'],status,row.get('message',''),row.get('elapsed'))
        except Exception as exc:LOG.record('error','video','Direct queue settle failed; the queue poll remains the backstop for this job',row['settings'].get('workspace_id'),row['id'],str(exc))

    def _polish_completed_video(self,folder,row):
        # Automatic video polish (PR #108, studio_video_polish):
        # the delivered file is the polished one (2x upscale +
        # 2x fps). The polish seam never raises and never loses
        # the original -- its stamp on the row is the visible
        # record: 'polished', 'failed' (original kept), or
        # 'unavailable' (tools not installed). Runs inside the
        # finish thread, before attach_media, so the media
        # metadata describes the file actually delivered.
        old_phase=row.get('phase')
        try:
            row['phase']='Polishing video (2x upscale + interpolation)'
            write_json(folder/'job.json',row)
        except OSError:
            pass
        from studio_video_polish import polish_stamp_for,thermal_guard
        stamp=polish_stamp_for(folder/'video.mp4',guard=thermal_guard())
        row['polish']=stamp
        workspace_id=row['settings'].get('workspace_id')
        if stamp.get('status')=='polished':
            LOG.record('info','video','Video polished: %sx%s@%sfps %s frames -> %sx%s@%sfps %s frames'%(
                stamp['from']['width'],stamp['from']['height'],stamp['from']['fps'],stamp['from']['frames'],
                stamp['to']['width'],stamp['to']['height'],stamp['to']['fps'],stamp['to']['frames']),
                workspace_id,row['id'])
        elif stamp.get('status')=='failed':
            LOG.record('error','video','Video polish failed; original kept: '+str(stamp.get('reason')),workspace_id,row['id'])
        if old_phase is None:row.pop('phase',None)
        else:row['phase']=old_phase

    def _swap_completed_video(self,folder,row):
        # Automatic face swap (PR #120, studio_face_swap): step
        # 5 of the video pipeline, after polish -- H3 faces
        # drift toward generic in motion, and the swap rescues
        # the job's character identity from her enrolled
        # auditor refs on the final (polished) pixels. The
        # seam never raises and never loses the pre-swap file;
        # its stamp is its own field (row['face_swap'], never
        # nested into polish's): 'swapped', 'skipped' (no
        # character named, or too few refs enrolled),
        # 'unavailable' (tools/venv not installed), or 'failed'
        # (pre-swap file kept). Runs inside the finish thread,
        # before attach_media and before any continuation
        # join, like polish: a continued job's new segment is
        # swapped once, and combined.mp4 is never re-swapped.
        from studio_auto_audit import job_character
        character=job_character(row)
        old_phase=row.get('phase')
        try:
            row['phase']='Face swap (identity rescue)'
            write_json(folder/'job.json',row)
        except OSError:
            pass
        from studio_face_swap import swap_stamp_for
        from studio_video_polish import thermal_guard
        stamp=swap_stamp_for(folder/'video.mp4',character=character,guard=thermal_guard())
        row['face_swap']=stamp
        workspace_id=row['settings'].get('workspace_id')
        if stamp.get('status')=='swapped':
            LOG.record('info','video','Face swapped toward %s (%s, %s refs, %s): %s of %s frames'%(
                stamp['character'],stamp['model'],stamp['sources'],stamp['provider'],
                stamp['frames_swapped'],stamp['frames']),workspace_id,row['id'])
        if stamp.get('degraded'):
            # PR #132: a CPU-fallback swap is named at error
            # level the moment it lands -- the deploy proof
            # that hid for two deploys was a quiet stamp.
            LOG.record('error','video','Face swap DEGRADED: %s'%stamp['degraded'],workspace_id,row['id'])
        elif stamp.get('status')=='failed':
            LOG.record('error','video','Face swap failed; pre-swap video kept: '+str(stamp.get('reason')),workspace_id,row['id'])
        if old_phase is None:row.pop('phase',None)
        else:row['phase']=old_phase
    def _match_completed_video(self,folder,row,target=None):
        # Automatic skin color-match (PR #123,
        # studio_skin_match): step 5 of Eli's anti-drift
        # spec, after the face swap -- the swap repaints
        # face skin, then this stage nudges the whole
        # frame's skin palette statistics back toward the
        # character's enrolled anchor baseline (PR #122).
        # The seam never raises and never loses the
        # pre-match file; its stamp is its own field
        # (row['skin_match']): 'matched', 'skipped' (no
        # character named, or no baseline enrolled),
        # 'unavailable' (ffmpeg/venv not installed), or
        # 'failed' (pre-match file kept). Runs inside the
        # finish thread, before attach_media and before
        # any continuation join, like polish and the swap:
        # segments are matched once, combined.mp4 is never
        # re-matched.
        from studio_auto_audit import job_character
        character=job_character(row)
        old_phase=row.get('phase')
        try:
            row['phase']='Skin match (palette correction)'
            write_json(folder/'job.json',row)
        except OSError:
            pass
        from studio_skin_match import match_stamp_for
        from studio_video_polish import thermal_guard
        # target defaults to the job's own video.mp4 (the
        # finish lane's call); the post-hoc route (PR
        # #138) passes a joined film's combined.mp4, so
        # the one stage serves both files unchanged.
        stamp=match_stamp_for(target or folder/'video.mp4',character=character,guard=thermal_guard())
        row['skin_match']=stamp
        workspace_id=row['settings'].get('workspace_id')
        if stamp.get('status')=='matched':
            LOG.record('info','video','Skin matched toward %s (%s refs): %s of %s frames'%(
                stamp['character'],stamp['baseline_refs'],
                stamp['frames_matched'],stamp['frames']),workspace_id,row['id'])
        elif stamp.get('status')=='failed':
            LOG.record('error','video','Skin match failed; pre-match video kept: '+str(stamp.get('reason')),workspace_id,row['id'])
        if old_phase is None:row.pop('phase',None)
        else:row['phase']=old_phase

    def finish_wan_video(self,folder,row,adapter,value,frame_path):
        # The Wan hop's completion path: the resident adapter
        # generates synchronously here (its pipeline is already
        # loaded; generation is one call), write_segment exports
        # <folder>/video.mp4 -- the artifact the generic finish()
        # and every downstream stage already consume -- and the
        # completion tail mirrors finish(): attach_media on success,
        # the underlying error text on the record on failure, the
        # video lock released either way.
        # Peak telemetry state (PR #89), judged in the finally:
        # peak_reset records whether the counter reset actually
        # happened, peak_baseline is the post-reset reading the
        # window must ADVANCE past to file anything, and
        # peak_signal collects the adapter's progress reports --
        # its own testimony that the pipeline ran. Kavya's review
        # of the first cut: filing every non-None read let a job
        # that died before any CUDA work file 0 (or a stale
        # baseline after a failed reset) as its 'peak'.
        peak_reset=False
        peak_baseline=None
        peak_signal=[]
        try:
            from PIL import Image
            with Image.open(frame_path) as opened:frame=opened.copy()
            call=dict(prompt=value['prompt'],image=frame,seed=value['seed'])
            for key in ('width','height','num_frames','fps','steps','guidance','negative_prompt'):
                if value.get(key) is not None:call[key]=value[key]
            # Per-job LoRA (PR #118): the queue resolver's
            # verified stamps thread into the adapter call; the
            # adapter loads the file for this generation only
            # and unloads it in its finally.
            if value.get('_lora_path'):
                call['lora_path']=value['_lora_path'];call['lora_scale']=value.get('lora_scale',1.0)
            # Heartbeat wiring (PR #88): the adapter's progress
            # hook lands in the events log under THIS job, so a
            # running Wan generation reports its stage/step as
            # it goes -- before PR #88 the branch wrote nothing
            # between 'generation started' and the terminal line,
            # and a native death inside the pipeline call left
            # ~20 minutes of silence behind a 'running' row
            # (job 258b0fbf). Cleared in the finally: the hook
            # belongs to this job, not to the resident adapter.
            workspace_id=row['settings'].get('workspace_id')
            def _progress(message):
                # The hook still lands in the events log exactly
                # as before; it ALSO records the peak telemetry's
                # work signal -- a stage/step report from the
                # adapter proves the pipeline genuinely ran.
                peak_signal.append(message)
                LOG.record('info','video','Wan generation progress: '+message,workspace_id,row['id'])
            adapter.progress=_progress
            # Peak telemetry (PR #89): the counter resets HERE --
            # after residency/load (not this job's to bill),
            # immediately before the generation call -- and is
            # read in the finally below, so the filed peak
            # covers exactly this generation window on every
            # terminal path. The reset's outcome and the
            # post-reset baseline are captured, not discarded:
            # the finally files only a measurement this window
            # provably made.
            peak_reset=_reset_peak_vram()
            if peak_reset:peak_baseline=_peak_vram_mib()
            result=adapter.generate_segment(**call)
            adapter.write_segment(result,folder)
            if not (folder/'video.mp4').is_file():raise ValueError('Wan adapter finished without producing video.mp4')
            row.update(status='completed')
            if value.get('_lora_path'):
                # The record names what rode (PR #118), like
                # the H3 route's record: id, scale, and the
                # catalog-pinned SHA the dispatch verified.
                row['lora']=value.get('lora');row['lora_scale']=float(value.get('lora_scale',1.0));row['lora_sha256']=value.get('_lora_sha256')
            # Parallel finish lane (PR #130): the Wan finish
            # hands its completed generation to the lane
            # exactly as finish() does -- the finally below
            # persists the 'finishing' record and submits;
            # the lane runs polish -> swap -> match and
            # writes the terminal record.
            row['status']='finishing'
            row['finish']={'queued_at':time.time(),'stages':{}}
        except Exception as exc:
            if getattr(adapter,'abort_event',None) is not None and adapter.abort_event.is_set():
                # The throat (PR #88): Studio.cancel() reached
                # the adapter, the step callback unwound the
                # pipeline call, and the job settles as what it
                # is -- cancelled, not failed. The flag, not the
                # exception type, is the test: a pipeline that
                # wraps the callback's raise still lands here.
                row.update(status='cancelled',message='Cancelled during Wan generation: the cooperative abort reached the pipeline at a step boundary')
            else:
                row.update(status='failed',message=str(exc))
                LOG.record_error('video','Wan video generation failed: %s'%exc,exc,row['settings'].get('workspace_id'),row['id'])
        finally:
            try:adapter.progress=None
            except Exception:pass
            # Peak telemetry (PR #89): read BEFORE the record is
            # filed below, on every terminal path -- success,
            # failure and cancel alike -- but filed only when
            # the measurement is honest: the reset succeeded AND
            # this window provably did CUDA work, shown by the
            # counter advancing past its post-reset baseline or
            # by the adapter's progress signal (the pipeline
            # ran). A failure before any CUDA work, a reading
            # that never rose past the baseline, or a failed
            # reset files NOTHING: an absent field is the truth,
            # a borrowed number is not. Never an error.
            peak_mib=_peak_vram_mib()
            if (peak_reset and peak_mib is not None
                    and (peak_signal
                         or (peak_baseline is not None
                             and peak_mib>peak_baseline))):
                row['peak_vram_mib']=peak_mib
            LOG.record('error' if row.get('status')=='failed' else 'info','video','Wan video generation '+row.get('status','stopped'),row['settings'].get('workspace_id'),row['id'],row.get('message'))
            if row.get('status')=='completed':
                from studio_media import attach_media;attach_media(row,folder)
            row['elapsed']=row.get('elapsed_base',0)+round(time.time()-row['started'])
            if row.get('status')=='finishing':row['phase']='Finishing (polish, face swap, skin match)'
            else:row.pop('phase',None)
            try:write_json(folder/'job.json',row)
            except OSError as exc:
                row['persistence_error']=str(exc);LOG.record('error','video','Could not save final video-job status',row['settings'].get('workspace_id'),row['id'],str(exc))
            finally:
                # Direct settle (PR #86): on failure the row
                # settles NOW, from this thread -- not at the
                # poll's next pass. Successes keep the poll
                # settle exactly as before (it performs their
                # media carry); failures gain a second,
                # immediate path, and whichever lands first
                # wins -- settle_terminal refuses a row no
                # longer in flight, so the two cannot fight.
                # PR #88: a cancelled row settles the same way,
                # with its own status -- the abort unwound in
                # this thread, and its settle is this thread's
                # to make.
                if row.get('status') in ('failed','cancelled'):self._settle_queue_failure(row,row['status'])
                # PR #130: a 'finishing' row's record is on
                # disk (the write above); hand it to the lane.
                if row.get('status')=='finishing':self.finish_lane.submit(folder,row)
                with self.lock:self.current=None

    def start(self, options):
        with self.lock:
            if self.current or self.image_current or self.voice.current:
                raise ValueError('A generation is already running. Wait or cancel it first.')
            if self.image_service:self.image_service.stop_for_generation()
            # Pluggable Models video last hop (PR #84): a job naming
            # a wan-diffusers catalog entry generates through the
            # queue's resident WanAdapter -- the video twin of
            # start_image's SDXL branch. Until this branch existed,
            # start() routed EVERY video job into prepare() and the
            # legacy H3 engine: the Wan pipeline the queue's
            # _ensure_model had loaded sat resident and unused, the
            # submitted images[] frame was read by nobody (prepare
            # reads only the singular image field), and the record
            # testified about the H3 default instead of an execution.
            # Any other model_id (or none) keeps the legacy path
            # below bit-for-bit.
            model_id=options.get('model_id')
            if model_id:
                from studio_models import CATALOG
                entry=CATALOG.get(model_id)
                if entry is not None and entry.get('adapter')=='wan-diffusers':
                    return self._start_wan_video(options,model_id,entry)
            identifier=options.get('_queued_id') or time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]
            folder=jobs_root()/identifier
            resuming=options.get('_resume',False);previous={}
            if resuming:
                previous=read_json(folder/'job.json');settings=previous['settings']
                command=[str(ROOT/'runtime/envs/unified/Scripts/python.exe'),'-B','-u',str(ROOT/'studio_video_resume.py'),str(folder/'checkpoint')]
            else:command,settings=prepare(options,folder)
            checkpoint=folder/'checkpoint';checkpoint.mkdir(exist_ok=True);(checkpoint/'pause.request').unlink(missing_ok=True)
            action=previous.get('action') or _queued_action(jobs_root(),options.get('_queued_id'))
            row=dict(id=identifier,action=action,status='running',checkpoint_capable=True,elapsed_base=previous.get('elapsed',0),started=time.time(),settings=settings)
            write_json(folder/'job.json',row)
            self.current=identifier
            worker_env=dict(os.environ,STUDIO_CHECKPOINT_DIR=str(checkpoint))
            if action:worker_env['STUDIO_ACTION_GUID']=action
            try:
                out=(folder/'render.log').open('a' if resuming else 'w',encoding='utf-8')
                err=(folder/'error.log').open('w',encoding='utf-8')
                self.process=subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=err,env=worker_env,creationflags=subprocess.CREATE_NO_WINDOW)
            except Exception as exc:
                row.update(status='failed',message=str(exc))
                write_json(folder/'job.json',row)
                self.current=None
                raise
            finally:
                if 'out' in locals(): out.close()
                if 'err' in locals(): err.close()
            self._start_job_thread(action,self.finish,folder,row,self.process)
            return row

    def finish(self,folder,row,process):
        code=process.wait()
        with self.lock:
            previous=read_json(folder/'job.json')
            cancelled=previous['status']=='cancelling'
            from freevideo_engine.studio_checkpoint import ready
            paused=not cancelled and (folder/'checkpoint/pause.request').exists() and ready(folder/'checkpoint',fresh=True) and not (code==0 and (folder/'video.mp4').is_file())
            row.update(status='cancelled' if cancelled else 'paused' if paused else 'completed' if code==0 and (folder/'video.mp4').is_file() else 'failed',
                       elapsed=row.get('elapsed_base',0)+round(time.time()-row['started']),exit_code=code)
            if paused:row.update(phase='Paused · GPU released',message='Saved video stage; sampling completes before pausing')
            if row['status']=='failed':
                row['message']=tail(folder/'error.log',5000) or tail(folder/'render.log',5000) or 'Engine exited without a video.'
            if row['status']=='completed' and row.get('settings',{}).get('audio_mode')=='silent':
                try:silent_video_output(folder/'video.mp4')
                except (ValueError,OSError,subprocess.TimeoutExpired) as exc:row.update(status='failed',message='Video rendered, but silent output could not be finalized: '+str(exc))
            if row['status']=='completed':
                # Parallel finish lane (PR #130): generation
                # settles its GENERATION here. The finish
                # stages (polish -> face swap -> skin match),
                # the continuation join and the media attach
                # move to the lane (Studio._run_finish), which
                # writes the terminal record when the tail is
                # done; the queue's mirror treats 'finishing'
                # as generation-settled and frees the dispatch
                # slot, so the next generation starts while
                # this job's tail drains. The stage ORDER and
                # the join discipline are unchanged -- segments
                # are polished/swapped/matched before any join,
                # and combined.mp4 is never re-processed --
                # they simply run on the lane's thread instead
                # of this one.
                row['status']='finishing'
                row['finish']={'queued_at':time.time(),'stages':{}}
                row['phase']='Finishing (polish, face swap, skin match)'
                write_json(folder/'job.json',row)
                self.current=None
                self.process=None
                self.finish_lane.submit(folder,row)
                return
            write_json(folder/'job.json',row)
            self.current=None
            self.process=None

    def cancel(self):
        with self.lock:
            if not self.current:
                return
            if not self.process or self.process.poll() is not None:
                # The Wan throat (PR #88): an in-process Wan job
                # has no subprocess -- self.process is the legacy
                # H3 worker only -- so the pre-#88 cancel returned
                # here, the queue marked the row 'cancelling',
                # and nothing could ever settle it (the same
                # unreachable-thread defect as job 258b0fbf's
                # zombie, in the cancel direction). A Wan row's
                # cancel instead reaches the resident adapter's
                # cooperative abort through the queue's
                # residency: the generation thread unwinds at
                # the next step boundary and finish_wan_video
                # settles the row 'cancelled' itself. Anything
                # that is not a resident Wan adapter's job keeps
                # the old no-op exactly (an H3 row whose worker
                # already exited, a missing record, a residency
                # that does not hold the named model).
                folder=jobs_root()/self.current
                try:row=read_json(folder/'job.json')
                except (OSError,ValueError):return
                model_id=(row.get('settings') or {}).get('model_id')
                residency=getattr(self,'swap_residency',None)
                adapter=residency.resident_adapter(model_id) if residency is not None and model_id else None
                if adapter is None or not hasattr(adapter,'request_abort'):return
                adapter.request_abort()
                row['status']='cancelling'
                write_json(folder/'job.json',row)
                return
            folder=jobs_root()/self.current
            row=read_json(folder/'job.json')
            # Only the process created by this server and its descendants are targeted.
            result=subprocess.run(['taskkill.exe','/PID',str(self.process.pid),'/T','/F'],capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
            if result.returncode and self.process.poll() is None:
                raise ValueError('Could not stop the render; check the local logs.')
            row['status']='cancelling'
            write_json(folder/'job.json',row)

# Worker threads re-enter their owning workspace, independent of request/UI selection.
for _name,_method in list(Studio.__dict__.items()):
    if callable(_method) and _name not in ('__init__','_initialize'):setattr(Studio,_name,scoped_method(_method))

class Handler(BaseHTTPRequestHandler):
    @property
    def studio(self):
        hub=getattr(self.server,'hub',None)
        if not hub:return self.server.studio
        from urllib.parse import parse_qs
        workspace=self.headers.get('X-Studio-Workspace') or parse_qs(urlparse(self.path).query).get('workspace',['free-work'])[0]
        return hub.studio(workspace)

    def handle(self):
        # Browsers routinely abandon an MP4 range when seeking or reloading.
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            pass

    def setup(self):
        super().setup()
        self.connection.settimeout(120)

    def log_message(self,*args):
        pass

    def serve_request(self):
        # tailscale serve terminates HTTPS on the MagicDNS name and proxies
        # to the local listener, adding Tailscale-User-* identity headers and
        # X-Forwarded-For with the caller's tailnet IP. Treat that path as
        # remote: same bearer token, route and workspace allowlists apply.
        # A local process could spoof these headers, but it already has full
        # local Studio access, so this grants it nothing new.
        return (REMOTE_ENABLE and not getattr(self.server,'remote',False)
            and self.client_address[0]=='127.0.0.1' and REMOTE_HOST
            and (self.headers.get('Host') or '').strip().lower()==f'{REMOTE_HOST}:{REMOTE_SERVE_PORT}'
            and bool(self.headers.get('Tailscale-User-Login')))

    def remote_request(self):
        return getattr(self.server,'remote',False) or self.serve_request()

    def remote_hosts(self):
        hosts={f'{REMOTE_BIND}:{PORT}'}
        if REMOTE_HOST:
            hosts.add(f'{REMOTE_HOST}:{PORT}')
            hosts.add(f'{REMOTE_HOST}:{REMOTE_SERVE_PORT}')
        return hosts

    def valid_host(self):
        if self.remote_request():
            # Hostnames are case-insensitive; tolerate a trailing root dot.
            host=(self.headers.get('Host') or '').strip().lower()
            suffix=f':{PORT}'
            if host.endswith('.'+suffix):host=host[:-len(suffix)-1]+suffix
            return host in self.remote_hosts()
        return self.headers.get('Host')==f'127.0.0.1:{PORT}'

    def _record_remote_failure(self,source,now):
        # Bounded: expired entries pruned, source count capped. Eviction only
        # removes non-locked entries (oldest activity first), so flooding with
        # fresh source IPs cannot evict a locked-out attacker's entry.
        with _remote_failures_lock:
            failures=[t for t in _remote_failures.get(source,[]) if now-t<REMOTE_FAILURE_WINDOW]
            if len(failures)>=REMOTE_FAILURE_LIMIT:
                _remote_failures[source]=failures;return
            if source not in _remote_failures and len(_remote_failures)>=REMOTE_FAILURE_MAX_SOURCES:
                for key in list(_remote_failures):
                    kept=[t for t in _remote_failures[key] if now-t<REMOTE_FAILURE_WINDOW]
                    if kept:_remote_failures[key]=kept
                    else:del _remote_failures[key]
                if len(_remote_failures)>=REMOTE_FAILURE_MAX_SOURCES:
                    evictable=[k for k,v in _remote_failures.items() if len(v)<REMOTE_FAILURE_LIMIT]
                    if not evictable:return
                    del _remote_failures[min(evictable,key=lambda k:max(_remote_failures[k]))]
            failures.append(now);_remote_failures[source]=failures

    def authorize_remote(self):
        # Returns 0 when authorized, else an HTTP status. Never logs the token.
        source=(self.headers.get('X-Forwarded-For','').split(',')[0].strip() if self.serve_request() else '') or self.client_address[0]
        now=time.time()
        with _remote_failures_lock:
            failures=[t for t in _remote_failures.get(source,[]) if now-t<REMOTE_FAILURE_WINDOW]
            if failures:_remote_failures[source]=failures
            else:_remote_failures.pop(source,None)
            locked=len(failures)>=REMOTE_FAILURE_LIMIT
        if locked:return 429
        network_ok=_in_tailnet(source)
        if network_ok and REMOTE_ALLOW_IPS and source not in REMOTE_ALLOW_IPS:network_ok=False
        parts=self.headers.get('Authorization','').split(None,1)
        presented=parts[1].strip() if len(parts)==2 and parts[0].lower()=='bearer' else ''
        # Compare encoded bytes: compare_digest on str raises TypeError for
        # non-ASCII input, which would surface as an unhandled 500.
        token_ok=bool(presented) and secrets.compare_digest(presented.encode('utf-8','surrogateescape'),REMOTE_TOKEN.encode('utf-8'))
        # Handler.studio selects a workspace from this header/query, so a
        # remote caller could otherwise reach ANY project. Pin remote
        # requests to REMOTE_WORKSPACES (default: free-work only).
        workspace=self.headers.get('X-Studio-Workspace') or parse_qs(urlparse(self.path).query).get('workspace',['free-work'])[0]
        origin=self.headers.get('Origin')
        origin_ok=origin is None or origin.lower() in {f'{scheme}://{h}' for h in self.remote_hosts() for scheme in ('http','https')}
        if network_ok and token_ok and self.valid_host() and origin_ok:
            if REMOTE_WORKSPACES and workspace not in REMOTE_WORKSPACES:
                LOG.record('warning','remote-auth',f'Rejected remote request from {source}: workspace not available remotely')
                return 403
            with _remote_failures_lock:_remote_failures.pop(source,None)
            return 0
        # Only bad-token failures from network-allowed sources count toward
        # lockout: non-allowlisted sources are rejected regardless and must
        # not fill the table, and a caller presenting the correct token
        # (e.g. wrong Host) must not be able to lock Nyxie's IP out.
        if network_ok and not token_ok:self._record_remote_failure(source,now)
        safe_path=re.sub(r'[^A-Za-z0-9/._~%+-]','?',urlparse(self.path).path)[:200]
        LOG.record('warning','remote-auth',f'Rejected remote request from {source} for {safe_path}')
        return 401

    def remote_route_allowed(self,method):
        path=urlparse(self.path).path
        if method=='GET':
            return path in REMOTE_GET_PATHS or path.startswith(REMOTE_GET_PREFIXES)
        return path in REMOTE_POST_PATHS

    def reject_request(self,status,message):
        # Drain only small rejected bodies so Windows sends the JSON error
        # instead of resetting the socket. Large/chunked/invalid bodies are
        # NOT drained (that would be a drain-based DoS): respond, then close.
        close=False
        try:
            length=int(self.headers.get('Content-Length','0'))
        except ValueError:
            length=-1
        if self.headers.get('Transfer-Encoding') or length<0 or length>20000:
            close=True
        elif length:
            try:
                self.connection.settimeout(5);self.rfile.read(length)
            except (OSError,TimeoutError):
                close=True
            finally:
                try:self.connection.settimeout(120)
                except OSError:close=True
        workspace='free-work' if self.remote_request() else self.headers.get('X-Studio-Workspace','free-work')
        body={'error':message,'error_id':LOG.record('error','http',message,workspace)}
        data=json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        if close:
            self.send_header('Connection','close');self.close_connection=True
        self.end_headers()
        self.wfile.write(data)


    def json(self,value,status=200):
        if status>=400 and isinstance(value,dict) and value.get('error'):
            route=urlparse(self.path).path
            component='image' if '/image/' in route else 'voice' if '/voice/' in route else 'chat' if '/chat/' in route else 'http'
            details=traceback.format_exc() if sys.exc_info()[0] else None
            value=dict(value,error_id=LOG.record('error',component,value['error'],self.headers.get('X-Studio-Workspace','free-work'),details=details))
        if status==202 and isinstance(value,dict) and value.get('id'):
            LOG.record('info','http','Creation request accepted',self.headers.get('X-Studio-Workspace','free-work'),value['id'])
        data=json.dumps(value).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.remote_request():
            denied=self.authorize_remote()
            if denied:return self.reject_request(denied,'Too many failed attempts' if denied==429 else 'Workspace not available remotely' if denied==403 else 'Unauthorized')
            if not self.remote_route_allowed('GET'):
                return self.reject_request(403,'Not available remotely')
        try:
            with workspace_scope(self.studio.directory):return self.workspace_GET()
        except (ValueError,OSError) as exc:return self.json({'error':str(exc)},400)
        except Exception:return self.json({'error':'Unexpected application error. Open Settings → Activity & logs.'},500)
    def workspace_GET(self):
        if not self.valid_host():
            return self.json({'error':'Invalid host'},403)
        path=urlparse(self.path).path
        if path in ('/studio-scene.js','/studio-scene.css','/studio-characters.js','/studio-queue.js','/studio-images.js','/studio-video-tools.js','/studio-voice.js','/studio-chat.js','/studio-settings-view.js','/studio-settings-view.css','/studio-instructions.js','/studio-chat-layout.js','/studio-chat-layout.css','/studio-work-models.js','/studio-admin.js','/studio-projects.js','/studio-tree.js','/studio-chat-cards.js','/studio-diagnostics.js','/studio-training.js','/studio-library.js','/studio-shell.js','/studio-shell.css'):
            data=(ROOT/path[1:]).read_bytes();self.send_response(200);self.send_header('Content-Type','text/css; charset=utf-8' if path.endswith('.css') else 'text/javascript; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();return self.wfile.write(data)
        if path=='/api/logs':
            return self.json(LOG.view(getattr(self.server,'hub',None).store if getattr(self.server,'hub',None) else None,parse_qs(urlparse(self.path).query).get('source',['events'])[0]))
        if path=='/api/job/status':
            kind=parse_qs(urlparse(self.path).query).get('kind',[''])[0];id=parse_qs(urlparse(self.path).query).get('id',[''])[0]
            if not re.fullmatch(r'[0-9a-f]{32}|[0-9]{8}-[0-9]{6}-[0-9a-f]{8}',id):raise ValueError('Invalid job ID')
            root={'image':image_jobs_root(),'video':jobs_root(),'voice':self.studio.voice.jobs,'training':Path(self.studio.directory)/'lora-training'}.get(kind)
            if root is None:raise ValueError('Invalid job kind')
            cached=getattr(self.studio,'image_states',{}).get(id) if kind=='image' else None
            return self.json(cached if cached and cached.get('persistence_error') else read_json(root/id/'job.json'))
        if path=='/api/characters':return self.json({'characters':list(self.server.hub.store.get(self.studio.workspace_id).get('characters',{}).values())})
        if path=='/api/tree':
            hub=self.server.hub
            return self.json(hub.tree_state())
        if path=='/api/settings/instructions':
            return self.json(self.server.hub.instructions.state(self.studio.workspace_id))
        if path=='/api/chat/runtime':
            from studio_chat import StudioChat
            return self.json(StudioChat.runtime_state())
        if path=='/api/queue':
            value=self.server.hub.queue.state();value['audits']=_active_audits();return self.json(value)
        if path=='/api/chat/state':
            hub=self.server.hub;id=self.headers.get('X-Studio-Chat')
            return self.json({'chat':hub.conversations.instance(self.studio.workspace_id,id).state() if id else {'messages':[],'busy':False},'active':hub.active()})
        if path=='/api/settings':return self.json(self.server.hub.models.info())
        if path=='/api/settings/thermal':return self.json({'thermal':self.server.hub.queue.thermal.refresh()})
        if path=='/api/training':
            hub=self.server.hub
            return self.json({'training':hub.training.status(),'queue':hub.queue.state()})
        if path=='/api/trash':
            from studio_trash import get_settings as trash_settings,list_items as trash_items
            return self.json({'trash':trash_items(DATA),'settings':trash_settings(DATA)})
        if path=='/api/library':
            # The index, rendered: this is the query surface the app,
            # remote and the Space gallery all share (PR #22).
            from studio_library import default_library,enabled as library_enabled
            if not library_enabled():return self.json({'library':{'enabled':False},'assets':[],'total':0})
            query=parse_qs(urlparse(self.path).query)
            def _one(name):
                values=query.get(name);return values[0] if values else None
            library=default_library();library.init()
            result=library.list_assets(character=_one('character'),kind=_one('kind'),
                keeper_status=_one('keeper'),dataset=_one('dataset'),state=_one('state'),
                search=_one('q'),limit=min(int(_one('limit') or 100),500),offset=int(_one('offset') or 0))
            return self.json({'library':library.info(),**result})
        if path=='/api/settings/models/optional':
            models=self.server.hub.models
            return self.json({'image_optional':models.image_optional(),'image_te':models.image_te(),'image_dit':models.image_dit(),'download':dict(models.download) if models.download else None})
        if path.startswith('/project-export/'):
            hub=getattr(self.server,'hub',None);name=path.split('/')[-1]
            from workspace_store import identifier
            identifier(Path(name).stem)
            if not hub or Path(name).suffix!='.zip' or Path(name).name!=name:raise ValueError('Invalid project export')
            return self.send_file(hub.portable.exports/name,'application/zip')
        if path.startswith('/asset/'):
            hub=getattr(self.server,'hub',None)
            if not hub:return self.json({'error':'Projects unavailable'},404)
            w=self.studio.workspace_id
            if hub.store.get(w).get('archive_reclaimed'):
                from workspace_archive import restore_assets
                restore_assets(hub.store,hub.portable.exports,w,path.split('/')[-1])
            row,file=hub.store.asset(w,path.split('/')[-1])
            import mimetypes
            return self.send_file(file,mimetypes.guess_type(str(file))[0] or 'application/octet-stream')
        if path.startswith('/training-sample/'):
            parts=path.split('/',3)
            if len(parts)<4 or not re.fullmatch(r'[0-9a-f]{32}',parts[2]):raise ValueError('Invalid training sample')
            from workspace_store import contained
            base=Path(self.studio.directory)/'lora-training'/parts[2]/'output'
            file=contained(base,base/parts[3])
            if not file.is_file():return self.json({'error':'Sample not found'},404)
            import mimetypes
            return self.send_file(file,mimetypes.guess_type(str(file))[0] or 'application/octet-stream')
        if path.startswith('/library-file/'):
            # Serves one library file by its root-relative path so the
            # app Library panel and remote callers can render thumbnails
            # and previews straight from the index (PR #23). Contained
            # under the library root; disabled library serves nothing.
            from studio_library import default_library,enabled as library_enabled
            if not library_enabled():return self.json({'error':'Studio Library is disabled'},404)
            from urllib.parse import unquote as _unquote
            from workspace_store import contained
            library=default_library()
            rel=_unquote(path[len('/library-file/'):])
            if not rel or rel.startswith(('/', '\\')) or ':' in rel.split('/')[0]:return self.json({'error':'Invalid library path'},400)
            try:file=contained(library.root,library.root/rel)
            except ValueError:return self.json({'error':'Invalid library path'},400)
            if not file.is_file():return self.json({'error':'Library file not found'},404)
            import mimetypes
            return self.send_file(file,mimetypes.guess_type(str(file))[0] or 'application/octet-stream')
        if path=='/api/health':
            # Lightweight liveness for the Electron launcher: no state
            # aggregation, cannot fail on fresh-install gaps.
            return self.json({'ok':True,'version':53})
        if path=='/api/health/deep':
            # Deep health (PR #79, audit 4.1): is the Studio whole --
            # pinned stack, venv torch flavors, catalog truth, the
            # download worker, disk. LOCAL-ONLY by construction: the
            # path is deliberately absent from REMOTE_GET_PATHS, so
            # the remote gate refuses it like /api/folder (PR #71's
            # parity tests pin the refusal). /api/health's liveness
            # contract above is untouched.
            return self.json(_deep_health(getattr(self.server,'hub',None)))
        if path=='/api/state':
            hub=getattr(self.server,'hub',None)
            extra=hub.workspace_state(self.headers.get('X-Studio-Workspace') or self.studio.workspace_id) if hub else {}
            return self.json({'jobs':self.studio.history(),'images':self.studio.images(),'image_model':self.studio.image_info(),'voices':self.studio.voice.state(),'active':self.studio.current or self.studio.image_current or self.studio.voice.current or (hub.active()['id'] if hub and hub.active() else None),'video_active':self.studio.current,'image_active':self.studio.image_current,'chat':(hub.conversations.instance(self.studio.workspace_id,self.headers.get('X-Studio-Chat')).state() if hub and self.headers.get('X-Studio-Chat') else self.studio.chat.state()),'thermal':hub.queue.thermal.state() if hub else None,'gpu_holder':self.studio.gpu_holder(),'version':53,'audits':_active_audits(),'library':_library_state(),**extra})
        if path.startswith('/audio/') or path.startswith('/audio-chain/') or path.startswith('/voice-reference/'):
            parts=path.split('/')
            try:file=self.studio.voice.file('profiles',parts[2],'reference.wav') if path.startswith('/voice-reference/') and len(parts)==3 else self.studio.voice.file('jobs',parts[2],'combined.wav' if path.startswith('/audio-chain/') else 'audio.wav') if len(parts)==3 else None
            except ValueError:return self.json({'error':'Audio not found'},404)
            if file is None:return self.json({'error':'Audio not found'},404)
            length=file.stat().st_size;start,end=0,length-1;ranged=self.headers.get('Range')
            if ranged:
                try:
                    values=ranged.removeprefix('bytes=').split('-');start=int(values[0]);end=min(int(values[1]) if values[1] else end,end)
                    if not 0<=start<=end:raise ValueError()
                except (ValueError,IndexError):
                    self.send_response(416);self.send_header('Content-Range',f'bytes */{length}');self.end_headers();return
            self.send_response(206 if ranged else 200);self.send_header('Content-Type','audio/wav');self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end-start+1))
            if ranged:self.send_header('Content-Range',f'bytes {start}-{end}/{length}')
            self.end_headers()
            with file.open('rb') as stream:
                stream.seek(start);remaining=end-start+1
                while remaining:
                    block=stream.read(min(1024*1024,remaining))
                    if not block:break
                    self.wfile.write(block);remaining-=len(block)
            return
        if path.startswith('/image/'):
            name=path[len('/image/'):]
            try:file=asset(name,'image')
            except ValueError:return self.json({'error':'Image not found'},404)
            if not file:return self.json({'error':'Image not found'},404)
            data=file.read_bytes();self.send_response(200);self.send_header('Content-Type','image/png' if file.suffix=='.png' else 'application/octet-stream');self.send_header('Content-Length',str(len(data)));self.end_headers();return self.wfile.write(data)
        if path=='/':
            # Remote callers are bearer-authenticated; never hand them the
            # local mutation token embedded for the localhost UI.
            data=(ROOT/'studio.html').read_text(encoding='utf-8').replace('__TOKEN__','' if self.remote_request() else TOKEN).encode()
            self.send_response(200)
            self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' blob:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            return self.wfile.write(data)
        if path.startswith('/video/') or path.startswith('/combined/'):
            combined=path.startswith('/combined/')
            identifier=path.split('/',2)[2]
            if not identifier or Path(identifier).name!=identifier:
                return self.json({'error':'Invalid video'},404)
            file=(jobs_root()/identifier/('combined.mp4' if combined else 'video.mp4')).resolve()
            if not file.is_relative_to(jobs_root().resolve()) or not file.is_file():
                return self.json({'error':'Video not found'},404)
            length=file.stat().st_size
            start,end=0,length-1
            ranged=self.headers.get('Range')
            if ranged:
                try:
                    spec=ranged.removeprefix('bytes=').split('-')
                    start=int(spec[0]);end=min(int(spec[1]) if spec[1] else end,end)
                    if not 0<=start<=end: raise ValueError()
                except (ValueError,IndexError):
                    self.send_response(416);self.send_header('Content-Range',f'bytes */{length}');self.end_headers();return
            self.send_response(206 if ranged else 200)
            self.send_header('Content-Type','video/mp4')
            self.send_header('Accept-Ranges','bytes')
            self.send_header('Content-Length',str(end-start+1))
            if ranged:self.send_header('Content-Range',f'bytes {start}-{end}/{length}')
            self.end_headers()
            with file.open('rb') as source:
                source.seek(start);remaining=end-start+1
                while remaining:
                    block=source.read(min(1024*1024,remaining))
                    if not block:break
                    self.wfile.write(block);remaining-=len(block)
            return
        self.json({'error':'Not found'},404)

    def send_file(self,file,mime):
        length=file.stat().st_size;start,end=0,length-1;ranged=self.headers.get('Range')
        if ranged:
            try:
                if not ranged.startswith('bytes=') or ',' in ranged:raise ValueError()
                left,right=ranged[6:].split('-',1)
                if not left:start=max(0,length-int(right))
                else:start=int(left)
                if right and left:end=min(int(right),end)
                if not 0<=start<=end:raise ValueError()
            except (ValueError,IndexError):
                self.send_response(416);self.send_header('Content-Range',f'bytes */{length}');self.end_headers();return
        self.send_response(206 if ranged else 200);self.send_header('Content-Type',mime);self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end-start+1));self.send_header('X-Content-Type-Options','nosniff')
        if ranged:self.send_header('Content-Range',f'bytes {start}-{end}/{length}')
        self.end_headers()
        with file.open('rb') as stream:
            stream.seek(start);remaining=end-start+1
            while remaining:
                chunk=stream.read(min(1024*1024,remaining))
                if not chunk:break
                self.wfile.write(chunk);remaining-=len(chunk)

    def do_POST(self):
        if self.remote_request():
            # Authorize BEFORE hub.admission()/self.studio touch workspace
            # state, so unauthenticated requests have no side effects.
            denied=self.authorize_remote()
            if denied:return self.reject_request(denied,'Too many failed attempts' if denied==429 else 'Workspace not available remotely' if denied==403 else 'Unauthorized')
            if not self.remote_route_allowed('POST'):
                return self.reject_request(403,'Not available remotely')
            if self.headers.get('Transfer-Encoding'):
                return self.reject_request(400,'Chunked request bodies are not supported remotely; send Content-Length')
            self._remote_authorized=True
        def dispatch():
            hub=getattr(self.server,'hub',None)
            if hub:
                with hub.admission(urlparse(self.path).path,self.studio.workspace_id):
                    with workspace_scope(self.studio.directory):return self.workspace_POST()
            with workspace_scope(self.studio.directory):return self.workspace_POST()
        try:
            # Engine-submit requests are action origins (PR #79):
            # one GUID per request, adopted by the queue enqueue it
            # fans out to, so the request's lines, the job record
            # and the workers all carry the same id.
            if urlparse(self.path).path in ENGINE_SUBMIT_PATHS:
                from studio_diagnostics import action_scope,new_action
                with action_scope(new_action()):return dispatch()
            return dispatch()
        except (ValueError,OSError) as exc:return self.json({'error':str(exc)},400)
        except Exception:return self.json({'error':'Unexpected application error. Open Settings → Activity & logs.'},500)
    def workspace_POST(self):
        if self.remote_request():
            # Bearer auth + route allowlist already enforced in do_POST.
            local_ok=getattr(self,'_remote_authorized',False)
        else:
            # Encoded-bytes compare: a non-ASCII header must not raise
            # TypeError out of compare_digest (unhandled 500).
            origin=self.headers.get('Origin')
            trusted=public_origin()
            origin_ok=origin==f'http://127.0.0.1:{PORT}' or (trusted is not None and origin==trusted)
            local_ok=(self.valid_host()
                and secrets.compare_digest((self.headers.get('X-Studio-Token') or '').encode('utf-8','surrogateescape'),TOKEN.encode('utf-8'))
                and origin_ok)
        if not local_ok:
            return self.reject_request(403,'Invalid local request')
        try:
            path=urlparse(self.path).path
            length=int(self.headers.get('Content-Length','0'))
            if path=='/api/library/ingest':
                # Studio Library ingest (PR #22): raw file body streamed
                # to staging, metadata in X-Library-* headers (same
                # header pattern as /api/upload). The library module
                # hashes, dedups, files into the taxonomy and indexes;
                # the response is the receipt (asset id + final path).
                from urllib.parse import unquote as _unquote
                from studio_library import default_library,enabled as library_enabled,classify as library_classify
                if not library_enabled():raise ValueError('Studio Library is disabled (STUDIO_LIBRARY=off)')
                suffix=self.headers.get('X-File-Extension','').lower()
                if suffix not in IMAGE|VIDEO|{'.wav','.mp3','.flac','.ogg','.m4a'}:raise ValueError('Unsupported media type')
                if not 0<length<=256*1024*1024:raise ValueError('Library ingest limit is 256 MiB')
                library=default_library();library.init()
                staged=library.root/'library'/'inbox'/('ingest-'+uuid.uuid4().hex+'.partial')
                try:
                    with staged.open('xb') as file:
                        remaining=length
                        while remaining:
                            block=self.rfile.read(min(1024*1024,remaining))
                            if not block:raise ValueError('Incomplete upload')
                            file.write(block);remaining-=len(block)
                    def _meta(name):
                        raw=self.headers.get(name)
                        return _unquote(raw) if raw else None
                    receipt=library.ingest_file(staged,_meta('X-Library-Name') or ('upload'+suffix),{
                        'character':_meta('X-Library-Character'),'kind':_meta('X-Library-Kind') or library_classify('file'+suffix),
                        'keeper_status':_meta('X-Library-Keeper'),'dataset':_meta('X-Library-Dataset'),
                        'caption':_meta('X-Library-Caption'),'prompt':_meta('X-Library-Prompt'),
                        'source_job_id':_meta('X-Library-Source')})
                except Exception:
                    staged.unlink(missing_ok=True)
                    raise
                return self.json(receipt)
            if path in ('/api/upload','/api/assets/upload','/api/chat/upload'):
                kind=self.headers.get('X-Media-Kind')
                suffix=self.headers.get('X-File-Extension','').lower()
                formats={'image':IMAGE,'video':VIDEO,'audio':{'.wav','.mp3','.flac','.ogg','.m4a'},'document':TEXT_FORMATS,'project':{'.zip'},'model':{'.gguf'}}
                if kind not in (formats if path in ('/api/assets/upload','/api/chat/upload') else ('image','video')) or suffix not in formats[kind]:
                    raise ValueError('Unsupported media type')
                limit=32*1024**3 if kind in ('project','model') else (32 if kind=='image' else 256)*1024*1024
                if not 0<length<=limit:
                    raise ValueError('Image limit is 32 MiB; video limit is 256 MiB')
                if path=='/api/chat/upload' and kind not in ('document','image','video'):raise ValueError('Unsupported chat attachment')
                if kind=='document' and length>(32 if suffix=='.pdf' else 2)*1024*1024:raise ValueError('PDF limit is 32 MiB; text attachment limit is 2 MiB')
                identifier=uuid.uuid4().hex+suffix
                final_target=uploads_root()/identifier
                target=uploads_root()/(identifier+'.partial')
                try:
                    with target.open('xb') as file:
                        remaining=length
                        while remaining:
                            block=self.rfile.read(min(1024*1024,remaining))
                            if not block:raise ValueError('Incomplete upload')
                            file.write(block);remaining-=len(block)
                except Exception:
                    target.unlink(missing_ok=True)
                    raise
                if path in ('/api/assets/upload','/api/chat/upload'):
                    try:
                        if kind=='image':
                            from PIL import Image
                            with Image.open(target) as img:img.verify()
                        elif kind=='document':
                            if suffix=='.pdf':__import__('studio_pdf').process_pdf(target,validate=True)
                            else:__import__('studio_attachments').decode_text(target.read_bytes())
                        elif kind not in ('project','model'):
                            probe=subprocess.run([str(FFMPEG),'-hide_banner','-i',str(target)],capture_output=True,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
                            if b'Stream #' not in probe.stderr:raise ValueError('File is not valid playable media')
                    except Exception as exc:
                        target.unlink(missing_ok=True);raise ValueError(str(exc) if kind=='document' else 'Invalid uploaded asset')
                os.replace(target,final_target)
                if path=='/api/chat/upload':
                    hub=self.server.hub
                    row=hub.store.import_file(self.studio.workspace_id,final_target,name=__import__('urllib.parse',fromlist=['unquote']).unquote(self.headers.get('X-Attachment-Name',identifier)))
                    final_target.unlink(missing_ok=True)
                    return self.json({'asset':row['id'],'name':row['name'],'kind':row['kind']})
                return self.json({'id':identifier})
            if length>(128*1024 if path=='/api/settings/instructions' else 20000):raise ValueError('Request too large')
            value=json.loads(self.rfile.read(length) or b'{}')
            if not isinstance(value,dict):raise ValueError('Request must be a JSON object')
            request_hub=getattr(self.server,'hub',None)
            if request_hub:
                request_hub.store.pins=request_hub.queue.protected_owners()|{owner for owner,instance in request_hub.instances.items() if instance.current or instance.image_current or instance.voice.current or instance.chat.busy or request_hub.conversations.busy(owner)}
                document=request_hub.store.get(self.studio.workspace_id)
                if document.get('archived') and path not in ('/api/workspace/update','/api/workspace/export','/api/workspace/portable-plan','/api/workspace/reclaim','/api/logs/client','/api/settings/instructions'):raise ValueError('Restore the archived project before making changes')
            hub=getattr(self.server,'hub',None)
            if path=='/api/logs/client':
                message=value.get('message');details=value.get('details','')
                if not isinstance(message,str) or len(message)>4000 or not isinstance(details,str) or len(details)>12000:raise ValueError('Invalid diagnostic event')
                return self.json({'id':LOG.record('error','ui',message,self.headers.get('X-Studio-Workspace','free-work'),details=details)})
            if hub and path=='/api/queue/action':return self.json(hub.queue.action(value))
            if path=='/api/voice/plan':
                from sound_script import parse_script
                text=value.get('text','')
                if not isinstance(text,str) or len(text)>12000:raise ValueError('Script limit: 12,000 characters')
                return self.json({'plan':parse_script(text)})
            if hub and path=='/api/settings/instructions':return self.json(hub.instructions.save(self.studio.workspace_id,value.get('scope'),value))
            if hub and path=='/api/chat/preload':
                from studio_chat import StudioChat
                with hub.gate:
                    if StudioChat._warming:return self.json(StudioChat.runtime_state())
                    if hub.reserved or hub.busy():return self.json(dict(status='deferred',message='Waiting for active Studio work to finish'))
                    mode=value.get('mode')
                    if mode is None:
                        try:mode=json.loads((DATA/'chat-runtime/settings.json').read_text(encoding='utf-8')).get('mode','cpu')
                        except (OSError,ValueError):mode='cpu'
                    def prepare():
                        for instance in list(hub.instances.values()):
                            if instance.image_service:instance.image_service.stop_for_generation()
                    return self.json(self.studio.chat.preload(mode,hub.models.selected('writing'),prepare),202)
            if hub and path=='/api/settings/models/plan':return self.json(hub.models.plan(value.get('id')))
            if hub and path=='/api/settings/models/select':
                from studio_models import CATALOG
                if CATALOG.get(value.get('id'),{}).get('engine') in ('writing','vision'):self.studio.chat.stop()
                result=hub.models.select(value.get('id'));return self.json(result)
            if hub and path=='/api/settings/models/download':
                plan=hub.models.plan(value.get('id'));return self.json(hub.models.install(plan),202)
            if hub and path=='/api/settings/models/import':
                name=value.get('upload')
                if not isinstance(name,str) or Path(name).name!=name or Path(name).suffix!='.gguf':raise ValueError('Choose an uploaded official GGUF')
                return self.json(hub.models.install(hub.models.plan(value.get('id')),source=uploads_root()/name,cleanup_source=True,workspace=self.studio.workspace_id),202)
            if hub and path=='/api/settings/models/remove':return self.json(hub.models.remove(value.get('id')))
            if hub and path=='/api/settings/models/clear-partial':return self.json(hub.models.clear_partial())
            if hub and path=='/api/settings/models/cancel':return self.json(hub.models.cancel_download())
            # Model manager: optional image-pack components + encoder toggle.
            # Remote by Eli's opt-in (2026-12-19); ids/mode are validated
            # against the catalog in download_optional()/set_image_te(),
            # downloads are SHA256-pinned, and the remote response omits
            # the full settings payload with its local storage paths.
            # Every other /api/settings/* admin route stays local-only.
            if hub and path=='/api/settings/models/optional-download':return self.json(hub.models.download_optional(value.get('id')),202)
            if hub and path=='/api/settings/image-te':
                info=hub.models.set_image_te(value.get('mode'))
                return self.json(info)
            if hub and path=='/api/settings/image-dit':
                info=hub.models.set_image_dit(value.get('mode'))
                return self.json(info)
            if hub and path=='/api/settings/thermal':
                return self.json({'thermal':hub.queue.thermal.update_settings(value)})
            if path.startswith('/api/library/'):
                # All library operations go through the index (PR #22);
                # the app button, this remote API and the Space call the
                # identical studio_library functions.
                from studio_library import default_library,enabled as library_enabled
                if not library_enabled():raise ValueError('Studio Library is disabled (STUDIO_LIBRARY=off)')
                library=default_library();library.init()
                if path=='/api/library/rescan':
                    # Reconcile the workspaces tree too: job outputs were
                    # indexed in place under the data root, and a
                    # library-only walk can never heal their locations
                    # after a tree move (the 2026-12-22 missing-asset
                    # rot). Guarded: a config failure must not break
                    # the library rescan itself.
                    scan_roots=[]
                    try:
                        from studio_config import paths as _config_paths
                        _workspaces=_config_paths().workspaces_root
                        if _workspaces and Path(_workspaces).is_dir():scan_roots.append(str(_workspaces))
                    except Exception:scan_roots=[]
                    return self.json({'rescan':library.rescan(value.get('folder') or None,value.get('mode') or 'index',value.get('character'),scan_roots=scan_roots)})
                asset_id=value.get('id')
                if not isinstance(asset_id,int):raise ValueError('Library asset id is required')
                if path=='/api/library/update':return self.json({'asset':library.update_asset(asset_id,value)})
                if path=='/api/library/move':return self.json({'asset':library.move_asset(asset_id,value.get('character'),value.get('name'))})
                if path=='/api/library/trash':return self.json({'asset':library.trash_asset(asset_id)})
                if path=='/api/library/restore':return self.json({'asset':library.restore_asset(asset_id)})
                if path=='/api/library/purge':return self.json(library.purge_asset(asset_id))
                return self.json({'error':'Not found'},404)
            if path=='/api/trash/restore':
                from studio_trash import restore_item
                return self.json(restore_item(DATA,value.get('id')))
            if path=='/api/trash/purge':
                from studio_trash import purge_all,purge_item
                return self.json(purge_all(DATA) if value.get('all') else purge_item(DATA,value.get('id')))
            if path=='/api/trash/settings':
                from studio_trash import update_settings as update_trash_settings
                return self.json({'settings':update_trash_settings(DATA,value)})
            if hub and path=='/api/training/start':
                return self.json(hub.queue.enqueue(self.studio.workspace_id,'training',value),202)
            if hub and path=='/api/training/install':
                from studio_training import install_toolkit
                return self.json({'toolkit':install_toolkit(hub.training.root)})
            if hub and path=='/api/training/promote':
                from studio_training import promote
                return self.json({'lora':promote(hub.training.root,value.get('checkpoint',''),value.get('name'),value.get('arch'))})
            if hub and path in ('/api/generate','/api/image/generate','/api/voice/start','/api/chat/send'):
                engine={'/api/generate':'video','/api/image/generate':'image','/api/voice/start':'voice','/api/chat/send':'chat'}[path]
                value=hub.capture(self.studio.workspace_id,engine,value)
                if engine!='chat':return self.json(hub.queue.enqueue(self.studio.workspace_id,engine,value),202)
            if hub and path=='/api/jobs/hide':
                from workspace_store import identifier,atomic
                if self.studio.workspace_id in hub.queue.owners():raise ValueError('Remove pending jobs from Job queue first')
                if hub.active() and hub.active()['workspace']==self.studio.workspace_id:raise ValueError('Wait for the project job')
                sub={'videos':'jobs','images':'image-jobs','audio':'voices/jobs'}.get(value.get('kind'))
                if not sub:raise ValueError('Invalid job kind')
                job_id=value.get('id')
                if not isinstance(job_id,str) or not re.fullmatch(r'[0-9a-f]{32}|[0-9]{8}-[0-9]{6}-[0-9a-f]{8}',job_id):raise ValueError('Invalid job ID')
                file=hub.store.folder(self.studio.workspace_id)/sub/job_id/'job.json'
                row=read_json(file)
                if row.get('status') in ('running','cancelling','pausing','paused','queued'):raise ValueError('Cancel the active or paused job before hiding it')
                row['hidden']=True;atomic(file,row);return self.json({'ok':True})
            if hub and path=='/api/chats/action':return self.json(hub.conversations.action(self.studio.workspace_id,value))
            if hub and path=='/api/workspace/reclaim':
                from workspace_archive import reclaim
                return self.json(reclaim(hub.store,hub.portable.exports,self.studio.workspace_id))
            if hub and path=='/api/workspace/archive':
                w=self.studio.workspace_id
                if hub.conversations.busy(w) or hub.active() and hub.active()['workspace']==w:raise ValueError('Wait for active project jobs')
                hub.conversations.rows(w)
                output=hub.portable.export(w,chat=True)
                from workspace_store import digest
                result=hub.store.update(w,{'archived':True})
                result['archive_file']=output['file'];result['archive_sha256']=digest(hub.portable.exports/output['file']);hub.store.save(result)
                return self.json(result)
            if hub and path=='/api/workspace/preview':return self.json(hub.capture(self.studio.workspace_id,value.get('engine'),value.get('settings',{})))
            if hub and path.startswith('/api/workspace'):
                w=self.studio.workspace_id;store=hub.store
                store.pins=hub.queue.protected_owners()|{owner for owner,instance in hub.instances.items() if instance.current or instance.image_current or instance.voice.current or instance.chat.busy or hub.conversations.busy(owner)}
                if hub.models.download and hub.models.download.get('state')=='downloading' and hub.models.download.get('workspace'):store.pins.add(hub.models.download['workspace'])
                if path=='/api/workspace/portable-plan':return self.json(hub.portable.estimate(w,value.get('snapshot')))
                if path=='/api/workspace/snapshot':return self.json(store.snapshot(w,value.get('name'),include_chat=bool(value.get('chat'))))
                if path=='/api/workspace/snapshot/delete':store.remove_snapshot(w,value.get('id'));return self.json({'ok':True})
                if path=='/api/workspace/branch':hub.conversations.rows(w);return self.json(hub.portable.branch(w,value.get('name'),value.get('snapshot'),bool(value.get('chat'))))
                if path=='/api/workspace/export' and store.get(w).get('archived') and store.get(w).get('archive_file'):return self.json({'file':store.get(w)['archive_file']})
                if path=='/api/workspace/export':hub.conversations.rows(w);return self.json(hub.portable.export(w,value.get('snapshot'),bool(value.get('chat'))))
                if path=='/api/workspaces/import':
                    name=value.get('upload')
                    if not isinstance(name,str) or Path(name).name!=name or Path(name).suffix!='.zip':raise ValueError('Choose an uploaded project ZIP')
                    try:result=hub.portable.import_zip(uploads_root()/name,value.get('name'))
                    except Exception as exc:raise ValueError('Project import failed: '+str(exc))
                    (uploads_root()/name).unlink(missing_ok=True);return self.json(result)
                if path=='/api/workspaces/purge':store.purge_workspace(value.get('id'));hub.instances.pop(value['id'],None);return self.json({'ok':True})
                if path=='/api/workspaces/restore':return self.json(store.update(value.get('id'),{'deleted':False}))
                if path=='/api/workspaces/create':return self.json(store.create(value.get('name')),201)
                if path=='/api/workspace/update':
                    if value.get('archived') is False and store.get(w).get('archive_reclaimed'):
                        from workspace_archive import restore_assets
                        restore_assets(store,hub.portable.exports,w)
                    return self.json(store.update(w,value))
                if path=='/api/workspace/context':
                    if value.get('voice'):self.studio.voice.file('profiles',value['voice'],'profile.json')
                    return self.json(store.context(w,value))
            if hub and path=='/api/operations/cancel':
                result=hub.store.cancel_operation(value.get('id'),self.studio.workspace_id)
                operation=json.loads((hub.store.root/'operations'/(value['id']+'.json')).read_text(encoding='utf-8'))
                if operation.get('kind')=='portable' and value['id'] not in hub.store.active_operations:hub.portable.abort(value['id'])
                return self.json(result)
            if hub and path=='/api/operations/recover':hub.store.recover();hub.portable.recover();return self.json({'ok':True})
            if hub and path=='/api/assets/plan':return self.json(hub.store.transfer_plan(self.studio.workspace_id,value.get('id'),value.get('include',True)))
            if hub and path=='/api/assets/action':return self.json(hub.mutate_asset(self.studio.workspace_id,value))
            if hub and path=='/api/assets/import':
                w=self.studio.workspace_id;name=value.get('upload')
                if not isinstance(name,str) or Path(name).name!=name:raise ValueError('Invalid upload')
                items=hub.publish(w);row=next((a for a in items if a['metadata'].get('legacy_name')==name),None)
                if not row:raise ValueError('Uploaded asset not found')
                return self.json(hub.store.edit_asset(w,row['id'],{'name':value.get('name',name)}))
            if path=='/api/delete' and hub:
                w=self.studio.workspace_id;hub.publish(w)
                engine='video' if value.get('kind')=='video' else 'voice'
                matches=[a for a in hub.store.assets(w) if a['metadata'].get('job')==value.get('id') and a['metadata'].get('engine')==engine]
                if not matches:
                    base=jobs_root() if engine=='video' else self.studio.voice.jobs
                    record=read_json(base/value['id']/'job.json');id=record.get('settings',{}).get('imported_asset')
                    if id:matches=[hub.store.asset(w,id)[0]]
                if not matches:raise ValueError('No active outputs found for this job')
                for item in matches:hub.mutate_asset(w,{'action':'trash','id':item['id']})
                jobfile=(jobs_root() if engine=='video' else self.studio.voice.jobs)/value['id']/'job.json'
                row=read_json(jobfile);row['hidden']=True;write_json(jobfile,row)
                return self.json({'ok':True,'trashed':True,'trashed_count':len(matches)})
            if path=='/api/delete':
                with self.studio.lock:
                    st=self.studio
                    if st.current or st.image_current or st.voice.current:raise ValueError('Wait for the active media job before deleting files.')
                    from studio_admin import delete_job
                    kind=value.get('kind')
                    if kind not in ('video','audio'):raise ValueError('Choose video or audio')
                    with st.voice.lock:
                        return self.json(delete_job(jobs_root() if kind=='video' else st.voice.jobs,value.get('id'),trash_root=DATA))
            if path=='/api/chat/send':
                with self.studio.lock:
                    st=self.studio
                    if st.current or st.image_current or st.voice.current:raise ValueError('Wait for media generation to finish before chatting.')
                    if st.image_service:st.image_service.stop_for_generation()
                    if value.get('attachments'):
                        from studio_attachments import prepare
                        rows,notes,visual=prepare(hub,st.workspace_id,value['attachments'],value.get('text',''))
                        value.update(attachment_rows=rows,attachment_notes=notes,visual=visual)
                        if visual:
                            if 'vision' not in hub.models.state['selected']:raise ValueError('Install and select a local vision model in Settings before analyzing pictures or videos')
                            value['vision_model']=hub.models.selected('vision')
                    return self.json((hub.conversations.instance(st.workspace_id,self.headers.get('X-Studio-Chat')) if hub and self.headers.get('X-Studio-Chat') else st.chat).reply(value,st.voice.state().get('profiles',[])))
            if path=='/api/chat/stop':
                return self.json((hub.conversations.instance(self.studio.workspace_id,self.headers.get('X-Studio-Chat')) if self.headers.get('X-Studio-Chat') else self.studio.chat).cancel_reply(value.get('request_id')))
            if path=='/api/chat/unload':self.studio.chat.stop();return self.json({'ok':True})
            if path=='/api/chat/clear':(hub.conversations.instance(self.studio.workspace_id,self.headers.get('X-Studio-Chat')) if hub and self.headers.get('X-Studio-Chat') else self.studio.chat).clear();return self.json({'ok':True})
            if path in ('/api/generate','/api/image/generate','/api/voice/start'):
                self.studio.chat.stop()
            if path=='/api/voice/join':
                with self.studio.lock:return self.json(self.studio.voice.join(value),202)
            if path=='/api/voice/start':
                with self.studio.lock:return self.json(self.studio.voice.start(value),202)
            if hub and path=='/api/characters/action':
                from studio_characters import action
                return self.json(action(hub,self.studio.workspace_id,value))
            if hub and path=='/api/voices/action' and value.get('action') in ('copy','move'):
                from studio_voice_transfer import transfer
                return self.json(transfer(hub,self.studio.workspace_id,value))
            if hub and path=='/api/voices/action':
                w=self.studio.workspace_id
                with hub.gate,hub.store.lock:
                    if w in hub.queue.protected_owners() or hub.active() and hub.active()['workspace']==w or hub.conversations.busy(w) or w in hub.store.operation_pins:raise ValueError('Wait for active project work before changing saved voices')
                    doc=hub.store.get(w);result=self.studio.voice.profile_action(value,doc)
                    if value.get('action')=='trash' and doc['context'].get('voice')==value.get('id'):
                        doc['context']['voice']=None;doc['context']['revision']+=1;hub.store.save(doc)
                    return self.json(result)
            if path=='/api/voice/save':return self.json(self.studio.voice.save_profile(value.get('id'),value.get('name'),value.get('scope','workspace')))
            if path=='/api/voice/import':return self.json(self.studio.voice.import_profile(asset_audio(value.get('upload')),value.get('name'),value.get('reference_text'),value.get('description') or ''))
            if path=='/api/voice/cancel':self.studio.voice.cancel();return self.json({'ok':True})
            if path=='/api/generate':return self.json(self.studio.start(value),202)
            if path=='/api/frame':return self.json(self.studio.export_frame(value.get('id')))
            if path=='/api/jobs/face-swap':return self.json(self.studio.face_swap_job(value.get('id')),202)
            if path=='/api/jobs/skin-match':return self.json(self.studio.skin_match_job(value.get('id')),202)
            if path=='/api/join':
                # Seam bridging (PR #127) submits its bridge
                # jobs straight to the hub's queue -- the
                # retry precedent -- not through capture:
                # capture would mint reference guidance from
                # the inherited prompt, and guidance+keyframes
                # is a refused mix. Without a hub the join
                # refuses bridging by name in attach().
                hub=getattr(self.server,'hub',None)
                submitter=None
                if hub is not None and value.get('bridge_seams'):
                    workspace_id=self.studio.workspace_id
                    submitter=lambda options,hub=hub,w=workspace_id:hub.queue.enqueue(w,'video',options)
                return self.json(self.studio.attach(value,bridge_submitter=submitter),202)
            if path=='/api/image/generate':return self.json(self.studio.start_image(value),202)
            if path=='/api/image/cancel':self.studio.cancel_image();return self.json({'ok':True})
            if path=='/api/cancel':self.studio.cancel();return self.json({'ok':True})
            if path=='/api/folder':os.startfile(str(jobs_root()));return self.json({'ok':True})
            return self.json({'error':'Not found'},404)
        except (ValueError,TypeError,OSError,subprocess.TimeoutExpired) as exc:
            self.json({'error':str(exc)},400)

if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',PORT),Handler)
    server.remote=False
    from studio_workspaces import StudioHub
    server.hub=StudioHub(root=WORKSPACES)  # was implicit <app>/media-workspaces
    server.studio=server.hub.studio('free-work')
    # Studio Library (PR #22): deployment sets up its SQLite here —
    # created/migrated by the backend at startup, never a manual step.
    # Guarded: a library failure must not stop the Studio starting.
    try:
        from studio_library import init_default
        _library_info=init_default()
        if _library_info:print(f"Studio Library: {_library_info['db']} ({_library_info['assets']} assets)",flush=True)
    except Exception as _library_exc:
        LOG.record_error('library',f'Studio Library init failed: {_library_exc}',_library_exc)
    # Pinned-API startup self-test (PR #79, audit 4.3): the PR #72
    # surface check, run once at boot. A wrong-library import in an
    # adapter becomes a boot-time diagnosis in the log instead of a
    # mid-job SwapError at 2 AM. Guarded: the check must never stop
    # the Studio starting.
    try:
        from studio_model_swap import pinned_api_problems
        _api_problems=pinned_api_problems()
        if _api_problems:
            LOG.record('error','startup','Pinned API surface check failed: '+'; '.join(_api_problems))
            print('PINNED API SURFACE CHECK FAILED: '+'; '.join(_api_problems),file=sys.stderr,flush=True)
        else:
            LOG.record('info','startup','Pinned API surface check passed (adapter imports match the recorded pinned surface)')
    except Exception as _api_exc:
        LOG.record_error('startup','Pinned API surface check could not run',_api_exc)
    server.hub.queue.start()
    if REMOTE_CONFIG_ERROR:
        # Misconfiguration: fail closed for remote only, local Studio runs.
        print(f'REMOTE ACCESS DISABLED (misconfiguration): {REMOTE_CONFIG_ERROR}',file=sys.stderr,flush=True)
        LOG.record('error','remote-auth',f'Remote access disabled, misconfiguration: {REMOTE_CONFIG_ERROR}')
        if REMOTE_STRICT:raise RuntimeError(f'STUDIO_REMOTE_STRICT: {REMOTE_CONFIG_ERROR}')
    elif REMOTE_ENABLE:
        try:
            remote=ThreadingHTTPServer((REMOTE_BIND,PORT),Handler)
        except OSError as exc:
            # e.g. Tailscale down at startup: remote off, local Studio runs.
            print(f'REMOTE ACCESS DISABLED (bind failed on {REMOTE_BIND}:{PORT}, is Tailscale up?): {exc}',file=sys.stderr,flush=True)
            LOG.record_error('remote-auth',f'Remote listener bind failed on {REMOTE_BIND}:{PORT}: {exc}',exc)
            if REMOTE_STRICT:raise
        else:
            remote.remote=True
            remote.hub=server.hub
            remote.studio=server.studio
            threading.Thread(target=remote.serve_forever,daemon=True,name='studio-remote').start()
            print(f'FreeVideo Studio remote (Tailscale only): http://{REMOTE_BIND}:{PORT}',flush=True)
    print(f'FreeVideo Studio: http://127.0.0.1:{PORT}',flush=True)
    server.serve_forever()
