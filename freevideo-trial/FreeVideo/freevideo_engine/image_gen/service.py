"""One image job at a time, with a leased worker retained until idle or video work."""
import atexit
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import queue
import secrets
import subprocess
import threading
import time
import uuid

from . import image_pack

BODY_LIMIT = 64 * 1024
CANCEL_GRACE = 5.
MAX_IMAGES = 4
ERRORS = {'no_memory', 'cancelled', 'generation_failed', 'invalid_request', 'busy'}
LEASE_WAIT_SECONDS = 90.
INFER_DEADLINE_SECONDS = 600.
# PR-2 death recovery: after a worker death, the next admission
# waits for the card to actually free before its preflight verdict
# stands -- the 2026-12-28 follow-on jobs died at +10s/+29s on a
# preflight that read memory the just-killed worker had not yet
# released. The bound is generous against driver teardown of a
# full card (observed holds were tens of seconds) and finite, so
# a genuinely occupied card still fails no_memory -- truthfully,
# after the wait, with PR-1's holder naming saying who holds it.
RECOVERY_WAIT_SECONDS = 120.
RECOVERY_POLL_SECONDS = 2.
# The worker module's exact command-line token, as minted by
# processes.module_command in spawn() below: the startup reap
# matches this token exactly, and nothing else (PR-2).
WORKER_MODULE = 'freevideo_engine.image_gen.worker'
# The stderr tail retained per worker for the failure record. 16 KiB of
# text holds the business end of several full Python tracebacks, while
# job.json is polled through /api/state and must stay small. Only the
# FRONT is ever trimmed (at a line boundary): the end of stderr -- the
# final exception line -- is never cut.
STDERR_TAIL_CHARS = 16 * 1024


class _InferTimeout(TimeoutError):
    """The infer deadline expired -- NOT a worker death (PR-1).

    The deadline previously raised a bare TimeoutError('worker_exit'),
    so a job the supervisor killed at 600 s filed the same record as
    a worker that had genuinely crashed: no error_detail, and the
    live progress the worker had been reporting (stage/fraction,
    visible in the service state moments earlier) was discarded when
    the failed state overwrote it. This exception carries the last
    progress the worker reported, so work() can file the failure
    under its own name (worker_timeout) with the evidence attached.
    """

    def __init__(self, stage, fraction):
        super().__init__('worker_timeout')
        self.stage = stage
        self.fraction = fraction


def _orphan_worker_pids(candidates, own_pids):
    """Which candidate pids are orphaned Studio image workers (PR-2).

    ``candidates`` is an iterable of (pid, cmdline tokens). A pid
    qualifies only when the worker module appears as an EXACT
    command-line token -- the shape processes.module_command mints
    in spawn() -- and the pid is not one of ours. Near-misses do
    not qualify: a different module whose name merely extends ours,
    the module's file path as an argument, an editor with the file
    open. The reap's boundary is this function, and it is pinned
    with decoys: a process that merely resembles a worker is
    Eli's own business and survives.
    """
    return [pid for pid, tokens in candidates
            if pid not in own_pids and WORKER_MODULE in (tokens or ())]


def _blocking_failure(error):
    """Name a BlockingIOError from the image worker thread honestly.

    The worker raises BlockingIOError('busy_video') deliberately when a
    video generation owns the machine. The runtime lease raises the
    same exception type with its own message ('Another process holds
    the installation lease') when a straggler -- the installer that
    just updated the app, a worker orphaned by a backend restart --
    still holds it. Mapping both to busy_video sent the first image
    job after a deploy/restart to a false 'a video is being generated'
    refusal (2026-12-22, twice; no video job existed either time).
    """
    return 'busy_video' if error.args[:1] == ('busy_video',) else 'lease_held'


@contextmanager
def _runtime_lease(root, wait_seconds=LEASE_WAIT_SECONDS):
    """The installation lease for the image worker, with a bounded wait.

    The lease take is non-blocking; in the first minute or so after a
    backend (re)start the previous life's stragglers can still hold
    it, and a hard refusal killed the job for a condition that clears
    on its own (~90 s both times it was seen live). Poll until the
    deadline; a lease still held then raises the BlockingIOError
    unchanged, to be named by _blocking_failure. Only the take is
    retried -- a refusal raised by the leased body (the deliberate
    busy_video check inside it) propagates at once.
    """
    from ..locking import runtime_lock
    deadline = time.monotonic() + wait_seconds
    while True:
        lease = runtime_lock(Path(root) / 'engine.lock', inherit=False)
        try:
            descriptor = lease.__enter__()
            break
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(1.)
    try:
        yield descriptor
    finally:
        lease.__exit__(None, None, None)


def _stderr_tail_of(session):
    """The session's captured stderr tail, or '' when it keeps none."""
    tail = getattr(session, 'stderr_tail', None)
    return tail() if callable(tail) else ''


class Worker:
    """One reader owns each pipe; stderr is drained, its tail retained.

    The drain never stops -- a worker writing more than a pipe buffer
    of diagnostics must never block on it -- but the last
    STDERR_TAIL_CHARS characters are kept. When a worker dies, hangs
    or is killed, that tail is the only evidence of where it stopped:
    the 2026-12-24 dual-backend incident's three worker_exit failures
    were unprovable because the drain discarded exactly this. The
    Service puts the tail on the failed job's record
    (worker_stderr_tail); the success path never reads it.
    """
    def __init__(self, process):
        self.process = process
        self.rows = queue.Queue()
        self.writer_mutex = threading.Lock()
        self._stderr_lock = threading.Lock()
        self._stderr_tail = ''
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.error_reader = threading.Thread(target=self.read_errors, daemon=True)
        self.reader.start()
        self.error_reader.start()

    def read(self):
        try:
            for line in self.process.stdout:
                if len(line) > 128 * 1024:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    self.rows.put(row)
        finally:
            self.rows.put(None)

    def read_errors(self):
        for chunk in iter(lambda: self.process.stderr.read(1024), ''):
            with self._stderr_lock:
                tail = self._stderr_tail + chunk
                if len(tail) > STDERR_TAIL_CHARS:
                    tail = tail[-STDERR_TAIL_CHARS:]
                    # Never start mid-line when a line boundary exists
                    # inside the budget: cut through the first newline.
                    # A single line longer than the budget keeps its
                    # last STDERR_TAIL_CHARS characters (no newline to
                    # cut at) -- the budget holds either way, and the
                    # END of the stream is never trimmed.
                    newline = tail.find('\n')
                    if newline >= 0:
                        tail = tail[newline + 1:]
                self._stderr_tail = tail

    def stderr_tail(self):
        with self._stderr_lock:
            return self._stderr_tail

    def send(self, **row):
        with self.writer_mutex:
            self.process.stdin.write(json.dumps(row, ensure_ascii=True) + '\n')
            self.process.stdin.flush()

    def close(self):
        self.reader.join(timeout=5)
        self.error_reader.join(timeout=5)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if not stream.closed:
                stream.close()


class Service:
    def __init__(self, installation, input_directory, *, video_busy=None, idle_seconds=180.):
        self.installation = installation
        self.input_directory = input_directory
        self.video_busy = video_busy or self._video_busy
        self.idle_seconds = idle_seconds
        self.mutex = threading.RLock()
        self.stop = threading.Event()
        self.session_stop = threading.Event()
        self.requests = queue.Queue()
        self.thread = None
        self.process = None
        self.worker = None
        self.key = None
        self.state = {}
        self._infer_progress = None
        self._session_died = False
        self._dead_process = None
        self._startup_reap_done = False
        self._busy = False
        self.closed = False
        self.yielding = False
        atexit.register(self.close)

    @staticmethod
    def _video_busy():
        from ..resident_process import OWNER
        return OWNER.active

    def busy(self):
        return self._busy

    def info(self):
        _, machine = self.installation()
        spec = image_pack.catalog()
        return dict(ready=image_pack.ready(machine['model_root']), model=spec['repo'],
                    bytes=sum(row['bytes'] for row in spec['groups']['image']), busy=self.busy(),
                    max_images=MAX_IMAGES)

    def request(self, value):
        if not isinstance(value, dict):
            raise ValueError('invalid_request')
        prompt = value.get('prompt')
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
            raise ValueError('invalid_prompt')
        dimensions = [value.get(name) for name in ('width', 'height')]
        if any(type(size) is not int or not 256 <= size <= 2048 for size in dimensions):
            raise ValueError('invalid_dimensions')
        seed = value.get('seed')
        if seed is not None and (type(seed) is not int or not -2**63 <= seed < 2**64):
            raise ValueError('invalid_seed')
        images = value.get('images', [])
        if not isinstance(images, list):
            raise ValueError('invalid_media')
        if len(images) > MAX_IMAGES:
            raise ValueError('too_many_images')
        directory = Path(self.input_directory()).resolve()
        paths = []
        for name in images:
            # A file in the input directory, or one of our own results as freevideo-image/<name>.
            folder, _, leaf = name.rpartition('/') if isinstance(name, str) else ('', '', '')
            if (not isinstance(name, str) or not leaf or leaf in ('.', '..')
                    or folder not in ('', 'freevideo-image')
                    or any(char in name for char in ('\\', ':', '\0'))):
                raise ValueError('invalid_media')
            parent = directory / folder if folder else directory
            path = parent / leaf
            if (parent.is_symlink() or path.is_symlink() or parent.resolve() != parent
                    or path.resolve().parent != parent or not path.is_file()):
                raise ValueError('invalid_media')
            paths.append(str(path))
        loras = value.get('loras', [])
        if not isinstance(loras, list) or len(loras) > 4:
            raise ValueError('invalid_lora')
        catalog = {row['id']: row for row in image_pack.catalog()['groups'].get('optional', [])
                   if row.get('component') == 'lora'}
        resolved, seen = [], set()
        for entry in loras:
            if not isinstance(entry, dict) or entry.get('id') not in catalog or entry['id'] in seen:
                raise ValueError('invalid_lora')
            seen.add(entry['id'])
            strength = entry.get('strength', catalog[entry['id']].get('default_strength', 1.0))
            if type(strength) not in (int, float) or not 0 < strength <= 2:
                raise ValueError('invalid_lora')
            resolved.append(dict(id=entry['id'], strength=float(strength),
                                 file=catalog[entry['id']]['file']))
        # A Studio-trained LoRA (AiMediaStudio PR #81) enters through
        # the internal '_trained_lora' key, which only the Studio's
        # start_image builds -- from the pair its queue resolved and
        # SHA-verified against the training catalog at dispatch. It
        # is NOT a pack citizen: a payload naming a trained id in
        # 'loras' fails the catalog check above like any unknown id,
        # and nothing in a job payload can mint this key, so the raw
        # path it carries is never payload-forgeable. Shape and
        # strength are validated to the same contract as a pack
        # entry; the resolved form rides its own key, so the worker
        # resolves it against the file itself, never the pack
        # directory. The catalog-pinned SHA is the queue's check of
        # record (dispatch-time, like the SDXL route); it is not
        # re-hashed here.
        trained = value.get('_trained_lora')
        resolved_trained = None
        if trained is not None:
            if not isinstance(trained, dict):
                raise ValueError('invalid_lora')
            trained_path = trained.get('path')
            trained_strength = trained.get('strength', 1.0)
            if (not isinstance(trained_path, str) or not trained_path
                    or type(trained_strength) not in (int, float)
                    or not 0 < trained_strength <= 2):
                raise ValueError('invalid_lora')
            resolved_trained = dict(id=trained.get('id'),
                                    strength=float(trained_strength),
                                    path=trained_path)
        # The LoRA stack (AiMediaStudio, settings.loras)
        # enters through the sibling internal key '_trained_loras':
        # a LIST of the same per-entry shape, minted by the
        # Studio's start_image from the queue's dispatch stamp
        # alone, in the order the job named them. Same trust
        # posture as the singular key -- a payload cannot mint
        # it, and each entry is validated to the same contract;
        # the resolved list rides its own request key, so the
        # worker composes the entries in order after the pack
        # entries and the singular trained entry. The bound is
        # eight, the same payload-sanity bound the Studio
        # surface that mints it states -- not a design limit.
        trained_stack = value.get('_trained_loras')
        resolved_stack = None
        if trained_stack is not None and trained is not None:
            # The surfaces are exclusive (the Studio's queue
            # refuses the combination at dispatch): a request
            # carrying both trained channels is refused here
            # too, so no caller can compose them by accident.
            raise ValueError('invalid_lora')
        if trained_stack is not None:
            if not isinstance(trained_stack, list) \
                    or not 1 <= len(trained_stack) <= 8:
                raise ValueError('invalid_lora')
            resolved_stack = []
            for trained in trained_stack:
                if not isinstance(trained, dict):
                    raise ValueError('invalid_lora')
                trained_path = trained.get('path')
                trained_strength = trained.get('strength', 1.0)
                if (not isinstance(trained_path, str) or not trained_path
                        or type(trained_strength) not in (int, float)
                        or not 0 < trained_strength <= 2):
                    raise ValueError('invalid_lora')
                resolved_stack.append(dict(
                    id=trained.get('id'),
                    strength=float(trained_strength),
                    path=trained_path))
        # Per-job DiT mode (PR #82): the Studio mints 'dit' from its
        # queue's dispatch stamp when a job names model_id
        # 'image-dit-base'; the value is validated here to the same
        # two modes dit_choice resolves, and carried on its own key
        # so the worker can build (or rebuild) its runner for
        # exactly this mode. Absent means the job follows the global
        # resolution (env > pack toggle > turbo) and the key stays
        # absent -- the pre-#82 request shape, byte for byte.
        dit = value.get('dit')
        if dit is not None and dit not in ('turbo', 'base'):
            raise ValueError('invalid_dit')
        # The worker's Chroma stage keys off this field; rebuilding the
        # request without it silently dropped every refine (the job then
        # delivered the un-refined base image as if refined). Validate with
        # the same normalizer the Studio uses so both entry points agree.
        from .chroma_refine import validate_refine
        refine = validate_refine(value.get('refine'))
        output = directory / 'freevideo-image'
        if output.is_symlink() or output.resolve().parent != directory:
            raise ValueError('invalid_media')
        output.mkdir(exist_ok=True)
        request = dict(prompt=prompt, width=dimensions[0] // 32 * 32, height=dimensions[1] // 32 * 32,
                       seed=seed, images=paths, loras=resolved, refine=refine,
                       trained_lora=resolved_trained,
                       path=str(output / (uuid.uuid4().hex + '.png')))
        if dit is not None:
            request['dit'] = dit
        if resolved_stack is not None:
            request['trained_loras'] = resolved_stack
        return request

    def start(self, action, value, *, checkpoint_directory=None):
        if action not in ('generate', 'compose'):
            raise ValueError('invalid_request')
        with self.mutex:
            if self.closed:
                raise ValueError('closed')
            if not self._startup_reap_done:
                self._startup_reap_done = True
                self._reap_orphaned_workers()
            if self.yielding or self.video_busy():
                raise ValueError('busy_video')
            if self.busy() or self.thread is not None and self.thread.is_alive() and self.session_stop.is_set():
                raise ValueError('busy')
            root, machine = self.installation()
            if not image_pack.ready(machine['model_root']):
                raise ValueError('pack_missing')
            if action == 'compose':
                from . import compose
                value = compose.build(value, self.input_directory())
            value = self.request(value)
            if value.get('refine'):
                # Fail loud at admission: a refine job whose components are
                # missing must fail here with the fix in the message, never
                # queue and quietly deliver the un-refined base image.
                from .chroma_refine import require_installed
                require_installed(image_pack.base(machine['model_root']))
            if checkpoint_directory is not None:value['checkpoint_directory']=str(checkpoint_directory)
            self._admit_preflight(machine, value)
            self.key = secrets.token_urlsafe(24)
            self.stop.clear()
            self.state = dict(phase='starting')
            self._infer_progress = None
            self._busy = True
            if self.thread is None or not self.thread.is_alive():
                self.session_stop = threading.Event()
                self.requests = queue.Queue()
                self.thread = threading.Thread(target=self.work, args=(root, machine),
                                               name='freevideo-image-gen', daemon=True)
                self.requests.put(value)
                self.thread.start()
            else:
                self.requests.put(value)
            return dict(job=self.key)

    def memory_budget(self, machine):
        """Bound the driver query, without importing Torch or starting a worker."""
        if machine.get('device_backend', 'cuda') != 'cuda':
            return None
        from ..background_room import Gpu, family
        from ..background_compile import COMPILE
        from ..gpu_budget import open_bounded
        from ..resident_process import OWNER

        def read():
            gpu = Gpu(machine.get('gpu_uuid'))
            try:
                memory = gpu.memory()
                if memory is None:
                    return None
                used, total = memory
                if not total or not 0 <= used <= total:
                    return None
                # work() releases idle video/compile models; the image worker
                # reuses its own allocator. Never credit an unrelated process.
                owned = set()
                for process in (self.process, None if OWNER.active else OWNER.process, COMPILE.process):
                    if process is not None and process.poll() is None:
                        owned.update(family(process.pid))
                rows = gpu.processes() if owned else {}
                if owned and (rows is None or not owned.intersection(rows)
                              or any(rows.get(pid) is None for pid in owned if pid in rows)):
                    # An unreported owned pool must not cause a false refusal.
                    # The worker still checks live capacity before inference.
                    return total
                credit = sum(size for pid, size in rows.items() if pid in owned)
                return min(total, total - used + credit)
            finally:
                gpu.close()

        try:
            return open_bounded(read, .5)
        except (OSError, RuntimeError, AttributeError, ValueError):
            return None

    def _admit_preflight(self, machine, value):
        """Admission preflight, with death recovery when owed (PR-2).

        After a worker death (timeout or crash), the corpse's
        memory does not return to the card instantly: the
        2026-12-28 follow-on jobs failed preflight at +10s and
        +29s against memory the just-killed worker still held (or
        the driver still showed held -- the wait covers both, and
        does not need to know which). So when the previous session
        died, admission first reaps the dead worker's tree, then
        retries the memory verdict inside a bounded wait: a job
        fails no_memory only if the memory genuinely never comes
        back inside the bound. Without a preceding death, preflight
        runs exactly as before -- an external holder's contention
        keeps its immediate verdict.
        """
        died = self._session_died
        self._session_died = False
        if died:
            self._reap_dead_worker()
        deadline = time.monotonic() + RECOVERY_WAIT_SECONDS
        while True:
            try:
                self.preflight(machine, value)
                return
            except ValueError as error:
                if (not died or error.args[:1] != ('no_memory',)
                        or time.monotonic() >= deadline):
                    raise
                time.sleep(RECOVERY_POLL_SECONDS)

    def _reap_dead_worker(self):
        """Stop the dead session's process tree, best-effort (PR-2).

        work()'s lease finally already stops the session on the
        common paths; this is the supervisor's verification pass
        before the next admission, for the paths where the stop
        raced or children outlived the worker. It must never break
        admission: every failure here is swallowed, and the
        preflight wait that follows is the real judge of whether
        the card came back.
        """
        process, self._dead_process = self._dead_process, None
        if process is None:
            return
        try:
            if process.poll() is None:
                from .. import processes
                try:
                    processes.stop(process, grace=5)
                except Exception:
                    process.kill()
                    process.wait(timeout=5)
        except Exception:
            pass
        try:
            from ..background_room import family
            for pid in family(process.pid) - {process.pid}:
                try:
                    os.kill(pid, 9)
                except OSError:
                    pass
        except Exception:
            pass

    def _reap_orphaned_workers(self, candidates=None):
        """Reap image workers a previous backend incarnation left
        behind (PR-2): Studio worker processes ONLY, identified by
        the exact module token _orphan_worker_pids pins -- never
        Eli's own applications, never this incarnation's processes.

        Runs once per Service, at its first admission: a backend
        that died with a worker still holding the card would
        otherwise leave every later job to fail against a corpse
        nobody reaps. ``candidates`` (pid, cmdline tokens) is the
        test seam; live, the process table is read through psutil
        (a Studio dependency), and without it the reap is a no-op
        rather than a guess.
        """
        own = {os.getpid()}
        if self.process is not None:
            own.add(self.process.pid)
        if candidates is None:
            try:
                import psutil
            except ImportError:
                return
            candidates = []
            for proc in psutil.process_iter(['pid', 'cmdline']):
                try:
                    candidates.append((proc.pid, proc.info.get('cmdline') or ()))
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        try:
            import psutil
        except ImportError:
            return
        victims = []
        for pid in _orphan_worker_pids(candidates, own):
            try:
                victims.append(psutil.Process(pid))
            except psutil.NoSuchProcess:
                continue
        for proc in victims:
            try:
                proc.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if victims:
            _, alive = psutil.wait_procs(victims, timeout=3)
            for proc in alive:
                try:
                    proc.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass

    def preflight(self, machine, value):
        budget = self.memory_budget(machine)
        if budget is None:
            return
        from PIL import Image
        from .image_policy import plan_image
        reference_pixels = 0
        for path in value['images']:
            with Image.open(path) as image:
                scale = (1024**2 / (image.width * image.height)) ** .5
                reference_pixels += round(image.width * scale) * round(image.height * scale)
        plan = plan_image(gpu_budget_bytes=budget, width=value['width'], height=value['height'],
                          reference_pixels=reference_pixels)
        if not plan.feasible:
            raise ValueError('no_memory')

    def status(self, key):
        with self.mutex:
            if (not isinstance(key, str) or not self.key
                    or not secrets.compare_digest(key.encode('utf-8'), self.key.encode('utf-8'))):
                raise ValueError('unknown_job')
            return dict(self.state)

    def cancel(self, key):
        with self.mutex:
            row = self.status(key)
            if not self.busy():
                return row
            self.stop.set()
            self.state['phase'] = 'cancelling'
            return dict(phase='cancelling')

    def stop_for_generation(self, only_idle=False):
        """Reap even an in-flight spawn before video acquires the runtime lease.

        ``only_idle`` is for other users of the lease (the prompt model): they get it
        back from an idle worker but never cut off an image that is being made.
        """
        with self.mutex:
            if only_idle and (self._busy or self.thread is None or not self.thread.is_alive()):
                return False
            self.yielding = True
            self.stop.set()
            self.session_stop.set()
            thread = self.thread
        try:
            if thread is not None and thread is not threading.current_thread():
                thread.join()
        finally:
            with self.mutex:
                self.yielding = False
        return True

    def close(self):
        with self.mutex:
            self.closed = True
        self.stop_for_generation()

    def environment(self, root):
        from ..comfy_bridge import source_root
        from ..comfy_environment import isolated_environment
        from .. import processes, resident_process
        env = isolated_environment(root, source_root())
        for name in ('FREEVIDEO_RUNTIME_LOCK_FD', processes.HANDLE_ENV, resident_process.ENV,
                     'FREEVIDEO_PROMPT_PRESTART_WORKER'):
            env.pop(name, None)
        return env

    def spawn(self, root, machine, env, descriptor):
        from .. import processes
        command = processes.module_command('freevideo_engine.image_gen.worker', image_pack.base(machine['model_root']),
                                           '--device', machine.get('device_backend', 'cuda'),
                                           '--idle-seconds', self.idle_seconds)
        command[0] = machine['comfy_python']
        env = dict(env, FREEVIDEO_RUNTIME_LOCK_FD=str(descriptor))
        return processes.popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace',
                               pass_fds=(descriptor,), supervise=True, start_new_session=True)

    def respawn(self, root, machine, env, descriptor, session):
        """Replace a worker that handed off its refine and is exiting.

        The old process must be fully dead before the replacement is
        spawned: process exit is the only release that returns the Qwen
        stage's whole host heap to the OS (close() + gc freed the
        weights but left the arenas committed, and the refine gate
        measured the shortfall), and the fresh worker's gate measures
        what is free once it is gone.
        """
        from .. import processes
        try:
            if session.process.poll() is None:
                session.process.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if session.process.poll() is None:
            processes.stop(session.process, grace=5)
            session.process.wait()
        session.close()
        fresh = Worker(self.spawn(root, machine, env, descriptor))
        with self.mutex:
            self.worker = fresh
            self.process = fresh.process
        return fresh

    def work(self, root, machine):
        from .. import processes, resident_process
        session = None
        failure = 'worker_exit'
        failure_detail = None
        timeout_progress = None
        try:
            from ..background_compile import COMPILE
            from ..encoder_prewarm import IDLE
            COMPILE.stop()
            if self.video_busy() or resident_process.OWNER.active:
                raise BlockingIOError('busy_video')
            resident_process.OWNER.stop_prewarm()
            IDLE.stop()
            with _runtime_lease(root) as descriptor:
                try:
                    if self.session_stop.is_set():
                        return
                    env = self.environment(root)
                    owner = resident_process.OWNER
                    if owner.process is not None and owner.process.poll() is None and owner.endpoint:
                        env[resident_process.ENV] = str(owner.endpoint)
                        try:
                            resident_process.release_idle_cache(env, descriptor)
                            resident_process.OWNER.record(action='released', reason='image_model')
                        except resident_process.SessionRestarted:
                            pass
                        env.pop(resident_process.ENV, None)
                    if self.session_stop.is_set():
                        return
                    if self.video_busy():
                        raise BlockingIOError('busy_video')
                    session = Worker(self.spawn(root, machine, env, descriptor))
                    with self.mutex:
                        self.worker = session
                        self.process = session.process
                    while not self.session_stop.is_set():
                        try:
                            value = self.requests.get(timeout=.05)
                        except queue.Empty:
                            with self.mutex:
                                if session.process.poll() is not None and self.requests.empty():
                                    self.session_stop.set()
                                    break
                            continue
                        if session.process.poll() == 0:
                            session.process.wait()
                            session.close()
                            session = Worker(self.spawn(root, machine, env, descriptor))
                            with self.mutex:
                                self.worker = session
                                self.process = session.process
                        try:
                            session = self.infer(
                                session, value,
                                recycle=lambda old: self.respawn(
                                    root, machine, env, descriptor, old)) or session
                        finally:
                            # Sweep a handoff base the refine worker did
                            # not consume (it consumes its own on every
                            # exit path it survives; this covers its death).
                            if value.get('refine'):
                                try:
                                    Path(value['path'] + '.base.png').unlink()
                                except OSError:
                                    pass
                finally:
                    # Keep the parent's lease until the whole owned process tree exits.
                    if session is not None:
                        try:
                            if session.process.poll() is None:
                                session.send(action='close')
                                session.process.wait(timeout=5)
                        except (OSError, subprocess.TimeoutExpired):
                            pass
                        processes.stop(session.process, grace=5)
                        session.process.wait()
                        session.close()
        except _InferTimeout as error:
            # The deadline, named as itself (PR-1): the worker did
            # not exit -- the supervisor stopped it when the clock
            # ran out -- and the record says where it had got to.
            failure = 'worker_timeout'
            timeout_progress = (error.stage, error.fraction)
            if error.stage is not None and error.fraction is not None:
                where = "stage '%s' at %.0f%%" % (error.stage, error.fraction * 100)
            else:
                where = 'before its first progress report'
            failure_detail = ('Inference deadline of %ds expired %s; the worker was '
                              'stopped at the deadline (it did not exit on its own).'
                              % (INFER_DEADLINE_SECONDS, where))
        except BlockingIOError as error:
            failure = _blocking_failure(error)
            if failure != 'busy_video':
                failure_detail = str(error)
        except Exception:
            failure = 'worker_exit'
        finally:
            # Read the tail BEFORE the worker reference is cleared.
            # The lease block's finally above has already stopped the
            # session and closed it (which joins the stderr reader), so
            # on the common paths the tail is complete here; self.worker
            # is the freshest session (a recycle swaps it under mutex),
            # the work()-local session is the fallback.
            tail = _stderr_tail_of(self.worker) or _stderr_tail_of(session)
            # The worker process's exit code at settle (PR-1): read
            # BEFORE the worker reference is cleared, from the
            # freshest session like the tail. The lease block's
            # finally has already stopped the session on the common
            # paths, so the code is final here; a process somehow
            # still running polls None and stamps nothing (honest
            # absence, never a guessed code).
            exit_code = None
            dead_process = None
            for candidate in (self.worker, session):
                process = getattr(candidate, 'process', None)
                if process is not None:
                    if dead_process is None:
                        dead_process = process
                    if exit_code is None:
                        exit_code = process.poll()
            with self.mutex:
                self.process = self.worker = None
                self.session_stop.set()
                if self.busy():
                    if self.stop.is_set():
                        self.state = dict(phase='cancelled')
                    else:
                        self.state = dict(phase='failed', error=failure)
                        if failure_detail:
                            self.state['error_detail'] = failure_detail
                        if tail:
                            self.state['worker_stderr_tail'] = tail
                        # The last progress the worker reported
                        # (PR-1): the deadline path's own carried
                        # values win; any other failure reads what
                        # infer() tracked. A failure before the
                        # first progress report stamps nothing.
                        progress = timeout_progress if timeout_progress is not None \
                            else self._infer_progress
                        if progress is not None and progress[0] is not None:
                            self.state['last_progress'] = dict(
                                stage=progress[0], fraction=progress[1],
                                at_deadline=failure == 'worker_timeout')
                        if exit_code is not None:
                            self.state['worker_exit_code'] = exit_code
                    # PR-2: a busy session that ended failed or
                    # cancelled leaves a corpse the next admission
                    # must recover from (reap + wait + retry), so
                    # the death is remembered with its process.
                    # A paused session released the card by design
                    # (checkpoint contract) and owes no recovery.
                    if self.state.get('phase') in ('failed', 'cancelled'):
                        self._session_died = True
                        self._dead_process = dead_process
                    self._busy = False

    def infer(self, session, value, action='generate', recycle=None):
        session.send(action=action, **value)
        cancelled_at = None
        # PR-2: the deadline from send is the LOAD bound only. The
        # inference clock starts when the worker reports its load
        # stage complete (its first non-load progress): a cold
        # start no longer eats the job's budget -- on the sick
        # 2026-12-28 evening, load alone took 2m23s of the 600s
        # before the job's own stages began, and the deadline
        # killed the job in decode for time it never had. A load
        # that itself exceeds the bound still times out, filed
        # under stage 'load' by PR-1's records.
        deadline = time.monotonic() + INFER_DEADLINE_SECONDS
        load_complete = False
        last_stage = last_fraction = None
        while True:
            if self.stop.is_set() and cancelled_at is None:
                session.send(action='cancel')
                cancelled_at = time.monotonic()
            if cancelled_at is not None and time.monotonic() - cancelled_at > CANCEL_GRACE:
                raise TimeoutError('cancelled')
            if self.session_stop.is_set():
                return session
            if time.monotonic() > deadline:
                raise _InferTimeout(last_stage, last_fraction)
            try:
                row = session.rows.get(timeout=.05)
            except queue.Empty:
                continue
            if row is None:
                raise RuntimeError('worker_exit')
            phase = row.get('phase')
            if phase == 'progress':
                stage, fraction = row.get('stage'), row.get('fraction')
                if (stage in ('load', 'text', 'encode', 'denoise', 'decode') and type(fraction) in (int, float)
                        and math.isfinite(fraction) and 0 <= fraction <= 1):
                    last_stage, last_fraction = stage, fraction
                    if stage != 'load' and not load_complete:
                        load_complete = True
                        deadline = time.monotonic() + INFER_DEADLINE_SECONDS
                    with self.mutex:
                        self._infer_progress = (stage, fraction)
                        self.state.update(phase='cancelling' if self.stop.is_set() else 'progress',
                                          stage=stage, fraction=fraction)
            elif phase == 'paused':
                self.session_stop.set()
                with self.mutex:self.state=dict(phase='paused');self._busy=False
                return session
            elif phase == 'handoff':
                # The Qwen worker saved the base image and is exiting so
                # the OS reclaims its heap; the refine half belongs in a
                # fresh process. Anything but the exact base path this
                # job's request implies is a protocol violation.
                base = Path(str(value['path']) + '.base.png')
                if (action != 'generate' or recycle is None
                        or row.get('path') != str(base) or base.is_symlink()
                        or not base.is_file()):
                    raise RuntimeError('worker_exit')
                if self.stop.is_set() or self.session_stop.is_set():
                    try:
                        base.unlink()
                    except OSError:
                        pass
                    if self.stop.is_set():
                        with self.mutex:
                            self.state = dict(phase='cancelled')
                            self._busy = False
                    return session
                seconds = row.get('seconds')
                if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
                    raise RuntimeError('worker_exit')
                phase2 = dict(prompt=value['prompt'], width=value['width'],
                              height=value['height'], seed=value.get('seed'),
                              path=value['path'], base_path=str(base),
                              refine=value.get('refine'), plan=row.get('plan'),
                              dit_mode=row.get('dit_mode'),
                              prior_seconds=float(seconds))
                return self.infer(recycle(session), phase2, action='refine')
            elif phase in ('result', 'error'):
                if self.stop.is_set() or row.get('code') == 'cancelled':
                    result = dict(phase='cancelled')
                elif phase == 'error':
                    code = row.get('code')
                    result = dict(phase='failed', error=code if code in ERRORS else 'generation_failed')
                    # Carry the worker's exception type + message through
                    # to the Studio's event log (see worker.serve): the
                    # mapped code alone once left a fatal stage-1 failure
                    # with no diagnosable evidence anywhere.
                    detail = row.get('error_detail')
                    if isinstance(detail, str) and detail:
                        etype = row.get('error_type')
                        prefix = f'{etype}: ' if isinstance(etype, str) and etype else ''
                        result['error_detail'] = (prefix + detail)[:1000]
                    # The worker's own stderr tail rides along: the
                    # error row is the worker's summary, the tail is
                    # what the process actually printed (library and
                    # native diagnostics never cross the row protocol).
                    tail = _stderr_tail_of(session)
                    if tail:
                        result['worker_stderr_tail'] = tail
                    # The executed DiT mode on failure too (PR
                    # #83): the worker's error row carries the
                    # built runner's mode when one was built, and
                    # the failed job's record states it exactly
                    # as a completed job's does. Row-sourced only,
                    # like the result path above.
                    if row.get('dit_mode'):
                        result['dit_mode'] = row['dit_mode']
                    if code == 'no_memory':
                        result['message_zh'] = '内存或显存不足，请降低图像尺寸或减少参考图。'
                else:
                    path = Path(value['path'])
                    if row.get('path') != str(path) or path.is_symlink() or not path.is_file():
                        raise RuntimeError('worker_exit')
                    from PIL import Image
                    with Image.open(path) as image:
                        if image.format != 'PNG' or image.size != (value['width'], value['height']):
                            raise RuntimeError('worker_exit')
                        image.verify()
                    seconds = row.get('seconds')
                    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
                        raise RuntimeError('worker_exit')
                    prior = value.get('prior_seconds')
                    if type(prior) in (int, float) and math.isfinite(prior) and prior > 0:
                        seconds = seconds + prior
                    result = dict(phase='complete', file='freevideo-image/' + path.name,
                                  seconds=seconds, plan=row.get('plan'))
                    # The DiT mode the runner actually loaded,
                    # reported by the worker on its result row, so
                    # the finished record states the mode that ran.
                    # The ONLY source is the worker's row (PR #83):
                    # records assert executions, never requests --
                    # the pre-#83 chain fell back to the request's
                    # own 'dit'/'dit_mode' values when a row lacked
                    # the mode, which would have stamped the ASKED
                    # mode onto a job that ran another. A row
                    # without the executed mode yields a record
                    # without one (honest absence), never an echo.
                    mode = row.get('dit_mode')
                    if mode:
                        result['dit_mode'] = mode
                with self.mutex:
                    self.state = result
                    self._busy = False
                return session


def stop_prestart_for_generation(server):
    service = getattr(server, '_freevideo_image_gen', None)
    if service is not None:
        service.stop_for_generation()


def get_service(server=None):
    """The image service of this server, for callers in the same process (the Agent).

    They call ``start('generate', {...})``, ``status(job)``, ``cancel(job)`` and
    ``info()`` directly with the same arguments, results and error codes as the
    HTTP routes; only the page token is not needed. None before ``register()``.
    """
    if server is None:
        from server import PromptServer
        server = PromptServer.instance
    return getattr(server, '_freevideo_image_gen', None)


def release_idle_worker(server):
    """Hand engine.lock back from a worker that is only waiting for its idle exit."""
    service = getattr(server, '_freevideo_image_gen', None)
    if service is not None:
        service.stop_for_generation(only_idle=True)


def register():
    from aiohttp import web
    from server import PromptServer
    import folder_paths
    from ..comfy_bridge import installation
    server = PromptServer.instance
    if server is None or getattr(server, '_freevideo_image_gen', None) is not None:
        return

    def video_busy():
        running, pending = server.prompt_queue.get_current_queue()
        return bool(running or pending) or Service._video_busy()

    service = Service(installation, folder_paths.get_input_directory, video_busy=video_busy)
    server._freevideo_image_gen = service
    token = secrets.token_urlsafe(24)

    @server.routes.get('/freevideo/image-gen')
    async def info(request):
        try:
            return web.json_response(dict(service.info(), token=token))
        except (OSError, ValueError):
            return web.json_response(dict(error='setup_required'), status=400)

    @server.routes.post('/freevideo/image-gen/{action}')
    async def action(request):
        header = request.headers.get('X-FreeVideo-Image', '')
        if not secrets.compare_digest(header.encode('utf-8'), token.encode('utf-8')):
            return web.json_response(dict(error='reload'), status=403)
        try:
            if request.content_length and request.content_length > BODY_LIMIT:
                raise ValueError('invalid_request')
            body = bytearray()
            while True:
                chunk = await request.content.read(min(8192, BODY_LIMIT + 1 - len(body)))
                if not chunk:
                    break
                body.extend(chunk)
                if len(body) > BODY_LIMIT:
                    raise ValueError('invalid_request')
            value = json.loads(body)
            if not isinstance(value, dict):
                raise ValueError('invalid_request')
            name = request.match_info['action']
            if name == 'status':
                result = service.status(value.get('job'))
            elif name == 'cancel':
                result = service.cancel(value.get('job'))
            else:
                result = service.start(name, value)
            return web.json_response(result)
        except (ValueError, OSError) as error:
            codes = {'invalid_request', 'invalid_prompt', 'invalid_dimensions', 'invalid_seed', 'invalid_media',
                     'too_many_images', 'busy', 'busy_video', 'no_memory', 'pack_missing', 'unknown_job', 'closed'}
            return web.json_response(dict(error=str(error) if str(error) in codes else 'invalid_request'), status=400)
