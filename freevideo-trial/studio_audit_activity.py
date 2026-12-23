"""Live audit activity: how a running folder audit becomes Studio WIP.

The local auditor (studio_auditor) is a separate process that runners
invoke after generation. Before PR #53 it ran invisibly -- the Studio
queue showed nothing while an audit was actually working, which read
as an idle (or broken) Studio to Eli.

Mechanism (one, deliberately boring): the auditor writes one small
JSON status file per run into <auditor root>/activity/ when it starts,
rewrites it (atomically) as phases/progress advance, and marks it
done/failed when it ends. The backend reads that directory when it
builds /api/state and /api/queue and exposes fresh entries as WIP
alongside jobs. No endpoint, no token: the auditor already runs on the
same machine with filesystem access, and the backend is the only
reader.

Phantom safety: every write carries a heartbeat timestamp. An entry
whose heartbeat is older than STALE_AFTER seconds is treated as dead
(crashed/killed auditor, backend restart in between -- the file is
just stale paper) and pruned on read, so a crashed audit can never
haunt the queue forever. Finished entries are kept briefly as
tombstones for the same pruning pass, then removed.
"""
import json, os, time, uuid
from pathlib import Path

STALE_AFTER = 300.0        # seconds without a heartbeat -> dead
DONE_RETENTION = 600.0     # seconds a finished tombstone may linger
KINDS = ('audit', 'build-refs')


def activity_dir(root):
    return Path(root) / 'activity'


def _atomic(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=1), encoding='utf-8')
    os.replace(tmp, path)


class Activity:
    """One audit run's status file. Use as a context manager:

        with Activity(root, 'audit', character, folder) as act:
            act.update(phase='auditing', done=3, total=12)
    Exiting the block marks the run done, or failed when the block
    raised. Registration failures never break the audit itself: every
    write is best-effort.
    """

    def __init__(self, root, kind, character, folder):
        if kind not in KINDS:
            raise ValueError('unknown audit activity kind: %r' % (kind,))
        self.id = uuid.uuid4().hex
        self.file = activity_dir(root) / (self.id + '.json')
        now = time.time()
        self.row = {'id': self.id, 'kind': kind,
                    'character': character, 'folder': str(folder),
                    'pid': os.getpid(), 'status': 'running',
                    'phase': 'starting', 'progress': None,
                    'started_at': now, 'heartbeat_at': now,
                    'finished_at': None, 'summary': None}

    def _write(self):
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.row['heartbeat_at'] = time.time()
            _atomic(self.file, self.row)
        except OSError:
            pass

    def start(self):
        self._write()
        return self

    def update(self, phase=None, done=None, total=None):
        if phase is not None:
            self.row['phase'] = phase
        if done is not None or total is not None:
            progress = dict(self.row.get('progress') or {})
            if done is not None:
                progress['done'] = done
            if total is not None:
                progress['total'] = total
            self.row['progress'] = progress
        self._write()

    def finish(self, summary=None, error=None):
        self.row['status'] = 'failed' if error else 'done'
        self.row['phase'] = 'failed' if error else 'done'
        if summary is not None:
            self.row['summary'] = summary
        if error is not None:
            self.row['error'] = str(error)[:500]
        self.row['finished_at'] = time.time()
        self._write()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.finish()
        else:
            self.finish(error=exc)
        return False


def active_audits(root, now=None):
    """Fresh in-progress audit entries for the Studio state/queue.

    Also the janitor: stale running entries and expired tombstones
    are unlinked here (best-effort), so the directory cannot grow
    phantoms. Returns frontend-shaped dicts sorted by start time.
    """
    now = time.time() if now is None else now
    folder = activity_dir(root)
    out = []
    try:
        files = sorted(folder.glob('*.json'))
    except OSError:
        return out
    for file in files:
        try:
            row = json.loads(file.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if not isinstance(row, dict) or 'id' not in row:
            continue
        status = row.get('status')
        if status == 'running':
            if now - float(row.get('heartbeat_at') or 0) > STALE_AFTER:
                _prune(file)
                continue
            out.append({'id': row['id'], 'kind': row.get('kind'),
                        'character': row.get('character'),
                        'folder': row.get('folder'),
                        'started_at': row.get('started_at'),
                        'phase': row.get('phase'),
                        'progress': row.get('progress')})
        elif status in ('done', 'failed'):
            finished = float(row.get('finished_at')
                             or row.get('heartbeat_at') or 0)
            if now - finished > DONE_RETENTION:
                _prune(file)
    out.sort(key=lambda r: r.get('started_at') or 0)
    return out


def _prune(file):
    try:
        file.unlink()
    except OSError:
        pass
