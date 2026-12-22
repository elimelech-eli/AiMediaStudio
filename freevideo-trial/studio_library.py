"""Studio Library: the indexed media archive (PR #22).

Born from the 2026-12-21 data-root loss, when the Studio's own gallery
catalog proved to be a liability as the sole filing system. The design
(Eli + Nyxie, 2026-12-21) in one paragraph: media stay plain files in a
human-browsable tree under the library root; a SQLite database in that
same root (``library.db``, so index and media travel together) holds
references + metadata only, never media bytes; sha256 is identity, so
the same bytes in three folders are ONE asset with three locations.
Every operation (ingest, edit, curate, move, delete) goes through this
module — the index is the control plane, files are the data plane —
and a rescan reconciles the index with whatever is actually on disk.

Layout under the library root (default sibling ``AiStudioMedia``;
config key ``library_root``, env ``STUDIO_LIBRARY_ROOT``):

    library/<character>/images|videos|voices|files/
    library/datasets/<character>/
    library/inbox/            (ingest staging / unsorted imports)
    trash/                    (soft-deleted files, two-stage delete)
    library.db

Deployment creates the DB: the backend calls ``init_default()`` once
at startup, which creates/migrates the schema idempotently. There is
no manual setup step. Kill switch ``STUDIO_LIBRARY=off`` mirrors the
audit gate's ``STUDIO_AUDIT_GATE=off``: indexing hooks no-op and the
library API reports disabled. Library failures NEVER fail a
generation job: hooks record ``row['library_error']`` and move on.

Stdlib only (sqlite3). One process-wide instance per root, guarded by
a lock; SQLite itself is opened with check_same_thread=False.
"""
import hashlib, json, os, re, shutil, sqlite3, threading, time
from pathlib import Path

SCHEMA_VERSION = 1
DB_NAME = 'library.db'

_IMAGE = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif'}
_VIDEO = {'.mp4', '.mov', '.webm', '.mkv', '.avi'}
_AUDIO = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
_KIND_FOLDER = {'image': 'images', 'video': 'videos',
                'audio': 'voices', 'other': 'files'}
_SAFE_SEGMENT = re.compile(r'[^A-Za-z0-9._-]+')
_EDITABLE = ('character', 'caption', 'prompt', 'keeper_status', 'dataset')


def enabled(env=None):
    """Kill switch, mirroring studio_audit's STUDIO_AUDIT_GATE=off."""
    env = os.environ if env is None else env
    return env.get('STUDIO_LIBRARY', '').strip().lower() != 'off'


def classify(path):
    suffix = Path(path).suffix.lower()
    if suffix in _IMAGE:
        return 'image'
    if suffix in _VIDEO:
        return 'video'
    if suffix in _AUDIO:
        return 'audio'
    return 'other'


def is_media(path):
    return Path(path).suffix.lower() in _IMAGE | _VIDEO | _AUDIO


def safe_segment(value, fallback='unknown'):
    text = _SAFE_SEGMENT.sub('-', str(value or '').strip()).strip('.-')
    return text or fallback


def canonical_path(path):
    """One spelling per file: the resolved absolute path.

    Locations were recorded under whatever spelling the caller held
    at the time -- through a junction, via a pre-repair root, with the
    casing the job row carried. String-compare reconciliation then
    treats the same file as a different one: the rescan walk reports
    the file under its own spelling, the stored location keeps its
    stale one, the vanish pass finds the stored path dead and the
    asset goes 'missing' while its file sits in the tree (the
    2026-12-22 index rot: 197 of 298 assets missing, files present).
    Resolving every path at the index boundary makes equivalent
    spellings reconcile instead of churning.
    """
    try:
        return str(Path(path).resolve())
    except (OSError, RuntimeError):
        return str(path)


def hash_file(path, chunk=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            block = stream.read(chunk)
            if not block:
                return digest.hexdigest()
            digest.update(block)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS assets(
  id INTEGER PRIMARY KEY,
  sha256 TEXT NOT NULL UNIQUE,
  kind TEXT NOT NULL,
  file_ext TEXT,
  size_bytes INTEGER,
  width INTEGER, height INTEGER, duration_seconds REAL,
  character TEXT, source_job_id TEXT, prompt TEXT, caption TEXT,
  keeper_status TEXT, dataset TEXT, audit_flags TEXT,
  state TEXT NOT NULL DEFAULT 'active',
  created_at REAL, updated_at REAL);
CREATE TABLE IF NOT EXISTS locations(
  id INTEGER PRIMARY KEY,
  asset_id INTEGER NOT NULL REFERENCES assets(id),
  path TEXT NOT NULL, root TEXT, last_seen REAL,
  present INTEGER NOT NULL DEFAULT 1,
  UNIQUE(asset_id, path));
CREATE INDEX IF NOT EXISTS locations_asset ON locations(asset_id);
-- Standalone (not external-content) FTS: it keeps its own copy of the
-- two text columns so plain INSERT/DELETE by rowid stays exact when an
-- asset's prompt/caption is edited; the data is tiny by design.
CREATE VIRTUAL TABLE IF NOT EXISTS assets_fts USING fts5(prompt, caption);
"""


class Library:
    """One library root: folders + library.db. All ops go through here."""

    def __init__(self, root):
        self.root = Path(root)
        self.db_path = self.root / DB_NAME
        self._lock = threading.RLock()
        self._conn = None

    # -- lifecycle ------------------------------------------------------
    def init(self):
        """Create folders + DB, migrate schema. Idempotent."""
        with self._lock:
            (self.root / 'library' / 'inbox').mkdir(parents=True, exist_ok=True)
            (self.root / 'trash').mkdir(parents=True, exist_ok=True)
            conn = self._connect()
            conn.executescript(_SCHEMA)
            conn.execute(
                "INSERT INTO meta(key,value) VALUES('schema_version',?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(SCHEMA_VERSION),))
            conn.commit()
            return self.info()

    def _connect(self):
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path),
                                         check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute('PRAGMA journal_mode=WAL')
            self._conn.execute('PRAGMA foreign_keys=ON')
        return self._conn

    def close(self):
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def info(self):
        with self._lock:
            conn = self._connect()
            count = conn.execute('SELECT COUNT(*) FROM assets').fetchone()[0]
            return {'root': str(self.root), 'db': str(self.db_path),
                    'schema_version': SCHEMA_VERSION, 'assets': count,
                    'enabled': enabled()}

    # -- row helpers ----------------------------------------------------
    @staticmethod
    def _asset_dict(row):
        out = dict(row)
        if out.get('audit_flags'):
            try:
                out['audit_flags'] = json.loads(out['audit_flags'])
            except ValueError:
                pass
        return out

    def get_asset(self, asset_id):
        with self._lock:
            row = self._connect().execute(
                'SELECT * FROM assets WHERE id=?', (asset_id,)).fetchone()
            if row is None:
                raise ValueError('Library asset not found')
            out = self._asset_dict(row)
            out['locations'] = [dict(r) for r in self._connect().execute(
                'SELECT path,root,last_seen,present FROM locations '
                'WHERE asset_id=? ORDER BY present DESC, path', (asset_id,))]
            return out

    def find_by_hash(self, sha256):
        with self._lock:
            row = self._connect().execute(
                'SELECT * FROM assets WHERE sha256=?', (sha256,)).fetchone()
            return self._asset_dict(row) if row else None

    def _upsert_location(self, conn, asset_id, path, root_label):
        conn.execute(
            'INSERT INTO locations(asset_id,path,root,last_seen,present) '
            'VALUES(?,?,?,?,1) ON CONFLICT(asset_id,path) DO UPDATE SET '
            'root=excluded.root,last_seen=excluded.last_seen,present=1',
            (asset_id, canonical_path(path), root_label, time.time()))

    def _insert_asset(self, conn, sha256, path, metadata, media):
        now = time.time()
        audit = (media or {}).get('audit')
        cursor = conn.execute(
            'INSERT INTO assets(sha256,kind,file_ext,size_bytes,width,'
            'height,duration_seconds,character,source_job_id,prompt,'
            'caption,keeper_status,dataset,audit_flags,state,created_at,'
            'updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,'
            "'active',?,?)",
            (sha256, metadata.get('kind') or classify(path),
             Path(path).suffix.lower(),
             (media or {}).get('file_size_bytes'),
             (media or {}).get('width'), (media or {}).get('height'),
             (media or {}).get('duration_seconds'),
             metadata.get('character'), metadata.get('source_job_id'),
             metadata.get('prompt'), metadata.get('caption'),
             metadata.get('keeper_status'), metadata.get('dataset'),
             json.dumps(audit) if audit is not None else None, now, now))
        return cursor.lastrowid

    def _sync_fts(self, conn, asset_id):
        conn.execute('DELETE FROM assets_fts WHERE rowid=?', (asset_id,))
        conn.execute(
            'INSERT INTO assets_fts(rowid,prompt,caption) SELECT id,prompt,'
            'caption FROM assets WHERE id=?', (asset_id,))

    # -- indexing -------------------------------------------------------
    def index_file(self, path, root_label='library', metadata=None,
                   probe=True):
        """Hash + index one existing file in place. Returns (asset, new).

        Dedup is by sha256: a known hash only gains/refreshes a
        location, never a second asset row or a copied file.
        """
        path = Path(path)
        metadata = dict(metadata or {})
        sha256 = hash_file(path)
        with self._lock:
            conn = self._connect()
            known = self.find_by_hash(sha256)
            if known is not None:
                self._upsert_location(conn, known['id'], path, root_label)
                if known.get('state') == 'missing':
                    conn.execute("UPDATE assets SET state='active',"
                                 'updated_at=? WHERE id=?',
                                 (time.time(), known['id']))
                conn.commit()
                return self.get_asset(known['id']), False
            media = None
            if probe:
                try:
                    from studio_media import probe_media
                    media = probe_media(path)
                except Exception:
                    media = None
            if media is not None and metadata.get('kind') is None:
                pass  # kind comes from the suffix; probe adds dims/duration
            asset_id = self._insert_asset(conn, sha256, path, metadata, media)
            self._upsert_location(conn, asset_id, path, root_label)
            self._sync_fts(conn, asset_id)
            conn.commit()
            return self.get_asset(asset_id), True

    def taxonomy_path(self, character, kind, filename, dataset=None):
        """Destination inside the browsable tree for an ingested file."""
        character = safe_segment(character)
        name = Path(str(filename or 'file')).name
        if dataset:
            folder = self.root / 'library' / 'datasets' / character
        else:
            folder = (self.root / 'library' / character
                      / _KIND_FOLDER.get(kind, 'files'))
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / name
        counter = 2
        while target.exists():
            target = folder / f'{Path(name).stem} ({counter}){Path(name).suffix}'
            counter += 1
        return target

    def ingest_file(self, staged, filename, metadata=None):
        """Adopt a fully-written staged upload into the library.

        Dedup first: known bytes return the existing asset and the
        staged copy is discarded — no duplicate write, ever.
        """
        staged = Path(staged)
        metadata = dict(metadata or {})
        sha256 = hash_file(staged)
        known = self.find_by_hash(sha256)
        if known is not None:
            staged.unlink(missing_ok=True)
            locations = self.get_asset(known['id'])['locations']
            primary = next((l['path'] for l in locations if l['present']),
                           None)
            return {'asset_id': known['id'], 'sha256': sha256,
                    'duplicate': True, 'path': primary}
        kind = metadata.get('kind') or classify(filename or staged)
        target = self.taxonomy_path(metadata.get('character'), kind,
                                    filename or staged.name,
                                    metadata.get('dataset'))
        shutil.move(str(staged), str(target))
        asset, _new = self.index_file(target, 'library', metadata)
        # The receipt speaks the index's canonical spelling, like the
        # stored location and the duplicate branch above: a raw
        # str(target) disagrees with both whenever the caller's
        # spelling of the same file differs (8.3 short name, junction,
        # alias) -- the Windows-runner failure of the summary suite.
        return {'asset_id': asset['id'], 'sha256': sha256,
                'duplicate': False, 'path': canonical_path(target)}

    # -- rescan -----------------------------------------------------------
    def _scan_files(self, folder, skip_trash=False):
        folder = Path(folder)
        if not folder.is_dir():
            return
        # Follow directory junctions/symlinks: this install's trees are
        # stitched together with junctions, and os.walk's default
        # (followlinks=False) lists a junction but never descends into
        # it -- every file behind one was invisible to rescan, so its
        # asset stayed 'missing' while the file sat in the tree serving
        # happily via /library-file/. The resolved-directory guard
        # keeps a junction loop from walking forever and keeps a tree
        # reachable under two spellings from being hashed twice.
        seen_dirs = set()
        for directory, dirs, files in os.walk(folder, followlinks=True):
            real = os.path.realpath(directory)
            if real in seen_dirs:
                dirs[:] = []
                continue
            seen_dirs.add(real)
            dirs[:] = [d for d in dirs if d != '__pycache__'
                       and not (skip_trash and Path(directory) == self.root
                                and d == 'trash')]
            for name in files:
                candidate = Path(directory) / name
                if candidate == self.db_path or \
                        candidate.suffix.lower() in ('.db', '.db-wal',
                                                     '.db-shm', '.partial'):
                    continue
                if is_media(candidate):
                    yield candidate

    def rescan(self, extra_folder=None, mode='index', character=None,
               scan_roots=None):
        """Reconcile the index with disk: adopt, re-link, mark vanished.

        Scans the library root always; ``scan_roots`` names additional
        trees reconciled in place (the Studio workspaces root, where
        job outputs live -- their locations were recorded under the
        pre-separation data root and a library-only walk could never
        heal them after the move). ``extra_folder`` is adopted in
        place (mode='index') or copied into the taxonomy (mode=
        'consolidate', originals untouched). This one function backs
        the app button, the remote API and the Space gallery.
        """
        if mode not in ('index', 'consolidate'):
            raise ValueError("mode must be 'index' or 'consolidate'")
        counts = {'adopted': 0, 'relinked': 0, 'seen': 0, 'vanished': 0,
                  'errors': 0}
        seen_paths = set()

        def visit(path, root_label, adopt_metadata=None):
            try:
                before = self.find_by_hash(hash_file(path))
                before_paths = set()
                if before is not None:
                    before_paths = {
                        canonical_path(l['path']) for l in
                        self.get_asset(before['id'])['locations']
                        if l['present']}
                asset, new = self.index_file(path, root_label,
                                             adopt_metadata)
                seen_paths.add(canonical_path(path))
                counts['seen'] += 1
                if new:
                    counts['adopted'] += 1
                elif before is not None and \
                        canonical_path(path) not in before_paths:
                    counts['relinked'] += 1
            except Exception:
                counts['errors'] += 1

        for path in self._scan_files(self.root, skip_trash=True):
            visit(path, 'library')
        for scan_root in scan_roots or []:
            scan_root = Path(scan_root)
            if not scan_root.is_dir() or \
                    canonical_path(scan_root) == canonical_path(self.root):
                continue
            for path in self._scan_files(scan_root):
                visit(path, 'studio-data')
        if extra_folder:
            extra = Path(extra_folder)
            if not extra.is_dir():
                raise ValueError('Import folder not found')
            for path in self._scan_files(extra):
                if mode == 'consolidate':
                    try:
                        known = self.find_by_hash(hash_file(path))
                        if known is not None:
                            self.index_file(path, 'external')
                            seen_paths.add(str(path))
                            counts['seen'] += 1
                            continue
                        staged = (self.root / 'library' / 'inbox'
                                  / path.name)
                        staged.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path, staged)
                        self.ingest_file(staged, path.name,
                                         {'character': character})
                        counts['adopted'] += 1
                        counts['seen'] += 1
                    except Exception:
                        counts['errors'] += 1
                else:
                    visit(path, 'external')
        with self._lock:
            conn = self._connect()
            rows = conn.execute(
                'SELECT id,asset_id,path FROM locations WHERE present=1'
            ).fetchall()
            for row in rows:
                if canonical_path(row['path']) not in seen_paths and \
                        not Path(row['path']).is_file():
                    conn.execute('UPDATE locations SET present=0 WHERE id=?',
                                 (row['id'],))
                    counts['vanished'] += 1
            conn.execute(
                "UPDATE assets SET state='missing' WHERE state='active' "
                'AND id NOT IN (SELECT asset_id FROM locations '
                'WHERE present=1)')
            conn.commit()
        return counts

    # -- operations (index-first, always) ---------------------------------
    def update_asset(self, asset_id, fields):
        updates = {k: fields[k] for k in _EDITABLE if k in fields}
        if not updates:
            raise ValueError('No editable fields supplied')
        with self._lock:
            conn = self._connect()
            self.get_asset(asset_id)  # raises when unknown
            assignments = ','.join(f'{key}=?' for key in updates)
            conn.execute(f'UPDATE assets SET {assignments},updated_at=? '
                         'WHERE id=?',
                         (*updates.values(), time.time(), asset_id))
            self._sync_fts(conn, asset_id)
            conn.commit()
            return self.get_asset(asset_id)

    def _primary_location(self, asset):
        for location in asset['locations']:
            if location['present']:
                return Path(location['path'])
        raise ValueError('Asset has no file on disk')

    def move_asset(self, asset_id, character=None, new_name=None):
        with self._lock:
            asset = self.get_asset(asset_id)
            source = self._primary_location(asset)
            target = self.taxonomy_path(
                character or asset.get('character'), asset['kind'],
                new_name or source.name, asset.get('dataset'))
            if target != source:
                shutil.move(str(source), str(target))
                conn = self._connect()
                conn.execute('UPDATE locations SET path=? WHERE asset_id=? '
                             'AND path=?', (canonical_path(target), asset_id,
                                            str(source)))
                if character:
                    conn.execute('UPDATE assets SET character=? WHERE id=?',
                                 (safe_segment(character), asset_id))
                conn.commit()
            return self.get_asset(asset_id)

    def trash_asset(self, asset_id):
        """Stage one of two-stage delete: file to trash/, index marked."""
        with self._lock:
            asset = self.get_asset(asset_id)
            if asset['state'] == 'trashed':
                return asset
            source = self._primary_location(asset)
            stored = self.root / 'trash' / f"{asset_id}_{source.name}"
            counter = 2
            while stored.exists():
                stored = self.root / 'trash' / \
                    f"{asset_id}_{source.stem} ({counter}){source.suffix}"
                counter += 1
            shutil.move(str(source), str(stored))
            conn = self._connect()
            conn.execute("UPDATE assets SET state='trashed',updated_at=? "
                         'WHERE id=?', (time.time(), asset_id))
            conn.execute('UPDATE locations SET path=?,present=1 WHERE '
                         'asset_id=? AND path=?',
                         (canonical_path(stored), asset_id, str(source)))
            conn.commit()
            return self.get_asset(asset_id)

    def restore_asset(self, asset_id):
        with self._lock:
            asset = self.get_asset(asset_id)
            if asset['state'] != 'trashed':
                return asset
            stored = self._primary_location(asset)
            target = self.taxonomy_path(asset.get('character'),
                                        asset['kind'], stored.name.split(
                                            '_', 1)[-1],
                                        asset.get('dataset'))
            shutil.move(str(stored), str(target))
            conn = self._connect()
            conn.execute("UPDATE assets SET state='active',updated_at=? "
                         'WHERE id=?', (time.time(), asset_id))
            conn.execute('UPDATE locations SET path=? WHERE asset_id=? '
                         'AND path=?', (canonical_path(target), asset_id,
                                        str(stored)))
            conn.commit()
            return self.get_asset(asset_id)

    def purge_asset(self, asset_id):
        """Stage two: explicit hard delete of file(s) + index rows."""
        with self._lock:
            asset = self.get_asset(asset_id)
            for location in asset['locations']:
                path = Path(location['path'])
                try:
                    if path.is_file():
                        path.unlink()
                except OSError:
                    pass
            conn = self._connect()
            conn.execute('DELETE FROM locations WHERE asset_id=?',
                         (asset_id,))
            conn.execute('DELETE FROM assets_fts WHERE rowid=?', (asset_id,))
            conn.execute('DELETE FROM assets WHERE id=?', (asset_id,))
            conn.commit()
            return {'ok': True, 'id': asset_id, 'purged': True}

    def list_assets(self, character=None, kind=None, keeper_status=None,
                    dataset=None, state=None, search=None, limit=100,
                    offset=0):
        clauses, params = [], []
        if search:
            clauses.append('id IN (SELECT rowid FROM assets_fts '
                           'WHERE assets_fts MATCH ?)')
            params.append(search)
        for column, value in (('character', character), ('kind', kind),
                              ('keeper_status', keeper_status),
                              ('dataset', dataset), ('state', state)):
            if value is not None:
                clauses.append(f'{column}=?')
                params.append(value)
        where = (' WHERE ' + ' AND '.join(clauses)) if clauses else ''
        with self._lock:
            conn = self._connect()
            total = conn.execute(f'SELECT COUNT(*) FROM assets{where}',
                                 params).fetchone()[0]
            rows = conn.execute(
                f'SELECT * FROM assets{where} ORDER BY id DESC LIMIT ? '
                'OFFSET ?', (*params, int(limit), int(offset))).fetchall()
            assets = [self._asset_dict(r) for r in rows]
            # Enrich with the primary present location so renderers (app
            # panel, Space gallery) can show the file without a second
            # query per asset. `rel_path` is root-relative (posix) and is
            # what the /library-file/ route serves.
            if assets:
                ids = [a['id'] for a in assets]
                marks = ','.join('?' * len(ids))
                best = {}
                for loc in conn.execute(
                        'SELECT asset_id,path FROM locations WHERE '
                        f'asset_id IN ({marks}) AND present=1 '
                        'ORDER BY id', ids):
                    best.setdefault(loc['asset_id'], loc['path'])
                for asset in assets:
                    path = best.get(asset['id'])
                    asset['path'] = path
                    asset['rel_path'] = None
                    if path:
                        try:
                            asset['rel_path'] = Path(path).resolve().relative_to(
                                self.root.resolve()).as_posix()
                        except ValueError:
                            asset['rel_path'] = None
            return {'total': total, 'assets': assets}

    def summary(self, limit=200):
        """Compact index snapshot for sync payloads (PR #23).

        This is what /api/state carries and what the Space Sync saves:
        counts/facets plus the newest `limit` assets (each enriched with
        its primary path by list_assets). The Space gallery renders THIS
        — the gallery is the index, rendered — so it can never drift
        from what is actually filed.
        """
        with self._lock:
            conn = self._connect()
            def counts(column):
                return {row[0] or '': row[1] for row in conn.execute(
                    f'SELECT {column},COUNT(*) FROM assets GROUP BY {column}')}
            characters = sorted(k for k in counts('character') if k)
            datasets = sorted(k for k in counts('dataset') if k)
            result = self.list_assets(limit=int(limit), offset=0)
            return {'info': self.info(), 'total': result['total'],
                    'by_kind': counts('kind'),
                    'by_character': counts('character'),
                    'by_state': counts('state'),
                    'characters': characters, 'datasets': datasets,
                    'assets': result['assets']}


# -- process-wide default instance ---------------------------------------
_instances = {}
_instances_lock = threading.Lock()


def default_library():
    """The library for this process, rooted per studio_config."""
    from studio_config import paths
    root = Path(paths().resolved_library_root)
    with _instances_lock:
        library = _instances.get(root)
        if library is None:
            library = _instances[root] = Library(root)
        return library


def init_default():
    """Backend startup hook: deployment creates the DB. Never raises."""
    if not enabled():
        return None
    try:
        return default_library().init()
    except Exception:
        return None


def index_job_output(row, output, media=None):
    """Completion hook: hash + index a finished job's output file.

    Mirrors the audit gate's contract: never raises, never fails the
    job. Success sets row['library']; failure sets row['library_error'].
    """
    if not enabled():
        return row
    try:
        if row.get('status') != 'completed' or not output:
            return row
        settings = row.get('settings') or {}
        metadata = {
            'source_job_id': row.get('id'),
            'character': (row.get('identity_profile')
                          or settings.get('identity_profile')
                          or settings.get('character_profile')
                          or settings.get('character')),
            'prompt': (settings.get('user_prompt')
                       or settings.get('prompt')),
        }
        library = default_library()
        library.init()
        asset, _new = library.index_file(
            output, 'studio-data', metadata, probe=False)
        if media:
            with library._lock:
                conn = library._connect()
                conn.execute(
                    'UPDATE assets SET width=COALESCE(width,?),'
                    'height=COALESCE(height,?),'
                    'duration_seconds=COALESCE(duration_seconds,?),'
                    'size_bytes=COALESCE(size_bytes,?) WHERE id=?',
                    (media.get('width'), media.get('height'),
                     media.get('duration_seconds'),
                     media.get('file_size_bytes'), asset['id']))
                if media.get('audit') is not None:
                    conn.execute(
                        'UPDATE assets SET audit_flags=? WHERE id=?',
                        (json.dumps(media['audit']), asset['id']))
                conn.commit()
        row['library'] = {'asset_id': asset['id'],
                          'sha256': asset['sha256']}
    except Exception as exc:
        row['library_error'] = str(exc)
    return row
