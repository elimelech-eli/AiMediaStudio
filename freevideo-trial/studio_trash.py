"""Physical trash for Studio media: delete moves, never destroys.

Deleting a finished job used to ``shutil.rmtree`` its folder, so one
misclick (or a bulk gallery clear) permanently lost keepers. Now the
folder is moved into ``<studio-data>/trash/items/<id>`` and recorded in
``<studio-data>/trash/index.json`` with its original path, deletion time
and size. Items can be restored to their original location (name
collisions are suffixed, never overwritten) or purged explicitly:
per-item, empty-trash, or automatically once they are older than the
retention window (``retention_days`` setting, default 30, 0 = never).

Workspace assets already soft-delete as a manifest state in
``workspace_store`` (their files stay under stable IDs for snapshots);
this module covers the standalone job folders that were the remaining
permanent-delete path. Stdlib only, same link/reparse paranoia as
``studio_admin.delete_job``.
"""
import json, os, re, shutil, stat, time, uuid
from pathlib import Path

DEFAULT_RETENTION_DAYS = 30
_ID = re.compile(r'[0-9a-f]{32}')


def trash_dir(data_root):
    return Path(data_root) / 'trash'


def items_dir(data_root):
    return trash_dir(data_root) / 'items'


def _index_path(data_root):
    return trash_dir(data_root) / 'index.json'


def _settings_path(data_root):
    return trash_dir(data_root) / 'settings.json'


def _load_index(data_root):
    try:
        rows = json.loads(_index_path(data_root).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    return rows if isinstance(rows, list) else []


def _save_index(data_root, rows):
    from studio_files import atomic_json
    atomic_json(_index_path(data_root), rows)


def get_settings(data_root):
    try:
        value = json.loads(_settings_path(data_root).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        value = {}
    days = value.get('retention_days', DEFAULT_RETENTION_DAYS) if isinstance(value, dict) else DEFAULT_RETENTION_DAYS
    if isinstance(days, bool) or not isinstance(days, int) or not 0 <= days <= 3650:
        days = DEFAULT_RETENTION_DAYS
    return {'retention_days': days}


def update_settings(data_root, value):
    if not isinstance(value, dict) or 'retention_days' not in value:
        raise ValueError('retention_days is required')
    days = value['retention_days']
    if isinstance(days, bool) or not isinstance(days, int) or not 0 <= days <= 3650:
        raise ValueError('retention_days must be a whole number of days between 0 and 3650 (0 = never auto-purge)')
    settings = {'retention_days': days}
    from studio_files import atomic_json
    trash_dir(data_root).mkdir(parents=True, exist_ok=True)
    atomic_json(_settings_path(data_root), settings)
    return settings


def _reject_link(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 1024):
        raise ValueError('Cannot trash an item containing a filesystem link')


def _size_of(path):
    if path.is_file():
        return path.stat().st_size
    total = 0
    for directory, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            try:
                total += (Path(directory) / name).stat().st_size
            except OSError:
                pass
    return total


def _validate_tree(folder):
    _reject_link(folder)
    if folder.is_dir():
        for directory, dirs, files in os.walk(folder, followlinks=False):
            for name in dirs + files:
                _reject_link(Path(directory) / name)


def trash_path(data_root, source, kind=None):
    """Move a file or folder into trash; returns its index entry."""
    source = Path(source)
    if not source.exists() and not source.is_symlink():
        raise ValueError('Item not found')
    _validate_tree(source)
    size = _size_of(source)
    entry_id = uuid.uuid4().hex
    items = items_dir(data_root)
    items.mkdir(parents=True, exist_ok=True)
    target = items / entry_id
    if target.exists():
        raise ValueError('Trash collision; try again')
    shutil.move(str(source), str(target))
    entry = {'id': entry_id, 'name': source.name, 'original_path': str(source),
             'deleted_at': time.time(), 'size': size, 'kind': kind or ('folder' if target.is_dir() else 'file')}
    rows = _load_index(data_root)
    rows.append(entry)
    _save_index(data_root, rows)
    return entry


def list_items(data_root):
    purge_expired(data_root)
    rows = _load_index(data_root)
    items = items_dir(data_root)
    live = [row for row in rows if isinstance(row, dict) and _ID.fullmatch(str(row.get('id', ''))) and (items / row['id']).exists()]
    if len(live) != len(rows):
        _save_index(data_root, live)
    return sorted(live, key=lambda row: row.get('deleted_at', 0), reverse=True)


def _entry(data_root, entry_id):
    if not isinstance(entry_id, str) or not _ID.fullmatch(entry_id):
        raise ValueError('Invalid trash item ID')
    for row in _load_index(data_root):
        if isinstance(row, dict) and row.get('id') == entry_id:
            return row
    raise ValueError('Trash item not found')


def _free_destination(original):
    """Original location, or a suffixed variant; never an existing path."""
    if not original.exists():
        return original
    if original.is_dir() or not original.suffix:
        candidate = original.with_name(original.name + ' (restored)')
        counter = 2
        while candidate.exists():
            candidate = original.with_name(f'{original.name} (restored {counter})')
            counter += 1
        return candidate
    candidate = original.with_name(f'{original.stem} (restored){original.suffix}')
    counter = 2
    while candidate.exists():
        candidate = original.with_name(f'{original.stem} (restored {counter}){original.suffix}')
        counter += 1
    return candidate


def restore_item(data_root, entry_id):
    entry = _entry(data_root, entry_id)
    stored = items_dir(data_root) / entry_id
    if not stored.exists():
        raise ValueError('Trash item file is missing')
    original = Path(entry['original_path'])
    destination = _free_destination(original)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(stored), str(destination))
    rows = [row for row in _load_index(data_root) if not (isinstance(row, dict) and row.get('id') == entry_id)]
    _save_index(data_root, rows)
    return {'ok': True, 'id': entry_id, 'restored_to': str(destination)}


def _remove_stored(data_root, entry_id):
    stored = items_dir(data_root) / entry_id
    if stored.is_symlink() or not stored.exists():
        stored.unlink(missing_ok=True)
        return
    _validate_tree(stored)
    if stored.is_dir():
        shutil.rmtree(stored)
    else:
        stored.unlink()


def purge_item(data_root, entry_id):
    _entry(data_root, entry_id)
    _remove_stored(data_root, entry_id)
    rows = [row for row in _load_index(data_root) if not (isinstance(row, dict) and row.get('id') == entry_id)]
    _save_index(data_root, rows)
    return {'ok': True, 'id': entry_id, 'purged': True}


def purge_all(data_root):
    rows = _load_index(data_root)
    count = 0
    for row in list(rows):
        if isinstance(row, dict) and _ID.fullmatch(str(row.get('id', ''))):
            _remove_stored(data_root, row['id'])
            count += 1
    _save_index(data_root, [])
    return {'ok': True, 'purged': count}


def purge_expired(data_root, now=None):
    """Auto-purge items older than the retention window; 0 days = never."""
    days = get_settings(data_root)['retention_days']
    if not days:
        return 0
    cutoff = (time.time() if now is None else now) - days * 86400
    expired = [row['id'] for row in _load_index(data_root)
               if isinstance(row, dict) and _ID.fullmatch(str(row.get('id', '')))
               and isinstance(row.get('deleted_at'), (int, float)) and row['deleted_at'] < cutoff]
    for entry_id in expired:
        try:
            purge_item(data_root, entry_id)
        except (ValueError, OSError):
            pass
    return len(expired)
