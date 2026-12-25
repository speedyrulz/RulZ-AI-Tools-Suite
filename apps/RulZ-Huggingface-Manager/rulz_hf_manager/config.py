"""Persistent user settings (token, download folder, UI preferences)."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .platform_utils import IS_WINDOWS, config_dir, default_download_dir

LOOKS = ('old', 'new')  # the values of Settings.ui


@dataclass
class Settings:
    token: str = ''
    download_dir: str = ''
    dark_mode: str = 'dark'  # 'dark' | 'light' ('auto', from older versions, follows the system)
    look_chosen: bool = False  # False until the first-start "Choose your look" dialog was answered
    ui: str = 'old'  # 'old' | 'new': the new look (1.14.0 preview). Left out of the file while it is 'old'
    show_hidden: bool = True
    repo_dates: bool = True  # fill in each repo file's "Updated" date after the list shows (one more listing)
    page_size: int = 100
    alerts: bool = True  # a Windows notification when a transfer finishes or fails (shown by the tray icon)
    keep_awake: bool = True  # no automatic sleep while the app itself transfers something (Windows)
    host: str = '127.0.0.1'
    port: int = 8765
    favorites: list[dict] = field(default_factory=list)  # [{"kind": "model", "id": "user/name"}]
    recent: list[dict] = field(default_factory=list)
    # vast.ai
    vast_api_key: str = ''  # empty: VAST_API_KEY or the key the vastai CLI saved
    ssh_key: str = ''  # empty: ssh's own defaults (~/.ssh/id_ed25519, id_rsa...)
    vast_conn: dict = field(default_factory=dict)  # the attached instance (see vast.Conn)
    vast_recent_dests: list[str] = field(default_factory=list)
    vast_layout: str = 'keep'
    vast_cache_dest: str = ''  # the user's own folder for the cache layout, when the last one went there
    vast_kits: list[dict] = field(default_factory=list)  # setup kits (see kits.py)
    # Save from the instance: a token that can write to little, used there instead of ``token`` when set
    vast_upload_token: str = ''
    vast_upload_target: dict = field(default_factory=dict)  # the last one: {"kind": ..., "repo": ..., "folder": ...}

    def effective_download_dir(self) -> Path:
        return Path(self.download_dir).expanduser() if self.download_dir else default_download_dir()

    def is_favorite(self, kind: str, repo_id: str) -> bool:
        return any(f.get('kind') == kind and f.get('id') == repo_id for f in self.favorites)

    def toggle_favorite(self, kind: str, repo_id: str) -> bool:
        with _lock:  # rename_ref and drop_ref change the same lists from a worker thread
            if self.is_favorite(kind, repo_id):
                self.favorites = [f for f in self.favorites if not (f.get('kind') == kind and f.get('id') == repo_id)]
                save()
                return False
            self.favorites = [*self.favorites, {'kind': kind, 'id': repo_id}]
            save()
            return True

    def add_recent(self, kind: str, repo_id: str) -> None:
        entry = {'kind': kind, 'id': repo_id}
        with _lock:
            recent = ([entry] + [r for r in self.recent if r != entry])[:12]
            if recent == self.recent:  # already first: the browse page opens often, and each save rewrites the file
                return
            self.recent = recent
            save()

    def rename_ref(self, kind: str, old_id: str, new_id: str) -> None:
        """A repo got a new id: its favorite and recent entries follow it, in place."""
        self._replace_ref(kind, old_id, {'kind': kind, 'id': new_id})

    def drop_ref(self, kind: str, repo_id: str) -> None:
        """A repo was deleted: it leaves the favorites and the recent list."""
        self._replace_ref(kind, repo_id, None)

    def _replace_ref(self, kind: str, repo_id: str, entry: dict | None) -> None:
        def changed(items: list[dict]) -> list[dict]:
            out: list[dict] = []
            for item in items:
                if item.get('kind') == kind and item.get('id') == repo_id:
                    if entry is None or entry in out:
                        continue
                    item = dict(entry)
                elif item == entry and item in out:  # the new id was listed too: once is enough
                    continue
                out.append(item)
            return out

        with _lock:
            favorites, recent = changed(self.favorites), changed(self.recent)
            if favorites == self.favorites and recent == self.recent:
                return
            self.favorites, self.recent = favorites, recent
            save()


# Reentrant: a caller may hold it around a check, a change and save() as one step (vast.save_attached_if). It guards
# this process only: two app processes writing the same file are not coordinated.
_lock = threading.RLock()
_settings: Settings | None = None
_unread = False  # the settings file existed but could not be read at start


def lock() -> threading.RLock:
    """The lock save() holds while it writes: hold it around a read, a change and save() to make them one step."""
    return _lock


def settings_path() -> Path:
    return config_dir() / 'settings.json'


def get() -> Settings:
    global _settings
    if _settings is None:
        _settings = _load()
    return _settings


def _load() -> Settings:
    path = settings_path()
    if not path.exists():
        return Settings()
    global _unread
    raw = None
    for attempt in range(3):  # a virus scanner may hold the file for a moment
        try:
            raw = path.read_bytes()
            break
        except OSError:
            time.sleep(0.2 * (attempt + 1))
    if raw is None:
        _unread = True  # save() keeps this file aside before writing over it
        return Settings()
    try:
        # Bytes: json finds out UTF-8 (with or without Notepad's BOM) and UTF-16 (PowerShell) itself. Any other
        # encoding raises UnicodeDecodeError, a ValueError: a damaged file like any other.
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError('not a JSON object')
    except ValueError:
        # Damaged: start with defaults, but keep the file aside. The next save() would otherwise overwrite it,
        # and the token, keys and favorites in it would be gone for good.
        try:
            path.replace(aside(path, 'broken'))
        except OSError:
            _unread = True  # could not move it aside (held open?): save() must keep it before writing
        return Settings()
    known = {f.name: f for f in fields(Settings)}
    defaults = Settings()
    values = {}
    for k, v in data.items():
        if k in known and isinstance(v, type(getattr(defaults, k))):  # a wrong type falls back to the default
            values[k] = v
    # The pages read these items without a check of their own: a wrong one, from an edit by hand, stopped every page.
    for k in ('favorites', 'recent'):
        if k in values:
            values[k] = [x for x in values[k] if isinstance(x, dict)
                         and all(isinstance(x.get(part), str) and x[part] for part in ('kind', 'id'))]
    if 'vast_recent_dests' in values:
        values['vast_recent_dests'] = [x for x in values['vast_recent_dests'] if isinstance(x, str) and x]
    if values.get('ui') not in (None, *LOOKS):  # an unknown look: the old one
        del values['ui']
    return Settings(**values)


def aside(path: Path, why: str) -> Path:
    """Where a file that cannot be used is kept."""
    return path.with_name(f'{path.name}.{why}-{time.strftime("%Y%m%d-%H%M%S")}')


def write_private(path: Path, text: str, sure: bool = False) -> None:
    """Write a file of the settings folder in one step (whoever reads it gets the old one or the new one), readable by
    this user only. ``sure``: it survives a power cut from then on."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    if IS_WINDOWS:
        tmp.write_text(text, encoding='utf-8')
    else:
        # Created private (settings.json holds the HF token and the vast.ai key): never readable by others, not even
        # for the moment between writing and a later chmod.
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
        os.chmod(tmp, 0o600)  # an older temp file may have had wider permissions
    if sure:  # before it takes the place of the old one: else there is a moment in which neither is on the disk
        with tmp.open('r+b') as f:
            os.fsync(f.fileno())
    for attempt in range(5):  # another program (virus scanner, backup, editor) may hold the file for a moment
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.25)


def save() -> None:
    global _unread
    settings = get()
    path = settings_path()
    with _lock:
        if _unread and path.exists():  # never read at start: keep it rather than overwrite it with defaults
            backup = aside(path, 'unread')
            try:
                path.replace(backup)
            except OSError:
                shutil.copy2(path, backup)  # replace fails while another process holds the file; if this fails too,
                # the OSError propagates and nothing is written over the original
        _unread = False
        data = asdict(settings)
        if data.get('ui') == 'old':  # the default look is not written, so older versions read the file unchanged
            del data['ui']
        write_private(path, json.dumps(data, indent=2))
