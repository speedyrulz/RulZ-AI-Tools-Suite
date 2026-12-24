"""Settings, roots and the data folder (settings.json, index.sqlite, app.log)."""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import re
import stat
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from .headers import in_backup

Side = Literal['win', 'wsl']
RootKind = Literal['comfyui', 'trainer', 'llm', 'hf_cache', 'custom', 'downloads']
# 'downloads' (0.10.0) is the in-memory Downloads inbox root only: it is never saved in roots, so it is not here (a
# saved root with that kind loads as 'custom')
ROOT_KINDS = ('comfyui', 'trainer', 'llm', 'hf_cache', 'custom')
INBOX_KIND = 'downloads'
IS_WINDOWS = sys.platform.startswith('win')


@dataclass
class Root:
    id: str  # stable slug, e.g. 'wsl-comfyui', 'win-llm', 'custom-1'
    label: str  # 'ComfyUI models (WSL)'
    side: Side
    path: str  # Windows path for 'win', POSIX path inside the distro for 'wsl'
    kind: RootKind
    enabled: bool = True
    detected: bool = True  # False for ones the user added

    @classmethod
    def from_dict(cls, d) -> 'Root | None':
        if not isinstance(d, dict):
            return None
        rid, path, side = d.get('id'), d.get('path'), d.get('side')
        if not (isinstance(rid, str) and rid and isinstance(path, str) and path and side in ('win', 'wsl')):
            return None
        kind = d.get('kind') if d.get('kind') in ROOT_KINDS else 'custom'
        return cls(id=rid, label=str(d.get('label') or rid), side=side, path=path, kind=kind,
                   enabled=bool(d.get('enabled', True)), detected=bool(d.get('detected', True)))


@dataclass
class WorkflowFolder:
    """A folder of ComfyUI workflow files that the app reads (0.7.0). Not a model folder: the model scan never walks it."""
    id: str  # 'wf-<n>', stable like the root ids
    label: str
    side: Side
    path: str
    enabled: bool = True
    detected: bool = True  # False for ones the user added

    @classmethod
    def from_dict(cls, d) -> 'WorkflowFolder | None':
        if not isinstance(d, dict):
            return None
        fid, path, side = d.get('id'), d.get('path'), d.get('side')
        if not (isinstance(fid, str) and fid and isinstance(path, str) and path and side in ('win', 'wsl')):
            return None
        return cls(id=fid, label=str(d.get('label') or fid), side=side, path=path,
                   enabled=bool(d.get('enabled', True)), detected=bool(d.get('detected', True)))


@dataclass
class Settings:
    host: str = '127.0.0.1'
    port: int = 8785
    dark: bool = True
    wsl_distro: str = ''  # '' = detect (the distro that holds a ComfyUI folder, else the default one)
    roots: list[Root] = field(default_factory=list)  # empty = run sources.detect_roots() on first start
    hash_auto: bool = True  # hash new or changed files after each scan
    civitai_auto: bool = False  # look up every hashed file on Civitai (sends only the SHA-256)
    holding_days: int = 30  # held (deleted) files are removed for good after this many days at a start; 0 = never
    auto_rescan_minutes: int = 0  # rescan the folders that are on every N minutes; 0 = off; allowed 0 or 5..1440
    verify_days: int = 0  # disk health re-check: start one every N days; 0 = never; allowed 0 or 1..365
    verify_budget_gb: int = 200  # ... reading at most about this many GB per run; allowed 10..100000
    civitai_previews: bool = False  # download Civitai preview pictures into the app's data folder (never next to models)
    civitai_updates: bool = False  # 0.8.0: ask Civitai which newer versions exist (sends the Civitai model number only)
    workflow_folders: list[WorkflowFolder] = field(default_factory=list)  # ComfyUI workflow folders (0.7.0); never scanned for models
    inbox_path: str = ''  # 0.10.0: the Downloads inbox (a Windows folder); '' = off. Never one of the roots
    inbox_target_root: str = ''  # 0.10.0: id of the turned-on comfyui source the inbox suggests; '' = the only one
    backup_path: str = ''  # 0.16.0: the full path of the RulZ-Model-Backup folder on another drive; '' = off
    backup_id: str = ''  # 0.16.0: 32 hex, the id in that folder's marker file; both are set or both are ''
    ui: str = 'old'  # 0.12.0: the look of the page, 'old' or 'new' (the preview); left out of settings.json while 'old'


LOOKS = ('old', 'new')


def data_dir() -> Path:
    """%APPDATA%\\RulZ-Model-Library on Windows, ~/.config/rulz-model-library elsewhere; RULZ_ML_HOME overrides."""
    return _test_guard(_data_dir())


def _data_dir() -> Path:
    env = os.environ.get('RULZ_ML_HOME')
    if env:
        return Path(env)
    if IS_WINDOWS:
        return Path(os.environ.get('APPDATA') or Path.home() / 'AppData' / 'Roaming') / 'RulZ-Model-Library'
    return Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'rulz-model-library'


def _test_guard(folder: Path) -> Path:
    """While the test suite runs (RULZ_ML_TEST_ROOT, set by tests/conftest.py at import; never in a normal run):
    a data folder outside the test's temp folders is refused, even when a test undid its fixtures."""
    root = os.environ.get('RULZ_ML_TEST_ROOT')
    if root:
        p = os.path.normcase(os.path.realpath(str(folder)))
        r = os.path.normcase(os.path.realpath(root)).rstrip('\\/')
        if p != r and not p.startswith(r + os.sep):
            raise RuntimeError('Test run: the data folder %s is outside the test folders.' % folder)
    return folder


def settings_path(folder: Path | None = None) -> Path:
    return (Path(folder) if folder else data_dir()) / 'settings.json'


def index_path(folder: Path | None = None) -> Path:
    return (folder or data_dir()) / 'index.sqlite'


def log_path(folder: Path | None = None) -> Path:
    return (folder or data_dir()) / 'app.log'


def settings_to_dict(s: Settings) -> dict:
    d = asdict(s)
    if d.get('ui') == 'old':  # 0.12.0: written only when the new look is chosen
        del d['ui']
    return d


def _bad_backup(path, backup_id) -> str:
    """The name of the backup setting that cannot be used ('' = both can): backup_path is a full local path that ends in
    the backup folder's name, backup_id 32 hex digits."""
    if not isinstance(path, str) or not os.path.isabs(path) or path.startswith(('\\\\', '//')) or \
            not in_backup(os.path.basename(path)):
        return 'backup_path'
    if not isinstance(backup_id, str) or not re.fullmatch(r'[0-9a-f]{32}', backup_id):
        return 'backup_id'
    return ''


def _check_settings(data, dupes: list[str] | None = None) -> tuple[Settings, list[str]]:
    """Settings from a JSON object, and the names of the known keys whose value the app does not accept. Each such
    field falls back to its default, except holding_days, which becomes 0 (never): an unreadable number of days must
    not turn the permanent removal on. Unknown and absent keys are fine. A repeated folder id is dropped (the first
    one stays) and is not a problem; when `dupes` is given the dropped ids are added to it."""
    s = Settings()
    bad: list[str] = []
    if not isinstance(data, dict):
        return s, bad
    for name in ('host', 'wsl_distro', 'inbox_path', 'inbox_target_root'):
        if name in data:
            if isinstance(data[name], str):
                setattr(s, name, data[name])
            else:
                bad.append(name)
    if data.get('backup_path') or data.get('backup_id'):  # 0.16.0: both good, or off
        why = _bad_backup(data.get('backup_path'), data.get('backup_id'))
        if why:
            bad.append(why)
        else:
            s.backup_path, s.backup_id = data['backup_path'], data['backup_id']
    if 'ui' in data:  # 0.12.0
        if data['ui'] in LOOKS:
            s.ui = data['ui']
        else:
            bad.append('ui')
    if 'port' in data:
        p = data['port']
        if isinstance(p, int) and not isinstance(p, bool) and 0 < p < 65536:
            s.port = p
        else:
            bad.append('port')
    for name in ('dark', 'hash_auto', 'civitai_auto', 'civitai_previews', 'civitai_updates'):
        if name in data:
            if isinstance(data[name], bool):
                setattr(s, name, data[name])
            else:
                bad.append(name)
    if 'holding_days' in data:
        days = data['holding_days']
        if isinstance(days, int) and not isinstance(days, bool) and 0 <= days <= 36500:
            s.holding_days = days
        else:
            s.holding_days = 0
            bad.append('holding_days')
    if 'auto_rescan_minutes' in data:
        mins = data['auto_rescan_minutes']
        if isinstance(mins, int) and not isinstance(mins, bool) and (mins == 0 or 5 <= mins <= 1440):
            s.auto_rescan_minutes = mins
        else:  # falls back to off; an invalid field, never a settings "problem"
            bad.append('auto_rescan_minutes')
    if 'verify_days' in data:
        days = data['verify_days']
        if isinstance(days, int) and not isinstance(days, bool) and 0 <= days <= 365:
            s.verify_days = days
        else:  # falls back to never; an invalid field, never a settings "problem"
            bad.append('verify_days')
    if 'verify_budget_gb' in data:
        gb = data['verify_budget_gb']
        if isinstance(gb, int) and not isinstance(gb, bool) and 10 <= gb <= 100000:
            s.verify_budget_gb = gb
        else:
            bad.append('verify_budget_gb')
    if 'roots' in data:
        items = data['roots']
        if not isinstance(items, list):
            items = []
            bad.append('roots')
        roots = []
        seen = set()
        rejected = False
        for item in items:
            r = Root.from_dict(item)
            if r is None:
                rejected = True
            elif r.id not in seen:  # a repeated id is dropped, as before
                seen.add(r.id)
                roots.append(r)
            elif dupes is not None and r.id not in dupes:
                dupes.append(r.id)
        if rejected and 'roots' not in bad:
            bad.append('roots')
        s.roots = roots
    if 'workflow_folders' in data:  # read like roots: a damaged entry is skipped and reported, a repeated id dropped
        items = data['workflow_folders']
        if not isinstance(items, list):
            items = []
            bad.append('workflow_folders')
        folders = []
        seen_wf = set()
        rejected = False
        for item in items:
            f = WorkflowFolder.from_dict(item)
            if f is None:
                rejected = True
            elif f.id not in seen_wf:
                seen_wf.add(f.id)
                folders.append(f)
            elif dupes is not None and f.id not in dupes:
                dupes.append(f.id)
        if rejected and 'workflow_folders' not in bad:
            bad.append('workflow_folders')
        s.workflow_folders = folders
    return s, bad


def settings_from_dict(data) -> Settings:
    """A wrong type for a field falls back to its default (holding_days to 0); unknown keys are ignored."""
    return _check_settings(data)[0]


READ_TRIES = 5
READ_RETRY_DELAY = 0.3  # 5 tries over about 1.5 s


@dataclass
class SettingsStatus:
    """How settings.json read at start. state: ok | missing | unreadable | damaged | invalid."""
    state: str = 'ok'
    detail: str = ''  # the error text
    invalid_fields: list[str] = field(default_factory=list)
    backup_at: float | None = None  # mtime of a clean settings.json.bak
    # settings.json.bak: 'none' (definitely not there), 'ok', 'damaged', 'invalid' or 'unreadable' (there, but it
    # could not be read now: held by another program, permission denied, ...)
    backup_state: str = 'none'
    # ids of folder entries dropped because an earlier entry had the same id (not a problem: only told to the user)
    duplicate_roots: list[str] = field(default_factory=list)

    @property
    def backup_exists(self) -> bool:
        return self.backup_state != 'none'

    @property
    def problem(self) -> bool:
        """The settings cannot be trusted at all: nothing may be written, scanned or removed in this run. A missing
        file while any backup file exists counts too (clean or not): a backup proves this is not a new install, and a
        first start would save the defaults (30 days) over it."""
        return (self.state in ('unreadable', 'damaged')
                or (self.state == 'invalid' and 'roots' in self.invalid_fields)
                or (self.state == 'missing' and (self.backup_at is not None or self.backup_exists)))

    @property
    def first_start(self) -> bool:
        """The automatic first-start detection (which saves by itself) may run: a clean file, or a missing one with no
        backup file at all. Never for an invalid file, which only the user's own action may rewrite."""
        return self.state == 'ok' or (self.state == 'missing' and not self.problem)


def backup_path(folder: Path | None = None) -> Path:
    return settings_path(folder).with_name('settings.json.bak')


def _read_bytes(path: Path) -> bytes:
    with open(path, 'rb') as f:
        return f.read()


def _parse(raw: bytes) -> tuple[Settings, SettingsStatus]:
    try:
        data = json.loads(raw.decode('utf-8-sig'))
    except ValueError as e:  # also UnicodeDecodeError
        return Settings(), SettingsStatus('damaged', detail=str(e))
    if not isinstance(data, dict):
        return Settings(), SettingsStatus('damaged', detail='not a JSON object')
    dupes: list[str] = []
    s, bad = _check_settings(data, dupes)
    if bad:
        return s, SettingsStatus('invalid', detail='values not accepted: %s' % ', '.join(bad), invalid_fields=bad,
                                 duplicate_roots=dupes)
    return s, SettingsStatus('ok', duplicate_roots=dupes)


def _read_file(path: Path) -> tuple[Settings, SettingsStatus, bytes | None]:
    """Settings, status and the raw bytes. 'missing' only from FileNotFoundError when no directory entry is there
    either; any other OSError (and a link whose target is missing) is retried and then 'unreadable' (a file that
    exists but cannot be opened must never count as missing)."""
    last: OSError | None = None
    for attempt in range(READ_TRIES):
        try:
            raw = _read_bytes(path)
        except FileNotFoundError as e:
            if last is None and not os.path.lexists(path):
                return Settings(), SettingsStatus('missing', detail=str(e)), None
            last = e  # it was there a moment ago: not certain enough to count as missing
        except OSError as e:
            last = e
        else:
            s, st = _parse(raw)
            return s, st, raw
        if attempt < READ_TRIES - 1:
            time.sleep(READ_RETRY_DELAY)
    return Settings(), SettingsStatus('unreadable', detail=str(last)), None


def _check_backup(folder: Path | None) -> tuple[str, tuple[Settings, bytes, float] | None]:
    """(backup_state, (settings, bytes, mtime) when it reads cleanly). Reads only. The file counts as there unless
    looking at it gives a definite FileNotFoundError and no directory entry is there (a link whose target is missing
    is there: it reads as unreadable)."""
    path = backup_path(folder)
    try:
        mtime = path.stat().st_mtime
        raw = _read_bytes(path)
    except FileNotFoundError:
        return ('unreadable' if os.path.lexists(path) else 'none'), None
    except OSError:
        return 'unreadable', None
    s, st = _parse(raw)
    if st.state != 'ok':
        return ('invalid' if st.state == 'invalid' else 'damaged'), None
    return 'ok', (s, raw, mtime)


def read_backup(folder: Path | None = None) -> tuple[Settings, bytes, float] | None:
    """The backup's settings, bytes and mtime when it reads cleanly (state ok), else None. Reads only."""
    return _check_backup(folder)[1]


def read_settings(folder: Path | None = None) -> tuple[Settings, SettingsStatus]:
    """Read settings.json and say how that went. No side effects: never moves or writes a file."""
    s, st, _raw = _read_file(settings_path(folder))
    st.backup_state, b = _check_backup(folder)
    st.backup_at = b[2] if b else None
    return s, st


def load_settings(folder: Path | None = None) -> Settings:
    """The settings only (defaults when the file is missing or cannot be read). Changes nothing on disk."""
    return read_settings(folder)[0]


def _free_name(path: Path, suffix: str) -> Path:
    """path with suffix, or with -2, -3 ... added when that name is taken (never overwrite a kept file)."""
    cand = path.with_name(path.name + suffix)
    n = 2
    while os.path.lexists(cand):
        cand = path.with_name('%s%s-%d' % (path.name, suffix, n))
        n += 1
    return cand


def _write_atomic(path: Path, raw: bytes) -> None:
    """Whole file or nothing: a temporary file next to it (flushed to disk), then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('%s.%d.tmp' % (path.name, os.getpid()))
    try:
        _write_synced(tmp, raw)
        _replace_retrying(tmp, path)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _write_synced(path: Path, raw: bytes) -> None:
    with open(path, 'wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def _replace_retrying(src: Path, dst: Path) -> None:
    for attempt in range(5):  # Windows refuses the replace while a scanner holds the file
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.1 * (attempt + 1))


def _write_backup(folder: Path | None, raw: bytes) -> None:
    try:
        _write_atomic(backup_path(folder), raw)
    except OSError:
        logging.getLogger(__name__).exception('could not write the settings backup')


def save_settings(s: Settings, folder: Path | None = None) -> None:
    """Write settings.json (temp file, fsync, replace), then settings.json.bak with the same content. A failed
    backup write is logged and does not fail the save."""
    raw = (json.dumps(settings_to_dict(s), indent=2) + '\n').encode('utf-8')
    _write_atomic(settings_path(folder), raw)
    _write_backup(folder, raw)


def ensure_backup(folder: Path | None = None) -> None:
    """On a start whose settings.json read cleanly: make settings.json.bak equal to it when it is missing or differs
    (settings are saved rarely, so the backup would otherwise not exist when it is needed)."""
    try:
        raw = _read_bytes(settings_path(folder))
    except OSError:
        return
    if _parse(raw)[1].state != 'ok':
        return
    try:
        if _read_bytes(backup_path(folder)) == raw:
            return
    except OSError:
        pass
    _write_backup(folder, raw)


def _replace_bad_file(folder: Path | None, raw: bytes) -> Path | None:
    """Write raw as the new settings.json and keep the old one as settings.json.broken-<time>. The new file is
    written to a temp file first, so there is never a moment without a settings.json (that would read as missing).
    Returns the kept file's path, or None when there was no settings.json to keep.

    A read-only settings.json (Windows) cannot be replaced, and a hard link kept of it shares its attributes, so that
    copy could not be removed again after a failure either. The attribute is therefore lifted first, before anything
    is made (a file whose attribute cannot be lifted is refused with ValueError, nothing changed), and put back on
    whichever file is left holding the old bytes."""
    path = settings_path(folder)
    lifted = _lift_or_refuse(path, 'The settings file')
    try:
        kept = _swap_in_settings(path, raw)
    except BaseException:
        if lifted:
            _set_readonly(path)  # nothing was swapped (the kept copy is already removed): as the user had the file
        raise
    if lifted and kept is not None:
        _set_readonly(kept)  # the kept copy is as the user had the file
    return kept


def _swap_in_settings(path: Path, raw: bytes) -> Path | None:
    """The swap of _replace_bad_file: temp file, the old file kept under the broken name (hard link, else a copy of
    its bytes), os.replace. A swap that fails (or is stopped by any exception) before the replace happened removes the
    kept copy again; one stopped after the replace keeps it (then it is the only copy of the old settings). The temp
    file is removed on every way out."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('%s.%d.new' % (path.name, os.getpid()))
    try:
        _write_synced(tmp, raw)
        kept: Path | None = _free_name(path, '.broken-%s' % time.strftime('%Y%m%d-%H%M%S'))
        try:
            os.link(path, kept)  # keep a copy under the broken name first; the replace below swaps in the new file
        except FileNotFoundError:
            kept = None  # no settings.json (missing, with a backup): nothing to keep aside
        except OSError:
            # no hard links here: copy the bytes (the bad file may be unreadable: then refuse, change nothing)
            try:
                old = _read_bytes(path)
            except FileNotFoundError:
                old = None  # this file system refused the link before looking: there is no settings.json to keep
            if old is None:
                kept = None
            else:
                try:
                    _write_new(kept, old)
                except FileExistsError:
                    raise  # not ours: never remove it
                except OSError:
                    try:
                        os.unlink(kept)
                    except OSError:
                        pass
                    raise
        try:
            _replace_retrying(tmp, path)
        except BaseException:  # any way out (also an interrupt): the callers restore the rest
            # Only a swap that did not happen takes the kept copy back. os.replace moves tmp away, so when tmp is gone
            # the new file is in place and the kept copy is the only copy of the old settings: it stays.
            if kept is not None and os.path.lexists(tmp):
                try:
                    os.unlink(kept)
                except OSError:
                    logging.getLogger(__name__).warning('could not remove %s again', kept)
            elif kept is not None:
                logging.getLogger(__name__).warning('the settings swap was stopped after the new file was in place; '
                                                    'the old settings are kept as %s', kept)
            raise
        return kept
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _lift_readonly(path: Path) -> bool:
    """Windows only: clear the read-only attribute of path. True when it was set and is cleared now; False when it
    was not set (or there is no file to look at). Raises OSError when it is set and could not be cleared."""
    if not IS_WINDOWS:
        return False
    try:
        mode = os.stat(path).st_mode
    except OSError:
        return False  # no file (or it cannot be looked at): nothing to lift; what follows goes as it would
    if mode & stat.S_IWRITE:
        return False
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    return True


def _lift_or_refuse(path: Path, what: str) -> bool:
    """_lift_readonly, or ValueError (nothing was changed) when the attribute is set and cannot be lifted: a copy
    kept as a hard link of a read-only file could not be removed again after a failed way out."""
    try:
        return _lift_readonly(path)
    except OSError as e:
        raise ValueError('%s (%s) is read-only, and that could not be changed (%s). Remove the read-only attribute '
                         'and try again. Nothing was changed.' % (what, path.name, e)) from e


def _set_readonly(path: Path) -> None:
    try:
        os.chmod(path, stat.S_IREAD)
    except OSError:
        logging.getLogger(__name__).warning('could not set the read-only attribute on %s again', path)


def _write_new(path: Path, raw: bytes) -> None:
    """Create path (it must not exist) with raw."""
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0), 0o644)
    with os.fdopen(fd, 'wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def settings_use_backup(folder: Path | None = None) -> Path:
    """The user's choice after a settings problem: the clean backup becomes settings.json (its exact bytes), the bad
    file is kept as settings.json.broken-<time>. Raises ValueError when there is no clean backup now."""
    b = read_backup(folder)
    if b is None:
        raise ValueError('There is no readable backup of the settings.')
    return _replace_bad_file(folder, b[1])


def settings_reset(folder: Path | None = None) -> Path:
    """The user's choice after a settings problem: a new settings.json that holds only "holding_days": 0 (folders are
    detected again at the next start; automatic removal stays off until the user sets the days). The bad file is
    kept as settings.json.broken-<time>.

    Any backup file (clean or not) is first copied to settings.json.bak.broken-<time>: a hard link (works even while
    another program holds the file on Windows), else a copy of its bytes. The backup itself keeps its own name, so
    whatever fails, the folder never ends up with neither file (that would read as a new install, which saves the
    30-day default). When no copy can be made, ValueError and nothing is changed. The next clean start replaces
    settings.json.bak by temp file + os.replace, which leaves a hard-linked copy with the old bytes.

    Read-only files (Windows): the attributes of settings.json.bak and settings.json are lifted before either copy is
    made (a hard link shares the attribute, and a read-only copy could not be removed after a failure); one that
    cannot be lifted refuses the reset with ValueError, nothing changed. Each attribute is put back as it was: on
    the backup (and so on its hard-linked copy) always; on settings.json, or on its kept copy after a swap that
    worked."""
    path, bak = settings_path(folder), backup_path(folder)
    raw = (json.dumps({'holding_days': 0}, indent=2) + '\n').encode('utf-8')
    lifted_bak = _lift_or_refuse(bak, 'The backup of the settings')
    try:
        lifted = _lift_or_refuse(path, 'The settings file')
        try:
            copy = _keep_backup_copy(folder)
            try:
                kept = _replace_bad_file(folder, raw)  # settings.json is writable now: nothing more to lift there
            except BaseException:
                if copy is not None:
                    try:
                        os.unlink(copy)  # before the backup's attribute goes back: a hard link shares it
                    except OSError:
                        logging.getLogger(__name__).warning('could not remove %s again', copy)
                raise
        except BaseException:
            if lifted:
                _set_readonly(path)  # nothing was swapped: as the user had the file
            raise
        if lifted and kept is not None:
            _set_readonly(kept)  # the kept copy is as the user had the file
    finally:
        if lifted_bak:
            _set_readonly(bak)
    if copy is not None:
        logging.getLogger(__name__).warning('settings reset: a copy of the settings backup was kept as %s', copy)
    return kept


def _keep_backup_copy(folder: Path | None) -> Path | None:
    """Copy settings.json.bak (whatever its state) to settings.json.bak.broken-<time>; the backup stays. Returns the
    copy, or None when there is no backup (or it vanished, or it is a link whose target is missing). Raises
    ValueError, with nothing changed, when neither a hard link nor a copy of the bytes can be made."""
    bak = backup_path(folder)
    if not os.path.lexists(bak):
        return None
    copy = _free_name(bak, '.broken-%s' % time.strftime('%Y%m%d-%H%M%S'))
    try:
        os.link(bak, copy)
        return copy
    except FileNotFoundError:
        return None
    except OSError as link_error:
        err: OSError = link_error
    try:
        raw = _read_bytes(bak)
    except FileNotFoundError:
        return None
    except OSError as e:
        err = e
    else:
        try:
            _write_new(copy, raw)
            return copy
        except FileExistsError as e:
            err = e  # not ours: never removed
        except OSError as e:
            err = e
            try:
                os.unlink(copy)  # a half-written copy
            except OSError:
                pass
    raise ValueError('The backup of the settings could not be kept aside (%s). If another program is using it, close '
                     'that program and try again. Nothing was changed.' % err)


_log_handler: logging.Handler | None = None


def setup_logging(folder: Path | None = None) -> None:
    """Send the package's log to app.log in the data folder (once)."""
    global _log_handler
    logger = logging.getLogger('rulz_model_library')
    if _log_handler is not None:
        logger.removeHandler(_log_handler)
        _log_handler.close()
        _log_handler = None
    try:
        path = log_path(folder)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(path, maxBytes=1_000_000, backupCount=2, encoding='utf-8')
    except OSError:
        return
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s'))
    logger.addHandler(handler)
    if logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)
    _log_handler = handler
