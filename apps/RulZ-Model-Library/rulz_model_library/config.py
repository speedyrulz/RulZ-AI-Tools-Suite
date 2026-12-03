"""Settings, roots and the data folder (settings.json, index.sqlite, app.log)."""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

Side = Literal['win', 'wsl']
RootKind = Literal['comfyui', 'trainer', 'llm', 'hf_cache', 'custom']
ROOT_KINDS = ('comfyui', 'trainer', 'llm', 'hf_cache', 'custom')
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
class Settings:
    host: str = '127.0.0.1'
    port: int = 8785
    dark: bool = True
    wsl_distro: str = ''  # '' = detect (the distro that holds a ComfyUI folder, else the default one)
    roots: list[Root] = field(default_factory=list)  # empty = run sources.detect_roots() on first start
    hash_auto: bool = True  # hash new or changed files after each scan
    civitai_auto: bool = False  # look up every hashed file on Civitai (sends only the SHA-256)
    holding_days: int = 30  # held (deleted) files are removed for good after this many days at a start; 0 = never


def data_dir() -> Path:
    """%APPDATA%\\RulZ-Model-Library on Windows, ~/.config/rulz-model-library elsewhere; RULZ_ML_HOME overrides."""
    env = os.environ.get('RULZ_ML_HOME')
    if env:
        return Path(env)
    if IS_WINDOWS:
        return Path(os.environ.get('APPDATA') or Path.home() / 'AppData' / 'Roaming') / 'RulZ-Model-Library'
    return Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'rulz-model-library'


def settings_path(folder: Path | None = None) -> Path:
    return (folder or data_dir()) / 'settings.json'


def index_path(folder: Path | None = None) -> Path:
    return (folder or data_dir()) / 'index.sqlite'


def log_path(folder: Path | None = None) -> Path:
    return (folder or data_dir()) / 'app.log'


def settings_to_dict(s: Settings) -> dict:
    d = asdict(s)
    d['roots'] = [asdict(r) for r in s.roots]
    return d


def settings_from_dict(data) -> Settings:
    """A wrong type for a field falls back to its default; unknown keys are ignored."""
    s = Settings()
    if not isinstance(data, dict):
        return s
    for name in ('host', 'wsl_distro'):
        if isinstance(data.get(name), str):
            setattr(s, name, data[name])
    if isinstance(data.get('port'), int) and not isinstance(data.get('port'), bool) and 0 < data['port'] < 65536:
        s.port = data['port']
    for name in ('dark', 'hash_auto', 'civitai_auto'):
        if isinstance(data.get(name), bool):
            setattr(s, name, data[name])
    days = data.get('holding_days')
    if isinstance(days, int) and not isinstance(days, bool) and 0 <= days <= 36500:
        s.holding_days = days
    roots = []
    seen = set()
    for item in data.get('roots') or []:
        r = Root.from_dict(item)
        if r and r.id not in seen:
            seen.add(r.id)
            roots.append(r)
    s.roots = roots
    return s


def load_settings(folder: Path | None = None) -> Settings:
    path = settings_path(folder)
    if not path.exists():
        return Settings()
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(data, dict):
            raise ValueError('not a JSON object')
    except OSError:
        return Settings()
    except ValueError:
        try:  # damaged: keep it aside so the next save does not destroy it
            path.replace(path.with_name('%s.broken-%s' % (path.name, time.strftime('%Y%m%d-%H%M%S'))))
        except OSError:
            pass
        return Settings()
    return settings_from_dict(data)


def save_settings(s: Settings, folder: Path | None = None) -> None:
    """Whole file or nothing: a temporary file next to it, then os.replace."""
    path = settings_path(folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('%s.%d.tmp' % (path.name, os.getpid()))
    try:
        tmp.write_text(json.dumps(settings_to_dict(s), indent=2) + '\n', encoding='utf-8')
        for attempt in range(5):  # Windows refuses the replace while a scanner holds the file
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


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
