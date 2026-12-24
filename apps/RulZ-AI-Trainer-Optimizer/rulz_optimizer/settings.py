"""App settings: settings.json in %APPDATA%/RulZ-AI-Trainer-Optimizer (Windows) or ~/.config/rulz-ai-trainer-optimizer."""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

log = logging.getLogger("rulz_optimizer")
IS_WINDOWS = sys.platform.startswith("win")
DEFAULT_PORT = 8775
ADVISORS = ("claude", "codex", "grok", "agy", "none")
UI_LOOKS = ("old", "new")


def expand(path) -> Path:
    """Path.expanduser, but a "~name" that is no user of this PC stays as it is (expanduser raises for it)."""
    path = Path(path)
    try:
        return path.expanduser()
    except RuntimeError:
        return path


def config_dir() -> Path:
    override = os.environ.get("RULZ_OPT_CONFIG_DIR")
    if override:
        return expand(override)
    if IS_WINDOWS:
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "RulZ-AI-Trainer-Optimizer"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "rulz-ai-trainer-optimizer"


def settings_path() -> Path:
    return config_dir() / "settings.json"


@dataclass
class Settings:
    trainer_dir: str = ""  # the RulZ AI Trainer install (empty: look next to this app)
    advisor: str = "claude"  # claude | codex | grok | agy | none
    advisor_model: dict = field(default_factory=dict)  # provider -> model name ("" = the CLI's default)
    export_dir: str = ""  # empty: <trainer_dir>/configs, else ~/Documents/RulZ AI Trainer Optimizer
    run_roots: list = field(default_factory=list)  # extra folders searched for runs
    last: dict = field(default_factory=dict)  # last model, folders, goals
    dark_mode: str = "dark"  # dark | light
    look_chosen: bool = False
    ui: str = "old"  # old | new: the look of the page (0.39.0 preview); only "new" is written
    recent_runs: list = field(default_factory=list)  # the new look's rail: the last run folders opened (written when any)
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT

    def effective_export_dir(self) -> Path:
        if self.export_dir:
            return expand(self.export_dir)
        if self.trainer_dir:
            return expand(self.trainer_dir) / "configs"
        return Path.home() / "Documents" / "RulZ AI Trainer Optimizer"

    def model_for(self, provider: str) -> str:
        value = self.advisor_model.get(provider, "") if isinstance(self.advisor_model, dict) else ""
        return value if isinstance(value, str) else ""


_lock = threading.Lock()
_settings: Settings | None = None
_unread = False  # the file existed but could not be read at start: save() keeps it aside
_protect = ""  # "broken"/"unread": settings.json is damaged or unreadable and could not be set aside (renamed or
#                copied), so save() must not overwrite it; it tries again on every save


def get() -> Settings:
    global _settings
    if _settings is None:
        _settings = _load()
    return _settings


def reset() -> None:
    """Forget the cached settings (tests, or after the config folder changed)."""
    global _settings, _unread, _protect, _failed
    _failed = False
    _settings = None
    _unread = False
    _protect = ""


def _set_aside(path: Path, tag: str) -> bool:
    """Keep the file as <name>.<tag>-<time>: rename it, else copy it. False when neither worked."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    aside = path.with_name(f"{path.name}.{tag}-{stamp}")
    n = 1
    while aside.exists():  # two asides in the same second must not overwrite each other
        n += 1
        aside = path.with_name(f"{path.name}.{tag}-{stamp}-{n}")
    try:
        path.replace(aside)
        return True
    except OSError:
        pass
    try:  # the file may be locked for renaming but still readable
        shutil.copy2(path, aside)
        return True
    except OSError:
        return False


def is_protected() -> bool:
    """True while settings.json is damaged or unreadable and could not be kept aside: changes are not saved."""
    return bool(_protect)


# the entries of `last` and their types (a hand-edited file may hold anything)
_LAST_TYPES = {"model": str, "trigger": str, "goal": str, "focus": str, "target": str, "base_config": str,
               "folders": list, "vram_gb": (int, float, type(None)), "variants": dict}


def _clean(settings: Settings) -> None:
    """Drop values of a wrong type or range inside the settings, so that they fall back like a wrong type does."""
    if isinstance(settings.port, bool) or not 1 <= settings.port <= 65535:
        settings.port = DEFAULT_PORT
    settings.run_roots = [p for p in settings.run_roots if isinstance(p, str) and p.strip()]
    settings.recent_runs = [p for p in settings.recent_runs if isinstance(p, str) and p.strip()]
    settings.last = {k: v for k, v in settings.last.items()
                     if isinstance(v, _LAST_TYPES.get(k, object)) and not (k == "vram_gb" and isinstance(v, bool))}
    if "folders" in settings.last:
        settings.last["folders"] = [p for p in settings.last["folders"] if isinstance(p, str)]
    if "variants" in settings.last:  # {model id: variant id}
        settings.last["variants"] = {m: v for m, v in settings.last["variants"].items() if isinstance(v, str)}


def _load() -> Settings:
    global _unread, _protect
    path = settings_path()
    if not path.exists():
        return Settings()
    text = None
    for attempt in range(3):  # a virus scanner may hold the file for a moment
        try:
            text = path.read_text(encoding="utf-8-sig")
            break
        except UnicodeDecodeError:
            text = ""  # not UTF-8: handled below as a damaged file (kept aside, defaults used)
            break
        except OSError:
            time.sleep(0.2 * (attempt + 1))
    if text is None:
        _unread = True
        return Settings()
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
    except ValueError:
        # damaged: keep it aside so the next save does not destroy it; when that fails save() leaves the file alone
        if not _set_aside(path, "broken"):
            _protect = "broken"
            log.warning("settings.json is damaged and could not be set aside: %s stays untouched, changes are not "
                        "saved until it can be.", path)
        return Settings()
    known = {f.name for f in fields(Settings)}
    defaults = Settings()
    values = {}
    for key, value in data.items():
        if key in known and isinstance(value, type(getattr(defaults, key))):  # a wrong type falls back
            values[key] = value
    result = Settings(**values)
    if result.advisor not in ADVISORS:
        result.advisor = defaults.advisor
    if result.ui not in UI_LOOKS:
        result.ui = defaults.ui
    _clean(result)
    return result


def to_dict(settings: Settings) -> dict:
    """What settings.json holds: every field, but the look only when it is the new one (the old look is the default
    and is left out, so a settings file of 0.38.5 and one written now in the old look are the same)."""
    data = asdict(settings)
    if data.get("ui") != "new":
        data.pop("ui", None)
    if not data.get("recent_runs"):
        data.pop("recent_runs", None)
    return data


def save() -> bool:
    """Write settings.json. True when written, False when skipped because the existing file is damaged or unreadable
    and could not be kept aside (it stays untouched; the next save tries again). Never raises for that case."""
    global _unread, _protect
    settings = get()
    path = settings_path()
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        if (_unread or _protect) and path.exists():
            tag = _protect or "unread"
            if not _set_aside(path, tag):
                _protect = tag
                log.warning("settings.json could not be set aside: %s stays untouched, changes are not saved.", path)
                return False
        _unread = False
        _protect = ""
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.stem + "-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(to_dict(settings), fh, indent=2)
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    return True


_failed = False  # the last save_quietly() did not write: remember() then writes even an unchanged value


def remember(key: str, value) -> None:
    """Store one entry of `last` (last model, folders, goals) and save; nothing is written when it is unchanged."""
    last = get().last
    if key in last and last[key] == value and not _failed:
        return
    last[key] = value
    save_quietly()


def save_quietly() -> bool:
    """save() for what the app remembers by itself: a file that cannot be written (read-only, full disk, held by another
    program) is logged and must not stop the page. The Settings tab uses save() and shows the error."""
    global _failed
    try:
        written = save()
    except OSError as e:
        log.warning("settings.json could not be written: %s", e)
        written = False
    _failed = not written
    return written
