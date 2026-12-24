r"""WebUI settings, kept in `<app folder>/.webui_settings.json`.

The app folder is `apps/rulz-llm-trainer` (the folder holding webui.py). The environment variable `RULZLLM_APP_DIR`
moves it, which the tests use so they never touch the real files. The same folder holds the job records
(`.webui_*job.json`, see jobs.py); all of them are per-install state and belong in .gitignore.

LLM Suite keeps its own `settings.json` in `%APPDATA%\RulZ LLM Suite`; `suite_models_dir` reads its `modelsDir` (the
folder LLM Suite loads GGUF files from), where the Export page copies a finished adapter by default.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

SETTINGS_FILE = ".webui_settings.json"
LOOKS = ("dark", "light")
SWITCH = ("on", "off")  # a switch is stored as text: `load` keeps only strings
SUITE_DIRNAME = "RulZ LLM Suite"


def package_root() -> Path:
    """The folder that holds the `rulzllm` package (the trainer is started with this as its working folder)."""
    return Path(__file__).resolve().parents[2]


def app_dir() -> Path:
    env = os.environ.get("RULZLLM_APP_DIR")
    return Path(env) if env else package_root()


@dataclass
class Settings:
    theme: str = "dark"  # dark | light
    output_dir: str = ""  # folder that holds the run folders; empty: <app folder>/output
    llama_cpp_dir: str = ""  # llama.cpp folder for the GGUF export; empty: <app folder>/llama.cpp, then LLM Suite's
    models_dir: str = ""  # where "Copy GGUF to folder" starts; empty: LLM Suite's modelsDir
    keep_awake: str = "on"  # on | off: whether jobs started here ask Windows not to sleep (rulzllm.keepawake)

    def effective_output_dir(self) -> Path:
        # os.path.expanduser, not Path.expanduser: that raises for "~models" (a missing slash)
        return Path(os.path.expanduser(self.output_dir)) if self.output_dir.strip() else app_dir() / "output"

    def effective_llama_cpp_dir(self) -> str | None:
        r"""The llama.cpp folder runs are told about (`export.llama_cpp_dir`): the one chosen in Settings, else the
        clone that install.bat made next to the app, else None (the trainer then searches LLM Suite's engine folder
        and C:\coding\llama.cpp)."""
        if self.llama_cpp_dir.strip():
            return str(Path(os.path.expanduser(self.llama_cpp_dir)))
        local = app_dir() / "llama.cpp"
        ok = all((local / name).is_file() for name in ("convert_lora_to_gguf.py", "convert_hf_to_gguf.py"))
        return str(local) if ok else None  # a folder without the converter scripts (a failed clone) is not used


_lock = threading.Lock()


def _move_aside(path: Path) -> Path | None:
    """Keep a damaged settings file as `<name>.corrupt-<timestamp>` (so the next Save cannot overwrite it) and say so.
    Returns the kept file, None when it could not be moved."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = path.with_name(f"{path.name}.corrupt-{stamp}")
    n = 1
    while target.exists():
        n += 1
        target = path.with_name(f"{path.name}.corrupt-{stamp}-{n}")
    try:
        os.replace(path, target)
    except OSError as e:
        log.warning("The settings file %s is damaged and could not be moved aside (%s); defaults are used.", path, e)
        return None
    log.warning("The settings file %s is damaged; it was kept as %s and the defaults are used.", path, target.name)
    return target


def _read_retrying(path: Path) -> str:
    """The file's text; tried again a few times when another process (a scanner, a sync tool) holds it on Windows."""
    for attempt in range(8):
        try:
            return path.read_text(encoding="utf-8-sig")
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.02 * (attempt + 1))
    raise AssertionError("unreachable")  # pragma: no cover


def load(folder: Path | None = None, *, strict: bool = False) -> Settings:
    """The saved settings; a missing or unreadable file gives the defaults, unknown keys are ignored. A damaged file
    (not JSON, or not an object) also gives the defaults and is moved aside as `.corrupt-<timestamp>`, so the next
    Save does not overwrite it. `strict` raises the OSError of a file that is there but cannot be read: a caller that
    changes one value and saves must not write the defaults over the rest."""
    path = (folder or app_dir()) / SETTINGS_FILE
    try:
        text = _read_retrying(path)
    except UnicodeDecodeError:
        text = None  # not UTF-8 text: damaged, moved aside below
    except FileNotFoundError:
        return Settings()
    except OSError as e:
        if strict:
            raise
        log.warning("The settings file %s cannot be read (%s); defaults are used for now.", path, e)
        return Settings()
    try:
        data = json.loads(text) if text is not None else None
    except ValueError:
        data = None
    if not isinstance(data, dict):
        _move_aside(path)
        return Settings()
    known = {f.name for f in dataclasses.fields(Settings)}
    values = {k: v for k, v in data.items() if k in known and isinstance(v, str)}
    s = Settings(**values)
    if s.theme not in LOOKS:
        s.theme = "dark"
    if s.keep_awake not in SWITCH:
        s.keep_awake = "on"
    return s


def _replace_retrying(tmp: Path, path: Path) -> None:
    """`os.replace`, tried again a few times: on Windows another process (a scanner, a reader) can hold the target."""
    for attempt in range(15):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 14:
                raise
            time.sleep(0.02 * (attempt + 1))


def _stored_output_dir(text: str) -> str:
    """The output folder as it is saved: empty stays empty, an absolute path stays as typed, a relative one is made
    absolute against this process's working folder (the trainer runs with another one)."""
    text = text.strip()
    if not text:
        return ""
    expanded = os.path.expanduser(text)
    # Path.is_absolute, not os.path.isabs: on Windows before Python 3.13 isabs("/runs") is True, though that path
    # has no drive and resolves against the current one
    return expanded if Path(expanded).is_absolute() and expanded == text else os.path.abspath(expanded)


def save(settings: Settings, folder: Path | None = None) -> Path:
    """Write the settings atomically (temp file, then rename). A typed relative output folder is stored absolute (the
    trainer runs with another working folder); empty stays empty. The WebUI's live settings object is updated in place,
    so a page that holds it keeps seeing (and saving) the current values."""
    root = folder or app_dir()
    root.mkdir(parents=True, exist_ok=True)
    path = root / SETTINGS_FILE
    tmp = path.with_name(path.name + ".tmp")
    out = dataclasses.replace(settings)
    out.output_dir = _stored_output_dir(out.output_dir)
    with _lock:
        try:
            tmp.write_bytes(json.dumps(dataclasses.asdict(out), indent=2).encode("utf-8"))
            _replace_retrying(tmp, path)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
    if folder is None or Path(folder) == app_dir():
        try:
            from . import state as state_mod

            live = state_mod._state.settings if state_mod._state is not None else None  # noqa: SLF001
            if live is not None:
                for f in dataclasses.fields(Settings):
                    setattr(live, f.name, getattr(out, f.name))
        except Exception:  # noqa: BLE001
            pass
    return path


def suite_settings_path(appdata: str | os.PathLike | None = None) -> Path:
    base = appdata if appdata is not None else os.environ.get("APPDATA")
    if not base:
        base = str(Path.home() / "AppData" / "Roaming")
    return Path(base) / SUITE_DIRNAME / "settings.json"


def suite_models_dir(appdata: str | os.PathLike | None = None) -> Path | None:
    """`modelsDir` from LLM Suite's settings file, or None when the file or key is missing or unreadable."""
    try:
        value = json.loads(suite_settings_path(appdata).read_text(encoding="utf-8-sig")).get("modelsDir")
    except (OSError, ValueError, AttributeError):
        return None
    return Path(value) if isinstance(value, str) and value.strip() else None


def default_copy_folder(settings: Settings, appdata: str | os.PathLike | None = None) -> str:
    """Where "Copy GGUF to folder" starts: the override in Settings, else LLM Suite's modelsDir, else empty."""
    if settings.models_dir.strip():
        return str(Path(os.path.expanduser(settings.models_dir)))
    found = suite_models_dir(appdata)
    return str(found) if found else ""
