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
import os
import threading
from dataclasses import dataclass
from pathlib import Path

SETTINGS_FILE = ".webui_settings.json"
LOOKS = ("dark", "light")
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

    def effective_output_dir(self) -> Path:
        return Path(self.output_dir).expanduser() if self.output_dir.strip() else app_dir() / "output"

    def effective_llama_cpp_dir(self) -> str | None:
        r"""The llama.cpp folder runs are told about (`export.llama_cpp_dir`): the one chosen in Settings, else the
        clone that install.bat made next to the app, else None (the trainer then searches LLM Suite's engine folder
        and C:\coding\llama.cpp)."""
        if self.llama_cpp_dir.strip():
            return str(Path(self.llama_cpp_dir).expanduser())
        local = app_dir() / "llama.cpp"
        ok = all((local / name).is_file() for name in ("convert_lora_to_gguf.py", "convert_hf_to_gguf.py"))
        return str(local) if ok else None  # a folder without the converter scripts (a failed clone) is not used


_lock = threading.Lock()


def load(folder: Path | None = None) -> Settings:
    """The saved settings; a missing, damaged or half-written file gives the defaults, unknown keys are ignored."""
    path = (folder or app_dir()) / SETTINGS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return Settings()
    if not isinstance(data, dict):
        return Settings()
    known = {f.name for f in dataclasses.fields(Settings)}
    values = {k: v for k, v in data.items() if k in known and isinstance(v, str)}
    s = Settings(**values)
    if s.theme not in LOOKS:
        s.theme = "dark"
    return s


def save(settings: Settings, folder: Path | None = None) -> Path:
    """Write the settings atomically (temp file, then rename)."""
    root = folder or app_dir()
    root.mkdir(parents=True, exist_ok=True)
    path = root / SETTINGS_FILE
    tmp = path.with_name(path.name + ".tmp")
    with _lock:
        tmp.write_bytes(json.dumps(dataclasses.asdict(settings), indent=2).encode("utf-8"))
        os.replace(tmp, path)
    if folder is None or Path(folder) == app_dir():
        try:
            from . import state as state_mod

            if state_mod._state is not None:  # noqa: SLF001
                state_mod._state.settings = dataclasses.replace(settings)  # noqa: SLF001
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
        return str(Path(settings.models_dir).expanduser())
    found = suite_models_dir(appdata)
    return str(found) if found else ""
