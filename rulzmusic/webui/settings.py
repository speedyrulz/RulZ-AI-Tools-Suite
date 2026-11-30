"""WebUI settings, kept in `<app folder>/.webui_settings.json`.

The app folder is `apps/rulz-music-trainer` (the folder holding webui.py). The environment variable
`RULZMUSIC_APP_DIR` moves it, which the tests use so they never touch the real files. The same folder holds
`.webui_job.json` (see jobs.py); both names are per-install state and belong in .gitignore.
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


def package_root() -> Path:
    """The folder that holds the `rulzmusic` package (the trainer is started with this as its working folder)."""
    return Path(__file__).resolve().parents[2]


def app_dir() -> Path:
    env = os.environ.get("RULZMUSIC_APP_DIR")
    return Path(env) if env else package_root()


@dataclass
class Settings:
    theme: str = "dark"  # dark | light
    output_dir: str = ""  # folder that holds the run folders; empty: <app folder>/output
    dataset_dir: str = ""  # folder the Dataset page and the wizard start in
    hf_cache_dir: str = ""  # passed to runs as model.hf_cache_dir; empty: Hugging Face's default
    sa3_license_accepted: bool = False  # Stability AI Community License + Gemma Terms confirmed in the WebUI
    sa3_license_accepted_at: str = ""  # ISO date (YYYY-MM-DD) when sa3_license_accepted was confirmed

    @property
    def sa3_license_date(self) -> str:
        return self.sa3_license_accepted_at

    @sa3_license_date.setter
    def sa3_license_date(self, value: str) -> None:
        self.sa3_license_accepted_at = str(value or "")

    def effective_output_dir(self) -> Path:
        return Path(self.output_dir).expanduser() if self.output_dir.strip() else app_dir() / "output"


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
    known = {f.name: f for f in dataclasses.fields(Settings)}
    values: dict[str, object] = {}
    if isinstance(data.get("sa3_license_date"), str) and "sa3_license_accepted_at" not in data:
        values["sa3_license_accepted_at"] = data["sa3_license_date"]
    for k, v in data.items():
        if k not in known:
            continue
        if k == "sa3_license_accepted":
            if isinstance(v, bool):
                values[k] = v
        elif isinstance(v, str):
            values[k] = v
    s = Settings(**values)  # type: ignore[arg-type]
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
