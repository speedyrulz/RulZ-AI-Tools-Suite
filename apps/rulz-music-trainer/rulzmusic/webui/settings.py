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
import time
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
_update_lock = threading.Lock()  # held by update() around its read-change-write (save and _set_aside take _lock)
_warnings: list[str] = []  # sentences for the user, shown once by the page frame (take_warning)


def warn(text: str) -> None:
    """A sentence for the user, shown once by the next page."""
    with _lock:
        _warnings.append(text)


def take_warning() -> str:
    """The pending warning about a damaged settings file (once), or ''."""
    with _lock:
        text = " ".join(_warnings)
        _warnings.clear()
    return text


def unique_aside(path: Path) -> Path:
    """`<name>.corrupt-<time>`, with `-2`, `-3`... added when a copy of that second is already there (two damaged
    files in one second must not share a name: the second would replace the first kept copy)."""
    base = f"{path.name}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}"
    aside, n = path.with_name(base), 1
    while aside.exists():
        n += 1
        aside = path.with_name(f"{base}-{n}")
    return aside


def _set_aside(path: Path) -> Path | None:
    """Move a damaged settings file to `<name>.corrupt-<time>` so the next save cannot overwrite it."""
    aside = unique_aside(path)
    try:
        os.rename(path, aside)  # never over an existing copy (rename refuses on Windows; the name is unused anyway)
    except OSError:
        return None
    with _lock:
        _warnings.append(f"The settings file was damaged. It was kept as {aside.name}; the defaults are in use "
                         "until you save your settings again.")
    return aside


def load(folder: Path | None = None) -> Settings:
    """The saved settings; a missing file gives the defaults. A damaged or half-written file also gives the defaults,
    but is first kept as `.webui_settings.json.corrupt-<time>` (see take_warning), so the next save cannot destroy
    it. A file that cannot be read (permissions, a lock) gives the defaults and is left alone; `update` then refuses
    to save over it. Unknown keys are ignored."""
    path = (folder or app_dir()) / SETTINGS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError:
        return Settings()
    except ValueError:
        _set_aside(path)
        return Settings()
    if not isinstance(data, dict):
        _set_aside(path)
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


def update(folder: Path | None = None, **fields: object) -> Settings:
    """Change only `fields` in the saved settings: read the file as it is now, set those fields, write it back (so a
    theme toggle or the Settings page cannot undo another tab's change, e.g. the accepted licence). A file that exists
    but cannot be read raises OSError and nothing is written. Returns what was saved."""
    root = folder or app_dir()
    path = root / SETTINGS_FILE
    known = {f.name for f in dataclasses.fields(Settings)}
    unknown = [k for k in fields if k not in known]
    if unknown:
        raise KeyError(unknown[0])
    with _update_lock:  # the whole read-change-write: two updates at once cannot drop each other's fields
        if path.exists():
            try:
                path.read_bytes()
            except OSError as e:
                raise OSError(f"The settings file {path} cannot be read, so nothing was saved: "
                              f"{e.strerror or type(e).__name__}") from e
        current = load(root)
        for key, value in fields.items():
            setattr(current, key, value)
        if current.theme not in LOOKS:
            current.theme = "dark"
        save(current, folder)
    return current


def save(settings: Settings, folder: Path | None = None) -> Path:
    """Write the settings atomically (temp file, then rename)."""
    root = folder or app_dir()
    root.mkdir(parents=True, exist_ok=True)
    path = root / SETTINGS_FILE
    tmp = path.with_name(path.name + ".tmp")
    try:  # never write over a file that was damaged after it was last read: keep it first
        json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError:
        _set_aside(path)
    except OSError:
        pass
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
