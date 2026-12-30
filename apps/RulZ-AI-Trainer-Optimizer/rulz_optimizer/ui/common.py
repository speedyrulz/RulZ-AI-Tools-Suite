"""Shared UI pieces: the page frame and tabs, the per-page state, confidence chips, safe file serving, helpers."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import secrets
import subprocess
import threading
import time
import urllib.parse
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from nicegui import app, run, ui
from starlette.responses import FileResponse, Response
from starlette.requests import Request

from .. import APP_NAME, __version__, bridge, settings, thumbs
from .theme import LOGO_DARK, LOGO_LIGHT, PageLook

log = logging.getLogger("rulz_optimizer")

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}

CONF_HELP = {
    "CONF": "Confirmed by several sources: two or more independent sources agree, or numbers / an A-B comparison were shown.",
    "MEAS": "Measured in our runs: seen in our own RulZ AI Trainer runs.",
    "DOC": "Documented: from the official model card or the trainer's documentation.",
    "REP": "Reported once: one source says so.",
    "DISP": "Disputed: sources disagree. See the reason for both sides.",
    "GUESS": "Guess, no evidence: a reasoned default. Treat it as a guess.",
}
# The word and the icon a chip shows, so the rating never depends on colour alone.
CONF_LOOK = {
    "CONF": ("Confirmed", "check_circle"),
    "MEAS": ("Measured", "straighten"),
    "DOC": ("Documented", "menu_book"),
    "REP": ("Reported", "chat_bubble_outline"),
    "DISP": ("Disputed", "report_problem"),
    "GUESS": ("Guess", "help_outline"),
}

# ---------------------------------------------------------------------------------------------------------------------
# Knowledge (loaded once, shared by every tab of the browser)
# ---------------------------------------------------------------------------------------------------------------------

_knowledge_lock = threading.Lock()
_knowledge: tuple[Any, str | None] | None = None
_knowledge_problems: list[str] = []
WIZARD_SOURCE = "RulZ AI Trainer setup wizard (webui.py)"


def get_knowledge(reload: bool = False) -> tuple[Any, str | None]:
    """(Knowledge or None, error text or None). A missing or broken knowledge folder gives (None, reason)."""
    global _knowledge
    with _knowledge_lock:
        if _knowledge is None or reload:
            try:
                from .. import knowledge
                root = knowledge.default_dir()
                if not Path(root).is_dir():
                    _knowledge = (None, f"Knowledge base not found (looked in {root}).")
                else:
                    loaded = knowledge.load()
                    _knowledge = (loaded, None)
                    from .. import trainer_keys
                    _knowledge_problems[:] = knowledge.validate(loaded, set(trainer_keys.KEYS))
                    for problem in _knowledge_problems:
                        log.warning("knowledge: %s", problem)
            except Exception as e:  # noqa: BLE001  (KnowledgeError names the file and key)
                _knowledge = (None, f"Knowledge base not found or invalid: {e}")
        return _knowledge


def knowledge_problems() -> list[str]:
    """What knowledge.validate() found in the loaded knowledge base (empty when it is clean)."""
    return list(_knowledge_problems)


def arch_ids() -> list[str]:
    try:
        from .. import trainer_keys
        return list(trainer_keys.ARCH_NAMES)
    except Exception:  # noqa: BLE001
        return []


# ---------------------------------------------------------------------------------------------------------------------
# Per-page state
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class AppState:
    """What the tabs of one browser page share, so the Ask AI tab can use the recommendation and the run analysis."""

    model_id: str | None = None
    scan: Any = None
    rec: Any = None
    goals: Any = None
    run: Any = None
    findings: list = field(default_factory=list)
    proposals: list = field(default_factory=list)
    folders: list[Path] = field(default_factory=list)
    tabs: Any = None
    focus: str = ""  # "run" or "rec": what was opened, made or asked about last (which model the Ask AI tab is about)
    look: Any = None  # the PageLook of this browser tab (charts follow it)
    on_context_change: list[Callable[[], None]] = field(default_factory=list)
    # The new look (0.39.0 preview). Its parts are built only once the page is in the new look (`new_built`), by the
    # hooks the pages register with new_part(); the page then switches looks in place, so nothing here is lost.
    new: bool = False  # the look the page shows now
    new_built: bool = False
    new_hooks: list[Callable[[], None]] = field(default_factory=list)
    frame: Any = None  # the new look's frame (ui/new/frame.py), once built
    open_run: Callable[[str], Any] | None = None  # set by the Runs tab: open a run folder by its path
    on_escape: list[Callable[[], None]] = field(default_factory=list)  # Esc in the new look: close a side panel
    on_settings_saved: list[Callable[[], None]] = field(default_factory=list)
    on_races_changed: list[Callable[[], None]] = field(default_factory=list)  # the Runs tab saved a race's outcome

    def changed(self) -> None:
        for fn in self.on_context_change:
            try:
                fn()
            except Exception:  # noqa: BLE001
                log.exception("context listener failed")

    def goto(self, tab: str) -> None:
        if self.tabs is not None:
            self.tabs.set_value(tab)


# ---------------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------------

def image_element(src: str, alt: str, **attrs: Any) -> ui.element:
    """An <img> whose attributes are set as values, never parsed from a props string: a file name with a quote or a
    backslash would break (or add to) the attributes otherwise."""
    img = ui.element("img")
    img.props["src"] = src
    img.props["alt"] = alt
    for key, value in attrs.items():
        img.props[key.replace("_", "-")] = value
    return img


def conf_chip(conf: str | None) -> ui.element:
    conf = (conf or "GUESS").upper()
    word, icon = CONF_LOOK.get(conf, (conf.capitalize(), "help_outline"))
    chip = ui.element("span").classes(f"rz-conf {conf}").props("role=img")  # a name needs a role to be read
    chip.props["aria-label"] = CONF_HELP.get(conf, word)
    with chip:
        ui.icon(icon)
        ui.label(word)
        ui.tooltip(CONF_HELP.get(conf, word))
    return chip


def your_run_chip(job: str) -> ui.element:
    """The chip of a setting copied from one of the user's runs (a word and an icon, neutral): it is not a rating."""
    tip = f"Copied from your run {job}" if job else "Copied from your run"
    chip = ui.element("span").classes("rz-conf YOURRUN").props("role=img")
    chip.props["aria-label"] = tip
    with chip:
        ui.icon("person")
        ui.label("Your run")
        ui.tooltip(tip)
    return chip


def your_race_chip() -> ui.element:
    """The chip of a setting taken from one of the user's own races: a word and an icon, not a rating."""
    tip = "Taken from your race of this setting on this person"
    chip = ui.element("span").classes("rz-conf YOURRUN").props("role=img")
    chip.props["aria-label"] = tip
    with chip:
        ui.icon("compare_arrows")
        ui.label("Your race")
        ui.tooltip(tip)
    return chip


# Buttons: one primary (red) per view, secondary (panel-2 with a border) for the other actions, ghost for quiet ones.
SHORT_BUTTON = 30  # letters: up to here a button stays on one line, so its icon never ends up above its words


def _button(text: str, icon: str | None, on_click: Callable | None, kind: str, small: bool) -> ui.button:
    btn = ui.button(text, icon=icon, on_click=on_click, color=None).props("unelevated no-caps" if kind == "primary"
                                                                          else "flat no-caps")
    btn.classes(f"rz-{kind}" + (" rz-sm" if small else ""))
    if len(text) <= SHORT_BUTTON:
        btn.props("no-wrap")
    return btn


def primary_button(text: str, icon: str | None = None, on_click: Callable | None = None) -> ui.button:
    return _button(text, icon, on_click, "primary", False)


def secondary_button(text: str, icon: str | None = None, on_click: Callable | None = None,
                     small: bool = False) -> ui.button:
    return _button(text, icon, on_click, "secondary", small)


def ghost_button(text: str, icon: str | None = None, on_click: Callable | None = None,
                 small: bool = False) -> ui.button:
    return _button(text, icon, on_click, "ghost", small)


def promote(btn: ui.button, primary_btn: bool) -> None:
    """Make `btn` the view's one primary button, or hand the red back (it becomes a secondary one)."""
    if primary_btn:
        btn.props(add="unelevated", remove="flat")
        btn.classes(add="rz-primary", remove="rz-secondary")
    else:
        btn.props(add="flat", remove="unelevated")
        btn.classes(add="rz-secondary", remove="rz-primary")


def clean_path(text: str) -> str:
    return (text or "").strip().strip('"').strip("'")


def showable(path: Any) -> bool:
    """False for a path whose name is not UTF-8 (Linux): a page cannot send it, and one such text loses a whole update."""
    try:
        str(path).encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def shown(text: Any) -> str:
    """Text for the page: the bytes of a name that is not UTF-8 become "?"."""
    return str(text).encode("utf-8", "replace").decode("utf-8")


def parse_folders(text: str) -> list[Path]:
    return [settings.expand(clean_path(line)) for line in (text or "").splitlines() if clean_path(line)]


def get_trainer() -> bridge.TrainerInstall | None:
    hint = settings.get().trainer_dir
    return bridge.find_trainer(Path(hint) if hint else None)


def run_roots(extra: str = "") -> list[Path]:
    """The folders searched for runs: the trainer's output, the vast.ai run folders, the settings' extra roots and,
    when given, one more folder typed on the Runs tab."""
    from .. import runs

    trainer = get_trainer()
    out = list(runs.default_roots(trainer.root if trainer else None))
    out += [settings.expand(p) for p in settings.get().run_roots if p]
    if extra:
        out.append(settings.expand(clean_path(extra)))
    return out


def export_dir() -> Path:
    """Where configs are saved: the setting, else the found trainer's configs folder, else Documents."""
    s = settings.get()
    if s.export_dir:
        return s.effective_export_dir()
    trainer = get_trainer()
    return trainer.root / "configs" if trainer else s.effective_export_dir()


def fmt_num(v: Any, digits: int = 3) -> str:
    if v is None:
        return "-"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def fmt_score(v: Any, scale: str = "") -> str:
    """A likeness score: one decimal on the 0 to 100 scale, three for the raw 0 to 1 scores. `scale` is
    ProbePoint.scale; without it the size of the number tells."""
    try:
        hundred = scale == "norm" or (scale != "raw" and abs(float(v)) > 2)
    except (TypeError, ValueError):
        hundred = False
    return fmt_num(v, 1 if hundred else 3)


def plural(n: int, one: str, many: str = "") -> str:
    """"1 run folder", "3 run folders"."""
    return f"{n} {one if n == 1 else many or one + 's'}"


OP_WORDS = {"mul": "\u00d7", "add": "+", "min": "at most", "max": "at least"}  # min keeps the smaller of the two values


def change_words(key: str, op: str | None, value: Any) -> str:
    """What a fix does to a setting: "learning_rate \u00d7 0.5", "steps at most 1500", "rank = 32"."""
    text = fmt_value(value)
    if op == "add" and text.startswith("-"):
        return f"{key} - {text[1:]}"
    return f"{key} {OP_WORDS.get(op or '', op or '=')} {text}"


# findings the knowledge base has no entry for
FINDING_NAMES = {"alpha_lr": "Learning rate for this rank and alpha",
                 "alpha_lr_off": "Learning rate far from the recommended one"}


def symptom_name(knowledge: Any, sid: str) -> str:
    """A symptom in words: the knowledge base's label, else its id without the underscores."""
    known = knowledge.symptoms.get(sid) if knowledge else None
    return known.label if known else FINDING_NAMES.get(sid) or sid.replace("_", " ").capitalize()


def fmt_value(v: Any) -> str:
    text = str(v)
    return text if len(text) <= 160 else text[:157] + "..."


def detect_vram_gb() -> float | None:
    """Total memory of the largest NVIDIA GPU, from nvidia-smi (None when there is none)."""
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL)
        values = [float(x) for x in done.stdout.split() if x.strip().replace(".", "", 1).isdigit()]
        return round(max(values) / 1024, 1) if values else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def export_header(model_name: str, trainer_version: str | None) -> str:
    return "\n".join([
        f"made by {APP_NAME} {__version__}",
        f"model: {model_name}",
        f"RulZ AI Trainer version: {trainer_version or 'unknown'}",
        f"date: {date.today().isoformat()}",
        "Load it in the RulZ AI Trainer WebUI with 'Config file' -> Load.",
    ])


def banner(text: str, icon: str = "info", kind: str = "info") -> ui.row:
    row = ui.row().classes(f"rz-banner {kind} items-center gap-2 w-full no-wrap")
    with row:
        ui.icon(icon)
        ui.label(text).classes("min-w-0")
    return row


class Output:
    """A message area under a button row: the last result of an action, in plain text."""

    def __init__(self) -> None:
        self.label = ui.label("").classes("rz-pre w-full").props("role=status")  # a screen reader says it
        self.label.set_visibility(False)

    def show(self, text: str, ok: bool | None = None) -> None:
        self.label.set_text(text)
        self.label.classes(remove="rz-ok rz-err rz-warn")
        if ok is True:
            self.label.classes(add="rz-ok")
        elif ok is False:
            self.label.classes(add="rz-err")
        self.label.set_visibility(bool(text))


# What the tray supervisor (rulz_tray.py) is told before it quits the app: the blocking calls that start another program
# or write to the trainer's folders. Ending the app in the middle of one cuts it off.
_BUSY_LABELS = {"ask": "A question to an AI helper", "validate": "A config check", "queue_local": "A run being queued",
                "queue_vast": "A run being queued on vast.ai", "ask_flaws": "An AI look at sample images",
                "dataset_check_run": "A dataset check", "comfy_copy": "A copy to ComfyUI"}
# What the new look's running card shows besides those: work that is only slow, not unsafe to cut off.
_CARD_LABELS = {**_BUSY_LABELS, "scan": "Scanning the dataset folders", "find_runs": "Looking for runs",
                "dataset_check_poll": "A dataset check"}
_inflight: dict[int, str] = {}
_inflight_lock = threading.Lock()
_inflight_next = 0


@dataclass
class Waiting:
    """One slow call a browser page waits for (the new look's running card): what, since when, and on which tab."""

    label: str
    client_id: str
    place: str
    started: float


_waiting: dict[int, Waiting] = {}
_pages: dict[str, AppState] = {}  # the open pages by client id (the running card finds its page's work)


def weak_call(method: Callable) -> Callable[[], Any]:
    """A bound method as a timer's callback that does not keep its object alive. A deleted NiceGUI timer sleeps on to
    the end of its interval, and with the plain method its page and the opened run stayed in memory until then. Something
    else must hold the object for as long as the timer should work."""
    ref = weakref.WeakMethod(method)

    def call() -> Any:
        alive = ref()
        return alive() if alive is not None else None
    return call


def waiting_for(client_id: str) -> list[Waiting]:
    """What the page of this client waits for now, oldest first."""
    with _inflight_lock:
        return sorted((w for w in _waiting.values() if w.client_id == client_id), key=lambda w: w.started)


def _caller() -> tuple[str, str]:
    """(client id, the tab it shows) of the page that made the call, or ("", "")."""
    try:
        cid = ui.context.client.id
    except Exception:  # noqa: BLE001  (no page: a background task)
        return "", ""
    state = _pages.get(cid)
    tabs = state.tabs if state is not None else None
    return cid, str(getattr(tabs, "value", "") or "")


async def io(fn: Callable, *args: Any, **kwargs: Any) -> Any:
    """Run a blocking function off the UI thread."""
    global _inflight_next
    name = getattr(fn, "__name__", "")
    label, card = _BUSY_LABELS.get(name), _CARD_LABELS.get(name)
    if label is None and card is None:
        return await run.io_bound(fn, *args, **kwargs)
    cid, place = _caller()
    with _inflight_lock:
        _inflight_next += 1
        token = _inflight_next
        if label is not None:
            _inflight[token] = label
        if card is not None and cid:
            _waiting[token] = Waiting(card, cid, place, time.monotonic())
    try:
        return await run.io_bound(fn, *args, **kwargs)
    finally:
        with _inflight_lock:
            _inflight.pop(token, None)
            _waiting.pop(token, None)


RULZ_TRAY_TOKEN_ENV = "RULZ_TRAY_TOKEN"
# taken out of the environment as this module loads, so that the programs this app starts (a console WebUI of
# another app among them) do not get it: only this server answers to it
_RULZ_TRAY_TOKEN = __import__("os").environ.pop(RULZ_TRAY_TOKEN_ENV, "")
_QUIT_LOOPBACK_CLIENTS = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
_QUIT_LOOPBACK_NAMES = ("127.0.0.1", "localhost", "::1")
# a request that came through a proxy or a tunnel (tailscale serve, the vast.ai portal: they connect from 127.0.0.1 too)
_QUIT_PROXY_HEADERS = ("tailscale-user-login", "x-forwarded-for", "x-real-ip", "forwarded", "x-forwarded-host",
                       "x-forwarded-proto", "cf-connecting-ip", "via")


def rulz_quit_allowed(client_host: str, headers, env=None) -> bool:
    """POST /_rulz/quit is for the tray program (rulz_tray.py) that started this server, only: it put a random token in
    the server's environment (RULZ_TRAY_TOKEN) and sends it back as X-RulZ-Tray-Token. Also from this computer only (a
    loopback address and Host name, no proxy headers). No token in the environment (a console start, a vast.ai
    instance): never."""
    import os
    import secrets

    if env is None:
        token = os.environ.get(RULZ_TRAY_TOKEN_ENV) or _RULZ_TRAY_TOKEN
    else:
        token = env.get(RULZ_TRAY_TOKEN_ENV, "")
    if not token or client_host not in _QUIT_LOOPBACK_CLIENTS or any(h in headers for h in _QUIT_PROXY_HEADERS):
        return False
    host = (headers.get("host") or "").strip().lower()
    if host.startswith("["):  # [::1] or [::1]:port, nothing else
        name, _, rest = host[1:].partition("]")
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return False
    else:
        name, colon, port = host.partition(":")
        if colon and not port.isdigit():
            return False
    if name not in _QUIT_LOOPBACK_NAMES:
        return False
    return secrets.compare_digest((headers.get("x-rulz-tray-token") or "").encode(), token.encode())


def rulz_quit_answer(request, shutdown):
    """The answer to POST /_rulz/quit: 403 unless rulz_quit_allowed; else 202, and `shutdown` (a graceful stop: the
    app's shutdown hooks run) a moment later, once the answer has gone out."""
    import threading

    from starlette.responses import JSONResponse

    if not rulz_quit_allowed(request.client.host if request.client else "", request.headers):
        return JSONResponse({"error": "refused"}, status_code=403)
    timer = threading.Timer(0.3, shutdown)
    timer.daemon = True
    timer.start()
    return JSONResponse({"quitting": True}, status_code=202)


def rulz_status() -> dict:
    """What rulz_tray.py asks before it quits the app: {"busy", "what", "urls"}. Cheap and never raises."""
    try:
        with _inflight_lock:
            what = list(dict.fromkeys(_inflight.values()))
    except Exception:  # noqa: BLE001
        what = []
    return {"busy": bool(what), "what": " and ".join(what), "urls": []}


# ---------------------------------------------------------------------------------------------------------------------
# Exporting a config: the job name, and never replacing a file without asking
# ---------------------------------------------------------------------------------------------------------------------

_WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
JOB_NAME_HELP = ("Job name: letters, digits, _ . - only; it cannot start with - or ., end with ., or be a Windows "
                 "device name (CON, PRN, AUX, NUL, COM1-9, LPT1-9).")


def job_name_problem(name: str) -> str | None:
    """None when `name` is fine as a job name (it becomes <job>.yaml and is passed to rulz_fleet.py --job), else the
    reason to show."""
    name = name or ""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name[0] in "-." or name.endswith("."):
        return JOB_NAME_HELP
    if name.split(".")[0].upper() in _WINDOWS_DEVICES:  # Windows reads CON.txt as the console too
        return JOB_NAME_HELP
    return None


def named_dialog(name: str) -> ui.dialog:
    """A dialog a screen reader can name: `name` is its title."""
    dialog = ui.dialog()
    dialog.props["aria-label"] = name  # set as it is: a file name in it is not parsed as a property
    return dialog


async def confirm(question: str, yes: str, detail: str = "", no: str = "Cancel") -> bool:
    """A small question with two buttons. Cancel is the default (it has the focus) and Esc closes the dialog as Cancel."""
    with named_dialog(question) as dialog, ui.card().classes("rulz-card gap-3 p-4"):
        ui.label(question).classes("rz-dialog-title")
        if detail:
            ui.label(detail).classes("text-sm rulz-muted rz-pre")
        with ui.row().classes("w-full justify-end gap-2"):
            secondary_button(no, on_click=lambda: dialog.submit(False)).props("autofocus")
            secondary_button(yes, on_click=lambda: dialog.submit(True))
    return await answer_of(dialog) is True


async def answer_of(dialog: ui.dialog) -> Any:
    """Open the dialog and wait for what it submits (None when it is closed). It is deleted afterwards, so closed ones
    do not pile up."""
    try:
        return await dialog
    finally:
        if not dialog.is_deleted:
            dialog.delete()


async def queue_vast(trainer: Any, path: Path, job: str, folders: list[Path],
                     still: Callable[[], bool] | None = None, approved: set[str] | None = None) -> tuple[bool, str]:
    """bridge.queue_vast; when the config names other files of this PC, the fleet tool wants them confirmed: show its
    list, and queue only after a yes. still(): false once the page changed, then nothing is queued. approved: file
    lists the user said yes to already (a second seed of the same race): such a list is not asked about again."""
    result = await io(bridge.queue_vast, trainer, path, job, folders)
    ok, msg = result
    files = None if ok else bridge.needs_upload_ok(msg)
    if files is None:
        return result  # as it came: it also holds the name the run got
    if (approved is None or files not in approved) and \
            not await confirm("Send these files to vast.ai too?", "Send and queue",
                         f"The config names files on this PC outside the dataset folders. They are copied to the rented "
                         f"instance when the run starts:\n\n{files}"):
        return False, "Not queued: the files were not sent."
    if approved is not None:
        approved.add(files)
    if still is not None and not still():
        return False, "Not queued: the page changed meanwhile."
    return await io(bridge.queue_vast, trainer, path, job, folders, True)


def _path_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(path))


def _fingerprint(path: Path) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


async def write_config(write: Callable[[Path, bool], Path], path: Path, written: dict[str, tuple[int, int] | None]) -> Path | None:
    """Write a config file without silently replacing one. `write(path, overwrite)` does the writing (off the UI
    thread). A file this page wrote and that is still as it left it (`written` holds its mtime and size) is replaced
    as before; any other existing file, also one that changed or was put there since, is only replaced after the user
    says so. Returns the path, or None when the user kept the existing file."""
    key = _path_key(path)
    try:
        silent = key in written and (not await io(os.path.exists, path) or await io(_fingerprint, path) == written[key])
        result = await io(write, path, silent)
    except FileExistsError:
        if not await confirm(f"Replace {path.name}?", "Replace", f"It is already in {path.parent}.\nThe old file is lost."):
            return None
        result = await io(write, path, True)
    written[key] = await io(_fingerprint, path)
    return result


# Starting the RulZ AI Trainer WebUI takes a while before webui_running() says so: the button stays off meanwhile.
WEBUI_COOLDOWN_S = 10.0


async def start_webui(button: ui.button, out: Output) -> None:
    trainer = get_trainer()
    if trainer is None:
        out.show("RulZ AI Trainer not found: set its folder in Settings.", False)
        return
    button.disable()
    try:
        out.show(await io(bridge.open_webui, trainer), None)
        await asyncio.sleep(WEBUI_COOLDOWN_S)
    finally:
        button.enable()


# ---------------------------------------------------------------------------------------------------------------------
# Files: only the known run folders are ever served
# ---------------------------------------------------------------------------------------------------------------------

_run_roots: dict[str, Path] = {}  # token -> resolved run folder
_run_tokens: dict[str, str] = {}  # normcase(resolved run folder) -> token
_run_lock = threading.Lock()


def run_token(run_path: Path) -> str:
    """A random token for a run folder, made the first time the folder is seen and kept for the process."""
    resolved = Path(run_path).resolve()
    key = os.path.normcase(str(resolved))
    with _run_lock:
        token = _run_tokens.get(key)
        if token is None:
            token = secrets.token_urlsafe(16)
            _run_tokens[key] = token
            _run_roots[token] = resolved
        return token


def probe_url(run_path: Path, image: Path) -> str | None:
    """URL for an image inside a registered run folder, else None."""
    token = run_token(run_path)
    try:
        rel = Path(image).resolve().relative_to(_run_roots[token])
    except ValueError:
        return None
    if rel.suffix.lower() not in IMAGE_SUFFIXES:
        return None
    try:
        return f"/run-file/{token}/{urllib.parse.quote(rel.as_posix())}"  # '#', '?', '%' in names stay in the path
    except UnicodeEncodeError:  # a name that is not UTF-8 (Linux) has no URL the browser can ask for: leave it out
        return None


def thumb_url(url: str) -> str:
    """The small copy of a probe_url() image, for the grids; the plain URL stays the full-size file."""
    return url + "?thumb=1"


def resolve_run_file(token: str, rel: str) -> Path | None:
    """The file for a /run-file/ URL, or None unless it is an image inside a registered run folder."""
    root = _run_roots.get(token)
    if root is None:
        return None
    try:
        target = (root / rel).resolve()
        target.relative_to(root)
    except (ValueError, OSError):
        return None
    if target.suffix.lower() not in IMAGE_SUFFIXES or not target.is_file():
        return None
    return target


_routes_done = False


def register_routes() -> None:
    global _routes_done
    if _routes_done:
        return
    _routes_done = True

    from . import photos_section  # (it imports this module)
    photos_section.register_routes()

    @app.get("/run-file/{token}/{rel:path}")
    def run_file(token: str, rel: str, thumb: str = ""):
        target = resolve_run_file(token, rel)
        if target is None:
            return Response(status_code=404)
        small = thumbs.thumbnail(target) if thumb else None
        if small is not None:
            # no-cache: the browser asks again, so a probe image that was made anew is never shown old
            return Response(small, media_type="image/webp", headers={"Cache-Control": "no-cache"})
        return FileResponse(target)

    @app.get("/_rulz/status")
    def rulz_status_route() -> dict:
        return rulz_status()

    @app.post("/_rulz/quit")
    def rulz_quit_route(request: Request):
        return rulz_quit_answer(request, lambda: _quit_server())


def _quit_server() -> None:
    app.shutdown()


# ---------------------------------------------------------------------------------------------------------------------
# Page frame
# ---------------------------------------------------------------------------------------------------------------------

TABS = (("recommend", "Recommend", "tune"), ("runs", "Runs", "show_chart"), ("advisor", "Ask AI", "psychology"),
        ("knowledge", "Knowledge", "menu_book"), ("settings", "Settings", "settings"))


@contextmanager
def frame(switch_look: Callable[[bool], Any] | None = None) -> Iterator[PageLook]:
    look = PageLook()
    ui.page_title(APP_NAME)
    with ui.header().classes("rz-header rz-old-only"):
        with ui.row().classes("rz-header-row items-center gap-3 no-wrap"):
            ui.element("img").props(f'src="{LOGO_DARK}" alt="RulZ"').classes("rz-logo rz-dark-only")
            ui.element("img").props(f'src="{LOGO_LIGHT}" alt="RulZ"').classes("rz-logo rz-light-only")
            ui.label("AI Trainer Optimizer").classes("rz-wordmark gt-xs").props("role=heading aria-level=1")
            ui.space()
            ui.label(f"v{__version__}").classes("text-xs rulz-muted tabular-nums")
            if switch_look is not None:
                secondary_button("Try the new UI", "auto_awesome", lambda: switch_look(True), small=True) \
                    .props('aria-label="Try the new UI (a preview)"').classes("rz-try-new")
            with ui.button(on_click=look.toggle, color=None) \
                    .props('flat round aria-label="Switch between the dark and the light look"').classes("rz-icon-btn"):
                ui.icon("light_mode").classes("rz-dark-only")
                ui.icon("dark_mode").classes("rz-light-only")
                ui.tooltip("Switch between the dark and the light look")
    with ui.column().classes("w-full gap-3 mx-auto p-8 rz-page").style("max-width: 1280px") \
            .props("id=rz-page tabindex=-1"):
        yield look


# A dialog here is deleted as soon as it is answered, before Quasar can give the keyboard focus back to what opened it:
# the focus fell to the top of the page. This gives it back when a dialog leaves the page.
FOCUS_BACK_HEAD = """<script>
(() => {
  let last = null;
  const openers = new WeakMap();
  const box = (n) => n.nodeType === 1 && n.id.startsWith("q-portal--dialog");
  document.addEventListener("focusin", (e) => { last = e.target; });
  document.addEventListener("pointerdown", (e) => {  // clicked: only what has the focus already gets no focusin
    const at = document.activeElement;
    last = at && at !== document.body && at.contains(e.target) ? at : null;
  }, true);
  document.addEventListener("DOMContentLoaded", () => new MutationObserver((changes) => changes.forEach((c) => {
    c.addedNodes.forEach((n) => { if (box(n) && !n.contains(last)) openers.set(n, last); });
    c.removedNodes.forEach((n) => {
      const opener = box(n) && openers.get(n);
      if (opener?.isConnected && document.activeElement === document.body) opener.focus({ preventScroll: true });
    });
  })).observe(document.body, { childList: true }));
})();
</script>"""


def build_main_page() -> None:
    from . import advisor_page, knowledge_page, recommend_page, runs_page, settings_page
    from .new import style as new_style

    state = AppState()
    state.new = settings.get().ui == "new"
    ui.add_css(new_style.css())  # scoped to body.rz-new: it changes nothing while the page is in the old look
    ui.add_head_html(new_style.head_html(state.new))
    ui.add_head_html(FOCUS_BACK_HEAD)
    try:
        cid = ui.context.client.id
        _pages[cid] = state
        # on_delete, not on_disconnect: a page that lost its connection for a moment comes back as the same client
        # no parameter: NiceGUI fills a handler's only one with the client, default or not, and the page stayed for good
        ui.context.client.on_delete(lambda: _pages.pop(cid, None))
    except Exception:  # noqa: BLE001  (no client: a test that builds a page by hand)
        pass
    rail_slot = ui.element("div").classes("rz-new-only")  # the new look's rail and top bar, built on first use

    def switch(new: bool) -> None:
        switch_look(state, new, rail_slot)

    with frame(switch) as look:
        state.look = look
        if not settings.get().look_chosen:
            from .theme import choose_look
            ui.timer(0.3, lambda: choose_look(look), once=True)
        with ui.tabs().classes("rz-tabs w-full rz-old-only").props("align=left dense no-caps") as tabs:
            for key, label, icon in TABS:
                ui.tab(key, label=label, icon=icon)
        state.tabs = tabs
        waiting: dict[str, Callable[[], None]] = {}  # a tab built when it is first opened, however that happens

        def build_waiting(key: Any) -> None:
            make = waiting.pop(key, None)
            if make is not None:
                make()

        tabs.on_value_change(lambda e: build_waiting(e.value))
        # every tab is on the one page: without this it opens as far down as the one before was scrolled
        tabs.on_value_change(lambda _: ui.run_javascript("window.scrollTo(0, 0)"))
        with ui.tab_panels(tabs, value="recommend", animated=False).classes("w-full").style("background: transparent"):
            builders = {"recommend": recommend_page.build, "runs": runs_page.build, "advisor": advisor_page.build,
                        "knowledge": knowledge_page.build, "settings": settings_page.build}
            for key, _label, _icon in TABS:
                with ui.tab_panel(key).classes("p-0 pt-3 gap-3") as panel:
                    if key == "knowledge":  # the largest tab and read-only: no other tab needs it built
                        waiting[key] = lambda panel=panel: _build_into(panel, knowledge_page.build, state)
                    else:
                        builders[key](state)
    if state.new:
        build_new(state, rail_slot)


def switch_look(state: AppState, new: bool, rail_slot: Any = None, save: bool = True) -> None:
    """Switch this page between the old and the new look, in place: the tabs and everything on them stay. The choice
    is saved, so other browser tabs and the next start open in it (other open tabs switch at their next load)."""
    if new and not state.new_built:
        build_new(state, rail_slot)
    state.new = new
    if save:
        s = settings.get()
        s.ui = "new" if new else "old"
        if new and state.run is not None:  # the old look keeps no list: start it with the run that is open
            from .new.frame import remember_run
            remember_run(str(state.run.path))
        settings.save_quietly()
    if state.look is not None:
        state.look.notify()  # the chart's colours and letters differ between the looks
    ui.run_javascript(f"window.rzLook && window.rzLook({'true' if new else 'false'})")
    if state.frame is not None:
        state.frame.shown(new)


def build_new(state: AppState, rail_slot: Any) -> None:
    """Build the new look's parts once: the rail and every page's header and extras (the hooks of new_part)."""
    if state.new_built:
        return
    from .new.frame import NewFrame
    state.new_built = True
    state.frame = NewFrame(state, lambda new: switch_look(state, new, rail_slot))
    with rail_slot:
        state.frame.build()
    for hook in list(state.new_hooks):
        try:
            hook()
        except Exception:  # noqa: BLE001  (one page's extras must not stop the others)
            log.exception("building a part of the new look failed")


def scroll_to(anchor: str) -> None:
    """Scroll the page to the element with this id (a section's anchor)."""
    ui.run_javascript(f"document.getElementById({anchor!r})?.scrollIntoView({{behavior: 'smooth', block: 'start'}})")


def new_part(state: AppState, build: Callable[[], None], classes: str = "w-full") -> ui.element:
    """A place for a part of the new look (a page header, an empty state): an empty element now, filled by `build` once
    the page is in the new look (at once when it already is). Hidden in the old look."""
    slot = ui.element("div").classes(f"rz-new-only {classes}")

    def fill() -> None:
        if slot.is_deleted:
            return
        with slot:
            build()

    if state.new_built:
        fill()
    else:
        state.new_hooks.append(fill)
    return slot


def _build_into(panel: ui.element, build: Callable[[AppState], None], state: AppState) -> None:
    with panel:
        build(state)


def hinted(field: ui.element, text: str) -> Any:
    """Print a line of help under a field (and tie it to the field for a screen reader): a long label is cut off."""
    with ui.column().classes("w-full gap-1") as box:
        hint = ui.label(text).classes("text-xs rulz-muted")
    field.move(box, target_index=0)
    field.props["aria-describedby"] = hint.html_id
    return field


def section(title: str, icon: str, subtitle: str = "", step: int | None = None, view: str = "",
            anchor: str = "") -> ui.card:
    """A titled card; use as a context manager. Its icon is Material in the old look and Lucide in the new one; `step`
    numbers it as a step of a form in the new look; `view` is the view tab of the Runs tab it shows on; `anchor` is
    its element id, for a link that scrolls to it."""
    from .new.icons import SECTION_ICONS, SECTION_TINTS, svg
    card = ui.card().classes("rulz-card w-full gap-3 p-3.5" + (f" rz-v-{view}" if view else "")
                             + (" rz-anchor" if anchor else ""))
    if anchor:
        card.props(f"id={anchor}")
    with card:
        with ui.row().classes("items-center gap-3 no-wrap w-full"):
            lucide = SECTION_ICONS.get(icon)
            if lucide:
                ui.icon(icon).classes("rz-sec-icon rz-old-only")
                ui.html(svg(lucide, 24), sanitize=False)\
                    .classes(f"rz-sec-icon rz-new-only rz-tint-{SECTION_TINTS.get(lucide, 'neutral')}")
            else:
                ui.icon(icon).classes("rz-sec-icon")
            if step is not None:
                ui.label(str(step)).classes("rz-step-no rz-new-only").props(f'role=img aria-label="Step {step}"')
            with ui.column().classes("gap-0 min-w-0"):
                ui.label(title).classes("rz-title").props("role=heading aria-level=2")
                if subtitle:
                    ui.label(subtitle).classes("rz-tagline")
    return card


def simple_table(heads: Iterable[str], rows: Iterable[Iterable[Any]]) -> None:
    """A table of plain text cells made of plain elements (no HTML injection)."""
    with ui.element("table").classes("rz-set-table"):
        with ui.element("thead"), ui.element("tr"):
            for head in heads:
                with ui.element("th"):
                    ui.label(head)
        with ui.element("tbody"):
            for cells in rows:
                with ui.element("tr"):
                    for cell in cells:
                        with ui.element("td"):
                            ui.label(str(cell))


def settings_table(rows: list[tuple]) -> None:
    """key / value / why / confidence / sources rows as a table made of plain elements (no HTML injection). A row may
    carry two more items: a small muted line under the why, and the job of the run the value was copied from (then the
    confidence column shows the "Your run" chip instead of a rating), then a third: {"on_click": fn} for a "Race these"
    button under the why, or {"blocked": text} for the same button switched off with the reason in words; then a fourth:
    {"line": the result of the user's own race, "on_click": fn or None for "Use this side", "mine": the value was taken
    from that race (the "Your race" chip)}."""
    # the roles are said out loud because the new look lays the rows out as a grid in a narrow card (CSS)
    with ui.element("table").classes("rz-set-table rz-rows-table").props("role=table"):
        with ui.element("thead").props("role=rowgroup"):
            with ui.element("tr").props("role=row"):
                for head in ("Setting", "Value", "Why", "Confidence", "Sources"):
                    with ui.element("th").props("role=columnheader"):
                        ui.label(head)
        with ui.element("tbody").props("role=rowgroup"):
            for key, value, why, conf, sources, *extra in rows:
                note = extra[0] if extra else None
                run_job = extra[1] if len(extra) > 1 else None
                race = extra[2] if len(extra) > 2 else None
                raced = (extra[3] if len(extra) > 3 else None) or {}
                with ui.element("tr").props("role=row"):
                    for css, text in (("key", key), ("val", value)):
                        with ui.element("td").classes(css).props("role=cell"):
                            ui.label(text)
                    with ui.element("td").classes("why").props("role=cell"):
                        ui.label(why)
                        if note:
                            ui.label(note).classes("text-xs rulz-muted")
                        if raced.get("line"):
                            ui.label(raced["line"]).classes("text-xs rulz-muted")
                        if raced.get("on_click"):
                            secondary_button("Use this side", "check", raced["on_click"], small=True)
                        if race:
                            race_button(race)
                    with ui.element("td").classes("conf").props("role=cell"):
                        if raced.get("mine"):
                            your_race_chip()
                        elif run_job is not None:
                            your_run_chip(run_job)
                        else:
                            conf_chip(conf)
                    with ui.element("td").classes("src").props("role=cell"):
                        ui.label(sources)


def source_texts(k: Any, model_id: str, ids: list[str]) -> list[str]:
    """What each source id of a setting stands for in words; the id itself when it cannot be looked up."""
    from .. import knowledge

    out = []
    for sid in ids:
        try:
            out.append(knowledge.source_text(k, model_id, sid))
        except Exception:  # noqa: BLE001
            out.append(sid)
    return out


def evaluate_lines(evaluate: dict) -> None:
    """The "how to judge the checkpoints" lines of a model: "key: value", and a list as its own lines under the key."""
    for key, val in evaluate.items():
        if isinstance(val, list):
            ui.label(f"{key}:").classes("text-sm font-semibold")
            for v in val:
                ui.label(f"- {v}").classes("text-sm")
        else:
            ui.label(f"{key}: {val}").classes("text-sm")


RACE_TIP = ("Train the recommendation and the other side or sides of this disputed setting on the same images, "
            "and read which one wins from the likeness probes.")


def race_button(race: dict) -> ui.button:
    """The "Race these" button of a disputed setting's row (see settings_table for the race dict)."""
    btn = secondary_button("Race these", "compare_arrows", race.get("on_click"), small=True)
    with btn:
        ui.tooltip(RACE_TIP)
    if race.get("blocked"):
        btn.disable()
        ui.label(str(race["blocked"])).classes("text-xs rulz-muted")
    return btn


def provider_choices() -> tuple[dict[str, str], dict[str, Any], str | None]:
    """The Ask AI providers as the Advisor page lists them: ({id: label, "(not installed)" when missing}, {id: path or
    None}, the id that starts selected: Settings' default when it is installed, else the first installed one, else
    None). Looks for the programs on PATH: run it off the UI thread when it matters."""
    from .. import advisor

    found = advisor.available()
    options = {p: advisor.PROVIDER_LABELS[p] + ("" if found[p] else " (not installed)") for p in advisor.PROVIDERS}
    wanted = settings.get().advisor
    first = wanted if wanted in advisor.PROVIDERS and found.get(wanted) else \
        next((p for p in advisor.PROVIDERS if found.get(p)), None)
    return options, found, first
