"""Send to in RulZ AI Trainer (docs/send-to-contract.md in the suite repository).

Receiving: the launcher leaves a hand-over file when RulZ Training Captioner sends a dataset folder. One poller thread of
the WebUI process (started with the server, stopped at its shutdown) takes such files at once, also while a training
runs, into a small in-memory inbox: at most 10 entries, equal folders merged. Both UIs show the inbox the same way, to a
page on this PC only ("Folder sent from <app>", Use as dataset, Dismiss). The first answer counts for every tab: an
accepted or dismissed entry leaves the inbox, and accepting is atomic (claim, add, and the entry comes back when the
add did not work), so two tabs clicking at once add the folder once. Nothing here changes a draft or a dataset list by
itself.

Sending: a LoRA that was copied into ComfyUI's loras folder goes to RulZ Render, which chooses LoRAs by the name ComfyUI
lists them by. lora_name() works that name out from the configured folder and the copy's path as text (the folder may be
a \\\\wsl.localhost path), and studio_refusal() says what cannot be sent and what to do instead.

The shared module (rulz_sendto.py, the same bytes in every app that sends or receives) is imported only when it is
needed: this file is imported only where the WebUI runs on this Windows PC, never on a vast.ai instance, and nothing in
it runs at import. Every function that touches the disk blocks: call it off the event loop."""
from __future__ import annotations

import json
import os
import secrets
import struct
import threading
import time
from pathlib import Path
from typing import Callable, NamedTuple

APP_ID = "rulz-trainer"
APP_NAME = "RulZ AI Trainer"
STUDIO_ID = "rulz-studio"
STUDIO_NAME = "RulZ Render"
STOP_WAIT = 1.0  # seconds stop() waits for the looks in progress (all together), no longer
MAX_LOOKS = 8  # looks running at once: more than this are only stuck ones, and each one holds a file it took
POLL_SECONDS = 2.0
MAX_ENTRIES = 10
AVAILABLE_SECONDS = 3.0  # how long a look at the launcher's shortcut is believed when no poller refreshes it
ASKED = f"Asked the launcher to open this in {STUDIO_NAME}"
SENT_FROM = "Folder sent from"
ADDED_NOTE = "Your other datasets and settings are unchanged."
ALREADY_ANSWERED = "This folder was already answered in another window."
HEADER_MAX = 64 << 20  # a safetensors header larger than this is not read (not a LoRA file)
DELTA_SUFFIX = "_finetune.safetensors"  # a fine-tune's delta file (finetune.DELTA_SUFFIX)
# tensor name parts that mark an adapter file that did not come from this trainer (this trainer's own files all carry
# the rulztrainer_version metadata)
ADAPTER_MARKS = ("lora", "lokr", "hada_", "oft_blocks", "boft", "dora_scale", "glora")


class SendToError(Exception):
    """Why something cannot be sent, in plain words for the user."""

    def __init__(self, text: str):
        super().__init__(text)
        self.text = text


# ---- what ComfyUI lists a copied LoRA as ------------------------------------------------------------------------------


def _parts(path) -> list[str]:
    return [p for p in str(path).replace("/", "\\").split("\\") if p]


def lora_name(configured: str, target) -> str:
    """The name ComfyUI lists the copy at `target` by: its path below ComfyUI's loras folder, with `/`. `configured` is
    the folder Copy to ComfyUI is set to. It may be the loras folder itself or one inside it (.../models/loras/krea2):
    the name then starts below the folder called loras (the one under a folder called models when there are several,
    else the last). A configured path with no folder called loras counts as the loras folder. Text work on Windows
    path parts only: nothing here asks the file system, so a \\\\wsl.localhost folder is fine. SendToError when the copy
    is not below the folder or the name does not fit the contract."""
    from . import rulz_sendto

    base, parts = _parts(configured), _parts(target)
    if len(parts) <= len(base) or [p.lower() for p in parts[:len(base)]] != [p.lower() for p in base]:
        raise SendToError("The copy is not inside the ComfyUI LoRA folder, so its name there cannot be worked out.")
    marked = [i for i, p in enumerate(base) if p.lower() == "loras"]
    under_models = [i for i in marked if i > 0 and base[i - 1].lower() == "models"]
    root = (under_models or marked or [len(base) - 1])[-1] + 1
    name = "/".join(parts[root:])
    why = rulz_sendto.lora_name_problem(name)
    if why:
        raise SendToError(f"RulZ Render cannot be asked for this file: {why}.")
    return name


# ---- what cannot be sent ----------------------------------------------------------------------------------------------

PAIR = ("This LoRA is a pair of expert files (high noise and low noise), and RulZ Render needs both of them. Sending a "
        "pair is not possible in this version: use Copy to ComfyUI and pick the pair in ComfyUI.")
DELTA = ("{name} is a fine-tune's delta file, not a LoRA, and ComfyUI cannot load it. Send one of the run's LoRA files "
         "instead, or extract a LoRA from the delta first (python -m rulztrainer.extract_finetune).")
NOT_LORA = ("{name} holds no LoRA layers (it looks like a whole model), so ComfyUI cannot load it as a LoRA. Send one "
            "of the run's LoRA files instead.")
UNREADABLE = "{name} could not be read as a safetensors file ({why}), so it was not sent."
INSTEAD = {"pan2": "Use Copy to ComfyUI and load it in a ComfyUI build with PAN 2 support."}


def read_header(path) -> dict:
    """A safetensors file's header (tensor names and "__metadata__"), without reading a tensor. No torch. ValueError
    when there is no header, or the file is shorter than the header's largest data offset says (a half-written copy)."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError("too short")
        n = struct.unpack("<Q", head)[0]
        if not 0 < n <= HEADER_MAX:
            raise ValueError("no safetensors header")
        data = json.loads(f.read(n).decode("utf-8"))
        size = os.fstat(f.fileno()).st_size
    if not isinstance(data, dict):
        raise ValueError("no safetensors header")
    need = 0
    for k, v in data.items():
        offsets = v.get("data_offsets") if k != "__metadata__" and isinstance(v, dict) else None
        if isinstance(offsets, list) and len(offsets) == 2 and all(isinstance(o, int) for o in offsets):
            need = max(need, offsets[1])
    if 8 + n + need > size:
        raise ValueError("the file is shorter than its header says: a half-written copy?")
    return data


def studio_refusal(files, arch: str = "", read: Callable = read_header) -> str | None:
    """None when this run's file can go to RulZ Render, else why not and what to do instead. `files` are the files of
    the picked row (two or more are an expert pair); `arch` the run's model family ("" when unknown). Refused: an
    expert pair or one expert's file (Studio needs both), a family ComfyUI's LoRA loader cannot load as saved (the
    families comfycopy.family_note names), a fine-tune's delta file, and a file that is not a LoRA. An extracted
    fine-tune LoRA is a LoRA and goes. Reads the file's header: blocks."""
    from . import ckptnames, comfycopy

    paths = [Path(f) for f in files]
    if len(paths) != 1:
        return PAIR
    path = paths[0]
    stem = path.name[:-len(ckptnames.SUFFIX)] if path.name.lower().endswith(ckptnames.SUFFIX) else path.stem
    if ckptnames.split_expert(stem)[1] is not None:
        return PAIR
    note = comfycopy.family_note(arch)
    if note:
        return " ".join(part for part in (f"Not sent to {STUDIO_NAME}.", note, INSTEAD.get((arch or "").lower(), ""))
                        if part)
    if path.name.endswith(DELTA_SUFFIX):
        return DELTA.format(name=path.name)
    try:
        header = read(path)
    except (OSError, ValueError, UnicodeDecodeError) as e:
        return UNREADABLE.format(name=path.name, why=str(e) or type(e).__name__)
    meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    keys = [k for k in header if k != "__metadata__"]
    if meta.get("rulztrainer_finetune") == "deltas" or any(k.endswith(".delta") for k in keys):
        return DELTA.format(name=path.name)
    if not keys:  # (no tensors at all: nothing a loader could use, whatever its metadata says)
        return NOT_LORA.format(name=path.name)
    if "rulztrainer_version" not in meta and not any(mark in k.lower() for k in keys for mark in ADAPTER_MARKS):
        return NOT_LORA.format(name=path.name)
    return None


# ---- the service ------------------------------------------------------------------------------------------------------


class Used(NamedTuple):
    """The answer of use_folder: status is "added" (text: the folder as the dataset list keeps it), "refused" (text: the
    app's own refusal; the entry is back in the inbox) or "gone" (someone answered it first)."""
    status: str
    text: str = ""


class SendTo:
    """The inbox, its poller and the send, for one WebUI process. `module` is the shared Send to module (rulz_sendto;
    imported when first needed, and None without one: the service then sees nothing and sends nothing), `start` opens the
    launcher's shortcut for a send (Explorer by default; a test gives its own), `interval` the poll in seconds."""

    def __init__(self, module=None, start: Callable | None = None, interval: float = POLL_SECONDS):
        self._module = module
        self._loaded = module is not None
        self._start = start
        self.interval = interval
        self._lock = threading.Lock()
        self._entries: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._looks: list[threading.Thread] = []  # the looks (one thread each) that may still be running
        self._available = False
        self._available_at = float("-inf")
        self.version = 0  # counts every change of the inbox: a page that holds the number sees at once whether to redraw

    # ---- the module and the launcher
    def module(self):
        if not self._loaded:
            self._loaded = True
            try:
                from . import rulz_sendto

                self._module = rulz_sendto
            except ImportError:
                self._module = None
        return self._module

    def _look(self) -> bool:
        mod = self.module()
        try:
            found = bool(mod is not None and mod.available())
        except Exception:  # noqa: BLE001  (a look never raises)
            found = False
        self._available, self._available_at = found, time.monotonic()
        return found

    def can_send(self) -> bool:
        """True when the launcher's shortcut is there (looked at again every poll; without a poller, every 3 s)."""
        if self._thread is None and time.monotonic() - self._available_at > AVAILABLE_SECONDS:
            self._look()
        return self._available

    def can_receive(self) -> bool:
        mod = self.module()
        try:
            return bool(mod is not None and mod.can_receive())
        except Exception:  # noqa: BLE001
            return False

    # ---- the poller
    def start(self) -> None:
        """Start looking in the inbox (once). A thread of its own: the event loop never waits for the disk."""
        with self._lock:
            if self._thread is not None:
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="rulz-sendto", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """End the poller (the WebUI is shutting down). It never waits long: a look stuck on a slow or dead drive is left
        behind (its thread is a daemon and ends with the process; what it finds later is dropped), after STOP_WAIT seconds
        at most for all the looks together."""
        self._stop.set()
        with self._lock:
            thread, self._thread = self._thread, None
            looks = list(self._looks)
        end = time.monotonic() + STOP_WAIT
        for t in ([thread] if thread is not None else []) + looks:
            if t is not threading.current_thread():
                t.join(timeout=max(0.0, end - time.monotonic()))

    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def looking(self) -> int:
        """How many looks are running now (a stuck one stays counted until its disk answers)."""
        with self._lock:
            return sum(1 for t in self._looks if t.is_alive())

    def _run(self) -> None:
        """The ticker: every `interval` it starts one look on a thread of its own, so a look stuck on a dead drive holds
        back neither the next looks nor the launcher check nor the shutdown."""
        while not self._stop.is_set():
            self._start_look()
            if self._stop.wait(self.interval):
                break

    def _start_look(self) -> bool:
        """Start one look unless the poller is stopped or MAX_LOOKS (stuck ones, in practice) are running."""
        with self._lock:
            if self._stop.is_set():
                return False
            self._looks = [t for t in self._looks if t.is_alive()]
            if len(self._looks) >= MAX_LOOKS:
                return False
            t = threading.Thread(target=self.poll_once, name="rulz-sendto-look", daemon=True)
            self._looks.append(t)
        t.start()
        return True

    def poll_once(self) -> int:
        """One look in the inbox of the launcher: what arrived goes into the in-memory inbox. Returns how many entries
        were added. Never raises."""
        added = 0
        try:
            self._look()
            mod = self.module()
            if mod is None or not mod.can_receive():
                return 0
            for arrival in mod.poll(APP_ID):
                if self._stop.is_set() and threading.current_thread().name == "rulz-sendto-look":
                    break  # (the WebUI is shutting down: nobody to show it to)
                added += 1 if self.add(arrival) else 0
        except Exception:  # noqa: BLE001  (a poll must never end the thread)
            pass
        return added

    # ---- the inbox
    def add(self, arrival) -> bool:
        """An Arrival (rulz_sendto) into the inbox: a folder, or the sentence that says why what was sent cannot be
        used. An equal folder (or an equal sentence) that is waiting already is not added again; when 10 wait, the oldest
        goes. Returns whether the inbox changed."""
        mod = self.module()
        who = mod.display_name(arrival.sender) if mod is not None else "another app"
        request = getattr(arrival, "request", None)
        entry: dict | None = None
        if request is not None and request.kind == "folder" and len(request.paths) == 1:
            entry = {"sender": arrival.sender, "from": who, "path": request.paths[0], "problem": None}
        elif request is not None:
            entry = {"sender": arrival.sender, "from": who, "path": None,
                     "problem": f"{who} sent something that {APP_NAME} cannot use here."}
        elif getattr(arrival, "problem", None):
            entry = {"sender": arrival.sender, "from": who, "path": None, "problem": str(arrival.problem)}
        if entry is None:
            return False
        with self._lock:
            if self._has(entry):
                return False
            entry["id"] = secrets.token_hex(8)
            self._entries.append(entry)
            del self._entries[:-MAX_ENTRIES]
            self.version += 1
        return True

    def _has(self, entry: dict) -> bool:
        same = _key(entry)
        return any(_key(e) == same for e in self._entries)

    def entries(self, local: bool) -> list[dict]:
        """What a page may show: the waiting entries, oldest first, as {id, sender, from, path, problem}. A page that is
        not on this PC gets nothing: neither the path nor a way to act."""
        if not local:
            return []
        with self._lock:
            return [{k: e[k] for k in ("id", "sender", "from", "path", "problem")} for e in self._entries]

    def claim(self, entry_id) -> dict | None:
        """Take an entry out of the inbox for an answer, or None when it is not there (answered, or never was). Of two
        callers at the same moment, one gets it. restore() puts it back."""
        with self._lock:
            for i, e in enumerate(self._entries):
                if e["id"] == entry_id:
                    self._entries.pop(i)
                    self.version += 1
                    return {**e, "_at": i}
        return None

    def restore(self, entry: dict) -> None:
        """A claimed entry back where it was (the add did not work). Not twice: an equal entry that came meanwhile stays.
        It always survives: the inbox may hold more than MAX_ENTRIES until the next arrival drops its oldest."""
        at = int(entry.get("_at", 0))
        entry = {k: v for k, v in entry.items() if k != "_at"}
        with self._lock:
            if self._has(entry) or any(e["id"] == entry["id"] for e in self._entries):
                return
            self._entries.insert(min(at, len(self._entries)), entry)
            self.version += 1

    def dismiss(self, entry_id) -> bool:
        """Drop an entry. False when it was not there (answered in another window)."""
        return self.claim(entry_id) is not None

    def use_folder(self, entry_id, add: Callable[[str], tuple]) -> Used:
        """Accept a folder: claim the entry, then `add(path)` (the app's add-a-dataset-folder: (ok, why, rel)). A refusal
        or an exception puts the entry back, so it can still be dismissed or tried again."""
        entry = self.claim(entry_id)
        if entry is None:
            return Used("gone", ALREADY_ANSWERED)
        if not entry.get("path"):  # a message, not a folder
            self.restore(entry)
            return Used("refused", "There is no folder to add here. Dismiss this message.")
        try:
            ok, why, rel = add(entry["path"])
        except Exception as e:  # noqa: BLE001
            self.restore(entry)
            return Used("refused", f"The folder could not be added: {e}")
        if not ok:
            self.restore(entry)
            return Used("refused", str(why))
        return Used("added", str(rel))

    # ---- sending
    def send_lora(self, run_file, lora: str) -> str:
        """Ask the launcher to open this LoRA in RulZ Render: `run_file` is the run's own file (an absolute path on this
        PC, as the contract wants it) and `lora` its name in ComfyUI (lora_name). SendToError when it cannot be done."""
        mod = self.module()
        if mod is None:
            raise SendToError("Send to is not available here.")
        try:
            return mod.send(APP_ID, STUDIO_ID, "lora", [os.path.abspath(str(run_file))], lora, start=self._start)
        except mod.SendError as e:
            raise SendToError(str(e)) from None

    def studio_refusal(self, files, arch: str = "") -> str | None:
        return studio_refusal(files, arch)

    def lora_name(self, configured: str, target) -> str:
        return lora_name(configured, target)

    @staticmethod
    def asked_text() -> str:
        return ASKED

    @staticmethod
    def added_text(rel: str) -> str:
        return added_text(rel)

    @staticmethod
    def in_list_text(rel: str) -> str:
        return in_list_text(rel)

    def path_problem(self, run_file) -> str | None:
        """Why the run's file cannot be named in a request (the contract's path rule), or None."""
        mod = self.module()
        if mod is None:
            return "Send to is not available here."
        why = mod.path_problem("lora", os.path.abspath(str(run_file)))
        return None if why is None else f"This LoRA's folder cannot be handed over ({why}). Use Copy to ComfyUI instead."


def _key(entry: dict) -> tuple:
    path = entry.get("path")
    return ("folder", os.path.normcase(os.path.abspath(path))) if path else ("problem", entry.get("problem"))


# ---- the wording both UIs share ---------------------------------------------------------------------------------------


def banner_text(entry: dict) -> str:
    """The line a page shows for an entry: "Folder sent from RulZ Training Captioner: F:\\cats", or the problem."""
    return str(entry["problem"]) if entry.get("problem") else f"{SENT_FROM} {entry['from']}: {entry['path']}"


def added_text(rel: str) -> str:
    return f"Added {rel} to the datasets ticked for the next run. {ADDED_NOTE}"


def in_list_text(rel: str) -> str:
    """The folder joined the dataset list, but a later step did not work: it is not ticked for the next run (yet)."""
    return f"{rel} is in the dataset list, but it could not be ticked for the next run. Tick it on the Train page."
