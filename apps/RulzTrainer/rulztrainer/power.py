"""After-queue actions: put this PC to sleep, hibernate it, shut it down or run a command.

Standard library only. Nothing here decides when: the WebUI starts a countdown when the queue runs empty, holds it
while only a vast.ai download is in the way, asks blockers() again when it ends, and only then calls run(). RULZ_POWER_DRY_RUN=1 makes run() report the command
instead of running it (tests, and trying the setting out)."""
from __future__ import annotations

import os
import subprocess
import sys

from rulztrainer import notify

ACTIONS = ("nothing", "sleep", "hibernate", "shutdown", "command")
LABELS = {"nothing": "Do nothing", "sleep": "Sleep", "hibernate": "Hibernate", "shutdown": "Shut down",
          "command": "Run a command"}
VERBS = {"sleep": "go to sleep", "hibernate": "hibernate", "shutdown": "shut down", "command": "run your command"}
COUNTDOWN_SECONDS = 60
DEFAULTS = {"action": "nothing", "command": ""}

_WIN_SLEEP = ("Add-Type -AssemblyName System.Windows.Forms; "
              "[System.Windows.Forms.Application]::SetSuspendState('Suspend', $false, $false)")


def command_for(action: str, platform: str = sys.platform) -> list[str] | None:
    """The argument list that does an action on a platform; None for "nothing", "command" and an unknown action."""
    if platform.startswith("win"):
        return {"shutdown": ["shutdown", "/s", "/t", "0"],
                "hibernate": ["shutdown", "/h"],
                "sleep": ["powershell", "-NoProfile", "-Command", _WIN_SLEEP]}.get(action)
    return {"sleep": ["systemctl", "suspend"], "hibernate": ["systemctl", "hibernate"],
            "shutdown": ["systemctl", "poweroff"]}.get(action)


def run(action: str, user_command: str = "", dry_run: bool | None = None,
        platform: str = sys.platform) -> tuple[bool, str]:
    """Do an action. Returns (ok, what): the command it ran, or in a dry run the command it would run. The user's
    own command runs through the shell (they typed it). Never raises."""
    if dry_run is None:
        dry_run = os.environ.get("RULZ_POWER_DRY_RUN") == "1"
    if action == "command":
        cmd = (user_command or "").strip()
        if not cmd:
            return False, "No command was set."
        if dry_run:
            return True, f"dry run: {cmd}"
        try:
            subprocess.Popen(cmd, shell=True)  # noqa: S602  (the user's own command)
        except OSError as e:
            return False, f"The command did not start: {e}"
        return True, cmd
    argv = command_for(action, platform)
    if argv is None:
        return False, "Nothing to do." if action == "nothing" else f"Unknown action: {action}"
    shown = " ".join(argv[:3]) + (" ..." if len(argv) > 3 else "")
    if dry_run:
        return True, "dry run: " + " ".join(argv)
    try:
        subprocess.Popen(argv)
    except OSError as e:
        return False, f"{shown} did not start: {e}"
    return True, shown


def blockers(run_active: bool = False, waiting: int = 0, lora_test: bool = False, fleet_runs: int = 0,
             fleet_waiting: int = 0, sends: int = 0, downloads: int = 0, remote_render: bool = False,
             auto_tests: int = 0) -> list[str]:
    """Reasons not to act now, as short sentences (empty: go ahead). A pure function of what the caller can see."""
    out = []
    if run_active:
        out.append("a run is still running")
    if waiting:
        out.append(f"{waiting} run{'s are' if waiting != 1 else ' is'} waiting in the queue")
    if lora_test:
        out.append("a LoRA test is running")
    if auto_tests:
        out.append(f"{auto_tests} automatic LoRA test{'s are' if auto_tests != 1 else ' is'} waiting to start")
    if fleet_runs:
        out.append(f"{fleet_runs} vast.ai run{'s are' if fleet_runs != 1 else ' is'} active")
    if fleet_waiting:
        out.append(f"{fleet_waiting} vast.ai run{'s are' if fleet_waiting != 1 else ' is'} waiting in the Fleet queue")
    if sends:
        out.append("a send to vast.ai is in progress")
    if downloads:
        out.append("a download from vast.ai is in progress")
    if remote_render:
        out.append("rendering on this PC is running")
    return out


class AfterQueue:
    """The one-shot "when the queue is empty" action and its countdown. It is a state machine only: the WebUI feeds it
    the queue's state and calls finish() when due(). After it fires or is cancelled the action goes back to
    "nothing" (and save(action, command) is told, so the setting file follows)."""

    def __init__(self, now=None, seconds: float = COUNTDOWN_SECONDS, save=None):
        import threading
        import time

        self.now = now or time.time
        self.seconds = seconds
        self.save = save
        self._lock = threading.Lock()
        self.action, self.command = "nothing", ""
        self.deadline: float | None = None
        self._held = False  # the countdown waits for something (hold); deadline is None then
        self._notice = ""

    def configure(self, action: str, command: str = "") -> None:
        """What the user chose (not saved from here: the caller saves what they chose)."""
        with self._lock:
            self.action = action if action in ACTIONS else "nothing"
            self.command = str(command or "")
            if self.action == "nothing":
                self.deadline, self._held = None, False

    def counting(self) -> bool:
        """An action is on its way: the countdown runs, or it is held and will start again."""
        return self.deadline is not None or self._held

    def held(self) -> bool:
        return self._held

    def seconds_left(self) -> int | None:
        with self._lock:
            return None if self.deadline is None else max(0, int(self.deadline - self.now() + 0.999))

    def due(self) -> bool:
        with self._lock:
            return self.deadline is not None and self.now() >= self.deadline

    def on_queue_empty(self) -> str | None:
        """The queue has just become empty: start the countdown when an action is set. Returns the sentence that
        says so (for the notification), or None when nothing was started."""
        with self._lock:
            if self.action in ("nothing",) or self.counting():
                return None
            self.deadline = self.now() + self.seconds
            return f"The PC will {VERBS[self.action]} in {int(self.seconds)} s"

    def hold(self) -> bool:
        """Something that only has to be waited for is in the way: the countdown stops, the action stays chosen.
        True when a countdown was running."""
        with self._lock:
            if self.deadline is None:
                return False
            self.deadline, self._held = None, True
            return True

    def resume(self) -> bool:
        """The wait is over: a full countdown starts again. True when it was held."""
        with self._lock:
            if not self._held:
                return False
            self.deadline, self._held = self.now() + self.seconds, False
            return True

    def _reset(self, notice: str) -> None:
        self.action, self.command, self.deadline, self._notice = "nothing", "", None, notice
        self._held = False

    def _saved(self) -> None:
        if self.save is not None:
            try:
                self.save("nothing", "")
            except Exception:  # noqa: BLE001  (the file is read-only or gone: the action is off in memory anyway)
                pass

    def cancel(self, why: str = "Cancelled") -> bool:
        """End the countdown (running or held) and switch the action off. False when there was none."""
        with self._lock:
            if not self.counting():
                return False
            self._reset(why)
        self._saved()
        return True

    def finish(self, blocked: list[str], dry_run: bool | None = None, platform: str = sys.platform) -> tuple[str, str]:
        """The countdown ended: ("blocked", why) when anything still runs, else the result of run():
        ("done", what) or ("failed", why). Either way the action is off afterwards."""
        with self._lock:
            action, command = self.action, self.command
            if blocked:
                text = "Not doing it: " + "; ".join(blocked)
                self._reset(text)
                status = "blocked"
            else:
                status = ""
        if status == "blocked":
            self._saved()
            return "blocked", text
        ok, what = run(action, command, dry_run=dry_run, platform=platform)
        with self._lock:
            self._reset(f"The PC is doing it ({what})" if ok else what)
        self._saved()
        return ("done" if ok else "failed"), what

    def take_notice(self) -> str:
        """The last thing that ended the countdown, once."""
        with self._lock:
            text, self._notice = self._notice, ""
            return text


# ---- settings (the "after_queue" key of .rulz_settings.json)

def load(path) -> dict:
    data = notify.read_key(path, "after_queue")
    out = dict(DEFAULTS)
    if isinstance(data, dict):
        if data.get("action") in ACTIONS:
            out["action"] = data["action"]
        out["command"] = str(data.get("command") or "")
    return out


def save(path, data: dict) -> None:
    action = data.get("action") if data.get("action") in ACTIONS else "nothing"
    notify.write_key(path, "after_queue", {"action": action, "command": str(data.get("command") or "")})
