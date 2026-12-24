# Copied from rulztrainer 4.22.0 rulztrainer/power.py
# Adapted for RulZ Music Trainer: actions only; the state machine is in webui/watchers.py
"""After-queue actions: put this PC to sleep, hibernate it, shut it down or run a command. And the opposite: keep Windows
awake while the run queue works (keep_awake).

Standard library only. Nothing here decides when: webui/watchers.py waits, settles and counts down, checks its blockers
again, and only then calls run(). RULZMUSIC_POWER_DRY_RUN=1 (or true / yes) makes run() report the command instead of
running it (tests, and trying the setting out)."""
from __future__ import annotations

import os
import subprocess
import sys

ACTIONS = ("nothing", "sleep", "hibernate", "shutdown", "command")
LABELS = {"nothing": "Do nothing", "sleep": "Sleep", "hibernate": "Hibernate", "shutdown": "Shut down",
          "command": "Run a command"}
VERBS = {"sleep": "go to sleep", "hibernate": "hibernate", "shutdown": "shut down", "command": "run your command"}
DRY_RUN_ENV = "RULZMUSIC_POWER_DRY_RUN"  # MT: was RULZ_POWER_DRY_RUN

_WIN_SLEEP = ("Add-Type -AssemblyName System.Windows.Forms; "
              "[System.Windows.Forms.Application]::SetSuspendState('Suspend', $false, $false)")


def dry_run_enabled() -> bool:
    """MT: RULZMUSIC_POWER_DRY_RUN set to 1, true or yes (any case)."""
    return os.environ.get(DRY_RUN_ENV, "").strip().lower() in ("1", "true", "yes")


def keep_awake(on: bool, platform: str = sys.platform) -> None:
    """Keep Windows from going to sleep by itself (on), or let it again (off); the screen may still turn off. Nothing on
    other systems. Windows ties it to the calling thread: call both from the same one, and it ends with that thread."""
    if not platform.startswith("win"):
        return
    import ctypes

    flags = 0x80000000 | (0x00000001 if on else 0)  # ES_CONTINUOUS, ES_SYSTEM_REQUIRED
    if not ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags)):
        raise OSError("Windows refused to be kept awake")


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
    """Do an action. Returns (ok, what): the command it ran, or in a dry run the command it would run, or the error
    text. The user's own command runs through the shell (they typed it) and is never started when empty. Never
    raises."""
    if dry_run is None:
        dry_run = dry_run_enabled()
    if action == "command":
        cmd = (user_command or "").strip()
        if not cmd:
            return False, "No command was set."
        if dry_run:
            return True, f"dry run: {cmd}"
        try:
            subprocess.Popen(cmd, shell=True)  # noqa: S602  (the user's own command)
        except (OSError, ValueError) as e:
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
    except (OSError, ValueError) as e:
        return False, f"{shown} did not start: {e}"
    return True, shown
