"""Commands from other programs on this PC: the one handler behind ``rcl`` (local socket) and the HTTP
control service.

A request is a dict ``{"cmd": "start" | "stop" | "stop-all" | "status", "name": str}``; the reply is a dict
``{"ok": bool, "code": int, "message": str, ...}``. Nothing here knows about sockets or Qt, so both ways in
share every rule, and the tests drive it with a fake window.

The window side (``ControlTarget``) does the real work. Its start is the launcher's one "nobody is watching"
start: it never shows a dialog, and anything a manual start would ask about refuses the start instead.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .model import Profile
from .pipename import ORPHAN_SUFFIX

# Reply codes; rcl uses them as its exit code.
OK = 0
USAGE = 2           # unknown command, missing or wrong arguments, or a name that matches several configurations
UNKNOWN_NAME = 3    # no configuration has that name or id
REFUSED = 4         # the start checks found a problem (the reply lists them in "reasons")
NOT_AVAILABLE = 5   # the launcher is closing (or, in rcl, cannot be reached)

# Where a command came from; the window writes it in the log ("Started by rcl").
SOURCE_RCL = "rcl"
SOURCE_HTTP = "http"
SOURCE_AUTOSTART = "autostart"

COMMANDS = ("start", "stop", "stop-all", "status")
_KEYS = {"cmd", "name"}
MAX_NAME = 1000


@dataclass
class StartResult:
    """What an unattended start did with each configuration it was given (by profile id)."""
    started: list[str] = field(default_factory=list)          # handed to the instance manager
    already: list[str] = field(default_factory=list)          # already running, starting or queued
    stopping: list[str] = field(default_factory=list)         # stopping (also in refused): not started
    refused: dict[str, list[str]] = field(default_factory=dict)   # id -> reasons
    unavailable: bool = False                                 # nothing was done (closing, or see message)
    message: str = ""     # why it is unavailable when not because the launcher is closing


class ControlTarget(Protocol):
    """What the handler needs from the window."""

    def control_available(self) -> bool: ...

    def control_profiles(self) -> list[Profile]: ...

    def control_orphans(self) -> list[Profile]: ...   # running, configuration deleted: stop only

    def start_unattended(self, profiles: list[Profile], source: str) -> StartResult: ...

    def stop_by_command(self, profile_id: str) -> str: ...   # "stopping", "cancelled" or "not running"

    def stop_all_by_command(self) -> None: ...

    def control_status(self) -> list[dict]: ...


def stopping_text(name: str) -> str:
    return f"'{name}' is stopping. Start it again when it has stopped."


def reply(code: int, message: str, **extra: Any) -> dict:
    data = {"ok": code == OK, "code": code, "message": message}
    data.update(extra)
    return data


def usage(message: str) -> dict:
    return reply(USAGE, message)


def find_profiles(profiles: list[Profile], name: str) -> list[Profile]:
    """The configurations a name stands for: the same name (ignoring case and the spaces around it) or the
    same id. More than one means the name is not enough to pick one.

    An id match wins over name matches (a configuration may be named like another one's id), so every
    configuration can always be reached by its id."""
    key = name.strip()
    folded = key.casefold()
    by_id = [p for p in profiles if p.id.casefold() == folded]
    if len(by_id) == 1:
        return by_id
    found: list[Profile] = []
    for profile in profiles:
        if profile.id.casefold() == folded or profile.name.strip().casefold() == folded:
            found.append(profile)
    return found


def find_orphans(orphans: list[Profile], name: str) -> list[Profile]:
    """Like ``find_profiles``, for running servers whose configuration was deleted; the name may also be
    given as the status lists it, with ORPHAN_SUFFIX."""
    found = find_profiles(orphans, name)
    key = name.strip()
    if not found and key.casefold().endswith(ORPHAN_SUFFIX.casefold()):
        found = find_profiles(orphans, key[:-len(ORPHAN_SUFFIX)])
    return found


def _check_request(request: Any) -> tuple[str, str] | dict:
    """(command, name) for a well-formed request, else a usage reply."""
    if not isinstance(request, dict):
        return usage("The request must be a JSON object.")
    unknown = sorted(str(k) for k in request if k not in _KEYS)
    if unknown:
        return usage(f"Unknown field: {', '.join(unknown)}.")
    cmd = request.get("cmd")
    if not isinstance(cmd, str) or cmd not in COMMANDS:
        return usage(f"Unknown command. Use one of: {', '.join(COMMANDS)}.")
    name = request.get("name")
    if cmd in ("start", "stop"):
        if not isinstance(name, str) or not name.strip():
            return usage(f"'{cmd}' needs the name of a configuration.")
        if len(name) > MAX_NAME:
            return usage("The name is too long.")
        return cmd, name
    if name is not None:
        return usage(f"'{cmd}' takes no name.")
    return cmd, ""


def handle(target: ControlTarget, request: Any, source: str) -> dict:
    """Run one request against the window and return the reply. Never raises: an unexpected error becomes
    a reply, so no error dialog can appear on a path nobody is watching."""
    try:
        return _handle(target, request, source)
    except Exception as exc:   # noqa: BLE001 - the reply is the only place this can go
        return reply(NOT_AVAILABLE, f"The launcher could not run the command: {exc}")


def _handle(target: ControlTarget, request: Any, source: str) -> dict:
    checked = _check_request(request)
    if isinstance(checked, dict):
        return checked
    cmd, name = checked
    if not target.control_available():
        return reply(NOT_AVAILABLE, "The launcher is closing.")
    if cmd == "status":
        return reply(OK, "", configurations=target.control_status())
    if cmd == "stop-all":
        target.stop_all_by_command()
        return reply(OK, "Stopping every configuration.")

    found = find_profiles(target.control_profiles(), name)
    if not found and cmd == "stop":   # a deleted configuration can be stopped, never started
        found = find_orphans(target.control_orphans(), name)
    if not found:
        return reply(UNKNOWN_NAME, f"No configuration is called '{name.strip()}'.")
    if len(found) > 1:
        listing = "; ".join(f"'{p.name}' (id {p.id})" for p in found)
        return reply(USAGE, f"Several configurations match '{name.strip()}': {listing}. Use the id instead.",
                     matches=[{"name": p.name, "id": p.id} for p in found])
    profile = found[0]
    who = {"name": profile.name, "id": profile.id}

    if cmd == "stop":
        state = target.stop_by_command(profile.id)
        messages = {"stopping": f"Stopping '{profile.name}'.",
                    "cancelled": f"'{profile.name}' was waiting to start and will not start now.",
                    "not running": f"'{profile.name}' is not running."}
        return reply(OK, messages.get(state, f"'{profile.name}' is {state}."), state=state, **who)

    result = target.start_unattended([profile], source)
    if result.unavailable:
        return reply(NOT_AVAILABLE, result.message or "The launcher is closing.")
    if profile.id in result.stopping:
        text = stopping_text(profile.name)
        return reply(REFUSED, text, reasons=[text], **who)
    if profile.id in result.refused:
        reasons = list(result.refused[profile.id])
        return reply(REFUSED, f"'{profile.name}' was not started.", reasons=reasons, **who)
    if profile.id in result.already:
        return reply(OK, f"'{profile.name}' is already running.", state="already running", **who)
    if profile.id in result.started:
        return reply(OK, f"Starting '{profile.name}'.", state="starting", **who)
    return reply(REFUSED, f"'{profile.name}' was not started.", reasons=["The launcher did not start it."],
                 **who)
