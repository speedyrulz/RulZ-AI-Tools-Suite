"""The boot timer of a rented vast.ai instance (docs/vast-send-contract.md, section 14): a small program in the instance's
own start command that stops the instance when this PC does not connect in time. Standard library only.

This PC's side: what the dialogs say (the texts below are the only copies), and the pieces rulz_market.py (the start
command) and rulz_send.py (contact, off, state) use."""
from __future__ import annotations

WAIT_FLOOR = 30  # minutes: a slow start must not stop a good machine, whatever idle minutes are set


def wait_minutes(idle_minutes) -> int:
    """How long a machine waits for this PC from its start-up: the send's idle minutes, never less than WAIT_FLOOR."""
    return max(WAIT_FLOOR, int(idle_minutes))


# ---------------------------------------------------------------- what the dialogs say


def covered_text(minutes) -> str:
    """A rent or start whose machine has the timer."""
    return (f"The machine also has its own timer from its start-up: if this PC does not connect within {int(minutes)} "
            "minutes, it stops itself.")


LEAVE_TEXT = "Nothing stops this machine by itself, also when this PC is off: it bills until you stop it."
NO_TIMER_TEXT = ("This machine has no timer of its own at start-up: if this PC goes off before it connects, nothing stops "
                 "it. Keep this PC on until the run has started.")


def uncovered_text(problem: str) -> str:
    """A rent from a template the timer cannot be added to (`problem`: Market.boot_timer_problem's sentence)."""
    return f"{problem} {NO_TIMER_TEXT}"
