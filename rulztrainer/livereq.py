"""Save now and Sample now: a save or a sample round asked of a run while it trains, done once.

A button leaves an empty file in the job folder, as Stop leaves STOP. The trainer looks after every optimizer step,
removes the file and then saves or renders through the code of its scheduled rounds (Trainer._take_requests), so the
file names, the averaged weights, the limit on kept checkpoints and the likeness scores are those of a scheduled round.

The trainer says in its status what it takes now: status["requests"] = {"save": why not, "sample": why not}, "" for yes.
The key is there only while the optimizer steps go on, so a run that is still loading, one past its last step and one of
an older trainer (which would never remove the file) all read as "not now". No torch here: the web pages import this."""
from __future__ import annotations

from pathlib import Path

FILES = {"save": "SAVE_NOW", "sample": "SAMPLE_NOW"}
NO_PROMPTS = "This run has no sample prompts."
NOT_NOW = "Only while the run is training its steps."
STOPPING = "The run is stopping: it saves the LoRA by itself."
PICK_FIRST = "The race waits for your pick."  # (a relay with race_pick: no steps until then)
ASKED = {"save": "The LoRA will be saved after the current step.",
         "sample": "The samples will be rendered after the current step."}
ASKED_FINETUNE = "The fine-tune will be saved at the end of its cycle, when every window has trained alike."
# an instance on vast.ai: the connection was lost after the request went out, so it is neither done nor refused
NO_ANSWER = "No answer came back: it may have arrived. Look for the new file before asking again."


def refusal(status, what: str, stopping: bool = False) -> str:
    """Why the run of this status.json cannot be asked for `what` ("save" or "sample") now; "" when it can."""
    offered = status.get("requests") if isinstance(status, dict) else None
    if not isinstance(offered, dict) or what not in offered:
        return NOT_NOW
    return STOPPING if stopping else str(offered[what] or "")


def ask(job_dir, what: str) -> None:
    (Path(job_dir) / FILES[what]).touch()


def answer(status, what: str) -> str:
    """What a page says after ask(): when it is done."""
    return ASKED_FINETUNE if what == "save" and isinstance(status, dict) and status.get("finetune") else ASKED[what]


def clear(job_dir) -> list[str]:
    """Remove both files (one asked of an earlier run, or one that came too late); returns what was asked."""
    there = [what for what, name in FILES.items() if (Path(job_dir) / name).exists()]
    for what in there:
        try:
            (Path(job_dir) / FILES[what]).unlink(missing_ok=True)
        except OSError:  # (Windows: held open for a moment; the trainer clears again as it starts)
            pass
    return there
