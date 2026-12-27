"""The parity release's routes for Suggest prompts and the race-length summary (docs/new-ui-contract.md, "Parity release:
Suggest prompts, the racer grid and the race summary"). api.mount calls register() before its catch-all.

Both routes only read: they change no draft and no file, so neither is local-only. The writes that follow (the sample
prompts, the race rows) go through the draft's own PATCH, which already carries the remote and "yours" rules.

POST /suggested-prompts: the classic Wizard's Suggest prompts (guide.suggested_prompts, the same function the classic
button calls), for the goal, trigger word and focus the page sends; a request without a trigger word gets the draft's,
which can be a dataset's own (Draft.trigger). GET /race/summary: the classic Train tab's live
summary of how long a race runs (webui.race_summary_text, reached through Hooks.classic), from the configuration count and
the race settings the page sends. Every route is a plain def (the worker pool, never the event loop)."""
from __future__ import annotations

import re

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from .answers import JSONResponse
from . import draft as drafts
from . import guide as G
from .security import ApiError

TRIGGER_MAX = 400  # a trigger word is a word or a short phrase; more is a mistake, not a prompt
ROWS_MAX = 64  # (the new UI's race editor holds a handful; the classic grid stops at 8)

# the race settings the summary reads (webui.RACE_SUMMARY_KEYS minus steps / probe_every, which come first), by type
INTS = ("steps", "probe_every", "race_warmup_probes", "race_patience")
BOOLS = ("race_drop_lowest", "race_follow", "race_pick", "race_patience_drop", "race_patience_rising")
BODY_KEYS = {"rows", *INTS, *BOOLS}
UNAVAILABLE = "The race summary is not available here."


def bad(message: str) -> ApiError:
    return ApiError(400, "bad_request", message)


def suggestion(goal, trigger: str, focus: str) -> list[str]:
    """The sample prompts the classic Suggest prompts button writes (guide.suggested_prompts)."""
    return G.suggested_prompts(goal, trigger, focus)


def summary_args(body: dict) -> tuple[int, dict]:
    """(the configuration count, the keyword arguments of webui.race_summary_text) from a request body; 400 for a key it
    does not take or a value of the wrong type. A missing number is 0 and a missing switch is off (as an empty box)."""
    extra = sorted(set(body) - BODY_KEYS)
    if extra:
        raise bad(f"The body does not take: {', '.join(extra)}.")
    out: dict = {}
    for key in INTS:
        v = body.get(key, 0)
        if v is None:
            v = 0
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or abs(v) > 10 ** 9:
            raise bad(f"{key} is a number.")
        out[key] = int(v)
    for key in BOOLS:
        v = body.get(key, False)
        if v is None:
            v = False
        if not isinstance(v, bool):
            raise bad(f"{key} is true or false.")
        out[key] = v
    rows = body.get("rows", 0)
    if isinstance(rows, bool) or not isinstance(rows, int) or not 0 <= rows <= ROWS_MAX:
        raise bad(f"rows is a whole number from 0 to {ROWS_MAX}.")
    return rows, out


def from_query(q: dict) -> dict:
    """Query text as the typed body summary_args reads: whole numbers and true / false; anything else stays text (a 400
    there)."""
    out: dict = {}
    for k, v in q.items():
        if k in BOOLS and v in ("true", "false"):
            out[k] = v == "true"
        elif (k in INTS or k == "rows") and re.fullmatch(r"-?\d{1,10}", v):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def register(api, ui, *, json_body, no_store: dict) -> None:
    hooks = ui.hooks

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    @api.post("/suggested-prompts")
    def api_suggested_prompts(body=Depends(json_body)) -> Response:
        """{"goal"?, "trigger"?, "focus"?}: {"prompts": [...], "text": "...\\n..."}, what the classic Suggest prompts
        writes into the sample prompts box. goal is one of the Guide's goals or null (the generic subject prompts);
        trigger defaults to the draft's trigger word, focus to face_focus."""
        if not isinstance(body, dict):
            raise bad("The body must be a JSON object.")
        extra = sorted(set(body) - {"goal", "trigger", "focus"})
        if extra:
            raise bad(f"The body does not take: {', '.join(extra)}.")
        goal = body.get("goal")
        if goal is not None and (not isinstance(goal, str) or goal not in drafts.GOALS):
            raise bad(f"goal is one of: {', '.join(drafts.GOALS)} (or null).")
        trigger = body.get("trigger", "")
        if trigger is None:
            trigger = ""
        if not isinstance(trigger, str) or len(trigger) > TRIGGER_MAX:
            raise bad(f"trigger is text of at most {TRIGGER_MAX} characters.")
        focus = body.get("focus")
        if focus is None:
            focus = "face_focus"
        if not isinstance(focus, str) or focus not in drafts.FOCUSES:
            raise bad(f"focus is one of: {', '.join(drafts.FOCUSES)}.")
        prompts = suggestion(goal, trigger.strip() or ui.draft().trigger(), focus)
        return reply({"prompts": prompts, "text": "\n".join(prompts)})

    @api.get("/race/summary")
    def api_race_summary(request: Request) -> Response:
        """?rows=N&steps=&probe_every=&race_warmup_probes=&race_patience=&race_drop_lowest=&race_follow=&race_pick=&
        race_patience_drop=&race_patience_rising= (numbers; true or false): {"text"}, the classic Train tab's race
        summary line (webui.race_summary_text) for a race of N configurations. A GET: it reads and changes nothing.
        503 when the classic function is not here."""
        rows, args = summary_args(from_query(dict(request.query_params)))
        fn = hooks.classic("race_summary_text") if hooks.classic is not None else None
        if fn is None:
            raise ApiError(503, "unavailable", UNAVAILABLE)
        try:
            text = fn(rows, **args)
        except Exception as e:  # noqa: BLE001 - numbers the classic arithmetic cannot take: a refusal, not a crash
            raise bad(f"The race length cannot be worked out from these numbers ({type(e).__name__}).") from e
        return reply({"text": str(text or "")})