"""Intruder reduction on Compare's Test LoRAs (parity release, slice A; docs/new-ui-contract.md, "Parity release:
Intruder reduction").

The classic Test LoRAs tab's "Intruder reduction" section, for the new UI: pick a run's LoRA file, start a reduction
(rulztrainer/intruders.py, one new LoRA per lambda beside the original), follow it, stop it, and hand the original and
the new files to the tester. Every action goes through webui.py's own it_* functions, reached by fixed names through
Hooks.classic (webui.new_ui_hooks), so the checks, the start lock, the GPU rules and the texts are the classic's:
it_parse_lambdas / it_parse_top_k / it_parse_threshold (the refusal texts), it_start (the model cleanup guard and the
start lock, one run at a time, a busy GPU asked again inside the lock, no config, an output that already exists),
it_stop, it_state / it_latest_run (a run is found again after a page reload), it_status_text, it_fail_text,
it_done_lines, it_stopped_text, it_option_for / it_prefill (the hand-off).

The run itself is the classic's detached process in output/_intruders/<time>-<stem>/ (status.json, run.json, log.txt):
it outlives a page reload and a restart, so it is not a jobs.py job; the page asks GET /intruders again while it runs.

Answers carry the run options' keys, file keys `<option key>::<file name>` (the same keys as /tests/options, so the
hand-off fills the tester's form directly) and run ids (the run folder's name, checked and looked up inside
it_root()), never an absolute path: texts that may quote one (a failed run's error and log lines, the tool's status
line) go through testroutes.redact. A file to reduce is named by its key and found again in the tester's run options
(Hooks.tester.run_options, the list the classic section uses); a path never comes from a request.

Start and Stop are this-PC only (local_only). Every route is a plain def (the worker pool): the start may wait on the
start lock, the options read the runs folder."""
from __future__ import annotations

import re
from pathlib import Path

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from .answers import JSONResponse
from .runs import contained
from .security import ApiError, is_local_viewer, local_only, register_local_only
from .testroutes import PC, redact

BASE = "/intruders"
RUN_ID_RE = re.compile(r"^\d{8}-\d{6}-[A-Za-z0-9._-]{1,80}$")  # it_new_folder's <YYYYmmdd-HHMMSS>-<stem>[-n]
NOT_HERE = "Intruder reduction is not available here."
NO_TESTER = "Test LoRAs is not available here."
NO_RUN = "No such intruder reduction run."
NO_FILE = "Pick a run and a LoRA file first"  # (the classic notify's words)
FILE_GONE = "That run or file is not in the list any more: pick it again."
NOT_IN_TESTER = "That run or file is not in the tester's list any more."  # (the classic hand_off's words)
NOT_DONE = "That run has not finished, so there are no new files to test yet."
NOT_GOING = "That run is not going any more."
BAD_DEVICE = "Device: CPU or one of this PC's GPUs from the list."
TEXT_MAX = 200
NUM_TEXT_MAX = 400  # characters of a lambdas, top k or threshold field
LOG_MAX = 4000  # characters of a failed run's error and log lines (redacted)
DEFAULTS = {"top_k": "10", "threshold": "0.5", "lowrank": True, "device": "cpu"}  # (the classic inputs' values)


def _text(value, limit: int = TEXT_MAX) -> str:
    return " ".join(str(value or "").split())[:limit]


# A quoted absolute path (a traceback's File "C:\Program Files\...\x.py"): taken out whole, spaces and all, before
# testroutes.redact (whose path patterns stop at a space).
_QUOTED_PATH = re.compile(r"""(["'])(?:[A-Za-z]:[\\/]|\\\\|/)[^"'\r\n]*\1""")


def scrub(text, roots=(), limit: int = LOG_MAX) -> str | None:
    """`text` without absolute paths: the known folders (the install folder, the runs folder, the run's own) first, as
    written with either slash, then quoted paths, then testroutes.redact. None stays None."""
    if text is None:
        return None
    out = str(text)
    for r in sorted({str(x) for x in roots if x}, key=len, reverse=True):
        for form in {r, r.replace("\\", "/"), r.replace("/", "\\")}:
            if len(form) > 3:
                out = out.replace(form, "<path>")
    out = _QUOTED_PATH.sub(lambda m: f"{m.group(1)}<path>{m.group(1)}", out)
    return redact(out, limit)


def register(api, ui, *, json_body, send_file=None, no_store: dict) -> None:
    hooks = ui.hooks

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def refuse(message: str, code: str = "not_started", status: int = 409, **extra) -> Response:
        return reply({"error": code, "message": message, **extra}, status)

    def need(name: str):
        """webui's module-level `name` (a fixed name written here), else 503: not available here."""
        look = getattr(hooks, "classic", None)
        got = look(name) if look is not None else None
        if got is None:
            raise ApiError(503, "unavailable", NOT_HERE)
        return got

    def tester():
        T = getattr(hooks, "tester", None)
        if T is None:
            raise ApiError(503, "tester", NO_TESTER)
        return T

    def as_dict(body) -> dict:
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "The body must be a JSON object.")
        return body

    def need_confirm(body: dict, what: str) -> None:
        if body.get("confirm") is not True:
            raise ApiError(400, "bad_request", f"Send {{\"confirm\": true}} to {what}.")

    def read_json(path: Path) -> dict:
        got = need("lt_read_json")(path)
        return got if isinstance(got, dict) else {}

    # ---- what the section offers

    def usable_options(target: str) -> list[dict]:
        """The run options the section may use (the classic run_options(): it_local_options of the tester's, those
        without a problem and with files); none unless Run on is This PC."""
        opts = need("it_local_options")(target, tester().run_options())
        return [o for o in opts if not o.get("problem") and o.get("files")]

    def option_rows(opts: list[dict]) -> list[dict]:
        return [{"key": o["key"], "label": _text(o["label"]),
                 "files": [{"key": f"{o['key']}::{f['name']}", "label": _text(f["label"]), "name": _text(f["name"])}
                           for f in o["files"]]} for o in opts]

    def local_gpus() -> list[tuple[str, str]]:
        return [(str(g), str(label)) for g, label in need("it_local_gpus")() or []]

    def held_now(gpus: list[tuple[str, str]]) -> dict:
        return dict(need("it_held_gpus")([g for g, _ in gpus]) or {})

    def device_rows(gpus: list[tuple[str, str]], held: dict) -> list[dict]:
        labels = need("it_device_options")(gpus, {})  # (labels without the busy note: it is its own field here)
        return [{"id": d, "label": _text(label), "busy": _text(held[d]) if d in held else None}
                for d, label in labels.items()]

    # ---- runs

    def root() -> Path:
        return Path(need("it_root")())

    def folder_of(rid) -> Path:
        if not isinstance(rid, str) or not RUN_ID_RE.match(rid):
            raise ApiError(404, "intruder_run", NO_RUN)
        d = contained(root(), rid, want_dir=True)
        if d is None:
            raise ApiError(404, "intruder_run", NO_RUN)
        return d

    def roots(*more) -> list:
        """The folders a text of this section may quote: the install folder (webui.ROOT), the runs folder, `more`."""
        look = getattr(hooks, "classic", None)
        base = look("ROOT") if look is not None else None
        out = [base, *more]
        try:
            out.append(root())
        except ApiError:
            pass
        return [str(x) for x in out if x]

    def run_view(folder: Path) -> dict:
        """What the classic section shows for a run (refresh()): state word, progress, ETA, the live line, the error
        or the stopped text, and the result lines once it is done."""
        state = need("it_state")(folder)
        status = read_json(folder / "status.json")
        meta = read_json(folder / "run.json")
        known = roots(folder, Path(str(meta["file"])).parent if meta.get("file") else None)
        shown = need("it_status_text")(state, status)
        active = state in need("IT_ACTIVE_STATES")
        error = None
        if state == "failed":
            error = scrub(need("it_fail_text")(status, need("it_log_tail")(folder)), known)
        elif state == "stopped":
            error = scrub(need("it_stopped_text")(folder), known)
        done = []
        if state == "done":
            report = status.get("report") if isinstance(status.get("report"), dict) else {}
            done = [scrub(x, known) or "" for x in need("it_done_lines")(report)]
        lambdas = [x for x in meta.get("lambdas") or [] if isinstance(x, (int, float)) and not isinstance(x, bool)]
        progress = shown.get("progress")
        return {"id": folder.name, "state": str(state), "word": _text(shown.get("word")),
                "progress": float(progress) if isinstance(progress, (int, float)) else 0.0,
                "line": scrub(shown.get("line"), known, 400) or "", "eta": _text(shown.get("eta")), "active": bool(active),
                "can_stop": bool(active), "error": error, "done": done, "can_test": state == "done",
                "file": _text(Path(str(meta.get("file") or "")).name) or None, "lambdas": lambdas,
                "device": _text(meta.get("device")) or None}

    # ---- routes

    @api.get(BASE)
    def api_intruders(request: Request, target: str = PC, reduction: str = "") -> Response:
        """The section's state: texts and defaults, the runs and files (This PC only), the devices with the busy
        ones, the live run (it_latest_run: found again after a reload) and `reduction` (the id of a reduction run the page
        started, never a training run's id: its
        state, also once it ended)."""
        target = PC if target in ("", PC) else str(target)[:40]
        opts = usable_options(target) if target == PC else []
        gpus = local_gpus()
        held = held_now(gpus)
        live = need("it_latest_run")()
        shown = None
        if live is not None:  # (a live run wins: one started from the classic page or another tab is shown too)
            shown = run_view(Path(live))
        elif reduction:
            try:
                shown = run_view(folder_of(reduction))
            except ApiError:
                shown = None
        return reply({"available": True, "local": is_local_viewer(request), "target": target,
                      "explain": str(need("IT_EXPLAIN")), "remote_hint": str(need("IT_REMOTE_HINT")),
                      "defaults": {"lambdas": str(need("IT_DEFAULT_LAMBDAS")), **DEFAULTS},
                      "runs": option_rows(opts), "devices": device_rows(gpus, held),
                      "live": Path(live).name if live is not None else None, "run": shown})

    register_local_only("POST", "/api/v1" + BASE)

    @api.post(BASE, dependencies=[Depends(local_only)])
    def api_intruder_start(body=Depends(json_body)) -> Response:
        """Start a reduction (the classic Start): {"confirm": true, "target", "file" (a file key), "lambdas",
        "top_k", "threshold" (texts, as typed), "lowrank", "device"}. 200 {"started", "message", "run"}; 409
        {"error": "not_started", "message"} for every refusal, in the classic words."""
        b = as_dict(body)
        need_confirm(b, "start the reduction")
        texts = {}
        for k in ("lambdas", "top_k", "threshold"):
            v = b.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                try:
                    v = f"{v:g}"
                except OverflowError:  # (a whole number no float holds: longer than the field's text)
                    v = str(v)
            if not isinstance(v, str) or len(v) > NUM_TEXT_MAX:
                raise ApiError(400, "bad_request", f"{k}: the field's text.")
            texts[k] = v
        lowrank = b.get("lowrank", True)
        device = b.get("device") or "cpu"
        if not isinstance(lowrank, bool) or not isinstance(device, str):
            raise ApiError(400, "bad_request", "lowrank: true or false; device: \"cpu\" or \"cuda:N\".")
        key = b.get("file")
        if not isinstance(key, str) or "::" not in key:
            return refuse(NO_FILE)
        try:  # (the classic order: the numbers first, then Run on)
            lams = need("it_parse_lambdas")(texts["lambdas"])
            top_k = need("it_parse_top_k")(texts["top_k"])
            thr = need("it_parse_threshold")(texts["threshold"])
        except ValueError as e:
            return refuse(str(e))
        target = b.get("target", PC)
        if target not in (None, "", PC):
            return refuse(str(need("IT_REMOTE_HINT")))
        okey, _, name = key.rpartition("::")
        opt = next((o for o in usable_options(PC) if o["key"] == okey), None)
        f = next((x for x in (opt or {}).get("files") or [] if x["name"] == name), None)
        if f is None:
            return refuse(FILE_GONE)
        gpus = local_gpus()
        if device != "cpu" and device not in {g for g, _ in gpus}:
            return refuse(BAD_DEVICE)
        folder, msg = need("it_start")(f["path"], lams, top_k, thr, lowrank, device, {},
                                       held_fn=lambda: held_now(local_gpus()))
        known = roots(Path(str(f["path"])).parent, folder)
        if folder is None:
            return refuse(scrub(msg, known) or "Not started.")
        return reply({"started": msg == "Started.", "message": scrub(msg, known) or "",
                      "run": run_view(Path(folder))})

    @api.get(BASE + "/{rid}")
    def api_intruder_run(rid: str) -> Response:
        return reply(run_view(folder_of(rid)))

    register_local_only("POST", "/api/v1" + BASE + "/{rid}/stop")

    @api.post(BASE + "/{rid}/stop", dependencies=[Depends(local_only)])
    def api_intruder_stop(rid: str, body=Depends(json_body)) -> Response:
        """Stop a run (the classic Stop): it_stop, then the classic stopped text."""
        need_confirm(as_dict(body), "stop the reduction")
        folder = folder_of(rid)
        if not need("it_stop")(folder):
            return refuse(NOT_GOING, "not_stopped", run=run_view(folder))
        return reply({"stopped": True, "message": scrub(need("it_stopped_text")(folder), roots(folder)) or "",
                      "run": run_view(folder)})

    @api.get(BASE + "/{rid}/handoff")
    def api_intruder_handoff(rid: str) -> Response:
        """What the tester's form gets for a finished run (the classic "Test in LoRA tester": it_option_for and
        it_prefill over the tester's run options read again now, so the new files are listed): {"error": text or
        null, "option": the run option's key, "picks": [{"key", "label"}] (the original, then each new file),
        "strengths": "1.0", "prompts": [{"text", "kind"}]}."""
        folder = folder_of(rid)
        if need("it_state")(folder) != "done":
            return refuse(NOT_DONE, "not_done")
        status = read_json(folder / "status.json")
        meta = read_json(folder / "run.json")
        report = status.get("report") if isinstance(status.get("report"), dict) else {}
        empty = {"option": None, "picks": [], "strengths": "1.0", "prompts": []}
        found = need("it_option_for")(usable_options(PC), meta.get("file")) if meta.get("file") else None
        if found is None:
            return reply({"error": NOT_IN_TESTER, **empty})
        opt = found[0]
        pre = need("it_prefill")(opt, found[1], report.get("outs") or [])
        if pre.get("error"):
            return reply({"error": scrub(pre["error"], roots(folder)), **empty})
        by_name = {f["name"]: f for f in opt.get("files") or []}
        picks = []
        for p in (pre.get("picks") or {}).values():
            name = Path(str(p["path"])).name
            if name in by_name:
                picks.append({"key": f"{opt['key']}::{name}", "label": _text(p.get("label"))})
        prompts = [{"text": " ".join(str(p.get("text") or "").split()), "kind": str(p.get("kind") or "both")}
                   for p in pre.get("prompts") or [] if isinstance(p, dict)]
        return reply({"error": None, "option": opt["key"], "picks": picks,
                      "strengths": str(pre.get("strengths") or "1.0"), "prompts": prompts})
