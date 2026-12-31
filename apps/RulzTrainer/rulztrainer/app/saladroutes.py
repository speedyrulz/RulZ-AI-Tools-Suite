"""SaladCloud in the new UI: /api/v1/salad (docs/saladcloud-plan.md, "Phase 3 in detail", part 3). The account, the GPUs and
their prices, a run's preview, its send, and the machines. Beside vast.ai's routes and never through them: a machine's id is
text here and a whole number there. What a press needs in both (the draft, the plan of the files, the hash of what goes up,
the start keys, the previews) is sendroutes.py's.

- Ordering a machine, raising its limit and changing the account: only from a browser on this PC. Stopping a run or a machine:
  from any device, as for vast.ai, because it only saves money.
- One press orders one machine, also when it is repeated or the app restarts in between: its start key is saved in
  ~/.rulz_salad/app_send_keys.json before SaladSends.create is called.
- No answer holds the API key. Texts from SaladCloud and from the machine pass vastmodel.safe_text.

Mounted only where webui gives Hooks.salad (rulztrainer/salad.py: the switch), never on a vast.ai instance."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from .. import history as H
from ..salad import login_needed, rulz_salad
from . import sendroutes as S
from . import state as app_state
from . import vastmodel as V
from .answers import JSONResponse
from .common import as_dict
from .saladruns import worded
from .security import ApiError, is_local_viewer, local_only, register_local_only
from .testroutes import StartKeys
from .vastroutes import ANSWERS_KEPT_FOR, fingerprint, key_hash

BASE = "/salad"
PORTAL = "https://portal.salad.com"
MACHINE_RE = re.compile(r"salad:[a-z][a-z0-9-]{0,61}[a-z0-9]")
ORDER_KEYS = {"gpus", "priority", "countries", "cpu", "ram_gb", "disk_gb", "price", "dollars", "window_hours", "moves"}
WINDOW_HOURS, MOVES = 8, 5
LOOK_LASTS = 600  # seconds after which the Fleet's look at the project says nothing about now (it looks every 2 minutes)
RAM_GB, MOST_RAM_GB, MOST_DISK_GB = 24, 60, 250
OWN_TEXTS = ("MarketError", "SendError", "SaladError", "Refused", "Unknown", "Unreachable")
MACHINE_FIELDS = ("id", "label", "gpu", "state", "want", "on", "open", "ours", "send", "price", "limit", "starts", "created")
MOVE_FIELDS = ("moves", "moves_max")  # how often SaladCloud took it away, and how often the run may go on on another one
STOP_IT = "If that stays so, use Stop the machine: it ends at once, and what is not on this PC then is lost."
STEPS = {"rent": "Order the machine", "boot": "Machine starting"}  # (vast.ai's words are about an instance)
OTHERS = "That is not a machine of RulZ AI Trainer."
CONFIRM = 'Send {"confirm": true} for that.'


@dataclass
class SaladHooks:
    """manager(): rulz_salad_send.SaladSends. home, env: where rulz_salad finds the account. files, hf_signed_in, refresh_zips,
    warnings: as in sendroutes.SendHooks. bucket(): the bucket used last. login_needed(cfg): the Hugging Face repos of a run
    that cannot be read without a login."""

    manager: Callable[[], Any]
    home: Path | None = None
    env: Mapping[str, str] | None = None
    files: Callable[[], Any] | None = None
    hf_signed_in: Callable[[], bool] = lambda: False
    refresh_zips: Callable[[dict], list] = lambda config: []
    warnings: Callable[[Any], list] | None = None
    bucket: Callable[[], str] = lambda: ""
    login_needed: Callable[[Any], list] = lambda cfg: []
    now: Callable[[], float] = time.time


def from_services(services, vast=None, warnings=None) -> SaladHooks:
    """services: salad.Services. vast: vastui.SERVICES, for Hugging Face's buckets and the one that was used last (None: a run's
    files can only be uploaded). warnings: webui.start_warnings."""
    more: dict = {}
    if vast is not None:
        from .. import vastui

        files = lambda: vast.module("rulz_files")  # noqa: E731
        more = {
            "files": files,
            "hf_signed_in": lambda: bool(files().hf_token()),
            "bucket": lambda: vast.get_market().prefs()["bucket"],
            "refresh_zips": vastui.refresh_hf_zips,
        }
    return SaladHooks(services.manager, services.home, login_needed=login_needed, warnings=warnings, **more)


def quiet(ask, other):
    """What a side question answers, or `other`: it must not keep the page from showing the rest."""
    try:
        return ask()
    except Exception:  # noqa: BLE001
        return other


def said(e: BaseException, fallback: str) -> str:
    """The app's own sentence about an error; never the text of any other one."""
    own = str(getattr(e, "message", None) or e) if type(e).__name__ in OWN_TEXTS else ""
    return V.safe_text(own, 600) or fallback


def trouble(e: BaseException, fallback: str) -> ApiError:
    if isinstance(e, ApiError):
        return e
    err = S.fail(e, fallback)
    return ApiError(err.status, err.code, said(e, fallback))


def send_view(s: dict) -> dict:
    view = S.send_view(s, {}, False)
    ended, between = view["state"] in S.ENDED, bool(s.get("between"))
    moved = V.safe_text(s.get("moved"), 500) or None
    warnings = [w for w in view["warnings"] if w != moved]  # (that nobody has a machine for it now is said at its step)
    return worded({
        **{k: view[k] for k in ("id", "job", "created", "label", "state", "step", "error", "per_hour")},
        "steps": [{**step, "label": STEPS.get(step["key"], step["label"])} for step in view["steps"]],
        "result": view["result"],
        "machine": s.get("instance") if isinstance(s.get("instance"), str) else None,
        "run_id": view["run_id"],
        "moves": len(s.get("moves") or []),
        "between": between,
        "warnings": warnings,
        "moved": moved if warnings == view["warnings"] else None,
        "actions": {
            "cancel": S.can_cancel(view),
            "stop": not ended and not between and view["step"] == "run",
            "dismiss": ended,
        },
    })


def machine_view(rec: dict, jobs: dict) -> dict:
    """A rental. Of its times: when SaladCloud ends it by itself, in this PC's time, once that is sure (it was confirmed while the
    machine ran). `left_alone`: taken off the list by the user, and nobody saw it end."""
    sure = rec.get("held") == "machine" and "end" not in (rec.get("alerts") or {})
    end = V.num(rec.get("end")) if sure else None
    return {
        **{k: rec.get(k) for k in MACHINE_FIELDS},
        "on": bool(rec.get("on")),
        "running": int(rec.get("on") or 0),
        "price": rec.get("rate") or rec.get("price"),  # (it can change during the run)
        **{k: rec.get(k) or 0 for k in MOVE_FIELDS},
        "project": rulz_salad().mark(rec.get("place") or ()),
        "job": jobs.get(rec.get("send")),
        "spent": V.money(rec.get("spent")),
        "window_hours": (V.num(rec.get("window")) or 0) / 3600,
        "ends_at": None if end is None else end - (V.num(rec.get("ahead")) or 0),
        "alert": V.safe_text(rec.get("alert"), 600) or None,
        "message": V.safe_text(rec.get("message"), 600) or None,
        "can_forget": bool(rec.get("open")) and "unseen" in (rec.get("alerts") or {}),
        "left_alone": rec.get("state") == "gone" and not rec.get("stopped_at"),
    }


def other_view(row: dict) -> dict:
    """A running or stopped group with this app's image that has no open record here: made by hand, ordered by the app on another
    PC, or left alone."""
    return {
        **dict.fromkeys(MACHINE_FIELDS),
        **dict.fromkeys(MOVE_FIELDS, 0),
        "id": row["id"],
        "label": row["label"],
        "gpu": row["gpu_name"],
        "state": row["actual_status"] or row["status"],
        "on": bool(row["billing"]),
        "running": int(bool(row["billing"])),
        "open": row["actual_status"] != "exited",
        "ours": row["ours"],
        "project": row["project"],
        "price": V.money(row["dph_total"]),
        "can_forget": False,
        "left_alone": False,
        **dict.fromkeys(("job", "spent", "window_hours", "ends_at", "alert", "message")),
    }


def order_for(cfg, needs: dict, data_bytes: int) -> dict:
    """What the form begins with: room for the models and for what goes up, and for the blocks that wait in RAM."""
    from . import guide as G

    try:
        row = G.model_gb_row(cfg).get(G.plan_quant(cfg, 24.0, cfg.transformer_quant), 10.0)
        held = row / G.config_blocks(cfg) * int(cfg.block_swap or 0)
    except Exception:  # noqa: BLE001  (a family that the Guide's table does not have)
        held = 0.0
    return {
        "priority": "high",
        "countries": [],
        "cpu": 4,
        "ram_gb": min(MOST_RAM_GB, max(RAM_GB, math.ceil(16 + held))),
        "disk_gb": min(MOST_DISK_GB, int(needs["disk_gb"]) + math.ceil(data_bytes / 1024**3)),
        "window_hours": WINDOW_HOURS,
        "moves": MOVES if goes_on(cfg)["states"] else 1,
    }


def goes_on(cfg) -> dict:
    """What a run has when its machine is taken away: whether it saves training states that another machine can go on from
    (SaladSends has it save them, whatever its settings say), and how often, in words."""
    states = not (cfg.race or cfg.finetune)
    key = "save_state_every" if cfg.save_state_every else "save_every"
    return {"states": states, "every": cfg.every_text(key) if states and getattr(cfg, key) else None}


def register(api, ui, *, json_body, no_store: dict) -> None:
    hooks: SaladHooks | None = getattr(ui.hooks, "salad", None)
    if hooks is None or app_state.instance_view(ui.hooks) is not None:
        return
    previews = S.Previews(hooks.now)
    memory = StartKeys(keep_for=ANSWERS_KEPT_FOR, clock=hooks.now)  # a press on its way (the file keeps its answer)

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def manager():
        try:
            return hooks.manager()
        except Exception as e:  # noqa: BLE001
            raise ApiError(503, "unavailable", f"SaladCloud is not available here ({type(e).__name__}).") from None

    def confirmed(body) -> dict:
        b = as_dict(body)
        if b.get("confirm") is not True:
            raise ApiError(400, "bad_request", CONFIRM)
        return b

    def here_only(method: str, path: str):
        """A route for a browser on this PC."""
        register_local_only(method, f"/api/v1{BASE}{path}")
        return getattr(api, method.lower())(BASE + path, dependencies=[Depends(local_only)])

    # ---- the account

    def others(mgr) -> int | None:
        """The running machines that no record here speaks of, as the Fleet saw them. None when it did not look lately, or could not."""
        fleet = mgr.fleet
        state = fleet.read()
        if fleet.state_problem or state.get("discover_error") or not 0 <= fleet.now() - state.get("discovered", 0) <= LOOK_LASTS:
            return None
        ended = state["discovered"] - 120  # (that look can have shown it, or was made while the machine ended)
        mine = {r["id"] for r in mgr.market.rentals() if r["open"] or r["on"] or (r.get("stopped_at") or 0) > ended}
        seen = state["instances"].items()
        return sum(i.get("status") == "running" and not i.get("gone") and rid not in mine for rid, i in seen)

    def overview(request: Request) -> dict:
        known = rulz_salad().known(hooks.env, hooks.home)
        (key, key_env), (organization, org_env), (project, project_env) = known.values()
        cost, message = dict.fromkeys(("open", "per_hour", "others")), None  # (None: nobody knows now)
        try:
            mgr = manager()
            rentals = [r for r in mgr.market.rentals() if r["open"]]
            cost.update(open=len(rentals), per_hour=V.money(sum(r["rate"] * r["on"] for r in rentals)))
            cost["others"] = others(mgr)
        except Exception as e:  # noqa: BLE001
            message = said(e, "The machines could not be read.")
        return {
            "ready": bool(key and organization and project),
            "key": bool(key),
            "organization": organization,
            "project": project,
            "from_env": [n for n, env in (("key", key_env), ("organization", org_env), ("project", project_env)) if env],
            "portal": PORTAL,
            **cost,
            "message": message,
            "local": is_local_viewer(request),
        }

    @api.get(BASE)
    def api_salad(request: Request) -> Response:
        """Whether SaladCloud is set up on this PC, and what its open machines cost now. `others`: machines with RulZ AI Trainer
        that run there and that this app does not look after (null: no look at them worked lately)."""
        return reply(overview(request))

    @here_only("PUT", "/account")
    def api_account(request: Request, body=Depends(json_body)) -> Response:
        """{"organization", "project"}: the two names in the Portal's address."""
        b = as_dict(body)
        names = [b[k].strip() if isinstance(b.get(k), str) else "" for k in ("organization", "project")]
        try:
            rulz_salad().save_account(*names, home=hooks.home)
        except rulz_salad().SaladError as e:
            raise ApiError(400, "invalid", str(e)) from None
        except OSError:
            raise ApiError(409, "save", "The organization and the project could not be saved on this PC.") from None
        return reply(overview(request))

    @here_only("POST", "/check")
    def api_check() -> Response:
        """Ask SaladCloud whether the key, the organization and the project are right. Costs nothing."""
        market = manager().market
        try:
            return reply({"ok": True, "machines": market.check(), "message": None})
        except Exception as e:  # noqa: BLE001
            return reply({"ok": False, "machines": None, "message": said(e, "SaladCloud could not be asked.")})

    @here_only("GET", "/ssh")
    def api_ssh() -> Response:
        """The public half of this PC's ssh key, for the user's account in the Portal."""
        market = manager().market
        try:
            return reply({"key": market.public_key(), "message": None})
        except Exception as e:  # noqa: BLE001
            return reply({"key": None, "message": said(e, "The ssh key of this PC could not be read.")})

    # ---- the GPUs

    @api.get(BASE + "/gpus")
    def api_gpus() -> Response:
        market = manager().market
        try:
            return reply({"gpus": market.gpus()})
        except Exception as e:  # noqa: BLE001
            raise trouble(e, "The GPUs could not be read.") from None

    def order_of(body) -> dict:
        order = as_dict(body).get("order")
        if not isinstance(order, dict) or set(order) - ORDER_KEYS:
            raise ApiError(400, "bad_request", f"order: an object with some of {', '.join(sorted(ORDER_KEYS))}.")
        return order

    @api.post(BASE + "/free")
    def api_free(body=Depends(json_body)) -> Response:
        """{"order"}: how many machines are online for it, by priority. For one order after a click: SaladCloud asks not to
        poll this."""
        order, market = order_of(body), manager().market
        try:
            return reply({"free": market.free(order)})
        except Exception as e:  # noqa: BLE001
            raise trouble(e, "SaladCloud could not be asked.") from None

    # ---- a send

    @api.post(BASE + "/preview")
    def api_preview(request: Request, body=Depends(json_body)) -> Response:
        """{"id", "rev"} of the settings draft: what a send would do, the GPUs with their prices and whether the run fits, and
        the values that the order form begins with. Nothing is ordered."""
        mgr = manager()
        cfg, job, warnings = S.read_draft(ui, as_dict(body), hooks.warnings)
        config = cfg.to_dict()
        notes = quiet(lambda: [V.safe_text(n, 400) for n in hooks.refresh_zips(config) or []], [])
        plan = S.plan_for(mgr, config, S.root_of(ui.hooks))
        view, digest = S.plan_view(plan), S.inventory_hash(plan)
        try:
            needs = V.needs_of(cfg)
        except Exception as e:  # noqa: BLE001
            why = f"What the run needs could not be worked out ({type(e).__name__})."
            needs = {"unknown": why, "disk_gb": V.MODELS_GB + V.SPARE_GB, "vram_gb": None}
        try:
            gpus, message = mgr.market.gpus(), None
        except Exception as e:  # noqa: BLE001
            gpus, message = [], said(e, "The GPUs could not be read.")
        for gpu in gpus:
            gpu["fit"] = V.fit_of(cfg, needs, SimpleNamespace(gpu_ram_mb=(gpu["vram_gb"] or 0) * 1024))
        closed = quiet(lambda: [V.safe_text(r, 200) for r in hooks.login_needed(cfg)], [])
        if closed:
            warnings = [
                *warnings,
                f"Hugging Face gives {' and '.join(closed)} only to an account that is signed in. No login is ever sent to a "
                "SaladCloud machine, so the run would fail there: choose a model file of this PC, or another model.",
            ]
        goes_up = view["datasets_upload_bytes"] + sum(f["bytes"] for f in view["files"] if f["default"] in (None, "upload"))
        disk = view["datasets_disk_bytes"] + view["files_bytes"] + view["link_bytes"]
        pid = previews.put({"config": config, "job": job, "links": dict(plan.links or {}), "hash": digest})
        return reply(
            {
                "preview": pid,
                "expires_in": int(S.PREVIEW_KEEP_FOR),
                "job": V.safe_text(job, 160),
                "uploads_hash": digest,
                "needs_confirm": bool(view["datasets_upload_bytes"] or view["files_bytes"]),
                **view,
                "warnings": warnings,
                "zip_notes": notes,
                "gpus": gpus,
                "gpus_message": message,
                "needs": {"vram_gb": needs.get("vram_gb"), "unknown": needs.get("unknown") or None},
                "order": order_for(cfg, needs, disk),
                "goes_on": goes_on(cfg),
                "upload_text": S.upload_text(goes_up),
                "bucket": {
                    "default": V.safe_text(quiet(hooks.bucket, ""), 200) or None,
                    "signed_in": quiet(lambda: bool(hooks.hf_signed_in()), None),
                },
                "can_send": not view["blockers"],
                "local": is_local_viewer(request),
            }
        )

    def shown(s: dict) -> dict:
        """A send, and whether its run was asked to stop and has not ended yet."""
        view = send_view(s)
        if view["between"]:  # (its run is still on record as the one on the machine before)
            view["run_id"] = quiet(lambda: S.run_link((manager().run_of(s) or {}).get("key")), None)
        if view["run_id"] and quiet(lambda: H.VAST_PREFIX + view["run_id"].partition(":")[2] in H.hidden_vast(), False):
            view["run_id"] = None  # (the user took it off the list of runs)
        asked = view["actions"]["stop"] and quiet(lambda: (manager().run_of(s) or {}).get("stopped_by_user"), False)
        return {**view, "stopping": bool(asked), "actions": {**view["actions"], "stop": view["actions"]["stop"] and not asked}}

    def sent(s: dict, state: str = "sent", message: str = "") -> dict:
        job = V.safe_text(s.get("job"), 160)
        text = f"{job} is on its way to SaladCloud. Follow it on the GPUs page, and leave this app open until it is done."
        return {"state": state, "send": shown(s), "message": message or text}

    @here_only("POST", "/sends")
    def api_send(body=Depends(json_body)) -> Response:
        """Order a machine for the previewed run and send it there. {"confirm": true, "start_key", "preview", "uploads_hash",
        "confirm_uploads"?: true, "order": {"gpus", "price", "dollars", "priority"?, "countries"?, "cpu"?, "ram_gb"?, "disk_gb"?,
        "window_hours"?, "moves"?}, "choices"?, "bucket"?, "bucket_confirmed"?}. 200 {"state": "sent", "send"}; 202 "uncertain": it is
        on record, but it did not go as it should; 409: nothing was ordered; 502 "unknown". A repeat gets the first answer."""
        b = confirmed(body)
        key, order = S.check_key(b), order_of(b)
        mark = fingerprint("salad", b.get("preview"), b.get("uploads_hash"), b.get("choices"), b.get("bucket"), order)
        got = memory.begin(key, mark)
        if got is StartKeys.BUSY:
            raise ApiError(409, "in_progress", "This send is still on its way.")
        if got is StartKeys.MISMATCH:
            raise ApiError(409, "start_key_reused", "This start_key was already used for something else.")
        if got is not None:
            return reply({**got[1], "repeat": True}, got[0])
        answer, status, keep = None, 200, False
        try:
            status, answer, keep = press_once(b, order, key_hash("salad:" + key), mark)
            return reply({"repeat": False, **answer}, status)
        finally:
            memory.finish(key, answer if keep else None, status)

    def press_once(b: dict, order: dict, khash: str, mark: str) -> tuple[int, dict, bool]:
        """(status, answer, whether a repeat gets it too). First whether there was such a press: one that began and never
        answered is never made again."""
        mgr = manager()
        keys = S.SendKeys(lambda: mgr.home, hooks.now)
        before = keys.get(khash)
        if before is not None:
            if before.get("fp") != mark:
                raise ApiError(409, "start_key_reused", "This start_key was already used for something else.")
            if before.get("state") == "done" and isinstance(before.get("answer"), dict):
                return int(before.get("status") or 200), {**before["answer"], "repeat": True}, True
            found = S.find_sent(mgr, str(before.get("press") or ""))
            if found is None:
                return 502, {"state": "unknown", "error": "unknown", "message": S.SEND_UNKNOWN, "repeat": True}, True
            return 200, {**sent(found), "repeat": True}, True

        def done(status: int, answer: dict) -> tuple[int, dict, bool]:
            """An answer about an order that was made, or may have been. Without its record a repeat finds the send."""
            quiet(lambda: keys.finish(khash, status, answer), None)
            return status, answer, True

        def ordered() -> set | None:
            return quiet(lambda: {r["id"] for r in mgr.market.rentals()}, None)
        pid = b.get("preview")
        pv = previews.get(pid)
        if pv is None:
            raise ApiError(409, "preview_gone", S.PREVIEW_GONE)
        root = S.root_of(ui.hooks)
        plan = S.plan_for(mgr, pv["config"], root, links=pv["links"])
        if S.inventory_hash(plan) != pv["hash"] or b.get("uploads_hash") != pv["hash"]:
            raise ApiError(409, "changed", "What goes up changed since the preview: look at the send again.")
        if plan.blockers:
            raise ApiError(409, "blocked", S.plan_view(plan)["blockers"][0]["reason"])
        choices, with_bucket = S.choices_of(b, plan)
        uploads = any(d.get("bytes") and not S.is_zip(d) for d in plan.datasets)
        if (uploads or any(c["how"] != "standard" for c in choices.values())) and b.get("confirm_uploads") is not True:
            raise ApiError(409, "confirm_uploads", "Confirm the files of this PC that go up.")
        if with_bucket:
            bucket = S.read_bucket(b, hooks.files)
            choices = {path: {**c, "bucket": bucket} if c["how"] == "bucket" else c for path, c in choices.items()}
        if previews.take(pid) is None:  # (it acts once: of two presses at the same time only one gets it)
            raise ApiError(409, "preview_gone", S.PREVIEW_GONE)
        press, had = S.press_id(khash), ordered()
        keys.begin(khash, mark, {"job": pv["job"], "press": press})  # on the disk before anything is ordered
        try:
            made = mgr.create(
                pv["job"], pv["config"], root, rent={"offer": order}, choices=choices, press=press, links=pv["links"]
            )
        except Exception as e:  # noqa: BLE001
            late = S.find_sent(mgr, press)
            if late is not None:
                return done(202, sent(late, "uncertain", said(e, S.SEND_UNKNOWN)))
            nothing = type(e).__name__ == "SendError" and had is not None and ordered() == had
            if nothing or getattr(e, "definite", False) is True:
                keys.drop(khash)  # nothing was ordered: the same press may be made again
                previews.give_back(pid, pv)
                err = trouble(e, "The send could not be made.")
                price = V.money((getattr(e, "data", None) or {}).get("new_price"))
                more = {} if price is None else {"new_price": price}
                return err.status, {"state": "refused", "error": err.code, "message": err.message, **more}, False
            return done(502, {"state": "unknown", "error": "unknown", "message": S.SEND_UNKNOWN})
        return done(200, sent(made))

    @api.get(BASE + "/sends")
    def api_sends() -> Response:
        """The sends, newest first, and whether this window is the one that moves them on."""
        mgr = manager()
        try:
            rows = mgr.sends()
        except Exception as e:  # noqa: BLE001
            raise trouble(e, "The sends could not be read.") from None
        return reply({"sends": [shown(s) for s in rows[: S.SENDS_SHOWN]], "runs_here": mgr.holder is not None})

    @api.get(BASE + "/sends/{sid}")
    def api_one_send(sid: str) -> Response:
        return reply({"send": shown(S.get_send(manager(), S.sid_of(sid)))})

    @api.post(BASE + "/sends/{sid}/cancel")
    def api_cancel(sid: str, body=Depends(json_body)) -> Response:
        """{"confirm": true}: end a send whose run has not begun, and its machine."""
        confirmed(body)
        mgr = manager()
        S.get_send(mgr, S.sid_of(sid))
        try:
            mgr.cancel(sid)
        except Exception as e:  # noqa: BLE001
            raise trouble(e, "The send could not be cancelled.") from None
        return reply({"send": shown(S.get_send(mgr, sid))})

    @api.post(BASE + "/sends/{sid}/stop")
    def api_stop_run(sid: str, body=Depends(json_body)) -> Response:
        """{"confirm": true}: the run saves and stops, its files come to this PC, and then its machine ends."""
        confirmed(body)
        mgr = manager()
        send = S.get_send(mgr, S.sid_of(sid))
        if not send_view(send)["actions"]["stop"]:
            raise ApiError(409, "over", "That run is not going any more, or not yet.")
        try:
            mgr.fleet.stop_run(send["job"], instance=send["instance"])
        except Exception as e:  # noqa: BLE001
            err = trouble(e, "The machine did not take the stop.")
            raise ApiError(err.status, err.code, f"{err.message.rstrip('.')}. {STOP_IT}") from None
        return reply({"send": shown(S.get_send(mgr, sid))})

    @api.post(BASE + "/sends/{sid}/dismiss")
    def api_dismiss(sid: str) -> Response:
        """Take a send that is over off the list."""
        mgr = manager()
        S.get_send(mgr, S.sid_of(sid))
        try:
            mgr.dismiss(sid)
        except Exception as e:  # noqa: BLE001
            raise trouble(e, "That did not work.") from None
        return reply({"ok": True, "id": sid})

    # ---- the machines

    def machines(mgr) -> list[dict]:
        rentals = mgr.market.rentals()
        jobs = quiet(lambda: {s["id"]: V.safe_text(s["job"], 160) for s in mgr.sends()}, {})
        return [machine_view(r, jobs) for r in reversed(rentals)]

    @api.get(BASE + "/machines")
    def api_machines(look: int = 0) -> Response:
        """What this app ordered, newest first. With ?look=1 SaladCloud is asked for its list too: other groups with this app's
        image are shown then, and what it says counts more than a record that is closed. `project` tells machines of one name
        in two projects apart: a click sends it back."""
        mgr = manager()
        try:
            rows = machines(mgr)
            if look:
                listed = {(r["id"], r["project"]): r for r in mgr.market.instances() if r["is_rulz"]}
                going = {which for which, r in listed.items() if r["actual_status"] != "exited"}
                rows = [m for m in rows if m["open"] or (m["id"], m["project"]) not in going]
                shown = {(m["id"], m["project"]) for m in rows}
                rows += [other_view(r) for which, r in listed.items() if which not in shown]
        except Exception as e:  # noqa: BLE001
            raise trouble(e, "The machines could not be read.") from None
        return reply({"machines": rows})

    def project_of(rid: str, body) -> str:
        """The mark of the project of the machine that a click is about."""
        project = as_dict(body).get("project")
        if not isinstance(project, str) or not re.fullmatch(r"[0-9a-f]{8}", project):
            raise ApiError(400, "bad_request", "project: as the machine has it.")
        if not MACHINE_RE.fullmatch(rid):
            raise ApiError(404, "machine", "No such machine.")
        return project

    def rental_of(mgr, rid: str, project: str) -> dict | None:
        rows = (r for r in mgr.market.rentals() if r["id"] == rid)
        return next((r for r in rows if rulz_salad().mark(r.get("place") or ()) == project), None)

    def own_rental(mgr, rid: str, body) -> None:
        """Refuses a click on a machine without a record here."""
        project = project_of(rid, body)
        try:
            rec = rental_of(mgr, rid, project)
        except Exception as e:  # noqa: BLE001
            raise trouble(e, "The machines could not be read.") from None
        if rec is None:
            raise ApiError(404, "machine", "No such machine.")

    @api.post(BASE + "/machines/{rid}/stop")
    def api_stop(rid: str, body=Depends(json_body)) -> Response:
        """{"confirm": true, "project"}: end a machine now, whatever goes on there. What is not on this PC is lost. `taken`: whether
        SaladCloud has taken it already; until then this app goes on asking."""
        confirmed(body)
        mgr = manager()
        market, project, unread = mgr.market, project_of(rid, body), {"ours": False}
        rec = quiet(lambda: rental_of(mgr, rid, project), unread)  # (stopped all the same: the market says what is wrong)
        try:
            if rec is None:  # (made by hand: only one with this app's image, and it is stopped but not removed)
                row = next((r for r in market.instances() if (r["id"], r["project"]) == (rid, project)), None)
                if row is None:
                    raise ApiError(404, "machine", "No such machine.")
                if not row["is_rulz"]:
                    raise ApiError(409, "other", OTHERS)
            elif rec is unread and market.foreign(rid, project):
                raise ApiError(409, "other", OTHERS)
            done = (market.destroy if rec and rec["ours"] else market.stop)(rid, project)
        except Exception as e:  # noqa: BLE001
            raise trouble(e, "The machine could not be stopped.") from None
        rec, taken = quiet(lambda: rental_of(mgr, rid, project), None) or {"open": True}, done.get("taken")
        if taken is None:  # (nothing was sent: it is stopped already, or the app could not try)
            taken = rec.get("stop_taken") and not rec["on"]
        taken = not rec["open"] or taken
        return reply({"ok": bool(done["ok"]), "id": rid, "taken": bool(taken)})

    @here_only("POST", "/machines/{rid}/limit")
    def api_limit(rid: str, body=Depends(json_body)) -> Response:
        """{"dollars", "project"}: another spending limit for a machine that goes on."""
        mgr = manager()
        own_rental(mgr, rid, body)
        try:
            mgr.market.set_limit(rid, as_dict(body).get("dollars"))
        except Exception as e:  # noqa: BLE001
            raise trouble(e, "The limit could not be changed.") from None
        return reply({"machine": next(m for m in machines(mgr) if m["id"] == rid)})

    @here_only("POST", "/machines/{rid}/forget")
    def api_forget(rid: str, body=Depends(json_body)) -> Response:
        """{"confirm": true, "project"}: leave a machine alone that this app cannot see any more. The user looks in the
        Portal."""
        confirmed(body)
        mgr = manager()
        own_rental(mgr, rid, body)
        try:
            mgr.market.forget(rid)
        except Exception as e:  # noqa: BLE001
            raise trouble(e, "That did not work.") from None
        return reply({"ok": True, "id": rid})
