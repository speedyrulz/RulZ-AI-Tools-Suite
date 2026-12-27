"""Phase 6, slice S2 (money and instances): the vast.ai account, spend, instances, machine lists, offers and rents in
the new UI (docs/new-ui-contract-p6-vast.md). register(api, ui, ...) adds the routes under /api/v1/vast; api.mount
calls it before its catch-all.

Every action goes through the services the classic Rent GPUs tab and Fleet tab use (VastHooks: rulz_market.Market,
vastui.AccountWatch and its spend ledger, rulz_send.SendManager, rulz_fleet.Fleet, the Test LoRAs tester), so the
rules that bill or delete are theirs: Market.rent looks the offer up again, refuses a price rise, writes its rent
intent (fsynced) before the PUT and never retries an unclear answer (the sends loop settles it); Market.destroy re-reads
the instance and checks the answer. What this module adds:

- Local-only (security.local_only, registered for the walk): rent, start, the destroy check and the destroy, add ssh
  key. Stop, reboot, update, remove from the Fleet and the machine lists are allowed from other devices, as on the
  classic page; each action that changes something takes {"confirm": true}.
- A rent is idempotent by its start_key across a restart: the key (hashed) is written to app_rent_keys.json in the
  Market's folder before Market.rent is called, and the rent's note carries the key's mark, so a repeat after a crash or
  a restart is answered from that file, the open intent or the rental, never sent again. The price the user confirmed
  must be the server's copy of the offer from its last search (an offer cache), else the confirm is refused.
- A destroy is bound to a fresh read: /destroy/check reads the instance from vast.ai and hands out a confirm token for
  its id, machine and label (memory only, 10 minutes); /destroy reads it again and refuses when any of the three
  changed, when a send or a LoRA test is using it, or when a warning (a run going there, files not downloaded, an
  instance this app did not rent, a check that could not be made) was not acknowledged.
- Answers carry allow-listed fields only (never an instance's ssh address or IP) and every text from vast.ai, an
  instance or a service passes vastmodel.safe_text: no API key, request address or path ever reaches the browser.

On a vast.ai instance (Hooks.instance gives one) nothing here is mounted: the PC looks after the account.
Every route is a plain def (FastAPI's worker pool): the calls to vast.ai, ssh and the files block."""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from fastapi import Depends
from starlette.requests import Request
from starlette.responses import Response

from .answers import JSONResponse
from . import state as app_state
from . import vastmodel as V
from .security import ApiError, is_local_viewer, local_only, register_local_only
from .testroutes import START_KEY_RE, StartKeys

FRESH_READ_GAP = 5.0  # seconds between two forced account reads (GET /vast/instances?fresh=1)
LEFT_AFTER = 120.0  # seconds in the Fleet before an account read that does not list an instance says it has left

BASE = "/vast"
ANSWERS_KEPT_FOR = 24 * 3600.0  # seconds a kept rent / start / destroy answer is never dropped
OFFERS_KEPT_FOR = 1800.0  # seconds an offer of a search can be rented without searching again
OFFERS_KEPT = 3000
TEMPLATES_KEPT_FOR = 600.0
TEMPLATES_RETRY = 10.0  # a list that could not be read is asked for again after this long
DESTROY_TOKEN_FOR = 600.0  # seconds a destroy check's confirm token stays good
DESTROY_TOKENS_KEPT = 100
RENT_KEYS_FILE = "app_rent_keys.json"
RENT_KEYS_KEPT = 500
RENT_KEYS_KEPT_FOR = 7 * 24 * 3600.0  # seconds a settled press is kept (a repeat of its key gets its answer, never a rent)
PAGE_MAX = 200
NOTE_MAX = 200
INSTANCE_ID_RE = re.compile(r"^\d{1,12}$")
LABEL_RE = re.compile(r"^rulz-trainer-[0-9a-f]{8}$")
MARK_RE = re.compile(r"new UI rent [0-9a-f]{12}")
NOT_AVAILABLE = "Renting on vast.ai is not available in this install."
NO_KEY = "Connect your vast.ai account first: this PC has no vast.ai API key."
ALERTS_NOTE = ("These are alerts, not a cap: when today's spend passes the budget, or the credit would last less than "
               "the hours set, a notification goes out once. Nothing is stopped or refused because of them.")
RENT_UNKNOWN = ("The rent request may have been made: look under Your instances before renting again. Nothing is sent "
                "again for this press.")


@dataclass
class VastHooks:
    """What the routes use (webui gives the real ones through from_services(vastui.SERVICES, vastui.WATCH); tests
    give fakes). market(): rulz_market.Market or None; has_key(): whether the PC has a vast.ai API key (never the key);
    watch: vastui.AccountWatch (snapshot, poll, request, follow_stop, dismiss_alert, its `ledger`); manager():
    rulz_send.SendManager or None; fleet(): rulz_fleet.Fleet or None (None: Hooks.fleet); rent_warnings: vastui's
    (offer, disk, bid, upload_bytes, models_gb) -> [text]; spawn(fn): run fn off the request (a daemon thread)."""
    market: Callable[[], Any]
    has_key: Callable[[], bool]
    watch: Any = None
    manager: Callable[[], Any] | None = None
    fleet: Callable[[], Any] | None = None
    ledger: Callable[[], Any] | None = None
    rent_warnings: Callable[..., list] | None = None
    spawn: Callable[[Callable[[], None]], None] | None = None
    now: Callable[[], float] = time.time


def from_services(services, watch, fleet=None) -> VastHooks:
    """The real hooks from vastui's Services and AccountWatch (webui.new_ui_hooks; not on an instance)."""
    from rulztrainer import vastui

    return VastHooks(market=services.get_market, has_key=services.has_key, watch=watch, manager=services.get_manager,
                     fleet=fleet, rent_warnings=vastui.rent_warnings)


def _spawn(fn) -> None:
    threading.Thread(target=fn, daemon=True, name="rulz-vast-app").start()


def key_hash(key: str) -> str:
    return hashlib.sha256(("rulz-rent:" + key).encode("utf-8")).hexdigest()


def fingerprint(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def rent_mark(khash: str) -> str:
    """What a rent's note carries so its intent and its rental are found by the press that made them."""
    return f"new UI rent {khash[:12]}"


def boot_module():
    """scripts/vast/rulz_boot.py (the boot timer's texts: the only copies, docs/vast-send-contract.md section 14), or
    None when it cannot be loaded; the dialogs then say nothing about the timer."""
    try:
        V.mk()  # (puts scripts/vast on sys.path)
        import rulz_boot

        return rulz_boot
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------- small stores


class OfferCache:
    """The offers the last searches served, by offer id: a rent takes the server's copy (its price, its disk, the
    search's filters and template), never the browser's."""

    def __init__(self, clock=time.time):
        self._lock = threading.Lock()
        self._items: OrderedDict[int, tuple] = OrderedDict()
        self.clock = clock

    def put(self, offers, filters: dict, template) -> None:
        now = self.clock()
        with self._lock:
            for o in offers:
                self._items[int(o.id)] = (o, dict(filters), template, now)
                self._items.move_to_end(int(o.id))
            while len(self._items) > OFFERS_KEPT:
                self._items.popitem(last=False)

    def get(self, offer_id: int):
        with self._lock:
            got = self._items.get(int(offer_id))
        if got is None or self.clock() - got[3] > OFFERS_KEPT_FOR:
            return None
        return got


class RentKeys:
    """app_rent_keys.json in the Market's folder: {key hash: {"fp", "at", "state": "begun" | "done", "status",
    "answer", "settled"}}. A key is written (fsynced) before its rent is sent, so a restart never forgets a press that
    may have rented. Only settled presses are ever dropped (a rent found, or its intent dismissed here): older than a
    week (KEPT_FOR), or the oldest of them past RENT_KEYS_KEPT. A press whose outcome is open (begun, pending, unknown) is kept
    until it settles; when RENT_KEYS_KEPT of those are open, new rents are refused (503 `rent_keys_full`) rather than
    one of them dropped. begin() also refuses (returns the open rent) while another press or a Market intent is
    open (POST /rent answers 409 `rent_open`). One lock for every instance of the class: each press makes its own RentKeys, and two presses
    at once must not lose each other's record."""

    KEPT_FOR = RENT_KEYS_KEPT_FOR  # seconds a settled press stays (subclasses inherit it)
    _lock = threading.Lock()
    _inflight: set = set()  # key hashes whose Market.rent is running in this process (begin .. finish/drop)

    def __init__(self, home_of: Callable[[], Path | None], clock=time.time):
        self.home_of, self.clock = home_of, clock
        self._memory: dict = {}  # when the Market has no folder (a fake without one): kept here only

    def _path(self) -> Path | None:
        home = self.home_of()
        return Path(home) / RENT_KEYS_FILE if home else None

    def _load(self) -> dict:
        p = self._path()
        if p is None:
            return self._memory
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            raise ApiError(503, "rent_keys", "The record of earlier rent presses cannot be read, so nothing is "
                                             "rented (it keeps a press from renting twice).") from None
        return data if isinstance(data, dict) else {}

    @staticmethod
    def settled(entry) -> bool:
        """Whether a press's outcome is known for good: a rent made and answered, or its intent dismissed."""
        return isinstance(entry, dict) and entry.get("state") == "done" and (
            int(entry.get("status") or 0) == 200 or entry.get("settled") is True)

    def _save(self, data: dict) -> None:
        now = self.clock()
        rows = [(k, v) for k, v in data.items() if isinstance(v, dict)]
        open_ = [(k, v) for k, v in rows if not self.settled(v)]  # never dropped: a retry must not rent again
        done = sorted(((k, v) for k, v in rows if self.settled(v) and now - float(v.get("at") or 0)
                       < self.KEPT_FOR), key=lambda kv: kv[1].get("at") or 0)
        room = max(0, RENT_KEYS_KEPT - len(open_))
        data = dict(open_ + (done[-room:] if room else []))
        p = self._path()
        if p is None:
            self._memory = data
            return
        V.mk()._save_json(p, data)  # atomic and fsynced (the intent's own writer)

    def get(self, khash: str) -> dict | None:
        with self._lock:
            got = self._load().get(khash)
            return dict(got) if isinstance(got, dict) else None

    def begin(self, khash: str, fp: str, market=None) -> dict | None:
        """Write the press `khash` as begun (fsynced), unless another rent is unresolved: then nothing is written and
        the open rent is returned ({"label", "state", "gpu_name"} of a Market intent, or {"press"}). Checked under
        the lock, so two different presses at once cannot both pass. With `market`, every other open press is first
        looked for by its mark: a rental found settles it (its own repeat then finds the rental), an intent carrying
        it is the open rent, and a press with neither, not running here, left no trace (the Market writes its intent
        before it sends anything, so nothing was sent): it settles as unknown, and only its own repeat gets that."""
        with self._lock:
            data = self._load()
            blocker = None
            if market is not None:
                try:
                    rentals, intents = market.rentals(), market.intents()
                except Exception:  # noqa: BLE001  (rulz_market.MarketError: rentals.json cannot be read)
                    raise ApiError(503, "rentals_unreadable", "Nothing was rented: the app's record of rentals "
                                                              "(rentals.json) cannot be read, so it cannot tell whether "
                                                              "a rent is still open.") from None
                changed = False
                for k, v in data.items():
                    if k == khash or not isinstance(v, dict) or self.settled(v):
                        continue
                    if k in self._inflight:
                        blocker = blocker or {"press": k[:12], "state": "sending"}
                        continue
                    mark = rent_mark(k)
                    if any(mark in str(r.get("note") or "") for r in rentals):
                        v.pop("answer", None)
                        v.update(state="done", status=200, settled=True, outcome="rented", at=self.clock())
                        changed = True
                    elif not any(mark in str(i.get("note") or "") for i in intents):
                        v.update(state="done", status=502, settled=True, outcome="no_trace", at=self.clock(),
                                 answer={"state": "unknown", "error": "unknown", "message": RENT_UNKNOWN})
                        changed = True
                for i in intents:  # the Market's own record of every rent whose answer is open (also the classic page's)
                    if rent_mark(khash) not in str(i.get("note") or ""):
                        blocker = {"label": str(i.get("label") or ""), "state": str(i.get("state") or ""),
                                   "gpu_name": str(i.get("gpu_name") or "")}
                        break
                if changed:
                    self._save(data)
            if blocker is not None:
                return blocker
            if sum(1 for v in data.values() if isinstance(v, dict) and not self.settled(v)) >= RENT_KEYS_KEPT:
                raise ApiError(503, "rent_keys_full", f"{RENT_KEYS_KEPT} earlier rent presses still have no known "
                                                      "outcome, so nothing more is rented until they settle (check or "
                                                      "dismiss them under Rents being checked).")
            data[khash] = {"fp": fp, "at": self.clock(), "state": "begun"}
            self._save(data)
            self._inflight.add(khash)
            return None

    def settle_label(self, label: str) -> int:
        """Mark the presses whose pending answer named `label` as settled (its intent was dismissed here): they may
        go once old. The number marked."""
        with self._lock:
            data = self._load()
            hit = 0
            for v in data.values():
                answer = v.get("answer") if isinstance(v, dict) else None
                if isinstance(answer, dict) and answer.get("label") == label and not self.settled(v):
                    v["settled"], v["outcome"] = True, "dismissed"
                    hit += 1
            if hit:
                self._save(data)
            return hit

    def finish(self, khash: str, status: int, answer: dict) -> None:
        with self._lock:
            data = self._load()
            entry = data.get(khash) if isinstance(data.get(khash), dict) else {"fp": "", "at": self.clock()}
            entry.update(state="done", status=status, answer=answer)
            data[khash] = entry
            self._save(data)
            self._inflight.discard(khash)

    def drop(self, khash: str) -> None:
        with self._lock:
            self._inflight.discard(khash)
            data = self._load()
            if data.pop(khash, None) is not None:
                self._save(data)


class DestroyTokens:
    """The confirm tokens of destroy checks: token -> (instance id, machine id, label, warning codes, time)."""

    def __init__(self, clock=time.time):
        self._lock = threading.Lock()
        self._items: OrderedDict[str, dict] = OrderedDict()
        self.clock = clock

    def issue(self, iid: int, machine, label: str, warnings: list[str]) -> str:
        token = secrets.token_urlsafe(24)
        with self._lock:
            self._items[token] = {"id": iid, "machine": machine, "label": label, "warnings": list(warnings),
                                  "at": self.clock()}
            while len(self._items) > DESTROY_TOKENS_KEPT:
                self._items.popitem(last=False)
        return token

    def get(self, token) -> dict | None:
        if not isinstance(token, str):
            return None
        with self._lock:
            got = self._items.get(token)
        if got is None or self.clock() - got["at"] > DESTROY_TOKEN_FOR:
            return None
        return dict(got)

    def drop(self, token: str) -> None:
        with self._lock:
            self._items.pop(token, None)


# ---------------------------------------------------------------- the routes


def register(api, ui, *, json_body, no_store: dict, vast: VastHooks | None = None) -> None:
    """Add the /api/v1/vast routes. `vast` (else ui.hooks.vast, set by webui.new_ui_hooks) gives the services; with
    none every route answers 503 (local-only routes still refuse a remote browser first). On a vast.ai instance
    nothing is added."""
    hooks = ui.hooks
    if app_state.instance_view(hooks) is not None:
        return
    given = vast if vast is not None else getattr(hooks, "vast", None)
    clock = given.now if given is not None else time.time
    offers = OfferCache(clock)
    destroy_tokens = DestroyTokens(clock)
    start_keys = StartKeys(keep_for=ANSWERS_KEPT_FOR, clock=clock)  # start, destroy (memory: their effect is checked)
    rent_memory = StartKeys(keep_for=ANSWERS_KEPT_FOR, clock=clock)  # a rent's press in flight (the file keeps it)
    search_lock = threading.Lock()
    templates_cache: dict = {"at": 0.0, "items": None, "error": ""}
    updates: dict[int, dict] = {}  # instance id -> the last update started here {state, message, started, ended}
    updates_lock = threading.Lock()
    ui.vast_state = {"offers": offers, "destroy_tokens": destroy_tokens, "start_keys": start_keys,
                     "rent_memory": rent_memory, "updates": updates}

    # ---- helpers

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def as_dict(body) -> dict:
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "The body must be a JSON object.")
        return body

    def need_confirm(body: dict, what: str) -> None:
        if body.get("confirm") is not True:
            raise ApiError(400, "bad_request", f"Send {{\"confirm\": true}} to {what}.")

    def services() -> VastHooks:
        if given is None:
            raise ApiError(503, "vast", NOT_AVAILABLE)
        return given

    def market(need_key: bool = True):
        s = services()
        try:
            m = s.market()
        except Exception:  # noqa: BLE001
            m = None
        if m is None:
            raise ApiError(503, "vast", NOT_AVAILABLE)
        if need_key and not has_key():
            raise ApiError(409, "no_key", NO_KEY)
        return m

    def has_key() -> bool:
        try:
            return bool(services().has_key())
        except ApiError:
            raise
        except Exception:  # noqa: BLE001
            return False

    def watch():
        return given.watch if given is not None else None

    def snapshot() -> dict:
        w = watch()
        if w is None:
            return {"account": None, "error": "", "at": 0.0, "key": None, "alerts": [], "stopping": {}}
        try:
            snap = w.snapshot()
        except Exception:  # noqa: BLE001
            snap = None
        return snap if isinstance(snap, dict) else {"account": None, "error": "", "at": 0.0, "key": None,
                                                     "alerts": [], "stopping": {}}

    fresh_lock = threading.Lock()
    fresh_at = [-1e9]

    def read_fresh() -> None:
        """One real account read, shared: not again within FRESH_READ_GAP seconds of the last one."""
        w = watch()
        if w is None:
            return
        with fresh_lock:
            now = time.monotonic()
            if now - fresh_at[0] < FRESH_READ_GAP:
                return
            fresh_at[0] = now
        try:
            w.poll()
        except Exception:  # noqa: BLE001
            pass

    def look_again() -> None:
        w = watch()
        if w is not None:
            try:
                w.request()
            except Exception:  # noqa: BLE001
                pass

    def manager():
        s = services()
        if s.manager is None:
            return None
        try:
            return s.manager()
        except Exception:  # noqa: BLE001
            return None

    def fleet():
        s = services()
        getter = s.fleet if s.fleet is not None else hooks.fleet
        if getter is None:
            return None
        try:
            return getter()
        except Exception:  # noqa: BLE001
            return None

    def spawn(fn) -> None:
        (services().spawn or _spawn)(fn)

    def iid_of(text) -> int:
        if not isinstance(text, str) or not INSTANCE_ID_RE.match(text) or int(text) <= 0:
            raise ApiError(400, "bad_request", "That instance id is not valid.")
        return int(text)

    def market_error(e: BaseException, fallback: str, status: int = 409) -> ApiError:
        kind = getattr(e, "kind", None)
        code = kind if isinstance(kind, str) and re.fullmatch(r"[a-z-]{1,20}", kind) else "vast"
        if code in ("network", "server", "unreadable", "rate"):
            status = 502
        return ApiError(status, code, V.error_text(e, fallback))

    def check_key(body: dict) -> str:
        key = body.get("start_key")
        if not isinstance(key, str) or not START_KEY_RE.match(key):
            raise ApiError(400, "bad_request", "start_key: 8 to 80 letters, digits, - or _ (one per press).")
        return key

    def keyed(keys: StartKeys, key: str, fp: str, run: Callable[[], tuple[int, dict, bool]]) -> Response:
        """The press `key` once: run() -> (status, answer, keep). A kept answer is given again for a repeat."""
        got = keys.begin(key, fp)
        if got is StartKeys.BUSY:
            raise ApiError(409, "in_progress", "This press is still on its way.")
        if got is StartKeys.MISMATCH:
            raise ApiError(409, "start_key_reused", "This start_key was already used for something else; make a new "
                                                    "one for each press.")
        if got is not None:
            status, kept = got
            return reply({**kept, "repeat": True}, status)
        answer, status, keep = None, 200, False
        try:
            status, answer, keep = run()
            return reply({**answer, "repeat": False}, status)
        finally:
            keys.finish(key, {**answer, "repeat": False} if keep and answer is not None else None, status)

    def account_instances() -> list[dict]:
        acct = snapshot().get("account")
        return [r for r in (acct or {}).get("instances") or [] if isinstance(r, dict)] if isinstance(acct, dict) else []

    def fresh_instance(m, iid: int) -> dict | None:
        """The instance as vast.ai lists it now (vastui.VastUI.market_instance), machine id filled from the rental."""
        try:
            rows = m.instances()
        except Exception as e:  # noqa: BLE001
            raise market_error(e, "Your vast.ai instances could not be read, so nothing was done.", 502) from None
        return next((r for r in rows if isinstance(r, dict) and r.get("id") == iid), None)

    def marks() -> tuple[set, set, str]:
        try:
            ignored, favorites, error = market(need_key=False).machines()
        except ApiError:
            return set(), set(), ""
        except Exception:  # noqa: BLE001
            return set(), set(), "The vast.ai machine list could not be read."
        return ({e.get("machine_id") for e in ignored}, {e.get("machine_id") for e in favorites},
                V.safe_text(error, 300))

    def templates(m) -> tuple[list, str]:
        """The account's templates and why they could not be read ("" when they could). After a failed read the last
        good list stands in, and the next try is soon: one lost connection must not hide a template for ten minutes."""
        kept = TEMPLATES_RETRY if templates_cache["error"] else TEMPLATES_KEPT_FOR
        if templates_cache["items"] is not None and clock() - templates_cache["at"] < kept:
            return templates_cache["items"], templates_cache["error"]
        try:
            items, error = list(m.templates()), ""
        except Exception as e:  # noqa: BLE001
            items, error = templates_cache["items"] or [], V.error_text(e, "The templates could not be read.")
        templates_cache.update(at=clock(), items=items, error=error)
        return items, error

    def template_view(t: dict) -> dict:
        return {"key": t.get("hash_id") or "builtin", "name": V.safe_text(t.get("name") or "Template", 120),
                "current": bool(t.get("current", True)) if t.get("hash_id") else True}

    def search_template(m):
        mod = V.mk()
        items, _ = templates(m)
        try:
            saved = m.prefs().get("template")
        except Exception:  # noqa: BLE001
            saved = None
        found = next((t for t in items if saved and saved in (t.get("hash_id"), str(t.get("id")))), None)
        return found or mod.default_template(items)

    def intents_view(m) -> list[dict]:
        try:
            items = m.intents()
        except Exception:  # noqa: BLE001
            return []
        out = []
        for i in items:
            if not isinstance(i, dict):
                continue
            out.append({"label": V.safe_text(i.get("label") or "", 40), "state": V.safe_text(i.get("state") or "", 20),
                        "gpu_name": V.safe_text(i.get("gpu_name") or "", 80), "num_gpus": V.num(i.get("num_gpus")),
                        "price": V.money(i.get("price")), "disk": V.num(i.get("disk")),
                        "created": V.num(i.get("created")), "message": V.safe_text(i.get("message") or "", 400)})
        return out

    # ---- account and spend

    @api.get(BASE + "/account")
    def api_account(request: Request) -> Response:
        """The account as the account watch last read it (no call to vast.ai): credit, burn, hours left, alerts and
        the rents still being settled."""
        avail, why = True, None
        try:
            m = market(need_key=False)
        except ApiError as e:
            avail, why, m = False, e.message, None
        if given is None:
            return reply({"available": False, "why": why, "local": is_local_viewer(request), "key": None})
        snap = snapshot()
        acct = snap.get("account") if isinstance(snap.get("account"), dict) else None
        burn = acct.get("burn") if acct and isinstance(acct.get("burn"), dict) else {}
        return reply({
            "available": avail, "why": why, "local": is_local_viewer(request),
            "key": has_key() if avail else None,
            "credit": V.money(acct.get("credit")) if acct else None,
            "hours_left": V.num(acct.get("hours_left")) if acct else None,
            "empty_at": V.num(acct.get("empty_at")) if acct else None,
            "burn": {k: V.num(burn.get(k)) for k in ("per_hour", "running", "stopped", "gpus", "disks",
                                                      "running_per_hour", "stopped_per_hour")},
            "error": V.safe_text(snap.get("error") or "", 300) or None, "read_at": V.num(snap.get("at")) or None,
            "alerts": [{"id": a.get("id"), "text": V.safe_text(a.get("text") or "", 400), "at": V.num(a.get("at"))}
                       for a in snap.get("alerts") or [] if isinstance(a, dict)],
            "intents": intents_view(m) if m is not None else [],
            "traffic_note": "Traffic (upload and download) is not included."})

    @api.post(BASE + "/account/refresh")
    def api_account_refresh(request: Request) -> Response:
        """Read the account now (one call to vast.ai), then answer as GET /vast/account."""
        market()
        w = watch()
        if w is not None:
            try:
                w.poll()
            except Exception:  # noqa: BLE001  (poll never raises; a broken fake must not either)
                pass
        return api_account(request)

    @api.post(BASE + "/alerts/{iid}/dismiss")
    def api_alert_dismiss(iid: str) -> Response:
        """Hide a stop alert (an instance told to stop that vast.ai still reports running)."""
        n = iid_of(iid)
        w = watch()
        if w is not None:
            w.dismiss_alert(n)
        return reply({"ok": True})

    def ledger():
        s = services()
        if s.ledger is not None:
            return s.ledger()
        w = s.watch
        return getattr(w, "ledger", None) if w is not None else None

    @api.get(BASE + "/spend")
    def api_spend(refresh: int = 0) -> Response:
        """The Spend panel (the ledger of account reads, vast.ai's billed charges at most every 15 minutes, the Fleet's
        runs): today / 7 / 30 days, each instance (7 days), each run (30 days), the alert settings."""
        from rulztrainer import ledger as spend_ledger

        led = ledger()
        if led is None:
            raise ApiError(503, "spend", "The spend ledger is not available here.")
        now = clock()
        rows = led.rows(spend_ledger.day_start(now, 31))
        runs: list = []
        fl = fleet()
        if fl is not None:
            try:
                runs = fl.runs()
            except Exception:  # noqa: BLE001  (no run records: the per-run list is empty)
                runs = []
        charges = None
        try:
            m = market(need_key=False)
        except ApiError:
            m = None
        api_ = getattr(m, "api", None)
        if api_ is not None and has_key():
            try:
                charges = spend_ledger.charges_cached(api_, spend_ledger.day_start(now, 29), now, led.home, now,
                                                      bool(refresh))
            except Exception:  # noqa: BLE001
                charges = None
        acct = snapshot().get("account") or {}
        data = spend_ledger.panel_data(rows, runs, charges, now, acct.get("instances"))
        return reply({
            "periods": [{"name": p["name"], "days": p["days"], "estimated": V.money(p["estimated"]),
                         "billed": V.money(p["billed"])} for p in data["periods"]],
            "instances": [{"id": r["id"], "label": V.safe_text(r.get("label") or "", 120),
                           "gpu": V.safe_text(r.get("gpu") or "", 80), "estimated": V.money(r.get("estimated")),
                           "billed": V.money(r.get("billed")), "idle": V.money(r.get("idle")),
                           "stopped": V.money(r.get("stopped")), "training": V.money(r.get("training")),
                           "idle_hours": V.num(r.get("idle_hours"))} for r in data["instances"]],
            "runs": [{"key": V.safe_text(r.get("key") or "", 120), "job": V.safe_text(r.get("job") or "", 160),
                      "instance": r.get("instance"), "cost": V.money(r.get("cost")), "start": V.num(r.get("start"))}
                     for r in data["runs"]],
            "lines": [V.safe_text(x, 600) for x in spend_ledger.sentences(data)],
            "billed": bool(data["billed"]), "charges_error": V.safe_text(data.get("charges_error"), 300) or None,
            "settings": led.settings(), "alerts_note": ALERTS_NOTE})

    @api.put(BASE + "/spend/settings")
    def api_spend_settings(body=Depends(json_body)) -> Response:
        """{"daily_budget", "low_hours"} (0 = no alert): the budget and low-credit alerts (alerts, not a cap)."""
        from rulztrainer import ledger as spend_ledger

        b = as_dict(body)
        led = ledger()
        if led is None or not getattr(led, "settings_file", None):
            raise ApiError(503, "spend", "The settings file is not available.")
        values = {k: b.get(k) for k in ("daily_budget", "low_hours")}
        for k, v in values.items():
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0):
                raise ApiError(400, "bad_request", f"{k}: a number, 0 or more.")
        current = led.settings()
        merged = {k: (values[k] if values[k] is not None else current.get(k, 0.0)) for k in values}
        try:
            saved = spend_ledger.save_settings(led.settings_file, merged)
        except OSError:
            raise ApiError(409, "save", "The settings could not be saved.") from None
        return reply({"settings": saved, "alerts_note": ALERTS_NOTE})

    # ---- instances

    @api.get(BASE + "/instances")
    def api_instances(request: Request, fresh: int = 0) -> Response:
        """Every instance of the account (the watch's last read) joined with the Fleet's view of it (state, current
        run, RulZ AI Trainer version), its machine's mark, an open stop and the actions this browser may take.
        `?fresh=1` first reads the account now (a page waiting for a new rental); at most one such read per
        FRESH_READ_GAP seconds for the whole server, any other call is answered from the last read.
        An instance the Fleet holds and the account's list does not is `on_account: false`; `left_account` says the
        list can be believed on that (a whole read with no error, LEFT_AFTER seconds or more after it joined)."""
        local = is_local_viewer(request)
        try:
            m = market(need_key=False)
        except ApiError as e:
            return reply({"available": False, "why": e.message, "local": local, "instances": []})
        if fresh:
            read_fresh()
        snap = snapshot()
        stopping = {int(k) for k in (snap.get("stopping") or {}) if str(k).isdigit()}
        ignored, favorites, marks_error = marks()
        lines: dict[int, dict] = {}
        fleet_error = None
        fl = fleet()
        if fl is not None:
            try:
                for line in fl.overview().get("instances") or []:
                    if isinstance(line, dict) and isinstance(line.get("id"), int):
                        lines[line["id"]] = line
            except Exception:  # noqa: BLE001
                fleet_error = "The Fleet could not be read."
        sends: dict[int, dict] = {}
        mgr = manager()
        if mgr is not None:
            try:
                for s in mgr.sends(active=True):
                    if s.get("instance"):
                        sends.setdefault(int(s["instance"]), s)
            except Exception:  # noqa: BLE001
                pass
        rows = account_instances()
        seen = set()
        out = []
        with updates_lock:
            jobs = {k: dict(v) for k, v in updates.items()}
        for row in sorted(rows, key=lambda r: (not r.get("billing"), r.get("id") or 0)):
            iid = row.get("id")
            if not isinstance(iid, int):
                continue
            seen.add(iid)
            view = V.instance_row(row)
            out.append(instance_entry(view, lines.get(iid), local, stopping, ignored, favorites, sends.get(iid),
                                      jobs.get(iid)))
        # A Fleet line that is not in the account's list has LEFT the account only when that list is a whole read with
        # no error, made well after the line joined the Fleet: with no key, before the first read, after a failed one
        # or for an instance rented a moment ago, the list simply does not say.
        read_at = V.num(snap.get("at")) or 0.0
        whole_read = (bool(snap.get("key")) and isinstance(snap.get("account"), dict) and not snap.get("error")
                      and read_at > 0)
        for iid, line in sorted(lines.items()):  # in the Fleet, not (or no longer) on the account
            if iid in seen:
                continue
            left = whole_read and (V.num(line.get("added")) or 0.0) + LEFT_AFTER < read_at
            view = {"id": iid, "label": V.safe_text(line.get("label") or "", 120), "status": "not on the account",
                    "gpu_name": V.safe_text(line.get("gpu") or "", 80), "dph_total": V.money(line.get("dph")),
                    "billing": False, "up": False, "stopped": False, "ours": False, "machine_id": None,
                    "on_account": False, "left_account": left}
            out.append(instance_entry(view, line, local, stopping, ignored, favorites, sends.get(iid),
                                      jobs.get(iid)))
        return reply({"available": True, "local": local, "key": has_key(), "read_at": V.num(snap.get("at")) or None,
                      "error": V.safe_text(snap.get("error") or "", 300) or None, "fleet_error": fleet_error,
                      "machines_error": marks_error or None, "instances": out,
                      "intents": intents_view(m)})

    def instance_entry(view: dict, line, local: bool, stopping: set, ignored: set, favorites: set, send, job) -> dict:
        iid = view["id"]
        on_account = view.get("on_account", True)
        fl_view = V.fleet_line(line)
        mid = view.get("machine_id")
        view.setdefault("on_account", True)
        view.setdefault("left_account", False)
        view.update({
            "in_fleet": fl_view is not None, "fleet": fl_view,
            "mark": V.machine_mark(mid, ignored, favorites),
            "stopping": iid in stopping and bool(view.get("up")),
            "send": None if send is None else {"id": V.safe_text(send.get("id") or "", 60),
                                               "job": V.safe_text(send.get("job") or "", 160),
                                               "state": V.safe_text(send.get("state") or "", 20)},
            "update_job": job,
            "actions": {"stop": on_account and bool(view.get("up")),
                        "start": on_account and bool(view.get("stopped")) and local,
                        "destroy": on_account and local,
                        "reboot": fl_view is not None, "update": fl_view is not None,
                        "remove_from_fleet": fl_view is not None,
                        "favorite": bool(mid), "ignore": bool(mid)},
            "local_only": ["start", "destroy"]})
        return view

    @api.post(BASE + "/instances/{iid}/stop")
    def api_instance_stop(iid: str, body=Depends(json_body)) -> Response:
        """Stop an instance (any device, {"confirm": true}): Market.stop re-reads it and stops that id; the stop is then
        followed until vast.ai no longer reports it running (the send manager's follow, which survives a restart, else
        the account watch's), a loud alert after ten minutes."""
        n = iid_of(iid)
        b = as_dict(body)
        need_confirm(b, "stop the instance")
        m = market()
        try:
            done = m.stop(n)
        except Exception as e:  # noqa: BLE001
            raise market_error(e, "The instance could not be stopped.") from None
        mgr = manager()
        followed = False
        if mgr is not None and hasattr(mgr, "follow_stop"):
            try:
                mgr.follow_stop(n)
                followed = True
            except Exception:  # noqa: BLE001
                followed = False
        w = watch()
        if not followed and w is not None:
            spawn(lambda: w.follow_stop(m, n))
        look_again()
        disk = next((r.get("storage_per_hour") for r in account_instances() if r.get("id") == n), None)
        return reply({"ok": True, "id": done.get("id", n), "requested_at": V.num(done.get("requested_at")),
                      "message": f"Stop asked for instance {n}. Its disk stays"
                                 + (f" and costs ${V.num(disk):.3f}/hour." if V.num(disk) else ".")})

    @api.post(BASE + "/instances/{iid}/start", dependencies=[Depends(local_only)])
    def api_instance_start(iid: str, body=Depends(json_body)) -> Response:
        """Start a stopped instance (this PC only; it bills again). {"confirm": true, "start_key", "shown": {"status",
        "dph_total"}}: the instance is read again first and nothing starts when its status or price moved."""
        n = iid_of(iid)
        b = as_dict(body)
        need_confirm(b, "start the instance")
        key = check_key(b)
        shown = b.get("shown") if isinstance(b.get("shown"), dict) else None
        if shown is None:
            raise ApiError(400, "bad_request", "shown: the instance's status and dph_total as the confirm showed them.")

        def run():
            m = market()
            fresh = fresh_instance(m, n)
            change = instance_changed({**shown, "id": n}, fresh)
            if change:
                look_again()
                return 409, {"error": "changed", "message": change + " Nothing was started: look at it and start it "
                                                                     "again."}, False
            try:
                done = m.start(n)
            except Exception as e:  # noqa: BLE001
                raise market_error(e, "The instance could not be started.") from None
            mgr = manager()
            if mgr is not None and hasattr(mgr, "clear_stop"):
                try:
                    mgr.clear_stop(n)  # a stop asked for earlier must not stop this start again
                except Exception:  # noqa: BLE001
                    pass
            look_again()
            return 200, {"ok": True, "id": n, "started": bool(done.get("started")),
                         "message": V.safe_text(done.get("note") or f"Starting instance {n}.", 200)}, True

        return keyed(start_keys, key, fingerprint("start", n, shown), run)

    @api.post(BASE + "/instances/{iid}/reboot")
    def api_instance_reboot(iid: str, body=Depends(json_body)) -> Response:
        """Reboot a Fleet instance ({"confirm": true, "kill": bool, "start_key"}; Fleet.reboot): its disk is kept. A
        run going there needs kill (it ends without a final save): without it the answer is 409 `run_going`. A repeat
        of the press gets the first answer (no second reboot)."""
        n = iid_of(iid)
        b = as_dict(body)
        need_confirm(b, "reboot the instance")
        key = check_key(b)
        kill = b.get("kill") is True
        fl = fleet()
        if fl is None:
            raise ApiError(503, "fleet", "The Fleet is not available here.")

        def run():
            try:
                done = fl.reboot(n, kill=kill)
            except (Exception, SystemExit) as e:  # noqa: BLE001  (Refused, Unreachable; ssh can raise SystemExit)
                text = V.error_text(e, "The instance could not be rebooted.")
                code = "run_going" if "is running on instance" in text else "refused"
                return 409, {"error": code, "message": text}, False
            look_again()
            return 200, {"ok": True, "id": n, "killed": V.safe_text((done or {}).get("killed"), 160) or None,
                         "message": f"Instance {n} is rebooting."}, True

        return keyed(start_keys, key, fingerprint("reboot", n, kill), run)

    @api.post(BASE + "/instances/{iid}/update/check")
    def api_update_check(iid: str) -> Response:
        """What an update to the newest RulZ AI Trainer would change on a Fleet instance (Fleet.check_update: the
        instance fetches the code over ssh; nothing changes there)."""
        n = iid_of(iid)
        fl = fleet()
        if fl is None:
            raise ApiError(503, "fleet", "The Fleet is not available here.")
        try:
            plan = fl.check_update(n)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            raise ApiError(409, "refused", V.error_text(e, "The check did not work.")) from None
        return reply({"id": n, "plan": update_plan(plan if isinstance(plan, dict) else {})})

    def update_plan(plan: dict) -> dict:
        def ver(v):
            v = v if isinstance(v, dict) else {}
            return {"version": V.safe_text(v.get("version") or "", 40) or None,
                    "commit": V.safe_text(v.get("commit") or "", 20) or None}

        count = int(V.num(plan.get("changed_count")) or 0)
        up_to_date = bool(plan.get("up_to_date")) and not count and not plan.get("unfinished")
        return {"current": ver(plan.get("current")), "latest": ver(plan.get("latest")),
                "branch": V.safe_text(plan.get("branch") or "", 60) or None, "behind": V.num(plan.get("behind")),
                "ahead": V.num(plan.get("ahead")), "changed_count": count,
                "changed": [V.safe_text(x, 120) for x in (plan.get("changed") or [])[:6] if isinstance(x, str)],
                "unfinished": bool(plan.get("unfinished")), "checkout": bool(plan.get("checkout")),
                "up_to_date": up_to_date, "can_update": not up_to_date}

    @api.post(BASE + "/instances/{iid}/update")
    def api_update(iid: str, body=Depends(json_body)) -> Response:
        """Update a Fleet instance's RulZ AI Trainer and restart its WebUI ({"confirm": true, "discard": bool}; discard
        replaces files changed there, as the classic update does after its check). It runs on the Fleet's lane for the
        instance (seconds, or minutes when the requirements changed); the instance list's `update_job` and the
        Fleet's own `updating` state say how it goes. 202."""
        n = iid_of(iid)
        b = as_dict(body)
        need_confirm(b, "update the instance")
        fl = fleet()
        if fl is None:
            raise ApiError(503, "fleet", "The Fleet is not available here.")
        try:  # before a lane is made for it (a lane is a thread for good)
            fl.instance(n)
        except (Exception, SystemExit):  # noqa: BLE001  (rulz_fleet.Refused: not in the Fleet)
            raise ApiError(404, "not_in_fleet", f"Instance {n} is not in the Fleet.") from None
        with updates_lock:
            job = updates.get(n)
            if job is not None and job.get("state") == "going":
                raise ApiError(409, "in_progress", f"Instance {n} is already updating.")
            updates[n] = {"state": "going", "message": "Updating: the code, then the requirements when they changed, "
                                                       "then its WebUI restarts.", "started": clock(), "ended": None}
        discard = b.get("discard") is True

        def work():
            try:
                reply_ = fl.update_trainer(n, discard=discard)
                to = (reply_.get("to") if reply_.get("state") == "done" else reply_.get("current")) or {}
                if reply_.get("state") == "current":
                    text, state = f"Instance {n} already runs the newest RulZ AI Trainer.", "done"
                else:
                    text = f"Instance {n} now runs RulZ AI Trainer {to.get('version') or to.get('commit') or ''}".strip()
                    if reply_.get("note"):
                        text += f". {reply_['note']}"
                    state = "done"
            except (Exception, SystemExit) as e:  # noqa: BLE001
                text, state = V.error_text(e, "The update did not work."), "failed"
            with updates_lock:
                updates[n] = {"state": state, "message": V.safe_text(text, 400), "started": updates[n]["started"],
                              "ended": clock()}

        submit = getattr(fl, "submit", None)
        queued = False
        if callable(submit):
            try:  # one ssh path per instance: the Fleet's own lane for it
                queued = submit(str(n), "control", ("app-update", n), work) is not False
            except Exception:  # noqa: BLE001
                queued = False
        if not queued:
            spawn(work)
        return reply({"ok": True, "id": n, "state": "going", "message": updates[n]["message"]}, 202)

    @api.post(BASE + "/instances/{iid}/fleet-remove")
    def api_fleet_remove(iid: str, body=Depends(json_body)) -> Response:
        """Take an instance out of the Fleet ({"confirm": true}; Fleet.remove_instance): its runs stay on record (one
        still going there is closed as lost: nothing looks at it any more), discovery leaves it out from then on,
        nothing on vast.ai changes."""
        n = iid_of(iid)
        b = as_dict(body)
        need_confirm(b, "remove the instance from the Fleet")
        key = check_key(b)
        fl = fleet()
        if fl is None:
            raise ApiError(503, "fleet", "The Fleet is not available here.")

        def run():
            try:
                fl.remove_instance(n)
            except (Exception, SystemExit) as e:  # noqa: BLE001
                return 409, {"error": "refused", "message": V.error_text(e, "The instance could not be removed.")}, False
            return 200, {"ok": True, "id": n, "message": f"Instance {n} removed; its runs stay on record."}, True

        return keyed(start_keys, key, fingerprint("fleet-remove", n), run)

    # ---- destroy (this PC only, bound to a fresh read)

    def destroy_view(m, n: int) -> tuple[dict, list, list]:
        fresh = fresh_instance(m, n)
        if fresh is None:
            raise ApiError(404, "gone", f"Instance {n} is not on your vast.ai account (any more).")
        refusals, warnings = V.destroy_findings(n, fresh, fleet(), manager(), hooks.tester)
        return fresh, refusals, warnings

    def identity(row: dict) -> dict:
        return {"id": row.get("id"), "machine_id": row.get("machine_id"), "label": row.get("label") or ""}

    register_local_only("POST", "/api/v1" + BASE + "/instances/{iid}/destroy/check")

    @api.post(BASE + "/instances/{iid}/destroy/check", dependencies=[Depends(local_only)])
    def api_destroy_check(iid: str) -> Response:
        """Read the instance from vast.ai now and say what destroying it would lose: {"instance": {id, label,
        machine_id, gpu_name, status, per_hour, ours}, "refusals", "warnings", "confirm", "expires_in"}. The confirm
        token is bound to its id, machine and label (memory only: a restart forgets it)."""
        n = iid_of(iid)
        m = market()
        fresh, refusals, warnings = destroy_view(m, n)
        token = destroy_tokens.issue(n, fresh.get("machine_id"), fresh.get("label") or "",
                                     [w["code"] for w in warnings])
        view = V.instance_row(fresh)
        return reply({"instance": {k: view.get(k) for k in ("id", "label", "machine_id", "gpu_name", "num_gpus",
                                                             "status", "per_hour", "ours", "disk_gb")},
                      "refusals": refusals, "warnings": warnings, "confirm": token if not refusals else None,
                      "expires_in": int(DESTROY_TOKEN_FOR),
                      "message": "Every dataset, model and run on its disk is deleted for good. This cannot be undone."})

    register_local_only("POST", "/api/v1" + BASE + "/instances/{iid}/destroy")

    @api.post(BASE + "/instances/{iid}/destroy", dependencies=[Depends(local_only)])
    def api_destroy(iid: str, body=Depends(json_body)) -> Response:
        """Destroy an instance and its disk (this PC only). {"confirm": <token from /destroy/check>, "start_key",
        "acknowledged": [warning codes], "typed": "<instance id>"}: the instance is read again and must still be the
        same id, machine and label; refusals and unacknowledged warnings stop it; then Market.destroy (its own re-read
        and success check)."""
        n = iid_of(iid)
        b = as_dict(body)
        key = check_key(b)
        token = b.get("confirm")
        if str(b.get("typed") or "").strip() != str(n):
            raise ApiError(400, "bad_request", f"Type the instance's id ({n}) to destroy it.")
        acked = b.get("acknowledged") if isinstance(b.get("acknowledged"), list) else []
        acked = {a for a in acked if isinstance(a, str)}

        def run():
            held = destroy_tokens.get(token)
            if held is None or held["id"] != n:
                return 409, {"error": "confirm", "message": "This confirm is not valid any more: check the instance "
                                                            "again."}, False
            m = market()
            fresh, refusals, warnings = destroy_view(m, n)
            if identity(fresh) != {"id": held["id"], "machine_id": held["machine"], "label": held["label"]}:
                destroy_tokens.drop(token)
                return 409, {"error": "changed", "message": f"Instance {n} changed since it was checked (its machine "
                                                            "or label): nothing was destroyed. Check it again."}, False
            if refusals:
                return 409, {"error": "refused", "message": refusals[0]["text"], "refusals": refusals}, False
            missing = [w for w in warnings if w["code"] not in acked]
            if missing:
                return 409, {"error": "acknowledge", "message": "Confirm what is lost first: " + missing[0]["text"],
                             "warnings": missing}, False
            try:
                done = m.destroy(n)
            except Exception as e:  # noqa: BLE001
                err = market_error(e, "The instance could not be destroyed.")
                return err.status, {"error": err.code, "message": err.message}, False
            destroy_tokens.drop(token)
            look_again()
            return 200, {"ok": True, "id": done.get("id", n), "message": f"Instance {n} destroyed."}, True

        return keyed(start_keys, key, fingerprint("destroy", n, token), run)

    # ---- machines (the shared favorite / ignored list)

    def mid_of(text) -> int:
        if not isinstance(text, str) or not INSTANCE_ID_RE.match(text) or int(text) <= 0:
            raise ApiError(400, "bad_request", "That machine id is not valid.")
        return int(text)

    def entry_view(e: dict) -> dict:
        return {"machine_id": e.get("machine_id"), "gpu": V.safe_text(e.get("gpu") or "", 80),
                "note": V.safe_text(e.get("note") or "", NOTE_MAX), "added": V.safe_text(e.get("added") or "", 40),
                "app": V.safe_text(e.get("app") or "", 40), "dph": V.money(e.get("dph"))}

    @api.get(BASE + "/machines")
    def api_machines() -> Response:
        """The favorite and ignored machines (newest first), shared by every RulZ app that rents on vast.ai."""
        m = market(need_key=False)
        try:
            ignored, favorites, error = m.machines()
        except Exception as e:  # noqa: BLE001
            raise ApiError(409, "machines", V.error_text(e, "The vast.ai machine list could not be read.")) from None
        return reply({"favorites": [entry_view(e) for e in favorites], "ignored": [entry_view(e) for e in ignored],
                      "error": V.safe_text(error, 300) or None,
                      "note": "These lists are shared by all RulZ apps that rent on vast.ai. A machine is a favorite "
                              "or ignored, never both: marking it one way takes it off the other list."})

    def clean_note(v) -> str:
        if not isinstance(v, str):
            return ""
        return " ".join(v.split())[:NOTE_MAX]

    def mark_body(b: dict) -> tuple[str, str, int | None]:
        host = b.get("host_id")
        host = host if isinstance(host, int) and not isinstance(host, bool) and host > 0 else None
        return clean_note(b.get("note")), clean_note(b.get("gpu"))[:80], host

    @api.post(BASE + "/machines/{mid}/favorite")
    def api_favorite(mid: str, body=Depends(json_body)) -> Response:
        """{"note", "gpu"?, "host_id"?, "dph"?}: make the machine a favorite (it leaves the ignored list)."""
        n = mid_of(mid)
        b = as_dict(body)
        note, gpu, host = mark_body(b)
        dph = V.num(b.get("dph"))
        try:
            market(need_key=False).favorite_machine(n, note, gpu, host, dph if dph is not None and dph >= 0 else None)
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ApiError(409, "machines", V.error_text(e, "The machine could not be made a favorite.")) from None
        return reply({"ok": True, "machine_id": n, "mark": "favorite",
                      "message": f"Machine {n} is a favorite. Its offers come first in every RulZ app that rents on "
                                 "vast.ai."})

    @api.post(BASE + "/machines/{mid}/ignore")
    def api_ignore(mid: str, body=Depends(json_body)) -> Response:
        """{"note", "gpu"?, "host_id"?}: ignore the machine (it leaves the favorites); its offers are left out of
        every search. An instance on it is not touched."""
        n = mid_of(mid)
        note, gpu, host = mark_body(as_dict(body))
        try:
            market(need_key=False).ignore_machine(n, note, gpu, host)
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ApiError(409, "machines", V.error_text(e, "The machine could not be ignored.")) from None
        return reply({"ok": True, "machine_id": n, "mark": "ignored",
                      "message": f"Machine {n} is ignored. Its offers are hidden in every RulZ app that rents on "
                                 "vast.ai."})

    @api.delete(BASE + "/machines/{mid}/favorite")
    def api_unfavorite(mid: str) -> Response:
        n = mid_of(mid)
        try:
            market(need_key=False).unfavorite_machine(n)
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ApiError(409, "machines", V.error_text(e, "The favorite could not be removed.")) from None
        return reply({"ok": True, "machine_id": n, "mark": ""})

    @api.delete(BASE + "/machines/{mid}/ignore")
    def api_unignore(mid: str) -> Response:
        n = mid_of(mid)
        try:
            market(need_key=False).unignore_machine(n)
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ApiError(409, "machines", V.error_text(e, "The machine could not be un-ignored.")) from None
        return reply({"ok": True, "machine_id": n, "mark": ""})

    # ---- offers

    @api.get(BASE + "/filters")
    def api_filters() -> Response:
        """The search filters as vast.ai's page has them (rulz_market.FILTERS: kind, unit, bounds, options, group),
        their defaults, the saved ones (market.json), the sorts, and the GPU models and countries seen in the market
        (a wide search cached a day)."""
        mod = V.mk()
        m = market(need_key=False)
        try:
            saved = m.prefs()
        except Exception:  # noqa: BLE001
            saved = {"filters": mod.default_filters(), "template": None}
        catalog = {"gpus": [], "countries": [], "live": False}
        if has_key():
            try:
                fn = getattr(m, "catalog", None)
                catalog = fn() if callable(fn) else mod.catalog(m.api, m.home)
            except Exception:  # noqa: BLE001
                pass
        return reply({"groups": list(mod.GROUPS), "filters": [f.to_dict() for f in mod.FILTERS],
                      "defaults": mod.default_filters(), "saved": saved.get("filters"),
                      "template": saved.get("template"),
                      "catalog": {"gpus": [V.safe_text(g, 60) for g in catalog.get("gpus") or []],
                                  "countries": [{"code": V.safe_text(c.get("code"), 4),
                                                 "name": V.safe_text(c.get("name"), 60),
                                                 "region": V.safe_text(c.get("region"), 4)}
                                                for c in catalog.get("countries") or [] if isinstance(c, dict)],
                                  "live": bool(catalog.get("live"))}})

    @api.put(BASE + "/prefs")
    def api_prefs(body=Depends(json_body)) -> Response:
        """{"filters"?, "template"?}: the saved search (market.json, shared with the classic tab). The after-run
        choice is not set here (a send decides it where it is made)."""
        b = as_dict(body)
        change = {k: b[k] for k in ("filters", "template") if k in b}
        if not change:
            raise ApiError(400, "bad_request", "Send filters or template.")
        try:
            saved = market(need_key=False).set_prefs(**change)
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ApiError(409, "bad", V.error_text(e, "The search could not be saved.")) from None
        return reply({"filters": saved.get("filters"), "template": saved.get("template")})

    @api.post(BASE + "/offers")
    def api_offers(body=Depends(json_body)) -> Response:
        """Search vast.ai's offers. {"mode": "fit" | "all", "filters"?, "offset"?, "limit"?}.

        fit: the run being set up (the settings draft) decides: its disk, one GPU and the smallest card the Guide's
        memory table fits it on are laid over the saved filters; each offer is checked against its own card, those
        that do not fit are left out (counted in `not_fitting`), favorites come first, ignored machines are left out
        (counted in `hidden`), and the 15% rule is marked (`recommended`: the offer an automatic pick would take;
        `within_margin` on each favorite). When the memory cannot be worked out the saved filters are searched and
        every offer says fit "unknown". all: the filters given (else the saved ones), favorites first, ignored left
        out."""
        b = as_dict(body)
        mode = b.get("mode", "all")
        if mode not in ("fit", "all"):
            raise ApiError(400, "bad_request", 'mode: "fit" or "all".')
        offset = b.get("offset", 0)
        limit = b.get("limit", 50)
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ApiError(400, "bad_request", "offset: a whole number, 0 or more.")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= PAGE_MAX:
            raise ApiError(400, "bad_request", f"limit: 1 to {PAGE_MAX}.")
        mod = V.mk()
        m = market()
        needs = cfg = None
        if mode == "fit":
            try:
                cfg = ui.draft().config()
            except ApiError:
                raise
            except (TypeError, ValueError) as e:
                raise ApiError(409, "invalid", V.safe_text(f"A setting is invalid: {e}", 300)) from None
            try:
                needs = V.needs_of(cfg)
            except Exception as e:  # noqa: BLE001
                needs = {"unknown": f"What the run needs could not be worked out ({type(e).__name__}).",
                         "disk_gb": V.MODELS_GB + V.SPARE_GB, "basis": "", "vram_gb": None, "family": ""}
            filters = V.fit_filters(m.prefs()["filters"], needs)
        else:
            filters = b.get("filters") if isinstance(b.get("filters"), dict) else m.prefs()["filters"]
        filters = mod.clean_filters(filters)
        template = search_template(m)
        with search_lock:
            try:
                found = m.search(filters, template)
            except Exception as e:  # noqa: BLE001
                raise market_error(e, "The search did not work.", 502) from None
        kept = list(found)
        hidden = len(getattr(found, "hidden", []) or [])
        machines_error = V.safe_text(getattr(found, "machines_error", "") or "", 300) or None
        offers.put(kept, filters, template)
        disk = int(filters["disk"])
        not_fitting = 0
        picked = None
        if mode == "fit":
            rows = []
            for o in kept:
                fit = V.fit_of(cfg, needs, o)
                if fit["level"] == "no":
                    not_fitting += 1
                    continue
                rows.append((o, fit))
            fitting = [o for o, f in rows if f["level"] == "ok" and o.type != "reserved" and o.rentable]
            best = mod.pick_offer(fitting) if fitting else None
            picked = best.id if best is not None else None
            views = []
            for o, fit in rows:
                v = V.offer_view(o, disk)
                v["fit"] = fit
                views.append(v)
            V.mark_margin(views, picked)
        else:
            views = [V.offer_view(o, disk) for o in kept]
            for v in views:
                v["fit"] = None
                v["recommended"] = False
                v["within_margin"] = None
        page = views[offset:offset + limit]
        return reply({"mode": mode, "total": len(views), "offset": offset, "offers": page, "hidden": hidden,
                      "not_fitting": not_fitting, "machines_error": machines_error, "filters": filters,
                      "needs": None if needs is None else {k: needs.get(k) for k in ("family", "vram_gb", "disk_gb",
                                                                                     "unknown", "basis",
                                                                                     "block_swap")},
                      "template": template_view(template) if template else None,
                      "margin": mod.FAVORITE_PRICE_MARGIN})

    # ---- rent

    def credit_hours(extra: float | None) -> dict:
        acct = snapshot().get("account") or {}
        burn = V.num((acct.get("burn") or {}).get("per_hour")) or 0.0
        credit = V.num(acct.get("credit"))
        return {"credit": V.money(credit), "burn_per_hour": V.money(burn),
                "hours_after": V.lasts(credit, burn + (extra or 0.0)) if credit is not None else None}

    def cached_offer(offer_id):
        if not isinstance(offer_id, int) or isinstance(offer_id, bool) or offer_id <= 0:
            raise ApiError(400, "bad_request", "offer_id: the id of an offer from the last search.")
        got = offers.get(offer_id)
        if got is None:
            raise ApiError(409, "search_again", "That offer is not from a recent search here: search again.")
        return got

    def bid_of(o, b: dict):
        if getattr(o, "type", "ask") != "bid":
            return None
        bid = V.num(b.get("bid"))
        if bid is None or bid <= 0:
            raise ApiError(400, "bad_request", "An interruptible offer needs a bid (dollars per hour for the GPU).")
        return bid

    @api.post(BASE + "/rent/preview")
    def api_rent_preview(request: Request, body=Depends(json_body)) -> Response:
        """What the rent confirm shows for an offer of the last search ({"offer_id", "bid"?}): price per hour and per
        day with the disk, what the credit lasts with it on top of what bills now, warnings, the ssh key's state,
        the templates, the rents still open, and why it cannot be rented now (`blocked`)."""
        b = as_dict(body)
        o, filters, template, _ = cached_offer(b.get("offer_id"))
        m = market()
        bid = V.num(b.get("bid")) if getattr(o, "type", "ask") == "bid" else None
        price = V.offer_price(o, bid)
        disk = int(filters["disk"])
        warnings = []
        if services().rent_warnings is not None:
            try:
                warnings = [V.safe_text(w, 400) for w in services().rent_warnings(o, disk, bid, 0, V.MODELS_GB)]
            except Exception:  # noqa: BLE001
                warnings = []
        try:
            ssh = m.ssh_key_state()
        except Exception as e:  # noqa: BLE001
            ssh, warnings = None, warnings + [V.error_text(e, "Your ssh key could not be checked.")]
        items, terror = templates(m)
        mod = V.mk()
        chosen = search_template(m)
        intents = intents_view(m)
        local = is_local_viewer(request)
        blocked = []
        if not local:
            blocked.append("Only from a browser on this PC.")
        if intents:
            blocked.append("Another rent is still open: check it again or dismiss it first.")
        if ssh in ("missing", "not_on_account"):
            blocked.append("The ssh key is not ready.")
        if getattr(o, "type", "ask") == "reserved":
            blocked.append("Reserved offers cannot be rented here. Rent them on vast.ai.")
        if getattr(o, "type", "ask") == "bid" and (price is None or (o.min_bid is not None and bid is not None
                                                                      and bid < o.min_bid)):
            blocked.append("The bid is under the minimum.")
        tlist = [template_view(t) for t in items] or [template_view(mod.BUILTIN)]
        return reply({"offer": V.offer_view(o, disk), "disk_gb": disk, "price_per_hour": V.money(price),
                      "per_day": V.money(price * 24) if price is not None else None, "bid": bid,
                      "min_bid": V.money(o.min_bid), **credit_hours(price),
                      "warnings": warnings, "ssh": ssh, "templates": tlist,
                      "template": (chosen.get("hash_id") or "builtin") if chosen else "builtin",
                      "templates_error": terror or None, "intents": intents, "blocked": blocked,
                      "can_rent": not blocked, "local": local,
                      "billing_note": "It keeps billing until you stop or destroy it.",
                      "no_timer_note": getattr(boot_module(), "LEAVE_TEXT", None)})  # (a rent here has no run: no timer)

    def find_by_mark(m, khash: str) -> tuple[str, dict] | None:
        mark = rent_mark(khash)
        try:
            for r in m.rentals():
                if mark in str(r.get("note") or ""):
                    return "rented", r
            for i in m.intents():
                if mark in str(i.get("note") or ""):
                    return "pending", i
        except Exception:  # noqa: BLE001
            return None
        return None

    def rented_answer(r: dict) -> dict:
        return {"state": "rented", "rental": {"id": r.get("id"), "label": V.safe_text(r.get("label") or "", 40),
                                              "price": V.money(r.get("price")),
                                              "real_price": V.money(r.get("real_price")),
                                              "price_over": bool(r.get("price_over")),
                                              "note": V.safe_text(MARK_RE.sub("", str(r.get("note") or "")).strip(),
                                                                  300) or None},
                "message": f"Rented instance {r.get('id')}. It is starting; it shows under Your instances."}

    def pending_answer(label: str, message: str) -> dict:
        return {"state": "pending", "label": V.safe_text(label, 40), "message": V.safe_text(message, 400)}

    register_local_only("POST", "/api/v1" + BASE + "/rent")

    @api.post(BASE + "/rent", dependencies=[Depends(local_only)])
    def api_rent(body=Depends(json_body)) -> Response:
        """Rent an offer of the last search (this PC only). {"confirm": true, "start_key", "offer_id", "price": the
        price per hour the confirm showed, "template": "builtin" | a template key, "bid"?}.

        200 {"state": "rented", "rental"}; 202 {"state": "pending", "label"}: vast.ai gave no clear answer, the rent
        may exist, the sends loop is checking the account for its label (see /rent/intents) and nothing else can be
        rented until that is settled; 409 a clear refusal (nothing was rented; `new_price` / `min_bid` when that was
        why); 502 {"state": "unknown"}: something failed after the request may have gone. A repeat of the same
        start_key, also after a restart of this app, gets the first answer and never rents again."""
        b = as_dict(body)
        need_confirm(b, "rent the offer")
        key = check_key(b)
        offer_id = b.get("offer_id")
        if not isinstance(offer_id, int) or isinstance(offer_id, bool) or offer_id <= 0:
            raise ApiError(400, "bad_request", "offer_id: the id of an offer from the last search.")
        shown = V.num(b.get("price"))
        bid_given = V.num(b.get("bid"))
        disk_gb = b.get("disk_gb")
        if not isinstance(disk_gb, int) or isinstance(disk_gb, bool) or disk_gb <= 0:
            raise ApiError(400, "bad_request", "disk_gb: the disk (GB) the rent preview showed.")
        tkey = b.get("template", "builtin")
        if not isinstance(tkey, str) or not tkey or len(tkey) > 80:
            raise ApiError(400, "bad_request", 'template: "builtin" or a template key from the preview.')
        khash = key_hash(key)
        # the press's fingerprint from the body alone: a repeat after a restart (no offer cache yet) is still known
        fp = fingerprint("rent", offer_id, shown, tkey, bid_given, disk_gb)
        m = market()
        keys = RentKeys(lambda: getattr(m, "home", None), clock)

        got = rent_memory.begin(key, fp)
        if got is StartKeys.BUSY:
            raise ApiError(409, "in_progress", "This rent is still on its way.")
        if got is StartKeys.MISMATCH:
            raise ApiError(409, "start_key_reused", "This start_key was already used for another rent; make a new one "
                                                    "for each press.")
        if got is not None:
            status, kept = got
            return reply({**kept, "repeat": True}, status)
        answer, status, keep = None, 200, False
        try:
            status, answer, keep = rent_once(m, keys, khash, fp, b, offer_id, tkey, shown, disk_gb)
            return reply({**answer, "repeat": answer.get("repeat", False)}, status)
        finally:
            # only a settled answer is kept in memory: a pending or unknown one is looked up again on a repeat
            rent_memory.finish(key, answer if keep and answer is not None and status == 200 else None, status)

    def rent_once(m, keys: RentKeys, khash: str, fp: str, b: dict, offer_id: int, tkey: str, shown, disk_gb: int):
        """(status, answer, keep) of one rent press (see api_rent). The record of earlier presses is read first, so a
        repeat is answered before anything else is looked at."""
        before = keys.get(khash)
        if before is not None:
            if before.get("fp") != fp:
                raise ApiError(409, "start_key_reused", "This start_key was already used for another rent; make a new "
                                                        "one for each press.")
            if keys.settled(before) and isinstance(before.get("answer"), dict):
                return int(before.get("status") or 200), {**before["answer"], "repeat": True}, True
            # begun, pending or unknown: looked for again by its mark, never sent again
            found = find_by_mark(m, khash)
            if found is not None and found[0] == "rented":
                ans = {**rented_answer(found[1]), "repeat": True}
                keys.finish(khash, 200, ans)
                return 200, ans, True
            if found is not None:
                ans = pending_answer(found[1].get("label") or "", found[1].get("message") or RENT_UNKNOWN)
                if before.get("state") != "done":
                    keys.finish(khash, 202, ans)  # keeps the label, so a dismiss here can settle it
                return 202, {**ans, "repeat": True}, True
            return 502, {"state": "unknown", "error": "unknown", "message": RENT_UNKNOWN, "repeat": True}, True
        o, filters, _template_used, _ = cached_offer(offer_id)
        if int(filters["disk"]) != disk_gb:  # the offer cache is the PC's: another search may have changed its disk
            return 409, {"error": "search_again", "message": f"This offer was searched again with {int(filters['disk'])}"
                                                             f" GB of disk, not the {disk_gb} GB shown: look at its "
                                                             "preview again.", "disk_gb": int(filters["disk"])}, False
        bid = bid_of(o, b)
        price = V.offer_price(o, bid)
        if shown is None or price is None or abs(price - shown) > 0.0005:
            return 409, {"error": "price_changed", "message": "The price is not the one this offer has here: look "
                                                              "at the offer again.",
                         "price_per_hour": V.money(price)}, False
        template = None
        if tkey != "builtin":
            items, terror = templates(m)
            template = next((t for t in items if t.get("hash_id") == tkey), None)
            if template is None and terror:
                return 502, {"error": "template", "message": "Your vast.ai templates could not be read, so nothing was "
                                                             "rented. Try again in a moment."}, False
            if template is None:
                return 409, {"error": "template", "message": "That template is not on your vast.ai account (any "
                                                             "more)."}, False
        blocker = keys.begin(khash, fp, market=m)  # fsynced before anything is sent; refused while a rent is open
        if blocker is not None:
            what = (f"the rent {V.safe_text(blocker['label'], 40)} ({V.safe_text(blocker.get('gpu_name'), 60) or 'GPU'}, "
                    f"{V.safe_text(blocker.get('state'), 20)})" if blocker.get("label") else
                    "another rent press that is still on its way")
            return 409, {"error": "rent_open", "message": f"Nothing was rented: {what} has no known outcome yet. "
                                                          "Wait for it, or check or dismiss it under Rents being "
                                                          "checked.",
                         "open": {k: V.safe_text(v, 60) for k, v in blocker.items()}}, False
        try:
            rental = m.rent(o, filters, template, int(filters["disk"]), rent_mark(khash), bid, None)
        except Exception as e:  # noqa: BLE001
            kind = getattr(e, "kind", None)
            if type(e).__name__ == "MarketError" and kind == "pending":
                ans = pending_answer((getattr(e, "data", {}) or {}).get("label") or "",
                                     V.error_text(e, RENT_UNKNOWN))
                keys.finish(khash, 202, ans)
                look_again()
                return 202, ans, True
            if type(e).__name__ == "MarketError" and getattr(e, "definite", False):
                keys.drop(khash)  # nothing was rented: the same press may try again
                data = getattr(e, "data", {}) or {}
                err = market_error(e, "Nothing was rented.")
                ans = {"error": err.code, "state": "refused", "message": err.message}
                if V.num(data.get("new_price")) is not None:
                    ans["new_price"] = V.money(data["new_price"])
                if V.num(data.get("min_bid")) is not None:
                    ans["min_bid"] = V.money(data["min_bid"])
                return err.status, ans, False
            print(f"[vast app] rent: {type(e).__name__}", flush=True)
            ans = {"state": "unknown", "error": "unknown", "message": RENT_UNKNOWN}
            keys.finish(khash, 502, ans)
            look_again()
            return 502, ans, True
        ans = rented_answer(rental if isinstance(rental, dict) else {})
        keys.finish(khash, 200, ans)
        look_again()
        return 200, ans, True

    @api.get(BASE + "/rent/intents")
    def api_intents() -> Response:
        """The rents whose answer was lost, still being settled ({"label", "state": sending | checking | unresolved,
        ...}): while one is open nothing else can be rented."""
        return reply({"intents": intents_view(market(need_key=False))})

    def label_of(text) -> str:
        if not isinstance(text, str) or not LABEL_RE.match(text):
            raise ApiError(400, "bad_request", "That rent label is not valid.")
        return text

    @api.post(BASE + "/rent/intents/{label}/check")
    def api_intent_check(label: str) -> Response:
        """Look for the rent's instance now (Market.check_intent): {"found", "rental"?}."""
        lab = label_of(label)
        m = market()
        try:
            got = m.check_intent(lab)
        except Exception as e:  # noqa: BLE001
            raise market_error(e, "Your vast.ai instances could not be read.") from None
        if got.get("found"):
            look_again()
            return reply({"found": True, **rented_answer(got.get("rental") or {})})
        return reply({"found": False, "message": "No instance with that label yet."})

    @api.post(BASE + "/rent/intents/{label}/dismiss")
    def api_intent_dismiss(label: str) -> Response:
        """Drop a rent that was never found (Market.dismiss_intent: only once its checks ended or it is ten minutes
        old and was checked)."""
        lab = label_of(label)
        m = market(need_key=False)
        try:
            m.dismiss_intent(lab)
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001
            raise market_error(e, "It could not be dismissed.") from None
        RentKeys(lambda: getattr(m, "home", None), clock).settle_label(lab)  # its presses' outcome is now known
        return reply({"ok": True})

    # ---- the ssh key

    @api.get(BASE + "/ssh-key")
    def api_ssh_key(request: Request) -> Response:
        """{"state": "missing" | "on_account" | "not_on_account", "local"}: this PC's public key and the account."""
        m = market()
        try:
            st = m.ssh_key_state()
        except Exception as e:  # noqa: BLE001
            raise market_error(e, "Your ssh key could not be checked.", 502) from None
        return reply({"state": st, "local": is_local_viewer(request)})

    register_local_only("POST", "/api/v1" + BASE + "/ssh-key")

    @api.post(BASE + "/ssh-key", dependencies=[Depends(local_only)])
    def api_ssh_key_add(body=Depends(json_body)) -> Response:
        """Put this PC's public key on the vast.ai account (this PC only, {"confirm": true}): it changes the account so
        this app can reach the instances it rents. The private key never leaves this PC."""
        b = as_dict(body)
        need_confirm(b, "add this PC's ssh key to your vast.ai account")
        key = check_key(b)
        m = market()

        def run():
            try:
                done = m.add_ssh_key()
            except Exception as e:  # noqa: BLE001
                err = market_error(e, "The key could not be added.")
                return err.status, {"error": err.code, "message": err.message}, False
            try:
                st = m.ssh_key_state()
            except Exception:  # noqa: BLE001
                st = None
            return 200, {"added": bool((done or {}).get("added")), "state": st,
                         "message": "Your ssh key is on your vast.ai account." if st == "on_account" else
                         "The key was sent; its state could not be read back."}, True

        return keyed(start_keys, key, fingerprint("ssh-key"), run)

    register_local_only("POST", "/api/v1" + BASE + "/instances/{iid}/start")


def instance_changed(shown: dict, fresh) -> str:
    """vastui.instance_changed: what changed in an instance since it was shown (a sentence), or ""."""
    if not fresh:
        return "That instance is not on your account any more."
    if (fresh.get("status") or "") != (shown.get("status") or ""):
        return f"Instance {shown.get('id')} is now {V.safe_text(fresh.get('status') or 'unknown', 40)}, not " \
               f"{V.safe_text(shown.get('status') or '', 40)}."
    a, b = V.num(shown.get("dph_total")), V.num(fresh.get("dph_total"))
    if a is not None and b is not None and abs(a - b) > 0.0005:
        return f"The price changed from ${a:.3f} to ${b:.3f} per hour."
    if (a is None) != (b is None):
        return "The price could not be compared with the one shown."
    return ""
