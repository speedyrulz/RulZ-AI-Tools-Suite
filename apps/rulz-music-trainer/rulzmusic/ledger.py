# Copied from rulztrainer 4.22.0 rulztrainer/ledger.py
# Adapted for RulZ Music Trainer: MT state home, this app's rentals in the tables
"""Spend ledger: what the vast.ai rentals actually cost, per day, per instance and per run.

Standard library only. The Rent GPUs tab's account watch hands every successful account read to `Ledger.record`,
which appends a row to ledger.jsonl in the state home (music_identity.state_home()) when something changed
or ten minutes passed. `spend` integrates the hourly price over the time between samples and splits it into
training (a Fleet run was on the instance), idle (billed at the full price, no run) and stopped (disk only).
This is an estimate: it knows the hourly price, not traffic, and it cannot see the time the WebUI was closed (those
gaps are counted, not guessed). The approximate credit drop includes traffic and gaps; vast.ai's billed charges
are available through `fetch_charges` (a read-only GET, cached for 15 minutes).

MT: every row keeps the whole account (nothing is filtered when recording), but the per-instance and per-run tables
only list this app's rentals: an instance the snapshot marks `ours` or that is in this app's Fleet. The credit, the
billed charges and the total burn are the whole account's and say so. The lock is the scripts/vast copy of train_queue.

Nothing here starts, stops or changes an instance: the only network call is the charges GET."""
from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time
from datetime import datetime, timedelta
import sys
from pathlib import Path

_VAST_DIR = Path(__file__).resolve().parents[1] / "scripts" / "vast"  # MT: scripts/vast is loaded by path
if str(_VAST_DIR) not in sys.path:
    sys.path.insert(0, str(_VAST_DIR))
import music_identity  # noqa: E402  # MT: the state home
from _train_queue import QueueLock  # noqa: E402  # MT: standard library only (copy of rulztrainer.train_queue)

VERSION = 1
SAMPLE_EVERY = 600.0  # a row at least this often while the WebUI watches
MAX_GAP = 1200.0  # between two samples more than this: the WebUI was closed, nothing is integrated
CLOCK_BACK = 60.0  # a read this much older than the last row: the PC clock was set back
CACHE_SECONDS = 900.0  # billed charges are asked for again after 15 minutes
FORCE_MIN_SECONDS = 60.0  # MT: even Refresh asks vast.ai at most once a minute
_FETCH_LOCK = threading.Lock()  # MT: one billing fetch at a time (pages refreshing together share the answer)
_ROW_TIME = re.compile(rb'\{"v":\s*\d+,\s*"t":\s*(\d+(?:\.\d+)?),')  # how a row begins as sample() writes it
LEDGER_FILE = "ledger.jsonl"
CACHE_FILE = "charges_cache.json"
ALERT_FILE = "ledger_alerts.json"
SETTINGS_FILE = "ledger_settings.json"  # MT: its own file in the state home
DEFAULT_SETTINGS = {"daily_budget": 0.0, "low_hours": 0.0}  # 0 = no alert
DAY = 86400.0
TOPUP_EPSILON = 0.005


def default_home() -> Path:
    return music_identity.state_home()  # MT


def _num(v):
    try:
        n = float(v)
    except (TypeError, ValueError):
        return None
    return n if n == n and abs(n) != float("inf") else None


def _day(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d")


def _next_midnight(t: float) -> float:
    d = datetime.fromtimestamp(t)
    return (datetime(d.year, d.month, d.day) + timedelta(days=1)).timestamp()


def day_start(t: float, days_ago: int = 0) -> float:
    d = datetime.fromtimestamp(t).date() - timedelta(days=days_ago)
    return time.mktime((d.year, d.month, d.day, 0, 0, 0, -1, -1, -1))


# ---------------------------------------------------------------- sampling


def row_from_snapshot(account: dict, now: float) -> dict:
    """The ledger row for an account read ({"credit", "instances": [parsed]})."""
    insts = []
    for i in (account or {}).get("instances") or []:
        if not isinstance(i, dict) or i.get("id") is None:
            continue
        insts.append({"id": i.get("id"), "label": str(i.get("label") or ""), "billing": bool(i.get("billing")),
                      "per_hour": round(_num(i.get("per_hour")) or 0.0, 6), "gpu": str(i.get("gpu_name") or ""),
                      "num_gpus": int(_num(i.get("num_gpus")) or 1), "disk_gb": _num(i.get("disk_gb")) or 0.0,
                      "status": str(i.get("status") or ""), "ours": bool(i.get("ours")),  # MT: kept for the tables
                      "rt": bool(i.get("is_rt") or i.get("rt"))})
    credit = _num((account or {}).get("credit"))
    return {"v": VERSION, "t": round(float(now), 3), "credit": credit, "instances": insts}


def _signature(row: dict) -> tuple:
    return tuple(sorted((i.get("id"), bool(i.get("billing")), round(_num(i.get("per_hour")) or 0.0, 4),
                         i.get("status")) for i in row.get("instances") or []))


def changed(old: dict | None, new: dict) -> bool:
    """Something worth a row: another set of instances, billing or price, or the credit went up (a top-up)."""
    if old is None or _signature(old) != _signature(new):
        return True
    a, b = _num(old.get("credit")), _num(new.get("credit"))
    return a is not None and b is not None and b > a + TOPUP_EPSILON


def read_rows(path: Path, since: float | None = None) -> list[dict]:
    """The rows of a ledger file in time order. A broken line (a half-written one, a hand edit) is skipped.
    `n` is the row's place in the file, the order the reads were really made in (credit_check). A row from before `since`
    is told by how its line begins and not decoded: rows can be out of time order (CLOCK_BACK), so every line is seen."""
    rows: list[dict] = []
    try:
        lines = Path(path).read_bytes().splitlines()
    except OSError:
        return rows
    for n, raw in enumerate(lines):
        if since is not None:
            begins = _ROW_TIME.match(raw)
            if begins and float(begins[1]) < since:
                continue
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        t = _num(row.get("t")) if isinstance(row, dict) else None
        if t is None or not isinstance(row.get("instances"), list):
            continue
        if since is not None and t < since:
            continue
        row["n"] = n
        rows.append(row)
    rows.sort(key=lambda r: r["t"])
    return rows


def sample(account: dict, now: float, path: Path) -> bool:
    """Append a row to `path` when something changed or SAMPLE_EVERY passed since the last one. Returns whether a
    row was written. The file is locked while it is read and appended."""
    path = Path(path)
    row = row_from_snapshot(account, now)
    with QueueLock(path.with_name(path.name + ".lock")):
        last = _last_row(path)
        since = None if last is None else row["t"] - last["t"]
        if since is not None and since < -CLOCK_BACK:
            since = None  # the PC clock was ahead and has been set back: a row at its real time (read_rows sorts)
        if since is not None and since < SAMPLE_EVERY and not changed(last, row):
            return False
        if since is not None and since <= 0:
            row["t"] = round(last["t"] + 0.001, 3)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a+b") as raw:
            raw.seek(0, os.SEEK_END)
            if raw.tell():
                raw.seek(-1, os.SEEK_END)
                if raw.read(1) != b"\n":
                    raw.write(b"\n")
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    return True


def _last_row(path: Path) -> dict | None:
    """The last good row, read from the end of the file only."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and _num(row.get("t")) is not None and isinstance(row.get("instances"), list):
            return row
    return None


# ---------------------------------------------------------------- spend from samples


def run_spans(records: list[dict] | None, now: float) -> list[dict]:
    """Fleet run records as {key, job, instance, start, end} (a run still going ends now)."""
    out = []
    for r in records or []:
        if not isinstance(r, dict):
            continue
        start = _num(r.get("started")) or _num(r.get("first_seen"))
        if not start or r.get("instance") in (None, ""):
            continue
        end = _num(r.get("ended")) or _num(r.get("finished"))
        if end is None:
            end = now if r.get("state") in (None, "running") else (_num(r.get("modified")) or now)
        if end <= start:
            continue
        out.append({"key": str(r.get("key") or r.get("job") or ""), "job": str(r.get("job") or ""),
                    "instance": str(r.get("instance")), "start": start, "end": end})
    return out


def _empty_part() -> dict:
    return {"total": 0.0, "training": 0.0, "idle": 0.0, "stopped": 0.0}


def spend(rows: list[dict], start: float, end: float, runs: list[dict] | None = None) -> dict:
    """The price per hour times the time between consecutive samples, from `start` to `end` (epoch seconds).

    A row's state holds until the next row. Between two rows more than MAX_GAP apart the WebUI was closed: nothing
    is integrated there, the time is counted in `gap_hours` and listed in `gaps`. After the last row the state holds
    only when the interval to `end` is at most MAX_GAP; otherwise it is a gap.

    Returns {start, end, total, split{training, idle, stopped}, idle_hours, stopped_hours, by_day{day: part},
    by_instance{id: part + label, gpu, hours, idle_hours, stopped_hours}, runs{key: cost}, gap_hours,
    gaps[[from, to]], samples}. `runs` are rows of run_spans(); with two runs on one instance at once the cost of
    that time is split between them equally."""
    spans = list(runs or [])
    if not all("start" in r for r in spans):
        spans = run_spans(spans, end)
    out = {"start": start, "end": end, "total": 0.0, "split": {"training": 0.0, "idle": 0.0, "stopped": 0.0},
           "idle_hours": 0.0, "stopped_hours": 0.0, "by_day": {}, "by_instance": {}, "runs": {}, "gap_hours": 0.0,
           "gaps": [], "samples": 0}
    if end <= start:
        return out
    rows = [r for r in rows if _num(r.get("t")) is not None]
    if not rows:
        return out
    out["samples"] = sum(1 for r in rows if start <= r["t"] <= end)

    def add_gap(a: float, b: float) -> None:
        a, b = max(a, start), min(b, end)
        if b > a:
            if out["gaps"] and abs(out["gaps"][-1][1] - a) < 1e-6:
                out["gaps"][-1][1] = b
            else:
                out["gaps"].append([a, b])
            out["gap_hours"] += (b - a) / 3600.0

    if rows[0]["t"] > start:
        add_gap(start, rows[0]["t"])
    for i, row in enumerate(rows):
        t0 = row["t"]
        nxt = rows[i + 1]["t"] if i + 1 < len(rows) else None
        if nxt is None:
            seg_end = end if end - t0 <= MAX_GAP else t0
            if end - t0 > MAX_GAP:
                add_gap(t0, end)
        elif nxt - t0 > MAX_GAP:  # the WebUI was closed in between
            seg_end = t0
            add_gap(t0, nxt)
        else:
            seg_end = nxt
        a, b = max(t0, start), min(seg_end, end)
        if b <= a:
            continue
        for inst in row["instances"]:
            _integrate(out, inst, a, b, spans)
    out["total"] = out["split"]["training"] + out["split"]["idle"] + out["split"]["stopped"]
    return out


def _integrate(out: dict, inst: dict, a: float, b: float, spans: list[dict]) -> None:
    iid = str(inst.get("id"))
    rate = _num(inst.get("per_hour")) or 0.0
    billing = bool(inst.get("billing"))
    mine = [s for s in spans if s["instance"] == iid and s["end"] > a and s["start"] < b]
    cuts = {a, b}
    for s in mine:
        cuts.update(t for t in (s["start"], s["end"]) if a < t < b)
    t = _next_midnight(a)
    while t < b:
        cuts.add(t)
        t = _next_midnight(t)
    pts = sorted(cuts)
    node = out["by_instance"].setdefault(iid, {**_empty_part(), "id": inst.get("id"), "label": "", "gpu": "",
                                               "hours": 0.0, "idle_hours": 0.0, "stopped_hours": 0.0})
    node["label"] = str(inst.get("label") or node["label"])
    node["gpu"] = str(inst.get("gpu") or node["gpu"])
    for x, y in zip(pts, pts[1:]):
        hours = (y - x) / 3600.0
        cost = rate * hours
        mid = (x + y) / 2
        active = [s for s in mine if s["start"] <= mid < s["end"]]
        if not billing:
            kind = "stopped"
        elif active:
            kind = "training"
        else:
            kind = "idle"
        day = out["by_day"].setdefault(_day(mid), _empty_part())
        for part in (day, node):
            part[kind] += cost
            part["total"] += cost
        out["split"][kind] += cost
        node["hours"] += hours
        if kind == "idle":
            out["idle_hours"] += hours
            node["idle_hours"] += hours
        elif kind == "stopped":
            out["stopped_hours"] += hours
            node["stopped_hours"] += hours
        if kind == "training":
            for s in active:
                out["runs"][s["key"]] = out["runs"].get(s["key"], 0.0) + cost / len(active)


def credit_check(rows: list[dict], start: float, end: float) -> dict:
    """Approximate credit drop between consecutive samples, including traffic and unwatched time. A top-up
    between readings can hide charges. A rise between two samples is a top-up: it is counted in
    `topups` and not taken off the spend. An interval that crosses `start` or `end` counts by its share.
    Returns {spent, topups, spent_in_gaps, gaps[[from, to]], samples} (spent is None with fewer than two
    credit readings in range)."""
    # in the order they were read: rows written while the PC clock was ahead sort between later ones, and their old
    # credit would look like a top-up and a drop
    rows = sorted(rows, key=lambda r: r.get("n", 0))
    pts = [(r["t"], _num(r.get("credit"))) for r in rows if _num(r.get("credit")) is not None]
    spent = topups = in_gaps = 0.0
    gaps: list[list[float]] = []
    used = 0
    for (t0, c0), (t1, c1) in zip(pts, pts[1:]):
        if t1 < t0:  # the clock was set back in between: the change counts at the later read
            if start <= t1 <= end:
                used += 1
                spent += max(0.0, c0 - c1)
                topups += max(0.0, c1 - c0)
            continue
        a, b = max(t0, start), min(t1, end)
        if b <= a or t1 <= t0:
            continue
        used += 1
        share = (b - a) / (t1 - t0)
        drop = c0 - c1
        if drop < 0:
            topups += -drop * share
            continue
        spent += drop * share
        if t1 - t0 > MAX_GAP:
            in_gaps += drop * share
            gaps.append([a, b])
    return {"spent": spent if used else None, "topups": topups, "spent_in_gaps": in_gaps, "gaps": gaps,
            "samples": used}


# ---------------------------------------------------------------- billed charges (vast.ai, read-only)

_KIND_WORDS = (("storage", ("storage", "disk", "volume")),
               ("bandwidth", ("bandwidth", "transfer", "internet", "traffic", "egress", "ingress", "download",
                              "upload", "inet")),
               ("gpu", ("gpu", "instance", "compute", "rent", "machine")))
_SKIP_TYPES = ("payment", "credit", "deposit", "refund", "transfer_in", "stripe", "bitpay", "coinbase")
_TIME_KEYS = ("timestamp", "time", "day", "when", "start", "date", "created_at", "end")
_AMOUNT_KEYS = ("amount", "total", "cost", "charge", "price")
_ID_KEYS = ("instance_id", "contract_id", "instance", "contract")


def _epoch(v) -> float | None:
    n = _num(v)
    if n is not None:
        if n <= 0:
            return None
        return n / 1000.0 if n > 1e11 else n
    if isinstance(v, str) and v.strip():
        text = v.strip().replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(text).timestamp()
        except ValueError:
            return None
    return None


def _dig(row: dict, keys) -> object:
    for k in keys:
        if row.get(k) not in (None, ""):
            return row[k]
    for holder in ("metadata", "extra", "meta"):
        sub = row.get(holder)
        if isinstance(sub, dict):
            for k in keys:
                if sub.get(k) not in (None, ""):
                    return sub[k]
    return None


def normalise_charge(row) -> dict | None:
    """One vast.ai billing row as {time, amount, kind (gpu|storage|bandwidth|other), instance (int or None),
    description, type}. Payments and credits are not charges (None). The field names are read tolerantly: the
    endpoint's rows carry a type, a description, an amount, a time and, for an instance's charges, its id."""
    if not isinstance(row, dict):
        return None
    rtype = str(row.get("type") or row.get("charge_type") or row.get("service") or "").strip()
    if rtype.lower() in _SKIP_TYPES:
        return None
    amount = None
    for k in _AMOUNT_KEYS:
        amount = _num(row.get(k))
        if amount is not None:
            break
    if amount is None:
        return None
    when = None
    for k in _TIME_KEYS:
        when = _epoch(row.get(k))
        if when is not None:
            break
    desc = str(row.get("description") or row.get("desc") or row.get("name") or "").strip()[:200]
    text = f"{rtype} {desc}".lower()
    kind = "other"
    for name, words in _KIND_WORDS:
        if any(w in text for w in words):
            kind = name
            break
    inst = None
    raw_id = _dig(row, _ID_KEYS)
    n = _num(raw_id)
    if n is not None and n > 0:
        inst = int(n)
    else:
        m = re.search(r"(?:instance|contract|#)\s*#?(\d{4,})", desc, re.I)
        if m:
            inst = int(m.group(1))
    return {"time": when, "amount": abs(amount), "kind": kind, "instance": inst, "description": desc, "type": rtype}


def charge_rows(data) -> list:
    """The raw rows of the billing answer: its "invoices" (and "results") list, plus the "current" charges."""
    rows: list = []
    if isinstance(data, list):
        return list(data)
    if not isinstance(data, dict):
        return rows
    for key in ("invoices", "results", "charges"):
        if isinstance(data.get(key), list):
            rows.extend(data[key])
    cur = data.get("current")
    if isinstance(cur, list):
        rows.extend(cur)
    elif isinstance(cur, dict):
        for key in ("charges", "items", "results"):
            if isinstance(cur.get(key), list):
                rows.extend(cur[key])
    return rows


def fetch_charges(api, start: float, end: float) -> list[dict]:
    """vast.ai's billed charges between two times, one read-only GET of /api/v0/users/me/invoices/ (the call the
    vastai tool's "show invoices" makes: owner, sdate, edate, inc_charges). `api` is the market's Api. Raises what
    the Api raises (MarketError, with the key already scrubbed)."""
    path = f"/api/v0/users/me/invoices/?owner=me&sdate={int(start)}&edate={int(end)}&inc_charges=true"
    data = api.get(path)
    out = []
    for raw in charge_rows(data):
        c = normalise_charge(raw)
        if c is not None:
            out.append(c)
    return out


def charges_cached(api, start: float, end: float, home: Path | None = None, now: float | None = None,
                   force: bool = False) -> dict:
    """{charges: list or None, error, fetched, stale}. Cached in charges_cache.json for 15 minutes (the cache also
    has to reach back to `start`). A failed fetch gives the last cache as stale, or no charges, with a sentence."""
    with _FETCH_LOCK:  # MT: concurrent refreshes wait for one fetch and then read its cache
        return _charges_cached(api, start, end, home, now, force)


def _charges_cached(api, start: float, end: float, home: Path | None, now: float | None, force: bool) -> dict:
    home = Path(home) if home else default_home()
    now = time.time() if now is None else now
    path = home / CACHE_FILE
    cache = None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("charges"), list):
            cache = data
    except (OSError, ValueError):
        pass
    age = now - (_num(cache.get("fetched")) or 0) if cache else None
    fresh_for = FORCE_MIN_SECONDS if force else CACHE_SECONDS  # MT: a forced refresh still waits a minute
    if (cache and age is not None and 0 <= age < fresh_for
            and (_num(cache.get("start")) or 0) <= start + DAY / 2):
        return {"charges": cache["charges"], "error": "", "fetched": cache["fetched"], "stale": False}
    try:
        charges = fetch_charges(api, start, end)
    except Exception as e:  # noqa: BLE001  (a sentence for the screen; the Api's texts carry no key)
        text = getattr(e, "message", None) or "vast.ai did not give the billing history."
        if cache:
            return {"charges": cache["charges"], "error": str(text), "fetched": cache.get("fetched"), "stale": True}
        return {"charges": None, "error": str(text), "fetched": None, "stale": False}
    payload = {"fetched": now, "start": start, "charges": charges}
    with contextlib.suppress(OSError):
        home.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, path)
    return {"charges": charges, "error": "", "fetched": now, "stale": False}


def billed(charges: list[dict] | None, start: float, end: float) -> dict | None:
    """Billed charges in [start, end): {total, by_kind, by_instance{id: amount}, by_day}. None without charges."""
    if charges is None:
        return None
    out = {"total": 0.0, "by_kind": {}, "by_instance": {}, "by_day": {}}
    for c in charges:
        t = c.get("time")
        if t is None or not (start <= t < end):
            continue
        amt = c["amount"]
        out["total"] += amt
        out["by_kind"][c["kind"]] = out["by_kind"].get(c["kind"], 0.0) + amt
        out["by_day"][_day(t)] = out["by_day"].get(_day(t), 0.0) + amt
        if c.get("instance") is not None:
            key = str(c["instance"])
            out["by_instance"][key] = out["by_instance"].get(key, 0.0) + amt
    return out


# ---------------------------------------------------------------- settings and alerts


def clean_settings(raw) -> dict:
    out = dict(DEFAULT_SETTINGS)
    if isinstance(raw, dict):
        for key in out:
            n = _num(raw.get(key))
            out[key] = max(0.0, n) if n is not None else 0.0
    return out


def load_settings(path) -> dict:
    """MT: the settings file holds just the two numbers; a missing or damaged file gives the defaults."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dict(DEFAULT_SETTINGS)
    return clean_settings(raw)


def save_settings(path, settings: dict) -> dict:
    """MT: write the two numbers to their own file (a temp file, then a rename, so a crash cannot leave half a file)."""
    clean = clean_settings(settings)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(clean), encoding="utf-8")
    os.replace(tmp, path)
    return clean


def budget_event(spent: float, budget: float) -> dict:
    return {"kind": "budget", "source": "local", "scope": "account", "spent": round(spent, 2),
            "limit": round(budget, 2)}  # MT: scope: the whole vast.ai account


def low_event(hours_left: float, limit: float) -> dict:
    return {"kind": "credit_low", "source": "local", "scope": "account", "hours_left": round(hours_left, 1),
            "limit": limit}  # MT: the credit is the whole account's


class Ledger:
    """The ledger of the state home: sampling, spend, alerts. `settings_file` is ledger_settings.json (default: in
    the home); `notify` is a callable taking an event dict, or None."""

    def __init__(self, home: Path | None = None, settings_file=None, notify=None, now=time.time):
        self.home = Path(home) if home else default_home()
        self.path = self.home / LEDGER_FILE
        self.settings_file = Path(settings_file) if settings_file else self.home / SETTINGS_FILE  # MT
        self.notify = notify
        self.now = now
        self._lock = threading.Lock()

    def settings(self) -> dict:
        return load_settings(self.settings_file)

    def rows(self, since: float | None = None) -> list[dict]:
        return read_rows(self.path, since)

    def spend(self, start: float, end: float, runs: list[dict] | None = None) -> dict:
        return spend(self.rows(start - DAY), start, end, run_spans(runs, end))

    def record(self, account: dict | None) -> None:
        """Sample the account and check the alerts. Never raises: a ledger failure must not touch the account watch."""
        if not account:
            return
        try:
            now = self.now()
            sample(account, now, self.path)
            self.check_alerts(account, now)
        except Exception as e:  # noqa: BLE001
            print(f"[ledger] {type(e).__name__}", flush=True)

    def today_spend(self, now: float) -> float:
        start = day_start(now)
        return spend(self.rows(start - DAY), start, now)["total"]

    def check_alerts(self, account: dict, now: float) -> list[dict]:
        """Post `budget` once a day when today's estimated spend passes the daily budget, and `credit_low` once
        each time the hours the credit lasts drop under the set number (it arms again when they rise over it).
        Returns the events posted."""
        settings = self.settings()
        events: list[dict] = []
        with self._lock, QueueLock(self.home / "ledger_alerts.lock"):
            state_path = self.home / ALERT_FILE
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                state = {}
            if not isinstance(state, dict):
                state = {}
            before = json.dumps(state, sort_keys=True)
            budget = settings["daily_budget"]
            if budget > 0:
                today = _day(now)
                if state.get("budget_day") != today:
                    spent = self.today_spend(now)
                    if spent > budget:
                        state["budget_day"] = today
                        events.append(budget_event(spent, budget))
            limit = settings["low_hours"]
            hours = _num((account or {}).get("hours_left"))
            if limit > 0 and hours is not None and hours < limit:
                if not state.get("low_fired"):
                    state["low_fired"] = True
                    events.append(low_event(hours, limit))
            elif state.get("low_fired") and (limit <= 0 or hours is None or hours >= limit):
                state["low_fired"] = False
            if json.dumps(state, sort_keys=True) != before:
                try:
                    self.home.mkdir(parents=True, exist_ok=True)
                    state_path.write_text(json.dumps(state), encoding="utf-8")
                except OSError:
                    return []
        for event in events:
            if self.notify:
                try:
                    self.notify(event)
                except Exception:  # noqa: BLE001
                    pass
        return events


# ---------------------------------------------------------------- the panel's numbers and sentences


def money(x) -> str:
    n = _num(x)
    return "-" if n is None else f"${n:,.2f}"


def hours_words(h: float) -> str:
    if h < 1:
        return f"{max(1, round(h * 60))} min"
    return f"{h:.1f} h"


def period_rows(rows: list[dict], runs: list[dict], charges: list[dict] | None, now: float) -> list[dict]:
    """Today, the last 7 days and the last 30 days: {name, days, estimated, billed (None without charges),
    spend (the spend() result)}."""
    spans = run_spans(runs, now)
    out = []
    for name, days in (("Today", 0), ("Last 7 days", 6), ("Last 30 days", 29)):
        start = day_start(now, days)
        s = spend(rows, start, now, spans)
        b = billed(charges, start, now)
        out.append({"name": name, "days": days, "estimated": s["total"], "billed": None if b is None else b["total"],
                    "spend": s, "billed_detail": b})
    return out


def scope_of(rows: list[dict], instances: list[dict] | None = None, fleet: dict | None = None) -> dict:
    """MT: which instances are this app's. {"ours": set of ids (text), "shared": set of ids}.
    An instance is ours when any ledger row or the current snapshot marks it `ours`, or it is in this app's Fleet
    (`fleet` maps an id to its Fleet record). It is shared when it is ours and RulZ AI Trainer's marks are on it too
    (a row or the snapshot says `rt`/`is_rt`, or the Fleet record says `rt`)."""
    ours: set[str] = set()
    rt: set[str] = set()
    for source in list(rows or []) + [{"instances": instances or []}]:
        for i in source.get("instances") or []:
            if not isinstance(i, dict) or i.get("id") is None:
                continue
            if i.get("ours"):
                ours.add(str(i["id"]))
            if i.get("rt") or i.get("is_rt"):
                rt.add(str(i["id"]))
    for iid, rec in (fleet or {}).items():
        ours.add(str(iid))
        if isinstance(rec, dict) and rec.get("rt"):
            rt.add(str(iid))
    return {"ours": ours, "shared": ours & rt}


def panel_data(rows: list[dict], runs: list[dict], charges: dict | None, now: float,
               instances: list[dict] | None = None, fleet: dict | None = None) -> dict:
    """Everything the Spend panel shows, from plain data. `charges` is the charges_cached() result.
    MT: the period totals, the credit check and the billed total are the whole account's; `instances` (per-instance
    table) and `runs` list only this app's rentals (see scope_of), each shared one marked once."""
    scope = scope_of(rows, instances, fleet)
    ch = (charges or {}).get("charges") if charges else None
    periods = period_rows(rows, runs, ch, now)
    month_start = day_start(now, 29)
    week_start = day_start(now, 6)
    week = next(p for p in periods if p["days"] == 6)
    month = next(p for p in periods if p["days"] == 29)
    names = {str(i.get("id")): i for i in instances or []}
    per_instance = []
    for iid, part in week["spend"]["by_instance"].items():
        b = (week["billed_detail"] or {}).get("by_instance", {}).get(iid)
        label = part["label"] or (names.get(iid) or {}).get("label") or ""
        if iid not in scope["ours"]:  # MT: another tool's instance on the same account
            continue
        per_instance.append({"id": part["id"], "label": label, "gpu": part["gpu"], "estimated": part["total"],
                             "billed": b, "idle": part["idle"], "stopped": part["stopped"],
                             "training": part["training"], "idle_hours": part["idle_hours"],
                             "shared": iid in scope["shared"]})
    # instances vast.ai billed this week that the ledger never sampled (destroyed before the ledger existed, or while
    # the page was closed): billed only, nothing estimated
    sampled = {str(r["id"]) for r in per_instance}
    for iid, amount in ((week["billed_detail"] or {}).get("by_instance") or {}).items():
        if iid in sampled or iid not in scope["ours"]:  # MT: only this app's instances
            continue
        inst = names.get(iid) or {}
        per_instance.append({"id": iid, "label": inst.get("label") or "", "gpu": inst.get("gpu_name") or "",
                             "estimated": None, "billed": amount, "idle": None, "stopped": None,
                             "training": None, "idle_hours": None, "shared": iid in scope["shared"]})
    per_instance.sort(key=lambda r: (r["billed"] if r["billed"] is not None else -1.0, r["estimated"] or 0.0),
                      reverse=True)
    spans = run_spans(runs, now)  # MT: the runs are this app's Fleet records
    month_spend = month["spend"]
    per_run = []
    for sp in spans:
        cost = month_spend["runs"].get(sp["key"])
        if cost:
            per_run.append({"key": sp["key"], "job": sp["job"], "instance": sp["instance"], "cost": cost,
                            "start": sp["start"]})
    per_run.sort(key=lambda r: r["start"], reverse=True)
    check = credit_check(rows, week_start, now)
    return {"periods": periods, "instances": per_instance, "runs": per_run[:30], "check": check,
            "week_start": week_start, "month_start": month_start, "billed": ch is not None,
            "charges_error": (charges or {}).get("error", "") if charges else "",
            "charges_stale": bool((charges or {}).get("stale")) if charges else False,
            "gap_hours": week["spend"]["gap_hours"], "gaps": week["spend"]["gaps"],
            "idle_hours": week["spend"]["idle_hours"], "idle_cost": week["spend"]["split"]["idle"],
            "stopped_cost": week["spend"]["split"]["stopped"], "samples": len(rows),
            "shared_note": any(r.get("shared") for r in per_instance)}


def sentences(data: dict) -> list[str]:
    """The panel's plain lines. MT: the totals say they are the whole account's."""
    out = []
    if not data["samples"]:
        return ["Nothing is recorded yet. The ledger fills in while this page is open: it looks at your account once "
                "a minute and writes a line when something changes."]
    if data["idle_hours"] > 0.05:
        out.append(f"Whole account: {hours_words(data['idle_hours'])} idle this week cost {money(data['idle_cost'])}: "
                   "an instance was running with no run on it.")
    if data["stopped_cost"] > 0.005:
        out.append(f"Whole account: disks of stopped instances cost {money(data['stopped_cost'])} this week.")
    chk = data["check"]
    if chk["spent"] is not None:
        week = next(p for p in data["periods"] if p["days"] == 6)
        line = (f"Your account's credit fell by about {money(chk['spent'])} this week "
                f"(traffic included; a top-up between two readings can hide charges). "
                f"The sampled estimate is {money(week['estimated'])}.")
        if chk["topups"] > 0.005:
            line += f" A top-up of {money(chk['topups'])} was left out."
        out.append(line)
    if data["gap_hours"] > 0.05:
        out.append(f"{hours_words(data['gap_hours'])} this week were not watched (this page was closed). "
                   "The estimate leaves them out; the approximate credit drop and billed charges can include them.")
    out.append("The periods, the credit and the billed amounts are for your whole vast.ai account, not only this app.")
    if data["billed"]:
        out.append("Billed amounts are vast.ai's own charges, up to 15 minutes old; the newest hours may not be "
                   "billed yet." + (" vast.ai did not answer just now, so these are the last ones read."
                                    if data["charges_stale"] else ""))
    else:
        out.append("Billed charges are not available" + (f" ({data['charges_error']})" if data["charges_error"] else "")
                   + ", so the figures are estimates from the hourly price.")
    if data.get("shared_note"):
        out.append(f"An instance marked shared with {music_identity.RT_APP} is used by both apps; its cost is shown "
                   "once, in full.")
    return out


def instance_name(row: dict) -> str:
    """MT: an instance's name in the table; a shared one says so."""
    name = f"#{row['id']} {row.get('label') or ''}".strip()
    return f"{name} (shared with {music_identity.RT_APP})" if row.get("shared") else name
