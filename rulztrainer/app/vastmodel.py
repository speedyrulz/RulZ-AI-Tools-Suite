"""Phase 6, slice S2 (money and instances): the plain functions behind rulztrainer/app/vastroutes.py.

Nothing here calls vast.ai, ssh or a GPU: it shapes what the services (rulz_market.Market, vastui.AccountWatch,
rulz_fleet.Fleet, rulz_send.SendManager, the Test LoRAs tester) already hold into the answers of the new UI, and works
out which offers fit the run being set up from the Guide's memory table (guide.block_swap_fit). The services keep every
rule that bills or deletes; this module only reads.

Every text that may hold something from vast.ai or an instance goes through safe_text() before it reaches an answer:
vast.ai's errors can carry request addresses with the API key in them."""
from __future__ import annotations

import math
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # apps/RulzTrainer
VAST_DIR = ROOT / "scripts" / "vast"
_IMPORT_LOCK = threading.Lock()

MODELS_GB = 60  # vastui.MODELS_GB: what the models take on a disk when the family's size is not known
ENCODERS_GB = 20  # text encoders and the VAE beside a transformer bigger than that (on top of its bf16 file)
SPARE_GB = 20  # vastui.SPARE_GB: room to work
VRAM_SCAN = (4.0, 200.0, 0.25)  # GB: the cards the smallest fitting size is looked for among
OFFER_FIELDS = ("id", "machine_id", "host_id", "gpu_name", "num_gpus", "dph_total", "storage_dph", "min_bid", "dlperf",
                "dlperf_per_dollar", "tflops", "tflops_per_dollar", "reliability", "inet_up", "inet_down",
                "inet_up_per_gb", "inet_down_per_gb", "cpu_name", "cpu_cores", "disk_bw", "disk_space", "cuda",
                "driver", "geolocation", "country", "verified", "datacenter", "static_ip", "duration_days", "type",
                "rentable", "favorite")
# the instance fields an answer may carry (parse_instance also has ssh_host, ssh_port and public_ip: never sent)
INSTANCE_FIELDS = ("id", "label", "status", "actual_status", "intended_status", "gpu_name", "num_gpus", "dph_total",
                   "storage_per_hour", "disk_gb", "billing", "per_hour", "started", "geolocation", "min_bid", "is_rulz",
                   "ours", "machine_id", "host_id")


def mk():
    """scripts/vast/rulz_market.py (imported once, the way rulztrainer.app.fleet imports rulz_fleet)."""
    with _IMPORT_LOCK:
        if str(VAST_DIR) not in sys.path:
            sys.path.insert(0, str(VAST_DIR))
        import rulz_market

        return rulz_market


# ---------------------------------------------------------------- texts

# a key-like string the hex rule misses: 32+ letters and digits with no separator, mixing upper case, lower case and
# digits (job names, run keys and labels have separators or one case, and stay readable)
_TOKEN = re.compile(r"(?<![A-Za-z0-9_-])(?=[A-Za-z0-9]*[0-9])(?=[A-Za-z0-9]*[a-z])(?=[A-Za-z0-9]*[A-Z])"
                    r"[A-Za-z0-9]{32,}(?![A-Za-z0-9_-])")


def safe_text(text, limit: int = 400) -> str:
    """A text for an answer: testroutes.redact (addresses, key=value secrets, long hex, paths, user@host) plus
    long mixed-case letter-and-digit strings (_TOKEN). "" for None."""
    from .testroutes import redact

    if text is None:
        return ""
    out = redact(str(text), limit * 2) or ""
    return _TOKEN.sub("[hidden]", out)[:limit]


def error_text(e: BaseException, fallback: str) -> str:
    """A service's own sentence (MarketError.message, rulz_fleet.Refused, SendError) made safe, else the fallback:
    never a traceback, an exception's repr or a library's text that could quote a request."""
    message = getattr(e, "message", None)
    if isinstance(message, str) and message.strip():
        return safe_text(message.strip()) or fallback
    if type(e).__name__ in ("Refused", "Unreachable", "SendError"):
        text = str(e).strip()
        return safe_text(text) if text else fallback
    return fallback


def num(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def money(v) -> float | None:
    n = num(v)
    return None if n is None else round(n, 4)


def lasts(credit, per_hour) -> float | None:
    c, p = num(credit), num(per_hour)
    if c is None or p is None or p <= 0:
        return None
    return round(max(0.0, c) / p, 2)


# ---------------------------------------------------------------- offers


def offer_view(o, disk: int) -> dict:
    """One offer for an answer: its own fields (allow-listed), video RAM in GB, the disk the price includes, and
    whether it has a Rent button (vastui.can_rent's rule)."""
    d = o.to_dict() if hasattr(o, "to_dict") else dict(o)
    out = {k: d.get(k) for k in OFFER_FIELDS}
    for k in ("gpu_name", "cpu_name", "geolocation", "country", "driver"):
        out[k] = safe_text(out.get(k) or "", 80)
    out["gpu_ram_gb"] = round((num(d.get("gpu_ram_mb")) or 0) / 1024, 1)
    out["gpu_total_ram_gb"] = round((num(d.get("gpu_total_ram_mb")) or 0) / 1024, 1)
    out["cpu_ram_gb"] = round((num(d.get("cpu_ram_mb")) or 0) / 1024, 1) if num(d.get("cpu_ram_mb")) else None
    out["disk_gb"] = int(disk)
    if d.get("type") == "reserved":
        out["can_rent"], out["why_not"] = False, "Reserved: rent it on vast.ai"
    elif d.get("rentable") is False:
        out["can_rent"], out["why_not"] = False, "Not available now"
    else:
        out["can_rent"], out["why_not"] = True, ""
    return out


def offer_price(o, bid=None) -> float | None:
    """vastui.offer_price: the asking price with the disk, or the bid plus the disk for an interruptible offer."""
    if getattr(o, "type", "ask") == "bid":
        b = num(bid)
        return None if b is None or b <= 0 else b + (num(getattr(o, "storage_dph", None)) or 0.0)
    return num(getattr(o, "dph_total", None))


def mark_margin(offers: list, picked) -> None:
    """The 15% rule (rulz_market.pick_offer), marked on the views: `recommended` on the offer an automatic pick takes,
    `within_margin` on each favorite at most 15% dearer than the cheapest of the list (None for the others)."""
    margin = mk().FAVORITE_PRICE_MARGIN
    prices = [v["dph_total"] for v in offers if num(v.get("dph_total")) is not None]
    cheapest = min(prices) if prices else None
    for v in offers:
        v["recommended"] = picked is not None and v["id"] == picked
        if v.get("favorite") and cheapest is not None and num(v.get("dph_total")) is not None:
            v["within_margin"] = v["dph_total"] <= cheapest * (1 + margin) + 1e-9
        else:
            v["within_margin"] = None


# ---------------------------------------------------------------- what the run being set up needs


def unknown_reason(cfg) -> str:
    """Why the memory a run needs is not worked out (estimates.vram_line's unknown cases), else ""."""
    from . import guide as G

    if getattr(cfg, "finetune", False):
        return "Not estimated for a full fine-tune."
    if getattr(cfg, "multi_gpu", "off") != "off":
        return "Not estimated for more than one GPU."
    if getattr(cfg, "race", None):
        return "Not estimated for a race."
    fam = cfg.arch_name()
    if fam == "sdxl" or G.is_wan22_14b_arch(fam) or fam in G.H3_PLAN_FAMILIES:
        return "Not estimated for this model: its memory plan is not the one block swap table this estimate reads."
    return ""


def needs_of(cfg) -> dict:
    """What the draft's run needs of a rented machine, from the Guide's memory table (the model's weights plus a flat
    step allowance; guide.block_swap_fit, the one estimates.vram_line reads when no measured run is comparable):

    {"family", "block_swap", "quant", "vram_gb": the smallest card (GB, as torch counts it) on which the table puts the
    run in memory with the draft's own block swap, or None, "unknown": why the memory is not worked out ("" when it is),
    "disk_gb": the container size the run needs (vastui's rule: the models, 60 GB unless the family's bf16 transformer
    file and its encoders are bigger, plus 20 GB to work), "basis": what this rests on}."""
    from . import guide as G

    fam = cfg.arch_name()
    swap = int(getattr(cfg, "block_swap", 0) or 0)
    quant = getattr(cfg, "transformer_quant", "auto")
    try:
        bf16 = float(G.model_gb_row(cfg).get("bf16") or 0.0)
    except Exception:  # noqa: BLE001  (a family without a row: the default size)
        bf16 = 0.0
    models = max(float(MODELS_GB), bf16 + ENCODERS_GB)
    disk = int(math.ceil(models + SPARE_GB))
    out = {"family": fam, "block_swap": swap, "quant": quant, "vram_gb": None, "unknown": unknown_reason(cfg),
           "disk_gb": disk,
           "basis": (f"Disk: about {models:.0f} GB of models plus {SPARE_GB} GB to work (what is uploaded comes on top; "
                     "the send preview counts it). ")}
    if out["unknown"]:
        out["basis"] += "Video memory: " + out["unknown"]
        return out
    extra = G.adapter_extra_gb(cfg)  # once: its first count builds a model on the meta device
    lo, hi, step = VRAM_SCAN
    v = lo
    while v <= hi + 1e-9:
        n, _saved, tight = G.block_swap_fit(cfg, v, quant, extra)
        if n <= swap and not tight:
            out["vram_gb"] = round(v, 2)
            break
        v += step
    if out["vram_gb"] is None:
        out["unknown"] = (f"No single card up to {hi:.0f} GB holds this run with {swap} block"
                          f"{'s' if swap != 1 else ''} swapped in the Guide's table.")
    out["basis"] += ("Video memory: the Guide's memory table (the model's weights plus a flat allowance for a step, with "
                     f"the draft's block swap of {swap}); it does not see the resolution or the batch size.")
    out["extra_gb"] = extra
    return out


def fit_of(cfg, needs: dict, o) -> dict:
    """{"level": "ok" | "no" | "unknown", "text"} for one offer's card (its video RAM per GPU as torch counts it)."""
    from . import guide as G

    if needs.get("unknown"):
        return {"level": "unknown", "text": needs["unknown"]}
    card = (num(getattr(o, "gpu_ram_mb", None)) or 0) / 1024
    if card <= 0:
        return {"level": "unknown", "text": "The offer does not say how much video memory its card has."}
    n, _saved, tight = G.block_swap_fit(cfg, card, needs["quant"], needs.get("extra_gb"))
    swap = needs["block_swap"]
    if n <= swap and not tight:
        return {"level": "ok", "text": f"Fits {card:.0f} GB" + (f" with {swap} blocks swapped" if swap else "")
                + " (the Guide's table)."}
    if tight:
        return {"level": "no", "text": f"Does not fit {card:.0f} GB even with the most blocks swapped."}
    return {"level": "no", "text": f"Needs about {n} blocks swapped on {card:.0f} GB ({swap} set)."}


def fit_filters(filters: dict, needs: dict) -> dict:
    """The saved search filters with the run's needs laid over them: at least the run's disk, one GPU (the estimate is
    for one card), and RAM per GPU from the whole GB under the smallest fitting card in place of the saved minimum
    (each offer is checked exactly after the search; an upper bound the user set is kept while it is above that)."""
    out = dict(filters)
    out["disk"] = max(int(num(out.get("disk")) or 0), int(needs["disk_gb"]))
    if not needs.get("unknown") and needs.get("vram_gb"):
        _lo, hi = (list(out.get("gpu_ram") or [None, None]) + [None, None])[:2]
        want = float(math.floor(needs["vram_gb"]))
        out["gpu_ram"] = [want or None, hi if num(hi) is not None and num(hi) >= want else None]
        out["num_gpus"] = "1"
    return out


# ---------------------------------------------------------------- instances


def instance_row(row: dict) -> dict:
    """An account instance (rulz_market.parse_instance + `ours`), allow-listed and made safe."""
    out = {k: row.get(k) for k in INSTANCE_FIELDS}
    for k in ("label", "status", "actual_status", "intended_status", "gpu_name", "geolocation"):
        out[k] = safe_text(out.get(k) or "", 120)
    for k in ("dph_total", "storage_per_hour", "per_hour", "min_bid"):
        out[k] = money(out.get(k))
    out["billing"], out["ours"], out["is_rulz"] = bool(row.get("billing")), bool(row.get("ours")), bool(row.get("is_rulz"))
    status = (row.get("actual_status") or "").lower()
    out["up"] = bool(row.get("billing"))
    out["stopped"] = status in ("exited", "stopped", "offline", "inactive") and \
        (row.get("intended_status") or "") != "running"
    return out


def fleet_line(line: dict | None) -> dict | None:
    """The Fleet's overview of an instance (rulz_fleet.Fleet.overview()["instances"][n]): state, the current run and
    the RulZ AI Trainer it runs. None when the instance is not in the Fleet."""
    if not isinstance(line, dict):
        return None
    job = line.get("job") if isinstance(line.get("job"), dict) else None
    trainer = line.get("trainer") if isinstance(line.get("trainer"), dict) else {}
    newer = line.get("newer") if isinstance(line.get("newer"), dict) else None
    update = line.get("update") if isinstance(line.get("update"), dict) else None
    held = line.get("queue_stopped") if isinstance(line.get("queue_stopped"), dict) else None
    return {"state": safe_text(line.get("state") or "", 40), "accept": bool(line.get("accept", True)),
            "error": safe_text(line.get("error"), 300) or None, "age": num(line.get("age")),
            "queue_stopped": None if held is None else {"job": safe_text(held.get("job") or "", 160),
                                                        "error": safe_text(held.get("error"), 600)},
            "run": None if job is None else {
                "job": safe_text(job.get("job") or "", 160), "stage": safe_text(job.get("stage") or "", 60) or None,
                "step": num(job.get("step")), "total": num(job.get("total")), "running": bool(job.get("running")),
                "eta": num(job.get("eta"))},
            "trainer": {"version": safe_text(trainer.get("version") or "", 40) or None,
                        "commit": safe_text(trainer.get("commit") or "", 20) or None},
            "newer": None if newer is None else {"version": safe_text(newer.get("version") or "", 40) or None,
                                                 "behind": num(newer.get("behind"))},
            "updating": line.get("state") == "updating",
            "update": None if update is None else {k: safe_text(update.get(k), 200) if isinstance(update.get(k), str)
                                                   else num(update.get(k)) for k in ("state", "started", "ended",
                                                                                      "error", "to") if k in update
                                                   and not isinstance(update.get(k), (dict, list))},
            "disk_free_gb": num(line.get("disk_free_gb")), "disk_total_gb": num(line.get("disk_total_gb"))}


def machine_mark(mid, ignored: set, favorites: set) -> str:
    if not mid:
        return ""
    return "ignored" if mid in ignored else "favorite" if mid in favorites else ""


# ---------------------------------------------------------------- what a destroy would lose


ENDED = ("done", "stopped", "failed", "lost")


SNAPSHOT_FRESH = 300.0  # seconds: how old the Fleet's last look at an instance may be to count as the instance's answer


def instance_tests(iid: int, fleet) -> int | None:
    """LoRA tests running on the instance by its own word: `tests_running` of the Fleet's last snapshot of it (the
    agent's count, read by the Fleet's ticker; no new ssh), when that look worked and is at most SNAPSHOT_FRESH old.
    None when there is no such answer."""
    if fleet is None or not hasattr(fleet, "snapshots"):
        return None
    try:
        snap = (fleet.snapshots() or {}).get(str(iid)) or {}
        now = fleet.now() if callable(getattr(fleet, "now", None)) else time.time()
    except Exception:  # noqa: BLE001
        return None
    count, polled = snap.get("tests_running"), num(snap.get("polled"))
    if not snap.get("ok") or isinstance(count, bool) or not isinstance(count, int) or count < 0 or polled is None \
            or abs(now - polled) > SNAPSHOT_FRESH:
        return None
    return count


def destroy_findings(iid: int, row: dict, fleet, manager, tester) -> tuple[list[dict], list[dict]]:
    """(refusals, warnings) for destroying instance `iid` (`row`: the account's fresh read of it). Refused: a send
    under way to it, a LoRA test running on it (this PC's tester, or the instance's own count). Warned (each must be
    acknowledged): a run going there, runs whose files are not downloaded, an instance this app did not rent, and
    every check that could not be made (a check that failed is never read as clear): the tester here only knows this
    PC's tests, so unless the instance itself said none is running, `tests_on_instance_unchecked` is warned too."""
    refusals: list[dict] = []
    warnings: list[dict] = []
    if manager is None:
        warnings.append({"code": "sends_unchecked", "text": "The sends could not be checked (the send manager is not "
                                                            "available): a send to it may be under way."})
    else:
        try:
            sends = [s for s in manager.sends(active=True) if s.get("instance") == iid]
        except Exception:  # noqa: BLE001
            sends = None
        if sends is None:
            warnings.append({"code": "sends_unchecked", "text": "The sends could not be read: a send to it may be "
                                                                "under way."})
        elif sends:
            refusals.append({"code": "active_send", "text": f"A send ({safe_text(sends[0].get('job') or '', 120)}) "
                                                            "is using this instance: cancel the send first."})
    if tester is None:
        warnings.append({"code": "tests_unchecked", "text": "LoRA tests could not be checked here: one may be running "
                                                            "on it."})
    else:
        try:
            active = set(getattr(tester, "active_states", ()) or ())
            tests = [t for t in tester.list_tests() if str(t.get("instance")) == str(iid) and t.get("state") in active]
        except Exception:  # noqa: BLE001
            tests = None
        if tests is None:
            warnings.append({"code": "tests_unchecked", "text": "The LoRA tests could not be read: one may be running "
                                                                "on it."})
        elif tests:
            refusals.append({"code": "test_running", "text": f"LoRA test {safe_text(tests[0].get('name') or tests[0].get('id') or '', 120)}"
                                                             " is running on this instance: stop it first."})
    there = instance_tests(iid, fleet)
    if there is None:
        warnings.append({"code": "tests_on_instance_unchecked", "text": "Could not check for LoRA tests running on "
                                                                        "the instance (started from another PC or "
                                                                        "the instance itself): one may be running."})
    elif there > 0 and not any(r["code"] == "test_running" for r in refusals):
        refusals.append({"code": "test_running", "text": f"The instance says {there} LoRA test"
                                                         f"{'s are' if there != 1 else ' is'} running on it: stop "
                                                         "them first."})
    if fleet is None:
        warnings.append({"code": "fleet_unchecked", "text": "The Fleet's runs could not be checked: a run or files "
                                                            "not yet downloaded may be on it."})
    else:
        try:
            recs = fleet.runs(instance=str(iid))
        except Exception:  # noqa: BLE001
            recs = None
        if recs is None:
            warnings.append({"code": "fleet_unchecked", "text": "The Fleet's runs could not be read: a run or files "
                                                                "not yet downloaded may be on it."})
        else:
            running = [r for r in recs if r.get("state") == "running"]
            if running:
                warnings.append({"code": "running_run", "text": f"{safe_text(running[0].get('job') or 'A run', 160)} "
                                                                "is running on it: destroying ends it at once, "
                                                                "without a final save."})
            try:
                settings = fleet.read()["settings"] if hasattr(fleet, "drive_open") else None
                drive = [r for r in recs if settings and fleet.drive_open(r, settings)]
                only = {r.get("key") for r in recs if settings and fleet.drive_only(r, settings)}
                going = bool(settings and fleet.drive_going(iid))
            except Exception:  # noqa: BLE001
                drive, only, going = [], set(), False
                warnings.append({"code": "drive_unchecked", "text": "Could not check whether files on it are still to "
                                                                    "be saved to Google Drive."})
            if drive or going:
                names = ", ".join(safe_text(r.get("job") or r.get("key") or "", 80) for r in drive[:5])
                warnings.append({"code": "not_on_drive", "text": "Files on it are not all saved to Google Drive yet"
                                 f"{f' ({names}' + (', ...' if len(drive) > 5 else '') + ')' if names else ''}: they are "
                                 "deleted with its disk."})
            waiting = [r for r in recs if r.get("final_pull") or
                       (r.get("state") in ENDED and not r.get("pulled_final") and r.get("key") not in only)]
            if waiting:
                names = ", ".join(safe_text(r.get("job") or r.get("key") or "", 80) for r in waiting[:5])
                warnings.append({"code": "not_downloaded", "text": f"Files of {len(waiting)} run"
                                 f"{'s' if len(waiting) != 1 else ''} on it are not downloaded yet ({names}"
                                 f"{', ...' if len(waiting) > 5 else ''}): they are deleted with its disk."})
    if not row.get("ours"):
        warnings.append({"code": "not_ours", "text": "This instance was not rented by this app."})
    return refusals, warnings
