"""The WebUI's vast.ai parts (rulzmusic/webui/vastui.py, rent_page.py and hooks in frame.py, app.py, train_page.py,
wizard_page.py, monitor_page.py, compare_page.py, state.py): the credit chip, filter counts, offer rows, send dialog
readiness, Stable Audio 3 licence gate, install-on-running-instance (amendment 5), remote runs on the Monitor and
Compare page (amendment 8), path safety with jobs.safe_relative, account watch and sends loop, all with fakes.
Nothing here touches the network, spends money or uses a GPU."""
from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
VAST_SCRIPTS = REPO / "scripts" / "vast"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(VAST_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(VAST_SCRIPTS))

pytest.importorskip("nicegui")
pytest.importorskip("psutil")

import music_identity as mi  # noqa: E402
from rulzmusic.webui import app as webapp  # noqa: E402
from rulzmusic.webui import audio, compare_page, frame, jobs, license_dialog, monitor_page, rent_page, state, train_page, votes, wizard_page  # noqa: E402
from rulzmusic.webui import vastui as v  # noqa: E402


# ---------------------------------------------------------------- stand-in rulz_market when scripts/vast/rulz_market.py is not yet present

def _load_or_fake_market():
    try:
        import rulz_market as real_mk

        return real_mk
    except Exception:  # noqa: BLE001
        pass

    class MarketError(Exception):
        def __init__(self, message: str, kind: str = "api", definite: bool = False, data: dict | None = None):
            super().__init__(message)
            self.message = message
            self.kind = kind
            self.definite = definite
            self.data = data or {}

    @dataclass
    class Filter:
        key: str
        group: str
        label: str
        kind: str
        default: object = None
        lo: float | None = None
        hi: float | None = None
        step: float | None = None
        unit: str = ""
        options: tuple = ()
        hint: str = ""

    @dataclass
    class Offer:
        id: int = 1
        machine_id: int | None = None
        host_id: int | None = None
        gpu_name: str = "RTX 4090"
        num_gpus: int = 1
        gpu_ram_mb: float | None = 24564
        gpu_total_ram_mb: float | None = 24564
        dph_total: float | None = None
        dph_base: float | None = None
        storage_dph: float | None = None
        min_bid: float | None = None
        dlperf: float | None = None
        dlperf_per_dollar: float | None = None
        tflops: float | None = None
        tflops_per_dollar: float | None = None
        reliability: float | None = None
        inet_up: float | None = None
        inet_down: float | None = None
        inet_up_per_gb: float | None = None
        inet_down_per_gb: float | None = None
        cpu_name: str = ""
        cpu_cores: float | None = None
        cpu_cores_total: float | None = None
        cpu_ram_mb: float | None = None
        cpu_ghz: float | None = None
        disk_bw: float | None = None
        disk_space: float | None = None
        disk_name: str = ""
        pcie_bw: float | None = None
        pci_gen: float | None = None
        gpu_mem_bw: float | None = None
        bw_nvlink: float | None = None
        cuda: float | None = None
        driver: str = ""
        os_version: str = ""
        geolocation: str = ""
        verified: bool = False
        datacenter: bool = False
        static_ip: bool = False
        ports: int | None = None
        duration_days: float | None = None
        mobo: str = ""
        rentable: bool = True
        type: str = "ask"

    GROUPS = ("Rental, GPU and region", "Disk", "Reliability", "Duration", "Machine options", "Price", "GPU",
              "Machine", "More")
    SORT_OPTIONS = (("score", "Auto"), ("dlperf_per_dollar", "DLPerf / $/hour"), ("dlperf", "DLPerf"),
                    ("flops_per_dollar", "TFLOPS / $/hour"), ("tflops", "TFLOPS"), ("price_up", "Price (low first)"),
                    ("price_down", "Price (high first)"), ("vram", "Video RAM"), ("vram_per_dollar", "Video RAM / $/hour"))
    FILTERS = (
        Filter("type", "Rental, GPU and region", "Rental type", "choice", "ask",
               options=(("ask", "On-demand"), ("bid", "Interruptible"), ("reserved", "Reserved"))),
        Filter("num_gpus", "Rental, GPU and region", "Number of GPUs", "choice", "1",
               options=(("any", "Any"), ("1", "1"), ("2", "2"), ("4", "4"), ("8", "8"))),
        Filter("gpu_name", "Rental, GPU and region", "GPU model", "multi", ()),
        Filter("region", "Rental, GPU and region", "Region", "choice", "earth",
               options=(("earth", "Planet Earth"), ("na", "North America"), ("eu", "Europe"))),
        Filter("countries", "Rental, GPU and region", "Countries", "multi", ()),
        Filter("sort", "Rental, GPU and region", "Sort by", "choice", "dlperf_per_dollar", options=SORT_OPTIONS),
        Filter("disk", "Disk", "Container size", "min", 200, lo=20, hi=4000, step=10, unit="GB"),
        Filter("reliability", "Reliability", "Min reliability", "min", 98, lo=50, hi=100, step=1, unit="%"),
        Filter("duration", "Duration", "Min duration", "min", None, lo=0.1, hi=365, step=1, unit="days"),
        Filter("secure_cloud", "Machine options", "Secure cloud only", "switch", False),
        Filter("unverified", "Machine options", "Show unverified machines", "switch", False),
        Filter("incompatible", "Machine options", "Show incompatible machines", "switch", False),
        Filter("unavailable", "Machine options", "Show unavailable offers", "switch", False),
        Filter("static_ip", "Machine options", "Static IP", "switch", False),
        Filter("dph", "Price", "Price", "range", (None, None), lo=0, hi=50, step=0.05, unit="$/hour"),
        Filter("gpu_ram", "GPU", "Per-GPU VRAM", "range", (24, None), lo=0, hi=200, step=1, unit="GB"),
        Filter("inet_down", "Machine", "Download speed", "range", (500, None), lo=0, hi=10000, step=50, unit="Mbps"),
        Filter("machine_id", "More", "Machine ID", "text", ""),
    )
    FALLBACK_GPUS = ("RTX 4090", "RTX 5090", "A100 SXM4", "H100 SXM")
    COUNTRY_NAMES = {"US": "United States", "DE": "Germany"}
    BUILTIN = {"id": None, "hash_id": "builtin", "name": f"{mi.APP} (built-in)", "image": mi.TEMPLATE_IMAGE,
               "tag": mi.TEMPLATE_TAG, "disk": 200, "current": True}

    def default_filters() -> dict:
        return {f.key: (list(f.default) if isinstance(f.default, tuple) else f.default) for f in FILTERS}

    def clean_filters(raw: dict) -> dict:
        out = default_filters()
        out.update(raw or {})
        return out

    def default_template(items: list) -> dict:
        return next((t for t in items if t.get("current")), items[0] if items else dict(BUILTIN))

    fake = SimpleNamespace(
        MarketError=MarketError, Filter=Filter, Offer=Offer, GROUPS=GROUPS, SORT_OPTIONS=SORT_OPTIONS,
        FILTERS=FILTERS, FALLBACK_GPUS=FALLBACK_GPUS, COUNTRY_NAMES=COUNTRY_NAMES, BUILTIN=BUILTIN,
        default_filters=default_filters, clean_filters=clean_filters, default_template=default_template,
        api_key=lambda: None,
    )
    v.SERVICES.install(modules={"rulz_market": fake})
    return fake


mk = _load_or_fake_market()
NOW = 1_000_000.0


def snap(credit=11.44, run=0.53, rest=0.04, gpus=1, hours=None, alerts=(), error="", key=True):
    per = run + rest
    acct = {"credit": credit, "instances": [],
            "burn": {"per_hour": per, "running": 1 if run else 0, "stopped": 1 if rest else 0, "gpus": gpus,
                     "disks": 400, "running_per_hour": run, "stopped_per_hour": rest},
            "hours_left": hours if hours is not None else (credit / per if per else None),
            "empty_at": NOW + 3600 * (credit / per) if per else None}
    return {"account": acct, "error": error, "at": NOW, "key": key, "alerts": list(alerts), "stopping": {}}


# ---------------------------------------------------------------- formatting


def test_prices_have_two_decimals_and_a_third_only_when_there_is_one():
    assert v.price(0.53) == "$0.53" and v.price(0.534) == "$0.534" and v.price(11.44) == "$11.44"
    assert v.price(1.2) == "$1.20" and v.price(None) == "-" and v.price("x") == "-" and v.price(True) == "-"
    assert v.per_hour(0.53) == "$0.53/hour"


def test_hours_read_as_minutes_hours_or_days():
    assert v.hours_text(0.5) == "30 min" and v.hours_text(0.001) == "1 min"
    assert v.hours_text(14.2) == "14 h" and v.hours_text(99) == "99 h" and v.hours_text(240) == "10 d"
    assert v.hours_text(None) == ""


def test_the_chip_says_credit_and_time_left_and_turns_amber_then_red():
    view = v.chip_view(snap(credit=11.44, run=0.53, rest=0.04))
    assert view["text"] == "$11.44 · 20 h left" and view["level"] == "ok" and view["billed"]
    amber = v.chip_view(snap(credit=2.0, run=0.53, rest=0.04))  # 3.5 h
    assert amber["level"] == "warning" and amber["icon"] == "warning"
    red = v.chip_view(snap(credit=0.3, run=0.53, rest=0.04))  # 31 min
    assert red["level"] == "critical" and red["text"] == "$0.30 · 32 min left"
    assert v.chip_view(snap(credit=3.6, run=0.53, rest=0.04))["level"] == "ok"  # 6.3 h
    assert v.level_of(6.0) == "ok" and v.level_of(5.99) == "warning" and v.level_of(1.0) == "warning"
    assert v.level_of(0.99) == "critical" and v.level_of(None) == "ok"


def test_the_chip_tooltip_splits_the_cost_and_says_traffic_is_not_in_it():
    tip = " | ".join(v.chip_view(snap())["tip"])
    assert "$0.53/hour for 1 running instance (1 GPU)" in tip
    assert "$0.04/hour for the disk of 1 stopped instance" in tip
    assert "runs out about" in tip and "Traffic" in tip and "not included" in tip


def test_nothing_billed_shows_credit_alone_and_only_on_the_tab():
    view = v.chip_view(snap(credit=5.0, run=0, rest=0))
    assert view["billed"] is False and view["text"] == "$5.00" and view["level"] == "ok"
    assert "Nothing is billed" in " ".join(view["tip"])


def test_a_stop_alert_makes_the_chip_red_and_names_it():
    alerts = [{"id": 7, "text": "Instance 7 was told to stop but vast.ai still reports it running."}]
    view = v.chip_view(snap(alerts=alerts))
    assert view["level"] == "critical" and view["icon"] == "error" and view["tip"][0].startswith("Instance 7")


def test_an_unreadable_account_is_a_sentence_not_a_crash():
    view = v.chip_view({"account": None, "error": "vast.ai did not answer.", "alerts": []})
    assert view["tip"] == ["vast.ai did not answer."] and "not reachable" in view["text"]
    assert v.credit_lines({"account": None, "error": "vast.ai did not answer."}) == ["vast.ai did not answer."]


def test_the_credit_strip_says_what_bills_and_how_long_it_lasts():
    lines = v.credit_lines(snap())
    assert lines[0].startswith("Billing $0.57/hour now: $0.53/hour for 1 running instance and $0.04/hour for the disks")
    assert "lasts about 20 h" in lines[1] and "Traffic is not included" in lines[1]
    assert v.credit_lines(snap(run=0, rest=0))[0].startswith("Nothing is billed now")


def test_credit_lasts_is_none_when_nothing_bills():
    assert v.lasts(10, 0) is None and v.lasts(None, 1) is None and v.lasts(10, 2) == 5.0


# ---------------------------------------------------------------- filters and offers


def test_filter_counts_count_only_what_limits_the_search():
    defaults = mk.default_filters()
    counts = v.filter_counts(defaults, mk.FILTERS)
    assert set(counts) == set(mk.GROUPS)
    assert counts["Rental, GPU and region"] == 1  # one GPU; type and sort never count, any region limits nothing
    assert counts["Disk"] == 1 and counts["Reliability"] == 1 and counts["Price"] == 0
    changed = dict(defaults, secure_cloud=True, static_ip=True, dph=[None, 1.5], gpu_name=["RTX 4090"],
                   num_gpus="any", region="eu")
    after = v.filter_counts(changed, mk.FILTERS)
    assert after["Machine options"] == 2 and after["Price"] == 1
    assert after["Rental, GPU and region"] == 2  # GPU model and the region; "any" GPUs no longer counts
    assert v.group_label("Price", 2) == "Price · 2 set" and v.group_label("Price", 0) == "Price"


def test_every_filter_kind_has_a_set_rule():
    kinds = {f.kind for f in mk.FILTERS}
    assert kinds <= {"range", "min", "switch", "choice", "multi", "text"}
    by = {f.key: f for f in mk.FILTERS}
    assert v.is_set(by["dph"], [None, 2]) and not v.is_set(by["dph"], [None, None])
    assert v.is_set(by["static_ip"], True) and not v.is_set(by["static_ip"], False)
    assert v.is_set(by["machine_id"], "12") and not v.is_set(by["machine_id"], "  ")
    assert not v.is_set(by["type"], "bid") and not v.is_set(by["sort"], "price_up")


def test_reserved_and_unavailable_rows_are_not_rentable():
    assert v.can_rent({"type": "ask", "rentable": True}) == (True, "")
    ok, why = v.can_rent({"type": "reserved"})
    assert not ok and "vast.ai" in why
    ok, why = v.can_rent(mk.Offer(id=1, rentable=False))
    assert not ok and why == "Not available now"


def test_an_offer_row_carries_every_column_as_text():
    o = mk.Offer(id=9, machine_id=42, gpu_name="RTX 4090", num_gpus=2, gpu_total_ram_mb=49128, dph_total=1.07,
                 dlperf=70.1, dlperf_per_dollar=65.5, tflops=165.0, reliability=0.987, inet_up=900, inet_down=1200,
                 inet_up_per_gb=0.004, inet_down_per_gb=0.006, cpu_name="EPYC", cpu_cores=24, cpu_ram_mb=128000,
                 disk_bw=2400, disk_space=900, cuda=12.8, geolocation="Texas, US", verified=True, ports=40,
                 duration_days=30)
    row = v.offer_row(o)
    assert row["gpu"] == "2x RTX 4090" and row["vram"] == "48 GB" and row["price"] == "$1.07"
    assert row["up"] == "$4/TB" and row["down"] == "$6/TB" and row["reliability"] == "98.7%"
    assert row["duration"] == "30 d" and row["net"] == "900 / 1,200 Mbps" and row["where"] == "Verified"
    assert row["machine"] == 42 and row["can_rent"] and row["cpu"] == "EPYC 24 cores"
    bare = v.offer_row(mk.Offer(id=1, type="reserved"))
    assert bare["can_rent"] is False and bare["tflops"] == "-" and bare["reliability"] == "-"


def test_an_interruptible_price_is_the_bid_plus_the_disk():
    bid = mk.Offer(id=1, type="bid", dph_total=0.3, storage_dph=0.08, min_bid=0.2)
    assert v.offer_price(bid, 0.25) == pytest.approx(0.33) and v.offer_price(bid, None) is None
    assert v.offer_price(mk.Offer(id=1, dph_total=0.53)) == 0.53


def test_a_changed_price_comes_back_on_a_copy_of_the_offer():
    ask = mk.Offer(id=1, dph_total=0.5)
    new = v.with_price(ask, 0.6)
    assert new.dph_total == 0.6 and ask.dph_total == 0.5
    bid = mk.Offer(id=1, type="bid", dph_total=0.3, storage_dph=0.08)
    assert v.with_price(bid, 0.35, bid=0.25).storage_dph == pytest.approx(0.10)
    assert v.with_price({"dph_total": 1}, 2)["dph_total"] == 2


def test_the_rent_dialog_warns_about_a_small_disk_a_weak_host_a_short_rental_and_a_bid():
    ok = mk.Offer(id=1, reliability=0.99, duration_days=30)
    assert v.rent_warnings(ok, 200) == []
    small = v.rent_warnings(ok, 80, upload_bytes=30e9)  # 60 + 30 + 20 = 110 GB needed
    assert len(small) == 1 and "110 GB" in small[0]
    weak = mk.Offer(id=1, reliability=0.9, duration_days=1.5)
    text = " ".join(v.rent_warnings(weak, 200))
    assert "90.0%" in text and "1.5 days" in text
    bid = mk.Offer(id=1, type="bid", min_bid=0.2, reliability=0.99, duration_days=30)
    out = v.rent_warnings(bid, 200, bid=0.21)
    assert any("pauses this instance" in w for w in out) and any("close to the minimum" in w for w in out)
    assert any("under the minimum" in w for w in v.rent_warnings(bid, 200, bid=0.1))


def test_upload_time_says_what_it_assumes():
    assert v.upload_seconds(12.5e6, 100) == pytest.approx(1.0) and v.upload_seconds(1, 0) is None
    text = v.upload_text(11.9 * 1024 ** 3, 100)
    assert "11.9 GB" in text and "100 Mbit/s" in text and "about" in text


def test_the_cost_block_shows_the_price_the_credit_and_how_long_it_lasts():
    rows = dict(v.cost_lines(11.44, 0.57, 0.53))
    assert rows["Instance"] == "$0.53/hour" and rows["Credit"] == "$11.44"
    assert rows["Credit lasts"] == "about 10 h with this instance (now 20 h)"
    assert "Estimated run cost" not in rows
    run = dict(v.cost_lines(11.44, 0.57, 0.53, run_hours=4))
    assert run["Estimated run cost"] == "about $2.12 for 4 h of GPU time"
    assert dict(v.cost_lines(11.44, 0.57, 0))["Instance"] == "already billing"


# ---------------------------------------------------------------- the send dialog


def plan(files=(), blockers=(), datasets=()):
    return SimpleNamespace(files=list(files), blockers=list(blockers), datasets=list(datasets), changes=[])


FILE_A = {"keys": ["model.dit_dir"], "path": "D:/m/custom.safetensors", "bytes": 12_000_000_000, "kind": "file",
          "standard": None}
FILE_B = {"keys": ["model.vae_dir"], "path": "D:/m/vae.safetensors", "bytes": 335_000_000, "kind": "file",
          "standard": {"repo": "x/y", "file": "ae.safetensors", "bytes": None}}
INSTANCE = {"kind": "instance", "row": {"id": 1, "status": "running", "ours": True}}


def test_a_file_with_a_standard_file_defaults_to_it_and_one_without_must_be_chosen():
    assert v.default_choice(FILE_B) == "standard" and v.default_choice(FILE_A) is None
    assert [k for k, _ in v.file_options(FILE_A)] == ["upload", "bucket"]
    assert [k for k, _ in v.file_options(FILE_B)] == ["upload", "bucket", "standard"]
    assert v.standard_text(FILE_B) == "ae.safetensors from x/y" and v.standard_text(FILE_A) == ""


def test_the_red_button_waits_for_a_choice_for_every_local_file():
    p = plan([FILE_A, FILE_B])
    ready, why = v.send_state(p, {FILE_A["path"]: None, FILE_B["path"]: "standard"}, target=INSTANCE)
    assert not ready and why == ["Choose how to send custom.safetensors."]
    ready, why = v.send_state(p, {FILE_A["path"]: "upload", FILE_B["path"]: "standard"}, target=INSTANCE)
    assert ready and why == []
    ready, why = v.send_state(p, {FILE_A["path"]: "standard", FILE_B["path"]: "standard"}, target=INSTANCE)
    assert not ready


def test_a_bucket_route_needs_a_confirmed_bucket():
    p = plan([FILE_A])
    picks = {FILE_A["path"]: "bucket"}
    assert v.needs_bucket(picks) and v.needs_bucket({"p": {"how": "bucket"}}) and not v.needs_bucket({"p": "upload"})
    ready, why = v.send_state(p, picks, bucket="me/b", bucket_ok=False, target=INSTANCE)
    assert not ready and why == ["Confirm the Hugging Face bucket."]
    ready, _ = v.send_state(p, picks, bucket="", bucket_ok=True, target=INSTANCE)
    assert not ready
    ready, _ = v.send_state(p, picks, bucket="me/b", bucket_ok=True, target=INSTANCE)
    assert ready
    assert v.send_state(p, {FILE_A["path"]: "upload"}, target=INSTANCE)[0]


def test_blockers_a_missing_target_and_a_busy_send_all_keep_the_button_off():
    blockers = [{"key": "dataset", "path": "D:/gone", "reason": "missing dataset folder"}]
    ready, why = v.send_state(plan(blockers=blockers), {}, target=INSTANCE)
    assert not ready and why == ["missing dataset folder: D:/gone"]
    ready, why = v.send_state(plan(), {}, target=None)
    assert not ready and why == ["Pick an instance, or rent a new one."]
    ready, why = v.send_state(plan(), {}, target=INSTANCE, busy=True)
    assert not ready
    assert v.send_state(None, {}, target=INSTANCE)[0] is False
    assert v.send_state(plan(), {}, target=INSTANCE)[0] is True


def test_destroy_is_refused_for_an_instance_this_app_did_not_rent():
    ready, why = v.send_state(plan(), {}, target=INSTANCE, after="destroy", destroy_allowed=False)
    assert not ready and "Destroy is only for instances this app rented" in why[0]


def test_choices_go_to_the_manager_with_the_bucket_only_where_it_is_used():
    p = plan([FILE_A, FILE_B])
    out = v.choices_for(p, {FILE_A["path"]: "bucket", FILE_B["path"]: "standard"}, "me/b")
    assert out == {FILE_A["path"]: {"how": "bucket", "bucket": "me/b"}, FILE_B["path"]: {"how": "standard"}}
    assert v.choices_for(p, {FILE_A["path"]: None}, "me/b") == {}


def test_after_the_run_stop_is_the_default_and_destroy_is_only_for_our_own_rentals():
    assert [k for k, _ in v.after_options(ours=True)] == ["stop", "destroy", "leave"]
    assert [k for k, _ in v.after_options(ours=False)] == ["stop", "leave"]
    assert v.after_default("stop", ours=True) == "stop" and v.after_default("destroy", ours=True) == "destroy"
    assert v.after_default("destroy", ours=False) == "leave" and v.after_default("junk", ours=True) == "stop"
    assert "disk stays and costs $0.02/hour" in v.after_text("stop", 0.02)
    assert "for good" in v.after_text("destroy") and "keeps billing $0.53/hour" in v.after_text("leave", None, 0.53)


def test_an_instance_row_says_price_what_runs_free_disk_and_version():
    row = {"gpu_name": "RTX 4090", "num_gpus": 1, "per_hour": 0.53, "job": {"job": "a"}, "free_gb": 142.4,
           "version": "0.8.0"}
    assert v.instance_row_text(row) == ["1x RTX 4090", "$0.53/hour", "running a", "142 GB free",
                                        "RulZ Music Trainer 0.8.0"]
    idle = v.instance_row_text({"gpu_name": "RTX 3090", "num_gpus": 2, "dph_total": 0.6})
    assert idle == ["2x RTX 3090", "$0.60/hour", "idle"]
    assert v.instance_state_word({"status": "running"})[1] == "Running"
    assert v.instance_state_word({"status": "exited"})[1] == "Exited"


def test_amendment_5_running_instance_without_install_shows_install_rulz_music_trainer():
    unprov = {"id": 15, "status": "running", "gpu_name": "RTX 4090", "num_gpus": 1, "per_hour": 0.45,
              "is_rulz": False, "ours": False}
    assert v.instance_needs_install(unprov) is True
    assert "Install RulZ Music Trainer on it" in v.instance_row_text(unprov)
    assert "takes about 10 minutes" in v.INSTALL_NOTE and "rulz-music-" in v.INSTALL_NOTE  # review F2c
    # RT's and labelled instances are never labelled, so their note has no label sentence (GPU check 2026-11-30)
    for row in ({"rt": True}, {"label": "mine"}):
        note = v.install_note(row)
        assert note.startswith(v.INSTALL_BASE) and "rulz-music-" not in note
    explicit_false = {"id": 16, "status": "running", "gpu_name": "RTX 4090", "num_gpus": 1, "per_hour": 0.45,
                      "is_rulz": True, "provisioned": False}
    assert v.instance_needs_install(explicit_false) is True
    installed = {"id": 17, "status": "running", "gpu_name": "RTX 4090", "num_gpus": 1, "per_hour": 0.45,
                 "version": "0.8.0"}
    assert v.instance_needs_install(installed) is False
    stopped = {"id": 18, "status": "stopped", "gpu_name": "RTX 4090", "num_gpus": 1, "per_hour": 0.02}
    assert v.instance_needs_install(stopped) is False


def test_sa3_license_line_shows_only_when_accepted():
    sa3_cfg = {"family": "stableaudio3", "model": {"variant": "small-music-base"}}
    ace_cfg = {"family": "acestep15", "model": {"variant": "base"}}
    expected = ("Your acceptance of the Stability AI Community License and the Gemma Terms of Use applies to this "
                "run on your rented instance.")
    assert v.sa3_license_line(sa3_cfg, accepted=True) == expected
    assert v.sa3_license_line(sa3_cfg, accepted=False) == ""
    assert v.sa3_license_line(ace_cfg, accepted=True) == ""


# ---------------------------------------------------------------- a send's steps


def test_cancel_is_offered_only_until_the_run_is_queued():
    steps = lambda **st: [{"key": k, "state": s} for k, s in st.items()]  # noqa: E731
    assert v.send_can_cancel({"state": "going", "steps": steps(rent="done", files="going", queue="waiting")})
    assert not v.send_can_cancel({"state": "going", "steps": steps(files="done", queue="going")})
    assert not v.send_can_cancel({"state": "running", "steps": steps(queue="done", run="going")})
    assert not v.send_can_cancel({"state": "done", "steps": steps(rent="done")})


def test_a_steps_line_adds_the_percentage_while_it_goes():
    assert v.step_line({"state": "going", "text": "songs: 31 of 62 files", "frac": 0.5}) == "songs: 31 of 62 files 50%"
    assert v.step_line({"state": "going", "text": "7 of 12 GB, 50%", "frac": 0.5}) == "7 of 12 GB, 50%"
    assert v.step_line({"state": "done", "text": "", "frac": 1.0}) == ""
    assert v.countdown_text(154) == "2:34" and v.countdown_text(None) == "" and v.countdown_text(-5) == "0:00"
    assert v.send_signature({"steps": [{"key": "rent"}, {"key": "boot"}]}) == "rent,boot"
    assert v.STEP_ORDER == ("rent", "boot", "reach", "setup", "update", "files", "datasets", "check", "queue", "run",
                            "download", "after")
    assert set(v.STEP_LOOK) == {"waiting", "going", "done", "failed", "skipped"}
    assert set(v.STATE_LOOK) >= {"going", "waiting", "running", "done", "failed", "cancelled", "interrupted"}


def test_every_status_look_is_an_icon_a_word_and_a_level():
    for table in (v.STEP_LOOK, v.STATE_LOOK):
        for icon, word, level in table.values():
            assert icon and word and level in ("ok", "warn", "err", "muted")


# ---------------------------------------------------------------- the account watch and the sends loop


class FakeServices:
    def __init__(self, market=None, key=True, manager=None):
        self.market, self.key, self.manager = market, key, manager
        self.fleet_getter = None

    def get_market(self):
        return self.market

    def get_manager(self):
        return self.manager

    def has_key(self):
        return self.key


class FakeMarket:
    def __init__(self, account=None, error=None, stop=None):
        self.acct, self.error, self.stop, self.calls = account, error, stop, []

    def account(self):
        self.calls.append("account")
        if self.error:
            raise self.error
        return self.acct

    def watch_stop(self, instance_id):
        self.calls.append(("watch_stop", instance_id))
        return self.stop


def test_the_watch_reads_the_account_and_keeps_the_last_value_on_an_error():
    market = FakeMarket(snap()["account"])
    watch = v.AccountWatch(FakeServices(market), now=lambda: NOW)
    first = watch.poll()
    assert first["key"] is True and first["account"]["credit"] == 11.44 and first["error"] == ""
    market.error = mk.MarketError("vast.ai is busy. Try again.", "rate")
    again = watch.poll()
    assert again["error"] == "vast.ai is busy. Try again." and again["account"]["credit"] == 11.44


def test_an_error_that_is_not_ours_is_a_plain_sentence():
    market = FakeMarket(error=RuntimeError("Traceback (most recent call last): secret path C:/x"))
    watch = v.AccountWatch(FakeServices(market), now=lambda: NOW)
    snapshot = watch.poll()
    assert snapshot["error"] == "vast.ai did not answer." and snapshot["account"] is None


def test_without_a_key_the_watch_never_calls_vast_ai():
    market = FakeMarket(snap()["account"])
    watch = v.AccountWatch(FakeServices(market, key=False), now=lambda: NOW)
    snapshot = watch.poll()
    assert snapshot["key"] is False and snapshot["account"] is None and market.calls == []
    assert v.AccountWatch(FakeServices(None)).poll()["key"] is False


def test_a_stop_that_vast_ai_still_shows_running_becomes_a_loud_alert():
    alert = "Instance 7 was told to stop but vast.ai still reports it running after 10 minutes."
    market = FakeMarket(stop={"stopped": False, "alert": alert})
    watch = v.AccountWatch(FakeServices(market), now=lambda: NOW)
    watch.follow_stop(market, 7)
    snapshot = watch.snapshot()
    assert snapshot["alerts"][0]["text"] == alert and snapshot["stopping"] == {}
    assert v.chip_view({**snap(), "alerts": snapshot["alerts"]})["level"] == "critical"
    watch.dismiss_alert(7)
    assert watch.snapshot()["alerts"] == []
    ok = FakeMarket(stop={"stopped": True, "status": "stopped", "waited": 3})
    watch.follow_stop(ok, 8)
    assert watch.snapshot()["alerts"] == []


def test_a_failing_stop_watch_still_ends_in_an_alert_without_a_traceback():
    class Boom(FakeMarket):
        def watch_stop(self, instance_id):
            raise RuntimeError("Traceback (most recent call last)")

    watch = v.AccountWatch(FakeServices(), now=lambda: NOW)
    watch.follow_stop(Boom(), 9)
    text = watch.snapshot()["alerts"][0]["text"]
    assert "instance 9" in text and "Traceback" not in text and "still bills" in text


def test_the_sends_loop_holds_steps_and_survives_a_bad_beat():
    calls = []

    class Manager:
        def hold(self):
            calls.append("hold")
            return True

        def step(self):
            calls.append("step")
            if calls.count("step") == 1:
                raise RuntimeError("one bad beat")

    sleeps = []
    v.sends_loop(FakeServices(manager=Manager()), every=3.0, sleep=sleeps.append, rounds=3)
    assert calls.count("step") == 3 and calls.count("hold") == 3 and sleeps == [3.0, 3.0, 3.0]


def test_the_fleet_loop_steps_the_fleet_and_survives_a_bad_look():
    """GPU check 2026-11-30: without this loop a sent run stayed in the Fleet queue for ever (nobody looked)."""
    calls = []

    class Fleet:
        def step(self):
            calls.append("step")
            if len(calls) == 1:
                raise RuntimeError("one bad look")

    services = FakeServices()
    services.get_fleet = lambda: Fleet()
    sleeps = []
    v.fleet_loop(services, every=2.0, sleep=sleeps.append, rounds=3)
    assert calls == ["step"] * 3 and sleeps == [2.0, 2.0, 2.0]
    services.get_fleet = lambda: None
    sleeps.clear()
    v.fleet_loop(services, every=2.0, sleep=sleeps.append, rounds=1)
    assert sleeps == [30.0]


def test_start_loops_starts_the_fleet_loop(monkeypatch):
    started = []

    class Thread:
        def __init__(self, target=None, name=None, daemon=None):
            self.name = name

        def start(self):
            started.append(self.name)

    monkeypatch.setattr(v.threading, "Thread", Thread)
    monkeypatch.setattr(v.WATCH, "start", lambda *a, **k: None)
    v.start_loops(True)
    assert "rulz-fleet" in started and "rulz-vast-sends" in started
    started.clear()
    v.start_loops(False)
    assert started == []


def test_a_missing_send_manager_only_slows_the_beat():
    sleeps = []
    v.sends_loop(FakeServices(manager=None), every=3.0, sleep=sleeps.append, rounds=2)
    assert sleeps == [30.0, 30.0]


def test_a_module_that_cannot_be_loaded_is_a_sentence_and_no_crash():
    services = v.Services()
    assert services.module("rulz_no_such_module") is None
    assert "could not be loaded" in services.errors["rulz_no_such_module"]
    services.install(market=object(), has_key=False)
    assert services.has_key() is False and services.available() is True


def test_an_error_is_shown_as_its_own_message_or_the_fallback():
    assert v.sentence(mk.MarketError("The price rose.", "price")) == "The price rose."
    assert v.sentence(RuntimeError("Traceback...")) == "That did not work."
    assert v.sentence(OSError("disk full")) == "disk full"
    assert v.sentence(RuntimeError("x"), "Fallback.") == "Fallback."


# ---------------------------------------------------------------- the hooks and CSS


SRC = Path(v.__file__).read_text(encoding="utf-8")


def test_vastui_never_imports_webui():
    assert not re.search(r"^\s*(import|from)\s+webui\b", SRC, re.M)


def test_every_rz_vast_class_vastui_uses_is_styled():
    used = set(re.findall(r"rz-vast-[a-z-]+", SRC))
    missing = sorted(c for c in used if f".{c}" not in v.VAST_CSS)
    assert not missing, missing


def test_the_new_styles_use_the_themes_variables_not_colours_of_their_own():
    block = v.VAST_CSS.split("/* Rent GPUs and sending to vast.ai")[1].split(".rz-vast-wide")[0]
    assert "#" not in block.replace("&#", "")  # no hex colours: the dark and light looks come from --rz-*
    assert "#" not in v.VAST_CSS.replace("&#", "")


def test_the_kit_and_pages_have_the_tab_the_chip_and_the_run_on_control(monkeypatch):
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)
    assert any(label == "Rent GPUs" and path == "/rent" and key == "rent" for label, _, path, key in frame.PAGES)
    assert v.TAB == "Rent GPUs" and v.RUN_ON_KEY == "rulz.runon"
    kit = webapp.build_kit("rent", local=True)
    assert not hasattr(kit, "resume_queue")
    assert kit.current_tab() == "Rent GPUs" and kit.current_page() == "rent"
    assert callable(kit.card) and callable(kit.hint) and callable(kit.goto) and callable(kit.while_connected)
    for mod in (train_page, wizard_page):
        text = Path(mod.__file__).read_text(encoding="utf-8")
        assert "vast_ui.build_run_on()" in text and "Send to vast.ai" in text and "cloud_upload" in text
    assert "vast_ui.build_chip()" in Path(frame.__file__).read_text(encoding="utf-8")
    assert "vast_ui.build_sends_card()" in Path(monitor_page.__file__).read_text(encoding="utf-8")
    assert "vastui.start_loops" in Path(webapp.__file__).read_text(encoding="utf-8")


def test_nothing_of_it_shows_when_vast_instance_or_container_id_is_set(monkeypatch):
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)
    assert v.on_vast_instance({}) is False
    assert webapp.make_vast_ui("train", local=True) is not None
    monkeypatch.setenv("VAST_INSTANCE", "1")
    assert v.on_vast_instance() is True and webapp.make_vast_ui("train", local=True) is None
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.setenv("CONTAINER_ID", "98765")
    assert v.on_vast_instance() is True and webapp.make_vast_ui("rent", local=True) is None


def test_pages_share_one_run_on_value_and_follow_each_other(monkeypatch):
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)
    st = state.reset()
    seen = []
    ui_a = v.VastUI(webapp.build_kit("train", local=True), services=FakeServices(), watch=None)
    ui_a.on_run_on(seen.append)
    ui_a.set_run_on("vast", save=False)
    ui_a.set_run_on("vast", save=False)  # unchanged: no second call
    ui_a.set_run_on("junk", save=False)
    assert ui_a.run_on == "vast" and st.run_on == "vast" and seen == ["vast"]
    # another page built afterwards inherits the shared run_on value
    ui_b = v.VastUI(webapp.build_kit("wizard", local=True), services=FakeServices(), watch=None)
    assert ui_b.run_on == "vast"


def test_a_search_is_only_ever_a_search():
    """Only the red buttons of the rent and send dialogs reach Market.rent / start / create."""
    calls = [m.group(0) for m in re.finditer(r"market\.(rent|start|stop|destroy|change_bid)\b|manager\.create\b", SRC)]
    assert calls
    view = SRC.split("class MarketView")[1].split("# -- renting")[0]
    assert not re.search(r"(market|manager)\.(rent|start|stop|destroy|create|change_bid)\(", view)
    assert 'keydown.enter", enter' in view and "enter = self.search" in view


def test_time_is_formatted_in_local_time():
    t = time.mktime((2026, 11, 25, 3, 12, 0, 0, 0, -1))
    assert v.when_text(t) == "Wed 25 Nov, 03:12"
    assert v.size_text(1536) == "1.5 KB" and v.size_text(12 * 1024 ** 3) == "12.0 GB" and v.size_text(None) == "-"
    assert v.duration_text(30) == "under 2 min" and v.duration_text(4000) == "1 h 07 min"


def test_cpu_cores_have_one_decimal_and_memory_is_in_gb_as_cards_are_sold():
    o = mk.Offer(id=1, gpu_total_ram_mb=32607, cpu_cores=14.2222, cpu_ram_mb=131072, cpu_name="")
    row = v.offer_row(o)
    assert row["vram"] == "32 GB" and row["cpu"] == "14.2 cores" and row["ram"] == "128 GB"
    assert v.offer_row(mk.Offer(id=1, gpu_total_ram_mb=24564, cpu_cores=64.0))["cpu"] == "64 cores"
    assert v.offer_row(mk.Offer(id=1, gpu_total_ram_mb=24564))["vram"] == "24 GB"


def test_the_filter_groups_have_their_new_names():
    assert "Rental, GPU and region" in mk.GROUPS and "More" in mk.GROUPS
    assert "Top row" not in mk.GROUPS and "Also" not in mk.GROUPS
    assert {f.group for f in mk.FILTERS} <= set(mk.GROUPS)


def test_billing_is_only_from_a_page_opened_on_this_computer(monkeypatch):
    notes = []
    monkeypatch.setattr(v.ui, "notify", lambda text, **kw: notes.append(text))
    away = v.VastUI(SimpleNamespace(local=False), services=FakeServices(), watch=None)
    here = v.VastUI(SimpleNamespace(local=True), services=FakeServices(), watch=None)
    assert here.guard_local() is True and notes == []
    assert away.guard_local() is False and notes == ["Only from a browser on this computer."]
    assert v.VastUI(SimpleNamespace(), services=FakeServices(), watch=None).local is True


def test_user_text_says_rulz_music_trainer():
    assert v.APP == mi.APP == "RulZ Music Trainer"
    body = "\n".join(SRC.splitlines()[2:])  # after the # Copied from / # Adapted for headers
    assert "RulZ AI Trainer" not in body and "RulZ Trainer" not in body


def test_unconfirmed_stops_show_as_alerts_until_dismissed():
    now = time.time()

    class Manager:
        def sends(self):
            return [{"warnings": ["Stopping instance 7 failed: x It still bills: stop it on vast.ai now.", "Other."]}]

    class Fleet:
        def events(self, kinds=None):
            return [{"kind": "send_alert", "time": now - 60, "error": "Instance 8 still billing."},
                    {"kind": "send_alert", "time": now - 7200, "error": "old"}]

    services = FakeServices(manager=Manager())
    services.manager, services.fleet_getter = Manager(), lambda: Fleet()
    page = v.VastUI(SimpleNamespace(), services=services, watch=None)
    page.notices = page.collect_notices()
    assert page.notices == ["Stopping instance 7 failed: x It still bills: stop it on vast.ai now.",
                            "Instance 8 still billing."]
    alerts = page.merged({"alerts": []})["alerts"]
    assert [a["text"] for a in alerts] == page.notices
    assert v.chip_view({**snap(), "alerts": alerts})["level"] == "critical"
    page.dismissed.add(alerts[0]["id"])
    assert len(page.merged({"alerts": []})["alerts"]) == 1
    assert len(page.merged(page.merged({"alerts": []}))["alerts"]) == 1


# ---------------------------------------------------------------- review findings: one dialog, fresh start, stale filters


def test_a_second_click_while_a_dialog_is_open_does_nothing():
    page = v.VastUI(SimpleNamespace(root=REPO), services=FakeServices(), watch=None)
    page.sending_busy = True
    assert asyncio.run(page.open_send({}, "job")) is None
    page.rent_busy = True
    assert asyncio.run(page.open_rent(object(), {})) is None
    assert page.sending_busy is True and page.rent_busy is True


def test_the_page_takes_its_place_before_the_first_await():
    page = Path(train_page.__file__).read_text(encoding="utf-8")
    body = page.split("async def send_training(")[1].split("async def start_or_send")[0]
    assert "vast_ui.sending_busy = True" in body
    assert "finally:\n                vast_ui.sending_busy = False" in body and "held=True" in body


def test_a_start_is_asked_again_when_the_status_or_the_price_moved():
    shown = {"id": 5, "status": "exited", "dph_total": 0.61}
    assert v.instance_changed(shown, {"id": 5, "status": "exited", "dph_total": 0.61}) == ""
    assert "now running" in v.instance_changed(shown, {"id": 5, "status": "running", "dph_total": 0.61})
    assert v.instance_changed(shown, {"id": 5, "status": "exited", "dph_total": 0.64}) == \
        "The price changed from $0.61/hour to $0.64/hour."
    assert "not on your account" in v.instance_changed(shown, None)


def test_create_gets_the_shown_price_only_when_the_manager_takes_it():
    def old(job, config, root, *, instance=None, start=False): ...
    def new(job, config, root, *, instance=None, start=False, shown=None): ...
    def kw(job, config, root, **kw): ...
    assert not v.accepts(old, "shown") and v.accepts(new, "shown") and v.accepts(kw, "shown")


def test_elements_that_are_gone_are_not_touched():
    assert v.alive(None, SimpleNamespace(is_deleted=False)) is True
    assert v.alive(SimpleNamespace(is_deleted=True)) is False
    assert v.alive(SimpleNamespace()) is True
    dlg = v.SendDialog.__new__(v.SendDialog)
    dlg.closed, dlg.dlg = False, SimpleNamespace(is_deleted=False)
    assert dlg.live() is True
    dlg.closed = True
    assert dlg.live() is False
    dlg.closed, dlg.dlg = False, SimpleNamespace(is_deleted=True)
    assert dlg.live() is False


def test_a_notification_from_a_gone_page_does_not_raise(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("the client was deleted")

    monkeypatch.setattr(v.ui, "notify", boom)
    v.notify_page("sent", type="positive")
    assert "ui.notify(" not in SRC.replace("        ui.notify(text, **kw)", "")


def test_the_rent_uses_the_filters_the_offers_were_searched_with():
    class Fake:
        def __init__(self, searched, now):
            self.searched_with, self.now = searched, now
            self.stale = SimpleNamespace(visible=False)

        def cleaned(self):
            return self.now

    searched = {"filters": {"disk": 200}, "template": {"hash_id": "t1"}}
    same, moved, never = Fake(searched, {"disk": 200}), Fake(searched, {"disk": 400}), Fake(None, {"disk": 400})
    for fake in (same, moved, never):
        v.MarketView.paint_stale(fake)
    assert same.stale.visible is False and moved.stale.visible is True and never.stale.visible is False
    src = SRC.split("async def on_rent")[1].split("# ----")[0]
    assert 'self.searched_with["filters"]' in src and "self.read()" not in src
    assert "Filters changed: search again to apply them." in SRC


def test_cancel_turns_into_close_once_the_send_is_on_its_way():
    go = SRC.split("    async def go(self)")[1].split("    def show_progress")[0]
    assert go.index('self.cancel_btn.text = "Close"') < go.index("functools.partial(manager.create")
    assert "The send goes on in the background" in go and "notify_page(" in go and "if not self.live()" in go
    run_ = SRC.split("    async def run(self)")[1].split("    def live")[0]
    assert "self.timer.cancel()" in run_ and run_.index("self.closed = True") < run_.index("self.dlg.delete()")


# ---------------------------------------------------------------- who may bill


@pytest.mark.parametrize("header", ["tailscale-user-login", "x-forwarded-for", "x-real-ip", "forwarded",
                                    "x-forwarded-host", "x-forwarded-proto", "cf-connecting-ip", "via"])
def test_a_request_that_came_through_a_proxy_is_not_a_local_viewer(header):
    here = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={"host": "localhost:7880",
                                                                              "user-agent": "Mozilla/5.0"})
    assert webapp.is_local_viewer(here) is True
    proxied = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={header: "x"})
    assert webapp.is_local_viewer(proxied) is False
    assert webapp.is_local_viewer(SimpleNamespace(client=SimpleNamespace(host="192.168.1.5"), headers={})) is False


def test_a_browser_that_is_not_local_cannot_sign_in_create_a_bucket_or_pick_destroy(monkeypatch):
    warned = []
    monkeypatch.setattr(v, "notify_page", lambda text, **kw: warned.append(text))
    touched = []
    vast = SimpleNamespace(local=False, services=SimpleNamespace(module=lambda name: touched.append(name)),
                           guard_local=lambda: (warned.append(v.LOCAL_ONLY), False)[1])
    dialog = SimpleNamespace(vast=vast, token_input=SimpleNamespace(value="hf_secret"), bucket="me/mine", after="stop",
                             after_touched=False)
    asyncio.run(v.SendDialog.sign_in(dialog))
    asyncio.run(v.SendDialog.create_bucket(dialog))
    assert touched == [] and dialog.token_input.value == "hf_secret" and len(warned) == 2
    sender = SimpleNamespace(value="destroy")
    v.SendDialog.set_after(dialog, SimpleNamespace(value="destroy", sender=sender))
    assert dialog.after == "stop" and sender.value == "stop" and v.LOCAL_ONLY in warned


# ---------------------------------------------------------------- path safety (jobs.safe_relative before any fs call)


def test_sync_samples_render_path_and_checkpoint_dir_check_safe_relative_before_filesystem(tmp_path, monkeypatch):
    bs = chr(92)
    bad_paths = (
        bs * 2 + "evil" + bs + "share" + bs + "x.wav",
        "//evil/share/x.wav",
        "C:/evil/x.wav",
        "C:" + bs + "evil" + bs + "x.wav",
        "/etc/passwd",
        "../outside.wav",
        "samples/../../outside.wav",
        "",
    )
    touched: list[str] = []
    real_resolve = Path.resolve
    real_is_file = Path.is_file
    real_exists = Path.exists

    def spy_resolve(self, *a, **k):
        touched.append(f"resolve:{self}")
        return real_resolve(self, *a, **k)

    def spy_is_file(self):
        touched.append(f"is_file:{self}")
        return real_is_file(self)

    def spy_exists(self):
        touched.append(f"exists:{self}")
        return real_exists(self)

    monkeypatch.setattr(Path, "resolve", spy_resolve)
    monkeypatch.setattr(Path, "is_file", spy_is_file)
    monkeypatch.setattr(Path, "exists", spy_exists)

    run_dir = tmp_path / "run-1"
    run_dir.mkdir()
    for bad in bad_paths:
        info = {"path": run_dir, "scores": [], "summary": [{"step": 10, "checkpoint": bad}], "steps": [10]}
        assert compare_page.checkpoint_dir(info, 10) is None
        assert compare_page.render_path(info, {"path": bad}) is None
        status = {"samples": [{"step": 10, "name": "in_style", "path": bad}]}
        assert asyncio.run(monitor_page.sync_samples(run_dir, status)) == []

    assert touched == [], f"File system was touched for unsafe status.json paths: {touched}"


# ---------------------------------------------------------------- NiceGUI user simulation tests


pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
FAKE_TRAINER = str(Path(__file__).with_name("fake_trainer.py"))


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds: float = 10.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


def make_wav(path: Path, seconds: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (0.25 * np.sin(np.arange(int(8000 * seconds)) / 20)).astype("float32")
    sf.write(str(path), data, 8000)
    return path


@pytest.fixture
def sim_env(tmp_path, monkeypatch):
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    st = state.reset()
    audio.ROOTS.clear()
    compare_page.TOKENS.clear()
    st.jobs = jobs.JobManager(folder=app_dir, cwd=tmp_path,
                              command=lambda cfg, job_dir: [sys.executable, FAKE_TRAINER, str(job_dir), "quick"])
    ds = tmp_path / "ds"
    ds.mkdir()
    make_wav(ds / "song.wav", 1.5)
    (ds / "song.caption.txt").write_text("warm synth pad", encoding="utf-8")
    old_market = v.SERVICES.market
    old_manager = v.SERVICES.manager
    old_fleet = v.SERVICES.fleet
    old_getter = v.SERVICES.fleet_getter
    old_key = v.SERVICES.key_override
    old_watch_data = dict(v.WATCH.data)
    yield {"state": st, "ds": ds, "app": app_dir, "tmp": tmp_path}
    v.SERVICES.market = old_market
    v.SERVICES.manager = old_manager
    v.SERVICES.fleet = old_fleet
    v.SERVICES.fleet_getter = old_getter
    v.SERVICES.key_override = old_key
    v.WATCH.data = old_watch_data


@pytest.mark.anyio
async def test_train_and_wizard_run_on_switches_primary_button_to_send_to_vast_ai(sim_env):
    st = sim_env["state"]
    st.dataset_dir = str(sim_env["ds"])
    st.form.update(dataset=str(sim_env["ds"]), output_root=str(sim_env["app"] / "output"), name="vast-run")
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("This PC")
        await user.should_see("vast.ai")
        await user.should_see("Start training")
        user.find(marker="run-on-vast").click()
        await user.should_see("Send to vast.ai", retries=30)
        await user.should_not_see("Start training")
        user.find(marker="run-on-pc").click()
        await user.should_see("Start training", retries=30)

        # Wizard last step also has Run on and switches Create run -> Send to vast.ai
        await user.open("/wizard")
        await user.should_see("1 songs", retries=50)
        await user.should_see(kind=ui.button, content="Create run")
        user.find(marker="run-on-vast").click()
        await user.should_see("Send to vast.ai", retries=30)
        await user.should_not_see(kind=ui.button, content="Create run")


@pytest.mark.anyio
async def test_sa3_send_blocks_and_opens_license_dialog_until_accepted_then_shows_license_line(sim_env):
    st = sim_env["state"]
    st.settings.sa3_license_accepted = False
    st.form.update(family="stableaudio3", variant="small-music-base", adapter="lora", rank=16, alpha=16.0,
                   max_seconds=30.0, dataset=str(sim_env["ds"]), output_root=str(sim_env["app"] / "output"),
                   name="sa3-vast")

    class FakeMgr:
        def preview(self, config, root, gpus=1):
            return plan(datasets=[{"name": "ds", "files": 1, "bytes": 1000}])

        def instances(self):
            return [{"id": 77, "status": "running", "gpu_name": "RTX 4090", "num_gpus": 1, "per_hour": 0.45,
                     "dph_total": 0.45, "is_rulz": False, "ours": False, "selectable": False}]

    class FakeMkt:
        def prefs(self):
            return {}

    v.SERVICES.install(market=FakeMkt(), manager=FakeMgr(), has_key=True)
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="run-on-vast").click()
        await user.should_see("Send to vast.ai", retries=30)
        user.find(kind=ui.button, content="Send to vast.ai").click()
        # Blocked by the Stable Audio 3 licence dialog!
        await user.should_see("Stable Audio 3 licence summary", retries=30)
        await user.should_not_see("1. Where to run")
        user.find(marker="sa3-license-cancel").click()
        assert st.settings.sa3_license_accepted is False

        # Accept the licence, then click Send to vast.ai again -> send dialog opens with the SA3 licence line
        # and the unprovisioned running instance shows "Install RulZ Music Trainer on it".
        license_dialog.accept_sa3_license(st)
        user.find(kind=ui.button, content="Send to vast.ai").click()
        await user.should_see(v.SA3_LICENSE_NOTE, retries=40)
        await user.should_see("Install RulZ Music Trainer on it", retries=40)
        await user.should_see("takes about 10 minutes", retries=40)  # review F2c: the label sentence follows


@pytest.mark.anyio
async def test_nothing_vast_ai_shows_when_vast_instance_or_container_id_env_is_set(sim_env, monkeypatch):
    st = sim_env["state"]
    st.form.update(dataset=str(sim_env["ds"]), output_root=str(sim_env["app"] / "output"), name="inst-run")
    for var in ("VAST_INSTANCE", "CONTAINER_ID"):
        monkeypatch.setenv(var, "12345")
        async with simulate() as user:
            await user.open("/train")
            await user.should_see("Start training")
            await user.should_not_see("Rent GPUs")
            await user.should_not_see("vast.ai")
            await user.should_not_see("This PC")
        monkeypatch.delenv(var, raising=False)


@pytest.mark.anyio
async def test_monitor_shows_remote_run_instance_sends_card_and_stops_via_fleet(sim_env):
    st = sim_env["state"]
    out_root = sim_env["app"] / "output"
    run_dir = out_root / "remote-job"
    run_dir.mkdir(parents=True)
    (run_dir / "remote.json").write_text(
        json.dumps({"instance": 4242, "job": "remote-job", "entry": "e1", "send": "s1", "label": "rulz-music-1234"}),
        encoding="utf-8",
    )
    (run_dir / "status.json").write_text(
        json.dumps({"state": "training", "step": 12, "steps": 100, "loss": 0.4, "avg_loss": 0.45, "lr": 1e-4,
                    "losses": [[1, 0.8], [12, 0.4]], "started": 1.0, "updated": 2.0}),
        encoding="utf-8",
    )
    st.monitor_job = str(run_dir)

    stopped_calls: list[str] = []

    class FakeFleet:  # review F4: the run record of this entry, and a stop of that entry only
        def runs(self):
            return [{"key": "4242-r", "instance": 4242, "job": "remote-job", "entry": "e1", "state": "running"}]

        def stop_entry(self, entry: str, kill: bool = False):
            stopped_calls.append(entry)
            return {"ok": True}

        def stop_run(self, name: str, kill: bool = False):
            raise AssertionError("never the job- or instance-wide stop")

    class FakeMgr:
        fleet = FakeFleet()

        def sends(self):
            return [{
                "id": "s1", "job": "remote-job", "created": NOW, "instance": 4242, "after": "stop",
                "state": "running", "per_hour": 0.53, "rented": True, "countdown": 120, "action": "stop",
                "steps": [{"key": "rent", "label": "Rent", "state": "done", "text": "", "frac": 1.0},
                          {"key": "run", "label": "Run", "state": "going", "text": "step 12 / 100", "frac": 0.12}],
                "warnings": [], "error": "", "result": "",
            }]

        def get(self, sid):
            return self.sends()[0]

    v.SERVICES.install(manager=FakeMgr(), fleet=FakeMgr.fleet, has_key=True)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("remote-job")
        await user.should_see("on vast.ai 4242", retries=30)
        await user.should_see("Sends to vast.ai", retries=40)
        await user.should_see("Keep running", retries=40)
        user.find(kind=ui.button, content="Stop").click()
        await user.should_see("Stop and save", retries=30)
        user.find(kind=ui.button, content="Stop and save").click()
        assert await wait_until(lambda: stopped_calls == ["e1"])
        assert not (run_dir / "STOP").exists()  # stopped via Fleet, not a local STOP file


def test_a_refused_remote_stop_is_raised_and_nothing_else_is_tried():  # review F4
    calls = []

    class Fleet:
        def runs(self):
            return [{"entry": "e1", "state": "running", "job": "remote-job", "instance": 4242}]

        def stop_entry(self, entry, kill=False):
            calls.append(("stop_entry", entry))
            raise RuntimeError("another job runs there")

        def stop_run(self, name, kill=False):
            calls.append(("stop_run", name))
            return {"ok": True}

    class Mgr:
        fleet = Fleet()

        def get(self, sid):
            return {"id": sid, "state": "running", "step": "run", "steps": [{"key": "run", "state": "going"}]}

        def cancel(self, sid, instance_action="keep"):
            calls.append(("cancel", sid))

    old = (v.SERVICES.manager, v.SERVICES.fleet)
    v.SERVICES.manager, v.SERVICES.fleet = Mgr(), Mgr.fleet
    try:
        remote = {"instance": 4242, "job": "remote-job", "entry": "e1", "send": "s1"}
        with pytest.raises(RuntimeError, match="another job runs there"):
            monitor_page.stop_remote_run(remote)
        assert calls == [("stop_entry", "e1")]  # one call; no fall back to the instance
    finally:
        v.SERVICES.manager, v.SERVICES.fleet = old


def test_the_remote_stop_button_follows_the_fleets_run_record():  # review F4
    state = {"rows": []}

    class Fleet:
        def runs(self):
            return state["rows"]

    class Mgr:
        fleet = Fleet()

    old = (v.SERVICES.manager, v.SERVICES.fleet)
    v.SERVICES.manager, v.SERVICES.fleet = Mgr(), Mgr.fleet
    try:
        remote = {"instance": 4242, "job": "remote-job", "entry": "e1", "send": "s1"}
        assert monitor_page.remote_stoppable(remote) is False  # no record (status.json alone says nothing)
        state["rows"] = [{"entry": "other", "state": "running", "job": "remote-job"}]
        assert monitor_page.remote_stoppable(remote) is False  # matched by entry, never by job name
        state["rows"] = [{"entry": "e1", "state": "done", "job": "remote-job"}]
        assert monitor_page.remote_stoppable(remote) is False
        state["rows"] = [{"entry": "e1", "state": "running", "job": "remote-job"}]
        assert monitor_page.remote_stoppable(remote) is True
        assert monitor_page.remote_stoppable(None) is False
    finally:
        v.SERVICES.manager, v.SERVICES.fleet = old


@pytest.mark.anyio
async def test_compare_keep_this_one_requires_downloaded_checkpoint_and_sa3_cached_base_model(sim_env, monkeypatch):
    root = sim_env["app"] / "output"
    for name in ("rem-a", "rem-b"):
        rdir = root / name
        wav = "samples/step-000100/p1_s1.wav"
        make_wav(rdir / wav, seconds=1.0)
        (rdir / "remote.json").write_text(
            json.dumps({"instance": 4242, "job": name, "entry": "e1", "send": "s1", "label": "rulz-music-1234"}),
            encoding="utf-8",
        )
        (rdir / "status.json").write_text(json.dumps({
            "state": "done", "step": 100, "steps": 100, "started": 1.0, "updated": 2.0,
            "scores": [{"step": 100, "probe": "p1", "probe_id": "p1", "seed": 1, "path": wav,
                        "style_train": 0.7, "style_held_out": 0.5, "prompt_match": 0.6, "from_start": 0.8, "wer": 0.2}],
            "probe_summary": [{"step": 100, "drift": 0.05, "drift_spread": 0.01, "held_out": 0.5,
                               "held_out_spread": 0.02, "wer_change": 0.0, "wer_change_spread": 0.0,
                               "pq": 7.0, "pq_spread": 0.1, "checkpoint": "checkpoints/checkpoint-000100"}],
        }), encoding="utf-8")
    votes.record(root, {"run": "rem-a", "step": 100}, {"run": "rem-b", "step": 100}, "p1", 1, "a", blind=True)

    # 1. ACE-Step remote run without downloaded checkpoint -> says "download the checkpoints first"
    async with simulate() as user:
        await user.open("/compare")
        await user.should_see("Wins 1  Losses 0  Ties 0", retries=50)
        user.find(marker="keep-rem-a-100").click()
        await user.should_see("download the checkpoints first", retries=50)

    # 2. Stable Audio 3 remote run without downloaded checkpoint -> mentions both checkpoints and base model cache
    (root / "rem-a" / "run_config.json").write_text(
        json.dumps({"family": "stableaudio3", "model": {"variant": "small-music-base"}}), encoding="utf-8"
    )
    info_a = {"path": root / "rem-a", "summary": [{"step": 100, "checkpoint": "checkpoints/checkpoint-000100"}]}
    msg_no_cp = compare_page.keep_refusal(info_a, 100)
    assert msg_no_cp is not None and "download the checkpoints first" in msg_no_cp and "base model" in msg_no_cp

    # 3. Stable Audio 3 remote run WITH downloaded checkpoint, but base model not in this PC's cache -> says so
    ckpt = root / "rem-a" / "checkpoints" / "checkpoint-000100"
    ckpt.mkdir(parents=True)
    (ckpt / "state.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(compare_page, "sa3_base_model_cached", lambda model, variant="small-music-base": False)
    msg_no_base = compare_page.keep_refusal(info_a, 100)
    assert msg_no_base is not None and "base model" in msg_no_base and "cache" in msg_no_base
    async with simulate() as user:
        await user.open("/compare")
        cp = sys.modules["rulzmusic.webui.compare_page"]
        monkeypatch.setattr(cp, "sa3_base_model_cached", lambda model, variant="small-music-base": False)
        await user.should_see("Wins 1  Losses 0  Ties 0", retries=50)
        user.find(marker="keep-rem-a-100").click()
        await user.should_see("base model in this PC's cache", retries=50)


@pytest.mark.anyio
async def test_a_run_going_here_does_not_block_a_send_to_vast_ai(sim_env, monkeypatch):
    st = sim_env["state"]
    st.form.update(dataset=str(sim_env["ds"]), output_root=str(sim_env["app"] / "output"), name="busy-send")
    monkeypatch.setattr(st.jobs, "is_running", lambda: True)
    async with simulate() as user:
        await user.open("/train")
        start_btn = next(iter(user.find(kind=ui.button, content="Start training").elements))
        assert not start_btn.enabled
        user.find(marker="run-on-vast").click()
        await user.should_see("Send to vast.ai", retries=30)
        send_btn = next(iter(user.find(kind=ui.button, content="Send to vast.ai").elements))
        assert send_btn.enabled


@pytest.mark.anyio
async def test_rent_page_and_header_credit_chip_render(sim_env):
    v.WATCH.data = snap(credit=11.44, run=0.53, rest=0.04)

    class FakeMkt:
        def account(self):
            return snap(credit=11.44, run=0.53, rest=0.04)["account"]

        def prefs(self):
            return {}

        def intents(self):
            return []

        def catalog(self):
            return {"gpus": list(mk.FALLBACK_GPUS), "countries": [{"code": "US", "name": "United States"}]}

    v.SERVICES.install(market=FakeMkt(), has_key=True)
    async with simulate() as user:
        await user.open("/rent")
        await user.should_see("Rent GPUs")
        await user.should_see("$11.44 · 20 h left", retries=30)
        await user.should_see("Your instances", retries=30)
        await user.should_see("Filters", retries=30)


@pytest.mark.anyio
@pytest.mark.parametrize("answer,needs", [(True, True), (False, True), (True, False)])
async def test_send_dialog_installs_only_after_the_user_confirms_and_sends_into_the_settings_output_folder(
        sim_env, monkeypatch, answer, needs):
    """Task 3: SendManager.create gets output_root = the settings' output folder (not the parent of the run folder the
    config names) and install=True only for a running instance row with install=True, after the user said yes."""
    st = sim_env["state"]
    out_root = sim_env["tmp"] / "chosen_output"
    st.settings.output_dir = str(out_root)
    # the form's own output_root differs on purpose: the run folder the config names must not decide
    st.form.update(dataset=str(sim_env["ds"]), output_root=str(sim_env["tmp"] / "some_other_place"), name="inst-send")
    calls: list[dict] = []
    asked: list[tuple] = []

    async def fake_confirm(title, message="", *, ok_label="OK", primary=True):
        asked.append((title, message, ok_label))
        return answer

    monkeypatch.setattr(frame, "confirm", fake_confirm)

    class FakeMgr:
        def preview(self, config, root, gpus=1):
            return plan(datasets=[{"name": "ds", "files": 1, "bytes": 1000}])

        def instances(self):
            return [{"id": 77, "status": "running", "gpu_name": "RTX 4090", "num_gpus": 1, "per_hour": 0.45,
                     "dph_total": 0.45, "is_rulz": not needs, "ours": False, "selectable": True, "install": needs,
                     "sends": []}]

        def create(self, job, config, root, *, instance=None, start=False, rent=None, choices=None, after="stop",
                   idle_minutes=None, update=False, shown=None, output_root=None, install=False):
            calls.append({"job": job, "instance": instance, "output_root": output_root, "install": install})
            return {"id": "s1", "job": job}

        def sends(self):
            return []

    class FakeMkt:
        def prefs(self):
            return {}

        def set_prefs(self, **kw):
            saved.append(kw)
            return {}

    saved: list[dict] = []
    v.SERVICES.install(market=FakeMkt(), manager=FakeMgr(), has_key=True)
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="run-on-vast").click()
        await user.should_see("Send to vast.ai", retries=30)
        user.find(kind=ui.button, content="Send to vast.ai").click()
        if needs:
            await user.should_see("Install RulZ Music Trainer on it", retries=40)
            await user.should_see("takes about 10 minutes", retries=40)  # review F2c: the label sentence follows
        else:
            await user.should_see("#77", retries=40)
            await user.should_not_see("Install RulZ Music Trainer on it")
        user.find(marker="vast-instance-77").click()
        await user.should_see(marker="vast-send", retries=30)
        user.find(marker="vast-send").click()
        # the confirmation comes first; declining sends nothing
        if needs:
            assert await wait_until(lambda: len(asked) == 1)
        await asyncio.sleep(0.5)
        if needs and not answer:
            assert calls == []
            return
        assert await wait_until(lambda: len(calls) == 1)
    if needs:
        assert asked[0][1].startswith(v.INSTALL_NOTE) and "takes about 10 minutes" in asked[0][1]
    else:
        assert asked == []  # nothing to install: no question
    assert calls[0]["install"] is needs and calls[0]["instance"] == 77 and calls[0]["job"] == "inst-send"
    # not this app's instance and the choice untouched: its "leave" default is not remembered (GPU check 2026-11-30)
    assert saved and all("after" not in kw for kw in saved)
    assert Path(calls[0]["output_root"]) == out_root
