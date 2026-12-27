"""Phase 6, slice S1 (the relay): runs on vast.ai instances in the new UI. On the demo's fake Fleet
(scripts/demo_runs.py: instance 4242 with a current Trainer answered from a folder, 5150 with an old one) and on
small fakes: status, log, pictures, saved LoRAs and single files through remoterun.Relay; run identity checks;
hostile names, sizes and types; the bounded cache outside the downloads folders; the connection states; the
old-instance fallback; the fail-closed gate over the route table for `fleet:` ids; Stop run and Download now; the
`fleet` and `vast.credit` topics; the canonical id rule between a `fleet:` row and its imported record; key
redaction. Nothing contacts vast.ai, no GPU is used, everything lives in a temporary folder."""
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

import demo_runs  # noqa: E402

from rulztrainer import livereq  # noqa: E402
from rulztrainer.app import api, live, remoterun, runs, security, state  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
PHONE = ("100.64.0.7", 50000)
FAKE_KEY = "a" * 64  # a vast.ai-shaped key (never a real one)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)


def drain(ui):
    fl = ui.relay.fleet()
    for _ in range(50):
        fl.drain()
        with fl.guard:
            if not fl.busy:
                return
        time.sleep(0.01)


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    info = demo_runs.build(root)
    hooks = demo_runs.make_hooks(root, info, patch=monkeypatch, fleet=True)
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set(),
                   timing=live.Timing(hello_timeout=10.0, runs_every=0.05, fleet_every=0.05, credit_every=0.05,
                                      ping_every=0.2))
    ui.relay.spawn = lambda fn: fn()  # (Download now's thread: run at once)
    client = TestClient(app, base_url=BASE, client=HERE)
    return SimpleNamespace(root=root, info=info, hooks=hooks, ui=ui, app=app, client=client,
                           token={security.TOKEN_HEADER: ui.tokens.issue()}, live=info["fleet"]["live"],
                           old=info["fleet"]["old"], fleet=hooks.fleet())


def all_routes(routes):
    """Every route, those of included routers too (FastAPI 0.143 keeps them in an _IncludedRouter)."""
    out = []
    for r in routes:
        inner = getattr(r, "original_router", None)
        if inner is not None:
            out += all_routes(inner.routes)
        elif getattr(r, "path", None):
            out.append(r)
    return out


def get(w, path, **kw):
    return w.client.get("/api/v1" + path, **kw)


def post(w, path, body=None, client=None):
    c = client or w.client
    return c.post("/api/v1" + path, json={} if body is None else body, headers=w.token)


def warm(w, rid):
    """Ask once (the relay's look goes to the lane), wait for the lane, return the second answer."""
    get(w, f"/runs/{rid}/status")
    drain(w.ui)
    return get(w, f"/runs/{rid}/status").json()


# ---------------------------------------------------------------- the demo's live run through the relay


def test_a_live_remote_run_shows_status_log_pictures_and_saved_loras(world):
    st = warm(world, world.live)
    assert st["kind"] == "fleet" and st["state"] == "running" and st["id"] == world.live
    assert st["canonical"] == world.live
    rem = st["remote"]
    assert rem["capability"] == "full" and rem["identity"] == "ok" and rem["connection"] == "live"
    assert rem["trainer"] == "4.100.0" and rem["actions"] == {"stop": True, "download": True}
    assert st["status"]["step"] == 150 and st["status"]["run_id"] == demo_runs.DEMO_REMOTE_RUN_ID
    # the instance's paths are job-relative here; nothing absolute or of the instance's folder reaches the page
    assert all(s.startswith("samples/") for s in st["status"]["samples"])
    assert "folder" not in st["status"] and "files" not in st["status"]
    assert rem["summary"]["step"] == 150 and rem["summary"]["total"] == 400
    log = get(world, f"/runs/{world.live}/log?lines=5").json()
    assert len(log["lines"]) == 5 and log["remote"]["connection"] == "live"
    pics = get(world, f"/runs/{world.live}/pictures").json()
    assert pics["source"] == "remote" and pics["samples"] and pics["probes"]
    url = pics["samples"][0]["images"][0]["url"]
    assert url.startswith("/api/v1/runs/fleet:") and pics["samples"][0]["images"][0]["cached"] is False
    saved = get(world, f"/runs/{world.live}/saved").json()
    names = [f["name"] for g in saved["groups"] for f in g["files"]]
    assert names == [f"{demo_runs.DEMO_REMOTE_JOB}_000100.safetensors"]
    # the Likeness column: the probe record of the file's step (the file is on the instance, its header is not read)
    row = saved["groups"][0]["files"][0]
    at100 = [p for p in st["status"]["probes"] if p.get("step") == 100][0]
    assert (row["step"], row["likeness"], row["likeness_of"]) == (100, round(at100["combined_ema"], 1), None)
    cfg = get(world, f"/runs/{world.live}/config").json()
    assert cfg["config"]["job_name"] == demo_runs.DEMO_REMOTE_JOB


def test_a_remote_picture_comes_pending_then_from_the_cache_with_safe_headers(world):
    warm(world, world.live)
    pics = get(world, f"/runs/{world.live}/pictures").json()
    url = pics["samples"][0]["images"][0]["url"]
    r = world.client.get(url)
    assert r.status_code == 202 and r.json()["error"] == "pending" and r.headers["retry-after"]
    drain(world.ui)
    r = world.client.get(url)
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["content-disposition"].startswith("inline") and ".png" in r.headers["content-disposition"]
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"
    pics = get(world, f"/runs/{world.live}/pictures").json()
    assert pics["samples"][0]["images"][0]["cached"] is True
    # the copy lies in the relay cache, under an opaque name, never in the downloads folder
    cache = world.fleet.home / "relay_cache" / "files"
    kept = os.listdir(cache)
    assert len(kept) == 1 and re.fullmatch(r"[0-9a-f]{40}\.png", kept[0])
    assert not (world.root / "fleet" / demo_runs.DEMO_FLEET_LIVE / demo_runs.DEMO_REMOTE_JOB).exists()


def test_a_remote_lora_is_served_as_a_download(world):
    warm(world, world.live)
    saved = get(world, f"/runs/{world.live}/saved").json()
    url = saved["groups"][0]["files"][0]["url"]
    assert world.client.get(url).status_code == 202
    drain(world.ui)
    r = world.client.get(url)
    assert r.status_code == 200 and r.headers["content-type"] == "application/octet-stream"
    assert r.headers["content-disposition"].startswith("attachment")


@pytest.mark.parametrize("rel", ["status.json", "train.log", "config.yaml", "samples/x.html", "samples/x.svg",
                                 "probes/x.js", "../x.png", "samples/../../x.png", "samples/a/b.png", "x.png",
                                 "probes/clip.mp4", "%2e%2e/x.png", "samples/x.png%00.html"])
def test_the_relay_never_fetches_other_kinds_of_files(world, rel):
    warm(world, world.live)
    calls = world.ui.relay.calls
    r = world.client.get(f"/api/v1/runs/{world.live}/files/{rel}")
    assert r.status_code == 404
    assert world.ui.relay.calls == calls


def test_an_old_instance_shows_the_summary_only_with_a_note(world):
    st = warm(world, world.old)
    rem = st["remote"]
    assert rem["capability"] == "old" and rem["note"] == remoterun.OLD_NOTE and st["status"] is None
    assert rem["summary"]["step"] == 620 and rem["trainer"] == "3.9.2"
    assert get(world, f"/runs/{world.old}/pictures").json()["source"] == "none"
    assert get(world, f"/runs/{world.old}/log").json()["lines"] == []
    remote = world.fleet.connect({"id": demo_runs.DEMO_FLEET_OLD})
    assert world.ui.relay.calls == 0 or not remote.calls  # (no relay job ever went to the old instance)
    r = world.client.get(f"/api/v1/runs/{world.old}/files/samples/step000100_0.png")
    assert r.status_code == 404 and "Update the Trainer" in r.json()["message"]


def test_the_runs_list_has_live_fleet_rows_and_the_topics_carry_their_progress(world):
    listed = {r["id"]: r for r in get(world, "/runs").json()["runs"]}
    row = listed[world.live]
    assert row["kind"] == "fleet" and row["state"] == "running" and row["where"]["place"] == "vast.ai"
    assert row["remote"]["capability"] == "full" and listed[world.old]["remote"]["capability"] == "old"
    assert row["actions"] == {"again": False, "continue": False, "queue_again": False}
    topic = remoterun.fleet_topic(world.ui.relay)
    assert topic["available"] and {i["id"] for i in topic["instances"]} == {4242, 5150}
    assert topic["runs"][world.live]["step"] == 150
    credit = state.credit_topic(world.hooks)
    assert credit["available"] and credit["dollars"] == 23.47 and credit["has_key"] is True


def test_the_runs_rev_ignores_a_fleet_runs_progress(world):
    fl = world.fleet
    key = world.live.split(":", 1)[1]
    before = world.ui.lister.build()["rev"]
    fl.update_run(key, lambda r: r.update(step=151, loss=0.29, modified=time.time()))
    assert world.ui.lister.build()["rev"] == before


# ---------------------------------------------------------------- identity


def test_a_job_folder_holding_another_run_is_never_shown(world):
    job = Path(world.info["fleet"]["instance_dir"]) / "output" / demo_runs.DEMO_REMOTE_JOB
    st = json.loads((job / "status.json").read_text(encoding="utf-8"))
    st["run_id"] = "someone-else-20261201-000000"
    (job / "status.json").write_text(json.dumps(st), encoding="utf-8")
    ans = warm(world, world.live)
    assert ans["status"] is None and ans["remote"]["identity"] == "mismatch"
    assert ans["remote"]["note"] == remoterun.MISMATCH_NOTE
    assert get(world, f"/runs/{world.live}/log").json()["lines"] == []
    r = world.client.get(f"/api/v1/runs/{world.live}/files/samples/step000100_0.png")
    assert r.status_code == 404


def test_a_run_changing_between_the_checks_is_discarded(world):
    """The run id is checked before and after: a run that took the folder while the log was read is not shown."""
    job = Path(world.info["fleet"]["instance_dir"]) / "output" / demo_runs.DEMO_REMOTE_JOB
    remote = world.fleet.remote_for({"id": demo_runs.DEMO_FLEET_LIVE})
    real = remote.agent

    def agent(*args, **kw):
        out = real(*args, **kw)
        if args[0] == "log":
            st = json.loads((job / "status.json").read_text(encoding="utf-8"))
            st["run_id"] = "swapped"
            (job / "status.json").write_text(json.dumps(st), encoding="utf-8")
        return out

    remote.agent = agent
    ans = warm(world, world.live)
    assert ans["status"] is None and ans["remote"]["identity"] == "mismatch"


def test_a_record_without_a_run_id_shows_the_summary_only(world):
    key = world.live.split(":", 1)[1]
    world.fleet.update_run(key, lambda r: r.pop("run_id"))
    ans = warm(world, world.live)
    assert ans["status"] is None and ans["remote"]["identity"] == "unknown"
    assert ans["remote"]["note"] == remoterun.NO_ID_NOTE and world.ui.relay.calls == 0


# ---------------------------------------------------------------- hostile instances (small fakes)


class Done:
    def __init__(self, out=b"", err=b"", code=0):
        self.stdout, self.stderr, self.returncode = out, err, code


class Hostile:
    """An instance answering what a test tells it to."""

    conn = None

    def __init__(self, run_id="r1", job="job"):
        self.run_id, self.job = run_id, job
        self.files = [{"path": f"{job}/samples/step000100_0.png", "size": 10}]
        self.payload = {f"{job}/samples/step000100_0.png": b"\x89PNG\r\n\x1a\n00"}
        self.calls = []
        self.fail = None

    def agent(self, *args, **kw):
        self.calls.append(args)
        if self.fail:
            raise SystemExit(self.fail)
        if args[0] == "job":
            return Done(json.dumps({"run_id": self.run_id, "step": 3, "samples": [], "probes": []}).encode())
        if args[0] == "log":
            return Done(b"line\n")
        if args[0] == "files":
            return Done(json.dumps({"base": "/w/output", "files": self.files}).encode())
        return Done(err=b"no", code=1)


class FakeFleet:
    def __init__(self, home: Path, remote: Hostile, version="4.100.0", pulls=None):
        self.home = home
        self.remote = remote
        self.guard = threading.Lock()
        self.busy = set()
        self.version = version
        self.pulls = pulls or (home.parent / "downloads")
        self.rec = {"key": "1-r1", "instance": 1, "job": remote.job, "run_id": "r1", "state": "running", "step": 3,
                    "total": 10}
        self.inst = {"id": 1, "label": "x", "gpu": "G"}
        self.snap = {"ok": True, "polled": time.time(), "trainer": {"version": version}}
        self.stops = []

    def now(self):
        return time.time()

    def load_run(self, key):
        return dict(self.rec) if key == self.rec["key"] else None

    def runs(self, instance=None, state=None, job=None, group=None):
        return [dict(self.rec)] if (state is None or self.rec["state"] == state) and job in (None, self.rec["job"]) \
            else []

    def read(self):
        return {"instances": {"1": dict(self.inst)}, "queue": {"waiting": [], "active": []}}

    def snapshots(self):
        return {"1": dict(self.snap)}

    def submit(self, iid, lane, mark, func):
        with self.guard:
            if mark in self.busy:
                return False
            self.busy.add(mark)
        try:
            func()
        finally:
            with self.guard:
                self.busy.discard(mark)
        return True

    def remote_for(self, inst):
        return self.remote

    def pull_roots(self):
        return [self.pulls]

    def fetch(self, target, base, files, dest, progress=None):
        for rel in files:
            data = target.payload[rel]
            p = Path(dest).joinpath(*rel.split("/"))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            if progress:
                progress(len(data), 1)

    def stop_run(self, name, kill=False):
        self.stops.append(name)
        return {"state": "stopping"}

    def downloads(self):
        return []

    def downloading(self, key):
        return False

    def pull_now(self, key, kinds):
        return {"fetched": 1, "mb": 0.1}


def relay_for(tmp_path, remote=None, **kw):
    remote = remote or Hostile()
    fl = FakeFleet(tmp_path / "fleet", remote, **kw)
    return remoterun.Relay(lambda: fl), fl


def run_of(relay, fl):
    return runs.FleetRun(f"fleet:{fl.rec['key']}", fl.load_run(fl.rec["key"]), relay)


@pytest.mark.parametrize("path", ["../job/samples/x.png", "/etc/passwd", "job/samples/a\\b.png", "other/samples/x.png",
                                  "job/samples/x\nfoo.png", 7, None])
def test_an_unsafe_name_in_a_listing_refuses_the_whole_listing(tmp_path, path):
    remote = Hostile()
    remote.files = [{"path": path, "size": 10}, *remote.files]
    relay, fl = relay_for(tmp_path, remote)
    state_, _ = relay.request_file(fl.rec, "samples/step000100_0.png")
    assert state_ == "pending"
    assert relay.request_file(fl.rec, "samples/step000100_0.png")[0] == "failed"
    assert not list((fl.home / "relay_cache" / "files").glob("*"))


@pytest.mark.parametrize("size", [-1, "10", 1.5, True, None])
def test_a_bad_size_in_a_listing_refuses_it(tmp_path, size):
    remote = Hostile()
    remote.files[0]["size"] = size
    relay, fl = relay_for(tmp_path, remote)
    relay.request_file(fl.rec, "samples/step000100_0.png")
    assert relay.request_file(fl.rec, "samples/step000100_0.png")[0] == "failed"


def test_a_file_over_its_cap_is_refused_before_anything_is_written(tmp_path):
    remote = Hostile()
    remote.files[0]["size"] = remoterun.IMAGE_MAX_BYTES + 1
    relay, fl = relay_for(tmp_path, remote)
    relay.request_file(fl.rec, "samples/step000100_0.png")
    got = relay.request_file(fl.rec, "samples/step000100_0.png")
    assert got[0] == "refused" and "larger" in got[1]
    assert not any(c[0] == "fetch" for c in remote.calls)


def test_an_instance_sending_more_than_it_listed_is_cut_off(tmp_path):
    remote = Hostile()
    remote.payload[remote.files[0]["path"]] = b"x" * 200_000  # (listed as 10 bytes)
    relay, fl = relay_for(tmp_path, remote)
    relay.file_caps[".png"] = 1000
    relay.request_file(fl.rec, "samples/step000100_0.png")
    assert relay.request_file(fl.rec, "samples/step000100_0.png")[0] == "failed"
    assert not list((fl.home / "relay_cache" / "files").glob("*"))
    assert not list((fl.home / "relay_cache" / "incoming").glob("*"))


def test_the_cache_is_bounded_and_evicts_only_its_own_files(tmp_path):
    remote = Hostile()
    remote.files = [{"path": f"job/samples/step{i:06d}_0.png", "size": 1000} for i in range(6)]
    remote.payload = {f["path"]: b"p" * 1000 for f in remote.files}
    relay, fl = relay_for(tmp_path, remote)
    relay.cache_max_bytes = 3500
    files_dir = fl.home / "relay_cache" / "files"
    files_dir.mkdir(parents=True)
    stranger = files_dir / "keep-me.txt"
    stranger.write_text("not the cache's", encoding="utf-8")
    for i in range(6):
        assert relay.request_file(fl.rec, f"samples/step{i:06d}_0.png")[0] == "pending"
    usage = relay.cache_usage()
    assert usage["files"] == 3 and usage["bytes"] <= 3500
    assert stranger.read_text(encoding="utf-8") == "not the cache's"
    assert relay.cached(fl.rec["key"], "samples/step000005_0.png") is not None
    assert relay.cached(fl.rec["key"], "samples/step000000_0.png") is None
    relay.cache_max_files = 1
    relay.evict()
    assert relay.cache_usage()["files"] == 1 and stranger.exists()


@pytest.mark.parametrize("where", ["same", "inside", "holds"])
def test_a_cache_overlapping_a_downloads_folder_is_off_and_deletes_nothing(tmp_path, where):
    home = tmp_path / "fleet"
    pulls = {"same": home / "relay_cache", "inside": home, "holds": home / "relay_cache" / "files" / "x"}[where]
    relay, fl = relay_for(tmp_path, pulls=pulls)
    pulls.mkdir(parents=True, exist_ok=True)
    precious = pulls / "0123456789abcdef0123456789abcdef01234567.png"
    precious.write_bytes(b"a download")
    assert relay.cache_dirs() is None
    got = relay.request_file(fl.rec, "samples/step000100_0.png")
    assert got[0] == "refused" and "download the run" in got[1]
    relay.evict()
    assert precious.read_bytes() == b"a download"


def test_the_cache_root_defaults_outside_the_real_fleets_downloads(tmp_path):
    vast = Path(os.environ["RULZ_VAST_HOME"])
    import rulz_fleet

    fl = rulz_fleet.Fleet(home=vast / "fleet")
    relay = remoterun.Relay(lambda: fl)
    files, _ = relay.cache_dirs()
    assert files == Path(os.path.abspath(vast / "fleet" / "relay_cache" / "files"))
    for r in fl.pull_roots():
        assert not runs.is_inside(files, Path(os.path.abspath(r)))


# ---------------------------------------------------------------- connection states


def test_connection_states(tmp_path):
    relay, fl = relay_for(tmp_path)
    rec = fl.rec
    relay.kick(rec)
    assert relay.view(rec, kick=False)["connection"] == "live"
    relay.stale_after = 0.0
    time.sleep(0.01)
    v = relay.view(rec, kick=False)
    assert v["connection"] == "stale" and v["stale_since"] is not None
    relay.stale_after = 60.0
    fl.snap["ok"] = False
    relay.forget_read()
    assert relay.view(rec, kick=False)["connection"] == "unreachable"
    fl.snap["ok"] = True
    fl.inst["gone"] = True
    relay.forget_read()
    v = relay.view(rec, kick=False)
    assert v["connection"] == "instance_gone" and v["note"] == remoterun.GONE_NOTE
    fl.inst.pop("gone")
    relay.forget_read()
    fl.rec = {**fl.rec, "instance": 2}
    assert relay.view(fl.rec, kick=False)["connection"] == "instance_gone"


def test_failing_looks_make_a_run_unreachable_with_a_redacted_error_and_back_off(tmp_path):
    remote = Hostile()
    remote.fail = f"ssh: https://console.vast.ai/api/v0/instances/?api_key={FAKE_KEY} refused"
    relay, fl = relay_for(tmp_path, remote)
    relay.kick(fl.rec)
    e = relay.entry(fl.rec["key"])
    assert e["fails"] == 1 and e["next_at"] > time.time()
    assert not relay.kick(fl.rec)  # (backing off)
    relay._runs[fl.rec["key"]]["next_at"] = 0
    relay.kick(fl.rec)
    v = relay.view(fl.rec, kick=False)
    assert v["connection"] == "unreachable"
    assert FAKE_KEY not in json.dumps(v) and "api_key" not in (v["error"] or "")


def test_an_unknown_instance_waits_for_the_fleets_first_look(tmp_path):
    relay, fl = relay_for(tmp_path)
    fl.snap = {}
    v = relay.view(fl.rec)
    assert v["capability"] == "unknown" and v["note"] == remoterun.UNKNOWN_NOTE and relay.calls == 0


@pytest.mark.parametrize("version,cap", [("4.0.0", "full"), ("4.100.0", "full"), ("3.99.9", "old"), ("", "old"),
                                         ("garbage", "old"), (None, "old")])
def test_capability_from_the_snapshots_trainer_version(version, cap):
    assert remoterun.capability({"ok": True, "trainer": {"version": version}}) == cap
    assert remoterun.capability(None) == "unknown"


# ---------------------------------------------------------------- the fail-closed gate


def test_every_route_with_a_run_id_refuses_a_fleet_id_unless_it_opts_in(world):
    """Built from the route table: a route not in REMOTE_ROUTES answers a `fleet:` id exactly as a run that does not
    exist, and asks the relay nothing."""
    calls = world.ui.relay.calls
    checked = 0
    for route in all_routes(world.app.routes):
        path = getattr(route, "path", "")
        if "{run_id}" not in path:
            continue
        for method in sorted(getattr(route, "methods", None) or []):
            if method == "HEAD" or (method, path) in api.REMOTE_ROUTES:
                continue
            url = path.replace("{run_id}", world.live).replace("{path:path}", "samples/x.png")
            url = re.sub(r"\{[^}]+\}", "x", url)
            r = world.client.request(method, url, json={}, headers=world.token)
            assert r.status_code == 404, (method, path, r.status_code)
            assert r.json()["message"] == remoterun.REMOTE_NOTE, (method, path)
            checked += 1
    assert checked >= 10
    assert world.ui.relay.calls == calls


def test_the_allowlist_names_only_routes_that_exist(world):
    table = {(m, r.path) for r in all_routes(world.app.routes) for m in getattr(r, "methods", None) or []}
    assert api.REMOTE_ROUTES <= table


def test_routes_taking_a_run_id_in_the_body_get_nothing_from_the_instance(world):
    """Every route without a run id in its path, asked with the fleet id in each usual body and query field after the
    relay holds data: the relay is never read (view, entry, a file, a look)."""
    warm(world, world.live)
    relay = world.ui.relay
    touched = []
    for name in ("view", "entry", "request_file", "kick", "cached_rels", "download", "stop", "ask"):
        real = getattr(relay, name)
        setattr(relay, name, (lambda real, name: lambda *a, **k: touched.append(name) or real(*a, **k))(real, name))
    fid = world.live
    body = {"ids": [fid], "runs": [fid], "run": fid, "id": fid, "run_id": fid, "a": fid, "b": fid, "left": fid,
            "right": fid, "contestants": [{"run": fid}], "confirm": True}
    query = f"ids={fid}&run={fid}&id={fid}&a={fid}&b={fid}"
    asked = 0
    for route in all_routes(world.app.routes):
        path = getattr(route, "path", "")
        if "{run_id}" in path or not path.startswith("/api/v1/") or "{" in path:
            continue
        if not any(w in path for w in ("runs", "compare", "card", "score", "blind", "tests", "queue")):
            continue
        for method in sorted(getattr(route, "methods", None) or []):
            if method == "HEAD":
                continue
            before = len(touched)
            if method == "GET":
                world.client.get(f"{path}?{query}")
            else:
                world.client.request(method, path, json=body, headers=world.token)
            if (method, path) == ("GET", "/api/v1/runs"):  # (the Runs list: its fleet rows' connection, no data)
                assert set(touched[before:]) <= {"view", "entry"}
                del touched[before:]
            asked += 1
    assert asked >= 10
    assert touched == []


def test_a_relay_job_never_looks_like_a_download_to_the_fleet(tmp_path):
    """The relay's marks on the instance's lane are ("relay", key) and ("relay_file", key, path): the Fleet's own
    download checks (downloading, Download now's refusal, the folder move) look for ("pull" | "pull_states", key)."""
    import rulz_fleet

    fl = rulz_fleet.Fleet(home=tmp_path / "fleet", pulls=tmp_path / "pulls", list_instances=lambda: [])
    key = "1-r1"
    with fl.guard:
        fl.busy.update({("relay", key), ("relay_file", key, "samples/x.png")})
    assert fl.downloading(key) is False
    assert fl.move_blockers() == ""


def test_linux_absolute_paths_of_an_instance_become_job_relative(tmp_path):
    job = "remote-live"
    base = f"/workspace/RulzTrainer/output/{job}"
    raw = {"run_id": "r1", "samples": [f"{base}/samples/step000100_0.png", "/etc/passwd"],
           "saved": [f"{base}/{job}_000100.safetensors", "/root/.ssh/id_rsa"],
           "probes": [{"step": 0, "images": [f"{base}/probes/step000000_face_1.png"]}],
           "states": [f"{base}/state_000100"], "where_it_went": "/workspace/RulzTrainer/secret/place.txt",
           "nested": {"x": ["C:\\Users\\someone\\file.txt"]}}
    out = remoterun.clean(raw, job)
    assert out["samples"] == ["samples/step000100_0.png"]
    assert out["saved"] == [f"{job}_000100.safetensors"] and out["states"] == ["state_000100"]
    assert out["probes"][0]["images"] == ["probes/step000000_face_1.png"]
    text = json.dumps(out)
    assert "/workspace" not in text and "/etc" not in text and "/root" not in text and "Users" not in text


@pytest.mark.parametrize("bad", [{"probes": "x", "samples": 7, "step": {"a": 1}},
                                 {"probes": [1, "a", None, {"images": 5}], "samples": [1, None, {"a": 1}],
                                  "face_scores": "no", "race": "odd", "saved": {"x": 1}},
                                 {"losses": "x", "step_times": [None, "a"], "error": ["x"], "stage": 5}])
def test_a_status_of_odd_types_never_breaks_the_answers(world, bad):
    job = Path(world.info["fleet"]["instance_dir"]) / "output" / demo_runs.DEMO_REMOTE_JOB
    (job / "status.json").write_text(json.dumps({"run_id": demo_runs.DEMO_REMOTE_RUN_ID, **bad}), encoding="utf-8")
    warm(world, world.live)
    for what in ("status", "pictures", "log", "saved"):
        assert get(world, f"/runs/{world.live}/{what}").status_code == 200, what
    for topic in (world.ui.run_status_topic, world.ui.run_log_topic, world.ui.run_images_topic):
        assert isinstance(topic(world.live), dict)


def _tar(members) -> bytes:
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data, kind in members:
            info = tarfile.TarInfo(name)
            if kind == "link":
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
            else:
                info.size = len(data)
            tar.addfile(info, io.BytesIO(data) if kind != "link" else None)
    return buf.getvalue()


@pytest.mark.parametrize("extra", [("../../evil.png", b"x", "file"), ("job/samples/other.png", b"x", "file"),
                                   ("job/samples/step000100_0.png", b"", "link")])
def test_the_single_file_fetch_takes_only_the_listed_member(tmp_path, extra):
    """Fleet.fetch unpacks with rulz_remote.extract(allowed=[the listed file]): an extra member, a link or a `..`
    name is refused (the listed file is the only thing kept, or nothing)."""
    import io

    import rulz_remote

    remote = Hostile()
    relay, fl = relay_for(tmp_path, remote)
    listed = remote.files[0]["path"]
    members = [extra] if extra[2] == "link" else [(listed, b"\x89PNG\r\n\x1a\n00", "file"), extra]

    def fetch(target, base, files, dest, progress=None):
        rulz_remote.extract(io.BytesIO(_tar(members)), Path(dest), progress=progress, allowed=files)

    fl.fetch = fetch
    relay.request_file(fl.rec, "samples/step000100_0.png")
    got = relay.request_file(fl.rec, "samples/step000100_0.png")
    assert not (tmp_path / "evil.png").exists() and not list(tmp_path.rglob("other.png"))
    for p in (fl.home / "relay_cache" / "files").glob("*"):
        assert not p.is_symlink() and p.read_bytes().startswith(b"\x89PNG")
    if extra[2] == "link":
        assert got[0] in ("failed", "refused")


def test_a_fleet_run_has_no_disk_folder_and_no_files_of_its_own(world):
    run = world.ui.resolver.resolve(world.live)
    assert run.disk_folder() is None and not run.list_files() and run.open_file("samples/x.png") is None
    assert run.status() is None and not run.log_tail(5)


# ---------------------------------------------------------------- Stop run and Download now


def stop_spy(world, iid, answer=None):
    """The demo instance's stop, recorded: (args, kwargs) per call; answer(args) -> DemoDone (default: stopping)."""
    remote = world.fleet.remote_for({"id": int(iid)})
    real = remote.agent
    calls = []

    def agent(*args, **kw):
        if args and args[0] == "stop":
            calls.append((args, kw))
            return (answer or (lambda a: demo_runs.DemoDone(out=json.dumps({"state": "stopping",
                                                                             "job": a[2]}))))(args)
        return real(*args, **kw)

    remote.agent = agent
    world.fleet.stop_run = lambda *a, **k: pytest.fail("the stop must not look the run up by name")
    return calls


BODY = {"confirm": True, "job": demo_runs.DEMO_REMOTE_JOB, "instance": 4242}


def test_stop_run_needs_its_confirm_bound_to_a_fresh_read(world):
    phone = TestClient(world.app, base_url=BASE, client=PHONE)
    calls = stop_spy(world, demo_runs.DEMO_FLEET_LIVE)
    path = f"/runs/{world.live}/fleet/stop"
    assert post(world, path, {}, client=phone).status_code == 409
    assert post(world, path, {"confirm": True, "job": "other", "instance": 4242}, client=phone).status_code == 409
    assert post(world, path, {**BODY, "instance": 5150}, client=phone).status_code == 409
    assert calls == []
    r = post(world, path, BODY, client=phone)
    assert r.status_code == 202 and r.json()["ok"] and r.json()["started"]
    assert phone.post("/api/v1" + path, json=BODY).status_code == 401  # (no token: refused)


def test_stop_goes_to_the_confirmed_instance_with_its_job_and_no_retry(world):
    """Fix 2: never Fleet.stop_run(job) (a lookup by job name); the confirmed instance's own route, stop --job."""
    calls = stop_spy(world, demo_runs.DEMO_FLEET_LIVE)
    other = stop_spy(world, demo_runs.DEMO_FLEET_OLD)
    assert post(world, f"/runs/{world.live}/fleet/stop", BODY).status_code == 202
    assert calls == [(("stop", "--job", demo_runs.DEMO_REMOTE_JOB), {"retry": False})] and other == []
    key = world.live.split(":", 1)[1]
    assert world.fleet.load_run(key).get("stopped_by_user") is True
    stop = get(world, f"/runs/{world.live}/status").json()["remote"]["stop"]
    assert stop["state"] == "sent" and stop["reply"] == "stopping"


def test_stop_runs_off_the_request_thread_with_its_outcome_on_the_status(world):
    """Fix 4: 202 at once; remote.stop says sending, then sent; a second stop meanwhile is 409 busy."""
    stop_spy(world, demo_runs.DEMO_FLEET_LIVE)
    pending = []
    world.ui.relay.spawn = pending.append
    assert post(world, f"/runs/{world.live}/fleet/stop", BODY).status_code == 202
    assert get(world, f"/runs/{world.live}/status").json()["remote"]["stop"]["state"] == "sending"
    r = post(world, f"/runs/{world.live}/fleet/stop", BODY)
    assert r.status_code == 409 and r.json()["error"] == "busy"
    pending.pop()()
    assert get(world, f"/runs/{world.live}/status").json()["remote"]["stop"]["state"] == "sent"


def test_stop_run_refuses_an_ended_run_and_an_ambiguous_job_name(world, tmp_path):
    key = world.live.split(":", 1)[1]
    calls = stop_spy(world, demo_runs.DEMO_FLEET_LIVE)
    twin = dict(world.fleet.load_run(key), key="5150-twin", instance=5150, run_id="twin")
    world.fleet.save_run(twin)
    r = post(world, f"/runs/{world.live}/fleet/stop", BODY)
    assert r.status_code == 409 and "Another running run" in r.json()["message"]
    world.fleet.run_path("5150-twin").unlink()
    world.fleet.update_run(key, lambda rec: rec.update(state="done"))
    assert post(world, f"/runs/{world.live}/fleet/stop", BODY).status_code == 409
    assert calls == []


def test_stop_run_errors_are_redacted_and_never_retried(world):
    calls = stop_spy(world, demo_runs.DEMO_FLEET_LIVE, lambda a: demo_runs.DemoDone(
        err=f"vastai said 401 for https://console.vast.ai/api/v0/?api_key={FAKE_KEY}", code=1))
    assert post(world, f"/runs/{world.live}/fleet/stop", BODY).status_code == 202
    stop = get(world, f"/runs/{world.live}/status").json()["remote"]["stop"]
    assert stop["state"] == "refused" and FAKE_KEY not in json.dumps(stop) and len(calls) == 1
    assert world.fleet.load_run(world.live.split(":", 1)[1]).get("stopped_by_user") is None


# ---------------------------------------------------------------- Save now and Sample now


SAYS = livereq.ASKED_FINETUNE  # what the agent there answers


def ask_spy(world, iid, answer=None):
    """The demo instance's ask, recorded, as stop_spy."""
    remote = world.fleet.remote_for({"id": int(iid)})
    real, calls = remote.agent, []

    def agent(*args, **kw):
        if args and args[0] == "ask":
            calls.append((args, kw))
            if isinstance(answer, BaseException):
                raise answer
            return answer or demo_runs.DemoDone(out=json.dumps({"job": args[3], "asked": args[1], "note": SAYS}))
        return real(*args, **kw)

    remote.agent = agent
    return calls


def test_save_now_goes_to_the_runs_instance_once_with_its_outcome_on_the_status(world):
    calls, path = ask_spy(world, demo_runs.DEMO_FLEET_LIVE), f"/runs/{world.live}/fleet/ask"
    phone = TestClient(world.app, base_url=BASE, client=PHONE)
    assert get(world, f"/runs/{world.live}/status").json()["remote"]["ask"] is None
    for body in ({}, {"what": "stop"}, {"what": 1}, []):
        assert post(world, path, body, client=phone).status_code == 400
    assert phone.post("/api/v1" + path, json={"what": "save"}).status_code == 401  # (no token: refused)
    pending = []
    real, world.ui.relay.spawn = world.ui.relay.spawn, pending.append
    assert post(world, path, {"what": "save"}, client=phone).status_code == 202 and calls == []
    ask = get(world, f"/runs/{world.live}/status").json()["remote"]["ask"]
    assert ask["what"] == "save" and ask["state"] == "sending"
    r = post(world, path, {"what": "sample"})
    assert r.status_code == 409 and r.json()["error"] == "busy"
    assert ask["note"] is None  # (nothing is known yet of when it comes)
    pending.pop()()
    assert calls == [(("ask", "save", "--job", demo_runs.DEMO_REMOTE_JOB), {"retry": False})]
    ask = get(world, f"/runs/{world.live}/status").json()["remote"]["ask"]
    assert ask["state"] == "sent" and ask["note"] == SAYS and ask["error"] is None  # the instance's own words
    world.ui.relay.spawn = real
    assert not world.fleet.load_run(world.live.split(":", 1)[1]).get("stopped_by_user")


def test_the_page_promises_nothing_before_the_instance_answered(world):
    """A full fine-tune saves at the end of its cycle; only its instance knows that it is one."""
    ask_spy(world, demo_runs.DEMO_FLEET_LIVE)
    for what in livereq.FILES:
        said = post(world, f"/runs/{world.live}/fleet/ask", {"what": what}).json()["message"]
        assert said == f"{what.capitalize()} now: asking the instance."


@pytest.mark.parametrize("answer", [
    demo_runs.DemoDone(err=f"client_loop: send disconnect: Connection reset by peer api_key={FAKE_KEY}", code=255),
    demo_runs.DemoDone(err="ssh gave no answer within 60 s", code=124), OSError("the pipe is gone")])
def test_a_lost_answer_is_not_a_refusal(world, answer):
    calls = ask_spy(world, demo_runs.DEMO_FLEET_LIVE, answer)
    assert post(world, f"/runs/{world.live}/fleet/ask", {"what": "sample"}).status_code == 202
    ask = get(world, f"/runs/{world.live}/status").json()["remote"]["ask"]
    assert ask["state"] == "unknown" and ask["note"] == livereq.NO_ANSWER and len(calls) == 1
    assert ask["error"] and FAKE_KEY not in json.dumps(ask)


def test_one_that_never_left_this_pc_did_not_arrive(world, monkeypatch):
    def no_route(inst):
        raise RuntimeError("Instance 4242 refused ssh on direct, proxy")

    monkeypatch.setattr(world.fleet, "remote_for", no_route)
    assert post(world, f"/runs/{world.live}/fleet/ask", {"what": "save"}).status_code == 202
    ask = get(world, f"/runs/{world.live}/status").json()["remote"]["ask"]
    assert ask["state"] == "refused" and "refused ssh" in ask["error"] and ask["note"] is None


def test_the_last_ask_is_shown_only_while_the_run_goes(world):
    ask_spy(world, demo_runs.DEMO_FLEET_LIVE)
    assert post(world, f"/runs/{world.live}/fleet/ask", {"what": "save"}).status_code == 202
    status = get(world, f"/runs/{world.live}/status").json()
    assert status["state"] == "running" and status["remote"]["ask"]["what"] == "save"
    world.fleet.update_run(world.live.split(":", 1)[1], lambda rec: rec.update(state="done"))
    world.ui.relay.forget_read()
    status = get(world, f"/runs/{world.live}/status").json()
    assert status["state"] == "finished" and status["remote"]["ask"] is None


def test_what_the_instance_refuses_is_said_without_a_key(world):
    calls = ask_spy(world, demo_runs.DEMO_FLEET_LIVE, demo_runs.DemoDone(
        err=f"This run has no sample prompts. api_key={FAKE_KEY}", code=1))
    assert post(world, f"/runs/{world.live}/fleet/ask", {"what": "sample"}).status_code == 202
    ask = get(world, f"/runs/{world.live}/status").json()["remote"]["ask"]
    assert ask["state"] == "refused" and "no sample prompts" in ask["error"] and FAKE_KEY not in json.dumps(ask)
    world.fleet.update_run(world.live.split(":", 1)[1], lambda rec: rec.update(state="done"))
    assert post(world, f"/runs/{world.live}/fleet/ask", {"what": "save"}).status_code == 409 and len(calls) == 1


def test_what_the_trainer_offers_comes_through_from_the_instance():
    clean = remoterun.clean({"step": 3, "requests": {"save": "", "sample": "No prompts.", "rm": "x"}}, "job")
    assert clean["requests"] == {"save": "", "sample": "No prompts."}
    assert "requests" not in remoterun.clean({"step": 3, "requests": "yes"}, "job")
    assert "requests" not in remoterun.clean({"step": 3, "requests": None}, "job")


# ---------------------------------------------------------------- review fixes 1 and 3


def test_a_huge_answer_is_cut_off_while_it_streams(tmp_path):
    """Fix 1: on a real route (rulz_remote.Remote) the answer is read in pieces and the ssh process killed past the
    cap, before the instance finished sending (here a local stand-in for ssh that writes 64 MB, then a marker)."""
    import rulz_remote

    marker = tmp_path / "finished"
    script = tmp_path / "flood.py"
    script.write_text("import sys\nfor _ in range(1024):\n    sys.stdout.buffer.write(b'x' * 65536)\n"
                      "sys.stdout.flush()\n"
                      f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")

    class LocalRemote(rulz_remote.Remote):
        def __init__(self):
            pass

        def command(self, shell, in_folder=True):
            return [sys.executable, str(script)]

    with pytest.raises(remoterun.RelayError, match="more than"):
        remoterun.Relay._agent(LocalRemote(), "job", "x", "--full", cap=2**20)
    time.sleep(0.5)
    assert not marker.exists()


def test_a_real_route_answer_under_the_cap_comes_through(tmp_path):
    import rulz_remote

    script = tmp_path / "ok.py"
    script.write_text("import sys\nsys.stdin.buffer.read()\nprint('{\"run_id\": \"r1\"}')\n", encoding="utf-8")

    class LocalRemote(rulz_remote.Remote):
        def __init__(self):
            pass

        def command(self, shell, in_folder=True):
            return [sys.executable, str(script)]

    assert json.loads(remoterun.Relay._agent(LocalRemote(), "job", "x", cap=2**20)) == {"run_id": "r1"}


def test_log_lines_and_status_texts_are_redacted_and_unknown_fields_dropped(world):
    """Fix 3: what the instance writes passes testroutes.redact (and long mixed-case keys) on its way to the page."""
    job = Path(world.info["fleet"]["instance_dir"]) / "output" / demo_runs.DEMO_REMOTE_JOB
    token = "Ab3" + "xYz9" * 10
    with open(job / "train.log", "a", encoding="utf-8") as f:
        f.write(f"connecting root@10.1.2.3:2222 api_key={FAKE_KEY} {token}\n")
    st = json.loads((job / "status.json").read_text(encoding="utf-8"))
    st.update(stage=f"uploading with token={FAKE_KEY}", secret_field="hidden?",
              error=f"ssh -p 2222 root@203.0.113.9 failed {token}")
    (job / "status.json").write_text(json.dumps(st), encoding="utf-8")
    ans = warm(world, world.live)
    text = json.dumps(ans) + json.dumps(get(world, f"/runs/{world.live}/log?lines=50").json())
    for bad in (FAKE_KEY, token, "10.1.2.3", "203.0.113.9", "secret_field", "hidden?"):
        assert bad not in text, bad
    assert ans["status"]["step"] == 150 and ans["status"]["samples"]


def test_download_now_runs_in_the_background_and_shows_on_the_status(world):
    pulled = []
    world.fleet.pull_now = lambda key, kinds: pulled.append((key, kinds)) or {"fetched": 3, "mb": 1.5}
    phone = TestClient(world.app, base_url=BASE, client=PHONE)
    assert post(world, f"/runs/{world.live}/fleet/download", {"kinds": ["evil"]}, client=phone).status_code == 400
    assert post(world, f"/runs/{world.live}/fleet/download", {"kinds": ["states", "logs"]}).status_code == 400
    r = post(world, f"/runs/{world.live}/fleet/download", None, client=phone)
    assert r.status_code == 202 and pulled == [(world.live.split(":", 1)[1], remoterun.DOWNLOAD_DEFAULT)]
    dl = get(world, f"/runs/{world.live}/status").json()["remote"]["download"]
    assert dl["state"] == "done" and dl["kinds"] == remoterun.DOWNLOAD_DEFAULT


def test_download_refusals_are_redacted(world):
    def refuse(key, kinds):
        raise RuntimeError(f"Authorization: Bearer {FAKE_KEY}")

    world.fleet.pull_now = refuse
    post(world, f"/runs/{world.live}/fleet/download")
    dl = get(world, f"/runs/{world.live}/status").json()["remote"]["download"]
    assert dl["state"] == "refused" and FAKE_KEY not in json.dumps(dl)


def test_fleet_actions_refuse_other_runs(world):
    rid = world.info["runs"]["finished"]["id"]
    assert post(world, f"/runs/{rid}/fleet/stop", {"confirm": True}).status_code == 404
    assert post(world, f"/runs/{rid}/fleet/download").status_code == 404


# ---------------------------------------------------------------- the canonical id rule


def test_an_ended_fleet_run_with_a_record_goes_by_the_record(world):
    from rulztrainer import history as H

    key = world.live.split(":", 1)[1]
    hist = world.root / "history"
    rec_id = f"vast-{key}"
    cfg = demo_runs.config(demo_runs.DEMO_REMOTE_JOB, world.root / "output", 400)
    demo_runs.keep_record(hist, cfg, rec_id, demo_runs.NOW, {"step": 150, "total": 400, "run_id": rec_id}, "running",
                          folder=None, extra={"source": {"kind": "vast", "key": key, "instance": 4242}, "job_dir": ""})
    assert H  # (history module importable: keep_record uses it)
    world.ui.resolver.reset() if hasattr(world.ui.resolver, "reset") else None
    listed = [r["id"] for r in get(world, "/runs").json()["runs"]]
    assert world.live in listed and f"history:{rec_id}" not in listed  # (running: the fleet row stands for both)
    assert get(world, f"/runs/history:{rec_id}/status").json()["canonical"] == world.live
    assert get(world, f"/runs/{world.live}/status").json()["remote"]["history"] == f"history:{rec_id}"
    world.fleet.update_run(key, lambda r: r.update(state="done", modified=time.time()))
    # (the record was imported while the run ran and still says so: the fleet row stays the run's)
    listed = [r["id"] for r in get(world, "/runs").json()["runs"]]
    assert world.live in listed and f"history:{rec_id}" not in listed
    assert get(world, f"/runs/{world.live}/status").json()["canonical"] == world.live
    demo_runs.keep_record(hist, cfg, rec_id, demo_runs.NOW, {"step": 400, "total": 400, "run_id": rec_id}, "finished",
                          folder=None, extra={"source": {"kind": "vast", "key": key, "instance": 4242}, "job_dir": ""})
    listed = [r["id"] for r in get(world, "/runs").json()["runs"]]
    assert f"history:{rec_id}" in listed and world.live not in listed
    assert get(world, f"/runs/{world.live}/status").json()["canonical"] == f"history:{rec_id}"
    assert get(world, f"/runs/history:{rec_id}/status").json()["canonical"] == f"history:{rec_id}"


# ---------------------------------------------------------------- a run whose instance left the Fleet


def test_a_run_left_running_after_its_instance_left_the_fleet_can_be_forgotten(world):
    """The row said "Running" and "Instance gone" for good: nothing looked at the instance any more, and Forget and
    Remove refuse a run that is still going."""
    key = world.live.split(":", 1)[1]
    with world.fleet.edit() as st:  # (as an earlier version's "Remove from the Fleet" left it)
        st["instances"].pop("4242")
    world.ui.relay.forget_read()
    assert world.fleet.load_run(key)["state"] == "running"
    row = {r["id"]: r for r in get(world, "/runs").json()["runs"]}[world.live]
    assert row["state"] == "stopped" and row["remote"]["connection"] == "instance_gone"
    assert world.fleet.load_run(key)["state"] == "lost"
    st = get(world, f"/runs/{world.live}/status").json()
    assert st["state"] == "stopped" and st["remote"]["actions"] == {"stop": False, "download": False}
    other = world.old.split(":", 1)[1]
    assert world.fleet.load_run(other)["state"] != "lost"  # (its instance is in the Fleet: left as it is)
    r = post(world, f"/fleet/runs/{key}/forget", {"start_key": "press-000001"})
    assert r.status_code == 200 and r.json()["forgot"] == key
    assert world.live not in [r["id"] for r in get(world, "/runs").json()["runs"]]


def test_a_list_read_closes_nothing_while_every_instance_is_in_the_fleet(world):
    key = world.live.split(":", 1)[1]
    called = []
    real = world.fleet.settle_orphans
    world.fleet.settle_orphans = lambda *a, **k: called.append(a) or real(*a, **k)
    for _ in range(3):
        assert {r["id"]: r for r in get(world, "/runs").json()["runs"]}[world.live]["state"] == "running"
        world.ui.relay.forget_read()  # (the records are read again)
    assert called == [] and world.fleet.load_run(key)["state"] == "running"


# ---------------------------------------------------------------- topics, instance mode, rule 5


def test_topics_are_global_and_answer_without_a_fleet(tmp_path):
    assert "fleet" in live.GLOBAL_TOPICS and "vast.credit" in live.GLOBAL_TOPICS
    assert remoterun.fleet_topic(None) == {"available": False}
    h = SimpleNamespace(instance=lambda: None, vast_account=None)
    assert state.credit_topic(h) == {"available": False}
    h = SimpleNamespace(instance=lambda: {"id": 1}, vast_account=lambda: {"account": {"credit": 1}})
    assert state.credit_topic(h)["available"] is False


def test_the_credit_topic_redacts_errors_and_alerts():
    snap = {"account": {"credit": 5.0, "burn": {"per_hour": 1.0, "running": 1, "stopped": 0}, "hours_left": 5},
            "error": f"401 https://console.vast.ai/api/v0/users/current/?api_key={FAKE_KEY}", "at": 1.0, "key": True,
            "alerts": [{"id": 1, "text": f"token {FAKE_KEY}", "at": 1.0}], "stopping": {"12": 1}}
    h = SimpleNamespace(instance=lambda: None, vast_account=lambda: snap)
    out = state.credit_topic(h)
    assert FAKE_KEY not in json.dumps(out) and out["dollars"] == 5.0 and out["stopping"] == [12]


def test_the_relay_is_off_on_an_instance(world, tmp_path, monkeypatch):
    h = world.hooks
    h.instance = lambda: {"id": 4242, "label": "x"}
    app = FastAPI()
    ui = api.mount(app, h, dist_dir=tmp_path / "dist2", names=set())
    assert ui.relay is None
    paths = {r.path for r in all_routes(app.routes)}
    assert "/api/v1/runs/{run_id}/fleet/stop" not in paths and "/api/v1/runs/{run_id}/fleet/download" not in paths
    assert ui.cache.compute["fleet"]() == {"available": False}


def test_the_fleet_ticker_and_the_account_watch_start_with_the_server_not_a_page():
    """Rule 5: they start in app.on_startup (once per process), so they run when only /app/ is open."""
    src = (ROOT / "webui.py").read_text(encoding="utf-8")
    start = src.index("    if VAST_INSTANCE is None:  # this computer looks after the vast.ai instances")
    block = src[start:start + 500]
    assert src.rfind("\ndef ", 0, start) < src.rfind("app.on_startup(sweep_download_tmp)", 0, start)
    assert "fleet_loop" in block and "vastui.start_loops" in block


def test_fleet_errors_in_records_are_redacted_in_rows(world):
    key = world.live.split(":", 1)[1]
    world.fleet.update_run(key, lambda r: r.update(state="failed", error=f"api_key={FAKE_KEY}"))
    row = next(r for r in get(world, "/runs").json()["runs"] if r["id"] == world.live)
    assert FAKE_KEY not in json.dumps(row)


# ---------------------------------------------------------------- second review: stale files, retries, bounds, log


def clocked(tmp_path, remote):
    t = [1000.0]
    fl = FakeFleet(tmp_path / "fleet", remote)
    return remoterun.Relay(lambda: fl, clock=lambda: t[0]), fl, t


def best_remote(size, mtime, data):
    remote = Hostile()
    path = f"{remote.job}/{remote.job}_best.safetensors"
    remote.files = [{"path": path, "size": size, "mtime": mtime}]
    remote.payload = {path: data}
    return remote, path


@pytest.mark.parametrize("change", ["size", "mtime"])
def test_a_cached_file_written_over_on_the_instance_is_fetched_again(tmp_path, change):
    remote, path = best_remote(4, 100, b"old!")
    relay, fl, t = clocked(tmp_path, remote)
    rel = f"{remote.job}_best.safetensors"
    assert relay.request_file(fl.rec, rel)[0] == "pending"
    state_, hit = relay.request_file(fl.rec, rel)
    assert state_ == "cached" and hit.path.read_bytes() == b"old!"
    old_copy = hit.path
    new = b"new!" if change == "mtime" else b"newer"
    remote.payload[path] = new
    remote.files[0].update(size=len(new), mtime=200)
    assert relay.kick(fl.rec)  # (a look: its LoRA listing shows the file changed)
    assert not old_copy.exists()  # (the stale copy is deleted, not only forgotten)
    assert relay.request_file(fl.rec, rel)[0] == "pending"  # (a miss: fetched again)
    state_, hit = relay.request_file(fl.rec, rel)
    assert state_ == "cached" and hit.path.read_bytes() == new


def test_a_refused_file_is_asked_about_again_after_a_while(tmp_path):
    remote = Hostile()
    files = remote.files
    remote.files = []
    relay, fl, t = clocked(tmp_path, remote)
    rel = "samples/step000100_0.png"
    relay.request_file(fl.rec, rel)
    assert relay.request_file(fl.rec, rel)[0] == "refused"
    remote.files = files  # (the file appears on the instance)
    t[0] += remoterun.REFUSED_RETRY - 1
    assert relay.request_file(fl.rec, rel)[0] == "refused"
    t[0] += 2
    assert relay.request_file(fl.rec, rel)[0] == "pending"
    assert relay.request_file(fl.rec, rel)[0] == "cached"


def test_a_mismatch_clears_when_a_later_check_says_ok(tmp_path):
    """A run whose status has no run id yet (its start) or another one is checked again after MISMATCH_RETRY."""
    remote = Hostile(run_id="")
    relay, fl, t = clocked(tmp_path, remote)
    assert relay.kick(fl.rec)
    assert relay.view(fl.rec)["identity"] == "mismatch"
    remote.run_id = "r1"  # (status.json now has the run's id)
    t[0] += remoterun.MISMATCH_RETRY - 1
    assert not relay.kick(fl.rec)
    t[0] += 2
    assert relay.kick(fl.rec)
    assert relay.view(fl.rec)["identity"] == "ok" and relay.entry(fl.rec["key"])["status"]["step"] == 3


class Deep(Hostile):
    def __init__(self):
        super().__init__()
        nested: object = "x"
        for _ in range(50):
            nested = {"a": [nested]}
        self.status = {"run_id": "r1", "step": 3, "deep": nested, "race": {"rows": [{"k": "v" * 10_000}] * 1000},
                       "samples": [f"output/{self.job}/samples/s{i}.png" for i in range(9000)]}

    def agent(self, *args, **kw):
        if args[0] == "job":
            self.calls.append(args)
            return Done(json.dumps(self.status).encode())
        return super().agent(*args, **kw)


def test_a_status_is_bounded_when_read_and_cleaned_once_per_look(tmp_path, monkeypatch):
    remote = Deep()
    relay, fl, t = clocked(tmp_path, remote)
    assert relay.kick(fl.rec)
    kept = relay.entry(fl.rec["key"])["status"]
    depth, v = 0, kept["deep"]
    while isinstance(v, (dict, list)) and v:
        v = v["a"] if isinstance(v, dict) else v[0]
        depth += 1
    assert depth < remoterun.NEST_DEPTH
    assert len(kept["race"]["rows"]) <= remoterun.NEST_ITEMS
    assert all(len(r["k"]) <= remoterun.NEST_STRING for r in kept["race"]["rows"])
    assert len(kept["samples"]) == remoterun.LIST_MAX and kept["samples"][-1].endswith("s8999.png")
    assert len(json.dumps(kept)) < 8 * remoterun.NEST_TOTAL
    calls = []
    real = remoterun.clean
    monkeypatch.setattr(remoterun, "clean", lambda raw, job: calls.append(1) or real(raw, job))
    a = relay.cleaned(fl.rec["key"], fl.rec["job"])
    a["samples"].clear()  # (a caller changing its copy changes nothing kept)
    b = relay.cleaned(fl.rec["key"], fl.rec["job"])
    assert len(calls) == 1 and b["samples"]
    t[0] += remoterun.REFRESH_EVERY + 1
    assert relay.kick(fl.rec)
    relay.cleaned(fl.rec["key"], fl.rec["job"])
    assert len(calls) == 2  # (a new look: cleaned again)


def test_a_log_that_cannot_be_relayed_says_why(tmp_path):
    class BigLog(Hostile):
        def agent(self, *args, **kw):
            if args[0] == "log":  # (a log over the relay's cap: cut off by capped_agent)
                self.calls.append(args)
                return Done(b"x" * (remoterun.LOG_MAX_BYTES + 1))
            return super().agent(*args, **kw)

    relay, fl, t = clocked(tmp_path, BigLog())
    assert relay.kick(fl.rec)
    ans = remoterun.log_answer(run_of(relay, fl), 5)
    assert ans["lines"] == [] and ans["remote"]["connection"] == "live"
    assert "sent more than 2 MB for log" in ans["remote"]["log_error"]
    assert relay.view(fl.rec)["identity"] == "ok"  # (the status still counts)


def test_the_list_row_goes_by_the_fleets_own_looks_not_the_pages(tmp_path):
    """Demo check: a running remote run nobody views (no relay look at all) is live in the list and the fleet topic
    while the Fleet's ticker keeps looking at its instance; stale when the Fleet's last look is old, unreachable when
    it failed, gone with the instance; a relay look that failed after the Fleet's last good one wins."""
    remote = Hostile()
    relay, fl, t = clocked(tmp_path, remote)
    fl.snap["polled"] = t[0] - 5

    def row():
        relay.forget_read()
        return relay.row_remote(fl.rec, {"1": fl.inst})

    assert relay.view(fl.rec, kick=False)["connection"] == "stale"  # (the page's own view: no look yet)
    assert row()["connection"] == "live" and row()["stale_since"] is None
    topic = remoterun.fleet_topic(relay)
    assert topic["runs"][f"fleet:{fl.rec['key']}"]["connection"] == "live"
    fl.snap["polled"] = t[0] - relay.stale_after - 1
    assert row() == {**row(), "connection": "stale", "stale_since": t[0] - relay.stale_after - 1}
    fl.snap.update(polled=t[0] - 30, ok=False)
    assert row()["connection"] == "unreachable" and row()["stale_since"] == t[0] - 30
    fl.snap.update(polled=t[0] - 5, ok=True)
    remote.fail = "ssh: connect to host refused"
    for _ in range(remoterun.UNREACHABLE_FAILS):  # (the page's looks fail after the Fleet's last good look)
        t[0] += relay.backoff_max + 1
        fl.snap["polled"] = t[0] - 5
        relay.forget_read()
        assert relay.kick(fl.rec)
    relay.forget_read()
    assert relay.view(fl.rec, kick=False)["connection"] == "unreachable"
    assert row()["connection"] == "unreachable"  # (the relay tried after the Fleet's last good look)
    t[0] += relay.stale_after + 30  # (the Fleet has not looked since, and its last look is old now)
    got = row()
    assert got["connection"] == "unreachable" and got["stale_since"] == t[0] - relay.stale_after - 30 - 5, got
    t[0] += 10
    fl.snap["polled"] = t[0] - 1  # (the Fleet looked again since, and it worked)
    assert row()["connection"] == "live"
    fl.inst["gone"] = t[0]
    assert row()["connection"] == "instance_gone"


def test_stale_since_is_only_ever_a_good_look(tmp_path):
    """A failed Fleet look keeps the last good one (`polled` is its time, `failed` the failed try); when no look ever
    worked the snapshot is the failure itself, and then there is no good look to name: stale_since is None, on the
    list and on the run page, also after more failed looks."""
    relay, fl, t = clocked(tmp_path, Hostile())

    def row():
        relay.forget_read()
        return relay.row_remote(fl.rec, {"1": fl.inst})

    fl.snap = {"ok": False, "error": "ssh: refused", "instance": 1, "polled": t[0] - 3}  # (the first look failed)
    assert row() == {**row(), "connection": "unreachable", "stale_since": None}
    assert relay.view(fl.rec, kick=False)["stale_since"] is None
    fl.snap = dict(fl.snap, failed=t[0] - 1)  # (another failed look: Fleet.tick marks the kept failure)
    assert row()["stale_since"] is None and relay.view(fl.rec, kick=False)["stale_since"] is None
    good = {"ok": True, "polled": t[0] - 100, "trainer": {"version": "4.100.0"}, "webui_running": True}
    fl.snap = dict(good, ok=False, error="ssh: refused", failed=t[0] - 1)  # (a good look kept after a failure)
    assert row() == {**row(), "connection": "unreachable", "stale_since": t[0] - 100}
    assert relay.view(fl.rec, kick=False)["stale_since"] == t[0] - 100


def test_a_vast_run_removed_from_the_list_does_not_come_back_as_its_fleet_row(world):
    """Remove of a downloaded vast.ai run deletes its record and puts its id on history's hidden list; its Fleet record
    used to bring it back at once as a `fleet:` row ("Instance gone"). Since 4.149.0 it stays out, unless it runs."""
    from rulztrainer import history as H

    rows = get(world, "/runs").json()["runs"]
    ended = [r for r in rows if r["kind"] == "fleet" and r["state"] != "running"]
    going = [r for r in rows if r["kind"] == "fleet" and r["state"] == "running"]
    assert ended and going
    root = Path(world.ui.lister.res.history_root())
    gone_key, live_key = ended[0]["id"].split(":", 1)[1], going[0]["id"].split(":", 1)[1]
    H.delete_runs([H.VAST_PREFIX + gone_key, H.VAST_PREFIX + live_key], root)
    ids = {r["id"] for r in world.ui.lister.build()["runs"]}
    assert ended[0]["id"] not in ids
    assert going[0]["id"] in ids  # (a run going on an instance is shown whatever the list says)


def test_a_vast_run_removed_on_runs_stays_out_when_the_fleet_records_it_again(world):
    """Remove on Runs forgets the Fleet record (POST /fleet/runs/forget) and hides the run from the list: an instance
    that is still up makes the Fleet record the run again at its next look, and the list leaves it out all the same."""
    import uuid

    from rulztrainer import history as H

    rows = get(world, "/runs").json()["runs"]
    ended = next(r for r in rows if r["kind"] == "fleet" and r["state"] != "running")
    key = ended["id"].split(":", 1)[1]
    path = world.fleet.run_path(key)
    kept = path.read_bytes()
    r = post(world, "/fleet/runs/forget", {"keys": [key], "start_key": uuid.uuid4().hex})
    assert r.status_code == 200 and r.json()["forgot"] == [key], r.text
    assert H.VAST_PREFIX + key in H.hidden_vast(Path(world.ui.lister.res.history_root()))
    path.write_bytes(kept)  # (the Fleet's next look records it again)
    assert ended["id"] not in {x["id"] for x in world.ui.lister.build()["runs"]}


def test_a_vast_runs_training_time_reaches_the_page_so_its_charts_can_go_by_time():
    """The run page's Time charts put each step on the run's clock (status `clock`, per racer `clock_racers`). A run
    on an instance lost it: clean() kept only the keys it knew, so Time drew nothing ("The loss chart appears when the
    run starts.") while Steps worked. A clock that is not one is still left out."""
    clock = {"v": 1, "rows": [[0, 0.0, 0.0], [10, 12.5, 13.0], [20, 25.0, 26.5]], "every": 1, "partial": False,
             "shared": False}
    raw = {"step": 20, "losses": [0.5] * 20, "clock": clock, "clock_of": "a",
           "clock_racers": {"a": clock, "b": {"rows": "not rows"}}}
    out = remoterun.clean(raw, "job")
    assert out["clock"]["rows"] == clock["rows"]
    assert out["clock_of"] == "a"
    assert list(out["clock_racers"]) == ["a"] and out["clock_racers"]["a"]["rows"] == clock["rows"]
    for bad in ({"rows": [[5, 1.0, 1.0], [3, 2.0, 2.0]]}, {"rows": []}, ["rows"], "clock"):
        assert "clock" not in remoterun.clean({"step": 1, "clock": bad}, "job")
