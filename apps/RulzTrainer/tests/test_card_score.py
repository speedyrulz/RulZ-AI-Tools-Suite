"""Release 4d, slice 2 (docs/new-ui-contract.md, "Phase 4, release 4d"): the model card and its Hugging Face upload,
and Score sample folders, on the demo (scripts/demo_runs.py: everything under tmp_path; the hub is a fake that records
calls, the real client and saved token are raisers; scoring launches nothing). No GPU, no network."""
import json
import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "scripts"))

import demo_runs  # noqa: E402
import webui  # noqa: E402

from rulztrainer import modelcard as MC  # noqa: E402
from rulztrainer import score_folders as SF  # noqa: E402
from rulztrainer import scoreruns  # noqa: E402
from rulztrainer.app import api, security  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
SENTINEL = "SENTINELq7Wz3TOKENxx9"  # (not hf_-shaped: the literal scrub must catch it, not the pattern)


@pytest.fixture
def demo(tmp_path, monkeypatch):
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("CIVITAI_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    root = (tmp_path / "demo").resolve()
    info = demo_runs.build(root)
    hooks = demo_runs.make_hooks(root, info, patch=monkeypatch)
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set())
    client = TestClient(app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    token = {security.TOKEN_HEADER: ui.tokens.issue()}

    def call(method, path, body=None, ok=(200,)):
        r = client.request(method, "/api/v1" + path, json=body, headers=token)
        assert r.status_code in ok, (method, path, r.status_code, r.text)
        return r

    d = SimpleNamespace(root=root, info=info, hooks=hooks, ui=ui, call=call, client=client, tmp=tmp_path)
    d.run = info["card_run"]
    d.folder = Path(ui.resolver.resolve(d.run).disk_folder())
    return d


def card_body(d, **kw):
    got = d.call("GET", f"/runs/{d.run}/card").json()
    body = {**got["defaults"], "file": got["file"], "confirm": True}
    body.pop("images")
    body.pop("include_scores")
    body.update(title="Kiwi LoRA", repo_file="kiwi_lora.safetensors", trigger_word="kiwitok", license_id="apache-2.0",
                images=[got["pictures"][0]["key"]])
    body.update(kw)
    return body


def write_card(d, **kw):
    return d.call("POST", f"/runs/{d.run}/card", card_body(d, **kw)).json()


def wait_upload(d, jid, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        job = d.call("GET", f"/runs/{d.run}/card/upload/jobs/{jid}").json()["job"]
        if job["state"] != "uploading":
            return job
        time.sleep(0.02)
    raise AssertionError("the upload did not end")


# ================================================================ the card


def test_card_defaults_offer_picture_keys_and_no_paths(demo):
    got = demo.call("GET", f"/runs/{demo.run}/card").json()
    assert got["saved_login"] is False and got["card"] == {"exists": False, "ready": False}
    assert got["file"].endswith(".safetensors") and got["defaults"]["license_id"] in {x["id"] for x in got["licenses"]}
    assert got["pictures"] and got["pictures_at_step"] is True
    for p in got["pictures"]:
        assert not Path(p["key"]).is_absolute() and ".." not in p["key"]
        assert p["url"].startswith("/api/v1/runs/") and "/files/probes/" in p["url"]
    assert str(demo.root) not in json.dumps(got) and str(demo.root).replace("\\", "/") not in json.dumps(got)
    # a picture's thumbnail comes through the run file route
    assert demo.client.get(got["pictures"][0]["url"]).status_code == 200
    demo.call("GET", f"/runs/{demo.run}/card?file=nope.safetensors", ok=(404,))


def test_card_write_replace_lock_and_picture_keys(demo):
    out = write_card(demo)
    names = {f["name"] for f in out["files"]}
    assert "README.md" in names and any(n.endswith(".safetensors") for n in names)
    assert "Kiwi LoRA" in out["readme"] and len(out["manifest_hash"]) == 64
    assert str(demo.root) not in json.dumps(out)
    # an existing card is replaced only when asked
    r = demo.call("POST", f"/runs/{demo.run}/card", card_body(demo), ok=(409,)).json()
    assert r["error"] == "exists"
    write_card(demo, replace_existing=True, title="Kiwi LoRA two")
    assert "Kiwi LoRA two" in (demo.folder / "card" / "README.md").read_text(encoding="utf-8")
    # pictures: keys offered only
    for bad in (["../config.yaml"], [str(demo.folder / "probes" / "x.png")], ["nope.png"]):
        demo.call("POST", f"/runs/{demo.run}/card", card_body(demo, images=bad, replace_existing=True), ok=(400,))
    # the card lock both pages hold: busy -> 409, nothing written
    lock = MC.card_lock(demo.folder)
    assert lock.acquire(blocking=False)
    try:
        r = demo.call("POST", f"/runs/{demo.run}/card", card_body(demo, replace_existing=True), ok=(409,)).json()
        assert r["error"] == "busy"
    finally:
        lock.release()
    demo.call("POST", f"/runs/{demo.run}/card", {**card_body(demo), "confirm": False}, ok=(400,))


def test_card_privacy_refusal_is_redacted(demo):
    secret = "C:\\Users\\someone\\private\\photos"
    r = demo.call("POST", f"/runs/{demo.run}/card", card_body(demo, description=f"made from {secret}"),
                  ok=(400,)).json()
    assert r["error"] == "privacy" and r["problems"] and r["only_job_name"] is False
    assert "someone" not in json.dumps(r) and "Users" not in json.dumps(r)
    assert not (demo.folder / "card" / "card.json").exists()


def test_card_files_only_inside_card(demo):
    write_card(demo)
    r = demo.call("GET", f"/runs/{demo.run}/card/files/README.md")
    assert r.text.startswith("---") and "nosniff" in r.headers.get("x-content-type-options", "")
    for bad in ("../config.yaml", "..%2Fconfig.yaml", "../../demo.json", "nope.md"):
        assert demo.client.get(f"/api/v1/runs/{demo.run}/card/files/{bad}").status_code == 404


def test_classic_write_card_takes_the_same_lock(demo):
    write_card(demo)
    lock = MC.card_lock(demo.folder)
    assert lock.acquire(blocking=False)
    try:
        with pytest.raises(MC.CardBusy):
            MC.write_card(demo.folder, MC.default_options(demo.folder, MC.list_loras(demo.folder)[0]["name"]))
        with pytest.raises(MC.CardBusy):
            MC.upload_card(demo.folder / "card", "demo/new", None, True, confirmed={},
                           api_factory=demo.hooks.hf_api_factory)
    finally:
        lock.release()


# ================================================================ upload


def plan(d, repo="demo/new-repo", private=True, token=SENTINEL, ok=(200,)):
    body = {"repo_id": repo, "private": private}
    if token is not None:
        body["token"] = token
    return d.call("POST", f"/runs/{d.run}/card/upload/plan", body, ok=ok).json()


def upload(d, p, key="press-0001", token=SENTINEL, ok=(202,), **kw):
    body = {"repo_id": p["repo_id"], "private": p["private"], "manifest_hash": p["manifest_hash"], "upload_key": key,
            "confirm": True, **kw}
    if token is not None:
        body["token"] = token
    return d.call("POST", f"/runs/{d.run}/card/upload", body, ok=ok).json()


def test_plan_needs_a_token_without_saved_login_and_creates_nothing(demo):
    write_card(demo)
    r = plan(demo, token=None, ok=(400,))
    assert r["error"] == "token_needed"
    p = plan(demo)
    assert p["will_create"] is True and p["exists"] is False and p["visibility"] is None and p["private"] is True
    assert p["public_warning"] is False and {f["name"] for f in p["files"]} >= {"README.md"}
    assert "civitai.txt" not in {f["name"] for f in p["files"]}
    assert [c[0] for c in demo.hooks.demo_hub.calls] == ["repo_info"]
    e = plan(demo, repo="demo/existing-repo", private=False)
    assert e["exists"] is True and e["visibility"] == "private" and e["readme_replaced"] is True
    p2 = plan(demo, private=False)
    assert p2["public_warning"] is True and p2["manifest_hash"] != p["manifest_hash"]
    plan(demo, repo="not a repo", ok=(400,))


def test_plan_without_a_card_or_a_client(demo):
    r = plan(demo, ok=(409,))
    assert r["error"] == "no_card"
    write_card(demo)
    demo.hooks.hf_api_factory = None
    assert plan(demo, ok=(503,))["error"] == "unavailable"


def test_upload_is_bound_to_the_plan_idempotent_and_one_commit(demo):
    write_card(demo)
    p = plan(demo)
    wrong = {**p, "manifest_hash": "0" * 64}
    r = upload(demo, wrong, key="press-wrong", ok=(409,))
    assert r["error"] == "changed"
    assert not [c for c in demo.hooks.demo_hub.calls if c[0] in ("create_repo", "create_commit")]
    first = upload(demo, p)
    job = wait_upload(demo, first["job"]["id"])
    assert job["state"] == "done" and job["outcome"] == "done" and job["url"].endswith("/demo/new-repo")
    again = upload(demo, p)  # the same press again: the first answer, no second upload
    assert again["repeat"] is True and again["job"]["id"] == first["job"]["id"]
    commits = [c for c in demo.hooks.demo_hub.calls if c[0] == "create_commit"]
    assert len(commits) == 1 and "README.md" in commits[0][2] and "civitai.txt" not in commits[0][2]
    assert upload(demo, {**p, "private": False}, ok=(409,))["error"] == "upload_key_reused"
    # the card changed after the plan -> changed
    write_card(demo, replace_existing=True, title="Changed title")
    assert upload(demo, p, key="press-0002", ok=(409,))["error"] == "changed"
    upload(demo, p, key="press-0003", confirm=False, ok=(400,))


class FailingHub:
    """A hub client whose create_repo or create_commit fails as told; repo_info says the repo is new."""

    def __init__(self, fail_at, status=None, text="boom", made=False):
        self.fail_at, self.status, self.text, self.calls = fail_at, status, text, []
        self.made_anyway = made  # (a failing create_repo that made the repo before its answer was lost)
        self.created = None

    def factory(self, token):
        hub = self

        def fail(where):
            if hub.fail_at == where:
                e = RuntimeError(hub.text)
                if hub.status is not None:
                    e.response = SimpleNamespace(status_code=hub.status)
                raise e

        class Api:
            def repo_info(self, repo_id, **kw):
                hub.calls.append("repo_info")
                fail("info")
                if hub.created is not None:
                    return SimpleNamespace(private=hub.created)
                from huggingface_hub.errors import RepositoryNotFoundError

                raise RepositoryNotFoundError("no such repo", response=SimpleNamespace(status_code=404, headers={},
                                                                                       request=None))

            def create_repo(self, repo_id, private=True, exist_ok=False, **kw):
                hub.calls.append("create_repo")
                assert exist_ok is False
                if hub.made_anyway:
                    hub.created = private
                fail("create")
                hub.created = private

            def create_commit(self, repo_id, operations, **kw):
                hub.calls.append("create_commit")
                fail("commit")

        return Api()


@pytest.mark.parametrize("fail_at,status,made,outcome", [
    ("create", None, False, MC.FAILED_NOTHING),  # unclear, looked up: not there
    ("create", None, True, MC.CREATED_NOTHING),  # unclear, looked up: made
    ("create", 403, False, MC.FAILED_NOTHING),  # refused
    ("create", 409, False, MC.FAILED_NOTHING),  # someone else made it after the plan
    ("commit", 403, False, MC.CREATED_NOTHING),
    ("commit", None, False, MC.MAY_HAVE),
    ("commit", 500, False, MC.MAY_HAVE),
])
def test_upload_outcomes_and_no_retry(demo, fail_at, status, made, outcome):
    write_card(demo)
    hub = FailingHub(fail_at, status, made=made)
    demo.hooks.hf_api_factory = hub.factory
    p = plan(demo)
    job = wait_upload(demo, upload(demo, p)["job"]["id"])
    assert job["state"] == "failed" and job["outcome"] == outcome
    assert hub.calls.count("create_commit") <= 1 and hub.calls.count("create_repo") <= 1  # never retried
    assert fail_at != "create" or "create_commit" not in hub.calls
    # the card lock was let go
    assert MC.card_lock(demo.folder).acquire(blocking=False)
    MC.card_lock(demo.folder).release()


def test_an_upload_that_cannot_start_is_ended_and_may_be_pressed_again(demo):
    write_card(demo)
    p = plan(demo)
    jobs = demo.ui.card_uploads
    real_spawn = jobs.spawn

    def no_thread(fn):
        raise RuntimeError("can't start new thread")

    jobs.spawn = no_thread
    r = demo.client.post(f"/api/v1/runs/{demo.run}/card/upload",
                         json={"repo_id": p["repo_id"], "private": True, "manifest_hash": p["manifest_hash"],
                               "upload_key": "press-spawn1", "confirm": True, "token": SENTINEL},
                         headers={security.TOKEN_HEADER: demo.ui.tokens.issue()})
    assert r.status_code == 500
    (job,) = [jobs.view(j) for j in jobs._jobs]
    assert job["state"] == "failed" and job["outcome"] == MC.FAILED_NOTHING
    assert MC.card_lock(demo.folder).acquire(blocking=False)  # (let go)
    MC.card_lock(demo.folder).release()
    jobs.spawn = real_spawn
    again = upload(demo, p, key="press-spawn1")  # (nothing was kept for the key: it may try again)
    assert wait_upload(demo, again["job"]["id"])["state"] == "done"


def test_an_upload_job_is_looked_up_under_its_own_run(demo):
    write_card(demo)
    jid = upload(demo, plan(demo))["job"]["id"]
    wait_upload(demo, jid)
    demo.call("GET", f"/runs/no-such-run/card/upload/jobs/{jid}", ok=(404,))
    demo.ui.card_uploads._jobs[jid]["run"] = "rec-someone-else"
    demo.call("GET", f"/runs/{demo.run}/card/upload/jobs/{jid}", ok=(404,))


def test_a_local_card_error_is_409_and_a_hub_error_502(demo):
    write_card(demo)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MC, "card_fingerprint", lambda card: (_ for _ in ()).throw(OSError("README.md is locked")))
        assert plan(demo, ok=(409,))["error"] == "no_card"
    demo.hooks.hf_api_factory = FailingHub("info").factory
    assert plan(demo, ok=(502,))["error"] == "hub"


def test_uploads_and_their_keys_are_kept_for_a_day():
    from rulztrainer.app import cardroutes, testroutes

    now = [1000.0]
    jobs = cardroutes.UploadJobs(spawn=lambda fn: None, clock=lambda: now[0])
    first = jobs.add("r", "a/b")["id"]
    for _ in range(cardroutes.JOBS_KEPT + 5):
        jobs.add("r", "a/b")
    assert jobs.view(first) is not None  # (younger than a day: kept past JOBS_KEPT)
    now[0] += testroutes.ANSWERS_KEPT_FOR + 1
    jobs.add("r", "a/b")
    assert jobs.view(first) is None and len(jobs._jobs) == cardroutes.JOBS_KEPT
    keys = testroutes.StartKeys(cap=2, keep_for=testroutes.ANSWERS_KEPT_FOR, clock=lambda: now[0])
    for k in ("key-0001", "key-0002", "key-0003"):
        assert keys.begin(k) is None
        keys.finish(k, {"job": k}, 202)
    assert keys.begin("key-0001") == (202, {"job": "key-0001"})  # (kept: younger than a day)
    now[0] += testroutes.ANSWERS_KEPT_FOR + 1
    assert keys.begin("key-0004") is None
    keys.finish("key-0004", {"job": "key-0004"}, 202)
    assert keys.begin("key-0001") is None and keys.begin("key-0004") == (202, {"job": "key-0004"})


def test_the_typed_token_is_never_kept_logged_or_answered(demo, caplog, capfd, monkeypatch):
    caplog.set_level(logging.DEBUG)
    raised = []
    real_init = security.ApiError.__init__

    def record(self, *a, **k):
        real_init(self, *a, **k)
        raised.append(self)

    monkeypatch.setattr(security.ApiError, "__init__", record)
    write_card(demo)
    answers = []
    p = plan(demo)
    answers.append(json.dumps(p))
    job = wait_upload(demo, upload(demo, p)["job"]["id"])
    answers.append(json.dumps(job))
    # failures whose texts carry the token
    for fail_at in ("info", "create", "commit"):
        hub = FailingHub(fail_at, text=f"401 for token {SENTINEL} on the request")
        demo.hooks.hf_api_factory = hub.factory
        r = demo.client.post(f"/api/v1/runs/{demo.run}/card/upload/plan",
                             json={"repo_id": "demo/other", "private": True, "token": SENTINEL},
                             headers={security.TOKEN_HEADER: demo.ui.tokens.issue()})
        answers.append(r.text)
        if r.status_code == 200:
            u = upload(demo, r.json(), key=f"press-{fail_at}-1")
            answers.append(json.dumps(u))
            answers.append(json.dumps(wait_upload(demo, u["job"]["id"])))
    assert any("<token>" in a for a in answers)  # (a failure text did carry it, scrubbed)
    for a in answers:
        assert SENTINEL not in a
    assert SENTINEL not in caplog.text
    # the errors raised carry no chain to the hub's exception (whose text has the token)
    assert any(e.code == "hub" for e in raised)
    for e in raised:
        seen = e
        while seen is not None:
            assert SENTINEL not in repr(seen) and SENTINEL not in str(seen)
            seen = seen.__cause__ or seen.__context__
        assert e.__cause__ is None and e.__context__ is None
    out, err = capfd.readouterr()
    assert SENTINEL not in out and SENTINEL not in err
    for jid in list(demo.ui.card_uploads._jobs):
        assert SENTINEL not in json.dumps(demo.ui.card_uploads.view(jid))
    assert SENTINEL not in repr(demo.ui.card_upload_keys._done)
    for f in demo.tmp.rglob("*"):
        if f.is_file():
            assert SENTINEL.encode() not in f.read_bytes(), f


# ================================================================ Score sample folders


def make_folder(base: Path, n=3, kind="face") -> Path:
    for i in range(n):
        demo_runs.picture(base / f"step{(i + 1) * 100:06d}_{kind}_1.png", i)
    return base


def test_score_check_folders_and_refusals(demo, tmp_path):
    good = make_folder(tmp_path / "typed results")
    empty = tmp_path / "empty"
    empty.mkdir()
    a_file = good / "step000100_face_1.png"
    out = demo.call("POST", "/compare/score-folders/check", {
        "runs": [demo.run], "folders": [{"path": str(good)}, {"path": str(empty)}, {"path": str(a_file)},
                                        {"path": str(tmp_path / "missing")}], "gpu": "cpu"}).json()
    rows = out["runs"]
    assert rows[0]["source"] == "run" and rows[0]["path"] is None and rows[0]["ok"] and rows[0]["face"] > 0
    assert rows[1]["path"] == str(good) and rows[1]["ok"] and rows[1]["pictures"] == 3 and rows[1]["steps"] == 3
    assert rows[2]["reason"].startswith("No pictures") and rows[3]["reason"] == "Not a folder."
    assert rows[4]["reason"] == "Not a folder on this PC."
    assert out["refs"]["face"] == 1 and out["ok"] is False and len(out["refusals"]) == 3
    assert out["gpu"] == {"device": "cpu", "free": True, "held_by": None}
    assert str(demo.root) not in json.dumps(out)
    # typed paths: absolute only; the results folder refused; gpu from the list
    demo.call("POST", "/compare/score-folders/check", {"folders": [{"path": "relative\\x"}]}, ok=(400,))
    res = demo.call("POST", "/compare/score-folders/check",
                    {"folders": [{"path": str(demo.root / "output" / "_compare")}]}).json()
    assert "scoring results" in res["runs"][0]["reason"]
    demo.call("POST", "/compare/score-folders/check", {"runs": [demo.run], "gpu": "cuda:0"}, ok=(400,))
    demo.call("POST", "/compare/score-folders/check", {}, ok=(400,))


def test_score_check_bounds_the_walk(demo, tmp_path, monkeypatch):
    from rulztrainer.app import scoreroutes

    monkeypatch.setattr(scoreroutes, "ENTRIES_MAX", 2)
    big = make_folder(tmp_path / "big", n=5)
    out = demo.call("POST", "/compare/score-folders/check", {"folders": [{"path": str(big)}],
                                                              "refs": {"from": demo.run}}).json()
    assert "More than" in out["runs"][0]["reason"]


def test_score_start_list_get_and_the_demo_result(demo):
    done = demo.call("GET", f"/compare/score-folders/{demo.info['score_run']}").json()
    assert done["state"] == "done" and done["summary"] and done["by_step"] and done["workbook"]
    assert str(demo.root) not in json.dumps(done)
    wb = demo.client.get(done["workbook"])
    assert wb.status_code == 200 and wb.content[:2] == b"PK"
    body = {"runs": [demo.run], "gpu": "cpu", "start_key": "score-0001", "confirm": True}
    started = demo.call("POST", "/compare/score-folders", body).json()
    rid = started["id"]
    assert scoreruns.ID_RE.match(rid) and (demo.root / "output" / "_compare" / rid / "run.json").is_file()
    meta = json.loads((demo.root / "output" / "_compare" / rid / "run.json").read_text(encoding="utf-8"))
    assert meta["runs"][0][1].endswith("probes") and meta["device"] == "cpu" and meta["pid"] == os.getpid()
    assert demo.call("POST", "/compare/score-folders", body).json()["repeat"] is True
    assert demo.call("POST", "/compare/score-folders", {**body, "gpu": "cpu", "face_weight": 50},
                     ok=(409,)).json()["error"] == "start_key_reused"
    one = demo.call("GET", f"/compare/score-folders/{rid}").json()
    assert one["state"] == "failed" and "Demo" in one["error"]  # (the demo's launch runs nothing)
    listed = demo.call("GET", "/compare/score-folders").json()
    assert rid in [r["id"] for r in listed["runs"]] and listed["live"] is None
    demo.call("GET", "/compare/score-folders/sf-nope", ok=(404,))
    assert demo.call("POST", f"/compare/score-folders/{rid}/stop", {"confirm": True}, ok=(409,)).json()["error"] \
        == "state"


def live_run(root: Path, device="cuda:0", rid="sf20261211-120000-abcd") -> Path:
    import psutil

    d = root / rid
    d.mkdir(parents=True, exist_ok=True)
    scoreruns.write_json(d / "run.json", {"id": rid, "created": time.time(), "device": device, "pid": os.getpid(),
                                          "pid_created": psutil.Process(os.getpid()).create_time()})
    scoreruns.write_json(d / "status.json", {"state": "scoring", "text": "Faces: 3 of 9", "frac": 0.3})
    return d


def test_a_scoring_run_holds_its_gpu_for_every_start(demo, monkeypatch):
    root = demo.root / "output" / "_compare"
    assert webui.sf_holder_text() is None and webui.sf_busy_gpus(["cuda:0"]) == {}
    d = live_run(root)
    assert webui.sf_busy_gpus(["cuda:0", "cuda:1"]) == {"cuda:0": scoreruns.REASON}
    assert "Score sample folders run" in webui.sf_holder_text()
    # the tester and intruder reduction see it
    assert "cuda:0" in webui.lt_local_busy(["cuda:0"]) and "cuda:0" in webui.it_held_gpus(["cuda:0"])
    # training's Start: one of its checks
    cfg = webui.TrainConfig(job_name="x", output_dir=str(demo.root / "output"))
    texts = list(webui.start_checks(cfg, guard=True))
    assert any("Score sample folders" in t for t in texts)
    # another scoring start is refused (any device), and the check says the GPU is held
    out = demo.call("POST", "/compare/score-folders", {"runs": [demo.run], "start_key": "score-held1",
                                                       "confirm": True}, ok=(409,)).json()
    assert "still going" in out["message"]
    chk = demo.call("POST", "/compare/score-folders/check", {"runs": [demo.run]}).json()
    assert chk["gpu"]["free"] is False and chk["ok"] is False
    # stop: STOP in its folder
    assert demo.call("POST", f"/compare/score-folders/{d.name}/stop", {"confirm": True}).json()["id"] == d.name
    assert (d / "STOP").is_file()
    # a CPU run holds no GPU, but is still one at a time
    scoreruns.write_json(d / "run.json", {**json.loads((d / "run.json").read_text(encoding="utf-8")), "device": "cpu"})
    assert webui.sf_busy_gpus(["cuda:0"]) == {} and webui.sf_holder_text() is None
    assert webui.sf_refusal("cpu") is not None
    # ended: holds nothing
    scoreruns.write_json(d / "status.json", {"state": "done"})
    assert webui.sf_refusal("cpu") is None


def test_the_queue_waits_for_a_scoring_run(demo, monkeypatch):
    seen = []
    monkeypatch.setattr(webui, "lt_live_test", lambda *a, **k: None)  # (the demo's queued LoRA test aside)
    monkeypatch.setattr(webui, "reattach_job", lambda *a, **k: None)
    monkeypatch.setattr(webui, "_running", lambda: False)
    monkeypatch.setattr(webui.QUEUE, "advance", lambda busy, start: seen.append(busy) or None)
    webui._queue_tick_locked()
    live_run(demo.root / "output" / "_compare")
    webui._queue_tick_locked()
    assert seen == [False, True]


def test_scoring_does_not_start_on_a_held_gpu(demo, monkeypatch):
    # the demo's queued LoRA test (devices cuda:0) holds cuda:0
    assert "LoRA test" in webui.sf_refusal("cuda:0")
    monkeypatch.setattr(webui, "lt_current_job_gpus", lambda gpus: {"cuda:1": "the training job uses it"})
    assert "busy" in webui.sf_refusal("cuda:1") and webui.sf_refusal("cuda:2") is None
    assert webui.sf_refusal("cpu") is None
    monkeypatch.setattr(webui, "lt_current_job_gpus", lambda gpus: {})
    monkeypatch.setattr(webui, "it_busy_gpus", lambda gpus, root=None: {"cuda:1": "intruder reduction uses it"})
    assert "busy" in webui.sf_refusal("cuda:1")


def test_a_pid_less_run_counts_live_for_the_grace(tmp_path):
    d = tmp_path / "sf20261211-120000-0000"
    d.mkdir()
    scoreruns.write_json(d / "run.json", {"created": time.time(), "pid": None, "device": "cuda:0"})
    assert scoreruns.live(tmp_path) == d.name
    scoreruns.write_json(d / "run.json", {"created": time.time() - scoreruns.START_GRACE - 5, "pid": None})
    assert scoreruns.live(tmp_path) is None
    scoreruns.write_json(d / "run.json", {"created": time.time(), "pid": 999999, "pid_created": 1.0})
    assert scoreruns.state_of(d) == "failed"  # (its process is gone)


def test_a_run_holds_from_its_folder_on_and_unreadable_files_never_make_it_failed(tmp_path, monkeypatch):
    import psutil

    now = time.time()
    d = tmp_path / "sf20261211-120000-00aa"
    d.mkdir()
    # just made, nothing written yet: queued, holds every GPU (device unknown)
    assert scoreruns.state_of(d, now) == "queued"
    assert scoreruns.busy_gpus(["cuda:0", "cuda:1"], tmp_path, now) == {"cuda:0": scoreruns.REASON,
                                                                        "cuda:1": scoreruns.REASON}
    assert "cannot be read" in scoreruns.holder_text(tmp_path, now)
    # run.json without a pid yet, the process already wrote its own pid: live through the status file's pid
    me = psutil.Process(os.getpid())
    scoreruns.write_json(d / "run.json", {"created": now - scoreruns.START_GRACE - 50, "pid": None, "device": "cuda:1"})
    scoreruns.write_json(d / "status.json", {"state": "loading", "pid": os.getpid(), "pid_created": me.create_time(),
                                             "updated": now})
    assert scoreruns.state_of(d, now) == "loading"
    assert scoreruns.busy_gpus(["cuda:0", "cuda:1"], tmp_path, now) == {"cuda:1": scoreruns.REASON}
    # a status file being replaced (unreadable): read again, then live, never failed
    (d / "status.json").write_text('{"state": "scor', encoding="utf-8")
    scoreruns.write_json(d / "run.json", {"created": now, "pid": None, "device": "cuda:1"})
    assert scoreruns.state_of(d, now + scoreruns.START_GRACE + 5) == "loading"
    # ... but not for ever
    assert scoreruns.state_of(d, now + scoreruns.STALE_AFTER + 60) == "failed"
    # an unreadable run.json: live, and its device unknown holds every GPU
    (d / "run.json").write_text("{", encoding="utf-8")
    scoreruns.write_json(d / "status.json", {"state": "scoring", "pid": os.getpid(), "pid_created": me.create_time()})
    assert scoreruns.state_of(d, now) == "scoring"
    assert scoreruns.busy_gpus(["cuda:2"], tmp_path, now) == {"cuda:2": scoreruns.REASON}


def test_a_pid_without_a_create_time_is_checked_by_when_it_started(tmp_path, monkeypatch):
    import psutil

    from rulztrainer import loratest

    d = tmp_path / "sf20261211-120000-00bb"
    d.mkdir()
    mine = psutil.Process(os.getpid()).create_time()
    # our pid, no create time recorded, and the run is from long after this process started: a reused pid
    scoreruns.write_json(d / "run.json", {"created": mine + 3600, "pid": os.getpid(), "pid_created": None,
                                          "device": "cuda:0"})
    assert scoreruns.state_of(d, mine + 3700) == "failed"
    # the run's process started right after the run was made: its own
    scoreruns.write_json(d / "run.json", {"created": mine - 1, "pid": os.getpid(), "pid_created": None,
                                          "device": "cuda:0"})
    assert scoreruns.state_of(d, mine + 10) == "queued"
    # no psutil (Windows without it: pid_alive says alive): live while it changes, failed once quiet past STALE_AFTER
    monkeypatch.setattr(loratest, "pid_alive", lambda pid, created=None: True)
    monkeypatch.setattr(scoreruns, "_created_of", lambda pid: None)
    scoreruns.write_json(d / "status.json", {"state": "scoring", "pid": 4242, "updated": time.time()})
    scoreruns.write_json(d / "run.json", {"created": time.time(), "pid": 4242, "device": "cuda:0"})
    assert scoreruns.state_of(d) == "scoring"
    assert scoreruns.state_of(d, time.time() + scoreruns.STALE_AFTER + 60) == "failed"


def test_a_launch_that_fails_is_not_a_start_and_one_that_breaks_is_kept(demo, monkeypatch):
    body = {"runs": [demo.run], "gpu": "cpu", "confirm": True}
    sc = demo.hooks.scorer
    real_start = sc.start
    launches = []

    def refused_launch(folder, cmd, base=None):
        launches.append(folder)
        raise FileNotFoundError("python is not there")

    sc.start = lambda spec, recheck=None: webui.sf_start(spec, demo.root / "output" / "_compare", refused_launch,
                                                         None, recheck)
    r = demo.call("POST", "/compare/score-folders", {**body, "start_key": "score-fail1"}, ok=(409,)).json()
    assert r["error"] == "refused" and "could not be launched" in r["message"]
    assert scoreruns.state_of(launches[0]) == "failed"
    # not kept: the same press may try again once the launch works
    sc.start = real_start
    again = demo.call("POST", "/compare/score-folders", {**body, "start_key": "score-fail1"}).json()
    assert again["repeat"] is False and again["id"]

    def broken_launch(folder, cmd, base=None):
        raise RuntimeError("the launcher broke half way")

    sc.start = lambda spec, recheck=None: webui.sf_start(spec, demo.root / "output" / "_compare", broken_launch,
                                                         None, recheck)
    r = demo.call("POST", "/compare/score-folders", {**body, "start_key": "score-brk01"}, ok=(502,)).json()
    assert r["error"] == "unknown" and r["id"] and "may have started" in r["message"]
    sc.start = real_start
    kept = demo.call("POST", "/compare/score-folders", {**body, "start_key": "score-brk01"}, ok=(502,)).json()
    assert kept["repeat"] is True and kept["id"] == r["id"]  # (no second start)


def test_the_start_asks_again_under_the_lock_and_bounds_the_command(demo, tmp_path, monkeypatch):
    typed = make_folder(tmp_path / "typed")
    body = {"runs": [demo.run], "folders": [{"path": str(typed)}], "gpu": "cpu", "confirm": True}
    sc = demo.hooks.scorer
    real_start = sc.start

    def start_after_the_folder_went(spec, recheck=None):
        import shutil

        shutil.rmtree(typed)  # (between the check and the start lock)
        return real_start(spec, recheck)

    sc.start = start_after_the_folder_went
    r = demo.call("POST", "/compare/score-folders", {**body, "start_key": "score-gone1"}, ok=(409,)).json()
    assert "is gone" in r["message"]
    # a training run started meanwhile in a typed folder
    typed = make_folder(tmp_path / "job folder")
    body = {"folders": [{"path": str(typed)}], "refs": {"from": demo.run}, "gpu": "cpu", "confirm": True}
    from rulztrainer.app import jobs as app_jobs

    real_job = demo.hooks.job
    with pytest.MonkeyPatch.context() as mp:
        def start_after_training_began(spec, recheck=None):
            demo.hooks.job = SimpleNamespace(job_dir=str(typed))
            mp.setattr(app_jobs, "running", lambda job=None: True)
            return real_start(spec, recheck)

        sc.start = start_after_training_began
        r = demo.call("POST", "/compare/score-folders", {**body, "start_key": "score-live1"}, ok=(409,)).json()
        assert "training run that started meanwhile" in r["message"]
    demo.hooks.job = real_job
    sc.start = real_start
    # the run's folder cannot be written: not started, not kept
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(scoreruns, "write_json", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
        r = demo.call("POST", "/compare/score-folders", {"runs": [demo.run], "gpu": "cpu", "confirm": True,
                                                         "start_key": "score-disk1"}, ok=(409,)).json()
    assert "could not be written" in r["message"]
    monkeypatch.setattr(webui, "SF_COMMAND_MAX", 50)
    r = demo.call("POST", "/compare/score-folders", {"runs": [demo.run], "gpu": "cpu", "confirm": True,
                                                     "start_key": "score-long1"}, ok=(409,)).json()
    assert "command line" in r["message"]


def test_references_default_from_the_first_scorable_run_and_are_bounded(demo, tmp_path, monkeypatch):
    from rulztrainer.app import scoreroutes

    # an unknown refs.from is a bad request, not "no references"
    demo.call("POST", "/compare/score-folders/check", {"runs": [demo.run], "refs": {"from": "rec-nope"}}, ok=(400,))
    # a picked run that cannot be scored is not where the references come from
    out = demo.call("POST", "/compare/score-folders/check", {"runs": ["rec-nope", demo.run]}).json()
    assert out["refs"]["from"] == demo.ui.resolver.resolve(demo.run).canonical
    monkeypatch.setattr(scoreroutes, "REFS_TOTAL_MAX", 0)
    out = demo.call("POST", "/compare/score-folders/check", {"runs": [demo.run]}).json()
    assert any("references" in r and "one folder" in r for r in out["refusals"]) and out["ok"] is False


def test_a_records_network_references_are_never_looked_up(demo, monkeypatch):
    """References a run's record names (it may come from an instance) that are network paths are not touched: on
    Windows a lookup can reach the host over SMB and hand it the person's credentials."""
    from rulztrainer.app import scoreroutes

    run = demo.ui.resolver.resolve(demo.run)
    unc = "\\\\evil-host\\share\\face.png"
    rec = run.record
    key = "config_all" if isinstance(rec.get("config_all"), dict) else "config"
    monkeypatch.setitem(rec, key, {**(rec.get(key) or {}),
                                   "face_refs": [unc, "//evil-host/share/b.png", "\\??\\UNC\\evil-host\\s\\c.png",
                                                 "\\\\?\\UNC\\evil-host\\s\\d.png", "\\evil-host\\e.png"],
                                   "body_refs": []})
    real_exists = Path.exists

    def guarded(self, *a, **k):
        assert "evil-host" not in str(self), "a network path from a record was looked up"
        return real_exists(self, *a, **k)

    monkeypatch.setattr(Path, "exists", guarded)
    monkeypatch.setattr(demo.ui.resolver, "resolve", lambda rid, _r=demo.ui.resolver.resolve: (
        run if rid == demo.run else _r(rid)))
    out = demo.call("POST", "/compare/score-folders/check", {"runs": [demo.run], "refs": {"from": demo.run}}).json()
    assert any("5 reference(s)" in m and "not looked up" in m for m in out["refs"]["missing"])
    assert "evil-host" not in json.dumps(out)
    assert scoreroutes.record_network_path(unc)
    if os.name == "nt":
        assert not scoreroutes.record_network_path("C:\\x\\face.png")
        assert scoreroutes.record_network_path("\\??\\C:\\x.png") and scoreroutes.record_network_path("x\\face.png")


def link_dir(target: Path, link: Path) -> None:
    """A link to a folder: a symlink, else (Windows without the right to make one) a junction; skips the test when
    neither can be made."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except (OSError, NotImplementedError):
        pass
    try:
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    except (ImportError, OSError, AttributeError):
        pytest.skip("neither a symlink nor a junction can be made here")


def test_typed_folders_are_resolved_once_and_walked_as_the_scoring_walks(demo, tmp_path):
    real = make_folder(tmp_path / "real pictures")
    inner = make_folder(tmp_path / "elsewhere", n=4)
    link = tmp_path / "link to pictures"
    link_dir(real, link)
    link_dir(inner, real / "linked inner")
    out = demo.call("POST", "/compare/score-folders/check", {"folders": [{"path": str(link)}]}).json()
    row = out["runs"][0]
    assert row["ok"] and row["pictures"] == 3  # (the link inside is not followed)
    assert {p.name for p in SF.picture_files(link)} == {p.name for p in SF.picture_files(real)}
    assert len(SF.collect("x", link)) == 3


def test_a_run_folder_that_leads_out_of_the_results_is_no_run(demo, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    scoreruns.write_json(outside / "run.json", {"created": time.time(), "pid": None, "device": "cuda:0"})
    (outside / "likeness_runs.xlsx").write_bytes(b"PK")
    rid = "sf20261211-130000-0ffe"
    link_dir(outside, demo.root / "output" / "_compare" / rid)
    demo.call("GET", f"/compare/score-folders/{rid}", ok=(404,))
    assert demo.client.get(f"/api/v1/compare/score-folders/{rid}/workbook").status_code == 404
    demo.call("POST", f"/compare/score-folders/{rid}/stop", {"confirm": True}, ok=(404,))
    assert not (outside / "STOP").exists()
    assert rid not in [d.name for d in scoreruns.run_dirs(demo.root / "output" / "_compare")]


def test_a_stop_asked_while_loading_is_said_and_checked_before_the_models_load(demo, tmp_path, monkeypatch):
    d = live_run(demo.root / "output" / "_compare", device="cpu")
    scoreruns.write_json(d / "status.json", {"state": "loading", "text": "Loading the face scorer"})
    demo.call("POST", f"/compare/score-folders/{d.name}/stop", {"confirm": True})
    got = demo.call("GET", f"/compare/score-folders/{d.name}").json()
    assert got["stopping"] is True and got["text"] == "Stopping after loading..."
    # the CLI looks for STOP before it loads anything
    folder = make_folder(tmp_path / "r")
    monkeypatch.setattr(SF, "score", lambda *a, **k: pytest.fail("loaded after a stop"))
    stop = tmp_path / "STOP"
    stop.write_text("stop", encoding="utf-8")
    status = tmp_path / "status.json"
    assert SF.main(["--face-refs", str(folder), "--run", f"x={folder}", "--status", str(status), "--stop-file",
                    str(stop), "--out", str(tmp_path / "o.xlsx")]) == 3
    st = json.loads(status.read_text(encoding="utf-8"))
    assert st["state"] == "stopped" and st["pid"] == os.getpid() and "pid_created" in st


def test_the_classic_scoring_claims_the_gpu(demo):
    why, token = webui.sf_claim("cuda:1")  # (cuda:0: the demo's queued LoRA test)
    assert why is None and token
    try:
        assert webui.sf_busy_gpus(["cuda:0", "cuda:1"]) == {"cuda:1": scoreruns.REASON}
        assert "classic page" in webui.sf_holder_text()
        assert webui.sf_claim("cpu")[0] is not None
        out = demo.call("POST", "/compare/score-folders", {"runs": [demo.run], "start_key": "score-claim1",
                                                           "confirm": True}, ok=(409,)).json()
        assert "classic" in out["message"]
        assert scoreruns.release("not-the-owner") is False and webui.sf_holder_text() is not None
    finally:
        scoreruns.release(token)
    assert webui.sf_holder_text() is None


def test_the_classic_claim_is_let_go_when_the_scoring_ends_not_when_the_page_goes(demo):
    import asyncio
    import threading

    gate, started = threading.Event(), threading.Event()

    def work():
        started.set()
        gate.wait(10)
        return "scored"

    async def page():  # (the button's coroutine, cancelled as a closed tab would)
        task = asyncio.ensure_future(asyncio.wrap_future(webui.sf_classic_score("cuda:1", work)))
        await asyncio.get_running_loop().run_in_executor(None, started.wait, 10)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(page())
    assert scoreruns.claimed() is not None  # still scoring: still held
    gate.set()
    end = time.time() + 10
    while scoreruns.claimed() is not None and time.time() < end:
        time.sleep(0.02)
    assert scoreruns.claimed() is None
    # a refusal comes back as a result, and nothing is claimed
    why, token = webui.sf_claim("cuda:1")
    try:
        fut = webui.sf_classic_score("cuda:2", lambda: "never")
        assert fut.result(10)[0] == "refused"
    finally:
        scoreruns.release(token)
    # work's error is the future's, and the claim is let go
    fut = webui.sf_classic_score("cuda:1", lambda: (_ for _ in ()).throw(ValueError("no faces")))
    with pytest.raises(ValueError):
        fut.result(10)
    assert scoreruns.claimed() is None


def test_the_cli_status_file_done_stopped_failed(tmp_path, monkeypatch):
    folder = make_folder(tmp_path / "r")
    status, stop = tmp_path / "status.json", tmp_path / "STOP"

    def fake_score(face, body, base, runs, models, device, prov, gold, pattern, progress=None):
        progress("Faces: 1 of 2", 0.5)
        return {"pictures": [], "refs": {}, "runs": [n for n, _ in runs], "baseline": False}

    monkeypatch.setattr(SF, "score", fake_score)
    monkeypatch.setattr(SF, "export", lambda result, out, fw: Path(out))
    monkeypatch.setattr(SF, "summary_lines", lambda result, fw: ["run face", "demo 50"])
    args = ["--face-refs", str(folder), "--run", f"demo={folder}", "--out", str(tmp_path / "o.xlsx"),
            "--status", str(status), "--stop-file", str(stop)]
    assert SF.main(args) == 0
    st = json.loads(status.read_text(encoding="utf-8"))
    assert st["state"] == "done" and st["summary"] == ["run face", "demo 50"] and st["workbook"] == "o.xlsx"
    stop.write_text("stop", encoding="utf-8")
    assert SF.main(args) == 3
    assert json.loads(status.read_text(encoding="utf-8"))["state"] == "stopped"
    stop.unlink()
    monkeypatch.setattr(SF, "score", lambda *a, **k: (_ for _ in ()).throw(ValueError("no faces")))
    with pytest.raises(ValueError):
        SF.main(args)
    st = json.loads(status.read_text(encoding="utf-8"))
    assert st["state"] == "failed" and "no faces" in st["error"]


def test_sf_command_names_every_run_and_the_files(tmp_path):
    spec = {"runs": [["a b", "D:\\x"], ["c", "E:\\y"]], "face_refs": ["F:\\f.png"], "body_refs": [],
            "baseline": None, "device": "cuda:1", "face_weight": 0.6}
    cmd = webui.sf_command(tmp_path, spec)
    assert cmd[1:3] == ["-m", "rulztrainer.score_folders"] and "--run=a b=D:\\x" in cmd and "--run=c=E:\\y" in cmd
    # the classic button's SF.score arguments: models "models" (cwd: the app folder), face on the CPU, gold adaface
    assert cmd[cmd.index("--models-dir") + 1] == "models" and cmd[cmd.index("--face-provider") + 1] == "cpu"
    assert cmd[cmd.index("--gold") + 1] == "adaface" and "--step-pattern" not in cmd
    # the CLI reads it back as asked (argparse only: nothing scored)
    import argparse

    seen = {}
    real_parse = argparse.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        seen["a"] = real_parse(self, args, namespace)
        raise SystemExit(0)

    import pytest as _pytest

    with _pytest.MonkeyPatch.context() as mp:
        mp.setattr(argparse.ArgumentParser, "parse_args", grab)
        with _pytest.raises(SystemExit):
            SF.main(cmd[3:])
    a = seen["a"]
    assert [SF.parse_run(r) for r in a.run] == [("a b", "D:\\x"), ("c", "E:\\y")] and a.face_refs == ["F:\\f.png"]
    assert a.device == "cuda:1" and a.face_weight == 0.6 and a.status.endswith("status.json")
    assert cmd[cmd.index("--device") + 1] == "cuda:1" and cmd[cmd.index("--face-weight") + 1] == "0.6"
    assert cmd[cmd.index("--status") + 1] == str(tmp_path / "status.json")
    assert cmd[cmd.index("--out") + 1] == str(tmp_path / "likeness_runs.xlsx") and "--body-refs" not in cmd
