"""Release 3b, Run as one run / several seeds, on the demo harness (scripts/demo_runs.py: every file in a temporary
folder, Start a fake): the route /draft/run-as and its answers, the summary's issues, Start and Add to queue with a
set (all or nothing, front of the queue), the configs/<name>.runset.json file with Save, Load and Undo, the resets and
Send to the classic page. No process, no GPU, nothing outside the temporary folder."""
import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "scripts"))

import demo_runs  # noqa: E402
import webui  # noqa: E402

from rulztrainer.app import api, security, seeds  # noqa: E402
from rulztrainer.app.configfiles import RUN_SET_KEY  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
FREE = {"start": [], "queue": [], "warnings": []}


class Env:
    def __init__(self, tmp_path, monkeypatch):
        self.demo = (tmp_path / "demo").resolve()
        for k, v in demo_runs.env_for(self.demo).items():
            monkeypatch.setenv(k, v)
        monkeypatch.delenv("CIVITAI_TOKEN", raising=False)
        monkeypatch.chdir(tmp_path)
        info = demo_runs.build(self.demo)
        self.hooks = demo_runs.make_hooks(self.demo, info, patch=monkeypatch)
        app = FastAPI()
        self.ui = api.mount(app, self.hooks, dist_dir=tmp_path / "dist", names=set())
        self.client = TestClient(app, base_url=BASE, client=HERE, raise_server_exceptions=False)
        self.token = {security.TOKEN_HEADER: self.ui.tokens.issue()}
        self.data = self.demo / "dataset_a"
        self.data.mkdir()
        for i in range(3):
            demo_runs.picture(self.data / f"p{i}.png", i)
            (self.data / f"p{i}.txt").write_text("a photo of demo", encoding="utf-8")
        self.patch({"job_name": "rs_base", "datasets": [{"path": str(self.data)}]})

    def call(self, method, path, body=None, ok=(200,)):
        r = self.client.request(method, "/api/v1" + path, json=body, headers=self.token)
        assert r.status_code in ok, (method, path, r.status_code, r.text)
        return r

    def ident(self) -> dict:
        d = self.ui.draft()
        return {"id": d.id, "rev": d.rev}

    def patch(self, changes):
        r = self.call("PATCH", "/draft", {**self.ident(), "set": changes})
        assert r.json()["skipped"] == [], r.text
        return r.json()

    def run_as(self, mode, text="", ok=(200,)):
        return self.call("POST", "/draft/run-as", {**self.ident(), "mode": mode, "seeds": text}, ok=ok)

    def draft(self) -> dict:
        return self.call("GET", "/draft").json()

    def waiting(self, prefix: str) -> list[str]:
        return [e["job"] for e in webui.QUEUE.snapshot()["waiting"] if e["job"].startswith(prefix)]

    def mine(self) -> list[str]:
        return self.waiting("rs_")


@pytest.fixture
def env(tmp_path, monkeypatch):
    e = Env(tmp_path, monkeypatch)
    e.hooks.blocking = lambda cfg: dict(FREE)
    return e


def test_run_as_route_answers_the_draft_and_checks_its_input(env):
    d = env.draft()
    assert d["run_as"] == {"mode": "one", "seeds": ""} and d["run_set"] == {"count": 0, "runs": []}
    rev = env.ui.draft().rev
    out = env.run_as("seeds", "1-3").json()["draft"]
    assert out["run_as"] == {"mode": "seeds", "seeds": "1-3"} and out["rev"] == rev + 1
    assert out["run_set"]["count"] == 3
    assert [r["seed"] for r in out["run_set"]["runs"]] == [1, 2, 3]
    assert [r["job"] for r in out["run_set"]["runs"]] == ["rs_base_s1", "rs_base_s2", "rs_base_s3"]
    again = env.run_as("seeds", "1-3").json()["draft"]  # (the same value: nothing changes)
    assert again["rev"] == out["rev"]
    stale = env.call("POST", "/draft/run-as", {"id": out["id"], "rev": rev, "mode": "one", "seeds": ""}, ok=(409,))
    assert stale.json()["error"] == "rev"
    back = env.run_as("one", "1-3").json()["draft"]  # (one run keeps the text)
    assert back["run_as"] == {"mode": "one", "seeds": "1-3"} and back["run_set"]["count"] == 0
    for body in ({"mode": "several", "seeds": ""}, {"mode": "seeds", "seeds": "banana"}, {"mode": "seeds", "seeds": 5},
                 {"mode": "seeds", "seeds": "1" * (seeds.SEEDS_TEXT_MAX + 1)}, {"mode": "seeds", "extra": 1}):
        env.call("POST", "/draft/run-as", {**env.ident(), **body}, ok=(400,))


def test_the_summary_says_what_stops_a_set(env):
    env.run_as("seeds", "5")  # one seed is not a set
    s = env.call("GET", "/draft/summary").json()
    assert s["start"]["can"] is False and s["queue"]["can"] is False
    assert any("at least 2" in i["message"] and i["blocks"] == ["start", "queue"] for i in s["issues"]), s["issues"]
    env.run_as("seeds", "1-20")
    assert any("at most 16" in i["message"] for i in env.call("GET", "/draft/summary").json()["issues"])
    env.run_as("seeds", "1-2")
    assert not any("seeds" in i["message"].lower() for i in env.call("GET", "/draft/summary").json()["issues"])


def test_a_set_with_a_resume_state_is_refused_by_start_and_queue(env):
    env.patch({"resume_state": str(env.demo / "state_000100")})
    env.run_as("seeds", "1-2")
    for route in ("/draft/start", "/draft/queue"):
        r = env.call("POST", route, env.ident(), ok=(409,))
        assert r.json()["error"] == "refused" and "resume" in r.json()["message"].lower(), r.text
    assert env.waiting("rs_base") == []


def test_queue_adds_every_run_in_order_or_none(env):
    env.patch({"job_name": "rs_pre"})
    env.call("POST", "/draft/queue", env.ident())
    env.patch({"job_name": "rs_q"})
    env.run_as("seeds", "1-3")
    real = env.hooks.blocking
    env.hooks.blocking = lambda cfg: {**FREE, "queue": ["no room"]} if cfg.job_name.endswith("_s2") else dict(FREE)
    r = env.call("POST", "/draft/queue", env.ident(), ok=(409,)).json()
    assert r["error"] == "refused" and r["message"].startswith("Seed 2 (rs_q_s2): no room"), r
    assert env.waiting("rs_q") == []  # (nothing written)
    env.hooks.blocking = real
    out = env.call("POST", "/draft/queue", env.ident()).json()
    assert out["queued"] is True and len(out["entries"]) == 3 and out["entry"] == out["entries"][0]
    assert "Queued 3 runs" in out["message"]
    assert env.mine() == ["rs_pre", "rs_q_s1", "rs_q_s2", "rs_q_s3"]
    seeds_queued = [e["config"]["seed"] for e in webui.QUEUE.snapshot()["waiting"] if e["job"].startswith("rs_q")]
    assert seeds_queued == [1, 2, 3]
    # the same set again: the names are taken, so each gets a new one (all distinct)
    env.call("POST", "/draft/queue", env.ident())
    names = env.mine()
    assert len(names) == len(set(names)) == 7


def test_start_runs_the_first_and_queues_the_rest_at_the_front(env):
    env.patch({"job_name": "rs_pre2"})
    env.call("POST", "/draft/queue", env.ident())
    env.patch({"job_name": "rs_go"})
    env.run_as("seeds", "1, 3, 7")
    out = env.call("POST", "/draft/start", env.ident()).json()
    assert out["started"] is True and len(out["queued"]) == 2
    assert "2 more queued to follow: rs_go_s3, rs_go_s7" in out["message"], out["message"]
    assert (env.demo / "output" / "rs_go_s1" / "config.yaml").is_file()
    assert env.mine() == ["rs_go_s3", "rs_go_s7", "rs_pre2"]


def test_start_refused_for_any_run_writes_nothing(env):
    env.patch({"job_name": "rs_bad"})
    env.run_as("seeds", "1-3")
    env.hooks.blocking = lambda cfg: {**FREE, "queue": ["too big"]} if cfg.job_name.endswith("_s3") else dict(FREE)
    r = env.call("POST", "/draft/start", env.ident(), ok=(409,)).json()
    assert r["message"].startswith("Seed 3 (rs_bad_s3): too big"), r
    assert env.waiting("rs_bad") == [] and not (env.demo / "output" / "rs_bad_s1").exists()


def test_a_start_that_fails_takes_the_queued_runs_back(env):
    env.patch({"job_name": "rs_fail"})
    cfg = env.ui.draft().run_config_checked(*env.ident().values())[1][0]
    cfg.output_dir = str(env.demo / "output")
    done = webui.start_run_set(cfg, "1-3", check=lambda c: dict(FREE),
                               starter=lambda c: {"ok": False, "message": "Not started: nope", "job_dir": None})
    assert done["ok"] is False and done["message"] == "Not started: nope" and done["entries"] == []
    assert env.waiting("rs_fail") == []

    def explode(c):
        raise OSError("disk full")

    with pytest.raises(OSError):
        webui.start_run_set(cfg, "1-3", check=lambda c: dict(FREE), starter=explode)
    assert env.waiting("rs_fail") == []


def test_the_run_set_file_follows_save_and_load_with_undo(env):
    env.patch({"job_name": "rs_file"})
    env.run_as("seeds", "2-4")
    out = env.call("POST", "/draft/save", {**env.ident(), "path": ""}).json()
    assert out["path"] == "configs/rs_file.yaml" and "notice" not in out
    file = env.demo / "configs" / "rs_file.runset.json"
    assert json.loads(file.read_text(encoding="utf-8")) == {RUN_SET_KEY: 1, "seeds": "2-4"}
    # one run: the file of ours goes
    env.run_as("one")
    env.call("POST", "/draft/save", {**env.ident(), "path": "", "replace": True})
    assert not file.exists()
    # a file of that name that is not ours is never written over or deleted
    file.write_text(json.dumps({"mine": True}), encoding="utf-8")
    env.run_as("seeds", "2-4")
    out = env.call("POST", "/draft/save", {**env.ident(), "path": "", "replace": True}).json()
    assert "not a run-set file" in out["notice"] and json.loads(file.read_text(encoding="utf-8")) == {"mine": True}
    env.run_as("one")
    env.call("POST", "/draft/save", {**env.ident(), "path": "", "replace": True})
    assert file.exists()
    file.unlink()
    # Load reads it back together with the config, and Undo puts the old set back
    file.write_text(json.dumps({RUN_SET_KEY: 1, "seeds": "9-10"}), encoding="utf-8")
    env.run_as("seeds", "1-2")
    env.call("POST", "/draft/load", {**env.ident(), "path": "configs/rs_file.yaml"})
    d = env.draft()
    assert d["run_as"] == {"mode": "seeds", "seeds": "9-10"} and d["run_set"]["count"] == 2
    env.call("POST", "/draft/undo", env.ident())
    assert env.draft()["run_as"] == {"mode": "seeds", "seeds": "1-2"}
    # a file that cannot be used: one run and a notice, the config still loads
    file.write_text("{not json", encoding="utf-8")
    got = env.call("POST", "/draft/load", {**env.ident(), "path": "configs/rs_file.yaml"}).json()["draft"]
    assert got["run_as"] == {"mode": "one", "seeds": ""}
    assert any("run set is one run" in n["message"] for n in got["notices"]), got["notices"]
    # no file, and an upload: one run
    file.unlink()
    env.run_as("seeds", "1-2")
    env.call("POST", "/draft/load", {**env.ident(), "path": "configs/rs_file.yaml"})
    assert env.draft()["run_as"]["mode"] == "one"
    env.run_as("seeds", "1-2")
    env.call("POST", "/draft/load", {**env.ident(), "name": "up.yaml", "text": "job_name: rs_up\n"})
    assert env.draft()["run_as"]["mode"] == "one"


def test_reset_and_undo_and_the_classic_page(env):
    env.run_as("seeds", "1-3")
    env.call("POST", "/draft/reset", env.ident())
    assert env.draft()["run_as"] == {"mode": "one", "seeds": ""}
    env.call("POST", "/draft/undo", env.ident())
    assert env.draft()["run_as"] == {"mode": "seeds", "seeds": "1-3"}
    msg = env.call("POST", "/draft/to-classic", env.ident()).json()["message"]
    assert "classic page now holds" in msg and "runs one run" in msg
    env.run_as("one")
    assert "runs one run" not in env.call("POST", "/draft/to-classic", env.ident()).json()["message"]


def test_the_run_set_survives_a_restart_of_the_draft(env):
    env.run_as("seeds", "4-6")
    saved = json.loads((env.demo / "draft.json").read_text(encoding="utf-8"))
    assert saved["run_as"] == {"mode": "seeds", "seeds": "4-6"}


def test_a_file_that_is_not_utf8_is_not_ours_and_load_gives_one_run(env):
    file = env.demo / "configs" / "rs_enc.runset.json"
    env.patch({"job_name": "rs_enc"})
    env.run_as("seeds", "1-2")
    env.call("POST", "/draft/save", {**env.ident(), "path": ""})
    file.write_bytes(b"\xff\xfe\x00bad")
    got = env.call("POST", "/draft/load", {**env.ident(), "path": "configs/rs_enc.yaml"}).json()["draft"]
    assert got["run_as"]["mode"] == "one" and any("run set is one run" in n["message"] for n in got["notices"])
    env.run_as("seeds", "1-2")
    out = env.call("POST", "/draft/save", {**env.ident(), "path": "", "replace": True}).json()
    assert "not a run-set file" in out["notice"] and file.read_bytes() == b"\xff\xfe\x00bad"
    env.run_as("one")
    env.call("POST", "/draft/save", {**env.ident(), "path": "", "replace": True})
    assert file.read_bytes() == b"\xff\xfe\x00bad"  # (never deleted either)


def test_the_run_set_file_is_written_through_a_unique_temp_file(env):
    from rulztrainer.app import configfiles

    folder = env.demo / "configs"
    lookalike = folder / f"rs_tmp.runset.json.{__import__('os').getpid()}.tmp"
    lookalike.write_text("unrelated", encoding="utf-8")  # (the old predictable name: left alone)
    assert configfiles.write_run_set(folder / "rs_tmp.yaml", {"mode": "seeds", "seeds": "1-2"}) == ""
    assert lookalike.read_text(encoding="utf-8") == "unrelated"
    assert json.loads((folder / "rs_tmp.runset.json").read_text(encoding="utf-8"))["seeds"] == "1-2"
    assert [p.name for p in folder.glob("rs_tmp.*.tmp")] == [lookalike.name]  # (no temp file left behind)


def test_a_failed_take_back_pauses_the_queue_and_says_so(env, monkeypatch):
    env.patch({"job_name": "rs_stuck"})
    cfg = env.ui.draft().run_config_checked(*env.ident().values())[1][0]
    cfg.output_dir = str(env.demo / "output")

    def broken(ids):
        raise OSError("queue file locked")

    monkeypatch.setattr(webui.QUEUE, "remove_many", broken)
    done = webui.start_run_set(cfg, "1-3", check=lambda c: dict(FREE),
                               starter=lambda c: {"ok": False, "message": "Not started: nope", "job_dir": None})
    assert done["ok"] is False and done["message"].startswith("Not started: nope")
    assert "2 queued runs (rs_stuck_s2, rs_stuck_s3) could not be taken back" in done["message"]
    assert "paused" in done["message"] and webui.QUEUE.snapshot()["paused"] is True
    webui.QUEUE.set_paused(False)

    def explode(c):
        raise OSError("disk full")

    with pytest.raises(RuntimeError, match="could not be taken back"):
        webui.start_run_set(cfg, "4-5", check=lambda c: dict(FREE), starter=explode)
    assert webui.QUEUE.snapshot()["paused"] is True
