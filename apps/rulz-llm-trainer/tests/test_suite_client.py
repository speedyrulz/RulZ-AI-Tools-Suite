"""`rulzllm.suite` (the LLM Suite client) and `python -m rulzllm.taskscores`, against a fake HTTP server that speaks
LLM Suite's /v1/models, /v1/re/sets and /v1/re/batches routes. No LLM Suite, no model, no GPU."""
from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import pytest

from rulzllm import suite, taskscores
from rulzllm.suite import SuiteBusy, SuiteClient, SuiteError, SuiteNotRunning

MODEL_ID = "Q/qwen3-8b-q8_0.gguf"
FAMILIES = ["pe", "xor"]


def score(items: list[dict]) -> dict:
    scored = [i for i in items if i["status"] in ("solved", "wrong", "no-answer", "rounds", "timeout")]
    solved = [i for i in items if i["status"] == "solved"]
    fams = sorted({i["family"] for i in items})
    return {"solved": len(solved), "scored": len(scored), "rate": (len(solved) / len(scored)) if scored else None,
            "total": len(items), "finished": len([i for i in items if i["status"] not in ("pending", "running")]),
            "tasksSolved": len({i["taskId"] for i in solved}), "tasksScored": len({i["taskId"] for i in scored}),
            "counts": {}, "medianRounds": None, "medianMs": None, "outputTokens": 0, "denied": 0,
            "families": [{"family": f, "score": {
                "solved": len([i for i in solved if i["family"] == f]),
                "scored": len([i for i in scored if i["family"] == f]),
                "rate": (len([i for i in solved if i["family"] == f]) / max(1, len([i for i in scored if i["family"] == f])))
                if [i for i in scored if i["family"] == f] else None}} for f in fams]}


class FakeSuite:
    """LLM Suite's batch API as far as the client uses it. Runs finish after `polls` GETs. `solves(adapters, task)`
    says which tries the fake model solves."""

    def __init__(self) -> None:
        self.api_key = ""
        self.calls: list[tuple[str, str, dict | None]] = []
        self.models = [{"id": "qwen3-8b-q8_0", "object": "model", "path": MODEL_ID, "state": "not-loaded"},
                       {"id": "llama-3-8b", "object": "model", "path": "L/llama-3-8b.gguf", "state": "not-loaded"}]
        self.adapters = [{"id": "lora/run-step3-lora-f32.gguf", "name": "run-step3-lora-f32", "size_bytes": 5}]
        self.sets = [{"id": "fresh-1", "label": "Fresh", "count": 4, "families": FAMILIES, "seed": 7, "created": "x"}]
        self.batches: dict[str, dict] = {}
        self.order: list[str] = []
        self.active: str | None = None
        self.polls = 2
        self.context = 16384
        self.adapter_context: int | None = None
        self.stop_reason_for: dict[str, str] = {}
        self.busy_on_post = False
        self.set_job: dict | None = None
        self.set_polls = 1
        self.fail_set = False
        self.fail_get_batch = False
        self.fail_models = False
        self.set_busy = False
        self.on_get_batch = None
        self.solves = lambda adapters, task_id: bool(adapters) or task_id == "a1"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _handler(self):  # noqa: C901
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # noqa: D401
                pass

            def send(self, status: int, body: dict) -> None:
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def err(self, status: int, message: str) -> None:
                self.send(status, {"error": {"message": message, "type": "invalid_request_error"}})

            def body(self) -> dict:
                n = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(n) or b"{}")

            def handle_any(self, method: str) -> None:  # noqa: C901
                path = self.path.split("?")[0]
                data = self.body() if method == "POST" else None
                outer.calls.append((method, path, data))
                if outer.api_key and self.headers.get("Authorization") != f"Bearer {outer.api_key}":
                    return self.err(401, "Invalid API key.")
                if path == "/health":
                    return self.send(200, {"status": "ok", "app": "RulZ LLM Suite"})
                if path == "/v1/models" and outer.fail_models:
                    return self.err(500, "boom")
                if path == "/v1/models":
                    return self.send(200, {"object": "list", "data": outer.models})
                if path.startswith("/v1/models/") and path.endswith("/load-config"):
                    mid = unquote(path[len("/v1/models/"):-len("/load-config")])
                    if mid not in (MODEL_ID, "qwen3-8b-q8_0"):
                        return self.err(404, "Model not found.")
                    return self.send(200, {"id": mid, "adapter_choices": outer.adapters})
                if path == "/v1/re/sets" and method == "GET":
                    return self.send(200, {"object": "list", "data": outer.sets})
                if path == "/v1/re/sets" and method == "POST" and outer.set_busy:
                    return self.err(409, "A set is already being generated.")
                if path == "/v1/re/sets" and method == "POST":
                    outer.set_job = {"polls": 0, "label": data["label"], "perFamily": data["perFamily"], "seed": data.get("seed"), "fail": outer.fail_set}
                    return self.send(200, {"id": "job1"})
                if path == "/v1/re/sets/job1":
                    job = outer.set_job
                    job["polls"] += 1
                    if job["polls"] < outer.set_polls:
                        return self.send(200, {"id": "job1", "status": "running", "progress": {"done": 1, "total": 6}})
                    if job.get("fail"):
                        return self.send(200, {"id": "job1", "status": "error", "error": "The generator failed (exit code 1)."})
                    outer.sets.append({"id": "made-ab12", "label": job["label"], "count": 6, "families": FAMILIES, "seed": job["seed"] or 5, "created": "y"})
                    return self.send(200, {"id": "job1", "status": "done", "setId": "made-ab12"})
                if path == "/v1/re/batches" and method == "GET":
                    return self.send(200, {"object": "list", "active": outer.active, "data": []})
                if path == "/v1/re/batches" and method == "POST":
                    if outer.busy_on_post or outer.active:
                        return self.err(409, "A batch run is already running. Wait for it or stop it first.")
                    return self.send(200, {"id": outer.make_batch(data)})
                if path.startswith("/v1/re/batches/") and path.endswith("/stop") and method == "POST":
                    bid = path.split("/")[4]
                    outer.batches[bid]["stopped"] = data.get("mode")
                    return self.send(200, {"id": bid, "stopping": data.get("mode")})
                if path.startswith("/v1/re/batches/") and method == "GET":
                    bid = path.split("/")[4]
                    b = outer.batches.get(bid)
                    if not b:
                        return self.err(404, "No such batch run.")
                    b["polls"] += 1
                    if outer.fail_get_batch and b["polls"] > 1:
                        return self.err(500, "the server fell over")
                    if outer.on_get_batch:
                        outer.on_get_batch(bid, b["polls"])
                    return self.send(200, outer.view(b))
                return self.err(404, f"Unknown endpoint: {method} {path}")

            def do_GET(self) -> None:  # noqa: N802
                self.handle_any("GET")

            def do_POST(self) -> None:  # noqa: N802
                self.handle_any("POST")

        return H

    def make_batch(self, req: dict) -> str:
        bid = f"run{len(self.order) + 1}"
        self.order.append(bid)
        opts = {"family": "", "onlyUnsolved": False, "maxTasks": req["options"].get("maxTasks", 0),
                "attempts": req["options"].get("attempts", 1), "minutesPerTask": req["options"].get("minutesPerTask", 30)}
        tasks = [("a1", "xor"), ("a2", "pe")]
        items = [{"taskId": t, "family": f, "tier": "easy", "attempt": a, "status": "pending"}
                 for a in range(1, opts["attempts"] + 1) for t, f in tasks]
        adapters = [{"name": a["name"], "scale": a["scale"]} for a in req["adapters"]]
        ctx = self.adapter_context if (adapters and self.adapter_context) else self.context
        self.batches[bid] = {"id": bid, "label": req["label"], "setId": req["setId"], "modelId": MODEL_ID, "adapters": adapters,
                             "options": opts, "items": items, "polls": 0, "contextLength": ctx, "request": req}
        self.active = bid
        return bid

    def view(self, b: dict) -> dict:
        done = b["polls"] >= self.polls
        stop = self.stop_reason_for.get(b["id"])
        items = [dict(i) for i in b["items"]]
        for i in items:
            if done and not stop:
                i["status"] = "solved" if self.solves(b["adapters"], i["taskId"]) else "wrong"
        status = "running" if not done else ("stopped" if stop else "done")
        if done and self.active == b["id"]:
            self.active = None
        return {"object": "re.batch", "id": b["id"], "label": b["label"], "status": status, "stopping": None,
                **({"stopReason": stop} if stop and done else {}), "source": "api", "adapters": b["adapters"],
                "modelId": b["modelId"], "modelName": "qwen3-8b-q8_0", "contextLength": b["contextLength"], "maxToolRounds": 80,
                "setId": b["setId"], "options": b["options"], "items": {"total": len(items), "finished": sum(i["status"] not in ("pending", "running") for i in items)},
                "summary": score(items), "tasks": items}


@pytest.fixture(autouse=True)
def no_real_suite_settings(tmp_path, monkeypatch):
    """The client reads LLM Suite's settings.json from %APPDATA% by default: point it at an empty folder."""
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))


@pytest.fixture()
def fake():
    s = FakeSuite()
    yield s
    s.close()


@pytest.fixture()
def job(tmp_path):
    d = tmp_path / "job-1"
    d.mkdir()
    return d


def client_for(fake_suite: FakeSuite) -> SuiteClient:
    return SuiteClient(fake_suite.url, fake_suite.api_key, sleep=lambda s: None)


def closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------- settings and the client ----------

def test_connection_comes_from_llm_suite_settings(tmp_path):
    folder = tmp_path / "RulZ LLM Suite"
    folder.mkdir()
    (folder / "settings.json").write_text(json.dumps({"modelsDir": "E:/models", "apiServer": {"port": 4321, "apiKey": " k1 "}}),
                                          encoding="utf-8-sig")
    assert suite.suite_connection(tmp_path) == ("http://127.0.0.1:4321", "k1")
    assert suite.models_dir_hint(tmp_path).replace("\\", "/") == "E:/models"
    c = SuiteClient(appdata=tmp_path)
    assert (c.base_url, c.api_key) == ("http://127.0.0.1:4321", "k1")
    # explicit values win; a key of "" means none
    c2 = SuiteClient("http://example:9/", "", appdata=tmp_path)
    assert (c2.base_url, c2.api_key) == ("http://example:9", "")


@pytest.mark.parametrize("content", [None, "not json", "[1]", json.dumps({"apiServer": {"port": "x"}}),
                                     json.dumps({"apiServer": {"port": 99999, "apiKey": 5}}), json.dumps({"apiServer": 3})])
def test_connection_defaults_when_settings_are_missing_or_odd(tmp_path, content):
    if content is not None:
        (tmp_path / "RulZ LLM Suite").mkdir()
        (tmp_path / "RulZ LLM Suite" / "settings.json").write_text(content, encoding="utf-8")
    assert suite.suite_connection(tmp_path) == ("http://127.0.0.1:1234", "")


def test_models_adapters_sets_and_the_api_key(fake):
    fake.api_key = "secret"
    c = client_for(fake)
    models = c.list_models()
    assert [m["name"] for m in models] == ["qwen3-8b-q8_0", "llama-3-8b"]
    assert c.find_model("qwen3")["path"] == MODEL_ID
    assert c.find_model(MODEL_ID)["id"] == "qwen3-8b-q8_0"
    assert c.find_model("Qwen3-8B-Q8_0.gguf")["id"] == "qwen3-8b-q8_0"
    with pytest.raises(SuiteError, match="has no model called 'mistral'.*qwen3-8b-q8_0"):
        c.find_model("mistral")
    with pytest.raises(SuiteError, match="More than one"):
        c.find_model("8b")
    assert [a["name"] for a in c.adapter_choices(MODEL_ID)] == ["run-step3-lora-f32"]
    assert c.list_sets()[0]["id"] == "fresh-1"
    wrong = SuiteClient(fake.url, "nope", sleep=lambda s: None)
    with pytest.raises(SuiteError, match="refused the API key") as e:
        wrong.list_models()
    assert e.value.status == 401


def test_a_closed_port_is_reported_as_llm_suite_not_running():
    c = SuiteClient(f"http://127.0.0.1:{closed_port()}", sleep=lambda s: None)
    with pytest.raises(SuiteNotRunning, match="not running or its API server is off"):
        c.health()


def test_generate_set_polls_and_reports_the_generator_error(fake):
    fake.set_polls = 3
    seen = []
    made = client_for(fake).generate_set("My set", 3, seed=11, poll=0.001, on_progress=lambda j: seen.append(j["status"]))
    assert made["id"] == "made-ab12" and made["count"] == 6
    assert seen == ["running", "running", "done"]
    post = [d for m, p, d in fake.calls if (m, p) == ("POST", "/v1/re/sets")][0]
    assert post == {"label": "My set", "perFamily": 3, "seed": 11}
    fake.fail_set = True
    with pytest.raises(SuiteError, match="could not generate the task set: The generator failed"):
        client_for(fake).generate_set("Bad set", 1, poll=0.001)


def test_start_batch_says_when_another_run_goes_on(fake):
    fake.active = "other"
    with pytest.raises(SuiteBusy, match="Another batch run is already running"):
        client_for(fake).start_batch("x", "fresh-1", MODEL_ID, [], {"attempts": 1})


# ---------- compare ----------

def run_of(ident: str, adapters: list, statuses: dict, **over) -> dict:
    tasks = [{"taskId": t, "family": "xor" if t == "a1" else "pe", "attempt": a, "status": s}
             for (t, a), s in statuses.items()]
    run = {"id": ident, "status": "done", "adapters": adapters, "modelId": MODEL_ID, "contextLength": 16384,
           "maxToolRounds": 80, "setId": "fresh-1",
           "options": {"family": "", "onlyUnsolved": False, "maxTasks": 0, "attempts": 2, "minutesPerTask": 30},
           "items": {"total": len(tasks), "finished": len(tasks)}, "summary": score(tasks), "tasks": tasks}
    run.update(over)
    return run


AD = [{"name": "run-step3-lora-f32", "scale": 1}]


def test_compare_pairs_every_try_and_counts_the_outcomes():
    base = run_of("b", [], {("a1", 1): "solved", ("a1", 2): "wrong", ("a2", 1): "wrong", ("a2", 2): "solved", ("a3", 1): "solved"})
    ad = run_of("a", AD, {("a1", 1): "solved", ("a1", 2): "solved", ("a2", 1): "wrong", ("a2", 2): "wrong"})
    out = suite.compare(base, ad)
    # a try only one run has is a hole in the comparison: the numbers are shown apart
    assert out["comparable"] is False and "tries are missing or unscored" in out["refusal_reason"]
    assert out["pairs"]["counts"] == {"both": 1, "neither": 1, "adapter_only": 1, "base_only": 1, "unpaired": 1}
    assert out["pairs"]["paired"] == 4
    full = suite.compare(run_of("b", [], {k: v for k, v in {("a1", 1): "solved", ("a2", 1): "wrong"}.items()}),
                         run_of("a", AD, {("a1", 1): "solved", ("a2", 1): "solved"}))
    assert full["comparable"] is True and full["refusal_reason"] is None
    row = next(r for r in out["pairs"]["tasks"] if (r["taskId"], r["attempt"]) == ("a1", 2))
    assert row == {"taskId": "a1", "attempt": 2, "family": "xor", "base": "wrong", "adapter": "solved", "outcome": "adapter_only"}
    assert out["base"]["summary"]["perFamily"]["xor"] == {"solved": 1, "scored": 2, "rate": 0.5}  # (a1 twice)
    assert out["adapter"]["adapters"] == AD and out["base"]["label"] == "Base"


@pytest.mark.parametrize("over,text", [
    ({"setId": "other"}, "different task sets"),
    ({"contextLength": 8192}, "different context lengths"),
    ({"maxToolRounds": 40}, "different tool-round limits"),
    ({"modelId": "L/llama.gguf"}, "different models"),
    ({"options": {"family": "", "onlyUnsolved": False, "maxTasks": 0, "attempts": 3, "minutesPerTask": 30}}, "different option attempts"),
    ({"status": "stopped", "stopReason": "spending limit"}, "adapter run did not finish: it is stopped \\(spending limit\\)"),
])
def test_compare_refuses_runs_that_differ_and_says_why(over, text):
    base = run_of("b", [], {("a1", 1): "solved"})
    ad = run_of("a", AD, {("a1", 1): "solved"}, **over)
    out = suite.compare(base, ad)
    assert out["comparable"] is False
    assert out["refusal_reason"].startswith("The two runs are not comparable:")
    import re
    assert re.search(text, out["refusal_reason"])
    # still shown apart: both arms and the pairing are there
    assert out["base"]["id"] == "b" and out["adapter"]["id"] == "a" and out["pairs"]["paired"] == 1


def test_compare_refuses_two_runs_with_the_same_adapters():
    out = suite.compare(run_of("b", AD, {("a1", 1): "solved"}), run_of("a", AD, {("a1", 1): "solved"}))
    assert out["comparable"] is False and "base run used adapters" in out["refusal_reason"]


# ---------- taskscores ----------

def run_scores(fake, job, **kw):
    kw.setdefault("model", "qwen3-8b")
    kw.setdefault("adapter", "run-step3-lora-f32")
    kw.setdefault("set_id", "fresh-1")
    kw.setdefault("poll", 0.001)
    return taskscores.run_taskscores(job, client=client_for(fake), log=lambda t: None, **kw)


def test_base_run_then_adapter_run_then_the_comparison_file(fake, job):
    snapshots = []

    def peek(bid, n):
        files = list((job / "taskscores").glob("scores-*.json"))
        if files:
            d = json.loads(files[0].read_text(encoding="utf-8"))
            snapshots.append((bid, n, d["status"], d["phase"], d["active_batch_id"], d["comparable"]))

    fake.on_get_batch = peek
    doc = run_scores(fake, job, attempts=2, minutes_per_task=10)
    posts = [d for m, p, d in fake.calls if (m, p) == ("POST", "/v1/re/batches")]
    assert [p["adapters"] for p in posts] == [[], [{"name": "run-step3-lora-f32", "scale": 1.0}]]
    assert all(p["setId"] == "fresh-1" and p["modelId"] == "qwen3-8b-q8_0" for p in posts)
    assert posts[0]["options"] == {"attempts": 2, "minutesPerTask": 10}
    # one after the other: the second run is posted only after the first has been read as done
    order = [(m, p) for m, p, _ in fake.calls if p.startswith("/v1/re/batches")]
    assert order.index(("POST", "/v1/re/batches")) < order.index(("GET", "/v1/re/batches/run1"))
    second = [i for i, c in enumerate(order) if c == ("POST", "/v1/re/batches")][1]
    assert order[second - 1] == ("GET", "/v1/re/batches/run1") and ("GET", "/v1/re/batches/run2") not in order[:second]

    files = list((job / "taskscores").glob("*.json"))
    assert len(files) == 1 and not list((job / "taskscores").glob("*.part"))
    saved = json.loads(files[0].read_text(encoding="utf-8"))
    assert saved["id"] == files[0].stem and saved == json.loads(json.dumps(doc))
    assert saved["status"] == "done" and saved["phase"] == "done" and saved["error"] is None
    assert saved["set_id"] == "fresh-1" and saved["model"] == {"id": "qwen3-8b-q8_0", "name": "qwen3-8b-q8_0"}
    assert saved["adapter_name"] == "run-step3-lora-f32" and saved["active_batch_id"] is None
    assert saved["base"]["id"] == "run1" and saved["adapter"]["id"] == "run2"
    assert saved["base"]["adapters"] == [] and saved["adapter"]["adapters"][0]["name"] == "run-step3-lora-f32"
    assert saved["base"]["summary"]["solved"] == 2 and saved["base"]["summary"]["scored"] == 4
    assert saved["adapter"]["summary"]["solved"] == 4 and saved["adapter"]["summary"]["rate"] == 1.0
    assert saved["adapter"]["summary"]["perFamily"]["pe"] == {"solved": 2, "scored": 2, "rate": 1.0}
    assert saved["comparable"] is True and saved["refusal_reason"] is None
    assert saved["pairs"]["counts"] == {"both": 2, "neither": 0, "adapter_only": 2, "base_only": 0, "unpaired": 0}
    # the file was followable while the work went on: running, phase and active run id, comparable not yet decided
    assert ("run1", 1, "running", "base", "run1", None) in snapshots
    assert any(s[0] == "run2" and s[3] == "adapter" and s[4] == "run2" and s[5] is None for s in snapshots)
    # LLM Suite was never asked to change a model's settings: only the routes of the contract were called
    assert [(m, p) for m, p, _ in fake.calls if "load-config" in p and m != "GET"] == []


def test_a_new_set_is_generated_first(fake, job):
    doc = run_scores(fake, job, set_id=None, per_family=2, seed=5, attempts=1)
    post = [d for m, p, d in fake.calls if (m, p) == ("POST", "/v1/re/sets")][0]
    assert post == {"label": "job-1 task scores", "perFamily": 2, "seed": 5}
    assert doc["set_id"] == "made-ab12" and doc["set"]["count"] == 6
    batches = [d for m, p, d in fake.calls if (m, p) == ("POST", "/v1/re/batches")]
    assert {b["setId"] for b in batches} == {"made-ab12"}


def test_the_adapter_may_be_given_as_a_gguf_path(fake, job):
    doc = run_scores(fake, job, adapter=r"E:\llm-runs\m3\export\run-step3-lora-f32.gguf")
    assert doc["adapter_name"] == "run-step3-lora-f32" and doc["status"] == "done"
    assert taskscores.adapter_name_of("a/b/c.gguf") == "c" and taskscores.adapter_name_of("plain-name") == "plain-name"


def error_file(job: Path) -> dict:
    return json.loads(next((job / "taskscores").glob("*.json")).read_text(encoding="utf-8"))


def test_llm_suite_not_running(job):
    c = SuiteClient(f"http://127.0.0.1:{closed_port()}", sleep=lambda s: None)
    with pytest.raises(taskscores.TaskScoresError, match="not running") as e:
        taskscores.run_taskscores(job, model="m", adapter="a", set_id="s", client=c, poll=0.001, log=lambda t: None)
    assert e.value.code == 2
    assert error_file(job)["status"] == "error" and "not running" in error_file(job)["error"]


def test_unknown_model_adapter_and_set(fake, job):
    with pytest.raises(taskscores.TaskScoresError, match="no model called 'mistral'") as e:
        run_scores(fake, job, model="mistral")
    assert e.value.code == 3
    with pytest.raises(taskscores.TaskScoresError, match="no adapter called 'nope'") as e:
        run_scores(fake, job, adapter="nope")
    assert e.value.code == 3 and "models folder" in str(e.value) and "run-step3-lora-f32" in str(e.value)
    with pytest.raises(taskscores.TaskScoresError, match="no task set 'zzz'") as e:
        run_scores(fake, job, set_id="zzz")
    assert e.value.code == 3
    assert not [c for c in fake.calls if c[0] == "POST"]


def test_another_batch_running_is_refused_before_anything_starts(fake, job):
    fake.active = "someone-else"
    with pytest.raises(taskscores.TaskScoresError, match="Another batch run is already running") as e:
        run_scores(fake, job)
    assert e.value.code == 4 and not [c for c in fake.calls if c[0] == "POST"]
    fake.active = None
    fake.busy_on_post = True
    with pytest.raises(taskscores.TaskScoresError, match="Another batch run is already running") as e:
        run_scores(fake, job)
    assert e.value.code == 4


def test_a_base_run_that_stops_ends_the_work_without_the_adapter_run(fake, job):
    fake.stop_reason_for["run1"] = "The spending limit is used up."
    with pytest.raises(taskscores.TaskScoresError, match="base run did not finish .*spending limit") as e:
        run_scores(fake, job)
    assert e.value.code == 5
    assert len([c for c in fake.calls if c[:2] == ("POST", "/v1/re/batches")]) == 1
    saved = error_file(job)
    assert saved["status"] == "stopped" and saved["base"]["status"] == "stopped" and saved["active_batch_id"] is None


def test_runs_that_differ_are_kept_apart_with_the_reason(fake, job):
    fake.adapter_context = 8192
    doc = run_scores(fake, job)
    assert doc["status"] == "done" and doc["comparable"] is False
    assert "different context lengths (16384 vs 8192)" in doc["refusal_reason"]
    assert doc["base"]["summary"]["solved"] == 2 and doc["adapter"]["summary"]["solved"] == 4


def test_cli_flags_and_exit_codes(fake, job, monkeypatch, capsys):
    monkeypatch.setattr(suite, "suite_connection", lambda appdata=None: (fake.url, ""))
    out = job / "mine.json"
    code = taskscores.main([str(job), "--model", "qwen3", "--adapter", "run-step3-lora-f32", "--set", "fresh-1",
                            "--tries", "1", "--minutes", "5", "--poll", "0.001", "--out", str(out), "--url", fake.url])
    assert code == 0 and json.loads(out.read_text(encoding="utf-8"))["status"] == "done"
    assert "Done:" in capsys.readouterr().out
    # the flags the Task scores page passes
    code = taskscores.main([str(job), "--adapter", "x/run-step3-lora-f32.gguf", "--model", "qwen3-8b-q8_0", "--attempts", "1",
                            "--minutes-per-task", "0.5", "--set-id", "fresh-1", "--poll", "0.001", "--url", fake.url])
    assert code == 0
    last = [d for m, p, d in fake.calls if (m, p) == ("POST", "/v1/re/batches")][-1]
    assert last["options"] == {"attempts": 1, "minutesPerTask": 1}  # never 0 (= no limit)
    assert taskscores.main([str(job), "--model", "zzz", "--adapter", "a", "--set-id", "fresh-1", "--url", fake.url]) == 3
    assert "no model called" in capsys.readouterr().err
    assert taskscores.main([str(job), "--model", "m", "--adapter", "a", "--url", f"http://127.0.0.1:{closed_port()}"]) == 2
    assert taskscores.main([str(job), "--model", "m", "--adapter", "a", "--set-id", "s", "--new-set"]) == 1
    assert taskscores.main([str(job), "--model", "m", "--adapter", "a", "--attempts", "0"]) == 1
    assert taskscores.main([str(job / "missing"), "--model", "m", "--adapter", "a", "--url", fake.url]) == 1


def test_long_job_names_do_not_break_the_labels(fake, tmp_path):
    long_job = tmp_path / ("job-" + "x" * 120)
    long_job.mkdir()
    run_scores(fake, long_job)
    labels = [d["label"] for m, p, d in fake.calls if (m, p) == ("POST", "/v1/re/batches")]
    assert len(labels) == 2 and all(1 <= len(x) <= 80 for x in labels)


# ---------- the stricter comparison ----------

def ok_pair(**over_adapter):
    return (run_of("b", [], {("a1", 1): "solved", ("a2", 1): "wrong"}),
            run_of("a", AD, {("a1", 1): "solved", ("a2", 1): "solved"}, **over_adapter))


@pytest.mark.parametrize("status", ["error", "stopped", "pending", "running"])
def test_unscored_tries_are_unpaired_not_failures(status):
    base = run_of("b", [], {("a1", 1): "solved", ("a2", 1): status})
    ad = run_of("a", AD, {("a1", 1): "solved", ("a2", 1): "wrong"})
    pairs = suite.pair_tasks(base, ad)
    assert pairs["counts"] == {"both": 1, "neither": 0, "adapter_only": 0, "base_only": 0, "unpaired": 1}
    assert suite.compare(base, ad)["comparable"] is False
    # a scored failure (wrong, timeout, rounds, no-answer) is a failure
    for failed in ("wrong", "timeout", "rounds", "no-answer", "cutoff"):
        p = suite.pair_tasks(run_of("b", [], {("a1", 1): failed}), run_of("a", AD, {("a1", 1): "solved"}))
        assert p["counts"]["adapter_only"] == 1


def test_a_cut_off_try_is_a_scored_failure_so_the_runs_stay_comparable():
    # the measured case: the adapter's reply was cut off at the token limit, the base try ended without an ANSWER line
    base = run_of("b", [], {("a1", 1): "no-answer"})
    ad = run_of("a", AD, {("a1", 1): "cutoff"})
    pairs = suite.pair_tasks(base, ad)
    assert pairs["counts"] == {"both": 0, "neither": 1, "adapter_only": 0, "base_only": 0, "unpaired": 0}
    assert pairs["paired"] == 1 and pairs["tasks"][0]["outcome"] == "neither" and pairs["tasks"][0]["adapter"] == "cutoff"
    out = suite.compare(base, ad)
    assert out["comparable"] is True and out["reasons"] == []
    assert "cutoff" in suite.SCORED


def test_attempt_zero_is_not_turned_into_one():
    pairs = suite.pair_tasks(run_of("b", [], {("a1", 0): "solved", ("a1", 1): "wrong"}), run_of("a", AD, {("a1", 0): "wrong", ("a1", 1): "wrong"}))
    assert [(t["taskId"], t["attempt"]) for t in pairs["tasks"]] == [("a1", 0), ("a1", 1)]


@pytest.mark.parametrize("field", ["setId", "modelId", "contextLength", "maxToolRounds"])
def test_what_must_match_must_also_be_recorded(field):
    base, ad = ok_pair()
    base[field] = None
    ad[field] = None
    out = suite.compare(base, ad)
    assert out["comparable"] is False and "not recorded" in out["refusal_reason"]


def test_the_arms_must_be_a_plain_run_and_a_one_adapter_run():
    base, ad = ok_pair()
    assert suite.compare(base, ad)["comparable"] is True
    assert "base run used adapters" in suite.compare(run_of("b", AD, {("a1", 1): "solved"}), ad)["refusal_reason"]
    two = AD + [{"name": "other", "scale": 1}]
    assert "exactly one adapter (it used 2)" in suite.compare(base, run_of("a", two, {("a1", 1): "solved", ("a2", 1): "solved"}))["refusal_reason"]
    assert "exactly one adapter (it used 0)" in suite.compare(base, run_of("a", [], {("a1", 1): "solved", ("a2", 1): "solved"}))["refusal_reason"]
    zero = run_of("a", [{"name": "x", "scale": 0}], {("a1", 1): "solved", ("a2", 1): "solved"})
    assert "strength is 0" in suite.compare(base, zero)["refusal_reason"]
    only = run_of("a", AD, {("a1", 1): "solved", ("a2", 1): "solved"}, options={"family": "", "onlyUnsolved": True, "maxTasks": 0, "attempts": 2, "minutesPerTask": 30})
    why = suite.compare(base, only)["refusal_reason"]
    assert "onlyUnsolved" in why
    nothing = suite.compare(run_of("b", [], {}), run_of("a", AD, {}))
    assert nothing["comparable"] is False and "no try is scored in both runs" in nothing["refusal_reason"]


# ---------- the client's edges ----------

def test_the_local_key_goes_to_the_local_address_only(tmp_path):
    folder = tmp_path / "appdata" / "RulZ LLM Suite"
    folder.mkdir(parents=True)
    (folder / "settings.json").write_text(json.dumps({"apiServer": {"port": 1234, "apiKey": "local-secret"}}), encoding="utf-8")
    app = tmp_path / "appdata"
    assert SuiteClient(appdata=app).api_key == "local-secret"
    assert SuiteClient("http://127.0.0.1:1234/", appdata=app).api_key == "local-secret"
    assert SuiteClient("http://192.168.1.9:1234", appdata=app).api_key == ""
    assert SuiteClient("http://192.168.1.9:1234", "given", appdata=app).api_key == "given"


def test_start_set_sends_an_empty_family_list_and_maps_busy(fake):
    c = client_for(fake)
    c.start_set("x", 1, families=[])
    assert [d for m, p, d in fake.calls if (m, p) == ("POST", "/v1/re/sets")][0]["families"] == []
    fake.set_busy = True
    with pytest.raises(SuiteBusy, match="already being generated"):
        c.start_set("y", 1)


def test_a_slow_llm_suite_is_a_timeout_not_not_running():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)  # accepts the connection and never answers
    try:
        c = SuiteClient(f"http://127.0.0.1:{srv.getsockname()[1]}", "", timeout=0.3, sleep=lambda s: None)
        with pytest.raises(suite.SuiteTimeout, match="did not answer"):
            c.health()
    finally:
        srv.close()


def test_poll_must_be_above_zero_and_the_deadline_is_real_time(fake):
    c = client_for(fake)
    for bad in (0, -1, float("nan")):
        with pytest.raises(SuiteError, match="polling interval"):
            c.wait_batch("x", poll=bad)
    fake.polls = 10**9
    bid = fake.make_batch({"label": "x", "setId": "s", "adapters": [], "options": {}})
    t = {"now": 0.0}

    def clock():
        t["now"] += 10.0
        return t["now"]

    slow = SuiteClient(fake.url, "", sleep=lambda s: None, clock=clock)
    with pytest.raises(suite.SuiteTimeout, match="did not finish in time"):
        slow.wait_batch(bid, poll=0.001, timeout=35)


def test_a_start_that_timed_out_stops_the_run_that_began(fake):
    c = client_for(fake)
    real = c.request

    def request(method, path, body=None, **kw):
        out = real(method, path, body, **kw)
        if (method, path) == ("POST", "/v1/re/batches"):
            raise suite.SuiteTimeout("slow")
        return out

    c.request = request  # type: ignore[method-assign]
    with pytest.raises(suite.SuiteTimeout):
        c.start_batch("my label", "fresh-1", "qwen3-8b-q8_0", [], {"attempts": 1})
    assert fake.batches["run1"]["stopped"] == "now"


# ---------- taskscores: failure handling ----------

def test_a_server_error_mid_run_ends_the_file_as_failed_and_stops_the_run(fake, job):
    fake.fail_get_batch = True
    with pytest.raises(taskscores.TaskScoresError) as e:
        run_scores(fake, job)
    assert e.value.code == 1
    saved = error_file(job)
    assert saved["status"] == "failed" and "fell over" in saved["error"] and saved["active_batch_id"] is None
    assert fake.batches["run1"]["stopped"] == "now"


def test_a_run_that_never_ends_hits_the_deadline_and_is_stopped(fake, job):
    fake.polls = 10**9
    with pytest.raises(taskscores.TaskScoresError, match="did not finish in time") as e:
        run_scores(fake, job, timeout=0.05)
    assert e.value.code == 1
    assert error_file(job)["status"] == "failed" and fake.batches["run1"]["stopped"] == "now"


def test_the_default_deadline_is_the_tasks_time_limits_plus_load_time(fake, job, monkeypatch):
    seen = {}
    real = SuiteClient.wait_batch

    def spy(self, ident, **kw):
        seen["timeout"] = kw["timeout"]
        return real(self, ident, **kw)

    monkeypatch.setattr(SuiteClient, "wait_batch", spy)
    run_scores(fake, job, attempts=2, minutes_per_task=0.5)
    # 4 tasks in the set x 2 tries x 1 minute (0.5 is sent as 1) + 15 minutes
    assert seen["timeout"] == 4 * 2 * 60 + 900
    assert json.loads(next((job / "taskscores").glob("*.json")).read_text(encoding="utf-8"))["options"]["minutesPerTask"] == 1


def test_bad_polls_and_scales_are_refused_before_anything_runs(fake, job):
    for kw in ({"poll": 0}, {"poll": -2}, {"scale": 0}, {"scale": 9}, {"scale": float("nan")}, {"timeout": -1}):
        with pytest.raises(taskscores.TaskScoresError) as e:
            run_scores(fake, job, **kw)
        assert e.value.code == 1
    assert fake.calls == []


def test_exit_codes_follow_the_kind_of_problem(fake, job):
    fake.fail_models = True
    with pytest.raises(taskscores.TaskScoresError) as e:
        run_scores(fake, job)
    assert e.value.code == 1 and "boom" in str(e.value)  # a 500 is not "unknown model"
    assert taskscores.exit_code_of(SuiteNotRunning("x")) == 2
    assert taskscores.exit_code_of(suite.SuiteNotFound("x")) == 3
    assert taskscores.exit_code_of(SuiteBusy("x")) == 4
    assert taskscores.exit_code_of(SuiteError("x", 401)) == 1


def test_an_ambiguous_adapter_name_is_called_ambiguous(fake, job):
    fake.adapters = [{"id": "a/Lora.gguf", "name": "Lora"}, {"id": "b/lora.gguf", "name": "lora"}]
    with pytest.raises(taskscores.TaskScoresError, match="ambiguous") as e:
        run_scores(fake, job, adapter="LORA")
    assert e.value.code == 3
