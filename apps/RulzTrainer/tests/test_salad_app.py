"""SaladCloud in the WebUI (rulztrainer/salad.py): the switch, the objects behind the pages and their loops, over the pretend
SaladCloud of test_rulz_salad_send. Nothing here can reach the network, use a GPU or spend."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

from test_rulz_salad_send import SaladWorld, quick, tm, ts  # noqa: E402, F401

from rulztrainer import history, salad  # noqa: E402
from rulztrainer.app.state import full_state  # noqa: E402
from rulztrainer.comfy_files import planned_downloads  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


@pytest.fixture
def w(tmp_path):
    return SaladWorld(tmp_path)


@pytest.fixture
def app(w, tmp_path, monkeypatch):
    monkeypatch.setattr(history, "history_dir", lambda: tmp_path / "saved")
    services = salad.Services(w.home, manager=w.mgr)
    services.said = []
    services.say = services.said.append
    return services


def turn(w, app, seconds=15):
    """One turn of each loop."""
    w.cloud.sleep(seconds)
    app.look()
    w.fleet.drain()
    app.sends()
    app.money()


# ---------------------------------------------------------------- the switch


@pytest.mark.parametrize(("value", "on"), [(None, False), ("", False), ("0", False), ("1", True), (" 1 ", True)])
def test_it_is_off_until_it_is_switched_on(tmp_path, value, on):
    env = {} if value is None else {salad.SWITCH: value}
    assert salad.wanted(env, tmp_path / "none") is on
    assert not (tmp_path / "none").exists()


def test_an_open_machine_or_send_keeps_it_on(w):
    assert not salad.wanted({}, w.home)
    sid = w.training()
    assert salad.wanted({}, w.home)
    rentals = (w.home / "rentals.json").read_bytes()
    (w.home / "rentals.json").unlink()
    assert salad.wanted({}, w.home)  # (its send)
    (w.home / "rentals.json").write_bytes(rentals)
    sends = (w.home / "sends.json").read_bytes()
    for f in w.home.glob("sends.json*"):
        f.unlink()
    assert salad.wanted({}, w.home)  # (its rental)
    (w.home / "sends.json").write_bytes(sends)
    w.finish_runs()
    assert w.run_out(sid)["state"] == "done" and w.cleared()
    assert not salad.wanted({}, w.home)


def test_a_send_whose_machine_is_not_ended_keeps_it_on(w):
    sid = w.training()
    w.finish_runs()
    w.run_out(sid)
    w.cleared()
    w.mgr._mut(sid, lambda s: s.update(unended=True))
    assert salad.wanted({}, w.home)


def test_a_stop_that_is_looked_at_once_more_keeps_it_on(w):
    """A machine that SaladCloud started late would run on with nobody there."""
    w.training()
    w.market.stop(w.rental()["id"])
    tm.go(w.cloud, w.market, 300, until=lambda: not w.rental()["open"])
    assert not w.rental()["open"]
    assert salad.wanted({}, w.home)


@pytest.mark.parametrize("name", ["rentals.json", "sends.json"])
def test_a_file_that_cannot_be_read_keeps_it_on(w, name):
    w.home.mkdir(exist_ok=True)
    (w.home / name).write_text("{ broken")
    assert salad.wanted({}, w.home)


# ---------------------------------------------------------------- the loops


def test_the_three_loops_bring_a_run_to_its_end(w, app):
    sid = w.send()
    for _ in range(300):
        if w.view(sid)["state"] == "running":
            break
        turn(w, app)
    w.finish_runs()
    for _ in range(300):
        turn(w, app)
        if not w.cloud.groups:
            break
    assert w.view(sid)["state"] == "done" and not w.cloud.groups
    assert app.said == [], app.said
    turn(w, app, 60)
    (run,) = history.list_runs(history.history_dir())  # (its machine is gone: the saved run is the way to its files)
    assert run["job"] == "t1" and run["state"] == "finished" and Path(run["job_dir"]) == w.here("t1")


def test_an_ended_run_that_could_not_be_saved_is_saved_later(w, app, monkeypatch):
    w.training()
    w.finish_runs()
    w.until(lambda: not w.cloud.groups, errors=True)
    app.clock = lambda: w.cloud.t
    with monkeypatch.context() as m:
        m.setattr(history, "_write", lambda *a: (_ for _ in ()).throw(OSError("locked")))
        app.keep_ended()
    app.keep_ended()
    assert not history.list_runs(history.history_dir())
    w.cloud.sleep(salad.KEEP_EVERY)
    app.keep_ended()
    assert len(history.list_runs(history.history_dir())) == 1


def test_the_step_of_the_sends_leaves_the_money_to_its_own_loop(w, app):
    calls = []
    w.mgr.money = lambda: calls.append(1)
    app.sends()
    assert calls == [] and w.mgr.holder is not None
    app.money()
    assert calls == [1]


def test_only_the_window_that_runs_the_sends_looks_after_the_money(w, app):
    calls = []
    w.mgr.money = lambda: calls.append(1)
    app.money()
    assert calls == [] and w.mgr.holder is None


def test_an_error_is_said_once_while_it_lasts(w, app):
    """The step of the money puts it there every 10 seconds, and the one of the sends looks every 3."""
    t = [1000.0]
    app.clock = lambda: t[0]
    for n in range(100):
        w.mgr.errors += ["no answer", "no answer"] if n % 3 == 0 else []
        app.sends()
        t[0] += 3
    assert app.said == ["no answer"]
    t[0] += 120
    app.sends()
    w.mgr.errors.append("no answer")
    app.sends()
    assert app.said == ["no answer"] * 2


def test_a_loop_outlives_a_step_that_fails(app):
    done = []

    def step():
        done.append(1)
        raise RuntimeError("a full disk")

    def sleep(seconds):
        if len(done) == 3:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        app.loop(step, 2.0, sleep)
    assert len(done) == 3 and app.said == ["RuntimeError: a full disk"] * 3


def test_its_events_go_to_the_notifications_from_now_on(w, app):
    w.mgr._tell("an old one")
    got = []
    app.notify = got.append
    app.look()
    assert got == []
    w.mgr._tell("The machine could not be stopped.")
    app.look()
    app.look()
    assert [e["error"] for e in got] == ["The machine could not be stopped."]


def test_it_is_made_once_and_in_its_own_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(salad.rulz_salad(), "HOME", tmp_path / "home")
    services = salad.Services()
    m = services.manager()
    assert m is services.manager() and m.home == tmp_path / "home"
    assert services.fleet() is m.fleet and services.market() is m.market
    assert json.loads(json.dumps(m.sends())) == []


# ---------------------------------------------------------------- models behind a login


def test_a_model_that_takes_a_login_is_found_before_a_machine_is_ordered(w):
    asked = []

    def closed(repo):
        asked.append(repo)
        return "Krea" in repo

    cfg = TrainConfig.from_dict({**w.config(), "model_arch": "krea2", "model_source": "files"})
    files = {repo for _, repo, _ in planned_downloads(cfg)}
    assert files and set(salad.login_needed(cfg, closed)) == {r for r in asked if "Krea" in r}
    assert files <= set(asked)
    asked.clear()
    cfg = TrainConfig.from_dict({**w.config(), "model_arch": "krea2", "model_source": "hf", "model_path": "me/private"})
    salad.login_needed(cfg, closed)
    assert "me/private" in asked


def test_a_model_of_this_pc_needs_no_login(w):
    model = w.root / "mine.safetensors"
    model.write_bytes(b"m")
    asked = []
    files = {"transformer_file": str(model), "text_encoder_file": str(model), "vae_file": str(model)}
    cfg = TrainConfig.from_dict({**w.config(), "model_arch": "krea2", "model_source": "files", "model_path": "", **files})
    salad.login_needed(cfg, asked.append)
    assert not [r for r in asked if "text_encoder" in r] and len(asked) < 3


def test_hugging_face_that_does_not_answer_holds_nothing_up(w):
    cfg = TrainConfig.from_dict({**w.config(), "model_arch": "krea2", "model_source": "files"})
    started = time.monotonic()
    assert salad.login_needed(cfg, lambda repo: time.sleep(3) or True, wait=0.2) == []
    assert time.monotonic() - started < 2


@pytest.mark.parametrize(("error", "closed"), [("GatedRepoError", True), ("RepositoryNotFoundError", True), ("OSError", False)])
def test_what_hugging_face_says_to_somebody_without_a_login(monkeypatch, error, closed):
    from huggingface_hub import HfApi, errors

    def auth_check(self, repo, token=None, **kw):
        assert token is False and repo == "a/b"
        if error == "OSError":
            raise OSError("no network")
        # (what it reads of an answer; which library makes one depends on its version)
        raise getattr(errors, error)("no", response=SimpleNamespace(status_code=401, headers={}, request=None))

    monkeypatch.setattr(HfApi, "auth_check", auth_check)
    assert salad.closed("a/b") is closed


# ---------------------------------------------------------------- in the app


def test_the_app_has_it_only_where_it_is_switched_on(tmp_path, monkeypatch):
    import webui

    monkeypatch.setattr(salad.rulz_salad(), "HOME", tmp_path / "none")
    for value, on in ((None, False), ("1", True)):
        monkeypatch.setenv(salad.SWITCH, value) if value else monkeypatch.delenv(salad.SWITCH, raising=False)
        webui.salad_services.cache_clear()
        hooks = webui.new_ui_hooks()
        assert (hooks.salad is not None) is on and ("salad" in hooks.key_stores) is on
        assert full_state(hooks, lambda job: None, True).get("salad", False) is on
    assert hooks.salad.manager().home == tmp_path / "none"
    monkeypatch.setattr(webui, "VAST_INSTANCE", {"id": 1})
    webui.salad_services.cache_clear()
    assert webui.new_ui_hooks().salad is None
    webui.salad_services.cache_clear()


def test_a_broken_module_of_saladcloud_does_not_keep_the_app_from_starting(monkeypatch, capsys):
    import webui

    def broken():
        raise SyntaxError("rulz_salad.py")

    monkeypatch.setattr(salad, "rulz_salad", broken)
    for value in ("", "1"):
        monkeypatch.setenv(salad.SWITCH, value)
        webui.salad_services.cache_clear()
        assert webui.new_ui_hooks().salad is None
        assert "SaladCloud" in capsys.readouterr().out
    webui.salad_services.cache_clear()


def test_the_real_app_serves_its_routes(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from rulztrainer.app import api, saladroutes, security

    w = SaladWorld(tmp_path)
    hooks = api.Hooks(version="t", history_root=lambda: tmp_path / "history", app_root=w.root)
    hooks.salad = saladroutes.from_services(salad.Services(w.home, manager=w.mgr))
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set())
    client = TestClient(app, base_url="http://127.0.0.1:7870", client=("127.0.0.1", 50000))
    token = {security.TOKEN_HEADER: ui.tokens.issue()}
    assert client.get("/api/v1/salad", headers=token).json()["open"] == 0
    assert client.get("/api/v1/salad/sends", headers=token).json() == {"sends": [], "runs_here": False}
    assert client.get("/api/v1/state", headers=token).json()["salad"] is True
