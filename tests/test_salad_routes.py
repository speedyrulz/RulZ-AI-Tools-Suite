"""SaladCloud's routes in the WebUI (rulztrainer/app/saladroutes.py) and its key (keystores.SaladStore), over the pretend
SaladCloud of test_rulz_salad_send. Nothing here can reach the network, use a GPU or spend."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

import test_rulz_salad_market as tm  # noqa: E402
import rulz_send  # noqa: E402  (its folder is on the path since the line above)
from test_app_send_routes import BASE, FAR, HERE, HF, Draft  # noqa: E402
from test_rulz_salad_send import SaladWorld, quick, rulz_salad, ts  # noqa: E402, F401

from rulztrainer.app import api, keyroutes, saladroutes, security  # noqa: E402
from rulztrainer.app.keystores import KeyRefused, SaladStore  # noqa: E402
from rulztrainer.app.state import Hooks  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.salad import left  # noqa: E402

URL = "/api/v1/salad"
LOCAL_ONLY = {
    ("PUT", f"{URL}/account"),
    ("POST", f"{URL}/check"),
    ("GET", f"{URL}/ssh"),
    ("POST", f"{URL}/sends"),
    ("POST", f"{URL}/machines/{{rid}}/limit"),
    ("POST", f"{URL}/machines/{{rid}}/forget"),
}


class App:
    """The routes on a FastAPI app of their own, over a SaladWorld."""

    def __init__(self, tmp_path, monkeypatch, world=None, *, instance=None, salad=True):
        monkeypatch.setattr(security, "LOCAL_ONLY_ROUTES", [])
        self.w = world or SaladWorld(tmp_path)
        self.hf, self.env, self.behind_login = HF(), {}, []
        model = self.w.root / "models" / "mine.safetensors"
        model.parent.mkdir(parents=True, exist_ok=True)
        if not model.exists():
            model.write_bytes(b"m" * 64)
        self.model, self.draft = model, Draft(self.w.config(transformer_file=str(model), model_arch="krea2"))
        self.draft.run_set_config_checked = self.checked
        self.store = SaladStore(rulz_salad.key_file(self.w.home), lambda: left(self.w.home), self.env)
        self.hooks = saladroutes.SaladHooks(
            manager=lambda: self.w.mgr,
            home=self.w.home,
            env=self.env,
            files=lambda: self.hf,
            hf_signed_in=lambda: True,
            login_needed=lambda cfg: self.behind_login,
            warnings=lambda cfg: ["Batch size 8 is a lot."],
            now=self.w.clock,
        )
        hooks = Hooks(
            instance=lambda: instance,
            app_root=self.w.root,
            salad=self.hooks if salad else None,
            key_stores={"salad": self.store} if salad else {},
        )
        self.ui = SimpleNamespace(hooks=hooks, draft=lambda: self.draft)
        app = FastAPI()
        app.add_exception_handler(security.ApiError, api.api_error_handler)
        router = APIRouter(prefix="/api/v1")
        saladroutes.register(router, self.ui, json_body=api.json_body, no_store=api.NO_STORE)
        keyroutes.register(router, self.ui, json_body=api.json_body, no_store=api.NO_STORE)
        app.include_router(router)
        self.routes = router.routes
        self.registered = {r for r in security.LOCAL_ONLY_ROUTES if "/salad" in r[1] and "/keys/" not in r[1]}
        self.client = TestClient(app, base_url=BASE, client=HERE)
        self.far = TestClient(app, base_url=BASE, client=FAR)

    def checked(self, ident, rev):
        if ident != "d1" or rev != self.draft.rev:
            return 409, {"id": "d1", "rev": self.draft.rev}
        return 200, (TrainConfig.from_dict({**self.draft.config, "job_name": self.draft.job}), [], dict(self.draft.run_as))

    def call(self, method, path, body=None, status=200, client=None):
        r = (client or self.client).request(method, URL + path, json=body)
        assert r.status_code == status, (r.status_code, r.text)
        assert tm.KEY not in r.text
        return r.json()

    def preview(self, **kw):
        return self.call("POST", "/preview", {"id": "d1", "rev": self.draft.rev}, **kw)

    @staticmethod
    def body(p, n=1, change=None, **kw):
        body = {"confirm": True, "start_key": f"salad-press-{n:04d}", "preview": p["preview"], "confirm_uploads": True}
        return body | {"uploads_hash": p["uploads_hash"], "choices": {"f0": "upload"}, "order": {**ORDER, **(change or {})}} | kw

    def press(self, p, n=1, status=200, client=None, **kw):
        return self.call("POST", "/sends", self.body(p, n, **kw), status, client)

    def machine(self, rid, what, status=200, client=None, project=None, **body):
        """A click on a machine that the page shows."""
        body = {"confirm": True, "project": project or tm.sm.mark(self.w.market.api.place), **body}
        return self.call("POST", f"/machines/{rid}/{what}", body, status, client)

    def send(self, n=1):
        return self.press(self.preview(), n)["send"]

    def training(self, n=1):
        sid = self.send(n)["id"]
        self.w.until(lambda: self.w.view(sid)["state"] == "running")
        return sid


ORDER = {"gpus": [tm.G3090], "priority": "high", "price": 0.20, "dollars": 5.0}


@pytest.fixture
def a(tmp_path, monkeypatch):
    return App(tmp_path, monkeypatch)


# ---------------------------------------------------------------- where the routes are


def test_what_can_cost_money_or_change_the_account_is_this_pcs_only(a):
    assert a.registered == LOCAL_ONLY
    for method, path in LOCAL_ONLY:
        url = path.replace("{rid}", "salad:rulz-trainer-1")
        for client, headers in ((a.far, {}), (a.client, {"x-forwarded-for": "100.64.0.9"})):
            r = client.request(method, url, json={"confirm": True}, headers=headers)
            assert r.status_code == 403 and r.json()["error"] == "local_only", (method, path)
    assert a.w.mgr.sends() == [] and not a.w.cloud.calls


@pytest.mark.parametrize("kw", [{"instance": {"id": 9}}, {"salad": False}])
def test_there_is_nothing_on_an_instance_or_while_it_is_off(tmp_path, monkeypatch, kw):
    a = App(tmp_path, monkeypatch, **kw)
    assert a.registered == set()
    assert a.client.get(URL).status_code == a.client.get(f"{URL}/sends").status_code == 404


# ---------------------------------------------------------------- the key and the account


def test_the_key_is_kept_for_its_owner_only_and_never_shown(a):
    keys = a.client.get("/api/v1/settings/keys").json()["keys"]
    assert keys["salad"]["set"] is False and keys["salad"]["available"]
    r = a.client.put("/api/v1/settings/keys/salad", json={"token": f" {tm.KEY} "})
    assert r.status_code == 200 and r.json()["set"] and r.json()["from"] == "saved" and tm.KEY not in r.text
    path = a.w.home / "api_key"
    assert path.read_text() == tm.KEY and (sys.platform == "win32" or path.stat().st_mode & 0o77 == 0)
    r = a.client.delete("/api/v1/settings/keys/salad")
    assert r.status_code == 200 and not r.json()["set"] and not path.exists()
    assert a.far.put("/api/v1/settings/keys/salad", json={"token": tm.KEY}).status_code == 403


def test_a_key_from_the_environment_wins_and_stays(a):
    a.env["SALAD_API_KEY"] = tm.KEY
    assert a.store.status()["from"] == "env"
    assert "SALAD_API_KEY" in a.store.save("another")
    with pytest.raises(KeyRefused) as e:
        a.store.clear()
    assert e.value.code == "env"


def test_the_key_stays_while_a_machine_is_open(a, monkeypatch):
    """Without it the app could not stop that machine any more."""
    a.store.save(tm.KEY)
    a.training()
    r = a.client.delete("/api/v1/settings/keys/salad")
    assert r.status_code == 409 and r.json()["error"] == "open" and (a.w.home / "api_key").exists()
    assert "saved" in a.store.save("another")  # (the old one may be revoked)
    (a.w.home / "rentals.json").write_text("{ broken")
    with pytest.raises(KeyRefused):
        a.store.clear()


def test_the_key_stays_until_the_last_machine_is_proven_gone(a):
    a.store.save(tm.KEY)
    sid = a.training()
    a.w.cloud.trouble += [("DELETE", "", 500)] * 3
    a.machine(a.w.rental()["id"], "stop")
    a.w.until(lambda: not a.w.rental()["open"], errors=True)
    if a.w.rental()["state"] != "gone":
        with pytest.raises(KeyRefused):  # (its group is not removed yet)
            a.store.clear()
    assert a.w.cleared()
    a.w.mgr._mut(sid, lambda s: s.update(unended=True))  # (a machine whose record was lost)
    with pytest.raises(KeyRefused):
        a.store.clear()
    a.w.mgr._mut(sid, lambda s: s.update(unended=False))
    assert "removed" in a.store.clear()


def test_without_saladcloud_the_keys_are_the_three_of_before(tmp_path, monkeypatch):
    a = App(tmp_path, monkeypatch, salad=False)
    assert set(a.client.get("/api/v1/settings/keys").json()["keys"]) == {"hf", "civitai", "vast"}
    assert a.client.put("/api/v1/settings/keys/salad", json={"token": "x"}).status_code == 404


def test_the_account_is_saved_and_shown(a):
    got = a.call("GET", "")
    assert got["ready"] is False and got["key"] is False and got["organization"] == "" and got["local"]
    a.store.save(tm.KEY)
    got = a.call("PUT", "/account", {"organization": " my-org ", "project": "trainer"})
    assert (got["organization"], got["project"], got["ready"], got["from_env"]) == ("my-org", "trainer", True, [])
    a.env["SALAD_PROJECT"] = "other"
    got = a.call("GET", "")
    assert got["project"] == "other" and got["from_env"] == ["project"]
    assert a.call("GET", "", client=a.far)["local"] is False


@pytest.mark.parametrize("body", [{}, {"organization": "org"}, {"organization": "My Org", "project": "p1"}, {"organization": 1}])
def test_an_account_that_cannot_be_one_is_refused(a, body):
    got = a.call("PUT", "/account", body, status=400)
    assert "portal.salad.com/organizations/" in got["message"]
    assert not (a.w.home / "account.json").exists()


def test_the_check_asks_saladcloud_and_the_ssh_key_is_shown(a):
    assert a.call("POST", "/check") == {"ok": True, "machines": {"most": 10, "used": 0}, "message": None}
    a.w.cloud.off = True
    got = a.call("POST", "/check")
    assert got["ok"] is False and got["message"]
    assert a.call("GET", "/ssh") == {"key": tm.PUB, "message": None}

    def none():
        raise tm.sm.MarketError("No ssh key was found on this PC.", "ssh", True)

    a.w.market.public_key = none
    assert a.call("GET", "/ssh") == {"key": None, "message": "No ssh key was found on this PC."}
    assert not a.w.cloud.groups


# ---------------------------------------------------------------- the GPUs and the preview


def test_the_gpus_with_their_prices(a):
    got = a.call("GET", "/gpus")["gpus"]
    assert [(g["id"], g["name"], g["vram_gb"], g["prices"]) for g in got] == [
        (tm.G3090, "RTX 3090 (24 GB)", 24, {"high": 0.2, "batch": 0.05}),
        (tm.G4090, "RTX 4090 (24 GB)", 24, {"high": 0.34, "batch": 0.05}),
    ]
    a.w.cloud.off = True
    assert a.call("GET", "/gpus", status=502)["message"]


def test_how_many_are_free_is_asked_for_one_order(a):
    assert a.call("POST", "/free", {"order": ORDER})["free"]["high"] == 12
    assert a.w.cloud.asked["gpu_classes"] == [tm.G3090]
    a.call("POST", "/free", {"order": {"gpus": ["none"]}}, status=409)
    a.call("POST", "/free", {}, status=400)


def test_the_preview_orders_nothing_and_says_what_goes_up_and_what_fits(a):
    p = a.preview()
    assert p["job"] == "t1" and p["needs_confirm"] and p["can_send"] and p["warnings"] == ["Batch size 8 is a lot."]
    assert [d["name"] for d in p["datasets"]] == ["anna"] and p["files"][0]["bytes"] == 64
    assert [o["key"] for o in p["files"][0]["options"]] == ["upload", "bucket"]
    assert [g["fit"]["level"] for g in p["gpus"]] and p["gpus"][0]["prices"]["high"] == 0.2
    assert p["order"]["priority"] == "high" and p["order"]["window_hours"] == 8
    assert 20 <= p["order"]["disk_gb"] <= 250 and 24 <= p["order"]["ram_gb"] <= 60
    assert not a.w.cloud.groups and a.w.mgr.sends() == []


def test_blocks_that_are_swapped_ask_for_ram(a):
    small = a.preview()["order"]["ram_gb"]
    a.draft.config["block_swap"] = 25
    assert small < a.preview()["order"]["ram_gb"] <= 60


@pytest.mark.parametrize("name", ["my:run", "what?", "nul", "COM1.v2"])
def test_a_run_whose_files_windows_cannot_store_is_not_sent(a, name):
    """The disk goes with the machine: its files would be lost."""
    a.draft.job = name
    p = a.preview()
    assert not p["can_send"] and "Windows" in p["blockers"][0]["reason"]
    a.press(p, status=409)
    assert not a.w.market.rentals()


def test_a_run_that_does_not_fit_says_so(a, monkeypatch):
    monkeypatch.setitem(a.w.cloud.classes, tm.G3090, {"name": "RTX 3060 (4 GB)"})
    levels = {g["id"]: g["fit"]["level"] for g in a.preview()["gpus"]}
    assert levels[tm.G3090] == "no"


def test_a_model_behind_a_login_is_said_before_the_order(a):
    """No token is ever sent to a machine that belongs to somebody else."""
    a.behind_login = ["org/closed-model"]
    p = a.preview()
    (said,) = [t for t in p["warnings"] if "org/closed-model" in t]
    assert "Hugging Face" in said and p["can_send"]


def test_the_preview_works_without_an_answer_from_saladcloud(a):
    a.w.cloud.off = True
    p = a.preview()
    assert p["gpus"] == [] and p["gpus_message"] and p["files"]


def test_a_side_question_that_fails_keeps_nothing_back(a):
    def broken(*args):
        raise RuntimeError("no answer")

    for name in ("bucket", "hf_signed_in", "refresh_zips", "login_needed"):
        setattr(a.hooks, name, broken)
    p = a.preview()
    assert p["bucket"] == {"default": None, "signed_in": None} and p["zip_notes"] == [] and p["can_send"]


def test_a_stale_draft_and_a_set_of_runs_are_refused(a):
    a.call("POST", "/preview", {"id": "d1", "rev": 1}, status=409)
    a.draft.run_as = {"mode": "seeds", "seeds": "1 2"}
    assert a.preview(status=409)["error"] == "seeds"


# ---------------------------------------------------------------- a send


def test_one_press_orders_one_machine_and_shows_the_send(a):
    got = a.press(a.preview())
    s = got["send"]
    assert got["state"] == "sent" and s["job"] == "t1" and s["machine"].startswith("salad:rulz-trainer-")
    assert s["per_hour"] == 0.2 and s["actions"] == {"cancel": True, "stop": False, "dismiss": False}
    assert [x["label"] for x in s["steps"]][:3] == ["Order the machine", "Machine starting", "Connect"]
    assert len(a.w.cloud.groups) == 1 and a.w.rental()["limit"] == 5.0
    assert a.call("GET", "/sends")["sends"][0]["id"] == a.call("GET", f"/sends/{s['id']}")["send"]["id"] == s["id"]


def test_a_press_that_is_repeated_orders_nothing_more(a, tmp_path, monkeypatch):
    p = a.preview()
    first = a.press(p)
    again = a.press(p)
    assert again["repeat"] and again["send"]["id"] == first["send"]["id"]
    assert a.press(p, 2, status=409)["error"] == "preview_gone"
    a.w.restart()
    b = App(tmp_path, monkeypatch, world=a.w)
    assert b.press(p, change={"dollars": 7.0}, status=409)["error"] == "start_key_reused"
    after = b.press(p)
    assert after["repeat"] and after["send"]["id"] == first["send"]["id"]
    assert b.press(p, change={"dollars": 6.0}, status=409)["error"] == "start_key_reused"
    assert b.press(p, 2, status=409)["error"] == "preview_gone"
    assert len(b.w.cloud.groups) == len(b.w.mgr.sends()) == 1


def test_a_send_says_where_to_follow_it_and_a_second_one_of_its_name_waits(a):
    assert "GPUs page" in a.press(a.preview())["message"]
    said = a.press(a.preview(), 2, status=409)["message"]
    assert "A run called t1 is already on its way." in said and "another name" in said and "queue" not in said
    assert len(a.w.cloud.groups) == 1


@pytest.mark.parametrize("sent", [True, False])
def test_a_press_that_was_cut_short_never_orders_a_second_time(a, tmp_path, monkeypatch, sent):
    """The program ends before the answer: with the send saved it is found, without it nobody can tell."""
    p, create = a.preview(), a.w.mgr.create

    class Killed(BaseException):
        pass

    def cut(*args, **kw):
        if sent:
            create(*args, **kw)
        raise Killed

    a.w.mgr.create = cut
    (route,) = [r for r in a.routes if r.path == f"{URL}/sends" and "POST" in r.methods]
    with pytest.raises(Killed):
        route.endpoint(body=a.body(p))
    a.w.restart()
    b = App(tmp_path, monkeypatch, world=a.w)
    got = b.press(p, status=200 if sent else 502)
    assert got["repeat"] and got["state"] == ("sent" if sent else "unknown")
    assert len(b.w.cloud.groups) == len(b.w.mgr.sends()) == int(sent)


def test_an_order_without_a_clear_answer_shows_the_send_and_is_not_made_again(a, monkeypatch):
    p = a.preview()

    def rent(*args):
        raise OSError("the disk is full")

    monkeypatch.setattr(a.w.market, "rent", rent)
    got = a.press(p, status=202)
    assert got["state"] == "uncertain" and got["send"]["job"] == "t1" and got["message"]
    assert a.press(p, status=202)["repeat"] and len(a.w.mgr.sends()) == 1


def test_a_press_that_nobody_can_tell_about_is_not_made_again(a, monkeypatch):
    p, create = a.preview(), a.w.mgr.create

    def broken(*args, **kw):
        raise RuntimeError(f"a text with {tm.KEY}")

    a.w.mgr.create = broken
    assert a.press(p, status=502)["state"] == "unknown"
    a.w.mgr.create = create
    assert a.press(p, status=502)["repeat"] and a.w.mgr.sends() == []


def test_an_order_whose_answer_cannot_be_saved_is_still_shown(a, monkeypatch):
    p = a.preview()

    def finish(*args):
        raise saladroutes.ApiError(503, "keys", "nothing is rented")

    monkeypatch.setattr(saladroutes.S.SendKeys, "finish", finish)
    assert a.press(p)["state"] == "sent"


def test_an_error_after_the_order_is_no_proof_that_nothing_was_ordered(a):
    p, create = a.preview(), a.w.mgr.create

    def lost(*args, **kw):
        made = create(*args, **kw)
        a.w.mgr._drop(made["id"])
        raise rulz_send.SendError("No send.")

    a.w.mgr.create = lost
    assert a.press(p, status=502)["state"] == "unknown"
    a.w.mgr.create = create
    assert a.press(p, status=502)["repeat"] and len(a.w.cloud.groups) == 1


def test_a_price_that_rose_orders_nothing_and_the_press_can_be_made_again(a):
    p = a.preview()
    a.w.cloud.prices[tm.G3090] = "0.25"
    got = a.press(p, status=409)
    assert got["error"] == "price" and got["new_price"] == 0.25 and got["state"] == "refused"
    assert not a.w.cloud.groups and a.w.mgr.sends() == []
    assert a.press(p, change={"price": 0.25})["state"] == "sent"


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"confirm": False}, 400),
        ({"start_key": "x"}, 400),
        ({"order": None}, 400),
        ({"order": {**ORDER, "image": "somebody/else"}}, 400),
        ({"preview": "gone"}, 409),
        ({"uploads_hash": "0" * 64}, 409),
        ({"confirm_uploads": False}, 409),
        ({"choices": {}}, 409),
        ({"order": {**ORDER, "dollars": 0.001}}, 409),
        ({"order": {**ORDER, "dollars": None}}, 409),
        ({"order": {**ORDER, "gpus": ["none"]}}, 409),
        ({"choices": {"f0": "bucket"}, "bucket": "me/models"}, 409),
    ],
)
def test_a_press_that_is_not_right_orders_nothing(a, change, code):
    p = a.preview()
    a.press(p, status=code, **change)
    assert not a.w.cloud.groups and a.w.mgr.sends() == []
    assert a.press(p, 2)["state"] == "sent"  # (the preview is still there)


def test_a_dataset_that_changed_since_the_preview_is_not_sent(a):
    p = a.preview()
    (a.w.root / "sets" / "anna" / "9.png").write_bytes(b"new")
    assert a.press(p, status=409)["error"] == "changed"
    assert not a.w.cloud.groups


def test_a_run_that_cannot_be_sent_is_not(a):
    a.draft.config["dataset_dir"] = str(a.w.root / "sets" / "gone")
    p = a.preview()
    assert p["blockers"] and not p["can_send"]
    assert a.press(p, status=409)["error"] == "blocked"


def test_a_bucket_is_used_once_it_is_confirmed(a):
    p = a.preview()
    s = a.press(p, choices={"f0": "bucket"}, bucket="me/models", bucket_confirmed=True)["send"]
    assert a.w.mgr._raw(s["id"])["choices"][str(a.model)] == {"how": "bucket", "bucket": "me/models"}


def test_cancel_before_the_run_ends_the_machine(a):
    s = a.send()
    a.call("POST", f"/sends/{s['id']}/cancel", {}, status=400)
    got = a.call("POST", f"/sends/{s['id']}/cancel", {"confirm": True}, client=a.far)["send"]
    assert got["state"] == "cancelled" and a.w.cleared()
    assert a.call("POST", f"/sends/{s['id']}/dismiss", {}) == {"ok": True, "id": s["id"]}
    assert a.call("GET", "/sends")["sends"] == []


@pytest.fixture
def m(tmp_path, monkeypatch):
    from test_rulz_salad_moves import MoveWorld

    return App(tmp_path, monkeypatch, MoveWorld(tmp_path, monkeypatch))


def test_a_send_says_how_its_run_goes_on(m):
    sid = m.press(m.preview(), change={"moves": 3})["send"]["id"]
    m.w.until(lambda: m.w.view(sid)["state"] == "running")
    m.w.m.train(40)
    m.w.until(lambda: m.w.state_here(40), limit=60)

    def send():
        s = m.call("GET", f"/sends/{sid}")["send"]
        return s["moves"], s["between"], s["moved"], s["actions"]["stop"], s["actions"]["cancel"], bool(s["run_id"])

    def machine():
        (row,) = m.call("GET", "/machines")["machines"]
        return row["state"], row["moves"], row["moves_max"], row["on"]

    assert send() == (0, False, None, True, False, True) and machine() == ("running", 0, 3, True)
    m.w.lose(3600)
    m.w.until(lambda: m.w.view(sid)["between"])
    assert send() == (0, True, None, False, False, True) and machine() == ("moving", 1, 3, False)
    s = m.call("GET", f"/sends/{sid}")["send"]  # (said once)
    assert s["warnings"] == [] and "looks for another" in next(row["text"] for row in s["steps"] if row["key"] == "run")
    m.w.until(lambda: m.w.raw(sid)["turn"] == 2, limit=600)
    moves, between, moved, *rest = send()
    assert (moves, between, rest) == (1, True, [False, True, True]) and "continues from step 40" in moved
    assert machine() == ("running", 1, 3, True)
    m.w.again(sid)
    moves, between, moved, *rest = send()
    assert (moves, between, rest) == (1, False, [True, False, True]) and "continued from step 40" in moved


def test_the_form_begins_with_five_moves_and_says_what_can_be_lost(a):
    p = a.preview()
    assert p["order"]["moves"] == 5 and p["goes_on"] == {"states": True, "every": "250 steps"}
    a.draft.config.update(save_every=2, save_every_unit="epochs", save_state=False)
    assert a.preview()["goes_on"] == {"states": True, "every": "2 epochs"}
    a.draft.config.update(save_state_every=100)
    assert a.preview()["goes_on"]["every"] == "100 steps"
    a.draft.config.update(race="a: {}\nb: {}")
    p = a.preview()
    assert p["goes_on"] == {"states": False, "every": None} and p["order"]["moves"] == 1  # (it can only begin again)


@pytest.mark.parametrize("moves", [21, -1, 1.5, "many"])
def test_a_number_of_moves_that_cannot_be_is_refused(a, moves):
    assert "number of times" in a.press(a.preview(), change={"moves": moves}, status=409)["message"]
    assert not a.w.cloud.groups


def test_stopping_the_run_brings_its_files_here_first(a):
    sid = a.training()
    s = a.call("GET", f"/sends/{sid}")["send"]
    assert s["stopping"] is False and s["actions"] == {"cancel": False, "stop": True, "dismiss": False}
    a.call("POST", f"/sends/{sid}/stop", {}, status=400)
    a.call("POST", f"/sends/{sid}/stop", {"confirm": True}, client=a.far)
    assert ("stop", "--job", "t1") in a.w.m.calls
    s = a.call("GET", f"/sends/{sid}")["send"]  # (and it says so until the run has ended)
    assert s["stopping"] is True and s["actions"] == {"cancel": False, "stop": False, "dismiss": False}
    a.w.finish_runs()
    assert a.w.run_out(sid)["state"] == "done" and a.w.here("t1/extra.bin").exists() and a.w.cleared()


def by_hand(a, name="by-hand", image="ghcr.io/speedyrulz/rulz-trainer-salad:1", state="running"):
    """A group that this app did not make."""
    rows = [{"id": name, "machine_id": name, "state": "running", "plan": [("running", 9e12)]}]
    a.w.cloud.groups[name] = {
        "name": name,
        "replicas": 1,
        "priority": "high",
        "status": state,
        "ready_at": 0,
        "container": {"image": image, "priority": "high", "resources": {"gpu_classes": [tm.G3090]}},
        "rows": rows if state == "running" else [],
    }


def test_stop_means_the_run_of_this_send_and_no_other_of_that_name(a):
    sid = a.training()
    own = a.w.box(a.w.rental()["label"])
    by_hand(a)
    other = a.w.box("by-hand")
    a.w.cloud.sleep(60)
    other.run("t1")
    a.w.pass_time(300)
    assert len(a.w.fleet.runs(state="running", job="t1")) == 2
    a.call("POST", f"/sends/{sid}/stop", {"confirm": True})
    assert ("stop", "--job", "t1") in own.calls and not [c for c in other.calls if c[0] == "stop"]


def test_a_send_that_is_over_stops_no_other_run(a):
    """An old page still shows it, and by now another run has its name."""
    sid = a.training()
    a.w.finish_runs()
    a.w.run_out(sid)
    a.w.cleared()
    a.w.boxes.clear()
    a.training(2)
    assert a.call("POST", f"/sends/{sid}/stop", {"confirm": True}, status=409)["error"] == "over"
    assert not [c for c in a.w.m.calls if c[0] == "stop"]


def test_a_machine_that_does_not_answer_a_stop_is_said(a):
    sid = a.training()
    a.w.m.down = True
    got = a.call("POST", f"/sends/{sid}/stop", {"confirm": True}, status=409)
    assert "Stop the machine" in got["message"]
    s = a.call("GET", f"/sends/{sid}")["send"]
    assert s["stopping"] is False and s["actions"]["stop"]  # (so that it can be asked again)


def test_a_send_that_is_not_there(a):
    for path in ("/sends/none", "/sends/no such"):
        a.call("GET", path, status=404)
    a.call("POST", "/sends/none/cancel", {"confirm": True}, status=404)


# ---------------------------------------------------------------- the machines


def test_the_machines_with_what_they_cost(a):
    assert a.call("GET", "/machines")["machines"] == []
    sid = a.training()
    a.w.pass_time(1800)
    (m,) = a.call("GET", "/machines")["machines"]
    assert m["id"] == a.w.rental()["id"] and m["send"] == sid and m["job"] == "t1" and m["gpu"] == "RTX 3090 (24 GB)"
    assert m["limit"] == 5.0 and 0.09 < m["spent"] < 0.2 and m["open"] and m["on"] and m["price"] == 0.2
    assert "place" not in m and "spec" not in m and m["window_hours"] == 8
    over = a.call("GET", "")
    assert over["open"] == 1 and over["per_hour"] == 0.2 and over["others"] == 0


def test_while_the_machines_cannot_be_read_nobody_says_that_nothing_is_billed(a):
    a.training()
    a.w.market.path.write_text("{", encoding="utf-8")
    over = a.call("GET", "")
    assert (over["open"], over["per_hour"], over["others"]) == (None, None, None) and over["message"]


def test_other_machines_are_none_only_after_a_look_that_worked(a):
    others = lambda: a.call("GET", "")["others"]  # noqa: E731
    assert others() is None  # (nobody has looked yet)
    a.training()
    a.w.pass_time(300)
    assert others() == 0
    a.w.cloud.off = True
    a.w.pass_time(300, errors=True)
    assert others() is None
    a.w.cloud.off = False
    a.w.pass_time(300)
    assert others() == 0
    a.w.cloud.sleep(3600)  # (the app was closed for an hour)
    assert others() is None
    a.w.pass_time(300)
    for path in (a.w.fleet.state_file, a.w.fleet.bak_file):
        path.write_text("{", encoding="utf-8")
    assert others() is None and a.call("GET", "")["open"] == 1


def test_a_machine_that_runs_again_after_its_end_is_not_counted_twice(a):
    a.training()
    a.w.pass_time(300)
    rec = a.w.market._record(a.w.rental()["id"])
    a.w.market._put(rec, state="stopped", stopped_at=a.w.cloud.t)
    assert a.w.rental()["on"] and a.call("GET", "")["others"] == 0


def test_a_machine_that_has_just_ended_is_nobody_elses(a):
    """The Fleet looks at the project every 2 minutes, and saw it running."""
    a.training()
    a.w.pass_time(300)
    a.w.market.destroy(a.w.rental()["id"])
    while not a.w.rental()["state"] == "gone":
        a.w.cloud.sleep(5)
        a.w.market.tick()
    assert a.w.fleet.read()["instances"][a.w.rental()["id"]]["status"] == "running"
    assert a.call("GET", "")["others"] == 0


def test_two_machines_of_one_rental_are_both_billed(m):
    sid = m.press(m.preview(), change={"moves": 3})["send"]["id"]
    m.w.until(lambda: m.w.view(sid)["state"] == "running")
    group = m.w.cloud.groups[m.w.rental()["label"]]
    old = group["rows"][0]
    m.w.lose()
    group["rows"].insert(0, old)
    m.w.until(lambda: len([r for r in group["rows"] if r["state"] == "running"]) == 2, limit=200)
    m.w.pass_time(60)
    (row,) = m.call("GET", "/machines")["machines"]
    assert row["on"] is True and row["running"] == 2 and m.call("GET", "")["per_hour"] == 0.4


def test_a_price_that_rose_is_the_one_of_the_card(m):
    sid = m.press(m.preview())["send"]["id"]
    m.w.until(lambda: m.w.view(sid)["state"] == "running")
    m.w.market._put(m.w.rental(), rate=0.3)
    (row,) = m.call("GET", "/machines")["machines"]
    assert row["price"] == 0.3 and row["running"] == 1


def test_a_machine_that_this_app_did_not_order_is_counted_apart(a):
    a.training()
    by_hand(a)
    a.w.pass_time(300)
    over = a.call("GET", "")
    assert (over["open"], over["others"]) == (1, 1)
    a.w.cloud.groups["by-hand"].update(status="stopped", rows=[])
    a.w.pass_time(300)
    assert a.call("GET", "")["others"] == 0


def test_the_planned_end_is_in_the_time_of_this_pc(a):
    a.w.cloud.ahead = 3000
    a.training()
    a.w.pass_time(120)
    (m,) = a.call("GET", "/machines")["machines"]
    assert 7 < (m["ends_at"] - a.w.cloud.t) / 3600 <= 8.01


def test_the_planned_end_is_shown_only_once_saladcloud_has_confirmed_it_on_the_running_machine(a):
    a.training()
    shown = lambda: a.call("GET", "/machines")["machines"][0]["ends_at"]  # noqa: E731
    put = lambda **kw: a.w.market._put(a.w.market._record(a.w.rental()["id"]), **kw)  # noqa: E731
    a.w.pass_time(120)
    assert shown()
    put(held="group")
    assert shown() is None
    put(held="machine", alerts={"end": "SaladCloud has not confirmed that it ends it by itself."})
    assert shown() is None


def test_a_look_shows_the_trainers_groups_that_this_app_did_not_make(a):
    by_hand(a)
    by_hand(a, "web-shop", "shop:1")
    assert a.call("GET", "/machines")["machines"] == []
    (m,) = a.call("GET", "/machines?look=1")["machines"]
    assert m["id"] == "salad:by-hand" and m["ours"] is False and m["on"] and m["limit"] is None
    a.machine("salad:web-shop", "stop", 409)
    assert a.w.cloud.groups["web-shop"]["status"] == "running"
    a.machine(m["id"], "stop", project=m["project"])
    a.w.pass_time(60)
    assert a.w.cloud.groups["by-hand"]["status"] == "stopped"  # (stopped, not removed: it is not the app's)
    assert [m["on"] for m in a.call("GET", "/machines?look=1")["machines"]] == [False]
    by_hand(a)  # (started again in the Portal: the old record says nothing about that)
    (m,) = a.call("GET", "/machines?look=1")["machines"]
    assert m["on"] and m["open"] and m["state"] == "running"


def test_a_machine_is_stopped_from_any_device(a):
    sid = a.training()
    rid = a.w.rental()["id"]
    a.call("POST", f"/machines/{rid}/stop", {}, status=400)
    a.call("POST", f"/machines/{rid}/stop", {"confirm": True}, status=400)  # (of which project?)
    got = a.machine(rid, "stop", client=a.far)
    assert got["ok"] and got["taken"] and not any(g["rows"] for g in a.w.cloud.groups.values())
    assert a.w.rental()["want"] == "gone"  # (its group is removed too: it would count toward the quota)
    assert a.w.cleared() and a.w.view(sid)["state"] == "failed"
    a.machine("salad:rulz-trainer-none", "stop", 404)
    a.machine("7", "stop", 404)


def test_a_stop_that_saladcloud_did_not_take_yet_is_not_said_to_be_taken(a, monkeypatch):
    a.training()
    a.w.cloud.off = True
    got = a.machine(a.w.rental()["id"], "stop")
    assert got["ok"] and got["taken"] is False
    a.w.market._put(a.w.market._record(a.w.rental()["id"]), stop_taken=True, stop_took=a.w.cloud.t - 100)
    assert a.machine(a.w.rental()["id"], "stop")["taken"] is False  # (it took one before, and not this one)
    monkeypatch.setattr(a.w.market, "_act_now", lambda rid: None)
    assert a.machine(a.w.rental()["id"], "stop")["taken"] is False  # (nothing could be sent, such as without a key)
    monkeypatch.undo()
    a.w.cloud.off = False
    assert a.w.cleared()


def rental_elsewhere(a, state):
    """A rental of this app in another project, whose group has the name of one in the project of the settings."""
    a.training()
    rec = a.w.market._record(a.w.rental()["id"])
    a.w.market._add({**rec, "id": "salad:by-hand", "label": "by-hand", "place": ["org", "old"], "state": state, "send": None})
    by_hand(a)
    a.w.cloud.sleep(60)
    return tm.sm.mark(("org", "old")), tm.sm.mark(a.w.market.api.place)


def test_a_stop_means_the_machine_that_was_shown_not_another_projects_of_that_name(a):
    old, here = rental_elsewhere(a, "gone")
    past, m = (m for m in a.call("GET", "/machines?look=1")["machines"] if m["id"] == "salad:by-hand")
    assert (past["project"], past["open"]) == (old, False) and (m["project"], m["open"], m["ours"]) == (here, True, False)
    a.machine(m["id"], "stop", project=m["project"])
    a.w.pass_time(60)
    group = a.w.cloud.groups["by-hand"]
    assert group["status"] == "stopped" and not group["rows"]


def test_two_projects_machines_of_one_name_are_both_shown(a):
    old, here = rental_elsewhere(a, "running")
    rows = [m for m in a.call("GET", "/machines?look=1")["machines"] if m["id"] == "salad:by-hand"]
    assert [(m["project"], m["ours"]) for m in rows] == [(old, True), (here, False)]
    assert "Portal" in a.machine("salad:by-hand", "stop", 409, project=here)["message"]
    for what, project in (("limit", here), ("forget", here), ("stop", tm.sm.mark(("org", "third")))):
        a.machine("salad:by-hand", what, 404, project=project, dollars=9)
    assert a.w.cloud.groups["by-hand"]["rows"]


def test_a_stop_works_while_saladcloud_lists_nothing(a):
    """What the app ordered needs no look at the list first."""
    a.training()
    a.w.cloud.trouble += [("GET", "gpu-classes", 500)] * 9
    a.machine(a.w.rental()["id"], "stop")
    assert not any(g["rows"] for g in a.w.cloud.groups.values())


def test_a_stop_works_while_the_list_of_machines_cannot_be_read(a):
    a.training()
    rid = a.w.rental()["id"]
    a.w.market.path.write_text("{", encoding="utf-8")
    got = a.machine(rid, "stop", 409)
    assert not any(g["rows"] for g in a.w.cloud.groups.values())
    assert got["error"] == "state" and "took the stop" in got["message"] and "Portal" in got["message"]


def test_a_group_of_somebody_else_is_not_stopped_while_the_list_cannot_be_read(a):
    by_hand(a)
    by_hand(a, "web-shop", "shop:1")
    a.w.market.path.parent.mkdir(parents=True, exist_ok=True)
    a.w.market.path.write_text("{", encoding="utf-8")
    assert a.machine("salad:web-shop", "stop", 409)["error"] == "other"
    assert "took the stop" in a.machine("salad:by-hand", "stop", 409)["message"]
    assert [bool(a.w.cloud.groups[n]["rows"]) for n in ("web-shop", "by-hand")] == [True, False]


def test_one_damaged_record_does_not_hide_the_other_machines(a):
    a.training()
    data = json.loads(a.w.market.path.read_text(encoding="utf-8"))
    data["rentals"].insert(0, {"id": "salad:rulz-trainer-00000000", "state": "running", "want": "run"})
    a.w.market.path.write_text(json.dumps(data), encoding="utf-8")
    assert len(a.call("GET", "/machines")["machines"]) == 2
    a.machine(data["rentals"][1]["id"], "stop")


def test_the_limit_can_be_changed(a):
    a.training()
    rid = a.w.rental()["id"]
    assert a.machine(rid, "limit", dollars=9)["machine"]["limit"] == 9
    for wrong in (0, 5000, "much", None, True):
        a.machine(rid, "limit", 409, dollars=wrong)
    assert a.w.rental()["limit"] == 9


def test_a_machine_that_was_left_alone_is_shown_when_it_still_runs_and_its_send_is_over(a):
    """Left alone means that: it is not ended later, and nobody says that the app keeps trying."""
    sid = a.training()
    rid = a.w.rental()["id"]
    a.w.cloud.off = True
    a.w.pass_time(600, errors=True)
    assert a.call("GET", "/machines")["machines"][0]["can_forget"] is True
    a.machine(rid, "forget")
    (m,) = a.call("GET", "/machines")["machines"]
    assert m["can_forget"] is False and m["left_alone"] is True and not m["open"]  # (nobody saw it end)
    a.w.pass_time(60, errors=True)
    s = a.call("GET", f"/sends/{sid}")["send"]
    assert s["state"] == "failed" and "portal.salad.com" in s["error"] and "keeps trying" not in s["error"]
    a.w.cloud.off = False
    a.w.pass_time(600, errors=True)
    assert tm.group(a.w.cloud)["rows"]
    (m,) = a.call("GET", "/machines?look=1")["machines"]
    assert m["id"] == rid and m["on"] and m["open"]
    a.call("POST", f"/sends/{sid}/dismiss", {})
    a.machine(rid, "stop")
    assert a.w.cleared() and a.call("GET", "/machines")["machines"][0]["left_alone"] is False


def test_a_machine_that_can_be_reached_is_not_left_alone(a):
    a.training()
    rid = a.w.rental()["id"]
    assert a.call("GET", "/machines")["machines"][0]["can_forget"] is False
    assert a.machine(rid, "forget", 409)["error"] == "refused"
    assert a.w.rental()["open"]


def test_texts_name_the_portal_and_no_secret(a):
    a.training()
    a.w.market._put(a.w.market._record(a.w.rental()["id"]), alerts={"x": f"Check in {tm.sm.PORTAL} that 10.1.2.3 is off."})
    text = json.dumps(a.call("GET", "/machines"))
    assert "portal.salad.com" in text and "10.1.2.3" not in text
