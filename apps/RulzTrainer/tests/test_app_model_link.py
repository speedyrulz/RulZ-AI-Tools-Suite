"""Stage 3d of the new UI (docs/new-ui-contract.md, "The model link and the Civitai token"): POST /draft/check-link,
GET / PUT / DELETE /train/civitai-token, the either-or note under transformer_link, and the token's secrecy.

No network: every test stubs the link check at its hook. The Civitai token file is a temporary one and CIVITAI_TOKEN
is removed from the environment (the owner's real token is never read)."""
import json
import logging
import sys
import threading
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402

from rulztrainer import modellink  # noqa: E402
from rulztrainer.app import api, linkroutes, security  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
PROXIED = {"x-forwarded-for": "100.64.0.9"}
LINK = "https://civitai.com/models/101055?modelVersionId=128078"
PINNED = "https://civitai.com/api/download/models/128078?fileId=1"
TOKEN_URL = "/api/v1/train/civitai-token"
SENTINEL = "Zq9SentinelTok3nABCDEFGH_xyz"  # a well-formed Civitai key nobody has


@pytest.fixture(autouse=True)
def no_real_token(tmp_path, monkeypatch):
    monkeypatch.setattr(modellink, "TOKEN_FILE", tmp_path / "home" / "civitai_token.json")
    monkeypatch.delenv("CIVITAI_TOKEN", raising=False)


class World:
    def __init__(self, tmp: Path, check=None, link_clash=webui.link_clash_message, **extra):
        self.tmp = tmp
        self.checks: list = []
        self.check = check or (lambda cfg: (True, "a file, 6.5 GB, Civitai model 101055 version 128078", PINNED))

        def check_hook(cfg):
            self.checks.append(str(cfg.transformer_link))
            return self.check(cfg)

        hooks = api.Hooks(version="t", job=JobState(job_file=tmp / "job.json"), history_root=lambda: tmp / "history",
                          form_factory=webui.headless_form, draft_file=tmp / ".webui_draft.json", gpus=lambda: ["cpu"],
                          check_link=check_hook, link_clash=link_clash,
                          civitai_token_status=lambda: modellink.civitai_token_status(),
                          civitai_token_line=lambda: webui.civitai_token_line(),
                          civitai_token_save=lambda v, r: webui.save_civitai_token_action(v, r),
                          civitai_token_clear=lambda r: webui.clear_civitai_token_action(r), **extra)
        self.hooks = hooks
        self.app = FastAPI()
        self.ui = api.mount(self.app, hooks, dist_dir=tmp / "dist", names=set())
        self.client = TestClient(self.app, base_url=BASE, client=HERE, raise_server_exceptions=False)
        self.token = {security.TOKEN_HEADER: self.ui.tokens.issue()}

    def draft(self) -> dict:
        return self.client.get("/api/v1/draft").json()

    def patch(self, changes: dict) -> dict:
        d = self.ui.draft()
        r = self.client.patch("/api/v1/draft", json={"id": d.id, "rev": d.rev, "set": changes}, headers=self.token)
        assert r.status_code == 200 and r.json()["skipped"] == [], r.text
        return r.json()

    def check_link(self, ident=None, rev=None):
        d = self.ui.draft()
        body = {"id": d.id if ident is None else ident, "rev": d.rev if rev is None else rev}
        return self.client.post("/api/v1/draft/check-link", json=body, headers=self.token)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def direct(world, changes: dict) -> None:
    """A PATCH made on the draft itself while a check runs (as another browser's request would)."""
    d = world.ui.draft()
    status, out = d.patch({"id": d.id, "rev": d.rev, "set": changes})
    assert status == 200 and out["skipped"] == [], out


# ---------------------------------------------------------------- check-link


def test_check_link_pins_the_link_as_an_ordinary_change(world):
    before = world.patch({"transformer_link": LINK})
    r = world.check_link()
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["ok"] is True and out["applied"] is True and out["link"] == PINNED
    assert out["text"].startswith("a file, 6.5 GB")
    assert out["draft"]["rev"] == before["rev"] + 1 and out["draft"]["values"]["transformer_link"] == PINNED
    assert out["draft"]["fields"]["transformer_link"]["yours"] is True
    assert out["draft"]["undo"] is None  # (no Undo of its own)
    assert world.checks == [LINK]
    saved = json.loads((world.tmp / ".webui_draft.json").read_text(encoding="utf-8"))
    assert saved["rev"] == before["rev"] + 1 and saved["form"]["transformer_link"] == PINNED


def test_a_link_changed_during_the_check_is_not_written_over(world):
    world.patch({"transformer_link": LINK})
    other = "https://civitai.com/models/7"

    def check(cfg):
        direct(world, {"transformer_link": other})  # (the person typed another link meanwhile)
        return True, "found", PINNED

    world.check = check
    r = world.check_link()
    out = r.json()
    assert r.status_code == 200 and out["ok"] is True and out["applied"] is False and out["link"] == PINNED
    assert out["draft"]["values"]["transformer_link"] == other
    after = world.ui.draft()
    assert out["draft"]["rev"] == after.rev
    saved = json.loads((world.tmp / ".webui_draft.json").read_text(encoding="utf-8"))
    assert saved["form"]["transformer_link"] == other and saved["rev"] == after.rev


def test_a_draft_replaced_during_the_check_is_not_written_over(world):
    world.patch({"transformer_link": LINK})

    def check(cfg):
        d = world.ui.draft()
        assert d.reset_checked(d.id, d.rev, "Reset")[0] == 200
        return True, "found", PINNED

    world.check = check
    out = world.check_link().json()
    assert out["applied"] is False and out["draft"]["values"]["transformer_link"] == ""


@pytest.mark.parametrize("how", ["load", "reset"])
def test_a_replacement_holding_the_same_link_is_not_written_into(world, how):
    """A Load (or a Reset, the link typed again) during the check keeps the draft's id and leaves the same link in the
    box: these are other settings all the same, so the pin is not written (the replace generation moved)."""
    world.patch({"transformer_link": LINK})
    seen = {}

    def check(cfg):
        d = world.ui.draft()
        if how == "load":
            assert d.replace_checked(d.id, d.rev, config=d.form.to_config(), source="path", name="x.yaml",
                                     what="Load x.yaml")[0] == 200
        else:
            assert d.reset_checked(d.id, d.rev, "Reset")[0] == 200
            direct(world, {"transformer_link": LINK})
        seen["rev"] = world.ui.draft().rev
        return True, "found", PINNED

    world.check = check
    out = world.check_link().json()
    assert out["ok"] is True and out["applied"] is False and out["link"] == PINNED
    assert out["draft"]["values"]["transformer_link"] == LINK and out["draft"]["rev"] == seen["rev"]
    saved = json.loads((world.tmp / ".webui_draft.json").read_text(encoding="utf-8"))
    assert saved["form"]["transformer_link"] == LINK and saved["rev"] == seen["rev"]


def test_a_pin_a_rule_changes_again_is_not_applied(world, monkeypatch):
    """applied is true only when the draft serves the pinned link afterwards."""
    world.patch({"transformer_link": LINK})
    d = world.ui.draft()
    real = d._patch

    def ruled(body):
        status, out, pending = real(body)
        if status == 200:
            out["values"]["transformer_link"] = "changed by a rule"
        return status, out, pending

    monkeypatch.setattr(d, "_patch", ruled)
    out = world.check_link().json()
    assert out["ok"] is True and out["applied"] is False


def test_another_key_changed_during_the_check_still_takes_the_pin(world):
    start = world.patch({"transformer_link": LINK})["rev"]

    def check(cfg):
        direct(world, {"lora_rank": 48})
        return True, "found", PINNED

    world.check = check
    out = world.check_link().json()
    assert out["applied"] is True and out["draft"]["values"]["transformer_link"] == PINNED
    assert out["draft"]["values"]["lora_rank"] == 48 and out["draft"]["rev"] == start + 2


def test_a_pin_equal_to_the_link_changes_nothing(world):
    rev = world.patch({"transformer_link": PINNED})["rev"]
    out = world.check_link().json()
    assert out["ok"] is True and out["applied"] is False and out["link"] == PINNED and out["draft"]["rev"] == rev


def test_a_refusal_is_a_200_with_its_text(world):
    rev = world.patch({"transformer_link": LINK})["rev"]
    world.check = lambda cfg: (False, "Civitai has no such model or model version (it may have been removed).", "")
    r = world.check_link()
    out = r.json()
    assert r.status_code == 200 and out["ok"] is False and out["applied"] is False and out["link"] == ""
    assert out["text"].startswith("Civitai has no such model") and out["draft"]["rev"] == rev


def test_no_link_is_400(world):
    r = world.check_link()
    assert r.status_code == 400 and r.json() == {"error": "bad_request", "message": linkroutes.NO_LINK}
    assert world.checks == []


def test_a_stale_rev_or_another_id_is_409_and_nothing_is_checked(world):
    d = world.patch({"transformer_link": LINK})
    r = world.check_link(rev=d["rev"] + 1)
    assert r.status_code == 409 and r.json()["error"] == "rev" and r.json()["draft"]["rev"] == d["rev"]
    r = world.check_link(ident="0" * 16)
    assert r.status_code == 409 and r.json()["error"] == "rev"
    assert world.checks == []


def test_a_body_it_does_not_take_is_400(world):
    r = world.client.post("/api/v1/draft/check-link", json={"id": "x", "rev": 0, "link": LINK}, headers=world.token)
    assert r.status_code == 400 and r.json()["error"] == "bad_request"
    r = world.client.post("/api/v1/draft/check-link", json={"id": "x", "rev": 0})
    assert r.status_code == 401  # (the page's token)


def test_a_form_that_cannot_be_read_is_400_invalid(world, monkeypatch):
    world.patch({"transformer_link": LINK})
    d = world.ui.draft()
    real = d.config_value_checked
    broken = {"on": True}

    def maybe(*a, **k):
        if broken["on"]:
            raise ValueError("lora_rank must be a number")
        return real(*a, **k)

    monkeypatch.setattr(d, "config_value_checked", maybe)
    r = world.check_link()
    assert r.status_code == 400 and r.json() == {"error": "invalid",
                                                "message": "A setting is invalid: lora_rank must be a number"}
    broken["on"] = False
    assert world.check_link().status_code == 200  # (the flag was released)


def test_one_check_at_a_time(world):
    world.patch({"transformer_link": LINK})
    entered, go = threading.Event(), threading.Event()

    def slow(cfg):
        entered.set()
        assert go.wait(10)
        return True, "found", PINNED

    world.check = slow
    first: dict = {}
    t = threading.Thread(target=lambda: first.setdefault("r", world.check_link()))
    t.start()
    assert entered.wait(10)
    r = world.check_link()
    assert r.status_code == 409 and r.json() == {"error": "busy", "message": linkroutes.BUSY}
    go.set()
    t.join(10)
    assert first["r"].status_code == 200 and first["r"].json()["applied"] is True


def test_the_flag_is_free_again_after_a_check_that_raised(world):
    world.patch({"transformer_link": LINK})

    def boom(cfg):
        raise RuntimeError("the network broke")

    world.check = boom
    out = world.check_link().json()
    assert out["ok"] is False and out["text"] == "The link could not be checked (RuntimeError)."
    assert "the network broke" not in out["text"]
    world.check = lambda cfg: (True, "found", PINNED)
    assert world.check_link().json()["applied"] is True


def test_a_pin_the_draft_skips_is_not_applied(world, monkeypatch):
    world.patch({"transformer_link": LINK})
    d = world.ui.draft()
    monkeypatch.setattr(d, "hidden", lambda key: key == "transformer_link")
    out = world.check_link().json()
    assert out["ok"] is True and out["applied"] is False and out["draft"]["values"]["transformer_link"] == LINK


def test_the_real_check_goes_through_the_hook_only(tmp_path, monkeypatch):
    """webui.new_ui_hooks wires the stage 3d hooks to the classic functions (looked up at each call)."""
    hooks = webui.new_ui_hooks()
    seen = []
    monkeypatch.setattr(webui, "check_link_config", lambda cfg: seen.append(cfg) or (False, "no", ""))
    assert hooks.check_link("cfg") == (False, "no", "") and seen == ["cfg"]
    assert hooks.link_clash(LINK, "C:/m.safetensors") == webui.link_clash_message(LINK, "C:/m.safetensors") != ""
    assert hooks.civitai_token_status() == {"set": False, "from": None}
    assert hooks.civitai_token_line() == "Civitai token: not set"
    assert hooks.civitai_token_save("short", False)[0] is False
    assert hooks.civitai_token_save(SENTINEL, True) == (False, webui.CIVITAI_REMOTE_PAGE_NOTE)
    assert hooks.civitai_token_clear(False) == (True, "No saved Civitai token to remove.")


# ---------------------------------------------------------------- the either-or note


def test_the_either_or_note_while_a_link_and_a_file_are_set(world):
    clash = webui.link_clash_message(LINK, "C:/models/flux.safetensors")
    assert clash.startswith("Set either the diffusion model file")
    out = world.patch({"transformer_link": LINK, "transformer_file": "C:/models/flux.safetensors"})
    assert out["fields"]["transformer_link"]["note"] == clash
    out = world.patch({"transformer_file": ""})
    assert "note" not in out["fields"]["transformer_link"]
    out = world.patch({"transformer_link": "", "transformer_file": "C:/models/flux.safetensors"})
    assert "note" not in out["fields"]["transformer_link"]


def test_no_note_without_the_hook(tmp_path):
    w = World(tmp_path, link_clash=None)
    out = w.patch({"transformer_link": LINK, "transformer_file": "C:/models/flux.safetensors"})
    assert "note" not in out["fields"]["transformer_link"]


# ---------------------------------------------------------------- the Civitai token


def test_token_status_says_where_it_comes_from_never_the_value(world, monkeypatch):
    r = world.client.get(TOKEN_URL)
    assert r.status_code == 200 and r.json() == {"set": False, "from": None, "line": "Civitai token: not set",
                                                 "local": True}
    assert world.client.get(TOKEN_URL, headers=PROXIED).json()["local"] is False
    monkeypatch.setenv("CIVITAI_TOKEN", SENTINEL)
    r = world.client.get(TOKEN_URL)
    assert r.json() == {"set": True, "from": "env", "line": "Civitai token: from CIVITAI_TOKEN", "local": True}
    assert SENTINEL not in r.text


def test_token_save_and_remove(world):
    r = world.client.put(TOKEN_URL, json={"token": f"  {SENTINEL} "}, headers=world.token)
    assert r.status_code == 200 and r.json() == {"message": "Civitai token saved on this PC.", "set": True,
                                                 "from": "saved", "line": "Civitai token: saved on this PC"}
    assert modellink.civitai_token() == SENTINEL  # (the temporary file)
    r = world.client.delete(TOKEN_URL, headers=world.token)
    assert r.status_code == 200 and r.json() == {"message": "Saved Civitai token removed.", "set": False,
                                                 "from": None, "line": "Civitai token: not set"}
    r = world.client.delete(TOKEN_URL, headers=world.token)
    assert r.json()["message"] == "No saved Civitai token to remove."


def test_token_refusals(world, monkeypatch):
    r = world.client.put(TOKEN_URL, json={"token": "too-short"}, headers=world.token)
    assert r.status_code == 400 and r.json() == {
        "error": "civitai_token", "message": "That does not look like a Civitai API key (make one under Account "
                                             "settings > API keys on civitai.com)."}
    for body in ({}, {"token": 5}, {"token": "x" * 20, "more": 1}, [SENTINEL]):
        r = world.client.put(TOKEN_URL, json=body, headers=world.token)
        assert r.status_code == 400 and r.json() == {"error": "bad_request", "message": linkroutes.TOKEN_BODY}

    def no_disk(token):
        raise OSError("disk full")

    monkeypatch.setattr(modellink, "save_civitai_token", no_disk)
    r = world.client.put(TOKEN_URL, json={"token": SENTINEL}, headers=world.token)
    assert r.status_code == 409 and r.json() == {"error": "save", "message": linkroutes.SAVE_FAILED}

    def locked():
        raise PermissionError("in use")

    monkeypatch.setattr(modellink, "clear_civitai_token", locked)
    r = world.client.delete(TOKEN_URL, headers=world.token)
    assert r.status_code == 409 and r.json() == {"error": "save", "message": linkroutes.CLEAR_FAILED}
    assert world.client.put(TOKEN_URL, json={"token": SENTINEL}).status_code == 401  # (the page's token)


def test_a_status_read_that_fails_after_a_change_is_no_500(world, monkeypatch):
    """The save or removal worked; the status read after it raised: 200 with the message, set and from unknown."""
    def broken():
        raise OSError("the home folder went away")

    r = world.client.put(TOKEN_URL, json={"token": SENTINEL}, headers=world.token)
    assert r.status_code == 200
    monkeypatch.setattr(modellink, "civitai_token_status", broken)
    r = world.client.delete(TOKEN_URL, headers=world.token)
    assert r.status_code == 200 and r.json() == {"message": "Saved Civitai token removed.", "set": None, "from": None,
                                                 "line": ""}
    assert not modellink.TOKEN_FILE.exists()
    r = world.client.put(TOKEN_URL, json={"token": SENTINEL}, headers=world.token)
    assert r.status_code == 200 and r.json() == {"message": linkroutes.SAVED, "set": None, "from": None, "line": ""}
    assert "home folder" not in r.text and SENTINEL not in r.text


def test_token_changes_are_local_only_and_registered(world):
    for method in ("PUT", "DELETE"):
        assert (method, TOKEN_URL) in security.LOCAL_ONLY_ROUTES
        for body in ({"token": SENTINEL}, {"junk": [1]}, None):
            r = world.client.request(method, TOKEN_URL, json=body, headers={**world.token, **PROXIED})
            assert r.status_code == 403 and r.json()["error"] == "local_only", (method, body)
        r = world.client.request(method, TOKEN_URL, content=b"not json", headers={**world.token, **PROXIED})
        assert r.status_code == 403
    assert not modellink.TOKEN_FILE.exists()
    assert ("GET", TOKEN_URL) not in security.LOCAL_ONLY_ROUTES
    assert not any("check-link" in p for _, p in security.LOCAL_ONLY_ROUTES)


# ---------------------------------------------------------------- secrecy


def test_the_token_never_leaves_the_request_that_saves_it(tmp_path, monkeypatch, caplog, capsys):
    """A sentinel token through every way a body can carry it: it is in no answer (body or header), no log line
    (caplog, the console the app prints to, the draft's log hook), not in the draft file nor in what GET /draft, the
    summary, the config download and the schema answer."""
    caplog.set_level(logging.DEBUG)
    logged: list[str] = []
    from rulztrainer.app import draft as draft_mod

    real_init = draft_mod.Draft.__init__

    def init(self, *a, **k):
        k["log"] = logged.append
        real_init(self, *a, **k)

    monkeypatch.setattr(draft_mod.Draft, "__init__", init)
    w = World(tmp_path)
    w.patch({"transformer_link": LINK})
    seen: list = []

    def send(method, path, **kw):
        r = w.client.request(method, path, **kw)
        seen.append(r)
        return r

    put = lambda **kw: send("PUT", TOKEN_URL, headers={**w.token, **kw.pop("headers", {})}, **kw)  # noqa: E731
    assert put(json={"token": SENTINEL}).status_code == 200  # valid
    assert put(json={"token": SENTINEL + "!"}).status_code == 400  # malformed
    assert put(json={"token": SENTINEL + " " + SENTINEL}).status_code == 400
    assert put(json={"token": [SENTINEL]}).status_code == 400  # the wrong type
    assert put(json={"token": SENTINEL, "again": SENTINEL}).status_code == 400  # extra keys
    assert put(json={SENTINEL: SENTINEL}).status_code == 400
    assert put(content=('{"token": "' + SENTINEL + '"').encode(), headers={"content-type": "application/json"}) \
        .status_code == 400  # not JSON
    assert put(content=b'{"token": "\xff' + SENTINEL.encode() + b'"}').status_code == 400  # not UTF-8
    assert put(json={"token": SENTINEL}, headers=PROXIED).status_code == 403

    for error in (ValueError, OSError, RuntimeError, KeyError):
        def raises(token, error=error):
            raise error(f"{token} {SENTINEL}")

        monkeypatch.setattr(modellink, "save_civitai_token", raises)
        r = put(json={"token": SENTINEL})
        assert r.status_code in (400, 409), (error, r.text)

    def quoting(value, remote):  # (a hook whose own text quotes the value back)
        return False, f"Refused {value}"

    monkeypatch.setattr(w.hooks, "civitai_token_save", quoting)
    assert put(json={"token": SENTINEL}).json() == {"error": "civitai_token", "message": linkroutes.NOT_A_KEY}
    monkeypatch.setattr(w.hooks, "civitai_token_save", lambda value, remote: (True, f"Saved {value}"))
    assert put(json={"token": SENTINEL}).json()["message"] == linkroutes.SAVED

    send("GET", TOKEN_URL)
    send("DELETE", TOKEN_URL, headers=w.token)
    for path in ("/api/v1/draft", "/api/v1/draft/summary", "/api/v1/draft/config.yaml", "/api/v1/schema"):
        send("GET", path)
    send("POST", "/api/v1/draft/check-link", json={"id": w.ui.draft().id, "rev": w.ui.draft().rev},
         headers=w.token)
    for r in seen:
        assert SENTINEL not in r.text, (r.request.method, r.request.url, r.text)
        assert all(SENTINEL not in f"{k}: {v}" for k, v in r.headers.items())
    out = capsys.readouterr()
    assert SENTINEL not in out.out and SENTINEL not in out.err
    assert all(SENTINEL not in rec.getMessage() and SENTINEL not in (rec.exc_text or "") for rec in caplog.records)
    assert all(SENTINEL not in line for line in logged)
    assert SENTINEL not in (tmp_path / ".webui_draft.json").read_text(encoding="utf-8")
