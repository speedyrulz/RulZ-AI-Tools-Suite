"""The keys on the new UI's Settings page (phase 7, docs/new-ui-contract.md "Phase 7"): keystores.py (the Hugging
Face token file, the Civitai token through webui's actions, the vastai CLI's key file) and keyroutes.py (GET
/settings/keys, PUT / DELETE /settings/keys/{name}).

Never the owner's real keys: every store here points at a temporary home and a fake environment (a dict), the Civitai
token file is a temporary one, the network is blocked for the whole module, and the real stores are only built, never
asked."""
import json
import logging
import socket
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402

from rulztrainer import modellink  # noqa: E402
from rulztrainer.app import api, keyroutes, keystores, security  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402
from rulztrainer.app.keystores import CivitaiStore, HfStore, KeyRefused, VastStore  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
PROXIED = {"x-forwarded-for": "100.64.0.9"}
SENTINEL = "Zq9SentinelKey3nABCDEFGH_xyz"  # well-formed for all three stores; nobody's key
URL = "/api/v1/settings/keys"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """No real Civitai token file, no key variables from the real environment, no network."""
    monkeypatch.setattr(modellink, "TOKEN_FILE", tmp_path / "home" / ".rulztrainer" / "civitai_token.json")
    for name in ("CIVITAI_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "VAST_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def no_network(*a, **k):
        raise AssertionError("a key store tried to use the network")

    # (a name lookup or an outgoing connection; the test client's own loop pairs sockets on 127.0.0.1 by number)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)


def stores(tmp: Path, env: dict) -> dict:
    return {"hf": HfStore(token_path=lambda: tmp / "hf" / "token", env=env),
            "civitai": CivitaiStore(lambda: modellink.civitai_token_status(), lambda: webui.civitai_token_line(),
                                    lambda v, r: webui.save_civitai_token_action(v, r),
                                    lambda r: webui.clear_civitai_token_action(r)),
            "vast": VastStore(home=lambda: tmp / "home", env=env)}


class World:
    def __init__(self, tmp: Path, key_stores="default"):
        self.tmp, self.env = tmp, {}
        self.stores = stores(tmp, self.env) if key_stores == "default" else key_stores
        self.hooks = api.Hooks(version="t", job=JobState(job_file=tmp / "job.json"),
                               history_root=lambda: tmp / "history", key_stores=self.stores)
        self.app = FastAPI()
        self.ui = api.mount(self.app, self.hooks, dist_dir=tmp / "dist", names=set())
        self.client = TestClient(self.app, base_url=BASE, client=HERE, raise_server_exceptions=False)
        self.token = {security.TOKEN_HEADER: self.ui.tokens.issue()}

    def put(self, name, body, headers=None):
        return self.client.put(f"{URL}/{name}", json=body, headers={**self.token, **(headers or {})})

    def delete(self, name, headers=None):
        return self.client.delete(f"{URL}/{name}", headers={**self.token, **(headers or {})})

    def keys(self, headers=None):
        return self.client.get(URL, headers=headers or {}).json()["keys"]


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


# ---------------------------------------------------------------- the stores

def test_hf_token_path_follows_huggingface_hub():
    from huggingface_hub import constants

    assert keystores.hf_token_path() == Path(constants.HF_TOKEN_PATH)  # (the path only; nothing is read)
    assert keystores.hf_token_path({"HF_TOKEN_PATH": "/x/tok"}) == Path("/x/tok")
    assert keystores.hf_token_path({"HF_HOME": "/h"}) == Path("/h") / "token"
    assert keystores.hf_token_path({"XDG_CACHE_HOME": "/c"}) == Path("/c") / "huggingface" / "token"


def test_hf_store(tmp_path):
    env = {}
    path = tmp_path / "hf" / "token"
    s = HfStore(token_path=lambda: path, env=env)
    assert s.status() == {"set": False, "from": None, "line": "Hugging Face token: not set"}
    assert "not checked online" in s.save(SENTINEL)
    assert path.read_text(encoding="utf-8") == SENTINEL  # the token alone, as huggingface_hub's own file holds it
    assert s.status()["from"] == "saved"
    env["HUGGING_FACE_HUB_TOKEN"] = "x" * 20
    assert s.status() == {"set": True, "from": "env", "line": "Hugging Face token: from HUGGING_FACE_HUB_TOKEN"}
    with pytest.raises(KeyRefused) as e:
        s.clear()
    assert e.value.status == 409 and e.value.code == "env" and path.exists()
    env.clear()
    assert s.clear() == "Saved Hugging Face token removed." and not path.exists()
    assert s.clear() == "No saved Hugging Face token to remove."
    with pytest.raises(KeyRefused) as e:
        s.save("api_org_" + "x" * 20)
    assert e.value.status == 400 and not path.exists()


def test_hf_store_never_calls_huggingface_hub_login(tmp_path, monkeypatch):
    import huggingface_hub

    def boom(*a, **k):
        raise AssertionError("login/logout must not be called")

    for name in ("login", "logout", "whoami"):
        monkeypatch.setattr(huggingface_hub, name, boom)
    s = HfStore(token_path=lambda: tmp_path / "token", env={})
    s.save(SENTINEL)
    s.status()
    s.clear()


def test_vast_store_reader_order_and_files(tmp_path):
    env = {}
    home = tmp_path / "home"
    s = VastStore(home=lambda: home, env=env)
    cli, old = home / ".config" / "vastai" / "vast_api_key", home / ".vast_api_key"
    assert s.status()["set"] is False
    old.parent.mkdir(parents=True)
    old.write_text("oldkey\n", encoding="utf-8")
    assert s.status() == {"set": True, "from": "saved", "line": "vast.ai API key: saved on this PC (the old "
                                                                "~/.vast_api_key)"}
    s.save(SENTINEL)
    assert cli.read_text(encoding="utf-8") == SENTINEL and "CLI" in s.status()["line"]
    env["VAST_API_KEY"] = "k" * 20
    assert s.status()["from"] == "env"
    with pytest.raises(KeyRefused) as e:
        s.clear()
    assert e.value.code == "env" and cli.exists()
    env.clear()
    message = s.clear()
    assert not cli.exists() and "other RulZ apps" in message and "~/.vast_api_key still holds a key" in message
    old.unlink()
    assert s.clear() == "No saved vast.ai API key to remove."


def test_written_key_files_replace_whole_and_leave_no_temporary(tmp_path):
    path = tmp_path / "d" / "key"
    keystores.write_secret(path, "first-long-value")
    keystores.write_secret(path, "second")
    assert path.read_text(encoding="utf-8") == "second"
    assert [p.name for p in path.parent.iterdir()] == ["key"]


def test_the_real_stores_are_built_not_asked():
    built = webui._key_stores()
    assert set(built) == {"hf", "civitai", "vast"}
    assert isinstance(built["hf"], HfStore) and isinstance(built["vast"], VastStore)
    assert isinstance(built["civitai"], CivitaiStore)
    assert built["vast"].cli_file() == Path.home() / ".config" / "vastai" / "vast_api_key"  # (a path; no read)
    assert "key_stores=_key_stores()" in Path(webui.__file__).read_text(encoding="utf-8")


# ---------------------------------------------------------------- the routes

def test_status_of_all_three(world):
    keys = world.keys()
    assert set(keys) == {"hf", "civitai", "vast"}
    for k in keys.values():
        assert set(k) == {"set", "from", "line", "local", "available"}
        assert k["set"] is False and k["from"] is None and k["local"] is True and k["available"] is True
    assert keys["civitai"]["line"] == "Civitai token: not set"
    assert all(k["local"] is False for k in world.keys(PROXIED).values())


def test_save_and_remove_each_key(world):
    for name in ("hf", "civitai", "vast"):
        r = world.put(name, {"token": f"  {SENTINEL}\n"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["set"] is True and body["from"] == "saved" and body["key"] == name and SENTINEL not in r.text
        assert world.keys()[name]["from"] == "saved"
    assert (world.tmp / "hf" / "token").read_text(encoding="utf-8") == SENTINEL
    assert (world.tmp / "home" / ".config" / "vastai" / "vast_api_key").read_text(encoding="utf-8") == SENTINEL
    assert json.loads(modellink.TOKEN_FILE.read_text(encoding="utf-8"))["token"] == SENTINEL
    for name in ("hf", "civitai", "vast"):
        r = world.delete(name)
        assert r.status_code == 200 and r.json()["set"] is False, r.text
    assert not (world.tmp / "hf" / "token").exists() and not modellink.TOKEN_FILE.exists()


def test_a_bad_civitai_token_is_refused_with_webuis_text(world):
    r = world.put("civitai", {"token": "short"})
    assert r.status_code == 400 and r.json()["error"] == "invalid" and "Civitai API key" in r.json()["message"]


@pytest.mark.parametrize("body,code", [
    ({"token": ""}, "invalid"), ({"token": "   \n "}, "invalid"), ({"token": "a" * 513}, "invalid"),
    ({"token": "abc\ndefghijkl"}, "invalid"), ({"token": "abc\rdefghijkl"}, "invalid"),
    ({"token": "abc defghijkl"}, "invalid"), ({"token": "abcdéfghijkl"}, "invalid"), ({"token": 12345}, "bad_request"),
    ({"token": SENTINEL, "extra": 1}, "bad_request"), ({}, "bad_request"), ([SENTINEL], "bad_request"),
])
def test_values_that_cannot_be_keys_are_refused(world, body, code):
    for name in ("hf", "civitai", "vast"):
        r = world.put(name, body)
        assert r.status_code == 400 and r.json()["error"] == code, (name, r.text)
        assert SENTINEL not in r.text and "abc" not in r.text
    assert not (world.tmp / "hf" / "token").exists() and not (world.tmp / "home").exists()


def test_a_body_that_is_not_json_is_not_echoed(world):
    r = world.client.put(f"{URL}/hf", content=f'{{"token": "{SENTINEL}"'.encode(), headers=world.token)
    assert r.status_code == 400 and r.json() == {"error": "bad_request", "message": keyroutes.BODY}


def test_env_keys_cannot_be_removed(world):
    world.env.update({"HF_TOKEN": "e" * 20, "VAST_API_KEY": "v" * 20})
    world.put("vast", {"token": SENTINEL})
    for name, var in (("hf", "HF_TOKEN"), ("vast", "VAST_API_KEY")):
        assert world.keys()[name] == {"set": True, "from": "env", "line": world.keys()[name]["line"], "local": True,
                                      "available": True}
        r = world.delete(name)
        assert r.status_code == 409 and r.json()["error"] == "env" and var in r.json()["message"]
    assert (world.tmp / "home" / ".config" / "vastai" / "vast_api_key").exists()


def test_env_civitai_token_cannot_be_removed(world, monkeypatch):
    monkeypatch.setenv("CIVITAI_TOKEN", "c" * 32)
    assert world.keys()["civitai"]["from"] == "env"
    r = world.delete("civitai")
    assert r.status_code == 409 and r.json()["error"] == "env" and "CIVITAI_TOKEN" in r.json()["message"]


def test_changes_are_local_only_and_registered(world):
    for name in ("hf", "civitai", "vast"):
        for method in ("PUT", "DELETE"):
            assert (method, f"{URL}/{name}") in security.LOCAL_ONLY_ROUTES
            r = world.client.request(method, f"{URL}/{name}", json={"token": SENTINEL},
                                     headers={**world.token, **PROXIED})
            assert r.status_code == 403 and r.json() == {"error": "local_only",
                                                         "message": security.LOCAL_ONLY_MESSAGE}
    assert ("GET", URL) not in security.LOCAL_ONLY_ROUTES
    assert not (world.tmp / "hf").exists() and not (world.tmp / "home").exists()
    assert not modellink.TOKEN_FILE.exists()


def test_changes_need_the_page_token(world):
    r = world.client.put(f"{URL}/hf", json={"token": SENTINEL})
    assert r.status_code == 401 and not (world.tmp / "hf").exists()


def test_unknown_names_and_missing_stores(tmp_path):
    w = World(tmp_path, key_stores={"hf": HfStore(token_path=lambda: tmp_path / "t", env={})})
    assert w.put("github", {"token": SENTINEL}).status_code == 404
    assert w.delete("github").status_code == 404
    keys = w.keys()
    assert keys["civitai"]["available"] is False and keys["civitai"]["set"] is None
    assert w.put("vast", {"token": SENTINEL}).status_code == 503
    none = World(tmp_path / "n", key_stores=None)
    assert all(k["available"] is False for k in none.keys().values())
    assert none.delete("hf").status_code == 503


# ---------------------------------------------------------------- secrecy

class LeakyStore:
    """A store whose every failure text carries the value (as a careless library's might)."""

    def __init__(self, mode):
        self.mode = mode

    def status(self):
        if self.mode == "status":
            raise OSError(f"cannot read {SENTINEL}")
        return {"set": True, "from": "saved", "line": "ok"}

    def save(self, value):
        if self.mode == "raise":
            raise RuntimeError(f"401 for token {value}")
        if self.mode == "refuse":
            raise KeyRefused(400, "invalid", f"bad key {value}")
        return f"saved {value}"  # (quotes it back)

    def clear(self):
        if self.mode == "raise":
            raise RuntimeError(f"cannot remove {SENTINEL}")
        return "removed"


def test_the_value_is_never_answered_logged_or_chained(tmp_path, caplog, capfd, monkeypatch):
    caplog.set_level(logging.DEBUG)
    raised = []
    real_init = security.ApiError.__init__

    def record(self, *a, **k):
        real_init(self, *a, **k)
        raised.append(self)

    monkeypatch.setattr(security.ApiError, "__init__", record)
    answers = []
    for mode in ("raise", "refuse", "quote", "status"):
        w = World(tmp_path / mode, key_stores={"hf": LeakyStore(mode), "civitai": LeakyStore(mode),
                                               "vast": LeakyStore(mode)})
        for name in ("hf", "civitai", "vast"):
            answers.append(w.put(name, {"token": SENTINEL}))
            answers.append(w.delete(name))
            answers.append(w.client.get(URL))
            answers.append(w.put(name, {"token": SENTINEL + "\nmore"}))
            answers.append(w.client.put(f"{URL}/{name}", content=f'{{"token": "{SENTINEL}"'.encode(),
                                        headers=w.token))
    assert any(r.status_code == 409 for r in answers) and any(r.status_code == 400 for r in answers)
    assert any(r.status_code == 200 and "hf" in r.text for r in answers)
    for r in answers:
        assert SENTINEL not in r.text, r.text
    assert raised
    for e in raised:
        seen = e
        while seen is not None:
            assert SENTINEL not in repr(seen) and SENTINEL not in str(seen)
            seen = seen.__cause__ or seen.__context__
        if not e.message.startswith("The body is not JSON"):  # (api.read_json's own, replaced by a fixed text)
            assert e.__cause__ is None and e.__context__ is None, e.message
    assert SENTINEL not in caplog.text
    out, err = capfd.readouterr()
    assert SENTINEL not in out and SENTINEL not in err


def test_only_the_key_files_hold_the_value(world, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    for name in ("hf", "civitai", "vast"):
        assert world.put(name, {"token": SENTINEL}).status_code == 200
        world.keys()
    holders = sorted(str(f.relative_to(world.tmp)).replace("\\", "/") for f in world.tmp.rglob("*")
                     if f.is_file() and SENTINEL.encode() in f.read_bytes())
    assert holders == ["hf/token", "home/.config/vastai/vast_api_key", "home/.rulztrainer/civitai_token.json"]
    assert SENTINEL not in caplog.text
    out, err = capfd.readouterr()
    assert SENTINEL not in out and SENTINEL not in err


# ---------------------------------------------------------------- the demo (scripts/demo_runs.py)

def test_the_demo_keys_and_help_stay_inside_its_folder(tmp_path, monkeypatch):
    """The isolated demo serves keystores pointed at DIR/home with its own environment: a save and a removal touch
    only DIR, the real VAST_API_KEY / HF_TOKEN never show, and the help is the app's."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import demo_runs

    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("HF_TOKEN", "real-looking-env-value")  # (made up: must not show in the demo)
    monkeypatch.chdir(tmp_path)
    demo = (tmp_path / "demo").resolve()
    hooks = demo_runs.make_hooks(demo, None, patch=monkeypatch)
    for store in (hooks.key_stores["hf"], hooks.key_stores["vast"]):
        assert store.env is not __import__("os").environ
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set())
    client = TestClient(app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    token = {security.TOKEN_HEADER: ui.tokens.issue()}
    keys = client.get(URL).json()["keys"]
    assert keys["hf"]["set"] is False and keys["civitai"]["set"] is False
    assert keys["vast"]["from"] == "env"  # (DEMO_KEY_ENV: shows the "cannot remove" case)
    for name in ("hf", "civitai"):
        assert client.put(f"{URL}/{name}", json={"token": SENTINEL}, headers=token).status_code == 200
    assert client.delete(f"{URL}/vast", headers=token).status_code == 409
    holders = sorted(str(f.relative_to(demo)).replace("\\", "/") for f in demo.rglob("*")
                     if f.is_file() and SENTINEL.encode() in f.read_bytes())
    assert holders == ["home/civitai_token.json", "home/huggingface/token"]
    assert client.get("/api/v1/help/topics").json()["topics"]


# ---------------------------------------------------------------- review fixes: folders, links, instance, peers

def _can_link(tmp_path) -> bool:
    try:
        (tmp_path / "probe-link").symlink_to(tmp_path / "probe-target")
        (tmp_path / "probe-link").unlink()
        return True
    except (OSError, NotImplementedError):
        return False


def test_write_secret_leaves_existing_folders_alone(tmp_path, monkeypatch):
    """Only folders this call made are made owner-only; an existing one (~/.cache/huggingface, a shared folder) keeps
    its mode. The file itself is 0600 where modes exist."""
    chmods = []
    real_chmod = keystores.os.chmod
    monkeypatch.setattr(keystores, "POSIX", True)
    monkeypatch.setattr(keystores.os, "chmod", lambda p, m: (chmods.append((Path(p), m)), real_chmod(p, m)))
    shared = tmp_path / "shared"
    shared.mkdir()
    keystores.write_secret(shared / "key", "v1")
    assert chmods == [(shared / "key", 0o600)]
    chmods.clear()
    keystores.write_secret(tmp_path / "new" / "deeper" / "key", "v2")
    assert (tmp_path / "new" / "deeper", 0o700) in chmods and (tmp_path / "new", 0o700) in chmods
    assert (tmp_path, 0o700) not in chmods and chmods[-1] == (tmp_path / "new" / "deeper" / "key", 0o600)


def test_a_linked_key_file_is_written_through_and_removed_as_a_link(tmp_path):
    if not _can_link(tmp_path):
        pytest.skip("symbolic links cannot be made here (Windows without the privilege)")
    real = tmp_path / "vault" / "token"
    real.parent.mkdir()
    real.write_text("old", encoding="utf-8")
    link = tmp_path / "hf" / "token"
    link.parent.mkdir()
    link.symlink_to(real)
    s = HfStore(token_path=lambda: link, env={})
    s.save(SENTINEL)
    assert link.is_symlink() and real.read_text(encoding="utf-8") == SENTINEL
    message = s.clear()
    assert "link was removed" in message and not link.exists() and not link.is_symlink()
    assert real.read_text(encoding="utf-8") == SENTINEL  # (the target is never removed)
    home = tmp_path / "home"
    (home / ".config" / "vastai").mkdir(parents=True)
    (home / ".config" / "vastai" / "vast_api_key").symlink_to(real)
    v = VastStore(home=lambda: home, env={})
    v.save("newvalue1234")
    assert real.read_text(encoding="utf-8") == "newvalue1234"
    assert "link was removed" in v.clear() and real.exists()


def test_keys_are_never_changed_on_a_vast_instance(tmp_path):
    """On an instance the portal's proxy may connect from 127.0.0.1 with no proxy header: PUT and DELETE are refused
    there whatever the connection, GET still answers (local false)."""
    w = World(tmp_path)
    w.hooks.instance = lambda: {"id": 4242}
    keys = w.keys()
    assert all(k["local"] is False for k in keys.values())
    for name in ("hf", "civitai", "vast"):
        for r in (w.put(name, {"token": SENTINEL}), w.delete(name)):
            assert r.status_code == 403 and r.json()["error"] == "instance", r.text
            assert r.json()["message"] == keyroutes.INSTANCE_REFUSAL
    assert not (tmp_path / "hf").exists() and not (tmp_path / "home").exists()


def test_a_peer_on_the_network_without_proxy_headers_is_refused(tmp_path):
    w = World(tmp_path)
    lan = TestClient(w.app, base_url=BASE, client=("192.168.1.5", 50000), raise_server_exceptions=False)
    for name in ("hf", "civitai", "vast"):
        for method in ("PUT", "DELETE"):
            r = lan.request(method, f"{URL}/{name}", json={"token": SENTINEL}, headers=w.token)
            assert r.status_code == 403 and r.json()["error"] == "local_only", (method, name)
    assert all(k["local"] is False for k in lan.get(URL).json()["keys"].values())
    assert not (tmp_path / "hf").exists() and not (tmp_path / "home").exists()


@pytest.mark.parametrize("peer,local", [("127.0.0.1", True), ("::1", True), ("::ffff:127.0.0.1", True),
                                        ("::ffff:192.168.1.5", False), ("192.168.1.5", False), ("10.0.0.1", False)])
def test_ipv4_mapped_loopback_is_local(peer, local):
    class Req:
        client = type("C", (), {"host": peer})()
        headers = {}

    assert security.is_local_viewer(Req()) is local
    Req.headers = {"x-forwarded-for": "1.2.3.4"}
    assert security.is_local_viewer(Req()) is False


def test_the_demo_empties_the_real_key_variables(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import demo_runs

    env = demo_runs.env_for(tmp_path / "demo")
    for name in ("CIVITAI_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "VAST_API_KEY"):
        assert env[name] == ""
