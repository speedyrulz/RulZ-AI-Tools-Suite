"""The help routes of the new UI (phase 7, docs/new-ui-contract.md "Phase 7"): GET /help/topics, /help/topics/{id},
/help/settings/{key} and /help/index, served from a help folder (Hooks.help_dir: a temporary one here, the real one in
one test), read-only and from any device."""
import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rulztrainer.app import api, helproutes, security  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
PROXIED = {"x-forwarded-for": "100.64.0.9", "tailscale-user-login": "phone@example"}


def topic(tid, group, title, body, summary="Short.", settings=(), order=0):
    meta = {"id": tid, "title": title, "group": group, "families": "all", "settings": list(settings),
            "replaces": [], "dropped": [], "summary": summary, "order": order}
    return "---\n" + json.dumps(meta) + "\n---\n" + body + "\n"


class World:
    def __init__(self, tmp: Path, help_dir: Path | None = None):
        self.help = help_dir or tmp / "help"
        if help_dir is None:
            (self.help / "topics").mkdir(parents=True)
            self.write("block-swap", topic("block-swap", "Train", "Block swap",
                                           "## How it works\nFrozen blocks stream from RAM.\n\n## Cost\nSlower steps.",
                                           summary="Frozen blocks in RAM.", settings=["block_swap"]))
            self.write("welcome", topic("welcome", "Getting started", "Welcome", "The five places."))
            self.write("zeta", topic("zeta", "Train", "Another Train topic", "Text.", order=-1))
            (self.help / "settings.json").write_text(json.dumps({
                "block_swap": {"long": "Blocks kept in RAM. [More](topic:block-swap)", "topics": ["block-swap"]}}),
                encoding="utf-8")
        hooks = api.Hooks(version="t", job=JobState(job_file=tmp / "job.json"), history_root=lambda: tmp / "history",
                          help_dir=self.help)
        self.app = FastAPI()
        self.ui = api.mount(self.app, hooks, dist_dir=tmp / "dist", names=set())
        self.client = TestClient(self.app, base_url=BASE, client=HERE, raise_server_exceptions=False)

    def write(self, tid, text):
        (self.help / "topics" / f"{tid}.md").write_text(text, encoding="utf-8")


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def test_topics_list_in_group_order(world):
    r = world.client.get("/api/v1/help/topics")
    assert r.status_code == 200 and r.headers.get("etag")
    body = r.json()
    assert body["groups"] == list(helproutes.GROUPS)
    assert [t["id"] for t in body["topics"]] == ["welcome", "zeta", "block-swap"]  # group, then order, then title
    assert body["topics"][2] == {"id": "block-swap", "title": "Block swap", "group": "Train", "families": None,
                                 "summary": "Frozen blocks in RAM."}  # (families "all": null)
    again = world.client.get("/api/v1/help/topics", headers={"if-none-match": r.headers["etag"]})
    assert again.status_code == 304


def test_one_topic(world):
    r = world.client.get("/api/v1/help/topics/block-swap")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    t = r.json()
    assert t["markdown"].startswith("## How it works") and t["settings"] == ["block_swap"]
    assert t["title"] == "Block swap" and "replaces" not in t and "dropped" not in t


@pytest.mark.parametrize("bad", ["nope", "..", "..%2F..%2Fsettings", "%2e%2e", "Block-Swap", "a" * 80, "x.md",
                                 "block-swap.md", "%00"])
def test_unknown_or_malformed_topic_ids_are_404(world, bad):
    r = world.client.get(f"/api/v1/help/topics/{bad}")
    assert r.status_code == 404
    assert r.json()["error"] in ("help", "not_found")


def test_setting_text(world):
    r = world.client.get("/api/v1/help/settings/block_swap")
    assert r.status_code == 200
    assert r.json() == {"key": "block_swap", "long": "Blocks kept in RAM. [More](topic:block-swap)",
                        "topics": ["block-swap"]}
    for bad in ("rank", "BLOCK_SWAP", "..", "block_swap.json"):
        assert world.client.get(f"/api/v1/help/settings/{bad}").status_code == 404


def test_index_for_search(world):
    r = world.client.get("/api/v1/help/index")
    assert r.status_code == 200
    idx = r.json()
    t = next(x for x in idx["topics"] if x["id"] == "block-swap")
    assert t["headings"] == ["How it works", "Cost"]
    assert isinstance(t["words"], str) and {"frozen", "ram", "slower"} <= set(t["words"].split())
    assert t["summary"] == "Frozen blocks in RAM." and t["families"] is None
    assert idx["rev"]
    assert world.client.get("/api/v1/help/index", headers={"if-none-match": r.headers["etag"]}).status_code == 304


def test_help_is_readable_from_another_device(world):
    for path in ("/api/v1/help/topics", "/api/v1/help/topics/welcome", "/api/v1/help/settings/block_swap",
                 "/api/v1/help/index"):
        assert world.client.get(path, headers=PROXIED).status_code == 200, path
    assert not any("/help" in p for _, p in security.LOCAL_ONLY_ROUTES)


def test_help_is_read_only(world):
    """Any other method on a help path falls to the API's catch-all: 404 not_found (no route takes it), with the token
    or without."""
    token = {security.TOKEN_HEADER: world.ui.tokens.issue()}
    for path in ("/api/v1/help/topics", "/api/v1/help/topics/welcome", "/api/v1/help/settings/block_swap",
                 "/api/v1/help/index"):
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            r = world.client.request(method, path, headers=token)
            assert (r.status_code, r.json()["error"]) == (404, "not_found"), (method, path)


def test_a_changed_file_is_read_again_and_a_broken_one_left_out(world):
    assert world.client.get("/api/v1/help/topics/welcome").json()["markdown"] == "The five places."
    world.write("welcome", topic("welcome", "Getting started", "Welcome", "Changed text, longer than before."))
    assert world.client.get("/api/v1/help/topics/welcome").json()["markdown"].startswith("Changed text")
    world.write("broken", "no front matter")
    ids = [t["id"] for t in world.client.get("/api/v1/help/topics").json()["topics"]]
    assert "broken" not in ids and "welcome" in ids


def test_a_topic_with_token_like_text_is_never_served(world):
    secret = "hf_" + "Zz9Yy8Xx7Ww6Vv5Uu4Tt3"
    world.write("leak", topic("leak", "Reference", "Leak", f"Key {secret} here."))
    for path in ("/api/v1/help/topics", "/api/v1/help/index", "/api/v1/help/topics/leak"):
        assert secret not in world.client.get(path).text
    assert world.client.get("/api/v1/help/topics/leak").status_code == 404


def test_markdown_breaking_texts_are_left_out_and_errors_quote_nothing(world, capfd):
    """The loader enforces the restricted Markdown: a topic or a setting text that breaks it is not served, and the
    printed reason names the file and line, never what was found there."""
    world.write("html", topic("html", "Reference", "Html", "Line one.\nA <script>alert(1)</script> here."))
    world.write("refdef", topic("refdef", "Reference", "Refdef", "See [x].\n\n[x]: javascript:alert(1)"))
    world.write("scheme", topic("scheme", "Reference", "Scheme", "A [link](javascript:alert(1)) here."))
    world.write("badgroup", topic("badgroup", "Secret-group-name", "Bad", "Text."))
    (world.help / "settings.json").write_text(json.dumps({
        "block_swap": {"long": "Fine text.", "topics": ["block-swap"]},
        "compile": {"long": "Go to [here](http://evil.example/x).", "topics": []}}), encoding="utf-8")
    ids = [t["id"] for t in world.client.get("/api/v1/help/topics").json()["topics"]]
    assert not {"html", "refdef", "scheme", "badgroup"} & set(ids) and "welcome" in ids
    assert world.client.get("/api/v1/help/settings/compile").status_code == 404
    assert world.client.get("/api/v1/help/settings/block_swap").status_code == 200
    errors = world.ui.help.get().errors
    assert any("html.md (body) line 2: HTML" in e for e in errors)
    assert any("refdef.md (body) line 3: reference-style" in e for e in errors)
    assert any("scheme.md (body) line 1: a link target" in e for e in errors)
    out, _ = capfd.readouterr()
    for text in ("\n".join(errors), out):
        for leaked in ("script", "javascript", "evil.example", "Secret-group-name", "alert"):
            assert leaked not in text, leaked


def test_the_real_help_folder_is_served(tmp_path):
    w = World(tmp_path, help_dir=helproutes.HELP_DIR)
    topics = w.client.get("/api/v1/help/topics").json()["topics"]
    assert topics, "rulztrainer/app/help/topics has no topic"
    first = topics[0]["id"]
    assert w.client.get(f"/api/v1/help/topics/{first}").status_code == 200
    assert w.client.get("/api/v1/help/index").status_code == 200


def test_default_help_dir_without_the_hook(tmp_path):
    hooks = api.Hooks(version="t", job=JobState(job_file=tmp_path / "job.json"), history_root=lambda: tmp_path)
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set())
    assert ui.help.help_dir == helproutes.HELP_DIR
