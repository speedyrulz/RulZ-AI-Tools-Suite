"""The Train page's stage 3a routes (docs/new-ui-contract.md, "Config files" and "What this machine offers"; phase 3,
release 2): draft/load, draft/save, draft/config.yaml, draft/reset, draft/undo, draft/from-classic, draft/to-classic,
train/options and train/datasets, on a fresh FastAPI app whose files all live in the test's temporary folder (the
classic page's state file, the dataset list, the configs folder). The classic page's own answers to the same buttons
are pinned on the real page in test_config_files_classic.py; the texts here are those."""
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import webui  # noqa: E402
from rulztrainer import datacheck  # noqa: E402
from rulztrainer.app import api, configfiles, draft, security  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
NEW_TWO = ["sample_model_path", "sample_model_quant"]  # (the last two options of TrainConfig: the ones a file lacks)


class Train:
    """A FastAPI app with the new UI mounted, every file it touches in `tmp`: the draft, the classic page's state file
    (`classic`), the app folder (`root`, with configs/example.yaml), the datasets folder; `gpus` the machine's."""

    def __init__(self, tmp: Path, gpus=("cpu",), write_ok=True):
        self.tmp = tmp
        self.root = tmp / "app"
        (self.root / "configs").mkdir(parents=True, exist_ok=True)
        (self.root / "configs" / "example.yaml").write_bytes((ROOT / "configs" / "example.yaml").read_bytes())
        self.datasets = tmp / "app" / "datasets"
        self.classic = tmp / "app" / ".webui_form.json"
        self.writes: list[str] = []
        self.gpus, self.write_ok = list(gpus), write_ok
        self.app = FastAPI()

        def write(text):
            self.writes.append(text)
            if not self.write_ok:
                return False
            self.classic.write_text(text, encoding="utf-8")
            return True

        hooks = api.Hooks(version="t", job=JobState(job_file=tmp / "job.json"), history_root=lambda: tmp / "history",
                          form_factory=webui.headless_form, draft_file=tmp / ".webui_draft.json",
                          gpus=lambda: list(self.gpus), classic_file=lambda: self.classic, classic_write=write,
                          app_root=self.root, train_options=lambda g: webui.train_options(g, root=self.root),
                          dataset_list=lambda extra, cdirs: webui.dataset_list(extra, root=self.datasets,
                                                                               control_dirs=cdirs),
                          add_dataset_folder=lambda p: webui.add_picked_dataset_folder(p, root=self.datasets))
        self.ui = api.mount(self.app, hooks, dist_dir=tmp / "dist", names={"mypc"})
        self.client = TestClient(self.app, base_url=BASE, client=HERE)
        self.token = self.ui.tokens.issue()

    def get(self) -> dict:
        r = self.client.get("/api/v1/draft")
        assert r.status_code == 200, r.text
        return r.json()

    def post(self, route: str, body=None, token: bool = True, stale: bool = False, ident: str | None = None, **fields):
        d = self.ui.draft()
        if body is None:
            body = {"id": d.id if ident is None else ident, "rev": d.rev + (1 if stale else 0), **fields}
        headers = {security.TOKEN_HEADER: self.token} if token else {}
        headers["content-type"] = "application/json"  # (json.dumps escapes a lone surrogate; httpx's json= cannot)
        return self.client.post("/api/v1" + route, content=json.dumps(body).encode("ascii"), headers=headers)

    def change(self, changes: dict) -> dict:
        d = self.ui.draft()
        r = self.client.patch("/api/v1/draft", json={"id": d.id, "rev": d.rev, "set": changes},
                              headers={security.TOKEN_HEADER: self.token})
        assert r.status_code == 200 and r.json()["skipped"] == [], r.text
        return r.json()


@pytest.fixture
def train(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # (a save with no path writes configs/<job>.yaml here, never into the app folder)
    return Train(tmp_path)


def config_text(missing: int = 2, unknown: bool = True, **fields) -> str:
    data = TrainConfig(job_name="from_file", lora_rank=24, **fields).to_dict()
    names = [k for k in data if k not in ("job_name", "lora_rank")][-missing:] if missing else []
    for k in names:
        data.pop(k)
    if unknown:
        data["an_option_from_long_ago"] = 1
    return yaml.safe_dump(data, sort_keys=False)


def owner_keys(body: dict) -> set[str]:
    return {k for k, f in body["fields"].items() if f["yours"]}


def assert_app_values(d, body: dict) -> None:
    """No key that is the app's holds a value other than the app's (what a reset of it puts back: Draft._reset_value,
    Alpha's Rank's value), compared as the draft serves values."""
    wrong = []
    for k, f in body["fields"].items():
        if not f["yours"] and k not in draft.RUN_AS_KEYS:  # (run_as: the draft's own keys, no app value)
            _found, value = d._reset_value(k)
            if not draft.rows_same(body["values"][k], draft.json_safe(value)):
                wrong.append((k, body["values"][k], value))
    assert wrong == []


# ---------------------------------------------------------------- draft/load: a file of this machine

def test_load_takes_the_file_and_appends_its_newer_options_after(train, tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text(config_text(), encoding="utf-8")
    r = train.post("/draft/load", path=f"  {p}  ")
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["loaded"] == {"message": f"Loaded {p}. Added 2 newer options to the file with their defaults: "
                                        "sample_model_path, sample_model_quant. Ignored options this version no "
                                        "longer has: an_option_from_long_ago",
                             "appended": NEW_TWO, "defaults": [], "ignored": ["an_option_from_long_ago"],
                             "note": configfiles.APPENDED_NOTE}
    assert p.read_text(encoding="utf-8").endswith(
        "# Options added in a newer RulZ AI Trainer version (defaults; edit as needed):\n"
        "sample_model_path: ''\nsample_model_quant: auto\n")
    draft = out["draft"]
    assert draft["values"]["job_name"] == "from_file" and draft["values"]["lora_rank"] == 24
    assert draft["base"] == {"source": "file", "name": str(p)} and draft["undo"]["what"] == f"Loaded {p}"
    assert owner_keys(draft) == train.ui.draft().rule_4()  # (rule 4: every key the owner's but a following Alpha)


@pytest.mark.parametrize("name, appended", [("settings.json", False), ("UPPER.YML", True), ("cfg.Yaml", True),
                                            ("notes.txt", False)])
def test_load_appends_only_to_a_yaml_or_yml_file(train, tmp_path, name, appended):
    """The owner's rule of 2026-12-09 (both pages): the newer options go into a .yaml / .yml file only; another file
    is read as before and left as it is, and the sentence is the one configs/example.yaml gets."""
    p = tmp_path / name
    text = json.dumps(yaml.safe_load(config_text(unknown=False)), indent=1) if name.endswith(".json") \
        else config_text(unknown=False)
    p.write_text(text, encoding="utf-8")
    before = p.read_bytes()
    out = train.post("/draft/load", path=str(p)).json()
    if appended:
        assert out["loaded"]["appended"] == NEW_TWO and p.read_bytes() != before
        assert out["loaded"]["message"].endswith(". Added 2 newer options to the file with their defaults: "
                                                 "sample_model_path, sample_model_quant")
    else:
        assert p.read_bytes() == before and out["loaded"]["appended"] == [] and out["loaded"]["note"] == ""
        assert out["loaded"]["defaults"] == NEW_TWO
        assert out["loaded"]["message"] == f"Loaded {p}. 2 newer options use their defaults: sample_model_path, " \
                                           "sample_model_quant"
        if name.endswith(".json"):
            json.loads(p.read_text(encoding="utf-8"))  # (still JSON)


def test_load_of_the_repos_example_appends_nothing(train):
    ex = train.root / "configs" / "example.yaml"
    before = ex.read_bytes()
    out = train.post("/draft/load", path=str(ex)).json()
    assert ex.read_bytes() == before and out["loaded"]["appended"] == [] and out["loaded"]["defaults"]
    assert f"{len(out['loaded']['defaults'])} newer options use their defaults: preset, " in out["loaded"]["message"]


@pytest.mark.parametrize("kind", ["missing", "not_yaml", "form_refuses"])
def test_a_load_that_fails_changes_nothing_and_appends_nothing(train, tmp_path, kind):
    p = tmp_path / f"{kind}.yaml"
    if kind == "not_yaml":
        p.write_text("{torn: [", encoding="utf-8")
    elif kind == "form_refuses":
        p.write_text(yaml.safe_dump({"job_name": "bad_file", "model_path": "ideogram-ai/ideogram-4-fp8",
                                     "lora_rank": "abc", "hull_clip": 7.0}), encoding="utf-8")  # (the classic test's)
    before = p.read_bytes() if p.exists() else None
    was = train.get()
    r = train.post("/draft/load", path=str(p))
    assert r.status_code == 400 and r.json()["error"] == "config", r.text
    start = {"missing": f"There is no file {p}. Check the path, or pick one from the list.",
             "not_yaml": "Could not load config: while parsing a flow node\nexpected the node content",
             # (the classic page says "invalid literal for int() with base 10: 'abc'": the headless form's Rank
             # reads the text as a float first; reported, not changed in stage 3a)
             "form_refuses": "Could not load config: could not convert string to float: 'abc'"}[kind]
    assert r.json()["message"].startswith(start)
    now = train.get()
    assert now["values"] == was["values"] and now["rev"] == was["rev"] and now["undo"] is None
    assert (p.read_bytes() if p.exists() else None) == before


def test_a_load_on_a_stale_rev_or_another_draft_appends_nothing(train, tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text(config_text(), encoding="utf-8")
    before = p.read_bytes()
    for kw in ({"stale": True}, {"ident": "0" * 16}):
        r = train.post("/draft/load", path=str(p), **kw)
        assert r.status_code == 409 and r.json()["error"] == "rev" and "draft" in r.json(), r.text
    assert p.read_bytes() == before and train.get()["rev"] == 0


def test_undo_of_a_load_leaves_the_appended_lines(train, tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text(config_text(), encoding="utf-8")
    was = train.get()
    loaded = train.post("/draft/load", path=str(p)).json()
    appended = p.read_bytes()
    r = train.post("/draft/undo")
    assert r.status_code == 200, r.text
    back = r.json()["draft"]
    assert back["values"] == was["values"] and back["base"] is None and back["undo"] is None
    assert back["rev"] == loaded["draft"]["rev"] + 1 and p.read_bytes() == appended


# ---------------------------------------------------------------- draft/load: an upload

def test_upload_takes_the_text_and_never_appends(train):
    text = chr(0xFEFF) + config_text()
    out = train.post("/draft/load", name="mine.yaml", text=text).json()
    assert out["loaded"] == {"message": "Loaded mine.yaml. 2 newer options use their defaults. Ignored options this "
                                        "version no longer has: an_option_from_long_ago",
                             "appended": [], "defaults": NEW_TWO, "ignored": ["an_option_from_long_ago"], "note": ""}
    assert out["draft"]["base"] == {"source": "upload", "name": "mine.yaml"}
    assert out["draft"]["values"]["lora_rank"] == 24


@pytest.mark.parametrize("name, text, start", [
    ("torn.yaml", "{torn: [", "Could not load torn.yaml: while parsing a flow node\nexpected the node content"),
    ("list.yaml", "- a\n- b\n", "Could not load list.yaml: list.yaml is not a RulZ AI Trainer config (expected a "
                                "mapping of options)")])
def test_an_upload_that_fails_changes_nothing(train, name, text, start):
    was = train.get()
    r = train.post("/draft/load", name=name, text=text)
    assert r.status_code == 400 and r.json()["error"] == "config" and r.json()["message"].startswith(start)
    assert train.get()["values"] == was["values"]


def test_an_upload_over_two_million_bytes_is_413(train):
    r = train.post("/draft/load", name="big.yaml", text="a" * (configfiles.UPLOAD_MAX + 1))
    assert r.status_code == 413 and r.json()["error"] == "too_large"
    r = train.post("/draft/load", name="big.yaml", text="# " + "a" * (configfiles.UPLOAD_MAX - 2))
    assert r.status_code == 200  # (2,000,000 bytes are taken: a comment, so every option its default)


@pytest.mark.parametrize("body", [
    {"path": "a.yaml", "name": "a.yaml", "text": "x: 1"}, {"name": "a.yaml"}, {"text": "x: 1"}, {"path": ""},
    {"path": 3}, {"name": "x\ud800.yaml", "text": "seed: 1"}, {"name": "a.yaml", "text": "job_name: \ud800"},
    {"path": "\ud800.yaml"}, {"path": "a.yaml", "other": 1}])
def test_draft_load_refuses_a_body_it_does_not_take(train, body):
    d = train.ui.draft()
    r = train.post("/draft/load", body={"id": d.id, "rev": d.rev, **body})
    assert r.status_code == 400 and r.json()["error"] == "bad_request", r.text


# ---------------------------------------------------------------- draft/save and draft/config.yaml

def test_save_writes_the_drafts_config_and_asks_before_replacing(train, tmp_path):
    train.change({"job_name": "saved_job", "lora_rank": 12})
    cfg = train.ui.draft().config()
    p = tmp_path / "out" / "new_dir" / "saved.yaml"
    r = train.post("/draft/save", path=str(p))
    assert r.status_code == 200 and r.json() == {"saved": True, "path": str(p), "message": f"Saved {p}"}
    assert p.read_text(encoding="utf-8") == cfg.to_yaml()
    p.write_text("old: text\n", encoding="utf-8")
    r = train.post("/draft/save", path=str(p))
    assert r.status_code == 409 and r.json() == {
        "error": "exists", "message": f"Replace {p}?", "path": str(p),
        "detail": f"{p} already exists. Saving replaces the settings in it with the ones on this page."}
    assert p.read_text(encoding="utf-8") == "old: text\n"
    r = train.post("/draft/save", path=str(p), replace=True)
    assert r.status_code == 200 and p.read_text(encoding="utf-8") == cfg.to_yaml()
    assert train.get()["rev"] == 1  # (the draft does not change)


def test_save_with_no_path_saves_the_jobs_config(train, tmp_path):
    train.change({"job_name": "saved_job"})
    r = train.post("/draft/save", path="")
    assert r.status_code == 200 and r.json()["path"] == "configs/saved_job.yaml"
    assert (tmp_path / "configs" / "saved_job.yaml").is_file()
    r = train.post("/draft/save")
    assert r.status_code == 409 and r.json()["path"] == "configs/saved_job.yaml"


@pytest.mark.parametrize("name, code", [("x.txt", "extension"), ("x.json", "extension"), ("x", "extension"),
                                        ("X.YAML", None), ("x.yml", None)])
def test_save_writes_only_a_yaml_or_yml_file(train, tmp_path, name, code):
    p = tmp_path / name
    r = train.post("/draft/save", path=str(p))
    if code:
        assert r.status_code == 400 and r.json() == {"error": "extension",
                                                     "message": "Save a config as a .yaml or .yml file."}
        assert not p.exists()
    else:
        assert r.status_code == 200 and p.is_file()


def test_save_refuses_the_repos_example(train):
    ex = train.root / "configs" / "example.yaml"
    before = ex.read_bytes()
    r = train.post("/draft/save", path=str(ex), replace=True)
    assert r.status_code == 400 and r.json() == {"error": "example", "message": configfiles.EXAMPLE_REFUSAL}
    assert ex.read_bytes() == before


def test_save_that_cannot_write_is_400_save(train, tmp_path):
    (tmp_path / "a_folder.yaml").mkdir()
    r = train.post("/draft/save", path=str(tmp_path / "a_folder.yaml"), replace=True)
    assert r.status_code == 400 and r.json()["error"] == "save" and "a_folder.yaml" in r.json()["message"]


def test_save_and_download_of_a_form_that_cannot_be_read(train, monkeypatch, tmp_path):
    form = train.ui.draft().form
    monkeypatch.setattr(form, "to_config", lambda *a, **k: (_ for _ in ()).throw(ValueError("seed: not a number")))
    r = train.post("/draft/save", path=str(tmp_path / "x.yaml"))
    assert r.status_code == 400 and r.json() == {"error": "invalid", "message": "A setting is invalid: seed: not a "
                                                                                 "number"}
    assert not (tmp_path / "x.yaml").exists()
    r = train.client.get("/api/v1/draft/config.yaml")
    assert r.status_code == 409 and r.json()["error"] == "invalid"


def test_save_on_a_stale_rev_writes_nothing(train, tmp_path):
    r = train.post("/draft/save", path=str(tmp_path / "x.yaml"), stale=True)
    assert r.status_code == 409 and r.json()["error"] == "rev" and not (tmp_path / "x.yaml").exists()


@pytest.mark.parametrize("job, header", [
    ('my: "job"', 'attachment; filename="my_ _job_.yaml"'),
    ("ジョブ", "attachment; filename*=utf-8''%E3%82%B8%E3%83%A7%E3%83%96.yaml")])
def test_config_yaml_is_the_classic_download(train, job, header):
    train.change({"job_name": job})
    r = train.client.get("/api/v1/draft/config.yaml")
    assert r.status_code == 200 and r.text == train.ui.draft().config().to_yaml()
    assert r.headers["content-disposition"] == header and r.headers["content-type"].startswith("application/x-yaml")


# ---------------------------------------------------------------- draft/reset and draft/undo

def test_reset_is_a_fresh_draft_and_undo_brings_the_settings_back(train, tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text(config_text(missing=0, unknown=False, optimizer="adamw"), encoding="utf-8")
    train.post("/draft/load", path=str(p))
    train.change({"seed": 7})
    was = train.get()
    r = train.post("/draft/reset")
    assert r.status_code == 200 and r.json()["message"] == "Settings reset to their defaults"
    body = r.json()["draft"]
    (tmp_path / "fresh").mkdir()
    fresh = Train(tmp_path / "fresh").get()
    assert body["values"] == fresh["values"] and owner_keys(body) == set() and body["base"] is None
    assert body["undo"]["what"] == "Reset every setting to its default"
    back = train.post("/draft/undo").json()["draft"]
    assert back["values"] == was["values"] and owner_keys(back) == owner_keys(was) and back["base"] == was["base"]


def test_undo_with_nothing_to_undo_is_409_state(train):
    r = train.post("/draft/undo")
    assert r.status_code == 409 and r.json() == {"error": "state", "message": "There is nothing to undo."}


def test_undo_of_a_state_that_cannot_be_put_back_is_409_state(train, tmp_path, monkeypatch):
    train.post("/draft/reset")
    d = train.ui.draft()
    d._undo["state"]["engine"] = "not the engine's state"
    r = train.post("/draft/undo")
    assert r.status_code == 409 and r.json()["error"] == "state"
    assert r.json()["message"].startswith("The settings from before could not be put back: ")
    assert train.post("/draft/undo").json()["message"] == "There is nothing to undo."


# ---------------------------------------------------------------- the classic page's settings

def classic_state(**changes) -> dict:
    """A classic page's saved state as page_state writes it (a headless form's, with the page's own keys)."""
    from rulztrainer.app import draft

    f = webui.headless_form(gpus=["cpu"])
    for k, v in changes.items():
        f.w[k].value = v
    f.rules.settle()
    engine = {k: v for k, v in f.rules.page_state().items() if k != "advanced"}
    return {"form": draft.json_safe(f.snapshot()), "base": f.base_state(), "advanced": True, "wizard_set_up": True,
            "wizard_goal": "person", "wizard_model_auto": {"family": "moss_image"}, "preset_note": "",
            **draft.json_safe(engine)}


def test_from_classic_brings_the_classic_pages_settings(train):
    train.classic.write_text(json.dumps(classic_state(seed=1234, lora_rank=48), indent=1), encoding="utf-8")
    r = train.post("/draft/from-classic")
    assert r.status_code == 200, r.text
    body = r.json()["draft"]
    assert body["values"]["seed"] == 1234 and body["values"]["lora_rank"] == 48
    assert body["base"] == {"source": "classic", "name": ""}
    assert body["undo"]["what"] == "Brought the settings from the classic page"
    # (nothing loaded on that page: a key is the owner's only when it is not the app's value; F1 of the 3a fixes)
    assert owner_keys(body) == {"seed", "lora_rank"} | ({"lora_alpha"} if body["values"]["lora_alpha"] != 48 else set())
    assert_app_values(train.ui.draft(), body)


def test_from_classic_of_a_state_with_a_loaded_config_gives_a_loads_owners(train, tmp_path):
    """A classic state that holds a loaded config (`base`): whose each value is as a direct Load of that file (rule
    4), whatever the values; Undo puts the draft before it back, whose values included."""
    p = tmp_path / "a.yaml"
    p.write_text(config_text(missing=0, unknown=False), encoding="utf-8")
    (tmp_path / "loader").mkdir()
    loader = Train(tmp_path / "loader")
    loaded = loader.post("/draft/load", path=str(p)).json()["draft"]
    loader.post("/draft/to-classic")
    assert json.loads(loader.classic.read_text(encoding="utf-8"))["base"] is not None
    train.change({"seed": 9})
    was = train.get()
    assert owner_keys(was) == {"seed"}
    train.classic.write_bytes(loader.classic.read_bytes())
    body = train.post("/draft/from-classic").json()["draft"]
    assert body["values"] == loaded["values"] and owner_keys(body) == owner_keys(loaded)
    assert_app_values(train.ui.draft(), body)
    back = train.post("/draft/undo").json()["draft"]
    assert back["values"] == was["values"] and owner_keys(back) == {"seed"} and back["base"] is None


def test_undo_after_from_classic_puts_the_earlier_owners_back(train):
    train.change({"seed": 9, "job_name": "mine"})
    was = train.get()
    train.classic.write_text(json.dumps(classic_state(lora_rank=48)), encoding="utf-8")
    body = train.post("/draft/from-classic").json()["draft"]
    assert "lora_rank" in owner_keys(body) and "seed" not in owner_keys(body)
    back = train.post("/draft/undo").json()["draft"]
    assert back["values"] == was["values"] and owner_keys(back) == {"seed", "job_name"}
    assert_app_values(train.ui.draft(), back)
    assert back["base"] == was["base"]


def test_from_classic_refusals(train):
    r = train.post("/draft/from-classic")
    assert r.status_code == 404 and r.json()["error"] == "classic"
    train.classic.write_text("not json", encoding="utf-8")
    r = train.post("/draft/from-classic")
    assert r.status_code == 400 and r.json()["error"] == "classic"
    train.classic.write_text(json.dumps({"no": "form"}), encoding="utf-8")
    r = train.post("/draft/from-classic")
    assert r.status_code == 400 and r.json()["message"].endswith("the classic page's saved settings have no form")
    train.classic.write_text(json.dumps(classic_state()), encoding="utf-8")
    assert train.post("/draft/from-classic", stale=True).status_code == 409
    assert train.get()["rev"] == 0


def test_to_classic_writes_the_draft_keeping_the_pages_own_flags(train):
    train.classic.write_text(json.dumps(classic_state()), encoding="utf-8")
    train.change({"seed": 77, "lora_rank": 20})
    r = train.post("/draft/to-classic")
    assert r.status_code == 200 and r.json() == {"message": "The classic page now holds these settings. Reload it "
                                                            "if it is open."}
    written = json.loads(train.classic.read_text(encoding="utf-8"))
    assert written["form"]["seed"] == 77 and written["form"]["lora_rank"] == 20
    assert written["advanced"] is True and written["wizard_set_up"] is True and written["wizard_goal"] == "person"
    assert "wizard_model_auto" not in written
    assert train.writes[-1] == configfiles.classic_text(train.ui.draft().whole_state(), classic_state())
    # (classic -> draft -> classic on the real page's files: test_config_files_classic.py)


def test_to_classic_with_no_classic_file_and_a_write_that_fails(train):
    assert train.post("/draft/to-classic").status_code == 200
    written = json.loads(train.classic.read_text(encoding="utf-8"))
    assert written["advanced"] is False and written["wizard_set_up"] is False and "wizard_goal" not in written
    train.write_ok = False
    r = train.post("/draft/to-classic")
    assert r.status_code == 409 and r.json()["error"] == "save"
    assert train.post("/draft/to-classic", stale=True).status_code == 409


def test_classic_round_trip_draft_to_classic_to_draft(train, tmp_path):
    """draft -> classic -> draft: the same values, loaded config and engine state."""
    p = tmp_path / "a.yaml"
    p.write_text(config_text(missing=0, unknown=False), encoding="utf-8")
    train.post("/draft/load", path=str(p))
    train.change({"seed": 5})
    before = train.ui.draft().whole_state()
    train.post("/draft/to-classic")
    (tmp_path / "other").mkdir()
    other = Train(tmp_path / "other")
    other.classic.write_bytes(train.classic.read_bytes())
    other.post("/draft/from-classic")
    after = other.ui.draft().whole_state()
    for k in ("form", "base", "engine"):
        assert after[k] == before[k], k
    assert after["origins"] == before["origins"]  # (a loaded config: rule 4, as the Load gave it)


def test_classic_round_trip_without_a_loaded_config_loses_the_owners_mark_on_app_values(train, tmp_path):
    """The known limit (the classic file keeps no record of whose a value is): draft -> classic -> draft, nothing
    loaded, keeps the owner's mark only on values that are not the app's; one set to the app's own value comes back
    as the app's."""
    train.change({"seed": 5, "lora_rank": train.get()["values"]["lora_rank"]})
    assert owner_keys(train.get()) == {"seed", "lora_rank"}
    train.post("/draft/to-classic")
    (tmp_path / "other").mkdir()
    other = Train(tmp_path / "other")
    other.classic.write_bytes(train.classic.read_bytes())
    body = other.post("/draft/from-classic").json()["draft"]
    assert body["values"] == train.get()["values"] and owner_keys(body) == {"seed"}
    assert_app_values(other.ui.draft(), body)


def from_classic_of(train, source: "Train") -> dict:
    """source's draft written as the classic page's state (to-classic), brought into `train`'s draft."""
    assert source.post("/draft/to-classic").status_code == 200
    train.classic.write_bytes(source.classic.read_bytes())
    r = train.post("/draft/from-classic")
    assert r.status_code == 200, r.text
    return r.json()["draft"]


def test_from_classic_after_the_identity_preset_goes_by_value(train, tmp_path):
    """The page never clears the Identity preset's snapshot: a page that switched it on and off, nothing loaded, is
    not taken for a loaded one (rule 4 would make every key the owner's). By value: the same values, no key the
    owner's but one that is not the app's value. (Before 4.87.0 the preset also set `base`, its recipe going through
    from_config; since then it leaves `base` as it was, here nothing loaded. A state with both, as a Load after the
    preset leaves it, is the next test's.)"""
    (tmp_path / "src").mkdir()
    src = Train(tmp_path / "src")
    src.change({"preset_toggle": True})
    src.change({"preset_toggle": False})
    body = from_classic_of(train, src)
    written = json.loads(train.classic.read_text(encoding="utf-8"))
    assert written["base"] is None and written["preset_snapshot"]  # (the premise: the snapshot set, no Load)
    assert body["values"] == src.get()["values"]
    assert owner_keys(body) <= owner_keys(src.get()) and len(owner_keys(body)) < 5, owner_keys(body)
    assert_app_values(train.ui.draft(), body)


def test_from_classic_of_a_load_after_the_identity_preset_goes_by_value(train, tmp_path):
    """The known limit, pinned: the preset on, then a Load. The snapshot stays, so the state goes by value, not as a
    Load: the loaded values that differ from the app's stay the owner's, those equal to the app's come back as the
    app's (a direct Load would make every key the owner's)."""
    p = tmp_path / "a.yaml"
    p.write_text(config_text(missing=0, unknown=False), encoding="utf-8")
    (tmp_path / "src").mkdir()
    src = Train(tmp_path / "src")
    src.change({"preset_toggle": True})
    loaded = src.post("/draft/load", path=str(p)).json()["draft"]
    body = from_classic_of(train, src)
    written = json.loads(train.classic.read_text(encoding="utf-8"))
    assert isinstance(written["base"], dict) and written["preset_snapshot"]
    assert body["values"] == loaded["values"]
    assert {"job_name", "lora_rank"} <= owner_keys(body) < owner_keys(loaded)
    assert len(owner_keys(loaded)) - len(owner_keys(body)) > 100  # (what rule 4 would have marked)
    assert_app_values(train.ui.draft(), body)


@pytest.mark.parametrize("preset", ["Ideogram-4", "LTX-2.5", "Z-Image"])
def test_from_classic_of_a_model_switch_marks_only_the_switch(train, preset):
    """A classic page switched to a model whose defaults set the sample steps and CFG (each other's model defaults:
    INPUT_KEYS): only the switch is the owner's. (_by_value settles the drivers first; in one go from nothing the
    model's own steps and CFG held each other as the owner's.)"""
    train.classic.write_text(json.dumps(classic_state(model_preset=preset)), encoding="utf-8")
    body = train.post("/draft/from-classic").json()["draft"]
    assert body["values"]["model_preset"] == preset and owner_keys(body) == {"model_preset"}
    assert_app_values(train.ui.draft(), body)


def test_the_real_hooks_point_at_the_classic_pages_files():
    """webui.new_ui_hooks(): the stage 3 hooks reach the classic page's own file, folder and functions (read only)."""
    hooks = webui.new_ui_hooks()
    assert Path(hooks.classic_file()) == webui.FORM_FILE and Path(hooks.app_root) == webui.ROOT
    opts = hooks.train_options(hooks.gpus())
    assert set(opts) == {"gpus", "configs", "megapixels", "dataset_kinds", "race", "merge_experts"}
    assert [g["id"] for g in opts["gpus"]] == webui.form_rules.device_entries(hooks.gpus(), "")["device"]["options"]
    assert "configs/example.yaml" in opts["configs"]
    assert callable(hooks.classic_write) and callable(hooks.dataset_list) and callable(hooks.add_dataset_folder)


# ---------------------------------------------------------------- what this machine offers

def test_train_options(train):
    train.gpus = ["cuda:0", "cuda:1"]
    (train.root / "configs" / "Mine.YML").write_text("seed: 1\n", encoding="utf-8")
    (train.root / "configs" / "notes.txt").write_text("x", encoding="utf-8")
    body = train.client.get("/api/v1/train/options").json()
    assert body["gpus"] == [{"id": "cuda:0", "label": "cuda:0", "name": None, "vram_gb": None},
                            {"id": "cuda:1", "label": "cuda:1", "name": None, "vram_gb": None}]
    assert body["configs"] == ["configs/example.yaml", "configs/Mine.YML"]
    assert body["megapixels"] == list(webui.MEGAPIXEL_CHOICES)
    assert body["dataset_kinds"] == ["auto", "person", "thing", "style"]
    from rulztrainer import race

    assert [g["name"] for g in body["race"]["groups"]] == list(race.RACE_KEYS)
    assert {"value": "both", "label": "Both experts"} in body["merge_experts"]
    train.gpus = []
    assert train.client.get("/api/v1/train/options").json()["gpus"][0]["id"] == "cpu"


def test_train_datasets_lists_counts_and_adds_a_folder(train, tmp_path):
    inside = train.datasets / "elena"
    inside.mkdir(parents=True)
    for i in range(3):
        (inside / f"{i}.png").write_bytes(b"\x89PNG")
    (inside / "0.txt").write_text("a caption", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere" / "photos"
    elsewhere.mkdir(parents=True)
    (elsewhere / "a.png").write_bytes(b"\x89PNG")
    body = train.client.get("/api/v1/train/datasets").json()
    assert [(Path(d["path"]).name, d["images"], d["captioned"]) for d in body["datasets"]] == [("elena", 3, 1)]
    r = train.post("/train/datasets", body={"path": str(elsewhere)})
    assert r.status_code == 200, r.text
    assert r.json()["added"] == str(elsewhere)
    assert [(Path(d["path"]).name, d["images"]) for d in r.json()["datasets"]] == [("elena", 3), ("photos", 1)]
    gone = tmp_path / "nothing_here"
    r = train.post("/train/datasets", body={"path": str(gone)})
    assert r.status_code == 400 and r.json() == {"error": "dataset", "message": f"Not a folder: {gone}"}
    r = train.post("/train/datasets", body={"path": str(train.datasets.parent)})
    assert r.status_code == 400 and r.json()["message"] == ("That folder holds the datasets folder: pick one "
                                                            "dataset inside it instead.")
    assert train.post("/train/datasets", body={"path": str(elsewhere)}, token=False).status_code == 401
    assert train.post("/train/datasets", body={"path": ""}).status_code == 400


def test_train_datasets_counts_are_kept_until_the_folder_changes(train, monkeypatch):
    inside = train.datasets / "elena"
    inside.mkdir(parents=True)
    (inside / "0.png").write_bytes(b"\x89PNG")
    assert train.client.get("/api/v1/train/datasets").json()["datasets"][0]["images"] == 1
    calls = []
    real = webui.dataset_counts
    monkeypatch.setattr(webui, "dataset_counts", lambda paths, *a: calls.append(paths) or real(paths, *a))
    assert train.client.get("/api/v1/train/datasets").json()["datasets"][0]["images"] == 1 and calls == []
    (inside / "1.png").write_bytes(b"\x89PNG")
    st = inside.stat()
    os.utime(inside, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    assert train.client.get("/api/v1/train/datasets").json()["datasets"][0]["images"] == 2 and len(calls) == 1


# ---------------------------------------------------------------- the token, and the issues outside the lock

@pytest.mark.parametrize("route", ["/draft/load", "/draft/save", "/draft/reset", "/draft/undo", "/draft/from-classic",
                                   "/draft/to-classic", "/train/datasets"])
def test_every_changing_route_needs_the_token(train, route):
    r = train.post(route, token=False, path="x.yaml")
    assert r.status_code == 401


@pytest.mark.parametrize("route", ["/draft/reset", "/draft/undo", "/draft/to-classic", "/draft/from-classic",
                                   "/draft/load", "/draft/save"])
def test_a_wrong_rev_or_id_is_409_rev_and_changes_nothing(train, route, tmp_path):
    """A stale rev or another draft's id: 409 `rev` with the draft as it is, and nothing changed: the draft (values,
    whose they are, id, rev, Undo), the classic page's file, the config file a Load would append to, no saved file.
    A whole replacement (Reset) comes first, so an Undo is on offer: it stays on offer and still brings back the values
    from before the Reset (a stale Undo of its own undoes nothing)."""
    train.change({"seed": 3})
    was = train.get()
    assert train.post("/draft/reset").status_code == 200
    assert train.get()["undo"] is not None
    train.classic.write_text(json.dumps(classic_state(seed=1234)), encoding="utf-8")
    classic = train.classic.read_bytes()
    cfg = tmp_path / "a.yaml"
    cfg.write_text(config_text(), encoding="utf-8")
    cfg_bytes = cfg.read_bytes()
    out = tmp_path / "out.yaml"
    fields = {"/draft/load": {"path": str(cfg)}, "/draft/save": {"path": str(out)}}.get(route, {})
    d = train.ui.draft()
    before, ident_rev, undo = d.whole_state(), (d.id, d.rev), d._undo
    for kw in ({"stale": True}, {"ident": "0" * 16}):
        r = train.post(route, **kw, **fields)
        assert r.status_code == 409 and r.json()["error"] == "rev" and r.json()["draft"]["rev"] == 2, r.text
    d = train.ui.draft()
    assert d.whole_state() == before and (d.id, d.rev) == ident_rev and d._undo == undo
    assert train.classic.read_bytes() == classic and cfg.read_bytes() == cfg_bytes and not out.exists()
    assert len(train.writes) == 0
    assert train.get()["undo"] == {"what": "Reset every setting to its default", "rev": 1}
    r = train.post("/draft/undo")
    assert r.status_code == 200, r.text
    back = r.json()["draft"]
    assert back["values"] == was["values"] and back["values"]["seed"] == 3 and owner_keys(back) == {"seed"}


@pytest.mark.parametrize("route", ["/draft/reset", "/draft/undo", "/draft/to-classic", "/draft/from-classic"])
def test_a_body_without_id_and_rev_is_400(train, route):
    r = train.post(route, body={"rev": 0})
    assert r.status_code == 400 and r.json()["error"] == "bad_request"
    d = train.ui.draft()
    r = train.post(route, body={"id": d.id, "rev": d.rev, "more": 1})
    assert r.status_code == 400 and r.json()["error"] == "bad_request"


def test_a_loads_issues_are_worked_out_after_the_lock(train, tmp_path, monkeypatch):
    """A slow run check (TrainConfig.validate on the copy) while a Load answers does not hold a GET of the draft."""
    p = tmp_path / "a.yaml"
    p.write_text(config_text(missing=0, unknown=False), encoding="utf-8")
    entered, release = threading.Event(), threading.Event()
    real = TrainConfig.validate
    armed = []

    def slow(self, *a, **k):
        if armed:  # (the first check after the load starts: the load's own, in the route's worker thread)
            armed.clear()
            entered.set()
            release.wait(10)
        return real(self, *a, **k)

    monkeypatch.setattr(TrainConfig, "validate", slow)
    result = {}

    def load():
        result["r"] = train.post("/draft/load", path=str(p))

    t = threading.Thread(target=load)
    armed.append(1)
    t.start()
    try:
        assert entered.wait(10)
        t0 = time.monotonic()
        got = train.ui.draft().get()  # (another thread's read of the draft, while the load's check waits)
        assert time.monotonic() - t0 < 5 and got["values"]["job_name"] == "from_file"
    finally:
        release.set()
        t.join(20)
    assert result["r"].status_code == 200


# ---------------------------------------------------------------- the 3a fix round (F2 to F6)

def test_a_nul_in_a_path_is_400(train):
    """F2: a NUL no file name can hold: draft/save 400 `save` (no 500), draft/load 400 `config`, train/datasets 400
    `dataset` (not a folder); nothing written, the draft as it was."""
    was = train.get()
    r = train.post("/draft/save", path="a\u0000.yaml")
    assert r.status_code == 400 and r.json()["error"] == "save" and "null" in r.json()["message"], r.text
    r = train.post("/draft/save", path="configs/a\u0000.yaml", replace=True)
    assert r.status_code == 400 and r.json()["error"] == "save", r.text
    r = train.post("/draft/load", path="a\u0000.yaml")
    assert r.status_code == 400 and r.json()["error"] == "config", r.text
    r = train.post("/train/datasets", body={"path": "a\u0000b"})
    assert r.status_code == 400 and r.json() == {"error": "dataset", "message": "Not a folder: a\u0000b"}, r.text
    now = train.get()
    assert now["values"] == was["values"] and now["rev"] == was["rev"]


def test_an_upload_name_over_255_characters_is_400(train):
    """F5."""
    r = train.post("/draft/load", name="a" * 251 + ".yaml", text="seed: 1\n")
    assert r.status_code == 400 and r.json() == {"error": "bad_request",
                                                 "message": "The file name is longer than 255 characters."}
    assert train.get()["rev"] == 0
    assert train.post("/draft/load", name="a" * 250 + ".yaml", text="seed: 1\n").status_code == 200


def write_report(folder: Path, warnings=("a warning",)) -> None:
    """A Check dataset report made from the folder's pictures as they are now (datacheck's own stamps)."""
    files = datacheck.list_images(folder)
    report = {"version": datacheck.VERSION, "warnings": list(warnings),
              "stamps": {datacheck.rel_of(folder, p): datacheck.stamp_of(p) for p in files}}
    (folder / datacheck.CACHE_DIR).mkdir(exist_ok=True)
    (folder / datacheck.CACHE_DIR / datacheck.REPORT_FILE).write_text(json.dumps(report), encoding="utf-8")


def folder_times(folder: Path) -> dict:
    return {d: d.stat().st_mtime_ns for d in [folder, *folder.rglob("*")] if d.is_dir()}


def keep_folder_times(times: dict) -> None:
    for d, ns in times.items():
        os.utime(d, ns=(ns, ns))


def test_train_datasets_sees_changes_inside_subfolders(train, monkeypatch):
    """F3: the counts and the report's `stale` are kept by every file's size and change time, not the folder's: a
    picture added in a subfolder, a caption added there, a picture or a caption edited in place, each seen with every
    folder's own change time put back."""
    ds = train.datasets / "elena"
    for sub in ("a", "b"):
        (ds / sub).mkdir(parents=True)
        (ds / sub / "0.png").write_bytes(b"\x89PNG one")
        (ds / sub / "0.txt").write_text("a caption", encoding="utf-8")
    write_report(ds)

    def listed():
        rows = train.client.get("/api/v1/train/datasets").json()["datasets"]
        return [(r["images"], r["captioned"], r["check"]) for r in rows]

    assert listed() == [(2, 2, {"warnings": ["a warning"], "stale": False})]
    calls = []
    real = webui.dataset_counts
    monkeypatch.setattr(webui, "dataset_counts", lambda paths, *a: calls.append(paths) or real(paths, *a))
    assert listed() == [(2, 2, {"warnings": ["a warning"], "stale": False})] and calls == []  # (kept)
    times = folder_times(ds)
    (ds / "b" / "1.png").write_bytes(b"\x89PNG two")
    keep_folder_times(times)
    assert listed() == [(3, 2, {"warnings": ["a warning"], "stale": True})] and len(calls) == 1
    (ds / "b" / "1.txt").write_text("another", encoding="utf-8")
    keep_folder_times(times)
    assert listed() == [(3, 3, {"warnings": ["a warning"], "stale": True})] and len(calls) == 2
    write_report(ds)
    keep_folder_times(times)
    assert listed() == [(3, 3, {"warnings": ["a warning"], "stale": False})] and len(calls) == 3
    pic = ds / "a" / "0.png"
    st = pic.stat()
    pic.write_bytes(b"\x89PNG ONE")  # (the same size, a later change time)
    os.utime(pic, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    keep_folder_times(times)
    assert listed() == [(3, 3, {"warnings": ["a warning"], "stale": True})] and len(calls) == 4
    cap = ds / "a" / "0.txt"
    st = cap.stat()
    cap.write_text("a CAPTION", encoding="utf-8")  # (in place: counts the same, read again)
    os.utime(cap, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    keep_folder_times(times)
    assert listed() == [(3, 3, {"warnings": ["a warning"], "stale": True})] and len(calls) == 5


def test_train_datasets_leaves_a_rows_control_pictures_out(train):
    """F4: a draft row with a control folder: its pictures are not counted as training pictures, and the report's
    `stale` leaves them out, as the classic picker does (DatasetPicker.control_dirs)."""
    ds = train.datasets / "edits"
    (ds / "control").mkdir(parents=True)
    for i in range(3):
        (ds / f"{i}.png").write_bytes(b"\x89PNG")
        (ds / f"{i}.txt").write_text("make it blue", encoding="utf-8")
    for i in range(2):
        (ds / "control" / f"{i}.png").write_bytes(b"\x89PNG")
    report = {"version": datacheck.VERSION, "warnings": [],
              "stamps": {f"{i}.png": datacheck.stamp_of(ds / f"{i}.png") for i in range(3)}}
    (ds / datacheck.CACHE_DIR).mkdir()
    (ds / datacheck.CACHE_DIR / datacheck.REPORT_FILE).write_text(json.dumps(report), encoding="utf-8")

    def listed():
        rows = train.client.get("/api/v1/train/datasets").json()["datasets"]
        return [(r["images"], r["captioned"], r["check"]["stale"]) for r in rows]

    assert listed() == [(5, 3, True)]  # (no row names a control folder: the classic picker counts them too)
    d = train.ui.draft()
    with d._request():  # (the row as a Load or the classic page puts it; whether PATCH shows its box is stage 2's)
        d.control("datasets").value = [{"path": str(ds), "control_dir": "control"}]
    assert [r.get("control_dir") for r in d.whole_state()["form"]["datasets"]] == ["control"]
    assert listed() == [(3, 3, False)]
    assert webui.dataset_counts([str(ds)], {str(ds): "control"})[str(ds)] == (3, 3)  # (the classic picker's call)


def test_the_classic_state_file_written_from_two_threads_lands_whole(tmp_path, monkeypatch):
    """F6: the page's event loop and draft/to-classic (a worker thread) write .webui_form.json; each write has its own
    temporary file, so no write raises, every write that says it landed left a whole file, and none is left behind.
    (With one shared name, before the fix, a thread's clean-up raised PermissionError out of save_form_state. Windows
    may still refuse one replace while the other thread holds the file: that write says False, so how many land per
    thread is not pinned; seen 1 run in 25 with one thread landing none.)"""
    target = tmp_path / ".webui_form.json"
    monkeypatch.setattr(webui, "FORM_FILE", target)
    texts = [json.dumps({"form": {"x": c * 200_000}}) for c in "ab"]
    torn, landed, raised = [], [0, 0], []
    start = threading.Barrier(2)

    def writer(i):
        start.wait()
        for _ in range(40):
            try:
                if not webui.save_form_state(texts[i]):
                    continue
            except Exception as e:  # noqa: BLE001 - recorded: the test names it
                raised.append(repr(e))
                continue
            landed[i] += 1
            for _try in range(20):
                try:
                    got = target.read_text(encoding="utf-8")
                    break
                except OSError:  # (Windows: the other thread's replace holds the file this moment)
                    time.sleep(0.005)
            else:
                continue
            if got not in texts:
                torn.append(len(got))

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert raised == [] and torn == [] and sum(landed) > 0, (raised, torn, landed)
    assert target.read_text(encoding="utf-8") in texts
    assert list(tmp_path.glob("*.tmp")) == []
