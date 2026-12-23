"""rulztrainer/app/draft.py and GET / PATCH /api/v1/draft (docs/new-ui-contract.md): the server-owned settings draft
over webui.headless_form, through the API on a fresh FastAPI app with a temporary draft file.

The proof that the API path is the engine path: the golden scenarios made only of a person's changes and reloads
(tests/golden/model_rules.json, recorded on the real classic page) replayed through PATCH, a reload being a restarted
server reading the draft file, give the golden's config, greyed-out controls, choices, notices and errors."""
import json
import logging
import re
import sys
import threading
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "golden"))

import record_model_rules as rec  # noqa: E402
import webui  # noqa: E402
from rulztrainer.app import api, draft, rules, schema, security  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
GOLDEN = json.loads(rec.GOLDEN.read_text(encoding="utf-8"))
SPEC = rules.load_spec()
W_KEYS = [c["key"] for c in SPEC["controls"] if c["in"] == "w"]
ALL_KEYS = [c["key"] for c in SPEC["controls"]]


class Server:
    """A FastAPI app with the new UI mounted on it, the draft kept in `tmp`; restart() is a new process's server on
    the same draft file."""

    def __init__(self, tmp: Path, factory=None):
        self.tmp, self.factory = tmp, factory or webui.headless_form
        self.file = tmp / ".webui_draft.json"
        self.lines: list[str] = []
        self.start()

    def start(self) -> None:
        self.app = FastAPI()
        hooks = api.Hooks(version="t", job=JobState(job_file=self.tmp / "job.json"),
                          history_root=lambda: self.tmp / "history", form_factory=self.factory,
                          draft_file=self.file)
        self.ui = api.mount(self.app, hooks, dist_dir=self.tmp / "dist", names={"mypc"})
        self.client = TestClient(self.app, base_url=BASE, client=HERE)
        self.token = self.ui.tokens.issue()

    restart = start

    def get(self) -> dict:
        r = self.client.get("/api/v1/draft")
        assert r.status_code == 200, r.text
        return r.json()

    def ident(self) -> str:
        """The draft's id (version 2: every PATCH carries it), as a page holds it from its last answer."""
        return self.ui.draft().id

    def patch(self, rev, changes, token: str | None = "", reset: list | None = None,
              ident: str | None = None) -> "object":
        headers = {security.TOKEN_HEADER: self.token if token == "" else token} if token is not None else {}
        body = {"id": self.ident() if ident is None else ident, "rev": rev, "set": changes}
        if reset is not None:
            body["reset"] = reset
        return self.client.patch("/api/v1/draft", json=body, headers=headers)

    def reset(self, keys: list) -> dict:
        """A PATCH reset on the current rev."""
        r = self.patch(self.get()["rev"], {}, reset=keys)
        assert r.status_code == 200, r.text
        return r.json()

    def change(self, changes: dict) -> dict:
        """A PATCH on the current rev that must apply every key."""
        r = self.patch(self.get()["rev"], changes)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["skipped"] == [], body["skipped"]
        return body


@pytest.fixture
def server(tmp_path):
    return Server(tmp_path)


# ---------------------------------------------------------------- the golden scenarios through PATCH


def replayable(steps) -> bool:
    return all(a[0] in ("set", "extra", "reload") for a in steps)


REPLAYED = [name for name, steps in rec.SCENARIOS + [rec.BOTH_PATHS] if replayable(steps)]
STEPS = dict(rec.SCENARIOS + [rec.BOTH_PATHS])


def test_the_replayed_scenarios_cover_what_the_contract_names():
    """turbo, the Identity preset, family switches with a reload between (ideogram_krea_turbo, sweep_split); the
    others are left out for a step the draft has no route or value for ("type": a keystroke each; "load": no load
    route yet; "advanced": not a draft value; "tick": one click on one row, where a PATCH sends the whole list: the
    draft's new training is tested on its own, test_app_draft_v2.py)."""
    assert {"turbo_modes", "identity_preset", "ideogram_krea_turbo", "sweep_split", "all_presets"} <= set(REPLAYED)
    left_out = sorted(set(STEPS) - set(REPLAYED))
    assert left_out == ["explicit_arch_away_back", "explicit_arch_away_reload_back", "explicit_arch_identity",
                        "explicit_arch_reload", "explicit_arch_rules", "explicit_arch_video_reload", "finetune_load",
                        "load_reload", "loads", "ltx25_source_custom", "new_training", "new_training_load",
                        "rank_alpha", "sdxl_klein_optimizers"], left_out
    for name in left_out:
        assert {a[0] for a in STEPS[name]} & {"type", "load", "advanced", "tick"}, name


def option_values(field: dict):
    return [v for v, _ in field["options"]] if "options" in field else None


def normalized(notices: list[dict]) -> list[list]:
    out = []
    for n in notices:  # (as the recorder records them)
        out.append([n["type"], rec.normalized_notice(n["message"])])
    return out


def golden_enabled(step: dict, fresh_disabled: set) -> dict:
    """Every Form.w control's enabled state at the step, from the golden's record (which keeps what differs from the
    fresh page: the settings the model restricts and those of them left enabled, then the others greyed out or no
    longer greyed out)."""
    limited, left = set(step.get("family_limited", [])), set(step.get("limited_enabled", []))
    off, on = set(step.get("disabled", [])), set(step.get("enabled", []))
    return {k: (k in left) if k in limited else False if k in off else True if k in on else k not in fresh_disabled
            for k in W_KEYS}


@pytest.mark.parametrize("name", REPLAYED)
def test_golden_scenario_through_patch(tmp_path, name):
    srv = Server(tmp_path)
    fresh = srv.get()
    fresh_cfg, fresh_values = fresh["config"], fresh["values"]
    fresh_options = {k: option_values(fresh["fields"][k]) for k in W_KEYS}
    # greyed out on the fresh page: the settings the default model restricts (but those only cut) and the others
    fresh_disabled = set(GOLDEN["fresh"].get("disabled", [])) | (
        set(GOLDEN["fresh"].get("family_limited", [])) - set(GOLDEN["fresh"].get("limited_enabled", [])))
    # the fresh draft is the golden's fresh page
    assert sorted(k for k in W_KEYS if not fresh["fields"][k]["enabled"]) == sorted(fresh_disabled)
    for k, opts in GOLDEN["fresh"].get("options", {}).items():
        assert fresh_options[k] == opts, k
    assert fresh["rev"] == 0 and fresh["notices"] == [] and fresh["errors"] == []
    assert len(STEPS[name]) == len(GOLDEN["scenarios"][name])
    problems = []
    for i, (action, want) in enumerate(zip(STEPS[name], GOLDEN["scenarios"][name]), 1):
        where = f"{name} step {i} ({want['step']})"
        if action[0] == "reload":
            srv.restart()
            body = srv.get()
        else:
            r = srv.patch(srv.get()["rev"], {action[1]: action[2]})
            assert r.status_code == 200, f"{where}: {r.text}"
            body = r.json()
            assert body["skipped"] == [] and body["overridden"] == [], f"{where}: {body['skipped']} {body['overridden']}"
        assert body["config"] is not None, f"{where}: {body['issues']}"
        cfg = {k: v for k, v in body["config"].items() if k not in rec.EXCLUDED and v != fresh_cfg.get(k)}
        values = {k: v for k, v in body["values"].items() if k not in rec.EXCLUDED}
        snapshot = {k: v for k, v in values.items()
                    if fresh_values.get(k, "<none>") != v and not (k in cfg and cfg[k] == v)}
        enabled = {k: body["fields"][k]["enabled"] for k in W_KEYS}
        options = {k: option_values(body["fields"][k]) for k in W_KEYS
                   if k not in rec.EXCLUDED and k not in rec.EXCLUDED_OPTIONS
                   and option_values(body["fields"][k]) != fresh_options[k]}
        now = {"cfg": cfg, "snapshot": snapshot, "options": options, "notices": normalized(body["notices"]),
               "errors": body["errors"]}
        for key in now:
            if now[key] != want.get(key, [] if key in ("notices", "errors") else {}):
                problems.append(f"{where} {key}: golden {want.get(key)}, draft {now[key]}")
        expected = golden_enabled(want, fresh_disabled)
        wrong = sorted(k for k in W_KEYS if enabled[k] != expected[k])
        if wrong:
            problems.append(f"{where} enabled differs for {[(k, enabled[k]) for k in wrong]}")
    assert not problems, "\n".join(problems[:40])


# ---------------------------------------------------------------- GET


def test_get_answers_the_whole_draft(server):
    body = server.get()
    assert set(body) == {"version", "id", "rev", "values", "fields", "config", "issues", "base", "undo", "notices",
                         "errors", "guide", "offers", "run_as", "run_set"}
    # release 3a: a fresh draft is not set up; the Guide's recommendations are offers from the start (classic Wizard)
    assert body["guide"]["set_up"] is False and isinstance(body["offers"], list)
    assert all({"key", "value", "text", "reason", "applied", "auto", "visible"} <= set(o) for o in body["offers"])
    assert body["version"] == 2 and body["rev"] == 0 and body["notices"] == [] and body["errors"] == []
    assert re.fullmatch(r"[0-9a-f]{16}", body["id"]) and body["base"] is None and body["undo"] is None
    # (release 3b: the draft's own run_as keys beside the form's; never in the schema or the control spec)
    assert set(body["values"]) == set(body["fields"]) == set(ALL_KEYS) | set(draft.RUN_AS_KEYS)
    assert not set(draft.RUN_AS_KEYS) & set(ALL_KEYS)
    assert body["values"]["run_as_mode"] == "one" and body["values"]["run_as_seeds"] == ""
    assert all("enabled" in f and f["yours"] is False for f in body["fields"].values())  # rule 1: all the app's
    assert body["fields"]["lora_alpha"]["follows"] == "lora_rank"
    assert option_values(body["fields"]["optimizer"]) and "options" not in body["fields"]["seed"]
    assert [v for v, _ in body["fields"]["model_source"]["options"]] == [rules.FILE_SOURCE, rules.HF_SOURCE]
    assert body["config"]["seed"] == body["values"]["seed"] and body["config"]["job_name"]
    # a fresh draft has no dataset: the run's check refuses it
    assert [i["message"] for i in body["issues"]] == ["No dataset: pick at least one (datasets), or set dataset_dir"]
    assert not server.file.exists()  # a GET writes nothing
    r = server.client.get("/api/v1/draft")
    assert r.headers["cache-control"] == "no-store"


def test_without_a_form_factory_the_draft_is_not_there(tmp_path):
    app = FastAPI()
    api.mount(app, api.Hooks(job=JobState(job_file=tmp_path / "j.json"), history_root=lambda: tmp_path),
              dist_dir=tmp_path / "dist", names=set())
    r = TestClient(app, base_url=BASE, client=HERE).get("/api/v1/draft")
    assert r.status_code == 503 and r.json()["error"] == "draft"


def test_the_real_hooks_keep_the_draft_beside_the_form_file(tmp_path, monkeypatch):
    assert webui.DRAFT_FILE == webui.FORM_FILE.with_name(".webui_draft.json")
    monkeypatch.setattr(webui, "DRAFT_FILE", tmp_path / ".webui_draft.json")
    hooks = webui.new_ui_hooks()
    assert hooks.draft_file == tmp_path / ".webui_draft.json"
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set())
    client = TestClient(app, base_url=BASE, client=HERE)
    fresh = client.get("/api/v1/draft").json()
    assert fresh["rev"] == 0
    r = client.patch("/api/v1/draft", json={"id": fresh["id"], "rev": 0, "set": {"seed": 7}},
                     headers={security.TOKEN_HEADER: ui.tokens.issue()})
    assert r.status_code == 200 and r.json()["rev"] == 1 and (tmp_path / ".webui_draft.json").is_file()


def test_issues_come_from_to_config_and_the_runs_own_check(server):
    """to_config's refusal (Save and Start) leaves no config; else TrainConfig.validate's first refusal, addressed to
    its field and control when a model's table (capabilities.py) raised it."""
    body = server.change({"datasets": [{"path": str(server.tmp)}]})
    assert body["issues"] == [] and body["config"] is not None
    # (to_config reads it as numbers: refused; the field shows with fine-tuning only)
    bad = server.change({"finetune": True, "finetune_extract_ranks": "many"})
    assert bad["config"] is None and len(bad["issues"]) == 1
    assert bad["issues"][0]["message"].startswith("A setting is invalid: ")
    d = server.ui.draft()
    cfg = TrainConfig(model_path=rules.MODEL_PRESETS["SDXL-Base-1.0"], block_swap=4)
    with pytest.raises(ValueError) as refused:
        cfg.validate()
    issue = d._issue(cfg, str(refused.value))
    assert set(issue) == {"field", "key", "message"} and issue["key"] == schema.form_key_of(issue["field"])
    assert "not available for SDXL" in issue["message"]
    assert d._issue(cfg, "something else") == {"message": "something else"}


# ---------------------------------------------------------------- PATCH: rev, refusals, skipped, overridden


def test_a_stale_rev_gets_409_with_the_current_draft(server):
    server.change({"seed": 7})
    r = server.patch(0, {"seed": 9})
    assert r.status_code == 409
    body = r.json()
    assert body["error"] == "rev" and body["draft"]["rev"] == 1 and body["draft"]["values"]["seed"] == 7.0
    assert server.get()["values"]["seed"] == 7.0
    # the 409's draft carries its own issues (worked out after the lock), and the answer has none beside "error"
    assert "issues" not in body
    assert [i["message"] for i in body["draft"]["issues"]] == [
        "No dataset: pick at least one (datasets), or set dataset_dir"]


@pytest.mark.parametrize("changes", [{"no_such_key": 1, "seed": 7}])  # (stage 2c: every control is taken)
def test_an_unknown_or_refused_key_changes_nothing(server, changes):
    r = server.patch(0, changes)
    assert r.status_code == 400 and r.json()["error"] == "bad_request"
    assert set(r.json()["keys"]) == {k for k in changes if k != "seed"}
    body = server.get()
    assert body["rev"] == 0 and body["values"]["seed"] != 7 and not server.file.exists()


@pytest.mark.parametrize("raw", ['{"id": @ID, "set": {}}', '{"id": @ID, "rev": "0", "set": {}}',
                                 '{"id": @ID, "rev": true, "set": {}}', '{"id": @ID, "rev": 0, "set": []}',
                                 '{"id": @ID, "rev": 0, "set": {}, "more": 1}', '[]', 'not json',
                                 '{"id": @ID, "rev": 0, "set": {"seed": NaN}}',
                                 '{"id": @ID, "rev": 0, "set": {"seed": Infinity}}',
                                 '{"id": @ID, "rev": 0, "set": {"seed": 1e309}}',
                                 '{"id": @ID, "rev": 0, "set": {"seed": -1e999}}',
                                 '{"id": @ID, "rev": -1, "set": {"seed": 7}}',
                                 '{"rev": 0, "set": {"seed": 7}}', '{"id": 5, "rev": 0, "set": {"seed": 7}}',
                                 '{"id": null, "rev": 0, "set": {"seed": 7}}',
                                 '{"id": @ID, "rev": 0, "reset": "seed"}', '{"id": @ID, "rev": 0, "reset": [5]}',
                                 '{"id": @ID, "rev": 0, "set": {"seed": 7}, "reset": ["seed"]}',
                                 pytest.param('[' * 100_000 + ']' * 100_000, id="nested_too_deep")])
def test_a_malformed_body_is_400(server, raw):
    """Each body well formed but for the one thing it gets wrong (the real id where it has one: a missing or wrong
    rev or set is what fails, not the id). ({"id", "rev"} alone is a valid change of nothing.)"""
    raw = raw.replace("@ID", json.dumps(server.ident()))
    r = server.client.patch("/api/v1/draft", content=raw.encode(),
                            headers={security.TOKEN_HEADER: server.token, "content-type": "application/json"})
    assert r.status_code == 400 and r.json()["error"] == "bad_request", r.text
    assert server.get()["rev"] == 0 and server.get()["values"]["seed"] != 7


@pytest.mark.parametrize("length", [bytes([0xB2]), chr(0x663).encode("utf-8"), b"1e9", b"-5", b" 12", b""],
                         ids=["superscript_two", "arabic_indic_three", "1e9", "minus", "space", "empty"])
def test_a_content_length_that_is_no_number_never_gives_500(length):
    """json_body: the superscript two (as Starlette reads the header, latin-1) is a digit to str.isdigit() and int()
    of it raises; a header that is not ASCII digits is left to the read's own cap."""
    import asyncio

    from starlette.requests import Request

    body = b'{"rev": 0, "set": {}}'
    sent = {"done": False}

    async def receive():
        if sent["done"]:
            return {"type": "http.disconnect"}
        sent["done"] = True
        return {"type": "http.request", "body": body, "more_body": False}

    scope = {"type": "http", "method": "PATCH", "path": "/api/v1/draft", "query_string": b"",
             "headers": [(b"content-length", length)]}
    assert asyncio.run(api.json_body(Request(scope, receive))) == {"rev": 0, "set": {}}
    sent["done"] = False  # and a length of 5,000 digits (more than int() reads) is too large, not a 500
    scope["headers"] = [(b"content-length", b"9" * 5000)]
    with pytest.raises(security.ApiError) as refused:
        asyncio.run(api.json_body(Request(scope, receive)))
    assert refused.value.status == 413 and refused.value.code == "too_large"
    sent["done"] = False  # leading zeros (HTTP allows them) do not make a length larger: 13 digits for 21 bytes
    scope["headers"] = [(b"content-length", b"0000000000021")]
    assert asyncio.run(api.json_body(Request(scope, receive))) == {"rev": 0, "set": {}}


def test_a_body_over_256_kb_is_413(server):
    r = server.patch(0, {"sample_prompts": "x" * (draft.MAX_BODY + 10)})
    assert r.status_code == 413 and r.json()["error"] == "too_large"
    ok = server.patch(0, {"sample_prompts": "x" * 1000})
    assert ok.status_code == 200 and ok.json()["rev"] == 1


def test_what_a_person_could_not_give_is_skipped_and_the_rest_applies(server):
    fresh = server.get()
    assert not fresh["fields"]["lr_alpha_scale"]["enabled"]
    r = server.patch(0, {"lr_alpha_scale": True, "optimizer": "nope", "seed": "12", "flip_augment": "yes",
                         "trigger_word": 5, "resolutions": [0.123], "lora_rank": 32})
    assert r.status_code == 200
    body = r.json()
    reasons = {s["key"]: s["reason"] for s in body["skipped"]}
    assert reasons == {"lr_alpha_scale": "greyed out", "optimizer": "not one of its choices", "seed": "not a number",
                       "flip_augment": "not on or off (true or false)", "trigger_word": "not text",
                       "resolutions": "not among its choices"}
    v = body["values"]
    assert v["lora_rank"] == 32.0 and v["lora_alpha"] == 32.0  # applied (and Alpha followed Rank)
    for key in reasons:
        assert v[key] == fresh["values"][key], key
    assert body["rev"] == 1 and all(i.get("key") not in reasons for i in body["issues"])


NUL, BELL, ESC = chr(0), chr(7), chr(27)


def test_text_and_numbers_a_box_cannot_hold_are_skipped(server, tmp_path):
    """Text with a C0 control character (NUL above all: no path or name holds one) other than tab, line feed and
    carriage return; a number too large for a float (a JSON integer of 400 digits); in a dataset row too, with a
    number the picker reads as infinite or not a number ("inf", "nan" as text)."""
    huge = 10 ** 400
    row = {"path": str(tmp_path), "resolutions": [1.0], "repeats": 1}
    r = server.patch(0, {"transformer_file": "a" + NUL + "b", "job_name": "x" + ESC, "trigger_word": "t" + BELL,
                         "seed": huge, "lora_rank": -huge,
                         "sample_prompts": "one\ntwo\r\nthree\tfour", "learning_rate": 0.0005})
    assert r.status_code == 200, r.text
    body = r.json()
    reasons = {s["key"]: s["reason"] for s in body["skipped"]}
    text = "holds a control character a text box cannot take"
    assert reasons == {"transformer_file": text, "job_name": text, "trigger_word": text, "seed": "not a number",
                       "lora_rank": "not a number"}
    assert body["values"]["sample_prompts"] == "one\ntwo\r\nthree\tfour" and body["values"]["learning_rate"] == 0.0005
    for bad in ({**row, "trigger": "a" + NUL}, {**row, "control_dir": "c" + NUL}, {**row, "weight": huge},
                {**row, "repeats": huge}, {**row, "samples": -huge}, {**row, "resolutions": [huge]},
                {**row, "weight": "inf"}, {**row, "weight": "nan"}, {**row, "repeats": "inf"}):
        r = server.patch(body["rev"], {"datasets": [bad]})
        assert r.status_code == 200, (bad, r.text)
        skipped = r.json()["skipped"]
        assert [s["key"] for s in skipped] == ["datasets"], bad
        assert skipped[0]["reason"].startswith("not a dataset list the picker holds"), skipped
        assert r.json()["rev"] == body["rev"]
    # a lone surrogate (a JSON escape of U+D800: UTF-8 cannot hold it, so no answer or file could), in a text box and
    # in a dataset row
    lone = chr(92) + "ud800"
    for change in ('"job_name": "a' + lone + 'b"',
                   '"datasets": [{"path": ' + json.dumps(str(tmp_path)) + ', "trigger": "t' + lone + '"}]'):
        raw = '{"id": "' + server.ident() + '", "rev": ' + str(body["rev"]) + ', "set": {' + change + '}}'
        r = server.client.patch("/api/v1/draft", content=raw.encode(),
                                headers={security.TOKEN_HEADER: server.token, "content-type": "application/json"})
        assert r.status_code == 200 and len(r.json()["skipped"]) == 1, (change, r.text[:300])
        assert server.get()["rev"] == body["rev"]


def test_a_saved_value_the_check_cannot_take_still_answers(server):
    """A draft file holding a NUL in a file name (written before the PATCH check, or by hand): every answer is still
    one (the issues say what went wrong), a PATCH applies, and a restart loads it."""
    server.change({"seed": 7})
    saved = json.loads(server.file.read_text(encoding="utf-8"))
    saved["form"].update(transformer_file="C:/models/a" + NUL + "b.safetensors", model_path="x/y" + NUL)
    server.file.write_text(json.dumps(saved), encoding="utf-8")
    server.restart()
    body = server.get()
    assert body["rev"] == 1 and body["issues"], body["issues"]
    assert server.change({"seed": 8})["rev"] == 2
    stale = server.patch(0, {"seed": 9})
    assert stale.status_code == 409 and stale.json()["draft"]["rev"] == 2


def test_an_emptied_number_box_is_set(server):
    body = server.change({"seed": None})
    assert body["values"]["seed"] is None and body["rev"] == 1
    assert body["config"]["seed"] == TrainConfig().seed  # (to_config: an emptied box takes its default)


def test_overridden_lists_a_key_a_later_rule_changed(server):
    """optimizer is applied before finetune (the page's order), whose rule sets the optimizer to adafactor."""
    body = server.change({"optimizer": "adamw", "finetune": True})
    assert body["overridden"] == ["optimizer"] and body["values"]["optimizer"] == "adafactor"
    assert body["values"]["finetune"] is True


def test_the_source_is_checked_on_the_model_the_patch_picks(server):
    """model_preset before model_source: single files are offered only for a model that takes them."""
    hidden = [{"key": "model_source", "reason": "hidden for this model: it reads Hugging Face only"}]
    # LTX-2.5 and single files in one PATCH: LTX-2.5 reads Hugging Face only, so the page hides single files
    r = server.patch(0, {"model_preset": "LTX-2.5", "model_source": rules.FILE_SOURCE})
    assert r.status_code == 200 and r.json()["skipped"] == hidden, r.text
    assert r.json()["values"]["model_preset"] == "LTX-2.5"
    assert r.json()["values"]["model_source"] == rules.HF_SOURCE
    r = server.patch(r.json()["rev"], {"model_source": rules.FILE_SOURCE})
    assert r.json()["skipped"] == hidden
    # back to a model that takes single files, and single files, in one PATCH: checked on that model, so taken
    body = server.change({"model_preset": "MOSS-Image-Base", "model_source": rules.FILE_SOURCE})
    assert body["values"]["model_source"] == rules.FILE_SOURCE and body["overridden"] == []


def test_patch_order_model_turbo_optimizer_then_the_page(server):
    d = server.ui.draft()
    order = d._order({"seed": 1, "optimizer": 1, "model_path": 1, "flip_augment": 1, "turbo_mode": 1,
                      "model_preset": 1, "model_source": 1, "video_data_preset": 1, "job_name": 1})
    assert order[:5] == ["model_preset", "model_path", "model_source", "turbo_mode", "optimizer"]
    assert order[5:] == sorted(order[5:], key=ALL_KEYS.index) and order[5:7] == ["job_name", "seed"]


def test_a_patch_that_changes_nothing_keeps_the_rev_and_writes_nothing(server):
    """Version 2, rule 2: a key set to the value it holds becomes the owner's, so that PATCH changes the draft (a new
    rev, a file); the same PATCH again, or one that only skips, changes nothing."""
    seed = server.get()["values"]["seed"]
    r = server.patch(0, {"seed": seed})
    assert r.status_code == 200 and r.json()["rev"] == 1 and r.json()["overridden"] == []
    assert r.json()["fields"]["seed"]["yours"] is True and server.file.exists()
    stamp = server.file.stat().st_mtime_ns
    again = server.patch(1, {"seed": seed, "lr_alpha_scale": True})  # (lr_alpha_scale: skipped, greyed out)
    assert again.json()["rev"] == 1 and server.file.stat().st_mtime_ns == stamp
    assert again.json()["skipped"] == [{"key": "lr_alpha_scale", "reason": "greyed out"}]


def test_datasets_are_taken_as_the_picker_holds_them(server, tmp_path):
    rows = [{"path": str(tmp_path), "resolutions": [1.0], "repeats": 2, "trigger": "ohwx"}]
    body = server.change({"datasets": rows})
    assert body["values"]["datasets"] == [{"path": str(tmp_path), "resolutions": [1.0], "repeats": 2,
                                           "trigger": "ohwx"}]
    assert body["overridden"] == [] and body["config"]["dataset_dir"] == str(tmp_path)
    for bad in ("C:/x", [{"path": ""}], [{"path": str(tmp_path), "repeats": "two"}], [str(tmp_path)]):
        r = server.patch(body["rev"], {"datasets": bad})
        assert r.json()["skipped"][0]["key"] == "datasets" and r.json()["rev"] == body["rev"], bad
        assert r.json()["values"]["datasets"] == body["values"]["datasets"]  # not half applied


def test_datasets_keep_the_pickers_order_and_say_so(server, tmp_path):
    """The picker keeps its rows in the order it first saw them (the classic list cannot be reordered): a PATCH that
    asks for another order is applied as the picker holds it and listed in overridden."""
    a, b = tmp_path / "a", tmp_path / "b"
    first = [{"path": str(a), "resolutions": [1.0], "repeats": 1}, {"path": str(b), "resolutions": [1.0], "repeats": 1}]
    server.change({"datasets": first})
    r = server.patch(1, {"datasets": first[::-1]})
    assert r.status_code == 200 and r.json()["overridden"] == ["datasets"]
    assert [d["path"] for d in r.json()["values"]["datasets"]] == [str(a), str(b)]


# ---------------------------------------------------------------- persistence


def test_a_restart_keeps_values_rev_and_the_identity_snapshot(server):
    server.change({"learning_rate": 0.0002})
    on = server.change({"preset_toggle": True})
    assert on["rev"] == 2 and on["values"]["learning_rate"] == 0.0001
    saved = json.loads(server.file.read_text(encoding="utf-8"))
    assert set(saved) == {"version", "id", "rev", "form", "origins", "base", "base_source", "engine",
                          "kept", "guide", "run_as"} and saved["rev"] == 2 and saved["version"] == 2
    engine = saved["engine"]
    assert {"preset_snapshot", "prodigyplus_held", *draft.FAMILY_FLAGS} <= set(engine) and "advanced" not in engine
    assert engine["preset_snapshot"]["learning_rate"] == 0.0002 and "advanced" not in saved["form"]
    assert engine["prodigyplus_held"] == {}
    assert saved["kept"]["preset_note"].startswith("Identity preset applied")
    server.restart()
    body = server.get()
    # (the config too: the preset's recipe goes through from_config, whose kept fields a restart would not have; the
    # recipe sets none the page has no control for)
    assert body["rev"] == 2 and body["values"] == on["values"] and body["config"] == on["config"]
    off = server.change({"preset_toggle": False})  # the settings from before the preset, after the restart too
    assert off["values"]["learning_rate"] == 0.0002 and off["rev"] == 3


USERS = {"learning_rate": 0.0003, "max_grad_norm": 2.0, "lora_ema": 0.95}  # the three boxes prodigyplus locks


def test_a_restart_keeps_the_values_prodigyplus_locked(server):
    """prodigyplus locks learning rate, weight average and max grad norm; leaving it gives the user's values back,
    after a restart too (restore puts the locked values back before the optimizer, whose sync would hold those)."""
    server.change(USERS)
    locked = server.change({"optimizer": "prodigyplus"})["values"]
    assert {k: locked[k] for k in USERS} == {"learning_rate": 1.0, "max_grad_norm": 0.0, "lora_ema": 0.0}
    assert json.loads(server.file.read_text(encoding="utf-8"))["engine"]["prodigyplus_held"] == USERS
    server.restart()
    assert not server.get()["fields"]["learning_rate"]["enabled"]
    back = server.change({"optimizer": "adamw"})
    assert {k: back["values"][k] for k in USERS} == USERS and back["fields"]["learning_rate"]["enabled"]
    assert json.loads(server.file.read_text(encoding="utf-8"))["engine"]["prodigyplus_held"] == {}


def test_a_draft_file_from_before_the_held_values_loads_as_before(server):
    """A 4.74.0 draft file without "prodigyplus_held": restore's own values are held (the old behaviour)."""
    server.change(USERS)
    server.change({"optimizer": "prodigyplus"})
    saved = json.loads(server.file.read_text(encoding="utf-8"))
    del saved["engine"]["prodigyplus_held"]
    server.file.write_text(json.dumps(saved), encoding="utf-8")
    server.restart()
    body = server.change({"optimizer": "adamw"})
    assert body["values"]["learning_rate"] == 1.0  # (the locked value, as restore left it)


def test_the_advanced_state_stays_off(server):
    """The draft's Advanced state stays off and reaches no rule: Alpha follows Rank while lora_alpha is the app's."""
    server.change({"lora_rank": 64})
    server.restart()
    d = server.ui.draft()
    assert d.form.rules.advanced is False
    d.form.rules.advanced = True  # (reaches no rule: the draft's own predicate decides)
    body = server.change({"lora_rank": 8})
    assert body["values"]["lora_alpha"] == 8.0  # Alpha follows Rank


@pytest.mark.parametrize("content", ["not json {", json.dumps({"version": 2, "rev": 1, "form": {}}),
                                     json.dumps({"version": 1, "rev": -1, "form": {}}),
                                     json.dumps({"version": 1, "rev": 3, "form": []}), "[]",
                                     json.dumps({"version": 1, "rev": 3, "form": {}, "prodigyplus_held": [1.0]}),
                                     # (a lone surrogate, as JSON escapes it: no answer or file could hold it)
                                     json.dumps({"version": 1, "rev": 3, "form": {"job_name": "a" + chr(0xD800)}})])
def test_a_file_that_cannot_be_read_is_moved_aside(tmp_path, content, capsys):
    (tmp_path / ".webui_draft.json").write_text(content, encoding="utf-8")
    srv = Server(tmp_path)
    body = srv.get()
    assert body["rev"] == 0 and body["values"]["seed"] == TrainConfig().seed
    assert not srv.file.exists() and (tmp_path / ".webui_draft.json.bad").read_text(encoding="utf-8") == content
    out = capsys.readouterr().out
    assert "moved to .webui_draft.json.bad; a fresh draft starts" in out
    assert srv.change({"seed": 7})["rev"] == 1 and srv.file.is_file()


# ---------------------------------------------------------------- token, Host, two at once


def test_patch_needs_the_token_and_both_check_the_host(server):
    assert server.patch(0, {"seed": 7}, token=None).status_code == 401
    assert server.patch(0, {"seed": 7}, token="wrong").json()["error"] == "token"
    evil = {"host": "evil.example:7870"}
    assert server.client.get("/api/v1/draft", headers=evil).status_code == 403
    r = server.client.patch("/api/v1/draft", json={"rev": 0, "set": {"seed": 7}},
                            headers={**evil, security.TOKEN_HEADER: server.token})
    assert r.status_code == 403 and r.json()["error"] == "host"
    assert server.get()["rev"] == 0


def test_two_patches_on_one_rev_one_wins(server):
    server.get()  # (the draft is made)
    barrier, results = threading.Barrier(2), {}

    ident = server.ident()

    def send(key, value):
        client = TestClient(server.app, base_url=BASE, client=HERE)
        barrier.wait()
        results[key] = client.patch("/api/v1/draft", json={"id": ident, "rev": 0, "set": {key: value}},
                                    headers={security.TOKEN_HEADER: server.token})

    threads = [threading.Thread(target=send, args=a) for a in (("seed", 7), ("job_name", "other"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    codes = sorted(r.status_code for r in results.values())
    assert codes == [200, 409], codes
    loser = next(r for r in results.values() if r.status_code == 409).json()
    assert loser["draft"]["rev"] == 1 and server.get()["rev"] == 1


# ---------------------------------------------------------------- notices, errors, notes


def test_a_raising_rule_handler_comes_back_in_errors(tmp_path):
    def factory(**kwargs):
        form = webui.headless_form(**kwargs)
        form.w["seed"].on_value_change(lambda e: 1 / 0)
        return form

    srv = Server(tmp_path, factory)
    body = srv.change({"seed": 7, "job_name": "x"})
    assert body["errors"] == ["ZeroDivisionError: division by zero"]
    assert body["values"]["seed"] == 7.0 and body["values"]["job_name"] == "x"  # the rest still ran
    assert srv.get()["errors"] == []  # (per request)


def test_notices_belong_to_their_request(tmp_path):
    calls = []

    def factory(**kwargs):
        form = webui.headless_form(**kwargs)
        plain = form.to_config

        def to_config():
            calls.append(1)
            form.notify(f"read {len(calls)}", type="info")
            return plain()

        form.to_config = to_config
        return form

    srv = Server(tmp_path, factory)
    first = {n["message"] for n in srv.get()["notices"]}
    assert first and all(t.startswith("read ") for t in first)
    r = srv.patch(0, {"turbo_mode": "none"})
    texts = {n["message"] for n in r.json()["notices"]}
    assert texts and not first & texts  # the GET's notices stay with the GET; the PATCH has its own reads
    after = {n["message"] for n in srv.get()["notices"]}
    assert after and not after & (first | texts)


@pytest.mark.parametrize("case", ["put_back", "cannot_be_put_back", "nor_saved"])
def test_a_change_that_still_raises_puts_the_draft_back(tmp_path, monkeypatch, case):
    always = case != "put_back"
    broken = {"on": True}

    class Broken(rules.Control):
        @property
        def value(self):
            return self._value

        @value.setter
        def value(self, new):
            if broken["on"] and (always or new == 5):  # (else kept: putting the state back sets every control)
                raise RuntimeError("broken control")
            self._value = new

    def factory(**kwargs):
        form = webui.headless_form(**kwargs)
        old = form.w["seed"]
        form.w["seed"] = Broken("number", old.value, key="seed")
        return form

    srv = Server(tmp_path, factory)
    srv.change(USERS)
    srv.change({"optimizer": "prodigyplus"})
    assert srv.change({"job_name": "kept"})["rev"] == 3
    if not always:
        srv.file.unlink()  # (the state before the PATCH is put back, not the file's: a save may have failed)
    if case == "nor_saved":  # the fresh draft cannot be written either (a folder gone read-only)
        monkeypatch.setattr(draft.Draft, "_save", lambda self, state: "OSError: read-only")
    r = srv.patch(3, {"job_name": "half", "seed": 5})
    assert r.status_code == 500 and r.json()["error"] == "draft"
    body = srv.get()
    if case == "nor_saved":  # the answer says so: a restart can still bring back the older file
        message = r.json()["message"]
        assert "reset to a fresh draft" in message and "could not be saved (OSError: read-only)" in message
        assert "older saved draft" in message
        assert body["rev"] == 4 and json.loads(srv.file.read_text(encoding="utf-8"))["rev"] == 3
    elif always:  # that state cannot be put back either: a fresh draft at a new rev (every page holding rev 3 gets 409
        # and fetches it), saved, so a restart does not bring back the older file
        assert "reset to a fresh draft" in r.json()["message"]
        assert body["rev"] == 4 and body["values"]["job_name"] not in ("kept", "half")
        saved = json.loads(srv.file.read_text(encoding="utf-8"))
        assert saved["rev"] == 4 and saved["form"]["job_name"] == body["values"]["job_name"]
        broken["on"] = False  # (the restarted server's form takes the file)
        srv.restart()
        assert srv.get()["values"] == body["values"]
    else:
        assert "the draft is as it was" in r.json()["message"]
        assert body["rev"] == 3 and body["values"]["job_name"] == "kept" and not srv.file.exists()
        # whose each value is came back with it: the person's keys, and not the one the failed PATCH asked for
        assert all(body["fields"][k]["yours"] for k in [*USERS, "optimizer", "job_name"])
        assert not body["fields"]["seed"]["yours"]
        back = srv.change({"optimizer": "adamw"})  # the values prodigyplus held came back with the state
        assert {k: back["values"][k] for k in USERS} == USERS


def test_the_check_keeps_validates_advice_out_of_the_log(server, caplog, monkeypatch):
    """TrainConfig.validate logs advice for a run's log (Z-Image's timestep sampling ...): the draft checks on every
    request, so its check's records are dropped; the same logger's other records still go out."""
    real = TrainConfig.validate

    def advising(self):
        logging.getLogger("rulztrainer").warning("advice for a run's log")
        return real(self)

    monkeypatch.setattr(TrainConfig, "validate", advising)
    caplog.set_level(logging.INFO, logger="rulztrainer")
    server.get()
    server.change({"seed": 9})
    assert "advice for a run's log" not in caplog.text
    logging.getLogger("rulztrainer").warning("not the draft's check")
    assert "not the draft's check" in caplog.text
    assert not draft._QUIET.threads


def test_notes_follow_the_state_not_the_last_handler(server):
    fresh = server.get()["fields"]["lr_alpha_scale"]
    assert not fresh["enabled"] and fresh["note"]
    assert server.change({"seed": 7})["fields"]["lr_alpha_scale"]["note"] == fresh["note"]
    keel = server.change({"optimizer": "keel5"})["fields"]
    assert not keel["lr_scheduler"]["enabled"] and keel["lr_scheduler"]["note"].startswith("Automagic and Keel")
    sdxl = server.change({"model_preset": "SDXL-Base-1.0"})["fields"]
    assert not sdxl["block_swap"]["enabled"] and sdxl["block_swap"]["note"].startswith("Not available for SDXL")
    server.restart()
    again = server.get()["fields"]
    for key in ("lr_alpha_scale", "lr_scheduler", "block_swap"):
        assert again[key] == sdxl[key], key


# ---------------------------------------------------------------- what PATCH takes


SECRET = re.compile(r"token|secret|passw|pwd|(^|_)pw($|_)|key|auth|cred|api|login|ssh|cookie|bearer|session|private|"
                    r"url|hook", re.I)
# names that match the pattern and are no secret (checked by hand: a path, a number, a LoRA target box)
NOT_SECRET = {"tokenizer_path", "max_token_length", "target_token_refiner"}


def test_no_key_the_draft_serves_or_takes_is_a_secret():
    form = webui.headless_form()
    keys = list(form.w) + list(form.extras)
    taken = draft.taken_keys(form)
    assert set(taken) == set(keys) - set(draft.NOT_TAKEN) and set(draft.NOT_TAKEN) <= set(keys)
    assert draft.NOT_TAKEN == {}  # (stage 2c: the race rows and the Merge LoRAs rows are taken too)
    named = sorted(k for k in keys if SECRET.search(k))
    fields = sorted(f for f in TrainConfig.__dataclass_fields__ if SECRET.search(f))
    assert set(named) | set(fields) <= NOT_SECRET, (
        f"{sorted((set(named) | set(fields)) - NOT_SECRET)} look like secrets: a token, key or password must never be "
        "served or taken by the draft (leave it out of the form, or check it and add it to NOT_SECRET)")
