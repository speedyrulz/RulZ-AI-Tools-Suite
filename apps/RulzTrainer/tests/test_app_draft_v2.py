"""The settings draft, version 2 (docs/new-ui-contract.md, "Phase 3, release 2"): the draft id, whose value each control
holds (rules 1 to 8, both exceptions of rule 3), PATCH reset, the app's value of a key, version 1 files, the whole-draft
replacement and its Undo, the issues worked out outside the draft's lock, a new training through PATCH, the live topic
`draft`. Through the API on a fresh FastAPI app (test_app_draft.Server) or the Draft class itself."""
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import webui  # noqa: E402
from rulztrainer.app import draft, rules  # noqa: E402
from rulztrainer.config import REMOVED_KEYS, TrainConfig  # noqa: E402
from test_app_draft import Server  # noqa: E402


@pytest.fixture
def server(tmp_path):
    return Server(tmp_path)


def yours(body: dict, key: str) -> bool:
    return body["fields"][key]["yours"]


def owner_keys(body: dict) -> set[str]:
    return {k for k, f in body["fields"].items() if f["yours"]}


# ---------------------------------------------------------------- the id

def test_the_id_holds_over_a_restart_and_a_wrong_one_is_a_stale_draft(server):
    fresh = server.get()
    ident = fresh["id"]
    server.change({"seed": 7})
    server.restart()
    assert server.get()["id"] == ident and server.get()["rev"] == 1
    r = server.patch(1, {"seed": 8}, ident="0" * 16)
    assert r.status_code == 409 and r.json()["error"] == "rev" and r.json()["draft"]["id"] == ident
    assert server.get()["values"]["seed"] == 7.0


def test_a_draft_set_aside_starts_with_a_new_id(tmp_path):
    srv = Server(tmp_path)
    old = srv.get()["id"]
    srv.change({"seed": 7})
    srv.file.write_text("not json", encoding="utf-8")
    srv.restart()
    body = srv.get()
    assert body["rev"] == 0 and body["id"] != old  # (a page holding (old id, 0) gets 409, not a match by chance)
    r = srv.patch(0, {"seed": 9}, ident=old)
    assert r.status_code == 409


# ---------------------------------------------------------------- whose value: rules 1 to 3

def test_a_set_key_is_the_owners_and_one_a_rule_changed_is_the_apps(server, tmp_path):
    body = server.change({"optimizer": "adamw", "seed": 7})
    assert owner_keys(body) == {"optimizer", "seed"}
    body = server.change({"finetune": True})  # its rule moves the optimizer to adafactor: the app's now
    assert body["values"]["optimizer"] == "adafactor" and not yours(body, "optimizer")
    assert yours(body, "finetune") and yours(body, "seed")
    other = Server(tmp_path / "other") if (tmp_path / "other").mkdir() is None else None
    both = other.patch(0, {"optimizer": "adamw", "finetune": True}).json()  # (adamw first, then finetune's rule)
    assert both["overridden"] == ["optimizer"] and not yours(both, "optimizer")  # a set key that ended elsewhere
    assert yours(both, "finetune")


def test_a_skipped_key_keeps_whose_it_was(server):
    body = server.patch(0, {"lr_alpha_scale": True, "seed": "x"}).json()
    assert {s["key"] for s in body["skipped"]} == {"lr_alpha_scale", "seed"} and owner_keys(body) == set()


def test_the_values_prodigyplus_holds_stay_the_owners(server):
    server.change({"learning_rate": 0.0003, "max_grad_norm": 2.0})
    locked = server.change({"optimizer": "prodigyplus"})
    assert locked["values"]["learning_rate"] == 1.0
    assert yours(locked, "learning_rate") and yours(locked, "max_grad_norm") and not yours(locked, "lora_ema")
    back = server.change({"optimizer": "adamw"})
    assert back["values"]["learning_rate"] == 0.0003 and yours(back, "learning_rate") and not yours(back, "lora_ema")


def test_a_value_a_model_rule_gives_back_is_again_whose_it_was(server):
    files = server.change({"model_source": rules.FILE_SOURCE})
    assert yours(files, "model_source")
    ltx = server.change({"model_preset": "LTX-2.5"})  # HF only: the rule takes the source
    assert ltx["values"]["model_source"] == rules.HF_SOURCE and not yours(ltx, "model_source")
    server.restart()  # (what it was is kept over a restart)
    back = server.change({"model_preset": "MOSS-Image-Base"})
    assert back["values"]["model_source"] == rules.FILE_SOURCE and yours(back, "model_source")
    # the app's source, taken and given back: the app's again
    server.reset(["model_source"])
    away = server.change({"model_preset": "LTX-2.5"})
    assert not yours(away, "model_source")
    assert not yours(server.change({"model_preset": "MOSS-Image-Base"}), "model_source")


def test_a_turbo_mode_a_model_rule_gives_back_is_again_whose_it_was(server):
    auto = server.change({"turbo_mode": "auto"})
    assert yours(auto, "turbo_mode")
    off = server.change({"model_preset": "Ideogram-4"})  # starts without turbo: the rule takes it to none
    assert off["values"]["turbo_mode"] == "none" and not yours(off, "turbo_mode")
    back = server.change({"model_preset": "Krea-2-Raw"})
    assert back["values"]["turbo_mode"] == "auto" and yours(back, "turbo_mode")


# ---------------------------------------------------------------- Alpha follows Rank by whose value Alpha is

def test_alpha_follows_rank_until_the_owner_sets_it(server):
    body = server.change({"lora_rank": 32})
    assert body["values"]["lora_alpha"] == 32.0 and not yours(body, "lora_alpha")
    body = server.change({"lora_alpha": 16})
    body = server.change({"lora_rank": 64})
    assert body["values"]["lora_alpha"] == 16.0 and yours(body, "lora_alpha")
    reset = server.reset(["lora_alpha"])  # follows: takes Rank's value in the draft, and is the app's
    assert reset["values"]["lora_alpha"] == 64.0 and not yours(reset, "lora_alpha")
    assert server.change({"lora_rank": 8})["values"]["lora_alpha"] == 8.0


def test_alpha_and_rank_in_one_patch(server):
    body = server.change({"lora_alpha": 16, "lora_rank": 64})  # (Rank first, the page's order; then Alpha)
    assert (body["values"]["lora_rank"], body["values"]["lora_alpha"]) == (64.0, 16.0)


def test_the_identity_preset_keeps_whose_values_were_with_its_snapshot(server):
    """Rule 6: Alpha set by the owner to another value than Rank, preset on, preset off, change Rank: Alpha stays."""
    server.change({"lora_rank": 32, "lora_alpha": 8, "seed": 7})
    on = server.change({"preset_toggle": True})
    assert yours(on, "preset_toggle") and not yours(on, "learning_rate")  # (the recipe's values are the app's)
    off = server.change({"preset_toggle": False})
    assert {"lora_rank", "lora_alpha", "seed", "preset_toggle"} <= owner_keys(off)
    assert not yours(off, "learning_rate")
    after = server.change({"lora_rank": 64})
    assert after["values"]["lora_alpha"] == 8.0


@pytest.mark.parametrize("owner", [True, False])
def test_whose_alpha_is_holds_over_a_restart(server, owner):
    """Rule 7: read before the form is restored. Owner's: Alpha stays when Rank changes after the restart; the app's
    (and different from Rank, as a file can hold): Alpha follows."""
    server.change({"lora_rank": 32, "lora_alpha": 8} if owner else {"lora_rank": 32})
    if not owner:
        saved = json.loads(server.file.read_text(encoding="utf-8"))
        saved["form"]["lora_alpha"] = 8.0  # (the app's, yet not Rank's)
        server.file.write_text(json.dumps(saved), encoding="utf-8")
    seen = []
    real = rules.RulesEngine.follow_rank

    def recording(self, e):
        seen.append(self.alpha_follows_rank())
        return real(self, e)

    rules.RulesEngine.follow_rank = recording
    try:
        server.restart()
        server.get()
    finally:
        rules.RulesEngine.follow_rank = real
    assert seen and seen[-1] is (not owner)  # (while Rank was restored, the record was already read)
    body = server.change({"lora_rank": 64})
    assert body["values"]["lora_alpha"] == (8.0 if owner else 64.0)


# ---------------------------------------------------------------- reset and the app's value

def test_reset_puts_the_apps_value_back(server):
    fresh = server.get()
    server.change({"seed": 7, "job_name": "mine"})
    body = server.reset(["seed"])
    assert body["values"]["seed"] == fresh["values"]["seed"] and not yours(body, "seed") and yours(body, "job_name")
    r = server.patch(body["rev"], {"seed": 1}, reset=["seed"])
    assert r.status_code == 400 and r.json()["keys"] == ["seed"]
    bad = server.patch(body["rev"], {}, reset=["no_such_key"])
    assert bad.status_code == 400 and bad.json()["keys"] == ["no_such_key"]


def test_reset_of_a_greyed_out_or_hidden_key_is_skipped(server):
    body = server.patch(0, {}, reset=["lr_alpha_scale"]).json()
    assert body["skipped"] == [{"key": "lr_alpha_scale", "reason": "greyed out"}]
    server.change({"seed": 7})
    d = server.ui.draft()
    d.hidden = lambda key: key == "seed"  # (stage 2 sets it from rules.VISIBLE)
    body = server.patch(server.get()["rev"], {}, reset=["seed"]).json()
    assert body["skipped"] == [{"key": "seed", "reason": "hidden"}] and body["values"]["seed"] == 7.0


def test_the_apps_value_follows_the_owners_drivers(server):
    """A non-driver key: its value on a fresh form with the owner's model; a driver key: without its own value."""
    d = server.ui.draft()
    fresh = server.get()["values"]
    server.change({"model_preset": "SDXL-Base-1.0", "sample_steps": 3, "lora_rank": 64})
    app = d.app_values(["sample_steps", "model_preset", "lora_rank", "lora_alpha"])
    shadow = webui.headless_form()
    shadow.w["model_preset"].value = "SDXL-Base-1.0"
    shadow.w["lora_rank"].value = 64.0
    shadow.rules.settle()
    assert app["sample_steps"] == shadow.w["sample_steps"].value != 3
    assert app["model_preset"] == fresh["model_preset"] and app["lora_rank"] == fresh["lora_rank"]
    assert app["lora_alpha"] == 64.0  # (Alpha follows the owner's Rank on that form)
    made = []
    real = d.factory
    d.factory = lambda **kw: (made.append(1), real(**kw))[1]
    try:
        assert d.app_values(["sample_steps"]) == {"sample_steps": app["sample_steps"]}  # cached
        assert not made
    finally:
        d.factory = real
    assert server.reset(["sample_steps"])["values"]["sample_steps"] == app["sample_steps"]


def test_every_wired_key_is_a_driver():
    """The driver keys are read from the engine's wiring: every key the control spec wires a rule to is one."""
    form = webui.headless_form()
    wired = {k for _role, keys in rules.load_spec()["wiring"] for k in keys}
    assert wired and wired <= set(draft.driver_keys(form))
    assert {"model_preset", "optimizer", "lora_rank", "preset_toggle", "datasets", "turbo_mode"} <= wired


def test_the_apps_values_never_reach_the_request(tmp_path):
    """The second form replays the owner's model: its handler notifies and raises there, and neither reaches the
    request that asked for the app's value."""
    ran = []

    def factory(**kwargs):
        form = webui.headless_form(**kwargs)
        notify = kwargs.get("notify") or (lambda *a, **k: None)

        def loud(e):
            ran.append(1)
            notify("a notice from the model's handler", type="info")
            raise RuntimeError("the model's handler broke")

        form.w["model_preset"].on_value_change(loud)
        return form

    srv = Server(tmp_path, factory)
    body = srv.change({"model_preset": "SDXL-Base-1.0"})  # (the draft's own form: this request hears both)
    assert any("broke" in e for e in body["errors"])
    assert any(n["message"] == "a notice from the model's handler" for n in body["notices"])
    d = srv.ui.draft()
    before = len(ran)
    with d._request():
        d.app_values(["sample_steps"])
        assert len(ran) > before  # (the second form's handler did run)
        assert d._errors == [] and d._notices == []
    assert any("broke" in e for e in d._shadow_errors) and len(d._shadow_errors) <= 20


# ---------------------------------------------------------------- version 1 files (rule 8)

def v1_body(form: dict, **top) -> dict:
    """A .webui_draft.json as 4.75.1 wrote it (4.74.0 to 4.75.0: without the three model rule flags)."""
    return {"version": 1, "rev": 5, "form": form, "preset_snapshot": None, "prodigyplus_held": {}, **top}


@pytest.mark.parametrize("flags", [True, False], ids=["4.75.1", "4.74.0"])
def test_a_version_1_file_loads_by_rule_8(tmp_path, flags):
    fresh = draft.json_safe(webui.headless_form().snapshot())
    form = {**fresh, "seed": 7.0, "lora_rank": 64.0, "lora_alpha": 64.0, "job_name": "elena"}
    top = {"hf_source_by_family": False, "turbo_none_by_family": False, "explicit_arch": None} if flags else {}
    (tmp_path / ".webui_draft.json").write_text(json.dumps(v1_body(form, **top), indent=1), encoding="utf-8")
    srv = Server(tmp_path)
    body = srv.get()
    assert body["rev"] == 5 and body["values"]["seed"] == 7.0 and body["values"]["job_name"] == "elena"
    # the owner's: every key whose value differs from a fresh form's (wizard_cfg_path follows the job: the app's
    # value, but it differs, so it is the owner's by the rule)
    assert {"seed", "lora_rank", "lora_alpha", "job_name"} <= owner_keys(body)
    assert not yours(body, "learning_rate") and not yours(body, "model_preset")
    saved = json.loads(srv.file.read_text(encoding="utf-8"))  # (written as version 2 at once: the id holds)
    assert saved["version"] == 2 and saved["id"] == body["id"] and saved["rev"] == 5
    assert set(saved["engine"]) >= {"preset_snapshot", "prodigyplus_held"}
    srv.restart()
    assert srv.get()["id"] == body["id"]
    assert srv.change({"lora_rank": 8})["values"]["lora_alpha"] == 64.0  # (Alpha is the owner's by rule 8)


def test_a_real_version_1_file_from_the_old_draft(tmp_path):
    """tests/fixtures/draft_v1_4_75.json was written by the version 1 draft itself (HEAD before release 2's work, made
    with the stage's make_v1_fixture.py): LTX-2.5 picked (the source flag), learning rate 3e-4 and seed 11, the
    Identity preset on, prodigyplus (its locks held), then job name and rank."""
    fixture = ROOT / "tests" / "fixtures" / "draft_v1_4_75.json"
    old = json.loads(fixture.read_text(encoding="utf-8"))
    assert old["version"] == 1 and old["prodigyplus_held"] and old["preset_snapshot"]
    assert all(k in old for k in draft.FAMILY_FLAGS)  # (4.75.1's shape)
    (tmp_path / ".webui_draft.json").write_text(fixture.read_text(encoding="utf-8"), encoding="utf-8")
    srv = Server(tmp_path)
    body = srv.get()
    assert body["rev"] == old["rev"] and body["values"]["optimizer"] == "prodigyplus"
    assert body["values"]["preset_toggle"] is True and body["values"]["learning_rate"] == 1.0
    for key in rules.PRODIGYPLUS_LOCKS:
        assert not body["fields"][key]["enabled"] and body["fields"][key]["note"] == rules.PRODIGYPLUS_NOTE, key
    # (a version 1 file kept no preset status text, and the engine's page state has none: no note until it changes)
    assert "note" not in body["fields"]["preset_toggle"]
    assert {"seed", "job_name", "optimizer", "preset_toggle", "lora_rank", "model_preset"} <= owner_keys(body)
    saved = json.loads(srv.file.read_text(encoding="utf-8"))
    assert saved["version"] == 2 and saved["engine"]["prodigyplus_held"] == old["prodigyplus_held"]
    # (the snapshot is a TrainConfig's to_dict: every value the file held comes back as it was, and a setting added
    # since the fixture was written, such as 4.79.0's transformer_link, comes with its default)
    # (4.158.0 removed Automagic 4's four settings: they are dropped, every other value comes back as it was)
    snap, old_snap = saved["engine"]["preset_snapshot"], old["preset_snapshot"]
    assert set(REMOVED_KEYS) & set(old_snap) and not set(REMOVED_KEYS) & set(snap)
    old_snap = {k: v for k, v in old_snap.items() if k not in REMOVED_KEYS}
    assert {k: snap[k] for k in old_snap} == old_snap
    assert {k: snap[k] for k in set(snap) - set(old_snap)} == {
        k: v for k, v in TrainConfig().to_dict().items() if k not in old_snap}
    assert all(saved["engine"][k] == old[k] for k in draft.FAMILY_FLAGS)
    # the engine's state came with it: prodigyplus gives back what it held
    back = srv.change({"optimizer": "adamw"})
    assert back["values"]["learning_rate"] == old["prodigyplus_held"]["learning_rate"]


def test_a_civitai_token_in_a_model_link_never_reaches_the_draft(tmp_path):
    """4.79.0's model link: a Civitai token= pasted into transformer_link is cut off (modellink.strip_token, in
    Form.snapshot and TrainConfig) before the PATCH answer, a GET, the draft file or the config the draft makes."""
    secret = "abcdef0123456789abcdef0123456789"
    srv = Server(tmp_path)
    srv.change({"model_source": rules.FILE_SOURCE})
    r = srv.patch(srv.get()["rev"], {"transformer_link": f"https://civitai.com/api/download/models/128078?token={secret}"})
    assert r.status_code == 200 and secret not in r.text
    body = srv.get()
    assert body["values"]["transformer_link"] == "https://civitai.com/api/download/models/128078"
    assert secret not in json.dumps(body) and secret not in srv.file.read_text(encoding="utf-8")
    assert srv.ui.draft().config().transformer_link == "https://civitai.com/api/download/models/128078"


def test_a_version_1_file_never_brings_the_neutral_devices(tmp_path):
    """A version 1 draft held the control spec's neutral device values (it could not set them): this machine's stand."""
    fresh = draft.json_safe(webui.headless_form().snapshot())
    (tmp_path / ".webui_draft.json").write_text(json.dumps(v1_body({**fresh, "seed": 3.0})), encoding="utf-8")
    neutral = rules.device_entries(["cpu"], TrainConfig().devices)
    d = draft.Draft(lambda **kw: webui.headless_form(**kw), tmp_path / ".webui_draft.json", log=lambda line: None,
                    gpus=lambda: ["cuda:0", "cuda:2"])  # (a pair no neutral value or default holds)
    body = d.get()
    assert body["values"]["device"] == "cuda:0" != neutral["device"]["value"]
    assert body["values"]["devices"] == "cuda:0,cuda:2" != neutral["devices"]["value"]
    assert body["values"]["text_encoder_device"] == "auto"
    assert [v for v, _ in body["fields"]["text_encoder_device"]["options"]] == ["auto", "cuda:0", "cuda:2", "cpu"]
    assert not any(body["fields"][k]["yours"] for k in rules.DEVICE_KEYS)


# ---------------------------------------------------------------- the whole draft replaced, and Undo

def test_replace_from_a_config_and_undo_bring_back_the_loaded_family(tmp_path):
    """A load with model_arch for a custom path, a second load without, Undo: the first load's family is in force
    again (the engine's page state travels with the whole copy)."""
    d = draft.Draft(lambda **kw: webui.headless_form(**kw), tmp_path / "d.json", log=lambda line: None)
    first = TrainConfig(model_path="me/my-finetune", model_arch="wan22_5b", train_frames=17, sample_frames=17,
                        probe_frames=9, lora_rank=32, lora_alpha=32)
    body = d.replace(config=first, source="file", name="configs/a.yaml", what="Loaded configs/a.yaml")
    assert d.form.rules.effective_family() == "wan22_5b" and body["base"] == {"source": "file",
                                                                              "name": "configs/a.yaml"}
    assert body["rev"] == 1 and body["undo"] == {"what": "Loaded configs/a.yaml", "rev": 0}
    assert body["fields"]["seed"]["yours"] and not body["fields"]["lora_alpha"]["yours"]  # rule 4
    second = d.replace(config=TrainConfig(seed=5, lora_rank=16, lora_alpha=8), source="file", name="configs/b.yaml",
                       what="Loaded configs/b.yaml")
    assert d.form.rules.effective_family() != "wan22_5b" and second["fields"]["lora_alpha"]["yours"]
    back = d.undo()
    assert back["rev"] == 3 and back["undo"] is None and back["base"] == {"source": "file", "name": "configs/a.yaml"}
    assert d.form.rules.effective_family() == "wan22_5b"
    assert back["values"]["train_frames"] == 17.0 and not back["fields"]["lora_alpha"]["yours"]
    assert d.undo() is None
    saved = json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))
    assert saved["rev"] == 3 and saved["base"]["model_arch"] == "wan22_5b" and "undo" not in saved


def test_replace_from_a_state_never_runs_a_persons_tick(tmp_path):
    """A whole replacement sets the datasets as the program does: no new training (the regularisation folder stays)."""
    d = draft.Draft(lambda **kw: webui.headless_form(**kw), None, log=lambda line: None)
    ident = d.id
    d.patch({"id": ident, "rev": 0, "set": {"datasets": [{"path": str(tmp_path / "anna")}]}})
    state = d._state()
    state["form"] = {**state["form"], "datasets": [{"path": str(tmp_path / "bob"), "resolutions": [], "repeats": 1}],
                     "reg_dir": "reg/women"}
    body = d.replace(state=state, origins=["reg_dir"], source="classic", what="Brought from the classic page")
    assert body["values"]["reg_dir"] == "reg/women" and body["notices"] == []
    assert [k for k, f in body["fields"].items() if f["yours"]] == ["reg_dir"]


def test_a_replacement_whose_state_cannot_be_restored_raises_and_keeps_the_draft(tmp_path):
    """_load answers a state it cannot restore with a fresh draft (a new id): replace() must not report that as the
    replacement. It raises, and the draft is as it was, at its own id and rev, with nothing saved and no undo."""
    path = tmp_path / "d.json"
    d = draft.Draft(lambda **kw: webui.headless_form(**kw), path, log=lambda line: None)
    ident = d.id
    status, body = d.patch({"id": ident, "rev": 0, "set": {"seed": 7, "job_name": "mine"}})
    assert status == 200 and body["rev"] == 1
    saved = path.read_text(encoding="utf-8")
    real = d._restore

    def restore(form, data):
        if data["form"].get("job_name") == "cannot":
            raise RuntimeError("a state this version cannot take")
        real(form, data)

    d._restore = restore
    state = d._state()
    state["form"] = {**state["form"], "job_name": "cannot"}
    with pytest.raises(ValueError):
        d.replace(state=state, source="classic", what="Brought from the classic page")
    after = d.get()
    assert (after["id"], after["rev"]) == (ident, 1) and after["undo"] is None
    assert after["values"]["seed"] == 7 and after["values"]["job_name"] == "mine"
    assert after["fields"]["seed"]["yours"] and not after["fields"]["lora_rank"]["yours"]
    assert path.read_text(encoding="utf-8") == saved


def test_a_failed_patch_puts_back_the_loaded_family_and_whose_values(tmp_path):
    """The roll-back after a change that raises is the whole copy: the engine's state (a load's model_arch) and whose
    each value is come back with the values."""
    d = draft.Draft(lambda **kw: webui.headless_form(**kw), None, log=lambda line: None)
    d.replace(config=TrainConfig(model_path="me/my-finetune", model_arch="wan22_5b", train_frames=17,
                                 sample_frames=17, probe_frames=9), source="file", name="a.yaml")
    status, body = d.patch({"id": d.id, "rev": d.rev, "reset": ["seed"]})
    assert status == 200 and not body["fields"]["seed"]["yours"]
    before = d.get()
    real = d._apply

    def apply(ctl, value):
        if value == "boom":
            raise RuntimeError("broken")
        real(ctl, value)

    d._apply = apply
    status, out = d.patch({"id": d.id, "rev": d.rev, "set": {"model_preset": "MOSS-Image-Base", "job_name": "boom"}})
    assert status == 500 and "as it was" in out["message"]
    after = d.get()
    assert d.form.rules.explicit_arch == ("wan22_5b", rules.CUSTOM, "me/my-finetune")
    assert d.form.rules.effective_family() == "wan22_5b"
    assert after["rev"] == before["rev"] and after["values"] == before["values"]
    assert {k: f["yours"] for k, f in after["fields"].items()} == {k: f["yours"] for k, f in before["fields"].items()}


import record_model_rules as rec  # noqa: E402
from test_app_draft import GOLDEN, normalized  # noqa: E402

LOADING = [name for name, steps in rec.SCENARIOS
           if any(a[0] == "load" for a in steps) and all(a[0] in ("set", "extra", "reload", "load") for a in steps)]


@pytest.mark.parametrize("name", LOADING)
def test_golden_scenarios_with_a_load_through_replace(tmp_path, name):
    """The classic page's loads (the recorder's: form.from_config of the config) as the draft's whole replacement, the
    rest as PATCH, a reload as a restart: the golden's config and notices at every step. Among them
    explicit_arch_identity: the Identity preset's snapshot after a loaded model_arch (since stage 2b B2 the classic page
    keeps the model_arch through it; the draft keeps the classic's result, whose values included)."""
    assert "explicit_arch_identity" in LOADING
    srv = Server(tmp_path)
    fresh = srv.get()
    fresh_cfg = fresh["config"]
    problems = []
    for i, (action, want) in enumerate(zip(dict(rec.SCENARIOS)[name], GOLDEN["scenarios"][name]), 1):
        where = f"{name} step {i} ({want['step']})"
        if action[0] == "reload":
            srv.restart()
            body = srv.get()
        elif action[0] == "load":
            d = srv.ui.draft()
            body = d.replace(config=TrainConfig(**{"device": d.form.w["device"].value, **action[1]}), source="file",
                             name="x.yaml", what="Loaded x.yaml")
        else:
            body = srv.change({action[1]: action[2]})
        cfg = {k: v for k, v in (body["config"] or {}).items() if k not in rec.EXCLUDED and v != fresh_cfg.get(k)}
        for key, now in (("cfg", cfg), ("notices", normalized(body["notices"])), ("errors", body["errors"])):
            if now != want.get(key, [] if key in ("notices", "errors") else {}):
                problems.append(f"{where} {key}: golden {want.get(key)}, draft {now}")
    assert not problems, "\n".join(problems[:20])


# ---------------------------------------------------------------- a new training through PATCH

def test_a_patch_that_picks_another_dataset_is_a_new_training(server, tmp_path):
    anna, bob = str(tmp_path / "anna"), str(tmp_path / "bob")
    server.change({"datasets": [{"path": anna}]})  # (the first pick: nothing to compare with)
    body = server.change({"reg_dir": "reg/women", "isolation": True, "face_refs": f"{anna}/a.png\n{bob}/b.png"})
    assert body["notices"] == []
    same = server.change({"datasets": [{"path": anna}], "seed": 3})  # (the same list: no tick)
    assert same["values"]["reg_dir"] == "reg/women"
    beside = server.change({"datasets": [{"path": anna}, {"path": bob}]})  # beside a picked one: not one
    assert beside["values"]["reg_dir"] == "reg/women"
    server.change({"datasets": [{"path": anna}]})
    new = server.change({"datasets": [{"path": str(tmp_path / "carl")}]})  # anna away, carl in: a new training
    assert new["values"]["reg_dir"] == "" and new["values"]["isolation"] is False
    assert new["values"]["face_refs"] == "" and not yours(new, "reg_dir") and not yours(new, "isolation")
    assert [n["message"] for n in new["notices"]] == [rules.new_training_note(
        ["the regularisation folder", "Isolation", "the face references"])]


def test_a_reset_of_the_datasets_is_no_new_training(server, tmp_path):
    """A reset sets the app's list as the program does: even one that ticks a row after another dataset was picked
    (an app's value with a dataset in it, stood in for here) clears nothing."""
    anna, bob = str(tmp_path / "anna"), str(tmp_path / "bob")
    server.change({"datasets": [{"path": anna}]})
    server.change({"datasets": [], "reg_dir": "reg/women"})
    d = server.ui.draft()
    d.app_values = lambda keys: {k: [{"path": bob}] for k in keys}
    body = server.reset(["datasets"])
    assert [r["path"] for r in body["values"]["datasets"]] == [bob]
    assert body["values"]["reg_dir"] == "reg/women" and body["notices"] == []
    assert not yours(body, "datasets")


# ---------------------------------------------------------------- the issues outside the lock

def test_the_issues_are_worked_out_after_the_lock_is_released(server, monkeypatch):
    """A check that blocks (a slow or missing drive) holds up its own request only: a second request gets through."""
    server.get()
    gate, entered, calls = threading.Event(), threading.Event(), []
    real = TrainConfig.validate

    def slow(self):
        calls.append(1)
        if len(calls) == 1:
            entered.set()
            assert gate.wait(30)
        return real(self)

    monkeypatch.setattr(TrainConfig, "validate", slow)
    first = {}
    t = threading.Thread(target=lambda: first.update(body=server.ui.draft().get()))
    t.start()
    try:
        assert entered.wait(30)
        r = server.patch(0, {"seed": 7})  # (while the first request's check still blocks)
        assert r.status_code == 200 and r.json()["rev"] == 1
    finally:
        gate.set()
        t.join(30)
    assert first["body"]["rev"] == 0 and first["body"]["issues"]


# ---------------------------------------------------------------- notes (the classic page's own texts)

def test_the_prodigyplus_sweep_split_and_preset_notes(server):
    fresh = server.get()["fields"]
    assert fresh["sweep_split"]["note"] == rules.SWEEP_SPLIT_NOTE and not fresh["sweep_split"]["enabled"]
    assert all("note" not in fresh[k] for k in rules.PRODIGYPLUS_LOCKS) and "note" not in fresh["preset_toggle"]
    locked = server.change({"optimizer": "prodigyplus"})["fields"]
    for key in rules.PRODIGYPLUS_LOCKS:
        assert locked[key]["note"] == rules.PRODIGYPLUS_NOTE and not locked[key]["enabled"], key
    assert "note" not in server.change({"optimizer": "adamw"})["fields"]["learning_rate"]
    assert "note" not in server.change({"sweep_async": True})["fields"]["sweep_split"]
    on = server.change({"preset_toggle": True})["fields"]["preset_toggle"]
    assert on["note"] == rules.IDENTITY_NOTE.format(n=len(rules.PRESETS["identity"]))
    server.restart()  # (saved with the draft now)
    assert server.get()["fields"]["preset_toggle"]["note"] == on["note"]
    assert server.change({"preset_toggle": False})["fields"]["preset_toggle"]["note"] == "Previous settings restored."


def test_the_classic_page_reads_the_same_texts():
    assert webui.PRODIGYPLUS_NOTE is rules.PRODIGYPLUS_NOTE
    src = (ROOT / "webui.py").read_text(encoding="utf-8")
    assert "hint(PRODIGYPLUS_NOTE)" in src and "{form_rules.SWEEP_SPLIT_NOTE}" in src
    assert src.count('PRODIGYPLUS_NOTE = (') == 0  # (the text lives in rules.py only)


# ---------------------------------------------------------------- the live topic

def test_the_live_topic_draft_sends_id_and_rev(server):
    ui = server.ui
    assert ui.cache.compute["draft"]() == {"id": None, "rev": None}  # (no draft made yet: nothing read from disk)
    body = server.get()
    assert ui.cache.compute["draft"]() == {"id": body["id"], "rev": 0}
    server.change({"seed": 7})
    assert ui.cache.compute["draft"]() == {"id": body["id"], "rev": 1}
    d = ui.draft()
    with d.lock:  # (read without the draft's lock: a request holding it never holds up the topic)
        done = []
        t = threading.Thread(target=lambda: done.append(ui.cache.compute["draft"]()))
        t.start()
        t.join(5)
        assert done == [{"id": body["id"], "rev": 1}]
    from rulztrainer.app import live
    assert "draft" in live.GLOBAL_TOPICS and live.Timing().every("draft") == 1.0


# ---------------------------------------------------------------- the block boxes' count (parity release, slice J)

def test_the_blocks_field_carries_the_models_block_count(server):
    """fields.lora_blocks.blocks is the classic page's n_blocks: it follows the preset and a custom path's name."""
    body = server.get()
    assert body["fields"]["lora_blocks"]["blocks"] == rules.N_BLOCKS["moss_image"] == 42  # (the default model)
    assert "blocks" not in body["fields"]["lora_rank"]  # (that field alone carries it)
    ltx = server.change({"model_preset": "LTX-2.5"})
    assert ltx["fields"]["lora_blocks"]["blocks"] == rules.N_BLOCKS["ltx25"] == 48
    custom = server.change({"model_preset": rules.CUSTOM, "model_path": "someone/Anima-Base"})
    assert custom["fields"]["lora_blocks"]["blocks"] == rules.N_BLOCKS["anima"] == 28
    big = server.change({"model_path": "someone/Anima-2.9B-Base"})  # (the community's 40-block expansion, by its name)
    assert big["fields"]["lora_blocks"]["blocks"] == 40


def test_the_blocks_field_is_left_out_when_the_count_cannot_be_told(server, monkeypatch):
    def boom(self):
        raise RuntimeError("no model yet")

    monkeypatch.setattr(rules.RulesEngine, "n_blocks", boom)
    body = server.get()
    assert "lora_blocks" in body["fields"] and "blocks" not in body["fields"]["lora_blocks"]


# ---------------------------------------------------------------- 4.149.0: one steps-or-epochs choice per interval

UNITS = ("save_every_unit", "save_state_every_unit", "sample_every_unit", "probe_every_unit")


def test_a_saved_draft_with_the_one_every_unit_gives_each_interval_its_unit(server):
    """A draft saved before 4.149.0 held one every_unit control (the owner's when they set it): after the update each
    interval counts in that unit, and each unit is the owner's; the training maps' own unit is new (steps)."""
    server.change({"seed": 7})
    saved = json.loads(server.file.read_text(encoding="utf-8"))
    for k in UNITS + ("training_maps_every_unit",):
        saved["form"].pop(k, None)
    saved["form"]["every_unit"] = "epochs"
    saved["origins"] = [k for k in saved["origins"] if k not in UNITS] + ["every_unit"]
    server.file.write_text(json.dumps(saved), encoding="utf-8")
    server.restart()
    body = server.get()
    assert "every_unit" not in body["values"]
    assert all(body["values"][k] == "epochs" and yours(body, k) for k in UNITS)
    assert body["values"]["training_maps_every_unit"] == "steps" and not yours(body, "training_maps_every_unit")
    assert yours(body, "seed")


def test_the_carry_over_helpers_leave_a_new_draft_as_it_is():
    new = {"save_every_unit": "steps", "probe_every_unit": "epochs"}
    assert draft.upgrade_controls(new) == new
    assert draft.upgrade_controls({"every_unit": "epochs", "probe_every_unit": "steps"}) == {
        "save_every_unit": "epochs", "save_state_every_unit": "epochs", "sample_every_unit": "epochs",
        "probe_every_unit": "steps"}  # (a unit the values hold already wins)
    assert draft.upgrade_origins(["seed"]) == ["seed"] and draft.upgrade_origins(None) is None
    assert draft.upgrade_origins(["every_unit", "seed", "probe_every_unit"]) == [
        "seed", "probe_every_unit", "save_every_unit", "save_state_every_unit", "sample_every_unit"]
