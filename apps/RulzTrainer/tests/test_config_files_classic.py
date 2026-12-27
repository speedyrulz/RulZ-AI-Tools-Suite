"""The classic Train tab's Load, upload, Save and Download buttons, the Wizard's Save config and the two "add a folder"
buttons, on the real classic page (tests/golden/config_files.py runs it in NiceGUI's user simulation, in a process of
its own; its docstring lists the scenarios). Pinned before their logic moved into module-level functions that the new
UI's routes share (release 2 of phase 3, server stage 3a, rule 1): the texts, the notices, what is written to and kept
on disk. Then the owner's rule of 2026-12-09 (both pages: a Load appends only to a .yaml / .yml file, a Save writes
only one), whose answers before it are in the same recording made on the code before the move. Also stage 3a's A5 (a
classic file written by draft/to-classic, reloaded with the Wizard set up, applies nothing) and from-classic on the
real page's saved state (whose each value is, and a model switch afterwards)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tests" / "golden" / "config_files.py"
NEW_SINCE = "options are new since this config was saved; they are now in the form with their defaults"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("config_files") / "out.json"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, str(SCRIPT), str(out)], cwd=str(ROOT), env=env, timeout=900,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["failures"] == [] and data["errors"] == [] and data["background"] == [], data
    tmp = data["tmp"]
    text = json.dumps(data["scenarios"]).replace(json.dumps(tmp)[1:-1], "<tmp>")
    return json.loads(text)


def one(run, name) -> dict:
    steps = run[name]
    assert len(steps) == 1 and "error" not in steps[0], steps
    return steps[0]


def test_load_appends_the_newer_options_and_names_what_it_ignored(run):
    s = one(run, "load_missing_unknown")
    assert s["status"] == ("Loaded <tmp>\\\\a.yaml. Added 2 newer options to the file with their defaults: "
                           "sample_model_path, sample_model_quant. Ignored options this version no longer has: "
                           "an_option_from_long_ago").replace("\\\\", os.sep)
    assert s["notices"] == [["info", f"2 {NEW_SINCE}"]]
    assert s["appended"] == ("# Options added in a newer RulZ AI Trainer version (defaults; edit as needed):\n"
                             "sample_model_path: ''\nsample_model_quant: auto\n")
    assert "lora_rank" in s["changed"] and "job_name" in s["changed"]


def test_load_names_twelve_options_and_how_many_more(run):
    s = one(run, "load_many_missing")
    assert s["status"].endswith(" and 2 more") and "Added 14 newer options to the file" in s["status"]
    assert s["notices"] == [["info", f"14 {NEW_SINCE}"]]
    assert s["appended"].count("\n") == 15


def test_load_of_the_repos_example_appends_nothing(run):
    s = one(run, "load_example")
    assert s["file_same"] and s["appended"] == ""
    # 381 before 4.81.0's sample_sampler, sample_lcm_noise, sample_lcm_noise_end and sample_downscale; 385 before 4.118.0's
    # keel_lookahead_holdout, keel_lookahead_switch1 / 2 and their lrs; 390 before 4.119.0's four keel_lookahead_stage1 /
    # stage2 _min / _max step limits; 394 before 4.120.0's module_dropout; 395 before 4.122.0's five mgit_ settings;
    # 400 before keel_lookahead_step_up and keel_lookahead_holdout_band; 402 before holdout_percent;
    # 403 before 4.127.0's nvfp4_stabilizer_rank, nvfp4_fused_lora and three high_noise_ settings; 408 before 4.141.0's
    # step_up_holdout; 409 before 4.149.0's own unit for each interval (six new, the example names two, every_unit gone);
    # 416 before 4.159.0 removed Automagic 4's four settings; 413 before 4.158.0's ffn_chunk_rows,
    # audio_preservation_weight and audio_preservation_every; 412 before 4.168.0's keel_history and
    # automagic_depth_rates; 414 before 4.169.0's automagic_taper and automagic_taper_to;
    # 416 before 4.170.0's automagic_momentum; 417 before 5.20.0's cep_gamma; 418 before 5.21.0's signal_correction_noise;
    # 419 before 5.29.0's skip_unreadable_images and sample_sigmas; 421 before 5.30.0's guidance_lora;
    # 422 before 5.32.0's preview_recipe
    assert ". 423 newer options use their defaults: preset, experiment," in s["status"]
    assert s["status"].endswith(" and 411 more")


def test_load_of_a_file_that_cannot_be_written_says_so(run):
    s = one(run, "load_read_only")
    assert s["file_same"]
    assert s["status"].endswith(". 2 newer options use their defaults (sample_model_path, sample_model_quant); "
                                "could not add them to the file: [Errno 13] <path>")
    assert s["notices"] == [["info", f"2 {NEW_SINCE}"]]


@pytest.mark.parametrize("name, start", [
    ("load_missing", "Could not load config: [Errno 2] No such file or directory: "),
    ("load_not_yaml", "Could not load config: while parsing a flow node\nexpected the node content"),
    ("load_form_refuses", "Could not load config: invalid literal for int() with base 10: 'abc'")])
def test_a_load_that_fails_changes_nothing_and_appends_nothing(run, name, start):
    s = one(run, name)
    assert s["status"].startswith(start) and s["changed"] == [] and s["notices"] == [] and s["file_same"]


def test_upload_says_how_many_options_are_new_without_names_and_never_appends(run):
    s = one(run, "upload_ok")
    text = "Loaded mine.yaml. 2 newer options use their defaults. Ignored options this version no longer has: " \
           "an_option_from_long_ago"
    assert s["status"] == text and s["notices"] == [["positive", text]] and "lora_rank" in s["changed"]


@pytest.mark.parametrize("name, text", [
    ("upload_bad", "Could not load torn.yaml: while parsing a flow node\nexpected the node content"),
    ("upload_list", "Could not load list.yaml: list.yaml is not a RulZ AI Trainer config (expected a mapping of "
                    "options)")])
def test_an_upload_that_fails_changes_nothing(run, name, text):
    s = one(run, name)
    assert s["status"].startswith(text) and s["notices"] == [["negative", s["status"]]] and s["changed"] == []


def test_save_writes_a_new_file_and_its_folders(run):
    s = one(run, "save_new")
    assert s["status"] == f"Saved <tmp>{os.sep}out{os.sep}new_dir{os.sep}saved.yaml".replace("\\", "\\")
    assert s["asked"] == [] and s["written"]


def test_save_with_no_path_saves_the_jobs_config(run):
    s = one(run, "save_job_path")
    assert s["status"] == "Saved configs/saved_job.yaml" and s["written"]


@pytest.mark.parametrize("answer", ["no", "yes"])
def test_save_over_a_file_asks_first(run, answer):
    s = one(run, f"save_existing_{answer}")
    assert s["asked"] == [True]
    if answer == "no":
        assert s["status"] == "" and s["file"] == "old"
    else:
        assert s["status"] == f"Saved <tmp>{os.sep}existing.yaml" and s["file"] == "replaced"


def test_save_refuses_the_repos_example(run):
    s = one(run, "save_example")
    assert s["status"] == "configs/example.yaml ships with RulZ AI Trainer; save under another name."
    assert s["asked"] == [] and s["example_same"]


def test_download_names_the_file_by_the_job(run):
    s = one(run, "download")
    assert s["status"] == "Downloaded my_ _job_.yaml" and s["got"] == [[True, "my_ _job_.yaml", "application/x-yaml"]]


def test_the_add_a_folder_buttons_register_the_picked_folder(run):
    train, dataset = one(run, "add_folder_train"), one(run, "add_folder_dataset")
    assert train["notices"] == [] and train["registered"] == ["photos_train"] and train["ticked"] == ["photos_train"]
    assert dataset["notices"] == [] and dataset["registered"] == ["photos_train", "photos_dataset"]
    root = one(run, "add_folder_root")
    assert root["notices"] == [["warning", "That folder holds the datasets folder: pick one dataset inside it "
                                           "instead."]]
    assert root["registered"] == ["photos_train", "photos_dataset"]


def test_a_classic_file_from_the_draft_applies_nothing_on_a_reload(run):
    """A5: the Wizard set up on MOSS-Image; the file draft/to-classic writes (Ideogram 4's path, values that are not
    its Wizard values, no wizard_model_auto); a reload: the draft's values stand, the Wizard notes the family and
    applies nothing."""
    steps = run.get("to_classic")
    if steps is None:
        pytest.skip("written before rulztrainer/app/configfiles.py")
    assert all("error" not in s for s in steps), steps
    set_up, reload = steps[0], steps[-1]
    assert set_up["family"] == "moss_image" and set_up["set_up"] is True and set_up["applies"] == 1
    assert "wizard_model_auto" not in reload["written_keys"]
    assert {"wizard_set_up", "wizard_goal", "advanced"} <= set(reload["written_keys"])
    assert reload["draft_family"] == "ideogram4"
    assert reload["set_up"] is True and reload["applies"] == 0
    assert reload["values"] == reload["draft_values"] and reload["values"] != set_up["values"]
    would = reload["wizard_would"]  # (the premise: the Wizard had values of its own to put in, and did not)
    assert would and any(reload["values"].get(k) != v for k, v in would.items()), would
    assert reload["family"] == "ideogram4" and reload["model_auto_family"] == "ideogram4"
    assert reload["model_auto_applied"] == {}


# ---------------------------------------------------------------- the owner's rule of 2026-12-09 (both pages)

def test_load_of_a_file_that_is_not_yaml_appends_nothing(run):
    """Before the rule the newer options were appended to settings.json (no longer JSON then); now its bytes stay and
    the sentence is the one configs/example.yaml gets."""
    s = one(run, "load_json")
    assert s["file_same"] and s["appended"] == ""
    assert s["status"] == (f"Loaded <tmp>{os.sep}settings.json. 2 newer options use their defaults: "
                           "sample_model_path, sample_model_quant")
    assert s["notices"] == [["info", f"2 {NEW_SINCE}"]] and "lora_rank" in s["changed"]


def test_load_of_an_upper_case_yml_file_appends(run):
    s = one(run, "load_yml_upper")
    assert not s["file_same"] and s["appended"].endswith("sample_model_path: ''\nsample_model_quant: auto\n")
    assert "Added 2 newer options to the file" in s["status"]


def test_save_writes_only_a_yaml_or_yml_file(run):
    txt, upper = one(run, "save_txt"), one(run, "save_upper_ext")
    assert txt["status"] == "Save a config as a .yaml or .yml file." and txt["asked"] == [] and not txt["exists"]
    assert upper["status"] == f"Saved <tmp>{os.sep}X.YAML" and upper["written"]


def test_a_save_that_cannot_be_written_says_so(run):
    train, wizard, bad = one(run, "save_blocked"), one(run, "wizard_save_blocked"), one(run, "save_invalid")
    assert train["status"].startswith(f"Could not save <tmp>{os.sep}blocker{os.sep}saved.yaml: ")
    assert [kind for kind, _ in train["notices"]] == [kind for kind, _ in wizard["notices"]] == ["negative"]
    assert wizard["notices"][0][1].startswith(f"Could not save <tmp>{os.sep}wiz_blocker{os.sep}saved.yaml: ")
    assert bad["status"] == "A setting is invalid: could not convert string to float: 'abc'"


def test_the_wizards_save_config(run):
    new, no, yes = one(run, "wizard_save_new"), one(run, "wizard_save_existing_no"), one(run, "wizard_save_existing_yes")
    assert new["notices"] == [["positive", f"Saved <tmp>{os.sep}wiz{os.sep}saved.yaml"]] and new["written"]
    assert no["asked"] == [True] and no["notices"] == [] and no["file"] == "old"
    assert yes["asked"] == [True] and yes["file"] == "replaced"
    assert yes["notices"] == [["positive", f"Saved <tmp>{os.sep}wiz_existing.yaml"]]
    ex = one(run, "wizard_save_example")
    assert ex["notices"] == [["warning", "configs/example.yaml ships with RulZ AI Trainer; save under another name"]]
    assert ex["asked"] == [] and ex["example_same"]
    txt = one(run, "wizard_save_txt")
    assert txt["notices"] == [["warning", "Save a config as a .yaml or .yml file."]] and not txt["exists"]
    assert txt["asked"] == []


# ---------------------------------------------------------------- from-classic on the real page's saved state

@pytest.fixture(scope="module")
def drafts():
    sys.path.insert(0, str(ROOT))
    import webui
    from rulztrainer.app import configfiles, draft

    def new(gpus):
        return draft.Draft(lambda **kw: webui.headless_form(**kw), None, gpus=lambda: list(gpus))

    def from_classic(rec):
        d = new(rec["gpus"])
        status, _body = d.from_classic_checked(d.id, d.rev, configfiles.classic_to_draft(rec["state"]), "from classic")
        assert status == 200
        return d

    return new, from_classic, webui


SWITCH_TO = ("Ideogram-4", "Krea-2-Raw", "Wan 2.2 TI2V-5B", "SDXL-Base-1.0", "FLUX-2-Klein-9B")


def switched(d, preset: str) -> dict:
    status, body = d.patch({"id": d.id, "rev": d.rev, "set": {"model_preset": preset}})
    assert status == 200 and body["skipped"] == [], body
    return body["values"]


def yours(body: dict) -> set[str]:
    return {k for k, f in body["fields"].items() if f["yours"]}


def assert_app_values(d, body: dict) -> None:
    """No key that is the app's holds a value other than the app's (Draft._reset_value: Alpha's is Rank's)."""
    from rulztrainer.app import draft

    wrong = [k for k, f in body["fields"].items() if not f["yours"] and k not in draft.RUN_AS_KEYS
             and not draft.rows_same(body["values"][k], draft.json_safe(d._reset_value(k)[1]))]
    assert wrong == []


def settled(d) -> bool:
    """One more pass of _by_value's rule from whose each value is as from-classic left it changes nothing (the app's
    values worked out from those origins mark the same keys the owner's), and _by_value run again from nothing ends
    at the same origins in the same number of passes."""
    from rulztrainer.app import draft

    with d._request():
        was, passes = set(d._origins), d.passes
        keys = [k for k in d.keys() if k not in draft.FOLLOWS]
        values = draft.json_safe(d.form.snapshot(d._values))
        app = d.app_values(keys)
        again = {k for k in keys if not draft.rows_same(values.get(k), app.get(k))}
        if not d._alpha_follows():
            again.add("lora_alpha")
        n = d._by_value()
        return again == was and d._origins == was and n == passes


def test_from_classic_of_an_untouched_page(run, drafts):
    """An untouched classic page's state into the draft (F1 of the 3a fixes, B: nothing loaded, so a key is the
    owner's only when it is not the app's value): the whole answer is a fresh draft's but its `base` (and its id,
    rev and Undo), no key the owner's; a model switch afterwards gives exactly what it gives a fresh draft."""
    new, from_classic, _ = drafts
    rec = one(run, "classic_file_untouched")
    assert rec["state"]["base"] is None  # (what tells an untouched page from one after a Load)
    d, fresh = from_classic(rec), new(rec["gpus"])
    body, fb = d.get(), fresh.get()
    assert {k: v for k, v in body.items() if k not in ("id", "rev", "base", "undo")} == \
        {k: v for k, v in fb.items() if k not in ("id", "rev", "base", "undo")}
    assert yours(body) == set() and d.passes == 2 and settled(d)  # (one pass per stage, nothing changed)
    assert_app_values(d, body)
    assert body["base"] == {"source": "classic", "name": ""}
    for preset in SWITCH_TO:
        d, fresh = from_classic(rec), new(rec["gpus"])
        assert switched(d, preset) == switched(fresh, preset), preset


@pytest.mark.parametrize("kind", ["untouched", "loaded", "switched_edits"])
def test_classic_to_draft_to_classic_gives_the_same_file(run, drafts, kind):
    """The real page's saved state into the draft (from-classic's replacement) and back (to-classic's text over the
    same file): the same state except the Wizard's record of its family values, which to-classic never writes."""
    from rulztrainer.app import configfiles

    _new, from_classic, _ = drafts
    rec = one(run, f"classic_file_{kind}")
    d = from_classic(rec)
    back = json.loads(configfiles.classic_text(d.whole_state(), rec["state"]))
    want = {k: v for k, v in rec["state"].items() if k != "wizard_model_auto"}
    assert back == want, sorted(k for k in set(back) | set(want) if back.get(k) != want.get(k))


@pytest.mark.parametrize("kind", ["switched", "switched_edits"])
def test_from_classic_of_a_page_with_a_persons_changes(run, drafts, kind):
    """A classic page with nothing loaded after a person's changes on it (a model switch; the switch and two edits):
    the draft equals a fresh draft with exactly the keys that are not the app's value PATCHed in (so it is a state
    the new page reaches too), those the owner's; every key the app's holds the app's value; whose each value is
    settled (a further pass changes nothing)."""
    new, from_classic, _ = drafts
    rec = one(run, f"classic_file_{kind}")
    assert rec["state"]["base"] is None
    d = from_classic(rec)
    body = d.get()
    mine = yours(body)
    edited = set(rec["edits"])  # (the keys the person changed on the page, tests/golden/config_files.py)
    assert edited and all(rec["state"]["form"][k] == v for k, v in rec["edits"].items())
    assert edited <= mine <= edited | {"lora_alpha"}, mine  # (Alpha: the owner's when the page left it off Rank)
    assert ("lora_alpha" in mine) == (body["values"]["lora_alpha"] != body["values"]["lora_rank"])
    assert_app_values(d, body)
    assert settled(d) and 2 < d.passes <= 16
    fresh = new(rec["gpus"])
    status, fb = fresh.patch({"id": fresh.id, "rev": fresh.rev, "set": {k: rec["state"]["form"][k] for k in mine}})
    assert status == 200 and fb["skipped"] == [] and fb["overridden"] == [], fb
    assert fb["values"] == body["values"] and yours(fb) == mine
    assert {k: v for k, v in fb.items() if k in ("fields", "config", "issues")} == \
        {k: v for k, v in body.items() if k in ("fields", "config", "issues")}


def test_from_classic_of_a_page_with_a_loaded_config(run, drafts):
    """A classic page after a Load (`base` set): the draft holds its values and its loaded config; a model switch
    changes nothing but what a fresh draft's switch changes, the loaded values staying."""
    new, from_classic, webui = drafts
    rec = one(run, "classic_file_loaded")
    d, fresh = from_classic(rec), new(rec["gpus"])
    state = d.whole_state()
    assert state["base"] == json.loads(json.dumps(rec["state"]["base"]))
    assert state["form"] == {k: v for k, v in rec["state"]["form"].items()}
    body = d.get()
    from rulztrainer.app.draft import RUN_AS_KEYS  # (the draft's own keys: never the loaded config's)
    assert all(f["yours"] for k, f in body["fields"].items() if k != "lora_alpha" and k not in RUN_AS_KEYS)
    direct = new(rec["gpus"])  # (D: whose each value is as a direct Load of the same file gives it)
    direct.replace(config=webui.config_from_dict(rec["state"]["base"])[0], source="file", name="for_classic.yaml")
    assert yours(body) == yours(direct.get()) == d.rule_4()
    assert_app_values(d, body)
    loaded = {k for k in body["values"] if body["values"][k] != fresh.get()["values"][k]}
    assert {"job_name", "lora_rank", "optimizer"} <= loaded
    for preset in SWITCH_TO:
        d, fresh = from_classic(rec), new(rec["gpus"])
        # (the loaded file is older than the preview recipe: the fresh draft takes its recipe, not its values)
        status, _ = fresh.patch({"id": fresh.id, "rev": fresh.rev, "set": {"preview_recipe": ""}})
        assert status == 200
        a, b = switched(fresh, preset), switched(d, preset)
        assert {k for k in a if a[k] != b[k]} <= loaded, preset
