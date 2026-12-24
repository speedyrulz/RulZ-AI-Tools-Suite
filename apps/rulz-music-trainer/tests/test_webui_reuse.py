"""Reuse settings: a run's settings back onto the Train form (runconfig.form_from_config), the form kept between
starts and the presets (webui/formstore.py), and their places on the Train and Monitor pages."""
import asyncio
import dataclasses
import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import yaml

from rulzmusic.runsettings import RunConfig
from rulzmusic.webui import dataset_page, fleet_page, formstore, license_dialog, settings, state
from rulzmusic.webui import runconfig as rc

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "scripts" / "vast"))  # fleet_page.plan_for_queue loads music_plan from there


@pytest.fixture
def env(tmp_path, monkeypatch, caplog):
    app = tmp_path / "app"
    app.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app))
    settings.take_warning()
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "song.wav").write_bytes(b"not read")
    caplog.set_level(logging.ERROR)
    yield {"app": app, "ds": ds, "out": app / "output", "state": state.reset()}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


def make_form(env, **over):
    return {**rc.form_defaults(str(env["out"]), str(env["ds"])), "name": "my-run", **over}


def write_run(env, name, cfg, file="run_config.json"):
    """A run folder as it lies after training: run_config.json holds every RunConfig field, config.yaml what was sent."""
    run = env["out"] / name
    run.mkdir(parents=True)
    if file == "run_config.json":
        (run / file).write_text(json.dumps(dataclasses.asdict(RunConfig.from_dict(cfg))), encoding="utf-8")
    else:
        (run / file).write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run / "status.json").write_text(json.dumps({"state": "done", "step": 10, "steps": 10, "updated": 2.0}),
                                     encoding="utf-8")
    return run


PROMPTS = [{"name": "one", "caption": "a song", "lyrics": "[Verse]\nla"}]
ROUND_TRIPS = {
    "ace": {},
    "ace-lokr-dora-int8": {"variant": "xl-base", "adapter": "lokr", "dora": True, "lokr_factor": 16,
                           "base_precision": "int8", "section_crops": True, "ema_decay": 0.98, "loudness_lufs": -14.0,
                           "audio_source": "instrumental", "prompts": PROMPTS, "probes_seeds": 6, "seed": 5,
                           "probes_scores": ["clap"], "probes_device": "cpu", "lr_scheduler": "linear"},
    "ace-no-probes": {"probes_enabled": False, "samples_at_start": False, "samples_every": 0},
    "ace-finetune": {"ft_enabled": True, "lr": 1e-5, "ft_window_gb": 4.0, "ft_extract_ranks": "32, 64",
                     "ft_save_delta": False, "ft_optimizer": "adamw", "ft_anchor": 0.0},
    "sa3": {"family": "stableaudio3", "variant": "medium-base", "adapter": "dora-rows", "rank": 16,
            "max_seconds": 380.4, "loudness_lufs": -16.0},
    "yue2": {"family": "yue2", "variant": "3b", **rc.YUE2_DEFAULTS, "license_accepted": True,
             "gradient_checkpointing": False},
    "heartmula": {"family": "heartmula", "variant": "3b", **rc.HEARTMULA_DEFAULTS},
}


@pytest.mark.parametrize("file", ["run_config.json", "config.yaml"])
@pytest.mark.parametrize("over", list(ROUND_TRIPS.values()), ids=list(ROUND_TRIPS))
def test_a_runs_settings_come_back_exactly(env, over, file):
    cfg = rc.to_config(make_form(env, **over))
    run = write_run(env, "my-run", cfg, file)
    page = rc.form_defaults(str(env["out"]), "elsewhere")
    values, note = formstore.read_run(run, page)
    assert note["lines"] == []
    assert page == rc.form_defaults(str(env["out"]), "elsewhere")  # reading changes nothing
    assert values["name"] == "my-run-2" and values["dataset"] == str(env["ds"])
    assert values["output_root"] == str(env["out"])
    again = rc.to_config({**values, "name": "my-run", "license_accepted": over.get("license_accepted")})
    assert again == cfg


def test_what_cannot_be_carried_over_is_said(env, tmp_path):
    cfg = rc.to_config(make_form(env, probes_held_out=["song.wav"]))
    cfg["model"].update(targets=["q_proj"], tag_position="append", dit_dir="D:/model", hf_cache_dir="D:/hf")
    cfg["train"].update(max_grad_norm=0.5, timestep_mode="uniform")
    cfg.update(cache_dir="D:/cache", remote_render="off", rights={"source": "own", "note": ""},
               resume_from="D:/old/checkpoints/checkpoint-000010", dataset="datasets/gone",
               output_dir=str(tmp_path / "somewhere-else" / "old"))
    run = write_run(env, "old", cfg)
    page = make_form(env, dataset="mine", race_values="4, 8", race_setting="lr")
    values, note = formstore.read_run(run, page)
    text = "\n".join(note["lines"])
    assert note["lines"][0].startswith("The dataset folder datasets/gone is not on this computer")
    for part in ("Continue on the Monitor", "held-out", "rights statement", "model.targets", "model.tag_position",
                 "model.dit_dir", "model.hf_cache_dir", "train.max_grad_norm was 0.5 in the run. From this form it is "
                 "1.0.", "cache_dir", "remote_render", "Timestep mode uniform"):
        assert part in text, part
    assert values["dataset"] == "mine" and values["output_root"] == str(env["out"]) and values["name"] == "old-2"
    assert values["probes_held_out"] is None and values["race_values"] == "" and values["timestep_mode"] == "uniform"
    assert "resume_from" not in values and "rights" not in values


def test_a_fine_tunes_delta_and_no_licence_are_loaded(env):
    cfg = rc.to_config(make_form(env, ft_enabled=True, ft_resume="D:/old/finetune-delta.safetensors", lr=1e-5))
    values, note = formstore.read_run(write_run(env, "ft", cfg), make_form(env))
    assert values["ft_enabled"] is True and values["ft_resume"] == ""
    assert any("delta" in line for line in note["lines"])

    cfg = rc.to_config(make_form(env, **ROUND_TRIPS["yue2"]))
    values, _ = formstore.read_run(write_run(env, "yue", cfg), make_form(env))
    assert "license_accepted" not in values
    page = make_form(env, license_accepted=True)  # an acceptance on another family is not YuE2's
    formstore.use_run(page, formstore.read_run(env["out"] / "yue", page))
    assert "license_accepted" not in page
    errors, _ = rc.validate(page)
    assert errors == [rc.YUE2_LICENSE_NEEDED]
    page["license_accepted"] = True  # accepted on this page: loading another YuE2 run keeps it
    formstore.use_run(page, formstore.read_run(env["out"] / "yue", page))
    assert page["license_accepted"] is True


def test_settings_a_run_left_out_are_the_trainers_not_the_forms(env):
    run = write_run(env, "hand", {"family": "acestep15", "dataset": str(env["ds"]), "output_dir": "output/hand"},
                    "config.yaml")
    values, note = formstore.read_run(run, make_form(env))
    assert (values["steps"], values["lr_scheduler"], values["gradient_checkpointing"]) == (1000, "constant", False)
    assert values["probes_enabled"] is False
    assert note["lines"] == ["The run had no samples section. This form adds one."]


def test_a_run_whose_settings_cannot_be_read_is_refused(env):
    run = env["out"] / "broken"
    run.mkdir(parents=True)
    (run / "run_config.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="broken cannot be read"):
        formstore.read_run(run, make_form(env))


def test_the_form_is_there_again_after_a_restart(env):
    st = env["state"]
    st.form.update(name="kept", dataset=str(env["ds"]), output_root=str(env["app"] / "mine"), steps=450.0, rank=None,
                   loudness_lufs=-12.5, prompts=PROMPTS, family="stableaudio3", variant="medium-base",
                   race_values="4, 8", ft_resume="D:/delta.safetensors", probes_held_out=["song.wav"],
                   license_accepted=True)
    st.remember_form()
    form = state.reset().form
    assert (form["name"], form["dataset"], form["steps"], form["rank"]) == ("kept", str(env["ds"]), 450, None)
    assert form["loudness_lufs"] == -12.5 and form["prompts"] == PROMPTS and form["variant"] == "medium-base"
    assert form["output_root"] == str(env["app"] / "mine")
    assert form["race_values"] == "" and form["ft_resume"] == "" and form["probes_held_out"] is None
    assert "license_accepted" not in form


def test_a_newer_output_folder_and_a_missing_dataset_win_over_what_was_remembered(env):
    st = env["state"]
    st.form.update(dataset=str(env["app"] / "gone"), output_root=str(env["app"] / "mine"))
    st.remember_form()
    settings.update(output_dir=str(env["app"] / "new-out"), dataset_dir=str(env["ds"]))
    form = state.reset().form
    assert form["output_root"] == str(env["app"] / "new-out") and form["dataset"] == str(env["ds"])


def test_a_saved_value_no_field_offers_falls_back(env):
    formstore.write_form({"values": {"family": "stableaudio3", "variant": "gone", "adapter": "lokr",
                                     "lr_scheduler": "new", "steps": "many", "rank": 4, "unknown": 1},
                          "default_output": str(env["out"])})
    form = state.reset().form
    assert (form["variant"], form["adapter"]) == ("small-music-base", "lora")
    assert (form["lr_scheduler"], form["steps"], form["rank"]) == ("cosine", 300, 4)
    assert "unknown" not in form


def test_a_damaged_file_is_kept_and_said(env):
    for name in (formstore.FORM_FILE, formstore.PRESETS_FILE):
        (env["app"] / name).write_text("{half", encoding="utf-8")
    st = state.reset()
    assert st.form == rc.form_defaults(str(env["out"]), "")
    assert formstore.presets() == {}
    assert len(list(env["app"].glob("*.corrupt-*"))) == 2
    assert "damaged" in settings.take_warning()


def test_a_form_that_cannot_be_read_is_not_written_over(env):
    (env["app"] / formstore.FORM_FILE).mkdir()  # reading it is an OSError
    st = state.reset()
    assert st.keep_form is False
    st.remember_form()
    assert (env["app"] / formstore.FORM_FILE).is_dir()
    settings.take_warning()


def test_presets_keep_the_name_dataset_and_output_folder(env):
    saved = make_form(env, name="a", steps=999, loudness_lufs=-10.0, race_values="1, 2", license_accepted=True,
                      ft_resume="x")
    formstore.save_preset("loud", saved)
    stored = formstore.presets()["loud"]
    assert not set(stored) & {"name", "dataset", "output_root", "race_values", "ft_resume", "license_accepted"}
    page = make_form(env, name="b", dataset="other", output_root="out2", race_values="3, 4")
    note = formstore.load_preset(page, "loud")
    assert (page["name"], page["dataset"], page["output_root"], page["steps"]) == ("b", "other", "out2", 999)
    assert page["loudness_lufs"] == -10.0 and page["race_values"] == "" and "license_accepted" not in page
    assert note["lines"] == [] and "loud" in note["title"]
    formstore.delete_preset("loud")
    with pytest.raises(ValueError, match="not there"):
        formstore.load_preset(page, "loud")


def test_a_yue2_form_without_the_acceptance_is_not_queued_sent_or_encoded(env):
    """The Fleet tab's Add a run and the Dataset page's Encode build the config without `validate`."""
    form = make_form(env, **{**ROUND_TRIPS["yue2"], "license_accepted": False})
    planned = fleet_page.plan_for_queue(rc.to_config(form), APP)
    assert "YuE2's non-commercial licence" in planned["refused"]
    with pytest.raises(ValueError, match="YuE2's non-commercial licence"):
        dataset_page.encode_config_text(form, str(env["ds"]), str(env["app"] / "enc"))
    form["license_accepted"] = True
    assert fleet_page.plan_for_queue(rc.to_config(form), APP)["refused"] == ""
    assert "yue2" in dataset_page.encode_config_text(form, str(env["ds"]), str(env["app"] / "enc"))


def test_accepting_stable_audio_does_not_accept_yue2(env):
    st = env["state"]
    st.form["family"] = "yue2"
    license_dialog.accept_sa3_license(st)
    assert "license_accepted" not in st.form


# ---------------------------------------------------------------------------------------------------------- the pages

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_interaction import UserInteraction  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=Path(__file__).with_name("webui_sim_main.py")) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):  # NiceGUI 3.18 leaves it unset in the simulation
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.05)
    return False


@pytest.fixture
def anyio_backend():
    return "asyncio"


def one(user, marker):
    return next(iter(user.find(marker=marker).elements))


@pytest.mark.anyio
async def test_train_page_loads_a_run_only_when_asked_and_says_what_it_did(env):
    cfg = rc.to_config(make_form(env, steps=777, rank=4))
    cfg["train"]["max_grad_norm"] = 0.5
    run = write_run(env, "past", cfg)
    st = env["state"]
    st.form.update(dataset=str(env["ds"]), steps=123)
    async with simulate() as user:
        await user.open("/train")
        picker = one(user, "settings-from")
        assert await wait_until(lambda: f"run:{run}" in picker.options)
        assert not one(user, "load-settings").enabled
        picker.set_value(f"run:{run}")
        assert st.form["steps"] == 123  # choosing loads nothing
        user.find(marker="load-settings").click()
        await user.should_see("Loaded the settings of past", retries=30)
        await user.should_see("train.max_grad_norm was 0.5")
        assert (st.form["steps"], st.form["rank"], st.form["name"]) == (777, 4, "past-2")
        code = next(iter(user.find(kind=ui.code).elements))
        assert yaml.safe_load(code._props["content"])["train"]["steps"] == 777
    assert state.reset().form["steps"] == 777  # and it is what a restart shows


@pytest.mark.anyio
async def test_train_page_saves_loads_and_deletes_a_preset(env):
    st = env["state"]
    st.form.update(dataset=str(env["ds"]), steps=555)
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="save-preset").click()
        await user.should_see("Preset name")
        one(user, "preset-name").set_value("mine")
        user.find(marker="preset-save").click()
        picker = one(user, "settings-from")
        assert await wait_until(lambda: picker.value == "preset:mine")
        st.form["steps"] = 100
        user.find(marker="load-settings").click()
        await user.should_see("Loaded the preset mine", retries=30)
        assert st.form["steps"] == 555
        picker = one(user, "settings-from")
        assert await wait_until(lambda: "preset:mine" in picker.options)
        picker.set_value("preset:mine")
        user.find(marker="delete-preset").click()
        await user.should_see("Delete the preset?")
        found = user.find(kind=ui.button, content="Delete").elements
        ok = next(b for b in found if b.text == "Delete")  # "Delete preset" matches the text too
        UserInteraction(user, {ok}, "Delete").click()
        assert await wait_until(lambda: formstore.presets() == {})


@pytest.mark.anyio
async def test_monitor_uses_a_runs_settings_and_the_licence_still_applies(env):
    cfg = rc.to_config(make_form(env, **ROUND_TRIPS["sa3"]))
    write_run(env, "sa3-past", cfg)
    st = env["state"]
    st.settings.sa3_license_accepted = False
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see(marker="use-settings", retries=50)
        user.find(marker="use-settings").click()
        await user.should_see("Loaded the settings of sa3-past", retries=30)
        assert st.form["family"] == "stableaudio3" and "license_accepted" not in st.form
        await user.should_see(rc.SA3_LICENSE_NEEDED)
        assert not next(iter(user.find(kind=ui.button, content="Start training").elements)).enabled
        user.find(marker="license-gate-accept").click()
        await user.should_see("Stable Audio 3 licence summary", retries=30)
        user.find(marker="sa3-license-accept").click()
        start = next(iter(user.find(kind=ui.button, content="Start training").elements))
        assert await wait_until(lambda: start.enabled)


@pytest.mark.anyio
async def test_a_remembered_yue2_form_asks_again(env):
    st = env["state"]
    st.form.update(dataset=str(env["ds"]), **ROUND_TRIPS["yue2"])
    st.remember_form()
    st = state.reset()
    async with simulate() as user:
        await user.open("/train")
        await user.should_see(rc.YUE2_LICENSE_NEEDED)
        user.find(marker="license-gate-accept").click()
        await user.should_see("YuE2 is non-commercial", retries=30)
        user.find(marker="yue2-accept").click()
        start = next(iter(user.find(kind=ui.button, content="Start training").elements))
        assert await wait_until(lambda: start.enabled)
        assert st.form["license_accepted"] is True


@pytest.mark.anyio
async def test_declining_stable_audio_does_not_accept_yue2_and_a_family_resets_the_timesteps(env):
    st = env["state"]
    st.settings.sa3_license_accepted = False
    st.form.update(dataset=str(env["ds"]), **{**ROUND_TRIPS["yue2"], "license_accepted": False},
                   timestep_mode="uniform")
    async with simulate() as user:
        await user.open("/train")
        toggle = one(user, "family")
        toggle.set_value("stableaudio3")
        await user.should_see("Stable Audio 3 licence summary", retries=30)
        user.find(marker="sa3-license-cancel").click()
        assert await wait_until(lambda: toggle.value == "yue2")
        assert st.form["license_accepted"] is False and st.form["timestep_mode"] == "uniform"
        await user.should_see(rc.YUE2_LICENSE_NEEDED)
        toggle.set_value("heartmula")
        assert await wait_until(lambda: st.form["family"] == "heartmula")
        assert st.form["timestep_mode"] == "reference"


@pytest.mark.anyio
async def test_a_timestep_mode_without_a_field_is_shown_and_can_be_set_back(env):
    st = env["state"]
    st.form.update(dataset=str(env["ds"]), variant="xl-base", rank=4, timestep_mode="uniform")
    st.remember_form()
    st = state.reset()  # after a restart there is no note: the line in the Model card still says it
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Timestep mode uniform")
        user.find(marker="timestep-default").click()
        await user.should_not_see("Timestep mode uniform")
        assert (st.form["timestep_mode"], st.form["variant"], st.form["rank"]) == ("reference", "xl-base", 4)
