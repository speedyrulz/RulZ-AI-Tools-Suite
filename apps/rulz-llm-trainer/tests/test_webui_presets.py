"""Reusing settings: an earlier run's config, the saved form, named presets, and no setting forgotten on the way."""
import dataclasses
import json

import pytest
import yaml

from rulzllm import config as rcfg
from rulzllm.webui import presets, runconfig, settings, state


@pytest.fixture
def app_folder(tmp_path, monkeypatch):
    folder = tmp_path / "app"
    folder.mkdir()
    monkeypatch.setenv("RULZLLM_APP_DIR", str(folder))
    return folder


def filled(**over):
    form = runconfig.form_defaults("out")
    form.update(name="my-run", model_path="Qwen/Qwen3-8B", sources=[{"path": "train.jsonl", "kind": "re"}])
    form.update(over)
    return form


# ------------------------------------------------------------------------------------------------------------------
# Every config key is carried, or named as not carried
# ------------------------------------------------------------------------------------------------------------------

# the keys a run's config can hold that the form has no field for, and why
NOT_CARRIED = {
    "output_dir": "made from the output folder and the run name at Start",
    "data.detect": "set by the app: a new run always searches the whole file (test_data_detect)",
    "model.prepared_dir": "no field; the user is told (dropped_settings)",
    "export.llama_cpp_dir": "comes from Settings; the user is told when it differs (dropped_settings)",
}

# a value other than the default for every other key
SAMPLES = {
    "name": "other-run", "model.path": "Qwen/Qwen3-14B", "model.base_format": "4bit", "model.revision": "abc123",
    "data.sources.path": "other.jsonl", "data.sources.kind": "chat", "data.max_tokens": 8192,
    "data.long_sessions": "drop", "data.held_out.every": 5, "data.held_out.ids": ["a", "b"],
    "data.text_window": 2048, "data.text_overlap": 128, "data.duplicates": "drop", "data.held_out.stable": True,
    "lora.rank": 32, "lora.alpha": 64.0, "lora.rslora": True, "lora.targets": ["q_proj", "v_proj"],
    "lora.exclude": ["lm_head"],
    "train.epochs": 3.0, "train.max_steps": 50, "train.tokens_per_step": 8192, "train.lr": 2e-4,
    "train.warmup_steps": 3, "train.schedule": "linear", "train.weight_decay": 0.1, "train.max_grad_norm": 2.0,
    "train.seed": 7, "train.eval_every": 10, "train.save_every": 11, "train.keep_checkpoints": 5,
    "train.keep_best": True, "train.early_stop": 4, "export.best": True,
    "memory.tile_mlp": 1024, "memory.activation_offload": False, "memory.keep_blocks": 2, "memory.block_swap": 4,
    "memory.loss": "chunked", "memory.ce_chunk": 512, "memory.vram_limit_gb": 12.0,
    "export.gguf": False, "export.logits_check": False,
    "gpus.mode": "two_copies", "gpus.devices": [1, 0], "gpus.balance": "even",
    "gpus.split_plan": "cuda:0=0-1;cuda:1=2-3",
    "eval.probes": "probes.jsonl", "eval.probe_every": 2, "eval.max_new_tokens": 99, "eval.pairs": ["pairs.jsonl"],
    "eval.pairs_every": 40,
    "start.run": "/out/run-a", "start.step": 150, "start.data": "new", "start.unchecked": True,
}

# what else a key needs for the config check to accept its sample
NEEDS = {
    **{f"start.{k}": {"start.run": "/out/run-a"} for k in ("step", "data", "unchecked")},
    "gpus.mode": {"gpus.devices": [0, 1]},
    "gpus.devices": {"gpus.mode": "two_copies"},
    "gpus.split_plan": {"gpus.mode": "split", "gpus.devices": [0, 1]},
}


def config_keys(cls=rcfg.RunConfig, prefix=""):
    for f in dataclasses.fields(cls):
        key = prefix + f.name
        sub = rcfg.SourceConfig if (cls, f.name) == (rcfg.DataConfig, "sources") else rcfg._nested_type(cls, f.name)
        if sub is None:
            yield key
        else:
            yield from config_keys(sub, key + ".")


def put(raw, key, value):
    if key.startswith("data.sources."):
        raw["data"]["sources"][0][key.rsplit(".", 1)[1]] = value
        return
    *parents, leaf = key.split(".")
    for part in parents:
        raw = raw.setdefault(part, {})
    raw[leaf] = value


def get(cfg, key):
    if key.startswith("data.sources."):
        return getattr(cfg.data.sources[0], key.rsplit(".", 1)[1])
    for part in key.split("."):
        cfg = getattr(cfg, part)
    return cfg


def base_raw():
    return {"name": "run", "output_dir": "somewhere", "model": {"path": "Qwen/Qwen3-8B"},
            "data": {"sources": [{"path": "train.jsonl", "kind": "auto"}]}}


def test_every_config_key_has_a_sample_or_a_reason():
    keys = set(config_keys())
    assert keys == set(SAMPLES) | set(NOT_CARRIED), "a new config key: carry it in runconfig, or add it to NOT_CARRIED"
    assert not set(SAMPLES) & set(NOT_CARRIED)


@pytest.mark.parametrize("key", sorted(SAMPLES))
def test_every_config_key_survives_the_form(key, tmp_path):
    raw = base_raw()
    for extra, value in NEEDS.get(key, {}).items():
        put(raw, extra, value)
    put(raw, key, SAMPLES[key])
    cfg = rcfg.from_dict(raw)
    assert get(cfg, key) != get(rcfg.RunConfig(data=rcfg.DataConfig(sources=[rcfg.SourceConfig()])), key)
    form = runconfig.form_from_dict(raw, "out")
    res = runconfig.build(form, tmp_path / "new")
    assert res.ok, res.problem
    again = yaml.safe_load(runconfig.to_yaml(res.raw))
    assert get(rcfg.from_dict(again), key) == get(cfg, key)
    assert runconfig.form_from_dict(again, "out") == form


def test_a_config_with_blank_lists_and_no_clipping_loads(tmp_path):
    raw = base_raw()
    raw["lora"] = {"exclude": None}
    raw["data"]["held_out"] = {"ids": None}
    raw["train"] = {"max_grad_norm": None}
    form = runconfig.form_from_dict(raw, "out")
    assert form["exclude"] == "" and form["held_out_ids"] == "" and form["max_grad_norm"] == 1.0
    assert runconfig.build(form, tmp_path / "x").ok
    assert any("max_grad_norm" in t for t in runconfig.dropped_settings(rcfg.from_dict(raw)))
    raw["train"] = {"max_grad_norm": float("inf")}  # the other way to write it
    assert runconfig.form_from_dict(raw)["max_grad_norm"] == 1.0
    assert any("max_grad_norm" in t for t in runconfig.dropped_settings(rcfg.from_dict(raw)))


def test_dropped_settings_names_only_what_is_set_and_differs():
    assert runconfig.dropped_settings(rcfg.from_dict(base_raw())) == []
    raw = base_raw()
    raw["model"]["prepared_dir"] = "prepared-here"
    raw["export"] = {"llama_cpp_dir": "llama-here"}
    cfg = rcfg.from_dict(raw)
    text = " ".join(runconfig.dropped_settings(cfg))
    assert "prepared-here" in text and "llama-here" in text
    assert "llama-here" not in " ".join(runconfig.dropped_settings(cfg, llama_cpp_dir="llama-here"))


# ------------------------------------------------------------------------------------------------------------------
# An earlier run's settings
# ------------------------------------------------------------------------------------------------------------------

def make_run(root, name="old", **raw_over):
    run = root / name
    run.mkdir(parents=True)
    raw = base_raw()
    raw.update(name=name, output_dir=str(run), **raw_over)
    (run / "config.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    return run


def test_use_run_fills_the_form_in_place_under_a_free_name(tmp_path):
    root = tmp_path / "out"
    data = tmp_path / "train.jsonl"
    data.write_text("{}\n", encoding="utf-8")
    run = make_run(root, data={"sources": [{"path": str(data), "kind": "re"}], "held_out": {"ids": ["s1", "s2"]}},
                   lora={"rank": 40})
    form = filled(rank=8)
    same = form
    notes = presets.use_run(form, run, root)
    assert form is same and form["rank"] == 40 and form["name"] == "old-2" and form["output_root"] == str(root)
    assert form["sources"] == [{"path": str(data), "kind": "re"}] and form["held_out_ids"] == "s1, s2"
    assert [kind for kind, _ in notes] == ["info", "info"] and "(2)" in notes[1][1]


def test_use_run_warns_about_files_that_are_gone(tmp_path):
    run = make_run(tmp_path, data={"sources": [{"path": str(tmp_path / "gone.jsonl")}]},
                   eval={"probes": str(tmp_path / "p.jsonl"), "pairs": [str(tmp_path / "q.jsonl")]})
    warnings = [t for kind, t in presets.use_run(filled(), run, tmp_path) if kind == "warn"]
    assert len(warnings) == 3 and all(n in " ".join(warnings) for n in ("gone.jsonl", "p.jsonl", "q.jsonl"))


def test_use_run_finds_a_relative_path_where_the_trainer_runs(tmp_path):
    (tmp_path / "train.jsonl").write_text("{}\n", encoding="utf-8")
    run = make_run(tmp_path / "out")
    assert not [t for kind, t in presets.use_run(filled(), run, tmp_path / "out", cwd=tmp_path) if kind == "warn"]


@pytest.mark.parametrize("body", [None, b"\xff\xfe\x00", b"a: [", b"- 1\n", b"name: x\n", b"name: x\nwhat: 1\n",
                                  b"data: {held_out: {ids: 5}}\n"])
def test_use_run_leaves_the_form_alone_when_the_config_cannot_be_used(tmp_path, body):
    run = tmp_path / "bad"
    run.mkdir()
    if body is not None:
        (run / "config.yaml").write_bytes(body)
    form = filled(rank=8)
    before = json.dumps(form, sort_keys=True)
    with pytest.raises(presets.LoadError, match="config.yaml"):
        presets.use_run(form, run, tmp_path)
    assert json.dumps(form, sort_keys=True) == before


# ------------------------------------------------------------------------------------------------------------------
# The saved form
# ------------------------------------------------------------------------------------------------------------------

def test_every_form_key_is_saved_but_the_name_and_the_output_folder():
    form = runconfig.form_defaults("out")
    assert set(form) - set(presets.clean(form)) == {"name", "output_root"}
    assert set(presets.PRESET_KEYS) <= set(form)


def test_the_form_comes_back_after_a_restart(app_folder):
    st = state.reset()
    st.form.update(name="typed", model_path="Qwen/Qwen3-8B", rank=48, vram_limit_gb=None, max_steps=12,
                   sources=[{"path": "a.jsonl", "kind": "chat"}], eval_pairs=["p.jsonl"], gpu_second=1)
    st.save_form()
    assert (app_folder / presets.FORM_FILE).is_file()
    back = state.reset().form
    for key in ("model_path", "rank", "vram_limit_gb", "max_steps", "sources", "eval_pairs", "gpu_second"):
        assert back[key] == st.form[key], key
    assert back["name"] == "" and back["output_root"] == str(app_folder / "output")


def test_the_form_is_written_only_when_it_changed(app_folder):
    st = state.reset()
    st.save_form()
    assert not (app_folder / presets.FORM_FILE).exists()
    st.form["sources"][0]["path"] = "typed.jsonl"  # changed inside the list
    st.save_form()
    assert json.loads((app_folder / presets.FORM_FILE).read_text(encoding="utf-8"))["sources"][0]["path"] \
        == "typed.jsonl"


def test_a_saved_value_of_the_wrong_kind_falls_back_to_the_default(app_folder):
    saved = {"rank": "lots", "alpha": True, "lr": float("nan"), "rslora": "yes", "schedule": "zigzag",
             "base_format": ["int8"], "gpu_primary": -1, "model_path": 7, "eval_pairs": "p", "warmup_steps": None,
             "sources": [{"path": "x", "kind": "nope"}, 3], "name": "n", "output_root": "r", "no_such_key": 1,
             "epochs": 10 ** 400, "seed": 99}
    (app_folder / presets.FORM_FILE).write_text(json.dumps(saved), encoding="utf-8")
    assert presets.load_form() == {"seed": 99}
    assert state.reset().form["rank"] == runconfig.form_defaults()["rank"]


@pytest.mark.parametrize("body", [b"{not json", b"[1]", b"\xff\xfe\x00\x81", b"[" * 100000])
def test_a_damaged_saved_form_is_moved_aside(app_folder, body):
    (app_folder / presets.FORM_FILE).write_bytes(body)
    assert state.reset().form["rank"] == runconfig.form_defaults()["rank"]
    assert not (app_folder / presets.FORM_FILE).exists()
    assert [p.read_bytes() for p in app_folder.glob(presets.FORM_FILE + ".corrupt-*")] == [body]


def test_a_saved_form_that_cannot_be_read_is_not_written_over(app_folder, monkeypatch):
    path = app_folder / presets.FORM_FILE
    path.write_text(json.dumps({"rank": 48}), encoding="utf-8")
    monkeypatch.setattr(presets.time, "sleep", lambda s: None)
    answers = [None]
    read = presets._read
    with monkeypatch.context() as m:
        m.setattr(presets, "_read", lambda p: answers.pop() if answers else read(p))
        assert state.reset().form["rank"] == 48  # held for a moment only
        m.setattr(presets, "_read", lambda p: None)
        st = state.reset()
    st.form["seed"] = 5
    st.save_form()
    assert json.loads(path.read_text(encoding="utf-8")) == {"rank": 48}


def test_a_failed_save_is_tried_again(app_folder, monkeypatch):
    st = state.reset()
    st.form["rank"] = 3

    def refuse(tmp, path):
        raise PermissionError("locked")

    with monkeypatch.context() as m:
        m.setattr(settings, "_replace_retrying", refuse)
        st.save_form()  # must not raise
    assert not list(app_folder.iterdir())
    st.save_form()
    assert presets.load_form()["rank"] == 3


# ------------------------------------------------------------------------------------------------------------------
# Presets
# ------------------------------------------------------------------------------------------------------------------

def test_a_preset_holds_settings_and_never_the_data(app_folder):
    form = filled(rank=40, held_out_ids="s1", eval_probes="p.jsonl", eval_pairs=["q"], max_steps=None)
    assert presets.save_preset("  big  ", form) == "big"
    stored = presets.list_presets()["big"]
    assert set(stored) == set(presets.PRESET_KEYS)
    other = runconfig.form_defaults("elsewhere")
    other.update(name="keep", held_out_ids="mine", rank=2, max_steps=9, sources=[{"path": "mine", "kind": "auto"}])
    presets.apply_preset(other, stored)
    assert other["rank"] == 40 and other["max_steps"] is None and other["model_path"] == "Qwen/Qwen3-8B"
    assert other["name"] == "keep" and other["held_out_ids"] == "mine" and other["output_root"] == "elsewhere"
    assert other["sources"] == [{"path": "mine", "kind": "auto"}]


def test_split_into_parts_comes_back_from_a_config_and_the_saved_form(app_folder, tmp_path):
    form = filled(long_sessions="parts")
    text, problem = runconfig.check_config_text(form, tmp_path / "check")
    assert problem is None and "long_sessions: parts" in text
    assert runconfig.form_from_dict(yaml.safe_load(text))["long_sessions"] == "parts"
    presets.save_form(form)
    assert presets.load_form()["long_sessions"] == "parts"
    presets.save_preset("long", filled())
    presets.apply_preset(form, presets.list_presets()["long"])  # a preset holds no data settings
    assert form["long_sessions"] == "parts"


def test_applying_a_preset_sets_missing_and_unusable_keys_to_their_default():
    form = filled(rank=2, alpha=3.0, seed=5)
    presets.apply_preset(form, {"rank": 24, "alpha": "junk", "sources": [{"path": "z", "kind": "re"}]})
    assert form["rank"] == 24 and form["alpha"] == 32.0 and form["seed"] == 1234
    assert form["sources"] == [{"path": "train.jsonl", "kind": "re"}]


def test_presets_replace_delete_and_refuse_empty_names(app_folder):
    presets.save_preset("b", filled(rank=1))
    presets.save_preset("A", filled(rank=2))
    presets.save_preset("b", filled(rank=3))
    assert list(presets.list_presets()) == ["A", "b"] and presets.list_presets()["b"]["rank"] == 3
    presets.delete_preset("A")
    presets.delete_preset("not there")
    assert list(presets.list_presets()) == ["b"]
    for bad in ("", "   ", "x" * 65):
        with pytest.raises(ValueError):
            presets.save_preset(bad, filled())


def test_presets_that_cannot_be_read_are_not_written_over(app_folder, monkeypatch):
    presets.save_preset("kept", filled())
    before = (app_folder / presets.PRESETS_FILE).read_bytes()
    with monkeypatch.context() as m:
        m.setattr(presets, "_read", lambda path: None)
        with pytest.raises(OSError):
            presets.save_preset("new", filled())
        with pytest.raises(OSError):
            presets.delete_preset("kept")
    assert (app_folder / presets.PRESETS_FILE).read_bytes() == before


def test_a_damaged_presets_file_is_moved_aside(app_folder):
    (app_folder / presets.PRESETS_FILE).write_text("{oops", encoding="utf-8")
    assert presets.list_presets() == {}
    assert list(app_folder.glob(presets.PRESETS_FILE + ".corrupt-*"))


# ------------------------------------------------------------------------------------------------------------------
# The pages
# ------------------------------------------------------------------------------------------------------------------

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from nicegui.testing import UserInteraction  # noqa: E402
from test_webui_pages import anyio_backend, env, simulate, wait_until  # noqa: E402, F401


@pytest.mark.anyio
async def test_use_these_settings_on_the_monitor_opens_train_with_them(env):  # noqa: F811
    raw = base_raw()
    raw.update(name="old-run", output_dir=str(env["old"]), lora={"rank": 44})
    raw["data"]["sources"] = [{"path": str(env["tmp"] / "gone.jsonl")}]
    (env["old"] / "config.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    env["state"].monitor_job = str(env["old"])
    form = env["state"].form
    async with simulate() as user:
        await user.open("/monitor")
        user.find(marker="use-old-run").click()
        await user.should_see("Loaded the settings of old-run")
        await user.should_see("Data source not found")
        await user.should_see("Start training")
    assert env["state"].form is form and form["rank"] == 44 and form["name"] == "old-run-2"
    assert presets.load_form()["rank"] == 44


@pytest.mark.anyio
async def test_a_run_without_a_config_leaves_the_form_alone(env):  # noqa: F811
    env["state"].monitor_job = str(env["old"])
    before = dict(env["state"].form)
    async with simulate() as user:
        await user.open("/monitor")
        user.find(marker="use-shown-run").click()
        await user.should_see("The settings were not loaded")
    assert env["state"].form == before


@pytest.mark.anyio
async def test_presets_and_reset_on_the_train_page(env):  # noqa: F811
    st = env["state"]
    st.form.update(rank=21, model_path="Qwen/Qwen3-8B")
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="preset-save-as").click()
        await user.should_see("Save as a preset")
        user.find(marker="preset-name").type("small")
        user.find(marker="preset-save-ok").click()
        assert await wait_until(lambda: "small" in presets.list_presets())

        st.form["rank"] = 5
        select = next(iter(user.find(marker="preset-select").elements))
        select.set_value("small")
        user.find(marker="preset-apply").click()
        await user.should_see("Applied the preset small.")
        assert st.form["rank"] == 21

        user.find(marker="reset-defaults").click()
        await user.should_see("Reset to defaults?")
        ok = [b for b in user.find(kind=ui.button, content="Reset").elements if b.text == "Reset"]
        UserInteraction(user, set(ok), None).click()
        assert await wait_until(lambda: st.form["model_path"] == "")
        assert st.form["rank"] == runconfig.form_defaults()["rank"] and st.form["name"]
