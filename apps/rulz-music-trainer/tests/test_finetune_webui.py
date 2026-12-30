"""M10 WebUI: the Full fine-tune form (config round trip, refusals), the delta list, the Train page switch, the Monitor
and run report lines. Pages run under NiceGUI's user simulation, as test_webui_pages."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import yaml

from rulzmusic import runreport
from rulzmusic.train import RunConfig
from rulzmusic.webui import runconfig as rc

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from test_webui_pages import anyio_backend, env, simulate, wait_until  # noqa: E402,F401

pytestmark_page = pytest.mark.anyio


def form(tmp_path, **over):
    ds = tmp_path / "ds"
    ds.mkdir(exist_ok=True)
    f = rc.form_defaults(str(tmp_path / "out"), str(ds))
    f.update(over)
    return f


# ---------------------------------------------------------------- config
def test_the_switch_off_writes_no_finetune_section(tmp_path):
    errors, cfg = rc.validate(form(tmp_path))
    assert errors == [] and "finetune" not in cfg


def test_the_switch_sets_lr_and_adapter_and_goes_back(tmp_path):
    f = form(tmp_path, adapter="lokr", dora=True)
    rc.apply_finetune_switch(f, True)
    assert f["ft_enabled"] and f["lr"] == 1e-5 and f["adapter"] == "lora" and f["dora"] is False
    f["lr"] = 2e-5  # editable
    errors, cfg = rc.validate(f)
    assert errors == [] and cfg["train"]["lr"] == 2e-5
    assert cfg["finetune"] == {"enabled": True, "window_gb": 0.0, "reserve_gb": 0.0, "window_steps": 100,
                               "extract_ranks": [64], "anchor": 0.01, "save_delta": True, "resume": "",
                               "optimizer": "adafactor"}
    rc.apply_finetune_switch(f, False)
    assert f["lr"] == 2e-5  # a value the user chose stays
    g = form(tmp_path)
    rc.apply_finetune_switch(g, True)
    rc.apply_finetune_switch(g, False)
    assert g["lr"] == 1e-4


def test_config_round_trips_through_yaml_into_the_trainers_config(tmp_path):
    f = form(tmp_path, ft_window_gb=3.5, ft_reserve_gb=2.0, ft_window_steps=40, ft_extract_ranks="32, 64",
             ft_anchor=0.0, ft_save_delta=False, ft_optimizer="adamw", ft_resume="")
    rc.apply_finetune_switch(f, True)
    errors, cfg = rc.validate(f)
    assert errors == []
    run = RunConfig.from_dict(yaml.safe_load(rc.to_yaml(cfg)))
    assert run.finetune == {"enabled": True, "window_gb": 3.5, "reserve_gb": 2.0, "window_steps": 40,
                            "extract_ranks": [32, 64], "anchor": 0.0, "save_delta": False, "resume": "",
                            "optimizer": "adamw"}


@pytest.mark.parametrize("over, words", [
    ({"ft_window_steps": 3}, "Steps per window"),
    ({"ft_extract_ranks": "0"}, "Extract LoRA ranks"),
    ({"ft_extract_ranks": "a, b"}, "extract ranks"),
    ({"ft_extract_ranks": "8, 8"}, "distinct"),
    ({"ft_anchor": -1}, "Anchor"),
    ({"ft_window_gb": "x"}, "window gb"),
    ({"ft_optimizer": "sgd"}, "Optimizer"),
])
def test_bad_fine_tune_settings_are_refused_with_a_sentence(tmp_path, over, words):
    f = form(tmp_path)
    rc.apply_finetune_switch(f, True)
    f.update(over)
    errors, _ = rc.validate(f)
    assert errors and any(words in e for e in errors), errors


def test_adapter_options_and_races_are_refused_while_the_fine_tune_is_on(tmp_path):
    f = form(tmp_path)
    rc.apply_finetune_switch(f, True)
    f["adapter"] = "lokr"
    assert any("lokr adapter" in e for e in rc.validate(f)[0])
    f["adapter"], f["dora"] = "lora", True
    assert any("DoRA" in e for e in rc.validate(f)[0])
    assert "race" in rc.race_refusal({"finetune": {"enabled": True}})
    assert rc.race_refusal({"finetune": {"enabled": False}}) == "" and rc.race_refusal({}) == ""
    s = form(tmp_path, family="stableaudio3", variant="small-music-base", adapter="dora-rows")
    rc.apply_finetune_switch(s, True)  # the switch puts the adapter back to LoRA
    assert s["adapter"] == "lora"


def test_ranks_are_read_from_text_numbers_and_lists():
    assert rc.ranks_of({"ft_extract_ranks": "32,64 128"}) == [32, 64, 128]
    assert rc.ranks_of({"ft_extract_ranks": 16}) == [16] and rc.ranks_of({"ft_extract_ranks": [8, 4.0]}) == [8, 4]
    assert rc.ranks_of({}) == [64]
    for bad in ("", [], "1.5", True):
        with pytest.raises(ValueError):
            rc.ranks_of({"ft_extract_ranks": bad})


def test_deltas_in_the_output_folder_are_listed_newest_first(tmp_path):
    for name, age in (("a", 100), ("b", 0)):
        p = tmp_path / name / rc.DELTA_NAME
        p.parent.mkdir(parents=True)
        p.write_bytes(b"d")
        import os
        os.utime(p, (time.time() - age, time.time() - age))
    (tmp_path / "c").mkdir()
    listed = rc.list_deltas(tmp_path)
    assert [Path(k).parent.name for k in listed] == ["b", "a"] and "b (" in next(iter(listed.values()))
    assert rc.list_deltas(tmp_path / "missing") == {} and rc.list_deltas("") == {}


# ---------------------------------------------------------------- pages
@pytest.mark.anyio
async def test_train_page_switch_sets_the_lr_greys_the_lora_options_and_hides_the_race(env):
    st = env["state"]
    st.form.update(dataset=str(env["ds"]), output_root=str(env["app"] / "output"), name="ftrun")
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Full fine-tune")
        switch = next(iter(user.find(marker="ft-switch").elements))
        assert not st.form["ft_enabled"] and next(iter(user.find(marker="rank").elements)).enabled
        await user.should_not_see(marker="ft-box")  # hidden while the switch is off
        await user.should_see(marker="race-group")
        switch.set_value(True)
        assert await wait_until(lambda: st.form.get("ft_enabled") is True)
        assert st.form["lr"] == 1e-5
        assert await wait_until(lambda: not next(iter(user.find(marker="rank").elements)).enabled)
        for marker in ("adapter", "alpha", "dora"):
            assert not next(iter(user.find(marker=marker).elements)).enabled
        await user.should_see(marker="ft-box")
        await user.should_see("Window size")
        await user.should_not_see(marker="race-group")
        switch.set_value(False)
        assert await wait_until(lambda: next(iter(user.find(marker="rank").elements)).enabled)
        await user.should_not_see(marker="ft-box")
        await user.should_see(marker="race-group")


@pytest.mark.anyio
async def test_train_page_extract_action_lists_the_files_and_refuses_a_bad_file(env, monkeypatch, tmp_path):
    from rulzmusic import extract_finetune

    calls = []
    out = tmp_path / "x-ft-r32.safetensors"

    def fake_extract(path, ranks, *a, **k):
        calls.append((path, ranks))
        if path.endswith("bad"):
            raise ValueError("not a RulZ Music Trainer fine-tune delta file")
        if path.endswith("nolicense"):  # e.g. a licence not accepted, a model folder gone: not a ValueError/OSError
            raise RuntimeError("the base model files cannot be found: pick the config")
        return [out]

    monkeypatch.setattr(extract_finetune, "extract", fake_extract)
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="extract-delta").type("D:/runs/x/finetune-delta.safetensors")
        user.find(marker="extract-run").click()
        await user.should_see("x-ft-r32.safetensors")
        assert calls == [("D:/runs/x/finetune-delta.safetensors", [32, 64])]
        user.find(marker="extract-delta").clear().type("D:/bad")
        user.find(marker="extract-run").click()
        await user.should_see("not a RulZ Music Trainer fine-tune delta file")
        user.find(marker="extract-delta").clear().type("D:/nolicense")
        user.find(marker="extract-run").click()
        await user.should_see("the base model files cannot be found")


# ---------------------------------------------------------------- monitor and run report
FT_STATUS = {"mode": "full fine-tune", "weights": 1_600_000_000, "layers": 96, "windows": 3, "active": 1,
             "window_started_step": 100, "window_steps": 100, "optimizer_resets": 1, "budget_gb": 17.5,
             "reserve_gb": 4.0, "free_gb": 21.5, "bytes_per_weight": 12, "optimizer": "adafactor", "anchor": 0.01,
             "extract_ranks": [32, 64], "delta": "finetune-delta.safetensors", "partial": True, "saves": 2,
             "continued_from": "", "exports": ["a-ft-r64.safetensors"]}


def test_monitor_lines_state_the_fine_tune_plainly():
    from rulzmusic.webui import monitor_page as mp

    lines = mp.finetune_lines(FT_STATUS, step=150)
    text = "\n".join(lines)
    assert "Full fine-tune" in text and "1.60B weights in 96 layers" in text
    assert "window 2 of 3" in text and "50 of 100 steps" in text
    assert "1 optimizer reset" in text and "17.5 GB" in text and "ranks 32, 64" in text
    assert "Partial" in text and "finetune-delta.safetensors" in text
    assert mp.finetune_lines({}, 5) == [] and mp.finetune_lines(None, 5) == []
    one = mp.finetune_lines({**FT_STATUS, "windows": 1, "active": 0, "partial": False, "optimizer_resets": 0}, 5)
    assert any("one window" in line for line in one) and not any("Partial" in line for line in one)


def test_run_report_lists_the_fine_tune_and_folder_exports(tmp_path):
    run = tmp_path / "ft"
    (run / "n-ft-r64_peft").mkdir(parents=True)
    (run / "n-ft-r64_peft" / "adapter_model.safetensors").write_bytes(b"a" * 10)
    (run / "n-ft-r64.safetensors").write_bytes(b"l" * 10)
    (run / "finetune-delta.safetensors").write_bytes(b"d" * 10)
    status = {"state": "done", "step": 5, "steps": 5, "finetune": FT_STATUS,
              "exports": {"delta": "finetune-delta.safetensors", "n-ft-r64_peft": "n-ft-r64_peft"}}
    (run / "status.json").write_text(json.dumps(status), encoding="utf-8")
    (run / "run_config.json").write_text(json.dumps({"name": "n", "family": "acestep15", "model": {},
                                                     "finetune": {"enabled": True, "extract_ranks": [64]}}),
                                         encoding="utf-8")
    info = runreport._info(run, status, runreport._config(run))
    assert any("n-ft-r64_peft/" in e for e in info["exports"]) and any("finetune-delta" in e for e in info["exports"])
    assert any("Full fine-tune" in line for line in info["finetune"])
    assert any("Partial" in line for line in info["finetune"])
    plain = runreport._info(run, {"state": "done"}, {"name": "n"})
    assert plain["finetune"] == []
