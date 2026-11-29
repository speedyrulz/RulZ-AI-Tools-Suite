"""M5 section 4 tests: WebUI model card (XL variants, LoRA/LoKr, DoRA, int8 base weights, faint hints),
runconfig mapping and validation, wizard XL int8 recommendation, race adapter setting (lora / lokr@lr),
and missing peft_folder handling on Monitor and Compare."""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from rulzmusic import probes, race
from rulzmusic.families.acestep15 import stage
from rulzmusic.webui import audio, compare_page, jobs, state, votes
from rulzmusic.webui import runconfig as rc

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
FAKE = str(Path(__file__).with_name("fake_trainer.py"))

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds: float = 10.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


def make_wav(path: Path, seconds: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (0.25 * np.sin(np.arange(int(8000 * seconds)) / 20)).astype("float32")
    sf.write(str(path), data, 8000)
    return path


def make_form(tmp_path: Path, **over) -> dict:
    ds = tmp_path / "ds"
    ds.mkdir(exist_ok=True)
    form = rc.form_defaults(str(tmp_path / "out"), str(ds))
    form.update(over)
    return form


class FakeRaceJob:
    kind = "race"

    def __init__(self) -> None:
        self.running = False
        self.started_dirs: list[Path] = []
        self.job_dir: Path | None = None

    def current_job_dir(self) -> Path | None:
        return self.job_dir

    def record(self) -> dict | None:
        if self.job_dir is None:
            return None
        return {"pid": 1234 if self.running else 0, "job_dir": str(self.job_dir), "started": 1.0, "create_time": None}

    def is_running(self) -> bool:
        return self.running

    def start(self, race_dir: str | Path) -> dict:
        self.job_dir = Path(race_dir)
        self.started_dirs.append(self.job_dir)
        self.running = True
        return {"pid": 1234, "job_dir": str(self.job_dir)}

    def request_stop(self) -> bool:
        self.running = False
        return True


@pytest.fixture
def env(tmp_path, monkeypatch, caplog):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    monkeypatch.setattr(probes, "held_out_songs", lambda dataset, config_value=None: ["song.wav"])
    st = state.reset()
    audio.ROOTS.clear()
    compare_page.TOKENS.clear()
    st.jobs = jobs.JobManager(folder=app_dir, cwd=tmp_path,
                              command=lambda cfg, job_dir: [sys.executable, FAKE, str(job_dir), "quick"])
    st.race = FakeRaceJob()
    ds = tmp_path / "ds"
    ds.mkdir()
    make_wav(ds / "song.wav", 1.5)
    (ds / "song.caption.txt").write_text("warm synth pad", encoding="utf-8")
    caplog.set_level(logging.ERROR)
    yield {"state": st, "ds": ds, "app": app_dir, "tmp": tmp_path}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


# ---- 1. runconfig.py unit tests ---------------------------------------------------------------------------------

def test_runconfig_variants_and_defaults_come_from_stage(tmp_path):
    assert rc.VARIANTS == stage.VARIANTS == ("base", "sft", "turbo", "xl-base", "xl-sft", "xl-turbo")
    assert rc.TRAIN_VARIANTS == stage.TRAIN_VARIANTS == ("base", "sft", "xl-base", "xl-sft")
    assert rc.ADAPTERS == stage.ADAPTERS == ("lora", "lokr")
    assert rc.BASE_PRECISIONS == stage.BASE_PRECISIONS == ("bf16", "int8")

    defaults = rc.form_defaults(str(tmp_path / "out"), str(tmp_path / "ds"))
    assert defaults["variant"] == "base"
    assert defaults["adapter"] == "lora"
    assert defaults["dora"] is False
    assert defaults["lokr_factor"] == 8
    assert defaults["base_precision"] == "bf16"

    errors, cfg = rc.validate(make_form(tmp_path))
    assert errors == [] and cfg is not None
    model = cfg["model"]
    assert (model["variant"], model["adapter"], model["dora"], model["lokr_factor"], model["base_precision"]) == (
        "base", "lora", False, 8, "bf16"
    )


@pytest.mark.parametrize("variant", ["base", "sft", "xl-base", "xl-sft"])
@pytest.mark.parametrize("adapter,dora,factor,prec", [
    ("lora", False, 8, "bf16"),
    ("lora", True, 8, "int8"),
    ("lokr", False, 16, "bf16"),
    ("lokr", True, 4, "int8"),
])
def test_runconfig_maps_and_validates_all_m5_model_combinations(tmp_path, variant, adapter, dora, factor, prec):
    form = make_form(tmp_path, variant=variant, adapter=adapter, dora=dora, lokr_factor=factor, base_precision=prec)
    errors, cfg = rc.validate(form)
    assert errors == [] and cfg is not None
    assert cfg["model"]["variant"] == variant
    assert cfg["model"]["adapter"] == adapter
    assert cfg["model"]["dora"] is dora
    assert cfg["model"]["lokr_factor"] == factor
    assert cfg["model"]["base_precision"] == prec


@pytest.mark.parametrize("over,needle", [
    ({"variant": "turbo"}, "variant"),
    ({"variant": "xl-turbo"}, "variant"),
    ({"variant": "xl-huge"}, "variant"),
    ({"adapter": "oft"}, "adapter"),
    ({"adapter": ""}, "adapter"),
    ({"dora": "yes"}, "dora"),
    ({"lokr_factor": 0}, "lokr_factor"),
    ({"lokr_factor": -4}, "lokr_factor"),
    ({"lokr_factor": 2.5}, "lokr factor"),
    ({"lokr_factor": "bad"}, "lokr factor"),
    ({"lokr_factor": True}, "lokr factor"),
    ({"base_precision": "fp16"}, "base_precision"),
    ({"base_precision": "fp4"}, "base_precision"),
])
def test_runconfig_rejects_invalid_m5_fields(tmp_path, over, needle):
    errors, _ = rc.validate(make_form(tmp_path, **over))
    assert errors and any(needle in e.lower() for e in errors), errors


def test_recommend_keeps_2b_base_default_and_uses_int8_for_xl_under_24gb(monkeypatch):
    # 2B base stays the default recommendation.
    rec_default = rc.recommend(16.0, 5)
    assert rec_default["variant"] == "base"
    assert rec_default["base_precision"] == "bf16"
    assert rec_default["adapter"] == "lora" and rec_default["dora"] is False and rec_default["lokr_factor"] == 8

    # 2B variants stay bf16 at every GPU size.
    for v in ("base", "sft"):
        assert rc.recommend(16.0, 5, v)["base_precision"] == "bf16"
        assert rc.recommend(None, 5, v)["base_precision"] == "bf16"
        assert rc.recommend(32.0, 5, v)["base_precision"] == "bf16"

    # XL variants on a card under 24 GB (SMALL_GPU_GB) get base_precision: int8; 24 GB and above get bf16.
    for v in ("xl-base", "xl-sft"):
        assert rc.recommend(16.0, 5, v)["variant"] == v
        assert rc.recommend(16.0, 5, v)["base_precision"] == "int8"
        assert rc.recommend(23.0, 5, v)["base_precision"] == "int8"
        assert rc.recommend(None, 5, v)["base_precision"] == "int8"
        assert rc.recommend(24564 / 1024, 5, v)["base_precision"] == "bf16"
        assert rc.recommend(32.0, 5, v)["base_precision"] == "bf16"

    # Turbo variants fall back to 2B base.
    assert rc.recommend(16.0, 5, "xl-turbo")["variant"] == "base"
    assert rc.recommend(16.0, 5, "xl-turbo")["base_precision"] == "bf16"

    # Threshold lives in SMALL_GPU_GB.
    monkeypatch.setattr(rc, "SMALL_GPU_GB", 15.0)
    assert rc.recommend(16.0, 5, "xl-base")["base_precision"] == "bf16"
    assert rc.recommend(12.0, 5, "xl-base")["base_precision"] == "int8"


# ---- 2. race.py adapter setting unit tests ----------------------------------------------------------------------

def test_race_adapter_setting_metadata_and_parse_values():
    info = race.RACE_SETTINGS["adapter"]
    assert info["label"] == "Adapter (LoRA or LoKr)"
    assert "a LoKr usually needs another learning rate: give one with @, e.g. lokr@1e-3" in info["note"]

    assert race.parse_values("adapter", "lora, lokr@1e-3") == [
        {"adapter": "lora", "lr": None},
        {"adapter": "lokr", "lr": 1e-3},
    ]
    assert race.parse_values("adapter", "LoRA@1e-4, LoKr, lokr@5e-4") == [
        {"adapter": "lora", "lr": 1e-4},
        {"adapter": "lokr", "lr": None},
        {"adapter": "lokr", "lr": 5e-4},
    ]


@pytest.mark.parametrize("text,needle", [
    ("lora", "2 to 4"),
    ("lora, lora", "twice"),
    ("lokr@1e-3, lokr@0.001", "twice"),
    ("lora, oft", "not an adapter"),
    ("lora, dora@1e-3", "not an adapter"),
    ("lora, lokr@", "learning rate"),
    ("lora, lokr@abc", "not a number"),
    ("lora, lokr@0", "above 0"),
    ("lora, lokr@-1e-3", "above 0"),
    ("lora, lokr@nan", "usable"),
])
def test_race_adapter_parse_values_errors(text, needle):
    with pytest.raises(ValueError, match=needle):
        race.parse_values("adapter", text)


def test_race_adapter_apply_setting_and_make_race_run_names(tmp_path, monkeypatch):
    monkeypatch.setattr(probes, "held_out_songs", lambda dataset, config_value=None: ["a.wav"])
    base = {
        "family": "acestep15", "dataset": str(tmp_path / "ds"), "output_dir": str(tmp_path / "my-race"),
        "name": "my-race", "model": {"variant": "base", "adapter": "lora", "rank": 8, "alpha": 16.0},
        "train": {"steps": 100, "lr": 1e-4, "timestep_mode": "reference"},
        "samples": {"every": 25}, "probes": {"seeds": [42, 7], "held_out": None, "scores": ["clap"]},
    }

    c_lora = race.apply_setting(base, "adapter", {"adapter": "lora", "lr": None})
    assert c_lora["model"]["adapter"] == "lora" and c_lora["train"]["lr"] == 1e-4

    c_lokr = race.apply_setting(base, "adapter", {"adapter": "lokr", "lr": 1e-3})
    assert c_lokr["model"]["adapter"] == "lokr" and c_lokr["train"]["lr"] == 1e-3
    assert base["model"]["adapter"] == "lora" and base["train"]["lr"] == 1e-4

    values = race.parse_values("adapter", "lora, lokr@1e-3")
    race_dir = race.make_race(tmp_path, "my-race", "adapter", values, base)
    data = race.read_race(race_dir)
    assert data is not None
    assert [r["name"] for r in data["runs"]] == ["my-race-adapter-lora", "my-race-adapter-lokr-0p001"]

    cfg0 = yaml.safe_load((Path(data["runs"][0]["job_dir"]) / "config.yaml").read_text(encoding="utf-8"))
    cfg1 = yaml.safe_load((Path(data["runs"][1]["job_dir"]) / "config.yaml").read_text(encoding="utf-8"))
    assert cfg0["model"]["adapter"] == "lora" and cfg0["train"]["lr"] == 1e-4
    assert cfg1["model"]["adapter"] == "lokr" and cfg1["train"]["lr"] == 1e-3


# ---- 3. Train page, Wizard, Monitor and Compare NiceGUI user simulation tests -----------------------------------

async def test_train_page_model_card_adapters_xl_int8_hints_and_race(env):
    st = env["state"]
    out_root = env["app"] / "output"
    st.form.update(dataset=str(env["ds"]), output_root=str(out_root), name="m5-run")
    async with simulate() as user:
        await user.open("/train")

        # Hints on the model card are present and use the faint class.
        await user.should_see("XL: about 4B parameters, about 20 GB download")
        await user.should_see("int8 stores the base model in about half the memory: for XL on 16 GB cards")
        await user.should_see("LoKr and DoRA files load in ComfyUI; the PEFT folder is written for plain LoRA only")
        for marker in ("xl-hint", "adapter-hint", "int8-hint"):
            el = next(iter(user.find(marker=marker).elements))
            assert "rz-faint" in el.classes

        # Default adapter is LoRA: Rank and Alpha visible, LoKr factor and LoKr lr hint hidden.
        rank_el = next(iter(user.find(marker="rank").elements))
        alpha_el = next(iter(user.find(marker="alpha").elements))
        assert rank_el.visible and alpha_el.visible
        await user.should_not_see("LoKr factor")
        await user.should_not_see("LoKr often needs a different learning rate than LoRA")

        # Variant select includes XL base and XL sft.
        variant_sel = next(iter(user.find(marker="variant").elements))
        assert variant_sel.options == {
            "base": "base",
            "sft": "sft",
            "xl-base": "XL base",
            "xl-sft": "XL sft",
        }

        # Switch to XL base, LoKr, factor 16, DoRA on, Base weights int8.
        variant_sel.set_value("xl-base")
        adapter_sel = next(iter(user.find(marker="adapter").elements))
        adapter_sel.set_value("lokr")
        assert not rank_el.visible and not alpha_el.visible
        factor_el = next(iter(user.find(marker="lokr-factor").elements))
        lr_hint_el = next(iter(user.find(marker="lr-lokr-hint").elements))
        assert factor_el.visible and lr_hint_el.visible and "rz-faint" in lr_hint_el.classes
        await user.should_see("LoKr often needs a different learning rate than LoRA")

        factor_el.set_value(16)
        dora_chk = next(iter(user.find(marker="dora").elements))
        dora_chk.set_value(True)
        base_prec_sel = next(iter(user.find(marker="base-precision").elements))
        base_prec_sel.set_value("int8")

        code = next(iter(user.find(kind=ui.code).elements))
        cfg = yaml.safe_load(code._props["content"])
        assert cfg["model"]["variant"] == "xl-base"
        assert cfg["model"]["adapter"] == "lokr"
        assert cfg["model"]["lokr_factor"] == 16
        assert cfg["model"]["dora"] is True
        assert cfg["model"]["base_precision"] == "int8"

        # Race group supports the new adapter setting and shows its hint.
        race_sel = next(iter(user.find(marker="race-setting").elements))
        race_sel.set_value("adapter")
        await user.should_see("a LoKr usually needs another learning rate: give one with @, e.g. lokr@1e-3")

        race_vals = next(iter(user.find(marker="race-values").elements))
        race_vals.set_value("lora, lokr@1e-3")
        user.find(marker="start-race").click()
        assert st.race.started_dirs == [out_root / "m5-run"]
        race_data = race.read_race(out_root / "m5-run")
        assert race_data is not None
        assert [r["name"] for r in race_data["runs"]] == ["m5-run-adapter-lora", "m5-run-adapter-lokr-0p001"]


async def test_wizard_recommends_2b_base_and_int8_for_xl_on_small_gpu(env):
    st = env["state"]
    st.dataset_dir = str(env["ds"])
    st.gpu_loaded = True
    st.gpu = {"name": "RTX 4060 Ti", "gb": 16.0}

    async with simulate() as user:
        await user.open("/wizard")
        await user.should_see("1 songs", retries=50)
        radio = next(iter(user.find(marker="wizard-variant").elements))
        assert radio.value == "base"

        radio.set_value("xl-base")
        await user.should_see("int8 base weights", retries=20)
        user.find(kind=ui.button, content="Create run").click()
        assert st.form["variant"] == "xl-base"
        assert st.form["base_precision"] == "int8"

    # On a 32 GB GPU, XL gets bf16.
    st.gpu = {"name": "RTX 5090", "gb": 32.0}
    async with simulate() as user:
        await user.open("/wizard")
        await user.should_see("1 songs", retries=50)
        radio = next(iter(user.find(marker="wizard-variant").elements))
        radio.set_value("xl-sft")
        user.find(kind=ui.button, content="Create run").click()
        assert st.form["variant"] == "xl-sft"
        assert st.form["base_precision"] == "bf16"


async def test_monitor_exports_without_peft_folder_shows_only_existing_lora(env):
    run_dir = env["app"] / "output" / "lokr-run"
    run_dir.mkdir(parents=True)
    (run_dir / "lokr-run.safetensors").write_bytes(b"safetensors")
    (run_dir / "status.json").write_text(json.dumps({
        "state": "done", "step": 50, "steps": 50, "loss": 0.3, "losses": [[1, 0.8], [50, 0.3]],
        "checkpoints": ["checkpoints/checkpoint-000050"],
        "exports": {"lora": "lokr-run.safetensors"},
        "started": 1.0, "updated": 2.0,
    }), encoding="utf-8")
    env["state"].monitor_job = str(run_dir)

    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("LoRA: lokr-run.safetensors", retries=50)
        await user.should_not_see("PEFT folder")
        await user.should_not_see("None")


async def test_compare_keep_without_peft_folder_shows_only_lora_file(env, monkeypatch):
    root = env["app"] / "output"
    for name, amp in (("run-a", 0.25), ("run-b", 0.25)):
        rdir = root / name
        wav = f"samples/step-000100/p1_s1.wav"
        make_wav(rdir / wav, seconds=1.0)
        ckpt = rdir / "checkpoints" / "checkpoint-000100"
        ckpt.mkdir(parents=True)
        (ckpt / "state.json").write_text("{}", encoding="utf-8")
        (rdir / "status.json").write_text(json.dumps({
            "state": "done", "step": 100, "steps": 100, "started": 1.0, "updated": 2.0,
            "scores": [{"step": 100, "probe": "p1", "probe_id": "p1", "seed": 1, "path": wav,
                        "style_train": 0.7, "style_held_out": 0.5, "prompt_match": 0.6, "from_start": 0.8, "wer": 0.2}],
            "probe_summary": [{"step": 100, "drift": 0.05, "drift_spread": 0.01, "held_out": 0.5,
                               "held_out_spread": 0.02, "wer_change": 0.0, "wer_change_spread": 0.0,
                               "pq": 7.0, "pq_spread": 0.1, "checkpoint": "checkpoints/checkpoint-000100"}],
        }), encoding="utf-8")
    votes.record(root, {"run": "run-a", "step": 100}, {"run": "run-b", "step": 100}, "p1", 1, "a", blind=True)

    script = env["tmp"] / "fake_export_lokr.py"
    script.write_text(
        "import json, sys\n"
        "print(json.dumps({'lora': sys.argv[1] + '/run-a-chosen.safetensors', 'peft_folder': None, 'step': 100}))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(state, "active_run", lambda _st: (None, False), raising=False)

    async with simulate() as user:
        await user.open("/compare")
        cp = sys.modules["rulzmusic.webui.compare_page"]
        monkeypatch.setattr(cp, "export_command", lambda run_dir, step: [sys.executable, str(script), str(run_dir)])
        await user.should_see("Wins 1  Losses 0  Ties 0", retries=50)
        user.find(marker="keep-run-a-100").click()
        await user.should_see("run-a-chosen.safetensors", retries=100)
        note = next(iter(user.find(marker="keep-note-run-a-100").elements))
        assert "None" not in note.text and " and " not in note.text
        assert note.text.endswith("run-a-chosen.safetensors")


def test_paths_from_status_json_are_checked_as_text_before_any_file_access(tmp_path, monkeypatch):
    from pathlib import Path as _P

    from rulzmusic.webui import jobs as _jobs
    bs = chr(92)
    for good in ("my-lora.safetensors", "sub/x_peft"):
        assert _jobs.safe_relative(good)
    for bad in (bs * 2 + "evil" + bs + "share" + bs + "x", "//evil/share/x", "C:/x", "C:" + bs + "x", "/etc/x",
                "../x", "a" + bs + ".." + bs + ".." + bs + "x", bs + "x", ""):
        assert not _jobs.safe_relative(bad), bad
    touched = []
    real_resolve = _P.resolve

    def spy(self, *a, **k):
        touched.append(str(self))
        return real_resolve(self, *a, **k)

    monkeypatch.setattr(_P, "resolve", spy)
    assert _jobs.run_folder_target(tmp_path, bs * 2 + "evil" + bs + "share" + bs + "x") is None
    assert not any("evil" in t for t in touched)  # the share is never resolved (no network access)
