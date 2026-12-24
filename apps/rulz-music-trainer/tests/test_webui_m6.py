"""M6 section 3 tests: Stable Audio 3 in the WebUI (runconfig, licence summary dialog, Train page, Wizard,
Monitor and Compare export lists and Keep results, and family-validated races)."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import sys
import time
import types
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from rulzmusic import probes, race
from rulzmusic.webui import audio, compare_page, jobs, license_dialog, settings, state, votes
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


@pytest.fixture(autouse=True)
def fake_sa3(monkeypatch):
    """Fake `rulzmusic.families.stableaudio3` package matching Section 1 of the M6 contract."""
    pkg = types.ModuleType("rulzmusic.families.stableaudio3")
    fam_mod = types.ModuleType("rulzmusic.families.stableaudio3.family")
    stage_mod = types.ModuleType("rulzmusic.families.stableaudio3.stage")
    settings_mod = types.ModuleType("rulzmusic.families.stableaudio3.settings")  # what the WebUI reads (no torch)

    fam_mod.LICENSE_NAME = "Stability AI Community License"
    fam_mod.LICENSE_URL = "https://stability.ai/license"
    fam_mod.REGISTER_URL = "https://stability.ai/community-license"
    fam_mod.GEMMA_URL = "https://ai.google.dev/gemma/terms"
    fam_mod.NOTICE_TEXT = (
        "This Stability AI Model is licensed under the Stability AI Community License, "
        "Copyright \u00a9 Stability AI Ltd. All Rights Reserved\n"
        "Powered by Stability AI\n"
        "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms"
    )

    stage_mod.VARIANTS = ("small-music-base", "small-sfx-base", "medium-base")
    stage_mod.TRAIN_VARIANTS = stage_mod.VARIANTS
    stage_mod.ADAPTERS = ("lora", "dora-rows")
    stage_mod.VARIANT_MAX_SECONDS = {
        "small-music-base": 120.7,
        "small-sfx-base": 120.7,
        "medium-base": 380.4,
    }

    @dataclass
    class SA3Settings:
        variant: str = "small-music-base"
        adapter: str = "lora"
        rank: int = 16
        alpha: float = 16.0
        dropout: float = 0.0
        include_conditioner: bool = False
        targets: tuple[str, ...] = ("to_qkv", "to_out")
        model_dtype: str = "bfloat16"
        device: str = "auto"
        max_seconds: float = 30.0
        audio_source: str = "mix"
        loudness_lufs: float | None = None
        license_accepted: bool = False

        def __post_init__(self) -> None:
            if self.variant not in stage_mod.VARIANTS:
                raise ValueError(f"variant must be one of {', '.join(stage_mod.VARIANTS)}, not {self.variant!r}")
            if self.adapter not in stage_mod.ADAPTERS:
                raise ValueError(f"adapter must be one of {', '.join(stage_mod.ADAPTERS)}, not {self.adapter!r}")
            if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
                raise ValueError(f"rank must be >= 1, not {self.rank!r}")
            if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)) or self.alpha <= 0:
                raise ValueError(f"alpha must be > 0, not {self.alpha!r}")
            cap = stage_mod.VARIANT_MAX_SECONDS[self.variant]
            if isinstance(self.max_seconds, bool) or not (0 < float(self.max_seconds) <= cap):
                raise ValueError(f"max_seconds for {self.variant} must be between 0 and {cap:g} s")
            if self.audio_source not in ("mix", "instrumental"):
                raise ValueError(f"audio_source must be mix or instrumental, not {self.audio_source!r}")
            if not isinstance(self.license_accepted, bool):
                raise ValueError(f"license_accepted must be true or false, not {self.license_accepted!r}")

    stage_mod.SA3Settings = SA3Settings
    pkg.family = fam_mod
    pkg.stage = stage_mod
    monkeypatch.setitem(sys.modules, "rulzmusic.families.stableaudio3", pkg)
    monkeypatch.setitem(sys.modules, "rulzmusic.families.stableaudio3.family", fam_mod)
    monkeypatch.setitem(sys.modules, "rulzmusic.families.stableaudio3.stage", stage_mod)
    for mod in (fam_mod, stage_mod):
        for name, value in vars(mod).items():
            if not name.startswith("__"):
                setattr(settings_mod, name, value)
    pkg.settings = settings_mod
    monkeypatch.setitem(sys.modules, "rulzmusic.families.stableaudio3.settings", settings_mod)
    return {"pkg": pkg, "family": fam_mod, "stage": stage_mod, "settings": settings_mod}


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch, caplog):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    monkeypatch.setattr(probes, "held_out_songs", lambda dataset, config_value=None, exclude=None: ["song.wav"])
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
    st.settings.sa3_license_accepted = False
    st.settings.sa3_license_accepted_at = ""
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


# ---- 1. settings.py and license_dialog.py unit tests ------------------------------------------------------------

def test_settings_sa3_license_accepted_and_date_persistence(env):
    app_dir = env["app"]
    s0 = settings.load(app_dir)
    assert s0.sa3_license_accepted is False
    assert s0.sa3_license_accepted_at == ""
    assert s0.sa3_license_date == ""

    today = date.today().isoformat()
    accepted_date = license_dialog.accept_sa3_license(env["state"], when=today)
    assert accepted_date == today
    assert env["state"].settings.sa3_license_accepted is True
    assert env["state"].settings.sa3_license_accepted_at == today

    loaded = settings.load(app_dir)
    assert loaded.sa3_license_accepted is True
    assert loaded.sa3_license_accepted_at == today
    assert loaded.sa3_license_date == today

    # Damaged or non-boolean sa3_license_accepted falls back to False.
    (app_dir / settings.SETTINGS_FILE).write_text(
        json.dumps({"sa3_license_accepted": "yes", "sa3_license_accepted_at": 12345}),
        encoding="utf-8",
    )
    bad = settings.load(app_dir)
    assert bad.sa3_license_accepted is False
    assert bad.sa3_license_accepted_at == ""


def test_license_info_reads_lazily_from_stableaudio3_settings(fake_sa3):
    info = license_dialog.license_info()
    assert info["name"] == "Stability AI Community License"
    assert info["license_url"] == "https://stability.ai/license"
    assert info["register_url"] == "https://stability.ai/community-license"
    assert info["gemma_url"] == "https://ai.google.dev/gemma/terms"
    assert "Powered by Stability AI" in info["notice_text"]

    fake_sa3["settings"].LICENSE_URL = "https://example.test/sa3-license"
    assert license_dialog.license_info()["license_url"] == "https://example.test/sa3-license"


# ---- 2. runconfig.py unit tests ---------------------------------------------------------------------------------

@pytest.mark.parametrize("variant,max_sec", [
    ("small-music-base", 120.7),
    ("small-sfx-base", 120.7),
    ("medium-base", 380.4),
])
@pytest.mark.parametrize("adapter", ["lora", "dora-rows"])
def test_runconfig_stableaudio3_keys_and_license_gate(tmp_path, env, variant, max_sec, adapter):
    st = env["state"]
    form = make_form(
        tmp_path,
        family="stableaudio3",
        variant=variant,
        adapter=adapter,
        rank=16,
        alpha=16.0,
        max_seconds=max_sec,
        audio_source="instrumental",
        loudness_lufs=-14.0,
    )
    # With settings.sa3_license_accepted False, license_accepted in config is always False even if form asks for True.
    st.settings.sa3_license_accepted = False
    form["license_accepted"] = True
    errors, cfg = rc.validate(form)
    assert errors == [] and cfg is not None
    assert cfg["family"] == "stableaudio3"
    assert list(cfg["model"]) == [
        "variant", "adapter", "rank", "alpha", "max_seconds", "audio_source", "loudness_lufs", "license_accepted"
    ]
    assert cfg["model"] == {
        "variant": variant,
        "adapter": adapter,
        "rank": 16,
        "alpha": 16.0,
        "max_seconds": max_sec,
        "audio_source": "instrumental",
        "loudness_lufs": -14.0,
        "license_accepted": False,
    }

    # Once the setting is accepted, license_accepted in the run config becomes True.
    license_dialog.accept_sa3_license(st)
    errors, cfg_accepted = rc.validate(form, hf_cache_dir=" D:/hf ")
    assert errors == [] and cfg_accepted is not None
    assert cfg_accepted["model"]["license_accepted"] is True
    assert cfg_accepted["model"]["hf_cache_dir"] == "D:/hf"


@pytest.mark.parametrize("over,needle", [
    ({"variant": "base"}, "variant"),
    ({"variant": "small-music-tuned"}, "variant"),
    ({"adapter": "lokr"}, "adapter"),
    ({"adapter": "lora-xs"}, "adapter"),
    ({"rank": 0}, "rank"),
    ({"alpha": 0}, "alpha"),
    ({"max_seconds": 0}, "max_seconds"),
    ({"variant": "small-music-base", "max_seconds": 121.0}, "120.7"),
    ({"variant": "small-sfx-base", "max_seconds": 200.0}, "120.7"),
    ({"variant": "medium-base", "max_seconds": 381.0}, "380.4"),
    ({"audio_source": "vocals"}, "audio_source"),
    ({"loudness_lufs": -1.0}, "loudness_lufs"),
    ({"license_accepted": "yes"}, "license_accepted"),
])
def test_runconfig_stableaudio3_rejects_invalid_fields(tmp_path, over, needle):
    base = {
        "family": "stableaudio3",
        "variant": "small-music-base",
        "adapter": "lora",
        "rank": 16,
        "alpha": 16.0,
        "max_seconds": 30.0,
    }
    base.update(over)
    errors, _ = rc.validate(make_form(tmp_path, **base))
    assert errors and any(needle.lower() in e.lower() for e in errors), errors


def test_runconfig_validate_config_rejects_unknown_sa3_model_keys(tmp_path):
    cfg = rc.to_config(make_form(tmp_path, family="stableaudio3", variant="small-music-base", rank=16, alpha=16.0))
    cfg["model"]["lokr_factor"] = 8
    errors = rc.validate_config(cfg)
    assert any("unknown model keys" in e for e in errors), errors


def test_recommend_stableaudio3_variants_and_gpu_sizes():
    small_gpu_rec = rc.recommend(16.0, 5, "small-music-base", family="stableaudio3")
    assert small_gpu_rec["family"] == "stableaudio3"
    assert small_gpu_rec["variant"] == "small-music-base"
    assert small_gpu_rec["adapter"] == "lora"
    assert small_gpu_rec["rank"] == 16 and small_gpu_rec["alpha"] == 16.0
    assert small_gpu_rec["max_seconds"] == 30.0

    large_small = rc.recommend(32.0, 5, "small-sfx-base", family="stableaudio3")
    assert large_small["variant"] == "small-sfx-base"
    assert large_small["max_seconds"] == 120.7

    large_med = rc.recommend(32.0, 5, "medium-base", family="stableaudio3")
    assert large_med["variant"] == "medium-base"
    assert large_med["max_seconds"] == 380.4


# ---- 3. race.py family validation unit tests --------------------------------------------------------------------

def test_race_validates_through_chosen_family(tmp_path):
    # Stable Audio 3 adapter race allows lora and dora-rows, never lokr.
    assert race.parse_values("adapter", "lora, dora-rows", family="stableaudio3") == [
        {"adapter": "lora", "lr": None},
        {"adapter": "dora-rows", "lr": None},
    ]
    assert race.parse_values("adapter", "lora@1e-4, dora-rows@5e-5", family="stableaudio3") == [
        {"adapter": "lora", "lr": 1e-4},
        {"adapter": "dora-rows", "lr": 5e-5},
    ]
    with pytest.raises(ValueError, match="not an adapter"):
        race.parse_values("adapter", "lora, lokr", family="stableaudio3")
    with pytest.raises(ValueError, match="not an adapter"):
        race.parse_values("adapter", "lora, lokr@1e-3", family="stableaudio3")

    # ACE-Step 1.5 rejects dora-rows as an adapter name.
    with pytest.raises(ValueError, match="not an adapter"):
        race.parse_values("adapter", "lora, dora-rows", family="acestep15")

    sa3_base = {
        "family": "stableaudio3",
        "dataset": str(tmp_path / "ds"),
        "output_dir": str(tmp_path / "sa3-race"),
        "name": "sa3-race",
        "model": {"variant": "small-music-base", "adapter": "lora", "rank": 16, "alpha": 16.0, "max_seconds": 30.0},
        "train": {"steps": 100, "lr": 1e-4, "timestep_mode": "reference"},
        "samples": {"every": 25},
        "probes": {"seeds": [42, 7], "held_out": None, "scores": ["clap"]},
    }

    with pytest.raises(ValueError, match="not an adapter"):
        race.apply_setting(sa3_base, "adapter", "lokr")
    with pytest.raises(ValueError, match="120.7"):
        race.apply_setting(sa3_base, "max_seconds", 200.0)
    with pytest.raises(ValueError, match="120.7"):
        race.make_race(tmp_path, "bad-crop", "max_seconds", [30, 200], sa3_base)
    assert not (tmp_path / "bad-crop").exists()

    vals = race.parse_values("adapter", "lora, dora-rows@5e-5", family="stableaudio3")
    race_dir = race.make_race(tmp_path, "sa3-race", "adapter", vals, sa3_base)
    data = race.read_race(race_dir)
    assert data is not None
    assert [r["name"] for r in data["runs"]] == ["sa3-race-adapter-lora", "sa3-race-adapter-dora-rows-5e-05"]
    cfg0 = yaml.safe_load((Path(data["runs"][0]["job_dir"]) / "config.yaml").read_text(encoding="utf-8"))
    cfg1 = yaml.safe_load((Path(data["runs"][1]["job_dir"]) / "config.yaml").read_text(encoding="utf-8"))
    assert cfg0["family"] == "stableaudio3" and cfg0["model"]["adapter"] == "lora" and cfg0["train"]["lr"] == 1e-4
    assert cfg1["family"] == "stableaudio3" and cfg1["model"]["adapter"] == "dora-rows" and cfg1["train"]["lr"] == 5e-5


# ---- 4. NiceGUI user simulation: Train page, Licence dialog, Wizard, Monitor and Compare ------------------------

async def test_train_page_sa3_license_dialog_cancel_and_accept_and_model_card(env):
    st = env["state"]
    out_root = env["app"] / "output"
    st.form.update(dataset=str(env["ds"]), output_root=str(out_root), name="sa3-run")

    async with simulate() as user:
        await user.open("/train")
        family_toggle = next(iter(user.find(marker="family").elements))
        assert family_toggle.value == "acestep15"

        # 1. Choosing Stable Audio 3 when sa3_license_accepted is False opens the summary dialog.
        family_toggle.set_value("stableaudio3")
        await user.should_see("Stable Audio 3 licence summary", retries=30)
        await user.should_see("free for research and non-commercial use")
        await user.should_see("below US$1M annual revenue after registering with Stability")
        await user.should_see("A LoRA you share counts as a derivative")
        await user.should_see("Gemma Terms of Use")

        lic_link = next(iter(user.find(marker="sa3-license-link").elements))
        reg_link = next(iter(user.find(marker="sa3-register-link").elements))
        gemma_link = next(iter(user.find(marker="sa3-gemma-link").elements))
        assert lic_link._props.get("href") == "https://stability.ai/license"
        assert reg_link._props.get("href") == "https://stability.ai/community-license"
        assert gemma_link._props.get("href") == "https://ai.google.dev/gemma/terms"

        accept_btn = next(iter(user.find(marker="sa3-license-accept").elements))
        cancel_btn = next(iter(user.find(marker="sa3-license-cancel").elements))
        assert "rz-secondary" not in accept_btn.classes
        assert "rz-secondary" in cancel_btn.classes

        # 2. Clicking Cancel keeps ACE-Step 1.5 chosen and leaves sa3_license_accepted False.
        user.find(marker="sa3-license-cancel").click()
        assert await wait_until(lambda: family_toggle.value == "acestep15")
        assert st.settings.sa3_license_accepted is False
        assert st.form["family"] == "acestep15"
        await user.should_not_see("Powered by Stability AI")

        # 3. Choosing Stable Audio 3 again and clicking I accept saves the setting with date and switches to SA3.
        family_toggle.set_value("stableaudio3")
        await user.should_see("Stable Audio 3 licence summary", retries=30)
        user.find(marker="sa3-license-accept").click()
        assert await wait_until(lambda: st.settings.sa3_license_accepted is True)
        assert st.settings.sa3_license_accepted_at == date.today().isoformat()
        assert settings.load(env["app"]).sa3_license_accepted is True
        assert settings.load(env["app"]).sa3_license_accepted_at == date.today().isoformat()

        # 4. Model card updates for Stable Audio 3.
        await user.should_see("Powered by Stability AI", retries=30)
        await user.should_see(
            "Stable Audio 3 makes instrumental music and sound effects; lyrics are not used. "
            "In ComfyUI, DoRA files load exactly on the base model they were trained on and closely on the tuned models."
        )
        model_lic_link = next(iter(user.find(marker="sa3-model-license-link").elements))
        assert model_lic_link._props.get("href") == "https://stability.ai/license"

        variant_sel = next(iter(user.find(marker="variant").elements))
        assert variant_sel.options == {
            "small-music-base": "Small (music)",
            "small-sfx-base": "Small (sound effects)",
            "medium-base": "Medium",
        }
        assert variant_sel.value == "small-music-base"

        adapter_sel = next(iter(user.find(marker="adapter").elements))
        assert adapter_sel.options == {"lora": "LoRA", "dora-rows": "DoRA (rows)"}

        # Rank and Alpha stay visible for both LoRA and DoRA (rows); Train on and Loudness target are kept.
        rank_el = next(iter(user.find(marker="rank").elements))
        alpha_el = next(iter(user.find(marker="alpha").elements))
        audio_src_el = next(iter(user.find(marker="audio-source").elements))
        lufs_el = next(iter(user.find(marker="loudness-lufs").elements))
        assert rank_el.visible and alpha_el.visible and audio_src_el.visible and lufs_el.visible

        # Hidden for Stable Audio 3: LoKr factor, DoRA checkbox, int8 Base weights, XL/int8/adapter/lyrics hints.
        for hidden_marker in ("dora", "lokr-factor", "base-precision", "xl-hint", "adapter-hint", "int8-hint",
                              "lr-lokr-hint", "lyrics-hint"):
            await user.should_not_see(marker=hidden_marker)
        await user.should_not_see("LoKr factor")
        await user.should_not_see("int8 stores the base model in about half the memory")
        await user.should_not_see("XL: about 4B parameters")

        # Switch to Medium and DoRA (rows): crop length limit rises to 380.4 s and YAML config matches.
        crop_el = next(iter(user.find(marker="max-seconds").elements))
        assert crop_el.max == pytest.approx(120.7)
        variant_sel.set_value("medium-base")
        adapter_sel.set_value("dora-rows")
        assert crop_el.max == pytest.approx(380.4)
        assert rank_el.visible and alpha_el.visible

        code = next(iter(user.find(kind=ui.code).elements))
        cfg = yaml.safe_load(code._props["content"])
        assert cfg["family"] == "stableaudio3"
        assert cfg["model"] == {
            "variant": "medium-base",
            "adapter": "dora-rows",
            "rank": 16,
            "alpha": 16.0,
            "max_seconds": 30.0,
            "audio_source": "mix",
            "loudness_lufs": None,
            "license_accepted": True,
        }

        # Race on Stable Audio 3 refuses lokr and accepts lora, dora-rows.
        race_sel = next(iter(user.find(marker="race-setting").elements))
        race_sel.set_value("adapter")
        race_vals = next(iter(user.find(marker="race-values").elements))
        race_vals.set_value("lora, lokr@1e-3")
        user.find(marker="start-race").click()
        await user.should_see("not an adapter")
        assert not st.race.started_dirs

        race_vals.set_value("lora, dora-rows@5e-5")
        user.find(marker="start-race").click()
        assert st.race.started_dirs == [out_root / "sa3-run"]


async def test_wizard_page_offers_stableaudio3_and_creates_run(env):
    st = env["state"]
    st.dataset_dir = str(env["ds"])
    st.gpu_loaded = True
    st.gpu = {"name": "RTX 5090", "gb": 32.0}

    async with simulate() as user:
        await user.open("/wizard")
        await user.should_see("1 songs", retries=50)
        fam_toggle = next(iter(user.find(marker="wizard-family").elements))
        assert fam_toggle.value == "acestep15"

        # Cancel in licence dialog keeps ACE-Step 1.5 on the Wizard too.
        fam_toggle.set_value("stableaudio3")
        await user.should_see("Stable Audio 3 licence summary", retries=30)
        user.find(marker="sa3-license-cancel").click()
        assert await wait_until(lambda: fam_toggle.value == "acestep15")
        assert st.settings.sa3_license_accepted is False

        # Accept in licence dialog switches the Wizard to Stable Audio 3.
        fam_toggle.set_value("stableaudio3")
        await user.should_see("Stable Audio 3 licence summary", retries=30)
        user.find(marker="sa3-license-accept").click()
        assert await wait_until(lambda: st.settings.sa3_license_accepted is True)
        await user.should_see("Powered by Stability AI", retries=30)

        radio = next(iter(user.find(marker="wizard-variant").elements))
        assert radio.options == {
            "small-music-base": "Small (music)",
            "small-sfx-base": "Small (sound effects)",
            "medium-base": "Medium",
        }
        radio.set_value("small-sfx-base")
        user.find(kind=ui.button, content="Create run").click()
        assert st.form["family"] == "stableaudio3"
        assert st.form["variant"] == "small-sfx-base"
        assert st.form["rank"] == 16 and st.form["alpha"] == 16.0
        assert st.form["max_seconds"] == pytest.approx(120.7)
        assert st.form["license_accepted"] is True


async def test_monitor_and_compare_list_sa3_exports_and_keep_results(env, monkeypatch):
    run_dir = env["app"] / "output" / "sa3-done"
    run_dir.mkdir(parents=True)
    for fname in ("sa3-done.safetensors", "sa3-done_sa3.safetensors", "sa3-done.NOTICE.txt", "sa3-done.LICENSE.md"):
        (run_dir / fname).write_bytes(b"ok")
    (run_dir / "status.json").write_text(json.dumps({
        "state": "done", "step": 50, "steps": 50, "loss": 0.3, "losses": [[1, 0.8], [50, 0.3]],
        "checkpoints": ["checkpoints/checkpoint-000050"],
        "exports": {
            "lora": "sa3-done.safetensors",
            "sa3_lora": "sa3-done_sa3.safetensors",
            "notice": "sa3-done.NOTICE.txt",
            "license": "sa3-done.LICENSE.md",
        },
        "started": 1.0, "updated": 2.0,
    }), encoding="utf-8")
    env["state"].monitor_job = str(run_dir)

    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("LoRA: sa3-done.safetensors", retries=50)
        await user.should_see("Stable Audio 3 LoRA: sa3-done_sa3.safetensors")
        await user.should_see("Notice: sa3-done.NOTICE.txt")
        await user.should_see("Licence: sa3-done.LICENSE.md")

    # Compare page Keep this one shows all four Stable Audio 3 exported files.
    root = env["app"] / "output"
    for name in ("sa3-a", "sa3-b"):
        rdir = root / name
        wav = "samples/step-000100/p1_s1.wav"
        make_wav(rdir / wav, seconds=1.0)
        ckpt = rdir / "checkpoints" / "checkpoint-000100"
        ckpt.mkdir(parents=True)
        (ckpt / "state.json").write_text("{}", encoding="utf-8")
        (rdir / "status.json").write_text(json.dumps({
            "state": "done", "step": 100, "steps": 100, "started": 1.0, "updated": 2.0,
            "scores": [{"step": 100, "probe": "p1", "probe_id": "p1", "seed": 1, "path": wav,
                        "style_train": 0.7, "style_held_out": 0.5, "prompt_match": 0.6, "from_start": 0.8, "wer": None}],
            "probe_summary": [{"step": 100, "drift": 0.05, "drift_spread": 0.01, "held_out": 0.5,
                               "held_out_spread": 0.02, "wer_change": None, "wer_change_spread": None,
                               "pq": 7.0, "pq_spread": 0.1, "checkpoint": "checkpoints/checkpoint-000100"}],
        }), encoding="utf-8")
    votes.record(root, {"run": "sa3-a", "step": 100}, {"run": "sa3-b", "step": 100}, "p1", 1, "a", blind=True)

    script = env["tmp"] / "fake_export_sa3.py"
    script.write_text(
        "import json, sys\n"
        "base = sys.argv[1] + '/sa3-a-chosen'\n"
        "print(json.dumps({\n"
        "    'lora': base + '.safetensors',\n"
        "    'sa3_lora': base + '_sa3.safetensors',\n"
        "    'notice': base + '.NOTICE.txt',\n"
        "    'license': base + '.LICENSE.md',\n"
        "    'step': 100,\n"
        "}))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(state, "active_run", lambda _st: (None, False), raising=False)

    async with simulate() as user:
        await user.open("/compare")
        cp = sys.modules["rulzmusic.webui.compare_page"]
        monkeypatch.setattr(cp, "export_command", lambda r_dir, step: [sys.executable, str(script), str(r_dir)])
        await user.should_see("Wins 1  Losses 0  Ties 0", retries=50)
        user.find(marker="keep-sa3-a-100").click()
        await user.should_see("sa3-a-chosen_sa3.safetensors", retries=100)
        note = next(iter(user.find(marker="keep-note-sa3-a-100").elements))
        for expected in ("sa3-a-chosen.safetensors", "sa3-a-chosen_sa3.safetensors",
                         "sa3-a-chosen.NOTICE.txt", "sa3-a-chosen.LICENSE.md"):
            assert expected in note.text


# ---- 5. YuE2 in the WebUI --------------------------------------------------------------------------------------

def test_runconfig_yue2_model_block_and_validation(env):
    form = dict(rc.form_defaults(), family="yue2", dataset=str(env["ds"]), output_root=str(env["app"] / "out"),
                name="yue2-run", license_accepted=True, timestep_mode="reference", **rc.YUE2_DEFAULTS)
    cfg = rc.to_config(form)
    assert cfg["family"] == "yue2"
    assert cfg["model"] == {"rank": 16, "alpha": 16.0, "max_seconds": 60.0,
                            "gradient_checkpointing": bool(form.get("gradient_checkpointing")),
                            "audio_source": form.get("audio_source") or "mix", "license_accepted": True}
    assert cfg["train"]["timestep_mode"] == "logit_normal"
    assert rc.validate_config(cfg) == []
    bad = dict(cfg, model=dict(cfg["model"], experts="all"))
    assert any("experts" in e for e in rc.validate_config(bad))
    with pytest.raises(ValueError, match="license_accepted"):
        rc.to_config(dict(form, license_accepted="yes"))


async def test_train_page_yue2_notice_cancel_and_accept(env):
    st = env["state"]
    st.form.update(dataset=str(env["ds"]), output_root=str(env["app"] / "output"), name="yue2-run")

    async with simulate() as user:
        await user.open("/train")
        family_toggle = next(iter(user.find(marker="family").elements))
        assert family_toggle.value == "acestep15"

        family_toggle.set_value("yue2")
        await user.should_see("YuE2 is non-commercial", retries=30)
        user.find(marker="yue2-cancel").click()
        assert await wait_until(lambda: family_toggle.value == "acestep15")
        assert st.form["family"] == "acestep15"

        family_toggle.set_value("yue2")
        await user.should_see("YuE2 is non-commercial", retries=30)
        user.find(marker="yue2-accept").click()
        assert await wait_until(lambda: st.form["family"] == "yue2")
        assert st.form["license_accepted"] is True
        assert st.form["variant"] == "3b" and st.form["adapter"] == "lora"
        assert st.form["rank"] == 16 and st.form["max_seconds"] == 60.0
        await user.should_see(marker="yue2-hint")

        # Back to ACE-Step 1.5 drops the YuE2 acceptance and its variant.
        family_toggle.set_value("acestep15")
        assert await wait_until(lambda: st.form["family"] == "acestep15")
        assert st.form["license_accepted"] is False
        assert st.form["variant"] == "base"


def test_runconfig_heartmula_model_block(env):
    form = dict(rc.form_defaults(), family="heartmula", dataset=str(env["ds"]), output_root=str(env["app"] / "out"),
                name="heart-run", **rc.HEARTMULA_DEFAULTS)
    cfg = rc.to_config(form)
    assert cfg["family"] == "heartmula"
    assert cfg["model"] == {"rank": 16, "alpha": 16.0, "max_seconds": 120.0,
                            "gradient_checkpointing": bool(form.get("gradient_checkpointing")),
                            "audio_source": form.get("audio_source") or "mix"}
    assert cfg["train"]["caption_dropout"] == 0.1
    assert rc.validate_config(cfg) == []
    assert any("parts" in e for e in rc.validate_config(dict(cfg, model=dict(cfg["model"], parts="all"))))


async def test_train_page_heartmula_choice(env):
    st = env["state"]
    st.form.update(dataset=str(env["ds"]), output_root=str(env["app"] / "output"), name="heart-run")

    async with simulate() as user:
        await user.open("/train")
        family_toggle = next(iter(user.find(marker="family").elements))
        family_toggle.set_value("heartmula")
        assert await wait_until(lambda: st.form["family"] == "heartmula")
        assert st.form["variant"] == "3b" and st.form["adapter"] == "lora" and st.form["max_seconds"] == 120.0
        await user.should_see(marker="heartmula-hint")
        family_toggle.set_value("acestep15")
        assert await wait_until(lambda: st.form["family"] == "acestep15")
        assert st.form["variant"] == "base"
