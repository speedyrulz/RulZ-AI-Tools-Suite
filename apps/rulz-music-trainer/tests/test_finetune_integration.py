"""M10 integration: a full fine-tune through rulzmusic.train.run with a fake stage (no model weights), the refusals, the
delta continuation, the Stage defaults and the extract_finetune command line."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from fakes import FakeFlowStage
from rulzmusic import extract_finetune
from rulzmusic import train as cli
from rulzmusic.common import finetune as F
from rulzmusic.core.stage import Stage

SLOTS = [("net", "0"), ("net", "2")]  # the fake net's two Linear layers: 8 -> 64 (512 weights), 64 -> 4 (256)
TWO_WINDOWS_GB = 7000 / 2 ** 30  # 12 bytes a weight: the 512-weight layer fits (6144 B), both layers (9216 B) do not


class FtStage(FakeFlowStage):
    """The fake flow stage with the four fine-tune methods: LoRA files "<name>-ft-r<rank>.safetensors"."""

    family_name = "fake"

    def __init__(self, fingerprint="sha256:fake-bf16", supported=True):
        super().__init__()
        self.fingerprint, self.supported = fingerprint, supported
        self.nets, self.exports, self.loaded_cfg = None, [], None

    def build_cache(self, item):
        g = torch.Generator().manual_seed(len(item["caption"]) + 7)
        return {"latents": torch.randn(20, self.channels, generator=g), "cond": torch.randn(self.cond_dim, generator=g),
                "song_length": 20}

    def load_trainable(self, cfg):
        self.loaded_cfg = cfg
        self.nets = super().load_trainable(cfg)
        return self.nets

    def finetune_supported(self):
        return self.supported

    def finetune_targets(self, nets):
        return nets, list(SLOTS), F.DeltaIdentity("fake", "v1", self.fingerprint)

    def finetune_reserve_bytes(self, cfg):
        return 1 << 20

    def finetune_export(self, factors, out_dir, name, *, step, final, partial, meta):
        out = []
        for rank, per_slot in factors.items():
            stem = f"{name}-ft-r{rank}" if final else f"{name}-ft-step{step:06d}-r{rank}"
            path = Path(out_dir) / f"{stem}.safetensors"
            tensors = {}
            for (root, layer), f in per_slot.items():
                tensors[f"{root}.{layer}.down"], tensors[f"{root}.{layer}.up"] = f.down.contiguous(), f.up.contiguous()
            save_file(tensors, str(path), metadata={"step": str(step), "final": str(final), "partial": str(partial),
                                                    **{k: str(v) for k, v in meta.items()}})
            self.exports.append(path)
            out.append(path)
        return out


def _songs(tmp_path, n=3):
    for i in range(n):
        d = tmp_path / "data"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"s{i}.wav").write_bytes(b"RIFF fake")
        (d / f"s{i}.caption.txt").write_text("x" * (i + 1), encoding="utf-8")


def _cfg(tmp_path, steps=6, finetune=None, out="job", train=None, **extra):
    return cli.RunConfig.from_dict({
        "family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(tmp_path / out), "name": "test",
        "train": {"steps": steps, "batch_size": 2, "seed": 1, "timestep_mode": "uniform", **(train or {})},
        "finetune": {"enabled": True, "extract_ranks": [2, 4], **(finetune or {})} if finetune is not False else None,
        **extra})


def _factory(stage, variant="v1"):
    family = SimpleNamespace(settings=SimpleNamespace(variant=variant))
    return lambda c: (family, stage)


def _status(tmp_path, out="job"):
    return json.loads((tmp_path / out / "status.json").read_text(encoding="utf-8"))


def _run(tmp_path, stage, **kw):
    out = kw.get("out", "job")
    return cli.run(_cfg(tmp_path, **kw), family_factory=_factory(stage), job_dir=tmp_path / out)


# ---------------------------------------------------------------- the run
def test_single_window_run_writes_delta_and_exports_and_no_checkpoints(tmp_path):
    _songs(tmp_path)
    stage = FtStage()
    written = _run(tmp_path, stage, steps=6)
    job = tmp_path / "job"
    assert not list(job.rglob("checkpoint-*")) and not (job / "checkpoints").exists()  # none in this mode
    assert (job / "finetune-delta.safetensors").is_file()
    assert sorted(p.name for p in job.glob("*-ft-r*.safetensors")) == ["test-ft-r2.safetensors", "test-ft-r4.safetensors"]
    assert written["checkpoints"] == [] and written["stopped"] is False and written["final_loss"] is not None
    status = _status(tmp_path)
    assert status["state"] == "done" and status["step"] == 6 and status["checkpoints"] == []
    assert status["lr"] == pytest.approx(1e-5)  # the fine-tune default, the run set none
    assert status["exports"]["delta"] == "finetune-delta.safetensors"
    assert status["exports"]["test-ft-r4.safetensors"] == "test-ft-r4.safetensors"
    ft = status["finetune"]
    assert ft["mode"] == "full fine-tune" and ft["weights"] == 768 and ft["layers"] == 2 and ft["windows"] == 1
    assert ft["window_steps"] is None and ft["optimizer_resets"] == 0 and ft["partial"] is False
    assert ft["extract_ranks"] == [2, 4] and ft["delta"] == "finetune-delta.safetensors" and ft["saves"] == 1
    assert ft["bytes_per_weight"] == 12 and ft["free_gb"] is None and ft["reserve_gb"] == 0.001
    # the stage loaded frozen, told it is a fine-tune; the LoRA files hold the factors of the delta
    assert stage.loaded_cfg["finetune"]["enabled"] is True
    meta = F.read_delta_metadata(job / "finetune-delta.safetensors")
    assert meta["family"] == "fake" and meta["name"] == "test" and meta["step"] == "6" and meta["final"] == "true"
    assert json.loads(meta["model"]) == {}
    lora = load_file(str(job / "test-ft-r4.safetensors"))
    assert lora["net.0.down"].shape == (4, 8) and lora["net.0.up"].shape == (64, 4)
    assert lora["net.2.down"].shape == (4, 64) and lora["net.2.up"].shape == (4, 4)


def test_run_config_json_records_the_finetune_section(tmp_path):
    _songs(tmp_path)
    _run(tmp_path, FtStage(), steps=2)
    saved = json.loads((tmp_path / "job" / "run_config.json").read_text(encoding="utf-8"))
    assert saved["finetune"]["enabled"] is True and saved["finetune"]["extract_ranks"] == [2, 4]


def test_two_windows_rotate_and_a_cycle_end_is_not_partial(tmp_path):
    _songs(tmp_path)
    stage = FtStage()
    _run(tmp_path, stage, steps=50, finetune={"window_gb": TWO_WINDOWS_GB, "window_steps": 25})
    ft = _status(tmp_path)["finetune"]
    assert ft["windows"] == 2 and ft["window_layers"] == [1, 1] and ft["window_weights"] == [512, 256]
    assert ft["optimizer_resets"] == 1 and ft["window_steps"] == 25
    assert ft["partial"] is False and ft["active"] == 1 and ft["window_started_step"] == 25
    meta = F.read_delta_metadata(tmp_path / "job" / "finetune-delta.safetensors")
    assert meta["partial"] == "false"
    assert json.loads(meta["progress"])["rotations"] == 1


def test_a_run_ending_inside_a_cycle_is_labelled_partial(tmp_path):
    _songs(tmp_path)
    stage = FtStage()
    _run(tmp_path, stage, steps=60, finetune={"window_gb": TWO_WINDOWS_GB, "window_steps": 25})
    ft = _status(tmp_path)["finetune"]
    assert ft["partial"] is True and ft["optimizer_resets"] == 2
    lora = load_file(str(tmp_path / "job" / "test-ft-r2.safetensors"))
    assert lora and F.read_delta_metadata(tmp_path / "job" / "finetune-delta.safetensors")["partial"] == "true"
    assert stage.exports and all(p.name.startswith("test-ft-r") for p in stage.exports)
    from safetensors import safe_open

    with safe_open(str(stage.exports[-1]), "pt") as f:
        assert f.metadata()["partial"] == "True" and f.metadata()["final"] == "True"


def test_periodic_saves_are_named_by_step_and_the_final_one_is_not(tmp_path):
    _songs(tmp_path)
    _run(tmp_path, FtStage(), steps=6, train={"save_every": 3}, finetune={"extract_ranks": [2]})
    names = sorted(p.name for p in (tmp_path / "job").glob("*.safetensors"))
    assert "test-ft-step000003-r2.safetensors" in names and "test-ft-r2.safetensors" in names
    status = _status(tmp_path)
    assert status["finetune"]["saves"] == 2 and "test-ft-step000003-r2.safetensors" in status["exports"]


def test_a_stop_file_ends_the_run_saved_and_stopped(tmp_path):
    _songs(tmp_path)

    class StopsItself(FtStage):
        def make_example(self, cached, window, rng, drop_cond):
            if len(self.examples_seen) == 5:  # inside step 3 (two examples a step)
                (tmp_path / "job" / "STOP").write_bytes(b"")
            return super().make_example(cached, window, rng, drop_cond)

    written = _run(tmp_path, StopsItself(), steps=30)
    status = _status(tmp_path)
    assert written["stopped"] is True and status["state"] == "stopped" and status["step"] == 3
    assert (tmp_path / "job" / "finetune-delta.safetensors").is_file() and (tmp_path / "job" / "test-ft-r4.safetensors").is_file()
    assert F.read_delta_metadata(tmp_path / "job" / "finetune-delta.safetensors")["stopped"] == "true"


def test_continuing_from_a_delta_starts_from_it_and_a_wrong_base_is_refused(tmp_path):
    _songs(tmp_path)
    _run(tmp_path, FtStage(), steps=4)
    delta = str(tmp_path / "job" / "finetune-delta.safetensors")
    stage2 = FtStage()
    _run(tmp_path, stage2, steps=4, out="job2", finetune={"resume": delta})
    ft = _status(tmp_path, "job2")["finetune"]
    assert ft["continued_from"] == delta and ft["resumed_layers"] == 2
    steps = json.loads(F.read_delta_metadata(tmp_path / "job2" / "finetune-delta.safetensors")["progress"])["slot_steps"]
    assert set(steps.values()) == {8}  # the first run's 4 steps carry over
    with pytest.raises(F.FineTuneError, match="base_fingerprint"):
        _run(tmp_path, FtStage(fingerprint="sha256:other"), steps=2, out="job3", finetune={"resume": delta})
    assert _status(tmp_path, "job3")["state"] == "failed"
    assert not list((tmp_path / "job3").glob("*.safetensors"))  # nothing trained, nothing written


# ---------------------------------------------------------------- refusals
def test_resume_from_and_lora_options_are_refused_with_clear_messages(tmp_path):
    base = {"family": "fake", "dataset": "d", "output_dir": "o", "finetune": {"enabled": True}}
    with pytest.raises(ValueError, match="finetune.resume"):
        cli.RunConfig.from_dict({**base, "resume_from": "ckpt"})
    with pytest.raises(ValueError, match="lokr adapter"):
        cli.RunConfig.from_dict({**base, "model": {"adapter": "lokr"}})
    with pytest.raises(ValueError, match="DoRA"):
        cli.RunConfig.from_dict({**base, "model": {"dora": True}})
    with pytest.raises(ValueError, match="race"):
        cli.check_finetune_config(cli.RunConfig.from_dict(base), race=True)
    with pytest.raises(ValueError, match="window_steps"):
        cli.RunConfig.from_dict({**base, "finetune": {"enabled": True, "window_steps": 3}})
    with pytest.raises(ValueError, match="unknown finetune settings"):
        cli.RunConfig.from_dict({**base, "finetune": {"enabled": True, "rank": 8}})
    # off: nothing applies (a LoRA run keeps its options)
    cli.RunConfig.from_dict({**base, "finetune": {"enabled": False}, "resume_from": "ckpt",
                             "model": {"adapter": "lokr"}})
    assert cli.check_finetune_config(cli.RunConfig.from_dict({**base, "finetune": None})) is None


def test_a_refused_fine_tune_writes_no_run_folder(tmp_path):
    _songs(tmp_path)
    with pytest.raises(ValueError, match="lokr adapter"):
        cli.run(cli.RunConfig(family="fake", dataset=str(tmp_path / "data"), output_dir=str(tmp_path / "job"),
                              model={"adapter": "lokr"}, finetune={"enabled": True}),
                family_factory=_factory(FtStage()))
    assert not (tmp_path / "job").exists()


def test_a_family_without_a_fine_tune_is_refused_before_encoding(tmp_path):
    _songs(tmp_path)
    stage = FtStage(supported=False)
    stage.built = []
    with pytest.raises(ValueError, match="fake has no full fine-tune"):
        _run(tmp_path, stage, steps=2)
    assert _status(tmp_path)["state"] == "failed" and not (tmp_path / "data" / ".rulz_cache").exists()


def test_stage_defaults_say_no_fine_tune():
    class Plain(FakeFlowStage):
        pass

    s = Plain()
    assert s.finetune_supported() is False
    for call in (lambda: s.finetune_targets({}), lambda: s.finetune_reserve_bytes({}),
                 lambda: s.finetune_export({}, Path("."), "n", step=1, final=True, partial=False, meta={})):
        with pytest.raises(F.FineTuneError, match="Plain has no full fine-tune"):
            call()
    assert isinstance(s, Stage)


def test_check_reports_a_fine_tune_and_the_default_lr(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "datasets" / "ds").mkdir(parents=True)
    (tmp_path / "datasets" / "ds" / "a.wav").write_bytes(b"w")
    cfg = {"family": "acestep15", "dataset": "datasets/ds", "output_dir": "output/j1", "name": "j1",
           "model": {"variant": "base"}, "train": {"steps": 7}, "finetune": {"enabled": True}}
    (tmp_path / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    answer = cli.check_run_config(tmp_path / "config.yaml")
    assert answer["ok"] is True and answer["finetune"] is True
    cfg["resume_from"] = "x"
    (tmp_path / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    assert "finetune.resume" in cli.check_run_config(tmp_path / "config.yaml")["error"]
    loop = cli.LoopConfig.from_dict(cli.loop_settings(cli.RunConfig.from_dict({**cfg, "resume_from": None}),
                                                      cli.FinetuneConfig(enabled=True)))
    assert loop.lr == pytest.approx(1e-5) and Path(loop.output_dir) == Path("output/j1")


# ---------------------------------------------------------------- extract_finetune
def _delta_run(tmp_path):
    _songs(tmp_path)
    _run(tmp_path, FtStage(), steps=4, finetune={"extract_ranks": [2]})
    return tmp_path / "job" / "finetune-delta.safetensors"


def test_extract_cli_writes_the_ranks_from_a_delta_alone(tmp_path, capsys):
    delta = _delta_run(tmp_path)
    stage = FtStage()
    seen = []

    def factory(cfg):
        seen.append(cfg)
        return SimpleNamespace(), stage

    out = tmp_path / "more"
    assert extract_finetune.main([str(delta), "--rank", "1", "3", "--out", str(out)], stage_factory=factory) == 0
    printed = capsys.readouterr().out.split()
    assert sorted(Path(p).name for p in printed) == ["test-ft-r1.safetensors", "test-ft-r3.safetensors"]
    assert all(Path(p).is_file() for p in printed) and stage.nets is None  # no model weights were loaded
    assert seen[0].family == "fake" and seen[0].model["variant"] == "v1" and seen[0].name == "test"
    assert load_file(printed[1])["net.0.down"].shape[0] in (1, 3)


def test_extract_never_turns_a_name_into_a_path(tmp_path, caplog):
    delta = _delta_run(tmp_path)
    stage = FtStage()

    def factory(cfg):
        return SimpleNamespace(), stage

    with pytest.raises(F.FineTuneError, match="plain file name"):
        extract_finetune.extract(delta, [1], tmp_path / "out", name="../escape", stage_factory=factory)
    meta = extract_finetune.read_delta_metadata(delta)
    cfg = extract_finetune.config_for({**meta, "name": "../../evil"}, tmp_path / "out")
    assert cfg.name == "lora"  # a hostile run name in a shared delta falls back to a plain stem
    assert extract_finetune.config_for({**meta, "name": "my-run.v2"}, tmp_path / "out").name == "my-run.v2"


def test_extract_cli_uses_a_config_and_refuses_other_files_and_variants(tmp_path, capsys):
    delta = _delta_run(tmp_path)
    stage = FtStage()
    factory = lambda cfg: (SimpleNamespace(), stage)  # noqa: E731
    cfg_file = tmp_path / "other.yaml"
    cfg_file.write_text(json.dumps({"family": "fake", "dataset": "d", "output_dir": "o", "name": "mine",
                                    "model": {"variant": "v1"}}), encoding="utf-8")
    assert extract_finetune.main([str(delta), "--config", str(cfg_file), "--out", str(tmp_path / "o")],
                                 stage_factory=factory) == 0
    assert (tmp_path / "o" / "mine-ft-r64.safetensors").is_file()  # default rank 64 (capped per layer by the factors)
    cfg_file.write_text(json.dumps({"family": "fake", "dataset": "d", "output_dir": "o",
                                    "model": {"variant": "v2"}}), encoding="utf-8")
    assert extract_finetune.main([str(delta), "--config", str(cfg_file)], stage_factory=factory) == 1
    not_delta = tmp_path / "x.safetensors"
    save_file({"a": torch.zeros(1)}, str(not_delta))
    assert extract_finetune.main([str(not_delta)], stage_factory=factory) == 1
    assert extract_finetune.main([str(tmp_path / "missing.safetensors")], stage_factory=factory) == 1
    unsupported = FtStage(supported=False)
    assert extract_finetune.main([str(delta)], stage_factory=lambda c: (SimpleNamespace(), unsupported)) == 1


def test_extract_uses_the_run_configs_local_model_folder_beside_the_delta(tmp_path, capsys):
    _songs(tmp_path)
    _run(tmp_path, FtStage(), steps=4, finetune={"extract_ranks": [2]}, model={"model_dir": "L:/sa3", "variant": "v1"})
    delta = tmp_path / "job" / "finetune-delta.safetensors"
    assert "model_dir" not in json.loads(F.read_delta_metadata(delta)["model"])  # no local paths in a shareable file
    seen = []

    def factory(cfg):
        seen.append(cfg)
        return SimpleNamespace(), FtStage()

    assert extract_finetune.main([str(delta), "--rank", "1", "--out", str(tmp_path / "o")], stage_factory=factory) == 0
    assert seen[0].model["model_dir"] == "L:/sa3" and seen[0].model["variant"] == "v1" and seen[0].name == "test"
    # a delta copied elsewhere has no run_config.json beside it: metadata only
    moved = tmp_path / "moved"
    moved.mkdir()
    (moved / delta.name).write_bytes(delta.read_bytes())
    assert extract_finetune.main([str(moved / delta.name), "--rank", "1", "--out", str(moved)], stage_factory=factory) == 0
    assert "model_dir" not in seen[1].model
    # another family's or variant's run_config.json beside the delta is not borrowed from
    for other in ({"family": "other", "model": {"model_dir": "X"}}, {"family": "fake", "model": {"model_dir": "X", "variant": "v9"}}):
        (moved / "run_config.json").write_text(json.dumps(other), encoding="utf-8")
        assert extract_finetune.main([str(moved / delta.name), "--rank", "1", "--out", str(moved)], stage_factory=factory) == 0
        assert "model_dir" not in seen[-1].model
    (moved / "run_config.json").write_text("{not json", encoding="utf-8")
    assert extract_finetune.main([str(moved / delta.name), "--rank", "1", "--out", str(moved)], stage_factory=factory) == 0


# ---------------------------------------------------------------- a run that raises
class _Boom(FtStage):
    """Raises in the fourth example of a step (the loop then saves what it has); `early` raises while encoding."""

    def __init__(self, early=False):
        super().__init__()
        self.early = early

    def build_cache(self, item):
        if self.early:
            raise RuntimeError("boom")
        return super().build_cache(item)

    def make_example(self, cached, window, rng, drop_cond):
        if len(self.examples_seen) == 4:
            raise RuntimeError("boom")
        return super().make_example(cached, window, rng, drop_cond)


def test_a_failed_fine_tune_records_the_delta_the_loop_saved_and_leaves_it_alone(tmp_path):
    _songs(tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        _run(tmp_path, _Boom(), steps=30)
    delta = tmp_path / "job" / "finetune-delta.safetensors"
    status = _status(tmp_path)
    assert status["state"] == "failed" and status["error"] == "boom"
    assert status["finetune"]["delta_saved"] is True and status["finetune"]["delta"] == "finetune-delta.safetensors"
    assert status["exports"]["delta"] == "finetune-delta.safetensors"
    assert F.read_delta_metadata(delta)["family"] == "fake"  # the loop's file is intact, train.py did not touch it


def test_a_failed_fine_tune_without_a_delta_says_so_and_ignores_an_old_file(tmp_path):
    _songs(tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        _run(tmp_path, _Boom(early=True), steps=30)
    ft = _status(tmp_path)["finetune"]
    assert ft["delta_saved"] is False and ft["delta"] is None and "delta" not in (_status(tmp_path).get("exports") or {})
    (tmp_path / "job" / "finetune-delta.safetensors").write_bytes(b"old")  # left by an earlier run in this folder
    with pytest.raises(RuntimeError, match="boom"):
        _run(tmp_path, _Boom(early=True), steps=30)
    assert _status(tmp_path)["finetune"]["delta_saved"] is False
    assert (tmp_path / "job" / "finetune-delta.safetensors").read_bytes() == b"old"


@pytest.mark.parametrize("name", ["acestep15", "stableaudio3"])
def test_the_example_configs_parse_with_the_fine_tune_on(name):
    path = Path(__file__).resolve().parents[1] / "configs" / f"{name}-finetune-example.yaml"
    cfg = cli.RunConfig.from_yaml(path)
    ft = cli.check_finetune_config(cfg)
    assert ft is not None and ft.enabled and ft.extract_ranks == [64] and cfg.family == name
    assert "rank" not in cfg.model and "adapter" not in cfg.model
    loop = cli.LoopConfig.from_dict(cli.loop_settings(cfg, ft))
    assert loop.lr == pytest.approx(1e-5)


def test_the_delta_stores_the_licence_text_a_stage_offers(tmp_path):
    class Licensed(FtStage):
        def finetune_license_text(self):
            return "THE LICENCE"

    _songs(tmp_path)
    _run(tmp_path, Licensed(), steps=2)
    assert F.read_delta_metadata(tmp_path / "job" / "finetune-delta.safetensors")["license_text"] == "THE LICENCE"
    _run(tmp_path, FtStage(), steps=2, out="job2")  # a stage with nothing to store adds no key
    assert "license_text" not in F.read_delta_metadata(tmp_path / "job2" / "finetune-delta.safetensors")


def test_the_default_extract_stage_is_the_export_only_one(tmp_path):
    cfg = cli.RunConfig(family="nonesuch_family", dataset="-", output_dir=str(tmp_path))
    with pytest.raises(ValueError, match="unknown family"):
        extract_finetune.build_offline(cfg)
