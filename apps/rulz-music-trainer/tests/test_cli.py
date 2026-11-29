"""The command line: dataset scanning, ACE-Step sidecars, config checks, cache reuse and an end-to-end run with a fake
stage (no model weights)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fakes import FakeFlowStage  # noqa: F401  (also sets up sys.path)
from rulzmusic import train as cli
from rulzmusic.core.config import LoopConfig


def _song(folder: Path, name: str, caption: str = "", lyrics: str | None = None, meta: dict | None = None) -> Path:
    audio = folder / f"{name}.wav"
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"RIFF fake")
    if caption:
        (folder / f"{name}.caption.txt").write_text(caption, encoding="utf-8")
    if lyrics is not None:
        (folder / f"{name}.lyrics.txt").write_text(lyrics, encoding="utf-8")
    if meta is not None:
        (folder / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")
    return audio


class CliFakeStage(FakeFlowStage):
    """The fake flow stage, building its cache from a sidecar item and exporting a tiny file."""

    def __init__(self) -> None:
        super().__init__()
        self.built: list[str] = []
        self.released = False
        self.nets = None

    def build_cache(self, item):
        self.built.append(Path(item["audio_path"]).name)
        g = torch.Generator().manual_seed(len(item["caption"]) + 7)
        cond = torch.randn(self.cond_dim, generator=g)
        length = 20
        return {"latents": torch.randn(length, self.channels, generator=g), "cond": cond, "song_length": length}

    def release_encoders(self):
        self.released = True

    def load_trainable(self, cfg):
        self.nets = super().load_trainable(cfg)
        return self.nets

    def export(self, adapters=None, fmt="ace_peft", path=None, **metadata):
        from safetensors.torch import save_file

        save_file({k: v.detach().contiguous() for k, v in self.nets["net"].state_dict().items()}, str(path),
                  metadata={k: str(v) for k, v in metadata.items()})


def test_scan_skips_hidden_and_non_audio(tmp_path):
    _song(tmp_path, "a")
    _song(tmp_path / "sub", "b")
    _song(tmp_path / ".rulz_cache", "c")
    _song(tmp_path, ".hidden")
    (tmp_path / "notes.txt").write_text("x")
    names = [p.name for p in cli.scan_dataset(tmp_path)]
    assert names == ["a.wav", "b.wav"]


def test_sidecars_follow_ace_step_format(tmp_path):
    audio = _song(tmp_path, "song", caption="dreamy synth pop", lyrics="[Verse]\nla la",
                  meta={"caption": "from json", "bpm": 120, "keyscale": "C major", "timesignature": "4",
                        "language": "en", "lyrics": "json lyrics"})
    item = cli.read_sidecars(audio)
    assert item["caption"] == "dreamy synth pop"  # the caption file wins over the JSON
    assert item["lyrics"] == "[Verse]\nla la"
    assert item["bpm"] == 120 and item["keyscale"] == "C major" and item["language"] == "en"


def test_sidecars_accept_simpletuner_lyrics_and_utf16(tmp_path):
    audio = _song(tmp_path, "song")
    (tmp_path / "song.lyrics").write_bytes("café lyrics".encode("utf-16"))
    item = cli.read_sidecars(audio)
    assert item["lyrics"] == "café lyrics"
    assert item["caption"] == ""


def test_config_rejects_unknown_and_missing_keys():
    with pytest.raises(ValueError, match="unknown config keys"):
        cli.RunConfig.from_dict({"family": "acestep15", "dataset": "d", "output_dir": "o", "typo": 1})
    with pytest.raises(ValueError, match="missing config keys"):
        cli.RunConfig.from_dict({"family": "acestep15"})


def test_acestep15_needs_batch_size_one():
    cli.check_loop_for_family("acestep15", LoopConfig(batch_size=1, grad_accum=4))
    with pytest.raises(ValueError, match="batch_size 1"):
        cli.check_loop_for_family("acestep15", LoopConfig(batch_size=2))
    cli.check_loop_for_family("fake", LoopConfig(batch_size=2))


def _run(tmp_path, stage, steps=30, variant="v1"):
    cfg = cli.RunConfig.from_dict({
        "family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(tmp_path / "out"), "name": "test",
        "train": {"steps": steps, "lr": 3e-3, "batch_size": 2, "seed": 1, "timestep_mode": "uniform"},
    })
    family = SimpleNamespace(settings=SimpleNamespace(variant=variant))
    return cli.run(cfg, family_factory=lambda c: (family, stage))


def test_end_to_end_encodes_trains_exports_and_reuses_cache(tmp_path):
    for i in range(3):
        _song(tmp_path / "data", f"s{i}", caption="x" * (i + 1))
    stage = CliFakeStage()
    written = _run(tmp_path, stage)
    assert sorted(stage.built) == ["s0.wav", "s1.wav", "s2.wav"] and stage.released
    assert Path(written["lora"]).is_file() and written["checkpoints"]
    assert written["final_loss"] is not None

    again = CliFakeStage()
    _run(tmp_path, again, steps=2)
    assert again.built == []  # valid cache reused

    time.sleep(0.05)
    changed = tmp_path / "data" / "s1.wav"
    changed.write_bytes(b"RIFF changed")
    os.utime(changed, None)
    third = CliFakeStage()
    _run(tmp_path, third, steps=2)
    assert third.built == ["s1.wav"]  # only the newer audio file is encoded again


def test_changed_producer_invalidates_cache(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    _run(tmp_path, CliFakeStage(), steps=2)
    other_variant = CliFakeStage()
    _run(tmp_path, other_variant, steps=2, variant="v2")  # another variant gets its own manifest check
    assert other_variant.built == ["s0.wav"]


def test_empty_dataset_is_an_error(tmp_path):
    (tmp_path / "data").mkdir()
    with pytest.raises(ValueError, match="no audio files"):
        _run(tmp_path, CliFakeStage())


# ---- run folder: status.json, STOP, failures, rights

def _job_cfg(tmp_path, steps=6, **extra):
    return cli.RunConfig.from_dict({
        "family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(tmp_path / "job"), "name": "test",
        "train": {"steps": steps, "lr": 3e-3, "batch_size": 2, "seed": 1, "timestep_mode": "uniform",
                  "save_every": 2},
        **extra})


def _factory(stage, variant="v1"):
    family = SimpleNamespace(settings=SimpleNamespace(variant=variant))
    return lambda c: (family, stage)


def _status(tmp_path) -> dict:
    return json.loads((tmp_path / "job" / "status.json").read_text(encoding="utf-8"))


@pytest.fixture
def state_log(monkeypatch):
    """Every state the writer is put into, consecutive repeats dropped."""
    from rulzmusic.status import StatusWriter

    log: list[str] = []
    real = StatusWriter.set_state

    def spy(self, state, **fields):
        if not log or log[-1] != state:
            log.append(state)
        return real(self, state, **fields)

    monkeypatch.setattr(StatusWriter, "set_state", spy)
    return log


def test_job_dir_reports_every_state_and_the_final_status(tmp_path, state_log):
    for i in range(3):
        _song(tmp_path / "data", f"s{i}", caption="x" * (i + 1))
    stage = CliFakeStage()
    written = cli.run(_job_cfg(tmp_path), family_factory=_factory(stage), job_dir=tmp_path / "job")
    assert state_log == ["downloading", "encoding", "training", "exporting", "done"]
    status = _status(tmp_path)
    assert status["state"] == "done" and status["step"] == 6 and status["steps"] == 6
    assert status["job"] == "job" and status["error"] is None and status["eta_seconds"] == 0
    assert status["encode"] == {"done": 3, "total": 3}
    assert len(status["losses"]) == 6 and status["loss"] == status["losses"][-1][1]
    assert status["avg_loss"] is not None and status["lr"] == pytest.approx(3e-3)
    assert status["checkpoints"] == ["checkpoints/checkpoint-000002", "checkpoints/checkpoint-000004",
                                     "checkpoints/checkpoint-000006"]
    assert status["exports"] == {"lora": "test.safetensors"}
    assert (tmp_path / "job" / "test.safetensors").is_file() and written["stopped"] is False
    assert status["updated"] >= status["started"]


def test_encode_only_with_a_job_dir_ends_done(tmp_path, state_log):
    _song(tmp_path / "data", "s0", caption="a")
    cli.run(_job_cfg(tmp_path), encode_only=True, family_factory=_factory(CliFakeStage()), job_dir=tmp_path / "job")
    assert state_log == ["downloading", "encoding", "done"]
    assert _status(tmp_path)["encode"] == {"done": 1, "total": 1}


def test_the_cli_without_a_job_dir_writes_no_status_file(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    stage = CliFakeStage()
    written = _run(tmp_path, stage, steps=3)
    assert Path(written["lora"]).is_file()
    assert not list(tmp_path.rglob("status.json"))


def test_a_stop_file_written_mid_run_saves_exports_and_ends_stopped(tmp_path, state_log):
    _song(tmp_path / "data", "s0", caption="a")

    class StopsItself(CliFakeStage):
        def make_example(self, cached, window, rng, drop_cond):
            if len(self.examples_seen) == 5:  # inside step 3 (two examples a step)
                (tmp_path / "job" / "STOP").write_bytes(b"")
            return super().make_example(cached, window, rng, drop_cond)

    stage = StopsItself()
    written = cli.run(_job_cfg(tmp_path, steps=30), family_factory=_factory(stage), job_dir=tmp_path / "job")
    assert written["stopped"] is True
    status = _status(tmp_path)
    assert status["state"] == "stopped" and status["step"] == 3 and status["steps"] == 30
    assert status["error"] is None and status["eta_seconds"] is None
    assert status["checkpoints"][-1] == "checkpoints/checkpoint-000003"
    assert (tmp_path / "job" / "checkpoints" / "checkpoint-000003" / "state.json").is_file()
    assert status["exports"] == {"lora": "test.safetensors"} and (tmp_path / "job" / "test.safetensors").is_file()
    assert state_log == ["downloading", "encoding", "training", "exporting", "stopped"]


def test_a_stop_file_present_from_the_start_trains_and_exports_nothing(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    (tmp_path / "job").mkdir()
    (tmp_path / "job" / "STOP").write_bytes(b"")
    stage = CliFakeStage()
    written = cli.run(_job_cfg(tmp_path, steps=30), family_factory=_factory(stage), job_dir=tmp_path / "job")
    status = _status(tmp_path)
    assert status["state"] == "stopped" and status["step"] == 0 and written["stopped"] is True
    assert stage.nets is None and not list((tmp_path / "job").glob("*.safetensors"))


def test_a_stopped_run_skips_the_end_samples(tmp_path):
    from test_samples import RenderingStage

    _song(tmp_path / "data", "s0", caption="a")

    class StopsItself(RenderingStage):
        def make_example(self, cached, window, rng, drop_cond):
            if len(self.examples_seen) == 5:  # inside step 3 (two examples a step)
                (tmp_path / "job" / "STOP").write_bytes(b"")
            return super().make_example(cached, window, rng, drop_cond)

    stage = StopsItself()
    cli.run(_job_cfg(tmp_path, steps=30, samples={"every": 100}), family_factory=_factory(stage),
            job_dir=tmp_path / "job")
    assert [r[0] for r in stage.renders] == [0]
    assert _status(tmp_path)["state"] == "stopped" and _status(tmp_path)["step"] == 3


def test_an_error_while_loading_sets_failed_with_the_message_and_is_raised(tmp_path, state_log):
    _song(tmp_path / "data", "s0", caption="a")

    def broken(cfg):
        raise RuntimeError("no network")

    with pytest.raises(RuntimeError, match="no network"):
        cli.run(_job_cfg(tmp_path), family_factory=broken, job_dir=tmp_path / "job")
    status = _status(tmp_path)
    assert status["state"] == "failed" and status["error"] == "no network"
    assert state_log == ["downloading", "failed"]


def test_an_error_while_encoding_or_exporting_sets_failed(tmp_path):
    (tmp_path / "data").mkdir()
    with pytest.raises(ValueError, match="no audio files"):
        cli.run(_job_cfg(tmp_path), family_factory=_factory(CliFakeStage()), job_dir=tmp_path / "job")
    assert _status(tmp_path)["state"] == "failed" and "no audio files" in _status(tmp_path)["error"]

    _song(tmp_path / "data", "s0", caption="a")

    class BadExport(CliFakeStage):
        def export(self, *a, **k):
            raise OSError("disk full")

    with pytest.raises(OSError):
        cli.run(_job_cfg(tmp_path), family_factory=_factory(BadExport()), job_dir=tmp_path / "job")
    assert _status(tmp_path)["state"] == "failed" and _status(tmp_path)["error"] == "disk full"
    assert _status(tmp_path)["step"] == 6  # what had been trained is still shown


def test_main_with_a_job_dir_reports_failed_and_returns_one(tmp_path):
    job = tmp_path / "myjob"
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("family: acestep15\n", encoding="utf-8")  # dataset and output_dir missing
    assert cli.main([str(cfg), "--job-dir", str(job)]) == 1
    status = json.loads((job / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed" and "missing config keys" in status["error"] and status["job"] == "myjob"

    other = tmp_path / "other.yaml"
    other.write_text(f"family: nope\ndataset: {tmp_path}\noutput_dir: {job}\n", encoding="utf-8")
    assert cli.main([str(other), "--job-dir", str(job)]) == 1
    assert "unknown family" in json.loads((job / "status.json").read_text(encoding="utf-8"))["error"]


def test_main_logs_the_traceback_of_an_unexpected_error(tmp_path, monkeypatch, caplog):
    job = tmp_path / "job"
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"family: acestep15\ndataset: {tmp_path}\noutput_dir: {job}\n", encoding="utf-8")

    def explode(*a, **k):
        raise KeyError("surprise")

    monkeypatch.setattr(cli, "run", explode)
    with caplog.at_level("ERROR", logger="rulzmusic"):
        assert cli.main([str(cfg), "--job-dir", str(job)]) == 1
    assert any(r.exc_info for r in caplog.records)
    assert json.loads((job / "status.json").read_text(encoding="utf-8"))["state"] == "failed"


def test_main_runs_to_done_with_a_job_dir(tmp_path, monkeypatch):
    _song(tmp_path / "data", "s0", caption="a")
    cfg = tmp_path / "job" / "config.yaml"
    cfg.parent.mkdir()
    cfg.write_text(f"family: fake\ndataset: {tmp_path / 'data'}\noutput_dir: {tmp_path / 'job'}\nname: test\n"
                   "train: {steps: 3, batch_size: 2, timestep_mode: uniform}\n", encoding="utf-8")
    real = cli.run
    stage = CliFakeStage()
    monkeypatch.setattr(cli, "run", lambda c, **kw: real(c, family_factory=_factory(stage), **kw))
    assert cli.main([str(cfg), "--job-dir", str(tmp_path / "job")]) == 0
    assert _status(tmp_path)["state"] == "done"


def _export_meta(tmp_path):
    from safetensors import safe_open

    with safe_open(str(tmp_path / "job" / "test.safetensors"), framework="pt") as f:
        return f.metadata()


def test_rights_from_the_config_win(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    (tmp_path / "data" / ".rulz_dataset.json").write_text(
        json.dumps({"rights": {"source": "licensed", "note": "from the dataset"}}), encoding="utf-8")
    cli.run(_job_cfg(tmp_path, steps=2, rights={"source": "own", "note": "mine"}),
            family_factory=_factory(CliFakeStage()), job_dir=tmp_path / "job")
    meta = _export_meta(tmp_path)
    assert meta["rights_source"] == "own" and meta["rights_note"] == "mine"


def test_rights_fall_back_to_the_dataset_file_then_unknown(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    unknown = cli.resolve_rights(_job_cfg(tmp_path))
    assert unknown == {"source": "unknown", "note": ""}
    (tmp_path / "data" / ".rulz_dataset.json").write_text(
        json.dumps({"rights": {"source": "licensed", "note": "CC BY"}}), encoding="utf-8")
    assert cli.resolve_rights(_job_cfg(tmp_path)) == {"source": "licensed", "note": "CC BY"}
    cli.run(_job_cfg(tmp_path, steps=2), family_factory=_factory(CliFakeStage()), job_dir=tmp_path / "job")
    meta = _export_meta(tmp_path)
    assert meta["rights_source"] == "licensed" and meta["rights_note"] == "CC BY"


def test_rights_unreadable_dataset_file_and_missing_rights_key_give_unknown(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    path = tmp_path / "data" / ".rulz_dataset.json"
    path.write_text("{not json", encoding="utf-8")
    assert cli.resolve_rights(_job_cfg(tmp_path))["source"] == "unknown"
    path.write_text(json.dumps({"other": 1}), encoding="utf-8")
    assert cli.resolve_rights(_job_cfg(tmp_path))["source"] == "unknown"
    cli.run(_job_cfg(tmp_path, steps=2), family_factory=_factory(CliFakeStage()), job_dir=tmp_path / "job")
    assert _export_meta(tmp_path)["rights_source"] == "unknown"


def test_the_rights_file_is_not_a_training_file(tmp_path):
    _song(tmp_path / "data", "s0", caption="a")
    (tmp_path / "data" / ".rulz_dataset.json").write_text("{}", encoding="utf-8")
    assert [p.name for p in cli.scan_dataset(tmp_path / "data")] == ["s0.wav"]


def test_rights_config_is_checked():
    base = {"family": "acestep15", "dataset": "d", "output_dir": "o"}
    with pytest.raises(ValueError, match="rights.source"):
        cli.RunConfig.from_dict({**base, "rights": {"source": "stolen"}})
    with pytest.raises(ValueError, match="unknown rights keys"):
        cli.RunConfig.from_dict({**base, "rights": {"source": "own", "who": "me"}})
    assert cli.RunConfig.from_dict({**base, "rights": {"source": "public-domain"}}).rights == {
        "source": "public-domain"}
