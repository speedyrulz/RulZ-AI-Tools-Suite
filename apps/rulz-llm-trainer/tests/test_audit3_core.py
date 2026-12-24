"""Third audit, the trainer's core (rulzllm.config, source, train, checkpoint, prepare, fitplan, bench_lengths, model):
settings read as something else than written, held-out ids that match nothing, a full disk during a save, answers lost
with their --out file, model folders that are missing, quantized, damaged or incomplete. CPU, tiny model."""
from __future__ import annotations

import copy
import json
import math
import shutil
from types import SimpleNamespace

import pytest
import torch

from rulzllm import bench_lengths
from rulzllm import checkpoint as ckptio
from rulzllm import config as rcfg
from rulzllm import fitplan, prepare, source, train
from test_model_common import load_tiny
from test_train_support import make_cfg, model_copy, status, write_cfg

RAW = {"output_dir": "o", "model": {"path": "m"}, "data": {"sources": ["a.jsonl"]}}
FP8 = {"quant_method": "fp8", "weight_block_size": None}


def _cfg(section: str, **over) -> rcfg.RunConfig:
    raw = copy.deepcopy(RAW)
    raw.setdefault(section, {}).update(over)
    return rcfg.from_dict(raw)


# ------------------------------------------------------------------------------------------------ config
def test_one_name_without_brackets_is_a_list_of_one():
    assert _cfg("data", held_out={"ids": "s1-keygen-000"}).data.held_out.ids == ["s1-keygen-000"]
    assert _cfg("lora", exclude="q_proj").lora.exclude == ["q_proj"]
    assert _cfg("data", held_out={"ids": [17, "b"]}).data.held_out.ids == [17, "b"]  # (as written: the hash)
    assert _cfg("data", held_out={"ids": None}).data.held_out.ids is None and _cfg("lora").lora.exclude == []
    with pytest.raises(rcfg.ConfigError, match=r"^data\.held_out\.ids must be a list"):
        _cfg("data", held_out={"ids": 17})
    with pytest.raises(rcfg.ConfigError, match=r"^lora\.exclude must be a list"):
        _cfg("lora", exclude={"q_proj": 1})


@pytest.mark.parametrize("section,over", [
    ("lora", {"rank": 4.7}), ("lora", {"alpha": math.inf}), ("train", {"eval_every": 0.5}), ("train", {"lr": math.inf}),
    ("train", {"lr": "inf"}), ("train", {"epochs": math.inf}), ("data", {"max_tokens": math.inf}),
    ("train", {"max_grad_norm": math.nan}), ("train", {"seed": 10 ** 30})])
def test_a_number_that_cannot_be_meant_is_refused_by_name(section, over):
    with pytest.raises(rcfg.ConfigError, match=rf"^{section}\.{next(iter(over))} "):
        _cfg(section, **over)


def test_numbers_that_keep_working():
    cfg = _cfg("train", max_steps=2.0, seed=-5, max_grad_norm=math.inf)  # inf: no clipping
    assert cfg.train.max_steps == 2 and type(cfg.train.max_steps) is int
    assert (cfg.train.seed, cfg.train.max_grad_norm) == (-5, math.inf)
    assert rcfg.training_hash(_cfg("train", max_steps=2.0)) == rcfg.training_hash(_cfg("train", max_steps=2))
    assert _cfg("train", max_grad_norm=False).train.max_grad_norm is False


@pytest.mark.parametrize("raw,key", [
    ({"output_dir": 2024}, "output_dir"), ({"model": {"path": 123}}, "model.path"),
    ({"model": {"path": "m", "prepared_dir": 5}}, "model.prepared_dir"),
    ({"data": {"sources": ["a", 2024]}}, "data.sources[1].path"),
    ({"export": {"llama_cpp_dir": 5}}, "export.llama_cpp_dir")])
def test_a_path_written_as_a_number_is_refused_by_name(raw, key):
    with pytest.raises(rcfg.ConfigError) as e:
        rcfg.from_dict({**RAW, **raw})
    assert str(e.value).startswith(f"{key} must be text")


def test_quoted_switches_mean_what_they_say():
    assert _cfg("lora", rslora="false").lora.rslora is False and _cfg("lora", rslora="True").lora.rslora is True
    assert _cfg("memory", activation_offload="off").memory.activation_offload is False
    exp = _cfg("export", gguf="no", logits_check=None).export
    assert exp.gguf is False and exp.logits_check is None
    assert _cfg("export", gguf=0).export.gguf == 0
    with pytest.raises(rcfg.ConfigError, match=r"^export\.gguf must be true or false"):
        _cfg("export", gguf="maybe")


# ------------------------------------------------------------------------------------------------ held-out ids
def test_held_out_ids_that_match_nothing_are_named(tmp_path, tiny_model_dir, re_jsonl):
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, data={"held_out": {"every": 0, "ids": ["s1-keygen-00"]}},
                   train={"max_steps": 1, "eval_every": 0, "save_every": 0})
    got = train.check(write_cfg(tmp_path / "c.yaml", cfg))
    assert got["ok"] and any("s1-keygen-00," in w and "data.held_out.ids" in w for w in got["warnings"])
    assert train.run(cfg)["state"] == "done"
    log = (job / "train.log").read_text(encoding="utf-8")
    assert "data.held_out.ids: no kept sample matches s1-keygen-00" in log and "and no ids)" not in log
    assert "no ids that match" in status(job)["held_out_note"]
    cfg.data.held_out.ids = ["s1-keygen-000"]
    assert train.check(write_cfg(tmp_path / "c.yaml", cfg))["warnings"] == []


# ------------------------------------------------------------------------------------------------ --check, --out
def test_check_refuses_missing_eval_files_as_the_run_does(tmp_path, tiny_model_dir, re_jsonl):
    for key, value in (("probes", str(tmp_path / "no.jsonl")), ("pairs", [str(tmp_path / "no.jsonl")])):
        cfg = make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl, eval={key: value})
        got = train.check(write_cfg(tmp_path / "c.yaml", cfg))
        assert got["ok"] is False and got["error"].startswith(f"eval.{key}: ")


@pytest.mark.parametrize("tool", ["fit_check", "fitplan", "bench", "prepare"])
def test_an_answer_is_printed_when_its_file_cannot_be_written(tmp_path, tiny_model_dir, re_jsonl, monkeypatch, capsys,
                                                              tool):
    answer = {"ok": True, "fits": True}
    path = write_cfg(tmp_path / "c.yaml", make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl))
    (tmp_path / "afile").write_text("x", encoding="utf-8")
    argv = [str(path), "--out", str(tmp_path / "afile" / "x.json")]
    monkeypatch.setattr(train, "fit_check", lambda *a, **k: answer)
    monkeypatch.setattr(fitplan, "estimate", lambda *a, **k: answer)
    monkeypatch.setattr(bench_lengths, "bench", lambda *a, **k: answer)
    monkeypatch.setattr(bench_lengths, "table", lambda res: "")
    main = {"fit_check": lambda a: train.main([*a, "--fit-check"]), "fitplan": fitplan.main,
            "bench": bench_lengths.main, "prepare": prepare.main}[tool]
    assert main(argv) == 1
    out, err = capsys.readouterr()
    got = json.loads(out)
    assert got["total"]["train"] if tool == "prepare" else got == answer
    assert "could not write" in err and "Traceback" not in err


def test_the_data_check_reports_a_yaml_mistake_without_a_traceback(tmp_path, capsys):
    path = tmp_path / "c.yaml"
    for data, what in ((b"model:\n\tpath: x\n", "not valid YAML"), ("name: \u00e9".encode("latin-1"), "not UTF-8")):
        path.write_bytes(data)
        assert prepare.main([str(path)]) == 1
        assert what in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ a save that fails
def _failing_save(monkeypatch, error: Exception, free: int, after: int = 0):
    """torch.save raises `error` after `after` calls; `free` bytes are left on the drive."""
    real, calls = ckptio.torch.save, []

    def save(*a, **k):
        calls.append(1)
        if len(calls) > after:
            raise error
        return real(*a, **k)

    monkeypatch.setattr(ckptio.torch, "save", save)
    monkeypatch.setattr(ckptio, "shutil", SimpleNamespace(
        rmtree=shutil.rmtree, disk_usage=lambda p: SimpleNamespace(total=2 ** 40, used=2 ** 40 - free, free=free)))


def _save(job, step: int, monkeypatch):
    """checkpoint.save of a LoRA of one number."""
    monkeypatch.setattr(ckptio, "_lora_config", lambda lora_set, info: {})
    empty = SimpleNamespace(state_dict=dict)
    return ckptio.save(job, step, lora_set=SimpleNamespace(raw_state=lambda: {"a": torch.zeros(1)}), info=None,
                       optimizer=empty, scheduler=empty, state={})


def test_a_full_disk_during_a_save_is_said(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, data={"held_out": {"every": 0}},
                   train={"max_steps": 2, "eval_every": 0, "save_every": 1})
    with monkeypatch.context() as m:
        _failing_save(m, RuntimeError("basic_ios::clear: iostream error"), free=0, after=2)  # (two per checkpoint)
        with pytest.raises(ckptio.CheckpointError, match=r"(?s)step-2 could not be written.*0\.0 GiB free.*iostream"):
            train.run(cfg)
    st = status(job)
    assert st["state"] == "failed" and "free some space and resume" in st["error"]
    assert "Traceback" not in (job / "train.log").read_text(encoding="utf-8")
    assert [p.name for p in (job / "checkpoints").iterdir()] == ["step-1"] and ckptio.verify(ckptio.step_dir(job, 1))


def test_a_failed_save_says_only_what_is_true(tmp_path, monkeypatch):
    with monkeypatch.context() as m:  # the first save: there is no earlier checkpoint
        _failing_save(m, OSError(28, "No space left on device"), free=0)
        with pytest.raises(ckptio.CheckpointError, match="No space left") as e:
            _save(tmp_path, 1, m)
    assert "earlier checkpoints" not in str(e.value) and not list((tmp_path / "checkpoints").iterdir())
    with monkeypatch.context() as m:  # out of memory stays what it is
        _failing_save(m, RuntimeError("CUDA error: out of memory"), free=0)
        with pytest.raises(RuntimeError, match="^CUDA error: out of memory$"):
            _save(tmp_path, 1, m)
    _save(tmp_path, 1, monkeypatch)
    _failing_save(monkeypatch, RuntimeError("CUDA error: device-side assert triggered"), free=2 ** 39)
    with pytest.raises(ckptio.CheckpointError, match="512.0 GiB free.*device-side.*earlier checkpoints") as e:
        _save(tmp_path, 2, monkeypatch)
    assert "free some space" not in str(e.value)  # half the drive is free: the disk is not the reason


# ------------------------------------------------------------------------------------------------ the model's folder
@pytest.mark.parametrize("path", ["/no/such/Qwen3-8B", "C:\\no\\Qwen3-8B", "D:/no", "~/models/q", "../no/q", "a/b/c"])
def test_a_model_folder_that_is_missing_is_said_to_be_missing(path):
    with pytest.raises(source.LoadError, match="folder does not exist"):
        source.resolve_source(path, weights=False)
    with pytest.raises(fitplan.FitPlanError, match="folder does not exist"):
        fitplan.read_model(SimpleNamespace(path=path))


def _hub(monkeypatch, fn):
    """huggingface_hub.snapshot_download replaced (no network); the keyword arguments of each call."""
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: (calls.append(kw), fn(kw))[1])
    return calls


def test_a_repo_that_is_not_found_may_be_a_missing_folder(monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError

    def missing(kw):
        raise LocalEntryNotFoundError("no snapshot, offline")

    calls = _hub(monkeypatch, missing)
    with pytest.raises(source.LoadError, match=r"models/Qwen3-8B: there is no such folder.*no snapshot, offline"):
        source.resolve_source("models/Qwen3-8B", weights=False)
    assert len(calls) == 1  # one slash can be a repo: it is asked for

    def full(kw):
        raise OSError(28, "No space left on device")

    _hub(monkeypatch, full)
    with pytest.raises(OSError, match="No space left"):
        source.resolve_source("someone/tiny", weights=True)


def test_weights_that_were_not_downloaded_and_the_second_copy(tmp_path, tiny_model_dir, monkeypatch):
    snap = tmp_path / "models--someone--tiny" / "snapshots" / ("a" * 40)
    shutil.copytree(tiny_model_dir, snap)
    shard = snap / "model.safetensors"
    calls = _hub(monkeypatch, lambda kw: str(snap))
    assert source.resolve_source("someone/tiny", weights=True).path == snap
    assert "consolidated*.safetensors" in calls[0]["ignore_patterns"]  # Mistral: the whole model once more
    index = snap / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": "model.safetensors", "b": "model-2.safetensors"}}))
    with pytest.raises(source.LoadError, match="weights of someone/tiny are not on this computer"):
        source.resolve_source("someone/tiny", weights=True)
    index.unlink()
    shard.unlink()  # offline, snapshot_download returns the snapshot with the metadata alone
    with pytest.raises(source.LoadError, match="weights of someone/tiny are not on this computer"):
        source.resolve_source("someone/tiny", weights=True)
    assert source.resolve_source("someone/tiny", weights=False).revision == "a" * 40


@pytest.mark.parametrize("over", [{"quantization_config": FP8}, {"text_config": {"quantization_config": FP8}}])
def test_a_quantized_model_is_refused(tmp_path, tiny_model_dir, re_jsonl, over):
    folder = model_copy(tmp_path / "m", tiny_model_dir, **over)
    with pytest.raises(source.LoadError, match=r"already quantized \(fp8\)"):
        source.resolve_source(str(folder), weights=False)
    cfg = make_cfg(tmp_path / "job", folder, re_jsonl)
    assert "already quantized" in train.check(write_cfg(tmp_path / "c.yaml", cfg))["error"]
    with pytest.raises(fitplan.FitPlanError, match=r"already quantized \(fp8\)"):
        fitplan.estimate(cfg, cards=[])


def test_a_prepared_base_made_from_a_quantized_model_is_not_used(tmp_path, tiny_model_dir):
    """The base an older version made of raw FP8 codes is on disk: the refusal comes before it is looked at."""
    folder = model_copy(tmp_path / "m", tiny_model_dir)
    load_tiny(folder, "int8")
    assert (folder / ".rulz_prepared" / "int8").is_dir()
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    (folder / "config.json").write_text(json.dumps({**cfg, "quantization_config": FP8}), encoding="utf-8")
    with pytest.raises(source.LoadError, match="already quantized"):
        load_tiny(folder, "int8")


def test_a_leftover_quantization_config_that_is_off_is_no_quantized_model(tmp_path, tiny_model_dir):
    """bitsandbytes with both switches off: plain weights, which transformers loads as such."""
    off = {"quant_method": "bitsandbytes", "load_in_4bit": False, "load_in_8bit": False}
    folder = model_copy(tmp_path / "m", tiny_model_dir, quantization_config=off)
    assert source.resolve_source(str(folder), weights=False).path == folder.resolve()


def test_a_folder_without_tokenizer_files_is_named(tmp_path, tiny_model_dir, re_jsonl):
    folder = model_copy(tmp_path / "m", tiny_model_dir)
    for p in folder.iterdir():
        if p.name not in ("config.json", "generation_config.json", "model.safetensors"):
            p.unlink()
    cfg = make_cfg(tmp_path / "job", folder, re_jsonl)
    assert "no usable tokenizer files" in train.check(write_cfg(tmp_path / "c.yaml", cfg))["error"]
    for call in (lambda: prepare.load_tokenizer(cfg.model), lambda: load_tiny(folder, "bf16")):
        with pytest.raises(source.LoadError, match="no usable tokenizer files"):
            call()


@pytest.mark.parametrize("content", ["cut", b"version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 9\n"])
def test_a_damaged_weight_file_is_named(tmp_path, tiny_model_dir, content):
    folder = model_copy(tmp_path / "m", tiny_model_dir)
    shard = folder / "model.safetensors"
    shard.write_bytes(shard.read_bytes()[:-1000] if content == "cut" else content)
    with pytest.raises(source.LoadError, match=r"damaged or incomplete: model\.safetensors\."):
        load_tiny(folder, "bf16")


def test_a_broken_prepared_base_says_how_to_recover(tmp_path, tiny_model_dir):
    from rulzllm.model import PreparedBaseError

    folder = model_copy(tmp_path / "m", tiny_model_dir)
    load_tiny(folder, "int8")
    base = folder / ".rulz_prepared" / "int8"
    config = (base / "config.json").read_bytes()
    (base / "config.json").write_bytes(b"{")
    with pytest.raises(PreparedBaseError, match="config.json cannot be read.*prepared again from the original"):
        load_tiny(folder, "int8")
    (base / "config.json").write_bytes(config)
    next(base.glob("*.safetensors")).unlink()
    with pytest.raises(PreparedBaseError, match="is missing; delete .*prepared again from the original"):
        load_tiny(folder, "int8")
    shutil.rmtree(base)  # the advice works
    assert load_tiny(folder, "int8").info.prepared_path == str(base)
