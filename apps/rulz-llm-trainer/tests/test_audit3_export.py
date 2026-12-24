"""Regression tests for the third audit's export findings (MEI-8 to MEI-11; each test names its finding). The install
scripts' findings are in test_audit3_install.py."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from rulzllm.export import ExportError, gguf, logits
from rulzllm.export import __main__ as cli
from test_export_cli import make_job
from test_export_support import write_fake_llama

DAMAGED = {"empty": b"", "cut short": b"\x40\x00", "garbage": b"\xff" * 64,
           "git-lfs pointer": b"version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n",
           "not a header": b"\x02" + b"\x00" * 7 + b"[]"}


@pytest.fixture
def base(tmp_path) -> Path:
    """A base folder with 6 parameters (its weights are only counted and hashed here)."""
    folder = tmp_path / "base"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")
    save_file({"w": np.zeros((2, 3), np.float16)}, folder / "model.safetensors")
    return folder


@pytest.fixture
def run(tmp_path, base) -> Path:
    return make_job(tmp_path, base, write_fake_llama(tmp_path / "ll"))


def peft_folder(folder: Path, weights: bytes | None = None) -> Path:
    folder.mkdir()
    (folder / "adapter_config.json").write_text('{"peft_type": "LORA"}', encoding="utf-8")
    if weights is None:
        save_file({"m.lora_A.weight": np.zeros((1, 3), np.float32)}, folder / "adapter_model.safetensors")
    else:
        (folder / "adapter_model.safetensors").write_bytes(weights)
    return folder


# ---------- MEI-8: consolidated.safetensors is a second copy of the same model ----------

def test_mei8_a_consolidated_copy_is_not_counted_twice(base):
    save_file({"w": np.zeros((2, 3), np.float16)}, base / "consolidated.safetensors")
    assert logits.fp32_param_bytes(base) == 6 * 4
    assert [p.name for p in gguf.weight_files(base)] == ["model.safetensors"]
    (base / "model.safetensors").unlink()  # alone it is the model
    assert logits.fp32_param_bytes(base) == 6 * 4


# ---------- MEI-9: a damaged file is a sentence, not a traceback ----------

@pytest.mark.parametrize("data", DAMAGED.values(), ids=DAMAGED)
def test_mei9_a_damaged_adapter_or_base_file_is_named(run, base, tmp_path, capsys, data):
    peft = peft_folder(tmp_path / "peft", data)
    assert cli.main([str(run), "--peft-dir", str(peft), "--gguf"]) == 1
    err = capsys.readouterr().err
    assert "export failed:" in err and "adapter_model.safetensors is damaged or incomplete" in err
    (base / "model.safetensors").write_bytes(data)
    with pytest.raises(ExportError, match="model.safetensors is damaged or incomplete"):
        logits.fp32_param_bytes(base)


# ---------- MEI-10: a failed export leaves no empty folder ----------

def test_mei10_a_failed_export_leaves_no_empty_folder(run, tmp_path, monkeypatch, capsys):
    assert cli.main([str(run), "--step", "99"]) == 1
    assert "step-99 does not exist" in capsys.readouterr().err
    assert not list((run / "exports").iterdir())

    chosen = tmp_path / "chosen"  # a folder the user named is not ours to remove
    chosen.mkdir()
    assert cli.main([str(run), "--step", "99", "--out", str(chosen)]) == 1 and chosen.is_dir()

    def full_disk(*a, **k):
        raise OSError("no space left")

    monkeypatch.setattr(cli, "to_gguf", full_disk)  # the PEFT folder is written by then: it stays
    assert cli.main([str(run), "--peft-dir", str(peft_folder(tmp_path / "peft")), "--gguf"]) == 1
    (kept,) = (run / "exports").iterdir()
    assert (kept / "peft" / "adapter_model.safetensors").is_file()


# ---------- MEI-11: two conversions of the same base at once ----------

def convert(base: Path, tmp_path: Path) -> Path:
    return gguf.base_gguf(base, llama_cpp_dir=tmp_path / "ll", cache_dir=tmp_path / "cache")


def test_mei11_two_conversions_of_one_base_do_not_share_a_file(base, tmp_path, monkeypatch):
    write_fake_llama(tmp_path / "ll")
    others: list[Path] = []

    def converter(cmd, **kw):
        out = Path(cmd[cmd.index("--outfile") + 1])
        if others:  # the other process: starts later, ends first
            out.write_bytes(b"other, whole")
        else:
            others.append(out)
            out.write_bytes(b"half")
            others.append(convert(base, tmp_path))
            with open(out, "ab") as f:
                f.write(b" and half")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(gguf.subprocess, "run", converter)
    final = convert(base, tmp_path)
    assert final == others[1]
    assert final.read_bytes() == b"other, whole"  # never swapped for another file while it may be open
    assert not list(final.parent.glob("*.part"))


def test_mei11_a_part_file_of_a_crashed_conversion_is_still_cleaned_up(base, tmp_path, monkeypatch):
    write_fake_llama(tmp_path / "ll")
    crashed: list[Path] = []

    def crash(cmd, **kw):
        out = Path(cmd[cmd.index("--outfile") + 1])
        out.write_bytes(b"half")
        crashed.append(out.rename(out.with_name("aside")))  # (out of reach of any cleanup, as after a kill)
        crashed.append(out)
        return subprocess.CompletedProcess(cmd, 1, "", "")

    monkeypatch.setattr(gguf.subprocess, "run", crash)
    with pytest.raises(ExportError):
        convert(base, tmp_path)
    aside, part = crashed
    aside.rename(part)
    old = part.with_name(part.name.split(".gguf")[0] + ".gguf.part")  # the name an earlier version used
    old.write_bytes(b"half")
    cache = part.parent
    assert gguf.cache_usage(cache) == (0, 0)  # young: another process may be writing them
    long_ago = time.time() - gguf.STALE_PART_SECONDS - 60
    for p in {part, old}:
        os.utime(p, (long_ago, long_ago))
    assert part != old and gguf.clear_cache(cache) == (2, 8) and not part.exists() and not old.exists()


def test_mei11_an_interrupted_conversion_leaves_no_part_file(base, tmp_path, monkeypatch):
    """Every conversion has a name of its own, so the next one no longer replaces what Ctrl+C left (16 GB for an 8B)."""
    write_fake_llama(tmp_path / "ll")

    def ctrl_c(cmd, **kw):
        Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(gguf.subprocess, "run", ctrl_c)
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            convert(base, tmp_path)
    assert not list((tmp_path / "cache").glob("*.part"))
