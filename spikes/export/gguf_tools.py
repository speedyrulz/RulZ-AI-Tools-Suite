"""Run llama.cpp's converters (as subprocesses, never imported: they are run, not bundled) and read GGUF files with
gguf-py."""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from common import LLAMA_CPP


@dataclass
class ConvertResult:
    ok: bool
    returncode: int
    out: Path
    log_tail: str
    command: list[str] = field(default_factory=list)


def _env() -> dict:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run(cmd: list[str], out: Path, timeout: int = 900) -> ConvertResult:
    out = Path(out)
    if out.exists():
        out.unlink()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=_env(),
                       timeout=timeout)
    log = (p.stdout or "") + (p.stderr or "")
    tail = "\n".join(line for line in log.splitlines()[-25:])
    return ConvertResult(p.returncode == 0 and out.is_file(), p.returncode, out, tail, cmd)


def convert_base(model_dir: Path, out: Path, outtype: str = "f32") -> ConvertResult:
    cmd = [sys.executable, str(LLAMA_CPP / "convert_hf_to_gguf.py"), str(model_dir), "--outtype", outtype,
           "--outfile", str(out)]
    return _run(cmd, out)


def convert_lora(adapter_dir: Path, base_dir: Path, out: Path, outtype: str = "f32") -> ConvertResult:
    cmd = [sys.executable, str(LLAMA_CPP / "convert_lora_to_gguf.py"), str(adapter_dir), "--base", str(base_dir),
           "--outtype", outtype, "--outfile", str(out)]
    return _run(cmd, out)


def gguf_tensors(path: Path) -> dict[str, tuple[int, ...]]:
    """{tensor name: shape in PyTorch order} of a GGUF file."""
    from gguf import GGUFReader

    r = GGUFReader(str(path))
    return {t.name: tuple(int(x) for x in reversed(t.shape.tolist())) for t in r.tensors}


def gguf_kv(path: Path, key: str):
    from gguf import GGUFReader

    r = GGUFReader(str(path))
    f = r.fields.get(key)
    if f is None:
        return None
    return f.contents()
