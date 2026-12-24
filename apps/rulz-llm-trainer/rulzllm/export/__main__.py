"""`python -m rulzllm.export <job dir> [--step N] [--gguf] [--check] [--out DIR] [--peft-dir DIR]`

Exports one checkpoint of a training job into a fresh `<job>/exports/step-N-<stamp>/` folder (or `--out`; the trainer's
own `<job>/export/` is never touched): the PEFT folder, the GGUF adapter and
`logits_check.json`. Without `--gguf` / `--check` the job config's `export.gguf` / `export.logits_check` decide.

`--peft-dir` skips the checkpoint and exports an already-written PEFT folder (used by the tests, and handy for an
adapter trained elsewhere). Otherwise the PEFT folder comes from `checkpoints/step-N/` (see `_lora_from_checkpoint`).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import re
import shutil
import sys
from pathlib import Path

from .. import keepawake
from .gguf import ExportError, to_gguf, unique_path


def _latest_step(job_dir: Path) -> int:
    """The highest step-N folder that is complete (trainer_state.json is written last); an unfinished newer one is
    skipped in favour of the next older."""
    steps = [int(m.group(1)) for p in (job_dir / "checkpoints").glob("step-*")
             if (m := re.fullmatch(r"step-(\d+)", p.name)) and (p / "trainer_state.json").is_file()]
    if not steps:
        raise ExportError(f"no complete checkpoints/step-N folder (with trainer_state.json) in {job_dir}")
    return max(steps)


def _resolve_base(model_path: str, revision: str | None = None) -> Path:
    """The local folder of the original, unquantized base: `model.path` itself when it is a folder, else the HF cache
    snapshot of that repo id at `revision` (offline lookup; it must have been downloaded for training)."""
    p = Path(model_path)
    if p.is_dir():
        return p
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(model_path, revision=revision, local_files_only=True))
    except Exception as e:  # noqa: BLE001
        raise ExportError(f"cannot find the base model {model_path!r}"
                          f"{f' at revision {revision}' if revision else ''} on disk: {e}") from e


def _trained_revision(job_dir: Path, step: int | None, cfg) -> str | None:
    """The hub commit the run trained on: recorded in the checkpoint's trainer_state.json (base.revision) when there is
    one, else the config's model.revision pin (None = the repo's main branch)."""
    try:
        s = step if step is not None else _latest_step(job_dir)
        state = json.loads((job_dir / "checkpoints" / f"step-{s}" / "trainer_state.json").read_text(encoding="utf-8"))
        rev = (state.get("base") or {}).get("revision")
        if rev:
            return str(rev)
    except (ExportError, OSError, ValueError):
        pass
    return getattr(cfg.model, "revision", None)


def _lora_from_checkpoint(job_dir: Path, step: int, cfg):
    """(LoraSet, ModelInfo) of `checkpoints/step-N/` for `save_peft`, read by rulzllm.checkpoint.lora_from_checkpoint
    (the raw factors and the LoRA config; no model weights). This is the one place the export reads a checkpoint."""
    ckpt = Path(job_dir) / "checkpoints" / f"step-{step}"
    if not ckpt.is_dir():
        raise ExportError(f"checkpoint {ckpt} does not exist")
    from rulzllm import checkpoint

    try:
        return checkpoint.lora_from_checkpoint(ckpt)
    except (checkpoint.CheckpointError, OSError, ValueError, KeyError) as e:
        raise ExportError(f"cannot read {ckpt}: {e}. To export a PEFT folder instead, pass --peft-dir") from e


def _peft_folder_from_checkpoint(job_dir: Path, step: int, cfg, base_path: Path, out_dir: Path) -> Path:
    """Write the PEFT folder for a checkpoint with `save_peft` (rsLoRA folded, factors only)."""
    try:
        from rulzllm.model import peft_io
    except ImportError as e:
        raise ExportError("rulzllm.model.peft_io is not available yet") from e
    lora_set, info = _lora_from_checkpoint(job_dir, step, cfg)
    return peft_io.save_peft(lora_set, info, base_path, out_dir)


def _drop_latest_check(out_dir: Path) -> None:
    """Remove `logits_check.json` (the copy of the latest verdict; the per-step ones stay) before a new GGUF is written:
    a resumed run exports into the same folder, and a check that is off or cannot run must not leave the old verdict
    standing for the new file."""
    latest = out_dir / "logits_check.json"
    try:
        latest.unlink(missing_ok=True)
    except PermissionError:  # Windows: a page is reading it at this moment; it can still be emptied
        latest.write_text("null\n", encoding="utf-8")


def export_job(job_dir, step: int | None = None, *, peft_dir=None, do_gguf: bool | None = None,
               do_check: bool | None = None, out_dir=None, base_path=None, cache_dir=None, appdata=None,
               log=print) -> dict:
    """Export one checkpoint of `job_dir`. Returns {step, out_dir, peft_dir, gguf, logits_check (the dict or None)}.

    peft_dir: an already-written PEFT folder (copied into the export folder); None reads the checkpoint.
    do_gguf / do_check: None takes the job config's export.gguf / export.logits_check."""
    from rulzllm import config as rcfg

    job_dir = Path(job_dir)
    cfg_file = job_dir / "config.yaml"
    if not cfg_file.is_file():
        raise ExportError(f"{cfg_file} not found (the trainer copies the run's config into the job folder)")
    cfg = rcfg.load(cfg_file)
    do_gguf = cfg.export.gguf if do_gguf is None else do_gguf
    do_check = cfg.export.logits_check if do_check is None else do_check
    if do_check:
        do_gguf = True  # the check compares the GGUF adapter
    base = Path(base_path) if base_path else _resolve_base(cfg.model.path, _trained_revision(job_dir, step, cfg))
    out_dir = Path(out_dir) if out_dir else job_dir / "export"
    out_dir.mkdir(parents=True, exist_ok=True)

    if peft_dir is not None:
        step_tag = f"step{step}" if step is not None else "adapter"
        peft_out = Path(peft_dir)
        if peft_out.resolve() != (out_dir / "peft").resolve():
            dst = out_dir / "peft"
            if dst.exists():
                dst = unique_path(dst)
            shutil.copytree(peft_out, dst)
            peft_out = dst
    else:
        step = step if step is not None else _latest_step(job_dir)
        step_tag = f"step{step}"
        peft_out = _peft_folder_from_checkpoint(job_dir, step, cfg, base, out_dir / "peft")

    result: dict = {"step": step, "out_dir": str(out_dir), "peft_dir": str(peft_out), "gguf": None,
                    "logits_check": None}
    if do_gguf:
        log(f"export: converting {peft_out} to a GGUF adapter")
        gguf_name = f"{cfg.name}-{step_tag}-lora-f32.gguf"
        if Path(gguf_name).name != gguf_name or ".." in gguf_name:  # rulzllm.config refuses such names; a hand-edited
            raise ExportError(f"the run name {cfg.name!r} is not a plain file name")  # config.yaml must not escape
        _drop_latest_check(out_dir)
        gguf = to_gguf(peft_out, base, out_dir / gguf_name,
                       llama_cpp_dir=cfg.export.llama_cpp_dir, appdata=appdata)
        result["gguf"] = str(gguf)
        log(f"export: wrote {gguf}")
        if do_check:
            from .logits import logits_check

            check = logits_check(base, peft_out, gguf, llama_cpp_dir=cfg.export.llama_cpp_dir,
                                 cache_dir=cache_dir, appdata=appdata, log=log)
            record = json.dumps(check, indent=2) + "\n"
            (out_dir / f"logits_check-{step_tag}.json").write_text(record, encoding="utf-8")
            (out_dir / "logits_check.json").write_text(record, encoding="utf-8")  # copy of the latest
            result["logits_check"] = check
            log(f"export: logits check {'PASSED' if check['passed'] else 'FAILED'} "
                f"(gap {check['gap']:.2e}, G {check['G']:.2e}, effect {check['effect']:.2e})")
    return result


def _fresh_export_dir(job_dir: Path, step: int | None, peft_dir) -> tuple[Path, int | None]:
    """`<job>/exports/step-<N>-<stamp>` (N = the latest complete step when none is given), the folder the WebUI's Export
    page also uses (rulzllm.webui.jobs.export_dir, which does not import NiceGUI); `adapter-<stamp>` for a --peft-dir
    without a step. Never `<job>/export`, where the trainer's own final adapter lives. Returns (folder, step): the step
    the folder is named after, which the export must then use (a checkpoint finishing meanwhile must not end up in a
    folder named after an older step)."""
    from rulzllm.webui.jobs import EXPORTS_DIR, export_dir, stamp_now

    if not (Path(job_dir) / "config.yaml").is_file():  # the same message export_job gives, before the step lookup
        raise ExportError(f"{Path(job_dir) / 'config.yaml'} not found (the trainer copies the run's config into the job "
                          f"folder)")
    if step is None and peft_dir is not None:
        base = Path(job_dir) / EXPORTS_DIR / f"adapter-{stamp_now()}"
    else:
        step = step if step is not None else _latest_step(Path(job_dir))
        base = export_dir(job_dir, step)
    base.parent.mkdir(parents=True, exist_ok=True)
    for n in range(1, 1000):  # the stamp has one-second steps: two exports started in the same second get -2, -3 ...
        folder = base if n == 1 else base.with_name(f"{base.name}-{n}")
        try:
            folder.mkdir()  # claims the name: a folder another export made first is never shared
            return folder, step
        except FileExistsError:
            continue
    raise ExportError(f"no free export folder next to {base}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rulzllm.export", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job_dir", type=Path)
    ap.add_argument("--step", type=int, default=None, help="checkpoint step (default: the latest)")
    ap.add_argument("--gguf", action="store_true", help="write the GGUF adapter")
    ap.add_argument("--check", action="store_true", help="run the logits check (implies --gguf)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output folder (default: a new <job dir>/exports/step-N-<time> folder, so the adapter the "
                         "trainer wrote to <job dir>/export is never replaced)")
    ap.add_argument("--peft-dir", type=Path, default=None, help="export this PEFT folder instead of a checkpoint")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # redirected on Windows it has the code page: a path outside it must not
        sys.stdout.reconfigure(errors="backslashreplace")  # end the export with a UnicodeEncodeError
    import yaml
    from safetensors import SafetensorError

    # No flag: the job config decides. --gguf alone: adapter without the check. --check: both.
    do_gguf = True if (a.gguf or a.check) else None
    do_check = True if a.check else (False if a.gguf else None)
    fresh = None

    def failed(text: str) -> int:
        if fresh is not None:  # the folder made for this export goes when nothing was written into it
            with contextlib.suppress(OSError):
                fresh.rmdir()
        print(f"export failed: {text}", file=sys.stderr)
        return 1

    try:
        if a.out:
            out_dir, step = a.out, a.step
        else:
            fresh, step = _fresh_export_dir(a.job_dir, a.step, a.peft_dir)
            out_dir = fresh
        with keepawake.hold():
            res = export_job(a.job_dir, step, peft_dir=a.peft_dir, do_gguf=do_gguf, do_check=do_check,
                             out_dir=out_dir)
    except (ExportError, NotImplementedError) as e:
        return failed(str(e))
    except (OSError, ValueError, yaml.YAMLError, SafetensorError) as e:
        # a mistake in config.yaml (ConfigError is a ValueError), a full disk, an adapter save_peft refuses, a damaged
        # file. The type stays in the message: these can also come from a bug.
        return failed(f"{type(e).__name__}: {e}")
    print(f"export: wrote {res['out_dir']}")
    check = res["logits_check"]
    return 0 if check is None or check["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
