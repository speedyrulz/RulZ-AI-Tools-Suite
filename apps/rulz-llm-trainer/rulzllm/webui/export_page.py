"""Export page: pick a run and a checkpoint, export it (PEFT folder + GGUF adapter, optionally checked against
llama.cpp), and copy the GGUF file to a folder (LLM Suite's models folder by default).

**Export** runs `python -m rulzllm.export <run> --step N --gguf [--check] --out <run>/exports/step-N-<stamp>`; each
export gets a fresh folder, so nothing is overwritten. The logits check compares llama.cpp with the trained model and
needs a lot of RAM, so only one export runs at a time and none beside training or a fit check.
"""
from __future__ import annotations

import errno
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from nicegui import run, ui

from rulzllm.export import gguf as gguf_mod
from . import settings as settings_mod
from . import state
from .frame import confirm, frame, notify_error, notify_ok, open_folder
from .jobs import (JobError, export_dir, export_entry, list_checkpoints, list_exports, list_runs, read_status,
                   run_folder_target, tail_lines)
from .theme import button
from .widgets import card, folder_input, page_title

LOG_LINES = 14
# What os.link raises on Linux where the file system has no hard links (exFAT, FAT, SMB and VM shares)
_NO_LINKS = {getattr(errno, name, None) for name in ("EPERM", "ENOTSUP", "EOPNOTSUPP", "ENOSYS", "EMLINK")}


# ------------------------------------------------------------------------------------------------------------------
# Pure helpers
# ------------------------------------------------------------------------------------------------------------------

def _sci(v: Any) -> str:
    try:
        return f"{float(v):.2e}"
    except (TypeError, ValueError):
        return "-"


EFFECT_TOO_SMALL = "Logits check not passed: the adapter changes the model too little to prove the conversion."


def check_lines(check: dict | None) -> list[str]:
    """The logits check as plain sentences: the verdict and its three numbers (the gap with the adapter, the base gap G,
    and the adapter's own effect) against their limits."""
    if not isinstance(check, dict):
        return []
    passed = check.get("passed")
    verdict = {True: "Logits check passed: the GGUF adapter matches the trained adapter.",
               False: "Logits check FAILED: the GGUF adapter does not match the trained adapter."}.get(
        passed, "Logits check: no verdict.")
    gap, limit = check.get("gap"), check.get("gap_limit")
    if passed is False and isinstance(gap, (int, float)) and isinstance(limit, (int, float)) and gap <= limit:
        # only the adapter's effect was too small: nothing was measured that says the GGUF is wrong
        verdict = EFFECT_TOO_SMALL
    gap_limit = f", at most {_sci(check['gap_limit'])}" if check.get("gap_limit") is not None else ""
    effect_min = f", at least {_sci(check['effect_min'])}" if check.get("effect_min") is not None else ""
    return [verdict,
            f"Gap with the adapter (llama.cpp against the trained model): {_sci(check.get('gap'))}{gap_limit}",
            f"Base gap G (llama.cpp against the model without the adapter): {_sci(check.get('G'))}",
            f"Adapter effect (the model with and without it): {_sci(check.get('effect'))}{effect_min}"]


def exit_text(exit_info: dict) -> str:
    """What the page says about an export that ended with a non-zero exit code (jobs.JobManager.last_exit)."""
    if exit_info.get("forced"):
        return "The export was stopped. Files it had not finished were not kept."
    code = exit_info.get("exit_code")
    if code == 2:
        return "The export finished, but the logits check failed: see the numbers below. The PEFT folder is valid."
    return f"The export ended with exit code {code}."


def unique_path(path: str | Path) -> Path:
    """`path` itself when free, else `stem-2.suffix`, `stem-3.suffix`, ... (never overwrite)."""
    path = Path(path)
    if not path.exists():
        return path
    n = 2
    while True:
        cand = path.with_name(f"{path.stem}-{n}{path.suffix}")
        if not cand.exists():
            return cand
        n += 1


def _move_no_replace(tmp: Path, dest: Path) -> None:
    """Give `tmp` the name `dest`, failing with FileExistsError when `dest` exists (never replacing it). A hard link
    then an unlink does it atomically on NTFS and POSIX; where links are not supported, Windows' os.rename (which
    refuses an existing target) does, and elsewhere an empty file made exclusively claims the name first."""
    try:
        os.link(tmp, dest)
    except FileExistsError:
        raise
    except (OSError, NotImplementedError, AttributeError) as e:
        if sys.platform == "win32":
            os.rename(tmp, dest)  # FileExistsError when dest exists
            return
        if isinstance(e, OSError) and e.errno not in _NO_LINKS:
            raise
        os.close(os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY))  # FileExistsError when dest exists
        try:
            os.replace(tmp, dest)
        except BaseException:
            dest.unlink(missing_ok=True)  # the empty claim
            raise
        return
    tmp.unlink()


def _candidate_names(path: Path):
    yield path
    n = 2
    while True:
        yield path.with_name(f"{path.stem}-{n}{path.suffix}")
        n += 1


def copy_unique(src: str | Path, dst_dir: str | Path) -> Path:
    """Copy `src` into `dst_dir` (made when missing) under its own name, or `-2`, `-3` ... when that name is taken: an
    existing file is never overwritten or truncated, whatever its name. The data goes into a uniquely named temporary
    `.part` file made exclusively in `dst_dir`, which is then given its final name by an operation that fails when the
    name exists (another process may create it meanwhile: the next name is tried). The temporary file is always
    removed on failure. Returns the path written."""
    src = Path(src)
    dst_dir = Path(os.path.abspath(os.path.expanduser(str(dst_dir))))  # "~/models", as every folder in Settings
    if not src.is_file():
        raise FileNotFoundError(f"{src} is not a file")
    dst_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst_dir, prefix=f".{src.stem[:40]}-", suffix=".part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
            shutil.copyfileobj(inp, out, 1024 * 1024)
        # mkstemp makes the temp file owner-only (0600 on Linux): give the copy the source file's permissions
        # (seen in the M2 rental check: copies were -rw------- while the export was -rw-r--r--)
        try:
            shutil.copymode(src, tmp)
        except OSError:  # exFAT, FAT and some shares cannot hold a mode: the copy is good without it
            pass
        for dest in _candidate_names(dst_dir / src.name):
            if dest.exists():
                continue
            try:
                _move_no_replace(tmp, dest)
            except FileExistsError:
                continue
            return dest
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
    raise AssertionError("unreachable")  # pragma: no cover


def default_copy_folder(settings, appdata=None) -> str:
    return settings_mod.default_copy_folder(settings, appdata)


_STEP_DIR = re.compile(r"(?:^|[\\/])step-(\d+)[\\/]*$")
NOT_HERE = "not on this PC"


def checkpoint_rows(status: dict | None, run_dir: str | Path) -> list[dict]:
    """Every checkpoint of a run, oldest first: the complete folders on disk plus the ones status.json lists (a run
    copied from another PC has the list but not the folders). Each is `{"step", "on_disk", "note"}`; `note` is
    "not on this PC" for a folder that is missing, "incomplete" for one without its trainer_state.json, else ""."""
    on_disk = set(list_checkpoints(run_dir))
    listed = (status or {}).get("checkpoints")
    steps = set(on_disk)
    for rel in listed if isinstance(listed, list) else []:
        m = _STEP_DIR.search(str(rel))
        if m:
            steps.add(int(m.group(1)))
    rows = []
    for s in sorted(steps):
        if s in on_disk:
            note = ""
        else:
            note = "incomplete" if (Path(run_dir) / "checkpoints" / f"step-{s}").is_dir() else NOT_HERE
        rows.append({"step": s, "on_disk": s in on_disk, "note": note})
    return rows


def exportable_runs(output_root: str | Path) -> list[dict]:
    """Runs that have at least one checkpoint (complete on disk, or listed in their status.json so the page can say
    why it cannot be exported), newest first."""
    return [r for r in list_runs(output_root) if checkpoint_rows(r["status"], r["path"])]


def run_checkpoint_options(run_dir: str | Path) -> dict[int, str]:
    """The checkpoints that can be exported: the complete folders on disk."""
    return {s: f"step {s}" for s in reversed(list_checkpoints(run_dir))}


def unavailable_checkpoints_text(run_dir: str | Path) -> str:
    """"Cannot be exported: step 30 (not on this PC), step 60 (not on this PC)." for the checkpoints status.json lists
    that are not complete on disk; empty when every listed checkpoint is there."""
    rows = [r for r in checkpoint_rows(read_status(run_dir), run_dir) if not r["on_disk"]]
    if not rows:
        return ""
    return "Cannot be exported: " + ", ".join(f"step {r['step']} ({r['note']})" for r in rows) + "."


def gguf_options(run_dir: str | Path) -> dict[str, str]:
    """`{path: label}` of every GGUF file the run has exported, newest folder first."""
    out: dict[str, str] = {}
    for e in list_exports(run_dir):
        for g in e["gguf"]:
            out[g] = f"{Path(g).name}  ({e['name']})"
    return out


def cache_text(files: int, size: int) -> str:
    """The GGUF base cache in one line: "2 cached base GGUFs, 31.9 GB" or "Empty"."""
    if not files:
        return "Empty."
    return f"{files} cached base GGUF{'' if files == 1 else 's'}, {size / 1024 ** 3:.1f} GB."


def clear_confirm_text(files: int, size: int) -> str:
    return (f"Delete {files} cached base GGUF{'' if files == 1 else 's'} ({size / 1024 ** 3:.1f} GB)? "
            "The logits check converts the base again next time.")


def run_wants_check(run_dir: str | Path) -> bool:
    """The run's own config says whether it checks its GGUF (export.logits_check); True without a readable config."""
    try:
        import yaml

        raw = yaml.safe_load((Path(run_dir) / "config.yaml").read_text(encoding="utf-8")) or {}
        return bool((raw.get("export") or {}).get("logits_check", True))
    except Exception:  # noqa: BLE001  (a YAML mistake too: the page must open whatever a hand-edited config holds)
        return True


# ------------------------------------------------------------------------------------------------------------------
# The page
# ------------------------------------------------------------------------------------------------------------------

def build() -> None:
    st = state.get()
    form = st.export_form
    runs0 = exportable_runs(st.output_root())
    names = {r["path"]: r["name"] for r in runs0}
    wanted = st.monitor_job or (str(st.jobs.current_job_dir()) if st.jobs.current_job_dir() else "")
    if wanted not in names:
        wanted = runs0[0]["path"] if runs0 else ""
    form.setdefault("run", wanted)
    if form.get("run") not in names:
        form["run"] = wanted
    with frame("export"):
        page_title("Export", "Turn a checkpoint into a PEFT folder and a GGUF adapter, then copy it where LLM Suite "
                             "can use it.")

        with card("Export a checkpoint", "inventory_2"):
            if not names:
                ui.label("No run with a checkpoint yet. Train one first, or set the output folder in Settings.") \
                    .classes("rz-hint")
            run_sel = ui.select(names, label="Run", value=form["run"] or None).props("outlined dense").classes("w-full")
            step_sel = ui.select({}, label="Checkpoint").props("outlined dense").classes("w-64")
            missing_hint = ui.label("").classes("rz-hint")
            check_sw = ui.switch("Check the GGUF adapter against llama.cpp (needs a lot of RAM: about 38 GiB free for "
                                 "an 8B model)", value=True)
            ui.label("The PEFT folder and the GGUF adapter are always written. The check proves the conversion, not "
                     "that the adapter helps.").classes("rz-hint")
            with ui.row().classes("items-center gap-3"):
                export_btn = button("Export", icon="inventory_2", kind="primary").mark("export-button")
                stop_btn = button("Force stop", icon="stop_circle").mark("force-stop-button")
                stop_btn.set_visibility(False)
            status = ui.label("").classes("text-sm")
            log_box = ui.element("div").classes("rz-well w-full").style("max-height: 220px; overflow: auto")
            with log_box:
                log_label = ui.label("").style("white-space: pre-wrap; font-family: monospace; font-size: 12px")
            log_box.set_visibility(False)

        with card("Exports of this run", "folder_zip", "PEFT folder, GGUF adapter and the check's verdict."):
            results_box = ui.column().classes("w-full gap-3")

        with card("GGUF base cache", "storage", "The logits check converts the original base model to GGUF once and keeps "
                                                "the 2 most recently used. An 8B model's file is about 16 GB."):
            with ui.row().classes("items-center gap-3"):
                cache_label = ui.label("").classes("text-sm rulz-mono").mark("cache-label")
                clear_btn = button("Clear GGUF cache", icon="delete_sweep").mark("clear-cache-button")

        with card("Copy GGUF to folder", "file_copy", "Copies the adapter file. A file of the same name is never "
                                                      "overwritten: the copy gets -2, -3 ..."):
            gguf_sel = ui.select({}, label="GGUF file").props("outlined dense").classes("w-full")
            target = folder_input("Folder", default_copy_folder(st.settings), title="Choose the folder to copy into",
                                  hint="Starts at LLM Suite's models folder (its settings.json) or the override in "
                                       "Settings.")
            copy_btn = button("Copy GGUF to folder", icon="file_copy")
            copy_status = ui.label("").classes("text-sm rulz-mono")

        # ----------------------------------------------------------------------------------------------------------
        def fill_steps() -> None:
            run_dir = run_sel.value
            opts = run_checkpoint_options(run_dir) if run_dir else {}
            step_sel.set_options(opts, value=next(iter(opts), None))
            note = unavailable_checkpoints_text(run_dir) if run_dir else ""
            missing_hint.set_text(note)
            missing_hint.set_visibility(bool(note))
            if run_dir:
                check_sw.set_value(run_wants_check(run_dir))
            fill_results()

        def fill_results() -> None:
            run_dir = run_sel.value
            exports = list_exports(run_dir) if run_dir else []
            results_box.clear()
            gg = gguf_options(run_dir) if run_dir else {}
            gguf_sel.set_options(gg, value=next(iter(gg), None))
            with results_box:
                if not exports:
                    ui.label("Nothing exported yet.").classes("rz-hint")
                for e in exports:
                    with ui.column().classes("w-full gap-1"):
                        ui.label(e["name"]).classes("rz-card-title")
                        if e["peft"]:
                            row("PEFT folder", e["peft"], run_dir)
                        for g in e["gguf"]:
                            row("GGUF adapter", g, run_dir)
                        for line in check_lines(e["check"]):
                            ui.label(line).classes("text-sm rz-num")
                        if not e["gguf"]:
                            ui.label("No GGUF adapter in this export.").classes("rz-hint")

        def row(label: str, path: str, run_dir: str) -> None:
            target_dir = run_folder_target(run_dir, path)
            with ui.row().classes("items-center gap-2 no-wrap"):
                ui.label(f"{label}: {path}").classes("text-sm rulz-mono")
                if target_dir is not None:
                    ui.button(icon="folder_open", on_click=lambda _e, t=target_dir: open_folder(t), color=None) \
                        .props("flat round dense").classes("rz-icon-btn").tooltip("Show in the file manager")

        run_sel.on_value_change(lambda e: (form.__setitem__("run", e.value), fill_steps()))

        def start_export() -> None:
            run_dir, step = run_sel.value, step_sel.value
            if not run_dir or step is None:
                notify_error("Choose a run and a checkpoint first.")
                return
            out = export_dir(run_dir, int(step))
            try:
                st.export.start(out, None, run_dir=run_dir, step=int(step), check=bool(check_sw.value))
            except (JobError, OSError) as e:
                notify_error(e)
                return
            notify_ok("Export started.")
            tick()

        export_btn.on_click(start_export)

        def refresh_cache() -> tuple[int, int]:
            try:
                usage = gguf_mod.cache_usage()
            except OSError:
                usage = (0, 0)
            cache_label.set_text(cache_text(*usage))
            return usage

        async def clear_cache() -> None:
            if st.export.is_running():
                notify_error("An export is running: wait for it to end.")
                return
            files, size = refresh_cache()
            if not files:
                notify_ok("The GGUF cache is empty.")
                return
            if not await confirm("Clear the GGUF cache?", clear_confirm_text(files, size), ok_label="Delete",
                                 primary=False):
                return
            if cache_busy():  # an export or a training run may have started while the dialog was open
                notify_error("An export or a training run is using the cache: wait for it to end.")
                return
            try:
                n, freed = await run.io_bound(gguf_mod.clear_cache)
                left, _left_size = await run.io_bound(gguf_mod.cache_usage)
            except OSError as e:
                notify_error(f"Could not clear the cache: {e}")
                refresh_cache()
                return
            refresh_cache()
            done = f"Deleted {n} cached base GGUF{'' if n == 1 else 's'} ({freed / 1024 ** 3:.1f} GB)."
            if left:
                notify_error(f"{done} {left} could not be deleted: another program may have them open.")
            else:
                notify_ok(done)

        clear_btn.on_click(clear_cache)

        def cache_busy() -> bool:
            """An export or a training run (its own export at the end runs the logits check on a cached base GGUF)."""
            return st.export.is_running() or st.jobs.is_running()

        async def force_stop() -> None:
            if not st.export.is_running():
                return
            if not await confirm("Stop the export?", "Stop the export now? Files it has not finished are not kept.",
                                 ok_label="Stop export", primary=False):
                return
            try:
                stopped = await run.io_bound(st.export.force_stop)  # may wait seconds for the processes to end
            except JobError as e:
                notify_error(e)
                return
            if stopped:
                notify_ok("Export stopped")
            else:
                notify_ok("No export was running.")
            tick()

        stop_btn.on_click(force_stop)

        async def do_copy() -> None:
            src, dst = gguf_sel.value, (target.value or "").strip()
            if not src:
                notify_error("There is no GGUF file to copy yet. Export first.")
                return
            if not dst:
                notify_error("Choose the folder to copy into.")
                return
            copy_btn.set_enabled(False)  # a big file takes a while: a second click would make a second copy
            copy_status.set_text("Copying ...")
            try:
                written = await run.io_bound(copy_unique, src, dst)
            except OSError as e:
                copy_status.set_text("")
                notify_error(f"Could not copy: {e}")
                return
            finally:
                copy_btn.set_enabled(True)
            copy_status.set_text(f"Copied to {written}")
            notify_ok(f"Copied to {written}")

        copy_btn.on_click(do_copy)
        shown: dict[str, Any] = {}

        def tick() -> None:
            running = st.export.is_running()
            gpu_busy = st.jobs.is_running() or st.fit.is_running()
            export_btn.set_enabled(not running and not gpu_busy and step_sel.value is not None)
            stop_btn.set_visibility(running)
            clear_btn.set_enabled(not cache_busy())
            if shown.get("running") != running:  # an export ends: the converter may have added a base GGUF
                shown["running"] = running
                refresh_cache()
            if running:
                status.set_text("Exporting... the converter and the check can take several minutes.")
                log_box.set_visibility(True)
                log_label.set_text(st.export.tail(LOG_LINES))
                return
            if gpu_busy:
                status.set_text("Training or a fit check is running: an export waits for it to end.")
            work = st.export.current_job_dir()
            if work is None or Path(work).parent.parent != Path(run_sel.value or "."):
                log_box.set_visibility(False)
                if not gpu_busy:
                    status.set_text("")
                return
            exit_info = st.export.last_exit()
            entry = export_entry(work)
            sig = (str(work), entry["peft"], tuple(entry["gguf"]), repr(entry["check"]),
                   exit_info["exit_code"] if exit_info else None)
            if shown.get("sig") != sig:
                shown["sig"] = sig
                fill_results()
            if exit_info is not None and exit_info["exit_code"] not in (0,):
                status.set_text(exit_text(exit_info))
                last = tail_lines(Path(work) / st.export.log_name, LOG_LINES)
                log_box.set_visibility(bool(last))
                log_label.set_text(last)
            elif exit_info is not None:
                status.set_text("Exported.")
                log_box.set_visibility(False)

        fill_steps()
        refresh_cache()
        tick()
        ui.timer(1.0, tick)
