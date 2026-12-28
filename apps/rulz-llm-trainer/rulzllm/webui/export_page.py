"""Export page: pick a run and a checkpoint, export it (PEFT folder + GGUF adapter, optionally checked against
llama.cpp), and copy the GGUF file to a folder (LLM Suite's models folder by default).

The checkpoints are marked **Best** (lowest held-out loss) and **Pinned** (never deleted), and can be pinned here and
on the Monitor page, which uses the same helpers.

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
import time
from pathlib import Path
from typing import Any

from nicegui import run, ui

from rulzllm import keep as keepio
from rulzllm.export import gguf as gguf_mod
from . import settings as settings_mod
from . import state
from .frame import confirm, frame, notify_error, notify_ok, open_folder
from .jobs import (JobError, export_dir, export_entry, list_checkpoints, list_exports, list_runs, read_status,
                   run_folder_target, tail_lines)
from .theme import button
from .widgets import card, folder_input, page_title

LOG_LINES = 14
PINS_RETRY_SECONDS = 5.0  # reading a locked pins file waits a moment, so it is not tried again at every tick
_status_cache: dict[str, tuple[tuple, dict]] = {}  # status.json -> ((inode, mtime_ns, size), content)
_pins_cache: dict[str, tuple[tuple, float, set[int] | None, str]] = {}  # pins.json -> (stamp, read at, pins, why not)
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
    exports, status = list_exports(run_dir), cached_status(run_dir)
    tags, best = export_tags(exports, status, run_dir), _best_to_have(exports, status, run_dir)
    for e in exports:
        for g in e["gguf"]:
            # export/ of a stopped and resumed run has a GGUF of each end: each file's own name says its step
            marks, m = tags[e["path"]], _GGUF_STEP.search(Path(g).name)
            if m is not None:
                step = int(m.group(1))
                marks = (["Last step"] if e["name"] == "export" and step == _ended_step(status) else []) \
                    + (["Best"] if step == best else [])
            out[g] = f"{Path(g).name}  ({', '.join([e['name'], *(t.lower() for t in marks)])})"
    return out


def _stamp(path: Path) -> tuple | None:
    """What changes when a file is replaced; None when it cannot be looked at."""
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_ino, info.st_mtime_ns, info.st_size


def cached_status(run_dir: str | Path) -> dict | None:
    """status.json, parsed again only when it was replaced: it holds every loss, too much to parse every second."""
    path = Path(run_dir) / "status.json"
    stamp = _stamp(path)
    hit = _status_cache.get(str(path))
    if hit is not None and hit[0] == stamp:
        return hit[1]
    status = read_status(run_dir)
    if status is not None and stamp is not None:
        _status_cache[str(path)] = (stamp, status)
    return status


def pins_state(run_dir: str | Path) -> tuple[set[int] | None, str]:
    """(pinned steps, "") as pins.json says, or (None, why) when the file cannot be read: then nothing is known."""
    path = keepio.pins_path(run_dir)
    stamp = _stamp(path)
    hit = _pins_cache.get(str(path))
    if hit is not None and hit[0] == stamp and (hit[2] is not None or time.monotonic() - hit[1] < PINS_RETRY_SECONDS):
        return hit[2], hit[3]
    try:
        pins, why = keepio.read_pins(run_dir), ""  # no file: no pins
    except keepio.PinError as e:
        pins, why = None, f"{e}. Until then no checkpoint of this run is deleted."
    _pins_cache[str(path)] = (stamp, time.monotonic(), pins, why)
    return pins, why


def pin_and_say(run_dir: str | Path, step: int, on: bool) -> None:
    """A click on Pin or Unpin: write it, and say what happened."""
    try:
        keepio.set_pin(run_dir, step, on)
    except keepio.PinError as e:
        notify_error(e)
    else:
        notify_ok(f"Pinned step {step}: it is not deleted." if on else
                  f"Unpinned step {step}: it can be deleted again when newer checkpoints are saved.")
    _pins_cache.pop(str(keepio.pins_path(run_dir)), None)  # show what the file says now


def checkpoint_marks(status: dict | None, run_dir: str | Path, pins: set[int] | None) -> list[dict]:
    """checkpoint_rows plus `loss` (the held-out loss at that step, or None), `best` (the lowest of them among the
    checkpoints on disk) and `pinned` (None when the pins are not known)."""
    rows = checkpoint_rows(status, run_dir)
    held = (status or {}).get("held_out")
    best = keepio.best_of(held, [r["step"] for r in rows if r["on_disk"]])
    for r in rows:
        own = keepio.best_of(held, [r["step"]])
        r.update(loss=None if own is None else own[1], best=best is not None and r["step"] == best[0],
                 pinned=None if pins is None else r["step"] in pins)
    return rows


def best_note(status: dict | None, rows: list[dict]) -> str:
    """One sentence when the Best mark alone would mislead: nothing beat the base model, or the best measurement has no
    checkpoint here. Empty otherwise, and for a run without checkpoints or held-out loss."""
    held = (status or {}).get("held_out")
    best = keepio.best_of(held)
    if best is None or not rows:
        return ""
    if keepio.beats_base(held, best[0]) is False:
        zero, loss = keepio.zero_name(status), keepio.base_loss(held)
        whose = (f"the base model's held-out loss of {loss:.4f}" if zero == "the base model" else
                 f"the held-out loss of {zero}, {loss:.4f},")
        return f"No checkpoint beat the starting point: {whose} is still the lowest."
    if not any(r["on_disk"] and r["step"] == best[0] for r in rows):
        return (f"The lowest held-out loss was at step {best[0]} ({best[1]:.4f}), but there is no checkpoint of that "
                "step here.")
    return ""


def checkpoint_labels(rows: list[dict], options: dict[int, str]) -> dict[int, str]:
    """The picker's labels: run_checkpoint_options with the marks of checkpoint_marks."""
    marks = {r["step"]: r for r in rows}
    out = {}
    for step, label in options.items():
        r = marks.get(step, {})
        bits = [label]
        if r.get("best"):
            bits.append(f"Best (held-out {r['loss']:.4f})")
        if r.get("pinned"):
            bits.append("Pinned")
        out[step] = ", ".join(bits)
    return out


_EXPORT_STEP = re.compile(r"^step-(\d+)-")
_GGUF_STEP = re.compile(r"-step(\d+)-lora")


def _export_step(entry: dict, status: dict | None) -> int | None:
    """The step an export folder holds: from its name (`exports/step-N-...`). The trainer's own `export/` holds the last
    step of a run that ended (its GGUF can be older: a conversion may have failed); until then, what its newest GGUF
    says."""
    m = _EXPORT_STEP.match(entry["name"])
    if m is None and _ended_step(status) is not None and entry["name"] == "export":
        return _ended_step(status)
    if m is None and entry["gguf"]:
        m = _GGUF_STEP.search(Path(entry["gguf"][0]).name)
    return None if m is None else int(m.group(1))


def _ended_step(status: dict | None) -> int | None:
    """The last step of a run that is over; None while it trains (again) or after a failure."""
    st = status or {}
    return st["step"] if st.get("state") in ("done", "stopped") and isinstance(st.get("step"), int) else None


def _best_to_have(exports: list[dict], status: dict | None, run_dir: str | Path) -> int | None:
    """The step with the lowest held-out loss among what can still be had: a checkpoint on disk or an export."""
    have = set(list_checkpoints(run_dir)) | {s for e in exports if (s := _export_step(e, status)) is not None}
    best = keepio.best_of((status or {}).get("held_out"), have)
    return None if best is None else best[0]


def export_tags(exports: list[dict], status: dict | None, run_dir: str | Path) -> dict[str, list[str]]:
    """{export path: ["Last step", "Best"]}: Last step is the trainer's own export/ of a run that is over (a resumed
    run's holds an older step until it ends); Best as in _best_to_have."""
    best, last = _best_to_have(exports, status, run_dir), _ended_step(status)
    return {e["path"]: (["Last step"] if e["name"] == "export" and last is not None else [])
            + (["Best"] if best is not None and _export_step(e, status) == best else []) for e in exports}


def export_title(name: str, tags: list[str]) -> None:
    """The heading of one export: its folder's name and what it is."""
    with ui.row().classes("items-center gap-2 no-wrap pt-2"):
        ui.label(name).classes("rz-card-title")
        for tag in tags:
            ui.badge(tag, color=None).classes("rz-badge rz-new" if tag == "Best" else "rz-badge")


def best_export_error(status: dict | None) -> str:
    """What to say when the trainer's export of the best checkpoint failed; empty when it did not."""
    info = (status or {}).get("best_export")
    if not isinstance(info, dict) or not info.get("error"):
        return ""
    return (f"The export of the best checkpoint (step {info.get('step')}) failed: {info['error']}. The run and its own "
            "export are not affected; the Export page can try again.")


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
            with ui.row().classes("items-center gap-3 no-wrap"):
                step_sel = ui.select({}, label="Checkpoint").props("outlined dense").classes("w-96")
                pin_btn = button("Pin", icon="push_pin").props("no-wrap").classes("shrink-0").mark("pin-button")
                pin_btn.tooltip("A pinned checkpoint is never deleted by the training run")
            pins_warning = ui.label("").classes("text-sm rz-warn")
            best_hint = ui.label("").classes("rz-hint")
            missing_hint = ui.label("").classes("rz-hint")
            check_sw = ui.switch("Check the GGUF adapter against llama.cpp (needs about 5 GB of free RAM for an "
                                 "8B model)", value=True)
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
        shown: dict[str, Any] = {}

        def fill_steps() -> None:
            run_dir = run_sel.value
            step_sel.set_options({}, value=None)  # another run: start at its newest checkpoint again
            shown.pop("marks", None)
            shown.pop("marks_run", None)
            refresh_marks()
            if run_dir:
                check_sw.set_value(run_wants_check(run_dir))
            fill_results()

        def refresh_marks() -> None:
            """The picker, the pin button and the sentences under them, when a checkpoint, a mark or a pin changed."""
            run_dir = run_sel.value
            status_now = cached_status(run_dir) if run_dir else None
            pins, why = pins_state(run_dir) if run_dir else (None, "")
            rows = checkpoint_marks(status_now, run_dir, pins) if run_dir else []
            st_ = status_now or {}
            sig = (run_dir, repr(rows), why, best_note(status_now, rows), repr(st_.get("best_export")),
                   repr(st_.get("exports")))
            if shown.get("marks") == sig:
                return
            shown["marks"] = sig
            options = checkpoint_labels(rows, run_checkpoint_options(run_dir)) if run_dir else {}
            step = step_sel.value if step_sel.value in options else next(iter(options), None)
            step_sel.set_options(options, value=step)
            for label, line in ((pins_warning, why), (best_hint, sig[3]),
                                (missing_hint, unavailable_checkpoints_text(run_dir) if run_dir else "")):
                label.set_text(line)
                label.set_visibility(bool(line))
            refresh_pin()
            if shown.get("marks_run") == run_dir:  # the run moved on while the page is open
                fill_results(keep_choice=True)
            shown["marks_run"] = run_dir

        def refresh_pin() -> None:
            run_dir, step = run_sel.value, step_sel.value
            pins = pins_state(run_dir)[0] if run_dir else None
            pin_btn.set_visibility(pins is not None and step is not None)  # unknown pins: no button claims either
            pin_btn.set_text("Unpin" if pins is not None and step in pins else "Pin")

        def toggle_pin() -> None:
            run_dir, step = run_sel.value, step_sel.value
            if not run_dir or step is None:
                return
            pin_and_say(run_dir, int(step), pin_btn.text == "Pin")  # what the button offered
            refresh_marks()
            refresh_pin()

        pin_btn.on_click(toggle_pin)
        step_sel.on_value_change(lambda _e: refresh_pin())

        def fill_results(keep_choice: bool = False) -> None:
            run_dir = run_sel.value
            exports = list_exports(run_dir) if run_dir else []
            status_now = cached_status(run_dir) if run_dir else None
            tags = export_tags(exports, status_now, run_dir) if run_dir else {}
            results_box.clear()
            gg = gguf_options(run_dir) if run_dir else {}
            chosen = gguf_sel.value if keep_choice and gguf_sel.value in gg else next(iter(gg), None)
            gguf_sel.set_options(gg, value=chosen)
            with results_box:
                failed = best_export_error(status_now)
                if failed:
                    ui.label(failed).classes("text-sm rz-err")
                if not exports:
                    ui.label("Nothing exported yet.").classes("rz-hint")
                for e in exports:
                    with ui.column().classes("w-full gap-1"):
                        export_title(e["name"], tags[e["path"]])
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
                        .props('flat round dense aria-label="Show in the file manager"').classes("rz-icon-btn") \
                        .tooltip("Show in the file manager")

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

        def tick() -> None:
            refresh_marks()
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
