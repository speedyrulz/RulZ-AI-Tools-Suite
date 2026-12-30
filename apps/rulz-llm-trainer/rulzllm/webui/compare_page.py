"""Compare page: side-by-side probe answers with blind A/B voting, and LLM Suite task scores.

Modeled on RulZ Music Trainer's `compare_page.py`. Reads `<job>/probes/step-<N>.jsonl` (base = step 0; each row is
`{id, step, text, tokens, seconds, finish, prompt_tokens, reason?}`: the evaluation engine does not copy the prompt into
the rows, so the prompts are read from the probes file the run's config.yaml names), writes blind votes atomically to
`<job>/votes.json` via `votes.py`, and embeds the Task scores section (`taskscores_page.py`) and the Runs tab that
overlays several runs (`compare_runs.py`).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from nicegui import ui

from . import compare_runs, state, taskscores_page, votes
from .frame import frame, notify_error, notify_ok
from .jobs import list_runs, read_status
from .theme import button, focus_later
from .widgets import card, page_title


# ------------------------------------------------------------------------------------------------------------------
# Pure helpers: reading probes and prompts
# ------------------------------------------------------------------------------------------------------------------

def step_label(step: int, start: dict | None = None) -> str:
    """`start`: status.json `start` of a continued run, whose step 0 is the earlier run's adapter."""
    if int(step) != 0:
        return f"Step {int(step)}"
    if isinstance(start, dict) and start.get("run"):
        return f"Step 0 ({start['run']}, step {start.get('step')})"
    return "Base (step 0)"


def probe_steps(job_dir: str | Path) -> list[int]:
    """Steps with a `<job>/probes/step-<N>.jsonl` file on disk, oldest first (0 = base)."""
    steps: list[int] = []
    try:
        entries = list((Path(job_dir) / "probes").iterdir())
    except OSError:
        return []
    for p in entries:
        m = re.fullmatch(r"step-(\d+)\.jsonl", p.name)
        if m and p.is_file():
            steps.append(int(m.group(1)))
    return sorted(steps)


def read_probes(job_dir: str | Path, step: int) -> dict[str, dict[str, Any]]:
    """Read `<job>/probes/step-<step>.jsonl` into `{probe_id: record}`, preserving order."""
    path = Path(job_dir) / "probes" / f"step-{int(step)}.jsonl"
    out: dict[str, dict[str, Any]] = {}
    try:
        # not splitlines(): an answer may hold a raw U+2028, U+2029 or U+0085, which that would cut in two
        lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    except OSError:
        return out
    for idx, line in enumerate(lines, start=1):
        text = line.strip()
        if not text:
            continue
        try:
            rec = json.loads(text)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        pid = str(rec.get("id") or f"p{idx}")
        out[pid] = rec
    return out


def _content_text(content: Any) -> str:
    """A message's content as text: a string as it is, a list of parts by their text, nothing for null."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(part.get("text")) if isinstance(part, dict) and part.get("text") is not None
                         else (part if isinstance(part, str) else "") for part in content).strip()
    return "" if content is None else str(content)


def _format_prompt(obj: dict[str, Any]) -> str:
    """The prompt of a probes-file row as text: its `prompt`, or its `messages` one per line as "[role] content" (a
    tool call is shown by its name)."""
    if isinstance(obj.get("prompt"), str) and obj["prompt"].strip():
        return obj["prompt"].strip()
    msgs = obj.get("messages")
    if isinstance(msgs, list):
        parts = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user")
            body = _content_text(m.get("content"))
            for call in m.get("tool_calls") or []:
                fn = call.get("function") if isinstance(call, dict) and isinstance(call.get("function"), dict) else {}
                body += (" " if body else "") + f"(calls {fn.get('name') or 'a tool'})"
            parts.append(f"[{role}] {body}".rstrip())
        return "\n".join(parts).strip()
    return ""


def prompts_copy_of(job_dir: str | Path) -> Path | None:
    """`<job>/probes/<name>` when `probes/manifest.json` names a copy of the prompts (`"prompts": "prompts.jsonl"`, one
    row `{id, messages}` per probe, which the evaluation engine writes beside the answers) and the file is there."""
    try:
        name = json.loads((Path(job_dir) / "probes" / "manifest.json").read_text(encoding="utf-8")).get("prompts")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(name, str) or not name or Path(name).name != name:
        return None
    path = Path(job_dir) / "probes" / name
    return path if path.is_file() else None


def probes_file_of(job_dir: str | Path, cwd: str | Path | None = None) -> Path | None:
    """The probes file the run's `<job>/config.yaml` names (`eval.probes`), or None when it names none or cannot be
    read. A relative path is looked for where the trainer ran (`cwd`), then in the run folder."""
    try:
        import yaml

        raw = yaml.safe_load((Path(job_dir) / "config.yaml").read_text(encoding="utf-8")) or {}
        name = str((raw.get("eval") or {}).get("probes") or "").strip()
    except Exception:  # noqa: BLE001
        return None
    if not name:
        return None
    path = Path(name)
    if not path.is_absolute():
        for base in (cwd, job_dir):
            if base is not None and (Path(base) / path).is_file():
                return Path(base) / path
    return path


def read_probe_prompts(job_dir: str | Path, cwd: str | Path | None = None) -> dict[str, str]:
    """Prompt text per probe id from the probes file the run was configured with (an empty dict when there is none or it
    cannot be read). The ids are the evaluation engine's: the row's `id`, else `probe-<line or element number>`."""
    path = prompts_copy_of(job_dir)  # the prompts the answers came from, kept with them
    if path is None:
        path = probes_file_of(job_dir, cwd)
    if path is None:
        return {}
    from rulzllm.data.formats import iter_json_rows

    out: dict[str, str] = {}
    try:
        for index, obj, err in iter_json_rows(path):
            if err or not isinstance(obj, dict):
                continue
            pid = str(obj["id"]) if obj.get("id") not in (None, "") else f"probe-{index}"
            text = _format_prompt(obj)
            if text and pid not in out:
                out[pid] = text
    except (OSError, ValueError):  # DataError (a file that is not UTF-8) is a ValueError
        return {}
    return out


def prompts_note(job_dir: str | Path, prompts: dict[str, str], cwd: str | Path | None = None) -> str | None:
    """A warning when the prompts shown may not be the ones the answers are to: no probes file to read, or a file that
    changed since the run's answers (the sha256 in `probes/manifest.json`, which rulzllm.evals writes). None when all is
    well."""
    if prompts_copy_of(job_dir) is not None and prompts:
        return None  # the copy is the prompt each answer was made from: it cannot have changed
    path = probes_file_of(job_dir, cwd)
    if path is None or not prompts:
        return ("The probes file of this run could not be read, so the prompts are not shown." if path is not None
                else "This run's config names no probes file, so the prompts are not shown.")
    try:
        want = json.loads((Path(job_dir) / "probes" / "manifest.json").read_text(encoding="utf-8")).get("probes_sha256")
        h = hashlib.sha256()
        h.update(path.read_bytes())
        h.update(b"\x00")
    except (OSError, ValueError, AttributeError):
        return None
    if want and h.hexdigest() != want:
        return "The probes file changed after these answers were made, so a prompt shown here may not be the one answered."
    return None


def common_probe_ids(probes_a: dict[str, dict], probes_b: dict[str, dict]) -> list[str]:
    """Probe ids present in both steps, preserving step A's order."""
    return [pid for pid in probes_a if pid in probes_b]


def format_tally_line(pair: tuple[int, int], counts: dict[str, int], start: dict | None = None) -> str:
    lo, hi = pair
    ties = counts["ties"]
    tie_part = f", {ties} {'tie' if ties == 1 else 'ties'}" if ties else ""
    return (f"{step_label(lo, start)} vs {step_label(hi, start)}: {counts['a_wins']} – {counts['b_wins']}{tie_part} "
            f"({counts['total']} total)")


def _meta_line(rec: dict[str, Any]) -> str:
    bits = []
    if rec.get("finish") not in ("refused", "oom"):
        if rec.get("tokens") is not None:
            bits.append(f"{rec['tokens']} tokens")
        if isinstance(rec.get("seconds"), (int, float)):
            bits.append(f"{float(rec['seconds']):.1f} s")
    if rec.get("finish"):
        bits.append({"stop": "ended its turn", "length": "cut at the answer limit", "refused": "not run",
                     "oom": "out of memory"}.get(str(rec["finish"]), str(rec["finish"])))
    return " · ".join(bits)


def answer_text(rec: dict[str, Any]) -> str:
    """What to show for one answer: its text; for a probe that was not run (too long, out of memory) the reason; for an
    empty answer a plain note."""
    text = str(rec.get("text") or "")
    if rec.get("finish") in ("refused", "oom"):
        return str(rec.get("reason") or "This probe was not run.")
    return text if text.strip() else "(an empty answer)"


# ------------------------------------------------------------------------------------------------------------------
# The page
# ------------------------------------------------------------------------------------------------------------------

def build() -> None:
    st = state.get()
    runs0 = list_runs(st.output_root())
    run_names = {r["path"]: r["name"] for r in runs0}
    default_run = st.monitor_job if st.monitor_job in run_names else ""
    if not default_run:
        # prefer the newest run that already has probe files
        default_run = next((r["path"] for r in runs0 if probe_steps(r["path"])), runs0[0]["path"] if runs0 else "")

    view: dict[str, Any] = {
        "probes_a": {}, "probes_b": {}, "prompts": {}, "probe_ids": [], "index": 0,
        "slots": (0, 0), "voted": False, "quiet": False,
    }

    with frame("compare") as look:
        page_title("Compare", "Read probe answers side by side, vote blind, run LLM Suite task scores, and compare "
                              "runs.")

        with card("Run", "folder_open") as run_card:
            if not run_names:
                ui.label("No runs in the output folder yet. Start a run on the Train page.").classes("rz-hint")
            run_sel = ui.select(run_names, label="Run", value=default_run or None) \
                .props("outlined dense").classes("w-full").mark("compare-run")

        with ui.tabs().props("no-caps").classes("rz-tabs w-full") as tabs:
            tab_probes = ui.tab("probes", label="Probe answers", icon="compare")
            tab_scores = ui.tab("taskscores", label="Task scores", icon="leaderboard")
            tab_runs = ui.tab("runs", label="Runs", icon="stacked_line_chart")
        # the Runs tab picks its own runs: the one picked above means nothing there
        run_card.bind_visibility_from(tabs, "value", backward=lambda v: v not in ("runs", tab_runs))

        with ui.tab_panels(tabs, value=tab_probes).classes("w-full bg-transparent p-0"):
            with ui.tab_panel(tab_probes).classes("p-0 gap-4 flex flex-col"):
                with card("Choose two checkpoints", "compare",
                          "Compare step 0 (the base model, or for a continued run the adapter it started from) "
                          "against a checkpoint, or two checkpoints of the same run."):
                    with ui.row().classes("w-full gap-4 items-start"):
                        with ui.column().classes("flex-1 min-w-[200px]"):
                            step_a_sel = ui.select({}, label="Side A").props("outlined dense").classes("w-full") \
                                .mark("step-a")
                        with ui.column().classes("flex-1 min-w-[200px]"):
                            step_b_sel = ui.select({}, label="Side B").props("outlined dense").classes("w-full") \
                                .mark("step-b")
                    with ui.row().classes("w-full items-center gap-4"):
                        probe_sel = ui.select({}, label="Probe").props("outlined dense").classes("min-w-[260px]") \
                            .mark("probe-select")
                        blind_sw = ui.switch("Blind mode", value=True).mark("blind-mode")
                        button("Previous", icon="chevron_left", on_click=lambda: move_probe(-1)).mark("prev-probe")
                        next_btn = button("Next", icon="chevron_right", on_click=lambda: move_probe(1)).mark("next-probe")
                    probe_status = ui.label("").classes("rz-hint")
                    prompt_note = ui.label("").classes("text-sm rz-warn").mark("prompt-note")
                    prompt_note.set_visibility(False)

                answer_area = ui.column().classes("w-full gap-3")
                tally_area = ui.column().classes("w-full gap-3")

            with ui.tab_panel(tab_scores).classes("p-0 gap-4 flex flex-col"):
                refresh_taskscores = taskscores_page.build_section(
                    st, lambda: Path(run_sel.value) if run_sel.value else None
                )

            with ui.tab_panel(tab_runs).classes("p-0 gap-4 flex flex-col"):
                compare_runs.build_section(st, look)

        # ----------------------------------------------------------------------------------------------------------
        def current_run_dir() -> Path | None:
            return Path(run_sel.value) if run_sel.value else None

        def fill_steps() -> None:
            job_dir = current_run_dir()
            steps = probe_steps(job_dir) if job_dir else []
            view["start"] = (read_status(job_dir) or {}).get("start") if job_dir else None
            opts = {s: step_label(s, view["start"]) for s in steps}
            view["quiet"] = True
            val_a = steps[0] if steps else None
            val_b = steps[-1] if len(steps) >= 2 else (steps[0] if steps else None)
            step_a_sel.set_options(opts, value=val_a)
            step_b_sel.set_options(opts, value=val_b)
            view["quiet"] = False
            view["prompts"] = read_probe_prompts(job_dir, st.jobs.cwd) if job_dir else {}
            note = prompts_note(job_dir, view["prompts"], st.jobs.cwd) if job_dir and probe_steps(job_dir) else None
            prompt_note.set_text(note or "")
            prompt_note.set_visibility(bool(note))
            choices_changed()
            refresh_tally()
            refresh_taskscores()

        def choices_changed() -> None:
            job_dir = current_run_dir()
            sa, sb = step_a_sel.value, step_b_sel.value
            view["probe_ids"], view["index"] = [], 0
            if job_dir is None:
                probe_status.set_text("Pick a run first.")
            elif sa is None or sb is None:
                probe_status.set_text("This run has no probe answers yet. Set a probes file on the Train page.")
            elif int(sa) == int(sb):
                zero = "step 0" if view.get("start") else "Base"
                probe_status.set_text(f"Pick two different checkpoints (or {zero} vs a checkpoint).")
            else:
                view["probes_a"] = read_probes(job_dir, int(sa))
                view["probes_b"] = read_probes(job_dir, int(sb))
                view["probe_ids"] = common_probe_ids(view["probes_a"], view["probes_b"])
                if not view["probe_ids"]:
                    probe_status.set_text("These two checkpoints have no probes in common.")
                else:
                    probe_status.set_text(f"{len(view['probe_ids'])} probes in common.")
            p_opts = {i: pid for i, pid in enumerate(view["probe_ids"])}
            view["quiet"] = True
            probe_sel.set_options(p_opts, value=0 if p_opts else None)
            view["quiet"] = False
            show_probe()

        def move_probe(delta: int) -> None:
            if not view["probe_ids"]:
                return
            nxt = max(0, min(len(view["probe_ids"]) - 1, view["index"] + delta))
            if nxt != view["index"]:
                view["index"] = nxt
                view["quiet"] = True
                probe_sel.set_value(nxt)
                view["quiet"] = False
                show_probe()

        def show_probe() -> None:
            answer_area.clear()
            view["voted"] = False
            if not view["probe_ids"]:
                return
            sa, sb = int(step_a_sel.value), int(step_b_sel.value)
            pid = view["probe_ids"][view["index"]]
            rec_by_step = {sa: view["probes_a"][pid], sb: view["probes_b"][pid]}
            blind = bool(blind_sw.value)
            left_step, right_step = votes.shuffle_sides(sa, sb) if blind else (sa, sb)
            view["slots"] = (left_step, right_step)
            left_title = "Answer X" if blind else f"A: {step_label(left_step, view.get('start'))}"
            right_title = "Answer Y" if blind else f"B: {step_label(right_step, view.get('start'))}"
            prompt_text = (view["prompts"].get(pid)
                           or _format_prompt(rec_by_step[sa])
                           or _format_prompt(rec_by_step[sb]))

            with answer_area:
                with card(f"Probe: {pid}", "question_answer"):
                    if prompt_text:
                        ui.label("Prompt").classes("rz-hint")
                        ui.label(prompt_text).classes("rz-well w-full text-sm whitespace-pre-wrap").mark("probe-prompt")
                    else:
                        ui.label("The prompt of this probe is not available.").classes("rz-hint")
                    with ui.row().classes("w-full gap-4 items-stretch"):
                        for side_mark, title, stp in (("left", left_title, left_step),
                                                      ("right", right_title, right_step)):
                            rec = rec_by_step[stp]
                            with ui.column().classes("rz-step-card gap-2 flex-1 min-w-[260px]") \
                                    .mark(f"answer-{side_mark}"):
                                ui.label(title).classes("rz-card-title")
                                ui.label(answer_text(rec)).classes("text-sm whitespace-pre-wrap").mark(f"text-{side_mark}")
                                meta = _meta_line(rec)
                                if meta:
                                    ui.label(meta).classes("rz-hint rz-num")
                    if blind:
                        with ui.row().classes("items-center gap-2 pt-2"):
                            button("X is better", icon="looks_one", on_click=lambda: cast_vote("left")) \
                                .mark("vote-left")
                            button("Y is better", icon="looks_two", on_click=lambda: cast_vote("right")) \
                                .mark("vote-right")
                            button("Tie", icon="drag_handle", on_click=lambda: cast_vote("tie")).mark("vote-tie")
                        ui.label("Checkpoint labels are hidden until you vote.").classes("rz-hint")
                        view["reveal"] = ui.column().classes("w-full gap-1")

        def cast_vote(choice: str) -> None:
            job_dir = current_run_dir()
            if job_dir is None or view["voted"] or not view["probe_ids"] or not blind_sw.value:
                return
            sa, sb = int(step_a_sel.value), int(step_b_sel.value)
            left_step, right_step = view["slots"]
            pid = view["probe_ids"][view["index"]]
            try:
                saved = votes.record(job_dir, sa, sb, pid, left_step, right_step, choice, blind=True)
            except Exception as e:  # noqa: BLE001  (the probe stays open for another try)
                notify_error(f"Could not save the vote: {e}")
                return
            view["voted"] = True
            with view["reveal"]:
                start = view.get("start")
                ui.label(f"X was {step_label(left_step, start)}; Y was {step_label(right_step, start)}") \
                    .classes("text-sm rulz-mono").mark("vote-reveal")
                w_step = saved["winner_step"]
                verdict = "You voted: tie." if w_step is None else f"You voted: {step_label(w_step, start)} is better."
                ui.label(verdict).classes("text-sm rz-ok").mark("vote-verdict")
                with ui.row().classes("items-center gap-2 pt-1"):
                    if view["index"] + 1 < len(view["probe_ids"]):
                        button("Next probe", icon="skip_next", on_click=lambda: move_probe(1)).mark("next-after-vote")
                    button("Vote again", icon="shuffle", on_click=show_probe).mark("vote-again")
            refresh_tally()

        def do_undo() -> None:
            job_dir = current_run_dir()
            if job_dir is None:
                return
            try:
                removed = votes.undo_last(job_dir)
            except Exception as e:  # noqa: BLE001
                notify_error(f"Could not undo the vote: {e}")
                return
            if removed is None:
                notify_error("No votes to undo.")
                return
            notify_ok(f"Undid last vote on probe {removed.get('probe_id', '')}.")
            refresh_tally()
            # the button just pressed was drawn again: its successor, or Next when no vote is left to undo
            with tally_area:  # not where the click came from: that button is gone
                focus_later(view["undo"] if view["undo"].enabled else next_btn)

        def refresh_tally() -> None:
            tally_area.clear()
            job_dir = current_run_dir()
            if job_dir is None:
                return
            all_votes = votes.load(job_dir)
            table = votes.tally(job_dir)
            with tally_area:
                with card("Blind vote tally", "how_to_vote",
                          "Per checkpoint pair; latest blind vote per probe counts."):
                    if not table:
                        ui.label("No blind votes yet.").classes("rz-hint").mark("no-votes")
                    else:
                        for pair, counts in sorted(table.items()):
                            ui.label(format_tally_line(pair, counts, view.get("start"))).classes("text-sm rz-num") \
                                .mark(f"tally-{pair[0]}-{pair[1]}")
                    with ui.row().classes("items-center gap-2 pt-1"):
                        undo_btn = button("Undo last vote", icon="undo", on_click=do_undo).mark("undo-vote")
                        undo_btn.set_enabled(bool(all_votes))
                        view["undo"] = undo_btn

        def when_user(fn):
            return lambda _: None if view.get("quiet") else fn()

        fill_steps()
        run_sel.on_value_change(when_user(fill_steps))
        step_a_sel.on_value_change(when_user(choices_changed))
        step_b_sel.on_value_change(when_user(choices_changed))
        probe_sel.on_value_change(lambda e: None if view.get("quiet") or e.value is None
                                  else (view.__setitem__("index", int(e.value)), show_probe()))
        blind_sw.on_value_change(lambda _: show_probe())
