"""Runs tab: find RulZ AI Trainer run folders, show likeness over steps, best checkpoints with probe images, detected
flaws, flaws ticked from the images, proposed fixes and the exported next config."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from nicegui import background_tasks, context, ui

from .. import (advisor, bridge, diagnose, flaws, flawspot, heldout, marks, photos, race, races, runs, settings,
                yourruns)
from ..knowledge import load_yaml
from . import common, photos_section, theme
from .common import AppState, Output

log = logging.getLogger("rulz_optimizer")

LIVE_SECONDS = 60  # how often the Live check re-reads a run that is not finished
MAX_SETTING_ROWS = 40  # rows of "Settings that differ" shown before "and N more"
MARK_LOOK = (("good", "Good", "thumb_up_off_alt", "thumb_up"), ("ok", "OK", "thumbs_up_down", "thumbs_up_down"),
             ("bad", "Bad", "thumb_down_off_alt", "thumb_down"))  # mark, word, icon off, icon selected
MARK_HINT = "Marks stay on this PC. The Recommend tab uses them to pick your best run."
LIVE_HINT = "This view checks for new data every minute. A vast.ai run is only as fresh as its last pull."
REVIEWED_LABEL = "I have looked at this run"
REVIEWED_HINT = "Only then does a flaw you did not tick count as not there. Your ticks are saved on this PC."
REVIEW_OUTDATED = "This run has changed since you looked at it. Look at the images again, then tick the box."
FLAW_LOOK = {"gone": ("Gone", "check_circle", "rz-ok"), "still there": ("Still there", "error", "rz-warn"),
             "new": ("New", "add_circle", "rz-warn"), "not reviewed": ("Not reviewed", "visibility_off", "rulz-muted"),
             "cannot be judged": ("Cannot be judged", "help_outline", "rulz-muted")}


def status_line(text: str, icon: str, css: str) -> ui.row:
    """One line with an icon and a word-bearing text in a status colour (never colour alone)."""
    row = ui.row().classes("items-start gap-2 no-wrap w-full")
    with row:
        ui.icon(icon).classes(css)
        ui.label(text).classes(f"text-sm min-w-0 {css}")
    return row


def need_folder(path: Path) -> None:
    """load_run reads a folder that is gone as an empty run: say so instead. Blocking."""
    if not Path(path).is_dir():
        raise FileNotFoundError(f"the run folder was not found (deleted, or its drive is not connected): {path}")


def read_live(path: Path) -> tuple[Any, list[Any], float | None]:
    """Re-read a run folder: (the run, its live findings, the time of its newest data). Blocking: run it off the UI thread."""
    need_folder(path)
    run = runs.load_run(path)
    return run, diagnose.live_findings(run), runs.data_time(run)


class LiveCheck:
    """The "Live check" section of a run that is not finished: its contents are redrawn by tick(), nothing else on the
    page is touched, so the flaws and fixes the user ticked stay. The timer stops (stop()) when another run is opened
    (`alive` turns false), when the section is deleted, when the run is seen finished, or with the client."""

    def __init__(self, run: Any, findings: list[Any], when: float | None, alive: Callable[[], bool],
                 reload: Callable[[], Any]) -> None:
        self.run, self.alive, self.busy, self.stopped = run, alive, False, False
        with common.section("Live check", "monitor_heart", view="overview"):
            self.box = ui.column().classes("w-full gap-1")
            self.draw(findings, when)
            common.secondary_button("Reload run", "refresh", reload, small=True)
            # weak: state.live_check holds this object while its section is shown
            # immediate=False: the run was just read to draw this section; the first re-read is a minute later
            self.timer = ui.timer(LIVE_SECONDS, common.weak_call(self.tick), immediate=False)

    def draw(self, findings: list[Any], when: float | None) -> None:
        self.box.clear()
        with self.box:
            age = "no run data yet" if when is None else runs.data_age_text(time.time() - when)
            ui.label(f"Data from {age}.").classes("text-sm rulz-muted")
            ui.label(LIVE_HINT).classes("text-xs rulz-faint")
            for f in findings:
                bad = f.severity == "bad"
                status_line(f"{'Problem' if bad else 'Warning'}: {f.detail}", "error" if bad else "warning",
                            "rz-err" if bad else "rz-warn")
            if not findings:
                with ui.row().classes("items-center gap-2 no-wrap"):
                    ui.icon("check_circle").classes("rulz-muted")
                    ui.label("No warning signs so far.").classes("text-sm rulz-muted")

    def stop(self) -> None:
        self.stopped = True
        try:
            self.timer.deactivate()
            self.timer.cancel()
        except Exception:  # noqa: BLE001  (already gone with its section)
            pass

    async def tick(self) -> None:
        """One refresh. Skipped while the last one still runs; stops itself when it is no longer wanted."""
        if self.stopped:
            return
        if self.busy:
            return
        if self.box.is_deleted or not self.alive():
            self.stop()
            return
        self.busy = True
        try:
            try:
                run, findings, when = await common.io(read_live, self.run.path)
            except Exception as e:  # noqa: BLE001
                err = f"Could not re-read the run: {e}"
                if not self.stopped and not self.box.is_deleted and self.alive():
                    self.box.clear()
                    with self.box:
                        ui.label(err).classes("text-sm rulz-muted")
                return
            if self.box.is_deleted or not self.alive():
                self.stop()
                return
            if run.finished:
                self.box.clear()
                with self.box:
                    error = runs.run_error(run)
                    common.banner((f"The run stopped with an error: {error}" if error else "The run has finished.")
                                  + " Reload run for the full diagnosis.", "error" if error else "info", "info")
                self.stop()
                return
            self.draw(findings, when)
        finally:
            self.busy = False


def load_lineage(run: Any, candidates: list[Path]) -> tuple | None:
    """What links this run to the run its config was made from, for the "Did the fix work?" section. Blocking.
    None: no export record. ("missing", record). ("error", record, text).
    ("ok", record, Comparison, the parent Run)."""
    from .. import lineage

    record = lineage.find_parent(run.job, run=run)
    if record is None:
        return None
    try:
        folder = lineage.locate_parent_run(record, candidates, exclude=run.path)
        if folder is None:
            return ("missing", record)
        parent = runs.load_run(folder)
        return ("ok", record, lineage.compare(parent, run, record), parent)
    except Exception as e:  # noqa: BLE001
        return ("error", record, str(e))


def _legacy_is_this_runs(entry: dict, config_time: float | None) -> bool:
    """Is a per-folder mark (the older `folder:<path>` key) this run's? Yes when it kept no time, or its time is within
    yourruns.FOLDER_MARK_WINDOW of the folder's current config.yaml time (else it belongs to an earlier run)."""
    given = entry.get("started")
    if isinstance(given, bool) or not isinstance(given, (int, float)):
        return True
    return config_time is not None and abs(float(given) - config_time) <= yourruns.FOLDER_MARK_WINDOW


def load_mark_info(path: Path, status: dict | None = None) -> tuple[str, str | None, float | None, str | None]:
    """(the key the run's mark is kept under, its mark or None, the time kept with it or None, the older per-folder key
    the shown mark was read from or None). Keyed by the run id in status.json when there is one (with status.json's
    "started" if it has one), else by this run of the folder (marks.folder_run_key: the folder and its config.yaml
    time, since status.json has no start time and a later re-run of the job name in the same folder must neither show
    nor overwrite this run's mark). Without a per-run mark, an older per-folder mark is shown when it is this run's
    (_legacy_is_this_runs); a save then moves it to the per-run key. Blocking (reads status.json, config.yaml's time and
    marks.json): run it off the UI thread."""
    rid = marks.status_run_id(status) if status else marks.run_id_of(path)  # a parsed status is not read again
    if rid:
        started = (status or {}).get("started")
        started = started if isinstance(started, (int, float)) and not isinstance(started, bool) else None
        return rid, marks.get_mark(rid), started, None
    started = marks.config_time(path)
    key, legacy = marks.folder_run_key(path, started), marks.folder_key(path)
    saved = marks.load_marks()
    entry = saved.get(key)
    if entry or key == legacy:
        return key, entry.get("mark") if entry else None, started, None
    old = saved.get(legacy)
    if old and _legacy_is_this_runs(old, started):
        return key, old.get("mark"), started, legacy
    return key, None, started, None


def load_flaws(key: str) -> tuple[dict | None, str]:
    """(the run's saved ticks or None, why they could not be read or ''). Blocking."""
    try:
        return flaws.after_saves(flaws.get, key), ""
    except OSError as e:
        return None, str(e)


def load_flaw_results(parent: Any, child: Any, record: Any, kinds: dict, child_flaws: dict,
                      child_error: str = "") -> tuple:
    """(lineage.flaw_results of the two runs, the parent run's mark or None, error text or ''). Blocking.
    child_error: why the new run's saved ticks could not be read; then nothing is compared."""
    from .. import lineage

    mark = None

    def read() -> tuple:
        nonlocal mark
        key, mark = load_mark_info(parent.path, parent.status)[:2]
        if child_error:
            return [], mark, f"your saved ticks for this run could not be read: {child_error}"
        return lineage.flaw_results(parent, child, record, flaws.get(key), child_flaws, kinds), mark, ""

    try:
        return flaws.after_saves(read)
    except Exception as e:  # noqa: BLE001
        return [], mark, str(e)


class FlawTicks:
    """The flaw ticks and the "looked at" box of the open run. Every change is saved at once, off the UI thread and in
    click order, as that one change; a failed save shows a muted line and is tried again with the next change (a
    notification once another run is open). Ids the page does not show are kept as they were."""

    def __init__(self, run: Any, key: str | None, loaded: tuple, known: set[str],
                 alive: Callable[[], bool] = lambda: True) -> None:
        entry, self.load_error = loaded
        entry = entry or {}
        self.run, self.key = run, key
        self.ticked = {s for s in entry.get("ticked", []) if s in known}
        self.hidden = [s for s in entry.get("ticked", []) if s not in known]
        self.reviewed = flaws.looked_at(entry, run)
        # ticked when the run was less far: the box is empty again, the saved tick stays until the next click
        self.outdated = bool(entry.get("reviewed")) and not self.reviewed
        self.seen = entry.get("seen")
        self.listeners: list[Callable[[], Any]] = []
        self.saves = 0
        self.error: Any = None
        self.alive, self.client = alive, context.client
        # a change is {flaw id: ticked, None: looked at}; latest: the save that last carried each
        self.latest: dict[str | None, int] = {}
        self.failed: dict[str | None, bool] = {}

    def entry(self) -> dict:
        return {"ticked": sorted(self.ticked) + self.hidden, "reviewed": self.reviewed or self.outdated,
                "seen": self.seen}

    def draw(self) -> None:
        """The "looked at" box, its hint and the line for a failure."""
        with ui.column().classes("gap-0"):
            ui.checkbox(REVIEWED_LABEL, value=self.reviewed, on_change=lambda e: self.set_reviewed(e.value))
            ui.label(REVIEWED_HINT).classes("text-xs rulz-faint")
            self.outdated_line = ui.label(REVIEW_OUTDATED).classes("text-xs rulz-muted")
            self.outdated_line.set_visibility(self.outdated)
        self.error = ui.label("").classes("text-xs rulz-muted")
        self.error.set_visibility(False)
        if self.load_error:
            self.show_error("Could not read your saved ticks, so changes are not saved. Reload run to try again: "
                            + self.load_error)

    def show_error(self, text: str) -> None:
        if self.error is not None and not self.error.is_deleted:
            self.error.set_text(text)
            self.error.set_visibility(bool(text))

    def toggle(self, sid: str, on: bool) -> None:
        (self.ticked.add if on else self.ticked.discard)(sid)
        self.changed({sid: bool(on)})

    def set_reviewed(self, on: bool) -> None:
        self.reviewed, self.outdated, self.seen = bool(on), False, flaws.seen_state(self.run)
        self.outdated_line.set_visibility(False)
        self.changed({None: self.reviewed})

    def changed(self, change: dict) -> None:
        for listener in self.listeners:
            listener()
        if self.key is None or self.load_error:  # saving could overwrite ticks that were never shown
            return
        self.saves += 1
        change = {**self.failed, **change}
        self.failed = {}
        self.latest.update(dict.fromkeys(change, self.saves))
        saving = flaws.change_later(self.key, {s: on for s, on in change.items() if s is not None},
                                    change.get(None), self.run.job, self.run.path,
                                    self.seen)
        background_tasks.create(self.report(saving, self.saves, change))

    async def report(self, saving: Any, number: int, change: dict) -> None:
        try:
            await asyncio.wrap_future(saving)
        except Exception as e:  # noqa: BLE001  (OSError, StoreUnreadable)
            if not self.alive() or self.error is None or self.error.is_deleted:
                with self.client:
                    ui.notify(f"Could not save your ticks for {self.run.job}: {e}", type="negative")
                return
            # what a later click changed again is that save's business
            self.failed.update({s: on for s, on in change.items() if self.latest[s] == number})
            if self.failed:
                self.show_error(f"Could not save your ticks: {e}")
            return
        if number == self.saves and not self.failed:
            self.show_error("")


class FlawCompare:
    """The flaws before and after under the verdict of "Did the fix work?", with both runs' marks. refresh() redraws
    this part only. current() gives the open run's (flaw entry, mark, why its ticks could not be read) as the page has them now."""

    def __init__(self, info: tuple, knowledge: Any, run: Any, data: tuple, current: Callable[[], tuple],
                 alive: Callable[[], bool]) -> None:
        self.record, self.parent, self.run = info[1], info[3], run
        self.knowledge, self.data, self.current, self.alive = knowledge, data, current, alive
        self.newest, self.box = 0, None

    def place(self) -> None:
        self.box = ui.column().classes("w-full gap-1")
        self.draw(self.data, self.current()[1])

    def draw(self, data: tuple, mark: str | None) -> None:
        results, before, error = data
        words = {m: word for m, word, *_ in MARK_LOOK}
        self.box.clear()
        with self.box:
            ui.label(f"Your mark: {words.get(before, 'none')} before, {words.get(mark, 'none')} now") \
                .classes("text-sm")
            ui.label("Flaws, before and after").classes("text-sm font-semibold")
            if error:
                ui.label(f"Could not compare the flaws: {error}").classes("text-xs rulz-muted")
            elif not results:
                ui.label("No flaws to compare.").classes("text-sm rulz-muted")
            for result in results:
                known = self.knowledge.symptoms.get(result.symptom) if self.knowledge else None
                word, icon, css = FLAW_LOOK[result.status]
                with ui.column().classes("gap-0 w-full"):
                    status_line(f"{word}: {known.label if known else result.symptom} ({result.kind})", icon, css)
                    if result.reason:
                        ui.label(result.reason).classes("text-xs rulz-muted pl-8")

    def refresh(self) -> None:
        if self.box is None or self.box.is_deleted or not self.alive():
            return
        self.newest += 1
        entry, mark, error = self.current()
        background_tasks.create(self.load(self.newest, entry, mark, error))

    async def load(self, number: int, entry: dict, mark: str | None, error: str) -> None:
        data = await common.io(load_flaw_results, self.parent, self.run, self.record, kinds_of(self.knowledge), entry,
                               error)
        if number == self.newest and not self.box.is_deleted and self.alive():
            self.draw(data, mark)


def kinds_of(knowledge: Any) -> dict:
    return {s.id: s.kind for s in knowledge.symptoms.values()} if knowledge else {}


def folder_time(path: Path) -> float | None:
    """When the run folder last changed; None when it cannot be read. Blocking."""
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def ending_of(run: Any) -> str:
    return "stopped with an error" if runs.run_error(run) else "finished" if run.finished \
        else "not finished (or still running)"


class MarkControl:
    """The "Your mark" control of one run: Good / OK / Bad and Clear. A click saves at once, off the UI thread; when the
    save fails the old selection stays and a muted line says why."""

    def __init__(self, run: Any, info: tuple, alive: Callable[[], bool]) -> None:
        self.run, self.alive, self.busy = run, alive, False
        # info: load_mark_info's (key, mark, started, legacy key the shown mark came from); a 3-tuple has no legacy key
        self.key, self.mark, self.started, self.legacy = (*info, None)[:4]
        self.rows: list[tuple[dict[str, ui.button], ui.button, ui.label]] = []  # each drawn copy: buttons, Clear, error
        self.saved: Callable[[], Any] | None = None  # called after a mark was saved
        with ui.column().classes("gap-1 w-full rz-old-only"):  # the new look has it in the page header (see draw)
            with ui.row().classes("items-center gap-2"):
                ui.label("Your mark").classes("text-sm font-semibold")
                self._buttons()
            self._error()
            ui.label(MARK_HINT).classes("text-xs rulz-faint")
        self.show()

    def _buttons(self) -> None:
        buttons: dict[str, ui.button] = {}
        for mark, word, off_icon, _on_icon in MARK_LOOK:
            btn = common.secondary_button(word, off_icon, small=True)
            btn.on_click(lambda m=mark: self.choose(m))
            buttons[mark] = btn
        clear_btn = common.ghost_button("Clear", "close", small=True)
        clear_btn.on_click(lambda: self.choose(None))
        self._drawn = (buttons, clear_btn)

    def _error(self) -> None:
        error = ui.label("").classes("text-xs rulz-muted")
        error.set_visibility(False)
        self.rows.append((*self._drawn, error))

    def draw(self) -> None:
        """A second copy of the control, for the new look's page header. Both copies show the same mark."""
        with ui.column().classes("gap-1"):
            with ui.element("div").classes("rz-mark-row").props('role=group aria-label="Your mark"'):
                ui.label("Your mark").classes("rz-mark-name")
                self._buttons()
                ui.tooltip(MARK_HINT)
            self._error()
        self.show()

    def live_rows(self) -> list[tuple[dict[str, ui.button], ui.button, ui.label]]:
        """The copies still on the page (the header's is drawn anew when the look is first switched)."""
        self.rows = [row for row in self.rows if not row[2].is_deleted]
        return self.rows

    def show(self) -> None:
        """Draw the selection: the selected button is marked (class, aria-pressed and a filled icon)."""
        for buttons, clear_btn, _error in self.live_rows():
            for mark, _word, off_icon, on_icon in MARK_LOOK:
                btn, on = buttons[mark], mark == self.mark
                btn.props(f"icon={on_icon if on else off_icon}")
                btn.props["aria-pressed"] = "true" if on else "false"
                btn.classes(add="rz-on") if on else btn.classes(remove="rz-on")
            clear_btn.set_visibility(self.mark is not None)

    async def choose(self, mark: str | None) -> None:
        if self.busy or mark == self.mark:
            return
        self.busy = True
        try:
            await common.io(self.save, mark)
        except Exception as e:  # noqa: BLE001  (MarksUnreadable, OSError, ValueError)
            for _buttons, _clear, error in self.live_rows():
                error.set_text(f"Could not save the mark: {e}")
                error.set_visibility(True)
            return
        finally:
            self.busy = False
        self.mark = mark
        for _buttons, _clear, error in self.live_rows():
            error.set_visibility(False)
        self.show()
        if self.saved is not None:
            self.saved()

    def save(self, mark: str | None) -> None:
        """Save under self.key; an older per-folder mark shown for this run is removed in the same write (moved)."""
        kwargs = {"replaces": self.legacy} if self.legacy else {}
        marks.set_mark(self.key, mark, folder=str(self.run.path), job=self.run.job, started=self.started, **kwargs)
        self.legacy = None


def signed(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:+.{digits}f}"


MAX_AI_IMAGES = flawspot.MAX_IMAGES
LOOKING_LINE = "Looking for AI helpers..."
AI_DECLINED_LINE = ("The provider declined to judge these images; nothing is ticked. This does not mean there are no "
                    "flaws.")
AI_NONE_LINE = "No flaws suggested."
AI_OPINION_LINE = "This is only the AI's opinion: look at the images yourself."
VERDICT_ICONS = {race.AHEAD: "trending_up", race.BEHIND: "trending_down", race.CLOSE: "drag_handle",
                 race.REFERENCE: "flag", race.NOISE_RULER: "straighten", race.NOT_ENOUGH: "hourglass_empty",
                 race.LEFT: "logout"}


def race_verdict_section(verdict: Any, both: bool = False) -> None:
    """The "Race verdict" card of a race run (race.race_verdict): each row's second-half mean combined score, its gap
    to the reference row, the ruler and the words ahead / behind / too close to call, then the verdict's own lines
    (they always say it is one seed and name the second seed, unless both: the other seed is shown below)."""
    with common.section("Race verdict", "compare_arrows",
                        f"The mean combined likeness of each row over the second half of the run (from step "
                        f"{verdict.from_step:g}), against {verdict.reference}.", view="overview"):
        with ui.element("table").classes("rz-set-table"):
            with ui.element("thead"), ui.element("tr"):
                for head in ("Row", "Mean combined", "Gap to " + verdict.reference, "Verdict"):
                    with ui.element("th"):
                        ui.label(head)
            with ui.element("tbody"):
                for r in verdict.racers:
                    with ui.element("tr"):
                        with ui.element("td").classes("key"):
                            ui.label(r.name)
                        with ui.element("td"):
                            ui.label(common.fmt_num(r.mean, 1) + (f" ({r.probes} probes)" if r.mean is not None else ""))
                        with ui.element("td"):
                            ui.label("-" if r.name == verdict.reference else signed(r.gap, 1))
                        with ui.element("td"):
                            with ui.row().classes("items-center gap-1 no-wrap"):
                                ui.icon(VERDICT_ICONS.get(r.verdict, "info")).classes("rulz-muted")
                                ui.label(r.verdict)
        ui.label(f"Ruler: {verdict.ruler:.1f} points" + (" (set by the twin row)" if verdict.ruler_from_twin else "")
                 + ". A row counts only when it is further than that from the reference.").classes("text-xs rulz-muted")
        for line in verdict.lines:
            if not (both and line.startswith(race.ONE_SEED)):
                ui.label(line).classes("text-sm")


PAIRS_LOADED = 3  # other-seed runs tried until one can be read as a race
_race_configs: dict[str, tuple] = {}  # config.yaml path -> ((mtime, size), its config or None when not a race)
# The trainer writes every setting into a run's config.yaml, so a run that is no race holds this line. Seen in the text,
# it spares the parse of nearly every config of the library.
_NO_RACE = re.compile(r"^race_configs:[ \t]*(?:\[\]|null|~)[ \t]*$", re.M)


def _race_config_of(folder: Path) -> tuple[float, dict] | None:
    """(mtime, config) of a run folder's config.yaml when it is a race, read once until the file changes."""
    path = folder / "config.yaml"
    try:
        stat = path.stat()
        mark = (stat.st_mtime_ns, stat.st_size)
        cached = _race_configs.get(str(path))
        if cached is None or cached[0] != mark:
            text = path.read_text(encoding="utf-8", errors="replace")
            config = load_yaml(text) if "race_configs" in text and not _NO_RACE.search(text) else None
            is_race = isinstance(config, dict) and config.get("race_configs")
            cached = _race_configs[str(path)] = (mark, config if is_race else None)
    except Exception:  # noqa: BLE001 - an unreadable or damaged config is no pair
        return None
    return (stat.st_mtime, cached[1]) if cached[1] is not None else None


def both_seeds(run: Any, known: list[Path], knowledge: Any) -> dict | None:
    """The joint verdict of a race run and its other seed, saved to races.json when both ran to the end; None without a
    pair. Reads files: run it off the UI thread."""
    verdict = race.race_verdict(run)
    if verdict is None or not isinstance(run.config.get("race_configs"), list):
        return None
    folders = list(known) or runs.find_runs(common.run_roots())
    folders = {str(p): p for p in [*folders, *runs.find_runs([run.path.parent])]}
    others = []
    for folder in folders.values():
        found = _race_config_of(folder)
        if found:
            when, config = found
            others.append(SimpleNamespace(path=folder, config=config, time=when,
                                          job=str(config.get("job_name") or folder.name)))
    data = races.load()
    me = SimpleNamespace(path=run.path, config=run.config, job=run.job, time=races.run_time(run))
    matches = race.pair_candidates(me, others, lambda o: races.linked(data, me, o))
    named = races.other_seed(data, me)
    if named is not None:  # races.json says which run is the other seed: no other one will do
        seed, job, earliest = named
        matches = [m for m in matches if m.job == job and race._seed_of(m.config) == seed and m.time >= earliest]
    pair = None
    for match in matches[:PAIRS_LOADED]:
        other = runs.load_run(match.path)
        second = race.race_verdict(other)
        if second is not None:
            pair = (other, second)
            break
    if pair is None:
        if named is None:
            return None
        return {"joint": None, "reason": f"The run of seed {named[0]} (job {named[1]}) was not found.", "saved": False}
    other, second = pair
    ordered = sorted([(run, verdict), pair], key=lambda p: (p[1].seed != race.SEEDS[0], p[1].seed or 0))
    joint = race.joint_verdict(ordered[0][1], ordered[1][1])
    reasons = [race.unfinished_reason(r, v, runs.run_error(r)) for r, v in ordered]
    reason = "; ".join(x for x in reasons if x)
    joint.final = not reason
    info = {"joint": joint, "seeds": [v.seed for _, v in ordered], "other": other.path, "saved": False, "error": "",
            "reason": reason[:1].upper() + reason[1:] + "." if reason else "", "unjudged": ""}
    if joint.final and all(r.word == race.NO_VERDICT for r in joint.rows):
        info["unjudged"] = race.no_verdict_reason(ordered[0][1], ordered[1][1], joint)
    elif joint.final:
        try:
            info["saved"] = races.save_outcome(knowledge, [r for r, _ in ordered], joint)
        except Exception as e:  # noqa: BLE001 - the card is still shown
            info["error"] = str(e)
    return info


JOINT_LINES = {
    race.AHEAD: "{name} is ahead of {ref} on both seeds.",
    race.BEHIND: "{name} is behind {ref} on both seeds.",
    race.CLOSE: "{name} is too close to call: it was within the ruler of {ref} on at least one seed.",
    race.DISAGREE: "{name} was ahead on one seed and behind on the other: neither result can be trusted.",
    race.NO_VERDICT: "{name} gets no verdict: it left a race or has too few probes on one seed.",
}
JOINT_ICONS = {race.AHEAD: "trending_up", race.BEHIND: "trending_down", race.CLOSE: "drag_handle",
               race.DISAGREE: "swap_vert", race.NO_VERDICT: "help_outline"}
PRELIMINARY_LINE = "Preliminary: both runs must finish before this counts."
OUTCOME_SAVED_LINE = "Saved: the Recommend tab shows this result next to the raced setting."
OUTCOME_UNKNOWN_LINE = "Not saved: these runs do not say which setting was raced."
OUTCOME_UNJUDGED_LINE = "Not saved: no row can be judged, because {reason}."


def both_seeds_section(info: dict) -> None:
    joint = info["joint"]
    if joint is None:
        with common.section("Both seeds", "compare_arrows", view="overview"):
            ui.label(PRELIMINARY_LINE).classes("text-sm rz-warn")
            ui.label(info["reason"]).classes("text-sm")
        return
    a, b = info["seeds"]
    with common.section("Both seeds", "compare_arrows",
                        f"Each row's gap to {joint.reference} on seed {a} and seed {b}.", view="overview"):
        ui.label(f"Other seed's run: {info['other']}").classes("text-xs rulz-muted rulz-mono")
        if not joint.final:
            ui.label(PRELIMINARY_LINE).classes("text-sm rz-warn")
            ui.label(info["reason"]).classes("text-sm")
        with ui.element("table").classes("rz-set-table"):
            with ui.element("thead"), ui.element("tr"):
                for head in ("Row", f"Gap, seed {a}", f"Gap, seed {b}", "Both seeds"):
                    with ui.element("th"):
                        ui.label(head)
            with ui.element("tbody"):
                for r in joint.rows:
                    with ui.element("tr"):
                        with ui.element("td").classes("key"):
                            ui.label(r.name)
                        for gap in (r.gap_a, r.gap_b):
                            with ui.element("td"):
                                ui.label(signed(gap, 1))
                        with ui.element("td"):
                            with ui.row().classes("items-center gap-1 no-wrap"):
                                ui.icon(JOINT_ICONS.get(r.word, "info")).classes("rulz-muted")
                                ui.label(r.word)
        for r in joint.rows:
            ui.label(JOINT_LINES[r.word].format(name=r.name, ref=joint.reference)).classes("text-sm")
        if info["error"]:
            ui.label(f"The result could not be saved: {info['error']}").classes("text-sm rz-warn")
        elif info["unjudged"]:
            ui.label(OUTCOME_UNJUDGED_LINE.format(reason=info["unjudged"])).classes("text-xs rulz-muted")
        elif joint.final:
            ui.label(OUTCOME_SAVED_LINE if info["saved"] else OUTCOME_UNKNOWN_LINE).classes("text-xs rulz-muted")


def image_groups(run: Any) -> dict[int, list[Path]]:
    """The probe images and the sample images of a run grouped by step (samples with no step under -1). The probe
    images are those of the racer that owns the run's result, so a race does not mix its rows."""
    groups: dict[int, list[Path]] = {}
    for racer in dict.fromkeys(p.racer for p in runs.main_probes(run)) or [""]:  # its probes after a race have no name
        for step, images in runs.probe_images_of(run, racer).items():
            groups.setdefault(step, []).extend(images)
    for step, images in runs.sample_steps(run).items():
        known = groups.setdefault(step, [])
        known.extend(img for img in images if img not in known)
    return {step: images for step, images in sorted(groups.items()) if images}


class FlawSpotter:
    """"Ask an AI to look at these images", under the visual flaw ticks: pick up to six probe or sample images of one
    step and a provider; Ask always opens a confirmation first (the images that will be sent, the provider, where they
    go) and nothing is remembered. The AI runs off the UI thread; its answer lists suggested flaws that "Add to my
    ticks" ticks in the list above. `alive()` is false once another run is opened: an answer then is dropped."""

    def __init__(self, run: Any, knowledge: Any, boxes: dict[str, Any], alive: Callable[[], bool]) -> None:
        self.run, self.knowledge, self.boxes, self.alive = run, knowledge, boxes, alive
        self.groups = image_groups(run)
        self.checks: list[tuple[Path, Any]] = []
        self.suggested: dict[str, Any] = {}
        self.busy = False
        with ui.column().classes("w-full gap-2") as self.box:
            ui.label("Ask an AI to look at these images").classes("text-sm font-semibold")
            ui.label(f"Pick up to {MAX_AI_IMAGES} probe or sample images of one step. An AI helper on this PC suggests "
                     "which of the flaws above it sees. Nothing is sent until you confirm.") \
                .classes("text-xs rulz-muted")
            if not self.groups:
                ui.label("This run has no probe or sample images to look at.").classes("text-sm rulz-muted")
                return
            steps = sorted(self.groups, reverse=True)
            self.step = next((s for s in steps if s >= 0), steps[0])
            self.picker = ui.select({s: self.step_label(s) for s in steps}, value=self.step, label="Step") \
                .props("outlined dense").classes("w-96")
            self.picker.on_value_change(lambda e: self.show_step(e.value))
            self.grid = ui.column().classes("w-full gap-1")
            self.count = ui.label("").classes("text-xs rulz-muted")
            self.found: dict[str, Any] = {}
            with ui.row().classes("items-center gap-3"):
                self.provider = ui.select({}, value=None, label="Provider").props("outlined dense") \
                    .classes("w-64")
                self.ask_btn = common.secondary_button("Ask AI to look at these samples", "image_search", self.ask)
                self.ask_btn.disable()  # until the providers are found
                self.spinner = ui.spinner(size="sm")
                self.spinner.set_visibility(False)
                self.wait = ui.label("").classes("text-xs rulz-muted")
            self.answer = ui.column().classes("w-full gap-2")
            self.wait.set_text(LOOKING_LINE)
            self.show_step(self.step)
            background_tasks.create(self.find_providers())

    async def find_providers(self) -> None:
        """Look for the AI programs on PATH off the UI thread, then fill the select and enable Ask."""
        try:
            options, found, first = await common.io(common.provider_choices)
        except Exception:  # noqa: BLE001
            options, found, first = {}, {}, None
        if not self.live():
            return
        self.found = found
        self.provider.set_options(options, value=first)
        self.wait.set_text("")
        if not self.busy:
            self.ask_btn.enable()

    def step_label(self, step: int) -> str:
        n = len(self.groups[step])
        return f"Other samples ({n} images)" if step < 0 else f"Step {step}, {n} images"

    def live(self) -> bool:
        return self.alive() and not self.box.is_deleted

    def picked(self) -> list[Path]:
        return [img for img, box in self.checks if box.value]

    def show_step(self, step: int) -> None:
        self.checks = []
        self.grid.clear()
        with self.grid:
            with ui.element("div").classes("rz-probe-grid"):
                shown = 0
                for img in self.groups.get(step, []):
                    url = common.probe_url(self.run.path, img)
                    if url is None:
                        continue
                    with ui.column().classes("gap-1 items-start"):
                        zoom_thumb(url, img.name)
                        box = ui.checkbox(img.name, value=shown < MAX_AI_IMAGES)
                        box.on_value_change(lambda e, box=box: self.toggled(box, e.value))
                        self.checks.append((img, box))
                        shown += 1
        self.update_count()

    def toggled(self, box: Any, on: bool) -> None:
        if on and len(self.picked()) > MAX_AI_IMAGES:
            box.set_value(False)
            ui.notify(f"At most {MAX_AI_IMAGES} images can be sent.", type="warning")
            return
        self.update_count()

    def update_count(self) -> None:
        self.count.set_text(f"{len(self.picked())} of {MAX_AI_IMAGES} images chosen.")

    async def confirm(self, picked: list[Path], label: str, company: str) -> bool:
        """The send confirmation, every time: the exact images, the provider and where they go."""
        n = len(picked)
        title = f"Send {common.plural(n, 'image')} to {label}?"
        with common.named_dialog(title) as dialog, \
                ui.card().classes("rulz-card gap-3 p-4").style("max-width: 92vw"):
            ui.label(title).classes("rz-dialog-title")
            with ui.element("div").classes("rz-probe-grid"):
                for img in picked:
                    url = common.probe_url(self.run.path, img)
                    if url is not None:
                        common.image_element(common.thumb_url(url), img.name)
            ui.label(f"{'These ' + str(n) + ' images leave' if n != 1 else 'This image leaves'} this PC and go"
                     f"{'es' if n == 1 else ''} to {company}'s servers ({label}). Only the images and the flaw list are sent.") \
                .classes("text-sm")
            with ui.row().classes("w-full justify-end gap-2"):
                common.secondary_button("Cancel", on_click=lambda: dialog.submit(False)).props("autofocus")
                common.secondary_button("Send", "send", on_click=lambda: dialog.submit(True))
        return await common.answer_of(dialog) is True

    async def ask(self) -> None:
        if self.busy:
            return
        picked = self.picked()
        if not picked:
            ui.notify("Choose at least one image.", type="warning")
            return
        prov = self.provider.value
        if prov not in advisor.PROVIDERS:
            ui.notify("Choose a provider.", type="warning")
            return
        label = advisor.PROVIDER_LABELS[prov]
        if not self.found.get(prov):
            ui.notify(f"{label} was not found on PATH. {advisor.SETUP_HINT[prov]}", type="warning")
            return
        self.busy = True  # before the confirm: a second click while it is open must not open another
        self.ask_btn.disable()
        try:
            sure = await self.confirm(picked, label, advisor.PROVIDER_COMPANY.get(prov, label))
        except BaseException:
            self.busy = False
            if not self.box.is_deleted:
                self.ask_btn.enable()
            raise
        if not sure or not self.live():
            self.busy = False
            if not self.box.is_deleted:
                self.ask_btn.enable()
            return
        self.spinner.set_visibility(True)
        self.wait.set_text("Waiting for the answer. This can take a few minutes.")
        self.answer.clear()
        started = time.monotonic()
        model = settings.get().model_for(prov) or None
        answer, error = None, ""
        try:
            answer = await common.io(flawspot.ask_flaws, prov, self.knowledge, picked, model)
        except ValueError as e:  # an image that cannot be read
            error = str(e)
        except Exception as e:  # noqa: BLE001
            error = f"Could not ask {label}: {e}"
        finally:
            self.busy = False
            if not self.box.is_deleted:
                self.ask_btn.enable()
                self.spinner.set_visibility(False)
                self.wait.set_text("")
        if not self.live():
            return
        self.show_answer(answer, error, picked, label, time.monotonic() - started)

    def show_answer(self, answer: Any, error: str, picked: list[Path], label: str, seconds: float) -> None:
        self.answer.clear()
        self.suggested = {}
        with self.answer:
            if answer is None:
                status_line(error or "No answer.", "error", "rz-err")
                return
            ok = answer.status == "ok"
            with ui.row().classes("items-center gap-2"):
                ui.icon("check_circle" if ok else "error").classes("rz-ok" if ok else "rz-err")
                ui.label(f"{label}: {'answered' if ok else answer.status} in {seconds:.0f} s") \
                    .classes("text-sm font-semibold")
            if ok and answer.suggestions:
                for s in answer.suggestions:
                    known = self.knowledge.symptoms.get(s.id)
                    names = [picked[i - 1].name for i in s.images if 1 <= i <= len(picked)]
                    with ui.row().classes("items-start gap-2 no-wrap w-full"):
                        self.suggested[s.id] = box = ui.checkbox(value=True)
                        box.props["aria-label"] = f"Add {known.label if known else s.id}"
                        with ui.column().classes("gap-0 min-w-0"):
                            ui.label(known.label if known else s.id).classes("text-sm font-semibold")
                            if names:
                                ui.label("Seen in: " + ", ".join(names)).classes("text-xs rulz-muted")
                            if s.why:
                                ui.label(s.why).classes("text-xs rulz-muted")
                common.secondary_button("Add to my ticks", "playlist_add_check", self.add_ticks)
                ui.label(AI_OPINION_LINE).classes("text-xs rulz-faint")
            elif ok:
                ui.label(AI_NONE_LINE).classes("text-sm")
                ui.label(AI_OPINION_LINE).classes("text-xs rulz-faint")
            else:
                ui.label(AI_DECLINED_LINE if answer.status == "declined"
                         else f"{answer.message} Nothing is ticked.".strip()).classes("text-sm rz-warn")
            if answer.raw.strip():
                with ui.expansion("Show the AI's raw answer", icon="notes").classes("w-full text-sm"):
                    ui.label(answer.raw).classes("rz-pre w-full")

    def add_ticks(self) -> None:
        ticked = 0
        for fid, box in self.suggested.items():
            target = self.boxes.get(fid)
            if box.value and target is not None:
                target.set_value(True)
                ticked += 1
        ui.notify(f"Ticked {ticked} flaw{'s' if ticked != 1 else ''} in the list above." if ticked
                  else "Nothing ticked: no suggested flaw is selected.", type="positive" if ticked else "info")


def applied_words(key: str, stored: Any) -> str:
    """A change as the export log holds it ("mul 0.5", "= 32"), in the words the proposal used."""
    op, _, value = str(stored).partition(" ")
    return common.change_words(key, op, value) if value and op in common.OP_WORDS else f"{key} {stored}"


def lineage_section(info: tuple, knowledge: Any, flaw_compare: FlawCompare | None = None) -> None:
    """The "Did the fix work?" card. `info` comes from load_lineage (not None)."""
    kind, record = info[0], info[1]
    with common.section("Did the fix work?", "compare_arrows", view="overview"):
        if kind != "ok":
            text = (f"This config was made from {record.parent_job}, but that run folder was not found. "
                    "Add its folder under Find runs." if kind == "missing"
                    else f"Could not compare with {record.parent_job}: {info[2]}")
            ui.label(text).classes("text-sm rulz-muted")
            return
        cmp = info[2]
        ui.label(f"Compared with {record.parent_job}, the run this config was made from.").classes("rz-tagline")
        if record.differs:
            status_line("This run's settings differ from the export, so the fixes below may not be what it used.",
                        "warning", "rz-warn")
        verdict = cmp.verdict
        if verdict.startswith("Better"):
            status_line(verdict, "trending_up", "rz-ok")
        elif verdict.startswith("Worse"):
            status_line(verdict, "trending_down", "rz-warn")
        else:
            common.banner(verdict, "info", "info")
        if flaw_compare is not None:
            flaw_compare.place()
        rows = [("Face", cmp.parent.face, cmp.child.face, cmp.deltas.get("face"), 1),
                ("Body", cmp.parent.body, cmp.child.body, cmp.deltas.get("body"), 1),
                ("Combined", cmp.parent.combined, cmp.child.combined, cmp.deltas.get("combined"), 1)]
        step_delta = (None if cmp.parent.best_step is None or cmp.child.best_step is None
                      else cmp.child.best_step - cmp.parent.best_step)
        cells = [(name, common.fmt_num(before, digits), common.fmt_num(after, digits), signed(delta, digits))
                 for name, before, after, delta, digits in rows]
        cells.append(("Best step", "-" if cmp.parent.best_step is None else str(cmp.parent.best_step),
                      "-" if cmp.child.best_step is None else str(cmp.child.best_step),
                      "-" if step_delta is None else f"{step_delta:+d}"))
        common.simple_table(("", "Before", "After", "Change"), cells)
        ui.label("Fixes applied").classes("text-sm font-semibold")
        if not cmp.fixes:
            ui.label("No fixes were ticked.").classes("text-sm rulz-muted")
        for fix in cmp.fixes:
            symptom = str(fix.get("symptom", ""))
            words = common.symptom_name(knowledge, symptom)
            changes = fix.get("set") if isinstance(fix.get("set"), dict) else {}
            text = "; ".join(applied_words(k, v) for k, v in changes.items())
            ui.label(f"{words}: {text}" if text else words).classes("text-sm")
        with ui.expansion(f"Settings that differ ({len(cmp.settings)})").props("dense").classes("w-full"):
            if not cmp.settings:
                ui.label("No differences.").classes("text-sm rulz-muted")
            else:
                common.simple_table(("Setting", "Before", "After"),
                                    [(key, "-" if before is None else common.fmt_value(before),
                                      "-" if after is None else common.fmt_value(after))
                                     for key, before, after in cmp.settings[:MAX_SETTING_ROWS]])
                if len(cmp.settings) > MAX_SETTING_ROWS:
                    ui.label(f"and {len(cmp.settings) - MAX_SETTING_ROWS} more").classes("text-sm rulz-muted")
        ui.label("To overlay both runs' likeness, open them on RulZ AI Trainer's Previous Runs page.") \
            .classes("text-xs rulz-faint")


def chart_words(run: Any) -> str:
    """What the chart shows, for somebody who cannot see it."""
    parts = []
    for name, p in runs.best_points(run).items():
        if p is not None:
            parts.append(f"{name} is best at step {p.step} with {common.fmt_score(getattr(p, name), p.scale)}")
    return "Chart of the likeness against the training step" + (": " + ", ".join(parts) if parts else "") + "."


def chart_options(run: Any, light: bool = False, new: bool = False) -> dict:
    """ECharts options: face, body and combined likeness against step, in the colours of the current look.

    The colours are the --rz-* tokens read from the theme (a canvas cannot use CSS variables). Data lines never use red
    (the design guide), and the lines match RulZ AI Trainer's own likeness chart: face solid and body dashed, both in
    the muted tone at width 1.5, combined in the text tone at width 2.5. The markers differ too. The points are those
    of the racer that owns the result (runs.main_probes), so a race does not zigzag between its racers.
    """
    size = 14 if new else 13  # the new look prints nothing smaller than 14
    if new:
        from .new.style import variables
        colors = variables("light" if light else "dark")

    def tok(name: str) -> str:
        return colors[name] if new else theme.token(name, light)

    probes = runs.main_probes(run)

    def series(name: str, attr: str, color: str, dash: str, symbol: str, width: float) -> dict:
        data = [[p.step, round(getattr(p, attr), 4)] for p in probes if getattr(p, attr) is not None]
        return {"name": name, "type": "line", "showSymbol": True, "symbol": symbol, "symbolSize": 6, "data": data,
                "lineStyle": {"color": color, "width": width, "type": dash}, "itemStyle": {"color": color}}

    muted, text, border = tok("muted"), tok("text"), tok("border")
    options = {
        "animation": False,
        "backgroundColor": "transparent",
        "textStyle": {"color": muted, "fontFamily": "Segoe UI Variable Text, Segoe UI, system-ui, sans-serif",
                      "fontSize": size},
        "tooltip": {"trigger": "axis", "backgroundColor": tok("menu-bg"), "borderColor": tok("border-strong"),
                    "textStyle": {"color": text, "fontSize": size}},
        "legend": {"data": ["face", "body", "combined"], "top": 0, "right": 20, "textStyle": {"color": muted, "fontSize": size}},
        "grid": {"left": 50, "right": 20, "top": 40, "bottom": 40},
        "xAxis": {"type": "value", "name": "step", "nameTextStyle": {"color": muted},
                  "axisLine": {"lineStyle": {"color": tok("border-strong")}}, "axisLabel": {"color": muted},
                  "splitLine": {"show": False}},
        "yAxis": {"type": "value", "scale": True, "axisLabel": {"color": muted},
                  "axisLine": {"lineStyle": {"color": tok("border-strong")}},
                  "splitLine": {"lineStyle": {"color": border}}},
        "series": [series("face", "face", muted, "solid", "circle", 1.5),
                   series("body", "body", muted, "dashed", "triangle", 1.5),
                   series("combined", "combined", text, "solid", "diamond", 2.5)],
    }
    if new:
        for axis in ("xAxis", "yAxis"):
            options[axis]["axisLabel"]["fontSize"] = size
        options["xAxis"].update(nameLocation="middle", nameGap=30, nameTextStyle={"color": muted, "fontSize": size})
        options["grid"]["bottom"] = 52  # room for the axis name under its numbers
    return options


def chart_note(run: Any) -> str:
    """For a race: whose probes the chart shows. Empty for a run without a race."""
    names = sorted({p.racer for p in runs.main_probes(run) if p.racer})
    if not names:
        return ""
    if not (run.race or {}).get('winner'):  # no pick recorded yet: rows take turns
        return f"the chart shows the probes of {names[0]}, the row that probed last"
    return (f"the chart shows the configuration RulZ AI Trainer picked (its best probe): {names[0]}; the race verdict "
            "below says whether it really is ahead")


def best_images(run: Any, point: Any) -> tuple[int | None, list[Path]]:
    """The probe images nearest to a best point, from the same racer as the point (not the mixed list of a race)."""
    return nearest(runs.probe_images_of(run, point.racer), point.step)


def nearest(items: dict[int, list[Path]], step: int | None) -> tuple[int | None, list[Path]]:
    if step is None or not items:
        return None, []
    key = min(items, key=lambda s: abs(s - step))
    return key, items[key]


def run_datasets(cfg: dict, root: Path | None = None) -> list[Path]:
    """The dataset folders a config names (for the vast.ai push), those on this PC. root: the trainer's folder, where
    it looks up a relative path."""
    return [p for p in named_datasets(cfg, root) if p.is_dir()]


def missing_datasets(cfg: dict, root: Path | None = None) -> list[Path]:
    """The dataset folders a config names that are not on this PC."""
    return [p for p in named_datasets(cfg, root) if not p.is_dir()]


def named_datasets(cfg: dict, root: Path | None = None) -> list[Path]:
    paths: list[str] = []
    ds = cfg.get("datasets")
    if isinstance(ds, list):
        # the trainer takes a plain path as an entry too
        paths += [p for d in ds if (p := d.get("path") if isinstance(d, dict) else d)]
    if cfg.get("dataset_dir") and not paths:  # the trainer reads it only without a datasets list
        paths.append(cfg["dataset_dir"])
    return [Path(root or ".") / p for p in dict.fromkeys(p.strip() for p in paths if isinstance(p, str)) if p]


def build(state: AppState) -> None:
    from .. import export

    knowledge, kerr = common.get_knowledge()
    cur: dict[str, Any] = {"proposals": [], "checks": [], "visual": set()}
    written: dict[str, tuple[int, int] | None] = {}  # the config files this page wrote: only these are replaced without asking

    # ------------------------------------------------------------------ the new look's header and view tabs
    head: dict[str, Any] = {"view": "overview"}  # the header's parts once built, and the view tab shown

    def build_head() -> None:
        from .new.frame import head as page_head, view_tabs
        head["title"], head["line"], actions = page_head("Runs", "Pick a run to see how it trained.")
        with actions:
            head["mark_box"] = ui.element("div").classes("rz-run-only")
            draw_mark()
            reload_btn = common.secondary_button("Reload run", "refresh").classes("rz-run-only")
            reload_btn.on_click(lambda: open_run(str(state.run.path)) if state.run is not None else None)
            head["find"] = common.secondary_button("Find runs", "folder_open", open_find).classes("rz-run-only")
        with ui.element("div").classes("rz-run-only"):
            head["tabs"] = view_tabs([("overview", "Overview"), ("samples", "Samples"), ("fix", "Fix it")],
                                     head["view"], show_view, "The run's views")
        show_head()

    def draw_mark() -> None:
        """Your mark of the open run, in the page header (the old look has it in the run's card)."""
        box, control = head.get("mark_box"), head.get("mark")
        if box is None or box.is_deleted:
            return
        box.clear()
        if control is not None:
            with box:
                control.draw()

    def show_head() -> None:
        from .new.frame import set_line
        if not head.get("title") or head["title"].is_deleted:
            return
        run = state.run
        if run is None:
            head["title"].set_text("Runs")
            set_line(head["line"], "Pick a run to see how it trained.")
            return
        head["title"].set_text(run.job or run.path.name)
        mid = run.arch or run.config.get("model_arch")
        known = knowledge.models.get(mid) if knowledge else None
        changed = head.get("changed")  # read when the run was opened: a slow folder must not hold up the page
        age = runs.data_age_text(time.time() - changed) if changed else ""
        set_line(head["line"], " · ".join(x for x in (
            known.name if known else mid or "unknown model", ending_of(run),
            f"{len(run.probes)} probe points", age) if x))
        samples_btn = head.get("tabs", {}).get("samples")
        if samples_btn is not None:
            has_samples = bool(run.samples)
            samples_btn.set_visibility(has_samples)
            if not has_samples and head["view"] == "samples":  # the run opened before had some: no empty page
                head["tabs"]["_select"]("overview")

    def show_view(view: str) -> None:
        head["view"] = view
        detail_box.classes(remove="rz-show-overview rz-show-samples rz-show-fix", add=f"rz-show-{view}")

    def open_find() -> None:
        runs_root.classes(add="rz-find-open")
        find_card.props('role=dialog aria-label="Find runs"')
        ui.run_javascript(f"window.rzTrap && window.rzTrap(getHtmlElement({find_card.id}))")  # Tab stays in the panel
        extra.run_method("focus")

    def close_find() -> None:
        if "rz-find-open" not in runs_root.classes:
            return
        runs_root.classes(remove="rz-find-open")
        find_card.props(remove="role aria-label")
        if head.get("find") is not None:  # the focus goes back to the button that opened the panel
            ui.run_javascript(f"getHtmlElement({head['find'].id})?.focus()")

    head_slot = common.new_part(state, build_head)
    state.on_escape.append(close_find)

    # ------------------------------------------------------------------ run list
    with common.section("Find runs", "folder_open",
                        "Local output folders, pulled vast.ai runs and any extra folders you add.") as find_card:
        find_card.classes("rz-find")
        # Esc from any field of the panel; an open list takes the key first
        find_card.on("keydown", lambda _=None: close_find(), js_handler="(e) => { if (e.key === 'Escape' && "
                     "!e.currentTarget.querySelector('[aria-expanded=\"true\"]')) emit(); }")
        extra = common.hinted(ui.input(label="Another folder to search")
                              .props("outlined dense clearable").classes("w-full max-w-3xl"),
                              "A run folder or a folder of runs. Leave it empty to search the usual places.")
        extra.on("keydown.esc", lambda _=None: close_find())  # the page's Esc key is off while a field has the focus
        with ui.row().classes("items-center gap-3"):
            find_btn = common.secondary_button("Find runs", "search")
            spinner = ui.spinner(size="sm")
            spinner.set_visibility(False)
        run_select = ui.select({}, label="Run", value=None, with_input=True).props("outlined dense") \
            .classes("w-full max-w-3xl")
        run_select.set_visibility(False)
        found_label = ui.label("").classes("text-xs rulz-muted").props("role=status")
        common.new_part(state, lambda: common.secondary_button("Close", "close", close_find)
                        .classes("rz-find-close"), "w-full")

    async def find() -> None:
        find_btn.disable()
        spinner.set_visibility(True)
        try:
            folders = extra.value or ""

            def find_runs() -> list[Path]:  # listing folders can be slow (named: the running card shows it)
                return runs.find_runs(common.run_roots(folders))

            paths = await common.io(find_runs)
        except Exception as e:  # noqa: BLE001
            ui.notify(f"Search failed: {e}", type="negative")
            return
        finally:
            find_btn.enable()
            spinner.set_visibility(False)
        unnamed = [p for p in paths if not common.showable(p)]  # a page cannot hold such a path
        paths = [p for p in paths if common.showable(p)]
        options = {str(p): f"{p.name}  ({p.parent})" for p in paths}
        run_select.set_options(options, value=None)
        run_select.set_visibility(True)
        found_label.set_text(f"{common.plural(len(paths), 'run folder')} found." if paths else "No runs found in these folders.")
        if unnamed:
            ui.notify(f"{common.plural(len(unnamed), 'run folder')} left out: the name or path is not valid UTF-8 text. Rename the folder: "
                      + ", ".join(common.shown(p) for p in unnamed[:3]), type="warning")

    find_btn.on_click(find)

    detail_box = ui.column().classes("w-full gap-3 rz-run-detail rz-show-overview")
    runs_root = ui.column().classes("rz-runs w-full gap-3")
    head_slot.move(runs_root)  # its buttons follow whether a run is open (a class on runs_root)
    find_card.move(runs_root)
    detail_box.move(runs_root)

    # ------------------------------------------------------------------ one run
    opened = {"n": 0}  # the newest pick: a slower, older load must not render over it
    shown: dict[str, Any] = {"retheme": None}  # the look listener of the run shown now
    served = photos.Served()  # the training photos shown for that run

    def drop_retheme() -> None:
        """A chart that is gone must not keep its run alive through the look's listener."""
        if state.look is not None and shown["retheme"] is not None:
            state.look.off(shown["retheme"])
        shown["retheme"] = None

    async def open_run(path_text: str) -> None:
        opened["n"] += 1
        mine = opened["n"]
        detail_box.clear()
        drop_retheme()
        served.drop()  # the photos' ids end with their run
        state.live_check = None  # its section is gone with the box; its timer stops itself (alive() is false now)
        state.run, state.findings, state.proposals = None, [], []  # nothing of the previous run stays as the context
        cur.update(proposals=[], checks=[], visual=set())
        head["mark"] = None
        draw_mark()
        state.changed()
        runs_root.classes(remove="rz-has-run")
        show_head()
        if not path_text:
            return
        try:
            await common.io(need_folder, Path(path_text))
            run = await common.io(runs.load_run, Path(path_text))
            if mine != opened["n"]:
                return
            findings = await common.io(diagnose.detect, run)
            if mine != opened["n"]:
                return
            findings += await common.io(diagnose.alpha_findings, run, knowledge)
            if mine != opened["n"]:
                return
            live = None
            if not run.finished:
                live_found = await common.io(diagnose.live_findings, run)  # the run just read: no second read
                live_when = await common.io(runs.data_time, run)
                if mine != opened["n"]:
                    return
                live = (live_found, live_when)
            lineage_info = await common.io(load_lineage, run, [Path(k) for k in run_select.options])
            if mine != opened["n"]:
                return
            try:
                mark_info = await common.io(load_mark_info, run.path, run.status)
            except Exception:  # noqa: BLE001  (the control still works, with no mark shown)
                mark_info = (marks.folder_key(run.path), None, None)
            changed = await common.io(folder_time, run.path)
            try:
                seeds = await common.io(both_seeds, run, [Path(k) for k in run_select.options], knowledge)
            except Exception:  # noqa: BLE001  (an odd race record: the rest of the page still works)
                seeds = None
            if seeds and seeds["saved"]:
                for listener in state.on_races_changed:
                    listener()
            if mine != opened["n"]:
                return
            # (mark_info[2:] is missing when the run's key could not be read: nothing is restored or saved then)
            flaw_key = mark_info[0] if len(mark_info) > 3 else None
            loaded = await common.io(load_flaws, flaw_key) if flaw_key else (None, "the run could not be identified")
            flaw_data = None
            if lineage_info is not None and lineage_info[0] == "ok":
                flaw_data = await common.io(load_flaw_results, lineage_info[3], run, lineage_info[1],
                                            kinds_of(knowledge), loaded[0] or {}, loaded[1])
            if mine != opened["n"]:
                return
            with detail_box:
                render_run(run, findings, live, lineage_info, mine, mark_info, seeds,
                           (flaw_key, loaded, flaw_data))
        except Exception as e:  # noqa: BLE001
            if mine == opened["n"]:
                detail_box.clear()
                drop_retheme()
                with detail_box:
                    common.banner(f"Could not read this run: {common.shown(e)}", "error", "info")
                    common.secondary_button("Try again", "refresh", lambda: open_run(path_text))
            return
        state.run, state.findings, state.focus = run, findings, "run"
        head["changed"] = changed
        runs_root.classes(add="rz-has-run")
        close_find()
        show_head()
        if state.new and head.get("title") is not None:  # the picker is hidden now: the focus goes on to the run's name
            head["title"].client.run_javascript(  # (this may run outside the page's slot)
                f"window.rzFocusLost && window.rzFocusLost(getHtmlElement({head['title'].id}))")
        state.changed()
        if state.new:  # the rail's recent runs; the old look keeps none
            from .new.frame import remember_run
            remember_run(str(run.path))
            await common.io(settings.save_quietly)

    def ask_ai() -> None:
        state.focus = "run"
        state.changed()
        state.goto("advisor")

    picking = {"quiet": False}  # the picker follows a run opened elsewhere: its change must not open it again

    def pick(e: Any) -> Any:
        return None if picking["quiet"] else open_run(e.value)

    async def open_from_elsewhere(path_text: str) -> None:
        """Open a run from the rail's recent runs, with the picker on it (empty when it is not in the list), so that
        picking the run that was open before is a change again."""
        picking["quiet"] = True
        try:
            run_select.set_value(path_text if path_text in run_select.options else None)
        finally:
            picking["quiet"] = False
        await open_run(path_text)

    run_select.on_value_change(pick)
    state.open_run = open_from_elsewhere

    def model_of(run: Any) -> str | None:
        return run.arch or run.config.get("model_arch")

    async def ask_copy_choice(name: str, folder: str) -> str | None:
        """A file with this name but other content is already there: "keep_both", "replace" or None (cancel)."""
        with common.named_dialog("A file with this name exists") as dialog, \
                ui.card().classes("rulz-card gap-3 p-4"):
            ui.label("A file with this name exists").classes("rz-dialog-title")
            ui.label(f"A different file named {name} is already in {folder}.").classes("text-sm rulz-muted rz-pre")
            with ui.row().classes("w-full justify-end gap-2"):
                common.secondary_button("Cancel", on_click=lambda: dialog.submit(None)).props("autofocus")
                common.secondary_button("Keep both", on_click=lambda: dialog.submit("keep_both"))
                # the danger look: danger wash, danger border and danger text (theme.py, .bg-negative)
                ui.button("Replace", color="negative", on_click=lambda: dialog.submit("replace")) \
                    .props("unelevated no-caps")
        result = await common.answer_of(dialog)
        return result if result in ("keep_both", "replace") else None

    async def copy_to_comfy(run: Any, ck: Any, step: int | None, kind: str, btn: Any) -> None:
        """Copy a best checkpoint into the ComfyUI loras folder through the trainer's own code (RulZ AI Trainer 4.14.0+)."""
        with context.client:  # the run's section goes when another run is opened: its result is still shown
            await _copy_to_comfy(run, ck, step, kind, btn)

    async def _copy_to_comfy(run: Any, ck: Any, step: int | None, kind: str, btn: Any) -> None:
        trainer = common.get_trainer()
        if trainer is None:
            ui.notify("Set the RulZ AI Trainer folder under Settings first.", type="warning")
            return
        btn.disable()
        try:
            name = bridge.comfy_name(run.job, step, kind)
            info = await common.io(bridge.comfy_target, trainer, ck.path, model_of(run) or "", name)
            if not info.get("ok"):
                ui.notify(info.get("message") or "Could not find the ComfyUI folder.", type="negative")
                return
            target = info.get("target", "")
            if info.get("state") == "same":
                ui.notify(f"Already in ComfyUI: {target}", type="info")
                return
            how = "new"
            if info.get("state") == "differs":
                how = await ask_copy_choice(Path(target).name, str(info.get("folder") or Path(target).parent))
                if how is None:
                    return
            done = await common.io(bridge.comfy_copy, trainer, ck.path, target, how)
            if not done.get("ok"):
                ui.notify(done.get("message") or "Could not copy the file.", type="negative")
                return
            where = done.get("target") or target
            if done.get("result") == "same":
                ui.notify(f"Already in ComfyUI: {where}", type="info")
                return
            parts = [f"Copied to {where}"]
            if info.get("note"):
                parts.append(str(info["note"]))
            if info.get("found_by") == "launcher":
                parts.append("Found through the RulZ ComfyUI Launcher; set the folder in RulZ AI Trainer to keep it.")
            ui.notify(" ".join(parts), type="positive")
        except Exception as e:  # noqa: BLE001
            ui.notify(f"Could not copy to ComfyUI: {e}", type="negative")
        finally:
            if not btn.is_deleted:
                btn.enable()

    def render_run(run: Any, findings: list[Any], live: tuple | None = None, lineage_info: tuple | None = None,
                   mine: int = 0, mark_info: tuple | None = None, seeds: dict | None = None,
                   flaw_info: tuple = (None, (None, ""), None)) -> None:
        mid = model_of(run)
        visual = [s for s in knowledge.symptoms.values() if s.kind in ("visual", "both")] if knowledge else []
        flaw_key, loaded, flaw_data = flaw_info
        ticks = FlawTicks(run, flaw_key, loaded, {s.id for s in visual}, lambda: opened["n"] == mine)
        cur["visual"] = ticks.ticked  # restored ticks count in Propose fixes
        control = None
        if live is not None:  # a run that is not finished: warnings and a timer, above the chart
            state.live_check = LiveCheck(run, live[0], live[1], lambda: opened["n"] == mine,
                                         lambda: open_run(str(run.path)))
        note = chart_note(run) if run.probes else ""
        error = runs.run_error(run)
        ending = ending_of(run)
        with common.section(run.job or run.path.name, "show_chart",
                            f"{mid or 'unknown model'} | {ending}"
                            f" | {len(run.probes)} probe points | {len(run.checkpoints)} checkpoints"
                            + (f" | {note}" if note else ""), view="overview"):
            ui.label(str(run.path)).classes("text-xs rulz-muted rulz-mono")
            if mark_info is not None:
                control = head["mark"] = MarkControl(run, mark_info, lambda: opened["n"] == mine)
                draw_mark()
            if error:
                status_line(f"The run stopped with an error: {error}", "error", "rz-err")
            for err in run.errors[:5]:
                ui.label(err).classes("text-xs rz-warn")
            if run.probes:
                look = state.look
                chart = ui.echart(chart_options(run, bool(look and look.light), state.new)).classes("w-full") \
                    .style("height: 300px").props("role=img")

                def retheme(light: bool, chart: Any = chart) -> None:
                    if chart.is_deleted:
                        look.off(retheme)
                        return
                    chart.options.clear()
                    chart.options.update(chart_options(run, light, state.new))
                    chart.update()

                if look is not None:
                    look.on_change(retheme)
                    shown["retheme"] = retheme  # open_run takes it off again with the run
                chart.props["aria-label"] = chart_words(run)
            else:
                ui.label("This run has no likeness probes yet.").classes("rulz-muted")

        try:
            verdict = race.race_verdict(run)
        except Exception as e:  # noqa: BLE001  (an odd race record: the rest of the page still works)
            verdict = None
            ui.label(f"Could not read the race verdict: {e}").classes("text-xs rulz-muted rz-v-overview")
        if verdict is not None:
            race_verdict_section(verdict, both=bool(seeds and seeds["joint"]))
            if seeds is not None:
                both_seeds_section(seeds)

        if lineage_info is not None:
            compare = None
            if flaw_data is not None:
                compare = FlawCompare(lineage_info, knowledge, run, flaw_data,
                                      lambda: (ticks.entry(), control.mark if control else None, ticks.load_error),
                                      lambda: opened["n"] == mine)
                ticks.listeners.append(compare.refresh)
                if control is not None:
                    control.saved = compare.refresh
            lineage_section(lineage_info, knowledge, compare)

        best = runs.best_points(run)
        if any(best.values()):
            with common.section("Best checkpoints", "emoji_events",
                                "By face, body and combined likeness (normalised scores where the run has them).", view="overview"):
                for name in ("face", "body", "combined"):
                    p = best.get(name)
                    if p is None:
                        continue
                    value = {"face": p.face, "body": p.body, "combined": p.combined}[name]
                    cks = _checkpoints_near(run, p)  # two files for a model with two experts
                    step_key, images = best_images(run, p)
                    with ui.column().classes("gap-1 w-full"):
                        with ui.row().classes("items-center gap-3"):
                            ui.label(f"Best {name}: step {p.step}, score {common.fmt_score(value, p.scale)}"
                                     + (f" | checkpoint {' and '.join(c.path.name for c in cks)}" if cks else "")) \
                                .classes("text-sm font-semibold")
                            for ck in cks:
                                copy_btn = common.secondary_button(
                                    "Copy to ComfyUI" + (f" ({ck.expert} noise)" if ck.expert else ""),
                                    "content_copy", small=True)
                                # the file is the nearest saved checkpoint, so its own step names it
                                kind = name + (f"_{ck.expert}_noise" if ck.expert else "")
                                copy_btn.on_click(lambda run=run, ck=ck, kind=kind, copy_btn=copy_btn:
                                                  copy_to_comfy(run, ck, ck.step, kind, copy_btn))
                        if step_key is not None and step_key != p.step:
                            ui.label(f"(probe images from the nearest saved step, {step_key})") \
                                .classes("text-xs rulz-muted")
                        probe_images(run, images[:8])

        usable_section(run)

        sample_groups = runs.sample_steps(run)
        if sample_groups:
            best_pt = runs.recorded_best_point(run)
            best_step = best_pt.step if best_pt else None
            steps = sorted(sample_groups, reverse=True)

            def sample_label(s: int) -> str:
                if s < 0:
                    return f"Other samples ({len(sample_groups[s])} images)"
                tags = (["newest"] if s == steps[0] else []) + (["best checkpoint"] if s == best_step else [])
                return f"Step {s}" + (f" ({', '.join(tags)})" if tags else "") + f", {len(sample_groups[s])} images"

            with common.section("Samples", "collections",
                                "Images the trainer rendered from your sample prompts while it trained. Pick a step.", view="samples"):
                picker = ui.select({s: sample_label(s) for s in steps}, value=steps[0], label="Step") \
                    .props("outlined dense").classes("w-96")
                if best_step is not None and best_step not in sample_groups and best_step >= 0:
                    near, _ = nearest({s: v for s, v in sample_groups.items() if s >= 0}, best_step)
                    ui.label(f"The best checkpoint is step {best_step}; no samples were rendered at that step"
                             + (f" (nearest: step {near})." if near is not None else ".")).classes("rz-tagline")
                holder = ui.column().classes("w-full gap-1")

                def show_samples(step: int) -> None:
                    holder.clear()
                    with holder:
                        if step == best_step:
                            ui.label(f"Samples at step {step}, the best checkpoint").classes("text-sm font-semibold")
                        probe_images(run, sample_groups.get(step, [])[:12])

                picker.on_value_change(lambda e: show_samples(e.value))
                show_samples(steps[0])

        with common.section("What the numbers show", "troubleshoot", view="fix"):
            if not findings:
                ui.label("No problems detected from the numbers.").classes("text-sm rz-ok")
            for f in findings:
                color = {"bad": "rz-err", "warn": "rz-warn"}.get(f.severity, "rulz-muted")
                with ui.row().classes("items-start gap-2 no-wrap"):
                    ui.icon({"bad": "error", "warn": "warning"}.get(f.severity, "info")).classes(color)
                    ui.label(f"{common.symptom_name(knowledge, f.symptom)}: {f.detail}").classes(f"text-sm {color}")
                if f.symptom == "memorized" and f is [x for x in findings if x.symptom == "memorized"][-1]:
                    photos_section.PhotoList(run, state.folders, served, lambda: opened["n"] == mine)

        # visual flaws the user ticks
        with common.section("What do you see in the images?", "image_search",
                            "Tick the flaws you see in the probe or sample images; they add to the detected ones.", view="fix"):
            if not visual:
                ui.label("No visual flaw list: " + (kerr or "the knowledge base has none.")).classes("rulz-muted")
            flaw_boxes: dict[str, Any] = {}  # the ticks by flaw id: the AI's suggestions tick them
            with ui.row().classes("gap-x-6 gap-y-1"):
                for s in visual:
                    cb = ui.checkbox(s.label, value=s.id in ticks.ticked,
                                     on_change=lambda e, sid=s.id: ticks.toggle(sid, e.value))
                    flaw_boxes[s.id] = cb
                    with cb:
                        ui.tooltip(s.description or s.label)
            if visual and knowledge is not None:
                ticks.draw()
                FlawSpotter(run, knowledge, flaw_boxes, lambda: opened["n"] == mine)
            propose_btn = common.primary_button("Propose fixes", "build")

        proposals_box = ui.column().classes("w-full gap-3 rz-v-fix")

        async def propose() -> None:
            if knowledge is None or not mid or mid not in knowledge.models:
                ui.notify("No knowledge for this model, so no fixes can be proposed.", type="warning")
                return
            symptoms = [f.symptom for f in findings if f.severity != "info"] + sorted(cur["visual"])
            proposals = await common.io(diagnose.propose, knowledge, mid, list(dict.fromkeys(symptoms)),
                                        run.config)
            if opened["n"] != mine:  # another run was opened meanwhile
                return
            steps_round = knowledge.models[mid].steps.get('round_to')
            if shorter := diagnose.shorter_run(run, proposals, steps_round):
                proposals.append(shorter)
            cur["proposals"] = proposals
            cur["checks"] = [pr.alternative_of is None and not pr.unticked for pr in proposals]
            common.promote(propose_btn, not proposals)  # with proposals the red button is Save YAML below
            state.proposals = proposals
            render_proposals(proposals_box, run, mid)
            state.changed()

        propose_btn.on_click(propose)

    def usable_section(run: Any) -> None:
        """The best usable step and the held-out photos. Nothing for a run whose trainer recorded neither."""
        found = diagnose.usable_step(run)
        rows = runs.sweep_rows(run)
        checked = any(diagnose.checks_made(p) for p in found.probes)
        if not (checked or rows or heldout.holds_out(run.config)):
            return
        with common.section("Best usable step", "verified",
                            "The highest combined score with no copied photo, no lost body and a passed prompt check.",
                            view="overview"):
            if found.probes:
                usable_lines(run, found)
            if text := heldout_line(run, rows):
                ui.label(text).classes("text-sm rulz-muted")

    def usable_lines(run: Any, found: Any) -> None:
        best, point = found.best, found.point
        if point is None:
            status_line("No usable step: every probe copied a training photo, lost a body or failed the prompt check.",
                        "warning", "rz-warn")
        else:
            made = diagnose.checks_made(point)
            missing = [CHECK_NAMES[c] for c in CHECK_NAMES if c not in made]
            score = f"Step {point.step}, combined score {common.fmt_score(point.combined, point.scale)}."
            if not made:
                status_line(f"Not checked: {score} Copying, bodies and prompts were not checked at this step.",
                            "help_outline", "rulz-muted")
            else:
                status_line(f"Usable: {score}", "check_circle", "rz-ok")
                if missing:
                    status_line(f"Not checked at this step: {', '.join(missing)}.", "help_outline", "rulz-muted")
        if point is not None and best.step == point.step:
            ui.label("It is also the best scoring step.").classes("text-sm")
        else:
            why = "; ".join(diagnose.step_problems(run, best).values())
            ui.label(f"Best scoring step: {best.step}, combined score {common.fmt_score(best.combined, best.scale)}. "
                     f"Not used because {why}.").classes("text-sm")
        if point is None:
            return
        later = [p for p in found.probes if p.step > point.step]
        if found.after:
            parts = [f"{AFTER_WORDS[c]} from step {found.after[c]}" for c in AFTER_WORDS if c in found.after]
            status_line(f"Went wrong after step {point.step}: {'; '.join(parts)}.", "warning", "rz-warn")
        elif later and any(diagnose.checks_made(p) for p in later):
            ui.label(f"After step {point.step}, no probe failed a check that was made.").classes("text-sm rulz-muted")
        for note in usable_notes(found, point):
            ui.label(note).classes("text-xs rulz-muted")
        cks = usable_checkpoints(run, found)
        if not cks:
            status_line(no_checkpoint_text(run, found), "info", "rulz-muted")
            return
        with ui.row().classes("items-center gap-3"):
            step = cks[0].step
            near = "" if step in (None, point.step) else f" (step {step}, the nearest saved)"
            ui.label(f"Checkpoint {' and '.join(c.path.name for c in cks)}{near}").classes("text-sm")
            for ck in cks:
                btn = common.secondary_button("Copy usable step to ComfyUI" + (f" ({ck.expert} noise)" if ck.expert else ""),
                                              "content_copy", small=True)
                kind = "usable" + (f"_{ck.expert}_noise" if ck.expert else "")
                btn.on_click(lambda run=run, ck=ck, kind=kind, btn=btn, n=point.step if ck.step is None else ck.step:
                             copy_to_comfy(run, ck, n, kind, btn))

    def render_proposals(box: Any, run: Any, mid: str) -> None:
        box.clear()
        proposals = cur["proposals"]
        with box:
            with common.section("Proposed fixes", "build_circle", "Tick the ones to apply to the next config."):
                if not proposals:
                    ui.label("Nothing to propose for these symptoms.").classes("rulz-muted")
                def fix_text(pr: Any) -> str:
                    parts = [common.change_words(k, s.op, s.value) for k, s in (pr.fix.set or {}).items()]
                    return "; ".join(parts + ([pr.fix.action] if pr.fix.action else []))

                def root(i: int) -> int:
                    seen = set()
                    while proposals[i].alternative_of is not None and i not in seen:
                        seen.add(i)
                        i = proposals[i].alternative_of
                    return i

                groups: dict[int, list[int]] = {}
                for i in range(len(proposals)):
                    groups.setdefault(root(i), []).append(i)
                boxes: dict[int, Any] = {}
                offered: dict[int, Any] = {}  # the shorter run's row: hidden while a ticked fix changes LR or schedule

                def offer() -> None:
                    blocked = any(on and not proposals[i].unticked and diagnose.changes_schedule(proposals[i].fix)
                                  for i, on in enumerate(cur["checks"]))
                    for i, row in offered.items():
                        row.set_visibility(not blocked)
                        if blocked and cur["checks"][i]:
                            cur["checks"][i] = False
                            boxes[i].set_value(False)

                def toggled(i: int, on: bool) -> None:
                    cur["checks"][i] = on
                    if on:  # an alternative and the fix it competes with set the same key: only one can apply
                        for j in groups[root(i)]:
                            if j != i and cur["checks"][j]:
                                cur["checks"][j] = False
                                boxes[j].set_value(False)
                    offer()

                for first, members in sorted(groups.items()):
                    for i in [first] + [m for m in members if m != first]:
                        pr, fix = proposals[i], proposals[i].fix
                        alt = i != first
                        with ui.row().classes("items-start gap-2 no-wrap w-full" + (" pl-10" if alt else "")) as line:
                            if pr.unticked:
                                offered[i] = line
                            boxes[i] = ui.checkbox(value=cur["checks"][i],
                                                   on_change=lambda e, i=i: toggled(i, e.value))
                            words = common.symptom_name(knowledge, pr.symptom)
                            boxes[i].props["aria-label"] = f"Apply the fix for {words}: {fix_text(pr)}"
                            with ui.column().classes("gap-0 min-w-0"):
                                with ui.row().classes("items-center gap-2"):
                                    ui.label(words).classes("text-sm font-semibold")
                                    common.conf_chip(fix.confidence)
                                    if alt:
                                        ui.label("Alternative, the same setting as the fix above").classes("rz-tagline")
                                    if pr.unticked:
                                        ui.label("Optional, not ticked for you").classes("rz-tagline")
                                ui.label(fix_text(pr)).classes("text-sm rulz-mono")
                                if fix.why:
                                    ui.label(fix.why).classes("text-xs rulz-muted")
                offer()
            if proposals:
                export_panel(run, mid)

    def export_panel(run: Any, mid: str) -> None:
        with common.section("Export the next config", "ios_share"):
            job_in = ui.input(label="Job name", value=diagnose.next_config(run, cur["proposals"], [])["job_name"]) \
                .props("outlined dense").classes("w-80")
            if run.config.get("resume_state") or run.config.get("finetune_resume"):
                ui.label("This run was resumed from a saved state. The next config starts fresh, from step 0.") \
                    .classes("text-xs rulz-muted")
            with ui.row().classes("items-center gap-2 flex-wrap"):
                save_btn = common.primary_button("Save YAML", "save")  # the proposals are made: the red button moves here
                val_btn = common.secondary_button("Validate", "rule")
                q_local = common.secondary_button("Queue locally", "playlist_add")
                q_vast = common.secondary_button("Queue on vast.ai", "cloud_upload")
                web_btn = common.ghost_button("Open RulZ AI Trainer", "open_in_new")
            out = Output()
            lineage_note = ui.label("").classes("text-xs rulz-muted")
            lineage_note.set_visibility(False)

            def target(job: str) -> Path:
                return common.export_dir() / f"{job}.yaml"

            class RunChanged(Exception):
                pass

            def make(job: str, path: Path, overwrite: bool, proposals: list, chosen: list[int], gen: int) -> Path:
                if opened["n"] != gen:  # another run was picked while this export waited
                    raise RunChanged
                cfg = diagnose.next_config(run, proposals, chosen)
                cfg["job_name"] = job  # checked by act(); passed in so a later edit cannot change the path
                trainer = common.get_trainer()
                m = knowledge.models.get(mid) if knowledge else None
                header = common.export_header(m.name if m else mid, trainer.version if trainer else None)
                return export.write(cfg, path, header, overwrite=overwrite)

            def datasets_of(path: Path, root: Path) -> tuple[list[Path], list[Path]]:
                cfg = export.load_trainer_config(path)
                return run_datasets(cfg, root), missing_datasets(cfg, root)

            async def note_export(job: str, path: Path, proposals: list, chosen: list[int]) -> None:
                """Log which run this config came from. A failure only shows a small line: the export is done."""
                from .. import lineage
                def log() -> None:
                    lineage.record_export(job, run, proposals, chosen, path, cfg=export.load_trainer_config(path))

                try:
                    await common.io(log)
                    lineage_note.set_visibility(False)
                except Exception as e:  # noqa: BLE001
                    lineage_note.set_text(f"Could not note where this config came from: {e}")
                    lineage_note.set_visibility(True)

            async def act(kind: str) -> None:
                job = (job_in.value or "").strip()
                problem = common.job_name_problem(job)
                if problem:
                    ui.notify(problem, type="warning")
                    return
                buttons = (save_btn, val_btn, q_local, q_vast)
                for b in buttons:
                    b.disable()  # a second click must not queue (or copy the dataset) twice
                gen = opened["n"]  # what this export is for: the run and its ticked fixes, as they are now
                proposals = list(cur["proposals"])
                chosen = [i for i, on in enumerate(cur["checks"]) if on]
                queueing, final, saved = kind in ("local", "vast"), job, None
                try:
                    path = await common.io(target, job)
                    path = await common.write_config(
                        lambda p, overwrite: make(job, p, overwrite, proposals, chosen, gen), path, written)
                    if path is None:
                        out.show("Not saved: the existing file was kept.", None)
                        return
                    if queueing:
                        saved = path  # noted below: the queue may give the run another name
                    else:
                        await note_export(job, path, proposals, chosen)
                    if opened["n"] != gen:
                        out.show("The run changed; export again.", False)
                        return
                    if kind == "save":
                        out.show(f"Saved {path}\nLoad it in the RulZ AI Trainer WebUI with 'Config file' -> Load.", True)
                        return
                    trainer = common.get_trainer()
                    if trainer is None:
                        out.show(f"Saved {path}\nRulZ AI Trainer not found: set its folder in Settings.", False)
                        return
                    if kind == "validate":
                        ok, msg = await common.io(bridge.validate, trainer, path)
                    elif kind == "local":
                        result = await common.io(bridge.queue_local, trainer, path, "RulZ AI Trainer Optimizer")
                    else:
                        folders, missing = await common.io(datasets_of, path, trainer.root)
                        if not folders:
                            out.show("The config's dataset folders are not on this PC, so there is nothing to copy "
                                     "to vast.ai.", False)
                            return
                        if missing:
                            out.show(f"Saved {path}\nNot queued: these dataset folders of the config are not on this PC, "
                                     "so the run could not train on them:\n" + "\n".join(map(str, missing)), False)
                            return
                        result = await common.queue_vast(trainer, path, job, folders, lambda: opened["n"] == gen)
                    if kind != "validate":
                        ok, msg = result
                        final = (getattr(result, "job", None) if ok else None) or job
                    out.show(f"{path}\n{msg}", ok)
                except RunChanged:
                    out.show("The run changed; export again.", False)
                except Exception as e:  # noqa: BLE001
                    out.show(f"Failed: {e}", False)
                finally:
                    if saved is not None:
                        await note_export(final, saved, proposals, chosen)
                    for b in buttons:
                        b.enable()

            async def open_trainer() -> None:
                await common.start_webui(web_btn, out)

            save_btn.on_click(lambda: act("save"))
            val_btn.on_click(lambda: act("validate"))
            q_local.on_click(lambda: act("local"))
            q_vast.on_click(lambda: act("vast"))
            web_btn.on_click(open_trainer)
            common.ghost_button("Ask an AI why this happened", "psychology", ask_ai)


def _checkpoints_near(run: Any, point: Any) -> list[Any]:
    """The checkpoint nearest to a best point (both files of a two-expert model's), from the same racer as the point:
    after a race only the last one racing goes on, under the run's own file names. A step file comes before a best LoRA
    of the same step. [] when none is near."""
    cks = [c for c in run.checkpoints if c.step is not None and c.racer == point.racer]
    if not cks:
        return []
    near = min((c.step for c in cks), key=lambda s: abs(s - point.step))
    if abs(near - point.step) > max(50, point.step // 20):
        return []
    files: dict = {}
    for c in cks:  # in name order: a fine-tune's main file comes before its extra ranks (_r16), a step before "best"
        if c.step == near:
            files.setdefault(c.expert, c)
    return [files[e] for e in sorted(files, key=str)]


CHECK_NAMES = {"copy": "copying", "body": "bodies", "prompt": "the prompt check"}
AFTER_WORDS = {"copy": "a training photo was copied", "body": "body renders showed no body",
               "prompt": "the prompt check failed"}


def heldout_line(run: Any, rows: list) -> str:
    """One line on the held-out photos: where they peaked, or why that cannot be said."""
    if found := heldout.peak(rows):
        step, value = found
        return f"Held-out photos: learning of the face, hair and skin peaked at step {step} ({100 * value:.0f}%)."
    if not any(r.held for r in rows) and not heldout.holds_out(run.config):
        return "No held-out photos, so memorizing by region cannot be judged."
    if any(r.late for r in rows):
        return ("Held-out photos: the results start from an already trained model (after a resume), so they are not "
                "judged.")
    return "Held-out photos: no results to judge yet."


def usable_notes(found: Any, point: Any) -> list[str]:
    """Overfit scores and sharpness at the usable step: notes only, they never rule a step out."""
    notes = []
    for name, value in (("face", point.face_over), ("body", point.body_over)):
        if value is not None and value > 1.0:
            notes.append(f"Note: the {name} overfit score at this step is {value:.2f}, above 1.00.")
    for name in ("face", "body"):
        value = getattr(point, f"{name}_clarity")
        sharpest = max((p for p in found.probes if getattr(p, f"{name}_clarity") is not None),
                       key=lambda p: getattr(p, f"{name}_clarity"), default=None)
        if value is not None and sharpest is not None:
            top = getattr(sharpest, f"{name}_clarity")
            if value >= top:
                continue
            notes.append(f"Note: {name} sharpness at this step is {value:.3g}; the highest in this run is {top:.3g}, "
                         f"at step {sharpest.step}.")
    return notes


def usable_checkpoints(run: Any, found: Any) -> list[Any]:
    """The saved file(s) for the usable step: the final save when the usable step is the one the run ended at (it is
    exactly that step), else the nearest checkpoint before anything went wrong."""
    point = found.point
    if not point.racer and run.finished and not runs.run_error(run) and run.status.get("step") == point.step:
        if final := [c for c in run.checkpoints if c.kind == "final"]:
            return final
    limit = min(found.after.values(), default=None)
    bad = {p.step for p in found.probes if diagnose.step_problems(run, p)}
    fit = [c for c in run.checkpoints
           if c.step is None or (c.step not in bad and (limit is None or c.step < limit))]
    return _checkpoints_near(replace(run, checkpoints=fit), point)


def no_checkpoint_text(run: Any, found: Any) -> str:
    """Why there is no file to copy for the usable step. status.json lists what the trainer saved and has not deleted
    since, so a file listed there may only be missing here: a download from an instance brings the best LoRA alone."""
    saved = run.status.get("saved")
    racers = [found.point.racer] if found.point.racer else []
    names = [re.split(r"[\\/]", s)[-1] for s in saved if isinstance(s, str)] if isinstance(saved, list) else []
    listed = [c for name in names if name.endswith(".safetensors")
              and (c := runs._checkpoint(run.path / name, run.job, racers)) is not None]
    if missing := usable_checkpoints(replace(run, checkpoints=listed), found):
        return f"Saved, but not in this folder: {' and '.join(c.path.name for c in missing)}."
    return f"No checkpoint was saved near step {found.point.step}."


def probe_images(run: Any, images: list[Path]) -> None:
    with ui.element("div").classes("rz-probe-grid"):
        for img in images:
            url = common.probe_url(run.path, img)
            if url is not None:
                zoom_thumb(url, img.name)


def zoom_thumb(url: str, name: str) -> None:
    """The small copy of a probe_url() image that opens the full one. Focusable and a button for a screen reader; Enter
    and Space open it like a click."""
    image = common.image_element(common.thumb_url(url), name, loading="lazy", tabindex=0, role="button",
                                 **{"aria-label": f"Enlarge {name}"})
    for event in ("click", "keydown.enter", "keydown.space.prevent"):
        image.on(event, lambda _: _zoom(url, name))


def _zoom(url: str, name: str = "") -> None:
    with common.named_dialog(name or "Image") as dialog, ui.card().classes("rulz-card p-2"):
        common.image_element(url, name).style("max-width: 90vw; max-height: 85vh")
        common.secondary_button("Close", on_click=dialog.close)
    dialog.on("hide", dialog.delete)  # closed by Close, Esc or a click outside: gone, so they do not pile up
    dialog.open()
