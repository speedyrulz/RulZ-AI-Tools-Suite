"""Compare: two probe renders at the same probe and seed (two steps of a run, or one step of two runs) in synced
players, optional blind voting, the vote tally, the Knockout card (knockout_card.py), and "Keep this one", which exports a
chosen checkpoint's LoRA."""
from __future__ import annotations

import collections
import json
import logging
import math
import random
import secrets
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
from nicegui import app, run, ui
from starlette.responses import FileResponse, Response

from . import knockout, state, votes
from .frame import frame, notify_error
from .jobs import list_races, list_remote_races, list_runs, read_status, safe_relative
from .monitor_page import EXPORT_KEYS, fmt_pm, fmt_score, is_remote_running, read_remote
from .theme import button
from .widgets import card, page_title

log = logging.getLogger(__name__)

AUDIO_ROUTE = "/compare/audio"
LEVEL_NOTE = ("Both renders play at the same loudness: the louder one is turned down by the difference, because the "
              "louder one usually wins a listening test.")
KEYS_NOTE = "Keys: Space plays and pauses, F flips between the two, 1, 2 and 3 vote in blind mode."


# ----------------------------------------------------------------------------------------------------------------
# Runs, steps, pairs
# ----------------------------------------------------------------------------------------------------------------

def compare_runs(output_root: str | Path) -> dict[str, dict]:
    """The runs whose status.json has scores: `{name: {"path", "scores", "summary", "steps"}}`."""
    found: dict[str, dict] = {}
    for r in list_runs(output_root):
        status = read_status(r["path"]) or {}
        scores = [s for s in (status.get("scores") or []) if isinstance(s, dict)]
        if not scores:
            continue
        summary = [s for s in (status.get("probe_summary") or []) if isinstance(s, dict)]
        steps = sorted({int(s.get("step") or 0) for s in scores})
        found[r["name"]] = {"path": Path(r["path"]), "scores": scores, "summary": summary, "steps": steps}
    return found


def compare_groups(output_root: str | Path, runs: dict[str, dict] | None = None) -> dict[str, list[str]]:
    """A race's runs together: `{race name: [run names that have scores, in the race's order]}` for local races
    (race.json), whole remote races and split remote races (remote_race.json), and a run whose remote.json names a
    race. Each run of `runs` also gets `"group"` (its race, or ""). A race with no run that has scores is left out."""
    runs = compare_runs(output_root) if runs is None else runs
    groups: dict[str, list[str]] = {}
    for race in list_races(output_root) + list_remote_races(output_root):
        names = [str(r.get("name")) for r in race.get("runs") or [] if isinstance(r, dict) and r.get("name")]
        groups[race["name"]] = names
    for name, info in runs.items():  # a run folder that names its race (a split race's parts) joins it
        remote = read_remote(info["path"]) or {}
        race = str(remote.get("race") or "")
        if race:
            members = groups.setdefault(race, [])
            if name not in members:
                members.append(name)
    out: dict[str, list[str]] = {}
    for race, names in groups.items():
        have = [n for n in names if n in runs]
        if have:
            out[race] = have
    for info in runs.values():
        info["group"] = ""
    for race, names in out.items():
        for n in names:
            runs[n]["group"] = race
    return out


def pair_key(rec: dict) -> tuple[str, int]:
    """(probe id, seed) of a score record: `probe_id` when present, otherwise `probe`."""
    return str(rec.get("probe_id") or rec.get("probe") or ""), int(rec.get("seed") or 0)


def records_at(run_info: dict, step: int) -> dict[tuple[str, int], dict]:
    return {pair_key(r): r for r in run_info["scores"] if int(r.get("step") or 0) == int(step)}


def common_pairs(run_a: dict, step_a: int, run_b: dict, step_b: int) -> list[tuple[str, int]]:
    """The (probe id, seed) pairs both steps have a render for, in a fixed order."""
    both = records_at(run_a, step_a).keys() & records_at(run_b, step_b).keys()
    return sorted(both)


def summary_at(run_info: dict, step: int) -> dict:
    for s in run_info["summary"]:
        if int(s.get("step") or 0) == int(step):
            return s
    return {}


def checkpoint_dir(run_info: dict, step: int) -> Path | None:
    """The finished checkpoint folder of a step (its probe_summary row names it and it holds state.json)."""
    rel = summary_at(run_info, step).get("checkpoint")
    if not rel or not isinstance(rel, str) or not safe_relative(rel):
        return None
    base = run_info["path"].resolve()
    folder = (base / rel).resolve()
    try:
        folder.relative_to(base)
    except ValueError:
        return None
    return folder if (folder / "state.json").is_file() else None


def render_path(run_info: dict, rec: dict) -> Path | None:
    """The WAV of a score record, only when it is a file inside the run folder."""
    rel = rec.get("path")
    if not rel or not isinstance(rel, str) or not safe_relative(rel):
        return None
    base = run_info["path"].resolve()
    wav = (base / rel).resolve()
    try:
        wav.relative_to(base)
    except ValueError:
        return None
    return wav if wav.is_file() and wav.suffix.lower() == ".wav" else None


def is_remote_run(run_dir: str | Path) -> bool:
    """Whether `run_dir` was sent to vast.ai (holds `remote.json`)."""
    return read_remote(run_dir) is not None


def run_family_and_model(run_dir: str | Path, hf_cache_dir: str = "") -> tuple[str, dict]:
    """`(family, model_dict)` from the run folder's `run_config.json`, `config.yaml`, or `status.json`."""
    folder = Path(run_dir)
    data: dict = {}
    if (folder / "run_config.json").is_file():
        try:
            raw = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data = raw
        except (OSError, ValueError):
            pass
    if not data and (folder / "config.yaml").is_file():
        try:
            import yaml

            raw = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data = raw
        except Exception:  # noqa: BLE001
            pass
    if not data:
        data = read_status(folder) or {}
    family = str(data.get("family") or "acestep15")
    model = dict(data.get("model") if isinstance(data.get("model"), dict) else {})
    if hf_cache_dir.strip() and not model.get("hf_cache_dir"):
        model["hf_cache_dir"] = hf_cache_dir.strip()
    return family, model


def sa3_base_model_cached(model: dict, variant: str = "small-music-base") -> bool:
    """Whether the Stable Audio 3 variant's base model is in this PC's cache (or `model_dir`)."""
    try:
        from ..families.stableaudio3 import family as sa3_fam

        if hasattr(sa3_fam, "local_files"):
            sa3_fam.local_files(dict(model or {}), variant or "small-music-base")
            return True
    except Exception:  # noqa: BLE001
        return False
    return True


def keep_refusal(run_info: dict, step: int, hf_cache_dir: str = "") -> str | None:
    """Why Keep this one cannot export `step` on this PC right now, or None when everything needed is here."""
    family, _ = run_family_and_model(run_info["path"], hf_cache_dir)
    if checkpoint_dir(run_info, step) is None:
        if family == "stableaudio3":
            return ("The checkpoint for this step is not on this PC: download the checkpoints first "
                    "(for Stable Audio 3, the base model must also be in this PC's cache).")
        return "The checkpoint for this step is not on this PC: download the checkpoints first."
    return base_model_refusal(run_info["path"], hf_cache_dir)


def keepable(run_info: dict | None, step: int) -> bool:
    """Whether a Keep this one button is offered: the checkpoint is here, or the run was on vast.ai and it can be
    downloaded."""
    if run_info is None:
        return False
    if checkpoint_dir(run_info, step) is not None:
        return True
    return is_remote_run(run_info["path"]) and (int(step) > 0 or bool(summary_at(run_info, step).get("checkpoint")))


def base_model_refusal(run_dir: str | Path, hf_cache_dir: str = "") -> str | None:
    """Why a checkpoint of the run cannot be exported without its base model, which is not on this PC; else None."""
    family, model = run_family_and_model(run_dir, hf_cache_dir)
    if family == "stableaudio3":
        variant = str(model.get("variant") or "small-music-base")
        if not sa3_base_model_cached(model, variant):
            return "Stable Audio 3 needs the base model in this PC's cache before a checkpoint can be exported."
    return None


# ----------------------------------------------------------------------------------------------------------------
# Opaque audio URLs
# ----------------------------------------------------------------------------------------------------------------

class AudioTokens:
    """Random token -> WAV file. The browser only ever sees `/compare/audio/<token>`, never a path or a run name.
    A file is served only when it is a .wav inside a folder registered with `allow_root` (a run folder)."""

    LIMIT = 256

    def __init__(self) -> None:
        self._files: collections.OrderedDict[str, Path] = collections.OrderedDict()
        self._roots: set[Path] = set()
        self._lock = threading.Lock()

    def allow_root(self, folder: str | Path) -> None:
        with self._lock:
            self._roots.add(Path(folder).resolve())

    def issue(self, file: str | Path) -> str:
        token = secrets.token_urlsafe(12)
        with self._lock:
            self._files[token] = Path(file).resolve()
            while len(self._files) > self.LIMIT:
                self._files.popitem(last=False)
        return token

    def url(self, token: str) -> str:
        return f"{AUDIO_ROUTE}/{token}"

    def resolve(self, token: str) -> Path | None:
        with self._lock:
            path = self._files.get(token)
            roots = list(self._roots)
        if path is None or path.suffix.lower() != ".wav" or not path.is_file():
            return None
        for root in roots:
            try:
                path.relative_to(root)
                return path
            except ValueError:
                continue
        return None

    def clear(self) -> None:
        with self._lock:
            self._files.clear()
            self._roots.clear()


TOKENS = AudioTokens()


def register_routes() -> None:
    """`GET /compare/audio/<token>`: a WAV issued for a comparison (Range supported, as the player seeks)."""

    @app.get(f"{AUDIO_ROUTE}/{{token}}")
    def serve_compare_audio(token: str):
        target = TOKENS.resolve(token)
        if target is None:
            return Response("Not found", status_code=404, media_type="text/plain")
        return FileResponse(target, media_type="audio/wav", headers={"Cache-Control": "no-store"})


# ----------------------------------------------------------------------------------------------------------------
# Loudness
# ----------------------------------------------------------------------------------------------------------------

_lufs_cache: dict[tuple, float] = {}
_lufs_lock = threading.Lock()


def file_lufs(path: str | Path) -> float:
    """Integrated loudness of a WAV in LUFS (-inf for silence or a very short file). Cached by path and mtime.
    Slow for a long file: call it from a worker thread."""
    import soundfile as sf

    from ..prep.loudness import integrated_lufs

    path = Path(path)
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    with _lufs_lock:
        if key in _lufs_cache:
            return _lufs_cache[key]
    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    value = integrated_lufs(np.ascontiguousarray(data.T), int(rate))
    with _lufs_lock:
        _lufs_cache[key] = value
    return value


def level_gains(lufs_a: float, lufs_b: float) -> tuple[float, float]:
    """Player volumes (0..1) that bring both renders to the quieter one's loudness. 1.0 each when one cannot be
    measured."""
    if not (math.isfinite(lufs_a) and math.isfinite(lufs_b)):
        return 1.0, 1.0
    diff = lufs_a - lufs_b
    if diff > 0:
        return 10 ** (-diff / 20), 1.0
    return 1.0, 10 ** (diff / 20)


# ----------------------------------------------------------------------------------------------------------------
# Keep this one
# ----------------------------------------------------------------------------------------------------------------

def export_command(run_dir: str | Path, step: int, name: str | None = None) -> list[str]:
    command = [sys.executable, "-m", "rulzmusic.export_checkpoint", str(run_dir), "--step", str(int(step))]
    return command if name is None else command + ["--name", name]


_EXPORTS_LOCK = threading.Lock()
_EXPORTS_RUNNING = 0


def exports_running() -> int:
    """How many Keep this one exports run now (the tray's Quit asks first while one does: app.rulz_status)."""
    return _EXPORTS_RUNNING


def run_export(run_dir: str | Path, step: int, name: str | None = None) -> dict:
    """Export the LoRA of one checkpoint in a subprocess, as `<name>` (None: `<run>-chosen`). Returns the JSON line it printed (`lora`, `peft_folder`,
    `step`); RuntimeError with the tool's message when it fails. Blocking: call it from a worker thread."""
    global _EXPORTS_RUNNING
    with _EXPORTS_LOCK:
        _EXPORTS_RUNNING += 1
    try:
        return _run_export(run_dir, step) if name is None else _run_export(run_dir, step, name)
    finally:
        with _EXPORTS_LOCK:
            _EXPORTS_RUNNING -= 1


def _run_export(run_dir: str | Path, step: int, name: str | None = None) -> dict:
    from . import settings

    command = export_command(run_dir, step) if name is None else export_command(run_dir, step, name)
    proc = subprocess.run(command, cwd=str(settings.package_root()), capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=1800, check=False)
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if proc.returncode != 0:
        err = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
        raise RuntimeError((lines or err or [f"the export failed (exit code {proc.returncode})"])[-1])
    try:
        info = json.loads(lines[-1])
    except (IndexError, ValueError) as e:
        raise RuntimeError("the export printed no result") from e
    if not isinstance(info, dict):
        raise RuntimeError("the export printed no result")
    return info


def running_run_dir() -> Path | None:
    """The run folder that is training right now (a race's current run included), else None."""
    st = state.get()
    helper = getattr(state, "active_run", None)
    if helper is not None:
        path, running = helper(st)
    else:  # section 2's helper is missing: fall back to the single training job
        path, running = st.jobs.current_job_dir(), st.jobs.is_running()
    return Path(path) if path is not None and running else None


def coin() -> bool:
    """Which render is shown as X when blind (tests replace this)."""
    return random.random() < 0.5


async def listen(wavs: dict[str, Path], blind: bool) -> tuple[list[str], list[str], list[float]]:
    """What a player needs for the renders `{"a": wav, "b": wav}`: which of them is first and second (mixed up when
    blind), their opaque addresses and their gains, in that order. Raises when a render cannot be read."""
    lufs = await run.io_bound(lambda: (file_lufs(wavs["a"]), file_lufs(wavs["b"])))
    gains = dict(zip("ab", level_gains(*lufs)))
    slots = ["a", "b"]
    if blind and coin():
        slots.reverse()
    return slots, [TOKENS.url(TOKENS.issue(wavs[s])) for s in slots], [gains[s] for s in slots]


# ----------------------------------------------------------------------------------------------------------------
# The page
# ----------------------------------------------------------------------------------------------------------------

class ComparePlayer(ui.element, component="compare.js"):
    """Two synced <audio> players with one play / pause, one seek bar and a switch for which one is heard."""

    def __init__(self, urls: list[str], labels: list[str], gains: list[float], voting: bool) -> None:
        super().__init__()
        self._props["urls"] = urls
        self._props["labels"] = labels
        self._props["gains"] = gains
        self._props["voting"] = voting


def run_label(name: str, step: int) -> str:
    return f"{name} - step {step}"


async def build() -> None:
    st = state.get()
    root = st.output_root()
    view: dict = {"runs": {}, "pairs": [], "index": 0, "voted": False, "groups": {}}
    # MT 0.9.0: the Fleet tab (or the Monitor) asks for a race's runs together, or one run; taken once, then cleared
    want = {"group": st.compare_group, "run": st.compare_run}
    st.compare_group = st.compare_run = None

    with frame("compare"):
        page_title("Compare", "Listen to two renders of the same probe and seed, and keep the better checkpoint.")
        picks: dict[str, ui.select] = {}
        with card("Choose two renders", "compare", "Two steps of one run, or the same step of two runs.") as pick_card:
            with ui.row().classes("w-full gap-6 items-start"):
                for side in ("a", "b"):
                    with ui.column().classes("gap-2 flex-1 min-w-[240px]"):
                        ui.label("A" if side == "a" else "B").classes("rz-card-title")
                        picks[side + "_run"] = ui.select([], label="Run").props("outlined dense") \
                            .classes("w-full").mark(f"{side}-run")
                        picks[side + "_step"] = ui.select([], label="Step").props("outlined dense") \
                            .classes("w-full").mark(f"{side}-step")
            with ui.row().classes("w-full items-center gap-4"):
                group_select = ui.select({"": "All runs"}, value="", label="Race").props("outlined dense") \
                    .classes("min-w-[240px]").mark("group")
                pair_select = ui.select({}, label="Probe and seed").props("outlined dense") \
                    .classes("min-w-[280px]").mark("pair")
                blind_switch = ui.switch("Blind mode").mark("blind")
                button("Refresh runs", icon="refresh", on_click=lambda: load_runs())
            status_label = ui.label("").classes("rz-hint")
        knockout_box = ui.column().classes("w-full gap-3")
        area = ui.column().classes("w-full gap-3")
        tally_card = ui.column().classes("w-full gap-3")

        def info_a_b() -> tuple[dict | None, int | None, dict | None, int | None]:
            ra = view["runs"].get(picks["a_run"].value)
            rb = view["runs"].get(picks["b_run"].value)
            sa, sb = picks["a_step"].value, picks["b_step"].value
            return ra, (None if sa is None else int(sa)), rb, (None if sb is None else int(sb))

        async def load_runs() -> None:
            view["runs"] = await run.io_bound(compare_runs, root)
            for r in view["runs"].values():
                TOKENS.allow_root(r["path"])
            view["groups"] = compare_groups(root, view["runs"])
            view["quiet"] = True  # the selects' change events are not ours to act on while we fill them
            group_select.set_options({"": "All runs", **{g: f"{g} ({len(m)} runs)" for g, m in view["groups"].items()}},
                                     value=group_select.value if group_select.value in view["groups"] else "")
            first = take_wanted() if (want["group"] or want["run"]) else {}
            names = group_names()
            fresh = picks["a_run"].value is None and picks["b_run"].value is None  # nothing chosen yet
            for side in ("a", "b"):
                sel = picks[side + "_run"]
                pick = first.get(side) if first.get(side) in names else sel.value
                sel.set_options(names, value=pick if pick in names else (names[0] if names else None))
                fill_steps(side)
            if fresh:
                two_renders()
            view["quiet"] = False
            await choices_changed()
            await knockout_card.sync()

        def two_renders() -> None:
            """Start on two renders that can be compared: another step of the run, else another run."""
            a, b = picks["a_run"].value, picks["b_run"].value
            if a is None or (a, picks["a_step"].value) != (b, picks["b_step"].value):
                return
            steps = view["runs"][a]["steps"]
            if len(steps) > 1:
                picks["b_step"].set_value(steps[-2])
            elif len(group_names()) > 1:
                picks["b_run"].set_value(next(n for n in group_names() if n != a))
                fill_steps("b")

        def group_names() -> list[str]:
            group = group_select.value or ""
            return list(view["groups"].get(group) or []) if group else list(view["runs"])

        def take_wanted() -> dict[str, str]:
            """Apply compare_group / compare_run once: select the race, and A and B in it."""
            group, run_name = str(want["group"] or ""), str(want["run"] or "")
            want["group"] = want["run"] = None
            if not group and run_name in view["runs"]:
                group = view["runs"][run_name].get("group") or ""  # a race's run: its race's runs together
            if group in view["groups"]:
                group_select.set_value(group)
            members = list(view["groups"].get(group) or []) or list(view["runs"])
            a = run_name if run_name in members else (members[0] if members else "")
            others = [m for m in members if m != a]
            return {"a": a, "b": others[0] if others else a}

        async def group_changed() -> None:
            names = group_names()
            view["quiet"] = True
            for side, pick in zip(("a", "b"), (names[:1], names[1:2] or names[:1])):
                sel = picks[side + "_run"]
                sel.set_options(names, value=pick[0] if pick else None)
                fill_steps(side)
            view["quiet"] = False
            await choices_changed()

        def fill_steps(side: str) -> None:
            info = view["runs"].get(picks[side + "_run"].value)
            steps = info["steps"] if info else []
            sel = picks[side + "_step"]
            sel.set_options(steps, value=sel.value if sel.value in steps else (steps[-1] if steps else None))

        async def run_changed(side: str) -> None:
            view["quiet"] = True
            fill_steps(side)
            view["quiet"] = False
            await choices_changed()

        async def choices_changed() -> None:
            ra, sa, rb, sb = info_a_b()
            view["pairs"], view["index"] = [], 0
            area.clear()
            if not view["runs"]:
                status_label.set_text("No run has probe scores yet: turn on Probes and scores on the Train page.")
            elif ra is None or rb is None or sa is None or sb is None:
                status_label.set_text("Pick a run and a step for A and B.")
            elif (picks["a_run"].value, sa) == (picks["b_run"].value, sb):
                status_label.set_text("Pick two different renders: A and B are the same step of the same run.")
            else:
                view["pairs"] = common_pairs(ra, sa, rb, sb)
                if not view["pairs"]:
                    status_label.set_text("These two steps have no probe and seed in common.")
                else:
                    status_label.set_text(f"{len(view['pairs'])} probe and seed pairs in common.")
            options = {i: f"{p} (seed {s})" for i, (p, s) in enumerate(view["pairs"])}
            view["quiet"] = True
            pair_select.set_options(options, value=0 if options else None)
            view["quiet"] = False
            await show_pair()
            await refresh_tally()

        async def pair_changed() -> None:
            if pair_select.value is None or pair_select.value == view["index"]:
                return
            view["index"] = int(pair_select.value)
            await show_pair()

        async def show_pair() -> None:
            area.clear()
            view["voted"] = False
            view["shown"] = shown = view.get("shown", 0) + 1  # a newer call replaces this one while it waits
            if not view["pairs"] or view["ko_playing"]:  # a knockout match shows no names and has its own player
                return
            ra, sa, rb, sb = info_a_b()
            probe, seed = view["pairs"][view["index"]]
            rec = {"a": records_at(ra, sa)[(probe, seed)], "b": records_at(rb, sb)[(probe, seed)]}
            wavs = {"a": render_path(ra, rec["a"]), "b": render_path(rb, rec["b"])}
            blind = bool(blind_switch.value)
            if None in wavs.values():
                with area:
                    ui.label("A render file is missing for this probe and seed.").classes("rz-err text-sm") \
                        .mark("missing-render")
                return
            try:
                slots, urls, gains = await listen(wavs, blind)
            except Exception as e:  # noqa: BLE001  (a damaged or empty file)
                if shown == view["shown"]:
                    with area:
                        ui.label(f"A render cannot be read: {e}").classes("rz-err text-sm").mark("unreadable-render")
                return
            if shown != view["shown"]:
                return
            view["slots"] = slots  # slot 0 and 1 (X and Y when blind): which of A and B each is
            labels = ["X", "Y"] if blind else ["A", "B"]
            view["urls"] = urls
            with area:
                with card(f"{probe} (seed {seed})", "music_note"):
                    player = ComparePlayer(urls, labels, gains, blind).mark("compare-player")
                    ui.label(LEVEL_NOTE).classes("rz-hint")
                    ui.label(KEYS_NOTE).classes("rz-hint")
                    if blind:
                        player.on("vote", lambda e: vote(str(e.args)))
                        with ui.row().classes("items-center gap-2"):
                            button("X is better", icon="looks_one", on_click=lambda: vote("first")).mark("vote-x")
                            button("Y is better", icon="looks_two", on_click=lambda: vote("second")).mark("vote-y")
                            button("Same", icon="drag_handle", on_click=lambda: vote("tie")).mark("vote-same")
                        ui.label("Scores and run names are hidden until you vote.").classes("rz-hint")
                        view["reveal"] = ui.column().classes("w-full gap-2")
                    else:
                        with ui.row().classes("w-full gap-4 items-start"):
                            for side, name, info, step in (("a", picks["a_run"].value, ra, sa),
                                                           ("b", picks["b_run"].value, rb, sb)):
                                side_card(side, name, info, step, rec[side])

        def side_card(side: str, name: str, info: dict, step: int, rec: dict) -> None:
            """One side's scores for the render and its step's summary values with their spreads."""
            summary = summary_at(info, step)
            with ui.column().classes("rz-step-card gap-1 flex-1").mark(f"side-{side}"):
                ui.label(f"{side.upper()}: {run_label(name, step)}").classes("rulz-mono text-sm rz-num")
                for text in (f"Style (train): {fmt_score(rec.get('style_train'))}",
                             f"Held-out: {fmt_score(rec.get('style_held_out'))}",
                             f"Prompt match: {fmt_score(rec.get('prompt_match'))}",
                             f"From start: {fmt_score(rec.get('from_start'))}",
                             f"WER: {fmt_score(rec.get('wer'))}"):
                    ui.label(text).classes("text-xs rulz-muted rz-num")
                ui.label("Step summary").classes("rz-hint")
                for text in (f"Style drift: {fmt_pm(summary.get('drift'), summary.get('drift_spread'))}",
                             f"Held-out similarity: {fmt_pm(summary.get('held_out'), summary.get('held_out_spread'))}",
                             f"WER change: {fmt_pm(summary.get('wer_change'), summary.get('wer_change_spread'))}",
                             f"PQ: {fmt_pm(summary.get('pq'), summary.get('pq_spread'))}"):
                    ui.label(text).classes("text-xs rulz-muted rz-num")

        async def vote(which: str) -> None:
            """A blind vote: `which` is "first" (X), "second" (Y) or "tie". Saved, then revealed."""
            if view["voted"] or not view["pairs"] or not blind_switch.value or which not in ("first", "second", "tie"):
                return
            view["voted"] = True
            ra, sa, rb, sb = info_a_b()
            probe, seed = view["pairs"][view["index"]]
            winner = "tie" if which == "tie" else view["slots"][0 if which == "first" else 1]
            a = {"run": picks["a_run"].value, "step": sa}
            b = {"run": picks["b_run"].value, "step": sb}
            notes: list[str] = []
            try:
                await run.io_bound(votes.record, root, a, b, probe, seed, winner, True, notes)
            except OSError as e:  # the votes file cannot be read or moved aside: nothing was written
                view["voted"] = False
                notify_error(str(e))
                return
            for note in notes:  # a damaged votes file was kept aside
                ui.notify(note, type="warning", multi_line=True)
            view["last_vote"] = winner
            labels = ("X", "Y")
            with view["reveal"]:
                for i, side in enumerate(view["slots"]):
                    name, step = (a["run"], sa) if side == "a" else (b["run"], sb)
                    ui.label(f"{labels[i]} was {run_label(name, step)}").classes("rulz-mono text-sm rz-num") \
                        .mark(f"reveal-{labels[i].lower()}")
                result = {"a": "A", "b": "B"}.get(winner)
                ui.label("You voted: same" if result is None else f"You voted: {result} is better") \
                    .classes("text-sm rz-num").mark("vote-result")
                if view["index"] + 1 < len(view["pairs"]):
                    button("Next pair", icon="skip_next", on_click=next_pair).mark("next-pair")
                else:
                    ui.label("That was the last pair.").classes("rz-hint")

        async def next_pair() -> None:
            if view["index"] + 1 < len(view["pairs"]):
                view["index"] += 1
                view["quiet"] = True
                pair_select.set_value(view["index"])
                view["quiet"] = False
                await show_pair()

        async def refresh_tally() -> None:
            """The tally and its Keep buttons: outside blind mode only."""
            tally_card.clear()
            view["tallied"] = tallied = view.get("tallied", 0) + 1  # a newer call replaces this one while it waits
            if blind_switch.value or view["ko_playing"]:
                return
            hidden = await run.io_bound(knockout.unfinished, root)  # its votes would say who was X and who was Y
            table = {} if hidden else await run.io_bound(votes.tally, root)
            if tallied != view["tallied"]:
                return
            rows = sorted(table.items(), key=lambda kv: (-(kv[1]["wins"] - kv[1]["losses"]), -kv[1]["wins"], kv[0]))
            with tally_card:
                with card("Votes", "how_to_vote", "Blind votes only; the latest vote of each comparison counts."):
                    if hidden:
                        ui.label("Votes are hidden while a knockout is unfinished: finish or discard it to see them.") \
                            .classes("rz-hint").mark("votes-hidden")
                        return
                    if not rows:
                        ui.label("No blind votes yet.").classes("rz-hint").mark("no-votes")
                        return
                    first_keepable = True
                    for (name, step), t in rows:
                        can_keep = keepable(view["runs"].get(name), step)
                        with ui.column().classes("rz-step-card gap-1 w-full").mark(f"tally-{name}-{step}"):
                            with ui.row().classes("w-full items-center gap-4 no-wrap"):
                                ui.label(run_label(name, step)).classes("rulz-mono text-sm rz-num flex-1 min-w-0")
                                ui.label(f"Wins {t['wins']}  Losses {t['losses']}  Ties {t['ties']}") \
                                    .classes("text-sm rz-num")
                                if can_keep:
                                    # one primary button per view: the top-ranked keepable row's
                                    btn = button("Keep this one", icon="inventory_2",
                                                 kind="primary" if first_keepable else "secondary") \
                                        .mark(f"keep-{name}-{step}")
                                    first_keepable = False
                            if can_keep:
                                keep_row(name, step, btn, f"keep-note-{name}-{step}")

        def keep_row(name: str, step: int, btn: ui.button, mark: str = "ko-keep-note") -> None:
            """The line under a Keep this one button that says what came of it, and the button's click."""
            note_row = ui.row().classes("w-full items-start gap-2 no-wrap")
            note_row.set_visibility(False)
            with note_row:
                note_icon = ui.icon("info").classes("text-base")
                note = ui.label("").classes("text-xs rz-num flex-1 min-w-0") \
                    .style("word-break: break-word; overflow-wrap: anywhere").mark(mark)
            btn.on_click(lambda _=None, n=name, s=step, b=btn, r=(note_row, note_icon, note): keep(n, s, b, r))

        async def keep(name: str, step: int, btn: ui.button, parts: tuple) -> None:
            note_row, note_icon, note = parts

            def say(text: str, tone: str, icon: str) -> None:
                """The result on its own full-width line under the row: a word and an icon in the tone's colour."""
                note.set_text(text)
                for el in (note, note_icon):
                    el.classes(remove="rz-err rz-ok rulz-muted", add=tone)
                note_icon.props(f'name="{icon}"')
                note_row.set_visibility(True)

            busy = view.setdefault("keep_busy", set())  # a double click must not start two exports
            if (name, step) in busy:
                return
            info = view["runs"].get(name)
            if info is None:
                return
            busy.add((name, step))
            btn.disable()
            try:
                await _keep(name, step, btn, info, say)
            finally:
                busy.discard((name, step))
                btn.enable()

        async def _keep(name: str, step: int, btn: ui.button, info: dict, say) -> None:
            running = running_run_dir()
            if (running is not None and running.resolve() == info["path"].resolve()) or is_remote_running(info["path"]):
                say("This run is still training: wait for it to finish, or stop it first.", "rz-err", "error")
                return
            refusal = await run.io_bound(keep_refusal, info, step, st.settings.hf_cache_dir)
            if refusal:
                say(refusal, "rz-err", "error")
                return
            say("Exporting...", "rulz-muted", "hourglass_top")
            try:
                result = await run.io_bound(run_export, info["path"], step)
                exported = [str(result[k]).strip() for k in EXPORT_KEYS
                            if isinstance(result.get(k), (str, Path)) and str(result.get(k)).strip()]
                if len(exported) > 1 and any(Path(p).exists() for p in exported):
                    exported = [p for p in exported if Path(p).exists()]
                if not exported:
                    text = "Exported"
                elif len(exported) == 1:
                    text = f"Exported: {exported[0]}"
                else:
                    text = f"Exported: {', '.join(exported[:-1])} and {exported[-1]}"
                say(text, "rz-ok", "check_circle")
            except Exception as e:  # noqa: BLE001
                log.warning("export of %s step %s failed: %s", name, step, e)
                say(f"Export failed: {e}", "rz-err", "error")

        async def blind_changed() -> None:
            await show_pair()
            await refresh_tally()

        async def knockout_changed() -> None:
            """A knockout starts, stops or ends: while one is played, only its card is shown."""
            pick_card.set_visibility(not view["ko_playing"])
            await show_pair()
            await refresh_tally()

        def when_user(fn, *args):
            """A change handler that ignores the changes the page makes itself (see view["quiet"])."""
            return lambda _: None if view.get("quiet") else fn(*args)

        # before the first load: it waits for files, and a choice made meanwhile must not be lost
        group_select.on_value_change(when_user(group_changed))
        picks["a_run"].on_value_change(when_user(run_changed, "a"))
        picks["b_run"].on_value_change(when_user(run_changed, "b"))
        picks["a_step"].on_value_change(when_user(choices_changed))
        picks["b_step"].on_value_change(when_user(choices_changed))
        pair_select.on_value_change(when_user(pair_changed))
        blind_switch.on_value_change(lambda _: blind_changed())
        from .knockout_card import build_knockout_card

        with knockout_box:
            knockout_card = build_knockout_card(root=root, view=view, keep_row=keep_row, changed=knockout_changed,
                                                reload=load_runs)
        await load_runs()
