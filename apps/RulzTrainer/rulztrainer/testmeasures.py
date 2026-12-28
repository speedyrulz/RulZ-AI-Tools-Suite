"""Test LoRAs: what the likeness score does not see, and the advisory suggestion beside the winner.

The likeness score does not see whether a picture kept the framing its prompt asked for, turned soft, or copies a
training photo. A test (loratest) measures the three for every picture, each on its own: one that cannot run says why
and never fails the test. They are summed per column (LoRA x strength) and give a suggestion, which is advice only: the
winner and the best strengths stay the highest likeness score (loratest.pick_best).

results.json gets these beside the keys it always had (docs/lora-test-contract.md):

    cells      clarity (clarity.py's index), frame ("headshot" / "upper" / "full" / None), kept (True / False / None),
               copy (SSCD match with the closest training photo), copy_of (that photo's file name)
    columns    clarity (mean), soft (True / False, None: not compared), framing {kept, counted, base_miss} or None,
               copy (the highest), copied (pictures over the limit), copy_limit
    measures   {clarity, framing, copy: {ok, note}}; copy also limit and baseline
    suggested  {contestant, strength (both None: nothing suggested), why, not_checked: [..]}

The strength 0 column (the base model without any LoRA) is the reference: framing is counted against it, it takes no
part in "soft", and it is never suggested."""
from __future__ import annotations

import logging
from pathlib import Path

from . import clarity, promptcheck

log = logging.getLogger("rulztrainer")

# guesses, not yet checked against many real tests: the suggestion is labelled advice
SUGGEST_MIN_KEPT = 0.75  # at least this share of a column's counted pictures keeps the framing asked for
SUGGEST_TIE = 2.0  # combined scores this close count as the same, and the lower strength is suggested
CELL_KEYS = {"clarity": ("clarity",), "framing": ("frame", "kept"), "copy": ("copy", "copy_of")}
COLUMN_KEYS = {"clarity": ("clarity", "soft"), "framing": ("framing",), "copy": ("copy", "copied", "copy_limit")}
NOT_BASE_NOTE = "Judged against the prompt alone: the test has no render without the LoRA."
NOT_BASE_ALSO_NOTE = "Judged against the prompt alone: the test has no render without the tested LoRA."  # Also load
NO_FRAMING_WORDS = "No prompt asks for a framing (words such as headshot, waist-up or full body)."


def is_base(strength) -> bool:
    """Strength 0 at the two decimals pictures are named with: the base model without any LoRA."""
    return f"{float(strength):.2f}" == "0.00"


def _key(entry: dict) -> tuple:
    return entry["contestant"], f"{float(entry['strength']):.2f}"


def _groups(cells: list[dict]) -> dict:
    out: dict = {}
    for c in cells:
        out.setdefault(_key(c), []).append(c)
    return out


def _short(e: Exception) -> str:
    """An error's first line, for a note."""
    text = str(e).strip()
    return (text.splitlines()[0] if text else type(e).__name__)[:200]


def _state(ok: bool, note: str | None = None, **more) -> dict:
    return {"ok": ok, "note": note, **more}


# ---------------------------------------------------------------- clarity


def add_clarity(test_dir, cells: list[dict], columns: list[dict], full: int) -> dict:
    """Each picture's clarity, each column's mean and its "soft" mark: below clarity.SOFT_RATIO of the crispest LoRA
    column. Only complete columns (`full` pictures) above strength 0 are compared: the base model is often crisper
    than every LoRA, and a part-rendered column has another mix of prompts."""
    from .pictures import on_threads

    areas: dict = {}
    for c, got in zip(cells, on_threads(lambda c: clarity.measure(Path(test_dir) / c["image"]), cells)):
        c["clarity"] = None if got is None else got["index"]
        if got is not None:
            areas[_key(c)] = got["area"]
    groups = _groups(cells)
    compare: dict = {}
    for col in columns:
        mine = groups.get(_key(col), [])
        vals = [c["clarity"] for c in mine if c["clarity"] is not None]
        col["clarity"] = sum(vals) / len(vals) if vals else None
        col["soft"] = None
        if vals and len(mine) >= full and not is_base(col["strength"]):
            compare[_key(col)] = col["clarity"]
    if cells and not areas:
        return _state(False, "No picture could be read.")
    below = clarity.soft_below(compare, areas)
    compared = {k for g in clarity.area_groups({k: areas.get(k) for k in compare}) if len(g) > 1 for k in g}
    for col in columns:
        if _key(col) in compared:
            col["soft"] = _key(col) in below
    return _state(True, None if compared else "Softness needs two or more LoRA columns to compare.")


# ---------------------------------------------------------------- framing


def add_framing(cells: list[dict], columns: list[dict], expects: list[str], frames: dict,
                why_none: str | None, companions: bool = False) -> dict:
    """Whether each picture kept the framing its prompt asks for. frames: {cell image: promptcheck.frame_of(...)}, read
    while the face model was loaded. With a strength 0 render of the same prompt it counts as the reference, as the
    training probes count against step 0: a picture the base model itself did not keep is left out (base_miss)."""
    if not any(expects):
        return _state(False, NO_FRAMING_WORDS)
    if not any(frames.values()):
        return _state(False, why_none or "The framing could not be told on any picture.")
    base: dict = {}
    for c in cells:
        if is_base(c["strength"]) and expects[c["prompt"]]:
            base[(c["prompt"], c["seed"])] = promptcheck.keeps(expects[c["prompt"]], frames.get(c["image"]))
    referenced = {p for p, _ in base}  # prompts the base model rendered: the others are judged against the words
    missed: dict = {}
    for c in cells:
        expect, frame = expects[c["prompt"]], frames.get(c["image"])
        c["frame"] = frame.get("frame") if frame else None
        kept = promptcheck.keeps(expect, frame)
        if expect and not is_base(c["strength"]) and c["prompt"] in referenced:
            ref = base.get((c["prompt"], c["seed"]))
            if ref is not True:
                kept = None
                if ref is False:
                    missed[_key(c)] = missed.get(_key(c), 0) + 1
        c["kept"] = kept
    groups = _groups(cells)
    for col in columns:
        mine = groups.get(_key(col), [])
        kept = sum(c["kept"] is True for c in mine)
        counted = kept + sum(c["kept"] is False for c in mine)
        miss = missed.get(_key(col), 0)
        col["framing"] = {"kept": kept, "counted": counted, "base_miss": miss} if counted or miss else None
    return _state(True, None if referenced else NOT_BASE_ALSO_NOTE if companions else NOT_BASE_NOTE)


# ---------------------------------------------------------------- copies of training photos


def photo_set(cfg: dict, base: Path) -> dict | None:
    """One contestant's training photos, from its run's datasets: {"photos", "folders" ({photo: dataset folder}),
    "copy_max", "models_dir", "provider"}; None when the run's copy_check is off. Raises ValueError with the reason
    when they cannot be listed."""
    from .config import TrainConfig
    from .dataset import IMAGE_EXTS
    from .loratest import trainer_cfg_dict
    from .pictures import skipped, without_originals

    tc = TrainConfig.from_dict(trainer_cfg_dict(cfg))
    if str(tc.copy_check or "auto").lower() == "off":
        return None
    photos: list[str] = []
    folders: dict[str, str] = {}
    for spec in tc.dataset_specs():
        if not spec.path:
            raise ValueError("The run's settings name no dataset folder.")
        root = Path(spec.path).expanduser()
        root = root if root.is_absolute() else Path(base) / root
        if not root.is_dir():
            raise ValueError(f"The dataset folder {root.name} is not on this machine.")
        control = root / spec.control_dir if spec.control_dir else None  # edit pairs' input pictures are not trained on
        for p in without_originals([
                p for p in sorted(root.rglob("*")) if p.suffix.lower() in IMAGE_EXTS and not skipped(p, root)
                and p.is_file() and not (control is not None and p.is_relative_to(control))]):
            photos.append(str(p))
            folders[str(p)] = str(root)
    if not photos:
        raise ValueError("The run's dataset folders hold no pictures.")
    models = Path(str(tc.models_dir or "models"))
    return {"photos": photos, "folders": folders, "copy_max": float(tc.copy_max),
            "models_dir": str(models if models.is_absolute() else Path(base) / models),
            "provider": str(tc.face_provider or "cpu")}


def add_copy(test_dir, cells: list[dict], columns: list[dict], configs: dict, base: Path, make_checker) -> dict:
    """Each picture's closest training photo (copycheck.py, SSCD). configs: {contestant: [config dicts]} (a soup has
    its ingredients'). The limit is copycheck.copy_limit over the photos' own typical best match, as in training, so a
    dataset of one shoot is not all copies. make_checker(models_dir, face_provider) -> a CopyChecker."""
    from .copycheck import copy_limit

    sets: dict = {}
    failed, off = [], 0
    for cid, cfgs in configs.items():
        try:
            found = [s for s in (photo_set(cfg, base) for cfg in cfgs) if s is not None]
        except Exception as e:  # noqa: BLE001  (an odd config or folder: that LoRA is not checked)
            failed.append(_short(e))
            continue
        if not found:
            off += 1
            continue
        first = dict(found[0])
        for more in found[1:]:  # a soup: every ingredient's photos
            first["photos"] = list(dict.fromkeys(first["photos"] + more["photos"]))
            first["folders"] = {**first["folders"], **more["folders"]}
        sets[cid] = first
    if not sets:
        note = failed[0] if failed else "The copy check is off in the run's settings (copy_check)."
        return _state(False, note, limit=None, baseline=None)
    checkers: dict = {}  # one per set of photos: saves of one run share it
    limits: dict = {}
    for cid, got in sets.items():
        key = tuple(got["photos"])
        if key not in checkers:
            checker = make_checker(got["models_dir"], got["provider"])
            loaded = next((c.model for c in checkers.values() if getattr(c, "model", None) is not None), None)
            if loaded is not None:
                checker.model = loaded
            checker.set_photos(got["photos"], got["folders"])
            checkers[key] = checker
        limits[cid] = (copy_limit(got["copy_max"], checkers[key].baseline), checkers[key].baseline)
    for c in cells:
        got = sets.get(c["contestant"])
        score, photo = (None, "") if got is None else checkers[tuple(got["photos"])].score(Path(test_dir) / c["image"])
        c["copy"], c["copy_of"] = score, Path(photo).name if photo else None
    groups = _groups(cells)
    for col in columns:
        vals = [c["copy"] for c in groups.get(_key(col), []) if c["copy"] is not None]
        limit = limits.get(col["contestant"], (None, None))[0]
        col["copy"] = max(vals) if vals else None
        col["copied"] = sum(v > limit for v in vals) if vals and limit is not None else None
        col["copy_limit"] = None if limit is None else round(limit, 4)
    for checker in checkers.values():
        if getattr(checker, "model", None) is not None:
            checker.model = None
    one = next(iter(limits.values())) if len(set(limits.values())) == 1 else (None, None)
    note = []
    if one[0] is None:
        note.append("Each LoRA was checked against the training photos of its own run.")
    if failed:
        note.append(f"Not checked for some LoRAs: {failed[0]}")
    if off:
        note.append("Not checked for LoRAs whose run has the copy check off.")
    return _state(True, " ".join(note) or None, limit=None if one[0] is None else round(one[0], 4),
                  baseline=None if one[1] is None else round(one[1], 4))


# ---------------------------------------------------------------- the suggestion


def _passes(col: dict, most: int = 0) -> list[str]:
    """Why a column is not suggested (empty: it passes). A measure that did not run does not hold a column back.
    most: the pictures the best scored column has a score for. A column's mean is over its scored pictures alone, so
    one that broke most faces would be judged by the few that came out."""
    failed = []
    if col.get("n") is not None and col["n"] < SUGGEST_MIN_KEPT * most:
        failed.append("unscored")
    fr = col.get("framing")
    if fr and fr["counted"] and fr["kept"] / fr["counted"] < SUGGEST_MIN_KEPT:
        failed.append("framing")
    if col.get("soft") is True:
        failed.append("soft")
    if col.get("copied"):
        failed.append("copied")
    return failed


def suggest(cells: list[dict], columns: list[dict], order: list[str], full: int, complete: bool = True,
            companions: bool = False) -> dict:
    """The advisory pick among the complete, scored columns above strength 0 that beat the base model (when the test
    rendered it), keep the framing, are not soft and copy no photo: the highest likeness, and of those within
    SUGGEST_TIE points of it the lowest strength. A column that lost the score of many pictures the others have one for
    (no face found in them) is passed over too. why says what was found, not_checked what was not looked at.
    companions: the test had Also load files, which strength 0 has too, so it is only without the tested LoRA."""
    zero = "the model without the tested LoRA" if companions else "the model without a LoRA"
    def nothing(why: str) -> dict:
        return {"contestant": None, "strength": None, "why": why, "not_checked": []}

    counts = {k: len(v) for k, v in _groups(cells).items()}
    scored = [c for c in columns if c.get("combined") is not None]
    if not scored:
        return nothing("Nothing was scored, so there is nothing to suggest.")
    whole = [c for c in scored if counts.get(_key(c), 0) >= full]
    base = max((c["combined"] for c in whole if is_base(c["strength"])), default=None)
    loras = [c for c in whole if not is_base(c["strength"])]
    if not loras:
        return nothing("No LoRA and strength above 0 has all its pictures and a score.")
    if base is not None:
        loras = [c for c in loras if round(c["combined"], 6) > round(base, 6)]
        if not loras:
            if not complete:  # a stopped test: the columns never rendered may have beaten it
                return nothing("The test was stopped early: no finished LoRA column made the pictures more alike than "
                               f"{zero}.")
            return nothing(f"No save made the pictures more alike than {zero}.")
    most = max((c.get("n") or 0 for c in whole), default=0)
    passing = [c for c in loras if not _passes(c, most)]
    if not passing:
        fails = [f for c in loras for f in _passes(c, most)]
        words = {"unscored": "had too many pictures without a score (no face found)",
                 "framing": "lost the framing", "soft": "turned soft", "copied": "copied a training photo"}
        parts = [f"{fails.count(k)} {v}" for k, v in words.items() if k in fails]
        which = "the only LoRA and strength column" if len(loras) == 1 else f"the {len(loras)} LoRA and strength columns"
        return nothing(f"Nothing passed: {', '.join(parts)} (of {which}).")
    top = max(c["combined"] for c in passing)
    close = [c for c in passing if top - c["combined"] <= SUGGEST_TIE + 1e-9]
    pick = min(close, key=lambda c: (c["strength"], -c["combined"], order.index(c["contestant"])))

    why, not_checked = [], []
    if pick["combined"] < top:
        why.append(f"within {SUGGEST_TIE:g} points of the highest likeness that passed, at a lower strength")
    lost = [c for c in loras if c["combined"] > pick["combined"] and "unscored" in _passes(c, most)]
    if lost:
        c = max(lost, key=lambda c: c["combined"])
        whose = "" if c["contestant"] == pick["contestant"] else " of another LoRA"
        why.append(f"strength {c['strength']:g}{whose} scored higher, but only {c['n']} of {most} pictures got a score")
    fr = pick.get("framing")
    if fr and fr["counted"]:
        text = f"framing kept {fr['kept']} of {fr['counted']}"
        if fr["base_miss"]:
            text += f" ({fr['base_miss']} left out: {zero} missed it too)"
        why.append(text)
    else:
        not_checked.append("framing")
    if pick.get("soft") is False:
        why.append("not soft")
    else:
        not_checked.append("softness")
    if pick.get("copied") == 0:
        why.append("no copies")
    else:
        not_checked.append("copies")
    if base is None:
        not_checked.append(f"whether it beats {zero}")
    text = ", ".join(why) or "highest likeness"
    return {"contestant": pick["contestant"], "strength": pick["strength"], "why": text[0].upper() + text[1:] + ".",
            "not_checked": not_checked}


# ---------------------------------------------------------------- all of it


def measure(test_dir, cells: list[dict], columns: list[dict], *, order: list[str], expects: list[str], full: int,
            frames: dict, why_no_frames: str | None, configs: dict, base: Path, make_checker,
            complete: bool = True, companions: bool = False) -> tuple[dict, dict]:
    """(measures, suggested): fills the cells and columns (in place) with every measure's keys, None where a measure
    did not run. Never raises for a measure: one that fails says so in its note and the test goes on."""
    for keys, rows in ((CELL_KEYS, cells), (COLUMN_KEYS, columns)):
        for row in rows:
            row.update({k: None for names in keys.values() for k in names})
    runs = {"clarity": lambda: add_clarity(test_dir, cells, columns, full),
            "framing": lambda: add_framing(cells, columns, expects, frames, why_no_frames, companions),
            "copy": lambda: add_copy(test_dir, cells, columns, configs, base, make_checker)}
    measures = {}
    for name, run in runs.items():
        try:
            measures[name] = run()
        except Exception as e:  # noqa: BLE001  (whatever it is: that measure is not available, the test is)
            log.warning("LoRA test: %s could not be measured (%s)", name, _short(e))
            for keys, rows in ((CELL_KEYS, cells), (COLUMN_KEYS, columns)):
                for row in rows:
                    row.update({k: None for k in keys[name]})  # nothing half measured
            what = {"clarity": "Clarity", "framing": "Framing", "copy": "Copies"}[name]
            measures[name] = _state(False, f"{what} could not be measured: {_short(e)}",
                                    **({"limit": None, "baseline": None} if name == "copy" else {}))
    return measures, suggest(cells, columns, order, full, complete, companions)
