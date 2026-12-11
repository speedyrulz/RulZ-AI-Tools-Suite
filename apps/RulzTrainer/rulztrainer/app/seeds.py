"""Seeds text and the run set of the new UI's Train page (release 3b): one place for what the seeds box accepts, free of
NiceGUI (webui.py imports parse_again_seeds from here under the same name, so the classic Queue again is untouched).

A "run set" is several runs of one config that differ in their seed: the draft's side value `run_as` ({"mode": "one" |
"seeds", "seeds": "<text>"}, never a TrainConfig field), the seeds the text names (resolve_seeds), the messages that stop
a set (set_problems) and the answer's `run_set` view (run_set_view)."""
from __future__ import annotations

import re

SEEDS_TEXT_MAX = 200  # characters of the seeds box
RUN_SET_MIN = 2
RUN_SET_MAX = 16
RUN_SET_LISTED = 64  # the most runs the answer's run_set lists (race.parse_seeds allows 64 in one range)
ONE = {"mode": "one", "seeds": ""}
MODES = ("one", "seeds")


def parse_again_seeds(text: str) -> tuple[str, list[int]]:
    """The Seeds box of Queue again: ("same", []) when empty, ("step", [n]) for "+n" (each run's own seed plus n),
    else ("list", seeds) for "1-4" or "1, 3, 7" (race.parse_seeds). Raises ValueError with the reason."""
    word = (text or "").strip()
    if not word:
        return "same", []
    m = re.fullmatch(r"\+\s*(\d+)", word)
    if m:
        return "step", [int(m.group(1))]
    from rulztrainer import race

    try:
        seeds = race.parse_seeds(word)
    except ValueError as e:
        if "seed range" in str(e):
            raise
        raise ValueError(f"'{word}' is not a seed list: use 1-4, 1, 3, 7 or +1, or leave it empty.") from e
    if not seeds:
        raise ValueError("No seeds in that box.")
    return "list", seeds


def own_seed(config) -> int:
    """The seed a config (a dict) holds, 42 (TrainConfig's default) when it holds none."""
    seed = config.get("seed") if isinstance(config, dict) else None
    return seed if isinstance(seed, int) and not isinstance(seed, bool) else 42


def resolve_seeds(own: int, text: str) -> list[int]:
    """The seeds a run set's text means for a config of seed `own`: empty is the config's own seed, "+n" is own + n, a
    list or range is itself; each seed once, in order. Raises ValueError (the parser's message)."""
    mode, nums = parse_again_seeds(text)
    seeds = [own] if mode == "same" else [own + nums[0]] if mode == "step" else nums
    return list(dict.fromkeys(seeds))


def clean_run_as(raw) -> dict:
    """A saved or given run_as as {"mode", "seeds"}: anything that is not one reads as one run."""
    if not isinstance(raw, dict) or raw.get("mode") not in MODES:
        return dict(ONE)
    seeds = raw.get("seeds")
    seeds = seeds if isinstance(seeds, str) and len(seeds) <= SEEDS_TEXT_MAX else ""
    return {"mode": raw["mode"], "seeds": seeds}


def set_problems(config, run_as: dict) -> list[str]:
    """What stops a run set (none for one run): a race, a resume state, text that does not parse, fewer than 2 or more
    than 16 seeds. config: the config as a dict."""
    if run_as.get("mode") != "seeds":
        return []
    out: list[str] = []
    if isinstance(config, dict) and config.get("race"):
        out.append("Several seeds cannot go with a race (a race compares its own configurations): run one run, or "
                   "turn the race off.")
    if isinstance(config, dict) and str(config.get("resume_state") or "").strip():
        out.append("Several seeds cannot resume from a training state (they would all continue the same run): run "
                   "one run, or clear the resume state.")
    try:
        seeds = resolve_seeds(own_seed(config), run_as.get("seeds") or "")
    except ValueError as e:
        out.append(f"The seeds are not usable: {e}")
    else:
        if len(seeds) < RUN_SET_MIN:
            out.append(f"Several seeds needs at least {RUN_SET_MIN} different seeds (for example 1-3): this makes "
                       f"{len(seeds)} run{'s' if len(seeds) != 1 else ''}.")
        elif len(seeds) > RUN_SET_MAX:
            out.append(f"Several seeds makes at most {RUN_SET_MAX} runs: this makes {len(seeds)}.")
    return out


def variant_name(base: str, seed: int) -> str:
    return f"{base}_s{seed}"


def run_set_view(config, run_as: dict, names=None) -> dict:
    """The answer's run_set: {"count": n, "runs": [{"seed", "job"}]}, empty for one run and for text that does not
    parse. names(config, text) -> [{"seed", "job"}] gives the job names as the server would use them now (a free name
    for each); without it, or when it fails, <job>_s<seed>. Never raises."""
    empty = {"count": 0, "runs": []}
    if not isinstance(config, dict) or run_as.get("mode") != "seeds":
        return empty
    text = run_as.get("seeds") or ""
    try:
        seeds = resolve_seeds(own_seed(config), text)
    except ValueError:
        return empty
    runs = None
    if names is not None:
        try:
            runs = [{"seed": int(r["seed"]), "job": str(r["job"])} for r in names(config, text)]
        except Exception:  # noqa: BLE001 - only the names: the plain ones stand
            runs = None
    if runs is None:
        base = str(config.get("job_name") or "")
        runs = [{"seed": s, "job": variant_name(base, s)} for s in seeds]
    return {"count": len(runs), "runs": runs[:RUN_SET_LISTED]}
