"""What a race is, before anything is written: the settings that can be raced, their values, the run names and each
run's config. Light on purpose: importing this module loads no torch and no model family (the adapter names of
Stable Audio 3 and the model check of `apply_setting` are looked up inside the functions that need them), so the
WebUI layer, the Fleet and the instance's helper can plan a race cheaply.

`rulzmusic.race` uses these functions to write a race (`make_race`) and re-exports the names it always had.

    validate(setting, values, family)           -> parsed values (ValueError with a sentence)
    run_names(taken, race_name, setting, values) -> the run folders' names
    run_configs(base, setting, values, names)    -> one config per run
    race_spec(base, race_name, setting, values, taken) -> {"name", "setting", "values", "runs": [{"name", "config"}]}
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Iterable

MIN_VALUES, MAX_VALUES = 2, 4
TIMESTEP_MODES = ("reference", "logit_normal", "uniform")
ACESTEP_ADAPTERS = ("lora", "lokr")  # rulzmusic.families.acestep15.stage.ADAPTERS (a test keeps the two equal)

RACE_SETTINGS: dict[str, dict[str, str]] = {
    "rank": {"label": "LoRA rank", "type": "int",
             "note": "Alpha follows the rank: it keeps the base alpha / rank ratio (rank 8 with alpha 16 becomes "
                     "rank 16 with alpha 32), so the LoRA's scale does not change with the rank."},
    "lr": {"label": "Learning rate", "type": "float", "note": "For example 5e-5, 1e-4, 2e-4."},
    "max_seconds": {"label": "Seconds per song", "type": "float",
                    "note": "The longest stretch of each song that training uses."},
    "timestep_mode": {"label": "Timestep mode", "type": "text",
                      "note": "One of reference, logit_normal, uniform."},
    "steps": {"label": "Steps", "type": "int", "note": "Each run trains for its own number of steps."},
    "ema_decay": {"label": "Weight average (EMA decay)", "type": "ema",
                  "note": "0 is off; for example 0, 0.98 to hear whether the average helps."},
    "adapter": {"label": "Adapter (LoRA or LoKr)", "type": "adapter",
                "note": "LoRA or LoKr; a LoKr usually needs another learning rate: give one with @, e.g. lokr@1e-3."},
}


# ---------------------------------------------------------------------------------------------------- values

def family_adapters(family: str = "acestep15") -> tuple[str, ...]:
    """Allowed adapters for a model family (`acestep15`, `stableaudio3`, `yue2` or `heartmula`)."""
    fam = str(family or "acestep15").strip() or "acestep15"
    if fam == "acestep15":
        return ACESTEP_ADAPTERS
    if fam in ("yue2", "heartmula"):
        return ("lora",)
    if fam == "stableaudio3":
        from .webui.runconfig import sa3_adapters  # pulls in the family stage: only when it is asked for

        return sa3_adapters()
    raise ValueError(f"Unknown family {fam!r}.")


def _validate_family_model(cfg: dict) -> None:
    import dataclasses

    from .families.acestep15.settings import TRAIN_VARIANTS, AceStepSettings
    from .webui.runconfig import FAMILIES, _validate_sa3_model

    family = str(cfg.get("family") or "acestep15").strip() or "acestep15"
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}: use one of {', '.join(FAMILIES)}.")
    model = cfg.get("model") or {}
    if family == "stableaudio3":
        _validate_sa3_model(model)
    elif family == "yue2":
        from .families.yue2 import settings_from_model as yue2_settings

        yue2_settings(model)
        if str((cfg.get("train") or {}).get("timestep_mode") or "") == "reference":
            raise ValueError("YuE2 has no reference timestep table: use logit_normal or uniform.")
    elif family == "heartmula":
        from .families.heartmula import settings_from_model as heartmula_settings

        heartmula_settings(model)
    else:
        fields = {f.name for f in dataclasses.fields(AceStepSettings)}
        settings = AceStepSettings(**{k: v for k, v in model.items() if k in fields})
        if settings.variant not in TRAIN_VARIANTS:
            raise ValueError(f"variant must be one of {', '.join(TRAIN_VARIANTS)}, not {settings.variant!r}")


def _parse_one(setting: str, raw: Any, family: str = "acestep15") -> Any:
    kind = RACE_SETTINGS[setting]["type"]
    label = RACE_SETTINGS[setting]["label"].lower()
    if kind == "adapter":
        adapters = family_adapters(family)
        if isinstance(raw, dict):
            unknown = set(raw) - {"adapter", "lr"}
            if unknown:
                raise ValueError(f"Unknown adapter race keys: {', '.join(sorted(unknown))}.")
            adapter = str(raw.get("adapter") or "").strip().lower()
            lr_raw = raw.get("lr")
            if adapter not in adapters:
                raise ValueError(f"{raw!r} is not an adapter: use {', '.join(adapters)}.")
            if lr_raw is None:
                return {"adapter": adapter, "lr": None}
            if isinstance(lr_raw, bool):
                raise ValueError(f"{lr_raw!r} is not a number (learning rate).")
            return {"adapter": adapter, "lr": _parse_one("lr", str(lr_raw), family=family)}
        text_raw = str(raw).strip()
        if "@" in text_raw:
            adapter_part, lr_part = text_raw.split("@", 1)
            adapter = adapter_part.strip().lower()
            if adapter not in adapters:
                raise ValueError(f"{raw!r} is not an adapter: use {', '.join(adapters)}.")
            if not lr_part.strip():
                raise ValueError(f"{raw!r} needs a learning rate after '@', e.g. {adapters[0]}@1e-4.")
            return {"adapter": adapter, "lr": _parse_one("lr", lr_part.strip(), family=family)}
        adapter = text_raw.lower()
        if adapter not in adapters:
            raise ValueError(f"{raw!r} is not an adapter: use {', '.join(adapters)}.")
        return {"adapter": adapter, "lr": None}
    if kind == "text":
        value = raw.strip().lower()
        if value not in TIMESTEP_MODES:
            raise ValueError(f"{raw!r} is not a timestep mode: use {', '.join(TIMESTEP_MODES)}.")
        return value
    try:
        number = float(raw)
    except ValueError:
        raise ValueError(f"{raw!r} is not a number ({label}).") from None
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{raw!r} is not a usable number ({label}).")
    if kind == "ema":
        if not 0.0 <= number < 1.0:
            raise ValueError(f"The EMA decay must be from 0 (off) to below 1, not {raw!r}.")
        return number
    if kind == "int":
        if number != int(number):
            raise ValueError(f"{raw!r} is not a whole number ({label}).")
        number = int(number)
    if number <= 0:
        raise ValueError(f"{label.capitalize()} must be above 0, not {raw!r}.")
    return number


def parse_values(setting: str, text: str, family: str = "acestep15") -> list:
    """2 to 4 distinct values of `setting` from comma (or semicolon, or line) separated text. A ValueError says what
    is wrong in plain words."""
    if setting not in RACE_SETTINGS:
        raise ValueError(f"Unknown race setting {setting!r}: use one of {', '.join(RACE_SETTINGS)}.")
    parts = [p.strip() for p in str(text or "").replace(";", ",").replace("\n", ",").split(",")]
    parts = [p for p in parts if p]
    values: list = []
    for raw in parts:
        value = _parse_one(setting, raw, family=family)
        if value in values:
            raise ValueError(f"The value {raw!r} is listed twice: a race needs {MIN_VALUES} to {MAX_VALUES} "
                             "different values.")
        values.append(value)
    if not MIN_VALUES <= len(values) <= MAX_VALUES:
        raise ValueError(f"A race needs {MIN_VALUES} to {MAX_VALUES} values, comma separated; got {len(values)}.")
    return values


def validate(setting: str, values: Iterable, family: str = "acestep15") -> list:
    """The parsed values of a race (`values` as strings, numbers or adapter dicts): the setting must be a race
    setting, each value valid for the family, no value twice, 2 to 4 of them. Raises a ValueError with a sentence."""
    if setting not in RACE_SETTINGS:
        raise ValueError(f"Unknown race setting {setting!r}: use one of {', '.join(RACE_SETTINGS)}.")
    family = str(family or "acestep15")
    if family in ("yue2", "heartmula") and setting == "adapter":
        name = "YuE2" if family == "yue2" else "HeartMuLa"
        raise ValueError(f"{name} trains a LoRA only: race another setting.")
    parsed: list = []
    for v in values:
        value = _parse_one(setting, v if isinstance(v, dict) else str(v), family=family)
        if value in parsed:
            raise ValueError(f"The value {v!r} is listed twice.")
        parsed.append(value)
    if not MIN_VALUES <= len(parsed) <= MAX_VALUES:
        raise ValueError(f"A race needs {MIN_VALUES} to {MAX_VALUES} values; got {len(parsed)}.")
    return parsed


def apply_setting(config: dict, setting: str, value: Any) -> dict:
    """A copy of the run config with `setting` set to `value` (for `rank`, alpha keeps its ratio to the rank)."""
    cfg = copy.deepcopy(config)
    family = str(cfg.get("family") or "acestep15")
    model = cfg.setdefault("model", {})
    train = cfg.setdefault("train", {})
    if setting == "rank":
        old_rank, old_alpha = model.get("rank"), model.get("alpha")
        model["rank"] = int(value)
        if old_rank and old_alpha is not None:
            alpha = float(old_alpha) / float(old_rank) * int(value)
            model["alpha"] = int(alpha) if alpha == int(alpha) else alpha
    elif setting == "max_seconds":
        model["max_seconds"] = float(value)
    elif setting == "lr":
        train["lr"] = float(value)
    elif setting == "timestep_mode":
        train["timestep_mode"] = str(value)
    elif setting == "steps":
        train["steps"] = int(value)
    elif setting == "ema_decay":
        if float(value) > 0:
            train["ema_decay"] = float(value)
        else:
            train.pop("ema_decay", None)  # off: a config an older instance still reads
    elif setting == "adapter":
        item = _parse_one("adapter", value, family=family)
        model["adapter"] = str(item["adapter"])
        if item.get("lr") is not None:
            train["lr"] = float(item["lr"])
    else:
        raise ValueError(f"Unknown race setting {setting!r}.")
    _validate_family_model(cfg)
    return cfg


def _value_text(value: Any) -> str:
    if isinstance(value, dict):
        adapter = str(value.get("adapter") or "")
        lr = value.get("lr")
        return f"{adapter}-{_value_text(lr)}" if lr is not None else adapter
    text = value if isinstance(value, str) else format(value, "g")
    return text.replace(".", "p").replace("+", "")


# ---------------------------------------------------------------------------------------------------- names, configs

def run_names(taken: Callable[[str], bool] | Iterable[str], race_name: str, setting: str, values: list) -> list[str]:
    """The run folders' names, one per (parsed) value: `<race name>-<setting>-<value>`, the race name shortened (never
    the value) when the name would pass 64 characters, `-2`, `-3` ... for a clash inside the race. `taken` is a set of
    names in use, or a function name -> bool; a taken name is a ValueError (nothing is renamed to dodge it)."""
    from .webui.jobs import safe_job_name

    is_taken: Callable[[str], bool] = taken if callable(taken) else set(taken).__contains__
    names: list[str] = []
    for value in values:
        # the setting and value (an adapter's learning rate included) are what tell the runs apart: when the name
        # is too long, the race name is shortened, never the value
        tail = safe_job_name(f"-{setting}-{_value_text(value)}".lstrip("-"))
        base = safe_job_name(f"{race_name[:max(1, 63 - len(tail))].rstrip('-_.')}-{tail}")
        name, n = base, 1
        while name in names or name == race_name:
            n += 1
            suffix = f"-{n}"
            name = base[:64 - len(suffix)] + suffix
        if is_taken(name):
            raise ValueError(f"The run folder {name} is already in use. Use another race name.")
        names.append(name)
    return names


def run_configs(base: dict, setting: str, values: list, names: list[str],
                output_dir: Callable[[str], str] | None = None) -> list[dict]:
    """One config per (parsed) value, as `make_race` writes them: `apply_setting(base, setting, value)` with `name` set
    to the run's name. `output_dir` is set to `output_dir(name)` when a function is given (make_race passes the
    absolute run folder), else to the bare run name, so a caller that places the folder itself overwrites it."""
    if len(values) != len(names):
        raise ValueError(f"A race has one run name per value: {len(names)} names for {len(values)} values.")
    configs = []
    for value, run_name in zip(values, names):
        cfg = apply_setting(base, setting, value)
        cfg["name"] = run_name
        cfg["output_dir"] = output_dir(run_name) if output_dir is not None else run_name
        configs.append(cfg)
    return configs


def race_spec(base: dict, race_name: str, setting: str, values: Iterable,
              taken: Callable[[str], bool] | Iterable[str]) -> dict:
    """The whole race as plain data, for the WebUI and the Fleet: `{"name", "setting", "values" (parsed), "runs":
    [{"name", "config"}]}`. Checks what `make_race` checks except the disk: the race name, the setting and values,
    probes switched on, no name taken (the race folder included). Each run's `output_dir` is its bare name (see
    `run_configs`). The held-out songs are not fixed here: pin them into `base` first (`probes.held_out`) so every
    run gets the same list."""
    from .webui.jobs import job_name_error

    error = job_name_error(race_name)
    if error:
        raise ValueError(error)
    parsed = validate(setting, values, str(base.get("family") or "acestep15"))
    if not isinstance(base.get("probes"), dict):
        raise ValueError("A race compares runs by their probe scores: turn Probes and scores on.")
    is_taken: Callable[[str], bool] = taken if callable(taken) else set(taken).__contains__
    if is_taken(race_name):
        raise ValueError(f"The race folder {race_name} is already in use. Use another race name.")
    names = run_names(is_taken, race_name, setting, parsed)
    configs = run_configs(base, setting, parsed, names)
    return {"name": race_name, "setting": setting, "values": parsed,
            "runs": [{"name": n, "config": c} for n, c in zip(names, configs)]}
