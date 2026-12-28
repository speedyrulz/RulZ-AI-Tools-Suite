"""The checks the Train page runs hundreds of times after each change (rulztrainer/app/conflicts.py): what they leave out
is work, never an answer. How often the slow parts run is counted, nothing is timed."""
import copy
import dataclasses
import math
import re
import sys
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui
from rulztrainer import capabilities
from rulztrainer import config as config_module
from rulztrainer.app import conflicts
from rulztrainer.config import NO_LIMIT_KEYS, TrainConfig, family_named_in


# ---- a config's copy for one try

def test_a_try_copies_only_what_can_change(monkeypatch):
    cfg = TrainConfig()
    real, calls = copy.deepcopy, []
    monkeypatch.setattr(copy, "deepcopy", lambda x, *a: calls.append(type(x)) or real(x, *a))
    monkeypatch.setattr("rulztrainer.runplan.first_checks", lambda cfg, wait=0: None)
    assert conflicts.refusal(cfg) is None
    assert calls and not set(calls) & {TrainConfig, str, int, float, bool, type(None)}, calls


def test_the_copy_is_a_whole_one():
    cfg = TrainConfig(datasets=[{"dir": "a", "ranges": [1, 2]}], lora_targets=["attn"])
    cfg.reward_prompts = cfg.sample_prompts = ["one", "two"]  # (one list held by two fields)
    cfg.note = {"not": ["a field"]}
    out, plain = conflicts.copied(cfg), copy.deepcopy(cfg)
    assert type(out) is TrainConfig and out == plain == cfg and vars(out) == vars(plain)
    assert out.reward_prompts is out.sample_prompts and out.reward_prompts is not cfg.reward_prompts
    out.datasets[0]["ranges"].append(3)
    out.note["not"].append("more")
    out.steps = 7
    assert cfg.datasets == [{"dir": "a", "ranges": [1, 2]}] and cfg.note == {"not": ["a field"]} and cfg.steps != 7


# ---- the numbers' check

def as_before(self) -> str | None:
    """The refusal of the check as it was written before (every field, every value through the abstract types)."""
    for f in dataclasses.fields(self):
        kind, value = str(f.type), getattr(self, f.name)
        many = kind in ("list[int]", "list[float]") and isinstance(value, (list, tuple))
        kind = kind[5:-1] if many else kind
        if kind not in ("int", "float"):
            continue
        for v in value if many else (value,):
            if v is None and not many:
                continue
            known = isinstance(v, Integral) or (isinstance(v, Real) and math.isfinite(v))
            if kind == "int" and not (known and v == int(v)):
                return f"{f.name} must be a whole number, got {v!r}"
            if not known and not (v == math.inf and f.name in NO_LIMIT_KEYS):
                return f"{f.name} must be a number, got {v!r}"
    return None


ODD = [None, True, False, 0, -3, 10**30, 2.0, 2.5, -0.0, math.nan, math.inf, -math.inf, "5", "", "abc", [], [1], (1.5,),
       [None], [math.nan], [2, "x"], {}, np.int64(4), np.float32(1.5), np.float64("nan"), 1j]


@pytest.mark.parametrize("key", ["steps", "lora_rank", "learning_rate", "max_grad_norm", "resolutions",
                                 "finetune_extract_ranks", "job_name"])
def test_the_numbers_are_judged_as_before(key):
    assert key in TrainConfig.__dataclass_fields__
    for value in ODD:
        cfg = TrainConfig(steps=100)
        setattr(cfg, key, value)
        want = as_before(cfg)
        if want is None:
            try:
                cfg.validate_numbers()
            except (TypeError, ValueError) as e:  # (the checks after the numbers: steps, resolution)
                assert "must be 0 or more" in str(e) or "must be above 0" in str(e) or key == "steps", (value, e)
        else:
            with pytest.raises(ValueError, match=f"^{re.escape(want)}$"):
                cfg.validate_numbers()


def test_every_number_field_is_still_checked():
    kinds = ("int", "float", "list[int]", "list[float]")
    names = [f.name for f in dataclasses.fields(TrainConfig) if str(f.type) in kinds]
    assert len(names) > 100
    for name in names:
        cfg = TrainConfig(steps=100)
        setattr(cfg, name, ["x"] if "list" in str(TrainConfig.__dataclass_fields__[name].type) else "x")
        with pytest.raises(ValueError, match=f"^{name} must be a (whole )?number, got 'x'"):
            cfg.validate_numbers()


@pytest.mark.parametrize("empty", [None, "", "  "])
def test_an_empty_quantization_takes_its_default(empty):
    cfg = TrainConfig()
    for key in config_module.QUANT_FIELDS:
        setattr(cfg, key, empty)
    cfg.fill_empty_quants()
    assert {k: getattr(cfg, k) for k in config_module.QUANT_FIELDS} \
        == {k: TrainConfig.__dataclass_fields__[k].default for k in config_module.QUANT_FIELDS}
    cfg.transformer_quant = "none"
    cfg.fill_empty_quants()
    assert cfg.transformer_quant == "none"


# ---- the family a name says, and a family's rules

def test_a_name_is_read_once(monkeypatch):
    name = "someone/Krea-2-of-this-test_wan2.2"
    first = family_named_in(name)
    real, calls = re.search, []
    monkeypatch.setattr(re, "search", lambda *a, **k: calls.append(a) or real(*a, **k))
    assert family_named_in(name) == first == "krea2" and family_named_in(name.upper()) == first
    assert calls == []
    assert family_named_in(None) is None and family_named_in("") is None and family_named_in("nothing here") is None


def test_a_familys_rules_are_the_callers_own():
    rules = capabilities.rules_for("sdxl")
    kept = dict(rules)
    assert rules and list(capabilities.rules_for("sdxl")) == list(kept)
    rules.clear()
    assert capabilities.rules_for("sdxl") == kept and capabilities.rules_for("no_such_family") is not None


# ---- the Save as path after a change

def _form():
    form = webui.headless_form(notify=lambda *a, **k: None)
    form.rules.settle()
    form.rules.review_save_path()
    return form


def test_a_change_that_moves_no_path_reads_no_config(monkeypatch):
    form = _form()
    calls = []
    real = type(form.rules).to_config
    monkeypatch.setattr(type(form.rules), "to_config", lambda self: calls.append(1) or real(self))
    form.rules.review_save_path()
    assert calls == []
    form.w["job_name"].value = "portrait"
    form.rules.settle()
    form.rules.review_save_path()
    assert calls and form.extras["wizard_cfg_path"].value == "configs/portrait.yaml"
    assert form.rules.last_save_path == "configs/portrait.yaml" and not form.rules.save_path_typed


def test_the_path_follows_as_before():
    form = _form()
    path = form.extras["wizard_cfg_path"]
    for name, want in (("a", "configs/a.yaml"), ("  b  ", "configs/b.yaml"), ("", "configs/my_lora.yaml"),
                       (None, "configs/my_lora.yaml"), ("a", "configs/a.yaml")):
        form.w["job_name"].value = name
        form.rules.settle()
        form.rules.review_save_path()
        assert path.value == want == form.rules.last_save_path, name
    path.value = "configs/mine.yaml"  # typed by the user: it stays, the default is still remembered
    form.w["job_name"].value = "c"
    form.rules.settle()
    form.rules.review_save_path()
    assert path.value == "configs/mine.yaml" and form.rules.last_save_path == "configs/c.yaml"
    path.value = ""  # emptied: the default comes back with the next change
    form.rules.settle()
    form.rules.review_save_path()
    assert path.value == "configs/c.yaml" and not form.rules.save_path_typed
