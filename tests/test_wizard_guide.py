"""The classic setup Wizard's value logic, step by step on the real classic page, against its golden
(tests/golden/wizard_guide.json, release 3a stage 0): moving that logic out of webui.py (stage 1) must give the same
recording. tests/golden/wizard_guide.py runs the page (NiceGUI's user simulation) in a process of its own; its
docstring lists what each step keeps. An intended change of the Wizard's behaviour: run
`python tests/golden/wizard_guide.py --write` and review the golden's diff in the PR."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tests" / "golden" / "wizard_guide.py"
GOLDEN = ROOT / "tests" / "golden" / "wizard_guide.json"
GONE = "<gone>"
REGENERATE = ("An intended change of the Wizard: run `python tests/golden/wizard_guide.py --write` and review the "
              "diff of tests/golden/wizard_guide.json in the PR.")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("wizard_guide") / "out.json"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, str(SCRIPT), str(out)], cwd=str(ROOT), env=env, timeout=900,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def show(value) -> str:
    text = json.dumps(value, sort_keys=True)
    return text if len(text) <= 200 else text[:197] + "..."


def differences(golden: dict, now: dict, limit: int = 40) -> list[str]:
    """Readable differences: scenario, step, field (section.key), golden against now."""
    out: list[str] = []
    absent = "(absent)"

    def fields(where: str, a: dict, b: dict) -> None:
        for key in sorted(set(a) | set(b)):
            av, bv = a.get(key, absent), b.get(key, absent)
            if av == bv:
                continue
            if isinstance(av, dict) and isinstance(bv, dict):
                for k in sorted(set(av) | set(bv)):
                    if av.get(k, absent) != bv.get(k, absent):
                        out.append(f"{where} {key}.{k}: golden {show(av.get(k, absent))}, now {show(bv.get(k, absent))}")
            else:
                out.append(f"{where} {key}: golden {show(av)}, now {show(bv)}")

    fields("fresh page:", golden.get("fresh", {}), now.get("fresh", {}))
    gs, ns = golden.get("scenarios", {}), now.get("scenarios", {})
    for name in sorted(set(gs) | set(ns)):
        if name not in gs or name not in ns:
            out.append(f"scenario {name}: {'new' if name not in gs else 'gone'}")
            continue
        a, b = gs[name], ns[name]
        for i in range(max(len(a), len(b))):
            if i >= len(a) or i >= len(b):
                out.append(f"{name} step {i + 1}: {'new' if i >= len(a) else 'gone'}")
                continue
            fields(f"{name} step {i + 1} ({b[i].get('step')}):", a[i], b[i])
    for key in ("failures", "background"):
        if golden.get(key) != now.get(key):
            out.append(f"{key}: golden {show(golden.get(key))}, now {show(now.get(key))}")
    return out[:limit] + ([f"... and {len(out) - limit} more"] if len(out) > limit else [])


def states(data: dict, name: str) -> dict:
    """{step label: the full state after it} for a scenario, the per-step changes folded onto the fresh page."""
    now = {k: dict(data["fresh"].get(k, {})) for k in ("values", "recs", "rows")}
    out = {}
    for step in data["scenarios"][name]:
        for key in ("values", "recs", "rows"):
            for k, v in step.get(key, {}).items():
                if v == GONE:
                    now[key].pop(k, None)
                else:
                    now[key][k] = v
        out[step["step"]] = {**{k: dict(v) for k, v in now.items()}, "wizard": step["wizard"],
                             "review": step.get("review")}
    return out


def test_the_recording_is_the_golden(run, golden):
    assert run["failures"] == [] and run["background"] == [], (run["failures"], run["background"])
    found = differences(golden, run)
    assert not found, "\n".join(found + [REGENERATE])


# ---- the facts the golden must hold (a wrong golden cannot pass silently); read from the golden itself, so they hold
# for the recording too once it equals the golden
def test_the_golden_has_no_failures(golden):
    assert golden["failures"] == [] and golden["background"] == []
    for name, steps in golden["scenarios"].items():
        for step in steps:
            assert "raised" not in step and "errors" not in step and "row_faults" not in step, (name, step["step"])


def test_a_character_set_up_writes_the_wizards_basics(golden):
    """Over values typed before it: rank 32 / alpha 32, adamw8bit at 1e-4 (WIZARD_BASICS), the identity recipe on."""
    after = states(golden, "writes_character")["set-up"]
    v = after["values"]
    assert (v["network_type"], v["lora_rank"], v["lora_alpha"], v["optimizer"], v["learning_rate"],
            v["lr_alpha_scale"], v["preset_toggle"]) == ("lora", 32, 32.0, "adamw8bit", 1e-4, False, True), v
    assert after["wizard"]["set_up"] and after["wizard"]["goal"] == "character"


def test_moss_picked_after_the_set_up_gets_its_family_values(golden):
    s = states(golden, "switch_moss")
    krea, moss = s["set-up"]["values"], s["model MOSS-Image-Base"]
    assert moss["values"]["timestep_sampling"] == "reference" and moss["values"]["weight_decay"] == 1e-4
    assert moss["wizard"]["model_auto_family"] == "moss_image"
    assert moss["wizard"]["model_auto_prev"]["timestep_sampling"] == krea["timestep_sampling"]


def test_leaving_moss_untouched_gives_the_previous_values_back(golden):
    steps = golden["scenarios"]["switch_moss"]
    s = states(golden, "switch_moss")
    before, back = s["set-up"]["values"], states(golden, "switch_moss")[steps[-1]["step"]]
    assert steps[-1]["step"] == "model Krea-2-Raw"
    for key in ("timestep_sampling", "weight_decay", "sample_skip_layer"):
        assert back["values"][key] == before[key], key
    assert back["wizard"]["model_auto_applied"] == {}


def test_a_value_typed_by_hand_stays_when_leaving_the_family(golden):
    steps = golden["scenarios"]["switch_moss_typed"]
    back = states(golden, "switch_moss_typed")[steps[-1]["step"]]
    assert steps[-1]["step"] == "model Krea-2-Raw"
    assert back["values"]["weight_decay"] == 0.05
    assert back["values"]["timestep_sampling"] == states(golden, "switch_moss_typed")["set-up"]["values"][
        "timestep_sampling"]


def test_a_style_set_up_has_no_likeness_probes(golden):
    v = states(golden, "goal_style")["set-up"]["values"]
    assert v["probe_every"] == 0 and v["preset_toggle"] is False and v["face_refs"] == "" and v["race"] is False


def test_a_loaded_identity_config_keeps_its_values_until_reset(golden):
    s = states(golden, "identity_before_setup")
    assert s["set-up"]["values"]["lora_rank"] == 24  # the form's own: set-up applies nothing
    assert s["Reset (the Wizard's)"]["values"]["lora_rank"] == 32  # Reset (force) applies the basics
