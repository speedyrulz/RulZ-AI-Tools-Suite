"""rules.VISIBLE (which settings the classic page shows, the draft's copy) against the real classic page.

tests/golden/visibility_sweep.py builds the real page in NiceGUI's user simulation, in a process of its own, and
reads each Form control's effective visibility in a sweep of states (its docstring lists them). Two parts, kept apart:

- the consistent states: the page equals the table in each, for every Form control (a key without an entry is
  always shown), and every entry of the table is seen both shown and hidden;
- the known faults of the classic page, pinned (PINNED_FAULTS): in the orders that show them, the page equals the
  table evaluated as the faulty sites read it, and nothing else differs. A repaired page fails here: take the
  repaired sites off PINNED_FAULTS and nothing else.

The run here (about 100 s on CPU) takes, where a condition names families, one family that makes them hold and the
fresh page's; the pinned orders: "Custom, then the path" for every family group, and the Load and reload orders on one
video family (and a Load with the LTX-2.5 model type).
RULZ_VISIBILITY_FULL=1 runs every family group in both (about 9 minutes)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from rulztrainer.app import rules  # noqa: E402
from test_rules_boundary import VISIBILITY_SITES, visibility_sites, webui_source  # noqa: E402

SWEEP = ROOT / "tests" / "golden" / "visibility_sweep.py"
FULL = os.environ.get("RULZ_VISIBILITY_FULL") == "1"

# the classic page's own faults (not the table's): site (as VISIBILITY_SITES names it) -> how it reads
# - "preset": bound to the model preset alone, it reads the path inside: it re-runs only when the preset changes, so
#   after "Custom, then type the path", a Load or a reload it shows the family the path had when the preset last
#   changed (the table: the family of the path now);
# - "load": it reads the form's effective family when the preset or the path changes, and a Load sets the loaded
#   model type after the fields, so after a Load it shows the path's family, not the loaded model type's (a reload
#   reads it right).
PINNED_FAULTS = {
    "train tab | data_menu.bind_visibility_from(w['model_preset'], 'value', lambda p: preset_arch(p, "
    "w['model_path'].value) in VIDEO_ARCHS)": "preset",
    "train tab | fields().bind_visibility_from(w['model_preset'], 'value', lambda p: preset_arch(p, "
    "w['model_path'].value) == 'zimage')": "preset",
    "train tab | fields().bind_visibility_from(w['model_preset'], 'value', lambda p: preset_arch(p, "
    "w['model_path'].value) == 'sdxl')": "preset",
    "train tab | w['audio_loss_weight'].bind_visibility_from(w['model_preset'], 'value', lambda p: "
    "is_ltx_arch(preset_arch(p, w['model_path'].value)))": "preset",
    "train tab | video_row.bind_visibility_from(w['model_preset'], 'value', lambda p: preset_arch(p, "
    "w['model_path'].value) in VIDEO_ARCHS)": "preset",
    "train tab | w[f'target_{t}'].bind_visibility_from(w['model_preset'], 'value', lambda p, fs=families: "
    "preset_arch(p, w['model_path'].value) in fs)": "preset",
    "train tab | w['train_text_embedder'].bind_visibility_from(w['model_preset'], 'value', lambda p: "
    "preset_arch(p, w['model_path'].value) == 'moss_image')": "preset",
    "train tab | ui.column().bind_visibility_from(w['model_preset'], 'value', lambda p: preset_arch(p, "
    "w['model_path'].value) in VIDEO_ARCHS)": "preset",
    "train tab | w['sample_frames'].bind_visibility_from(w['model_preset'], 'value', lambda p: preset_arch(p, "
    "w['model_path'].value) in VIDEO_ARCHS)": "preset",
    "train tab | w['probe_frames'].bind_visibility_from(w['model_preset'], 'value', lambda p: preset_arch(p, "
    "w['model_path'].value) in VIDEO_ARCHS)": "preset",
    "train tab | w['model_source'].bind_visibility_from(w[vis_key], 'value', files_allowed)": "load",
}
# (the single-file fields' column reads files_allowed the same way, but no state shows it: a model that reads Hugging
# Face only always ends a Load on the Hugging Face source, which hides those fields either way)


def fault_keys(kind: str) -> set[str]:
    return {k for site, how in PINNED_FAULTS.items() if how == kind for k in VISIBILITY_SITES[site]}


def pinned_expectation(key: str, state: dict) -> bool:
    """What the page shows for `key` in a pinned state, faults included."""
    values, effective = state["values"], state["effective"]
    if key in fault_keys("preset"):
        return rules.visible(key, values, effective, family=state["preset_family"])
    if key in fault_keys("load") and state["loaded"]:  # (the path's family, as the page read it then)
        return rules.visible(key, values, rules.preset_arch(values["model_preset"], values["model_path"]))
    return rules.visible(key, values, effective)


def test_the_pinned_faults_name_sites_of_the_page():
    sites = {text for _, _, text in visibility_sites(webui_source())}
    assert set(PINNED_FAULTS) <= sites, sorted(set(PINNED_FAULTS) - sites)
    assert set(PINNED_FAULTS.values()) <= {"preset", "load"}
    assert fault_keys("preset") and fault_keys("load")
    assert not fault_keys("preset") & fault_keys("load")


def test_the_adapter_lists_match_the_pages():
    """rules.ADAPTER_KINDS and RANK_KINDS are webui.ADAPTER_NAMES and RANK_NAMES rebuilt (the page's show rules for
    Rank, Alpha and the like read those)."""
    import webui

    assert set(rules.ADAPTER_KINDS) == set(webui.ADAPTER_NAMES)
    assert set(rules.RANK_KINDS) == set(webui.RANK_NAMES)


@pytest.fixture(scope="module")
def swept(tmp_path_factory):
    out = tmp_path_factory.mktemp("visibility") / "sweep.json"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, str(SWEEP), str(out)] + (["--full"] if FULL else []), cwd=str(ROOT),
                          env=env, timeout=1200, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    return json.loads(out.read_text(encoding="utf-8"))


def test_the_page_equals_the_table(swept):
    assert swept["missing"] == [], f"rules.VISIBLE keys that are not Form controls: {swept['missing']}"
    assert swept["failures"] == [], swept["failures"]  # (errors of a later timer are reported, as the golden does)
    if swept["background"]:
        print(f"\nraised later, in a task or timer (not judged): {swept['background']}")
    bad = swept["mismatches"]
    shown = "\n  ".join(f"{m['key']}: page {'shown' if m['page'] else 'hidden'}, table "
                        f"{'shown' if m['table'] else 'hidden'} ({m['state']})" for m in bad[:25])
    assert not bad, (f"{len(bad)} differences between the classic page and rules.VISIBLE (NiceGUI "
                     f"{swept['nicegui']}):\n  {shown}")
    never = sorted(k for k in rules.VISIBLE if swept["seen"].get(k) != [False, True])
    assert not never, f"table entries the sweep never saw both shown and hidden: {never}"
    # the entries the table does not chain to the control they read (the EVA boxes, the FP4 backward cache): each
    # was compared in the state where that control is hidden and the entry's own condition holds
    apart = swept["apart"]
    assert not apart["not_reached"], f"states the sweep could not reach on the page: {apart['not_reached']}"
    print(f"\nshown by their own condition while the control they read is hidden: {apart['reached']}")
    print(f"\n{swept['states']} states, {swept['infeasible']} impossible assignments, {swept['seconds']} s, "
          f"NiceGUI {swept['nicegui']}: {swept['timing']}")


def test_the_pages_known_faults_are_as_pinned(swept):
    """In the orders that show them, the page equals the table read as the faulty sites read it, and each fault is
    still there (a repaired one fails: take its sites off PINNED_FAULTS)."""
    assert swept["pinned"], "no pinned states"
    unexplained, differs = [], set()  # differs: the keys whose pinned expectation is not the table's
    for state in swept["pinned"]:
        for key, page in state["page"].items():
            want = pinned_expectation(key, state)
            if page != want:
                unexplained.append(f"{key}: page {'shown' if page else 'hidden'}, expected "
                                   f"{'shown' if want else 'hidden'} ({state['state']})")
            if want != rules.visible(key, state["values"], state["effective"]):
                differs.add(key)
    assert not unexplained, ("The page differs from rules.VISIBLE in a way PINNED_FAULTS does not explain (or a "
                             "fault was repaired: take its sites off PINNED_FAULTS):\n  "
                             + "\n  ".join(unexplained[:25]))
    gone = sorted(site for site in PINNED_FAULTS if not differs & set(VISIBILITY_SITES[site]))
    assert not gone, ("PINNED_FAULTS sites the sweep never shows differing from the table (repaired? take them off "
                      f"PINNED_FAULTS): {gone}")
