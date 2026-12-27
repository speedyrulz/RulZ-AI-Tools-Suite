"""rules.VISIBLE (which settings the classic page shows, the draft's copy) against the real classic page.

tests/golden/visibility_sweep.py builds the real page in NiceGUI's user simulation, in a process of its own, and
reads each Form control's effective visibility in a sweep of states (its docstring lists them). In every state the page
equals the table, for every Form control (a key without an entry is always shown), and every entry of the table is
seen both shown and hidden.

The states include the orders in which the classic page showed a stale family before stage 2b (STALE_ORDERS): its
model show/hide sites were bound to the model preset alone and read the path inside, so after "Custom, then type the
path", a Load or a reload they showed the family in force when the preset last changed; and a Load's model type, set
after the fields, left the model source radio and the single-file fields on the family from before it. Since stage 2b
those sites follow one page-side source (webui.ModelShowHide) that the model preset, the model path and the engine's
explicit_arch drive, and the orders are compared like any other state.

The run here (about 2 minutes on CPU) takes, where a condition names families, one family that makes them hold and the
fresh page's; the stale orders: "Custom, then the path" for every family group, the others on one video family (and the
loaded model type orders with the LTX-2.5 type).
RULZ_VISIBILITY_FULL=1 runs every family group in both and in the Wizard's part (about 13 minutes; 1441 states)."""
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

SWEEP = ROOT / "tests" / "golden" / "visibility_sweep.py"
FULL = os.environ.get("RULZ_VISIBILITY_FULL") == "1"

# the orders in which the page showed a stale family before stage 2b (visibility_sweep.py part 6): each must run
STALE_ORDERS = {
    "Custom, then the path", "Custom, then the path typed", "the path typed away and back", "Reset", "a Load",
    "a Load, then a reload", "the consistent order, then a reload", "Open in Train", "Open in Train, then Undo",
    "a Load with a model type", "a Load with a model type, then a reload",
    "a second Load: only the model type differs", "a loaded model type, the path typed away",
    "a loaded model type, the path typed away and back",
}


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
    # stage 2c: in every state the draft brought the page's state serves the page's choices (values and labels) and
    # labels (what changes with the state is the draft's fields, the rest the schema's controls)
    assert swept["fields_compared"] == swept["states"], (swept["fields_compared"], swept["states"])
    fields_bad = "\n  ".join(f"{m['key']} {m['what']}: page {m['page']}, draft {m['draft']} ({m['state']})"
                             for m in swept["field_mismatches"][:25])
    assert not swept["field_mismatches"], (f"{len(swept['field_mismatches'])} differences between the classic page "
                                           f"and the draft's fields:\n  {fields_bad}")
    never = sorted(k for k in rules.VISIBLE if swept["seen"].get(k) != [False, True])
    assert not never, f"table entries the sweep never saw both shown and hidden: {never}"
    # the entries the table does not chain to the control they read (the EVA boxes, the FP4 backward cache): each
    # was compared in the state where that control is hidden and the entry's own condition holds
    apart = swept["apart"]
    assert not apart["not_reached"], f"states the sweep could not reach on the page: {apart['not_reached']}"
    print(f"\nshown by their own condition while the control they read is hidden: {apart['reached']}")
    print(f"\n{swept['states']} states, {swept['infeasible']} impossible assignments, {swept['seconds']} s, "
          f"NiceGUI {swept['nicegui']}: {swept['timing']}")


def test_the_stale_orders_ran(swept):
    """The orders that showed a stale family before stage 2b were all put on the page (and compared with the table in
    test_the_page_equals_the_table, like every other state)."""
    assert set(swept["orders"]) == STALE_ORDERS, (sorted(STALE_ORDERS - set(swept["orders"])),
                                                  sorted(set(swept["orders"]) - STALE_ORDERS))


# the setup Wizard's family settings (stage 2b B1): show_if=(Wizard.MODEL_STATE, ...), the page's model source
# and the families each is shown for (this list is the test's own: the page is held against it, not against the
# Wizard's conditions). All but the first three also need the Advanced switch, which the sweep turns on; the trigger
# word note is a character's only.
WIZARD_FAMILY_SETTINGS = {
    "Trigger word on Ideogram 4": {"ideogram4"},
    "Ideogram 4 captions": {"ideogram4"},
    "LTX-2.5 captions": {"ltx25"},
    "Train Krea's text fusion": {"krea2"},
    "Train the attention gate": {"krea2"},
    "Training adapter": {"qwen_image21", "zimage", "minimax_h3", "p_h3_image", "minimax_h3_image"},
    "Preview with Krea 2 Turbo": {"krea2"},
    "Preview with Anima Turbo": {"anima"},
    "Preview with the distilled Klein": {"flux2_klein"},
    "Preview with Z-Image Turbo": {"zimage"},
    "Preview with the distilled FLUX 3 Klein": {"flux3_klein"},
}
WIZARD_CHARACTER_ONLY = {"Trigger word on Ideogram 4"}


def test_the_wizard_follows_the_model(swept):
    """The setup Wizard's conditional settings equal their condition worked out afresh in every state of part 7 (the
    family ones follow the model source on a typed path, a Load, a reload, Reset and a loaded model type), and each
    family setting was seen shown and hidden; a loaded model type is the family followed; the Wizard's family is
    to_config's in every state."""
    wiz = swept["wizard"]
    assert wiz["states"] >= 14, wiz["states"]
    bad = "\n  ".join(f"{m['setting']}: page {'shown' if m['page'] else 'hidden'}, condition "
                      f"{'shown' if m['condition'] else 'hidden'} ({m['state']})" for m in wiz["mismatches"][:25])
    assert not wiz["mismatches"], f"{len(wiz['mismatches'])} Wizard settings shown or hidden wrongly:\n  {bad}"
    assert set(wiz["family_titles"]) == set(WIZARD_FAMILY_SETTINGS), wiz["family_titles"]
    never = sorted(t for t in WIZARD_FAMILY_SETTINGS if wiz["seen"].get(t) != [False, True])
    assert not never, f"Wizard family settings never seen both shown and hidden: {never}"
    # the page against this file's own list: in each state, exactly the settings of the model's family are shown (the
    # comparison above would pass a condition that names the wrong family; this one does not)
    assert len(wiz["shown"]) == wiz["states"] and all(s["advanced"] for s in wiz["shown"]), wiz["shown"][:3]
    wrong = []
    for s in wiz["shown"]:
        expect = sorted(t for t, fams in WIZARD_FAMILY_SETTINGS.items()
                        if s["family"] in fams and (s["character"] or t not in WIZARD_CHARACTER_ONLY))
        if s["shown"] != expect:
            wrong.append(f"{s['state']} (family {s['family']}): shown {s['shown']}, expected {expect}")
    assert not wrong, "The Wizard's family settings on the page differ from the list:\n  " + "\n  ".join(wrong[:20])
    met = {s["family"] for s in wiz["shown"]}
    unmet = sorted(t for t, fams in WIZARD_FAMILY_SETTINGS.items() if not fams & met)
    assert not unmet, f"no state of a family that shows: {unmet} (families met: {sorted(met)})"
    # stage 2b B2: a Load of a custom path that tells no family keeps its model type, so the family the page and
    # the Wizard follow is the type's (me/my-finetune with model type krea2 shows Krea's three settings), for each
    # family the sweep loads; checked against the list above like every state
    typed = {s["state"].split(": ", 1)[0].removeprefix("wizard "): s for s in wiz["shown"]
             if "a Load of me/my-finetune with model type" in s["state"]}
    assert {"krea2", "ideogram4", "ltx25", "anima", "zimage", "flux2_klein"} <= set(typed), sorted(typed)
    assert all(s["family"] == fam for fam, s in typed.items()), {f: s["family"] for f, s in typed.items()}
    assert typed["krea2"]["shown"] == ["Preview with Krea 2 Turbo", "Train Krea's text fusion",
                                       "Train the attention gate"], typed["krea2"]
    # the Wizard's own family (its last refresh's) equals to_config().arch_name() in every state: it never lags a
    # Load, a roll-back or a change of the model source (the Wizard and the Train tab can still disagree on a
    # single file's name without a model type: arch_name reads the file's name, the Train tab the path)
    assert not wiz["family_lag"], wiz["family_lag"][:10]
    assert any(s["character"] for s in wiz["shown"] if s["family"] == "ideogram4"), "the trigger word note's case"
    # the model source tells its listeners (the Wizard's) of a Load, and of a second Load of the same path whose
    # model type alone differs (no field changes: only the engine's explicit_arch hook reaches them)
    assert wiz["heard_after_load"] and wiz["heard_after_load"][-1] == "ltx25", wiz["heard_after_load"]
    assert wiz["heard_after_second_load"] and wiz["heard_after_second_load"][-1] == "krea2", \
        wiz["heard_after_second_load"]
    # the Wizard's listener on its own (no form field changed): the model source's family swapped to another (the
    # page's is krea2 after the Load with model type krea2, since B2: the swap is to LTX-2.5) moves exactly the
    # settings of the two families and nothing else; put back, they move back
    alone = wiz["listener_alone"]

    def settings_of(family):
        return {t for t, fams in WIZARD_FAMILY_SETTINGS.items() if family in fams} - WIZARD_CHARACTER_ONLY

    assert (alone["family"], alone["swapped_to"]) == ("krea2", "ltx25"), alone
    assert alone["moved"] == sorted(settings_of("krea2") ^ settings_of("ltx25")) == [
        "LTX-2.5 captions", "Preview with Krea 2 Turbo", "Train Krea's text fusion", "Train the attention gate"], alone
    assert alone["not_back"] == [], alone


def test_the_model_source_tells_its_listeners_once_per_change():
    """ModelShowHide runs its listeners after a change of its value only, and a listener that raises is reported
    (rules._report) while the others still run."""
    import webui

    heard, reported = [], []
    view = webui.ModelShowHide(("a",))
    view.listeners += [lambda: 1 / 0, lambda: heard.append(view.state)]
    rules.ERROR_SINKS.append(reported.append)
    try:
        view.state = ("a",)
        assert heard == [] and reported == []
        view.state = ("b",)
    finally:
        rules.ERROR_SINKS.remove(reported.append)
    assert heard == [("b",)]
    assert len(reported) == 1 and isinstance(reported[0], ZeroDivisionError)
