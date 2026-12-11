"""Release 3a, stage 1b: the four setup-Wizard faults the stage 0 recording found, fixed in the shared Guide
(rulztrainer/app/guide.py), over plain controls (webui.headless_form(), the form the new UI's draft uses). The classic
page's side is in tests/golden/wizard_guide.py's stage 1b scenarios."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KREA, MOSS = "Krea-2-Raw", "MOSS-Image-Base"


def _guide(**kw):
    import webui
    from rulztrainer.app.guide import Guide

    form = webui.headless_form()
    return form, Guide(form.w, form, **kw)


def _rows(form, *paths):
    picker = form.w["datasets"]
    picker.selected = list(paths)
    return {p: picker.rows[picker.key(p)] for p in paths}


def _kinds(rows) -> dict:
    return {p: r["kind"] for p, r in rows.items()}


# ---- fault 1: a Kind chosen by hand is never written over, and the Wizard gives back what it changed
def test_a_hand_set_thing_survives_character_style_character_object():
    form, g = _guide()
    rows = _rows(form, "datasets/alice", "datasets/bob")
    rows["datasets/bob"]["kind"] = "thing"  # (by hand)
    g.set_up_identity()
    assert _kinds(rows) == {"datasets/alice": "auto", "datasets/bob": "thing"}
    g.set_goal("style")
    assert _kinds(rows) == {"datasets/alice": "style", "datasets/bob": "thing"}
    assert list(g.kind_set.values()) == ["style"] and list(g.kind_prev.values()) == ["auto"]
    g.set_goal("character")
    assert _kinds(rows) == {"datasets/alice": "auto", "datasets/bob": "thing"}
    assert g.kind_set == {} and g.kind_prev == {}
    g.set_goal("object")
    assert _kinds(rows) == {"datasets/alice": "thing", "datasets/bob": "thing"}
    assert len(g.kind_set) == 1  # alice only: bob's thing is the user's, though it equals the goal's
    g.set_goal("character")
    assert _kinds(rows) == {"datasets/alice": "auto", "datasets/bob": "thing"}


def test_style_to_object_keeps_what_the_row_held_before_the_wizard():
    form, g = _guide()
    rows = _rows(form, "datasets/alice")
    g.set_up_identity()
    g.set_goal("style")
    g.set_goal("object")
    assert _kinds(rows) == {"datasets/alice": "thing"}
    assert list(g.kind_prev.values()) == ["auto"]
    g.set_goal("character")
    assert _kinds(rows) == {"datasets/alice": "auto"}


def test_a_wizard_kind_changed_by_hand_becomes_the_users():
    form, g = _guide()
    rows = _rows(form, "datasets/alice")
    g.set_up_identity()
    g.set_goal("style")
    rows["datasets/alice"]["kind"] = "person"  # (by hand, after the wizard wrote style)
    g.set_goal("character")
    assert _kinds(rows) == {"datasets/alice": "person"}
    g.set_goal("object")
    assert _kinds(rows) == {"datasets/alice": "person"}
    assert g.kind_set == {}


def test_a_refused_kind_write_is_not_recorded():
    form, g = _guide(may_write=lambda key: key != "datasets")
    rows = _rows(form, "datasets/alice")
    g.set_up_identity()
    g.set_goal("style")
    assert _kinds(rows) == {"datasets/alice": "auto"}
    assert g.kind_set == {} and g.kind_prev == {}


def test_the_kinds_record_round_trips_and_a_bad_one_is_dropped():
    form, g = _guide()
    _rows(form, "datasets/alice")
    g.set_up_identity()
    g.set_goal("style")
    saved = g.kind_state()
    assert saved is not None and set(saved) == {"set", "prev"}
    _, other = _guide()
    other.restore_kinds(saved)
    assert other.kind_set == g.kind_set and other.kind_prev == g.kind_prev
    for bad in (None, [], {"set": {"a": "style"}}, {"set": {"a": 1}, "prev": {}},
                {"set": {"a": "style"}, "prev": {"b": "auto"}}):
        other.restore_kinds(bad)
        assert other.kind_set == {} and other.kind_prev == {}, bad
    _, fresh = _guide()
    assert fresh.kind_state() is None


# ---- fault 2: after Reset the family values give back the plain values, not the hand ones Reset replaced
def _pick(form, g, preset):
    form.w["model_preset"].value = preset
    g.refresh()


def test_reset_on_moss_gives_back_the_plain_value_not_the_hand_one():
    from rulztrainer.app.guide import MODEL_AUTO_OFF
    from rulztrainer.config import TrainConfig

    form, g = _guide()
    _pick(form, g, KREA)
    g.set_up_identity()
    _pick(form, g, MOSS)
    assert g.model_auto_family == "moss_image" and "weight_decay" in g.model_auto_applied
    form.w["weight_decay"].value = 0.05  # (by hand)
    g.reset()
    assert form.w["weight_decay"].value == g.model_auto_applied["weight_decay"]  # MOSS's value again
    assert g.model_auto_prev == {k: MODEL_AUTO_OFF[k] for k in g.model_auto_applied}
    _pick(form, g, KREA)
    assert form.w["weight_decay"].value == TrainConfig.weight_decay


def test_a_normal_family_switch_still_gives_back_the_hand_value():
    form, g = _guide()
    _pick(form, g, KREA)
    g.set_up_identity()
    form.w["weight_decay"].value = 0.05  # (by hand, before MOSS-Image)
    _pick(form, g, MOSS)
    assert g.model_auto_prev["weight_decay"] == 0.05
    _pick(form, g, KREA)
    assert form.w["weight_decay"].value == 0.05


def test_a_refused_family_value_is_not_recorded():
    form, g = _guide(may_write=lambda key: key != "weight_decay")
    _pick(form, g, KREA)
    g.set_up_identity()
    form.w["weight_decay"].value = 0.05
    _pick(form, g, MOSS)
    assert g.model_auto_family == "moss_image"
    assert "weight_decay" not in g.model_auto_applied and "weight_decay" not in g.model_auto_prev
    assert "timestep_sampling" in g.model_auto_applied
    assert form.w["weight_decay"].value == 0.05


# ---- fault 3: the isolation suggestion is an offer the Guide can take (Use), never applied by the set-up
def test_isolation_is_offered_not_applied_and_apply_takes_it():
    form, g = _guide()
    form.w["trigger_word"].value = "zxq woman"
    g.set_up_identity()
    assert g.recs["isolation"][0] is True and form.w["isolation"].value is False
    g.apply(["isolation"])
    assert form.w["isolation"].value is True


# ---- fault 4: the focus after a load into a form without the Identity preset
def _plain_config(form, **fields):
    from rulztrainer.config import TrainConfig

    cfg = form.to_config().to_dict()
    keep = {k: cfg[k] for k in ("model_path", "model_source", "model_arch", "datasets", "device") if k in cfg}
    return TrainConfig(**{**keep, "job_name": "loaded", **fields})


def test_a_load_without_the_preset_puts_the_starting_focus_back():
    form, g = _guide()
    g.set_up_identity()
    g.set_focus("face_only")
    assert g.focus == "face_only"
    form.from_config(_plain_config(form))
    g.refresh()
    assert g.focus == "face_focus"


def test_a_loaded_config_whose_probes_score_the_face_alone_is_face_only():
    form, g = _guide()
    g.set_up_identity()
    form.from_config(_plain_config(form, probe_every=50, probe_face_prompt="headshot photo of zxq woman",
                                   probe_body_prompt=""))
    g.refresh()
    assert g.focus == "face_only"


def test_the_focus_is_not_read_while_the_load_is_under_way():
    form, g = _guide()
    g.set_up_identity()
    form.w["preset_toggle"].value = False
    g.set_focus("body_focus")
    with form.load_scope():
        form.loads = getattr(form, "loads", 0) + 1
        g.refresh()
        assert g.focus == "body_focus"
    g.refresh()
    assert g.focus == "face_focus"


def _listening(**kw):
    """A Guide told of every load scope's end, as the classic page's Wizard is (Form.load_end_listeners)."""
    form, g = _guide(**kw)
    form.load_end_listeners.append(g.after_load)
    return form, g


def test_switching_the_identity_preset_off_reads_the_focus_again():
    """The switch's off restores the settings from before the preset in a load scope (no Form.loads change): the
    face-only focus of the recipe does not stay on the form it left."""
    form, g = _listening()
    g.set_up_identity()
    g.set_focus("face_only")
    form.w["preset_toggle"].value = False
    assert g.focus == "face_focus"


def test_an_undo_of_a_load_reads_the_focus_for_the_form_it_puts_back():
    form, g = _listening()
    g.set_up_identity()
    form.from_config(_plain_config(form, probe_every=50, probe_face_prompt="headshot photo of zxq woman",
                                   probe_body_prompt=""))
    assert g.focus == "face_only"
    undo = form.load_with_undo(_plain_config(form))
    assert g.focus == "face_focus"
    undo()
    assert g.focus == "face_only"


def test_a_focus_picked_without_the_preset_stays_through_refreshes():
    form, g = _guide()
    g.set_up_identity()
    form.w["preset_toggle"].value = False
    g.set_focus("face_only")
    for _ in range(3):
        form.w["steps"].value = form.w["steps"].value + 1
        g.refresh()
    assert g.focus == "face_only"
