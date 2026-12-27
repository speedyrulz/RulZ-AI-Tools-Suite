"""Picking a different dataset on the Train tab starts a new training: the last run's regularisation folder, Isolation
and face / body references go back to the defaults (with a note). Only a person's click in the picker does it: adding a
second folder, re-ticking the same one, restoring the saved form, Reset, the wizard and a loaded config do not."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

webui = pytest.importorskip("webui")
from rulztrainer.config import TrainConfig  # noqa: E402


class _Box:
    def __init__(self, value=None):
        self.value = value


class _Tick(_Box):
    """The tick of a row: setting it runs the picker's changed(), as NiceGUI's on_value_change does."""

    def __init__(self, picker):
        super().__init__(False)
        self._picker = picker
        self._ready = False

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name == "value" and getattr(self, "_ready", False):
            self._picker.changed()


def _picker(*paths):
    p = object.__new__(webui.DatasetPicker)
    p.rows, p.on_change, p.listeners, p.tick_listeners, p.user_listeners = {}, None, [], [], []
    p._show_edit = False
    p._now, p._run, p._gap_anchor = set(), set(), set()
    p.events = []
    p.user_listeners.append(lambda prev, now: p.events.append((prev, list(now))))
    for path in paths:
        key = p.key(path)
        tick = _Tick(p)
        p.rows[key] = {"path": path, "use": tick, "res": _Box([]), "rep": _Box(1), "trig": _Box(""), "cls": _Box(""),
                       "kind": _Box("auto"), "wt": _Box(1.0), "smp": _Box(0), "ctrl": _Box("")}
        tick._ready = True
    return p


def click(p, path, on=True):
    """A person's click: the element's own handler sets the value (and runs changed()), then the browser event."""
    key = p.key(path)
    p.rows[key]["use"].value = on
    p._user_ticked(key, on)


def _widgets(**over):
    d = TrainConfig()
    w = {k: _Box(getattr(d, k)) for k in webui.SUBJECT_REG_KEYS + webui.SUBJECT_ISOLATION_KEYS}
    w["face_refs"], w["body_refs"] = _Box(""), _Box("")
    for k, v in over.items():
        w[k].value = v
    return w


def test_replacing_the_folder_is_a_new_training():
    p = _picker("data/anna", "data/bob")
    p.rows[p.key("data/anna")]["use"].value = True  # (set by the program: the saved form came back)
    assert p.events == []
    click(p, "data/anna", False)  # unticking everything changes nothing
    assert p.events == []
    click(p, "data/bob")
    assert len(p.events) == 1
    prev, now = p.events[0]
    assert prev == {p.key("data/anna")} and now == ["data/bob"]


def test_adding_a_second_folder_is_not_a_new_training():
    p = _picker("data/anna", "data/bob")
    click(p, "data/anna")
    click(p, "data/bob")  # next to anna
    click(p, "data/anna", False)  # then only bob is left: still no new training
    assert p.events == []


def test_reticking_the_same_folder_is_not_a_new_training():
    p = _picker("data/anna", "data/bob")
    click(p, "data/anna")
    click(p, "data/anna", False)
    click(p, "data/anna")
    assert p.events == []
    click(p, "data/bob")  # (anna is still picked)
    click(p, "data/anna", False)
    click(p, "data/bob", False)
    click(p, "data/anna")  # bob was part of that run: anna is one of its folders
    assert p.events == []


def test_the_first_pick_of_a_fresh_page_is_not_a_new_training():
    p = _picker("data/anna")
    click(p, "data/anna")
    assert p.events == []


def test_values_set_by_the_program_never_fire_even_when_they_replace_the_folder():
    """restore_page, Reset, the wizard, a loaded config and 'start again' set the picker's value or selected: no
    browser event, so _user_ticked is never called."""
    p = _picker("data/anna", "data/bob")
    p.rows[p.key("data/anna")]["use"].value = True
    p.rows[p.key("data/anna")]["use"].value = False
    p.rows[p.key("data/bob")]["use"].value = True
    assert p.events == []
    p.rows[p.key("data/bob")]["use"].value = False
    p.rows[p.key("data/anna")]["use"].value = True
    assert p.events == []


def test_other_changes_to_a_row_between_the_click_and_the_event_do_not_confuse_it():
    p = _picker("data/anna", "data/bob")
    click(p, "data/anna")
    click(p, "data/anna", False)
    key = p.key("data/bob")
    p.rows[key]["use"].value = True
    p.changed()  # (a tick listener setting the kind runs changed() again)
    p.changed()
    p._user_ticked(key, True)
    assert len(p.events) == 1


# ---- what is cleared

def test_a_new_training_clears_the_regularisation_isolation_and_references_outside_the_new_folder(tmp_path):
    new = tmp_path / "bob"
    old = tmp_path / "anna"
    for folder in (new, old):
        folder.mkdir()
    w = _widgets(reg_dir="D:/reg/women", reg_caption="a woman", reg_weight=0.5, reg_per_epoch=20, isolation=True,
                 isolation_class="woman", dop_weight=3.0, isolation_pairs=4,
                 face_refs="\n".join([str(old / "a.png"), str(new / "b.png"), str(old)]),
                 body_refs=str(old / "full.png"))
    cleared = webui.reset_subject_settings(w, [str(new)])
    d = TrainConfig()
    assert w["reg_dir"].value == "" and w["reg_caption"].value == d.reg_caption
    assert (w["reg_weight"].value, w["reg_per_epoch"].value) == (d.reg_weight, d.reg_per_epoch)
    assert w["isolation"].value is False and w["isolation_class"].value == d.isolation_class
    assert (w["dop_weight"].value, w["isolation_pairs"].value) == (d.dop_weight, d.isolation_pairs)
    assert w["face_refs"].value == str(new / "b.png")  # a reference inside the new folder stays
    assert w["body_refs"].value == ""
    assert cleared == ["the regularisation folder", "Isolation", "the face references", "the body references"]
    note = webui.new_training_note(cleared)
    assert note == ("New dataset: cleared the regularisation folder, Isolation, the face references and the body "
                    "references from the last run.")


def test_references_inside_a_picked_folder_stay_whatever_the_slashes_and_case(tmp_path):
    folder = tmp_path / "Bob"
    folder.mkdir()
    refs = [str(folder / "a.png"), str(folder).replace("\\", "/") + "/sub/b.png", str(folder) + os.sep]
    w = _widgets(face_refs="\n".join(refs))
    assert webui.reset_subject_settings(w, [str(folder).replace("\\", "/")]) == []
    assert w["face_refs"].value == "\n".join(refs)
    # a folder whose name only starts the same is not inside it
    other = str(tmp_path / "Bobby" / "a.png")
    w = _widgets(face_refs=other)
    assert webui.reset_subject_settings(w, [str(folder)]) == ["the face references"]


def test_nothing_to_clear_says_nothing(tmp_path):
    w = _widgets()
    assert webui.reset_subject_settings(w, [str(tmp_path)]) == []
    w = _widgets(face_refs=str(tmp_path / "a.png"))  # inside the picked folder
    assert webui.reset_subject_settings(w, [str(tmp_path)]) == []


def test_only_changed_settings_are_named(tmp_path):
    w = _widgets(reg_weight=0.4, dop_every=5)
    assert webui.reset_subject_settings(w, [str(tmp_path)]) == ["the regularisation settings", "the Isolation settings"]
    assert webui.new_training_note(["Isolation"]) == "New dataset: cleared Isolation from the last run."
    assert webui.new_training_note(["a", "b"]) == "New dataset: cleared a and b from the last run."


def test_the_defaults_come_from_train_config_and_list_references_work(tmp_path):
    w = _widgets()
    w["face_refs"].value = [str(tmp_path / "elsewhere" / "x.png")]
    assert webui.reset_subject_settings(w, [str(tmp_path / "bob")]) == ["the face references"]
    assert w["face_refs"].value == []
    d = TrainConfig()
    assert webui.SUBJECT_REG_KEYS == ("reg_dir", "reg_caption", "reg_weight", "reg_per_epoch")
    assert all(hasattr(d, k) for k in webui.SUBJECT_ISOLATION_KEYS)


def test_the_train_tab_hooks_the_reset_to_the_pickers_user_event():
    """The one place that calls it: the rules engine's new_training role, on the picker's user_listeners only, wired
    once by the Train tab (and by the headless form from the control spec)."""
    root = Path(__file__).resolve().parents[1]
    src = (root / "webui.py").read_text(encoding="utf-8")
    assert src.count('f.rules.wire("new_training", "datasets")') == 1
    assert src.count("reset_subject_settings(") == 0  # (only imported)
    rules_src = (root / "rulztrainer" / "app" / "rules.py").read_text(encoding="utf-8")
    assert rules_src.count("user_listeners.append(self.new_training)") == 1
    assert rules_src.count("reset_subject_settings(") == 2  # the definition and that one call
    assert webui.reset_subject_settings is webui.form_rules.reset_subject_settings


def test_the_headless_datasets_control_tells_a_new_training_like_the_picker(tmp_path):
    """The headless form's DatasetsControl shares the picker's PickHistory: a person's tick (user_tick) of a dataset
    that is not among the last picks fires; a value set by the program never does; person_set gives a whole list as
    a person's clicks (unticks first, then ticks)."""
    from rulztrainer.app.rules import DatasetsControl
    c = DatasetsControl()
    events = []
    c.user_listeners.append(lambda prev, now: events.append((set(prev), list(now))))
    c.user_tick("data/anna", True)  # the first pick: nothing to compare with
    c.user_tick("data/anna", False)
    c.user_tick("data/anna", True)  # the same again
    assert events == []
    c.user_tick("data/anna", False)
    c.user_tick("data/bob", True)
    assert events == [({c.key("data/anna")}, ["data/bob"])]
    c.value = [{"path": "data/carl"}]  # the program: no event, but carl is now the last pick
    c.value = []
    c.value = [{"path": "data/dora"}]
    assert len(events) == 1
    c.person_set([{"path": "data/eve"}])  # dora unticked, eve ticked: a person's new training
    assert len(events) == 2 and events[1] == ({c.key("data/dora")}, ["data/eve"])
    c.person_set([{"path": "data/eve"}, {"path": "data/fay"}])  # beside a picked one: not one
    c.person_set([{"path": "data/eve"}])
    assert len(events) == 2
    assert c.selected == ["data/eve"]


# ---- what a person is called: the description goes, the trigger word is named

def test_a_new_training_clears_the_description_of_the_last_person(tmp_path):
    """The preset probe prompts would describe the last person ("a young woman with long dark brown hair")."""
    w = {**_widgets(), "probe_subject": _Box("a young woman with long dark brown hair")}
    assert webui.reset_subject_settings(w, [str(tmp_path)]) == ["the subject description"]
    assert w["probe_subject"].value == ""
    assert webui.reset_subject_settings(w, [str(tmp_path)]) == []


def test_the_note_names_the_trigger_word_that_stays():
    """It may be the new one already, typed before the folder was ticked: it is never cleared, only named."""
    assert webui.new_training_note(["Isolation"], "anna1") == (
        "New dataset: cleared Isolation from the last run. The trigger word is still 'anna1'.")
    assert webui.new_training_note([], "anna1") == "New dataset: the trigger word is still 'anna1'."
    assert webui.new_training_note(["Isolation"], "") == "New dataset: cleared Isolation from the last run."


def test_a_replaced_folder_in_the_new_ui_keeps_and_names_the_trigger_word(tmp_path):
    from rulztrainer.app import draft

    folders = [tmp_path / "anna", tmp_path / "mark"]
    for folder in folders:
        folder.mkdir()
    d = draft.Draft(webui.headless_form, None, log=lambda _line: None, gpus=lambda: ["cuda:0"])

    def pick(folder, **values):
        rows = [{"path": str(folder), "resolutions": [], "repeats": 1}]
        status, out = d.patch({"id": d.id, "rev": d.rev, "set": {"datasets": rows, **values}})
        assert status == 200, out
        return out

    first = pick(folders[0], trigger_word="anna1", isolation=True, probe_subject="a young woman")
    assert not any("trigger word" in n["message"] for n in first["notices"])
    out = pick(folders[1])
    status, cfg = d.config_checked(d.id, d.rev)
    assert status == 200 and (cfg.isolation, cfg.probe_subject, cfg.trigger_word) == (False, "", "anna1")
    assert [n["message"] for n in out["notices"] if n["message"].startswith("New dataset")] == [
        "New dataset: cleared Isolation and the subject description from the last run. The trigger word is still "
        "'anna1'."]
