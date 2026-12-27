"""The settings draft, version 2: stage 1's second fix round (two reviews of the stage 1 commit). Each test is a
reviewer's sequence, written before the fix: Undo and a whole replacement that cannot be put back, a reset checked as
a set is, the app's value under a loaded model type and with the rules' inputs, the published (id, rev), rule 3's
prodigyplus exception, whose value after the Identity preset and the give-back flags, what the draft file must hold,
a whole datasets list decided once, and the pick history kept with the draft."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tests" / "golden"))

import webui  # noqa: E402
from rulztrainer.app import draft, rules  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def make(path=None, **kwargs) -> draft.Draft:
    return draft.Draft(lambda **kw: webui.headless_form(**kw), path, log=lambda line: None, **kwargs)


def ch(d: draft.Draft, changes: dict | None = None, reset: list | None = None) -> dict:
    status, out = d.patch({"id": d.id, "rev": d.rev, "set": changes or {}, "reset": reset or []})
    assert status == 200, out
    return out


def owners(body: dict) -> set[str]:
    return {k for k, f in body["fields"].items() if f["yours"]}


def failing_restore(d: draft.Draft, when):
    real = d._restore

    def restore(form, data):
        if when(data):
            raise RuntimeError("a state this version cannot take")
        real(form, data)

    d._restore = restore


# ---------------------------------------------------------------- 1. Undo whose state cannot be put back

def test_1_an_undo_that_cannot_be_put_back_raises_and_keeps_the_draft(tmp_path):
    path = tmp_path / "d.json"
    d = make(path)
    ch(d, {"seed": 7})
    d.replace(config=TrainConfig(seed=5), source="file", name="b.yaml", what="Loaded b.yaml")
    before = d.get()
    saved = path.read_text(encoding="utf-8")
    failing_restore(d, lambda data: data["form"].get("seed") == 7)
    with pytest.raises(ValueError, match="The settings from before could not be put back"):
        d.undo()
    after = d.get()
    assert (after["id"], after["rev"]) == (before["id"], before["rev"]) and after["values"] == before["values"]
    assert owners(after) == owners(before) and after["undo"] is None
    assert path.read_text(encoding="utf-8") == saved
    assert d.undo() is None  # (forgotten: it would never work)


def test_1_an_undo_that_fails_after_the_values_were_put_back_keeps_the_draft(tmp_path):
    """A rule that raises on the form being prepared, after _restore has put the values and whose they are into it:
    the draft still stands as it was, whose values included, and the error is the Undo's own."""
    d = make(tmp_path / "d.json")
    ch(d, {"seed": 7})
    d.replace(config=TrainConfig(seed=5), source="file", name="b.yaml", what="Loaded b.yaml")
    before = d.get()
    real = d._sync_notes

    def sync(form):
        if form is not d.form:  # (the form being prepared)
            raise RuntimeError("a rule broke")
        real(form)

    d._sync_notes = sync
    with pytest.raises(ValueError, match="The settings from before could not be put back"):
        d.undo()
    after = d.get()
    assert (after["id"], after["rev"]) == (before["id"], before["rev"]) and after["values"] == before["values"]
    assert owners(after) == owners(before) and after["base"] == before["base"]


# ---------------------------------------------------------------- 2. a fallback that fails too

def test_2_a_replacement_whose_fallback_fails_says_so_saves_and_forgets_the_undo(tmp_path):
    path = tmp_path / "d.json"
    d = make(path)
    ch(d, {"seed": 7})
    d.replace(config=TrainConfig(seed=5), source="file", name="b.yaml", what="Loaded b.yaml")  # (an undo is held)
    failing_restore(d, lambda data: True)

    def broken(config):
        raise RuntimeError("from_config broke")

    d.form.from_config = broken
    with pytest.raises(ValueError, match="reset to a fresh draft") as e:
        d.replace(config=TrainConfig(seed=9), source="file", name="c.yaml", what="Loaded c.yaml")
    assert "from_config broke" in str(e.value)
    body = d.get()
    assert body["undo"] is None and body["values"]["seed"] != 5
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert (saved["id"], saved["rev"]) == (body["id"], body["rev"])


def test_2_a_patch_whose_roll_back_fails_forgets_the_undo(tmp_path):
    d = make(tmp_path / "d.json")
    d.replace(config=TrainConfig(seed=5), source="file", name="b.yaml", what="Loaded b.yaml")
    failing_restore(d, lambda data: True)
    real = d._apply

    def apply(ctl, value):
        if value == "boom":
            raise RuntimeError("broken")
        real(ctl, value)

    d._apply = apply
    status, out = d.patch({"id": d.id, "rev": d.rev, "set": {"job_name": "boom"}})
    assert status == 500 and "reset to a fresh draft" in out["message"]
    assert d.get()["undo"] is None


# ---------------------------------------------------------------- 3. reset: checked as a set is; the loaded type

def test_3a_a_reset_value_the_control_cannot_take_is_skipped(tmp_path):
    d = make()
    d.replace(config=TrainConfig(model_path="me/my-finetune", model_arch="wan22_5b"), source="file", name="a.yaml")
    ch(d, {"model_file_quant": "bf16"})
    assert draft.choices(d.form.w["model_file_quant"]) == ["bf16"]
    d.app_values = lambda keys: {k: "int8_convrot" for k in keys}  # (a value the loaded family's control has not)
    out = ch(d, reset=["model_file_quant"])
    assert out["skipped"] == [{"key": "model_file_quant", "reason": "not one of its choices"}]
    assert out["values"]["model_file_quant"] == "bf16" and out["fields"]["model_file_quant"]["yours"]


def test_3b_the_apps_value_is_worked_out_under_a_loaded_model_type(tmp_path):
    d = make()
    assert d.app_values(["model_source"])["model_source"] == rules.FILE_SOURCE
    d.replace(config=TrainConfig(model_path="me/my-finetune", model_arch="ltx25"), source="file", name="a.yaml")
    assert d.form.rules.effective_family() == "ltx25"
    assert d.app_values(["model_source"])["model_source"] == rules.HF_SOURCE
    out = ch(d, reset=["model_source"])  # (the page hides the source radio for a model that reads Hugging Face only)
    assert out["values"]["model_source"] == rules.HF_SOURCE
    assert out["skipped"] == [{"key": "model_source", "reason": "hidden"}]
    # the same owner's drivers without the model type: the cache tells the two apart
    d.replace(config=TrainConfig(model_path="me/my-finetune"), source="file", name="b.yaml")
    assert d.form.rules.effective_family() != "ltx25"
    assert d.app_values(["model_source"])["model_source"] == rules.FILE_SOURCE
    d.replace(config=TrainConfig(model_path="me/my-finetune", model_arch="wan22_5b"), source="file", name="c.yaml")
    assert d.app_values(["model_file_quant"])["model_file_quant"] in draft.choices(d.form.w["model_file_quant"])


# ---------------------------------------------------------------- 4. (id, rev) published once, as a pair

class Watched(draft.Draft):
    """Every value written to `ident` (the pair the live topic reads), in order."""

    def __setattr__(self, name, value):
        if name == "ident":
            self.__dict__.setdefault("writes", []).append(value)
        super().__setattr__(name, value)


def test_4_the_pair_is_published_when_the_request_ends_never_in_between(tmp_path):
    d = Watched(lambda **kw: webui.headless_form(**kw), tmp_path / "d.json", log=lambda line: None)
    ch(d, {"seed": 7})
    first = d.ident
    failing_restore(d, lambda data: data["form"].get("job_name") == "cannot")
    state = d._state()
    state["form"] = {**state["form"], "job_name": "cannot"}
    d.writes.clear()
    with pytest.raises(ValueError):
        d.replace(state=state, source="classic")
    assert set(d.writes) <= {first} and d.ident == first  # (never a fresh id, nor the rolled-back draft's)
    d.writes.clear()
    ch(d, {"seed": 8})
    assert d.writes == [(first[0], first[1] + 1)]  # (once, as a pair, when the request ended)


def test_4_a_failed_change_reset_to_a_fresh_draft_publishes_the_fresh_pair_once(tmp_path):
    d = Watched(lambda **kw: webui.headless_form(**kw), tmp_path / "d.json", log=lambda line: None)
    ch(d, {"seed": 7})
    first = d.ident
    failing_restore(d, lambda data: True)
    d.form.from_config = lambda config: 1 / 0
    d.writes.clear()
    with pytest.raises(ValueError):
        d.replace(config=TrainConfig(seed=9))
    assert d.writes == [(d.id, first[1] + 1)] and d.id != first[0]


# ---------------------------------------------------------------- 5. rule 3's prodigyplus exception

@pytest.mark.parametrize("then", [{"preset_toggle": True}, {"finetune": True},
                                  {"optimizer": "adamw", "finetune": True}],
                         ids=["preset", "finetune", "finetune_and_optimizer"])
def test_5_a_locked_rate_a_rule_moved_elsewhere_is_the_apps(then):
    d = make()
    ch(d, {"learning_rate": 0.0003})
    locked = ch(d, {"optimizer": "prodigyplus"})
    assert locked["fields"]["learning_rate"]["yours"]
    out = ch(d, then)
    assert out["values"]["learning_rate"] not in (0.0003, 1.0) and not out["fields"]["learning_rate"]["yours"]


def test_5_the_owners_rate_given_back_stays_the_owners():
    d = make()
    ch(d, {"learning_rate": 0.0003})
    ch(d, {"optimizer": "prodigyplus"})
    back = ch(d, {"optimizer": "adamw"})
    assert back["values"]["learning_rate"] == 0.0003 and back["fields"]["learning_rate"]["yours"]


# ---------------------------------------------------------------- 6. the app's value: replay order and inputs

def test_6a_the_identity_preset_is_replayed_before_the_owners_optimizer():
    d = make()
    ch(d, {"preset_toggle": True})
    out = ch(d, {"optimizer": "prodigyplus"})
    app = d.app_values(list(rules.PRODIGYPLUS_LOCKS))
    assert app == {k: out["values"][k] for k in rules.PRODIGYPLUS_LOCKS}


def test_6b_the_trigger_word_reaches_the_presets_probe_prompts():
    d = make()
    ch(d, {"trigger_word": "ohwx"})
    on = ch(d, {"preset_toggle": True})
    assert "ohwx" in on["values"]["probe_face_prompt"] and not on["fields"]["probe_face_prompt"]["yours"]
    ch(d, {"probe_face_prompt": "mine"})
    out = ch(d, reset=["probe_face_prompt"])
    assert out["values"]["probe_face_prompt"] == on["values"]["probe_face_prompt"]


def test_6b_the_datasets_trigger_reaches_the_presets_probe_prompts():
    """The same word on the dataset's row (no set-up: the preset switched on by hand)."""
    d = make()
    ch(d, {"datasets": [{"path": "data/anna", "resolutions": [], "repeats": 1, "trigger": "ohwx"}]})
    on = ch(d, {"preset_toggle": True})
    assert "ohwx" in on["values"]["probe_face_prompt"]
    out = ch(d, reset=["probe_face_prompt"])
    assert out["values"]["probe_face_prompt"] == on["values"]["probe_face_prompt"]


# (the inputs found by tests/golden/sweep_keys.py --inputs: a key no rule is wired to whose value changes what a
# driver's change does to another key; each with one such driver change and the key it moves)
INPUT_CASES = [
    ("trigger_word", "ohwx", ("preset_toggle", True), "probe_body_prompt", {}),
    ("job_name", "elena", ("optimizer", "adamw"), "wizard_cfg_path", {}),
    ("sample_cfg", None, ("model_preset", "Krea-2-Raw"), "sample_steps", {}),
    ("sample_steps", None, ("model_preset", "Z-Image"), "sample_cfg", {}),
    ("probe_cfg", None, ("model_preset", "Krea-2-Raw"), "probe_steps", {}),  # (a pair under the preview recipe)
    ("probe_steps", None, ("model_preset", "Krea-2-Raw"), "probe_cfg", {}),
    ("train_frames", 17, ("model_preset", "Wan 2.2 TI2V-5B"), "video_data_preset", {"model_preset": "LTX-2.5"}),
    # (a driver, so the sweep leaves it out; its rows' trigger words are read as the run's: draft.GUIDE_INPUTS)
    ("datasets", [{"path": "data/anna", "resolutions": [], "repeats": 1, "trigger": "ohwx"}], ("preset_toggle", True),
     "probe_body_prompt", {}),
]  # (None: the sweep's other value, sweep_keys.another_value, as the discovery set it; the last member: set first on
# both forms, so the input can be set at all: a still model greys the frame count out)
# The discovery also found noise_run and soup_run (the Identity preset's steps): the preset reads the whole form and
# loads it back with its recipe, which switches both off, so they are the app's afterwards and an owner's value set
# after the preset never reached it; replaying them would give a value the draft never had. Not inputs here.
NOT_INPUTS = ("noise_run", "soup_run")


def test_6b_the_pinned_inputs_are_the_drafts():
    assert sorted(draft.INPUT_KEYS + draft.GUIDE_INPUTS) == sorted({case[0] for case in INPUT_CASES})
    assert not set(NOT_INPUTS) & set(draft.INPUT_KEYS)


@pytest.mark.parametrize("key, value, change, moved, first", INPUT_CASES, ids=[c[0] for c in INPUT_CASES])
def test_6b_an_input_the_owner_set_is_replayed(key, value, change, moved, first):
    if value is None:
        import sweep_keys

        value = sweep_keys.another_value({c["key"]: c for c in rules.load_spec()["controls"]}[key], "")
    d = make()
    plain = make()
    if first:
        ch(d, first)
        ch(plain, first)
    ch(plain, {change[0]: change[1]})
    assert ch(d, {key: value})["skipped"] == []
    out = ch(d, {change[0]: change[1]})
    assert out["values"][moved] != plain.get()["values"][moved], "not an input of this change (any more)"
    assert not out["fields"][moved]["yours"]
    assert d.app_values([moved])[moved] == out["values"][moved]


def test_6b_app_values_after_a_load():
    """Rule 4: every key the owner's: one second form for the keys no rule reads, one per driver and input."""
    import time

    d = make()
    d.replace(config=TrainConfig(seed=5, trigger_word="ohwx", job_name="elena"), source="file", name="a.yaml")
    made = []
    real = d.factory
    d.factory = lambda **kw: (made.append(1), real(**kw))[1]
    t0 = time.monotonic()
    d.app_values(d.keys())
    took = time.monotonic() - t0
    drivers = draft.driver_keys(d.form)
    assert len(made) == 1 + len(set(drivers) | set(draft.INPUT_KEYS)), (len(made), took)
    print(f"app_values of every key after a load: {len(made)} second forms in {took:.1f} s")


# ---------------------------------------------------------------- 7. whose value: preset and give-back flags

def test_7_the_preset_keeps_whose_values_as_rule_3_leaves_them_in_its_patch():
    d = make()
    ch(d, {"model_preset": "Krea-2-Raw"})
    steps = d.get()["values"]["sample_steps"]
    ch(d, {"sample_steps": steps})  # (the owner's, at the model's default)
    on = ch(d, {"turbo_mode": "none", "preset_toggle": True})
    assert on["values"]["sample_steps"] != steps and not on["fields"]["sample_steps"]["yours"]  # (turbo's rule)
    off = ch(d, {"preset_toggle": False})
    assert off["values"]["sample_steps"] == on["values"]["sample_steps"]
    assert not off["fields"]["sample_steps"]["yours"]


def test_7_a_turbo_mode_a_rule_had_already_taken_is_given_back_as_the_apps():
    d = make()
    ch(d, {"model_preset": "Krea-2-Raw"})
    ch(d, {"turbo_mode": "file", "turbo_lora": "C:/loras/krea2_turbo_lora.safetensors"})
    away = ch(d, {"model_preset": "Ideogram-4"})
    assert away["values"]["turbo_mode"] == "none" and not away["fields"]["turbo_mode"]["yours"]
    back = ch(d, {"model_preset": "Krea-2-Raw"})
    assert back["values"]["turbo_mode"] == "auto" and not back["fields"]["turbo_mode"]["yours"]


def test_7_a_reset_while_the_flag_holds_the_turbo_mode_makes_it_the_apps():
    d = make()
    ch(d, {"model_preset": "Krea-2-Raw"})
    ch(d, {"turbo_mode": "auto"})
    ch(d, {"model_preset": "Ideogram-4"})
    ch(d, reset=["turbo_mode"])
    back = ch(d, {"model_preset": "Krea-2-Raw"})
    assert back["values"]["turbo_mode"] == "auto" and not back["fields"]["turbo_mode"]["yours"]


# ---------------------------------------------------------------- 8. the file is checked

def saved_v2(tmp_path) -> tuple[Path, dict]:
    path = tmp_path / ".webui_draft.json"
    d = make(path)
    ch(d, {"seed": 7})
    return path, json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("change", [
    {"version": True}, {"kept": []}, {"kept": ""}, {"kept": 0}, {"kept": {"preset": 5}},
    {"kept": {"preset": "abc"}}, {"kept": {"preset": [1]}}, {"kept": {"turbo_mode": "yes"}},
    {"kept": {"model_source": 1}}, {"kept": {"preset_note": 3}}, {"kept": {"picks": [1]}},
    {"kept": {"picks": {"now": "abc"}}}], ids=lambda c: json.dumps(c))
def test_8_a_file_that_does_not_hold_what_the_draft_reads_goes_aside(tmp_path, change):
    path, data = saved_v2(tmp_path)
    path.write_text(json.dumps({**data, **change}), encoding="utf-8")
    d = make(path)
    assert d.rev == 0 and d.id != data["id"] and path.with_name(path.name + ".bad").exists()


def test_8_a_version_1_key_restore_could_not_put_back_is_not_the_owners(tmp_path):
    fresh = draft.json_safe(webui.headless_form().snapshot())
    path = tmp_path / ".webui_draft.json"
    form = {**fresh, "optimizer": "no_such_optimizer", "seed": 7.0}
    path.write_text(json.dumps({"version": 1, "rev": 3, "form": form, "preset_snapshot": None,
                                "prodigyplus_held": {}}), encoding="utf-8")
    body = make(path).get()
    assert body["values"]["optimizer"] == fresh["optimizer"] and not body["fields"]["optimizer"]["yours"]
    assert body["fields"]["seed"]["yours"]


# ---------------------------------------------------------------- 9. a whole datasets list, decided once

class Listened:
    def __init__(self):
        self.c = rules.DatasetsControl()
        self.heard = []
        self.c.user_listeners.append(lambda prev, now: self.heard.append(sorted(now)))


def test_9_a_list_changed_in_several_rows_is_decided_on_the_final_list(tmp_path):
    anna, bob, carl = (str(tmp_path / n) for n in ("anna", "bob", "carl"))
    d = make()
    ch(d, {"datasets": [{"path": anna}]})
    ch(d, {"reg_dir": "reg/women", "face_refs": f"{carl}/a.png"})
    out = ch(d, {"datasets": [{"path": bob}, {"path": carl}]})
    assert out["values"]["reg_dir"] == "" and out["values"]["face_refs"] == f"{carl}/a.png"
    assert len(out["notices"]) == 1


def test_9_the_order_of_the_rows_does_not_matter(tmp_path):
    anna, bob = str(tmp_path / "anna"), str(tmp_path / "bob")
    heard = []
    for lists in ([[anna], [], [bob, anna]], [[anna], [], [anna, bob]]):
        x = Listened()
        for entries in lists:
            x.c.person_set([{"path": p} for p in entries])
        heard.append(x.heard)
    assert heard == [[], []]


def test_9_the_last_picks_are_the_whole_run_of_picks(tmp_path):
    """What a list is compared with is every folder picked since the list was last empty, as a person's unticking and
    ticking compare: anna, bob beside her, anna unticked, then [anna] in place of [bob] is no new training (anna was
    picked in this run); a folder never picked in the run is one."""
    anna, bob, carl = (str(tmp_path / n) for n in ("anna", "bob", "carl"))
    a, b = Listened(), Listened()
    for x in (a, b):
        x.c.person_set([{"path": anna}])
        x.c.person_set([{"path": anna}, {"path": bob}])
        x.c.person_set([{"path": bob}])
    a.c.person_set([{"path": anna}])  # (the whole list at once)
    b.c.user_tick(bob, False)  # (a person's clicks for the same change)
    b.c.user_tick(anna, True)
    assert a.heard == b.heard == []
    a.c.person_set([{"path": carl}])
    assert a.heard == [[carl]]


def test_9_a_tick_that_changes_nothing_is_no_new_training(tmp_path):
    x = Listened()
    anna, bob = str(tmp_path / "anna"), str(tmp_path / "bob")
    x.c.user_tick(anna, True)
    x.c.user_tick(anna, False)
    x.c.user_tick(bob, True)
    assert x.heard == [[bob]]
    x.c.user_tick(bob, True)  # (already ticked)
    assert len(x.heard) == 1


def test_9_one_row_at_a_time_person_set_gives_what_user_tick_gives():
    """The golden's scenarios with ticks, each tick replayed both ways: the same new trainings, heard the same."""
    import record_model_rules as rec

    scenarios = [steps for _name, steps in rec.SCENARIOS if any(a[0] == "tick" for a in steps)]
    assert scenarios
    for steps in scenarios:
        a, b = Listened(), Listened()
        for action in steps:
            if action[0] != "tick":
                continue
            a.c.user_tick(action[1], bool(action[2]))
            want = [r for r in b.c.value if b.c.key(r["path"]) != b.c.key(action[1])]
            if action[2]:
                want.append({"path": action[1]})
            b.c.person_set(want)
            assert a.heard == b.heard, steps


# ---------------------------------------------------------------- 10. the pick history is part of the draft

def test_10_untick_everything_restart_tick_another_is_a_new_training(tmp_path):
    path = tmp_path / ".webui_draft.json"
    anna, bob = str(tmp_path / "anna"), str(tmp_path / "bob")
    d = make(path)
    ch(d, {"datasets": [{"path": anna}]})
    ch(d, {"reg_dir": "reg/women"})
    ch(d, {"datasets": []})
    again = make(path)
    out = ch(again, {"datasets": [{"path": bob}]})
    assert out["values"]["reg_dir"] == "" and len(out["notices"]) == 1


def test_10_a_saved_history_that_is_not_the_restored_ticks_is_dropped(tmp_path):
    """A file whose history says a folder is ticked that the restored list does not hold: the ticks stand, the
    history is dropped, and the next pick is a first pick (no new training, the subject settings stay)."""
    path = tmp_path / ".webui_draft.json"
    anna, bob = str(tmp_path / "anna"), str(tmp_path / "bob")
    ch(make(path), {"reg_dir": "reg/women"})
    data = json.loads(path.read_text(encoding="utf-8"))
    key = rules.DatasetsControl.key
    data["kept"]["picks"] = {"now": [key(anna)], "run": [key(anna)], "gap_anchor": []}  # (but no row is ticked)
    path.write_text(json.dumps(data), encoding="utf-8")
    again = make(path)
    assert (again.id, again.rev) == (data["id"], data["rev"])
    out = ch(again, {"datasets": [{"path": bob}]})
    assert out["values"]["reg_dir"] == "reg/women" and out["notices"] == []


def test_10_a_version_2_file_without_the_history_loads(tmp_path):
    path, data = saved_v2(tmp_path)
    data["kept"].pop("picks", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    d = make(path)
    assert (d.id, d.rev) == (data["id"], data["rev"])

