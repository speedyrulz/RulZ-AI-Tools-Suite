"""The settings draft and rules.VISIBLE (stage 2a): fields[key].visible, a hidden key skipped in a PATCH (set and
reset), the second try of a key greyed out or hidden when its turn comes, what the datasets picker shows, and a whole
replacement skipping nothing. The table itself is checked against the real page by tests/test_visibility_live.py."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import webui  # noqa: E402
from rulztrainer import capabilities  # noqa: E402
from rulztrainer.app import draft, rules  # noqa: E402
from rulztrainer.config import MODEL_PRESETS, TrainConfig  # noqa: E402


def make(path=None, **kwargs) -> draft.Draft:
    return draft.Draft(lambda **kw: webui.headless_form(**kw), path, log=lambda line: None, **kwargs)


def ch(d: draft.Draft, changes: dict | None = None, reset: list | None = None) -> dict:
    status, out = d.patch({"id": d.id, "rev": d.rev, "set": changes or {}, "reset": reset or []})
    assert status == 200, out
    return out


def position(key: str) -> int:
    return draft.spec_order().index(key)


# ---------------------------------------------------------------- fields[key].visible

def test_every_field_says_whether_the_page_shows_it():
    d = make()
    body = d.get()
    assert all(body["fields"][k]["visible"] == rules.form_visible(d.form, k) for k in d.keys())
    assert body["fields"]["device"]["visible"] and not body["fields"]["devices"]["visible"]
    assert body["fields"]["seed"]["visible"]  # (no entry: always shown)
    out = ch(d, {"multi_gpu": "data_parallel"})
    assert out["fields"]["devices"]["visible"] and not out["fields"]["device"]["visible"]


def test_the_visible_function_reads_the_paths_family_and_the_effective_one_for_the_source():
    values = {"model_preset": rules.CUSTOM, "model_path": "me/Wan2.2-TI2V-5B-finetune", "model_source": rules.HF_SOURCE}
    assert rules.visibility_family(values) == "wan22_5b"
    assert rules.visible("train_frames", values) and not rules.visible("zimage_variant", values)
    assert rules.visible("model_source", values, "wan22_5b") and not rules.visible("model_source", values, "ltx25")
    assert rules.visible("seed", {})  # (a key without an entry)


def test_the_number_atoms_read_an_emptied_box_as_the_page_does():
    base = {"race_follow": False, "race_drop_lowest": True}
    assert not rules.visible("race_drop_drift_probes", {**base, "race_drop_drift": None})  # (empty: 0)
    assert rules.visible("race_drop_drift_probes", {**base, "race_drop_drift": 0.5})
    margin = TrainConfig.__dataclass_fields__["race_drop_margin"].default
    shown = rules.visible("race_max_close_rounds", {**base, "race_paired": False, "race_drop_margin": None})
    assert shown == (margin > 0)  # (empty: the config's default)
    assert not rules.visible("race_max_close_rounds", {**base, "race_paired": False, "race_drop_margin": 0})


# ---------------------------------------------------------------- a hidden key in a PATCH

def test_a_hidden_set_is_skipped_and_keeps_whose_value_it_was():
    d = make()
    before = d.get()
    out = ch(d, {"element_boost_weight": 3.0, "seed": 7})
    assert out["skipped"] == [{"key": "element_boost_weight", "reason": "hidden"}]
    assert out["values"]["element_boost_weight"] == before["values"]["element_boost_weight"]
    assert not out["fields"]["element_boost_weight"]["yours"] and out["fields"]["seed"]["yours"]


def test_a_key_an_earlier_key_shows_is_taken_and_one_it_hides_is_skipped():
    d = make()
    assert position("element_boost") < position("element_boost_weight")
    out = ch(d, {"element_boost": True, "element_boost_weight": 3.0})
    assert out["skipped"] == [] and out["values"]["element_boost_weight"] == 3.0
    out = ch(d, {"element_boost": False, "element_boost_weight": 4.0})
    assert out["skipped"] == [{"key": "element_boost_weight", "reason": "hidden"}]
    assert out["values"]["element_boost_weight"] == 3.0 and out["fields"]["element_boost_weight"]["yours"]


def test_a_value_the_control_refuses_keeps_its_own_reason_before_hidden():
    d = make()
    out = ch(d, {"element_boost_weight": "many"})
    assert out["skipped"] == [{"key": "element_boost_weight", "reason": "not a number"}]


def test_a_hidden_reset_is_skipped():
    d = make()
    ch(d, {"element_boost": True, "element_boost_weight": 3.0})
    out = ch(d, {"element_boost": False})
    out = ch(d, reset=["element_boost_weight"])
    assert out["skipped"] == [{"key": "element_boost_weight", "reason": "hidden"}]
    assert out["values"]["element_boost_weight"] == 3.0 and out["fields"]["element_boost_weight"]["yours"]


def test_the_source_radio_of_a_model_that_reads_hugging_face_only():
    """The radio is hidden for such a model: single files keep their own reason (the value's check comes first), the
    Hugging Face choice it already holds is skipped as hidden, and neither makes the value the owner's."""
    d = make()
    hf_only = next(p for p in MODEL_PRESETS if rules.preset_arch(p) in rules.HF_ONLY_ARCHS)
    out = ch(d, {"model_preset": hf_only})
    assert out["values"]["model_source"] == rules.HF_SOURCE and not out["fields"]["model_source"]["visible"]
    out = ch(d, {"model_source": rules.FILE_SOURCE})
    assert out["skipped"] == [{"key": "model_source", "reason": "hidden for this model: it reads Hugging Face only"}]
    out = ch(d, {"model_source": rules.HF_SOURCE})
    assert out["skipped"] == [{"key": "model_source", "reason": "hidden"}]
    assert not out["fields"]["model_source"]["yours"]


def test_the_entries_follow_a_loaded_model_type():
    """As on the classic page since stage 2b B2: a loaded model type in force is the family every entry reads (the
    source radio and the family entries alike); the path's family is what visibility_family gives without it."""
    d = make()
    d.replace(config=TrainConfig(model_path="me/my-finetune", model_arch="ltx25"), source="file", name="a.yaml")
    body = d.get()
    assert d.form.rules.effective_family() == "ltx25" and rules.visibility_family(body["values"]) != "ltx25"
    assert rules.visibility_family(body["values"], "ltx25") == "ltx25"
    assert not body["fields"]["model_source"]["visible"]
    assert body["fields"]["audio_loss_weight"]["visible"]  # (LTX only: the loaded type's)
    assert body["config"]["model_arch"] == "ltx25"  # (the path names no family: the type is written)


def test_fields_visible_follows_the_rule_the_draft_is_given():
    d = make()
    d.hidden = lambda key: key == "seed"  # (a stand-in rule in the table's place)
    body = d.get()
    assert not body["fields"]["seed"]["visible"] and body["fields"]["job_name"]["visible"]


def test_a_whole_replacement_skips_nothing():
    d = make()
    d.replace(config=TrainConfig(element_boost=False, element_boost_weight=3.0), source="file", name="a.yaml")
    body = d.get()
    assert body["values"]["element_boost_weight"] == 3.0 and not body["fields"]["element_boost_weight"]["visible"]


# ---------------------------------------------------------------- the second try (the order's inversions)

def test_a_key_the_order_puts_before_the_one_that_shows_it_is_taken_on_the_second_try():
    """Each table entry that reads a key the PATCH order applies after it: put aside, tried again after the others."""
    d = make()
    assert position("automagic_lr_reset_to") < position("automagic_lr_reset")
    out = ch(d, {"optimizer": "automagic4", "automagic_lr_reset": True, "automagic_lr_reset_to": 0.5})
    assert out["skipped"] == [] and out["values"]["automagic_lr_reset_to"] == 0.5
    assert out["fields"]["automagic_lr_reset_to"]["yours"]

    d = make()
    ch(d, {"race_drop_lowest": False})
    assert position("race_warmup_probes") < position("race_drop_drift")
    out = ch(d, {"race_drop_drift": 1.0, "race_warmup_probes": 3})
    assert out["skipped"] == [] and out["values"]["race_warmup_probes"] == 3.0

    d = make()
    assert position("sample_reference_images") < position("sample_model_path")
    out = ch(d, {"model_preset": "MiniMax-H3-FL2VA", "sample_model_path": "me/h3#ref2va",
                 "sample_reference_images": "C:/refs/a.png"})
    assert out["skipped"] == [] and out["values"]["sample_reference_images"] == "C:/refs/a.png"


def test_the_second_try_skips_with_the_reason_the_key_has_then():
    d = make()
    out = ch(d, {"automagic_lr_reset_to": 0.5, "seed": 7})  # (automagic off: still hidden on the second try)
    assert out["skipped"] == [{"key": "automagic_lr_reset_to", "reason": "hidden"}]
    # the reason is the second try's, not the first's: greyed out at its turn, enabled by a later key, hidden then
    d = make()
    a, b = "seed", "flip_augment"
    assert position(a) < position(b)
    d.form.w[a].disable()
    d.form.w[b].on_value_change(lambda e: d.form.w[a].enable())
    d.hidden = lambda key: key == a  # (a stand-in rule)
    out = ch(d, {a: 5, b: True})
    assert out["skipped"] == [{"key": a, "reason": "hidden"}] and out["values"][b] is True
    assert not out["fields"][a]["yours"]


def test_keys_put_aside_come_last_in_skipped_and_a_refused_value_is_not_tried_again():
    d = make()
    assert d._order({"seed": None, "model_path": None}) == ["model_path", "seed"]  # (its turn comes before seed's)
    out = ch(d, {"model_path": "me/x", "seed": "many"})  # (the path field shows with Custom only)
    assert out["skipped"] == [{"key": "seed", "reason": "not a number"}, {"key": "model_path", "reason": "hidden"}]
    out = ch(d, {"optimizer": "automagic4", "automagic_lr_reset_to": "x"})  # (hidden too, but the value's check first)
    assert out["skipped"] == [{"key": "automagic_lr_reset_to", "reason": "not a number"}]


def test_greyed_out_comes_before_hidden():
    d = make()
    a = "seed"
    ch(d, {a: 5})
    d.form.w[a].disable()
    d.hidden = lambda key: key == a  # (a stand-in rule: greyed out and hidden at once)
    assert ch(d, {a: 6})["skipped"] == [{"key": a, "reason": "greyed out"}]
    out = ch(d, reset=[a])
    assert out["skipped"] == [{"key": a, "reason": "greyed out"}]
    assert out["values"][a] == 5.0 and out["fields"][a]["yours"]


def test_a_greyed_out_key_gets_the_second_try_too():
    d = make()
    a, b = "seed", "flip_augment"
    assert position(a) < position(b)
    d.form.w[a].disable()
    d.form.w[b].on_value_change(lambda e: d.form.w[a].enable())  # (a later key that enables an earlier one)
    out = ch(d, {a: 5, b: True})
    assert out["skipped"] == [] and out["values"][a] == 5.0
    d.form.w[a].disable()
    out = ch(d, {a: 6})
    assert out["skipped"] == [{"key": a, "reason": "greyed out"}] and out["values"][a] == 5.0


def test_a_reset_gets_the_second_try():
    d = make()
    a, b = "seed", "flip_augment"
    ch(d, {a: 5, b: True})
    d.hidden = lambda key: key == a and bool(d.form.w[b].value)  # (a stand-in rule: b on hides a)
    out = ch(d, reset=[a, b])
    assert out["skipped"] == [] and out["values"][b] is False
    assert out["values"][a] == d.app_values([a])[a]
    ch(d, {b: True})
    out = ch(d, reset=[a])
    assert out["skipped"] == [{"key": a, "reason": "hidden"}]


def test_a_greyed_out_reset_gets_the_second_try():
    d = make()
    a, b = "seed", "flip_augment"
    ch(d, {a: 5, b: True})
    d.form.w[a].disable()
    d.form.w[b].on_value_change(lambda e: d.form.w[a].enable())  # (the reset of b enables a)
    out = ch(d, reset=[a, b])
    assert out["skipped"] == [] and out["values"][b] is False
    assert out["values"][a] == d.app_values([a])[a] and not out["fields"][a]["yours"]


# ---------------------------------------------------------------- the datasets picker's own fields

def test_the_datasets_field_says_which_row_fields_the_page_shows():
    d = make()
    shows = d.get()["fields"]["datasets"]["shows"]
    family = d.form.rules.effective_family()
    assert shows == {"edit": capabilities.edit_training(family), "probe": False}
    edit = next(p for p in MODEL_PRESETS if capabilities.edit_training(rules.preset_arch(p)))
    plain = next(p for p in MODEL_PRESETS if not capabilities.edit_training(rules.preset_arch(p)))
    assert ch(d, {"model_preset": edit})["fields"]["datasets"]["shows"]["edit"] is True
    assert ch(d, {"model_preset": plain})["fields"]["datasets"]["shows"]["edit"] is False
    assert ch(d, {"isolation": True})["fields"]["datasets"]["shows"]["probe"] is True
    assert ch(d, {"isolation": False})["fields"]["datasets"]["shows"]["probe"] is False
    d.replace(config=TrainConfig(isolation=True), source="file", name="a.yaml")  # (a load: the page's handler too)
    assert d.get()["fields"]["datasets"]["shows"]["probe"] is True


def test_the_probe_prompts_follow_isolation_through_a_restart_and_an_undo(tmp_path):
    path = tmp_path / "d.json"
    d = make(path)
    ch(d, {"isolation": True})
    again = make(path)  # (a restart: the saved draft restored into a new form)
    assert again.get()["values"]["isolation"] is True
    assert again.get()["fields"]["datasets"]["shows"]["probe"] is True
    again.replace(config=TrainConfig(isolation=False), source="file", name="a.yaml")
    assert again.get()["fields"]["datasets"]["shows"]["probe"] is False
    assert again.undo() is not None  # (the state before the replacement, isolation on)
    body = again.get()
    assert body["values"]["isolation"] is True and body["fields"]["datasets"]["shows"]["probe"] is True
