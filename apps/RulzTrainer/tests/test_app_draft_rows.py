"""Stage 2c: the draft takes the race rows (race_configs) and the Merge LoRAs rows (merge_loras) over PATCH
(docs/new-ui-contract.md, "Phase 3, release 2", "Every control is taken").

The rows are parsed rows over GET and PATCH alike, set through the row editor's setter as a Load sets them. A PATCH of
them is refused only when the editor could not hold them (not a list of objects, a text a text box cannot take, rows
whose read-back raises); anything else is taken and, where the editor gives back something else, reported
`overridden`. They are judged in the served form (a PATCH of GET's own value is a no-op), and the engine's family
support runs after them as at a Load (off Wan 2.2 A14B a merge row's expert goes to "both"; on it the race rows go
back to [])."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402
from rulztrainer.app import draft  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

A14B = "Wan 2.2 T2V-A14B"
OTHER = "Krea-2-Raw"
LORA = "C:/loras/a.safetensors"
NUL_TEXT = "holds a control character a text box cannot take"


def factory(**kw):
    return webui.headless_form(**kw)


def new(tmp_path, config: dict | None = None) -> draft.Draft:
    d = draft.Draft(factory, tmp_path / "draft.json")
    if config is not None:
        d.replace(config=TrainConfig(**config), source="file", name="a.yaml")
    return d


def restart(tmp_path) -> draft.Draft:
    """A new server process on the same draft file."""
    return draft.Draft(factory, tmp_path / "draft.json")


def patch(d: draft.Draft, changes: dict) -> dict:
    status, out = d.patch({"id": d.id, "rev": d.rev, "set": changes})
    assert status == 200, out
    return out


def merge_row(**kw) -> dict:
    return {"path": LORA, "strength": 1.0, "expert": "both", **kw}


# ---------------------------------------------------------------- taken


def test_both_row_keys_are_taken_as_parsed_rows(tmp_path):
    d = new(tmp_path)
    rows = [{"name": "a", "learning_rate": 0.0002, "lora_targets": ["q", "k"]}, {"name": "b", "seed": 2}]
    merge = [merge_row(strength=0.5)]
    out = patch(d, {"race_configs": rows, "merge_loras": merge, "seed": 7})
    assert out["skipped"] == [] and out["overridden"] == [] and out["rev"] == 1
    assert out["values"]["race_configs"] == rows and out["values"]["merge_loras"] == merge
    assert out["fields"]["race_configs"]["yours"] and out["fields"]["merge_loras"]["yours"]
    assert out["config"]["race_configs"] == rows and out["config"]["merge_loras"] == merge
    # the rows' checks, the classic editor's texts under each row
    assert out["fields"]["race_configs"]["checks"] == ["Changes learning_rate, lora_targets", "Changes seed"]
    assert out["fields"]["merge_loras"]["shows"] == {"expert": False}
    # kept over a restart, as served
    again = restart(tmp_path).get()
    assert again["values"]["race_configs"] == rows and again["values"]["merge_loras"] == merge


def test_the_row_checks_are_reported_not_refused(tmp_path):
    d = new(tmp_path)
    out = patch(d, {"race_configs": [{"name": "a", "steps": 500, "seed": 2}, {"name": "b"}]})
    assert out["skipped"] == [] and out["overridden"] == []
    assert out["fields"]["race_configs"]["checks"] == [
        "A race shares these, so a configuration cannot change them: steps", "The page's own settings"]


def test_a_tab_or_a_newline_is_taken_as_in_a_plain_text_box(tmp_path):
    d = new(tmp_path)
    out = patch(d, {"race_configs": [{"name": "a\tb", "optimizer": "x\ny"}],
                    "merge_loras": [merge_row(path="C:/l/a\tb.safetensors")]})
    assert out["skipped"] == [] and out["overridden"] == []


# ---------------------------------------------------------------- refused (skipped with a reason; the rest applies)


@pytest.mark.parametrize("key, value, reason", [
    ("race_configs", "a=1", "not a list of rows (each an object)"),
    ("race_configs", [{"name": "a"}, 3], "not a list of rows (each an object)"),
    ("merge_loras", {"path": LORA}, "not a list of rows (each an object)"),
    ("race_configs", [{"name": "a", "a,b": 1}], "Cannot read this: 'a' is not setting=value"),
    ("race_configs", [{"name": "a\x00b"}], NUL_TEXT),
    ("race_configs", [{"name": "a", "optimizer": "x\x00y"}], NUL_TEXT),
    ("race_configs", [{"name": "a", "k\x00z": 1}], NUL_TEXT),
    ("race_configs", [{"name": "a", "lora_targets": ["q", "k\x00"]}], NUL_TEXT),
    ("merge_loras", [merge_row(path="C:/l/a\x00b.safetensors")], NUL_TEXT),
])
def test_rows_the_editor_could_not_hold_are_skipped_with_its_reason(tmp_path, key, value, reason):
    d = new(tmp_path)
    before = d.get()["values"][key]
    out = patch(d, {key: value, "seed": 7})
    assert out["skipped"] == [{"key": key, "reason": reason}]
    assert out["values"][key] == before and out["values"]["seed"] == 7
    assert not out["fields"][key]["yours"]
    assert d.control(key).value == before  # (the draft's editor was never left holding rows it cannot read)


# ---------------------------------------------------------------- taken as the editor takes them: overridden


@pytest.mark.parametrize("key, row, held", [
    ("merge_loras", merge_row(strength="x"), merge_row(strength=1.0)),
    ("merge_loras", merge_row(strength=None), merge_row(strength=1.0)),
    ("merge_loras", merge_row(path=3), merge_row(path="3")),
    ("merge_loras", merge_row(expert="zz"), merge_row(expert="both")),
    ("race_configs", {"name": "a", "x": None}, {"name": "a", "x": "None"}),
    ("race_configs", {"name": "a", "x": {"k": 1}}, {"name": "a", "x": "{'k': 1}"}),
    ("race_configs", {"name": "a", "x=y": 1}, {"name": "a", "x": "y=1"}),
    ("race_configs", {"name": "a", "optimizer": "true"}, {"name": "a", "optimizer": True}),
    ("race_configs", {"name": "", "seed": 1}, {"name": "c1", "seed": 1}),
])
def test_what_the_editor_gives_back_otherwise_is_overridden(tmp_path, key, row, held):
    d = new(tmp_path)
    out = patch(d, {key: [row]})
    assert out["skipped"] == [] and out["overridden"] == [key]
    assert out["values"][key] == [held]
    assert not out["fields"][key]["yours"]  # (rule 3: a set key that does not hold what was asked is the app's)


@pytest.mark.parametrize("key, row", [
    ("merge_loras", merge_row(strength=50.0)),
    ("merge_loras", merge_row(strength=-0.25)),
    ("merge_loras", merge_row(strength="inf")),
    ("merge_loras", merge_row(strength="nan")),
    ("race_configs", {"name": "a", "learning_rate": "inf"}),
    ("race_configs", {"name": "a", "learning_rate": "nan"}),
    ("race_configs", {"name": "a", "": 1}),
    ("race_configs", {"name": "a", "x y": 2}),
    ("race_configs", {"name": "a", "a.b": 3}),
    ("race_configs", {"name": "b c", "seed": 1}),
])
def test_odd_rows_the_editor_keeps_are_taken_as_sent(tmp_path, key, row):
    d = new(tmp_path)
    out = patch(d, {key: [row]})
    assert out["skipped"] == [] and out["overridden"] == [] and out["values"][key] == [row]
    assert out["fields"][key]["yours"]


def test_known_limit_a_race_rows_float_keeps_six_significant_digits(tmp_path):
    """Known limit (race.format_overrides writes a float with :g, the classic editor's row text): a long float and a
    whole number sent as a float come back rounded to 6 significant digits, reported overridden; a whole number of
    10 digits is kept."""
    d = new(tmp_path)
    out = patch(d, {"race_configs": [{"name": "a", "learning_rate": 3.1415927, "seed": 1234567.0}]})
    assert out["overridden"] == ["race_configs"]
    assert out["values"]["race_configs"] == [{"name": "a", "learning_rate": 3.14159, "seed": 1234570.0}]
    out = patch(d, {"race_configs": [{"name": "a", "seed": 1234567890}]})
    assert out["overridden"] == [] and out["values"]["race_configs"] == [{"name": "a", "seed": 1234567890}]


# ---------------------------------------------------------------- the invariant: GET's value PATCHed back is a no-op

LOADED = [
    ("race_configs", {"name": "a", "steps": 500}),
    ("race_configs", {"name": "b c", "seed": 1}),
    ("race_configs", {"name": "a", "": 1}),
    ("race_configs", {"name": "a", "x y": 2}),
    ("race_configs", {"name": "a", "a.b": 3}),
    ("race_configs", {"name": "a", "x=y": 1}),
    ("race_configs", {"name": "a", "x": None}),
    ("race_configs", {"name": "a", "x": {"k": 1}}),
    ("race_configs", {"name": "a", "optimizer": "true"}),
    ("race_configs", {"name": "a", "optimizer": "16"}),
    ("race_configs", {"name": "a", "learning_rate": 1.23456789e-4}),
    ("race_configs", {"name": "a", "learning_rate": math.inf}),
    ("race_configs", {"name": "a", "learning_rate": math.nan}),
    ("race_configs", {"name": "", "lora_targets": ["q", "k"], "seed": 1234567.0}),
    ("race_configs", {"name": "a\tb", "optimizer": "x\ny"}),
    # texts whose row text does not read back the same when the served value is set again (the editor's format and
    # parse round trip, found by a search over quotes, backslashes, "=", "," in values, spaces and empty texts): GET's
    # value PATCHed back is not set again, so it stays as served
    ("race_configs", {"name": "a", "optimizer": "''''"}),
    ("race_configs", {"name": "a", "optimizer": '""""'}),
    ("race_configs", {"name": "a", "lora_targets": ["''"]}),
    ("race_configs", {"name": "a", "lora_targets": ["''''"]}),
    ("race_configs", {"name": "a", "lora_targets": ['""']}),
    ("race_configs", {"name": "a", "lora_targets": ['""""']}),
    ("race_configs", {"name": "a", "lora_targets": ["''''", "q"]}),
    ("race_configs", {"name": "a", "lora_targets": ['""""', "q"]}),
    ("race_configs", {"name": "a", "lora_targets": ['"', "q"]}),
    ("race_configs", {"name": "a", "lora_targets": ['a"b', "q"]}),
    ("race_configs", {"name": "a", "lora_targets": ["\"a'b\"", "q"]}),
    ("race_configs", {"name": "a", "lora_targets": ["'a\"b'", "q"]}),
    ("merge_loras", merge_row(strength=50)),
    ("merge_loras", merge_row(strength="x")),
    ("merge_loras", merge_row(strength=None)),
    ("merge_loras", merge_row(strength=math.inf)),
    ("merge_loras", merge_row(strength=math.nan)),
    ("merge_loras", merge_row(path="")),
    ("merge_loras", merge_row(path=3)),
    ("merge_loras", merge_row(expert="zz")),
    ("merge_loras", merge_row(expert="high")),
    ("merge_loras", merge_row(path="C:/l/a\tb.safetensors")),
]


def no_op(d: draft.Draft, key: str) -> None:
    """GET's value PATCHed back: not skipped, not overridden, the value and the config unchanged; whose it is and the
    rev by contract rule 2 (a `set` makes it the owner's: the rev moves only when it was the app's)."""
    before = d.get()
    out = patch(d, {key: before["values"][key]})
    assert out["skipped"] == [] and out["overridden"] == [], (out["skipped"], out["overridden"])
    assert out["values"][key] == before["values"][key]
    assert out["fields"][key]["yours"]
    was_yours = before["fields"][key]["yours"]
    assert out["rev"] == before["rev"] + (0 if was_yours else 1)
    assert out["config"] == before["config"]


@pytest.mark.parametrize("key, row", LOADED, ids=[f"{k}-{i}" for i, (k, _r) in enumerate(LOADED)])
def test_a_loaded_value_patched_back_unchanged_is_a_no_op(tmp_path, key, row):
    d = new(tmp_path, {key: [row]})
    assert d.get()["fields"][key]["yours"]  # (a Load makes it the owner's: the PATCH moves nothing)
    rev = d.rev
    no_op(d, key)
    assert d.rev == rev
    no_op(restart(tmp_path), key)  # and after a restart from the draft file
    (tmp_path / "fresh").mkdir()
    fresh = new(tmp_path / "fresh")  # the same rows PATCHed into a fresh draft (overridden where the editor keeps
    first = patch(fresh, {key: [row]})  # them otherwise), then GET's value PATCHed back
    assert first["skipped"] == [] and first["values"][key] != [], (first["skipped"], first["values"][key])
    no_op(fresh, key)


def test_a_served_value_whose_row_text_does_not_read_back_the_same_is_kept_when_patched_back(tmp_path):
    """Codex's case: four apostrophes are served as two; PATCHed back, the rows are not set again (they would read
    back as ""), so the value stays "''" and the rev moves by rule 2 only (here: the value was the app's, made the
    owner's by the PATCH)."""
    d = new(tmp_path)
    out = patch(d, {"race_configs": [{"name": "a", "optimizer": "''''"}]})
    assert out["overridden"] == ["race_configs"] and not out["fields"]["race_configs"]["yours"]
    served = out["values"]["race_configs"]
    assert served == [{"name": "a", "optimizer": "''"}]
    back = patch(d, {"race_configs": served})
    assert back["values"]["race_configs"] == served and back["overridden"] == [] and back["skipped"] == []
    assert back["fields"]["race_configs"]["yours"] and back["rev"] == out["rev"] + 1
    again = patch(d, {"race_configs": served})  # (the owner's now: nothing moves)
    assert again["values"]["race_configs"] == served and again["rev"] == back["rev"]
    # a changed value still goes through the editor
    changed = patch(d, {"race_configs": [{"name": "a", "optimizer": "''"}, {"name": "b"}]})
    assert changed["values"]["race_configs"] == [{"name": "a", "optimizer": ""}, {"name": "b"}]
    assert changed["overridden"] == ["race_configs"]


def test_known_exception_a_loaded_row_that_cannot_be_read_is_repaired_by_a_patch_of_the_served_value(tmp_path):
    """The comma key: after the Load the editor cannot be read (config null, the issue "A setting is invalid", GET
    serves []); a PATCH of [] is taken and removes the row."""
    d = new(tmp_path, {"race_configs": [{"name": "a", "a,b": 1}]})
    body = d.get()
    assert body["values"]["race_configs"] == [] and body["config"] is None
    assert any(i["message"].startswith("A setting is invalid") for i in body["issues"])
    out = patch(d, {"race_configs": []})
    assert out["skipped"] == [] and out["overridden"] == [] and out["config"]["race_configs"] == []
    assert not any(i["message"].startswith("A setting is invalid") for i in d.get()["issues"])


@pytest.mark.parametrize("key, value", [
    ("race_configs", [{"name": "a\x00b"}]), ("race_configs", [{"name": "a", "optimizer": "x\x00y"}]),
    ("race_configs", [{"name": "a", "k\x00z": 1}]), ("merge_loras", [merge_row(path="C:/l/a\x00b.safetensors")]),
    ("trigger_word", "a\x00b"), ("job_name", "a\x00b"), ("output_dir", "C:/o/a\x00b"),
])
def test_known_exception_a_loaded_control_character_is_refused_back_like_a_plain_text_key(tmp_path, key, value):
    """A Load can bring in a text a text box cannot take (a NUL): the draft serves it, and a PATCH of it back is
    skipped with the reason, for a row editor's texts as for a plain text key; the value stays."""
    d = new(tmp_path, {key: value})
    served = d.get()["values"][key]
    assert served == value
    out = patch(d, {key: served})
    assert out["skipped"] == [{"key": key, "reason": NUL_TEXT}] and out["values"][key] == value


# ---------------------------------------------------------------- the model and the rows (Wan 2.2 A14B)


@pytest.mark.parametrize("model_first", [True, False])
def test_the_model_and_the_merge_rows_in_one_patch_apply_the_model_first(tmp_path, model_first):
    d = new(tmp_path)
    rows = [merge_row(expert="high")]
    changes = {"model_preset": A14B, "merge_loras": rows} if model_first else {"merge_loras": rows,
                                                                                "model_preset": A14B}
    out = patch(d, changes)
    assert out["skipped"] == [] and out["overridden"] == [] and out["values"]["merge_loras"] == rows
    assert out["fields"]["merge_loras"]["shows"] == {"expert": True} and out["fields"]["merge_loras"]["yours"]
    assert restart(tmp_path).get()["values"]["merge_loras"] == rows


def test_an_expert_off_a14b_goes_to_both_for_good(tmp_path):
    d = new(tmp_path)
    out = patch(d, {"merge_loras": [merge_row(expert="high")]})
    assert out["overridden"] == ["merge_loras"] and out["values"]["merge_loras"] == [merge_row()]
    assert out["fields"]["merge_loras"]["shows"] == {"expert": False}
    assert all(r["expert"] == "both" for r in d.control("merge_loras").rows)  # (nothing hidden left in the editor)
    after = patch(d, {"model_preset": A14B})
    assert after["values"]["merge_loras"] == [merge_row()] and after["fields"]["merge_loras"]["shows"] == {
        "expert": True}
    again = restart(tmp_path).get()
    assert again["values"]["merge_loras"] == after["values"]["merge_loras"]


def test_a_family_change_that_puts_the_experts_to_both_does_not_change_whose_rows_they_are(tmp_path):
    d = new(tmp_path)
    patch(d, {"model_preset": A14B})
    out = patch(d, {"merge_loras": [merge_row(expert="low")]})
    assert out["overridden"] == [] and out["fields"]["merge_loras"]["yours"]
    away = patch(d, {"model_preset": OTHER})
    assert away["values"]["merge_loras"] == [merge_row()] and away["fields"]["merge_loras"]["yours"]
    back = patch(d, {"model_preset": A14B})  # (as on the classic page: "both" for good)
    assert back["values"]["merge_loras"] == [merge_row()] and back["fields"]["merge_loras"]["yours"]
    assert restart(tmp_path).get()["values"]["merge_loras"] == [merge_row()]


def test_the_single_file_box_label_follows_the_model_as_on_the_page(tmp_path):
    """fields[key]["label"] only where the label differs from the schema's (the fresh page's): the single-file box on
    Wan 2.2 A14B (webui.transformer_file_label, the page's own function, is rules.transformer_file_label)."""
    assert webui.transformer_file_label is draft.rules.transformer_file_label
    d = new(tmp_path)
    assert "label" not in d.get()["fields"]["transformer_file"]
    on = patch(d, {"model_preset": A14B})
    assert on["fields"]["transformer_file"]["label"] == "High-noise expert file (optional)"
    # (the run_as keys are the draft's own, not the form's: they always carry their label)
    assert all("label" not in f for k, f in on["fields"].items()
               if k != "transformer_file" and k not in draft.RUN_AS_KEYS)
    assert "label" not in patch(d, {"model_preset": OTHER})["fields"]["transformer_file"]


def test_race_rows_on_a14b_go_back_to_empty_and_a_patch_of_empty_makes_them_the_owners_by_rule_2(tmp_path):
    """The switch to A14B wipes the race rows (the capability's [] and its note), and rows PATCHed there go back to
    [] as at a Load (reported overridden). A PATCH of [] there is taken as for any key (not skipped, not overridden):
    contract rule 2, a `set` makes the key the owner's, so the rev moves once (the value was the app's), and a second
    PATCH of [] moves nothing. A restart gives the same; the family switched away afterwards still holds []."""
    d = new(tmp_path)
    patch(d, {"race_configs": [{"name": "a", "seed": 1}]})
    on = patch(d, {"model_preset": A14B})
    assert on["values"]["race_configs"] == [] and not on["fields"]["race_configs"]["yours"]
    note = on["fields"]["race_configs"]["note"]
    assert note.startswith("Not available for Wan 2.2 T2V-A14B")
    out = patch(d, {"race_configs": [{"name": "c1", "seed": 9}]})
    assert out["skipped"] == [] and out["overridden"] == ["race_configs"] and out["values"]["race_configs"] == []
    assert out["fields"]["race_configs"]["note"] == note and not out["fields"]["race_configs"]["yours"]
    assert out["fields"]["race_configs"]["enabled"] and not out["fields"]["race"]["enabled"]
    rev = out["rev"]
    empty = patch(d, {"race_configs": []})
    assert empty["skipped"] == [] and empty["overridden"] == [] and empty["values"]["race_configs"] == []
    assert empty["fields"]["race_configs"]["yours"] and empty["rev"] == rev + 1
    again = patch(d, {"race_configs": []})  # (the owner's now: a no-op)
    assert again["overridden"] == [] and again["rev"] == empty["rev"]
    assert restart(tmp_path).get()["values"]["race_configs"] == []
    away = patch(d, {"model_preset": OTHER})
    assert away["values"]["race_configs"] == [] and "note" not in away["fields"]["race_configs"]


UNREADABLE = [{"name": "a", "a,b": 1}]  # (a setting name holding ",": the row's text cannot be read back)


def test_an_unreadable_race_row_is_wiped_by_the_switch_to_a14b_like_a_readable_one(tmp_path):
    """Sonnet's case: an unreadable race row loaded, the model switched to A14B, then a PATCH of the merge rows (which
    runs the family support again): 200, the race rows [] with A14B's note, the config readable again."""
    d = new(tmp_path, {"race_configs": UNREADABLE})
    assert d.get()["config"] is None
    on = patch(d, {"model_preset": A14B})
    assert on["values"]["race_configs"] == [] and on["config"]["race_configs"] == []
    assert on["fields"]["race_configs"]["note"].startswith("Not available for Wan 2.2 T2V-A14B")
    out = patch(d, {"merge_loras": [merge_row(expert="high")]})
    assert out["skipped"] == [] and out["overridden"] == [] and out["values"]["race_configs"] == []
    assert out["values"]["merge_loras"] == [merge_row(expert="high")]


def test_a_load_on_a14b_wipes_an_unreadable_race_row(tmp_path):
    d = new(tmp_path, {"model_path": "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "race_configs": UNREADABLE})
    body = d.get()
    assert body["values"]["model_preset"] == A14B
    assert body["values"]["race_configs"] == [] and body["config"]["race_configs"] == []
    out = patch(d, {"merge_loras": [merge_row(expert="low")]})
    assert out["values"]["race_configs"] == [] and out["values"]["merge_loras"] == [merge_row(expert="low")]
