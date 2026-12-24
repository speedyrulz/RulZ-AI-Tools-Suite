"""Repeated rows in the WebUI (0.14.0): the two switches on the Data page, what Check data says about copies and chats,
the inspector's wording for a session whose first part was left out, and the two settings in Compare runs.

The page gets real inspections (rulzllm.datainspect with the tiny tokenizer) through a stand-in for the data check.
CPU, no browser."""
import json

import pytest
import yaml

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402

from conftest import make_re_sample, write_jsonl  # noqa: E402
from rulzllm import config as rcfg  # noqa: E402
from rulzllm import datainspect  # noqa: E402
from rulzllm.webui import compare_runs, data_page, inspect_view, presets, runconfig  # noqa: E402
from test_webui_inspect import check, one, open_sample, texts, use  # noqa: E402
from test_webui_pages import env, simulate  # noqa: E402, F401

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def chat(n, question, chat_id=None, **meta):
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": f"Answer {n}."}],
            "meta": {"chat": chat_id or f"c{n}", "id": f"{chat_id or f'c{n}'}:{n}", **meta}}


def inspected(root, tokenizer, sources, **data):
    cfg = rcfg.from_dict({"output_dir": "x", "model": {"path": "m"}, "train": {"tokens_per_step": 3000},
                          "data": {"sources": [{"path": str(p)} for p in sources], "detect": "all", **data}})
    index = datainspect.inspect(cfg, tokenizer, root / "inspection")
    (root / "report.json").write_text(json.dumps(index["report"]), encoding="utf-8")
    return root, datainspect.load_index(root / "inspection")


@pytest.fixture(scope="module")
def made_copies(tmp_path_factory, tiny_tokenizer):
    """Two files: the second repeats two rows of the first under another chat, and one chat went on."""
    root = tmp_path_factory.mktemp("made_copies")
    first = [chat(i, f"Question {i}?") for i in range(6)]
    a = write_jsonl(root / "chats.jsonl", first)
    edited = chat(2, "Question 2, asked again?")  # the id of an earlier row, other content
    b = write_jsonl(root / "newer.jsonl", [chat(0, "Question 0?", "d0", title="x"), chat(1, "Question 1?", "d1"),
                                           edited])
    return inspected(root, tiny_tokenizer, [a, b], held_out={"every": 0})


@pytest.fixture(scope="module")
def made_drop_parts(tmp_path_factory, tiny_tokenizer):
    """A long session and a longer export of it, split into parts with copies left out: the longer one's first part
    repeats the first file's, its last parts do not."""
    root = tmp_path_factory.mktemp("made_drop_parts")
    a = write_jsonl(root / "old.jsonl", [make_re_sample("s1-parts-000", turns=30, filler=2)])
    b = write_jsonl(root / "new.jsonl", [make_re_sample("s1-parts-000", turns=40, filler=2)])
    return inspected(root, tiny_tokenizer, [a, b], held_out={"every": 0}, max_tokens=1500, long_sessions="parts",
                     duplicates="drop")


def report(rule="keep", held_out=None, **counts):
    return {"held_out": held_out or {}, "duplicates": {"rule": rule, "examples": {}, **counts}}


def lines(rep):
    return [line for _icon, line in data_page.duplicate_lines(rep)]


# ------------------------------------------------------------------------------------------------------------------
# The lines
# ------------------------------------------------------------------------------------------------------------------

def test_no_lines_for_a_report_that_does_not_say():
    for rep in (None, {}, {"total": {"read": 3}}, {"duplicates": None}):
        assert data_page.duplicate_lines(rep) == [] and data_page.duplicate_examples(rep) == []


def test_kept_copies_say_what_the_switch_would_remove():
    assert lines(report()) == ['No sample repeats an earlier one, so "Leave out exact copies" would remove nothing.']
    assert lines(report(samples=1, copies=1)) == [
        '1 row is an exact copy of an earlier row. It is trained or held out like any other. "Leave out exact copies" '
        "would remove 1 sample."]
    assert lines(report(samples=1204, copies=18, across_sources=5, same=1186)) == [
        "18 rows are exact copies of an earlier row, 5 of them from another data source. 1,186 samples are the same as "
        "an earlier one although their rows differ, for example a long chat cut to the same start. They are trained or "
        'held out like any other. "Leave out exact copies" would remove 1,204 samples.']
    assert lines(report(samples=1, same=1))[0].startswith("1 sample is the same as an earlier one although its row")


def test_left_out_copies_say_what_is_gone():
    assert lines(report("drop")) == [
        '"Leave out exact copies" is on. No sample repeats an earlier one, so nothing was left out.']
    assert lines(report("drop", samples=2, copies=2)) == [
        '2 rows are exact copies of an earlier row. "Leave out exact copies" is on: 2 samples were left out, and the '
        "first of each is used."]
    with_parts = {**report("drop", samples=1, copies=1), "total": {"parts": {"samples": 3}}}
    assert lines(with_parts)[0].endswith("1 sample was left out, and the first of each is used. Later turns of a long "
                                         "session that stand nowhere else are still used.")


def test_versions_and_chats_on_both_sides():
    got = data_page.duplicate_lines(report(versions=3, split_chats=4))
    assert [icon for icon, _ in got] == ["content_copy", "history", "warning"]
    assert got[1][1] == ("3 rows have the same ID as an earlier row but other content, for example a session that went "
                         "on after an earlier export. A row is never left out because of its ID.")
    assert got[2][1] == ("4 chats or sessions have rows both in training and held out, so the held-out loss looks "
                         'better than it is. "Keep chats together" fixes this.')
    alone = report(split_chats=1)
    alone["duplicates"]["all_linked"] = True
    assert "would hold nothing out: add other chats" in lines(alone)[1] and "fixes this" not in lines(alone)[1]
    together = lines(report(held_out={"by_chat": True}, split_chats=1))[1]
    assert together.startswith('"Keep chats together" is on, but 1 chat or session has rows both in training')
    assert together.endswith("The held-out loss looks better than it is.")


def test_a_split_that_holds_out_nothing_or_too_much_says_so():
    def got(train, held, **split):
        rep = report(held_out={"by_chat": True, "every": 8, **split})
        rep["total"] = {**(rep.get("total") or {}), "train": train, "held_out": held}
        return lines(rep)[1:]
    assert got(40, 0)[0].startswith("Nothing is held out: with ") and got(40, 5) == []
    assert got(40, 0, every=0) == [] == got(4, 9, by_chat=False)
    assert got(4, 9)[0].startswith("More is held out (9) than trained (4)")


def test_where_the_repeats_are():
    rep = {"sources": [{"file": "C:/d/june/train.jsonl"}, {"file": "C:/d/july/train.jsonl"}, {"file": "C:/d/all.json"},
                       {"file": "C:/d/notes"}],
           "duplicates": {"examples": {"copies": [[[0, 4], [1, 9]], [[3, "a.md"], [3, "b.md"]]],
                                       "same": [[[0, 1], [2, 2]]], "versions": [[[0, 4], [1, 10]]]}}}
    assert data_page.duplicate_examples(rep) == [
        "july/train.jsonl line 9 is a copy of june/train.jsonl line 4",
        "b.md is a copy of a.md",
        "all.json row 2 gives the same sample as june/train.jsonl line 1",
        "july/train.jsonl line 10 has the same ID as june/train.jsonl line 4 but other content"]


# ------------------------------------------------------------------------------------------------------------------
# The form
# ------------------------------------------------------------------------------------------------------------------

def filled(**over):
    form = runconfig.form_defaults("out")
    form.update(name="run", model_path="Qwen/Qwen3-8B", sources=[{"path": "train.jsonl", "kind": "re"}], **over)
    return form


def test_the_switches_are_off_and_written_only_when_on():
    form = filled()
    assert form["drop_duplicates"] is False and form["held_out_stable"] is False
    off = runconfig.to_raw(form, "x")["data"]
    assert "duplicates" not in off and off["held_out"] == {"every": 8, "ids": []}
    on = runconfig.to_raw(filled(drop_duplicates=True, held_out_stable=True), "x")["data"]
    assert on["duplicates"] == "drop" and on["held_out"]["stable"] is True
    again = runconfig.form_from_dict({**runconfig.to_raw(filled(drop_duplicates=True, held_out_stable=True), "x")})
    assert again["drop_duplicates"] is True and again["held_out_stable"] is True
    assert runconfig.problem_field("data.duplicates must be one of keep, drop") == "drop_duplicates"
    assert runconfig.problem_field("data.held_out.stable must be true or false") == "held_out_stable"
    saved = presets.clean(filled(drop_duplicates=True, held_out_stable=True))  # the saved form keeps them
    assert saved["drop_duplicates"] is True and saved["held_out_stable"] is True
    assert not {"drop_duplicates", "held_out_stable"} & set(presets.PRESET_KEYS)  # a preset holds no data settings


@pytest.mark.parametrize("key", ["drop_duplicates", "held_out_stable"])
def test_a_switch_turned_after_a_check_marks_it_as_old(key):
    checked = runconfig.to_raw(filled(), "x")
    assert not data_page.data_settings_changed(filled(), checked)
    assert data_page.data_settings_changed(filled(**{key: True}), checked)


# ------------------------------------------------------------------------------------------------------------------
# Compare runs
# ------------------------------------------------------------------------------------------------------------------

def test_compare_runs_names_the_settings_and_fills_in_what_old_configs_leave_out(tmp_path):
    configs = []
    for name, over in (("old", {}), ("new", {"drop_duplicates": True, "held_out_stable": True})):
        (tmp_path / name).mkdir()
        raw = runconfig.to_raw(filled(**over), tmp_path / name)
        (tmp_path / name / "config.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
        configs.append(compare_runs.read_config(tmp_path / name))
    assert configs[0]["data"]["duplicates"] == "keep" and configs[0]["data"]["held_out"]["stable"] is False
    rows = dict(compare_runs.setting_differences(configs))
    assert rows["Exact copies"] == ["Kept", "Left out"]
    assert rows["Keep chats together in the split"] == ["off", "on"]


# ------------------------------------------------------------------------------------------------------------------
# The page
# ------------------------------------------------------------------------------------------------------------------

async def test_the_data_page_has_both_switches_off_and_explains_them(env):
    async with simulate() as user:
        await user.open("/data")
        for marker, key, label, words in (
                ("drop-duplicates", "drop_duplicates", "Leave out exact copies", "Check data only counts them"),
                ("held-out-stable", "held_out_stable", "Keep chats together", "does not compare with runs made with")):
            switch = one(user, marker)
            assert switch.text == label and switch.value is False
            await user.should_see(words)
            switch.set_value(True)
            assert env["state"].form[key] is True


async def test_check_data_says_what_repeats_and_where(env, made_copies):
    folder, _index = made_copies
    use(env, folder)
    async with simulate() as user:
        await check(user)
        await user.should_see('2 rows are exact copies of an earlier row, 2 of them from another data source.')
        await user.should_see('"Leave out exact copies" would remove 2 samples.')
        await user.should_see("1 row has the same ID as an earlier row but other content")
        where = [t for t in texts(one(user, "duplicate-rows")) if "is a copy of" in t]
        assert where == ["newer.jsonl line 1 is a copy of chats.jsonl line 1\n"
                         "newer.jsonl line 2 is a copy of chats.jsonl line 2\n"
                         "newer.jsonl line 3 has the same ID as chats.jsonl line 3 but other content"]


async def test_a_session_whose_first_part_was_left_out_says_so(env, made_drop_parts):
    folder, index = made_drop_parts
    samples = index["samples"]
    lost = inspect_view.first_left_out(samples)
    assert lost == {(1, 1)}
    at = next(i for i, s in enumerate(samples) if (s["source"], s["line"]) in lost)
    assert samples[at]["part"] > 1
    row = [r for r in inspect_view.refused_and_cut(index) if r["source"] == 1]
    assert [r["reason"] for r in row] == ["Split into parts, the first left out as a repeat"]
    assert row[0]["length"] == samples[at]["full_length"]
    use(env, folder)
    async with simulate() as user:
        await check(user)
        await user.should_see("Later turns of a long session that stand nowhere else are still used.")
        await open_sample(user, at)
        assert any("Its first part repeats another row's, so it is left out" in t
                   for t in texts(one(user, "sample-dialog")))
