"""The Data page's look inside a check: the lines under the result, the samples list, one sample's text and the refused
and cut rows.

Most tests hand the page a real inspection (rulzllm.datainspect with the tiny tokenizer) through a stand-in for the data
check; two run the real `rulzllm.prepare` command. CPU, no browser."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402

from conftest import APP, make_re_sample, write_jsonl  # noqa: E402
from rulzllm import datainspect  # noqa: E402
from rulzllm.webui import inspect_view, jobs  # noqa: E402
from test_webui_pages import env, simulate, wait_until  # noqa: E402, F401

pytestmark = pytest.mark.anyio

MARK = ("[… 1,234 characters of this older tool result omitted to save context; "
        "call the tool again if you need them …]")
HTML = '<script>alert("x")</script> <img src=x onerror=alert(1)> **bold** {{ 7*7 }}'
COPY = """import shutil, sys
from pathlib import Path
made, out, inspect = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
shutil.copyfile(made / "report.json", out)
if (made / "inspection").is_dir():
    inspect.mkdir(parents=True, exist_ok=True)
    for p in sorted((made / "inspection").iterdir(), key=lambda p: p.name == "index.json"):  # the index last
        shutil.copyfile(p, inspect / p.name)
"""


@pytest.fixture
def anyio_backend():
    return "asyncio"


def chat(i, question="Question {}?"):
    return {"messages": [{"role": "user", "content": question.format(i)},
                         {"role": "assistant", "content": f"Answer {i}."}]}


def rows():
    """52 chat rows (more than detection looks at), then RE sessions: line 53 holds HTML, line 54 answers a shortened
    tool result, line 55 is cut, line 56 is not JSON, line 57 is dropped."""
    html = make_re_sample("s1-html-000", turns=1)
    html["messages"][1]["content"] = HTML
    short = make_re_sample("s1-short-001", turns=2)
    short["messages"][3]["content"] = "head\n" + MARK + "\ntail"
    long = make_re_sample("s1-long-002", turns=9, filler=4)
    dropped = {"messages": [{"role": "user", "content": "word " * 3000}, {"role": "assistant", "content": "ok"}]}
    return [json.dumps(r) for r in [chat(i) for i in range(52)] + [html, short, long]] + ["{not json",
                                                                                          json.dumps(dropped)]


@pytest.fixture(scope="module")
def made(tmp_path_factory, tiny_tokenizer):
    """What one data check leaves behind: report.json and the inspection, and the index for the asserts."""
    from rulzllm import config

    root = tmp_path_factory.mktemp("made")
    data = root / "train.jsonl"
    data.write_text("\n".join(rows()) + "\n", encoding="utf-8")
    cfg = config.from_dict({"output_dir": "x", "model": {"path": "m"}, "data": {
        "sources": [{"path": str(data)}], "max_tokens": 1500, "held_out": {"every": 4}, "detect": "all"}})
    index = datainspect.inspect(cfg, tiny_tokenizer, root / "inspection")
    (root / "report.json").write_text(json.dumps(index["report"]), encoding="utf-8")
    return root, datainspect.load_index(root / "inspection")


@pytest.fixture(scope="module")
def made_parts(tmp_path_factory, tiny_tokenizer):
    """A check with sessions split into parts: line 1 fits, the others are long; one of those is held out."""
    from rulzllm import config, datainspect, prepare

    root = tmp_path_factory.mktemp("made_parts")
    data = write_jsonl(root / "train.jsonl", [make_re_sample(f"s1-parts-{i:03d}", turns=30 if i else 1, filler=2)
                                              for i in range(4)])
    cfg = config.from_dict({"output_dir": "x", "model": {"path": "m"}, "data": {
        "sources": [{"path": str(data)}], "max_tokens": 1500, "held_out": {"every": 0, "ids": ["s1-parts-002"]},
        "long_sessions": "parts"}, "train": {"tokens_per_step": 3000}})
    index = datainspect.inspect(cfg, tiny_tokenizer, root / "inspection")
    assert index["report"] == prepare.full_report(prepare.build_data(cfg, tiny_tokenizer), cfg)
    (root / "report.json").write_text(json.dumps(index["report"]), encoding="utf-8")
    return root, datainspect.load_index(root / "inspection")


def use(env, folder):
    """The data check: a process that leaves `folder`'s report and inspection behind."""
    script = env["tmp"] / "copy_check.py"
    script.write_text(COPY, encoding="utf-8")
    env["state"].prep = jobs.DataCheckJob(
        folder=env["app"], cwd=env["tmp"],
        command=lambda cfg, work, out, inspect: [sys.executable, str(script), str(folder), str(out), str(inspect)])
    env["state"].form.update(model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/train.jsonl", "kind": "auto"}])


def one(user, marker):
    """The element with a marker, whether it shows or not (user.find sees only what shows)."""
    found = [e for e in user.client.elements.values() if marker in e._markers]  # noqa: SLF001
    assert len(found) == 1, found
    return found[0]


def texts(element):
    """Every text under an element, in page order."""
    out = [element.text] if getattr(element, "text", None) else []
    for child in element.default_slot.children:
        out += texts(child)
    return out


def parts(user):
    return [(c.text, "rz-trained" in c.classes) for c in one(user, "sample-text").default_slot.children]


async def check(user):
    await user.open("/data")
    user.find(kind=ui.button, content="Check data").click()
    await user.should_see("Refused and cut rows", retries=150)


async def open_sample(user, key):
    title = one(user, "sample-dialog")
    user.find(marker="samples-table").trigger("open", key)
    assert await wait_until(lambda: title.value and parts(user) and parts(user)[0][0] != "Loading...")


def position(index, task):
    return next(i for i, s in enumerate(index["samples"]) if s["task"] == task)


async def test_lines_under_the_result_and_the_first_page_of_samples(env, made):
    folder, index = made
    use(env, folder)
    total = len(index["samples"])
    async with simulate() as user:
        await check(user)
        await user.should_see("Task IDs first appear at row 53 of train.jsonl, so it is read as RE sessions.")
        await user.should_see("ended at the last answer that fits")
        await user.should_not_see("Later parts")
        assert set(one(user, "sample-cut").options) == {"", "cut", "whole"}
        await user.should_see("1 trained turn answered a tool result that LLM Suite later shortened: ")
        await user.should_see("This is a lower bound.")
        await user.should_see(f"{total} of {total} samples")
        table = one(user, "samples-table")
        assert [c["label"] for c in table.columns] == ["File", "Line", "Task", "Split", "Tokens", "Trained tokens",
                                                       "Cut", ""]
        assert len(table.rows) == 25 and table.rows[0]["file"] == "train.jsonl" and table.rows[0]["line"] == "1"
        assert one(user, "samples-pages").max == 3
        one(user, "samples-pages").set_value(3)
        assert len(table.rows) == total - 50 and table.rows[-1]["key"] == total - 1
        assert not one(user, "check-stale").visible


async def test_no_line_without_shortened_results_or_late_task_ids(env, tmp_path, tiny_tokenizer, re_jsonl):
    from rulzllm import config

    cfg = config.from_dict({"output_dir": "x", "model": {"path": "m"}, "data": {
        "sources": [{"path": str(re_jsonl)}], "max_tokens": 1500, "detect": "all"}})
    index = datainspect.inspect(cfg, tiny_tokenizer, tmp_path / "made" / "inspection")
    (tmp_path / "made" / "report.json").write_text(json.dumps(index["report"]), encoding="utf-8")
    use(env, tmp_path / "made")
    async with simulate() as user:
        await check(user)
        await user.should_see("No rows were refused or cut.")
        await user.should_not_see("LLM Suite later shortened")
        await user.should_not_see("Task IDs first appear")
        assert not one(user, "samples-pages").visible  # one page: no page buttons


async def test_filters_and_orders(env, made):
    folder, index = made
    use(env, folder)
    samples = index["samples"]
    async with simulate() as user:
        await check(user)
        table = one(user, "samples-table")

        def keys():
            return [r["key"] for r in table.rows]

        one(user, "samples-pages").set_value(2)
        one(user, "sample-split").set_value("held_out")  # a filter goes back to page 1
        held = [i for i, s in enumerate(samples) if s["split"] == "held_out"]
        assert held and keys() == held[:25] and one(user, "samples-pages").value == 1
        assert {r["split"] for r in table.rows} == {"Held out"}
        one(user, "sample-split").set_value("")
        one(user, "sample-cut").set_value("cut")
        assert [r["task"] for r in table.rows] == ["s1-long-002"] and table.rows[0]["cut"] == "Cut at a turn"
        one(user, "sample-cut").set_value("")
        one(user, "sample-shortened").set_value(True)
        assert [r["task"] for r in table.rows] == ["s1-short-001"]
        one(user, "sample-shortened").set_value(False)
        one(user, "sample-search").set_value("S1-HTML")
        assert [r["task"] for r in table.rows] == ["s1-html-000"]
        one(user, "sample-search").set_value(samples[3]["id"])
        assert keys() == [3]
        one(user, "sample-search").set_value("nothing like this")
        assert keys() == []
        await user.should_see(f"0 of {len(samples)} samples")
        one(user, "sample-search").set_value("")
        one(user, "sample-order").set_value("trained_desc")
        assert [samples[k]["trained"] for k in keys()] == sorted((s["trained"] for s in samples), reverse=True)[:25]
        one(user, "sample-order").set_value("tokens_asc")
        assert [samples[k]["tokens"] for k in keys()] == sorted(s["tokens"] for s in samples)[:25]
        assert not one(user, "sample-source").visible  # one source: nothing to choose


async def test_a_sample_is_shown_as_text_with_html_left_as_text(env, made):
    folder, index = made
    use(env, folder)
    at = position(index, "s1-html-000")
    segments = datainspect.read_sample(folder / "inspection", index, at)
    async with simulate() as user:
        await check(user)
        await open_sample(user, at)
        await user.should_see("train.jsonl, line 53")
        await user.should_see("Task s1-html-000")
        shown = parts(user)
        assert shown == [(t, bool(trained)) for trained, t in segments]
        assert any(HTML in t and not trained for t, trained in shown) and any(trained for _, trained in shown)
        dialog = one(user, "sample-dialog")
        assert "persistent" not in dialog.props  # Esc closes it
        kinds = [type(e) for e in user.client.elements.values()]
        assert ui.html not in kinds and ui.markdown not in kinds  # nothing renders the data
        one(user, "sample-only-trained").set_value(True)
        assert parts(user) == [(t, True) for trained, t in segments if trained]
        assert all("rz-part" in c.classes for c in one(user, "sample-text").default_slot.children)
        one(user, "sample-only-trained").set_value(False)
        assert len(parts(user)) == len(segments)


async def test_previous_and_next_stay_inside_the_filter(env, made):
    folder, index = made
    use(env, folder)
    async with simulate() as user:
        await check(user)
        one(user, "sample-search").set_value("s1-")
        order = [r["key"] for r in one(user, "samples-table").rows]
        assert len(order) == 3
        await open_sample(user, order[0])
        await user.should_see("Sample 1 of 3 in this list")
        assert not one(user, "sample-prev").enabled and one(user, "sample-next").enabled
        user.find(marker="sample-next").click()
        await user.should_see("Sample 2 of 3 in this list")
        await user.should_see("Task s1-short-001")
        await user.should_see("1 trained turn after a shortened tool result")
        user.find(marker="sample-next").click()
        await user.should_see("Sample 3 of 3 in this list")
        assert not one(user, "sample-next").enabled
        user.find(marker="sample-prev").click()
        await user.should_see("Sample 2 of 3 in this list")


async def test_a_long_sample_comes_in_parts(env, made, monkeypatch):
    folder, index = made
    use(env, folder)
    monkeypatch.setattr(inspect_view, "PART_CHARS", 40)
    at = position(index, "s1-long-002")
    whole = "".join(t for _, t in datainspect.read_sample(folder / "inspection", index, at))
    async with simulate() as user:
        await check(user)
        await open_sample(user, at)
        assert "".join(t for t, _ in parts(user)) == whole[:40]
        assert one(user, "sample-more").visible and f"40 of {len(whole):,}" in one(user, "sample-more").text
        user.find(marker="sample-more").click()
        assert "".join(t for t, _ in parts(user)) == whole[:80]
        monkeypatch.setattr(inspect_view, "PART_CHARS", len(whole))
        user.find(marker="sample-more").click()
        assert "".join(t for t, _ in parts(user)) == whole and not one(user, "sample-more").visible


async def test_refused_and_cut_rows(env, made):
    folder, index = made
    use(env, folder)
    async with simulate() as user:
        await check(user)
        table = one(user, "refused-table")
        assert [c["label"] for c in table.columns] == ["File", "Line", "Reason", "Length (tokens)"]
        assert [(r["line"], r["reason"]) for r in table.rows] == [
            ("55", "Cut at a turn"), ("56", "Not valid JSON"),
            ("57", "Longer than the longest sample allowed: not even the first answer fits")]
        assert table.rows[1]["length"] == "-" and int(table.rows[2]["length"].replace(",", "")) > 1500
        reasons = one(user, "refused-reason")
        assert reasons.options[""] == "All reasons (3)"
        reasons.set_value("Not valid JSON")
        assert [r["line"] for r in table.rows] == ["56"]
        reasons.set_value("")
        assert len(table.rows) == 3


async def test_sessions_split_into_parts(env, made_parts):
    folder, index = made_parts
    use(env, folder)
    total, shape = index["report"]["total"], index["report"]["step_shape"]
    async with simulate() as user:
        await check(user)
        await user.should_see(
            f"Later parts: {total['parts']['samples']} samples from 2 sessions. An epoch has {shape['steps']} steps "
            f"instead of {shape['steps_without_parts']} and ")
        await user.should_see("1 held-out session: its later turns are not used.")
        await user.should_see("longer than the limit: split into parts")
        await user.should_see("too long for any part, in a repeated part, in a held-out session, or an earlier reply "
                              "in a chat export")
        await user.should_not_see("ended at the last answer that fits")
        table = one(user, "samples-table")
        assert [(r["line"], r["cut"]) for r in table.rows[:4]] == [
            ("1", "Whole"), ("2", "Cut at a turn"), ("2, part 2", "Later part"), ("2, part 3", "Later part")]
        # a session is one row among the cut ones, however many parts it has
        assert [r["line"] for r in one(user, "refused-table").rows] == ["2", "3", "4"]
        one(user, "sample-cut").set_value("part")
        assert {r["cut"] for r in table.rows} == {"Later part"}
        one(user, "sample-cut").set_value("cut")
        assert [r["line"] for r in table.rows] == ["2", "3", "4"]
        await open_sample(user, position(index, "s1-parts-002"))
        await user.should_see("Held out: its later parts are not used.")
        one(user, "sample-cut").set_value("")
        await open_sample(user, 3)
        await user.should_see("train.jsonl, line 2, part 3")
        await user.should_see(f"Part 3 of a session of {index['samples'][3]['full_length']:,} tokens")
        await user.should_not_see("Held out: its later parts are not used.")
        assert parts(user)[0][1] is False and any(trained for _, trained in parts(user))


async def test_the_split_choice_explains_itself(env):
    from rulzllm.webui import data_page

    async with simulate() as user:
        await user.open("/data")
        await user.should_not_see(data_page.PARTS_HINT)
        env["state"].form["long_sessions"] = "parts"
        assert await wait_until(lambda: one(user, "parts-hint").visible)
        await user.should_see(data_page.PARTS_HINT)


def test_the_lines_about_later_parts():
    from rulzllm.webui.data_page import parts_lines

    def report(shape=None, **parts):
        return {"total": {"parts": parts}, "step_shape": shape}

    shape = {"steps": 404, "steps_without_parts": 51, "tokens": 6_170_000, "tokens_without_parts": 776_000}
    assert parts_lines(report(shape, samples=353, sessions=35, held_out_sessions=5, repeats=18)) == [
        "Later parts: 353 samples from 35 sessions. An epoch has 404 steps instead of 51 and 6.2M tokens instead of "
        "0.8M.", "5 held-out sessions: their later turns are not used.", "18 repeated parts left out."]
    small = {"steps": 3, "steps_without_parts": 2, "tokens": 5400, "tokens_without_parts": 4100}
    assert parts_lines(report(small, samples=1, sessions=1, repeats=1)) == [
        "Later parts: 1 sample from 1 session. An epoch has 3 steps instead of 2 and 5,400 tokens instead of 4,100.",
        "1 repeated part left out."]
    assert parts_lines(report({"steps": 3}, samples=2, sessions=1)) == ["Later parts: 2 samples from 1 session."]
    assert parts_lines(report(samples=0)) == ["Later parts: none, so an epoch is the same as with Cut."]
    for older in (None, {}, {"total": {"cut": 3}}):
        assert parts_lines(older) == []


def test_refused_rows_are_paged(monkeypatch):
    index = {"refused": [{"source": 0, "line": n, "document": None, "reason": "not valid JSON", "length": None}
                         for n in range(60, 0, -1)], "samples": []}
    found = inspect_view.refused_and_cut(index)
    assert [r["line"] for r in found] == list(range(1, 61))


def test_names_places_and_pieces():
    index = {"sources": [{"file": "a/one/train.jsonl", "unit": "line"}, {"file": "b/two/train.jsonl", "unit": "row"},
                         {"file": "docs", "unit": "document"}]}
    labels = inspect_view.source_labels(index)
    assert labels == ["one/train.jsonl", "two/train.jsonl", "docs"]
    assert inspect_view.place(index, labels, {"source": 1, "line": 3, "document": None}) == ("two/train.jsonl", "row 3")
    assert inspect_view.place(index, labels, {"source": 2, "line": None, "document": "docs/a.txt", "window": 2}) == \
        ("docs/a.txt", "window 2")
    segments = [[0, "abc"], [1, "defg"], [0, "hi"]]
    assert inspect_view.slice_segments(segments, 0, 4) == [(0, "abc"), (1, "d")]
    assert inspect_view.slice_segments(segments, 4, 9) == [(1, "efg"), (0, "hi")]
    assert inspect_view.shortened_line({"turns": 0}) == ""
    assert "under 0.1% of the trained tokens" in inspect_view.shortened_line({"turns": 2, "share": 0.0001})
    assert inspect_view.reason_text("bad_tool_call_arguments") == "Tool-call arguments are not a JSON object"


def test_a_check_from_before_the_whole_file_search_is_not_marked_as_changed():
    from rulzllm.webui import data_page, runconfig

    form = runconfig.form_defaults("")
    checked = runconfig.to_raw(form, ".")
    assert checked["data"].pop("detect") == "all"
    assert not data_page.data_settings_changed(form, checked)
    assert data_page.data_settings_changed({**form, "max_tokens": 999}, checked)


async def test_changed_data_settings_mark_the_samples_and_a_reload_brings_them_back(env, made):
    folder, _ = made
    use(env, folder)
    async with simulate() as user:
        await check(user)
        stale = one(user, "check-stale")
        env["state"].form["rank"] = None  # not a data setting
        env["state"].form["max_tokens"] = 4096
        assert await wait_until(lambda: stale.visible)
        env["state"].form["max_tokens"] = 16384
        assert await wait_until(lambda: not stale.visible)
        env["state"].form["sources"] = [{"path": "C:/d/other.jsonl", "kind": "auto"}]
        assert await wait_until(lambda: stale.visible)
        await user.open("/data")
        await user.should_see("Refused and cut rows", retries=100)
        await user.should_see("The data settings changed since this check.")


async def test_an_older_inspection_is_not_shown_for_a_check_that_saved_none(env, made, tmp_path):
    folder, _ = made
    use(env, folder)
    async with simulate() as user:
        await check(user)
        only_report = tmp_path / "only"
        only_report.mkdir()
        shutil.copyfile(folder / "report.json", only_report / "report.json")  # the same report, no new inspection
        use(env, only_report)
        assert await wait_until(lambda: not env["state"].prep.is_running())
        import time

        time.sleep(1.1)  # the check folder is named by the second
        await user.open("/data")
        user.find(kind=ui.button, content="Check data").click()
        await user.should_see("The samples cannot be shown for this check. Check the data again to see them.",
                              retries=100)
        await user.should_see("Assistant turns")  # the result itself still shows
        await user.should_not_see("Refused and cut rows")
    assert (env["app"] / "data_inspection" / "index.json").is_file()


async def test_a_sample_that_cannot_be_read_says_so(env, made):
    folder, index = made
    use(env, folder)
    async with simulate() as user:
        await check(user)
        next((env["app"] / "data_inspection").glob("samples-*.bin")).unlink()
        user.find(marker="samples-table").trigger("open", 0)
        await user.should_see("This sample cannot be read. Check the data again.", retries=100)


def real(env, tiny_model_dir, re_jsonl):
    env["state"].prep = jobs.DataCheckJob(folder=env["app"], cwd=APP)  # the real command: python -m rulzllm.prepare
    env["state"].form.update(model_path=str(tiny_model_dir), max_tokens=1024,
                             sources=[{"path": str(re_jsonl), "kind": "auto"}])


async def test_the_real_check_writes_the_samples_into_the_app_folder(env, tiny_model_dir, re_jsonl):
    real(env, tiny_model_dir, re_jsonl)
    async with simulate() as user:
        await user.open("/data")
        user.find(kind=ui.button, content="Check data").click()
        await user.should_see("12 of 12 samples", retries=1500)
        await open_sample(user, 0)
        assert any(trained for _, trained in parts(user))
    assert env["state"].prep.inspect_dir == env["app"] / "data_inspection"
    assert len(list(env["state"].prep.inspect_dir.iterdir())) == 2


async def test_samples_that_cannot_be_saved_leave_the_result_and_say_why(env, tiny_model_dir, re_jsonl):
    real(env, tiny_model_dir, re_jsonl)
    (env["app"] / "data_inspection").write_text("in the way", encoding="utf-8")  # a file where the folder belongs
    async with simulate() as user:
        await user.open("/data")
        user.find(kind=ui.button, content="Check data").click()
        await user.should_see("The samples cannot be shown for this check. Reason: ", retries=1500)
        await user.should_see("Assistant turns")
        await user.should_see("Data fingerprint")


def test_the_job_asks_for_the_inspection_and_the_page_needs_no_torch():
    py = sys.executable
    assert jobs.prepare_command("c.yaml", "r.json", "d") == [py, "-m", "rulzllm.prepare", "c.yaml", "--out", "r.json",
                                                             "--inspect", "d"]
    code = ("import sys, rulzllm.webui.data_page, rulzllm.webui.inspect_view; "
            "print(sorted({'torch', 'transformers'} & set(sys.modules)))")
    out = subprocess.run([py, "-c", code], cwd=Path(APP), capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_the_inspect_columns_match_what_the_index_holds(made):
    _, index = made
    assert inspect_view.filter_samples(index["samples"], source=0) == list(range(len(index["samples"])))
    assert inspect_view.filter_samples(index["samples"], source=1) == []


def test_the_page_shows_what_the_data_check_wrote(tmp_path):
    """prepare's own order of writing, not a stand-in's: the samples of a check just made are its own."""
    import yaml

    from conftest import FIXTURES
    from rulzllm import prepare
    from rulzllm.webui import inspect_view

    run = FIXTURES / "run_0_9_6"
    work = tmp_path / "work"
    work.mkdir()
    config = work / "config.yaml"
    config.write_text(yaml.safe_dump({"name": "x", "output_dir": str(tmp_path / "o"),
                                      "model": {"path": str(run / "model")},
                                      "data": {"sources": [{"path": str(run / "train.jsonl")}], "max_tokens": 900}}),
                      encoding="utf-8")
    assert prepare.main([str(config), "--out", str(work / "report.json"), "--inspect", str(tmp_path / "seen")]) == 0
    report = json.loads((work / "report.json").read_text(encoding="utf-8"))
    index, why = inspect_view.load_inspection(tmp_path / "seen", work, report)
    assert why == "" and index is not None and index["samples"]
