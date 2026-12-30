# Named test_webui_*: NiceGUI's user_simulation drops the rulzllm package from sys.modules on exit (see test_webui_audit.py).
"""UI/UX audit 2026-12-30 (rendered screens): questions before losing work, where focus goes, names for screen readers,
plain wording and the guide's styles."""
import re
from pathlib import Path

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from test_webui_queue_pages import app, click, simulate, text_of, wait_until  # noqa: E402, F401

from rulzllm.webui import data_page, inspect_view, monitor_page, pickers, runconfig, theme  # noqa: E402
from rulzllm.webui import train_page, votes  # noqa: E402

pytestmark = pytest.mark.anyio
WEBUI = Path(theme.__file__).parent
CSS = theme.CSS + theme.EXTRA_CSS


@pytest.fixture
def anyio_backend():
    return "asyncio"


def one(user, mark):
    return next(iter(user.find(marker=mark).elements))


def input_labelled(user, label):
    return next(e for e in user.find(kind=ui.input).elements if e._props.get("label") == label)  # noqa: SLF001


def open_titles(user):
    """The words of the open dialogs (a closed one stays on the page)."""
    return [e.text for d in user.find(kind=ui.dialog).elements if d.value for e in d.descendants()
            if isinstance(e, ui.label)]


async def press(user, mark):
    """Click the marked button of the dialog that is open."""
    def found():
        return [b for d in user.find(kind=ui.dialog).elements if d.value for b in d.descendants()
                if isinstance(b, ui.button) and mark in b._markers]  # noqa: SLF001

    assert await wait_until(lambda: found())
    fire_click(found()[-1])


def labelled_by(user):
    """The text of the label that names the open dialog."""
    dialog = max((d for d in user.find(kind=ui.dialog).elements if d.value), key=lambda d: d.id)
    wanted = dialog._props.get("aria-labelledby")  # noqa: SLF001
    return next((e.text for e in dialog.descendants() if isinstance(e, ui.label) and e.html_id == wanted), None)


@pytest.fixture
def focused(monkeypatch):
    """What the pages asked to focus, in order."""
    asked = []

    def ask(element, selector=""):
        assert ui.context.client  # raises, as the real one would, from a slot that was deleted
        asked.append(element)

    monkeypatch.setattr(theme, "focus_later", ask, raising=False)
    for module in ("queue_view", "data_page", "compare_page", "monitor_page"):
        import importlib

        mod = importlib.import_module(f"rulzllm.webui.{module}")
        monkeypatch.setattr(mod, "focus_later", ask, raising=False)
    return asked


# ---------------------------------------------------------------- questions before losing work


async def test_leaving_settings_with_unsaved_changes_asks(app):  # noqa: F811
    async with simulate() as user:
        await user.open("/settings")
        await user.should_not_see("Unsaved changes")
        input_labelled(user, "Output folder").set_value("D:/elsewhere")
        await user.should_see("Unsaved changes", retries=30)
        user.find(kind=ui.button, content="Train").click()
        await user.should_see("Discard your changes?", retries=30)
        assert labelled_by(user) == "Discard your changes?"
        await press(user, "confirm-cancel")
        assert await wait_until(lambda: "Discard your changes?" not in open_titles(user))
        assert input_labelled(user, "Output folder").value == "D:/elsewhere"
        user.find(kind=ui.button, content="Train").click()
        await user.should_see("Discard your changes?", retries=30)
        await press(user, "confirm-ok")
        await user.should_see("Start training", retries=40)


async def test_settings_without_changes_or_after_save_do_not_ask(app, tmp_path):  # noqa: F811
    async with simulate() as user:
        await user.open("/settings")
        input_labelled(user, "Output folder").set_value(str(tmp_path / "elsewhere"))
        user.find(kind=ui.button, content="Save").click()
        await user.should_not_see("Unsaved changes", retries=30)
        user.find(kind=ui.button, content="Train").click()
        await user.should_see("Start training", retries=40)
        assert not [d for d in user.find(kind=ui.label).elements if d.text == "Discard your changes?"]


async def test_the_keep_awake_switch_is_an_unsaved_change_too(app):  # noqa: F811
    async with simulate() as user:
        await user.open("/settings")
        switch = next(iter(user.find(kind=ui.switch).elements))
        switch.set_value(not switch.value)
        await user.should_see("Unsaved changes", retries=30)
        switch.set_value(not switch.value)
        await user.should_not_see("Unsaved changes", retries=30)


async def test_removing_a_waiting_run_asks_first(app, focused):  # noqa: F811
    a, b = app.add("one"), app.add("two")
    app.st.monitor_job = ""
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see(marker=f"q-remove-{a['id']}", retries=40)
        click(user, f"q-remove-{a['id']}")
        await user.should_see("Remove one from the queue?", retries=30)
        assert labelled_by(user) == "Remove one from the queue?"
        await press(user, "confirm-cancel")
        assert await wait_until(lambda: "Remove one from the queue?" not in open_titles(user))
        assert app.names() == ["one", "two"]
        click(user, f"q-remove-{a['id']}")
        await user.should_see("Remove one from the queue?", retries=30)
        await press(user, "confirm-ok")
        assert await wait_until(lambda: app.names() == ["two"])
        assert await wait_until(lambda: focused and focused[-1] is one(user, f"q-remove-{b['id']}"))


async def test_focus_stays_with_a_moved_run(app, focused):  # noqa: F811
    a, b, c = (app.add(n) for n in ("a", "b", "c"))
    app.st.monitor_job = ""
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see(marker=f"q-up-{c['id']}", retries=40)
        click(user, f"q-up-{c['id']}")
        assert await wait_until(lambda: app.names() == ["a", "c", "b"])
        assert await wait_until(lambda: focused and focused[-1] is one(user, f"q-up-{c['id']}"))
        click(user, f"q-up-{c['id']}")  # now first: its Up is off, so the other arrow takes the focus
        assert await wait_until(lambda: app.names() == ["c", "a", "b"])
        assert await wait_until(lambda: focused[-1] is one(user, f"q-down-{c['id']}"))


async def test_focus_after_removing_a_source(app, focused):  # noqa: F811
    app.st.form["sources"] = [{"path": "one", "kind": "auto"}, {"path": "two", "kind": "auto"}]
    async with simulate() as user:
        await user.open("/data")
        bins = sorted((b for b in user.find(kind=ui.button).elements
                       if b._props.get("aria-label") == "Remove this source"), key=lambda b: b.id)  # noqa: SLF001
        fire_click(bins[0])
        assert await wait_until(lambda: focused and getattr(focused[-1], "value", None) == "two")
        left = next(b for b in user.find(kind=ui.button).elements
                    if b._props.get("aria-label") == "Remove this source")  # noqa: SLF001
        fire_click(left)  # the only one: the row is emptied
        assert await wait_until(lambda: getattr(focused[-1], "value", None) == "")


async def test_focus_after_undoing_a_vote(app, focused, monkeypatch):  # noqa: F811
    from test_webui_m4 import _make_fake_run

    from rulzllm.webui import taskscores_page

    run = _make_fake_run(app.root, "run-m4", "train_helper")
    app.st.monitor_job = str(run)
    monkeypatch.setattr(taskscores_page, "get_suite_client", lambda: taskscores_page._FallbackClient("offline"))
    async with simulate() as user:
        await user.open("/compare")
        await user.should_see("2 probes in common.", retries=40)
        click(user, "vote-left")
        await user.should_see(marker="vote-again", retries=30)
        click(user, "next-probe")
        await user.should_see(marker="vote-left", retries=30)
        click(user, "vote-left")
        await user.should_see("(2 total)", retries=30)
        click(user, "undo-vote")  # one vote is left: the new Undo button takes over
        assert await wait_until(lambda: focused and focused[-1] is one(user, "undo-vote"))
        click(user, "undo-vote")  # none is left, the button is off: Next
        assert await wait_until(lambda: focused[-1] is one(user, "next-probe"))
        assert votes.load(run) == []


async def test_focus_after_stopping_a_run(app, focused):  # noqa: F811
    app.st.monitor_job = str(await app.running())
    async with simulate() as user:
        await user.open("/monitor")
        stop = next(b for b in user.find(kind=ui.button).elements if b.text == "Stop")
        assert await wait_until(lambda: stop.visible)
        assert not focused
        fire_click(stop)
        assert await wait_until(lambda: not stop.visible and focused)
        assert focused[-1].text in ("Resume", "Open run folder")


def fire_click(button):
    found = [x for x in button._event_listeners.values() if x.type == "click"]  # noqa: SLF001
    button._handle_event({"listener_id": found[0].id, "args": {}})  # noqa: SLF001


# ---------------------------------------------------------------- plain wording


@pytest.mark.parametrize("over, said", [
    ({"model_path": ""}, "Choose a model."),
    ({"sources": [{"path": "", "kind": "auto"}]}, "Add at least one data source."),
    ({"name": "a b"}, "Run name must be"),
    ({"rank": 0}, "Rank must be at least 1"),
    ({"text_window": 64, "text_overlap": 64}, "Overlap must be below Window"),
    ({"tokens_per_step": 0}, "Tokens per step must be at least 1"),
    ({"gpu_mode": "split", "gpu_second": 1, "block_swap": 2}, "does not combine with Block swap"),
])
def test_refusals_use_the_names_on_screen(tmp_path, over, said):
    form = runconfig.form_defaults(str(tmp_path), "x")
    form.update(model_path="Qwen/Qwen3-8B", sources=[{"path": "a.jsonl", "kind": "auto"}])
    res = runconfig.build({**form, **over}, tmp_path / "x")
    assert not res.ok and said in res.problem.message, res.problem
    assert res.problem.field is not None
    assert not re.search(r"\b(model|data|lora|train|memory|gpus|eval)\.[a-z_]+|[a-z]_[a-z]|M5", res.problem.message)


def test_the_plan_names_the_memory_limit_not_its_key():
    rows = dict(train_page.plan_summary({"ok": True, "budget_gb": 14.8, "budget_source": "memory.vram_limit_gb (card 0 has 15.1 GiB free)", "per_format": {},
                                         "advice": "model.base_format int8 with data.max_tokens 16384"})["rows"])
    assert rows["Memory budget"].endswith("GiB (set by Memory limit; card 0 has 15.1 GiB free)")
    assert runconfig.plain_keys("data.sources[0].kind must be text") == "Data sources must be text"
    summary = train_page.plan_summary({"ok": True, "advice": "lower data.max_tokens"})
    assert summary["advice"] == ["lower Longest sample"]


def test_the_length_chart_names_the_limit_as_the_field_does():
    report = {"total": {"histogram": {"limit": 1024, "buckets": [{"from": 0, "to": 1024, "count": 3}]}}}
    options = data_page.histogram_options(report, theme.PALETTE["dark"])
    assert options["series"][0]["markLine"]["label"]["formatter"] == "Longest sample 1,024"


def test_the_baseline_label_stays_inside_the_chart():
    options = monitor_page.preference_chart_options([[0, 50.0]], 50.0, theme.PALETTE["dark"])
    assert options["series"][0]["markLine"]["label"]["position"] == "insideEndTop"


def test_counts_are_singular_or_plural():
    assert pickers.files_line(1) == "1 matching file in this folder"
    assert pickers.files_line(2500) == "2500 matching files in this folder"
    assert data_page.rows_over(1, 1024) == "1 row over the limit of 1,024"
    assert data_page.rows_over(0, 1024) == "0 rows over the limit of 1,024"
    assert inspect_view.turns_line(1) == "1 trained turn after a shortened tool result"
    assert inspect_view.turns_line(1200) == "1,200 trained turns after a shortened tool result"


# ---------------------------------------------------------------- names for screen readers


async def test_dialogs_the_picker_field_and_the_progress_bar_have_names(app):  # noqa: F811
    app.st.monitor_job = ""
    async with simulate() as user:
        await user.open("/train")
        click_text(user, "Save as")
        await user.should_see(marker="preset-name", retries=30)
        assert labelled_by(user) == "Save as a preset"
        await user.open("/data")
        fire_click(min((b for b in user.find(kind=ui.button, content="Browse").elements), key=lambda b: b.id))
        await user.should_see("Use this folder", retries=30)
        assert await wait_until(lambda: any(d.value for d in user.find(kind=ui.dialog).elements))  # built, then opened
        assert labelled_by(user) == "Choose the model folder"
        assert any(e._props.get("aria-label") == "Folder path" for e in user.find(kind=ui.input).elements)  # noqa: SLF001


def click_text(user, text):
    fire_click(next(b for b in user.find(kind=ui.button).elements if b.text.startswith(text)))


def test_every_dialog_and_progress_bar_is_named():
    """Also the dialogs that take a run or a data check to reach."""
    unnamed = []
    for path in WEBUI.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        opened = len(re.findall(r"with ui\.dialog\(\)", text))
        if len(re.findall(r"\bnamed\((self\.)?\w+, ", text)) < opened:
            unnamed.append(f"{path.name}: dialog")
        for found in re.finditer(r"ui\.linear_progress\(", text):
            if "aria-label" not in text[found.start():found.start() + 250]:
                unnamed.append(f"{path.name}: progress bar")
    assert unnamed == []


# ---------------------------------------------------------------- the pages and the guide's styles


async def test_compare_tabs_are_in_sentence_case(app):  # noqa: F811
    async with simulate() as user:
        await user.open("/compare")
        tabs = next(iter(user.find(kind=ui.tabs).elements))
        assert "no-caps" in tabs._props  # noqa: SLF001


async def test_path_fields_keep_the_code_font_to_the_value(app):  # noqa: F811
    async with simulate() as user:
        await user.open("/data")
        for label in ("Model", "File or folder"):
            field = input_labelled(user, label)
            assert "rulz-mono" not in field._classes and field._props["input-class"] == "rulz-mono"  # noqa: SLF001


def test_a_red_button_gets_darker_on_hover_in_the_dark_look():
    assert "--rz-red-hover: #cd010c;" in CSS.split("body.body--light {")[0]
    assert re.search(r"body\.body--light \{[^}]*--rz-red-hover: #C8000B;", CSS)
    rules = re.findall(r"\.q-btn\.bg-primary:not\(\.q-btn--flat\):not\(\.q-btn--outline\):hover \{ background: ([^;}]*)", CSS)
    assert rules == ["var(--rz-red-hover)", "var(--rz-red-hover) !important"]


def test_capitals_are_only_for_the_wordmark():
    assert CSS.count("text-transform: uppercase") == 1  # .rz-wordmark
    assert "uppercase" not in (WEBUI / "pickers.py").read_text(encoding="utf-8")


def test_hints_inactive_tabs_and_the_long_status():
    assert ".q-field:not(.q-field--error) .q-field__bottom { color: var(--rz-muted); }" in CSS
    assert ".rz-tabs .q-tab--inactive { opacity: 1; }" in CSS
    assert ".rz-status.rz-wrap { white-space: normal;" in CSS


async def test_the_logo_still_opens_a_new_tab_with_ctrl(app):  # noqa: F811
    async with simulate() as user:
        await user.open("/")
        [brand] = [e for e in user.find(kind=ui.link).elements if "rz-brand" in e.classes]
        [listener] = [e for e in brand._event_listeners.values() if e.type.startswith("click")]
        assert "exact" in listener.to_dict()["modifiers"]  # Ctrl, Shift and the middle button stay the browser's
