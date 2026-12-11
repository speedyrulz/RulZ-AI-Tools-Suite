"""The classic WebUI's model cleanup (webui.py: cleanup_* helpers and ModelCleanup): the rows, totals and result text
built from rulztrainer.modelstore.checklist output, when the dialog is offered, the pick gate, and that only browser
events (not Python value sets) are wired as picks. No browser, no network, no GPU."""
import asyncio
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("nicegui")

import webui  # noqa: E402
from rulztrainer import modelstore  # noqa: E402

GB = 1024 ** 3


def entry(i, size=2, **kw):
    d = {"id": i, "kind": "models", "label": i, "size_bytes": size * GB, "redownloadable": True, "note": "",
         "needed_by": "", "status": "", "selectable": True, "ticked": True}
    d.update(kw)
    return d


def chk(entries, busy=(), unresolved=(), on_rental=True):
    return {"on_rental": on_rental, "busy": list(busy), "unresolved": list(unresolved), "entries": entries,
            "ticked_bytes": 0}


def test_rows_sizes_notes_and_greying():
    c = chk([entry("a", 3), entry("b", 1, selectable=False, needed_by="the new model", status="needed by the new model",
                                  ticked=False),
             entry("c", 1, redownloadable=False, note="uploaded from your PC", ticked=False)])
    rows = {r["id"]: r for r in webui.cleanup_rows(c)}
    assert rows["a"]["size"] == "3.0 GB" and rows["a"]["can_tick"] and rows["a"]["ticked"]
    assert not rows["b"]["can_tick"] and not rows["b"]["ticked"] and rows["b"]["status"] == "needed by the new model"
    assert "cannot be downloaded again" in rows["c"]["note"] and rows["c"]["note"].startswith("uploaded from your PC")


def test_busy_or_unresolved_blocks_every_tick():
    for kw in ({"busy": ["a training job"]}, {"unresolved": ["queued run x"]}):
        rows = webui.cleanup_rows(chk([entry("a")], **kw))
        assert not rows[0]["can_tick"] and not rows[0]["ticked"]
        assert webui.cleanup_banner(chk([entry("a")], **kw))


def test_total_counts_only_tickable_ticked_rows():
    rows = webui.cleanup_rows(chk([entry("a", 3), entry("b", 2), entry("c", 5, selectable=False)]))
    assert webui.cleanup_total(rows, ["a", "c"]) == (1, 3 * GB)
    assert webui.cleanup_total_text(2, 5 * GB) == "2 ticked, 5.0 GB"
    assert webui.cleanup_total_text(0, 0) == "Nothing ticked"


def test_should_ask_rules():
    base = chk([entry("a")])
    assert webui.cleanup_should_ask(base, True)
    assert not webui.cleanup_should_ask(base, False)  # the setting is off
    assert not webui.cleanup_should_ask(chk([entry("a")], on_rental=False), True)  # the home PC never asks
    assert not webui.cleanup_should_ask(chk([entry("a")], busy=["a LoRA test"]), True)  # silent while busy
    assert not webui.cleanup_should_ask(chk([]), True)  # nothing listed
    only_new = chk([entry("a", needed_by="the new model", selectable=False)])
    assert not webui.cleanup_should_ask(only_new, True)  # no other entry
    assert webui.cleanup_should_ask(chk([entry("a", needed_by="the new model"), entry("b")]), True)
    assert webui.cleanup_should_ask(chk([entry("a")], unresolved=["x"]), True)  # shown, nothing tickable
    assert not webui.cleanup_should_ask(None, True)


def test_result_lines():
    res = modelstore.Result(freed_bytes=4 * GB, deleted=["a"], refused=[("b", "a run needs it")],
                            failed=[("c", "in use")])
    lines = webui.cleanup_result_lines(res, webui.cleanup_rows(chk([entry("a"), entry("b", label="B model")])))
    assert lines[0] == "Freed 4.0 GB"
    assert "B model: not deleted, a run needs it" in lines and "c: failed, in use" in lines
    assert webui.cleanup_result_lines(modelstore.Result(error="Models are being deleted"), [])[0].startswith("Models")


def make_cleanup(preset="A", path="", checklist=None, ask=True, to_config=lambda: object()):
    w = {"model_preset": SimpleNamespace(value=preset), "model_path": SimpleNamespace(value=path)}
    form = SimpleNamespace(w=w, to_config=to_config)
    mc = webui.ModelCleanup(form)
    shown = []

    async def load(configs):
        return checklist

    async def ask_dialog(c, configs):
        shown.append(c)

    mc.load, mc.ask = load, ask_dialog
    return mc, w, shown


@pytest.fixture
def rental(monkeypatch):
    monkeypatch.setattr(webui, "VAST_INSTANCE", {"id": 1})
    monkeypatch.setattr(webui.modelstore, "load_settings", lambda: {"ask_on_model_change": True})

    async def no_sleep(_):
        return None

    monkeypatch.setattr(webui.asyncio, "sleep", no_sleep)


def test_same_pick_is_not_asked_twice(rental):
    mc, w, shown = make_cleanup(checklist=chk([entry("a")]))
    asyncio.run(mc.picked())
    asyncio.run(mc.picked())  # Keep all: the same pick again asks nothing
    assert len(shown) == 1
    w["model_preset"].value = "B"
    asyncio.run(mc.picked())
    assert len(shown) == 2


def test_not_a_rental_asks_nothing(monkeypatch):
    monkeypatch.setattr(webui, "VAST_INSTANCE", None)
    mc, _, shown = make_cleanup(checklist=chk([entry("a")]))
    asyncio.run(mc.picked())
    assert shown == []


def test_busy_and_setting_off_are_silent_and_do_not_count_as_asked(rental, monkeypatch):
    mc, _, shown = make_cleanup(checklist=chk([entry("a")], busy=["a training job"]))
    asyncio.run(mc.picked())
    assert shown == [] and not mc.asked
    monkeypatch.setattr(webui.modelstore, "load_settings", lambda: {"ask_on_model_change": False})
    mc2, _, shown2 = make_cleanup(checklist=chk([entry("a")]))
    asyncio.run(mc2.picked())
    assert shown2 == []


def test_custom_pick_needs_a_path_and_failed_config_passes_none(rental):
    mc, w, shown = make_cleanup(preset=webui.CUSTOM, path="  ", checklist=chk([entry("a")]))
    asyncio.run(mc.picked())
    assert shown == []
    w["model_path"].value = "org/repo"
    assert mc.pick_key() == (webui.CUSTOM, "org/repo")

    def boom():
        raise ValueError("bad form")

    mc2, _, _ = make_cleanup(to_config=boom)
    assert mc2.configs() is None


def test_only_browser_events_are_wired_as_picks():
    src = Path(webui.__file__).read_text(encoding="utf-8")
    # the select and the path box use client events; follow_model_state / on_value_change never call picked()
    assert 'w["model_preset"].on("update:model-value", f.cleanup.picked)' in src
    assert len(re.findall(r"cleanup\.picked\(\)", src)) == 1  # only the Wizard card click (a browser click)
    assert "on_value_change(f.cleanup" not in src and "on_value_change(lambda _: f.cleanup" not in src
    assert 'box.on("blur"' in src and 'box.on("keydown.enter"' in src


def test_no_config_means_no_dialog_and_no_check(rental):
    def boom():
        raise ValueError("seed is empty")

    mc, _, shown = make_cleanup(checklist=chk([entry("a")]), to_config=boom)
    asyncio.run(mc.picked())
    assert shown == [] and not mc.asked


def test_card_protects_the_train_page_model():
    c = chk([entry("a", needed_by="the new model", selectable=False, status="needed by the new model", ticked=False),
             entry("b")])
    rows = {r["id"]: r for r in webui.cleanup_rows(c, False, "set on the Train page")}
    assert rows["a"]["status"] == "set on the Train page" and not rows["a"]["can_tick"]
    rows = webui.cleanup_rows(c, True)
    assert not any(r["can_tick"] or r["ticked"] for r in rows)
    assert webui.cleanup_banner(c, True)[0] == "Your Train settings could not be read, so nothing is ticked."


def test_card_refresh_and_delete_pass_the_form_config(monkeypatch):
    seen = {}
    mc, _, _ = make_cleanup(checklist=chk([entry("a")]), to_config=lambda: "CFG")

    async def load(configs):
        seen["load"] = configs
        return chk([entry("a")])

    mc.load = load
    assert mc.configs() == ["CFG"]
    asyncio.run(mc.load(mc.configs() or []))
    assert seen["load"] == ["CFG"]
