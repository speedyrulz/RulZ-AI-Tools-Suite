"""Small flaws, 2026-12-31: the held-out tile wrapping, an empty band on the Monitor, a settings key in a refusal reason.

The browser test skips without Playwright and Chromium."""
import json
import sys

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from test_webui_open_points_2026_12_30 import Server  # noqa: E402
from test_webui_pages import env, simulate, wait_until  # noqa: E402, F401

from rulzllm import data as data_layer  # noqa: E402
from rulzllm.data import cutting, formats, history, template  # noqa: E402
from rulzllm.webui import data_page, inspect_view  # noqa: E402

LONG = {
    cutting.REFUSE_LONG: "Longer than the longest sample allowed",
    cutting.REFUSE_LONG_FIRST_TURN: "Longer than the longest sample allowed: not even the first answer fits",
    cutting.REFUSE_LONG_MIDDLE: "Longer than the longest sample allowed, even with the middle turns dropped",
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def _keep_modules():
    """NiceGUI's user simulation drops the rulzllm package on exit; this file runs before trainer tests that need it."""
    def ours():
        return [n for n in sys.modules if n == "rulzllm" or n.startswith("rulzllm.")]

    kept = {n: sys.modules[n] for n in ours()}
    yield
    for name in ours():
        del sys.modules[name]
    sys.modules.update(kept)


def test_length_reasons_name_no_settings_key_also_in_saved_checks():
    assert set(LONG) == set(cutting.LENGTH_REASONS)
    # a saved report and inspection hold the data layer's words
    report = {"total": {"refused": {key: 1 for key in LONG}}}
    assert {key: text for text, _n, key in data_page.report_numbers(report)["refused"]} == LONG
    index = {"sources": [], "samples": [], "report": report,
             "refused": [{"source": 0, "line": n, "document": None, "reason": key, "length": 9000}
                         for n, key in enumerate(LONG, 1)]}
    assert [r["reason"] for r in inspect_view.refused_and_cut(index)] == list(LONG.values())


def test_no_refusal_reason_shows_a_key():
    reasons = [v for module in (data_layer, cutting, formats, history, template) for k, v in vars(module).items()
               if k.startswith(("REFUSE_", "SKIP_", "OUT_")) and isinstance(v, str)]
    assert len(reasons) > 20
    for reason in reasons:
        assert "_" not in inspect_view.reason_text(reason), reason


def _progress(user):
    """(the siblings between the Run and the Progress card, the held-out tile's texts)."""
    elements = list(user.client.elements.values())
    title = next(e for e in elements if isinstance(e, ui.label) and e.text == "Progress")
    card = title
    while not isinstance(card, ui.card):
        card = card.parent_slot.parent
    siblings = card.parent_slot.children
    tile = next(e for e in card.descendants() if isinstance(e, ui.label) and e.text == "Held-out loss").parent_slot
    return siblings[1:siblings.index(card)], [c.text for c in tile.children if c.visible]


def _status(folder, **changes):
    path = folder / "status.json"
    status = {**json.loads(path.read_text(encoding="utf-8")), **changes}
    path.write_text(json.dumps(status), encoding="utf-8")


@pytest.mark.anyio
async def test_the_held_out_step_has_its_own_line_and_empty_boxes_take_no_room(env):
    env["state"].monitor_job = str(env["old"])
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("old-run")
        between, tile = _progress(user)
        assert tile == ["Held-out loss", "1.0200", "at step 10"]
        assert len(between) == 2 and not any(e.visible for e in between)
        _status(env["old"], state="stopped", stop_reason="STOP file", held_out=[])
        assert await wait_until(lambda: any(e.visible for e in _progress(user)[0]))
        between, tile = _progress(user)
        assert [e.visible for e in between] == [False, True]  # the note, no error banner
        assert tile == ["Held-out loss", "-"]
        _status(env["old"], state="failed", stop_reason=None, error="out of memory")
        assert await wait_until(lambda: [e.visible for e in _progress(user)[0]] == [True, False])


BOXES = """() => {
    const card = title => [...document.querySelectorAll('.rz-card-title')]
        .find(e => e.textContent.trim() === title).closest('.rulz-card').getBoundingClientRect();
    const run = card('Run'), progress = card('Progress'), memory = card('Memory');
    const tiles = [...document.querySelectorAll('.rz-metric')].filter(t => t.offsetParent);
    return {above: progress.top - run.bottom, below: memory.top - progress.bottom,
            tiles: tiles.map(t => Math.round(t.getBoundingClientRect().height)),
            values: tiles.map(t => Math.round(t.querySelector('.v').getBoundingClientRect().height)),
            hints: tiles.flatMap(t => [...t.querySelectorAll('.rz-hint')])
                .filter(h => h.offsetParent).map(h => [h.textContent, Math.round(h.getBoundingClientRect().height)])};
}"""


def test_in_a_browser_no_tile_wraps_and_no_band_stays(tmp_path):
    sync_api = pytest.importorskip("playwright.sync_api")
    run = tmp_path / "app" / "output" / "run"
    run.mkdir(parents=True)
    (run / "status.json").write_text(json.dumps({
        "state": "done", "step": 123456, "steps": 123456, "loss": 0.5, "avg_loss": 0.6, "lr": 1e-5, "grad_norm": 0.4,
        "losses": [[123456, 0.5]], "held_out": [[123456, 0.884]], "tokens_per_s": 540.0}), encoding="utf-8")
    server = Server(tmp_path)
    server.start()
    try:
        with sync_api.sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True)
            except sync_api.Error as e:
                pytest.skip(f"no Chromium for Playwright: {e}")
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto(f"{server.url}/monitor")
            page.wait_for_function("document.body.innerText.includes('Step 123456 of 123456')")
            for width in (1280, 1440, 1920):
                page.set_viewport_size({"width": width, "height": 900})
                page.wait_for_timeout(300)
                got = page.evaluate(BOXES)
                assert len(set(got["values"])) == 1 and got["values"][0] < 30, (width, got)  # one line each
                assert len(set(got["tiles"])) == 1, (width, got)
                assert [h[0] for h in got["hints"]] == ["at step 123456"] and got["hints"][0][1] < 25, (width, got)
                assert got["above"] == got["below"], (width, got)
            _status(run, stop_reason="STOP file")
            page.wait_for_function("document.body.innerText.includes('Stopped: STOP file')")
            _status(run, stop_reason=None)
            page.wait_for_function("!document.body.innerText.includes('Stopped: STOP file')")
            page.wait_for_timeout(300)
            got = page.evaluate(BOXES)
            assert got["above"] == got["below"], got
            browser.close()
    finally:
        server.stop()
