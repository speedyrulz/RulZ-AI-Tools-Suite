"""Small flaws of 2026-12-31: the Songs table cut ordinary file names while other columns had room to spare."""
import json
import wave

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from test_audit_webui import anyio_backend, env, make_dataset, simulate  # noqa: E402,F401
from test_open_points_2026_12_30 import Server  # noqa: E402

PLAIN = "corner-store-glow.wav"
NAME_28 = "abcdefghij-klmnopqrst-uv.wav"
LONG = "a-very-long-song-name-that-goes-on-final-take-02.wav"

# per row: whether anything in the File cell is cut, where the name's end is, and how the row lines up
MEASURE = """() => {
  const x = e => Math.round(e.getBoundingClientRect().x);
  const head = [...document.querySelector('.rz-song-cols').children].map(x);
  return [...document.querySelectorAll('.rz-song')].map(row => {
    const cells = [...row.querySelector('.rz-song-head').children];
    const name = cells[0], box = name.getBoundingClientRect(), end = (name.lastElementChild || name);
    // the widest note a row can have in Prepared
    cells[5].innerHTML = '<div class="row items-center gap-1 no-wrap"><i class="q-icon">.</i><div>12 suggestions</div></div>';
    const label = cells[7].querySelector('.q-checkbox__label').getBoundingClientRect();
    return {name: name.textContent,
            cut: [name, ...name.children].some(e => e.scrollWidth > e.clientWidth),
            endShown: end.getBoundingClientRect().right <= box.right + 0.5 && box.width > 0,
            endText: end.textContent,
            columns: cells.map(x).every((v, i) => Math.abs(v - head[i] - (x(name) - head[0])) <= 1),
            noteFits: cells[5].firstElementChild.scrollWidth <= cells[5].clientWidth,
            clearOfArrow: label.right <= row.querySelector('.q-item__section--side').getBoundingClientRect().left};
  });
}"""


def test_in_a_browser_the_songs_table_keeps_file_names_whole(tmp_path):
    sync_api = pytest.importorskip("playwright.sync_api")
    songs = tmp_path / "songs"
    songs.mkdir()
    for name in (LONG, NAME_28, PLAIN):
        with wave.open(str(songs / name), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(bytes(16000))
        (songs / name).with_suffix(".caption.txt").write_text("a long caption " * 40, encoding="utf-8")
        (songs / name).with_suffix(".json").write_text(json.dumps({"bpm": 178, "keyscale": "C# minor"}),
                                                       encoding="utf-8")
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / ".webui_settings.json").write_text(json.dumps({"dataset_dir": str(songs)}), encoding="utf-8")
    server = Server(tmp_path)
    server.start()
    try:
        with sync_api.sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True)
            except sync_api.Error as e:
                pytest.skip(f"no Chromium for Playwright: {e}")
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.set_default_timeout(20000)
            page.goto(f"{server.url}/dataset")
            page.locator(".rz-song").nth(2).wait_for()
            page.wait_for_timeout(700)

            for width in (1280, 1440, 1600, 1920, 960):
                page.set_viewport_size({"width": width, "height": 900})
                page.wait_for_timeout(300)
                rows = {r["name"]: r for r in page.evaluate(MEASURE)}
                assert set(rows) == {LONG, NAME_28, PLAIN}, width
                assert not rows[PLAIN]["cut"], width
                if width >= 1280:
                    assert not rows[NAME_28]["cut"], width
                assert rows[LONG]["cut"], width
                for row in rows.values():
                    assert row["endShown"] and row["endText"].endswith(".wav"), (width, row)
                    assert row["columns"] and row["noteFits"] and row["clearOfArrow"], (width, row)

            # the whole of a shortened name: under the pointer, and for the keyboard on the row's arrow
            page.set_viewport_size({"width": 1280, "height": 900})
            tip = page.locator(".q-tooltip")
            page.get_by_text(LONG[:10]).first.hover()
            tip.get_by_text(LONG, exact=True).wait_for()
            page.mouse.move(0, 0)
            tip.wait_for(state="detached")
            arrow = page.get_by_role("button", name=f"Details of {LONG}")
            arrow.focus()
            page.keyboard.press("Shift+Tab")
            page.keyboard.press("Tab")
            tip.get_by_text(LONG, exact=True).wait_for()
            page.keyboard.press("Tab")
            tip.wait_for(state="detached")
            browser.close()
    finally:
        server.stop()


# the same without a browser (CI has none): what the File cell of a long and of a short name is made of
@pytest.mark.anyio
async def test_a_long_name_keeps_its_end_and_has_the_whole_of_it_in_a_tooltip(env):
    ds = make_dataset(env["tmp"] / "ds", names=(LONG[:-4], "one"))
    env["state"].dataset_dir = str(ds)
    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("one.wav", retries=50)
        assert [e.text for e in user.find(kind=ui.tooltip).elements if e.text.endswith(".wav")] == [LONG]
        tip = next(e for e in user.find(kind=ui.tooltip).elements if e.text == LONG)
        head, end = (e.text for e in tip.parent_slot.parent if isinstance(e, ui.label))
        assert head + end == LONG and end.endswith(".wav") and len(end) < 16
