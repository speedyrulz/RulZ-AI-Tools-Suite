"""Open points of the 2026-12-30 UI audit: the browser's own ways out of unsaved settings ask first, a song's row
holds no button with checkboxes in it, and the trainer's messages name the fields as the Train page does."""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from test_webui_reuse import anyio_backend, env, one, simulate, wait_until  # noqa: E402, F401
import test_webui_fleet  # noqa: E402  (kept: a simulation drops modules, so a later import gives a new one)
from test_webui_fleet import FakeFleet, Holder, inst, open_fleet, setv  # noqa: E402
from test_webui_fleet import env as fleet_env, simulate as fleet_simulate  # noqa: E402, F401
from test_webui_fleet_hooks import make_train_env, sim_env  # noqa: E402, F401
from test_webui_fleet_hooks import simulate as hooks_simulate  # noqa: E402

from rulzmusic.webui import dataset_page, runconfig, theme, vastui  # noqa: E402

APP = Path(__file__).resolve().parents[1]

# runs the page's script against a stand-in window, then tries to leave after each step
GUARD_HARNESS = """
const listeners = [], socketListeners = {};
globalThis.window = { addEventListener: (name, fn) => listeners.push([name, fn]),
                      socket: { on: (name, fn) => { socketListeners[name] = fn; } } };
const asks = () => listeners.filter(([name]) => name === 'beforeunload')
  .some(([, fn]) => { let asked = false; fn({ preventDefault: () => { asked = true; } }); return asked; });
const out = [];
ON; out.push(asks());
OFF; out.push(asks());
ON; out.push(asks());
socketListeners.disconnect(); out.push(asks());
ON; out.push(asks());
console.log(JSON.stringify({ asks: out, listeners: listeners.length }));
"""


def test_the_browser_asks_only_with_unsaved_changes_and_not_after_a_lost_connection(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node.js")
    on, off = theme.UNSAVED_JS % "true", theme.UNSAVED_JS % "false"
    script = tmp_path / "guard.mjs"
    script.write_text(GUARD_HARNESS.replace("ON;", on + ";").replace("OFF;", off + ";"), encoding="utf-8")
    out = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    # a server that restarted reloads the page by itself: no question then, or nobody answers it and the page waits
    assert json.loads(out.stdout) == {"asks": [True, False, True, False, True], "listeners": 1}


@pytest.mark.anyio
async def test_the_settings_page_says_whether_it_has_unsaved_changes(env, monkeypatch):
    sent = []
    real = ui.run_javascript

    def run_javascript(code, *args, **kwargs):
        if "rzUnsaved" in code:
            sent.append(code.rsplit("window.rzUnsaved = ", 1)[1].startswith("true"))
        return real(code, *args, **kwargs)

    monkeypatch.setattr(ui, "run_javascript", run_javascript)

    async def said(value):
        assert await wait_until(lambda: sent and sent[-1] is value), sent

    async with simulate() as user:
        await user.open("/settings")
        await user.should_see("Model licence")
        await said(False)
        field = next(e for e in user.find(kind=ui.input).elements
                     if e._props.get("label") == "Output folder")  # noqa: SLF001
        saved = field.value
        field.set_value("somewhere else")
        await said(True)
        field.set_value(saved)  # typed back
        await said(False)
        field.set_value("somewhere else")
        await said(True)
        # the notifications card: its own button saves it, and Save writes the folders only
        user.find(kind=ui.button, content="Add channel").click()
        await said(True)
        url = next(e for e in user.find(kind=ui.input).elements if e._props.get("label") == "URL")  # noqa: SLF001
        url.set_value("https://ntfy.invalid/a-made-up-topic")
        user.find(kind=ui.button, content="Update channels").click()
        await user.should_see("Notification settings saved.")
        await said(True)  # the folder is still not saved
        field.set_value(saved)
        await said(False)
        switch = next(iter(user.find(kind=ui.switch, content="Enabled").elements))
        switch.set_value(False)
        await said(True)
        switch.set_value(True)
        await said(False)
        field.set_value("somewhere else")
        await said(True)
        user.find(kind=ui.button, content="Save").click()
        await user.should_see("Settings saved.")
        await said(False)


# ---------------------------------------------------------------- the real browser (skipped where Playwright is not)


def _free_port():
    if os.environ.get("RULZ_TEST_PORT"):
        return int(os.environ["RULZ_TEST_PORT"])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, tmp: Path):
        self.port, self.tmp, self.process = _free_port(), tmp, None
        self.url = f"http://127.0.0.1:{self.port}"

    def start(self):
        env = {**os.environ, "RULZMUSIC_APP_DIR": str(self.tmp / "app"), "APPDATA": str(self.tmp / "Roaming"),
               "LOCALAPPDATA": str(self.tmp / "Local"), "USERPROFILE": str(self.tmp), "HOME": str(self.tmp),
               "CUDA_VISIBLE_DEVICES": "-1", "RULZ_BACKGROUND": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        env.pop("NICEGUI_USER_SIMULATION", None)
        env.pop("PYTEST_CURRENT_TEST", None)  # NiceGUI would take the server for a test of its own
        with open(self.tmp / "server.log", "ab") as log:
            self.process = subprocess.Popen([sys.executable, str(APP / "webui.py"), "--port", str(self.port)],
                                            cwd=self.tmp, env=env, stdout=log, stderr=subprocess.STDOUT)
        end = time.time() + 60
        while time.time() < end:
            try:
                urllib.request.urlopen(f"{self.url}/settings", timeout=2).close()
                return
            except OSError:
                assert self.process.poll() is None, (self.tmp / "server.log").read_text(errors="replace")
                time.sleep(0.2)
        raise AssertionError("the WebUI did not start: " + (self.tmp / "server.log").read_text(errors="replace"))

    def stop(self):
        if self.process is not None:
            self.process.kill()
            self.process.wait(20)
            self.process = None


class Tabs:
    """Browser tabs on the Settings page that remember every question the browser asked."""

    def __init__(self, browser, server):
        self.context = browser.new_context()
        self.context.set_default_timeout(20000)
        self.server, self.asked, self.page = server, [], None
        self.pump = self.context.new_page()  # waits while the tab under test may be gone

    def open(self):
        if self.page is not None and not self.page.is_closed():
            self.page.close()
        self.page = self.context.new_page()
        self.page.on("dialog", lambda d: (self.asked.append(d.type), d.dismiss()))  # "stay on this page"
        self.page.goto(f"{self.server.url}/monitor")
        self.wait_connected()
        self.page.goto(f"{self.server.url}/settings")  # (so that Back has a page to go to)
        self.wait_connected()
        self.field.wait_for()
        return self.page

    def wait_connected(self):
        self.page.wait_for_function("() => window.socket && window.socket.connected && window.did_handshake")
        self.page.wait_for_timeout(300)

    @property
    def field(self):
        return self.page.get_by_label("Output folder")

    def type(self, text):
        """With the keyboard: the browser asks only on a page somebody has used."""
        self.field.click()
        self.page.keyboard.press("Control+A")
        self.page.keyboard.press("Delete")
        if text:
            self.page.keyboard.type(text)
        self.page.wait_for_timeout(700)

    def asks(self, how) -> bool:
        """Try to leave by `how`; True when the browser asked (the answer is to stay)."""
        before = len(self.asked)
        self.page.evaluate("window.stayed = true")
        how(self.page)
        end = time.time() + 4
        while time.time() < end and len(self.asked) == before and not self.page.is_closed():
            self.pump.wait_for_timeout(50)
        return len(self.asked) > before


def close(page):
    page.close(run_before_unload=True)


def reload(page):
    page.evaluate("setTimeout(() => location.reload(), 0)")


def back(page):
    page.evaluate("setTimeout(() => history.back(), 0)")


def test_in_a_browser_back_reload_and_close_ask_only_with_unsaved_changes(tmp_path):
    sync_api = pytest.importorskip("playwright.sync_api")
    server = Server(tmp_path)
    server.start()
    try:
        with sync_api.sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True)
            except sync_api.Error as e:
                pytest.skip(f"no Chromium for Playwright: {e}")
            tabs = Tabs(browser, server)

            tabs.open()
            tabs.field.click()
            tabs.page.keyboard.press("Tab")  # used, nothing changed
            assert not tabs.asks(close)

            for how in (close, reload, back):
                tabs.open()
                tabs.type("unsaved-folder")
                assert tabs.asks(how), how.__name__
                tabs.page.wait_for_timeout(300)
                assert tabs.page.url.endswith("/settings") and tabs.field.input_value() == "unsaved-folder"

            tabs.open()
            saved = tabs.field.input_value()
            tabs.type("unsaved-folder")
            tabs.type(saved)  # typed back
            assert not tabs.asks(close)

            tabs.open()
            tabs.type("kept-folder")
            tabs.page.get_by_role("button", name="Save").click()
            tabs.page.get_by_text("Settings saved.").wait_for()
            tabs.page.wait_for_timeout(300)
            assert not tabs.asks(close)

            tabs.open()
            tabs.type("unsaved-folder")
            before = len(tabs.asked)
            tabs.page.get_by_role("button", name="Monitor", exact=False).first.click()
            tabs.page.get_by_text("Discard your changes?").wait_for()  # the app's own question
            tabs.page.get_by_role("button", name="Discard").click()
            tabs.page.wait_for_url("**/monitor")
            assert len(tabs.asked) == before, "asked twice"

            # the notifications card, saved by its own button
            tabs.open()
            tabs.page.get_by_role("button", name="Add channel").click()
            tabs.page.get_by_label("URL").wait_for()
            tabs.page.wait_for_timeout(500)
            assert tabs.asks(close), "a channel that was added is not saved"
            tabs.page.get_by_label("URL").click()
            tabs.page.keyboard.type("https://ntfy.invalid/a-made-up-topic")
            tabs.page.wait_for_timeout(500)
            tabs.page.get_by_role("button", name="Update channels").click()
            tabs.page.get_by_text("Notification settings saved.").wait_for()
            tabs.page.wait_for_timeout(500)
            assert not tabs.asks(close)
            tabs.open()  # a tick of a saved channel
            tabs.page.get_by_text("Enabled", exact=True).click()
            tabs.page.wait_for_timeout(500)
            assert tabs.asks(close), "a switched channel is not saved"

            # a connection that drops and comes back: the page still knows
            tabs.open()
            tabs.type("unsaved-folder")
            tabs.page.evaluate("window.socket.io.engine.close()")
            tabs.page.wait_for_timeout(2500)
            tabs.wait_connected()
            assert tabs.asks(close)

            # a restarted server: NiceGUI reloads the page by itself, and nobody is there to answer a question
            tabs.open()
            saved = tabs.field.input_value()
            tabs.type("unsaved-folder")
            tabs.page.evaluate("window.oldPage = true")
            before = len(tabs.asked)
            server.stop()
            tabs.page.wait_for_timeout(1500)
            server.start()
            tabs.page.wait_for_function("() => window.oldPage === undefined", timeout=40000)
            tabs.wait_connected()
            assert len(tabs.asked) == before and tabs.field.input_value() == saved
            browser.close()
    finally:
        server.stop()


# ---------------------------------------------------------------- the trainer's own messages, in the page's words


@pytest.mark.parametrize("bad, shown", [
    ({"grad_accum": 0}, "Gradient accumulation must be >= 1"),
    ({"caption_dropout": 3}, "Caption dropout must be"),
    ({"ema_decay": 2}, "Weight average (EMA decay) must be"),
    ({"lr_scheduler": "x"}, "Scheduler must be one of"),
    ({"lr": -1}, "Learning rate must not be negative"),
    ({"family": "stableaudio3", "variant": "medium-base", "max_seconds": 9999}, "Crop length for medium-base must be"),
])
def test_a_config_message_names_the_fields_as_the_train_page_does(tmp_path, bad, shown):
    cfg_form = {**runconfig.form_defaults(str(tmp_path), str(tmp_path)), "name": "n", **bad}
    errors, cfg = runconfig.validate(cfg_form)
    assert any(shown in e for e in errors), errors
    assert not any(key in e for e in errors
                   for key in ("grad_accum", "caption_dropout", "ema_decay", "lr_scheduler", "max_seconds")), errors
    if cfg is not None:  # the raised text is as it was: the queue file and the logs have it too
        raw = runconfig.validate_config(cfg)
        assert raw and not any(shown in e for e in raw), raw


def test_folders_file_keys_and_prose_stay_as_they_are():
    for text in ("The dataset folder C:/songs/max_seconds does not exist.",
                 r"Dataset folder not found: C:\my grad_accum data", r"not found: \\pc\my max_seconds set",
                 "not found: /workspace/my batch_size set", "trim of grad_accum.wav: too short",
                 "unknown model keys: max_seconds", "steps must be at least 1", "lr_scheduler_old is kept"):
        assert runconfig.plain_keys(text) == text
    assert runconfig.plain_keys("yue2 trains with batch_size 1; raise grad_accum instead") == \
        "YuE2 trains with batch size 1; raise Gradient accumulation instead"


@pytest.mark.anyio
async def test_a_queued_run_says_what_is_wrong_in_the_pages_words(env):
    st = env["state"]
    cfg = runconfig.to_config({**runconfig.form_defaults(str(env["out"]), str(env["ds"])), "name": "waits"})
    st.queue.add(cfg)
    with st.queue._edit() as data:  # noqa: SLF001 (as a start that was refused leaves it)
        data["items"][0].update(state="failed", note="grad_accum must be >= 1")
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Gradient accumulation must be >= 1", retries=30)
        await user.should_not_see("grad_accum")


# ---------------------------------------------------------------- a song's row holds no button with checkboxes in it

ROW_HARNESS = """
const head = { contains: (t) => t.inHead };
const root = { querySelector: () => head };
const target = (inHead, on) => ({ inHead, closest: (selector) => (on && selector.includes(on) ? {} : null) });
let emitted = 0;
const emit = () => emitted++;
const click = CLICK;
const out = [];
for (const t of [target(true), target(true, '.q-checkbox'), target(true, '.q-item__section--side'), target(false)]) {
  emitted = 0; click({ currentTarget: root, target: t }); out.push(emitted);
}
console.log(JSON.stringify(out));
"""


def test_a_click_on_the_row_opens_it_but_not_one_on_its_checkbox_or_arrow(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node.js")
    script = tmp_path / "row.mjs"
    script.write_text(ROW_HARNESS.replace("CLICK", dataset_page.ROW_CLICK), encoding="utf-8")
    out = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == [1, 0, 0, 0]


def test_in_a_browser_a_songs_checkboxes_are_not_inside_a_button(tmp_path):
    sync_api = pytest.importorskip("playwright.sync_api")
    songs = tmp_path / "songs"
    songs.mkdir()
    for name in ("first.wav", "it's the second.wav"):
        with wave.open(str(songs / name), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(bytes(16000))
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
            page = browser.new_page()
            page.set_default_timeout(20000)
            page.goto(f"{server.url}/dataset")
            rows = page.locator(".rz-song")
            rows.nth(1).wait_for()
            page.wait_for_timeout(700)
            assert page.locator("[role=button] [role=checkbox]").count() == 0
            arrow = page.get_by_role("button", name="Details of it's the second.wav")
            body = rows.nth(1).locator(".q-expansion-item__content")

            def opened(want):
                page.wait_for_timeout(900)
                assert body.is_visible() is want

            rows.nth(1).get_by_text("it's the second.wav", exact=True).click()
            opened(True)
            rows.nth(1).get_by_text("it's the second.wav", exact=True).first.click()
            opened(False)
            rows.nth(1).get_by_text("Held out", exact=True).click()
            opened(False)
            rows.nth(1).get_by_role("checkbox", name="Held out").focus()
            page.keyboard.press("Enter")
            opened(False)
            arrow.focus()
            page.keyboard.press("Enter")
            opened(True)
            page.keyboard.press("Space")
            opened(False)
            arrow.click()
            opened(True)
            browser.close()
    finally:
        server.stop()


# ---------------------------------------------------------------- the same words on a race and on the Fleet tab


def test_the_key_with_no_field_is_said_in_words():
    assert runconfig.plain_keys("alpha, max_seconds and cache_max_seconds must be above 0") == \
        "alpha, Crop length and cache length must be above 0"


@pytest.mark.anyio
async def test_a_race_that_cannot_be_sent_says_why_in_the_pages_words(sim_env):
    make_train_env(sim_env, **{**runconfig.HEARTMULA_DEFAULTS, "family": "heartmula", "variant": "3b"}, race_setting="max_seconds",
                   race_values="10, 99999")
    vastui.SERVICES.install(market=SimpleNamespace(prefs=lambda: {}),
                            manager=SimpleNamespace(instances=lambda: [], sends=lambda: []), has_key=True)
    async with hooks_simulate() as user:
        await user.open("/train")
        user.find(marker="run-on-vast").click()
        await user.should_see("Send to vast.ai", retries=40)
        user.find(kind=ui.button, content="Send to vast.ai").click()
        await user.should_see("Crop length must be at most 600", retries=40)
        await user.should_not_see("max_seconds must")  # (the YAML preview has the key)


@pytest.mark.anyio
async def test_a_refused_fleet_plan_says_why_in_the_pages_words(fleet_env):
    fleet = Holder.fleet = FakeFleet([inst(5)], [], root=fleet_env.tmp)
    Holder.plan_result = {"config": {}, "push": [], "changes": [], "licence_line": "",
                          "refused": "max_seconds must be at most 600"}
    async with fleet_simulate() as user:
        await open_fleet(user)
        await user.should_see("Add a run", retries=30)
        setv(user, "fleet-add-job", "long-run")
        user.find(marker="fleet-add-submit").click()
        await user.should_see("Crop length must be at most 600", retries=30)
        await user.should_not_see("max_seconds")
        assert not fleet.calls("enqueue")


@pytest.mark.anyio
async def test_a_fleet_race_that_cannot_be_planned_says_why_in_the_pages_words(fleet_env, monkeypatch):
    Holder.fleet = FakeFleet([inst(5)], [], root=fleet_env.tmp)

    def refuse(*args, **kwargs):
        raise ValueError("max_seconds must be at most 600")

    monkeypatch.setattr(test_webui_fleet.fleet_page, "build_race_spec", refuse)  # the module its test page builds
    async with fleet_simulate() as user:
        await open_fleet(user)
        await user.should_see("Add a run", retries=30)
        setv(user, "fleet-add-job", "mix")
        setv(user, "fleet-race-values", "8, 16")
        user.find(marker="fleet-add-submit").click()
        await user.should_see("Crop length must be at most 600", retries=30)
        await user.should_not_see("max_seconds")
        assert not Holder.planned
