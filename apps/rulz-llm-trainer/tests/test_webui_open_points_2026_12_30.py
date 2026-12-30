# Named test_webui_*: NiceGUI's user_simulation drops the rulzllm package from sys.modules on exit (see test_webui_audit.py).
"""Unsaved settings and the browser's own ways out of the page: Back, a reload and a closed tab ask first."""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from test_webui_queue_pages import app, simulate, wait_until  # noqa: E402, F401

from rulzllm.webui import theme  # noqa: E402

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


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_the_settings_page_says_whether_it_has_unsaved_changes(app, monkeypatch):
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
        await user.should_see("GGUF export")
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
        env = {**os.environ, "RULZLLM_APP_DIR": str(self.tmp / "app"), "APPDATA": str(self.tmp / "Roaming"),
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
        self.page.goto(f"{self.server.url}/data")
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
            tabs.page.get_by_role("button", name="Data", exact=False).first.click()
            tabs.page.get_by_text("Discard your changes?").wait_for()  # the app's own question
            tabs.page.get_by_role("button", name="Discard").click()
            tabs.page.wait_for_url("**/data")
            assert len(tabs.asked) == before, "asked twice"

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
