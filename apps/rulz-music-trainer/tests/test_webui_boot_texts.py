"""What the send dialog and the rent dialog (rulzmusic/webui/vastui.py) say about the machine's own start-up timer. The
sentences are scripts/vast/rulz_boot.py's (compared with it here, never typed again); Market's two questions
(boot_timer_problem, boot_timer_of) are fakes set on the test's market, so nothing rents, starts or touches the network or
a GPU.

Ported from RulZ AI Trainer 4.153.0 tests/test_app_boot_texts.py, its part about the classic pages (this app has no
other ones). MT: an instance of RulZ AI Trainer, and the send dialog drawn on a real (simulated) page."""
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

import rulz_boot as boot  # noqa: E402
import rulz_files  # noqa: E402
import rulz_market as mk  # noqa: E402

pytest.importorskip("nicegui")
pytest.importorskip("psutil")
pytest.importorskip("soundfile")

from test_webui_vast import anyio_backend, plan, sim_env, simulate  # noqa: E402,F401  (fixtures too)

START_SECRET = "export HF_TOKEN=hf_QQsentinelOnstartSecret99887766 && ./run-secret-thing.sh"
TEMPLATE = {"hash_id": "tpl1", "id": 7, "name": "RulZ Music Trainer", "current": True, "onstart": START_SECRET}


class Item:
    def __init__(self, kind, text):
        self.kind, self.text, self.cls = kind, text, ""

    def classes(self, c):
        self.cls = c
        return self


class Page:
    """A stand-in for the bits of nicegui's `ui` the timer's line uses: it records what is drawn."""

    def __init__(self):
        self.items = []

    def label(self, text=""):
        self.items.append(Item("label", text))
        return self.items[-1]

    def icon(self, name):
        self.items.append(Item("icon", name))
        return self.items[-1]

    def row(self):
        return Row(self)

    def clear(self):
        self.items.clear()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def texts(self):
        return [i.text for i in self.items if i.kind == "label"]


class Row(Page):
    def __init__(self, page):
        super().__init__()
        self.items = page.items

    def classes(self, c):
        return self


@pytest.fixture
def d(monkeypatch):
    """The send dialog's timer part over a fake page: the real methods, nothing else of the dialog."""
    from rulzmusic.webui import vastui as v

    page, market, asked = Page(), SimpleNamespace(), []

    async def io_bound(fn, *args):
        asked.append((fn.__name__ if hasattr(fn, "__name__") else "fn", args))
        return fn(*args)

    monkeypatch.setattr(v, "run", SimpleNamespace(io_bound=io_bound))
    monkeypatch.setattr(v, "ui", page)
    modules = {"rulz_boot": boot, "rulz_files": rulz_files}
    dlg = SimpleNamespace(vast=SimpleNamespace(services=SimpleNamespace(module=modules.get, get_market=lambda: market)),
                          target=None, after="stop", idle=60, boot_key=None, boot_info=None, boot_box=page,
                          dlg=SimpleNamespace(is_deleted=False), closed=False)
    for name in ("boot_target_key", "boot_line", "paint_boot", "load_boot", "live", "rt", "set_idle"):
        setattr(dlg, name, (lambda n: lambda *a: getattr(v.SendDialog, n)(dlg, *a))(name))
    dlg.market, dlg.page, dlg.asked, dlg.v, dlg.modules = market, page, asked, v, modules
    return dlg


def rent_pick(template=TEMPLATE):
    return {"kind": "rent", "pick": {"offer": None, "filters": {}, "template": template, "disk": 200, "bid": None}}


def run_load(d):
    asyncio.run(d.load_boot())


def test_a_rent_with_a_timer_follows_the_idle_minutes_and_the_after_choice(d):
    d.market.boot_timer_problem = lambda template: ""
    d.target = rent_pick()
    run_load(d)
    for idle in (10, 30, 45, 200):
        d.set_idle(SimpleNamespace(value=idle))
        assert d.page.texts() == [boot.covered_text(boot.wait_minutes(idle))]
        assert d.page.items[0].cls == "rz-hint"
    d.after = "leave"
    d.paint_boot()
    assert d.page.texts() == [boot.LEAVE_TEXT]
    d.after = "destroy"
    d.paint_boot()
    assert d.page.texts() == [boot.covered_text(boot.wait_minutes(200))]
    assert d.asked == [("<lambda>", (TEMPLATE,))]  # (one question, off the page's thread, with the picked template)


def test_a_rent_that_cannot_have_the_timer_warns_with_a_word_and_an_icon(d):
    d.market.boot_timer_problem = lambda template: "Its start command is longer than vast.ai allows."
    d.target = rent_pick()
    run_load(d)
    assert d.page.texts() == ["No start-up timer",
                              boot.uncovered_text("Its start command is longer than vast.ai allows.")]
    assert [i.kind for i in d.page.items] == ["icon", "label", "label"] and d.page.items[0].text == "warning"


@pytest.mark.parametrize("how", ["missing", "raises", "no sentence"])
def test_a_rent_that_could_not_be_checked_says_so(d, how):
    if how == "raises":
        def boom(template):
            raise mk.MarketError("network", "x")

        d.market.boot_timer_problem = boom
    elif how == "no sentence":
        d.market.boot_timer_problem = lambda template: None
    d.target = rent_pick(None)
    run_load(d)
    assert d.page.texts() == ["No start-up timer", boot.uncovered_text(d.v.BOOT_UNCHECKED)]


@pytest.mark.parametrize("with_files", [True, False])
def test_a_token_in_the_sentence_is_never_shown(d, with_files):
    if not with_files:
        del d.modules["rulz_files"]
    d.market.boot_timer_problem = lambda template: f"It says {START_SECRET} https://a.b/c?key=1"
    d.target = rent_pick()
    run_load(d)
    text = " ".join(d.page.texts())
    assert "hf_QQ" not in text and "a.b" not in text and boot.NO_TIMER_TEXT in text
    assert (d.v.BOOT_UNCHECKED in text) is not with_files


def test_a_stopped_instance_says_its_own_minutes_or_the_no_timer_text(d):
    d.target = {"kind": "instance", "row": {"id": 2, "status": "exited", "ours": True}}
    d.market.boot_timer_of = lambda iid: {"minutes": 45, "state": "set", "why": ""}
    for idle in (10, 600):
        d.idle = idle
        run_load(d)
        assert d.page.texts() == [boot.covered_text(45)]  # (its minutes: the dialog's idle field does not change it)
    for state in ("missing", "unknown", "uncovered", "off"):
        d.market.boot_timer_of = lambda iid, state=state: {"minutes": 45, "state": state, "why": ""}
        run_load(d)
        assert d.page.texts() == ["No start-up timer", boot.NO_TIMER_TEXT]
    del d.market.boot_timer_of
    run_load(d)
    assert d.page.texts() == ["No start-up timer", boot.NO_TIMER_TEXT]


def test_a_running_instance_says_nothing_for_stop_and_the_leave_text_for_leave(d):
    d.target = {"kind": "instance", "row": {"id": 1, "status": "running", "ours": True}}
    d.market.boot_timer_of = lambda iid: pytest.fail("asked about a running instance")
    run_load(d)
    assert d.page.texts() == []
    d.after = "leave"
    d.paint_boot()
    assert d.page.texts() == [boot.LEAVE_TEXT]
    d.target = None
    d.paint_boot()
    assert d.page.texts() == []


@pytest.mark.parametrize("status", ["running", "exited"])
def test_the_other_apps_instance_is_not_said_to_be_left_alone_by_everything(d, status):
    """MT: RulZ AI Trainer may have a timer or a watchdog there, so "nothing stops this machine" could be untrue."""
    d.market.boot_timer_of = lambda iid: None
    d.target = {"kind": "instance", "row": {"id": 1, "status": status, "rt": True}}
    d.after = "leave"
    run_load(d)
    assert d.page.texts() == [d.v.RT_TIMER_NOTE] and boot.LEAVE_TEXT not in d.v.RT_TIMER_NOTE
    assert d.v.RT_APP in d.v.RT_TIMER_NOTE


def test_an_answer_for_another_target_is_not_shown(d):
    d.market.boot_timer_problem = lambda template: ""
    d.target = rent_pick()
    run_load(d)
    assert d.page.texts()
    d.target = rent_pick({**TEMPLATE, "hash_id": "tpl2"})  # (another template picked: its answer is still to come)
    d.paint_boot()
    assert d.page.texts() == []


def test_without_the_timers_module_nothing_is_said_and_nothing_breaks(d):
    del d.modules["rulz_boot"]
    d.target = rent_pick()
    run_load(d)
    assert d.page.texts() == []


def test_the_rent_dialog_without_a_run_says_the_leave_text_and_the_send_dialogs_pick_does_not():
    from rulzmusic.webui import vastui as v

    src = Path(v.__file__).read_text(encoding="utf-8")
    block = src.split("            if not pick:\n                ui.label(\"It keeps billing")[1].split("summary = ui.element")[0]
    assert 'self.services.module("rulz_boot")' in block and "LEAVE_TEXT" in block


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["timer", "no timer", "running", "other app"])
async def test_the_send_dialog_on_a_page_shows_the_line_of_the_picked_instance(sim_env, monkeypatch, kind):  # noqa: F811
    from rulzmusic.webui import vastui as v

    sim_env["state"].form.update(dataset=str(sim_env["ds"]), output_root=str(sim_env["app"] / "output"), name="boot-send")
    stopped = kind in ("timer", "no timer")
    row = {"id": 77, "status": "exited" if stopped else "running", "gpu_name": "RTX 4090", "num_gpus": 1,
           "per_hour": 0.45, "dph_total": 0.45, "is_rulz": True, "ours": kind != "other app", "rt": kind == "other app",
           "selectable": True, "install": False, "sends": []}

    class FakeMgr:
        def preview(self, config, root, gpus=1):
            return plan(datasets=[{"name": "ds", "files": 1, "bytes": 1000}])

        def instances(self):
            return [row]

        def sends(self):
            return []

    class FakeMkt:
        def prefs(self):
            return {"after": "stop", "idle_minutes": 60}

        def boot_timer_of(self, iid):
            assert iid == 77 and stopped
            return {"minutes": 45, "state": "set", "why": ""} if kind == "timer" else None

    monkeypatch.setattr(v.VastUI, "guard_local", lambda self: True)
    v.SERVICES.install(market=FakeMkt(), manager=FakeMgr(), has_key=True)
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="run-on-vast").click()
        await user.should_see("Send to vast.ai", retries=30)
        user.find(content="Send to vast.ai").click()
        await user.should_see("#77", retries=40)
        user.find(marker="vast-instance-77").click()
        if kind == "timer":
            await user.should_see(boot.covered_text(45), retries=40)
        elif kind == "no timer":
            await user.should_see(boot.NO_TIMER_TEXT, retries=40)
            await user.should_see("No start-up timer", retries=40)
        elif kind == "other app":
            await user.should_see(v.RT_TIMER_NOTE, retries=40)
            await user.should_not_see(boot.LEAVE_TEXT)
        else:
            await asyncio.sleep(0.5)
            await user.should_not_see("start-up timer")
            await user.should_not_see("has its own timer")
