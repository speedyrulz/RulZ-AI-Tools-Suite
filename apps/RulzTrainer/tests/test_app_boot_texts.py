"""What the send dialog and the rent dialog say about the machine's own start-up timer (docs/vast-send-contract.md
section 14), through the routes of the new UI: the send preview's `after.timer` and the rent preview's `no_timer_note`.
The sentences are scripts/vast/rulz_boot.py's (compared with it here, never typed again); Market's two questions
(boot_timer_problem, boot_timer_of) are fakes set on the test's market, so nothing rents, starts or touches the network or
a GPU. Checked: each case of the contract, the text that follows the idle minutes (the page puts max(floor, idle) where
{minutes} stands), a market that lacks the questions or raises, and that nothing of a template but what its own sentence
says reaches an answer."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

import rulz_boot as boot  # noqa: E402
import rulz_market as mk  # noqa: E402
from test_app_send_routes import App, offer_row, preview  # noqa: E402
from test_app_vast_routes import App as VastApp, search  # noqa: E402
from test_app_vast_routes import machines_file, no_presses_in_flight  # noqa: E402,F401  (autouse fixtures)

from rulztrainer.app import sendroutes, vastroutes  # noqa: E402

START_SECRET = "export HF_TOKEN=hf_QQsentinelOnstartSecret99887766 && ./run-secret-thing.sh"
ENV_SECRET = "-e API_PASSPHRASE=correct-horse-battery-staple-9981"
TEMPLATE = {"hash_id": "tpl1", "id": 7, "name": "RulZ AI Trainer", "current": True, "onstart": START_SECRET,
            "env": ENV_SECRET}
RENT = {"kind": "rent", "offer_id": 100}


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return App(tmp_path, monkeypatch)


def rent_offer(a, template=TEMPLATE, price=0.9):
    o = mk.parse_offer(offer_row(100, dph_total=price, num_gpus=1), "ask")
    a.offers.put([o], mk.clean_filters({**mk.default_filters(), "disk": 200}), template)
    return o


def stopped_instance(a, iid=2, **kw):
    a.w.market.rows[iid] = {**a.w.market.rows[1], "id": iid, "status": "exited", "actual_status": "exited",
                            "billing": False, **kw}


def timer_of(p):
    t = p["after"]["timer"]
    assert t["floor"] == boot.WAIT_FLOOR and t["leave"] == boot.LEAVE_TEXT
    return t


def at(armed, n):
    """The line the page shows for n minutes (the page's rule: max(floor, idle) goes where {minutes} stands)."""
    return armed["text"].replace("{minutes}", str(max(boot.WAIT_FLOOR, n))) if armed["follows_idle"] else armed["text"]


# ---------------------------------------------------------------- 1. rent, stop or destroy


def test_a_rent_whose_template_takes_the_timer_says_the_covered_text_for_the_idle_minutes(app):
    rent_offer(app)
    asked = []
    app.w.market.boot_timer_problem = lambda template: asked.append(template) or ""
    t = timer_of(preview(app, RENT))
    assert asked == [TEMPLATE]  # (asked once, with the search's template: Market reads what it needs from it)
    armed = t["armed"]
    assert armed["warn"] is False and armed["follows_idle"] is True and "{minutes}" in armed["text"]
    for idle in (10, 29, 30, 45, 60, 200, 1440):
        assert at(armed, idle) == boot.covered_text(boot.wait_minutes(idle)), idle


def test_a_template_that_cannot_take_the_timer_says_why_and_the_no_timer_text(app):
    rent_offer(app)
    app.w.market.boot_timer_problem = lambda template: "Its start command is longer than vast.ai allows."
    armed = timer_of(preview(app, RENT))["armed"]
    assert armed == {"text": boot.uncovered_text("Its start command is longer than vast.ai allows."), "warn": True,
                     "follows_idle": False}
    assert boot.NO_TIMER_TEXT in armed["text"]


@pytest.mark.parametrize("how", ["raises", "missing", "not a sentence"])
def test_a_template_that_could_not_be_checked_says_so_and_the_no_timer_text(app, how):
    rent_offer(app)
    if how == "raises":
        def boom(template):
            raise mk.MarketError("network", "The templates could not be read.")

        app.w.market.boot_timer_problem = boom
    elif how == "not a sentence":
        app.w.market.boot_timer_problem = lambda template: None
    armed = timer_of(preview(app, RENT))["armed"]
    assert armed["text"] == boot.uncovered_text("The start-up timer of this template could not be checked.")
    assert armed["warn"] is True and armed["follows_idle"] is False


def test_the_answer_is_the_same_for_a_builtin_template_and_asks_with_none(app):
    rent_offer(app, template=None)
    asked = []
    app.w.market.boot_timer_problem = lambda template: asked.append(template) or ""
    assert timer_of(preview(app, RENT))["armed"]["follows_idle"] is True and asked == [None]


# ---------------------------------------------------------------- 2. leave


def test_leave_says_the_leave_text_for_a_rent_a_stopped_instance_and_a_running_one(app):
    rent_offer(app)
    stopped_instance(app)
    app.w.market.boot_timer_problem = lambda template: ""
    for target in (RENT, {"kind": "instance", "id": 2}, {"kind": "instance", "id": 1}):
        assert timer_of(preview(app, target))["leave"] == boot.LEAVE_TEXT, target


# ---------------------------------------------------------------- 3. a stopped instance that gets started


def test_a_stopped_instance_whose_rental_has_the_timer_says_its_minutes_not_the_dialogs(app):
    stopped_instance(app)
    asked = []
    app.w.market.boot_timer_of = lambda iid: asked.append(iid) or {"minutes": 45, "state": "set", "why": ""}
    t = timer_of(preview(app, {"kind": "instance", "id": 2}))
    assert asked == [2]
    assert t["armed"] == {"text": boot.covered_text(45), "warn": False, "follows_idle": False}


@pytest.mark.parametrize("answer", [{"minutes": 45, "state": "missing", "why": "x"},
                                    {"minutes": None, "state": "unknown", "why": ""},
                                    {"minutes": 45, "state": "uncovered", "why": "too long"}, None, "nonsense",
                                    {"state": "set", "minutes": "soon"}])
def test_a_stopped_instance_without_a_known_timer_says_the_no_timer_text(app, answer):
    stopped_instance(app)
    app.w.market.boot_timer_of = lambda iid: answer
    assert timer_of(preview(app, {"kind": "instance", "id": 2}))["armed"] == {
        "text": boot.NO_TIMER_TEXT, "warn": True, "follows_idle": False}


def test_a_stopped_instance_whose_market_cannot_say_or_raises_gets_the_no_timer_text(app):
    stopped_instance(app)
    assert timer_of(preview(app, {"kind": "instance", "id": 2}))["armed"]["text"] == boot.NO_TIMER_TEXT  # (no method)

    def boom(iid):
        raise mk.MarketError("network", "x")

    app.w.market.boot_timer_of = boom
    assert timer_of(preview(app, {"kind": "instance", "id": 2}))["armed"]["text"] == boot.NO_TIMER_TEXT


# ---------------------------------------------------------------- 4. an instance that runs already


def test_a_running_instance_has_no_line_for_stop_or_destroy_and_asks_nothing(app):
    asked = []
    app.w.market.boot_timer_of = lambda iid: asked.append(iid)
    app.w.market.boot_timer_problem = lambda template: asked.append(template)
    t = timer_of(preview(app, {"kind": "instance", "id": 1}))
    assert t["armed"] is None and asked == []


# ---------------------------------------------------------------- nothing of a template reaches the page, and the dialogs work without

def test_nothing_of_a_template_but_what_its_sentence_says_reaches_an_answer(app):
    rent_offer(app)
    # a market that wrongly quotes the start command in its sentence: the answer's text filter takes the token out
    app.w.market.boot_timer_problem = lambda template: f"Its start command is too long: {template['onstart']}"
    text = json.dumps(preview(app, RENT))
    assert "hf_QQsentinelOnstartSecret99887766" not in text and "correct-horse-battery-staple-9981" not in text
    assert '"onstart"' not in text and "API_PASSPHRASE" not in text
    app.w.market.boot_timer_problem = lambda template: ""
    text = json.dumps(preview(app, RENT))
    for secret in ("hf_QQsentinelOnstartSecret99887766", "correct-horse-battery-staple-9981", "run-secret-thing",
                   "onstart", "API_PASSPHRASE"):
        assert secret not in text, secret


def test_without_rulz_boot_the_dialogs_say_nothing_about_the_timer_and_still_work(app, monkeypatch):
    rent_offer(app)
    monkeypatch.setattr(sendroutes, "boot_module", lambda: None)
    p = preview(app, RENT)
    assert p["after"]["timer"] is None and p["can_send"] is True and p["after"]["default"] == "stop"


def test_a_preview_without_a_target_has_no_timer(app):
    assert preview(app)["after"]["timer"] is None


# ---------------------------------------------------------------- 5. the rent dialog of the Rent GPUs tab


def test_the_rent_dialog_without_a_run_says_the_leave_text(tmp_path, monkeypatch):
    w = VastApp(tmp_path, monkeypatch)
    search(w)
    pre = w.client.post("/api/v1/vast/rent/preview", json={"offer_id": 100})
    assert pre.status_code == 200
    assert pre.json()["no_timer_note"] == boot.LEAVE_TEXT
    assert pre.json()["billing_note"] == "It keeps billing until you stop or destroy it."
    monkeypatch.setattr(vastroutes, "boot_module", lambda: None)
    assert w.client.post("/api/v1/vast/rent/preview", json={"offer_id": 100}).json()["no_timer_note"] is None


# ---------------------------------------------------------------- the classic pages (vastui.py)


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
        return Box(self)

    def clear(self):
        self.items.clear()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def texts(self):
        return [i.text for i in self.items if i.kind == "label"]


class Box(Page):
    def __init__(self, page):
        super().__init__()
        self.items = page.items

    def classes(self, c):
        return self


@pytest.fixture
def classic(monkeypatch):
    pytest.importorskip("nicegui")
    pytest.importorskip("psutil")
    from types import SimpleNamespace

    from rulztrainer import vastui as v

    page = Page()
    market = SimpleNamespace()
    asked = []

    async def io_bound(fn, *args):
        asked.append((fn.__name__ if hasattr(fn, "__name__") else "fn", args))
        return fn(*args)

    monkeypatch.setattr(v, "run", SimpleNamespace(io_bound=io_bound))
    monkeypatch.setattr(v, "ui", page)
    dlg = SimpleNamespace(vast=SimpleNamespace(services=SimpleNamespace(module=lambda n: boot,
                                                                         get_market=lambda: market)),
                          target=None, after="stop", idle=60, boot_key=None, boot_info=None, boot_box=page,
                          dlg=SimpleNamespace(is_deleted=False), closed=False)
    for name in ("boot_target_key", "boot_line", "paint_boot", "load_boot", "live"):
        setattr(dlg, name, (lambda n: lambda *a: getattr(v.SendDialog, n)(dlg, *a))(name))
    dlg.market, dlg.page, dlg.asked, dlg.v = market, page, asked, v
    return dlg


def rent_pick(template=TEMPLATE):
    return {"kind": "rent", "pick": {"offer": None, "filters": {}, "template": template, "disk": 200, "bid": None}}


def run_load(d):
    import asyncio

    asyncio.run(d.load_boot())


def test_classic_rent_with_a_timer_follows_the_idle_minutes_and_the_after_choice(classic):
    d = classic
    d.market.boot_timer_problem = lambda template: ""
    d.target = rent_pick()
    run_load(d)
    for idle in (10, 30, 45, 200):
        d.idle = idle
        d.paint_boot()
        assert d.page.texts() == [boot.covered_text(boot.wait_minutes(idle))]
        assert d.page.items[0].cls == "rz-hint"
    d.after = "leave"
    d.paint_boot()
    assert d.page.texts() == [boot.LEAVE_TEXT]
    d.after = "destroy"
    d.paint_boot()
    assert d.page.texts() == [boot.covered_text(boot.wait_minutes(200))]
    assert d.asked == [("<lambda>", (TEMPLATE,))]  # (one question, off the page's thread, with the picked template)


def test_classic_rent_that_cannot_have_the_timer_warns_with_a_word_and_an_icon(classic):
    d = classic
    d.market.boot_timer_problem = lambda template: "Its start command is longer than vast.ai allows."
    d.target = rent_pick()
    run_load(d)
    assert d.page.texts() == ["No start-up timer", boot.uncovered_text("Its start command is longer than vast.ai allows.")]
    assert [i.kind for i in d.page.items] == ["icon", "label", "label"] and d.page.items[0].text == "warning"


@pytest.mark.parametrize("how", ["missing", "raises"])
def test_classic_rent_that_could_not_be_checked_says_so(classic, how):
    d = classic
    if how == "raises":
        def boom(template):
            raise mk.MarketError("network", "x")

        d.market.boot_timer_problem = boom
    d.target = rent_pick(None)
    run_load(d)
    assert boot.uncovered_text("The start-up timer of this template could not be checked.") in d.page.texts()


def test_classic_stopped_instance_says_its_own_minutes_or_the_no_timer_text(classic):
    d = classic
    row = {"id": 2, "status": "exited", "ours": True}
    d.target = {"kind": "instance", "row": row}
    d.market.boot_timer_of = lambda iid: {"minutes": 45, "state": "set", "why": ""}
    for idle in (10, 600):
        d.idle = idle
        run_load(d)
        assert d.page.texts() == [boot.covered_text(45)]  # (its minutes: the dialog's idle field does not change it)
    d.market.boot_timer_of = lambda iid: {"minutes": 45, "state": "missing", "why": ""}
    run_load(d)
    assert d.page.texts() == ["No start-up timer", boot.NO_TIMER_TEXT]
    del d.market.boot_timer_of
    run_load(d)
    assert d.page.texts() == ["No start-up timer", boot.NO_TIMER_TEXT]


def test_classic_running_instance_says_nothing_for_stop_and_the_leave_text_for_leave(classic):
    d = classic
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


def test_classic_an_answer_for_another_target_is_not_shown(classic):
    d = classic
    d.market.boot_timer_problem = lambda template: ""
    d.target = rent_pick()
    run_load(d)
    assert d.page.texts()
    d.target = rent_pick({**TEMPLATE, "hash_id": "tpl2"})  # (another template picked: its answer is still to come)
    d.paint_boot()
    assert d.page.texts() == []


def test_classic_rent_dialog_without_a_run_says_the_leave_text_and_the_send_dialogs_pick_does_not():
    pytest.importorskip("nicegui")
    pytest.importorskip("psutil")
    from rulztrainer import vastui as v

    src = Path(v.__file__).read_text(encoding="utf-8")
    block = src.split("            if not pick:\n                ui.label(\"It keeps billing")[1].split("summary = ui.element")[0]
    assert 'SERVICES.module("rulz_boot")' in block and "LEAVE_TEXT" in block
