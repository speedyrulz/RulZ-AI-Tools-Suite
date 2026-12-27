"""UI/UX audit of 2026-12-27: the account shown after the token changes, a build's progress while the next workflow is
chosen, why Build is off, names for every control, and what to do when nobody is logged in."""
import re

from . import test_page
from .conftest import LOCAL
from .test_page import HTML, run_page

# test_page's stand-in elements ignore classList; these tests ask what is hidden.
CLASSES = r"""
const track = id => { const e = $(id), set = new Set(['hidden']);
  e.classList = { add: c => set.add(c), remove: c => set.delete(c), toggle: (c, on) => (on ? set.add(c) : set.delete(c)) };
  e.isHidden = () => set.has('hidden'); return e; };
"""

LOGIN = r"""
(await request('/api/whoami')).answer({ name: 'alice' }); await settle();
out.first = $('who').textContent;
$('btnWho').onclick(); const slow = await request('/api/whoami');   // still on its way when the token changes
$('token').value = 'hf_bob'; $('token').oninput();
out.typing = [$('who').textContent, $('who').className];
slow.answer({ name: 'alice' }); await settle();
out.lateAnswer = $('who').textContent;
$('token').onchange(); const old = await request('/api/whoami');
$('token').value = 'hf_carol'; $('token').oninput(); $('token').onchange(); const now = await request('/api/whoami');
now.answer({ name: 'carol' }); await settle();
old.answer({ detail: 'bad token' }, 401); await settle();
out.last = [$('who').textContent, $('who').className];
"""

BUILDING = CLASSES + r"""
const box = track('jobBox'); track('result');
pollJob('j1');
(await request('/api/job/j1')).answer({ items: [], log: [], error: null, summary: null, state: 'running' }); await settle();
await choose('next.json');
out.hidden = box.isHidden();
"""

LISTENERS = r"""
const listeners = {}, main = element();
main.addEventListener = (type, f) => (listeners[type] ??= []).push(f);
document.querySelector = () => main;
"""

WHY_OFF = r"""
const changed = () => { invalidatePlan(); invalidatePlan(); };   // a list fires input and change for one choice
const why = () => $('planStatus').textContent;
const show = async id => { $('btnPlan').onclick(); (await request('/api/plan')).answer(plan(id)); await settle(); };
changed(); out.noPlanYet = why();
await show('one'); out.ready = [why(), $('btnBuild').disabled];
changed(); out.changed = [why(), $('btnBuild').disabled];
await show('two'); out.again = [why(), $('btnBuild').disabled];
await choose('other.json'); out.otherFile = why();
out.listens = ['remember', 'comfyFound', 'bucket'].map(id => {
  state.plan = plan('x'); for (const f of listeners.input) f({ target: { id } }); return state.plan === null; });
"""

NAMES = r"""
state.an = { models: [{ id: 'm0', name: 'foo.safetensors', folder: 'loras', folder_source: 'loader', nodes: ['L'], candidates: [],
  local_path: '/x', local_size: 1 }], packs: [{ id: 'p0', name: 'Pack', nodes: [], repo: 'r', warnings: [] }], folders: [], warnings: [] };
state.sel = { models: { m0: { kind: 'local' } }, packs: { p0: { include: true } } };
render();
const names = e => [...(e.ariaLabel ? [e.ariaLabel] : []), ...(e.kids || []).flatMap(names)];
out.names = [...names($('models').tBodies[0]), ...names($('packs').tBodies[0])];
"""


def test_a_changed_token_never_keeps_the_old_accounts_name():
    out = run_page(LOGIN)
    assert out["first"] == "logged in as alice"
    assert out["typing"] == ["Token changed: press Check login.", "dim"]
    assert out["lateAnswer"] == "Token changed: press Check login."
    assert out["last"] == ["logged in as carol", "ok"]


def test_a_builds_progress_stays_while_the_next_workflow_is_chosen():
    assert run_page(BUILDING) == {"hidden": False}
    html = HTML.read_text(encoding="utf-8")
    result = html[html.index('<div id="result"'):html.index('<section id="jobBox"')]
    assert result.count("<div") == result.count("</div>")  # outside the part that is hidden


def test_build_says_why_it_is_off(monkeypatch):
    first = "Press Show plan first: Build writes exactly what the plan lists."
    monkeypatch.setattr(test_page, "BROWSER", test_page.BROWSER + LISTENERS)
    out = run_page(WHY_OFF)
    assert out == {"noPlanYet": first, "ready": ["", False], "changed": ["Something changed: press Show plan again.", True],
                   "again": ["", False], "otherFile": first, "listens": [False, False, True]}
    assert f'id="planStatus" class="dim">{first}<' in HTML.read_text(encoding="utf-8")


def test_every_control_has_a_name():
    assert run_page(NAMES)["names"] == ["Folder for foo.safetensors", "Source for foo.safetensors",
                                        "Verify SHA256 of foo.safetensors", "Use Pack"]
    html = HTML.read_text(encoding="utf-8")
    markup = html[:html.index("<script>")]
    for tag, attrs in re.findall(r"<(input|select)\b([^>]*)>", markup):
        control = re.search(r'id="(\w+)"', attrs)[1]
        wrapped = re.search(rf'<label><input[^>]*id="{control}"', markup)
        assert wrapped or "aria-label=" in attrs or f'<label for="{control}">' in markup, control


def test_nobody_logged_in_says_what_to_do(monkeypatch):
    from fastapi.testclient import TestClient
    from huggingface_hub.errors import LocalTokenNotFoundError

    from wf2bucket import app as appmod, bucket

    def nobody(token):
        raise LocalTokenNotFoundError("Token is required to call the /whoami-v2 endpoint, but no token found. " * 5)
    monkeypatch.setattr(bucket, "whoami", nobody)
    client = TestClient(appmod.app, base_url=LOCAL)
    for windows, command in ((True, r".venv\Scripts\hf.exe auth login in the app folder"), (False, "or run hf auth login,")):
        monkeypatch.setattr(appmod, "IS_WINDOWS", windows, raising=False)
        for path in ("/api/whoami", "/api/bucket-status?name=bucket"):
            r = client.get(path)
            assert r.status_code == 401
            assert r.json()["detail"].startswith("You are not logged in to Hugging Face. Paste a token in the HF token box")
            assert command in r.json()["detail"] and "whoami" not in r.json()["detail"]
