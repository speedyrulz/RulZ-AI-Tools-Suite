"""The page's own script (static/index.html), run in Node with a stand-in for the browser: answers that come late, and
an app that stops answering during a build."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

HTML = Path(__file__).parents[1] / "static" / "index.html"

# Just enough of a browser for the script: elements that remember what is put in them, a fetch whose answers the test
# gives when it wants to, and timers that only run when the test says so.
BROWSER = r"""
const elements = {}, open = [], timers = [];
function element() {
  const e = { kids: [], value: '', checked: false, disabled: false, className: '', nodeType: 1, style: {}, text: '',
    classList: { add() {}, remove() {}, toggle() {} }, addEventListener() {}, append(...k) { e.kids.push(...k); },
    get textContent() { return e.text + e.kids.map(k => k.textContent).join(''); },
    set textContent(t) { e.kids = []; e.text = String(t); },
    get innerHTML() { return e.textContent; }, set innerHTML(t) { e.textContent = t; } };
  return e;
}
globalThis.document = {
  getElementById: id => elements[id] ??= Object.assign(element(), { tBodies: [element()] }),
  createElement: element, createTextNode: t => ({ nodeType: 3, textContent: t }), querySelector: element };
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.confirm = () => true;
globalThis.setTimeout = f => { timers.push(f); };
globalThis.fetch = (path, o) => new Promise((ok, fail) => open.push({ path, fail,
  answer: (j, status = 200) => ok({ ok: status < 400, status, json: async () => j }), body: o.body && JSON.parse(o.body) }));
const settle = () => new Promise(r => setImmediate(r));
async function request(path) {   // the oldest unanswered request for that address
  await settle();
  const i = open.findIndex(r => r.path.startsWith(path));
  if (i < 0) throw new Error('no request for ' + path);
  return open.splice(i, 1)[0];
}
async function choose(name) {
  const file = document.getElementById('file');
  file.files = [{ name, text: async () => '{}' }];
  await file.onchange();
}
const analysis = id => ({ analysis_id: id, analysis: { models: [], packs: [], folders: [], warnings: [id] },
  selection: { models: {}, packs: {} } });
const plan = id => ({ plan_id: id, bucket_id: 'me/' + id, bucket_uri: id, errors: [], warnings: [], items: [] });
const out = {};
"""

LATE = r"""
await choose('a.json'); $('btnAnalyze').onclick();
const a = await request('/api/analyze');
await choose('b.json');
out.canAnalyzeAgain = !$('btnAnalyze').disabled;
$('btnAnalyze').onclick();
const b = await request('/api/analyze');
a.answer(analysis('of a')); await settle();
out.afterOldAnswer = state.aid; out.stillAnalyzing = $('btnAnalyze').disabled && $('status').textContent.startsWith('analyzing');
b.answer(analysis('of b')); await settle();
out.afterNewAnswer = state.aid; out.readyAgain = !$('btnAnalyze').disabled;

$('btnPlan').onclick();
const first = await request('/api/plan');
invalidatePlan();   // what every change on the page does
$('btnPlan').onclick();
const second = await request('/api/plan');
second.answer(plan('second')); await settle();
first.answer(plan('first')); await settle();
out.planToBuild = state.plan.plan_id;

$('btnPlan').onclick();
const refused = await request('/api/plan');
invalidatePlan();
refused.answer({ detail: 'old problem' }, 400); await settle();
out.oldProblem = $('planStatus').textContent;

$('btnPlan').onclick(); (await request('/api/plan')).answer(plan('third')); await settle();
$('btnBuild').onclick();
const status = await request('/api/bucket-status');
invalidatePlan();
status.answer({ exists: false, bucket_id: 'me/third' }); await settle();
out.builtAnOldPlan = open.some(r => r.path === '/api/build');
"""

LOST = r"""
const job = more => ({ items: [], log: [], error: null, summary: null, ...more });
pollJob('j1');
(await request('/api/job/j1')).answer(job({ state: 'running' })); await settle();
timers.shift()();
(await request('/api/job/j1')).fail(new TypeError('Failed to fetch')); await settle();
out.lost = $('jobSummary').textContent; out.asksAgain = timers.length;
timers.shift()();
(await request('/api/job/j1')).answer(job({ state: 'running' })); await settle();
out.back = $('jobSummary').textContent;
timers.shift()();
(await request('/api/job/j1')).answer({ detail: 'unknown job' }, 404); await settle();
out.ended = $('jobSummary').textContent; out.asksForAnEndedBuild = timers.length;
"""

ELSEWHERE = r"""
const model = (id, path) => ({ id, name: 'x/foo.safetensors', folder: 'loras', folder_source: 'loader', nodes: ['LoraLoader'],
  candidates: [], local_path: path, local_size: 10 });
const models = [model('m0', 'C:\\ComfyUI\\models\\loras\\x\\foo.safetensors'), model('m1', '/c/models/loras/y/foo.safetensors')];
state.an = { models, packs: [], folders: ['loras'], warnings: [] };
state.sel = { models: { m0: { kind: 'local' }, m1: { kind: 'local' } }, packs: {} };
render();
out.rows = $('models').tBodies[0].kids.map(tr => tr.kids[0].textContent);
"""


def run_page(steps: str) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("needs Node.js to run the page's script")
    html = HTML.read_text(encoding="utf-8")
    script = html[html.index("<script>") + len("<script>"):html.index("</script>")]
    code = BROWSER + "(async () => {\n" + script + steps + "\nconsole.log(JSON.stringify(out));\n" \
        "})().catch(e => { console.error(e); process.exit(1); });\n"
    r = subprocess.run([node, "-"], input=code.encode("utf-8"), capture_output=True, timeout=60)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    return json.loads(r.stdout)


def test_an_answer_to_an_older_question_is_dropped():
    # Analyze and Show plan take a while. A late answer showed (and offered to build) what was chosen before.
    assert run_page(LATE) == {
        "canAnalyzeAgain": True, "afterOldAnswer": None, "stillAnalyzing": True, "afterNewAnswer": "of b",
        "readyAgain": True, "planToBuild": "second",
        "oldProblem": "Something changed: press Show plan again.", "builtAnOldPlan": False}


def test_a_build_whose_app_stops_answering_says_so_and_asks_again():
    out = run_page(LOST)
    assert "does not answer" in out["lost"] and out["asksAgain"] == 1
    assert out["back"] == ""
    assert "has ended" in out["ended"] and out["asksForAnEndedBuild"] == 0


def test_a_local_file_from_another_place_is_named():
    exact, elsewhere = run_page(ELSEWHERE)["rows"]
    assert exact.endswith("local 10 B")
    assert elsewhere.endswith("local 10 B: /c/models/loras/y/foo.safetensors")
