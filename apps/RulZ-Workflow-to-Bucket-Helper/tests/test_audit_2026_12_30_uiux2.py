"""Second UI/UX audit (2026-12-30): error messages, keyboard focus after a busy button, announcements, ids and plurals
shown to the user, and what the question before adding to a bucket says will be replaced."""
import re

from . import test_page
from .test_page import HTML, run_page

# test_page's stand-in browser has no focus. Like a real one, a button that is disabled while it has the focus drops it
# to the body.
FOCUS = r"""
const body = element();
document.body = body; document.activeElement = body;
let onFocus = () => {};   // what the page does when the focus moves
document.querySelector = () => Object.assign(element(), { addEventListener: (type, f) => { if (type === 'focusin') onFocus = f; } });
const focusable = e => {
  let off = false;
  Object.defineProperty(e, 'disabled', { get: () => off, set: v => { off = v; if (v && document.activeElement === e) document.activeElement = body; } });
  e.focus = () => { if (!off) { document.activeElement = e; onFocus(); } };
  return e;
};
"""

ERRORS = r"""
const tell = async answer => { $('btnAnalyze').onclick(); answer(await request('/api/analyze')); await settle(); return $('status').textContent; };
await choose('a.json');
out.plain = await tell(r => r.answer({}, 500));
out.list = await tell(r => r.answer({ detail: [{ loc: ['body'], msg: 'bad' }] }, 422));
out.detail = await tell(r => r.answer({ detail: 'ComfyUI folder not found: X' }, 400));
out.net = await tell(r => r.fail(new TypeError('Failed to fetch')));
"""

KEYS = r"""
state.an = { models: [{ id: 'm0', name: 'foo.safetensors', folder: 'loras', folder_source: 'loader', nodes: ['L'],
  candidates: [{ repo: 'a/b', path: 'foo.safetensors', size: 1, exact: true, gated: false, source: 'search' }],
  local_path: '/x', local_size: 1 }], packs: [], folders: [], warnings: [] };
state.sel = { models: { m0: { kind: 'hf', candidate: 0 } }, packs: {} };
render();
const find = (e, test) => test(e) ? e : (e.kids || []).map(k => find(k, test)).find(Boolean);
const verify = focusable(find($('models').tBodies[0], e => e.ariaLabel === 'Verify SHA256 of foo.safetensors'));
verify.focus(); verify.onclick(); (await request('/api/verify')).answer({ match: true }); await settle();
out.verify = document.activeElement === verify;
const answer = find($('models').tBodies[0], e => e.role === 'status');   // read out by a screen reader
out.answer = answer && answer.textContent;

const analyze = focusable($('btnAnalyze'));
await choose('a.json');
analyze.focus(); analyze.onclick(); (await request('/api/analyze')).answer(analysis('a')); await settle();
out.analyze = document.activeElement === analyze;
analyze.focus(); analyze.onclick(); (await request('/api/analyze')).answer({}, 500); await settle();
out.analyzeFailed = document.activeElement === analyze;
analyze.focus(); analyze.onclick(); const slow = await request('/api/analyze');
const elsewhere = focusable(element()); elsewhere.focus();   // the user went on to something else
slow.answer(analysis('b')); await settle();
out.leftAlone = document.activeElement === elsewhere;
analyze.focus(); analyze.onclick(); const slower = await request('/api/analyze');
elsewhere.focus(); document.activeElement = document.body;   // went on, then clicked an empty part of the page
slower.answer(analysis('b')); await settle();
out.notPulledBack = document.activeElement === document.body;

const findBtn = focusable($('btnFind'));
findBtn.focus(); findBtn.onclick(); (await request('/api/comfy-folders')).answer({ folders: [] }); await settle();
out.find = document.activeElement === findBtn;
"""

WORDS = r"""
const c = source => ({ repo: 'a/b', path: 'm.safetensors', size: 1, exact: true, downloads: 1, gated: false, source });
const model = (id, folder_source, source) => ({ id, name: id + '.safetensors', folder: 'loras', folder_source, nodes: ['L'],
  candidates: [c(source)], local_path: null });
const models = [model('m0', 'properties', 'workflow-url'), model('m1', 'loader', 'manager'), model('m2', 'local', 'search'),
  model('m3', 'project', 'search'), model('m4', 'node settings', 'search'), model('m5', 'unknown', 'search')];
const pack = (id, resolved_by, commit_source) => ({ id, name: id, nodes: ['N'], repo: 'https://x/' + id, resolved_by,
  commit: '0123456789ab', commit_source, warnings: [] });
const packs = [pack('p0', 'aux_id', 'workflow'), pack('p1', 'registry', 'local'), pack('p2', 'manager-map', 'workflow'),
  pack('p3', 'local-git', 'local')];
state.an = { models, packs, folders: ['loras'], warnings: [] };
state.sel = { models: Object.fromEntries(models.map(m => [m.id, { kind: 'hf', candidate: 0 }])),
  packs: Object.fromEntries(packs.map(p => [p.id, { include: true }])) };
render();
const all = e => [e.text || e.textContent || '', ...(e.kids || []).flatMap(all)];
out.folders = $('models').tBodies[0].kids.map(tr => tr.kids[1].kids[1].textContent);
out.sources = $('models').tBodies[0].kids.map(tr => tr.kids[2].kids[0].kids[0].textContent);
out.chosen = $('models').tBodies[0].kids.map(tr => tr.kids[2].kids[1].textContent);
out.repos = $('packs').tBodies[0].kids.map(tr => tr.kids[2].kids[0].kids[1].textContent);
out.commits = $('packs').tBodies[0].kids.map(tr => tr.kids[3].textContent);
"""

COUNTS = r"""
await choose('a.json'); $('btnAnalyze').onclick();
const one = analysis('a'); one.analysis.models = [{ id: 'm', name: 'm', folder: 'loras', folder_source: 'loader', nodes: [], candidates: [] }];
one.analysis.packs = [{ id: 'p', name: 'p', nodes: [], repo: 'r', warnings: [] }];
one.selection = { models: { m: { kind: 'skip' } }, packs: { p: { include: true } } };
(await request('/api/analyze')).answer(one); await settle();
out.analyzed = $('status').textContent;
$('btnPlan').onclick();
(await request('/api/plan')).answer({ ...plan('x'), skipped_pack_files: 1, items: [{ dest: 'd/', kind: 'local_pack', source: 's', files: 1, size: 1 }] }); await settle();
out.plan = $('plan').textContent;
pollJob('j');
(await request('/api/job/j')).answer({ items: [{ dest: 'd', size: 1, status: 'error', message: '' }], log: [], error: null,
  state: 'finished', summary: { errors: 1, done: 1, skipped: 0, bucket_url: 'u' } }); await settle();
out.summary = $('jobSummary').textContent; out.status = $('jobItems').tBodies[0].textContent;
"""

QUESTION = r"""
const asked = []; globalThis.confirm = t => { asked.push(t); return false; };
state.plan = plan('x');
$('btnBuild').onclick(); (await request('/api/bucket-status')).answer({ exists: true, bucket_id: 'me/x' }); await settle();
out.asked = asked;
"""

BUILT = r"""
const job = more => ({ items: [], log: [], error: null, summary: null, ...more });
const build = async () => {
  state.plan = plan('x'); $('btnBuild').onclick();
  (await request('/api/bucket-status')).answer({ exists: false, bucket_id: 'me/x' }); await settle();
  (await request('/api/build')).answer({ job_id: 'j' }); await settle();
};
const end = async answer => { await build(); const before = $('planStatus').textContent;
  answer(await request('/api/job/j')); await settle(); return [before, $('planStatus').textContent]; };
out.done = await end(r => r.answer(job({ state: 'finished', summary: { errors: 0, done: 1, skipped: 0, bucket_url: 'u' } })));
out.partly = await end(r => r.answer(job({ state: 'finished', summary: { errors: 1, done: 1, skipped: 0, bucket_url: 'u' } })));
out.failed = await end(r => r.answer(job({ state: 'error', error: 'bucket setup failed: 403' })));
out.gone = await end(r => r.answer({ detail: 'unknown job' }, 404));
await build(); invalidatePlan(); out.changedBefore = $('planStatus').textContent;
(await request('/api/job/j')).answer(job({ state: 'finished', summary: { errors: 0, done: 1, skipped: 0, bucket_url: 'u' } })); await settle();
out.changedAfter = $('planStatus').textContent;
"""


def test_an_error_says_what_happened_and_what_to_do():
    out = run_page(ERRORS)
    broke = "The app answered with error {}. See the app window for details."
    assert out == {"plain": broke.format(500), "list": broke.format(422), "detail": "ComfyUI folder not found: X",
                   "net": "The app is not reachable. Start it again."}


def test_a_button_that_was_busy_gets_the_focus_back(monkeypatch):
    monkeypatch.setattr(test_page, "BROWSER", test_page.BROWSER + FOCUS)
    assert run_page(KEYS) == {"verify": True, "answer": "Identical", "analyze": True, "analyzeFailed": True, "leftAlone": True,
                              "notPulledBack": True, "find": True}


def test_no_internal_ids_are_shown():
    out = run_page(WORDS)
    assert out["folders"] == ["Set in the workflow", "From the loader node", "Where your copy is", "From the H3 project",
                              "From the node's settings", "Not known: choose one"]
    assert [s.rsplit(", ", 1)[1] for s in out["sources"][:3]] == ["link in the workflow)", "ComfyUI-Manager list)",
                                                                  "found by search)"]
    assert [s[4:] for s in out["sources"]] == out["chosen"]   # the whole text of the chosen source, under its list
    assert "1 download," in out["chosen"][0]
    assert out["repos"] == ["Named in the workflow", "Found in the Comfy registry", "Found in the ComfyUI-Manager list",
                            "From your ComfyUI's copy"]
    assert [c.split(" (")[1] for c in out["commits"][:2]] == ["from the workflow)", "from your copy)"]


def test_one_of_something_is_singular():
    out = run_page(COUNTS)
    assert out["analyzed"] == "1 model, 1 custom node pack"
    assert "Upload local folder (1 file)" in out["plan"] and "1 pack file skipped" in out["plan"]
    assert out["summary"].startswith("Finished: 1 written, 0 skipped, 1 error. ")
    assert out["status"].endswith("Error")


def test_adding_to_a_bucket_says_what_is_replaced():
    (asked,) = run_page(QUESTION)["asked"]
    assert asked == ("Bucket me/x already exists. Add to it? Files at the same path are replaced; only those "
                     "known to have the same size are skipped. README.md, install_custom_nodes.sh and the workflow file are always written again. Other files stay.")


def test_the_line_by_build_follows_the_build_to_its_end():
    out = run_page(BUILT)
    assert out["done"] == ["Build started", "Build finished"]
    assert out["partly"] == ["Build started", "Build finished with 1 error: see Build progress below"]
    assert out["failed"] == ["Build started", "Build failed: see Build progress below"]
    assert out["gone"] == ["Build started", "Build ended: see Build progress below"]
    assert out["changedAfter"] == out["changedBefore"] == "Something changed: press Show plan again."


def test_results_and_errors_are_announced():
    html = HTML.read_text(encoding="utf-8")
    for name in ("status", "who", "comfyMsg", "planStatus", "jobSummary"):
        tag = re.search(rf'<(?:span|div)\b[^>]*\bid="{name}"[^>]*>', html)[0]
        assert 'role="status"' in tag, name


def test_server_messages_read_as_sentences():
    from fastapi.testclient import TestClient

    from wf2bucket import app as appmod

    from .conftest import LOCAL

    client = TestClient(appmod.app, base_url=LOCAL)
    gone = client.post("/api/plan", json={"analysis_id": "nope", "bucket_name": "bucket"})
    assert gone.json()["detail"] == "The app was started again since you analyzed. Press Analyze workflow again."
    gone = client.post("/api/build", json={"plan_id": "nope"})
    assert gone.json()["detail"] == "The app was started again since this plan was made. Press Analyze workflow again."
