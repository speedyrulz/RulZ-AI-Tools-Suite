// UI/UX audit of 2026-12-30, second pass: the Jobs and vast.ai pages keep the keyboard's place when they redraw, their
// dialogs keep Tab inside and give the focus back, and a progress bar has a name and is full only when the job is done.
// node --test tests/audit_2026_12_30_uiux2.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const statics = path.resolve(__dirname, '..', 'mqo/app/static');
const app = fs.readFileSync(path.join(statics, 'app.js'), 'utf8');
const cut = (from, to) => app.slice(app.indexOf(from), app.indexOf(to));
const load = (code, context) => { vm.createContext(context); vm.runInContext(code, context); return context; };

// Just enough of a page: a box whose buttons are made anew each time its HTML is written.
function page() {
  const doc = { activeElement: null };
  const button = (key, box) => ({ dataset: { k: key }, disabled: false, isConnected: true, box, focus() { doc.activeElement = this; } });
  const box = {
    kids: [],
    set innerHTML(html) {
      this.kids.forEach((k) => { k.isConnected = false; });
      if (this.kids.includes(doc.activeElement)) doc.activeElement = null;
      this.kids = [...html.matchAll(/data-k="([^"]*)"/g)].map((m) => button(m[1], this));
    },
    contains(e) { return this.kids.includes(e); },
    querySelector(sel) {
      const key = /^\[data-k="(.*)"\]$/.exec(sel);
      if (key) return this.kids.find((k) => k.dataset.k === key[1]) || null;
      return this.kids[0] || null;
    },
  };
  return { doc, box };
}
const buttons = (...keys) => keys.map((k) => `<button data-k="${k}"></button>`).join('');

test('a part written again keeps the focus on the same control, else on the one that follows', () => {
  const { doc, box } = page();
  const { setHTML } = load(cut('const byKey', '// ---- shell ----'), { document: doc, window: {} });
  setHTML(box, buttons('stop', 'kill'));
  box.kids[1].focus();
  const first = doc.activeElement;
  setHTML(box, buttons('stop', 'kill'));
  assert.equal(doc.activeElement, first);  // nothing changed: nothing is written
  setHTML(box, `${buttons('stop', 'kill')}<span>12s</span>`);
  assert.equal(doc.activeElement.dataset.k, 'kill');
  assert.equal(doc.activeElement.isConnected, true);
  setHTML(box, buttons('retry', 'remove'));
  assert.equal(doc.activeElement.dataset.k, 'retry');
  doc.activeElement = null;
  setHTML(box, buttons('open'));
  assert.equal(doc.activeElement, null);  // focus elsewhere is left alone
});

test('a vast.ai instance that is gone hands the focus to Refresh, which is outside the table', () => {
  const { doc, box } = page();
  const refresh = { focus() { doc.activeElement = this; } };
  const found = { '#vast-refresh': refresh };
  const { setHTML } = load(cut('const byKey', '// ---- shell ----'), { document: doc, window: {}, $: (s) => found[s] || null });
  box.querySelector = () => null;  // neither that button nor Refresh is in the table
  setHTML(box, buttons('destroy:1'), '#vast-refresh');
  box.kids[0].focus();
  setHTML(box, buttons('other'), '#vast-refresh');
  assert.equal(doc.activeElement, refresh);
});

test('a dialog whose button is gone gives the focus to the buttons that took its place', () => {
  const doc = { activeElement: null, addEventListener() {}, removeEventListener() {} };
  const el = () => ({ dataset: {}, disabled: false, isConnected: true, on: {}, focus() { doc.activeElement = this; }, addEventListener(t, f) { this.on[t] = f; } });
  const again = el(), cancel = el(), row = el();
  const actions = { isConnected: true, querySelector: () => again };
  const stop = Object.assign(el(), { dataset: { k: 'stop' }, closest: (s) => (s === '#d-actions' ? actions : null) });
  const found = { '#overlay': { innerHTML: '', querySelectorAll: () => [] }, '[data-x="cancel"]': cancel, '[data-x="ok"]': el(), '.scrim': el() };
  const { confirmDialog } = load(cut('function confirmDialog', 'function railCard'), { document: doc, $: (s) => found[s] || (s.startsWith('.job-row') ? row : null), byKey: () => null, esc: String, toast() {} });
  stop.focus();
  confirmDialog({ title: 't', body: '', ok: 'Stop', action: async () => {} });
  stop.isConnected = false;  // the job ended behind the question: Run again is there instead
  cancel.on.click();
  assert.equal(doc.activeElement, again);
});

test('a dialog keeps Tab inside and gives the focus back to what opened it', async () => {
  const doc = { activeElement: null, keys: null, addEventListener(t, f) { this.keys = f; }, removeEventListener() { this.keys = null; } };
  const el = (name) => ({ name, dataset: {}, disabled: false, isConnected: true, on: {}, focus() { doc.activeElement = this; }, addEventListener(t, f) { this.on[t] = f; } });
  const opener = el('remove'), cancel = el('cancel'), ok = el('ok'), scrim = el('scrim'), follows = el('follows');
  const overlay = { innerHTML: '', querySelectorAll: () => [cancel, ok].filter((b) => !b.disabled) };
  const found = { '#overlay': overlay, '[data-x="cancel"]': cancel, '[data-x="ok"]': ok, '.scrim': scrim, '#next': follows };
  const { confirmDialog } = load(cut('function confirmDialog', 'function railCard'), { document: doc, $: (s) => found[s] || null, esc: String, toast() {} });
  const tab = (shiftKey) => { let stopped = false; doc.keys({ key: 'Tab', shiftKey, preventDefault() { stopped = true; } }); assert.ok(stopped); return doc.activeElement.name; };

  opener.focus();
  confirmDialog({ title: 't', body: '', ok: 'Remove', action: async () => {} });
  assert.equal(doc.activeElement, cancel);
  assert.deepEqual([tab(false), tab(false), tab(true), tab(true)], ['ok', 'cancel', 'ok', 'cancel']);
  doc.keys({ key: 'Escape' });
  assert.equal(doc.activeElement, opener);

  confirmDialog({ title: 't', body: '', ok: 'Remove', action: async () => '#next' });
  await ok.on.click();
  assert.equal(doc.activeElement, follows);
});

test('a progress bar is named, and full only when the work is done', () => {
  const code = cut('// The engine names a calibration', 'function phaseText');
  const { progressBar } = load(code, { isActive: (j) => j.status === 'running', esc: String });
  const bar = (phase, step, steps) => progressBar({ name: 'flux', status: 'running', progress: { phase, step, steps } });
  const now = (html) => (html.match(/aria-valuenow="(\d+)"/) || [])[1];
  assert.match(bar('Calibrating', 1, 1), /rz-progress__fill--busy/);  // its one run has only just started
  assert.equal(now(bar('Calibrating', 1, 2)), '0');
  assert.equal(now(bar('Testing single blocks', 3, 3)), '66');
  assert.equal(now(bar('Testing sets of blocks', 2, 4)), '25');
  assert.equal(now(bar('Measuring layers', 5, 10)), '50');
  assert.equal(now(bar('Measuring layers', 10, 10)), '99');
  assert.match(bar('Measuring layers', 5, 10), /aria-label="Progress of flux: Measuring layers"/);
  assert.match(bar(undefined, undefined, undefined), /aria-label="Progress of flux: Starting"/);
});

test('a job whose end was not seen says what to do', async () => {
  class El {
    constructor() { this.html = ''; this.kids = {}; this.childNodes = []; this.dataset = {}; this.classList = { toggle() {} }; }
    set innerHTML(t) { this.html = t; }
    get innerHTML() { return this.html; }
    querySelector(sel) { return (this.kids[sel] ||= new El()); }
    querySelectorAll() { return []; }
    addEventListener() {}
    setAttribute() {}
    insertAdjacentHTML() {}
  }
  const lost = { id: 'a', name: 'one', status: 'lost', command: 'run', target: 'local', created: 1, progress: {}, error: 'the process ended without an exit code' };
  const view = new El(), root = new El();
  root.kids['#view'] = view;
  const document = { documentElement: { dataset: {} }, querySelector: (s) => root.querySelector(s), querySelectorAll: () => [], addEventListener() {} };
  const fetch = async (url) => ({ ok: true, json: async () => (url === '/api/state' ? { jobs: [lost], settings: {} } : { ...lost, log: { text: '', end: 0 } }) });
  vm.runInNewContext(app, { document, fetch, window: {}, location: { hash: '' }, sessionStorage: { getItem: () => 't' }, localStorage: {}, setTimeout, setInterval() {} });
  for (let i = 0; i < 50; i++) await Promise.resolve();
  const said = view.querySelector('#detail').querySelector('#d-notice').html;
  assert.match(said, /did not see how this job ended.*Run again/);
  assert.doesNotMatch(said, /without an exit code/);
});

test('the note on ignored speed counts one layer as one layer', () => {
  const html = fs.readFileSync(path.resolve(__dirname, '..', 'dashboard/index.html'), 'utf8');
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1]
    .replace('  init();\n})();', '  globalThis.api = { state, computeAssignments, normalizeReport, updateSummaryAndRecipe };\n})();');
  const elements = {};
  const document = { getElementById: (id) => (elements[id] ||= { value: '', textContent: '', hidden: false, addEventListener() {}, classList: { toggle() {} } }), querySelectorAll: () => [] };
  const context = load(script, { document, window: { addEventListener() {} }, setTimeout() {}, console });
  const { state, computeAssignments, normalizeReport, updateSummaryAndRecipe } = context.api;
  for (const [count, words] of [[1, '1 candidate layer.'], [2, '2 candidate layers.']]) {
    const layers = Array.from({ length: count }, (_, i) => ({ name: `l${i}`, allowed: ['bf16', 'int8_convrot', 'nvfp4'], bytes: { bf16: 400, int8_convrot: 200, nvfp4: 100 }, error: { int8_convrot: { rel_mse: 0 }, nvfp4: { rel_mse: 0.001 } } }));
    Object.assign(state, { report: { schema: 'mqo/1', kind: 'report', model: { name: 't' }, layers }, overrides: {}, mode: 'error_budget', metric: 'layer', budget: 1, int8Threshold: 1, speedWeight: 0.25 });
    normalizeReport(state.report);
    computeAssignments();
    updateSummaryAndRecipe();
    assert.equal(elements['speed-note'].textContent, `Speed was ignored: timing is missing for ${words}`);
  }
});

test('words on a green or amber badge use the text colour, and a narrow Jobs page has one column that can shrink', () => {
  const css = fs.readFileSync(path.join(statics, 'app.css'), 'utf8');
  for (const kind of ['ok', 'warn']) assert.match(css, new RegExp(`\\.rz-badge--${kind} \\{[^}]*color: var\\(--${kind}-text\\)`));
  assert.match(css, /max-width: 1099px\) \{ \.jobs-layout \{ grid-template-columns: minmax\(0, 1fr\)/);
});

test('a single thing is not counted in the plural on the Mix page', () => {
  const html = fs.readFileSync(path.resolve(__dirname, '..', 'dashboard/index.html'), 'utf8');
  const code = html.slice(html.indexOf('  // "1 layer", "2 layers".'), html.indexOf('  function updateHeader'));
  const { sensitivityLine } = load(code, { isObj: (x) => !!x && typeof x === 'object', isNum: Number.isFinite, fmtScore: String });
  assert.match(sensitivityLine({ steps: [0], formats: ['nvfp4'], groups: [{ status: 'not_called' }] }), /1 sampled step, formats nvfp4; 1 group: 1 never run, 0 failed\.$/);
});
