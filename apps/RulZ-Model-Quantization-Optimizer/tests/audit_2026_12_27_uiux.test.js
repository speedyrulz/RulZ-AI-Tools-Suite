// UI/UX audit of 2026-12-27, the app's tools page and stylesheets: "Opened ..." only for a file the dashboard took,
// and only while it is on screen; focus rings and red text that can be seen. The bridge runs with a stand-in for the
// dashboard. node --test tests/audit_2026_12_27_uiux.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const statics = path.resolve(__dirname, '..', 'mqo/app/static');
const read = (name) => fs.readFileSync(path.join(statics, name), 'utf8');
const wait = () => new Promise((r) => setTimeout(r, 20));

class El {
  constructor(id) { this.id = id; this.listeners = []; this.kids = []; this.observers = []; this._hidden = false; this._text = ''; this.className = ''; this.value = ''; this.classList = { remove() {} }; }
  changed() { this.observers.forEach((o) => o.tell()); }
  set hidden(v) { this._hidden = v; this.changed(); }
  get hidden() { return this._hidden; }
  set textContent(t) { this._text = t; this.changed(); (this.parent || this).changed(); }
  get textContent() { return this._text; }
  addEventListener(type, f, capture) { this.listeners[capture ? 'unshift' : 'push']({ type, f }); }
  dispatchEvent(ev) { ev.target = this; this.listeners.filter((l) => l.type === ev.type).forEach((l) => l.f(ev)); }
  appendChild(e) { this.kids.push(e); e.parentNode = this; if (e.id) this.page[e.id] = e; }
  insertBefore(e) { this.appendChild(e); }
  closest() { return this; }
}
class Observer {
  constructor(f) { this.f = f; }
  observe(el) { this.el = el; el.observers.push(this); }
  disconnect() { this.el.observers = this.el.observers.filter((o) => o !== this); this.queued = false; }
  tell() { if (!this.queued) { this.queued = true; queueMicrotask(() => { if (this.queued) { this.queued = false; this.f(); } }); } }
}

// The page: `files` are the PC's, by path; `browse()` is what the Open and Save dialogs were asked.
function open(files) {
  const page = {};
  const add = (id) => { page[id] = new El(id); page[id].page = page; return page[id]; };
  ['report-file-input', 'verify-files-input', 'report-drop-zone', 'verify-drop-zone', 'btn-load-example', 'error-banner',
    'error-banner-text', 'actions', 'recipe-json-textarea', 'btn-copy-recipe', 'toolbar', 'card'].forEach(add);
  page.toolbar.appendChild(page['btn-copy-recipe']);
  page.card.appendChild(page['verify-drop-zone']);
  page['error-banner-text'].parent = page['error-banner'];
  page['error-banner'].hidden = true;
  page['recipe-json-textarea'].value = '{}';
  const shown = { report: 'example', verify: 'example' };
  const say = (error) => { if (error) page['error-banner-text'].textContent = error; page['error-banner'].hidden = !error; };
  // As the dashboard does it: the file is read later; an empty list of layers is only refused there.
  const take = (kind) => (list) => list.filter((f) => /json$/.test(f.name)).slice(0, 1).forEach((f) => setTimeout(async () => {
    const obj = JSON.parse(await f.text());
    if (kind === 'report' && !obj.layers.length) return say('"layers" is empty.');
    shown[kind] = obj.name;
    say('');
  }));
  for (const [kind, input] of [['report', 'report-file-input'], ['verify', 'verify-files-input']]) {
    page[input].addEventListener('change', (ev) => { take(kind)(Array.from(ev.target.files)); ev.target.files = []; });
    page[kind + '-drop-zone'].addEventListener('drop', (ev) => take(kind)(ev.dataTransfer.files));
  }
  page['btn-load-example'].addEventListener('click', () => { shown.report = 'example'; say(''); });

  const asked = [];
  let ready;
  const window = {};
  vm.runInNewContext(read('tools-bridge.js'), {
    window, URLSearchParams, File, queueMicrotask, MutationObserver: Observer, encodeURIComponent,
    Event: class { constructor(type) { this.type = type; } },
    DataTransfer: class { constructor() { this.files = []; this.items = { add: (f) => this.files.push(f) }; } },
    location: { search: '', pathname: '/tools', hash: '' }, history: { replaceState() {} }, sessionStorage: { getItem: () => 't' },
    document: { documentElement: { setAttribute() {} }, addEventListener: (type, f) => { ready = f; },
      getElementById: (id) => page[id] || null, querySelectorAll: () => [],
      querySelector: () => page.actions, createElement: () => Object.assign(new El(''), { page }) },
    fetch: async (url, opts) => {
      if (url === '/api/browse') { asked.push(JSON.parse(opts.body)); return new Response('{"path": ""}'); }
      return new Response(files[decodeURIComponent(url.split('path=')[1])]);
    },
  });
  ready();
  const json = (name, more) => new File([JSON.stringify({ name, layers: [1], ...more })], name + '.json');
  return { page, shown, asked, tools: window.mqoTools, json,
    note: (kind) => page[`mqo-${kind}-note`].textContent, error: () => !page['error-banner'].hidden && page['error-banner-text'].textContent,
    saveFolder: async () => {
      page.toolbar.kids.find((b) => /^Save recipe/.test(b.textContent)).dispatchEvent({ type: 'click' });
      await wait();
      return asked.at(-1).initial;
    } };
}
const report = (name, layers = [1]) => JSON.stringify({ schema: 'mqo/1', kind: 'report', name, layers });
const verify = (name) => JSON.stringify({ schema: 'mqo/1', kind: 'verify', name });
const FILES = { 'C:\\A\\report.json': report('A'), 'C:\\bad\\report.json': '{"nope": 1}', 'C:\\text\\report.json': 'nope',
  'C:\\empty\\report.json': report('empty', []), 'C:\\V\\verify.json': verify('V'), 'C:\\bad\\verify.json': report('A') };

test('a refused report.json is never called opened, and the one on screen keeps its name and folder', async () => {
  const p = open(FILES);
  await p.tools.openReport('C:\\bad\\report.json');
  await wait();
  assert.doesNotMatch(p.note('report'), /Opened/);
  assert.match(p.error(), /not a report\.json written by this app/);
  assert.equal(await p.saveFolder(), 'recipe.json');
  await p.tools.openReport('C:\\A\\report.json');
  assert.deepEqual([p.shown.report, p.note('report'), p.error()], ['A', 'Opened C:\\A\\report.json', false]);
  for (const bad of ['C:\\bad\\report.json', 'C:\\text\\report.json', 'C:\\empty\\report.json', 'C:\\empty\\report.json']) {
    await p.tools.openReport(bad);  // the last two are refused by the dashboard itself, once with an error already there
    await wait();
    assert.ok(p.error(), bad);
    assert.deepEqual([p.shown.report, p.note('report')], ['A', 'Opened C:\\A\\report.json'], bad);
    assert.equal(await p.saveFolder(), 'C:\\A\\recipe.json');
  }
});

test('a refused verify.json is never called opened', async () => {
  const p = open(FILES);
  await p.tools.openVerify('C:\\V\\verify.json');
  assert.equal(p.note('verify'), 'Opened C:\\V\\verify.json');
  await p.tools.openVerify('C:\\bad\\verify.json');
  await wait();
  assert.match(p.error(), /not a verify\.json written by this app/);
  assert.equal(p.note('verify'), 'Opened C:\\V\\verify.json');
});

test('a report opened past the app\'s own button takes the note and the save folder of the one before away', async () => {
  const others = {
    example: (p) => p.page['btn-load-example'].dispatchEvent({ type: 'click' }),
    drop: (p) => p.page['report-drop-zone'].dispatchEvent({ type: 'drop', dataTransfer: { files: [p.json('B')] } }),
    picker: (p) => { p.page['report-file-input'].files = [p.json('B')]; p.page['report-file-input'].dispatchEvent({ type: 'change' }); },
  };
  for (const [how, act] of Object.entries(others)) {
    const p = open(FILES);
    await p.tools.openReport('C:\\A\\report.json');
    act(p);
    await wait();
    assert.equal(p.shown.report, how === 'example' ? 'example' : 'B');
    assert.equal(p.note('report'), '', how);
    assert.equal(await p.saveFolder(), 'recipe.json', how);
  }
  const p = open(FILES);  // a dropped file that is refused leaves the open one, and its note
  await p.tools.openReport('C:\\A\\report.json');
  p.page['report-drop-zone'].dispatchEvent({ type: 'drop', dataTransfer: { files: [p.json('E', { layers: [] })] } });
  await wait();
  assert.deepEqual([p.shown.report, p.note('report')], ['A', 'Opened C:\\A\\report.json']);
});

test('a dropped verify.json clears the note, dropped images do not', async () => {
  const p = open(FILES);
  await p.tools.openVerify('C:\\V\\verify.json');
  const drop = async (f) => { p.page['verify-drop-zone'].dispatchEvent({ type: 'drop', dataTransfer: { files: [f] } }); await wait(); };
  await drop(new File(['x'], 'a.png'));
  assert.equal(p.note('verify'), 'Opened C:\\V\\verify.json');
  await drop(p.json('W'));
  assert.deepEqual([p.shown.verify, p.note('verify')], ['W', '']);
});

test('Open report.json is the one primary button on Mix', () => {
  const p = open(FILES);
  const made = [...p.page.actions.kids, ...p.page.toolbar.kids].filter((b) => /…$/.test(b.textContent));
  assert.deepEqual(made.map((b) => [b.textContent, /btn-primary/.test(b.className)]),
    [['Open report.json…', true], ['Save recipe.json…', false]]);
});

const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const over = (fg, a, bg) => fg.map((c, i) => c * a + bg[i] * (1 - a));
const light = (c) => { const [r, g, b] = c.map((v) => ((v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
const contrast = (a, b) => { const [x, y] = [light(a), light(b)].sort((m, n) => n - m); return (x + 0.05) / (y + 0.05); };

test('the selected mode is readable on its tint in both themes', () => {
  const css = read('tools-skin.css');
  const text = (sel) => { const m = css.match(new RegExp(sel.replace(/[[\].]/g, '\\$&') + ' \\{ color: (#\\w{6}); \\}')); return rgb(m ? m[1] : '#ed000d'); };
  assert.ok(contrast(text(':root[data-mqo] .radio-chip.active'), over(rgb('#ed000d'), 0.13, rgb('#1a1a1e'))) >= 4.5);
  assert.ok(contrast(text(':root[data-mqo][data-theme="light"] .radio-chip.active'), over(rgb('#ed000d'), 0.08, rgb('#f5f5f7'))) >= 4.5);
});

test('red buttons draw their white focus ring on the red, and boxes have a ring', () => {
  const css = read('app.css');
  const primary = css.match(/\.rz-btn--primary:focus-visible[^{]*\{([^}]*)\}/)[1];
  assert.match(primary, /outline-color: #ffffff/);
  assert.match(primary, /outline-offset: -[34]px/);
  assert.ok(contrast(rgb('#ffffff'), rgb('#ed000d')) >= 3);
  const box = css.lastIndexOf('.input:focus-visible {');
  assert.ok(box > css.indexOf('outline: none; min-width: 0'));  // the same weight, so the later one wins
  assert.match(css.slice(box), /^[^}]*outline: 2px solid var\(--accent\)/);
});
