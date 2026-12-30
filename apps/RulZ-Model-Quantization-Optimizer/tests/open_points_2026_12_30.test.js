// Open points of the UI audit (2026-12-30): in a narrow window the vast.ai table scrolls sideways, and its Destroy
// column stays at the right edge, so a machine that costs money can be destroyed without finding that out first.
// There is no browser here: this checks which column holds Destroy, and the style that holds that column in place.
// node --test tests/open_points_2026_12_30.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const statics = path.resolve(__dirname, '..', 'mqo/app/static');
const app = fs.readFileSync(path.join(statics, 'app.js'), 'utf8');
const css = fs.readFileSync(path.join(statics, 'app.css'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');

// What the style says for `selector` inside each `@media (max-width: …)` block: [[width, declarations], …].
function narrow(selector) {
  const out = [];
  for (const [, width, inside] of css.matchAll(/@media \(max-width: (\d+)px\) \{((?:[^{}]*\{[^{}]*\})*)\s*\}/g)) {
    for (const [, names, body] of inside.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
      if (names.split(',').some((n) => n.trim() === selector)) out.push([Number(width), body]);
    }
  }
  return out;
}

test('in a narrow window the column with Destroy stays at the right edge while the vast.ai table scrolls', async () => {
  let written = '';
  const element = { addEventListener() {} };
  const context = {
    S: { page: 'vast', vastTimer: 0, vast: null, state: { secrets: {} } },
    $: () => element, esc: String, icon: () => '', money: String, tile: () => '', statusBadge: () => '',
    setHTML: (_, html) => { written = html; },
    api: async () => ({ balance: 1, instances: [
      { id: 1, label: 'mqo-a', ours: true, job: { id: 'j', name: 'n', status: 'running' } },
      { id: 2, label: 'other', ours: false, job: null },
    ] }),
  };
  vm.createContext(context);
  vm.runInContext(app.slice(app.indexOf('async function renderVast'), app.indexOf('function askDestroy')), context);
  await context.renderVast(element, true);
  const rows = [...written.matchAll(/<tr data-k="[^"]*">([\s\S]*?)<\/tr>/g)].map((m) => m[1]);
  assert.equal(rows.length, 2);
  for (const row of rows) assert.match(row.slice(row.lastIndexOf('<td')), /data-destroy=/);
  // That last column is the one held, in a phone-width window and up to a small desktop one.
  const held = narrow('table.grid tr > :last-child').filter(([, body]) => /position:\s*sticky/.test(body) && /\bright:\s*0\b/.test(body));
  assert.ok(held.some(([width]) => width >= 800), 'held in every window too narrow for the whole table');
  assert.ok(narrow('table.grid td:last-child').some(([, body]) => /background:/.test(body)), 'and the rows pass under it, not through it');
});

test('a job link reached by keyboard is brought out from under the held column, a clicked one stays put', () => {
  const on = {};
  const element = { addEventListener(type, f) { on[type] = f; } };
  const context = { S: { page: 'other' }, $: (sel) => (sel === '#vast-root' ? null : element), icon: () => '', api: async () => ({}) };
  vm.createContext(context);
  vm.runInContext(app.slice(app.indexOf('async function renderVast'), app.indexOf('function askDestroy')), context);
  context.renderVast({}, false);
  const moved = [];
  // `:focus-visible` is what tells the keyboard from the pointer.
  const link = (keyboard) => ({ matches: (s) => s === '[data-job]:focus-visible' && keyboard, scrollIntoView: (o) => moved.push({ ...o }) });
  assert.equal(typeof on.focusin, 'function');
  on.focusin({ target: link(false) });
  assert.deepEqual(moved, []);
  on.focusin({ target: link(true) });
  assert.deepEqual(moved, [{ block: 'nearest', inline: 'nearest' }]);
});
