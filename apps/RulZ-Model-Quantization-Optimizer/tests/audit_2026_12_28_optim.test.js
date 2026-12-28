// Speed audit of 2026-12-28, the app's page: one question at a time, hardly any while the window is hidden, and the job
// list is only built again when it changed. The page runs with stand-ins for the document, the timer and the app.
// node --test tests/audit_2026_12_28_optim.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const source = fs.readFileSync(path.resolve(__dirname, '..', 'mqo/app/static/app.js'), 'utf8');
const settle = async () => { for (let i = 0; i < 20; i++) await Promise.resolve(); };

// An element that takes everything; it counts how often its HTML was set.
class El {
  constructor() { this.html = ''; this.sets = 0; this.dataset = {}; this.kids = {}; this.childNodes = []; this.classList = { toggle() {} }; }
  set innerHTML(t) { this.html = t; this.sets++; this.kids = {}; }
  get innerHTML() { return this.html; }
  querySelector(sel) { return (this.kids[sel] ||= new El()); }
  querySelectorAll() { return []; }
  addEventListener() {}
  setAttribute() {}
  insertAdjacentHTML() {}
}

async function open(jobs) {
  const page = { jobs, asked: 0, answers: [], hold: false, now: 1_000_000 };
  const view = new El();
  view.querySelector = (sel) => (sel === '#jobs-root' ? (view.html ? view : null) : El.prototype.querySelector.call(view, sel));
  const root = new El();
  root.kids['#view'] = view;
  const document = {
    hidden: false, documentElement: { dataset: {} }, on: {},
    querySelector: (sel) => root.querySelector(sel), querySelectorAll: () => [],
    addEventListener(type, f) { this.on[type] = f; },
  };
  const fetch = (url) => {
    const json = async () => (url === '/api/state' ? { jobs: page.jobs, settings: {} } : { ...page.jobs[0], log: { text: '', end: 0 } });
    if (url !== '/api/state') return Promise.resolve({ ok: true, json });
    page.asked++;
    return new Promise((done) => { page.answers.push(() => done({ ok: true, json })); if (!page.hold) page.answers.pop()(); });
  };
  vm.runInNewContext(source, {
    document, fetch, window: {}, location: { hash: '' }, sessionStorage: { getItem: () => 't' }, localStorage: {}, setTimeout,
    Date: class extends Date { static now() { return page.now; } },
    setInterval: (f, ms) => { if (ms === 1500) page.tick = async (n = 1) => { while (n--) { page.now += ms; f(); await settle(); } }; },
  });
  await settle();
  return { page, document, list: () => view.querySelector('#job-list') };
}

const job = (over) => ({ id: 'a', name: 'one', status: 'succeeded', command: 'run', target: 'local', created: 1, progress: {}, display: 'mqo run', ...over });

test('a slow answer is waited for, not asked for again', async () => {
  const { page } = await open([job()]);
  assert.equal(page.asked, 1);
  page.hold = true;
  await page.tick(5);
  assert.equal(page.asked, 2);
  page.hold = false;
  page.answers.pop()();
  await settle();
  await page.tick(2);
  assert.equal(page.asked, 4);
});

test('a hidden window asks once a minute, and at once when it is shown again', async () => {
  const { page, document } = await open([job()]);
  document.hidden = true;
  await page.tick(400); // ten minutes
  assert.equal(page.asked, 1 + 10); // not never: the app quits after 30 minutes without a question
  document.on.visibilitychange();
  await settle();
  assert.equal(page.asked, 11);
  document.hidden = false;
  document.on.visibilitychange();
  await settle();
  assert.equal(page.asked, 12);
});

test('the list is built again only when something in it changed', async () => {
  const { page, list } = await open([job()]);
  await page.tick(5);
  assert.equal(list().sets, 1);
  page.jobs = [job({ status: 'failed' })];
  await page.tick(3);
  assert.equal(list().sets, 2);
  assert.match(list().html, /data-id="a"/);
});
