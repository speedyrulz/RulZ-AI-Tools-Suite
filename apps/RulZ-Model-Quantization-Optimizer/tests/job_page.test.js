// The job page: the list of steps, the progress of an upload, and the log without its repeats. The page's own functions
// run with stand-ins for the document and the app. node --test tests/job_page.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'mqo/app/static/app.js'), 'utf8');
const plain = (x) => JSON.parse(JSON.stringify(x));
const settle = async () => { for (let i = 0; i < 60; i++) await Promise.resolve(); };

class El {
  constructor() { this.html = ''; this.on = {}; this.dataset = {}; this.kids = {}; this.childNodes = []; this.classList = { toggle() {} }; }
  set innerHTML(t) { this.html = t; this.kids = {}; }
  get innerHTML() { return this.html; }
  querySelector(sel) { return (this.kids[sel] ||= new El()); }
  querySelectorAll() { return []; }
  addEventListener(type, f) { this.on[type] = f; }
  setAttribute() {}
  insertAdjacentHTML(where, t) { this.html += t; }
}

// The page showing one job. `answer(offset)` is the app's answer for it.
async function open(answer) {
  const asked = [];
  const view = new El();
  view.querySelector = (sel) => (sel === '#jobs-root' ? (view.html ? view : null) : El.prototype.querySelector.call(view, sel));
  const top = new El();
  top.kids['#view'] = view;
  const context = vm.createContext({
    document: { hidden: false, documentElement: { dataset: {} }, querySelector: (s) => top.querySelector(s), querySelectorAll: () => [], addEventListener() {} },
    fetch: async (url) => {
      const offset = Number((url.match(/offset=(-?\d+)/) || [])[1]);
      if (url !== '/api/state') asked.push(offset);
      const { log, steps, ...job } = answer(offset);
      return { ok: true, json: async () => (url === '/api/state' ? { jobs: [job], settings: {} } : { ...job, log, steps }) };
    },
    window: {}, location: { hash: '' }, sessionStorage: { getItem: () => 't' }, localStorage: {}, setTimeout, setInterval() {},
  });
  vm.runInContext(source, context);
  await settle();
  const detail = () => view.querySelector('#detail');
  return { asked, detail, at: (id) => detail().querySelector(id), run: (code) => vm.runInContext(code, context), call: (name, ...args) => { context.args = args; return vm.runInContext(`${name}(...args)`, context); } };
}
const job = (over) => ({ id: 'a', name: 'one', status: 'running', command: 'run', target: 'vast', created: 1, started: 1, elapsed: 700, progress: {}, display: 'mqo run', log: { text: '', start: 0, end: 0, size: 0, reset: false, times: [] }, ...over });
const UPLOAD = {
  list: [{ key: 'offer', title: 'Checking the job', state: 'done', took: 8 }, { key: 'machine', title: 'Waiting for the machine', state: 'done', took: null },
    { key: 'upload', title: 'Uploading files', state: 'now', took: 600 }, { key: 'copy', title: 'Copying results', state: 'todo', took: null }],
  text: 'Copying <b>m</b>.safetensors from this PC to the machine, which costs money meanwhile.',
  bar: { unit: 'bytes', done: 10_512_000_000, size: 26_280_000_000, speed: 17_520_000, left_s: 900 },
  limits: { used_s: 670, limit_s: 14400, used_usd: 0.093, limit_usd: 2, by_cost: false }, warning: 'It may <i>not</i> fit.',
};

test('an upload shows its step, bar, speed, time left, and time and cost against the limits', async () => {
  const p = await open(() => job({ steps: UPLOAD, progress: { phase: 'Uploading files', moved: { done: 40, size: 100 } } }));
  const html = p.at('#d-steps').innerHTML;
  assert.equal(p.at('#d-steps').hidden, false);
  assert.match(html, /Copying &lt;b&gt;m&lt;\/b&gt;\.safetensors from this PC/);
  assert.match(html, /width:40\.0%/);
  assert.match(html, /10\.5 GB of 26\.3 GB, 17\.5 MB per second, about 15 minutes left/);
  assert.match(html, /11:10 of at most 4:00:00</);
  assert.match(html, /about \$0\.09 of at most \$2\.00/);
  assert.match(html, /notice--warn[^]*It may &lt;i&gt;not&lt;\/i&gt; fit\./);
  assert.match(html, /<td>Checking the job<\/td><td>[^]*?Done<\/span><\/td><td class="tabular">0:08</);
  assert.match(html, /<td>Waiting for the machine<\/td>[^]*?>not known</);
  assert.match(html, /aria-current="step"><td>Uploading files<\/td>[^]*?Now<\/span><\/td><td class="tabular">10:00</);
  assert.match(html, /<td>Copying results<\/td>[^]*?To come<\/span><\/td><td class="tabular"></);
  assert.match(p.at('#d-tiles').innerHTML, /Uploading files/);
});

test('the job list says how far an upload is', async () => {
  const p = await open(() => job());
  const j = job({ progress: { phase: 'Uploading files', detail: 'file 1 of 2', moved: { done: 455, size: 1000 } } });
  assert.equal(p.call('phaseText', j), 'Uploading files 45% (file 1 of 2)');
  assert.match(p.call('progressBar', j), /aria-valuenow="45"[^]*width:45\.5%/);
  assert.match(p.call('progressBar', job({ progress: { step: 1, steps: 4 } })), /width:25%/);
});

test('a copy whose size nobody knows, counted steps, and a job without steps', async () => {
  const p = await open(() => job());
  assert.match(p.detail().innerHTML, /id="d-steps" hidden/);
  assert.equal(p.at('#d-steps').innerHTML, '');
  assert.equal(p.call('stepsCard', undefined), '');
  const html = p.call('stepsCard', { list: UPLOAD.list, text: 'x', bar: { unit: 'bytes', done: 5000, size: null } });
  assert.match(html, /fill--busy[^]*5 kB copied</);
  assert.match(p.call('stepsCard', { list: UPLOAD.list, text: 'x', bar: { unit: 'steps', done: 360, size: 720, left_s: 300 } }), /360 of 720, about 5 minutes left at the present speed/);
  assert.match(p.call('stepsCard', { list: [{ key: 'copy', title: 'Copying results', state: 'stopped', took: 5 }] }), /Ended here/);
});

const PYNVML = '/x/torch/cuda/__init__.py:61: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead.\n  import pynvml  # type: ignore[import]\n';
const lines = (rows) => plain(rows).map((x) => x.line);

test('an older log: the machine\'s last lines, printed at every look, are shown once', async () => {
  const p = await open(() => job());
  const state = p.run('newLog()');
  const text = `Vast instance 5 created (x)\nstarting\nCloning\nstarting\nCloning\nCollecting\n${PYNVML}running\nCollecting\n${PYNVML}[mqo] calibration run 1/2 seed=1\nrunning\n[mqo] calibration run 1/2 seed=1\n[mqo] calibration run 2/2 seed=2\n`;
  assert.deepEqual(lines(p.call('logLines', state, text, [], true)), ['Vast instance 5 created (x)', 'starting', 'Cloning', 'Collecting',
    'running', '[mqo] calibration run 1/2 seed=1', '[mqo] calibration run 2/2 seed=2']);
  // the next piece of the same log goes on where this one ended
  assert.deepEqual(lines(p.call('logLines', state, 'running\n[mqo] calibration run 2/2 seed=2\ncomplete\n[mqo] calibration run 2/2 seed=2\n[mqo] done: x\n', [], true)), ['complete', '[mqo] done: x']);
});

test('lines of this PC are never taken for repeats, and times stand in front when they are known', async () => {
  const p = await open(() => job());
  assert.deepEqual(lines(p.call('logLines', p.run('newLog()'), 'running\na\nrunning\na\n', [], false)), ['running', 'a', 'running', 'a']);
  const rows = p.call('logLines', p.run('newLog()'), `a <b>\r\n${PYNVML}10%\r20%\nb`, [1000, 1001, 1001, null, 1003], true);
  assert.deepEqual(plain(rows), [{ line: 'a <b>', time: 1000 }, { line: '20%', time: null }, { line: 'b', time: 1003 }]);
  assert.match(p.call('logRow', plain(rows)[0]), /<span class="app">\d.*<\/span> a &lt;b&gt;<\/span>\n$/);
  assert.equal(p.call('logRow', plain(rows)[1]), '<span class="">20%</span>\n');
});

test('the whole log is read piece by piece when it is asked for', async () => {
  const pieces = { '-1': ['tail\n', 90, 95, true], 0: ['one\n', 0, 40, false], 40: ['two\n', 40, 90, false], 90: ['tail\n', 90, 95, false], 95: ['', 95, 95, false] };
  const p = await open((offset) => {
    const [text, start, end, reset] = pieces[Number.isNaN(offset) ? 95 : offset];
    return job({ log: { text, start, end, reset, size: 95, times: [] } });
  });
  assert.match(p.at('#d-log').innerHTML, /^<span class="">tail/);
  assert.equal(p.at('#d-whole').hidden, false);
  p.at('#d-whole').on.click();
  await settle();
  await settle();
  assert.deepEqual(p.asked, [-1, 0, 40, 90]);
  assert.deepEqual(p.at('#d-log').innerHTML.match(/one|two|tail/g), ['one', 'two', 'tail']);
  assert.equal(p.at('#d-whole').hidden, true);
});

test('the whole log is asked for while an answer is on its way: nothing of it is lost', async () => {
  const pieces = { '-1': ['tail\n', 90, 95, true], 0: ['one\n', 0, 90, false], 90: ['tail\n', 90, 95, false], 95: ['', 95, 95, false] };
  const p = await open((offset) => {
    const [text, start, end, reset] = pieces[Number.isNaN(offset) ? 95 : offset];
    return job({ log: { text, start, end, reset, size: 95, times: [] } });
  });
  p.call('renderDetail', p.detail());  // a poll, whose answer is not here yet
  p.at('#d-whole').on.click();
  await settle();
  await settle();
  assert.deepEqual(p.asked, [-1, 95, 0, 90]);
  assert.deepEqual(p.at('#d-log').innerHTML.match(/one|two|tail/g), ['one', 'tail']);
});

// ---- the dashboard's Job builder ----
function builder(draft) {
  const html = fs.readFileSync(path.join(root, 'dashboard/index.html'), 'utf8');
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1].replace('  init();\n})();', '  globalThis.api = { buildJobJson, loadJobDraftFromStorage };\n  renderExtraFilesRows = function () {};\n})();');
  const elements = {};
  const el = (id) => (elements[id] ||= { value: '', textContent: '', hidden: false, checked: false, style: {}, addEventListener() {}, classList: { toggle() {}, add() {}, remove() {} } });
  const store = { mqo_job_draft: JSON.stringify(draft) };
  const context = { document: { getElementById: el, querySelectorAll: () => [], querySelector: () => null, createElement: () => el('new') }, window: { addEventListener() {} },
    localStorage: { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = v; } }, setTimeout() {}, console };
  vm.runInNewContext(script, context);
  el('job-target').value = 'local';
  context.api.loadJobDraftFromStorage();
  context.api.buildJobJson();
  return JSON.parse(el('job-json-textarea').value);
}
const draft = (over) => ({ schema: 'mqo/1', kind: 'job', name: 'x', vast: { instance_id: 4711, max_hours: 3 }, ...over });

test('the job builder keeps a job for the user\'s own instance as it is', () => {
  const job = builder(draft({ target: 'instance' }));
  assert.deepEqual([job.target, job.vast.instance_id, job.vast.max_hours], ['instance', 4711, 3]);
  assert.deepEqual([builder(draft({ target: 'instance', vast: {} }))].map((j) => [j.target, j.vast.instance_id]), [['instance', null]]);
  assert.equal('instance_id' in builder(draft({ target: 'vast' })).vast, false);
  assert.equal(builder(draft({ target: 'moon', name: 'other' })).name === 'other', false);  // not loaded at all
});

test('when the page drops the first lines of a long log, the whole log can be asked for', async () => {
  const p = await open(() => job({ log: { text: 'a\n', start: 0, end: 2, size: 2, reset: true, times: [1] } }));
  assert.equal(p.at('#d-whole').hidden, true);
  const log = p.at('#d-log');
  log.childNodes = Array.from({ length: 6001 }, () => ({}));
  log.removeChild = () => log.childNodes.shift();
  p.run("S.logEnd = 2");
  await p.call('renderDetail', p.detail());
  await settle();
  assert.equal(log.childNodes.length, 5000);
  assert.equal(p.at('#d-whole').hidden, false);
});
