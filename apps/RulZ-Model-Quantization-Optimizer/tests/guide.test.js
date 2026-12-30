// The guided New job page (mqo/app/static/guide.js): the list of changes, what it adds by itself, what it shows and
// what it sends. A small mock stands in for the app's /api/guide routes. node --test tests/guide.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const statics = path.resolve(__dirname, '..', 'mqo/app/static');
const source = fs.readFileSync(path.join(statics, 'guide.js'), 'utf8');
const plain = (v) => JSON.parse(JSON.stringify(v));  // objects made in the vm have its prototypes

const TEMPLATE = { schema: 'mqo/1', kind: 'job', name: 'job', target: 'local', model: { source: '' }, workflow: '', extra_files: [], model_node: null,
  calibration: { prompts: ['a fox'], seeds: [1, 2], steps: 8 }, measure: { formats: ['int8_convrot'], sensitivity: { enabled: true, steps: 4 } },
  local: { comfy_root: 'C:/ai/ComfyUI' }, vast: { gpu_names: ['RTX 5090'], max_total_usd: 6, max_hours: 4 } };
const INFO = { gpus: [{ index: 1, name: 'RTX 5060 Ti', vram_gb: 16 }], gpu_error: null, formats: ['int8_convrot', 'nvfp4'], vast_key: true, job_dir: 'D:/jobs',
  template: TEMPLATE, example_workflows: [], levels: {
    run: { quick: [{ path: ['calibration', 'steps'], value: 2 }], standard: [{ path: ['calibration', 'steps'], value: 8 }], thorough: [{ path: ['calibration', 'steps'], value: 20 }] },
    depth: { quick: [], standard: [], thorough: [] } } };
const WORKFLOW = { ok: true, loader: { node: '1', class_type: 'UNETLoader', file: 'm.safetensors', local_path: 'C:/m/m.safetensors' }, loaders: [],
  files: [{ node: '2', comfy_folder: 'vae', name: 'v.safetensors', local_path: 'C:/m/v.safetensors' }, { node: '3', comfy_folder: 'clip', name: 'c.safetensors', local_path: null }],
  inputs: [{ node: '4', name: 'ref.png', local_path: 'C:/in/ref.png' }], prompts: ['a found prompt <b>'] };

// guide.js with stand-ins for what app.js gives it. `calls` is what the page asked the app.
function load({ storage = {}, check = () => [], save } = {}) {
  const calls = [];
  const dialogs = [];
  const pages = [];
  const window = { localStorage: { getItem: (k) => (k in storage ? storage[k] : null), setItem: (k, v) => { storage[k] = String(v); }, removeItem: (k) => { delete storage[k]; } } };
  let guide;
  const api = async (route, body) => {
    calls.push([route, plain(body ?? null)]);
    if (route === '/api/guide/info') return plain(INFO);
    if (route === '/api/guide/workflow') return plain(WORKFLOW);
    if (route === '/api/guide/model') {
      const page = body.source.match(/^https:\/\/huggingface\.co\/(.+)\/blob\/main\/(.+)$/);
      return { ok: true, kind: page ? 'remote' : 'file', source: page ? `hf:${page[1]}/${page[2]}` : body.source, name: 'big.safetensors', path: body.source, can_prune: true, stacks: [] };
    }
    const made = () => guide.pure.applyChanges(TEMPLATE, body.changes);
    if (route === '/api/guide/check') return { problems: check(made()), run_dir: 'D:/runs/x', target: 'D:/jobs/x.json', job: made(), bigints: [] };
    if (route === '/api/guide/save') {
      if (save) return save(body);
      return { origin: { kind: 'file', path: 'D:/jobs/x.json', rev: 'abc' }, job: made(), bigints: [], saved: true, copied: false, run_dir: 'D:/runs/x' };
    }
    return { id: 'j1' };
  };
  const context = { window, api, console, setTimeout: () => 0, clearTimeout() {},
    esc: (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])),
    icon: () => '<svg></svg>', bytes: (n) => `${n} B`, toast() {}, S: { state: { job_files: [] } }, refresh: async () => {}, setPage: (p) => pages.push(p),
    pickPath() {}, confirmDialog: (d) => dialogs.push(d), vastRent: (usd, hours) => `rent ${usd} ${hours}` };
  vm.createContext(context);
  vm.runInContext(source, context);
  guide = window.Guide;
  return { guide, pure: guide.pure, T: guide.test, calls, dialogs, pages, storage, context, api };
}
const settle = () => new Promise((r) => setImmediate(r));
// A guide on the given goal, with the app's information, and everything the server is asked answered.
async function open(goal, opts) {
  const p = load(opts);
  p.T.fresh();
  await p.T.loadInfo();
  p.T.ACTS.goal(goal);
  p.sync = async () => { for (let i = 0; i < 3; i++) { p.T.sync(); await settle(); } };
  await p.sync();
  return p;
}
const changesTo = (p, key) => plain(p.T.state.changes).filter((c) => c.path[0] === key);

test('a control put back to what it was drops its change', () => {
  const { pure } = load();
  const base = { a: { b: 1 }, list: ['x', 'y'] };
  let ch = pure.setValue(base, [], ['a', 'b'], 2);
  ch = pure.setValue(base, ch, ['a', 'b'], 3);
  assert.deepEqual(plain(ch), [{ path: ['a', 'b'], value: 3 }]);
  assert.equal(pure.setValue(base, ch, ['a', 'b'], 1).length, 0);
  assert.equal(pure.setValue(base, [], ['a', 'b'], 1).length, 0);  // untouched adds nothing
  assert.equal(pure.setValue(base, [], ['a', 'c'], undefined).length, 0);
});

test('list items are changed by index; an added item taken back leaves nothing', () => {
  const { pure } = load();
  const base = { list: ['x', 'y'] };
  let ch = pure.addItem(base, [], ['list'], 'z');
  ch = pure.setValue(base, ch, ['list', 2], 'zz');
  assert.deepEqual(plain(ch), [{ path: ['list', 2], value: 'zz' }]);
  assert.equal(pure.removeItem(base, ch, ['list', 2]).length, 0);
  assert.deepEqual(plain(pure.removeItem(base, [], ['list', 0])), [{ path: ['list', 0], remove: true }]);
  assert.deepEqual(plain(pure.applyChanges(base, pure.setList(base, [], ['list'], ['x', 'q', 'r'])).list), ['x', 'q', 'r']);
});

test('a list the job does not have is set whole', () => {
  const { pure } = load();
  assert.deepEqual(plain(pure.addItem({}, [], ['input_files'], { name: 'a' })), [{ path: ['input_files'], value: [{ name: 'a' }] }]);
});

test('an integer too large for the page stays text and is sent as "int"', () => {
  const { pure } = load();
  const base = pure.fromServer({ seeds: [18446744073709552000] }, [{ path: ['seeds', 0], text: '18446744073709551615' }]);
  assert.equal(base.seeds[0].__big, '18446744073709551615');
  assert.equal(pure.setValue(base, [], ['seeds', 0], pure.intValue('18446744073709551615')).length, 0);
  assert.deepEqual(plain(pure.setValue(base, [], ['seeds', 0], pure.intValue('18446744073709551614'))), [{ path: ['seeds', 0], int: '18446744073709551614' }]);
});

test('levels: applied, recognised, and Custom when nothing matches; sampled steps are lowered', () => {
  const { pure } = load();
  assert.equal(pure.levelName(INFO, 'run', TEMPLATE), 'standard');
  const ch = pure.applyLevel(INFO, 'run', 'quick', TEMPLATE, []);
  const job = pure.applyChanges(TEMPLATE, ch);
  assert.equal(job.calibration.steps, 2);
  assert.equal(job.measure.sensitivity.steps, 2);
  assert.equal(pure.levelName(INFO, 'run', job), 'quick');
  assert.equal(pure.levelName(INFO, 'run', { calibration: { steps: 5 } }), 'custom');
});

test('steps by goal', () => {
  const { pure } = load();
  const steps = (goal, more) => plain(pure.stepsFor({ goal, origin: { kind: 'new' }, ...more }));
  assert.deepEqual(steps('run'), ['goal', 'model', 'workflow', 'scenes', 'where', 'review']);
  assert.deepEqual(steps('depth'), steps('run'));
  assert.deepEqual(steps('prune'), ['goal', 'model', 'blocks', 'newfile', 'review']);
  assert.deepEqual(steps('lora'), ['goal', 'lora', 'smaller', 'newfile', 'review']);
  assert.deepEqual(steps('mix', { mix: 'verify' }), ['goal', 'mix', 'jobfile', 'recipe', 'review']);
  assert.deepEqual(steps('open'), ['goal', 'job']);
  assert.deepEqual(steps('open', { origin: { kind: 'file' } }), ['goal', 'job', 'model', 'workflow', 'scenes', 'where', 'review']);
});

test('names, block counts and protected blocks', () => {
  const { pure } = load();
  assert.equal(pure.modelName('hf:owner/repo@0123abcd/diffusion_models/x.safetensors'), 'x');
  assert.equal(pure.modelName('civitai:42'), 'civitai-42');
  assert.equal(pure.suggestOut('C:\\m\\a.safetensors', 3), 'C:\\m\\a_minus3.safetensors');
  assert.equal(pure.countBlocks('blocks:6-11,13'), 7);
  assert.equal(pure.countBlocks('double_blocks:3 single_blocks:5-9'), 6);
  assert.deepEqual(plain(pure.parseProtect('0, 2-3')), { blocks: [0, 2, 3] });
  assert.equal(pure.protectText({ blocks: [0], single_blocks: [1, 2] }), 'blocks:0 single_blocks:1,2');
  assert.equal(pure.parseProtect('zero'), null);
  assert.deepEqual(plain(pure.hiddenSettings({ name: 'a', compare: {}, vast: { min_ram_gb: 48, image: null }, model: { source: 'x' } })), ['compare', 'vast.min_ram_gb']);
});

test('the old builder\'s draft is offered only when it was changed, with the old WSL paths replaced', () => {
  const { pure } = load();
  const same = { schema: 'mqo/1', kind: 'job', name: 'flux2-klein-9b-mix', workflow: 'workflows/flux2klein_calib.json',
    model: { source: 'hf:black-forest-labs/FLUX.2-klein-9B/flux-2-klein-9b.safetensors' },
    calibration: { prompts: ['a red fox in snow', 'cinematic portrait of an astronaut under neon rain', 'intricate clockwork owl perched on brass gears'] } };
  assert.equal(pure.draftChanges(JSON.stringify(same)), null);
  assert.equal(pure.draftChanges(''), null);
  const ch = plain(pure.draftChanges(JSON.stringify({ ...same, name: 'mine', local: { comfy_root: '/home/me/ComfyUI' } })));
  assert.deepEqual(ch.map((c) => c.path[0]), ['name', 'workflow', 'model', 'calibration', 'local']);
  assert.equal(ch[4].value.comfy_root, 'C:/ai/ComfyUI');

  const storage = { mqo_job_draft: JSON.stringify({ ...same, name: 'mine' }) };
  const p = load({ storage });
  assert.equal(p.T.findOffer().type, 'draft');
  storage.mqo_guide_draft_answered = 'no';
  assert.equal(p.T.findOffer(), null);
  assert.ok(storage.mqo_job_draft);
});

test('a new job: name from the model, the one graphics card, and on vast.ai the found files, without touching the changes', async () => {
  const p = await open('run');
  p.T.ACTS.target('vast');
  p.T.plainField('x', '');  // nothing
  p.T.edit(() => { p.T.state.changes = p.pure.setValue(p.T.state.base, p.T.state.changes, ['model', 'source'], 'C:/m/big.safetensors'); });
  p.T.edit(() => { p.T.state.changes = p.pure.setValue(p.T.state.base, p.T.state.changes, ['workflow'], 'C:/w.json'); });
  await p.sync();
  const sent = p.calls.filter((c) => c[0] === '/api/guide/check').pop()[1];
  const job = plain(p.pure.applyChanges(TEMPLATE, sent.changes));
  assert.equal(job.name, 'big');
  assert.equal(job.local.cuda_device, 1);
  assert.deepEqual(job.extra_files, [{ comfy_folder: 'vae', name: 'v.safetensors', source: 'C:/m/v.safetensors' }]);
  assert.deepEqual(job.input_files, [{ source: 'C:/in/ref.png', name: 'ref.png' }]);
  assert.equal(changesTo(p, 'extra_files').length + changesTo(p, 'input_files').length + changesTo(p, 'name').length, 0);
  // the path for the file that was not found goes in beside the added one
  p.T.plainField('file:clip/c.safetensors', 'D:/c.safetensors');
  assert.deepEqual(plain(p.pure.applyChanges(TEMPLATE, p.pure.autoChanges(p.T.state))).extra_files.map((f) => f.name), ['c.safetensors', 'v.safetensors']);
});

test('an opened job: lists are never changed by the page itself', () => {
  const { pure } = load();
  const st = { origin: { kind: 'file' }, goal: 'run', base: { ...TEMPLATE, target: 'vast' }, changes: [], workflow: WORKFLOW, info: INFO, own: {} };
  assert.deepEqual(plain(pure.autoChanges(st)), []);
});

test('the page: step path, cards and ticket agree; Start waits for the problems; text is escaped', async () => {
  const p = await open('run', { check: (job) => (job.model.source ? [] : [{ step: 'model', level: 'block', text: 'Choose a <model>.' }]) });
  let v = p.T.view();
  for (const html of [v.path, v.cards, v.ticket]) assert.match(html, /RTX 5060 Ti/);
  assert.match(v.cards, /Step 1 of 6/);
  assert.match(v.path, /rz-path__flag/);
  assert.match(v.ticket, /Choose a &lt;model&gt;\./);
  assert.match(v.ticket, /data-act="start"[^>]*disabled/);
  assert.match(v.ticket, /Go to Model/);
  p.T.edit(() => { p.T.state.changes = p.pure.setValue(p.T.state.base, p.T.state.changes, ['model', 'source'], 'C:/m/big.safetensors'); });
  assert.equal(p.T.ready(), false);  // not before the server has seen the edit
  p.T.edit(() => { p.T.state.changes = p.pure.setValue(p.T.state.base, p.T.state.changes, ['workflow'], 'C:/w.json'); });
  await p.sync();
  assert.equal(p.T.ready(), true);
  v = p.T.view();
  assert.match(v.ticket, /Ready to start/);
  assert.match(v.cards, /a found prompt &lt;b&gt;/);
  assert.doesNotMatch(v.cards, /<b>"/);
});

test('the block test offers only this PC\'s cards, and Remove blocks its measured sets without calling one best', async () => {
  const d = await open('depth');
  const html = d.T.view().cards;
  assert.match(html, /always runs on this PC/);
  assert.doesNotMatch(html, /vast\.ai/);
  const p = await open('prune');
  p.T.state.sets = [{ names: ['a'], size: 7, drop: 'blocks:6-11,13', change: 0.05, speedup: 1.19 }];
  p.T.state.plain.model = 'C:/m/a.safetensors';
  p.T.ACTS.set('0');
  assert.equal(p.T.state.plain.drop, 'blocks:6-11,13');
  assert.equal(p.T.state.plain.out, 'C:/m/a_minus7.safetensors');
  await p.sync();
  assert.match(p.T.view().cards, /Output changes by 5\.0%/);
  assert.doesNotMatch(p.T.view().cards, /best/i);
  await p.T.runCommand();
  assert.deepEqual(p.calls.filter((c) => c[0] === '/api/jobs')[0][1], { kind: 'blocks-prune', model: 'C:/m/a.safetensors', drop: 'blocks:6-11,13', out: 'C:/m/a_minus7.safetensors' });
});

async function readyRun(opts) {
  const p = await open('run', opts);
  p.T.edit(() => { p.T.state.changes = p.pure.setValue(p.T.state.base, p.T.state.changes, ['model', 'source'], 'C:/m/big.safetensors'); });
  await p.sync();
  return p;
}
const jobs = (p) => p.calls.filter((c) => c[0] === '/api/jobs').map((c) => c[1]);

test('Start saves, then submits with the saved file and its revision; Check the plan is a dry run', async () => {
  const p = await readyRun();
  await p.T.run(true);
  assert.deepEqual(jobs(p), [{ kind: 'dry-run', job_file: 'D:/jobs/x.json', rev: 'abc' }]);
  assert.equal(p.T.state.changes.length, 0);  // what was saved is not sent again
  assert.deepEqual(p.pages, ['jobs']);
});

test('on vast.ai Start asks first, with the saved job\'s amounts, and rents nothing until the answer', async () => {
  const p = await readyRun();
  p.T.ACTS.target('vast');
  await p.sync();
  await p.T.run(false);
  assert.equal(jobs(p).length, 0);
  assert.equal(p.dialogs.length, 1);
  assert.equal(p.dialogs[0].body, 'rent 6 4');
  await p.dialogs[0].action();
  assert.deepEqual(jobs(p), [{ kind: 'run', job_file: 'D:/jobs/x.json', rev: 'abc', rent_ok: true }]);
});

test('a file that changed on disk is not saved over: copy or reload, no second try by itself', async () => {
  let tries = 0;
  const p = await readyRun({ save: () => { tries++; throw Object.assign(new Error('changed'), { status: 409, code: 'changed' }); } });
  await p.T.run(false);
  assert.equal(tries, 1);
  assert.equal(jobs(p).length, 0);
  const v = p.T.view();
  assert.match(v.ticket, /Save as a copy/);
  assert.match(v.ticket, /Reload the file/);
  assert.ok(p.T.state.changes.length);
});

test('unsaved edits are kept and offered back, not applied by themselves', async () => {
  const p = await readyRun();
  assert.ok(p.storage.mqo_guide);
  const again = load({ storage: p.storage });
  again.T.fresh();
  await again.T.loadInfo();
  assert.equal(again.T.state.offer.type, 'resume');
  assert.ok(p.storage.mqo_guide);  // loading does not write over it
  assert.match(again.T.view().offer, /Continue where you left off/);
  assert.equal(again.T.state.changes.length, 0);
  await again.T.resume();
  assert.equal(again.T.state.goal, 'run');
  assert.ok(again.T.state.changes.length);
});

test('a command waits for the answer about the model on the page, and a click that leaves a field starts it', async () => {
  const p = load();
  p.T.fresh();
  p.context.api = async (route, body) => (route === '/api/guide/model'
    ? { ok: true, kind: 'file', source: body.source, name: 'm', path: body.source, bytes: 1, stacks: [{ name: 'blocks', count: 4 }], can_prune: true, pruned: { blocks: { original: 6, kept: 4 } } }
    : p.api(route, body));
  await p.T.loadInfo();
  p.T.ACTS.goal('lora');
  p.T.edit(() => { p.T.plainField('lora', 'C:/l'); p.T.plainField('out', 'C:/o'); p.T.plainField('smaller', 'C:/a'); });
  assert.equal(p.T.ready(), false);  // not asked yet
  p.T.sync(); await settle();
  assert.equal(p.T.ready(), true);
  assert.match(p.T.view().cards, /2 of 6 blocks/);
  p.T.edit(() => p.T.plainField('out', 'C:/o'));  // leaving a field reports its value once more
  assert.equal(p.T.ready(), true);
  p.T.edit(() => p.T.plainField('smaller', 'C:/b'));
  assert.equal(p.T.ready(), false);
});

test('unsaved edits of a list item are only offered for the file they were made in', async () => {
  const job = (files) => ({ ...plain(TEMPLATE), extra_files: files });
  const a = { comfy_folder: 'vae', name: 'a', source: 'C:/a' }, b = { ...a, name: 'b' };
  for (const [now, change, lost] of [[[b, a], { path: ['extra_files', 0, 'source'], value: 'C:/x' }, true],
    [[a], { path: ['extra_files', 0, 'source'], value: 'C:/x' }, false], [[b, a], { path: ['name'], value: 'x' }, false],
    [[b, a], { path: ['extra_files'], value: [a, b] }, true], [[a], { path: ['extra_files'], value: [a, b] }, false]]) {
    const kept = { goal: 'open', origin: { kind: 'file', path: 'D:/j/a.json', rev: 'r1' }, base: job([a]), changes: [change], plain: {} };
    const p = load({ storage: { mqo_guide: JSON.stringify(kept) } });
    p.context.api = async (route, body) => (route === '/api/guide/open'
      ? { origin: { ...kept.origin, rev: 'r2' }, job: job(now), bigints: [], in_place: true, why_copy: null, run_dir: 'D:/r', actions: ['run'] } : p.api(route, body));
    p.T.fresh();
    await p.T.loadInfo();
    await p.T.resume();
    assert.equal(!!p.T.state.offer.lost, lost);
    assert.equal(/Apply my edits/.test(p.T.view().offer), !lost);
  }
});

test('a file that changes again before the edits are applied is checked again', async () => {
  const a = { comfy_folder: 'vae', name: 'a', source: 'C:/a' };
  const job = (files) => ({ ...plain(TEMPLATE), extra_files: files });
  const kept = { goal: 'open', origin: { kind: 'file', path: 'D:/j/a.json', rev: 'r1' }, base: job([a]), changes: [{ path: ['extra_files', 0, 'source'], value: 'C:/x' }], plain: {} };
  for (const [last, files] of [['r3', [{ ...a, name: 'b' }, a]], ['r2', [a]]]) {
    const p = load({ storage: { mqo_guide: JSON.stringify(kept) } });
    let now = ['r2', [a]];
    p.context.api = async (route, body) => (route === '/api/guide/open'
      ? { origin: { ...kept.origin, rev: now[0] }, job: job(now[1]), bigints: [], in_place: true, why_copy: null, run_dir: 'D:/r', actions: ['run'] } : p.api(route, body));
    p.T.fresh();
    await p.T.loadInfo();
    await p.T.resume();
    assert.match(p.T.view().offer, /Apply my edits/);
    now = [last, files];
    await p.T.resume();
    if (last === 'r3') assert.equal(p.T.state.offer.lost, true);
    else { assert.equal(p.T.state.offer, null); assert.equal(p.T.state.changes.length, 1); }
  }
});

test('an opened job: the actions its file allows, the settings not shown, and missing files added only on request', async () => {
  const p = load();
  p.T.fresh();
  await p.T.loadInfo();
  const job = { ...plain(TEMPLATE), target: 'vast', workflow: 'w.json', model: { source: 'C:/m/a.safetensors' }, compare_extra: 1 };
  const answer = { origin: { kind: 'file', path: 'D:/j/a.json', rev: 'r1' }, job, bigints: [], in_place: false, why_copy: 'example', run_dir: 'D:/r', actions: ['run', 'measure'] };
  const real = p.T.state;
  p.context.api = async (route, body) => (route === '/api/guide/open' ? answer : p.api(route, body));
  await p.T.openFile(answer.origin.path);
  assert.notEqual(p.T.state, real);
  for (let i = 0; i < 3; i++) { p.T.sync(); await settle(); }
  const cards = p.T.view().cards;
  assert.match(cards, /Run it/);
  assert.match(cards, /Measure only/);
  assert.doesNotMatch(cards, /Calibrate only/);
  assert.match(cards, /does not show \(compare_extra\)/);
  assert.match(cards, /This is an example/);
  assert.match(cards, /Add to the files to upload/);
  assert.match(cards, /Run on this PC instead/);
  assert.equal(p.T.state.changes.length, 0);
  p.T.ACTS['add-file']('vae/v.safetensors');
  assert.deepEqual(plain(p.T.state.changes), [{ path: ['extra_files', 0], value: { comfy_folder: 'vae', name: 'v.safetensors', source: 'C:/m/v.safetensors' } }]);
});

test('a finished block test leads to Remove blocks, removed blocks to Fit a LoRA', async () => {
  const app = fs.readFileSync(path.join(statics, 'app.js'), 'utf8');
  const fn = app.slice(app.indexOf('async function nextStep'), app.indexOf('function cleanupNotice'));
  const begun = [];
  let asked = 0;
  const context = { S: {}, window: { Guide: { begin: (...a) => begun.push(plain(a)) } },
    api: async () => { asked++; return { complete: true, model: 'C:/m/a.safetensors', sets: [{ drop: 'blocks:1' }] }; } };
  vm.createContext(context);
  vm.runInContext(fn, context);
  const depth = { status: 'succeeded', command: 'depth', results: { dir: 'D:/r', files: [{ name: 'depth.json', mtime: 1, bytes: 2 }] } };
  (await context.nextStep(depth)).go();
  await context.nextStep(depth);
  assert.equal(asked, 1);  // once per file, not on every poll
  (await context.nextStep({ status: 'succeeded', command: 'blocks', args: ['prune', 'a', '--drop=1', '--out', 'C:/m/a_minus1.safetensors'] })).go();
  assert.deepEqual(begun, [['prune', { plain: { model: 'C:/m/a.safetensors' }, sets: [{ drop: 'blocks:1' }] }], ['lora', { plain: { smaller: 'C:/m/a_minus1.safetensors' } }]]);
  assert.equal(await context.nextStep({ status: 'failed', command: 'depth' }), null);
});

test('a pasted page address is stored as the server gives it, also after the field is left', async () => {
  const p = await open('run');
  const url = 'https://huggingface.co/o/r/blob/main/m.safetensors';
  const field = { dataset: { key: 'model.source', path: '["model","source"]', type: 'text' }, type: 'text', value: url, closest: () => null };
  p.T.onField(field);
  await p.sync();
  const stored = () => plain(p.T.state.changes).find((c) => c.path.join() === 'model,source').value;
  assert.equal(stored(), 'hf:o/r/m.safetensors');
  p.T.onField(field);  // the change event when the field is left still holds the typed text
  assert.equal(stored(), 'hf:o/r/m.safetensors');
});

test('spaces and quotes around a pasted address are not kept', async () => {
  const p = await open('run');
  const type = (path, value) => p.T.onField({ dataset: { key: path.join('.'), path: JSON.stringify(path), type: 'text' }, type: 'text', value, closest: () => null });
  const job = () => p.pure.applyChanges(p.T.state.base, p.T.state.changes);
  type(['model', 'source'], ' hf:o/r/m.safetensors ');
  type(['workflow'], '"C:/my flows/w.json" ');
  p.T.ACTS['add-item']('extra_files');
  type(['extra_files', 0, 'source'], 'hf:o/r/enc.safetensors \n');
  assert.equal(job().model.source, 'hf:o/r/m.safetensors');
  assert.equal(job().workflow, 'C:/my flows/w.json');
  assert.equal(job().extra_files[0].source, 'hf:o/r/enc.safetensors');
  p.T.onField({ dataset: { key: 'x', plain: 'file:vae/v2.safetensors' }, type: 'text', value: 'hf:o/r/v2.safetensors ', closest: () => null });
  assert.equal(job().extra_files.find((f) => f.name === 'v2.safetensors').source, 'hf:o/r/v2.safetensors');
});

test('found files are still added on vast.ai after a missing one was filled in first; a removed one stays out', async () => {
  const p = await open('run');
  p.T.edit(() => { p.T.state.changes = p.pure.setValue(p.T.state.base, p.T.state.changes, ['workflow'], 'C:/w.json'); });
  await p.sync();
  p.T.plainField('file:clip/c.safetensors', 'D:/c');
  p.T.plainField('file:clip/c.safetensors', 'D:/c.safetensors');
  p.T.ACTS.target('vast');
  await p.sync();
  const job = () => plain(p.pure.applyChanges(TEMPLATE, p.pure.autoChanges(p.T.state)));
  assert.deepEqual(job().extra_files.map((f) => [f.name, f.source]), [['c.safetensors', 'D:/c.safetensors'], ['v.safetensors', 'C:/m/v.safetensors']]);
  assert.deepEqual(job().input_files.map((f) => f.name), ['ref.png']);
  p.T.ACTS['del-item']('extra_files:1');
  assert.deepEqual(job().extra_files.map((f) => f.name), ['c.safetensors']);
});

test('typing the path of a job to open is not an unsaved edit', async () => {
  const p = await open('open');
  p.T.plainField('openPath', 'D:/j/a.json');
  p.T.ACTS.goal('run');
  assert.equal(p.dialogs.length, 0);
});

test('the run folder: chosen for you until the user sets a full path, kept for a copy, dropped when cleared', async () => {
  const p = await readyRun();
  const field = (value) => ({ dataset: { key: 'output.dir', path: '["output","dir"]', type: 'text' }, type: 'text', value, closest: () => null });
  const dirs = () => plain(p.T.state.changes).filter((c) => c.path[0] === 'output');
  assert.match(p.T.view().cards, /placeholder="D:\/runs\/x \(chosen for you\)"/);
  p.T.onField(field('E:/runs/mine'));
  assert.deepEqual(dirs(), [{ path: ['output', 'dir'], value: 'E:/runs/mine' }]);
  assert.match(p.T.view().cards, /value="E:\/runs\/mine"/);
  p.T.onField(field('mine'));
  assert.match(p.T.view().cards, /Give the full path of a folder/);
  assert.equal(p.T.ready(), false);
  p.T.onField(field(''));
  assert.deepEqual(dirs(), []);
  // a copy keeps the folder even when it is the one the opened file has
  p.T.state.base.output = { dir: 'D:/old' };
  p.T.state.openInfo = { in_place: false };
  assert.match(p.T.view().cards, /id="g-output.dir"[^>]*value=""/);
  p.T.onField(field('D:/old'));
  assert.deepEqual(dirs(), [{ path: ['output', 'dir'], value: 'D:/old' }]);
});

const rentsError = () => Object.assign(new Error('this rents'), { status: 409, code: 'rents', data: { max_total_usd: 3, max_hours: 2 } });
function refuseRent(p) {
  p.context.api = async (route, body) => {
    const reply = await p.api(route, body);
    if (route === '/api/jobs' && !body.rent_ok) throw rentsError();
    return reply;
  };
}

test('a start the server refuses as renting is asked about, and rent_ok goes only with the OK', async () => {
  for (const goal of ['run', 'custom', 'prune']) {
    const p = goal === 'run' ? await readyRun() : await open('prune');
    refuseRent(p);
    if (goal === 'run') await p.T.run(false);
    else if (goal === 'custom') { p.T.state.plain.args = 'run x.json'; await p.T.ACTS.custom(); }
    else { Object.assign(p.T.state.plain, { model: 'C:/m/a.safetensors', drop: '1', out: 'C:/m/b.safetensors' }); await p.sync(); await p.T.runCommand(); }
    assert.equal(p.dialogs.length, 1, goal);
    assert.equal(p.dialogs[0].body, 'rent 3 2');
    assert.equal(jobs(p).length, 1);
    assert.equal(jobs(p)[0].rent_ok, undefined);
    assert.equal(p.T.state.saving, false, goal);
    await p.dialogs[0].action();
    assert.deepEqual(jobs(p)[1], { ...jobs(p)[0], rent_ok: true });
  }
});

test('the vast.ai start asks once, before it posts, and sends rent_ok from the OK', async () => {
  const p = await readyRun();
  refuseRent(p);
  p.T.ACTS.target('vast');
  await p.sync();
  await p.T.run(false);
  assert.equal(jobs(p).length, 0);
  await p.dialogs[0].action();
  assert.equal(p.dialogs.length, 1);
  assert.deepEqual(jobs(p), [{ kind: 'run', job_file: 'D:/jobs/x.json', rev: 'abc', rent_ok: true }]);
});

test('one primary button: Start is in the ticket, the Review card has only secondary ones', async () => {
  const p = await readyRun();
  const v = p.T.view();
  assert.doesNotMatch(v.cards, /rz-btn--primary|data-act="start"/);
  assert.equal(v.ticket.match(/rz-btn--primary/g).length, 1);
  assert.match(v.cards, /data-act="plan"/);
  assert.match(v.cards, /data-act="save"/);
});

// ---- "My vast.ai instance": a machine the user already rents ----
const ACCOUNT = { error: null, balance: 5, instances: [
  { id: 2, label: 'mqo-a-0123abcd', gpu_name: 'RTX 5090', num_gpus: 1, actual_status: 'running', dph_total: 0.5, why_not: 'this program rented it for a job' },
  { id: 3, label: null, gpu_name: 'RTX 4090', num_gpus: 2, actual_status: 'exited', dph_total: 0.3, why_not: 'it is not running' },
  { id: 4711, label: '<img x>', gpu_name: 'RTX <5090>', num_gpus: 1, actual_status: 'running', status_msg: 'success, "up" <b>', dph_total: 0.412, why_not: null },
] };
async function onInstance(account = ACCOUNT, opts) {
  const p = await readyRun(opts);
  const state = { account };
  p.context.api = async (route, body) => {
    if (route !== '/api/vast') return p.api(route, body);
    p.calls.push([route, null]);
    if (state.account instanceof Error) throw state.account;
    return plain(state.account);
  };
  p.T.ACTS.target('instance');
  await settle();
  await p.sync();
  p.account = state;
  return p;
}
const instanceButton = (html, id) => html.match(new RegExp(`<button[^>]*data-act="instance" data-value="${id}"[^]*?</button>`))[0];

test('My vast.ai instance: listed with what cannot be used and why, all of it escaped', async () => {
  const p = await onInstance();
  const { cards } = p.T.view();
  assert.match(cards, /data-value="instance"[^]*My vast\.ai instance[^]*never stopped or destroyed/);
  assert.match(instanceButton(cards, 2), /disabled[^]*Cannot be used: this program rented it/);
  assert.match(instanceButton(cards, 3), /disabled[^]*2× RTX 4090[^]*\$0\.300\/hour[^]*Cannot be used: it is not running/);
  const mine = instanceButton(cards, 4711);
  assert.doesNotMatch(mine, /disabled/);
  assert.match(mine, /tabindex="0"/);
  assert.match(mine, /RTX &lt;5090&gt;[^]*\$0\.412\/hour[^]*&lt;img x&gt; \(instance 4711\)[^]*&quot;up&quot; &lt;b&gt;/);
  assert.doesNotMatch(cards, /<img x>|<b>"|RTX <5090>/);
  assert.ok(cards.indexOf('data-value="4711"') < cards.indexOf('data-value="2"'));  // usable first
  assert.match(cards, /keeps costing money after the job, until you stop it on vast\.ai/);
  assert.match(cards, /Most money for this job[^]*Most hours/);
  assert.doesNotMatch(cards, /Disk to rent|memory to rent|Most per hour|Graphics cards<|Which graphics card/);
  assert.match(cards, /ComfyUI code address/);
});

test('choosing an instance sets the target and the id; leaving the choice takes the id out; nothing rents', async () => {
  const p = await onInstance();
  p.T.edit(() => { p.T.state.changes = p.pure.setValue(p.T.state.base, p.T.state.changes, ['workflow'], 'C:/w.json'); });
  p.T.ACTS.instance('4711');
  await p.sync();
  const job = () => plain(p.pure.applyChanges(TEMPLATE, p.pure.autoChanges(p.T.state)));
  assert.equal(job().target, 'instance');
  assert.equal(job().vast.instance_id, 4711);
  assert.deepEqual(job().extra_files.map((f) => f.name), ['v.safetensors']);  // uploaded, as for a rental
  assert.deepEqual(job().input_files.map((f) => f.name), ['ref.png']);
  const v = p.T.view();
  assert.match(instanceButton(v.cards, 4711), /aria-checked="true"/);
  for (const html of [v.path, v.cards, v.ticket]) assert.match(html, /Your instance 4711, RTX &lt;5090&gt;/);
  await p.T.run(false);
  assert.equal(p.dialogs.length, 0);
  assert.deepEqual(jobs(p), [{ kind: 'run', job_file: 'D:/jobs/x.json', rev: 'abc' }]);
});

test('leaving My vast.ai instance removes instance_id, also from an opened job', async () => {
  const p = await onInstance();
  p.T.ACTS.instance('4711');
  for (const target of ['local', 'vast']) {
    p.T.ACTS.target(target);
    assert.equal(p.pure.applyChanges(TEMPLATE, p.T.state.changes).vast.instance_id, undefined);
    p.T.ACTS.target('instance');
    p.T.ACTS.instance('4711');
  }
  p.T.state.base = { ...plain(TEMPLATE), target: 'instance', vast: { instance_id: 4711, max_total_usd: 3 } };
  p.T.state.changes = [];
  p.T.ACTS.target('local');
  assert.deepEqual(plain(p.T.state.changes), [{ path: ['target'], value: 'local' }, { path: ['vast', 'instance_id'], remove: true }]);
  assert.deepEqual(plain(p.pure.hiddenSettings(p.T.state.base)), []);
});

test('Where: what must be uploaded and what it costs is said there, escaped; nothing of other steps', async () => {
  const p = await onInstance(ACCOUNT, { check: () => [{ step: 'where', level: 'warn', text: '<m>.safetensors (26.3 GB) must be uploaded.' },
    { step: 'model', level: 'warn', text: 'Something about the model.' }] });
  const card = () => p.T.view().cards.match(/<section[^>]*id="g-card-where"[^]*?<\/section>/)[0];
  assert.match(card(), /&lt;m&gt;\.safetensors \(26\.3 GB\) must be uploaded\./);
  assert.doesNotMatch(card(), /<m>|Something about the model/);
  p.T.ACTS.target('local');
  await settle();
  await p.sync();
  assert.doesNotMatch(card(), /must be uploaded/);
});

test('the instance list: loading, an error, no key, none running, the chosen one gone, and Refresh', async () => {
  const p = await onInstance({ instances: [], error: 'vast.ai GET instances/: <HTTP 500>' });
  assert.match(p.T.view().cards, /rz-status--error[^]*&lt;HTTP 500&gt;/);
  p.account.account = { instances: [], error: null };
  p.T.ACTS.account();
  assert.match(p.T.view().cards, /Reading your vast\.ai account/);
  await settle();
  assert.match(p.T.view().cards, /No instance of yours is running/);
  p.T.ACTS.instance('9');
  p.account.account = ACCOUNT;
  p.T.ACTS.account();
  await settle();
  assert.match(p.T.view().cards, /Instance 9, chosen before, is not on your account any more/);
  p.account.account = new Error('gone <away>');
  p.T.ACTS.account();
  await settle();
  assert.match(p.T.view().cards, /gone &lt;away&gt;/);
  p.T.state.info.vast_key = false;
  assert.match(p.T.view().cards, /A vast\.ai key is needed to see your instances/);
  assert.doesNotMatch(p.T.view().cards, /data-act="instance"/);
});

test('the page text for a run on the user\'s own instance never says it is destroyed', () => {
  const app = fs.readFileSync(path.join(statics, 'app.js'), 'utf8');
  const cut = (from, to) => app.slice(app.indexOf(from), app.indexOf(to));
  const dialogs = [];
  const context = { dialogs, esc: (s) => String(s ?? '').replace(/</g, '&lt;'), icon: () => '', api: async () => ({}), refresh() {}, S: {}, toast() {},
    window: {}, confirmDialog: (d) => dialogs.push(d) };
  vm.createContext(context);
  vm.runInContext(cut('function ownNotice', 'const vastRent') + cut('function jobAction', '// New job: the guide'), context);
  const job = { id: 'j', target: 'instance', status: 'running', own_instance: 4711 };
  context.jobAction(job, 'stop');
  context.jobAction(job, 'kill');
  for (const d of dialogs) {
    assert.match(d.body, /not stopped or destroyed/);
    assert.match(d.body, /keeps costing money until you stop it on vast\.ai/);
    assert.doesNotMatch(d.body, /is destroyed first|destroys it|are lost/);
  }
  const done = { ...job, status: 'killed', progress: { run_folder: '/root/mqo-own/0123abcd' } };
  const notice = (more) => context.ownNotice({ ...done, ...more });
  assert.match(notice({ own_stop: { state: 'checking', error: '<x>' } }), /Stopping the job on your instance 4711[^]*&lt;x>/);
  assert.match(notice({ own_stop: { state: 'stopped' } }), /is stopped[^]*was left running/);
  assert.match(notice({ own_stop: { state: 'failed', error: 'no route' } }), /notice--danger[^]*Could not confirm[^]*no route[^]*was left running/);
  assert.match(notice({ own_stop: { state: 'cut short' } }), /tries again when it is opened/);
  assert.match(notice({ progress: { own_unconfirmed: true, own_left: true } }), /Could not confirm/);
  assert.doesNotMatch(notice({}), /Could not confirm/);
  assert.equal(context.ownNotice({ ...job, status: 'failed', progress: {} }), '');  // nothing was started on it
});

test('the vast.ai page: Destroy says when the instance is one picked for a job', async () => {
  const app = fs.readFileSync(path.join(statics, 'app.js'), 'utf8');
  const dialogs = [];
  const button = { dataset: { destroy: '4711' } };
  const on = {};
  const body = { innerHTML: '', addEventListener: (e, fn) => { on[e] = fn; } };
  const account = { instances: [{ id: 4711, label: null, gpu_name: 'RTX 5090', actual_status: 'running', dph_total: 0.4, ours: false, job: null,
    picked: { id: 'j', name: 'mine <1>', status: 'running' } }], balance: 1, error: null };
  const cache = { '#vast-refresh': { addEventListener() {} }, '#count-vast': {}, '#vast-body': body };
  const context = { S: { page: 'vast', vast: account, vastTimer: Date.now() }, $: (sel) => cache[sel], api: async () => account, setPage() {},
    esc: (s) => String(s ?? '').replace(/</g, '&lt;'), icon: () => '', money: (v) => `$${v}`, tile: () => '', statusBadge: (s) => s,
    isActive: (j) => j.status === 'running', confirmDialog: (d) => dialogs.push(d), setHTML: (el, html) => { el.innerHTML = html; } };
  vm.createContext(context);
  vm.runInContext(app.slice(app.indexOf('async function renderVast'), app.indexOf('// Settings')), context);
  await context.renderVast({});
  assert.match(body.innerHTML, /mine &lt;1>[^]*your instance/);
  on.click({ target: { closest: (sel) => (sel === '[data-destroy]' ? button : null) } });
  assert.match(dialogs[0].body, /your own instance: you picked it for the job <b>mine &lt;1><\/b>[^]*still using it/);
});
