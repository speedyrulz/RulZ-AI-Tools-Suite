const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'dashboard/index.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1].replace('  init();\n})();',
  '  globalThis.api = { state, renderVerify, buildExampleVerify, buildJobJson, loadJobDraftFromStorage, initEvents, loadReportObject, buildExampleReport, renderTable, inspectLayer };\n})();');

// A tiny DOM: enough for the code under test, no HTML parsing (the verify tab is built with DOM calls).
class El {
  constructor(tag) {
    this.tag = tag; this.children = []; this._text = ''; this.style = {}; this.attrs = {}; this.listeners = {};
    this.hidden = false; this.className = ''; this.id = ''; this.value = ''; this.checked = false;
    this.classList = { toggle() {}, add() {}, remove() {} };
  }
  set textContent(t) { this._text = String(t); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  set innerHTML(v) { this.children = []; this._text = ''; this._html = String(v); }
  get innerHTML() { return this._html || ''; }
  appendChild(c) { this.children.push(c); return c; }
  querySelector() { return new El('input'); }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener(t, f) { (this.listeners[t] ||= []).push(f); }
  walk(fn) { fn(this); this.children.forEach((c) => c.walk(fn)); }
  all(tag) { const out = []; this.walk((e) => { if (e.tag === tag) out.push(e); }); return out; }
  fire(type) { (this.listeners[type] || []).forEach((f) => f({ target: this })); }
}
const elements = {};
const store = {};
const document = {
  getElementById(id) { return elements[id] ||= Object.assign(new El('div'), { id }); },
  createElement(tag) { return new El(tag); },
  createDocumentFragment() { return new El('frag'); },
  activeElement: null,
  querySelectorAll() { return []; },
};
const context = {
  document, window: { addEventListener() {}, location: { hash: '' } }, setTimeout() {}, console,
  localStorage: { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }, removeItem: (k) => { delete store[k]; } },
};
vm.runInNewContext(script, context);
const { state, renderVerify, buildExampleVerify, buildJobJson, loadJobDraftFromStorage, initEvents, loadReportObject, buildExampleReport, renderTable, inspectLayer } = context.api;
const $ = (id) => document.getElementById(id);

function show(data, images = {}) {
  state.verifyData = data; state.verifyImages = images; state.swipePct = {}; state.verifyPick = {}; state.verifyIsExample = false;
  renderVerify();
}
function rows() { return $('ver-compare-body').children.map((tr) => tr.children.map((td) => td.textContent)); }
function header() { return $('ver-compare-head').children.map((th) => th.textContent); }
function cards() { return $('verify-samples-grid').children; }
function pageText() {
  return ['ver-recipe-name', 'ver-mean-ssim', 'ver-mean-lpips', 'ver-model-size', 'ver-speed', 'ver-vram', 'ver-sampling-vram',
    'ver-offload-note', 'ver-compare-head', 'ver-compare-body', 'ver-floor-note', 'verify-samples-grid'].map((id) => $(id).textContent).join('\n');
}
function oldFile() {
  const v = buildExampleVerify();
  delete v.references; delete v.original_bytes; delete v.speed.sampling_vram; delete v.floor;
  return v;
}
const PNGS = { '11_bf16.png': 'data:a', '11_mix.png': 'data:b', '11_int8_convrot.png': 'data:c', '11_floor.png': 'data:d' };

test('example data: table with original, int8 reference and mix, plus the sampling VRAM item', () => {
  show(buildExampleVerify());
  assert.deepEqual(header(), ['Model', 'File size', 'Step time', 'Speed vs original', 'Speed vs all-int8',
    'Sampling VRAM (diffusion)', 'Mean SSIM', 'Mean LPIPS']);
  const r = rows();
  assert.deepEqual(r.map((x) => x[0]), ['Original', 'All int8 convrot', 'Your mix', 'Original, other seed (floor)']);
  assert.deepEqual(r[3], ['Original, other seed (floor)', '-', '-', '-', '-', '-', '0.7010', '0.4430']);
  assert.deepEqual(r[0], ['Original', '18.20 GB', '812 ms', '-', '0.69×', '20.50 GB', '-', '-']);
  assert.deepEqual(r[1], ['All int8 convrot', '9.48 GB', '560 ms', '1.45×', '-', '11.50 GB', '0.9770', '0.0260']);
  assert.deepEqual(r[2], ['Your mix', '6.42 GB', '505 ms', '1.61×', '1.11×', '8.70 GB', '0.9580', '0.0450']);
  assert.equal($('ver-sampling-vram').textContent, '20.50 GB → 8.70 GB');
  assert.equal($('ver-vram').textContent, '22.80 GB → 14.90 GB');
  assert.equal($('ver-offload-note').hidden, true);
  assert.equal(cards().length, 3);
  const selects = cards()[0].all('select');
  assert.equal(selects.length, 2);
  assert.deepEqual(selects[0].children.map((o) => o.textContent), ['Original (BF16)', 'All int8 convrot', 'Your mix', 'Original, seed 1011']);
  assert.equal(selects[0].value, 'bf16');
  assert.equal(selects[1].value, 'mix');
  const labels = cards()[0].all('label').map((l) => [l.textContent, l.attrs.for]);
  assert.deepEqual(labels.slice(0, 2), [['Left', 'verify-left-0'], ['Right', 'verify-right-0']]);
  const score = cards()[0].all('div').map((d) => d.textContent).join('|');
  assert.match(score, /All int8 convrot: SSIM 0\.9810 \| LPIPS 0\.0210/);
  assert.match(score, /Your mix: SSIM 0\.9640 \| LPIPS 0\.0390/);
  assert.match(score, /Original, seed 1011: SSIM 0\.7120 \| LPIPS 0\.4310/);
});

test('floor: meta means, the reading line, the table row and the sample pickers', () => {
  show(buildExampleVerify(), PNGS);
  assert.equal($('ver-mean-ssim').textContent, '0.9580 (floor 0.7010)');
  assert.equal($('ver-mean-lpips').textContent, '0.0450 (floor 0.4430)');
  assert.equal($('ver-floor-note').hidden, false);
  assert.match($('ver-floor-note').textContent, /^Floor = what a completely different image from the original model scores\. Close to 1\.0 = same picture; at or below the floor = as different as a new seed/);
  assert.equal(header().length, rows()[3].length);  // the floor row fills every column
  // default pair is still original vs mix; the floor image is a normal pick and loads by base name
  const [left, right] = cards()[0].all('select');
  assert.equal(left.value, 'bf16'); assert.equal(right.value, 'mix');
  right.value = 'floor'; right.fire('change');
  assert.deepEqual(cards()[0].all('span').map((x) => x.textContent), ['Original (BF16)', 'Original, seed 1011']);
  assert.deepEqual(cards()[0].all('img').map((i) => i.src), ['data:a', 'data:d']);
  state.verifyImages = {}; renderVerify();
  assert.match(cards()[0].textContent, /Expected: 11_bf16\.png & 11_floor\.png/);
  // a sample without a floor entry just has no floor option
  const v = buildExampleVerify(); v.floor.samples.splice(1, 1);
  show(v);
  assert.deepEqual(cards()[1].all('select')[0].children.map((o) => o.textContent), ['Original (BF16)', 'All int8 convrot', 'Your mix']);
  assert.equal(cards()[2].all('select')[0].children.length, 4);
});

test('floor: old files render as before, and a bad floor never throws', () => {
  show(oldFile());
  assert.equal($('ver-floor-note').hidden, true);
  assert.equal($('ver-mean-ssim').textContent, '0.9580');
  assert.equal($('ver-mean-lpips').textContent, '0.0450');
  assert.deepEqual(rows().map((r) => r[0]), ['Original', 'Your mix']);
  for (const floor of [null, 'x', [], {}, { mean: 'a', samples: 'b' }, { mean: { ssim: 'a' }, samples: [null, 3, { seed: 11, image: 5, floor_seed: {} }] }]) {
    const v = buildExampleVerify(); v.floor = floor;
    assert.doesNotThrow(() => show(v, PNGS), JSON.stringify(floor));
    assert.doesNotMatch(pageText(), /NaN|undefined|null/, JSON.stringify(floor));
  }
  const v = buildExampleVerify(); v.floor = { samples: [{ seed: 11, image: 'verify/11_floor.png', ssim: 0.5, lpips: 0.5 }] };
  show(v, PNGS);
  assert.equal(rows()[3][6], 'N/A');
  assert.ok(cards()[0].all('select')[0].children.map((o) => o.textContent).includes('Original, other seed'));
});

test('tags name what is shown, and the selects drive the viewer and survive a re-render', () => {
  show(buildExampleVerify(), PNGS);
  const tags = () => cards()[0].all('span').map((s) => s.textContent);
  assert.deepEqual(tags(), ['Original (BF16)', 'Your mix']);
  const [left, right] = cards()[0].all('select');
  right.value = 'ref:int8_convrot'; right.fire('change');
  assert.deepEqual(tags(), ['Original (BF16)', 'All int8 convrot']);
  assert.deepEqual(cards()[0].all('img').map((i) => i.src), ['data:a', 'data:c']);
  left.value = 'ref:int8_convrot'; left.fire('change');
  right.value = 'mix'; right.fire('change');
  assert.deepEqual(tags(), ['All int8 convrot', 'Your mix']);
  renderVerify();  // a re-render keeps the choice
  assert.deepEqual(cards()[0].all('span').map((s) => s.textContent), ['All int8 convrot', 'Your mix']);
  assert.equal(cards()[0].all('select')[0].value, 'ref:int8_convrot');
  assert.equal(cards()[1].all('select')[0].value, 'bf16');  // other cards keep their own choice
  // the file names are what the loader sees: a PNG named like the engine writes it resolves
  assert.equal(cards()[0].all('img').length, 2);
  // missing PNG of the chosen pair says what is expected
  state.verifyImages = {}; renderVerify();
  assert.match(cards()[0].textContent, /Expected: 11_int8_convrot\.png & 11_mix\.png/);
});

test('an old verify.json (no references, no sampling VRAM, no original size) shows Not measured and two rows', () => {
  show(oldFile());
  assert.deepEqual(rows().map((r) => r[0]), ['Original', 'Your mix']);
  assert.ok(!header().includes('Speed vs all-int8'));
  assert.equal(rows()[0][1], '-');
  assert.equal(rows()[0][4], 'Not measured');
  assert.equal(rows()[1][4], 'Not measured');
  assert.equal($('ver-sampling-vram').textContent, 'Not measured');
  assert.equal($('ver-offload-note').hidden, true);
  assert.equal(cards()[0].all('select')[0].children.length, 2);
  assert.doesNotMatch(pageText(), /NaN|undefined|null/);
  assert.equal($('ver-floor-note').hidden, true);
});

test('null sampling VRAM is N/A, per side', () => {
  const v = buildExampleVerify();
  v.speed.sampling_vram = { bf16: null, mixed: { diffusion_bytes: null } };
  v.references[0].sampling_vram = null;
  show(v);
  assert.equal($('ver-sampling-vram').textContent, 'N/A → N/A');
  assert.deepEqual(rows().map((r) => r[5]), ['N/A', 'N/A', 'N/A', '-']);
  v.speed.sampling_vram = { bf16: { diffusion_bytes: 5e9 }, mixed: null };
  show(v);
  assert.equal($('ver-sampling-vram').textContent, '5.00 GB → N/A');
});

test('a model that did not fit on the GPU gets a visible plain-language note', () => {
  const v = buildExampleVerify();
  v.speed.sampling_vram.bf16.offloaded_bytes = 6e9;
  show(v);
  assert.equal($('ver-offload-note').hidden, false);
  assert.match($('ver-offload-note').textContent, /Original: about 6\.0 GB of this model were not on the GPU/);
  assert.match($('ver-offload-note').textContent, /VRAM and step time are affected/);
  v.speed.sampling_vram.bf16.offloaded_bytes = 100e6;  // 0.5 %: not worth a note
  v.references[0].sampling_vram.offloaded_bytes = 4.7e9;
  show(v);
  assert.equal($('ver-offload-note').textContent.split('\n').length, 1);
  assert.match($('ver-offload-note').textContent, /^All int8 convrot: about 4\.7 GB/);
});

test('malformed values never throw and never print NaN or undefined', () => {
  const bad = [
    { references: 'x' },
    { references: { format: 'int8_convrot' } },
    { references: [null, 5, 'a', [], {}, { format: 'bogus' }, { format: 'int8_convrot', samples: 'x', mean: [], step_ms: 'a', model_bytes: '9', sampling_vram: [] }] },
    { references: [{ format: 'nvfp4', samples: [null, 3, { seed: 11, image: 7, ssim: 'x', lpips: [] }], mean: null, sampling_vram: { offloaded_bytes: 'a', model_bytes: [] } }] },
    { speed: 'fast' },
    { speed: { sampling_vram: 'x', baseline_step_ms: 'a', mixed_step_ms: [], peak_vram_bytes: [] } },
    { speed: { sampling_vram: { bf16: [], mixed: 'a' } }, original_bytes: 'big', model_bytes: null, mean: 'x' },
    { samples: [null, 'a', 5, { seed: null, baseline: [], mixed: {}, prompt: 7 }, { seed: 11, baseline: 'verify/11_bf16.png', mixed: null }] },
  ];
  for (const patch of bad) {
    const v = Object.assign(buildExampleVerify(), patch);
    assert.doesNotThrow(() => show(v, PNGS), JSON.stringify(patch));
    assert.doesNotMatch(pageText(), /NaN|undefined/, JSON.stringify(patch));
  }
  for (const v of [{}, { schema: 'mqo/1', kind: 'verify', references: [{ format: 'int8_convrot' }] }]) {
    assert.doesNotThrow(() => show(v));
    assert.doesNotMatch(pageText(), /NaN|undefined/);
  }
});

test('a malformed reference is ignored, a good one still shows', () => {
  const v = buildExampleVerify();
  v.references = [null, { format: 'bogus', step_ms: 1 }, v.references[0], { format: 'int8_convrot', step_ms: 1 }];
  show(v);
  assert.deepEqual(rows().map((r) => r[0]), ['Original', 'All int8 convrot', 'Your mix', 'Original, other seed (floor)']);
  assert.equal(rows()[1][2], '560 ms');  // the first valid one per format wins
});

test('job builder: the all-int8 checkbox is written as verify.references and restored from the draft', () => {
  $('job-verify-ref-int8').checked = true;
  buildJobJson();
  assert.deepEqual(JSON.parse($('job-json-textarea').value).verify.references, ['int8_convrot']);
  $('job-verify-ref-int8').checked = false;
  buildJobJson();
  const off = JSON.parse($('job-json-textarea').value);
  assert.deepEqual(off.verify.references, []);
  assert.equal(store.mqo_job_draft, $('job-json-textarea').value);  // the draft is the same json
  $('job-verify-ref-int8').checked = true;
  loadJobDraftFromStorage();
  assert.equal($('job-verify-ref-int8').checked, false);  // restored
  const on = JSON.parse(JSON.stringify(off)); on.verify.references = ['int8_convrot', 'nvfp4'];
  store.mqo_job_draft = JSON.stringify(on);
  $('job-verify-ref-int8').checked = false;
  loadJobDraftFromStorage();
  assert.equal($('job-verify-ref-int8').checked, true);
  delete on.verify.references;  // an older draft keeps the current choice
  store.mqo_job_draft = JSON.stringify(on);
  $('job-verify-ref-int8').checked = false;
  loadJobDraftFromStorage();
  assert.equal($('job-verify-ref-int8').checked, false);
});

test('a hostile seed, a recipe without a mode and infinite scores do not throw or leak junk', () => {
  const v = buildExampleVerify();
  v.samples[0].seed = JSON.parse('{"toString": null}');
  v.recipe = { output_name: 'x' };
  v.mean = JSON.parse('{"ssim": 1e999, "lpips": 1e999}');
  show(v, PNGS);
  assert.equal($('ver-recipe-name').textContent, 'x');
  assert.equal($('ver-mean-ssim').textContent, 'N/A (floor 0.7010)');
  assert.equal(cards()[0].all('strong')[0].textContent, 'Seed ?');
  assert.doesNotMatch(pageText(), /undefined|NaN|Infinity/);
});

function resetJobFields() {
  for (const id of ['job-verify-seed-floor', 'job-sens-enabled']) $(id).checked = false;
  $('job-sens-granularity').value = 'group'; $('job-sens-steps').value = '4'; $('job-sens-runs').value = '1';
  $('job-calib-steps').value = '8';
}

test('job builder: the similarity floor is written as verify.seed_floor and restored from the draft', () => {
  resetJobFields();
  $('job-verify-seed-floor').checked = true; buildJobJson();
  assert.equal(JSON.parse($('job-json-textarea').value).verify.seed_floor, true);
  $('job-verify-seed-floor').checked = false; buildJobJson();
  assert.equal(JSON.parse($('job-json-textarea').value).verify.seed_floor, false);
  assert.equal(store.mqo_job_draft, $('job-json-textarea').value);
  $('job-verify-seed-floor').checked = true; loadJobDraftFromStorage();
  assert.equal($('job-verify-seed-floor').checked, false);
  const d = JSON.parse(store.mqo_job_draft); d.verify.seed_floor = true; store.mqo_job_draft = JSON.stringify(d);
  loadJobDraftFromStorage(); assert.equal($('job-verify-seed-floor').checked, true);
  delete d.verify.seed_floor; store.mqo_job_draft = JSON.stringify(d);  // an older draft keeps the current choice
  $('job-verify-seed-floor').checked = false; loadJobDraftFromStorage(); assert.equal($('job-verify-seed-floor').checked, false);
});

test('job builder: the model-output test is written as measure.sensitivity (off = an explicit enabled:false) and restored', () => {
  resetJobFields();
  buildJobJson();
  assert.deepEqual(JSON.parse($('job-json-textarea').value).measure.sensitivity, { enabled: false });
  $('job-sens-enabled').checked = true; $('job-sens-granularity').value = 'block'; $('job-sens-steps').value = '3'; $('job-sens-runs').value = '2';
  buildJobJson();
  assert.deepEqual(JSON.parse($('job-json-textarea').value).measure.sensitivity, { enabled: true, granularity: 'block', steps: 3, runs: 2 });
  assert.doesNotMatch($('job-warnings').textContent, /sampled steps/);
  // draft round trip
  $('job-sens-enabled').checked = false; $('job-sens-granularity').value = 'group'; $('job-sens-steps').value = '9'; $('job-sens-runs').value = '9';
  loadJobDraftFromStorage();
  assert.equal($('job-sens-enabled').checked, true); assert.equal($('job-sens-granularity').value, 'block');
  assert.equal($('job-sens-steps').value, '3'); assert.equal($('job-sens-runs').value, '2');
  // a draft saved while off turns it off and leaves the number fields alone
  const d = JSON.parse(store.mqo_job_draft); d.measure.sensitivity = { enabled: false }; store.mqo_job_draft = JSON.stringify(d);
  loadJobDraftFromStorage(); assert.equal($('job-sens-enabled').checked, false); assert.equal($('job-sens-steps').value, '3');
  // an old draft without the key keeps the current choice; a bad granularity is ignored / written as group
  delete d.measure.sensitivity; store.mqo_job_draft = JSON.stringify(d);
  $('job-sens-enabled').checked = true; loadJobDraftFromStorage(); assert.equal($('job-sens-enabled').checked, true);
  $('job-sens-granularity').value = 'nonsense'; buildJobJson();
  assert.equal(JSON.parse($('job-json-textarea').value).measure.sensitivity.granularity, 'group');
  // more sampled steps than calibration steps is flagged
  $('job-sens-granularity').value = 'group'; $('job-sens-steps').value = '12'; buildJobJson();
  assert.match($('job-warnings').textContent, /sampled steps \(12\)/);
  $('job-sens-enabled').checked = false; buildJobJson(); assert.doesNotMatch($('job-warnings').textContent, /sampled steps/);
});

test('job builder: Reset Default Job puts the new fields back (floor on, model-output test on)', () => {
  initEvents();
  $('job-verify-seed-floor').checked = false; $('job-sens-enabled').checked = false;
  $('job-sens-granularity').value = 'linear'; $('job-sens-steps').value = '7'; $('job-sens-runs').value = '3';
  $('btn-reset-job').fire('click');
  assert.equal($('job-verify-seed-floor').checked, true); assert.equal($('job-sens-enabled').checked, true);
  assert.equal($('job-sens-granularity').value, 'group'); assert.equal($('job-sens-steps').value, '4'); assert.equal($('job-sens-runs').value, '1');
  assert.equal(store.mqo_job_draft, $('job-json-textarea').value);
  const job = JSON.parse($('job-json-textarea').value);
  assert.equal(job.verify.seed_floor, true);
  assert.deepEqual(job.measure.sensitivity, { enabled: true, granularity: 'group', steps: 4, runs: 1 });
});

test('job builder: a draft saved for the old WSL install loads with the Windows ComfyUI folder', () => {
  resetJobFields(); buildJobJson();
  const d = JSON.parse(store.mqo_job_draft);
  d.model.source = '/home/me/ComfyUI/models/diffusion_models/a.safetensors';
  d.output.model_dir = '/home/me/ComfyUI/models/diffusion_models'; d.local.comfy_root = '/home/me/ComfyUI';
  d.name = 'copy of /home/me/ComfyUI';  // text that only mentions the folder stays as it is
  store.mqo_job_draft = JSON.stringify(d); loadJobDraftFromStorage();
  assert.equal($('job-model-source').value, 'C:/ai/ComfyUI/models/diffusion_models/a.safetensors');
  assert.equal($('job-out-model-dir').value, 'C:/ai/ComfyUI/models/diffusion_models');
  assert.equal($('job-local-comfy').value, 'C:/ai/ComfyUI');
  assert.equal($('job-name').value, 'copy of /home/me/ComfyUI'); $('job-name').value = 'x';
  $('job-local-comfy').value = ''; buildJobJson();  // an empty field falls back to the same folder
  const job = JSON.parse($('job-json-textarea').value);
  assert.equal(job.local.comfy_root, 'C:/ai/ComfyUI'); assert.doesNotMatch(JSON.stringify(job), /home\/me/);
});

test('the page defaults: floor checkbox on, model-output test on, new controls exist', () => {
  const html2 = fs.readFileSync(path.join(root, 'dashboard/index.html'), 'utf8');
  assert.match(html2, /<input type="checkbox" id="job-verify-seed-floor" checked>/);
  assert.match(html2, /<input type="checkbox" id="job-sens-enabled" checked> Model-output test \(slower: re-runs the model per layer group\)/);
  assert.match(html2, /id="job-sens-steps"[^>]*value="4"/); assert.match(html2, /id="job-sens-runs"[^>]*value="1"/);
  assert.match(html2, /<option value="group">group \(default\)<\/option>/);
  assert.match(html2, /id="job-local-comfy" value="C:\/ai\/ComfyUI"/);
  assert.match(html2, /id="job-out-model-dir" value="C:\/ai\/ComfyUI\/models\/diffusion_models"/);
});

// ---- report view: made-up inputs, model scores, sensitivity line ----
function trs() { return $('layers-tbody').children[0].children; }  // the table body holds one fragment of rows
function cellOf(name) { const hit = state.hmCells.filter((c) => c.layer.name === name)[0]; return hit; }

test('report view: made-up layers are marked on the heatmap, the inspector and the table; model scores get columns', () => {
  const ex = buildExampleReport();
  assert.equal(loadReportObject(ex, '', true), true);
  // header line about the model-output test, and the warning banner count
  assert.match($('hdr-sensitivity').textContent, /^Model-output test: group granularity, 4 sampled step\(s\) of 8, formats int8_convrot, w6a8, nvfp4; noise floor 0\.00400; \d+ group\(s\): 0 not_called, 0 failed\.$/);
  assert.equal($('hdr-sensitivity').hidden, false);
  assert.match($('report-warnings').textContent, /2 layer\(s\) were measured on made-up inputs/);
  // heatmap: dashed class and a ~ after the format letter, only on the two made-up layers
  const marked = state.hmCells.filter((c) => / synthetic/.test(c.btn.className));
  assert.deepEqual(Array.from(marked.map((c) => c.layer.name)).sort(), ['double_blocks.6.txt_mlp.0', 'double_blocks.7.txt_attn.qkv']);
  assert.ok(marked.every((c) => /^[BIF]~$/.test(c.letter.textContent)));
  assert.ok(state.hmCells.filter((c) => !/ synthetic/.test(c.btn.className)).every((c) => !c.letter.textContent.includes('~')));
  assert.equal($('hm-synth-legend').hidden, false);
  assert.equal($('hm-bar-label').textContent, 'Bottom bar: active error (model_mse)');
  // inspector
  inspectLayer(cellOf('double_blocks.6.txt_mlp.0').layer);
  assert.equal($('tt-layer-note').hidden, false);
  assert.match($('tt-layer-note').textContent, /^Measured on made-up inputs: the workflow never ran this layer during sampling, so its error is a guess\./);
  assert.equal($('tt-th-model').hidden, false);
  const rowsOf = () => $('tt-tbody').children.map((tr) => tr.children.map((td) => td.textContent));
  assert.equal(rowsOf()[1].length, 6); assert.equal(rowsOf()[0][2], '0.00000'); assert.equal(rowsOf()[0][3], '0.00000');
  assert.match(rowsOf()[2][3], /^0\.\d{5}$/);  // nvfp4 model_mse, a group well above the noise floor
  inspectLayer(cellOf('double_blocks.0.img_attn.qkv').layer);
  assert.equal($('tt-layer-note').hidden, true);
  // layers table: the model columns and the inputs column show
  renderTable();
  assert.equal($('th-nvfp4-model').hidden, false); assert.equal($('th-int8-model').hidden, false); assert.equal($('th-inputs').hidden, false);
  assert.equal(trs().length, ex.layers.length);
  assert.match(trs()[0].innerHTML, /<td>captured<\/td>/);
  assert.match(trs()[0].innerHTML, /<td class="num">\d\.\d{5}<\/td><td class="num">\d\.\d{5}<\/td><td>captured<\/td><td class="num">[\d.]+ MB<\/td>$/);
  const sorted = (col, asc) => { state.sortCol = col; state.sortAsc = asc; renderTable(); return trs().map((tr) => tr.innerHTML); };
  assert.match(sorted('inputs', false)[0], /<td>made-up<\/td>/);
  state.sortCol = 'index'; state.sortAsc = true;
  assert.equal(sorted('nvfp4_model', false).length, ex.layers.length);
  state.sortCol = 'index'; state.sortAsc = true;
  // switching to the layer score changes the bar label only; the columns stay (the report still has model scores)
  state.metric = 'layer'; loadReportObject(buildExampleReport(), '', true);  // a new load goes back to auto
  assert.equal(state.metric, 'auto'); assert.equal($('hm-bar-label').textContent, 'Bottom bar: active error (model_mse)');
});

test('layers table: a filter or a pin keeps the rows that are there, and shows and sorts what it should', () => {
  const ex = buildExampleReport();
  loadReportObject(ex, '', true);
  state.sortCol = 'index'; state.sortAsc = true;
  state.filterSearch = ''; state.filterKind = 'all'; state.filterFormat = 'all';
  renderTable();
  const all = trs().slice();
  const made = [];
  const before = document.createElement;
  document.createElement = (tag) => { if (tag === 'tr') made.push(tag); return before(tag); };
  try {
    const shown = () => trs().filter((tr) => !tr.hidden).map((tr) => all.indexOf(tr));
    const count = () => $('table-count-label').textContent;
    const wanted = (pick) => Array.from(ex.layers.keys()).filter((i) => pick(ex.layers[i]));
    state.filterSearch = 'Double_blocks.7'; renderTable();
    const some = wanted((l) => l.name.includes('double_blocks.7'));
    assert.ok(some.length && some.length < all.length);
    assert.deepEqual(shown(), some); assert.equal(count(), some.length + ' / ' + all.length);
    // a layer that is pinned while the filter hides it is right when it is shown again
    const hidden = ex.layers.findIndex((l) => !l.name.includes('double_blocks.7') && l.allowed.includes('nvfp4'));
    state.overrides[ex.layers[hidden].name] = 'nvfp4';
    renderTable(); assert.deepEqual(shown(), some);
    state.filterSearch = ''; renderTable();
    assert.equal(shown().length, all.length); assert.equal(count(), all.length + ' / ' + all.length);
    assert.match(all[hidden].innerHTML, /<option value="nvfp4" selected>Pin: nvfp4<\/option>/);
    state.filterFormat = 'pinned'; renderTable(); assert.deepEqual(shown(), [hidden]);
    state.filterFormat = 'all'; state.sortCol = 'params'; state.sortAsc = false; renderTable();
    const params = shown().map((i) => ex.layers[i].params);
    assert.equal(params.length, all.length); assert.deepEqual(params, params.slice().sort((a, b) => b - a));
    assert.deepEqual(made, []);  // not one row was made again
    // another report with fewer layers leaves none of the old rows behind
    const fewer = buildExampleReport(); fewer.layers = fewer.layers.slice(0, 5);
    loadReportObject(fewer, '', true); state.sortCol = 'index'; state.sortAsc = true; renderTable();
    assert.equal(trs().length, 5); assert.equal(count(), '5 / 5');
  } finally { document.createElement = before; state.overrides = {}; }
});

test('report view: an old report shows no model columns, no inputs column, no marks and no sensitivity line', () => {
  const old = buildExampleReport();
  delete old.sensitivity;
  old.layers.forEach((l) => { delete l.error_source; delete l.model_group; delete l.model_status; for (const f of Object.keys(l.error)) delete l.error[f].model_mse; });
  assert.equal(loadReportObject(old, '', false), true);
  assert.equal(state.metricActive, 'layer');
  assert.equal($('hdr-sensitivity').hidden, true);
  assert.equal($('hm-synth-legend').hidden, true); assert.equal($('hm-bar-label').textContent, 'Bottom bar: active error (rel_mse)');
  assert.ok(state.hmCells.every((c) => !/ synthetic/.test(c.btn.className) && !c.letter.textContent.includes('~')));
  assert.equal($('report-warnings').hidden, true);
  inspectLayer(state.hmCells[0].layer);
  assert.equal($('tt-th-model').hidden, true); assert.equal($('tt-layer-note').hidden, true);
  assert.equal($('tt-tbody').children[1].children.length, 5);
  renderTable();
  assert.equal($('th-nvfp4-model').hidden, true); assert.equal($('th-inputs').hidden, true);
  assert.doesNotMatch(trs()[0].innerHTML, /captured|made-up/);
  assert.equal($('sum-error-label').textContent, 'Total Error (Σ rel_mse)');
  assert.equal($('metric-row').hidden, true);
  // a report that ran the test but lost groups: the line counts them, an odd block never throws
  const odd = buildExampleReport(); odd.sensitivity = { granularity: 7, steps: 'x', groups: 'y', formats: [1] };
  assert.doesNotThrow(() => loadReportObject(odd, '', false));
  assert.doesNotMatch($('hdr-sensitivity').textContent, /undefined|NaN/);
});

test('review fixes: the inspector says "within noise" when the group score is at or below twice the noise floor', () => {
  const ex = buildExampleReport();
  assert.equal(loadReportObject(ex, '', true), true);
  const rel = (l, fmt) => ex.sensitivity.groups.filter((g) => g.name === l.model_group)[0][fmt].rel_l2;
  const noise = ex.sensitivity.noise_floor.rel_l2;
  const low = ex.layers.filter((l) => rel(l, 'int8_convrot') <= 2 * noise)[0];
  const high = ex.layers.filter((l) => rel(l, 'int8_convrot') > 2 * noise && l.error.nvfp4)[0];
  assert.ok(low && high, 'the example has groups on both sides of 2 x noise floor');
  const int8Cell = (l) => { inspectLayer(l); return $('tt-tbody').children[1].children[3].textContent; };
  assert.match(int8Cell(low), /^0\.\d{5} \(within noise\)$/);
  assert.match(int8Cell(high), /^0\.\d{5}$/);
  inspectLayer(low); assert.equal($('tt-tbody').children[0].children[3].textContent, '0.00000');  // bf16 row never flagged
  // boundary: exactly 2 x noise is within, just above is not
  const g = ex.sensitivity.groups.filter((x) => x.name === high.model_group)[0];
  ex.sensitivity.noise_floor.rel_l2 = g.int8_convrot.rel_l2 / 2;
  assert.match(int8Cell(high), /\(within noise\)$/);
  ex.sensitivity.noise_floor.rel_l2 = g.int8_convrot.rel_l2 / 2 * 0.999;
  assert.doesNotMatch(int8Cell(high), /within noise/);
  // without the group entry, the root of the group's layers' model_mse is used (they add up to rel_l2 squared)
  ex.sensitivity.noise_floor.rel_l2 = g.int8_convrot.rel_l2;
  ex.sensitivity.groups = [];
  assert.match(int8Cell(high), /\(within noise\)$/);
  // null / missing / junk noise floor: nothing new
  for (const nf of [null, undefined, 'x', { rel_l2: null }]) {
    ex.sensitivity.noise_floor = nf;
    assert.doesNotMatch(int8Cell(low), /noise/, JSON.stringify(nf));
  }
  delete ex.sensitivity; assert.doesNotMatch(int8Cell(low), /noise/);
});

test('review fixes: job warnings for the model-output test and the similarity floor', () => {
  const warn = () => { buildJobJson(); return $('job-warnings').hidden ? '' : $('job-warnings').textContent; };
  resetJobFields();
  $('job-calib-prompts').value = 'a\nb'; $('job-calib-seeds').value = '1, 2, 3'; $('job-calib-steps').value = '8';
  $('job-verify-seeds').value = '11, 12, 13';
  $('job-sens-enabled').checked = true; $('job-sens-steps').value = '4'; $('job-sens-runs').value = '3';
  assert.doesNotMatch(warn(), /Model-output test/);                                   // 3 runs = max(2 prompts, 3 seeds)
  $('job-sens-runs').value = '4'; assert.match(warn(), /runs \(4\) are more than the calibration runs \(3, the larger of prompts and seeds\)/);
  $('job-calib-prompts').value = 'a\nb\nc\nd'; assert.doesNotMatch(warn(), /calibration runs/);
  $('job-sens-runs').value = '1.5'; assert.match(warn(), /steps and runs must be whole numbers/);
  $('job-sens-runs').value = '2'; $('job-sens-steps').value = '2.5'; assert.match(warn(), /steps and runs must be whole numbers/);
  $('job-sens-steps').value = '2'; assert.doesNotMatch(warn(), /whole numbers/);
  $('job-sens-enabled').checked = false; $('job-sens-runs').value = '99'; $('job-sens-steps').value = '1.5';
  assert.doesNotMatch(warn(), /Model-output test/);                                   // off: nothing to check
  // no prompts or seeds at all: the engine defaults to one run
  $('job-sens-enabled').checked = true; $('job-calib-prompts').value = ''; $('job-calib-seeds').value = ''; $('job-sens-steps').value = '1'; $('job-sens-runs').value = '1';
  assert.doesNotMatch(warn(), /calibration runs/);
  $('job-sens-runs').value = '2'; assert.match(warn(), /runs \(2\) are more than the calibration runs \(1/);
  $('job-sens-enabled').checked = false;
  // the floor seed (seed + 1000) must not be a verify seed
  $('job-verify-seed-floor').checked = true; $('job-verify-seeds').value = '11, 12, 1011';
  assert.match(warn(), /Similarity floor: the floor seed \(seed \+ 1000\) of verify seed\(s\) 11 is also a verify seed/);
  $('job-verify-seed-floor').checked = false; assert.doesNotMatch(warn(), /Similarity floor/);
  $('job-verify-seed-floor').checked = true; $('job-verify-seeds').value = '11, 12, 13'; assert.doesNotMatch(warn(), /Similarity floor/);
  $('job-verify-seeds').value = '5, 1005, 1, 1001'; assert.match(warn(), /verify seed\(s\) 5, 1/);
});

test('job builder: w6a8 is a measure format, and a loaded job keeps its own list', () => {
  const load = (measure) => {
    store.mqo_job_draft = JSON.stringify({ schema: 'mqo/1', kind: 'job', measure });
    loadJobDraftFromStorage(); buildJobJson();
    return JSON.parse($('job-json-textarea').value).measure.formats;
  };
  assert.match(html, /<input type="checkbox" id="job-fmt-w6a8" checked> w6a8/);
  assert.deepEqual(load({ formats: ['int8_convrot', 'w6a8', 'nvfp4'] }), ['int8_convrot', 'w6a8', 'nvfp4']);
  assert.deepEqual(load({ formats: ['int8_convrot', 'nvfp4'] }), ['int8_convrot', 'nvfp4']);
  $('job-fmt-w6a8').checked = true;
  assert.deepEqual(load({}), ['int8_convrot', 'nvfp4']);
  // a job without a list gets the engine's default, whatever was ticked before; Reset ticks all three again
  assert.deepEqual(load({ formats: ['w6a8'] }), ['w6a8']);
  assert.deepEqual(load({}), ['int8_convrot', 'nvfp4']);
  const reset = html.slice(html.indexOf("$('btn-reset-job').addEventListener"), html.indexOf("$('btn-copy-job').addEventListener"));
  for (const id of ['int8', 'w6a8', 'nvfp4']) assert.ok(reset.includes(`$('job-fmt-${id}').checked = true;`), id);
  delete store.mqo_job_draft;
});
