const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const crypto = require('node:crypto');

const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'dashboard/index.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1].replace('  init();\n})();', '  globalThis.api = { state, computeAssignments, computeEstimates, normalizeReport, updateSummaryAndRecipe, initEvents, loadReportObject, buildExampleReport, syncMetricControls, resolveMetric, sensitivityLine, getLayerError, runOptimizer, stubViews() { populateKindFilter = function () {}; updateAllViews = updateSummaryAndRecipe; clearError = function () {}; } };\n})();');
const elements = {};
const document = { getElementById(id) { return elements[id] ||= { value: '', textContent: '', hidden: false, listeners: {}, addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }, classList: { toggle() {} } }; }, querySelectorAll() { return []; } };
const context = { document, window: { addEventListener() {} }, setTimeout() {}, console };
vm.runInNewContext(script, context);
const { state, computeAssignments, computeEstimates, normalizeReport, updateSummaryAndRecipe } = context.api;
const dispatch = (el, type, target = el) => el.listeners[type].forEach(fn => fn({ target }));

function generated() {
  return { schema: 'mqo/1', kind: 'report', model: { name: 'test' }, non_quantizable_bytes: 100, baseline_step_ms: 1000,
    layers: Array.from({ length: 60 }, (_, i) => ({ name: 'l' + i, allowed: ['bf16', 'int8_convrot', 'nvfp4'],
      bytes: { bf16: 2000 + i * 13, int8_convrot: 1000 + i * 7, nvfp4: 500 + i * 3 },
      error: { int8_convrot: { rel_mse: (i % 5) * 0.0001 }, nvfp4: { rel_mse: 0.001 + (i * 17 % 37) * 0.0003 } },
      time_ms: { bf16: 4, int8_convrot: 2, nvfp4: 1 + (i % 7) * 0.3 }, calls_per_step: 1 + i % 3 })) };
}
function setup(report = generated()) {
  state.report = report; state.overrides = {}; state.mode = 'error_budget'; state.budget = 0.16;
  state.int8Threshold = 0.0018; state.vramTargetGb = 0.000045; state.speedWeight = 0.25; state.isExample = false;
  state.metric = 'auto'; state.allowSyntheticNvfp4 = false; state.modelBudget = 0.05; state.modelInt8Threshold = 0.001;
  assert.equal(normalizeReport(report).error, null);
}
function reference(report, mode, weight, budget, target, pins = {}) {
  let total = mode === 'vram_target' ? report.non_quantizable_bytes || 0 : 0;
  const result = {}, candidates = [];
  for (const l of report.layers) {
    const pin = pins[l.name];
    let f = pin && l.allowed.includes(pin) ? pin : l.allowed.includes('int8_convrot') ? 'int8_convrot' : l.allowed.includes('bf16') ? 'bf16' : l.allowed[0];
    const err = f => f === 'bf16' ? 0 : l.error?.[f]?.rel_mse || 0;
    if (!pin && mode === 'error_budget' && f === 'int8_convrot' && l.allowed.includes('bf16') && err(f) > state.int8Threshold) f = 'bf16';
    result[l.name] = f;
    total += mode === 'vram_target' ? l.bytes[f] || 0 : err(f);
    const movable = mode === 'vram_target' ? f !== 'nvfp4' : f === 'int8_convrot' || (f === 'bf16' && !l.allowed.includes('int8_convrot'));
    if (!pin && movable && l.allowed.includes('nvfp4')) {
      const b = (l.bytes[f] || 0) - (l.bytes.nvfp4 || 0), e = Math.max(0, err('nvfp4') - err(f));
      if (b > 0) candidates.push({ l, b, e, start: f, t: (l.calls_per_step ?? 1) * (l.time_ms[f] - l.time_ms.nvfp4) });
    }
  }
  const B = candidates.reduce((n, c) => n + c.b, 0), E = candidates.reduce((n, c) => n + c.e, 0), T = candidates.reduce((n, c) => n + Math.abs(c.t), 0);
  weight = T ? Math.max(0, Math.min(.9, weight)) : 0;
  for (const c of candidates) {
    if (!weight) c.score = mode === 'error_budget' ? c.b / Math.max(c.e, 1e-12) : c.e / c.b;
    else if (mode === 'error_budget') { const benefit = (1 - weight) * c.b / B + weight * (T ? c.t / T : 0); c.skip = benefit <= 0; c.score = benefit / Math.max(c.e, 1e-12); }
    else { c.cost = (1 - weight) * (E ? c.e / E : 0) - weight * c.t / T; c.score = c.cost / c.b; }
  }
  candidates.sort((a, b) => mode === 'error_budget' ? b.score - a.score : !weight ? a.score - b.score : (a.cost <= 0) !== (b.cost <= 0) ? (a.cost <= 0 ? -1 : 1) : a.cost <= 0 ? a.cost - b.cost : a.score - b.score);
  for (const c of candidates) {
    if (mode === 'error_budget') { if (!c.skip && total + c.e <= budget + 1e-12) { result[c.l.name] = 'nvfp4'; total += c.e; } }
    else if (total > target) { result[c.l.name] = 'nvfp4'; total -= c.b; }
  }
  if (mode === 'vram_target' && weight) for (const c of candidates.filter(c => result[c.l.name] === 'nvfp4').sort((a, b) => b.cost - a.cost)) {
    if (c.cost > 0 && total + c.b <= target) { result[c.l.name] = c.start; total += c.b; }
  }
  return result;
}
function plain(x) { return JSON.parse(JSON.stringify(x)); }
function layer(name, saved, error, timeSaved) {
  return { name, block: 'b', kind: 'other', allowed: ['bf16', 'int8_convrot', 'nvfp4'],
    bytes: { bf16: saved + 200, int8_convrot: saved + 100, nvfp4: 100 },
    error: { int8_convrot: { rel_mse: 0 }, nvfp4: { rel_mse: error } },
    time_ms: { bf16: 30, int8_convrot: 20, nvfp4: 20 - timeSaved }, calls_per_step: 1 };
}
function smallReport(layers) { return { schema: 'mqo/1', kind: 'report', model: { name: 'test' }, non_quantizable_bytes: 0, baseline_step_ms: 1000, layers }; }

test('negative costs rank by cost and positive moves are pruned', () => {
  setup(smallReport([layer('A', 1000, .01, 10), layer('B', 10, .01, 10), layer('F', 10, .5, -10)]));
  state.mode = 'vram_target'; state.speedWeight = .5; state.vramTargetGb = 320 / 1e9;
  computeAssignments(); assert.deepEqual(plain(state.assignments), { A: 'nvfp4', B: 'int8_convrot', F: 'int8_convrot' });
  setup(smallReport([layer('A', 10, .001, -.001), layer('B', 1000, .1, -10)]));
  state.mode = 'vram_target'; state.speedWeight = .25; state.vramTargetGb = 210 / 1e9;
  computeAssignments(); assert.deepEqual(plain(state.assignments), { A: 'int8_convrot', B: 'nvfp4' });
  state.speedWeight = 0; computeAssignments(); assert.deepEqual(plain(state.assignments), { A: 'nvfp4', B: 'nvfp4' });
});

test('clamps weight, uses start format, and handles mixed lists and pins', () => {
  const a = layer('A', 100, .01, 5), b = layer('B', 100, .01, 5), c = layer('C', 100, .01, 5);
  a.allowed = ['bf16', 'nvfp4']; a.time_ms.bf16 = 10; a.time_ms.int8_convrot = 30; a.time_ms.nvfp4 = 15;
  c.allowed = ['bf16', 'int8_convrot'];
  setup(smallReport([a, b, c])); state.mode = 'error_budget'; state.budget = 1; state.speedWeight = .25; state.overrides.C = 'bf16';
  computeAssignments(); assert.deepEqual(plain(state.assignments), reference(state.report, state.mode, .25, state.budget, 0, state.overrides));
  assert.equal(state.assignments.A, 'nvfp4');
  state.speedWeight = 4; computeAssignments(); assert.equal(state.speedWeight, .9); assert.equal(state.effectiveSpeedWeight, .9);
  assert.equal(state.assignments.A, 'bf16');
});

// The same lists as in tests/test_optimize.py (the rule is mqo/width_layers.py).
const WIDTH_NAMES = ['label_emb.0.0', 'model.diffusion_model.label_emb.0.0', 'input_blocks.4.1.transformer_blocks.0.attn2.to_k',
  'model.diffusion_model.input_blocks.7.1.transformer_blocks.0.attn2.to_k', 'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k',
  'blocks.0.norm1.linear'];
const NOT_WIDTH_NAMES = ['label_emb.0.2', 'input_blocks.4.1.transformer_blocks.0.attn2.to_v', 'input_blocks.4.1.transformer_blocks.1.attn2.to_k',
  'transformer_blocks.0.norm1.linear', 'blocks.1.norm1.linear', 'double_blocks.0.img_mlp.0'];

test('layers ComfyUI recognises a model by never get nvfp4, also from an old report or a pin', () => {
  const names = [...WIDTH_NAMES, ...NOT_WIDTH_NAMES];
  const want = Object.fromEntries(names.map(n => [n, WIDTH_NAMES.includes(n) ? 'int8_convrot' : 'nvfp4']));
  for (const mode of ['error_budget', 'vram_target']) {
    const report = smallReport(names.map(n => layer(n, 1000, .01, 5)));
    setup(report); state.mode = mode; state.budget = 1000; state.vramTargetGb = 1 / 1e9;
    for (const l of report.layers) assert.equal(l.allowed.includes('nvfp4'), !WIDTH_NAMES.includes(l.name), l.name);
    computeAssignments(); assert.deepEqual(plain(state.assignments), want);
    state.overrides['label_emb.0.0'] = 'nvfp4'; computeAssignments(); assert.deepEqual(plain(state.assignments), want);
  }
  const old = smallReport(names.map(n => layer(n, 1000, .01, 5)));
  assert.ok(normalizeReport(old).warnings.some(w => w.startsWith(WIDTH_NAMES.length + ' layer(s) can no longer be nvfp4')));
  assert.ok(!normalizeReport(old).warnings.some(w => w.includes('can no longer be nvfp4')), 'nothing left to take out');
});

test('no usable speed signal clears effective weight and note on the next report', () => {
  setup(); delete state.report.layers[0].time_ms.nvfp4; computeAssignments(); updateSummaryAndRecipe();
  assert.equal(elements['speed-note'].hidden, false);
  context.api.stubViews();
  const second = smallReport([layer('only', 10, .01, 0)]);
  assert.equal(context.api.loadReportObject(second, '', false), true);
  assert.equal(state.effectiveSpeedWeight, 0); assert.equal(state.speedNote, ''); assert.equal(elements['speed-note'].hidden, true);
  state.overrides = {}; computeAssignments(); assert.equal(state.effectiveSpeedWeight, 0); assert.equal(state.speedNote, '');
  delete state.report.layers[0].time_ms.nvfp4; computeAssignments(); assert.match(state.speedNote, /1 candidate/); assert.equal(state.effectiveSpeedWeight, 0);
  setup(); state.report.layers.forEach(l => { l.time_ms.nvfp4 = null; }); computeAssignments(); assert.match(state.speedNote, /60 candidate/); assert.equal(state.effectiveSpeedWeight, 0);
  state.report.layers.forEach(l => { state.overrides[l.name] = 'bf16'; }); computeAssignments(); assert.equal(state.speedNote, ''); assert.equal(state.effectiveSpeedWeight, 0);
});

test('speed controls preserve typed values until change', () => {
  context.api.initEvents(); const box = elements['speed-number'], slider = elements['speed-slider'];
  const dispatch = (el, type) => el.listeners[type].forEach(fn => fn({ target: el }));
  box.value = '123'; dispatch(box, 'input'); assert.equal(box.value, '123'); assert.equal(slider.value, 90); assert.equal(state.speedWeight, .9);
  dispatch(box, 'change'); assert.equal(box.value, 90);
  box.value = ''; dispatch(box, 'input'); assert.equal(state.speedWeight, .9); assert.equal(box.value, '');
  dispatch(box, 'change'); assert.equal(box.value, 90);
  slider.value = '42'; dispatch(slider, 'input'); assert.equal(box.value, 42); assert.equal(state.speedWeight, .42);
  assert.match(html, /id="speed-slider" min="0" max="90"/); assert.match(html, /id="speed-number" min="0" max="90"/);
});

test('slower count excludes pinned bf16 and offload note respects the boundary', () => {
  const a = layer('A', 10, .01, -1), b = layer('B', 10, .01, -1), c = layer('C', 10, .01, 1);
  setup(smallReport([a, b, c])); state.overrides = { A: 'bf16', B: 'nvfp4', C: 'nvfp4' }; computeAssignments();
  const boundary = state.report.layers.reduce((s, l) => s + l.bytes.bf16, 0) * .01;
  for (const [bytes, expected] of [[boundary - .001, false], [boundary, false], [boundary + .001, true]]) {
    state.report.baseline_offloaded_bytes = bytes;
    assert.equal(normalizeReport(state.report).warnings.some(w => w.includes('between RAM and VRAM')), expected);
    updateSummaryAndRecipe(); assert.equal(elements['sum-time-note'].textContent.includes('likely pessimistic'), expected);
  }
  assert.equal(computeEstimates().slowerLayers, 1); assert.equal(elements['sum-slower'].textContent, '1 nvfp4 layer is slower than int8');
  state.overrides.B = 'bf16'; computeAssignments(); updateSummaryAndRecipe(); assert.equal(elements['sum-slower'].textContent, '0 nvfp4 layers are slower than int8');
});

test('rankings match independent formulas in both modes, including old weight zero', () => {
  for (const mode of ['error_budget', 'vram_target']) for (const weight of [0, 0.25, 1]) {
    setup(); state.mode = mode; state.speedWeight = weight;
    const expected = reference(state.report, mode, weight, state.budget, state.vramTargetGb * 1e9);
    computeAssignments(); assert.deepEqual(plain(state.assignments), expected);
    if (mode === 'vram_target') assert.ok(computeEstimates().mixBytes <= state.vramTargetGb * 1e9);
  }
});
test('nonpositive speed benefit is skipped and pins stay fixed', () => {
  setup(); state.speedWeight = 1; state.budget = 10; state.overrides.l0 = 'bf16'; computeAssignments();
  assert.equal(state.assignments.l0, 'bf16');
  assert.equal(state.assignments.l4, 'int8_convrot');
  assert.equal(state.assignments.l3, 'nvfp4');
});
test('missing candidate timing disables speed and reports it; recipe records used weight', () => {
  setup(); delete state.report.layers[1].time_ms.nvfp4; computeAssignments(); updateSummaryAndRecipe();
  assert.match(state.speedNote, /1 candidate/); assert.equal(state.effectiveSpeedWeight, 0);
  assert.equal(JSON.parse(elements['recipe-json-textarea'].value).params.speed_weight, 0);
  state.speedWeight = 0; computeAssignments(); assert.equal(state.speedNote, '');
  state.report.layers[1].time_ms.nvfp4 = 1; state.speedWeight = 0.253456; computeAssignments(); updateSummaryAndRecipe();
  assert.equal(JSON.parse(elements['recipe-json-textarea'].value).params.speed_weight, 0.2535);
});
test('layer fallback, offload warning, slower readout, and nonpositive step', () => {
  setup(); state.report.baseline_step_ms = null; state.report.baseline_offloaded_bytes = 5000;
  const warnings = normalizeReport(state.report).warnings.join(' '); assert.match(warnings, /layer time is shown/); assert.doesNotMatch(warnings, /between RAM and VRAM/);
  const offload = bytes => normalizeReport(Object.assign(structuredClone(state.report), { baseline_step_ms: 900, baseline_offloaded_bytes: bytes })).warnings.join(' ');
  assert.match(offload(5000), /moving weights between RAM and VRAM/); assert.doesNotMatch(offload(1000), /between RAM and VRAM/); assert.doesNotMatch(offload(null), /between RAM and VRAM/);
  computeAssignments(); let est = computeEstimates(); assert.equal(est.stepMs, null); assert.ok(est.layerMs > 0); assert.ok(est.slowerLayers > 0);
  updateSummaryAndRecipe(); assert.match(elements['sum-time-label'].textContent, /Layer time/); assert.match(elements['sum-time-note'].textContent, /Excludes attention/);
  assert.equal(JSON.parse(elements['recipe-json-textarea'].value).estimate.step_ms, null);
  state.report.baseline_step_ms = 0.01; est = computeEstimates(); assert.equal(est.stepMs, null); updateSummaryAndRecipe(); assert.equal(elements['sum-step-ms'].textContent, 'n/a');
});
const reportPath = path.join(root, 'runs/flux2-klein-9b-mix/report.json');
test('local flux report agrees with independent ranking and supplied reference values', { skip: !fs.existsSync(reportPath) }, () => {
  const report = JSON.parse(fs.readFileSync(reportPath, 'utf8'));
  for (const [mode, value, w, gb, error, ms, count] of [
    ['vram_target', 7, 0, 6.98, .2603, 314.3, 49], ['vram_target', 7, .25, 6.98, .2677, 304.7, 50],
    ['vram_target', 7.5, .25, 7.50, .2054, 309.8, 33],
    ['vram_target', 8, .25, 7.98, .1429, 328.4, 22], ['error_budget', .26, 0, 7.00, .2597, 315.6, 50],
    ['error_budget', .26, .25, 7.01, .2584, 308.9, 49], ['error_budget', .1, .25, 8.38, .0995, 349.1, 17]
  ]) {
    setup(structuredClone(report)); state.mode = mode; state.speedWeight = w; if (mode === 'vram_target') state.vramTargetGb = value; else state.budget = value;
    const expected = reference(state.report, mode, w, state.budget, state.vramTargetGb * 1e9);
    computeAssignments(); assert.deepEqual(plain(state.assignments), expected);
    const est = computeEstimates(); const time = state.report.layers.reduce((s, l) => s + (l.calls_per_step ?? 1) * l.time_ms[state.assignments[l.name]], 0);
    console.log(`${mode} ${value} w=${w}: ${(est.mixBytes / 1e9).toFixed(2)} GB, ${est.sumRelMse.toFixed(4)}, ${time.toFixed(1)} ms, ${est.counts.nvfp4} nvfp4`);
    assert.equal(Number((est.mixBytes / 1e9).toFixed(2)), gb); assert.equal(Number(est.sumRelMse.toFixed(4)), error);
    assert.equal(Number(time.toFixed(1)), ms); assert.equal(est.counts.nvfp4, count);
  }
});

// ---- error score (model output / layer output), made-up inputs, per-score budgets ----
function withModel(l, int8, nvfp4) {
  if (int8 !== null) l.error.int8_convrot.model_mse = int8;
  if (nvfp4 !== null) l.error.nvfp4.model_mse = nvfp4;
  return l;
}
// Four equal layers: the layer score ranks A < B < C < D, the model score the other way round.
function rankedReport() {
  return smallReport([['A', .01, .04], ['B', .02, .03], ['C', .03, .02], ['D', .04, .01]]
    .map(([n, layerErr, modelErr]) => withModel(layer(n, 1000, layerErr, 0), 0, modelErr)));
}
function movedNames() { return Object.keys(state.assignments).filter(n => state.assignments[n] === 'nvfp4').sort(); }
function ready() { context.api.stubViews(); if (!elements['metric-select'].listeners.change) context.api.initEvents(); }

test('old reports: no new fields means layer score, same assignments, same recipe numbers', () => {
  for (const mode of ['error_budget', 'vram_target']) {
    setup(); state.mode = mode; state.speedWeight = .25;
    const expected = reference(state.report, mode, .25, state.budget, state.vramTargetGb * 1e9);
    computeAssignments(); assert.equal(state.metricActive, 'layer'); assert.deepEqual(plain(state.assignments), expected);
    assert.equal(state.noModelScoreCount, 0); assert.equal(state.syntheticHeldCount, 0);
    // an explicit captured source changes nothing either
    state.report.layers.forEach(l => { l.error_source = 'captured'; });
    computeAssignments(); assert.deepEqual(plain(state.assignments), expected);
  }
  setup(); computeAssignments(); updateSummaryAndRecipe();
  const rec = JSON.parse(elements['recipe-json-textarea'].value);
  assert.equal(rec.params.metric, 'layer'); assert.equal(rec.params.allow_synthetic_nvfp4, false); assert.equal(rec.params.budget, 0.16);
  assert.ok(!('sum_model_mse' in rec.estimate)); assert.equal(elements['sum-error-label'].textContent, 'Total Error (Σ rel_mse)');
  assert.equal(elements['sum-output-change'].hidden, true); assert.equal(elements['metric-note'].hidden, true); assert.equal(elements['synthetic-note'].hidden, true);
});

test('made-up inputs: never moved to nvfp4 unless allowed, in both modes; a pin still wins', () => {
  for (const mode of ['vram_target', 'error_budget']) {
    const make = () => { const r = smallReport([layer('A', 1000, .01, 0), layer('S', 1000, .001, 0), layer('B', 1000, .01, 0)]); r.layers[1].error_source = 'synthetic'; return r; };
    setup(make()); state.mode = mode; state.speedWeight = 0; state.vramTargetGb = 1 / 1e9; state.budget = 10;
    computeAssignments(); assert.deepEqual(plain(state.assignments), { A: 'nvfp4', S: 'int8_convrot', B: 'nvfp4' }, mode);
    assert.equal(state.syntheticHeldCount, 1);
    state.allowSyntheticNvfp4 = true; computeAssignments(); assert.deepEqual(movedNames(), ['A', 'B', 'S'], mode); assert.equal(state.syntheticHeldCount, 0);
    state.allowSyntheticNvfp4 = false; state.overrides = { S: 'nvfp4' }; computeAssignments(); assert.equal(state.assignments.S, 'nvfp4', mode);
    state.overrides = { S: 'bf16', A: 'bf16' }; state.allowSyntheticNvfp4 = true; computeAssignments();
    assert.equal(state.assignments.S, 'bf16'); assert.equal(state.assignments.A, 'bf16');
  }
  // the report warning names the count, and only synthetic counts
  const r = smallReport([layer('A', 10, .01, 0), layer('S', 10, .01, 0), layer('T', 10, .01, 0)]); r.layers[1].error_source = 'synthetic'; r.layers[2].error_source = 'synthetic';
  assert.match(normalizeReport(r).warnings.join(' '), /^2 layer\(s\) were measured on made-up inputs/);
  r.layers.forEach(l => { l.error_source = 'captured'; }); assert.doesNotMatch(normalizeReport(r).warnings.join(' '), /made-up/);
});

test('score switch: auto picks model when any layer has model_mse, and the ranking follows the score', () => {
  setup(rankedReport()); state.mode = 'vram_target'; state.speedWeight = 0; state.vramTargetGb = 2400 / 1e9;
  computeAssignments(); assert.equal(state.metricActive, 'model'); assert.deepEqual(movedNames(), ['C', 'D']);
  state.metric = 'layer'; computeAssignments(); assert.equal(state.metricActive, 'layer'); assert.deepEqual(movedNames(), ['A', 'B']);
  state.metric = 'model'; computeAssignments(); assert.deepEqual(movedNames(), ['C', 'D']);
  const noModel = smallReport([layer('A', 1000, .01, 0), layer('B', 1000, .02, 0)]);
  setup(noModel); state.metric = 'auto'; computeAssignments(); assert.equal(state.metricActive, 'layer');
  assert.equal(context.api.getLayerError(state.report.layers[0], 'nvfp4'), .01);
  setup(rankedReport()); computeAssignments(); assert.equal(context.api.getLayerError(state.report.layers[0], 'nvfp4'), .04);
});

test('each score keeps its own error budget and int8 protection threshold', () => {
  setup(rankedReport()); state.mode = 'error_budget'; state.speedWeight = 0;
  state.budget = 0.025; state.modelBudget = 0.05;
  computeAssignments(); assert.equal(state.metricActive, 'model'); assert.deepEqual(movedNames(), ['C', 'D']);  // .01 + .02 <= .05, + .03 > .05
  state.budget = 100; computeAssignments(); assert.deepEqual(movedNames(), ['C', 'D']);  // the layer budget is not used
  state.modelBudget = 0.09; computeAssignments(); assert.deepEqual(movedNames(), ['B', 'C', 'D']);  // .06; + .04 would be .10
  state.modelBudget = 0.1; computeAssignments(); assert.deepEqual(movedNames(), ['A', 'B', 'C', 'D']);
  state.metric = 'layer'; state.budget = 0.025; computeAssignments(); assert.deepEqual(movedNames(), ['A']);  // .01 <= .025, + .02 > .025
  state.modelBudget = 0.0001; computeAssignments(); assert.deepEqual(movedNames(), ['A']);  // the model budget is not used
  // budget note: units and decimals follow the score
  setup(rankedReport()); state.mode = 'error_budget'; state.modelBudget = 0.0001; state.report.layers[0].error.int8_convrot.model_mse = 0.0005; computeAssignments();
  assert.match(state.budgetNote, /Budget 1\.00e-4 is below the minimum achievable error 5\.00e-4/);
  // protection threshold: the layer rel_mse of A is above 0.0018 and its model_mse below 0.001, B the other way round
  const prot = () => { const r = rankedReport(); r.layers[0].error.int8_convrot.rel_mse = 0.01; r.layers[0].error.int8_convrot.model_mse = 0.0001;
    r.layers[1].error.int8_convrot.rel_mse = 0.0001; r.layers[1].error.int8_convrot.model_mse = 0.002; return r; };
  setup(prot()); state.mode = 'error_budget'; state.budget = 0; state.modelBudget = 0;
  computeAssignments(); assert.equal(state.assignments.A, 'int8_convrot'); assert.equal(state.assignments.B, 'bf16');
  state.int8Threshold = 0.1; state.modelInt8Threshold = 0.00001; computeAssignments(); assert.equal(state.assignments.A, 'bf16'); assert.equal(state.assignments.B, 'bf16');
  state.metric = 'layer'; computeAssignments(); assert.equal(state.assignments.A, 'int8_convrot'); assert.equal(state.assignments.B, 'int8_convrot');
  state.int8Threshold = 0.0018; computeAssignments(); assert.equal(state.assignments.A, 'bf16'); assert.equal(state.assignments.B, 'int8_convrot');
});

test('under the model score a layer without model_mse is never moved (pins still work), and the note counts them', () => {
  const make = () => {
    const m = withModel(layer('M', 1000, .001, 0), 0, null);          // no nvfp4 model score
    const n = withModel(layer('N', 1000, .001, 0), null, .01);        // no model score for its starting format (int8)
    const b = withModel(layer('B0', 1000, .001, 0), null, .01);       // starts at bf16 (no int8): bf16 needs no score
    b.allowed = ['bf16', 'nvfp4']; delete b.error.int8_convrot;
    const ok = withModel(layer('OK', 1000, .001, 0), 0, .01);
    return smallReport([m, n, b, ok]);
  };
  setup(make()); state.mode = 'vram_target'; state.speedWeight = 0; state.vramTargetGb = 1 / 1e9; state.metric = 'model';
  computeAssignments(); assert.deepEqual(plain(state.assignments), { M: 'int8_convrot', N: 'int8_convrot', B0: 'nvfp4', OK: 'nvfp4' });
  assert.equal(state.noModelScoreCount, 2);
  state.overrides = { M: 'nvfp4' }; computeAssignments(); assert.equal(state.assignments.M, 'nvfp4'); assert.equal(state.noModelScoreCount, 1);
  state.overrides = {}; state.metric = 'layer'; computeAssignments(); assert.deepEqual(movedNames(), ['B0', 'M', 'N', 'OK']); assert.equal(state.noModelScoreCount, 0);
  state.metric = 'model'; state.mode = 'error_budget'; state.modelBudget = 10; computeAssignments();
  assert.deepEqual(plain(state.assignments), { M: 'int8_convrot', N: 'int8_convrot', B0: 'nvfp4', OK: 'nvfp4' });
  context.api.stubViews(); updateSummaryAndRecipe();
  assert.match(elements['metric-note'].textContent, /^2 layer\(s\) have no model score/); assert.equal(elements['metric-note'].hidden, false);
  state.metric = 'layer'; computeAssignments(); updateSummaryAndRecipe(); assert.equal(elements['metric-note'].hidden, true);
});

test('recipe and summary: params.metric, budget in the score units, estimate.sum_model_mse, output change', () => {
  context.api.stubViews();
  setup(rankedReport()); state.mode = 'error_budget'; state.speedWeight = 0; state.modelBudget = 0.05; state.budget = 0.3; state.allowSyntheticNvfp4 = true;
  computeAssignments(); updateSummaryAndRecipe();
  let rec = JSON.parse(elements['recipe-json-textarea'].value);
  assert.deepEqual(rec.params, { budget: 0.05, speed_weight: 0, metric: 'model', allow_synthetic_nvfp4: true });
  assert.equal(rec.estimate.sum_model_mse, 0.03); assert.equal(rec.estimate.sum_rel_mse, 0.07);  // C and D moved
  assert.equal(elements['sum-error-label'].textContent, 'Total Error (Σ model_mse)'); assert.equal(elements['sum-total-error'].textContent, '0.0300');
  assert.equal(elements['sum-output-change'].textContent, '≈ 17.3% output change'); assert.equal(elements['sum-output-change'].hidden, false);
  state.metric = 'layer'; computeAssignments(); updateSummaryAndRecipe();
  rec = JSON.parse(elements['recipe-json-textarea'].value);
  assert.equal(rec.params.metric, 'layer'); assert.equal(rec.params.budget, 0.3); assert.ok(!('sum_model_mse' in rec.estimate));
  assert.equal(elements['sum-error-label'].textContent, 'Total Error (Σ rel_mse)'); assert.equal(elements['sum-output-change'].hidden, true);
  state.metric = 'model'; state.mode = 'vram_target'; state.vramTargetGb = 2400 / 1e9; computeAssignments(); updateSummaryAndRecipe();
  rec = JSON.parse(elements['recipe-json-textarea'].value);
  assert.deepEqual(Object.keys(rec.params), ['target_bytes', 'speed_weight', 'metric', 'allow_synthetic_nvfp4']); assert.equal(rec.params.metric, 'model');
  assert.equal(computeEstimates().sumModelMse, rec.estimate.sum_model_mse);
});

test('controls: switching the score swaps budget, threshold and slider ranges and keeps each own value', () => {
  ready();
  setup(rankedReport()); state.budget = 0.16; state.int8Threshold = 0.0018; computeAssignments(); context.api.syncMetricControls();
  assert.equal(elements['metric-row'].hidden, false); assert.equal(elements['metric-select'].value, 'model');
  assert.equal(elements['budget-number'].value, 0.05); assert.equal(elements['budget-log-slider'].min, '-3.3'); assert.equal(elements['budget-log-slider'].max, '0');
  assert.equal(elements['int8-thresh-number'].value, 0.001); assert.equal(elements['int8-thresh-slider'].min, '-5'); assert.equal(elements['int8-thresh-slider'].max, '-2');
  assert.match(elements['budget-label-text'].textContent, /model_mse/);
  // change the model budget and threshold, switch to layer and back
  dispatch(elements['budget-log-slider'], 'input', { value: '-2' }); assert.equal(state.modelBudget, 0.01); assert.equal(state.budget, 0.16);
  dispatch(elements['budget-number'], 'input', { value: '0.07' }); assert.equal(state.modelBudget, 0.07);
  dispatch(elements['int8-thresh-slider'], 'input', { value: '-4' }); assert.equal(state.modelInt8Threshold, 0.0001); assert.equal(state.int8Threshold, 0.0018);
  elements['metric-select'].value = 'layer'; dispatch(elements['metric-select'], 'change');
  assert.equal(state.metricActive, 'layer'); assert.equal(elements['budget-number'].value, 0.16); assert.equal(elements['budget-log-slider'].min, '-2.3');
  assert.equal(elements['int8-thresh-number'].value, 0.0018); assert.equal(elements['int8-thresh-slider'].max, '-1.5');
  dispatch(elements['budget-log-slider'], 'input', { value: '-1' }); assert.equal(state.budget, 0.1); assert.equal(state.modelBudget, 0.07);
  elements['metric-select'].value = 'model'; dispatch(elements['metric-select'], 'change');
  assert.equal(state.metricActive, 'model'); assert.equal(elements['budget-number'].value, 0.07); assert.equal(elements['int8-thresh-number'].value, 0.0001);
  assert.equal(Number(elements['budget-log-slider'].value), Math.log10(0.07).toFixed(4) * 1);
  // changing the score re-ran the optimizer (the layer ranking moved A,B; the model ranking moves other layers)
  state.mode = 'vram_target'; state.speedWeight = 0; state.vramTargetGb = 2400 / 1e9;
  elements['metric-select'].value = 'layer'; dispatch(elements['metric-select'], 'change'); assert.deepEqual(movedNames(), ['A', 'B']);
  elements['metric-select'].value = 'model'; dispatch(elements['metric-select'], 'change'); assert.deepEqual(movedNames(), ['C', 'D']);
  // a report without model scores hides the control
  setup(smallReport([layer('A', 10, .01, 0)])); computeAssignments(); context.api.syncMetricControls();
  assert.equal(elements['metric-row'].hidden, true); assert.equal(elements['metric-select'].value, 'layer');
  // the made-up-input switch: shown only when the report has such layers, and re-runs the optimizer
  assert.equal(elements['synthetic-row'].hidden, true);
  const r = smallReport([layer('A', 1000, .01, 0), layer('S', 1000, .01, 0)]); r.layers[1].error_source = 'synthetic';
  setup(r); state.mode = 'vram_target'; state.vramTargetGb = 1 / 1e9; state.speedWeight = 0; computeAssignments(); context.api.syncMetricControls();
  assert.equal(elements['synthetic-row'].hidden, false); assert.equal(elements['allow-synth-nvfp4'].checked, false); assert.equal(state.assignments.S, 'int8_convrot');
  elements['allow-synth-nvfp4'].checked = true; dispatch(elements['allow-synth-nvfp4'], 'change'); assert.equal(state.allowSyntheticNvfp4, true); assert.equal(state.assignments.S, 'nvfp4');
  // loading another report resets the choice and the switch
  assert.equal(context.api.loadReportObject(smallReport([layer('Z', 10, .01, 0)]), '', false), true);
  assert.equal(state.metric, 'auto'); assert.equal(state.allowSyntheticNvfp4, false); assert.equal(elements['allow-synth-nvfp4'].checked, false);
});

test('example report: model scores with a different depth pattern, two made-up layers, a sensitivity block', () => {
  ready();
  const ex = context.api.buildExampleReport();
  assert.equal(normalizeReport(ex).error, null);
  assert.equal(ex.layers.filter(l => l.error_source === 'synthetic').length, 2);
  assert.ok(ex.layers.every(l => l.error_source === 'synthetic' || l.error_source === 'captured'));
  assert.ok(ex.layers.every(l => typeof l.error.int8_convrot.model_mse === 'number' && l.model_status === 'measured'));
  assert.match(normalizeReport(ex).warnings.join(' '), /^2 layer\(s\) were measured on made-up inputs/);
  assert.match(context.api.sensitivityLine(ex.sensitivity), /^Model-output test: group granularity, 4 sampled step\(s\) of 8, formats int8_convrot, w6a8, nvfp4; noise floor 0\.00400; \d+ group\(s\): 0 not_called, 0 failed\.$/);
  // no noise floor (null, missing, junk) adds nothing
  for (const nf of [null, undefined, 'x', {}, { rel_l2: null }, { rel_l2: 'a' }]) {
    const sens = Object.assign({}, ex.sensitivity, { noise_floor: nf });
    assert.doesNotMatch(context.api.sensitivityLine(sens), /noise/, JSON.stringify(nf));
  }
  assert.match(context.api.sensitivityLine(Object.assign({}, ex.sensitivity, { noise_floor: { rel_l2: 0.0004 } })), /formats int8_convrot, w6a8, nvfp4; noise floor 4\.00e-4; \d+ group/);
  assert.equal(context.api.sensitivityLine(null), ''); assert.equal(context.api.sensitivityLine(undefined), '');
  assert.match(context.api.sensitivityLine({ granularity: 'linear', steps: [0], formats: ['nvfp4'], groups: [{ status: 'not_called' }, { status: 'failed' }, { status: 'failed' }, null] }), /1 sampled step\(s\), formats nvfp4; 4 group\(s\): 1 not_called, 2 failed/);
  // the layer score is exactly what it was (no extra prng draws): spot check a few values
  const again = context.api.buildExampleReport(); assert.deepEqual(plain(again), plain(ex));
  assert.equal(context.api.loadReportObject(ex, '', true), true);
  assert.equal(state.metricActive, 'model'); assert.equal(state.hasModelScore, true);
  state.mode = 'vram_target'; state.speedWeight = 0; state.vramTargetGb = 7;
  computeAssignments(); const modelMix = plain(state.assignments);
  state.metric = 'layer'; computeAssignments(); const layerMix = plain(state.assignments);
  assert.notDeepEqual(modelMix, layerMix);
  state.allowSyntheticNvfp4 = false; state.vramTargetGb = 0.5;
  state.metric = 'auto'; computeAssignments();
  for (const l of ex.layers) if (l.error_source === 'synthetic') assert.notEqual(state.assignments[l.name], 'nvfp4');
  assert.equal(state.syntheticHeldCount, 2);
  state.allowSyntheticNvfp4 = true; computeAssignments();
  for (const l of ex.layers) if (l.error_source === 'synthetic') assert.equal(state.assignments[l.name], 'nvfp4');
  // defaults of the model score fit a usable mix in error-budget mode
  state.allowSyntheticNvfp4 = false; state.mode = 'error_budget'; state.speedWeight = 0; computeAssignments();
  const n4 = Object.values(state.assignments).filter(f => f === 'nvfp4').length;
  assert.ok(n4 > 0 && n4 < ex.layers.length, 'nvfp4 count ' + n4);
});

test('review fixes: budget box limits, 3-significant-digit slider values, score display, stale header, sort column', () => {
  ready();
  setup(rankedReport()); computeAssignments(); context.api.syncMetricControls();
  // 1: the budget number box follows the active score's range (min/max set with the value)
  assert.equal(elements['budget-number'].min, '0.0001'); assert.equal(elements['budget-number'].max, '10');
  elements['metric-select'].value = 'layer'; dispatch(elements['metric-select'], 'change');
  assert.equal(elements['budget-number'].min, '0.001'); assert.equal(elements['budget-number'].max, '10');
  elements['metric-select'].value = 'model'; dispatch(elements['metric-select'], 'change');
  assert.equal(elements['budget-number'].min, '0.0001');
  // 2: slider values keep 3 significant digits under the model score, fixed decimals (as before) under the layer score
  dispatch(elements['int8-thresh-slider'], 'input', { value: '-4.9' }); assert.equal(state.modelInt8Threshold, 0.0000126);
  dispatch(elements['int8-thresh-slider'], 'input', { value: '-5' }); assert.equal(state.modelInt8Threshold, 0.00001);
  dispatch(elements['budget-log-slider'], 'input', { value: '-3.3' }); assert.equal(state.modelBudget, 0.000501);
  dispatch(elements['budget-log-slider'], 'input', { value: '-0.3' }); assert.equal(state.modelBudget, 0.501);
  state.mode = 'error_budget'; computeAssignments(); updateSummaryAndRecipe();
  assert.equal(JSON.parse(elements['recipe-json-textarea'].value).params.budget, 0.501);
  elements['metric-select'].value = 'layer'; dispatch(elements['metric-select'], 'change');
  dispatch(elements['budget-log-slider'], 'input', { value: '-0.3' }); assert.equal(state.budget, 0.5012);
  dispatch(elements['int8-thresh-slider'], 'input', { value: '-2.7447' }); assert.equal(state.int8Threshold, 0.00180);
  // 3: the model total shows 3 significant digits (exponent form below 1e-3); the layer total stays at 4 decimals
  elements['metric-select'].value = 'model'; dispatch(elements['metric-select'], 'change');
  state.report.layers.forEach((l) => { l.error.int8_convrot.model_mse = 0.00001; l.error.nvfp4.model_mse = 0.00001; });
  state.overrides = {}; state.mode = 'error_budget'; state.modelBudget = 1; computeAssignments(); updateSummaryAndRecipe();
  assert.equal(elements['sum-total-error'].textContent, '4.00e-5');
  state.report.layers[0].error.nvfp4.model_mse = 0.0123456; computeAssignments(); updateSummaryAndRecipe();
  assert.equal(elements['sum-total-error'].textContent, '0.0124');
  elements['metric-select'].value = 'layer'; dispatch(elements['metric-select'], 'change'); updateSummaryAndRecipe();
  assert.match(elements['sum-total-error'].textContent, /^\d+\.\d{4}$/);
  // 4 and 5: loading a report without model scores resets the inspector header and a sort column it does not show
  assert.equal(context.api.loadReportObject(context.api.buildExampleReport(), '', true), true);
  assert.equal(elements['tt-th-model'].hidden, false);
  state.sortCol = 'nvfp4_model'; state.sortAsc = false;
  assert.equal(context.api.loadReportObject(smallReport([layer('Z', 10, .01, 0)]), '', false), true);
  assert.equal(elements['tt-th-model'].hidden, true);
  assert.equal(state.sortCol, 'index'); assert.equal(state.sortAsc, true);
  // a column the new report does show is kept; 'inputs' falls back when no layer has error_source
  assert.equal(context.api.loadReportObject(context.api.buildExampleReport(), '', true), true);
  state.sortCol = 'inputs'; state.sortAsc = false;
  assert.equal(context.api.loadReportObject(context.api.buildExampleReport(), '', true), true); assert.equal(state.sortCol, 'inputs');
  assert.equal(context.api.loadReportObject(smallReport([layer('Z', 10, .01, 0)]), '', false), true);
  assert.equal(state.sortCol, 'index');
  state.sortCol = 'nvfp4_mse'; state.sortAsc = false;
  assert.equal(context.api.loadReportObject(smallReport([layer('Z', 10, .01, 0)]), '', false), true);
  assert.equal(state.sortCol, 'nvfp4_mse'); assert.equal(state.sortAsc, false);
  state.sortCol = 'index'; state.sortAsc = true;
});

// ---- w6a8 (shared vectors with tests/test_optimize.py) ----
const INT8 = 'int8_convrot', W6 = 'w6a8', NV = 'nvfp4';
function vlayer(name, int8, w6a8, nvfp4, eW6, eNv, times = {}) {
  const sizes = { int8_convrot: int8, w6a8, nvfp4 }, errors = { int8_convrot: 0, w6a8: eW6, nvfp4: eNv };
  const allowed = ['bf16', ...Object.keys(sizes).filter(f => sizes[f] != null)];
  const bytes = { bf16: 2 * int8 }, error = {}, time_ms = { bf16: 30 };
  for (const f of allowed.slice(1)) { bytes[f] = sizes[f]; time_ms[f] = 20; }
  for (const f of Object.keys(errors)) if (errors[f] != null) error[f] = { rel_mse: errors[f] };
  return { name, block: 'b', kind: 'other', allowed, bytes, error, time_ms: Object.assign(time_ms, times), calls_per_step: 1 };
}
const v1 = () => [vlayer('A', 1000, 800, 600, 1, 8), vlayer('B', 1000, 800, 600, 4, 6), vlayer('C', 1000, null, 600, null, 16)];
const v4 = () => [vlayer('T', 1000, null, 900, null, 0, { nvfp4: 4 }), vlayer('B', 1000, 800, 600, 1, 4), vlayer('C', 2000, null, 1000, null, 12)];
function mix(layers, extra) {
  setup({ schema: 'mqo/1', kind: 'report', model: { name: 't' }, non_quantizable_bytes: 0, baseline_step_ms: 1000, layers });
  state.speedWeight = 0;
  Object.assign(state, extra);
  computeAssignments();
  return layers.map(l => state.assignments[l.name]);
}
const atSize = (layers, target, extra) => mix(layers, Object.assign({ mode: 'vram_target', vramTargetGb: target / 1e9 }, extra));
const atBudget = (layers, budget) => mix(layers, { mode: 'error_budget', budget, int8Threshold: 100 });

test('w6a8: a layer steps through it only when it is on the hull', () => {
  assert.deepEqual(atSize(v1(), 2800), [W6, INT8, INT8]);
  assert.deepEqual(atSize(v1(), 2400), [W6, NV, INT8]);
  assert.deepEqual(atSize(v1(), 2300), [NV, NV, INT8]);
});

test('w6a8: never a worse mix than the search without it', () => {
  const layers = () => [vlayer('A', 1000, null, 900, null, 10), vlayer('B', 1000, 950, 900, 1, 30)];
  assert.deepEqual(atSize(layers(), 1900), [NV, INT8]);
  assert.deepEqual(atSize(layers(), 1950), [INT8, W6]);
});

test('w6a8: w6a8-only layers, unmeasured layers and made-up inputs', () => {
  const layers = () => {
    const d = vlayer('D', 1000, 800, 600, 0, 0); d.error_source = 'synthetic';
    return [vlayer('A', 1000, 800, null, 2, null), vlayer('B', 1000, null, 600, null, 2), vlayer('C', 1000, 800, 600, null, 12), d];
  };
  assert.deepEqual(atSize(layers(), 3400), [W6, NV, INT8, INT8]);
  assert.deepEqual(atSize(layers(), 3300), [INT8, NV, NV, INT8]);
  assert.deepEqual(atSize(layers(), 1), [W6, NV, NV, INT8]);
  assert.equal(state.syntheticHeldCount, 1);
  assert.deepEqual(atSize(layers(), 1, { allowSyntheticNvfp4: true }), [W6, NV, NV, NV]);
});

test('w6a8: speed weight gives back the last step', () => {
  assert.deepEqual(atSize(v4(), 2950, { speedWeight: .5 }), [NV, INT8, NV]);
  assert.equal(computeEstimates().mixBytes, 2900);
  assert.equal(state.effectiveSpeedWeight, .5);
  assert.deepEqual(atSize(v4(), 2700, { speedWeight: .5 }), [NV, W6, NV]);
  assert.equal(state.effectiveSpeedWeight, .5);
  const layers = v4(); delete layers[1].time_ms.w6a8;
  assert.deepEqual(atSize(layers, 2700, { speedWeight: .5 }), [NV, W6, NV]);
  assert.equal(state.effectiveSpeedWeight, 0);
});

test('w6a8: a second step ranked ahead of its first, and both steps of a layer given back', () => {
  const ahead = [vlayer('A', 1000, 990, 600, 0, 0, { w6a8: 19, nvfp4: 10 }), vlayer('B', 1000, 800, null, 1, null)];
  assert.deepEqual(atSize(ahead, 1400, { speedWeight: .5 }), [NV, W6]);
  const back = [vlayer('T', 1000, null, 900, null, 0, { nvfp4: 4 }), vlayer('B', 1000, 800, 600, 1, 4),
    vlayer('C', 2000, null, 1000, null, 40), vlayer('D', 1000, 800, null, 0, null, { w6a8: 4 })];
  assert.deepEqual(atSize(back, 3700, { speedWeight: .5 }), [NV, INT8, NV, W6]);
});

test('w6a8: error budget', () => {
  assert.deepEqual(atBudget(v1(), 5), [W6, INT8, INT8]);
  assert.deepEqual(atBudget(v1(), 8), [W6, NV, INT8]);
  assert.deepEqual(atBudget(v1(), 14), [NV, NV, INT8]);
});

test('w6a8: pins, notes and counts name it, and a report without it reads as before', () => {
  atSize(v1(), 1800, { overrides: { A: W6, B: INT8 } });
  assert.deepEqual(plain(state.assignments), { A: W6, B: INT8, C: NV });
  updateSummaryAndRecipe();
  assert.match(elements['vram-closest-note'].textContent, /Releasing pins would free up to 0\.00 GB/);
  assert.equal(elements['count-w6a8'].textContent, '1');
  assert.equal(JSON.parse(elements['recipe-json-textarea'].value).layers.A, W6);
  state.overrides = {}; context.api.syncMetricControls();
  assert.equal(elements['pill-w6a8'].hidden, false);
  assert.equal(elements['filter-w6a8'].hidden, false);
  assert.equal(elements['allow-synth-label'].textContent, 'Allow w6a8 and nvfp4 on layers measured on made-up inputs');
  atSize([vlayer('A', 1000, null, 600, null, 8)], 1); context.api.syncMetricControls();
  assert.equal(elements['pill-w6a8'].hidden, true);
  assert.equal(elements['filter-w6a8'].hidden, true);
  assert.equal(elements['allow-synth-label'].textContent, 'Allow nvfp4 on layers measured on made-up inputs');
});

test('w6a8: width layers lose both smaller formats, never leaving an empty list', () => {
  const name = 'label_emb.0.0';
  const report = (allowed) => ({ schema: 'mqo/1', kind: 'report', layers: [{ name, allowed }] });
  const a = report(['bf16', 'int8_convrot', 'w6a8', 'nvfp4']);
  assert.match(normalizeReport(a).warnings.join(' '), /1 layer\(s\) cannot be w6a8 or nvfp4/);
  assert.deepEqual(plain(a.layers[0].allowed), ['bf16', 'int8_convrot']);
  const b = report(['nvfp4', 'w6a8']); normalizeReport(b);
  assert.deepEqual(plain(b.layers[0].allowed), ['nvfp4', 'w6a8']);
});

// Seeded reports without w6a8, and a digest of the mixes the dashboard made for them before w6a8 existed.
function oldMixes(api) {
  let seed = 7;
  const rnd = (n) => { seed = (seed * 48271) % 2147483647; return seed % n; };
  const out = [];
  for (let r = 0; r < 80; r++) {
    const layers = Array.from({ length: 1 + rnd(25) }, (_, i) => {
      const bf = (1 + rnd(50)) * 1000, i8 = bf / 2 + rnd(4) * 10, nv = bf / 4 + rnd(4) * 10;
      const l = { name: 'l' + i, allowed: ['bf16', 'int8_convrot', 'nvfp4'].filter(() => rnd(10) > 0),
        bytes: { bf16: bf, int8_convrot: i8, nvfp4: nv }, calls_per_step: 1 + rnd(3),
        error: { int8_convrot: { rel_mse: rnd(6) * 0.0004 }, nvfp4: { rel_mse: rnd(9) * 0.0013 } },
        time_ms: { bf16: 4 + rnd(4), int8_convrot: 2 + rnd(3), nvfp4: 1 + rnd(5) } };
      if (!l.allowed.length) l.allowed = ['bf16'];
      if (r % 2) for (const f of ['int8_convrot', 'nvfp4']) if (rnd(8)) l.error[f].model_mse = rnd(9) * 0.0002;
      if (r % 3 === 0 && !rnd(5)) l.error_source = 'synthetic';
      if (!rnd(40)) delete l.time_ms.nvfp4;
      return l;
    });
    const total = layers.reduce((n, l) => n + l.bytes.bf16, 0);
    for (let k = 0; k < 12; k++) {
      const report = JSON.parse(JSON.stringify({ schema: 'mqo/1', kind: 'report', model: { name: 't' }, non_quantizable_bytes: 500, baseline_step_ms: 1000, layers }));
      api.normalizeReport(report);
      const pins = {};
      report.layers.forEach((l) => { if (!rnd(12)) pins[l.name] = l.allowed[rnd(l.allowed.length)]; });
      Object.assign(api.state, { report, overrides: pins, mode: k % 2 ? 'error_budget' : 'vram_target', metric: ['auto', 'layer', 'model'][rnd(3)],
        allowSyntheticNvfp4: !rnd(3), budget: [0, .005, .02, .1, 1][rnd(5)], modelBudget: [0, .0005, .002, .01, 1][rnd(5)],
        int8Threshold: [.0004, .0012, 1][rnd(3)], modelInt8Threshold: [.0001, .0006, 1][rnd(3)],
        vramTargetGb: total * [.6, .45, .3, .01][rnd(4)] / 1e9, speedWeight: [0, .25, .9][rnd(3)] });
      api.computeAssignments();
      const s = api.state;
      out.push([s.assignments, s.effectiveSpeedWeight, s.noModelScoreCount, s.syntheticHeldCount, s.speedNote, s.budgetNote, s.vramClosestNote]);
    }
  }
  return crypto.createHash('sha256').update(JSON.stringify(out)).digest('hex');
}

test('w6a8: a report without it gets the mix it got before', () => {
  assert.equal(oldMixes(context.api), 'e786020acba8cd7f586f3a2ee94107a514ea5add94756d62f45223044a5e21db');
});
