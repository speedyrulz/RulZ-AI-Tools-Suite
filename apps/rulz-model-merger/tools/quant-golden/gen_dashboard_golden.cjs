// Runs the mqo dashboard script (as its own test does) over many cases and writes golden JSON for the vitest parity tests.
// node tools/quant-golden/gen_dashboard_golden.cjs <mqo checkout> <outDir: tests/fixtures/quant>
// Re-run it when the bundled mqo is synced to a commit whose dashboard optimizer changed.
const fs = require('node:fs')
const vm = require('node:vm')
const path = require('node:path')
const root = process.argv[2]
const outDir = process.argv[3]
if (!root || !outDir) throw new Error('usage: node gen_dashboard_golden.cjs <mqo checkout> <outDir>')
const html = fs.readFileSync(path.join(root, 'dashboard/index.html'), 'utf8')
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1].replace(/\r\n/g, '\n')
if (!source.includes('  init();\n})();')) throw new Error('the dashboard script does not end with init() any more')
const script = source.replace('  init();\n})();', '  globalThis.api = { state, computeAssignments, computeEstimates, normalizeReport, updateSummaryAndRecipe };\n})();')
const elements = {}
const document = { getElementById(id) { return elements[id] ||= { value: '', textContent: '', hidden: false, listeners: {}, addEventListener() {}, classList: { toggle() {} } } }, querySelectorAll() { return [] } }
const context = { document, window: { addEventListener() {} }, setTimeout() {}, console }
vm.runInNewContext(script, context)
const { state, computeAssignments, computeEstimates, normalizeReport, updateSummaryAndRecipe } = context.api
const clone = (x) => JSON.parse(JSON.stringify(x))

function generated() {
  return { schema: 'mqo/1', kind: 'report', model: { name: 'test', sha256: 'f'.repeat(64) }, non_quantizable_bytes: 100, baseline_step_ms: 1000,
    layers: Array.from({ length: 60 }, (_, i) => ({ name: 'l' + i, allowed: ['bf16', 'int8_convrot', 'nvfp4'],
      bytes: { bf16: 2000 + i * 13, int8_convrot: 1000 + i * 7, nvfp4: 500 + i * 3 },
      error: { int8_convrot: { rel_mse: (i % 5) * 0.0001 }, nvfp4: { rel_mse: 0.001 + (i * 17 % 37) * 0.0003 } },
      time_ms: { bf16: 4, int8_convrot: 2, nvfp4: 1 + (i % 7) * 0.3 }, calls_per_step: 1 + i % 3 })) }
}
function layer(name, saved, error, timeSaved) {
  return { name, block: 'b', kind: 'other', allowed: ['bf16', 'int8_convrot', 'nvfp4'],
    bytes: { bf16: saved + 200, int8_convrot: saved + 100, nvfp4: 100 },
    error: { int8_convrot: { rel_mse: 0 }, nvfp4: { rel_mse: error } },
    time_ms: { bf16: 30, int8_convrot: 20, nvfp4: 20 - timeSaved }, calls_per_step: 1 }
}
function small(layers) { return { schema: 'mqo/1', kind: 'report', model: { name: 'test' }, non_quantizable_bytes: 0, baseline_step_ms: 1000, layers } }
const flux = JSON.parse(fs.readFileSync(path.join(root, 'runs/flux2-klein-9b-mix/report.json'), 'utf8'))

const cases = []
function add(name, reportKey, report, s) {
  cases.push({ name, reportKey, report: reportKey ? null : report, settings: Object.assign({ mode: 'error_budget', budget: 0.16, targetGb: 0.000045, speedWeight: 0.25, int8Threshold: 0.0018, pins: {} }, s) })
}
const gen = generated()
for (const mode of ['error_budget', 'vram_target']) for (const w of [0, 0.25, 0.253456, 1, 4, -1]) {
  add(`generated ${mode} w=${w}`, 'generated', null, { mode, speedWeight: w })
}
for (const t of [0.00004, 0.00005, 0.000062, 0.00009, 0.0000001]) add(`generated vram ${t}`, 'generated', null, { mode: 'vram_target', targetGb: t })
for (const b of [0.0001, 0.05, 0.3, 1, 10]) add(`generated budget ${b}`, 'generated', null, { mode: 'error_budget', budget: b })
add('generated threshold high', 'generated', null, { int8Threshold: 0.0002, budget: 0.5 })
add('generated pins budget', 'generated', null, { budget: 10, speedWeight: 1, pins: { l0: 'bf16', l3: 'int8_convrot', l7: 'nvfp4', nope: 'nvfp4' } })
add('generated pins vram reachable', 'generated', null, { mode: 'vram_target', targetGb: 0.000075, pins: { l0: 'bf16', l1: 'int8_convrot', l2: 'nvfp4' } })
add('generated pins vram unreachable', 'generated', null, { mode: 'vram_target', targetGb: 0.00005, pins: Object.fromEntries(Array.from({ length: 30 }, (_, i) => ['l' + i, 'bf16'])) })
add('generated pins vram below minimum', 'generated', null, { mode: 'vram_target', targetGb: 0.000001, pins: { l0: 'bf16' } })
// timing variants
let r = generated(); delete r.layers[0].time_ms.nvfp4; add('generated missing nvfp4 time one layer', null, r, {})
r = generated(); r.layers.forEach((l) => { l.time_ms.nvfp4 = null }); add('generated no nvfp4 time', null, r, { mode: 'vram_target', targetGb: 0.00005 })
r = generated(); r.layers.forEach((l) => { delete l.time_ms }); add('generated no time at all', null, r, { speedWeight: 0.5 })
r = generated(); r.baseline_step_ms = null; r.baseline_offloaded_bytes = 5000; add('generated no baseline', null, r, {})
r = generated(); r.baseline_offloaded_bytes = 400000; add('generated offload warning', null, r, {})
r = generated(); r.baseline_offloaded_bytes = 100000; add('generated offload below boundary', null, r, {})
r = generated(); r.baseline_step_ms = 0.01; add('generated nonpositive step', null, r, {})
r = generated(); r.layers.forEach((l) => { l.time_ms = { bf16: 4, int8_convrot: 2, nvfp4: 2 } }); add('generated equal time', null, r, { mode: 'vram_target', targetGb: 0.00005 })
r = generated(); r.layers[3].bytes = {}; r.layers[4].error = {}; r.layers[5].allowed = ['bf16', 'nvfp4', 'junk', 'nvfp4']; delete r.layers[6].calls_per_step; r.layers[7].block = ''; add('generated missing data and odd fields', null, r, { budget: 0.4 })
r = generated(); r.layers[0].allowed = ['nvfp4']; r.layers[1].allowed = ['bf16']; r.layers[2].allowed = ['bf16', 'int8_convrot']; r.layers[3].allowed = ['int8_convrot', 'nvfp4']; add('generated allowed variants', null, r, { budget: 0.4, pins: { l1: 'int8_convrot', l2: 'int8_convrot' } })
r = generated(); r.non_quantizable_bytes = undefined; add('generated no non_quantizable', null, r, { mode: 'vram_target', targetGb: 0.00005 })
// small reports from the dashboard tests
add('small negative costs 1', null, small([layer('A', 1000, .01, 10), layer('B', 10, .01, 10), layer('F', 10, .5, -10)]), { mode: 'vram_target', speedWeight: .5, targetGb: 320 / 1e9 })
for (const w of [0.25, 0]) add('small negative costs 2 w=' + w, null, small([layer('A', 10, .001, -.001), layer('B', 1000, .1, -10)]), { mode: 'vram_target', speedWeight: w, targetGb: 210 / 1e9 })
{
  const a = layer('A', 100, .01, 5), b = layer('B', 100, .01, 5), c = layer('C', 100, .01, 5)
  a.allowed = ['bf16', 'nvfp4']; a.time_ms.bf16 = 10; a.time_ms.int8_convrot = 30; a.time_ms.nvfp4 = 15
  c.allowed = ['bf16', 'int8_convrot']
  for (const w of [.25, 4]) add('small mixed lists w=' + w, null, small([a, b, c]), { budget: 1, speedWeight: w, pins: { C: 'bf16' } })
}
{
  const a = layer('A', 10, .01, -1), b = layer('B', 10, .01, -1), c = layer('C', 10, .01, 1)
  const rep = small([a, b, c])
  const boundary = rep.layers.reduce((s, l) => s + l.bytes.bf16, 0) * 0.01
  add('small slower pins', null, rep, { pins: { A: 'bf16', B: 'nvfp4', C: 'nvfp4' } })
  for (const [i, bytes] of [boundary - 0.001, boundary, boundary + 0.001].entries()) { const rr = clone(rep); rr.baseline_offloaded_bytes = bytes; add('small offload boundary ' + i, null, rr, { pins: { A: 'bf16', B: 'nvfp4', C: 'nvfp4' } }) }
  add('small slower unpinned', null, rep, { pins: { A: 'bf16', B: 'bf16', C: 'nvfp4' } })
}
add('small single', null, small([layer('only', 10, .01, 0)]), {})
add('small budget below min', null, small([layer('A', 100, .01, 5)]), { budget: 0.0001, int8Threshold: 0.0018 })
{
  const rep = small([layer('A', 100, .5, 5), layer('B', 100, .2, 5)]); rep.layers[0].error.int8_convrot.rel_mse = 0.3; rep.layers[1].error.int8_convrot.rel_mse = 0.1
  add('small budget below min with int8 error', null, rep, { budget: 0.05, int8Threshold: 1 })
  add('small threshold bf16 start', null, rep, { budget: 5, int8Threshold: 0.2 })
}
// flux report
for (const [mode, value, w] of [['vram_target', 7, 0], ['vram_target', 7, .25], ['vram_target', 7.5, .25], ['vram_target', 8, .25], ['error_budget', .26, 0], ['error_budget', .26, .25], ['error_budget', .1, .25]]) {
  add(`flux ${mode} ${value} w=${w}`, 'flux', null, mode === 'vram_target' ? { mode, targetGb: value, speedWeight: w } : { mode, budget: value, speedWeight: w })
}
add('flux vram 1 GB unreachable', 'flux', null, { mode: 'vram_target', targetGb: 1, speedWeight: 0.25 })
add('flux vram 6.5 pins', 'flux', null, { mode: 'vram_target', targetGb: 6.5, speedWeight: 0.25, pins: { [flux.layers[0].name]: 'bf16', [flux.layers[5].name]: 'int8_convrot', [flux.layers[9].name]: 'nvfp4' } })
add('flux vram 7 pins unreachable', 'flux', null, { mode: 'vram_target', targetGb: 7, speedWeight: 0, pins: Object.fromEntries(flux.layers.slice(0, 40).map((l) => [l.name, 'bf16'])) })
add('flux budget 0.02', 'flux', null, { mode: 'error_budget', budget: 0.02, speedWeight: 0.25 })
add('flux budget 0.5 threshold', 'flux', null, { mode: 'error_budget', budget: 0.5, speedWeight: 0.25, int8Threshold: 0.0005 })

function run(c) {
  const report = clone(c.reportKey === 'flux' ? flux : c.reportKey === 'generated' ? gen : c.report)
  const out = { name: c.name }
  const n = normalizeReport(report)
  out.normalize = { error: n.error, warnings: n.warnings }
  if (n.error) return out
  const s = c.settings
  state.report = report; state.reportSha256 = 'a'.repeat(64); state.isExample = false
  state.mode = s.mode; state.budget = s.budget; state.vramTargetGb = s.targetGb; state.speedWeight = s.speedWeight
  state.int8Threshold = s.int8Threshold; state.overrides = clone(s.pins); state.assignments = {}
  computeAssignments()
  out.assignments = clone(state.assignments)
  out.notes = [state.mode === 'error_budget' ? state.budgetNote : state.vramClosestNote, state.speedNote].filter(Boolean)
  out.effectiveSpeedWeight = state.effectiveSpeedWeight
  const est = computeEstimates()
  out.estimate = { bytes: est.mixBytes, bf16Bytes: est.bf16Bytes, stepMs: est.stepMs, sumRelMse: est.sumRelMse, counts: est.counts, slowerLayers: est.slowerLayers }
  document.getElementById('recipe-output-name').value = 'my_mix.safetensors'
  updateSummaryAndRecipe()
  out.recipe = JSON.parse(elements['recipe-json-textarea'].value)
  return out
}
const expected = cases.map(run)
// invalid reports
const bad = [
  null, 5, {}, { schema: 'mqo/2', kind: 'report', layers: [] }, { schema: 'mqo/1', kind: 'report', layers: [] },
  { schema: 'mqo/1', kind: 'report', layers: [{}] },
  { schema: 'mqo/1', kind: 'report', layers: [{ name: 'a', allowed: ['bf16'] }, { name: 'a', allowed: ['bf16'] }] },
  { schema: 'mqo/1', kind: 'report', layers: [{ name: 'a' }] },
  { schema: 'mqo/1', kind: 'report', layers: [{ name: 'a', allowed: ['fp8'] }] },
  { schema: 'mqo/1', kind: 'recipe', layers: [{ name: 'a', allowed: ['bf16'] }] }
].map((rep) => ({ report: rep, error: normalizeReport(clone(rep)).error }))
fs.writeFileSync(path.join(outDir, 'dashboard-golden.json'), JSON.stringify({ cases: cases.map((c) => ({ name: c.name, reportKey: c.reportKey, report: c.report, settings: c.settings })), expected, bad }, null, 1))
fs.writeFileSync(path.join(outDir, 'generated-report.json'), JSON.stringify(gen, null, 1))
console.log('cases', cases.length, 'notes', expected.filter((e) => e.notes && e.notes.length).length)
