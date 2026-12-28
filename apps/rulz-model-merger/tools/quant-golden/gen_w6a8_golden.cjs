// Three-format goldens (bf16, int8_convrot, w6a8, nvfp4) for the Model Merger vitest parity tests, made by running the mqo
// dashboard's own script and mqo/optimize.py. The two-format goldens (gen_dashboard_golden.cjs) stay as they are.
// node tools/quant-golden/gen_w6a8_golden.cjs <mqo checkout> <outDir: tests/fixtures/quant>
// Writes w6a8-golden.json. Re-run it when the bundled mqo is synced to a commit whose optimizer changed.
const fs = require('node:fs')
const vm = require('node:vm')
const path = require('node:path')
const { execFileSync } = require('node:child_process')
const root = process.argv[2]
const outDir = process.argv[3]
if (!root || !outDir) throw new Error('usage: node gen_w6a8_golden.cjs <mqo checkout> <outDir>')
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

const ALL = ['bf16', 'int8_convrot', 'w6a8', 'nvfp4']
function generated() {
  return { schema: 'mqo/1', kind: 'report', model: { name: 'test', sha256: 'f'.repeat(64) }, non_quantizable_bytes: 100, baseline_step_ms: 1000,
    layers: Array.from({ length: 60 }, (_, i) => ({ name: 'l' + i, allowed: i % 11 === 5 ? ['bf16', 'int8_convrot', 'nvfp4'] : i % 13 === 6 ? ['bf16', 'int8_convrot', 'w6a8'] : ALL,
      bytes: { bf16: 2000 + i * 13, int8_convrot: 1000 + i * 7, w6a8: 780 + i * 5, nvfp4: 560 + i * 4 },
      error: { int8_convrot: { rel_mse: (i % 5) * 0.0001 }, w6a8: { rel_mse: 0.0002 + (i * 7 % 23) * 0.0002 }, nvfp4: { rel_mse: 0.001 + (i * 17 % 37) * 0.0003 } },
      time_ms: { bf16: 4, int8_convrot: 2, w6a8: 1.8 + (i % 3) * 0.2, nvfp4: 1 + (i % 7) * 0.3 }, calls_per_step: 1 + i % 3 })) }
}
/** A layer of the shared vectors: bytes int8 / w6a8 / nvfp4, int8 error 0, equal times. */
function layer(name, sizes, errors, over) {
  const allowed = ['bf16', 'int8_convrot']
  const bytes = { bf16: 2000, int8_convrot: sizes[0] }
  const error = { int8_convrot: { rel_mse: 0 } }
  const time_ms = { bf16: 30, int8_convrot: 20 }
  ;['w6a8', 'nvfp4'].forEach((f, i) => {
    if (sizes[i + 1] === null) return
    allowed.push(f); bytes[f] = sizes[i + 1]; time_ms[f] = 20
    if (errors[i] !== null) error[f] = { rel_mse: errors[i] }
  })
  return Object.assign({ name, block: 'b', kind: 'other', allowed, bytes, error, time_ms, calls_per_step: 1 }, over)
}
const small = (layers) => ({ schema: 'mqo/1', kind: 'report', model: { name: 'test' }, non_quantizable_bytes: 0, baseline_step_ms: 1000, layers })

const gen = generated()
const reports = { generated: gen }
reports.v1 = small([layer('A', [1000, 800, 600], [1, 8]), layer('B', [1000, 800, 600], [4, 6]), layer('C', [1000, null, 600], [null, 16])])
reports.v2 = small([layer('A', [1000, null, 900], [null, 10]), layer('B', [1000, 950, 900], [1, 30])])
reports.v3 = small([layer('A', [1000, 800, null], [2, null]), layer('B', [1000, null, 600], [null, 2]), layer('C', [1000, 800, 600], [null, 12]), layer('D', [1000, 800, 600], [0, 0], { error_source: 'synthetic' })])
const v4 = () => {
  const t = layer('T', [1000, null, 900], [null, 0]); t.time_ms = { bf16: 30, int8_convrot: 20, nvfp4: 4 }
  const b = layer('B', [1000, 800, 600], [1, 4])
  const c = layer('C', [2000, null, 1000], [null, 12])
  return small([t, b, c])
}
reports.v4 = v4()
reports.v4untimed = v4(); delete reports.v4untimed.layers[1].time_ms.w6a8
reports.width = small([layer('input_blocks.1.1.transformer_blocks.0.attn2.to_k', [1000, 800, 600], [.001, .002]), layer('blocks.0.attn', [1000, 800, 600], [.001, .002])])
reports.slower = generated(); reports.slower.layers.forEach((l, i) => { l.time_ms.w6a8 = 2.5; if (i % 2) l.time_ms.nvfp4 = 3 })
reports.nosize = generated(); delete reports.nosize.layers[0].bytes.w6a8; delete reports.nosize.layers[1].error.w6a8

const cases = []
function add(name, reportKey, s) {
  cases.push({ name, reportKey, settings: Object.assign({ mode: 'error_budget', budget: 0.16, targetGb: 0.000045, speedWeight: 0.25, int8Threshold: 0.0018, pins: {} }, s) })
}
for (const mode of ['error_budget', 'vram_target']) for (const w of [0, 0.25, 4]) add(`generated ${mode} w=${w}`, 'generated', { mode, speedWeight: w })
for (const t of [0.00004, 0.00005, 0.00006, 0.000066, 0.00007, 0.000075, 0.00009, 0.0000001]) add(`generated vram ${t}`, 'generated', { mode: 'vram_target', targetGb: t })
for (const b of [0.0001, 0.01, 0.05, 0.3, 10]) add(`generated budget ${b}`, 'generated', { budget: b })
add('generated pins budget', 'generated', { budget: 10, pins: { l0: 'bf16', l1: 'w6a8', l3: 'int8_convrot', l7: 'nvfp4' } })
add('generated pins vram', 'generated', { mode: 'vram_target', targetGb: 0.00006, pins: { l0: 'bf16', l1: 'w6a8', l2: 'nvfp4' } })
add('generated pins vram releasable', 'generated', { mode: 'vram_target', targetGb: 0.000047, pins: Object.fromEntries(Array.from({ length: 20 }, (_, i) => ['l' + i, 'int8_convrot'])) })
add('generated pins vram unreachable', 'generated', { mode: 'vram_target', targetGb: 0.000001, pins: { l0: 'bf16' } })
for (const b of [5, 8, 14]) add(`v5 budget ${b}`, 'v1', { budget: b, speedWeight: 0, int8Threshold: 100 })
for (const t of [2800, 2400, 2300]) add(`v1 ${t}`, 'v1', { mode: 'vram_target', targetGb: t / 1e9, speedWeight: 0 })
for (const t of [1900, 1950]) add(`v2 ${t}`, 'v2', { mode: 'vram_target', targetGb: t / 1e9, speedWeight: 0 })
for (const t of [3400, 3300, 1]) add(`v3 ${t}`, 'v3', { mode: 'vram_target', targetGb: t / 1e9, speedWeight: 0 })
for (const t of [2950, 2700]) add(`v4 ${t}`, 'v4', { mode: 'vram_target', targetGb: t / 1e9, speedWeight: 0.5 })
add('v4 untimed 2700', 'v4untimed', { mode: 'vram_target', targetGb: 2700 / 1e9, speedWeight: 0.5 })
add('width layers', 'width', { mode: 'vram_target', targetGb: 1e-9 })
add('slower than int8', 'slower', { mode: 'vram_target', targetGb: 0.000055, speedWeight: 0 })
add('missing w6a8 size and score', 'nosize', { mode: 'vram_target', targetGb: 0.00005 })

const expected = cases.map((c) => {
  const report = clone(reports[c.reportKey])
  const n = normalizeReport(report)
  if (n.error) throw new Error(c.name + ': ' + n.error)
  const s = c.settings
  state.report = report; state.reportSha256 = 'a'.repeat(64); state.isExample = false
  state.mode = s.mode; state.budget = s.budget; state.vramTargetGb = s.targetGb; state.speedWeight = s.speedWeight
  state.int8Threshold = s.int8Threshold; state.overrides = clone(s.pins); state.assignments = {}
  computeAssignments()
  const out = { name: c.name, assignments: clone(state.assignments) }
  out.notes = [state.mode === 'error_budget' ? state.budgetNote : state.vramClosestNote, state.speedNote].filter(Boolean)
  out.effectiveSpeedWeight = state.effectiveSpeedWeight
  const est = computeEstimates()
  out.estimate = { bytes: est.mixBytes, bf16Bytes: est.bf16Bytes, stepMs: est.stepMs, sumRelMse: est.sumRelMse, counts: est.counts, slowerLayers: est.slowerLayers, slowerW6a8Layers: est.slowerW6a8Layers }
  document.getElementById('recipe-output-name').value = 'my_mix.safetensors'
  updateSummaryAndRecipe()
  out.recipe = JSON.parse(elements['recipe-json-textarea'].value)
  return out
})

// The same vram_target cases without pins from mqo/optimize.py.
const py = `
import json, sys
sys.path.insert(0, sys.argv[1])
from mqo import optimize
d = json.load(sys.stdin)
json.dump([optimize.make_recipe(d["reports"][c["reportKey"]], target_bytes=c["settings"]["targetGb"] * 1e9, speed_weight=c["settings"]["speedWeight"], output_name="my_mix.safetensors", report_sha256="a" * 64) for c in d["cases"]], sys.stdout)
`
const plain = cases.filter((c) => c.settings.mode === 'vram_target' && Object.keys(c.settings.pins).length === 0)
const recipes = JSON.parse(execFileSync('python', ['-I', '-B', '-c', py, path.resolve(root)], { input: JSON.stringify({ reports, cases: plain }), maxBuffer: 1 << 26 }))
fs.writeFileSync(path.join(outDir, 'w6a8-golden.json'), JSON.stringify({ reports, cases, expected, python: plain.map((c, i) => ({ name: c.name, reportKey: c.reportKey, targetGb: c.settings.targetGb, speedWeight: c.settings.speedWeight, recipe: recipes[i] })) }, null, 1) + '\n')
console.log('cases', cases.length, 'python', plain.length)
