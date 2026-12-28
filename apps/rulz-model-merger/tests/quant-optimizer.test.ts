import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { QuantFormat, QuantOptimizerSettings, QuantReport } from '@shared/quant'
import {
  computeAssignments,
  computeEstimates,
  DEFAULT_OPTIMIZER_SETTINGS,
  makeRecipe,
  loadableFormats,
  normalizeReport,
  reportWarnings
} from '@shared/quantOptimizer'

// Goldens made by tests/fixtures/quant generators: dashboard-golden.json by running the mqo dashboard's own script
// (every case: assignments, notes, effective speed weight, estimates, recipe, warnings), optimize-py-golden.json by
// mqo/optimize.py make_recipe (vram_target, no pins).
const fixture = <T>(name: string): T => JSON.parse(readFileSync(join(__dirname, 'fixtures', 'quant', name), 'utf8')) as T

interface Case {
  name: string
  reportKey: 'flux' | 'generated' | null
  report: unknown
  settings: QuantOptimizerSettings
}
interface Expected {
  name: string
  normalize: { error: string | null; warnings: string[] }
  assignments: Record<string, QuantFormat>
  notes: string[]
  effectiveSpeedWeight: number
  estimate: {
    bytes: number
    bf16Bytes: number
    stepMs: number | null
    sumRelMse: number
    counts: Record<QuantFormat, number>
    slowerLayers: number
  }
  recipe: Record<string, unknown>
}
const golden = fixture<{ cases: Case[]; expected: Expected[]; bad: { report: unknown; error: string }[] }>('dashboard-golden.json')
const flux = fixture<unknown>('flux2-klein-9b-report.json')
const generated = fixture<unknown>('generated-report.json')
const reportFor = (c: Case): unknown => (c.reportKey === 'flux' ? flux : c.reportKey === 'generated' ? generated : c.report)

describe('quantOptimizer: parity with the dashboard script', () => {
  it('has the cases', () => {
    expect(golden.cases.length).toBeGreaterThan(50)
    expect(golden.expected.length).toBe(golden.cases.length)
  })

  golden.cases.forEach((c, i) => {
    it(c.name, () => {
      const exp = golden.expected[i]
      const report = normalizeReport(reportFor(c))
      expect(reportWarnings(report)).toEqual(exp.normalize.warnings)
      const a = computeAssignments(report, c.settings)
      expect(a.assignments).toEqual(exp.assignments)
      expect(a.notes).toEqual(exp.notes)
      expect(a.effectiveSpeedWeight).toBe(exp.effectiveSpeedWeight)
      const est = computeEstimates(report, a.assignments)
      expect(est.bytes).toBe(exp.estimate.bytes)
      expect(est.bf16Bytes).toBe(exp.estimate.bf16Bytes)
      expect(est.stepMs).toBe(exp.estimate.stepMs)
      expect(est.sumRelMse).toBe(exp.estimate.sumRelMse)
      expect(est.counts.bf16).toBe(exp.estimate.counts.bf16)
      expect(est.counts.int8_convrot).toBe(exp.estimate.counts.int8_convrot)
      expect(est.counts.nvfp4).toBe(exp.estimate.counts.nvfp4)
      expect(est.slowerLayers).toBe(exp.estimate.slowerLayers)
      const recipe = makeRecipe(report, 'a'.repeat(64), c.settings, a, 'my_mix')
      expect(recipe).toEqual(exp.recipe)
      // key order of the written file matches too
      expect(Object.keys(recipe)).toEqual(Object.keys(exp.recipe))
    })
  })

  it('covers every note kind', () => {
    const all = golden.expected.flatMap((e) => e.notes)
    expect(all.some((n) => n.startsWith('Budget '))).toBe(true)
    expect(all.some((n) => n.includes('is not reached with the current pins'))).toBe(true)
    expect(all.some((n) => n.includes('is below minimum achievable size'))).toBe(true)
    expect(all.some((n) => n.startsWith('Speed was ignored'))).toBe(true)
  })

  it('refuses unusable reports with the dashboard messages', () => {
    for (const b of golden.bad) expect(() => normalizeReport(b.report)).toThrow(b.error)
  })
})

describe('quantOptimizer: normalizeReport', () => {
  it('keeps unknown fields, fills defaults and does not change its input', () => {
    const raw = {
      schema: 'mqo/1',
      kind: 'report',
      extra: 7,
      layers: [{ name: 'a', allowed: ['nvfp4', 'x', 'nvfp4'], keep: 'me' }]
    }
    const before = JSON.stringify(raw)
    const r = normalizeReport(raw)
    expect(JSON.stringify(raw)).toBe(before)
    expect(r.extra).toBe(7)
    const l = r.layers[0] as unknown as Record<string, unknown>
    expect(l.keep).toBe('me')
    expect(l).toMatchObject({ allowed: ['nvfp4'], block: 'other', kind: 'other', params: 0, calls_per_step: 1, shape: null, bytes: {}, error: {} })
  })
})

describe('quantOptimizer: layers ComfyUI recognises a model by', () => {
  const all = ['bf16', 'int8_convrot', 'nvfp4'] as const
  const TO_K = 'input_blocks.4.1.transformer_blocks.0.attn2.to_k'

  it('never nvfp4 for them (it halves the stored width, and ComfyUI then cannot tell the model); int8 stays', () => {
    for (const n of ['label_emb.0.0', `model.diffusion_model.label_emb.0.0`, TO_K, 'input_blocks.1.1.transformer_blocks.0.attn2.to_k', 'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k', 'blocks.0.norm1.linear']) {
      expect(loadableFormats(n, [...all]), n).toEqual(['bf16', 'int8_convrot'])
    }
    for (const n of ['label_emb.0.2', 'input_blocks.4.1.transformer_blocks.1.attn2.to_k', 'input_blocks.4.1.transformer_blocks.0.attn2.to_v', 'transformer_blocks.0.norm1.linear', 'blocks.1.norm1.linear', 'double_blocks.0.img_mlp.0']) {
      expect(loadableFormats(n, [...all]), n).toEqual([...all])
    }
  })

  it('a mix of an SDXL report keeps them out of nvfp4, also when they are pinned to it and everything else goes there', () => {
    const layer = (name: string) => ({ name, allowed: [...all], params: 1e6, bytes: { bf16: 2e6, int8_convrot: 1e6, nvfp4: 5e5 }, error: { int8_convrot: { rel_mse: 1e-5 }, nvfp4: { rel_mse: 1e-4 } } })
    const report = normalizeReport({ schema: 'mqo/1', kind: 'report', layers: [layer('label_emb.0.0'), layer(TO_K), layer('middle_block.1.proj_in')] })
    const { assignments } = computeAssignments(report, { ...DEFAULT_OPTIMIZER_SETTINGS, budget: 1000, pins: { 'label_emb.0.0': 'nvfp4' } } as typeof DEFAULT_OPTIMIZER_SETTINGS)
    expect(assignments).toEqual({ 'label_emb.0.0': 'int8_convrot', [TO_K]: 'int8_convrot', 'middle_block.1.proj_in': 'nvfp4' })
  })
})

describe('quantOptimizer: parity with mqo/optimize.py (vram_target)', () => {
  const py = fixture<{ report: 'flux' | 'generated'; targetGb: number; speedWeight: number; recipe: Record<string, unknown> }[]>(
    'optimize-py-golden.json'
  )
  const reports = { flux: normalizeReport(flux), generated: normalizeReport(generated) }

  py.forEach((p) => {
    it(`${p.report} ${p.targetGb} GB w=${p.speedWeight}`, () => {
      const report = reports[p.report]
      const settings: QuantOptimizerSettings = { ...DEFAULT_OPTIMIZER_SETTINGS, mode: 'vram_target', targetGb: p.targetGb, speedWeight: p.speedWeight }
      const a = computeAssignments(report, settings)
      const recipe = makeRecipe(report, 'a'.repeat(64), settings, a, 'my_mix')
      // optimize.py lists every layer; the dashboard only the ones that are not bf16: compare the same layers.
      const pyLayers = p.recipe.layers as Record<string, string>
      expect(a.assignments).toEqual(pyLayers)
      const nonBf16 = Object.fromEntries(Object.entries(pyLayers).filter(([, f]) => f !== 'bf16'))
      expect(recipe.layers).toEqual(nonBf16)
      expect(recipe.params).toEqual(p.recipe.params)
      expect(recipe.estimate).toEqual(p.recipe.estimate)
      expect(recipe.model).toEqual(p.recipe.model)
      expect(recipe.output_name).toBe(p.recipe.output_name)
      expect(recipe.mode).toBe('vram_target')
      expect(recipe.default_format).toBe('bf16')
    })
  })
})

describe('quantOptimizer: defaults', () => {
  it('match the dashboard starting state', () => {
    expect(DEFAULT_OPTIMIZER_SETTINGS).toEqual({ mode: 'error_budget', budget: 0.45, targetGb: 0, speedWeight: 0.25, int8Threshold: 0.0018, pins: {} })
  })

  it('compute on a report without changing it', () => {
    const report: QuantReport = normalizeReport(flux)
    const before = JSON.stringify(report)
    computeAssignments(report, { ...DEFAULT_OPTIMIZER_SETTINGS, pins: { [report.layers[0].name]: 'bf16' } })
    expect(JSON.stringify(report)).toBe(before)
  })
})

// w6a8-golden.json (tools/quant-golden/gen_w6a8_golden.cjs): three-format reports, among them the shared vectors of the
// mix search (v1 to v5), run through the dashboard's script and, for vram_target without pins, mqo/optimize.py.
describe('quantOptimizer: w6a8', () => {
  interface W6a8Golden {
    reports: Record<string, unknown>
    cases: { name: string; reportKey: string; settings: QuantOptimizerSettings }[]
    expected: (Omit<Expected, 'normalize' | 'estimate'> & { estimate: Expected['estimate'] & { slowerW6a8Layers: number } })[]
    python: { name: string; reportKey: string; targetGb: number; speedWeight: number; recipe: Record<string, unknown> }[]
  }
  const w = fixture<W6a8Golden>('w6a8-golden.json')
  // The dashboard and optimize.py also write which score ranked the mix; the app's recipe leaves that out.
  const appParams = (params: unknown): Record<string, unknown> => {
    const { metric: _metric, allow_synthetic_nvfp4: _allow, ...rest } = params as Record<string, unknown>
    return rest
  }
  // The app adds its own sentence about held layers (the dashboard shows that beside its controls).
  const dashboardNotes = (notes: string[]): string[] => notes.filter((n) => !n.includes('not considered for'))

  w.cases.forEach((c, i) => {
    it(`dashboard: ${c.name}`, () => {
      const exp = w.expected[i]
      const report = normalizeReport(w.reports[c.reportKey])
      const a = computeAssignments(report, c.settings)
      expect(a.assignments).toEqual(exp.assignments)
      expect(dashboardNotes(a.notes)).toEqual(exp.notes)
      expect(a.effectiveSpeedWeight).toBe(exp.effectiveSpeedWeight)
      const est = computeEstimates(report, a.assignments)
      expect({ ...est.counts, w6a8: est.counts.w6a8 ?? 0 }).toEqual(Object.assign({ w6a8: 0 }, exp.estimate.counts))
      expect([est.bytes, est.bf16Bytes, est.stepMs, est.sumRelMse, est.slowerLayers, est.slowerW6a8Layers ?? 0]).toEqual([
        exp.estimate.bytes,
        exp.estimate.bf16Bytes,
        exp.estimate.stepMs,
        exp.estimate.sumRelMse,
        exp.estimate.slowerLayers,
        exp.estimate.slowerW6a8Layers
      ])
      const recipe = makeRecipe(report, 'a'.repeat(64), c.settings, a, 'my_mix')
      expect(recipe).toEqual({ ...exp.recipe, params: appParams(exp.recipe.params) })
    })
  })

  w.python.forEach((p) => {
    it(`optimize.py: ${p.name}`, () => {
      const report = normalizeReport(w.reports[p.reportKey])
      const settings: QuantOptimizerSettings = { ...DEFAULT_OPTIMIZER_SETTINGS, mode: 'vram_target', targetGb: p.targetGb, speedWeight: p.speedWeight }
      const a = computeAssignments(report, settings)
      expect(a.assignments).toEqual(p.recipe.layers)
      const recipe = makeRecipe(report, 'a'.repeat(64), settings, a, 'my_mix')
      expect(recipe.params).toEqual(appParams(p.recipe.params))
      expect(recipe.estimate).toEqual(p.recipe.estimate)
    })
  })

  const byName = (name: string): Record<string, QuantFormat> => w.expected[w.cases.findIndex((c) => c.name === name)].assignments

  it('the shared vectors give the mixes worked out by hand', () => {
    expect(byName('v1 2400')).toEqual({ A: 'w6a8', B: 'nvfp4', C: 'int8_convrot' })
    // The guard: a mix with w6a8 that is worse than nvfp4 alone is not used.
    expect(byName('v2 1900')).toEqual({ A: 'nvfp4', B: 'int8_convrot' })
    expect(byName('v3 3300')).toEqual({ A: 'int8_convrot', B: 'nvfp4', C: 'nvfp4', D: 'int8_convrot' })
    expect(byName('v4 2700')).toEqual({ T: 'nvfp4', B: 'w6a8', C: 'nvfp4' })
    expect(byName('v5 budget 8')).toEqual({ A: 'w6a8', B: 'nvfp4', C: 'int8_convrot' })
  })

  it('never w6a8 or nvfp4 on a width layer; a list with nothing else is kept', () => {
    const name = 'blocks.0.norm1.linear'
    expect(loadableFormats(name, ['bf16', 'int8_convrot', 'w6a8', 'nvfp4'])).toEqual(['bf16', 'int8_convrot'])
    expect(loadableFormats(name, ['w6a8', 'nvfp4'])).toEqual(['w6a8', 'nvfp4'])
    expect(loadableFormats('blocks.1.attn', ['bf16', 'w6a8'])).toEqual(['bf16', 'w6a8'])
  })

  const lay = (name: string, over: Record<string, unknown> = {}) => ({
    name,
    allowed: ['bf16', 'int8_convrot', 'w6a8', 'nvfp4'],
    bytes: { bf16: 2000, int8_convrot: 1000, w6a8: 800, nvfp4: 600 },
    error: { int8_convrot: { rel_mse: 0 }, w6a8: { rel_mse: 0.001 }, nvfp4: { rel_mse: 0.002 } },
    ...over
  })
  const notesOf = (layers: unknown[], mode: 'error_budget' | 'vram_target'): string =>
    computeAssignments(normalizeReport({ schema: 'mqo/1', kind: 'report', layers }), { ...DEFAULT_OPTIMIZER_SETTINGS, mode, targetGb: 1e-9, budget: 100 }).notes.join(' ')

  it('the notes name w6a8 only for a report that has it', () => {
    for (const mode of ['error_budget', 'vram_target'] as const) {
      expect(notesOf([lay('a', { error_source: 'synthetic' })], mode)).toContain('1 layer was not considered for w6a8 or nvfp4')
      const old = notesOf([lay('a', { error_source: 'synthetic', allowed: ['bf16', 'int8_convrot', 'nvfp4'] })], mode)
      expect(old).toContain('not considered for nvfp4')
      expect(old).not.toContain('w6a8')
    }
  })

  it('a w6a8 without a measured size or error is never chosen, but can be pinned', () => {
    const report = normalizeReport({
      schema: 'mqo/1',
      kind: 'report',
      layers: [lay('a', { bytes: { bf16: 2000, int8_convrot: 1000, nvfp4: 600 } }), lay('b', { error: { int8_convrot: { rel_mse: 0 }, nvfp4: { rel_mse: 0.002 } } })]
    })
    const settings: QuantOptimizerSettings = { ...DEFAULT_OPTIMIZER_SETTINGS, budget: 100 }
    expect(computeAssignments(report, settings).assignments).toEqual({ a: 'nvfp4', b: 'nvfp4' })
    expect(computeAssignments(report, { ...settings, pins: { b: 'w6a8' } }).assignments.b).toBe('w6a8')
  })
})
