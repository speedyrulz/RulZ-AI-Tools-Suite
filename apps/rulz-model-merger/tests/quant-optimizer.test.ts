import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { QuantFormat, QuantOptimizerSettings, QuantReport } from '@shared/quant'
import {
  computeAssignments,
  computeEstimates,
  DEFAULT_OPTIMIZER_SETTINGS,
  makeRecipe,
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
