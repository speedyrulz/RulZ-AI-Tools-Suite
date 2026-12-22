// Audit 2026-12-22, Compare models and Extract a LoRA: fixed tables stored in fp8, the expected rounding of floats, and the
// preview of the per-block ratios.
import { spawnSync } from 'node:child_process'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { DiffLayer } from '@shared/diffmap'
import { groupLayers, planRatios, ratioPreview, ROUNDING_MARGIN } from '../src/renderer/src/lib/diffmap'

// The real scripts on small tensors. Needs a Python with torch (RULZ_TEST_PYTHON, or `python`); skipped without one.
const PYTHON = process.env.RULZ_TEST_PYTHON || 'python'
const env = { ...process.env, PYTHONUTF8: '1', PYTHONDONTWRITEBYTECODE: '1' }
const hasTorch = spawnSync(PYTHON, ['-c', 'import torch; torch.float8_e4m3fn'], { env, windowsHide: true, timeout: 60_000 }).status === 0

describe.skipIf(!hasTorch)('diff_models.py and extract_lora.py', () => {
  interface Out {
    tables: Record<string, number[]>
    sameValues: number[]
    rounding: Record<string, number>
    changed: number
    sparse: number
    scaled: number
    twoScales: Record<string, [number, number]>
    nearScaleChanged: number
    scaleOne: [number, number]
  }
  let out: Out | null = null
  const run = (): Out => {
    if (out) return out
    const r = spawnSync(PYTHON, [join(__dirname, 'fixtures', 'diff_rounding.py')], { env, windowsHide: true, encoding: 'utf8', timeout: 100_000 })
    expect(r.status, r.stderr).toBe(0)
    return (out = JSON.parse(r.stdout) as Out)
  }

  it('compare fixed tables of any two types', () => {
    const { tables, sameValues } = run()
    expect(tables).toEqual({
      'float8_e4m3fn/float16': [1, 1],
      'bfloat16/float8_e4m3fn': [1, 1],
      'float8_e4m3fn/float32': [1, 1],
      'float8_e5m2/float8_e4m3fn': [1, 1],
      'float8_e4m3fn/float8_e4m3fn': [0, 0],
      'bfloat16/float16': [1, 1]
    })
    expect(sameValues).toEqual([0, 0])
  }, 120_000)

  it('expect the rounding a cast really makes, so a cast alone reads "Within rounding"', () => {
    const { rounding, changed, sparse, scaled } = run()
    for (const [pair, ratio] of Object.entries(rounding)) {
      expect(ratio, pair).toBeLessThan(ROUNDING_MARGIN)
      expect(ratio, pair).toBeGreaterThan(0.85)
    }
    expect(changed).toBeGreaterThan(10)
    expect(sparse).toBeGreaterThan(0.85)
    expect(sparse).toBeLessThan(ROUNDING_MARGIN)
    expect(scaled).toBeCloseTo(1, 9)
  }, 120_000)

  it('expect rounding between two scaled fp8 files whose scales differ, and none when they are equal', () => {
    const { twoScales, nearScaleChanged, scaleOne } = run()
    expect(Object.keys(twoScales)).toHaveLength(24)
    for (const [pair, [d2, f2]] of Object.entries(twoScales)) {
      if (pair.endsWith(' 1.0000')) {
        expect([d2, f2], pair).toEqual([0, 0])
        continue
      }
      expect(d2 / f2, pair).toBeLessThan(ROUNDING_MARGIN)
      expect(d2 / f2, pair).toBeGreaterThan(0.7)
    }
    expect(nearScaleChanged).toBeGreaterThan(5)
    expect(scaleOne).toEqual([0, 0])
  }, 120_000)
})

describe('the preview of the per-block ratios', () => {
  const L = (n: string, d2: number): DiffLayer => ({ n, s: [2, 2], d2, a2: 100, b2: 100, ab: 99, f2: 0 })
  const inputs = ['blocks.0.', 'blocks.1.']

  it('names and scales by the blocks the button fills in, not by layers outside the node inputs', () => {
    const layers = [L('blocks.0.w', 1), L('blocks.1.w', 4), L('extra_embed.w', 64)]
    expect(planRatios(layers, inputs, 1).values).toEqual({ 'blocks.0.': 0.5, 'blocks.1.': 0 })
    expect(ratioPreview(groupLayers(layers, inputs), 1)).toBe(
      'The most changed block (blocks.1.) gets a share of A of 0.00, the least changed one 0.50. Blocks that do not differ keep A (1.00).'
    )
  })

  it('does not say that no block differs when only layers outside the inputs do', () => {
    const only = [L('blocks.0.w', 0), L('extra_embed.w', 64)]
    expect(ratioPreview(groupLayers(only, inputs), 1)).toBe('No block the node has an input for differs, so every block keeps model A (share of A 1).')
  })
})
