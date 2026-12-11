import type { TestRun } from '@shared/types'
import { describe, expect, it } from 'vitest'
import { sampleSettings, FAKE_RECIPES } from '@renderer/dev/fakeStudio'
import {
  GRID_CELL_MAX,
  GRID_METRICS,
  GRID_SIDE_MAX,
  cellX,
  cellY,
  ellipsize,
  gridHeader,
  layoutGrid,
  wrapLabel
} from '@renderer/lib/grid'

const measure = (s: string): number => s.length * 10

describe('grid layout', () => {
  it('keeps a small grid at the native cell size', () => {
    const l = layoutGrid({ cols: 3, rows: 2, cellW: 256, cellH: 256, detailLines: 2 })
    expect(l.cellW).toBe(256)
    expect(l.cellH).toBe(256)
    expect(l.scale).toBe(1)
    expect(l.width).toBe(GRID_METRICS.pad * 2 + GRID_METRICS.rowLabelW + 3 * 256 + 2 * GRID_METRICS.gap)
    expect(l.height).toBe(l.originY + 2 * 256 + GRID_METRICS.gap + GRID_METRICS.pad)
  })

  it('scales cells so the longest side is at most 512', () => {
    const l = layoutGrid({ cols: 4, rows: 4, cellW: 1024, cellH: 1536, detailLines: 3 })
    expect(Math.max(l.cellW, l.cellH)).toBe(GRID_CELL_MAX)
    expect(l.cellW).toBeLessThan(l.cellH)
    // The picture keeps its shape (within a pixel of rounding).
    expect(Math.abs(l.cellW / l.cellH - 1024 / 1536)).toBeLessThan(0.01)
  })

  it('places cells left to right and top to bottom with the gap between them', () => {
    const l = layoutGrid({ cols: 3, rows: 3, cellW: 100, cellH: 80, detailLines: 1 })
    expect(cellX(l, 0)).toBe(l.originX)
    expect(cellX(l, 2) - cellX(l, 1)).toBe(l.cellW + l.gap)
    expect(cellY(l, 1) - cellY(l, 0)).toBe(l.cellH + l.gap)
    expect(l.originX).toBe(GRID_METRICS.pad + GRID_METRICS.rowLabelW)
    expect(l.originY).toBe(l.headerH + l.colLabelH)
  })

  it('shrinks the cells further so a wide picture stays within 16384 px', () => {
    const l = layoutGrid({ cols: 400, rows: 1, cellW: 512, cellH: 512, detailLines: 2 })
    expect(l.width).toBeLessThanOrEqual(GRID_SIDE_MAX)
    expect(l.cellW).toBeLessThan(512)
    expect(l.cellW).toBeGreaterThanOrEqual(4)
    expect(l.scale).toBeLessThan(1)
  })

  it('does the same for a tall picture', () => {
    const l = layoutGrid({ cols: 1, rows: 400, cellW: 512, cellH: 512, detailLines: 4 })
    expect(l.height).toBeLessThanOrEqual(GRID_SIDE_MAX)
    expect(l.cellH).toBeLessThan(512)
  })

  it('stays within the limit for the biggest test (400 cells in a row or a square)', () => {
    for (const [cols, rows] of [
      [20, 20],
      [400, 1],
      [1, 400],
      [50, 8]
    ]) {
      const l = layoutGrid({ cols, rows, cellW: 1024, cellH: 1024, detailLines: 3 })
      expect(l.width).toBeLessThanOrEqual(GRID_SIDE_MAX)
      expect(l.height).toBeLessThanOrEqual(GRID_SIDE_MAX)
    }
  })
})

describe('label wrapping', () => {
  it('wraps words onto lines that fit', () => {
    expect(wrapLabel('aaa bbb ccc ddd', 70, 3, measure)).toEqual(['aaa bbb', 'ccc ddd'])
  })

  it('breaks a word that is longer than the line', () => {
    expect(wrapLabel('abcdefghij', 40, 5, measure)).toEqual(['abcd', 'efgh', 'ij'])
  })

  it('stops at three lines with an ellipsis on the last one', () => {
    const lines = wrapLabel('one two three four five six seven eight nine', 60, 3, measure)
    expect(lines).toHaveLength(3)
    expect(lines[2].endsWith('…')).toBe(true)
    for (const l of lines) expect(measure(l)).toBeLessThanOrEqual(60)
  })

  it('has no lines for an empty label and no ellipsis when everything fits', () => {
    expect(wrapLabel('', 100, 3, measure)).toEqual([])
    expect(wrapLabel('short label', 200, 3, measure)).toEqual(['short label'])
  })

  it('ellipsize cuts until the dots fit', () => {
    expect(ellipsize('abcdefghij', 55, measure)).toBe('abcd…')
  })
})

describe('grid header', () => {
  const recipe = FAKE_RECIPES[0]
  const base = sampleSettings(recipe, 42, 'a lighthouse', [
    { file: 'krea2/example_style.safetensors', strength: 0.8, triggers: [] },
    { file: 'krea2/other.safetensors', strength: 1, triggers: [] }
  ])
  const run = (patch: Partial<TestRun['spec']> = {}): TestRun => ({
    id: 't1',
    createdAt: 0,
    spec: { name: 'My test', base, x: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] }, seeds: [1, 2], gpu: 'both', ...patch },
    cols: ['0', '1'],
    rows: ['seed 1', 'seed 2'],
    cells: []
  })

  it('names the test, the recipe, the LoRAs with their strengths and the seeds', () => {
    const h = gridHeader(run({ x: { kind: 'steps', values: [4, 8] } }), 'Krea 2 Turbo')
    expect(h.title).toBe('My test')
    expect(h.lines).toEqual(['Krea 2 Turbo (int8)', 'LoRAs: example_style at 0.8, other at 1', 'Seeds: 1, 2'])
  })

  it('does not name a base file or strength that an axis changes', () => {
    expect(gridHeader(run(), 'K').lines[1]).toBe('LoRAs: example_style at strength per columns, other at 1')
    const files = run({ x: { kind: 'loraFile', loraIndex: 1, files: ['a', 'b'] }, y: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] } })
    expect(gridHeader(files, 'K').lines[1]).toBe('LoRAs: example_style at strength per rows, file per columns at 1')
  })

  it('leaves out the LoRA line without LoRAs, and the seed line when a seed is on an axis', () => {
    const none = { ...base, loras: [] }
    expect(gridHeader(run({ base: none }), 'Krea 2 Turbo').lines).toEqual(['Krea 2 Turbo (int8)', 'Seeds: 1, 2'])
    expect(gridHeader(run({ x: { kind: 'seed', values: [1, 2] } }), 'Krea 2 Turbo').lines.some((l) => l.startsWith('Seeds'))).toBe(false)
  })
})
