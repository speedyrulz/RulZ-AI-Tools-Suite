import { describe, expect, it } from 'vitest'
import { gridMetrics, gridWindow, rowWindow, scrollIntoView, visibleColumns } from '@renderer/virtual'

describe('rowWindow', () => {
  it('draws only what is in view, plus a margin', () => {
    const w = rowWindow(4000, 800, 40, 20_000, 5)
    expect(w).toEqual({ start: 95, end: 125 })
  })
  it('stays inside the list', () => {
    expect(rowWindow(0, 800, 40, 10)).toEqual({ start: 0, end: 10 })
    expect(rowWindow(1_000_000, 800, 40, 20_000).end).toBe(20_000)
    expect(rowWindow(0, 800, 40, 0)).toEqual({ start: 0, end: 0 })
  })
  it('20,000 rows draw a few dozen', () => {
    const w = rowWindow(400_000, 900, 40, 20_000)
    expect(w.end - w.start).toBeLessThan(60)
  })
})

describe('grid', () => {
  it('fits as many columns as there is room for', () => {
    const m = gridMetrics(1000, 168, 240, 8, 100)
    expect(m.cols).toBe(5)
    expect(m.rows).toBe(20)
    expect(m.total).toBe(20 * 248)
    expect(gridMetrics(10, 168, 240, 8, 3).cols).toBe(1)
  })
  it('windows by whole rows', () => {
    const m = gridMetrics(1000, 168, 240, 8, 10_000)
    const w = gridWindow(24_800, 700, m, 10_000, 1)
    expect(w.start % m.cols).toBe(0)
    expect(w.start).toBe((100 - 1) * m.cols)
    expect(w.end - w.start).toBeLessThan(60)
  })
})

describe('scrollIntoView', () => {
  it('does nothing when the item is in view', () => {
    expect(scrollIntoView(100, 400, 200, 40)).toBe(100)
  })
  it('scrolls up or down the least that shows it', () => {
    expect(scrollIntoView(100, 400, 40, 40)).toBe(40)
    expect(scrollIntoView(100, 400, 600, 40)).toBe(240)
  })
})

describe('visibleColumns', () => {
  it('drops columns when the list is narrow, Name stays', () => {
    expect(visibleColumns(1000, false)).toEqual(['name', 'modified', 'type', 'size'])
    expect(visibleColumns(560, false)).toEqual(['name', 'modified', 'size'])
    expect(visibleColumns(200, false)).toEqual(['name'])
  })
  it('a search adds the Folder column', () => {
    expect(visibleColumns(1000, true)).toContain('folder')
    expect(visibleColumns(1000, false)).not.toContain('folder')
  })
})
