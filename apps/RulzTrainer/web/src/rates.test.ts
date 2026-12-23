import { describe, expect, it } from 'vitest'
import { rateSpecs } from './chartsModel'
import { sciLabel, sciTip } from './chartOptions'
import { poolRates, workingRate } from './statusModel'
import type { RunStatusData } from './runTypes'

const two: RunStatusData = { lr_pools: { labels: ['layers 0-88%', 'layers 88-100%'], shares: [0.875, 0.125], rows: [[20, 1e-4, 1e-4], [40, 2.3e-4, 1.1e-4]] } }

describe('the separate learning rates', () => {
  it('the tile names both (the classic says the same)', () => {
    expect(poolRates(two)).toBe('layers 0-88% 2.3e-04 \u00b7 88-100% 1.1e-04')
    expect(workingRate(two, 'an older reading')).toBe(poolRates(two))
    expect(poolRates({ lr_pools: { labels: ['attn', 'mlp', 'text'], rows: [[20, 1e-4, 3e-4, 2e-4]] } })).toBe('3 rates, 1.0e-04 to 3.0e-04')
  })
  it('one rate, none, or a broken row says nothing', () => {
    expect(poolRates({ lr_pools: { labels: ['all layers'], rows: [[20, 1e-4]] } })).toBe('')
    expect(poolRates({ lr_pools: null })).toBe('')
    expect(poolRates({ lr_pools: { labels: ['a', 'b'], rows: [] } })).toBe('')
    expect(poolRates({ lr_pools: { labels: ['a', 'b'], rows: [[20, 1e-4]] } })).toBe('')
  })
  it('the chart has a line per rate, in their order, from two readings on', () => {
    const s = rateSpecs(two)
    expect(s.map((x) => x.name)).toEqual(['layers 0-88%', 'layers 88-100%'])
    expect(s[1].data).toEqual([[20, 1e-4], [40, 1.1e-4]])
    expect(new Set(s.map((x) => `${x.tone} ${x.dash}`)).size).toBe(2)
    expect(rateSpecs({ lr_pools: { labels: ['a'], rows: [[20, 1e-4]] } })).toEqual([])
    expect(rateSpecs({})).toEqual([])
    const eight = Array.from({ length: 8 }, (_, i) => `g${i}`)
    const e = rateSpecs({ lr_pools: { labels: eight, rows: [20, 40].map((x) => [x, ...eight.map(() => 1e-4)]) } })
    expect(new Set(e.map((x) => `${x.tone} ${x.dash}`)).size).toBe(8)
  })
  it('the hover text names the step and writes the rates as the axis does', () => {
    expect(sciTip([{ value: [1180, 2.93e-4], seriesName: 'layers <0-88%', marker: '*' }, { value: [1180, 7.483e-5], seriesName: 'b', marker: '*' }]))
      .toBe('step 1,180<br>*layers &#60;0-88% <b>2.93e-4</b><br>*b <b>7.48e-5</b>')
    expect(sciTip([])).toBe('')
  })
  it('the axis writes small numbers short', () => {
    expect([1e-4, 1.5e-4, 1.05e-4, 2.5e-5, 0].map(sciLabel)).toEqual(['1e-4', '1.5e-4', '1.05e-4', '2.5e-5', '0'])
  })
})
