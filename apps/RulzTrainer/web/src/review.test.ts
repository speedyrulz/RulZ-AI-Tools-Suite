import { describe, expect, it } from 'vitest'
import { applyLogEvent, LOG_KEEP } from './logModel'
import { gradSpecs, gradSummary, lossSpecs, seriesEnd } from './chartsModel'
import type { RunStatusData } from './runTypes'

const st = (extra: Record<string, unknown>): RunStatusData => ({ step: 500, ...extra }) as unknown as RunStatusData

describe('applyLogEvent', () => {
  it('ignores another run\'s events', () => {
    expect(applyLogEvent(['a'], { id: 'history:b', reset: true, lines: ['x'] }, 'history:a')).toBeNull()
    expect(applyLogEvent(['a'], { reset: true, lines: ['x'] }, 'history:a')).toBeNull()
  })
  it('resets and appends this run\'s lines, keeping the last LOG_KEEP', () => {
    expect(applyLogEvent(['a'], { id: 'r', reset: true, lines: ['x', 'y'] }, 'r')).toEqual(['x', 'y'])
    expect(applyLogEvent(['a'], { id: 'r', append: ['b'] }, 'r')).toEqual(['a', 'b'])
    const many = Array.from({ length: LOG_KEEP + 5 }, (_, i) => String(i))
    expect(applyLogEvent([], { id: 'r', append: many }, 'r')!.length).toBe(LOG_KEEP)
  })
})

describe('series end (race_step only in time mode with clock_racers)', () => {
  const race = st({ step: 900, race_step: 300, clock_racers: { a: {} } })
  it('uses race_step in time mode', () => expect(seriesEnd(race, 'time')).toBe(300))
  it('uses step in step mode', () => expect(seriesEnd(race, 'step')).toBe(900))
  it('uses step without clock_racers or with a non-integer race_step', () => {
    expect(seriesEnd(st({ step: 900, race_step: 300 }), 'time')).toBe(900)
    expect(seriesEnd(st({ step: 900, race_step: 1.5, clock_racers: { a: {} } }), 'time')).toBe(900)
  })
  it('numbers the loss list by it', () => {
    const s = st({ step: 900, race_step: 300, clock_racers: { a: {} }, losses: [1, 2, 3] })
    expect(lossSpecs(s, 0.5, 'step')[0].data[2][0]).toBe(900)
    expect(gradSpecs({ ...s, grad_norms: [1, 2, 3] } as RunStatusData, 0.5, 'step')[0].data[2][0]).toBe(900)
  })
})

describe('gradSummary and the clip line', () => {
  it('counts values above the limit in the last 100 and the null entries', () => {
    const s = st({ grad_norms: [0.5, 2, null, 1], grad_clip: 1, grad_norm: 1 })
    expect(gradSummary(s)).toEqual({ now: 'now 1', clipped: 'clipped in 1 of the last 4 steps', nonFinite: 1 })
  })
  it('says nothing about clipping when the limit is off', () => {
    const s = st({ grad_norms: [0.5, 2], grad_clip: 0 })
    expect(gradSummary(s)!.clipped).toBe('')
    expect(gradSpecs(s, 0.5, 'step').some((x) => x.name === 'clip limit')).toBe(false)
  })
  it('draws the limit line when clip is above zero', () => {
    expect(gradSpecs(st({ grad_norms: [0.5, 2], grad_clip: 1 }), 0.5, 'step').some((x) => x.name === 'clip limit')).toBe(true)
  })
})
