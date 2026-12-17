import { describe, expect, it } from 'vitest'
import { clockUsable, pickClock, remapPoints, secondsAt, timeText } from './xaxis'
import { captureLabel, colorize, levelMap, mapScale, mapSeries, percentile, sigmaLabel } from './mapsModel'
import type { Capture, Field } from './mapsModel'

const clock = { rows: [[0, 0, 0], [100, 410, 460], [200, 820, 920]], every: 1, partial: false }

describe('xaxis', () => {
  it('interpolates training seconds and never extrapolates', () => {
    const rows = clock.rows
    expect(secondsAt(50, rows)).toBe(205)
    expect(secondsAt(200, rows)).toBe(820)
    expect(secondsAt(201, rows)).toBeNull()
  })
  it('remaps points to [seconds, y, step] and drops what has no time', () => {
    expect(remapPoints([[100, 1], [300, 2]], clock)).toEqual([[410, 1, 100]])
    expect(remapPoints([[1, 1]], null)).toEqual([])
  })
  it('needs two rows and a non-partial clock', () => {
    expect(clockUsable(clock)).toBe(true)
    expect(clockUsable({ rows: [[0, 0, 0]], partial: false })).toBe(false)
    expect(clockUsable({ ...clock, partial: true })).toBe(false)
  })
  it('picks a race configuration clock, else the run clock', () => {
    const race = { clock, clock_racers: { a: clock, b: null }, clock_of: 'a' }
    expect(pickClock(race, 'a')).toBe(clock)
    expect(pickClock(race, 'b')).toBeNull()
    expect(pickClock(race)).toBe(clock)
    expect(pickClock({ clock })).toBe(clock)
  })
  it('writes times short', () => {
    expect([timeText(45), timeText(750), timeText(780), timeText(3900)]).toEqual(['45s', '12m 30s', '13m', '1h 05m'])
  })
})

const grid = (v: number[]) => ({ h: 2, w: 2, v })
const cap = (step: number, loss: number[]): Capture => ({ step, maps: { '0': { '0.5': { loss: grid(loss) } } } })

describe('mapsModel', () => {
  it('percentile interpolates like numpy', () => {
    expect(percentile([1, 2, 3, 4], 50)).toBe(2.5)
    expect(percentile([], 50)).toBe(0)
  })
  it('averages levels and refuses a bad grid', () => {
    const c: Capture = { step: 0, maps: { '0': { a: { loss: grid([1, 1, 1, 1]) }, b: { loss: grid([3, 3, 3, 3]) } } } }
    expect(Array.from(levelMap(c, '0', 'loss', 'all')!.a)).toEqual([2, 2, 2, 2])
    expect(levelMap({ step: 0, maps: { '0': { a: { loss: { h: 2, w: 2, v: [1] } } } } }, '0', 'loss', 'a')).toBeNull()
  })
  it('learned is the first loss minus each capture\'s', () => {
    const s = mapSeries([cap(0, [4, 4, 4, 4]), cap(1, [1, 2, 3, 5])], '0', 'learned', '0.5', '', 'amount')
    expect(Array.from(s[1]!.a)).toEqual([3, 2, 1, -1])
    expect(mapScale(s, 'learned', 'fixed')).toBe(0.5)
    expect(mapScale([null], 'loss', 'amount')).toBe(1)
  })
  it('colours by value with an alpha scaled by opacity', () => {
    const f: Field = { h: 1, w: 2, a: Float32Array.from([0, 1]) }
    const px = colorize(f, 'loss', 1, 0.5)
    expect(px.length).toBe(8)
    expect(px[3]).toBeLessThan(px[7])
  })
  it('labels captures and noise levels', () => {
    expect(captureLabel({ step: 0 })).toBe('before training')
    expect(captureLabel({ step: 1200, epoch: 4 })).toBe('step 1,200 (epoch 4)')
    expect(sigmaLabel('0.25')).toBe('Low noise (detail)')
    expect(sigmaLabel('all')).toBe('All levels')
    const own = { '0.25': '25% of the codes hidden (detail)' }
    expect(sigmaLabel('0.25', own)).toBe('25% of the codes hidden (detail)')
    expect(sigmaLabel('0.5', own)).toBe('Mid noise')
  })
})
