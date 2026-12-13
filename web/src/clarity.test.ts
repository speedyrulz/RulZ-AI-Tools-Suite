// Clarity (4.106.0), the pure parts: the softer rule (the same as rulztrainer/clarity.py), the run's Clarity chart, the
// latest values, Compare's lines and marks, the race table's cells, the Measure clarity rules and texts.
import { describe, expect, it } from 'vitest'
import {
  areaGroups, canMeasureClarity, clarityChart, mixedAreas, sameArea, clarityLine, clarityNow, clarityText, compareMarks, compareSeries, hasClarity, lineSofter, measureText, personClarity,
  pictureClarityText, raceClarityCell, rowArea, softBelow, softerHelp, softerList, SOFT_RATIO, softFlags
} from './clarityModel'
import { compareSpecs } from './compareChart'
import { CLARITY_INFO, runLine } from './compareLines'
import { peopleRows, placeSpecs } from './chartsModel'
import type { ProbeRec, RunStatusData, StatusAnswer } from './runTypes'
import type { ChartColors } from './chartColors'

const detail = (area: number, n = 2) => ({ face: Array.from({ length: n }, () => [1, 1, area] as [number, number, number]), body: [] })
const probe = (step: number, face: number | null, body: number | null = null, area = 1000, extra: Partial<ProbeRec> = {}): ProbeRec => ({
  step, face_clarity: face, body_clarity: body, clarity_detail: { face: face == null ? [] : detail(area).face, body: body == null ? [] : detail(area).face }, ...extra
})
const status = (probes: ProbeRec[], extra: Partial<RunStatusData> = {}): RunStatusData => ({ step: 100, probes, ...extra })
const answer = (st: RunStatusData | null, extra: Partial<StatusAnswer> = {}): StatusAnswer => ({
  id: 'history:a', canonical: 'history:a', kind: 'history', state: 'finished', interrupted: false, where: 'this PC', files: true, status: st, record: null, activity: null,
  notes: { near_duplicates: '', working_rate: '', region_watch: '', second_gpu: null }, ...extra
})

describe('the softer rule (clarity.soft_below)', () => {
  it('uses 0.70 of the best at the same area', () => {
    expect(SOFT_RATIO).toBe(0.7)
    const out = softBelow({ a: 100, b: 69, c: 70, d: 40 }, { a: 1, b: 1, c: 1, d: 1 })
    // 69 < 70 -> softer (31% below); 70 is not under 0.70 x 100; 40 -> 60% below
    expect(out).toEqual({ b: 31, d: 60 })
  })
  it('only compares keys measured at the same area, and never a key alone at its area', () => {
    expect(softBelow({ a: 100, b: 10 }, { a: 1, b: 2 })).toEqual({})
    expect(softBelow({ a: 100, b: 10, c: 90 }, { a: 1, b: 2, c: 1 })).toEqual({})
    expect(softBelow({ a: 100, b: 10, c: 12 }, { a: 1, b: 2, c: 2 })).toEqual({})
    expect(softBelow({ a: 100, b: 10, c: 12, d: 99 }, { a: 1, b: 2, c: 2, d: 1 })).toEqual({})
    expect(softBelow({ a: 100, b: 20, c: 100, d: 30 }, { a: 1, b: 2, c: 1, d: 2 })).toEqual({ b: 33 })
    expect(softBelow({ a: 100, b: 20, c: 30 }, { a: 5, b: 5, c: 5 })).toEqual({ b: 80, c: 70 })
  })
  it('never flags a missing value or a missing area', () => {
    expect(softBelow({ a: 100, b: null, c: 10 }, { a: 1, b: 1, c: null })).toEqual({})
    expect(softBelow({ a: 100, b: 10 }, { a: 1 })).toEqual({})
    expect(softBelow({ a: 100, b: 10 }, { a: 0, b: 0 })).toEqual({})
    expect(softBelow({ a: 0, b: 0 }, { a: 1, b: 1 })).toEqual({})
  })
  it('softFlags answers for every key', () => {
    expect(softFlags({ a: 100, b: 50, c: null }, { a: 1, b: 1, c: 1 })).toEqual({ a: false, b: true, c: false })
  })
  it('has the help line of the brief', () => {
    expect(softerHelp(42)).toBe('Clarity is 42% below the crispest it is compared with (same picture size). Identical runs differ up to about 20%, so this is above the noise. Nothing is dropped or chosen automatically.')
  })
})

describe('a run\'s clarity lines', () => {
  const rows = [probe(0, 40, 30), probe(100, 36, 29), probe(200, 20, 28), probe(300, 38, null)]
  it('reads the probe rows, skipping rows without a number, with the area of each', () => {
    const line = clarityLine(status(rows), null, 'face')
    expect(line.points).toEqual([[0, 40], [100, 36], [200, 20], [300, 38]])
    expect(line.areas['200']).toBe(1000)
    expect(clarityLine(status(rows), null, 'body').points).toEqual([[0, 30], [100, 29], [200, 28]])
    expect(rowArea(probe(1, 10, null, 77), 'face')).toBe(77)
    expect(rowArea({ step: 1, clarity_detail: { face: [[1, 1, 5], [1, 1, 6]] } }, 'face')).toBeNull()
    expect(rowArea({ step: 1 }, 'face')).toBeNull()
  })
  it('falls back to the record\'s series', () => {
    const record = { probes: { face_clarity: [[0, 40], [100, 40], [200, 20]] as [number, number][], clarity_area: { face: [[0, 9], [100, 9], [200, 9]] as [number, number][] } } }
    const line = clarityLine(null, record, 'face')
    expect(line.points).toEqual([[0, 40], [100, 40], [200, 20]])
    expect(lineSofter(line)).toEqual({ '200': 50 })
    expect(hasClarity(null, record)).toBe(true)
    expect(hasClarity(null, { probes: { combined: [[0, 1]] } })).toBe(false)
    expect(hasClarity(status([{ step: 0 }]), null)).toBe(false)
  })
  it('flags the softer checkpoints of one run (below 0.70 x the run\'s best at the same area)', () => {
    expect(lineSofter(clarityLine(status(rows), null, 'face'))).toEqual({ '200': 47 })
    // a checkpoint measured at another picture size is not compared with the others
    const mixed = [probe(0, 40, null, 1000), probe(100, 10, null, 2000), probe(200, 12, null, 2000), probe(300, 39, null, 1000)]
    expect(lineSofter(clarityLine(status(mixed), null, 'face'))).toEqual({})
  })
})

describe('the same-size rule (clarity.same_area, 5%)', () => {
  it('treats areas within 5% of the larger as one size', () => {
    expect(sameArea(1038336, 1048344)).toBe(true)
    expect(sameArea(1048576, 589824)).toBe(false)
    expect(sameArea(null, 5)).toBe(false)
    expect(sameArea(0, 0)).toBe(false)
    expect(sameArea(100, 95)).toBe(true)
    expect(sameArea(100, 94)).toBe(false)
  })
  it('groups ascending, each key joining the first group whose first area it matches', () => {
    expect(areaGroups({ a: 1048344, b: 589824, c: 1038336, d: null })).toEqual([['b'], ['c', 'a']])
  })
  it('flags softer across near-equal areas and not across different sizes', () => {
    expect(softBelow({ a: 100, b: 50 }, { a: 1048344, b: 1038336 })).toEqual({ b: 50 })
    expect(softBelow({ a: 100, b: 50 }, { a: 1048576, b: 589824 })).toEqual({})
  })
  it('marks mixed steps like compare_sets', () => {
    expect(mixedAreas({ a: 1048576, b: 589824 })).toBe(true)
    expect(mixedAreas({ a: 1048344, b: 1038336 })).toBe(false)
    expect(mixedAreas({ a: 1048576, b: null })).toBe(true)
    expect(mixedAreas({ a: null, b: null })).toBe(false)
  })
  it('a racer uses its own clarity_area', () => {
    const record = { probes: { face_clarity: [[100, 1]] as [number, number][], clarity_area: { face: [[100, 5]] as [number, number][] }, racers: { a: { face_clarity: [[100, 9]] as [number, number][], clarity_area: { face: [[100, 777]] as [number, number][] } } } } }
    expect(clarityLine(null, record, 'face', 'a').areas['100']).toBe(777)
  })
})

describe('step 0, unrounded values, races', () => {
  it('step 0 is neither a candidate nor the best within a run', () => {
    const rows = [probe(0, 100), probe(100, 60), probe(200, 55)]
    expect(lineSofter(clarityLine(status(rows), null, 'face'))).toEqual({})
    const low = [probe(0, 10), probe(100, 60), probe(200, 30)]
    expect(lineSofter(clarityLine(status(low), null, 'face'))).toEqual({ '200': 50 })
    expect(clarityChart(status(rows), null).specs[0].soft).toEqual([])
  })
  it('applies the threshold on unrounded values', () => {
    // 69.96 rounds to 70.0 but is under 0.70 x 100
    const rows = [probe(100, 100), probe(200, 69.96)]
    expect(clarityLine(status(rows), null, 'face').points[1][1]).toBe(69.96)
    expect(lineSofter(clarityLine(status(rows), null, 'face'))).toEqual({ '200': 30 })
    const ok = [probe(100, 100), probe(200, 70.04)]
    expect(lineSofter(clarityLine(status(ok), null, 'face'))).toEqual({})
  })
  it('a race compares the configurations at the same step and area', () => {
    const img = (n: string, s: number) => [`probes/${n}_step${String(s).padStart(6, '0')}_face_1.png`]
    const probes = [
      probe(100, 50, null, 1000, { images: img('a', 100) }), probe(100, 20, null, 1000, { images: img('b', 100) }),
      probe(200, 10, null, 1000, { images: img('a', 200) }), probe(200, 9, null, 1000, { images: img('b', 200) }),
      probe(300, 50, null, 1000, { images: img('a', 300) }), probe(300, 5, null, 2000, { images: img('b', 300) })
    ]
    const c = clarityChart(status(probes, { race: { names: ['a', 'b'] } }), null)
    // b is softer than a at step 100 only; a's own drop over time is not flagged; 300 is not comparable
    expect(c.softer.face).toEqual({ 'b@100': 60 })
    expect(c.mixed?.face).toEqual([300])
    expect(c.specs.find((s) => s.name === 'b face')!.soft).toEqual([[100, 20]])
    expect(c.specs.find((s) => s.name === 'a face')!.soft).toEqual([])
  })
})

describe('the Clarity chart', () => {
  const rows = [probe(0, 40, 30), probe(100, 36, 29), probe(200, 20, 28)]
  it('draws face and body with the step-0 value dashed as the no-LoRA reference, and rings the softer checkpoint', () => {
    const c = clarityChart(status(rows), null)
    const names = c.specs.map((s) => s.name)
    expect(names).toEqual(['face', 'body', 'face, no LoRA', 'body, no LoRA'])
    const face = c.specs[0]
    expect(face.data).toEqual([[0, 40], [100, 36], [200, 20]])
    expect(face.soft).toEqual([[200, 20]])
    expect(c.specs[1].dash).toBe('dashed')
    const ref = c.specs[2]
    expect(ref.flat).toBe(true)
    expect(ref.dash).toBe('dashed')
    expect(ref.data).toEqual([[0, 40], [200, 40]])
    expect(c.softer.face).toEqual({ '200': 44 })
    expect(c.softer.body).toBeUndefined()
  })
  it('has no reference line without a step-0 probe, and nothing without numbers', () => {
    const c = clarityChart(status([probe(100, 36), probe(200, 35)]), null)
    expect(c.specs.map((s) => s.name)).toEqual(['face'])
    expect(clarityChart(status([{ step: 0 }]), null).specs).toEqual([])
    expect(clarityChart(null, null).specs).toEqual([])
  })
  it('draws a pair of lines per race configuration and no reference line', () => {
    const race = { names: ['a', 'b'] }
    const probes = [
      probe(100, 30, 20, 1000, { images: ['probes/a_step000100_face_1.png'] }), probe(100, 10, 5, 1000, { images: ['probes/b_step000100_face_1.png'] }),
      probe(200, 31, 21, 1000, { images: ['probes/a_step000200_face_1.png'] }), probe(200, 12, 6, 1000, { images: ['probes/b_step000200_face_1.png'] })
    ]
    const c = clarityChart(status(probes, { race }), null)
    expect(c.specs.map((s) => s.name)).toEqual(['a face', 'a body', 'b face', 'b body'])
    expect(c.specs[0].data).toEqual([[100, 30], [200, 31]])
    expect(c.specs[2].data).toEqual([[100, 10], [200, 12]])
    expect(c.specs.every((s) => !s.flat)).toBe(true)
  })
  it('shows the latest values, "-" when missing', () => {
    expect(clarityNow(status(rows), null)).toEqual({ has: true, face: 20, body: 28, step: 200 })
    expect(clarityNow(status([probe(100, 5), { step: 200 }]), null)).toMatchObject({ face: 5, body: null, has: true })
    expect(clarityNow(status([{ step: 0 }]), null)).toEqual({ has: false, face: null, body: null, step: null })
    expect(clarityNow(null, { probes: { face_clarity: [[0, 1], [10, 2.5]] } })).toMatchObject({ face: 2.5, body: null, step: 10 })
    expect(clarityText(null)).toBe('-')
    expect(clarityText(12.345)).toBe('12.3')
  })
  it('puts clarity in the per-person table, "-" when missing', () => {
    const st = status([{ step: 100, people: { ann: { step: 100, face_clarity: 33.33, body_clarity: null, combined_ema: 50 }, bo: { step: 100, combined_ema: 40 } } }])
    const rowsOut = peopleRows(st, 'job')
    expect(rowsOut.map((r) => [r.name, r.clarityFace, r.clarityBody])).toEqual([['ann', '33.3', '-'], ['bo', '-', '-']])
    expect(personClarity({ step: 1, face_clarity: 1, body_clarity: 2 })).toEqual({ face: '1.0', body: '2.0' })
    expect(personClarity(undefined)).toEqual({ face: '-', body: '-' })
  })
  it('captions a picture with its clarity', () => {
    expect(pictureClarityText({ clarity: 31.24 })).toBe('clarity 31.2')
    expect(pictureClarityText({})).toBe('')
    expect(pictureClarityText({ clarity: null })).toBe('')
  })
})

describe('Compare', () => {
  const block = {
    runs: { b: { face_clarity: [[0, 10], [100, 30]] as [number, number][] } },
    soft: { face: { '100': { b: 40 }, '200': { a: 55, b: 31 } }, body: {} },
    mixed: { face: [300], body: [] }
  }
  it('reads the marks of the response\'s clarity block', () => {
    const m = compareMarks(block)
    expect(softerList(m, 'face')).toEqual([{ step: 100, id: 'b', pct: 40 }, { step: 200, id: 'a', pct: 55 }, { step: 200, id: 'b', pct: 31 }])
    expect(m.mixed.face).toEqual([300])
    expect(softerList(m, 'body')).toEqual([])
    const none = compareMarks(undefined)
    expect(softerList(none, 'face')).toEqual([])
    expect(none.mixed).toEqual({ face: [], body: [] })
  })
  it('a run\'s line comes from its own answer, else from the block, and rings its softer steps', () => {
    const own = answer(status([probe(0, 50), probe(100, 45), probe(200, 20)]))
    const line = runLine('clarity_face', { id: 'a', name: 'A', slot: 1, answer: own, clarity: block }, 0.8)
    expect(line.data).toEqual([[0, 50], [100, 45], [200, 20]])
    expect(line.soft).toEqual([[200, 20]])
    expect(line.missing).toBe('')
    const fromBlock = runLine('clarity_face', { id: 'b', name: 'B', slot: 2, answer: answer(null), clarity: block }, 0.8)
    expect(fromBlock.data).toEqual([[0, 10], [100, 30]])
    expect(fromBlock.soft).toEqual([[100, 30]])
    const none = runLine('clarity_body', { id: 'c', name: 'C', slot: 3, answer: answer(status([{ step: 0 }])), clarity: block }, 0.8)
    expect(none.data).toEqual([])
    expect(none.missing).toBe('No clarity numbers')
    expect(compareSeries(null, null, 'z', 'face')).toEqual([])
    expect(CLARITY_INFO.map((k) => k.id)).toEqual(['clarity_face', 'clarity_body'])
  })
  it('the chart specs carry the amber rings', () => {
    const colors = { chart: ['#1', '#2', '#3', '#4', '#5', '#6'] } as unknown as ChartColors
    const specs = compareSpecs([{ id: 'a', name: 'A', slot: 1, data: [[0, 1], [5, 2]], missing: '', soft: [[5, 2]] }], colors)
    expect(specs[0].soft).toEqual([[5, 2]])
  })
  it('moves the rings onto the clock in Time mode', () => {
    const spec = { name: 'face', data: [[0, 5], [10, 3]], tone: 'text' as const, soft: [[10, 3]] as [number, number][] }
    const clock = { rows: [[0, 0, 0], [10, 20, 30]] }
    const out = placeSpecs([spec], 'time', { clock }, {})
    expect(out[0].soft).toEqual([[20, 3]])
  })
})

describe('the race table', () => {
  const rc = {
    rows: { a: { face: 30.04, body: null, step: 200 }, b: { face: 12, body: 5, step: 200 } },
    soft: { face: { '200': { b: 60 } }, body: {} },
    mixed: { face: [], body: [200] }
  }
  it('gives text, the softer mark and the not-comparable mark per configuration', () => {
    expect(raceClarityCell(rc, 'a')).toEqual({ face: '30.0', body: '-', softer: {}, mixed: { body: true } })
    expect(raceClarityCell(rc, 'b')).toEqual({ face: '12.0', body: '5.0', softer: { face: 60 }, mixed: { body: true } })
    expect(raceClarityCell(rc, 'zz')).toEqual({ face: '-', body: '-', softer: {}, mixed: {} })
    expect(raceClarityCell(undefined, 'a')).toEqual({ face: '-', body: '-', softer: {}, mixed: {} })
  })
})

describe('Measure clarity', () => {
  const probed = (extra: Partial<StatusAnswer> = {}) => answer(status([{ step: 0, combined: 1 }]), extra)
  it('writes the result text', () => {
    expect(measureText({ steps_measured: 4, pictures_measured: 12, pictures_missing: 0 })).toBe('Measured 12 pictures over 4 probe steps.')
    expect(measureText({ steps_measured: 1, pictures_measured: 1, pictures_missing: 3 })).toBe('Measured 1 picture over 1 probe step. 3 pictures were no longer on disk.')
    expect(measureText({ steps_measured: 2, pictures_measured: 5, pictures_missing: 1 })).toBe('Measured 5 pictures over 2 probe steps. 1 picture was no longer on disk.')
  })
  it('shows for a finished run with probes and no clarity', () => {
    expect(canMeasureClarity(probed(), 'finished')).toBe(true)
    expect(canMeasureClarity(probed(), 'stopped')).toBe(true)
    expect(canMeasureClarity(probed(), 'failed')).toBe(true)
    expect(canMeasureClarity(answer(null, { record: { probes: { body: [[0, 1]] } } }), 'finished')).toBe(true)
    expect(canMeasureClarity(answer(null, { record: { probes: { racers: { a: { body: [[0, 1]] } } } } }), 'finished')).toBe(true)
  })
  it('is hidden for a running or queued run, a Fleet run, a race configuration, a run with clarity, no probes or no files', () => {
    expect(canMeasureClarity(probed(), 'running')).toBe(false)
    expect(canMeasureClarity(probed(), 'queued')).toBe(false)
    expect(canMeasureClarity(probed({ kind: 'fleet', canonical: 'fleet:x' }), 'finished')).toBe(false)
    expect(canMeasureClarity(probed({ canonical: 'fleet:x' }), 'finished')).toBe(false)
    expect(canMeasureClarity(probed({ canonical: 'history:abc~fast-lr' }), 'finished')).toBe(false)
    expect(canMeasureClarity(answer(status([probe(0, 10)])), 'finished')).toBe(false)
    expect(canMeasureClarity(answer(status([])), 'finished')).toBe(false)
    expect(canMeasureClarity(probed({ files: false }), 'finished')).toBe(false)
    expect(canMeasureClarity(null, 'finished')).toBe(false)
    expect(canMeasureClarity(probed(), null)).toBe(false)
  })
})
