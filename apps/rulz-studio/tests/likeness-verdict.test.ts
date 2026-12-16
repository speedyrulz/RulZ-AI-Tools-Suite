import { describe, expect, it } from 'vitest'
import { baselineCells, verdict, type ColumnScore, type LikenessResult, type PictureScore } from '../src/shared/likeness'
import { answerText } from '../src/renderer/src/lib/likeness'
import type { TestRun } from '../src/shared/types'

// The rules that turn scores into an answer (src/shared/likeness.ts): who wins, what is too close, what is weak.

type Score = Partial<PictureScore> | null

/** A test with `cols` columns (x = LoRA strength; column 0 is strength 0 when `baselineFirst`) and `rows` rows. */
function makeRun(cols: number, rows: number, opts: { baselineFirst?: boolean; yFiles?: string[] } = {}): TestRun {
  const values = Array.from({ length: cols }, (_c, i) => (opts.baselineFirst && i === 0 ? 0 : 0.25 * (i + 1)))
  const cells: TestRun['cells'] = []
  for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) cells.push({ col, row, jobId: `j${row}-${col}` })
  return {
    id: 't',
    createdAt: 0,
    spec: {
      name: 't',
      base: {} as never,
      x: { kind: 'loraStrength', loraIndex: 0, values },
      ...(opts.yFiles ? { y: { kind: 'loraFile', loraIndex: 0, files: opts.yFiles } } : {}),
      seeds: [1],
      gpu: 'both'
    },
    cols: values.map((v) => `${v}`),
    rows: Array.from({ length: rows }, (_r, i) => `row ${i}`),
    cells
  } as unknown as TestRun
}

function picture(s: Score): PictureScore | null {
  if (s === null) return null
  const face = s.face === undefined ? (s.overall ?? 50) : s.face
  const body = s.body === undefined ? null : s.body
  const overall = s.overall === undefined ? face : s.overall
  return { face, secondFace: s.secondFace ?? null, body, overall, overallSecond: s.overallSecond ?? null, ...(s.faceNote ? { faceNote: s.faceNote } : {}) }
}

/** The result of `score(col, row)` per cell; column figures are the means, the way the Trainer's command makes them. */
function makeResult(run: TestRun, score: (col: number, row: number) => Score, opts: { secondFace?: boolean } = {}): LikenessResult {
  const base = baselineCells(run)
  const cells = run.cells.map((c) => picture(score(c.col, c.row)))
  const columns: ColumnScore[] = run.cols.map((_label, col) => {
    const mine = run.cells.map((c, i) => ({ c, s: cells[i] })).filter((x) => x.c.col === col && x.s !== null)
    const overall = mine.map((x) => x.s!.overall).filter((v): v is number => v !== null)
    const mean = (v: number[]): number | null => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : null)
    const second = mine.map((x) => x.s!.overallSecond).filter((v): v is number => v !== null)
    return {
      face: null,
      secondFace: null,
      body: null,
      overall: mean(overall),
      overallSecond: mean(second),
      pictures: mine.length,
      withFace: mine.filter((x) => x.s!.face !== null).length,
      min: overall.length ? Math.min(...overall) : null,
      max: overall.length ? Math.max(...overall) : null,
      baseline: mine.length > 0 && run.cells.every((c, i) => c.col !== col || base[i])
    }
  })
  return {
    at: 1,
    trainerVersion: '4.117.0',
    secondFace: opts.secondFace ?? false,
    cells,
    columns,
    zeroPoint: 'default',
    references: { faceUsed: 8, faceFound: 8, bodyUsed: 0, bodyFound: 0 },
    scale: { face: [0, 100], secondFace: null, body: null },
    signature: 'x',
    notes: []
  }
}

describe('verdict: a clear winner', () => {
  it('names the column that leads every other by 4 points or more on most pairs', () => {
    const run = makeRun(3, 4)
    const v = verdict(run, makeResult(run, (col) => ({ overall: [50, 62, 56][col] })))
    expect(v).toMatchObject({ kind: 'best', columns: [1], weak: false, disagrees: null })
    expect(v.lead).toBeCloseTo(6)
  })

  it('is too close to call when the lead is under 4 points', () => {
    const run = makeRun(2, 4)
    const v = verdict(run, makeResult(run, (col) => ({ overall: [60, 63.9][col] })))
    expect(v.kind).toBe('tie')
    expect(v.columns).toEqual([1, 0])
  })

  it('is too close to call when the winner leads on average but wins fewer than most pairs', () => {
    const run = makeRun(2, 4)
    // column 1 wins one row by 30 and loses the other three by 1: average +6.75, wins 1 of 4
    const v = verdict(run, makeResult(run, (col, row) => ({ overall: col === 0 ? 50 : row === 0 ? 80 : 49 })))
    expect(v.kind).toBe('tie')
    expect(v.columns).toContain(0)
    expect(v.columns).toContain(1)
  })

  it('lists every column that is too close to the top one', () => {
    const run = makeRun(3, 4)
    const v = verdict(run, makeResult(run, (col) => ({ overall: [70, 71, 40][col] })))
    expect(v.kind).toBe('tie')
    expect(v.columns).toEqual([1, 0])
  })
})

describe('verdict: edges', () => {
  it('finds the winner of the comparisons even when another column has the higher average', () => {
    const run = makeRun(2, 2)
    // column 0: 80 and 0; column 1: 70 and no picture. Only row 0 can be compared, and column 0 wins it
    const v = verdict(run, makeResult(run, (col, row) => (col === 0 ? { overall: row === 0 ? 80 : 0 } : row === 0 ? { overall: 70 } : null)))
    expect(v).toMatchObject({ kind: 'best', columns: [0], weak: true })
    expect(v.lead).toBeCloseTo(10)
  })

  it('a lead of exactly 4 points is enough, whatever the rounding', () => {
    const run = makeRun(2, 4)
    expect(verdict(run, makeResult(run, (col) => ({ overall: [63.1, 67.1][col] }))).kind).toBe('best')
  })

  it('a file sweep at base strength 0 has only pictures without the LoRA', () => {
    const run = makeRun(2, 2)
    run.spec.x = { kind: 'loraFile', loraIndex: 0, files: ['a', 'b'] }
    run.spec.base = { loras: [{ file: 'a', strength: 0 }] } as never
    expect(baselineCells(run)).toEqual([true, true, true, true])
    // a strength axis decides over the base strength
    run.spec.y = { kind: 'loraStrength', loraIndex: 0, values: [0, 1] }
    expect(baselineCells(run)).toEqual([true, true, false, false])
  })
})

describe('verdict: in words', () => {
  it('says why it is too close when the averages differ clearly', () => {
    const run = makeRun(2, 4)
    // column 1 wins one row by 60 and loses three by 1
    const r = makeResult(run, (col, row) => ({ overall: col === 0 ? 40 : row === 0 ? 100 : 39 }))
    expect(answerText(run, r).line).toContain('Too close to call')
    expect(answerText(run, r).why).toContain('does not win most of the direct comparisons')
    expect(answerText(run, makeResult(run, (col) => ({ overall: [50, 51][col] }))).why).toBeNull()
    expect(answerText(run, makeResult(run, (col) => ({ overall: [50, 70][col] }))).why).toBeNull()
  })
})

describe('verdict: weak results', () => {
  it('calls an answer weak when fewer than 4 pairs were compared, but still gives it', () => {
    const run = makeRun(2, 3)
    const v = verdict(run, makeResult(run, (col) => ({ overall: [50, 70][col] })))
    expect(v).toMatchObject({ kind: 'best', columns: [1], weak: true })
  })

  it('is not weak at 4 pairs', () => {
    const run = makeRun(2, 4)
    expect(verdict(run, makeResult(run, (col) => ({ overall: [50, 70][col] }))).weak).toBe(false)
  })
})

describe('verdict: what is never counted', () => {
  it('never names a baseline column as the best, and leaves it out of the ranking', () => {
    const run = makeRun(3, 4, { baselineFirst: true })
    // the picture without the LoRA scores highest of all: it is shown, not chosen
    const v = verdict(run, makeResult(run, (col) => ({ overall: [95, 60, 70][col] })))
    expect(v).toMatchObject({ kind: 'best', columns: [2] })
    expect(v.lead).toBeCloseTo(10)
  })

  it('leaves out the baseline rows of a LoRA file axis', () => {
    // rows 0-3 use no LoRA file (the baseline), rows 4-7 use one
    const run = makeRun(2, 8, { yFiles: ['', 'a.safetensors'] })
    expect(baselineCells(run).filter(Boolean)).toHaveLength(8)
    // in the baseline rows column 1 leads by 50, in the others the columns are equal
    const v = verdict(run, makeResult(run, (col, row) => ({ overall: row < 4 && col === 1 ? 100 : 50 })))
    expect(v.kind).toBe('tie')
    expect(v.lead).toBeCloseTo(0)
  })

  it('compares the faces alone when only one of the two pictures has a body score', () => {
    const run = makeRun(2, 4)
    // the overall of column 1 is pulled down by its body; the faces say it is the better one
    const v = verdict(run, makeResult(run, (col) => (col === 1 ? { overall: 55, face: 80, body: 10 } : { overall: 60, face: 60, body: null })))
    expect(v).toMatchObject({ kind: 'best', columns: [1], weak: false })
    expect(v.lead).toBeCloseTo(20)
  })

  it('uses the overall where both have a body, and the second face for the second scorer', () => {
    const run = makeRun(2, 4)
    const r = makeResult(
      run,
      (col) => (col === 1 ? { overall: 70, face: 70, overallSecond: 40, secondFace: 90, body: 5 } : { overall: 60, face: 60, overallSecond: 60, secondFace: 60, body: null }),
      { secondFace: true }
    )
    expect(verdict(run, r)).toMatchObject({ kind: 'best', columns: [1], disagrees: null })
  })

  it('does not rank a column that has no face score', () => {
    const run = makeRun(3, 4)
    const v = verdict(run, makeResult(run, (col) => (col === 2 ? { overall: null, face: null, faceNote: 'no face' } : { overall: [50, 70][col] })))
    expect(v.columns).toEqual([1])
    expect(v.kind).toBe('best')
  })

  it('says nothing is best when only one column could be scored, or none', () => {
    const run = makeRun(2, 4)
    const one = verdict(run, makeResult(run, (col) => (col === 1 ? { overall: null, face: null } : { overall: 60 })))
    expect(one).toMatchObject({ kind: 'none', columns: [0], weak: true })
    const none = verdict(run, makeResult(run, () => ({ overall: null, face: null })))
    expect(none).toMatchObject({ kind: 'none', columns: [] })
  })
})

describe('verdict: the second face scorer', () => {
  it('reports the column the other scorer prefers when the two disagree on a clear answer', () => {
    const run = makeRun(2, 4)
    const r = makeResult(run, (col) => ({ overall: [50, 70][col], overallSecond: [80, 60][col] }), { secondFace: true })
    expect(verdict(run, r)).toMatchObject({ kind: 'best', columns: [1], disagrees: 0 })
  })

  it('does not warn when both prefer the same column, or when the second scorer was not used', () => {
    const run = makeRun(2, 4)
    const agree = makeResult(run, (col) => ({ overall: [50, 70][col], overallSecond: [40, 75][col] }), { secondFace: true })
    expect(verdict(run, agree).disagrees).toBeNull()
    const off = makeResult(run, (col) => ({ overall: [50, 70][col], overallSecond: [80, 60][col] }))
    expect(verdict(run, off).disagrees).toBeNull()
  })

  it('does not say the second scorer prefers a column when its own ranking is unclear', () => {
    const run = makeRun(2, 4)
    const r = makeResult(run, (col) => ({ overall: [50, 70][col], overallSecond: [61, 60][col] }), { secondFace: true })
    expect(verdict(run, r)).toMatchObject({ kind: 'best', columns: [1], disagrees: null })
  })

  it('is no news when both rankings are unclear', () => {
    const run = makeRun(2, 4)
    const r = makeResult(run, (col) => ({ overall: [60, 61][col], overallSecond: [62, 61][col] }), { secondFace: true })
    expect(verdict(run, r)).toMatchObject({ kind: 'tie', disagrees: null })
  })
})
