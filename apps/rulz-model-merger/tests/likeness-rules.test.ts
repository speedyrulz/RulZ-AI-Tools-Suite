// The rules that turn likeness scores into an answer (shared/likeness.ts), ported with their tests from RulZ Render, and the
// words the Results page puts them in (lib/likeness.ts).
import { describe, expect, it } from 'vitest'
import type { GridCell, GridJob, GridRequest } from '@shared/grid'
import { DEFAULT_RECIPE } from '@shared/merge'
import { baselineCell, counted, groupKey, verdict, type GroupScore, type LikenessMeta, type LikenessView, type PictureScore } from '@shared/likeness'
import { answerText, blockedReason, downloadLabel, groupLabel, missingPhotosText, OUTDATED_ANSWER, photosText, pictureText, referencesText, scoreWords, type BlockInput } from '../src/renderer/src/lib/likeness'
import { scoreAction } from '../src/renderer/src/lib/scores'

type Score = Partial<PictureScore> | null

const lora = (name: string, strength = 1, clipStrength = 1) => ({ name: `${name}.safetensors`, strength, clipStrength })

/** A sweep with `cols` columns of LoRA strengths (column 0 is strength 0 when `baselineFirst`) and `pages` prompts. With
 *  `second`, a second LoRA at strength 0 and 1 down the page. */
function makeJob(cols: number, pages: number, opts: { baselineFirst?: boolean; second?: boolean; ratio?: boolean } = {}): GridJob {
  const values = Array.from({ length: cols }, (_c, i) => (opts.baselineFirst && i === 0 ? 0 : 0.25 * (i + 1)))
  const request: GridRequest = {
    recipe: { ...DEFAULT_RECIPE, loras: opts.ratio && !opts.second ? [] : [lora('anna'), ...(opts.second ? [lora('style')] : [])] },
    axis: opts.ratio ? { kind: 'ratio', loraIndex: null, values } : { kind: 'loraStrength', loraIndex: 0, values },
    ...(opts.second ? { axisY: { kind: 'loraStrength' as const, loraIndex: 1, values: [0, 1] } } : {}),
    prompts: Array.from({ length: pages }, (_p, i) => `p${i}`),
    seed: 1,
    templatePath: 't.json'
  }
  const rows = pages * (opts.second ? 2 : 1)
  const cells: GridCell[] = []
  for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) cells.push({ col, row, status: 'done', file: `c${col}-r${row}.png`, error: null, seconds: 1 })
  return { id: 't', request, templateName: 't.json', status: 'done', serverUrl: '', own: true, createdAt: 0, finishedAt: 1, cells, progress: null, error: null }
}

function picture(s: Score): PictureScore | null {
  if (s === null) return null
  const face = s.face === undefined ? (s.overall ?? 50) : s.face
  const body = s.body === undefined ? null : s.body
  const overall = s.overall === undefined ? face : s.overall
  return { face, secondFace: s.secondFace ?? null, body, overall, overallSecond: s.overallSecond ?? null, ...(s.faceNote ? { faceNote: s.faceNote } : {}) }
}

/** The view of `score(col, row)` per cell; group figures are the means, the way the Trainer's command makes them. */
function makeView(job: GridJob, score: (col: number, row: number) => Score, opts: { secondFace?: boolean; meta?: Partial<LikenessMeta> } = {}): LikenessView {
  const cells = job.cells.map((c) => picture(score(c.col, c.row)))
  const keys = [...new Set(job.cells.map((c) => groupKey(job.request, c)))]
  const mean = (v: Array<number | null>): number | null => {
    const n = v.filter((x): x is number => x !== null)
    return n.length ? n.reduce((a, b) => a + b, 0) / n.length : null
  }
  const groups: GroupScore[] = keys.map((key) => {
    const mine = job.cells.flatMap((c, i) => (groupKey(job.request, c) === key && cells[i] ? [{ c, s: cells[i]! }] : []))
    const overall = mine.map((x) => x.s.overall).filter((v): v is number => v !== null)
    const first = job.cells.find((c) => groupKey(job.request, c) === key)!
    return {
      key,
      col: first.col,
      yi: job.request.axisY ? Number(key.split('/')[1]) : 0,
      face: null,
      secondFace: null,
      body: null,
      overall: mean(overall),
      overallSecond: mean(mine.map((x) => x.s.overallSecond)),
      pictures: mine.length,
      withFace: mine.filter((x) => x.s.face !== null).length,
      min: overall.length ? Math.min(...overall) : null,
      max: overall.length ? Math.max(...overall) : null,
      baseline: baselineCell(job.request, first)
    }
  })
  return {
    cells,
    groups,
    outdated: 0,
    otherPhotos: null,
    blocked: null,
    meta: { at: 1, trainerVersion: '4.117.0', secondFace: opts.secondFace ?? false, zeroPoint: 'default', faceUsed: 8, faceFound: 8, bodyUsed: 0, bodyFound: 0, notes: [], ...opts.meta }
  }
}

const judge = (job: GridJob, view: LikenessView) => verdict(job, view.cells, view.groups, view.meta!.secondFace)
const best = (values: number[]) => (col: number) => ({ overall: values[col] })

describe('verdict: a clear winner', () => {
  it('names the group that leads every other by 4 points or more on most pairs', () => {
    const job = makeJob(3, 4)
    const v = judge(job, makeView(job, best([50, 62, 56])))
    expect(v).toMatchObject({ kind: 'best', groups: ['1'], weak: false, disagrees: null })
    expect(v.lead).toBeCloseTo(6)
  })

  it('is too close to call when the lead is under 4 points', () => {
    const job = makeJob(2, 4)
    expect(judge(job, makeView(job, best([60, 63.9])))).toMatchObject({ kind: 'tie', groups: ['1', '0'] })
  })

  it('is too close to call when the winner leads on average but wins fewer than most pairs', () => {
    const job = makeJob(2, 4)
    // column 1 wins one row by 30 and loses the other three by 1: average +6.75, wins 1 of 4
    const v = judge(job, makeView(job, (col, row) => ({ overall: col === 0 ? 50 : row === 0 ? 80 : 49 })))
    expect(v.kind).toBe('tie')
    expect(v.groups).toEqual(expect.arrayContaining(['0', '1']))
  })

  it('lists every group that is too close to the top one', () => {
    const job = makeJob(3, 4)
    expect(judge(job, makeView(job, best([70, 71, 40])))).toMatchObject({ kind: 'tie', groups: ['1', '0'] })
  })

  it('finds the winner of the comparisons even when another group has the higher average', () => {
    const job = makeJob(2, 4)
    const v = judge(job, makeView(job, (col, row) => (col === 0 ? { overall: row < 3 ? 80 : 0 } : row < 3 ? { overall: 70 } : null)))
    expect(v).toMatchObject({ kind: 'best', groups: ['0'], weak: true })
    expect(v.lead).toBeCloseTo(10)
  })

  it('a lead of exactly 4 points is enough, whatever the rounding', () => {
    const job = makeJob(2, 4)
    expect(judge(job, makeView(job, best([63.1, 67.1]))).kind).toBe('best')
  })

  it('calls an answer weak with fewer than 4 pairs, but still gives it', () => {
    const job = makeJob(2, 3)
    expect(judge(job, makeView(job, best([50, 70])))).toMatchObject({ kind: 'best', groups: ['1'], weak: true })
  })
})

describe('grouping with a second setting', () => {
  it('is the column plus the second value, compared on the same prompt', () => {
    const job = makeJob(2, 4, { second: true, ratio: true })
    // rows 0 and 1 are prompt 0: strength 0 and 1 of the second LoRA
    expect(job.cells.map((c) => groupKey(job.request, c)).slice(0, 4)).toEqual(['0/0', '1/0', '0/1', '1/1'])
    const view = makeView(job, (col, row) => ({ overall: col === 1 && row % 2 === 1 ? 80 : 50 }))
    expect(view.groups).toHaveLength(4)
    const v = judge(job, view)
    expect(v).toMatchObject({ kind: 'best', groups: ['1/1'], weak: false })
  })

  it('a cell is a baseline only when it was made without any LoRA', () => {
    const job = makeJob(3, 1, { baselineFirst: true, second: true })
    expect(job.cells.map((c) => baselineCell(job.request, c))).toEqual([true, false, false, false, false, false])
    const ratio = makeJob(3, 1, { baselineFirst: true, ratio: true })
    expect(ratio.cells.some((c) => baselineCell(ratio.request, c))).toBe(false)
  })

  it('a LoRA that is not swept and not at 0 means no baseline: it could be the person', () => {
    const job = makeJob(2, 1, { baselineFirst: true })
    const with_ = (other: ReturnType<typeof lora>, kind: 'diffusion' | 'checkpoint' = 'diffusion') =>
      job.cells.map((c) => baselineCell({ ...job.request, recipe: { ...job.request.recipe, kind, loras: [lora('anna', 1, kind === 'checkpoint' ? 0 : 1), other] } }, c))
    expect(with_(lora('held', 0.8))).toEqual([false, false])
    expect(with_(lora('held', -0.5))).toEqual([false, false])
    expect(with_(lora('held', 0))).toEqual([true, false])
    // a checkpoint's text encoder has its own strength
    expect(with_(lora('held', 0, 1), 'checkpoint')).toEqual([false, false])
    expect(with_(lora('held', 0, 0), 'checkpoint')).toEqual([true, false])
  })

  it('with two LoRAs only the cell without both is left out: one LoRA alone can be named the best', () => {
    const job = makeJob(2, 4, { baselineFirst: true, second: true })
    // group 0/1: the first LoRA at 0, the second at 1
    const view = makeView(job, (col, row) => ({ overall: col === 0 && row % 2 === 1 ? 80 : col === 0 ? 95 : 50 }))
    expect(view.groups.filter((g) => g.baseline).map((g) => g.key)).toEqual(['0/0'])
    expect(answerText(job, view)).toMatchObject({ line: 'Best: anna strength 0, style strength 1, by 30.0 points', weak: null })
  })
})

describe('a setting that loses the face', () => {
  const job = makeJob(3, 4)
  const lost = (keeps: number) =>
    makeView(job, (col, row) => (col === 2 ? (row < keeps ? { overall: 90 } : { overall: null, face: null, faceNote: 'no face' }) : { overall: [50, 60][col] }))

  it('is never the best on the few images that are left, and the answer says why', () => {
    for (const keeps of [1, 2]) {
      expect(judge(job, lost(keeps))).toMatchObject({ kind: 'best', groups: ['1'], lost: ['2'] })
      expect(answerText(job, lost(keeps)).left).toBe('anna strength 0.75 is not ranked: most of its images have no face score.')
    }
    expect(judge(job, lost(3))).toMatchObject({ kind: 'best', groups: ['2'], lost: [] })
    expect(answerText(job, lost(3)).left).toBeNull()
  })

  it('leaves no winner when only one other setting is left', () => {
    const two = makeJob(2, 4)
    const view = makeView(two, (col, row) => (col === 0 ? { overall: 50 } : row === 0 ? { overall: 90 } : { overall: null, face: null }))
    expect(answerText(two, view)).toMatchObject({
      line: 'No clear winner: only one setting could be scored',
      left: 'anna strength 0.5 is not ranked: most of its images have no face score.'
    })
    const none = makeView(two, (col, row) => (row === 0 ? { overall: 50 + col * 20 } : { overall: null, face: null }))
    expect(answerText(two, none).line).toBe('No clear winner: no setting has a score for most of its images')
  })

  it('gives no winner when two settings share a score on only half of the prompts', () => {
    const two = makeJob(2, 4)
    // column 0 is scored on rows 0 to 2, column 1 on rows 1 to 3
    const view = makeView(two, (col, row) => (row === (col === 0 ? 3 : 0) ? { overall: null, face: null } : { overall: 50 + col * 20 }))
    expect(judge(two, view)).toMatchObject({ kind: 'tie', apart: true, lost: [] })
    expect(answerText(two, view).why).toContain('too few of the same prompts or seeds')
  })
})

describe('reference photos without a face', () => {
  it('says that the answer rests on the body alone', () => {
    const job = makeJob(2, 4)
    const view = makeView(job, (col) => ({ face: null, body: 40 + col * 20, overall: 40 + col * 20 }), { meta: { faceUsed: 0, bodyUsed: 8, bodyFound: 8 } })
    expect(answerText(job, view)).toMatchObject({ line: 'Best: anna strength 0.5, by 20.0 points', bodyOnly: 'No reference photo had a usable face, so overall is the body score alone.' })
    expect(answerText(job, { ...view, outdated: 1 }).bodyOnly).toContain('body score alone')
    expect(referencesText(view.meta!)).toContain('Overall is the body alone.')
    expect(answerText(job, makeView(job, best([50, 70]))).bodyOnly).toBeNull()
  })
})

describe('verdict: what is never counted', () => {
  it('never names a baseline group as the best', () => {
    const job = makeJob(3, 4, { baselineFirst: true })
    const v = judge(job, makeView(job, best([95, 60, 70])))
    expect(v).toMatchObject({ kind: 'best', groups: ['2'] })
    expect(v.lead).toBeCloseTo(10)
  })

  it('compares the faces alone when only one of the two images has a body score', () => {
    const job = makeJob(2, 4)
    const v = judge(job, makeView(job, (col) => (col === 1 ? { overall: 55, face: 80, body: 10 } : { overall: 60, face: 60, body: null })))
    expect(v).toMatchObject({ kind: 'best', groups: ['1'], weak: false })
    expect(v.lead).toBeCloseTo(20)
  })

  it('compares the second faces for the second scorer the same way', () => {
    const job = makeJob(2, 4)
    const view = makeView(job, (col) => (col === 1 ? { overall: 70, face: 70, overallSecond: 40, secondFace: 90, body: 20 } : { overall: 60, face: 60, overallSecond: 60, secondFace: 60, body: null }), { secondFace: true })
    expect(judge(job, view)).toMatchObject({ kind: 'best', groups: ['1'], disagrees: null })
  })

  it('does not rank a group without a face score', () => {
    const job = makeJob(3, 4)
    const v = judge(job, makeView(job, (col) => (col === 2 ? { overall: null, face: null, faceNote: 'no face' } : { overall: [50, 70][col] })))
    expect(v).toMatchObject({ kind: 'best', groups: ['1'] })
  })

  it('says nothing is best when only one group could be scored, or none', () => {
    const job = makeJob(2, 4)
    expect(judge(job, makeView(job, (col) => (col === 1 ? { overall: null, face: null } : { overall: 60 })))).toMatchObject({ kind: 'none', groups: ['0'], weak: true })
    expect(judge(job, makeView(job, () => ({ overall: null, face: null })))).toMatchObject({ kind: 'none', groups: [] })
  })
})

describe('verdict: the second face scorer', () => {
  const job = makeJob(2, 4)
  const two = (a: number[], b: number[], secondFace = true) => makeView(job, (col) => ({ overall: a[col], overallSecond: b[col] }), { secondFace })

  it('reports the group the other scorer prefers when the two disagree on a clear answer', () => {
    expect(judge(job, two([50, 70], [80, 60]))).toMatchObject({ kind: 'best', groups: ['1'], disagrees: '0' })
  })

  it('does not warn when both agree, when it was not used, or when its own ranking is unclear', () => {
    expect(judge(job, two([50, 70], [40, 75])).disagrees).toBeNull()
    expect(judge(job, two([50, 70], [80, 60], false)).disagrees).toBeNull()
    expect(judge(job, two([50, 70], [61, 60])).disagrees).toBeNull()
    expect(judge(job, two([60, 61], [62, 61]))).toMatchObject({ kind: 'tie', disagrees: null })
  })
})

// face, second face, body, overall, second overall: a real test of RulZ Render (strengths 0 / 0.5 / 0.75 / 1, four seeds)
// whose images were clothed and whose body photos were not
const REAL = [
  [[0, 0, 0, 0, 0], [55.8, 65.4, 0, 39.1, 45.8], [51.3, 78.9, 0, 35.9, 55.2], [61.6, 77.1, 0.5, 43.3, 54.1]],
  [[0, 0, 0.2, 0, 0], [72.9, 88.4, 1, 51.3, 62.2], [62, 71.7, 5.2, 44.9, 51.7], [43.8, 56.3, 2.8, 31.5, 40.2]],
  [[10.2, 13.4, 0, 7.2, 9.4], [48.4, 67.7, 0.3, 34, 47.5], [86, 98, 0.8, 60.5, 68.8], [62.8, 66.4, 2.8, 44.8, 47.3]],
  [[13.5, 2.9, 0.6, 9.6, 2.2], [52.7, 68, 1.1, 37.3, 47.9], [88.4, 79.7, 1, 62.2, 56.1], [72.7, 96.1, 2.1, 51.5, 67.9]]
]

function realView(job: GridJob, body?: (col: number) => number | null): LikenessView {
  const view = makeView(
    job,
    (col, row) => {
      const [face, secondFace, b, overall, overallSecond] = REAL[row][col]
      return { face, secondFace, body: body ? body(col) : b, overall, overallSecond }
    },
    { secondFace: true, meta: { bodyUsed: 8, bodyFound: 8 } }
  )
  // the groups as the Trainer reported them
  const face = [0, 57.22, 71.34, 59.9]
  const secondFace = [0, 72.16, 81.88, 73.5]
  const bodies = [0, 0.56, 1.33, 1.91]
  return { ...view, groups: view.groups.map((g, i) => ({ ...g, face: face[i], secondFace: secondFace[i], body: body ? body(i) : bodies[i] })) }
}

describe('body scores that measure nothing', () => {
  const job = makeJob(4, 4, { baselineFirst: true })

  it('leaves them out when they are near 0 in every group, and says so', () => {
    const raw = realView(job)
    const shown = counted(job, raw.cells, raw.groups)
    expect(shown.facesOnly).toBe(true)
    expect(shown.groups[2]).toMatchObject({ overall: 71.34, min: 51.3, max: 88.4 })
    expect(judge(job, raw)).toMatchObject({ kind: 'tie', groups: ['2', '1'] })
    expect(judge(job, raw).lead).toBeCloseTo(11.7, 1)
    expect(answerText(job, raw).facesOnly).toContain('clothing or framing')
    expect(pictureText(shown.cells[2]!, raw.meta!, true)).toBe('Overall 51.3 · Face 51.3 · Body not counted')
    // what was scored is not changed
    expect(raw.cells[2]).toMatchObject({ overall: 35.9, body: 0 })
  })

  it('keeps them when one group reaches a real body score, and only looks at images with the LoRA', () => {
    const raw = realView(job, (col) => [0, 1, 4, 25][col])
    expect(counted(job, raw.cells, raw.groups).facesOnly).toBe(false)
    const high = realView(job, (col) => (col === 0 ? 60 : 2))
    expect(counted(job, high.cells, high.groups).facesOnly).toBe(true)
    const none = realView(job, (col) => (col === 0 ? 0 : null))
    expect(counted(job, none.cells, none.groups).facesOnly).toBe(false)
  })

  it('keeps the body when there are no face scores at all', () => {
    const view = makeView(job, () => ({ face: null, body: 3, overall: 3 }))
    const groups = view.groups.map((g) => ({ ...g, body: 3 }))
    expect(counted(job, view.cells, groups).facesOnly).toBe(false)
  })
})

describe('in words', () => {
  it('says Best only for a clear lead, else that there is no clear winner', () => {
    const job = makeJob(2, 4)
    expect(answerText(job, makeView(job, best([50, 70])))).toMatchObject({ line: 'Best: anna strength 0.5, by 20.0 points', weak: null, why: null })
    expect(answerText(job, makeView(job, best([50, 51]))).line).toBe('No clear winner: anna strength 0.5 and anna strength 0.25 are too close to call')
    expect(answerText(job, makeView(job, () => ({ overall: null, face: null }))).line).toBe('No clear winner: nothing could be scored')
    const uneven = makeView(job, (col, row) => ({ overall: col === 0 ? 40 : row === 0 ? 100 : 39 }))
    expect(answerText(job, uneven).why).toContain('does not win most of the direct comparisons')
  })

  it('gives no winner while images have no current score', () => {
    const job = makeJob(2, 4)
    expect(answerText(job, { ...makeView(job, best([50, 70])), outdated: 1 }).line).toBe(OUTDATED_ANSWER)
  })

  it('names both settings of a group', () => {
    const job = makeJob(2, 1, { second: true })
    expect(groupLabel(job, 1, 1)).toBe('anna strength 0.5, style strength 1')
  })

  it('says a face or a body that was not found in words, never as 0', () => {
    const meta: LikenessMeta = makeView(makeJob(2, 1), best([1, 1]), { meta: { bodyUsed: 4, bodyFound: 4 } }).meta!
    const s: PictureScore = { face: null, secondFace: null, body: null, overall: null, overallSecond: null, faceNote: 'no face' }
    expect(pictureText(s, meta, false)).toBe('No overall score · No face found · No body found')
    expect(pictureText({ ...s, faceNote: 'face too small (31 px)' }, meta, false)).toContain('Face not scored: face too small (31 px)')
    expect(scoreWords(s, meta, false)).toEqual({ overall: 'No score', face: 'No face found', body: 'No body found' })
    expect(scoreWords(s, { ...meta, faceUsed: 0, bodyUsed: 0 }, false)).toMatchObject({ face: 'No face in the photos', body: 'No usable body in the photos' })
    expect(pictureText({ ...s, face: 0, body: 0, overall: 0 }, meta, false)).toBe('Overall 0.0 · Face 0.0 · Body 0.0')
  })

  it('names the photos, and the missing ones', () => {
    const p = (name: string, missing = false) => ({ path: `/x/${name}`, name, missing })
    expect(photosText([])).toBe('No reference photos are chosen.')
    expect(photosText([p('a.jpg'), p('b.jpg', true)])).toBe('1 reference photo: a.jpg')
    expect(missingPhotosText([p('a.jpg'), p('b.jpg', true)])).toBe('Not there anymore: b.jpg.')
    expect(photosText('abcdefg'.split('').map((n) => p(`${n}.png`)))).toBe('7 reference photos: a.png, b.png, c.png, d.png, e.png and 2 more')
  })
})

describe('why a button is off', () => {
  const job = makeJob(2, 1)
  const ready = { state: 'ready', trainerVersion: '4.117.0', secondFace: true, missingMB: 0 } as const
  const input: BlockInput = { job, scorer: ready, photos: [{ path: '/a.png', name: 'a.png', missing: false }], view: undefined, run: null, sweepRunning: false, scoresRunning: false }

  it('says what is in the way', () => {
    expect(blockedReason(input)).toBeNull()
    expect(blockedReason({ ...input, scorer: null })).toBe('Checking RulZ AI Trainer.')
    expect(blockedReason({ ...input, scorer: { state: 'unavailable', reason: 'Not installed.' } })).toBe('Not installed.')
    expect(blockedReason({ ...input, scorer: { ...ready, state: 'needs-models' } })).toBe('Download the scoring models first.')
    expect(blockedReason({ ...input, photos: [] })).toBe('Choose reference photos first.')
    expect(blockedReason({ ...input, photos: [{ ...input.photos[0], missing: true }] })).toContain('Choose photos again')
    expect(blockedReason({ ...input, sweepRunning: true })).toContain('A sweep is running')
    expect(blockedReason({ ...input, scoresRunning: true })).toContain('SSIM and LPIPS')
    const run = { kind: 'score', gridId: 'other', status: 'running', step: '', done: null, total: null, error: null } as const
    expect(blockedReason({ ...input, run })).toContain('being scored')
    expect(blockedReason({ ...input, run: { ...run, kind: 'download' } })).toContain('being downloaded')
    expect(blockedReason({ ...input, job: { ...job, cells: job.cells.map((c) => ({ ...c, status: 'error' as const, file: null })) } })).toBe('This grid has no images to score.')
  })

  it('shows the download with its size', () => {
    expect(downloadLabel({ ...ready, state: 'needs-models', missingMB: 760 })).toBe('Download scoring models (760 MB)')
    expect(downloadLabel({ ...ready, secondFace: false, missingMB: 260 })).toBe('Download scoring models (260 MB)')
    expect(downloadLabel(ready)).toBeNull()
    expect(downloadLabel({ state: 'unavailable', reason: 'x' })).toBeNull()
  })

  it('the SSIM and LPIPS button says that likeness is being scored', () => {
    const a = scoreAction({ job, reference: { kind: 'column', col: 0 }, scores: { entries: [], pureA: null, blocked: null, setupProblem: null, sweepServerVersion: null }, hasEntry: false, busy: false, sweepRunning: false, connected: true, likenessRunning: true })
    expect(a.disabled).toContain('likeness')
  })
})
