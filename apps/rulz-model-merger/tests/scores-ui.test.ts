import { describe, expect, it } from 'vitest'
import type { GridJob } from '@shared/grid'
import { parseScoreLine, parseScoreSummary } from '../src/main/grid/scoreScripts'
import { PURE_A_NAME, isReferenceCell, referenceKey, referenceProblem, type GridScores, type ScoreEntry } from '@shared/scores'
import {
  CHART_BOX,
  cellIndexMap,
  cellScoreText,
  choiceReference,
  entryFor,
  formatScore,
  hasLpips,
  jobText,
  PURE_A_NOTE,
  layoutSeries,
  lineSegments,
  LPIPS_INSTALL_HELP,
  lpipsAbsentText,
  pageSeries,
  referenceOptions,
  scoreAction,
  segmentPath,
  seriesForRow,
  serverNote,
  sharedRange,
  tickIndexes,
  tickText
} from '../src/renderer/src/lib/scores'
import { multAxis, ratioAxis } from './scores-helpers'

const job = (over: Partial<GridJob['request']> = {}, cellsOf = 3): GridJob => {
  const axis = over.axis ?? ratioAxis([0.8, 0.2, 0.5])
  const rows = over.axisY ? over.axisY.values.length * (over.prompts?.length ?? 2) : (over.prompts?.length ?? 2)
  const cells: GridJob['cells'] = []
  for (let row = 0; row < rows; row++) for (let col = 0; col < axis.values.length; col++) cells.push({ col, row, status: 'done', file: `c${col}-r${row}.png`, error: null, seconds: 1 })
  void cellsOf
  return {
    id: 'g1',
    request: { recipe: { kind: 'diffusion', mode: 'weighted', a: 'a', b: 'b', c: null, ratio: 0.5, multiplier: 1, blockNode: null, blocks: {}, clip: 'merge', vae: 'a', weightDtype: 'default', outputName: 'x', loras: [] }, axis, prompts: ['one', 'two'], seed: 1, templatePath: 't', ...over },
    templateName: 't',
    status: 'done',
    serverUrl: 'http://127.0.0.1:8188',
    own: true,
    createdAt: 1,
    finishedAt: 2,
    cells,
    progress: null,
    error: null
  }
}

const entryOf = (j: GridJob, over: Partial<ScoreEntry> = {}): ScoreEntry => ({
  reference: { kind: 'column', col: 0 },
  ssim: j.cells.map((_, i) => 1 - i / 20),
  lpips: j.cells.map((_, i) => i / 20),
  lpipsAbsent: null,
  notes: [],
  createdAt: 1,
  ...over
})

describe('references', () => {
  it('lists none, every column by its label, and Model A alone', () => {
    const o = referenceOptions(job())
    expect(o.map((x) => x.key)).toEqual(['none', 'col:0', 'col:1', 'col:2', 'pureA'])
    expect(o[1].label).toContain('Ratio 0.8')
    expect(o[4].label).toBe('Model A alone')
    expect(PURE_A_NOTE).toBe('Model A without the merge and its LoRAs. LoRAs inside your workflow stay on, as in the sweep. With int8 files even a mix of 100% model A scores a little under 1.0, because ComfyUI rounds merged weights again.')
  })

  it('does not offer Model A alone for a Model file sweep', () => {
    const j = job({ axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a.safetensors', 'b.safetensors'] } })
    expect(referenceOptions(j).map((x) => x.key)).toEqual(['none', 'col:0', 'col:1'])
    expect(referenceProblem(j.request, { kind: 'pureA' })).toContain('Model file')
    expect(choiceReference(j, 'pureA')).toBeNull()
  })

  it('reads a choice back, and refuses what the grid does not have', () => {
    const j = job()
    expect(choiceReference(j, 'col:2')).toEqual({ kind: 'column', col: 2 })
    expect(choiceReference(j, 'col:3')).toBeNull()
    expect(choiceReference(j, 'none')).toBeNull()
    expect(choiceReference(j, undefined)).toBeNull()
    expect(choiceReference(j, 'col:x')).toBeNull()
    expect(referenceKey({ kind: 'column', col: 2 })).toBe('col:2')
    expect(PURE_A_NAME.test('ref-a-p3.png')).toBe(true)
    expect(PURE_A_NAME.test('../ref-a-p3.png')).toBe(false)
    expect(PURE_A_NAME.test('ref-a-new-p3.png')).toBe(false)
  })

  it('finds the saved entry of a reference', () => {
    const j = job()
    const scores: GridScores = { entries: [entryOf(j)], pureA: null, blocked: null, setupProblem: null, sweepServerVersion: null }
    expect(entryFor(scores, { kind: 'column', col: 0 })).toBe(scores.entries[0])
    expect(entryFor(scores, { kind: 'column', col: 1 })).toBeNull()
    expect(entryFor(undefined, { kind: 'column', col: 0 })).toBeNull()
  })
})

describe('numbers under a cell', () => {
  it('shows SSIM and LPIPS with three decimals, Reference for the reference column, and a dash for a gap', () => {
    const j = job()
    const map = cellIndexMap(j)
    const e = entryOf(j, { ssim: j.cells.map((_, i) => (i === 4 ? null : 0.9521 + i / 1000)), lpips: j.cells.map(() => 0.0749) })
    expect(cellScoreText(e, map, { col: 1, row: 0 })).toBe('SSIM 0.953 · LPIPS 0.075')
    expect(cellScoreText(e, map, { col: 0, row: 1 })).toBe('Reference')
    expect(cellScoreText(e, map, { col: 1, row: 1 })).toBe('SSIM – · LPIPS 0.075')
    expect(cellScoreText(null, map, { col: 1, row: 0 })).toBeNull()
    expect(formatScore(null)).toBe('–')
    expect(formatScore(Number.NaN)).toBe('–')
    expect(formatScore(1)).toBe('1.000')
  })

  it('leaves LPIPS out when it is absent', () => {
    const j = job()
    const e = entryOf(j, { lpips: j.cells.map(() => null), lpipsAbsent: { code: 'notInstalled', message: 'x' } })
    expect(hasLpips(e)).toBe(false)
    expect(cellScoreText(e, cellIndexMap(j), { col: 1, row: 0 })).toBe('SSIM 0.950')
    expect(isReferenceCell(e.reference, { col: 0, row: 3 })).toBe(true)
    expect(isReferenceCell({ kind: 'pureA' }, { col: 0, row: 3 })).toBe(false)
  })

  it('names the reason LPIPS is missing', () => {
    expect(lpipsAbsentText({ code: 'notInstalled', message: 'x' })).toContain('not installed')
    expect(lpipsAbsentText({ code: 'notInstalled', message: 'x' })).not.toMatch(/quantize/i)
    expect(lpipsAbsentText({ code: 'noWeights', message: 'x' })).toContain('233 MB')
    expect(lpipsAbsentText({ code: 'noWeights', message: 'x' })).not.toMatch(/quantize/i)
    expect(LPIPS_INSTALL_HELP).toContain('own folder')
    expect(LPIPS_INSTALL_HELP).toContain('233 MB')
    expect(lpipsAbsentText({ code: 'other', message: 'boom' })).toContain('boom')
    expect(lpipsAbsentText(null)).toBeNull()
  })

  it('notes a different server or ComfyUI version for Model A alone', () => {
    const j = job()
    const r = { files: ['ref-a-p0.png'], serverUrl: j.serverUrl, serverVersion: '0.46', renderedAt: 1 }
    expect(serverNote(j, r, '0.46')).toBeNull()
    expect(serverNote(j, r, null)).toBeNull()
    expect(serverNote(j, { ...r, serverUrl: 'http://other:8188' }, '0.46')).toContain('another server')
    expect(serverNote(j, { ...r, serverVersion: '0.47' }, '0.46')).toContain('another ComfyUI version')
    expect(serverNote(j, undefined, '0.46')).toBeNull()
  })
})

describe('the button', () => {
  const base = (j: GridJob, over: Partial<Parameters<typeof scoreAction>[0]> = {}): Parameters<typeof scoreAction>[0] => ({
    job: j,
    reference: { kind: 'column', col: 0 },
    scores: { entries: [], pureA: null, blocked: null, setupProblem: null, sweepServerVersion: null },
    hasEntry: false,
    busy: false,
    sweepRunning: false,
    connected: false,
    ...over
  })

  it('says how many images Model A alone renders, and that it uses the GPU, and a column needs no server', () => {
    const j = job()
    expect(scoreAction(base(j))).toMatchObject({ label: 'Score images', disabled: null, note: null })
    const a = scoreAction(base(j, { reference: { kind: 'pureA' }, connected: true }))
    expect(a.label).toBe('Render 2 images and score')
    expect(a.note).toContain('GPU')
    expect(a.disabled).toBeNull()
    expect(scoreAction(base(j, { reference: { kind: 'pureA' } })).disabled).toContain('connected ComfyUI server')
  })

  it('offers a second try and a re-render once the images are kept', () => {
    const j = job()
    const scores: GridScores = { entries: [], pureA: { files: ['ref-a-p0.png', 'ref-a-p1.png'], serverUrl: 'u', serverVersion: null, renderedAt: 1 }, blocked: null, setupProblem: null, sweepServerVersion: null }
    const a = scoreAction(base(j, { reference: { kind: 'pureA' }, scores, hasEntry: true }))
    expect(a).toMatchObject({ label: 'Score again', canRerender: true, note: null, disabled: null })
  })

  it('says why it is off', () => {
    const j = job()
    expect(scoreAction(base(j, { sweepRunning: true, reference: { kind: 'pureA' }, connected: true })).disabled).toContain('sweep is running')
    expect(scoreAction(base(j, { busy: true })).disabled).toContain('Wait for them')
    expect(scoreAction(base(j, { scores: { entries: [], pureA: null, blocked: 'newer', setupProblem: null, sweepServerVersion: null } })).disabled).toBe('newer')
    expect(scoreAction(base(j, { scores: { entries: [], pureA: null, blocked: null, setupProblem: 'no python', sweepServerVersion: null } })).disabled).toBe('no python')
    expect(scoreAction(base(j, { scores: undefined })).disabled).toBe('Loading.')
  })

  it('12: a column reference or kept images only use the CPU, so a running sweep does not stop them; a render does', () => {
    const j = job()
    expect(scoreAction(base(j, { sweepRunning: true })).disabled).toBeNull()
    const scores: GridScores = { entries: [], pureA: { files: ['ref-a-p0.png', 'ref-a-p1.png'], serverUrl: 'u', serverVersion: null, renderedAt: 1 }, blocked: null, setupProblem: null, sweepServerVersion: null }
    const kept = scoreAction(base(j, { reference: { kind: 'pureA' }, scores, sweepRunning: true, connected: true }))
    expect(kept.disabled).toBeNull()
    expect(kept.rerenderDisabled).toContain('sweep is running')
    expect(scoreAction(base(j, { reference: { kind: 'pureA' }, scores, connected: true })).rerenderDisabled).toBeNull()
  })

  it('words the progress', () => {
    const s = { gridId: 'g', reference: { kind: 'pureA' as const }, phase: 'rendering' as const, done: 1, total: 2, status: 'running' as const, error: null }
    expect(jobText(s)).toBe('Rendering image 2 of 2')
    expect(jobText({ ...s, phase: 'scoring', done: 12, total: 36 })).toBe('Scoring 12 of 36 cells')
  })
})

describe('chart geometry', () => {
  it('puts unsorted values at their true numeric position', () => {
    const j = job({ axis: ratioAxis([0.8, 0.2, 0.5, 0.9]) })
    const e = entryOf(j)
    const pts = seriesForRow(j, e, cellIndexMap(j), 0, 'ssim')
    expect(pts.map((p) => p.x)).toEqual([0.2, 0.5, 0.8, 0.9])
    expect(pts.map((p) => p.col)).toEqual([1, 2, 0, 3])
    const range = { min: 0, max: 1 }
    const plot = layoutSeries(pts, range)
    const w = CHART_BOX.width - CHART_BOX.left - CHART_BOX.right
    expect(plot[0].px).toBeCloseTo(CHART_BOX.left)
    expect(plot[3].px).toBeCloseTo(CHART_BOX.left + w)
    // unevenly spaced: 0.5 sits 3/7 of the way from 0.2 to 0.9
    expect(plot[1].px).toBeCloseTo(CHART_BOX.left + (3 / 7) * w)
  })

  it('puts a higher score higher on the chart and a flat series in the middle', () => {
    const pts = [
      { col: 0, x: 1, value: 1, label: 'a' },
      { col: 1, x: 2, value: 0, label: 'b' }
    ]
    const plot = layoutSeries(pts, { min: 0, max: 1 })
    expect(plot[0].py as number).toBeLessThan(plot[1].py as number)
    const one = layoutSeries([pts[0]], { min: 0, max: 1 })
    expect(one[0].px).toBeCloseTo(CHART_BOX.left + (CHART_BOX.width - CHART_BOX.left - CHART_BOX.right) / 2)
  })

  it('leaves a gap where a score is missing', () => {
    const pts = [1, 2, 3, 4, 5].map((x, i) => ({ col: i, x, value: i === 2 ? null : 0.5 + i / 10, label: String(x) }))
    const plot = layoutSeries(pts, { min: 0, max: 1 })
    const segs = lineSegments(plot)
    expect(segs.map((s) => s.map((p) => p.col))).toEqual([[0, 1], [3, 4]])
    expect(segmentPath(segs[0])).toMatch(/^M[\d.]+ [\d.]+ L[\d.]+ [\d.]+$/)
    expect(lineSegments(layoutSeries(pts.map((p) => ({ ...p, value: null })), { min: 0, max: 1 }))).toEqual([])
  })

  it('shares one y range over all the charts, a little wider than the data', () => {
    const a = [{ col: 0, x: 0, value: 0.9, label: '' }]
    const b = [{ col: 0, x: 0, value: 0.5, label: '' }, { col: 1, x: 1, value: null, label: '' }]
    const r = sharedRange([a, b], 'ssim') as { min: number; max: number }
    expect(r.min).toBeLessThan(0.5)
    expect(r.max).toBeGreaterThan(0.9)
    expect(sharedRange([[{ col: 0, x: 0, value: null, label: '' }]], 'ssim')).toBeNull()
    const one = (value: number) => [[{ col: 0, x: 0, value, label: '' }]]
    // Never past identical: SSIM 1 at the top, LPIPS 0 at the bottom.
    const flat = sharedRange(one(1), 'ssim') as { min: number; max: number }
    expect(flat.max).toBe(1)
    expect(flat.min).toBeLessThan(1)
    const flatL = sharedRange(one(0), 'lpips') as { min: number; max: number }
    expect(flatL.min).toBe(0)
    expect(flatL.max).toBeGreaterThan(0)
  })

  it('makes one series per row of the page shown', () => {
    const j = job({ axisY: multAxis([0.5, 1, 1.5]), prompts: ['one', 'two'] })
    const e = entryOf(j)
    const p0 = pageSeries(j, e, 0, 'ssim')
    const p1 = pageSeries(j, e, 1, 'lpips')
    expect(p0.rows).toEqual([0, 1, 2])
    expect(p1.rows).toEqual([3, 4, 5])
    expect(p0.series).toHaveLength(3)
    expect(p0.range).not.toBeNull()
  })

  it('a Model file sweep has categories in column order', () => {
    const j = job({ axis: { kind: 'modelFile', loraIndex: null, values: [0, 1, 2], models: ['z.safetensors', 'a.safetensors', 'm.safetensors'] } })
    const pts = seriesForRow(j, entryOf(j), cellIndexMap(j), 0, 'ssim')
    expect(pts.map((p) => p.col)).toEqual([0, 1, 2])
    expect(pts.map((p) => p.x)).toEqual([0, 1, 2])
    expect(pts.map((p) => p.label)).toEqual(['z', 'a', 'm'])
    expect(tickText('modelFile', pts[1])).toBe('2')
    expect(tickText('ratio', { col: 0, x: 0.25, value: 0, label: '' })).toBe('0.25')
  })

  it('thins the tick labels when they would collide', () => {
    const pts = Array.from({ length: 8 }, (_, i) => ({ col: i, x: i, value: 0.5, label: '' }))
    const plot = layoutSeries(pts, { min: 0, max: 1 })
    const ticks = tickIndexes(plot)
    expect(ticks[0]).toBe(0)
    expect(ticks.length).toBeLessThan(8)
    for (let i = 1; i < ticks.length; i++) expect(plot[ticks[i]].px - plot[ticks[i - 1]].px).toBeGreaterThanOrEqual(34)
    expect(tickIndexes(layoutSeries(pts.slice(0, 3), { min: 0, max: 1 }))).toEqual([0, 1, 2])
  })
})

describe('what the script prints', () => {
  it('reads its lines', () => {
    // the process markers of the WSL days are not lines of the script any more
    expect(parseScoreLine('RULZ_PID=42', 3)).toBeNull()
    expect(parseScoreLine('RULZ_START=777', 3)).toBeNull()
    expect(parseScoreLine('RULZ_PROGRESS=2/3', 3)).toEqual({ type: 'progress', done: 2, total: 3 })
    expect(parseScoreLine('RULZ_ERR=boom', 3)).toEqual({ type: 'error', message: 'boom' })
    expect(parseScoreLine('FutureWarning: pynvml', 3)).toBeNull()
    expect(parseScoreLine('RULZ_PROGRESS=x', 3)).toBeNull()
  })

  it('checks the result: length, numbers, reasons', () => {
    const ok = JSON.stringify({ ssim: [1, null, 0.5], lpips: [0, null, 0.2], lpipsAbsent: null, notes: ['n'] })
    expect(parseScoreSummary(ok, 3)).toEqual({ ssim: [1, null, 0.5], lpips: [0, null, 0.2], lpipsAbsent: null, notes: ['n'] })
    expect(parseScoreSummary(ok, 4)).toBeNull()
    expect(parseScoreSummary('nope', 3)).toBeNull()
    expect(parseScoreSummary(JSON.stringify({ ssim: [1, 'x', 0.5], lpips: null, notes: [] }), 3)).toBeNull()
    expect(parseScoreSummary(JSON.stringify({ ssim: [1, 1, 1], lpips: null, lpipsAbsent: { code: 'weird', message: 'x' }, notes: [] }), 3)).toBeNull()
    const absent = parseScoreSummary(JSON.stringify({ ssim: [1, 1, 1], lpips: null, lpipsAbsent: { code: 'notInstalled', message: 'lpips not available' }, notes: [] }), 3)
    expect(absent?.lpips).toBeNull()
    expect(absent?.lpipsAbsent?.code).toBe('notInstalled')
    // no reason given: one is added, so the page can say why
    expect(parseScoreSummary(JSON.stringify({ ssim: [1, 1, 1], lpips: null, notes: [] }), 3)?.lpipsAbsent?.code).toBe('other')
  })
})
