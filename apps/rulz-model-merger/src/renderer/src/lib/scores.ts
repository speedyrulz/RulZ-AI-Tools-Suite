// Pure helpers for the scores on the Results page (no React, no IPC): what can be compared with, the numbers under a cell,
// the texts, and the geometry of the small charts.
import { axisLabel, gridPageCount, gridRowParts, isFileAxis, type GridAxisKind, type GridCellRef, type GridJob } from '@shared/grid'
import { isReferenceCell, referenceKey, referenceProblem, referenceRenderProblem, type GridScores, type LpipsAbsent, type PureARender, type ScoreEntry, type ScoreJobState, type ScoreReference } from '@shared/scores'
import { columnLabel, pageRows } from './results'

export type Measure = 'ssim' | 'lpips'

export const SCORE_HELP = 'SSIM 1.0 means identical, lower means more different. LPIPS 0 means identical, higher means more different.'

/** The value of the compare select: 'none', 'col:3' or 'pureA'. */
export type ReferenceChoice = string

export const NO_REFERENCE: ReferenceChoice = 'none'

/** Under the Model A alone choice. */
export const PURE_A_NOTE = 'Model A without the merge and its LoRAs. LoRAs inside your workflow stay on, as in the sweep. With int8 files even a mix of 100% model A scores a little under 1.0, because ComfyUI rounds merged weights again.'

export interface ReferenceOption {
  key: ReferenceChoice
  label: string
}

/** None, every column by its label, and Model A alone (not for a Model file sweep). */
export function referenceOptions(job: GridJob): ReferenceOption[] {
  const out: ReferenceOption[] = [{ key: NO_REFERENCE, label: 'None' }]
  job.request.axis.values.forEach((_, c) => out.push({ key: referenceKey({ kind: 'column', col: c }), label: `Column ${c + 1}: ${columnLabel(job, c)}` }))
  if (referenceProblem(job.request, { kind: 'pureA' }) === null) out.push({ key: 'pureA', label: 'Model A alone' })
  return out
}

/** The reference a choice stands for; null for none or a choice this grid does not have. */
export function choiceReference(job: GridJob, choice: ReferenceChoice | undefined): ScoreReference | null {
  if (!choice || choice === NO_REFERENCE) return null
  const ref: ScoreReference | null = choice === 'pureA' ? { kind: 'pureA' } : /^col:\d+$/.test(choice) ? { kind: 'column', col: Number(choice.slice(4)) } : null
  return ref && referenceProblem(job.request, ref) === null ? ref : null
}

export function entryFor(scores: GridScores | undefined, ref: ScoreReference | null): ScoreEntry | null {
  if (!scores || !ref) return null
  const key = referenceKey(ref)
  return scores.entries.find((e) => referenceKey(e.reference) === key) ?? null
}

/** Position of every cell in job.cells, by "col/row" (the order the scores are stored in). */
export function cellIndexMap(job: GridJob): Map<string, number> {
  const m = new Map<string, number>()
  job.cells.forEach((c, i) => m.set(`${c.col}/${c.row}`, i))
  return m
}

export function scoreAt(entry: ScoreEntry, map: Map<string, number>, cell: GridCellRef, measure: Measure): number | null {
  const i = map.get(`${cell.col}/${cell.row}`)
  if (i === undefined) return null
  const v = (measure === 'ssim' ? entry.ssim : entry.lpips)[i]
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}

/** Three decimals, or a dash where there is no score. */
export function formatScore(v: number | null | undefined): string {
  return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(3) : '–'
}

/** "SSIM 0.952" and, when LPIPS exists, " · LPIPS 0.075". Reference cells of a column say "Reference". Null: nothing to show. */
export function cellScoreText(entry: ScoreEntry | null, map: Map<string, number>, cell: GridCellRef): string | null {
  if (!entry) return null
  if (isReferenceCell(entry.reference, cell)) return 'Reference'
  const parts = [`SSIM ${formatScore(scoreAt(entry, map, cell, 'ssim'))}`]
  if (hasLpips(entry)) parts.push(`LPIPS ${formatScore(scoreAt(entry, map, cell, 'lpips'))}`)
  return parts.join(' · ')
}

export function hasLpips(entry: ScoreEntry | null): boolean {
  return !!entry && entry.lpipsAbsent === null && entry.lpips.some((v) => v !== null)
}

/** What the Install LPIPS button does, said before it is pressed. */
export const LPIPS_INSTALL_HELP =
  'Install LPIPS to add it. It goes into the app’s own folder, never into ComfyUI’s. The first time it runs, it downloads its weights (about 233 MB).'

/** LPIPS was installed after these scores were made. */
export const LPIPS_INSTALLED_TEXT = 'LPIPS is installed now. Score again to add it.'

/** Why LPIPS is missing, in words the user can act on. */
export function lpipsAbsentText(a: LpipsAbsent | null): string | null {
  if (!a) return null
  if (a.code === 'notInstalled') return 'LPIPS is not installed, so only SSIM is shown.'
  if (a.code === 'noWeights') return 'The LPIPS weights are not downloaded, so only SSIM is shown. They are downloaded (233 MB) the first time LPIPS runs after the Install LPIPS button was used.'
  return `LPIPS could not be used, so only SSIM is shown: ${a.message}`
}

/** A note when Model A alone was rendered on another server or ComfyUI version than the sweep, or null. */
export function serverNote(job: GridJob, render: PureARender | undefined | null, sweepVersion: string | null | undefined): string | null {
  if (!render) return null
  // Model A alone of a two-card sweep was made on the card of each page, on two servers: its note names the cards instead.
  if (render.cards) return null
  const url = render.serverUrl !== job.serverUrl
  const version = !!render.serverVersion && !!sweepVersion && render.serverVersion !== sweepVersion
  if (!url && !version) return null
  return `Model A alone was rendered on ${url ? 'another server' : 'another ComfyUI version'} than this sweep, so small differences can come from that.`
}

// ---- the action button ----

export interface ScoreAction {
  /** Button text. */
  label: string
  /** Why the button is off, or null. */
  disabled: string | null
  /** An extra line under the control (Model A alone: that it uses the GPU), or null. */
  note: string | null
  /** Pure A: render again (an explicit second button), only when images are kept. */
  canRerender: boolean
  /** Why "Render again" is off, or null (it renders, so a sweep running blocks it; scoring a kept image does not). */
  rerenderDisabled: string | null
}

export interface ScoreActionInput {
  job: GridJob
  reference: ScoreReference
  scores: GridScores | undefined
  hasEntry: boolean
  /** A scoring or render job is running (any grid). */
  busy: boolean
  /** A sweep is running. */
  sweepRunning: boolean
  /** A grid is being scored for likeness. */
  likenessRunning?: boolean
  /** ComfyUI is reachable and this app may queue on it. */
  connected: boolean
}

export function scoreAction(i: ScoreActionInput): ScoreAction {
  const pages = gridPageCount(i.job.request)
  const kept = i.reference.kind === 'pureA' && !!i.scores?.pureA
  const render = i.reference.kind === 'pureA' && !kept
  const label = render ? `Render ${pages} ${pages === 1 ? 'image' : 'images'} and score` : i.hasEntry ? 'Score again' : 'Score images'
  let disabled: string | null = null
  if (!i.scores) disabled = 'Loading.'
  else if (i.scores.blocked) disabled = i.scores.blocked
  else if (i.scores.setupProblem) disabled = i.scores.setupProblem
  else if (i.busy) disabled = 'Scores are being made for a grid. Wait for them to finish or cancel them first.'
  else if (i.likenessRunning) disabled = 'The likeness of a grid is being scored. Wait for it to finish or cancel it first.'
  else if (render && referenceRenderProblem(i.job.request)) disabled = referenceRenderProblem(i.job.request)
  else if (render && i.sweepRunning) disabled = 'A sweep is running. Wait for it to finish first.'
  else if (render && !i.connected) disabled = 'Model A alone needs a connected ComfyUI server (and its shared queue accepted, for a server the app did not start).'
  const note = render && !referenceRenderProblem(i.job.request) ? 'This renders on the connected ComfyUI server’s GPU, one image per page. Nothing renders until you click.' : null
  // Scoring against a column or a kept image uses only the CPU, so it may run beside a sweep; a render may not.
  const rerenderDisabled = !kept ? null : disabled ?? referenceRenderProblem(i.job.request) ?? (i.sweepRunning ? 'A sweep is running. Wait for it to finish first.' : !i.connected ? 'Model A alone needs a connected ComfyUI server (and its shared queue accepted, for a server the app did not start).' : null)
  return { label, disabled, note, canRerender: kept, rerenderDisabled }
}

/** "Rendering image 2 of 4" / "Scoring 12 of 36 cells" (cells without an image count as done at once). */
export function jobText(s: ScoreJobState): string {
  if (s.phase === 'rendering') return `Rendering image ${Math.min(s.done + 1, s.total)} of ${s.total}`
  return `Scoring ${s.done} of ${s.total} cells`
}

// ---- charts ----

export interface ChartPoint {
  col: number
  /** The swept value (a column number for a sweep over files). */
  x: number
  value: number | null
  label: string
}

/** The points of one row, in the order of x (values may be unsorted or unevenly spaced). Sweeps over files keep column order. */
export function seriesForRow(job: GridJob, entry: ScoreEntry, map: Map<string, number>, row: number, measure: Measure): ChartPoint[] {
  const axis = job.request.axis
  const pts = axis.values.map<ChartPoint>((x, col) => ({
    col,
    x: isFileAxis(axis.kind) ? col : x,
    value: scoreAt(entry, map, { col, row }, measure),
    label: axisLabel(axis, job.request.recipe, x)
  }))
  return isFileAxis(axis.kind) ? pts : pts.sort((a, b) => a.x - b.x || a.col - b.col)
}

/** One y range for all charts of a page: the smallest and largest score, widened a little but never past identical (SSIM 1,
 *  LPIPS 0), so the labels never show a score that cannot exist. */
export function sharedRange(series: ChartPoint[][], measure: Measure): { min: number; max: number } | null {
  let lo = Infinity
  let hi = -Infinity
  for (const s of series) {
    for (const p of s) {
      if (p.value === null) continue
      lo = Math.min(lo, p.value)
      hi = Math.max(hi, p.value)
    }
  }
  if (!Number.isFinite(lo)) return null
  const pad = hi - lo < 1e-6 ? 0.005 : (hi - lo) * 0.05
  return measure === 'ssim' ? { min: lo - pad, max: Math.min(1, hi + pad) } : { min: Math.max(0, lo - pad), max: hi + pad }
}

export interface ChartBox {
  width: number
  height: number
  left: number
  right: number
  top: number
  bottom: number
}

export const CHART_BOX: ChartBox = { width: 280, height: 132, left: 46, right: 12, top: 10, bottom: 26 }

export interface PlotPoint extends ChartPoint {
  px: number
  /** null where there is no score. */
  py: number | null
}

/** Positions in the plot area: x at its true numeric position, y on the shared range (high scores at the top). */
export function layoutSeries(points: ChartPoint[], range: { min: number; max: number }, box: ChartBox = CHART_BOX): PlotPoint[] {
  const w = box.width - box.left - box.right
  const h = box.height - box.top - box.bottom
  const xs = points.map((p) => p.x)
  const lo = Math.min(...xs)
  const hi = Math.max(...xs)
  const span = hi - lo
  return points.map((p) => ({
    ...p,
    px: box.left + (span === 0 ? w / 2 : ((p.x - lo) / span) * w),
    py: p.value === null ? null : box.top + (1 - (p.value - range.min) / (range.max - range.min)) * h
  }))
}

/** Runs of neighbouring points that have a score: a missing score leaves a gap in the line. */
export function lineSegments(points: PlotPoint[]): PlotPoint[][] {
  const out: PlotPoint[][] = []
  let run: PlotPoint[] = []
  for (const p of points) {
    if (p.py === null) {
      if (run.length) out.push(run)
      run = []
    } else run.push(p)
  }
  if (run.length) out.push(run)
  return out
}

export function segmentPath(seg: PlotPoint[]): string {
  return seg.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.px.toFixed(1)} ${(p.py as number).toFixed(1)}`).join(' ')
}

/** Tick labels that fit: every point's value when there is room, else every n-th (at least `minGap` pixels apart). */
export function tickIndexes(points: PlotPoint[], minGap = 34): number[] {
  const out: number[] = []
  let lastX = -Infinity
  points.forEach((p, i) => {
    if (p.px - lastX >= minGap) {
      out.push(i)
      lastX = p.px
    }
  })
  return out
}

export function tickText(axisKind: GridAxisKind, p: ChartPoint): string {
  // There is no room for the file's name, and a number alone would read as its epoch.
  if (axisKind === 'loraFile') return `Col ${p.col + 1}`
  return axisKind === 'modelFile' ? String(p.col + 1) : String(Math.round(p.x * 10000) / 10000)
}

/** The rows of the page shown, with their series for a measure; one range over all of them. */
export function pageSeries(job: GridJob, entry: ScoreEntry, page: number, measure: Measure): { rows: number[]; series: ChartPoint[][]; range: { min: number; max: number } | null } {
  const map = cellIndexMap(job)
  const rows = pageRows(job, page)
  const series = rows.map((r) => seriesForRow(job, entry, map, r, measure))
  return { rows, series, range: sharedRange(series, measure) }
}

/** "Row 2" within the page (a chart's name needs the row's place). */
export function chartName(job: GridJob, row: number, measure: Measure): string {
  const { yi } = gridRowParts(job.request, row)
  const kind = job.request.axis.kind
  const against = kind === 'modelFile' ? 'the model file' : kind === 'loraFile' ? 'the LoRA file' : 'the swept value'
  return `${measure === 'ssim' ? 'SSIM' : 'LPIPS'} against ${against}, ${job.request.axisY ? `row ${yi + 1}` : `row ${row + 1}`}`
}
