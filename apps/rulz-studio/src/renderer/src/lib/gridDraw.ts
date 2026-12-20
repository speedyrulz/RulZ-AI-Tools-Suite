import { counted, type LikenessResult } from '@shared/likeness'
import type { TestStatus } from '@shared/types'
import {
  GRID_COLORS,
  GRID_FONT,
  GRID_METRICS,
  cellX,
  cellY,
  ellipsize,
  gridHeader,
  layoutGrid,
  rowY,
  wrapLabel,
  type GridLayout
} from './grid'
import { answerHeaderLine, columnAverageOptions, scoreLineOptions, scoresFit } from './likeness'

// Draws the labelled grid picture of a test on a canvas and returns it as PNG bytes. The layout is in grid.ts.

type Canvas2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D
type AnyCanvas = HTMLCanvasElement | OffscreenCanvas

export interface GridDrawOptions {
  recipeLabel: string
  /** library.mediaUrl: the full picture of a cell. */
  mediaUrl: (itemId: string) => string
  /** Pause before a picture that failed to load is tried again, in ms (default 400). */
  retryDelayMs?: number
  /** The likeness scores of the test: a line under each picture, the average under each column label, and the answer in
   *  the header band. Without them the picture is drawn as it always was. */
  scores?: LikenessResult
}

/** A picture that is done is tried this many times (the first try and two more) before the grid is given up. */
export const LOAD_TRIES = 3

/** Thrown when a picture that is done could not be loaded: the grid must not be saved with a hole where it belongs. */
export class GridLoadError extends Error {
  constructor(readonly failed: number) {
    super(
      `${failed === 1 ? '1 picture' : `${failed} pictures`} of the test could not be loaded, so the grid was not saved. ` +
        'Try Draw grid again in a moment.'
    )
    this.name = 'GridLoadError'
  }
}

/** Calls `load` up to `tries` times, waiting `delayMs` between tries; the last error is thrown. */
export async function loadWithRetry<T>(load: () => Promise<T>, tries: number, delayMs: number): Promise<T> {
  let lastError: unknown
  for (let attempt = 0; attempt < tries; attempt++) {
    if (attempt > 0 && delayMs > 0) await new Promise((r) => setTimeout(r, delayMs))
    try {
      return await load()
    } catch (e) {
      lastError = e
    }
  }
  throw lastError
}

/** How many cell pictures load at once (each is decoded, drawn and released before the next). */
const LOAD_AT_ONCE = 4

function makeCanvas(width: number, height: number): AnyCanvas {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(width, height)
  const c = document.createElement('canvas')
  c.width = width
  c.height = height
  return c
}

async function canvasToPng(canvas: AnyCanvas): Promise<Uint8Array> {
  const blob =
    'convertToBlob' in canvas
      ? await canvas.convertToBlob({ type: 'image/png' })
      : await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'))
  if (!blob) throw new Error('The grid picture could not be saved as a PNG')
  return new Uint8Array(await blob.arrayBuffer())
}

/** The size a picture of bw x bh is drawn at inside a w x h cell (fit inside, shape kept). */
export function fitSize(bw: number, bh: number, w: number, h: number): { w: number; h: number } {
  const k = Math.min(w / bw, h / bh)
  return { w: Math.max(1, Math.round(bw * k)), h: Math.max(1, Math.round(bh * k)) }
}

/** Width and height from the header of a PNG (the pictures ComfyUI makes), or null for any other format. */
export async function pngSize(blob: Blob): Promise<{ w: number; h: number } | null> {
  const head = new DataView(await blob.slice(0, 24).arrayBuffer())
  if (head.byteLength < 24 || head.getUint32(0) !== 0x89504e47 || head.getUint32(4) !== 0x0d0a1a0a || head.getUint32(12) !== 0x49484452) {
    return null
  }
  const w = head.getUint32(16)
  const h = head.getUint32(20)
  return w > 0 && h > 0 ? { w, h } : null
}

/** Loads a cell picture. With the cell size it is decoded at the size it is drawn at, not at its full size. */
export async function loadBitmap(url: string, cell?: { w: number; h: number }): Promise<ImageBitmap> {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`Picture not found (${res.status})`)
  const blob = await res.blob()
  if (cell) {
    try {
      const size = await pngSize(blob)
      if (size) {
        const to = fitSize(size.w, size.h, cell.w, cell.h)
        // only ever smaller: a picture that is smaller than its cell is drawn up from its own pixels as before
        if (to.w < size.w || to.h < size.h) {
          return await createImageBitmap(blob, { resizeWidth: to.w, resizeHeight: to.h, resizeQuality: 'high' })
        }
      }
    } catch {
      // the resize options are not supported here: decode at full size as before
    }
  }
  return createImageBitmap(blob)
}

function font(size: number, weight = 400): string {
  return `${weight} ${size}px ${GRID_FONT}`
}

function drawBand(ctx: Canvas2D, layout: GridLayout, title: string, lines: string[]): void {
  const m = GRID_METRICS
  ctx.fillStyle = GRID_COLORS.panel
  ctx.fillRect(0, 0, layout.width, layout.headerH)
  ctx.fillStyle = GRID_COLORS.border
  ctx.fillRect(0, layout.headerH - 1, layout.width, 1)
  ctx.textBaseline = 'alphabetic'
  const room = layout.width - m.pad * 2
  ctx.font = font(m.titleSize, 600)
  const measureTitle = (s: string): number => ctx.measureText(s).width
  ctx.fillStyle = GRID_COLORS.text
  ctx.fillText(measureTitle(title) > room ? ellipsize(title, room, measureTitle) : title, m.pad, m.pad + m.titleSize)
  ctx.font = font(m.detailSize)
  const measure = (s: string): number => ctx.measureText(s).width
  ctx.fillStyle = GRID_COLORS.muted
  lines.forEach((line, i) => {
    const text = measure(line) > room ? ellipsize(line, room, measure) : line
    ctx.fillText(text, m.pad, m.pad + m.titleLine + (i + 1) * m.detailLine - 6)
  })
}

function drawLabels(ctx: Canvas2D, layout: GridLayout, cols: string[], rows: string[]): void {
  const m = GRID_METRICS
  ctx.font = font(m.labelSize, 500)
  ctx.fillStyle = GRID_COLORS.text
  ctx.textBaseline = 'alphabetic'
  const measure = (s: string): number => ctx.measureText(s).width
  cols.forEach((label, c) => {
    const lines = wrapLabel(label, layout.cellW, m.colLabelLines, measure)
    ctx.textAlign = 'center'
    const top = layout.headerH + 8
    lines.forEach((line, i) => ctx.fillText(line, cellX(layout, c) + layout.cellW / 2, top + (i + 1) * m.labelLine - 6))
  })
  ctx.textAlign = 'left'
  // crowded rows (hundreds of them) get fewer lines and a smaller font so a label stays inside its own row
  ctx.font = font(layout.rowLabelSize, 500)
  const line = layout.rowLabelLine
  const baseline = Math.min(6, Math.floor(line / 4))
  rows.forEach((label, r) => {
    const lines = wrapLabel(label, layout.rowLabelW - m.gap, layout.rowLabelLines, measure)
    const block = lines.length * line
    const top = rowY(layout, r) + Math.max(0, (layout.rowH - block) / 2)
    lines.forEach((text, i) => ctx.fillText(text, m.pad, top + (i + 1) * line - baseline))
  })
}

/** The first of the options that fits, or the shortest one cut short; '' when there are none. */
function fitText(options: string[], maxWidth: number, measure: (s: string) => number): string {
  for (const o of options) if (measure(o) <= maxWidth) return o
  const last = options[options.length - 1]
  return last === undefined ? '' : ellipsize(last, maxWidth, measure)
}

/** The average under each column label, and the scores under each picture (only when the layout kept room for them). */
function drawScores(ctx: Canvas2D, layout: GridLayout, status: TestStatus, scores: LikenessResult): void {
  if (layout.scoreH <= 0) return
  const m = GRID_METRICS
  const run = status.run
  const measure = (s: string): number => ctx.measureText(s).width
  ctx.textAlign = 'center'
  ctx.textBaseline = 'alphabetic'
  ctx.font = font(m.scoreSize, 500)
  ctx.fillStyle = GRID_COLORS.muted
  const room = layout.cellW - 4
  run.cols.forEach((_label, c) => {
    const text = fitText(columnAverageOptions(scores.columns[c]), room, measure)
    ctx.fillText(text, cellX(layout, c) + layout.cellW / 2, layout.headerH + 8 + m.colLabelLines * m.labelLine + m.avgLine - 8)
  })
  run.cells.forEach((cell, i) => {
    // only a cell that still has its picture gets a score line
    const st = status.cells[i]
    if (st?.state !== 'done' || !st.itemId) return
    const options = scoreLineOptions(scores.cells[i] ?? null, scores.secondFace)
    if (options.length === 0) return
    const noFace = options[0].startsWith('no face')
    ctx.fillStyle = noFace ? GRID_COLORS.faint : GRID_COLORS.text
    const text = fitText(options, room, measure)
    ctx.fillText(text, cellX(layout, cell.col) + layout.cellW / 2, cellY(layout, cell.row) + layout.cellH + m.scoreLine - 7)
  })
  ctx.textAlign = 'left'
}

/** A muted box with one word, for a cell that has no picture. */
function drawEmptyCell(ctx: Canvas2D, x: number, y: number, w: number, h: number, word: string, danger: boolean): void {
  ctx.fillStyle = GRID_COLORS.panel2
  ctx.fillRect(x, y, w, h)
  ctx.strokeStyle = GRID_COLORS.border
  ctx.lineWidth = 1
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1)
  const size = Math.max(10, Math.min(24, Math.floor(w / 6)))
  ctx.font = font(size, 500)
  ctx.fillStyle = danger ? GRID_COLORS.dangerText : GRID_COLORS.faint
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(word, x + w / 2, y + h / 2, w - 4)
  ctx.textAlign = 'left'
  ctx.textBaseline = 'alphabetic'
}

function drawPicture(ctx: Canvas2D, bmp: ImageBitmap, x: number, y: number, w: number, h: number): void {
  ctx.fillStyle = GRID_COLORS.panel2
  ctx.fillRect(x, y, w, h)
  // Fit inside the cell, keeping the picture's shape.
  const { w: dw, h: dh } = fitSize(bmp.width, bmp.height, w, h)
  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(bmp, x + Math.floor((w - dw) / 2), y + Math.floor((h - dh) / 2), dw, dh)
}

const WORDS: Record<string, string> = { failed: 'failed', cancelled: 'cancelled', gone: 'gone' }

/** Draws the whole picture and returns it as PNG bytes. Throws when no canvas can be made. */
export async function renderGridPng(status: TestStatus, opts: GridDrawOptions): Promise<Uint8Array> {
  const run = status.run
  const base = run.spec.base.values
  const header = gridHeader(run, opts.recipeLabel)
  const scores = scoresFit(run, opts.scores) ? opts.scores : undefined
  // the answer is one more line in the header band (it stays there even when the cells are too small for scores)
  if (scores) header.lines.push(answerHeaderLine(run, scores))
  const layout = layoutGrid({
    cols: run.cols.length,
    rows: run.rows.length,
    cellW: Number(base.width) || 1024,
    cellH: Number(base.height) || 1024,
    detailLines: header.lines.length,
    ...(scores ? { scores: true } : {})
  })
  const canvas = makeCanvas(layout.width, layout.height)
  const ctx = canvas.getContext('2d') as Canvas2D | null
  if (!ctx) throw new Error('This computer could not make a canvas for the grid picture')
  ctx.fillStyle = GRID_COLORS.bg
  ctx.fillRect(0, 0, layout.width, layout.height)
  drawBand(ctx, layout, header.title, header.lines)
  drawLabels(ctx, layout, run.cols, run.rows)
  if (scores) drawScores(ctx, layout, status, counted(run, scores).result)

  // Cells without a picture are drawn at once; the others load a few at a time.
  const jobs: (() => Promise<void>)[] = []
  let loadFailures = 0
  run.cells.forEach((cell, i) => {
    const st = status.cells[i]
    const x = cellX(layout, cell.col)
    const y = cellY(layout, cell.row)
    if (st?.state === 'done' && st.itemId) {
      const itemId = st.itemId
      jobs.push(async () => {
        try {
          const bmp = await loadWithRetry(() => loadBitmap(opts.mediaUrl(itemId), { w: layout.cellW, h: layout.cellH }), LOAD_TRIES, opts.retryDelayMs ?? 400)
          try {
            drawPicture(ctx, bmp, x, y, layout.cellW, layout.cellH)
          } finally {
            bmp.close()
          }
        } catch {
          // a picture that is done but will not load is a temporary fault: the grid is not saved (see below)
          loadFailures++
          drawEmptyCell(ctx, x, y, layout.cellW, layout.cellH, 'gone', true)
        }
      })
    } else {
      const state = st?.state ?? 'gone'
      drawEmptyCell(ctx, x, y, layout.cellW, layout.cellH, WORDS[state] ?? 'not done', state === 'failed')
    }
  })
  let next = 0
  const worker = async (): Promise<void> => {
    while (next < jobs.length) {
      const job = jobs[next++]
      await job()
    }
  }
  await Promise.all(Array.from({ length: Math.min(LOAD_AT_ONCE, jobs.length) }, worker))
  if (loadFailures > 0) throw new GridLoadError(loadFailures)
  return canvasToPng(canvas)
}
