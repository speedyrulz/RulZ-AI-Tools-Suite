import type { TestRun } from '@shared/types'
import { splitFile } from './format'

// Pure layout of the labelled grid picture of a LoRA test (the drawing is in gridDraw.ts).
// Columns = the thing tested; rows = each y value x prompt x seed, labelled on the left.

/** The longest side of one cell in the picture, px. */
export const GRID_CELL_MAX = 512
/** The longest side of the whole picture, px. */
export const GRID_SIDE_MAX = 16384
/** Cells are never scaled below this, even when the picture is huge. */
export const GRID_CELL_MIN = 4

// Dark values of the app's CSS tokens (src/renderer/src/styles.css, the .dark block): --bg, --panel, --panel-2,
// --border, --text, --muted, --faint, --danger-text. The grid is always dark, whatever theme the app shows.
export const GRID_COLORS = {
  bg: '#050505',
  panel: '#0c0c0e',
  panel2: '#141417',
  border: '#232328',
  text: '#f2f2f3',
  muted: '#a3a3ab',
  faint: '#82828c',
  dangerText: '#ff8a8e'
}

// The app's UI font (--font-sans in styles.css).
export const GRID_FONT = "'Segoe UI Variable Text', 'Segoe UI', system-ui, sans-serif"

/** Sizes in px at full scale. Labels are never scaled, only the cells are. */
export const GRID_METRICS = {
  pad: 24,
  gap: 8,
  titleSize: 30,
  titleLine: 42,
  detailSize: 20,
  detailLine: 28,
  labelSize: 18,
  labelLine: 24,
  rowLabelW: 240,
  colLabelLines: 2,
  rowLabelLines: 3,
  /** Likeness scores: the line under each picture, the font of it, and the line of the column's average. */
  scoreLine: 24,
  scoreSize: 16,
  avgLine: 24
}

/** Cells narrower or lower than this get no score line (and no average): the text would not fit. */
export const SCORE_MIN_CELL_W = 64
export const SCORE_MIN_CELL_H = 32

export interface GridLayoutInput {
  cols: number
  rows: number
  /** Size of the pictures as they come from the server. */
  cellW: number
  cellH: number
  /** Lines under the title in the header band. */
  detailLines: number
  /** Likeness scores go on the picture: a line under each cell and the average under each column label. They are left
   *  out again (GridLayout.scoreH is 0) when the cells come out too small for them. */
  scores?: boolean
}

export interface GridLayout {
  width: number
  height: number
  cellW: number
  cellH: number
  /** Top-left of cell (0, 0). */
  originX: number
  originY: number
  headerH: number
  colLabelH: number
  rowLabelW: number
  pad: number
  gap: number
  /** Factor the cells were scaled by (1 = native). */
  scale: number
  /** Height of one row slot: the cell, or the row label block when that is taller (never above the side limit). */
  rowH: number
  /** Height of the score line under each cell, and of the average line under a column label; 0 = none are drawn. */
  scoreH: number
  avgH: number
  /** Lines a row label may take, the line height and the font size it is drawn at (smaller than the usual ones when the rows are crowded). */
  rowLabelLines: number
  rowLabelLine: number
  rowLabelSize: number
}

export function layoutGrid(input: GridLayoutInput): GridLayout {
  if (!input.scores) return layoutWith(input, 0, 0)
  const withScores = layoutWith(input, GRID_METRICS.scoreLine, GRID_METRICS.avgLine)
  // at very small cells the score text is dropped rather than drawn over the next picture
  return withScores.cellW < SCORE_MIN_CELL_W || withScores.cellH < SCORE_MIN_CELL_H ? layoutWith(input, 0, 0) : withScores
}

function layoutWith(input: GridLayoutInput, scoreH: number, avgH: number): GridLayout {
  const m = GRID_METRICS
  const cols = Math.max(1, input.cols)
  const rows = Math.max(1, input.rows)
  const nativeW = Math.max(1, input.cellW)
  const nativeH = Math.max(1, input.cellH)
  const headerH = m.pad + m.titleLine + Math.max(0, input.detailLines) * m.detailLine + Math.round(m.pad / 2)
  const colLabelH = m.colLabelLines * m.labelLine + 12 + avgH
  const fixedW = m.pad * 2 + m.rowLabelW
  const fixedH = headerH + colLabelH + m.pad

  // Longest cell side at most GRID_CELL_MAX.
  let k = Math.min(1, GRID_CELL_MAX / Math.max(nativeW, nativeH))
  // Then the whole picture at most GRID_SIDE_MAX per side.
  const maxCellW = (GRID_SIDE_MAX - fixedW - (cols - 1) * m.gap) / cols
  // the whole row slot at most (cell and its score line); the cell itself gets what is left of it
  const maxSlotH = (GRID_SIDE_MAX - fixedH - (rows - 1) * m.gap) / rows
  const maxCellH = maxSlotH - scoreH
  k = Math.min(k, maxCellW / nativeW, maxCellH / nativeH)

  const cellW = Math.max(GRID_CELL_MIN, Math.floor(nativeW * k))
  const cellH = Math.max(GRID_CELL_MIN, Math.floor(nativeH * k))

  // A row is at least as tall as its label block, as far as the side limit allows; when even that is too much the
  // label gets fewer lines, and then a smaller font, rather than running into the next row's label.
  const cellSlot = cellH + scoreH
  const slotCap = Math.max(cellSlot, Math.floor(maxSlotH))
  const block = m.rowLabelLines * m.labelLine
  const rowH = Math.max(cellSlot, Math.min(block, slotCap))
  const rowLabelLines = Math.max(1, Math.min(m.rowLabelLines, Math.floor(rowH / m.labelLine)))
  const squeeze = rowH < m.labelLine
  const rowLabelLine = squeeze ? rowH : m.labelLine
  const rowLabelSize = squeeze ? Math.max(6, Math.floor((m.labelSize * rowH) / m.labelLine)) : m.labelSize
  return {
    width: fixedW + cols * cellW + (cols - 1) * m.gap,
    height: fixedH + rows * rowH + (rows - 1) * m.gap,
    cellW,
    cellH,
    rowH,
    rowLabelLines,
    rowLabelLine,
    rowLabelSize,
    scoreH,
    avgH,
    originX: m.pad + m.rowLabelW,
    originY: headerH + colLabelH,
    headerH,
    colLabelH,
    rowLabelW: m.rowLabelW,
    pad: m.pad,
    gap: m.gap,
    scale: k
  }
}

export function cellX(layout: GridLayout, col: number): number {
  return layout.originX + col * (layout.cellW + layout.gap)
}

/** Top of a row's slot (its label block is centred in it). */
export function rowY(layout: GridLayout, row: number): number {
  return layout.originY + row * (layout.rowH + layout.gap)
}

/** Top of a cell: centred in its row slot (the slot is the cell's height, and its score line, unless the row label needs
 *  more). */
export function cellY(layout: GridLayout, row: number): number {
  return rowY(layout, row) + Math.floor((layout.rowH - layout.cellH - layout.scoreH) / 2)
}

type Measure = (text: string) => number

/** How many leading characters of `s` fit in `maxWidth` (at least 1). */
function fitPrefix(s: string, maxWidth: number, measure: Measure): number {
  let n = 1
  while (n < s.length && measure(s.slice(0, n + 1)) <= maxWidth) n++
  return n
}

/** `line` cut so that line + '…' fits. */
export function ellipsize(line: string, maxWidth: number, measure: Measure): string {
  let s = line
  while (s.length > 0 && measure(`${s}…`) > maxWidth) s = s.slice(0, -1)
  return `${s.trimEnd()}…`
}

/** Word-wraps a label into at most `maxLines` lines; when text is left over the last line ends with an ellipsis. */
export function wrapLabel(text: string, maxWidth: number, maxLines: number, measure: Measure): string[] {
  const words = text.split(/\s+/).filter(Boolean)
  const lines: string[] = []
  let cur = ''
  for (let word of words) {
    const joined = cur ? `${cur} ${word}` : word
    if (measure(joined) <= maxWidth) {
      cur = joined
      continue
    }
    if (cur) lines.push(cur)
    cur = ''
    while (measure(word) > maxWidth) {
      const n = fitPrefix(word, maxWidth, measure)
      lines.push(word.slice(0, n))
      word = word.slice(n)
    }
    cur = word
  }
  if (cur) lines.push(cur)
  if (lines.length <= maxLines) return lines
  const kept = lines.slice(0, maxLines)
  kept[maxLines - 1] = ellipsize(kept[maxLines - 1], maxWidth, measure)
  return kept
}

function loraName(file: string): string {
  return splitFile(file).name.replace(/\.safetensors$/i, '')
}

export interface GridHeader {
  title: string
  lines: string[]
}

/** The header band: test name, then recipe, the base LoRAs with strengths, and the seeds. */
export function gridHeader(run: TestRun, recipeLabel: string): GridHeader {
  const spec = run.spec
  const lines: string[] = []
  lines.push(`${recipeLabel} (${spec.base.variantId})`)
  if (spec.base.loras.length > 0) {
    // a LoRA an axis changes is described by that axis, not by its base file or strength
    const axisWhere = (kind: 'loraFile' | 'loraStrength', i: number): string | undefined => {
      if (spec.x.kind === kind && spec.x.loraIndex === i) return 'columns'
      if (spec.y?.kind === kind && spec.y.loraIndex === i) return 'rows'
      return undefined
    }
    const parts = spec.base.loras.map((l, i) => {
      const fileBy = axisWhere('loraFile', i)
      const strengthBy = axisWhere('loraStrength', i)
      const name = fileBy ? `file per ${fileBy}` : loraName(l.file)
      const strength = strengthBy ? `strength per ${strengthBy}` : `${l.strength}`
      return `${name} at ${strength}`
    })
    lines.push(`LoRAs: ${parts.join(', ')}`)
  }
  const seedVaries = spec.x.kind === 'seed' || spec.y?.kind === 'seed'
  if (!seedVaries && spec.seeds.length > 0) lines.push(`Seeds: ${spec.seeds.join(', ')}`)
  return { title: spec.name, lines }
}
