// Similarity scores of a sweep (0.23.0): every cell compared with a reference image, SSIM and (when the package and its
// weights are there) LPIPS. Kept in scores.json next to grid.json; grid.json is never touched by this feature.
import { gridPageCount, gridRowParts, type GridCard, type GridCellRef, type GridRequest } from './grid'

export const SCORES_VERSION = 1

/**
 * What the cells are compared with.
 * - column: every row against ITS OWN cell in that column (same Y row and page with a second setting).
 * - pureA: model A alone (no LoRAs), one image per page (prompt or seed); every cell of the page is compared with it.
 */
export type ScoreReference = { kind: 'column'; col: number } | { kind: 'pureA' }

export function referenceKey(r: ScoreReference): string {
  return r.kind === 'pureA' ? 'pureA' : `col:${r.col}`
}

export const PURE_A_NAME = /^ref-a-p(\d+)\.(png|jpe?g|webp)$/
export const PURE_A_TEMP_NAME = /^ref-a-new-p(\d+)\.(png|jpe?g|webp)$/

/** Why LPIPS is absent: the package is not installed, its weights are not downloaded, or something else (message). */
export interface LpipsAbsent {
  code: 'notInstalled' | 'noWeights' | 'other'
  message: string
}

/** Whether the lpips package is installed in the app's own folder (the app never installs into ComfyUI's Python). */
export interface LpipsStatus {
  installed: boolean
  /** An install is running now. */
  busy: boolean
}

/** What the "Install LPIPS" button did. A failed install is a result (ok false), not an error. */
export interface LpipsInstallResult {
  ok: boolean
  /** A sentence for the user. */
  message: string
  /** Packages LPIPS needs that ComfyUI's Python does not have (the app does not install those). */
  missing: string[]
  /** The end of pip's output (and of the checks), for the log. */
  output: string
}

/** Where a pure A reference was rendered; a note is shown when it differs from the sweep's server. */
export interface PureARender {
  /** File names `ref-a-p<page>.<ext>`, one per page, in page order. */
  files: string[]
  serverUrl: string
  serverVersion: string | null
  renderedAt: number
  /** A sweep on two cards: the card that rendered each file, in page order (the card of that page's cells). */
  cards?: GridCard[]
}

export interface ScoreEntry {
  reference: ScoreReference
  /** In the order of job.cells; null where a cell or its reference has no image, an image cannot be read, or sizes differ. */
  ssim: Array<number | null>
  lpips: Array<number | null>
  lpipsAbsent: LpipsAbsent | null
  notes: string[]
  createdAt: number
  /** pureA only. */
  pureA?: PureARender
}

export interface ScoresFile {
  version: typeof SCORES_VERSION
  app: 'RulZ Model Merger'
  appVersion: string
  /** Keyed by referenceKey. */
  entries: Record<string, ScoreEntry>
  /** The pure A images kept in the folder (also when no score exists yet). */
  pureARender?: PureARender
}

/** What the page gets for a grid. */
export interface GridScores {
  entries: ScoreEntry[]
  /** Pure A images exist for every page of the grid. */
  pureA: PureARender | null
  /** scores.json is from a newer app (or could not be written for another reason): scoring is refused, with this text. */
  blocked: string | null
  /** Scoring cannot run at all: ComfyUI's Python was not found. */
  setupProblem: string | null
  /** The ComfyUI version the sweep ran on (grid.json), or null when it is not known. */
  sweepServerVersion: string | null
}

export type ScorePhase = 'rendering' | 'scoring'

export interface ScoreJobState {
  gridId: string
  reference: ScoreReference
  phase: ScorePhase
  done: number
  total: number
  status: 'running' | 'done' | 'error' | 'cancelled'
  error: string | null
}

/** The image a cell is compared with. */
export type ScoreTarget = { kind: 'cell'; col: number; row: number } | { kind: 'pureA'; page: number }

export function referenceTarget(req: GridRequest, ref: ScoreReference, cell: GridCellRef): ScoreTarget {
  if (ref.kind === 'pureA') return { kind: 'pureA', page: gridRowParts(req, cell.row).page }
  return { kind: 'cell', col: ref.col, row: cell.row }
}

/** Why this reference cannot be used for this sweep, or null. */
export function referenceProblem(req: GridRequest, ref: unknown): string | null {
  if (ref === null || typeof ref !== 'object') return 'Choose what to compare with.'
  const r = ref as { kind?: unknown; col?: unknown }
  if (r.kind === 'pureA') return req.axis.kind === 'modelFile' ? 'Model A alone is not offered for a Model file sweep.' : null
  if (r.kind === 'column') {
    const n = req.axis.values.length
    return typeof r.col === 'number' && Number.isInteger(r.col) && r.col >= 0 && r.col < n ? null : 'That column is not in this sweep.'
  }
  return 'Choose what to compare with.'
}

/** Why Model A alone cannot be rendered (again) for a finished sweep, or null. Images that are kept can still be scored. */
export function referenceRenderProblem(req: GridRequest): string | null {
  return req.twoGpus
    ? 'This sweep ran on two cards, and each prompt or seed must be compared with an image from its own card, so Model A alone cannot be rendered afterwards. Run the sweep again with Model A alone included, or compare with a column.'
    : null
}

export function sameReference(a: ScoreReference | null | undefined, b: ScoreReference | null | undefined): boolean {
  return !!a && !!b && referenceKey(a) === referenceKey(b)
}

export function pureAPageCount(req: GridRequest): number {
  return gridPageCount(req)
}

/** Is this a cell of the reference itself (a column reference: the column's own cells)? */
export function isReferenceCell(ref: ScoreReference | null | undefined, cell: GridCellRef): boolean {
  return !!ref && ref.kind === 'column' && ref.col === cell.col
}
