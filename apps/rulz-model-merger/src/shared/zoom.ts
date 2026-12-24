// "Zoom in" on Results: a new sweep with values close around a picked cell. Pure; the page shows what zoomRequest says, and
// the main process builds the same request from the saved one with applyZoom.
import {
  GRID_MAX_PROMPTS,
  GRID_MAX_SEEDS,
  GRID_MAX_VALUES,
  GRID_MIN_VALUES,
  gridPageCount,
  gridRowKind,
  gridRowParts,
  gridYCount,
  isFileAxis,
  type GridAxisKind,
  type GridCellRef,
  type GridRequest
} from './grid'

export const ZOOM_FINE = 'This is already as fine as it goes'
export const ZOOM_FILES = 'This sweep compared model files, so there are no values to zoom in on.'
export const ZOOM_LORA_FILES = 'This sweep compared LoRA files, so there is nothing between its columns to zoom in on.'
/** Why there is no zoom into a sweep whose columns are files, or null. */
export const zoomFilesProblem = (kind: GridAxisKind): string | null => (isFileAxis(kind) ? (kind === 'loraFile' ? ZOOM_LORA_FILES : ZOOM_FILES) : null)
const ZOOM_BAD = 'The values to zoom in on are not valid.'
/** The most images a sweep can have. */
const MAX_CELLS = GRID_MAX_VALUES * GRID_MAX_VALUES * Math.max(GRID_MAX_PROMPTS, GRID_MAX_SEEDS)

/** What a zoom changes in the saved request. It is all the window sends: everything else is taken from what was saved. */
export interface ZoomChanges {
  values: number[]
  /** The second setting's new values; absent: its values stay. */
  valuesY?: number[]
  /** The prompts or seeds to keep, by their place in the saved list; absent: all of them. */
  pages?: number[]
}

export interface ZoomOptions {
  /** Keep the second setting's values. */
  keepY?: boolean
  /** Every prompt or seed, not only the picked cell's. */
  allRows?: boolean
}

export type Zoom =
  | { problem: string }
  | {
      problem: null
      changes: ZoomChanges
      /** The new request, as the main process will build it. */
      request: GridRequest
      /** Number of images. */
      cells: number
    }

/** As the service rounds values; "+ 0" turns -0 into 0. */
const round4 = (v: number): number => Math.round(v * 10000) / 10000 + 0

const distinct = (values: number[]): number[] => [...new Set(values.map(round4))].sort((a, b) => a - b)

/**
 * The values around `picked`: halfway to each neighbour, with the neighbours themselves. At an end of the tested range: five
 * even steps to the only neighbour. Never beyond what was tested. Null when the sweep has no neighbour to go towards.
 */
function zoomValues(tested: number[], picked: number): number[] | null {
  const all = distinct(tested)
  const v = round4(picked)
  const i = all.indexOf(v)
  if (i < 0) return null
  const lo = all[i - 1]
  const hi = all[i + 1]
  const only = lo ?? hi
  if (only === undefined) return null
  const out = lo !== undefined && hi !== undefined ? [lo, (lo + v) / 2, v, (v + hi) / 2, hi] : [0, 1, 2, 3, 4].map((k) => v + ((only - v) * k) / 4)
  const clean = distinct(out)
  return clean.length >= GRID_MIN_VALUES ? clean : null
}

/** The saved request with the changes of a zoom. Throws when they are no zoom into it. */
export function applyZoom(saved: GridRequest, changes: unknown): GridRequest {
  const files = zoomFilesProblem(saved.axis.kind)
  if (files) throw new Error(files)
  const bad = (): never => {
    throw new Error(ZOOM_BAD)
  }
  if (changes === null || typeof changes !== 'object') bad()
  const { values, valuesY, pages } = changes as ZoomChanges
  const inside = (next: unknown, tested: number[]): number[] => {
    if (!Array.isArray(next) || next.length > GRID_MAX_VALUES || !next.every((v) => typeof v === 'number' && Number.isFinite(v))) return bad()
    const out = distinct(next as number[])
    const [min, max] = [Math.min(...tested.map(round4)), Math.max(...tested.map(round4))]
    return out.length >= GRID_MIN_VALUES && out.every((v) => v >= min && v <= max) ? out : bad()
  }
  const req = structuredClone(saved)
  // A zoom runs on one card.
  delete req.twoGpus
  req.axis.values = inside(values, saved.axis.values)
  if (valuesY !== undefined) {
    if (!req.axisY || !saved.axisY) return bad()
    req.axisY.values = inside(valuesY, saved.axisY.values)
  }
  if (pages !== undefined) {
    const count = gridPageCount(saved)
    if (!Array.isArray(pages) || !pages.length || !pages.every((p) => Number.isInteger(p) && p >= 0 && p < count) || new Set(pages).size !== pages.length) return bad()
    if (gridRowKind(saved) === 'seeds') req.seeds = pages.map((p) => (saved.seeds as number[])[p])
    else req.prompts = pages.map((p) => saved.prompts[p])
  }
  return req
}

/** The zoomed sweep around a cell of a sweep, or why there is none. */
export function zoomRequest(request: GridRequest, cell: GridCellRef, options: ZoomOptions = {}): Zoom {
  const files = zoomFilesProblem(request.axis.kind)
  if (files) return { problem: files }
  const { page, yi } = gridRowParts(request, cell.row)
  const x = request.axis.values[cell.col]
  const y = request.axisY ? request.axisY.values[yi] : null
  // A damaged saved record may hold anything; this runs while the page draws, so it says so instead of throwing.
  const numbers = [...request.axis.values, ...(request.axisY?.values ?? [])].every((v) => Number.isFinite(v))
  if (!numbers || x === undefined || y === undefined || page >= gridPageCount(request)) return { problem: ZOOM_BAD }

  const values = zoomValues(request.axis.values, x)
  const zoomY = !!request.axisY && !options.keepY
  const valuesY = zoomY ? zoomValues(request.axisY!.values, y as number) : undefined
  if (!values || valuesY === null) return { problem: ZOOM_FINE }
  // Images that were all made before would only be made again.
  const isNew = (next: number[], tested: number[]): boolean => {
    const have = new Set(tested.map(round4))
    return next.some((v) => !have.has(v))
  }
  if (!isNew(values, request.axis.values) && !(valuesY && isNew(valuesY, request.axisY!.values))) return { problem: ZOOM_FINE }

  const changes: ZoomChanges = { values, ...(valuesY ? { valuesY } : {}), ...(options.allRows ? {} : { pages: [page] }) }
  const next = applyZoom(request, changes)
  const cells = values.length * gridYCount(next) * gridPageCount(next)
  if (cells > MAX_CELLS) return { problem: `That is ${cells} images, and a sweep can have at most ${MAX_CELLS}.` }
  return { problem: null, changes, request: next, cells }
}
