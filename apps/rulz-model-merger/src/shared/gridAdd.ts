// "Add to this sweep": values, files, prompts or seeds are added to or taken from a finished or stopped sweep. The result is a
// new sweep; the images that exist already are copied into it and only the rest is made (grid:addPlan and grid:addTo).
import { gridRowKind, type GridRequest } from './grid'
import type { GridFinishConfirm } from './gridFinish'

/** What the new sweep has instead, each list complete and in its new order. It is all the window sends: what is absent, and
 *  everything else, is taken from what was saved with the source. */
export interface GridAddChanges {
  /** The first setting's values. Not for a sweep over files. */
  values?: number[]
  /** A sweep over files: its columns (model files, or LoRA files in the server's spelling). */
  files?: string[]
  /** The second setting's values. */
  valuesY?: number[]
  prompts?: string[]
  /** The seeds; one for a sweep with several prompts. */
  seeds?: number[]
}

/** What grid:addPlan found. It changes nothing. */
export interface GridAddPlan {
  /** Images of the new sweep, and how many of them would be copied. Both 0 when the changes are not valid. */
  cells: number
  reused: number
  /** Why it cannot be done now, one sentence or more each. Empty: it can. */
  blocks: string[]
  /** Must all be agreed to. Only complete when there are no blocks. */
  confirms: GridFinishConfirm[]
}

/** Such a sweep was made by two servers, each with its own files and conditions. */
export const ADD_TWO_CARDS = 'This sweep ran on two cards, so its images cannot be used for a new one. Reopen it from History, change it and start it as a new sweep.'
export const ADD_BAD = 'What to add is not valid.'
export const ADD_ROWS = 'A sweep has several prompts or several seeds, not both.'

/** The seeds a sweep was made with. */
export const seedsOf = (req: GridRequest): number[] => (gridRowKind(req) === 'seeds' ? (req.seeds ?? []) : [req.seed])

/** The saved request with the changes. Only their shape is looked at here; the start checks the request like any other. */
export function applyAdd(saved: GridRequest, changes: unknown): GridRequest {
  if (changes === null || typeof changes !== 'object') throw new Error(ADD_BAD)
  const { values, files, valuesY, prompts, seeds } = changes as Record<keyof GridAddChanges, unknown>
  const list = <T>(v: unknown, type: 'number' | 'string'): T[] => {
    // No sweep has more of anything than this, so a longer list is not worth going through.
    if (!Array.isArray(v) || v.length > 100 || !v.every((x) => typeof x === type)) throw new Error(ADD_BAD)
    return v.slice() as T[]
  }
  const req = structuredClone(saved)
  // It runs on one card.
  delete req.twoGpus
  const { axis } = req
  const isFiles = axis.kind === 'modelFile' || axis.kind === 'loraFile'
  if (values !== undefined) {
    if (isFiles) throw new Error(ADD_BAD)
    axis.values = list<number>(values, 'number')
  }
  if (files !== undefined) {
    if (!isFiles) throw new Error(ADD_BAD)
    const names = list<string>(files, 'string')
    axis.values = names.map((_, i) => i)
    if (axis.kind === 'modelFile') axis.models = names
    else axis.loraFiles = names
  }
  if (valuesY !== undefined) {
    if (!req.axisY) throw new Error(ADD_BAD)
    req.axisY.values = list<number>(valuesY, 'number')
  }
  if (prompts !== undefined) req.prompts = list<string>(prompts, 'string')
  if (seeds !== undefined || prompts !== undefined) {
    const all = seeds === undefined ? seedsOf(saved) : list<number>(seeds, 'number')
    if (!all.length) throw new Error('Give at least one seed.')
    if (all.length > 1 && req.prompts.length > 1) throw new Error(ADD_ROWS)
    // The rows stay what they were unless that no longer fits, for example a second seed for a sweep with one prompt.
    if (all.length > 1 || (gridRowKind(saved) === 'seeds' && req.prompts.length === 1)) {
      req.rowKind = 'seeds'
      req.seeds = all
    } else {
      if (saved.rowKind !== undefined) req.rowKind = 'prompts'
      req.seed = all[0]
      delete req.seeds
    }
  }
  return req
}
