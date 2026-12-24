// Saved test sets of the Sweep page: the workflow and the rows (prompts or seeds), kept by name. The setting to vary, its
// values and the merge are not part of a set. Both the page and the main process use the rules here.
import type { GridRowKind } from './grid'

export const TEST_SET_VERSION = 1
export const TEST_SET_NAME_MAX = 80
export const TEST_SET_MAX = 50
/** Longest workflow path accepted (characters). */
export const TEST_SET_PATH_MAX = 2000

export interface TestSetContent {
  /** Windows path of the workflow JSON. */
  workflowPath: string
  rowKind: GridRowKind
  /** Trimmed and non-empty: 1..GRID_MAX_PROMPTS for prompt rows, exactly 1 for seed rows. */
  prompts: string[]
  /** The seed of prompt rows. */
  seed: number
  /** 1..GRID_MAX_SEEDS distinct seeds for seed rows; with prompt rows it may be empty (the page then keeps its own). */
  seeds: number[]
}

export interface TestSet extends TestSetContent {
  id: string
  name: string
  /** SHA-256 of the workflow file when the set was saved or updated. */
  workflowSha256: string
}

export interface TestSetList {
  sets: TestSet[]
  /** Something to tell the user once (the file was damaged and set aside). */
  notice: string | null
  /** Why the sets cannot be read or changed (a newer file, a file that cannot be read), or null. */
  locked: string | null
}

export interface TestSetOpened {
  set: TestSet
  /** The set's workflow file now, compared with the one that was saved. */
  workflow: 'same' | 'changed' | 'missing'
}

/** Why `name` cannot name a set, or null. `selfId` is the set being renamed (its own name does not count). */
export function testSetNameProblem(name: string, sets: ReadonlyArray<Pick<TestSet, 'id' | 'name'>>, selfId: string | null = null): string | null {
  const clean = name.trim()
  if (!clean) return 'Give the set a name.'
  if (clean.length > TEST_SET_NAME_MAX) return `Use at most ${TEST_SET_NAME_MAX} characters.`
  const low = clean.toLowerCase()
  if (sets.some((s) => s.id !== selfId && s.name.toLowerCase() === low)) return 'A test set with this name already exists.'
  return null
}
