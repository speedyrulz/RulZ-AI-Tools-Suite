// The "Test set" bar of the Sweep page: what a set takes from the form, why its buttons are off and what it says after Load.
import type { GridRowKind, GridTemplateInfo } from '@shared/grid'
import { TEST_SET_MAX, type TestSetContent } from '@shared/testSets'
import { activePrompts, rowsError, seedsError, validSeed } from './grid'

/** The fields of the Sweep form a set is made from. */
export interface TestSetForm {
  template: GridTemplateInfo | null
  loadingTemplate: boolean
  rowKind: GridRowKind
  prompts: string[]
  seed: number
  seeds: number[]
}

/** What Save as and Update store. Only for a form without a testSetFormProblem. */
export function testSetContent(f: TestSetForm): TestSetContent {
  const seeds = f.rowKind === 'seeds' || !seedsError(f.seeds) ? f.seeds.slice() : []
  return {
    workflowPath: f.template?.path ?? '',
    rowKind: f.rowKind,
    prompts: f.rowKind === 'seeds' ? [(f.prompts[0] ?? '').trim()] : activePrompts(f.prompts),
    // Seed rows do not use this seed; a bad one there must not stop the save.
    seed: f.rowKind === 'seeds' && !validSeed(f.seed) ? (seeds[0] ?? 0) : f.seed,
    seeds
  }
}

/** Why the form cannot be saved as a set, or null. */
export function testSetFormProblem(f: TestSetForm): string | null {
  if (f.loadingTemplate) return 'The workflow is loading.'
  if (!f.template) return 'Choose a workflow first.'
  if (f.template.error) return 'The workflow has a problem. Choose another one.'
  const rows = rowsError(f.rowKind, f.prompts, f.seeds)
  if (rows) return rows
  if (f.rowKind === 'prompts' && !validSeed(f.seed)) return 'The seed must be a whole number from 0 up.'
  return null
}

/** Why each button of the bar is off; null: it is on. */
export interface TestSetReasons {
  load: string | null
  saveAs: string | null
  update: string | null
  rename: string | null
  delete: string | null
}

export function testSetReasons(f: TestSetForm, s: { count: number; selected: boolean; locked: string | null; busy: boolean }): TestSetReasons {
  const all = s.locked ?? (s.busy ? 'Working on the test sets.' : null)
  const chosen = all ?? (s.selected ? null : s.count === 0 ? 'No test sets are saved yet.' : 'Choose a test set.')
  const form = testSetFormProblem(f)
  return {
    load: chosen,
    saveAs: all ?? (s.count >= TEST_SET_MAX ? `There are ${TEST_SET_MAX} test sets. Delete one first.` : form),
    update: chosen ?? form,
    rename: chosen,
    delete: chosen
  }
}

/** What Load found about the workflow of a set. */
export interface TestSetMark {
  workflow: 'changed' | 'missing'
  path: string
}

/** The message under the bar, while it still fits the workflow on the page. */
export function testSetMessage(mark: TestSetMark | null, template: GridTemplateInfo | null): string | null {
  if (!mark) return null
  if (mark.workflow === 'missing') return template ? null : `The workflow file of this set was not found: ${mark.path}. The rows are loaded. Choose a workflow.`
  return template?.path === mark.path ? 'The workflow changed since this set was saved.' : null
}
