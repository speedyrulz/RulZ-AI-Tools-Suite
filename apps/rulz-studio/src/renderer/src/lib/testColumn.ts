import type { LikenessRecord } from '@shared/likeness'
import { verdict } from '@shared/likeness'
import type { WindowItem } from '@shared/ipc'
import type { JobSettings, TestAxis, TestRun, TestStatus } from '@shared/types'
import { scoresFit } from './likeness'
import { errorMessage } from './notify'
import { testProgress } from './test-spec'

// Pure logic of "Use a column": which column, which pictures, which LoRA.

/** Nothing queued or running, and at least one picture done. */
export function columnsUsable(status: TestStatus): boolean {
  const p = testProgress(status)
  return p.active === 0 && p.done > 0
}

/** The column the score view names as best without a warning, or null (no scores, too close to call, too few pictures,
 *  the second scorer disagrees, only one scored): the user then picks. */
export function bestColumn(run: TestRun, record: LikenessRecord | undefined): number | null {
  if (!record || (record.phase !== 'done' && record.phase !== 'failed') || !scoresFit(run, record.result)) return null
  const v = verdict(run, record.result)
  return v.kind === 'best' && !v.weak && v.disagrees === null ? v.columns[0] : null
}

function axisLength(a: TestAxis): number {
  if (a.kind === 'loraFile') return a.files.length
  if (a.kind === 'variant') return a.variantIds.length
  if (a.kind === 'promptReplace') return a.replacements.length
  return a.values.length
}

/** Prompt and seed stay as they are on the Create page, so an axis of either brings nothing there. */
export function keptOnCreate(a: TestAxis): 'prompt' | 'seed' | null {
  return a.kind === 'promptReplace' ? 'prompt' : a.kind === 'seed' ? 'seed' : null
}

/** How many rows belong to one y value. */
function rowsPerY(run: TestRun): number {
  return run.spec.y ? Math.max(1, Math.round(run.rows.length / axisLength(run.spec.y))) : Math.max(1, run.rows.length)
}

/** The row choices to ask for: the y values, when they differ in more than the prompt or the seed. Else none. */
export function rowChoices(run: TestRun): string[] {
  const y = run.spec.y
  if (!y || keptOnCreate(y) || axisLength(y) < 2) return []
  const per = rowsPerY(run)
  // a row label starts with the y value; the prompt and the seed come after it
  return Array.from({ length: axisLength(y) }, (_, i) => (run.rows[i * per] ?? '').split(' · ')[0] || `Row ${i + 1}`)
}

/** The finished pictures of a column (of one y value when `y` is not null), in grid order. */
export function columnPictures(status: TestStatus, col: number, y: number | null): string[] {
  const per = rowsPerY(status.run)
  return status.run.cells.flatMap((c, i) => {
    const s = status.cells[i]
    return c.col === col && (y === null || Math.floor(c.row / per) === y) && s?.state === 'done' && s.itemId ? [s.itemId] : []
  })
}

/** Why a column has no finished picture. */
export function noPictureReason(status: TestStatus, col: number, y: number | null): string {
  const per = rowsPerY(status.run)
  const states = status.run.cells.flatMap((c, i) => (c.col === col && (y === null || Math.floor(c.row / per) === y) ? [status.cells[i]?.state] : []))
  if (states.includes('failed')) return 'its pictures failed'
  if (states.includes('cancelled')) return 'its pictures were cancelled'
  return 'its pictures are gone'
}

export type ColumnSettings = { settings: JobSettings } | { error: string }

/** The settings of the first of these pictures the library still has. */
export async function readColumnSettings(ids: string[], get: (id: string) => Promise<WindowItem | null>): Promise<ColumnSettings> {
  let failure = ''
  for (const id of ids) {
    try {
      const item = await get(id)
      if (item) return { settings: structuredClone(item.settings) }
    } catch (e) {
      failure = errorMessage(e)
    }
  }
  if (failure) return { error: `The pictures of this column could not be read: ${failure}` }
  return { error: 'No picture of this column is left in the library, so its settings cannot be read.' }
}

/** The place in the picture's LoRA list of the LoRA the test compared, or of its only LoRA. null: the user chooses. */
export function sweepLora(run: TestRun, settings: JobSettings, col: number, y: number | null): number | null {
  const found = new Set<number>()
  // the compared LoRA is left out in this cell: any other one is the user's choice
  let leftOut = false
  const look = (a: TestAxis | undefined, i: number): void => {
    if (!a || (a.kind !== 'loraStrength' && a.kind !== 'loraFile')) return
    const file = a.kind === 'loraFile' ? a.files[i] : run.spec.base.loras[a.loraIndex]?.file
    if (file === '') leftOut = true
    const at = settings.loras.findIndex((l) => l.file === file)
    if (at >= 0) found.add(at)
  }
  look(run.spec.x, col)
  look(run.spec.y, y ?? 0)
  if (found.size === 1) return [...found][0]
  return settings.loras.length === 1 && !leftOut ? 0 : null
}
