// "Finish missing images": the cells of a stopped or failed sweep that have no image are rendered later, in the same sweep
// (grid:finishPlan and grid:finish). Finished images, stars and their files stay as they are.
import type { GridJob } from './grid'

/** Something the user has to agree to. The code belongs to exactly this text: when the text changes, so does the code. */
export interface GridFinishConfirm {
  code: string
  message: string
}

/** What grid:finishPlan found. It changes nothing. */
export interface GridFinishPlan {
  /** Images that would be made. A cell saved as done whose image file is gone counts too. */
  missing: number
  /** Why it cannot be done now, one sentence or more each. Empty: it can. */
  blocks: string[]
  /** Must all be agreed to. Only complete when there are no blocks. */
  confirms: GridFinishConfirm[]
}

/** When the sweep was last finished later, or 0. Saved files may hold anything. */
export function resumedAtOf(job: Pick<GridJob, 'resumedAt'>): number {
  const t: unknown = job.resumedAt
  return typeof t === 'number' && Number.isSafeInteger(t) && t > 0 ? t : 0
}
