import type { TaskRecord } from '@shared/types'

/** The same project folder (Windows paths: upper or lower case doesn't matter). Never true for a missing path. */
export const samePath = (a: string | null | undefined, b: string | null | undefined): boolean => !!a && !!b && a.toLowerCase() === b.toLowerCase()

/** The newest running task. */
export function runningTask(tasks: TaskRecord[]): TaskRecord | undefined {
  for (let i = tasks.length - 1; i >= 0; i--) if (tasks[i].outcome === 'running') return tasks[i]
  return undefined
}
