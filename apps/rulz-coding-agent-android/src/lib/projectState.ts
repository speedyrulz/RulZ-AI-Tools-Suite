import type { TaskRecord } from '@shared/types'

/** The same project folder (Windows paths: upper or lower case doesn't matter). Never true for a missing path. */
export const samePath = (a: string | null | undefined, b: string | null | undefined): boolean => !!a && !!b && a.toLowerCase() === b.toLowerCase()

/** The newest running task. */
export function runningTask(tasks: TaskRecord[]): TaskRecord | undefined {
  for (let i = tasks.length - 1; i >= 0; i--) if (tasks[i].outcome === 'running') return tasks[i]
  return undefined
}

/**
 * The older task on screen keeps the step outputs this phone has: a state from the computer can come without them
 * (Step.outputLeft), and the step being read must not go blank. The other tasks' are let go; they are asked for again.
 */
export function keepShownOutputs(tasks: TaskRecord[], before: TaskRecord[], shownId: string | null): TaskRecord[] {
  const had = new Map(before.find((t) => t.id === shownId)?.steps.map((s) => [s.id, s]))
  if (!had.size) return tasks
  return tasks.map((t) => {
    if (t.id !== shownId) return t
    const steps = t.steps.map((s) => {
      const old = s.outputLeft && had.get(s.id)
      // The same status: what this phone has is the whole output, not the part a running step had when the connection dropped.
      return old && old.output && old.status === s.status ? { ...s, output: old.output, outputLeft: undefined } : s
    })
    return { ...t, steps }
  })
}
