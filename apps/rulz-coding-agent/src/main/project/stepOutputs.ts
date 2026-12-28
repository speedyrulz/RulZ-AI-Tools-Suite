import type { ProjectState, Step, TaskRecord } from '@shared/types'

// Most of a long project's state is the output of its steps, which the phone shows for one step at a time. It asks for
// the state without them (projects:current) and for a step's output when that step is opened (task:stepOutput).

/** An output this short goes along: leaving it out saves next to nothing, and opening its step then needs no request. */
const SHORT_OUTPUT = 200

// JSON leaves out what is undefined.
const leaveOut = (s: Step): Step => (s.output && s.output.length > SHORT_OUTPUT ? { ...s, output: undefined, outputLeft: true } : s)

/** The project's state as projects:current was asked for it; `opts` comes from the phone. The session's own tasks are not changed. */
export function withoutOutputs(state: ProjectState | null, opts: unknown): ProjectState | null {
  const outputs = (opts as { outputs?: unknown } | null | undefined)?.outputs
  if (!state || (outputs !== 'last' && outputs !== 'none')) return state
  const kept = outputs === 'last' ? state.tasks.at(-1) : undefined
  return { ...state, tasks: state.tasks.map((t) => (t === kept ? t : { ...t, steps: t.steps.map(leaveOut) })) }
}

/** The output of one step of the project; the ids come from the phone. */
export function stepOutput(tasks: TaskRecord[], taskId: unknown, stepId: unknown): string {
  const step = tasks.find((t) => t.id === taskId)?.steps.find((s) => s.id === stepId)
  if (!step) throw new Error("That step isn't there any more.")
  return step.output ?? ''
}
