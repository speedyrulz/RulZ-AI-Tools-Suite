// Deleting and redoing messages in the conversation. Shared so the window can grey out the buttons
// with the same rules the main process enforces.
import { joinContent } from './content'
import type { TaskRecord, TimelineItem, UndoInfo, WireMessage } from './types'

/** What the model sees in place of a reply the owner deleted (kept so roles still alternate). */
export const DELETED_REPLY = '(The owner deleted this reply.)'

/** The request that started a task (later user items of the same task are notes and answers). */
export function requestItem(timeline: TimelineItem[], taskId: string): Extract<TimelineItem, { kind: 'user' }> | undefined {
  return timeline.find((i): i is Extract<TimelineItem, { kind: 'user' }> => i.kind === 'user' && i.taskId === taskId && !i.note && !i.answer)
}

const isRequest = (timeline: TimelineItem[], item: TimelineItem): boolean => item.kind === 'user' && requestItem(timeline, item.taskId)?.id === item.id

/** Why a message can't be deleted right now, or null when it can. */
export function whyNotDelete(timeline: TimelineItem[], tasks: TaskRecord[], itemId: string, running: boolean): string | null {
  const item = timeline.find((i) => i.id === itemId)
  if (!item || item.kind === 'notice') return 'This message is gone.'
  if (running) return 'Wait for the task to finish (or press Stop) first.'
  if (item.kind === 'assistant') return null
  if (!isRequest(timeline, item)) return 'Notes belong to their request: delete the request to remove them.'
  const task = tasks.find((t) => t.id === item.taskId)
  if (task && task.files.length && !task.undone) {
    return 'This request changed files, and deleting it would make me forget what I did. Undo it first (Undo last task, or History), then delete it.'
  }
  return null
}

/** A "Just ask" or "Plan first" task: it cannot change anything, so it has no restore point and every Undo passes over it. */
export const isReadOnlyTask = (task: TaskRecord): boolean => !!task.request?.readOnly

/**
 * How many undos can no longer be brought back once this request is deleted (0: none). An older undo can only come back
 * after the newer ones, so it goes with them.
 */
export const undosLostWith = (undos: UndoInfo[] | undefined, taskId: string): number => (undos?.findLastIndex((u) => u.tasks.includes(taskId)) ?? -1) + 1

/** Why the request can't be edited and run again, or null when it can. Only the latest request can. */
export function whyNotRedo(timeline: TimelineItem[], tasks: TaskRecord[], itemId: string, running: boolean): string | null {
  const item = timeline.find((i) => i.id === itemId)
  if (!item || !isRequest(timeline, item)) return 'Only a request can be run again.'
  if (running) return 'Wait for the task to finish (or press Stop) first.'
  const task = tasks.at(-1)
  if (!task || task.id !== item.taskId) return 'Only your latest request can be run again.'
  if (task.files.length && !task.undone && !task.snapshot) {
    return "This request changed files and has no restore point, so I can't put them back before running it again."
  }
  return null
}

/** What the project is busy with while "Second look" reads a task's work (ProjectSession.busyWith). */
export const REVIEW_BUSY = 'the second look'

/** Under a report that can't name every changed file (ReviewReport.unlisted). */
export const UNLISTED = "Commands ran too, and without Git on this computer I can't see which files they made or changed, so I didn't look at those."

/** Why "Second look" can't look at this task, or null when it can. Only the latest task, and only one that changed files. */
export function whyNotReview(tasks: TaskRecord[], taskId: string, running: boolean): string | null {
  if (running) return 'Wait for the task to finish (or press Stop) first.'
  const task = tasks.at(-1)
  if (!task || task.id !== taskId) return 'I can only take a second look at your latest task.'
  if (task.outcome !== 'done') return 'I can only take a second look at a task that finished.'
  if (task.undone) return 'That task was undone, so there is nothing to look at.'
  const r = task.request
  if (task.unattended || task.re || isReadOnlyTask(task) || r?.check || r?.howToRun || r?.share || r?.savedChecks) {
    return "A second look isn't possible for this kind of task."
  }
  if (!task.files.length) return 'That task changed no files, so there is nothing to look at.'
  if (!task.snapshot) return "There is no restore point from before that task, so I can't see what it changed."
  return null
}

/** Why "Fix these" under a second look can't start, or null when it can: its problems must still be about the files as they are. */
export function whyNotFixReview(tasks: TaskRecord[], taskId: string, running: boolean): string | null {
  if (running) return 'Wait for the task to finish (or press Stop) first.'
  const i = tasks.findIndex((t) => t.id === taskId)
  const task = tasks[i]
  if (!task?.review || task.undone) return 'That report is gone.'
  if (!task.review.findings) return 'This review lists nothing to fix.'
  if (tasks.slice(i + 1).some((t) => t.files.length)) return 'Your files changed since that second look, so its report is out of date.'
  return null
}

/** Where a task's messages are in the model's history: from the message that opens it to the next task's. */
export function exchangeRange(messages: WireMessage[], taskId: string): { from: number; to: number } | null {
  const from = messages.findIndex((m) => m.task === taskId)
  if (from < 0) return null
  const next = messages.findIndex((m, i) => i > from && m.task)
  return { from, to: next < 0 ? messages.length : next }
}

/**
 * Removes a task's request and everything that followed it from the history and the timeline.
 * Returns false when its messages were no longer in the history (folded into the summary, or saved
 * by an older version), so the model still needs telling.
 */
export function dropExchange(data: { messages: WireMessage[]; timeline: TimelineItem[] }, taskId: string): boolean {
  data.timeline = data.timeline.filter((i) => i.taskId !== taskId)
  const range = exchangeRange(data.messages, taskId)
  if (!range) return false
  data.messages = [...data.messages.slice(0, range.from), ...data.messages.slice(range.to)]
  return true
}

/**
 * Removes one reply from the timeline, and its text from the history. The message itself stays:
 * its tool calls go with steps that ran, and dropping it could put two user messages in a row.
 */
export function dropReply(data: { messages: WireMessage[]; timeline: TimelineItem[] }, itemId: string): void {
  data.timeline = data.timeline.filter((i) => i.id !== itemId)
  const m = data.messages.find((x) => x.item === itemId)
  if (m) m.content = m.tool_calls?.length ? '' : DELETED_REPLY
}

/** What the model sees for a reply of its own that has no text: it was all thinking, or the server cut it off. */
export const EMPTY_REPLY = '(This reply ended before it had any text.)'

/** The result the model sees for a tool call that never got one (the app was closed during the step). */
export const NOT_RUN_RESULT = 'Not run: the task ended before this step ran.'

/**
 * The history as sent to the model: without the links back to the timeline, and in a shape strict
 * chat templates (Gemma, Mistral) accept. Two user messages in a row (a note that came right after
 * the request, a task that ended without a reply, the "cut off" and "try another way" notes) are
 * sent as one, and a tool call left without a result gets one, so the roles still alternate. A reply
 * with nothing in it gets a few words, as some templates refuse an empty one.
 */
export function forModel(messages: WireMessage[]): WireMessage[] {
  const out: WireMessage[] = []
  let open: string[] = []
  const closeOpen = (): void => {
    for (const id of open) out.push({ role: 'tool', tool_call_id: id, content: NOT_RUN_RESULT })
    open = []
  }
  for (const { task: _task, item: _item, synthetic: _synthetic, notes: _notes, folded: _folded, ...m } of messages) {
    if (m.role === 'tool') {
      open = open.filter((id) => id !== m.tool_call_id)
      out.push(m)
      continue
    }
    closeOpen()
    const last = out[out.length - 1]
    if (m.role === 'user' && last?.role === 'user') {
      out[out.length - 1] = { ...last, content: joinContent(last.content, m.content) }
      continue
    }
    out.push(m.role === 'assistant' && !m.content && !m.tool_calls?.length ? { ...m, content: EMPTY_REPLY } : m)
    if (m.role === 'assistant' && m.tool_calls?.length) open = m.tool_calls.map((c) => c.id)
  }
  closeOpen()
  return out
}
