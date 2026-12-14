// Which actions a message in the chat offers. The Delete and Run again rules are the computer app's own
// (shared/history.ts there), so the phone greys out the same things the computer would refuse.
import { attachedLabelOf } from '@shared/pdf'
import { splitThink } from '@shared/think'
import type { TaskRecord, TimelineItem } from '@shared/types'

type UserItem = Extract<TimelineItem, { kind: 'user' }>

/** The request that started a task (later user items of the same task are notes). */
export function requestItem(timeline: TimelineItem[], taskId: string): UserItem | undefined {
  return timeline.find((i): i is UserItem => i.kind === 'user' && i.taskId === taskId && !i.note)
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

/** Why the request can't be edited and run again, or null when it can. Only the latest request can. */
export function whyNotRedo(timeline: TimelineItem[], tasks: TaskRecord[], itemId: string, running: boolean): string | null {
  const item = timeline.find((i) => i.id === itemId)
  if (!item || !isRequest(timeline, item)) return 'Only a request can be run again.'
  if (running) return 'Wait for the task to finish (or press Stop) first.'
  const task = tasks[tasks.length - 1]
  if (!task || task.id !== item.taskId) return 'Only your latest request can be run again.'
  if (task.files.length && !task.undone && !task.snapshot) {
    return "This request changed files and has no restore point, so I can't put them back before running it again."
  }
  return null
}

/** The text Copy puts on the clipboard: what the message says (an answer without its thoughts; nothing for a message of PDFs only). */
export function copyTextOf(item: TimelineItem): string {
  if (item.kind === 'user') {
    const files = item.attachments?.length ?? 0
    return files && item.text === attachedLabelOf(item.attachments ?? []) ? '' : item.text.trim()
  }
  if (item.kind === 'assistant') return splitThink(item.text).answer.trim()
  return ''
}

/** What a message's sheet offers. */
export interface MessageActionSet {
  copy: boolean
  /** Delete is shown whenever the computer can do it; `deleteWhy` says why it can't be used right now. */
  delete: boolean
  deleteWhy: string | null
  /** Run again and Edit and run again: only on the latest request, and not while a task runs. */
  redo: boolean
  /** True when running it again first puts back the files its task changed. */
  undoesFiles: boolean
}

/** `canChange`: the computer is RulZ Coding Agent 0.12.0 or later, so it knows deleteItem and redo. */
export function messageActions(timeline: TimelineItem[], tasks: TaskRecord[], item: TimelineItem, running: boolean, canChange: boolean): MessageActionSet {
  const copy = copyTextOf(item) !== ''
  if (item.kind === 'notice' || !canChange) return { copy, delete: false, deleteWhy: null, redo: false, undoesFiles: false }
  const task = tasks.find((t) => t.id === item.taskId)
  return {
    copy,
    delete: true,
    deleteWhy: whyNotDelete(timeline, tasks, item.id, running),
    redo: item.kind === 'user' && whyNotRedo(timeline, tasks, item.id, running) === null,
    undoesFiles: !!task && task.files.length > 0 && !task.undone
  }
}

/** Does a message have anything to put in its sheet? Decides whether its "more" button shows (needs no store state). */
export function hasMessageActions(item: TimelineItem, canChange: boolean): boolean {
  return item.kind !== 'notice' && (canChange || copyTextOf(item) !== '')
}

/** The text the editor starts with: a message of PDFs only shows a label as its text, and editing starts from an empty box. */
export function editStartText(item: UserItem): string {
  const files = item.attachments?.length ?? 0
  return files && item.text === attachedLabelOf(item.attachments ?? []) ? '' : item.text
}
