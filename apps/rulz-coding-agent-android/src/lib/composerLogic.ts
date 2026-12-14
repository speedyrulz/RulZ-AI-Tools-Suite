// What the message box does and the notes waiting for the agent, kept apart from React so tests can run them.
import type { AgentEvent, PendingNote } from '@shared/types'

/**
 * What the box sends:
 * - answer: the agent asked a question.
 * - note: a task runs and the computer takes notes for it (RulZ Coding Agent 0.11.0 or later).
 * - task: starts a task. While one runs on a computer without notes the box stays as it was: the red square stops, nothing sends.
 */
export type ComposerMode = 'task' | 'answer' | 'note'

export function composerMode(running: boolean, answering: boolean, notesSupported: boolean): ComposerMode {
  if (answering) return 'answer'
  if (running && notesSupported) return 'note'
  return 'task'
}

/** The waiting notes after an agent event for the open project: set by `notes`, gone when the task ends. */
export function notesAfterEvent(notes: PendingNote[], e: AgentEvent): PendingNote[] {
  if (e.type === 'notes') return e.notes
  if (e.type === 'task-end') return []
  return notes
}

/** Waiting notes only show while a task runs on a computer that takes them. */
export function visibleNotes(notes: PendingNote[], running: boolean, notesSupported: boolean): PendingNote[] {
  return running && notesSupported ? notes : []
}
