import { describe, expect, it } from 'vitest'
import type { AgentEvent, TaskRecord, TimelineItem } from '../src/shared/types'
import { composerMode, notesAfterEvent, visibleNotes } from '../src/lib/composerLogic'
import { copyTextOf, editStartText, hasMessageActions, messageActions, whyNotDelete, whyNotRedo } from '../src/lib/history'

const task = (id: string, extra: Partial<TaskRecord> = {}): TaskRecord => ({ id, title: `Task ${id}`, startedAt: 1, outcome: 'done', steps: [], files: [], ...extra }) as TaskRecord
const user = (id: string, taskId: string, extra: Record<string, unknown> = {}): TimelineItem => ({ id, kind: 'user', text: `ask ${id}`, taskId, ...extra }) as TimelineItem
const reply = (id: string, taskId: string, text = `reply ${id}`): TimelineItem => ({ id, kind: 'assistant', text, taskId })
const notice = (id: string, taskId: string): TimelineItem => ({ id, kind: 'notice', text: 'Stopped', tone: 'info', taskId }) as TimelineItem

const timeline = [user('u1', 't1'), reply('a1', 't1'), user('u2', 't2'), user('n2', 't2', { note: 'queued' }), reply('a2', 't2'), notice('x2', 't2')]
const tasks = [task('t1'), task('t2')]

describe('message actions', () => {
  it('offers Run again and Edit only on the latest request, and not while running', () => {
    expect(messageActions(timeline, tasks, timeline[2], false, true).redo).toBe(true)
    expect(messageActions(timeline, tasks, timeline[0], false, true).redo).toBe(false) // older request
    expect(messageActions(timeline, tasks, timeline[3], false, true).redo).toBe(false) // a note
    expect(messageActions(timeline, tasks, timeline[4], false, true).redo).toBe(false) // a reply
    expect(messageActions(timeline, tasks, timeline[2], true, true).redo).toBe(false) // task running
  })
  it('Delete shows for requests, notes and replies, greyed with a reason when it cannot be used', () => {
    expect(messageActions(timeline, tasks, timeline[1], false, true)).toMatchObject({ delete: true, deleteWhy: null })
    expect(messageActions(timeline, tasks, timeline[2], false, true)).toMatchObject({ delete: true, deleteWhy: null })
    expect(messageActions(timeline, tasks, timeline[3], false, true).deleteWhy).toMatch(/belong to their request/)
    expect(messageActions(timeline, tasks, timeline[1], true, true).deleteWhy).toMatch(/Wait for the task/)
    const changed = [task('t1'), task('t2', { files: [{ path: 'a.txt', change: 'created' }] })]
    expect(messageActions(timeline, changed, timeline[2], false, true).deleteWhy).toMatch(/Undo it first/)
    expect(messageActions(timeline, changed, timeline[2], false, true).undoesFiles).toBe(true)
    const undone = [task('t1'), task('t2', { files: [{ path: 'a.txt', change: 'created' }], undone: true })]
    expect(messageActions(timeline, undone, timeline[2], false, true)).toMatchObject({ deleteWhy: null, undoesFiles: false })
  })
  it('a request with changed files and no restore point cannot run again', () => {
    const t = [task('t1'), task('t2', { files: [{ path: 'a.txt', change: 'changed' }] })]
    expect(whyNotRedo(timeline, t, 'u2', false)).toMatch(/no restore point/)
    const ok = [task('t1'), task('t2', { files: [{ path: 'a.txt', change: 'changed' }], snapshot: { kind: 'git', commit: 'abc' } })]
    expect(whyNotRedo(timeline, ok, 'u2', false)).toBeNull()
  })
  it('hides Delete, Run again and Edit for a computer older than 0.12.0, Copy stays', () => {
    expect(messageActions(timeline, tasks, timeline[2], false, false)).toEqual({ copy: true, delete: false, deleteWhy: null, redo: false, undoesFiles: false })
  })
  it('notices have no actions', () => {
    expect(messageActions(timeline, tasks, timeline[5], false, true)).toMatchObject({ copy: false, delete: false, redo: false })
    expect(hasMessageActions(timeline[5], true)).toBe(false)
    expect(whyNotDelete(timeline, tasks, 'x2', false)).toBe('This message is gone.')
  })
  it('the more button shows when there is something in the sheet', () => {
    expect(hasMessageActions(timeline[1], false)).toBe(true) // text to copy
    expect(hasMessageActions(reply('a9', 't2', '   '), false)).toBe(false) // nothing to copy, nothing to change
    expect(hasMessageActions(reply('a9', 't2', '   '), true)).toBe(true) // Delete
  })
  it('Copy gives the answer without the thinking, and nothing for a PDF-only message', () => {
    expect(copyTextOf(reply('a', 't', '<think>hmm</think>The answer.'))).toBe('The answer.')
    const pdf = user('u', 't', { text: 'Attached 2 PDFs', attachments: [{ id: 'a', name: 'a.pdf', pages: 1, bytes: 1 }, { id: 'b', name: 'b.pdf', pages: 1, bytes: 1 }] })
    expect(copyTextOf(pdf)).toBe('')
    expect(editStartText(pdf as Extract<TimelineItem, { kind: 'user' }>)).toBe('')
    expect(editStartText(timeline[2] as Extract<TimelineItem, { kind: 'user' }>)).toBe('ask u2')
  })
})

describe('composer mode and waiting notes', () => {
  it('a running task takes notes only on a computer with 0.11.0 or later', () => {
    expect(composerMode(true, false, true)).toBe('note')
    expect(composerMode(true, false, false)).toBe('task') // as before: the stop button, nothing sends
    expect(composerMode(false, false, true)).toBe('task')
    expect(composerMode(true, true, true)).toBe('answer') // a question comes first
    expect(composerMode(false, true, false)).toBe('answer')
  })
  it('keeps the notes the computer sends and clears them when the task ends', () => {
    const notes = [{ id: 'n1', text: 'use blue' }]
    expect(notesAfterEvent([], { type: 'notes', projectPath: 'p', notes })).toEqual(notes)
    expect(notesAfterEvent(notes, { type: 'notes', projectPath: 'p', notes: [] })).toEqual([])
    expect(notesAfterEvent(notes, { type: 'task-end', projectPath: 'p', task: task('t') } as AgentEvent)).toEqual([])
    expect(notesAfterEvent(notes, { type: 'status', projectPath: 'p', status: { phase: 'idle' } } as AgentEvent)).toBe(notes)
  })
  it('waiting notes only show while a task runs on a computer that takes them', () => {
    const notes = [{ id: 'n1', text: 'x' }]
    expect(visibleNotes(notes, true, true)).toBe(notes)
    expect(visibleNotes(notes, false, true)).toEqual([])
    expect(visibleNotes(notes, true, false)).toEqual([])
  })
})
