// Quick capture: a note from the Share sheet or the home-screen shortcut, added to the end of a Bible entry.
// Everything here is pure; the sending is in stores/capture.ts.

/** The entry notes go to unless the writer picks another one. */
export const INBOX_NAME = 'Inbox'

/** How many times a save is tried again after the computer says the entry changed meanwhile. */
export const MAX_SAVE_TRIES = 3

/** The computer answered, but would not add the note (a refusal, not a lost connection). Trying again won't help by itself. */
export class CaptureRefused extends Error {}

/** A note waiting on the phone until the computer can take it. */
export interface QueuedNote {
  id: string
  computerId: string
  /** The project folder on the computer. */
  folder: string
  /** For showing: the project's title when the note was written. */
  projectTitle: string
  /** The Bible entry's id, or null for the Inbox, which is made when it does not exist yet. */
  entryId: string | null
  entryName: string
  text: string
  /** When the note was written (ms). The time shown in the entry is made from this, so a retry writes the same block. */
  createdAt: number
  /** Why the computer refused it, if it did. */
  error?: string
}

export type CaptureQueue = Record<string, QueuedNote[]>

const two = (n: number): string => String(n).padStart(2, '0')

/** "2026-12-14 15:30" in the phone's own time zone. */
export function stampOf(ms: number): string {
  const d = new Date(ms)
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}`
}

/** The note as the writer typed it: line endings made plain, blank lines at either end removed. */
export function cleanNote(text: string): string {
  return text.replace(/\r\n?/g, '\n').replace(/^(?:[ \t]*\n)+/, '').replace(/\s+$/, '')
}

/** The block that goes into the entry: the time in bold on its own line, then the note. */
export function noteBlock(text: string, createdAt: number): string {
  return `**${stampOf(createdAt)}**\n${cleanNote(text)}`
}

/** True when this exact block is already in the entry, so a save whose answer was lost is not written twice. */
export function alreadyAdded(fileText: string, block: string): boolean {
  return fileText.replace(/\r\n?/g, '\n').includes(block)
}

/** The entry's text with the block added at the end, after a blank line. */
export function appendBlock(fileText: string, block: string): string {
  const base = fileText.replace(/\r\n?/g, '\n').replace(/\n+$/, '')
  return base === '' ? `${block}\n` : `${base}\n\n${block}\n`
}

/** The text shared from another app, with its subject (if any) as a first line. */
export function sharedToNote(subject: string | null | undefined, text: string | null | undefined): string {
  const s = (subject ?? '').trim()
  const t = (text ?? '').trim()
  if (s && t && s !== t) return `${s}\n${t}`
  return s || t
}

/** The Inbox among the project's entries: a "Inbox" entry of kind other first, then any entry with that name. */
export function findInbox<T extends { name: string; kind: string }>(entries: T[]): T | null {
  const named = entries.filter((e) => e.name.trim().toLowerCase() === INBOX_NAME.toLowerCase())
  return named.find((e) => e.kind === 'other') ?? named[0] ?? null
}

/** The notes waiting for one computer, oldest first. */
export function queueOf(queue: CaptureQueue, computerId: string): QueuedNote[] {
  return queue[computerId] ?? []
}

/** Adds a note at the end of its computer's queue. */
export function enqueue(queue: CaptureQueue, note: QueuedNote): CaptureQueue {
  return { ...queue, [note.computerId]: [...queueOf(queue, note.computerId), note] }
}

/** Takes a note out of the queue (nothing changes when it is not there). */
export function dequeue(queue: CaptureQueue, computerId: string, id: string): CaptureQueue {
  const list = queueOf(queue, computerId)
  if (!list.some((n) => n.id === id)) return queue
  const rest = list.filter((n) => n.id !== id)
  const { [computerId]: _gone, ...others } = queue
  return rest.length ? { ...others, [computerId]: rest } : others
}

/** Changes one waiting note (its error). */
export function patchNote(queue: CaptureQueue, computerId: string, id: string, patch: Partial<QueuedNote>): CaptureQueue {
  const list = queueOf(queue, computerId)
  if (!list.some((n) => n.id === id)) return queue
  return { ...queue, [computerId]: list.map((n) => (n.id === id ? { ...n, ...patch } : n)) }
}

/**
 * The notes to send now, in the order they were written. A note that was refused keeps its error and is skipped, and so
 * are the later notes for the same entry, so notes for one entry never reach it out of order.
 */
export function sendable(list: QueuedNote[]): QueuedNote[] {
  const blocked = new Set<string>()
  const out: QueuedNote[] = []
  for (const n of list) {
    const key = `${n.folder}\n${n.entryId ?? INBOX_NAME}`
    if (n.error) {
      blocked.add(key)
      continue
    }
    if (!blocked.has(key)) out.push(n)
  }
  return out
}

/** The queue as it was saved, kept only where it has the right shape. */
export function sanitizeQueue(raw: unknown): CaptureQueue {
  const out: CaptureQueue = {}
  if (!raw || typeof raw !== 'object') return out
  for (const [computerId, list] of Object.entries(raw as Record<string, unknown>)) {
    if (!Array.isArray(list)) continue
    const notes = list.filter(
      (n): n is QueuedNote =>
        !!n &&
        typeof n === 'object' &&
        typeof (n as QueuedNote).id === 'string' &&
        typeof (n as QueuedNote).folder === 'string' &&
        typeof (n as QueuedNote).text === 'string' &&
        typeof (n as QueuedNote).createdAt === 'number' &&
        ((n as QueuedNote).entryId === null || typeof (n as QueuedNote).entryId === 'string')
    )
    if (notes.length) out[computerId] = notes.map((n) => ({ ...n, computerId, projectTitle: String(n.projectTitle ?? ''), entryName: String(n.entryName ?? INBOX_NAME) }))
  }
  return out
}

/** "1 note waiting to be added" / "2 notes waiting to be added". */
export function waitingLine(count: number): string {
  return `${count} ${count === 1 ? 'note' : 'notes'} waiting to be added`
}

/** A project as the picker shows it. */
export interface ProjectChoice {
  folder: string
  title: string
}

/** An entry as the picker shows it. */
export interface EntryChoice {
  id: string
  name: string
  kind: string
}

/** The project the capture screen starts on: the last one a note went to, else the last one opened, else the first. */
export function defaultProject(projects: ProjectChoice[], lastCapture: string | undefined, lastOpened: string | undefined): string {
  for (const folder of [lastCapture, lastOpened]) {
    if (folder && projects.some((p) => p.folder === folder)) return folder
  }
  return projects[0]?.folder ?? ''
}

/** The entry the capture screen starts on: the Inbox if there is one, else '' (the Inbox is made when the note is added). */
export function defaultEntry(entries: EntryChoice[]): string {
  return findInbox(entries)?.id ?? ''
}
