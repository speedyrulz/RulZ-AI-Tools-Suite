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
  /** The text in the box this note was made from (UnaddedText.draft). */
  draft?: string
  /** The computer the note was written for; it is only ever sent there. */
  computerId: string
  /** The project folder on the computer. */
  folder: string
  /** For showing: the project's title when the note was written. */
  projectTitle: string
  /** The Bible entry's id, or null for the Inbox, which is made when it does not exist yet. */
  entryId: string | null
  entryName: string
  /** The writer chose the Inbox (by default, or by picking it): the same destination as entryId null. */
  inbox?: boolean
  text: string
  /** When the note was written (ms). */
  createdAt: number
  /** The block that goes into the entry, fixed when the note was written (its time included), so a retry writes the same. */
  block: string
  /**
   * How many copies of the block the entry held just before the last save request was sent, while that request's
   * outcome is unknown. A fresh read holding more copies means that save was written. Cleared only by a definite answer
   * to that save (written, a conflict, or the save request refused); an answer "error" is not one (the computer may
   * have written before it failed), nor is a refusal of a later request.
   */
  sentCount?: number
  /**
   * The entry that save was sent to, kept with `sentCount` (and cleared with it). The next delivery checks that entry
   * first: an Inbox note may find another entry named Inbox by then.
   */
  resolvedEntryId?: string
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

/**
 * The note as the computer will keep it: line endings made plain, blank lines at the start and white space at the end
 * removed, and a broken character (half of a surrogate pair, which UTF-8 cannot hold) replaced by U+FFFD as the
 * computer's UTF-8 encoding does. The computer itself only turns CRLF into LF on save and read, keeps the spaces at the
 * end of lines, and drops a byte order mark only at the very start of a file, where a note block (it starts with the
 * time) never is. So the text read back holds the block exactly as made here.
 */
export function cleanNote(text: string): string {
  return text
    .replace(/\r\n?/g, '\n')
    .replace(/^(?:[ \t]*\n)+/, '')
    .replace(/\s+$/, '')
    .replace(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g, '�')
}

/** The block that goes into the entry: the time in bold on its own line, then the note. */
export function noteBlock(text: string, createdAt: number): string {
  return `**${stampOf(createdAt)}**\n${cleanNote(text)}`
}

/** Only blank lines (or nothing) from the start of the text up to `at`, or a blank line just before it. */
function blankBefore(text: string, at: number): boolean {
  const before = text.slice(0, at)
  return /^(?:[ \t]*\n)*$/.test(before) || /\n[ \t]*\n$/.test(before)
}

/** Only blank lines (or nothing) from `at` to the end, or a blank line right after it. */
function blankAfter(text: string, at: number): boolean {
  const after = text.slice(at)
  return /^(?:\n[ \t]*)*$/.test(after) || /^\n[ \t]*\n/.test(after)
}

/**
 * How many times the block stands in the entry as a whole block: at the start of the file or after a blank line, and
 * ending at a blank line or the end of the file. A note whose text is the start of another one's is not counted inside
 * it, and two identical notes count two.
 */
export function countBlocks(fileText: string, block: string): number {
  const text = fileText.replace(/\r\n/g, '\n')
  if (!block) return 0
  let count = 0
  for (let at = text.indexOf(block); at !== -1; at = text.indexOf(block, at + 1)) {
    if (blankBefore(text, at) && blankAfter(text, at + block.length)) count++
  }
  return count
}

/** The entry's text with the block added at the end, after a blank line. */
export function appendBlock(fileText: string, block: string): string {
  // Only CRLF is made plain, as countBlocks reads it: a lone CR in the entry stays as the computer keeps it.
  const base = fileText.replace(/\r\n/g, '\n').replace(/\n+$/, '')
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

/** Changes one waiting note (its error, its count). A key set to undefined is removed. */
export function patchNote(queue: CaptureQueue, computerId: string, id: string, patch: Partial<QueuedNote>): CaptureQueue {
  const list = queueOf(queue, computerId)
  if (!list.some((n) => n.id === id)) return queue
  const apply = (n: QueuedNote): QueuedNote => {
    const next: Record<string, unknown> = { ...n, ...patch }
    for (const [k, v] of Object.entries(patch)) if (v === undefined) delete next[k]
    return next as unknown as QueuedNote
  }
  return { ...queue, [computerId]: list.map((n) => (n.id === id ? apply(n) : n)) }
}

/** Moves a note to the end of its computer's queue (it is sent after the notes already waiting). */
export function moveToEnd(queue: CaptureQueue, computerId: string, id: string): CaptureQueue {
  const list = queueOf(queue, computerId)
  const n = list.find((x) => x.id === id)
  if (!n) return queue
  return { ...queue, [computerId]: [...list.filter((x) => x.id !== id), n] }
}

/** True when the note goes to the project's Inbox (picked by default or by name). */
export function isInboxNote(n: Pick<QueuedNote, 'entryId' | 'inbox'>): boolean {
  return n.entryId === null || n.inbox === true
}

/** The destinations a note stands for: the Inbox (whichever way it was chosen) and its entry id. */
export function destKeys(n: Pick<QueuedNote, 'folder' | 'entryId' | 'inbox'>): string[] {
  const keys: string[] = []
  if (isInboxNote(n)) keys.push(`${n.folder}\n\u0000inbox`)
  if (n.entryId !== null) keys.push(`${n.folder}\n${n.entryId}`)
  return keys
}

/**
 * The notes to send now, in the order they were written. A note that was refused keeps its error and is skipped, and so
 * are the later notes for the same destination, so notes for one entry never reach it out of order. `held` notes (not
 * kept on the phone yet, or waiting for the open entry to be saved) hold back the ones behind them the same way.
 */
export function sendable(list: QueuedNote[], held: (n: QueuedNote) => boolean = () => false): QueuedNote[] {
  const roots = blockers(list, held)
  return list.filter((n) => !roots.has(n.id))
}

/** The earlier refused (or held) note this one waits for, or null when it can be sent (or is the refused one itself). */
export function waitingFor(list: QueuedNote[], id: string, held: (n: QueuedNote) => boolean = () => false): QueuedNote | null {
  const root = blockers(list, held).get(id)
  return root && root.id !== id ? root : null
}

/** For each note that can't be sent now: the refused or held note at the head of its line (itself, if it is one). */
function blockers(list: QueuedNote[], held: (n: QueuedNote) => boolean): Map<string, QueuedNote> {
  const byKey = new Map<string, QueuedNote>()
  const out = new Map<string, QueuedNote>()
  for (const n of list) {
    const keys = destKeys(n)
    const before = keys.map((k) => byKey.get(k)).find((x) => !!x)
    const root = before ?? (n.error || held(n) ? n : undefined)
    if (!root) continue
    out.set(n.id, root)
    // A note held back holds back the ones behind it too, for each of its destinations.
    for (const k of keys) if (!byKey.has(k)) byKey.set(k, root)
  }
  return out
}

/** The queue as it was saved, kept only where it has the right shape. Notes saved by 0.17.0 get their block now. */
/** sanitizeQueue(), and whether it is all there was: something that is no note was left out otherwise. */
export function storedQueue(raw: unknown): { value: CaptureQueue; sound: boolean } {
  const value = sanitizeQueue(raw)
  const lists = raw && typeof raw === 'object' && !Array.isArray(raw) ? Object.entries(raw) : null
  return { value, sound: !!lists && lists.every(([id, list]) => Array.isArray(list) && list.length === (value[id]?.length ?? 0)) }
}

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
    if (!notes.length) continue
    out[computerId] = notes.map((n) => {
      const note: QueuedNote = {
        id: n.id,
        computerId,
        folder: n.folder,
        projectTitle: String(n.projectTitle ?? ''),
        entryId: n.entryId,
        entryName: String(n.entryName ?? INBOX_NAME),
        text: n.text,
        createdAt: n.createdAt,
        block: typeof n.block === 'string' && n.block ? n.block : noteBlock(n.text, n.createdAt)
      }
      if (n.inbox === true) note.inbox = true
      if (typeof n.draft === 'string' && n.draft) note.draft = n.draft
      if (typeof n.sentCount === 'number' && Number.isInteger(n.sentCount) && n.sentCount >= 0) {
        note.sentCount = n.sentCount
        if (typeof n.resolvedEntryId === 'string' && n.resolvedEntryId) note.resolvedEntryId = n.resolvedEntryId
      }
      if (typeof n.error === 'string' && n.error) note.error = n.error
      return note
    })
  }
  return out
}

/**
 * The text left in the quick note box after an add: cleared only when it still holds exactly the text that was added,
 * in the same draft (`sameDraft`: no shared text came into the box, and it was not emptied for one, since the add).
 * Another draft with the same text (two identical shares) stays.
 */
export function draftAfterAdd(submitted: string, current: string, sameDraft = true): string {
  return sameDraft && current === submitted ? '' : current
}

/** A quick note text that was not added yet. `draft` names the one that was in the box. */
export interface UnaddedText {
  text: string
  draft?: string
}

/** The stored texts of quick notes not added yet, oldest first: only what is text. */
export function storedTexts(raw: unknown): { value: UnaddedText[]; sound: boolean } {
  if (!Array.isArray(raw)) return { value: [], sound: false }
  const value = raw.filter((t): t is UnaddedText => !!t && typeof t === 'object' && typeof (t as UnaddedText).text === 'string' && !!cleanNote((t as UnaddedText).text))
  return { value, sound: value.length === raw.length }
}

/**
 * The texts without the one a kept note was made from: the app was closed between keeping the note and emptying the
 * box. Compared by draft, since another note may well have the same text, and by text, since the box may have gone on.
 */
export function notKeptYet(texts: UnaddedText[], queue: CaptureQueue): UnaddedText[] {
  const notes = Object.values(queue).flat()
  return texts.filter((t) => !t.draft || !notes.some((n) => n.draft === t.draft && n.text === cleanNote(t.text)))
}

/**
 * What Back (or Cancel) does on the quick note layer. `phase`: 'saving' while the note being added is not yet kept on
 * the phone, 'kept' once it is (it may still be on its way to the computer), 'idle' otherwise. `waiting`: shared texts
 * not yet in the box; with one waiting, 'next' shows it instead of closing (as after an add or a discard).
 * `sameDraft`: as for draftAfterAdd.
 */
export function captureBack(s: {
  asking: boolean
  phase: 'idle' | 'saving' | 'kept'
  text: string
  submitted: string
  waiting?: number
  sameDraft?: boolean
}): 'keep-writing' | 'wait' | 'ask' | 'close' | 'next' {
  // The "Discard this note?" question is showing: Back closes it, and the writer goes on writing.
  if (s.asking) return 'keep-writing'
  if (s.phase === 'saving') return 'wait'
  // Once kept, the note's own text is safe; only text typed since then (or another draft) would be lost.
  const draft = s.phase === 'kept' ? draftAfterAdd(s.submitted, s.text, s.sameDraft ?? true) : s.text
  if (cleanNote(draft)) return 'ask'
  return (s.waiting ?? 0) > 0 ? 'next' : 'close'
}

/** How a submit ended (the store's `submit` answers this). */
export type SubmitResult =
  | { status: 'added' }
  /**
   * Kept on the phone. `behind`: it waits for an earlier note to the same entry that the computer refused. `hold`: why
   * it waits. `unconfirmed`: its save got no answer, so whether it was added is not known yet.
   */
  | { status: 'queued'; behind?: boolean; hold?: string; unconfirmed?: boolean }
  /**
   * The computer refused it: it waits on the phone with its error (see the waiting notes). `unconfirmed`: the answer
   * was "error", or came for a later request after a save without an answer: the note may be in the entry already.
   */
  | { status: 'refused'; error: string; unconfirmed?: boolean }
  /** Nothing was kept or sent: the text stays in the box. */
  | { status: 'failed'; error: string }

/** A note whose last save got no answer, or the answer "error": it may be in its entry already (a count is stored). */
export function isUnconfirmed(n: Pick<QueuedNote, 'sentCount'>): boolean {
  return n.sentCount !== undefined
}

const UNCONFIRMED = 'could not be confirmed; Try again checks whether it was added'

/**
 * The line a waiting note shows while its outcome is unknown, or null. Not while it is being sent (`sending`): every
 * save stores a count for as long as its request is on its way.
 */
export function unconfirmedLine(n: Pick<QueuedNote, 'sentCount'>, sending = false): string | null {
  return !sending && isUnconfirmed(n) ? `Adding it ${UNCONFIRMED}.` : null
}

/**
 * Whether the quick note box takes the next shared text now: it is empty, no question is showing, and the note being
 * added (if any) is kept on the phone already.
 */
export function takesNextShare(s: { phase: 'idle' | 'saving' | 'kept'; asking: boolean; text: string; waiting: number }): boolean {
  return s.phase !== 'saving' && !s.asking && !s.text.trim() && s.waiting > 0
}

/** The question before a waiting note is deleted. */
export function deleteQuestion(n: Pick<QueuedNote, 'sentCount'>): string {
  return isUnconfirmed(n) ? `Delete this note? Adding it ${UNCONFIRMED}.` : 'Delete this note? It is not added anywhere.'
}

/** What the quick note screen says after a submit (null: nothing; an added note closes the screen or clears the box). */
export function submitMessage(r: SubmitResult, target: string, computer: string): { kind: 'kept' | 'refused'; message: string } | null {
  if (r.status === 'added' || r.status === 'failed') return null
  const where = 'The note waits on the phone with the other waiting notes (on the Projects page)'
  if (r.status === 'refused') {
    if (r.unconfirmed) {
      // Not sent elsewhere while it may be in the entry already.
      return { kind: 'refused', message: `Adding the note to ${target} ${UNCONFIRMED}. ${computer} answered: ${r.error} ${where}, where you can try again or copy it.` }
    }
    return { kind: 'refused', message: `${computer} did not add it: ${r.error} ${where}, where you can try again, send it to another entry or copy it.` }
  }
  if (r.unconfirmed) {
    return { kind: 'kept', message: `Saved on the phone. Adding it to ${target} ${UNCONFIRMED} (with the waiting notes on the Projects page); it is also checked when ${computer} is reachable.` }
  }
  if (r.behind) return { kind: 'kept', message: `Saved on the phone. It waits for an earlier note to ${target} that ${computer} refused; see the waiting notes on the Projects page.` }
  if (r.hold) return { kind: 'kept', message: `Saved on the phone. ${r.hold}` }
  return { kind: 'kept', message: `Saved on the phone. It is added to ${target} when ${computer} is reachable.` }
}

/** The toast for a submit that ended after the quick note screen was closed (null: none). */
export function closedToast(r: SubmitResult, target: string, computer: string): { kind: 'success' | 'error' | 'info'; text: string } | null {
  if (r.status === 'added') return { kind: 'success', text: `Added to ${target}.` }
  if (r.status === 'failed') return { kind: 'error', text: r.error }
  if (r.status === 'queued') {
    // Its save got no answer: say so; a note that only waits says nothing.
    return r.unconfirmed ? { kind: 'info', text: `Adding the note to ${target} ${UNCONFIRMED}. It waits with the other waiting notes on the Projects page.` } : null
  }
  if (r.unconfirmed) return { kind: 'error', text: `Adding the note to ${target} ${UNCONFIRMED}. ${computer} answered: ${r.error} It waits with the other waiting notes on the Projects page.` }
  return { kind: 'error', text: `${computer} did not add the note: ${r.error} It waits with the other waiting notes on the Projects page.` }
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

/**
 * The entry choice after the project's entry list was loaded (again). '' is the Inbox to be made. A choice the writer
 * made stays while its entry is in the list; when it is gone, `gone` names it and the writer chooses again. An untouched
 * choice follows the Inbox.
 */
export function nextEntryChoice(
  current: { entryId: string; touched: boolean; name: string },
  entries: EntryChoice[]
): { entryId: string; gone: string | null } {
  if (!current.touched) return { entryId: defaultEntry(entries), gone: null }
  if (current.entryId === '') return { entryId: defaultEntry(entries), gone: null }
  if (entries.some((e) => e.id === current.entryId)) return { entryId: current.entryId, gone: null }
  return { entryId: '', gone: current.name || 'The entry' }
}

/**
 * The project choice after the list of projects changed. The choice stays while the project is listed, or while the
 * list is empty (not loaded yet); a computer switch (`reset`) or a project that is gone picks the default again.
 */
export function nextProjectChoice(current: string, projects: ProjectChoice[], fallback: string, reset: boolean): string {
  if (reset) return fallback
  if (current && (projects.length === 0 || projects.some((p) => p.folder === current))) return current
  return fallback
}
