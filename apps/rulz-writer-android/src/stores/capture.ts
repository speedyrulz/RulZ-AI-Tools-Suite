import { registerPlugin, type PluginListenerHandle } from '@capacitor/core'
import { toast } from 'sonner'
import { create } from 'zustand'
import type { NovelProjectState, NovelSaveResult } from '@shared/novel'
import {
  appendBlock,
  CaptureRefused,
  cleanNote,
  countBlocks,
  dequeue,
  enqueue,
  findInbox,
  isInboxNote,
  INBOX_NAME,
  isUnconfirmed,
  MAX_SAVE_TRIES,
  moveToEnd,
  patchNote,
  queueOf,
  sanitizeQueue,
  sendable,
  sharedToNote,
  stampOf,
  storedQueue,
  storedTexts,
  notKeptYet,
  waitingFor,
  type CaptureQueue,
  type EntryChoice,
  type ProjectChoice,
  type UnaddedText,
  type QueuedNote,
  type SubmitResult
} from '../lib/capture'
import { mustKeep, RETRY_MS } from '../lib/autosave'
import { errorMessage } from '../lib/format'
import { isNative, loadPref, savePref, type PrefTrouble } from '../lib/native'
import { entryPath } from '../lib/outlineOps'
import { link, RemoteError } from '../lib/remote'
import { stopReading } from '../lib/speech'
import { draftNeedsOwner, hasDraftNow, loadDrafts, useDrafts, useEntry } from './editor'
import { currentComputer, linkedComputerId } from './link'
import { useProject } from './project'
import { holdProject, holdProjects, openProject } from './projectUse'
import { useUi } from './ui'

// Quick capture: notes from the Share sheet or the "Quick note" shortcut, added to the end of a Bible entry on the
// computer. A note is written to the phone's preferences first, so it survives the app closing and a missing computer.
//
// The rules that keep a note from being lost, added twice or added to the wrong place:
// - Every request of quick notes (adding notes and loading entry lists) runs one at a time, in one queue.
// - Quick notes holds every project it opens until the notes are sent (or the list is read), and never sends a close
//   itself: the phone has one owner id on the computer, shared with the app's own open project, so a close would close the
//   app's project too. stores/projectUse.ts closes a project when nothing holds it and it is not on screen. One closed
//   under a note all the same ("not open on this phone") is opened again and the step tried once more.
// - A note goes only to the computer it was written for, and only on the connection its delivery started on: after
//   every wait both are checked again, and on a change the delivery stops and the note stays where it is.
// - Before each save the entry is read, the copies of the note's block in it are counted (whole blocks only), and that
//   count is stored with the note in Preferences, with the entry's id, before the request goes out. When a save gets no
//   answer, the next try counts again in that same entry first: more copies than stored means the save was written. The
//   count goes only with a definite answer to that save (written, a conflict, or the save request refused), or when that
//   entry is gone; while it stays, the note is not sent elsewhere.
// - A note for the Inbox (by default or picked by name) goes to the entry named Inbox at the time of each delivery.
// - A note for the entry open in the phone's Bible editor waits until that entry is saved, so a later "Keep mine" in
//   the editor cannot drop it. (Typing that starts while the save is on its way can still meet a conflict there; the
//   editor's conflict sheet shows the computer's text, note included.)
// - A note for an entry with unsent text on this phone (a draft) waits until that text is sent: the note would change
//   the entry under the draft, which could then only be sent by asking the owner.

// A text not added yet (shared into the app, or in the box of the quick note screen) is only on this phone too: it is
// kept in Preferences as it is typed, and is back in the box after Android closed the app in the background.

interface SharedItem {
  text?: string
  subject?: string
}
interface CapturePlugin {
  /** The texts shared into the app and not handled yet, oldest first (`items`; older builds: one `text`); asking clears them. */
  getPending(): Promise<{ pending?: boolean; items?: SharedItem[]; text?: string; subject?: string }>
  addListener(event: 'share', fn: () => void): Promise<PluginListenerHandle>
}
const Capture = registerPlugin<CapturePlugin>('Capture')

const QUEUE_KEY = 'captureQueue'
const UNADDED_KEY = 'captureUnadded'
const LAST_CAPTURE_KEY = 'captureLastProject'
const LAST_OPENED_KEY = 'captureLastOpened'
const CACHE_KEY = 'captureCache'

const READ_ONLY = 'This entry can’t be changed from the phone (it isn’t plain text).'
const NOT_KEPT = 'The phone could not keep the note, so nothing was sent. Try again, or copy the text.'
const QUEUE_UNREADABLE = 'The phone could not read the notes that wait on it, so this one was not kept and nothing was sent. Try again in a moment, or copy the text.'
const COUNT_NOT_KEPT = 'The phone could not update its list of waiting notes, so the note was not sent. Try again.'
const NOT_OPEN = /not open/i

interface Cache {
  projects: Record<string, ProjectChoice[]>
  entries: Record<string, Record<string, EntryChoice[]>>
}

/** Where a note goes. `inbox`: the writer chose the project's Inbox (by default or by picking it). */
export interface Destination {
  folder: string
  projectTitle: string
  entryId: string | null
  entryName: string
  inbox?: boolean
}

export type { SubmitResult }

/** Why a note is held on the phone for now; not kept in Preferences (it is checked again on every try). */
interface Hold {
  message: string
  folder: string
  path: string
  entryName: string
}

interface CaptureStore {
  queue: CaptureQueue
  /** Texts shared into the app, oldest first, not yet taken by the capture screen. */
  incoming: { id: number; text: string }[]
  /** The text in the box of the quick note screen that is not kept as a note yet. */
  box: string
  /** The note being sent right now. */
  sendingId: string | null
  /** Notes held back for now (the entry has unsent text, in the Bible editor or waiting on the phone), by note id. */
  holds: Record<string, Hold>
  /** Per computer: the project the last note went to, and the last project opened. */
  lastCapture: Record<string, string>
  lastOpened: Record<string, string>
  cache: Cache
  init: () => Promise<void>
  /** The capture screen took this shared text into its box. */
  dropIncoming: (id: number) => void
  /** The quick note screen's text changed (empty: added, or discarded). */
  setBox: (text: string) => void
  /** Remembers the projects of the current computer, for the picker while it is not reachable. */
  rememberProjects: (projects: ProjectChoice[]) => void
  /** The entries of a project: from the open project, from the computer, or from the last list seen; null when none is known. */
  loadEntries: (folder: string) => Promise<EntryChoice[] | null>
  /** The entries of a project as last seen on this computer, at once. */
  cachedEntries: (folder: string) => EntryChoice[] | null
  /**
   * Keeps a note on the phone and sends it. Answers once this note has an outcome (added, refused, or left waiting);
   * the rest of the queue goes on after that. `onKept`: called once the note is kept in Preferences (it is safe then).
   */
  submit: (req: Destination & { text: string; computerId?: string; onKept?: () => void }) => Promise<SubmitResult>
  /** Sends the waiting notes of the current computer, in order, if it is reachable. */
  flush: () => Promise<void>
  /** Tries a refused or held note again (or all of them). */
  retry: (id?: string) => Promise<void>
  /** Sends a note the computer refused to another project or entry instead. */
  retarget: (id: string, to: Destination) => Promise<void>
  remove: (id: string) => Promise<void>
}

let initPromise: Promise<void> | null = null
let shareCount = 0
/** Counts changes of the link's state: a new connection (or a lost one) is a new number. */
let linkGen = 0

/** Every request of quick notes, one after the other. */
let chain: Promise<unknown> = Promise.resolve()
function serial<T>(fn: () => Promise<T>): Promise<T> {
  const run = chain.then(fn, fn)
  chain = run.catch(() => undefined)
  return run
}

/** The computer or the connection changed during a delivery: stop, and leave the note as it is. */
class Moved extends Error {}
/** A definite answer to a save request that wrote nothing (refused, read-only, ...): the note's stored count goes. */
class SaveRefused extends CaptureRefused {}
/** The entry is not there any more: nothing can be added to it twice, so the note's stored count goes too. */
class EntryGone extends CaptureRefused {}
/** The note waits on the phone for now (the entry has unsent text). */
class Held extends Error {
  constructor(readonly hold: Hold) {
    super(hold.message)
  }
}

/** The computer and the connection a delivery runs on. */
interface Lease {
  computerId: string
  gen: number
}
/**
 * A live connection to this computer: connected, the socket belongs to it (the link store names a new computer before
 * it switches the socket), and it is the current computer.
 */
const liveFor = (computerId: string): boolean => link.connected && linkedComputerId() === computerId && currentComputer()?.id === computerId
const leaseFor = (computerId: string): Lease | null => (liveFor(computerId) ? { computerId, gen: linkGen } : null)
const valid = (l: Lease): boolean => linkGen === l.gen && liveFor(l.computerId)
const keep = (l: Lease): void => {
  if (!valid(l)) throw new Moved('The computer or the connection changed.')
}

/** A refusal: the computer answered, or the note itself can't be added. Anything else is taken as a lost connection. */
export function isRefusal(e: unknown): boolean {
  return e instanceof RemoteError || e instanceof CaptureRefused
}

function saveFailure(r: Exclude<NovelSaveResult, { ok: true }>): string {
  switch (r.reason) {
    case 'readOnly':
      return READ_ONLY
    case 'blocked':
      return 'This project is read-only until a damaged file in it is fixed on the computer.'
    case 'journal':
      return 'The entry has unsaved changes on the computer.'
    case 'error':
      return r.error
    default:
      return 'The entry could not be saved.'
  }
}

const entriesOf = (state: Pick<NovelProjectState, 'bible'>): EntryChoice[] => state.bible.map((e) => ({ id: e.id, name: e.name, kind: e.kind }))
const goneMessage = (name: string): string => `“${name}” is not in the project any more. Send the note to another entry, or copy it.`

/**
 * Runs one request of a delivery. A refusal because the project is not open (something closed it for the whole phone)
 * opens it again and runs the request once more. Every answer is checked against the lease.
 */
async function call<T>(l: Lease, folder: string, fn: () => Promise<T>): Promise<T> {
  try {
    const r = await fn()
    keep(l)
    return r
  } catch (e) {
    keep(l)
    if (!(e instanceof RemoteError) || !NOT_OPEN.test(e.message)) throw e
  }
  await openProject(folder)
  keep(l)
  const r = await fn()
  keep(l)
  return r
}

/** A note can't go to the entry now: it has unsent text, in the Bible editor or waiting on the phone. */
function entryBusy(folder: string, path: string): boolean {
  return editorBusy(folder, path) || hasDraftNow(folder, path)
}

/** The entry is open in the phone's Bible editor with something the computer has not confirmed. */
function editorBusy(folder: string, path: string): boolean {
  const s = useEntry.getState()
  const b = s.buffer
  if (!b || b.folder !== folder || b.path.toLowerCase() !== path.toLowerCase()) return false
  return mustKeep(b) || b.saving !== null || !!s.offer || s.applying || s.leaving
}

function waitMessage(folder: string, path: string, entryName: string): string {
  if (editorBusy(folder, path)) return `Waits until “${entryName}”, open in the Bible tab, is saved.`
  if (draftNeedsOwner(folder, path)) return `“${entryName}” has text on this phone that needs you first (see the waiting texts on the Projects page). The note is added after that.`
  return `Waits until your text in “${entryName}” is sent.`
}
const holdFor = (folder: string, path: string, entryName: string): Hold => ({ message: waitMessage(folder, path, entryName), folder, path, entryName })

/** Typing in the quick note box is written at most this long after a key. */
const UNADDED_MS = 1000
let writeUnadded: (() => Promise<void>) | null = null
/** Writes the quick note text that is not added yet at once (the app goes to the background). */
export async function keepUnaddedNow(): Promise<void> {
  await writeUnadded?.()
}

/** Opens the capture layer over whatever is on screen (reading aloud stops). */
export function openCapture(): void {
  stopReading()
  useUi.getState().openCapture()
}

let saving: Promise<unknown> = Promise.resolve()
/**
 * The stored queue has been read. While it can't be, nothing is written to its key (that would replace every stored
 * note), so no note can be kept either; it is read again every few seconds, and before every write.
 */
let queueKnown = false
let queueRetry: ReturnType<typeof setTimeout> | null = null

export const useCapture = create<CaptureStore>((set, get) => {
  link.onState(() => {
    linkGen++
  })

  /** Notes whose first write to Preferences has not been confirmed: not sent, and not written by other saves. */
  const holding = new Set<string>()
  const isHeld = (n: QueuedNote): boolean => holding.has(n.id) || !!get().holds[n.id]

  /** Reads the stored notes and puts them before those made since the start. False when the phone did not give them. */
  const readQueue = async (): Promise<boolean> => {
    let why = null as PrefTrouble | null
    const stored = sanitizeQueue(await loadPref<CaptureQueue>(QUEUE_KEY, {}, (t) => (why = t), storedQueue))
    if (queueKnown) return true
    if (why === 'failed') {
      if (!queueRetry) toast.error('The phone could not read the quick notes that wait on it. Nothing was deleted, and it is tried again.')
      else clearTimeout(queueRetry)
      queueRetry = setTimeout(() => void readQueue().then((ok) => (ok ? flush() : undefined)), RETRY_MS)
      return false
    }
    if (why === 'unreadable') toast.error(`${Object.keys(stored).length ? 'Some of the' : 'The'} quick notes that waited on this phone are damaged and could not be read. They were put aside on the phone, not deleted.`)
    queueKnown = true
    if (queueRetry) clearTimeout(queueRetry)
    queueRetry = null
    set((s) => {
      const queue = { ...stored }
      for (const [id, list] of Object.entries(s.queue)) queue[id] = [...queueOf(stored, id), ...list.filter((n) => !queueOf(stored, id).some((x) => x.id === n.id))]
      return { queue }
    })
    return true
  }

  /**
   * Saves the latest queue; saves run one after the other so an older one can't land last. `confirm`: the new note
   * this save keeps for the first time (other saves leave notes out until their own first save succeeded).
   */
  const persist = (confirm?: string): Promise<boolean> => {
    const run = saving.then(async () => {
      if (!queueKnown && !(await readQueue())) return false
      let q = get().queue
      if (holding.size) {
        const out: CaptureQueue = {}
        for (const [id, list] of Object.entries(q)) {
          const kept = list.filter((n) => !holding.has(n.id) || n.id === confirm)
          if (kept.length) out[id] = kept
        }
        q = out
      }
      // Only an explicit false is a failure.
      const ok = (await savePref(QUEUE_KEY, q)) !== false
      if (ok && confirm) holding.delete(confirm)
      return ok
    })
    saving = run.catch(() => false)
    return run.then(
      (ok) => ok,
      () => false
    )
  }
  const change = (fn: (q: CaptureQueue) => CaptureQueue): Promise<boolean> => {
    set((s) => ({ queue: fn(s.queue) }))
    return persist()
  }
  const saveCache = (cache: Cache): void => {
    set({ cache })
    void savePref(CACHE_KEY, cache)
  }
  const rememberEntries = (computerId: string, folder: string, entries: EntryChoice[]): void => {
    const cache = get().cache
    if (JSON.stringify(cache.entries[computerId]?.[folder]) === JSON.stringify(entries)) return
    saveCache({ ...cache, entries: { ...cache.entries, [computerId]: { ...cache.entries[computerId], [folder]: entries } } })
  }

  /** Saves the open entry's typing first; throws Held when it still has something unconfirmed (a conflict, a draft offer). */
  const settleEditor = async (l: Lease, folder: string, path: string, entryName: string): Promise<void> => {
    if (!entryBusy(folder, path)) return
    const s = useEntry.getState()
    if (editorBusy(folder, path) && !s.buffer?.conflict && !s.offer) {
      await s.saveNow()
      keep(l)
    }
    if (entryBusy(folder, path)) throw new Held(holdFor(folder, path, entryName))
  }

  /**
   * Adds one note to its entry, or finds that a save whose answer was lost already did. Returns normally when the note
   * is in the entry; throws CaptureRefused or RemoteError (refused), Held (waits), Moved (stop), or a lost connection.
   */
  const deliver = async (id: string, l: Lease): Promise<void> => {
    keep(l)
    const now = (): QueuedNote | undefined => queueOf(get().queue, l.computerId).find((n) => n.id === id)
    const first = now()
    if (!first) return
    const folder = first.folder
    // Whether an entry has unsent text is known once the drafts have been read. (If they can't be, the note goes: the
    // worst that can follow is a question to the owner about the two texts.)
    await loadDrafts()
    keep(l)
    // Opened at every delivery: it is harmless when already open, and the entry list is fresh.
    const state = await call(l, folder, () => openProject(folder))
    rememberEntries(l.computerId, folder, entriesOf(state))
    // A save whose outcome is unknown is checked in the entry it was sent to, before the destination is looked up again
    // (an Inbox note may find another entry named Inbox by now). More copies there than before: it was written.
    const sentTo = first.sentCount !== undefined ? first.resolvedEntryId : undefined
    if (sentTo !== undefined) {
      const sentPath = entryPath(sentTo)
      // Unsaved typing in the editor for that entry is saved first: a later "Keep mine" there could take the note out
      // again after it was taken as added.
      await settleEditor(l, folder, sentPath, first.entryName)
      // Read by its path, not looked up in the entry list (the computer leaves out entries it could not read). Only an
      // empty hash says the entry is gone: nothing can be added twice there. A read error keeps the count.
      const sent = await call(l, folder, () => link.invoke('novel:readFile', folder, sentPath))
      if (sent.hash === '') throw new EntryGone(goneMessage(first.entryName))
      const note = now()
      if (!note) return
      if (note.sentCount !== undefined && countBlocks(sent.text, note.block) > note.sentCount) {
        // Typing may have started while the entry was read: it waits, and the check runs again.
        if (entryBusy(folder, sentPath)) throw new Held(holdFor(folder, sentPath, first.entryName))
        return
      }
    }
    let entryId = first.entryId ?? ''
    if (isInboxNote(first)) {
      // The Inbox, picked by default or by name, is one destination: the entry named Inbox now (an id kept with the
      // note may belong to an entry renamed since), or made when there is none.
      // The entry the last save went to still exists but the list leaves it out (the computer could not read it for the
      // list): looking the Inbox up by name now could make a second one. The note waits, keeping its count.
      if (sentTo !== undefined && !state.bible.some((e) => e.id === sentTo)) {
        throw new Error(`${first.entryName} could not be read on the computer just now. The note waits and is tried again.`)
      }
      const inbox = findInbox(state.bible)
      entryId = inbox ? inbox.id : (await call(l, folder, () => link.invoke('novel:createEntry', folder, INBOX_NAME, 'other'))).id
    } else if (first.sentCount === undefined && !state.bible.some((e) => e.id === entryId)) {
      // An entry chosen by itself goes by its id. With a count stored the list is not trusted for this (it leaves out
      // entries the computer could not read): the read below finds out (an empty hash: gone).
      throw new EntryGone(goneMessage(first.entryName))
    }
    const path = entryPath(entryId)
    for (let attempt = 0; attempt < MAX_SAVE_TRIES; attempt++) {
      await settleEditor(l, folder, path, first.entryName)
      const file = await call(l, folder, () => link.invoke('novel:readFile', folder, path))
      if (file.readOnly) throw new CaptureRefused(READ_ONLY)
      // A path that is not there reads as empty text with an empty hash. Saving would make a file with only the note.
      if (file.hash === '') throw new EntryGone(goneMessage(first.entryName))
      const note = now()
      if (!note) return
      const count = countBlocks(file.text, note.block)
      // A save whose answer never came was written: the entry holds one more copy than before it. Only the entry that
      // save went to counts (a note kept without that entry is from a build that went by the same entry).
      if (note.sentCount !== undefined && (note.resolvedEntryId ?? entryId) === entryId && count > note.sentCount) return
      // Checked again right before the save: typing may have started while the file was read.
      if (entryBusy(folder, path)) throw new Held(holdFor(folder, path, first.entryName))
      if (!(await change((q) => patchNote(q, l.computerId, id, { sentCount: count, resolvedEntryId: entryId })))) {
        // Not stored, and no save went out: the note keeps the count (and its entry) it had.
        set((s) => ({ queue: patchNote(s.queue, l.computerId, id, { sentCount: note.sentCount, resolvedEntryId: note.resolvedEntryId }) }))
        throw new CaptureRefused(COUNT_NOT_KEPT)
      }
      keep(l)
      let result: NovelSaveResult
      try {
        result = await call(l, folder, () => link.invoke('novel:saveFile', { folder, path, text: appendBlock(file.text, note.block), baseHash: file.hash }))
      } catch (e) {
        // The computer refused the save request itself: nothing was written.
        if (e instanceof RemoteError) throw new SaveRefused(e.message)
        throw e
      }
      if (result.ok) return
      // "error": the computer may have failed after writing, so the outcome stays unknown and the count stays.
      if (result.reason === 'error') throw new CaptureRefused(saveFailure(result))
      if (result.reason !== 'conflict') throw new SaveRefused(saveFailure(result))
      // The entry changed since it was read: no copy was written. Read it again and count again.
      await change((q) => patchNote(q, l.computerId, id, { sentCount: undefined, resolvedEntryId: undefined }))
      keep(l)
    }
    throw new CaptureRefused('The entry kept changing while the note was being added. Try again in a moment.')
  }

  let running: Promise<void> | null = null
  let again = false

  /** Submits waiting for their own note, by note id: told once the note has an outcome or can't be sent now. */
  const waiters = new Map<string, () => void>()
  const settle = (id: string): void => {
    const done = waiters.get(id)
    if (!done) return
    waiters.delete(id)
    done()
  }

  const flushOnce = async (hold: (folder: string) => void): Promise<void> => {
    try {
      await flushLoop(hold)
    } finally {
      // Stopped (not reachable, nothing more to send, the computer changed): every note still waiting stays queued.
      // Only when no further pass runs: a flush asked for meanwhile (a new note's submit) sends it in that pass.
      if (!again) for (const id of [...waiters.keys()]) settle(id)
    }
  }

  const flushLoop = async (hold: (folder: string) => void): Promise<void> => {
    for (;;) {
      const computer = currentComputer()
      if (!computer) return
      const l = leaseFor(computer.id)
      if (!l) return
      const ready = sendable(queueOf(get().queue, computer.id), isHeld)
      // A note that was added, refused, is held or waits behind another one has its outcome; its submit can answer.
      for (const id of [...waiters.keys()]) if (!ready.some((n) => n.id === id)) settle(id)
      const note = ready[0]
      if (!note) return
      set({ sendingId: note.id })
      hold(note.folder)
      try {
        await serial(() => deliver(note.id, l))
        if (!valid(l)) return
        // One write: the note leaves the queue (its stored count goes with it).
        await change((q) => dequeue(q, computer.id, note.id))
      } catch (e) {
        // The computer or the connection changed: the note stays as it is, its count too.
        if (e instanceof Moved) return
        if (e instanceof Held) {
          // The editor may have saved in the meantime (its change was seen before this hold existed): then try again.
          if (entryBusy(e.hold.folder, e.hold.path)) set((s) => ({ holds: { ...s.holds, [note.id]: e.hold } }))
          continue
        }
        // The computer went away (or a save got no answer): the note stays, without an error, its count kept.
        if (!isRefusal(e)) return
        // Refused. The count goes (in the same write as the error) only with a definite answer to its save, or when the
        // entry is gone (nothing can be added twice there): a refusal of a later request (opening the project, reading
        // the entry) says nothing about the save before it.
        const clears = e instanceof SaveRefused || e instanceof EntryGone
        const patch: Partial<QueuedNote> = clears ? { error: errorMessage(e), sentCount: undefined, resolvedEntryId: undefined } : { error: errorMessage(e) }
        await change((q) => patchNote(q, computer.id, note.id, patch))
      } finally {
        set({ sendingId: null })
      }
    }
  }

  const flush = async (): Promise<void> => {
    // A run going on hears of this flush at once (a pass that ends now must not answer the submits first).
    if (running) {
      again = true
      return running
    }
    await initPromise
    if (running) {
      again = true
      return running
    }
    running = (async () => {
      const projects = holdProjects()
      try {
        do {
          again = false
          await flushOnce(projects.hold)
        } while (again)
      } finally {
        // In the same step as the last check of `again`: a flush asked for after it starts a new run.
        running = null
        projects.release()
      }
    })()
    return running
  }

  const pullShare = async (): Promise<void> => {
    try {
      const r = await Capture.getPending()
      if (!r.pending) return
      // Every share kept by the phone is a note of its own, in the order they came.
      const items: SharedItem[] = Array.isArray(r.items) ? r.items : [{ text: r.text, subject: r.subject }]
      const texts: string[] = []
      for (const item of items) {
        const text = sharedToNote(item?.subject, item?.text)
        if (!text) continue
        texts.push(text)
      }
      if (!texts.length) return
      set((s) => ({ incoming: [...s.incoming, ...texts.map((text) => ({ id: ++shareCount, text }))] }))
      openCapture()
      await saveUnadded()
    } catch {
      // The phone has nothing waiting (or an older app build without the plugin).
    }
  }

  /** The stored texts have been read. Until then nothing is written over them. */
  let unaddedKnown = false
  let unaddedWritten = '[]'
  /** Names the text in the box, from its first letter until the box is empty again. */
  let boxDraft = ''
  let unaddedTimer: ReturnType<typeof setTimeout> | null = null
  let unaddedChain: Promise<void> = Promise.resolve()

  /** Reads the texts that were not added when the app was closed, and puts them before the ones that came since. */
  const readUnadded = async (): Promise<boolean> => {
    if (unaddedKnown) return true
    let why = null as PrefTrouble | null
    const stored = await loadPref<UnaddedText[]>(UNADDED_KEY, [], (t) => (why = t), storedTexts)
    // Another read was quicker (or this one found nothing it may use).
    if (unaddedKnown) return true
    if (why === 'failed') return false
    unaddedKnown = true
    const texts = notKeptYet(stored, get().queue)
    if (why === 'unreadable') toast.error('A quick note that was not added yet is damaged and could not be read in full. It was put aside on the phone, not deleted.')
    unaddedWritten = why ? '' : JSON.stringify(stored)
    if (!texts.length) return true
    set((s) => ({ incoming: [...texts.map(({ text }) => ({ id: ++shareCount, text })), ...s.incoming] }))
    openCapture()
    toast.info(texts.length === 1 ? 'A quick note you had not added yet is here again.' : `${texts.length} quick notes you had not added yet are here again.`)
    return true
  }

  /** Writes the texts not added yet as they are now, one write after the other. */
  const saveUnadded = (): Promise<void> => {
    if (unaddedTimer) clearTimeout(unaddedTimer)
    unaddedTimer = null
    unaddedChain = unaddedChain.then(async () => {
      if (!(await readUnadded())) return
      const s = get()
      const texts = [{ text: s.box, draft: boxDraft }, ...s.incoming.map(({ text }): UnaddedText => ({ text }))].filter((t) => cleanNote(t.text))
      const json = JSON.stringify(texts)
      if (json !== unaddedWritten && (await savePref(UNADDED_KEY, texts)) !== false) unaddedWritten = json
    }).catch(() => undefined)
    return unaddedChain
  }
  writeUnadded = saveUnadded

  const releaseHolds = (): void => {
    const holds = get().holds
    const ids = Object.keys(holds)
    if (!ids.length) return
    const next: Record<string, Hold> = {}
    let changed = false
    for (const id of ids) {
      const { folder, path, entryName } = holds[id]
      if (!entryBusy(folder, path)) continue
      // The reason can change while it waits: that text needs the owner now, or its file was opened or closed.
      next[id] = holdFor(folder, path, entryName)
      if (next[id].message !== holds[id].message) changed = true
    }
    const freed = Object.keys(next).length < ids.length
    if (freed || changed) set({ holds: next })
    if (freed) void flush()
  }

  return {
    queue: {},
    incoming: [],
    box: '',
    sendingId: null,
    holds: {},
    lastCapture: {},
    lastOpened: {},
    cache: { projects: {}, entries: {} },

    init: () => {
      initPromise ??= (async () => {
        const [, lastCapture, lastOpened, cache] = await Promise.all([
          readQueue(),
          loadPref<Record<string, string>>(LAST_CAPTURE_KEY, {}),
          loadPref<Record<string, string>>(LAST_OPENED_KEY, {}),
          loadPref<Partial<Cache>>(CACHE_KEY, {})
        ])
        set({ lastCapture, lastOpened, cache: { projects: cache.projects ?? {}, entries: cache.entries ?? {} } })
        // The last project opened, for the capture screen's first choice.
        let seen = useProject.getState().state?.folder
        useProject.subscribe((s) => {
          const folder = s.state?.folder
          const id = currentComputer()?.id
          if (!folder || folder === seen) return
          seen = folder
          if (!id) return
          const next = { ...get().lastOpened, [id]: folder }
          set({ lastOpened: next })
          void savePref(LAST_OPENED_KEY, next)
        })
        // A note held for the entry open in the Bible editor goes once that entry is saved (or closed).
        useEntry.subscribe(releaseHolds)
        // The same for one held for a waiting draft: once the draft is sent, or thrown away.
        useDrafts.subscribe(releaseHolds)
        link.onState((s) => {
          if (s.kind === 'connected') void flush()
        })
        // Closing the quick note screen gives up what is in its box (it asks first when that is text).
        useUi.subscribe((s, before) => {
          if (before.captureOpen && !s.captureOpen) get().setBox('')
        })
        await readUnadded()
        if (isNative) {
          void Capture.addListener('share', () => void pullShare())
          await pullShare()
        }
      })()
      return initPromise.then(() => {
        if (link.connected) void flush()
      })
    },

    dropIncoming: (id) => {
      if (get().incoming.some((x) => x.id === id)) set((s) => ({ incoming: s.incoming.filter((x) => x.id !== id) }))
    },

    setBox: (box) => {
      const had = get().box
      if (box === had) return
      if (!cleanNote(had)) boxDraft = crypto.randomUUID()
      set({ box })
      // An emptied box is written at once: the note was added, or given up, and must not come back.
      if (!cleanNote(box)) void saveUnadded()
      else unaddedTimer ??= setTimeout(() => void saveUnadded(), UNADDED_MS)
    },

    rememberProjects: (projects) => {
      const id = currentComputer()?.id
      if (!id) return
      const cache = get().cache
      if (JSON.stringify(cache.projects[id]) === JSON.stringify(projects)) return
      saveCache({ ...cache, projects: { ...cache.projects, [id]: projects } })
    },

    cachedEntries: (folder) => {
      const id = currentComputer()?.id
      return id ? (get().cache.entries[id]?.[folder] ?? null) : null
    },

    loadEntries: async (folder) => {
      const id = currentComputer()?.id
      const open = useProject.getState().state
      let entries: EntryChoice[] | null = null
      if (open && open.folder === folder) entries = entriesOf(open)
      else if (id) {
        const l = leaseFor(id)
        if (l) {
          const release = holdProject(folder)
          try {
            // In the same queue as the notes: never at the same time as a delivery.
            entries = await serial(async () => {
              keep(l)
              const state = await openProject(folder)
              keep(l)
              return entriesOf(state)
            })
          } catch {
            entries = null
          } finally {
            release()
          }
        }
      }
      if (entries && id && currentComputer()?.id === id) rememberEntries(id, folder, entries)
      return entries ?? (id ? (get().cache.entries[id]?.[folder] ?? null) : null)
    },

    submit: async (req) => {
      const draft = cleanNote(get().box) === cleanNote(req.text) ? boxDraft : ''
      await initPromise
      const computerId = req.computerId ?? currentComputer()?.id
      if (!computerId) return { status: 'failed', error: 'Add a computer first.' }
      const text = cleanNote(req.text)
      if (!text) return { status: 'failed', error: 'Write the note first.' }
      const createdAt = Date.now()
      const note: QueuedNote = {
        id: crypto.randomUUID(),
        computerId,
        folder: req.folder,
        projectTitle: req.projectTitle,
        entryId: req.entryId,
        entryName: req.entryName,
        ...(req.inbox ? { inbox: true } : {}),
        ...(draft ? { draft } : {}),
        text,
        createdAt,
        // Fixed now, time included: every try writes and looks for the same block.
        block: `**${stampOf(createdAt)}**\n${text}`
      }
      // Not sent (and not written by other saves) until this first write is confirmed.
      holding.add(note.id)
      set((s) => ({ queue: enqueue(s.queue, note) }))
      if (!(await persist(note.id))) {
        holding.delete(note.id)
        set((s) => ({ queue: dequeue(s.queue, computerId, note.id) }))
        return { status: 'failed', error: queueKnown ? NOT_KEPT : QUEUE_UNREADABLE }
      }
      // Kept: the note is safe on the phone from here on.
      try {
        req.onKept?.()
      } catch {
        // The screen's own business; the note is kept either way.
      }
      const last = { ...get().lastCapture, [computerId]: req.folder }
      set({ lastCapture: last })
      void savePref(LAST_CAPTURE_KEY, last)
      // Waits for this note only: added, refused, held, or left waiting (not reachable, or behind another note). The
      // notes after it go on without this answer; a flush that ends first answers too.
      const answered = new Promise<void>((resolve) => waiters.set(note.id, resolve))
      await Promise.race([answered, flush()])
      waiters.delete(note.id)
      const list = queueOf(get().queue, computerId)
      const left = list.find((n) => n.id === note.id)
      if (!left) return { status: 'added' }
      // A save without an answer, or answered "error": whether the note was added is not known yet.
      const unknown = isUnconfirmed(left) ? { unconfirmed: true } : {}
      if (left.error) return { status: 'refused', error: left.error, ...unknown }
      if (unknown.unconfirmed) return { status: 'queued', unconfirmed: true }
      const own = get().holds[note.id]
      if (own) return { status: 'queued', hold: own.message }
      const root = waitingFor(list, note.id, isHeld)
      if (root?.error) return { status: 'queued', behind: true }
      if (root) return { status: 'queued', hold: get().holds[root.id]?.message }
      return { status: 'queued' }
    },

    flush,

    retry: async (id) => {
      const computer = currentComputer()
      if (!computer) return
      set((s) => {
        if (!id) return { holds: {} }
        const { [id]: _gone, ...rest } = s.holds
        return { holds: rest }
      })
      await change((q) => queueOf(q, computer.id).reduce((acc, n) => ((!id || n.id === id) && n.error ? patchNote(acc, computer.id, n.id, { error: undefined }) : acc), q))
      await flush()
    },

    retarget: async (id, to) => {
      const computer = currentComputer()
      if (!computer || get().sendingId === id) return
      const n = queueOf(get().queue, computer.id).find((x) => x.id === id)
      // Only a note the computer refused (a definite answer) moves: one whose save got no answer, or an answer "error",
      // may already be written (its stored count is still there).
      if (!n || !n.error || n.sentCount !== undefined) return
      await change((q) =>
        moveToEnd(
          patchNote(q, computer.id, id, {
            folder: to.folder,
            projectTitle: to.projectTitle,
            entryId: to.entryId,
            entryName: to.entryName,
            inbox: to.inbox ? true : undefined,
            error: undefined,
            sentCount: undefined,
            resolvedEntryId: undefined
          }),
          computer.id,
          id
        )
      )
      await flush()
    },

    remove: async (id) => {
      const computer = currentComputer()
      if (!computer || get().sendingId === id) return
      set((s) => {
        const { [id]: _gone, ...rest } = s.holds
        return { holds: rest }
      })
      // The notes held back behind it (a refused note holds back the later ones for its entry) go now.
      if (await change((q) => dequeue(q, computer.id, id))) await flush()
    }
  }
})
