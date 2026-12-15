import { registerPlugin, type PluginListenerHandle } from '@capacitor/core'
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
  MAX_SAVE_TRIES,
  moveToEnd,
  patchNote,
  queueOf,
  sanitizeQueue,
  sendable,
  sharedToNote,
  stampOf,
  waitingFor,
  type CaptureQueue,
  type EntryChoice,
  type ProjectChoice,
  type QueuedNote
} from '../lib/capture'
import { mustKeep } from '../lib/autosave'
import { errorMessage } from '../lib/format'
import { isNative, loadPref, savePref } from '../lib/native'
import { entryPath } from '../lib/outlineOps'
import { link, RemoteError } from '../lib/remote'
import { stopReading } from '../lib/speech'
import { useEntry } from './editor'
import { currentComputer } from './link'
import { useProject } from './project'
import { useUi } from './ui'

// Quick capture: notes from the Share sheet or the "Quick note" shortcut, added to the end of a Bible entry on the
// computer. A note is written to the phone's preferences first, so it survives the app closing and a missing computer.
//
// The rules that keep a note from being lost, added twice or added to the wrong place:
// - Every request of quick notes (adding notes and loading entry lists) runs one at a time, in one queue.
// - Quick notes never closes a project: the phone has one owner id on the computer, shared with the app's own open
//   project, so a close would close the app's project too. The computer lets go of everything when the phone
//   disconnects. A project closed under a note ("not open on this phone") is opened again and the step tried once more.
// - A note goes only to the computer it was written for, and only on the connection its delivery started on: after
//   every wait both are checked again, and on a change the delivery stops and the note stays where it is.
// - Before each save the entry is read, the copies of the note's block in it are counted (whole blocks only), and that
//   count is stored with the note in Preferences before the request goes out. When a save gets no answer, the next try
//   counts again: more copies than stored means the save was written.
// - A note for the entry open in the phone's Bible editor waits until that entry is saved, so a later "Keep mine" in
//   the editor cannot drop it. (Typing that starts while the save is on its way can still meet a conflict there; the
//   editor's conflict sheet shows the computer's text, note included.)

interface CapturePlugin {
  /** The text shared into the app and not handled yet; asking clears it. */
  getPending(): Promise<{ pending?: boolean; text?: string; subject?: string }>
  addListener(event: 'share', fn: () => void): Promise<PluginListenerHandle>
}
const Capture = registerPlugin<CapturePlugin>('Capture')

const QUEUE_KEY = 'captureQueue'
const LAST_CAPTURE_KEY = 'captureLastProject'
const LAST_OPENED_KEY = 'captureLastOpened'
const CACHE_KEY = 'captureCache'

const READ_ONLY = 'This entry can’t be changed from the phone (it isn’t plain text).'
const NOT_KEPT = 'The phone could not keep the note, so nothing was sent. Try again, or copy the text.'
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

export type SubmitResult =
  | { status: 'added' }
  /** Kept on the phone. `behind`: it waits for an earlier note to the same entry that the computer refused. `hold`: why it waits. */
  | { status: 'queued'; behind?: boolean; hold?: string }
  /** The computer refused it: it waits on the phone with its error (see the waiting notes). */
  | { status: 'refused'; error: string }
  /** Nothing was kept or sent: the text stays in the box. */
  | { status: 'failed'; error: string }

/** Why a note is held on the phone for now; not kept in Preferences (it is checked again on every try). */
interface Hold {
  message: string
  folder: string
  path: string
}

interface CaptureStore {
  loaded: boolean
  queue: CaptureQueue
  /** Texts shared into the app, oldest first, not yet taken by the capture screen. */
  incoming: { id: number; text: string }[]
  /** The note being sent right now. */
  sendingId: string | null
  /** Notes held back for now (the entry is open in the Bible editor with unsaved text), by note id. */
  holds: Record<string, Hold>
  /** Per computer: the project the last note went to, and the last project opened. */
  lastCapture: Record<string, string>
  lastOpened: Record<string, string>
  cache: Cache
  init: () => Promise<void>
  /** The capture screen took this shared text into its box. */
  dropIncoming: (id: number) => void
  /** Remembers the projects of the current computer, for the picker while it is not reachable. */
  rememberProjects: (projects: ProjectChoice[]) => void
  /** The entries of a project: from the open project, from the computer, or from the last list seen; null when none is known. */
  loadEntries: (folder: string) => Promise<EntryChoice[] | null>
  /** The entries of a project as last seen on this computer, at once. */
  cachedEntries: (folder: string) => EntryChoice[] | null
  submit: (req: Destination & { text: string; computerId?: string }) => Promise<SubmitResult>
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
/** The note waits on the phone for now (the entry is open with unsaved text). */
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
const leaseFor = (computerId: string): Lease | null => (link.connected && currentComputer()?.id === computerId ? { computerId, gen: linkGen } : null)
const valid = (l: Lease): boolean => link.connected && linkGen === l.gen && currentComputer()?.id === l.computerId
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
 * Runs one request of a delivery. A refusal because the project is not open (the app closed it, which closes it for
 * the whole phone) opens it again and runs the request once more. Every answer is checked against the lease.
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
  await link.invoke('novel:openProject', folder)
  keep(l)
  const r = await fn()
  keep(l)
  return r
}

/** The entry is open in the phone's Bible editor with something the computer has not confirmed. */
function entryBusy(folder: string, path: string): boolean {
  const s = useEntry.getState()
  const b = s.buffer
  if (!b || b.folder !== folder || b.path.toLowerCase() !== path.toLowerCase()) return false
  return mustKeep(b) || b.saving !== null || !!s.offer || s.applying || s.leaving
}

function waitMessage(entryName: string): string {
  return `Waits until “${entryName}”, open in the Bible tab, is saved.`
}

/** Opens the capture layer over whatever is on screen (reading aloud stops). */
export function openCapture(): void {
  stopReading()
  useUi.getState().openCapture()
}

let saving: Promise<unknown> = Promise.resolve()

export const useCapture = create<CaptureStore>((set, get) => {
  link.onState(() => {
    linkGen++
  })

  /** Notes whose first write to Preferences has not been confirmed: not sent, and not written by other saves. */
  const holding = new Set<string>()
  const isHeld = (n: QueuedNote): boolean => holding.has(n.id) || !!get().holds[n.id]

  /**
   * Saves the latest queue; saves run one after the other so an older one can't land last. `confirm`: the new note
   * this save keeps for the first time (other saves leave notes out until their own first save succeeded).
   */
  const persist = (confirm?: string): Promise<boolean> => {
    const run = saving.then(async () => {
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
    if (!s.buffer?.conflict && !s.offer) {
      await s.saveNow()
      keep(l)
    }
    if (entryBusy(folder, path)) throw new Held({ message: waitMessage(entryName), folder, path })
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
    // Opened at every delivery: it is harmless when already open, and the entry list is fresh.
    const state = await call(l, folder, () => link.invoke('novel:openProject', folder))
    rememberEntries(l.computerId, folder, entriesOf(state))
    let entryId = first.entryId ?? ''
    const listed = first.entryId !== null && state.bible.some((e) => e.id === first.entryId)
    if (isInboxNote(first) && !listed) {
      // The Inbox, picked by default or by name, is one destination: found by name, or made when it is not there.
      const inbox = findInbox(state.bible)
      entryId = inbox ? inbox.id : (await call(l, folder, () => link.invoke('novel:createEntry', folder, INBOX_NAME, 'other'))).id
    } else if (!listed) {
      throw new CaptureRefused(goneMessage(first.entryName))
    }
    const path = entryPath(entryId)
    for (let attempt = 0; attempt < MAX_SAVE_TRIES; attempt++) {
      await settleEditor(l, folder, path, first.entryName)
      const file = await call(l, folder, () => link.invoke('novel:readFile', folder, path))
      if (file.readOnly) throw new CaptureRefused(READ_ONLY)
      // A path that is not there reads as empty text with an empty hash. Saving would make a file with only the note.
      if (file.hash === '') throw new CaptureRefused(goneMessage(first.entryName))
      const note = now()
      if (!note) return
      const count = countBlocks(file.text, note.block)
      // A save whose answer never came was written: the entry holds one more copy than before it.
      if (note.sentCount !== undefined && count > note.sentCount) return
      // Checked again right before the save: typing may have started while the file was read.
      if (entryBusy(folder, path)) throw new Held({ message: waitMessage(first.entryName), folder, path })
      if (!(await change((q) => patchNote(q, l.computerId, id, { sentCount: count })))) throw new CaptureRefused(COUNT_NOT_KEPT)
      keep(l)
      const result = await call(l, folder, () => link.invoke('novel:saveFile', { folder, path, text: appendBlock(file.text, note.block), baseHash: file.hash }))
      if (result.ok) return
      // The entry changed since it was read: no copy was written. Read it again and count again.
      if (result.reason !== 'conflict') throw new CaptureRefused(saveFailure(result))
      await change((q) => patchNote(q, l.computerId, id, { sentCount: undefined }))
      keep(l)
    }
    throw new CaptureRefused('The entry kept changing while the note was being added. Try again in a moment.')
  }

  let running: Promise<void> | null = null
  let again = false

  const flushOnce = async (): Promise<void> => {
    for (;;) {
      const computer = currentComputer()
      if (!computer) return
      const l = leaseFor(computer.id)
      if (!l) return
      const note = sendable(queueOf(get().queue, computer.id), isHeld)[0]
      if (!note) return
      set({ sendingId: note.id })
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
        // A definite answer: the error and the cleared count in one write.
        await change((q) => patchNote(q, computer.id, note.id, { error: errorMessage(e), sentCount: undefined }))
      } finally {
        set({ sendingId: null })
      }
    }
  }

  const flush = async (): Promise<void> => {
    await initPromise
    if (running) {
      again = true
      return running
    }
    running = (async () => {
      do {
        again = false
        await flushOnce()
      } while (again)
    })().finally(() => {
      running = null
    })
    return running
  }

  const pullShare = async (): Promise<void> => {
    try {
      const r = await Capture.getPending()
      if (!r.pending) return
      const text = sharedToNote(r.subject, r.text)
      if (!text) return
      set((s) => ({ incoming: [...s.incoming, { id: ++shareCount, text }] }))
      openCapture()
    } catch {
      // The phone has nothing waiting (or an older app build without the plugin).
    }
  }

  const releaseHolds = (): void => {
    const holds = get().holds
    const ids = Object.keys(holds)
    if (!ids.length) return
    const free = ids.filter((id) => !entryBusy(holds[id].folder, holds[id].path))
    if (!free.length) return
    set((s) => {
      const next = { ...s.holds }
      for (const id of free) delete next[id]
      return { holds: next }
    })
    void flush()
  }

  return {
    loaded: false,
    queue: {},
    incoming: [],
    sendingId: null,
    holds: {},
    lastCapture: {},
    lastOpened: {},
    cache: { projects: {}, entries: {} },

    init: () => {
      initPromise ??= (async () => {
        const [queue, lastCapture, lastOpened, cache] = await Promise.all([
          loadPref<unknown>(QUEUE_KEY, {}),
          loadPref<Record<string, string>>(LAST_CAPTURE_KEY, {}),
          loadPref<Record<string, string>>(LAST_OPENED_KEY, {}),
          loadPref<Partial<Cache>>(CACHE_KEY, {})
        ])
        set({ queue: sanitizeQueue(queue), lastCapture, lastOpened, cache: { projects: cache.projects ?? {}, entries: cache.entries ?? {} }, loaded: true })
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
        link.onState((s) => {
          if (s.kind === 'connected') void flush()
        })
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
          try {
            // In the same queue as the notes: never at the same time as a delivery, and never closed afterwards.
            entries = await serial(async () => {
              keep(l)
              const state = await link.invoke('novel:openProject', folder)
              keep(l)
              return entriesOf(state)
            })
          } catch {
            entries = null
          }
        }
      }
      if (entries && id && currentComputer()?.id === id) rememberEntries(id, folder, entries)
      return entries ?? (id ? (get().cache.entries[id]?.[folder] ?? null) : null)
    },

    submit: async (req) => {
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
        return { status: 'failed', error: NOT_KEPT }
      }
      const last = { ...get().lastCapture, [computerId]: req.folder }
      set({ lastCapture: last })
      void savePref(LAST_CAPTURE_KEY, last)
      await flush()
      const list = queueOf(get().queue, computerId)
      const left = list.find((n) => n.id === note.id)
      if (!left) return { status: 'added' }
      if (left.error) return { status: 'refused', error: left.error }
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
      // Only a note the computer refused (a definite answer) moves: one whose save got no answer may already be written.
      if (!n || !n.error) return
      await change((q) =>
        moveToEnd(
          patchNote(q, computer.id, id, {
            folder: to.folder,
            projectTitle: to.projectTitle,
            entryId: to.entryId,
            entryName: to.entryName,
            inbox: to.inbox ? true : undefined,
            error: undefined,
            sentCount: undefined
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
      await change((q) => dequeue(q, computer.id, id))
    }
  }
})
