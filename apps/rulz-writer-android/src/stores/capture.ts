import { registerPlugin, type PluginListenerHandle } from '@capacitor/core'
import { create } from 'zustand'
import type { NovelProjectState, NovelSaveResult } from '@shared/novel'
import {
  alreadyAdded,
  appendBlock,
  CaptureRefused,
  cleanNote,
  dequeue,
  enqueue,
  findInbox,
  INBOX_NAME,
  MAX_SAVE_TRIES,
  noteBlock,
  patchNote,
  queueOf,
  sanitizeQueue,
  sendable,
  sharedToNote,
  type CaptureQueue,
  type EntryChoice,
  type ProjectChoice,
  type QueuedNote
} from '../lib/capture'
import { errorMessage } from '../lib/format'
import { isNative, loadPref, savePref } from '../lib/native'
import { entryPath } from '../lib/outlineOps'
import { link, RemoteError } from '../lib/remote'
import { currentComputer } from './link'
import { useProject } from './project'
import { useUi } from './ui'

// Quick capture: notes from the Share sheet or the "Quick note" shortcut, added to the end of a Bible entry on the
// computer. A note is written to the phone's preferences first, so it survives the app closing and a missing computer.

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

interface Cache {
  projects: Record<string, ProjectChoice[]>
  entries: Record<string, Record<string, EntryChoice[]>>
}

export type SubmitResult = { status: 'added' } | { status: 'queued' } | { status: 'failed'; error: string }

interface CaptureStore {
  loaded: boolean
  queue: CaptureQueue
  /** Shared text waiting to be put in the capture screen's text box. */
  incoming: { id: number; text: string } | null
  /** The note being sent right now. */
  sendingId: string | null
  /** Per computer: the project the last note went to, and the last project opened. */
  lastCapture: Record<string, string>
  lastOpened: Record<string, string>
  cache: Cache
  init: () => Promise<void>
  clearIncoming: () => void
  /** Remembers the projects of the current computer, for the picker while it is not reachable. */
  rememberProjects: (projects: ProjectChoice[]) => void
  /** The entries of a project: from the open project, from the computer, or null when neither is possible. */
  loadEntries: (folder: string) => Promise<EntryChoice[] | null>
  submit: (req: { folder: string; projectTitle: string; entryId: string | null; entryName: string; text: string }) => Promise<SubmitResult>
  /** Sends the waiting notes of the current computer, in order, if it is reachable. */
  flush: () => Promise<void>
  /** Tries a refused note again (or all of them). */
  retry: (id?: string) => Promise<void>
  remove: (id: string) => Promise<void>
}

let initPromise: Promise<void> | null = null
let shareCount = 0

/** A refusal: the computer answered, or the note itself can't be added. Anything else is taken as a lost connection. */
export function isRefusal(e: unknown): boolean {
  return e instanceof RemoteError || e instanceof CaptureRefused
}

function saveFailure(r: Exclude<NovelSaveResult, { ok: true }>): string {
  switch (r.reason) {
    case 'readOnly':
      return 'This entry can’t be changed from the phone (it isn’t plain text).'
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

/** Opens the project for this phone (the computer only lets it touch projects it has opened), runs `fn`, and lets go again unless the app has it open. */
async function withProject<T>(folder: string, fn: (state: NovelProjectState) => Promise<T>): Promise<T> {
  const state = await link.invoke('novel:openProject', folder)
  try {
    return await fn(state)
  } finally {
    // Checked as late as possible: closing would also close the project under the writer's own screen.
    if (useProject.getState().state?.folder !== folder) await link.invoke('novel:closeProject', folder).catch(() => undefined)
  }
}

/**
 * Adds one note to its entry. Safe to run again after any failure: the Inbox is found again before it is made, and a
 * block that is already in the entry (a save whose answer was lost) is not written a second time.
 */
export async function deliver(note: QueuedNote, onEntries?: (entries: EntryChoice[]) => void): Promise<void> {
  const block = noteBlock(note.text, note.createdAt)
  await withProject(note.folder, async (state) => {
    onEntries?.(state.bible.map((e) => ({ id: e.id, name: e.name, kind: e.kind })))
    let entryId = note.entryId
    if (entryId === null) {
      const inbox = findInbox(state.bible)
      entryId = inbox ? inbox.id : (await link.invoke('novel:createEntry', note.folder, INBOX_NAME, 'other')).id
    } else if (!state.bible.some((e) => e.id === entryId)) {
      throw new CaptureRefused(`“${note.entryName}” is not in the project any more.`)
    }
    const path = entryPath(entryId)
    for (let attempt = 0; attempt < MAX_SAVE_TRIES; attempt++) {
      const file = await link.invoke('novel:readFile', note.folder, path)
      if (file.readOnly) throw new CaptureRefused('This entry can’t be changed from the phone (it isn’t plain text).')
      if (alreadyAdded(file.text, block)) return
      const result = await link.invoke('novel:saveFile', { folder: note.folder, path, text: appendBlock(file.text, block), baseHash: file.hash })
      if (result.ok) return
      // The entry changed since it was read (or the answer to an earlier save was lost): read it again and look.
      if (result.reason !== 'conflict') throw new CaptureRefused(saveFailure(result))
    }
    throw new CaptureRefused('The entry kept changing while the note was being added. Try again in a moment.')
  })
}

let saving: Promise<unknown> = Promise.resolve()

export const useCapture = create<CaptureStore>((set, get) => {
  /** Saves the latest queue; saves run one after the other so an older one can't land last. */
  const persist = (): Promise<boolean> => {
    const run = saving.then(() => savePref(QUEUE_KEY, get().queue))
    saving = run.catch(() => false)
    return run.then((ok) => ok !== false)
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
    saveCache({ ...cache, entries: { ...cache.entries, [computerId]: { ...cache.entries[computerId], [folder]: entries } } })
  }

  let running: Promise<void> | null = null
  let again = false

  const flushOnce = async (): Promise<void> => {
    const computer = currentComputer()
    if (!computer) return
    for (;;) {
      if (!link.connected) return
      const note = sendable(queueOf(get().queue, computer.id))[0]
      if (!note) return
      set({ sendingId: note.id })
      try {
        await deliver(note, (entries) => rememberEntries(computer.id, note.folder, entries))
        await change((q) => dequeue(q, computer.id, note.id))
      } catch (e) {
        if (!isRefusal(e)) return // The computer went away: the note stays where it is, without an error.
        await change((q) => patchNote(q, computer.id, note.id, { error: errorMessage(e) }))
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
      set({ incoming: { id: ++shareCount, text: sharedToNote(r.subject, r.text) } })
      useUi.getState().go('capture')
    } catch {
      // The phone has nothing waiting (or an older app build without the plugin).
    }
  }

  return {
    loaded: false,
    queue: {},
    incoming: null,
    sendingId: null,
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

    clearIncoming: () => set({ incoming: null }),

    rememberProjects: (projects) => {
      const id = currentComputer()?.id
      if (!id) return
      const cache = get().cache
      if (JSON.stringify(cache.projects[id]) === JSON.stringify(projects)) return
      saveCache({ ...cache, projects: { ...cache.projects, [id]: projects } })
    },

    loadEntries: async (folder) => {
      const id = currentComputer()?.id
      const open = useProject.getState().state
      let entries: EntryChoice[] | null = null
      if (open && open.folder === folder) entries = open.bible.map((e) => ({ id: e.id, name: e.name, kind: e.kind }))
      else if (link.connected) {
        try {
          entries = await withProject(folder, async (state) => state.bible.map((e) => ({ id: e.id, name: e.name, kind: e.kind })))
        } catch {
          entries = null
        }
      }
      if (entries && id) {
        const known = get().cache.entries[id]?.[folder]
        if (JSON.stringify(known) !== JSON.stringify(entries)) rememberEntries(id, folder, entries)
      }
      return entries ?? (id ? (get().cache.entries[id]?.[folder] ?? null) : null)
    },

    submit: async (req) => {
      await initPromise
      const computer = currentComputer()
      if (!computer) return { status: 'failed', error: 'Connect to a computer first.' }
      const text = cleanNote(req.text)
      if (!text) return { status: 'failed', error: 'Write the note first.' }
      const note: QueuedNote = {
        id: crypto.randomUUID(),
        computerId: computer.id,
        folder: req.folder,
        projectTitle: req.projectTitle,
        entryId: req.entryId,
        entryName: req.entryName,
        text,
        createdAt: Date.now()
      }
      const kept = await change((q) => enqueue(q, note))
      if (!kept && !link.connected) {
        await change((q) => dequeue(q, computer.id, note.id))
        return { status: 'failed', error: 'The phone could not keep the note until your computer is reachable.' }
      }
      const last = { ...get().lastCapture, [computer.id]: req.folder }
      set({ lastCapture: last })
      void savePref(LAST_CAPTURE_KEY, last)
      await flush()
      const left = queueOf(get().queue, computer.id).find((n) => n.id === note.id)
      if (!left) return { status: 'added' }
      if (left.error) {
        // Shown on the screen with the text still in the box; not kept as well, so it can't be added twice.
        await change((q) => dequeue(q, computer.id, note.id))
        return { status: 'failed', error: left.error }
      }
      return { status: 'queued' }
    },

    flush,

    retry: async (id) => {
      const computer = currentComputer()
      if (!computer) return
      await change((q) => queueOf(q, computer.id).reduce((acc, n) => (!id || n.id === id ? patchNote(acc, computer.id, n.id, { error: undefined }) : acc), q))
      await flush()
    },

    remove: async (id) => {
      const computer = currentComputer()
      if (!computer || get().sendingId === id) return
      await change((q) => dequeue(q, computer.id, id))
    }
  }
})
