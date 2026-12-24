import { toast } from 'sonner'
import { create } from 'zustand'
import { loadPref, savePref } from '../lib/native'
import { addToNote, retryPrefix, sanitizeSaved, type SavedStore } from '../lib/savedNotes'

// The saved instructions and the drafts, kept on the phone (as resultPicks.ts does it: read first, one write at a time,
// tried again). While the stored value can't be read nothing is written: that would replace a list never seen.

const PREF = 'savedNotes'
const WRITE_PAUSE_MS = 500
const RETRY_MS = 5000
/** Retry notes of jobs the computer forgot are never asked for again: the oldest go. */
const DRAFT_LIMIT = 60

interface SavedNotesStore extends SavedStore {
  /** The stored value could not be read, so the list on screen is only what was added since. */
  unread: boolean
  /** Resolves once the stored value has been read, or could not be. */
  ready: () => Promise<void>
  /** Writes now what is not written yet. */
  flush: () => Promise<void>
  add: (text: string) => void
  /** An empty text changes nothing. */
  update: (id: string, text: string) => void
  remove: (id: string) => void
  /** Undefined forgets the draft. */
  setDraft: (key: string, text: string | undefined) => void
  /** The job is accepted, rejected or closed: the note typed for its Retry goes. */
  dropRetry: (computerId: string, jobId: string) => void
}

let known = false
let reading: Promise<void> | null = null
let timer: ReturnType<typeof setTimeout> | null = null
let changed = false
let told = false
let writing: Promise<void> = Promise.resolve()
/** Drafts forgotten while the stored value could not be read: those must not come back. */
const goneDrafts = new Set<string>()
const goneRetries = new Set<string>()
const ofJob = (key: string, prefix: string): boolean => key === prefix || key.startsWith(`${prefix}\n`)
/** The instruction being typed under the list. */
export const NEW_DRAFT = 'new'

async function read(): Promise<void> {
  let failed = false
  const onTrouble = (why: string): void => {
    if (why === 'failed') failed = true
    else toast.error('Some of your saved instructions are damaged and could not be read. They were put aside on the phone, not deleted.')
  }
  const stored = await loadPref<SavedStore | null>(PREF, null, onTrouble, sanitizeSaved)
  if (failed) {
    useSavedNotes.setState({ unread: true })
    timer ??= setTimeout(() => void useSavedNotes.getState().flush(), RETRY_MS)
    return
  }
  known = true
  useSavedNotes.setState((now) => {
    if (!stored) return { unread: false }
    // What was added before the read goes after the stored list.
    const notes = [...stored.notes, ...now.notes.filter((n) => !stored.notes.some((s) => s.text === n.text))]
    const old = Object.fromEntries(Object.entries(stored.drafts).filter(([k]) => k === NEW_DRAFT || (!goneDrafts.has(k) && ![...goneRetries].some((p) => ofJob(k, p)))))
    const drafts = { ...old, ...now.drafts }
    // The one typed before was never on screen, so nothing typed since stands for it.
    const [before, since] = [old[NEW_DRAFT], now.drafts[NEW_DRAFT]]
    if (before?.trim() && since?.trim() && before !== since) drafts[NEW_DRAFT] = addToNote(before, since)
    return { unread: false, notes, drafts }
  })
  goneDrafts.clear()
  goneRetries.clear()
}

function note(pause = WRITE_PAUSE_MS): void {
  changed = true
  timer ??= setTimeout(() => void useSavedNotes.getState().flush(), pause)
}

function trouble(): void {
  if (!told) {
    told = true
    toast.error('The phone could not keep your saved instructions. It is tried again. Until then, keep the app open.')
  }
  note(RETRY_MS)
}

export const useSavedNotes = create<SavedNotesStore>((set, get) => ({
  notes: [],
  drafts: {},
  unread: false,

  ready: async () => {
    if (!known) await (reading ??= read().finally(() => (reading = null)))
  },

  flush: async () => {
    if (timer) clearTimeout(timer)
    timer = null
    await get().ready()
    if (!known && changed) trouble()
    if (!known || !changed) return writing
    changed = false
    writing = writing.then(async () => {
      const { notes, drafts } = get()
      if ((await savePref(PREF, { notes, drafts })) === false) trouble()
      else told = false
    })
    return writing
  },

  add: (text) => {
    const t = text.trim()
    if (!t || get().notes.some((n) => n.text === t)) return
    set((s) => ({ notes: [...s.notes, { id: crypto.randomUUID(), text: t }] }))
    note()
  },

  update: (id, text) => {
    const t = text.trim()
    if (!t) return
    set((s) => ({ notes: s.notes.map((n) => (n.id === id ? { ...n, text: t } : n)) }))
    note()
  },

  remove: (id) => {
    set((s) => ({ notes: s.notes.filter((n) => n.id !== id) }))
    note(0)
  },

  dropRetry: (computerId, jobId) => {
    const prefix = retryPrefix(computerId, jobId)
    if (!known) goneRetries.add(prefix)
    for (const key of Object.keys(get().drafts)) if (ofJob(key, prefix)) get().setDraft(key, undefined)
  },

  setDraft: (key, text) => {
    if (text === undefined) {
      if (!known) goneDrafts.add(key)
      else if (!(key in get().drafts)) return
    } else goneDrafts.delete(key)
    const { [key]: _old, ...others } = get().drafts
    const drafts = text === undefined ? others : { ...others, [key]: text }
    // (Only retry notes: an instruction being typed is never dropped.)
    const keys = Object.keys(drafts).filter((k) => k.startsWith('retry:'))
    for (const k of keys.slice(0, Math.max(0, keys.length - DRAFT_LIMIT))) delete drafts[k]
    set({ drafts })
    note()
  }
}))
