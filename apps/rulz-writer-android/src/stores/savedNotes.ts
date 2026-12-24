import { toast } from 'sonner'
import { create } from 'zustand'
import { loadPref, savePref } from '../lib/native'
import { sanitizeSaved, type SavedStore } from '../lib/savedNotes'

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
}

let known = false
let reading: Promise<void> | null = null
let timer: ReturnType<typeof setTimeout> | null = null
let changed = false
let told = false
let writing: Promise<void> = Promise.resolve()
/** Drafts forgotten while the stored value could not be read: those must not come back. */
const goneDrafts = new Set<string>()

async function read(): Promise<void> {
  let failed = false
  const stored = await loadPref<SavedStore | null>(PREF, null, (why) => void (failed ||= why === 'failed'), sanitizeSaved)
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
    const old = Object.fromEntries(Object.entries(stored.drafts).filter(([k]) => !goneDrafts.has(k)))
    return { unread: false, notes, drafts: { ...old, ...now.drafts } }
  })
  goneDrafts.clear()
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
