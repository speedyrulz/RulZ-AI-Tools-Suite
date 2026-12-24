import { create } from 'zustand'
import { EMPTY_RESUME, mergeResume, sanitizeResume, withLast, withPlace, type LastPlace, type Place, type ResumeData } from '../lib/resume'
import { loadPref, removePref, savePref } from '../lib/native'

// "Where was I" (lib/resume.ts) on the phone: noted in memory at once, written after a moment and when the app goes to
// the background. Nothing is sent anywhere.

const PREF = 'resume'
/** The last scene per folder, as kept by the version before: read once and carried over. */
const OLD_PREF = 'lastScenes'
const WRITE_PAUSE_MS = 500

interface ResumeStore {
  data: ResumeData
  /** Resolves once the stored places have been read, or could not be (they are tried again at the next write). */
  ready: () => Promise<void>
  setLast: (computerId: string, last: LastPlace) => void
  setPlace: (key: string, place: Place) => void
  /** Writes now what is not written yet. */
  flush: () => Promise<void>
}

/** The stored value was read. While it can't be, nothing is written: that would replace it with today's places only. */
let known = false
let reading: Promise<void> | null = null
let timer: ReturnType<typeof setTimeout> | null = null
let changed = false
/** The old value was carried over, and goes once the new one is kept. */
let carried = false
let writing: Promise<void> = Promise.resolve()

async function read(): Promise<void> {
  let failed = false
  const trouble = (why: string): void => void (failed ||= why === 'failed')
  let stored = await loadPref<ResumeData | null>(PREF, null, trouble, (v) => sanitizeResume(v))
  if (failed) return
  if (!stored) {
    const old = await loadPref<unknown>(OLD_PREF, null, trouble)
    if (failed) return
    if (old) {
      stored = { ...EMPTY_RESUME, legacy: sanitizeResume({ legacy: old }).value.legacy }
      carried = true
    }
  }
  known = true
  if (stored) useResume.setState((s) => ({ data: mergeResume(stored, s.data) }))
  if (carried) note()
}

/** Something is to be written. */
function note(): void {
  changed = true
  timer ??= setTimeout(() => void useResume.getState().flush(), WRITE_PAUSE_MS)
}

export const useResume = create<ResumeStore>((set, get) => ({
  data: EMPTY_RESUME,
  ready: async () => {
    if (!known) await (reading ??= read().finally(() => (reading = null)))
  },
  setLast: (computerId, last) => {
    set({ data: withLast(get().data, computerId, last) })
    note()
  },
  setPlace: (key, place) => {
    set({ data: withPlace(get().data, key, place) })
    note()
  },
  flush: async () => {
    if (timer) clearTimeout(timer)
    timer = null
    await get().ready()
    if (!known || !changed) return writing
    changed = false
    // One write at a time, so an older one never lands after a newer one.
    writing = writing.then(async () => {
      if ((await savePref(PREF, get().data)) === false) changed = true
      else if (carried) {
        carried = false
        await removePref(OLD_PREF)
      }
    })
    return writing
  }
}))
