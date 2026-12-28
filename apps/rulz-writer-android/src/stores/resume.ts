import { create } from 'zustand'
import { keptPref, type KeptPref } from '../lib/keptPref'
import { loadPref, removePref } from '../lib/native'
import { EMPTY_RESUME, mergeResume, sanitizeResume, withLast, withPlace, type LastPlace, type Place, type ResumeData } from '../lib/resume'

// "Where was I" (lib/resume.ts) on the phone, kept as lib/keptPref.ts does it. Nothing is sent anywhere.

/** The last scene per folder, as kept by the version before: read once and carried over. */
const OLD_PREF = 'lastScenes'
/**
 * Long: the cursor moves with every key, and only a place is lost when the app crashes. The app writes it at once when it
 * goes to the background (App.tsx).
 */
const WRITE_PAUSE_MS = 15_000

interface ResumeStore {
  data: ResumeData
  /** Resolves once the stored places have been read, or could not be (they are tried again at the next write). */
  ready: () => Promise<void>
  setLast: (computerId: string, last: LastPlace) => void
  setPlace: (key: string, place: Place) => void
  /** Writes now what is not written yet. */
  flush: () => Promise<void>
}

/** The old value was carried over, and goes once the new one is kept. */
let carried = false

const pref: KeptPref = keptPref<ResumeData>({
  key: 'resume',
  pauseMs: WRITE_PAUSE_MS,
  check: sanitizeResume,
  older: async (onTrouble) => {
    const old = await loadPref<unknown>(OLD_PREF, null, onTrouble)
    if (!old) return null
    carried = true
    return { ...EMPTY_RESUME, legacy: sanitizeResume({ legacy: old }).value.legacy }
  },
  join: (stored) => {
    if (stored) useResume.setState((s) => ({ data: mergeResume(stored, s.data) }))
    if (carried) pref.note()
  },
  value: () => useResume.getState().data,
  onWritten: async () => {
    if (!carried) return
    carried = false
    await removePref(OLD_PREF)
  }
})

export const useResume = create<ResumeStore>((set, get) => ({
  data: EMPTY_RESUME,
  ready: pref.ready,
  setLast: (computerId, last) => {
    set({ data: withLast(get().data, computerId, last) })
    pref.note()
  },
  setPlace: (key, place) => {
    set({ data: withPlace(get().data, key, place) })
    pref.note()
  },
  flush: pref.flush
}))
