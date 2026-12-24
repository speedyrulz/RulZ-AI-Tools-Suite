import { create } from 'zustand'
import { loadPrefKept, savePref } from '../lib/native'
import { checkDue, findUpdate, isNewer, versionOfTag } from '../lib/update'

// The "new version available" notice: what was found, and whether the owner wants to hear of it. Everything about
// asking GitHub is silent: no error is ever shown.

const PREF = 'updateNotice'
/** A check that didn't get through is not tried again sooner than this. */
const RETRY_MS = 60 * 60_000

interface Saved {
  on: boolean
  /** When GitHub last answered. */
  lastCheck: number | null
  /** The newest version it had then, if newer than the app. */
  latest: string | null
  /** The version "Not now" was tapped for. */
  dismissed: string | null
}

interface UpdateState extends Saved {
  loaded: boolean
  load: () => Promise<void>
  /** Asks GitHub, at most once a day and never while switched off. */
  check: () => Promise<void>
  setOn: (on: boolean) => Promise<void>
  dismiss: () => void
}

const version = (v: unknown): string | null => (typeof v === 'string' && versionOfTag(`coding-agent-android-v${v}`) ? v : null)

export const useUpdate = create<UpdateState>((set, get) => {
  let lastTry: number | null = null
  let busy = false
  /** Bumped by switching off: an answer still on its way then is ignored. */
  let generation = 0
  const persist = (): void => {
    const { on, lastCheck, latest, dismissed } = get()
    void savePref(PREF, { on, lastCheck, latest, dismissed } satisfies Saved)
  }

  return {
    loaded: false,
    on: true,
    lastCheck: null,
    latest: null,
    dismissed: null,

    load: async () => {
      let saved: Partial<Saved>
      try {
        saved = (await loadPrefKept<Partial<Saved> | null>(PREF, null)) ?? {}
      } catch {
        // The owner may have switched it off: not asked at all until the next start.
        return
      }
      set({
        loaded: true,
        on: saved.on !== false,
        lastCheck: typeof saved.lastCheck === 'number' ? saved.lastCheck : null,
        latest: version(saved.latest),
        dismissed: version(saved.dismissed)
      })
    },

    check: async () => {
      const { loaded, on, lastCheck } = get()
      const now = Date.now()
      if (!loaded || !on || busy || !checkDue(lastCheck, now)) return
      if (lastTry !== null && lastTry <= now && now - lastTry < RETRY_MS) return
      lastTry = now
      busy = true
      const mine = generation
      try {
        const latest = await findUpdate(__APP_VERSION__, (url, init) => fetch(url, init), () => mine === generation)
        if (mine !== generation) return
        set({ latest, lastCheck: now })
        persist()
      } catch {
        // Offline, rate limited or an odd answer: tried again later.
      } finally {
        busy = false
        // Switched off while it ran: that try doesn't count, and if it is on again by now, it is asked anew.
        if (mine !== generation) {
          lastTry = null
          if (get().on) void get().check()
        }
      }
    },

    setOn: async (on) => {
      if (!on) generation++
      set({ on, loaded: true })
      persist()
      if (on) await get().check()
    },

    dismiss: () => {
      set({ dismissed: get().latest })
      persist()
    }
  }
})

/** The newer version there is to tell about, or null. */
export const selectAvailable = (s: UpdateState): string | null => (s.on && s.latest && isNewer(s.latest, __APP_VERSION__) ? s.latest : null)
