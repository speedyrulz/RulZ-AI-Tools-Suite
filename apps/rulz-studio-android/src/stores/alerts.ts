import { App } from '@capacitor/app'
import { registerPlugin } from '@capacitor/core'
import { LocalNotifications } from '@capacitor/local-notifications'
import { create } from 'zustand'
import type { PhoneJob } from '@shared/phone'
import { isVideoTask } from '@shared/video'
import { DEFAULT_ALERT_PREFS, statusLine, type AlertPrefs } from '../lib/alerts'
import { isSeenState, mergeSnapshots, processJobs, type BatchAlert, type JobSnapshot, type SeenState } from '../lib/batchAlerts'
import { activeCount } from '../lib/jobs'
import { latestOnly } from '../lib/latest'
import { isNative, loadPref, savePref } from '../lib/native'
import { link } from '../lib/remote'
import { seenKey } from '../lib/savedForms'
import { useCatalog } from './catalog'
import { useJobs } from './jobs'
import { currentComputer, useLink } from './link'

// Phone notifications when a batch finishes, and the background connection (ConnectionService in android/) that keeps
// them coming while the app is closed. Its ongoing notification shows what is going on.
//
// Which batches to announce is worked out in lib/batchAlerts.ts from the job list, so a batch that finished while the
// phone was asleep is announced once the list is read again (the first list after a connection announces such batches
// even while the app is on screen; batches that finish live while it is on screen stay silent). On the phone, notifications are posted by KeepAlivePlugin
// (android/): the local-notifications plugin treats every notification as an exact alarm and first asks for that
// permission, which can't be done from the background. That plugin only asks for permission to show notifications,
// and shows them when the app runs in a desktop browser.

interface KeepAlive {
  start(o: { title: string; text: string }): Promise<void>
  update(o: { title: string; text: string }): Promise<{ running: boolean }>
  stop(): Promise<void>
  setBusy(o: { busy: boolean }): Promise<void>
  notify(o: { id: number; channel: string; title: string; body: string }): Promise<void>
  cancel(o: { id: number }): Promise<void>
  notificationStatus(): Promise<{ allowed: boolean; problem?: string | null }>
  batteryStatus(): Promise<{ unrestricted: boolean }>
  openBatterySettings(): Promise<void>
  openNotificationSettings(): Promise<void>
}
const KeepAlive = registerPlugin<KeepAlive>('KeepAlive')

export type Permission = 'granted' | 'denied' | 'prompt' | 'unknown'

export interface LastAlert {
  title: string
  at: number
  error?: string
}

interface AlertsState {
  prefs: AlertPrefs
  permission: Permission
  problem: string
  unrestricted: boolean | null
  backgroundError: string
  last: LastAlert | null
  init: () => Promise<void>
  setPrefs: (patch: Partial<AlertPrefs>) => Promise<void>
  askPermission: () => Promise<Permission>
  refreshStatus: () => Promise<void>
  test: () => Promise<void>
  openNotificationSettings: () => void
  openBatterySettings: () => void
}

let active = true
let started = false
/** The next job list is the first one after the app started or the link (re)connected: its backlog is announced. */
let needBacklog = true
const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const anyActive = (): boolean => activeCount(useJobs.getState().jobs) > 0
const isVideoRecipe = (recipeId: string): boolean => {
  const recipe = useCatalog.getState().recipes.find((r) => r.id === recipeId)
  return recipe ? isVideoTask(recipe.task) : /video/i.test(recipeId)
}

/** What was seen per computer: loaded once, kept in memory, saved after each change. */
const seen = new Map<string, SeenState | null>()
/** What was last saved per computer (as JSON): a list that changes nothing is not saved again. */
const savedSeen = new Map<string, string>()

export const useAlerts = create<AlertsState>((set, get) => {
  const show = async (a: { id: number; title: string; body: string }): Promise<void> => {
    try {
      if (isNative) await KeepAlive.notify({ id: a.id, channel: 'finished', title: a.title, body: a.body })
      else await LocalNotifications.schedule({ notifications: [{ id: a.id, title: a.title, body: a.body, isExactNotification: false }] })
      set({ last: { title: a.title, at: Date.now() } })
    } catch (e) {
      set({ last: { title: a.title, at: Date.now(), error: message(e) } })
    }
  }

  /**
   * Reads a job list: announces the batches that finished since it was last seen (one notification each). One list at a
   * time, and always the newest: a list that arrives while another is being read replaces any older one waiting.
   */
  const process = latestOnly(async ({ jobs, backlog, computerId: id }: JobSnapshot): Promise<void> => {
    // The backlog flag and the computer were attached when the list arrived, not now: a list that waited cannot take the
    // flag of a newer one, and a list of a computer that is no longer current is dropped.
    if (currentComputer()?.id !== id) return
    if (!seen.has(id)) {
      const saved = await loadPref<unknown>(seenKey(id), null)
      // The phone moved to another computer while the saved state was read: this list is not about the current one.
      if (currentComputer()?.id !== id) return
      seen.set(id, isSeenState(saved) ? saved : null)
      if (isSeenState(saved)) savedSeen.set(id, JSON.stringify(saved))
    }
    const { next, alerts } = processJobs(seen.get(id) ?? null, jobs, isVideoRecipe, active, { backlog, computerId: id })
    seen.set(id, next)
    const json = JSON.stringify(next)
    if (savedSeen.get(id) !== json) {
      savedSeen.set(id, json)
      void savePref(seenKey(id), next)
    }
    if (get().prefs.finished) for (const a of alerts as BatchAlert[]) await show(a)
  }, undefined, mergeSnapshots)

  const currentStatus = (): { title: string; text: string } => {
    const state = useLink.getState().state
    const jobs = useJobs.getState().jobs
    return statusLine({
      computer: currentComputer()?.name ?? 'your computer',
      link: state.kind === 'connected' ? 'connected' : state.kind === 'connecting' ? 'connecting' : 'stopped',
      active: activeCount(jobs),
      running: jobs.filter((j) => j.state === 'running' || j.state === 'collecting').length
    })
  }

  let lastStatus = ''
  /** Starts or stops the background connection to match the settings and the chosen computer. */
  const syncBackground = async (): Promise<void> => {
    if (!isNative) return
    const { prefs } = get()
    try {
      if (currentComputer() && prefs.background && prefs.finished) {
        const s = currentStatus()
        await KeepAlive.start(s)
        lastStatus = JSON.stringify(s)
        await KeepAlive.setBusy({ busy: link.connected && anyActive() })
      } else {
        await KeepAlive.stop()
      }
      set({ backgroundError: '' })
    } catch (e) {
      set({ backgroundError: message(e) })
    }
  }

  // The ongoing notification follows what happens, at most about once a second.
  let statusTimer: ReturnType<typeof setTimeout> | null = null
  const refreshOngoing = (): void => {
    if (!isNative || statusTimer) return
    statusTimer = setTimeout(() => {
      statusTimer = null
      const s = currentStatus()
      const key = JSON.stringify(s)
      if (key === lastStatus) return
      lastStatus = key
      void KeepAlive.update(s).catch(() => undefined)
    }, 1000)
  }

  return {
    prefs: DEFAULT_ALERT_PREFS,
    permission: 'unknown',
    problem: '',
    unrestricted: null,
    backgroundError: '',
    last: null,

    init: async () => {
      if (started) return
      started = true
      set({ prefs: { ...DEFAULT_ALERT_PREFS, ...(await loadPref<Partial<AlertPrefs>>('alerts', {})) } })

      if (isNative) {
        void App.addListener('appStateChange', ({ isActive }) => {
          active = isActive
          // Starting the background connection is only allowed while the app is open.
          if (isActive) {
            void syncBackground()
            void get().refreshStatus()
          }
        })
      } else {
        document.addEventListener('visibilitychange', () => (active = document.visibilityState === 'visible'))
      }

      useJobs.subscribe((s, prev) => {
        if (s.jobs !== prev.jobs && s.loaded) {
          const computerId = currentComputer()?.id
          if (computerId) {
            // The first list after the app started or the link (re)connected carries the backlog flag.
            process({ jobs: s.jobs, backlog: needBacklog, computerId })
            needBacklog = false
          }
          const was = anyActiveIn(prev.jobs)
          if (isNative && anyActiveIn(s.jobs) !== was) void KeepAlive.setBusy({ busy: anyActiveIn(s.jobs) && link.connected }).catch(() => undefined)
        }
        refreshOngoing()
      })
      useLink.subscribe((s, prev) => {
        if (s.currentId !== prev.currentId) void syncBackground()
        else if (s.state !== prev.state) {
          if (isNative && s.state.kind !== prev.state.kind) void KeepAlive.setBusy({ busy: s.state.kind === 'connected' && anyActive() }).catch(() => undefined)
          refreshOngoing()
        }
      })
      // Ask once, when the app first connects to a computer.
      link.onState((s) => {
        if (s.kind !== 'connected') return
        needBacklog = true
        if (active) void syncBackground()
        void loadPref<boolean>('alertsAsked', false).then(async (asked) => {
          if (asked || !get().prefs.finished) return
          await savePref('alertsAsked', true)
          await get().askPermission()
        })
      })
      await get().refreshStatus()
    },

    setPrefs: async (patch) => {
      const prefs = { ...get().prefs, ...patch }
      set({ prefs })
      await savePref('alerts', prefs)
      if (patch.finished && get().permission !== 'granted') await get().askPermission()
      await syncBackground()
    },

    askPermission: async () => {
      try {
        const r = await LocalNotifications.requestPermissions()
        const permission: Permission = r.display === 'granted' ? 'granted' : r.display === 'denied' ? 'denied' : 'prompt'
        set({ permission })
        void get().refreshStatus()
        return permission
      } catch {
        return get().permission
      }
    },

    refreshStatus: async () => {
      try {
        const r = await LocalNotifications.checkPermissions()
        set({ permission: r.display === 'granted' ? 'granted' : r.display === 'denied' ? 'denied' : 'prompt' })
      } catch {
        set({ permission: 'unknown' })
      }
      if (!isNative) return
      try {
        set({ problem: (await KeepAlive.notificationStatus()).problem ?? '' })
      } catch {
        set({ problem: '' })
      }
      try {
        set({ unrestricted: (await KeepAlive.batteryStatus()).unrestricted })
      } catch {
        set({ unrestricted: null })
      }
    },

    test: async () => {
      if (get().permission !== 'granted' && (await get().askPermission()) !== 'granted') {
        set({ last: { title: 'Test notification', at: Date.now(), error: 'Android didn’t give permission to show notifications.' } })
        return
      }
      await show({ id: 99, title: 'Notifications work', body: 'This is how RulZ Studio will tell you a batch is done.' })
    },

    openNotificationSettings: () => void KeepAlive.openNotificationSettings().catch(() => undefined),
    openBatterySettings: () => void KeepAlive.openBatterySettings().catch(() => undefined)
  }
})

function anyActiveIn(jobs: PhoneJob[]): boolean {
  return activeCount(jobs) > 0
}
