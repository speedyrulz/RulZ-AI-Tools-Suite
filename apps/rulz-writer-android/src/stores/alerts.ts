import { App } from '@capacitor/app'
import { registerPlugin } from '@capacitor/core'
import { LocalNotifications } from '@capacitor/local-notifications'
import { toast } from 'sonner'
import { create } from 'zustand'
import { findScene } from '@shared/novelOutline'
import { alertForWatched, DEFAULT_ALERT_PREFS, projectTitleFor, statusLine, watchedLine, type Alert, type AlertPrefs } from '../lib/alerts'
import { isRunning, jobLine } from '../lib/jobs'
import { keepsAwake, type Watched } from '../lib/jobWatch'
import { errorMessage } from '../lib/format'
import { isNative, loadPref, savePref } from '../lib/native'
import { link } from '../lib/remote'
import { useAdventure } from './adventure'
import { setChapterSummarySink } from './chapterCheck'
import { useJobs } from './jobs'
import { onJobEnd, useJobWatch, watchBusy } from './jobWatch'
import { currentComputer, linkedComputerId, useLink } from './link'
import { useProject } from './project'

// Phone notifications when a job finishes (writing, an adventure passage, Guided), and the background connection (ConnectionService in
// android/) that keeps them coming while the app is closed. Its ongoing notification shows what is going on.
//
// On the phone, notifications are posted by KeepAlivePlugin (android/): the local-notifications plugin treats
// every notification as an exact alarm and first asks for that permission, which can't be done from the
// background. That plugin only asks for permission to show notifications, and shows them when the app runs in a
// desktop browser.

interface KeepAlive {
  start(o: { title: string; text: string }): Promise<void>
  update(o: { title: string; text: string }): Promise<{ running: boolean }>
  stop(): Promise<void>
  /** `connected` false: the phone stays awake ten minutes from the first drop at most (ConnectionService). */
  setBusy(o: { busy: boolean; connected: boolean }): Promise<void>
  notify(o: { id: number; channel: string; title: string; body: string }): Promise<void>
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
let finishedCount = 0
let started = false
/** Stay awake: a job runs, and the connection is up or being made again. */
const busyNow = (): { busy: boolean; connected: boolean } => {
  const { kind } = useLink.getState().state
  return { busy: (kind === 'connected' || kind === 'connecting') && watchBusy(), connected: kind === 'connected' }
}

/** The project or adventure a job belongs to. */
function whereOf(w: Watched): string {
  if (w.kind === 'adventure') {
    const { adventure, list } = useAdventure.getState()
    const id = w.job.adventureId
    return (adventure?.id === id ? adventure.setup.title : list.find((a) => a.id === id)?.title) || 'your adventure'
  }
  const open = useProject.getState().state
  return projectTitleFor(w.job.folder, open ? { folder: open.folder, title: open.project.title } : undefined, useProject.getState().projects)
}

/** The scene of a scene job, when its project is open. */
function sceneOf(w: Watched): string | undefined {
  const open = useProject.getState().state
  if (w.kind !== 'scene' || !open || open.folder !== w.job.folder) return undefined
  const found = findScene(open.outline, w.job.sceneId)
  return found ? `${found.chapter.title} · ${found.scene.title}` : undefined
}

export const useAlerts = create<AlertsState>((set, get) => {
  /** Resolves true when the notification was posted. */
  const show = async (a: Alert): Promise<boolean> => {
    try {
      finishedCount++
      if (isNative) await KeepAlive.notify({ id: a.id, channel: a.channel, title: a.title, body: a.body })
      else await LocalNotifications.schedule({ notifications: [{ id: a.id, title: a.title, body: a.body, isExactNotification: false }] })
      set({ last: { title: a.title, at: Date.now() } })
      return true
    } catch (e) {
      set({ last: { title: a.title, at: Date.now(), error: errorMessage(e) } })
      return false
    }
  }

  const currentStatus = (): { title: string; text: string } => {
    const state = useLink.getState().state
    const project = useProject.getState().state
    const running = project ? Object.values(useJobs.getState().jobs).find((j) => j.folder === project.folder && isRunning(j)) : undefined
    // Else whatever else the phone stays awake for.
    const { jobs, openFolder } = useJobWatch.getState()
    const other = running ? undefined : Object.values(jobs).find((w) => w.status === 'running' && keepsAwake(w, linkedComputerId(), openFolder))
    return statusLine({
      computer: currentComputer()?.name ?? 'your computer',
      link: state.kind === 'connected' ? 'connected' : state.kind === 'connecting' ? 'connecting' : 'stopped',
      project: other ? whereOf(other) : project?.project.title,
      job: running ? jobLine(running) : other ? watchedLine(other) : undefined,
      other: !!other && other.kind !== 'writing'
    })
  }

  let lastBusy = ''
  /** Tells the phone when to stay awake, and whether the connection is up. */
  const syncBusy = (): void => {
    if (!isNative) return
    const b = busyNow()
    const key = JSON.stringify(b)
    if (key === lastBusy) return
    lastBusy = key
    void KeepAlive.setBusy(b).catch(() => (lastBusy = ''))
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
        // Sent even when unchanged: a service that was stopped has forgotten it.
        const b = busyNow()
        lastBusy = JSON.stringify(b)
        await KeepAlive.setBusy(b)
      } else {
        await KeepAlive.stop()
      }
      set({ backgroundError: '' })
    } catch (e) {
      set({ backgroundError: errorMessage(e) })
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
      // Before the wait below: nothing that happens to a job may be missed.
      useJobWatch.getState().init()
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
        // The app may have been left while the settings were read: that event came before the listener and is not repeated.
        void App.getState().then(
          (s) => (active = s.isActive),
          () => undefined
        )
      } else {
        document.addEventListener('visibilitychange', () => (active = document.visibilityState === 'visible'))
      }

      // The chapter check's summary: a notification only while the app is in the background; else it shows a toast.
      setChapterSummarySink(async (c) => {
        if (active || !get().prefs.finished) return 'foreground'
        if (await show({ id: 100 + (finishedCount % 20), channel: 'finished', title: c.title, body: c.body })) return 'sent'
        // The app may have come back while the notification was failing: then a toast does it.
        return active ? 'foreground' : 'failed'
      })

      onJobEnd(({ watched, how, away }) => {
        const alert = alertForWatched(watched, whereOf(watched), finishedCount, sceneOf(watched))
        if (!alert) return true
        // A job of a project that was left: said in the app once it is open again.
        if (how === 'reopened') {
          const say = watched.status === 'error' ? toast.error : toast.message
          say(alert.title, { description: alert.body })
          return true
        }
        // While the app is open the screen shows it already; only notify when it is in the background.
        if (!active && get().prefs.finished) {
          void show(alert)
          return true
        }
        return !away
      })
      useJobs.subscribe(() => refreshOngoing())
      useJobWatch.subscribe(() => {
        syncBusy()
        refreshOngoing()
      })
      useLink.subscribe((s, prev) => {
        if (s.currentId !== prev.currentId) void syncBackground()
        else if (s.state !== prev.state) {
          syncBusy()
          refreshOngoing()
        }
      })
      // Ask once, when the app first connects to a computer.
      link.onState((s) => {
        if (s.kind !== 'connected') return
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
      await show({ id: 99, channel: 'finished', title: 'Notifications work', body: 'This is how RulZ Writer will tell you a job is done.' })
    },

    openNotificationSettings: () => void KeepAlive.openNotificationSettings().catch(() => undefined),
    openBatterySettings: () => void KeepAlive.openBatterySettings().catch(() => undefined)
  }
})
