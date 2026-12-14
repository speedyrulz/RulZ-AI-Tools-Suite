import { App } from '@capacitor/app'
import { registerPlugin, type PluginListenerHandle } from '@capacitor/core'
import { LocalNotifications } from '@capacitor/local-notifications'
import { create } from 'zustand'
import { agentState, type AgentState } from '../lib/agentState'
import { alertFor, DEFAULT_ALERT_PREFS, statusLine, WAITING_ID, type AlertAction, type AlertContext, type AlertPrefs } from '../lib/alerts'
import { isNative, loadPref, savePref } from '../lib/native'
import { checkPress, waitingActions, type NotificationPress, type WaitingButtons } from '../lib/notificationAnswer'
import { link } from '../lib/remote'
import { currentComputer, useLink } from './link'
import { useWorkspace } from './workspace'

// Phone notifications when a task finishes or the agent waits for the owner, and the background
// connection (ConnectionService in android/) that keeps them coming while the app is closed. Its
// ongoing notification shows what the agent is doing right now.
//
// On the phone, notifications are posted by KeepAlivePlugin (android/): the local-notifications
// plugin treats every notification as an exact alarm and first asks for that permission, which
// can't be done from the background. That plugin only asks for permission to show notifications,
// and shows them when the app runs in a desktop browser.

/** The ongoing notification's text, plus the state and project the Quick Settings tile and the widget show. */
type KeepAliveStatus = { title: string; text: string } & AgentState

interface KeepAlive {
  start(o: KeepAliveStatus): Promise<void>
  update(o: KeepAliveStatus): Promise<{ running: boolean }>
  stop(): Promise<void>
  setBusy(o: { busy: boolean }): Promise<void>
  notify(o: { id: number; channel: string; title: string; body: string; buttons?: WaitingButtons }): Promise<void>
  cancel(o: { id: number }): Promise<void>
  /** How a notification button press went: native then removes the notification or shows why it failed. */
  actionDone(o: { token: string; ok: boolean; message: string }): Promise<void>
  addListener(event: 'notificationAction', listener: (press: NotificationPress) => void): Promise<PluginListenerHandle>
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
  /** Why it didn't show, if it didn't. */
  error?: string
}

interface AlertsState {
  prefs: AlertPrefs
  permission: Permission
  /** Why notifications can't show right now (a channel turned off, …), from Android. */
  problem: string
  /** Android lets the app run without battery limits. */
  unrestricted: boolean | null
  /** Why the background connection couldn't start, if it couldn't. */
  backgroundError: string
  last: LastAlert | null
  init: () => Promise<void>
  setPrefs: (patch: Partial<AlertPrefs>) => Promise<void>
  /** Asks Android for permission to show notifications (once it says no, only its settings can change that). */
  askPermission: () => Promise<Permission>
  refreshStatus: () => Promise<void>
  test: () => Promise<void>
  openNotificationSettings: () => void
  openBatterySettings: () => void
}

let active = true
let finishedCount = 0
let started = false

const wantsAlerts = (p: AlertPrefs): boolean => p.finished || p.waiting
const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

// Answering from the notification's buttons. While a press is being answered (its token is here), the
// waiting notification belongs to KeepAlivePlugin until actionDone: this file neither shows that prompt
// again nor removes the notification. A new prompt still shows as usual (and takes the notification back).
/** Presses being answered: token → prompt id. */
const pressing = new Map<string, string>()
/** The prompt whose waiting notification this file last showed. */
let shownWaiting: string | null = null

/** `actions` without the waiting-notification changes that would fight a press being answered. `promptId`: the prompt a waiting "show" is for. */
function ownWaiting(actions: AlertAction[], promptId: string | null): AlertAction[] {
  const r = waitingActions(actions, { promptId, shown: shownWaiting, pressing: new Set(pressing.values()) }, WAITING_ID)
  shownWaiting = r.shown
  return r.actions
}

export const useAlerts = create<AlertsState>((set, get) => {
  const show = async (actions: AlertAction[]): Promise<void> => {
    for (const a of actions) {
      try {
        if (a.kind === 'cancel') {
          if (isNative) await KeepAlive.cancel({ id: a.id })
          else await LocalNotifications.cancel({ notifications: [{ id: a.id }] })
          continue
        }
        if (a.channel === 'finished') finishedCount++
        if (isNative) await KeepAlive.notify({ id: a.id, channel: a.channel, title: a.title, body: a.body, ...(a.buttons ? { buttons: a.buttons } : {}) })
        else await LocalNotifications.schedule({ notifications: [{ id: a.id, title: a.title, body: a.body, isExactNotification: false }] })
        set({ last: { title: a.title, at: Date.now() } })
      } catch (e) {
        if (a.kind === 'show') set({ last: { title: a.title, at: Date.now(), error: message(e) } })
      }
    }
  }

  /** Starts or stops the background connection to match the settings and the chosen computer. */
  const syncBackground = async (): Promise<void> => {
    if (!isNative) return
    const { prefs } = get()
    try {
      if (currentComputer() && prefs.background && wantsAlerts(prefs)) {
        lastStatus = ''
        const s = currentStatus()
        await KeepAlive.start(s)
        lastStatus = JSON.stringify(s)
        await KeepAlive.setBusy({ busy: link.connected && useWorkspace.getState().running })
      } else {
        await KeepAlive.stop()
      }
      set({ backgroundError: '' })
    } catch (e) {
      set({ backgroundError: message(e) })
    }
  }

  const currentStatus = (): KeepAliveStatus => {
    const ws = useWorkspace.getState()
    const state = useLink.getState().state
    const input = {
      computer: currentComputer()?.name ?? 'your computer',
      link: state.kind === 'connected' ? 'connected' : state.kind === 'connecting' ? 'connecting' : 'stopped',
      project: ws.project?.name,
      running: ws.running,
      task: [...ws.tasks].reverse().find((t) => t.outcome === 'running')?.title,
      doing: ws.status.phase === 'idle' ? undefined : ws.status.text,
      prompt: ws.prompt
    } as const
    return { ...statusLine(input), ...agentState(input) }
  }

  /** Where answers from the notification's buttons go; none (tap-to-open only) unless the app stays connected in the background. */
  const answerFrom = (projectPath: string | undefined): AlertContext['answerFrom'] => {
    const computerId = useLink.getState().currentId
    return isNative && get().prefs.background && computerId && projectPath ? { computerId, projectPath } : undefined
  }

  /** A notification button was pressed: answer through the same request as the app's own buttons, then tell native how it went. */
  const onPress = async (press: NotificationPress): Promise<void> => {
    pressing.set(press.token, press.promptId)
    let ok = false
    let reason = ''
    try {
      const ws = useWorkspace.getState()
      const check = checkPress(press, {
        connected: link.connected,
        computerId: useLink.getState().currentId,
        computerName: currentComputer()?.name ?? 'your computer',
        projectPath: ws.project?.path ?? null,
        prompt: ws.prompt
      })
      if (!check.ok) reason = check.message
      else {
        ok = await ws.answer(press.promptId, check.answer, (m) => (reason = m))
        if (!ok && !reason) reason = 'That question was already answered.'
      }
    } catch (e) {
      ok = false
      reason = message(e)
    } finally {
      await KeepAlive.actionDone({ token: press.token, ok, message: reason }).catch(() => undefined)
      pressing.delete(press.token)
    }
  }

  // The ongoing notification follows what the agent does, at most about once a second.
  let lastStatus = ''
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
        void KeepAlive.addListener('notificationAction', (press) => void onPress(press))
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

      link.on('agent:event', (e) => {
        if (e.type === 'prompt' || e.type === 'task-end') return
        const actions = alertFor(e, {
          prefs: get().prefs,
          projectName: useWorkspace.getState().project?.name ?? 'your project',
          timeline: useWorkspace.getState().timeline,
          finishedCount
        })
        // While the app is open the conversation and the approval sheet show it already; only clear old ones.
        void show(active ? actions.filter((a) => a.kind === 'cancel') : actions)
      })

      useWorkspace.subscribe((s, prev) => {
        if (s.running !== prev.running && isNative) void KeepAlive.setBusy({ busy: s.running && link.connected }).catch(() => undefined)
        if (s.prompt?.id !== prev.prompt?.id) {
          const actions = alertFor({ type: 'prompt', projectPath: s.project?.path ?? '', prompt: s.prompt }, {
            prefs: get().prefs, projectName: s.project?.name ?? 'your project', timeline: s.timeline, finishedCount, answerFrom: answerFrom(s.project?.path)
          })
          void show(ownWaiting(active ? actions.filter((a) => a.kind === 'cancel') : actions, s.prompt?.id ?? null))
        }
        if (prev.running && !s.running && s.project?.path === prev.project?.path) {
          const ended = s.tasks.find((t) => t.outcome !== 'running' && prev.tasks.some((old) => old.id === t.id && old.outcome === 'running'))
          if (ended) {
            const actions = alertFor({ type: 'task-end', projectPath: s.project!.path, task: ended }, {
              prefs: get().prefs, projectName: s.project!.name, timeline: s.timeline, finishedCount
            })
            void show(ownWaiting(active ? actions.filter((a) => a.kind === 'cancel') : actions, null))
          }
        }
        if (s.running !== prev.running || s.prompt !== prev.prompt || s.status !== prev.status || s.project !== prev.project) refreshOngoing()
      })
      useLink.subscribe((s, prev) => {
        if (s.state.kind !== prev.state.kind && isNative) {
          if (s.state.kind !== 'connected') void KeepAlive.setBusy({ busy: false }).catch(() => undefined)
          else void KeepAlive.setBusy({ busy: useWorkspace.getState().running }).catch(() => undefined)
        }
        if (s.currentId !== prev.currentId) void syncBackground()
        else if (s.state !== prev.state) refreshOngoing()
      })
      // Ask once, when the app first connects to a computer.
      link.onState((s) => {
        if (s.kind !== 'connected') return
        if (active) void syncBackground()
        void loadPref<boolean>('alertsAsked', false).then(async (asked) => {
          if (asked || !wantsAlerts(get().prefs)) return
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
      if ((patch.finished || patch.waiting) && get().permission !== 'granted') await get().askPermission()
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
      await show([{ kind: 'show', id: 99, channel: 'waiting', title: 'Notifications work', body: 'This is how RulZ Agent will tell you a task is done or needs you.' }])
    },

    openNotificationSettings: () => void KeepAlive.openNotificationSettings().catch(() => undefined),
    openBatterySettings: () => void KeepAlive.openBatterySettings().catch(() => undefined)
  }
})
