import { registerPlugin, type PluginListenerHandle } from '@capacitor/core'
import { LocalNotifications } from '@capacitor/local-notifications'
import { create } from 'zustand'
import type { AgentState } from '../lib/agentState'
import { DEFAULT_ALERT_PREFS, type AlertAction, type AlertPrefs } from '../lib/alerts'
import type { Computer } from '../lib/computers'
import { isNative, loadPref, onActiveChange, savePref } from '../lib/native'
import { Notifier, type NotifyContext, type Observation } from '../lib/notifier'
import type { NotificationPress, WaitingButtons } from '../lib/notificationAnswer'
import { runningTask } from '../lib/projectState'
import { Reminders } from '../lib/reminders'
import { link } from '../lib/remote'
import { RunWatch, type RunSeen } from '../lib/runWatch'
import { combinedStatus, routePress, selectedStatus, watchStatus, type ComputerStatus, type PressTarget } from '../lib/watchers'
import { useLink } from './link'
import { observeWatchersAgain, setKeepInBackground, setWatchObserver, useWatchers, watcherFor } from './watchers'
import { resyncPending, useWorkspace } from './workspace'

// Phone notifications when a task finishes or the agent waits for the owner, from every saved computer, and the
// background connection (ConnectionService in android/) that keeps them coming while the app is closed. Its
// ongoing notification shows the computer that needs the owner most.
//
// One notifier (lib/notifier.ts) decides for all computers: the computer on screen reports through the
// workspace store, every other saved computer through its watcher (stores/watchers.ts). Each computer keeps its
// own notification ids (`Computer.slot`), whichever computer is on screen.
//
// The same notifier tells when a queue or a practice batch ended by itself (lib/runWatch.ts), and a waiting
// notification nobody answers sounds again (lib/reminders.ts).
//
// On the phone, notifications are posted by KeepAlivePlugin (android/): the local-notifications
// plugin treats every notification as an exact alarm and first asks for that permission, which
// can't be done from the background. That plugin only asks for permission to show notifications,
// and shows them when the app runs in a desktop browser.

/** The ongoing notification's text, plus the state and project the Quick Settings tile and the widget show. */
type KeepAliveStatus = { title: string; text: string; /** The computer shown: tapping the notification, tile or widget opens it. */ computerId: string } & AgentState

interface KeepAlive {
  start(o: KeepAliveStatus): Promise<void>
  update(o: KeepAliveStatus): Promise<{ running: boolean }>
  stop(): Promise<void>
  setBusy(o: { busy: boolean }): Promise<void>
  /** `computerId`: tapping the notification opens that computer. `promptId`: the prompt a waiting notification is about (for remind). */
  notify(o: { id: number; channel: string; title: string; body: string; buttons?: WaitingButtons; computerId?: string; promptId?: string }): Promise<void>
  /** Sounds a waiting notification again, if it still shows that prompt. `sending`: not now, a button press on it is being sent. Neither: it is gone. */
  remind(o: { id: number; promptId: string }): Promise<{ sounded: boolean; sending: boolean }>
  /** `force`: removes it even while a button press on it is being sent (a forgotten computer). */
  cancel(o: { id: number; force?: boolean }): Promise<void>
  /** How a notification button press went: native then removes the notification or shows why it failed. */
  /** `unknown`: the answer went out but wasn't confirmed (said as such, not as a failure). */
  actionDone(o: { token: string; ok: boolean; message: string; unknown?: boolean }): Promise<void>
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
let started = false

const wantsAlerts = (p: AlertPrefs): boolean => p.finished || p.waiting
const remindOn = (p: AlertPrefs): boolean => p.waiting && p.remind
const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

/** Every computer's notifications: what each showed last, its finished count and the presses being answered. */
const notifier = new Notifier()

/**
 * The workspace store's value of `synced` when the computer on screen last changed, or its connection last
 * dropped. The workspace holds that computer's current state only after a resync that ends later (a switch
 * wipes it first; after a drop it is old), so it is not compared, nor answered from, before: a wiped store must
 * never look like a question answered or a task gone, and an old question must not be answered.
 */
let syncedAtSelect = 0

/** Counts changes that can make a failed notification post work now (permission, Android's channel, the waiting setting). */
let availability = 0

export const useAlerts = create<AlertsState>((set, get) => {
  /**
   * Carries out the notifier's actions, one batch after the other: a later batch's question must never be
   * removed by an earlier batch's cancel that was still on its way. `force`: also while a notification button
   * press on it is being sent (a forgotten computer's notifications).
   */
  let queue: Promise<void> = Promise.resolve()
  const show = (actions: AlertAction[], computerId?: string, force = false): Promise<void> => {
    if (!actions.length) return queue
    const queuedAt = availability
    queue = queue.then(() => run(actions, computerId, force, queuedAt))
    return queue
  }
  const run = async (actions: AlertAction[], computerId: string | undefined, force: boolean, queuedAt: number): Promise<void> => {
    for (const a of actions) {
      try {
        if (a.kind === 'cancel') {
          if (isNative) await KeepAlive.cancel({ id: a.id, ...(force ? { force } : {}) })
          else await LocalNotifications.cancel({ notifications: [{ id: a.id }] })
          continue
        }
        const promptId = computerId ? notifier.promptOf(computerId, a) : null
        if (isNative) await KeepAlive.notify({ id: a.id, channel: a.channel, title: a.title, body: a.body, ...(a.buttons ? { buttons: a.buttons } : {}), ...(computerId ? { computerId } : {}), ...(promptId ? { promptId } : {}) })
        else await LocalNotifications.schedule({ notifications: [{ id: a.id, title: a.title, body: a.body, isExactNotification: false }] })
        set({ last: { title: a.title, at: Date.now() } })
        // It is up, and still the one to answer: its reminders count from now.
        if (isNative && computerId && promptId && notifier.promptOf(computerId, a) && remindOn(get().prefs)) reminders.posted(computerId, promptId, a.id)
      } catch (e) {
        if (a.kind === 'show') {
          set({ last: { title: a.title, at: Date.now(), error: message(e) } })
          // Not shown: a question isn't counted as notified, so the next look posts it again. If notifications
          // became possible meanwhile, that look already happened (and skipped it): one more look, now.
          if (computerId && notifier.postFailed(computerId, a, availability !== queuedAt)) observeAgain(computerId)
        }
      }
    }
  }

  /** "Remind me again" (lib/reminders.ts): the phone's side of it. */
  const reminders = new Reminders({
    now: () => Date.now(),
    setTimer: (fn, ms) => setTimeout(fn, ms),
    clearTimer: (t) => clearTimeout(t as ReturnType<typeof setTimeout>),
    look: (computerId, promptId) => {
      if (!computerOf(computerId)) return 'gone'
      const onScreen = computerId === useLink.getState().currentId
      const now = onScreen ? { connected: selectedReady(), prompt: useWorkspace.getState().prompt } : watcherFor(computerId)?.pressTarget()
      // Away from the computer (or its state not read yet) nobody knows; and a press being sent clears the prompt before it is answered.
      if (!now?.connected || notifier.pressing(computerId, promptId)) return 'hold'
      if (now.prompt?.id !== promptId) return 'gone'
      return onScreen && active ? 'hold' : 'waiting'
    },
    // After the phone slept, a connection can look fine and be dead, or still have the answer on its way.
    confirm: (computerId) => (computerId === useLink.getState().currentId ? link : watcherFor(computerId)?.link)?.check() ?? Promise.resolve(),
    // In turn with the notifications: never over a removal that is still on its way.
    sound: (r, still) => {
      const done = queue.then(async () => {
        if (!still()) return 'held' as const
        const { sounded, sending } = await KeepAlive.remind({ id: r.id, promptId: r.promptId })
        return sounded ? ('sounded' as const) : sending ? ('held' as const) : ('gone' as const)
      })
      queue = done.then(
        () => undefined,
        () => undefined
      )
      return done
    }
  })

  const computerOf = (id: string): Computer | undefined => useLink.getState().computers.find((c) => c.id === id)

  /** How a computer's notifications look: its ids, its name when several computers are saved, and answer buttons only while the app stays connected in the background. */
  const notifyContext = (c: Computer, quiet: boolean): NotifyContext => {
    const prefs = get().prefs
    return {
      prefs,
      slot: c.slot ?? 0,
      computer: useLink.getState().computers.length > 1 ? c.name : undefined,
      buttons: isNative && prefs.background,
      quiet
    }
  }

  /** The workspace holds the state of the computer on screen, connected and loaded since it was chosen. */
  const selectedReady = (): boolean => {
    const { currentId } = useLink.getState()
    return !!currentId && link.connected && link.target?.id === currentId && useWorkspace.getState().synced > syncedAtSelect
  }

  /**
   * After the computer on screen (re)connects, the app resyncs the workspace; if that request fails, the computer
   * would stay without notifications until the next reconnect, so it is asked again a few times.
   */
  let syncCheck: ReturnType<typeof setTimeout> | null = null
  const ensureSelectedSynced = (tries = 3): void => {
    if (syncCheck) clearTimeout(syncCheck)
    syncCheck = setTimeout(() => {
      syncCheck = null
      if (!link.connected || selectedReady() || !useLink.getState().currentId) return
      // Still on its way (a big project, a slow connection): a second copy would only make it slower.
      if (resyncPending()) return ensureSelectedSynced(tries)
      void useWorkspace.getState().resync()
      if (tries > 1) ensureSelectedSynced(tries - 1)
    }, 10_000)
  }

  // Set up as the store is made, not in init (which waits for the saved settings first): a connection that drops,
  // comes back or fails its first resync before init still counts.
  useLink.subscribe((s, prev) => {
    if (s.currentId !== prev.currentId) {
      syncedAtSelect = useWorkspace.getState().synced
      syncBusy()
    }
  })
  link.onState((s) => {
    // A dropped connection: what the workspace shows is old until the next resync after reconnecting.
    if (s.kind !== 'connected') {
      syncedAtSelect = useWorkspace.getState().synced
      syncBusy()
    } else ensureSelectedSynced()
  })

  /** The computer on screen, as the workspace shows it. */
  /** One more look at a computer, on screen or watched. */
  const observeAgain = (computerId: string): void => {
    if (computerId === useLink.getState().currentId) observeSelected()
    else observeWatchersAgain(computerId)
  }
  const observeSelected = (): void => {
    if (!selectedReady()) return
    const c = computerOf(useLink.getState().currentId!)
    if (!c) return
    const ws = useWorkspace.getState()
    const task = runningTask(ws.tasks)
    const o: Observation = {
      project: ws.project ? { path: ws.project.path, name: ws.project.name } : null,
      running: ws.running,
      runningTaskId: task?.id ?? null,
      prompt: ws.prompt,
      tasks: ws.tasks,
      timeline: ws.timeline
    }
    // While the app is open, the conversation and the approval sheet show it already; only old notifications go.
    void show(notifier.observe(c.id, o, notifyContext(c, active)), c.id)
    reminders.check(c.id)
  }

  /** Another saved computer, as its watcher sees it. Its notifications show even while the app is open: the screen shows another computer. */
  const observeWatched = (computer: Computer, o: Observation): void => {
    const c = computerOf(computer.id)
    if (!c) return
    void show(notifier.observe(c.id, o, notifyContext(c, false)), c.id)
    reminders.check(c.id)
  }

  /** What a computer's queue or practice batches did, as its connection tells: the app's own (on screen) or its watcher's. */
  const runsSeen = (computerId: string | undefined, seen: RunSeen): void => {
    const c = computerId ? computerOf(computerId) : undefined
    if (c) void show(notifier.seeRuns(c.id, seen, notifyContext(c, active && c.id === useLink.getState().currentId)), c.id)
  }

  /** Every saved computer's status: the one on screen from the workspace, the others from their watchers. */
  const statuses = (): ComputerStatus[] => {
    const { computers, currentId } = useLink.getState()
    const summaries = useWatchers.getState().summaries
    return computers.map((c) => {
      if (c.id === currentId) {
        // Right after a switch the connection and the workspace may still be the previous computer's.
        const ws = useWorkspace.getState()
        const work = selectedReady()
          ? {
              project: ws.project?.name,
              running: ws.running,
              task: runningTask(ws.tasks)?.title,
              doing: ws.status.phase === 'idle' ? undefined : ws.status.text,
              prompt: ws.prompt
            }
          : null
        const input = selectedStatus(c.name, link.target?.id === c.id ? link.state : null, work)
        return { id: c.id, name: c.name, input }
      }
      const s = summaries[c.id]
      return { id: c.id, name: c.name, input: s ? watchStatus(c.name, s) : { computer: c.name, link: 'stopped', running: false, prompt: null } }
    })
  }

  const currentStatus = (): KeepAliveStatus => {
    const s = combinedStatus(statuses(), useLink.getState().currentId)
    return s ?? { title: 'Not connected', text: 'Open the app to connect to a computer.', state: 'offline', project: '', computerId: '' }
  }

  /** A task runs on any connected computer: the phone stays awake so its messages arrive right away. */
  const busyNow = (): boolean => {
    const { currentId } = useLink.getState()
    if (currentId && selectedReady() && useWorkspace.getState().running) return true
    const summaries = useWatchers.getState().summaries
    return Object.entries(summaries).some(([id, s]) => id !== currentId && s.link.kind === 'connected' && s.running)
  }
  let lastBusy: boolean | null = null
  const syncBusy = (force = false): void => {
    if (!isNative) return
    const busy = busyNow()
    if (!force && busy === lastBusy) return
    lastBusy = busy
    void KeepAlive.setBusy({ busy }).catch(() => undefined)
  }

  /** Starts or stops the background connection to match the settings and the saved computers. */
  const syncBackground = async (): Promise<void> => {
    if (!isNative) return
    const { prefs } = get()
    try {
      if (useLink.getState().computers.length > 0 && prefs.background && wantsAlerts(prefs)) {
        lastStatus = ''
        const s = currentStatus()
        await KeepAlive.start(s)
        lastStatus = JSON.stringify(s)
        syncBusy(true)
      } else {
        await KeepAlive.stop()
      }
      set({ backgroundError: '' })
    } catch (e) {
      set({ backgroundError: message(e) })
    }
  }

  /** Watchers keep running in the background only while the background connection may (owner's Decision 5). */
  const syncWatchersBackground = (): void => {
    const { prefs } = get()
    setKeepInBackground(isNative && prefs.background && wantsAlerts(prefs))
  }

  /** A notification button was pressed: answer through the same request as the app's own buttons, on the computer it came from, then tell native how it went. */
  const onPress = async (press: NotificationPress): Promise<void> => {
    notifier.pressStart(press.computerId, press.token, press.promptId)
    let ok = false
    let reason = ''
    /** The answer went out but the app closed that connection itself before the computer confirmed it. */
    let unknown = false
    /** The answer went out, but the connection was lost (or the computer took too long) before it was confirmed. */
    let dropped = false
    try {
      const { computers, currentId } = useLink.getState()
      const ws = useWorkspace.getState()
      // Only once the computer's whole state arrived on this connection: an old question must not be answered.
      const selected: PressTarget = {
        connected: selectedReady(),
        computerName: computerOf(currentId ?? '')?.name ?? 'your computer',
        projectPath: ws.project?.path ?? null,
        prompt: ws.prompt
      }
      const watched = (id: string): PressTarget | undefined => watcherFor(id)?.pressTarget()
      const route = routePress(press, { computers, currentId, selected, watched })
      if (!route.check.ok) reason = route.check.message
      else if (route.to === 'selected') {
        const target = link.target
        ok = await ws.answer(press.promptId, route.check.answer, (m, unconfirmed) => {
          reason = m
          dropped = unconfirmed
        })
        // Another computer was chosen meanwhile (the connection was closed by the app): not known whether it arrived.
        if (!ok && (link.target !== target || useLink.getState().currentId !== currentId)) {
          unknown = true
          dropped = false
        } else if (!ok && dropped) unknown = true
        else if (!ok && !reason) reason = 'That question was already answered.'
      } else if (route.to === 'watcher') {
        const w = watcherFor(press.computerId)
        const r = w ? await w.answer(press.promptId, route.check.answer) : ({ status: 'failed', message: `Not connected to ${computerOf(press.computerId)?.name ?? 'that computer'}.` } as const)
        ok = r.status === 'sent'
        unknown = r.status === 'unknown'
        dropped = r.status === 'unknown' && !!r.dropped
        reason = r.status === 'failed' ? r.message : ''
      }
    } catch (e) {
      ok = false
      reason = message(e)
    } finally {
      if (unknown) reason = dropped ? 'The connection dropped before your computer confirmed it. Open the app to check.' : 'The app switched computers before yours confirmed it. Open the app to check.'
      await KeepAlive.actionDone({ token: press.token, ok, message: reason, ...(unknown ? { unknown } : {}) }).catch(() => undefined)
      // Not known: the computer's next state decides the notification (it goes if the question did). The one on
      // screen may have been seen already: it is looked at again now.
      notifier.pressEnd(press.computerId, press.token, !unknown)
      if (unknown && press.computerId === useLink.getState().currentId) observeSelected()
      // It didn't go through: the question is still open, so its reminders go on.
      reminders.attended(press.computerId)
    }
  }

  // The ongoing notification follows what the agents do, at most about once a second.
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
      syncWatchersBackground()
      // Before anything is compared: until the batch state is known, a practice task that ended waits for it.
      let runsOf: string | undefined
      const runWatch = new RunWatch(link, (seen) => {
        if (link.connected) runsOf = link.target?.id
        // Its timer ran out after the connection moved on to another computer: the one before has a watcher that asks again.
        else if (runsOf !== link.target?.id) return
        runsSeen(runsOf, seen)
      })
      /** The open project's queue is asked for once the workspace holds this computer's state. */
      const watchProject = (): void => {
        if (selectedReady()) runWatch.project(useWorkspace.getState().project?.path ?? null)
      }
      setWatchObserver({ observe: observeWatched, runs: (c, seen) => runsSeen(c.id, seen), carry: (id, taskIds) => notifier.carry(id, taskIds) })
      // Notifications became allowed, a channel Android had turned off came back (problem gone or changed), or
      // waiting ones were turned on or off: what couldn't be posted is posted now.
      useAlerts.subscribe((s, prev) => {
        if ((s.permission === 'granted' && prev.permission !== 'granted') || s.problem !== prev.problem || s.prefs.waiting !== prev.prefs.waiting) {
          availability++
          observeSelected()
          observeWatchersAgain()
        }
      })

      if (isNative) {
        void KeepAlive.addListener('notificationAction', (press) => void onPress(press))
      }
      onActiveChange((isActive) => {
        active = isActive
        if (isActive && isNative) {
          // Starting the background connection is only allowed while the app is open.
          void syncBackground()
          // A channel turned off and on again while the app was away leaves no change to see: look at every
          // watched computer once more, so a question whose post failed meanwhile is posted (never twice).
          void get().refreshStatus().then(() => observeWatchersAgain())
        }
        // Going to the background: a question seen on screen and not answered gets its notification now, and a
        // reminder held back while the app was open sounds now, once.
        if (!isActive) observeSelected()
      })

      useWorkspace.subscribe((s, prev) => {
        // Also when the resync after a reconnect completes: the running task counts again once the workspace is ready.
        if (s.running !== prev.running || s.synced !== prev.synced) syncBusy()
        if (s.prompt !== prev.prompt || s.running !== prev.running || s.project !== prev.project || s.synced !== prev.synced) observeSelected()
        if (s.project !== prev.project || s.synced !== prev.synced) watchProject()
        if (s.running !== prev.running || s.prompt !== prev.prompt || s.status !== prev.status || s.project !== prev.project || s.synced !== prev.synced) refreshOngoing()
      })
      useWatchers.subscribe(() => {
        syncBusy()
        refreshOngoing()
      })
      useLink.subscribe((s, prev) => {
        if (s.state.kind !== prev.state.kind) syncBusy()
        // A forgotten computer's notifications go with it.
        if (s.computers !== prev.computers) {
          for (const c of prev.computers) {
            if (s.computers.some((x) => x.id === c.id)) continue
            reminders.forget(c.id)
            void show(notifier.forget(c.id, c.slot ?? 0), undefined, true)
          }
        }
        // Another computer was chosen in the app: the question on the one before was just seen.
        if (s.currentId !== prev.currentId && prev.currentId && active) reminders.attended(prev.currentId)
        if (s.currentId !== prev.currentId || (s.computers.length > 0) !== (prev.computers.length > 0)) void syncBackground()
        else if (s.state !== prev.state || s.computers !== prev.computers) refreshOngoing()
      })
      link.onState((s) => {
        if (s.kind !== 'connected') return
        // Ask once, when the app first connects to a computer.
        if (active) void syncBackground()
        void loadPref<boolean>('alertsAsked', false).then(async (asked) => {
          if (asked || !wantsAlerts(get().prefs)) return
          await savePref('alertsAsked', true)
          await get().askPermission()
        })
      })
      // The computers (and the one on screen) may have loaded before these subscriptions were made.
      observeSelected()
      watchProject()
      if (active) void syncBackground()
      await get().refreshStatus()
    },

    setPrefs: async (patch) => {
      const prefs = { ...get().prefs, ...patch }
      set({ prefs })
      // At once, and for good: turned on again later, nothing sounds for what was notified before.
      if (!remindOn(prefs)) reminders.stopAll()
      await savePref('alerts', prefs)
      syncWatchersBackground()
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
