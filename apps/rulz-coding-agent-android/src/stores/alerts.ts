import { Capacitor, registerPlugin, type PluginListenerHandle } from '@capacitor/core'
import { LocalNotifications } from '@capacitor/local-notifications'
import { create } from 'zustand'
import type { AgentState } from '../lib/agentState'
import { DEFAULT_ALERT_PREFS, type AlertAction, type AlertPrefs, type ReplyTo } from '../lib/alerts'
import type { Computer } from '../lib/computers'
import { isNative, loadPref, onActiveChange, savePref } from '../lib/native'
import { Notifier, type NotifyContext, type Observation } from '../lib/notifier'
import type { NotificationPress, WaitingButtons } from '../lib/notificationAnswer'
import { runningTask, samePath } from '../lib/projectState'
import { Reminders } from '../lib/reminders'
import { link, type LinkState, type RemoteLink } from '../lib/remote'
import { maybeBatch, RunWatch, type RunSeen, type TaskMark } from '../lib/runWatch'
import { countSteps, planCount, taskClocks, type PlanCount, type RunningWork } from '../lib/taskProgress'
import { Replier, Stopper, type ReplyPress, type ReplyResult, type StopPress, type TaskTarget } from '../lib/taskPress'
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
// notification nobody answers sounds again (lib/reminders.ts). Stop on the ongoing notification and Reply on a finished
// task's are decided in lib/taskPress.ts.
//
// On the phone, notifications are posted by KeepAlivePlugin (android/): the local-notifications
// plugin treats every notification as an exact alarm and first asks for that permission, which
// can't be done from the background. That plugin only asks for permission to show notifications,
// and shows them when the app runs in a desktop browser.

/** The ongoing notification's text, plus the state and project the Quick Settings tile and the widget show. */
type KeepAliveStatus = {
  title: string
  text: string
  /** The computer shown: tapping the notification, tile or widget opens it. */
  computerId: string
  /** The computer a tap on the notification opens, when it says how a press on Stop goes: that press's. */
  tapComputerId?: string
  /** The running task, for the notification's timer, bar and Stop button. */
  task?: { computerId: string; projectPath: string; taskId: string; /** Phone's clock; 0: not known. */ startedAt: number; done: number; total: number; canStop: boolean }
  /** The last press on Stop that arrived here: from now on this status says how it goes, instead of Android's own "Stopping…". */
  pressed?: string
} & AgentState

interface KeepAlive {
  start(o: KeepAliveStatus): Promise<void>
  update(o: KeepAliveStatus): Promise<{ running: boolean }>
  stop(): Promise<void>
  setBusy(o: { busy: boolean }): Promise<void>
  /** `computerId`: tapping the notification opens that computer. `promptId`: the prompt a waiting notification is about (for remind). */
  notify(o: { id: number; channel: string; title: string; body: string; buttons?: WaitingButtons; reply?: ReplyTo; computerId?: string; promptId?: string }): Promise<void>
  /** Sounds a waiting notification again, if it still shows that prompt. `sending`: not now, a button press on it is being sent. Neither: it is gone. */
  remind(o: { id: number; promptId: string }): Promise<{ sounded: boolean; sending: boolean }>
  /** `force`: removes it even while a button press on it is being sent (a forgotten computer). */
  cancel(o: { id: number; force?: boolean }): Promise<void>
  /** How a notification button press went: native then removes the notification or shows why it failed. */
  /** `unknown`: the answer went out but wasn't confirmed (said as such, not as a failure). */
  actionDone(o: { token: string; ok: boolean; message: string; unknown?: boolean }): Promise<void>
  /** How a reply on a finished notification went; can come again for the same press. The typed text stays with native. */
  replyDone(o: { token: string } & ReplyResult): Promise<void>
  addListener(event: 'notificationAction', listener: (press: NotificationPress) => void): Promise<PluginListenerHandle>
  /** Stop on the ongoing notification, Reply on a finished one. */
  addListener(event: 'taskAction', listener: (press: TaskPress) => void): Promise<PluginListenerHandle>
  notificationStatus(): Promise<{ allowed: boolean; problem?: string | null }>
  batteryStatus(): Promise<{ unrestricted: boolean }>
  openBatterySettings(): Promise<void>
  openNotificationSettings(): Promise<void>
}
const KeepAlive = registerPlugin<KeepAlive>('KeepAlive')

type TaskPress = ({ kind: 'stop' } & StopPress) | ({ kind: 'reply' } & ReplyPress)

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
        if (isNative) await KeepAlive.notify({ id: a.id, channel: a.channel, title: a.title, body: a.body, ...(a.buttons ? { buttons: a.buttons } : {}), ...(a.reply ? { reply: a.reply } : {}), ...(computerId ? { computerId } : {}), ...(promptId ? { promptId } : {}) })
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
    // Whether the running task may be stopped from the notification can depend on it.
    refreshOngoing()
  }

  /** A computer's running task for the ongoing notification. */
  const workOf = (computerId: string, projectPath: string, task: TaskMark, steps: number, plan: PlanCount | null): RunningWork => ({
    taskId: task.id,
    projectPath,
    startedAt: taskClocks.startOf(computerId, task.startedAt),
    steps,
    plan,
    canStop: isNative && get().prefs.background && !maybeBatch(notifier.runsOf(computerId), task, projectPath)
  })

  /** Every saved computer's status: the one on screen from the workspace, the others from their watchers. */
  const statuses = (): ComputerStatus[] => {
    const { computers, currentId } = useLink.getState()
    const summaries = useWatchers.getState().summaries
    return computers.map((c) => {
      if (c.id === currentId) {
        // Right after a switch the connection and the workspace may still be the previous computer's.
        const ws = useWorkspace.getState()
        const task = ws.running ? runningTask(ws.tasks) : undefined
        const work = selectedReady()
          ? {
              project: ws.project?.name,
              running: ws.running,
              task: task?.title,
              doing: ws.status.phase === 'idle' ? undefined : ws.status.text,
              prompt: ws.prompt,
              ...(task && ws.project ? { work: workOf(c.id, ws.project.path, task, countSteps(task), planCount(task.plan)) } : {})
            }
          : null
        const input = selectedStatus(c.name, link.target?.id === c.id ? link.state : null, work)
        return { id: c.id, name: c.name, input }
      }
      const s = summaries[c.id]
      // Only from this connection's own state: what was known before may be over.
      const work = s?.ready && s.running && s.task && s.project ? workOf(c.id, s.project.path, s.task, s.task.steps, s.task.plan) : undefined
      return { id: c.id, name: c.name, input: s ? watchStatus(c.name, s, work) : { computer: c.name, link: 'stopped', running: false, prompt: null } }
    })
  }

  const currentStatus = (): KeepAliveStatus => {
    const s = combinedStatus(statuses(), useLink.getState().currentId)
    const pressed = lastStop ? { pressed: lastStop } : {}
    if (!s) return { title: 'Not connected', text: 'Open the app to connect to a computer.', state: 'offline', project: '', computerId: '', ...pressed }
    const { work, ...status } = s
    // How a press on Stop goes takes the notification's text for a moment. The tile and the widget go on as they are.
    const notice = stopper.notice()
    if (notice) return { ...status, title: notice.title, text: notice.text, tapComputerId: notice.computerId, ...pressed }
    if (!work) return { ...status, ...pressed }
    const { taskId, projectPath, startedAt, plan, canStop } = work
    return { ...status, task: { computerId: s.computerId, projectPath, taskId, startedAt: startedAt ?? 0, done: plan?.done ?? 0, total: plan?.total ?? 0, canStop }, ...pressed }
  }

  /** A task runs on any connected computer: the phone stays awake so its messages arrive right away. */
  const busyNow = (): boolean => {
    // Also while a reply is on its way: the phone may be locked again before the computer has it.
    if (replying > 0) return true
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

  /** A computer as a press on Stop or a reply is checked against: the one on screen or a watched one, with the same rules. */
  const taskTarget = (computerId: string): TaskTarget | null => {
    const c = computerOf(computerId)
    if (!c) return null
    const { currentId, computers } = useLink.getState()
    const runs = notifier.runsOf(computerId)
    const base = { computerName: c.name, on: computers.length > 1 ? ` on ${c.name}` : '' }
    const of = (connected: boolean, state: LinkState, projectPath: string | null, running: boolean, task: (TaskMark & { title: string }) | null, newestTask: string | null): TaskTarget => ({
      ...base,
      connected,
      connecting: !connected && (state.kind === 'connecting' || state.kind === 'connected'),
      version: state.kind === 'connected' ? state.version : '',
      projectPath,
      running,
      task: task && { id: task.id, title: task.title },
      newestTask,
      batchTask: !!task && !!projectPath && maybeBatch(runs, task, projectPath),
      batch: runs.batch !== null && !runs.learning && !runs.stale,
      queueRunning: !!runs.queue?.running && samePath(runs.queue.projectPath, projectPath)
    })
    if (computerId === currentId) {
      const ws = useWorkspace.getState()
      return of(selectedReady(), link.target?.id === computerId ? link.state : { kind: 'idle' }, ws.project?.path ?? null, ws.running, (ws.running && runningTask(ws.tasks)) || null, ws.tasks.at(-1)?.id ?? null)
    }
    const w = watcherFor(computerId)
    if (!w) return of(false, { kind: 'idle' }, null, false, null, null)
    const s = w.summary
    return of(w.link.connected && s.ready, w.link.state, s.project?.path ?? null, s.running, s.task, w.newestTask)
  }
  const linkOf = (computerId: string): RemoteLink | undefined => (computerId === useLink.getState().currentId ? (link.target?.id === computerId ? link : undefined) : watcherFor(computerId)?.link)

  /** Resolves once a computer is connected with its state read, or nothing is trying to any more, or after `ms`. */
  const targetReady = (computerId: string, ms: number): Promise<void> =>
    new Promise((resolve) => {
      const waits = (): boolean => {
        const t = taskTarget(computerId)
        return !!t && !t.connected && t.connecting
      }
      if (ms <= 0 || !waits()) return resolve()
      const done = (): void => {
        clearTimeout(timer)
        for (const off of offs) off()
        resolve()
      }
      // Looked at once everybody has heard of the change: choosing another computer passes through a moment without any.
      const look = (): void => queueMicrotask(() => { if (!waits()) done() })
      const timer = setTimeout(done, ms)
      const offs = [useLink.subscribe(look), useWatchers.subscribe(look), useWorkspace.subscribe(look)]
    })

  /** The last press on Stop that arrived (its token), so native lets this side say how it goes. */
  let lastStop = ''
  const stopper = new Stopper({ target: taskTarget, link: linkOf, changed: () => postStatus() })
  /** Replies being sent. */
  let replying = 0
  const replier = new Replier({
    target: taskTarget,
    link: linkOf,
    ready: targetReady,
    report: (press, result) => void KeepAlive.replyDone({ token: press.token, ...result }).catch(() => undefined)
  })

  const onTaskPress = async (press: TaskPress): Promise<void> => {
    if (press.kind === 'stop') {
      lastStop = press.token
      const going = stopper.press(press)
      // At once, not in a second: also when nothing was sent, so native's own "Stopping…" goes.
      postStatus()
      return going
    }
    replying++
    syncBusy()
    try {
      await replier.press(press)
    } finally {
      replying--
      syncBusy()
    }
  }

  // The ongoing notification follows what the agents do, at most about once a second. Its timer is Android's own: nothing
  // is posted for a passing second.
  let lastStatus = ''
  let statusTimer: ReturnType<typeof setTimeout> | null = null
  const postStatus = (): void => {
    if (!isNative) return
    const s = currentStatus()
    const key = JSON.stringify(s)
    if (key === lastStatus) return
    lastStatus = key
    void KeepAlive.update(s).catch(() => undefined)
  }
  const refreshOngoing = (): void => {
    if (!isNative || statusTimer) return
    statusTimer = setTimeout(() => {
      statusTimer = null
      postStatus()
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
        // In a test build this side of Capacitor writes every call and event between here and Android, with all it
        // carries, to the web view's console, which goes to the phone's log. What the owner types into a notification comes
        // in as such an event. This turns that off. Android's own side still logs what every call to it carries, and
        // can't be told from here: what was typed must not go into one (see ReplyResult).
        Capacitor.isLoggingEnabled = false
        void KeepAlive.addListener('notificationAction', (press) => void onPress(press))
        void KeepAlive.addListener('taskAction', (press) => void onTaskPress(press))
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
        if (s.running !== prev.running || s.prompt !== prev.prompt || s.status !== prev.status || s.tasks !== prev.tasks || s.project !== prev.project || s.synced !== prev.synced) refreshOngoing()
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
