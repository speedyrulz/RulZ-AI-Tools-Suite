// The task queue: requests the owner lines up for the open project, run one after another as ordinary tasks (each with
// its own restore point and Undo). Unlike a batch run, nobody is assumed to be away: every approval, question and
// "I'm stuck" pause waits for a person, here or on the phone. It lives in the main process, so it carries on when the
// window reloads or the phone disconnects. The list is kept in the project's own data (ProjectData.queue), so it is
// saved with the project and comes back when the project opens; a queue that was running when the app closed comes
// back paused (see ProjectStore.load), never running.
import { randomUUID } from 'node:crypto'
import { resolve } from 'node:path'
import { CLOUD_NEEDS_YES, CLOUD_OLD_APP, RENTAL_NEEDS_YES, RENTAL_OLD_APP, type ModelChoice } from '@shared/modes'
import type { PointedElement } from '@shared/pointed'
import type { AgentEvent, QueueItem, QueueState } from '@shared/types'
import { QUEUE_CLOSED_WHY } from '../project/store'
import { BATCH_ACTIVE_MESSAGE, lastNotice } from './batch'
import type { ProjectSession } from './session'

export const QUEUE_ACTIVE_MESSAGE = 'The queue is running. Pause it first.'
export const MAX_QUEUE_ITEMS = 30
export const MAX_QUEUE_TEXT = 4000
export const QUEUE_START_NOTICE =
  "The queue keeps the model busy until it ends. At Careful and Balanced every command waits for you, so choose Hands-off if you'll be away."
export const QUEUE_FINISHED = 'The queue is finished.'
export const QUEUE_PAUSED_BY_OWNER = 'You paused it.'
export const QUEUE_STOPPED_BY_OWNER = 'You stopped it.'

/** Keeps Windows from suspending the app while the queue runs (Electron's powerSaveBlocker; tests pass a fake). */
export interface SleepBlocker {
  start(): number
  stop(id: number): void
}

export interface QueueDeps {
  /** The open project's session, if any. */
  session: () => ProjectSession | null
  /** The model the agent would use now and where it runs, or why there is none. */
  model: () => ModelChoice
  /** A practice batch run is going (the two never run together). */
  batchActive: () => boolean
  /** Another run that holds the lock (a coding practice run): its sentence, or null. */
  otherActive?: () => string | null
  broadcast: (state: QueueState) => void
  sleep?: SleepBlocker
  /** How long a request's task may look ended without its task-end reaching the queue before the queue settles it itself. */
  watchdogMs?: number
}

/** The default for QueueDeps.watchdogMs. */
export const QUEUE_WATCHDOG_MS = 5000
export const QUEUE_LOST_TASK = 'The task ended without the queue hearing how.'
/** The refusal for settings:update while the queue runs. */
export const QUEUE_SETTINGS_REFUSAL = 'The queue is running. Pause it first to change the model or the server.'

/** Whether a settings change must wait for the queue: the model, the server address or its API key change (other settings may). */
export function queueRefusesSettings(running: boolean, before: { model: string; serverUrl: string; apiKey: string }, patch: Partial<{ model: string; serverUrl: string; apiKey: string }>): string | null {
  if (!running) return null
  const changes = (k: 'model' | 'serverUrl' | 'apiKey'): boolean => patch[k] !== undefined && patch[k] !== before[k]
  return changes('model') || changes('serverUrl') || changes('apiKey') ? QUEUE_SETTINGS_REFUSAL : null
}

const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const startable = (i: QueueItem): boolean => i.status === 'waiting' || i.status === 'paused-here'
const finished = (i: QueueItem): boolean => i.status === 'done' || i.status === 'stopped' || i.status === 'failed'

export class QueueRunner {
  /** The request whose task runs now (matched by the task's id on task-end). */
  private current: { itemId: string; taskId: string; session: ProjectSession } | null = null
  /** Pause was pressed while a request ran: the queue pauses when its task ends. */
  private pauseAfter = false
  /** Stop was pressed: the stopped task is the owner's doing, not a problem. */
  private stopAsked = false
  /** The app is quitting: nothing new starts, and the sleep blocker is let go. */
  private closing = false
  /** The yes for a model off this computer, given at Start. */
  private offMachineOk = false
  /** The model the queue was started with. */
  private startModel: { model: string; offMachine: boolean } | null = null
  private blockId: number | null = null
  /** Watches that the running request's task-end arrives (see QueueDeps.watchdogMs). */
  private watchdog: ReturnType<typeof setInterval> | null = null
  private seenRunningAt = 0

  constructor(private readonly deps: QueueDeps) {}

  /** True while the open project's queue runs, also between two requests. */
  get running(): boolean {
    return this.deps.session()?.data.queueState === 'running'
  }

  /** For the handlers that start a task or change the project: refuses while the queue runs. */
  assertIdle(): void {
    if (this.running) throw new Error(QUEUE_ACTIVE_MESSAGE)
  }

  /** Whether the sleep blocker is held now (tests). */
  get holdsSleep(): boolean {
    return this.blockId !== null
  }

  private open(projectPath: unknown): ProjectSession {
    const s = this.deps.session()
    if (typeof projectPath !== 'string' || !s || s.isClosed || resolve(s.root).toLowerCase() !== resolve(projectPath).toLowerCase()) {
      throw new Error('That project is not open.')
    }
    s.data.queue ??= []
    return s
  }

  private snapshot(s: ProjectSession): QueueState {
    const state = s.data.queueState ?? 'idle'
    return {
      projectPath: s.root,
      items: (s.data.queue ?? []).map((i) => ({ ...i })),
      state,
      ...(s.data.queuePausedWhy && state === 'paused' ? { pausedWhy: s.data.queuePausedWhy } : {}),
      ...(state === 'running' && this.pauseAfter ? { pausing: true } : {})
    }
  }

  /** Saves the project, holds or lets go of the sleep blocker, and tells every screen. */
  private changed(s: ProjectSession): QueueState {
    this.syncSleep()
    void s.saveNow().catch((e) => s.tellSaveFailed(e))
    const state = this.snapshot(s)
    this.deps.broadcast(state)
    return state
  }

  private syncSleep(): void {
    const want = !this.closing && this.running
    if (want && this.blockId === null && this.deps.sleep) {
      try {
        this.blockId = this.deps.sleep.start()
      } catch (e) {
        console.error('[queue] could not keep the computer awake:', e)
      }
    } else if (!want && this.blockId !== null) {
      try {
        this.deps.sleep?.stop(this.blockId)
      } catch {
        // Already gone.
      }
      this.blockId = null
    }
  }

  state(projectPath: unknown): QueueState {
    return this.snapshot(this.open(projectPath))
  }

  /** `pointed`: parts of the page in the preview, already cleaned. */
  add(projectPath: unknown, text: unknown, pointed: PointedElement[] = []): QueueState {
    const s = this.open(projectPath)
    const t = typeof text === 'string' ? text.trim() : ''
    if (!t) throw new Error('Type a request to add to the queue.')
    if (t.length > MAX_QUEUE_TEXT) throw new Error(`A request in the queue can be at most ${MAX_QUEUE_TEXT.toLocaleString('en-US')} characters. Shorten it, or send it as a task.`)
    const items = s.data.queue!
    if (items.length >= MAX_QUEUE_ITEMS) throw new Error(`The queue holds at most ${MAX_QUEUE_ITEMS} requests. Clear the finished ones or remove some first.`)
    items.push({ id: randomUUID(), text: t, status: 'waiting', ...(pointed.length ? { pointed } : {}) })
    return this.changed(s)
  }

  remove(projectPath: unknown, id: unknown): QueueState {
    const s = this.open(projectPath)
    const items = s.data.queue!
    const item = items.find((i) => i.id === id)
    if (!item) throw new Error('That request is not in the queue any more.')
    if (!startable(item)) throw new Error('Only requests that have not started can be removed.')
    s.data.queue = items.filter((i) => i !== item)
    this.letGo(s, [item])
    return this.changed(s)
  }

  /** Requests that left the list: nothing else may use the pictures of their parts of the page. */
  private letGo(s: ProjectSession, items: QueueItem[]): void {
    const pointed = items.flatMap((i) => i.pointed ?? [])
    if (pointed.length) void s.releasePointed(pointed).catch(() => undefined)
  }

  /** Moves a request that has not started among the others that have not started (`delta` < 0: earlier). */
  move(projectPath: unknown, id: unknown, delta: unknown): QueueState {
    const s = this.open(projectPath)
    if (typeof delta !== 'number' || !Number.isInteger(delta) || delta === 0) throw new Error('Say how far to move the request.')
    const items = s.data.queue!
    const item = items.find((i) => i.id === id)
    if (!item) throw new Error('That request is not in the queue any more.')
    if (!startable(item)) throw new Error('Only requests that have not started can be moved.')
    const slots = items.map((x, i) => (startable(x) ? i : -1)).filter((i) => i >= 0)
    const order = slots.map((i) => items[i])
    const from = order.indexOf(item)
    const to = Math.max(0, Math.min(order.length - 1, from + delta))
    if (to === from) return this.snapshot(s)
    order.splice(from, 1)
    order.splice(to, 0, item)
    const next = items.slice()
    slots.forEach((slot, k) => (next[slot] = order[k]))
    s.data.queue = next
    return this.changed(s)
  }

  /** Takes the done, stopped and failed requests off the list. */
  clearDone(projectPath: unknown): QueueState {
    const s = this.open(projectPath)
    const gone = s.data.queue!.filter(finished)
    s.data.queue = s.data.queue!.filter((i) => !finished(i))
    this.letGo(s, gone)
    // A paused queue with nothing left to run has nothing to carry on with.
    if (s.data.queueState === 'paused' && !s.data.queue.some(startable)) {
      s.data.queueState = 'idle'
      delete s.data.queuePausedWhy
    }
    return this.changed(s)
  }

  /**
   * Starts the queue (or carries on after a pause) with the first request that has not run. `offMachineOk`: the owner's yes
   * for a model on a rented computer or at OpenRouter; a client that sends nothing is too old to ask and is refused.
   */
  start(projectPath: unknown, offMachineOk?: unknown): QueueState {
    const s = this.open(projectPath)
    if (this.closing) throw new Error('The app is closing.')
    if (s.data.queueState === 'running') throw new Error('The queue is already running.')
    if (this.deps.batchActive()) throw new Error(BATCH_ACTIVE_MESSAGE)
    const other = this.deps.otherActive?.()
    if (other) throw new Error(other)
    if (s.isRunning) throw new Error('A task is running. Start the queue once it has finished, or press Stop.')
    if (s.busyWith) throw new Error(`Wait for ${s.busyWith} to finish first.`)
    if (!s.data.queue!.some(startable)) {
      // A paused queue with nothing left (its last request failed): Start ends it.
      if (s.data.queueState === 'paused') {
        s.data.queueState = 'idle'
        delete s.data.queuePausedWhy
        return this.changed(s)
      }
      throw new Error('There is nothing waiting in the queue. Add a request first.')
    }
    const chosen = this.deps.model()
    if (!chosen.ok) throw new Error(chosen.reason)
    if (chosen.cloud && offMachineOk !== true) throw new Error(offMachineOk === undefined ? CLOUD_OLD_APP : CLOUD_NEEDS_YES)
    if (chosen.rental && offMachineOk !== true) throw new Error(offMachineOk === undefined ? RENTAL_OLD_APP : RENTAL_NEEDS_YES)
    this.offMachineOk = offMachineOk === true
    this.startModel = { model: chosen.model, offMachine: !!chosen.cloud || chosen.rental }
    this.pauseAfter = false
    this.stopAsked = false
    const fresh = (s.data.queueState ?? 'idle') === 'idle'
    s.data.queueState = 'running'
    delete s.data.queuePausedWhy
    // Whatever goes wrong from here, the queue is never left "running" with nothing going.
    try {
      for (const i of s.data.queue!) {
        if (i.status === 'paused-here') {
          i.status = 'waiting'
          delete i.note
        }
      }
      if (fresh) s.postNotice(QUEUE_START_NOTICE, 'info')
      // In the same tick as the checks above: nothing else can start in between.
      this.startNext(s)
    } catch (err) {
      this.rescue(s, err)
    }
    return this.snapshot(s)
  }

  /** Pauses once the running task ends (at once when none runs). */
  pause(projectPath: unknown): QueueState {
    const s = this.open(projectPath)
    if (s.data.queueState !== 'running') return this.snapshot(s)
    if (this.current?.session === s && s.isRunning) {
      this.pauseAfter = true
      return this.changed(s)
    }
    return this.pauseWith(s, QUEUE_PAUSED_BY_OWNER, { owner: true })
  }

  /** Stops the running task now and pauses: everything else is free again at once. */
  stop(projectPath: unknown): QueueState {
    const s = this.open(projectPath)
    if (s.data.queueState !== 'running') return this.snapshot(s)
    const cur = this.current?.session === s ? this.current : null
    const state = this.pauseWith(s, QUEUE_STOPPED_BY_OWNER, { owner: true, taskId: cur?.taskId })
    if (cur && s.isRunning) {
      this.stopAsked = true
      s.stop()
    }
    return state
  }

  /** Quitting: a running queue is left paused (with the same reason a restart gives) and the computer may sleep again. */
  dispose(): void {
    this.closing = true
    this.stopWatchdog()
    const s = this.deps.session()
    if (s && s.data.queueState === 'running') {
      s.data.queueState = 'paused'
      s.data.queuePausedWhy = QUEUE_CLOSED_WHY
      this.pauseAfter = false
      this.deps.broadcast(this.snapshot(s))
      void s.saveNow().catch(() => undefined)
    }
    this.syncSleep()
  }

  /** The index.ts hook: a task of the session ended. */
  onAgentEvent(e: AgentEvent): void {
    if (e.type !== 'task-end') return
    const cur = this.current
    if (!cur || cur.taskId !== e.task.id) return
    this.current = null
    const s = cur.session
    this.stopWatchdog()
    // Never leave the queue "running" with nothing going: every guard would refuse for ever.
    try {
      this.settle(s, cur.itemId, e)
    } catch (err) {
      this.rescue(s, err)
    }
  }

  /** Something threw while the queue was deciding: it pauses with that, whatever else fails. */
  private rescue(s: ProjectSession, err: unknown): void {
    if (s.data.queueState !== 'running') return
    if (this.current?.session === s && s.isRunning) {
      // The request's task did start: its task-end settles it.
      this.pauseAfter = true
      return
    }
    this.current = null
    this.stopWatchdog()
    try {
      this.pauseWith(s, `Something went wrong in the queue: ${errorText(err)}`)
    } catch {
      s.data.queueState = 'paused'
      s.data.queuePausedWhy = `Something went wrong in the queue: ${errorText(err)}`
      this.syncSleep()
    }
  }

  private stopWatchdog(): void {
    if (this.watchdog) clearInterval(this.watchdog)
    this.watchdog = null
  }

  /**
   * Started with each request: if its task has ended but no task-end came (a listener before the queue threw, say), the queue
   * settles the request as stopped and pauses, instead of staying "running" with every guard refusing and the computer awake.
   */
  private startWatchdog(): void {
    this.stopWatchdog()
    const limit = this.deps.watchdogMs ?? QUEUE_WATCHDOG_MS
    this.seenRunningAt = Date.now()
    this.watchdog = setInterval(() => {
      const cur = this.current
      if (!cur) return this.stopWatchdog()
      if (cur.session.isRunning) {
        this.seenRunningAt = Date.now()
        return
      }
      if (Date.now() - this.seenRunningAt < limit) return
      this.stopWatchdog()
      this.current = null
      const s = cur.session
      try {
        const item = s.data.queue?.find((i) => i.id === cur.itemId)
        if (item && item.status === 'running') {
          item.status = 'stopped'
          item.note = QUEUE_LOST_TASK
        }
        if (s.data.queueState === 'running') this.pauseWith(s, QUEUE_LOST_TASK, { taskId: cur.taskId })
        else this.changed(s)
      } catch (err) {
        this.rescue(s, err)
      }
    }, Math.max(20, Math.min(1000, Math.floor(limit / 4))))
    ;(this.watchdog as { unref?: () => void }).unref?.()
  }

  private settle(s: ProjectSession, itemId: string, e: Extract<AgentEvent, { type: 'task-end' }>): void {
    const item = s.data.queue?.find((i) => i.id === itemId)
    const task = e.task
    let why: string | null = null
    let status: QueueItem['status'] = 'done'
    let note: string | undefined
    const stopAsked = this.stopAsked
    this.stopAsked = false
    if (this.closing) {
      status = 'stopped'
      note = QUEUE_CLOSED_WHY
    } else if (task.outcome === 'stopped') {
      status = 'stopped'
      note = stopAsked ? QUEUE_STOPPED_BY_OWNER : 'The task was stopped.'
      why = note
    } else if (task.outcome !== 'done' && s.lastErrorRetryable) {
      // Not the request's doing (the server, the connection, the model refused or unusable, OpenRouter credits): Start runs it again.
      status = 'paused-here'
      note = lastProblem(s, task.id)
      why = `The request could not run: ${note}`
    } else if (task.outcome !== 'done') {
      status = 'failed'
      note = lastProblem(s, task.id)
      why = `The task failed: ${note}`
    } else if (e.cutOff) {
      status = 'failed'
      note = "The model's replies kept getting cut off, so the task ended early."
      why = note
    } else if (e.checks && (e.checks.broken > 0 || e.checks.couldNotRun > 0)) {
      status = 'failed'
      const parts = [e.checks.broken ? `${e.checks.broken} broken` : '', e.checks.couldNotRun ? `${e.checks.couldNotRun} could not run` : ''].filter(Boolean)
      note = `Saved checks after the task: ${parts.join(', ')}.`
      why = note
    }
    if (item) {
      item.status = status
      if (note) item.note = note
      else delete item.note
    }
    // Already paused (Stop, quitting): only the request's own result changes.
    if (s.data.queueState !== 'running') {
      this.changed(s)
      return
    }
    if (why) {
      this.pauseWith(s, why, { taskId: task.id })
      return
    }
    this.startNext(s)
  }

  /** Starts the next request, or ends the queue when none is left. Called in the tick that decided to carry on. */
  private startNext(s: ProjectSession): void {
    if (s.data.queueState !== 'running') return
    const item = s.data.queue?.find(startable)
    if (!item) {
      // Also when Pause was pressed during the last request: there is nothing left to pause.
      this.pauseAfter = false
      s.data.queueState = 'idle'
      delete s.data.queuePausedWhy
      s.postNotice(QUEUE_FINISHED, 'ok')
      this.changed(s)
      return
    }
    if (this.pauseAfter) {
      this.pauseWith(s, QUEUE_PAUSED_BY_OWNER, { owner: true })
      return
    }
    const problem = this.modelProblem(this.deps.model())
    if (problem) {
      item.status = 'paused-here'
      item.note = problem
      this.pauseWith(s, problem)
      return
    }
    try {
      if (s.isClosed) throw new Error('The project was closed.')
      // The task checks the model it really resolves against the queue's yes (the settings may change in between).
      s.start(item.text, { ...(item.pointed?.length ? { pointed: item.pointed } : {}), modelCheck: (choice) => this.modelProblem({ ok: true, ...choice }) })
    } catch (err) {
      item.status = 'paused-here'
      item.note = errorText(err)
      this.pauseWith(s, `The next request could not start: ${errorText(err)}`)
      return
    }
    const task = s.data.tasks.at(-1)
    if (!s.isRunning || !task || task.outcome !== 'running') {
      item.status = 'paused-here'
      item.note = 'The task did not start.'
      this.pauseWith(s, 'The next request could not start.')
      return
    }
    item.status = 'running'
    item.taskId = task.id
    delete item.note
    this.current = { itemId: item.id, taskId: task.id, session: s }
    this.startWatchdog()
    this.changed(s)
  }

  /** Why the next request must not start: there is no model, or it is off this computer without the yes, or it changed while off it. */
  private modelProblem(c: ModelChoice): string | null {
    if (!c.ok) return c.reason
    const off = !!c.cloud || c.rental
    const was = this.startModel
    if (off && !this.offMachineOk) {
      return `The model in use, ${c.model}, runs ${c.cloud ? 'on OpenRouter' : 'on a rented computer'}, and the queue was not started with the yes for that. Choose a model on this computer, or press Start again and say yes.`
    }
    // A queue that is on a model off this computer, or about to be, never moves to another model by itself.
    if (was && (off || was.offMachine) && (c.model !== was.model || off !== was.offMachine)) {
      return 'The model changed, and the queue was started with the yes for another one. Check the model, then press Start again.'
    }
    return null
  }

  private pauseWith(s: ProjectSession, why: string, opts: { owner?: boolean; taskId?: string } = {}): QueueState {
    s.data.queueState = 'paused'
    s.data.queuePausedWhy = why
    this.pauseAfter = false
    const left = s.data.queue?.some(startable) ?? false
    s.postNotice(
      !left
        ? `The queue paused. ${why} Nothing else is waiting in it.`
        : opts.owner
          ? `${why === QUEUE_STOPPED_BY_OWNER ? 'You stopped the queue.' : 'You paused the queue.'} Press Start in the queue to go on with the next request.`
          : `The queue paused. ${why} Later requests may build on this one, so have a look first, then press Start in the queue to go on.`,
      opts.owner ? 'info' : 'warn',
      opts.taskId
    )
    return this.changed(s)
  }
}

/** Why a task failed: the last error (or warning) the conversation shows for it. */
function lastProblem(s: ProjectSession, taskId: string): string {
  return (lastNotice(s, taskId) || 'The task did not finish.').replace(/\s+/g, ' ').slice(0, 300)
}
