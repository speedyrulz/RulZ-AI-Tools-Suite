// The task queue: requests run one after another as ordinary (attended) tasks, pausing on any problem.
import { randomUUID } from 'node:crypto'
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { promises as fs } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { chooseModel, CLOUD_NEEDS_YES, CLOUD_OLD_APP, RENTAL_NEEDS_YES, RENTAL_OLD_APP, type ModelChoice } from '@shared/modes'
import type { PointedElement } from '@shared/pointed'
import type { AgentEvent, AppSettings, ModelInfo, PendingPrompt, QueueState, TaskRecord } from '@shared/types'
import { BATCH_ACTIVE_MESSAGE } from '../src/main/agent/batch'
import {
  MAX_QUEUE_ITEMS,
  MAX_QUEUE_TEXT,
  QUEUE_ACTIVE_MESSAGE,
  QUEUE_FINISHED,
  QUEUE_LOST_TASK,
  QUEUE_SETTINGS_REFUSAL,
  QUEUE_START_NOTICE,
  QueueRunner,
  queueRefusesSettings,
  type SleepBlocker
} from '../src/main/agent/queue'
import { ProjectSession } from '../src/main/agent/session'
import { ProjectSwitcher } from '../src/main/project/projectSwitch'
import { CopySnapshots } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore, QUEUE_CLOSED_WHY, type ProjectData } from '../src/main/project/store'
import { RulzClient } from '../src/main/rulz/client'
import { startMockRulz, type MockTurn } from './helpers/mockRulz'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-queue-'))
afterAll(() => rmSync(base, { recursive: true, force: true }))
let counter = 0

const LOCAL: ModelChoice = { ok: true, model: 'local-model', rental: false }
const CLOUD: ModelChoice = { ok: true, model: 'openai/gpt-x', rental: false, cloud: true }
const RENTAL: ModelChoice = { ok: true, model: 'rented-model', rental: true }

type TaskEnd = Extract<AgentEvent, { type: 'task-end' }>

/** A stand-in for ProjectSession with only what the queue uses; tasks end when the test says so. */
class FakeSession {
  data: ProjectData
  isRunning = false
  isClosed = false
  busyWith: string | null = null
  started: string[] = []
  notices: { text: string; tone: string; taskId?: string }[] = []
  stops = 0
  listener: (e: AgentEvent) => void = () => undefined
  failNextStart: string | null = null
  /** Like ProjectSession.lastErrorRetryable: the last error was not the request's doing. */
  lastErrorRetryable = false
  /** The options the last start() got. */
  lastOpts: { pointed?: PointedElement[]; modelCheck?: (c: { model: string; rental: boolean; cloud?: true }) => string | null } = {}
  released: PointedElement[] = []
  async releasePointed(pointed: PointedElement[]): Promise<void> {
    this.released.push(...pointed)
  }
  /** Throws from postNotice once (a broken listener, say). */
  failNotice = false
  constructor(readonly root: string) {
    this.data = emptyProject(root)
  }
  start(text: string, opts: FakeSession['lastOpts'] = {}): void {
    this.lastOpts = opts
    if (this.failNextStart) {
      const m = this.failNextStart
      this.failNextStart = null
      throw new Error(m)
    }
    if (this.isRunning) throw new Error('A task is already running. Wait for it to finish or press Stop.')
    const task: TaskRecord = { id: randomUUID(), title: text, startedAt: Date.now(), outcome: 'running', steps: [], files: [] }
    this.data.tasks.push(task)
    this.isRunning = true
    this.started.push(text)
  }
  stop(): void {
    this.stops++
    // Like the real session: the task ends a moment later.
    if (this.isRunning) queueMicrotask(() => this.end('stopped'))
  }
  /** Ends the running task as the real session does: `running` goes false, then task-end. */
  end(outcome: TaskRecord['outcome'], extra: Partial<TaskEnd> = {}): void {
    const task = this.data.tasks.at(-1)!
    task.outcome = outcome
    this.isRunning = false
    this.listener({ type: 'task-end', projectPath: this.root, task, ...extra } as TaskEnd)
  }
  async saveNow(): Promise<void> {}
  postNotice(text: string, tone: string, taskId?: string): void {
    if (this.failNotice) {
      this.failNotice = false
      throw new Error('the notice broke')
    }
    this.notices.push({ text, tone, taskId })
    this.data.timeline.push({ id: randomUUID(), kind: 'notice', text, tone: tone as 'info', taskId })
  }
}

const until = async (test: () => boolean, ms = 15_000): Promise<void> => {
  const end = Date.now() + ms
  while (!test()) {
    if (Date.now() > end) throw new Error('timed out waiting')
    await sleepMs(10)
  }
}
const sleepMs = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

function fakeSleep() {
  const held = new Set<number>()
  let next = 1
  let starts = 0
  const sleep: SleepBlocker = {
    start: () => {
      starts++
      held.add(next)
      return next++
    },
    stop: (id) => void held.delete(id)
  }
  return { sleep, held, starts: () => starts }
}

function setup(opts: { model?: () => ModelChoice; batchActive?: () => boolean; watchdogMs?: number } = {}) {
  const root = join(base, `fake-${++counter}`)
  const session = new FakeSession(root)
  const states: QueueState[] = []
  const s = fakeSleep()
  let model = opts.model ?? (() => LOCAL)
  const queue = new QueueRunner({
    session: () => session as unknown as ProjectSession,
    model: () => model(),
    batchActive: opts.batchActive ?? (() => false),
    broadcast: (st) => states.push(st),
    sleep: s.sleep,
    watchdogMs: opts.watchdogMs
  })
  session.listener = (e) => queue.onAgentEvent(e)
  return {
    root,
    session,
    queue,
    states,
    sleep: s,
    setModel: (m: () => ModelChoice) => (model = m),
    statuses: () => session.data.queue!.map((i) => i.status)
  }
}

describe('the queue (runner)', () => {
  it('runs the requests in order, one task each, and ends with "finished"', () => {
    const h = setup()
    h.queue.add(h.root, ' first ')
    h.queue.add(h.root, 'second')
    expect(h.queue.state(h.root).items.map((i) => i.text)).toEqual(['first', 'second'])
    const st = h.queue.start(h.root, false)
    expect(st.state).toBe('running')
    expect(h.session.started).toEqual(['first'])
    expect(h.statuses()).toEqual(['running', 'waiting'])
    expect(h.session.data.queue![0].taskId).toBe(h.session.data.tasks[0].id)
    // The start notice, once.
    expect(h.session.notices.filter((n) => n.text === QUEUE_START_NOTICE)).toHaveLength(1)
    h.session.end('done')
    // The next one started in the same tick as the end of the first.
    expect(h.session.started).toEqual(['first', 'second'])
    expect(h.session.isRunning).toBe(true)
    expect(h.statuses()).toEqual(['done', 'running'])
    h.session.end('done')
    expect(h.statuses()).toEqual(['done', 'done'])
    expect(h.queue.state(h.root).state).toBe('idle')
    expect(h.session.notices.at(-1)).toMatchObject({ text: QUEUE_FINISHED, tone: 'ok' })
    expect(h.session.notices.filter((n) => n.text === QUEUE_START_NOTICE)).toHaveLength(1)
    expect(h.states.at(-1)!.state).toBe('idle')
    // Two tasks, each its own (each gets its own restore point and Undo in the real session).
    expect(h.session.data.tasks.map((t) => t.title)).toEqual(['first', 'second'])
  })

  it('pauses when the owner stops the task, and carries on with the next one on Start', () => {
    const h = setup()
    h.queue.add(h.root, 'a')
    h.queue.add(h.root, 'b')
    h.queue.start(h.root, false)
    h.session.end('stopped')
    expect(h.statuses()).toEqual(['stopped', 'waiting'])
    const st = h.queue.state(h.root)
    expect(st).toMatchObject({ state: 'paused', pausedWhy: 'The task was stopped.' })
    expect(h.session.started).toEqual(['a'])
    expect(h.session.notices.at(-1)!.tone).toBe('warn')
    // Start again: the next request, not the stopped one; no second start notice.
    h.queue.start(h.root, false)
    expect(h.session.started).toEqual(['a', 'b'])
    expect(h.session.notices.filter((n) => n.text === QUEUE_START_NOTICE)).toHaveLength(1)
  })

  it('pauses on a failed task, with the reason the conversation gave', () => {
    const h = setup()
    h.queue.add(h.root, 'a')
    h.queue.add(h.root, 'b')
    h.queue.start(h.root, false)
    const taskId = h.session.data.tasks[0].id
    h.session.data.timeline.push({ id: 'n1', kind: 'notice', text: 'The model could not be loaded.', tone: 'error', taskId })
    h.session.end('error')
    expect(h.statuses()).toEqual(['failed', 'waiting'])
    expect(h.session.data.queue![0].note).toBe('The model could not be loaded.')
    expect(h.queue.state(h.root).pausedWhy).toBe('The task failed: The model could not be loaded.')
    expect(h.session.notices.at(-1)!.taskId).toBe(taskId)
  })

  it('pauses on a task that was cut off', () => {
    const h = setup()
    h.queue.add(h.root, 'a')
    h.queue.add(h.root, 'b')
    h.queue.start(h.root, false)
    h.session.end('done', { cutOff: true })
    expect(h.statuses()).toEqual(['failed', 'waiting'])
    expect(h.queue.state(h.root).pausedWhy).toMatch(/cut off/)
  })

  it('pauses when saved checks are broken or could not run, and goes on when they all work', () => {
    for (const checks of [
      { works: 2, broken: 1, couldNotRun: 0 },
      { works: 2, broken: 0, couldNotRun: 1 }
    ]) {
      const h = setup()
      h.queue.add(h.root, 'a')
      h.queue.add(h.root, 'b')
      h.queue.start(h.root, false)
      h.session.end('done', { checks })
      expect(h.statuses()).toEqual(['failed', 'waiting'])
      expect(h.queue.state(h.root).state).toBe('paused')
      expect(h.queue.state(h.root).pausedWhy).toMatch(/Saved checks/)
    }
    const h = setup()
    h.queue.add(h.root, 'a')
    h.queue.add(h.root, 'b')
    h.queue.start(h.root, false)
    h.session.end('done', { checks: { works: 3, broken: 0, couldNotRun: 0 } })
    expect(h.statuses()).toEqual(['done', 'running'])
  })

  it('keeps other work out while running, also between two requests, and lets it in once paused', () => {
    const h = setup()
    h.queue.add(h.root, 'a')
    h.queue.add(h.root, 'b')
    h.queue.start(h.root, false)
    expect(() => h.queue.assertIdle()).toThrow(QUEUE_ACTIVE_MESSAGE)
    // Between two requests: the guard is checked from inside the task-end of the first.
    let between: unknown = null
    const hear = h.session.listener
    h.session.listener = (e) => {
      try {
        h.queue.assertIdle()
      } catch (err) {
        between = err
      }
      hear(e)
    }
    h.session.end('done')
    expect((between as Error).message).toBe(QUEUE_ACTIVE_MESSAGE)
    expect(() => h.queue.assertIdle()).toThrow(QUEUE_ACTIVE_MESSAGE)
    // Pausing frees everything once the running task ends; Stop frees it at once.
    h.queue.stop(h.root)
    expect(() => h.queue.assertIdle()).not.toThrow()
  })

  it('refuses opening another project while the queue runs', async () => {
    const h = setup()
    h.queue.add(h.root, 'a')
    h.queue.start(h.root, false)
    const switcher = new ProjectSwitcher<FakeSession & { markClosed(): void; close(): Promise<void> }, { stop(): Promise<void> }, string>({
      current: () => ({ session: null, runner: null }),
      release: () => undefined,
      guard: () => h.queue.assertIdle(),
      dropUploads: () => undefined,
      already: () => null,
      create: async () => 'opened'
    })
    await expect(switcher.open(join(base, 'other'))).rejects.toThrow(QUEUE_ACTIVE_MESSAGE)
    await expect(switcher.close()).rejects.toThrow(QUEUE_ACTIVE_MESSAGE)
  })

  it('never runs together with a batch run', () => {
    let batch = true
    const h = setup({ batchActive: () => batch })
    h.queue.add(h.root, 'a')
    expect(() => h.queue.start(h.root, false)).toThrow(BATCH_ACTIVE_MESSAGE)
    expect(h.session.started).toEqual([])
    batch = false
    h.queue.start(h.root, false)
    // What the batch:start handler checks first.
    expect(() => h.queue.assertIdle()).toThrow(QUEUE_ACTIVE_MESSAGE)
  })

  it('refuses to start while a task runs or Undo works, and with nothing waiting', () => {
    const h = setup()
    expect(() => h.queue.start(h.root, false)).toThrow(/nothing waiting/)
    h.queue.add(h.root, 'a')
    h.session.isRunning = true
    expect(() => h.queue.start(h.root, false)).toThrow(/A task is running/)
    h.session.isRunning = false
    h.session.busyWith = 'the undo'
    expect(() => h.queue.start(h.root, false)).toThrow('Wait for the undo to finish first.')
    h.session.busyWith = null
    expect(() => h.queue.start(join(base, 'not-open'), false)).toThrow('That project is not open.')
    expect(h.queue.state(h.root).state).toBe('idle')
  })

  it('pauses with the reason when the next request cannot start (never stays running with nothing going)', () => {
    const h = setup()
    h.queue.add(h.root, 'a')
    h.queue.add(h.root, 'b')
    h.queue.start(h.root, false)
    h.session.failNextStart = 'Wait for the undo to finish first.'
    h.session.end('done')
    expect(h.statuses()).toEqual(['done', 'paused-here'])
    expect(h.queue.state(h.root)).toMatchObject({ state: 'paused', pausedWhy: 'The next request could not start: Wait for the undo to finish first.' })
    expect(() => h.queue.assertIdle()).not.toThrow()
    // A request paused here runs on the next Start.
    h.queue.start(h.root, false)
    expect(h.session.started).toEqual(['a', 'b'])
    expect(h.statuses()).toEqual(['done', 'running'])
  })

  it('asks for the yes for a model off this computer, like a batch run', () => {
    for (const [model, oldApp, needsYes] of [
      [CLOUD, CLOUD_OLD_APP, CLOUD_NEEDS_YES],
      [RENTAL, RENTAL_OLD_APP, RENTAL_NEEDS_YES]
    ] as const) {
      const h = setup({ model: () => model })
      h.queue.add(h.root, 'a')
      expect(() => h.queue.start(h.root)).toThrow(oldApp)
      expect(() => h.queue.start(h.root, false)).toThrow(needsYes)
      expect(h.session.started).toEqual([])
      h.queue.start(h.root, true)
      expect(h.session.started).toEqual(['a'])
    }
    const none = setup({ model: () => ({ ok: false, reason: 'Choose a model first.' }) })
    none.queue.add(none.root, 'a')
    expect(() => none.queue.start(none.root, true)).toThrow('Choose a model first.')
  })

  it('pauses before a request when the model changed while on OpenRouter or went off this computer without the yes', () => {
    const h = setup({ model: () => CLOUD })
    h.queue.add(h.root, 'a')
    h.queue.add(h.root, 'b')
    h.queue.start(h.root, true)
    h.setModel(() => ({ ...CLOUD, model: 'another/model' }))
    h.session.end('done')
    expect(h.statuses()).toEqual(['done', 'paused-here'])
    expect(h.queue.state(h.root).pausedWhy).toMatch(/The model changed/)
    expect(h.session.started).toEqual(['a'])

    const g = setup()
    g.queue.add(g.root, 'a')
    g.queue.add(g.root, 'b')
    g.queue.start(g.root, false)
    g.setModel(() => RENTAL)
    g.session.end('done')
    expect(g.statuses()).toEqual(['done', 'paused-here'])
    expect(g.queue.state(g.root).pausedWhy).toMatch(/runs on a rented computer, and the queue was not started with the yes/)

    // Another model on this computer is fine.
    const k = setup()
    k.queue.add(k.root, 'a')
    k.queue.add(k.root, 'b')
    k.queue.start(k.root, false)
    k.setModel(() => ({ ...LOCAL, model: 'other-local' }))
    k.session.end('done')
    expect(k.statuses()).toEqual(['done', 'running'])
  })

  it('Pause waits for the running task; Stop stops it now', async () => {
    const h = setup()
    h.queue.add(h.root, 'a')
    h.queue.add(h.root, 'b')
    h.queue.add(h.root, 'c')
    h.queue.start(h.root, false)
    expect(h.queue.pause(h.root)).toMatchObject({ state: 'running', pausing: true })
    expect(() => h.queue.assertIdle()).toThrow(QUEUE_ACTIVE_MESSAGE)
    h.session.end('done')
    expect(h.statuses()).toEqual(['done', 'waiting', 'waiting'])
    expect(h.queue.state(h.root)).toMatchObject({ state: 'paused', pausedWhy: 'You paused it.' })
    expect(h.session.notices.at(-1)!.tone).toBe('info')

    h.queue.start(h.root, false)
    expect(h.statuses()).toEqual(['done', 'running', 'waiting'])
    const st = h.queue.stop(h.root)
    // Paused at once (everything else is free again), the task stops a moment later.
    expect(st).toMatchObject({ state: 'paused', pausedWhy: 'You stopped it.' })
    expect(h.session.stops).toBe(1)
    await Promise.resolve()
    await Promise.resolve()
    expect(h.statuses()).toEqual(['done', 'stopped', 'waiting'])
    expect(h.session.data.queue![1].note).toBe('You stopped it.')
    expect(h.session.started).toEqual(['a', 'b'])
    // Pause and Stop with no task in flight (a state that should not happen) pause at once and free everything.
    for (const how of ['pause', 'stop'] as const) {
      const g = setup()
      g.queue.add(g.root, 'x')
      g.session.data.queueState = 'running'
      expect(() => g.queue.assertIdle()).toThrow(QUEUE_ACTIVE_MESSAGE)
      expect(g.queue[how](g.root)).toMatchObject({ state: 'paused' })
      expect(() => g.queue.assertIdle()).not.toThrow()
      expect(g.session.stops).toBe(0)
      expect(g.queue.holdsSleep).toBe(false)
    }
    // On a queue that is not running they change nothing.
    const k = setup()
    k.queue.add(k.root, 'x')
    expect(k.queue.pause(k.root).state).toBe('idle')
    expect(k.queue.stop(k.root).state).toBe('idle')
  })

  it('takes adds while running, removes and moves only requests that have not started, and clears the finished ones', () => {
    const h = setup()
    const [a, b, c] = ['a', 'b', 'c'].map((t) => h.queue.add(h.root, t).items.at(-1)!.id)
    h.queue.start(h.root, false)
    const d = h.queue.add(h.root, 'd').items.at(-1)!.id
    expect(() => h.queue.remove(h.root, a)).toThrow('Only requests that have not started can be removed.')
    expect(() => h.queue.move(h.root, a, 1)).toThrow('Only requests that have not started can be moved.')
    expect(() => h.queue.move(h.root, b, 0.5)).toThrow()
    expect(() => h.queue.remove(h.root, 'nope')).toThrow(/not in the queue/)
    h.queue.move(h.root, d, -5)
    expect(h.session.data.queue!.map((i) => i.text)).toEqual(['a', 'd', 'b', 'c'])
    h.queue.move(h.root, d, 1)
    expect(h.session.data.queue!.map((i) => i.text)).toEqual(['a', 'b', 'd', 'c'])
    h.queue.remove(h.root, c)
    expect(h.session.data.queue!.map((i) => i.text)).toEqual(['a', 'b', 'd'])
    h.session.end('done')
    expect(h.session.started).toEqual(['a', 'b'])
    h.queue.stop(h.root)
    h.queue.clearDone(h.root)
    // 'b' is still running (its task stops a moment later), 'd' waits.
    expect(h.session.data.queue!.map((i) => i.text)).toEqual(['b', 'd'])
    void b
  })

  it('limits the queue to 30 requests of at most 4,000 characters, checked for every caller', () => {
    const h = setup()
    expect(() => h.queue.add(h.root, '   ')).toThrow('Type a request to add to the queue.')
    expect(() => h.queue.add(h.root, 42)).toThrow('Type a request to add to the queue.')
    expect(() => h.queue.add(h.root, 'x'.repeat(MAX_QUEUE_TEXT + 1))).toThrow('at most 4,000 characters')
    h.queue.add(h.root, 'x'.repeat(MAX_QUEUE_TEXT))
    for (let i = 1; i < MAX_QUEUE_ITEMS; i++) h.queue.add(h.root, `request ${i}`)
    expect(h.queue.state(h.root).items).toHaveLength(30)
    expect(() => h.queue.add(h.root, 'one more')).toThrow('at most 30 requests')
    expect(() => h.queue.add({ path: h.root }, 'x')).toThrow('That project is not open.')
  })

  it('keeps the computer awake while it runs, also between requests, and lets it sleep on pause, finish, stop and quit', async () => {
    const h = setup()
    h.queue.add(h.root, 'a')
    h.queue.add(h.root, 'b')
    expect(h.queue.holdsSleep).toBe(false)
    h.queue.start(h.root, false)
    expect(h.sleep.held.size).toBe(1)
    h.session.end('done')
    // Still the same hold between the two requests.
    expect(h.sleep.held.size).toBe(1)
    expect(h.sleep.starts()).toBe(1)
    h.session.end('done')
    // Finished.
    expect(h.sleep.held.size).toBe(0)

    h.queue.add(h.root, 'c')
    h.queue.add(h.root, 'd')
    h.queue.start(h.root, false)
    expect(h.sleep.held.size).toBe(1)
    h.session.end('error')
    // Paused on a failure.
    expect(h.sleep.held.size).toBe(0)
    h.queue.start(h.root, false)
    expect(h.sleep.held.size).toBe(1)
    h.queue.stop(h.root)
    expect(h.sleep.held.size).toBe(0)
    await Promise.resolve()

    h.queue.add(h.root, 'e')
    h.queue.start(h.root, false)
    expect(h.sleep.held.size).toBe(1)
    h.queue.dispose()
    expect(h.sleep.held.size).toBe(0)
    expect(h.queue.state(h.root)).toMatchObject({ state: 'paused', pausedWhy: QUEUE_CLOSED_WHY })
    // The task stopped by quitting counts as stopped by the closing, not as the owner's Stop.
    h.session.end('stopped')
    expect(h.session.data.queue!.at(-1)).toMatchObject({ status: 'stopped', note: QUEUE_CLOSED_WHY })
    expect(h.sleep.held.size).toBe(0)
    expect(() => h.queue.start(h.root, false)).toThrow('The app is closing.')
  })

  it('refuses changing the model or the server while the queue runs, and nothing else', () => {
    const before = { model: 'm', serverUrl: 'http://a', apiKey: 'k' }
    expect(queueRefusesSettings(true, before, { model: 'other' })).toBe(QUEUE_SETTINGS_REFUSAL)
    expect(queueRefusesSettings(true, before, { serverUrl: 'http://b' })).toBe(QUEUE_SETTINGS_REFUSAL)
    expect(queueRefusesSettings(true, before, { apiKey: 'x' })).toBe(QUEUE_SETTINGS_REFUSAL)
    expect(queueRefusesSettings(true, before, { model: 'm', serverUrl: 'http://a' })).toBeNull()
    expect(queueRefusesSettings(true, before, {})).toBeNull()
    expect(queueRefusesSettings(false, before, { model: 'other' })).toBeNull()
  })

  it("hands each task a model check with the queue's yes", () => {
    const h = setup()
    h.queue.add(h.root, 'a')
    h.queue.start(h.root, false)
    const check = h.session.lastOpts.modelCheck!
    expect(check({ model: 'local-model', rental: false })).toBeNull()
    expect(check({ model: 'openai/gpt-x', rental: false, cloud: true })).toMatch(/runs on OpenRouter, and the queue was not started with the yes/)
    expect(check({ model: 'rented', rental: true })).toMatch(/rented computer/)
  })

  it('runs a request again on Start when its error was not its own doing (server, refusal); a real failure is skipped', () => {
    const h = setup()
    h.queue.add(h.root, 'a')
    h.queue.add(h.root, 'b')
    h.queue.start(h.root, false)
    h.session.lastErrorRetryable = true
    h.session.data.timeline.push({ id: 'n', kind: 'notice', text: 'I lost the connection to RulZ LLM Suite.', tone: 'error', taskId: h.session.data.tasks[0].id })
    h.session.end('error')
    expect(h.statuses()).toEqual(['paused-here', 'waiting'])
    expect(h.queue.state(h.root).pausedWhy).toBe('The request could not run: I lost the connection to RulZ LLM Suite.')
    h.session.lastErrorRetryable = false
    h.queue.start(h.root, false)
    expect(h.session.started).toEqual(['a', 'a'])
    h.session.end('error')
    expect(h.statuses()).toEqual(['failed', 'waiting'])
    h.queue.start(h.root, false)
    expect(h.session.started).toEqual(['a', 'a', 'b'])
  })

  it('finishes instead of pausing when Pause was pressed during the last request', () => {
    const h = setup()
    h.queue.add(h.root, 'only')
    h.queue.start(h.root, false)
    expect(h.queue.pause(h.root).pausing).toBe(true)
    h.session.end('done')
    expect(h.queue.state(h.root)).toMatchObject({ state: 'idle' })
    expect(h.queue.state(h.root).pausing).toBeUndefined()
    expect(h.session.notices.at(-1)!.text).toBe(QUEUE_FINISHED)
    expect(h.sleep.held.size).toBe(0)
  })

  it('a failed last request pauses with the reason, without "press Start", and Start or Clear finished end it', () => {
    for (const how of ['start', 'clear'] as const) {
      const h = setup()
      h.queue.add(h.root, 'only')
      h.queue.start(h.root, false)
      h.session.end('error')
      const st = h.queue.state(h.root)
      expect(st.state).toBe('paused')
      expect(h.session.notices.at(-1)!.text).toMatch(/Nothing else is waiting in it\.$/)
      expect(h.session.notices.at(-1)!.text).not.toMatch(/press Start/)
      const after = how === 'start' ? h.queue.start(h.root, false) : h.queue.clearDone(h.root)
      expect(after.state).toBe('idle')
      expect(after.pausedWhy).toBeUndefined()
    }
  })

  it('never stays running when something throws while starting', () => {
    const h = setup()
    h.queue.add(h.root, 'a')
    h.session.failNotice = true
    const st = h.queue.start(h.root, false)
    expect(st.state).toBe('paused')
    expect(st.pausedWhy).toMatch(/Something went wrong in the queue: the notice broke/)
    expect(() => h.queue.assertIdle()).not.toThrow()
    expect(h.sleep.held.size).toBe(0)
    // The model check throwing is caught the same way.
    const g = setup({ model: () => { throw new Error('no model list') } })
    g.queue.add(g.root, 'a')
    expect(() => g.queue.start(g.root, false)).toThrow('no model list')
    expect(g.queue.state(g.root).state).toBe('idle')
  })

  it('settles a request whose task-end never came (watchdog), and frees everything', async () => {
    const h = setup({ watchdogMs: 60 })
    h.queue.add(h.root, 'a')
    h.queue.add(h.root, 'b')
    h.queue.start(h.root, false)
    // The task ends, but task-end is lost (a listener before the queue threw).
    h.session.isRunning = false
    h.session.data.tasks[0].outcome = 'error'
    await until(() => h.queue.state(h.root).state === 'paused', 3000)
    expect(h.statuses()).toEqual(['stopped', 'waiting'])
    expect(h.queue.state(h.root).pausedWhy).toBe(QUEUE_LOST_TASK)
    expect(() => h.queue.assertIdle()).not.toThrow()
    expect(h.sleep.held.size).toBe(0)
    // A task still running is never settled by it.
    const g = setup({ watchdogMs: 40 })
    g.queue.add(g.root, 'a')
    g.queue.start(g.root, false)
    await sleepMs(200)
    expect(g.queue.state(g.root).state).toBe('running')
    g.session.end('done')
    expect(g.queue.state(g.root).state).toBe('idle')
  })

  it('keeps the parts of the page with a request, also over a restart, and lets go of them with it', async () => {
    const part = (picture: string): PointedElement => ({ page: 'index.html', path: '/index.html', tag: 'button', label: 'Button "Buy"', text: 'Buy', selector: '#buy', html: '<button id="buy">Buy</button>', picture })
    const [a, b, c] = ['a'.repeat(16), 'b'.repeat(16), 'c'.repeat(16)].map(part)
    const h = setup()
    h.queue.add(h.root, 'make this red', [a])
    h.queue.add(h.root, 'make this blue', [b])
    h.queue.add(h.root, 'make this round', [c])
    h.queue.add(h.root, 'without')
    expect(h.session.data.queue!.map((i) => i.pointed)).toEqual([[a], [b], [c], undefined])
    expect('pointed' in h.session.data.queue![3]).toBe(false)

    const store = new ProjectStore(join(base, `store-${++counter}`))
    await store.save(h.session.data)
    h.session.data = await store.load(h.root)
    expect(h.session.data.queue!.map((i) => i.pointed)).toEqual([[a], [b], [c], undefined])

    h.queue.remove(h.root, h.session.data.queue![1].id)
    expect(h.session.released).toEqual([b])
    h.queue.start(h.root, false)
    expect(h.session.lastOpts.pointed).toEqual([a])
    h.session.end('done')
    h.session.end('done')
    expect(h.session.started).toEqual(['make this red', 'make this round', 'without'])
    expect(h.session.lastOpts).not.toHaveProperty('pointed')
    h.queue.clearDone(h.root)
    expect(h.session.released).toEqual([b, a, c])
  })

  it('comes back paused after a restart, its running request stopped, and never resumes on its own', async () => {
    const dir = join(base, `store-${++counter}`)
    const root = join(base, `restart-${counter}`)
    const store = new ProjectStore(dir)
    const data = emptyProject(root)
    data.queue = [
      { id: '1', text: 'a', status: 'done', taskId: 't1' },
      { id: '2', text: 'b', status: 'running', taskId: 't2' },
      { id: '3', text: 'c', status: 'waiting' }
    ]
    data.queueState = 'running'
    await store.save(data)
    const loaded = await store.load(root)
    expect(loaded.queueState).toBe('paused')
    expect(loaded.queuePausedWhy).toBe(QUEUE_CLOSED_WHY)
    expect(loaded.queue!.map((i) => i.status)).toEqual(['done', 'stopped', 'waiting'])
    // Nothing starts by itself.
    const h = setup()
    h.session.data = { ...loaded, path: h.root }
    expect(h.queue.state(h.root)).toMatchObject({ state: 'paused', pausedWhy: QUEUE_CLOSED_WHY })
    expect(h.session.started).toEqual([])
    expect(() => h.queue.assertIdle()).not.toThrow()
    h.queue.start(h.root, false)
    expect(h.session.started).toEqual(['c'])
  })
})

// ---------- With the real session and the mock model server ----------

const MODEL = 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M'

async function realHarness(turns: MockTurn[], approval: AppSettings['approval'] = 'handsoff', opts: { models?: ModelInfo[] } = {}) {
  const mock = await startMockRulz({ turns })
  const root = join(base, `project-${++counter}`)
  mkdirSync(root, { recursive: true })
  const dataDir = join(base, `data-${counter}`)
  const store = new ProjectStore(dataDir)
  const settings: AppSettings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: MODEL, approval }
  const models: ModelInfo[] = opts.models ?? [{ id: MODEL, loaded: true, loadedContext: 65536 }]
  const prompts: PendingPrompt[] = []
  const ends: TaskEnd[] = []
  const trash = async (abs: string): Promise<void> => {
    mkdirSync(join(dataDir, 'trash'), { recursive: true })
    await fs.rename(abs, join(dataDir, 'trash', `${Date.now()}-${basename(abs)}`))
  }
  let queue!: QueueRunner
  const session = new ProjectSession(emptyProject(root), {
    client: new RulzClient(() => ({ url: mock.url, apiKey: '' })),
    settings: () => settings,
    store,
    emit: (e) => {
      if (e.type === 'prompt' && e.prompt) prompts.push(e.prompt)
      if (e.type === 'task-end') ends.push(e)
      queue.onAgentEvent(e)
    },
    activity: () => undefined,
    models: () => models,
    refreshModels: () => undefined,
    snapshotter: async () => new CopySnapshots(store.backupDir(root), root, trash),
    trash
  })
  const s = fakeSleep()
  queue = new QueueRunner({ session: () => session, model: () => chooseModel(settings.model, settings.modelRental, models, settings.modelCloud), batchActive: () => false, broadcast: () => undefined, sleep: s.sleep })
  return {
    root,
    settings,
    session,
    queue,
    prompts,
    ends,
    mock,
    close: async () => {
      session.stop()
      await until(() => !session.isRunning).catch(() => undefined)
      await session.close()
      await mock.close()
    }
  }
}

const call = (name: string, args: unknown) => ({ name, args })

describe('the queue with the real session', () => {
  it('runs two requests as two undoable tasks, waiting for an approval in between', async () => {
    const h = await realHarness(
      [
        { content: 'Writing it.', toolCalls: [call('write_file', { path: 'a.txt', content: 'A', summary: 'Writing a.txt' })] },
        { content: 'First done.' },
        { content: 'Writing the second.', toolCalls: [call('write_file', { path: 'b.txt', content: 'B', summary: 'Writing b.txt' })] },
        { content: 'Second done.' }
      ],
      'careful'
    )
    try {
      h.queue.add(h.root, 'Write a.txt')
      h.queue.add(h.root, 'Write b.txt')
      h.queue.start(h.root, false)
      // Careful: the file change waits for a person (the queue never approves by itself).
      await until(() => h.prompts.length === 1)
      await sleepMs(100)
      expect(h.session.data.queue!.map((i) => i.status)).toEqual(['running', 'waiting'])
      h.session.answer(h.prompts[0].id, { kind: 'approval', decision: 'allow' })
      await until(() => h.prompts.length === 2)
      h.session.answer(h.prompts[1].id, { kind: 'approval', decision: 'allow' })
      await until(() => h.session.data.queueState === 'idle')
      expect(h.session.data.queue!.map((i) => i.status)).toEqual(['done', 'done'])
      const tasks = h.session.data.tasks
      expect(tasks).toHaveLength(2)
      expect(tasks.every((t) => t.outcome === 'done' && t.snapshot)).toBe(true)
      expect(h.session.data.queue!.map((i) => i.taskId)).toEqual(tasks.map((t) => t.id))
      expect(await fs.readFile(join(h.root, 'b.txt'), 'utf8')).toBe('B')
      // Undo the second: the first stays.
      await until(() => !h.session.isRunning)
      await h.session.undo()
      await expect(fs.stat(join(h.root, 'b.txt'))).rejects.toThrow()
      expect(await fs.readFile(join(h.root, 'a.txt'), 'utf8')).toBe('A')
    } finally {
      await h.close()
    }
  })

  it('pauses on a task whose replies kept getting cut off (the session says so with task-end)', async () => {
    const cut: MockTurn = { content: 'A very long reply that', finish: 'length' }
    const h = await realHarness([cut, cut, cut, cut, { content: 'never reached' }])
    try {
      h.queue.add(h.root, 'Write a long file')
      h.queue.add(h.root, 'Then this')
      h.queue.start(h.root, false)
      await until(() => h.session.data.queueState === 'paused')
      expect(h.ends[0]).toMatchObject({ cutOff: true })
      expect(h.ends[0].task.outcome).toBe('done')
      expect(h.session.data.queue!.map((i) => i.status)).toEqual(['failed', 'waiting'])
      expect(h.session.data.tasks).toHaveLength(1)
    } finally {
      await h.close()
    }
  })

  it('refuses, inside the task, a model that became off this computer after the queue checked it', async () => {
    const CLOUD_ID = 'openai/gpt-x'
    const h = await realHarness([{ content: 'Never asked.' }], 'handsoff', {
      models: [
        { id: MODEL, loaded: true, loadedContext: 65536 },
        { id: CLOUD_ID, loaded: true, loadedContext: 65536, cloud: { provider: 'openai', free: false } }
      ]
    })
    try {
      h.queue.add(h.root, 'Do it')
      h.queue.start(h.root, false)
      // Between the queue's check and the task resolving its model (it saves a restore point first).
      h.settings.model = CLOUD_ID
      h.settings.modelCloud = true
      await until(() => h.session.data.queueState === 'paused')
      expect(h.mock.requests.filter((r) => r.body.stream)).toHaveLength(0)
      expect(h.session.data.queue![0].status).toBe('paused-here')
      expect(h.session.data.queuePausedWhy).toMatch(/runs on OpenRouter, and the queue was not started with the yes/)
    } finally {
      await h.close()
    }
  })

  it('pauses on a task that fails', async () => {
    const h = await realHarness([{ status: 500, error: 'The server broke.' }])
    try {
      h.queue.add(h.root, 'Do it')
      h.queue.add(h.root, 'Then this')
      h.queue.start(h.root, false)
      await until(() => h.session.data.queueState === 'paused')
      // A server error is not the request's doing: Start runs it again.
      expect(h.session.data.queue!.map((i) => i.status)).toEqual(['paused-here', 'waiting'])
      expect(h.session.data.queuePausedWhy).toMatch(/^The request could not run: /)
      expect(h.session.lastErrorRetryable).toBe(true)
    } finally {
      await h.close()
    }
  })
})
