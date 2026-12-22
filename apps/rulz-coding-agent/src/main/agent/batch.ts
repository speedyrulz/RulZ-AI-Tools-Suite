// Practice batch runs: the saved runs (scoreboard file) and the loop that runs the tasks one after
// another in the open project with nobody watching. It lives in the main process, so it carries on
// when the phone disconnects or the window reloads. Everything it touches comes in through
// BatchDeps, so tests run it without the app.
import { randomUUID } from 'node:crypto'
import { resolve } from 'node:path'
import { cleanBatchOptions, planBatch, settleRun } from '@shared/batch'
import { CLOUD_NEEDS_YES, CLOUD_OLD_APP, RENTAL_NEEDS_YES, RENTAL_OLD_APP, type ModelChoice } from '@shared/modes'
import type { AgentEvent, BatchItem, BatchOptions, BatchRun, BatchState, ReOverview, TaskRecord } from '@shared/types'
import { readJson, writeJsonAtomic } from '../util/jsonFile'
import type { ReSessionInfo } from '../rulz/client'
import type { ReSkillList } from '../rulz/skills'
import { decideSkills } from './reSkills'
import { practiceTask } from './reTasks'
import type { ProjectSession } from './session'

export const BATCH_ACTIVE_MESSAGE = 'A batch run is going. Stop it first.'

/** Older runs beyond this are dropped when a new one is saved. */
export const MAX_BATCH_RUNS = 200

const isRun = (r: unknown): r is BatchRun => {
  const x = r as Partial<BatchRun> | null
  return !!x && typeof x.id === 'string' && typeof x.createdAt === 'number' && Array.isArray(x.items) && !!x.options
}

/** Saved runs, newest first, in one JSON file. Writes are queued so two saves cannot overwrite each other. */
export class BatchStore {
  private runs: BatchRun[] = []
  private loaded: Promise<void> | null = null
  private queue: Promise<unknown> = Promise.resolve()

  constructor(
    private readonly path: string,
    private readonly maxRuns = MAX_BATCH_RUNS
  ) {}

  /** Reads the file once. Nothing is running when it is first read: a run still marked so was cut off. */
  load(): Promise<void> {
    this.loaded ??= readJson<unknown>(this.path, []).then(
      (raw) => {
        const list = Array.isArray(raw) ? raw.filter(isRun) : []
        this.runs = list.map(settleRun).sort((a, b) => b.createdAt - a.createdAt)
      },
      (err: unknown) => {
        // A failed read isn't kept: the next call reads the file again instead of failing until restart.
        this.loaded = null
        throw err
      }
    )
    return this.loaded
  }

  /** The runs as they are now (call load() first). */
  list(): BatchRun[] {
    return this.runs
  }

  get(id: string): BatchRun | undefined {
    return this.runs.find((r) => r.id === id)
  }

  /** Adds or replaces a run in memory at once and saves it; the promise ends when it is on disk. */
  put(run: BatchRun): Promise<void> {
    const runs = this.runs.filter((r) => r.id !== run.id)
    runs.push(run)
    runs.sort((a, b) => b.createdAt - a.createdAt)
    this.runs = runs.slice(0, this.maxRuns)
    return this.write()
  }

  remove(id: string): Promise<void> {
    this.runs = this.runs.filter((r) => r.id !== id)
    return this.write()
  }

  private write(): Promise<void> {
    const next = this.queue.catch(() => undefined).then(() => writeJsonAtomic(this.path, this.runs))
    this.queue = next
    return next
  }

  /** Waits for queued saves (tests, quitting). */
  flush(): Promise<void> {
    return this.queue.then(
      () => undefined,
      () => undefined
    )
  }
}

export interface BatchDeps {
  client: {
    /** `model`: the practice counts are for that model (LLM Suite 0.35). */
    reOverview(model?: string): Promise<ReOverview>
    preparePractice(taskId: string): Promise<{ target: string; prompt: string; family: string; tier: string }>
    describeReSession(id: string, info: ReSessionInfo): Promise<boolean>
    /** RulZ LLM Suite's RE skills (0.44.0), read when a run with skills starts. */
    reSkills(): Promise<ReSkillList>
  }
  store: BatchStore
  /** The open project's session, if any. */
  session: () => ProjectSession | null
  /** The model the agent uses now. */
  modelName: () => string
  /**
   * The model the agent would use now and whether it runs on a rental, or why there is none (never a
   * rental's unless chosen). Without it, `modelName` is taken as a local model.
   */
  model?: () => ModelChoice
  broadcast: (state: BatchState) => void
  /** Throws when something else holds the lock (the queue, a coding practice run, a save to GitHub); checked again after the last await of start(). */
  othersIdle?: () => void
  /** Milliseconds in a "minute per task"; tests make it small. */
  msPerMinute?: number
  now?: () => number
}

const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export class BatchRunner {
  private activeId: string | null = null
  private stopping: 'after' | 'now' | null = null
  /** Read fresh after an await: a stop can be asked for at any moment. */
  private stopNowAsked(): boolean {
    return this.stopping === 'now'
  }
  /** Called by onAgentEvent when the task in progress ends. */
  private waiter: ((task: TaskRecord) => void) | null = null
  /** A task of this run is running in the session now (so Stop now has something to stop). */
  private inTask = false
  private timedOut = false
  private loop: Promise<void> = Promise.resolve()
  /** Set when a task ended because the model could not be used (a rental said no, was lost or is gone): the run stops with this. */
  private halt: string | null = null

  constructor(private readonly deps: BatchDeps) {}

  private choice(): ModelChoice {
    return this.deps.model?.() ?? { ok: true, model: this.deps.modelName(), rental: false }
  }

  private now = (): number => (this.deps.now ?? Date.now)()

  get active(): boolean {
    return this.activeId !== null
  }

  /** For the handlers that start a task or change the project: refuses while a run is going. */
  assertIdle(): void {
    if (this.activeId) throw new Error(BATCH_ACTIVE_MESSAGE)
  }

  async state(): Promise<BatchState> {
    await this.deps.store.load()
    return this.snapshot()
  }

  private snapshot(): BatchState {
    return { runs: this.deps.store.list(), activeId: this.activeId, stopping: this.stopping }
  }

  private changed(): BatchState {
    const s = this.snapshot()
    this.deps.broadcast(s)
    return s
  }

  /** Waits until the run loop has ended (tests). */
  idle(): Promise<void> {
    return this.loop
  }

  /** Waits for the saved runs to be written. */
  flush(): Promise<void> {
    return this.deps.store.flush()
  }

  /** The index.ts hook: tells the runner a task of the session ended. */
  onAgentEvent(e: AgentEvent): void {
    if (e.type === 'task-end') this.waiter?.(e.task)
  }

  /**
   * `rentalOk`: the owner said yes to a rental's model (messages, files and tool results go to that
   * computer). Left out by an older phone app, which can't ask: that is refused with its own sentence.
   */
  async start(projectPath: string, label: string, options: BatchOptions, record: boolean, rentalOk?: boolean): Promise<BatchState> {
    await this.deps.store.load()
    if (this.activeId) throw new Error('A batch run is already going.')
    const session = this.deps.session()
    if (!session || resolve(session.root).toLowerCase() !== resolve(projectPath).toLowerCase()) throw new Error('That project is not open.')
    if (session.isRunning) throw new Error('A task is already running. Wait for it to finish or press Stop.')
    // Undo, Redo or Delete is still working: every task would fail at once until it ends.
    if (session.busyWith) throw new Error(`Wait for ${session.busyWith} to finish first.`)
    const opts = cleanBatchOptions(options)
    const chosen = this.choice()
    if (!chosen.ok) throw new Error(chosen.reason)
    // `rentalOk` is the one yes a run needs for a model off this computer: a rental's, or OpenRouter's (an app that sends nothing is too old to ask).
    if (chosen.cloud && rentalOk !== true) throw new Error(rentalOk === undefined ? CLOUD_OLD_APP : CLOUD_NEEDS_YES)
    if (chosen.rental && rentalOk !== true) throw new Error(rentalOk === undefined ? RENTAL_OLD_APP : RENTAL_NEEDS_YES)
    // A run with skills never runs without them (it would not be comparable): refused here, before any task runs.
    if (opts.skills) {
      const d = await decideSkills(this.deps.client, 'practice', true)
      if ('refuse' in d) throw new Error(d.refuse)
    }
    // The practice counts (and "only unsolved") are those of the model the run uses.
    const overview = await this.deps.client.reOverview(chosen.model)
    const tasks = overview.practice.tasks
    const items = planBatch(tasks, opts, new Set(tasks.filter((t) => t.solved > 0).map((t) => t.id)))
    if (!items.length) throw new Error('No tasks match.')
    // The overview took a moment: check again that nothing else got in.
    if (this.activeId) throw new Error('A batch run is already going.')
    this.deps.othersIdle?.()
    if (session.isRunning || this.deps.session() !== session) throw new Error('A task is already running. Wait for it to finish or press Stop.')
    if (session.busyWith) throw new Error(`Wait for ${session.busyWith} to finish first.`)
    const run: BatchRun = {
      id: randomUUID(),
      label: label.trim().slice(0, 80),
      createdAt: this.now(),
      status: 'running',
      projectPath: session.root,
      modelName: chosen.model,
      ...(chosen.cloud ? { modelCloud: true } : {}),
      kitDir: overview.practice.kitDir,
      record,
      options: opts,
      items,
      ...(rentalOk === true ? { rentalOk: true } : {})
    }
    this.activeId = run.id
    this.stopping = null
    this.halt = null
    void this.save(run)
    const state = this.changed()
    this.loop = this.runLoop(run.id)
    return state
  }

  stop(mode: 'after' | 'now'): BatchState {
    if (!this.activeId) return this.snapshot()
    // "Stop now" outranks "after", never the other way round.
    if (this.stopping !== 'now') this.stopping = mode
    if (mode === 'now' && this.inTask) this.deps.session()?.stop()
    return this.changed()
  }

  async delete(id: string): Promise<BatchState> {
    await this.deps.store.load()
    if (id === this.activeId) throw new Error('That run is going now. Stop it first.')
    await this.deps.store.remove(id)
    return this.changed()
  }

  private save(run: BatchRun): Promise<void> {
    return this.deps.store.put(run).catch((e) => console.error('[batch] could not save the run:', e))
  }

  private patchRun(fn: (r: BatchRun) => BatchRun): BatchRun | undefined {
    const run = this.activeId ? this.deps.store.get(this.activeId) : undefined
    if (!run) return undefined
    const next = fn(run)
    void this.save(next)
    this.changed()
    return next
  }

  private patchItem(index: number, patch: Partial<BatchItem>): BatchRun | undefined {
    return this.patchRun((r) => ({ ...r, items: r.items.map((it, i) => (i === index ? { ...it, ...patch } : it)) }))
  }

  /** Why the next task must not start: the model is gone, is another one, or became a rental's in a run that was not given the yes. */
  private modelProblem(run: BatchRun, c: ModelChoice = this.choice()): string | null {
    if (!c.ok) return c.reason
    // OpenRouter costs money and sends the code away: a run that is on one, or about to be, never moves to another model by itself.
    if ((c.cloud || run.modelCloud) && (c.model !== run.modelName || !!c.cloud !== !!run.modelCloud)) {
      return 'The model changed, and this run was started with the yes for another one. The run was stopped. Start a new run and review the model first.'
    }
    if (c.rental && !run.rentalOk) {
      return `The model in use, ${c.model}, is now on a rented computer, and this run was not started with the yes for that. The run was stopped. Choose a model on this computer, or start a new run and say yes.`
    }
    // The scoreboard credits the whole run to one model.
    if (c.model !== run.modelName) return `The model changed during the run (to ${c.model}), so the run was stopped: a run measures one model. Start a new run for the other model.`
    return null
  }

  private async runLoop(id: string): Promise<void> {
    let stopNote: string | undefined
    try {
      for (;;) {
        if (this.stopping) break
        const run = this.deps.store.get(id)
        if (!run) break
        const index = run.items.findIndex((i) => i.status === 'pending')
        if (index < 0) break
        // Checked before each task: the owner may have switched models in the meantime.
        const problem = this.modelProblem(run)
        if (problem) {
          stopNote = problem
          break
        }
        this.halt = null
        await this.runItem(index)
        if (this.halt) {
          stopNote = this.halt
          break
        }
      }
    } catch (e) {
      // Not expected (runItem catches its own failures); the run ends stopped, with what it has.
      this.patchRun((r) => ({ ...r, items: r.items.map((i) => (i.status === 'running' ? { ...i, status: 'error', error: errorText(e) } : i)) }))
    } finally {
      this.waiter = null
      this.inTask = false
      this.patchRun((r) => {
        // A task cut off above has not been tried.
        const items = r.items.map((i): BatchItem => (i.status === 'running' ? { ...i, status: 'pending', startedAt: undefined } : i))
        return { ...r, items, status: items.some((i) => i.status === 'pending') ? 'stopped' : 'done', finishedAt: this.now(), ...(stopNote ? { stopNote } : {}) }
      })
      this.activeId = null
      this.stopping = null
      this.changed()
    }
  }

  /** Runs one task to its end and records what became of it. */
  private async runItem(index: number): Promise<void> {
    const run = this.deps.store.get(this.activeId!)!
    const item = run.items[index]
    const startedAt = this.now()
    this.patchItem(index, { status: 'running', startedAt, error: undefined })
    const fail = (error: string): void => void this.patchItem(index, { status: 'error', error, ms: this.now() - startedAt })
    const session = this.deps.session()
    if (!session || resolve(session.root).toLowerCase() !== resolve(run.projectPath).toLowerCase()) return fail('The project was closed.')

    let started: ReturnType<typeof practiceTask>
    try {
      const prep = await this.deps.client.preparePractice(item.taskId)
      started = practiceTask(prep, item.taskId, run.record, run.options.skills === true)
    } catch (e) {
      return fail(errorText(e))
    }
    if (this.stopping === 'now') {
      // "Stop now" while the task was being prepared: it has not been tried. ("After" lets it have its try.)
      this.patchItem(index, { status: 'pending', startedAt: undefined })
      return
    }

    this.timedOut = false
    const ended = new Promise<TaskRecord>((resolveEnd) => (this.waiter = resolveEnd))
    let timer: NodeJS.Timeout | undefined
    // Asked again with the model the task itself resolves: it may have changed since the check before the task.
    let moved = null as string | null
    try {
      session.start(started.text, {
        shown: started.shown,
        re: started.info,
        batch: true,
        rentalOk: run.rentalOk === true,
        modelCheck: (c) => (moved = this.modelProblem(run, { ok: true, ...c }))
      })
    } catch (e) {
      this.waiter = null
      return fail(errorText(e))
    }
    this.inTask = true
    const taskRecord = session.data.tasks.at(-1)!
    this.patchItem(index, { taskRecordId: taskRecord.id })
    const minutes = run.options.minutesPerTask
    if (minutes > 0) {
      timer = setTimeout(() => {
        this.timedOut = true
        session.stop()
      }, minutes * (this.deps.msPerMinute ?? 60_000))
    }
    // "Stop now" may have been asked for between the check above and the task's start.
    if (this.stopNowAsked()) session.stop()
    const task = await ended
    clearTimeout(timer)
    this.waiter = null
    this.inTask = false
    const ms = this.now() - startedAt
    const timedOut = this.timedOut
    const stopNow = this.stopNowAsked()

    if (moved) {
      // Refused before anything was sent: the task has not had its try.
      this.halt = moved
      this.patchItem(index, { status: 'pending', startedAt: undefined, taskRecordId: undefined })
      return
    }
    const p = task.re?.practice
    const graded = task.outcome === 'done' && p?.passed !== undefined
    const rounds = toolRounds(session)
    const common = { ms, toolRounds: rounds, ...(p?.answer ? { answer: p.answer } : {}), ...(p?.expected ? { expected: p.expected } : {}) }

    if (!graded && stopNow) {
      // "Stop now" cut it off: it has not had its try, so a resumed run starts it again.
      this.patchItem(index, { status: 'pending', startedAt: undefined, taskRecordId: undefined })
      return
    }
    if (!graded && timedOut) {
      // A stopped task is not graded, so tell the Suite what became of its recorded session.
      if (run.record) {
        await this.deps.client
          .describeReSession(`agent-${task.id}`, {
            outcome: 'failed',
            notes: `Batch run: stopped at the ${minutes}-minute limit.`,
            practice: { taskId: item.taskId, family: item.family, tier: item.tier }
          })
          .catch(() => undefined)
      }
      this.patchItem(index, { status: 'timeout', ms, toolRounds: rounds })
      return
    }
    if (task.outcome === 'stopped') {
      // The owner pressed Stop on this task: it does not count, and the run goes on with the next one.
      this.patchItem(index, { status: 'stopped', ms, toolRounds: rounds })
      return
    }
    if (graded) {
      const status = p!.passed ? 'solved' : p!.answer ? 'wrong' : 'no-answer'
      this.patchItem(index, { status, ...common })
      return
    }
    // A rental that refused, was lost or is gone fails every task after this one the same way: stop the run instead.
    if (task.outcome === 'error' && session.modelRefusal) {
      this.halt = session.modelRefusal
      // A fatal OpenRouter error (no money, our limit, a refused key...) means the task never got its try: it stays pending.
      if (session.modelRefusalIsCloud) {
        this.patchItem(index, { status: 'pending', startedAt: undefined, taskRecordId: undefined })
        return
      }
    }
    this.patchItem(index, { status: 'error', ...common, error: lastProblem(session, task) })
  }
}

/**
 * Model replies that called tools in the session's last task. Counted by the session as they happen, not from the
 * conversation: a long task's older steps are folded into the summary.
 */
export function toolRounds(session: ProjectSession): number {
  return session.taskToolRounds
}

/** Why a task ended without a grade: the last error (or warning) the conversation shows for it. */
export function lastProblem(session: ProjectSession, task: TaskRecord): string {
  const notices = session.data.timeline.filter((i) => i.kind === 'notice' && i.taskId === task.id)
  const pick = [...notices].reverse().find((i) => i.kind === 'notice' && i.tone === 'error') ?? [...notices].reverse().find((i) => i.kind === 'notice' && i.tone === 'warn')
  const text = pick?.kind === 'notice' ? pick.text : ''
  return (text || (task.outcome === 'error' ? 'The task failed.' : 'The answer was not graded.')).replace(/\s+/g, ' ').slice(0, 500)
}
