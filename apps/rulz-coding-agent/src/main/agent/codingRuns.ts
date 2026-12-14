// Coding practice runs: the saved runs (coding-runs.json, versioned, apart from the RE batch runs) and the loop that
// gives the model in use the kit's small web-page tasks one after another, each in a fresh folder of its own that the
// app owns, and grades each folder with the kit's checks (never with the model). It switches the open project to each
// practice folder, and back to the owner's project at the end; the project to go back to is on disk before the first
// switch, so a crash still gets the owner back there at the next start. Everything it touches comes in through
// CodingDeps, so tests run it without the app.
import { createHash, randomUUID } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { join, resolve } from 'node:path'
import { CODING_MINUTES_PER_TASK, cleanAttempts, cleanSelection, planCodingRun, settleCodingRun } from '@shared/coding'
import {
  CLOUD_NEEDS_YES,
  CLOUD_OLD_APP,
  modeHeaders,
  RENTAL_NEEDS_YES,
  RENTAL_OLD_APP,
  requestSkipsThinking,
  taskSamplingFields,
  withApiOverride,
  type ModelChoice
} from '@shared/modes'
import type { AgentEvent, CodingIdentity, CodingItem, CodingKit, CodingKitTask, CodingRun, CodingSelection, CodingState, ModelModes, SamplingSettings, TaskRecord } from '@shared/types'
import { readJson, writeJsonAtomic } from '../util/jsonFile'
import { lastProblem, toolRounds } from './batch'
import { gradeFolder, loadCodingKit, prepareFolder, type CheckPageFn } from './codingKit'
import type { ProjectSession } from './session'

export const CODING_ACTIVE_MESSAGE = 'A coding practice run is going. Stop it first.'
export const MAX_CODING_RUNS = 200
/** The token the runner switches projects with: the switcher's guard lets it through while the run holds the lock. */
export const CODING_OWNER = 'coding-practice'
const RUN_ID = /^[0-9a-f-]{36}$/i

const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const samePath = (a: string, b: string): boolean => resolve(a).toLowerCase() === resolve(b).toLowerCase()

const isRun = (r: unknown): r is CodingRun => {
  const x = r as Partial<CodingRun> | null
  return !!x && typeof x.id === 'string' && typeof x.createdAt === 'number' && Array.isArray(x.items) && !!x.identity && typeof x.identity.model === 'string'
}

/** The saved coding runs, newest first, in `{ v: 1, runs }`. A file of a newer version is never written over. */
export class CodingStore {
  private runs: CodingRun[] = []
  private loaded: Promise<void> | null = null
  private queue: Promise<unknown> = Promise.resolve()
  /** Set when the file is of a version this app does not know: it is shown as empty and left as it is. */
  newerFile = false

  constructor(
    private readonly path: string,
    private readonly maxRuns = MAX_CODING_RUNS
  ) {}

  /** Reads the file once (a missing file is empty; one that can't be parsed is moved aside by readJson). */
  load(): Promise<void> {
    this.loaded ??= readJson<unknown>(this.path, { v: 1, runs: [] }).then(
      (raw) => {
        const o = raw as { v?: unknown; runs?: unknown } | null
        if (o && typeof o === 'object' && typeof o.v === 'number' && o.v > 1) {
          this.newerFile = true
          this.runs = []
          return
        }
        const list = o && o.v === 1 && Array.isArray(o.runs) ? o.runs.filter(isRun) : []
        // Nothing runs when the file is first read: a run still marked running was cut off.
        this.runs = list.map(settleCodingRun).sort((a, b) => b.createdAt - a.createdAt)
      },
      (err: unknown) => {
        this.loaded = null
        throw err
      }
    )
    return this.loaded
  }

  list(): CodingRun[] {
    return this.runs
  }

  get(id: string): CodingRun | undefined {
    return this.runs.find((r) => r.id === id)
  }

  put(run: CodingRun): Promise<void> {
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

  /** The 30-day clean-up deleted these runs' folders: their items say so (Open folder goes away). */
  markFoldersGone(ids: Set<string>): Promise<void> {
    if (!ids.size || !this.runs.some((r) => ids.has(r.id))) return Promise.resolve()
    this.runs = this.runs.map((r) => (ids.has(r.id) ? { ...r, items: r.items.map((i) => (i.folder ? { ...i, folderGone: true } : i)) } : r))
    return this.write()
  }

  private write(): Promise<void> {
    if (this.newerFile) return Promise.reject(new Error('The coding practice file was written by a newer version of the app, so it is left as it is.'))
    const next = this.queue.catch(() => undefined).then(() => writeJsonAtomic(this.path, { v: 1, runs: this.runs }))
    this.queue = next
    return next
  }

  flush(): Promise<void> {
    return this.queue.then(
      () => undefined,
      () => undefined
    )
  }
}

// ---------- What a run measures ----------

export interface IdentityClient {
  modelProps(model: string, signal?: AbortSignal, extra?: Record<string, string>, refresh?: boolean): Promise<{ nCtx?: number }>
  modelModes(model: string, signal?: AbortSignal, extra?: Record<string, string>): Promise<ModelModes | null>
}

const SUMMARY_FIELDS = ['temperature', 'top_p', 'top_k', 'min_p', 'repeat_penalty', 'presence_penalty', 'frequency_penalty']

function sorted(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(sorted)
  if (v && typeof v === 'object') return Object.fromEntries(Object.entries(v as Record<string, unknown>).sort(([a], [b]) => a.localeCompare(b)).map(([k, x]) => [k, sorted(x)]))
  return v
}

/**
 * The settings a coding task of this model runs with, as a fingerprint and in words: the Coding mode's sampling
 * (with the API server override and this app's own values, exactly as a task works them out), the mode's prompt and
 * the context size the model is loaded with. Skills are always off in coding practice. Asking for the model's
 * properties loads it, so the context size is the one it really runs with. Throws when the model can't be used.
 */
export async function readCodingIdentity(client: IdentityClient, choice: { model: string; rental: boolean; cloud?: boolean }, own: SamplingSettings | undefined, offMachineOk: boolean): Promise<Pick<CodingIdentity, 'fingerprint' | 'settings' | 'contextSize'>> {
  const headers = modeHeaders('coding', choice.rental && offMachineOk, !!choice.cloud)
  const props = await client.modelProps(choice.model, undefined, headers, true)
  const modes = await client.modelModes(choice.model, undefined, headers)
  const sampling = withApiOverride(taskSamplingFields(choice.model, own, 'coding', modes), modes)
  const prompt = modes?.modes.coding.systemPrompt.trim() ?? ''
  const contextSize = typeof props.nCtx === 'number' && props.nCtx > 0 ? props.nCtx : null
  const canonical = JSON.stringify({ mode: 'coding', sampling: sorted(sampling), prompt: createHash('sha1').update(prompt).digest('hex'), contextSize, skills: false })
  const parts = SUMMARY_FIELDS.filter((k) => typeof sampling[k] === 'number').map((k) => `${k} ${sampling[k] as number}`)
  parts.push(requestSkipsThinking(sampling) ? 'thinking off' : 'thinking on')
  if (contextSize) parts.push(`${Math.round(contextSize / 1024)}K context`)
  if (prompt) parts.push('own Coding prompt')
  return { fingerprint: createHash('sha1').update(canonical).digest('hex').slice(0, 12), settings: parts.join(' · '), contextSize }
}

// ---------- The runner ----------

/** The project to go back to after a run (or after a crash during one). `path` null: no project was open. */
interface ReturnFile {
  v: 1
  runId: string
  path: string | null
}

export interface CodingDeps {
  store: CodingStore
  kitDir: string
  /** Defaults to reading kit.json from kitDir. */
  loadKit?: () => Promise<CodingKit>
  /** userData/coding-practice: every practice folder is made under it. */
  practiceRoot: string
  /** userData/coding-return.json. */
  returnFile: string
  /** Opens a folder as the open project, as the run's owner (CODING_OWNER). */
  openProject: (path: string) => Promise<void>
  /** Closes the open project, as the run's owner. */
  closeProject: () => Promise<void>
  /** The open project's folder, or null. */
  currentProject: () => string | null
  session: () => ProjectSession | null
  model: () => ModelChoice
  /** What the run measures for this model (see readCodingIdentity). */
  identity: (choice: { model: string; rental: boolean; cloud?: boolean }, offMachineOk: boolean) => Promise<Pick<CodingIdentity, 'fingerprint' | 'settings' | 'contextSize'>>
  checkPage: CheckPageFn
  /** Throws when an RE batch run, the queue or a save to GitHub is going. */
  othersIdle: () => void
  appVersion: string
  broadcast: (state: CodingState) => void
  /** Milliseconds in a minute (tests make it small). */
  msPerMinute?: number
  minutesPerTask?: number
  now?: () => number
}

export class CodingRunner {
  private activeId: string | null = null
  private stopping: 'after' | 'now' | null = null
  private waiter: ((task: TaskRecord) => void) | null = null
  private inTask = false
  private timedOut = false
  private loop: Promise<void> = Promise.resolve()
  private halt: string | null = null
  private kit: CodingKit | null = null
  private kitVersion: string | null = null

  constructor(private readonly deps: CodingDeps) {}

  /** Read fresh after an await: a stop can be asked for at any moment. */
  private stopNowAsked(): boolean {
    return this.stopping === 'now'
  }

  private now = (): number => (this.deps.now ?? Date.now)()

  get active(): boolean {
    return this.activeId !== null
  }

  assertIdle(): void {
    if (this.activeId) throw new Error(CODING_ACTIVE_MESSAGE)
  }

  /** The kit as shipped (the phone may read it). */
  async readKit(): Promise<CodingKit> {
    const kit = await (this.deps.loadKit ?? (() => loadCodingKit(this.deps.kitDir)))()
    this.kitVersion = kit.version
    return kit
  }

  async state(): Promise<CodingState> {
    await this.deps.store.load()
    if (this.kitVersion === null) await this.readKit().catch(() => undefined)
    return this.snapshot()
  }

  private snapshot(): CodingState {
    return { runs: this.deps.store.list(), activeId: this.activeId, stopping: this.stopping, kitVersion: this.kitVersion }
  }

  private changed(): CodingState {
    const s = this.snapshot()
    this.deps.broadcast(s)
    return s
  }

  idle(): Promise<void> {
    return this.loop
  }

  flush(): Promise<void> {
    return this.deps.store.flush()
  }

  onAgentEvent(e: AgentEvent): void {
    if (e.type === 'task-end') this.waiter?.(e.task)
  }

  /**
   * Starts a run. `offMachineOk`: the owner's yes for a model on a rented computer or at OpenRouter (left out by an app
   * that can't ask: refused with its own sentence).
   */
  async start(selection: CodingSelection, attempts: number, offMachineOk?: boolean): Promise<CodingState> {
    await this.deps.store.load()
    if (this.deps.store.newerFile) throw new Error('The coding practice runs were saved by a newer version of this app. Update the app to start a run.')
    if (this.activeId) throw new Error('A coding practice run is already going.')
    this.deps.othersIdle()
    const busy = (): void => {
      const s = this.deps.session()
      if (s?.isRunning) throw new Error('A task is running. Wait for it to finish or press Stop.')
      if (s?.busyWith) throw new Error(`Wait for ${s.busyWith} to finish first.`)
    }
    busy()
    const chosen = this.deps.model()
    if (!chosen.ok) throw new Error(chosen.reason)
    if (chosen.cloud && offMachineOk !== true) throw new Error(offMachineOk === undefined ? CLOUD_OLD_APP : CLOUD_NEEDS_YES)
    if (chosen.rental && offMachineOk !== true) throw new Error(offMachineOk === undefined ? RENTAL_OLD_APP : RENTAL_NEEDS_YES)
    const sel = cleanSelection(selection)
    const kit = await this.readKit()
    const items = planCodingRun(kit.tasks, sel, cleanAttempts(attempts))
    if (!items.length) throw new Error('No tasks match.')
    const ok = offMachineOk === true
    const measured = await this.deps.identity(chosen, ok)
    // Reading the model's settings took a moment: check again that nothing else got in.
    if (this.activeId) throw new Error('A coding practice run is already going.')
    this.deps.othersIdle()
    busy()
    const run: CodingRun = {
      id: randomUUID(),
      createdAt: this.now(),
      status: 'running',
      selection: sel,
      attempts: cleanAttempts(attempts),
      minutesPerTask: this.deps.minutesPerTask ?? CODING_MINUTES_PER_TASK,
      identity: {
        model: chosen.model,
        ...measured,
        kitVersion: kit.version,
        appVersion: this.deps.appVersion,
        ...(chosen.rental ? { rental: true } : {}),
        ...(chosen.cloud ? { cloud: true } : {})
      },
      items,
      ...(ok ? { offMachineOk: true } : {})
    }
    this.activeId = run.id
    this.stopping = null
    this.halt = null
    this.kit = kit
    try {
      // Before the first switch: a crash from here on still gets the owner back to their project at the next start.
      await writeJsonAtomic(this.deps.returnFile, { v: 1, runId: run.id, path: this.deps.currentProject() } satisfies ReturnFile)
      await this.deps.store.put(run)
    } catch (e) {
      this.activeId = null
      throw e
    }
    const state = this.changed()
    this.loop = this.runLoop(run.id)
    return state
  }

  stop(mode: 'after' | 'now'): CodingState {
    if (!this.activeId) return this.snapshot()
    if (this.stopping !== 'now') this.stopping = mode
    if (mode === 'now' && this.inTask) this.deps.session()?.stop()
    return this.changed()
  }

  /** Removes a run from the scoreboard, with its practice folders (`removeFolders` does the safe deleting). */
  async delete(id: string, removeFolders?: (runId: string) => Promise<void>): Promise<CodingState> {
    await this.deps.store.load()
    if (id === this.activeId) throw new Error('That run is going now. Stop it first.')
    if (!this.deps.store.get(id)) return this.snapshot()
    if (RUN_ID.test(id)) await removeFolders?.(id)
    await this.deps.store.remove(id)
    return this.changed()
  }

  private save(run: CodingRun): Promise<void> {
    return this.deps.store.put(run).catch((e) => console.error('[coding] could not save the run:', e))
  }

  private patchRun(fn: (r: CodingRun) => CodingRun): void {
    const run = this.activeId ? this.deps.store.get(this.activeId) : undefined
    if (!run) return
    void this.save(fn(run))
    this.changed()
  }

  private patchItem(index: number, patch: Partial<CodingItem>): void {
    this.patchRun((r) => ({ ...r, items: r.items.map((it, i) => (i === index ? { ...it, ...patch } : it)) }))
  }

  /** Why the next task must not start: the model or its settings changed (a run measures one model with one set of settings). */
  private async modelProblem(run: CodingRun, first: boolean): Promise<string | null> {
    const c = this.deps.model()
    if (!c.ok) return c.reason
    if (c.model !== run.identity.model) return `The model changed during the run (to ${c.model}), so the run was stopped: a run measures one model. Start a new run for the other model.`
    if (!!c.cloud !== !!run.identity.cloud || !!c.rental !== !!run.identity.rental) {
      return 'Where the model runs changed during the run (this computer, a rented computer or OpenRouter), so the run was stopped. Start a new run and review the model first.'
    }
    if (first) return null
    // A failed read says nothing about the settings: only a different answer stops the run.
    const now = await this.deps.identity(c, run.offMachineOk === true).catch(() => null)
    if (now && now.fingerprint !== run.identity.fingerprint) {
      return `The model's settings changed during the run (now: ${now.settings}), so the run was stopped: a run measures one set of settings.`
    }
    return null
  }

  private async runLoop(id: string): Promise<void> {
    let stopNote: string | undefined
    let first = true
    try {
      for (;;) {
        if (this.stopping) break
        const run = this.deps.store.get(id)
        if (!run) break
        const index = run.items.findIndex((i) => i.status === 'pending')
        if (index < 0) break
        const problem = await this.modelProblem(run, first)
        first = false
        if (problem) {
          stopNote = problem
          break
        }
        if (this.stopping) break
        this.halt = null
        await this.runItem(index)
        if (this.halt) {
          stopNote = this.halt
          break
        }
      }
    } catch (e) {
      stopNote = errorText(e)
      this.patchRun((r) => ({ ...r, items: r.items.map((i) => (i.status === 'running' ? { ...i, status: 'error', error: errorText(e) } : i)) }))
    } finally {
      this.waiter = null
      this.inTask = false
      const back = await this.goBack()
      if (back) stopNote = stopNote ? `${stopNote} ${back}` : back
      this.patchRun((r) => {
        const items = r.items.map((i): CodingItem => (i.status === 'running' ? { ...i, status: 'stopped' } : i))
        return { ...r, items, status: items.some((i) => i.status === 'pending') ? 'stopped' : 'done', finishedAt: this.now(), ...(stopNote ? { stopNote } : {}) }
      })
      this.activeId = null
      this.stopping = null
      this.kit = null
      this.changed()
    }
  }

  /** Reopens the owner's project (or closes the practice one when none was open). Returns a sentence when that failed. */
  private async goBack(): Promise<string | null> {
    const saved = await readJson<Partial<ReturnFile> | null>(this.deps.returnFile, null).catch(() => null)
    const path = typeof saved?.path === 'string' ? saved.path : null
    try {
      if (path && !(await fs.stat(path).catch(() => null))?.isDirectory()) {
        await fs.rm(this.deps.returnFile, { force: true })
        await this.deps.closeProject().catch(() => undefined)
        return `Your project folder (${path}) is gone, so no project was reopened.`
      }
      if (path) await this.deps.openProject(path)
      else await this.deps.closeProject()
      // Only once the owner is back: a failure (the app quitting) leaves it for the next start.
      await fs.rm(this.deps.returnFile, { force: true })
      return null
    } catch (e) {
      return `Your project could not be reopened (${errorText(e)}). It opens again the next time the app starts.`
    }
  }

  private folderOf(run: CodingRun, item: CodingItem): string {
    return join(this.deps.practiceRoot, run.id, `${item.taskId}-${item.attempt}`)
  }

  private async runItem(index: number): Promise<void> {
    const run = this.deps.store.get(this.activeId!)!
    const item = run.items[index]
    const task: CodingKitTask | undefined = this.kit?.tasks.find((t) => t.id === item.taskId)
    const startedAt = this.now()
    const folder = this.folderOf(run, item)
    this.patchItem(index, { status: 'running', startedAt, folder })
    const fail = (error: string, halt = false): void => {
      if (halt) this.halt = error
      this.patchItem(index, { status: 'error', error })
    }
    if (!task) return fail('This task is no longer in the kit.')
    try {
      await prepareFolder(this.deps.kitDir, task, folder)
    } catch (e) {
      return fail(`The practice folder could not be made (${errorText(e)}).`, true)
    }
    try {
      await this.deps.openProject(folder)
    } catch (e) {
      return fail(`The practice folder could not be opened (${errorText(e)}).`, true)
    }
    if (this.stopping === 'now') return void this.patchItem(index, { status: 'stopped' })
    const session = this.deps.session()
    if (!session || !samePath(session.root, folder)) return fail('The practice folder is not the open project.', true)

    this.timedOut = false
    const ended = new Promise<TaskRecord>((r) => (this.waiter = r))
    try {
      session.start(practicePrompt(task), { shown: `Coding practice: ${task.title}`, batch: true, rentalOk: run.offMachineOk === true })
    } catch (e) {
      this.waiter = null
      return fail(errorText(e))
    }
    const began = this.now()
    this.inTask = true
    this.patchItem(index, { taskRecordId: session.data.tasks.at(-1)!.id })
    const timer = setTimeout(
      () => {
        this.timedOut = true
        session.stop()
      },
      run.minutesPerTask * (this.deps.msPerMinute ?? 60_000)
    )
    if (this.stopNowAsked()) session.stop()
    const t = await ended
    clearTimeout(timer)
    this.waiter = null
    this.inTask = false
    const ms = this.now() - began
    const timedOut = this.timedOut
    const rounds = toolRounds(session, t)

    if (this.stopNowAsked() && !timedOut) return void this.patchItem(index, { status: 'stopped', ms, toolRounds: rounds })
    // The model could not be used (a rental said no, OpenRouter refused): every later task would fail the same way.
    if (t.outcome === 'error' && session.modelRefusal) return fail(session.modelRefusal, true)
    // The server, the connection or the model itself failed: that says nothing about how well the model builds.
    if (t.outcome === 'error' && session.lastErrorRetryable) return void this.patchItem(index, { status: 'error', error: lastProblem(session, t), ms, toolRounds: rounds })
    // The owner pressed Stop on the task.
    if (t.outcome === 'stopped' && !timedOut) return void this.patchItem(index, { status: 'stopped', ms, toolRounds: rounds })
    const graded = await gradeFolder(folder, task.checks, this.deps.checkPage)
    this.patchItem(index, { status: graded.result, checks: graded.checks, ms, toolRounds: rounds, ...(timedOut ? { timedOut: true } : {}) })
  }

  /**
   * After a crash during a run: the owner's project is opened again (when its folder still exists) and the file is
   * cleared once that worked. Called once at app start.
   */
  async recover(): Promise<void> {
    const saved = await readJson<Partial<ReturnFile> | null>(this.deps.returnFile, null).catch(() => null)
    if (!saved) return
    const path = typeof saved.path === 'string' ? saved.path : null
    if (path && (await fs.stat(path).catch(() => null))?.isDirectory()) await this.deps.openProject(path)
    await fs.rm(this.deps.returnFile, { force: true })
  }
}

/** What the model is told: the kit's prompt, and that nobody is watching. */
export function practicePrompt(task: CodingKitTask): string {
  return `${task.prompt}\n\n(This is a coding practice task: it runs unattended and the app grades the result itself. Work only in this folder.)`
}
