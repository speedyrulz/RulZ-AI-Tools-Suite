// Coding practice runs: the saved runs (coding-runs.json, versioned, apart from the RE batch runs) and the loop that
// gives the model in use the kit's small web-page tasks one after another, each in a fresh folder of its own that the
// app owns, and grades each folder with the kit's checks (never with the model). It switches the open project to each
// practice folder, and back to the owner's project at the end; the project to go back to is on disk before the first
// switch, so a crash still gets the owner back there at the next start. Practice tasks run unattended in a strict
// mode: only the file tools in their own folder and check_page (no commands, no tool servers). Everything it touches
// comes in through CodingDeps, so tests run it without the app.
import { createHash, randomUUID } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { join, resolve } from 'node:path'
import { CODING_MAX_ERRORS_IN_ROW, CODING_MINUTES_PER_TASK, cleanAttempts, cleanCodingRun, cleanSelection, planCodingRun, settleCodingRun } from '@shared/coding'
import { DEFAULT_MAX_OUTPUT_TOKENS } from '@shared/defaults'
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
import { insideRoot, type PracticeKey } from '../project/practiceCleanup'
import { projectKey } from '../project/store'
import { readJson, writeJsonAtomic } from '../util/jsonFile'
import { lastProblem, toolRounds } from './batch'
import { gradeFolder, loadCodingKit, prepareFolder, type CheckPageFn } from './codingKit'
import type { ProjectSession } from './session'

export const CODING_ACTIVE_MESSAGE = 'A coding practice run is going. Stop it first.'
/** What a project switch (or a run) hears while practice folders are being deleted. */
export const CODING_REMOVING_MESSAGE = "A practice run's folders are being removed. Try again in a moment."
/** What the owner (or the phone) hears when trying to change the practice task's session while a run is going. */
export const CODING_HANDS_OFF_MESSAGE = 'A coding practice run is going. Stop it in Coding practice.'
export const CODING_FOREIGN_FILE_NOTICE =
  'The coding practice runs file (coding-runs.json) was written by another version of this app, so it is left as it is: its runs are not shown and no run can be started. Update the app, or move the file away.'
/**
 * The requests refused (from this computer's window and the phone alike) while a coding practice run is going: each
 * would change the practice task's session, its project or its app. The run is stopped with coding:stop only.
 */
export const CODING_HANDS_OFF_CHANNELS: ReadonlySet<string> = new Set([
  'task:start',
  'task:stop',
  'task:answer',
  'task:note',
  'task:cancelNote',
  'task:interrupt',
  'task:undo',
  'task:redo',
  'task:deleteItem',
  'project:setMemory',
  'pdf:attachPath',
  'pdf:uploadBegin',
  'pdf:uploadChunk',
  'pdf:uploadEnd',
  'pdf:remove',
  'run:start',
  'run:stop',
  'run:setCommand',
  'run:askAgent',
  'run:fix',
  'run:share',
  'run:check',
  'run:fixCheck',
  'checks:run',
  'checks:delete',
  'checks:changedOnPurpose',
  'queue:add',
  'queue:remove',
  'queue:move',
  'queue:start',
  'queue:pause',
  'queue:stop',
  'queue:clearDone',
  're:start',
  'batch:start',
  'projects:open',
  'projects:create',
  'projects:close',
  'github:prepare',
  'github:save',
  'github:leaveOut',
  // The model's load settings and mode on the server: the run's fingerprint is about them.
  'models:setLoadSettings',
  'models:reloadMode',
  // Looking for the server again can land on another address.
  'server:connect'
])

/**
 * While a coding run is going, the connection stays on the address the run started with: a reconnection that would land
 * elsewhere (or find nothing) is not taken, so a task's requests never move to another server; if that server stops
 * answering the task fails as a server error (three in a row stop the run). Normal reconnection resumes after the run.
 */
export function codingHoldsConnection(runActive: boolean, current: { url: string; status: string }, next: { url: string; status: string }): boolean {
  if (!runActive || !current.url) return false
  return next.url !== current.url || next.status !== 'connected'
}

/** The settings a run does not depend on: only these may change while it is going (theme, phone access, ...). */
const CODING_FREE_SETTINGS: ReadonlySet<string> = new Set(['theme', 'keepThinkingOpen', 'firstRunDone', 'projectsDir', 'remoteEnabled', 'remotePort', 'remoteToken'])

/**
 * While a run is going: true when a settings change (settings:update) would touch what the run was started with (server
 * address or key, model, sampling and reply length, mode, approval, instructions, steps, ...), so it is refused.
 */
export function codingRefusesSettings(patch: unknown): boolean {
  if (!patch || typeof patch !== 'object') return false
  return Object.keys(patch).some((k) => !CODING_FREE_SETTINGS.has(k))
}
export const MAX_CODING_RUNS = 200
/** The token the runner switches projects with: the switcher's guard lets it through while the run holds the lock. */
export const CODING_OWNER = 'coding-practice'
/** How long reading the model's settings may take before the run gives up. */
export const CODING_IDENTITY_TIMEOUT_MS = 30_000
/** How long a stopped task may take to end before the run stops without it. */
export const CODING_STOP_GRACE_MS = 60_000
const RUN_ID = /^[0-9a-f-]{36}$/i

const TASK_ID = /^[a-z0-9][a-z0-9_-]{0,100}$/i

/**
 * The project keys a run recorded for its task folders, each checked against the key of the folder it must belong to
 * (`<practiceRoot>/<runId>/<taskId>-<attempt>`): a recorded key that does not match (an edited or damaged file could
 * name the owner's own project) is ignored and logged, so only practice data is ever deleted by key.
 */
export function practiceKeys(practiceRoot: string, run: Pick<CodingRun, 'id' | 'items'>): PracticeKey[] {
  const keys: PracticeKey[] = []
  if (!RUN_ID.test(run.id)) return keys
  for (const item of run.items) {
    if (!item.projectKey) continue
    const ok = TASK_ID.test(item.taskId) && Number.isInteger(item.attempt) && item.attempt >= 1
    const folder = join(practiceRoot, run.id, `${item.taskId}-${item.attempt}`)
    const expected = ok ? projectKey(folder) : null
    if (expected && expected === item.projectKey) keys.push({ key: expected, folder })
    else console.warn(`[coding] ignored a recorded project key that is not its practice folder's (run ${run.id}, task ${item.taskId}): ${item.projectKey}`)
  }
  return keys
}

const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const samePath = (a: string, b: string): boolean => (process.platform === 'win32' ? resolve(a).toLowerCase() === resolve(b).toLowerCase() : resolve(a) === resolve(b))
const sha = (s: string): string => createHash('sha1').update(s).digest('hex')

/** The saved coding runs, newest first, in `{ v: 1, runs }`. A file of any other version is never written over. */
export class CodingStore {
  private runs: CodingRun[] = []
  private loaded: Promise<void> | null = null
  private queue: Promise<unknown> = Promise.resolve()
  /** Set when the file is not one this app knows (another `v`, or no `v`): shown as empty and left as it is. */
  foreign = false

  constructor(
    private readonly path: string,
    private readonly maxRuns = MAX_CODING_RUNS
  ) {}

  /** For the start dialog: why runs can't be started, when the file is foreign. */
  get notice(): string | undefined {
    return this.foreign ? CODING_FOREIGN_FILE_NOTICE : undefined
  }

  /** Reads the file once (a missing file is empty; one that can't be parsed is moved aside by readJson). */
  load(): Promise<void> {
    const MISSING = Symbol('missing')
    this.loaded ??= readJson<unknown>(this.path, MISSING).then(
      (raw) => {
        if (raw === MISSING) {
          this.runs = []
          return
        }
        const o = raw as { v?: unknown; runs?: unknown } | null
        if (!o || typeof o !== 'object' || Array.isArray(o) || o.v !== 1 || !Array.isArray(o.runs)) {
          this.foreign = true
          this.runs = []
          console.error('[coding] coding-runs.json is not a file of this version; it is left as it is.')
          return
        }
        // Nothing runs when the file is first read: a run still marked running was cut off.
        this.runs = o.runs
          .map(cleanCodingRun)
          .filter((r): r is CodingRun => r !== null)
          .map(settleCodingRun)
          .sort((a, b) => b.createdAt - a.createdAt)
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
    if (this.foreign) return Promise.reject(new Error(CODING_FOREIGN_FILE_NOTICE))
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

/** What else reaches a practice task's requests besides the model's own settings. */
export interface IdentityExtras {
  /** The owner's instructions from Settings (they go into every task's system prompt). */
  instructions?: string
  signal?: AbortSignal
}

const SUMMARY_FIELDS = ['temperature', 'top_p', 'top_k', 'min_p', 'repeat_penalty', 'presence_penalty', 'frequency_penalty']

function sorted(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(sorted)
  if (v && typeof v === 'object') return Object.fromEntries(Object.entries(v as Record<string, unknown>).sort(([a], [b]) => a.localeCompare(b)).map(([k, x]) => [k, sorted(x)]))
  return v
}

/**
 * The settings a coding task of this model runs with, as a fingerprint and in words: the Coding mode's sampling
 * (with the API server override and this app's own values, exactly as a task works them out), the reply length, the
 * mode's prompt, the owner's instructions, the context size the model is loaded with, and the practice task's fixed
 * rules (skills off, no tool servers, its own approval rules). Asking for the model's properties loads it, so the
 * context size is the one it really runs with. Throws when the model can't be used.
 */
export async function readCodingIdentity(
  client: IdentityClient,
  choice: { model: string; rental: boolean; cloud?: boolean },
  own: SamplingSettings | undefined,
  offMachineOk: boolean,
  extras: IdentityExtras = {}
): Promise<Pick<CodingIdentity, 'fingerprint' | 'settings' | 'contextSize'>> {
  const headers = modeHeaders('coding', choice.rental && offMachineOk, !!choice.cloud)
  const props = await client.modelProps(choice.model, extras.signal, headers, true)
  const modes = await client.modelModes(choice.model, extras.signal, headers)
  const sampling = withApiOverride(taskSamplingFields(choice.model, own, 'coding', modes), modes)
  const prompt = modes?.modes.coding.systemPrompt.trim() ?? ''
  const instructions = extras.instructions?.trim() ?? ''
  const maxOutputTokens = own?.maxOutputTokens ?? DEFAULT_MAX_OUTPUT_TOKENS
  const contextSize = typeof props.nCtx === 'number' && props.nCtx > 0 ? props.nCtx : null
  const canonical = JSON.stringify({
    mode: 'coding',
    sampling: sorted(sampling),
    maxOutputTokens,
    prompt: sha(prompt),
    instructions: sha(instructions),
    contextSize,
    skills: false,
    toolServers: 'none',
    approval: 'practice'
  })
  const parts = SUMMARY_FIELDS.filter((k) => typeof sampling[k] === 'number').map((k) => `${k} ${sampling[k] as number}`)
  parts.push(requestSkipsThinking(sampling) ? 'thinking off' : 'thinking on')
  if (contextSize) parts.push(`${Math.round(contextSize / 1024)}K context`)
  parts.push(`replies up to ${maxOutputTokens} tokens`)
  if (prompt) parts.push('own Coding prompt')
  if (instructions) parts.push('your instructions')
  return { fingerprint: sha(canonical).slice(0, 12), settings: parts.join(' · '), contextSize }
}

// ---------- The runner ----------

/** The project to go back to after a run (or after a crash during one). `path` null: no project was open. */
interface ReturnFile {
  v: 1
  runId: string
  path: string | null
}

type Measured = Pick<CodingIdentity, 'fingerprint' | 'settings' | 'contextSize'>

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
  /** True while a project is being opened or closed (the switcher is busy). */
  switching?: () => boolean
  session: () => ProjectSession | null
  model: () => ModelChoice
  /** What the run measures for this model (see readCodingIdentity); `signal` ends a read that takes too long. */
  identity: (choice: { model: string; rental: boolean; cloud?: boolean }, offMachineOk: boolean, signal?: AbortSignal) => Promise<Measured>
  checkPage: CheckPageFn
  /** Throws when an RE batch run, the queue or a save to GitHub is going. */
  othersIdle: () => void
  /** The server address tasks are sent to now: a task refuses one other than the run started with. */
  serverUrl?: () => string
  /** Stops the open project's app (Run my app) before grading, so the graded folder no longer changes. */
  stopApp?: () => Promise<void>
  appVersion: string
  broadcast: (state: CodingState) => void
  /** Milliseconds in a minute (tests make it small). */
  msPerMinute?: number
  minutesPerTask?: number
  /** See CODING_IDENTITY_TIMEOUT_MS / CODING_STOP_GRACE_MS (tests make them small). */
  identityTimeoutMs?: number
  stopGraceMs?: number
  now?: () => number
}

/** The model check a practice task runs with: the model it resolves must be the run's (closes the gap between the runner's check and the task). */
export function practiceModelCheck(
  identity: Pick<CodingIdentity, 'model' | 'rental' | 'cloud'>,
  seen?: (model: string) => void,
  server?: { startedWith: string; now: () => string }
) {
  const refusal = (choice: { model: string; rental: boolean; cloud?: true }): string | null => {
    const now = server?.now() ?? ''
    // No address now (the connection is down): the request fails on its own, as a server error.
    if (server && now && now !== server.startedWith) return 'The server address changed during the run, so the run was stopped: a run measures one model on one server. Start a new run.'
    if (choice.model !== identity.model) return `The model changed during the run (to ${choice.model}), so the run was stopped: a run measures one model. Start a new run for the other model.`
    if (!!choice.cloud !== !!identity.cloud || !!choice.rental !== !!identity.rental) {
      return 'Where the model runs changed during the run (this computer, a rented computer or OpenRouter), so the run was stopped. Start a new run and review the model first.'
    }
    return null
  }
  return (choice: { model: string; rental: boolean; cloud?: true }): string | null => {
    const refused = refusal(choice)
    // Only a model the task really used is recorded with the item.
    if (!refused) seen?.(choice.model)
    return refused
  }
}

/** The return file could not be read (not just missing): the owner's way back is not known, so nothing may replace it. */
const UNREADABLE = 'unreadable' as const

class IdentityTimeout extends Error {}

export class CodingRunner {
  private activeId: string | null = null
  private stopping: 'after' | 'now' | null = null
  /** Stop was pressed at some point in the run (it then ends as stopped). */
  private stopAsked = false
  private waiter: ((task: TaskRecord | null) => void) | null = null
  private inTask = false
  private timedOut = false
  private graceTimer: ReturnType<typeof setTimeout> | null = null
  private grading: AbortController | null = null
  private loop: Promise<void> = Promise.resolve()
  private halt: string | null = null
  private errorsInRow = 0
  private kit: CodingKit | null = null
  private kitVersion: string | null = null
  /** The app is quitting: no project is reopened (the return file stays for the next start). */
  private closing = false
  /** The model settings read in progress (a quit ends it). */
  private reading: AbortController | null = null
  /** Practice folders being deleted (Remove, the start-up clean-up). */
  private removing = 0
  /** A start in progress (idle() waits for it too). */
  private starting: Promise<unknown> = Promise.resolve()
  /** The server address the running run started with. */
  private startServer = ''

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
    // The switcher's guard asks this too: no project opens or closes while practice folders are deleted.
    if (this.removing) throw new Error(CODING_REMOVING_MESSAGE)
  }

  /** Runs `fn` (deleting practice folders) with switches and runs refused meanwhile (see assertIdle). */
  async whileRemoving<T>(fn: () => Promise<T>): Promise<T> {
    this.removing++
    try {
      return await fn()
    } finally {
      this.removing--
    }
  }

  /** For handlers that would change the practice task's session (Stop, notes, answers, the app's run command…). */
  assertHandsOff(): void {
    if (this.activeId) throw new Error(CODING_HANDS_OFF_MESSAGE)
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
    const notice = this.deps.store.notice
    return { runs: this.deps.store.list(), activeId: this.activeId, stopping: this.stopping, kitVersion: this.kitVersion, ...(notice ? { notice } : {}) }
  }

  private changed(): CodingState {
    const s = this.snapshot()
    this.deps.broadcast(s)
    return s
  }

  /** Resolves once no start is in progress and the run loop (if any) has ended. */
  async idle(): Promise<void> {
    await this.starting
    await this.loop
  }

  flush(): Promise<void> {
    return this.deps.store.flush()
  }

  onAgentEvent(e: AgentEvent): void {
    if (e.type === 'task-end') this.waiter?.(e.task)
  }

  /** The app is quitting: the run stops now and nothing is reopened (the next start does that). */
  appClosing(): void {
    this.closing = true
    this.reading?.abort()
    this.stop('now')
  }

  /** Reads what the run measures, giving up after the time limit (a model that never answers). */
  private async readIdentity(choice: { model: string; rental: boolean; cloud?: boolean }, ok: boolean): Promise<Measured> {
    const ctl = new AbortController()
    this.reading = ctl
    let timer: ReturnType<typeof setTimeout> | undefined
    const late = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        reject(new IdentityTimeout("Reading the model's settings took too long (the model or RulZ LLM Suite did not answer)."))
        ctl.abort()
      }, this.deps.identityTimeoutMs ?? CODING_IDENTITY_TIMEOUT_MS)
    })
    try {
      return await Promise.race([this.deps.identity(choice, ok, ctl.signal), late])
    } finally {
      clearTimeout(timer)
      if (this.reading === ctl) this.reading = null
    }
  }

  /** The return file: null only when there is none (ENOENT); any other failure to read it is UNREADABLE. */
  private async pendingReturn(): Promise<ReturnFile | null | typeof UNREADABLE> {
    let text: string
    try {
      text = await fs.readFile(this.deps.returnFile, 'utf8')
    } catch (e) {
      if ((e as NodeJS.ErrnoException)?.code === 'ENOENT') return null
      console.error('[coding] could not read the return file:', e)
      return UNREADABLE
    }
    let saved: Partial<ReturnFile> | null
    try {
      saved = JSON.parse(text.replace(/^\uFEFF/, '')) as Partial<ReturnFile> | null
    } catch (e) {
      console.error('[coding] the return file is damaged:', e)
      return UNREADABLE
    }
    // Every field as this app writes it ({ v: 1, runId, path: text or null }); anything else is damaged, not "no return".
    if (!saved || typeof saved !== 'object' || Array.isArray(saved) || saved.v !== 1 || typeof saved.runId !== 'string' || !('path' in saved) || (saved.path !== null && typeof saved.path !== 'string')) {
      console.error('[coding] the return file does not have the expected fields; it is kept')
      return UNREADABLE
    }
    return { v: 1, runId: saved.runId, path: saved.path }
  }

  private unreadableReturn(): string {
    return `The note of which project to reopen after an earlier run (${this.deps.returnFile}) can't be read, so no run starts until it can. Open your project yourself, then delete that file.`
  }

  private isPractice(p: string | null): boolean {
    return !!p && insideRoot(this.deps.practiceRoot, p)
  }

  /** Throws when something else holds the project or the model now. */
  private assertFree(): void {
    if (this.closing) throw new Error('The app is closing.')
    if (this.activeId) throw new Error('A coding practice run is already going.')
    if (this.removing) throw new Error(CODING_REMOVING_MESSAGE)
    this.deps.othersIdle()
    if (this.deps.switching?.()) throw new Error('A project is being opened or closed. Try again in a moment.')
    const s = this.deps.session()
    if (s?.isRunning) throw new Error('A task is running. Wait for it to finish or press Stop.')
    if (s?.busyWith) throw new Error(`Wait for ${s.busyWith} to finish first.`)
  }

  /**
   * Starts a run. `offMachineOk`: the owner's yes for a model on a rented computer or at OpenRouter (left out by an app
   * that can't ask: refused with its own sentence).
   */
  start(selection: CodingSelection, attempts: number, offMachineOk?: boolean): Promise<CodingState> {
    // Set before the first await: a quit meanwhile waits for this start (idle()) and the start gives up (closing).
    const p = this.startRun(selection, attempts, offMachineOk)
    // Chained: a second start that fails at once must not hide a first one still in progress.
    const before = this.starting
    this.starting = Promise.all([before, p.catch(() => undefined)])
    return p
  }

  private async startRun(selection: CodingSelection, attempts: number, offMachineOk?: boolean): Promise<CodingState> {
    if (this.closing) throw new Error('The app is closing.')
    await this.deps.store.load()
    if (this.deps.store.foreign) throw new Error(CODING_FOREIGN_FILE_NOTICE)
    this.assertFree()
    const chosen = this.deps.model()
    if (!chosen.ok) throw new Error(chosen.reason)
    if (chosen.cloud && offMachineOk !== true) throw new Error(offMachineOk === undefined ? CLOUD_OLD_APP : CLOUD_NEEDS_YES)
    if (chosen.rental && offMachineOk !== true) throw new Error(offMachineOk === undefined ? RENTAL_OLD_APP : RENTAL_NEEDS_YES)
    const sel = cleanSelection(selection)
    const kit = await this.readKit()
    this.assertFree()
    const items = planCodingRun(kit.tasks, sel, cleanAttempts(attempts))
    if (!items.length) throw new Error('No tasks match.')
    const ok = offMachineOk === true
    const server = this.deps.serverUrl?.() ?? ''
    const measured = await this.readIdentity(chosen, ok)
    this.assertFree()
    const pending = await this.pendingReturn()
    if (pending === UNREADABLE) throw new Error(this.unreadableReturn())
    if ((this.deps.serverUrl?.() ?? '') !== server) throw new Error('The server address changed while the run was starting. Start it again.')
    // Those reads took a moment: check again that nothing else got in. From here to setting activeId nothing awaits.
    this.assertFree()
    const current = this.deps.currentProject()
    // The project to go back to: the open one, unless it is a practice folder; a return still pending from an earlier
    // run (its reopening failed) is kept unless the owner is in a project of their own now. Never a practice folder.
    const realCurrent = current && !this.isPractice(current) ? current : null
    const keep = pending && !this.isPractice(pending.path) ? pending.path : null
    const back = realCurrent ?? keep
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
    this.startServer = server
    this.stopping = null
    this.stopAsked = false
    this.halt = null
    this.errorsInRow = 0
    this.kit = kit
    try {
      // Before the first switch: a crash from here on still gets the owner back to their project at the next start.
      await writeJsonAtomic(this.deps.returnFile, { v: 1, runId: run.id, path: back } satisfies ReturnFile)
      await this.deps.store.put(run)
    } catch (e) {
      // No run started: it leaves the list again (put() lists it before writing), and the return file goes back to what it was.
      await this.deps.store.remove(run.id).catch(() => undefined)
      await (pending ? writeJsonAtomic(this.deps.returnFile, pending) : fs.rm(this.deps.returnFile, { force: true })).catch((err) =>
        console.error('[coding] could not put the return file back:', err)
      )
      this.activeId = null
      this.changed()
      throw e
    }
    const state = this.changed()
    this.loop = this.runLoop(run.id)
    return state
  }

  stop(mode: 'after' | 'now'): CodingState {
    if (!this.activeId) return this.snapshot()
    this.stopAsked = true
    if (this.stopping !== 'now') this.stopping = mode
    if (mode === 'now') {
      if (this.inTask) this.stopTask()
      this.grading?.abort()
    }
    return this.changed()
  }

  /** Stops the running task; if it does not end within the grace time, the run goes on without it (see runItem). */
  private stopTask(): void {
    this.deps.session()?.stop()
    if (this.graceTimer) return
    this.graceTimer = setTimeout(() => {
      this.graceTimer = null
      this.waiter?.(null)
    }, this.deps.stopGraceMs ?? CODING_STOP_GRACE_MS)
  }

  /** Removes a run from the scoreboard, with its practice folders (`removeFolders` does the safe deleting). */
  delete(id: string, removeFolders?: (runId: string, keys: PracticeKey[]) => Promise<void>): Promise<CodingState> {
    // Held for the whole removal: a switch to (or a run in) a folder being deleted is refused meanwhile.
    return this.whileRemoving(() => this.deleteRun(id, removeFolders))
  }

  private async deleteRun(id: string, removeFolders?: (runId: string, keys: PracticeKey[]) => Promise<void>): Promise<CodingState> {
    await this.deps.store.load()
    if (id === this.activeId) throw new Error('That run is going now. Stop it first.')
    if (this.deps.switching?.()) throw new Error('A project is being opened or closed. Try again in a moment.')
    const run = this.deps.store.get(id)
    if (!run) return this.snapshot()
    const open = this.deps.currentProject()
    if (open && (await this.opensInto(join(this.deps.practiceRoot, id), open))) throw new Error("That run's folder is the open project. Open another project first, then remove the run.")
    if (this.deps.switching?.()) throw new Error('A project is being opened or closed. Try again in a moment.')
    if (RUN_ID.test(id)) await removeFolders?.(id, practiceKeys(this.deps.practiceRoot, run))
    await this.deps.store.remove(id)
    return this.changed()
  }

  /** True when `open` is `runDir` or inside it, by path and by real path (links, and case on Windows, see insideRoot). */
  private async opensInto(runDir: string, open: string): Promise<boolean> {
    if (insideRoot(runDir, open)) return true
    const [realRun, realOpen] = await Promise.all([fs.realpath(runDir).catch(() => null), fs.realpath(open).catch(() => null)])
    return !!realOpen && (insideRoot(runDir, realOpen) || (!!realRun && insideRoot(realRun, realOpen)))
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
    const moved = practiceModelCheck(run.identity)({ model: c.model, rental: c.rental, ...(c.cloud ? { cloud: true as const } : {}) })
    if (moved) return moved
    if (first) return null
    let now: Measured | null
    try {
      now = await this.readIdentity(c, run.offMachineOk === true)
    } catch (e) {
      // A model that no longer answers stops the run; any other failed read says nothing about the settings.
      if (e instanceof IdentityTimeout) return `${e.message} The run was stopped.`
      now = null
    }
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
      if (this.graceTimer) clearTimeout(this.graceTimer)
      this.graceTimer = null
      this.grading = null
      const back = await this.goBack()
      const halted = !!stopNote
      if (back) stopNote = stopNote ? `${stopNote} ${back}` : back
      const asked = this.stopAsked
      this.patchRun((r) => {
        const items = r.items.map((i): CodingItem => (i.status === 'running' ? { ...i, status: 'stopped' } : i))
        // Done only when every item settled by itself; Stop, a stop by the runner or anything left over is "stopped".
        const stopped = asked || halted || items.some((i) => i.status === 'pending' || i.status === 'stopped')
        return { ...r, items, status: stopped ? 'stopped' : 'done', finishedAt: this.now(), ...(stopNote ? { stopNote } : {}) }
      })
      this.activeId = null
      this.stopping = null
      this.kit = null
      this.changed()
    }
  }

  /** Reopens the owner's project (or closes the practice one when none was open). Returns a sentence when that failed. */
  private async goBack(): Promise<string | null> {
    if (this.closing) return 'The app closed during the run. Your project opens again the next time the app starts.'
    const saved = await this.pendingReturn()
    if (saved === UNREADABLE) {
      await this.deps.closeProject().catch(() => undefined)
      return `The note of which project to reopen (${this.deps.returnFile}) can't be read, so no project was reopened. Open your project yourself.`
    }
    const path = saved?.path ?? null
    try {
      const gone = path ? await folderGone(path) : false
      if (gone === 'unknown') {
        await this.deps.closeProject().catch(() => undefined)
        return `Your project folder (${path}) can't be reached now, so it was not reopened. It opens again the next time the app starts.`
      }
      if (path && gone) {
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
    // The project key is kept with the item, so Remove and the clean-up find the folder's app data even after the folder is gone.
    this.patchItem(index, { status: 'running', startedAt, folder, projectKey: projectKey(folder) })
    const fail = (error: string, halt = false): void => {
      if (halt) this.halt = error
      this.patchItem(index, { status: 'error', error })
    }
    if (!task) return fail('This task is no longer in the kit.')
    try {
      await prepareFolder(this.deps.kitDir, task, folder, this.deps.practiceRoot)
    } catch (e) {
      return fail(`The practice folder could not be made (${errorText(e)}).`, true)
    }
    try {
      await this.deps.openProject(folder)
    } catch (e) {
      return fail(`The practice folder could not be opened (${errorText(e)}).`, true)
    }
    if (this.stopNowAsked()) return void this.patchItem(index, { status: 'stopped' })
    const session = this.deps.session()
    if (!session || !samePath(session.root, folder)) return fail('The practice folder is not the open project.', true)

    this.timedOut = false
    let used: string | undefined
    const ended = new Promise<TaskRecord | null>((r) => (this.waiter = r))
    try {
      session.start(practicePrompt(task), {
        shown: `Coding practice: ${task.title}`,
        batch: true,
        practice: true,
        rentalOk: run.offMachineOk === true,
        modelCheck: practiceModelCheck(run.identity, (m) => (used = m), this.deps.serverUrl ? { startedWith: this.startServer, now: this.deps.serverUrl } : undefined)
      })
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
        this.stopTask()
      },
      run.minutesPerTask * (this.deps.msPerMinute ?? 60_000)
    )
    if (this.stopNowAsked()) this.stopTask()
    const t = await ended
    clearTimeout(timer)
    if (this.graceTimer) clearTimeout(this.graceTimer)
    this.graceTimer = null
    this.waiter = null
    this.inTask = false
    const ms = this.now() - began
    const timedOut = this.timedOut
    const modelUsed = used ? { model: used } : {}

    // The task never ended after it was stopped: the run can't go on with it (its session stays busy).
    if (!t) {
      const why = timedOut ? 'The task did not stop after its time limit' : 'The task did not stop when asked'
      this.halt = `${why}, so the run was stopped.`
      return void this.patchItem(index, { status: 'error', error: `${why}.`, ms, ...(timedOut ? { timedOut: true } : {}), ...modelUsed })
    }
    const rounds = toolRounds(session)
    if (this.stopNowAsked() && !timedOut) return void this.patchItem(index, { status: 'stopped', ms, toolRounds: rounds, ...modelUsed })
    // The model could not be used (a rental said no, OpenRouter refused, the model changed): every later task would fail the same way.
    if (t.outcome === 'error' && session.modelRefusal) {
      this.halt = session.modelRefusal
      return void this.patchItem(index, { status: 'error', error: session.modelRefusal, ...modelUsed })
    }
    // The server, the connection or the model itself failed: that says nothing about how well the model builds.
    if (t.outcome === 'error' && session.lastErrorRetryable) {
      this.errorsInRow++
      if (this.errorsInRow >= CODING_MAX_ERRORS_IN_ROW) this.halt = `${this.errorsInRow} tasks in a row failed with a server or connection error, so the run was stopped. Check RulZ LLM Suite and start a new run.`
      return void this.patchItem(index, { status: 'error', error: lastProblem(session, t), ms, toolRounds: rounds, ...modelUsed })
    }
    this.errorsInRow = 0
    // The owner pressed Stop on the task.
    if (t.outcome === 'stopped' && !timedOut) return void this.patchItem(index, { status: 'stopped', ms, toolRounds: rounds, ...modelUsed })
    // A frozen folder is graded: nothing the task started keeps running (commands are refused in practice anyway), nor
    // the folder's app (Run my app). When either can't be stopped the folder may still change, so it is not graded.
    const frozen = await Promise.all([session.stopBackgroundCommands(), this.deps.stopApp?.()]).then(
      () => null,
      (e: unknown) => errorText(e)
    )
    if (frozen !== null) {
      const detail = `What the task started could not be stopped before grading (${frozen}), so the folder was not graded.`
      return void this.patchItem(index, { status: 'could-not-run', checks: [{ name: 'Stop before grading', result: 'could-not-run', detail }], ms, toolRounds: rounds, ...(timedOut ? { timedOut: true } : {}), ...modelUsed })
    }
    const grading = new AbortController()
    this.grading = grading
    if (this.stopNowAsked() && !timedOut) grading.abort()
    const graded = grading.signal.aborted ? null : await gradeFolder(folder, task.checks, this.deps.checkPage, grading.signal)
    this.grading = null
    if (!graded || grading.signal.aborted) return void this.patchItem(index, { status: 'stopped', ms, toolRounds: rounds, ...(timedOut ? { timedOut: true } : {}), ...modelUsed })
    this.patchItem(index, { status: graded.result, checks: graded.checks, ms, toolRounds: rounds, ...(timedOut ? { timedOut: true } : {}), ...modelUsed })
  }

  /**
   * After a crash during a run: the owner's project is opened again (when its folder still exists) and the file is
   * cleared once that worked. Called once at app start.
   */
  async recover(): Promise<void> {
    const saved = await this.pendingReturn()
    // Unreadable: the file stays (a later start can read it, or the owner deletes it); nothing is opened.
    if (!saved || saved === UNREADABLE) return
    const path = saved.path && !this.isPractice(saved.path) ? saved.path : null
    const gone = path ? await folderGone(path) : true
    // Can't tell (no access, a drive not there now): the file stays and the project opens at a later start.
    if (gone === 'unknown') return
    if (path && !gone) await this.deps.openProject(path)
    await fs.rm(this.deps.returnFile, { force: true })
  }
}

/** Whether a project folder is gone: only "not there" (ENOENT/ENOTDIR, or not a folder) counts; other errors are 'unknown'. */
async function folderGone(path: string): Promise<boolean | 'unknown'> {
  try {
    return !(await fs.stat(path)).isDirectory()
  } catch (e) {
    const c = (e as NodeJS.ErrnoException)?.code
    return c === 'ENOENT' || c === 'ENOTDIR' ? true : 'unknown'
  }
}

/** What the model is told: the kit's prompt, and that nobody is watching. */
export function practicePrompt(task: CodingKitTask): string {
  return `${task.prompt}\n\n(This is a coding practice task: it runs unattended and the app grades the result itself. Work only in this folder, with the file tools; commands and outside tools are not available.)`
}
