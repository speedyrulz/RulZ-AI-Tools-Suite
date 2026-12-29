import { createHash, randomBytes } from 'node:crypto'
import { readdir, stat } from 'node:fs/promises'
import { homedir } from 'node:os'
import { join } from 'node:path'
import { withoutCost } from '@shared/flow/approval'
import { obj, type Obj } from '@shared/flow/contract'
import { readRequest, readWorkflow, shownStatus, type FlowRequest, type JobStep, type RunState, type Workflow } from '@shared/flow/run'
import {
  FLOW_CHANNELS, type Draft, type Facts, type FlowSettings, type FolderPick, type FolderPurpose, type GpuFact, type ItemView, type MoneyView, type Options, type Overview,
  type Result, type RowMachine, type RunId, type RunView, type StepReport, type StepResult
} from '@shared/flow/window'
import { sendPathOk } from '@shared/sendTo'
import type { InstalledInfo } from '@shared/types'
import type { RunnerInfo } from '../runner/lock'
import { folderOf, insideReal, itemsOf, loadRun, outOf, ResultCache, RunCache, rowOf, runIdOf, readLog, stateOf, STEP_ID, stepReportOf, stepResult } from './flowFiles'
import type { JobCommand } from './flowOptions'
import { SETTLED } from './flowNotices'
import type { FlowSettingsStore } from './flowSettings'

// Everything behind `window.flow` (src/shared/flow/window.ts). Each call checks what the window sent: a RunId is looked
// up among the run folders of runs.json, a step id in that run's workflow, a request with readRequest, a setting by its
// key and kind. Nothing from the window is used as a path: folders come from main's own dialog as tokens. No Electron
// here, so that the tests can load it; flowWindow.ts gives it the dialog, Explorer and the IPC.

/** The parts of Flow (flow.ts) this needs. */
export interface FlowPort {
  runs(): Promise<string[]>
  alive(): Promise<RunnerInfo | 'unknown' | null>
  create(parent: string, workflow: { name: string; steps: unknown[] }, limit?: number): Promise<string>
  /** What a workflow with steps on vast.ai costs; null for any other. */
  money?(folder: string, workflow: Workflow, state: RunState | null, alive: boolean): Promise<MoneyView | null>
  /** What of its rented machines is left for the user, for the list; undefined when nothing is. */
  machine?(folder: string, workflow: Workflow, state: RunState | null, alive: boolean): RowMachine | undefined
  /** Why this launcher may not rent a machine; null when it may. */
  noRent?(): string | null
  send(folder: string, request: FlowRequest): Promise<string | null>
  jobApp(id: string): Promise<Obj>
  /** Runs work that uses the app outside a workflow, marked so that nothing changes it meanwhile; a sentence when it cannot. */
  withApp<T>(appId: string, work: () => Promise<T>): Promise<{ ok: T } | { error: string }>
}

/** A catalog app that has a job command. */
export interface JobAppEntry {
  id: string
  name: string
  kinds: string[]
}

export interface FlowServiceDeps {
  flow: FlowPort
  settings: FlowSettingsStore
  /** The token of the picture URLs of this launcher session (32 hex). */
  token: string
  results?: ResultCache
  /** The runs read before, by the times of their files: the overview and the pages read each run again only when it changed. */
  loaded?: RunCache
  /** This PC's cards, read at most every few seconds. */
  gpus(): Promise<GpuFact[] | null>
  freeMb(dir: string): Promise<number | null>
  /** The catalog's apps that have a job command. */
  jobApps(): JobAppEntry[]
  installed(appId: string): InstalledInfo | null | undefined
  isBusy(appId: string): boolean
  /** Runs `options` of a job command (flowOptions.ts). */
  options(app: JobCommand, kind: string): Promise<Result<Options>>
  /** Main's folder dialog, owned by the Workflows window. */
  pickFolder(purpose: FolderPurpose): Promise<string | null>
  /** shell.openPath: '' when it worked, else why not. */
  openPath(path: string): Promise<string>
  /** The launcher's own Launch of an app. */
  launch(appId: string): Promise<void>
  /** Shows the Rentals page in the launcher's window. */
  openRentals?(): void
  onSettings?(s: FlowSettings): void
  /** The user asked something of this run. */
  onSent?(folder: string): void
  /** The user's folder, hidden in reports; this PC's own unless a test says otherwise. */
  home?: string
  log(line: string): void
  /** Tests only. */
  now?(): number
}

export const UNKNOWN_RUN = 'This workflow is not in the list of workflows any more.'
const NO_STEP = 'There is no such step in this workflow.'
const PURPOSES: readonly FolderPurpose[] = ['source', 'references', 'runs']
/**
 * The settings that may hold a folder the user chose, by kind: the path to it in the step's settings (`*` for any item of a
 * list), and the purpose its folder was chosen for.
 */
const FOLDER_SETTINGS: Record<string, { at: string[]; purpose: FolderPurpose }> = {
  crawl: { at: ['source', 'folder'], purpose: 'source' },
  'lora-test': { at: ['references', '*'], purpose: 'references' }
}
const TOKENS_MAX = 1000
/** Where `train` puts the saves of a training that was stopped (SO_FAR in the Trainer's jobs_train.py). */
const SO_FAR = 'saved-so-far'
/** How long an app's answer to `options` is kept: what is saved in the app later shows after that. */
export const OPTIONS_KEEP_MS = 60_000

/**
 * A string that may name a file or folder of this PC: a drive letter, `\\`, `\`, `/` or `~` at the start, `.\` `..\` `./`
 * `../`, a `file:` link, or a variable of Windows (`%NAME%`). Spaces around it do not count. A web address
 * (http or https) is none, also with %-escapes in it.
 */
export function looksLikePath(v: string): boolean {
  const t = v.trim()
  if (/^https?:\/\/[^\\]*$/i.test(t)) return false
  return /^[A-Za-z]:/.test(t) || /^[\\/~]/.test(t) || /^\.\.?[\\/]/.test(t) || /^file:/i.test(t) || /%[A-Za-z_][\w()]*%/.test(t)
}

const isFolderRef = (v: unknown): v is { folderToken: string } => obj(v) && Object.keys(v).length === 1 && typeof v.folderToken === 'string'
/** A choice the app saved, as the contract has it: `{ name, value }`. */
const isSaved = (v: unknown): v is { name: string; value: unknown } => obj(v) && Object.keys(v).length === 2 && typeof v.name === 'string' && 'value' in v
/** The model that a step downloads to its rented machine: a choice of an app too, though it lies beside the settings. */
const rentedModel = (step: JobStep): Obj => (obj(step.where.rental) && 'model' in step.where.rental ? { model: step.where.rental.model } : {})
const hashOf = (value: unknown): string => createHash('sha256').update(JSON.stringify(value) ?? 'undefined').digest('hex')
const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

class Refused extends Error {}

/** The folders in a step's settings, where the contract has them (`source.folder` of a crawl, `references` of a test). */
function foldersOf(kind: string, s: Obj): string[] {
  if (kind === 'crawl' && obj(s.source) && typeof s.source.folder === 'string') return [s.source.folder]
  if (kind === 'lora-test' && Array.isArray(s.references)) return s.references.filter((r): r is string => typeof r === 'string')
  return []
}

export class FlowService {
  private readonly tokens = new Map<string, { path: string; purpose: FolderPurpose }>()
  /** The values of saved choices that an app's `options` or a run of this PC gave: they may hold the app's own paths. */
  private readonly knownSaved = new Set<string>()
  private readonly optionsCache = new Map<string, { at: number; answer: Promise<Result<Options>> }>()
  private readonly results: ResultCache
  private readonly loaded: RunCache

  constructor(private readonly d: FlowServiceDeps) {
    this.results = d.results ?? new ResultCache()
    this.loaded = d.loaded ?? new RunCache()
  }

  // ---------- runs ----------

  private async folders(): Promise<string[]> {
    try {
      return await this.d.flow.runs()
    } catch (e) {
      this.d.log(`Workflows: ${message(e)}`)
      return []
    }
  }

  private async folder(id: unknown): Promise<string | null> {
    return folderOf(id, await this.folders())
  }

  private async aliveFolder(): Promise<{ info: RunnerInfo | 'unknown' | null }> {
    return { info: await this.d.flow.alive().catch(() => 'unknown' as const) }
  }

  async overview(): Promise<Overview> {
    const folders = await this.folders()
    const { info } = await this.aliveFolder()
    const works = info && info !== 'unknown' ? runIdOf(info.folder) : null
    const live = folders.some((f) => runIdOf(f) === works) ? works : null
    const runs = []
    // (the newest first)
    for (const f of [...folders].reverse()) {
      // (rowOf only reads the run, which the cache shares)
      const run = await this.loaded.get(f)
      if (!run) continue
      const alive = live === runIdOf(f)
      runs.push(rowOf(run, alive, this.d.flow.machine?.(f, run.workflow, run.state, alive)))
    }
    return { runs, live, unknownRunner: info === 'unknown' || (!!info && !live) }
  }

  /** The run is done or closed and no rented machine of it is left: nothing changes until the user goes on with it. */
  async settled(folder: string): Promise<boolean> {
    const run = await this.loaded.get(folder)
    return !!run?.state && SETTLED.includes(run.state.status) && !this.d.flow.machine?.(folder, run.workflow, run.state, false)
  }

  async run(id: unknown): Promise<Result<RunView>> {
    const folder = await this.folder(id)
    if (!folder) return { error: UNKNOWN_RUN }
    const run = await this.loaded.get(folder)
    if (!run) return { error: 'The files of this workflow cannot be read.' }
    const { info } = await this.aliveFolder()
    const alive = !!info && info !== 'unknown' && runIdOf(info.folder) === runIdOf(folder)
    const s = stateOf(run)
    const results: Record<string, StepResult | null> = {}
    const gpus: Record<string, GpuFact | null> = {}
    const shown = shownStatus(s, alive)
    let savedSoFar: RunView['savedSoFar']
    const jobs = run.workflow.steps.filter((x): x is JobStep => x.type === 'job')
    const cards = jobs.some((x) => typeof x.where.gpu === 'string') ? await this.d.gpus() : null
    for (const step of jobs) {
      const out = outOf(folder, s, step.id)
      results[step.id] = out && (await insideReal(out, folder)) ? stepResult(await this.results.get(out)) : null
      if (step.kind === 'train' && out && !results[step.id] && ['stopped', 'failed'].includes(s.steps[step.id].state) && (await insideReal(join(out, SO_FAR), folder))) {
        const files = await readdir(join(out, SO_FAR), { withFileTypes: true }).then((all) => all.filter((f) => f.isFile() && /\.safetensors$/i.test(f.name)).length, () => 0)
        if (files > 0) savedSoFar = { step: step.id, files }
      }
      const gpu = step.where.gpu
      if (typeof gpu === 'string') gpus[gpu] = cards?.find((c) => c.uuid.toLowerCase() === gpu.toLowerCase()) ?? null
    }
    const money = await this.d.flow.money?.(folder, run.workflow, run.state, alive)
    return {
      ok: {
        id: runIdOf(folder),
        name: run.workflow.name,
        label: folder,
        workflow: run.workflow,
        state: s,
        shown,
        alive,
        ...(savedSoFar ? { savedSoFar } : {}),
        ...(run.damaged ? { lost: true as const } : {}),
        log: await readLog(folder),
        results,
        gpus,
        ...(money ? { money } : {})
      }
    }
  }

  async items(id: unknown, step: unknown): Promise<Result<ItemView[]>> {
    const folder = await this.folder(id)
    if (!folder) return { error: UNKNOWN_RUN }
    if (typeof step !== 'string' || !STEP_ID.test(step)) return { error: NO_STEP }
    const run = await this.loaded.get(folder)
    if (!run) return { error: 'The files of this workflow cannot be read.' }
    const items = await itemsOf(run, step, this.d.token, this.results)
    return typeof items === 'string' ? { error: items } : { ok: items }
  }

  async stepReport(id: unknown, step: unknown): Promise<Result<StepReport>> {
    const folder = await this.folder(id)
    if (!folder) return { error: UNKNOWN_RUN }
    if (typeof step !== 'string' || !STEP_ID.test(step)) return { error: NO_STEP }
    const run = await this.loaded.get(folder)
    if (!run) return { error: 'The files of this workflow cannot be read.' }
    const report = await stepReportOf(run, step, this.d.home ?? homedir())
    return typeof report === 'string' ? { error: report } : { ok: report }
  }

  // ---------- setting up ----------

  async facts(): Promise<Facts> {
    const apps: Facts['apps'] = {}
    for (const a of this.d.jobApps()) {
      const info = this.d.installed(a.id)
      const job = info ? await this.d.flow.jobApp(a.id).catch(() => ({ problem: 'unknown' })) : null
      apps[a.id] = {
        installed: !!info,
        version: info ? (info.versionLabel ?? info.version ?? null) : null,
        kinds: job && !('problem' in job) && Array.isArray(job.kinds) ? (job.kinds as string[]) : []
      }
    }
    const runsFolder = await this.d.settings.runsFolder()
    return { apps, gpus: (await this.d.gpus()) ?? [], diskFreeMb: await this.d.freeMb(runsFolder), runsFolder, noRent: this.d.flow.noRent?.() ?? null }
  }

  async options(appId: unknown, kind: unknown): Promise<Result<Options>> {
    const app = this.d.jobApps().find((a) => a.id === appId)
    if (!app || typeof kind !== 'string' || !app.kinds.includes(kind)) return { error: 'That app has no such step.' }
    if (this.d.isBusy(app.id)) return { error: `Wait until ${app.name} is installed, updated or removed, then try again.` }
    const job = await this.d.flow.jobApp(app.id)
    if (typeof job.problem === 'string') return { error: job.problem }
    if (!Array.isArray(job.kinds) || !job.kinds.includes(kind)) return { error: `Update ${app.name} first.` }
    const key = JSON.stringify([app.id, job.version ?? null, kind])
    const now = this.d.now?.() ?? Date.now()
    let kept = this.optionsCache.get(key)
    if (kept && now - kept.at > OPTIONS_KEEP_MS) {
      this.optionsCache.delete(key)
      kept = undefined
    }
    if (!kept) {
      const command = { name: app.name, dir: String(job.dir), program: String(job.program), args: job.args as string[] }
      // (the app's Python runs from its folder meanwhile: marked in Flow, so that nothing changes, cleans up or stops the app)
      const answer = this.d.flow
        .withApp(app.id, () => this.d.options(command, kind))
        .then((r): Result<Options> => ('error' in r ? r : r.ok))
        .catch((e: unknown) => ({ error: `${app.name} could not list its saved choices: ${message(e)}` }))
      const entry = { at: now, answer }
      this.optionsCache.set(key, entry)
      // (only an answer is kept: a failure is asked again next time)
      void answer.then((a) => {
        if ('error' in a && this.optionsCache.get(key) === entry) this.optionsCache.delete(key)
      })
      kept = entry
    }
    const a = await kept.answer
    if ('ok' in a) for (const list of Object.values(a.ok)) for (const choice of list) this.knownSaved.add(hashOf(choice.value))
    return a
  }

  private newToken(path: string, purpose: FolderPurpose): FolderPick {
    const token = randomBytes(16).toString('hex')
    this.tokens.set(token, { path, purpose })
    // (the oldest go first)
    for (const k of this.tokens.keys()) {
      if (this.tokens.size <= TOKENS_MAX) break
      this.tokens.delete(k)
    }
    return { token, label: path }
  }

  async chooseFolder(purpose: unknown): Promise<FolderPick | null> {
    if (!PURPOSES.includes(purpose as FolderPurpose)) throw new Error('There is no such kind of folder to choose.')
    const path = await this.d.pickFolder(purpose as FolderPurpose)
    return path ? this.newToken(path, purpose as FolderPurpose) : null
  }

  /**
   * A step's settings with the chosen folders in place of their tokens. A token is taken only where the contract has a
   * folder; any other string that names a file or folder of this PC is refused, except inside a saved choice that an
   * app's `options` (or a run of this PC) gave as it is. `kept`: for a rerun, the folders the step has now, which may come
   * back as they are where the contract has a folder.
   */
  private resolveSettings(kind: string, settings: Obj, kept: ReadonlySet<string> = new Set()): Obj {
    const slot = FOLDER_SETTINGS[kind] ?? null
    const fitsFolder = (at: string[]): boolean => !!slot && at.length === slot.at.length && at.every((k, i) => slot.at[i] === '*' || slot.at[i] === k)
    const PATH = 'A setting names a folder or file of this PC. Choose folders with Browse.'
    const walk = (v: unknown, at: string[]): unknown => {
      const folder = fitsFolder(at)
      if (isFolderRef(v)) {
        if (!folder || !slot) throw new Refused('A folder cannot be chosen for that setting.')
        const t = this.tokens.get(v.folderToken)
        if (!t) throw new Refused('A folder you chose is not known any more. Choose it again.')
        if (t.purpose !== slot.purpose) throw new Refused('That folder was chosen for something else. Choose it again.')
        if (!sendPathOk('folder', t.path)) throw new Refused(`The folder ${t.path} cannot be used by the apps. Choose another one.`)
        return t.path
      }
      if (typeof v === 'string') {
        // (a folder slot holds a folder chosen with Browse, or for a rerun the one it has now)
        if (folder ? !kept.has(v.toLowerCase()) : looksLikePath(v)) throw new Refused(PATH)
        return v
      }
      if (Array.isArray(v)) return v.map((x) => walk(x, [...at, '*']))
      if (obj(v)) {
        // A saved choice as the app gave it, only as a whole setting of the step: it may hold the app's own paths.
        if (at.length === 1 && !folder && isSaved(v) && this.knownSaved.has(hashOf(v.value))) return structuredClone(v)
        return Object.fromEntries(
          Object.entries(v).map(([k, x]) => {
            if (looksLikePath(k)) throw new Refused(PATH)
            return [k, walk(x, [...at, k])]
          })
        )
      }
      return v
    }
    return walk(settings, []) as Obj
  }

  async create(draft: unknown): Promise<Result<RunId>> {
    if (!obj(draft) || !obj(draft.workflow)) return { error: 'This workflow cannot be made.' }
    const w = readWorkflow(structuredClone(draft.workflow))
    if (!w) return { error: 'This workflow has a step that does not fit the others.' }
    try {
      for (const step of w.steps) {
        if (step.type !== 'job') continue
        step.settings = this.resolveSettings(step.kind, step.settings)
        // (it holds no folder of this PC either: the answer is the same, or it is refused)
        this.resolveSettings(step.kind, rentedModel(step))
      }
    } catch (e) {
      if (e instanceof Refused) return { error: e.message }
      throw e
    }
    try {
      const { limit } = draft
      if (limit !== undefined && typeof limit !== 'number') return { error: 'The limit for vast.ai is not a number.' }
      const folder = await this.d.flow.create(await this.d.settings.runsFolder(), w, ...(limit === undefined ? [] : [limit]))
      return { ok: runIdOf(folder) }
    } catch (e) {
      return { error: message(e) }
    }
  }

  async draftFrom(id: unknown): Promise<Result<Draft>> {
    const folder = await this.folder(id)
    if (!folder) return { error: UNKNOWN_RUN }
    const run = await loadRun(folder)
    if (!run) return { error: 'The files of this workflow cannot be read.' }
    // (never with the limit: what may be spent is typed for each workflow)
    const workflow: Workflow = withoutCost(structuredClone(run.workflow))
    for (const step of workflow.steps) {
      if (step.type !== 'job') continue
      // (a rerun's settings are the step's own from then on)
      const changed = run.state?.steps[step.id]?.settings
      if (obj(changed)) step.settings = structuredClone(changed)
      const s = step.settings
      for (const v of Object.values({ ...s, ...rentedModel(step) })) if (isSaved(v)) this.knownSaved.add(hashOf(v.value))
      const source = s.source
      if (step.kind === 'crawl' && obj(source) && typeof source.folder === 'string') {
        s.source = { ...source, folder: { folderToken: this.newToken(source.folder, 'source').token } }
      }
      if (step.kind === 'lora-test' && Array.isArray(s.references)) {
        s.references = s.references.map((r) => (typeof r === 'string' ? { folderToken: this.newToken(r, 'references').token } : r))
      }
    }
    return { ok: { workflow } }
  }

  async send(id: unknown, request: unknown): Promise<string | null> {
    const folder = await this.folder(id)
    if (!folder) return UNKNOWN_RUN
    let r = readRequest(request)
    if (!r) return 'This request does not fit a workflow.'
    if (r.request === 'rerun' && r.settings) {
      const run = await loadRun(folder)
      const step = run?.workflow.steps.find((x) => x.id === (r as { step: string }).step)
      if (!step || step.type !== 'job') return 'The new settings do not fit that step.'
      // What the step has now may come back as it is: its saved choices and its folders (also after a launcher restart).
      const now = [step.settings, run?.state?.steps[step.id]?.settings].filter((x): x is Obj => obj(x))
      const kept = new Set<string>()
      for (const settings of now) {
        for (const v of Object.values(settings)) if (isSaved(v)) this.knownSaved.add(hashOf(v.value))
        for (const f of foldersOf(step.kind, settings)) kept.add(f.toLowerCase())
      }
      try {
        r = { ...r, settings: this.resolveSettings(step.kind, r.settings, kept) }
      } catch (e) {
        if (e instanceof Refused) return e.message
        throw e
      }
    }
    const problem = await this.d.flow.send(folder, r)
    this.d.onSent?.(folder)
    return problem
  }

  async openFolder(id: unknown, step: unknown): Promise<string | null> {
    const folder = await this.folder(id)
    if (!folder) return UNKNOWN_RUN
    let path = folder
    if (step !== null) {
      if (typeof step !== 'string' || !STEP_ID.test(step)) return NO_STEP
      const run = await loadRun(folder)
      const out = run?.state && run.workflow.steps.some((x) => x.id === step) ? outOf(folder, run.state, step) : null
      if (!out) return 'This step has no result folder yet.'
      if (!(await insideReal(out, folder))) return 'The result folder of this step is not there, or not inside the folder of the workflow.'
      path = out
    }
    // (only a folder is opened: Explorer would start a file)
    if (!(await stat(path).then((st) => st.isDirectory(), () => false))) return 'This folder is not there any more.'
    const error = await this.d.openPath(path).catch((e: unknown) => message(e))
    return error ? error : null
  }

  async openInApp(id: unknown, step: unknown): Promise<string | null> {
    const folder = await this.folder(id)
    if (!folder) return UNKNOWN_RUN
    const run = await loadRun(folder)
    const def = run?.workflow.steps.find((x) => x.id === step)
    if (!def) return NO_STEP
    if (def.type !== 'job' || (def.kind !== 'train' && def.kind !== 'lora-test')) return 'Only the training and its test open in an app.'
    const name = this.d.jobApps().find((a) => a.id === def.app)?.name ?? def.app
    if (!this.d.installed(def.app)) return `Install ${name} first.`
    try {
      await this.d.launch(def.app)
      return null
    } catch (e) {
      return message(e)
    }
  }

  async openRentals(): Promise<string | null> {
    if (!this.d.openRentals) return 'The Rentals page is in the launcher. Open it there.'
    this.d.openRentals()
    return null
  }

  // ---------- settings ----------

  settings(): Promise<FlowSettings> {
    return this.d.settings.view()
  }

  async setSettings(change: unknown): Promise<FlowSettings> {
    const s = await this.d.settings.change(change)
    this.d.onSettings?.(s)
    return s
  }

  async setRunsFolder(pick: unknown): Promise<string | null> {
    const t = obj(pick) && typeof pick.token === 'string' ? this.tokens.get(pick.token) : undefined
    if (!t || t.purpose !== 'runs') return 'Choose the folder again.'
    if (!sendPathOk('folder', t.path)) return `Workflows cannot be kept in ${t.path}. Choose another folder.`
    try {
      await this.d.settings.setRunsFolder(t.path)
      return null
    } catch (e) {
      return `The setting could not be saved: ${message(e)}`
    }
  }
}

/** The answer to each channel of FLOW_CHANNELS, for the Workflows window only. */
export type FlowHandler = (event: FlowEvent, ...args: unknown[]) => Promise<unknown>

/** What the handlers look at of an IPC event: who sent it, and from which frame. */
export interface FlowEvent {
  sender: unknown
  senderFrame?: unknown
}

/**
 * The IPC handlers. `isFlow` says whether a message comes from the Workflows window; any other sender (the launcher's
 * own window, a window opened later) is refused before anything is read.
 */
export function flowHandlers(s: FlowService, isFlow: (event: FlowEvent) => boolean): Map<string, FlowHandler> {
  const C = FLOW_CHANNELS
  const calls: [string, (...a: unknown[]) => Promise<unknown>][] = [
    [C.overview, () => s.overview()],
    [C.run, (id) => s.run(id)],
    [C.items, (id, step) => s.items(id, step)],
    [C.stepReport, (id, step) => s.stepReport(id, step)],
    [C.facts, () => s.facts()],
    [C.options, (app, kind) => s.options(app, kind)],
    [C.chooseFolder, (purpose) => s.chooseFolder(purpose)],
    [C.create, (draft) => s.create(draft)],
    [C.draftFrom, (id) => s.draftFrom(id)],
    [C.send, (id, request) => s.send(id, request)],
    [C.openFolder, (id, step) => s.openFolder(id, step)],
    [C.openInApp, (id, step) => s.openInApp(id, step)],
    [C.openRentals, () => s.openRentals()],
    [C.settings, () => s.settings()],
    [C.setSettings, (change) => s.setSettings(change)],
    [C.setRunsFolder, (pick) => s.setRunsFolder(pick)]
  ]
  return new Map(
    calls.map(([channel, call]) => [
      channel,
      async (event, ...args) => {
        if (!isFlow(event)) throw new Error('Only the Workflows window may ask this.')
        return call(...args)
      }
    ])
  )
}
