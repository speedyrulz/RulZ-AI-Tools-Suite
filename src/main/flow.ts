import { spawn } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { existsSync } from 'node:fs'
import { mkdir, readFile, rename, rm } from 'node:fs/promises'
import { basename, dirname, join, resolve } from 'node:path'
import { findApp } from '@shared/catalog'
import { approveRent, vastSteps, withoutCost } from '@shared/flow/approval'
import { jobOk, obj, type JobFile, type Obj } from '@shared/flow/contract'
import { exists, machineText, NO_ANSWER, openNote, perDayText } from '@shared/flow/rentals'
import { appsOf, nextStep, readRequest, readState, readWorkflow, requestName, shownStatus, type FlowRequest, type RunState, type Workflow } from '@shared/flow/run'
import { sendPathOk } from '@shared/sendTo'
import type { MoneyView, RowMachine } from '@shared/flow/window'
import type { CatalogApp, InstalledInfo } from '@shared/types'
import { approvalCopy, listed, realDisk } from '../runner/files'
import { jobOpen, readSpend, straysOf } from '../runner/ledger'
import { askRunner, pipeName, type RunnerInfo } from '../runner/lock'
import { listAll, stillListed, type Proc } from '../runner/processes'
import { machineOf, moneyOf, rentedOf } from './flowMoney'
import type { LeftRental } from './flowRentals'

// The launcher's side of the workflow runner (docs/workflow-runner.md): it makes run folders, writes requests, starts the
// runner, and says whether a workflow uses an app. The runner is a process of its own that outlives the launcher.

/** A started runner: its exit code, or null when it could not be started. */
export interface Started {
  exited: Promise<number | null>
}

export interface FlowOptions {
  userData: string
  /** The launcher's own program, and the runner's file beside its main file. */
  program: string
  runner: string
  installed(appId: string): InstalledInfo | null | undefined
  /** The app is being installed, updated or removed, or about to be. */
  isBusy(appId: string): boolean
  /** The launcher is cleaning up or restoring the app's settings: no workflow may start meanwhile. */
  isHeld?(appId: string): boolean
  /** This is the installed launcher on its normal profile: only then may a workflow use vast.ai. */
  rent?(): boolean
  /** Tests only. */
  findApp?(id: string): CatalogApp | undefined
  ask?(): Promise<RunnerInfo | 'unknown' | null>
  /** The running programs (tests only). */
  list?(marks: string[]): Promise<Proc[] | null>
  start?(args: string[]): Started
  now?(): number
}

/** So many of the newest runs are looked at for programs that may still run after a stop or close that was not certain. */
export const LEFTOVER_RUNS = 20

/** How long a runner may take to answer after its start. */
const START_MS = 15_000
/** So long after the runner answered the workflow still counts as one that is being started: it may just give its pipe back. */
export const SETTLE_MS = 2000

const HELD = 'Wait until the launcher has finished cleaning up, restoring settings or stopping the app, then try again.'

const otherRuns = (r: RunnerInfo): string => `Another workflow is running in ${r.folder}. Stop or close it first.`

const NO_RENT = 'Only the installed launcher may use vast.ai, so a step on a rented machine cannot be done here.'

/** The runner is only asked to end something: allowed whatever else is unsettled. */
const onlyEnds = (r: FlowRequest): boolean => r.request === 'stop' || r.request === 'close' || r.request === 'rental'

/** What the user can do about a workflow that no runner can work on any more. */
const wayOut = (folder: string): string => `End what is left of it on the Rentals page, then move the folder ${folder} somewhere else or delete it.`

const same = (a: string, b: string): boolean => resolve(a).toLowerCase() === resolve(b).toLowerCase()

/** The JSON value in a file; undefined when it is not there or cannot be read. */
async function readJson(file: string): Promise<unknown> {
  try {
    return JSON.parse(await readFile(file, 'utf8')) as unknown
  } catch {
    return undefined
  }
}

/** Starts the runner as a program that outlives this one. */
export function startDetached(program: string, args: string[], cwd: string): Started {
  // (the folder is not the launcher's own: that would keep it from being replaced)
  const child = spawn(program, args, { cwd, env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' }, detached: true, stdio: 'ignore', windowsHide: true })
  const exited = new Promise<number | null>((done) => {
    child.once('error', () => done(null))
    child.once('exit', (code) => done(code ?? 1))
  })
  child.unref()
  return { exited }
}

export class Flow {
  /** Workflows between the click and the answer of their runner. Set before anything is asked, so that no app changes meanwhile. */
  private readonly starting = new Set<{ name: string; apps: string[] }>()
  /** Apps whose job command runs outside a workflow now (`options`, for the Workflows window). */
  private readonly asking = new Set<{ appId: string }>()
  private held = false
  private chain: Promise<unknown> = Promise.resolve()
  private readonly pipe: string

  constructor(private readonly o: FlowOptions) {
    this.pipe = pipeName(o.userData)
  }

  private now(): number {
    return this.o.now?.() ?? Date.now()
  }

  private nameOf(appId: string): string {
    return (this.o.findApp ?? findApp)(appId)?.name ?? appId
  }

  /** The runner that is alive, whatever it works on; `unknown` when one is there that does not say which. */
  alive(): Promise<RunnerInfo | 'unknown' | null> {
    return this.o.ask ? this.o.ask() : askRunner(this.pipe)
  }

  /** One thing after the other: a second request sees what the first one did. */
  private inTurn<T>(act: () => Promise<T>): Promise<T> {
    const turn = this.chain.then(act)
    this.chain = turn.catch(() => undefined)
    return turn
  }

  // ---------- Run folders ----------

  /**
   * Makes the folder of a new workflow in `parent` and answers its path. Throws with a sentence when it cannot. `limit`: what
   * the user approved for all its rentals together, needed when a step is on vast.ai.
   */
  create(parent: string, workflow: { name: string; steps: unknown[] }, limit?: number): Promise<string> {
    return this.inTurn(() => this.createNow(parent, workflow, limit))
  }

  private async createNow(parent: string, workflow: { name: string; steps: unknown[] }, limit?: number): Promise<string> {
    const read = readWorkflow({ version: 1, name: workflow.name, steps: workflow.steps })
    if (!read) throw new Error('This workflow has a step that does not fit the others.')
    // (the limit is in the approval only, so that no copy of the workflow carries it along)
    const w = withoutCost(read)
    const rent = approveRent(w, limit)
    if (typeof rent === 'string') throw new Error(rent)
    if (rent && !this.o.rent?.()) throw new Error(NO_RENT)
    const folder = join(parent, w.name)
    if (!sendPathOk('folder', folder)) throw new Error(`A workflow cannot be kept in ${folder}. Choose another folder.`)
    // Read before anything is made: a list that cannot be read now must not leave a folder that blocks the name.
    const runs = await this.runs()
    await mkdir(parent, { recursive: true }).catch(() => {
      throw new Error(`The folder ${parent} cannot be made or reached. Check that its drive is there, or choose another folder in the settings of the Workflows window.`)
    })
    await mkdir(folder).catch((e: NodeJS.ErrnoException) => {
      throw new Error(e.code === 'EEXIST' ? `There is already a folder ${folder}. Choose another name.` : `The folder ${folder} cannot be made.`)
    })
    let listed = false
    const copy = approvalCopy(this.o.userData, folder)
    try {
      await mkdir(join(folder, 'requests'))
      const apps = Object.fromEntries(appsOf(w).map((id) => [id, this.version(id)]))
      const at = this.now()
      realDisk.writeJson(join(folder, 'approval.json'), { version: 1, at, apps, ...(rent ? { rent } : {}) })
      if (rent) {
        realDisk.mkdir(dirname(copy))
        realDisk.writeJson(copy, { version: 1, folder, at, rent })
      }
      this.writeRuns([...runs, folder])
      listed = true
      // Last: a folder without it is not a workflow.
      realDisk.writeJson(join(folder, 'workflow.json'), w)
    } catch {
      // Taken back, so the same name can be tried again. The folder is certainly this call's own: mkdir above, without
      // `recursive`, fails on one that was there.
      await rm(folder, { recursive: true, force: true, maxRetries: 3 }).catch(() => undefined)
      if (rent) await rm(copy, { force: true }).catch(() => undefined)
      if (listed) {
        try {
          this.writeRuns(runs)
        } catch {
          // A folder in the list that is not there is skipped.
        }
      }
      throw new Error(`The files of the workflow cannot be written to ${folder}. Check that its drive has free space and can be written to, then try again.`)
    }
    return folder
  }

  private version(appId: string): string | null {
    const info = this.o.installed(appId)
    return info?.versionLabel ?? info?.version ?? null
  }

  private get runsFile(): string {
    return join(this.o.userData, 'flow', 'runs.json')
  }

  /** The run folders this launcher made, the oldest first. */
  async runs(): Promise<string[]> {
    if (!existsSync(this.runsFile)) return []
    const unreadable = (): never => {
      throw new Error('The list of workflows cannot be read. Try again.')
    }
    const text = await readFile(this.runsFile, 'utf8').catch(unreadable)
    try {
      const x = JSON.parse(text) as unknown
      if (obj(x) && x.version === 1 && Array.isArray(x.folders)) return x.folders.filter((f): f is string => typeof f === 'string')
    } catch {
      // Damaged.
    }
    // It is kept beside the new one, and never written over.
    await rename(this.runsFile, `${this.runsFile}.damaged`).catch(unreadable)
    return []
  }

  private writeRuns(folders: string[]): void {
    realDisk.mkdir(join(this.o.userData, 'flow'))
    realDisk.writeJson(this.runsFile, { version: 1, folders })
  }

  private async load(folder: string): Promise<{ workflow: Workflow; state: RunState | null } | null> {
    const workflow = readWorkflow(await readJson(join(folder, 'workflow.json')))
    if (!workflow) return null
    const state = readState(await readJson(join(folder, 'state.json')), workflow)
    return { workflow, state: typeof state === 'string' ? null : state }
  }

  /** Another workflow that has to be settled first, and why; null when there is none. `rents`: this one may rent a machine. */
  private async unsettled(folder: string, rents: boolean): Promise<string | null> {
    for (const other of await this.runs()) {
      if (same(other, folder)) continue
      const run = await this.load(other)
      if (!run) {
        const no = rents ? this.brokenRental(other) : null
        if (no) return no
        continue
      }
      const { state, workflow } = run
      const rented = rentedOf(other, workflow, state, this.now())
      if (rents) {
        const open = rented?.notes.find(openNote)
        if (open) {
          const r = open.rental
          return exists(r)
            ? `The workflow ${workflow.name} still has the rented ${machineText(r)}, ${perDayText(r, open.price)}. End it first.`
            : `It is not known whether the workflow ${workflow.name} rented a machine with the label ${r.label}. Settle that first.`
        }
        // (one that was closed all the same: the user was told, and there is nothing left there to do)
        if (rented?.unread.length && state?.status !== 'closed') {
          return `It cannot be read whether the workflow ${workflow.name} still has a rented machine. ${state ? 'Close it first.' : wayOut(other)}`
        }
        if (rented?.lost && state?.status !== 'closed') return `It is not known which machines the workflow ${workflow.name} rented, because its files are lost or damaged. ${state ? 'Close it first.' : wayOut(other)}`
        if (state?.end || state?.asked) return `The workflow ${workflow.name} is still ending a rented machine. Try again after that.`
      }
      if (!state) continue
      const then = 'Resume, stop or close it first.'
      if (shownStatus(state, false) === 'interrupted') return `The workflow ${workflow.name} was interrupted. ${then}`
      if (state.status === 'failed' || state.status === 'stopped') {
        const out = state.steps[state.step].out
        const file = out && join(other, out, 'job.json')
        const job = file ? await readJson(file) : undefined
        const by = workflow.steps.find((x) => x.id === state.step)
        const open = file && existsSync(file) && jobOpen(jobOk(job, by) ? (job as JobFile) : 'damaged', by, rented?.notes ?? [])
        if (state.command || open) return `The workflow ${workflow.name} may still have something running. ${then}`
      }
    }
    return null
  }

  /** Why nothing may be rented beside a workflow whose workflow.json cannot be read; null when nothing says that it rented. */
  private brokenRental(folder: string): string | null {
    const { notes, file } = readSpend(folder)
    const name = basename(folder)
    const open = notes.find(openNote)
    if (open) {
      const r = open.rental
      const what = exists(r) ? `it still has the rented ${machineText(r)}, ${perDayText(r, open.price)}` : `it is not known whether it rented a machine with the label ${r.label}`
      return `The files of the workflow ${name} are damaged, and ${what}. ${wayOut(folder)}`
    }
    if (file === 'whole' || (file === 'none' && listed(join(folder, 'ends'))?.length === 0)) return null
    return `The files of the workflow ${name} are damaged, and it cannot be read whether it still has a rented machine. ${wayOut(folder)}`
  }

  // ---------- Requests ----------

  /** No runner is started from now on (the launcher is about to replace itself), or again. */
  hold(on: boolean): void {
    this.held = on
  }

  /** Hands a request to the runner of a folder, and starts one if none is alive. Null when it was taken, else why not. */
  send(folder: string, request: FlowRequest): Promise<string | null> {
    return this.inTurn(() => this.sendNow(folder, request))
  }

  private async sendNow(folder: string, request: FlowRequest): Promise<string | null> {
    if (!readRequest(request)) return 'This request does not fit a workflow.'
    const run = await this.load(folder)
    if (!run) return 'There is no workflow in this folder.'
    const apps = appsOf(run.workflow)
    const rents = vastSteps(run.workflow).length > 0
    if (rents && !this.o.rent?.() && request.request !== 'pause') return NO_RENT
    // First the mark, then the question, as an app's update does it the other way round: one of the two sees the other.
    const mark = { name: run.workflow.name, apps }
    this.starting.add(mark)
    let settle = 0
    let file: string | null = null
    try {
      if (this.held) return 'The launcher is being updated. Try again after that.'
      const changing = apps.filter((id) => this.o.isBusy(id))
      if (changing.length) return `Wait until ${changing.map((id) => this.nameOf(id)).join(' and ')} is installed, updated or removed, then try again.`
      const before = await this.alive()
      if (before === 'unknown') return 'A workflow is running that does not answer. Try again in a moment.'
      // (marked first, then asked: a Clean up, restore or Stop that begins after this sees the mark in blocks(). A stop or
      // close goes ahead only when this folder's runner is alive: a runner started for it may start the app's command.)
      const ends = (request.request === 'stop' || request.request === 'close') && before !== null && same(before.folder, folder)
      if (!ends && apps.some((id) => this.o.isHeld?.(id))) return HELD
      if (before && !same(before.folder, folder)) return otherRuns(before)
      // (one that only ends machines is no permission to go on: it would do that, and rent, right after them)
      if (!before || before.endsOnly) {
        // (an interrupted one can always be stopped or closed, also when there are two of them)
        const other = onlyEnds(request) ? null : await this.unsettled(folder, rents)
        if (other) return other
      }
      realDisk.mkdir(join(folder, 'requests'))
      file = join(folder, 'requests', requestName(this.now(), randomBytes(4).toString('hex')))
      realDisk.writeJson(file, request)
      // Asked after the request is there: a runner that ends now looks for requests once more when its pipe is free.
      const problem = await this.handOver(folder, file, apps, rents ? ['--rent'] : [])
      if (problem) this.withdraw(file)
      else settle = SETTLE_MS
      return problem
    } catch (e) {
      if (file) this.withdraw(file)
      return `The workflow could not be reached: ${e instanceof Error ? e.message : String(e)}`
    } finally {
      if (settle) setTimeout(() => this.starting.delete(mark), settle).unref()
      else this.starting.delete(mark)
    }
  }

  /** Takes a request back that nobody took, so that no later runner carries it out. */
  private withdraw(file: string): void {
    try {
      realDisk.remove(file)
    } catch {
      // It was tried several times.
    }
  }

  /** Sees to it that a runner works on this folder and finds the request. Null when one does, else why not. */
  private async handOver(folder: string, file: string | null, apps: string[], more: string[]): Promise<string | null> {
    const waits = (): boolean => file !== null && existsSync(file)
    let code: number | null | undefined
    let started = false
    for (const from = Date.now(); Date.now() - from < START_MS; ) {
      const runner = await this.alive()
      if (runner && runner !== 'unknown') return same(runner.folder, folder) ? null : otherRuns(runner)
      // Ended already: there was little to do.
      if (code === 0) return null
      if (code === 3) return 'The files of this workflow are damaged, or from a newer version of the launcher.'
      // (it did not get the pipe: the one that had it may have been at work here, and have taken the request)
      if (code === 4) return waits() ? 'Another workflow is still running.' : null
      if (code !== undefined) return 'The workflow could not be started. The file runner.log in its folder may say why.'
      if (!runner && !started) {
        started = true
        await this.writeApps(apps)
        void this.start(['--data', this.o.userData, '--folder', folder, ...more]).exited.then((c) => (code = c))
      }
      await new Promise((r) => setTimeout(r, 50))
    }
    return waits() ? 'The workflow did not start in time. Try again.' : null
  }

  // ---------- Rented machines ----------

  /** What a workflow with steps on vast.ai costs and has; null for any other. */
  async money(folder: string, workflow: Workflow, state: RunState | null, alive: boolean): Promise<MoneyView | null> {
    if (!vastSteps(workflow).length) return null
    const [approval, copy] = await Promise.all([readJson(join(folder, 'approval.json')), readJson(approvalCopy(this.o.userData, folder))])
    return moneyOf(folder, workflow, state, approval, copy, alive, this.now())
  }

  /** What of its rented machines is left for the user, for the list of runs. */
  machine(folder: string, workflow: Workflow, state: RunState | null, alive: boolean): RowMachine | undefined {
    return machineOf(folder, workflow, state, alive, this.now())
  }

  /** Why this launcher may not rent a machine; null when it may. */
  noRent(): string | null {
    return this.o.rent?.() ? null : NO_RENT
  }

  /** The workflows that have a rented machine to be ended while no runner works on them. */
  async leftRentals(): Promise<LeftRental[]> {
    const runner = await this.alive()
    if (runner === 'unknown') return []
    const left: LeftRental[] = []
    for (const folder of await this.runs()) {
      if (runner && same(runner.folder, folder)) continue
      const run = await this.load(folder)
      if (!run) {
        // (its workflow.json is damaged, so no runner can work on it: the user can only be told)
        if (this.brokenRental(folder)) left.push({ folder, name: basename(folder), notes: readSpend(folder).notes, state: 'broken', toEnd: false, offline: false, mark: '' })
        continue
      }
      const rented = rentedOf(folder, run.workflow, run.state, this.now())
      if (!rented) continue
      const { state } = run
      const begun = state !== null && !state.after && shownStatus(state, false) === 'interrupted'
      const { notes, unread, lost } = rented
      const what = { folder, name: run.workflow.name, notes, offline: state?.look?.why === NO_ANSWER, mark: state?.handled.at(-1) ?? '' }
      if (notes.some(openNote) || state?.end || state?.asked) {
        // (of an interrupted one the machine that its own step works on stays: only what nobody works on is ended)
        const toEnd = !begun || !!state.end || straysOf(folder, state, notes, nextStep(run.workflow, state), false).length > 0
        left.push({ ...what, state: begun ? 'interrupted' : 'left', toEnd })
      } else if ((unread.length || lost) && state?.status !== 'closed') left.push({ ...what, state: begun ? 'interrupted' : 'broken', toEnd: false })
    }
    return left
  }

  /** Starts a runner that only ends the rented machines of a workflow and never rents. Null when it was started, else why not. */
  tend(folder: string): Promise<string | null> {
    return this.inTurn(async () => {
      if (!this.o.rent?.()) return NO_RENT
      const run = await this.load(folder)
      if (!run) return 'There is no workflow in this folder.'
      const apps = appsOf(run.workflow)
      const mark = { name: run.workflow.name, apps }
      this.starting.add(mark)
      try {
        if (this.held) return 'The launcher is being updated.'
        if (apps.some((id) => this.o.isBusy(id) || this.o.isHeld?.(id))) return HELD
        const before = await this.alive()
        if (before) return before === 'unknown' ? 'A workflow is running that does not answer.' : otherRuns(before)
        return await this.handOver(folder, null, apps, ['--rent', '--ends-only'])
      } catch (e) {
        return e instanceof Error ? e.message : String(e)
      } finally {
        this.starting.delete(mark)
      }
    })
  }

  /** Waits until no runner works on the folder. */
  async idle(folder: string, everyMs = 2000): Promise<void> {
    for (;;) {
      const runner = await this.alive()
      if (!runner || (runner !== 'unknown' && !same(runner.folder, folder))) return
      await new Promise((r) => setTimeout(r, everyMs).unref())
    }
  }

  private start(args: string[]): Started {
    if (this.o.start) return this.o.start(args)
    return startDetached(this.o.program, [this.o.runner, ...args], this.o.userData)
  }

  /** Tells the runner how each app's job command is started. Never in the run folder, which may come from elsewhere. */
  private async writeApps(ids: string[]): Promise<void> {
    const apps: Record<string, unknown> = {}
    for (const id of ids) apps[id] = { name: this.nameOf(id), ...(await this.jobApp(id)) }
    realDisk.mkdir(join(this.o.userData, 'flow'))
    realDisk.writeJson(join(this.o.userData, 'flow', 'apps.json'), { version: 1, apps })
  }

  /** How an app's job command is started (`dir`, `program`, `args`, `kinds`, `version`), or `{ problem }` with a sentence. */
  async jobApp(id: string): Promise<Obj> {
    const app = (this.o.findApp ?? findApp)(id)
    const name = app?.name ?? id
    const { jobs } = app ?? {}
    if (!jobs) return { problem: `${name} cannot do a step of a workflow yet.` }
    const info = this.o.installed(id)
    if (!info) return { problem: `Install ${name} first.` }
    if (info.needsSetup) return { problem: `The setup of ${name} did not finish. Repair it first.` }
    const x = await readJson(join(info.dir, jobs.file))
    if (!obj(x) || typeof x.version !== 'number' || !Array.isArray(x.kinds)) return { problem: `Update ${name} first.` }
    if (x.version > 1) return { problem: 'Update RulZ AI Tools Suite first.' }
    const { kinds } = x
    return {
      dir: info.dir,
      program: join(info.dir, jobs.python),
      args: ['-m', jobs.module],
      // (no step has this kind: the runner itself starts it, and rents nothing with an app that has it not)
      kinds: [...jobs.kinds, 'rental-end'].filter((k) => kinds.includes(k)),
      version: this.version(id)
    }
  }

  // ---------- What a running workflow keeps from happening ----------

  /** The name of the running workflow that uses the app (any app without an id), empty when not known; null when none does. */
  private async workflowUsing(appId?: string): Promise<string | null> {
    for (const s of this.starting) if (appId === undefined || s.apps.includes(appId)) return s.name
    const runner = await this.alive()
    if (!runner) return null
    // (one that does not say what it uses may use this app)
    if (runner === 'unknown') return ''
    if (appId !== undefined && !runner.apps.includes(appId)) return null
    const w = readWorkflow(await readJson(join(runner.folder, 'workflow.json')))
    return w?.name ?? ''
  }

  /** Why an app cannot be changed now (a workflow uses it), or null. Asked while the app is marked as being changed. */
  async blocks(appId: string): Promise<string | null> {
    const app = this.nameOf(appId)
    for (const m of this.asking) if (m.appId === appId) return `The Workflows window is asking ${app} for its saved choices. Try again in a moment.`
    const name = await this.workflowUsing(appId)
    if (name !== null) return `${name ? `The workflow ${name}` : 'A workflow'} is running and uses ${app}. Stop it or wait until it is finished, then try again.`
    const left = await this.leftOver(appId)
    if (!left) return null
    if (left.programs === null) {
      return `Programs of the workflow ${left.name} may still be running and use ${app}, and the running programs cannot be listed. Try again in a moment.`
    }
    return `Programs of the workflow ${left.name} may still be running and use ${app} (${left.programs.join('; ')}). Wait until they have ended, or end them, then try again.`
  }

  /**
   * A workflow (among the newest runs) whose step of this app could not be stopped or closed for certain, while a program it
   * named may still run: its name and those programs, or null programs when the running programs cannot be listed.
   */
  private async leftOver(appId: string): Promise<{ name: string; programs: string[] | null } | null> {
    let folders: string[]
    try {
      folders = await this.runs()
    } catch {
      return null
    }
    const found: { name: string; programs: { pid: number; program: string; startedAt: number | null }[] }[] = []
    for (const f of folders.slice(-LEFTOVER_RUNS)) {
      const run = await this.load(f)
      if (!run?.state) continue
      for (const step of run.workflow.steps) {
        const u = step.type === 'job' && step.app === appId ? run.state.steps[step.id]?.unsure : undefined
        if (u?.programs.length) found.push({ name: run.workflow.name, programs: u.programs })
      }
    }
    if (!found.length) return null
    const all = await (this.o.list ?? listAll)([]).catch(() => null)
    if (!all) return { name: found[0].name, programs: null }
    for (const f of found) {
      const alive = f.programs.filter((p) => stillListed(all, p))
      if (alive.length) return { name: f.name, programs: alive.map((p) => `${p.program || 'a program'}, process ${p.pid}`) }
    }
    return null
  }

  /**
   * Runs work that uses an app outside a workflow (its `options`, for the Workflows window), marked first so that nothing
   * changes, cleans up, restores or stops the app meanwhile. A sentence when that is under way already.
   */
  async withApp<T>(appId: string, work: () => Promise<T>): Promise<{ ok: T } | { error: string }> {
    const mark = { appId }
    this.asking.add(mark)
    try {
      if (this.held) return { error: 'The launcher is being updated. Try again after that.' }
      if (this.o.isBusy(appId)) return { error: `Wait until ${this.nameOf(appId)} is installed, updated or removed, then try again.` }
      if (this.o.isHeld?.(appId)) return { error: HELD }
      return { ok: await work() }
    } finally {
      this.asking.delete(mark)
    }
  }

  /** The name of the workflow that runs now, for the launcher's own update; empty when it is not known, null when none does. */
  running(): Promise<string | null> {
    return this.workflowUsing()
  }
}
