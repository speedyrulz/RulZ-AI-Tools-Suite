// "Compare models": how much model B differs from model A, layer by layer. One comparison at a time, computed on the CPU by
// diff_models.py on Windows (ComfyUI's Python, its own process inside a job object); a running ComfyUI server is not used
// or touched. Read only: the models are never changed.
//
// Files: the two scripts (diff_models.py and extract_lora.py, which it imports) and a job file are written into a private
// folder `<baseDir>\lora-merge\<jobId>\`. The service only ever deletes its own named files in that folder, then the
// empty folder. The result is kept in the app's data folder (store.ts) under the identity of the two files.
import { EventEmitter } from 'node:events'
import { mkdir, stat, unlink, writeFile } from 'node:fs/promises'
import { win32 } from 'node:path'
import {
  DIFF_FORMAT,
  type DiffIdentity,
  type DiffInspectRequest,
  type DiffInspection,
  type DiffJob,
  type DiffLayer,
  type DiffRecipe,
  type DiffResult,
  type DiffSummary
} from '@shared/diffmap'
import type { MergeSourceKind } from '@shared/merge'
import type { OwnServerSettings } from '@shared/types'
import { resolveStagingDir } from '../loras/files'
import { describeModelFile } from '../merge/inspect'
import { resolveModelsDir, sourcePath } from '../merge/modelFiles'
import { readSafetensorsHeader, type SafetensorsHeader } from '../models/safetensors'
import { ranOutOfMemory, runChild, stopChild, type ChildContext, type ChildSpec, type Proc } from '../proc/childRun'
import { Leftovers, withNote } from '../win/leftovers'
import { rmdirWithRetry } from '../win/retry'
import { freeMemoryBytes } from '../win/system'
import type { ExtractSource } from '../extract/check'
import extractPython from '../extract/extract_lora.py?raw'
import { checkDiff } from './check'
import diffPython from './diff_models.py?raw'
import { buildDiffSpec, parseDiffLine } from './scripts'
import { identityKey, type DiffStore } from './store'

const GIB = 1024 ** 3

export interface FileStat {
  size: number
  mtimeMs: number
}

/** The part of DiffStore the service uses. */
export type DiffResults = Pick<DiffStore, 'read' | 'write'>

export interface DiffServiceDeps {
  settings: () => OwnServerSettings
  appVersion: string
  /** The folder with winhost.py and ctrlc.py (engine/win), which start and stop the script. */
  helpersDir: string
  results: DiffResults
  /** True while an extract runs: a comparison does not start then. */
  otherRunning?: () => boolean
  /** True while a merge of fine-tunes runs. */
  combineRunning?: () => boolean
  /** How long each step of stopping the process waits before the next one: Ctrl+C, closing its job, taskkill (default 5 s). */
  killMs?: number
  /** How long app quit waits for a comparison that is being stopped (default 60 s). */
  disposeWaitMs?: number
  /** Minimum milliseconds between progress events (default 200). */
  progressMs?: number
  /** Test hooks. */
  readHeader?: (path: string) => Promise<SafetensorsHeader>
  statFile?: (path: string) => Promise<FileStat>
  newId?: () => string
  now?: () => number
  /** Makes the folder for the job files (default: <baseDir>\\lora-merge). */
  stagingDir?: (baseDir: string) => Promise<string>
  /** Free memory in bytes. */
  freeMemory?: () => number | null
  /** Starts the program (default: through the process host). */
  start?: ChildContext['start']
  writeText?: (path: string, text: string) => Promise<void>
  unlinkFile?: (path: string) => Promise<void>
  removeDir?: (path: string) => Promise<void>
  makeDir?: (path: string) => Promise<void>
  /** Where notes about leftover files go (default: the console). */
  log?: (text: string) => void
}

interface Active {
  job: DiffJob
  s: OwnServerSettings
  modelsAbs: string
  jobDir: string
  proc: Proc | null
  cancelled: boolean
  /** Settles when the run has cleaned up. */
  finished: Promise<void>
}

interface Prepared {
  inspection: Omit<DiffInspection, 'stored' | 'storedProblem' | 'key'>
  modelsAbs: string
  /** null when a file was not read. */
  identity: DiffIdentity | null
}

/** The process did not answer the stop signals (or was never named), so it is not known whether it ended. */
class StopUnconfirmedError extends Error {
  constructor() {
    super('The comparison was cancelled, but Windows did not confirm that its process ended. It may go on using the processor and memory for a while.')
  }
}

const sameStat = (x: FileStat, y: FileStat): boolean => x.size === y.size && x.mtimeMs === y.mtimeMs

export class DiffService extends EventEmitter {
  private last: DiffJob | null = null
  private active: Active | null = null
  private busy = false
  /** Set when the app quits: a start still on its way does not begin a comparison. */
  private disposed = false

  constructor(private readonly d: DiffServiceDeps) {
    super()
  }

  private now(): number {
    return (this.d.now ?? Date.now)()
  }

  /** A comparison is starting or running. */
  get isBusy(): boolean {
    return this.busy
  }

  /** The running comparison, or the last one that ended in this session; null when there was none. */
  state(): DiffJob | null {
    return this.last ? { ...this.last } : null
  }

  private ctx(): ChildContext {
    return { helpersDir: this.d.helpersDir, killMs: this.d.killMs ?? 5000, start: this.d.start }
  }

  private checkKind(kind: unknown): MergeSourceKind {
    if (kind !== 'checkpoint' && kind !== 'diffusion') throw new Error('Choose checkpoints or diffusion models.')
    return kind
  }

  private async prepare(req: DiffInspectRequest, s: OwnServerSettings): Promise<Prepared> {
    const kind = this.checkKind(req?.kind)
    const modelsAbs = await resolveModelsDir(s)
    const read = async (name: unknown): Promise<{ source: ExtractSource; stat: FileStat | null } | null> => {
      if (typeof name !== 'string' || !name.trim()) return null
      try {
        const path = sourcePath(modelsAbs, kind, name)
        const header = await (this.d.readHeader ?? readSafetensorsHeader)(path)
        const st = await (this.d.statFile ?? defaultStat)(path)
        return { source: { info: describeModelFile(name, header), header }, stat: st }
      } catch (e) {
        return { source: { info: describeModelFile(name, null, (e as Error).message), header: null }, stat: null }
      }
    }
    const [a, b] = await Promise.all([read(req.a), read(req.b)])
    const mem = (this.d.freeMemory ?? freeMemoryBytes)()
    const ramFreeBytes = typeof mem === 'number' && Number.isFinite(mem) && mem > 0 ? mem : null
    const check = checkDiff({ kind, a: a?.source ?? null, b: b?.source ?? null, ramFreeBytes })
    let identity: DiffIdentity | null = null
    if (a?.source.header && a.stat && b?.source.header && b.stat) {
      const f = (n: string, r: NonNullable<typeof a>): DiffIdentity['a'] => ({
        name: n,
        size: (r.stat as FileStat).size,
        mtimeMs: (r.stat as FileStat).mtimeMs,
        headerSha256: (r.source.header as SafetensorsHeader).headerSha256
      })
      identity = { format: DIFF_FORMAT, appVersion: this.d.appVersion, kind, a: f(req.a, a), b: f(req.b, b) }
    }
    return { inspection: { check }, modelsAbs, identity }
  }

  /** The check of the two files, and the kept result when it still fits them as they are now. */
  async inspect(req: DiffInspectRequest): Promise<DiffInspection> {
    const { inspection, identity } = await this.prepare(req, this.d.settings())
    let stored: DiffInspection['stored'] = null
    let storedProblem: string | null = null
    if (identity) {
      try {
        stored = await this.d.results.read(identity)
      } catch (e) {
        storedProblem = (e as Error).message
      }
    }
    return { ...inspection, key: identity ? identityKey(identity) : null, stored, storedProblem }
  }

  async start(raw: DiffRecipe): Promise<DiffJob> {
    if (this.disposed) throw new Error('The app is closing.')
    if (this.busy) throw new Error('A comparison is already running.')
    if (this.d.otherRunning?.()) throw new Error('An extract is running. Wait for it or cancel it.')
    if (this.d.combineRunning?.()) throw new Error('A merge of fine-tunes is running. Wait for it or cancel it.')
    this.busy = true
    try {
      const s = this.d.settings()
      const { inspection, modelsAbs, identity } = await this.prepare(raw, s)
      if (inspection.check.problems.length) throw new Error(inspection.check.problems.join(' '))
      if (!identity) throw new Error('The files could not be read.')
      const recipe: DiffRecipe = { kind: raw.kind, a: raw.a, b: raw.b }
      const staging = await (this.d.stagingDir ?? resolveStagingDir)(s.baseDir)
      if (this.disposed) throw new Error('The app is closing.')
      const id = (this.d.newId ?? (() => `diff-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`))()
      const job: DiffJob = { id, recipe, status: 'running', createdAt: this.now(), finishedAt: null, progress: null, error: null, result: null, note: null, key: identityKey(identity) }
      const a: Active = { job, s, modelsAbs, jobDir: win32.join(staging, id), proc: null, cancelled: false, finished: Promise.resolve() }
      this.active = a
      this.last = job
      this.emitJob(job)
      const need = inspection.check.ramNeededBytes ?? 8 * GIB
      const memCapBytes = Math.max(need, Math.min(Math.max(need * 1.5, need + 4 * GIB), inspection.check.ramFreeBytes ?? Infinity))
      a.finished = this.run(a, memCapBytes, identity).finally(() => {
        if (this.active === a) this.active = null
        this.busy = false
      })
      return { ...job }
    } catch (e) {
      // Not started: the busy flag is only kept while a job runs (released by run()).
      if (!this.active) this.busy = false
      throw e
    }
  }

  private emitJob(job: DiffJob): void {
    this.emit('job', { ...job })
  }

  private end(job: DiffJob, status: 'done' | 'error' | 'cancelled', error: string | null): void {
    job.status = status
    job.error = error
    job.progress = null
    job.finishedAt = this.now()
    this.emitJob(job)
  }

  private async run(a: Active, memCapBytes: number, identity: DiffIdentity): Promise<void> {
    const { job, s, jobDir } = a
    const { recipe } = job
    const write = this.d.writeText ?? ((p: string, t: string) => writeFile(p, t, 'utf8'))
    const files = [win32.join(jobDir, 'diff_models.py'), win32.join(jobDir, 'extract_lora.py'), win32.join(jobDir, 'job.json')]
    // Only a folder this job made itself is ever written to or cleaned.
    let ownsDir = false
    // Only a file or folder that is already gone is silent; anything else that stays is logged and named in the job's message.
    const left = new Leftovers(this.d.log)
    /** Removes the job's files and folder; returns one sentence naming what could not go, or null. */
    const clean = async (): Promise<string | null> => {
      if (!ownsDir) return null
      for (const p of files) await left.attempt(p, () => (this.d.unlinkFile ?? unlink)(p))
      // A file that stays keeps its folder from going: the file is named, not the folder as well.
      if (!left.any) await left.attempt(jobDir, () => (this.d.removeDir ?? ((p: string) => rmdirWithRetry(p)))(jobDir))
      return left.sentence()
    }
    try {
      await (this.d.makeDir ?? (async (p: string) => void (await mkdir(p))))(jobDir)
      ownsDir = true
      const jobFile = { kind: recipe.kind, a: sourcePath(a.modelsAbs, recipe.kind, recipe.a), b: sourcePath(a.modelsAbs, recipe.kind, recipe.b) }
      // A Windows checkout bundles the scripts with CRLF; they are written with LF as the repository has them.
      await write(files[0], diffPython.replace(/\r\n/g, '\n'))
      await write(files[1], extractPython.replace(/\r\n/g, '\n'))
      await write(files[2], `${JSON.stringify(jobFile, null, 2)}\n`)

      const result = a.cancelled ? null : await this.compute(a, buildDiffSpec(s, { jobDir, scriptPath: files[0], jobPath: files[2], memCapBytes }))
      if (a.cancelled || !result) {
        this.end(job, 'cancelled', await clean())
        return
      }
      // The files must still be the ones that were compared.
      const after = await Promise.all([recipe.a, recipe.b].map((n) => (this.d.statFile ?? defaultStat)(sourcePath(a.modelsAbs, recipe.kind, n))))
      // A cancel that came during the stats ends the job as cancelled and stores nothing. From the write on, it is done.
      if (a.cancelled) {
        this.end(job, 'cancelled', await clean())
        return
      }
      if (!sameStat(after[0], identity.a) || !sameStat(after[1], identity.b)) {
        throw new Error('A model file changed while it was being compared, so the result was not kept. Run the comparison again.')
      }
      job.result = result
      try {
        await this.d.results.write(identity, result, this.now())
      } catch (e) {
        job.note = `The result could not be kept for later: ${(e as Error).message}`
      }
      const note = await clean()
      // A result that is kept and shown is never an error: a file that could not be removed is said in the job's note.
      if (note) job.note = withNote(job.note ?? '', note).trim()
      this.end(job, 'done', null)
    } catch (e) {
      if (e instanceof StopUnconfirmedError) {
        // The process may still be running and holding these files: nothing is deleted.
        this.end(job, 'error', withNote(e.message, ownsDir ? `The job files were kept in ${jobDir} because the process may still be running. Delete that folder by hand once it has ended.` : null))
        return
      }
      const note = await clean()
      if (a.cancelled) this.end(job, 'cancelled', note)
      else this.end(job, 'error', withNote((e as Error).message || 'The comparison failed.', note))
    }
  }

  /** Runs the Python process to its end. Resolves with its result, or null when it was cancelled. */
  private async compute(a: Active, spec: ChildSpec): Promise<DiffResult | null> {
    const { job } = a
    let error: string | null = null
    let summary: DiffSummary | null | undefined
    let badLine = false
    const layers: DiffLayer[] = []
    let lastEmit = 0
    const onOut = (line: string): void => {
      const l = parseDiffLine(line)
      if (l?.type === 'error') error = l.message
      else if (l?.type === 'result') summary = l.summary
      else if (l?.type === 'layer') {
        if (l.layer) layers.push(l.layer)
        else badLine = true
      } else if (l?.type === 'progress' && !a.cancelled) {
        job.progress = { done: l.done, total: l.total }
        const t = this.now()
        if (l.done === 0 || l.done >= l.total || t - lastEmit >= (this.d.progressMs ?? 200)) {
          lastEmit = t
          this.emitJob(job)
        }
      }
    }
    const { code, lost, lastErrLine } = await runChild(a, this.ctx(), spec, onOut)
    if (lost) throw new StopUnconfirmedError()
    if (a.cancelled) return null
    if (error) throw new Error(error)
    if (code === 0 && summary && !badLine && summary.layers === layers.length) return { summary, layers }
    // The memory limit of the job (or Windows itself) ended it: an exit code of the system, or Python's own last words.
    if (ranOutOfMemory(code, lastErrLine)) throw new Error('The comparison was stopped because it ran out of memory. Close other programs.')
    if (code === 0) throw new Error('The comparison ended without a complete result.')
    throw new Error(`The comparison stopped unexpectedly${code === null ? '' : ` (code ${code})`}${lastErrLine ? `: ${lastErrLine.slice(0, 300)}` : '.'}`)
  }

  async cancel(id: string): Promise<DiffJob> {
    const a = this.active
    if (!a || a.job.id !== id) {
      if (this.last?.id === id) return { ...this.last }
      throw new Error('That comparison is not known.')
    }
    a.cancelled = true
    void stopChild(a, this.ctx())
    await a.finished
    return { ...a.job }
  }

  /** For app quit: no new comparison starts; a running one is cancelled and its files removed. Never holds the quit for
   *  longer than disposeWaitMs. */
  async dispose(): Promise<void> {
    this.disposed = true
    const a = this.active
    if (!a) return
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([
      this.cancel(a.job.id).then(
        () => undefined,
        () => a.finished
      ),
      new Promise<void>((r) => {
        timer = setTimeout(r, this.d.disposeWaitMs ?? 60_000)
        timer.unref?.()
      })
    ])
    clearTimeout(timer)
  }
}

async function defaultStat(path: string): Promise<FileStat> {
  const st = await stat(path)
  return { size: st.size, mtimeMs: st.mtimeMs }
}
