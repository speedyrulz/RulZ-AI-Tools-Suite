// "Compare models": how much model B differs from model A, layer by layer. One comparison at a time, computed on the CPU by
// diff_models.py in WSL (ComfyUI's Python, its own process); a running ComfyUI server is not used or touched. Read only:
// the models are never changed.
//
// Files: the two scripts (diff_models.py and extract_lora.py, which it imports) and a job file are written into a private
// folder `<baseDir>/lora-merge/<jobId>/` inside WSL. The service only ever deletes its own named files in that folder,
// then the empty folder. The result is kept in the app's data folder (store.ts) under the identity of the two files.
import { EventEmitter } from 'node:events'
import { mkdir, rmdir, stat, unlink, writeFile } from 'node:fs/promises'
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
import { freeMemoryBytes, resolveModelsDir, sourcePath, toUncPath } from '../merge/wslFiles'
import { readSafetensorsHeader, type SafetensorsHeader } from '../models/safetensors'
import { runChild, stopChild, type ChildContext, type Proc } from '../proc/childRun'
import type { WslRunner } from '../server/wsl'
import type { ExtractSource } from '../extract/check'
import extractPython from '../extract/extract_lora.py?raw'
import { checkDiff } from './check'
import diffPython from './diff_models.py?raw'
import { buildDiffScript, parseDiffLine } from './scripts'
import { identityKey, type DiffStore } from './store'

const GIB = 1024 ** 3

export interface FileStat {
  size: number
  mtimeMs: number
}

/** The part of DiffStore the service uses. */
export type DiffResults = Pick<DiffStore, 'read' | 'write'>

export interface DiffServiceDeps {
  wsl: WslRunner
  settings: () => OwnServerSettings
  appVersion: string
  results: DiffResults
  /** True while an extract runs: a comparison does not start then. */
  otherRunning?: () => boolean
  /** True while a merge of fine-tunes runs. */
  combineRunning?: () => boolean
  /** How long after SIGINT a still running process is killed (default 5 s). */
  killMs?: number
  /** How long app quit waits for a comparison that is being stopped (default 60 s). */
  disposeWaitMs?: number
  /** Minimum milliseconds between progress events (default 200). */
  progressMs?: number
  /** Test hooks. */
  readHeader?: (uncPath: string) => Promise<SafetensorsHeader>
  statFile?: (uncPath: string) => Promise<FileStat>
  newId?: () => string
  now?: () => number
  toUnc?: (distro: string, absWslPath: string) => string
  writeText?: (uncPath: string, text: string) => Promise<void>
  unlinkFile?: (uncPath: string) => Promise<void>
  removeDir?: (uncPath: string) => Promise<void>
  makeDir?: (uncPath: string) => Promise<void>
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
    super('The comparison was cancelled, but WSL did not confirm that its process ended. It may go on using the processor and memory for a while.')
  }
}

const quietly = async (fn: () => Promise<void>): Promise<void> => {
  try {
    await fn()
  } catch {
    // Already gone: nothing else to do for a file of this job.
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

  private unc(distro: string, p: string): string {
    return (this.d.toUnc ?? toUncPath)(distro, p)
  }

  /** A comparison is starting or running. */
  get isBusy(): boolean {
    return this.busy
  }

  /** The running comparison, or the last one that ended in this session; null when there was none. */
  state(): DiffJob | null {
    return this.last ? { ...this.last } : null
  }

  private ctx(a: Active): ChildContext {
    return { wsl: this.d.wsl, distro: a.s.distro, killMs: this.d.killMs ?? 5000 }
  }

  private checkKind(kind: unknown): MergeSourceKind {
    if (kind !== 'checkpoint' && kind !== 'diffusion') throw new Error('Choose checkpoints or diffusion models.')
    return kind
  }

  private async prepare(req: DiffInspectRequest, s: OwnServerSettings): Promise<Prepared> {
    const kind = this.checkKind(req?.kind)
    const modelsAbs = await resolveModelsDir(this.d.wsl, s.distro, s)
    const read = async (name: unknown): Promise<{ source: ExtractSource; stat: FileStat | null } | null> => {
      if (typeof name !== 'string' || !name.trim()) return null
      try {
        const unc = this.unc(s.distro, sourcePath(modelsAbs, kind, name))
        const header = await (this.d.readHeader ?? readSafetensorsHeader)(unc)
        const st = await (this.d.statFile ?? defaultStat)(unc)
        return { source: { info: describeModelFile(name, header), header }, stat: st }
      } catch (e) {
        return { source: { info: describeModelFile(name, null, (e as Error).message), header: null }, stat: null }
      }
    }
    const [a, b, ramFreeBytes] = await Promise.all([read(req.a), read(req.b), freeMemoryBytes(this.d.wsl, s.distro)])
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
      const staging = await resolveStagingDir(this.d.wsl, s.distro, s.baseDir)
      if (this.disposed) throw new Error('The app is closing.')
      const id = (this.d.newId ?? (() => `diff-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`))()
      const job: DiffJob = { id, recipe, status: 'running', createdAt: this.now(), finishedAt: null, progress: null, error: null, result: null, note: null, key: identityKey(identity) }
      const a: Active = { job, s, modelsAbs, jobDir: `${staging}/${id}`, proc: null, cancelled: false, finished: Promise.resolve() }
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
    const files = [`${jobDir}/diff_models.py`, `${jobDir}/extract_lora.py`, `${jobDir}/job.json`]
    // Only a folder this job made itself is ever written to or cleaned.
    let ownsDir = false
    const clean = async (): Promise<void> => {
      if (!ownsDir) return
      for (const p of files) await quietly(() => (this.d.unlinkFile ?? unlink)(this.unc(s.distro, p)))
      await quietly(() => (this.d.removeDir ?? rmdir)(this.unc(s.distro, jobDir)))
    }
    try {
      await (this.d.makeDir ?? (async (p: string) => void (await mkdir(p))))(this.unc(s.distro, jobDir))
      ownsDir = true
      const jobFile = { kind: recipe.kind, a: sourcePath(a.modelsAbs, recipe.kind, recipe.a), b: sourcePath(a.modelsAbs, recipe.kind, recipe.b) }
      // A Windows checkout bundles the scripts with CRLF.
      await write(this.unc(s.distro, files[0]), diffPython.replace(/\r\n/g, '\n'))
      await write(this.unc(s.distro, files[1]), extractPython.replace(/\r\n/g, '\n'))
      await write(this.unc(s.distro, files[2]), `${JSON.stringify(jobFile, null, 2)}\n`)

      const result = a.cancelled ? null : await this.compute(a, buildDiffScript(s, { jobDir, scriptPath: files[0], jobPath: files[2], memCapBytes }))
      if (a.cancelled || !result) {
        await clean()
        this.end(job, 'cancelled', null)
        return
      }
      // The files must still be the ones that were compared.
      const unc = (n: string): string => this.unc(s.distro, sourcePath(a.modelsAbs, recipe.kind, n))
      const after = await Promise.all([recipe.a, recipe.b].map((n) => (this.d.statFile ?? defaultStat)(unc(n))))
      // A cancel that came during the stats ends the job as cancelled and stores nothing. From the write on, it is done.
      if (a.cancelled) {
        await clean()
        this.end(job, 'cancelled', null)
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
      await clean()
      this.end(job, 'done', null)
    } catch (e) {
      await clean()
      if (a.cancelled && !(e instanceof StopUnconfirmedError)) this.end(job, 'cancelled', null)
      else this.end(job, 'error', (e as Error).message || 'The comparison failed.')
    }
  }

  /** Runs the Python process to its end. Resolves with its result, or null when it was cancelled. */
  private async compute(a: Active, script: string): Promise<DiffResult | null> {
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
    const { code, lost, lastErrLine } = await runChild(a, this.ctx(a), script, onOut)
    if (lost) throw new StopUnconfirmedError()
    if (a.cancelled) return null
    if (error) throw new Error(error)
    if (code === 0 && summary && !badLine && summary.layers === layers.length) return { summary, layers }
    // Killed by the memory limit: wsl.exe reports the signal itself (9, measured), a shell in between 128 + 9.
    if (code === 9 || code === 137) throw new Error('The comparison was stopped because it ran out of memory. Close other programs.')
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
    void stopChild(a, this.ctx(a))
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
