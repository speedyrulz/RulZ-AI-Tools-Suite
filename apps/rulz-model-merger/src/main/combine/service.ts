// "Combine fine-tunes": a TIES or DARE merge of two to five fine-tunes of one base model. One at a time, computed on the CPU
// by combine_models.py in WSL (its own process); a running ComfyUI server is not used or touched. The app then computes
// some layers of the saved file itself in a worker thread and keeps the file only when they are the same.
//
// Files: the script and its job file are written into a private folder `<baseDir>/lora-merge/<jobId>/` inside WSL, where
// the model is saved too. The finished file and its `.recipe.json` sidecar are moved without overwriting into
// `<models>/<diffusion_models|checkpoints>/merged/`. The service only ever deletes its own named files in that folder, then
// the empty folder.
import { EventEmitter } from 'node:events'
import { mkdir, rmdir, unlink, writeFile } from 'node:fs/promises'
import {
  COMBINE_MAX_TUNES,
  COMBINE_SUBFOLDER,
  DEFAULT_COMBINE_RECIPE,
  type CombineCheck,
  type CombineInspectRequest,
  type CombineJob,
  type CombineRecipe,
  type CombineRecord
} from '@shared/combine'
import type { OwnServerSettings } from '@shared/types'
import { buildFreeSpaceScript, parseFreeSpace } from '../extract/scripts'
import { resolveStagingDir } from '../loras/files'
import { spawnWorker, type WorkerHandle } from '../loras/service'
import { sanitizeOutputName } from '../merge/graph'
import { describeModelFile } from '../merge/inspect'
import { freeMemoryBytes, MoveUnfinishedError, moveNoOverwrite, resolveModelsDir, sourcePath, subfolderOf, toUncPath } from '../merge/wslFiles'
import { readSafetensorsHeader, type SafetensorsHeader } from '../models/safetensors'
import { runChild, stopChild, type ChildContext, type Proc } from '../proc/childRun'
import { BusyError } from '../queue/busy'
import type { WslRunner } from '../server/wsl'
import { checkCombine, isDrop, isKeep, isSeed, type CombineSource } from './check'
import pythonScript from './combine_models.py?raw'
import type { CombinePlan } from './plan'
import { buildCombineScript, combineMetadata, parseCombineLine, type CombineSummary } from './scripts'
import type { CombineVerifyRequest } from './verify'
import type { CombineWorkerMessage } from './worker'

const GIB = 1024 ** 3

export interface CombineServiceDeps {
  wsl: WslRunner
  settings: () => OwnServerSettings
  appVersion: string
  /** Path of the bundled worker file (used by the default runWorker). */
  workerPath?: string
  /** How long after SIGINT a still running process is killed (default 5 s). */
  killMs?: number
  /** How long app quit waits for a run that is being stopped or moved into the models folder (default 60 s). */
  disposeWaitMs?: number
  /** Minimum milliseconds between progress events (default 200). */
  progressMs?: number
  /** What other heavy job runs ("An extract", "A comparison"), or null: a merge does not start then. */
  otherRunning?: () => string | null
  /** Test hooks. */
  readHeader?: (uncPath: string) => Promise<SafetensorsHeader>
  runWorker?: (req: CombineVerifyRequest, onMessage: (m: CombineWorkerMessage) => void) => WorkerHandle<CombineWorkerMessage>
  newId?: () => string
  now?: () => number
  toUnc?: (distro: string, absWslPath: string) => string
  writeText?: (uncPath: string, text: string) => Promise<void>
  unlinkFile?: (uncPath: string) => Promise<void>
  removeDir?: (uncPath: string) => Promise<void>
  makeDir?: (uncPath: string) => Promise<void>
}

interface Active {
  job: CombineJob
  s: OwnServerSettings
  modelsAbs: string
  jobDir: string
  proc: Proc | null
  /** The app's own check, while it runs. */
  worker: WorkerHandle<CombineWorkerMessage> | null
  cancelled: boolean
  /** Settles when the run has cleaned up. */
  finished: Promise<void>
}

interface Prepared {
  check: CombineCheck
  plan: CombinePlan | null
  modelsAbs: string
  /** The base model, then the fine-tunes. */
  headers: Array<SafetensorsHeader | null>
}

/** A run whose check passed: every file was read and fits. */
interface Ready {
  plan: CombinePlan
  headers: SafetensorsHeader[]
  memCapBytes: number
}

/** The process did not answer the stop signals (or was never named), so it is not known whether it ended. */
class StopUnconfirmedError extends Error {
  constructor() {
    super('The merge was cancelled, but WSL did not confirm that its process ended. It may go on using the processor and memory for a while; nothing will be saved.')
  }
}

const quietly = async (fn: () => Promise<void>): Promise<void> => {
  try {
    await fn()
  } catch {
    // Already gone: nothing else to do for a file of this job.
  }
}

/** Only the known fields; what is missing or of another type becomes a value the checks refuse. */
function readRequest(raw: CombineInspectRequest): CombineInspectRequest {
  if (raw?.kind !== 'checkpoint' && raw?.kind !== 'diffusion') throw new Error('Choose checkpoints or diffusion models.')
  if (!Array.isArray(raw.tunes)) throw new Error('Choose the fine-tunes.')
  if (raw.tunes.length > COMBINE_MAX_TUNES) throw new Error(`At most ${COMBINE_MAX_TUNES} fine-tunes can be combined.`)
  const text = (v: unknown): string => (typeof v === 'string' ? v : '')
  return {
    kind: raw.kind,
    a: text(raw.a),
    tunes: raw.tunes.map((t) => ({ name: text(t?.name), weight: t?.weight })),
    method: raw.method,
    keep: raw.keep,
    drop: raw.drop,
    seed: raw.seed,
    textEncoder: raw.textEncoder === 'a' ? 'a' : 'combine'
  }
}

export class CombineService extends EventEmitter {
  private readonly jobs_: CombineJob[] = []
  private active: Active | null = null
  private busy = false
  /** Set when the app quits: a start still on its way does not begin a merge. */
  private disposed = false
  private lastProgress = 0

  constructor(private readonly d: CombineServiceDeps) {
    super()
  }

  private now(): number {
    return (this.d.now ?? Date.now)()
  }

  private unc(distro: string, p: string): string {
    return (this.d.toUnc ?? toUncPath)(distro, p)
  }

  /** A merge is starting or running. */
  get isBusy(): boolean {
    return this.busy
  }

  jobs(): CombineJob[] {
    return this.jobs_.map((j) => ({ ...j })).sort((x, y) => y.createdAt - x.createdAt)
  }

  private async prepare(req: CombineInspectRequest, s: OwnServerSettings): Promise<Prepared> {
    const modelsAbs = await resolveModelsDir(this.d.wsl, s.distro, s)
    const source = async (name: string): Promise<CombineSource | null> => {
      if (!name.trim()) return null
      try {
        const header = await (this.d.readHeader ?? readSafetensorsHeader)(this.unc(s.distro, sourcePath(modelsAbs, req.kind, name)))
        return { info: describeModelFile(name, header), header }
      } catch (e) {
        return { info: describeModelFile(name, null, (e as Error).message), header: null }
      }
    }
    const [files, ramFreeBytes, space] = await Promise.all([
      Promise.all([req.a, ...req.tunes.map((t) => t.name)].map(source)),
      freeMemoryBytes(this.d.wsl, s.distro),
      this.d.wsl.run(s.distro, buildFreeSpaceScript(modelsAbs, s.baseDir), { timeoutMs: 15000 })
    ])
    const { check, plan } = checkCombine({ req, a: files[0], tunes: files.slice(1), ramFreeBytes, diskFreeBytes: parseFreeSpace(space.stdout) })
    return { check, plan, modelsAbs, headers: files.map((f) => f?.header ?? null) }
  }

  async inspect(req: CombineInspectRequest): Promise<CombineCheck> {
    return (await this.prepare(readRequest(req), this.d.settings())).check
  }

  async start(raw: CombineRecipe): Promise<CombineJob> {
    if (this.disposed) throw new Error('The app is closing.')
    if (this.busy) throw new BusyError('A merge of fine-tunes is already running.')
    const other = this.d.otherRunning?.()
    if (other) throw new BusyError(`${other} is running. Wait for it or cancel it.`)
    this.busy = true
    try {
      const req = readRequest(raw)
      const name = typeof raw.outputName === 'string' ? raw.outputName.trim() : ''
      if (!name) throw new Error('Give the model a name.')
      // sanitizeOutputName falls back to "merged" for an empty result; a name with no letter or digit is refused instead.
      if (!/[A-Za-z0-9]/.test(name)) throw new Error('The name has no usable letters or digits.')
      const s = this.d.settings()
      const { check, plan, modelsAbs, headers } = await this.prepare(req, s)
      if (check.problems.length) throw new Error(check.problems.join(' '))
      if (!plan || headers.some((h) => !h)) throw new Error('The model files could not be read.')
      const recipe: CombineRecipe = {
        ...req,
        // The numbers of the other method are not checked, so they may be anything.
        keep: isKeep(req.keep) ? req.keep : DEFAULT_COMBINE_RECIPE.keep,
        drop: isDrop(req.drop) ? req.drop : DEFAULT_COMBINE_RECIPE.drop,
        seed: isSeed(req.seed) ? req.seed : DEFAULT_COMBINE_RECIPE.seed,
        outputName: sanitizeOutputName(name)
      }
      const staging = await resolveStagingDir(this.d.wsl, s.distro, s.baseDir)
      if (this.disposed) throw new Error('The app is closing.')
      const id = (this.d.newId ?? (() => `combine-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`))()
      const job: CombineJob = { id, recipe, status: 'running', createdAt: this.now(), finishedAt: null, progress: null, error: null, output: null }
      const a: Active = { job, s, modelsAbs, jobDir: `${staging}/${id}`, proc: null, worker: null, cancelled: false, finished: Promise.resolve() }
      this.active = a
      this.jobs_.push(job)
      this.emitJob(job)
      // The limit leaves room over the estimate (files being read and written count too), but never more than is free.
      const need = check.ramNeededBytes ?? 8 * GIB
      const memCapBytes = Math.max(need, Math.min(Math.max(need * 1.5, need + 4 * GIB), check.ramFreeBytes ?? Infinity))
      a.finished = this.run(a, { plan, headers: headers as SafetensorsHeader[], memCapBytes }).finally(() => {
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

  private emitJob(job: CombineJob): void {
    this.emit('job', { ...job })
  }

  private showProgress(a: Active, done: number, total: number): void {
    if (a.cancelled) return
    a.job.progress = { done, total }
    const t = this.now()
    if (done === 0 || done >= total || t - this.lastProgress >= (this.d.progressMs ?? 200)) {
      this.lastProgress = t
      this.emitJob(a.job)
    }
  }

  private setStatus(job: CombineJob, status: 'checking' | 'saving'): void {
    job.status = status
    job.progress = null
    this.emitJob(job)
  }

  private end(job: CombineJob, status: 'done' | 'error' | 'cancelled', error: string | null): void {
    job.status = status
    job.error = error
    job.progress = null
    job.finishedAt = this.now()
    this.emitJob(job)
  }

  private async run(a: Active, ready: Ready): Promise<void> {
    const { job, s, jobDir } = a
    const { recipe } = job
    const { plan, headers } = ready
    const write = this.d.writeText ?? ((p: string, t: string) => writeFile(p, t, 'utf8'))
    const scriptPath = `${jobDir}/combine_models.py`
    const jobPath = `${jobDir}/job.json`
    const outPath = `${jobDir}/${recipe.outputName}.safetensors`
    const helpers = [scriptPath, jobPath]
    const results = [`${outPath}.partial`, outPath, `${outPath}.recipe.json`]
    // Only a folder this job made itself is ever written to or cleaned.
    let ownsDir = false
    const remove = async (paths: string[]): Promise<void> => {
      if (!ownsDir) return
      for (const p of paths) await quietly(() => (this.d.unlinkFile ?? unlink)(this.unc(s.distro, p)))
      await quietly(() => (this.d.removeDir ?? rmdir)(this.unc(s.distro, jobDir)))
    }
    // Set when the move into the models folder failed: the finished model then stays in the job's folder.
    let keepResult = false
    try {
      await (this.d.makeDir ?? (async (p: string) => void (await mkdir(p))))(this.unc(s.distro, jobDir))
      ownsDir = true
      const sha = headers.map((h) => h.headerSha256)
      const record: CombineRecord = {
        app: 'RulZ Model Merger',
        appVersion: this.d.appVersion,
        kind: 'combine',
        jobId: job.id,
        createdAt: new Date(job.createdAt).toISOString(),
        recipe,
        sourceHeaderSha256: { a: sha[0], tunes: sha.slice(1) }
      }
      const metadata = combineMetadata(headers[0].metadata, JSON.stringify(record))
      const paths = [recipe.a, ...recipe.tunes.map((t) => t.name)].map((n) => sourcePath(a.modelsAbs, recipe.kind, n))
      const { method, keep, drop, seed } = recipe
      const jobFile = {
        a: { path: paths[0], headerSha256: sha[0] },
        tunes: recipe.tunes.map((t, i) => ({ path: paths[i + 1], headerSha256: sha[i + 1], weight: t.weight })),
        method,
        keep,
        drop,
        seed,
        out: outPath,
        metadata,
        tensors: plan.tensors
      }
      // A Windows checkout bundles the script with CRLF.
      await write(this.unc(s.distro, scriptPath), pythonScript.replace(/\r\n/g, '\n'))
      await write(this.unc(s.distro, jobPath), `${JSON.stringify(jobFile)}\n`)

      const script = buildCombineScript(s, { jobDir, scriptPath, jobPath, memCapBytes: ready.memCapBytes })
      const summary = a.cancelled ? null : await this.compute(a, script)
      let message: string | null = null
      if (summary && !a.cancelled) {
        if (summary.kinds.length !== plan.tensors.length) throw new Error('The merge ended without a usable result. Nothing was saved.')
        this.setStatus(job, 'checking')
        const unc = (p: string): string => this.unc(s.distro, p)
        message = await this.verify(a, {
          a: unc(paths[0]),
          tunes: recipe.tunes.map((t, i) => ({ path: unc(paths[i + 1]), weight: t.weight })),
          saved: unc(outPath),
          headerSha256: sha,
          method,
          keep,
          drop,
          seed,
          tensors: plan.tensors,
          kinds: summary.kinds,
          bytes: summary.bytes,
          metadata
        })
      }
      if (a.cancelled || !summary || message === null) {
        await remove([...helpers, ...results])
        this.end(job, 'cancelled', null)
        return
      }

      this.setStatus(job, 'saving')
      await write(this.unc(s.distro, `${outPath}.recipe.json`), `${JSON.stringify(record, null, 2)}\n`)
      const modelsDir = `${a.modelsAbs.replace(/\/+$/, '')}/${subfolderOf(recipe.kind)}`
      let moved: Awaited<ReturnType<typeof moveNoOverwrite>>
      try {
        moved = await moveNoOverwrite(this.d.wsl, s.distro, outPath, `${modelsDir}/${COMBINE_SUBFOLDER}`)
      } catch (e) {
        keepResult = true
        if (e instanceof MoveUnfinishedError) throw e
        throw new Error(`${(e as Error).message} The combined model was kept at ${outPath}.`)
      }
      await remove(helpers)
      job.output = {
        wslPath: moved.path,
        modelName: moved.path.startsWith(`${modelsDir}/`) ? moved.path.slice(modelsDir.length + 1) : `${COMBINE_SUBFOLDER}/${moved.path.split('/').pop()}`,
        sizeBytes: summary.bytes,
        combined: summary.combined,
        single: summary.single,
        unchanged: summary.unchanged,
        copied: summary.copied,
        verify: { ok: true, message },
        sidecarPath: moved.sidecar
      }
      this.end(job, 'done', null)
    } catch (e) {
      await remove(keepResult ? helpers : [...helpers, ...results])
      if (a.cancelled && !(e instanceof StopUnconfirmedError)) this.end(job, 'cancelled', null)
      else this.end(job, 'error', (e as Error).message || 'The merge failed.')
    }
  }

  private ctx(a: Active): ChildContext {
    return { wsl: this.d.wsl, distro: a.s.distro, killMs: this.d.killMs ?? 5000 }
  }

  /** Runs the Python process to its end. Resolves with its result, or null when it was cancelled. */
  private async compute(a: Active, script: string): Promise<CombineSummary | null> {
    let error: string | null = null
    let result: { summary: CombineSummary | null } | null = null
    const onOut = (line: string): void => {
      const l = parseCombineLine(line)
      if (l?.type === 'error') error = l.message
      else if (l?.type === 'result') result = l
      else if (l?.type === 'progress') this.showProgress(a, l.done, l.total)
    }
    const { code, lost, lastErrLine } = await runChild(a, this.ctx(a), script, onOut)
    if (lost) throw new StopUnconfirmedError()
    if (a.cancelled) return null
    if (error) throw new Error(error)
    const summary = (result as { summary: CombineSummary | null } | null)?.summary
    if (code === 0 && summary) return summary
    // Killed by the memory limit: wsl.exe reports the signal itself (9, measured), a shell in between 128 + 9.
    if (code === 9 || code === 137) throw new Error('The merge was stopped because it ran out of memory. Close other programs or use fewer fine-tunes.')
    if (code === 0) throw new Error('The merge ended without a result. Nothing was saved.')
    throw new Error(`The merge stopped unexpectedly${code === null ? '' : ` (code ${code})`}${lastErrLine ? `: ${lastErrLine.slice(0, 300)}` : '.'}`)
  }

  /** The app's own check, in a worker thread. Resolves with what was checked, or null when it was cancelled. */
  private async verify(a: Active, req: CombineVerifyRequest): Promise<string | null> {
    const run = this.d.runWorker ?? ((r, onMessage) => spawnWorker<CombineVerifyRequest, CombineWorkerMessage>(this.d.workerPath ?? '', r, onMessage))
    const worker = run(req, (m) => {
      if (m.type === 'progress') this.showProgress(a, m.done, m.total)
    })
    a.worker = worker
    try {
      const m = await worker.done
      if (a.cancelled) return null
      if (m.type === 'done') return m.message
      throw new Error(m.type === 'error' ? m.message : 'The check ended without a result. The model was not kept.')
    } finally {
      // Its thread must be gone (and its files closed) before the files are moved or removed.
      await worker.terminate()
      a.worker = null
    }
  }

  async cancel(id: string): Promise<CombineJob> {
    const a = this.active
    if (!a || a.job.id !== id) {
      const j = this.jobs_.find((x) => x.id === id)
      if (!j) throw new Error('That merge is not known.')
      return { ...j }
    }
    if (a.job.status === 'saving') throw new Error('The model is being saved and can no longer be cancelled.')
    a.cancelled = true
    // SIGINT to this job's process, SIGKILL when it is still there after killMs; then stop waiting for it.
    void stopChild(a, this.ctx(a))
    void a.worker?.terminate()
    await a.finished
    return { ...a.job }
  }

  /** For app quit: no new merge starts; a running one is cancelled and its files removed. One that is being saved
   *  finishes. Never holds the quit for longer than disposeWaitMs. */
  async dispose(): Promise<void> {
    this.disposed = true
    const a = this.active
    if (!a) return
    const ended = a.job.status === 'saving' ? a.finished : this.cancel(a.job.id).then(() => undefined, () => a.finished)
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([
      ended,
      new Promise<void>((r) => {
        timer = setTimeout(r, this.d.disposeWaitMs ?? 60_000)
        timer.unref?.()
      })
    ])
    clearTimeout(timer)
  }
}
