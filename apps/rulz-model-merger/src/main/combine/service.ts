// "Combine fine-tunes": a TIES or DARE merge of two to five fine-tunes of one base model. One at a time, computed on the CPU
// by combine_models.py on Windows (ComfyUI's Python, its own process inside a job object); a running ComfyUI server is not
// used or touched. The app then computes some layers again in a worker thread, compares them with the layers read back from
// the saved file, and keeps the file only when they are the same.
//
// Files: the script and its job file are written into a private folder `<baseDir>\lora-merge\<jobId>\`, where the model is
// saved too. The finished file and its `.recipe.json` sidecar are moved without overwriting into
// `<models>\<diffusion_models|checkpoints>\merged\`. The service only ever deletes its own named files in that folder, then
// the empty folder. A saved model that passed the check is never deleted: on any later failure it stays in that folder.
import { EventEmitter } from 'node:events'
import { mkdir, unlink, writeFile } from 'node:fs/promises'
import { win32 } from 'node:path'
import {
  COMBINE_MAX_TUNES,
  COMBINE_SUBFOLDER,
  DEFAULT_COMBINE_RECIPE,
  type CombineCheck,
  type CombineInspectRequest,
  type CombineJob,
  type CombineNonFinite,
  type CombineRecipe,
  type CombineRecord,
  type CombineTextEncoder
} from '@shared/combine'
import type { OwnServerSettings } from '@shared/types'
import { minKnown } from '../extract/scripts'
import { resolveStagingDir } from '../loras/files'
import { spawnWorker, type WorkerHandle } from '../loras/service'
import { sanitizeOutputName } from '../merge/graph'
import { describeModelFile } from '../merge/inspect'
import { MoveUnfinishedError, moveNoOverwrite, resolveModelsDir, sidecarKeptNote, sourcePath, subfolderOf } from '../merge/modelFiles'
import { readSafetensorsHeader, type SafetensorsHeader } from '../models/safetensors'
import { ranOutOfMemory, runChild, stopChild, type ChildContext, type ChildSpec, type Proc } from '../proc/childRun'
import { BusyError } from '../queue/busy'
import { baseDirOf } from '../server/launch'
import { Leftovers, withNote } from '../win/leftovers'
import { namePartProblem } from '../win/paths'
import { rmdirWithRetry } from '../win/retry'
import { freeMemoryBytes, freeSpaceBytes } from '../win/system'
import { checkCombine, isDrop, isKeep, isSeed, type CombineSource } from './check'
import pythonScript from './combine_models.py?raw'
import { textEncoderReason, type CombinePlan } from './plan'
import { buildCombineSpec, combineMetadata, parseCombineLine, type CombineSummary } from './scripts'
import type { CombineVerifyRequest } from './verify'
import type { CombineWorkerMessage } from './worker'

const GIB = 1024 ** 3

export interface CombineServiceDeps {
  settings: () => OwnServerSettings
  appVersion: string
  /** The folder with winhost.py and ctrlc.py (engine/win), which start and stop the script. */
  helpersDir: string
  /** Path of the bundled worker file (used by the default runWorker). */
  workerPath?: string
  /** How long each step of stopping the process waits before the next one: Ctrl+C, closing its job, taskkill (default 5 s). */
  killMs?: number
  /** How long app quit waits for a run that is being stopped or moved into the models folder (default 60 s). */
  disposeWaitMs?: number
  /** Minimum milliseconds between progress events (default 200). */
  progressMs?: number
  /** What other heavy job runs ("An extract", "A comparison"), or null: a merge does not start then. */
  otherRunning?: () => string | null
  /** Test hooks. */
  readHeader?: (path: string) => Promise<SafetensorsHeader>
  runWorker?: (req: CombineVerifyRequest, onMessage: (m: CombineWorkerMessage) => void) => WorkerHandle<CombineWorkerMessage>
  newId?: () => string
  now?: () => number
  /** Makes the folder for the job files (default: <baseDir>\\lora-merge). */
  stagingDir?: (baseDir: string) => Promise<string>
  /** Free bytes of the drive holding a folder. */
  freeSpace?: (dir: string) => Promise<number | null>
  /** Free memory in bytes. */
  freeMemory?: () => number | null
  moveFile?: typeof moveNoOverwrite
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
    super('The merge was cancelled, but Windows did not confirm that its process ended. It may go on using the processor and memory for a while; nothing will be saved.')
  }
}

/** The script's list of layers that hold no numbers, with the fine-tunes' file names; null when it does not fit the plan. */
function nonFiniteOf(summary: CombineSummary, plan: CombinePlan, recipe: CombineRecipe): CombineNonFinite[] | null {
  const out: CombineNonFinite[] = []
  for (const n of summary.nonFinite ?? []) {
    if (n.tune > recipe.tunes.length) return null
    const known = new Set(plan.tensors.flatMap((t) => (t.from ? [t.from[n.tune - 1]] : [])))
    if (!n.layers.every((l) => known.has(l))) return null
    out.push({ tune: n.tune, file: recipe.tunes[n.tune - 1].name, layers: [...n.layers] })
  }
  return out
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

  /** A merge is starting or running. */
  get isBusy(): boolean {
    return this.busy
  }

  jobs(): CombineJob[] {
    return this.jobs_.map((j) => ({ ...j })).sort((x, y) => y.createdAt - x.createdAt)
  }

  /** The smaller free space of the models folder and the folder the job writes to first. */
  private async diskFree(modelsAbs: string, s: OwnServerSettings): Promise<number | null> {
    const free = this.d.freeSpace ?? freeSpaceBytes
    return minKnown(await Promise.all([free(modelsAbs), free(baseDirOf(s))]))
  }

  private memoryFree(): number | null {
    const n = (this.d.freeMemory ?? freeMemoryBytes)()
    return typeof n === 'number' && Number.isFinite(n) && n > 0 ? n : null
  }

  private async prepare(req: CombineInspectRequest, s: OwnServerSettings): Promise<Prepared> {
    const modelsAbs = await resolveModelsDir(s)
    const source = async (name: string): Promise<CombineSource | null> => {
      if (!name.trim()) return null
      try {
        const header = await (this.d.readHeader ?? readSafetensorsHeader)(sourcePath(modelsAbs, req.kind, name))
        return { info: describeModelFile(name, header), header }
      } catch (e) {
        return { info: describeModelFile(name, null, (e as Error).message), header: null }
      }
    }
    const [files, diskFreeBytes] = await Promise.all([Promise.all([req.a, ...req.tunes.map((t) => t.name)].map(source)), this.diskFree(modelsAbs, s)])
    const { check, plan } = checkCombine({ req, a: files[0], tunes: files.slice(1), ramFreeBytes: this.memoryFree(), diskFreeBytes })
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
      // A name such as "con" is a device on Windows, whatever comes after it.
      const nameProblem = namePartProblem(`${recipe.outputName}.safetensors`)
      if (nameProblem) throw new Error(`The name "${recipe.outputName}" cannot be used as a file name on Windows: ${nameProblem}.`)
      const staging = await (this.d.stagingDir ?? resolveStagingDir)(s.baseDir)
      if (this.disposed) throw new Error('The app is closing.')
      const id = (this.d.newId ?? (() => `combine-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`))()
      const job: CombineJob = { id, recipe, status: 'running', createdAt: this.now(), finishedAt: null, progress: null, error: null, output: null }
      const a: Active = { job, s, modelsAbs, jobDir: win32.join(staging, id), proc: null, worker: null, cancelled: false, finished: Promise.resolve() }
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
    const scriptPath = win32.join(jobDir, 'combine_models.py')
    const jobPath = win32.join(jobDir, 'job.json')
    const outPath = win32.join(jobDir, `${recipe.outputName}.safetensors`)
    const helpers = [scriptPath, jobPath]
    const results = [`${outPath}.partial`, outPath, `${outPath}.recipe.json`]
    // Only a folder this job made itself is ever written to or cleaned.
    let ownsDir = false
    // Only a file or folder that is already gone is silent; anything else that stays is logged and named in the job's message.
    const left = new Leftovers(this.d.log)
    /** Removes these files and then the folder (unless `keepFolder`); returns one sentence naming what could not go, or null. */
    const remove = async (paths: string[], keepFolder = false): Promise<string | null> => {
      if (!ownsDir) return null
      for (const p of paths) await left.attempt(p, () => (this.d.unlinkFile ?? unlink)(p))
      // A file that stays keeps its folder from going: the file is named, not the folder as well.
      if (!keepFolder && !left.any) await left.attempt(jobDir, () => (this.d.removeDir ?? ((p: string) => rmdirWithRetry(p)))(jobDir))
      return left.sentence()
    }
    // Set once the saved model passed the app's check: from then on it is never deleted, whatever fails later.
    let complete = false
    try {
      await (this.d.makeDir ?? (async (p: string) => void (await mkdir(p))))(jobDir)
      ownsDir = true
      const sha = headers.map((h) => h.headerSha256)
      // What the plan did with the text encoder, only when the recipe asked to combine it.
      const textEncoder: CombineTextEncoder | null =
        plan.textEncoder.use === 'combine'
          ? { result: 'combined', reason: null }
          : plan.textEncoder.use === 'kept'
            ? { result: 'kept', reason: textEncoderReason(plan.textEncoder) }
            : null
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
      // A Windows checkout bundles the script with CRLF; it is written with LF as the repository has it.
      await write(scriptPath, pythonScript.replace(/\r\n/g, '\n'))
      await write(jobPath, `${JSON.stringify(jobFile)}\n`)

      const spec = buildCombineSpec(s, { jobDir, scriptPath, jobPath, memCapBytes: ready.memCapBytes })
      const summary = a.cancelled ? null : await this.compute(a, spec)
      let message: string | null = null
      let nonFinite: CombineNonFinite[] = []
      if (summary && !a.cancelled) {
        const named = summary.kinds.length === plan.tensors.length ? nonFiniteOf(summary, plan, recipe) : null
        if (!named) throw new Error('The merge ended without a usable result. Nothing was saved.')
        nonFinite = named
        this.setStatus(job, 'checking')
        message = await this.verify(a, {
          a: paths[0],
          tunes: recipe.tunes.map((t, i) => ({ path: paths[i + 1], weight: t.weight })),
          saved: outPath,
          headerSha256: sha,
          method,
          keep,
          drop,
          seed,
          tensors: plan.tensors,
          kinds: summary.kinds,
          bytes: summary.bytes,
          metadata,
          nonFinite: summary.nonFinite ?? []
        })
      }
      if (a.cancelled || !summary || message === null) {
        this.end(job, 'cancelled', await remove([...helpers, ...results]))
        return
      }

      // The model is complete and checked: from here on it is kept, also when something below fails.
      complete = true
      this.setStatus(job, 'saving')
      // The record in the model's metadata was written before any layer was read; the recipe file also lists the layers that
      // held no numbers.
      const sidecar: CombineRecord = { ...record, ...(nonFinite.length ? { nonFinite } : {}), ...(textEncoder ? { textEncoder } : {}) }
      await write(`${outPath}.recipe.json`, `${JSON.stringify(sidecar, null, 2)}\n`)
      const modelsDir = win32.join(a.modelsAbs, subfolderOf(recipe.kind))
      const moved = await (this.d.moveFile ?? moveNoOverwrite)(outPath, win32.join(modelsDir, COMBINE_SUBFOLDER))
      // The finished file is in its place; the job's scripts and folder go (a recipe file that stayed behind keeps the folder).
      const leftNote = await remove(helpers)
      // The name ComfyUI lists the model by: below its models folder, with "/" separators.
      const rel = win32.relative(modelsDir, moved.path)
      const modelName = rel && !rel.startsWith('..') && !win32.isAbsolute(rel) ? rel.split('\\').join('/') : `${COMBINE_SUBFOLDER}/${win32.basename(moved.path)}`
      job.output = {
        wslPath: moved.path,
        modelName,
        sizeBytes: summary.bytes,
        combined: summary.combined,
        single: summary.single,
        unchanged: summary.unchanged,
        copied: summary.copied,
        verify: { ok: true, message: [message, moved.sourceKept, moved.leftover, sidecarKeptNote(moved), leftNote].filter(Boolean).join(' ') },
        sidecarPath: moved.sidecar,
        ...(nonFinite.length ? { nonFinite } : {}),
        ...(textEncoder ? { textEncoder } : {})
      }
      this.end(job, 'done', null)
    } catch (e) {
      if (e instanceof StopUnconfirmedError) {
        // The process may still be running and holding these files: nothing is deleted.
        this.end(job, 'error', withNote(e.message, ownsDir ? `The job files were kept in ${jobDir} because the process may still be running. Delete that folder by hand once it has ended.` : null))
        return
      }
      if (complete) {
        // The checked model stays in the job's folder (with its recipe file when that was written); only the scripts go.
        const note = await remove(helpers, true)
        const text = e instanceof MoveUnfinishedError ? e.message : `${(e as Error).message || 'The model could not be moved into the models folder.'} The combined model was kept at ${outPath}.`
        this.end(job, 'error', withNote(text, note))
        return
      }
      const note = await remove([...helpers, ...results])
      if (a.cancelled) this.end(job, 'cancelled', note)
      else this.end(job, 'error', withNote((e as Error).message || 'The merge failed.', note))
    }
  }

  private ctx(): ChildContext {
    return { helpersDir: this.d.helpersDir, killMs: this.d.killMs ?? 5000, start: this.d.start }
  }

  /** Runs the Python process to its end. Resolves with its result, or null when it was cancelled. */
  private async compute(a: Active, spec: ChildSpec): Promise<CombineSummary | null> {
    let error: string | null = null
    let result: { summary: CombineSummary | null } | null = null
    const onOut = (line: string): void => {
      const l = parseCombineLine(line)
      if (l?.type === 'error') error = l.message
      else if (l?.type === 'result') result = l
      else if (l?.type === 'progress') this.showProgress(a, l.done, l.total)
    }
    const { code, lost, lastErrLine } = await runChild(a, this.ctx(), spec, onOut)
    if (lost) throw new StopUnconfirmedError()
    if (a.cancelled) return null
    if (error) throw new Error(error)
    const summary = (result as { summary: CombineSummary | null } | null)?.summary
    if (code === 0 && summary) return summary
    // The memory limit of the job (or Windows itself) ended it: an exit code of the system, or Python's own last words.
    if (ranOutOfMemory(code, lastErrLine)) throw new Error('The merge was stopped because it ran out of memory. Close other programs or use fewer fine-tunes.')
    if (code === 0) throw new Error('The merge ended without a result. Nothing was saved.')
    throw new Error(`The merge stopped unexpectedly${code === null ? '' : ` (code ${code})`}${lastErrLine ? `: ${lastErrLine.slice(0, 300)}` : '.'}`)
  }

  /** The app's own check, in a worker thread. Resolves with what was checked, or null when it was cancelled. */
  private async verify(a: Active, req: CombineVerifyRequest): Promise<string | null> {
    const run = this.d.runWorker ?? ((r, onMessage) => spawnWorker<CombineVerifyRequest, CombineWorkerMessage>(this.d.workerPath ?? '', { ...r, workerPath: this.d.workerPath }, onMessage))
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
    // Ctrl+C to this job's process, then closing its job and taskkill when it is still there; then stop waiting for it.
    void stopChild(a, this.ctx())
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
