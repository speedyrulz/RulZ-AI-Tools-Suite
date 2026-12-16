// LoRA + LoRA merges computed by the app itself (worker thread, CPU). Only one merge runs at a time.
//
// Files: the worker writes into a private staging folder `<baseDir>/lora-merge/<jobId>/` inside WSL (through the UNC
// path). When it finishes, the result and its `.recipe.json` sidecar are moved with `mv -n` into `<models>/loras/merged/`
// under a free name. The service only ever deletes files inside its own `<jobId>` staging folder (two files and an
// rmdir of the then-empty folder); it never deletes recursively and never touches the models folder except for the move.
import { EventEmitter } from 'node:events'
import { mkdir, rmdir, unlink, writeFile } from 'node:fs/promises'
import { Worker } from 'node:worker_threads'
import { MAX_LORA_MERGE_INPUTS, ONE_LORA_EXACT_PROBLEM } from '@shared/loraMerge'
import type {
  LoraMergeCheck,
  LoraMergeInspectRequest,
  LoraMergeJob,
  LoraMergeRecipe,
  LoraMergeRecord,
  LoraRankTable,
  LoraRankTableRequest
} from '@shared/loraMerge'
import type { OwnServerSettings } from '@shared/types'
import { sanitizeOutputName } from '../merge/graph'
import { BusyError } from '../queue/busy'
import { MoveUnfinishedError, moveNoOverwrite, resolveModelsDir, sourcePath, toUncPath } from '../merge/wslFiles'
import { readSafetensorsHeader, type SafetensorsHeader } from '../models/safetensors'
import type { WslRunner } from '../server/wsl'
import { listLoras, resolveStagingDir } from './files'
import { checkLoraMerge, describeMergeInput } from './merge'
import type { LoraWorkerMessage, LoraWorkerRequest, RankTableWorkerMessage, RankTableWorkerRequest } from './workerTypes'

export interface WorkerHandle<M = LoraWorkerMessage> {
  /** Stops the worker; resolves once its thread has exited (so its files are closed). */
  terminate(): void | Promise<void>
  /** Resolves with the worker's last message ('done' or 'error'); also resolves (with an error) when it stops early. */
  done: Promise<M>
}

export interface LoraMergeServiceDeps {
  wsl: WslRunner
  settings: () => OwnServerSettings
  /** How long app quit waits for a LoRA merge that is being moved into loras/ (default 60 s). */
  disposeWaitMs?: number
  appVersion: string
  /** Path of the bundled worker file (used by the default runWorker). */
  workerPath?: string
  /** Test hooks. */
  readHeader?: (uncPath: string) => Promise<SafetensorsHeader>
  runWorker?: (req: LoraWorkerRequest, onMessage: (m: LoraWorkerMessage) => void) => WorkerHandle
  runRankTableWorker?: (req: RankTableWorkerRequest, onMessage: (m: RankTableWorkerMessage) => void) => WorkerHandle<RankTableWorkerMessage>
  newId?: () => string
  now?: () => number
  toUnc?: (distro: string, absWslPath: string) => string
  writeText?: (uncPath: string, text: string) => Promise<void>
  unlinkFile?: (uncPath: string) => Promise<void>
  removeDir?: (uncPath: string) => Promise<void>
  makeDir?: (uncPath: string) => Promise<void>
  /** Minimum milliseconds between progress events. Default 200. */
  progressMs?: number
}

interface Active {
  job: LoraMergeJob
  handle: WorkerHandle | null
  cancelled: boolean
  /** Settles when the run has cleaned up. */
  finished: Promise<void>
  jobDirUnc: string
  files: string[]
}

const ENOENT_OK = async (fn: () => Promise<void>): Promise<void> => {
  try {
    await fn()
  } catch {
    // Already gone, or still held by a stopping worker: nothing else to do for a partial file.
  }
}

type WorkerMessageBase = { type: 'progress'; done: number; total: number } | { type: 'error'; message: string } | { type: string }

export function spawnWorker<Req, M extends WorkerMessageBase>(workerPath: string, req: Req, onMessage: (m: M) => void): WorkerHandle<M> {
  const worker = new Worker(workerPath, { workerData: req })
  let terminating = false
  const fail = (message: string): M => ({ type: 'error', message }) as unknown as M
  const done = new Promise<M>((resolve) => {
    let last: M | null = null
    worker.on('message', (m: M) => {
      if (m.type === 'progress') onMessage(m)
      else {
        last = m
        resolve(m)
      }
    })
    worker.on('error', (e) => resolve(fail(e instanceof Error ? e.message : String(e))))
    worker.on('exit', (code) => {
      if (last) return
      resolve(fail(terminating ? 'The merge was stopped.' : `The merge worker stopped unexpectedly (code ${code}).`))
    })
  })
  return {
    terminate: async () => {
      terminating = true
      await worker.terminate().catch(() => undefined)
    },
    done
  }
}

export function defaultRunWorker(workerPath: string): NonNullable<LoraMergeServiceDeps['runWorker']> {
  return (req, onMessage) => spawnWorker<LoraWorkerRequest, LoraWorkerMessage>(workerPath, req, onMessage)
}

export function defaultRunRankTableWorker(workerPath: string): NonNullable<LoraMergeServiceDeps['runRankTableWorker']> {
  return (req, onMessage) => spawnWorker<RankTableWorkerRequest, RankTableWorkerMessage>(workerPath, req, onMessage)
}

/** A rank table being computed (one at a time). */
interface TableRun {
  handle: WorkerHandle<RankTableWorkerMessage> | null
  cancelled: boolean
}

export class LoraMergeService extends EventEmitter {
  private readonly list_: LoraMergeJob[] = []
  private active: Active | null = null
  private busy = false
  /** Set when the app quits: a start still on its way does not begin a merge. */
  private disposed = false
  private table: TableRun | null = null
  /** Settles when the worker of every cancelled rank table has exited (its memory is free again). */
  private tableStopping: Promise<void> = Promise.resolve()

  constructor(private readonly d: LoraMergeServiceDeps) {
    super()
  }

  private now(): number {
    return (this.d.now ?? Date.now)()
  }

  private unc(distro: string, p: string): string {
    return (this.d.toUnc ?? toUncPath)(distro, p)
  }

  async list(): Promise<string[]> {
    const s = this.d.settings()
    const modelsAbs = await resolveModelsDir(this.d.wsl, s.distro, s)
    return listLoras(this.d.wsl, s.distro, modelsAbs)
  }

  /** A merge is starting or running (the flag is cleared after the last job event, so an event is not proof of a free service). */
  isBusy(): boolean {
    return this.busy
  }

  /** A rank table is being computed (a merge that starts now would stop it). */
  isTableRunning(): boolean {
    return this.table !== null
  }

  jobs(): LoraMergeJob[] {
    return this.list_.map((j) => ({ ...j })).sort((a, b) => b.createdAt - a.createdAt)
  }

  private async readInputs(
    modelsAbs: string,
    distro: string,
    names: string[],
    check: {
      mode: LoraMergeRecipe['mode']
      rank: number
      dtype: LoraMergeRecipe['dtype']
      weights?: number[]
    },
    shouldStop?: () => boolean
  ): Promise<{ check: LoraMergeCheck; headers: Array<SafetensorsHeader | null> }> {
    const read = this.d.readHeader ?? readSafetensorsHeader
    const headers: Array<SafetensorsHeader | null> = []
    const infos = []
    for (const name of names) {
      // A cancelled caller throws its own error afterwards; the headers still to read are not read.
      if (shouldStop?.()) break
      try {
        const header = await read(this.unc(distro, sourcePath(modelsAbs, 'lora', name)))
        headers.push(header)
        infos.push(describeMergeInput(name, header, null))
      } catch (e) {
        headers.push(null)
        infos.push(describeMergeInput(name, null, (e as Error).message))
      }
    }
    return { check: checkLoraMerge(infos, headers, check), headers }
  }

  async inspect(req: LoraMergeInspectRequest): Promise<LoraMergeCheck> {
    const s = this.d.settings()
    const modelsAbs = await resolveModelsDir(this.d.wsl, s.distro, s)
    const r = await this.readInputs(modelsAbs, s.distro, req.names, { mode: req.mode, rank: req.rank, dtype: req.dtype, weights: req.weights })
    return r.check
  }

  /**
   * The share of each layer's energy kept at a few target ranks, for the LoRAs as they are weighted. Runs in the worker
   * thread (one table at a time); a merge started meanwhile stops it. Rejects when the inputs cannot be merged.
   */
  async rankTable(req: LoraRankTableRequest): Promise<LoraRankTable> {
    if (this.disposed) throw new Error('The app is closing.')
    if (this.table) throw new Error('A rank table is already being computed.')
    if (this.busy) throw new Error('A LoRA merge is running. Wait for it to finish.')
    const n = Array.isArray(req?.names) ? req.names.length : 0
    if (n < 1) throw new Error('Choose at least one LoRA.')
    if (n > MAX_LORA_MERGE_INPUTS) throw new Error(`At most ${MAX_LORA_MERGE_INPUTS} LoRAs can be combined at once.`)
    if (typeof req.id !== 'string' || !req.id) throw new Error('The request needs an id.')
    if (!Array.isArray(req.weights) || req.weights.length !== n) throw new Error('Every LoRA needs a weight.')
    for (let i = 0; i < n; i++) {
      const name = req.names[i]
      const w = req.weights[i]
      if (typeof name !== 'string' || !name.trim()) throw new Error('Every LoRA needs a file name.')
      if (typeof w !== 'number' || !Number.isFinite(w) || w < -10 || w > 10) throw new Error(`The weight of "${name}" must be a number from -10 to 10.`)
    }
    if (!Number.isInteger(req.rank) || req.rank < 1 || req.rank > 1024) throw new Error('The rank must be a whole number from 1 to 1024.')
    const run: TableRun = { handle: null, cancelled: false }
    this.table = run
    const id = req.id
    const cancelled = (): Error => Object.assign(new Error('The calculation was cancelled.'), { name: 'AbortError' })
    try {
      // A table stopped just before still holds its memory until its worker has exited.
      await this.waitTableStopped()
      if (run.cancelled || this.disposed) throw cancelled()
      const s = this.d.settings()
      const modelsAbs = await resolveModelsDir(this.d.wsl, s.distro, s)
      if (run.cancelled || this.disposed) throw cancelled()
      const names = req.names.map((x) => x.trim())
      const { check } = await this.readInputs(
        modelsAbs,
        s.distro,
        names,
        { mode: 'shrink', rank: req.rank, dtype: 'source', weights: req.weights },
        () => run.cancelled || this.disposed
      )
      // A cancelled run always ends cancelled, whatever the headers it did read say.
      if (run.cancelled || this.disposed) throw cancelled()
      if (check.problems.length) throw new Error(check.problems.join(' '))
      const workerReq: RankTableWorkerRequest = {
        kind: 'rankTable',
        inputs: names.map((name, i) => ({ name, uncPath: this.unc(s.distro, sourcePath(modelsAbs, 'lora', name)), weight: req.weights[i] })),
        rank: req.rank
      }
      const runWorker = this.d.runRankTableWorker ?? defaultRunRankTableWorker(this.d.workerPath ?? '')
      let lastEmit = 0
      const throttle = this.d.progressMs ?? 200
      run.handle = runWorker(workerReq, (m) => {
        if (m.type !== 'progress' || run.cancelled || this.table !== run) return
        const t = this.now()
        if (m.done >= m.total || t - lastEmit >= throttle) {
          lastEmit = t
          this.emit('tableProgress', { id, done: m.done, total: m.total })
        }
      })
      const result = await run.handle.done
      if (run.cancelled) throw cancelled()
      if (result.type === 'error') throw new Error(result.message)
      if (result.type !== 'tableDone') throw new Error('The worker ended without a result.')
      return result.table
    } finally {
      if (this.table === run) this.table = null
    }
  }

  /**
   * Stops the rank table being computed; true when there was one. Its rankTable() call rejects. The slot is free at
   * once (a new table may be asked for); the stopped worker is waited for by waitTableStopped().
   */
  cancelRankTable(): boolean {
    const run = this.table
    if (!run) return false
    run.cancelled = true
    this.table = null
    const stop = Promise.resolve(run.handle?.terminate()).catch(() => undefined)
    this.tableStopping = Promise.all([this.tableStopping, stop]).then(() => undefined)
    return true
  }

  /** Waits (at most the dispose wait) until the worker of a cancelled rank table has exited. */
  private async waitTableStopped(): Promise<void> {
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([
      this.tableStopping,
      new Promise<void>((r) => {
        timer = setTimeout(r, this.d.disposeWaitMs ?? 60_000)
        timer.unref?.()
      })
    ])
    clearTimeout(timer)
  }

  private validate(recipe: LoraMergeRecipe): string | null {
    const n = recipe.inputs?.length ?? 0
    if (recipe.mode !== 'concat' && recipe.mode !== 'shrink') return 'The merge mode must be concat or shrink.'
    if (n < 1) return recipe.mode === 'shrink' ? 'Choose at least one LoRA.' : 'Choose at least two LoRAs to merge.'
    // One LoRA is enough to shrink; kept at every rank it would be a copy of the input.
    if (n < 2 && recipe.mode === 'concat') return ONE_LORA_EXACT_PROBLEM
    if (n > MAX_LORA_MERGE_INPUTS) return `At most ${MAX_LORA_MERGE_INPUTS} LoRAs can be merged at once.`
    for (const i of recipe.inputs) {
      if (typeof i.name !== 'string' || !i.name.trim()) return 'Every LoRA needs a file name.'
      if (typeof i.weight !== 'number' || !Number.isFinite(i.weight) || i.weight < -10 || i.weight > 10) {
        return `The weight of "${i.name}" must be a number from -10 to 10.`
      }
    }
    if (!['source', 'bf16', 'fp16', 'fp32'].includes(recipe.dtype)) return 'The data type must be source, bf16, fp16 or fp32.'
    if (!Number.isInteger(recipe.rank) || recipe.rank < 1 || recipe.rank > 1024) return 'The rank must be a whole number from 1 to 1024.'
    if (typeof recipe.outputName !== 'string' || !recipe.outputName.trim()) return 'Give the merged LoRA a name.'
    return null
  }

  async start(recipeIn: LoraMergeRecipe): Promise<LoraMergeJob> {
    if (this.disposed) throw new Error('The app is closing.')
    if (this.busy) throw new BusyError('A LoRA merge is already running.')
    this.busy = true
    try {
      const problem = this.validate(recipeIn)
      if (problem) throw new Error(problem)
      // A rank table in progress would compete for memory and the CPU; the merge goes first, once the table's worker
      // has exited.
      this.cancelRankTable()
      await this.waitTableStopped()
      const stemRaw = recipeIn.outputName.trim()
      const stem = sanitizeOutputName(stemRaw)
      // sanitizeOutputName falls back to "merged" for an empty result; a name with no letter or digit is refused instead.
      if (!/[A-Za-z0-9]/.test(stemRaw)) throw new Error('The name has no usable letters or digits.')
      const recipe: LoraMergeRecipe = {
        inputs: recipeIn.inputs.map((i) => ({ name: i.name.trim(), weight: i.weight })),
        mode: recipeIn.mode,
        rank: recipeIn.rank,
        dtype: recipeIn.dtype,
        outputName: stem
      }
      const s = this.d.settings()
      const distro = s.distro
      const modelsAbs = await resolveModelsDir(this.d.wsl, distro, s)
      const { check, headers } = await this.readInputs(
        modelsAbs,
        distro,
        recipe.inputs.map((i) => i.name),
        { mode: recipe.mode, rank: recipe.rank, dtype: recipe.dtype, weights: recipe.inputs.map((i) => i.weight) }
      )
      if (check.problems.length) throw new Error(check.problems.join(' '))
      const staging = await resolveStagingDir(this.d.wsl, distro, s.baseDir)
      if (this.disposed) throw new Error('The app is closing.')
      const id = (this.d.newId ?? (() => `lora-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`))()
      const jobDir = `${staging}/${id}`
      const outPath = `${jobDir}/${stem}.safetensors`
      const job: LoraMergeJob = {
        id,
        recipe,
        status: 'running',
        createdAt: this.now(),
        finishedAt: null,
        progress: null,
        error: null,
        output: null
      }
      const active: Active = {
        job,
        handle: null,
        cancelled: false,
        finished: Promise.resolve(),
        jobDirUnc: this.unc(distro, jobDir),
        files: [this.unc(distro, outPath), this.unc(distro, `${outPath}.recipe.json`)]
      }
      this.active = active
      this.list_.push(job)
      this.emitJob(job)
      active.finished = this.run(active, {
        distro,
        modelsAbs,
        jobDir,
        outPath,
        headerShas: headers.map((h) => h?.headerSha256 ?? null)
      }).finally(() => {
        if (this.active === active) this.active = null
        this.busy = false
      })
      return { ...job }
    } catch (e) {
      // Not started: the busy flag is only kept while a job runs (released by run()).
      if (!this.active) this.busy = false
      throw e
    }
  }

  private emitJob(job: LoraMergeJob): void {
    this.emit('job', { ...job })
  }

  private async cleanup(a: Active): Promise<void> {
    const unlinkFile = this.d.unlinkFile ?? unlink
    const removeDir = this.d.removeDir ?? rmdir
    for (const f of a.files) await ENOENT_OK(() => unlinkFile(f))
    await ENOENT_OK(() => removeDir(a.jobDirUnc))
  }

  private async fail(a: Active, message: string): Promise<void> {
    await this.cleanup(a)
    a.job.status = 'error'
    a.job.error = message
    a.job.finishedAt = this.now()
    this.emitJob(a.job)
  }

  private async run(
    a: Active,
    ctx: { distro: string; modelsAbs: string; jobDir: string; outPath: string; headerShas: Array<string | null> }
  ): Promise<void> {
    const { job } = a
    const makeDir = this.d.makeDir ?? (async (p: string) => void (await mkdir(p, { recursive: true })))
    // Set when the move into loras/ failed: the finished merge then stays in the staging folder.
    let keepStaged = false
    try {
      // The staging folder exists already (resolveStagingDir made `lora-merge`); the job folder is made here.
      await makeDir(a.jobDirUnc)
      if (a.cancelled) {
        await this.cleanup(a)
        return
      }
      const req: LoraWorkerRequest = {
        inputs: job.recipe.inputs.map((i) => ({
          name: i.name,
          uncPath: this.unc(ctx.distro, sourcePath(ctx.modelsAbs, 'lora', i.name)),
          weight: i.weight
        })),
        recipe: job.recipe,
        outUncPath: a.files[0],
        appVersion: this.d.appVersion,
        inputHeaderSha256: ctx.headerShas
      }
      const runWorker = this.d.runWorker ?? defaultRunWorker(this.d.workerPath ?? '')
      let lastEmit = 0
      const throttle = this.d.progressMs ?? 200
      a.handle = runWorker(req, (m) => {
        if (m.type !== 'progress' || a.cancelled) return
        job.progress = { done: m.done, total: m.total }
        const t = this.now()
        if (m.done >= m.total || t - lastEmit >= throttle) {
          lastEmit = t
          this.emitJob(job)
        }
      })
      const result = await a.handle.done
      if (a.cancelled) return
      if (result.type === 'progress') throw new Error('The merge worker ended without a result.')
      if (result.type === 'error') throw new Error(result.message)

      job.status = 'saving'
      job.progress = null
      this.emitJob(job)
      const record = this.recordFrom(result.metadata, job.recipe, ctx.headerShas)
      const sidecarUnc = a.files[1]
      await (this.d.writeText ?? ((p, t) => writeFile(p, t, 'utf8')))(sidecarUnc, JSON.stringify(record, null, 2) + '\n')
      const lorasDir = `${ctx.modelsAbs.replace(/\/+$/, '')}/loras`
      let moved: Awaited<ReturnType<typeof moveNoOverwrite>>
      try {
        moved = await moveNoOverwrite(this.d.wsl, ctx.distro, ctx.outPath, `${lorasDir}/merged`)
      } catch (e) {
        // Any failed move (a full disk, a name taken meanwhile) keeps the finished merge in the staging folder.
        keepStaged = true
        if (e instanceof MoveUnfinishedError) throw e
        throw new Error(`${(e as Error).message} The merged LoRA was kept at ${ctx.outPath}.`)
      }
      const removeDir = this.d.removeDir ?? rmdir
      // Empty now (both files moved); rmdir only, so a folder that still holds anything is left alone.
      await ENOENT_OK(() => removeDir(a.jobDirUnc))
      const loraName = moved.path.startsWith(`${lorasDir}/`) ? moved.path.slice(lorasDir.length + 1) : `merged/${moved.path.split('/').pop()}`
      // A verify with ok=false still moves the file: the user may want it anyway. The job is "done" and the UI warns.
      job.output = {
        wslPath: moved.path,
        loraName,
        sizeBytes: result.sizeBytes,
        modules: result.modules,
        rank: result.rank,
        energyKept: result.energyKept,
        verify: result.verify,
        sidecarPath: moved.sidecar
      }
      job.status = 'done'
      job.finishedAt = this.now()
      this.emitJob(job)
    } catch (e) {
      if (a.cancelled) return
      if (keepStaged) {
        // The finished file (and its sidecar) stay in the staging folder: never delete them after a failed move.
        a.job.status = 'error'
        a.job.error = (e as Error).message
        a.job.finishedAt = this.now()
        this.emitJob(a.job)
        return
      }
      await this.fail(a, (e as Error).message || 'The merge failed.')
    }
  }

  /** The record saved in the file's metadata when it parses, else built from the recipe. */
  private recordFrom(metadata: Record<string, string>, recipe: LoraMergeRecipe, shas: Array<string | null>): LoraMergeRecord {
    try {
      const parsed = JSON.parse(metadata.rulz_model_merger ?? '') as LoraMergeRecord
      if (parsed && parsed.kind === 'lora-merge') return parsed
    } catch {
      // fall through
    }
    return {
      app: 'RulZ Model Merger',
      appVersion: this.d.appVersion,
      kind: 'lora-merge',
      createdAt: new Date(this.now()).toISOString(),
      recipe,
      inputHeaderSha256: shas
    }
  }

  async cancel(id: string): Promise<LoraMergeJob> {
    const a = this.active
    if (!a || a.job.id !== id) {
      const j = this.list_.find((x) => x.id === id)
      if (!j) throw new Error('That merge is not known.')
      return { ...j }
    }
    if (a.job.status === 'saving') throw new Error('The merge is being saved and can no longer be cancelled.')
    a.cancelled = true
    await a.handle?.terminate()
    // Let a stopping worker release its files, then remove only this job's partial output.
    await a.handle?.done.catch(() => undefined)
    await this.cleanup(a)
    a.job.status = 'cancelled'
    a.job.progress = null
    a.job.finishedAt = this.now()
    this.emitJob(a.job)
    await a.finished
    return { ...a.job }
  }

  /**
   * For app quit: no new merge starts; a running merge is cancelled and its partial output removed. A merge being saved
   * (the move) is not touched: it finishes or fails on its own path, and this waits for it.
   */
  async dispose(): Promise<void> {
    this.disposed = true
    this.cancelRankTable()
    await this.waitTableStopped()
    const a = this.active
    if (!a) return
    const stop = async (): Promise<void> => {
      if (a.job.status !== 'saving') {
        try {
          await this.cancel(a.job.id)
          return
        } catch {
          // It entered the saving stage meanwhile: wait for it below.
        }
      }
      await a.finished.catch(() => undefined)
    }
    // A LoRA file moves in seconds; never hold the quit for long, also when stopping the worker or removing the
    // partial file hangs (the move script stops cleanly when WSL is closed).
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([
      stop().catch(() => undefined),
      new Promise<void>((r) => {
        timer = setTimeout(r, this.d.disposeWaitMs ?? 60_000)
        timer.unref?.()
      })
    ])
    clearTimeout(timer)
  }
}
