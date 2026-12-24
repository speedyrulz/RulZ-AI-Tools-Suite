// LoRA + LoRA merges computed by the app itself (worker thread, CPU). Only one merge runs at a time.
//
// Files: the worker writes into a private staging folder `<baseDir>\lora-merge\<jobId>\`. When it finishes, the result and
// its `.recipe.json` sidecar are moved (never overwriting) into `<models>\loras\merged\` under a free name. The service
// only ever deletes files inside its own `<jobId>` staging folder (two files and an rmdir of the then-empty folder); it
// never deletes recursively and never touches the models folder except for the move.
import { EventEmitter } from 'node:events'
import { promises as fs } from 'node:fs'
import { win32 } from 'node:path'
import { Worker } from 'node:worker_threads'
import { MAX_LORA_MERGE_INPUTS, ONE_LORA_EXACT_PROBLEM, loraBlocksField, loraBlocksProblem } from '@shared/loraMerge'
import type {
  LoraBlockTable,
  LoraBlockTableRequest,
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
import { MoveUnfinishedError, moveNoOverwrite, resolveModelsDir, sidecarKeptNote, sourcePath } from '../merge/modelFiles'
import { readSafetensorsHeader, type SafetensorsHeader } from '../models/safetensors'
import { namePartProblem } from '../win/paths'
import { Leftovers, withNote } from '../win/leftovers'
import { rmdirWithRetry, unlinkWithRetry } from '../win/retry'
import { listLoras, resolveStagingDir } from './files'
import { checkLoraMerge, describeMergeInput } from './merge'
import type {
  BlockTableWorkerMessage,
  BlockTableWorkerRequest,
  LoraWorkerMessage,
  LoraWorkerRequest,
  RankTableWorkerMessage,
  RankTableWorkerRequest
} from './workerTypes'

export interface WorkerHandle<M = LoraWorkerMessage> {
  /** Stops the worker; resolves once its thread has exited (so its files are closed). */
  terminate(): void | Promise<void>
  /** Resolves with the worker's last message ('done' or 'error'); also resolves (with an error) when it stops early. */
  done: Promise<M>
  /** Resolves when the worker thread has exited (its files are closed). A handle without it counts as exited. */
  exited?: Promise<void>
}

export interface LoraMergeServiceDeps {
  settings: () => OwnServerSettings
  /** How long app quit waits for a LoRA merge that is being moved into loras/ (default 60 s). */
  disposeWaitMs?: number
  appVersion: string
  /** Path of the bundled worker file (used by the default runWorker). */
  workerPath?: string
  /** Test hooks. */
  readHeader?: (path: string) => Promise<SafetensorsHeader>
  runWorker?: (req: LoraWorkerRequest, onMessage: (m: LoraWorkerMessage) => void) => WorkerHandle
  runRankTableWorker?: (req: RankTableWorkerRequest, onMessage: (m: RankTableWorkerMessage) => void) => WorkerHandle<RankTableWorkerMessage>
  runBlockTableWorker?: (req: BlockTableWorkerRequest, onMessage: (m: BlockTableWorkerMessage) => void) => WorkerHandle<BlockTableWorkerMessage>
  newId?: () => string
  now?: () => number
  writeText?: (path: string, text: string) => Promise<void>
  moveFile?: typeof moveNoOverwrite
  unlinkFile?: (path: string) => Promise<void>
  removeDir?: (path: string) => Promise<void>
  makeDir?: (path: string) => Promise<void>
  /** Where notes about leftover files go (default: the console). */
  log?: (text: string) => void
  /** Minimum milliseconds between progress events. Default 200. */
  progressMs?: number
}

interface Active {
  job: LoraMergeJob
  handle: WorkerHandle | null
  cancelled: boolean
  /** Settles when the run has cleaned up. */
  finished: Promise<void>
  jobDir: string
  files: string[]
  /** What could not be removed from the job's folder (only "already gone" is silent). */
  left: Leftovers
}

type WorkerMessageBase = { type: 'progress'; done: number; total: number } | { type: 'error'; message: string } | { type: string }

/** Starts a worker thread on the bundled worker file (also used by the later releases' services). */
export function spawnWorker<Req, M extends WorkerMessageBase>(workerPath: string, req: Req, onMessage: (m: M) => void): WorkerHandle<M> {
  const worker = new Worker(workerPath, { workerData: req })
  let terminating = false
  const fail = (message: string): M => ({ type: 'error', message }) as unknown as M
  const exited = new Promise<void>((resolve) => {
    worker.once('exit', () => resolve())
  })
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
      await exited
    },
    done,
    exited
  }
}

export function defaultRunWorker(workerPath: string): NonNullable<LoraMergeServiceDeps['runWorker']> {
  return (req, onMessage) => spawnWorker<LoraWorkerRequest, LoraWorkerMessage>(workerPath, { ...req, workerPath }, onMessage)
}

export function defaultRunRankTableWorker(workerPath: string): NonNullable<LoraMergeServiceDeps['runRankTableWorker']> {
  return (req, onMessage) => spawnWorker<RankTableWorkerRequest, RankTableWorkerMessage>(workerPath, { ...req, workerPath }, onMessage)
}

export function defaultRunBlockTableWorker(workerPath: string): NonNullable<LoraMergeServiceDeps['runBlockTableWorker']> {
  return (req, onMessage) => spawnWorker<BlockTableWorkerRequest, BlockTableWorkerMessage>(workerPath, { ...req, workerPath }, onMessage)
}

type TableKind = 'rank' | 'block'

/** A table being computed: the rank table and the block table share one slot, so one runs at a time. */
interface TableRun {
  kind: TableKind
  handle: { terminate(): void | Promise<void> } | null
  cancelled: boolean
  /** A merge stopped it (and not the user). */
  byMerge: boolean
}

export class LoraMergeService extends EventEmitter {
  private readonly list_: LoraMergeJob[] = []
  private active: Active | null = null
  private busy = false
  /** Set when the app quits: a start still on its way does not begin a merge. */
  private disposed = false
  private table: TableRun | null = null
  /** Settles when the worker of every cancelled table has exited (its memory is free again). */
  private tableStopping: Promise<void> = Promise.resolve()

  constructor(private readonly d: LoraMergeServiceDeps) {
    super()
  }

  private now(): number {
    return (this.d.now ?? Date.now)()
  }

  async list(): Promise<string[]> {
    const modelsAbs = await resolveModelsDir(this.d.settings())
    return listLoras(modelsAbs)
  }

  /** A merge is starting or running (the flag is cleared after the last job event, so an event is not proof of a free service). */
  isBusy(): boolean {
    return this.busy
  }

  /** A rank table or block table is being computed (a merge that starts now would stop it). */
  isTableRunning(): boolean {
    return this.table !== null
  }

  isBlockTableRunning(): boolean {
    return this.table?.kind === 'block'
  }

  jobs(): LoraMergeJob[] {
    return this.list_.map((j) => ({ ...j })).sort((a, b) => b.createdAt - a.createdAt)
  }

  private async readInputs(
    modelsAbs: string,
    names: string[],
    check: {
      mode: LoraMergeRecipe['mode']
      rank: number
      dtype: LoraMergeRecipe['dtype']
      weights?: number[]
      blocks?: Array<Record<string, number> | null | undefined>
      noRankLimit?: boolean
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
        const header = await read(sourcePath(modelsAbs, 'lora', name))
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
    const modelsAbs = await resolveModelsDir(this.d.settings())
    const r = await this.readInputs(modelsAbs, req.names, { mode: req.mode, rank: req.rank, dtype: req.dtype, weights: req.weights, blocks: req.blocks })
    return r.check
  }

  /**
   * The share of each layer's energy kept at a few target ranks, for the LoRAs as they are weighted. Runs in the worker
   * thread (one table at a time); a merge started meanwhile stops it. Rejects when the inputs cannot be merged.
   */
  async rankTable(req: LoraRankTableRequest): Promise<LoraRankTable> {
    this.assertTableFree('rank')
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
    if (req.blocks !== undefined) {
      if (!Array.isArray(req.blocks) || req.blocks.length !== n) throw new Error('The block strengths must be given for every LoRA.')
      req.blocks.forEach((b, i) => {
        const problem = loraBlocksProblem(b)
        if (problem) throw new Error(`${req.names[i]}: ${problem}`)
      })
    }
    if (!Number.isInteger(req.rank) || req.rank < 1 || req.rank > 1024) throw new Error('The rank must be a whole number from 1 to 1024.')
    const names = req.names.map((x) => x.trim())
    const result = await this.analyse(
      { kind: 'rank', id: req.id, names, check: { mode: 'shrink', rank: req.rank, dtype: 'source', weights: req.weights, blocks: req.blocks } },
      (modelsAbs, onMessage: (m: RankTableWorkerMessage) => void) => {
        const workerReq: RankTableWorkerRequest = {
          kind: 'rankTable',
          inputs: names.map((name, i) => ({ name, path: sourcePath(modelsAbs, 'lora', name), weight: req.weights[i], ...loraBlocksField(req.blocks?.[i]) })),
          rank: req.rank
        }
        return (this.d.runRankTableWorker ?? defaultRunRankTableWorker(this.d.workerPath ?? ''))(workerReq, onMessage)
      }
    )
    if (result.type !== 'tableDone') throw new Error('The worker ended without a result.')
    return result.table
  }

  /**
   * The inner products of the LoRAs' changes per block, from which the page works out sizes and overlap. Runs in the
   * worker thread, in the same slot as the rank table; a merge started meanwhile stops it.
   */
  async blockTable(req: LoraBlockTableRequest): Promise<LoraBlockTable> {
    this.assertTableFree('block')
    const n = Array.isArray(req?.names) ? req.names.length : 0
    if (n < 1) throw new Error('Choose at least one LoRA.')
    if (n > MAX_LORA_MERGE_INPUTS) throw new Error(`At most ${MAX_LORA_MERGE_INPUTS} LoRAs can be combined at once.`)
    if (typeof req.id !== 'string' || !req.id) throw new Error('The request needs an id.')
    if (req.names.some((name) => typeof name !== 'string' || !name.trim())) throw new Error('Every LoRA needs a file name.')
    const names = req.names.map((x) => x.trim())
    const result = await this.analyse(
      // 'shrink' so one LoRA is enough; nothing is stacked, so the rank limit of a shrink does not apply.
      { kind: 'block', id: req.id, names, check: { mode: 'shrink', rank: 1, dtype: 'source', noRankLimit: true } },
      (modelsAbs, onMessage: (m: BlockTableWorkerMessage) => void) => {
        const workerReq: BlockTableWorkerRequest = { kind: 'blockTable', inputs: names.map((name) => ({ name, path: sourcePath(modelsAbs, 'lora', name) })) }
        return (this.d.runBlockTableWorker ?? defaultRunBlockTableWorker(this.d.workerPath ?? ''))(workerReq, onMessage)
      }
    )
    if (result.type !== 'blockTableDone') throw new Error('The worker ended without a result.')
    return result.table
  }

  private assertTableFree(kind: TableKind): void {
    if (this.disposed) throw new Error('The app is closing.')
    if (this.table) {
      const running = this.table.kind === 'rank' ? 'rank table' : 'block table'
      throw new Error(this.table.kind === kind ? `A ${running} is already being computed.` : `The ${running} is being computed. Wait for it to finish or cancel it.`)
    }
    if (this.busy) throw new Error('A LoRA merge is running. Wait for it to finish.')
  }

  /** Takes the table slot, checks the inputs, runs the worker and returns its last message (never 'error'). */
  private async analyse<M extends RankTableWorkerMessage | BlockTableWorkerMessage>(
    job: { kind: TableKind; id: string; names: string[]; check: Parameters<LoraMergeService['readInputs']>[2] },
    spawn: (modelsAbs: string, onMessage: (m: M) => void) => WorkerHandle<M>
  ): Promise<Exclude<M, { type: 'error' } | { type: 'progress' }>> {
    const run: TableRun = { kind: job.kind, handle: null, cancelled: false, byMerge: false }
    this.table = run
    const event = job.kind === 'rank' ? 'tableProgress' : 'blockTableProgress'
    const cancelled = (): Error =>
      Object.assign(new Error(run.byMerge && run.kind === 'block' ? 'A LoRA merge started, so the calculation was stopped.' : 'The calculation was cancelled.'), {
        name: 'AbortError'
      })
    try {
      // A table stopped just before still holds its memory until its worker has exited.
      await this.waitTableStopped()
      if (run.cancelled || this.disposed) throw cancelled()
      const s = this.d.settings()
      const modelsAbs = await resolveModelsDir(s)
      if (run.cancelled || this.disposed) throw cancelled()
      const { check } = await this.readInputs(modelsAbs, job.names, job.check, () => run.cancelled || this.disposed)
      // A cancelled run always ends cancelled, whatever the headers it did read say.
      if (run.cancelled || this.disposed) throw cancelled()
      if (check.problems.length) throw new Error(check.problems.join(' '))
      let lastEmit = 0
      const throttle = this.d.progressMs ?? 200
      const handle = spawn(modelsAbs, (m) => {
        if (m.type !== 'progress' || run.cancelled || this.table !== run) return
        const t = this.now()
        if (m.done >= m.total || t - lastEmit >= throttle) {
          lastEmit = t
          this.emit(event, { id: job.id, done: m.done, total: m.total })
        }
      })
      run.handle = handle
      const result = await handle.done
      if (run.cancelled) throw cancelled()
      if (result.type === 'error') throw new Error((result as { message: string }).message)
      return result as Exclude<M, { type: 'error' } | { type: 'progress' }>
    } finally {
      if (this.table === run) this.table = null
    }
  }

  /**
   * Stops the rank table being computed; true when there was one. Its rankTable() call rejects. The slot is free at
   * once (a new table may be asked for); the stopped worker is waited for by waitTableStopped().
   */
  cancelRankTable(): boolean {
    return this.table?.kind === 'rank' && this.cancelTable()
  }

  /** Like cancelRankTable, for the block table. */
  cancelBlockTable(): boolean {
    return this.table?.kind === 'block' && this.cancelTable()
  }

  private cancelTable(byMerge = false): boolean {
    const run = this.table
    if (!run) return false
    run.cancelled = true
    run.byMerge = byMerge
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
    // One LoRA is enough to shrink; kept at every rank it would be a copy of the input, unless a block strength changes it
    // (whether it has such a block is seen when its header is read).
    if (n < 2 && recipe.mode === 'concat' && !loraBlocksField(recipe.inputs[0]?.blocks).blocks) return ONE_LORA_EXACT_PROBLEM
    if (n > MAX_LORA_MERGE_INPUTS) return `At most ${MAX_LORA_MERGE_INPUTS} LoRAs can be merged at once.`
    for (const i of recipe.inputs) {
      if (typeof i.name !== 'string' || !i.name.trim()) return 'Every LoRA needs a file name.'
      if (typeof i.weight !== 'number' || !Number.isFinite(i.weight) || i.weight < -10 || i.weight > 10) {
        return `The weight of "${i.name}" must be a number from -10 to 10.`
      }
      const blocks = loraBlocksProblem(i.blocks)
      if (blocks) return `${i.name}: ${blocks}`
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
      // A table in progress would compete for memory and the CPU; the merge goes first, once the table's worker
      // has exited.
      this.cancelTable(true)
      await this.waitTableStopped()
      const stemRaw = recipeIn.outputName.trim()
      const stem = sanitizeOutputName(stemRaw)
      // sanitizeOutputName falls back to "merged" for an empty result; a name with no letter or digit is refused instead.
      if (!/[A-Za-z0-9]/.test(stemRaw)) throw new Error('The name has no usable letters or digits.')
      const recipe: LoraMergeRecipe = {
        inputs: recipeIn.inputs.map((i) => ({ name: i.name.trim(), weight: i.weight, ...loraBlocksField(i.blocks) })),
        mode: recipeIn.mode,
        rank: recipeIn.rank,
        dtype: recipeIn.dtype,
        outputName: stem
      }
      // A name Windows cannot use as a file name (CON, NUL, ...) is refused before anything is started.
      const nameProblem = namePartProblem(`${stem}.safetensors`)
      if (nameProblem) throw new Error(`The name "${stem}" cannot be used as a file name: ${nameProblem}.`)
      const s = this.d.settings()
      const modelsAbs = await resolveModelsDir(s)
      const { check, headers } = await this.readInputs(
        modelsAbs,
        recipe.inputs.map((i) => i.name),
        { mode: recipe.mode, rank: recipe.rank, dtype: recipe.dtype, weights: recipe.inputs.map((i) => i.weight), blocks: recipe.inputs.map((i) => i.blocks) }
      )
      if (check.problems.length) throw new Error(check.problems.join(' '))
      const staging = await resolveStagingDir(s.baseDir)
      if (this.disposed) throw new Error('The app is closing.')
      const id = (this.d.newId ?? (() => `lora-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`))()
      const jobDir = win32.join(staging, id)
      const outPath = win32.join(jobDir, `${stem}.safetensors`)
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
        jobDir,
        files: [outPath, `${outPath}.recipe.json`],
        left: new Leftovers(this.d.log)
      }
      this.active = active
      this.list_.push(job)
      this.emitJob(job)
      active.finished = this.run(active, {
        modelsAbs,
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

  /** Waits (a few seconds at most) until the worker thread has exited, so it holds none of the job's files any more. */
  private async workerExited(handle: WorkerHandle | null): Promise<void> {
    if (!handle?.exited) return
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([
      handle.exited.catch(() => undefined),
      new Promise<void>((r) => {
        timer = setTimeout(r, this.d.disposeWaitMs ?? 10_000)
        timer.unref?.()
      })
    ])
    clearTimeout(timer)
  }

  /**
   * Removes this job's two files and its (then empty) folder; a locked file is retried for a few seconds. Only a file or
   * folder that is already gone is silent: anything else that stays is logged and returned as one sentence naming it
   * (null when nothing is left).
   */
  private async cleanup(a: Active): Promise<string | null> {
    await this.workerExited(a.handle)
    const unlinkFile = this.d.unlinkFile ?? ((p: string) => unlinkWithRetry(p))
    for (const f of a.files) await a.left.attempt(f, () => unlinkFile(f))
    // A file that stays keeps its folder from being removed: the file is named, not the folder as well.
    if (!a.left.any) await this.removeJobDir(a)
    return a.left.sentence()
  }

  private async removeJobDir(a: Active): Promise<void> {
    const removeDir = this.d.removeDir ?? ((p: string) => rmdirWithRetry(p))
    await a.left.attempt(a.jobDir, () => removeDir(a.jobDir))
  }

  private async fail(a: Active, message: string): Promise<void> {
    const note = await this.cleanup(a)
    a.job.status = 'error'
    a.job.error = withNote(message, note)
    a.job.finishedAt = this.now()
    this.emitJob(a.job)
  }

  private async run(
    a: Active,
    ctx: { modelsAbs: string; outPath: string; headerShas: Array<string | null> }
  ): Promise<void> {
    const { job } = a
    const makeDir = this.d.makeDir ?? (async (p: string) => void (await fs.mkdir(p, { recursive: true })))
    // Set once the merged file is complete and until it has been moved into loras/: a failure then keeps it in the staging folder.
    let keepStaged = false
    try {
      // The staging folder exists already (resolveStagingDir made `lora-merge`); the job folder is made here.
      await makeDir(a.jobDir)
      if (a.cancelled) {
        await this.cleanup(a)
        return
      }
      const req: LoraWorkerRequest = {
        inputs: job.recipe.inputs.map((i) => ({
          name: i.name,
          path: sourcePath(ctx.modelsAbs, 'lora', i.name),
          weight: i.weight,
          ...loraBlocksField(i.blocks)
        })),
        recipe: job.recipe,
        outPath: ctx.outPath,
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
      // The worker thread must have let go of its files before they are moved or deleted (Windows refuses otherwise).
      await this.workerExited(a.handle)
      if (a.cancelled) return
      if (result.type === 'progress') throw new Error('The merge worker ended without a result.')
      if (result.type === 'error') throw new Error(result.message)

      // From here on the merged file is complete: whatever fails next (the recipe file, the move) keeps it, and the
      // message says where it is. Only a successful move gives the staging folder up again.
      keepStaged = true
      job.status = 'saving'
      job.progress = null
      this.emitJob(job)
      const record = this.recordFrom(result.metadata, job.recipe, ctx.headerShas)
      const sidecar = a.files[1]
      try {
        await (this.d.writeText ?? ((p, t) => fs.writeFile(p, t, 'utf8')))(sidecar, JSON.stringify(record, null, 2) + '\n')
      } catch (e) {
        throw new Error(`The recipe file could not be written (${(e as Error).message}). The merged LoRA was kept at ${ctx.outPath}.`)
      }
      const lorasDir = win32.join(ctx.modelsAbs, 'loras')
      let moved: Awaited<ReturnType<typeof moveNoOverwrite>>
      try {
        moved = await (this.d.moveFile ?? moveNoOverwrite)(ctx.outPath, win32.join(lorasDir, 'merged'))
      } catch (e) {
        // Any failed move (a full disk, a name taken meanwhile) keeps the finished merge in the staging folder.
        if (e instanceof MoveUnfinishedError) throw e
        throw new Error(`${(e as Error).message} The merged LoRA was kept at ${ctx.outPath}.`)
      }
      // Moved: the staging folder is only leftovers now.
      keepStaged = false
      // Empty now (both files moved); rmdir only, so a folder that still holds anything is left alone (and named below).
      await this.removeJobDir(a)
      const loraName = await this.nameInLoras(lorasDir, moved.path)
      // What the move or the cleanup left behind is said in the verify message, so it is never a silent leak.
      const notes = [moved.sourceKept, moved.leftover, sidecarKeptNote(moved), a.left.sentence()].filter((n): n is string => !!n)
      // A verify with ok=false still moves the file: the user may want it anyway. The job is "done" and the UI warns.
      job.output = {
        // The stored field keeps its old name for this release; it holds a Windows path now.
        wslPath: moved.path,
        loraName,
        sizeBytes: result.sizeBytes,
        modules: result.modules,
        rank: result.rank,
        energyKept: result.energyKept,
        verify: notes.length ? { ...result.verify, message: [result.verify.message, ...notes].join(' ') } : result.verify,
        sidecarPath: moved.sidecar
      }
      job.status = 'done'
      job.finishedAt = this.now()
      this.emitJob(job)
    } catch (e) {
      if (a.cancelled) return
      if (keepStaged) {
        // The finished file (and its sidecar) stay in the staging folder: never delete them after a failed recipe write or move.
        a.job.status = 'error'
        const message = (e as Error).message || 'The merge failed.'
        a.job.error = message.includes(ctx.outPath) ? message : withNote(message, `The merged LoRA was kept at ${ctx.outPath}.`)
        a.job.finishedAt = this.now()
        this.emitJob(a.job)
        return
      }
      await this.fail(a, (e as Error).message || 'The merge failed.')
    }
  }

  /** The name ComfyUI lists the moved file by (`merged/x.safetensors`): its path below the loras folder, with "/". */
  private async nameInLoras(lorasDir: string, movedPath: string): Promise<string> {
    // moveNoOverwrite reports the real path, so the loras folder is resolved the same way (it may be a junction).
    const base = await fs.realpath(lorasDir).catch(() => lorasDir)
    const rel = win32.relative(base, movedPath)
    if (rel && !rel.startsWith('..') && !win32.isAbsolute(rel)) return rel.split('\\').join('/')
    return `merged/${win32.basename(movedPath)}`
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
    // Let a stopping worker release its files (cleanup waits for its exit), then remove only this job's partial output.
    await a.handle?.done.catch(() => undefined)
    const note = await this.cleanup(a)
    a.job.status = 'cancelled'
    // A cancelled job has no error; only a file that could not be removed is said.
    if (note) a.job.error = note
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
    this.cancelTable()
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
    // partial file hangs.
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
