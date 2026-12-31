// The batch API other apps use (GET/POST /v1/re/sets, /v1/re/batches): task sets from the kit's generator and practice
// batch runs of the pool, so RulZ LLM Trainer can score a model with and without a LoRA adapter on the same tasks.
// The HTTP layer (apiServer.ts) checks who may call and the JSON body; this checks and does what the call asks. Every
// failure that is the caller's to fix is a BatchApiError with the HTTP status to answer.
import { batchAdapters, cleanBatchOptions, isFinished, summarize, type BatchRun, type BatchStop } from '@shared/batch'
import type { BatchStartRequest } from '@shared/ipc'
import { DEFAULT_BATCH_TARGET } from '@shared/remote'
import type { AdapterEntry, ModelEntry, RePracticeInfo, ReGenerateProgress, ReGenerateRequest } from '@shared/types'
import { resolveModel } from '../server/helpers'
import { choiceNames, cleanOverride } from './adapterOverride'
import { validateGenerate } from './generate'

export class BatchApiError extends Error {
  constructor(
    readonly status: 400 | 404 | 409,
    message: string
  ) {
    super(message)
  }
}

/** One task set as the API lists it. */
export interface ApiSet {
  id: string
  label: string
  count: number
  families: string[]
  seed: number | null
  created: string | null
}

/** A set generation started over the API (GET /v1/re/sets/{id} with the job's id). */
export interface SetJob {
  object: 're.set.job'
  id: string
  status: 'running' | 'done' | 'error'
  label: string
  seed: number
  perFamily: number
  families: string[]
  progress: { done: number; total: number }
  /** The new set's id once the job is done (use it as setId). */
  setId?: string
  error?: string
}

export interface ReBatchApi {
  listSets(): Promise<{ object: 'list'; data: ApiSet[]; error?: string }>
  startSet(body: Record<string, unknown>): Promise<{ id: string }>
  getSet(id: string): Promise<SetJob | ({ object: 're.set'; status: 'done'; setId: string } & ApiSet)>
  /** `signal`: aborted when the caller goes away; a run that begins after that is stopped at once. */
  startBatch(body: Record<string, unknown>, signal?: AbortSignal): Promise<{ id: string }>
  getBatch(id: string): Promise<Record<string, unknown>>
  listBatches(): Promise<Record<string, unknown>>
  stopBatch(id: string, body: Record<string, unknown>): Promise<{ id: string; stopping: BatchStop }>
}

/** What the service needs of the pool: a PracticePool satisfies it. */
export interface BatchPool {
  readonly busy: boolean
  /** A run is starting (its model loading) right now. */
  readonly isStarting: boolean
  readonly activeId: string | null
  /** The stop asked for on the run in progress, if any. */
  readonly stopping: BatchStop | null
  readonly lastRun: BatchRun | null
  /** Resolves when the run in progress (if any) has ended, been saved and settled. */
  whenIdle(): Promise<void>
  start(req: BatchStartRequest): Promise<BatchRun>
  stop(mode: BatchStop): void
}

export interface BatchApiDeps {
  /** The kit folder saved in the settings. */
  kitDir(): string
  practice(kitDir: string): Promise<RePracticeInfo>
  generator: {
    readonly running: boolean
    listFamilies(kitDir: string): Promise<string[]>
    generate(kitDir: string, req: ReGenerateRequest, onProgress: (p: ReGenerateProgress) => void): Promise<{ setId: string }>
  }
  pool: BatchPool
  store: { get(id: string): Promise<BatchRun | undefined>; list(): Promise<BatchRun[]> }
  models(): ModelEntry[]
  adapters(): AdapterEntry[]
  /** The kit's sets changed (a generation finished): tell the window. */
  changed(): void
  uid(): string
}

/** Finished set jobs kept for GET /v1/re/sets/{id}. */
const MAX_JOBS = 20
/** Runs a list call shows. */
const MAX_LIST = 50

const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const SAFE_ID = /^[\w-]{1,80}$/

const asSet = (s: RePracticeInfo['sets'][number]): ApiSet => ({
  id: s.id,
  label: s.label,
  count: s.count,
  families: s.families,
  seed: s.seed ?? null,
  created: s.created ?? null
})

export class ReBatchService implements ReBatchApi {
  private jobs = new Map<string, SetJob>()
  /** A set request has passed the checks and has not yet handed over to the generator (which then reports running). */
  private settingUp = false

  constructor(private readonly deps: BatchApiDeps) {}

  // ---------- sets ----------

  async listSets(): ReturnType<ReBatchApi['listSets']> {
    const info = await this.deps.practice(this.deps.kitDir())
    return { object: 'list', data: info.sets.map(asSet), ...(info.error ? { error: info.error } : {}) }
  }

  async startSet(body: Record<string, unknown>): Promise<{ id: string }> {
    const gen = this.deps.generator
    // The slot is taken before the first await: two requests cannot both pass the check while the families are listed.
    if (gen.running || this.settingUp) throw new BatchApiError(409, 'A set is already being generated.')
    this.settingUp = true
    try {
      return await this.startSetChecked(body)
    } finally {
      this.settingUp = false
    }
  }

  private async startSetChecked(body: Record<string, unknown>): Promise<{ id: string }> {
    const gen = this.deps.generator
    const kitDir = this.deps.kitDir()
    if (!kitDir.trim()) throw new BatchApiError(409, 'No practice kit folder is set in RulZ LLM Suite (RE settings).')
    let known: string[]
    try {
      known = await gen.listFamilies(kitDir)
    } catch (e) {
      throw new BatchApiError(409, errText(e))
    }
    const families = body.families === undefined || body.families === null ? known : body.families
    let checked
    try {
      checked = validateGenerate(
        {
          label: body.label as string,
          perFamily: body.perFamily as number,
          families: families as string[],
          ...(body.seed === undefined || body.seed === null ? {} : { seed: body.seed as number })
        },
        known
      )
    } catch (e) {
      throw new BatchApiError(400, errText(e))
    }
    const job: SetJob = {
      object: 're.set.job',
      id: this.deps.uid(),
      status: 'running',
      label: checked.label,
      seed: checked.seed,
      perFamily: checked.perFamily,
      families: checked.families,
      progress: { done: 0, total: 0 }
    }
    this.jobs.set(job.id, job)
    // Oldest finished jobs go first; a running one is never dropped.
    for (const [id, j] of this.jobs) {
      if (this.jobs.size <= MAX_JOBS) break
      if (j.status !== 'running') this.jobs.delete(id)
    }
    // The checked values (with the seed fixed) are what the generator runs, so the job reports the seed it used.
    void gen.generate(kitDir, { label: checked.label, perFamily: checked.perFamily, families: checked.families, seed: checked.seed }, (p) => {
      job.progress = { done: p.done, total: p.total }
    }).then(
      ({ setId }) => {
        job.status = 'done'
        job.setId = setId
        try {
          this.deps.changed()
        } catch {
          // the window is not the job's business
        }
      },
      (e) => {
        job.status = 'error'
        job.error = errText(e)
      }
    )
    return { id: job.id }
  }

  async getSet(id: string): ReturnType<ReBatchApi['getSet']> {
    const job = this.jobs.get(id)
    if (job) return { ...job, progress: { ...job.progress } }
    const set = (await this.deps.practice(this.deps.kitDir())).sets.find((s) => s.id === id)
    if (!set) throw new BatchApiError(404, 'No such task set or set job.')
    return { object: 're.set', status: 'done', setId: set.id, ...asSet(set) }
  }

  // ---------- batch runs ----------

  async startBatch(body: Record<string, unknown>, signal?: AbortSignal): Promise<{ id: string }> {
    const str = (v: unknown, what: string, max: number): string => {
      if (typeof v !== 'string' || !v.trim() || v.length > max) throw new BatchApiError(400, `${what} must be a non-empty string of at most ${max} characters.`)
      return v.trim()
    }
    const label = str(body.label, 'label', 80)
    const setId = str(body.setId, 'setId', 40)
    const modelRef = str(body.modelId, 'modelId', 500)

    const model = resolveModel(this.deps.models(), modelRef)
    if (!model) throw new BatchApiError(404, `Model "${modelRef.slice(0, 120)}" was not found. GET /v1/models lists the ids.`)
    if (model.cloud || model.remote) throw new BatchApiError(409, `${model.name} does not run on this PC. API batch runs use models of this PC only.`)

    // The adapters are a per-run override: names from this model's adapter_choices, never a path.
    const override = cleanOverride(body.adapters, choiceNames(model, this.deps.adapters()))
    if (!override.ok) throw new BatchApiError(400, override.error)

    const o = body.options
    if (o !== undefined && o !== null && (typeof o !== 'object' || Array.isArray(o))) throw new BatchApiError(400, 'options must be an object.')
    const opts = (o ?? {}) as Record<string, unknown>
    const wantInt = (key: string, min: number, max: number): void => {
      const v = opts[key]
      if (v !== undefined && (typeof v !== 'number' || !Number.isInteger(v) || v < min || v > max)) throw new BatchApiError(400, `options.${key} must be a whole number from ${min} to ${max}.`)
    }
    wantInt('maxTasks', 0, 100000)
    wantInt('attempts', 1, 10)
    wantInt('minutesPerTask', 0, 1440)
    if (opts.family !== undefined && typeof opts.family !== 'string') throw new BatchApiError(400, 'options.family must be a string.')
    if (opts.skills !== undefined && typeof opts.skills !== 'boolean') throw new BatchApiError(400, 'options.skills must be true or false.')
    if (opts.triage !== undefined && typeof opts.triage !== 'boolean') throw new BatchApiError(400, 'options.triage must be true or false.')
    // Both arms of a comparison share one model id, and solved history is keyed by the model's name alone (modelKey), so
    // "only unsolved" would hide from the second arm what the first one solved. Always off.
    const options = cleanBatchOptions({ ...opts, onlyUnsolved: false } as Parameters<typeof cleanBatchOptions>[0])

    // A run reads as done a moment before the pool is free (its last save, the model's adapters being settled): a client
    // that starts its next run the moment the last one is done must not be refused for that.
    // Another start that is loading its model is a refusal, not something to wait for.
    if (this.deps.pool.busy && this.deps.pool.activeId === null && !this.deps.pool.isStarting) await this.deps.pool.whenIdle()
    if (this.deps.pool.busy) throw new BatchApiError(409, 'A batch run is already running. Wait for it or stop it first.')
    const kitDir = this.deps.kitDir()
    if (!kitDir.trim()) throw new BatchApiError(409, 'No practice kit folder is set in RulZ LLM Suite (RE settings).')
    const info = await this.deps.practice(kitDir)
    if (!info.sets.length) throw new BatchApiError(409, info.error ?? `The kit folder ${kitDir} has no task sets.`)
    if (!info.sets.some((s) => s.id === setId)) throw new BatchApiError(404, `The kit has no task set "${setId.slice(0, 40)}". GET /v1/re/sets lists them.`)
    const tasks = info.tasks.filter((t) => t.set === setId)
    if (!tasks.length) throw new BatchApiError(400, 'No practice tasks match this selection.')

    try {
      const run = await this.deps.pool.start({
        tasks,
        options,
        label,
        kitDir,
        modelId: model.id,
        solved: [],
        target: { ...DEFAULT_BATCH_TARGET, hosts: [{ kind: 'local' }] },
        api: { setId, adapters: override.adapters }
      })
      // The caller left while the model loaded: nobody can stop this run by its id, so it is stopped now.
      if (signal?.aborted) {
        this.deps.pool.stop('now')
        throw new BatchApiError(409, 'The caller went away while the model loaded; the run was stopped.')
      }
      return { id: run.id }
    } catch (e) {
      if (e instanceof BatchApiError) throw e
      // Whatever the pool refuses (busy, no model, a load that failed) is a state the caller can fix and try again.
      throw new BatchApiError(/^No practice tasks match/.test(errText(e)) ? 400 : 409, errText(e))
    }
  }

  /** The run live from the pool while it is the pool's, else as saved. */
  private async runOf(id: string): Promise<BatchRun | undefined> {
    if (!SAFE_ID.test(id)) throw new BatchApiError(400, 'Batch run ids are 1-80 letters, digits, _ or -.')
    const live = this.deps.pool.lastRun
    return live && live.id === id ? live : this.deps.store.get(id)
  }

  async getBatch(id: string): Promise<Record<string, unknown>> {
    const run = await this.runOf(id)
    if (!run) throw new BatchApiError(404, 'No such batch run.')
    const summary = summarize(run)
    return {
      object: 're.batch',
      id: run.id,
      label: run.label,
      status: run.status,
      stopping: this.deps.pool.activeId === run.id ? this.deps.pool.stopping : null,
      ...(run.stopReason ? { stopReason: run.stopReason } : {}),
      source: run.source ?? 'window',
      createdAt: run.createdAt,
      ...(run.finishedAt !== undefined ? { finishedAt: run.finishedAt } : {}),
      adapters: batchAdapters(run.adapters) ?? [],
      modelId: run.modelId,
      modelName: run.modelName,
      contextLength: run.contextLength,
      maxToolRounds: run.maxToolRounds,
      setId: run.setId ?? null,
      options: run.options,
      items: { total: summary.total, finished: summary.finished },
      summary,
      tasks: run.items.map((i) => ({
        taskId: i.taskId,
        family: i.family,
        tier: i.tier,
        attempt: i.attempt,
        status: i.status,
        finished: isFinished(i.status),
        ...(i.answer !== undefined ? { answer: i.answer } : {}),
        ...(i.error !== undefined ? { error: i.error } : {}),
        ...(i.ms !== undefined ? { ms: i.ms } : {}),
        ...(i.toolRounds !== undefined ? { toolRounds: i.toolRounds } : {}),
        ...(i.promptTokens !== undefined ? { promptTokens: i.promptTokens } : {}),
        ...(i.outputTokens !== undefined ? { outputTokens: i.outputTokens } : {})
      }))
    }
  }

  async listBatches(): Promise<Record<string, unknown>> {
    const live = this.deps.pool.lastRun
    const runs = (await this.deps.store.list()).filter((r) => !live || r.id !== live.id)
    if (live) runs.unshift(live)
    runs.sort((a, b) => b.createdAt - a.createdAt)
    return {
      object: 'list',
      active: this.deps.pool.activeId,
      data: runs.slice(0, MAX_LIST).map((r) => {
        const s = summarize(r)
        return {
          id: r.id,
          label: r.label,
          status: r.status,
          source: r.source ?? 'window',
          createdAt: r.createdAt,
          modelName: r.modelName,
          setId: r.setId ?? null,
          adapters: batchAdapters(r.adapters) ?? [],
          items: { total: s.total, finished: s.finished },
          score: { solved: s.solved, scored: s.scored, rate: s.rate }
        }
      })
    }
  }

  async stopBatch(id: string, body: Record<string, unknown>): Promise<{ id: string; stopping: BatchStop }> {
    const mode = body.mode === undefined ? 'after' : body.mode
    if (mode !== 'after' && mode !== 'now') throw new BatchApiError(400, 'Stop how? mode must be "after" or "now".')
    if (!SAFE_ID.test(id)) throw new BatchApiError(400, 'Batch run ids are 1-80 letters, digits, _ or -.')
    if (this.deps.pool.activeId !== id) {
      if (await this.runOf(id)) throw new BatchApiError(409, 'That batch run is not running.')
      throw new BatchApiError(404, 'No such batch run.')
    }
    this.deps.pool.stop(mode)
    return { id, stopping: mode }
  }
}
