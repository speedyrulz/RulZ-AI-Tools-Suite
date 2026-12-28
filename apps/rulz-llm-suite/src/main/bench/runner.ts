// Load-settings benchmark runner: loads a model once per combination of settings, measures speed and VRAM
// with the same prompts each time (one per kind of text the model writes), and records the numbers. Several models
// run as a queue of ordinary runs under one hold of the model gate. Everything it touches is injected so tests can stub it.
import { randomUUID } from 'node:crypto'
import {
  BENCH_KIND_NAMES,
  BENCH_KIND_SAMPLING,
  BENCH_TEXT_KINDS,
  ESTIMATE_VERSION,
  benchBuildLabels,
  benchRequestProblem,
  benchSeriesProblem,
  buildNameFor,
  comboConfig,
  expandCombos,
  headlineOf,
  kindResult,
  median,
  NO_KINDS_ERROR,
  SKIP_ESTIMATE_ERROR,
  type BenchActive,
  type BenchCombo,
  type BenchGpuPeak,
  type BenchKindResult,
  type BenchmarkRequest,
  type BenchmarkRun,
  type BenchResult,
  type BenchSeries,
  type BenchSeriesRequest,
  type BenchTextKind
} from '@shared/benchmark'
import type { EngineBuildChoice, GpuStat, LoadConfig, LoadedInstance, MemoryEstimate, ModelEntry, SidecarFile } from '@shared/types'
import type { ModelGateLike } from '../modelGate'
import { benchPadding, chatMessages, frameFromTemplate, kindFrame, plainChatFrame, type BenchFrame } from './text'

/** Wait after an unload before reading the baseline, so the previous model's memory is released. */
const SETTLE_MS = 1500
const SAMPLE_INTERVAL_MS = 500
const REQUEST_TIMEOUT_MS = 10 * 60 * 1000
const TOKENIZE_TIMEOUT_MS = 60 * 1000
const STOP_POLL_MS = 200
const WARMUP_TOKENS = 8

export interface BenchInstances {
  load(modelId: string, config: LoadConfig | null, host?: undefined, refuse?: undefined, opts?: { noDiskCache?: boolean }): Promise<LoadedInstance>
  getLog?(instanceId: string): string[]
  unload(instanceId: string): Promise<void>
  /** Only what runs on this PC: a benchmark must never unload a model on a rental. */
  unloadAllLocal(): Promise<void>
  acquire(instanceId: string): () => void
  baseUrl(instance: LoadedInstance): string
}

export interface BenchRunStore {
  save(run: BenchmarkRun): Promise<void>
}

export interface BenchEnded {
  /** The runs that were made, in order. */
  runs: BenchmarkRun[]
  /** How many models were asked for. */
  models: number
  stopped: boolean
}

export interface BenchDeps {
  instances: BenchInstances
  getModel: (id: string) => ModelEntry | undefined
  estimate: (model: ModelEntry, cfg: LoadConfig) => MemoryEstimate | null
  rawEstimate?: (model: ModelEntry, cfg: LoadConfig) => MemoryEstimate | null
  draftFor: (model: ModelEntry, cfg: LoadConfig) => SidecarFile | undefined
  /** One reading of every GPU's memory (nvidia-smi); [] when there is none. */
  sampleGpus: () => Promise<GpuStat[]>
  engineVersion: () => Promise<string | undefined>
  /**
   * The llama.cpp builds a model can be pinned to, as the load form's picker lists them (the engine:builds channel). A run may
   * only vary the build among these; without it the build cannot be varied and the version of a pinned base build is not known.
   */
  engineBuilds?: () => Promise<EngineBuildChoice[]>
  onChange: (run: BenchmarkRun) => void
  /** The benchmark in progress changed: started, on to the next model, or over (null). */
  onActive?: (active: BenchActive | null) => void
  /** The benchmark is over, once for a whole queue and however it ended. For notifications only. */
  onEnded?: (e: BenchEnded) => void
  store: BenchRunStore
  /** The one model gate (src/main/modelGate.ts): held as `bench:` from the start to the end of a run, or of a whole queue. */
  gate?: ModelGateLike
  fetch?: typeof fetch
  sleep?: (ms: number) => Promise<void>
  now?: () => number
  settleMs?: number
  sampleIntervalMs?: number
  requestTimeoutMs?: number
  tokenizeTimeoutMs?: number
}

class StopSignal extends Error {
  constructor() {
    super('Stopped')
  }
}

interface Measurement {
  ttftMs: number
  promptTps: number
  genTps: number
  /** Drafted tokens accepted / drafted in this request; null when it drafted nothing. */
  acceptance: number | null
}

/** A kind's text around the padding, as token ids of the loaded model's tokenizer. */
interface TokenFrame {
  before: number[]
  after: number[]
}

/** One model's turn: what was asked, and the model as it was when the request was checked. */
interface Planned {
  req: BenchmarkRequest
  model: ModelEntry
  series?: BenchSeries
}

const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e))

/** A build by its folder, for comparing: the same folder may be written in another case or with spaces around it. */
const buildKey = (dir: string): string => dir.trim().toLowerCase()

const OPTION_LEFT_OUT = /^\[option skipped\]\s+(Automatic GPU cache|Faster repeated text):\s*(.+)$/

/**
 * The options this combination was meant to measure and the load left out (it writes a line for each into the server log), as
 * a sentence for a skipped combination; '' when it got them. An option only the base settings ask for does not count: the
 * model would load without it in normal use too, so the other settings are still measured.
 */
export function leftOutOptions(log: string[] | undefined, combo: BenchCombo): string {
  const left = (log ?? []).flatMap((l) => {
    const m = OPTION_LEFT_OUT.exec(l.trim())
    const measured = m && (m[1] === 'Automatic GPU cache' ? combo.cpuMoe === 'cache' : combo.ngramSuffix === true)
    return measured ? [`${m[1]} was left out (${m[2].trim().replace(/\.$/, '')})`] : []
  })
  return left.length ? `Skipped: ${left.join(' and ')}, so this combination was not measured as asked.` : ''
}

/** Reads GPU memory during one combination: the baseline before loading, then the highest use seen. */
class VramMeter {
  private baseline = new Map<number, { name: string; used: number; free: number }>()
  private peak = new Map<number, number>()
  private timer: ReturnType<typeof setInterval> | null = null
  /** The newest reading still being taken; readings run one after another. */
  private inflight: Promise<void> | null = null

  constructor(
    private readonly sample: () => Promise<GpuStat[]>,
    private readonly intervalMs: number
  ) {}

  async begin(): Promise<void> {
    const gpus = await this.sample().catch(() => [] as GpuStat[])
    for (const g of gpus) {
      this.baseline.set(g.index, { name: g.name, used: g.memUsedMiB, free: g.memTotalMiB - g.memUsedMiB })
      this.peak.set(g.index, g.memUsedMiB)
    }
    // A timer reading is skipped while another is still running.
    this.timer = setInterval(() => {
      if (!this.inflight) void this.tick()
    }, this.intervalMs)
  }

  /** Takes one reading (after any reading still running); used at the key moments and by the timer. */
  tick(): Promise<void> {
    const take = async (): Promise<void> => {
      try {
        for (const g of await this.sample()) {
          const prev = this.peak.get(g.index)
          if (prev !== undefined && g.memUsedMiB > prev) this.peak.set(g.index, g.memUsedMiB)
        }
      } catch {
        // a missed reading only lowers the peak
      }
    }
    const p: Promise<void> = (this.inflight ?? Promise.resolve()).then(take).finally(() => {
      if (this.inflight === p) this.inflight = null
    })
    this.inflight = p
    return p
  }

  async end(): Promise<{ peakVramMiB: number | null; perGpu: BenchGpuPeak[] }> {
    if (this.timer) clearInterval(this.timer)
    this.timer = null
    await this.tick()
    if (!this.baseline.size) return { peakVramMiB: null, perGpu: [] }
    const perGpu: BenchGpuPeak[] = [...this.baseline.entries()]
      .sort((a, b) => a[0] - b[0])
      .map(([index, b]) => ({ index, name: b.name, peakMiB: Math.max(0, (this.peak.get(index) ?? b.used) - b.used) }))
    return { peakVramMiB: perGpu.reduce((s, g) => s + g.peakMiB, 0), perGpu }
  }

  baselineFree(): { index: number; freeMiB: number }[] {
    return [...this.baseline].map(([index, g]) => ({ index, freeMiB: g.free }))
  }

  cancel(): void {
    if (this.timer) clearInterval(this.timer)
    this.timer = null
  }
}

export class BenchmarkRunner {
  /** Set from Start until the last model is unloaded, also between two models of a queue. */
  private active: BenchActive | null = null
  private stopping = false
  private ctrl: AbortController | null = null
  private loopDone: Promise<void> = Promise.resolve()
  /**
   * The parts of the prompts, tokenized once per run (one model): every combination loads the same model, so they are the same for
   * all of them, and every combination is measured with exactly the same prompts.
   */
  private padding: number[] | null = null
  private frames = new Map<BenchTextKind, TokenFrame>()
  /** Version of each llama.cpp build the run knows (by buildKey; '' = the app's engine); null = the build did not say. */
  private versions = new Map<string, string | null>()
  /** The reason the latest save failed, if any; reported on the run when it ends. */
  private saveError: string | null = null

  constructor(private readonly deps: BenchDeps) {}

  /** Whether a benchmark is active: the one check for "is a benchmark running" in main. True between two models of a queue. */
  isRunning(): boolean {
    return this.active !== null
  }

  activeNow(): BenchActive | null {
    return this.active && { ...this.active, modelIds: [...this.active.modelIds] }
  }

  private setActive(active: BenchActive | null): void {
    this.active = active
    try {
      this.deps.onActive?.(this.activeNow())
    } catch {
      // a broadcast problem must not stop the benchmark
    }
  }

  private now(): number {
    return (this.deps.now ?? Date.now)()
  }

  private sleep(ms: number): Promise<void> {
    return (this.deps.sleep ?? ((n) => new Promise<void>((r) => setTimeout(r, n))))(ms)
  }

  /** Benchmarks one model. */
  async start(req: BenchmarkRequest): Promise<BenchmarkRun> {
    if (this.active) throw new Error('A benchmark is already running.')
    return this.begin([{ req, model: this.validate(req) }])
  }

  /** Benchmarks several models one after another; returns the first run. Every request is checked before anything is unloaded. */
  async startSeries(req: BenchSeriesRequest): Promise<BenchmarkRun> {
    if (this.active) throw new Error('A benchmark is already running.')
    const problem = benchSeriesProblem(req)
    if (problem) throw new Error(problem)
    const id = req.series?.id ?? randomUUID()
    const modelIds = req.series?.modelIds ?? req.requests.map((r) => r.modelId)
    return this.begin(
      req.requests.map((r) => {
        const series = { id, index: modelIds.indexOf(r.modelId), modelIds: [...modelIds] }
        try {
          return { req: r, model: this.validate(r), series }
        } catch (err) {
          throw new Error(`${this.deps.getModel(r.modelId)?.name ?? r.modelId}: ${errText(err)}`)
        }
      })
    )
  }

  /** The model of a request that can run; throws the reason when it cannot. */
  private validate(req: BenchmarkRequest): ModelEntry {
    // A run saved before the kinds existed has none; a new run must say what to write.
    const problem = benchRequestProblem(req) ?? (req.prompt.kinds ? null : NO_KINDS_ERROR)
    if (problem) throw new Error(problem)
    const model = this.deps.getModel(req.modelId)
    if (!model) throw new Error('Model not found.')
    if (model.remote) throw new Error('A model on a vast.ai rental cannot be benchmarked: the benchmark loads models on this computer and reads its GPUs.')
    if (model.cloud) throw new Error('An OpenRouter model cannot be benchmarked: nothing is loaded on this computer, so there is nothing to measure.')
    if (!model.info) throw new Error('This model has no readable file information, so it cannot be benchmarked.')
    for (const axis of req.axes) {
      if (axis.key === 'cpuMoe' && axis.values.some((v) => v !== 'off') && !(model.info.expertCount && model.info.expertCount > 0))
        throw new Error('MoE offload needs a mixture-of-experts model; this model has no experts.')
      if (axis.key === 'draft')
        for (const v of axis.values) {
          if (v === 'off') continue
          if (!this.deps.draftFor(model, comboConfig(req.base, { draft: v })))
            throw new Error('Draft tokens need a draft for this model, and there is none.')
        }
      if (axis.key === 'draftPMin' && !this.deps.draftFor(model, comboConfig(req.base, { draftPMin: null })))
        throw new Error('The minimum draft confidence needs a draft for this model, and there is none.')
    }
    return model
  }

  /** The run of one model, before anything is known about the builds; everything kept from the previous model is dropped. */
  private newRun({ req, model, series }: Planned): BenchmarkRun {
    // Token ids belong to one model's tokenizer, and a failed save to one run.
    this.padding = null
    this.frames = new Map()
    this.versions = new Map()
    this.saveError = null
    return {
      id: randomUUID(),
      modelId: req.modelId,
      modelName: model.name,
      modelSize: model.sizeBytes,
      label: req.label,
      startedAt: this.now(),
      status: 'running',
      base: req.base,
      axes: req.axes,
      prompt: req.prompt,
      skipLikelyOom: req.skipLikelyOom,
      results: expandCombos(req.axes).map((combo): BenchResult => ({ combo, status: 'pending' })),
      ...(series ? { series } : {})
    }
  }

  private async begin(plan: Planned[]): Promise<BenchmarkRun> {
    const run = this.newRun(plan[0])
    // The benchmark unloads every model on this PC: nothing else may use the model until it has ended. Taken once the
    // run is built, and from here every way out gives it back (end below).
    const got = this.deps.gate?.take('bench:run') ?? (() => undefined)
    if (typeof got === 'string') throw new Error(got)
    this.stopping = false
    this.ctrl = new AbortController()
    // Made before the first await, so a stop() during the awaits below waits for the whole benchmark.
    let finished!: () => void
    this.loopDone = new Promise<void>((r) => (finished = r))
    const end = (): void => {
      this.active = null
      this.ctrl = null
      this.stopping = false
      got()
      this.setActive(null)
      finished()
    }
    // Reserves the slot before the first await, so two quick starts cannot both run.
    const turn = (index: number): void => this.setActive({ seriesId: plan[0].series?.id ?? null, modelIds: plan.map((p) => p.req.modelId), index })
    turn(0)
    let snapshot: BenchmarkRun
    try {
      await this.readBuilds(run, plan)
      await this.emit(run)
      snapshot = structuredClone(run)
    } catch (err) {
      // Nothing started, so nothing is left to clean up.
      end()
      throw err
    }
    const runs = [run]
    void this.runAll(plan, runs, turn).finally(() => {
      const stopped = this.stopping
      end()
      try {
        this.deps.onEnded?.({ runs, models: plan.length, stopped })
      } catch (err) {
        console.warn(`After the benchmark: ${errText(err)}`)
      }
    })
    return snapshot
  }

  /** Runs the models one after another, the first with the run already made in `runs`; the others are added. Never throws; a stop ends all of it. */
  private async runAll(plan: Planned[], runs: BenchmarkRun[], turn: (index: number) => void): Promise<void> {
    for (const [i, item] of plan.entries()) {
      if (i > 0 && this.stopping) return
      try {
        if (i === 0) await this.execute(runs[0], item.model)
        else {
          turn(i)
          await this.runNext(item, runs)
        }
      } catch (err) {
        // One model's trouble is not the next one's.
        console.error('The benchmark of a model ended unexpectedly:', err)
      }
    }
  }

  /** A later model of a queue. The queue may have waited for hours, so the model is checked again first. */
  private async runNext(item: Planned, runs: BenchmarkRun[]): Promise<void> {
    const run = this.newRun(item)
    let model = item.model
    let problem: string | null = null
    try {
      model = this.validate(item.req)
      if (model.sizeBytes !== item.model.sizeBytes || model.modifiedAt !== item.model.modifiedAt) throw new Error('The model file changed after the benchmark was started.')
      await this.readBuilds(run, [item])
    } catch (err) {
      problem = errText(err)
    }
    // Stopped before anything of this model started: it gets no run.
    if (this.stopping) return
    runs.push(run)
    if (problem === null) {
      await this.emit(run)
      return this.execute(run, model)
    }
    for (const r of run.results) r.status = 'stopped'
    run.status = 'failed'
    run.error = problem
    run.finishedAt = this.now()
    await this.emit(run)
  }

  /** Reads the llama.cpp versions for a run, and checks the builds that `plan` varies. */
  private async readBuilds(run: BenchmarkRun, plan: Planned[]): Promise<void> {
    // The version is informational only.
    const appVersion = (await this.deps.engineVersion().catch(() => undefined)) ?? undefined
    const variedIn = (axes: BenchmarkRequest['axes']): string[] | undefined => axes.find((a) => a.key === 'engineDir')?.values as string[] | undefined
    const pinned = run.base.engineDir?.trim()
    const asked = plan.some((p) => variedIn(p.req.axes)) || pinned
    const builds = asked ? await this.deps.engineBuilds?.().catch(() => undefined) : undefined
    for (const p of plan) {
      const values = variedIn(p.req.axes)
      if (values) this.checkBuilds(values, builds)
    }
    this.versions = new Map([['', appVersion ?? null]])
    for (const b of builds ?? []) this.versions.set(buildKey(b.dir), b.version ?? this.versions.get(buildKey(b.dir)) ?? null)
    // The base settings' build: the app's engine unless they pin one (whose version is only known from the list).
    run.engineVersion = pinned ? (this.versions.get(buildKey(pinned)) ?? undefined) : appVersion
    if (builds && (variedIn(run.axes) || pinned)) run.buildLabels = benchBuildLabels(builds)
  }

  /** A varied build must be one the app offers and that works: the same list the load form's picker shows. */
  private checkBuilds(values: string[], builds: EngineBuildChoice[] | undefined): void {
    if (!builds) throw new Error('The llama.cpp builds could not be listed, so the build cannot be varied.')
    const labels = benchBuildLabels(builds)
    for (const v of values) {
      const c = builds.find((b) => buildKey(b.dir) === buildKey(v))
      if (!c) throw new Error(`The llama.cpp build in ${v} is not one the app offers.`)
      if (!c.ok) throw new Error(`The llama.cpp build ${buildNameFor(c.dir, labels)} does not work${c.error ? `: ${c.error}` : '.'}`)
    }
  }

  /** Stops the run, and the queue it is part of: the current request is aborted, everything is unloaded, the rest becomes 'stopped'. */
  async stop(): Promise<void> {
    if (!this.active) return
    this.stopping = true
    this.ctrl?.abort()
    let over = false
    const done = this.loopDone.then(() => void (over = true))
    // Repeated: a load still being prepared is not listed yet, and its server would otherwise be waited for until it is up.
    while (!over) {
      await this.deps.instances.unloadAllLocal().catch(() => undefined)
      let timer: ReturnType<typeof setTimeout> | undefined
      await Promise.race([done, new Promise<void>((r) => (timer = setTimeout(r, STOP_POLL_MS)))])
      clearTimeout(timer)
    }
  }

  private async emit(run: BenchmarkRun): Promise<void> {
    const copy = structuredClone(run)
    try {
      this.deps.onChange(copy)
    } catch {
      // a broadcast problem must not stop the run
    }
    await this.deps.store.save(copy).catch((err) => {
      console.error('Could not save the benchmark run:', err)
      this.saveError = errText(err)
    })
  }

  private async execute(run: BenchmarkRun, model: ModelEntry): Promise<void> {
    try {
      if (!this.stopping) await this.deps.instances.unloadAllLocal()
      for (const result of run.results) {
        if (this.stopping) break
        try {
          await this.runCombo(run, model, result)
        } catch (err) {
          if (err instanceof StopSignal || this.stopping) {
            result.status = 'stopped'
            break
          }
          result.status = 'failed'
          result.error = errText(err)
        }
        await this.emit(run)
      }
      if (this.stopping) {
        for (const r of run.results) if (r.status === 'pending' || r.status === 'running') r.status = 'stopped'
        run.status = 'stopped'
      } else run.status = 'done'
    } catch (err) {
      for (const r of run.results) if (r.status === 'pending' || r.status === 'running') r.status = 'stopped'
      run.status = this.stopping ? 'stopped' : 'failed'
      if (!this.stopping) run.error = errText(err)
    } finally {
      await this.deps.instances.unloadAllLocal().catch(() => undefined)
      run.finishedAt = this.now()
      const noteSaveError = (): void => {
        if (this.saveError && !run.error) run.error = `The results could not be saved: ${this.saveError}`
      }
      noteSaveError()
      await this.emit(run)
      // This very save may have been the one that failed: tell the page, without another save attempt.
      if (this.saveError && !run.error) {
        noteSaveError()
        try {
          this.deps.onChange(structuredClone(run))
        } catch {
          // a broadcast problem must not matter here
        }
      }
    }
  }

  private checkStop(): void {
    if (this.stopping) throw new StopSignal()
  }

  private async runCombo(run: BenchmarkRun, model: ModelEntry, result: BenchResult): Promise<void> {
    const cfg = comboConfig(run.base, result.combo)
    // A combination that chose the build ran on that one, not on the run's.
    if (result.combo.engineDir !== undefined) result.engineVersion = this.versions.get(buildKey(cfg.engineDir)) ?? null
    const est = this.deps.estimate(model, cfg)
    const raw = this.deps.rawEstimate ? this.deps.rawEstimate(model, cfg) : est
    if (raw)
      result.estimate = { version: ESTIMATE_VERSION, gpuBytes: raw.gpuBytes, totalBytes: raw.totalBytes, verdict: raw.verdict, cpuExpertBytes: raw.cpuExpertBytes, perGpu: raw.perGpu.map((g) => ({ index: g.index, bytes: g.bytes })), kvBytes: raw.kvBytes, contextLength: raw.contextLength }
    if (run.skipLikelyOom && est?.verdict === 'tight') {
      result.status = 'skipped'
      result.error = SKIP_ESTIMATE_ERROR
      return
    }
    result.status = 'running'
    await this.emit(run)

    await this.sleep(this.deps.settleMs ?? SETTLE_MS)
    this.checkStop()
    const meter = new VramMeter(this.deps.sampleGpus, this.deps.sampleIntervalMs ?? SAMPLE_INTERVAL_MS)
    await meter.begin()
    result.baselineFree = meter.baselineFree()
    if (this.stopping) {
      meter.cancel()
      throw new StopSignal()
    }
    let instance: LoadedInstance | null = null
    let release: () => void = () => undefined
    try {
      this.checkStop()
      const loadStart = this.now()
      try {
        // Its long prompts are never asked again: saving them would only fill the disk (fast resume).
        instance = await this.deps.instances.load(run.modelId, cfg, undefined, undefined, { noDiskCache: true })
      } catch (err) {
        this.checkStop()
        throw new Error(`Load failed: ${errText(err)}`)
      }
      result.loadMs = this.now() - loadStart
      result.contextLength = instance.contextLength
      const log = this.deps.instances.getLog?.(instance.instanceId)
      const line = log?.find((s) => /offloaded\s+\d+\s*\/\s*\d+\s+layers to GPU/i.test(s))
      const match = line?.match(/offloaded\s+(\d+)\s*\/\s*(\d+)\s+layers to GPU/i)
      if (match) result.offloadedLayers = { offloaded: Number(match[1]), total: Number(match[2]) }
      // A build without the option loads anyway and leaves it out; measuring that as if the option were on would be false.
      const left = leftOutOptions(log, result.combo)
      if (left) {
        result.status = 'skipped'
        result.error = left
        return
      }
      release = this.deps.instances.acquire(instance.instanceId)
      await meter.tick()
      this.checkStop()

      const { promptTokens, genTokens, repeats } = run.prompt
      // What /props reports is already one slot's share of the context.
      const perSlot = instance.contextLength
      if (perSlot !== null && perSlot < promptTokens + genTokens + 16)
        throw new Error(
          `The context is too small: ${perSlot} tokens per slot, but the prompt needs ${promptTokens + genTokens + 16}. Raise the context or lower the prompt length.`
        )

      const base = this.deps.instances.baseUrl(instance)
      const kinds = BENCH_TEXT_KINDS.filter((k) => run.prompt.kinds?.includes(k))
      // Every prompt is built before anything is timed, so a prompt that cannot be built costs no measuring time.
      const prompts = new Map<BenchTextKind, number[]>()
      for (const kind of kinds) {
        prompts.set(kind, await this.promptFor(run, base, kind, promptTokens))
        this.checkStop()
      }
      // One untimed request first: the first request after a load is slower than the ones that follow.
      await this.request(base, prompts.get(kinds[0])!, WARMUP_TOKENS, kinds[0])
      await meter.tick()
      const timed: Measurement[] = []
      const byKind: Partial<Record<BenchTextKind, BenchKindResult>> = {}
      for (const kind of kinds) {
        const ofKind: Measurement[] = []
        for (let i = 0; i < repeats; i++) {
          this.checkStop()
          ofKind.push(await this.request(base, prompts.get(kind)!, genTokens, kind))
          await meter.tick()
        }
        const summary = kindResult(ofKind.map((m) => m.genTps), ofKind.map((m) => m.acceptance))
        if (summary) byKind[kind] = summary
        timed.push(...ofKind)
      }
      // Time to first token and prompt speed come from every timed request of the combination, whatever it wrote (never
      // from the warm-up): all the prompts have the same length, and neither figure depends on the text that follows.
      result.ttftMs = median(timed.map((m) => m.ttftMs))
      result.promptTps = median(timed.map((m) => m.promptTps))
      result.kinds = byKind
      const headline = headlineOf(byKind)
      result.genTps = headline.genTps
      result.draftAcceptance = headline.draftAcceptance
      result.status = 'ok'
    } finally {
      release()
      const vram = await meter.end().catch(() => {
        meter.cancel()
        return null
      })
      if (vram) {
        result.peakVramMiB = vram.peakVramMiB
        result.perGpu = vram.perGpu
      }
      if (instance) await this.deps.instances.unload(instance.instanceId).catch(() => undefined)
    }
  }

  /**
   * One kind's prompt as exactly `count` token ids of the loaded model's own tokenizer: the kind's opening, as much
   * padding as brings the prompt to `count`, and the kind's tail. Only the padding is cut, so the tail, which sets up
   * what the model writes, is always whole.
   */
  private async promptFor(run: BenchmarkRun, base: string, kind: BenchTextKind, count: number): Promise<number[]> {
    const frame = await this.frameFor(run, base, kind)
    const own = frame.before.length + frame.after.length
    if (own > count)
      throw new Error(
        `The prompt length of ${count} tokens is too short for the ${BENCH_KIND_NAMES[kind].toLowerCase()} text, which is ${own} tokens without any padding. Pick a longer prompt.`
      )
    const padding = await this.paddingTokens(base, count)
    return [...frame.before, ...padding.slice(0, count - own), ...frame.after]
  }

  /** The text around the padding for one kind, tokenized (once per run). */
  private async frameFor(run: BenchmarkRun, base: string, kind: BenchTextKind): Promise<TokenFrame> {
    const known = this.frames.get(kind)
    if (known) return known
    let text: BenchFrame
    if (kind === 'conversation') {
      const templated = await this.templatedChat(base)
      text = templated ?? plainChatFrame()
      run.chatLayout = templated ? 'template' : 'plain'
    } else text = kindFrame(kind)
    const frame: TokenFrame = {
      // The opening is the start of the prompt, so it gets what llama-server puts before a text prompt (the model's
      // begin-of-text token, where it has one): a prompt sent as token ids gets nothing added.
      before: await this.tokenize(base, text.before, true),
      after: await this.tokenize(base, text.after)
    }
    this.frames.set(kind, frame)
    return frame
  }

  /**
   * The conversation in the model's own chat format (llama-server's /apply-template), cut where the padding goes. Null
   * when the server or the template cannot do it; the caller then lays the conversation out as plain text.
   */
  private async templatedChat(base: string): Promise<BenchFrame | null> {
    try {
      const body = await this.post(base, '/apply-template', { messages: chatMessages() }, 'Applying the chat template')
      return typeof body.prompt === 'string' ? frameFromTemplate(body.prompt) : null
    } catch (err) {
      if (err instanceof StopSignal) throw err
      return null
    }
  }

  /** At least `count` token ids of the padding (once per run; every kind takes its share from the start of it). */
  private async paddingTokens(base: string, count: number): Promise<number[]> {
    if (this.padding && this.padding.length >= count) return this.padding
    let chars = count * 6
    for (let attempt = 0; attempt < 3; attempt++) {
      const tokens = await this.tokenize(base, benchPadding(chars))
      if (tokens.length >= count) {
        this.padding = tokens
        return tokens
      }
      chars *= 2
    }
    throw new Error('Could not build a prompt of the wanted length.')
  }

  /** `text` as token ids. `first` = it starts the prompt (see frameFor). Special tokens written out in the text count as such. */
  private async tokenize(base: string, text: string, first = false): Promise<number[]> {
    const body = await this.post(base, '/tokenize', { content: text, ...(first ? { add_special: true } : {}) }, 'Tokenizing the prompt')
    return Array.isArray(body.tokens) ? body.tokens.filter((t): t is number => typeof t === 'number') : []
  }

  /** A JSON request to the loaded server that is not a measurement; `what` names it in an error. */
  private async post(base: string, path: string, payload: unknown, what: string): Promise<Record<string, unknown>> {
    const f = this.deps.fetch ?? fetch
    // One timeout covers the request and reading its body; stopping the run aborts it too.
    const ctrl = new AbortController()
    const onStop = (): void => ctrl.abort()
    this.ctrl?.signal.addEventListener('abort', onStop)
    let timedOut = false
    const timeoutMs = this.deps.tokenizeTimeoutMs ?? TOKENIZE_TIMEOUT_MS
    const timer = setTimeout(() => {
      timedOut = true
      ctrl.abort()
    }, timeoutMs)
    try {
      const res = await f(`${base}${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: ctrl.signal
      })
      if (!res.ok) throw new Error(`${what} failed (HTTP ${res.status}).`)
      const body: unknown = await res.json()
      return typeof body === 'object' && body !== null ? (body as Record<string, unknown>) : {}
    } catch (err) {
      if (this.stopping) throw new StopSignal()
      if (timedOut) throw new Error(`${what} took longer than ${Math.round(timeoutMs / 1000)} seconds and was cancelled.`)
      throw err
    } finally {
      clearTimeout(timer)
      this.ctrl?.signal.removeEventListener('abort', onStop)
    }
  }

  /**
   * One streamed completion, sampled as its kind of text is (BENCH_KIND_SAMPLING); throws on an HTTP error, an error
   * chunk, a timeout or a missing timings block.
   */
  private async request(base: string, tokens: number[], nPredict: number, kind: BenchTextKind): Promise<Measurement> {
    const f = this.deps.fetch ?? fetch
    const ctrl = new AbortController()
    const onStop = (): void => ctrl.abort()
    this.ctrl?.signal.addEventListener('abort', onStop)
    const timeoutMs = this.deps.requestTimeoutMs ?? REQUEST_TIMEOUT_MS
    let timedOut = false
    const timer = setTimeout(() => {
      timedOut = true
      ctrl.abort()
    }, timeoutMs)
    try {
      const sent = this.now()
      const res = await f(`${base}/completion`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: tokens,
          n_predict: nPredict,
          cache_prompt: false,
          stream: true,
          ...BENCH_KIND_SAMPLING[kind],
          ignore_eos: true
        }),
        signal: ctrl.signal
      })
      if (!res.ok) throw new Error(`The server answered HTTP ${res.status}: ${(await res.text().catch(() => '')).slice(0, 200)}`)
      if (!res.body) throw new Error('The server sent no response body.')
      let ttft: number | null = null
      let timings: { prompt_per_second?: number; predicted_per_second?: number; draft_n?: number; draft_n_accepted?: number } | null = null
      const handle = (line: string): void => {
        if (!line.startsWith('data:')) return
        const payload = line.slice(5).trim()
        if (!payload || payload === '[DONE]') return
        let chunk: { content?: string; stop?: boolean; error?: unknown; timings?: typeof timings }
        try {
          chunk = JSON.parse(payload)
        } catch {
          return
        }
        if (chunk.error) throw new Error(typeof chunk.error === 'string' ? chunk.error : JSON.stringify(chunk.error))
        if (ttft === null && typeof chunk.content === 'string' && chunk.content.length > 0) ttft = this.now() - sent
        if (chunk.stop && chunk.timings) timings = chunk.timings
      }
      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buf = ''
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        buf += decoder.decode(value, { stream: true })
        let nl: number
        while ((nl = buf.indexOf('\n')) >= 0) {
          handle(buf.slice(0, nl).replace(/\r$/, ''))
          buf = buf.slice(nl + 1)
        }
      }
      buf += decoder.decode()
      if (buf) handle(buf.replace(/\r$/, ''))
      const t = timings as { prompt_per_second?: number; predicted_per_second?: number; draft_n?: number; draft_n_accepted?: number } | null
      if (!t || typeof t.predicted_per_second !== 'number') throw new Error('The server did not report timings for the request.')
      if (ttft === null) throw new Error('The model generated no text.')
      // llama-server leaves both draft counts out of the timings when the request drafted nothing.
      const drafted = t.draft_n ?? 0
      return {
        ttftMs: ttft,
        promptTps: t.prompt_per_second ?? 0,
        genTps: t.predicted_per_second,
        acceptance: drafted > 0 ? (t.draft_n_accepted ?? 0) / drafted : null
      }
    } catch (err) {
      if (this.stopping) throw new StopSignal()
      if (timedOut) throw new Error(`The request took longer than ${Math.round(timeoutMs / 60000)} minutes and was cancelled.`)
      throw err
    } finally {
      clearTimeout(timer)
      this.ctrl?.signal.removeEventListener('abort', onStop)
    }
  }
}
