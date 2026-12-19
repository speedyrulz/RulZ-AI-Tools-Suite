// Load-settings benchmark runner: loads a model once per combination of settings, measures speed and VRAM
// with one fixed prompt, and records the numbers. Everything it touches is injected so tests can stub it.
import { randomUUID } from 'node:crypto'
import {
  ESTIMATE_VERSION,
  benchBuildLabels,
  benchRequestProblem,
  buildNameFor,
  comboConfig,
  expandCombos,
  median,
  SKIP_ESTIMATE_ERROR,
  type BenchCombo,
  type BenchGpuPeak,
  type BenchmarkRequest,
  type BenchmarkRun,
  type BenchResult
} from '@shared/benchmark'
import type { EngineBuildChoice, GpuStat, LoadConfig, LoadedInstance, MemoryEstimate, ModelEntry, SidecarFile } from '@shared/types'
import type { ModelGateLike } from '../modelGate'

/** Wait after an unload before reading the baseline, so the previous model's memory is released. */
const SETTLE_MS = 1500
const SAMPLE_INTERVAL_MS = 500
const REQUEST_TIMEOUT_MS = 10 * 60 * 1000
const TOKENIZE_TIMEOUT_MS = 60 * 1000
const WARMUP_TOKENS = 8
const FILLER =
  'The quick brown fox jumps over the lazy dog while a gentle river carries autumn leaves past the old stone bridge, ' +
  'and the villagers talk about weather, harvests, music and the long road to the distant harbour town. '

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
  store: BenchRunStore
  /** The one model gate (src/main/modelGate.ts): held as `bench:` from the start to the end of a run. */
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
  drafted: number
  accepted: number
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
  private current: BenchmarkRun | null = null
  private stopping = false
  private ctrl: AbortController | null = null
  private loopDone: Promise<void> = Promise.resolve()
  private tokens: number[] | null = null
  /** Version of each llama.cpp build the run knows (by buildKey; '' = the app's engine); null = the build did not say. */
  private versions = new Map<string, string | null>()
  /** The reason the latest save failed, if any; reported on the run when it ends. */
  private saveError: string | null = null

  constructor(private readonly deps: BenchDeps) {}

  isRunning(): boolean {
    return this.current !== null
  }

  private now(): number {
    return (this.deps.now ?? Date.now)()
  }

  private sleep(ms: number): Promise<void> {
    return (this.deps.sleep ?? ((n) => new Promise<void>((r) => setTimeout(r, n))))(ms)
  }

  async start(req: BenchmarkRequest): Promise<BenchmarkRun> {
    if (this.current) throw new Error('A benchmark is already running.')
    const problem = benchRequestProblem(req)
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
    }
    // Reserve the slot before the first await, so two quick starts cannot both run.
    const run: BenchmarkRun = {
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
      results: expandCombos(req.axes).map((combo): BenchResult => ({ combo, status: 'pending' }))
    }
    // The benchmark unloads every model on this PC: nothing else may use the model until it has ended. Taken once the
    // run is built, and from here every way out gives it back (finished below).
    const got = this.deps.gate?.take('bench:run') ?? (() => undefined)
    if (typeof got === 'string') throw new Error(got)
    this.current = run
    this.stopping = false
    this.tokens = null
    this.ctrl = new AbortController()
    this.saveError = null
    // Made before the first await, so a stop() during the awaits below waits for the whole run.
    let finished!: () => void
    this.loopDone = new Promise<void>((r) => (finished = () => {
      got()
      r()
    }))
    try {
      // The version is informational only.
      const appVersion = (await this.deps.engineVersion().catch(() => undefined)) ?? undefined
      const varied = req.axes.find((a) => a.key === 'engineDir')
      const pinned = req.base.engineDir?.trim()
      const builds = varied || pinned ? await this.deps.engineBuilds?.().catch(() => undefined) : undefined
      if (varied) this.checkBuilds(varied.values as string[], builds)
      this.versions = new Map([['', appVersion ?? null]])
      for (const b of builds ?? []) this.versions.set(buildKey(b.dir), b.version ?? this.versions.get(buildKey(b.dir)) ?? null)
      // The base settings' build: the app's engine unless they pin one (whose version is only known from the list).
      run.engineVersion = pinned ? (this.versions.get(buildKey(pinned)) ?? undefined) : appVersion
      if (builds && (varied || pinned)) run.buildLabels = benchBuildLabels(builds)
      await this.emit(run)
    } catch (err) {
      // Nothing started, so nothing is left to clean up.
      this.current = null
      this.ctrl = null
      finished()
      throw err
    }
    let snapshot: BenchmarkRun
    try {
      snapshot = structuredClone(run)
    } catch (err) {
      this.current = null
      this.ctrl = null
      finished()
      throw err
    }
    void this.execute(run, model)
      .catch(() => undefined)
      .finally(finished)
    return snapshot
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

  /** Stops the run: the current request is aborted, everything is unloaded, the rest becomes 'stopped'. */
  async stop(): Promise<void> {
    if (!this.current) return
    this.stopping = true
    this.ctrl?.abort()
    await this.deps.instances.unloadAllLocal().catch(() => undefined)
    await this.loopDone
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
      this.current = null
      this.ctrl = null
      this.stopping = false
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
      const perSlot = instance.contextLength !== null ? Math.floor(instance.contextLength / Math.max(1, cfg.parallel)) : null
      if (perSlot !== null && perSlot < promptTokens + genTokens + 16)
        throw new Error(
          `The context is too small: ${perSlot} tokens per slot, but the prompt needs ${promptTokens + genTokens + 16}. Raise the context or lower the prompt length.`
        )

      const base = this.deps.instances.baseUrl(instance)
      const tokens = await this.promptTokens(base, promptTokens)
      this.checkStop()
      await this.request(base, tokens, WARMUP_TOKENS)
      await meter.tick()
      const timed: Measurement[] = []
      for (let i = 0; i < repeats; i++) {
        this.checkStop()
        timed.push(await this.request(base, tokens, genTokens))
        await meter.tick()
      }
      result.ttftMs = median(timed.map((m) => m.ttftMs))
      result.promptTps = median(timed.map((m) => m.promptTps))
      result.genTps = median(timed.map((m) => m.genTps))
      const drafted = timed.reduce((s, m) => s + m.drafted, 0)
      result.draftAcceptance = drafted > 0 ? timed.reduce((s, m) => s + m.accepted, 0) / drafted : null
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

  /** The fixed prompt as exactly `count` token ids of the loaded model's own tokenizer. */
  private async promptTokens(base: string, count: number): Promise<number[]> {
    if (this.tokens && this.tokens.length >= count) return this.tokens.slice(0, count)
    const f = this.deps.fetch ?? fetch
    let chars = count * 6
    for (let attempt = 0; attempt < 3; attempt++) {
      const text = FILLER.repeat(Math.ceil(chars / FILLER.length)).slice(0, chars)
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
      let body: { tokens?: unknown }
      try {
        const res = await f(`${base}/tokenize`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ content: text }),
          signal: ctrl.signal
        })
        if (!res.ok) throw new Error(`Tokenizing the prompt failed (HTTP ${res.status}).`)
        body = (await res.json()) as { tokens?: unknown }
      } catch (err) {
        if (this.stopping) throw new StopSignal()
        if (timedOut) throw new Error(`Tokenizing the prompt took longer than ${Math.round(timeoutMs / 1000)} seconds and was cancelled.`)
        throw err
      } finally {
        clearTimeout(timer)
        this.ctrl?.signal.removeEventListener('abort', onStop)
      }
      const tokens = Array.isArray(body.tokens) ? body.tokens.filter((t): t is number => typeof t === 'number') : []
      if (tokens.length >= count) {
        this.tokens = tokens.slice(0, count)
        return this.tokens
      }
      chars *= 2
    }
    throw new Error('Could not build a prompt of the wanted length.')
  }

  /** One streamed completion; throws on an HTTP error, an error chunk, a timeout or a missing timings block. */
  private async request(base: string, tokens: number[], nPredict: number): Promise<Measurement> {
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
          temperature: 0,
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
      return {
        ttftMs: ttft,
        promptTps: t.prompt_per_second ?? 0,
        genTps: t.predicted_per_second,
        drafted: t.draft_n ?? 0,
        accepted: t.draft_n_accepted ?? 0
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
