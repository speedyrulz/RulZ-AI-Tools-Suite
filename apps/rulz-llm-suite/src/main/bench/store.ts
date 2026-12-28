// Saved benchmark runs, one JSON file in the app's data folder.
import {
  BENCH_TEXT_KINDS,
  benchRequestProblem,
  cleanBenchSeries,
  MAX_BENCH_RUNS,
  type BenchChatCounts,
  type BenchGpuPeak,
  type BenchKindResult,
  type BenchmarkRun,
  type BenchResult,
  type BenchSpread
} from '@shared/benchmark'
import type { MemoryEstimate } from '@shared/types'
import { readJson, writeJsonAtomic } from '../util/jsonFile'

const RUN_STATUSES = ['running', 'done', 'stopped', 'failed']
const RESULT_STATUSES = ['pending', 'running', 'ok', 'failed', 'skipped', 'stopped']
const VERDICTS = ['fits', 'partial', 'tight', 'unknown']

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined)

function cleanSpread(raw: unknown): BenchSpread | null {
  if (!isObj(raw)) return null
  const [median, min, max] = [num(raw.median), num(raw.min), num(raw.max)]
  return median === undefined || min === undefined || max === undefined ? null : { median, min, max }
}

/** The figures of each kind of text; undefined for a result without any (a run saved before the kinds existed). */
function cleanKinds(raw: unknown): BenchResult['kinds'] {
  if (!isObj(raw)) return undefined
  const kinds: NonNullable<BenchResult['kinds']> = {}
  for (const k of BENCH_TEXT_KINDS) {
    const one = raw[k]
    const genTps = isObj(one) ? cleanSpread(one.genTps) : null
    if (isObj(one) && genTps) kinds[k] = { genTps, draftAcceptance: cleanSpread(one.draftAcceptance) } satisfies BenchKindResult
  }
  return Object.keys(kinds).length ? kinds : undefined
}

/** The token counts of chat requests (Basalt); undefined for a result without them. */
function cleanChat(raw: unknown): BenchChatCounts | undefined {
  if (!isObj(raw)) return undefined
  const range = (v: unknown): { min: number; max: number } | null => {
    const [min, max] = isObj(v) ? [num(v.min), num(v.max)] : []
    return min === undefined || max === undefined ? null : { min, max }
  }
  const [promptTokens, genTokens] = [range(raw.promptTokens), range(raw.genTokens)]
  return promptTokens && genTokens ? { promptTokens, genTokens, ...(raw.byClock === true ? { byClock: true as const } : {}) } : undefined
}

function cleanResult(raw: unknown): BenchResult | null {
  if (!isObj(raw) || !isObj(raw.combo) || typeof raw.status !== 'string' || !RESULT_STATUSES.includes(raw.status)) return null
  const r: BenchResult = { combo: raw.combo as BenchResult['combo'], status: raw.status as BenchResult['status'] }
  if (typeof raw.error === 'string') r.error = raw.error.slice(0, 2000)
  for (const k of ['loadMs', 'ttftMs', 'promptTps', 'genTps'] as const) {
    const v = num(raw[k])
    if (v !== undefined) r[k] = v
  }
  if (raw.contextLength === null || num(raw.contextLength) !== undefined) r.contextLength = raw.contextLength as number | null
  if (raw.draftAcceptance === null || num(raw.draftAcceptance) !== undefined) r.draftAcceptance = raw.draftAcceptance as number | null
  if (raw.peakVramMiB === null || num(raw.peakVramMiB) !== undefined) r.peakVramMiB = raw.peakVramMiB as number | null
  const kinds = cleanKinds(raw.kinds)
  if (kinds) r.kinds = kinds
  const chat = cleanChat(raw.chat)
  if (chat) r.chat = chat
  // null = the build did not say its version; absent = the run's version applies (runs from before builds could be varied).
  if (raw.engineVersion === null) r.engineVersion = null
  else if (typeof raw.engineVersion === 'string') r.engineVersion = raw.engineVersion.slice(0, 200)
  if (Array.isArray(raw.perGpu)) {
    r.perGpu = raw.perGpu.flatMap((g): BenchGpuPeak[] =>
      isObj(g) && num(g.index) !== undefined && typeof g.name === 'string' && num(g.peakMiB) !== undefined
        ? [{ index: g.index as number, name: g.name, peakMiB: g.peakMiB as number }]
        : []
    )
  }
  if (Array.isArray(raw.baselineFree)) r.baselineFree = raw.baselineFree.flatMap((g) => isObj(g) && num(g.index) !== undefined && num(g.freeMiB) !== undefined ? [{ index: g.index as number, freeMiB: g.freeMiB as number }] : [])
  if (isObj(raw.offloadedLayers) && num(raw.offloadedLayers.offloaded) !== undefined && num(raw.offloadedLayers.total) !== undefined) r.offloadedLayers = { offloaded: raw.offloadedLayers.offloaded as number, total: raw.offloadedLayers.total as number }
  const e = raw.estimate
  if (isObj(e) && num(e.gpuBytes) !== undefined && num(e.totalBytes) !== undefined && typeof e.verdict === 'string' && VERDICTS.includes(e.verdict)) {
    r.estimate = {
      ...(typeof e.version === 'number' ? { version: e.version } : {}),
      gpuBytes: e.gpuBytes as number,
      totalBytes: e.totalBytes as number,
      verdict: e.verdict as MemoryEstimate['verdict'],
      cpuExpertBytes: num(e.cpuExpertBytes) ?? 0,
      ...(Array.isArray(e.perGpu) ? { perGpu: e.perGpu.flatMap((g) => isObj(g) && num(g.index) !== undefined && num(g.bytes) !== undefined ? [{ index: g.index as number, bytes: g.bytes as number }] : []) } : {}),
      ...(e.kvBytes === null || num(e.kvBytes) !== undefined ? { kvBytes: e.kvBytes as number | null } : {}),
      ...(e.contextLength === null || num(e.contextLength) !== undefined ? { contextLength: e.contextLength as number | null } : {})
    }
  }
  return r
}

/** A saved run read back from disk (or handed to save): null when it is not a usable run. */
export function cleanBenchRun(raw: unknown): BenchmarkRun | null {
  if (!isObj(raw)) return null
  if (typeof raw.id !== 'string' || !raw.id || typeof raw.modelId !== 'string') return null
  if (typeof raw.status !== 'string' || !RUN_STATUSES.includes(raw.status)) return null
  const startedAt = num(raw.startedAt)
  if (startedAt === undefined) return null
  if (!isObj(raw.base) || !Array.isArray(raw.base.adapters) || !isObj(raw.base.sampling)) return null
  // Saving a combination as the model's settings reads this block of a Basalt run; a run from before Basalt has none.
  // The file name counts too: an app version from before Basalt drops the engine when it writes the runs again.
  const engine = raw.engine === 'basalt' || /\.basalt$/i.test(raw.modelId) ? ('basalt' as const) : undefined
  if (engine && !(isObj(raw.base.basalt) && Array.isArray(raw.base.basalt.moreGpus))) return null
  if (!Array.isArray(raw.axes) || !isObj(raw.prompt) || !Array.isArray(raw.results)) return null
  if (benchRequestProblem({ axes: raw.axes as BenchmarkRun['axes'], prompt: raw.prompt as unknown as BenchmarkRun['prompt'] })) return null
  const results = raw.results.flatMap((r) => {
    const c = cleanResult(r)
    return c ? [c] : []
  })
  const run: BenchmarkRun = {
    id: raw.id,
    modelId: raw.modelId,
    modelName: typeof raw.modelName === 'string' ? raw.modelName : raw.modelId,
    ...(engine ? { engine } : {}),
    label: typeof raw.label === 'string' ? raw.label : '',
    startedAt,
    status: raw.status as BenchmarkRun['status'],
    base: raw.base as unknown as BenchmarkRun['base'],
    axes: raw.axes as BenchmarkRun['axes'],
    prompt: raw.prompt as unknown as BenchmarkRun['prompt'],
    skipLikelyOom: raw.skipLikelyOom === true,
    results
  }
  if (num(raw.modelSize) !== undefined) run.modelSize = raw.modelSize as number
  const finishedAt = num(raw.finishedAt)
  if (finishedAt !== undefined) run.finishedAt = finishedAt
  if (typeof raw.error === 'string') run.error = raw.error.slice(0, 2000)
  if (typeof raw.engineVersion === 'string') run.engineVersion = raw.engineVersion.slice(0, 200)
  if (raw.chatLayout === 'template' || raw.chatLayout === 'plain') run.chatLayout = raw.chatLayout
  const series = cleanBenchSeries(raw.series, run.modelId)
  if (series) run.series = series
  if (isObj(raw.buildLabels)) {
    const labels = Object.entries(raw.buildLabels).flatMap(([dir, label]): [string, string][] => (typeof label === 'string' && dir.length <= 1000 ? [[dir, label.slice(0, 200)]] : []))
    if (labels.length) run.buildLabels = Object.fromEntries(labels.slice(0, 50))
  }
  return run
}

/** A run cut off by closing the app: it is over, so it reads as stopped. */
export function settleBenchRun(run: BenchmarkRun): BenchmarkRun {
  if (run.status !== 'running') return run
  return {
    ...run,
    status: 'stopped',
    results: run.results.map((r) => (r.status === 'running' || r.status === 'pending' ? { ...r, status: 'stopped' as const } : r))
  }
}

export class BenchStore {
  private runs: BenchmarkRun[] | null = null
  /** Reads, saves and deletes run one after another, so two saves cannot write each other's list away. */
  private queue: Promise<unknown> = Promise.resolve()
  onChange?: (runs: BenchmarkRun[]) => void

  constructor(
    private readonly path: string,
    private readonly maxRuns = MAX_BENCH_RUNS
  ) {}

  private enqueue<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.queue.catch(() => undefined).then(fn)
    this.queue = next
    return next
  }

  private async load(): Promise<BenchmarkRun[]> {
    if (!this.runs) {
      // A read error is let through (and nothing cached), so a locked file is retried later instead of
      // reading as an empty history that the next save would overwrite.
      const raw = await readJson<unknown>(this.path, [])
      const list = Array.isArray(raw) ? raw : []
      // Nothing is running when the file is first read: a run still marked so was cut off.
      this.runs = list.flatMap((r) => {
        const run = cleanBenchRun(r)
        return run ? [settleBenchRun(run)] : []
      })
    }
    return this.runs
  }

  /** Newest first. */
  list(): Promise<BenchmarkRun[]> {
    return this.enqueue(async () => [...(await this.load())].sort((a, b) => b.startedAt - a.startedAt))
  }

  save(raw: unknown): Promise<void> {
    return this.enqueue(async () => {
      const run = cleanBenchRun(raw)
      if (!run) throw new Error('Not a benchmark run.')
      const runs = (await this.load()).filter((r) => r.id !== run.id)
      runs.push(run)
      runs.sort((a, b) => b.startedAt - a.startedAt)
      this.runs = runs.slice(0, this.maxRuns)
      await writeJsonAtomic(this.path, this.runs)
      this.onChange?.([...this.runs])
    })
  }

  delete(id: string): Promise<void> {
    return this.enqueue(async () => {
      const runs = await this.load()
      const run = runs.find((r) => r.id === id)
      if (!run) return
      if (run.status === 'running') throw new Error('Stop the benchmark before deleting it.')
      this.runs = runs.filter((r) => r.id !== id)
      await writeJsonAtomic(this.path, this.runs)
      this.onChange?.([...this.runs])
    })
  }
}
