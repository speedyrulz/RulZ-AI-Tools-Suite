import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  axisValueLabel,
  benchBuildLabels,
  benchRequestProblem,
  comboConfig,
  comboLabel,
  MAX_BENCH_RUNS,
  validAxisValue,
  type BenchAxis,
  type BenchmarkRequest,
  type BenchmarkRun
} from '@shared/benchmark'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { EngineBuildChoice, GpuStat, LoadConfig, LoadedInstance, MemoryEstimate, ModelEntry } from '@shared/types'
import { BenchmarkRunner, leftOutOptions, type BenchDeps } from '../src/main/bench/runner'
import { BenchStore } from '../src/main/bench/store'
import { ModelGate } from '../src/main/modelGate'

const gpu = (index: number, used: number): GpuStat => ({ index, name: `GPU ${index}`, memUsedMiB: used, memTotalMiB: 24000, utilPct: 0 })

const model = (extra: Partial<ModelEntry> = {}): ModelEntry => ({
  id: 'm/model.gguf',
  name: 'model',
  folder: 'm',
  path: 'C:/models/m/model.gguf',
  files: ['C:/models/m/model.gguf'],
  sizeBytes: 1e9,
  info: { architecture: 'llama', hasChatTemplate: true },
  modifiedAt: 1,
  ...extra
})

const est = (verdict: MemoryEstimate['verdict'] = 'fits'): MemoryEstimate => ({
  weightsBytes: 1,
  kvBytes: 1,
  overheadBytes: 1,
  gpuBytes: 111,
  totalBytes: 222,
  contextLength: 4096,
  freeVramBytes: null,
  freeRamBytes: 1,
  verdict,
  perGpu: [],
  cpuExpertBytes: 5,
  adapterBytes: 0
})

const request = (axes: BenchAxis[] = [], extra: Partial<BenchmarkRequest> = {}): BenchmarkRequest => ({
  modelId: 'm/model.gguf',
  base: { ...DEFAULT_LOAD_CONFIG },
  axes,
  prompt: { promptTokens: 64, genTokens: 16, repeats: 1 },
  skipLikelyOom: false,
  label: 'test',
  ...extra
})

interface DoneChunk {
  ttft?: number
  promptTps?: number
  genTps?: number
  draftN?: number
  draftAccepted?: number
  noTimings?: boolean
  errorChunk?: string
}

const sse = (pieces: string[]): Response => {
  const enc = new TextEncoder()
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      for (const p of pieces) c.enqueue(enc.encode(p))
      c.close()
    }
  })
  return new Response(body, { status: 200 })
}

interface Harness {
  deps: BenchDeps
  runner: BenchmarkRunner
  loads: LoadConfig[]
  completions: Array<Record<string, unknown>>
  tokenizeBodies: Array<Record<string, unknown>>
  changes: BenchmarkRun[]
  saved: BenchmarkRun[]
  instances: {
    load: ReturnType<typeof vi.fn>
    unload: ReturnType<typeof vi.fn>
    unloadAllLocal: ReturnType<typeof vi.fn>
    acquire: ReturnType<typeof vi.fn>
    baseUrl: ReturnType<typeof vi.fn>
    getLog?: ReturnType<typeof vi.fn>
  }
  released: number
  clock: { t: number }
}

function harness(
  opts: {
    models?: ModelEntry[]
    estimate?: (cfg: LoadConfig) => MemoryEstimate | null
    gpus?: (call: number) => GpuStat[]
    /** One entry per completion request, in order; the last one repeats. */
    done?: DoneChunk[]
    contextLength?: number | null
    failLoadAt?: number
    hangCompletion?: boolean
    onCompletion?: () => void
    draftFor?: BenchDeps['draftFor']
    tokens?: number
  } = {}
): Harness {
  const h = { loads: [] as LoadConfig[], completions: [] as Array<Record<string, unknown>>, tokenizeBodies: [] as Array<Record<string, unknown>>, changes: [] as BenchmarkRun[], saved: [] as BenchmarkRun[], released: 0, clock: { t: 1000 } } as Harness
  let loadN = 0
  let sampleN = 0
  let completionN = 0
  h.instances = {
    load: vi.fn(async (_id: string, cfg: LoadConfig | null) => {
      loadN++
      if (opts.failLoadAt === loadN) throw new Error('out of memory')
      h.loads.push(cfg as LoadConfig)
      return {
        instanceId: `inst-${loadN}`,
        modelId: 'm/model.gguf',
        modelName: 'model',
        port: 8080,
        pid: 1,
        status: 'ready',
        progress: 1,
        stage: 'Ready',
        config: cfg as LoadConfig,
        startedAt: 0,
        contextLength: opts.contextLength === undefined ? 8192 : opts.contextLength,
        hasVision: false,
        adapters: [],
        estimate: null
      } as LoadedInstance
    }),
    unload: vi.fn(async () => undefined),
    unloadAllLocal: vi.fn(async () => undefined),
    acquire: vi.fn(() => () => {
      h.released++
    }),
    baseUrl: vi.fn(() => 'http://127.0.0.1:8080')
  }
  const fakeFetch = vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
    const u = String(url)
    const body = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>
    if (u.endsWith('/tokenize')) {
      h.tokenizeBodies.push(body)
      const n = opts.tokens ?? 5000
      return new Response(JSON.stringify({ tokens: Array.from({ length: n }, (_, i) => i + 1) }))
    }
    h.completions.push(body)
    opts.onCompletion?.()
    if (opts.hangCompletion) {
      return new Promise<Response>((_, reject) => {
        init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
      })
    }
    const list = opts.done ?? [{}]
    const d = list[Math.min(completionN++, list.length - 1)]
    h.clock.t += d.ttft ?? 20
    const timings = d.noTimings
      ? undefined
      : { prompt_per_second: d.promptTps ?? 500, predicted_per_second: d.genTps ?? 50, ...(d.draftN !== undefined ? { draft_n: d.draftN, draft_n_accepted: d.draftAccepted ?? 0 } : {}) }
    const first = JSON.stringify({ content: '', stop: false })
    const second = JSON.stringify({ content: 'Hi', stop: false })
    const last = JSON.stringify({ content: '', stop: true, ...(timings ? { timings } : {}) })
    if (d.errorChunk) return sse([`data: ${JSON.stringify({ error: d.errorChunk })}\n\n`])
    // The second line is split across two chunks to exercise the line buffer.
    const text = `data: ${first}\n\ndata: ${second}\n\ndata: ${last}\n\n`
    const cut = text.indexOf('Hi') + 1
    return sse([text.slice(0, cut), text.slice(cut)])
  })
  h.deps = {
    instances: h.instances as unknown as BenchDeps['instances'],
    getModel: (id) => (opts.models ?? [model()]).find((m) => m.id === id),
    estimate: (_m, cfg) => (opts.estimate ? opts.estimate(cfg) : est()),
    draftFor: opts.draftFor ?? (() => undefined),
    sampleGpus: async () => (opts.gpus ? opts.gpus(sampleN++) : []),
    engineVersion: async () => 'b9999',
    onChange: (run) => h.changes.push(run),
    store: { save: async (run) => void h.saved.push(run) },
    fetch: fakeFetch as unknown as typeof fetch,
    sleep: async () => undefined,
    now: () => h.clock.t,
    settleMs: 0,
    sampleIntervalMs: 60_000
  }
  h.runner = new BenchmarkRunner(h.deps)
  return h
}

const finish = (h: Harness): Promise<void> => vi.waitFor(() => expect(h.runner.isRunning()).toBe(false))
const last = (h: Harness): BenchmarkRun => h.changes[h.changes.length - 1]

describe('BenchmarkRunner', () => {
  it('stores the raw estimate while the calibrated verdict controls skipping', async () => {
    const h = harness({ estimate: () => est('tight') })
    h.deps.rawEstimate = () => est('fits')
    await h.runner.start(request([], { skipLikelyOom: true }))
    await finish(h)
    expect(last(h).results[0].status).toBe('skipped')
    expect(last(h).results[0].estimate?.verdict).toBe('fits')
  })

  it('makes earlier completed results available before the next estimate', async () => {
    const h = harness({ gpus: (n) => [gpu(0, n ? 200 : 100)] })
    h.deps.estimate = () => est(h.saved.some((r) => r.results.some((x) => x.status === 'ok')) ? 'tight' : 'fits')
    await h.runner.start(request([{ key: 'cacheType', values: ['f16', 'q8_0'] }], { skipLikelyOom: true }))
    await finish(h)
    expect(last(h).results.map((r) => r.status)).toEqual(['ok', 'skipped'])
  })

  it('runs the combinations in order and records medians', async () => {
    const h = harness({ done: [{}, { genTps: 10, promptTps: 100, ttft: 30 }, { genTps: 30, promptTps: 300, ttft: 10 }, { genTps: 20, promptTps: 200, ttft: 20 }] })
    const req = request(
      [
        { key: 'cacheType', values: ['f16', 'q8_0'] },
        { key: 'batchSize', values: [256, 512] }
      ],
      { prompt: { promptTokens: 64, genTokens: 16, repeats: 3 } }
    )
    const started = await h.runner.start(req)
    expect(started.status).toBe('running')
    expect(started.results).toHaveLength(4)
    expect(started.results.every((r) => r.status === 'pending')).toBe(true)
    expect(started.engineVersion).toBe('b9999')
    await finish(h)

    expect(h.loads.map((c) => [c.cacheTypeK, c.cacheTypeV, c.batchSize])).toEqual([
      ['f16', 'f16', 256],
      ['f16', 'f16', 512],
      ['q8_0', 'q8_0', 256],
      ['q8_0', 'q8_0', 512]
    ])
    const run = last(h)
    expect(run.status).toBe('done')
    expect(run.finishedAt).toBeTypeOf('number')
    expect(run.results.map((r) => r.status)).toEqual(['ok', 'ok', 'ok', 'ok'])
    // Combination 1: warm-up uses the first scripted answer; the timed ones are 10/30/20 tok/s (median 20).
    expect(run.results[0].genTps).toBe(20)
    expect(run.results[0].promptTps).toBe(200)
    expect(run.results[0].ttftMs).toBe(20)
    expect(run.results[0].estimate).toEqual({ version: 2, gpuBytes: 111, totalBytes: 222, verdict: 'fits', cpuExpertBytes: 5, perGpu: [], kvBytes: 1, contextLength: 4096 })
    expect(run.results[0].contextLength).toBe(8192)
    expect(run.results[0].loadMs).toBe(0)
    expect(run.results[0].draftAcceptance).toBeNull()
    expect(h.instances.unload.mock.calls.map((c) => c[0])).toEqual(['inst-1', 'inst-2', 'inst-3', 'inst-4'])
    // A benchmark's prompts are not kept on disk (fast resume).
    expect(h.instances.load.mock.calls.map((c) => c[4])).toEqual(Array(4).fill({ noDiskCache: true }))
    expect(h.released).toBe(4)
    expect(h.instances.unloadAllLocal).toHaveBeenCalledTimes(2)
    expect(h.saved[h.saved.length - 1].status).toBe('done')
    // Running states were broadcast along the way.
    expect(h.changes.some((r) => r.results.some((x) => x.status === 'running'))).toBe(true)
  })

  it('skips combinations the estimate calls tight when asked to', async () => {
    const h = harness({ estimate: (cfg) => est(cfg.cacheTypeK === 'f32' ? 'tight' : 'fits') })
    await h.runner.start(request([{ key: 'cacheType', values: ['f32', 'q8_0'] }], { skipLikelyOom: true }))
    await finish(h)
    const run = last(h)
    expect(run.results.map((r) => r.status)).toEqual(['skipped', 'ok'])
    expect(run.results[0].estimate?.verdict).toBe('tight')
    expect(h.loads).toHaveLength(1)
    expect(run.status).toBe('done')
  })

  it('tries tight combinations when skipping is off', async () => {
    const h = harness({ estimate: () => est('tight') })
    await h.runner.start(request([{ key: 'cacheType', values: ['f32'] }]))
    await finish(h)
    expect(last(h).results[0].status).toBe('ok')
  })

  it('works out peak VRAM from the baseline per GPU', async () => {
    // Per combination (repeats 1) the sampler is read: baseline, after load, after warm-up, after the timed request, at the end.
    const script: GpuStat[][] = [
      [gpu(0, 1000), gpu(1, 2000)],
      [gpu(0, 1000), gpu(1, 2000)],
      [gpu(0, 5000), gpu(1, 2500)],
      [gpu(0, 6000), gpu(1, 4000)],
      [gpu(0, 5500), gpu(1, 3000)],
      // second combination: the baseline is whatever is in use after the unload
      [gpu(0, 1200), gpu(1, 2100)],
      [gpu(0, 1100), gpu(1, 2000)]
    ]
    const h = harness({ gpus: (n) => script[Math.min(n, script.length - 1)] })
    await h.runner.start(request([{ key: 'cacheType', values: ['f16', 'q8_0'] }]))
    await finish(h)
    const [a, b] = last(h).results
    expect(a.perGpu).toEqual([
      { index: 0, name: 'GPU 0', peakMiB: 5000 },
      { index: 1, name: 'GPU 1', peakMiB: 2000 }
    ])
    expect(a.peakVramMiB).toBe(7000)
    // Never below zero: later readings under the baseline give 0.
    expect(b.perGpu?.map((g) => g.peakMiB)).toEqual([0, 0])
    expect(b.peakVramMiB).toBe(0)
  })

  it('records null VRAM when no GPU is reported', async () => {
    const h = harness({ gpus: () => [] })
    await h.runner.start(request())
    await finish(h)
    expect(last(h).results[0].peakVramMiB).toBeNull()
    expect(last(h).results[0].perGpu).toEqual([])
  })

  it('builds exactly promptTokens tokens and parses the stream (ttft, speeds, draft acceptance)', async () => {
    const h = harness({
      tokens: 400,
      done: [{}, { ttft: 40, promptTps: 800, genTps: 60, draftN: 10, draftAccepted: 7 }, { ttft: 60, promptTps: 900, genTps: 80, draftN: 30, draftAccepted: 25 }]
    })
    await h.runner.start(request([], { prompt: { promptTokens: 64, genTokens: 32, repeats: 2 } }))
    await finish(h)

    expect(h.tokenizeBodies).toHaveLength(1)
    expect(typeof h.tokenizeBodies[0].content).toBe('string')
    expect((h.tokenizeBodies[0].content as string).length).toBeGreaterThanOrEqual(64 * 6)
    expect(h.completions).toHaveLength(3)
    expect((h.completions[0].prompt as number[]).length).toBe(64)
    expect(h.completions[0].n_predict).toBe(8)
    for (const c of h.completions.slice(1)) {
      expect(c).toMatchObject({ n_predict: 32, cache_prompt: false, stream: true, temperature: 0, ignore_eos: true })
      expect(c.prompt).toEqual(Array.from({ length: 64 }, (_, i) => i + 1))
    }
    const r = last(h).results[0]
    expect(r.ttftMs).toBe(50)
    expect(r.promptTps).toBe(850)
    expect(r.genTps).toBe(70)
    expect(r.draftAcceptance).toBeCloseTo(32 / 40)
  })

  it('fails a combination whose request reports no timings, an error, or an HTTP error', async () => {
    for (const done of [[{ noTimings: true }], [{ errorChunk: 'boom' }]]) {
      const h = harness({ done })
      await h.runner.start(request())
      await finish(h)
      expect(last(h).results[0].status).toBe('failed')
      expect(last(h).results[0].error).toBeTruthy()
      expect(last(h).status).toBe('done')
    }
    const h = harness()
    h.deps.fetch = (async (url: string | URL | Request) =>
      String(url).endsWith('/tokenize') ? new Response(JSON.stringify({ tokens: [1, 2, 3] })) : new Response('bad', { status: 500 })) as unknown as typeof fetch
    h.runner = new BenchmarkRunner({ ...h.deps, fetch: h.deps.fetch })
    await h.runner.start(request([], { prompt: { promptTokens: 16, genTokens: 8, repeats: 1 } }))
    await finish(h)
    // Only 3 tokens can ever be built, so the prompt cannot reach the wanted length.
    expect(last(h).results[0].status).toBe('failed')
  })

  it('marks a failed load and carries on with the next combination', async () => {
    const h = harness({ failLoadAt: 1 })
    await h.runner.start(request([{ key: 'cacheType', values: ['f16', 'q8_0'] }]))
    await finish(h)
    const run = last(h)
    expect(run.results.map((r) => r.status)).toEqual(['failed', 'ok'])
    expect(run.results[0].error).toContain('out of memory')
    expect(run.status).toBe('done')
  })

  it('fails a combination whose context is too small for the prompt', async () => {
    const h = harness({ contextLength: 90 })
    await h.runner.start(request([], { prompt: { promptTokens: 64, genTokens: 16, repeats: 1 } }))
    await finish(h)
    const r = last(h).results[0]
    expect(r.status).toBe('failed')
    expect(r.error).toMatch(/context is too small/)
    expect(h.completions).toHaveLength(0)
    expect(h.instances.unload).toHaveBeenCalledWith('inst-1')
  })

  it('divides the context between parallel slots', async () => {
    const h = harness({ contextLength: 190 })
    await h.runner.start(request([], { base: { ...DEFAULT_LOAD_CONFIG, parallel: 2 }, prompt: { promptTokens: 64, genTokens: 16, repeats: 1 } }))
    await finish(h)
    expect(last(h).results[0].status).toBe('failed')
  })

  it('stops mid-run: the rest becomes stopped and everything is unloaded', async () => {
    let started!: () => void
    const inFlight = new Promise<void>((r) => (started = r))
    const h = harness({ hangCompletion: true, onCompletion: () => started() })
    await h.runner.start(request([{ key: 'cacheType', values: ['f16', 'q8_0', 'q4_0'] }]))
    await inFlight
    expect(h.instances.unloadAllLocal).toHaveBeenCalledTimes(1)
    await h.runner.stop()
    const run = last(h)
    expect(run.status).toBe('stopped')
    expect(run.finishedAt).toBeTypeOf('number')
    expect(run.results.map((r) => r.status)).toEqual(['stopped', 'stopped', 'stopped'])
    expect(h.instances.unloadAllLocal.mock.calls.length).toBeGreaterThanOrEqual(2)
    expect(h.instances.unload).toHaveBeenCalledWith('inst-1')
    expect(h.released).toBe(1)
    expect(h.loads).toHaveLength(1)
    expect(h.saved[h.saved.length - 1].status).toBe('stopped')
    expect(h.runner.isRunning()).toBe(false)
  })

  it('stops while a load is still in progress', async () => {
    const h = harness()
    let rejectLoad!: (e: Error) => void
    h.instances.load.mockImplementation(() => new Promise((_, reject) => (rejectLoad = reject)))
    h.instances.unloadAllLocal.mockImplementation(async () => rejectLoad?.(new Error('Load cancelled')))
    await h.runner.start(request([{ key: 'cacheType', values: ['f16', 'q8_0'] }]))
    await vi.waitFor(() => expect(h.instances.load).toHaveBeenCalled())
    await h.runner.stop()
    expect(last(h).results.map((r) => r.status)).toEqual(['stopped', 'stopped'])
    expect(last(h).status).toBe('stopped')
  })

  it('a stop during start-up ends the run as stopped without loading anything', async () => {
    const h = harness()
    let release!: () => void
    const gate = new Promise<void>((r) => (release = r))
    let asked!: () => void
    const askedP = new Promise<void>((r) => (asked = r))
    h.deps.engineVersion = async () => {
      asked()
      await gate
      return 'b1'
    }
    h.runner = new BenchmarkRunner(h.deps)
    const starting = h.runner.start(request([{ key: 'cacheType', values: ['f16', 'q8_0'] }]))
    await askedP
    const stopping = h.runner.stop()
    release()
    await starting
    await stopping
    expect(h.runner.isRunning()).toBe(false)
    expect(h.instances.load).not.toHaveBeenCalled()
    expect(last(h).status).toBe('stopped')
    expect(last(h).results.map((r) => r.status)).toEqual(['stopped', 'stopped'])
    expect(h.saved[h.saved.length - 1].status).toBe('stopped')
  })

  it('refuses a model on a rental, and never touches instances there', async () => {
    const h = harness({ models: [model({ remote: true })] })
    await expect(h.runner.start(request())).rejects.toThrow(/vast\.ai rental/)
    expect(h.runner.isRunning()).toBe(false)
    expect(h.instances.load).not.toHaveBeenCalled()
    expect(h.instances.unloadAllLocal).not.toHaveBeenCalled()
  })

  it('refuses an OpenRouter model, and never touches instances', async () => {
    const h = harness({ models: [model({ cloud: { provider: 'openrouter' } as never })] })
    await expect(h.runner.start(request())).rejects.toThrow(/OpenRouter model cannot be benchmarked/)
    expect(h.runner.isRunning()).toBe(false)
    expect(h.instances.load).not.toHaveBeenCalled()
    expect(h.instances.unloadAllLocal).not.toHaveBeenCalled()
  })

  it('a stop during the baseline reading does not start a load', async () => {
    const h = harness()
    let release!: () => void
    const gate = new Promise<void>((r) => (release = r))
    let asked!: () => void
    const askedP = new Promise<void>((r) => (asked = r))
    h.deps.sampleGpus = async () => {
      asked()
      await gate
      return []
    }
    h.runner = new BenchmarkRunner(h.deps)
    await h.runner.start(request())
    await askedP
    const stopping = h.runner.stop()
    release()
    await stopping
    expect(h.instances.load).not.toHaveBeenCalled()
    expect(last(h).status).toBe('stopped')
    expect(last(h).results[0].status).toBe('stopped')
  })

  it('times out a prompt tokenizing that never answers, and can be stopped while it waits', async () => {
    const hang = (_u: string | URL | Request, init?: RequestInit): Promise<Response> =>
      new Promise((_, reject) => init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError'))))
    const h = harness()
    h.deps.fetch = hang as unknown as typeof fetch
    h.runner = new BenchmarkRunner({ ...h.deps, tokenizeTimeoutMs: 20 })
    await h.runner.start(request())
    await finish(h)
    expect(last(h).results[0].status).toBe('failed')
    expect(last(h).results[0].error).toMatch(/Tokenizing the prompt took longer/)

    const h2 = harness()
    h2.deps.fetch = hang as unknown as typeof fetch
    h2.runner = new BenchmarkRunner(h2.deps)
    await h2.runner.start(request())
    await vi.waitFor(() => expect(h2.instances.baseUrl).toHaveBeenCalled())
    await h2.runner.stop()
    expect(last(h2).status).toBe('stopped')
  })

  it('waits for a reading in flight before the final one', async () => {
    let calls = 0
    const h = harness()
    h.deps.sampleGpus = async () => {
      const n = calls++
      if (n > 0) await new Promise((r) => setTimeout(r, 15))
      return [gpu(0, 1000 + n * 100)]
    }
    h.runner = new BenchmarkRunner({ ...h.deps, sampleIntervalMs: 3 })
    await h.runner.start(request())
    await finish(h)
    const total = calls
    // The memory rises with every reading, so the last one taken must be in the peak.
    expect(last(h).results[0].peakVramMiB).toBe((total - 1) * 100)
    await new Promise((r) => setTimeout(r, 40))
    expect(calls).toBe(total)
  })

  it('keeps going when saving fails and says so on the finished run', async () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    try {
      const h = harness()
      h.deps.store = { save: async () => Promise.reject(new Error('disk full')) }
      h.runner = new BenchmarkRunner(h.deps)
      await h.runner.start(request())
      await finish(h)
      const run = last(h)
      expect(run.status).toBe('done')
      expect(run.results[0].status).toBe('ok')
      expect(run.error).toBe('The results could not be saved: disk full')
      expect(spy).toHaveBeenCalled()
    } finally {
      spy.mockRestore()
    }
  })

  it('ends as failed on an unexpected error and still unloads', async () => {
    const h = harness()
    h.instances.unloadAllLocal.mockRejectedValueOnce(new Error('cannot kill'))
    await h.runner.start(request())
    await finish(h)
    const run = last(h)
    expect(run.status).toBe('failed')
    expect(run.error).toContain('cannot kill')
    expect(h.instances.unloadAllLocal).toHaveBeenCalledTimes(2)
  })

  describe('refuses in start()', () => {
    it('while a run is going', async () => {
      const h = harness({ hangCompletion: true })
      await h.runner.start(request())
      await expect(h.runner.start(request())).rejects.toThrow(/already running/)
      await h.runner.stop()
    })
    it('a bad request', async () => {
      const h = harness()
      await expect(h.runner.start(request([{ key: 'draft', values: [] }]))).rejects.toThrow(/at least one value/i)
      expect(h.runner.isRunning()).toBe(false)
    })
    it('a missing model and a model without info', async () => {
      await expect(harness({ models: [] }).runner.start(request())).rejects.toThrow(/not found/i)
      await expect(harness({ models: [model({ info: null })] }).runner.start(request())).rejects.toThrow(/readable file information/)
    })
    it('MoE offload on a model without experts', async () => {
      const h = harness()
      await expect(h.runner.start(request([{ key: 'cpuMoe', values: ['off', 'all'] }]))).rejects.toThrow(/mixture-of-experts/)
      await expect(harness({ models: [model({ info: { architecture: 'qwen3moe', hasChatTemplate: true, expertCount: 8 } })] }).runner.start(request([{ key: 'cpuMoe', values: ['all'] }]))).resolves.toBeTruthy()
      // 'off' alone is fine on any model.
      await expect(harness().runner.start(request([{ key: 'cpuMoe', values: ['off'] }]))).resolves.toBeTruthy()
    })
    it('draft tokens without a draft', async () => {
      const h = harness()
      await expect(h.runner.start(request([{ key: 'draft', values: ['off', 3] }]))).rejects.toThrow(/draft/i)
      const withDraft = harness({ draftFor: () => ({ path: 'd.gguf', sizeBytes: 1 }) })
      await expect(withDraft.runner.start(request([{ key: 'draft', values: ['off', 3] }]))).resolves.toBeTruthy()
      await withDraft.runner.stop()
    })
  })

  describe('the model gate', () => {
    it('holds it as bench: from start to end, and lets it go when stopped', async () => {
      const h = harness()
      const gate = new ModelGate()
      h.deps.gate = gate
      await h.runner.start(request())
      expect(gate.heldBy()).toBe('bench:run')
      expect(gate.take('chat:1')).toBe('LLM Suite is already writing the hardware benchmark on the computer.')
      await finish(h)
      expect(gate.heldBy()).toBeNull()
      const hang = harness({ hangCompletion: true })
      hang.deps.gate = gate
      await hang.runner.start(request())
      expect(gate.heldBy()).toBe('bench:run')
      await hang.runner.stop()
      expect(gate.heldBy()).toBeNull()
    })

    it('refuses to start while another job holds it, and changes nothing', async () => {
      const h = harness()
      const gate = new ModelGate()
      h.deps.gate = gate
      gate.take('editor:1')
      await expect(h.runner.start(request())).rejects.toThrow('LLM Suite is already writing a Writing action on the computer.')
      expect(h.runner.isRunning()).toBe(false)
      expect(h.instances.load).not.toHaveBeenCalled()
    })

    it('lets it go when the start fails before the run begins', async () => {
      const h = harness()
      const gate = new ModelGate()
      h.deps.gate = gate
      h.deps.store = { save: async () => Promise.reject(new Error('disk full')) }
      h.deps.onChange = () => {
        throw new Error('no window')
      }
      await h.runner.start(request()).catch(() => undefined)
      await finish(h)
      expect(gate.heldBy()).toBeNull()
    })

    it('lets it go when building the run throws after the gate was taken, and a new start can run', async () => {
      const h = harness()
      const gate = new ModelGate()
      h.deps.gate = gate
      const spy = vi.spyOn(globalThis, 'structuredClone').mockImplementationOnce(() => {
        throw new Error('cannot copy')
      })
      try {
        await expect(h.runner.start(request())).rejects.toThrow('cannot copy')
      } finally {
        spy.mockRestore()
      }
      expect(gate.heldBy()).toBeNull()
      expect(h.runner.isRunning()).toBe(false)
      await h.runner.start(request())
      expect(gate.heldBy()).toBe('bench:run')
      await finish(h)
      expect(gate.heldBy()).toBeNull()
    })
  })
})

describe('BenchStore', () => {
  let dir: string
  let file: string
  beforeEach(async () => {
    dir = await mkdtemp(join(tmpdir(), 'bench-store-'))
    file = join(dir, 'benchmarks.json')
  })
  afterEach(async () => {
    await rm(dir, { recursive: true, force: true })
  })

  const run = (id: string, startedAt: number, extra: Partial<BenchmarkRun> = {}): BenchmarkRun => ({
    id,
    modelId: 'm/model.gguf',
    modelName: 'model',
    label: id,
    startedAt,
    status: 'done',
    base: { ...DEFAULT_LOAD_CONFIG },
    axes: [{ key: 'cacheType', values: ['f16', 'q8_0'] }],
    prompt: { promptTokens: 64, genTokens: 16, repeats: 1 },
    skipLikelyOom: false,
    results: [
      { combo: { cacheType: 'f16' }, status: 'ok', genTps: 12.5, peakVramMiB: 100, perGpu: [{ index: 0, name: 'GPU 0', peakMiB: 100 }] },
      { combo: { cacheType: 'q8_0' }, status: 'ok', genTps: 11 }
    ],
    ...extra
  })

  it('round trips calibration fields and still reads old runs', async () => {
    const store = new BenchStore(file)
    const fresh = run('new', 2, { modelSize: 100 })
    fresh.results[0].estimate = { gpuBytes: 100, totalBytes: 100, verdict: 'fits', cpuExpertBytes: 0,
      perGpu: [{ index: 0, bytes: 100 }], kvBytes: 20, contextLength: 4096 }
    fresh.results[0].baselineFree = [{ index: 0, freeMiB: 200 }]
    fresh.results[0].offloadedLayers = { offloaded: 10, total: 10 }
    await store.save(run('old', 1))
    await store.save(fresh)
    const list = await new BenchStore(file).list()
    expect(list[0].modelSize).toBe(100)
    expect(list[0].results[0]).toEqual(fresh.results[0])
    expect(list[1].modelSize).toBeUndefined()
  })

  it('lists newest first and replaces by id', async () => {
    const store = new BenchStore(file)
    await store.save(run('a', 1))
    await store.save(run('b', 3))
    await store.save(run('c', 2))
    await store.save(run('a', 1, { label: 'changed' }))
    const list = await store.list()
    expect(list.map((r) => r.id)).toEqual(['b', 'c', 'a'])
    expect(list[2].label).toBe('changed')
    // It survives a restart.
    const again = await new BenchStore(file).list()
    expect(again.map((r) => r.id)).toEqual(['b', 'c', 'a'])
    expect(again[2].results[0].genTps).toBe(12.5)
  })

  it('keeps only the newest runs', async () => {
    const store = new BenchStore(file, 3)
    for (let i = 1; i <= 5; i++) await store.save(run(`r${i}`, i))
    expect((await store.list()).map((r) => r.id)).toEqual(['r5', 'r4', 'r3'])
    expect(MAX_BENCH_RUNS).toBeGreaterThan(3)
  })

  it('refuses to delete the running run, deletes others, ignores unknown ids', async () => {
    const store = new BenchStore(file)
    await store.list()
    await store.save(run('live', 5, { status: 'running' }))
    await store.save(run('old', 1))
    await expect(store.delete('live')).rejects.toThrow(/Stop the benchmark/)
    await store.delete('old')
    await store.delete('nope')
    expect((await store.list()).map((r) => r.id)).toEqual(['live'])
  })

  it('turns a run left running into stopped when the file is first read', async () => {
    const cut = run('cut', 5, {
      status: 'running',
      results: [
        { combo: { cacheType: 'f16' }, status: 'ok', genTps: 9 },
        { combo: { cacheType: 'q8_0' }, status: 'running' },
        { combo: { cacheType: 'q4_0' }, status: 'pending' }
      ]
    })
    await writeFile(file, JSON.stringify([cut, run('fine', 1)]), 'utf8')
    const list = await new BenchStore(file).list()
    expect(list[0].id).toBe('cut')
    expect(list[0].status).toBe('stopped')
    expect(list[0].results.map((r) => r.status)).toEqual(['ok', 'stopped', 'stopped'])
    expect(list[1].status).toBe('done')
  })

  it('does not cache an empty history when the file cannot be read, and reads it later', async () => {
    const { mkdir } = await import('node:fs/promises')
    await mkdir(file) // a directory where the file should be: reading it fails (EISDIR)
    const store = new BenchStore(file)
    await expect(store.list()).rejects.toThrow()
    await expect(store.save(run('x', 1))).rejects.toThrow()
    await rm(file, { recursive: true })
    await writeFile(file, JSON.stringify([run('real', 1)]), 'utf8')
    expect((await store.list()).map((r) => r.id)).toEqual(['real'])
  })

  it('drops damaged entries and survives a damaged file', async () => {
    await writeFile(file, JSON.stringify([run('ok', 1), { id: 'bad' }, null, 7, { ...run('worse', 2), axes: [{ key: 'nope', values: [1] }] }, { ...run('nobase', 3), base: null }]), 'utf8')
    expect((await new BenchStore(file).list()).map((r) => r.id)).toEqual(['ok'])
    await writeFile(file, '{ not json', 'utf8')
    expect(await new BenchStore(file).list()).toEqual([])
    const store = new BenchStore(file)
    await expect(store.save({ id: 1 })).rejects.toThrow(/Not a benchmark run/)
    await store.save(run('x', 1))
    expect(JSON.parse(await readFile(file, 'utf8'))).toHaveLength(1)
  })
})

describe('the newer load settings in a benchmark', () => {
  const builds: EngineBuildChoice[] = [
    { dir: '', source: 'app', ok: true, version: '13411 (aaaaaaa)' },
    { dir: 'C:/engines/b13500', source: 'updater', ok: true, version: '13500 (bbbbbbb)' },
    { dir: 'C:/engines/broken', source: 'updater', ok: false, error: 'it does not start' }
  ]
  const moeModel = (): ModelEntry => model({ info: { architecture: 'qwen3moe', hasChatTemplate: true, expertCount: 8 } })

  describe('what a combination loads with', () => {
    it('picks the GPU spread: all cards, one card, or one card filled first with a limit', () => {
      expect(comboConfig(DEFAULT_LOAD_CONFIG, { gpus: { mode: 'auto' } }).splitMode).toBe('auto')
      const one = comboConfig(DEFAULT_LOAD_CONFIG, { gpus: { mode: 'single', gpu: 1 } })
      expect([one.splitMode, one.mainGpu]).toEqual(['single', 1])
      const fill = comboConfig(DEFAULT_LOAD_CONFIG, { gpus: { mode: 'fill', gpu: 1, limitGb: 12.5 } })
      expect([fill.splitMode, fill.mainGpu, fill.fillLimitGb]).toEqual(['fill', 1, 12.5])
      expect(comboConfig(DEFAULT_LOAD_CONFIG, { gpus: { mode: 'fill', gpu: 0, limitGb: null } }).fillLimitGb).toBeNull()
    })
    it('the automatic GPU cache is the MoE offload value "cache": the cache on and the offload off; any other value turns it off', () => {
      const base = { ...DEFAULT_LOAD_CONFIG, cpuMoe: 'all' as const, moeCache: false }
      const cache = comboConfig(base, { cpuMoe: 'cache' })
      expect([cache.moeCache, cache.cpuMoe]).toEqual([true, 'off'])
      const all = comboConfig({ ...base, moeCache: true }, { cpuMoe: 'all' })
      expect([all.moeCache, all.cpuMoe]).toEqual([false, 'all'])
      // Not varied: the base's own choice stays.
      expect(comboConfig({ ...base, moeCache: true }, {}).moeCache).toBe(true)
    })
    it('sets faster repeated text and the llama.cpp build', () => {
      expect(comboConfig(DEFAULT_LOAD_CONFIG, { ngramSuffix: true }).ngramSuffix).toBe(true)
      expect(comboConfig({ ...DEFAULT_LOAD_CONFIG, ngramSuffix: true }, { ngramSuffix: false }).ngramSuffix).toBe(false)
      expect(comboConfig(DEFAULT_LOAD_CONFIG, { engineDir: 'C:/engines/b13500' }).engineDir).toBe('C:/engines/b13500')
      expect(comboConfig({ ...DEFAULT_LOAD_CONFIG, engineDir: 'C:/engines/b13500' }, { engineDir: '' }).engineDir).toBe('')
    })
    it('leaves everything else of the base alone and does not change the base', () => {
      const base = { ...DEFAULT_LOAD_CONFIG, engineDir: 'C:/x', fillLimitGb: 8 }
      const cfg = comboConfig(base, { gpus: { mode: 'single', gpu: 1 } })
      expect(cfg.engineDir).toBe('C:/x')
      expect(base.splitMode).toBe(DEFAULT_LOAD_CONFIG.splitMode)
    })
  })

  describe('what a request may ask for', () => {
    it('accepts the new values', () => {
      expect(validAxisValue('cpuMoe', 'cache')).toBe(true)
      expect(validAxisValue('ngramSuffix', true)).toBe(true)
      expect(validAxisValue('ngramSuffix', false)).toBe(true)
      expect(validAxisValue('engineDir', '')).toBe(true)
      expect(validAxisValue('engineDir', 'C:/engines/b13500')).toBe(true)
      expect(validAxisValue('gpus', { mode: 'auto' })).toBe(true)
      expect(validAxisValue('gpus', { mode: 'single', gpu: 0 })).toBe(true)
      expect(validAxisValue('gpus', { mode: 'fill', gpu: 1, limitGb: null })).toBe(true)
      expect(validAxisValue('gpus', { mode: 'fill', gpu: 1, limitGb: 11.5 })).toBe(true)
    })
    it('refuses anything else', () => {
      expect(validAxisValue('cpuMoe', 'cacheish')).toBe(false)
      expect(validAxisValue('ngramSuffix', 'on')).toBe(false)
      expect(validAxisValue('ngramSuffix', 1)).toBe(false)
      expect(validAxisValue('engineDir', 3)).toBe(false)
      expect(validAxisValue('engineDir', null)).toBe(false)
      expect(validAxisValue('engineDir', 'x'.repeat(1001))).toBe(false)
      expect(validAxisValue('engineDir', 'C:/a\0b')).toBe(false)
      for (const bad of [
        'auto',
        null,
        [],
        { mode: 'split' },
        { mode: 'auto', gpu: 0 },
        { mode: 'single' },
        { mode: 'single', gpu: -1 },
        { mode: 'single', gpu: 1.5 },
        { mode: 'single', gpu: 64 },
        { mode: 'single', gpu: 0, extra: 1 },
        { mode: 'fill', gpu: 0 },
        { mode: 'fill', gpu: 0, limitGb: 0 },
        { mode: 'fill', gpu: 0, limitGb: -4 },
        { mode: 'fill', gpu: 0, limitGb: Infinity },
        { mode: 'fill', gpu: 0, limitGb: NaN },
        { mode: 'fill', gpu: 0, limitGb: '12' },
        { mode: 'fill', gpu: 0, limitGb: 5000 }
      ])
        expect(validAxisValue('gpus', bad), JSON.stringify(bad)).toBe(false)
    })
    it('finds the same GPU choice twice whatever the order of its keys', () => {
      const problem = benchRequestProblem({
        axes: [{ key: 'gpus', values: [{ mode: 'fill', gpu: 1, limitGb: 12 }, { limitGb: 12, gpu: 1, mode: 'fill' }] }],
        prompt: { promptTokens: 64, genTokens: 16, repeats: 1 }
      })
      expect(problem).toBe('GPUs has the same value twice.')
      expect(benchRequestProblem({ axes: [{ key: 'gpus', values: [{ mode: 'fill', gpu: 1, limitGb: 12 }, { mode: 'fill', gpu: 1, limitGb: 14 }] }], prompt: { promptTokens: 64, genTokens: 16, repeats: 1 } })).toBeNull()
    })
    it('still stops at 8 values per setting and 48 combinations', () => {
      const nine: BenchAxis = { key: 'gpus', values: Array.from({ length: 9 }, (_, i) => ({ mode: 'single', gpu: i }) as const) }
      expect(benchRequestProblem({ axes: [nine], prompt: { promptTokens: 64, genTokens: 16, repeats: 1 } })).toBe('At most 8 values for GPUs.')
      const axes: BenchAxis[] = [
        { key: 'ngramSuffix', values: [false, true] },
        { key: 'gpus', values: [{ mode: 'auto' }, { mode: 'single', gpu: 0 }, { mode: 'single', gpu: 1 }] },
        { key: 'cpuMoe', values: ['off', 'all', 'cache', 8] },
        { key: 'cacheType', values: ['f16', 'q8_0'] }
      ]
      // 2 x 3 x 4 x 2 = 48 is the most allowed.
      expect(benchRequestProblem({ axes, prompt: { promptTokens: 64, genTokens: 16, repeats: 1 } })).toBeNull()
      expect(benchRequestProblem({ axes: [...axes, { key: 'batchSize', values: [null, 512] }], prompt: { promptTokens: 64, genTokens: 16, repeats: 1 } })).toContain('96 combinations')
    })
  })

  describe('how results are named', () => {
    it('names a GPU spread, the cache, repeated text and a build', () => {
      expect(axisValueLabel('gpus', { mode: 'auto' })).toBe('all GPUs')
      expect(axisValueLabel('gpus', { mode: 'single', gpu: 1 })).toBe('only GPU 1')
      expect(axisValueLabel('gpus', { mode: 'fill', gpu: 1, limitGb: 12.5 })).toBe('fill GPU 1 to 12.5 GB')
      expect(axisValueLabel('gpus', { mode: 'fill', gpu: 0, limitGb: null })).toBe('fill GPU 0 (auto limit)')
      expect(axisValueLabel('cpuMoe', 'cache')).toBe('automatic GPU cache')
      expect(axisValueLabel('ngramSuffix', true)).toBe('on')
      expect(axisValueLabel('ngramSuffix', false)).toBe('off')
      expect(comboLabel({ ngramSuffix: true, gpus: { mode: 'single', gpu: 1 } })).toBe('GPUs only GPU 1 · Faster repeated text on')
    })
    it('names a build by its version, never by a bare path', () => {
      const labels = benchBuildLabels(builds)
      expect(labels).toEqual({ '': 'App engine b13411', 'C:/engines/b13500': 'b13500', 'C:/engines/broken': 'broken' })
      expect(axisValueLabel('engineDir', '', labels)).toBe('App engine b13411')
      expect(axisValueLabel('engineDir', 'C:/engines/b13500', labels)).toBe('b13500')
      // A run saved without names still shows a folder, not the whole path.
      expect(axisValueLabel('engineDir', 'C:/engines/b13500')).toBe('b13500')
      expect(axisValueLabel('engineDir', '')).toBe("app's engine")
      expect(comboLabel({ engineDir: 'C:/engines/b13500' }, labels)).toBe('llama.cpp build b13500')
    })
    it('keeps two builds of one version apart by their folders', () => {
      const twins: EngineBuildChoice[] = [
        { dir: 'C:/a/one', source: 'updater', ok: true, version: '13500 (x)' },
        { dir: 'C:/a/two', source: 'previous', ok: true, version: '13500 (x)' },
        { dir: 'C:/a/three', source: 'updater', ok: true, version: '13500 (y)' }
      ]
      expect(benchBuildLabels(twins)).toEqual({ 'C:/a/one': 'b13500 (one)', 'C:/a/two': 'b13500 (previous)', 'C:/a/three': 'b13500 (three)' })
    })
  })

  describe('the runner', () => {
    it('varies the build among the builds the app offers, and records the build each combination ran on', async () => {
      const h = harness()
      h.deps.engineBuilds = async () => builds
      const started = await h.runner.start(request([{ key: 'engineDir', values: ['', 'C:/engines/b13500'] }]))
      // The run's own build is the base settings' one: the app's engine.
      expect(started.engineVersion).toBe('b9999')
      expect(started.buildLabels).toEqual({ '': 'App engine b13411', 'C:/engines/b13500': 'b13500', 'C:/engines/broken': 'broken' })
      await finish(h)
      expect(h.loads.map((c) => c.engineDir)).toEqual(['', 'C:/engines/b13500'])
      const run = last(h)
      expect(run.results.map((r) => r.status)).toEqual(['ok', 'ok'])
      // Each result names its own build, so a result is never counted as the run's.
      expect(run.results.map((r) => r.engineVersion)).toEqual(['13411 (aaaaaaa)', '13500 (bbbbbbb)'])
      expect(run.engineVersion).toBe('b9999')
    })
    it('marks a build that did not say its version as unknown, not as the run build', async () => {
      const h = harness()
      h.deps.engineBuilds = async () => [builds[0], { dir: 'C:/engines/odd', source: 'updater', ok: true }]
      await h.runner.start(request([{ key: 'engineDir', values: ['', 'C:/engines/odd'] }]))
      await finish(h)
      expect(last(h).results.map((r) => r.engineVersion)).toEqual(['13411 (aaaaaaa)', null])
    })
    it('matches a build folder in any case and with spaces around it', async () => {
      const h = harness()
      h.deps.engineBuilds = async () => builds
      await h.runner.start(request([{ key: 'engineDir', values: ['c:/ENGINES/b13500 '] }]))
      await finish(h)
      expect(last(h).results[0].engineVersion).toBe('13500 (bbbbbbb)')
    })
    it('refuses a build the app does not offer, one that does not work, and any build when it cannot list them', async () => {
      const h = harness()
      h.deps.engineBuilds = async () => builds
      await expect(h.runner.start(request([{ key: 'engineDir', values: ['C:/somewhere/else'] }]))).rejects.toThrow(/not one the app offers/)
      await expect(h.runner.start(request([{ key: 'engineDir', values: ['', 'C:/engines/broken'] }]))).rejects.toThrow(/broken does not work: it does not start/)
      expect(h.runner.isRunning()).toBe(false)
      expect(h.instances.load).not.toHaveBeenCalled()
      const none = harness()
      await expect(none.runner.start(request([{ key: 'engineDir', values: [''] }]))).rejects.toThrow(/could not be listed/)
      const failing = harness()
      failing.deps.engineBuilds = async () => Promise.reject(new Error('no'))
      await expect(failing.runner.start(request([{ key: 'engineDir', values: [''] }]))).rejects.toThrow(/could not be listed/)
      // Nothing is held after a refusal: a new run can start.
      h.deps.engineBuilds = async () => builds
      await expect(h.runner.start(request([{ key: 'engineDir', values: [''] }]))).resolves.toBeTruthy()
      await finish(h)
    })
    it('gives a run on a pinned build that build as its version, not the app engine', async () => {
      const h = harness()
      h.deps.engineBuilds = async () => builds
      const started = await h.runner.start(request([{ key: 'cacheType', values: ['f16'] }], { base: { ...DEFAULT_LOAD_CONFIG, engineDir: 'C:/engines/b13500' } }))
      expect(started.engineVersion).toBe('13500 (bbbbbbb)')
      expect(started.buildLabels?.['C:/engines/b13500']).toBe('b13500')
      await finish(h)
      // Not varied, so the results carry no build of their own.
      expect(last(h).results[0].engineVersion).toBeUndefined()
    })
    it('does not know the version of a pinned build it cannot list', async () => {
      const h = harness()
      const started = await h.runner.start(request([], { base: { ...DEFAULT_LOAD_CONFIG, engineDir: 'C:/engines/b13500' } }))
      expect(started.engineVersion).toBeUndefined()
      await finish(h)
    })
    it('does not ask for the builds when no build is involved', async () => {
      const h = harness()
      h.deps.engineBuilds = vi.fn(async () => builds)
      const started = await h.runner.start(request([{ key: 'cacheType', values: ['f16'] }]))
      expect(h.deps.engineBuilds).not.toHaveBeenCalled()
      expect(started.buildLabels).toBeUndefined()
      await finish(h)
    })

    it('loads each GPU spread with its three settings', async () => {
      const h = harness()
      await h.runner.start(
        request([
          {
            key: 'gpus',
            values: [{ mode: 'auto' }, { mode: 'single', gpu: 1 }, { mode: 'fill', gpu: 1, limitGb: 10 }, { mode: 'fill', gpu: 1, limitGb: null }]
          }
        ])
      )
      await finish(h)
      expect(h.loads.map((c) => [c.splitMode, c.mainGpu, c.fillLimitGb])).toEqual([
        ['auto', DEFAULT_LOAD_CONFIG.mainGpu, DEFAULT_LOAD_CONFIG.fillLimitGb],
        ['single', 1, DEFAULT_LOAD_CONFIG.fillLimitGb],
        ['fill', 1, 10],
        ['fill', 1, null]
      ])
      expect(last(h).results.map((r) => r.status)).toEqual(['ok', 'ok', 'ok', 'ok'])
    })

    it('tries the automatic GPU cache only on a model with experts', async () => {
      await expect(harness().runner.start(request([{ key: 'cpuMoe', values: ['cache'] }]))).rejects.toThrow(/mixture-of-experts/)
      const h = harness({ models: [moeModel()] })
      await h.runner.start(request([{ key: 'cpuMoe', values: ['off', 'all', 'cache'] }], { base: { ...DEFAULT_LOAD_CONFIG, moeCache: true } }))
      await finish(h)
      expect(h.loads.map((c) => [c.cpuMoe, c.moeCache])).toEqual([
        ['off', false],
        ['all', false],
        ['off', true]
      ])
    })

    describe('a build that lacks a setting', () => {
      const skippedLog = (note: string) => (id: string) => (id === 'inst-1' ? ['$ llama-server --model m.gguf', note] : ['$ llama-server --model m.gguf'])
      it('skips a combination whose automatic GPU cache was left out, and says why', async () => {
        const h = harness({ models: [moeModel()] })
        h.instances.getLog = vi.fn(skippedLog('[option skipped] Automatic GPU cache: this llama.cpp build does not have it'))
        await h.runner.start(request([{ key: 'cpuMoe', values: ['cache', 'all'] }]))
        await finish(h)
        const [a, b] = last(h).results
        expect(a.status).toBe('skipped')
        expect(a.error).toBe('Skipped: Automatic GPU cache was left out (this llama.cpp build does not have it), so this combination was not measured as asked.')
        // No numbers were measured, and nothing was asked of the server.
        expect(a.genTps).toBeUndefined()
        expect(a.ttftMs).toBeUndefined()
        expect(h.completions).toHaveLength(2) // the warm-up and the one timed request of the second combination only
        expect(b.status).toBe('ok')
        expect(h.instances.unload.mock.calls.map((c) => c[0])).toEqual(['inst-1', 'inst-2'])
        expect(last(h).status).toBe('done')
      })
      it('still measures the other settings when only the base asks for an option the build lacks', async () => {
        const h = harness()
        h.instances.getLog = vi.fn(skippedLog('[option skipped] Faster repeated text: the extra argument --spec-type sets the speculative decoding type'))
        await h.runner.start(request([{ key: 'cacheType', values: ['f16', 'q8_0'] }], { base: { ...DEFAULT_LOAD_CONFIG, ngramSuffix: true } }))
        await finish(h)
        const [a, b] = last(h).results
        expect(a.status).toBe('ok')
        expect(b.status).toBe('ok')
      })
      it('names every setting that was left out', () => {
        expect(
          leftOutOptions([
            '[option skipped] Automatic GPU cache: no layers go to the GPU.',
            'load_tensors: done',
            '[option skipped] Faster repeated text: this llama.cpp build does not have it'
          ], { cpuMoe: 'cache', ngramSuffix: true })
        ).toBe(
          'Skipped: Automatic GPU cache was left out (no layers go to the GPU) and Faster repeated text was left out (this llama.cpp build does not have it), so this combination was not measured as asked.'
        )
        expect(leftOutOptions(undefined, { ngramSuffix: true })).toBe('')
        expect(leftOutOptions(['$ llama-server', '[option skipped] Something else: x'], { ngramSuffix: true })).toBe('')
      })
      it('measures a combination whose build has the setting', async () => {
        const h = harness()
        h.instances.getLog = vi.fn(() => ['$ llama-server --spec-type ngram-suffix'])
        await h.runner.start(request([{ key: 'ngramSuffix', values: [false, true] }]))
        await finish(h)
        expect(last(h).results.map((r) => r.status)).toEqual(['ok', 'ok'])
        expect(h.loads.map((c) => c.ngramSuffix)).toEqual([false, true])
      })
      it('does not use a skipped combination for the memory corrections', async () => {
        const h = harness({ gpus: () => [gpu(0, 100)] })
        h.instances.getLog = vi.fn(skippedLog('[option skipped] Faster repeated text: this llama.cpp build does not have it'))
        await h.runner.start(request([{ key: 'ngramSuffix', values: [true, false] }]))
        await finish(h)
        expect(last(h).results.map((r) => r.status)).toEqual(['skipped', 'ok'])
      })
    })
  })

  describe('saved runs', () => {
    let dir: string
    beforeEach(async () => {
      dir = await mkdtemp(join(tmpdir(), 'bench-store-new-'))
    })
    afterEach(async () => {
      await rm(dir, { recursive: true, force: true })
    })
    const run = (extra: Partial<BenchmarkRun> = {}): BenchmarkRun => ({
      id: 'r',
      modelId: 'm/model.gguf',
      modelName: 'model',
      label: '',
      startedAt: 1,
      status: 'done',
      base: { ...DEFAULT_LOAD_CONFIG },
      axes: [{ key: 'engineDir', values: ['', 'C:/engines/b13500'] }],
      prompt: { promptTokens: 64, genTokens: 16, repeats: 1 },
      skipLikelyOom: false,
      results: [
        { combo: { engineDir: '' }, status: 'ok', genTps: 10, engineVersion: '13411 (a)' },
        { combo: { engineDir: 'C:/engines/b13500' }, status: 'ok', genTps: 12, engineVersion: null }
      ],
      engineVersion: 'b9999',
      buildLabels: { '': 'App engine b13411', 'C:/engines/b13500': 'b13500' },
      ...extra
    })

    it('keeps the build of each result, including "not said", and the build names', async () => {
      const file = join(dir, 'b.json')
      await new BenchStore(file).save(run())
      const [back] = await new BenchStore(file).list()
      expect(back.results.map((r) => r.engineVersion)).toEqual(['13411 (a)', null])
      expect(back.buildLabels).toEqual({ '': 'App engine b13411', 'C:/engines/b13500': 'b13500' })
      expect(back.engineVersion).toBe('b9999')
    })
    it('keeps the new axes and their values', async () => {
      const file = join(dir, 'b.json')
      const r = run({
        axes: [
          { key: 'gpus', values: [{ mode: 'auto' }, { mode: 'fill', gpu: 1, limitGb: 12.5 }] },
          { key: 'cpuMoe', values: ['cache'] },
          { key: 'ngramSuffix', values: [false, true] }
        ],
        results: [{ combo: { gpus: { mode: 'fill', gpu: 1, limitGb: 12.5 }, cpuMoe: 'cache', ngramSuffix: true }, status: 'skipped', error: 'Skipped: x' }],
        buildLabels: undefined
      })
      await new BenchStore(file).save(r)
      const [back] = await new BenchStore(file).list()
      expect(back.axes).toEqual(r.axes)
      expect(back.results[0].combo).toEqual(r.results[0].combo)
      expect(back.buildLabels).toBeUndefined()
    })
    it('reads a run saved before these settings existed, and refuses one with a bad value for them', async () => {
      const file = join(dir, 'b.json')
      const old = run({ axes: [{ key: 'cacheType', values: ['f16'] }], results: [{ combo: { cacheType: 'f16' }, status: 'ok', genTps: 1 }], buildLabels: undefined })
      const bad = run({ id: 'bad', axes: [{ key: 'gpus', values: [{ mode: 'fill', gpu: 0, limitGb: -1 }] }] })
      await writeFile(file, JSON.stringify([old, bad]), 'utf8')
      const list = await new BenchStore(file).list()
      expect(list.map((r) => r.id)).toEqual(['r'])
      expect(list[0].results[0].engineVersion).toBeUndefined()
    })
  })
})
