import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  aboutAsFast,
  axisValueLabel,
  BENCH_PROMPT_DEFAULTS,
  BENCH_SEED,
  BENCH_TEXT_KINDS,
  benchBuildLabels,
  benchRequestProblem,
  bestResult,
  comboConfig,
  comboCount,
  comboLabel,
  expandCombos,
  headlineOf,
  headlineSpread,
  isNoisy,
  kindResult,
  MAX_BENCH_RUNS,
  noisyKinds,
  spreadOf,
  validAxisValue,
  type BenchActive,
  type BenchAxis,
  type BenchKindResult,
  type BenchmarkRequest,
  type BenchmarkRun,
  type BenchResult,
  type BenchSeriesRequest,
  type BenchTextKind
} from '@shared/benchmark'
import { samplesFromRuns } from '@shared/calibration'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { EngineBuildChoice, GpuStat, LoadConfig, LoadedInstance, MemoryEstimate, ModelEntry } from '@shared/types'
import { BenchmarkRunner, leftOutOptions, type BenchDeps, type BenchEnded } from '../src/main/bench/runner'
import { BenchStore } from '../src/main/bench/store'
import { benchPadding, chatMessages, frameFromTemplate, kindFrame, PADDING_MARK, PADDING_UNIQUE_WORDS, plainChatFrame } from '../src/main/bench/text'
import { ModelGate } from '../src/main/modelGate'
import { chatBusyReason } from '../src/main/writing/adapters'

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
  // One kind of text, so a combination is one warm-up and `repeats` timed requests; the tests of the kinds ask for more.
  prompt: { promptTokens: 512, genTokens: 16, repeats: 1, kinds: ['structured'] },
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

/** The fake server's chat format: each turn between marks, then the start of the answer. */
const chatMl = (messages: { role: string; content: string }[]): string =>
  `${messages.map((m) => `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`).join('')}<|im_start|>assistant\n`

const BOS = 1

interface Harness {
  deps: BenchDeps
  runner: BenchmarkRunner
  loads: LoadConfig[]
  completions: Array<Record<string, unknown>>
  tokenizeBodies: Array<Record<string, unknown>>
  templateBodies: Array<Record<string, unknown>>
  /** The text of token ids the fake tokenizer handed out (the begin-of-text token reads as nothing). */
  detok: (tokens: unknown) => string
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
    /** What /apply-template answers: the conversation in the fake chat format (default), an HTTP error, or what this returns. */
    template?: 'fail' | ((messages: { role: string; content: string }[]) => unknown)
  } = {}
): Harness {
  const h = { loads: [] as LoadConfig[], completions: [] as Array<Record<string, unknown>>, tokenizeBodies: [] as Array<Record<string, unknown>>, templateBodies: [] as Array<Record<string, unknown>>, changes: [] as BenchmarkRun[], saved: [] as BenchmarkRun[], released: 0, clock: { t: 1000 } } as Harness
  let loadN = 0
  let sampleN = 0
  let completionN = 0
  // A tokenizer that can be read back: a piece is any spaces and up to five characters after them, so a word is one to
  // three tokens, and the text of a token list is its pieces joined. add_special puts the begin-of-text token first.
  const pieces: string[] = ['', '']
  const ids = new Map<string, number>()
  const tokenize = (text: string, addSpecial: boolean): number[] => {
    const out = addSpecial ? [BOS] : []
    for (const piece of text.match(/\s*\S{1,5}|\s+/g) ?? []) {
      if (!ids.has(piece)) ids.set(piece, pieces.push(piece) - 1)
      out.push(ids.get(piece)!)
    }
    return out
  }
  h.detok = (tokens) => (tokens as number[]).map((t) => pieces[t]).join('')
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
      return new Response(JSON.stringify({ tokens: tokenize(String(body.content), body.add_special === true) }))
    }
    if (u.endsWith('/apply-template')) {
      h.templateBodies.push(body)
      if (opts.template === 'fail') return new Response('no template', { status: 500 })
      const messages = body.messages as { role: string; content: string }[]
      return new Response(JSON.stringify(opts.template ? opts.template(messages) : { prompt: chatMl(messages) }))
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
      { prompt: { promptTokens: 512, genTokens: 16, repeats: 3, kinds: ['structured'] } }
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
    expect(run.results[0].kinds).toEqual({ structured: { genTps: { median: 20, min: 10, max: 30 }, draftAcceptance: null } })
    expect(run.results[0].promptTps).toBe(200)
    expect(run.results[0].ttftMs).toBe(20)
    expect(run.results[0].estimate).toEqual({ version: 4, gpuBytes: 111, totalBytes: 222, verdict: 'fits', cpuExpertBytes: 5, perGpu: [], kvBytes: 1, contextLength: 4096 })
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
      done: [{}, { ttft: 40, promptTps: 800, genTps: 60, draftN: 10, draftAccepted: 7 }, { ttft: 60, promptTps: 900, genTps: 80, draftN: 30, draftAccepted: 25 }]
    })
    await h.runner.start(request([], { prompt: { promptTokens: 512, genTokens: 32, repeats: 2, kinds: ['structured'] } }))
    await finish(h)

    // The start of the prompt (nothing but the begin-of-text token here), the tail, and the padding once.
    expect(h.tokenizeBodies).toHaveLength(3)
    expect(h.tokenizeBodies[0]).toEqual({ content: '', add_special: true })
    expect(h.tokenizeBodies[1]).toEqual({ content: kindFrame('structured').after })
    expect(typeof h.tokenizeBodies[2].content).toBe('string')
    expect((h.tokenizeBodies[2].content as string).length).toBeGreaterThanOrEqual(512 * 6)
    expect(h.completions).toHaveLength(3)
    expect((h.completions[0].prompt as number[]).length).toBe(512)
    expect(h.completions[0].n_predict).toBe(8)
    for (const c of h.completions.slice(1)) {
      expect(c).toMatchObject({ n_predict: 32, cache_prompt: false, stream: true, temperature: 0, ignore_eos: true })
      // The same prompt every time, of exactly the wanted length.
      expect(c.prompt).toEqual(h.completions[0].prompt)
      expect((c.prompt as number[]).every((t) => Number.isInteger(t))).toBe(true)
    }
    const r = last(h).results[0]
    expect(r.ttftMs).toBe(50)
    expect(r.promptTps).toBe(850)
    expect(r.genTps).toBe(70)
    // Each request's own share of accepted drafts (7/10 and 25/30), then the middle of the two.
    expect(r.kinds?.structured?.draftAcceptance).toEqual({ median: (0.7 + 25 / 30) / 2, min: 0.7, max: 25 / 30 })
    expect(r.draftAcceptance).toBeCloseTo((0.7 + 25 / 30) / 2)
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
    await h.runner.start(request([], { prompt: { promptTokens: 512, genTokens: 8, repeats: 1, kinds: ['structured'] } }))
    await finish(h)
    // Only 3 tokens of padding can ever be built, so the prompt cannot reach the wanted length.
    expect(last(h).results[0].status).toBe('failed')
    expect(last(h).results[0].error).toBe('Could not build a prompt of the wanted length.')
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
    // 512 for the prompt, 16 to write and 16 spare make 544.
    const h = harness({ contextLength: 540 })
    await h.runner.start(request([], { prompt: { promptTokens: 512, genTokens: 16, repeats: 1, kinds: ['structured'] } }))
    await finish(h)
    const r = last(h).results[0]
    expect(r.status).toBe('failed')
    expect(r.error).toMatch(/context is too small/)
    expect(h.completions).toHaveLength(0)
    expect(h.instances.unload).toHaveBeenCalledWith('inst-1')
  })

  it('takes the context llama-server reports as the context of one slot', async () => {
    // Loaded with 1080 for two slots, /props says 540 (544 needed).
    const h = harness({ contextLength: 540 })
    await h.runner.start(request([], { base: { ...DEFAULT_LOAD_CONFIG, parallel: 2 }, prompt: { promptTokens: 512, genTokens: 16, repeats: 1, kinds: ['structured'] } }))
    await finish(h)
    expect(last(h).results[0].status).toBe('failed')
    expect(last(h).results[0].error).toMatch(/context is too small: 540 tokens per slot/)
    // 1088 for two slots is just enough.
    const one = harness({ contextLength: 544 })
    await one.runner.start(request([], { base: { ...DEFAULT_LOAD_CONFIG, parallel: 2 }, prompt: { promptTokens: 512, genTokens: 16, repeats: 1, kinds: ['structured'] } }))
    await finish(one)
    expect(last(one).results[0].status).toBe('ok')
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
      await expect(harness().runner.start(request([{ key: 'draftPMin', values: [null, 0.4] }]))).rejects.toThrow('The minimum draft confidence needs a draft for this model, and there is none.')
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

describe('several models in one queue', () => {
  const three = (): ModelEntry[] => ['a', 'b', 'c'].map((id) => model({ id, name: `Model ${id}` }))
  const queue = (ids = ['a', 'b', 'c'], axes: BenchAxis[] = []): BenchSeriesRequest => ({ requests: ids.map((id) => request(axes, { modelId: id })) })
  /** Counts what the runner does with the gate; a second release would show. */
  const countingGate = (h: Harness): { takes: string[]; releases: number; held: boolean } => {
    const g = { takes: [] as string[], releases: 0, held: false }
    h.deps.gate = {
      take: (holder) => {
        g.takes.push(holder)
        g.held = true
        return () => {
          g.releases++
          g.held = false
        }
      }
    }
    return g
  }
  const loaded = (h: Harness): string[] => h.instances.load.mock.calls.map((c) => c[0] as string)
  /** The last state of every run, in the order they started. */
  const ended = (h: Harness): BenchmarkRun[] => [...new Map(h.changes.map((r) => [r.id, r])).values()]

  it('runs the models in order as ordinary runs of one series, each from its own settings, under one hold of the gate', async () => {
    const h = harness({ models: three() })
    const g = countingGate(h)
    const told: (BenchActive | null)[] = []
    h.deps.onActive = (a) => told.push(a)
    const req = queue(undefined, [{ key: 'cacheType', values: ['f16', 'q8_0'] }])
    req.requests[1].base = { ...DEFAULT_LOAD_CONFIG, contextLength: 4096 }
    const first = await h.runner.startSeries(req)
    expect(first.series).toEqual({ id: expect.any(String), index: 0, modelIds: ['a', 'b', 'c'] })
    await finish(h)
    expect(loaded(h)).toEqual(['a', 'a', 'b', 'b', 'c', 'c'])
    const own = DEFAULT_LOAD_CONFIG.contextLength
    expect(h.loads.map((c) => c.contextLength)).toEqual([own, own, 4096, 4096, own, own])
    const runs = ended(h)
    expect(runs.map((r) => [r.modelId, r.modelName, r.status, r.series?.index])).toEqual([['a', 'Model a', 'done', 0], ['b', 'Model b', 'done', 1], ['c', 'Model c', 'done', 2]])
    expect(new Set(runs.map((r) => r.series?.id))).toEqual(new Set([first.series?.id]))
    expect(new Set(runs.map((r) => r.id)).size).toBe(3)
    expect(g).toEqual({ takes: ['bench:run'], releases: 1, held: false })
    expect(told.map((a) => a && a.index)).toEqual([0, 1, 2, null])
    expect(told[1]).toEqual({ seriesId: first.series?.id, modelIds: ['a', 'b', 'c'], index: 1 })
  })

  it('tokenizes the prompts again for each model', async () => {
    const one = harness({ models: three() })
    await one.runner.startSeries(queue(['a']))
    await finish(one)
    const h = harness({ models: three() })
    await h.runner.startSeries(queue())
    await finish(h)
    expect(h.tokenizeBodies).toHaveLength(one.tokenizeBodies.length * 3)
  })

  it('a benchmark of one model has no series, and says so to the window', async () => {
    const h = harness()
    const g = countingGate(h)
    const told: (BenchActive | null)[] = []
    h.deps.onActive = (a) => told.push(a)
    expect(await h.runner.start(request())).not.toHaveProperty('series')
    await finish(h)
    expect(last(h)).not.toHaveProperty('series')
    expect(told).toEqual([{ seriesId: null, modelIds: ['m/model.gguf'], index: 0 }, null])
    expect(g).toEqual({ takes: ['bench:run'], releases: 1, held: false })
  })

  it('is active between two models, when no run is running: for main’s busy check and for a second start', async () => {
    const h = harness({ models: three() })
    const g = countingGate(h)
    let release!: () => void
    const wait = new Promise<void>((r) => (release = r))
    let versions = 0
    // The second model is being prepared: the first run is over, and the second is not saved yet.
    h.deps.engineVersion = async () => {
      if (++versions === 2) await wait
      return 'b1'
    }
    const busy = chatBusyReason({ busy: false } as never, () => h.runner.isRunning())
    await h.runner.startSeries(queue(['a', 'b']))
    await vi.waitFor(() => expect(versions).toBe(2))
    expect(ended(h).map((r) => r.status)).toEqual(['done'])
    expect(h.runner.isRunning()).toBe(true)
    expect(h.runner.activeNow()).toMatchObject({ modelIds: ['a', 'b'], index: 1 })
    expect(busy()).toBe('LLM Suite is running a benchmark on the computer.')
    expect(g.held).toBe(true)
    await expect(h.runner.start(request([], { modelId: 'c' }))).rejects.toThrow(/already running/)
    await expect(h.runner.startSeries(queue(['c']))).rejects.toThrow(/already running/)
    release()
    await finish(h)
    expect(busy()).toBeNull()
    expect(ended(h).map((r) => r.status)).toEqual(['done', 'done'])
  })

  describe('checks everything before anything is unloaded', () => {
    const refused = async (h: Harness, req: BenchSeriesRequest, why: RegExp): Promise<void> => {
      const g = countingGate(h)
      await expect(h.runner.startSeries(req)).rejects.toThrow(why)
      expect(h.instances.unloadAllLocal).not.toHaveBeenCalled()
      expect(h.instances.load).not.toHaveBeenCalled()
      expect(h.changes).toEqual([])
      expect(g.takes.length).toBe(g.releases)
      expect(h.runner.isRunning()).toBe(false)
    }
    it('a later model that cannot run, by its name', async () => {
      await refused(harness({ models: [three()[0], model({ id: 'b', name: 'Model b', remote: true })] }), queue(['a', 'b']), /^Model b: A model on a vast\.ai rental/)
      await refused(harness({ models: three() }), queue(['a', 'gone']), /^gone: Model not found/)
      const moe = queue(['a', 'b'])
      moe.requests[1].axes = [{ key: 'cpuMoe', values: ['all'] }]
      await refused(harness({ models: three() }), moe, /^Model b: MoE offload needs/)
    })
    it('a build that only a later model varies', async () => {
      const h = harness({ models: three() })
      h.deps.engineBuilds = async () => [{ dir: '', source: 'app', ok: true, version: '1' }]
      const req = queue(['a', 'b'])
      req.requests[1].axes = [{ key: 'engineDir', values: ['C:/nowhere'] }]
      const g = countingGate(h)
      await expect(h.runner.startSeries(req)).rejects.toThrow(/not one the app offers/)
      expect(h.instances.unloadAllLocal).not.toHaveBeenCalled()
      expect(g).toEqual({ takes: ['bench:run'], releases: 1, held: false })
      expect(h.runner.isRunning()).toBe(false)
    })
    it('no models, too many, the same one twice, and a queue the models are not part of', async () => {
      await refused(harness(), { requests: [] }, /at least one model/)
      await refused(harness(), null as never, /at least one model/)
      await refused(harness(), queue(['1', '2', '3', '4', '5', '6', '7', '8', '9']), /at most 8/)
      await refused(harness({ models: three() }), queue(['a', 'a']), /same model twice/)
      await refused(harness({ models: three() }), { ...queue(['a']), series: { id: 's', modelIds: ['b', 'c'] } }, /not part of that queue/)
    })
  })

  describe('one model’s trouble does not stop the others', () => {
    it('a model that does not load', async () => {
      const h = harness({ models: three(), failLoadAt: 2 })
      await h.runner.startSeries(queue())
      await finish(h)
      expect(ended(h).map((r) => [r.status, r.results[0].status])).toEqual([['done', 'ok'], ['done', 'failed'], ['done', 'ok']])
    })

    it('a model deleted or changed meanwhile gets a failed run', async () => {
      const models = three()
      const h = harness({ models })
      h.deps.onActive = (a) => {
        if (a?.index !== 1) return
        models.splice(1, 1)
        models[1] = { ...models[1], sizeBytes: 5 }
      }
      const g = countingGate(h)
      await h.runner.startSeries(queue())
      await finish(h)
      expect(loaded(h)).toEqual(['a'])
      const [, gone, changed] = ended(h)
      expect(gone).toMatchObject({ modelId: 'b', modelName: 'Model b', status: 'failed', error: 'Model not found.', series: { index: 1 } })
      expect(gone.finishedAt).toBeTypeOf('number')
      expect(changed).toMatchObject({ modelId: 'c', status: 'failed', error: 'The model file changed after the benchmark was started.' })
      expect(h.saved.filter((r) => r.status === 'failed').map((r) => r.modelId)).toEqual(['b', 'c'])
      expect(g.releases).toBe(1)
    })

    it('a throw while the second model is prepared', async () => {
      const h = harness({ models: three() })
      const g = countingGate(h)
      let versions = 0
      h.deps.engineVersion = () => {
        if (++versions === 2) throw new Error('engine gone')
        return Promise.resolve('b1')
      }
      await h.runner.startSeries(queue())
      await finish(h)
      expect(ended(h).map((r) => [r.modelId, r.status, r.error])).toEqual([['a', 'done', undefined], ['b', 'failed', 'engine gone'], ['c', 'done', undefined]])
      expect(loaded(h)).toEqual(['a', 'c'])
      expect(g).toEqual({ takes: ['bench:run'], releases: 1, held: false })
    })

    it('a run that cannot even be copied for saving: the gate is still released once', async () => {
      const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined)
      const real = globalThis.structuredClone
      const clone = vi.spyOn(globalThis, 'structuredClone').mockImplementation(((v: BenchmarkRun) => {
        if (v?.modelId === 'b') throw new Error('cannot copy')
        return real(v)
      }) as typeof structuredClone)
      try {
        const h = harness({ models: three() })
        const g = countingGate(h)
        await h.runner.startSeries(queue())
        await finish(h)
        expect(ended(h).map((r) => [r.modelId, r.status])).toEqual([['a', 'done'], ['c', 'done']])
        expect(g).toEqual({ takes: ['bench:run'], releases: 1, held: false })
      } finally {
        clone.mockRestore()
        spy.mockRestore()
      }
    })

    it('a save error is told on its own run only', async () => {
      const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined)
      try {
        const h = harness({ models: three() })
        h.deps.store = { save: async (r) => (r.modelId === 'a' ? Promise.reject(new Error('disk full')) : undefined) }
        await h.runner.startSeries(queue())
        await finish(h)
        expect(ended(h).map((r) => r.error)).toEqual(['The results could not be saved: disk full', undefined, undefined])
      } finally {
        spy.mockRestore()
      }
    })
  })

  describe('Stop ends the whole queue', () => {
    it('during the first model', async () => {
      let started!: () => void
      const inFlight = new Promise<void>((r) => (started = r))
      const h = harness({ models: three(), hangCompletion: true, onCompletion: () => started() })
      const g = countingGate(h)
      await h.runner.startSeries(queue())
      await inFlight
      await h.runner.stop()
      expect(loaded(h)).toEqual(['a'])
      expect(ended(h).map((r) => [r.modelId, r.status])).toEqual([['a', 'stopped']])
      expect(h.instances.unload).toHaveBeenCalledWith('inst-1')
      expect(g).toEqual({ takes: ['bench:run'], releases: 1, held: false })
      expect(h.runner.isRunning()).toBe(false)
    })

    it('while the first model is being unloaded', async () => {
      const h = harness({ models: three() })
      const g = countingGate(h)
      let release!: () => void
      const wait = new Promise<void>((r) => (release = r))
      let calls = 0
      // 1: before the first model; 2: after it.
      h.instances.unloadAllLocal.mockImplementation(async () => (++calls === 2 ? wait : undefined))
      await h.runner.startSeries(queue())
      await vi.waitFor(() => expect(calls).toBe(2))
      const stopping = h.runner.stop()
      expect(g.held).toBe(true)
      release()
      await stopping
      expect(loaded(h)).toEqual(['a'])
      // The first model was measured in full; the others never got a run.
      expect(ended(h).map((r) => [r.modelId, r.status])).toEqual([['a', 'done']])
      expect(g.releases).toBe(1)
    })

    it('while the next model is prepared, before it has a run', async () => {
      const h = harness({ models: three() })
      const g = countingGate(h)
      let release!: () => void
      const wait = new Promise<void>((r) => (release = r))
      let versions = 0
      h.deps.engineVersion = async () => {
        if (++versions === 2) await wait
        return 'b1'
      }
      await h.runner.startSeries(queue())
      await vi.waitFor(() => expect(versions).toBe(2))
      const stopping = h.runner.stop()
      release()
      await stopping
      expect(loaded(h)).toEqual(['a'])
      expect(ended(h).map((r) => [r.modelId, r.status])).toEqual([['a', 'done']])
      expect(g.releases).toBe(1)
      // Nothing is left over from the stop: a new benchmark runs to its end.
      await h.runner.start(request([], { modelId: 'c' }))
      await finish(h)
      expect(last(h)).toMatchObject({ modelId: 'c', status: 'done' })
    })
  })

  it('runs models again as part of the same queue, keeping their place in it', async () => {
    const h = harness({ models: three() })
    const again = await h.runner.startSeries({ ...queue(['c']), series: { id: 'old', modelIds: ['a', 'b', 'c'] } })
    expect(again.series).toEqual({ id: 'old', index: 2, modelIds: ['a', 'b', 'c'] })
    await finish(h)
  })

  it('says once that it ended, with every run, also when a model failed and when that throws', async () => {
    const h = harness({ models: three(), failLoadAt: 2 })
    const g = countingGate(h)
    const told: BenchEnded[] = []
    h.deps.onEnded = (e) => {
      told.push(e)
      throw new Error('no notifications')
    }
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    await h.runner.startSeries(queue())
    await finish(h)
    await vi.waitFor(() => expect(told).toHaveLength(1))
    expect(told[0]).toMatchObject({ models: 3, stopped: false })
    expect(told[0].runs.map((r) => [r.modelId, r.results.some((x) => x.status === 'ok')])).toEqual([['a', true], ['b', false], ['c', true]])
    expect(g).toEqual({ takes: ['bench:run'], releases: 1, held: false })
    // One model: the next start works, and is its own end.
    await h.runner.start(request([], { modelId: 'a' }))
    await finish(h)
    await vi.waitFor(() => expect(told).toHaveLength(2))
    expect(told[1]).toMatchObject({ models: 1, stopped: false, runs: [{ modelId: 'a', status: 'done' }] })
    warn.mockRestore()
  })

  it('ends as stopped after Stop, once', async () => {
    let started!: () => void
    const inFlight = new Promise<void>((r) => (started = r))
    const h = harness({ models: three(), hangCompletion: true, onCompletion: () => started() })
    const told: BenchEnded[] = []
    h.deps.onEnded = (e) => void told.push(e)
    await h.runner.startSeries(queue())
    await inFlight
    await h.runner.stop()
    await finish(h)
    await vi.waitFor(() => expect(told).toHaveLength(1))
    expect(told[0]).toMatchObject({ models: 3, stopped: true })
    expect(told[0].runs).toHaveLength(1)
  })
})

/** The words of a text as a reader sees them: lower case, no punctuation. */
const plainWords = (text: string): string[] => text.toLowerCase().replace(/[^a-z0-9\s]/g, '').split(/\s+/).filter(Boolean)

/** How many passages of `n` words occur more than once. */
function repeatedPassages(words: string[], n: number): number {
  const seen = new Set<string>()
  let repeats = 0
  for (let i = 0; i + n <= words.length; i++) {
    const passage = words.slice(i, i + n).join(' ')
    if (seen.has(passage)) repeats++
    seen.add(passage)
  }
  return repeats
}

describe('draft length and minimum confidence together', () => {
  const draft: BenchAxis = { key: 'draft', values: ['off', 2, 7] }
  const pMin: BenchAxis = { key: 'draftPMin', values: [null, 0.35, 0.45] }

  it('measures "off" once, whichever of the two comes first', () => {
    const want = [{ draft: 'off' }, ...[2, 7].flatMap((d) => pMin.values.map((p) => ({ draft: d, draftPMin: p })))]
    expect(expandCombos([draft, pMin])).toEqual(want)
    const other = expandCombos([pMin, draft])
    expect(other).toHaveLength(want.length)
    expect(other).toEqual(expect.arrayContaining(want))
  })
  it('counts the combinations it makes', () => {
    const cache: BenchAxis = { key: 'cacheType', values: ['f16', 'q8_0'] }
    const lists: BenchAxis[][] = [[], [draft], [pMin], [draft, pMin], [cache, pMin, draft], [{ key: 'draft', values: ['off'] }, pMin, cache], [{ key: 'draft', values: [2, 7] }, pMin], [draft, { key: 'draftPMin', values: [] }]]
    for (const axes of lists) expect(comboCount(axes), JSON.stringify(axes)).toBe(expandCombos(axes).length)
    expect(comboCount([cache, draft, pMin])).toBe(14)
  })
  it('loads each one with its own values', async () => {
    const h = harness({ draftFor: () => ({ path: 'd.gguf', sizeBytes: 1, kind: 'dflash' }) })
    await h.runner.start(request([draft, pMin]))
    await finish(h)
    expect(h.loads.map((c) => [c.useDraft, c.useDraft ? c.draftTokens : null, c.useDraft ? c.draftPMin : null])).toEqual([
      [false, null, null],
      [true, 2, null], [true, 2, 0.35], [true, 2, 0.45],
      [true, 7, null], [true, 7, 0.35], [true, 7, 0.45]
    ]) // prettier-ignore
  })
})

describe('the text of the prompts', () => {
  describe('the padding', () => {
    it('is the same text every time, and a longer padding starts with the shorter one', () => {
      const a = benchPadding(20_000)
      expect(benchPadding(20_000)).toBe(a)
      expect(a.length).toBeGreaterThanOrEqual(20_000)
      expect(benchPadding(60_000).startsWith(a)).toBe(true)
      expect(benchPadding(1).length).toBeGreaterThan(20)
    })
    it('never repeats a long passage', () => {
      // Enough for the longest prompt (8192 tokens): well over 6,000 words.
      const words = plainWords(benchPadding(8192 * 6))
      expect(words.length).toBeGreaterThan(6000)
      expect(repeatedPassages(words.slice(0, 6000), 12)).toBe(0)
      expect(repeatedPassages(words, 12)).toBe(0)
      // The generator's own promise is stricter.
      expect(repeatedPassages(words, PADDING_UNIQUE_WORDS)).toBe(0)
      // The check itself finds a repeat: the old prompt was one sentence over and over.
      const old = 'The quick brown fox jumps over the lazy dog while a gentle river carries autumn leaves past the old stone bridge. '
      expect(repeatedPassages(plainWords(old.repeat(3)), 12)).toBeGreaterThan(0)
    })
    it('reads as sentences in paragraphs, from many different words', () => {
      const text = benchPadding(30_000)
      const paragraphs = text.split('\n\n')
      expect(paragraphs.length).toBeGreaterThan(20)
      for (const p of paragraphs) expect(p).toMatch(/^[A-Z0-9].*\.$/s)
      const sentences = text.split(/(?<=\.)\s+/)
      expect(new Set(sentences).size).toBe(sentences.length)
      expect(new Set(plainWords(text)).size).toBeGreaterThan(400)
    })
  })

  describe('what the model is asked to write', () => {
    it('conversation: pasted notes in an earlier turn, then a question that asks for a practical explanation', () => {
      const messages = chatMessages()
      expect(messages.map((m) => m.role)).toEqual(['user', 'assistant', 'user'])
      expect(messages[0].content.split(PADDING_MARK)).toHaveLength(2)
      expect(messages[2].content).toMatch(/explain, in practical terms/)
      expect(messages[1].content + messages[2].content).not.toContain(PADDING_MARK)
    })
    it('cuts a templated conversation where the padding goes, or says it cannot', () => {
      const frame = frameFromTemplate(chatMl(chatMessages()))
      expect(frame?.before.startsWith('<|im_start|>user\n')).toBe(true)
      expect(frame?.after.endsWith('<|im_start|>assistant\n')).toBe(true)
      expect(frame!.before + PADDING_MARK + frame!.after).toBe(chatMl(chatMessages()))
      // A template that drops the earlier turns, or writes them twice, cannot be used.
      expect(frameFromTemplate(chatMl(chatMessages().slice(2)))).toBeNull()
      expect(frameFromTemplate(chatMl([...chatMessages(), ...chatMessages()]))).toBeNull()
    })
    it('conversation without a template: the same turns as plain lines, ending where the answer starts', () => {
      const plain = plainChatFrame()
      expect(plain.before.startsWith('User: ')).toBe(true)
      expect(plain.after.endsWith('\n\nAssistant:')).toBe(true)
      expect(plain.after).toContain(`User: ${chatMessages()[2].content}`)
      expect(plain.before + plain.after).not.toContain(PADDING_MARK)
    })
    it('structured: the start of a JSON list with complete records and no end', () => {
      const { before, after } = kindFrame('structured')
      expect(before).toBe('')
      const list = after.slice(after.indexOf('['))
      expect(list.endsWith('},\n')).toBe(true)
      const records = JSON.parse(`${list.replace(/,\n$/, '\n')}]`) as Record<string, unknown>[]
      expect(records.length).toBeGreaterThanOrEqual(3)
      for (const r of records) expect(Object.keys(r)).toEqual(Object.keys(records[0]))
    })
    it('prose: the opening paragraphs of a story, ending between paragraphs', () => {
      const { before, after } = kindFrame('prose')
      expect(before).toBe('')
      expect(after.endsWith('.\n\n')).toBe(true)
      expect(after.trim().split('\n\n').length).toBeGreaterThanOrEqual(5)
    })
    it('keeps each tail to a few hundred tokens, so it fits the shortest prompt', () => {
      // About four characters to a token; the shortest prompt is 512 tokens.
      for (const text of [kindFrame('structured').after, kindFrame('prose').after, kindFrame('copy').before + kindFrame('copy').after, plainChatFrame().before + plainChatFrame().after, chatMl(chatMessages())])
        expect(text.length / 4).toBeLessThan(400)
    })
  })
})

describe('kinds of text in a run', () => {
  const all = (extra: Partial<BenchmarkRequest['prompt']> = {}): BenchmarkRequest['prompt'] => ({ promptTokens: 512, genTokens: 24, repeats: 2, kinds: [...BENCH_PROMPT_DEFAULTS.kinds], ...extra })
  /** The timed requests (everything after the warm-up) with the kind each one wrote, by its sampling and order. */
  const timedOf = (h: Harness): Array<Record<string, unknown>> => h.completions.slice(1)

  it('times every kind `repeats` times after one warm-up, each with its own sampling', async () => {
    const h = harness()
    await h.runner.start(request([], { prompt: all() }))
    await finish(h)
    expect(h.completions).toHaveLength(1 + 3 * 2)
    // The warm-up is short and written like the first kind.
    expect(h.completions[0]).toMatchObject({ n_predict: 8, temperature: 0.6, seed: BENCH_SEED, ignore_eos: true, cache_prompt: false })
    const [c1, c2, s1, s2, p1, p2] = timedOf(h)
    for (const c of [c1, c2, p1, p2]) expect(c).toMatchObject({ temperature: 0.6, seed: BENCH_SEED })
    for (const c of [s1, s2]) {
      expect(c.temperature).toBe(0)
      expect('seed' in c).toBe(false)
    }
    for (const c of timedOf(h)) expect(c).toMatchObject({ n_predict: 24, ignore_eos: true, cache_prompt: false, stream: true })
    expect(last(h).results[0].status).toBe('ok')
    expect(Object.keys(last(h).results[0].kinds ?? {})).toEqual(['conversation', 'structured', 'prose'])
    expect(last(h).prompt.kinds).toEqual(['conversation', 'structured', 'prose'])
  })

  it('measures only the kinds asked for, in the fixed order', async () => {
    const h = harness()
    await h.runner.start(request([], { prompt: all({ kinds: ['prose', 'structured'], repeats: 1 }) }))
    await finish(h)
    expect(h.completions.map((c) => c.temperature)).toEqual([0, 0, 0.6])
    expect(h.templateBodies).toHaveLength(0)
    expect(Object.keys(last(h).results[0].kinds ?? {})).toEqual(['structured', 'prose'])
    expect(last(h).chatLayout).toBeUndefined()
  })

  it('copying: measured only when asked for, last and at temperature 0, with the notes to copy in the prompt', async () => {
    // It is the best case for drafting, so it does not lift the headline speed of a run nobody asked it for.
    expect(BENCH_PROMPT_DEFAULTS.kinds).toEqual(['conversation', 'structured', 'prose'])
    expect(BENCH_TEXT_KINDS).toEqual([...BENCH_PROMPT_DEFAULTS.kinds, 'copy'])
    for (const promptTokens of [512, 2048]) {
      const h = harness()
      await h.runner.start(request([], { prompt: all({ promptTokens, repeats: 1, kinds: ['copy', 'prose'] }) }))
      await finish(h)
      const [prose, copy] = timedOf(h)
      expect(prose).toMatchObject({ temperature: 0.6, seed: BENCH_SEED })
      expect(copy.temperature).toBe(0)
      expect('seed' in copy).toBe(false)
      expect(Object.keys(last(h).results[0].kinds ?? {})).toEqual(['prose', 'copy'])
      expect(copy.prompt).toHaveLength(promptTokens)
      const text = h.detok(copy.prompt)
      const { before, after } = kindFrame('copy')
      expect(text.startsWith(before)).toBe(true)
      expect(text.endsWith(after)).toBe(true)
      const notes = text.slice(before.length, text.length - after.length)
      expect(benchPadding(promptTokens * 6).startsWith(notes)).toBe(true)
      // The copy has begun with the notes' first sentence, and most of the prompt is left to copy.
      const begun = after.slice(after.lastIndexOf('\n\n') + 2)
      expect(begun).toMatch(/^[A-Z].*\.$/)
      expect(notes.startsWith(begun)).toBe(true)
      expect(notes.length - begun.length).toBeGreaterThan(text.length / 2)
    }
  })

  it('cuts only the padding: every prompt has exactly the wanted length and its tail whole', async () => {
    for (const promptTokens of [512, 2048]) {
      const h = harness()
      await h.runner.start(request([], { prompt: all({ promptTokens, repeats: 1 }) }))
      await finish(h)
      const [conversation, structured, prose] = timedOf(h).map((c) => c.prompt as number[])
      const padding = benchPadding(promptTokens * 6)
      const tails = { structured: kindFrame('structured').after, prose: kindFrame('prose').after }
      for (const [kind, prompt] of [['structured', structured], ['prose', prose]] as const) {
        expect(prompt).toHaveLength(promptTokens)
        // The begin-of-text token once, at the very start.
        expect(prompt.filter((t) => t === BOS)).toEqual([BOS])
        expect(prompt[0]).toBe(BOS)
        const text = h.detok(prompt)
        expect(text.endsWith(tails[kind])).toBe(true)
        const padded = text.slice(0, text.length - tails[kind].length)
        expect(padded.length).toBeGreaterThan(100)
        expect(padding.startsWith(padded)).toBe(true)
      }
      expect(conversation).toHaveLength(promptTokens)
      expect(conversation.filter((t) => t === BOS)).toEqual([BOS])
      const frame = frameFromTemplate(chatMl(chatMessages()))!
      const chat = h.detok(conversation)
      expect(chat.startsWith(frame.before)).toBe(true)
      expect(chat.endsWith(frame.after)).toBe(true)
      expect(chat).not.toContain(PADDING_MARK)
      expect(padding.startsWith(chat.slice(frame.before.length, chat.length - frame.after.length))).toBe(true)
      expect(last(h).chatLayout).toBe('template')
      expect(h.saved[h.saved.length - 1].chatLayout).toBe('template')
    }
  })

  it('builds the prompts once and measures every combination with the same ones', async () => {
    const h = harness()
    await h.runner.start(request([{ key: 'cacheType', values: ['f16', 'q8_0'] }], { prompt: all({ repeats: 1 }) }))
    await finish(h)
    expect(h.templateBodies).toHaveLength(1)
    expect(h.templateBodies[0].messages).toEqual(chatMessages())
    // Per kind its two ends, and the padding once.
    expect(h.tokenizeBodies).toHaveLength(7)
    expect(h.tokenizeBodies.filter((b) => b.add_special === true)).toHaveLength(3)
    expect(h.completions).toHaveLength(8)
    expect(h.completions.slice(4).map((c) => c.prompt)).toEqual(h.completions.slice(0, 4).map((c) => c.prompt))
    // A new run builds them again: another model may be loaded by then.
    await h.runner.start(request([], { prompt: all({ repeats: 1 }) }))
    await finish(h)
    expect(h.templateBodies).toHaveLength(2)
  })

  describe('when the chat template cannot be applied', () => {
    const cases: Array<[string, Parameters<typeof harness>[0]]> = [
      ['the server refuses', { template: 'fail' }],
      ['the answer has no prompt', { template: () => ({ error: 'nope' }) }],
      ['the template drops the earlier turns', { template: (m) => ({ prompt: chatMl(m.slice(-1)) }) }]
    ]
    for (const [name, opts] of cases)
      it(`lays the conversation out as plain User and Assistant lines when ${name}`, async () => {
        const h = harness(opts)
        await h.runner.start(request([{ key: 'cacheType', values: ['f16', 'q8_0'] }], { prompt: all({ kinds: ['conversation'], repeats: 1 }) }))
        await finish(h)
        expect(last(h).results.map((r) => r.status)).toEqual(['ok', 'ok'])
        expect(last(h).chatLayout).toBe('plain')
        // Asked once, and the answer is kept for the whole run, so every combination gets the same prompt.
        expect(h.templateBodies).toHaveLength(1)
        const plain = plainChatFrame()
        for (const c of h.completions) {
          const prompt = c.prompt as number[]
          expect(prompt).toHaveLength(512)
          const text = h.detok(prompt)
          expect(text.startsWith(plain.before)).toBe(true)
          expect(text.endsWith(plain.after)).toBe(true)
          expect(text).not.toContain('<|im_start|>')
        }
      })
    it('is stopped, not laid out plain, when the run is stopped while the template is asked', async () => {
      const h = harness()
      const real = h.deps.fetch!
      let asked!: () => void
      const askedP = new Promise<void>((r) => (asked = r))
      h.deps.fetch = ((url: string | URL | Request, init?: RequestInit) => {
        if (!String(url).endsWith('/apply-template')) return real(url, init)
        asked()
        return new Promise<Response>((_, reject) => init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError'))))
      }) as typeof fetch
      h.runner = new BenchmarkRunner(h.deps)
      await h.runner.start(request([], { prompt: all({ kinds: ['conversation'] }) }))
      await askedP
      await h.runner.stop()
      expect(last(h).status).toBe('stopped')
      expect(last(h).chatLayout).toBeUndefined()
      expect(h.completions).toHaveLength(0)
    })
  })

  it('fails a combination whose own text is longer than the prompt, and says so', async () => {
    const h = harness({ template: (m) => ({ prompt: `${'A long system prompt of the template. '.repeat(120)}${chatMl(m)}` }) })
    await h.runner.start(request([], { prompt: all({ kinds: ['conversation'] }) }))
    await finish(h)
    const r = last(h).results[0]
    expect(r.status).toBe('failed')
    expect(r.error).toMatch(/^The prompt length of 512 tokens is too short for the conversation text, which is \d+ tokens without any padding\. Pick a longer prompt\.$/)
    expect(h.completions).toHaveLength(0)
  })

  it('records the median and the spread of each kind, and the mean of the medians as the headline', async () => {
    const h = harness({
      done: [
        { genTps: 999, promptTps: 9, ttft: 999 }, // the warm-up counts for nothing
        // conversation: a draft that is accepted about half the time
        { genTps: 40, promptTps: 500, ttft: 10, draftN: 10, draftAccepted: 5 },
        { genTps: 44, promptTps: 520, ttft: 30, draftN: 10, draftAccepted: 7 },
        { genTps: 42, promptTps: 510, ttft: 20, draftN: 10, draftAccepted: 6 },
        // structured: nearly every draft accepted, and much faster
        { genTps: 100, promptTps: 530, ttft: 40, draftN: 20, draftAccepted: 18 },
        { genTps: 90, promptTps: 540, ttft: 50, draftN: 20, draftAccepted: 19 },
        { genTps: 95, promptTps: 550, ttft: 60, draftN: 20, draftAccepted: 17 },
        // prose: nothing was drafted
        { genTps: 30, promptTps: 560, ttft: 70 },
        { genTps: 30, promptTps: 570, ttft: 80 },
        { genTps: 33, promptTps: 580, ttft: 90 }
      ]
    })
    await h.runner.start(request([], { prompt: all({ repeats: 3 }) }))
    await finish(h)
    const r = last(h).results[0]
    expect(r.kinds?.conversation?.genTps).toEqual({ median: 42, min: 40, max: 44 })
    expect(r.kinds?.structured?.genTps).toEqual({ median: 95, min: 90, max: 100 })
    expect(r.kinds?.prose?.genTps).toEqual({ median: 30, min: 30, max: 33 })
    expect(r.kinds?.conversation?.draftAcceptance).toEqual({ median: 0.6, min: 0.5, max: 0.7 })
    expect(r.kinds?.structured?.draftAcceptance).toEqual({ median: 0.9, min: 0.85, max: 0.95 })
    expect(r.kinds?.prose?.draftAcceptance).toBeNull()
    expect(r.genTps).toBeCloseTo((42 + 95 + 30) / 3)
    // Of the kinds that drafted.
    expect(r.draftAcceptance).toBeCloseTo((0.6 + 0.9) / 2)
    // Prompt speed and time to first token: the middle of all nine timed requests.
    expect(r.promptTps).toBe(540)
    expect(r.ttftMs).toBe(50)
    // What was saved is what was shown.
    expect(h.saved[h.saved.length - 1].results[0]).toEqual(r)
  })

  describe('refuses in start()', () => {
    const refused = (prompt: unknown): Promise<unknown> => harness().runner.start(request([], { prompt: prompt as BenchmarkRequest['prompt'] }))
    it('a request that does not say what to write', async () => {
      await expect(refused({ promptTokens: 512, genTokens: 16, repeats: 1 })).rejects.toThrow('Pick at least one kind of text to write.')
      await expect(refused(all({ kinds: [] }))).rejects.toThrow('Pick at least one kind of text to write.')
    })
    it('a kind it does not know, the same kind twice, and a prompt too short for the kinds', async () => {
      await expect(refused(all({ kinds: ['poetry' as BenchTextKind] }))).rejects.toThrow('Text to write: "poetry" is not allowed.')
      await expect(refused({ ...all(), kinds: 'prose' })).rejects.toThrow('Pick at least one kind of text to write.')
      await expect(refused(all({ kinds: ['prose', 'prose'] }))).rejects.toThrow('Text to write has the same kind twice.')
      await expect(refused(all({ promptTokens: 256 }))).rejects.toThrow('Prompt length must be at least 512 tokens.')
    })
    it('nothing is held after a refusal', async () => {
      const h = harness()
      await expect(h.runner.start(request([], { prompt: all({ kinds: [] }) }))).rejects.toThrow()
      expect(h.runner.isRunning()).toBe(false)
      expect(h.instances.load).not.toHaveBeenCalled()
    })
  })
})

describe('reading the figures of a row', () => {
  const kind = (median: number, min = median, max = median, draft: number | null = null): BenchKindResult => ({
    genTps: { median, min, max },
    draftAcceptance: draft === null ? null : { median: draft, min: draft, max: draft }
  })
  const row = (kinds: BenchResult['kinds'], extra: Partial<BenchResult> = {}): BenchResult => ({ combo: {}, status: 'ok', kinds, ...headlineOf(kinds ?? {}), ...extra })

  it('takes the median and the smallest and largest value of the repeats', () => {
    expect(spreadOf([44, 40, 42])).toEqual({ median: 42, min: 40, max: 44 })
    expect(spreadOf([10, 20])).toEqual({ median: 15, min: 10, max: 20 })
    expect(spreadOf([7])).toEqual({ median: 7, min: 7, max: 7 })
    expect(spreadOf([])).toBeNull()
    expect(spreadOf([NaN, 5])).toEqual({ median: 5, min: 5, max: 5 })
    expect(kindResult([50, 60], [0.5, null])).toEqual({ genTps: { median: 55, min: 50, max: 60 }, draftAcceptance: { median: 0.5, min: 0.5, max: 0.5 } })
    expect(kindResult([50], [null])).toEqual({ genTps: { median: 50, min: 50, max: 50 }, draftAcceptance: null })
    expect(kindResult([], [])).toBeNull()
  })

  it('makes the headline the mean of the kinds, however many repeats each had', () => {
    expect(headlineOf({ conversation: kind(40), structured: kind(100), prose: kind(31) })).toEqual({ genTps: 57, draftAcceptance: null })
    expect(headlineOf({ structured: kind(100, 100, 100, 0.9) })).toEqual({ genTps: 100, draftAcceptance: 0.9 })
    expect(headlineOf({ conversation: kind(40, 40, 40, 0.5), structured: kind(100, 100, 100, 0.9), prose: kind(31) }).draftAcceptance).toBeCloseTo(0.7)
    expect(headlineOf({})).toEqual({ genTps: undefined, draftAcceptance: null })
    expect(headlineSpread(row({ conversation: kind(40, 38, 44), structured: kind(100, 90, 104) }))).toEqual({ min: 64, max: 74 })
    expect(headlineSpread({})).toBeNull()
  })

  it('calls a spread of more than a tenth of the median noisy', () => {
    expect(isNoisy({ median: 50, min: 47, max: 52 })).toBe(false)
    // Exactly a tenth is not over it.
    expect(isNoisy({ median: 50, min: 48, max: 53 })).toBe(false)
    expect(isNoisy({ median: 50, min: 47, max: 53 })).toBe(true)
    expect(isNoisy({ median: 50, min: 50, max: 50 })).toBe(false)
    // One noisy kind marks the row, and is named.
    expect(noisyKinds(row({ conversation: kind(40, 39, 41), structured: kind(100, 80, 104), prose: kind(30, 30, 31) }))).toEqual(['structured'])
    expect(noisyKinds(row({ conversation: kind(40, 39, 41) }))).toEqual([])
    // A row from before the kinds has no repeats to compare.
    const old: BenchResult = { combo: {}, status: 'ok', genTps: 12 }
    expect(noisyKinds(old)).toEqual([])
  })

  it('keeps "fastest" on the best headline, and calls a row within its spread about as fast', () => {
    const best = row({ conversation: kind(40, 38, 41), structured: kind(100, 96, 102) }) // headline 70, spread 67 to 71.5
    const close = row({ conversation: kind(39), structured: kind(97) }) // 68: inside
    const edge = row({ conversation: kind(37), structured: kind(97) }) // 67: on the edge counts
    const slower = row({ conversation: kind(36), structured: kind(96) }) // 66: outside
    const failed = row({ conversation: kind(40), structured: kind(99) }, { status: 'failed' })
    const results = [slower, close, best, edge, failed]
    expect(bestResult(results)).toBe(best)
    expect(results.map((r) => aboutAsFast(r, best))).toEqual([false, true, false, true, false])
    // A higher kind does not make a row the fastest: only the headline does.
    const lopsided = row({ conversation: kind(20), structured: kind(110) })
    expect(bestResult([lopsided, best])).toBe(best)
    expect(aboutAsFast(lopsided, best)).toBe(false)
    // With one repeat there is no spread, so only an equal headline is as fast.
    const single = row({ structured: kind(50) })
    expect(aboutAsFast(row({ structured: kind(49.9) }), single)).toBe(false)
    expect(aboutAsFast(row({ structured: kind(50) }), single)).toBe(true)
    expect(aboutAsFast(close, null)).toBe(false)
    // A run from before the kinds has no spread to be within.
    const old: BenchResult = { combo: {}, status: 'ok', genTps: 12.5 }
    expect(aboutAsFast({ combo: {}, status: 'ok', genTps: 12.5 }, old)).toBe(false)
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

  it('keeps the queue of a run, drops a damaged one, and reads runs from before queues', async () => {
    const store = new BenchStore(file)
    const id = 'm/model.gguf'
    const series = { id: 's', index: 1, modelIds: ['x', id] }
    await store.save(run('one', 1))
    await store.save(run('queued', 2, { series }))
    const damaged = [{ ...series, index: 0 }, { ...series, index: 7 }, { ...series, id: '' }, { ...series, modelIds: [id, id] }, { ...series, modelIds: 'x' }, 'x']
    for (const [n, bad] of damaged.entries()) await store.save(run(`bad${n}`, 3 + n, { series: bad as never }))
    await store.save(run('long', 20, { series: { ...series, modelIds: ['x', id, '3', '4', '5', '6', '7', '8', '9', '10'] } }))
    const list = await new BenchStore(file).list()
    const of = (k: string): BenchmarkRun => list.find((r) => r.id === k)!
    expect(of('queued').series).toEqual(series)
    expect(of('one')).not.toHaveProperty('series')
    expect(list.filter((r) => r.id.startsWith('bad')).map((r) => r.series)).toEqual(Array(6).fill(undefined))
    expect(of('long').series?.modelIds).toHaveLength(8)
    // The VRAM corrections learn from a queued run as from any other.
    const est1 = { gpuBytes: 100, totalBytes: 100, verdict: 'fits' as const, cpuExpertBytes: 0 }
    const plain = run('p', 1)
    plain.results[0].estimate = est1
    expect(samplesFromRuns([{ ...plain, series }])).toEqual(samplesFromRuns([plain]))
    expect(samplesFromRuns([plain]).get(id)).toHaveLength(1)
  })

  it('keeps the figures of each kind of text, and how the conversation was laid out', async () => {
    const withKinds = run('kinds', 3, { prompt: { promptTokens: 2048, genTokens: 128, repeats: 2, kinds: ['conversation', 'structured'] }, chatLayout: 'plain' })
    withKinds.results[0].kinds = {
      conversation: { genTps: { median: 41, min: 40, max: 42 }, draftAcceptance: { median: 0.5, min: 0.4, max: 0.6 } },
      structured: { genTps: { median: 90, min: 88, max: 95 }, draftAcceptance: null }
    }
    await new BenchStore(file).save(withKinds)
    const [back] = await new BenchStore(file).list()
    expect(back).toEqual(withKinds)
    expect(back.prompt.kinds).toEqual(['conversation', 'structured'])
  })

  it('drops figures of a kind that are damaged, and refuses a run that names a kind it does not know', async () => {
    const damaged = run('damaged', 3, { prompt: { promptTokens: 2048, genTokens: 128, repeats: 2, kinds: ['conversation', 'prose'] }, chatLayout: 'sideways' as never })
    ;(damaged.results[0] as unknown as { kinds: unknown }).kinds = {
      conversation: { genTps: { median: 41, min: 40, max: 42 }, draftAcceptance: { median: 'half' } },
      prose: { genTps: { median: 30, min: null, max: 31 } },
      limerick: { genTps: { median: 1, min: 1, max: 1 }, draftAcceptance: null }
    }
    ;(damaged.results[1] as unknown as { kinds: unknown }).kinds = 'fast'
    const unknown = { ...run('unknown', 4), prompt: { promptTokens: 2048, genTokens: 128, repeats: 2, kinds: ['limerick'] } }
    const none = { ...run('none', 5), prompt: { promptTokens: 2048, genTokens: 128, repeats: 2, kinds: [] } }
    await writeFile(file, JSON.stringify([damaged, unknown, none]), 'utf8')
    const list = await new BenchStore(file).list()
    expect(list.map((r) => r.id)).toEqual(['damaged'])
    expect(list[0].results[0].kinds).toEqual({ conversation: { genTps: { median: 41, min: 40, max: 42 }, draftAcceptance: null } })
    expect(list[0].results[1].kinds).toBeUndefined()
    expect(list[0].chatLayout).toBeUndefined()
  })

  it('reads a run saved before the kinds of text existed, uses it as before, and does not rewrite it', async () => {
    // As an earlier version wrote it: one prompt, no kinds anywhere.
    const old = {
      id: 'old',
      modelId: 'm/model.gguf',
      modelName: 'model',
      modelSize: 1e9,
      label: 'before the kinds',
      startedAt: 10,
      finishedAt: 20,
      status: 'done',
      base: { ...DEFAULT_LOAD_CONFIG },
      axes: [{ key: 'draft', values: ['off', 2] }],
      prompt: { promptTokens: 2048, genTokens: 128, repeats: 2 },
      skipLikelyOom: true,
      engineVersion: 'b9000',
      results: [
        { combo: { draft: 'off' }, status: 'ok', loadMs: 900, contextLength: 8192, ttftMs: 120, promptTps: 800, genTps: 40, draftAcceptance: null, peakVramMiB: 5000, perGpu: [{ index: 0, name: 'GPU 0', peakMiB: 5000 }], estimate: { gpuBytes: 5e9, totalBytes: 6e9, verdict: 'fits', cpuExpertBytes: 0, perGpu: [{ index: 0, bytes: 5e9 }], kvBytes: 1e8, contextLength: 8192 } },
        { combo: { draft: 2 }, status: 'ok', loadMs: 950, contextLength: 8192, ttftMs: 125, promptTps: 790, genTps: 95, draftAcceptance: 0.97, peakVramMiB: 5400, perGpu: [{ index: 0, name: 'GPU 0', peakMiB: 5400 }], estimate: { gpuBytes: 5.2e9, totalBytes: 6.2e9, verdict: 'fits', cpuExpertBytes: 0, perGpu: [{ index: 0, bytes: 5.2e9 }], kvBytes: 1e8, contextLength: 8192 } }
      ]
    }
    await writeFile(file, JSON.stringify([old]), 'utf8')
    const store = new BenchStore(file)
    const [back] = await store.list()
    expect(back).toEqual(old)
    expect(back.prompt.kinds).toBeUndefined()
    expect(back.results.every((r) => r.kinds === undefined)).toBe(true)
    // The fastest row and the settings a row saves as defaults are worked out as before.
    expect(bestResult(back.results)).toBe(back.results[1])
    expect(comboConfig(back.base, back.results[1].combo)).toMatchObject({ useDraft: true, draftTokens: 2 })
    // The memory estimate still learns from it.
    const samples = samplesFromRuns([back]).get('m/model.gguf')
    expect(samples).toHaveLength(2)
    expect(samples?.[1]).toMatchObject({ build: 'b9000', promptTokens: 2048, gpus: [{ index: 0, name: 'GPU 0', peakMiB: 5400 }] })
    // Saving a new run beside it writes the old one back unchanged: no kinds are added to it.
    await store.save(run('new', 30, { prompt: { promptTokens: 2048, genTokens: 128, repeats: 2, kinds: ['prose'] } }))
    const onDisk = JSON.parse(await readFile(file, 'utf8')) as BenchmarkRun[]
    expect(onDisk.map((r) => r.id)).toEqual(['new', 'old'])
    expect(onDisk[1]).toEqual(old)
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
      // A varied confidence is measured with the draft on; its length stays what the base settings say.
      expect(comboConfig({ ...DEFAULT_LOAD_CONFIG, useDraft: false }, { draftPMin: 0.4 })).toMatchObject({ useDraft: true, draftPMin: 0.4, draftTokens: 'auto' })
      expect(comboConfig({ ...DEFAULT_LOAD_CONFIG, draftPMin: 0.6 }, { draft: 7, draftPMin: null })).toMatchObject({ useDraft: true, draftPMin: null, draftTokens: 7 })
      expect(comboConfig(DEFAULT_LOAD_CONFIG, { draft: 'off', draftPMin: 0.4 }).useDraft).toBe(false)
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
      for (const v of [null, 0, 0.35, 1]) expect(validAxisValue('draftPMin', v), String(v)).toBe(true)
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
      for (const v of [-0.1, 1.01, NaN, '0.4', 'off', undefined]) expect(validAxisValue('draftPMin', v), String(v)).toBe(false)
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
      expect(comboLabel({ draft: 7, draftPMin: 0.35 })).toBe('Draft tokens 7 · Minimum draft confidence 0.35')
      expect(comboLabel({ draftPMin: null })).toBe('Minimum draft confidence default')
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
