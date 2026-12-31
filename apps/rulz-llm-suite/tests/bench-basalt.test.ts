/// <reference lib="dom" />
// The load-settings benchmark with a model that runs on Basalt: how it is asked and timed, which settings can be varied, what
// a run keeps, and what the page says. The llama.cpp side is in bench-main.test.ts and renderer-bench.test.ts.
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createElement, type ComponentType, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import {
  axisName,
  BASALT_AXIS_KEYS,
  BENCH_AXIS_KEYS,
  BENCH_TEXT_KINDS,
  benchModelProblem,
  benchRequestProblem,
  comboConfig,
  comboLabel,
  compareRows,
  packCanDraft,
  SKIP_ESTIMATE_ERROR,
  type BenchActive,
  type BenchAxis,
  type BenchCompareRow,
  type BenchmarkRequest,
  type BenchmarkRun
} from '@shared/benchmark'
import { samplesFromRuns } from '@shared/calibration'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { BasaltPack, GpuStat, LoadConfig, LoadedInstance, MemoryEstimate, ModelEntry } from '@shared/types'
import { basaltErrorText, chatCounts, ChatReply, MIN_REPLY_TOKENS } from '../src/main/bench/basalt'
import { BenchmarkRunner, leftOutOptions, type BenchDeps } from '../src/main/bench/runner'
import { BenchStore, cleanBenchRun } from '../src/main/bench/store'
import { kindChat, promptOpening } from '../src/main/bench/text'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))
vi.mock('../src/renderer/src/lib/api', () => ({ invoke: async () => undefined, on: () => () => undefined, errorMessage: (e: unknown) => String(e) }))
// The stores read window and localStorage when they load.
;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke: async () => undefined, on: () => () => undefined }, addEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) }
;(globalThis as unknown as { localStorage: unknown }).localStorage = { getItem: () => null, setItem: () => undefined, removeItem: () => undefined }

const { availableAxes, basaltSummary, BASALT_NOTE, buildBenchRequest, buildQueue, chatDetail, defaultBenchForm, engineNote, modelAxes, modelSummary, queueProblem, TWO_ENGINES_NOTE, twoEngines } = await import(
  '../src/renderer/src/lib/bench'
)

const pack = (extra: Partial<BasaltPack> = {}): BasaltPack => ({ expertBytes: 18e9, visionBytes: 0, drafterBytes: 1e9, drafters: ['dmtp', 'mtp'], vision: false, parts: 1, ...extra })
const basaltModel = (extra: Partial<ModelEntry> = {}): ModelEntry => ({
  id: 'b/pack.basalt',
  name: 'Pack',
  folder: 'b',
  path: 'C:/models/b/pack.basalt',
  files: ['C:/models/b/pack.basalt'],
  sizeBytes: 2e10,
  info: { architecture: 'qwen4exp', hasChatTemplate: true, expertCount: 256 },
  modifiedAt: 1,
  engine: 'basalt',
  basalt: pack(),
  ...extra
})
const llamaModel = (extra: Partial<ModelEntry> = {}): ModelEntry => ({ ...basaltModel(), id: 'l/model.gguf', name: 'Llama', path: 'C:/models/l/model.gguf', files: [], info: { architecture: 'llama', hasChatTemplate: true }, engine: undefined, basalt: undefined, ...extra })

const request = (axes: BenchAxis[] = [], extra: Partial<BenchmarkRequest> = {}): BenchmarkRequest => ({
  modelId: 'b/pack.basalt',
  base: { ...DEFAULT_LOAD_CONFIG },
  axes,
  prompt: { promptTokens: 1024, genTokens: 128, repeats: 1, kinds: ['prose'] },
  skipLikelyOom: false,
  label: '',
  ...extra
})

const est = (verdict: MemoryEstimate['verdict'], source: 'plan' | 'file', why?: string): MemoryEstimate => ({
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
  adapterBytes: 0,
  basalt: { source, kv: null, expertBytes: 0, expertGpuBytes: 0, maxContext: null, ...(why ? { why } : {}) }
})

/** One scripted answer of the fake server; the last one of a list repeats. */
interface Reply {
  /** Tokens written; default all that were asked for. */
  tokens?: number
  /** The text comes as thinking. */
  thinking?: boolean
  /** null = the engine left the timings out; else what they say beside the counts. */
  timings?: Record<string, unknown> | null
  cached?: number
  error?: string
  http?: { status: number; body: string }
}

interface ChatBody {
  messages: { role: string; content: string }[]
  max_tokens: number
  [key: string]: unknown
}

function harness(opts: { models?: ModelEntry[]; replies?: Reply[]; estimate?: (cfg: LoadConfig) => MemoryEstimate; launch?: () => Promise<{ version: string | null }>; contextLength?: number; noTemplate?: boolean; tokensPerPiece?: number } = {}) {
  const clock = { t: 1000 }
  const chats: ChatBody[] = []
  const urls: string[] = []
  const loads: LoadConfig[] = []
  const saved: BenchmarkRun[] = []
  const events: string[] = []
  // A piece is any spaces and up to five characters after them, as in bench-main.test.ts; a mark of the chat format is one.
  const count = (text: string): number => (text.match(/<\|\w+\|>|\s*[^\s<]{1,5}|\s+|</g) ?? []).length * (opts.tokensPerPiece ?? 1)
  const template = (messages: ChatBody['messages']): string => `${messages.map((m) => `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`).join('')}<|im_start|>assistant\n<think>\n\n</think>\n\n`
  let n = 0
  const fakeFetch = async (url: string | URL | Request, init?: RequestInit): Promise<Response> => {
    const path = new URL(String(url)).pathname
    urls.push(path)
    const body = JSON.parse(String(init?.body)) as ChatBody & { content: string }
    if (path === '/tokenize') return new Response(JSON.stringify({ tokens: Array(count(body.content)).fill(7) }))
    if (path === '/apply-template') return new Response(JSON.stringify(opts.noTemplate ? {} : { prompt: template(body.messages) }))
    // What a llama.cpp model of the same queue is asked.
    if (path === '/completion') return new Response(`data: ${JSON.stringify({ content: 'Hi', stop: true, timings: { prompt_per_second: 500, predicted_per_second: 50 } })}\n\n`)
    if (path !== '/v1/chat/completions') return new Response('{"error":{"message":"not found"}}', { status: 404 })
    chats.push(body)
    const list = opts.replies ?? [{}]
    // The warm-up (8 tokens) takes no scripted answer.
    const r = body.max_tokens === 8 ? {} : list[Math.min(n++, list.length - 1)]
    if (r.http) return new Response(r.http.body, { status: r.http.status })
    const tokens = Math.min(r.tokens ?? body.max_tokens, body.max_tokens)
    const prompt = count(template(body.messages))
    const chunk = (delta: Record<string, unknown>, extra: Record<string, unknown> = {}, finish: string | null = null): string =>
      `data: ${JSON.stringify({ object: 'chat.completion.chunk', choices: [{ index: 0, delta, finish_reason: finish }], ...extra })}\n\n`
    const text = (t: string): Record<string, unknown> => (r.thinking ? { reasoning_content: t } : { content: t })
    const timings = r.timings === null ? {} : { timings: { cache_n: r.cached ?? 0, prompt_n: prompt - (r.cached ?? 0), prompt_per_second: 2000, predicted_n: tokens, predicted_per_second: 100, ...r.timings } }
    const enc = new TextEncoder()
    const steps: [number, string][] = [
      [5, chunk({ role: 'assistant', content: '' })],
      [5, ': keep-alive\n\n'],
      [10, chunk(text('Once'))],
      ...(r.error ? ([[1, `data: ${JSON.stringify({ error: { type: 'server_error', message: r.error } })}\n\n`]] as [number, string][]) : []),
      [1000, chunk(text(' more'))],
      [0, chunk({}, { usage: { prompt_tokens: prompt, completion_tokens: tokens, prompt_tokens_details: { cached_tokens: r.cached ?? 0 } }, ...timings }, 'stop')],
      [500, 'data: [DONE]\n\n']
    ]
    return new Response(
      new ReadableStream<Uint8Array>(
        {
          pull(c) {
            const step = steps.shift()
            if (!step) return c.close()
            clock.t += step[0]
            c.enqueue(enc.encode(step[1]))
          }
        },
        // One chunk at a time, so the clock stands where the chunk was sent when it is read.
        { highWaterMark: 0 }
      )
    )
  }
  const models = opts.models ?? [basaltModel()]
  const unloadAllLocal = vi.fn(async () => undefined)
  const deps: BenchDeps = {
    instances: {
      load: async (modelId: string, cfg: LoadConfig | null) => {
        events.push('load')
        loads.push(cfg!)
        return { instanceId: 'i', modelId, contextLength: opts.contextLength ?? 8192, config: cfg } as LoadedInstance
      },
      unload: async () => void events.push('unload'),
      unloadAllLocal,
      acquire: () => () => undefined,
      baseUrl: () => 'http://127.0.0.1:8080',
      getLog: () => ['[server] ready']
    } as unknown as BenchDeps['instances'],
    getModel: (id) => models.find((m) => m.id === id),
    estimate: (_m, cfg) => {
      events.push('estimate')
      return (opts.estimate ?? (() => est('fits', 'plan')))(cfg)
    },
    draftFor: () => undefined,
    sampleGpus: async (): Promise<GpuStat[]> => [],
    engineVersion: async () => 'b9999',
    basalt: { launch: opts.launch ?? (async () => ({ version: '0.11.0' })), prime: async () => void events.push('prime') },
    onChange: () => undefined,
    store: { save: async (run) => void saved.push(run) },
    fetch: fakeFetch as typeof fetch,
    sleep: async () => void events.push('sleep'),
    now: () => clock.t,
    settleMs: 1,
    sampleIntervalMs: 60_000
  }
  const runner = new BenchmarkRunner(deps)
  const go = async (...reqs: BenchmarkRequest[]): Promise<BenchmarkRun> => {
    await (reqs.length > 1 ? runner.startSeries({ requests: reqs }) : runner.start(reqs[0]))
    await vi.waitFor(() => expect(runner.isRunning()).toBe(false))
    return saved.at(-1)!
  }
  return { runner, deps, chats, urls, loads, saved, events, unloadAllLocal, go, count: (messages: ChatBody['messages']) => count(template(messages)) }
}

describe('asking a Basalt model', () => {
  it('streams chats with Basalt’s own fields, thinking off, and the sampling of each kind of text', async () => {
    const h = harness()
    const run = await h.go(request([], { prompt: { promptTokens: 1024, genTokens: 128, repeats: 2, kinds: ['conversation', 'structured', 'prose'] } }))
    expect(run.results[0]).toMatchObject({ status: 'ok' })
    // Nothing of llama-server's /completion, which Basalt does not have.
    expect(new Set(h.urls)).toEqual(new Set(['/tokenize', '/apply-template', '/v1/chat/completions']))
    expect(h.chats.map((c) => c.max_tokens)).toEqual([8, 128, 128, 128, 128, 128, 128])
    for (const c of h.chats) {
      expect(c).toMatchObject({ stream: true, chat_template_kwargs: { enable_thinking: false }, thinking_budget_tokens: 0 })
      for (const key of ['ignore_eos', 'cache_prompt', 'n_predict', 'prompt', 'logit_bias']) expect(c).not.toHaveProperty(key)
    }
    const sampling = h.chats.slice(1).map((c) => [c.temperature, c.seed])
    expect(sampling).toEqual([[0.6, 4242], [0.6, 4242], [0, undefined], [0, undefined], [0.6, 4242], [0.6, 4242]])
    // The kinds are asked for in words; the conversation keeps its earlier turns.
    expect(h.chats[1].messages.length).toBeGreaterThan(1)
    expect(h.chats[1].messages.at(-1)!.role).toBe('user')
    expect(h.chats[3].messages[0].content).toMatch(/400 items/)
    expect(h.chats[5].messages[0].content).toMatch(/4000 words/)
    expect(run.chatLayout).toBe('template')
  })

  it('brings every prompt close under the wanted length, and says what the engine counted', async () => {
    const h = harness()
    const run = await h.go(request([], { prompt: { promptTokens: 2048, genTokens: 128, repeats: 1, kinds: ['conversation', 'structured', 'prose'] } }))
    for (const c of h.chats) {
      expect(h.count(c.messages)).toBeLessThanOrEqual(2048)
      expect(h.count(c.messages)).toBeGreaterThan(2048 - 5)
    }
    const chat = run.results[0].chat!
    expect(chat.promptTokens.min).toBeGreaterThan(2048 - 5)
    expect(chat.promptTokens.max).toBeLessThanOrEqual(2048)
    expect(chat.genTokens).toEqual({ min: 128, max: 128 })
  })

  it('never sends two requests that begin alike, and asks the same of every combination', async () => {
    const h = harness()
    await h.go(request([{ key: 'draft', values: ['off', 8] }], { prompt: { promptTokens: 1024, genTokens: 128, repeats: 3, kinds: ['conversation', 'prose'] } }))
    const opening = (c: ChatBody): string => c.messages[0].content.slice(0, 7)
    const [first, second] = [h.chats.slice(0, 7), h.chats.slice(7)]
    expect(new Set(first.map(opening)).size).toBe(7)
    for (const c of first) expect(opening(c)).toMatch(/^\d{5}\. $/)
    expect(second.map((c) => c.messages)).toEqual(first.map((c) => c.messages))
    // The padding was cut to fit once, not again for the second combination.
    const chatAt = h.urls.indexOf('/v1/chat/completions')
    expect(h.urls.slice(chatAt)).not.toContain('/apply-template')
  })

  it('has far more numbers to begin with than any benchmark sends', () => {
    const all = Array.from({ length: 5000 }, (_, i) => promptOpening(i))
    expect(new Set(all).size).toBe(all.length)
    expect(all.every((o) => /^[1-9]\d{4}\. $/.test(o))).toBe(true)
  })

  it('puts the number and the padding in the first turn, before the text to go on with', () => {
    for (const kind of BENCH_TEXT_KINDS) {
      const first = kindChat(kind, '12345. ', 'PADDING $& TEXT')[0]
      expect(first.role).toBe('user')
      expect(first.content.startsWith('12345. ')).toBe(true)
      expect(first.content).toContain('PADDING $& TEXT')
    }
    expect(kindChat('structured', '1. ', 'P')).toHaveLength(1)
  })

  it('asks for a copy of the notes, and holds nothing of the copy itself', () => {
    const [ask, ...rest] = kindChat('copy', '12345. ', 'First note. Second note.')
    expect(rest).toEqual([])
    expect(ask.content).toMatch(/^12345\. The notes from the workshop journal[^]*\n\nFirst note\. Second note\.\n\n\[end of the notes\]\n\nWrite the notes above again, copied word for word/)
    expect(ask.content.trimEnd().endsWith('Write nothing but the notes.')).toBe(true)
  })

  it('refuses a prompt length its text does not fit in, and a server that lays out no prompt', async () => {
    const short = await harness({ tokensPerPiece: 5 }).go(request([], { prompt: { promptTokens: 512, genTokens: 64, repeats: 1, kinds: ['conversation'] } }))
    expect(short.results[0].status).toBe('failed')
    expect(short.results[0].error).toMatch(/^The prompt length of 512 tokens is too short for the conversation text, which is \d+ tokens without any padding\. Pick a longer prompt\.$/)
    const none = await harness({ noTemplate: true }).go(request())
    expect(none.results[0].error).toBe('Applying the chat template failed: Basalt sent no prompt.')
  })
})

describe('timing a reply', () => {
  it('takes Basalt’s own speeds and draft counts, and the first token from the clock', async () => {
    const h = harness({ replies: [{ timings: { predicted_per_second: 80, draft_n: 40, draft_n_accepted: 30 } }, { timings: { predicted_per_second: 120, draft_n: 40, draft_n_accepted: 10 } }] })
    const r = (await h.go(request([], { prompt: { promptTokens: 1024, genTokens: 128, repeats: 2, kinds: ['prose'] } }))).results[0]
    expect(r).toMatchObject({ status: 'ok', genTps: 100, promptTps: 2000, ttftMs: 20, draftAcceptance: 0.5 })
    expect(r.kinds?.prose).toEqual({ genTps: { median: 100, min: 80, max: 120 }, draftAcceptance: { median: 0.5, min: 0.25, max: 0.75 } })
    expect(r.chat?.byClock).toBeUndefined()
  })

  it('works the speeds out from the token counts and the clock when the timings are missing or null', async () => {
    for (const timings of [null, { prompt_per_second: null, predicted_per_second: null }]) {
      const r = (await harness({ replies: [{ timings }] }).go(request())).results[0]
      // 127 tokens in the second after the first one; the prompt in the 20 ms before it.
      expect(r).toMatchObject({ status: 'ok', genTps: 127, ttftMs: 20, draftAcceptance: null })
      expect(r.promptTps).toBeCloseTo((r.chat!.promptTokens.min * 1000) / 20)
      expect(r.chat?.byClock).toBe(true)
    }
  })

  it('counts thinking text as text', async () => {
    const r = (await harness({ replies: [{ thinking: true, timings: null }] }).go(request())).results[0]
    expect(r).toMatchObject({ status: 'ok', ttftMs: 20, genTps: 127 })
  })

  it('keeps a reply that ended early when it is long enough to give a speed', async () => {
    const h = harness({ replies: [{ tokens: MIN_REPLY_TOKENS }] })
    const r = (await h.go(request())).results[0]
    expect(r).toMatchObject({ status: 'ok', chat: { genTokens: { min: 64, max: 64 } } })
    expect(h.chats).toHaveLength(2)
  })

  it('asks once more for a reply that was too short, then says what to do', async () => {
    const again = harness({ replies: [{ tokens: 12 }, { tokens: 100 }] })
    expect((await again.go(request())).results[0]).toMatchObject({ status: 'ok', chat: { genTokens: { min: 100, max: 100 } } })
    expect(again.chats[2].messages[0].content.slice(0, 5)).not.toBe(again.chats[1].messages[0].content.slice(0, 5))

    const alone = (await harness({ replies: [{ tokens: 12 }] }).go(request())).results[0]
    expect(alone.status).toBe('failed')
    expect(alone.error).toBe('The model ended the prose text after 12 tokens, twice, and a speed needs at least 64. Under Text to write, tick another kind instead of Prose.')
    const several = (await harness({ replies: [{}, { tokens: 12 }] }).go(request([], { prompt: { promptTokens: 1024, genTokens: 128, repeats: 1, kinds: ['structured', 'prose'] } }))).results[0]
    expect(several.error).toContain('untick Prose to measure the others.')
    // Fewer tokens than that were asked for: then a reply only has to have those.
    const few = harness({ replies: [{ tokens: 16 }] })
    expect((await few.go(request([], { prompt: { promptTokens: 1024, genTokens: 16, repeats: 1, kinds: ['prose'] } }))).results[0].status).toBe('ok')
  })

  it('does not time a prompt that came from a conversation cache', async () => {
    const r = (await harness({ replies: [{ cached: 900 }] }).go(request())).results[0]
    expect(r.status).toBe('failed')
    expect(r.error).toMatch(/^Basalt took 900 of the \d+ prompt tokens from its conversation cache/)
    // A few tokens shared by every chat, such as the template's first ones, are nothing.
    expect((await harness({ replies: [{ cached: 10 }] }).go(request())).results[0].status).toBe('ok')
  })

  it('shows an error of Basalt in its words, streamed or as the answer', async () => {
    const mid = (await harness({ replies: [{ error: 'CUDA out of memory' }] }).go(request())).results[0]
    expect(mid).toMatchObject({ status: 'failed', error: 'CUDA out of memory' })
    const refused = (await harness({ replies: [{ http: { status: 400, body: '{"error":{"message":"the prompt is too long","type":"invalid_request_error"}}' } }] }).go(request())).results[0]
    expect(refused.error).toBe('The server answered HTTP 400: the prompt is too long')
    expect(basaltErrorText('<html>')).toBe('<html>')
    expect(basaltErrorText({ code: 5 })).toBe('{"code":5}')
  })

  it('refuses to make up figures it does not have', () => {
    const text = { choices: [{ delta: { content: 'x' }, finish_reason: null }] }
    const end = { choices: [{ delta: {}, finish_reason: 'stop' }] }
    const reply = (...chunks: [Record<string, unknown>, number][]): ChatReply => {
      const r = new ChatReply(0)
      for (const [c, at] of chunks) r.chunk(c, at)
      return r
    }
    expect(() => reply([end, 5]).measurement()).toThrow('The model generated no text.')
    expect(() => reply([text, 5], [end, 9]).measurement()).toThrow('Basalt did not say how many tokens the request had.')
    // Everything in one moment and no timings: there is nothing to divide by.
    expect(() => reply([text, 5], [{ ...end, usage: { prompt_tokens: 10, completion_tokens: 8 } }, 5]).measurement()).toThrow('too short to time it')
    expect(chatCounts([])).toBeUndefined()
  })
})

describe('what can be varied', () => {
  it('sets the Basalt part of the load settings, and leaves the llama.cpp part as it is', () => {
    const base: LoadConfig = { ...DEFAULT_LOAD_CONFIG, useDraft: true, draftTokens: 3, basalt: { ...DEFAULT_LOAD_CONFIG.basalt, drafter: 'mtp' } }
    const cfg = comboConfig(base, { draft: 8, kvFormat: 'nvfp4', contextLength: 16384 }, 'basalt')
    expect(cfg.basalt).toMatchObject({ drafter: 'mtp', draftWindow: 8, kv: 'nvfp4' })
    expect(cfg).toMatchObject({ contextLength: 16384, useDraft: true, draftTokens: 3 })
    expect(comboConfig(base, { draft: 'off' }, 'basalt').basalt.drafter).toBe('off')
    // A window needs a drafter, so settings that turned it off get the pack's best one.
    expect(comboConfig({ ...base, basalt: { ...base.basalt, drafter: 'off' } }, { draft: 4 }, 'basalt').basalt).toMatchObject({ drafter: 'auto', draftWindow: 4 })
    expect(base.basalt).toMatchObject({ drafter: 'mtp', draftWindow: null, kv: 'auto' })
    // The same combination for a llama.cpp model does not touch the Basalt part.
    const llama = comboConfig(base, { draft: 'off' })
    expect(llama.useDraft).toBe(false)
    expect(llama.basalt).toEqual(base.basalt)
    // Faster repeated text is Basalt's prompt lookup for a Basalt model, and llama.cpp's ngram-suffix for the other.
    const off = comboConfig(base, { ngramSuffix: false }, 'basalt')
    expect([off.basalt.suffixDraft, off.ngramSuffix]).toEqual([false, base.ngramSuffix])
    expect(comboConfig({ ...base, basalt: { ...base.basalt, suffixDraft: false } }, { ngramSuffix: true }, 'basalt').basalt.suffixDraft).toBe(true)
    const llamaOn = comboConfig(base, { ngramSuffix: true })
    expect([llamaOn.ngramSuffix, llamaOn.basalt.suffixDraft]).toEqual([true, true])
  })

  it('names the settings of each engine', () => {
    expect(axisName('draft')).toBe('Draft tokens')
    expect(axisName('draft', 'basalt')).toBe('Draft window')
    expect(comboLabel({ contextLength: 8192, draft: 8, kvFormat: 'int8' }, undefined, 'basalt')).toMatch(/^KV format int8 · Draft window 8 · /)
    expect(BENCH_AXIS_KEYS).not.toContain('kvFormat')
  })

  it('refuses a llama.cpp setting for a Basalt model with a sentence, whatever the setting is', async () => {
    for (const key of BENCH_AXIS_KEYS.filter((k) => !BASALT_AXIS_KEYS.includes(k))) {
      expect(benchModelProblem([{ key, values: [] } as unknown as BenchAxis], basaltModel()), key).toMatch(/ is a setting of llama\.cpp, so it cannot be varied for a model that runs on Basalt\.$/)
    }
    const h = harness()
    await expect(h.runner.start(request([{ key: 'cacheType', values: ['f16'] }]))).rejects.toThrow('KV cache is a setting of llama.cpp, so it cannot be varied for a model that runs on Basalt.')
    expect(h.unloadAllLocal).not.toHaveBeenCalled()
    expect(h.runner.isRunning()).toBe(false)
  })

  it('refuses a format or a window the model does not have', () => {
    const problem = (axis: BenchAxis, m = basaltModel()): string | null => benchModelProblem([axis], m)
    expect(problem({ key: 'kvFormat', values: ['int8', 'k8v5'] })).toBeNull()
    expect(problem({ key: 'kvFormat', values: ['int8', 'fp8'] })).toBe('KV format: this model does not have fp8. It has fp16, int8, nvfp4, k8v4, k8v5.')
    expect(problem({ key: 'kvFormat', values: ['int8'] }, basaltModel({ info: { architecture: 'glm5next', hasChatTemplate: true } }))).toBe('This model has no KV formats to choose from.')
    expect(problem({ key: 'draft', values: ['off', 2, 32] })).toBeNull()
    expect(problem({ key: 'draft', values: [1] })).toBe('Draft window: Basalt takes 2 to 32 tokens, not 1.')
    expect(problem({ key: 'draft', values: [40] })).toBe('Draft window: Basalt takes 2 to 32 tokens, not 40.')
    const plain = basaltModel({ basalt: pack({ drafters: [], drafterBytes: 0 }) })
    expect(problem({ key: 'draft', values: [8] }, plain)).toBe('A draft window needs a drafter inside the pack, and this one has none.')
    expect(problem({ key: 'draft', values: ['off'] }, plain)).toBeNull()
    expect(problem({ key: 'ngramSuffix', values: [false, true] })).toBeNull()
    expect(problem({ key: 'ngramSuffix', values: [false, true] }, basaltModel({ info: { architecture: 'mistral5', hasChatTemplate: true } }))).toBe(
      'This model has no faster repeated text (prompt lookup) in Basalt.'
    )
    // A drafter that --drafter cannot name still drafts.
    expect(packCanDraft({ basalt: pack({ drafters: [] }) })).toBe(true)
    expect(problem({ key: 'kvFormat', values: ['int8'] }, llamaModel())).toBe('KV format is a setting of Basalt, and this model runs on llama.cpp. Vary the KV cache instead.')
    expect(benchRequestProblem(request([{ key: 'kvFormat', values: ['no such format!'] } as BenchAxis]))).toBeTruthy()
  })

  it('refuses a series with the name of the model that lacks a setting, before anything is unloaded', async () => {
    const h = harness({ models: [llamaModel(), basaltModel()] })
    const axes: BenchAxis[] = [{ key: 'batchSize', values: [512] }]
    await expect(h.runner.startSeries({ requests: [request(axes, { modelId: 'l/model.gguf' }), request(axes)] })).rejects.toThrow(/^Pack: Batch is a setting of llama\.cpp/)
    const kv: BenchAxis[] = [{ key: 'kvFormat', values: ['int8'] }]
    await expect(h.runner.startSeries({ requests: [request(kv), request(kv, { modelId: 'l/model.gguf' })] })).rejects.toThrow(/^Llama: KV format is a setting of Basalt/)
    expect(h.unloadAllLocal).not.toHaveBeenCalled()
  })

  it('loads each combination with its own settings', async () => {
    const h = harness()
    const run = await h.go(request([{ key: 'kvFormat', values: ['fp16', 'int8'] }, { key: 'draft', values: ['off', 8] }]))
    expect(h.loads.map((c) => [c.basalt.kv, c.basalt.drafter, c.basalt.draftWindow])).toEqual([
      ['fp16', 'off', null],
      ['fp16', 'auto', 8],
      ['int8', 'off', null],
      ['int8', 'auto', 8]
    ])
    expect(run.results.map((r) => r.status)).toEqual(['ok', 'ok', 'ok', 'ok'])
  })
})

describe('the engine and the memory of a run', () => {
  it('does not measure an option that this version of Basalt left out as if it had it', () => {
    const log = ['$ basalt.exe serve', '[option skipped] --kv: Basalt 0.9.0 does not have it', '[option skipped] --spec: Basalt 0.9.0 does not have it']
    expect(leftOutOptions(log, { kvFormat: 'int8' })).toBe('Skipped: --kv was left out (Basalt 0.9.0 does not have it), so this combination was not measured as asked.')
    expect(leftOutOptions(log, { draft: 'off' })).toContain('--spec was left out')
    // What only the base settings ask for is missing in normal use too.
    expect(leftOutOptions(log, { contextLength: 8192 })).toBe('')
    expect(leftOutOptions(['[option skipped] --max-context: x'], { contextLength: null })).toBe('')
  })

  it('keeps Basalt’s version, not that of llama.cpp or of the build the settings pin', async () => {
    const h = harness()
    h.deps.engineBuilds = vi.fn(async () => [{ dir: 'C:/engines/b1', source: 'previous' as const, ok: true, version: 'b1' }])
    const run = await h.go(request([], { base: { ...DEFAULT_LOAD_CONFIG, engineDir: 'C:/engines/b1' } }))
    expect(run).toMatchObject({ engine: 'basalt', engineVersion: '0.11.0' })
    expect(run.buildLabels).toBeUndefined()
    expect(h.deps.engineBuilds).not.toHaveBeenCalled()
  })

  it('keeps each engine’s version in a series of both', async () => {
    const h = harness({ models: [basaltModel(), basaltModel({ id: 'c/other.basalt', name: 'Other' }), llamaModel()] })
    await h.go(request(), request([], { modelId: 'c/other.basalt' }), request([], { modelId: 'l/model.gguf' }))
    const last = (id: string): BenchmarkRun => h.saved.filter((r) => r.modelId === id).at(-1)!
    expect(last('b/pack.basalt')).toMatchObject({ engine: 'basalt', engineVersion: '0.11.0' })
    expect(last('c/other.basalt')).toMatchObject({ engine: 'basalt', engineVersion: '0.11.0' })
    expect(last('l/model.gguf')).toMatchObject({ engineVersion: 'b9999', results: [{ status: 'ok', genTps: 50 }] })
    expect(last('l/model.gguf').results[0]).not.toHaveProperty('chat')
    expect(last('l/model.gguf')).not.toHaveProperty('engine')
  })

  it('says at once when Basalt is not set up, naming the model in a series', async () => {
    const launch = async (): Promise<never> => {
      throw new Error('Basalt is not installed. Install it on the Engine page.')
    }
    const h = harness({ launch, models: [llamaModel(), basaltModel()] })
    await expect(h.runner.start(request())).rejects.toThrow(/^Basalt is not installed/)
    await expect(h.runner.startSeries({ requests: [request([], { modelId: 'l/model.gguf' }), request()] })).rejects.toThrow(/^Pack: Basalt is not installed/)
    expect(h.unloadAllLocal).not.toHaveBeenCalled()
    expect(h.saved).toEqual([])
  })

  it('has Basalt plan each combination after the one before it is gone, and skips what would be refused', async () => {
    const h = harness({ estimate: (cfg) => (cfg.contextLength === 65536 ? est('tight', 'plan', 'The context needs 3 GB more.') : est('fits', 'plan')) })
    const run = await h.go(request([{ key: 'contextLength', values: [8192, 65536] }], { skipLikelyOom: true }))
    expect(h.events).toEqual(['sleep', 'prime', 'estimate', 'load', 'unload', 'sleep', 'prime', 'estimate'])
    expect(run.results[0]).toMatchObject({ status: 'ok', estimate: { gpuBytes: 111, verdict: 'fits' } })
    expect(run.results[1]).toMatchObject({ status: 'skipped', error: `${SKIP_ESTIMATE_ERROR} The context needs 3 GB more.` })
  })

  it('measures a model Basalt has no plan for, and keeps no estimate that is only the file’s size', async () => {
    const run = await harness({ estimate: () => est('unknown', 'file') }).go(request([], { skipLikelyOom: true }))
    expect(run.results[0].status).toBe('ok')
    expect(run.results[0].estimate).toBeUndefined()
  })

  it('teaches the llama.cpp estimates nothing', async () => {
    const h = harness()
    let used = 1000
    h.deps.sampleGpus = async () => [{ index: 0, name: 'GPU 0', memUsedMiB: (used += 100), memTotalMiB: 24000, utilPct: 0 }]
    const run = await h.go(request([{ key: 'kvFormat', values: ['fp16', 'int8'] }]))
    // Everything a sample needs is there, and still none is kept for another model than this one, which Basalt itself plans.
    expect(run.results.every((r) => r.status === 'ok' && r.peakVramMiB! > 0 && !!r.estimate && r.perGpu!.length === 1)).toBe(true)
    expect([...samplesFromRuns([run]).keys()].filter((id) => id !== 'b/pack.basalt')).toEqual([])
    expect(run.results[0].offloadedLayers).toBeUndefined()
  })
})

describe('saved runs', () => {
  it('reads a Basalt run back as it was, and one from before as it always did', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'bench-basalt-'))
    try {
      const run = await harness({ replies: [{ timings: null }] }).go(request([{ key: 'kvFormat', values: ['int8'] }, { key: 'draft', values: [8] }]))
      const file = join(dir, 'runs.json')
      await new BenchStore(file).save(run)
      const [back] = await new BenchStore(file).list()
      expect(back).toEqual(JSON.parse(JSON.stringify(run)))
      expect(back).toMatchObject({ engine: 'basalt', engineVersion: '0.11.0', results: [{ combo: { kvFormat: 'int8', draft: 8 }, chat: { byClock: true, genTokens: { min: 128, max: 128 } } }] })
    } finally {
      await rm(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 })
    }
    // A run saved before Basalt: no engine, and load settings without the Basalt part.
    const { basalt: _none, ...base } = DEFAULT_LOAD_CONFIG
    const old = { id: 'o', modelId: 'l/model.gguf', modelName: 'Llama', label: '', startedAt: 1, status: 'done', base, axes: [{ key: 'draft', values: ['off', 2] }], prompt: { promptTokens: 512, genTokens: 16, repeats: 1 }, skipLikelyOom: false, results: [{ combo: { draft: 2 }, status: 'ok', genTps: 10 }] }
    const read = cleanBenchRun(old)!
    expect(read).toEqual(old)
    expect(comboConfig(read.base, read.results[0].combo, read.engine)).toMatchObject({ useDraft: true, draftTokens: 2 })
    expect(comboLabel(read.results[0].combo, undefined, read.engine)).toBe('Draft tokens 2')
  })

  it('knows a Basalt run by its pack when an older app version wrote it without the engine', async () => {
    const { engine: _engine, ...run } = await harness().go(request([{ key: 'draft', values: [8] }]))
    const back = cleanBenchRun(run)!
    expect(back.engine).toBe('basalt')
    expect(engineNote(back)).toBe(' · Basalt 0.11.0')
    expect(comboLabel(back.results[0].combo, undefined, back.engine)).toBe('Draft window 8')
    expect(cleanBenchRun({ ...run, modelId: 'l/model.gguf' })).not.toHaveProperty('engine')
  })

  it('drops token counts that cannot be read, and a Basalt run without Basalt settings', async () => {
    const run = await harness().go(request())
    const bad = { ...run, results: [{ ...run.results[0], chat: { promptTokens: { min: 'x', max: 1 }, genTokens: { min: 1, max: 1 } } }] }
    expect(cleanBenchRun(bad)!.results[0].chat).toBeUndefined()
    expect(cleanBenchRun({ ...run, base: { ...run.base, basalt: undefined } })).toBeNull()
  })
})

describe('the page', () => {
  const load = async <T,>(name: string): Promise<T> => (await import(/* @vite-ignore */ `../src/renderer/src/components/${name}.tsx`)) as T
  const page = async (node: ReactNode): Promise<string> => {
    const { TooltipProvider } = await load<{ TooltipProvider: ComponentType<{ children: ReactNode }> }>('ui')
    return renderToStaticMarkup(createElement(TooltipProvider, null, node))
      .replace(/<svg.*?<\/svg>/g, '')
      .replace(/<[^>]+>/g, '|')
  }

  it('offers a Basalt model its own settings only', () => {
    const ctx = { gpus: [{ index: 0, name: 'A' }, { index: 1, name: 'B' }], builds: [{ dir: '', source: 'app' as const, ok: true }, { dir: 'x', source: 'previous' as const, ok: true }] }
    expect(modelAxes(basaltModel(), DEFAULT_LOAD_CONFIG, [], ctx)).toEqual(['kvFormat', 'draft', 'ngramSuffix', 'contextLength'])
    expect(modelAxes(basaltModel({ basalt: pack({ drafters: [], drafterBytes: 0 }), info: { architecture: 'glm5next', hasChatTemplate: true } }), null, [], ctx)).toEqual(['contextLength'])
    expect(modelAxes(llamaModel(), DEFAULT_LOAD_CONFIG, [], ctx)).toEqual(availableAxes({ moe: false, hasDraft: false, gpuCount: 2, buildCount: 2 }))
  })

  it('starts with formats and windows the model has', () => {
    const form = defaultBenchForm(basaltModel())
    form.axes.kvFormat.vary = form.axes.draft.vary = true
    const ctx = { modelId: 'b/pack.basalt', base: DEFAULT_LOAD_CONFIG, model: basaltModel(), available: [...BASALT_AXIS_KEYS], kvFormats: ['fp16', 'int8', 'nvfp4'] }
    const built = buildBenchRequest(form, ctx)
    expect(built.problem).toBeNull()
    expect(built.request.axes).toEqual([{ key: 'kvFormat', values: ['fp16', 'int8'] }, { key: 'draft', values: ['off', 4, 8] }])
    form.axes.draft.custom = '40'
    expect(buildBenchRequest(form, ctx).problem).toBe('Draft window: Basalt takes 2 to 32 tokens, not 40.')
    expect(defaultBenchForm().axes.draft.custom).toBe('2, 3')
    expect(defaultBenchForm().axes.kvFormat.picks).toEqual([])
  })

  it('leaves out of a queue what a model’s engine does not have, and names the model that lacks a format', () => {
    const form = defaultBenchForm(basaltModel())
    form.axes.kvFormat.vary = form.axes.contextLength.vary = true
    const mistral = basaltModel({ id: 'm', name: 'Mistral', info: { architecture: 'mistral5', hasChatTemplate: true } })
    const bases = { 'b/pack.basalt': DEFAULT_LOAD_CONFIG, 'l/model.gguf': DEFAULT_LOAD_CONFIG, m: DEFAULT_LOAD_CONFIG }
    const ctx = { kvFormats: ['fp16', 'int8'] }
    const q = buildQueue(form, [basaltModel(), llamaModel()], bases, [...BASALT_AXIS_KEYS], [], ctx)
    expect(q.map((e) => e.request!.axes.map((a) => a.key))).toEqual([['kvFormat', 'contextLength'], ['contextLength']])
    expect(q.map((e) => e.leftOut)).toEqual([[], ['kvFormat']])
    expect(queueProblem(q)).toBeNull()
    expect(queueProblem(buildQueue(form, [basaltModel(), mistral], bases, [...BASALT_AXIS_KEYS], [], ctx))).toBe('Mistral: KV format: this model does not have fp16. It has fp8, int8.')
  })

  it('sums up the settings Basalt reads', () => {
    const c: LoadConfig = { ...DEFAULT_LOAD_CONFIG, contextLength: 32768, basalt: { ...DEFAULT_LOAD_CONFIG.basalt, gpu: 1, moreGpus: [0], drafter: 'dmtp', draftWindow: 8, kv: 'nvfp4' } }
    expect(basaltSummary(c, basaltModel())).toBe('GPU 1 · with GPU 0 · context 32768 · KV format nvfp4 · draft window 8 (DMTP)')
    expect(modelSummary(basaltModel(), { ...DEFAULT_LOAD_CONFIG, contextLength: null })).toBe('GPU auto · context auto · KV format int8 · draft window default')
    expect(basaltSummary({ ...c, basalt: { ...c.basalt, drafter: 'off' } }, basaltModel())).toBe('GPU 1 · with GPU 0 · context 32768 · KV format nvfp4 · no draft')
    // Basalt has faster repeated text on: only turning it off is named, and only where it drafts.
    expect(basaltSummary({ ...c, basalt: { ...c.basalt, suffixDraft: false } }, basaltModel())).toBe(
      'GPU 1 · with GPU 0 · context 32768 · KV format nvfp4 · draft window 8 (DMTP) · no faster repeated text'
    )
    expect(basaltSummary({ ...c, basalt: { ...c.basalt, suffixDraft: false, drafter: 'off' } }, basaltModel())).toBe('GPU 1 · with GPU 0 · context 32768 · KV format nvfp4 · no draft')
    expect(basaltSummary(c, { info: null, basalt: pack({ drafters: [], drafterBytes: 0 }) })).toBe('GPU 1 · with GPU 0 · context 32768 · no draft')
    expect(modelSummary(llamaModel(), DEFAULT_LOAD_CONFIG)).toContain('GPU layers')
  })

  it('says which engine a run was made with, and what its requests came to', () => {
    expect(engineNote({ engine: 'basalt', axes: [], engineVersion: '0.11.0' })).toBe(' · Basalt 0.11.0')
    expect(engineNote({ engine: 'basalt', axes: [] })).toBe(' · Basalt')
    expect(engineNote({ axes: [], engineVersion: 'b9999' })).toBe(' · llama.cpp b9999')
    expect(engineNote({ axes: [{ key: 'engineDir', values: ['', 'x'] }], engineVersion: 'b9999' })).toBe(' · several llama.cpp builds')
    expect(engineNote({ axes: [] })).toBe('')
    expect(chatDetail(undefined)).toBe('')
    expect(chatDetail({ promptTokens: { min: 508, max: 511 }, genTokens: { min: 256, max: 256 } })).toBe('Prompts of 508 to 511 tokens, replies of 256.')
    expect(chatDetail({ promptTokens: { min: 1, max: 1 }, genTokens: { min: 1, max: 1 }, byClock: true })).toContain('from the app’s clock')
    expect(BASALT_NOTE).toContain(`from ${MIN_REPLY_TOKENS} tokens on`)
  })

  it('explains a Basalt run over its table, and names its settings', async () => {
    const run = await harness().go(request([{ key: 'kvFormat', values: ['int8'] }, { key: 'draft', values: [8] }]))
    const { BenchTable } = await load<{ BenchTable: ComponentType<{ run: BenchmarkRun }> }>('models/BenchResults')
    const html = await page(createElement(BenchTable, { run }))
    expect(html).toContain('Measured on Basalt with chat requests.')
    expect(html).toMatch(/KV format\|+Draft window/)
    const { engine: _e, ...llama } = run
    expect(await page(createElement(BenchTable, { run: { ...llama, axes: [] } }))).not.toContain('Basalt')
  })

  it('tells the engines apart in a comparison', async () => {
    const { BenchCompareTable } = await load<{ BenchCompareTable: ComponentType<{ rows: BenchCompareRow[]; seriesId: string; active: BenchActive | null; nameOf: (id: string) => string }> }>('models/BenchCompare')
    const h = harness({ models: [basaltModel(), llamaModel()] })
    await h.go(request([{ key: 'draft', values: [8] }]), request([], { modelId: 'l/model.gguf' }))
    const runs = ['b/pack.basalt', 'l/model.gguf'].map((id) => h.saved.filter((r) => r.modelId === id).at(-1)!)
    const id = runs[0].series!.id
    const rows = compareRows(runs, id)
    const html = await page(createElement(BenchCompareTable, { rows, seriesId: id, active: null, nameOf: (x) => x }))
    expect(html.match(/\|Basalt\|/g)).toHaveLength(1)
    expect(html).toMatch(/Pack\|+Basalt\|/)
    expect(html).toContain('Draft window 8')
    expect(twoEngines(runs)).toBe(true)
    expect(twoEngines([runs[0], runs[0]])).toBe(false)
    expect(twoEngines([runs[1]])).toBe(false)
    expect(TWO_ENGINES_NOTE).toContain('may stop earlier')
  })
})
