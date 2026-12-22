// The answers the app gives for what ninfer-serve has no endpoint for (docs/ninfer-rental-plan.md, section 3.5).
import { describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { LoadedInstance } from '@shared/types'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import { buildRequestBody } from '../src/main/chat/service'
import { countBody, fitNinferRequest, NinferApi, parseNinferMetrics, readNinferProps } from '../src/main/remote/ninferApi'

const inst = (extra: Partial<LoadedInstance> = {}): LoadedInstance =>
  ({
    instanceId: 'n1',
    modelId: 'vast/q4',
    modelName: 'qwen4',
    port: 9,
    pid: null,
    status: 'ready',
    progress: 1,
    stage: 'Ready',
    config: DEFAULT_LOAD_CONFIG,
    startedAt: 0,
    contextLength: 8192,
    hasVision: false,
    adapters: [],
    estimate: null,
    remoteEngine: 'ninfer',
    ...extra
  }) as LoadedInstance

const BASE = 'http://127.0.0.1:9'

describe('NinferApi', () => {
  it('a /props without a context size when the load could not read one', async () => {
    const api = new NinferApi(async () => new Response('{}', { status: 500 }))
    const p = (await (await api.fetch(inst({ contextLength: null }), BASE, '/props')).json()) as Record<string, unknown>
    expect(p.n_ctx).toBeUndefined()
    expect(p.modalities).toEqual({ vision: false })
  })

  it('/tokenize: bad bodies are refused, an empty text is no tokens, and a count NInfer does not give is a 502', async () => {
    let up = false
    const asked: string[] = []
    const api = new NinferApi(async (_url, init) => {
      asked.push(String(init?.body))
      return up ? Response.json({ input_tokens: 15 }) : new Response('{"type":"error"}', { status: 503 })
    })
    expect((await api.fetch(inst(), BASE, '/tokenize', { method: 'POST', body: 'not json' })).status).toBe(400)
    expect((await api.fetch(inst(), BASE, '/tokenize', { method: 'POST', body: '{"content":5}' })).status).toBe(400)
    expect(await (await api.fetch(inst(), BASE, '/tokenize', { method: 'POST', body: '{"content":""}' })).json()).toEqual({ tokens: [] })
    expect(asked).toHaveLength(0)
    expect((await api.fetch(inst(), BASE, '/tokenize', { method: 'POST', body: '{"content":"hello"}' })).status).toBe(502)
    // The failed measurement was not kept: the next count measures again, and then gets 15 - (15 - 1) = 1.
    up = true
    asked.length = 0
    const ok = (await (await api.fetch(inst(), BASE, '/tokenize', { method: 'POST', body: '{"content":"hello"}' })).json()) as { tokens: number[] }
    expect(ok.tokens).toHaveLength(1)
    expect(asked).toHaveLength(2)
    expect(JSON.parse(asked[0])).toEqual({ model: 'qwen4', messages: [{ role: 'user', content: 'hello' }] })
  })

  it('forgets an instance that is gone', async () => {
    let calls = 0
    const api = new NinferApi(async () => {
      calls++
      return Response.json({ input_tokens: 12 })
    })
    const body = { method: 'POST', body: '{"content":"a"}' }
    await api.fetch(inst(), BASE, '/tokenize', body)
    await api.fetch(inst(), BASE, '/tokenize', body)
    expect(calls).toBe(3)
    api.forget('n1')
    await api.fetch(inst(), BASE, '/tokenize', body)
    expect(calls).toBe(5)
  })

  it('a query string or a trailing slash does not get a llama-only path past it', async () => {
    const api = new NinferApi(async () => new Response('passed', { status: 200 }))
    expect((await api.fetch(inst(), BASE, '/slots?fail_on_no_slot=1')).status).toBe(404)
    expect((await api.fetch(inst(), BASE, '/lora-adapters/')).status).toBe(404)
    expect((await api.fetch(inst(), BASE, '/v1/chat/completions/input_tokens', { method: 'POST', body: '{}' })).status).toBe(404)
    expect(await (await api.fetch(inst(), BASE, '/v1/messages', { method: 'POST', body: '{}' })).text()).toBe('passed')
    expect(await (await api.fetch(inst(), BASE, '/metrics')).text()).toBe('passed')
  })
})

describe('readNinferProps', () => {
  it('reads max_model_len and model.vision, and null for what is missing or not a number', async () => {
    const reply = (models: unknown, info: unknown) => async (url: string) =>
      String(url).endsWith('/v1/models') ? Response.json(models) : String(url).endsWith('/monitor/info') ? Response.json(info) : new Response('', { status: 404 })
    const none = { tokenCapacity: null, kv: null }
    expect(await readNinferProps(BASE, reply({ data: [{ max_model_len: 262144 }] }, { configuration: { 'model.vision': true } }), 1000)).toEqual({ contextLength: 262144, hasVision: true, ...none })
    expect(await readNinferProps(BASE, reply({ data: [{ max_model_len: '8k' }] }, { configuration: {} }), 1000)).toEqual({ contextLength: null, hasVision: null, ...none })
    expect(await readNinferProps(BASE, async () => { throw new Error('tunnel down') }, 1000)).toEqual({ contextLength: null, hasVision: null, ...none })
  })

  it('reads the room for context and the KV type from /monitor/info model (as the pinned build sends them)', async () => {
    const reply = (info: unknown) => async (url: string) =>
      String(url).endsWith('/v1/models') ? Response.json({ data: [{ max_model_len: 131072 }] }) : Response.json(info)
    const info = { configuration: { 'model.vision': true }, model: { max_context: 131072, kv_cache: 'fp8', context_token_capacity_estimate: 507904 } }
    expect(await readNinferProps(BASE, reply(info), 1000)).toEqual({ contextLength: 131072, hasVision: true, tokenCapacity: 507904, kv: 'fp8' })
    // Not a whole positive number, or a KV name that is not a plain word: not read.
    for (const [tokens, kv] of [[0, 'FP8!'], [1.5, ''], ['507904', 7]] as const) {
      const got = await readNinferProps(BASE, reply({ model: { kv_cache: kv, context_token_capacity_estimate: tokens } }), 1000)
      expect(got.tokenCapacity).toBeNull()
      expect(got.kv).toBeNull()
    }
  })
})

describe('countBody', () => {
  it('puts system text on top, leaves empty messages out, and has nothing to count without a user or assistant text', () => {
    expect(countBody('m', [{ role: 'system', content: 'A' }, { role: 'user', content: 'u' }, { role: 'system', content: 'B' }, { role: 'assistant', content: 'a' }])).toEqual({
      model: 'm',
      system: 'A\n\nB',
      messages: [{ role: 'user', content: 'u' }, { role: 'assistant', content: 'a' }]
    })
    expect(countBody('m', [{ role: 'system', content: 'A' }, { role: 'user', content: '' }])).toBeNull()
  })
})

describe('fitNinferRequest', () => {
  it("fits the chat window's default request, which NInfer refused on a rental (top_k 40)", () => {
    const body = buildRequestBody('qwen4', [{ role: 'user', content: 'hi' }], DEFAULT_SAMPLING)
    expect(body.top_k).toBe(40)
    const fitted = fitNinferRequest('/v1/chat/completions', body)
    expect(fitted?.json.top_k).toBe(20)
    expect(fitted?.notes).toEqual(['top_k 40 sent as 20 (NInfer takes 0 to 20)'])
    // The rest is left as it was; llama-only fields (repeat_penalty, return_progress) NInfer ignores.
    expect({ ...fitted?.json, top_k: 40 }).toEqual(body)
    expect(body.top_k).toBe(40)
  })

  it('moves every value to the nearest NInfer takes and leaves out what it has no sampler for', () => {
    const out = fitNinferRequest('/v1/chat/completions', {
      top_k: -1,
      temperature: 2.5,
      top_p: 1.2,
      min_p: -0.1,
      presence_penalty: 3,
      frequency_penalty: -3,
      logit_bias: [['bad', -10]],
      logprobs: true,
      top_logprobs: 5,
      stop: ['a', 'b', 'c', 'd', 'e']
    })
    expect(out?.json).toEqual({ top_k: 0, temperature: 2, top_p: 1, min_p: 0, presence_penalty: 2, frequency_penalty: -2, stop: ['a', 'b', 'c', 'd'] })
    expect(out?.notes).toHaveLength(9)
  })

  it('uses the Anthropic ranges for /v1/messages, keeps a neutral logit_bias, and leaves other paths alone', () => {
    expect(fitNinferRequest('/v1/messages', { temperature: 1.5, top_k: 50, logit_bias: [['x', 1]] })?.json).toEqual({ temperature: 1, top_k: 20, logit_bias: [['x', 1]] })
    expect(fitNinferRequest('/v1/chat/completions', { top_k: 20, temperature: 0.7, logit_bias: { 42: 0 } })).toBeNull()
    expect(fitNinferRequest('/v1/messages/count_tokens', { top_k: 50 })).toBeNull()
    expect(fitNinferRequest('/v1/responses', { top_k: 64 })?.json).toEqual({ top_k: 20 })
  })

  it('NinferApi sends a generation request fitted, and anything else as it came', async () => {
    const sent: string[] = []
    const api = new NinferApi(async (_url, init) => {
      sent.push(String(init?.body))
      return new Response('{}', { status: 200 })
    })
    await api.fetch(inst(), BASE, '/v1/chat/completions', { method: 'POST', body: JSON.stringify({ top_k: 40, messages: [] }) })
    await api.fetch(inst(), BASE, '/v1/chat/completions', { method: 'POST', body: 'not json' })
    await api.fetch(inst(), BASE, '/v1/messages', { method: 'POST', body: JSON.stringify({ top_k: 5 }) })
    expect(sent).toEqual([JSON.stringify({ top_k: 20, messages: [] }), 'not json', JSON.stringify({ top_k: 5 })])
  })
})

// A trimmed /metrics in ninfer-serve's own layout (src/serve/metrics.cpp at the pinned commit).
const METRICS = [
  '# HELP ninfer_requests_total Generation attempts entering preparation, by terminal outcome.',
  '# TYPE ninfer_requests_total counter',
  'ninfer_requests_total{outcome="completed"} 7',
  'ninfer_requests_total{outcome="cancelled"} 1',
  '# HELP ninfer_prompt_tokens_total Full input tokens counted once on initial binding.',
  '# TYPE ninfer_prompt_tokens_total counter',
  'ninfer_prompt_tokens_total 4000',
  'ninfer_prompt_tokens_cached_total 2600',
  'ninfer_prefill_tokens_total 1400',
  'ninfer_spec_decode_proposed_tokens_total 990',
  'ninfer_spec_decode_draft_tokens_total 900',
  'ninfer_spec_decode_accepted_tokens_total 630',
  'ninfer_spec_decode_committed_draft_tokens_total 612',
  'ninfer_spec_decode_position_tokens_total{position="0",kind="accepted"} 400',
  'ninfer_spec_decode_draft_window 3',
  ''
].join('\n')

describe('parseNinferMetrics', () => {
  it('reads the draft, prompt cache and request counters and nothing else', () => {
    expect(parseNinferMetrics(METRICS)).toEqual({ draftTokens: 900, draftAccepted: 630, promptTokens: 4000, cachedPromptTokens: 2600, completedRequests: 7 })
  })

  it('missing counters read 0, shares stay at most whole, and text without them is null', () => {
    expect(parseNinferMetrics('ninfer_prompt_tokens_total 10\r\nninfer_prompt_tokens_cached_total 12\n')).toEqual({
      draftTokens: 0,
      draftAccepted: 0,
      promptTokens: 10,
      cachedPromptTokens: 10,
      completedRequests: 0
    })
    expect(parseNinferMetrics('ninfer_spec_decode_draft_tokens_total 5\nninfer_spec_decode_accepted_tokens_total 6')).toMatchObject({ draftTokens: 5, draftAccepted: 5 })
    expect(parseNinferMetrics('ninfer_prompt_tokens_total NaN\nninfer_prompt_tokens_cached_total -3')).toBeNull()
    expect(parseNinferMetrics('# llama-server\nllamacpp:prompt_tokens_total 10\n')).toBeNull()
    expect(parseNinferMetrics('')).toBeNull()
  })
})

describe('NinferApi.stats', () => {
  it('reads /metrics, and is null when NInfer does not answer', async () => {
    const asked: string[] = []
    let ok = true
    const api = new NinferApi(async (url) => {
      asked.push(url)
      if (!ok) throw new Error('tunnel closed')
      return new Response(METRICS, { headers: { 'Content-Type': 'text/plain; version=0.0.4' } })
    })
    expect(await api.stats(BASE)).toMatchObject({ draftAccepted: 630, cachedPromptTokens: 2600 })
    expect(asked).toEqual([`${BASE}/metrics`])
    ok = false
    expect(await api.stats(BASE)).toBeNull()
    const down = new NinferApi(async () => new Response('busy', { status: 503 }))
    expect(await down.stats(BASE)).toBeNull()
  })

  it('/metrics itself passes through to NInfer', async () => {
    const api = new NinferApi(async () => new Response(METRICS))
    expect(await (await api.fetch(inst(), BASE, '/metrics')).text()).toBe(METRICS)
  })
})
