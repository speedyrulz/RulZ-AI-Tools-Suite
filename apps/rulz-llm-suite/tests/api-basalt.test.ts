// The API server and the chat with a Basalt model: other programs' and the app's requests, written for llama-server, reach
// Basalt in its own form, and what it does not have is said in a sentence.
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SAMPLING } from '@shared/defaults'
import type { ApiRequestLog, LoadConfig, LoadedInstance, ModelEntry, StreamEvent } from '@shared/types'
import { basaltFetch } from '../src/main/basalt/api'
import { ChatService } from '../src/main/chat/service'
import type { InstanceManager } from '../src/main/engine/instances'
import { ApiServer } from '../src/main/server/apiServer'
import { fixRequest, ToolOrders } from '../src/main/server/requestFixes'
import { localEntry, sse } from './helpers/cloudFakes'

const cleanups: (() => Promise<unknown> | void)[] = []
afterEach(async () => {
  for (const c of cleanups.splice(0).reverse()) await c()
})

const listen = (s: http.Server): Promise<number> => new Promise((r) => s.listen(0, '127.0.0.1', () => r((s.address() as AddressInfo).port)))

interface Seen {
  url: string
  text: string
}

/**
 * A Basalt server: /metrics with the engine's facts, one token per word, and a chat; everything it is asked is kept. With
 * `holdTokenize`, /tokenize is never answered: it gets a promise that ends when whoever asked gives up.
 */
async function basalt(chunks: object[], holdTokenize?: (gaveUp: Promise<void>) => void): Promise<{ port: number; seen: Seen[] }> {
  const seen: Seen[] = []
  const server = http.createServer((req, res) => {
    let text = ''
    req.on('data', (c: Buffer) => (text += c))
    req.on('end', () => {
      seen.push({ url: req.url!, text })
      const answer = (body: object): void => void res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(body))
      if (req.url === '/metrics') return answer({ started: seen.length, engine: { logit_bias: 1000 } })
      if (req.url?.startsWith('/metrics?')) return void res.writeHead(200, { 'Content-Type': 'text/plain' }).end('basalt_up 1\n')
      if (req.url === '/tokenize') {
        if (holdTokenize) return holdTokenize(new Promise((r) => res.on('close', () => r())))
        return answer({ tokens: [String(JSON.parse(text).content).length] })
      }
      if (req.url === '/v1/chat/completions' && JSON.parse(text).stream) return void res.writeHead(200, { 'Content-Type': 'text/event-stream' }).end(sse(chunks))
      answer({ choices: [{ message: { content: 'hi' }, finish_reason: 'stop' }], usage: { prompt_tokens: 7, completion_tokens: 2 } })
    })
  })
  const port = await listen(server)
  cleanups.push(() => {
    server.closeAllConnections()
    return new Promise((r) => server.close(r))
  })
  return { port, seen }
}

const instance = (model: ModelEntry, port: number, config: LoadConfig, engine?: 'basalt'): LoadedInstance =>
  ({
    instanceId: 'b1', modelId: model.id, modelName: model.name, modelPath: model.path, config, status: 'ready', port, contextLength: 32768, hasVision: false, startedAt: 1,
    adapters: [], ...(engine ? { engine } : {})
  }) as unknown as LoadedInstance

async function setup(over: { config?: Partial<LoadConfig>; engine?: 'basalt' | null; loaded?: boolean; holdTokenize?: (gaveUp: Promise<void>) => void } = {}): Promise<{ base: string; seen: Seen[]; log: ApiRequestLog[]; ensured: () => number }> {
  const { port: enginePort, seen } = await basalt([], over.holdTokenize)
  const engine: 'basalt' | undefined = over.engine === null ? undefined : 'basalt'
  const model = { ...localEntry('Qwen/pack.basalt', 'pack'), ...(engine ? { engine } : {}) }
  const inst = instance(model, enginePort, { ...DEFAULT_LOAD_CONFIG, ...over.config }, engine)
  let ensured = 0
  const instances = {
    list: () => (over.loaded === false ? [] : [inst]),
    readyFor: () => (over.loaded === false ? undefined : inst),
    ensure: async () => {
      ensured++
      return { instance: inst, started: true }
    },
    acquire: () => () => undefined,
    idleSince: () => 0,
    baseUrl: (i: LoadedInstance) => `http://127.0.0.1:${i.port}`,
    fetch: () => Promise.reject(new Error('a request of another program does not go this way'))
  } as unknown as InstanceManager
  const probe = http.createServer()
  const port = await listen(probe)
  await new Promise((r) => probe.close(r))
  const log: ApiRequestLog[] = []
  const server = new ApiServer({
    instances,
    getModels: () => [model],
    getSettings: () => ({ autoStart: false, port, bind: 'localhost', apiKey: '', cors: false, idleUnloadMinutes: 0, defaultModelId: '', unknownModelFallback: true, answerRoom: true }),
    getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
    setLoadDefaults: async () => undefined,
    onStatus: () => undefined,
    onRequest: (e: ApiRequestLog) => log.push(e)
  } as unknown as ConstructorParameters<typeof ApiServer>[0])
  await server.start()
  cleanups.push(() => server.stop())
  return { base: `http://127.0.0.1:${port}`, seen, log, ensured: () => ensured }
}
const post = (body: object | string): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: typeof body === 'string' ? body : JSON.stringify(body) })
const HELLO = [{ role: 'user', content: 'hi' }]
const chats = (seen: Seen[]): Record<string, unknown>[] => seen.filter((s) => s.url === '/v1/chat/completions').map((s) => JSON.parse(s.text) as Record<string, unknown>)

describe('a Basalt model behind the API server', () => {
  it('gets another program’s request in its own form, and the log says what was left out', async () => {
    const { base, seen, log } = await setup()
    const res = await fetch(`${base}/v1/chat/completions`, post({ model: 'pack', messages: HELLO, repeat_penalty: 1.1, repeat_last_n: 64, seed: -1, dry_multiplier: 0.8, logit_bias: [['word', -5]], top_k: 0, xtc_probability: 0.5, xtc_threshold: 0.1 }))
    expect(res.status).toBe(200)
    const [body] = chats(seen)
    expect(body).toMatchObject({ messages: HELLO, repetition_penalty: 1.1, penalty_last_n: 64, logit_bias: { 4: -5 }, top_k: 64 })
    for (const key of ['repeat_penalty', 'repeat_last_n', 'seed', 'dry_multiplier']) expect(body).not.toHaveProperty(key)
    expect(log.at(-1)?.notes).toEqual([expect.stringMatching(/^XTC/), 'Left out, because Basalt does not have it: DRY.'])
  })

  it('gets the sampling the app sets for other programs in its own form too', async () => {
    const { base, seen } = await setup({ config: { sampling: { ...DEFAULT_LOAD_CONFIG.sampling, override: true, repeatPenalty: 1.2, topK: 30 } } })
    expect((await fetch(`${base}/v1/chat/completions`, post({ messages: HELLO, repeat_penalty: 1.05, top_k: 5 }))).status).toBe(200)
    const [body] = chats(seen)
    expect(body).toMatchObject({ repetition_penalty: 1.2, top_k: 30 })
    expect(body).not.toHaveProperty('repeat_penalty')
  })

  it('limits top_k when the model itself was loaded with XTC on', async () => {
    const { base, seen } = await setup({ config: { sampling: { ...DEFAULT_LOAD_CONFIG.sampling, xtcProbability: 0.5, xtcThreshold: 0.1 } } })
    await fetch(`${base}/v1/chat/completions`, post({ messages: HELLO, top_k: 0 }))
    expect(chats(seen)[0].top_k).toBe(64)
  })

  it('gets no thinking budget from the app: it keeps room for the answer itself', async () => {
    const { base, seen, log } = await setup()
    await fetch(`${base}/v1/chat/completions`, post({ messages: HELLO, max_tokens: 4096 }))
    expect(chats(seen)[0]).toEqual({ messages: HELLO, max_tokens: 4096 })
    expect(log.at(-1)?.notes).toBeUndefined()
  })

  it('gets whole numbers written as whole numbers', async () => {
    const { base, seen } = await setup()
    await fetch(`${base}/v1/chat/completions`, post('{"messages":[{"role":"user","content":"hi"}],"max_tokens":512.0}'))
    expect(seen.at(-1)?.text).toBe('{"messages":[{"role":"user","content":"hi"}],"max_tokens":512}')
  })

  it('answers what Basalt does not have with a sentence, without loading the model for it', async () => {
    const { base, seen, log, ensured } = await setup({ loaded: false })
    for (const [path, use] of [['/completion', /\/v1\/completions/], ['/v1/embeddings', /GGUF model/]] as const) {
      const res = await fetch(base + path, post({ model: 'pack', prompt: 'x', input: 'x' }))
      expect(res.status).toBe(404)
      const { error } = (await res.json()) as { error: { message: string; type: string } }
      expect(error.type).toBe('not_found_error')
      expect(error.message).toMatch(use)
      expect(log.at(-1)).toMatchObject({ status: 404, error: error.message })
    }
    expect(ensured()).toBe(0)
    expect(seen).toEqual([])
  })

  it('asks for /props without the app’s model name, and for the metrics as text', async () => {
    const { base, seen } = await setup()
    expect((await fetch(`${base}/props?model=pack`)).status).toBe(200)
    expect(seen.at(-1)?.url).toBe('/props')
    const metrics = await fetch(`${base}/metrics?model=pack`)
    expect(await metrics.text()).toBe('basalt_up 1\n')
    expect(seen.at(-1)?.url).toBe('/metrics?format=prometheus')
  })

  it('stops looking up words for a program that left, and writes nothing for it', async () => {
    const ctrl = new AbortController()
    let left = 0
    let gaveUp: Promise<void> | undefined
    const { base, seen, log } = await setup({
      holdTokenize: (over) => {
        gaveUp = over
        left = Date.now()
        ctrl.abort()
      }
    })
    await expect(fetch(`${base}/v1/chat/completions`, { ...post({ messages: HELLO, logit_bias: [['word', -5]] }), signal: ctrl.signal })).rejects.toThrow()
    await gaveUp
    // Well before the lookup's own time limit of 10 s.
    expect(Date.now() - left).toBeLessThan(5000)
    await new Promise((r) => setTimeout(r, 50))
    expect(chats(seen)).toEqual([])
    expect(log.at(-1)).toMatchObject({ status: 499 })
  })
})

describe('a llama.cpp model behind the API server', () => {
  it('gets the request, the paths and the query as before', async () => {
    const { base, seen, log } = await setup({ engine: null })
    const text = '{"messages":[{"role":"user","content":"hi"}],"repeat_penalty":1.1,"seed":-1,"max_tokens":-1,"logit_bias":[["word",-5]],"top_k":1.0}'
    expect((await fetch(`${base}/v1/chat/completions`, post(text))).status).toBe(200)
    expect(seen).toEqual([{ url: '/v1/chat/completions', text }])
    expect(log.at(-1)?.notes).toBeUndefined()
    expect((await fetch(`${base}/completion`, post({ prompt: 'x' }))).status).toBe(200)
    await fetch(`${base}/props?model=pack`)
    expect(seen.at(-1)?.url).toBe('/props?model=pack')
  })
})

describe('the request fixes for Basalt', () => {
  const opts = { toolOrders: new ToolOrders(), answerRoom: true, thinkingOff: false, serverBudget: null }
  it('add no budget in any format, and keep the others', () => {
    for (const [path, body] of [['/v1/chat/completions', { messages: [], max_tokens: 4096 }], ['/v1/messages', { messages: [], max_tokens: 4096 }], ['/v1/responses', { input: 'hi', max_output_tokens: 4096 }]] as const) {
      expect(fixRequest(path, body, opts)).not.toBeNull()
      expect(fixRequest(path, body, { ...opts, engine: 'basalt' })).toBeNull()
    }
    const stamped = { messages: [], max_tokens: 4096, system: [{ type: 'text', text: 'x-anthropic-billing-header: cc_version=2.1.353.a1b; cc_entrypoint=cli;' }] }
    expect(fixRequest('/v1/messages', stamped, { ...opts, engine: 'basalt' })?.notes).toEqual(["Claude Code's session stamp pinned"])
  })
})

describe('a chat with a Basalt model', () => {
  const USAGE = { prompt_tokens: 61, completion_tokens: 12, total_tokens: 73 }
  const chat = async (last: object, engine?: 'basalt', messages: { role: 'user' | 'assistant'; content: string }[] = [{ role: 'user', content: 'hi' }]): Promise<{ done: Extract<StreamEvent, { type: 'done' }>; seen: Seen[] }> => {
    const { port, seen } = await basalt([{ choices: [{ delta: { content: 'Hello' } }] }, { choices: [{ delta: {}, finish_reason: 'stop' }], ...last }])
    const inst = instance(localEntry('m'), port, DEFAULT_LOAD_CONFIG, engine)
    const base = `http://127.0.0.1:${port}`
    const instances = {
      list: () => [inst],
      get: () => inst,
      readyFor: () => inst,
      acquire: () => () => undefined,
      fetch: (_i: LoadedInstance, path: string, init?: RequestInit) => (engine ? basaltFetch(base, path, init) : fetch(base + path, init))
    } as unknown as InstanceManager
    const events: StreamEvent[] = []
    await new ChatService(instances, (e) => events.push(e)).start({ requestId: 'r', modelId: 'm', messages, sampling: { ...DEFAULT_SAMPLING, repeatPenalty: 1.2 }, overflow: 'stop' })
    const done = events.find((e) => e.type === 'done')
    if (done?.type !== 'done') throw new Error(JSON.stringify(events))
    return { done, seen }
  }

  it('counts its tokens from the usage when the engine measured no times', async () => {
    const { done, seen } = await chat({ usage: USAGE }, 'basalt')
    expect(done.stats).toMatchObject({ promptTokens: 61, predictedTokens: 12 })
    expect(chats(seen)[0]).toMatchObject({ repetition_penalty: 1.2 })
    // llama-server's usage is still not read.
    expect((await chat({ usage: USAGE })).done.stats?.promptTokens).toBeUndefined()
  })

  it('uses the times when they come with the usage', async () => {
    const timings = { cache_n: 20, prompt_n: 41, prompt_ms: 100, prompt_per_second: 410, predicted_n: 11, predicted_ms: 200, predicted_per_second: 55 }
    const { done } = await chat({ usage: USAGE, timings }, 'basalt')
    expect(done.stats).toMatchObject({ promptTokens: 61, cachedTokens: 20, predictedTokens: 11, tokensPerSecond: 55 })
  })

  it('goes on with a begun reply', async () => {
    const { seen } = await chat({ usage: USAGE }, 'basalt', [{ role: 'user', content: 'Tell a story' }, { role: 'assistant', content: 'Once upon a' }])
    const [body] = chats(seen)
    expect((body.messages as unknown[]).at(-1)).toMatchObject({ role: 'assistant', content: 'Once upon a' })
    expect(body).toMatchObject({ chat_template_kwargs: { enable_thinking: false }, reasoning_effort: 'none' })
  })
})
