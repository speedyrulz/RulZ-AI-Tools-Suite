// The API server and the chat with a Basalt model: other programs' and the app's requests, written for llama-server, reach
// Basalt in its own form, and what it does not have is said in a sentence.
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SAMPLING } from '@shared/defaults'
import type { ModelModeDefaults } from '@shared/modes'
import type { ApiRequestLog, LoadConfig, LoadedInstance, MemoryEstimate, ModelEntry, StreamEvent } from '@shared/types'
import { basaltFetch } from '../src/main/basalt/api'
import { ChatService } from '../src/main/chat/service'
import type { InstanceManager } from '../src/main/engine/instances'
import { ApiServer, type ApiServerDeps } from '../src/main/server/apiServer'
import { parseUsage } from '../src/main/server/helpers'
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

async function setup(over: { config?: Partial<LoadConfig>; engine?: 'basalt' | null; loaded?: boolean; model?: Partial<ModelEntry>; holdTokenize?: (gaveUp: Promise<void>) => void } & Partial<ApiServerDeps> = {}): Promise<{ base: string; seen: Seen[]; log: ApiRequestLog[]; ensured: () => number }> {
  const { config, engine: asked, loaded, model: entry, holdTokenize, ...deps } = over
  const { port: enginePort, seen } = await basalt([], holdTokenize)
  const engine: 'basalt' | undefined = asked === null ? undefined : 'basalt'
  const model = { ...localEntry('Qwen/pack.basalt', 'pack'), ...(engine ? { engine } : {}), ...entry }
  const inst = instance(model, enginePort, { ...DEFAULT_LOAD_CONFIG, ...config }, engine)
  let ensured = 0
  const instances = {
    list: () => (loaded === false ? [] : [inst]),
    readyFor: () => (loaded === false ? undefined : inst),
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
    onRequest: (e: ApiRequestLog) => log.push(e),
    ...deps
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

  it('thinks for a request that asks for it, also when it was loaded with thinking off', async () => {
    for (const config of [{ thinking: 'off' as const }, { thinkingBudget: 0 }]) {
      const { base, seen } = await setup({ config })
      const last = (): unknown => JSON.parse(seen.at(-1)!.text)
      const on = { chat_template_kwargs: { enable_thinking: true } }
      await fetch(`${base}/v1/chat/completions`, post({ messages: HELLO, ...on, thinking_budget_tokens: 700 }))
      expect(last()).toEqual({ messages: HELLO, ...on, thinking_budget_tokens: 700, reasoning_effort: 'high' })
      await fetch(`${base}/v1/messages`, post({ messages: HELLO, max_tokens: 3000, thinking: { type: 'enabled' } }))
      expect(last()).toMatchObject({ thinking: { type: 'enabled' }, output_config: { effort: 'high' } })
      await fetch(`${base}/v1/responses`, post({ input: 'hi', ...on, reasoning: { summary: 'auto' } }))
      expect(last()).toMatchObject({ reasoning: { summary: 'auto', effort: 'high' } })
      // A request that says nothing about it keeps what the model was loaded with.
      await fetch(`${base}/v1/chat/completions`, post({ messages: HELLO }))
      expect(last()).toEqual({ messages: HELLO })
    }
  })

  it('never gets a file path or a web address to open, and the answer says what to send instead', async () => {
    const { base, seen, log } = await setup()
    const file = 'C:\\Users\\me\\project\\.env'
    const requests = [
      ['/apply-template', { messages: [{ role: 'user', content: [{ type: 'file', file: { file_url: file } }] }] }],
      ['/v1/chat/completions', { messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url: 'http://127.0.0.1:8080/router' } }] }] }],
      ['/v1/responses', { input: [{ type: 'function_call_output', call_id: '1', output: [{ type: 'input_file', file_url: file }] }] }],
      // The part only gets its place while the request is fitted.
      ['/v1/messages', { max_tokens: 50, messages: HELLO, extra_params: { system: [{ type: 'document', source: { type: 'url', url: file } }] } }]
    ] as const
    for (const [path, body] of requests) {
      const res = await fetch(base + path, post(body))
      expect(res.status, path).toBe(400)
      const { error } = (await res.json()) as { error: { message: string } }
      expect(error.message, path).toMatch(/as a data: URL or as base64 data\.$/)
      expect(log.at(-1)).toMatchObject({ status: 400, error: error.message })
    }
    expect(seen).toEqual([])
    const picture = [{ role: 'user', content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,aGVsbG8=' } }] }]
    expect((await fetch(`${base}/v1/chat/completions`, post({ messages: picture }))).status).toBe(200)
    expect(chats(seen)[0].messages).toEqual(picture)
  })

  it('leaves the speed out of the request log when Basalt could not measure one', () => {
    const answer = { usage: { prompt_tokens: 7, completion_tokens: 0 }, timings: { prompt_n: 5, cache_n: 2, predicted_n: 0, predicted_ms: 0, predicted_per_second: null } }
    expect(parseUsage(JSON.stringify(answer), false)).toEqual({ promptTokens: 7, completionTokens: 0, cachedTokens: 2 })
    expect(parseUsage(JSON.stringify({ usage: answer.usage, timings: { prompt_n: null, predicted_n: null, predicted_per_second: null } }), false)).toEqual({ promptTokens: 7, completionTokens: 0 })
    expect(parseUsage(JSON.stringify({ timings: { prompt_n: 5, predicted_n: 9, predicted_per_second: 41.5 } }), false)).toEqual({ promptTokens: 5, completionTokens: 9, tokensPerSecond: 41.5 })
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

describe('the load settings of a Basalt model over the API', () => {
  type Entry = Record<string, unknown> & { config: LoadConfig; estimate: { gpuBytes: number }; error?: { message: string } }
  /** `planned`: what the planner was asked. The estimate knows only those settings, like the app's. */
  async function settings(over: Parameters<typeof setup>[0] = {}): Promise<{ call: (body?: object, mode?: string) => Promise<{ status: number; entry: Entry }>; saved: () => LoadConfig; planned: LoadConfig[]; modes: ModelModeDefaults }> {
    let saved: LoadConfig = DEFAULT_LOAD_CONFIG
    const modes: ModelModeDefaults = {}
    const planned: LoadConfig[] = []
    const { base } = await setup({
      loaded: false,
      model: { info: { architecture: 'qwen4exp', contextLength: 262144, blockCount: 48, expertCount: 64 } as ModelEntry['info'] },
      getLoadDefaults: () => ({ config: saved, custom: true }),
      setLoadDefaults: async (_id, config) => void (saved = config),
      gpus: () => [],
      modes: {
        get: () => modes,
        setLoad: async (_id, mode, load) => void (modes[mode] = { load: typeof load === 'function' ? load(modes[mode]?.load ?? saved) : load } as ModelModeDefaults['re'])
      },
      primeEstimate: async (_m, config) => {
        await new Promise((r) => setTimeout(r, 5))
        planned.push(config)
      },
      estimate: (_m, config) => ({ gpuBytes: planned.includes(config) ? config.contextLength : 0 }) as unknown as MemoryEstimate,
      ...over
    })
    const call = async (body?: object, mode?: string): Promise<{ status: number; entry: Entry }> => {
      const res = await fetch(`${base}/v1/models/pack${mode ? `/modes/${mode}` : ''}/load-config`, body ? post(body) : undefined)
      return { status: res.status, entry: (await res.json()) as Entry }
    }
    return { call, saved: () => saved, planned, modes }
  }

  it('say that it runs on Basalt, and the estimate waits for Basalt’s memory plan', async () => {
    const { call, planned } = await settings()
    const { entry } = await call()
    expect(entry).toMatchObject({ engine: 'basalt', moe_layers: null, has_draft: false, draft_choices: [], estimate: { gpuBytes: 8192 } })
    // RulZ Coding Agent reads these fields whatever the engine is.
    for (const key of ['gpuLayers', 'flashAttention', 'cacheTypeK', 'cacheTypeV', 'useDraft']) expect(entry.config).toHaveProperty(key)
    expect((await call({ config: { contextLength: 65536 }, dry_run: true })).entry).toMatchObject({ dry_run: true, estimate: { gpuBytes: 65536 } })
    expect((await call(undefined, 're')).entry).toMatchObject({ engine: 'basalt', mode: 're', estimate: { gpuBytes: 8192 } })
    expect(planned.map((c) => c.contextLength)).toEqual([8192, 65536, 8192])
  })

  it('answer without the plan when Basalt takes too long for it', async () => {
    let asked = 0
    const { call } = await settings({ primeEstimate: () => (asked++, new Promise(() => undefined)) })
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    try {
      const answer = call()
      while (!asked) await new Promise((r) => setImmediate(r))
      // RulZ Coding Agent gives up after 10 s.
      await vi.advanceTimersByTimeAsync(9000)
      expect((await answer).entry).toMatchObject({ engine: 'basalt', estimate: { gpuBytes: 0 } })
    } finally {
      vi.useRealTimers()
    }
  })

  it('take what a Basalt model has', async () => {
    const { call, saved } = await settings()
    const config = { contextLength: 32768, parallel: 2, thinking: 'off', reasoningEffort: 'low', thinkingBudget: 500, adapters: [], sampling: { temperature: 0.5, xtcProbability: 0.2, override: true } }
    const { status, entry } = await call({ config })
    expect(status).toBe(200)
    expect(entry.config).toMatchObject(config)
    expect(saved()).toMatchObject(config)
  })

  it('refuse what only llama.cpp has, by name, and change nothing', async () => {
    const { call, saved, modes } = await settings()
    const said = async (config: object, over: object = {}, mode?: string): Promise<string> => {
      const { status, entry } = await call({ config, ...over }, mode)
      expect(status).toBe(400)
      return entry.error!.message
    }
    expect(await said({ gpuLayers: 20, contextLength: 4096 })).toMatch(/^gpuLayers does nothing for pack, because it runs on Basalt and not on llama\.cpp\. Choose /)
    expect(await said({ cacheTypeK: 'q4_0', cacheTypeV: 'q4_0', draftFile: 'builtin' }, { dry_run: true })).toMatch(/^cacheTypeK, cacheTypeV and draftFile do nothing for pack/)
    expect(await said({ sampling: { temperature: 1, dryMultiplier: 0.8 } })).toMatch(/^sampling\.dryMultiplier does nothing/)
    expect(await said({ cpuMoe: 'all' }, { reload: true }, 're')).toMatch(/^cpuMoe does nothing/)
    expect(await said({ gpuLayers: 'many' })).toMatch(/^Invalid load setting gpuLayers/)
    expect(saved()).toBe(DEFAULT_LOAD_CONFIG)
    expect(modes).toEqual({})
  })

  it('take back what they showed, with the changes a Basalt model has', async () => {
    const { call, saved, modes } = await settings()
    const { entry } = await call()
    expect((await call({ config: { ...entry.config, contextLength: 16384 } })).status).toBe(200)
    // Also the settings that change each other in llama.cpp stay as they were.
    expect(saved()).toEqual({ ...DEFAULT_LOAD_CONFIG, contextLength: 16384 })
    const { sampling: _all, ...forMode } = (await call(undefined, 're')).entry.config
    expect((await call({ config: { ...forMode, parallel: 3 } }, 're')).status).toBe(200)
    expect(modes.re?.load).toEqual({ ...saved(), parallel: 3 })
    // What a mode was shown counts, not what the model has without it.
    modes.re!.load = { ...modes.re!.load!, gpuLayers: 7 }
    expect((await call({ config: { gpuLayers: 7 }, dry_run: true }, 're')).status).toBe(200)
    expect((await call({ config: { gpuLayers: 7 }, dry_run: true })).status).toBe(400)
  })

  it('turn faster repeated text (Basalt’s prompt lookup) off and on as ngramSuffix, where the model has it', async () => {
    const { call, saved, modes } = await settings()
    expect((await call()).entry.config).toMatchObject({ ngramSuffix: true })
    const off = await call({ config: { ngramSuffix: false } })
    expect(off.status).toBe(200)
    expect(off.entry.config).toMatchObject({ ngramSuffix: false })
    expect(saved()).toEqual({ ...DEFAULT_LOAD_CONFIG, basalt: { ...DEFAULT_LOAD_CONFIG.basalt, suffixDraft: false } })
    expect((await call({ config: { ngramSuffix: true } }, 're')).status).toBe(200)
    expect(modes.re?.load?.basalt.suffixDraft).toBe(true)
    // llama.cpp's own switch is never touched for a Basalt model.
    expect([saved().ngramSuffix, modes.re?.load?.ngramSuffix]).toEqual([false, false])
    // A model without prompt lookup has nothing to turn on, so it is refused like llama.cpp's settings; off is what it shows.
    const glimmer = await settings({ model: { info: { architecture: 'museglimmer', contextLength: 131072 } as ModelEntry['info'] } })
    expect((await glimmer.call()).entry.config).toMatchObject({ ngramSuffix: false })
    const refused = await glimmer.call({ config: { ngramSuffix: true } })
    expect(refused.status).toBe(400)
    expect(refused.entry.error!.message).toMatch(/^ngramSuffix does nothing for pack, because it runs on Basalt/)
    expect((await glimmer.call({ config: { ngramSuffix: false } })).status).toBe(200)
  })

  it('take the decensor for a model that takes a control vector, and refuse it for one that does not', async () => {
    const { call, saved } = await settings()
    expect((await call({ config: { decensor: 'off', decensorStrength: 0.7 } })).status).toBe(200)
    expect(saved()).toMatchObject({ decensor: 'off', decensorStrength: 0.7 })
    // gemma4 has no residual place, so Basalt applies no control vector to it; Basalt does steer mistral5, but no
    // llama.cpp build can make a map for it, so the keys do nothing there either.
    for (const arch of ['gemma4', 'mistral5']) {
      const other = await settings({ model: { info: { architecture: arch, contextLength: 131072 } as ModelEntry['info'] } })
      const refused = await other.call({ config: { decensorStrength: 0.7 } })
      expect(refused.status, arch).toBe(400)
      expect(refused.entry.error!.message, arch).toMatch(/^decensorStrength does nothing for pack, because it runs on Basalt/)
    }
    // Basalt works no map out itself, so 'auto' would be stored and then do nothing.
    const auto = await call({ config: { decensor: 'auto' } })
    expect(auto.status).toBe(400)
    expect(auto.entry.error!.message).toMatch(/^decensor 'auto' does nothing for pack, because Basalt cannot work a refusal map out itself\./)
    expect(saved()).toMatchObject({ decensor: 'off' })
  })

  it('stay as they were for a llama.cpp model', async () => {
    const { call, saved, planned } = await settings({ engine: null })
    const { entry } = await call()
    expect(entry).not.toHaveProperty('engine')
    expect(entry.moe_layers).toBe(48)
    expect((await call({ config: { gpuLayers: 20, cpuMoe: 5, sampling: { dryMultiplier: 0.8 } } })).status).toBe(200)
    expect(saved()).toMatchObject({ gpuLayers: 20, cpuMoe: 5, moeCache: false, sampling: { dryMultiplier: 0.8 } })
    expect(planned).toEqual([])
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
