// Fixes to a request from another program before the model server gets it: Claude Code's changing first line, the
// order of tools, room for the answer after thinking, and effort levels the model's template refuses.
import http from 'node:http'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SAMPLING, DEFAULT_SETTINGS } from '@shared/defaults'
import type { ApiRequestLog, ApiServerSettings, ChatRequest, LoadConfig, LoadedInstance, ModelEntry } from '@shared/types'
import { ChatService } from '../src/main/chat/service'
import type { InstanceManager } from '../src/main/engine/instances'
import { ApiServer } from '../src/main/server/apiServer'
import { ToolOrders, answerReserve, effortCapsOf, fixRequest, nearestEffort, pinBillingStamp, withAnswerRoom, withStableTools, withSupportedEffort } from '../src/main/server/requestFixes'
import { settingsSchema } from '../src/main/settings/schema'

describe("Claude Code's billing line", () => {
  // The line as Claude Code 2.1.353 sends it: the 4th part of cc_version follows the conversation's first message.
  const line = (stamp: string): string => `x-anthropic-billing-header: cc_version=2.1.353.${stamp}; cc_entrypoint=sdk-cli;`

  it('is the same for every conversation once its stamp is pinned', () => {
    const body = (stamp: string): Record<string, unknown> => ({ model: 'm', system: [{ type: 'text', text: line(stamp) }, { type: 'text', text: 'You are an agent.', cache_control: { type: 'ephemeral' } }], messages: [] })
    const a = pinBillingStamp(body('473'))
    const b = pinBillingStamp(body('82f'))
    expect(a).toEqual(b)
    expect(a?.system).toEqual([{ type: 'text', text: 'x-anthropic-billing-header: cc_version=2.1.353.000; cc_entrypoint=sdk-cli;' }, { type: 'text', text: 'You are an agent.', cache_control: { type: 'ephemeral' } }])
    // Pinned already: nothing to do.
    expect(pinBillingStamp(a!)).toBeNull()
  })

  it('pins a per-request value too, in a system prompt sent as one text', () => {
    const system = 'x-anthropic-billing-header: cc_version=2.1.80.a1b2; cc_entrypoint=cli; cch=9f3e1;\nYou are Claude Code. cch=keep cc_version=1.2.3.4;'
    expect(pinBillingStamp({ system })?.system).toBe('x-anthropic-billing-header: cc_version=2.1.80.0000; cc_entrypoint=cli; cch=00000;\nYou are Claude Code. cch=keep cc_version=1.2.3.4;')
  })

  it('leaves the original request as it was', () => {
    const body = { system: [{ type: 'text', text: line('abc') }] }
    pinBillingStamp(body)
    expect(body.system[0].text).toBe(line('abc'))
  })

  it('touches nothing else', () => {
    expect(pinBillingStamp({ system: 'You are helpful. x-anthropic-billing-header: cc_version=1.2.3.4;' })).toBeNull()
    expect(pinBillingStamp({ system: [{ type: 'text', text: 'Intro' }, { type: 'text', text: line('abc') }] })).toBeNull()
    expect(pinBillingStamp({ system: 'x-anthropic-billing-header: cc_version=2.1.353; cc_entrypoint=cli;' })).toBeNull()
    expect(pinBillingStamp({ system: [{ type: 'image' }] })).toBeNull()
    expect(pinBillingStamp({ messages: [] })).toBeNull()
    // A value past the first line, or far into an endless one, is not the header's.
    expect(pinBillingStamp({ system: `x-anthropic-billing-header:\ncc_version=1.2.3.4;` })).toBeNull()
    expect(pinBillingStamp({ system: `x-anthropic-billing-header: ${'x'.repeat(400)} cch=abc;` })).toBeNull()
  })
})

describe('the order of tools', () => {
  const tools = (...names: string[]): { name: string }[] => names.map((name) => ({ name }))
  const namesOf = (json: Record<string, unknown> | null): string[] | null => (json ? (json.tools as { name: string }[]).map((t) => t.name) : null)

  it('the same tools in another order are put back the way they were first sent', () => {
    const orders = new ToolOrders()
    expect(withStableTools('/v1/messages', { tools: tools('Bash', 'Edit', 'Read', 'Write') }, orders)).toBeNull()
    expect(namesOf(withStableTools('/v1/messages', { tools: tools('Read', 'Write', 'Bash', 'Edit') }, orders))).toEqual(['Bash', 'Edit', 'Read', 'Write'])
    // And again: the remembered order holds.
    expect(namesOf(withStableTools('/v1/messages', { tools: tools('Write', 'Read', 'Edit', 'Bash') }, orders))).toEqual(['Bash', 'Edit', 'Read', 'Write'])
  })

  it('a new tool follows the known ones, and a missing one leaves the rest in order', () => {
    const orders = new ToolOrders()
    withStableTools('/v1/messages', { tools: tools('Bash', 'Edit', 'Read', 'Write') }, orders)
    expect(namesOf(withStableTools('/v1/messages', { tools: tools('Grep', 'Write', 'Read', 'Bash') }, orders))).toEqual(['Bash', 'Read', 'Write', 'Grep'])
    // That order is remembered as well, and is the newest.
    expect(namesOf(withStableTools('/v1/messages', { tools: tools('Write', 'Grep', 'Bash', 'Read') }, orders))).toEqual(['Bash', 'Read', 'Write', 'Grep'])
  })

  it('tools that share less than half their names with any order are left as sent', () => {
    const orders = new ToolOrders()
    withStableTools('/v1/messages', { tools: tools('Bash', 'Edit', 'Read', 'Write') }, orders)
    expect(withStableTools('/v1/messages', { tools: tools('search', 'Write', 'fetch', 'open', 'Bash', 'close') }, orders)).toBeNull()
  })

  it('reads the name where each request shape has it, and keeps each tool whole', () => {
    const orders = new ToolOrders()
    const fn = (name: string): unknown => ({ type: 'function', function: { name, parameters: { type: 'object' } } })
    expect(withStableTools('/v1/chat/completions', { tools: [fn('a'), fn('b')] }, orders)).toBeNull()
    expect(withStableTools('/v1/chat/completions', { tools: [fn('b'), fn('a')] }, orders)?.tools).toEqual([fn('a'), fn('b')])
    const flat = (name: string): unknown => ({ type: 'function', name, strict: true })
    expect(withStableTools('/v1/responses', { tools: [flat('b'), flat('a')] }, orders)?.tools).toEqual([flat('a'), flat('b')])
  })

  it('leaves alone what it cannot order', () => {
    const orders = new ToolOrders()
    withStableTools('/v1/messages', { tools: tools('a', 'b') }, orders)
    expect(withStableTools('/v1/messages', { tools: tools('b') }, orders)).toBeNull()
    expect(withStableTools('/v1/messages', { tools: tools('b', 'a', 'b') }, orders)).toBeNull()
    expect(withStableTools('/v1/responses', { tools: [{ type: 'web_search' }, { type: 'function', name: 'b' }, { type: 'function', name: 'a' }] }, orders)).toBeNull()
    expect(withStableTools('/v1/completions', { tools: tools('b', 'a') }, orders)).toBeNull()
    expect(withStableTools('/v1/messages', { tools: 'none' }, orders)).toBeNull()
  })

  it('forgets the oldest orders', () => {
    const orders = new ToolOrders(2)
    orders.order(['a', 'b'])
    orders.order(['c', 'd'])
    orders.order(['e', 'f'])
    // ['a', 'b'] is forgotten, so the other order of the two is taken as it comes.
    expect(orders.order(['b', 'a'])).toEqual(['b', 'a'])
    expect(orders.order(['f', 'e'])).toEqual(['e', 'f'])
  })
})

describe('room for the answer', () => {
  it('keeps a quarter of the limit, at least 512 tokens and at most half', () => {
    expect([8, 31, 32, 100, 1024, 2048, 4096, 32000, 64000].map(answerReserve)).toEqual([0, 0, 16, 50, 512, 512, 1024, 8000, 16000])
  })

  it("Messages: Claude Code's budget of all but one token is lowered", () => {
    const out = withAnswerRoom('/v1/messages', { max_tokens: 32000, thinking: { type: 'enabled', budget_tokens: 31999, display: 'omitted' } })
    expect(out).toEqual({ json: { max_tokens: 32000, thinking: { type: 'enabled', budget_tokens: 24000, display: 'omitted' } }, limit: 32000, budget: 24000, asked: 31999 })
  })

  it('Messages: a request that names no budget gets one', () => {
    expect(withAnswerRoom('/v1/messages', { max_tokens: 64000, thinking: { type: 'adaptive', display: 'omitted' } })?.json.thinking).toEqual({ type: 'enabled', budget_tokens: 48000, display: 'omitted' })
    expect(withAnswerRoom('/v1/messages', { max_tokens: 4096 })).toMatchObject({ json: { thinking: { type: 'enabled', budget_tokens: 3072 } }, budget: 3072, limit: 4096 })
  })

  it('Chat Completions and Responses: the budget field llama-server reads', () => {
    expect(withAnswerRoom('/v1/chat/completions', { max_tokens: 2000 })?.json).toEqual({ max_tokens: 2000, reasoning_budget_tokens: 1488 })
    expect(withAnswerRoom('/v1/chat/completions', { max_completion_tokens: 4000, max_tokens: 100, thinking_budget_tokens: 4000 })?.json).toEqual({ max_completion_tokens: 4000, max_tokens: 100, thinking_budget_tokens: 3000 })
    expect(withAnswerRoom('/v1/responses', { max_output_tokens: 8000, reasoning: { effort: 'high' } })?.json).toEqual({ max_output_tokens: 8000, reasoning: { effort: 'high' }, reasoning_budget_tokens: 6000 })
  })

  it('leaves a request alone that needs nothing', () => {
    // No limit, or one too small to split.
    expect(withAnswerRoom('/v1/messages', { thinking: { type: 'enabled', budget_tokens: 5000 } })).toBeNull()
    expect(withAnswerRoom('/v1/messages', { max_tokens: 1 })).toBeNull()
    expect(withAnswerRoom('/v1/chat/completions', { max_tokens: '100' })).toBeNull()
    // Thinking is off.
    expect(withAnswerRoom('/v1/messages', { max_tokens: 4096, thinking: { type: 'disabled' } })).toBeNull()
    expect(withAnswerRoom('/v1/chat/completions', { max_tokens: 4096, chat_template_kwargs: { enable_thinking: false } })).toBeNull()
    expect(withAnswerRoom('/v1/chat/completions', { max_tokens: 4096, reasoning_effort: 'none' })).toBeNull()
    expect(withAnswerRoom('/v1/responses', { max_output_tokens: 4096, reasoning: { effort: 'none' } })).toBeNull()
    // Its own budget leaves room already, or says "off" (0) or "no limit" (-1).
    expect(withAnswerRoom('/v1/messages', { max_tokens: 32000, thinking: { type: 'enabled', budget_tokens: 10000 } })).toBeNull()
    expect(withAnswerRoom('/v1/chat/completions', { max_tokens: 4096, reasoning_budget_tokens: 0 })).toBeNull()
    expect(withAnswerRoom('/v1/chat/completions', { max_tokens: 4096, thinking_budget_tokens: -1 })).toBeNull()
    // Other requests have no thinking to limit.
    expect(withAnswerRoom('/v1/completions', { max_tokens: 4096 })).toBeNull()
    expect(withAnswerRoom('/v1/messages/count_tokens', { max_tokens: 4096 })).toBeNull()
  })

  it("the budget the model was loaded with stays when it is the smaller one", () => {
    expect(withAnswerRoom('/v1/chat/completions', { max_tokens: 4096 }, 1000)).toBeNull()
    expect(withAnswerRoom('/v1/chat/completions', { max_tokens: 4096 }, 4000)?.budget).toBe(3072)
    // A request's own budget still counts against the limit, whatever the model's is.
    expect(withAnswerRoom('/v1/chat/completions', { max_tokens: 4096, reasoning_budget_tokens: 4096 }, 1000)?.budget).toBe(3072)
  })
})

describe('effort levels', () => {
  const caps = { levels: ['low', 'medium', 'high'], rejected: ['minimal', 'xhigh', 'max'] }

  it('reads what the model server says about its template', () => {
    expect(effortCapsOf({ chat_template_caps: { supports_reasoning_effort: true, reasoning_effort_levels: ['low', 'high'], reasoning_effort_rejected: ['max', 5] } })).toEqual({ levels: ['low', 'high'], rejected: ['max'] })
    expect(effortCapsOf({ chat_template_caps: { reasoning_effort_levels: [], reasoning_effort_rejected: [] } })).toBeUndefined()
    expect(effortCapsOf({})).toBeUndefined()
    expect(effortCapsOf(null)).toBeUndefined()
  })

  it('picks the nearest level the model has, the higher of two equally near', () => {
    expect(nearestEffort('max', caps)).toBe('high')
    expect(nearestEffort('xhigh', caps)).toBe('high')
    expect(nearestEffort('minimal', caps)).toBe('low')
    expect(nearestEffort('medium', { levels: ['none', 'low', 'high'], rejected: ['medium'] })).toBe('high')
    expect(nearestEffort('xhigh', { levels: ['none'], rejected: ['xhigh'] })).toBeNull()
    // A level the list names but the template also refuses is not offered.
    expect(nearestEffort('max', { levels: ['low', 'xhigh'], rejected: ['xhigh', 'max'] })).toBe('low')
  })

  it('replaces a refused level where each request shape has it', () => {
    expect(withSupportedEffort('/v1/chat/completions', { model: 'm', reasoning_effort: 'max' }, caps)).toEqual({ json: { model: 'm', reasoning_effort: 'high' }, asked: 'max', used: 'high' })
    expect(withSupportedEffort('/v1/messages', { output_config: { effort: 'xhigh', format: { type: 'json' } } }, caps)?.json).toEqual({ output_config: { effort: 'high', format: { type: 'json' } } })
    expect(withSupportedEffort('/v1/responses', { reasoning: { effort: 'minimal', summary: 'auto' } }, caps)?.json).toEqual({ reasoning: { effort: 'low', summary: 'auto' } })
  })

  it('sends the request without a level when the model has none to offer', () => {
    const none = { levels: [], rejected: ['max'] }
    expect(withSupportedEffort('/v1/chat/completions', { model: 'm', reasoning_effort: 'max' }, none)).toEqual({ json: { model: 'm' }, asked: 'max', used: null })
    expect(withSupportedEffort('/v1/messages', { output_config: { effort: 'max' } }, none)?.json).toEqual({ output_config: {} })
  })

  it('leaves a level the template takes, and a model whose levels are not known', () => {
    expect(withSupportedEffort('/v1/chat/completions', { reasoning_effort: 'high' }, caps)).toBeNull()
    expect(withSupportedEffort('/v1/chat/completions', { reasoning_effort: 'none' }, caps)).toBeNull()
    expect(withSupportedEffort('/v1/chat/completions', { reasoning_effort: 'max' }, undefined)).toBeNull()
    expect(withSupportedEffort('/v1/chat/completions', { reasoning_effort: 'max' }, { levels: ['low'], rejected: [] })).toBeNull()
    expect(withSupportedEffort('/v1/chat/completions', {}, caps)).toBeNull()
    expect(withSupportedEffort('/v1/completions', { reasoning_effort: 'max' }, caps)).toBeNull()
    expect(withSupportedEffort('/v1/messages', { output_config: 'max' }, caps)).toBeNull()
  })
})

describe('all fixes on one request', () => {
  const opts = (over: Partial<Parameters<typeof fixRequest>[2]> = {}): Parameters<typeof fixRequest>[2] => ({ toolOrders: new ToolOrders(), answerRoom: true, thinkingOff: false, serverBudget: null, ...over })
  const claudeCode = (): Record<string, unknown> => ({
    model: 'claude-opus',
    max_tokens: 64000,
    thinking: { type: 'adaptive' },
    output_config: { effort: 'max' },
    system: [{ type: 'text', text: 'x-anthropic-billing-header: cc_version=2.1.353.a05; cc_entrypoint=cli;' }, { type: 'text', text: 'You are Claude Code.' }],
    tools: [{ name: 'Read' }, { name: 'Bash' }],
    messages: [{ role: 'user', content: 'hi' }]
  })

  it('says what it changed, and changes nothing in the request it was given', () => {
    const o = opts({ effort: { levels: ['low', 'high'], rejected: ['max'] } })
    o.toolOrders.order(['Bash', 'Read'])
    const request = claudeCode()
    const before = JSON.stringify(request)
    const out = fixRequest('/v1/messages', request, o)
    expect(out?.notes).toEqual(["Claude Code's session stamp pinned", 'tools put in their earlier order', 'effort "max" sent as "high" (the model has no "max")', 'thinking limited to 48,000 of 64,000 tokens'])
    expect(out?.json).toEqual({
      ...claudeCode(),
      thinking: { type: 'enabled', budget_tokens: 48000 },
      output_config: { effort: 'high' },
      system: [{ type: 'text', text: 'x-anthropic-billing-header: cc_version=2.1.353.000; cc_entrypoint=cli;' }, { type: 'text', text: 'You are Claude Code.' }],
      tools: [{ name: 'Bash' }, { name: 'Read' }]
    })
    expect(JSON.stringify(request)).toBe(before)
  })

  it('on NInfer, makes room for the answer only in an Anthropic request, and only with a budget NInfer takes (1024 or more)', () => {
    const ninfer = opts({ engine: 'ninfer' })
    // NInfer reads no per-request thinking budget in Chat Completions or Responses: nothing is added there.
    expect(fixRequest('/v1/chat/completions', { max_tokens: 4096, messages: [] }, ninfer)).toBeNull()
    expect(fixRequest('/v1/responses', { max_output_tokens: 4096, input: 'hi' }, ninfer)).toBeNull()
    const big = fixRequest('/v1/messages', { max_tokens: 4096, messages: [] }, ninfer)
    expect(big?.json.thinking).toEqual({ type: 'enabled', budget_tokens: 3072 })
    // 300 tokens leaves 150 to think: NInfer would answer 400, so the request goes as it is.
    expect(fixRequest('/v1/messages', { max_tokens: 300, messages: [] }, ninfer)).toBeNull()
    // llama-server still gets the small budget.
    expect(fixRequest('/v1/messages', { max_tokens: 300, messages: [] }, opts())?.json.thinking).toEqual({ type: 'enabled', budget_tokens: 150 })
  })

  it('a request that needs nothing comes back as null', () => {
    expect(fixRequest('/v1/chat/completions', { model: 'm', messages: [{ role: 'user', content: 'hi' }] }, opts())).toBeNull()
    expect(fixRequest('/v1/embeddings', { model: 'm', input: 'x', max_tokens: 4096 }, opts())).toBeNull()
  })

  it('answer room can be turned off, and is off for a model that does not think', () => {
    const body = { max_tokens: 4096, messages: [] }
    expect(fixRequest('/v1/chat/completions', body, opts())?.notes).toEqual(['thinking limited to 3,072 of 4,096 tokens'])
    expect(fixRequest('/v1/chat/completions', body, opts({ answerRoom: false }))).toBeNull()
    expect(fixRequest('/v1/chat/completions', body, opts({ thinkingOff: true }))).toBeNull()
    expect(fixRequest('/v1/chat/completions', body, opts({ serverBudget: 0 }))).toBeNull()
    expect(fixRequest('/v1/chat/completions', { ...body, reasoning_budget_tokens: 4000 }, opts())?.notes).toEqual(['thinking limited to 3,072 of 4,096 tokens (4,000 asked)'])
  })
})

describe('the setting', () => {
  it('is on unless it was turned off', () => {
    expect(DEFAULT_SETTINGS.apiServer.answerRoom).toBe(true)
    const parsed = (apiServer: Record<string, unknown>): ApiServerSettings => settingsSchema.parse({ apiServer }).apiServer
    expect(parsed({ ...DEFAULT_SETTINGS.apiServer, answerRoom: false }).answerRoom).toBe(false)
    // Settings saved before the option existed: absent counts as on.
    const { answerRoom: _unused, ...old } = DEFAULT_SETTINGS.apiServer
    expect(parsed(old).answerRoom !== false).toBe(true)
  })
})

// ---------- through the API server ----------

describe('a request through the API server', () => {
  let upstream: http.Server
  let server: ApiServer
  let url: string
  let got: Record<string, unknown>[]
  let logged: ApiRequestLog[]
  let settings: Partial<ApiServerSettings>
  let config: Partial<LoadConfig>
  let effort: LoadedInstance['effort']

  const listen = async (s: http.Server): Promise<number> => {
    await new Promise<void>((r) => s.listen(0, '127.0.0.1', () => r()))
    return (s.address() as { port: number }).port
  }

  beforeEach(async () => {
    got = []
    logged = []
    settings = {}
    config = {}
    effort = undefined
    upstream = http.createServer((req, res) => {
      const chunks: Buffer[] = []
      req.on('data', (c: Buffer) => chunks.push(c))
      req.on('end', () => {
        got.push(JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}') as Record<string, unknown>)
        res.writeHead(200, { 'content-type': 'application/json' }).end('{}')
      })
    })
    const port = await listen(upstream)
    const inst = (): LoadedInstance => ({ instanceId: 'i1', modelId: 'm', modelName: 'm', status: 'ready', port, contextLength: null, config: { ...DEFAULT_LOAD_CONFIG, ...config }, adapters: [], hasVision: false, effort }) as unknown as LoadedInstance
    const instances = {
      list: () => [inst()],
      get: () => inst(),
      readyFor: () => inst(),
      baseUrl: () => `http://127.0.0.1:${port}`,
      acquire: () => () => undefined,
      fetch: (_i: LoadedInstance, path: string, init?: RequestInit) => fetch(`http://127.0.0.1:${port}${path}`, init),
      trackPrompt: async () => () => undefined
    } as unknown as InstanceManager
    const probe = http.createServer()
    const apiPort = await listen(probe)
    await new Promise<void>((r) => probe.close(() => r()))
    const model = { id: 'm', name: 'm', folder: '', path: 'C:\\m.gguf', files: [], sizeBytes: 1, info: null, modifiedAt: 0 } as ModelEntry
    server = new ApiServer({
      instances,
      getModels: () => [model],
      getSettings: () => ({ autoStart: false, port: apiPort, bind: 'localhost', apiKey: '', cors: false, idleUnloadMinutes: 0, defaultModelId: '', unknownModelFallback: false, ...settings }),
      getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
      setLoadDefaults: async () => undefined,
      estimate: () => null,
      gpus: () => [],
      onStatus: () => undefined,
      onRequest: (entry) => {
        const at = logged.findIndex((l) => l.id === entry.id)
        if (at < 0) logged.push(entry)
        else logged[at] = entry
      }
    })
    await server.start()
    url = `http://127.0.0.1:${apiPort}`
  })
  afterEach(async () => {
    await server.stop()
    upstream.closeAllConnections()
    await new Promise<void>((r) => upstream.close(() => r()))
  })

  const post = async (path: string, body: unknown): Promise<number> => {
    const res = await fetch(`${url}${path}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })
    await res.text()
    return res.status
  }
  const system = (stamp: string): unknown[] => [{ type: 'text', text: `x-anthropic-billing-header: cc_version=2.1.353.${stamp}; cc_entrypoint=cli;` }, { type: 'text', text: 'You are Claude Code.' }]

  it('two Claude Code conversations reach the model server with the same start', async () => {
    const tools = [{ name: 'Bash' }, { name: 'Read' }]
    await post('/v1/messages?beta=true', { model: 'm', max_tokens: 32000, thinking: { type: 'enabled', budget_tokens: 31999 }, system: system('473'), tools, messages: [{ role: 'user', content: 'Say hi' }] })
    await post('/v1/messages?beta=true', { model: 'm', max_tokens: 32000, thinking: { type: 'enabled', budget_tokens: 31999 }, system: system('82f'), tools: [...tools].reverse(), messages: [{ role: 'user', content: 'List the files here' }] })
    expect(got).toHaveLength(2)
    expect(got[0].system).toEqual(got[1].system)
    expect(got[0].tools).toEqual(got[1].tools)
    expect(got[1].thinking).toEqual({ type: 'enabled', budget_tokens: 24000 })
    expect(logged.at(-1)?.notes).toEqual(["Claude Code's session stamp pinned", 'tools put in their earlier order', 'thinking limited to 24,000 of 32,000 tokens (31,999 asked)'])
  })

  it('an effort level the loaded model refuses is sent as the nearest one it has', async () => {
    effort = { levels: ['low', 'medium', 'high'], rejected: ['minimal', 'xhigh', 'max'] }
    expect(await post('/v1/chat/completions', { model: 'm', reasoning_effort: 'max', messages: [] })).toBe(200)
    expect(got[0].reasoning_effort).toBe('high')
    expect(logged.at(-1)?.notes).toEqual(['effort "max" sent as "high" (the model has no "max")'])
  })

  it('answer room follows the setting and the model\'s own thinking settings', async () => {
    const body = { model: 'm', max_tokens: 4096, messages: [] }
    await post('/v1/chat/completions', body)
    settings = { answerRoom: false }
    await post('/v1/chat/completions', body)
    settings = {}
    config = { thinking: 'off' }
    await post('/v1/chat/completions', body)
    config = { thinkingBudget: 500 }
    await post('/v1/chat/completions', body)
    expect(got.map((g) => g.reasoning_budget_tokens)).toEqual([3072, undefined, undefined, undefined])
  })

  it('a request that needs no fix is passed on byte for byte', async () => {
    let raw = ''
    upstream.removeAllListeners('request')
    upstream.on('request', (req: http.IncomingMessage, res: http.ServerResponse) => {
      req.setEncoding('utf8')
      req.on('data', (c: string) => (raw += c))
      req.on('end', () => void res.writeHead(200, { 'content-type': 'application/json' }).end('{}'))
    })
    const sent = '{"model":"m",   "messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"a"}}]}'
    await (await fetch(`${url}/v1/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: sent })).text()
    expect(raw).toBe(sent)
    expect(logged.at(-1)?.notes).toBeUndefined()
  })
})

describe("the app's own chat", () => {
  it('sends an effort level the model refuses as the nearest one it has', async () => {
    const bodies: Record<string, unknown>[] = []
    const upstream = http.createServer((req, res) => {
      const chunks: Buffer[] = []
      req.on('data', (c: Buffer) => chunks.push(c))
      req.on('end', () => {
        if (req.url !== '/v1/chat/completions') return void res.writeHead(200, { 'content-type': 'application/json' }).end('{}')
        bodies.push(JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>)
        res.writeHead(200, { 'content-type': 'text/event-stream' })
        res.end(`data: ${JSON.stringify({ choices: [{ delta: { content: 'Hello' }, finish_reason: 'stop' }] })}\n\ndata: [DONE]\n\n`)
      })
    })
    await new Promise<void>((r) => upstream.listen(0, '127.0.0.1', () => r()))
    const port = (upstream.address() as { port: number }).port
    let effort: LoadedInstance['effort'] = { levels: ['low', 'high', 'xhigh'], rejected: ['minimal', 'medium', 'max'] }
    const inst = (): LoadedInstance => ({ instanceId: 'i1', modelId: 'm', modelName: 'm', status: 'ready', port, contextLength: null, config: DEFAULT_LOAD_CONFIG, adapters: [], effort }) as unknown as LoadedInstance
    const instances = {
      list: () => [inst()],
      get: () => inst(),
      readyFor: () => inst(),
      baseUrl: () => `http://127.0.0.1:${port}`,
      acquire: () => () => undefined,
      fetch: (_i: LoadedInstance, path: string, init?: RequestInit) => fetch(`http://127.0.0.1:${port}${path}`, init),
      trackPrompt: async () => () => undefined
    } as unknown as InstanceManager
    const request = (reasoningEffort: ChatRequest['sampling']['reasoningEffort']): ChatRequest => ({ requestId: 'r', modelId: 'm', messages: [{ role: 'user', content: 'hi' }], sampling: { ...DEFAULT_SAMPLING, reasoningEffort }, overflow: 'stop' })
    try {
      const chat = new ChatService(instances, () => undefined)
      await chat.start(request('medium'))
      await chat.start(request('low'))
      effort = undefined
      await chat.start(request('medium'))
      expect(bodies.map((b) => b.reasoning_effort)).toEqual(['high', 'low', 'medium'])
    } finally {
      upstream.closeAllConnections()
      await new Promise<void>((r) => upstream.close(() => r()))
    }
  })
})
