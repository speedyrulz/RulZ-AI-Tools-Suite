// On-demand tools on a model run by llama-server (0.83.0): tools loaded in the chat are described in the load result, the
// prompt's list at the start stays the same, and the request's tools still hold them so the server accepts the calls.
// A fake llama-server; no model.
import http from 'node:http'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SAMPLING } from '@shared/defaults'
import { describedToolsText, META_LOAD, META_TOOL_DEFS, TOOLS_DESCRIBED_NOTE, toolDefinition } from '@shared/tools'
import type { ChatRequest, LoadedInstance, McpToolInfo, StreamEvent, ToolRequest, WireMessage } from '@shared/types'
import { ChatService, type RecordedRound, type ToolSet } from '../src/main/chat/service'
import type { InstanceManager } from '../src/main/engine/instances'

const tool = (name: string): McpToolInfo => ({ qualifiedName: `rea__${name}`, server: 'rea', name, description: `${name} does a thing`, inputSchema: { type: 'object', properties: {} } })
const TOOLS = ['a', 'b', 'c'].map(tool)
const A = 'rea__a'
const B = 'rea__b'
const C = 'rea__c'

/** What src/main/index.ts builds for a request: the loader tools, the loaded tools in the order of the servers, and a note. */
const getTools = (req: ToolRequest): ToolSet => {
  if (req.mode === 'all') return { defs: TOOLS.map(toolDefinition) }
  const active = TOOLS.filter((t) => req.active.includes(t.qualifiedName))
  return {
    defs: [...META_TOOL_DEFS, ...active.map(toolDefinition)],
    note: `Loaded tools: ${active.map((t) => t.qualifiedName).sort().join(', ') || 'none'}.${req.describing ? `\n${TOOLS_DESCRIBED_NOTE}` : ''}`
  }
}

const namesOf = (tools: unknown): string[] => ((tools as { function: { name: string } }[] | undefined) ?? []).map((t) => t.function.name)

/** The chat so far: the user asks, the model loads tools, and the result describes them. */
const afterLoad = (...names: string[]): WireMessage[] => {
  const defs = names.map((n) => toolDefinition(TOOLS.find((t) => t.qualifiedName === n)!))
  return [
    { role: 'user', content: 'start' },
    { role: 'assistant', content: '', tool_calls: [{ id: 'l1', type: 'function', function: { name: META_LOAD, arguments: JSON.stringify({ names }) } }] },
    { role: 'tool', tool_call_id: 'l1', content: `Loaded: ${names.join(', ')}. Call them directly by name from now on.\n${describedToolsText(defs)}` }
  ]
}

describe('tools described in the chat', () => {
  let upstream: http.Server
  let port: number
  let bodies: Record<string, unknown>[]
  let probes: Record<string, unknown>[]
  let tokenized: string[]
  /** 'ok': the template prints the override; 'ignores': it prints the request's tools; 'fails': the answer is an error. */
  let template: 'ok' | 'ignores' | 'fails'
  let inst: LoadedInstance
  let instances: InstanceManager
  const SSE = (o: unknown): string => `data: ${JSON.stringify(o)}\n\n`
  const request = (over: Partial<ChatRequest> = {}): ChatRequest => ({
    requestId: 'r',
    modelId: 'm',
    messages: [{ role: 'user', content: 'hi' }],
    sampling: DEFAULT_SAMPLING,
    overflow: 'truncateMiddle',
    ...over
  })
  const dynamic = (active: string[], over: Partial<ToolRequest> = {}): ToolRequest => ({ mode: 'dynamic', active, budget: 6000, ...over })
  /** One request on a service of its own. */
  const run = (req: ChatRequest): Promise<void> => new ChatService(instances, () => undefined, getTools).start(req)
  const serviceWith = (events: StreamEvent[], recorder?: (id: string, r: RecordedRound) => void): ChatService => new ChatService(instances, (e) => events.push(e), getTools, recorder)
  const system = (body: Record<string, unknown>): string => String(((body.messages as WireMessage[])[0] as { content: string }).content)

  beforeEach(async () => {
    bodies = []
    probes = []
    tokenized = []
    template = 'ok'
    upstream = http.createServer((req, res) => {
      let text = ''
      req.on('data', (c) => (text += c))
      req.on('end', () => {
        const json = text ? JSON.parse(text) : {}
        if (req.url === '/props') {
          res.writeHead(200, { 'content-type': 'application/json' })
          res.end(JSON.stringify({ chat_template: '' }))
        } else if (req.url === '/tokenize') {
          tokenized.push(String(json.content))
          res.writeHead(200, { 'content-type': 'application/json' })
          res.end(JSON.stringify({ tokens: new Array(Math.ceil(String(json.content).length / 4)).fill(1) }))
        } else if (req.url === '/apply-template') {
          if (json.chat_template_kwargs) probes.push(json)
          if (template === 'fails' && json.chat_template_kwargs) {
            res.writeHead(500, { 'content-type': 'application/json' })
            res.end('{}')
            return
          }
          const tools = template === 'ok' && json.chat_template_kwargs?.tools ? json.chat_template_kwargs.tools : json.tools
          res.writeHead(200, { 'content-type': 'application/json' })
          res.end(JSON.stringify({ prompt: `${JSON.stringify(tools ?? [])}${(json.messages as { content: string }[]).map((m) => m.content).join('\n')}` }))
        } else {
          bodies.push(json)
          res.writeHead(200, { 'content-type': 'text/event-stream' })
          res.write(SSE({ choices: [{ delta: { content: 'ok' } }] }))
          res.write(SSE({ choices: [{ delta: {}, finish_reason: 'stop' }] }))
          res.end('data: [DONE]\n\n')
        }
      })
    })
    await new Promise<void>((r) => upstream.listen(0, '127.0.0.1', () => r()))
    port = (upstream.address() as { port: number }).port
    inst = { instanceId: 'i1', modelId: 'm', modelName: 'm', status: 'ready', port, contextLength: null, config: DEFAULT_LOAD_CONFIG, adapters: [] } as unknown as LoadedInstance
    instances = {
      list: () => [inst],
      get: () => inst,
      readyFor: () => inst,
      acquire: () => () => undefined,
      baseUrl: () => `http://127.0.0.1:${port}`,
      fetch: (_i: LoadedInstance, path: string, init?: RequestInit) => fetch(`http://127.0.0.1:${port}${path}`, init)
    } as unknown as InstanceManager
  })
  afterEach(async () => {
    upstream.closeAllConnections()
    await new Promise<void>((r) => upstream.close(() => r()))
  })

  it('keeps the prompt list and the note the same after a load, and still accepts calls to the loaded tool', async () => {
    const sampling = { ...DEFAULT_SAMPLING, thinking: 'on' as const }
    await run(request({ sampling, tools: dynamic([A]) }))
    // The model loads b: the result of the load describes it, and b is among the loaded tools.
    await run(request({ requestId: 'r2', sampling, messages: afterLoad(B), tools: dynamic([A, B]) }))
    const [one, two] = bodies
    // The first request has nothing to override.
    expect(one.chat_template_kwargs).toEqual({ enable_thinking: true })
    expect(namesOf(one.tools)).toEqual([...META_TOOL_DEFS.map((d) => d.function.name), A])
    // The second prints the same list and the same note; the parser list has b as well.
    expect(system(two)).toBe(system(one))
    expect(namesOf(two.tools)).toEqual([...META_TOOL_DEFS.map((d) => d.function.name), A, B])
    expect(two.chat_template_kwargs).toEqual({ enable_thinking: true, tools: one.tools })
    expect(system(one)).toContain(TOOLS_DESCRIBED_NOTE)
    expect(system(one)).toContain('Loaded tools: rea__a.')
  })

  it('probes the template with one tool in the request and another in the kwargs', async () => {
    await run(request({ messages: afterLoad(B), tools: dynamic([A, B]) }))
    expect(probes[0]).toMatchObject({ messages: [{ role: 'user', content: 'hi' }] })
    expect(namesOf(probes[0].tools)).toHaveLength(1)
    expect(namesOf((probes[0].chat_template_kwargs as { tools: unknown }).tools)).toHaveLength(1)
    expect(namesOf(probes[0].tools)[0]).not.toBe(namesOf((probes[0].chat_template_kwargs as { tools: unknown }).tools)[0])
  })

  it('sends no override and no probe when the prompt lists everything the server accepts', async () => {
    await run(request({ tools: dynamic([A, B]) }))
    expect(probes).toHaveLength(0)
    expect(bodies[0].chat_template_kwargs).toBeUndefined()
    // A described tool that is also loaded in the list is not described twice: it was listed first.
    await run(request({ requestId: 'r2', messages: afterLoad(B), tools: dynamic([A]) }))
    expect(namesOf(bodies[1].tools)).toContain(B)
  })

  it('keeps a tool that was unloaded after it was described in the request tools', async () => {
    await run(request({ messages: afterLoad(B, C), tools: dynamic([A]) }))
    const body = bodies[0]
    expect(namesOf(body.tools)).toEqual([...META_TOOL_DEFS.map((d) => d.function.name), A, B, C])
    expect(namesOf((body.chat_template_kwargs as { tools: unknown }).tools)).toEqual([...META_TOOL_DEFS.map((d) => d.function.name), A])
    expect(system(body)).toContain('Loaded tools: rea__a.')
  })

  it('lists everything at the start, as before, when the server prints the request tools anyway', async () => {
    template = 'ignores'
    const events: StreamEvent[] = []
    const service = serviceWith(events)
    await service.start(request({ messages: afterLoad(B), tools: dynamic([A, B]) }))
    await service.start(request({ requestId: 'r2', messages: afterLoad(B), tools: dynamic([A, B]) }))
    expect(bodies[0].chat_template_kwargs).toBeUndefined()
    expect(namesOf(bodies[0].tools)).toContain(B)
    expect(system(bodies[0])).toContain('Loaded tools: rea__a, rea__b.')
    // An answer that says no is remembered.
    expect(probes).toHaveLength(1)
  })

  it('does the same when the probe fails, and asks again on the next request', async () => {
    template = 'fails'
    const service = serviceWith([])
    await service.start(request({ messages: afterLoad(B), tools: dynamic([A, B]) }))
    await service.start(request({ requestId: 'r2', messages: afterLoad(B), tools: dynamic([A, B]) }))
    for (const body of bodies) {
      expect(body.chat_template_kwargs).toBeUndefined()
      expect(namesOf(body.tools)).toContain(B)
      expect(system(body)).toContain('Loaded tools: rea__a, rea__b.')
    }
    expect(probes).toHaveLength(2)
  })

  it('treats a model at OpenRouter as before: the loaded tools are the list, the note says nothing of descriptions, no override', async () => {
    ;(inst as { cloud?: unknown }).cloud = { provider: 'openrouter' }
    await run(request({ messages: afterLoad(B), tools: dynamic([A, B]) }))
    const body = bodies[0]
    expect(namesOf(body.tools)).toEqual([...META_TOOL_DEFS.map((d) => d.function.name), A, B])
    expect(body.chat_template_kwargs).toBeUndefined()
    expect(system(body)).toBe('Loaded tools: rea__a, rea__b.')
    expect(probes).toHaveLength(0)
  })

  it('counts only the prompt list: described tools are in the messages already', async () => {
    const service = serviceWith([])
    await service.countTokens('m', afterLoad(B), dynamic([A, B]))
    const toolsCounted = tokenized.filter((t) => t.includes(META_LOAD) && t.startsWith('[{'))
    expect(toolsCounted).toHaveLength(1)
    expect(toolsCounted[0]).toContain(A)
    expect(toolsCounted[0]).not.toContain(B)
  })

  describe('when the context is trimmed', () => {
    // A long first turn that loaded b, then a second turn that needs the room: the first turn goes.
    const long = (): WireMessage[] => {
      const turn = afterLoad(B)
      return [
        turn[0],
        turn[1],
        { ...turn[2], content: `${turn[2].content as string}\n${'filler '.repeat(700)}` },
        { role: 'assistant', content: 'Done.' },
        { role: 'user', content: 'second question' }
      ]
    }
    beforeEach(() => {
      inst = { ...inst, contextLength: 1000 } as LoadedInstance
    })

    it('puts a tool whose description was trimmed away back in the list at the start', async () => {
      const events: StreamEvent[] = []
      await serviceWith(events).start(request({ messages: long(), sampling: { ...DEFAULT_SAMPLING, maxTokens: 100 }, tools: dynamic([A, B]) }))
      const body = bodies[0]
      expect((body.messages as WireMessage[]).some((m) => m.role === 'tool')).toBe(false)
      expect(namesOf(body.tools)).toContain(B)
      // Listed at the start now, so nothing to override.
      expect(body.chat_template_kwargs).toBeUndefined()
      expect(system(body)).toContain('Loaded tools: rea__a, rea__b.')
      expect(events.find((e) => e.type === 'error')).toBeUndefined()
    })

    it('keeps the whole list within the tool budget, the last used tool first', async () => {
      await serviceWith([]).start(request({ messages: long(), sampling: { ...DEFAULT_SAMPLING, maxTokens: 100 }, tools: dynamic([A, B], { budget: 1 }) }))
      const body = bodies[0]
      expect((body.messages as WireMessage[]).some((m) => m.role === 'tool')).toBe(false)
      expect(namesOf(body.tools)).toContain(B)
      expect(namesOf(body.tools)).not.toContain(A)
      expect(system(body)).toContain('Loaded tools: rea__b.')
    })

    it('never loses a loaded tool, also when the longer list pushes out the next description', async () => {
      const two = (name: string, id: string): WireMessage[] => {
        const turn = afterLoad(name)
        return [
          { role: 'user', content: `question ${id}` },
          { ...turn[1], tool_calls: turn[1].tool_calls!.map((c) => ({ ...c, id })) },
          { ...turn[2], tool_call_id: id },
          { role: 'assistant', content: 'filler '.repeat(60) }
        ]
      }
      const messages = [...two(B, 'l1'), ...two(C, 'l2'), { role: 'user', content: 'last question' } as WireMessage]
      let trimmedBoth = 0
      const service = serviceWith([])
      for (let contextLength = 640; contextLength <= 680; contextLength += 10) {
        inst = { ...inst, contextLength } as LoadedInstance
        bodies = []
        await service.start(request({ messages, sampling: { ...DEFAULT_SAMPLING, maxTokens: 100 }, tools: dynamic([A, B, C]) }))
        if (!bodies.length) continue
        expect({ contextLength, tools: namesOf(bodies[0].tools).filter((n) => n.startsWith('rea__')) }).toEqual({ contextLength, tools: [A, B, C] })
        if (system(bodies[0]).includes('Loaded tools: rea__a, rea__b, rea__c.')) trimmedBoth++
      }
      expect(trimmedBoth).toBeGreaterThan(0)
    })

    it('records what the prompt lists, and every definition the model was offered', async () => {
      inst = { ...inst, contextLength: null } as LoadedInstance
      const rounds: RecordedRound[] = []
      await serviceWith([], (_id, r) => rounds.push(r)).start(request({ messages: afterLoad(B), tools: dynamic([A, B]), record: { conversationId: 'c1' } }))
      expect(namesOf(rounds[0].tools)).toEqual([...META_TOOL_DEFS.map((d) => d.function.name), A])
      expect(namesOf(rounds[0].offered)).toEqual([...META_TOOL_DEFS.map((d) => d.function.name), A, B])
    })
  })
})
