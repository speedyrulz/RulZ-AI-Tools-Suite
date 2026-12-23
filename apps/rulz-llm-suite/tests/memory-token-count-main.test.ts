/// <reference lib="dom" />
// The main side of the token count of a chat with photos: the window blanks the image data before it sends the chat
// (withoutImageData), and the count and every request made for it are the same as with the real data URLs. The real
// ChatService, InstanceManager.fetch, NInfer layer and OpenRouter gateway, against a fake server; no model.
declare global {
  interface Window {
    rulz: import('@shared/ipc').RulzApi
  }
}

import http from 'node:http'
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import { describedToolsText, META_LOAD, META_TOOL_DEFS, TOOLS_DESCRIBED_NOTE, toolDefinition } from '@shared/tools'
import type { ChatMessage, LoadedInstance, McpToolInfo, ToolRequest, WireMessage } from '@shared/types'
import { buildWire } from '@shared/wire'
import { IMAGE_TOKENS } from '../src/main/chat/context'
import { ChatService, type ToolSet } from '../src/main/chat/service'
import { CloudGatewayCore, type GatewayDeps } from '../src/main/cloud/gateway'
import { InstanceManager } from '../src/main/engine/instances'
import { NinferApi } from '../src/main/remote/ninferApi'
import { cloudDef, cloudInstance } from './helpers/cloudFakes'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }) }))
// The chat store, where withoutImageData lives, looks at the window as it loads.
vi.stubGlobal('window', { matchMedia: () => ({ matches: false, addEventListener: () => undefined }), rulz: { invoke: async () => null, on: () => () => undefined } })

const tool = (name: string): McpToolInfo => ({ qualifiedName: `rea__${name}`, server: 'rea', name, description: `${name} does a thing`, inputSchema: { type: 'object', properties: {} } })
const TOOLS = ['a', 'b'].map(tool)
const getTools = (req: ToolRequest): ToolSet => {
  if (req.mode === 'all') return { defs: TOOLS.map(toolDefinition) }
  const active = TOOLS.filter((t) => req.active.includes(t.qualifiedName))
  return {
    defs: [...META_TOOL_DEFS, ...active.map(toolDefinition)],
    note: `Loaded tools: ${active.map((t) => t.qualifiedName).sort().join(', ') || 'none'}.${req.describing ? `\n${TOOLS_DESCRIBED_NOTE}` : ''}`
  }
}
const TOOL_REQUESTS: [string, ToolRequest | null][] = [
  ['no tools', null],
  ['all tools', { mode: 'all', active: [], budget: 6000 }],
  ['dynamic tools', { mode: 'dynamic', active: TOOLS.map((t) => t.qualifiedName), budget: 6000 }]
]

const url = (type: string, fill: string): string => `data:image/${type};base64,${fill.repeat(20_000)}`
const image = (id: string, dataUrl: string): NonNullable<ChatMessage['attachments']>[number] => ({ id, kind: 'image', name: `${id}.png`, mime: 'image/png', sizeBytes: dataUrl.length, dataUrl })
/** Text with two photos, a photo on its own, and a round of tool calls whose result describes a tool. */
const HISTORY: ChatMessage[] = [
  { id: 'm1', role: 'user', content: 'What is in these photos?', createdAt: 1, attachments: [image('p1', url('png', 'A')), image('p2', url('jpeg', 'B'))] },
  { id: 'm2', role: 'assistant', content: 'Two cats.', createdAt: 2 },
  { id: 'm3', role: 'user', content: '', createdAt: 3, attachments: [image('p3', url('webp', 'C'))] },
  {
    id: 'm4',
    role: 'assistant',
    content: '',
    createdAt: 4,
    toolCalls: [
      { id: 'l1', name: META_LOAD, arguments: '{"names":["rea__a"]}', status: 'done', result: `Loaded: rea__a.\n${describedToolsText([toolDefinition(TOOLS[0])])}` },
      { id: 'c1', name: 'rea__a', arguments: '{}', status: 'done', result: 'a did its thing' }
    ]
  },
  { id: 'm5', role: 'assistant', content: 'Done.', createdAt: 5 },
  { id: 'm6', role: 'user', content: 'and now?', createdAt: 6 }
]

let withoutImageData: typeof import('../src/renderer/src/stores/chat').withoutImageData
let server: http.Server
let port: number
/** What reached the fake server, in order. */
let received: { url: string; body: string }[] = []

beforeAll(async () => {
  ;({ withoutImageData } = await import('../src/renderer/src/stores/chat'))
  server = http.createServer((req, res) => {
    let body = ''
    req.on('data', (c) => (body += c))
    req.on('end', () => {
      received.push({ url: req.url ?? '', body })
      const json = JSON.parse(body || '{}')
      const reply = (v: unknown): void => {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify(v))
      }
      // The fake counts by length, so a text that differs gives a count that differs.
      if (req.url === '/tokenize') reply({ tokens: new Array(Math.ceil(String(json.content).length / 4)).fill(1) })
      else if (req.url === '/v1/messages/count_tokens') reply({ input_tokens: Math.ceil(body.length / 4) })
      else if (req.url === '/apply-template') {
        const messages = (json.messages as { role: string; content: string }[]).map((m) => `${m.role}: ${m.content}`).join('\n')
        reply({ prompt: `${JSON.stringify(json.chat_template_kwargs?.tools ?? json.tools ?? [])}\n${messages}` })
      } else reply({})
    })
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  port = (server.address() as { port: number }).port
})
afterAll(() => {
  server.closeAllConnections()
  server.close()
})

const onPort = (over: Partial<LoadedInstance> = {}): LoadedInstance =>
  ({ instanceId: 'i', modelId: 'm', modelName: 'M', port, status: 'ready', contextLength: 32_768, hasVision: true, adapters: [], ...over }) as LoadedInstance
const cloudFetch = vi.fn(async (): Promise<Response> => {
  throw new Error('a count must not go to OpenRouter')
})
const ENGINES: [string, () => LoadedInstance][] = [
  ['llama-server', () => onPort()],
  ['NInfer', () => onPort({ remoteEngine: 'ninfer' })],
  ['OpenRouter', () => cloudInstance('x/one', { hasVision: true })]
]

/** One count on a service of its own, so nothing is remembered from another; with every request made for it. */
async function count(instance: LoadedInstance, messages: WireMessage[], tools: ToolRequest | null): Promise<{ n: number | null; sent: unknown[]; received: typeof received }> {
  const sent: unknown[] = []
  received = []
  const gateway = new CloudGatewayCore({ model: () => cloudDef('x/one'), fetch: cloudFetch } as unknown as GatewayDeps)
  // The real routing: a port, the NInfer layer or the OpenRouter gateway, by the kind of instance.
  const manager = {
    ninfer: new NinferApi(),
    deps: { cloud: gateway },
    readyFor: () => instance,
    baseUrl: () => `http://127.0.0.1:${port}`,
    fetch(i: LoadedInstance, path: string, init?: RequestInit): Promise<Response> {
      sent.push({ path, method: init?.method, headers: init?.headers, body: init?.body })
      return InstanceManager.prototype.fetch.call(this, i, path, init)
    }
  }
  const service = new ChatService(manager as unknown as InstanceManager, () => undefined, getTools)
  const n = await service.countTokens(instance.modelId, messages, tools)
  return { n, sent, received }
}

describe('a token count with blanked image data', () => {
  const wire = (): WireMessage[] => buildWire(HISTORY, 'You are helpful.', true, null)

  for (const [engine, instance] of ENGINES) {
    for (const [name, tools] of TOOL_REQUESTS) {
      it(`${engine}, ${name}: the same number and the same requests`, async () => {
        const real = wire()
        const blanked = withoutImageData(real)
        expect(JSON.stringify(real).match(/data:image/g)).toHaveLength(3)
        expect(JSON.stringify(blanked)).not.toContain('data:image')

        const a = await count(instance(), real, tools)
        const b = await count(instance(), blanked, tools)
        expect(typeof a.n).toBe('number')
        expect(a.n).toBeGreaterThan(3 * IMAGE_TOKENS)
        expect(b.n).toBe(a.n)
        expect(a.sent.length).toBeGreaterThan(0)
        expect(b.sent).toEqual(a.sent)
        // NInfer's counter sends two requests together, so they arrive in either order.
        const sorted = (list: typeof a.received): string[] => list.map((r) => `${r.url} ${r.body}`).sort()
        expect(sorted(b.received)).toEqual(sorted(a.received))
        expect(JSON.stringify([a.sent, a.received])).not.toContain('data:image')
      })
    }
  }

  it('would give another number if the image parts themselves were left out', async () => {
    const noImages = wire().map((m) => (typeof m.content === 'string' ? m : { ...m, content: m.content.filter((p) => p.type === 'text') }))
    const all = await count(onPort(), wire(), null)
    const none = await count(onPort(), noImages, null)
    expect(all.n! - none.n!).toBeGreaterThanOrEqual(3 * IMAGE_TOKENS)
  })

  it('asks OpenRouter itself for nothing', () => {
    expect(cloudFetch).not.toHaveBeenCalled()
  })
})
