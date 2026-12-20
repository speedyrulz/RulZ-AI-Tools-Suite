// Fast resume: chat requests and the API server say whose text a request carries before the model server gets it, and how long
// it was afterwards.
import http from 'node:http'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SAMPLING } from '@shared/defaults'
import type { ChatRequest, LoadedInstance, ModelEntry } from '@shared/types'
import { ChatService } from '../src/main/chat/service'
import type { InstanceManager } from '../src/main/engine/instances'
import { ApiServer } from '../src/main/server/apiServer'

const listen = async (s: http.Server): Promise<number> => {
  await new Promise<void>((r) => s.listen(0, '127.0.0.1', () => r()))
  return (s.address() as { port: number }).port
}

/** The order of what happens: "note <owner>", "sent <path>" and "ended <tokens>". */
let log: string[]
let upstream: http.Server
let port: number
let answer: (path: string, res: http.ServerResponse) => void
/** Runs between the note being asked for and it being on disk. */
let whileNoting: () => Promise<void>
let instances: InstanceManager

const SSE = (o: unknown): string => `data: ${JSON.stringify(o)}\n\n`

beforeEach(async () => {
  log = []
  whileNoting = async () => undefined
  upstream = http.createServer((req, res) => {
    req.resume()
    req.on('end', () => {
      log.push(`sent ${req.url}`)
      answer(req.url ?? '', res)
    })
  })
  port = await listen(upstream)
  const inst = { instanceId: 'i1', modelId: 'm', modelName: 'm', status: 'ready', port, contextLength: null, config: DEFAULT_LOAD_CONFIG, adapters: [] } as unknown as LoadedInstance
  instances = {
    list: () => [inst],
    get: () => inst,
    readyFor: () => inst,
    baseUrl: () => `http://127.0.0.1:${port}`,
    acquire: () => () => undefined,
    fetch: (_i: LoadedInstance, path: string, init?: RequestInit) => fetch(`http://127.0.0.1:${port}${path}`, init),
    trackPrompt: async (id: string, owner: string) => {
      await whileNoting()
      log.push(`note ${id} ${owner}`)
      return (tokens?: number) => void log.push(`ended ${tokens}`)
    }
  } as unknown as InstanceManager
})
afterEach(async () => {
  upstream.closeAllConnections()
  await new Promise<void>((r) => upstream.close(() => r()))
})

describe('a chat request', () => {
  const request = (over: Partial<ChatRequest> = {}): ChatRequest => ({ requestId: 'r', modelId: 'm', messages: [{ role: 'user', content: 'hi' }], sampling: DEFAULT_SAMPLING, overflow: 'stop', ...over })
  const stream = (timings: object | null, finish = true) => (_p: string, res: http.ServerResponse) => {
    res.writeHead(200, { 'content-type': 'text/event-stream' })
    res.write(SSE({ choices: [{ delta: { content: 'Hello' } }] }))
    if (finish) res.write(SSE({ choices: [{ delta: {}, finish_reason: 'stop' }], ...(timings ? { timings } : {}) }))
    res.end(finish ? 'data: [DONE]\n\n' : undefined)
  }

  it('notes its owner first and gives prompt, cached part included, plus reply afterwards', async () => {
    answer = stream({ prompt_n: 500, cache_n: 8000, predicted_n: 20 })
    await new ChatService(instances, () => undefined).start(request({ resumeKey: 'chat:c1' }))
    expect(log).toEqual(['note i1 chat:c1', 'sent /v1/chat/completions', 'ended 8520'])
  })

  it('without a key, or with a strange one, the owner is "other"', async () => {
    answer = stream({ prompt_n: 1, predicted_n: 1 })
    const chat = new ChatService(instances, () => undefined)
    await chat.start(request())
    await chat.start(request({ resumeKey: 'else' }))
    expect(log.filter((l) => l.startsWith('note'))).toEqual(['note i1 other', 'note i1 other'])
  })

  it('an answer without sizes, a cut-off one and a failed one have an unknown size', async () => {
    const chat = new ChatService(instances, () => undefined)
    answer = stream(null)
    await chat.start(request())
    answer = stream(null, false)
    await chat.start(request())
    answer = (_p, res) => void res.writeHead(500).end('{"error":{"message":"no"}}')
    await chat.start(request())
    expect(log.filter((l) => l.startsWith('ended'))).toEqual(['ended undefined', 'ended undefined', 'ended undefined'])
  })

  it('a request stopped while its owner is written is never sent', async () => {
    answer = stream(null)
    const chat = new ChatService(instances, () => undefined)
    whileNoting = async () => void chat.abort('r')
    await chat.start(request({ resumeKey: 'chat:c1' }))
    expect(log).toEqual(['note i1 chat:c1', 'ended undefined'])
  })
})

describe('a request through the API server', () => {
  let server: ApiServer
  let url: string
  beforeEach(async () => {
    const probe = http.createServer()
    const apiPort = await listen(probe)
    await new Promise<void>((r) => probe.close(() => r()))
    const model = { id: 'm', name: 'm', folder: '', path: 'C:\\m.gguf', files: [], sizeBytes: 1, info: null, modifiedAt: 0 } as ModelEntry
    server = new ApiServer({
      instances,
      getModels: () => [model],
      getSettings: () => ({ autoStart: false, port: apiPort, bind: 'localhost', apiKey: '', cors: false, idleUnloadMinutes: 0, defaultModelId: '', unknownModelFallback: false }),
      getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
      setLoadDefaults: async () => undefined,
      estimate: () => null,
      gpus: () => [],
      onStatus: () => undefined,
      onRequest: () => undefined
    })
    await server.start()
    url = `http://127.0.0.1:${apiPort}`
  })
  afterEach(async () => {
    await server.stop()
  })
  const post = (path: string, signal?: AbortSignal): Promise<Response> => fetch(`${url}${path}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ model: 'm', messages: [] }), signal })
  const json = (o: unknown) => (_p: string, res: http.ServerResponse) => void res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify(o))

  it('is noted as another app\'s before it is sent, with its size afterwards', async () => {
    answer = json({ usage: { prompt_tokens: 9000, completion_tokens: 10 } })
    await (await post('/v1/chat/completions')).text()
    await vi.waitFor(() => expect(log).toEqual(['note i1 api', 'sent /v1/chat/completions', 'ended 9010']))
  })

  it('the Messages API leaves the cached part out of its count, so its size is unknown', async () => {
    answer = json({ usage: { input_tokens: 12, cache_read_input_tokens: 9000, output_tokens: 3 } })
    await (await post('/v1/messages')).text()
    await vi.waitFor(() => expect(log).toEqual(['note i1 api', 'sent /v1/messages', 'ended undefined']))
  })

  it('counting tokens and applying a template leave nothing in the cache and are not noted', async () => {
    answer = json({})
    for (const p of ['/tokenize', '/apply-template', '/v1/messages/count_tokens']) await (await post(p)).text()
    expect(log).toEqual(['sent /tokenize', 'sent /apply-template', 'sent /v1/messages/count_tokens'])
  })

  it('is not sent when the client has left while the owner was written', async () => {
    answer = json({})
    const ctrl = new AbortController()
    whileNoting = async () => {
      ctrl.abort()
      await new Promise((r) => setTimeout(r, 300))
    }
    await expect(post('/v1/chat/completions', ctrl.signal)).rejects.toThrow()
    await vi.waitFor(() => expect(log).toEqual(['note i1 api', 'ended undefined']))
  })
})
