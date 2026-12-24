// The API server with a NInfer model: the llama.cpp endpoints NInfer does not have are answered by the app.
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { ApiRequestLog, LoadedInstance } from '@shared/types'
import type { InstanceManager } from '../src/main/engine/instances'
import { NinferApi } from '../src/main/remote/ninferApi'
import { ApiServer } from '../src/main/server/apiServer'
import { localEntry } from './helpers/cloudFakes'

const cleanups: (() => Promise<unknown> | void)[] = []
afterEach(async () => {
  for (const c of cleanups.splice(0).reverse()) await c()
})

const listen = (s: http.Server): Promise<number> => new Promise((r) => s.listen(0, '127.0.0.1', () => r((s.address() as AddressInfo).port)))

async function setup(): Promise<{ base: string; seen: string[]; log: ApiRequestLog[] }> {
  const seen: string[] = []
  // ninfer-serve: counts words, chats, and has none of llama.cpp's own endpoints.
  const ninfer = http.createServer((req, res) => {
    let text = ''
    req.on('data', (c: Buffer) => (text += c))
    req.on('end', () => {
      seen.push(req.url!)
      const answer = (status: number, body: object): void => void res.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(body))
      if (req.url === '/v1/messages/count_tokens') return answer(200, { input_tokens: 5 + String(JSON.parse(text).messages[0].content).split(' ').length })
      if (req.url === '/v1/chat/completions') return answer(200, { choices: [{ message: { content: 'hi' }, finish_reason: 'stop' }] })
      answer(404, { detail: 'Not Found' })
    })
  })
  const ninferPort = await listen(ninfer)
  cleanups.push(() => new Promise((r) => ninfer.close(r)))
  const model = localEntry('Qwen/qwen4.gguf', 'qwen4')
  const inst = {
    instanceId: 'n1', modelId: model.id, modelName: model.name, modelPath: model.path, config: DEFAULT_LOAD_CONFIG, status: 'ready', port: ninferPort,
    remoteEngine: 'ninfer', contextLength: 65536, hasVision: true, startedAt: 1
  } as unknown as LoadedInstance
  const api = new NinferApi()
  const instances = {
    list: () => [inst],
    readyFor: () => inst,
    ensure: async () => ({ instance: inst, started: false }),
    acquire: () => () => undefined,
    idleSince: () => 0,
    fetch: (i: LoadedInstance, path: string, init?: RequestInit) => api.fetch(i, `http://127.0.0.1:${i.port}`, path, init)
  } as unknown as InstanceManager
  const probe = http.createServer()
  const port = await listen(probe)
  await new Promise((r) => probe.close(r))
  const log: ApiRequestLog[] = []
  const server = new ApiServer({
    instances,
    getModels: () => [model],
    getSettings: () => ({ autoStart: false, port, bind: 'localhost', apiKey: '', cors: false, idleUnloadMinutes: 0, defaultModelId: '', unknownModelFallback: true }),
    getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
    setLoadDefaults: async () => undefined,
    onStatus: () => undefined,
    onRequest: (e: ApiRequestLog) => log.push(e)
  } as unknown as ConstructorParameters<typeof ApiServer>[0])
  await server.start()
  cleanups.push(() => server.stop())
  return { base: `http://127.0.0.1:${port}`, seen, log }
}
const post = (body: object): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

describe('a NInfer model behind the API server', () => {
  it('gives its context size and counts text, as with any other model', async () => {
    const { base, seen } = await setup()
    const props = await fetch(`${base}/props`)
    expect(props.status).toBe(200)
    expect(await props.json()).toMatchObject({ n_ctx: 65536, modalities: { vision: true }, engine: 'ninfer' })
    const count = await fetch(`${base}/tokenize`, post({ content: 'four words of text' }))
    expect(count.status).toBe(200)
    expect(((await count.json()) as { tokens: number[] }).tokens).toHaveLength(4)
    expect(seen).not.toContain('/props')
    expect(seen).not.toContain('/tokenize')
  })

  it('says plainly what NInfer does not have, and still passes chats on', async () => {
    const { base, seen, log } = await setup()
    const res = await fetch(`${base}/apply-template`, post({ messages: [] }))
    expect(res.status).toBe(404)
    expect(JSON.stringify(await res.json())).toMatch(/NInfer/)
    expect(log.at(-1)).toMatchObject({ status: 404 })
    expect((await fetch(`${base}/v1/chat/completions`, post({ messages: [{ role: 'user', content: 'hi' }] }))).status).toBe(200)
    expect(seen).toEqual(['/v1/chat/completions'])
  })
})
