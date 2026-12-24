// The API server routes that change load settings, unload models or show RE sessions: open to other apps, on this
// computer or the network, and closed to web pages. Also what a client gets when reading the RE overview fails.
import http from 'node:http'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { ApiRequestLog, LoadedInstance, ModelEntry } from '@shared/types'
import type { InstanceManager } from '../src/main/engine/instances'
import { ApiServer } from '../src/main/server/apiServer'

const freePort = async (): Promise<number> => {
  const s = http.createServer()
  await new Promise<void>((r) => s.listen(0, '127.0.0.1', () => r()))
  const port = (s.address() as { port: number }).port
  await new Promise<void>((r) => s.close(() => r()))
  return port
}

const MODEL = { id: 'A/a.gguf', name: 'model-a', folder: 'A', path: 'C:\\LLM\\A\\a.gguf', files: [], sizeBytes: 1, info: null, modifiedAt: 0 } as unknown as ModelEntry

let stop: (() => Promise<unknown>) | null = null
afterEach(async () => {
  await stop?.()
  stop = null
})

async function make(o: { apiKey?: string; overview?: () => Promise<unknown> } = {}) {
  const port = await freePort()
  const done: string[] = []
  const log: ApiRequestLog[] = []
  const inst = { instanceId: 'i1', modelId: MODEL.id, status: 'ready', port: 1, config: DEFAULT_LOAD_CONFIG, moeCache: { state: 'active', configuredMiB: 8, reclaimedMiB: 0 } } as unknown as LoadedInstance
  const instances = {
    list: () => [inst],
    get: () => inst,
    readyFor: () => inst,
    unload: async () => void done.push('unload'),
    setMoeCache: async () => {
      done.push('moe-cache')
      return { ok: true, moeCache: inst.moeCache }
    }
  } as unknown as InstanceManager
  const server = new ApiServer({
    instances,
    getModels: () => [MODEL],
    getSettings: () => ({ autoStart: false, port, bind: 'localhost', apiKey: o.apiKey ?? '', cors: true, idleUnloadMinutes: 0, defaultModelId: '', unknownModelFallback: true }),
    getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
    setLoadDefaults: async () => void done.push('load-config'),
    estimate: () => null,
    gpus: () => [],
    onStatus: () => undefined,
    onRequest: (e) => log.push(e),
    re: {
      enabled: () => true,
      overview: o.overview ?? (async () => ({ sessions: [{ title: 'secret' }] })),
      session: async () => ({ title: 'secret' }),
      update: async () => {
        done.push('session')
        return { title: 'secret' }
      }
    } as never
  })
  await server.start()
  stop = () => server.stop()
  // Not fetch: it drops a Host header it is given.
  const call = (method: string, path: string, headers: Record<string, string> = {}, body = '{}'): Promise<{ status: number; text: string }> =>
    new Promise((resolve, reject) => {
      const req = http.request({ host: '127.0.0.1', port, path, method, headers, timeout: 3000 }, (res) => {
        let text = ''
        res.on('data', (c) => (text += c))
        res.on('end', () => resolve({ status: res.statusCode ?? 0, text }))
        res.on('error', reject)
      })
      req.on('timeout', () => req.destroy(new Error('no answer')))
      req.on('error', reject)
      req.end(method === 'POST' ? body : undefined)
    })
  return { call, done, log }
}

const POSTS: [path: string, body: string, does: string][] = [
  ['/v1/models/model-a/load-config', '{"config":{"contextLength":512},"reload":false}', 'load-config'],
  ['/v1/models/model-a/unload', '{}', 'unload'],
  ['/v1/moe-cache', '{"action":"release"}', 'moe-cache'],
  ['/v1/re/sessions/task-1', '{"title":"x"}', 'session']
]
const GETS = ['/v1/re/overview', '/v1/re/sessions/task-1']

describe('web pages', () => {
  it('cannot change load settings, unload, release the GPU cache or read RE sessions', async () => {
    const t = await make()
    // text/plain needs no preflight, so a browser sends such a POST whatever the CORS setting is.
    for (const origin of ['https://evil.example', 'null', '']) {
      for (const [path, body] of POSTS) {
        const r = await t.call('POST', path, { Origin: origin, 'Content-Type': 'text/plain' }, body)
        expect(r.status, `${path} from "${origin}"`).toBe(403)
        expect(JSON.parse(r.text).error).toMatchObject({ type: 'permission_error', message: expect.stringContaining('from a web page') })
      }
      for (const path of GETS) expect((await t.call('GET', path, { Origin: origin })).status, `${path} from "${origin}"`).toBe(403)
    }
    expect(t.done).toEqual([])
  })

  it('cannot read RE sessions by pointing their own name at this computer', async () => {
    const t = await make()
    for (const path of GETS) {
      const r = await t.call('GET', path, { Host: 'evil.example.com:1234' })
      expect(r.status, path).toBe(403)
      expect(r.text).not.toContain('secret')
    }
  })

  it('can still list the models', async () => {
    const t = await make()
    expect((await t.call('GET', '/v1/models', { Origin: 'https://ui.example' })).status).toBe(200)
  })
})

describe('other apps', () => {
  const all = async (t: Awaited<ReturnType<typeof make>>, headers: Record<string, string>): Promise<void> => {
    t.done.length = 0
    for (const [path, body, does] of POSTS) {
      expect((await t.call('POST', path, headers, body)).status, `${path} ${headers.Host}`).toBe(200)
      expect(t.done).toContain(does)
    }
    for (const path of GETS) expect((await t.call('GET', path, headers)).status, `${path} ${headers.Host}`).toBe(200)
  }

  it('work as before without a key, by address and by the names of a home network', async () => {
    const t = await make()
    for (const Host of ['127.0.0.1:1234', 'localhost:1234', '[::1]:1234', '192.168.1.9:1234', 'my-pc:1234', 'my-pc.local:1234', 'my-pc.tail1234.ts.net:1234']) await all(t, { Host })
  })

  it('work as before with the key under any host name', async () => {
    const t = await make({ apiKey: 'k' })
    await all(t, { Host: 'pc.corp.example.com:1234', Authorization: 'Bearer k' })
  })

  it('work as before without a key under any host name where a page would have sent an Origin', async () => {
    const t = await make()
    for (const [path, body, does] of POSTS) {
      expect((await t.call('POST', path, { Host: 'pc.corp.example.com:1234' }, body)).status, path).toBe(200)
      expect(t.done).toContain(does)
    }
  })
})

describe('GET /v1/re/overview', () => {
  it('answers with the error when the overview cannot be read', async () => {
    const t = await make({ overview: async () => Promise.reject(new Error('EACCES: chats folder')) })
    const r = await t.call('GET', '/v1/re/overview')
    expect(r.status).toBe(500)
    expect(JSON.parse(r.text).error.message).toContain('EACCES: chats folder')
    expect(t.log.at(-1)).toMatchObject({ phase: 'done', status: 500 })
  })
})
