// The API server: idle unload, reloads and load settings that overlap, and what a computer on the network may ask for.
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import os from 'node:os'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { ApiServerSettings, LoadConfig, LoadedInstance, ModelEntry } from '@shared/types'
import type { InstanceManager } from '../src/main/engine/instances'
import { ApiServer, type ApiServerDeps } from '../src/main/server/apiServer'

const M = { id: 'A/a.gguf', name: 'model-a', folder: '', path: 'C:\\LLM\\A\\a.gguf', files: [], sizeBytes: 1, info: { contextLength: 131072 }, modifiedAt: 0 } as unknown as ModelEntry
const inst = (id: string, status: LoadedInstance['status'], port = 1): LoadedInstance =>
  ({ instanceId: id, modelId: M.id, modelName: M.name, status, config: DEFAULT_LOAD_CONFIG, port, hasVision: false, adapters: [] }) as unknown as LoadedInstance
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms))

const stops: (() => unknown)[] = []
afterEach(async () => {
  vi.restoreAllMocks()
  for (const stop of stops.splice(0)) await stop()
})

const make = async (instances: object, extra: Partial<ApiServerDeps> = {}, settings: Partial<ApiServerSettings> = {}) => {
  const server = new ApiServer({
    instances: instances as InstanceManager,
    getModels: () => [M],
    getSettings: () => ({ autoStart: false, port: 0, bind: 'localhost', apiKey: '', cors: false, idleUnloadMinutes: 1, defaultModelId: '', unknownModelFallback: false, ...settings }),
    getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
    setLoadDefaults: async () => undefined,
    estimate: () => null,
    gpus: () => [],
    onStatus: () => undefined,
    onRequest: () => undefined,
    ...extra
  } as ApiServerDeps)
  await server.start()
  stops.push(() => server.stop())
  const internals = server as unknown as { jit: Map<string, number>; leases: Map<string, number>; server: http.Server; unloadIdle(): Promise<void> }
  /** Requests from now on seem to come from another computer on the network. */
  const fromNetwork = (): void =>
    void internals.server.prependListener('request', (req: http.IncomingMessage) => Object.defineProperty(req.socket, 'remoteAddress', { value: '192.168.1.50', configurable: true }))
  return { server, internals, base: `http://127.0.0.1:${(internals.server.address() as AddressInfo).port}`, fromNetwork }
}
const post = (url: string, body: object, headers: Record<string, string> = {}) => fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(body) })

describe('idle unload', () => {
  const idle = (unloaded: string[]) => {
    const i1 = inst('i1', 'ready')
    return {
      list: () => [i1],
      get: () => i1,
      readyFor: () => i1,
      // Nobody uses it, and it was last used long ago.
      idleSince: () => Date.now() - 10 * 60_000,
      acquire: () => () => undefined,
      unload: async (id: string) => void unloaded.push(id)
    }
  }

  it('leaves a model alone while a request for it still reads its document', async () => {
    const unloaded: string[] = []
    let readDone!: () => void
    const reading = new Promise<void>((r) => (readDone = r))
    let started!: () => void
    const readingNow = new Promise<void>((r) => (started = r))
    const reader = {
      run: async () => {
        started()
        await reading
        return { pages: [{ page: 1, text: 'hello' }], pageCount: 1, text: 'hello' }
      }
    }
    const { internals, base } = await make(idle(unloaded), { documentReader: reader as never })
    internals.jit.set('i1', Date.now())
    const pdf = Buffer.from('%PDF-1.4\n%%EOF').toString('base64')
    const answer = post(`${base}/v1/chat/completions`, {
      model: 'model-a',
      messages: [{ role: 'user', content: [{ type: 'file', file: { filename: 'a.pdf', file_data: `data:application/pdf;base64,${pdf}` } }, { type: 'text', text: 'hi' }] }]
    }).catch(() => null)
    await readingNow
    await internals.unloadIdle()
    expect(unloaded).toEqual([])
    readDone()
    await answer
    await internals.unloadIdle()
    expect(unloaded).toEqual(['i1'])
  })

  it('asks again when the unload gets its turn', async () => {
    const unloaded: string[] = []
    let arrive = (): void => undefined
    const { internals } = await make(idle(unloaded), {
      loadGate: {
        busy: () => null,
        guard: async (run) => {
          arrive()
          return run()
        }
      }
    })
    internals.jit.set('i1', Date.now())
    arrive = () => void internals.leases.set(M.id, Date.now() + 60_000)
    await internals.unloadIdle()
    expect(unloaded).toEqual([])
    expect([...internals.jit.keys()]).toEqual(['i1'])
  })
})

describe('two changes of the load settings in a row', () => {
  /** As InstanceManager.load does: the new load takes the place of the one still loading, which then fails. */
  const replacing = () => {
    let n = 1
    let cur = inst('i1', 'ready')
    let drop: ((e: Error) => void) | null = null
    const finish: (() => void)[] = []
    return {
      finish,
      instances: {
        list: () => [cur],
        get: () => cur,
        readyFor: () => (cur.status === 'ready' ? cur : undefined),
        idleSince: () => null,
        load: () => {
          drop?.(new Error('The model was unloaded while loading.'))
          const mine = (cur = inst(`i${++n}`, 'loading'))
          return new Promise<LoadedInstance>((resolve, reject) => {
            drop = reject
            finish.push(() => {
              mine.status = 'ready'
              resolve(mine)
            })
          })
        }
      }
    }
  }
  const change = async (base: string, contextLength: number) => expect((await post(`${base}/v1/models/model-a/load-config`, { config: { contextLength } })).status).toBe(200)

  it('keep a model the server loaded unloadable when idle', async () => {
    const { instances, finish } = replacing()
    const { server, internals, base } = await make(instances)
    internals.jit.set('i1', Date.now())
    await change(base, 8192)
    await change(base, 16384)
    finish.at(-1)!()
    await wait(20)
    expect(server.getStatus().jitInstances.map((j) => j.instanceId)).toEqual(['i3'])
  })

  it("keep a user's model the user's", async () => {
    const { instances, finish } = replacing()
    const { server, base } = await make(instances)
    await change(base, 8192)
    await change(base, 16384)
    finish.at(-1)!()
    await wait(20)
    expect(server.getStatus().jitInstances).toEqual([])
  })

  it('leave the model to a user who claims it while it reloads', async () => {
    const { instances, finish } = replacing()
    const { server, internals, base } = await make(instances)
    internals.jit.set('i1', Date.now())
    await change(base, 8192)
    server.forget('i2')
    finish.at(-1)!()
    await wait(20)
    expect(server.getStatus().jitInstances).toEqual([])
  })
})

it('two load settings saved at the same time both stay', async () => {
  let saved: LoadConfig = DEFAULT_LOAD_CONFIG
  const { base } = await make(
    { list: () => [], get: () => undefined, readyFor: () => undefined, idleSince: () => null },
    {
      getLoadDefaults: () => ({ config: saved, custom: true }),
      // As SettingsStore does: memory changes once the file is written.
      setLoadDefaults: async (_id, config) => {
        await wait(20)
        saved = config
      }
    }
  )
  const save = (config: object) => post(`${base}/v1/models/model-a/load-config`, { config }).then((r) => r.status)
  expect(await Promise.all([save({ contextLength: 16384 }), save({ gpuLayers: 7 })])).toEqual([200, 200])
  expect(saved).toMatchObject({ contextLength: 16384, gpuLayers: 7 })
})

describe('a server on the network without an API key', () => {
  const run = async (settings: Partial<ApiServerSettings> = {}) => {
    const calls: string[] = []
    const re = {
      enabled: () => false,
      session: async () => null,
      setKit: async () => void calls.push('kit'),
      preparePractice: async () => void calls.push('prepare'),
      gradePractice: async () => void calls.push('grade')
    }
    const { base, fromNetwork } = await make({ list: () => [], readyFor: () => undefined }, { re: re as never }, { bind: 'lan', ...settings })
    const status = async (headers = {}) => [
      (await post(`${base}/v1/re/practice/xor-1/prepare`, {}, headers)).status,
      (await post(`${base}/v1/re/practice/xor-1/grade`, { target: 't', text: 'x' }, headers)).status,
      (await post(`${base}/v1/re/sessions/task-1`, {}, headers)).status,
      (await post(`${base}/v1/re/kit`, { kitDir: process.cwd() }, headers)).status
    ]
    return { calls, status, base, fromNetwork }
  }

  it('refuses reverse-engineering changes from another computer', async () => {
    const { calls, status, base, fromNetwork } = await run()
    fromNetwork()
    expect(await status()).toEqual([403, 403, 403, 403])
    expect(calls).toEqual([])
    expect(await (await post(`${base}/v1/re/kit`, {})).json()).toMatchObject({ error: { type: 'permission_error', message: expect.stringContaining('API key') } })
  })

  it('takes them from a program on this PC, and from another computer with the key', async () => {
    const here = await run()
    await here.status()
    expect(here.calls.slice(0, 2)).toEqual(['prepare', 'grade'])
    const keyed = await run({ apiKey: 'k' })
    keyed.fromNetwork()
    await keyed.status({ Authorization: 'Bearer k' })
    expect(keyed.calls.slice(0, 2)).toEqual(['prepare', 'grade'])
  })
})

describe('a picture named by a web address', () => {
  const run = async () => {
    let reached = 0
    const model = http.createServer((req, res) => {
      req.resume()
      reached++
      res.writeHead(200, { 'Content-Type': 'application/json' }).end('{}')
    })
    await new Promise<void>((r) => model.listen(0, '127.0.0.1', () => r()))
    stops.push(() => {
      model.closeAllConnections()
      model.close()
    })
    const i1 = inst('i1', 'ready', (model.address() as AddressInfo).port)
    const { base, fromNetwork } = await make({ list: () => [i1], get: () => i1, readyFor: () => i1, idleSince: () => null, acquire: () => () => undefined }, {}, { bind: 'lan' })
    const ask = async (content: object[], headers: Record<string, string> = {}, path = '/v1/chat/completions') => (await post(`${base}${path}`, { model: 'model-a', messages: [{ role: 'user', content }] }, headers)).status
    return { ask, base, fromNetwork, reached: () => reached }
  }
  const image = (url: string) => [{ type: 'image_url', image_url: { url } }]
  const LOCAL = ['http://127.0.0.1:8080/a.png', 'http://localhost/a.png', 'http://192.168.1.1/a.png', 'http://[::1]/a.png', 'http://2130706433/a.png', 'http://8.8.8.8#@127.0.0.1/a.png']

  it('on this PC or the local network is refused to another computer', async () => {
    const { ask, base, fromNetwork, reached } = await run()
    fromNetwork()
    for (const url of LOCAL) expect(await ask(image(url)), url).toBe(403)
    expect(await ask([{ type: 'image', source: { type: 'url', url: LOCAL[0] } }], {}, '/v1/messages')).toBe(403)
    expect((await post(`${base}/v1/responses`, { model: 'model-a', input: [{ role: 'user', content: [{ type: 'input_image', image_url: LOCAL[0] }] }] })).status).toBe(403)
    expect(reached()).toBe(0)
    // A public address and a picture sent along work as before, and so does text that only mentions an address.
    expect(await ask(image('https://8.8.8.8/a.png'))).toBe(200)
    expect(await ask(image('data:image/png;base64,AAAA'))).toBe(200)
    expect(await ask([{ type: 'text', text: LOCAL[0] }])).toBe(200)
  })

  it('at an address of this PC that looks public, or beside it in the same IPv6 network, is refused too', async () => {
    const { ask, fromNetwork } = await run()
    fromNetwork()
    vi.spyOn(os, 'networkInterfaces').mockReturnValue({
      lo: [{ address: '127.0.0.1', family: 'IPv4' }, { address: '::1', family: 'IPv6' }],
      wan: [{ address: 'fe80::1', family: 'IPv6' }, { address: '8.8.4.4', family: 'IPv4' }, { address: '2600:1700:1:2::10', family: 'IPv6' }]
    } as never)
    for (const host of ['8.8.4.4', '[2600:1700:1:2::10]', '[2600:1700:1:2:aaaa::1]']) expect(await ask(image(`http://${host}/a.png`)), host).toBe(403)
    for (const host of ['8.8.8.8', '[2600:1700:1:3::1]']) expect(await ask(image(`http://${host}/a.png`)), host).toBe(200)
  })

  it('on this PC is refused to a web page and opened for a program here', async () => {
    const { ask } = await run()
    expect(await ask(image(LOCAL[0]), { Origin: 'https://page.example' })).toBe(403)
    expect(await ask(image(LOCAL[0]))).toBe(200)
  })
})
