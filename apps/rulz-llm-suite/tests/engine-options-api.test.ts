// GET and POST /v1/moe-cache: the GPU cache of loaded models, for other apps. Same key and gate rules as POST /v1/models/{id}/unload.
import http from 'node:http'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { LoadedInstance, ModelEntry, MoeCacheInfo, MoeCacheResult } from '@shared/types'
import type { InstanceManager } from '../src/main/engine/instances'
import { GateIpc } from '../src/main/gateIpc'
import { ModelGate } from '../src/main/modelGate'
import { ApiServer } from '../src/main/server/apiServer'

const freePort = async (): Promise<number> => {
  const s = http.createServer()
  await new Promise<void>((r) => s.listen(0, '127.0.0.1', () => r()))
  const port = (s.address() as { port: number }).port
  await new Promise<void>((r) => s.close(() => r()))
  return port
}

const model = (id: string, name: string, extra: Partial<ModelEntry> = {}): ModelEntry =>
  ({ id, name, folder: '', path: `C:\\LLM\\${id}`, files: [], sizeBytes: 1, info: null, modifiedAt: 0, ...extra }) as ModelEntry
const A = model('A/a.gguf', 'model-a')
const B = model('B/b.gguf', 'model-b')
const PLAIN = model('P/p.gguf', 'model-plain')
const RENTED = model('remote:1/r.gguf', 'model-rented', { remote: true })
const CLOUD = model('openrouter/some/slug', 'model-cloud', { cloud: { info: { created: 0, contextLength: 1, free: true }, contextLimit: 1 } as never })

const cache = (state: 'active' | 'released' = 'active', mib = 8192): MoeCacheInfo => ({ state, configuredMiB: mib, reclaimedMiB: state === 'released' ? mib : 0 })
const inst = (id: string, modelId: string, moeCache?: MoeCacheInfo, status: LoadedInstance['status'] = 'ready'): LoadedInstance =>
  ({ instanceId: id, modelId, status, port: 1, config: DEFAULT_LOAD_CONFIG, ...(moeCache ? { moeCache } : {}) }) as unknown as LoadedInstance

describe('/v1/moe-cache', () => {
  let stop: (() => Promise<void>) | null = null
  afterEach(async () => {
    await stop?.()
    stop = null
  })

  const make = async (running: LoadedInstance[], change: (id: string, action: 'release' | 'restore') => Promise<MoeCacheResult>, apiKey = '') => {
    const gate = new ModelGate()
    const ipc = new GateIpc({ gate, broadcast: () => undefined })
    const port = await freePort()
    const calls: string[] = []
    const heldDuring: (string | null)[] = []
    const instances = {
      list: () => running,
      get: (id: string) => running.find((i) => i.instanceId === id),
      readyFor: (id: string) => running.find((i) => i.modelId === id && i.status === 'ready'),
      setMoeCache: async (id: string, action: 'release' | 'restore') => {
        calls.push(`${id}:${action}`)
        heldDuring.push(gate.heldBy())
        return change(id, action)
      }
    } as unknown as InstanceManager
    const server = new ApiServer({
      instances,
      getModels: () => [A, B, PLAIN, RENTED, CLOUD],
      cloudAllowed: () => true,
      getSettings: () => ({ autoStart: false, port, bind: 'localhost', apiKey, cors: false, idleUnloadMinutes: 0, defaultModelId: '', unknownModelFallback: false }),
      getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
      setLoadDefaults: async () => undefined,
      estimate: () => null,
      gpus: () => [],
      onStatus: () => undefined,
      onRequest: () => undefined,
      loadGate: { guard: (run) => ipc.guardServerLoad(run), busy: () => ipc.jobBusyReason() }
    })
    await server.start()
    stop = async () => void (await server.stop())
    const url = `http://127.0.0.1:${port}/v1/moe-cache`
    const post = (body: unknown, headers: Record<string, string> = {}) =>
      fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body: typeof body === 'string' ? body : JSON.stringify(body) })
    return { gate, url, post, calls, heldDuring }
  }

  const done = async (_id: string, action: 'release' | 'restore'): Promise<MoeCacheResult> => ({ ok: true, moeCache: cache(action === 'release' ? 'released' : 'active') })

  it('GET lists the ready local models that have a cache, with no ok per model', async () => {
    const { url } = await make([inst('i1', A.id, cache()), inst('i2', B.id, cache('released', 4096)), inst('i3', PLAIN.id), inst('i4', A.id, cache(), 'loading')], done)
    const res = await fetch(url)
    expect(res.status).toBe(200)
    expect(await res.json()).toEqual({
      object: 'moe_cache',
      models: [
        { id: 'model-a', state: 'active', configured_mib: 8192, reclaimed_mib: 0 },
        { id: 'model-b', state: 'released', configured_mib: 4096, reclaimed_mib: 4096 }
      ]
    })
    expect(await (await fetch(`${url}?model=model-b`)).json()).toMatchObject({ models: [{ id: 'model-b' }] })
  })

  it('answers 200 with ok true and no models when nothing has a cache', async () => {
    const { url, post, calls } = await make([inst('i3', PLAIN.id)], done)
    expect(await (await fetch(url)).json()).toEqual({ object: 'moe_cache', models: [] })
    const res = await post({ action: 'release' })
    expect(res.status).toBe(200)
    expect(await res.json()).toEqual({ object: 'moe_cache', ok: true, models: [] })
    expect(calls).toEqual([])
  })

  it('POST changes every model that has a cache, through the model gate, and reports each', async () => {
    const running = [inst('i1', A.id, cache()), inst('i2', B.id, cache())]
    const { post, calls, heldDuring, gate } = await make(running, done)
    const res = await post({ action: 'release' })
    expect(res.status).toBe(200)
    const body = (await res.json()) as { ok: boolean; models: { id: string; state: string; ok: boolean }[] }
    expect(body.ok).toBe(true)
    expect(body.models.map((m) => [m.id, m.state, m.ok])).toEqual([['model-a', 'released', true], ['model-b', 'released', true]])
    expect(body.models[0]).toMatchObject({ configured_mib: 8192, reclaimed_mib: 8192 })
    expect(calls.sort()).toEqual(['i1:release', 'i2:release'])
    expect(heldDuring.every((h) => /^load:/.test(h ?? ''))).toBe(true)
    expect(gate.heldBy()).toBeNull()
  })

  it('POST with a model changes that model only', async () => {
    const { post, calls } = await make([inst('i1', A.id, cache('released')), inst('i2', B.id, cache())], done)
    const body = (await (await post({ action: 'restore', model: 'model-a' })).json()) as { models: { id: string; state: string }[] }
    expect(body.models).toEqual([expect.objectContaining({ id: 'model-a', state: 'active', ok: true })])
    expect(calls).toEqual(['i1:restore'])
  })

  it('one failing model does not hide the others, and a refused restore says why', async () => {
    const change = async (id: string): Promise<MoeCacheResult> => {
      if (id === 'i1') throw new Error('model-a was unloaded meanwhile.')
      return { ok: false, moeCache: cache('released'), error: 'The VRAM is still in use by another program.' }
    }
    const { post } = await make([inst('i1', A.id, cache()), inst('i2', B.id, cache('released')), inst('i3', A.id, cache())], change)
    const res = await post({ action: 'restore' })
    expect(res.status).toBe(200)
    const body = (await res.json()) as { ok: boolean; models: { id: string; ok: boolean; error?: string; state: string }[] }
    expect(body.ok).toBe(false)
    expect(body.models).toHaveLength(3)
    expect(body.models[0]).toMatchObject({ id: 'model-a', ok: false, error: 'model-a was unloaded meanwhile.', state: 'active' })
    expect(body.models[1]).toMatchObject({ id: 'model-b', ok: false, state: 'released', error: expect.stringContaining('still in use') })
  })

  it('refuses with the sentence while a job holds the gate, and changes nothing', async () => {
    const { post, gate, calls } = await make([inst('i1', A.id, cache())], done)
    const release = gate.take('chat:1') as () => void
    const res = await post({ action: 'release' })
    expect(res.status).toBe(503)
    expect(JSON.stringify(await res.json())).toContain('LLM Suite is already writing a chat reply on the computer.')
    expect(calls).toEqual([])
    release()
    expect((await post({ action: 'release' })).status).toBe(200)
  })

  it('knows its errors: unknown model 404, rental and OpenRouter 409, no cache 409, bad action or body 400', async () => {
    const { post } = await make([inst('i1', A.id, cache()), inst('i3', PLAIN.id)], done)
    expect((await post({ action: 'release', model: 'nope' })).status).toBe(404)
    const rented = await post({ action: 'release', model: 'model-rented' })
    expect(rented.status).toBe(409)
    expect(JSON.stringify(await rented.json())).toContain('rented vast.ai')
    const cloud = await post({ action: 'release', model: CLOUD.id })
    expect(cloud.status).toBe(409)
    expect(JSON.stringify(await cloud.json())).toContain('OpenRouter')
    const none = await post({ action: 'release', model: 'model-plain' })
    expect(none.status).toBe(409)
    expect(JSON.stringify(await none.json())).toContain('has no GPU cache')
    // A known model that is not loaded at all.
    expect((await post({ action: 'release', model: 'model-b' })).status).toBe(409)
    expect((await post({ action: 'free' })).status).toBe(400)
    expect((await post({})).status).toBe(400)
    expect((await post({ action: 'release', model: 5 })).status).toBe(400)
    expect((await post('not json')).status).toBe(400)
  })

  it('needs the API key when one is set', async () => {
    const { url, post } = await make([inst('i1', A.id, cache())], done, 'secret')
    expect((await fetch(url)).status).toBe(401)
    expect((await post({ action: 'release' })).status).toBe(401)
    expect((await post({ action: 'release' }, { Authorization: 'Bearer secret' })).status).toBe(200)
    expect((await fetch(url, { headers: { 'x-api-key': 'secret' } })).status).toBe(200)
  })
})
