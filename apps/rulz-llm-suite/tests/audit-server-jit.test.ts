// A model the API server loaded stays the server's to unload when idle, also when a reload of it was refused and the old
// instance goes on running.
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { LoadConfig, LoadedInstance, ModelEntry } from '@shared/types'
import type { InstanceManager } from '../src/main/engine/instances'
import { ApiServer, type ApiServerDeps } from '../src/main/server/apiServer'

const M = { id: 'A/a.gguf', name: 'model-a', folder: '', path: 'C:\\LLM\\A\\a.gguf', files: [], sizeBytes: 1, info: null, modifiedAt: 0 } as ModelEntry
const CODING: LoadConfig = { ...DEFAULT_LOAD_CONFIG, contextLength: 65536 }

describe('a refused reload', () => {
  let stop: (() => Promise<unknown>) | null = null
  afterEach(async () => {
    await stop?.()
    stop = null
  })

  /** A server that loaded i1 itself, whose next load is refused when its turn comes. */
  const make = async (extra: Partial<ApiServerDeps>) => {
    const ready = { instanceId: 'i1', modelId: M.id, status: 'ready', config: DEFAULT_LOAD_CONFIG } as unknown as LoadedInstance
    const server = new ApiServer({
      instances: { list: () => [ready], readyFor: () => ready, load: () => Promise.reject(new Error('The model is in use.')) } as unknown as InstanceManager,
      getModels: () => [M],
      getSettings: () => ({ autoStart: false, port: 0, bind: 'localhost', apiKey: '', cors: false, idleUnloadMinutes: 1, defaultModelId: '', unknownModelFallback: false }),
      getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
      setLoadDefaults: async () => undefined,
      estimate: () => null,
      gpus: () => [],
      onStatus: () => undefined,
      onRequest: () => undefined,
      ...extra
    })
    await server.start()
    stop = () => server.stop()
    const internals = server as unknown as { jit: Map<string, number>; server: { address(): { port: number } } }
    internals.jit.set('i1', Date.now())
    return { server, port: internals.server.address().port }
  }
  const tracked = (s: ApiServer): string[] => s.getStatus().jitInstances.map((j) => j.instanceId)

  it('for a mode leaves the running instance tracked', async () => {
    const { server } = await make({ modes: { get: () => ({ coding: { load: CODING, sampling: null, systemPrompt: '' } }), setLoad: async () => undefined } })
    expect(server.requestModeReload(M, 'coding')).toEqual({ status: 'started' })
    await new Promise((r) => setTimeout(r, 20))
    expect(tracked(server)).toEqual(['i1'])
  })

  it('leaves it to the user when they claimed it meanwhile', async () => {
    const { server } = await make({ modes: { get: () => ({ coding: { load: CODING, sampling: null, systemPrompt: '' } }), setLoad: async () => undefined } })
    expect(server.requestModeReload(M, 'coding')).toEqual({ status: 'started' })
    server.forget('i1')
    await new Promise((r) => setTimeout(r, 20))
    expect(tracked(server)).toEqual([])
  })

  it('after changed load settings (a job took the gate meanwhile) leaves it tracked', async () => {
    const { server, port } = await make({ loadGate: { guard: () => Promise.reject(new Error('LLM Suite is writing.')), busy: () => null } })
    const res = await fetch(`http://127.0.0.1:${port}/v1/models/model-a/load-config`, { method: 'POST', body: JSON.stringify({ config: { contextLength: 32768 } }) })
    expect(res.status).toBe(200)
    await new Promise((r) => setTimeout(r, 20))
    expect(tracked(server)).toEqual(['i1'])
  })
})
