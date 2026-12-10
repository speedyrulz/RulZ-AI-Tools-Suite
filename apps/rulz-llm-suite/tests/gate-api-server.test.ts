// Loads, reloads and unloads the local API server causes go through the model gate (docs/guided-writing-design.md,
// section 3): refused with the holder's sentence while a job holds it, and holding 'load:' until they settle when it is
// free. Requests to a model that is already loaded stay ungated. Main's real gate (ModelGate + GateIpc).
import http from 'node:http'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { LoadConfig, LoadedInstance, ModelEntry } from '@shared/types'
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

const model = (id: string, name: string): ModelEntry =>
  ({ id, name, folder: '', path: `C:\\LLM\\${id}`, files: [], sizeBytes: 1, info: null, modifiedAt: 0 }) as ModelEntry
const A = model('A/a.gguf', 'model-a')
const ADVENTURE = 'LLM Suite is already writing an adventure on the computer.'

describe('the API server and the model gate', () => {
  let stop: (() => Promise<void>) | null = null
  afterEach(async () => {
    await stop?.()
    stop = null
  })

  const make = async (instances: Partial<InstanceManager>, saved: Record<string, LoadConfig> = {}) => {
    const gate = new ModelGate()
    const ipc = new GateIpc({ gate, broadcast: () => undefined })
    const port = await freePort()
    const server = new ApiServer({
      instances: instances as InstanceManager,
      getModels: () => [A],
      getSettings: () => ({ autoStart: false, port, bind: 'localhost', apiKey: '', cors: false, idleUnloadMinutes: 1, defaultModelId: '', unknownModelFallback: false }),
      getLoadDefaults: (id) => (saved[id] ? { config: saved[id], custom: true } : { config: DEFAULT_LOAD_CONFIG, custom: false }),
      setLoadDefaults: async (id, config) => void (saved[id] = config),
      estimate: () => null,
      gpus: () => [],
      onStatus: () => undefined,
      onRequest: () => undefined,
      loadGate: { guard: (run) => ipc.guardServerLoad(run), busy: () => ipc.jobBusyReason() }
    })
    await server.start()
    stop = async () => void (await server.stop())
    return { gate, port, server }
  }

  it('refuses to load a model for a request while a job holds the gate, and loads under load: when it is free', async () => {
    const ready = { instanceId: 'i1', modelId: A.id, status: 'ready', port: 1, config: DEFAULT_LOAD_CONFIG } as unknown as LoadedInstance
    let loaded = false
    const heldDuring: (string | null)[] = []
    let gateRef: ModelGate | null = null
    const instances = {
      list: () => (loaded ? [ready] : []),
      readyFor: () => (loaded ? ready : undefined),
      ensure: async () => {
        heldDuring.push(gateRef!.heldBy())
        loaded = true
        return { instance: ready, started: true }
      },
      acquire: () => () => undefined
    }
    const { gate, port } = await make(instances)
    gateRef = gate
    const release = gate.take('adventure:1') as () => void
    const res = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: 'model-a', messages: [] }) })
    expect(res.status).toBe(503)
    expect(JSON.stringify(await res.json())).toContain(ADVENTURE)
    expect(heldDuring).toEqual([])
    release()
    // Free: the load holds the gate until it has ended (the request itself then fails upstream; that is not the point).
    await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: 'model-a', messages: [] }) })
    expect(heldDuring).toHaveLength(1)
    expect(heldDuring[0]).toMatch(/^load:/)
    expect(gate.heldBy()).toBeNull()
  })

  it('refuses a load-settings change that would reload the model under a job, and saves nothing', async () => {
    const ready = { instanceId: 'i1', modelId: A.id, status: 'ready', config: DEFAULT_LOAD_CONFIG } as unknown as LoadedInstance
    const loads: (string | null)[] = []
    let gateRef: ModelGate | null = null
    const instances = {
      list: () => [ready],
      readyFor: () => ready,
      load: async () => {
        loads.push(gateRef!.heldBy())
        return ready
      }
    }
    const saved: Record<string, LoadConfig> = {}
    const { gate, port } = await make(instances, saved)
    gateRef = gate
    const url = `http://127.0.0.1:${port}/v1/models/model-a/load-config`
    const release = gate.take('guided:1') as () => void
    const res = await fetch(url, { method: 'POST', body: JSON.stringify({ config: { contextLength: 32768 } }) })
    expect(res.status).toBe(503)
    expect(JSON.stringify(await res.json())).toContain('LLM Suite is already writing a guided writing step on the computer.')
    expect(saved[A.id]).toBeUndefined()
    expect(loads).toEqual([])
    release()
    expect((await fetch(url, { method: 'POST', body: JSON.stringify({ config: { contextLength: 32768 } }) })).status).toBe(200)
    await new Promise((r) => setTimeout(r, 20))
    expect(loads).toHaveLength(1)
    expect(loads[0]).toMatch(/^load:/)
    expect(gate.heldBy()).toBeNull()
  })

  it('refuses an unload under a job, and the idle unload waits for the gate', async () => {
    let running = [{ instanceId: 'i1', modelId: A.id, status: 'ready' }] as LoadedInstance[]
    const unloaded: string[] = []
    const instances = {
      list: () => running,
      readyFor: () => running[0],
      idleSince: () => 0,
      unload: async (id: string) => {
        unloaded.push(id)
        running = running.filter((i) => i.instanceId !== id)
      }
    }
    const { gate, port, server } = await make(instances)
    const release = gate.take('chat:1') as () => void
    const res = await fetch(`http://127.0.0.1:${port}/v1/models/model-a/unload`, { method: 'POST' })
    expect(res.status).toBe(503)
    expect(JSON.stringify(await res.json())).toContain('LLM Suite is already writing a chat reply on the computer.')
    // Idle for long, but a job holds the gate: it stays, and is tried again next time.
    const internals = server as unknown as { jit: Map<string, number>; unloadIdle: () => Promise<void> }
    internals.jit.set('i1', 0)
    await internals.unloadIdle()
    expect(unloaded).toEqual([])
    expect(internals.jit.has('i1')).toBe(true)
    release()
    await internals.unloadIdle()
    expect(unloaded).toEqual(['i1'])
    expect(gate.heldBy()).toBeNull()
  })
})
