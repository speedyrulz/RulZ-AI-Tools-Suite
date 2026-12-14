import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { ModelEntry } from '@shared/types'
import type { EngineService } from '../src/main/engine/engine'
import { InstanceManager, type InstanceManagerDeps } from '../src/main/engine/instances'
import { parseTasklistPids } from '../src/main/engine/process'

const model: ModelEntry = {
  id: 'a',
  name: 'a',
  folder: '',
  path: 'C:\\LLM\\a.gguf',
  files: ['C:\\LLM\\a.gguf'],
  sizeBytes: 1e9,
  info: null,
  modifiedAt: 0
}

/** A stand-in for llama-server that never becomes ready and exits only when told to. */
class FakeServer extends EventEmitter {
  stdout = new EventEmitter()
  stderr = new EventEmitter()
  constructor(
    readonly name: string,
    readonly pid?: number
  ) {
    super()
  }
}

function manager(events: string[], overrides: Partial<InstanceManagerDeps> = {}): InstanceManager {
  return new InstanceManager({
    engine: { resolveExe: async () => 'C:\\llama\\llama-server.exe' } as unknown as EngineService,
    getModel: (id) => ({ ...model, id, name: id }),
    draftFor: () => undefined,
    getDefaults: () => DEFAULT_LOAD_CONFIG,
    unloadPreviousOnLoad: () => true,
    estimate: () => null,
    pidFile: join(mkdtempSync(join(tmpdir(), 'rulz-inst-')), 'pids.json'),
    onChange: () => undefined,
    onError: () => undefined,
    spawnServer: (_exe, args) => {
      const name = args[args.indexOf('--alias') + 1]
      events.push(`spawn ${name}`)
      return new FakeServer(name) as unknown as ChildProcess
    },
    killProcess: (proc, force) => {
      const p = proc as unknown as FakeServer
      events.push(`${force ? 'force-kill' : 'kill'} ${p.name}`)
      setTimeout(() => p.emit('exit', 0), 5)
    },
    ...overrides
  })
}

describe('InstanceManager.load', () => {
  it('serialises overlapping loads so the previous model is gone before the next one starts', async () => {
    const events: string[] = []
    const mgr = manager(events)
    const a = mgr.load('a', null)
    const b = mgr.load('b', null)
    a.catch(() => undefined)
    b.catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a', 'kill a', 'spawn b']))
    expect(mgr.list().map((i) => i.modelName)).toEqual(['b'])
    await expect(a).rejects.toThrow(/cancelled/)
    await mgr.unloadAll()
    expect(mgr.list()).toEqual([])
  })

  it('asks a careful load again when its turn comes, before anything is unloaded', async () => {
    const events: string[] = []
    const mgr = manager(events)
    const a = mgr.load('a', null)
    a.catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a']))
    let why: string | null = null
    const refused = mgr.load('a', { ...DEFAULT_LOAD_CONFIG, contextLength: 1234 }, undefined, () => why)
    why = 'The model is in use.'
    await expect(refused).rejects.toThrow('The model is in use.')
    expect(events).toEqual(['spawn a'])
    why = null
    mgr.load('a', { ...DEFAULT_LOAD_CONFIG, contextLength: 1234 }, undefined, () => why).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a', 'kill a', 'spawn a']))
    await mgr.unloadAll()
  })

  it('a load that keeps the run\'s other models never unloads them, even with "unload the previous model" on', async () => {
    const events: string[] = []
    const kept: (readonly string[] | undefined)[] = []
    const mgr = manager(events, {
      gpus: (_cfg, k) => {
        kept.push(k)
        return []
      }
    })
    mgr.load('a', null, undefined, undefined, { keep: ['a', 'b'] }).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a']))
    // Model B of the same run: A stays.
    mgr.load('b', { ...DEFAULT_LOAD_CONFIG, parallel: 2 }, undefined, undefined, { keep: ['a', 'b'] }).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a', 'spawn b']))
    expect(mgr.list().map((i) => i.modelName).sort()).toEqual(['a', 'b'])
    // Reloading B with other settings replaces B only.
    mgr.load('b', { ...DEFAULT_LOAD_CONFIG, parallel: 3 }, undefined, undefined, { keep: ['a', 'b'] }).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a', 'spawn b', 'kill b', 'spawn b']))
    expect(mgr.list().map((i) => i.modelName).sort()).toEqual(['a', 'b'])
    // ensure() keeps them too, and so does the free-memory reading (the other model is not counted as freed).
    mgr.ensure('c', 're', { keep: ['a', 'b', 'c'] }).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a', 'spawn b', 'kill b', 'spawn b', 'spawn c']))
    expect(mgr.list().map((i) => i.modelName).sort()).toEqual(['a', 'b', 'c'])
    expect(kept.at(-1)).toEqual(['a', 'b'])
    // Without keep, the setting applies as before: everything else on this PC goes.
    mgr.load('d', null).catch(() => undefined)
    await vi.waitFor(() => expect(mgr.list().map((i) => i.modelName)).toEqual(['d']))
    await mgr.unloadAll()
  })

  it('a failed start does not block the next load', async () => {
    const events: string[] = []
    const mgr = manager(events, { getModel: (id) => (id === 'missing' ? undefined : { ...model, id, name: id }) })
    await expect(mgr.load('missing', null)).rejects.toThrow(/not found/)
    const b = mgr.load('b', null)
    b.catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn b']))
    await mgr.unloadAll()
  })
})

describe('InstanceManager.unload', () => {
  it('force-kills a server that ignores the first kill and waits for it before returning', async () => {
    const events: string[] = []
    const mgr = manager(events, {
      // A live PID so the manager believes the process is still there; nothing is really killed.
      spawnServer: (_exe, args) => {
        const name = args[args.indexOf('--alias') + 1]
        events.push(`spawn ${name}`)
        return new FakeServer(name, process.pid) as unknown as ChildProcess
      },
      killProcess: (proc, force) => {
        const p = proc as unknown as FakeServer
        events.push(`${force ? 'force-kill' : 'kill'} ${p.name}`)
        if (force) setTimeout(() => p.emit('exit', 1), 5)
      },
      unloadWaitMs: [30, 1000]
    })
    mgr.load('a', null).catch(() => undefined)
    await vi.waitFor(() => expect(mgr.list()).toHaveLength(1))
    await mgr.unload(mgr.list()[0].instanceId)
    expect(events).toEqual(['spawn a', 'kill a', 'force-kill a'])
    expect(mgr.list()).toEqual([])
  })
})

describe('parseTasklistPids', () => {
  it('reads llama-server PIDs from one tasklist listing', () => {
    const csv = '"llama-server.exe","1234","Console","1","2,048 K"\r\n"llama-server.exe","88","Console","1","10 K"\r\n'
    expect([...parseTasklistPids(csv)]).toEqual([1234, 88])
    expect(parseTasklistPids('INFO: No tasks are running which match the specified criteria.').size).toBe(0)
  })
})

describe('InstanceManager.ensure', () => {
  it('uses a loading instance whatever its settings, and says it did not start it', async () => {
    const events: string[] = []
    const mgr = manager(events)
    const custom = { ...DEFAULT_LOAD_CONFIG, contextLength: 4096 }
    mgr.load('a', custom).catch(() => undefined)
    // Queued behind the UI's load, so it finds that instance instead of replacing it.
    const ensured = mgr.ensure('a')
    ensured.catch(() => undefined)
    await vi.waitFor(() => expect(mgr.list()).toHaveLength(1))
    await new Promise((r) => setTimeout(r, 20))
    expect(events).toEqual(['spawn a'])
    expect(mgr.list()[0].config.contextLength).toBe(4096)
    await mgr.unloadAll()
    await expect(ensured).rejects.toThrow(/cancelled/)
  })
})

describe('InstanceManager in-use tracking', () => {
  it('reports no idle time while an instance is loading or in use, and counts from the last release', async () => {
    const events: string[] = []
    const mgr = manager(events)
    mgr.load('a', null).catch(() => undefined)
    await vi.waitFor(() => expect(mgr.list()).toHaveLength(1))
    const id = mgr.list()[0].instanceId
    expect(mgr.idleSince(id)).toBeNull()
    // Pretend it finished loading.
    ;(mgr as unknown as { running: Map<string, { info: { status: string } }> }).running.get(id)!.info.status = 'ready'
    expect(mgr.idleSince(id)).not.toBeNull()
    const releaseA = mgr.acquire(id)
    const releaseB = mgr.acquire(id)
    expect(mgr.idleSince(id)).toBeNull()
    releaseA()
    releaseA()
    expect(mgr.idleSince(id)).toBeNull()
    const before = Date.now()
    releaseB()
    expect(mgr.idleSince(id)).toBeGreaterThanOrEqual(before)
    expect(mgr.acquire('gone')).toBeTypeOf('function')
    expect(mgr.idleSince('gone')).toBeNull()
    await mgr.unloadAll()
  })
})

describe('InstanceManager shutdown and cancelled loads', () => {
  it('never starts a server once the app is quitting, even for a load already queued', async () => {
    const events: string[] = []
    let finishResolve: (exe: string) => void = () => undefined
    const mgr = manager(events, {
      engine: { resolveExe: () => new Promise<string>((r) => (finishResolve = r)) } as unknown as EngineService
    })
    const load = mgr.load('a', null)
    load.catch(() => undefined)
    await new Promise((r) => setTimeout(r, 10))
    mgr.killAllSync()
    finishResolve('C:\llama\llama-server.exe')
    await expect(load).rejects.toThrow(/closing/)
    await expect(mgr.load('b', null)).rejects.toThrow(/closing/)
    expect(events).toEqual([])
  })

  it('a model unloaded while its final check is running is reported as cancelled, not ready or crashed', async () => {
    const events: string[] = []
    const errors: unknown[] = []
    let releaseProps: () => void = () => undefined
    vi.stubGlobal('fetch', async (url: string) => {
      if (String(url).endsWith('/health')) return new Response('{}', { status: 200 })
      await new Promise<void>((r) => (releaseProps = r))
      return new Response('{"default_generation_settings":{"n_ctx":4096}}', { status: 200 })
    })
    try {
      const mgr = manager(events, { onError: (e) => errors.push(e) })
      const load = mgr.load('a', null)
      load.catch(() => undefined)
      await vi.waitFor(() => expect(mgr.list()).toHaveLength(1))
      // Wait until /props is being read, then unload.
      await new Promise((r) => setTimeout(r, 30))
      const unloading = mgr.unload(mgr.list()[0].instanceId)
      releaseProps()
      await expect(load).rejects.toThrow(/cancelled/)
      await unloading
      expect(errors).toEqual([])
      expect(mgr.list()).toEqual([])
    } finally {
      vi.unstubAllGlobals()
    }
  })
})

describe('InstanceManager.ensure with a mode', () => {
  const planned = { ...DEFAULT_LOAD_CONFIG, contextLength: 4096 }

  it('starts a new instance with the load settings of the mode', async () => {
    const asked: (string | undefined)[] = []
    const mgr = manager([], {
      getDefaults: (_id, mode) => {
        asked.push(mode)
        return mode === 'writing' ? planned : DEFAULT_LOAD_CONFIG
      }
    })
    const ensured = mgr.ensure('a', 'writing')
    ensured.catch(() => undefined)
    await vi.waitFor(() => expect(mgr.list()).toHaveLength(1))
    expect(mgr.list()[0].config.contextLength).toBe(4096)
    expect(asked).toEqual(['writing'])
    await mgr.unloadAll()
    await expect(ensured).rejects.toThrow(/cancelled/)
  })

  it("without a mode asks for the model's own defaults", async () => {
    const asked: (string | undefined)[] = []
    const mgr = manager([], { getDefaults: (_id, mode) => (asked.push(mode), DEFAULT_LOAD_CONFIG) })
    const ensured = mgr.ensure('a')
    ensured.catch(() => undefined)
    await vi.waitFor(() => expect(mgr.list()).toHaveLength(1))
    expect(asked).toEqual([undefined])
    await mgr.unloadAll()
    await expect(ensured).rejects.toThrow(/cancelled/)
  })

  it('still uses an instance that runs with other settings, and does not restart it', async () => {
    const events: string[] = []
    const mgr = manager(events, { getDefaults: (_id, mode) => (mode === 're' ? planned : DEFAULT_LOAD_CONFIG) })
    mgr.load('a', { ...DEFAULT_LOAD_CONFIG, contextLength: 2048 }).catch(() => undefined)
    const ensured = mgr.ensure('a', 're')
    ensured.catch(() => undefined)
    await vi.waitFor(() => expect(mgr.list()).toHaveLength(1))
    await new Promise((r) => setTimeout(r, 20))
    expect(events).toEqual(['spawn a'])
    expect(mgr.list()[0].config.contextLength).toBe(2048)
    await mgr.unloadAll()
    await expect(ensured).rejects.toThrow(/cancelled/)
  })
})

describe('InstanceManager.localActivity (the llama.cpp updater switches only when it is empty)', () => {
  it('counts loading and queued loads on this PC, not rentals or OpenRouter models', async () => {
    const events: string[] = []
    let releaseExe!: () => void
    const exeGate = new Promise<void>((r) => (releaseExe = r))
    const mgr = manager(events, {
      unloadPreviousOnLoad: () => false,
      engine: { resolveExe: async () => (await exeGate, 'C:\\llama\\llama-server.exe') } as unknown as EngineService,
      getModel: (id) => ({ ...model, id, name: id, ...(id === 'cloudy' ? { cloud: { provider: 'openrouter' } } : {}) }) as ModelEntry
    })
    expect(mgr.localActivity()).toEqual([])
    // Queued: waiting in the load queue (only in `pending`, not yet in the list).
    mgr.load('a', null).catch(() => undefined)
    await vi.waitFor(() => expect(mgr.localActivity()).toEqual(['a']))
    expect(mgr.list()).toEqual([])
    // Loading: spawned, never ready.
    releaseExe()
    await vi.waitFor(() => expect(events).toEqual(['spawn a']))
    expect(mgr.list().map((i) => i.status)).toEqual(['loading'])
    expect(mgr.localActivity()).toEqual(['a'])
    // A rental's instance and a queued OpenRouter load do not count.
    const internals = mgr as unknown as { running: Map<string, { info: Record<string, unknown> }>; pending: { modelId: string; host?: unknown }[] }
    internals.running.set('r1', { info: { instanceId: 'r1', modelId: 'r', modelName: 'rental model', status: 'ready', host: { rentalId: 1 } } })
    internals.running.set('c1', { info: { instanceId: 'c1', modelId: 'cloudy', modelName: 'cloud model', status: 'ready', cloud: { provider: 'openrouter', free: true } } })
    internals.pending.push({ modelId: 'cloudy' }, { modelId: 'r', host: { rentalId: 1 } })
    expect(mgr.localActivity()).toEqual(['a'])
    internals.running.delete('r1')
    internals.running.delete('c1')
    internals.pending.splice(-2)
    await mgr.unloadAll()
    expect(mgr.localActivity()).toEqual([])
  })
})

describe('InstanceManager.load refuseReloadInUse', () => {
  const other = { ...DEFAULT_LOAD_CONFIG, contextLength: 1234 }
  const idOf = (mgr: InstanceManager): string => mgr.list()[0].instanceId

  for (const unloadPrevious of [true, false]) {
    it(`refuses a reload of a model something is using, with nothing unloaded (unload previous ${unloadPrevious ? 'on' : 'off'}, no VRAM planner)`, async () => {
      const events: string[] = []
      const mgr = manager(events, { unloadPreviousOnLoad: () => unloadPrevious })
      mgr.load('a', null).catch(() => undefined)
      await vi.waitFor(() => expect(events).toEqual(['spawn a']))
      const release = mgr.acquire(idOf(mgr))
      await expect(mgr.load('a', other, undefined, undefined, { refuseReloadInUse: true })).rejects.toThrow('a is in use now, so it was not reloaded. Nothing was unloaded.')
      expect(events).toEqual(['spawn a'])
      expect(mgr.list()).toHaveLength(1)
      // Idle again: the same call reloads.
      release()
      mgr.load('a', other, undefined, undefined, { refuseReloadInUse: true }).catch(() => undefined)
      await vi.waitFor(() => expect(events).toEqual(['spawn a', 'kill a', 'spawn a']))
      await mgr.unloadAll()
    })
  }

  it('with "unload the previous model" on, a load of another model is refused while the first is in use', async () => {
    const events: string[] = []
    const mgr = manager(events)
    mgr.load('a', null).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a']))
    mgr.acquire(idOf(mgr))
    await expect(mgr.load('b', null, undefined, undefined, { refuseReloadInUse: true })).rejects.toThrow('a is in use now, so b was not loaded. Nothing was unloaded.')
    expect(events).toEqual(['spawn a'])
    await mgr.unloadAll()
  })

  it('every other caller is unchanged: without the option an in-use model is reloaded as before', async () => {
    const events: string[] = []
    const mgr = manager(events)
    mgr.load('a', null).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a']))
    mgr.acquire(idOf(mgr))
    mgr.load('a', other).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a', 'kill a', 'spawn a']))
    await mgr.unloadAll()
  })
})

describe('InstanceManager.load refuseReloadInUse: the check and the stops are one step', () => {
  it('every instance that will be evicted is marked stopping before the first stop is awaited, so none can be acquired in between', async () => {
    const events: string[] = []
    const snapshots: string[][] = []
    let mgr!: InstanceManager
    mgr = manager(events, {
      killProcess: (proc, force) => {
        const p = proc as unknown as FakeServer
        events.push(`${force ? 'force-kill' : 'kill'} ${p.name}`)
        // After the synchronous step that started every stop (the first kill is issued inside it).
        queueMicrotask(() => snapshots.push(mgr.list().map((i) => `${i.modelName}:${i.status}`).sort()))
        setTimeout(() => p.emit('exit', 0), 5)
      }
    })
    mgr.load('a', null, undefined, undefined, { keep: ['a', 'b'] }).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a']))
    mgr.load('b', { ...DEFAULT_LOAD_CONFIG, parallel: 2 }, undefined, undefined, { keep: ['a', 'b'] }).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a', 'spawn b']))
    // The window path passes no `refuse` (the path that used to unload only A first, then B after the wait).
    const c = mgr.load('c', null, undefined, undefined, { refuseReloadInUse: true })
    c.catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a', 'spawn b', 'kill a', 'kill b', 'spawn c']))
    // When the first stop began, both were already stopping.
    expect(snapshots[0]).toEqual(['a:stopping', 'b:stopping'])
    await mgr.unloadAll()
  })

  it('an instance acquired a moment before the load is seen by the check: the load is refused and nothing is stopped', async () => {
    const events: string[] = []
    const mgr = manager(events)
    mgr.load('a', null, undefined, undefined, { keep: ['a', 'b'] }).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a']))
    mgr.load('b', { ...DEFAULT_LOAD_CONFIG, parallel: 2 }, undefined, undefined, { keep: ['a', 'b'] }).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a', 'spawn b']))
    mgr.acquire(mgr.list().find((i) => i.modelName === 'b')!.instanceId)
    await expect(mgr.load('c', null, undefined, undefined, { refuseReloadInUse: true })).rejects.toThrow('b is in use now, so c was not loaded. Nothing was unloaded.')
    expect(events).toEqual(['spawn a', 'spawn b'])
    expect(mgr.list().map((i) => i.status)).toEqual(['loading', 'loading'])
    await mgr.unloadAll()
  })
})

describe('InstanceManager.load refuseReloadInUse reads "unload the previous model" once', () => {
  it('a setting turned on while the reload\'s stop is awaited evicts nothing that was not checked', async () => {
    const events: string[] = []
    let previous = false
    let mgr!: InstanceManager
    mgr = manager(events, {
      unloadPreviousOnLoad: () => previous,
      killProcess: (proc, force) => {
        const p = proc as unknown as FakeServer
        events.push(`${force ? 'force-kill' : 'kill'} ${p.name}`)
        // During the awaited stop of A: the setting flips and B starts to be used.
        previous = true
        mgr.acquire(mgr.list().find((i) => i.modelName === 'b')!.instanceId)
        setTimeout(() => p.emit('exit', 0), 5)
      }
    })
    mgr.load('a', null, undefined, undefined, { keep: ['a', 'b'] }).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a']))
    mgr.load('b', { ...DEFAULT_LOAD_CONFIG, parallel: 2 }, undefined, undefined, { keep: ['a', 'b'] }).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a', 'spawn b']))
    mgr.load('a', { ...DEFAULT_LOAD_CONFIG, contextLength: 1234 }, undefined, undefined, { refuseReloadInUse: true }).catch(() => undefined)
    await vi.waitFor(() => expect(events).toEqual(['spawn a', 'spawn b', 'kill a', 'spawn a']))
    // B was never evicted.
    expect(events).not.toContain('kill b')
    expect(mgr.list().map((i) => i.modelName).sort()).toEqual(['a', 'b'])
    expect(mgr.list().find((i) => i.modelName === 'b')?.status).not.toBe('stopping')
    await mgr.unloadAll()
  })
})
