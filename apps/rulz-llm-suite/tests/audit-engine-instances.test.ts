// Audit 2026-12-22, the instance layer: a rental that refuses to stop a load, a load that starts while another model is still
// going, and output that arrives after the exit event.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough } from 'node:stream'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { RemoteHost } from '@shared/remote'
import type { ModelEntry } from '@shared/types'
import type { EngineService } from '../src/main/engine/engine'
import { InstanceManager, type InstanceManagerDeps } from '../src/main/engine/instances'
import type { ServerExit, ServerHandle } from '../src/main/engine/serverHandle'

const host: RemoteHost = { kind: 'vast', rentalId: 1, label: 'rental' }
const entry = (id: string): ModelEntry => ({
  id,
  name: id,
  folder: '',
  path: `C:\\LLM\\${id}.gguf`,
  files: [],
  sizeBytes: 1e9,
  info: null,
  modifiedAt: 0,
  ...(id.startsWith('vast/') ? { remote: true } : {})
})

class FakeServer extends EventEmitter {
  stdout = new EventEmitter()
  stderr = new EventEmitter()
}

let dir: string
let healthy: boolean
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-audit-inst-'))
  healthy = true
  vi.stubGlobal('fetch', async (url: string) =>
    String(url).endsWith('/health') ? new Response('{}', { status: healthy ? 200 : 503 }) : new Response('{"default_generation_settings":{"n_ctx":4096}}')
  )
})
afterEach(async () => {
  vi.unstubAllGlobals()
  rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
})

const manager = (overrides: Partial<InstanceManagerDeps>): InstanceManager =>
  new InstanceManager({
    engine: { resolveExe: async () => 'C:\\llama\\llama-server.exe' } as unknown as EngineService,
    getModel: entry,
    draftFor: () => undefined,
    getDefaults: () => DEFAULT_LOAD_CONFIG,
    unloadPreviousOnLoad: () => false,
    estimate: () => null,
    pidFile: join(dir, 'pids.json'),
    onChange: () => undefined,
    onError: () => undefined,
    ...overrides
  })

describe('a remote model whose unload fails while it is still loading', () => {
  it('becomes ready once its server is up, instead of showing as loading for good', async () => {
    healthy = false
    let refuse = true
    let exited: ((e: ServerExit) => void) | undefined
    const handle: ServerHandle = {
      port: 40000,
      pid: null,
      host,
      onOutput: () => undefined,
      onExit: (fn) => void (exited = fn),
      reconnecting: () => false,
      detachSync: () => undefined,
      stop: async () => {
        // An SSH connection that is down takes a while to say so.
        if (refuse) {
          await new Promise((r) => setTimeout(r, 600))
          throw new Error('The connection to the instance is down; it may still be running.')
        }
        exited?.({ code: 0 })
      }
    }
    const mgr = manager({ launcher: { start: async () => handle } })
    const load = mgr.load('vast/m', null, host)
    load.catch(() => undefined)
    await vi.waitFor(() => expect(mgr.list()[0]?.port).toBe(40000))
    await expect(mgr.unload(mgr.list()[0].instanceId)).rejects.toThrow(/may still be running/)
    expect(mgr.list()).toHaveLength(1)
    // The server still runs and finishes loading.
    healthy = true
    try {
      await vi.waitFor(() => expect(mgr.list()[0].status).toBe('ready'), { timeout: 2500 })
      // And asking for the model again gives the running one, not the old "Load cancelled".
      await expect(mgr.ensure('vast/m')).resolves.toMatchObject({ started: false })
    } finally {
      refuse = false
      await mgr.unloadAll()
    }
  })
})

describe('a model on this PC whose unload fails while it is still loading', () => {
  it('becomes ready once its server is up', async () => {
    healthy = false
    let refuse = true
    const proc = new FakeServer()
    const mgr = manager({
      spawnServer: () => proc as unknown as ChildProcess,
      killProcess: () => {
        if (refuse) throw new Error('access denied')
        proc.emit('exit', 0)
      }
    })
    mgr.load('m', null).catch(() => undefined)
    await vi.waitFor(() => expect(mgr.list()).toHaveLength(1))
    await expect(mgr.unload(mgr.list()[0].instanceId)).rejects.toThrow('access denied')
    healthy = true
    await expect(mgr.ensure('m')).resolves.toMatchObject({ started: false })
    expect(mgr.list()[0].status).toBe('ready')
    refuse = false
    await mgr.unloadAll()
    expect(mgr.list()).toEqual([])
  })
})

describe('a load on this PC while another model is still being unloaded', () => {
  it('starts its server only when the old process is gone, so its memory is free', async () => {
    const events: string[] = []
    const names = new Map<unknown, string>()
    const mgr = manager({
      spawnServer: (_exe, args) => {
        const p = new FakeServer()
        names.set(p, args[args.indexOf('--alias') + 1])
        events.push(`spawn ${names.get(p)}`)
        return p as unknown as ChildProcess
      },
      killProcess: (proc) => {
        setTimeout(() => {
          events.push(`gone ${names.get(proc)}`)
          proc.emit('exit', 0)
        }, 200)
      }
    })
    const a = await mgr.load('a', null)
    const ejecting = mgr.unload(a.instanceId)
    await mgr.load('b', null)
    await ejecting
    expect(events).toEqual(['spawn a', 'gone a', 'spawn b'])
    await mgr.unloadAll()
  })
})

describe('a server that ends while loading', () => {
  it('names the reason also when its last output arrives after the exit event (Node allows that order)', async () => {
    healthy = false
    // Real streams, as a child process has: still open when 'exit' comes.
    const proc = Object.assign(new EventEmitter(), { stdout: new PassThrough(), stderr: new PassThrough() })
    const mgr = manager({ spawnServer: () => proc as unknown as ChildProcess })
    const load = mgr.load('a', null)
    load.catch(() => undefined)
    await vi.waitFor(() => expect(mgr.list()).toHaveLength(1))
    proc.emit('exit', 1)
    proc.stderr.end("llama_model_load: error loading model: unknown model architecture: 'newarch'\n")
    proc.stdout.end()
    proc.stderr.once('end', () => proc.emit('close', 1))
    await expect(load).rejects.toThrow(/does not support the model type 'newarch'/)
    expect(mgr.list()).toEqual([])
  })

  it('counts as ended also when something else keeps its output open and close never comes', async () => {
    healthy = false
    const proc = Object.assign(new EventEmitter(), { stdout: new PassThrough(), stderr: new PassThrough() })
    const mgr = manager({ spawnServer: () => proc as unknown as ChildProcess })
    const load = mgr.load('a', null)
    load.catch(() => undefined)
    await vi.waitFor(() => expect(mgr.list()).toHaveLength(1))
    proc.emit('exit', 1)
    await expect(load).rejects.toThrow(/exited while loading a \(code 1\)/)
    expect(mgr.list()).toEqual([])
  })
})
