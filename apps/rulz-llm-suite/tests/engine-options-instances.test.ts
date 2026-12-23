// A load with the fork's options, and Free VRAM / Take VRAM back on the loaded model: fake llama-server processes and a fake HTTP
// side (health, props, /moe-cache). The estimate the instance carries is what auto-unload reads as "what unloading frees".
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { LoadConfig, LoadedInstance, MemoryEstimate, ModelEntry } from '@shared/types'
import type { EngineService } from '../src/main/engine/engine'
import { EngineOptions } from '../src/main/engine/engineOptions'
import { InstanceManager, latestCacheSplit, parseMoeCache, type InstanceManagerDeps } from '../src/main/engine/instances'

const FORK_HELP = '--spec-type [none|ngram-suffix|draft-mtp]\n--moe-cache-fit\n--moe-cache-cpu-share N\n--endpoint-moe-cache\n--moe-cache-file FNAME\n'
/** A build of the fork from before the cache could be remembered. */
const FORK_HELP_NO_FILE = FORK_HELP.replace('--moe-cache-file FNAME\n', '')
const OLD_HELP = '--spec-type [none|draft-mtp]\n--threads N\n'
const MiB = 1024 ** 2
const G = 1024 ** 3

const exe = join(mkdtempSync(join(tmpdir(), 'rulz-eoi-')), 'llama-server.exe')
writeFileSync(exe, 'x')

const moe: ModelEntry = {
  id: 'moe',
  name: 'moe',
  folder: '',
  path: 'C:\\LLM\\moe.gguf',
  files: ['C:\\LLM\\moe.gguf'],
  sizeBytes: 20e9,
  info: { architecture: 'qwen3moe', hasChatTemplate: true, expertCount: 128 },
  modifiedAt: 0
}
const dense: ModelEntry = { ...moe, id: 'dense', name: 'dense', info: { architecture: 'llama', hasChatTemplate: true } }

class FakeServer extends EventEmitter {
  stdout = new EventEmitter()
  stderr = new EventEmitter()
  constructor(readonly name: string) {
    super()
  }
}

/** What the fake server says about its cache; null = the route does not exist (HTTP 404). */
interface Cache {
  state: 'active' | 'released' | 'disabled'
  configured: number
  reclaimed: number
}

const realFetch = globalThis.fetch
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms))
let rig: Rig | null = null

class Rig {
  spawned: { name: string; args: string[] }[] = []
  servers = new Map<string, FakeServer>()
  captures = 0
  estimates: { cfg: LoadConfig; moeCache: unknown }[] = []
  cache: Cache | null = { state: 'active', configured: 8192, reclaimed: 0 }
  /** Lines the server prints once it is healthy, before the first answer to /health. */
  logLines: string[] = []
  /** Restore answers ok false (the VRAM is taken). */
  refuseRestore = false
  /** A POST waits for this before it answers. */
  hold: Promise<void> | null = null
  posts: string[] = []
  /** The POSTs and the kills, in the order they happened. */
  events: string[] = []
  /** What the server answers to a save: false = its cache holds no experts yet; null = HTTP 501. */
  saveOk: boolean | null = true
  /** How many reads of /moe-cache fail before one is answered. */
  failReads = 0
  mgr: InstanceManager

  constructor(help: string | null, over: Partial<InstanceManagerDeps> = {}, perGpu = [{ index: 0, bytes: 5 * G, share: 1 }]) {
    const estimateOf = (): MemoryEstimate =>
      ({
        weightsBytes: 1,
        kvBytes: 0,
        overheadBytes: 0,
        gpuBytes: perGpu.reduce((s, g) => s + g.bytes, 0),
        totalBytes: 30 * G,
        contextLength: 8192,
        freeVramBytes: 24 * G,
        freeRamBytes: 64 * G,
        verdict: 'fits',
        perGpu: perGpu.map((g) => ({ ...g, name: `GPU${g.index}`, freeBytes: 24 * G, totalBytes: 24 * G })),
        cpuExpertBytes: 0,
        adapterBytes: 0,
        moeCache: true
      }) as MemoryEstimate
    this.mgr = new InstanceManager({
      engine: { resolveExe: async () => exe } as unknown as EngineService,
      engineOptions:
        help === null
          ? undefined
          : new EngineOptions({
              capture: async () => {
                this.captures++
                return { code: 0, output: help }
              }
            }),
      getModel: (id) => (id === 'dense' ? dense : moe),
      draftFor: () => undefined,
      getDefaults: () => DEFAULT_LOAD_CONFIG,
      unloadPreviousOnLoad: () => true,
      estimate: (_m, cfg, _k, moeCache) => {
        this.estimates.push({ cfg, moeCache })
        // Without the cache the experts are on the GPU too.
        return cfg.moeCache ? estimateOf() : { ...estimateOf(), gpuBytes: 12 * G, moeCache: undefined }
      },
      pidFile: join(mkdtempSync(join(tmpdir(), 'rulz-eoi-pid-')), 'pids.json'),
      onChange: () => undefined,
      onError: () => undefined,
      spawnServer: (_exe, args) => {
        const name = args[args.indexOf('--alias') + 1]
        this.spawned.push({ name, args })
        const s = new FakeServer(name)
        this.servers.set(name, s)
        return s as unknown as ChildProcess
      },
      killProcess: (proc) => {
        const p = proc as unknown as FakeServer
        this.events.push('kill')
        setTimeout(() => p.emit('exit', 0), 1)
      },
      ...over
    })
    rig = this
  }

  get args(): string[] {
    return this.spawned.at(-1)!.args
  }

  async load(id = 'moe', cfg: Partial<LoadConfig> = {}): Promise<LoadedInstance> {
    return this.mgr.load(id, { ...DEFAULT_LOAD_CONFIG, ...cfg })
  }

  json(c: Cache | null, extra: object = {}): Response {
    if (!c || c.state === 'disabled') return new Response(JSON.stringify({ moe_cache: { state: 'disabled', configured_mib: 0, reclaimed_mib: 0 } }), { status: 200 })
    return new Response(JSON.stringify({ ...extra, moe_cache: { state: c.state, configured_mib: c.configured, reclaimed_mib: c.reclaimed } }), { status: 200 })
  }
}

vi.stubGlobal('fetch', async (url: string | URL, init?: RequestInit) => {
  const u = new URL(String(url))
  const r = rig
  const inst = r?.mgr.list().find((i) => i.port === Number(u.port))
  if (!r || !inst || !['/health', '/props', '/moe-cache'].includes(u.pathname)) return realFetch(url, init)
  if (u.pathname === '/health') {
    const lines = r.logLines.splice(0)
    if (lines.length) r.servers.get(inst.modelName)?.stdout.emit('data', `${lines.join('\n')}\n`)
    return new Response('{}', { status: 200 })
  }
  if (u.pathname === '/props') return new Response('{"default_generation_settings":{"n_ctx":8192}}', { status: 200 })
  if (!r.cache) return new Response('{}', { status: 404 })
  if (init?.method !== 'POST') return r.failReads-- > 0 ? new Response('', { status: 500 }) : r.json(r.cache)
  const action = (JSON.parse(String(init.body)) as { action: string }).action
  r.posts.push(action)
  r.events.push(action)
  if (action === 'save') {
    // Aborted like a real request when the caller stops waiting.
    await Promise.race([r.hold, new Promise((_res, rej) => init.signal?.addEventListener('abort', () => rej(new Error('The operation was aborted')), { once: true }))])
    return r.saveOk === null ? new Response('{}', { status: 501 }) : r.json(r.cache, { applied: true, ok: r.saveOk })
  }
  await r.hold
  if (action === 'release') r.cache = { ...r.cache, state: 'released', reclaimed: r.cache.configured }
  else if (!r.refuseRestore) r.cache = { ...r.cache, state: 'active', reclaimed: 0 }
  return r.json(r.cache, { applied: true, ok: action === 'release' || !r.refuseRestore })
})

afterEach(async () => {
  await rig?.mgr.unloadAll().catch(() => undefined)
  rig = null
})

describe('a load with the fork options', () => {
  it('passes the cache flags and ngram-suffix, reads the cache once it is up and keeps the saved config as it is', async () => {
    const r = new Rig(FORK_HELP)
    const cfg = { moeCache: true, ngramSuffix: true, cpuMoe: 'off' as const }
    const inst = await r.load('moe', cfg)
    expect(r.args.join(' ')).toContain('--moe-cache-fit --moe-cache-cpu-share 0 --endpoint-moe-cache')
    expect(r.args[r.args.indexOf('--spec-type') + 1]).toBe('ngram-suffix')
    expect(inst.moeCache).toEqual({ state: 'active', configuredMiB: 8192, reclaimedMiB: 0 })
    expect(inst.config).toEqual({ ...DEFAULT_LOAD_CONFIG, ...cfg })
    // The estimate is asked for what is launched: the cache is in.
    expect(r.estimates[0]?.moeCache).toBe('yes')
    expect(r.mgr.getLog(inst.instanceId).filter((l) => l.includes('[option skipped]'))).toEqual([])
  })

  it('leaves the options out on a build without them, says so in the log, and still loads', async () => {
    const r = new Rig(OLD_HELP)
    const inst = await r.load('moe', { moeCache: true, ngramSuffix: true, cpuMoe: 'all' })
    expect(r.args.join(' ')).not.toMatch(/moe-cache|ngram/)
    expect(r.args).toContain('--cpu-moe')
    expect(inst.moeCache).toBeUndefined()
    expect(r.estimates.at(-1)?.moeCache).toBe('no')
    const notes = r.mgr.getLog(inst.instanceId).filter((l) => l.startsWith('[option skipped]'))
    expect(notes).toHaveLength(2)
  })

  it('does not ask the build when nothing wanted needs it, and a dense model gets no cache and no note', async () => {
    const r = new Rig(FORK_HELP)
    await r.load('moe', {})
    expect(r.captures).toBe(0)
    const inst = await r.load('dense', { moeCache: true })
    expect(r.captures).toBe(0)
    expect(r.args.join(' ')).not.toMatch(/moe-cache/)
    expect(r.mgr.getLog(inst.instanceId).some((l) => l.includes('[option skipped]'))).toBe(false)
  })

  it('without an engine options service no load passes them', async () => {
    const r = new Rig(null)
    const inst = await r.load('moe', { moeCache: true, ngramSuffix: true })
    expect(r.args.join(' ')).not.toMatch(/moe-cache|ngram/)
    expect(inst.moeCache).toBeUndefined()
  })

  it('an extra argument of the user wins and the load goes on', async () => {
    const r = new Rig(FORK_HELP)
    const inst = await r.load('moe', { moeCache: true, extraArgs: '--n-cpu-moe 6' })
    expect(r.args.filter((a) => a === '--n-cpu-moe')).toHaveLength(1)
    expect(r.args).not.toContain('--moe-cache-fit')
    expect(r.mgr.getLog(inst.instanceId).join('\n')).toMatch(/\[option skipped\] Automatic GPU cache: the extra argument --n-cpu-moe/)
  })

  it('a server that cannot tell its cache does not fail the load', async () => {
    const r = new Rig(FORK_HELP)
    r.cache = null
    const inst = await r.load('moe', { moeCache: true })
    expect(inst.status).toBe('ready')
    expect(inst.moeCache).toBeUndefined()
    expect(r.mgr.getLog(inst.instanceId).join('\n')).toMatch(/\[GPU cache not read\]/)
    // A model that fitted whole has no cache: the server says disabled.
    r.cache = { state: 'disabled', configured: 0, reclaimed: 0 }
    expect((await r.load('moe', { moeCache: true, parallel: 2 })).moeCache).toBeUndefined()
  })
})

describe('a cache that is remembered for the next load', () => {
  const dir = (): string => mkdtempSync(join(tmpdir(), 'rulz-eoi-experts-'))
  const fileArg = (r: Rig): string | undefined => (r.args.includes('--moe-cache-file') ? r.args[r.args.indexOf('--moe-cache-file') + 1] : undefined)

  it('gives the server a file of its own in the folder, and asks it to write the file before it is killed', async () => {
    const folder = dir()
    const r = new Rig(FORK_HELP, { moeCacheDir: folder })
    const inst = await r.load('moe', { moeCache: true })
    const file = fileArg(r)!
    expect(file.startsWith(folder)).toBe(true)
    expect(file).toMatch(/[0-9a-f]{20}\.bin$/)
    expect(r.mgr.getLog(inst.instanceId).filter((l) => l.includes('[option skipped]'))).toEqual([])
    expect(r.events).toEqual([])
    await r.mgr.unload(inst.instanceId)
    expect(r.events).toEqual(['save', 'kill'])
  })

  it('uses the same file for the same model whatever the settings, and another one for another model', async () => {
    const r = new Rig(FORK_HELP, { moeCacheDir: dir() })
    await r.load('moe', { moeCache: true })
    const first = fileArg(r)
    await r.load('moe', { moeCache: true, parallel: 2, contextLength: 4096 })
    expect(fileArg(r)).toBe(first)
    const other = new Rig(FORK_HELP, { moeCacheDir: dir(), getModel: () => ({ ...moe, path: 'C:\\LLM\\other.gguf' }) })
    await other.load('moe', { moeCache: true })
    expect(fileArg(other)!.slice(-24)).not.toBe(first!.slice(-24))
    await r.mgr.unloadAll()
    rig = other
  })

  it('passes no file and asks for nothing when the setting is off, the cache is off, or the model has no experts', async () => {
    const r = new Rig(FORK_HELP, { moeCacheDir: dir() })
    const off = await r.load('moe', { moeCache: true, moeCacheKeep: false })
    expect(fileArg(r)).toBeUndefined()
    expect(r.args).toContain('--moe-cache-fit')
    expect(r.mgr.getLog(off.instanceId).filter((l) => l.includes('[option skipped]'))).toEqual([])
    await r.load('moe', { moeCache: false })
    expect(fileArg(r)).toBeUndefined()
    await r.load('dense', { moeCache: true })
    expect(fileArg(r)).toBeUndefined()
    await r.mgr.unloadAll()
    expect(r.posts).toEqual([])
  })

  it('on a build without the option the load says so, passes no file and the unload asks for nothing', async () => {
    const r = new Rig(FORK_HELP_NO_FILE, { moeCacheDir: dir() })
    const inst = await r.load('moe', { moeCache: true })
    expect(fileArg(r)).toBeUndefined()
    expect(r.args).toContain('--moe-cache-fit')
    expect(inst.moeCache?.state).toBe('active')
    expect(r.mgr.getLog(inst.instanceId).filter((l) => l.startsWith('[option skipped]'))).toEqual(['[option skipped] Remember the cached experts: this llama.cpp build does not have it'])
    await r.mgr.unload(inst.instanceId)
    expect(r.events).toEqual(['kill'])
  })

  it('a benchmark load neither reads nor writes the file, so every run starts with an empty cache', async () => {
    const r = new Rig(FORK_HELP, { moeCacheDir: dir() })
    const inst = await r.mgr.load('moe', { ...DEFAULT_LOAD_CONFIG, moeCache: true }, undefined, undefined, { noDiskCache: true })
    expect(fileArg(r)).toBeUndefined()
    expect(r.args).toContain('--moe-cache-fit')
    await r.mgr.unload(inst.instanceId)
    expect(r.events).toEqual(['kill'])
  })

  it('without a folder no load remembers the cache', async () => {
    const r = new Rig(FORK_HELP)
    const inst = await r.load('moe', { moeCache: true })
    expect(fileArg(r)).toBeUndefined()
    await r.mgr.unload(inst.instanceId)
    expect(r.events).toEqual(['kill'])
  })

  it('does not ask a server whose model fitted whole, so that it has no cache', async () => {
    const r = new Rig(FORK_HELP, { moeCacheDir: dir() })
    r.cache = { state: 'disabled', configured: 0, reclaimed: 0 }
    const inst = await r.load('moe', { moeCache: true })
    expect(fileArg(r)).toBeDefined()
    await r.mgr.unload(inst.instanceId)
    expect(r.events).toEqual(['kill'])
  })

  it('says in the log what the server answered, and unloads the model whatever it was', async () => {
    for (const [saveOk, line] of [
      [true, '[GPU cache] kept for the next load'],
      [false, '[GPU cache] not kept for the next load: it holds no experts yet'],
      [null, '[GPU cache] not kept for the next load (HTTP 501)']
    ] as const) {
      let exit!: () => void
      const r = new Rig(FORK_HELP, {
        moeCacheDir: dir(),
        killProcess: (proc) => {
          exit = () => (proc as unknown as FakeServer).emit('exit', 0)
        }
      })
      r.saveOk = saveOk
      const inst = await r.load('moe', { moeCache: true })
      const gone = r.mgr.unload(inst.instanceId)
      await vi.waitFor(() => expect(exit).toBeDefined())
      expect(r.mgr.getLog(inst.instanceId).at(-1)).toBe(line)
      exit()
      await gone
      expect(r.mgr.list()).toEqual([])
    }
  })

  it('does not wait long for a server that does not answer: the model is unloaded all the same', async () => {
    const r = new Rig(FORK_HELP, { moeCacheDir: dir(), moeCacheSaveMs: 30 })
    const inst = await r.load('moe', { moeCache: true })
    r.hold = new Promise<void>(() => undefined)
    const started = Date.now()
    await r.mgr.unload(inst.instanceId)
    expect(Date.now() - started).toBeLessThan(2000)
    expect(r.events).toEqual(['save', 'kill'])
    expect(r.mgr.list()).toEqual([])
    r.hold = null
  })

  it('a cache that was given back to the GPU is written too: the server keeps what it held', async () => {
    const r = new Rig(FORK_HELP, { moeCacheDir: dir() })
    const inst = await r.load('moe', { moeCache: true })
    await r.mgr.setMoeCache(inst.instanceId, 'release')
    await r.mgr.unload(inst.instanceId)
    expect(r.events).toEqual(['release', 'save', 'kill'])
  })

  it('asks before the app quits as well', async () => {
    const r = new Rig(FORK_HELP, { moeCacheDir: dir() })
    await r.load('moe', { moeCache: true })
    await r.mgr.closeForQuit()
    expect(r.events).toEqual(['save', 'kill'])
  })

  it('a second unload while the first one waits for the server asks only once', async () => {
    const r = new Rig(FORK_HELP, { moeCacheDir: dir() })
    const inst = await r.load('moe', { moeCache: true })
    let go!: () => void
    r.hold = new Promise<void>((res) => (go = res))
    const a = r.mgr.unload(inst.instanceId)
    const b = r.mgr.unload(inst.instanceId)
    await vi.waitFor(() => expect(r.posts).toEqual(['save']))
    go()
    await Promise.all([a, b])
    r.hold = null
    expect(r.events).toEqual(['save', 'kill'])
  })
})

describe('the estimate of a loaded model with a cache', () => {
  it('counts the cache while it is active and not once it is given back', async () => {
    const r = new Rig(FORK_HELP)
    const inst = await r.load('moe', { moeCache: true })
    const id = inst.instanceId
    const bytes = (): number => r.mgr.get(id)!.estimate!.gpuBytes
    expect(bytes()).toBe(5 * G + 8192 * MiB)
    expect(r.mgr.get(id)!.estimate!.perGpu[0].bytes).toBe(5 * G + 8192 * MiB)
    expect(r.mgr.get(id)!.estimate!.moeCache).toBeUndefined()

    expect(await r.mgr.setMoeCache(id, 'release')).toEqual({ ok: true, moeCache: { state: 'released', configuredMiB: 8192, reclaimedMiB: 8192 } })
    expect(r.mgr.get(id)!.moeCache?.state).toBe('released')
    expect(bytes()).toBe(5 * G)
    expect(r.mgr.list()[0].estimate!.perGpu[0].bytes).toBe(5 * G)

    expect((await r.mgr.setMoeCache(id, 'restore')).ok).toBe(true)
    expect(r.mgr.get(id)!.moeCache).toEqual({ state: 'active', configuredMiB: 8192, reclaimedMiB: 0 })
    expect(bytes()).toBe(5 * G + 8192 * MiB)
    expect(r.posts).toEqual(['release', 'restore'])
  })

  it('splits it by the MiB of each device that the log gave, on several GPUs', async () => {
    const r = new Rig(FORK_HELP, {}, [
      { index: 0, bytes: 3 * G, share: 0.5 },
      { index: 1, bytes: 3 * G, share: 0.5 }
    ])
    r.cache = { state: 'active', configured: 14445, reclaimed: 0 }
    r.logLines = ['load: --moe-cache-split      : 7661,6784 (MiB for each device)']
    const inst = await r.load('moe', { moeCache: true })
    expect(inst.estimate!.perGpu.map((g) => g.bytes)).toEqual([3 * G + 7661 * MiB, 3 * G + 6784 * MiB])
    expect(inst.estimate!.gpuBytes).toBe(6 * G + 14445 * MiB)
    await r.mgr.setMoeCache(inst.instanceId, 'release')
    expect(r.mgr.get(inst.instanceId)!.estimate!.perGpu.map((g) => g.bytes)).toEqual([3 * G, 3 * G])
  })

  it('remembers the split: taking the cache back after its log line is gone counts the same', async () => {
    const r = new Rig(FORK_HELP, {}, [
      { index: 0, bytes: 3 * G, share: 0.5 },
      { index: 1, bytes: 3 * G, share: 0.5 }
    ])
    r.cache = { state: 'active', configured: 9000, reclaimed: 0 }
    // More lines than the kept log holds follow it, still before the load is ready.
    r.logLines = ['--moe-cache-split      : 8000,1000 (MiB for each device)', ...Array.from({ length: 4000 }, () => 'x')]
    const inst = await r.load('moe', { moeCache: true })
    expect(latestCacheSplit(r.mgr.getLog(inst.instanceId))).toBeNull()
    await r.mgr.setMoeCache(inst.instanceId, 'release')
    await r.mgr.setMoeCache(inst.instanceId, 'restore')
    expect(r.mgr.get(inst.instanceId)!.estimate!.perGpu.map((g) => g.bytes)).toEqual([3 * G + 8000 * MiB, 3 * G + 1000 * MiB])
  })

  it('is the one without a cache when the server ends up with none', async () => {
    const r = new Rig(FORK_HELP)
    r.cache = { state: 'disabled', configured: 0, reclaimed: 0 }
    expect((await r.load('moe', { moeCache: true })).estimate!.gpuBytes).toBe(12 * G)
  })

  it('reads the cache again when the first answers fail', async () => {
    const r = new Rig(FORK_HELP)
    r.failReads = 2
    const inst = await r.load('moe', { moeCache: true })
    expect(inst.moeCache?.state).toBe('active')
    expect(inst.estimate!.gpuBytes).toBe(5 * G + 8192 * MiB)
  })

  it('follows the estimate shares when the log gave no list and there are several GPUs', async () => {
    const r = new Rig(FORK_HELP, {}, [
      { index: 0, bytes: 3 * G, share: 0.75 },
      { index: 1, bytes: 1 * G, share: 0.25 }
    ])
    r.cache = { state: 'active', configured: 4000, reclaimed: 0 }
    r.logLines = ['--moe-cache-split      : 3,1 (kept as given)']
    const inst = await r.load('moe', { moeCache: true })
    expect(inst.estimate!.perGpu.map((g) => g.bytes)).toEqual([3 * G + 3000 * MiB, 1 * G + 1000 * MiB])
  })

  it('is what auto-unload reads: the instance frees the cache too', async () => {
    const r = new Rig(FORK_HELP)
    const inst = await r.load('moe', { moeCache: true })
    const plan = (r.mgr as unknown as { unloadPlan: (m: ModelEntry, ids: string[]) => { unload: { freesBytes: number }[] } }).unloadPlan(dense, [inst.instanceId])
    expect(plan.unload[0].freesBytes).toBe(5 * G + 8192 * MiB)
  })
})

describe('InstanceManager.setMoeCache', () => {
  it('answers ok false for a restore the VRAM does not allow, leaves the server without the cache and lets a later try work', async () => {
    const r = new Rig(FORK_HELP)
    const inst = await r.load('moe', { moeCache: true })
    await r.mgr.setMoeCache(inst.instanceId, 'release')
    r.refuseRestore = true
    const refused = await r.mgr.setMoeCache(inst.instanceId, 'restore')
    expect(refused).toMatchObject({ ok: false, moeCache: { state: 'released' }, error: expect.stringContaining('still in use') })
    expect(r.mgr.get(inst.instanceId)!.moeCache?.state).toBe('released')
    expect(r.mgr.get(inst.instanceId)!.estimate!.gpuBytes).toBe(5 * G)
    expect(r.mgr.get(inst.instanceId)!.status).toBe('ready')
    r.refuseRestore = false
    expect((await r.mgr.setMoeCache(inst.instanceId, 'restore')).ok).toBe(true)
    expect(r.mgr.get(inst.instanceId)!.estimate!.gpuBytes).toBe(5 * G + 8192 * MiB)
  })

  it('takes one change at a time per instance, and is no use of the model', async () => {
    const r = new Rig(FORK_HELP)
    const inst = await r.load('moe', { moeCache: true })
    const idleBefore = r.mgr.idleSince(inst.instanceId)
    let go!: () => void
    r.hold = new Promise<void>((res) => (go = res))
    const first = r.mgr.setMoeCache(inst.instanceId, 'release')
    await vi.waitFor(() => expect(r.posts).toEqual(['release']))
    await expect(r.mgr.setMoeCache(inst.instanceId, 'release')).rejects.toThrow(/being changed already/)
    // It holds nothing that would block an unload or count as activity.
    expect(r.mgr.usersOf(inst.instanceId)).toBe(0)
    expect(r.mgr.idleSince(inst.instanceId)).toBe(idleBefore)
    go()
    expect((await first).ok).toBe(true)
    expect(r.mgr.idleSince(inst.instanceId)).toBe(idleBefore)
    // The turn is free again.
    r.hold = null
    expect((await r.mgr.setMoeCache(inst.instanceId, 'restore')).ok).toBe(true)
  })

  it('refuses what has no cache: a gone, loading, dense or cache-less instance', async () => {
    const r = new Rig(FORK_HELP)
    await expect(r.mgr.setMoeCache('nope', 'release')).rejects.toThrow(/no GPU cache/)
    const plain = await r.load('moe', {})
    await expect(r.mgr.setMoeCache(plain.instanceId, 'release')).rejects.toThrow(/no GPU cache/)
    expect(r.posts).toEqual([])
  })

  it('says plainly that the model was unloaded when it goes away during the change', async () => {
    const r = new Rig(FORK_HELP)
    const inst = await r.load('moe', { moeCache: true })
    let go!: () => void
    r.hold = new Promise<void>((res) => (go = res))
    const change = r.mgr.setMoeCache(inst.instanceId, 'release')
    change.catch(() => undefined)
    await vi.waitFor(() => expect(r.posts).toEqual(['release']))
    await r.mgr.unload(inst.instanceId)
    go()
    await expect(change).rejects.toThrow(/was unloaded meanwhile/)
    await wait(1)
    expect(r.mgr.list()).toEqual([])
  })
})

describe('reading what the server tells', () => {
  it('parses the cache answer and drops everything else', () => {
    expect(parseMoeCache({ moe_cache: { state: 'active', configured_mib: 8192, reclaimed_mib: 0 } })).toEqual({ state: 'active', configuredMiB: 8192, reclaimedMiB: 0 })
    expect(parseMoeCache({ moe_cache: { state: 'released', configured_mib: 100, reclaimed_mib: 100 } })?.state).toBe('released')
    expect(parseMoeCache({ moe_cache: { state: 'disabled' } })).toBeNull()
    expect(parseMoeCache({})).toBeNull()
    expect(parseMoeCache(null)).toBeNull()
    expect(parseMoeCache({ moe_cache: { state: 'active', configured_mib: 'x' } })).toEqual({ state: 'active', configuredMiB: 0, reclaimedMiB: 0 })
  })

  it('finds the MiB per device in the load log, and ignores proportions', () => {
    expect(latestCacheSplit(['a', 'srv: --moe-cache-split      : 7661,6784 (MiB for each device)', 'b'])).toEqual([7661, 6784])
    expect(latestCacheSplit(['--moe-cache-split : 100 (MiB for each device)', '--moe-cache-split : 200,0 (MiB for each device)'])).toEqual([200, 0])
    expect(latestCacheSplit(['--moe-cache-split : 3,1 (kept as given)'])).toBeNull()
    expect(latestCacheSplit([])).toBeNull()
  })
})
