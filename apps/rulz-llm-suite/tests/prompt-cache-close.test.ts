// Fast resume: closing llama-server normally so it saves its long chats, at an unload and when the app quits, with every
// failure and time limit ending in the kill there always was. No real llama-server and no PowerShell run here.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createServer, type Server } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG, SAVING_CHATS_STAGE } from '@shared/defaults'
import type { LoadedInstance, ModelEntry } from '@shared/types'
import { breakScript, sendCtrlBreak } from '../src/main/engine/ctrlBreak'
import type { EngineService } from '../src/main/engine/engine'
import { InstanceManager, type InstanceManagerDeps } from '../src/main/engine/instances'
import { LocalServerHandle } from '../src/main/engine/localServer'
import { PromptCache, validityFolder, type PromptCacheOptions } from '../src/main/engine/promptCache'
import { writeJsonAtomic } from '../src/main/util/jsonFile'

// These work on real files and timers, which can take several seconds on a PC that is busy with other work.
vi.setConfig({ testTimeout: 60_000 })

const HELP = '--cache-disk DIR\n--cache-disk-max-size N\n--cache-disk-min-tokens N'
const name = (n: number): string => `${'a'.repeat(16)}-${n.toString(16).padStart(32, '0')}.cache`

/** A process that exits only when told to. */
class FakeProc extends EventEmitter {
  stdout = new EventEmitter()
  stderr = new EventEmitter()
  constructor(readonly pid?: number) {
    super()
  }
}

describe('the Ctrl+Break helper', () => {
  const helper = (behave: (p: FakeProc) => void) => {
    const calls: { exe: string; args: string[] }[] = []
    return {
      calls,
      spawnHelper: (exe: string, args: string[]): ChildProcess => {
        calls.push({ exe, args })
        const p = new FakeProc(1)
        setTimeout(() => behave(p), 1)
        return p as unknown as ChildProcess
      }
    }
  }

  it('runs Windows PowerShell by full path, without a script file, and sends one break', async () => {
    const h = helper((p) => p.emit('exit', 0))
    expect(await sendCtrlBreak(4321, h)).toBe(true)
    expect(h.calls).toHaveLength(1)
    expect(h.calls[0].exe).toMatch(/System32.WindowsPowerShell.v1\.0.powershell\.exe$/)
    expect(h.calls[0].args.slice(0, 3)).toEqual(['-NoProfile', '-NonInteractive', '-EncodedCommand'])
    const script = Buffer.from(h.calls[0].args[3], 'base64').toString('utf16le')
    expect(script).toBe(breakScript(4321))
    expect(script).toContain('[CtrlBreak]::Send(4321)')
    expect(script).toContain('"llama-server"')
    expect(script.match(/GenerateConsoleCtrlEvent\(1, 0\)/g)).toHaveLength(1)
  })

  it('a failure code, a helper that cannot start and one that hangs are all "not sent"; the last is ended', async () => {
    expect(await sendCtrlBreak(1, helper((p) => p.emit('exit', 2)))).toBe(false)
    expect(await sendCtrlBreak(1, helper((p) => p.emit('error', new Error('ENOENT'))))).toBe(false)
    const throws = (): ChildProcess => {
      throw new Error('no')
    }
    expect(await sendCtrlBreak(1, { spawnHelper: throws })).toBe(false)
    const killHelper = vi.fn()
    expect(await sendCtrlBreak(1, { ...helper(() => undefined), timeoutMs: 20, killHelper })).toBe(false)
    expect(killHelper).toHaveBeenCalledTimes(1)
  })
})

describe('LocalServerHandle.stop', () => {
  const setup = (opts: { sent?: boolean; onBreak?: (p: FakeProc) => void; limits?: [number, number]; pid?: number; dies?: boolean }) => {
    const proc = new FakeProc(opts.pid)
    const events: string[] = []
    const handle = new LocalServerHandle(proc as unknown as ChildProcess, 1, {
      killProcess: (_p, force) => {
        events.push(force ? 'force-kill' : 'kill')
        if (opts.dies !== false) setTimeout(() => proc.emit('exit', 1), 1)
      },
      sendBreak: async () => {
        events.push('break')
        opts.onBreak?.(proc)
        return opts.sent ?? true
      },
      closeWaitMs: opts.limits ?? [200, 2000],
      unloadWaitMs: [30, 30]
    })
    const exits: unknown[] = []
    handle.onExit((e) => exits.push(e))
    return { proc, events, handle, exits }
  }
  const still = { progress: async () => 'same' }

  it('without a normal close it kills at once, as before', async () => {
    const s = setup({})
    const done = s.handle.stop()
    expect(s.events).toEqual(['kill'])
    await done
    expect(s.exits).toEqual([{ code: 1 }])
  })

  it('a server that closes after the break is not killed, and every further stop joins the first', async () => {
    const s = setup({ onBreak: (p) => setTimeout(() => p.emit('exit', 0), 20) })
    const first = s.handle.stop(still)
    expect(s.handle.stop(still)).toBe(first)
    expect(s.handle.stop()).toBe(first)
    await first
    await s.handle.stop(still)
    expect(s.events).toEqual(['break'])
    expect(s.exits).toEqual([{ code: 0 }])
  })

  it('a break that could not be sent falls back to the kill', async () => {
    const s = setup({ sent: false })
    await s.handle.stop(still)
    expect(s.events).toEqual(['break', 'kill'])
  })

  it('is killed when nothing moves for the first limit', async () => {
    const s = setup({ limits: [60, 30_000] })
    const t0 = Date.now()
    await s.handle.stop(still)
    expect(Date.now() - t0).toBeLessThan(10_000)
    expect(s.events).toEqual(['break', 'kill'])
  })

  it('growing files keep it going past the first limit, up to the total', async () => {
    let size = 0
    const s = setup({ limits: [400, 1500] })
    const t0 = Date.now()
    await s.handle.stop({ progress: async () => String(size++) })
    expect(Date.now() - t0).toBeGreaterThanOrEqual(1400)
    expect(s.events).toEqual(['break', 'kill'])
  })

  it('output keeps it going past the first limit too', async () => {
    const s = setup({ limits: [500, 30_000] })
    const timer = setInterval(() => s.proc.stderr.emit('data', 'saved prompt\n'), 20)
    setTimeout(() => {
      clearInterval(timer)
      s.proc.emit('exit', 0)
    }, 1500)
    await s.handle.stop(still)
    expect(s.events).toEqual(['break'])
  })

  it('files that cannot be read count as no progress and do not hold up the limits', async () => {
    const s = setup({ limits: [60, 30_000] })
    await s.handle.stop({ progress: () => new Promise(() => undefined) })
    const r = setup({ limits: [60, 30_000] })
    await r.handle.stop({ progress: async () => Promise.reject(new Error('gone')) })
    expect([s.events, r.events]).toEqual([['break', 'kill'], ['break', 'kill']])
  })

  it('a stop that failed can be tried again, with the kill and without a second break', async () => {
    const proc = new FakeProc()
    const events: string[] = []
    const handle = new LocalServerHandle(proc as unknown as ChildProcess, 1, {
      killProcess: () => {
        events.push('kill')
        if (events.filter((e) => e === 'kill').length === 1) throw new Error('no taskkill')
        setTimeout(() => proc.emit('exit', 1), 1)
      },
      sendBreak: async () => (events.push('break'), true),
      closeWaitMs: [40, 2000],
      unloadWaitMs: [30, 30]
    })
    const first = handle.stop(still)
    expect(handle.stop(still)).toBe(first)
    await expect(first).rejects.toThrow('no taskkill')
    await handle.stop(still)
    expect(events).toEqual(['break', 'kill', 'kill'])
  })

  it('says when a process that would not die is only taken to be gone', async () => {
    // A live pid, so it looks like it still runs; nothing is really killed.
    const s = setup({ pid: process.pid, dies: false })
    await s.handle.stop()
    expect(s.events).toEqual(['kill', 'force-kill'])
    expect(s.exits).toEqual([{ code: null, assumed: true }])
  })
})

/** A stand-in for llama-server: answers the health check (a model named "slow" never gets ready). */
class FakeLlama extends FakeProc {
  gone = false
  readonly cacheDir: string | null
  private readonly http: Server
  constructor(
    readonly label: string,
    args: string[]
  ) {
    super()
    const i = args.indexOf('--cache-disk')
    this.cacheDir = i < 0 ? null : args[i + 1]
    this.http = createServer((_q, res) => void res.writeHead(label === 'slow' ? 503 : 200, { 'content-type': 'application/json' }).end('{"n_ctx":32768}'))
    this.http.listen(Number(args[args.indexOf('--port') + 1]), '127.0.0.1')
  }
  exit(code: number): void {
    if (this.gone) return
    this.gone = true
    this.http.closeAllConnections()
    this.http.close()
    this.emit('exit', code)
  }
}

describe('InstanceManager with fast resume', () => {
  let base: string
  let root: string
  let exe: string
  let settings: { enabled: boolean; maxGB: number }
  let cache: PromptCache
  let events: string[]
  let servers: FakeLlama[]
  let stages: string[]
  let mgr: InstanceManager
  /** What a server does on a break. */
  let onBreak: (s: FakeLlama) => void

  const makeCache = (over: Partial<PromptCacheOptions> = {}): PromptCache =>
    new PromptCache({ root, settings: () => settings, capture: async () => ({ code: 0, output: HELP }), freeBytes: async () => 500 * 1024 ** 3, ...over })
  const index = (): { files: Record<string, string[]>; runs: Record<string, { owners: string[] }> } => JSON.parse(readFileSync(join(root, 'index.json'), 'utf8'))

  const create = (over: Partial<InstanceManagerDeps> = {}): InstanceManager =>
    new InstanceManager({
      engine: { resolveExe: async () => exe } as unknown as EngineService,
      getModel: (id): ModelEntry => ({ id, name: id, folder: '', path: `C:\\${id}.gguf`, files: [], sizeBytes: 1, info: null, modifiedAt: 0 }),
      draftFor: () => undefined,
      getDefaults: () => DEFAULT_LOAD_CONFIG,
      unloadPreviousOnLoad: () => false,
      estimate: () => null,
      pidFile: join(base, 'pids.json'),
      onChange: (list) => stages.push(...list.filter((i) => i.status === 'stopping').map((i) => i.stage)),
      onError: () => undefined,
      spawnServer: (_exe, args) => {
        const s = new FakeLlama(args[args.indexOf('--alias') + 1], args)
        events.push(`spawn ${s.label}`)
        servers.push(s)
        return s as unknown as ChildProcess
      },
      killProcess: (p) => {
        const s = p as unknown as FakeLlama
        events.push(`kill ${s.label}`)
        setTimeout(() => s.exit(1), 1)
      },
      sendBreak: async (p) => {
        const s = p as unknown as FakeLlama
        events.push(`break ${s.label}`)
        onBreak(s)
        return true
      },
      closeWaitMs: [2000, 10_000],
      unloadWaitMs: [200, 200],
      promptCache: cache,
      ...over
    })

  beforeEach(() => {
    base = mkdtempSync(join(tmpdir(), 'rulz-close-'))
    root = join(base, 'prompt-cache')
    mkdirSync(join(base, 'engine'))
    exe = join(base, 'engine', 'llama-server.exe')
    writeFileSync(exe, 'exe')
    settings = { enabled: true, maxGB: 50 }
    cache = makeCache()
    events = []
    servers = []
    stages = []
    onBreak = (s) =>
      void setTimeout(() => {
        writeFileSync(join(s.cacheDir!, name(servers.indexOf(s) + 1)), 'chat text')
        s.exit(0)
      }, 30)
    mgr = create()
  })
  afterEach(async () => {
    for (const s of servers) s.exit(1)
    await cache.idle()
    rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 })
  })

  const ready = (id: string, extraArgs = ''): Promise<LoadedInstance> => mgr.load(id, { ...DEFAULT_LOAD_CONFIG, extraArgs })
  const ask = async (inst: LoadedInstance, owner: string, tokens?: number): Promise<void> => (await mgr.trackPrompt(inst.instanceId, owner))(tokens)

  it('a model with a long chat is closed normally, and its file belongs to the chat', async () => {
    const inst = await ready('a')
    expect(servers[0].cacheDir?.slice(root.length + 1)).toMatch(/^[0-9a-f]{64}$/)
    await ask(inst, 'chat:1', 9000)
    await mgr.unload(inst.instanceId)
    expect(events).toEqual(['spawn a', 'break a'])
    expect(stages).toContain(SAVING_CHATS_STAGE)
    expect(servers[0].gone).toBe(true)
    expect(mgr.list()).toEqual([])
    await cache.idle()
    expect(Object.values(index().files)).toEqual([['chat:1']])
  })

  it('uses the folder of the engine, extra arguments and environment it starts with', async () => {
    vi.stubEnv('LLAMA_ARG_THREADS', '3')
    try {
      await ready('a', '--seed 5')
      const { engineEnv } = await import('../src/main/engine/process')
      expect(servers[0].cacheDir).toBe(join(root, await validityFolder({ exe, extraArgs: '--seed 5', env: engineEnv() })))
    } finally {
      vi.unstubAllEnvs()
    }
  })

  const killed: [string, (i: LoadedInstance) => Promise<void>][] = [
    ['no request ran', async () => undefined],
    ['only short requests ran', (i) => ask(i, 'chat:1', 7999)],
    [
      'the setting was turned off meanwhile',
      async (i) => {
        await ask(i, 'chat:1', 9000)
        settings.enabled = false
      }
    ],
    [
      'its chat was deleted',
      async (i) => {
        await ask(i, 'chat:1', 9000)
        await cache.deleteOwner('chat:1')
      }
    ]
  ]
  it.each(killed)('is killed at once when %s', async (_why, before) => {
    const inst = await ready('a')
    await before(inst)
    await mgr.unload(inst.instanceId)
    expect(events).toEqual(['spawn a', 'kill a'])
    expect(stages).not.toContain(SAVING_CHATS_STAGE)
  })

  it('a request of unknown size, or one still running, is reason enough to close normally', async () => {
    const a = await ready('a')
    await ask(a, 'api')
    await mgr.unload(a.instanceId)
    const b = await ready('b')
    await mgr.trackPrompt(b.instanceId, 'chat:1')
    await mgr.unload(b.instanceId)
    expect(events).toEqual(['spawn a', 'break a', 'spawn b', 'break b'])
  })

  it('a benchmark load, a load with the setting off and a manager without the cache pass nothing and are killed', async () => {
    await mgr.load('a', null, undefined, undefined, { noDiskCache: true })
    settings.enabled = false
    await ready('b')
    settings.enabled = true
    mgr = create({ promptCache: undefined })
    const c = await ready('c')
    await ask(c, 'chat:1', 9000)
    expect(servers.map((s) => s.cacheDir)).toEqual([null, null, null])
    await mgr.unload(c.instanceId)
    expect(events.at(-1)).toBe('kill c')
  })

  it('a model still loading is killed, and its record goes', async () => {
    mgr.load('slow', null).catch(() => undefined)
    await vi.waitFor(() => expect(servers).toHaveLength(1))
    await mgr.unload(mgr.list()[0].instanceId)
    expect(events).toEqual(['spawn slow', 'kill slow'])
    await cache.idle()
    expect(index().runs).toEqual({})
  })

  it('repeated unloads are one unload with one break', async () => {
    const inst = await ready('a')
    await ask(inst, 'chat:1', 9000)
    await Promise.all([mgr.unload(inst.instanceId), mgr.unload(inst.instanceId), mgr.unloadAll(), mgr.unloadAllLocal()])
    expect(events).toEqual(['spawn a', 'break a'])
  })

  it('a server that does not close in time is killed, and unload returns when it is gone', async () => {
    onBreak = () => undefined
    mgr = create({ closeWaitMs: [60, 10_000] })
    const inst = await ready('a')
    await ask(inst, 'chat:1', 9000)
    await mgr.unload(inst.instanceId)
    expect(events).toEqual(['spawn a', 'break a', 'kill a'])
    expect(servers[0].gone).toBe(true)
  })

  it('an unload that failed leaves the model listed, and the next one kills it', async () => {
    onBreak = () => undefined
    let kills = 0
    mgr = create({
      closeWaitMs: [60, 10_000],
      killProcess: (p) => {
        events.push('kill a')
        if (++kills === 1) throw new Error('no taskkill')
        setTimeout(() => (p as unknown as FakeLlama).exit(1), 1)
      }
    })
    const inst = await ready('a')
    await ask(inst, 'chat:1', 9000)
    await expect(mgr.unload(inst.instanceId)).rejects.toThrow('no taskkill')
    expect(mgr.list().map((i) => [i.status, i.stage])).toEqual([['ready', 'Ready']])
    await mgr.unload(inst.instanceId)
    expect(events).toEqual(['spawn a', 'break a', 'kill a', 'kill a'])
    expect(mgr.list()).toEqual([])
  })

  it('a load waits for a model that is still saving, and the updater counts that model', async () => {
    const inst = await ready('a')
    await ask(inst, 'chat:1', 9000)
    onBreak = (s) => void setTimeout(() => s.exit(0), 400)
    const going = mgr.unload(inst.instanceId)
    expect(mgr.localActivity()).toEqual(['a'])
    const b = ready('b')
    await going
    expect(servers).toHaveLength(1)
    await b
    expect(events).toEqual(['spawn a', 'break a', 'spawn b'])
  })

  it('a start that fails leaves no record', async () => {
    mgr = create({
      spawnServer: () => {
        throw new Error('spawn failed')
      }
    })
    await expect(ready('a')).rejects.toThrow('spawn failed')
    await cache.idle()
    expect(index().runs).toEqual({})
  })

  it('a server that crashes has what it wrote tagged', async () => {
    const inst = await ready('a')
    await ask(inst, 'chat:1', 9000)
    writeFileSync(join(servers[0].cacheDir!, name(1)), 'chat text')
    servers[0].exit(3)
    await cache.idle()
    expect(Object.values(index().files)).toEqual([['chat:1']])
  })

  it('the owner is on disk before trackPrompt lets the request go', async () => {
    const inst = await ready('a')
    await mgr.trackPrompt(inst.instanceId, 'chat:1')
    expect(index().runs[inst.instanceId].owners).toEqual(['chat:1'])
  })

  describe('when the app quits', () => {
    it('closes every model with long chats at once, kills the others, and starts nothing more', async () => {
      const a = await ready('a')
      const b = await ready('b', '--seed 1')
      await ready('c', '--seed 2')
      await ask(a, 'chat:1', 9000)
      await ask(b, 'chat:2', 9000)
      const quitting = mgr.closeForQuit()
      expect(events.slice(3)).toEqual(['break a', 'break b', 'kill c'])
      await expect(mgr.load('d', null)).rejects.toThrow('The app is closing.')
      expect(mgr.closeForQuit()).toBe(quitting)
      await quitting
      expect(events.slice(3)).toEqual(['break a', 'break b', 'kill c'])
      expect(mgr.list()).toEqual([])
      // Everything is on record before the app goes on to end.
      expect(index().runs).toEqual({})
      expect(Object.values(index().files).sort()).toEqual([['chat:1'], ['chat:2']])
      await expect(mgr.load('e', null)).rejects.toThrow('The app is closing.')
    })

    it('what is saved then is still there after the next start, also with a second model in the same folder', async () => {
      const a = await ready('a')
      await ready('b')
      expect(servers[0].cacheDir).toBe(servers[1].cacheDir)
      await ask(a, 'chat:1', 9000)
      await mgr.closeForQuit()
      mgr.killAllSync()
      const next = makeCache()
      await next.init()
      expect(await next.usage()).toMatchObject({ files: 1 })
      expect(Object.values(index().files)).toEqual([['chat:1']])
    })

    it('waits for the files of a model unloaded just before to be recorded', async () => {
      let slow = false
      cache = makeCache({ writeIndex: async (p, d) => { if (slow) await new Promise((r) => setTimeout(r, 100)); await writeJsonAtomic(p, d) } })
      mgr = create()
      const inst = await ready('a')
      await ask(inst, 'chat:1', 9000)
      slow = true
      await mgr.unload(inst.instanceId)
      expect(mgr.list()).toEqual([])
      await mgr.closeForQuit()
      expect(index().runs).toEqual({})
      expect(Object.values(index().files)).toEqual([['chat:1']])
    })

    it('a model that takes too long is killed, and what it had saved by then is recorded', async () => {
      onBreak = (s) => writeFileSync(join(s.cacheDir!, name(1)), 'chat text')
      mgr = create({ quitCloseMs: 300, closeWaitMs: [30_000, 30_000] })
      const inst = await ready('a')
      await ask(inst, 'chat:1', 9000)
      await mgr.closeForQuit()
      expect(events).toEqual(['spawn a', 'break a', 'kill a'])
      expect(index().runs).toEqual({})
      expect(Object.values(index().files)).toEqual([['chat:1']])
    })

    it('a load being prepared at that moment starts no server', async () => {
      let go: ((v: { code: number; output: string }) => void) | undefined
      cache = makeCache({ capture: () => new Promise((r) => (go = r)) })
      mgr = create()
      const loading = mgr.load('a', null)
      loading.catch(() => undefined)
      await vi.waitFor(() => expect(go).toBeTypeOf('function'))
      await mgr.closeForQuit()
      go!({ code: 0, output: HELP })
      await expect(loading).rejects.toThrow('The app is closing.')
      expect(servers).toEqual([])
      await cache.idle()
      expect(index().runs).toEqual({})
    })

    it('joins an unload already under way, without a second break', async () => {
      const inst = await ready('a')
      await ask(inst, 'chat:1', 9000)
      const going = mgr.unload(inst.instanceId)
      await mgr.closeForQuit()
      expect(servers[0].gone).toBe(true)
      await going
      expect(events).toEqual(['spawn a', 'break a'])
    })

    it('waits no longer than its limit', async () => {
      onBreak = () => undefined
      // Not even the kill works.
      mgr = create({ quitCloseMs: 60, closeWaitMs: [30_000, 30_000], killProcess: () => undefined })
      const inst = await ready('a')
      await ask(inst, 'chat:1', 9000)
      const t0 = Date.now()
      await mgr.closeForQuit()
      expect(Date.now() - t0).toBeLessThan(10_000)
      expect(servers[0].gone).toBe(false)
    })

    it('a model without a disk cache is left to the kill that follows', async () => {
      await mgr.load('a', null, undefined, undefined, { noDiskCache: true })
      await mgr.closeForQuit()
      expect(events).toEqual(['spawn a'])
      expect(mgr.list()).toHaveLength(1)
    })
  })
})
