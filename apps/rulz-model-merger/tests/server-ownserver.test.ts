import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS, type OwnServerSettings, type ServerState } from '@shared/types'
import { deviceIsCard, OwnServer } from '../src/main/server/ownServer'
import type { ServerRecord } from '../src/main/server/serverRecord'
import { comfyCommandLine, FakeProcessTable, FakeServerProcess, MemServerFiles } from './fixtures/fakeServer'

const PORT = 8288
const BASE = 'C:\\b\\comfy'
const OUR_ARGV = ['C:\\ai\\ComfyUI\\main.py', '--base-directory', BASE, '--port', String(PORT), '--listen', '127.0.0.1']
const CREATED = '2026-12-20T10:00:00.0000000Z'

interface Opts {
  probe?: (n: number) => { argv: string[]; devices?: string[] } | null
  settings?: Partial<OwnServerSettings>
  readyTimeoutMs?: number
  /** Ctrl+C to a leftover server ends it. */
  staleObeysCtrlC?: boolean
  /** taskkill of a leftover server ends it. */
  staleObeysKill?: boolean
  beforeStart?: (baseDir: string) => Promise<void>
  /** Runs before each answer of Windows' process table (the n-th query, from 1): lets a test change the table. */
  beforeQuery?: (pid: number, n: number, table: FakeProcessTable) => void
}

function harness(opts: Opts = {}) {
  const live = { settings: { ...DEFAULT_SETTINGS.ownServer, baseDir: BASE, stopTimeoutSec: 1, ...opts.settings } as OwnServerSettings }
  const procs: FakeServerProcess[] = []
  const table = new FakeProcessTable()
  const files = new MemServerFiles()
  const ctrlC: number[] = []
  const ctrlCCreated: string[] = []
  const killed: number[] = []
  let n = 0
  let queries = 0
  const server = new OwnServer({
    settings: () => live.settings,
    probe: async () => {
      const r = opts.probe?.(++n) ?? null
      return r ? { argv: r.argv, devices: r.devices ?? ['cpu'] } : null
    },
    startProcess: (launch) => {
      const p = new FakeServerProcess(launch)
      procs.push(p)
      return p
    },
    queryProcess: (pid) => {
      opts.beforeQuery?.(pid, ++queries, table)
      return table.query(pid)
    },
    sendCtrlC: async (pid, created) => {
      ctrlC.push(pid)
      ctrlCCreated.push(created)
      if (opts.staleObeysCtrlC ?? true) table.remove(pid)
      return 0
    },
    killTree: async (pid) => {
      killed.push(pid)
      if (opts.staleObeysKill ?? true) table.remove(pid)
      return true
    },
    files,
    beforeStart: opts.beforeStart,
    readyTimeoutMs: opts.readyTimeoutMs
  })
  const states: ServerState[] = []
  server.on('state', (s: ServerState) => states.push(s))
  const proc = (): FakeServerProcess => procs[procs.length - 1]
  /** winhost announces ComfyUI's process, and Windows lists it. */
  const boot = (pid = 42, text = 'starting\n'): void => {
    table.add(pid, CREATED, comfyCommandLine(BASE, PORT))
    proc().announce(pid)
    if (text) proc().say(text)
  }
  /** A server.json of an earlier session, and (optionally) its process still running. */
  const leftover = (rec: Partial<ServerRecord> = {}, commandLine?: string | null): ServerRecord => {
    const r: ServerRecord = { pid: 777, creationDate: '2026-12-19T08:00:00.0000000Z', port: PORT, baseDir: BASE, ...rec }
    files.records.set(BASE, r)
    if (commandLine !== null) table.add(r.pid, r.creationDate, commandLine ?? comfyCommandLine(r.baseDir, r.port))
    return r
  }
  return { server, procs, proc, table, files, ctrlC, ctrlCCreated, killed, live, states, boot, leftover }
}

const tick = async (ms: number): Promise<void> => {
  await vi.advanceTimersByTimeAsync(ms)
}

beforeEach(() => {
  vi.useFakeTimers()
})
afterEach(() => {
  vi.useRealTimers()
})

describe('OwnServer start', () => {
  it('goes stopped -> starting -> running when our own server answers', async () => {
    const h = harness({ probe: (n) => (n >= 3 ? { argv: OUR_ARGV } : null) })
    expect(h.server.state().status).toBe('stopped')
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(2000)
    const st = await p
    expect(st.status).toBe('running')
    expect(st.pid).toBe(42)
    expect(st.port).toBe(PORT)
    expect(st.url).toBe('http://127.0.0.1:8288')
    expect(st.startedAt).not.toBeNull()
    expect(h.states.map((s) => s.status)).toEqual(['starting', 'starting', 'running'])
    expect(h.proc().launch.env.CUDA_DEVICE_ORDER).toBe('PCI_BUS_ID')
    expect(h.proc().launch.env.CUDA_VISIBLE_DEVICES).toBe('-1')
    expect(h.proc().launch.args).toContain('--cpu')
    expect(h.server.logTail()).toContain('starting')
    expect(h.server.record()).toEqual({ baseDir: BASE, pid: 42 })
    await expect(h.server.start(8289)).rejects.toThrow()
  })

  it('tidies up once a leftover server is gone and before its own process runs; a failure there does not stop the start', async () => {
    const seen: unknown[] = []
    const h = harness({
      probe: () => ({ argv: OUR_ARGV }),
      beforeStart: async (base) => {
        seen.push([base, h.table.procs.has(777), h.procs.length])
        throw new Error('locked')
      }
    })
    h.leftover()
    const p = h.server.start(PORT)
    await tick(1000)
    h.boot()
    await tick(600)
    expect((await p).status).toBe('running')
    expect(seen).toEqual([[BASE, false, 0]])
  })

  it('writes server.json with the real pid and the creation date Windows reports for it', async () => {
    const h = harness({ probe: () => ({ argv: OUR_ARGV }) })
    const p = h.server.start(PORT)
    await tick(0)
    h.boot(1234)
    await tick(600)
    expect((await p).pid).toBe(1234)
    expect(h.files.records.get(BASE)).toEqual({ pid: 1234, creationDate: CREATED, port: PORT, baseDir: BASE })
    expect(h.files.prepared).toEqual([{ baseDir: BASE, yaml: null }])
  })

  it('writes the extra model paths file only when custom nodes are loaded', async () => {
    const h = harness({ probe: () => ({ argv: OUR_ARGV }), settings: { loadCustomNodes: true } })
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(600)
    await p
    expect(h.files.prepared[0].yaml).toContain("base_path: 'C:\\ai\\ComfyUI'")
    expect(h.proc().launch.args).toContain(`${BASE}\\rulz_extra_model_paths.yaml`)
  })

  it('never starts on port 8188, which belongs to your own ComfyUI', async () => {
    const h = harness({ probe: () => ({ argv: OUR_ARGV }) })
    const st = await h.server.start(8188)
    expect(st.status).toBe('error')
    expect(st.error).toContain('Port 8188 belongs to your own ComfyUI')
    expect(h.procs).toHaveLength(0)
  })

  it('does not accept a server that is not ours (different base directory)', async () => {
    const h = harness({ probe: () => ({ argv: ['main.py', '--base-directory', 'C:\\other', '--port', String(PORT)] }) })
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(10000)
    const st = await p
    expect(st.status).toBe('error')
    expect(st.error).toContain('Another program is already answering on port 8288')
    expect(h.proc().stopCalls).toHaveLength(1) // our own process was stopped again
  })

  it('does not take a base directory that only starts like ours as ours', async () => {
    const h = harness({ probe: () => ({ argv: ['main.py', '--base-directory', 'C:\\b\\comfy-backup', '--port', String(PORT)] }) })
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(10000)
    expect((await p).error).toContain('Another program')
  })

  it('takes the same base directory in another spelling as ours (case, slashes, trailing separator)', async () => {
    const h = harness({ probe: () => ({ argv: ['main.py', '--base-directory', 'c:/B/Comfy/', '--port', String(PORT)] }) })
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(600)
    expect((await p).status).toBe('running')
  })

  it('does not take a server on another port as ours', async () => {
    const h = harness({ probe: () => ({ argv: ['main.py', '--base-directory', BASE, '--port', '9999'] }) })
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(10000)
    expect((await p).status).toBe('error')
  })

  it('accepts the --flag=value forms', async () => {
    const h = harness({ probe: () => ({ argv: ['main.py', `--base-directory=${BASE}`, `--port=${PORT}`] }) })
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(600)
    expect((await p).status).toBe('running')
  })

  it('ends in error with the last log lines when the process exits early, and can start again', async () => {
    const h = harness()
    const p = h.server.start(PORT)
    await tick(0)
    h.proc().sayErr('Traceback\nImportError: boom\n')
    h.proc().exit(1)
    await tick(600)
    const st = await p
    expect(st.status).toBe('error')
    expect(st.error).toContain('exited before it was ready')
    expect(st.error).toContain('ImportError: boom')
    expect(st.pid).toBeNull()
    const p2 = h.server.start(PORT)
    await tick(0)
    expect(h.server.state().status).toBe('starting')
    h.proc().exit(1)
    await tick(600)
    await p2
  })

  it('gives up after the ready timeout, then stops the process (Ctrl+C with the stop wait)', async () => {
    const h = harness({ readyTimeoutMs: 2000 })
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(10000)
    const st = await p
    expect(st.status).toBe('error')
    expect(st.error).toContain('did not answer within 2 s')
    expect(h.proc().stopCalls).toEqual([{ ctrlCTimeoutMs: 1000 }])
    expect(h.files.removed).toEqual([{ baseDir: BASE, pid: 42 }])
  })

  it('turns an unexpected exit while running into an error', async () => {
    const h = harness({ probe: () => ({ argv: OUR_ARGV }) })
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(600)
    await p
    h.proc().sayErr('CUDA out of memory\n')
    h.proc().exit(1)
    const st = h.server.state()
    expect(st.status).toBe('error')
    expect(st.error).toContain('stopped unexpectedly')
    expect(st.error).toContain('CUDA out of memory')
    expect((await h.server.stop()).status).toBe('stopped')
  })
})

describe('OwnServer GPU check', () => {
  const gpu = { device: { kind: 'gpu' as const, index: 1, name: 'NVIDIA GeForce RTX 4060 Ti' } }

  it('runs when ComfyUI uses the chosen card, started with --cuda-device and no inherited CUDA_VISIBLE_DEVICES', async () => {
    const h = harness({ settings: gpu, probe: () => ({ argv: OUR_ARGV, devices: ['cuda:0 NVIDIA GeForce RTX 4060 Ti : cudaMallocAsync'] }) })
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(600)
    expect((await p).status).toBe('running')
    const args = h.proc().launch.args
    expect(args.slice(args.indexOf('--cuda-device'), args.indexOf('--cuda-device') + 2)).toEqual(['--cuda-device', '1'])
    expect(args).not.toContain('--cpu')
    expect('CUDA_VISIBLE_DEVICES' in h.proc().launch.env).toBe(false)
  })

  it('stops the server before anything loads when ComfyUI is on another card', async () => {
    const h = harness({ settings: gpu, probe: () => ({ argv: OUR_ARGV, devices: ['cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync'] }) })
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(600)
    const st = await p
    expect(st.status).toBe('error')
    expect(st.error).toContain('instead of NVIDIA GeForce RTX 4060 Ti')
    expect(h.states.some((s) => s.status === 'running')).toBe(false)
    expect(h.proc().stopCalls).toHaveLength(1)
  })

  it('matches a card name only as a whole name', () => {
    expect(deviceIsCard('cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync', 'NVIDIA GeForce RTX 5060 Ti')).toBe(true)
    expect(deviceIsCard('cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync', 'NVIDIA GeForce RTX 5060')).toBe(false)
    expect(deviceIsCard('cuda:0 nvidia geforce rtx 3090 : native', 'NVIDIA GeForce RTX 3090')).toBe(true)
    expect(deviceIsCard('cpu', 'NVIDIA GeForce RTX 3090')).toBe(false)
    expect(deviceIsCard('cuda:0 NVIDIA GeForce RTX 3090', '')).toBe(false)
  })
})

describe('OwnServer stop', () => {
  async function running(opts: Opts = {}) {
    const h = harness({ probe: () => ({ argv: OUR_ARGV }), ...opts })
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(600)
    expect((await p).status).toBe('running')
    return h
  }

  it('stops with Ctrl+C when the server obeys, and removes the record of that launch', async () => {
    const h = await running()
    const sp = h.server.stop()
    expect(h.server.state().status).toBe('stopping')
    await tick(10)
    expect(await sp).toMatchObject({ status: 'stopped', pid: null, port: null, url: null })
    expect(h.proc().stopCalls).toEqual([{ ctrlCTimeoutMs: 1000 }])
    expect(h.files.records.has(BASE)).toBe(false)
    expect(h.states.map((s) => s.status).slice(-2)).toEqual(['stopping', 'stopped'])
  })

  it('ends it after the stop wait when Ctrl+C is ignored', async () => {
    const h = await running()
    h.proc().stopEnds = 'stdin-closed'
    const sp = h.server.stop()
    await tick(10)
    expect((await sp).status).toBe('stopped')
    expect(h.server.logTail()).toContain('did not stop within 1 s; it was ended')
  })

  it('ends in error and keeps the record when the process cannot be confirmed gone', async () => {
    const h = await running()
    h.proc().stopEnds = 'never'
    const sp = h.server.stop()
    await tick(10000)
    const st = await sp
    expect(st.status).toBe('error')
    expect(st.error).toContain('could not be confirmed stopped')
    expect(h.files.records.has(BASE)).toBe(true)
  })

  it('a second Stop after one that could not be confirmed tries again, and says so while it still cannot', async () => {
    const h = await running({ staleObeysCtrlC: false, staleObeysKill: false })
    h.proc().stopEnds = 'never'
    const stop = async (): Promise<ServerState> => {
      const sp = h.server.stop()
      await tick(10000)
      return sp
    }
    expect((await stop()).status).toBe('error')
    const again = await stop()
    expect(again.status).toBe('error')
    expect(again.error).toContain('could not be confirmed stopped')
    expect(h.proc().stopCalls).toHaveLength(2)
    expect(h.server.isConfirmedStopped()).toBe(false)
    h.proc().stopEnds = 'taskkill'
    expect(await stop()).toMatchObject({ status: 'stopped', error: null })
    expect(h.proc().exited).toBe(true)
    expect(h.server.isConfirmedStopped()).toBe(true)
    expect(h.files.records.has(BASE)).toBe(false)
  })

  it('a server without a server.json that could not be confirmed stopped is ended through its own process host', async () => {
    const h = harness()
    const p = h.server.start(PORT)
    await tick(0)
    h.proc().stopEnds = 'never'
    const sp = h.server.stop()
    await tick(1000)
    expect((await sp).error).not.toContain('the next start cleans it up')
    await p
    const c1 = h.server.confirmStopped()
    await tick(1000)
    expect(await c1).toBe(false)
    h.proc().stopEnds = 'stdin-closed'
    const c2 = h.server.confirmStopped()
    await tick(1000)
    expect(await c2).toBe(true)
    expect(h.proc().stopCalls).toHaveLength(3)
    // Never by a process number.
    expect([h.ctrlC, h.killed, h.table.queries]).toEqual([[], [], []])
    expect(h.server.state().status).toBe('stopped')
  })

  it('so is one that Windows cannot be asked about', async () => {
    const h = await running()
    h.proc().stopEnds = 'never'
    const sp = h.server.stop()
    await tick(10000)
    await sp
    h.table.broken = 'PowerShell did not start'
    h.proc().stopEnds = 'taskkill'
    const c = h.server.confirmStopped()
    await tick(10000)
    expect(await c).toBe(true)
    expect([h.ctrlC, h.killed]).toEqual([[], []])
  })

  it('uses the launch record, not the current settings, to stop', async () => {
    const h = await running()
    h.live.settings = { ...h.live.settings, baseDir: 'D:\\somewhere\\else', stopTimeoutSec: 99 }
    const sp = h.server.stop()
    await tick(10)
    await sp
    expect(h.proc().stopCalls).toEqual([{ ctrlCTimeoutMs: 1000 }])
    expect(h.files.removed).toEqual([{ baseDir: BASE, pid: 42 }])
  })

  it('before the pid is known: stops the process through its host', async () => {
    const h = harness()
    const p = h.server.start(PORT)
    await tick(0)
    const sp = h.server.stop()
    await tick(1000)
    expect((await sp).status).toBe('stopped')
    expect(h.proc().stopCalls).toHaveLength(1)
    expect(h.proc().exited).toBe(true)
    expect((await p).status).toBe('stopped')
  })

  it('stops a start that is still in the stale check, and never spawns', async () => {
    const h = harness({ staleObeysCtrlC: false, staleObeysKill: false })
    h.leftover()
    const p = h.server.start(PORT)
    await tick(100)
    const sp = h.server.stop()
    await tick(3000)
    expect((await sp).status).toBe('stopped')
    expect((await p).status).toBe('stopped')
    expect(h.procs).toHaveLength(0)
  })

  it('stops a start that has not even begun the stale check', async () => {
    const h = harness()
    const p = h.server.start(PORT)
    const sp = h.server.stop()
    await tick(10)
    await sp
    expect((await p).status).toBe('stopped')
    expect(h.procs).toHaveLength(0)
  })

  it('cancels a start that is polling for readiness and then stops what was launched', async () => {
    const h = harness()
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(1200)
    const sp = h.server.stop()
    await tick(1200)
    expect((await sp).status).toBe('stopped')
    expect((await p).status).toBe('stopped')
    expect(h.proc().stopCalls).toHaveLength(1)
    expect(h.server.state().error).toBeNull()
  })

  it('dispose waits for an in-flight start and ends stopped', async () => {
    const h = harness()
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    h.proc().stopTakesMs = 1000
    let done = false
    const d = h.server.dispose().then(() => {
      done = true
    })
    expect(done).toBe(false)
    await tick(2000)
    await d
    expect(h.server.state().status).toBe('stopped')
    expect((await p).status).toBe('stopped')
  })

  it('dispose stops a running server', async () => {
    const h = await running()
    const d = h.server.dispose()
    await tick(10)
    await d
    expect(h.server.state().status).toBe('stopped')
    expect(h.proc().stopCalls).toHaveLength(1)
  })

  it('late events of an old launch cannot change the state of a newer one', async () => {
    const h = await running()
    const first = h.proc()
    first.stopEnds = 'never'
    const sp = h.server.stop()
    await tick(10)
    expect((await sp).status).toBe('error')

    const p2 = h.server.start(PORT)
    await tick(0)
    h.boot(43)
    await tick(600)
    expect((await p2).status).toBe('running')
    expect(h.server.state().pid).toBe(43)

    first.announce(1)
    first.exit(1) // late exit of the first launch
    expect(h.server.state()).toMatchObject({ status: 'running', pid: 43, error: null })
  })
})

describe('stale own process', () => {
  it('stops a leftover process of this app with Ctrl+C, identified by pid, creation date and command line, and then starts', async () => {
    const h = harness({ probe: () => ({ argv: OUR_ARGV }) })
    h.leftover()
    const p = h.server.start(PORT)
    await tick(1000)
    h.boot()
    await tick(600)
    expect((await p).status).toBe('running')
    expect(h.ctrlC).toEqual([777])
    // The Ctrl+C carries the recorded creation date: ctrlc.py refuses a process number that passed on.
    expect(h.ctrlCCreated).toEqual(['2026-12-19T08:00:00.0000000Z'])
    expect(h.killed).toEqual([])
    expect(h.server.logTail()).toContain('leftover server of this app (pid 777)')
    expect(h.procs).toHaveLength(1)
    expect(h.files.records.get(BASE)?.pid).toBe(42)
  })

  it('asks Windows again right before the Ctrl+C: a process number that passed to another program in between gets nothing', async () => {
    const h = harness({
      probe: () => ({ argv: OUR_ARGV }),
      // Query 1 identifies the leftover; by query 2 (right before the Ctrl+C) it ended and its number is someone else's.
      beforeQuery: (pid, n, table) => {
        if (pid === 777 && n === 2) table.add(777, '2026-12-21T09:00:00.0000000Z', comfyCommandLine(BASE, PORT))
      }
    })
    h.leftover()
    const p = h.server.start(PORT)
    await tick(1000)
    h.boot()
    await tick(600)
    expect((await p).status).toBe('running')
    expect(h.ctrlC).toEqual([])
    expect(h.killed).toEqual([])
  })

  it('ends it when it ignores Ctrl+C', async () => {
    const h = harness({ probe: () => ({ argv: OUR_ARGV }), staleObeysCtrlC: false })
    h.leftover()
    const p = h.server.start(PORT)
    await tick(5000)
    h.boot()
    await tick(600)
    expect((await p).status).toBe('running')
    expect(h.ctrlC).toEqual([777])
    expect(h.killed).toEqual([777])
  })

  it('refuses to start when the leftover will not die', async () => {
    const h = harness({ staleObeysCtrlC: false, staleObeysKill: false })
    h.leftover()
    const p = h.server.start(PORT)
    await tick(20000)
    const st = await p
    expect(st.status).toBe('error')
    expect(st.error).toContain('would not stop')
    expect(h.procs).toHaveLength(0)
  })

  it('leaves everything alone when there is no stale process', async () => {
    const h = harness({ probe: () => ({ argv: OUR_ARGV }) })
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(600)
    await p
    expect(h.ctrlC).toEqual([])
    expect(h.killed).toEqual([])
  })

  it('forgets a record whose process is gone', async () => {
    const h = harness({ probe: () => ({ argv: OUR_ARGV }) })
    h.leftover({}, null)
    const p = h.server.start(PORT)
    await tick(0)
    h.boot()
    await tick(600)
    await p
    expect(h.ctrlC).toEqual([])
    expect(h.files.removed[0]).toEqual({ baseDir: BASE, pid: 777 })
  })

  const leftAlone: Array<[string, Partial<ServerRecord>, string | undefined, string]> = [
    ['the pid now belongs to another program (other creation date)', {}, undefined, 'date'],
    ['the process is not running main.py', {}, '"C:\\Python312\\python.exe" "C:\\tools\\other.py" --base-directory "C:\\b\\comfy" --port 8288', ''],
    ['the process uses another base folder', {}, comfyCommandLine('C:\\b\\comfy-backup', PORT), ''],
    ['the process uses another port', {}, comfyCommandLine(BASE, 9999), ''],
    ['the record names port 8188', { port: 8188 }, comfyCommandLine(BASE, 8188), ''],
    ['the record is for another base folder', { baseDir: 'C:\\x' }, comfyCommandLine(BASE, PORT), '']
  ]
  for (const [what, rec, cmd, kind] of leftAlone) {
    it(`never stops a process when ${what}`, async () => {
      const h = harness({ probe: () => ({ argv: OUR_ARGV }) })
      const r = h.leftover(rec, cmd)
      if (kind === 'date') h.table.add(r.pid, '2026-12-20T09:00:00.0000000Z', comfyCommandLine(BASE, PORT))
      const p = h.server.start(PORT)
      await tick(0)
      h.boot()
      await tick(600)
      expect((await p).status).toBe('running')
      expect(h.ctrlC).toEqual([])
      expect(h.killed).toEqual([])
    })
  }

  it('leaves a leftover alone when Windows cannot be asked (PowerShell failed), and still starts', async () => {
    const h = harness({ probe: () => ({ argv: OUR_ARGV }) })
    h.leftover()
    h.table.broken = 'powershell.exe did not run'
    const p = h.server.start(PORT)
    await tick(0)
    h.table.broken = null
    h.boot()
    await tick(600)
    expect((await p).status).toBe('running')
    expect(h.ctrlC).toEqual([])
    expect(h.killed).toEqual([])
    expect(h.server.logTail()).toContain('it is left alone')
  })
})

describe('log', () => {
  it('keeps only the last 2000 lines and keeps \\r progress updates intact', async () => {
    const h = harness()
    const logs: string[] = []
    h.server.on('log', (c: string) => logs.push(c))
    const p = h.server.start(PORT)
    await tick(0)
    h.proc().say(Array.from({ length: 2500 }, (_, i) => `line ${i}`).join('\n') + '\n')
    h.proc().say('progress 10%\rprogress 50%\r')
    const tail = h.server.logTail()
    expect(tail).toContain('line 2499')
    expect(tail).not.toContain('line 100\n')
    expect(tail.split('\n').length).toBeLessThanOrEqual(2001)
    expect(tail.endsWith('progress 10%\rprogress 50%\r')).toBe(true)
    expect(logs.join('')).toContain('progress 10%\rprogress 50%\r')
    h.proc().exit(0)
    await tick(600)
    await p
  })

  it('strips NUL bytes', async () => {
    const h = harness()
    const p = h.server.start(PORT)
    await tick(0)
    h.proc().say('a\0b\0c\n')
    expect(h.server.logTail()).toContain('abc')
    h.proc().exit(0)
    await tick(600)
    await p
  })
})
