import { promises as fsp } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS, type OwnServerSettings } from '@shared/types'
import { buildServerArgs } from '../src/main/server/launch'
import { OwnServer } from '../src/main/server/ownServer'
import { SettingsStore } from '../src/main/settings'
import { comfyCommandLine, FakeProcessTable, FakeServerProcess, MemServerFiles } from './fixtures/fakeServer'

const PORT = 8288
const BASE = 'C:\\b\\comfy'
const OUR_ARGV = ['main.py', '--base-directory', BASE, '--port', String(PORT)]

function harness() {
  const procs: FakeServerProcess[] = []
  const table = new FakeProcessTable()
  const files = new MemServerFiles()
  const live = { settings: { ...DEFAULT_SETTINGS.ownServer, baseDir: BASE, stopTimeoutSec: 1 } as OwnServerSettings }
  const signalled: number[] = []
  const server = new OwnServer({
    settings: () => live.settings,
    probe: async () => ({ argv: OUR_ARGV, devices: ['cpu'] }),
    startProcess: (launch) => {
      const p = new FakeServerProcess(launch)
      procs.push(p)
      return p
    },
    queryProcess: table.query,
    sendCtrlC: async (pid) => {
      signalled.push(pid)
      return 0
    },
    killTree: async (pid) => {
      signalled.push(pid)
      return true
    },
    files
  })
  return { server, procs, table, files, live, signalled }
}

beforeEach(() => {
  vi.useFakeTimers()
})
afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe('B1 stop during preflight', () => {
  it('a stop() after the ticket was taken cancels the start; nothing is spawned', async () => {
    const h = harness()
    const ticket = h.server.beginStart() // what the IPC entry does before the checks
    await vi.advanceTimersByTimeAsync(50) // preflight running
    const sp = h.server.stop() // Stop or quit while it runs
    const st = await h.server.start(PORT, ticket) // preflight ends, start is called
    await sp
    expect(h.procs).toHaveLength(0)
    expect(st.status).toBe('stopped')
    expect(h.server.state().status).toBe('stopped')
  })
})

describe('B2 settings changed during preflight', () => {
  it('refuses to launch settings that were not the ones checked', async () => {
    const h = harness()
    const checked = h.live.settings
    h.live.settings = { ...checked, extraArgs: '--something-new' }
    const p = h.server.start(PORT, h.server.beginStart(), checked)
    const done = p.then(
      () => 'ok',
      (e: Error) => e.message
    )
    await vi.advanceTimersByTimeAsync(100)
    // doStart throws inside the queue; start() reports it as an error state or rejection, but never spawns.
    const r = await done
    expect(h.procs).toHaveLength(0)
    expect(r === 'ok' ? h.server.state().error : r).toContain('settings changed while they were checked')
  })
})

describe('B3 own yaml name', () => {
  it('does not write ComfyUI\'s extra_model_paths.yaml', () => {
    const l = buildServerArgs({ ...DEFAULT_SETTINGS.ownServer, baseDir: BASE, loadCustomNodes: true }, PORT)
    const cfg = l.args[l.args.indexOf('--extra-model-paths-config') + 1]
    expect(cfg).toBe(`${BASE}\\rulz_extra_model_paths.yaml`)
    expect(l.args.some((a) => /(^|\\)extra_model_paths\.yaml$/.test(a))).toBe(false)
  })
})

describe('B5 a failed Windows query is not "gone"', () => {
  it('a leftover that cannot be checked keeps its record and is never signalled', async () => {
    const h = harness()
    const rec = { pid: 777, creationDate: '2026-12-19T08:00:00.0000000Z', port: PORT, baseDir: BASE }
    h.files.records.set(BASE, rec)
    h.table.add(777, rec.creationDate, comfyCommandLine(BASE, PORT))
    h.table.broken = 'powershell.exe failed'
    const p = h.server.start(PORT)
    await vi.advanceTimersByTimeAsync(0)
    h.procs[0].announce(42)
    await vi.advanceTimersByTimeAsync(600)
    expect((await p).status).toBe('running')
    expect(h.signalled).toEqual([])
    // server.json could not be rewritten for the new server either (its creation date is unknown), so the old one stays.
    expect(h.files.records.get(BASE)).toEqual(rec)
  })

  it('a stop the host cannot confirm keeps the record and reports an error', async () => {
    const h = harness()
    const p = h.server.start(PORT)
    await vi.advanceTimersByTimeAsync(0)
    h.table.add(42, '2026-12-20T10:00:00.0000000Z', comfyCommandLine(BASE, PORT))
    h.procs[0].announce(42)
    await vi.advanceTimersByTimeAsync(600)
    expect((await p).status).toBe('running')
    h.procs[0].stopEnds = 'never'
    const sp = h.server.stop()
    await vi.advanceTimersByTimeAsync(10000)
    const st = await sp
    expect(st.status).toBe('error')
    expect(h.files.records.has(BASE)).toBe(true)
  })
})

describe('B6 unreadable settings file is not overwritten', () => {
  it('keeps the file when it could not be read, and still updates memory', async () => {
    vi.useRealTimers()
    const dir = await fsp.mkdtemp(join(tmpdir(), 'rulz-settings-'))
    const file = join(dir, 'settings.json')
    const original = JSON.stringify({ theme: 'light' })
    await fsp.writeFile(file, original, 'utf8')
    const spy = vi.spyOn(fsp, 'readFile').mockRejectedValueOnce(Object.assign(new Error('denied'), { code: 'EACCES' }))
    const store = new SettingsStore(file)
    await store.load()
    spy.mockRestore()
    const next = await store.set({ theme: 'dark' })
    expect(next.theme).toBe('dark')
    expect(await fsp.readFile(file, 'utf8')).toBe(original)
    await fsp.rm(dir, { recursive: true, force: true })
  })

  it('a missing file still gets written', async () => {
    vi.useRealTimers()
    const dir = await fsp.mkdtemp(join(tmpdir(), 'rulz-settings-'))
    const file = join(dir, 'settings.json')
    const store = new SettingsStore(file)
    await store.load()
    await store.set({ theme: 'light' })
    expect(JSON.parse(await fsp.readFile(file, 'utf8')).theme).toBe('light')
    await fsp.rm(dir, { recursive: true, force: true })
  })
})
