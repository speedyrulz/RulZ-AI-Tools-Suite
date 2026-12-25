// Desktop apps being tried out, left behind by a crash: stopped at the next start, and never anything else.
import { spawn, type ChildProcess } from 'node:child_process'
import { mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { ChildPids, killProcesses, killScript, listProcesses, ownProcesses, parseProcessList, type ProcessInfo } from '../src/main/agent/childPids'

const T = 1_700_000_000_000
const APP = process.platform === 'win32' ? 'C:\\coding\\My App\\node_modules\\electron\\dist\\electron.exe' : '/coding/My App/node_modules/electron/dist/electron'
const proc = (pid: number, ppid: number, started: number, program = APP, command = ''): ProcessInfo => ({ pid, ppid, started, program, command })
const started: ChildProcess[] = []
const dirs: string[] = []
const newFile = (content: unknown): string => {
  const dir = mkdtempSync(join(tmpdir(), 'rulz-pids-'))
  dirs.push(dir)
  writeFileSync(join(dir, 'child-pids.json'), JSON.stringify(content))
  return join(dir, 'child-pids.json')
}
/** Runs init with stand-ins; what it would have ended. */
async function init(records: unknown, running: ProcessInfo[] | null, shells = new Map<number, number>()): Promise<{ shells: number[]; apps: number[]; result: number[]; file: string }> {
  const file = newFile(records)
  const out = { shells: [] as number[], apps: [] as number[] }
  const result = await new ChildPids().init(file, (pid) => out.shells.push(pid), () => shells, async () => running, async (list) => void out.apps.push(...list.map((p) => p.pid)))
  return { ...out, result, file }
}
const gone = async (child: ChildProcess): Promise<boolean> => {
  for (let i = 0; i < 100 && child.exitCode === null && child.signalCode === null; i++) await new Promise((r) => setTimeout(r, 50))
  return child.exitCode !== null || child.signalCode !== null
}
const sleeper = (): ChildProcess => {
  const child = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], { stdio: 'ignore' })
  started.push(child)
  return child
}

afterEach(() => {
  for (const c of started.splice(0)) c.kill('SIGKILL')
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})

describe('a tried-out app left behind by a crash', () => {
  it('is stopped with what it started when id, start time and program all match', async () => {
    const r = await init([{ pid: 10, at: T, program: APP }], [proc(10, 4, T - 50), proc(11, 10, T + 100), proc(12, 11, T + 200, '/bin/other'), proc(13, 4, T)])
    expect(r.apps).toEqual([10, 11, 12])
    expect(r.result).toEqual([10])
    expect(JSON.parse(readFileSync(r.file, 'utf8'))).toEqual([])
  })

  it("never stops the owner's own copy, a reused id, or another program with the id", async () => {
    // The owner's copy runs the same file under another id.
    expect((await init([{ pid: 10, at: T, program: APP }], [proc(20, 4, T)])).apps).toEqual([])
    // The owner started it later, and Windows gave it the old id.
    expect((await init([{ pid: 10, at: T, program: APP }], [proc(10, 4, T + 60_000)])).apps).toEqual([])
    expect((await init([{ pid: 10, at: T, program: APP }], [proc(10, 4, T, APP + '2')])).apps).toEqual([])
    // The system doesn't say which program it is.
    expect((await init([{ pid: 10, at: T, program: APP }], [proc(10, 4, T, '')])).apps).toEqual([])
    // A record that can't be checked in full is not acted on, and never taken for a PowerShell.
    const shells = new Map([[10, T]])
    for (const record of [{ pid: 10, program: APP }, { pid: 10, at: T, program: '' }, { pid: 10, at: T, program: 5 }]) {
      const r = await init([record], [proc(10, 4, T)], shells)
      expect([r.apps, r.shells]).toEqual([[], []])
    }
    expect((await init([{ pid: 10, at: T, program: APP }], [], shells)).shells).toEqual([])
  })

  it('old records keep working beside new ones, and a list that failed keeps the record', async () => {
    const shells = new Map([[1, T], [2, T + 3_600_000], [3, T]])
    const r = await init([{ pid: 1, at: T }, { pid: 2, at: T }, 3, { pid: 10, at: T, program: APP }], [proc(10, 4, T), proc(1, 4, T)], shells)
    expect([r.shells, r.apps, r.result]).toEqual([[1, 3], [10], [1, 3, 10]])
    const failed = await init([{ pid: 10, at: T, program: APP }], null)
    expect(failed.apps).toEqual([])
    expect(JSON.parse(readFileSync(failed.file, 'utf8'))).toEqual([{ pid: 10, at: T, program: APP }])
  })

  it('records a real app and stops it at the next start, but not a second copy of the same program', async () => {
    const file = newFile([])
    const first = new ChildPids()
    await first.init(file)
    const app = sleeper()
    const own = sleeper()
    first.addApp(app.pid, realpathSync.native(process.execPath))
    for (let i = 0; i < 100 && !readFileSync(file, 'utf8').includes('program'); i++) await new Promise((r) => setTimeout(r, 50))
    expect(await new ChildPids().init(file)).toEqual([app.pid])
    expect(await gone(app)).toBe(true)
    expect(own.exitCode ?? own.signalCode).toBeNull()
  }, 90_000)
})

describe('which processes are ours', () => {
  it('follows parents, also past one that is gone, and never a reused id', () => {
    const known = [{ pid: 10, started: T, ended: T + 5000 }]
    const list = [
      proc(11, 10, T + 100), // started by it, which is gone now
      proc(12, 11, T + 200),
      proc(13, 10, T + 9000), // started after it was gone: another program had the id then
      proc(14, 13, T + 9100),
      proc(15, 1, T)
    ]
    expect(ownProcesses(list, known).map((p) => p.pid)).toEqual([11, 12])
    // The id belongs to a stranger now; what it starts is not ours.
    expect(ownProcesses([proc(10, 4, T + 60_000), proc(16, 10, T + 61_000)], known)).toEqual([])
    // A program older than its "parent": the parent's id was reused, so they have nothing to do with each other.
    expect(ownProcesses([proc(10, 4, T), proc(17, 10, T - 60_000)], [{ pid: 10, started: T }]).map((p) => p.pid)).toEqual([10])
    // Two that name each other as parent end the search.
    expect(ownProcesses([proc(20, 21, T), proc(21, 20, T)], [])).toEqual([])
    // Never this program itself.
    expect(ownProcesses([proc(process.pid, 10, T + 1)], known, () => true)).toEqual([])
  })

  it('reads the Windows list', () => {
    expect(parseProcessList('10\t4\t1700000000000\tC:\\a b\\x.exe\t"C:\\a b\\x.exe" --y\r\n0\t0\t5\t\t\r\nnoise\n')).toEqual([
      { pid: 10, ppid: 4, started: T, program: 'C:\\a b\\x.exe', command: '"C:\\a b\\x.exe" --y' },
      { pid: 0, ppid: 0, started: 5, program: '', command: '' }
    ])
  })

  it('lists real processes, and ends one only when its start time fits', async () => {
    const child = sleeper()
    const list = await listProcesses()
    const me = list?.find((p) => p.pid === child.pid)
    expect(me).toMatchObject({ ppid: process.pid, program: expect.stringMatching(/node/i), command: expect.stringContaining('setInterval') })
    expect(Math.abs(me!.started - Date.now())).toBeLessThan(30_000)
    await killProcesses([{ pid: me!.pid, started: me!.started - 60_000 }])
    await new Promise((r) => setTimeout(r, 300))
    expect(child.exitCode ?? child.signalCode).toBeNull()
    await killProcesses([me!])
    expect(await gone(child)).toBe(true)
  }, 90_000)

  it('puts only numbers in the PowerShell that ends processes', () => {
    expect(killScript([{ pid: 1.5, started: T }, { pid: 'x' as unknown as number, started: T }])).toContain(`'1:${T},NaN:${T}'`)
  })
})
