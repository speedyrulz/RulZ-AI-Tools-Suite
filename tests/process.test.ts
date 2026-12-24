import { spawn, type ChildProcess } from 'node:child_process'
import { copyFile, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { trayNames, type ActItem, type ActOutcome, type ProcLink, type TrayNames } from '@shared/running'
import {
  actOnProcesses,
  capture,
  killTreeAndWait,
  listingScript,
  listProcessesIn,
  listTreeRows,
  parseTreeRows,
  pidsBelow,
  powershell,
  powershellCode,
  probeTrays,
  programsRunningFrom,
  psString,
  quoteCmdArg,
  runCommand,
  signalTray,
  spawnArgs,
  TRAY_PROBE_SCRIPT,
  TREE_LIST_TIMEOUT_MS
} from '../src/main/process'

describe.runIf(process.platform === 'win32')('programsRunningFrom', () => {
  it('sees the test runner itself', async () => {
    const own = process.execPath
    const folder = own.slice(0, own.lastIndexOf('\\'))
    const name = own.slice(own.lastIndexOf('\\') + 1)
    expect(await programsRunningFrom(folder)).toContain(name)
  }, 30000)
})

describe('cmd.exe command lines', () => {
  it("quotes cmd.exe's special characters, which CommandLineToArgvW doesn't need quoted", () => {
    expect(quoteCmdArg('D:\\R&D\\run.bat')).toBe('"D:\\R&D\\run.bat"')
    expect(quoteCmdArg('a|b')).toBe('"a|b"')
    expect(quoteCmdArg('plain')).toBe('plain')
    expect(quoteCmdArg('C:\\with space\\x.bat')).toBe('"C:\\with space\\x.bat"')
    expect(spawnArgs('D:\\R&D\\run.bat', []).args[3]).toBe('""D:\\R&D\\run.bat""')
  })
})

describe.runIf(process.platform === 'win32')('Windows programs and folders with unusual names', () => {
  let dir = ''
  afterEach(async () => {
    if (dir) await rm(dir, { recursive: true, force: true })
  })

  it('runs a batch file from a folder with & , ; or = in its name', async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-cmd-'))
    // Unquoted, cmd.exe would run "...\R" and then "D\setup.bat", or stop at the separator.
    for (const name of ['R&D', 'a,b', 'a;b', 'a=b']) {
      const folder = join(dir, name)
      await mkdir(folder)
      await writeFile(join(folder, 'setup.bat'), '@echo setup ran\r\n')
      const lines: string[] = []
      const code = await runCommand(['setup.bat'], { cwd: folder, onLine: (l) => lines.push(l) })
      expect(lines, name).toEqual(['setup ran'])
      expect(code, name).toBe(0)
    }
  }, 30_000)

  it('reads PowerShell output as UTF-8, so "José" stays "José"', async () => {
    expect(await powershell("'C:\\Users\\José Ünï'")).toBe('C:\\Users\\José Ünï')
  }, 30_000)

  it('sees a program running from a folder with non-ASCII letters', async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-enc-'))
    const folder = join(dir, 'Jösé Ünï')
    await mkdir(folder)
    await copyFile(join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'PING.EXE'), join(folder, 'rulzping.exe'))
    const child = spawn(join(folder, 'rulzping.exe'), ['-n', '30', '127.0.0.1'], { stdio: 'ignore', windowsHide: true })
    try {
      await new Promise((r) => setTimeout(r, 500))
      expect(await programsRunningFrom(folder)).toEqual(['rulzping.exe'])
    } finally {
      child.kill()
      await new Promise((r) => child.once('exit', r))
    }
  }, 30_000)

  it('keeps a folder name out of the script: typographic quotes and an injected command do nothing', async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-quote-'))
    const quote = String.fromCharCode(0x2019)
    const names = [`it${quote}s here`, `x${quote}; Write-Host pwned; ${quote}`, "it's; Write-Host pwned; 'x"]
    for (const name of names) {
      const folder = join(dir, name)
      await mkdir(folder)
      await copyFile(join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'PING.EXE'), join(folder, 'rulzping.exe'))
      const child = spawn(join(folder, 'rulzping.exe'), ['-n', '30', '127.0.0.1'], { stdio: 'ignore', windowsHide: true })
      try {
        await new Promise((r) => setTimeout(r, 500))
        const procs = await listProcessesIn([folder])
        expect(procs?.map((p) => p.path), name).toEqual([join(folder, 'rulzping.exe')])
        expect(await programsRunningFrom(folder), name).toEqual(['rulzping.exe'])
      } finally {
        child.kill()
        await new Promise((r) => child.once('exit', r))
      }
    }
  }, 60_000)

  it('psString keeps a quoted name one string, whatever quote characters it holds', async () => {
    const quote = String.fromCharCode(0x2018, 0x2019, 0x201a, 0x201b)
    const evil = `a'b${quote}; Write-Output pwned; ${quote}'c`
    expect(await powershell(`Write-Output ${psString(evil)}`)).toBe(evil)
  }, 30_000)

  it('a detailed listing gives the start time, and only the programs inside the folder (nothing it started elsewhere)', async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-detail-'))
    const folder = join(dir, 'app')
    await mkdir(folder)
    const sys = join(process.env.SystemRoot ?? 'C:\\Windows', 'System32')
    await copyFile(join(sys, 'cmd.exe'), join(folder, 'rulzcmd.exe'))
    // rulzcmd.exe (in the folder) starts the real ping.exe (outside it) and waits for it: about 25 seconds, which the
    // ping ends by itself (only the test's own cmd is ended below).
    const child = spawn(join(folder, 'rulzcmd.exe'), ['/c', 'ping', '-n', '25', '127.0.0.1'], { stdio: 'ignore', windowsHide: true })
    try {
      await new Promise((r) => setTimeout(r, 1500))
      const detailed = await listProcessesIn([folder], true)
      expect(detailed?.map((p) => p.pid)).toEqual([child.pid])
      expect(detailed?.[0].created).toMatch(/^\d{4}-\d\d-\d\dT/)
      expect(detailed?.[0].window).toBe(false)
    } finally {
      if (child.exitCode === null) {
        child.kill()
        await new Promise((r) => child.once('exit', r))
      }
    }
  }, 90_000)
})

describe('pidsBelow (what killTreeAndWait waits for)', () => {
  // As measured on GitHub's Windows runner on 2026-12-22: the parent of the PC's own csrss.exe and winlogon.exe had ended,
  // and its id (8164) was handed out again.
  const csrss = { pid: 8176, ppid: 8164, created: '2026-12-22T00:54:32.5455440Z' }
  const winlogon = { pid: 7296, ppid: 8164, created: '2026-12-22T00:54:32.5568800Z' }
  const dwm = { pid: 7252, ppid: 7296, created: '2026-12-22T00:54:32.6192430Z' }
  const pc = [csrss, winlogon, dwm]

  it('leaves out programs older than the process that got the id of their ended parent, and all below them', () => {
    const ping = { pid: 8164, ppid: 6492, created: '2026-12-22T00:56:08.2945430Z' }
    const conhost = { pid: 8132, ppid: 8164, created: '2026-12-22T00:56:08.2990000Z' }
    expect(pidsBelow([...pc, ping, conhost], 8164)).toEqual([8132])
  })
  it('does so at every level: here the child has the id that was handed out again', () => {
    const ping = { pid: 2104, ppid: 6492, created: '2026-12-22T00:56:39.0898190Z' }
    const conhost = { pid: 8164, ppid: 2104, created: '2026-12-22T00:56:39.0940000Z' }
    expect(pidsBelow([...pc, ping, conhost], 2104)).toEqual([8164])
  })
  it('counts every program that cannot be ruled out: the same start time, an unknown one, or a parent that is not listed', () => {
    const at = '2026-12-22T00:56:08.2945430Z'
    const root = { pid: 10, ppid: 1, created: at }
    const same = { pid: 11, ppid: 10, created: at }
    const unknown = { pid: 12, ppid: 10, created: '' }
    const below = { pid: 13, ppid: 12, created: '2026-12-22T00:00:00.0000000Z' }
    expect(pidsBelow([root, same, unknown, below], 10).sort()).toEqual([11, 12, 13])
    expect(pidsBelow([{ ...root, created: '' }, csrss, { ...winlogon, ppid: 10 }], 10)).toEqual([7296])
    expect(pidsBelow(pc, 8164).sort()).toEqual([7252, 7296, 8176])
  })
  it('reads the listing, and takes an empty or odd one as not known', () => {
    expect(parseTreeRows('0,0,\r\n8176,8164,2026-12-22T00:54:32.5455440Z\r\n')).toEqual([{ pid: 0, ppid: 0, created: '' }, csrss])
    expect(parseTreeRows('')).toBeNull()
    expect(parseTreeRows('8176,8164,2026-12-22T00:54:32.5455440Z\r\nsomething else')).toBeNull()
    // Start times compare as text, so one of another length is not taken.
    expect(parseTreeRows('8176,8164,2026-12-22T00:54:32Z')).toBeNull()
  })
})

describe.runIf(process.platform === 'win32')('killTreeAndWait (on programs this test started)', () => {
  const started: ChildProcess[] = []
  const ping = (): ChildProcess => {
    const c = spawn(join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'PING.EXE'), ['-n', '120', '127.0.0.1'], { stdio: 'ignore', windowsHide: true })
    started.push(c)
    return c
  }
  const alive = (c: ChildProcess): boolean => c.exitCode === null && c.signalCode === null
  afterEach(async () => {
    for (const c of started.splice(0)) {
      if (!alive(c)) continue
      const ended = new Promise((r) => c.once('exit', r))
      c.kill()
      await ended
    }
  })
  /** The real listing, with `other` as a program whose parent had the id that `root` has now, started `ms` after it. */
  const listing = (root: ChildProcess, other: ChildProcess, ms: number) => async (): Promise<ProcLink[] | null> => {
    const rows = await listTreeRows()
    const at = Date.parse(rows?.find((r) => r.pid === root.pid)?.created ?? '')
    const created = new Date(at + ms).toISOString().replace('Z', '0000Z')
    return rows && rows.map((r) => (r.pid === other.pid ? { ...r, ppid: root.pid!, created } : r))
  }

  it('says a tree is gone while an older program with the same parent id runs on, untouched', async () => {
    const other = ping()
    const root = ping()
    await new Promise((r) => setTimeout(r, 200))
    expect(await killTreeAndWait(root.pid, 2000, listing(root, other, -60_000))).toBe(true)
    expect(() => process.kill(root.pid!, 0)).toThrow()
    expect(alive(other)).toBe(true)
  }, TREE_LIST_TIMEOUT_MS + 20_000)

  it('says it is not gone while a program that can be its child still runs', async () => {
    const other = ping()
    const root = ping()
    await new Promise((r) => setTimeout(r, 200))
    expect(await killTreeAndWait(root.pid, 300, listing(root, other, 1000))).toBe(false)
    expect(alive(other)).toBe(true)
  }, TREE_LIST_TIMEOUT_MS + 20_000)

  it('says it is not gone when the programs could not be listed', async () => {
    const root = ping()
    await new Promise((r) => setTimeout(r, 200))
    expect(await killTreeAndWait(root.pid, 2000, async () => null)).toBe(false)
  }, 20_000)

  it('lists this program with its parent and start time', async () => {
    const rows = await listTreeRows()
    const me = rows?.find((r) => r.pid === process.pid)
    expect(me?.ppid).toBe(process.ppid)
    expect(Math.abs(Date.parse(me?.created ?? '') - (Date.now() - process.uptime() * 1000))).toBeLessThan(10_000)
  }, TREE_LIST_TIMEOUT_MS + 10_000)
})

describe.runIf(process.platform === 'win32')('actOnProcesses (identity-checked, on a program this test started)', () => {
  let dir = ''
  afterEach(async () => {
    if (dir) await rm(dir, { recursive: true, force: true })
    dir = ''
  })

  it('acts only on the process that still has the listed program file and start time', async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-act-'))
    const sys = join(process.env.SystemRoot ?? 'C:\\Windows', 'System32')
    const exe = join(dir, 'rulzping.exe')
    await copyFile(join(sys, 'PING.EXE'), exe)
    const child = spawn(exe, ['-n', '60', '127.0.0.1'], { stdio: 'ignore', windowsHide: true })
    const alive = (): boolean => child.exitCode === null && child.signalCode === null
    // (a run that failed says why, in place of its null)
    const act = async (item: ActItem): Promise<ActOutcome[] | string> => {
      const why: string[] = []
      return (await actOnProcesses([item], (line) => why.push(line))) ?? why.join()
    }
    try {
      await new Promise((r) => setTimeout(r, 1500))
      const listed = (await listProcessesIn([dir], true))?.find((p) => p.pid === child.pid)
      expect(listed?.created).toMatch(/^\d{4}-\d\d-\d\dT/)
      const item = { pid: child.pid!, path: listed!.path, created: listed!.created, mode: 'kill' as const }
      // Another start time (the id was handed out again), another program file: skipped, and the program lives.
      expect(await act({ ...item, created: '2001-01-01T00:00:00.0000000Z' })).toEqual([{ pid: child.pid, status: 'mismatch' }])
      expect(await act({ ...item, path: join(sys, 'cmd.exe') })).toEqual([{ pid: child.pid, status: 'mismatch' }])
      // One second off is another process now: the tolerance is milliseconds, not seconds.
      const off = new Date(new Date(listed!.created).getTime() + 1000).toISOString()
      expect(await act({ ...item, created: off })).toEqual([{ pid: child.pid, status: 'mismatch' }])
      expect(await act({ ...item, created: '' })).toEqual([{ pid: child.pid, status: 'unverified' }])
      expect(alive()).toBe(true)
      // A program with no window cannot be asked to close, and is not ended by it.
      expect(await act({ ...item, mode: 'close' })).toEqual([{ pid: child.pid, status: 'nowindow' }])
      expect(alive()).toBe(true)
      // The right identity (the path in any letter case): ended.
      const done = new Promise((r) => child.once('exit', r))
      expect(await act({ ...item, path: item.path.toUpperCase() })).toEqual([{ pid: child.pid, status: 'done' }])
      await done
      // Now there is no such process.
      expect(await act(item)).toEqual([{ pid: child.pid, status: 'gone' }])
    } finally {
      if (child.exitCode === null) {
        child.kill()
        await new Promise((r) => child.once('exit', r))
      }
    }
  }, 120_000)

  it('an empty round does nothing', async () => {
    expect(await actOnProcesses([])).toEqual([])
  })
})

describe.runIf(process.platform === 'win32')('a listing or act that errors is null, never an empty list', () => {
  it('a folder list that cannot be read, or a query that fails, is null', async () => {
    expect(await powershell(listingScript(false), 30_000, { RULZ_DIRS: 'not json' })).toBeNull()
    expect(await powershell(listingScript(true), 30_000, { RULZ_DIRS: JSON.stringify({ dirs: [] }) })).toBeNull()
    expect(await powershell(listingScript(false), 30_000, { RULZ_DIRS: JSON.stringify({ dirs: ['C:\\\\NoSuchRulzFolder\\\\%'] }) })).toBe('')
  }, 90_000)

  it('an act round whose items cannot be read fails (null) instead of reporting success', async () => {
    const { ACT_SCRIPT } = await import('../src/main/process')
    const why: string[] = []
    expect(await powershell(ACT_SCRIPT, 30_000, { RULZ_ACT: 'not json' }, (w) => why.push(w))).toBeNull()
    expect(why).toEqual([expect.stringMatching(/^exit code 1; stderr: .*JSON/i)])
  }, 60_000)
})

/**
 * A stand-in tray, started by the test: a PowerShell child that creates the named mutex and the auto-reset events it is
 * given (initially not set; none for an older tray), says "ready", then waits for an event (60 s at most) and exits,
 * which closes the mutex. Its names are made up per run, never a real app's.
 */
function fakeTray(names: TrayNames, events: string[] = [names.quitAsk]): { child: ChildProcess; ready: Promise<void>; said: () => string } {
  const script =
    '$m = New-Object System.Threading.Mutex($false, $env:T_MUTEX); $evs = @(); ' +
    "foreach ($n in @(($env:T_EVENTS -split '\\|') | Where-Object { $_ })) { $evs += New-Object System.Threading.EventWaitHandle($false, [System.Threading.EventResetMode]::AutoReset, $n) }; " +
    "[Console]::Out.WriteLine('ready'); [Console]::Out.Flush(); " +
    'if ($evs.Count) { $i = [System.Threading.WaitHandle]::WaitAny([System.Threading.WaitHandle[]]$evs, 60000); [Console]::Out.WriteLine("got $i") } ' +
    'else { Start-Sleep -Seconds 60 }'
  const env = { ...process.env, T_MUTEX: names.mutex, T_EVENTS: events.join('|') }
  const child = spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', script], { env, windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] })
  let out = ''
  const ready = new Promise<void>((resolve, reject) => {
    child.stdout!.on('data', (c: Buffer) => {
      out += c.toString()
      if (out.includes('ready')) resolve()
    })
    child.once('exit', () => reject(new Error(`the stand-in tray ended early: ${out}`)))
  })
  return { child, ready, said: () => out }
}

async function endChild(child: ChildProcess): Promise<void> {
  if (child.exitCode !== null || child.signalCode !== null) return
  const gone = new Promise((r) => child.once('exit', r))
  child.kill()
  await gone
}

describe.runIf(process.platform === 'win32')('the tray script (named mutex and its one quit event, in real PowerShell)', () => {
  const unique = (): TrayNames => trayNames(`RulZ Launcher Test ${process.pid} ${Math.random().toString(36).slice(2)}`, 40_000 + Math.floor(Math.random() * 20_000))

  it('a tray with its QuitAsk event: ready, then signalled (the tray quits), then gone', async () => {
    const names = unique()
    const tray = fakeTray(names)
    try {
      await tray.ready
      expect(await probeTrays([names])).toEqual(['ready'])
      const exited = new Promise((r) => tray.child.once('exit', r))
      expect(await signalTray(names.mutex, names.quitAsk)).toBe('signalled')
      await exited
      // The child saw its one event (index 0) set.
      expect(tray.said()).toContain('got 0')
      expect(await probeTrays([names])).toEqual(['gone'])
      expect(await signalTray(names.mutex, names.quitAsk)).toBe('gone')
    } finally {
      await endChild(tray.child)
    }
  }, 90_000)

  it('only the QuitAsk event counts: a tray with just the dropped RulZTrayQuit- event is an older one, and nothing is set', async () => {
    const names = unique()
    const dropped = names.quitAsk.replace('RulZTrayQuitAsk-', 'RulZTrayQuit-')
    expect(dropped).not.toBe(names.quitAsk)
    expect(Object.values(names)).not.toContain(dropped)
    const tray = fakeTray(names, [dropped])
    try {
      await tray.ready
      expect(await probeTrays([names])).toEqual(['old'])
      expect(await signalTray(names.mutex, names.quitAsk)).toBe('old')
      expect(tray.child.exitCode).toBeNull()
      expect(tray.said()).not.toContain('got')
    } finally {
      await endChild(tray.child)
    }
  }, 90_000)

  it('a tray without the event (an older one): present, and nothing is set', async () => {
    const names = unique()
    const tray = fakeTray(names, [])
    try {
      await tray.ready
      expect(await probeTrays([names])).toEqual(['old'])
      expect(await signalTray(names.mutex, names.quitAsk)).toBe('old')
      expect(tray.child.exitCode).toBeNull()
    } finally {
      await endChild(tray.child)
    }
  }, 90_000)

  it('several trays in one run, and a run whose names cannot be read is null, never "gone"', async () => {
    const names = unique()
    const tray = fakeTray(names)
    try {
      await tray.ready
      expect(await probeTrays([unique(), names])).toEqual(['gone', 'ready'])
      expect((await powershellCode(TRAY_PROBE_SCRIPT, 30_000, { RULZ_TRAYS: 'not json' })).code).not.toBe(0)
      // A name that cannot be a name is an error for that tray, not a tray that has gone.
      expect(await probeTrays([{ mutex: '', quitAsk: '' }])).toEqual(['error'])
      expect(await signalTray('', '')).toBe('error')
    } finally {
      await endChild(tray.child)
    }
  }, 90_000)
})

describe('a command that gives no answer', () => {
  const failing = async (script: string, ms?: number, file = process.execPath): Promise<[string | null, string[]]> => {
    const why: string[] = []
    return [await capture(file, ['-e', script], ms, undefined, false, (w) => why.push(w)), why]
  }

  it('says how it ended and what it wrote, without the command itself', async () => {
    const [out, why] = await failing("console.log('half'); console.error('bad'); process.exitCode = 7")
    expect([out, why]).toEqual([null, ['exit code 7; stderr: bad; stdout: half']])
  })

  it('says when it ran out of time or could not be started', async () => {
    expect((await failing('setTimeout(() => undefined, 60_000)', 300))[1]).toEqual(['ended after its limit of 300 ms; stderr: (empty); stdout: (empty)'])
    expect((await failing('', 300, join(tmpdir(), 'no-such-program.exe')))[1]).toEqual(['ENOENT; stderr: (empty); stdout: (empty)'])
  })

  it('says nothing when it worked', async () => {
    expect(await failing("console.log('fine')")).toEqual(['fine', []])
  })
})
