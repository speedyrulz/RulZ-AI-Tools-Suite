import { spawn, type ChildProcess } from 'node:child_process'
import { copyFile, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { trayNames, type TrayNames } from '@shared/running'
import {
  actOnProcesses,
  listingScript,
  listProcessesIn,
  powershell,
  powershellCode,
  probeTrays,
  programsInside,
  programsRunningFrom,
  psString,
  quoteCmdArg,
  runCommand,
  signalTray,
  spawnArgs,
  TRAY_PROBE_SCRIPT
} from '../src/main/process'

describe('programsInside', () => {
  const dir = 'C:\\Users\\me\\AppData\\Local\\Programs\\RulZ AI Tools\\RulZ Huggingface Manager'
  const listing = [
    'C:\\Windows\\System32\\svchost.exe',
    '',
    'c:\\users\\me\\appdata\\local\\programs\\rulz ai tools\\rulz huggingface manager\\.venv\\Scripts\\python.exe',
    `${dir}\\.venv\\Scripts\\python.exe`,
    `${dir} 2\\other.exe`,
    'C:\\Users\\me\\AppData\\Local\\Programs\\RulZ AI Tools\\RulzTrainer\\venv\\Scripts\\python.exe'
  ].join('\r\n')

  it('finds programs inside the folder, ignoring case and similar folder names', () => {
    expect(programsInside(listing, dir)).toEqual(['python.exe'])
    expect(programsInside(listing, `${dir}\\`)).toEqual(['python.exe'])
  })

  it('finds nothing in an empty or unreadable listing', () => {
    expect(programsInside(null, dir)).toEqual([])
    expect(programsInside('', dir)).toEqual([])
  })
})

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
    try {
      await new Promise((r) => setTimeout(r, 1500))
      const listed = (await listProcessesIn([dir], true))?.find((p) => p.pid === child.pid)
      expect(listed?.created).toMatch(/^\d{4}-\d\d-\d\dT/)
      const item = { pid: child.pid!, path: listed!.path, created: listed!.created, mode: 'kill' as const }
      // Another start time (the id was handed out again), another program file: skipped, and the program lives.
      expect(await actOnProcesses([{ ...item, created: '2001-01-01T00:00:00.0000000Z' }])).toEqual([{ pid: child.pid, status: 'mismatch' }])
      expect(await actOnProcesses([{ ...item, path: join(sys, 'cmd.exe') }])).toEqual([{ pid: child.pid, status: 'mismatch' }])
      // One second off is another process now: the tolerance is milliseconds, not seconds.
      const off = new Date(new Date(listed!.created).getTime() + 1000).toISOString()
      expect(await actOnProcesses([{ ...item, created: off }])).toEqual([{ pid: child.pid, status: 'mismatch' }])
      expect(await actOnProcesses([{ ...item, created: '' }])).toEqual([{ pid: child.pid, status: 'unverified' }])
      expect(alive()).toBe(true)
      // A program with no window cannot be asked to close, and is not ended by it.
      expect(await actOnProcesses([{ ...item, mode: 'close' }])).toEqual([{ pid: child.pid, status: 'nowindow' }])
      expect(alive()).toBe(true)
      // The right identity (the path in any letter case): ended.
      const done = new Promise((r) => child.once('exit', r))
      expect(await actOnProcesses([{ ...item, path: item.path.toUpperCase() }])).toEqual([{ pid: child.pid, status: 'done' }])
      await done
      // Now there is no such process.
      expect(await actOnProcesses([item])).toEqual([{ pid: child.pid, status: 'gone' }])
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
    expect(await powershell(ACT_SCRIPT, 30_000, { RULZ_ACT: 'not json' })).toBeNull()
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
