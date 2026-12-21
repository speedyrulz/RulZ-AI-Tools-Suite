// The process host with real processes (Windows only): winhost.py, ctrlc.py and a small Python target. CPU only
// (CUDA_VISIBLE_DEVICES=-1), short waits, and every process is checked gone (or ended) afterwards.
import { spawnSync, type ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { existsSync } from 'node:fs'
import { PassThrough } from 'node:stream'
import { fileURLToPath } from 'node:url'
import { afterEach, describe, expect, it } from 'vitest'
import { pythonEnv } from '../src/main/win/env'
import { HostedProcess, killProcessTree, parseWinhostLine, startHostedProcess, winhostArgs, type HostedSpec } from '../src/main/win/processHost'

const HELPERS = fileURLToPath(new URL('../engine/win', import.meta.url))
const TARGET = fileURLToPath(new URL('./fixtures/win/target.py', import.meta.url))
const PYTHON = process.env.RULZ_TEST_PYTHON || 'python'
const VENV_PYTHON = 'C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe'

const pythonWorks = process.platform === 'win32' && spawnSync(PYTHON, ['-c', 'print(1)'], { windowsHide: true }).status === 0
const real = describe.runIf(pythonWorks)

const env = (): NodeJS.ProcessEnv => pythonEnv({ CUDA_VISIBLE_DEVICES: '-1' })

const started: HostedProcess[] = []
const pids = new Set<number>()

function alive(pid: number): boolean {
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}

async function gone(pid: number, ms = 5000): Promise<boolean> {
  const end = Date.now() + ms
  while (Date.now() < end) {
    if (!alive(pid)) return true
    await new Promise((r) => setTimeout(r, 50))
  }
  return !alive(pid)
}

/** The target runs without -I: -I would make it ignore PYTHONUTF8 and PYTHONIOENCODING (as it does for winhost itself). */
function host(targetArgs: string[], over: Partial<HostedSpec> = {}): HostedProcess {
  const python = over.python ?? PYTHON
  const h = startHostedProcess({ python, helpersDir: HELPERS, target: [python, TARGET, ...targetArgs], env: env(), ...over })
  started.push(h)
  if (h.pid) pids.add(h.pid)
  return h
}

/** Collects stdout; resolves the hello line of the target. */
function output(h: HostedProcess): { text: () => string; hello: Promise<{ pid: number; child_pid: number | null }> } {
  let buf = ''
  const hello = new Promise<{ pid: number; child_pid: number | null }>((resolve) => {
    h.on('stdout', (t: string) => {
      buf += t
      const line = buf.split(/\r?\n/).find((l) => l.startsWith('{"event": "hello"'))
      if (line) resolve(JSON.parse(line) as { pid: number; child_pid: number | null })
    })
  })
  return { text: () => buf, hello }
}

afterEach(async () => {
  for (const h of started.splice(0)) {
    if (!h.hasExited()) h.closeStdin()
    await Promise.race([h.done, new Promise((r) => setTimeout(r, 3000))])
  }
  for (const pid of pids) if (alive(pid)) await killProcessTree(pid)
  pids.clear()
})

describe('winhost arguments and first line', () => {
  it('builds -I winhost.py [--mem-limit-bytes N] -- program args', () => {
    expect(winhostArgs({ helpersDir: 'C:\\h', target: ['p.exe', 'a b'] })).toEqual(['-I', 'C:\\h\\winhost.py', '--', 'p.exe', 'a b'])
    expect(winhostArgs({ helpersDir: 'C:\\h', target: ['p.exe'], memLimitBytes: 1024.7 })).toEqual(['-I', 'C:\\h\\winhost.py', '--mem-limit-bytes', '1024', '--', 'p.exe'])
    expect(() => winhostArgs({ helpersDir: 'C:\\h', target: [] })).toThrow()
  })
  it('reads the info line and turns an error line into its message', () => {
    expect(parseWinhostLine('{"event":"winhost","winhost_pid":1,"target_pid":2,"real_pid":3,"launcher":true,"mem_limit":0}')).toEqual({
      winhostPid: 1,
      targetPid: 2,
      realPid: 3,
      launcher: true,
      memLimit: 0
    })
    expect(() => parseWinhostLine('{"event":"winhost-error","message":"no job"}')).toThrow('no job')
    expect(() => parseWinhostLine('Traceback')).toThrow(/unexpected/)
    expect(() => parseWinhostLine('{"event":"winhost","target_pid":2,"real_pid":0}')).toThrow(/unexpected/)
  })
})

/** A ChildProcess stand-in whose exit the test controls. */
class FakeChild extends EventEmitter {
  stdin = new PassThrough()
  stdout = new PassThrough()
  stderr = new PassThrough()
  pid = 4321
  stdinClosed = false
  constructor() {
    super()
    this.stdin.on('finish', () => {
      this.stdinClosed = true
    })
  }
  end(code = 0): void {
    this.emit('exit', code, null)
    this.emit('close', code, null)
  }
}

describe('stop order (fake process)', () => {
  const line = '{"event":"winhost","winhost_pid":4321,"target_pid":50,"real_pid":51,"launcher":true,"mem_limit":0}\n'
  function fake(onCtrlC: (c: FakeChild) => void, onKill: (c: FakeChild) => void, stdinEnds: boolean) {
    const c = new FakeChild()
    const calls: string[] = []
    const h = new HostedProcess(
      { python: 'py', helpersDir: 'C:\\h', target: ['x'] },
      {
        spawn: () => c as unknown as ChildProcess,
        sendCtrlC: async (pid) => {
          calls.push(`ctrl-c ${pid}`)
          onCtrlC(c)
          return 0
        },
        killTree: async (pid) => {
          calls.push(`taskkill ${pid}`)
          onKill(c)
          return true
        },
        drainMs: 10
      }
    )
    c.stdin.on('finish', () => {
      calls.push('stdin closed')
      if (stdinEnds) setTimeout(() => c.end(5), 5)
    })
    c.stdout.write(line)
    return { c, h, calls }
  }

  it('Ctrl+C goes to the process the program really runs as; a program that obeys ends there', async () => {
    const { h, calls } = fake((c) => setTimeout(() => c.end(0), 5), () => undefined, false)
    await h.started
    expect(h.info()?.realPid).toBe(51)
    expect(await h.stop({ ctrlCTimeoutMs: 500 })).toEqual({ exited: true, step: 'ctrl-c' })
    expect(calls).toEqual(['ctrl-c 51'])
    expect((await h.done).code).toBe(0)
  })

  it('then closes stdin, then taskkill on the host, each after its wait', async () => {
    const { h, calls } = fake(() => undefined, (c) => setTimeout(() => c.end(1), 5), false)
    await h.started
    expect(await h.stop({ ctrlCTimeoutMs: 20, closeTimeoutMs: 20, killTimeoutMs: 500 })).toEqual({ exited: true, step: 'taskkill' })
    expect(calls).toEqual(['ctrl-c 51', 'stdin closed', 'taskkill 4321'])
  })

  it('a stop that cannot confirm the end says so, and a second stop gets the same answer', async () => {
    const { h } = fake(() => undefined, () => undefined, false)
    await h.started
    const a = h.stop({ ctrlCTimeoutMs: 10, closeTimeoutMs: 10, killTimeoutMs: 10 })
    const b = h.stop({ ctrlCTimeoutMs: 10 })
    expect(await a).toEqual({ exited: false, step: 'taskkill' })
    expect(await b).toEqual(await a)
  })

  it('reads the info line split over chunks, and passes on program output that came in the same chunk', async () => {
    const c = new FakeChild()
    const h = new HostedProcess({ python: 'py', helpersDir: 'C:\\h', target: ['x'] }, { spawn: () => c as unknown as ChildProcess, drainMs: 10 })
    let out = ''
    h.on('stdout', (t: string) => (out += t))
    const bytes = Buffer.from(`${line}ready \u00e9\n`, 'utf8')
    const cut = line.indexOf('real_pid')
    c.stdout.write(bytes.subarray(0, cut))
    c.stdout.write(bytes.subarray(cut, bytes.length - 3)) // also cuts the two bytes of the \u00e9 apart
    c.stdout.write(bytes.subarray(bytes.length - 3))
    expect((await h.started).realPid).toBe(51)
    await new Promise((r) => setTimeout(r, 5))
    expect(out).toBe('ready \u00e9\n')
    expect(out).not.toContain('winhost')
    c.end(0)
    await h.done
  })

  it('before the host has said anything: no Ctrl+C, stdin closed', async () => {
    const c = new FakeChild()
    const calls: string[] = []
    const h = new HostedProcess(
      { python: 'py', helpersDir: 'C:\\h', target: ['x'] },
      { spawn: () => c as unknown as ChildProcess, sendCtrlC: async () => (calls.push('ctrl-c'), 0), drainMs: 10 }
    )
    c.stdin.on('finish', () => setTimeout(() => c.end(5), 5))
    expect(await h.stop({ ctrlCTimeoutMs: 100 })).toEqual({ exited: true, step: 'stdin-closed' })
    expect(calls).toEqual([])
    await expect(h.started).rejects.toThrow(/ended before it started/)
  })
})

real('process host with real processes', () => {
  it('starts the program in a job, relays its output and says which process it runs as', async () => {
    const h = host(['--say', 'ready \u00e9'])
    const out = output(h)
    const info = await h.started
    const hello = await out.hello
    expect(info.launcher).toBe(false)
    expect(info.realPid).toBe(hello.pid)
    expect(info.winhostPid).toBe(h.pid)
    await expect.poll(() => out.text(), { timeout: 5000 }).toContain('ready \u00e9')
    expect(out.text()).not.toContain('"event": "winhost"')
  }, 20_000)

  it('stops with Ctrl+C: the program sees KeyboardInterrupt and exits cleanly', async () => {
    const h = host([])
    const out = output(h)
    const info = await h.started
    await out.hello
    const r = await h.stop({ ctrlCTimeoutMs: 5000 })
    expect(r).toEqual({ exited: true, step: 'ctrl-c' })
    expect(out.text()).toContain('got-ctrl-c')
    expect((await h.done).code).toBe(0)
    expect(await gone(info.realPid)).toBe(true)
  }, 30_000)

  it('a program that ignores Ctrl+C ends when stdin closes, with everything it started', async () => {
    const h = host(['--ignore-ctrl-c', '--child'])
    const out = output(h)
    const info = await h.started
    const hello = await out.hello
    expect(hello.child_pid).toBeGreaterThan(0)
    const r = await h.stop({ ctrlCTimeoutMs: 1500 })
    expect(r).toEqual({ exited: true, step: 'stdin-closed' })
    expect(out.text()).not.toContain('got-ctrl-c')
    expect(await gone(info.realPid)).toBe(true)
    expect(await gone(hello.child_pid!)).toBe(true)
  }, 30_000)

  it('closing stdin (the app is gone) ends the whole tree', async () => {
    const h = host(['--child'])
    const out = output(h)
    const info = await h.started
    const hello = await out.hello
    h.closeStdin()
    const exit = await h.done
    expect(exit.code).toBe(5)
    expect(await gone(info.realPid)).toBe(true)
    expect(await gone(hello.child_pid!)).toBe(true)
  }, 30_000)

  it('the memory limit gives the program a MemoryError', async () => {
    const h = host(['--alloc-mb', '400'], { memLimitBytes: 150 * 1024 * 1024 })
    const out = output(h)
    const info = await h.started
    expect(info.memLimit).toBe(150 * 1024 * 1024)
    const exit = await h.done
    expect(out.text()).toContain('memory-error')
    expect(exit.code).toBe(7)
  }, 30_000)

  it('a program that cannot be started rejects `started` with the host\'s message', async () => {
    const h = startHostedProcess({ python: PYTHON, helpersDir: HELPERS, target: ['C:\\no\\such\\program.exe'], env: env() })
    started.push(h)
    await expect(h.started).rejects.toThrow(/could not be started|program/i)
    await h.done
  }, 20_000)

  it.runIf(existsSync(VENV_PYTHON))('through a venv launcher: Ctrl+C reaches the real interpreter', async () => {
    const h = host([], { python: VENV_PYTHON, target: [VENV_PYTHON, '-I', TARGET] })
    const out = output(h)
    const info = await h.started
    const hello = await out.hello
    expect(info.launcher).toBe(true)
    expect(info.realPid).toBe(hello.pid)
    expect(info.realPid).not.toBe(info.targetPid)
    expect(await h.stop({ ctrlCTimeoutMs: 5000 })).toEqual({ exited: true, step: 'ctrl-c' })
    expect(out.text()).toContain('got-ctrl-c')
    expect(await gone(info.realPid)).toBe(true)
    expect(await gone(info.targetPid)).toBe(true)
  }, 30_000)
})
