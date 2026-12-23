// The rental process type (src/main/win/processHost.ts): it can be asked to stop and be let go, and nothing else.
import { spawn, spawnSync, type ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { join } from 'node:path'
import { PassThrough } from 'node:stream'
import { describe, expect, it } from 'vitest'
import type { ChildState } from '../src/main/proc/childRun'
import { pythonEnv } from '../src/main/win/env'
import { rentalHostArgs, startRentalProcess, type HostedProcess, type RentalProcess } from '../src/main/win/processHost'
import { queryProcess } from '../src/main/win/processInfo'

class Child extends EventEmitter {
  pid: number | undefined = 4711
  stdin = new PassThrough()
  stdout = new PassThrough()
  stderr = new PassThrough()
  kills = 0
  written = ''
  stdinEnded = false
  constructor() {
    super()
    this.stdin.on('data', (c: Buffer) => (this.written += c.toString()))
    this.stdin.on('end', () => (this.stdinEnded = true))
  }
  kill(): boolean {
    this.kills++
    return true
  }
}

const INFO = '{"event": "winhost", "winhost_pid": 1, "target_pid": 2, "real_pid": 3, "real_created": null, "launcher": true, "mem_limit": 0}\n'
const HELPERS = 'C:\\app\\engine\\win'
const tick = (ms = 5): Promise<void> => new Promise((r) => setTimeout(r, ms))

function start(stopAnswerMs = 1000): { p: RentalProcess; c: Child; out: string[]; err: string[]; args: string[] } {
  const c = new Child()
  let args: string[] = []
  const p = startRentalProcess(
    { python: 'C:\\py\\python.exe', helpersDir: HELPERS, target: ['C:\\py\\python.exe', 'x.py'] },
    {
      stopAnswerMs,
      spawn: (_f, a) => {
        args = a
        return c as unknown as ChildProcess
      }
    }
  )
  const out: string[] = []
  const err: string[] = []
  p.on('stdout', (t: string) => out.push(t))
  p.on('stderr', (t: string) => err.push(t))
  return { p, c, out, err, args }
}
const answer = (sent: boolean, why = 'asked'): string => `RULZ_HOST_STOP {"sent": ${sent}, "why": "${why}", "exit": ${sent ? 0 : 10}}\n`

describe('a rental process', () => {
  it('starts winhost with --rental and the grace time, and without a memory limit', () => {
    const { args } = start()
    expect(args).toEqual(['-I', `${HELPERS}\\winhost.py`, '--rental', '--grace-seconds', '900', '--', 'C:\\py\\python.exe', 'x.py'])
    expect(() => rentalHostArgs({ helpersDir: HELPERS, target: [] })).toThrow(/No program/)
  })

  it('has no way to end the program: no stop steps, no kill, no process handle, and the generic stop helper does not take it', async () => {
    const { p, c } = start()
    c.stdout.write(INFO)
    await p.started
    const names = new Set<string>()
    for (let o: object | null = p; o && o !== EventEmitter.prototype && o !== Object.prototype; o = Object.getPrototypeOf(o) as object | null) {
      for (const n of Object.getOwnPropertyNames(o)) names.add(n)
    }
    for (const n of ['child', 'pid', 'kill', 'stop', 'closeStdin', 'terminate']) expect(names.has(n), n).toBe(false)
    // @ts-expect-error a rental is not a HostedProcess, so childRun.stopChild (Ctrl+C, close the job, end the host) cannot get one
    const state: ChildState = { proc: { hosted: p, exited: false, stopping: false, giveUp: () => undefined }, cancelled: false }
    expect(state.cancelled).toBe(false)
    // @ts-expect-error the same for the process type itself
    const hosted: HostedProcess = p
    expect(hosted).toBe(p)
    c.stdin.destroy()
    await p.requestStop()
    p.letGo()
    expect(c.kills).toBe(0)
  })

  it('requestStop writes one line and answers what winhost said; a delivered stop is never sent again', async () => {
    const { p, c, err } = start()
    c.stdout.write(INFO)
    const asked = p.requestStop()
    const again = p.requestStop() // shares the one that is out
    await tick()
    expect(c.written).toBe('stop\n')
    c.stderr.write(`before\n${answer(true)}after\n`)
    expect(await asked).toEqual({ delivered: true, ended: false })
    expect(await again).toEqual({ delivered: true, ended: false })
    expect(await p.requestStop()).toEqual({ delivered: true, ended: false })
    expect(c.written).toBe('stop\n')
    // winhost's line never reaches the log
    expect(err.join('')).toBe('before\nafter\n')
  })

  it('a stop that was not delivered can be asked for again, also when winhost does not answer at all', async () => {
    const { p, c } = start(20)
    c.stdout.write(INFO)
    const first = p.requestStop()
    await tick()
    c.stderr.write(answer(false))
    expect(await first).toEqual({ delivered: false, ended: false })
    expect(await p.requestStop()).toEqual({ delivered: false, ended: false }) // no answer within 20 ms
    // the answer comes late: it still counts, and nothing more is sent
    c.stderr.write(answer(true))
    await tick()
    expect(await p.requestStop()).toEqual({ delivered: true, ended: false })
    expect(c.written).toBe('stop\nstop\n')
  })

  it('a stop asked for before the program runs waits for the host to name it', async () => {
    const { p, c } = start()
    const asked = p.requestStop()
    await tick()
    expect(c.written).toBe('')
    c.stdout.write(INFO)
    await tick()
    expect(c.written).toBe('stop\n')
    c.stderr.write(answer(true))
    expect((await asked).delivered).toBe(true)
  })

  it('reads winhost lines that are cut in pieces or follow an unfinished line, and passes look-alikes on', async () => {
    const { p, c, err } = start()
    c.stdout.write(INFO)
    const asked = p.requestStop()
    await tick()
    c.stderr.write('downloading 40%RULZ_HOST_')
    await tick()
    c.stderr.write('STOP {"sent": true, "why": "asked", "exit": 0}\r')
    await tick()
    c.stderr.write('\n 41%\rRULZ_HOST_STOP {"sent": "yes"}\n')
    expect((await asked).delivered).toBe(true)
    c.stderr.end()
    await tick()
    expect(err.join('')).toBe('downloading 40% 41%\rRULZ_HOST_STOP {"sent": "yes"}\n')
  })

  it('is over when the pipes are closed, not when the first stage of winhost has ended', async () => {
    const { p, c, out } = start()
    c.stdout.write(INFO)
    await p.started
    c.emit('exit', 1, null)
    await tick(30)
    expect(p.hasExited()).toBe(false)
    c.stdout.write('still destroying\n') // the second stage goes on
    await tick()
    c.emit('close', 1, null)
    expect(await p.done).toEqual({ code: 1, signal: null })
    expect(out.join('')).toBe('still destroying\n')
    expect(await p.requestStop()).toEqual({ delivered: false, ended: true })
  })

  it('a request that is out when the run ends is answered', async () => {
    const { p, c } = start(60_000)
    c.stdout.write(INFO)
    const asked = p.requestStop()
    await tick()
    c.emit('close', 130, null)
    expect(await asked).toEqual({ delivered: false, ended: true })
  })

  it('letGo only closes stdin, and no stop is written after it', async () => {
    const { p, c } = start()
    c.stdout.write(INFO)
    await p.started
    p.letGo()
    await tick()
    expect(c.stdinEnded).toBe(true)
    expect(c.written).toBe('')
    expect(await p.requestStop()).toEqual({ delivered: false, ended: false })
    expect(c.kills).toBe(0)
  })

  it('says for certain that nothing ran only when winhost said so or could not be started', async () => {
    const refused = start()
    refused.c.stdout.write('{"event": "winhost-error", "message": "Windows does not let the rental outlive this app."}\n')
    await expect(refused.p.started).rejects.toThrow(/outlive this app/)
    refused.c.emit('close', 3, null)
    expect(refused.p.neverStarted()).toBe(true)

    const missing = start()
    missing.c.pid = undefined
    missing.c.emit('error', new Error('spawn ENOENT'))
    await expect(missing.p.started).rejects.toThrow(/ENOENT/)
    expect(await missing.p.done).toEqual({ code: null, signal: null })
    expect(missing.p.neverStarted()).toBe(true)

    // ended without a word: the program may have run
    const silent = start()
    silent.c.emit('close', 1, null)
    await expect(silent.p.started).rejects.toThrow(/ended before it started/)
    expect(silent.p.neverStarted()).toBe(false)

    // a first line that cannot be read: it may be running, so it is stopped the gentle way
    const odd = start()
    odd.c.stdout.write('hello\n')
    await expect(odd.p.started).rejects.toThrow(/unexpected/)
    await tick()
    expect(odd.c.stdinEnded).toBe(true)
    expect(odd.c.kills).toBe(0)
    expect(odd.p.neverStarted()).toBe(false)
  })
})

// The real host (engine/win/winhost.py --rental) with a small program that waits for Ctrl+C. Nothing is rented.
const PYTHON = process.env.RULZ_TEST_PYTHON || 'python'
const WIN = join(__dirname, '..', 'engine', 'win')
const TARGET = join(__dirname, 'fixtures', 'win', 'target.py')
const pythonWorks = process.platform === 'win32' && spawnSync(PYTHON, ['-c', 'print(1)'], { windowsHide: true }).status === 0

describe.runIf(pythonWorks)('a rental process with the real host', () => {
  function real(args: string[] = []): { p: RentalProcess; stage1: ChildProcess; text: () => string; ready: () => Promise<void> } {
    let stage1!: ChildProcess
    const p = startRentalProcess(
      { python: PYTHON, helpersDir: WIN, target: [PYTHON, TARGET, ...args], env: pythonEnv({ CUDA_VISIBLE_DEVICES: '-1' }) },
      { spawn: (f, a, o) => (stage1 = spawn(f, a, { env: o.env, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] })) }
    )
    let out = ''
    p.on('stdout', (s: string) => (out += s))
    p.on('stderr', (s: string) => (out += s))
    return {
      p,
      stage1,
      text: () => out,
      ready: async () => {
        await p.started
        for (let i = 0; i < 1000 && !out.includes('\n'); i++) await tick(10)
      }
    }
  }
  const alive = async (pid: number): Promise<boolean> => (await queryProcess(pid)).status === 'found'

  it('a stop is delivered, the program ends by itself, and the answer line is not in its output', async () => {
    const h = real()
    await h.ready()
    // The program can be gone before the host has written its answer; that the Ctrl+C came is what it printed.
    const r = await h.p.requestStop()
    expect(r.delivered || r.ended).toBe(true)
    expect((await h.p.done).code).toBe(0)
    expect(h.text()).toContain('got-ctrl-c')
    expect(h.text()).not.toContain('RULZ_HOST_STOP')
    expect(h.text()).not.toContain('"winhost"')
  }, 30_000)

  it('let go without a stop: the host sends it, and the program still ends by itself', async () => {
    const h = real()
    await h.ready()
    h.p.letGo()
    expect((await h.p.done).code).toBe(0)
    expect(h.text()).toContain('got-ctrl-c')
  }, 30_000)

  it('the first stage of the host is ended: the program gets its Ctrl+C all the same, and the run is over only then', async () => {
    const h = real()
    await h.ready()
    const pid = h.p.info()!.realPid
    expect(await alive(pid)).toBe(true)
    h.stage1.kill('SIGKILL')
    await h.p.done
    expect(h.text()).toContain('got-ctrl-c')
    expect(await alive(pid)).toBe(false)
  }, 30_000)

  it('a program that cannot be started is known not to have run', async () => {
    const p = startRentalProcess({ python: PYTHON, helpersDir: WIN, target: ['C:\\no\\such\\program.exe'], env: pythonEnv() })
    await expect(p.started).rejects.toThrow(/could not be started/)
    await p.done
    expect(p.neverStarted()).toBe(true)
  }, 30_000)
})
