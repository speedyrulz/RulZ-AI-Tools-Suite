// proc/childRun.ts: starting a script through the process host, its lines, its exit, stopping it, and what an exit code
// of "out of memory" looks like. A fake host stands in for winhost; one test at the end runs a real process.
import { spawnSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, describe, expect, it } from 'vitest'
import {
  hostedSpecOf,
  isOutOfMemoryExit,
  ranOutOfMemory,
  runChild,
  stopChild,
  type ChildContext,
  type ChildSpec,
  type ChildState
} from '../src/main/proc/childRun'
import { pythonEnv } from '../src/main/win/env'
import { CTRL_C_EXIT, FakeHostFactory } from './fixtures/fakeHosted'

const spec: ChildSpec = { python: 'C:\\py\\python.exe', args: ['C:\\job\\s.py', 'C:\\job\\job.json', 'C:\\ai\\ComfyUI'], cwd: 'C:\\job', env: { A: '1' }, memLimitBytes: 5_000_000 }

const state = (): ChildState => ({ proc: null, cancelled: false })
const settle = async (): Promise<void> => {
  for (let i = 0; i < 10; i++) await new Promise((r) => setTimeout(r, 0))
}
function setup(): { host: FakeHostFactory; ctx: ChildContext; lines: string[] } {
  const host = new FakeHostFactory()
  return { host, ctx: { helpersDir: 'C:\\app\\engine\\win', killMs: 5, start: host.start }, lines: [] }
}

describe('what the host is asked to start', () => {
  it('runs the interpreter and its arguments with the cwd, the environment and the memory limit', () => {
    expect(hostedSpecOf(spec, 'C:\\h')).toEqual({
      python: spec.python,
      helpersDir: 'C:\\h',
      target: [spec.python, ...spec.args],
      cwd: 'C:\\job',
      env: { A: '1' },
      memLimitBytes: 5_000_000
    })
  })

  it('passes that to the start function, and names the process while it runs', async () => {
    const { host, ctx } = setup()
    const s = state()
    const run = runChild(s, ctx, spec, () => undefined)
    expect(host.last.spec).toEqual(hostedSpecOf(spec, ctx.helpersDir))
    expect(s.proc?.exited).toBe(false)
    host.last.exit(0)
    expect(await run).toEqual({ code: 0, lost: false, lastErrLine: '' })
    expect(s.proc).toBeNull()
  })
})

describe('output', () => {
  it('splits stdout into lines across chunks, takes CRLF, flushes the last partial line, drops NUL', async () => {
    const { host, ctx, lines } = setup()
    const run = runChild(state(), ctx, spec, (l) => lines.push(l))
    host.last.say('some log\nRULZ_PROG')
    host.last.say('RESS=0/2\r\nRULZ_PROGRESS=1/2\n')
    host.last.say('he\0llo')
    host.last.exit(0)
    await run
    expect(lines).toEqual(['some log', 'RULZ_PROGRESS=0/2', 'RULZ_PROGRESS=1/2', 'hello'])
  })

  it('keeps the last non-empty stderr line', async () => {
    const { host, ctx } = setup()
    const run = runChild(state(), ctx, spec, () => undefined)
    host.last.err('Traceback (most recent call last):\n  File "x"\nImportError: no comfy\n\n')
    host.last.exit(1)
    expect(await run).toEqual({ code: 1, lost: false, lastErrLine: 'ImportError: no comfy' })
  })
})

describe('start', () => {
  it('does not start anything when the job was cancelled already', async () => {
    const { host, ctx } = setup()
    const s = state()
    s.cancelled = true
    expect(await runChild(s, ctx, spec, () => undefined)).toEqual({ code: null, lost: false, lastErrLine: '' })
    expect(host.runs).toEqual([])
  })

  it('says so when the start itself fails, or the host could not start the program', async () => {
    const a = setup()
    a.host.throwOnStart = new Error('spawn EACCES')
    await expect(runChild(state(), a.ctx, spec, () => undefined)).rejects.toThrow('The program could not be started: spawn EACCES')
    expect(a.host.runs).toEqual([])

    const b = setup()
    b.host.holdName = true
    const run = runChild(state(), b.ctx, spec, () => undefined)
    b.host.last.failStart('Windows did not allow a job object for the process, so it was not started (error 5).')
    await expect(run).rejects.toThrow('did not allow a job object')
  })

  it('a program that ended before the host named it is not an error when the job was cancelled', async () => {
    const { host, ctx } = setup()
    host.holdName = true
    const s = state()
    const run = runChild(s, ctx, spec, () => undefined)
    s.cancelled = true
    // Before winhost's first line the host skips Ctrl+C and closes the job's stdin at once.
    host.last.onStop = (h) => {
      h.closeStdin()
      return { exited: true, step: 'stdin-closed' }
    }
    await stopChild(s, ctx)
    expect(host.last.stops).toHaveLength(1)
    expect(host.last.stdinClosed).toBe(1)
    // winhost ends without its first line once its stdin is closed
    host.last.failStart('The program ended before it started (exit code 5).', 5)
    expect(await run).toMatchObject({ code: 5, lost: false })
  })
})

describe('stop', () => {
  it('asks the host for Ctrl+C, then closing the job, then taskkill, each after killMs', async () => {
    const { host, ctx } = setup()
    const s = state()
    const run = runChild(s, ctx, spec, () => undefined)
    await stopChild(s, ctx)
    expect(host.last.stops).toEqual([{ ctrlCTimeoutMs: 5, closeTimeoutMs: 5, killTimeoutMs: 5 }])
    expect(await run).toEqual({ code: CTRL_C_EXIT, lost: false, lastErrLine: '' })
  })

  it('stops a job once, however often it is asked, and does nothing without a process or after the exit', async () => {
    const { host, ctx } = setup()
    const s = state()
    await stopChild(s, ctx) // nothing running
    const run = runChild(s, ctx, spec, () => undefined)
    host.last.onStop = () => new Promise(() => undefined) // a stop that takes for ever
    void stopChild(s, ctx)
    void stopChild(s, ctx)
    await settle()
    expect(host.last.stops).toHaveLength(1)
    host.last.exit(0)
    await run
    await stopChild(s, ctx)
    expect(host.last.stops).toHaveLength(1)
  })

  it('gives up on a process that no step could end, and says it is lost', async () => {
    const { host, ctx } = setup()
    host.onStop = () => ({ exited: false, step: 'taskkill' })
    const s = state()
    const run = runChild(s, ctx, spec, () => undefined)
    await stopChild(s, ctx)
    expect(await run).toEqual({ code: null, lost: true, lastErrLine: '' })
    expect(host.last.stdinClosed).toBe(1)
    expect(s.proc).toBeNull()
  })
})

describe('out of memory', () => {
  it.each([
    [3221225495, true], // 0xC0000017 no memory
    [3221225773, true], // 0xC000012D commit limit
    [-1073741801, true], // the same as a signed number
    [-1073741523, true],
    [0, false],
    [1, false],
    [3, false],
    [3221225477, false], // access violation
    [null, false]
  ])('exit code %s: %s', (code, oom) => {
    expect(isOutOfMemoryExit(code)).toBe(oom)
  })

  it.each([
    ['MemoryError', true],
    ['RuntimeError: [enforce fail at alloc_cpu.cpp:121] data. DefaultCPUAllocator: not enough memory: you tried to allocate 4194304 bytes.', true],
    ['OSError: [WinError 1455] The paging file is too small for this operation to complete. Error loading "torch_cpu.dll"', true],
    ['RuntimeError: Failed to allocate memory', true],
    // seen at `import torch` under a job-object limit (2026-12-21): the last stderr line of a real run
    ['OpenBLAS error: Memory allocation still failed after 10 retries, giving up.', true],
    ['ImportError: DLL load failed while importing _C: The paging file is too small for this operation to complete.', true],
    ['ImportError: no comfy', false],
    ['', false]
  ])('the last stderr line %j: %s', (line, oom) => {
    expect(ranOutOfMemory(1, line)).toBe(oom)
  })

  it('an exit code of the system is enough, without any output', () => {
    expect(ranOutOfMemory(3221225495, '')).toBe(true)
  })
})

// ---- one real process: Windows only, CPU only, a few seconds ----
const HELPERS = fileURLToPath(new URL('../engine/win', import.meta.url))
const PYTHON = process.env.RULZ_TEST_PYTHON || 'python'
const pythonWorks = process.platform === 'win32' && spawnSync(PYTHON, ['-c', 'print(1)'], { windowsHide: true }).status === 0
const tmp: string[] = []
afterEach(() => {
  for (const d of tmp.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

describe.runIf(pythonWorks)('a real process through winhost', () => {
  it('runs a script, reads its lines and its exit code, and Ctrl+C ends a script that waits', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-childrun-'))
    tmp.push(dir)
    const quick = join(dir, 'quick.py')
    const slow = join(dir, 'slow.py')
    writeFileSync(quick, 'import sys\nprint("RULZ_PROGRESS=1/1", flush=True)\nprint("oops", file=sys.stderr, flush=True)\nsys.exit(3)\n')
    writeFileSync(slow, 'import signal, sys, time\nsignal.signal(signal.SIGINT, signal.SIG_DFL)\nprint("ready", flush=True)\ntime.sleep(60)\n')
    const ctx: ChildContext = { helpersDir: HELPERS, killMs: 4000 }
    const env = pythonEnv({ CUDA_VISIBLE_DEVICES: '-1' })

    const lines: string[] = []
    const r = await runChild(state(), ctx, { python: PYTHON, args: [quick], env }, (l) => lines.push(l))
    expect(r).toEqual({ code: 3, lost: false, lastErrLine: 'oops' })
    expect(lines).toEqual(['RULZ_PROGRESS=1/1'])

    const s = state()
    const seen: string[] = []
    const ready = new Promise<void>((resolve) => {
      void runChild(s, ctx, { python: PYTHON, args: [slow], env }, (l) => {
        seen.push(l)
        if (l === 'ready') resolve()
      }).then((o) => seen.push(`end ${o.lost ? 'lost' : 'exited'}`))
    })
    await ready
    const stopped = Date.now()
    await stopChild(s, ctx)
    for (let i = 0; i < 100 && !seen.some((x) => x.startsWith('end')); i++) await new Promise((res) => setTimeout(res, 50))
    expect(seen).toEqual(['ready', 'end exited'])
    expect(Date.now() - stopped).toBeLessThan(15_000)
  }, 60_000)
})
