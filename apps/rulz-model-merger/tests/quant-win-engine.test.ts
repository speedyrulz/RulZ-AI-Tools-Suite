import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { readFileSync } from 'node:fs'
import { join, win32 } from 'node:path'
import { PassThrough } from 'node:stream'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
import type { ChildState } from '../src/main/proc/childRun'
import { parseManifest } from '../src/main/quant/scripts'
import {
  GUARD_MISSING_MESSAGE,
  GuardWatch,
  checkEngineHelpers,
  engineExitMessage,
  engineQuickFailure,
  engineSpec,
  gpuDevice,
  parseGpuUuids,
  runEngine,
  sha256File,
  verifyEngineFiles
} from '../src/main/quant/winEngine'
import { pythonOf } from '../src/main/server/launch'
import { startHostedProcess } from '../src/main/win/processHost'
import { ENGINE_GUARD, GPUS, GUARD } from './quant-win-fakes'

const ENGINE = join(__dirname, '..', 'engine')
const settings = { ...DEFAULT_SETTINGS.ownServer, comfyDir: 'C:\\ai\\ComfyUI' }
const JOB = 'C:\\base\\quant\\q-1'
const isProgress = (l: string): boolean => /\[mqo\] quantized \d+\/\d+ layers/.test(l)

afterEach(() => {
  vi.useRealTimers()
})

describe('engineSpec: what every engine run starts', () => {
  it('a CPU run: the wrapper with exactly mqo arguments, offline, its own ComfyUI user folder, no GPU and no name check', () => {
    const base = { PATH: 'C:\\Windows', rulz_expect_gpu: 'stale card', CUDA_VISIBLE_DEVICES: '0', HF_HUB_OFFLINE: '0' }
    const spec = engineSpec(settings, { helpersDir: 'C:\\app\\engine\\win', cwd: JOB, args: ['build', 'r.json', '--model', 'm', '--out', 'o'], device: { kind: 'cpu' } }, base)
    expect(spec.python).toBe(pythonOf(settings))
    expect(spec.python).toBe('C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe')
    expect(spec.args).toEqual(['C:\\app\\engine\\win\\mqo_run.py', 'build', 'r.json', '--model', 'm', '--out', 'o'])
    expect(spec.cwd).toBe(JOB)
    expect(spec.memLimitBytes).toBeUndefined()
    expect(spec.env).toMatchObject({
      PATH: 'C:\\Windows',
      HF_HUB_OFFLINE: '1',
      RULZ_MQO_USER_DIR: 'C:\\base\\quant\\q-1\\comfy-user',
      MQO_COMFY_ROOT: 'C:\\ai\\ComfyUI',
      CUDA_VISIBLE_DEVICES: '-1',
      PYTHONUTF8: '1',
      PYTHONUNBUFFERED: '1',
      CUDA_DEVICE_ORDER: 'PCI_BUS_ID'
    })
    // An inherited value (any case) never reaches a CPU run.
    expect(Object.keys(spec.env ?? {}).filter((k) => k.toUpperCase() === 'RULZ_EXPECT_GPU')).toEqual([])
    expect(Object.keys(spec.env ?? {}).filter((k) => k.toUpperCase() === 'HF_HUB_OFFLINE')).toEqual(['HF_HUB_OFFLINE'])
  })

  it('a GPU run sets RULZ_EXPECT_GPU to the exact name the app lists for that card', () => {
    const spec = engineSpec(settings, { helpersDir: 'C:\\h', cwd: JOB, args: ['measure', 'job'], device: gpuDevice(1, GPUS) }, { CUDA_VISIBLE_DEVICES: '0' })
    expect(spec.env?.RULZ_EXPECT_GPU).toBe('NVIDIA GeForce RTX 3090')
    expect(spec.env?.HF_HUB_OFFLINE).toBe('1')
    expect(spec.env?.RULZ_MQO_USER_DIR).toBe('C:\\base\\quant\\q-1\\comfy-user')
    // mqo picks the card by index itself; an inherited value is not passed on.
    expect(spec.env).not.toHaveProperty('CUDA_VISIBLE_DEVICES')
  })

  it('a GPU run also passes the card UUID nvidia-smi gave (cards of one model share a name); none without one, none on the CPU', () => {
    const uuids = parseGpuUuids('0, GPU-11111111-2222-3333-4444-555555555555\r\n1, GPU-66666666-7777-8888-9999-AAAAAAAAAAAA\r\nbad line\r\n')
    expect(uuids).toEqual({ 0: 'GPU-11111111-2222-3333-4444-555555555555', 1: 'GPU-66666666-7777-8888-9999-AAAAAAAAAAAA' })
    const two = [GPUS[1], { ...GPUS[1], index: 0 }]
    const spec = engineSpec(settings, { helpersDir: 'C:\\h', cwd: JOB, args: ['run'], device: gpuDevice(1, two, uuids) }, { RULZ_EXPECT_GPU_UUID: 'GPU-inherited' })
    expect(spec.env?.RULZ_EXPECT_GPU).toBe('NVIDIA GeForce RTX 3090')
    expect(spec.env?.RULZ_EXPECT_GPU_UUID).toBe('GPU-66666666-7777-8888-9999-AAAAAAAAAAAA')
    expect(spec.env?.RULZ_GPU_NAME_SHARED).toBe('1')
    // Two cards with one name and no UUID: the name check proves nothing, so the run is refused.
    expect(() => gpuDevice(1, two)).toThrow(/more than one NVIDIA GeForce RTX 3090, and the ID that tells them apart could not be read/)
    // Cards with their own names: the name is enough without a UUID.
    const noUuid = engineSpec(settings, { helpersDir: 'C:\\h', cwd: JOB, args: ['run'], device: gpuDevice(1, GPUS) }, { rulz_expect_gpu_uuid: 'GPU-inherited', RULZ_GPU_NAME_SHARED: '1' })
    expect(noUuid.env).not.toHaveProperty('RULZ_GPU_NAME_SHARED')
    expect(Object.keys(noUuid.env ?? {}).filter((k) => k.toUpperCase() === 'RULZ_EXPECT_GPU_UUID')).toEqual([])
    const cpu = engineSpec(settings, { helpersDir: 'C:\\h', cwd: JOB, args: ['run'], device: { kind: 'cpu' } }, { RULZ_EXPECT_GPU_UUID: 'GPU-inherited' })
    expect(Object.keys(cpu.env ?? {}).filter((k) => k.toUpperCase() === 'RULZ_EXPECT_GPU_UUID')).toEqual([])
  })

  it('refuses a GPU that is not in the list, or has no name (fails closed)', () => {
    expect(() => gpuDevice(5, GPUS)).toThrow(/GPU 5 is not in the list/)
    expect(() => gpuDevice(Number.NaN, GPUS)).toThrow(/not in the list/)
    expect(() => gpuDevice(0, [{ ...GPUS[0], name: '  ' }])).toThrow(/not in the list/)
    expect(() => engineSpec(settings, { helpersDir: 'C:\\h', cwd: JOB, args: ['run'], device: { kind: 'gpu', index: 0, name: '' } })).toThrow(/no index or name/)
    expect(() => engineSpec(settings, { helpersDir: 'C:\\h', cwd: JOB, args: [], device: { kind: 'cpu' } })).toThrow(/No engine command/)
  })
})

describe('GuardWatch: the memory-guard rule', () => {
  it('the wrapper marker on stderr first: progress is fine, and exit 0 counts', () => {
    const stop = vi.fn()
    const g = new GuardWatch('build', isProgress, stop)
    g.line(GUARD, 'err')
    g.line('[mqo] quantized 1/2 layers', 'err')
    expect(g.end(0)).toBeNull()
    expect(g.guardLine).toBe(GUARD)
    expect(stop).not.toHaveBeenCalled()
  })

  it('progress on stderr before the guard line stops the run at once', () => {
    const stop = vi.fn()
    const g = new GuardWatch('verify', isProgress, stop)
    g.line('[mqo] quantized 1/2 layers', 'err')
    expect(stop).toHaveBeenCalledWith(GUARD_MISSING_MESSAGE)
    expect(g.end(0)).toBe(GUARD_MISSING_MESSAGE)
  })

  it('"RAM guard is off" fails the run, even after the guard line', () => {
    const stop = vi.fn()
    const g = new GuardWatch('calibrate', isProgress, stop)
    g.line('mqo: warning: /proc is not available here, so the RAM guard is off', 'err')
    expect(stop).toHaveBeenCalledTimes(1)
    expect(g.failure).toBe(GUARD_MISSING_MESSAGE)
  })

  it('only the marker on stderr counts: a guard line or marker on stdout, or the engine wording, never does', () => {
    const stop = vi.fn()
    const faked = new GuardWatch('run', isProgress, stop)
    faked.line(GUARD, 'out')
    faked.line(ENGINE_GUARD, 'out')
    faked.line(ENGINE_GUARD, 'err')
    faked.line(`noise ${GUARD}`, 'err')
    expect(faked.guardLine).toBeNull()
    expect(faked.end(0)).toBe(GUARD_MISSING_MESSAGE)

    // Progress first on stdout, then the marker on stderr: the wrapper guarantees the guard started before any model
    // loaded (it exits 88 otherwise), so no timing guess is made across the two pipes.
    const ok = new GuardWatch('run', isProgress, stop)
    ok.line('[mqo] quantized 1/2 layers', 'out')
    ok.line(GUARD, 'err')
    expect(stop).not.toHaveBeenCalled()
    expect(ok.end(0)).toBeNull()

    // "RAM guard is off" on stdout is model output, not the engine's warning.
    const out = new GuardWatch('run', isProgress, stop)
    out.line(GUARD, 'err')
    out.line('so the RAM guard is off', 'out')
    expect(out.end(0)).toBeNull()
    expect(stop).not.toHaveBeenCalled()
  })

  it('a guarded command that exits 0 without the guard line failed; a failed exit keeps its own message', () => {
    expect(new GuardWatch('measure', isProgress, vi.fn()).end(0)).toBe(GUARD_MISSING_MESSAGE)
    expect(new GuardWatch('measure', isProgress, vi.fn()).end(2)).toBeNull()
  })

  it('commands that load no model are not held to the rule', () => {
    const stop = vi.fn()
    const g = new GuardWatch('inspect', isProgress, stop)
    g.line('[mqo] quantized 1/2 layers', 'err')
    expect(g.end(0)).toBeNull()
    expect(stop).not.toHaveBeenCalled()
  })
})

describe('engineExitMessage', () => {
  it('exit 86 names the limit line the guard printed and what it saw', () => {
    const lines = [ENGINE_GUARD, GUARD, 'mqo: RAM guard stopped the run (exit 86): only 3.9 GB available (floor 4.0 GB)']
    expect(engineExitMessage(86, lines, GUARD)).toBe(
      'The memory guard stopped the run before this PC ran out of memory (its limit: stop at 30.0 GB used by mqo or under 4.0 GB available). only 3.9 GB available (floor 4.0 GB). Close other programs and try again.'
    )
    // A stop at the guard's first check comes before its limit line.
    expect(engineExitMessage(86, ['mqo: RAM guard stopped the run (exit 86): only 1.0 GB available'], null)).toBe(
      'The memory guard stopped the run before it began: only 1.0 GB available. Close other programs and try again.'
    )
  })

  it('exit 87 names the expected and the reported GPU', () => {
    expect(engineExitMessage(87, ['mqo_run: wrong GPU: expected NVIDIA GeForce RTX 5090, got NVIDIA GeForce RTX 3090'], null)).toBe(
      'The run was stopped before any model was loaded: the engine sees the GPU "NVIDIA GeForce RTX 3090", not the chosen "NVIDIA GeForce RTX 5090".'
    )
    expect(engineExitMessage(87, [], null)).toMatch(/could not confirm that it uses the chosen GPU/)
  })

  it('exit 88: the wrapper refused to set up the guard', () => {
    expect(engineExitMessage(88, ['mqo_run: engine ramguard changed, refusing to run'], null)).toBe(
      'The memory guard could not be set up, so the run was refused: engine ramguard changed, refusing to run. Reinstall the app if this happens again.'
    )
    // The guard never started because the command stopped on a checked error first: that error is the message.
    expect(engineExitMessage(88, ['mqo: error: job.local must be an object', 'mqo_run: memory guard did not start (the engine ended with exit code 2)'], null)).toBe('mqo: job.local must be an object')
    expect(engineExitMessage(88, ['mqo_run: memory guard did not start'], null)).toBe(
      'The memory guard could not be set up, so the run was refused: memory guard did not start. Reinstall the app if this happens again.'
    )
  })

  it('checked errors, interrupts, out of memory and crashes', () => {
    expect(engineExitMessage(2, ['mqo: error: the recipe does not match this model'], GUARD)).toBe('mqo: the recipe does not match this model')
    expect(engineExitMessage(130, [], GUARD)).toBe('The run was interrupted.')
    expect(engineExitMessage(1, ['Traceback', 'MemoryError'], GUARD)).toMatch(/ran out of memory/)
    expect(engineExitMessage(3221225495, ['x'], GUARD)).toMatch(/ran out of memory/)
    expect(engineExitMessage(1, ['Traceback', 'ValueError: bad'], GUARD)).toBe('mqo crashed (exit code 1). Last log lines:\nTraceback\nValueError: bad')
    expect(engineExitMessage(null, [], null)).toBe('mqo did not finish.')
    expect(engineQuickFailure(2, ['mqo: error: not a safetensors file'])).toBe('not a safetensors file')
    expect(engineQuickFailure(null, [])).toBe('The engine did not answer in time.')
  })
})

describe('the bundled engine, checked in place', () => {
  it('every file of MQO_VERSION.json matches, byte for byte (no copy is made)', async () => {
    const manifest = parseManifest(readFileSync(join(ENGINE, 'MQO_VERSION.json'), 'utf8'))
    await expect(verifyEngineFiles(ENGINE, manifest)).resolves.toBeUndefined()
  })

  it('a changed or missing engine file is refused', async () => {
    const manifest = parseManifest(readFileSync(join(ENGINE, 'MQO_VERSION.json'), 'utf8'))
    const first = Object.keys(manifest.files).sort()[0]
    const changed = async (p: string): Promise<Buffer> => (p.endsWith(win32.join(...first.split('/'))) ? Buffer.from('x') : readFileSync(p))
    await expect(verifyEngineFiles(ENGINE, manifest, changed)).rejects.toThrow(`The bundled engine file ${first} does not match its checksum`)
    await expect(verifyEngineFiles(join(ENGINE, 'nope'), manifest)).rejects.toThrow(/is missing/)
  })

  it('the Windows helpers are there; a missing wrapper is named', async () => {
    await expect(checkEngineHelpers(join(ENGINE, 'win'))).resolves.toBeUndefined()
    await expect(checkEngineHelpers(join(ENGINE, 'mqo'))).rejects.toThrow(/mqo_run\.py is missing/)
  })

  it('sha256File reads a file and stops when asked', async () => {
    const p = join(ENGINE, 'MQO_VERSION.json')
    const { createHash } = await import('node:crypto')
    expect(await sha256File(p)).toBe(createHash('sha256').update(readFileSync(p)).digest('hex'))
    const ac = new AbortController()
    ac.abort()
    await expect(sha256File(p, ac.signal)).rejects.toThrow(/stopped/)
  })
})

/** A winhost stand-in (the real HostedProcess runs on it): the test says what it prints and when it ends. */
class FakeChild extends EventEmitter {
  stdin = new PassThrough()
  stdout = new PassThrough()
  stderr = new PassThrough()
  pid = 4321
  end(code: number | null = 0): void {
    this.emit('exit', code, null)
    this.emit('close', code, null)
  }
}

describe('runEngine through the real process host', () => {
  const CREATED = '2026-12-21T16:22:32.2320520Z'
  const INFO_LINE = `{"event":"winhost","winhost_pid":4321,"target_pid":50,"real_pid":51,"real_created":"${CREATED}","launcher":true,"mem_limit":0}\n`

  function host(opts: { ctrlCEnds?: boolean; stdinEnds?: boolean; killEnds?: boolean } = {}) {
    const c = new FakeChild()
    const calls: string[] = []
    c.stdin.on('finish', () => {
      calls.push('stdin-closed')
      if (opts.stdinEnds) setTimeout(() => c.end(1), 1)
    })
    const start = (spec: Parameters<typeof startHostedProcess>[0]) =>
      startHostedProcess(spec, {
        spawn: () => c as unknown as ChildProcess,
        sendCtrlC: async (pid, created) => {
          calls.push(`ctrl-c ${pid} ${created}`)
          if (opts.ctrlCEnds) setTimeout(() => c.end(3221225786), 1)
          return 0
        },
        endHost: () => {
          calls.push('end-host')
          if (opts.killEnds) setTimeout(() => c.end(1), 1)
          return true
        },
        drainMs: 5
      })
    return { c, calls, ctx: { helpersDir: 'C:\\app\\engine\\win', killMs: 20, start } }
  }
  const spec = engineSpec(settings, { helpersDir: 'C:\\app\\engine\\win', cwd: JOB, args: ['build', 'r', '--model', 'm', '--out', 'o'], device: { kind: 'cpu' } }, {})

  it('reads both streams, keeps the guard line and the stdout, and returns the exit code', async () => {
    const { c, ctx } = host()
    const state: ChildState = { proc: null, cancelled: false }
    const seen: string[] = []
    const p = runEngine(state, ctx, spec, { command: 'build', isProgress, onLine: (l, s) => seen.push(`${s}:${l}`) })
    c.stdout.write(INFO_LINE)
    c.stderr.write(`${GUARD}\n[mqo] quantized 1/1 layers\n`)
    c.stdout.write('{"bytes": 1}\n')
    await new Promise((r) => setTimeout(r, 5))
    c.end(0)
    const r = await p
    expect(r).toMatchObject({ code: 0, lost: false, guardLine: GUARD, guardFailure: null, timedOut: false, stdout: '{"bytes": 1}\n' })
    expect(seen).toEqual([`err:${GUARD}`, 'err:[mqo] quantized 1/1 layers', 'out:{"bytes": 1}'])
    expect(state.proc).toBeNull()
  })

  it('a guard violation stops the run: Ctrl+C to the real process (number and creation time) first', async () => {
    const { c, calls, ctx } = host({ ctrlCEnds: true })
    const state: ChildState = { proc: null, cancelled: false }
    const p = runEngine(state, ctx, spec, { command: 'build', isProgress })
    c.stdout.write(INFO_LINE)
    await new Promise((r) => setTimeout(r, 5))
    c.stderr.write('[mqo] quantized 1/9 layers\n')
    const r = await p
    expect(calls).toEqual([`ctrl-c 51 ${CREATED}`])
    expect(r.guardFailure).toBe(GUARD_MISSING_MESSAGE)
    expect(r.lost).toBe(false)
  })

  it('a program that ignores Ctrl+C: the job is closed, then the host is ended; old: SIGINT, then SIGKILL after the wait', async () => {
    const { c, calls, ctx } = host({ killEnds: true })
    const state: ChildState = { proc: null, cancelled: false }
    const p = runEngine(state, ctx, spec, { command: 'build', isProgress })
    c.stdout.write(INFO_LINE)
    await new Promise((r) => setTimeout(r, 5))
    state.cancelled = true
    const { stopChild } = await import('../src/main/proc/childRun')
    await stopChild(state, ctx)
    const r = await p
    expect(calls).toEqual([`ctrl-c 51 ${CREATED}`, 'stdin-closed', 'end-host'])
    expect(r.lost).toBe(false)
  })

  it('when nothing ends it, the wait is given up (lost): the caller keeps every file', async () => {
    const { c, calls, ctx } = host()
    const state: ChildState = { proc: null, cancelled: false }
    const p = runEngine(state, ctx, spec, { command: 'build', isProgress })
    c.stdout.write(INFO_LINE)
    await new Promise((r) => setTimeout(r, 5))
    state.cancelled = true
    const { stopChild } = await import('../src/main/proc/childRun')
    await stopChild(state, ctx)
    const r = await p
    expect(calls).toEqual([`ctrl-c 51 ${CREATED}`, 'stdin-closed', 'end-host'])
    expect(r.lost).toBe(true)
  })

  it('a run cancelled before it started starts nothing', async () => {
    const start = vi.fn()
    const r = await runEngine({ proc: null, cancelled: true }, { helpersDir: 'C:\\h', killMs: 5, start }, spec, { command: 'build' })
    expect(start).not.toHaveBeenCalled()
    expect(r.code).toBeNull()
  })

  it('a timeout before the host named the process reports the timeout, not a failed start', async () => {
    const { ctx, calls } = host({ stdinEnds: true })
    const r = await runEngine({ proc: null, cancelled: false }, ctx, spec, { command: 'inspect', timeoutMs: 10 })
    // No process number yet: no Ctrl+C, the job is closed at once.
    expect(calls).toEqual(['stdin-closed'])
    expect(r.timedOut).toBe(true)
    expect(r.lost).toBe(false)
  })

  it('a timeout stops the run', async () => {
    const { c, ctx } = host({ ctrlCEnds: true })
    const p = runEngine({ proc: null, cancelled: false }, ctx, spec, { command: 'inspect', timeoutMs: 10 })
    c.stdout.write(INFO_LINE)
    const r = await p
    expect(r.timedOut).toBe(true)
  })
})
