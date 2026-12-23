import { spawnSync } from 'node:child_process'
import { mkdirSync, realpathSync, renameSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs'
import { join, win32 } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_MEASURE, type QuantMeasureRequest } from '@shared/quant'
import { probeAnswerIsGood, probeKey } from '../src/main/quant/probeCache'
import type { QuantService } from '../src/main/quant/service'
import { engineRun, finishBuild, GPUS, GPU_UUIDS, GUARD, lastJob, PROBE_OUT, setupWin, SHA, tick, until, type WinFake } from './quant-win-fakes'

// Second speed audit of Quantize: the probe's Python answer and the checksum of a source are used again while nothing
// they depend on changed, and nvidia-smi is asked its two questions at once.

const made: WinFake[] = []
afterEach(async () => {
  vi.restoreAllMocks()
  for (const f of made.splice(0)) {
    await f.svc.dispose()
    f.tree.cleanup()
  }
})
const win = (opts?: Parameters<typeof setupWin>[0]): WinFake => {
  const f = setupWin(opts)
  made.push(f)
  return f
}
interface Inner {
  hashSource(path: string, signal?: AbortSignal): Promise<{ sha: string; id: { size: bigint } | null }>
  hashes: Map<string, unknown>
  probed: unknown
  deviceFacts(d: { kind: string; index?: number }): Promise<unknown>
  runDevice(d: { kind: string; index?: number }): Promise<unknown>
}
const inner = (svc: QuantService): Inner => svc as unknown as Inner

describe("the probe's Python answer", () => {
  /** A venv with a python.exe, pyvenv.cfg and site-packages, set as ComfyUI's Python. */
  const venv = (f: WinFake): { root: string; exe: string; site: string } => {
    const root = win32.join(f.tree.dir, 'venv')
    const exe = win32.join(root, 'Scripts', 'python.exe')
    const site = win32.join(root, 'Lib', 'site-packages')
    mkdirSync(win32.dirname(exe), { recursive: true })
    mkdirSync(site, { recursive: true })
    writeFileSync(exe, 'exe')
    writeFileSync(win32.join(root, 'pyvenv.cfg'), 'home = C:\\Python312\ninclude-system-site-packages = false\n')
    f.tree.settings.python = exe
    return { root, exe, site }
  }

  it('is used again by the next opening; the Check button asks Python', async () => {
    let gpus = GPUS
    const f = win({ over: { listGpus: async () => gpus } })
    venv(f)
    const first = await f.svc.probe()
    expect(first.torch).toBe('2.8.0')
    expect(await f.svc.probe()).toEqual(first)
    expect(f.pythonCalls).toHaveLength(1)
    // What does not come from Python is read each time.
    gpus = []
    expect((await f.svc.probe()).gpus).toEqual([])
    expect(f.pythonCalls).toHaveLength(1)
    f.python = { code: 0, stdout: PROBE_OUT.replace('2.8.0', '2.9.0'), stderr: '' }
    expect((await f.svc.probe(true)).torch).toBe('2.9.0')
    expect((await f.svc.probe()).torch).toBe('2.9.0')
    expect(f.pythonCalls).toHaveLength(2)
  })

  it('is asked again when python.exe, pyvenv.cfg, site-packages or the ComfyUI folder changes', async () => {
    const f = win()
    const { root, exe, site } = venv(f)
    let n = 0
    const asksOnce = async (): Promise<void> => {
      n++
      for (let i = 0; i < 2; i++) await f.svc.probe()
      expect(f.pythonCalls).toHaveLength(n)
    }
    await asksOnce()
    utimesSync(site, 1_600_000_000, 1_600_000_000) // what pip does to the folder
    await asksOnce()
    writeFileSync(exe, 'other exe')
    await asksOnce()
    writeFileSync(win32.join(root, 'pyvenv.cfg'), 'home = C:\\Python313\n')
    await asksOnce()
    rmSync(win32.join(f.tree.comfy, 'comfy'), { recursive: true })
    await asksOnce()
  })

  it('is never kept without a site-packages folder or for a venv that uses the packages of another Python', async () => {
    const f = win()
    const { root, exe, site } = venv(f)
    expect(await probeKey(exe, null)).toContain('none')
    expect(await probeKey(exe, 'C:\\a')).not.toBe(await probeKey(exe, 'C:\\b'))
    writeFileSync(win32.join(root, 'pyvenv.cfg'), 'home = C:\\Python312\r\ninclude-system-site-packages = True\r\n')
    expect(await probeKey(exe, null)).toBeNull()
    await f.svc.probe()
    await f.svc.probe()
    expect(f.pythonCalls).toHaveLength(2)
    rmSync(win32.join(root, 'pyvenv.cfg'))
    expect(await probeKey(exe, null)).not.toBeNull()
    rmSync(site, { recursive: true })
    expect(await probeKey(exe, null)).toBeNull()
    expect(await probeKey(win32.join(root, 'gone.exe'), null)).toBeNull()
  })

  it('knows a portable Python, whose site-packages is beside python.exe', async () => {
    const f = win()
    const root = win32.join(f.tree.dir, 'python_embeded')
    mkdirSync(win32.join(root, 'Lib', 'site-packages'), { recursive: true })
    writeFileSync(win32.join(root, 'python.exe'), 'exe')
    expect(await probeKey(win32.join(root, 'python.exe'), null)).not.toBeNull()
  })

  it('only a fully good answer is kept', async () => {
    const good = (stdout: string, code: number | null = 0): boolean => probeAnswerIsGood({ code, stdout })
    expect(good(PROBE_OUT)).toBe(true)
    expect(good(PROBE_OUT.replaceAll('\n', '\r\n'))).toBe(true)
    expect(good(PROBE_OUT, 1)).toBe(false)
    expect(good(PROBE_OUT, null)).toBe(false)
    for (const key of ['TORCH', 'SAFETENSORS', 'PSUTIL']) {
      expect(good(PROBE_OUT.replace(`RULZ_${key}=`, `RULZ_${key}_ERR=`))).toBe(false)
      expect(good(PROBE_OUT.replace(new RegExp(`RULZ_${key}=.*`), `RULZ_${key}=`))).toBe(false)
    }
    const f = win()
    venv(f)
    f.python = { code: 0, stdout: PROBE_OUT.replace('RULZ_TORCH=', 'RULZ_TORCH_ERR='), stderr: '' }
    await f.svc.probe()
    f.python = { code: 0, stdout: PROBE_OUT, stderr: '' }
    expect((await f.svc.probe()).torch).toBe('2.8.0')
    expect(f.pythonCalls).toHaveLength(2)
  })

  it('is not kept when a package was installed while Python ran, nor over the answer of a later run', async () => {
    const answers: Array<(out: string) => void> = []
    const f = win({ over: { runPython: () => new Promise((r) => answers.push((stdout) => r({ code: 0, stdout, stderr: '' }))) } })
    const { site } = venv(f)
    const one = f.svc.probe()
    await until(() => answers.length === 1, 'the first run')
    utimesSync(site, 1_600_000_000, 1_600_000_000)
    answers[0](PROBE_OUT)
    await one
    expect(inner(f.svc).probed).toBeNull()

    const old = f.svc.probe()
    await until(() => answers.length === 2, 'the second run')
    const fresh = f.svc.probe(true)
    await until(() => answers.length === 3, 'the third run')
    answers[2](PROBE_OUT.replace('2.8.0', '2.9.0'))
    await fresh
    answers[1](PROBE_OUT)
    await old
    expect((await f.svc.probe()).torch).toBe('2.9.0')
    expect(answers).toHaveLength(3)
  })

  it('runs beside nvidia-smi, and cards that cannot be read stay unknown', async () => {
    let asked = false
    const f = win({
      over: {
        listGpus: async () => {
          asked = true
          throw new Error('no nvidia-smi')
        },
        runPython: async () => {
          await until(() => asked, 'nvidia-smi while Python runs')
          return { code: 0, stdout: PROBE_OUT, stderr: '' }
        }
      }
    })
    const p = await f.svc.probe()
    expect(p.torch).toBe('2.8.0')
    expect(p.gpus).toBeUndefined()
    expect(p.cuda).toBeNull()
  })
})

describe('the checksum of a source', () => {
  /** Lets the files made just now count as older than the time a coarse clock may miss. */
  const later = (ms = 60_000): void => {
    const real = Date.now
    vi.spyOn(Date, 'now').mockImplementation(() => real.call(Date) + ms)
  }

  it('is read once while the file is unchanged, and again after every kind of change', async () => {
    const f = win()
    later()
    const h = inner(f.svc)
    const first = await h.hashSource(f.source)
    expect(first).toMatchObject({ sha: SHA, id: { size: 4000n } })
    expect(await h.hashSource(f.source)).toEqual(first)
    expect(f.hashCalls).toHaveLength(1)
    // Other bytes with the same size and the old time put back.
    const st = statSync(f.source)
    await tick(20)
    writeFileSync(f.source, Buffer.alloc(4000, 1))
    utimesSync(f.source, st.atime, st.mtime)
    await h.hashSource(f.source)
    expect(f.hashCalls).toHaveLength(2)
    // Another file with the same size and time in its place.
    const other = win32.join(win32.dirname(f.source), 'other.safetensors')
    writeFileSync(other, Buffer.alloc(4000, 2))
    utimesSync(other, st.atime, st.mtime)
    renameSync(other, f.source)
    await h.hashSource(f.source)
    expect(f.hashCalls).toHaveLength(3)
    await h.hashSource(f.source)
    expect(f.hashCalls).toHaveLength(3)
  })

  it('is not kept for a file written a moment ago, one that changes meanwhile, a failed read or a stopped one', async () => {
    const f = win()
    const h = inner(f.svc)
    await h.hashSource(f.source)
    expect(h.hashes.size).toBe(0)
    later()
    let open: () => void = () => undefined
    f.hashGate = new Promise((r) => (open = r))
    const slow = h.hashSource(f.source)
    await until(() => f.hashCalls.length === 2, 'the read')
    writeFileSync(f.source, Buffer.alloc(4001))
    open()
    expect((await slow).id).toBeNull()
    expect(h.hashes.size).toBe(0)
    f.hashGate = new Promise(() => undefined)
    const stop = new AbortController()
    const stopped = h.hashSource(f.source, stop.signal)
    await until(() => f.hashCalls.length === 3, 'the read')
    stop.abort()
    await expect(stopped).rejects.toThrow(/stopped/)
    f.hashGate = null
    f.hashError = new Error('EIO')
    await expect(h.hashSource(f.source)).rejects.toThrow('EIO')
    expect(h.hashes.size).toBe(0)
  })

  it('is not kept for a network path or a drive without file numbers', async () => {
    const f = win()
    const may = (path: string, over: object = {}): Promise<boolean> =>
      (f.svc as unknown as { mayKeepHash(p: string, id: object, at: number): Promise<boolean> }).mayKeepHash(path, { dev: 1n, ino: 5n, size: 1n, mtimeNs: 1_000_000_000n, ctimeNs: 1_000_000_000n, ...over }, 10_000)
    expect(await may(f.source)).toBe(true)
    expect(await may('\\\\server\\share\\x.safetensors')).toBe(false)
    expect(await may(win32.join(f.tree.dir, 'gone'))).toBe(false)
    expect(await may(f.source, { ino: 0n })).toBe(false)
    expect(await may(f.source, { ctimeNs: 0n })).toBe(false)
    expect(await may(f.source, { ctimeNs: 8_001_000_000n })).toBe(false)
    expect(await may(f.source, { mtimeNs: 8_001_000_000n })).toBe(false)
    expect(await may(f.source, { ctimeNs: 8_000_000_000n })).toBe(true)
  })

  it('keeps the eight files used last', async () => {
    const f = win()
    later()
    const h = inner(f.svc)
    const files = Array.from({ length: 9 }, (_, i) => win32.join(f.models, 'diffusion_models', `m${i}.safetensors`))
    for (const p of files) writeFileSync(p, p)
    for (const p of files.slice(0, 8)) await h.hashSource(p)
    await h.hashSource(files[0])
    await h.hashSource(files[8])
    expect([...h.hashes.keys()]).toEqual([...files.slice(2, 8), files[0], files[8]])
  })

  it('serves a second build; a failed build is followed by a full read and a fresh look at Python', async () => {
    const f = win()
    later()
    const build = async (n: number): Promise<NonNullable<ReturnType<typeof engineRun>>> => {
      const builds = (): number => f.host.runs.filter((r) => r.spec.target[2] === 'build').length
      const before = builds()
      await f.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: `out${n}` })
      await until(() => builds() > before, 'build')
      return f.host.runs.filter((r) => r.spec.target[2] === 'build').at(-1)!
    }
    const ended = (): Promise<void> => until(() => lastJob(f).status !== 'running' && !f.svc.isBusy(), 'end')
    finishBuild(f, await build(1), 'out1')
    await ended()
    expect(lastJob(f).status).toBe('done')
    const h = await build(2)
    expect(f.hashCalls).toHaveLength(1)
    // The engine still gets the checksum file.
    expect(h.spec.env?.RULZ_SHA_CACHE).toBeTruthy()
    inner(f.svc).probed = { key: 'k', out: '' }
    h.err(`${GUARD}\n`)
    h.exit(2)
    await ended()
    expect(lastJob(f).status).toBe('error')
    expect(inner(f.svc).probed).toBeNull()
    await build(3)
    expect(f.hashCalls).toHaveLength(2)
  })
})

describe('nvidia-smi is asked its two questions at once', () => {
  it('for a form check and for a start; each keeps its own fallback', async () => {
    let going = 0
    let most = 0
    let fail = ''
    const ask = <T,>(name: string, answer: T) => async (): Promise<T> => {
      most = Math.max(most, ++going)
      await tick(20)
      going--
      if (fail === name) throw new Error('no answer')
      return answer
    }
    const caps = { 0: 8.9 }
    const f = win({ over: { listGpus: ask('gpus', GPUS), computeCaps: ask('caps', caps), gpuUuids: ask('uuids', GPU_UUIDS) } })
    const h = inner(f.svc)
    expect(await h.deviceFacts({ kind: 'gpu', index: 0 })).toEqual({ gpus: GPUS, caps })
    expect(most).toBe(2)
    most = 0
    const device = await h.runDevice({ kind: 'gpu', index: 0 })
    expect(JSON.stringify(device)).toContain(GPU_UUIDS[0])
    expect(most).toBe(2)
    fail = 'gpus'
    expect(await h.deviceFacts({ kind: 'gpu', index: 0 })).toEqual({ gpus: [], caps })
    fail = 'caps'
    expect(await h.deviceFacts({ kind: 'gpu', index: 0 })).toEqual({ gpus: GPUS, caps: {} })
    most = 0
    expect(await h.deviceFacts({ kind: 'cpu' })).toEqual({ gpus: [], caps: {} })
    expect(most).toBe(0)
  })

  it('a dependency that throws at once is a fallback too', async () => {
    const no = (): never => {
      throw new Error('no')
    }
    const f = win({ over: { listGpus: no, computeCaps: no } })
    expect(await inner(f.svc).deviceFacts({ kind: 'gpu', index: 0 })).toEqual({ gpus: [], caps: {} })
    const req: QuantMeasureRequest = { ...DEFAULT_MEASURE, device: { kind: 'gpu', index: 0 }, source: 'x.safetensors', workflowPath: '', prompts: ['a'], seeds: [1] }
    expect((await f.svc.checkMeasure(req)).issues.some((i) => i.level === 'block')).toBe(true)
  })
})

const PYTHON = process.env.RULZ_TEST_PYTHON || 'python'
const hasPython = spawnSync(PYTHON, ['-c', 'import sys; sys.exit(sys.version_info < (3, 10))'], { windowsHide: true, timeout: 60_000 }).status === 0

describe('mqo inspect without torch', () => {
  // The comparison with the real torch in there runs where torch is installed.
  it.skipIf(!hasPython)('engine/win/test_mqo_inspect.py passes', () => {
    const script = join(realpathSync(join(__dirname, '..')), 'engine', 'win', 'test_mqo_inspect.py')
    const r = spawnSync(PYTHON, [script], { env: { ...process.env, PYTHONUTF8: '1', PYTHONDONTWRITEBYTECODE: '1' }, windowsHide: true, encoding: 'utf8', timeout: 280_000 })
    expect(r.status, r.stderr).toBe(0)
  }, 300_000)
})

describe('the Quantize page', () => {
  it('asks for a fresh look only from the Check button and after an lpips install', async () => {
    const invoke = vi.fn(async (ch: string) => (ch === 'quant:installLpips' ? { installed: true, version: '0.1.4' } : { ok: false, installed: true }))
    ;(globalThis as { window?: unknown }).window = { rulz: { invoke, on: () => () => undefined } }
    const asked = (): unknown[] => invoke.mock.calls.filter((c) => c[0] === 'quant:probe').map((c) => (c as unknown[])[1])
    // By path at run time: this file is typechecked without DOM types.
    const path = '../src/renderer/src/stores/quant.ts'
    const { useQuant } = await import(/* @vite-ignore */ path)
    await useQuant.getState().probeOnOpen()
    expect(asked()).toEqual([false])
    await useQuant.getState().runProbe(true)
    await useQuant.getState().installLpips()
    expect(asked()).toEqual([false, true, true])
    delete (globalThis as { window?: unknown }).window
  }, 30_000)
})
