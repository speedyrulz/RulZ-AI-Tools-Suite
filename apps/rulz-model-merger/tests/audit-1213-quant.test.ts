// Regression tests for the 2026-12-13 audit findings in the quantize service (B1-B4, B6 and the move caller).
// B5 (a rental check without its end line) is tested in quant-vast-service.test.ts, which has the vast fake.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { closeSync, existsSync, mkdirSync, mkdtempSync, openSync, readdirSync, readFileSync, rmSync, writeFileSync, ftruncateSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, win32 } from 'node:path'
import { PassThrough } from 'node:stream'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
import { DEFAULT_MEASURE, type QuantInspect, type QuantJob, type QuantMeasureRequest } from '@shared/quant'
import { QuantService, type QuantServiceDeps } from '../src/main/quant/service'
import { MoveUnfinishedError } from '../src/main/merge/modelFiles'
import { createWslRunner, type WslRunner } from '../src/main/server/wsl'
import { startHostedProcess } from '../src/main/win/processHost'
import { pythonOf } from '../src/main/server/launch'
import { GPUS, engineRun, finishBuild, lastJob, setupWin, type WinFake } from './quant-win-fakes'

const fsState = vi.hoisted(() => ({ failWrite: false }))
const cp = vi.hoisted(() => ({ children: [] as unknown[] }))

// A write that fails half way, only when a test says so.
vi.mock('node:fs/promises', async (orig) => {
  const actual = await orig<typeof import('node:fs/promises')>()
  return {
    ...actual,
    default: actual,
    writeFile: async (p: never, d: never, o: never): Promise<void> => {
      if (fsState.failWrite) {
        await actual.writeFile(p, String(d).slice(0, 5), o)
        throw new Error('disk full')
      }
      return actual.writeFile(p, d, o)
    }
  }
})

// wsl.exe is never started: the fake child is driven by the test.
vi.mock('node:child_process', async () => {
  const { EventEmitter: EE } = await import('node:events')
  return {
    spawn: () => {
      const child = Object.assign(new EE(), { stdout: new EE(), stderr: new EE(), kill: () => true })
      cp.children.push(child)
      return child
    }
  }
})

const MODELS = '/home/jeff/ComfyUI/models'
const INSTALL = '/home/jeff/.rulz-model-merger/mqo/abcdef012345'
const RUNDIR = '/home/jeff/.rulz-model-merger/quant/q-test-1'
const WF_PATH = 'C:\\w\\flow.json'
const manifest = { commit: 'abcdef0123456789abcdef0123456789abcdef01', version: '0.1.0', files: { 'mqo/a.py': 'b'.repeat(64) } }

const workflow = (): Record<string, unknown> => ({
  '1': { class_type: 'UNETLoader', inputs: { unet_name: 'a.safetensors', weight_dtype: 'default' } },
  '2': { class_type: 'CLIPLoader', inputs: { clip_name: 'enc.safetensors', type: 'qwen_image', device: 'default' } },
  '3': { class_type: 'VAELoader', inputs: { vae_name: 'sub/vae.safetensors' } },
  '4': { class_type: 'CLIPTextEncode', inputs: { text: 'a fox', clip: ['2', 0] } },
  '5': { class_type: 'ConditioningZeroOut', inputs: { conditioning: ['4', 0] } },
  '6': { class_type: 'CFGGuider', inputs: { model: ['1', 0], positive: ['4', 0], negative: ['5', 0], cfg: 1 } },
  '7': { class_type: 'KSamplerSelect', inputs: { sampler_name: 'euler' } },
  '8': { class_type: 'ManualSigmas', inputs: { sigmas: '1.0, 0.5, 0' } },
  '9': { class_type: 'RandomNoise', inputs: { noise_seed: 1 } },
  '10': { class_type: 'EmptyLatentImage', inputs: { width: 512, height: 512, batch_size: 1 } },
  '11': { class_type: 'SamplerCustomAdvanced', inputs: { noise: ['9', 0], guider: ['6', 0], sampler: ['7', 0], sigmas: ['8', 0], latent_image: ['10', 0] } },
  '12': { class_type: 'VAEDecode', inputs: { samples: ['11', 0], vae: ['3', 0] } },
  '13': { class_type: 'SaveImage', inputs: { images: ['12', 0], filename_prefix: 'x' } }
})

const inspectData = (): QuantInspect => ({
  layers: [{ name: 'l0', block: 'b', kind: 'attn', shape: [8, 8], params: 64, allowed: ['bf16', 'int8_convrot', 'nvfp4'], bytes: { bf16: 128, int8_convrot: 70, nvfp4: 40 }, dtype: 'bf16', protected: null }],
  total_params: 64,
  total_bytes: 128,
  tensor_count: 1,
  orig_dtype: 'bf16',
  arch: 'x',
  non_quantizable_bytes: 10,
  already_quantized: false,
  notes: []
})

interface Call {
  distro: string
  script: string
}
interface Spawned extends Call {
  out: (t: string) => void
  outBuf: (b: Buffer) => void
  close: (code: number | null) => void
}
interface Fake {
  svc: QuantService
  runs: Call[]
  spawned: Spawned[]
  written: Array<{ path: string; text: string }>
  jobs: QuantJob[]
  cfg: { distro: string }
  moveResult: { code: number | null; stdout: string; stderr: string }
  /** Holds the first run whose script contains this text until `release` is called. */
  gate: { on: string; hit: boolean; release: () => void } | null
}

function setup(over: Partial<QuantServiceDeps> = {}): Fake {
  const f = {} as Fake
  f.runs = []
  f.spawned = []
  f.written = []
  f.jobs = []
  f.cfg = { distro: 'Old-Distro' }
  f.gate = null
  f.moveResult = { code: 0, stdout: `RULZ_SIDECAR=${MODELS}/diffusion_models/quantized/out.safetensors.recipe.json\nRULZ_MOVED=${MODELS}/diffusion_models/quantized/out.safetensors\n`, stderr: '' }
  const wsl: WslRunner = {
    run: async (distro, script) => {
      f.runs.push({ distro, script })
      if (f.gate && !f.gate.hit && script.includes(f.gate.on)) {
        f.gate.hit = true
        await new Promise<void>((r) => {
          f.gate!.release = r
        })
      }
      if (script.includes('RULZ_RUNDIR')) return { code: 0, stdout: `RULZ_RUNDIR=${RUNDIR}\n`, stderr: '' }
      if (script.includes('RULZ_INSTALLED')) return { code: 0, stdout: `RULZ_INSTALL=${INSTALL}\nRULZ_INSTALLED=skip\n`, stderr: '' }
      if (script.includes('RULZ_COMFYROOT')) return { code: 0, stdout: 'RULZ_COMFYROOT=/home/jeff/ComfyUI\n', stderr: '' }
      if (script.includes('RULZ_CHK_')) return { code: 0, stdout: 'RULZ_CHK_SYSTEMD=1\nRULZ_CHK_LPIPS=0.1.4\n', stderr: '' }
      if (script.includes('RULZ_XFILE')) {
        const out: string[] = []
        const present = new Set([`${MODELS}/text_encoders/enc.safetensors`, `${MODELS}/vae/sub/vae.safetensors`])
        script.split('\n').forEach((line) => {
          const m = /^for P in (.*); do if/.exec(line)
          if (!m) return
          const idx = /RULZ_XFILE\|(\d+)\|/.exec(line)![1]
          const hit = [...m[1].matchAll(/'([^']*)'/g)].map((x) => x[1]).find((c) => present.has(c))
          if (hit) out.push(`RULZ_XFILE|${idx}|${hit}`)
        })
        return { code: 0, stdout: `${out.join('\n')}\n`, stderr: '' }
      }
      if (script.includes('RULZ_SIZE')) return { code: 0, stdout: 'RULZ_SIZE=4000\nRULZ_AVAIL=999999999999\n', stderr: '' }
      if (script.includes('-m mqo')) return { code: 0, stdout: JSON.stringify({ ...inspectData(), metadata: {} }), stderr: '' }
      if (script.includes('RULZ_DU=')) return { code: 0, stdout: 'RULZ_DU=4096\n', stderr: '' }
      if (script.includes('mv -n')) return f.moveResult
      if (script.includes('RULZ_PYTHON') || script.includes('RULZ_COMFYDIR')) {
        return { code: 0, stdout: 'RULZ_COMFYDIR=1\nRULZ_PYTHON=3.12.3\nRULZ_TORCH=2.8.0\nRULZ_SAFETENSORS=0.6\nRULZ_NVIDIA=1\nRULZ_SYSTEMD=1\n', stderr: '' }
      }
      if (script.includes('RULZ_GONE') || script.includes('rm -f --')) return { code: 0, stdout: '', stderr: '' }
      return { code: 0, stdout: `${MODELS}\n`, stderr: '' }
    },
    spawn: (distro, script) => {
      const child = Object.assign(new EventEmitter(), { stdout: new EventEmitter(), stderr: new EventEmitter() })
      f.spawned.push({
        distro,
        script,
        out: (t) => child.stdout.emit('data', Buffer.from(t)),
        outBuf: (b) => child.stdout.emit('data', b),
        close: (code) => child.emit('close', code)
      })
      return child as never
    }
  }
  f.svc = new QuantService({
    wsl,
    settings: () => ({ ...DEFAULT_SETTINGS.ownServer, comfyDir: '/home/jeff/ComfyUI', python: 'venv/bin/python', modelsDir: '', distro: f.cfg.distro }),
    appVersion: '9.9.9',
    engineDir: () => 'C:\\app\\engine',
    readManifest: () => JSON.stringify(manifest),
    newId: () => 'q-test-1',
    now: () => 1000,
    toUnc: (_d, p) => `UNC:${p}`,
    writeText: async (path, text) => {
      f.written.push({ path, text })
    },
    killMs: 20,
    logMs: 5,
    progressMs: 0,
    listGpus: async () => [{ index: 1, name: 'NVIDIA GeForce RTX 5090', busId: '0000:01:00.0', memoryUsedMiB: 500, memoryTotalMiB: 32000, utilizationPct: 0, temperatureC: 40 }],
    computeCaps: async () => ({}),
    // Never the real nvidia-smi.
    gpuUuids: async () => ({}),
    ownServerGpu: () => null,
    // Never the real ComfyUI server on port 8188.
    comfyServerStats: async () => null,
    readFileText: async (p) => {
      if (p === WF_PATH) return JSON.stringify(workflow())
      throw new Error('ENOENT')
    },
    readText: async () => {
      throw new Error('nope')
    },
    ...over
  })
  f.svc.on('job', (j: QuantJob) => f.jobs.push(j))
  return f
}

const tick = (ms = 10): Promise<void> => new Promise((r) => setTimeout(r, ms))
async function until(cond: () => boolean, label: string): Promise<void> {
  for (let i = 0; i < 400; i++) {
    if (cond()) return
    await tick(5)
  }
  throw new Error(`timed out waiting for ${label}`)
}

const mreq = (over: Partial<QuantMeasureRequest> = {}): QuantMeasureRequest => ({
  ...DEFAULT_MEASURE,
  source: 'x.safetensors',
  workflowPath: WF_PATH,
  prompts: ['a red fox', 'a cat'],
  seeds: [1, 2, 3],
  device: { kind: 'gpu', index: 1 },
  ...over
})

const INFO_LINE = '{"event":"winhost","winhost_pid":4321,"target_pid":50,"real_pid":51,"real_created":"2026-12-21T16:22:32.2320520Z","launcher":true,"mem_limit":0}\n'

/** The Windows fake (quick quantize and mix builds run on Windows): one per test, cleaned up after it. */
const wins: WinFake[] = []
function win(over: Partial<QuantServiceDeps> = {}): WinFake {
  const f = setupWin({ over })
  wins.push(f)
  return f
}

const dirs: string[] = []
function scratch(): string {
  const d = mkdtempSync(join(tmpdir(), 'audit1213-quant-'))
  dirs.push(d)
  return d
}
afterEach(async () => {
  fsState.failWrite = false
  cp.children.length = 0
  for (const f of wins.splice(0)) {
    await f.svc.dispose()
    f.tree.cleanup()
  }
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

describe('B1 multi-byte characters split across pipe chunks', () => {
  it('the WSL runner keeps a character that is cut between two chunks', async () => {
    const p = createWslRunner().run('Old-Distro', 'echo hi\n', { timeoutMs: 5000 })
    const child = cp.children[0] as EventEmitter & { stdout: EventEmitter; stderr: EventEmitter }
    const bytes = Buffer.from('caf\u00e9 \u4e2d\u6587\n', 'utf8')
    // Cut inside the e-acute (2 bytes) and inside the first CJK character (3 bytes).
    child.stdout.emit('data', bytes.subarray(0, 4))
    child.stdout.emit('data', bytes.subarray(4, 7))
    child.stdout.emit('data', bytes.subarray(7))
    const err = Buffer.from('\u00fcber\n', 'utf8')
    child.stderr.emit('data', err.subarray(0, 1))
    child.stderr.emit('data', err.subarray(1))
    child.emit('close', 0)
    const r = await p
    expect(r.stdout).toBe('caf\u00e9 \u4e2d\u6587\n')
    expect(r.stderr).toBe('\u00fcber\n')
  })

  it('a build keeps a character that is cut between two chunks (Windows: through the real process host)', async () => {
    // Old: the WSL hash script's output, decoded by runTracked. Now: the engine's output, decoded by the process host.
    const child = Object.assign(new EventEmitter(), { stdin: new PassThrough(), stdout: new PassThrough(), stderr: new PassThrough(), pid: 4321 })
    const f = win({
      start: (spec) =>
        startHostedProcess(spec, {
          spawn: () => {
            if (spec.target[2] === 'inspect') {
              const c = Object.assign(new EventEmitter(), { stdin: new PassThrough(), stdout: new PassThrough(), stderr: new PassThrough(), pid: 1 })
              setTimeout(() => {
                c.stdout.write(`${INFO_LINE}${JSON.stringify(inspectData())}\n`)
                setTimeout(() => {
                  c.emit('exit', 0, null)
                  c.emit('close', 0, null)
                }, 5)
              }, 0)
              return c as unknown as ChildProcess
            }
            return child as unknown as ChildProcess
          },
          sendCtrlC: async () => 0,
          drainMs: 5
        })
    })
    await f.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: 'out' })
    await until(() => child.listenerCount('exit') > 0, 'build start')
    child.stdout.write(INFO_LINE)
    const line = Buffer.from('file caf\u00e9 \u4e2d\u6587.safetensors\n', 'utf8')
    child.stderr.write(line.subarray(0, 9)) // ends after the first byte of the e-acute
    child.stderr.write(line.subarray(9))
    await until(() => f.svc.log('q-test-1').includes('safetensors'), 'log')
    const log = f.svc.log('q-test-1')
    expect(log).toContain('file caf\u00e9 \u4e2d\u6587.safetensors')
    expect(log).not.toContain('\ufffd')
    // Old: the RULZ_PID line never reached the log. Now: the process host's own first line never does.
    expect(log).not.toContain('"event":"winhost"')
    child.emit('exit', 1, null)
    child.emit('close', 1, null)
    await until(() => lastJob(f)?.status !== 'running', 'end')
  })
})

describe('B2 a run uses the settings its checks used', () => {
  it('a measurement started while settings change keeps the checked Python, models folder and base folder', async () => {
    // Old: the WSL distro changed while the check ran, and every later script and the run kept 'Old-Distro'. Now the
    // settings that name places on this PC: ComfyUI's Python, the models folder and the base folder of the run folders.
    let release!: () => void
    let held = false
    const gate = new Promise<void>((r) => (release = r))
    const f = win({
      readFileText: async (p) => {
        if (p === WF_PATH) return JSON.stringify(workflow())
        throw new Error('ENOENT')
      },
      listGpus: async () => {
        held = true
        await gate
        return GPUS
      }
    })
    for (const rel of ['text_encoders/enc.safetensors', 'vae/sub/vae.safetensors']) {
      const p = win32.join(f.models, ...rel.split('/'))
      mkdirSync(win32.dirname(p), { recursive: true })
      writeFileSync(p, '')
    }
    const python = pythonOf(f.tree.settings)
    const started = f.svc.startMeasure(mreq({ device: { kind: 'gpu', index: 0 } }))
    await until(() => held, 'check held')
    f.tree.settings.python = 'C:\\elsewhere\\python.exe'
    f.tree.settings.modelsDir = 'C:\\elsewhere\\models'
    f.tree.settings.baseDir = 'C:\\elsewhere\\base'
    release()
    const job = await started
    expect(job.runDir).toBe(f.runDir)
    await until(() => engineRun(f, 'run') !== null, 'engine run')
    const run = engineRun(f, 'run')!
    expect(run.spec.target[0]).toBe(python)
    expect(run.spec.cwd).toBe(f.runDir)
    const jobJson = JSON.parse(readFileSync(win32.join(f.runDir, 'job.json'), 'utf8'))
    expect(jobJson.model.source).toBe(f.source)
    expect(JSON.stringify(jobJson)).not.toContain('elsewhere')
    run.exit(2)
    await until(() => f.measureJobs[f.measureJobs.length - 1]?.status === 'error', 'end')
  })
})

describe('B3 engine checks are per engine folder', () => {
  it('a probe with another engine folder does not reuse the check of the first; probes at once share one check', async () => {
    // Old: a probe for another WSL distro installed the engine there again. Now the engine is checked in place: the
    // check is kept per engine folder (and manifest), never reused for another folder.
    let engine = 'C:\\app-a\\engine'
    let release!: () => void
    const held = new Promise<void>((r) => (release = r))
    const checked: string[] = []
    const f = win({
      engineDir: () => engine,
      helpersDir: undefined,
      verifyEngine: async (dir) => {
        checked.push(dir)
        if (checked.length === 1) await held
      }
    })
    const a = f.svc.probe()
    const a2 = f.svc.probe()
    await until(() => checked.length === 1, 'first check held')
    engine = 'C:\\app-b\\engine'
    const b = f.svc.probe()
    await tick(20)
    release()
    const [pa, pa2, pb] = await Promise.all([a, a2, b])
    expect(checked).toEqual(['C:\\app-a\\engine', 'C:\\app-b\\engine'])
    expect([pa.installed, pa2.installed, pb.installed]).toEqual([true, true, true])
    await f.svc.probe()
    expect(checked).toHaveLength(2)
  })
})

describe('B4 the size cap holds on the UNC read too', () => {
  it('refuses a file over the cap without reading it, and still reads a small one', async () => {
    const dir = scratch()
    const big = join(dir, 'big.json')
    const small = join(dir, 'small.json')
    const fd = openSync(big, 'w')
    ftruncateSync(fd, 17 * 1024 * 1024)
    closeSync(fd)
    writeFileSync(small, '{"ok":true}')
    const f = setup({ toUnc: (_d, p) => p, readText: undefined })
    const read = (p: string): Promise<string> => (f.svc as unknown as { readWslText: (s: unknown, p: string) => Promise<string> }).readWslText({ distro: 'Old-Distro' }, p)
    await expect(read(big)).rejects.toThrow(/too large/)
    expect(await read(small)).toBe('{"ok":true}')
    // The `cat` fallback was not tried for the big file.
    expect(f.runs.some((r) => r.script.startsWith('cat -- '))).toBe(false)
  })
})

describe('B6 the recipe export never leaves a half written target', () => {
  const setupExport = (target: string): Fake => {
    const f = setup({
      pickSave: async () => target,
      optimizer: {
        computeAssignments: () => ({ assignments: { l0: 'nvfp4' }, notes: [], effectiveSpeedWeight: 0 }),
        computeEstimates: () => ({}) as never,
        makeRecipe: () => ({ schema: 'mqo/1', kind: 'recipe', layers: { l0: 'nvfp4' }, padding: 'x'.repeat(200) })
      }
    })
    vi.spyOn(f.svc as unknown as { storedReport: () => Promise<unknown> }, 'storedReport').mockResolvedValue({
      meta: { modelName: 'x.safetensors', reportSha256: 'c'.repeat(64) },
      report: {},
      mixes: [{ id: 'm1', name: 'mix', settings: {} }]
    })
    return f
  }

  it('replaces the file in one step and leaves no temp file', async () => {
    const dir = scratch()
    const target = join(dir, 'mix.recipe.json')
    writeFileSync(target, 'OLD')
    const f = setupExport(target)
    expect(await f.svc.exportRecipe('r1', 'm1')).toBe(target)
    expect(JSON.parse(readFileSync(target, 'utf8')).kind).toBe('recipe')
    expect(readdirSync(dir)).toEqual(['mix.recipe.json'])
  })

  it('keeps the old file when the write fails half way', async () => {
    const dir = scratch()
    mkdirSync(dir, { recursive: true })
    const target = join(dir, 'mix.recipe.json')
    writeFileSync(target, 'OLD')
    const f = setupExport(target)
    fsState.failWrite = true
    await expect(f.svc.exportRecipe('r1', 'm1')).rejects.toThrow(/disk full/)
    expect(readFileSync(target, 'utf8')).toBe('OLD')
    expect(readdirSync(dir)).toEqual(['mix.recipe.json'])
  })
})

describe('the move that ran out of time', () => {
  it('keeps the built file, says so and shows the move message', async () => {
    const f = win()
    await f.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: 'out' })
    await until(() => engineRun(f, 'build') !== null, 'build start')
    const built = win32.join(f.runDir, 'out.safetensors')
    f.moveError = new MoveUnfinishedError(built, win32.join(f.models, 'diffusion_models', 'quantized'))
    finishBuild(f, engineRun(f, 'build')!)
    await until(() => lastJob(f).status !== 'running', 'finish')
    const job = lastJob(f)
    expect(job.status).toBe('error')
    expect(job.error).toMatch(/did not finish in time/)
    expect(job.error).toContain(`The built file was kept in ${f.runDir}`)
    // Old: the cleanup script removed 'out.safetensors.partial' only, never 'out.safetensors'.
    expect(f.unlinked).toEqual([win32.join(f.runDir, 'out.safetensors.partial')])
    expect(existsSync(built)).toBe(true)
  })
})
