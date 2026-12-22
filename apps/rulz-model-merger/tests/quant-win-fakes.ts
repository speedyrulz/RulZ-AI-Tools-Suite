// The Windows setup of the Quantize service tests: a real temp folder (ComfyUI, models, base folder), the fake process host
// (nothing is started), and hooks for the engine check, the checksum, the probe's Python and the disk. `mqo inspect`
// answers by itself; a build is driven by the test (guard line, progress, summary, exit).
import { mkdirSync, writeFileSync } from 'node:fs'
import { win32 } from 'node:path'
import type { QuantInspect, QuantJob, QuantLogEvent, QuantMeasureJob, QuantVerifyJob } from '@shared/quant'
import type { LpipsInstallResult } from '@shared/scores'
import type { GpuInfo } from '@shared/types'
import { moveNoOverwrite } from '../src/main/merge/modelFiles'
import { QuantService, type PythonResult, type QuantServiceDeps } from '../src/main/quant/service'
import type { HostedProcess, HostedSpec } from '../src/main/win/processHost'
import { FakeHostFactory, type FakeHosted } from './fixtures/fakeHosted'
import { makeModelsTree, type ModelsTree } from './fixtures/modelsTree'

export const SHA = 'a'.repeat(64)
export const HELPERS = 'C:\\app\\engine\\win'
export const manifest = { commit: 'abcdef0123456789abcdef0123456789abcdef01', version: '0.1.0', files: { 'mqo/a.py': 'b'.repeat(64) } }
/** The engine's own line (text only: the app never trusts it). */
export const ENGINE_GUARD = '[mqo] RAM guard: stop at 30.0 GB used by mqo or under 4.0 GB available (total 64.0 GB)'
/** mqo_run.py's marker on stderr once the guard runs (30 GiB limit, 4 GiB floor). */
export const GUARD = 'RULZ_GUARD_OK limit=32212254720 floor=4294967296'
export const GPUS: GpuInfo[] = [
  { index: 0, name: 'NVIDIA GeForce RTX 5090', busId: '00000000:01:00.0', memoryUsedMiB: 0, memoryTotalMiB: 32607, utilizationPct: 0, temperatureC: 40 },
  { index: 1, name: 'NVIDIA GeForce RTX 3090', busId: '00000000:02:00.0', memoryUsedMiB: 0, memoryTotalMiB: 24576, utilizationPct: 0, temperatureC: 40 }
]
/** nvidia-smi's UUIDs of GPUS (index 0 and 1). */
export const GPU_UUIDS: Record<number, string> = { 0: 'GPU-11111111-2222-3333-4444-555555555555', 1: 'GPU-66666666-7777-8888-9999-aaaaaaaaaaaa' }
export const PROBE_OUT = 'RULZ_PYTHON=3.12.3\nRULZ_TORCH=2.8.0\nRULZ_SAFETENSORS=0.6\nRULZ_PSUTIL=7.0.0\nRULZ_KITCHEN=\nRULZ_LPIPS=\n'

export const inspectData = (over: Partial<QuantInspect> = {}): QuantInspect => ({
  layers: [
    { name: 'l0', block: 'b', kind: 'attn', shape: [8, 8], params: 64, allowed: ['bf16', 'int8_convrot', 'nvfp4'], bytes: { bf16: 128, int8_convrot: 70, nvfp4: 40 }, dtype: 'bf16', protected: null },
    { name: 'l1', block: 'b', kind: 'attn', shape: [8, 8], params: 64, allowed: ['bf16', 'int8_convrot', 'nvfp4'], bytes: { bf16: 128, int8_convrot: 70, nvfp4: 40 }, dtype: 'bf16', protected: null },
    { name: 'emb', block: '', kind: 'emb', shape: [8, 8], params: 64, allowed: ['bf16'], bytes: { bf16: 128 }, dtype: 'bf16', protected: 'embedding' }
  ],
  total_params: 192,
  total_bytes: 384,
  tensor_count: 3,
  orig_dtype: 'bf16',
  arch: 'x',
  non_quantizable_bytes: 128,
  already_quantized: false,
  notes: [],
  ...over
})

export interface WinFake {
  svc: QuantService
  tree: ModelsTree
  host: FakeHostFactory
  specs: HostedSpec[]
  jobs: QuantJob[]
  measureJobs: QuantMeasureJob[]
  verifyJobs: QuantVerifyJob[]
  logs: QuantLogEvent[]
  /** What the ComfyUI server on 8188 reports (default: nothing answers); every ask is counted. Never the real server. */
  serverStats: { gpuIndexes: number[] } | null
  serverCalls: number
  /** verify_reuse.py's answer, and its calls (`python`, args, env). */
  reuseOut: string
  reuseCalls: Array<{ python: string; args: string[]; env: NodeJS.ProcessEnv }>
  /** The app's lpips folder (empty at first) and its installer: the result, the calls, and what an ok install puts there. */
  lpipsDir: string
  lpipsResult: LpipsInstallResult
  lpipsCalls: number
  /** Hard links made (the real fs.link runs unless `linkError` is set). */
  links: Array<{ from: string; to: string }>
  linkError: NodeJS.ErrnoException | null
  /** `mqo inspect`'s answer. */
  inspectJson: string
  inspectCode: number
  /** Leave `mqo inspect` running (no answer) until the test ends it. */
  holdInspect: boolean
  /** The checksum: waits for `hashGate` (when set), then throws `hashError` or returns `hash`. */
  hash: string
  hashError: Error | null
  hashGate: Promise<void> | null
  hashCalls: string[]
  verifyCalls: Array<{ dir: string; helpers: string }>
  verifyError: Error | null
  python: PythonResult
  pythonCalls: Array<{ python: string; args: string[]; env: NodeJS.ProcessEnv; timeoutMs: number }>
  unlinked: string[]
  moves: Array<{ from: string; toDir: string }>
  moveError: Error | null
  /** Rental runs that were started: a local run never starts one. */
  rentalStarts: number
  clock: { t: number }
  /** The host does not name the build's process (its first line is still on its way). */
  holdBuildName: boolean
  /** `<base>\quant\q-test-1`: the first run's folder. */
  runDir: string
  models: string
  source: string
}

/** One fake per test (its own temp folder): `files` are made below the models folder, with `x.safetensors` of 4000 bytes. */
export function setupWin(opts: { files?: string[]; over?: Partial<QuantServiceDeps>; killMs?: number } = {}): WinFake {
  const tree = makeModelsTree(['diffusion_models/b.safetensors', 'diffusion_models/a.safetensors', ...(opts.files ?? [])])
  mkdirSync(win32.join(tree.comfy, 'comfy'), { recursive: true })
  const source = win32.join(tree.models, 'diffusion_models', 'x.safetensors')
  writeFileSync(source, Buffer.alloc(4000))
  const f = {
    tree,
    host: new FakeHostFactory(),
    specs: [],
    jobs: [],
    measureJobs: [],
    verifyJobs: [],
    logs: [],
    serverStats: null,
    serverCalls: 0,
    reuseOut: 'RULZ_UPTODATE=1\n',
    reuseCalls: [],
    lpipsDir: win32.join(tree.dir, 'userData', 'python-libs', 'lpips'),
    lpipsResult: { ok: true, message: 'LPIPS was installed.', missing: [], output: 'Successfully installed lpips-0.1.4\n' },
    lpipsCalls: 0,
    links: [],
    linkError: null,
    inspectJson: JSON.stringify({ ...inspectData(), metadata: { huge: 'x' } }),
    inspectCode: 0,
    holdInspect: false,
    hash: SHA,
    hashError: null,
    hashGate: null,
    hashCalls: [],
    verifyCalls: [],
    verifyError: null,
    python: { code: 0, stdout: PROBE_OUT, stderr: '' },
    pythonCalls: [],
    unlinked: [],
    moves: [],
    moveError: null,
    rentalStarts: 0,
    clock: { t: 1000 },
    holdBuildName: false,
    runDir: win32.join(tree.base, 'quant', 'q-test-1'),
    models: tree.models,
    source
  } as unknown as WinFake
  let ids = 0
  const start = (spec: HostedSpec): HostedProcess => {
    f.specs.push(spec)
    f.host.holdName = f.holdBuildName && spec.target[2] === 'build'
    const h = f.host.start(spec) as unknown as FakeHosted
    f.host.holdName = false
    if (spec.target.includes('inspect') && !f.holdInspect) {
      setTimeout(() => {
        if (f.inspectCode === 0) h.say(`${f.inspectJson}\n`)
        else h.err('mqo: error: not a safetensors file\n')
        h.exit(f.inspectCode)
      }, 0)
    }
    return h as unknown as HostedProcess
  }
  f.svc = new QuantService({
    startRental: () => {
      f.rentalStarts++
      throw new Error('No rental may start in these tests.')
    },
    rentalsDir: win32.join(tree.dir, 'userData', 'quant', 'rentals'),
    settings: () => ({ ...tree.settings }),
    appVersion: '9.9.9',
    engineDir: () => 'C:\\app\\engine',
    helpersDir: HELPERS,
    readManifest: () => JSON.stringify(manifest),
    newId: () => `q-test-${++ids}`,
    now: () => f.clock.t,
    killMs: opts.killMs ?? 5,
    logMs: 5,
    progressMs: 0,
    start,
    verifyEngine: async (dir, _m, helpers) => {
      f.verifyCalls.push({ dir, helpers })
      if (f.verifyError) throw f.verifyError
    },
    hashFile: async (p, signal) => {
      f.hashCalls.push(p)
      if (f.hashGate) {
        await new Promise<void>((resolve, reject) => {
          void f.hashGate?.then(resolve)
          signal?.addEventListener('abort', () => reject(Object.assign(new Error('The checksum was stopped.'), { name: 'AbortError' })), { once: true })
        })
      }
      if (f.hashError) throw f.hashError
      return f.hash
    },
    runPython: async (python, args, o) => {
      if (/verify_reuse\.py$/i.test(args[0] ?? '')) {
        f.reuseCalls.push({ python, args, env: o.env })
        return { code: 0, stdout: f.reuseOut, stderr: '' }
      }
      f.pythonCalls.push({ python, args, env: o.env, timeoutMs: o.timeoutMs })
      return f.python
    },
    comfyServerStats: async () => {
      f.serverCalls++
      return f.serverStats
    },
    lpipsDir: f.lpipsDir,
    installLpips: async () => {
      f.lpipsCalls++
      if (f.lpipsResult.ok) {
        mkdirSync(win32.join(f.lpipsDir, 'lpips'), { recursive: true })
        writeFileSync(win32.join(f.lpipsDir, 'lpips', '__init__.py'), '')
        mkdirSync(win32.join(f.lpipsDir, 'lpips-0.1.4.dist-info'), { recursive: true })
      }
      return f.lpipsResult
    },
    linkFile: async (from, to) => {
      f.links.push({ from, to })
      if (f.linkError) throw f.linkError
      const { link } = await import('node:fs/promises')
      await link(from, to)
    },
    verifyDir: win32.join(tree.dir, 'verify-store'),
    listGpus: async () => GPUS,
    gpuUuids: async () => ({ ...GPU_UUIDS }),
    freeSpace: async () => 999999999999,
    freeMemory: () => 64 * 1024 ** 3,
    // 128 GiB: the guard's default limit (89.6 GB) is above the default memory cap of 48 GiB.
    totalMemory: () => 128 * 1024 ** 3,
    unlinkFile: async (p) => {
      f.unlinked.push(p)
      const { rm } = await import('node:fs/promises')
      await rm(p, { force: true })
    },
    moveFile: async (from, toDir, o) => {
      f.moves.push({ from, toDir })
      if (f.moveError) throw f.moveError
      return moveNoOverwrite(from, toDir, o)
    },
    log: () => undefined,
    ...opts.over
  })
  f.svc.on('job', (j: QuantJob) => f.jobs.push(j))
  f.svc.on('measureJob', (j: QuantMeasureJob) => f.measureJobs.push(j))
  f.svc.on('verifyJob', (j: QuantVerifyJob) => f.verifyJobs.push(j))
  f.svc.on('log', (e: QuantLogEvent) => f.logs.push(e))
  return f
}

/** lpips as the app's installer leaves it in its own folder (the package and pip's dist-info folder). */
export function putLpips(f: WinFake, version = '0.1.4'): void {
  mkdirSync(win32.join(f.lpipsDir, 'lpips'), { recursive: true })
  writeFileSync(win32.join(f.lpipsDir, 'lpips', '__init__.py'), '')
  mkdirSync(win32.join(f.lpipsDir, `lpips-${version}.dist-info`), { recursive: true })
}

export const tick = (ms = 10): Promise<void> => new Promise((r) => setTimeout(r, ms))

export async function until(cond: () => boolean, label: string): Promise<void> {
  for (let i = 0; i < 400; i++) {
    if (cond()) return
    await tick(5)
  }
  throw new Error(`timed out waiting for ${label}`)
}

/** The engine run of a command (`build`, `inspect`), the last one started. */
export function engineRun(f: WinFake, command: string): FakeHosted | null {
  for (let i = f.host.runs.length - 1; i >= 0; i--) if (f.host.runs[i].spec.target[2] === command) return f.host.runs[i]
  return null
}

export const lastJob = (f: WinFake): QuantJob => f.jobs[f.jobs.length - 1]

/** The build ends well: guard line, progress, the built file, the summary, exit 0. */
export function finishBuild(f: WinFake, h: FakeHosted, stem = 'out', summary = '{\n "out": "x", "bytes": 3333, "layers": {"nvfp4": 2, "bf16": 1}\n}\n'): void {
  h.err(`${ENGINE_GUARD}\n${GUARD}\n`)
  h.err('[mqo] quantized 1/2 layers\n[mqo] quantized 2/2 layers\n')
  writeFileSync(win32.join(f.runDir, `${stem}.safetensors`), Buffer.alloc(3333))
  h.say(summary)
  h.exit(0)
}
