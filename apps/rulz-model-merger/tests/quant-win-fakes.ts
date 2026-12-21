// The Windows setup of the Quantize service tests: a real temp folder (ComfyUI, models, base folder), the fake process host
// (nothing is started), and hooks for the engine check, the checksum, the probe's Python and the disk. `mqo inspect`
// answers by itself; a build is driven by the test (guard line, progress, summary, exit).
import { mkdirSync, writeFileSync } from 'node:fs'
import { win32 } from 'node:path'
import type { QuantInspect, QuantJob, QuantLogEvent, QuantMeasureJob } from '@shared/quant'
import type { GpuInfo } from '@shared/types'
import { moveNoOverwrite } from '../src/main/merge/modelFiles'
import { QuantService, type PythonResult, type QuantServiceDeps } from '../src/main/quant/service'
import { createUnavailableWslRunner } from '../src/main/server/wsl'
import type { HostedProcess, HostedSpec } from '../src/main/win/processHost'
import { FakeHostFactory, type FakeHosted } from './fixtures/fakeHosted'
import { makeModelsTree, type ModelsTree } from './fixtures/modelsTree'

export const SHA = 'a'.repeat(64)
export const HELPERS = 'C:\\app\\engine\\win'
export const manifest = { commit: 'abcdef0123456789abcdef0123456789abcdef01', version: '0.1.0', files: { 'mqo/a.py': 'b'.repeat(64) } }
export const GUARD = '[mqo] RAM guard: stop at 30.0 GB used by mqo or under 4.0 GB available (total 64.0 GB)'
export const GPUS: GpuInfo[] = [
  { index: 0, name: 'NVIDIA GeForce RTX 5090', busId: '00000000:01:00.0', memoryUsedMiB: 0, memoryTotalMiB: 32607, utilizationPct: 0, temperatureC: 40 },
  { index: 1, name: 'NVIDIA GeForce RTX 3090', busId: '00000000:02:00.0', memoryUsedMiB: 0, memoryTotalMiB: 24576, utilizationPct: 0, temperatureC: 40 }
]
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
  logs: QuantLogEvent[]
  /** `mqo inspect`'s answer. */
  inspectJson: string
  inspectCode: number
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
  wslScripts: string[]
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
    logs: [],
    inspectJson: JSON.stringify({ ...inspectData(), metadata: { huge: 'x' } }),
    inspectCode: 0,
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
    wslScripts: [],
    clock: { t: 1000 },
    holdBuildName: false,
    runDir: win32.join(tree.base, 'quant', 'q-test-1'),
    models: tree.models,
    source
  } as unknown as WinFake
  let ids = 0
  const wsl = createUnavailableWslRunner()
  const run = wsl.run.bind(wsl)
  wsl.run = async (d, script, o) => {
    f.wslScripts.push(script)
    return run(d, script, o)
  }
  const start = (spec: HostedSpec): HostedProcess => {
    f.specs.push(spec)
    f.host.holdName = f.holdBuildName && spec.target[2] === 'build'
    const h = f.host.start(spec) as unknown as FakeHosted
    f.host.holdName = false
    if (spec.target.includes('inspect')) {
      setTimeout(() => {
        if (f.inspectCode === 0) h.say(`${f.inspectJson}\n`)
        else h.err('mqo: error: not a safetensors file\n')
        h.exit(f.inspectCode)
      }, 0)
    }
    return h as unknown as HostedProcess
  }
  f.svc = new QuantService({
    wsl,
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
      f.pythonCalls.push({ python, args, env: o.env, timeoutMs: o.timeoutMs })
      return f.python
    },
    listGpus: async () => GPUS,
    freeSpace: async () => 999999999999,
    freeMemory: () => 64 * 1024 ** 3,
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
  f.svc.on('log', (e: QuantLogEvent) => f.logs.push(e))
  return f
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
  h.err(`${GUARD}\n`)
  h.err('[mqo] quantized 1/2 layers\n[mqo] quantized 2/2 layers\n')
  writeFileSync(win32.join(f.runDir, `${stem}.safetensors`), Buffer.alloc(3333))
  h.say(summary)
  h.exit(0)
}
