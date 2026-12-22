import { describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS, type GpuInfo, type OwnServerSettings, type RunningServer } from '@shared/types'
import { buildIssues, findManagedFlags, isUsableFolderPath, MANAGED_FLAGS, portsToProbe, runPreflight, type PreflightDeps, type PreflightFacts } from '../src/main/server/preflight'

const GIB = 1024 ** 3
const gpu = (index: number, name: string, used: number, total = 16384): GpuInfo => ({
  index,
  name,
  busId: '',
  memoryUsedMiB: used,
  memoryTotalMiB: total,
  utilizationPct: 0,
  temperatureC: 40
})
const server = (port: number, gpuIndexes: number[], own = false): RunningServer => ({
  url: `http://127.0.0.1:${port}`,
  port,
  version: null,
  devices: [],
  cudaDevice: null,
  gpuIndexes,
  own
})
const settings = (p: Partial<OwnServerSettings> = {}): OwnServerSettings => ({
  ...DEFAULT_SETTINGS.ownServer,
  baseDir: 'C:\\Users\\x\\AppData\\Roaming\\rulz-model-merger\\comfy',
  ...p
})

function facts(p: Partial<PreflightFacts> = {}): PreflightFacts {
  return {
    settings: settings(),
    gpus: [],
    runningServers: [],
    freeRamGiB: 50,
    totalRamGiB: 80,
    port: 8288,
    comfyFound: true,
    pythonFound: true,
    ownRunning: false,
    ...p
  }
}
const codes = (f: PreflightFacts): string[] => buildIssues(f).map((i) => `${i.level}:${i.code}`)

describe('buildIssues', () => {
  it('has no issues when all is well', () => {
    expect(codes(facts())).toEqual([])
  })
  it('blocks on missing comfy, python, port and a running own server', () => {
    expect(codes(facts({ comfyFound: false, pythonFound: false }))).toEqual(['block:comfy-missing'])
    expect(codes(facts({ pythonFound: false }))).toEqual(['block:python-missing'])
    expect(codes(facts({ port: null }))).toEqual(['block:no-free-port'])
    expect(codes(facts({ ownRunning: true }))).toEqual(['block:already-running'])
  })
  it('asks to confirm when another server uses the chosen GPU', () => {
    const f = facts({
      settings: settings({ device: { kind: 'gpu', index: 0, name: 'NVIDIA GeForce RTX 5060 Ti' } }),
      gpus: [gpu(0, 'NVIDIA GeForce RTX 5060 Ti', 1000), gpu(1, 'NVIDIA GeForce RTX 4060 Ti', 0)],
      runningServers: [server(8188, [0]), server(8189, [1]), server(8288, [0], true)]
    })
    const issues = buildIssues(f)
    expect(issues).toHaveLength(1)
    expect(issues[0]).toMatchObject({ code: 'gpu-in-use-by-server', level: 'confirm' })
    expect(issues[0].message).toBe(
      'NVIDIA GeForce RTX 5060 Ti is used by the ComfyUI server on port 8188; a second server on it can run out of memory and slow its renders down.'
    )
  })
  it('asks to confirm on low RAM', () => {
    const i = buildIssues(facts({ freeRamGiB: 10 }))
    expect(i).toHaveLength(1)
    expect(i[0]).toMatchObject({ code: 'low-ram', level: 'confirm' })
    expect(i[0].message).not.toContain('WSL')
    expect(codes(facts({ freeRamGiB: null }))).toEqual([])
  })
  it('informs about low VRAM', () => {
    const f = facts({ settings: settings({ device: { kind: 'gpu', index: 0, name: 'GPU Zero' } }), gpus: [gpu(0, 'GPU Zero', 14000)] })
    expect(codes(f)).toEqual(['info:gpu-low-vram'])
    expect(codes(facts({ settings: settings({ device: { kind: 'cpu' } }), gpus: [gpu(0, 'GPU Zero', 16000)] }))).toEqual([])
  })
})

describe('extra preflight rules', () => {
  it('blocks managed flags in the extra options, including --flag=value and abbreviations', () => {
    const i = buildIssues(facts({ settings: settings({ extraArgs: '--fast --port=9000 --cuda-device 1 --base-dir C:\\x --cpu-vae --cpu' }) }))
    expect(i).toHaveLength(1)
    expect(i[0]).toMatchObject({ code: 'managed-arg', level: 'block' })
    for (const f of ['--port', '--cuda-device', '--base-directory', '--cpu']) expect(i[0].message).toContain(f)
    expect(i[0].message).not.toContain('--cpu-vae')
    expect(findManagedFlags('--fast --enable-x=1')).toEqual([])
    for (const f of MANAGED_FLAGS) expect(findManagedFlags(`${f}=1`)).toContain(f)
  })
  it('blocks folders that are not full Windows paths: relative, ~, Linux and WSL paths', () => {
    expect(codes(facts({ settings: settings({ baseDir: 'comfy-base' }) }))).toEqual(['block:path-not-absolute'])
    expect(codes(facts({ settings: settings({ comfyDir: 'ComfyUI' }) }))).toEqual(['block:path-not-absolute'])
    expect(codes(facts({ settings: settings({ modelsDir: 'models' }) }))).toEqual(['block:path-not-absolute'])
    expect(codes(facts({ settings: settings({ comfyDir: '~/ComfyUI' }) }))).toEqual(['block:path-not-absolute'])
    expect(codes(facts({ settings: settings({ baseDir: '/home/jeff/.rulz' }) }))).toEqual(['block:path-not-absolute'])
    expect(codes(facts({ settings: settings({ comfyDir: '\\\\wsl.localhost\\Ubuntu-24.04\\home\\jeff\\ComfyUI' }) }))).toEqual(['block:path-not-absolute'])
    expect(codes(facts({ settings: settings({ python: '\\\\wsl$\\Ubuntu\\usr\\bin\\python3' }) }))).toEqual(['block:path-not-absolute'])
    expect(codes(facts({ settings: settings({ baseDir: 'D:\\base', comfyDir: 'C:\\ai\\ComfyUI', modelsDir: '\\\\nas\\models' }) }))).toEqual([])
    expect(isUsableFolderPath('C:x')).toBe(false)
    expect(isUsableFolderPath('\\x')).toBe(false)
    expect(isUsableFolderPath('E:/models')).toBe(true)
  })
  it('blocks a base folder inside the ComfyUI folder (in any spelling)', () => {
    expect(codes(facts({ settings: settings({ comfyDir: 'C:\\ai\\ComfyUI', baseDir: 'C:\\ai\\ComfyUI\\rulz' }) }))).toEqual(['block:base-in-comfy'])
    expect(codes(facts({ settings: settings({ comfyDir: 'C:\\ai\\ComfyUI', baseDir: 'c:/AI/comfyui/' }) }))).toEqual(['block:base-in-comfy'])
    expect(codes(facts({ settings: settings({ comfyDir: 'C:\\ai\\ComfyUI', baseDir: 'C:\\ai\\ComfyUI-rulz' }) }))).toEqual([])
  })
  it('asks to confirm when the chosen GPU is not in the nvidia-smi list', () => {
    const dev = { kind: 'gpu' as const, index: 3, name: 'RTX Gone' }
    expect(codes(facts({ settings: settings({ device: dev }), gpus: [] }))).toEqual(['confirm:gpu-unknown'])
    expect(codes(facts({ settings: settings({ device: dev }), gpus: [gpu(0, 'A', 0)] }))).toEqual(['confirm:gpu-unknown'])
    expect(buildIssues(facts({ settings: settings({ device: dev }) }))[0].message).toContain('RTX Gone')
  })
  it('blocks when the saved GPU index now names another card', () => {
    const f = facts({ settings: settings({ device: { kind: 'gpu', index: 0, name: 'NVIDIA GeForce RTX 3090' } }), gpus: [gpu(0, 'NVIDIA GeForce RTX 5060 Ti', 0)] })
    const i = buildIssues(f)
    expect(i.map((x) => `${x.level}:${x.code}`)).toEqual(['block:gpu-changed'])
    expect(i[0].message).toContain('RTX 5060 Ti')
  })
  it('picks the ports to probe: usual ones, then every listening port from 1024, capped at 40, without its own', () => {
    const listening = new Set<number>([22, 53, 1023, 1024, 3000, 8188, 9001, 9002])
    const p = portsToProbe(8288, listening, 8290)
    expect(p).toContain(8188)
    expect(p).toContain(8199)
    expect(p).toContain(8288)
    expect(p).toContain(3000)
    expect(p).toContain(9001)
    expect(p).toContain(1024)
    expect(p).not.toContain(1023)
    expect(p).not.toContain(53)
    expect(p).not.toContain(8290)
    const many = new Set<number>(Array.from({ length: 100 }, (_, i) => 20000 + i))
    expect(portsToProbe(8288, many, null)).toHaveLength(40)
    expect(portsToProbe(8288, many, null)).toContain(8188)
  })
})

describe('runPreflight', () => {
  const files = new Set(['C:\\ai\\ComfyUI\\main.py', 'C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe'])
  const deps = (over: Partial<PreflightDeps> = {}): PreflightDeps => ({
    settings: settings({ portStart: 8288 }),
    listGpus: async () => [],
    probe: async () => null,
    ownRunning: false,
    ownPort: null,
    isFile: async (p) => files.has(p),
    memory: () => ({ free: 60 * GIB, total: 80 * GIB }),
    scanPorts: async (start) => ({ port: start, listening: new Set<number>() }),
    ...over
  })

  it('probes the usual ports, skipping its own, and builds a report', async () => {
    const probed: string[] = []
    const r = await runPreflight(
      deps({
        listGpus: async () => [gpu(0, 'A', 0)],
        probe: async (url) => {
          probed.push(url)
          return url.endsWith(':8188') ? server(8188, [0]) : null
        },
        ownPort: 8290,
        memory: () => ({ free: 20 * GIB, total: 80 * GIB })
      })
    )
    expect(probed).toContain('http://127.0.0.1:8188')
    expect(probed).toContain('http://127.0.0.1:8199')
    expect(probed).toContain('http://127.0.0.1:8288')
    expect(probed).toContain('http://127.0.0.1:8299')
    expect(probed).not.toContain('http://127.0.0.1:8290')
    expect(r.runningServers.map((s) => s.port)).toEqual([8188])
    expect(r.freeRamGiB).toBeCloseTo(20, 5)
    expect(r.totalRamGiB).toBeCloseTo(80, 5)
    expect(r.port).toBe(8288)
    expect(r.issues.map((i) => i.code)).toEqual(['low-ram'])
  })
  it('reports a missing ComfyUI by its main.py', async () => {
    const r = await runPreflight(deps({ isFile: async () => false }))
    expect(r.issues.map((i) => i.code)).toEqual(['comfy-missing'])
  })
  it('reports missing python', async () => {
    const r = await runPreflight(deps({ isFile: async (p) => p.endsWith('main.py') }))
    expect(r.issues.map((i) => i.code)).toEqual(['python-missing'])
  })
  it('probes servers seen on other ports, and reports no port when none is free', async () => {
    const probed: string[] = []
    const r = await runPreflight(
      deps({
        scanPorts: async () => ({ port: null, listening: new Set([7777, 22]) }),
        probe: async (url) => {
          probed.push(url)
          return url.endsWith(':7777') ? server(7777, []) : null
        }
      })
    )
    expect(probed).toContain('http://127.0.0.1:7777')
    expect(probed).not.toContain('http://127.0.0.1:22')
    expect(r.runningServers.map((s) => s.port)).toEqual([7777])
    expect(r.port).toBeNull()
    expect(r.issues.map((i) => i.code)).toEqual(['no-free-port'])
  })
  it('reads real memory numbers by default', async () => {
    const r = await runPreflight(deps({ memory: undefined }))
    expect(r.totalRamGiB).toBeGreaterThan(0)
    expect(r.freeRamGiB).toBeGreaterThan(0)
  })
})
