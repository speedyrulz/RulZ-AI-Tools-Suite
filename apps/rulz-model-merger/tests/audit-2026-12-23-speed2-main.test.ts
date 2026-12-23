// Second speed audit of 2026-12-23, main process: the model and LoRA lists, and the server check that no longer waits for
// nvidia-smi before it looks for other servers.
import { mkdirSync, mkdtempSync, promises, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS, type GpuInfo } from '@shared/types'
import { probeServer } from '../src/main/comfy/client'
import { listModelNames } from '../src/main/extract/list'
import { listLoras } from '../src/main/loras/files'
import { runPreflight, type PreflightDeps } from '../src/main/server/preflight'
import { compareNames, walkFileNames, walkFiles } from '../src/main/win/walk'

let dir: string
/** The paths fs.stat was asked for. */
let asked: string[]

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-speed2-'))
  asked = []
  // The walk builds Windows paths; elsewhere they are turned back, so the tests run on every system.
  const here = (p: unknown): string => (process.platform === 'win32' ? String(p) : String(p).replaceAll('\\', '/'))
  const real = { stat: promises.stat, realpath: promises.realpath, readdir: promises.readdir }
  vi.spyOn(promises, 'stat').mockImplementation(((p: unknown) => {
    asked.push(here(p))
    return real.stat(here(p))
  }) as never)
  vi.spyOn(promises, 'realpath').mockImplementation(((p: unknown) => real.realpath(here(p))) as never)
  vi.spyOn(promises, 'readdir').mockImplementation(((p: unknown, o: never) => real.readdir(here(p), o)) as never)
})
afterEach(() => {
  vi.restoreAllMocks()
  rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

const put = (...p: string[]): void => {
  const file = join(dir, ...p)
  mkdirSync(dirname(file), { recursive: true })
  writeFileSync(file, 'x')
}
/** The last part of each path asked for, sorted. */
const askedNames = (): string[] => asked.map((p) => p.split(/[\\/]/).pop() ?? '').sort()

describe('the names-only walk', () => {
  /** Plain files, a folder named like a model, a linked folder, and a linked file where Windows allows it. */
  function tree(sub: string): { fileLink: boolean } {
    for (const n of ['B', 'a', 'c10', 'c9']) put(sub, `${n}.safetensors`)
    put(sub, 'notes.txt')
    put(sub, 'x.safetensors', 'inner.safetensors')
    put('elsewhere', 'far.safetensors')
    symlinkSync(join(dir, 'elsewhere'), join(dir, sub, 'linked'), 'junction')
    try {
      symlinkSync(join(dir, 'elsewhere', 'far.safetensors'), join(dir, sub, 'd.safetensors'), 'file')
      return { fileLink: true }
    } catch {
      return { fileLink: false } // needs extra rights on Windows
    }
  }
  const include = (_rel: string, name: string): boolean => name.endsWith('.safetensors')

  it('asks the file system about folders and links only', async () => {
    const { fileLink } = tree('models')
    const got = await walkFileNames(join(dir, 'models'), { include })
    expect(got.map((f) => f.rel)).toEqual([
      'a.safetensors',
      'B.safetensors',
      'c10.safetensors',
      'c9.safetensors',
      ...(fileLink ? ['d.safetensors'] : []),
      'linked\\far.safetensors',
      'x.safetensors\\inner.safetensors'
    ])
    expect(askedNames()).toEqual([...(fileLink ? ['d.safetensors'] : []), 'linked', 'x.safetensors'])
    // No size or time that could be mistaken for a real 0.
    for (const f of got) expect(Object.keys(f).sort()).toEqual(['name', 'path', 'rel'])
  })

  it('gives the files of walkFiles in the same order, also when it stops early', async () => {
    tree('models')
    const root = join(dir, 'models')
    for (const opts of [{}, { include }, { include, maxFiles: 3 }, { include, maxDepth: 0 }]) {
      const full = await walkFiles(root, opts)
      expect(full.length).toBeGreaterThan(0)
      expect(full.every((f) => f.sizeBytes === 1 && f.mtimeMs > 0)).toBe(true)
      expect(await walkFileNames(root, opts)).toEqual(full.map(({ path, rel, name }) => ({ path, rel, name })))
    }
    expect(await walkFileNames(join(dir, 'missing'))).toEqual([])
  })

  it('is what the LoRA and model lists use', async () => {
    const { fileLink } = tree('loras')
    tree('diffusion_models')
    const want = ['a.safetensors', 'B.safetensors', 'c9.safetensors', 'c10.safetensors', ...(fileLink ? ['d.safetensors'] : []), 'linked/far.safetensors', 'x.safetensors/inner.safetensors']
    const links = [...(fileLink ? ['d.safetensors'] : []), 'linked', 'x.safetensors']
    expect(await listLoras(dir)).toEqual(want)
    expect(askedNames()).toEqual(links)
    asked = []
    expect(await listModelNames(dir, 'diffusion')).toEqual(want)
    expect(askedNames()).toEqual(links)
  })
})

describe('compareNames', () => {
  it('orders like localeCompare with the same options, with a fixed order for names that count as equal', () => {
    const old = (a: string, b: string): number => a.localeCompare(b, 'en', { sensitivity: 'base', numeric: true }) || (a < b ? -1 : a > b ? 1 : 0)
    const parts = ['a', 'A', 'é', 'e', 'ß', 'ss', 'ı', 'i', '2', '10', '010', '_', '-', ' ', '/', '.', 'Ж', '模', 'e\u0301', '😀']
    const names: string[] = []
    for (const a of parts) for (const b of parts) names.push(a + b, `${a}/${b}.safetensors`)
    for (let i = 0; i < names.length; i++) {
      const [a, b] = [names[i], names[(i * 7 + 3) % names.length]]
      expect(Math.sign(compareNames(a, b)), `${a} ${b}`).toBe(Math.sign(old(a, b)))
    }
    expect([...names].sort(compareNames)).toEqual([...names].sort(old))
    expect([...names].reverse().sort(compareNames)).toEqual([...names].sort(old))
  })
})

describe('the server check', () => {
  const GPU: GpuInfo = { index: 1, name: 'NVIDIA GeForce RTX 4090', busId: '', memoryUsedMiB: 1000, memoryTotalMiB: 24000, utilizationPct: 0, temperatureC: 40 }
  const deps = (over: Partial<PreflightDeps>): PreflightDeps => ({
    settings: { ...DEFAULT_SETTINGS.ownServer, comfyDir: 'C:\\ai\\ComfyUI', baseDir: 'C:\\base', portStart: 8288, device: { kind: 'gpu', index: 1, name: GPU.name } },
    listGpus: async () => [],
    probe: async () => null,
    ownRunning: false,
    ownPort: null,
    isFile: async () => true,
    memory: () => ({ free: 2 ** 36, total: 2 ** 37 }),
    scanPorts: async (start) => ({ port: start, listening: new Set<number>() }),
    ...over
  })
  const stats = { system: { comfyui_version: '1', argv: ['main.py'] }, devices: [{ name: 'cuda:0 NVIDIA GeForce RTX 4090 : native', type: 'cuda', index: 0 }] }
  const answer = (async (url: string) => {
    if (!url.includes(':8188/')) throw new Error('refused')
    return new Response(JSON.stringify(stats))
  }) as unknown as typeof fetch

  it('looks for other servers while nvidia-smi still runs, and still knows the card they use', async () => {
    let finish!: (g: GpuInfo[]) => void
    const gpus = new Promise<GpuInfo[]>((r) => (finish = r))
    const probed: string[] = []
    let memoryRead = false
    const run = runPreflight(
      deps({
        listGpus: () => gpus,
        probe: (url) => {
          probed.push(url)
          return probeServer(url, gpus, { fetch: answer })
        },
        memory: () => {
          memoryRead = true
          return { free: 2 ** 36, total: 2 ** 37 }
        }
      })
    )
    // Nothing answers for nvidia-smi until the probes are out: waiting for it first would hang here.
    await vi.waitFor(() => expect(probed).toContain('http://127.0.0.1:8188'))
    // The free memory is read last, so it is not older than the rest.
    expect(memoryRead).toBe(false)
    finish([GPU])
    const r = await run
    expect(r.gpus).toEqual([GPU])
    expect(r.runningServers.map((s) => [s.port, s.gpuIndexes])).toEqual([[8188, [1]]])
    expect(r.issues.map((i) => i.code)).toEqual(['gpu-in-use-by-server'])
  })

  it('a port scan that throws ends the check, without an unhandled rejection of the file check', async () => {
    const unhandled: unknown[] = []
    const note = (e: unknown): void => void unhandled.push(e)
    process.on('unhandledRejection', note)
    try {
      const run = runPreflight(
        deps({
          isFile: async () => {
            throw new Error('disk')
          },
          scanPorts: async () => {
            throw new Error('scan')
          }
        })
      )
      await expect(run).rejects.toThrow('scan')
      await new Promise((r) => setTimeout(r, 20))
      expect(unhandled).toEqual([])
    } finally {
      process.off('unhandledRejection', note)
    }
  })
})
