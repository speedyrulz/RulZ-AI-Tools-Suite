// Engine and models: memory estimates, the split of loop models after an unload, extra arguments, and Quantize's space
// check and kept files. No real engine: processes and GPU readings are faked.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { calibrate, ramHeldBytes, type VramSample } from '@shared/calibration'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import { splitArgs } from '@shared/engineOptions'
import { planLoopSplit } from '@shared/loopSplit'
import type { QuantizeJob, QuantizeProgress } from '@shared/quantize'
import type { GgufInfo, LoadConfig, ModelEntry } from '@shared/types'
import { InstanceManager } from '../src/main/engine/instances'
import { estimateMemory, kvCacheBytes, layerContext } from '../src/main/models/estimate'
import { toGgufInfo } from '../src/main/models/gguf'
import { QuantizeService, type QuantizeDeps } from '../src/main/models/quantize'

const G = 2 ** 30
const dirs: string[] = []
const tmp = (): string => {
  const d = mkdtempSync(join(tmpdir(), 'rulz-engine-'))
  dirs.push(d)
  return d
}
afterEach(() => {
  vi.unstubAllGlobals()
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

/** A child process that does `work` and then ends with its exit code. */
function fakeChild(work: () => number): ChildProcess {
  const p = Object.assign(new EventEmitter(), { stdout: new EventEmitter(), stderr: new EventEmitter() })
  setTimeout(() => p.emit('close', work()), 1)
  return p as unknown as ChildProcess
}

describe('memory estimate', () => {
  // Gemma 3 27B's published shape: every 6th layer sees the whole context, the others a window of 1024.
  const n = 62
  const window = Array.from({ length: n }, (_, i) => i % 6 !== 5)
  const info: GgufInfo = { architecture: 'gemma3', blockCount: n, contextLength: 131072, headCountKv: 16, keyLength: 128, valueLength: 128, hasChatTemplate: true, slidingWindow: 1024, slidingWindowPattern: window, slidingWindowFraction: window.filter(Boolean).length / n }
  const model = { id: 'g', name: 'g', folder: '', path: 'C:\\g.gguf', files: ['C:\\g.gguf'], sizeBytes: 16 * G, info, modifiedAt: 0 } as ModelEntry
  const cfg = (o: Partial<LoadConfig> = {}): LoadConfig => ({ ...DEFAULT_LOAD_CONFIG, cacheTypeK: 'f16', cacheTypeV: 'f16', contextLength: 65536, ...o })
  const free = (ram: number) => ({ vramBytes: 96 * G, ramBytes: ram * G, gpus: [0, 1].map((index) => ({ index, name: `${index}`, freeBytes: 48 * G, totalBytes: 48 * G })) })

  it.each([1, 4, 8, 64])('counts the window of a sliding-window layer once per parallel request (%i)', (parallel) => {
    const ctx = 65536
    // llama-kv-cache-iswa.cpp: each request has its own window plus micro-batch, at most its part of the context.
    const cells = Math.min(ctx / parallel, 1536) * parallel
    const full = window.filter((w) => !w).length
    expect(kvCacheBytes(model, cfg({ parallel }), ctx)).toBeCloseTo(16 * 256 * 2 * (full * ctx + (n - full) * cells), -3)
    expect(layerContext(info, cfg({ parallel }), ctx, 0)).toBe(cells)
    expect(layerContext(info, cfg({ parallel }), ctx, 5)).toBe(ctx)
  })

  it('does not correct it with measurements that were compared with the estimate from before', () => {
    const now = cfg({ parallel: 4, splitMode: 'single', gpuLayers: 'all' })
    const raw = estimateMemory(model, now, free(64))
    const sample = (version: number, parallel: number): VramSample => ({
      modelId: 'g', modelSize: model.sizeBytes, build: 'b1', config: { ...now, parallel, contextLength: 32768 }, date: 1, promptTokens: 2048,
      gpus: [{ index: 0, name: '0', peakMiB: 24000 }, { index: 1, name: '1', peakMiB: 0 }],
      raw: { version, gpuBytes: 20 * G, totalBytes: 20 * G, verdict: 'fits', cpuExpertBytes: 0, perGpu: [{ index: 0, bytes: 20 * G }] }
    }) // prettier-ignore
    const kind = (s: VramSample): string | undefined => calibrate(raw, now, model, [s], free(64).gpus, 'b1').calibration?.kind
    expect(kind(sample(3, 4))).toBeUndefined()
    expect(kind(sample(4, 4))).toBe('corrected')
    expect(kind(sample(3, 1))).toBe('corrected')
  })

  it.each(['auto', 'fill'] as const)('needs RAM for a projector and a draft that are set to the CPU (split %s)', (splitMode) => {
    const draft = { ...model, draft: { kind: 'draft', path: 'd', sizeBytes: 9 * G } } as unknown as ModelEntry
    const onCpu = cfg({ contextLength: 8192, useDraft: true, draftGpu: 'cpu', splitMode })
    expect(estimateMemory(draft, onCpu, free(6)).verdict).toBe('tight')
    expect(estimateMemory(draft, onCpu, free(16)).verdict).toBe('fits')
    expect(estimateMemory(draft, { ...onCpu, draftGpu: 'gpu' }, free(6)).verdict).toBe('fits')
    const vision = { ...model, mmproj: { path: 'p', sizeBytes: 2 * G } } as ModelEntry
    const est = estimateMemory(vision, cfg({ contextLength: 8192, useMmproj: true, mmprojOnCpu: true, splitMode }), free(1))
    expect(est.verdict).toBe('tight')
    // The benchmark correction rates the verdict again from this sum.
    expect(ramHeldBytes(est)).toBe(2 * G)
  })
})

describe('extra arguments', () => {
  it('keeps a quoted value after = in one argument', () => {
    expect(splitArgs('--chat-template-file="C:\\My Files\\t.jinja" --jinja')).toEqual(['--chat-template-file=C:\\My Files\\t.jinja', '--jinja'])
    expect(splitArgs('--a="say \\"hi\\" now" -b=""')).toEqual(['--a=say "hi" now', '-b='])
  })

  it('leaves the quotes of JSON that is typed without quotes around it', () => {
    expect(splitArgs('--chat-template-kwargs {"a":true} --x={"b":"c"} "d e"')).toEqual(['--chat-template-kwargs', '{"a":true}', '--x={"b":"c"}', 'd e'])
  })
})

describe('automatic split of a loop model', () => {
  const a = 'inkling2_loop'
  const ink = toGgufInfo({
    'general.architecture': a, [`${a}.block_count`]: 24, [`${a}.context_length`]: 1048576, [`${a}.embedding_length`]: 3072,
    [`${a}.attention.head_count`]: Array(24).fill(24), [`${a}.attention.head_count_kv`]: Array(24).fill(8), [`${a}.attention.key_length`]: 128, [`${a}.attention.value_length`]: 128,
    [`${a}.attention.sliding_window`]: 1024, [`${a}.attention.sliding_window_pattern`]: Array.from({ length: 24 }, (_, i) => i % 6 !== 5),
    [`${a}.loop.start`]: 6, [`${a}.loop.end`]: 18, [`${a}.loop.count`]: 3, [`${a}.loop.gate_rank`]: 64, [`${a}.loop.varying`]: false, [`${a}.vocab_size`]: 201024
  }, 'ink.gguf') // prettier-ignore
  const entry = (id: string): ModelEntry => ({ id, name: id, folder: '', path: `C:\\${id}.gguf`, files: [`C:\\${id}.gguf`], sizeBytes: 12 * G, info: id === 'ink' ? ink : null, modifiedAt: 0 }) as ModelEntry

  it('uses the memory that is free once the previous model is gone', async () => {
    // Two 16 GB cards; the model before holds 12 GB of the first. The reading changes only when it is taken again.
    const real = [3.6 * G, 15.6 * G]
    let read = [...real]
    const gpus = () => read.map((freeBytes, index) => ({ index, name: `${index}`, freeBytes, totalBytes: 16 * G }))
    const seen: number[][] = []
    const spawned: string[][] = []
    const mgr = new InstanceManager({
      engine: { resolveExe: async () => 'C:\\llama-server.exe' },
      getModel: entry,
      draftFor: () => undefined,
      getDefaults: () => ({ ...DEFAULT_LOAD_CONFIG }),
      unloadPreviousOnLoad: () => true,
      gpus,
      gpuReading: gpus,
      refreshHardware: async () => {
        read = [...real]
        return true
      },
      estimate: (m: ModelEntry) => {
        if (m.id === 'ink') seen.push([...read])
        return { perGpu: [{ index: 0, bytes: 12 * G }], gpuBytes: 12 * G, verdict: 'fits' }
      },
      vramSettleMs: 1,
      pidFile: join(tmp(), 'p.json'),
      onChange: () => undefined,
      onError: () => undefined,
      spawnServer: (_exe: string, args: string[]) => {
        spawned.push(args)
        return Object.assign(new EventEmitter(), { stdout: new EventEmitter(), stderr: new EventEmitter() })
      },
      killProcess: (p: ChildProcess) => {
        setTimeout(() => {
          real[0] = 15.6 * G
          p.emit('exit', 0)
        }, 2)
      }
    } as never)
    vi.stubGlobal('fetch', async (u: string | URL) => new Response(String(u).includes('props') ? '{"default_generation_settings":{"n_ctx":4096}}' : '{}'))
    await mgr.load('old', null)
    await mgr.load('ink', null)
    const args = spawned[1]
    const now = [{ freeBytes: 15.6 * G }, { freeBytes: 15.6 * G }]
    expect(args[args.indexOf('--tensor-split') + 1]).toBe(planLoopSplit(ink, DEFAULT_LOAD_CONFIG, now)!.split)
    // The estimate kept with the model rates the same memory.
    expect(seen.at(-1)).toEqual([15.6 * G, 15.6 * G])
    await mgr.unloadAll()
  })
})

describe('quantize', () => {
  const setup = (over: Partial<QuantizeDeps> = {}, sizeBytes = 1000, fails = '') => {
    const root = tmp()
    const models = join(root, 'models')
    mkdirSync(models)
    writeFileSync(join(models, 'M-BF16.gguf'), 'source')
    writeFileSync(join(root, 'config.json'), '{}')
    writeFileSync(join(root, 'text.txt'), 'text')
    let last: QuantizeProgress | null = null
    const inputs: string[] = []
    const svc = new QuantizeService({
      resolveExe: async () => join(root, 'llama-server'),
      findPython: async () => ({ command: 'python', args: [], version: '3.12' }),
      models: () => [{ id: 'm', name: 'M', folder: '', path: join(models, 'M-BF16.gguf'), files: [], sizeBytes, info: { architecture: 'llama', quantization: 'BF16', hasChatTemplate: true }, modifiedAt: 0 } as unknown as ModelEntry],
      modelsDir: () => models,
      onProgress: (p) => (last = p),
      onLog: () => undefined,
      onWritten: () => undefined,
      freeBytes: async () => null,
      findTool: (_exe, name) => join(root, name),
      findConverter: () => join(root, 'convert_hf_to_gguf.py'),
      spawnProcess: (cmd, args) =>
        fakeChild(() => {
          const flag = ['--outfile', '-o'].find((f) => args.includes(f))
          if (flag) writeFileSync(args[args.indexOf(flag) + 1], 'made')
          else {
            const at = args.findIndex((x) => x.startsWith(models) && x.includes('.rulz-quantize-') && /-Q\w+\.gguf$/.test(x))
            inputs.push(basename(args[at - 1]))
            if (args[at + 1] === fails) return 3
            writeFileSync(args[at], basename(cmd))
          }
          return 0
        }),
      ...over
    })
    const ended = async (): Promise<string> => {
      await expect.poll(() => last?.state !== 'running' && readdirSync(models).every((f) => !f.startsWith('.rulz')), { timeout: 10_000, interval: 5 }).toBe(true)
      return last!.state
    }
    const job = (o: Partial<QuantizeJob>): QuantizeJob => ({ source: { kind: 'gguf', modelId: 'm' }, types: ['Q8_0', 'Q4_K_M'], imatrix: { kind: 'none' }, outputTensorType: '', embeddingType: '', outFolder: models, baseName: 'M', threads: null, ...o })
    return { root, models, svc, ended, job, inputs }
  }

  it('refuses several types that do not fit on the drive together', async () => {
    // About 53, 41 and 36 GB, all of which stay in the folder.
    const types = ['Q8_0', 'Q6_K', 'Q5_K_M']
    const small = setup({ freeBytes: async () => 60e9 }, 100e9)
    expect(await small.svc.start(small.job({ types }))).toMatchObject({ ok: false, error: expect.stringContaining('Not enough free space') })
    const large = setup({ freeBytes: async () => 160e9 }, 100e9)
    expect((await large.svc.start(large.job({ types }))).ok).toBe(true)
    expect(await large.ended()).toBe('done')
  })

  it('keeps the finished importance matrix when a later type fails', async () => {
    const r = setup({}, 1000, 'Q4_K_M')
    expect((await r.svc.start(r.job({ imatrix: { kind: 'make', calibration: join(r.root, 'text.txt'), gpuLayers: null, chunks: null } }))).ok).toBe(true)
    expect(await r.ended()).toBe('failed')
    expect(readdirSync(r.models).sort()).toEqual(['M-BF16.gguf', 'M-Q8_0.gguf', 'M.imatrix.gguf'])
  })

  it('keeps the converted model that was asked for when a later type fails', async () => {
    const r = setup({}, 1000, 'Q4_K_M')
    expect((await r.svc.start(r.job({ source: { kind: 'hf', folder: r.root, convertType: 'f16', keepConverted: true } }))).ok).toBe(true)
    expect(await r.ended()).toBe('failed')
    expect(readdirSync(r.models).sort()).toEqual(['M-BF16.gguf', 'M-F16.gguf', 'M-Q8_0.gguf'])
    expect(r.inputs).toEqual(['M-F16.gguf', 'M-F16.gguf'])
  })
})
