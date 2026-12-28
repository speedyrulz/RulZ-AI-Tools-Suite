import { describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { DraftKind, LoadConfig, ModelEntry } from '@shared/types'
import { buildServerArgs } from '../src/main/engine/args'
import { parseLoadConfig } from '../src/main/settings/schema'
import { parseDevices, parseVersion } from '../src/main/engine/engine'
import { parseNvidiaSmi } from '../src/main/engine/hardware'
import { describeExitCode, describeLoadLog, splitArgs } from '../src/main/engine/process'
import { creepProgress, creeps, LogLineSplitter, nextProgress, progressFromDots } from '../src/main/engine/progress'
import { estimateMemory, gpuShares, kvCacheBytes } from '../src/main/models/estimate'
import { parseTensorSplit, rebalanceSplit } from '../src/shared/split'
import { draftFiles, resolveDraft } from '../src/shared/draft'

const model: ModelEntry = {
  id: 'Qwen/q.gguf',
  name: 'q',
  folder: 'Qwen',
  path: 'C:\\LLM\\Qwen\\q.gguf',
  files: ['C:\\LLM\\Qwen\\q.gguf'],
  sizeBytes: 9e9,
  mmproj: { path: 'C:\\LLM\\Qwen\\mmproj-BF16.gguf', sizeBytes: 0.9e9 },
  info: { architecture: 'llama', blockCount: 32, headCountKv: 8, keyLength: 128, valueLength: 128, hasChatTemplate: true },
  modifiedAt: 0
}

describe('buildServerArgs', () => {
  it('leaves auto values to llama.cpp and always binds to localhost', () => {
    const args = buildServerArgs({ model, config: { ...DEFAULT_LOAD_CONFIG, contextLength: null }, port: 5555, alias: 'q' })
    expect(args).toContain('--no-webui')
    expect(args.slice(args.indexOf('--host'), args.indexOf('--host') + 2)).toEqual(['--host', '127.0.0.1'])
    expect(args).not.toContain('--ctx-size')
    expect(args).not.toContain('--n-gpu-layers')
    expect(args).toContain('--mmproj')
  })

  it('maps explicit settings to flags', () => {
    const args = buildServerArgs({
      model,
      config: {
        ...DEFAULT_LOAD_CONFIG,
        contextLength: 16384,
        gpuLayers: 20,
        splitMode: 'single',
        mainGpu: 1,
        flashAttention: 'on',
        cacheTypeK: 'q8_0',
        cacheTypeV: 'f16',
        useMmap: false,
        useMmproj: false,
        extraArgs: '--override-tensor "exps=CPU" -v'
      },
      port: 1,
      alias: 'q'
    }).join(' ')
    expect(args).toContain('--ctx-size 16384')
    expect(args).toContain('--n-gpu-layers 20')
    expect(args).toContain('--split-mode none --main-gpu 1')
    expect(args).toContain('--flash-attn on')
    expect(args).toContain('--cache-type-k q8_0')
    expect(args).not.toContain('--cache-type-v')
    expect(args).toContain('--load-mode none')
    expect(args).not.toContain('--mmproj')
    expect(args.endsWith('--override-tensor exps=CPU -v')).toBe(true)
  })
})

describe('KV cache and vision projector arguments', () => {
  const withDraft: ModelEntry = { ...model, draft: { path: 'C:\\LLM\\Qwen\\mtp-q.gguf', sizeBytes: 2e8, kind: 'mtp' } }
  const argsFor = (config: Partial<typeof DEFAULT_LOAD_CONFIG>) =>
    buildServerArgs({ model: withDraft, config: { ...DEFAULT_LOAD_CONFIG, ...config }, port: 1, alias: 'q' }).join(' ')

  it('defaults to a q8_0 KV cache for the model and the draft', () => {
    const args = argsFor({})
    expect(args).toContain('--cache-type-k q8_0 --cache-type-v q8_0')
    expect(args).toContain('--spec-draft-type-k q8_0 --spec-draft-type-v q8_0')
    expect(args).not.toContain('--flash-attn')
  })

  it('keeps V at f16 when flash attention is off, since llama.cpp refuses a quantized V cache then', () => {
    const args = argsFor({ flashAttention: 'off' })
    expect(args).toContain('--flash-attn off')
    expect(args).toContain('--cache-type-k q8_0')
    expect(args).not.toContain('--cache-type-v')
    expect(args).toContain('--spec-draft-type-k q8_0')
    expect(args).not.toContain('--spec-draft-type-v')
    expect(argsFor({ flashAttention: 'on' })).toContain('--cache-type-v q8_0')
  })

  it('leaves f16 to llama.cpp and passes other types through', () => {
    const f16 = argsFor({ cacheTypeK: 'f16', cacheTypeV: 'f16', draftCacheTypeK: 'f16', draftCacheTypeV: 'f16' })
    expect(f16).not.toMatch(/--cache-type-|--spec-draft-type-/)
    expect(argsFor({ cacheTypeV: 'q4_0' })).toContain('--cache-type-v q4_0')
  })

  it('counts the f16 fallback in the memory estimate', () => {
    const q8 = kvCacheBytes(model, { ...DEFAULT_LOAD_CONFIG }, 8192)!
    const faOff = kvCacheBytes(model, { ...DEFAULT_LOAD_CONFIG, flashAttention: 'off' }, 8192)!
    expect(faOff).toBeCloseTo(1024 ** 3 * ((34 / 32 + 2) / 4))
    expect(faOff).toBeGreaterThan(q8)
  })

  it('keeps the vision projector on the CPU when asked', () => {
    expect(argsFor({})).not.toContain('--no-mmproj-offload')
    expect(argsFor({ mmprojOnCpu: true })).toContain('--mmproj C:\\LLM\\Qwen\\mmproj-BF16.gguf --no-mmproj-offload')
    expect(argsFor({ mmprojOnCpu: true, useMmproj: false })).not.toMatch(/mmproj/)
    const cfg = { ...DEFAULT_LOAD_CONFIG, contextLength: 8192 }
    const gpu = estimateMemory(model, cfg, { vramBytes: 30e9, ramBytes: 60e9 })
    const cpu = estimateMemory(model, { ...cfg, mmprojOnCpu: true }, { vramBytes: 30e9, ramBytes: 60e9 })
    expect(gpu.gpuBytes - cpu.gpuBytes).toBeCloseTo(model.mmproj!.sizeBytes)
  })

  it('keeps MoE experts on the CPU when asked', () => {
    expect(argsFor({})).not.toMatch(/cpu-moe|override-tensor/)
    expect(argsFor({ cpuMoe: 'all' })).toContain('--cpu-moe')
    expect(argsFor({ cpuMoe: 12 })).toContain('--n-cpu-moe 12')
    expect(argsFor({ overrideTensors: ' blk\\.1\\.ffn_.*_exps=CPU \r\n\nexps=CUDA0, junk' })).toContain(
      '--override-tensor blk\\.1\\.ffn_.*_exps=CPU,exps=CUDA0'
    )
    expect(parseLoadConfig({ cpuMoe: 0 }).cpuMoe).toBe('off')
    expect(parseLoadConfig({ cpuMoe: 4 }).cpuMoe).toBe(4)
  })

  it('takes tensors that the override rules keep on the CPU off the GPU estimate', () => {
    // A Qwen4-style split: experts per layer, plus a big per-layer token embedding table in its own shard.
    const sizes = {
      'token_embd.weight': 1e9,
      'per_layer_token_embd.weight': 10e9,
      'blk.#.ffn_up_exps.weight': [0, 2e9, 2e9, 2e9],
      'blk.#.attn_q.weight': [1e8, 1e8, 1e8, 1e8]
    }
    const m: ModelEntry = { ...model, mmproj: undefined, sizeBytes: 18e9, info: { ...model.info!, expertCount: 8, expertBytesByLayer: [0, 2e9, 2e9, 2e9], tensorSizes: sizes } }
    const cfg = { ...DEFAULT_LOAD_CONFIG, contextLength: 8192 }
    const free = { vramBytes: 30e9, ramBytes: 60e9 }
    // On a GPU only when a rule puts it there: llama.cpp keeps this table in RAM by itself.
    const base = estimateMemory(m, { ...cfg, overrideTensors: 'per_layer_token_embd=CUDA0' }, free)
    expect(base.cpuOverrideBytes).toBe(0)
    const ple = estimateMemory(m, { ...cfg, overrideTensors: 'per_layer_token_embd=CPU' }, free)
    expect(ple.cpuOverrideBytes).toBe(10e9)
    expect(ple.cpuTableBytes).toBeUndefined()
    expect(estimateMemory(m, cfg, free)).toEqual({ ...ple, cpuTableBytes: 10e9 })
    // With its 3% of overhead: a table in RAM needs no room on a GPU.
    expect(base.gpuBytes - ple.gpuBytes).toBeCloseTo(10.3e9)
    expect(base.totalBytes - ple.totalBytes).toBeCloseTo(0.3e9)
    // Rules to a GPU buffer, or patterns that match nothing or don't parse, move nothing.
    expect(estimateMemory(m, { ...cfg, overrideTensors: 'per_layer_token_embd=CUDA0\nnope=CPU\n([=CPU' }, free).cpuOverrideBytes).toBe(0)
    // The first matching rule decides, as in llama.cpp.
    expect(estimateMemory(m, { ...cfg, overrideTensors: 'per_layer=CUDA0\ntoken_embd=CPU' }, free).cpuOverrideBytes).toBe(1e9)
    // Layer patterns match per layer; experts --cpu-moe already moved are not counted twice.
    expect(estimateMemory(m, { ...cfg, overrideTensors: 'blk\\.(2|3)\\.ffn_.*_exps=CPU' }, free).cpuOverrideBytes).toBe(14e9)
    const both = estimateMemory(m, { ...cfg, cpuMoe: 'all', overrideTensors: 'exps=CPU,per_layer_token_embd=CPU' }, free)
    expect(both.cpuExpertBytes).toBe(6e9)
    expect(both.cpuOverrideBytes).toBe(10e9)
    expect(estimateMemory(m, { ...cfg, cpuMoe: 2, overrideTensors: 'exps=CPU' }, free).cpuOverrideBytes).toBe(14e9)
    // What the rules keep in RAM has to fit there.
    expect(estimateMemory(m, { ...cfg, overrideTensors: 'per_layer_token_embd=CPU' }, { vramBytes: 30e9, ramBytes: 8e9 }).verdict).toBe('tight')
  })

  it('takes CPU-held experts off the GPU estimate', () => {
    const moe: ModelEntry = { ...model, mmproj: undefined, info: { ...model.info!, expertCount: 8, expertBytesByLayer: [0, 2e9, 2e9, 2e9] } }
    const cfg = { ...DEFAULT_LOAD_CONFIG, contextLength: 8192 }
    const free = { vramBytes: 30e9, ramBytes: 60e9 }
    const base = estimateMemory(moe, cfg, free)
    expect(base.cpuExpertBytes).toBe(0)
    const all = estimateMemory(moe, { ...cfg, cpuMoe: 'all' }, free)
    expect(all.cpuExpertBytes).toBe(6e9)
    expect(base.gpuBytes - all.gpuBytes).toBeCloseTo(6e9)
    expect(all.totalBytes).toBe(base.totalBytes)
    // The first two layers: a dense one and one with experts.
    expect(estimateMemory(moe, { ...cfg, cpuMoe: 2 }, free).cpuExpertBytes).toBe(2e9)
    expect(estimateMemory(moe, { ...cfg, cpuMoe: 99 }, free).cpuExpertBytes).toBe(6e9)
    // Without measured expert sizes nothing is moved, so the estimate stays on the high side.
    expect(estimateMemory(model, { ...cfg, cpuMoe: 'all' }, free).cpuExpertBytes).toBe(0)
    // Experts that don't fit in RAM make the load tight.
    expect(estimateMemory(moe, { ...cfg, cpuMoe: 'all' }, { vramBytes: 30e9, ramBytes: 4e9 }).verdict).toBe('tight')
  })

  it('asks llama-server to reuse cached chunks', () => {
    expect(argsFor({})).toContain('--cache-reuse 256')
  })
})

describe('sampling default arguments', () => {
  it('passes the set values and leaves the rest to llama.cpp', () => {
    const none = buildServerArgs({ model, config: DEFAULT_LOAD_CONFIG, port: 1, alias: 'q' }).join(' ')
    expect(none).not.toMatch(/--temp|--top-k|--top-p|--min-p|--repeat-penalty|--presence-penalty/)
    const sampling = { ...DEFAULT_LOAD_CONFIG.sampling, temperature: 0.6, topK: 20, minP: 0 }
    const args = buildServerArgs({ model, config: { ...DEFAULT_LOAD_CONFIG, sampling }, port: 1, alias: 'q' }).join(' ')
    expect(args).toContain('--temp 0.6 --top-k 20 --min-p 0')
    expect(args).not.toContain('--top-p')
  })
  it('passes DRY and XTC defaults only when set', () => {
    const none = buildServerArgs({ model, config: DEFAULT_LOAD_CONFIG, port: 1, alias: 'q' }).join(' ')
    expect(none).not.toMatch(/--dry-|--xtc-/)
    const sampling = {
      ...DEFAULT_LOAD_CONFIG.sampling,
      dryMultiplier: 0.8,
      dryBase: 1.5,
      dryAllowedLength: 3,
      dryPenaltyLastN: 2048,
      drySequenceBreakers: ['\n', 'Aria'],
      xtcProbability: 0.5,
      xtcThreshold: 0.1
    }
    const args = buildServerArgs({ model, config: { ...DEFAULT_LOAD_CONFIG, sampling }, port: 1, alias: 'q' })
    expect(args.join(' ')).toContain('--dry-multiplier 0.8 --dry-base 1.5 --dry-allowed-length 3 --dry-penalty-last-n 2048')
    expect(args.join(' ')).toContain('--xtc-probability 0.5 --xtc-threshold 0.1')
    const at = args.indexOf('--dry-sequence-breaker')
    expect(args.slice(at, at + 4)).toEqual(['--dry-sequence-breaker', '\n', '--dry-sequence-breaker', 'Aria'])
    const off = buildServerArgs({ model, config: { ...DEFAULT_LOAD_CONFIG, sampling: { ...sampling, dryMultiplier: 0 } }, port: 1, alias: 'q' })
    expect(off).not.toContain('--dry-sequence-breaker')
    // -1 (whole context) is the server's default and some builds refuse it as an argument: left out.
    const whole = buildServerArgs({ model, config: { ...DEFAULT_LOAD_CONFIG, sampling: { ...sampling, dryPenaltyLastN: -1 } }, port: 1, alias: 'q' })
    expect(whole).not.toContain('--dry-penalty-last-n')
    expect(whole.join(' ')).toContain('--dry-multiplier 0.8')
    const zero = buildServerArgs({ model, config: { ...DEFAULT_LOAD_CONFIG, sampling: { ...sampling, dryPenaltyLastN: 0 } }, port: 1, alias: 'q' })
    expect(zero.join(' ')).toContain('--dry-penalty-last-n 0')
  })
})

describe('describeExitCode', () => {
  it('explains a missing DLL whether the code is signed or unsigned', () => {
    expect(describeExitCode(3221225781)).toMatch(/DLL .* could not be found/)
    expect(describeExitCode(-1073741515)).toMatch(/0xC0000135/)
    expect(describeExitCode(1)).toBeUndefined()
  })
})

describe('describeLoadLog', () => {
  it('names an architecture the llama.cpp build does not know', () => {
    const log = [
      '0.00.225.842 E common_fit_params: encountered an error while trying to fit params to free device memory: failed to load model',
      "0.00.392.753 E llama_model_load: error loading model: unknown model architecture: 'lfm3'",
      '0.00.394.010 E srv  llama_server: exiting due to model loading error'
    ]
    const msg = describeLoadLog(log)
    expect(msg).toContain("model type 'lfm3'")
    expect(msg).toMatch(/Update llama\.cpp and rebuild/)
  })

  it('points to the build setting, not to a rebuild, for a server on a rental', () => {
    const msg = describeLoadLog(["E llama_model_load: error loading model: unknown model architecture: 'inkling2_loop'"], { label: 'rulz-llm-ab12', tag: 'b12407' })
    expect(msg).toContain('rulz-llm-ab12 (b12407)')
    expect(msg).toContain("model type 'inkling2_loop'")
    expect(msg).toContain('llama.cpp build for instances')
    expect(msg).not.toMatch(/rebuild/)
  })

  it('leaves other failures to the raw log', () => {
    expect(describeLoadLog(['E llama_model_load: error loading model: out of memory'])).toBeUndefined()
    expect(describeLoadLog([])).toBeUndefined()
  })
})

describe('draft head arguments', () => {
  const withDraft: ModelEntry = { ...model, draft: { path: 'C:\\LLM\\Qwen\\mtp-q.gguf', sizeBytes: 2e8, kind: 'mtp' } }
  it('passes the sidecar as an MTP draft when enabled', () => {
    const args = buildServerArgs({ model: withDraft, config: { ...DEFAULT_LOAD_CONFIG, draftTokens: 4 }, port: 1, alias: 'q' }).join(' ')
    expect(args).toContain('--spec-type draft-mtp --spec-draft-model C:\\LLM\\Qwen\\mtp-q.gguf')
    expect(args).toContain('--spec-draft-n-max 4')
  })
  it('maps the MTP tuning settings to flags and leaves defaults out', () => {
    const tuned = buildServerArgs({
      model: withDraft,
      config: { ...DEFAULT_LOAD_CONFIG, draftMinTokens: 1, draftPMin: 0.6, draftSampling: 'greedy', draftGpu: 'cpu', draftCacheTypeK: 'q8_0', draftCacheTypeV: 'f16' },
      port: 1,
      alias: 'q'
    }).join(' ')
    expect(tuned).toContain('--spec-draft-n-min 1')
    expect(tuned).toContain('--spec-draft-p-min 0.6')
    expect(tuned).toContain('--spec-draft-sampling greedy')
    expect(tuned).toContain('--spec-draft-ngl 0')
    expect(tuned).toContain('--spec-draft-type-k q8_0')
    expect(tuned).not.toContain('--spec-draft-type-v')
    const plain = buildServerArgs({ model: withDraft, config: DEFAULT_LOAD_CONFIG, port: 1, alias: 'q' }).join(' ')
    expect(plain).not.toMatch(/--spec-draft-(n-min|p-min|sampling|ngl)/)
  })
  it('runs a DFlash2 head as draft-dflash', () => {
    const path = 'D:\\elsewhere\\Qwen4-35B-DFlash2-Q8_0.gguf'
    const config = { ...DEFAULT_LOAD_CONFIG, draftFile: path }
    const args = buildServerArgs({ model: { ...model, draft: resolveDraft(model, config, []) }, config, port: 1, alias: 'q' }).join(' ')
    expect(args).toContain(`--spec-type draft-dflash --spec-draft-model ${path} --spec-draft-n-max 7`)
    expect(args).not.toContain('--spec-draft-p-min')
  })
  it('picks the draft length by the kind of draft on Auto, and keeps what the user set', () => {
    const nMax = (kind: DraftKind, draftTokens: LoadConfig['draftTokens']): string | undefined => {
      const args = buildServerArgs({ model: { ...withDraft, draft: { ...withDraft.draft!, kind } }, config: { ...DEFAULT_LOAD_CONFIG, draftTokens }, port: 1, alias: 'q' })
      const at = args.indexOf('--spec-draft-n-max')
      return at < 0 ? undefined : args[at + 1]
    }
    expect(DEFAULT_LOAD_CONFIG.draftTokens).toBe('auto')
    expect({ mtp: nMax('mtp', 'auto'), eagle3: nMax('eagle3', 'auto'), dflash: nMax('dflash', 'auto'), dspark: nMax('dspark', 'auto') }).toEqual({ mtp: '2', eagle3: '2', dflash: '7', dspark: '2' })
    for (const kind of ['mtp', 'dflash'] as const) {
      expect(nMax(kind, 2)).toBe('2')
      expect(nMax(kind, 5)).toBe('5')
      // An emptied box still means llama.cpp's own default.
      expect(nMax(kind, null)).toBeUndefined()
    }
  })
  it('uses built-in MTP layers without a draft file or offload flag', () => {
    const builtIn: ModelEntry = { ...model, draft: { path: model.path, sizeBytes: 0, kind: 'mtp', builtIn: true } }
    const args = buildServerArgs({ model: builtIn, config: { ...DEFAULT_LOAD_CONFIG, draftGpu: 'cpu' }, port: 1, alias: 'q' }).join(' ')
    expect(args).toContain('--spec-type draft-mtp')
    expect(args).not.toContain('--spec-draft-model')
    expect(args).not.toContain('--spec-draft-ngl')
  })
  it('resolves the chosen draft: automatic, built-in, another file, or none', () => {
    const head = { path: 'C:\\LLM\\Gemma\\Q5\\mtp-gemma.gguf', sizeBytes: 2e8, kind: 'mtp' as const }
    const q5: ModelEntry = { ...model, id: 'q5', draft: head, draftSidecar: head }
    const q6: ModelEntry = { ...model, id: 'q6', info: { ...model.info!, mtpLayers: 1 } }
    const library = [q5, q6]
    const pick = (m: ModelEntry, draftFile: string | null) => resolveDraft(m, { ...DEFAULT_LOAD_CONFIG, draftFile }, library)
    expect(pick(q5, null)).toBe(head)
    expect(pick(model, null)).toBeUndefined()
    expect(pick(q6, 'builtin')).toMatchObject({ builtIn: true, path: q6.path })
    expect(pick(q5, 'builtin')).toBeUndefined()
    expect(pick(q6, head.path)).toBe(head)
    expect(pick(q6, 'D:\\elsewhere\\x-eagle3.gguf')).toMatchObject({ kind: 'eagle3', sizeBytes: 0 })
    expect(pick(q6, 'D:\\elsewhere\\Qwen4-35B-DFlash2-Q8_0.gguf')).toMatchObject({ kind: 'dflash', sizeBytes: 0 })
    expect(draftFiles(library)).toEqual([head])
  })
  it('skips it when disabled or when the sidecar kind is unknown', () => {
    expect(buildServerArgs({ model: withDraft, config: { ...DEFAULT_LOAD_CONFIG, useDraft: false }, port: 1, alias: 'q' }).join(' ')).not.toContain('--spec-type')
    const unknown = { ...withDraft, draft: { path: 'x', sizeBytes: 1 } }
    expect(buildServerArgs({ model: unknown, config: DEFAULT_LOAD_CONFIG, port: 1, alias: 'q' }).join(' ')).not.toContain('--spec-type')
  })
})

describe('splitArgs', () => {
  it('honours quotes', () => {
    expect(splitArgs('-a "b c" d')).toEqual(['-a', 'b c', 'd'])
  })
})

describe('engine output parsing', () => {
  it('reads version and devices', () => {
    const out = 'version: 0.7.0-dev (build 11776, commit ead9f3205)\nAvailable devices:\n  CUDA0: NVIDIA GeForce RTX 5060 Ti (16283 MiB, 15174 MiB free)\n  CUDA1: NVIDIA GeForce RTX 4060 Ti (16379 MiB, 15235 MiB free)\n'
    expect(parseVersion(out)).toBe('0.7.0-dev (build 11776, commit ead9f3205)')
    expect(parseDevices(out)).toEqual([
      { id: 'CUDA0', name: 'NVIDIA GeForce RTX 5060 Ti', totalMiB: 16283, freeMiB: 15174 },
      { id: 'CUDA1', name: 'NVIDIA GeForce RTX 4060 Ti', totalMiB: 16379, freeMiB: 15235 }
    ])
  })
  it('reads nvidia-smi csv', () => {
    expect(parseNvidiaSmi('0, NVIDIA GeForce RTX 5060 Ti, 1200, 16311, 7\n')).toEqual([
      { index: 0, name: 'NVIDIA GeForce RTX 5060 Ti', memUsedMiB: 1200, memTotalMiB: 16311, utilPct: 7 }
    ])
  })
})

describe('load progress', () => {
  it('tracks the dot line and stages', () => {
    const s = new LogLineSplitter()
    expect(s.push('load_tensors: offloaded 33/33 layers\n.....').dots).toBe(5)
    expect(s.push('.....').dots).toBe(10)
    const done = s.push('\nllama_context: constructing\n')
    expect(done.dots).toBe(10)
    expect(done.lines).toEqual(['llama_context: constructing'])
    expect(progressFromDots(100)).toBeCloseTo(0.85)
    expect(nextProgress({ progress: 0.5, stage: 'x' }, 'llama_context: n_ctx = 8192')).toEqual({ progress: 0.86, stage: 'Allocating context' })
    expect(nextProgress({ progress: 0.9, stage: 'x' }, 'load_tensors: foo').progress).toBe(0.9)
  })

  it("follows ninfer-serve's start log (a Qwen4 load on a rented RTX 5090, plan section 5.4)", () => {
    const log = [
      '2026-12-21 16:54:05.860  INFO  starting engine',
      '2026-12-21 16:54:06.619  INFO  loading weights | 20.2 GiB',
      '2026-12-21 16:54:09.000  INFO    loading weights 45.0% | 9.1 GiB/20.2 GiB | 3.5 GiB/s | ETA 3.2s',
      '2026-12-21 16:54:12.389  INFO  weights ready | 20.2 GiB | 5.8s | 3.50 GiB/s',
      '2026-12-21 16:54:32.515  INFO  CUDA graph memory calibrated | 2.0s',
      '2026-12-21 16:54:32.519  INFO  initializing runtime',
      '2026-12-21 16:54:32.520  INFO  pinning host context | 8.56 GiB',
      '2026-12-21 16:54:33.835  INFO  host context pinned | 8.56 GiB | 1.3s',
      '2026-12-21 16:54:33.882  INFO  runtime initialized | 1.4s',
      '2026-12-21 16:54:33.893  INFO  calibrating speculative execution',
      '2026-12-21 16:54:34.069  INFO  speculative execution calibrated | 177 ms',
      '2026-12-21 16:54:34.070  INFO  engine ready | Qwen4-35B-A3B | total 28.2s | weights 20.2 GiB | CUDA sync spin',
      '2026-12-21 16:54:34.070  INFO  context | device 9.57 GiB across 1 rank | host 8.56 GiB | KV ~507,904 tokens | ~62.0 x 8192-token contexts',
      '2026-12-21 16:54:34.083  INFO  listening on http://127.0.0.1:28198 | model qwen4 | auth disabled'
    ]
    const seen: [number, string][] = []
    let p = { progress: 0, stage: 'Starting' }
    for (const line of log) {
      const next = nextProgress(p, line)
      if (next !== p) seen.push([Math.round(next.progress * 1000) / 1000, next.stage])
      p = next
    }
    expect(seen).toEqual([
      [0.03, 'Starting NInfer'],
      [0.05, 'Loading weights'],
      [0.163, 'Loading weights'],
      [0.3, 'Preparing the GPU'],
      [0.82, 'Preparing the GPU'],
      [0.85, 'Starting the runtime'],
      [0.87, 'Reserving host memory'],
      [0.92, 'Starting the runtime'],
      [0.94, 'Calibrating the draft'],
      [0.97, 'Starting server'],
      [0.98, 'Starting server']
    ])
    // A rank or attempt prefix (several GPUs, a retried start) still counts; the same words outside a NInfer line do not.
    expect(nextProgress({ progress: 0, stage: 'x' }, '2026-12-21 16:54:06.619  INFO  [rank 0/node 0] [attempt 2] loading weights | 20.2 GiB').stage).toBe('Loading weights')
    expect(nextProgress({ progress: 0, stage: 'x' }, 'srv  load_model: loading weights from file').progress).toBe(0)
    // Never backwards: a weights percentage after the weights are ready is ignored.
    expect(nextProgress({ progress: 0.3, stage: 'Preparing the GPU' }, '2026-12-21 16:54:09.000  INFO    loading weights 90.0% | x')).toEqual({ progress: 0.3, stage: 'Preparing the GPU' })
  })

  it("creeps through NInfer's silent stages without reaching the next stage (the 0.95.0 rental test, plan section 5.8)", () => {
    const gpu = { progress: 0.3, stage: 'Preparing the GPU' }
    expect(creeps(gpu)).toBe(true)
    expect(creepProgress(gpu, 0)).toBe(0.3)
    // The 21 s of GPU setup the rental measured end near 0.72, below CUDA graphs' 0.82; it never passes 0.8.
    expect(creepProgress(gpu, 21_000)).toBeGreaterThan(0.7)
    expect(creepProgress(gpu, 21_000)).toBeLessThan(0.75)
    expect(creepProgress(gpu, 600_000)).toBeLessThanOrEqual(0.8)
    // Each later moment shows more.
    const steps = [1, 2, 5, 10, 20, 40].map((s) => creepProgress(gpu, s * 1000))
    expect([...steps].sort((a, b) => a - b)).toEqual(steps)
    expect(new Set(steps).size).toBe(steps.length)
    // Weights without percentage lines (6.5 s) stay below weights ready (0.30); host memory below runtime initialized (0.92).
    expect(creepProgress({ progress: 0.05, stage: 'Loading weights' }, 6_500)).toBeGreaterThan(0.2)
    expect(creepProgress({ progress: 0.05, stage: 'Loading weights' }, 600_000)).toBeLessThan(0.3)
    expect(creepProgress({ progress: 0.87, stage: 'Reserving host memory' }, 600_000)).toBeLessThan(0.92)
    // llama.cpp's stages and NInfer's quick ones do not creep, nor does a percentage the weights line gave.
    for (const p of [{ progress: 0.1, stage: 'Loading weights' }, { progress: 0.86, stage: 'Allocating context' }, { progress: 0.82, stage: 'Preparing the GPU' }, { progress: 0.163, stage: 'Loading weights' }]) {
      expect(creeps(p)).toBe(false)
      expect(creepProgress(p, 30_000)).toBe(p.progress)
    }
  })
})

describe('estimateMemory', () => {
  it('computes KV cache from layers, heads and cache type', () => {
    // 32 layers * 8 heads * (128 + 128) * 2 bytes * 8192 tokens = 1 GiB
    expect(kvCacheBytes(model, { ...DEFAULT_LOAD_CONFIG, contextLength: 8192, cacheTypeK: 'f16', cacheTypeV: 'f16' }, 8192)).toBe(1024 ** 3)
    const q8 = kvCacheBytes(model, { ...DEFAULT_LOAD_CONFIG, cacheTypeK: 'q8_0', cacheTypeV: 'q8_0' }, 8192)!
    expect(q8).toBeCloseTo(1024 ** 3 * (34 / 32 / 2))
  })
  it('gives a verdict against free memory', () => {
    const cfg = { ...DEFAULT_LOAD_CONFIG, contextLength: 8192 }
    expect(estimateMemory(model, cfg, { vramBytes: 30e9, ramBytes: 60e9 }).verdict).toBe('fits')
    expect(estimateMemory(model, cfg, { vramBytes: 4e9, ramBytes: 60e9 }).verdict).toBe('partial')
    expect(estimateMemory(model, { ...cfg, gpuLayers: 'all' }, { vramBytes: 4e9, ramBytes: 60e9 }).verdict).toBe('tight')
    expect(estimateMemory(model, cfg, { vramBytes: null, ramBytes: 60e9 }).verdict).toBe('unknown')
  })

  const gpus = [
    { index: 0, name: 'A', freeBytes: 12e9, totalBytes: 16e9 },
    { index: 1, name: 'B', freeBytes: 4e9, totalBytes: 16e9 }
  ]
  const cfg = { ...DEFAULT_LOAD_CONFIG, contextLength: 8192, useMmproj: false }
  it('splits automatically by free memory and by hand by the sliders', () => {
    expect(gpuShares(cfg, gpus)).toEqual([0.75, 0.25])
    expect(gpuShares({ ...cfg, splitMode: 'custom', tensorSplit: '40,60' }, gpus)).toEqual([0.4, 0.6])
    expect(gpuShares({ ...cfg, splitMode: 'single', mainGpu: 1 }, gpus)).toEqual([0, 1])
  })
  it('breaks the GPU estimate down per GPU and judges each one', () => {
    const even = estimateMemory(model, { ...cfg, splitMode: 'custom', tensorSplit: '50,50' }, { vramBytes: 16e9, ramBytes: 60e9, gpus })
    expect(even.perGpu.map((g) => g.index)).toEqual([0, 1])
    expect(even.perGpu[0].bytes).toBeCloseTo(even.perGpu[1].bytes)
    expect(even.gpuBytes).toBeCloseTo(even.perGpu[0].bytes + even.perGpu[1].bytes)
    // About 5 GB each overflows the 4 GB GPU even though 16 GB is free in total.
    expect(even.verdict).not.toBe('fits')
    const weighted = estimateMemory(model, { ...cfg, splitMode: 'custom', tensorSplit: '85,15' }, { vramBytes: 16e9, ramBytes: 60e9, gpus })
    expect(weighted.verdict).toBe('fits')
    const single = estimateMemory(model, { ...cfg, splitMode: 'single', mainGpu: 0 }, { vramBytes: 12e9, ramBytes: 60e9, gpus })
    expect(single.perGpu.map((g) => g.index)).toEqual([0])
  })
})

describe('GPU split sliders', () => {
  it('reads tensor-split strings', () => {
    expect(parseTensorSplit('3,1', 2)).toEqual([0.75, 0.25])
    expect(parseTensorSplit('1', 2)).toEqual([1, 0])
    expect(parseTensorSplit('', 2)).toBeNull()
    expect(parseTensorSplit('1,x', 2)).toBeNull()
    expect(parseTensorSplit('1,1,1', 2)).toBeNull()
  })
  it('keeps the total at 100 when one slider moves', () => {
    expect(rebalanceSplit([50, 50], 0, 70)).toEqual([70, 30])
    expect(rebalanceSplit([50, 25, 25], 0, 20)).toEqual([20, 40, 40])
    expect(rebalanceSplit([100, 0, 0], 0, 40)).toEqual([40, 30, 30])
    const odd = rebalanceSplit([34, 33, 33], 1, 51)
    expect(odd[1]).toBe(51)
    expect(odd.reduce((a, b) => a + b, 0)).toBe(100)
  })
})
