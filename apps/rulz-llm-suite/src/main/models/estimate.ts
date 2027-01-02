import { effectiveKvTypes } from '@shared/kv'
import { layerPhys, loopShape, offloadsAll, placeLoop, placePositions, planLoopSplit } from '@shared/loopSplit'
import { parseTensorSplit } from '@shared/split'
import { overrideTensorRules } from '../engine/args'
import { PLE_TENSOR } from '@shared/ple'
import { EXPERT_TENSOR, forEachTensor } from './gguf'
import { apportion, capBytesOf, contextFloor, explicitConfig, fillBudgets, FIT_MARGIN, largestContext, solveFill, type FillCosts, type FillPlan } from './fillSplit'
import type { FillEstimate, GgufInfo, KvCacheType, LoadConfig, MemoryEstimate, ModelEntry, ScratchEstimate } from '@shared/types'

const MiB = 1024 * 1024

/** Bytes per element for each KV cache type (block-quantized types include their scales). */
export const KV_BYTES: Record<KvCacheType, number> = {
  f32: 4,
  f16: 2,
  bf16: 2,
  q8_0: 34 / 32,
  q5_1: 24 / 32,
  q5_0: 22 / 32,
  q4_1: 20 / 32,
  q4_0: 18 / 32,
  iq4_nl: 18 / 32
}

/** The fixed state a linear-attention layer keeps per parallel slot: 16 heads x 128 x 128 f32 in the Qwen hybrids (llama_hparams::n_embd_s). */
const RECURRENT_STATE_BYTES = MiB

/**
 * Tokens a sliding-window layer keeps. llama-server gives every parallel request a cache of its own: the window plus a
 * micro-batch, rounded up to 256 cells, and never more than that request's part of the context (llama-kv-cache-iswa.cpp).
 */
function windowContext(i: GgufInfo, cfg: LoadConfig, ctx: number): number {
  if (!i.slidingWindow) return ctx
  const cells = Math.ceil((i.slidingWindow + (cfg.ubatchSize ?? 512)) / 256) * 256
  return Math.min(ctx, Math.max(1, cfg.parallel) * cells)
}

export function kvCacheBytes(model: ModelEntry, cfg: LoadConfig, ctx: number): number | null {
  const i = model.info
  if (!i?.blockCount || !i.headCountKv || !i.keyLength || !i.valueLength) return null
  const kv = effectiveKvTypes(cfg)
  const perToken = i.headCountKv * (i.keyLength * KV_BYTES[kv.k] + i.valueLength * KV_BYTES[kv.v]) + (i.indexerCacheLength ?? 0) * KV_BYTES[kv.k]
  const shape = loopShape(i)
  if (shape) {
    // A loop model keeps one cache per slot (every pass of the loop), not per physical layer.
    let tokens = 0
    for (let s = 0; s < shape.nSlot; s++) tokens += layerContext(i, cfg, ctx, layerPhys(shape, s))
    return perToken * tokens
  }
  if (i.recurrentLayers) {
    let tokens = 0
    for (let l = 0; l < i.blockCount; l++) tokens += layerContext(i, cfg, ctx, l)
    return perToken * tokens + i.recurrentLayers.filter(Boolean).length * RECURRENT_STATE_BYTES * Math.max(1, cfg.parallel)
  }
  const swa = i.slidingWindow && i.slidingWindowFraction ? i.slidingWindowFraction : 0
  const swaCtx = windowContext(i, cfg, ctx)
  const tokenLayers = i.blockCount * ((1 - swa) * ctx + swa * swaCtx)
  return perToken * tokenLayers
}

/** Tokens the KV cache of physical layer `phys` holds: none for linear attention, the window for sliding-window layers, else the context. */
export function layerContext(i: GgufInfo, cfg: LoadConfig, ctx: number, phys: number): number {
  if (i.recurrentLayers?.[phys]) return 0
  if (!i.slidingWindow) return ctx
  const swaCtx = windowContext(i, cfg, ctx)
  if (i.slidingWindowPattern) return i.slidingWindowPattern[phys] ? swaCtx : ctx
  const f = i.slidingWindowFraction ?? 0
  return (1 - f) * ctx + f * swaCtx
}

/** Micro-batch sizes offered when the prompt scratch buffer does not fit, largest first. */
const UBATCH_STEPS = [512, 256, 128, 64, 32]

export interface GpuFree {
  index: number
  name: string
  freeBytes: number
  totalBytes: number
}

export interface FreeMemory {
  vramBytes: number | null
  ramBytes: number
  /** Every GPU in llama.cpp's device order, for the per-GPU breakdown. */
  gpus?: GpuFree[]
}

/** How much of the split model each GPU gets, as llama.cpp does it: by free memory unless split by hand. */
export function gpuShares(cfg: LoadConfig, gpus: GpuFree[]): number[] {
  if (cfg.splitMode === 'single') return gpus.map((g) => (g.index === cfg.mainGpu ? 1 : 0))
  const manual = cfg.splitMode === 'custom' ? parseTensorSplit(cfg.tensorSplit, gpus.length) : null
  if (manual) return manual
  const free = gpus.reduce((sum, g) => sum + g.freeBytes, 0)
  return gpus.map((g) => (free > 0 ? g.freeBytes / free : 1 / gpus.length))
}

/** Expert weights that --cpu-moe / --n-cpu-moe keep in system RAM; 0 when unknown or off. */
export function cpuExpertBytes(model: ModelEntry, cfg: LoadConfig): number {
  const layers = model.info?.expertBytesByLayer
  if (!layers || cfg.cpuMoe === 'off') return 0
  const upTo = cfg.cpuMoe === 'all' ? layers.length : Math.min(cfg.cpuMoe, layers.length)
  return layers.slice(0, upTo).reduce((sum, b) => sum + b, 0)
}

/** Layers whose experts --cpu-moe / --n-cpu-moe keep on the CPU (all of them with 'all'). */
function cpuMoeLayers(cfg: LoadConfig): number {
  if (cfg.cpuMoe === 'off') return 0
  return cfg.cpuMoe === 'all' ? Infinity : cfg.cpuMoe
}

/** Buffer types in system RAM: "CPU", "CPU_REPACK" and the like, and pinned host memory ("CUDA_Host"). */
const RAM_BUFFER = /^cpu|_host$/i

/**
 * Weights that the --override-tensor rules keep in system RAM, beyond the experts that the MoE offload already
 * moves there. As llama.cpp does, the first rule whose pattern is found in a tensor's name decides its buffer, and
 * the --cpu-moe rules come before the custom ones. `byLayer` holds layer tensors, `other` the rest. A per-layer embedding
 * table is an input tensor, which llama.cpp keeps in RAM without a rule: it is in `total` and `other` too, and in `table`.
 */
export function overrideCpuBytes(model: ModelEntry, cfg: LoadConfig): { total: number; byLayer: number[]; other: number; table: number } {
  const out = { total: 0, byLayer: [] as number[], other: 0, table: 0 }
  const sizes = model.info?.tensorSizes
  if (!sizes) return out
  const rules: { re: RegExp; ram: boolean }[] = []
  for (const rule of overrideTensorRules(cfg.overrideTensors ?? '')) {
    const at = rule.indexOf('=')
    try {
      rules.push({ re: new RegExp(rule.slice(0, at)), ram: RAM_BUFFER.test(rule.slice(at + 1).trim()) })
    } catch {
      // llama.cpp would refuse the pattern; it moves nothing here.
    }
  }
  if (!rules.some((r) => r.ram) && !(PLE_TENSOR in sizes)) return out
  const moeUpTo = cpuMoeLayers(cfg)
  forEachTensor(sizes, (name, bytes, layer) => {
    const expert = EXPERT_TENSOR.exec(name)
    if (expert && Number(expert[1]) < moeUpTo) return
    const rule = rules.find((r) => r.re.test(name))
    if (!(rule ? rule.ram : name === PLE_TENSOR)) return
    if (!rule) out.table += bytes
    out.total += bytes
    if (layer === null) out.other += bytes
    else {
      while (out.byLayer.length <= layer) out.byLayer.push(0)
      out.byLayer[layer] += bytes
    }
  })
  return out
}

/**
 * Inkling adds a relative-position bias to the attention scores: an n_head x n_kv x n_tokens f32 matrix, twice (the bias
 * and the sum), per micro-batch (src/models/inkling2.cpp). Full-attention layers have n_kv = the context. The logits
 * (vocabulary x micro-batch f32) sit on the GPU of the output layer.
 */
function scratchBytes(nHead: number, ctx: number, vocab: number, ubatch: number, full: boolean, output: boolean): number {
  return (full ? 2 * nHead * ctx * ubatch * 4 : 0) + (output ? vocab * ubatch * 4 : 0)
}

/** Each GPU in use pays this much for its CUDA context and compute buffers. */
export const PER_GPU_BYTES = 600 * MiB

/**
 * GPU memory of the draft besides its file. On a hybrid model an MTP draft runs in a context of its own: compute buffers, and
 * the KV cache of its layer (a built-in one is among the model's layers already). Not counted for other models, whose
 * estimates were never too high.
 */
function draftContextBytes(model: ModelEntry, cfg: LoadConfig, ctx: number | null): number {
  const i = model.info
  if (!cfg.useDraft || model.draft?.kind !== 'mtp' || !i?.recurrentLayers) return 0
  // llama-server takes no placement for a built-in draft (see buildServerArgs).
  if (cfg.draftGpu === 'cpu' && !model.draft.builtIn) return 0
  const kv = effectiveKvTypes(cfg)
  const perToken = (i.headCountKv ?? 0) * ((i.keyLength ?? 0) * KV_BYTES[kv.draftK] + (i.valueLength ?? 0) * KV_BYTES[kv.draftV]) + (i.indexerCacheLength ?? 0) * KV_BYTES[kv.draftK]
  return PER_GPU_BYTES + (model.draft.builtIn ? 0 : perToken * (ctx ?? 0))
}

/** Whether the llama.cpp build has the automatic GPU cache; 'unknown' = not asked yet or no answer. */
export type MoeCacheSupport = 'yes' | 'no' | 'unknown'

/**
 * Rough memory estimate for loading `model` with `cfg`. Errs on the high side. `adapterBytes` is the
 * size of the LoRA adapter files the load would add; they follow the model's weights onto the GPU.
 * `moeCache`: whether the build has the automatic GPU cache; the caller decides what 'unknown' means.
 */
export function estimateMemory(model: ModelEntry, cfg: LoadConfig, free: FreeMemory, adapterBytes = 0, moeCache: MoeCacheSupport = 'yes', fillPlan?: FillPlan | null): MemoryEstimate {
  // 'Fill one GPU first' works out where every layer goes from the free memory it is given, then rates that placement.
  if (cfg.splitMode === 'fill') return estimateFill(model, cfg, free, adapterBytes, moeCache, fillPlan)
  if (cfg.moeCache) {
    // The cache replaces cpuMoe. A load that leaves it out (dense model, a build without it, no GPU layers) is a normal one.
    const plain = { ...cfg, moeCache: false }
    const usable = moeCache !== 'no' && (model.info?.expertCount ?? 0) > 0 && cfg.gpuLayers !== 0
    if (!usable) return estimateMemory(model, plain, free, adapterBytes)
    // A model that fits whole gets no cache; otherwise its experts stay in RAM and the free VRAM becomes the cache.
    const whole = estimateMemory(model, { ...plain, cpuMoe: 'off' }, free, adapterBytes)
    if (whole.verdict !== 'partial' && whole.verdict !== 'tight') return whole
    // Tight only because of the layers a set number leaves in RAM: the GPUs hold their part, as without the cache.
    if (whole.cpuLayerBytes && (fitsPerGpu(whole) ?? (whole.freeVramBytes !== null && whole.gpuBytes <= whole.freeVramBytes * 0.95))) return whole
    return { ...estimateMemory(model, { ...plain, cpuMoe: 'all' }, free, adapterBytes), moeCache: true }
  }
  const mmprojBytes = cfg.useMmproj && model.mmproj ? model.mmproj.sizeBytes : 0
  // A projector kept on the CPU (--no-mmproj-offload) costs RAM, not VRAM.
  const mmprojGpuBytes = cfg.mmprojOnCpu ? 0 : mmprojBytes
  const draftBytes = cfg.useDraft && model.draft?.kind ? model.draft.sizeBytes : 0
  const cpuExtraBytes = mmprojBytes - mmprojGpuBytes + (cfg.draftGpu === 'cpu' ? draftBytes : 0)
  // A per-layer embedding table is an input layer: llama.cpp keeps it in RAM whatever the split, so it costs no VRAM.
  const pleBytes = model.ple?.sizeBytes ?? 0
  const weightsBytes = model.sizeBytes + mmprojBytes + draftBytes + pleBytes
  // Inkling loop models get their split converted (shared/loopSplit.ts). Passing a tensor split turns llama.cpp's --fit
  // off, so an unset context then means the model's full trained context, for the KV cache and the scratch buffer alike.
  const plan = planLoopSplit(model.info, cfg, free.gpus)
  const ctx = cfg.contextLength ?? (plan ? (model.info?.contextLength ?? null) : null)
  const kvBytes = ctx ? kvCacheBytes(model, cfg, ctx) : null
  const expertCpuBytes = Math.min(cpuExpertBytes(model, cfg), model.sizeBytes)
  const override = overrideCpuBytes(model, cfg)
  const overrideCpu = Math.min(override.total, model.sizeBytes - expertCpuBytes)
  const ramHeldBytes = expertCpuBytes + overrideCpu
  // Tensors kept in RAM can be most of the file (Qwen4's n-gram table): they need no room on a GPU.
  const scaledOverhead = (model.sizeBytes - overrideCpu) * 0.03

  const draftContext = draftContextBytes(model, cfg, ctx)
  const layers = model.info?.blockCount
  const fraction =
    typeof cfg.gpuLayers === 'number' ? (layers ? Math.min(1, cfg.gpuLayers / (layers + 1)) : 1) : 1
  // The part that is divided between GPUs; the vision projector stays whole on the first one.
  // Experts and override tensors kept on the CPU leave the GPU share; the rest of each layer still follows gpuLayers.
  const splitBytes = (model.sizeBytes - ramHeldBytes + adapterBytes + (kvBytes ?? 0)) * fraction + scaledOverhead + (cfg.draftGpu === 'cpu' ? 0 : draftBytes) + draftContext

  const gpus = free.gpus ?? []
  const shares = gpuShares(cfg, gpus)
  const used = gpus.map((g, i) => ({ g, share: shares[i] })).filter((u) => u.share > 0)

  // Inkling: where llama.cpp puts the layers, cache slots and output layer for the split that will really be passed.
  const info = model.info
  const shape = loopShape(info)
  const inkling = info?.architecture === 'inkling2' || info?.architecture === 'inkling2_loop'
  // llama.cpp sums the raw split values in float32 (llama-model.cpp load_tensors), so the placement gets those, not shares.
  const customRaw = cfg.splitMode === 'custom' && parseTensorSplit(cfg.tensorSplit, gpus.length) ? cfg.tensorSplit.split(',').map((p) => Number(p.trim())) : null
  const rawSplit = plan
    ? gpus.map((_, i) => Number(plan.split.split(',')[i] ?? 0))
    : customRaw
      ? gpus.map((_, i) => customRaw[i] ?? 0)
      : cfg.splitMode === 'single'
        ? shares
        : gpus.map((g) => g.freeBytes)
  const place = shape && gpus.length ? placeLoop(shape, rawSplit, cfg.gpuLayers) : null
  let slotGpu: (number | null)[] | null = place?.slotGpu ?? null
  let outputGpu: number | null = place?.outputGpu ?? null
  if (!shape && inkling && gpus.length && info?.blockCount) {
    const at = placePositions(info.blockCount, rawSplit, cfg.gpuLayers)
    slotGpu = at.slice(0, info.blockCount)
    outputGpu = at[info.blockCount]
  }
  const slotFull = (s: number): boolean => {
    const phys = shape ? layerPhys(shape, s) : s
    return !(info?.slidingWindow && info.slidingWindowPattern?.[phys])
  }

  // Bytes of the model's weights, KV cache and extras per GPU for a loop model, from the placement above.
  let loopBytes: number[] | null = null
  if (shape && info && place) {
    const w = gpus.map(() => 0)
    const kv = gpus.map(() => 0)
    const unit = model.sizeBytes / (shape.nPhys + 1)
    const expertLayers = info.expertBytesByLayer
    const upTo = !expertLayers || cfg.cpuMoe === 'off' ? 0 : cfg.cpuMoe === 'all' ? expertLayers.length : Math.min(cfg.cpuMoe, expertLayers.length)
    place.physGpu.forEach((g, p) => {
      if (g !== null) w[g] += Math.max(0, unit - (p < upTo ? (expertLayers?.[p] ?? 0) : 0) - (override.byLayer[p] ?? 0))
    })
    if (place.outputGpu !== null) w[place.outputGpu] += Math.max(0, unit - override.other)
    if (ctx && info.headCountKv && info.keyLength && info.valueLength) {
      const k = effectiveKvTypes(cfg)
      const perToken = info.headCountKv * (info.keyLength * KV_BYTES[k.k] + info.valueLength * KV_BYTES[k.v])
      place.slotGpu.forEach((g, s) => {
        if (g !== null) kv[g] += perToken * layerContext(info, cfg, ctx, layerPhys(shape, s))
      })
    }
    const extras = adapterBytes + scaledOverhead + (cfg.draftGpu === 'cpu' ? 0 : draftBytes)
    const wTotal = w.reduce((a, b) => a + b, 0)
    const first = Math.max(0, shares.findIndex((x) => x > 0))
    loopBytes = gpus.map((_, g) => w[g] + kv[g] + (wTotal > 0 ? extras * (w[g] / wTotal) : g === first ? extras : 0))
  }

  // The prompt scratch buffer of Inkling models, per GPU (one lump when the GPUs are unknown).
  const nHead = info?.headCount
  // Unset context: llama.cpp's --fit may still shrink it, unless a tensor split is passed (then fit is off and the
  // model's full context is used), so only then is the model's own context length counted.
  const scratchCtx = ctx
  const ubatch = cfg.ubatchSize ?? 512
  const vocab = info?.vocabSize ?? 0
  const canScratch = inkling && !!nHead && !!scratchCtx
  const scratchOn = (g: number, u: number): number => {
    if (!canScratch || !slotGpu) return 0
    // A repeated loop slot reads the weights of its physical layer p, but slot p itself (same weights, same GPU) is
    // counted here too, so every GPU that runs a full-attention layer is covered.
    const full = slotGpu.some((x, s) => x === g && slotFull(s))
    return scratchBytes(nHead, scratchCtx, vocab, u, full, outputGpu === g)
  }
  const scratchWhole = canScratch && !gpus.length ? scratchBytes(nHead, scratchCtx, vocab, ubatch, true, true) : 0

  const perGpu = used.map(({ g, share }, i) => {
    const at = gpus.indexOf(g)
    return {
      index: g.index,
      name: g.name,
      share,
      bytes: (loopBytes ? loopBytes[at] : splitBytes * share) + PER_GPU_BYTES + (i === 0 ? mmprojGpuBytes : 0) + scratchOn(at, ubatch),
      freeBytes: g.freeBytes,
      totalBytes: g.totalBytes
    }
  })

  const overheadBytes = PER_GPU_BYTES * Math.max(1, perGpu.length) + scaledOverhead + draftContext
  const gpuBytes = perGpu.length ? perGpu.reduce((sum, g) => sum + g.bytes, 0) : splitBytes + PER_GPU_BYTES + mmprojGpuBytes + scratchWhole
  const scratchTotal = perGpu.length ? used.reduce((sum, u) => sum + scratchOn(gpus.indexOf(u.g), ubatch), 0) : scratchWhole
  const totalBytes = weightsBytes + adapterBytes + (kvBytes ?? 0) + overheadBytes + scratchTotal
  const cpuLayerBytes = (model.sizeBytes - ramHeldBytes + adapterBytes + (kvBytes ?? 0)) * (1 - fraction)
  const freeVramBytes = perGpu.length ? perGpu.reduce((sum, g) => sum + g.freeBytes, 0) : free.vramBytes

  let verdict: MemoryEstimate['verdict'] = 'unknown'
  if (freeVramBytes !== null) {
    const fits = perGpu.length ? perGpu.every((g) => g.bytes <= g.freeBytes * 0.95) : gpuBytes <= freeVramBytes * 0.95
    // CPU-held experts, override tensors, a PLE table, the layers left on the CPU, and a projector or draft kept there must fit in RAM too (mmap can page them from disk, but slowly).
    const ramOk = ramHeldBytes + pleBytes + cpuLayerBytes + cpuExtraBytes <= free.ramBytes * 0.8
    if (!ramOk) verdict = 'tight'
    else if (fits) verdict = 'fits'
    else if (cfg.gpuLayers === 'auto' && totalBytes <= freeVramBytes + free.ramBytes * 0.8) verdict = 'partial'
    else verdict = 'tight'
  }

  // Which GPU's scratch buffer is what does not fit, and the micro-batch that would make everything fit.
  let scratch: ScratchEstimate | undefined
  if (canScratch) {
    const limit = (g: { freeBytes: number }): number => g.freeBytes * 0.95
    const per = used.map((u) => scratchOn(gpus.indexOf(u.g), ubatch))
    const over = perGpu.findIndex((g, i) => per[i] > 0 && g.bytes > limit(g) && g.bytes - per[i] <= limit(g))
    const fits = (u: number): boolean => perGpu.every((g, i) => g.bytes - per[i] + (per[i] * u) / ubatch <= limit(g))
    const suggested = over >= 0 ? (UBATCH_STEPS.find((u) => u < ubatch && fits(u)) ?? null) : null
    scratch = {
      bytes: over >= 0 ? per[over] : perGpu.length ? Math.max(0, ...per) : scratchWhole,
      ubatch,
      overflowGpu: over >= 0 ? perGpu[over].index : null,
      suggestedUbatch: suggested
    }
  }

  return {
    weightsBytes,
    kvBytes,
    overheadBytes,
    gpuBytes,
    totalBytes,
    contextLength: ctx,
    freeVramBytes,
    freeRamBytes: free.ramBytes,
    verdict,
    perGpu,
    cpuExpertBytes: expertCpuBytes,
    cpuOverrideBytes: overrideCpu,
    ...(override.table ? { cpuTableBytes: Math.min(override.table, overrideCpu) } : {}),
    ...(cpuLayerBytes > 0 ? { cpuLayerBytes } : {}),
    ...(pleBytes ? { pleFileBytes: pleBytes } : {}),
    ...(cpuExtraBytes ? { cpuExtraBytes } : {}),
    adapterBytes,
    ...(scratch ? { scratch } : {}),
    ...(plan ? { loopSplit: { passed: plan.split, percents: plan.percents } } : {})
  }
}

/**
 * The estimate with the automatic GPU cache of a loaded model added to its GPUs, so what unloading the model frees
 * (auto-unload reads perGpu and gpuBytes) includes the cache. `splitMiB` is the per-device list of the server's log
 * (llama.cpp device order = the GPU index); without it the whole cache sits on a single GPU, else it follows the
 * estimate's shares.
 */
export function addMoeCache(est: MemoryEstimate, cacheBytes: number, splitMiB: readonly number[] | null): MemoryEstimate {
  if (!(cacheBytes > 0)) return est
  const per = est.perGpu
  if (!per.length) return { ...est, gpuBytes: est.gpuBytes + cacheBytes, totalBytes: est.totalBytes + cacheBytes }
  let add: number[]
  if (splitMiB && per.some((g) => (splitMiB[g.index] ?? 0) > 0)) add = per.map((g) => (splitMiB[g.index] ?? 0) * MiB)
  else if (per.length === 1) add = [cacheBytes]
  else {
    const shares = per.reduce((sum, g) => sum + g.share, 0)
    add = per.map((g) => cacheBytes * (shares > 0 ? g.share / shares : 1 / per.length))
  }
  const added = add.reduce((sum, b) => sum + b, 0)
  return {
    ...est,
    perGpu: per.map((g, i) => ({ ...g, bytes: g.bytes + add[i] })),
    gpuBytes: est.gpuBytes + added,
    totalBytes: est.totalBytes + added
  }
}

// ---------- Fill one GPU first ----------

/**
 * What every position of the model costs on the GPU it lands on, for the settings of `cfg` and a context length: the
 * real bytes of each layer's tensors (minus the experts and override tensors kept in RAM), its KV cache (a sliding-window
 * layer holds only its window), and the output layer (output tensors; the token embedding when it is tied to them). The
 * token embedding table itself stays on the CPU. The adapters, the draft, the 3% overhead and layers beyond the model's
 * own (built-in MTP) follow the weights. Without tensor sizes every position costs the same.
 */
function fillCosts(model: ModelEntry, cfg: LoadConfig, ctx: number | null, adapterBytes: number): FillCosts | null {
  const info = model.info
  const n = info?.blockCount
  if (!info || !n) return null
  const total = n + 1
  const upTo = cpuMoeLayers(cfg)
  const expert = info.expertBytesByLayer
  const override = overrideCpuBytes(model, cfg)
  const weight = Array.from({ length: total }, () => 0)
  let beyond = 0
  const sizes = info.tensorSizes
  if (sizes) {
    let output = 0
    let embedding = 0
    let hasOutput = false
    forEachTensor(sizes, (name, bytes, layer) => {
      if (layer !== null) {
        if (layer < n) weight[layer] += bytes
        else beyond += bytes
      } else if (name === 'token_embd.weight') embedding += bytes
      else {
        output += bytes
        if (name === 'output.weight') hasOutput = true
      }
    })
    weight[n] = output + (hasOutput ? 0 : embedding)
  } else weight.fill(model.sizeBytes / total)
  for (let l = 0; l < n; l++) weight[l] = Math.max(0, weight[l] - (l < upTo ? (expert?.[l] ?? 0) : 0) - (override.byLayer[l] ?? 0))
  weight[n] = Math.max(0, weight[n] - override.other)

  const kv = Array.from({ length: total }, () => 0)
  if (ctx && info.headCountKv && info.keyLength && info.valueLength) {
    const k = effectiveKvTypes(cfg)
    const perToken = info.headCountKv * (info.keyLength * KV_BYTES[k.k] + info.valueLength * KV_BYTES[k.v]) + (info.indexerCacheLength ?? 0) * KV_BYTES[k.k]
    for (let l = 0; l < n; l++) kv[l] = info.recurrentLayers?.[l] ? RECURRENT_STATE_BYTES * Math.max(1, cfg.parallel) : perToken * layerContext(info, cfg, ctx, l)
  }
  const draftBytes = cfg.useDraft && model.draft?.kind ? model.draft.sizeBytes : 0
  const spread = adapterBytes + Math.max(0, model.sizeBytes - override.total) * 0.03 + (cfg.draftGpu === 'cpu' ? 0 : draftBytes) + draftContextBytes(model, cfg, ctx) + beyond
  const mmproj = cfg.useMmproj && model.mmproj && !cfg.mmprojOnCpu ? model.mmproj.sizeBytes : 0
  // Inkling's scratch buffer (see scratchBytes): per GPU, by the layers it holds.
  const inkling = info.architecture === 'inkling2'
  const nHead = info.headCount
  const canScratch = inkling && !!nHead && !!ctx
  const ubatch = cfg.ubatchSize ?? 512
  const fullAttention = (l: number): boolean => !(info.slidingWindow && info.slidingWindowPattern?.[l])

  // Running sums, so that a run of layers costs one subtraction: a plan tries thousands of splits.
  const heldTo = [0]
  const allTo = [0]
  const fullTo = [0]
  for (let l = 0; l < total; l++) {
    heldTo.push(heldTo[l] + weight[l])
    allTo.push(allTo[l] + weight[l] + kv[l])
    fullTo.push(fullTo[l] + (l < n && canScratch && fullAttention(l) ? 1 : 0))
  }
  return {
    positions: total,
    bytes: (counts) => {
      let used = 0
      let first = -1
      for (let g = 0; g < counts.length; g++) {
        used += counts[g]
        if (first < 0 && counts[g] > 0) first = g
      }
      const start = total - used
      const heldTotal = heldTo[total] - heldTo[start]
      const out: number[] = []
      let at = start
      for (let g = 0; g < counts.length; g++) {
        const c = counts[g]
        if (c === 0) {
          out.push(0)
          continue
        }
        const end = at + c
        const share = heldTotal > 0 ? (spread * (heldTo[end] - heldTo[at])) / heldTotal : g === first ? spread : 0
        out.push(allTo[end] - allTo[at] + share + PER_GPU_BYTES + (g === first ? mmproj : 0) + (canScratch ? scratchBytes(nHead, ctx, info.vocabSize ?? 0, ubatch, fullTo[end] > fullTo[at], end === total) : 0))
        at = end
      }
      return out
    },
    cpuBytes: (cpu) => {
      let sum = 0
      for (let p = 0; p < cpu && p < total; p++) sum += weight[p] + kv[p]
      return sum
    }
  }
}

/** The plan of an Inkling loop model: physical layers split between the GPUs, never spilled to the CPU. */
function planLoop(model: ModelEntry, cfg: LoadConfig, gpus: GpuFree[], main: number, adapterBytes: number): FillPlan | null {
  const info = model.info
  const shape = loopShape(info)
  if (!info || !shape || !offloadsAll(shape, cfg.gpuLayers)) return null
  const free = gpus.map((g) => g.freeBytes)
  const budgets = fillBudgets(free, main, capBytesOf(cfg))
  const others = gpus.map((_, i) => i).filter((i) => i !== main)
  const countsFor = (k: number): number[] => {
    const counts = gpus.map(() => 0)
    counts[main] = k
    apportion(shape.nPhys - k, others.map((i) => free[i])).forEach((c, i) => (counts[others[i]] = c))
    return counts
  }
  // The estimate's own placement of the converted split, so this rates exactly what will run.
  const bytesFor = (ctx: number | null, counts: number[]): number[] => {
    const est = estimateMemory(model, { ...cfg, moeCache: false, splitMode: 'custom', tensorSplit: counts.join(','), contextLength: ctx }, { vramBytes: null, ramBytes: 0, gpus }, adapterBytes)
    return gpus.map((g) => est.perGpu.find((p) => p.index === g.index)?.bytes ?? 0)
  }
  const check = (ctx: number | null, k: number): { counts: number[]; chosenOk: boolean; othersOk: boolean } => {
    const counts = countsFor(k)
    const bytes = bytesFor(ctx, counts)
    return {
      counts,
      chosenOk: counts[main] === 0 || bytes[main] <= budgets[main],
      othersOk: others.every((i) => counts[i] === 0 || bytes[i] <= budgets[i])
    }
  }
  const best = (ctx: number | null): ReturnType<typeof check> => {
    let lo = 0
    let hi = shape.nPhys
    while (lo < hi) {
      const mid = Math.ceil((lo + hi) / 2)
      if (check(ctx, mid).chosenOk) lo = mid
      else hi = mid - 1
    }
    return check(ctx, lo)
  }
  const trained = info.contextLength ?? null
  const kvKnown = !!(info.blockCount && info.headCountKv && info.keyLength && info.valueLength)
  let ctx = cfg.contextLength
  const autoContext = ctx === null
  if (ctx === null) {
    const floor = contextFloor(trained)
    ctx = kvKnown && trained && trained > floor ? largestContext(floor, trained, (c) => { const r = best(c); return r.chosenOk && r.othersOk }) : floor
  }
  const result = best(ctx)
  return {
    counts: result.counts,
    gpuIndexes: gpus.map((g) => g.index),
    mainGpu: cfg.mainGpu,
    positions: shape.nSlot + 1,
    cpuLayers: 0,
    gpuLayers: null,
    tensorSplit: result.counts.join(','),
    contextLength: ctx,
    autoContext,
    limitBytes: budgets[main],
    limitGb: cfg.fillLimitGb ?? null,
    spill: 'none',
    cacheOn: false,
    loop: true,
    feasible: result.chosenOk && result.othersOk
  }
}

function planOne(model: ModelEntry, cfg: LoadConfig, gpus: GpuFree[], main: number, adapterBytes: number): FillPlan | null {
  const info = model.info
  if (!info?.blockCount) return null
  if (loopShape(info)) return planLoop(model, cfg, gpus, main, adapterBytes)
  const total = info.blockCount + 1
  const made = new Map<number | null, FillCosts>()
  const costs = (ctx: number | null): FillCosts => {
    let c = made.get(ctx)
    if (!c) made.set(ctx, (c = fillCosts(model, cfg, ctx, adapterBytes)!))
    return c
  }
  const fixed = cfg.gpuLayers === 'auto' ? null : cfg.gpuLayers === 'all' ? total : Math.min(cfg.gpuLayers, total)
  const sol = solveFill({
    freeBytes: gpus.map((g) => g.freeBytes),
    main,
    capBytes: capBytesOf(cfg),
    fixedLayers: fixed,
    positions: total,
    contextLength: cfg.contextLength,
    trained: info.contextLength ?? null,
    kvKnown: !!(info.headCountKv && info.keyLength && info.valueLength),
    costs
  })
  return {
    counts: sol.counts,
    gpuIndexes: gpus.map((g) => g.index),
    mainGpu: cfg.mainGpu,
    positions: total,
    cpuLayers: total - sol.gpuLayers,
    gpuLayers: sol.gpuLayers,
    tensorSplit: sol.counts.join(','),
    contextLength: sol.contextLength,
    autoContext: sol.autoContext,
    limitBytes: sol.limitBytes,
    limitGb: cfg.fillLimitGb ?? null,
    spill: sol.spill,
    cacheOn: false,
    loop: false,
    feasible: sol.feasible
  }
}

/**
 * Works out "Fill one GPU first" from one reading of the free memory: the layers each GPU gets, the layers left on the CPU,
 * and the context. Null when the setting behaves like Auto: not in fill mode, no layers on the GPU, fewer than two GPUs
 * known, or the filled GPU is not one of them. With the automatic GPU cache the experts stay in RAM and the cache takes the
 * free VRAM itself (the cap does not limit it), unless the whole model fits without it.
 */
export function planFill(model: ModelEntry, cfg: LoadConfig, free: FreeMemory, adapterBytes = 0, moeCache: MoeCacheSupport = 'yes'): FillPlan | null {
  if (cfg.splitMode !== 'fill' || cfg.gpuLayers === 0) return null
  const gpus = free.gpus ?? []
  const main = gpus.findIndex((g) => g.index === cfg.mainGpu)
  if (gpus.length < 2 || main < 0 || !model.info?.blockCount) return null
  const plain = { ...cfg, moeCache: false }
  if (cfg.moeCache && moeCache !== 'no' && (model.info.expertCount ?? 0) > 0) {
    const whole = planOne(model, { ...plain, cpuMoe: 'off' }, gpus, main, adapterBytes)
    if (whole && whole.feasible && whole.cpuLayers === 0) return { ...whole, cacheUnneeded: true }
    const cached = planOne(model, { ...plain, cpuMoe: 'all' }, gpus, main, adapterBytes)
    return cached ? { ...cached, cacheOn: true } : null
  }
  return planOne(model, plain, gpus, main, adapterBytes)
}

/** The estimate of a fill plan (the one given, or one worked out from `free`); like Auto when there is no plan. */
function estimateFill(model: ModelEntry, cfg: LoadConfig, free: FreeMemory, adapterBytes: number, moeCache: MoeCacheSupport, given?: FillPlan | null): MemoryEstimate {
  const plan = given === undefined ? planFill(model, cfg, free, adapterBytes, moeCache) : given
  if (!plan) return estimateMemory(model, { ...cfg, splitMode: 'auto' }, free, adapterBytes, moeCache)
  const run = explicitConfig({ ...cfg, moeCache: false }, plan)
  const est = estimateMemory(model, run, free, adapterBytes)
  const gpus = free.gpus ?? []
  const fill: FillEstimate = {
    mainGpu: plan.mainGpu,
    gpus: plan.gpuIndexes.map((index, i) => ({ index, name: gpus.find((g) => g.index === index)?.name ?? `GPU ${index}`, layers: plan.counts[i] })),
    cpuLayers: plan.cpuLayers,
    layers: plan.positions,
    contextLength: plan.contextLength,
    autoContext: plan.autoContext,
    limitBytes: plan.limitBytes,
    limitGb: plan.limitGb,
    spill: plan.spill,
    ...(plan.cacheUnneeded ? { cacheUnneeded: true } : {})
  }
  const marked = plan.cacheOn ? { moeCache: true as const } : {}
  const costs = plan.loop ? null : fillCosts(model, run, plan.contextLength, adapterBytes)
  if (!costs) return { ...est, fill, ...marked }

  // The real bytes of the layers each GPU got, not an even share of the model.
  const bytes = costs.bytes(plan.counts)
  const weighed = est.perGpu.map((g) => bytes[plan.gpuIndexes.indexOf(g.index)] ?? 0)
  const gpuBytes = weighed.reduce((a, b) => a + b, 0)
  const perGpu = est.perGpu.map((g, i) => ({ ...g, bytes: weighed[i], share: gpuBytes > 0 ? weighed[i] / gpuBytes : g.share }))
  const totalBytes = est.totalBytes + gpuBytes - est.gpuBytes
  const cpuLayerBytes = costs.cpuBytes(plan.cpuLayers)
  let verdict: MemoryEstimate['verdict'] = 'unknown'
  if (est.freeVramBytes !== null) {
    const fits = perGpu.every((g) => g.bytes <= g.freeBytes * FIT_MARGIN)
    // What stays in RAM: the experts and override tensors, a PLE table, a projector or draft kept there, and the layers the CPU runs.
    const ramOk = est.cpuExpertBytes + (est.cpuOverrideBytes ?? 0) + (est.pleFileBytes ?? 0) + (est.cpuExtraBytes ?? 0) + cpuLayerBytes <= est.freeRamBytes * 0.8
    if (!ramOk || !fits) verdict = 'tight'
    else verdict = plan.spill === 'none' ? 'fits' : 'partial'
  }
  return { ...est, perGpu, gpuBytes, totalBytes, cpuLayerBytes, verdict, fill, ...marked }
}

// ---------- VRAM-aware auto-unload (pure helpers) ----------

/**
 * Whether an estimate fits on every GPU it uses, with the same 5% margin as the verdict. Null when it cannot be told
 * (no estimate, or no GPUs known): auto-unload then does nothing. Unlike the verdict this ignores system RAM, which
 * unloading GPU models does not change.
 */
export function fitsPerGpu(est: Pick<MemoryEstimate, 'perGpu' | 'fill'> | null | undefined): boolean | null {
  if (!est || !est.perGpu.length) return null
  // Layers on the CPU because the GPUs are too full: idle models may be unloaded to get them onto a GPU. Layers the cap or the user left off are chosen.
  if (est.fill?.spill === 'memory') return false
  return est.perGpu.every((g) => g.bytes <= g.freeBytes * 0.95)
}

/** The bytes an instance's estimate puts on each GPU, by GPU index. */
type PerGpuBytes = { perGpu?: { index: number; bytes: number }[] } | null | undefined

/**
 * Free memory per GPU after the `freed` estimates are given back and the `reserved` ones (loads still starting, which
 * nvidia-smi does not show yet) are taken, never below 0 or above the GPU's total.
 */
export function adjustFree(gpus: GpuFree[], freed: PerGpuBytes[], reserved: PerGpuBytes[] = []): GpuFree[] {
  const sumOn = (list: PerGpuBytes[], index: number): number => list.reduce((s, e) => s + (e?.perGpu?.find((g) => g.index === index)?.bytes ?? 0), 0)
  return gpus.map((g) => ({ ...g, freeBytes: Math.max(0, Math.min(g.totalBytes, g.freeBytes + sumOn(freed, g.index) - sumOn(reserved, g.index))) }))
}

/**
 * The free memory auto-unload estimates a load with: nvidia-smi's reading per GPU, plus what the `freed` instances and
 * the ones already `stopping` (their memory still shows until the process is gone) give back. `local` is the instances
 * on this PC; `vramBytes` covers the GPUs the config uses. Loads still starting are not counted here: a part of their
 * memory is in the reading and a part is not, so auto-unload waits for them to settle before it reads (see
 * InstanceManager.planRoom) instead of guessing.
 */
export function freeForFit(
  gpus: GpuFree[],
  ramBytes: number,
  cfg: Pick<LoadConfig, 'splitMode' | 'mainGpu'>,
  local: readonly { instanceId: string; status: string; estimate: PerGpuBytes }[],
  freed: readonly string[]
): FreeMemory {
  const adjusted = adjustFree(
    gpus,
    local.filter((i) => freed.includes(i.instanceId) || i.status === 'stopping').map((i) => i.estimate)
  )
  const used = cfg.splitMode === 'single' ? adjusted.filter((g) => g.index === cfg.mainGpu) : adjusted
  return { vramBytes: used.length ? used.reduce((sum, g) => sum + g.freeBytes, 0) : null, ramBytes, gpus: adjusted }
}

/**
 * The idle models to unload, least recently used first: candidates are added in LRU order until `fitsWith` says the load
 * fits, then any of them that is not needed is dropped again (the most recently used first). Null when even all of them
 * are not enough. `candidates` must already be sorted least recently used first.
 */
export function pickUnloadSet(candidates: readonly string[], fitsWith: (ids: string[]) => boolean): string[] | null {
  const chosen: string[] = []
  let ok = false
  for (const id of candidates) {
    chosen.push(id)
    if (fitsWith(chosen)) {
      ok = true
      break
    }
  }
  if (!ok) return null
  for (let i = chosen.length - 1; i >= 0 && chosen.length > 1; i--) {
    const without = chosen.filter((_, j) => j !== i)
    if (fitsWith(without)) chosen.splice(i, 1)
  }
  return chosen
}
