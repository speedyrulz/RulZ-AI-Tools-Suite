// Basalt's own memory plan (`basalt.exe ... --gpu-plan`, one line of JSON) and the app's estimate made from it. Pure
// functions: planner.ts runs Basalt and remembers what it said.
//
// What the numbers mean (docs/configuration/gpus.md of Basalt): a card holds its base (weights, the KV cache of the whole
// context, work space, the encoder) and keeps a reserve free; the experts of a mixture-of-experts model fill what is
// left, and the rest of them stay in RAM. The KV cache starts small and takes room from the experts as a chat grows.
import type { MemoryEstimate, ModelEntry } from '@shared/types'
import type { FreeMemory, GpuFree } from '../models/estimate'
import type { BasaltPlan, BasaltPlanCard } from './runtime'

export interface PlannedCard extends BasaltPlanCard {
  /** 'main', 'peer' (holds experts beside the main card) or 'split' (runs layers of its own). */
  role: 'main' | 'peer' | 'split'
  weightsBytes: number
  /** Work space, runtime and the image encoder: what is neither weights nor KV. */
  workBytes: number
  /** What the load takes there at the start besides experts: the KV cache may still be small then. */
  startBytes: number
  /** The whole KV cache is there from the start, so startBytes grows with the context too. */
  kvAtStart: boolean
  /** The fewest experts this card must hold for the model to run at all. */
  leastExpertBytes: number
}

/** A plan with what the estimate needs besides. */
export interface PlannedLoad extends BasaltPlan {
  cards: PlannedCard[]
}

type Json = Record<string, unknown>
const isObject = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)
const bytes = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : 0)
const text = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')

/** Contexts are planned in steps of 1024 tokens, as Basalt counts them. */
const STEP = 1024
/** The share of a GPU's free memory a load may take for the app to call it fitting (fitsPerGpu in models/estimate.ts). */
const FIT_SHARE = 0.95
/** Experts a token needs at least, as a share of all, when the pack does not say (8 of 256). */
const LEAST_EXPERTS = 1 / 32

/** The JSON line in the output of `--gpu-plan`; null when there is none. */
export function planJson(stdout: string): Json | null {
  for (const line of stdout.split(/\r?\n/).reverse()) {
    if (!line.trimStart().startsWith('{')) continue
    try {
      const v: unknown = JSON.parse(line)
      if (isObject(v)) return v
    } catch {
      // Not the plan: the line before it may be.
    }
  }
  return null
}

/** Why there is no plan: Basalt's words, and whether it will always say so for this model and these settings. */
export interface NoPlan {
  why: string
  lasting: boolean
}

/**
 * Reads the answer of `--gpu-plan`. `asked` are the cards of the load by the app's numbers, the main one first. A field
 * that is missing or of another type counts as 0; an answer without cards that says neither "no" nor why is no plan.
 */
export function readPlan(answer: Json, asked: readonly number[], model: ModelEntry): PlannedLoad | NoPlan {
  const error = text(answer.error)
  if (error) return { why: `Basalt could not plan the memory: ${error}`, lasting: false }
  const m = answer.memory
  if (!isObject(m)) {
    const reason = text(answer.memory_reason)
    return reason ? { why: `Basalt has no memory plan for this model: ${reason}`, lasting: true } : { why: 'Basalt gave no memory plan.', lasting: false }
  }
  const verdict = m.verdict
  const list = Array.isArray(m.cards) ? m.cards.filter(isObject) : []
  if ((verdict !== 'fits' && verdict !== 'ram' && verdict !== 'no') || (!list.length && verdict !== 'no')) {
    return { why: 'Basalt gave a memory plan the app cannot read.', lasting: false }
  }
  const experts = isObject(m.experts) ? m.experts : {}
  const expertBytes = bytes(experts.bytes)
  const perToken = list.map((c) => bytes(isObject(c.kv) ? c.kv.per_token : 0))
  const perTokenAll = perToken.reduce((a, b) => a + b, 0)
  const used = model.info?.expertUsedCount
  const count = model.info?.expertCount
  const least = expertBytes * (used && count ? Math.min(1, used / count) : LEAST_EXPERTS)

  const cards = list.map((c, i): PlannedCard => {
    const kv = isObject(c.kv) ? c.kv : {}
    const held = isObject(c.experts) ? c.experts : {}
    const role = c.role === 'peer' || c.role === 'split' ? c.role : 'main'
    const split = list.some((x) => x.role === 'split')
    // Every card of a split holds the experts of its own layers; the KV per token says how many layers those are.
    const part = split ? (perTokenAll > 0 ? perToken[i] / perTokenAll : 1 / list.length) : 1
    const freeBytes = bytes(c.free)
    const reserveBytes = bytes(c.reserve)
    const weightsBytes = bytes(c.weights)
    const workBytes = bytes(c.workspace) + bytes(c.runtime) + bytes(c.vision)
    const kvStart = bytes(kv.bytes)
    const kvBytes = Math.max(bytes(kv.full), kvStart)
    const expertsStart = bytes(held.bytes)
    const placed = weightsBytes + kvStart + workBytes
    // A card that could not take all its experts was filled to the reserve, so what is not experts is known exactly:
    // some models keep more free beside them than the other fields say.
    const full = role !== 'peer' && expertsStart > 0 && expertsStart < expertBytes * part * 0.98
    return {
      index: typeof c.visible === 'number' && Number.isInteger(c.visible) ? c.visible : (asked[typeof c.device === 'number' ? c.device : i] ?? asked[0]),
      role,
      freeBytes,
      totalBytes: bytes(c.total),
      reserveBytes,
      baseBytes: weightsBytes + kvBytes + workBytes,
      kvBytes,
      kvBytesPerToken: perToken[i],
      expertBytes: expertBytes * part,
      weightsBytes,
      workBytes,
      startBytes: full ? Math.max(placed, freeBytes - reserveBytes - expertsStart) : placed,
      kvAtStart: kvBytes > 0 && kvStart >= kvBytes * 0.999,
      leastExpertBytes: role === 'peer' ? 0 : least * part
    }
  })

  const largestContext: Record<string, number> = {}
  if (isObject(m.largest_context)) {
    for (const [kv, v] of Object.entries(m.largest_context)) if (isObject(v)) largestContext[kv] = bytes(v.starts)
  }
  const host = isObject(m.host) ? m.host : {}
  const why = text(m.why)
  return {
    verdict,
    ...(why ? { why } : {}),
    kv: text(m.kv) || null,
    contextLength: bytes(m.context),
    cards,
    expertBytes,
    hostBytes: Math.max(0, bytes(host.total) - bytes(host.expert_bytes)),
    largestContext
  }
}

/** The longest context of a model whose load settings leave it open and for which there is no plan. */
const OPEN_CONTEXT = 65536
/** Other programs take and give back some GPU memory all the time, and a start that just missed is refused. */
const OPEN_CONTEXT_SPARE = 0.97

/**
 * The context of a load whose setting is left empty: the model's own maximum, or the longest one that starts (`starts`,
 * from a plan) less a little spare. Without a plan 65,536 tokens at most.
 */
export function openContext(model: ModelEntry, starts: number | null): number {
  const most = model.info?.contextLength
  if (!starts) return Math.min(most ?? OPEN_CONTEXT, OPEN_CONTEXT)
  if (most && starts >= most) return most
  return Math.max(STEP, Math.floor((starts * OPEN_CONTEXT_SPARE) / STEP) * STEP)
}

/** The free memory of a card as Basalt sees it: CUDA never gets a part of the memory nvidia-smi counts. */
const usableOn = (card: PlannedCard, gpu: GpuFree): number =>
  Math.max(0, gpu.freeBytes - (card.totalBytes > 0 ? Math.max(0, gpu.totalBytes - card.totalBytes) : 0))

/** The free memory a card needs for the model to start with `context` tokens. */
function needOn(plan: PlannedLoad, card: PlannedCard, context: number): number {
  const need = card.baseBytes + (context - plan.contextLength) * card.kvBytesPerToken + card.reserveBytes + card.leastExpertBytes
  // One card: its longest context was tried out by Basalt, for the free memory of the plan. That is the better answer
  // where a model's work space does not add up from the fields.
  const starts = plan.kv === null ? 0 : (plan.largestContext[plan.kv] ?? 0)
  if (plan.cards.length > 1 || !card.kvBytesPerToken || !starts) return need
  const tried = card.freeBytes - (starts - context) * card.kvBytesPerToken
  return starts >= context ? Math.min(need, tried) : Math.max(need, tried)
}

export interface EstimateInput {
  model: ModelEntry
  plan: PlannedLoad
  /** The context of the load settings; null = left open. */
  contextLength: number | null
  free: FreeMemory
  /** Memory on the main card the plan does not know of (an image encoder that runs beside the engine). */
  extraBytes?: number
}

/**
 * The estimate of a load with the free memory given, which can be another than the plan was made with. Each GPU's `bytes`
 * is what the load takes there: at most 95% of what is free when the base fits, so that the app's rule (fitsPerGpu) calls
 * it fitting and an unload is expected to give back no more than is there; more than 95% when it does not.
 */
export function estimateFromPlan({ model, plan, contextLength, free, extraBytes = 0 }: EstimateInput): MemoryEstimate {
  const starts = plan.kv === null ? null : (plan.largestContext[plan.kv] ?? null)
  const extraOn = (card: PlannedCard): number => (card.role === 'main' ? extraBytes : 0)
  const cards = plan.cards.flatMap((card) => {
    const gpu = free.gpus?.find((g) => g.index === card.index)
    // `usable`: what is left for the model itself.
    return gpu ? [{ card, gpu, usable: Math.max(0, usableOn(card, gpu) - extraOn(card)) }] : []
  })
  // Without a reading of every card nothing can be said about what fits; the sizes are still worth showing.
  const known = cards.length > 0 && cards.length === plan.cards.length

  // The longest context: what is over (or missing) for the planned one, in tokens of KV cache.
  const most = model.info?.contextLength || starts || Infinity
  const room = known
    ? cards.flatMap(({ card, usable }) => (card.kvBytesPerToken > 0 ? [plan.contextLength + (usable - needOn(plan, card, plan.contextLength)) / card.kvBytesPerToken] : []))
    : []
  const longest = room.length ? Math.max(0, Math.floor(Math.min(...room) / STEP) * STEP) : starts
  const maxContext = longest === null ? null : Math.min(longest, most)
  const context = contextLength ?? openContext(model, maxContext)
  const more = context - plan.contextLength
  /** What the card holds with the whole context in use, without experts. */
  const kvOn = (card: PlannedCard): number => Math.max(0, card.kvBytes + more * card.kvBytesPerToken)
  const baseOn = (card: PlannedCard): number => card.baseBytes - card.kvBytes + kvOn(card)

  // Basalt's own answer counts where it was given for just this context: a "no" with as much free memory or less, any
  // other with as much or more.
  const same = known && plan.contextLength === context
  const refused = same && plan.verdict === 'no' && cards.every(({ card, usable }) => usable <= card.freeBytes)
  const starting = same && plan.verdict !== 'no' && cards.every(({ card, usable }) => usable >= card.freeBytes)

  let fits = !refused
  let left = plan.expertBytes
  const placed = cards.map(({ card, gpu, usable }) => {
    const limit = Math.floor(gpu.freeBytes * FIT_SHARE)
    const need = needOn(plan, card, context)
    if (refused || (!starting && need > usable)) {
      fits = false
      return { gpu, bytes: Math.max(Math.ceil(need + extraOn(card)), limit + 1) }
    }
    const space = usable - card.reserveBytes
    const start = card.startBytes + (card.kvAtStart ? more * card.kvBytesPerToken : 0)
    const experts = Math.max(0, Math.min(left, card.expertBytes, space - start))
    left -= experts
    // The experts make room for the KV cache as it grows, so both together never take more than the space.
    return { gpu, bytes: Math.min(limit, Math.round(Math.max(baseOn(card), Math.min(baseOn(card) + experts, space)) + extraOn(card))) }
  })
  const expertBytes = Math.round(plan.expertBytes)
  const expertGpuBytes = known && fits ? Math.min(expertBytes, Math.round(plan.expertBytes - left)) : 0
  const gpuBytes = known ? placed.reduce((sum, p) => sum + p.bytes, 0) : Math.round(plan.cards.reduce((sum, c) => sum + baseOn(c) + extraOn(c), 0))

  let why: string | undefined
  if (!plan.cards.length || (refused && plan.why)) why = plan.why ?? 'Basalt says that it does not fit.'
  else if (known && !fits) {
    why = maxContext
      ? `The longest context that starts with the free GPU memory is about ${maxContext.toLocaleString('en-US')} tokens.`
      : 'The model does not fit into the free GPU memory, not even with a short context and its experts in RAM.'
  }
  return {
    weightsBytes: Math.round(plan.cards.reduce((sum, c) => sum + c.weightsBytes, 0) + plan.expertBytes),
    kvBytes: Math.round(plan.cards.reduce((sum, c) => sum + kvOn(c), 0)),
    overheadBytes: Math.round(plan.cards.reduce((sum, c) => sum + c.workBytes, 0) + extraBytes),
    gpuBytes,
    totalBytes: Math.round(gpuBytes + (expertBytes - expertGpuBytes) + plan.hostBytes),
    contextLength: context,
    freeVramBytes: known ? cards.reduce((sum, c) => sum + c.gpu.freeBytes, 0) : free.vramBytes,
    freeRamBytes: free.ramBytes,
    verdict: !plan.cards.length ? 'tight' : !known ? 'unknown' : !fits ? 'tight' : expertGpuBytes < expertBytes ? 'partial' : 'fits',
    perGpu: known
      ? placed.map(({ gpu, bytes: b }) => ({ index: gpu.index, name: gpu.name, share: gpuBytes > 0 ? b / gpuBytes : 0, bytes: b, freeBytes: gpu.freeBytes, totalBytes: gpu.totalBytes }))
      : [],
    cpuExpertBytes: expertBytes - expertGpuBytes,
    adapterBytes: 0,
    basalt: { source: 'plan', kv: plan.kv, expertBytes, expertGpuBytes, maxContext, ...(why ? { why } : {}) }
  }
}

/** The estimate without a plan: only the size of the pack is known, and it says little about what goes into memory. */
export function estimateFromFile(model: ModelEntry, contextLength: number | null, free: FreeMemory, kv: string | null, why: string): MemoryEstimate {
  return {
    weightsBytes: model.sizeBytes,
    kvBytes: null,
    overheadBytes: 0,
    gpuBytes: 0,
    totalBytes: model.sizeBytes,
    contextLength,
    freeVramBytes: free.vramBytes,
    freeRamBytes: free.ramBytes,
    verdict: 'unknown',
    perGpu: [],
    cpuExpertBytes: 0,
    adapterBytes: 0,
    basalt: { source: 'file', kv, expertBytes: model.basalt?.expertBytes ?? 0, expertGpuBytes: 0, maxContext: null, why }
  }
}
