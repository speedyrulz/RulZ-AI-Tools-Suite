// "Fill one GPU first" (splitMode 'fill'): as many layers as fit on the chosen GPU (up to an optional cap), the rest on the
// other GPUs, and what is still left on the CPU. This file only searches; what a layer costs comes from the caller
// (FillCosts, built in estimate.ts), so the plan the arguments use and the estimate shows is one and the same.
//
// llama.cpp facts it relies on: positions are the layers 0..n-1 and the output layer n. --n-gpu-layers N puts the LAST N
// positions on the GPUs and the first n+1-N on the CPU. --tensor-split with integer counts divides those N positions
// over the GPUs as consecutive runs in device order (shared/loopSplit.ts placePositions mirrors it).
import type { LoadConfig } from '@shared/types'

/** The same 5% margin as the estimate's verdict. */
export const FIT_MARGIN = 0.95
/** Contexts the automatic choice tries: the floor plus whole multiples of this. */
const CTX_STEP = 1024
/** The context an automatic choice never goes under (or the model's own, when that is smaller). */
export const FILL_MIN_CONTEXT = 8192

/** What placing a model costs; the estimate builds one per context length. */
export interface FillCosts {
  /** Positions in the model: the layers and the output layer. */
  positions: number
  /** Bytes on each GPU for `counts` (layers per GPU in device order, put on the last positions of the model). 0 for a GPU with none. */
  bytes(counts: number[]): number[]
  /** Bytes (weights and KV cache) of the first `cpu` positions, which sit in system RAM. */
  cpuBytes(cpu: number): number
}

export interface FillSearch {
  /** Free bytes per GPU, in device order. */
  freeBytes: number[]
  /** Position in `freeBytes` of the GPU filled first. */
  main: number
  /** The most the model may use on that GPU; null = as much as is safely free. */
  capBytes: number | null
  /** Positions the user fixed on the GPUs (n-gpu-layers 'all' or a number); null = as many as fit. */
  fixedLayers: number | null
  positions: number
  /** The context the user set; null = pick one. */
  contextLength: number | null
  /** The model's own context length. */
  trained: number | null
  /** Whether the KV cache size can be told (without it the context is just the floor). */
  kvKnown: boolean
  costs: (ctx: number | null) => FillCosts
}

export interface FillSolution {
  /** Positions per GPU, in device order. */
  counts: number[]
  /** Positions on the GPUs (the sum of counts). */
  gpuLayers: number
  contextLength: number | null
  autoContext: boolean
  /** Every GPU is within its budget. False only for a fixed number of layers that does not fit (placed as well as it can be). */
  feasible: boolean
  spill: 'none' | 'cap' | 'memory'
  /** Budget of the filled GPU. */
  limitBytes: number
}

/** The plan one load follows: the arguments and the estimate both come from it. */
export interface FillPlan {
  /** Layers per GPU, in device order (an Inkling loop model: physical layers). */
  counts: number[]
  /** The GPU index of each entry of `counts`. */
  gpuIndexes: number[]
  /** The GPU filled first (its index). */
  mainGpu: number
  /** Layers of the model, output layer included (loop models: cache slots and output layer). */
  positions: number
  /** Positions on the CPU. */
  cpuLayers: number
  /** The --n-gpu-layers value, or null when the user's own setting is kept (Inkling loop models). */
  gpuLayers: number | null
  tensorSplit: string
  contextLength: number | null
  autoContext: boolean
  limitBytes: number
  limitGb: number | null
  spill: 'none' | 'cap' | 'memory'
  /** The plan is for the automatic GPU cache: the experts stay in RAM and the cache takes the free VRAM. */
  cacheOn: boolean
  /** The automatic GPU cache was asked for, but the whole model fits without it: it loads with its experts on the GPUs and no cache. */
  cacheUnneeded?: boolean
  /** An Inkling loop model: no spill to the CPU. */
  loop: boolean
  /** Every GPU is within its budget. */
  feasible: boolean
}

/** Largest share first, ties by position: `total` split in whole numbers in proportion to `weights`. */
export function apportion(total: number, weights: number[]): number[] {
  const out = weights.map(() => 0)
  if (!out.length || total <= 0) return out
  const sum = weights.reduce((a, b) => a + Math.max(0, b), 0)
  if (!(sum > 0)) {
    out[0] = total
    return out
  }
  const ideal = weights.map((w) => (Math.max(0, w) / sum) * total)
  ideal.forEach((v, i) => (out[i] = Math.floor(v + 1e-9)))
  let left = total - out.reduce((a, b) => a + b, 0)
  const order = ideal.map((v, i) => ({ i, r: v - out[i] })).sort((a, b) => b.r - a.r || a.i - b.i)
  for (let k = 0; left > 0 && order.length; k = (k + 1) % order.length, left--) out[order[k].i]++
  return out
}

/** The GPU (position in the list) each position of the model lands on for `counts`; null = CPU. Same result as placePositions. */
export function positionsOf(positions: number, counts: number[]): (number | null)[] {
  const total = counts.reduce((a, b) => a + b, 0)
  const out: (number | null)[] = Array.from({ length: positions }, () => null)
  let at = positions - total
  counts.forEach((c, g) => {
    for (let i = 0; i < c; i++) out[at++] = g
  })
  return out
}

interface Allocation {
  counts: number[]
  chosenOk: boolean
  othersOk: boolean
}

/** Budgets: 95% of free memory, the filled GPU also under the cap. */
export function fillBudgets(freeBytes: number[], main: number, capBytes: number | null): number[] {
  const budgets = freeBytes.map((f) => Math.max(0, f) * FIT_MARGIN)
  if (capBytes !== null) budgets[main] = Math.min(budgets[main], Math.max(0, capBytes))
  return budgets
}

/**
 * `n` positions with `k` of them on the filled GPU: the rest goes to the other GPUs by free memory, then positions move
 * from an over-full GPU to the one with the most room until each fits (or nothing more can move). Layers can differ a lot in
 * size, so when that does not settle (seen with four GPUs), the other GPUs are packed one after the other instead (packOthers).
 */
function allocate(costs: FillCosts, free: number[], budgets: number[], main: number, n: number, k: number, chosenOnly = false): Allocation {
  const g = budgets.length
  const others = [...Array(g).keys()].filter((i) => i !== main)
  const counts = Array.from({ length: g }, () => 0)
  counts[main] = k
  apportion(n - k, others.map((i) => free[i])).forEach((c, i) => (counts[others[i]] = c))
  let bytes = costs.bytes(counts)
  for (let step = 0; step < 4 * n + g; step++) {
    const over = others.find((i) => counts[i] > 0 && bytes[i] > budgets[i])
    if (over === undefined) break
    const target = others.filter((i) => i !== over).sort((a, b) => budgets[b] - bytes[b] - (budgets[a] - bytes[a]))[0]
    if (target === undefined || budgets[target] - bytes[target] <= 0) break
    counts[over]--
    counts[target]++
    bytes = costs.bytes(counts)
  }
  const rate = (c: number[], b: number[]): Allocation => ({
    counts: c,
    chosenOk: c[main] === 0 || b[main] <= budgets[main],
    othersOk: others.every((i) => c[i] === 0 || b[i] <= budgets[i])
  })
  const shared = rate(counts, bytes)
  if (feasibleAt(shared) || others.length < 2 || (chosenOnly && shared.chosenOk)) return shared
  const packed = packOthers(costs, budgets, main, n, k)
  return packed ? rate(packed, costs.bytes(packed)) : shared
}

/**
 * Places the `n - k` positions that are not on the filled GPU by packing each other GPU as full as it
 * goes, in device order (the runs are consecutive, so this finds a placement whenever there is one for that split around the
 * filled GPU). Every way to divide them between the GPUs before and after the filled one is tried. Null when none fits.
 */
function packOthers(costs: FillCosts, budgets: number[], main: number, n: number, k: number): number[] | null {
  const before = budgets.map((_, i) => i).filter((i) => i < main)
  const after = budgets.map((_, i) => i).filter((i) => i > main)
  const rest = n - k
  const fits = (counts: number[]): boolean => {
    const bytes = costs.bytes(counts)
    return counts.every((c, i) => c === 0 || bytes[i] <= budgets[i])
  }
  /** Fills `group` in order with `count` positions; the last one takes what is left. */
  const pack = (counts: number[], group: number[], count: number): void => {
    const last = group[group.length - 1]
    let left = count
    for (const g of group) {
      if (g === last) {
        counts[g] = left
        break
      }
      let lo = 0
      let hi = left
      while (lo < hi) {
        const mid = Math.ceil((lo + hi) / 2)
        counts[g] = mid
        counts[last] = left - mid
        if (costs.bytes(counts)[g] <= budgets[g]) lo = mid
        else hi = mid - 1
      }
      counts[g] = lo
      left -= lo
      counts[last] = left
    }
  }
  const from = before.length ? (after.length ? 0 : rest) : 0
  const to = before.length ? rest : 0
  for (let b = to; b >= from; b--) {
    const counts = budgets.map(() => 0)
    counts[main] = k
    // The positions after the filled GPU are there from the start, so every run keeps its place while the first ones are packed.
    if (after.length) counts[after[after.length - 1]] = rest - b
    if (before.length) pack(counts, before, b)
    if (after.length) pack(counts, after, rest - b)
    if (fits(counts)) return counts
  }
  return null
}

/**
 * `n` positions on the GPUs: as many on the filled GPU as fit, and whether the rest fits on the others. Known limit: with four
 * or more GPUs, a filled GPU in the middle and layers of very different sizes, fewer layers on the filled GPU could be what
 * makes the rest fit; that is not searched, and a layer may then stay on the CPU without need.
 */
function bestFor(costs: FillCosts, free: number[], budgets: number[], main: number, n: number): Allocation {
  let lo = 0
  let hi = n
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2)
    if (allocate(costs, free, budgets, main, n, mid, true).chosenOk) lo = mid
    else hi = mid - 1
  }
  return allocate(costs, free, budgets, main, n, lo)
}

const feasibleAt = (a: Allocation): boolean => a.chosenOk && a.othersOk

/** The most positions that fit on the GPUs (the first ones stay on the CPU). */
function mostLayers(costs: FillCosts, free: number[], budgets: number[], main: number, upTo: number): number {
  let lo = 0
  let hi = upTo
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2)
    if (feasibleAt(bestFor(costs, free, budgets, main, mid))) lo = mid
    else hi = mid - 1
  }
  return lo
}

/** The largest context from `floor` up in whole steps (at most `max`) for which `ok` holds; the floor when none does. */
export function largestContext(floor: number, max: number, ok: (ctx: number) => boolean): number {
  const steps = Math.max(0, Math.floor((max - floor) / CTX_STEP))
  if (steps === 0 || !ok(floor)) return floor
  let lo = 0
  let hi = steps
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2)
    if (ok(floor + mid * CTX_STEP)) lo = mid
    else hi = mid - 1
  }
  return floor + lo * CTX_STEP
}

/** The context an automatic choice starts from: 8192, or the model's own when that is smaller. */
export function contextFloor(trained: number | null): number {
  return trained ? Math.min(FILL_MIN_CONTEXT, trained) : FILL_MIN_CONTEXT
}

/** Finds the plan: fewest CPU layers first, then the most layers on the filled GPU, with the context picked on the way. */
export function solveFill(s: FillSearch): FillSolution {
  const budgets = fillBudgets(s.freeBytes, s.main, s.capBytes)
  const wanted = s.fixedLayers === null ? s.positions : Math.max(0, Math.min(s.fixedLayers, s.positions))
  const fullFits = (ctx: number | null): boolean => feasibleAt(bestFor(s.costs(ctx), s.freeBytes, budgets, s.main, wanted))

  let ctx = s.contextLength
  let autoContext = false
  if (ctx === null) {
    autoContext = true
    const floor = contextFloor(s.trained)
    ctx = floor
    // Without a KV size nothing says how large a context fits.
    if (s.kvKnown && s.trained && s.trained > floor) ctx = largestContext(floor, s.trained, fullFits)
  }
  const costs = s.costs(ctx)
  let layers = wanted
  if (s.fixedLayers === null) layers = mostLayers(costs, s.freeBytes, budgets, s.main, s.positions)
  const best = bestFor(costs, s.freeBytes, budgets, s.main, layers)

  let spill: FillSolution['spill'] = 'none'
  if (s.fixedLayers === null && layers < s.positions) {
    spill = 'memory'
    // Would the same GPUs hold everything without the cap? Then the cap is what puts layers on the CPU.
    if (s.capBytes !== null && mostLayers(costs, s.freeBytes, fillBudgets(s.freeBytes, s.main, null), s.main, s.positions) >= s.positions) spill = 'cap'
  }
  return { counts: best.counts, gpuLayers: layers, contextLength: ctx, autoContext, feasible: feasibleAt(best), spill, limitBytes: budgets[s.main] }
}

/**
 * The same plan as an ordinary custom-split config: integer counts as the tensor split, the number of GPU layers and the
 * context set. Arguments and estimate are built from this, so they cannot disagree.
 */
export function explicitConfig(cfg: LoadConfig, plan: FillPlan): LoadConfig {
  return {
    ...cfg,
    splitMode: 'custom',
    // Nothing on the GPUs: no split to pass (an all-zero one is not valid).
    tensorSplit: plan.gpuLayers === 0 ? '' : plan.tensorSplit,
    gpuLayers: plan.gpuLayers ?? cfg.gpuLayers,
    contextLength: plan.contextLength,
    ...(plan.cacheOn ? { cpuMoe: 'all' as const } : plan.cacheUnneeded ? { cpuMoe: 'off' as const, moeCache: false } : {})
  }
}

const GiB = 1024 ** 3

/** The cap in bytes, or null when the limit is automatic. */
export function capBytesOf(cfg: Pick<LoadConfig, 'fillLimitGb'>): number | null {
  return typeof cfg.fillLimitGb === 'number' && cfg.fillLimitGb > 0 ? cfg.fillLimitGb * GiB : null
}
