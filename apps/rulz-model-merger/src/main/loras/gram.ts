// The block table: for every block the inner products of the LoRAs' changes, worked out from the low-rank factors (the
// big out x in matrix is never formed). Pure. Weights and block strengths are left out on purpose: each is one factor
// for one LoRA in one block, so the page applies them without computing anything again.
import type { LoraBlockTable } from '@shared/loraMerge'
import { tensorValues } from '../models/tensors'
import { blockOf } from './blocks'
import { checkLoraMerge, collectSources, describeMergeInput, inLayerOrder, parseLoraLayers, type LayerSource, type MergeInput } from './merge'

/** A change this small beside what its factors could make is rounding noise of parts that cancel: it counts as none. */
const NOISE = 1e-14

/** The factors of one input's layer, both as rank rows: up's columns, and down's rows. */
interface Factors {
  input: number
  rank: number
  out: number
  inFlat: number
  up: Float64Array
  down: Float64Array
  /** alpha / rank. */
  scale: number
  /** The most the squared size could be: the sizes of the rank-1 parts added up, squared. */
  bound: number
}

function dot(a: Float64Array, i: number, b: Float64Array, j: number, n: number): number {
  let s0 = 0
  let s1 = 0
  let s2 = 0
  let s3 = 0
  let k = 0
  for (; k + 3 < n; k += 4) {
    s0 += a[i + k] * b[j + k]
    s1 += a[i + k + 1] * b[j + k + 1]
    s2 += a[i + k + 2] * b[j + k + 2]
    s3 += a[i + k + 3] * b[j + k + 3]
  }
  for (; k < n; k++) s0 += a[i + k] * b[j + k]
  return s0 + s1 + (s2 + s3)
}

function factorsOf(inputs: MergeInput[], { input, layer }: LayerSource): Factors {
  const { name, header, data } = inputs[input]
  const { rank, out, inFlat } = layer
  const u = tensorValues(header, data, layer.up)
  const down = tensorValues(header, data, layer.down)
  const scale = layer.alpha === null ? 1 : tensorValues(header, data, layer.alpha)[0] / rank
  const up = new Float64Array(rank * out)
  for (let o = 0; o < out; o++) for (let r = 0; r < rank; r++) up[r * out + o] = u[o * rank + r]
  let sum = 0
  for (let r = 0; r < rank; r++) sum += Math.sqrt(dot(up, r * out, up, r * out, out) * dot(down, r * inFlat, down, r * inFlat, inFlat))
  const bound = (scale * sum) ** 2
  if (!Number.isFinite(bound)) {
    throw new Error(`${name}: the layer ${layer.base} has a value that is not a finite number, so the table cannot be made.`)
  }
  return { input, rank, out, inFlat, up, down, scale, bound }
}

/** <a's change, b's change> = sum over the pairs of rank-1 parts of (up column . up column) x (down row . down row). */
function inner(a: Factors, b: Factors): number {
  // A LoRA with itself is symmetric: half the pairs are enough.
  const same = a === b
  let sum = 0
  for (let i = 0; i < a.rank; i++) {
    for (let j = same ? i : 0; j < b.rank; j++) {
      const x = dot(a.up, i * a.out, b.up, j * b.out, a.out) * dot(a.down, i * a.inFlat, b.down, j * b.inFlat, a.inFlat)
      sum += same && j > i ? 2 * x : x
    }
  }
  return a.scale * b.scale * sum
}

/** What a thread needs for the inner products of any layer, by its index in the merge's layer order: inputs x inputs
 *  values, row by row, 0 for a LoRA without the layer. */
export function layerGrams(inputs: MergeInput[]): (index: number) => number[] {
  const { order, sources } = collectSources(inputs.map((i) => parseLoraLayers(i.header)))
  const n = inputs.length
  return (index) => {
    const list = sources.get(order[index])!
    const parts = list.map((x) => factorsOf(inputs, x))
    const own = parts.map((p) => inner(p, p))
    const live = parts.map((p, i) => own[i] > NOISE * p.bound)
    const g = new Array<number>(n * n).fill(0)
    parts.forEach((a, i) => {
      for (let j = i; j < parts.length; j++) {
        const b = parts[j]
        if (!live[i] || !live[j]) continue
        const v = i === j ? own[i] : inner(a, b)
        if (!Number.isFinite(v)) {
          throw new Error(`${inputs[a.input].name}: the layer ${list[i].layer.base} has values too large to compare, so the table cannot be made.`)
        }
        g[a.input * n + b.input] = v
        g[b.input * n + a.input] = v
      }
    })
    return g
  }
}

/** The inner products per block, summed over the block's layers. Refuses what a merge would refuse. */
export async function computeBlockTable(
  inputs: MergeInput[],
  opts: { onProgress?: (done: number, total: number) => void; signal?: AbortSignal; gram?: (index: number) => Promise<number[]> } = {}
): Promise<LoraBlockTable> {
  const check = checkLoraMerge(
    inputs.map((i) => describeMergeInput(i.name, i.header, null)),
    inputs.map((i) => i.header),
    // 'shrink' so one LoRA is enough; nothing is stacked, so no limit on the ranks.
    { mode: 'shrink', rank: 1, dtype: 'source', noRankLimit: true }
  )
  if (check.problems.length > 0) throw new Error(check.problems.join(' '))
  const n = inputs.length
  const { order, sources } = collectSources(inputs.map((i) => parseLoraLayers(i.header)))
  const blocks = (check.blocks ?? []).map((b) => ({
    key: b.key,
    label: b.label,
    layers: b.layers,
    gram: Array.from({ length: n }, () => new Array<number>(n).fill(0))
  }))
  const byKey = new Map(blocks.map((b) => [b.key, b]))
  const total = order.length
  const gramAt = inLayerOrder(total, () => layerGrams(inputs), opts.gram)
  const stopIfAsked = (): void => {
    if (opts.signal?.aborted) throw Object.assign(new Error('The calculation was cancelled.'), { name: 'AbortError' })
  }
  for (const [index, match] of order.entries()) {
    stopIfAsked()
    const g = await gramAt(index)
    const block = byKey.get(blockOf(sources.get(match)![0].layer))!
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) block.gram[i][j] += g[i * n + j]
    opts.onProgress?.(index + 1, total)
    await new Promise((r) => setImmediate(r))
    stopIfAsked()
  }
  return { blocks }
}
