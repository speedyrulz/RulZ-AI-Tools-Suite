// The numbers of the block table (no React, no IPC): sizes, overlap and result size from the inner products the app
// computed once, with the weights and block strengths as they are now.
import { ONE_LORA_EXACT_PROBLEM, STACKED_RANK_PROBLEM_START, type LoraBlockTable, type LoraMergeCheck, type LoraMergeJob } from '@shared/loraMerge'
import { loraJobIsActive, namedList, namedRows, rowBlockValue, type LoraRow } from './loraMerge'

export interface BlockNumbers {
  /** Size of each LoRA's weight change; 0 when it changes nothing here. */
  sizes: number[]
  /** For the two LoRAs asked about: 1 the same direction, -1 against each other; null when one of them has no size. */
  overlap: number | null
  /** Size of the weighted sum of all of them. */
  result: number
}

export interface BlockTableView {
  rows: Array<BlockNumbers & { key: string; label: string; layers: number }>
  total: BlockNumbers
}

/** A sum this small beside its parts is rounding noise of changes that cancel. */
const NOISE = 1e-12

/** From h[i][j], the inner products of the weighted changes. */
function numbers(h: number[][], pair: [number, number]): BlockNumbers {
  const sizes = h.map((row, i) => Math.sqrt(Math.max(0, row[i])))
  const [a, b] = pair
  const both = (sizes[a] ?? 0) * (sizes[b] ?? 0)
  const overlap = both > 0 ? Math.min(1, Math.max(-1, h[a][b] / both)) : null
  let sum = 0
  for (const row of h) for (const v of row) sum += v
  const most = sizes.reduce((n, s) => n + s, 0) ** 2
  return { sizes, overlap, result: sum > NOISE * most ? Math.sqrt(sum) : 0 }
}

/**
 * `rows` are the rows with a LoRA, in the order the table was made for. A LoRA's change in a block is multiplied by its
 * weight and its strength for that block; the total adds up the blocks after that, so it follows both.
 */
export function blockTableView(table: LoraBlockTable, rows: LoraRow[], pair: [number, number] = [0, 1]): BlockTableView {
  const n = rows.length
  const total = Array.from({ length: n }, () => new Array<number>(n).fill(0))
  const out = table.blocks.map((block) => {
    const c = rows.map((r) => r.weight * rowBlockValue(r, block.key))
    // "+ 0" turns -0 into 0.
    const h = c.map((ci, i) => c.map((cj, j) => ci * cj * (block.gram[i]?.[j] ?? 0) + 0))
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) total[i][j] += h[i][j]
    return { key: block.key, label: block.label, layers: block.layers, ...numbers(h, pair) }
  })
  return { rows: out, total: numbers(total, pair) }
}

/** Every pair of the LoRAs, by position: [0, 1], [0, 2], ... */
export function loraPairs(n: number): Array<[number, number]> {
  const out: Array<[number, number]> = []
  for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) out.push([a, b])
  return out
}

/** A size with three digits, a dash for none. */
export function formatChange(v: number): string {
  if (!(v > 0)) return '–'
  if (v >= 1000) return Math.round(v).toLocaleString('en-US')
  return v < 0.001 ? v.toExponential(1) : v.toPrecision(3)
}

export function formatOverlap(v: number | null): string {
  if (v === null) return '–'
  const t = v.toFixed(2)
  return t === '-0.00' ? '0.00' : t
}

/** What a block table is valid for: the named LoRAs in order. Weights and block strengths are applied to it afterwards. */
export function blockTableKey(rows: LoraRow[]): string {
  return namedList(rows).join('\u0000')
}

/** Why Compute is off for the block table; null when it can be pressed. */
export function blockTableBlockReason(s: {
  rows: LoraRow[]
  check: LoraMergeCheck | null
  checking: boolean
  checkError: string | null
  jobs: Array<Pick<LoraMergeJob, 'status'>>
  running: boolean
  rankTableRunning: boolean
}): string | null {
  if (s.running) return 'The table is being computed.'
  if (s.rankTableRunning) return 'The rank table is being computed. Wait for it to finish or cancel it.'
  if (s.jobs.some((j) => loraJobIsActive(j.status))) return 'A LoRA merge is running.'
  const named = namedRows(s.rows).length
  if (named < 1) return 'Pick a LoRA first.'
  if (named < s.rows.length) return 'Pick a LoRA in every row or remove the empty ones.'
  if (s.checking) return 'The LoRAs are still being checked.'
  if (s.checkError) return `The LoRAs could not be checked: ${s.checkError}.`
  if (!s.check) return 'The LoRAs have not been checked yet.'
  // Two problems are about the merged file only and do not stop a comparison.
  const problem = s.check.problems.find((p) => p !== ONE_LORA_EXACT_PROBLEM && !p.startsWith(STACKED_RANK_PROBLEM_START))
  if (problem === undefined) return null
  // With one LoRA the check above may be folded away, so the problem itself is said.
  return named === 1 ? problem : 'Fix the problems above first.'
}
