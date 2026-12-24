// Pure helpers for the LoRA merge page (no React, no IPC).
import {
  LORA_BLOCK_LIMIT,
  MAX_LORA_MERGE_INPUTS,
  loraBlocksField,
  type LoraMergeBlock,
  type LoraMergeCheck,
  type LoraMergeDtype,
  type LoraMergeInspectRequest,
  type LoraMergeJob,
  type LoraMergeMode,
  type LoraMergeRecipe,
  type LoraMergeStatus
} from '@shared/loraMerge'
import { splitName } from './merge'

export const LORA_WEIGHT_LIMIT = 10
export const LORA_RANK_CHOICES = [8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512]
export const NAME_MAX = 80

export interface LoraRow {
  name: string
  weight: number
  /** Strength per block, only the ones that are not 1; missing when all are. */
  blocks?: Record<string, number>
}

export const MODE_TEXT: Record<LoraMergeMode, { label: string; text: string }> = {
  concat: { label: 'Keep every rank (exact)', text: "The result is exactly the weighted sum; its rank is the sum of the inputs' ranks." },
  shrink: { label: 'Shrink to a smaller rank', text: 'Smaller file; the app reports how much of each layer it kept. One LoRA is enough.' }
}

export const DTYPE_CHOICES: Array<{ value: LoraMergeDtype; label: string }> = [
  { value: 'source', label: 'Same as the first LoRA' },
  { value: 'bf16', label: 'bf16' },
  { value: 'fp16', label: 'fp16' },
  { value: 'fp32', label: 'fp32' }
]

export function emptyRows(): LoraRow[] {
  return [
    { name: '', weight: 1 },
    { name: '', weight: 1 }
  ]
}

export function addRow(rows: LoraRow[]): LoraRow[] {
  if (rows.length >= MAX_LORA_MERGE_INPUTS) return rows
  return [...rows, { name: '', weight: 1 }]
}

export function removeRow(rows: LoraRow[], i: number): LoraRow[] {
  if (i < 0 || i >= rows.length) return rows
  return rows.filter((_, k) => k !== i)
}

export function moveRow(rows: LoraRow[], i: number, dir: -1 | 1): LoraRow[] {
  const j = i + dir
  if (i < 0 || i >= rows.length || j < 0 || j >= rows.length) return rows
  const next = rows.slice()
  ;[next[i], next[j]] = [next[j], next[i]]
  return next
}

export function setRow(rows: LoraRow[], i: number, patch: Partial<LoraRow>): LoraRow[] {
  if (i < 0 || i >= rows.length) return rows
  const next = rows.slice()
  next[i] = { ...next[i], ...patch }
  // Block strengths belong to the file they were set for: another one may have other blocks.
  if (patch.name !== undefined && patch.name !== rows[i].name && patch.blocks === undefined) delete next[i].blocks
  return next
}

/** Sets the strength of some blocks of one row; 1 is the same as not set. */
export function setRowBlocks(rows: LoraRow[], i: number, keys: string[], value: number): LoraRow[] {
  if (i < 0 || i >= rows.length || !Number.isFinite(value)) return rows
  const v = Math.min(LORA_BLOCK_LIMIT, Math.max(-LORA_BLOCK_LIMIT, value))
  const { blocks, ...row } = rows[i]
  const next = rows.slice()
  next[i] = { ...row, ...loraBlocksField(Object.fromEntries([...Object.entries(blocks ?? {}), ...keys.map((k) => [k, v] as const)])) }
  return next
}

/** All blocks of one row back to 1. */
export function resetRowBlocks(rows: LoraRow[], i: number): LoraRow[] {
  if (!rows[i]?.blocks) return rows
  const { blocks: _, ...row } = rows[i]
  const next = rows.slice()
  next[i] = row
  return next
}

/** How many blocks of a row or a saved input have a strength other than 1. */
export function changedBlockCount(r: { blocks?: Record<string, number> }): number {
  return Object.keys(loraBlocksField(r.blocks).blocks ?? {}).length
}

/** The strength of a block of a row, for its number field. */
export function rowBlockValue(row: LoraRow, key: string): number {
  const v = row.blocks && Object.hasOwn(row.blocks, key) ? row.blocks[key] : 1
  return typeof v === 'number' && Number.isFinite(v) ? v : 1
}

/** "1 block changed", "5 blocks changed". */
export function changedBlocksText(n: number): string {
  return `${n} block${n === 1 ? '' : 's'} changed`
}

export interface BlockFamily {
  /** "double_blocks"; the same for all its blocks. */
  id: string
  /** "Double blocks", "Text encoder". */
  label: string
  /** `short` is the number inside the family ("7"); the whole label when the family is a single block without one. */
  blocks: Array<{ key: string; label: string; short: string; layers: number }>
}

/** The blocks of one input (by its position among the named rows) in the check, by family, in the order of the check. */
export function blockFamilies(blocks: LoraMergeBlock[] | undefined, input: number): BlockFamily[] {
  const out = new Map<string, BlockFamily>()
  for (const b of blocks ?? []) {
    if (!b.inputs.includes(input)) continue
    const dot = b.key.indexOf('.')
    const id = dot < 0 ? b.key : b.key.slice(0, dot)
    const short = dot < 0 ? b.label : b.key.slice(dot + 1)
    const family = out.get(id) ?? { id, label: dot < 0 ? b.label : b.label.slice(0, -short.length).trim(), blocks: [] }
    family.blocks.push({ key: b.key, label: b.label, short, layers: b.layers })
    out.set(id, family)
  }
  return [...out.values()]
}

/** One LoRA with a block strength: it may be kept at every rank, as the result is no copy of it. */
export function isReweight(rows: Array<{ blocks?: Record<string, number> }>): boolean {
  return rows.length === 1 && changedBlockCount(rows[0]) > 0
}

/** Rows that have a LoRA picked, in order. */
export function namedRows(rows: LoraRow[]): LoraRow[] {
  return rows.filter((r) => r.name)
}

export function namedList(rows: LoraRow[]): string[] {
  return namedRows(rows).map((r) => r.name)
}

export function validLoraOutputName(name: string): boolean {
  const t = name.trim()
  return t.length > 0 && t.length <= NAME_MAX && /^[A-Za-z0-9._ -]+$/.test(t)
}

function stem(name: string): string {
  return splitName(name).file.replace(/\.(safetensors|ckpt|pt|pth|bin)$/i, '')
}

/** Stems of the named inputs joined with "_", cleaned to the allowed characters, at most NAME_MAX long. One LoRA shrunk
 *  to a rank is named "<stem>_r<rank>" and one with other block strengths "<stem>_blocks" (given `shrink`), so it does not
 *  look like the file it came from. */
export function suggestLoraOutputName(rows: LoraRow[], shrink?: { mode: LoraMergeMode; rank: number }): string {
  const parts = namedRows(rows)
    .map((r) => stem(r.name))
    .filter(Boolean)
  if (parts.length === 0) return 'merged-lora'
  if (parts.length === 1 && shrink?.mode === 'shrink') parts[0] = `${parts[0]}_r${shrink.rank}`
  else if (parts.length === 1 && shrink && isReweight(namedRows(rows))) parts[0] = `${parts[0]}_blocks`
  const out = parts
    .join('_')
    .replace(/[^A-Za-z0-9 _.-]+/g, '_')
    .replace(/^[.\s_]+/, '')
    .slice(0, NAME_MAX)
    .trim()
  return out === '' ? 'merged-lora' : out
}

export interface BlockState {
  rows: LoraRow[]
  check: LoraMergeCheck | null
  checking: boolean
  checkError: string | null
  jobs: Array<Pick<LoraMergeJob, 'status'>>
  starting: boolean
  outputName: string
  /** The result mode; 'concat' (two or more LoRAs needed) when missing. In 'shrink' one LoRA is enough. */
  mode?: LoraMergeMode
}

/** Why the Merge button is off; null when it can be pressed. */
export function loraMergeBlockReason(s: BlockState): string | null {
  if (s.jobs.some((j) => loraJobIsActive(j.status))) return 'A LoRA merge is running.'
  if (s.starting) return 'Starting.'
  const named = namedRows(s.rows).length
  if (s.mode === 'shrink') {
    if (named < 1) return 'Pick a LoRA to shrink.'
  } else if (named < 2 && !isReweight(namedRows(s.rows))) return 'Pick at least two LoRAs.'
  if (named < s.rows.length) return 'Pick a LoRA in every row or remove the empty ones.'
  if (!validLoraOutputName(s.outputName)) return 'Give the output a valid name.'
  if (s.checking) return 'The LoRAs are still being checked.'
  if (s.checkError) return `The LoRAs could not be checked: ${s.checkError}. Try again.`
  if (!s.check) return 'The LoRAs have not been checked yet.'
  if (s.check.problems.length > 0) return 'Fix the problems above first.'
  return null
}

export function buildRecipe(rows: LoraRow[], opts: { mode: LoraMergeMode; rank: number; dtype: LoraMergeDtype; outputName: string }): LoraMergeRecipe {
  return {
    inputs: namedRows(rows).map((r) => ({ name: r.name, weight: r.weight, ...loraBlocksField(r.blocks) })),
    mode: opts.mode,
    rank: opts.rank,
    dtype: opts.dtype,
    outputName: opts.outputName.trim()
  }
}

export function buildInspectRequest(rows: LoraRow[], opts: { mode: LoraMergeMode; rank: number; dtype: LoraMergeDtype }): LoraMergeInspectRequest {
  return { names: namedList(rows), weights: namedRows(rows).map((r) => r.weight), ...blocksOfRows(rows), mode: opts.mode, rank: opts.rank, dtype: opts.dtype }
}

/** The block strengths of the named rows for a request; no field when no row has any. */
export function blocksOfRows(rows: LoraRow[]): { blocks?: Array<Record<string, number> | null> } {
  const blocks = namedRows(rows).map((r) => loraBlocksField(r.blocks).blocks ?? null)
  return blocks.some((b) => b !== null) ? { blocks } : {}
}

export function formatRankRange(r: { min: number; max: number } | null): string {
  if (!r) return 'unknown'
  return r.min === r.max ? `r${r.min}` : `r${r.min}–${r.max}`
}

/** "LoRA r32", "LoRA r16-64", "OFT block 32" (an OFT or BOFT file has a block size, no rank); the bare format when
 *  neither is known. */
export function formatInputKind(format: string, rank: { min: number; max: number } | null, blockSize?: number | null): string {
  if (rank) return `${format} ${formatRankRange(rank)}`
  return blockSize ? `${format} block ${blockSize}` : format
}

export function formatSize(bytes: number | null): string {
  if (bytes === null) return 'unknown'
  const mib = bytes / 1024 ** 2
  return mib >= 1024 ? `${(mib / 1024).toFixed(1)} GiB` : `${Math.max(0, Math.round(mib))} MiB`
}

/** 0.987 -> "98.7%". */
export function formatPercent(frac: number): string {
  return `${(frac * 100).toFixed(1)}%`
}

export function energyText(e: { mean: number; min: number }): string {
  return `Kept on average ${formatPercent(e.mean)} of each layer (lowest ${formatPercent(e.min)})`
}

export function verifyLine(v: { ok: boolean; message: string }): { tone: 'ok' | 'warn'; text: string } {
  return v.ok ? { tone: 'ok', text: v.message } : { tone: 'warn', text: `The check after saving found a problem: ${v.message}` }
}

export function recipeSummary(r: LoraMergeRecipe): string {
  const changed = (i: { blocks?: Record<string, number> }): string => (changedBlockCount(i) > 0 ? changedBlocksText(changedBlockCount(i)) : '')
  // One LoRA kept at every rank: "Re-weight name (weight 0.8, 3 blocks changed)".
  if (r.inputs.length === 1 && r.mode === 'concat') {
    const [i] = r.inputs
    const how = [i.weight === 1 ? '' : `weight ${Number(i.weight.toFixed(2))}`, changed(i)].filter(Boolean).join(', ')
    return `Re-weight ${stem(i.name)}${how ? ` (${how})` : ''}`
  }
  // One LoRA shrunk to a smaller rank: "Shrink name to rank 32" (and its weight when it is not 1).
  if (r.inputs.length === 1 && r.mode === 'shrink') {
    const w = r.inputs[0].weight
    const how = [w === 1 ? '' : `weight ${Number(w.toFixed(2))}`, changed(r.inputs[0])].filter(Boolean).join(', ')
    return `Shrink ${stem(r.inputs[0].name)} to rank ${r.rank}${how ? ` (${how})` : ''}`
  }
  const inputs = r.inputs.map((i) => `${stem(i.name)} × ${Number(i.weight.toFixed(2))}${changed(i) ? ` with ${changed(i)}` : ''}`).join(', ')
  const mode = r.mode === 'shrink' ? `shrunk to rank ${r.rank}` : 'every rank kept'
  return `${inputs} (${mode})`
}

export function loraJobIsActive(status: LoraMergeStatus): boolean {
  return status === 'running' || status === 'saving'
}

export const LORA_JOB_STATUS: Record<LoraMergeStatus, { label: string; tone: 'ok' | 'warn' | 'danger' | 'idle'; busy: boolean }> = {
  running: { label: 'Running', tone: 'warn', busy: true },
  saving: { label: 'Saving', tone: 'warn', busy: true },
  done: { label: 'Done', tone: 'ok', busy: false },
  error: { label: 'Failed', tone: 'danger', busy: false },
  cancelled: { label: 'Cancelled', tone: 'idle', busy: false }
}

const terminal = (s: LoraMergeStatus): boolean => s === 'done' || s === 'error' || s === 'cancelled'

/** Replaces or adds a job by id, newest first. A finished job is never replaced by an unfinished one. */
export function upsertLoraJob(jobs: LoraMergeJob[], job: LoraMergeJob): LoraMergeJob[] {
  const i = jobs.findIndex((j) => j.id === job.id)
  if (i >= 0) {
    const next = jobs.slice()
    next[i] = terminal(jobs[i].status) && !terminal(job.status) ? jobs[i] : job
    return next
  }
  return [job, ...jobs].sort((a, b) => b.createdAt - a.createdAt)
}

/** What a rank table is valid for: the named LoRAs in order with their weights and block strengths (the chosen rank is not part of it:
 *  the table lists several ranks). A different key means the table is for other inputs. */
export function rankTableKey(rows: LoraRow[]): string {
  return namedRows(rows)
    .map((r) => {
      const { blocks } = loraBlocksField(r.blocks)
      return `${r.name}\u0000${r.weight}${blocks ? `\u0000${JSON.stringify(blocks)}` : ''}`
    })
    .join('\u0001')
}

/** Why Compute is off for the rank table; null when it can be pressed. */
export function rankTableBlockReason(s: {
  rows: LoraRow[]
  check: LoraMergeCheck | null
  checking: boolean
  checkError: string | null
  jobs: Array<Pick<LoraMergeJob, 'status'>>
  running: boolean
  /** The block table is being computed: the two share one slot. */
  blockTableRunning?: boolean
}): string | null {
  if (s.running) return 'The table is being computed.'
  if (s.blockTableRunning) return 'The block table is being computed. Wait for it to finish or cancel it.'
  if (s.jobs.some((j) => loraJobIsActive(j.status))) return 'A LoRA merge is running.'
  const named = namedRows(s.rows).length
  if (named < 1) return 'Pick a LoRA first.'
  if (named < s.rows.length) return 'Pick a LoRA in every row or remove the empty ones.'
  if (s.checking) return 'The LoRAs are still being checked.'
  if (s.checkError) return `The LoRAs could not be checked: ${s.checkError}.`
  if (!s.check) return 'The LoRAs have not been checked yet.'
  if (s.check.problems.length > 0) return 'Fix the problems above first.'
  return null
}

/** "Rank 32" or "Rank 64 (all kept)" for a row of the rank table. */
export function rankTableRowLabel(rank: number, maxRank: number): string {
  return rank >= maxRank ? `${rank} (all kept)` : String(rank)
}

export function jobFraction(p: { done: number; total: number } | null): number | null {
  if (!p || !(p.total > 0)) return null
  return Math.min(1, Math.max(0, p.done / p.total))
}

/** Why "Add to queue" is off on the LoRA merge page: the form's reasons only (a LoRA merge running or starting does not matter). */
export function loraMergeQueueReason(s: BlockState): string | null {
  return loraMergeBlockReason({ ...s, jobs: [], starting: false })
}
