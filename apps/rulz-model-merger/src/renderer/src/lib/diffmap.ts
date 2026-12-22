// Pure helpers of "Compare models" (no React, no IPC): the math of the block map, the states, the order, the ratios and
// the ticks. Sums are added up first and the ratios made from the sums; an average of ratios is never used.
import type { DiffLayer, DiffRecipe } from '@shared/diffmap'
import type { BlockNodeOption, MergeCheck, MergeRecipe } from '@shared/merge'

/** Below this relative change (0.01 %) two weights count as practically identical. */
export const PRACTICALLY_IDENTICAL = 1e-4
/** A pair is "within rounding" when its measured change is at most this times the rounding noise expected. */
export const ROUNDING_MARGIN = 1.2

export type DiffState = 'identical' | 'practically' | 'rounding' | 'new' | 'changed'

export const STATE_TEXT: Record<Exclude<DiffState, 'changed'>, string> = {
  identical: 'Identical',
  practically: 'Practically identical',
  rounding: 'Within rounding',
  new: 'New'
}

/** The sums of a layer or a block. f2 is the sum of the known rounding noise; f2Known is false when one part had none. */
export interface Sums {
  d2: number
  a2: number
  b2: number
  ab: number
  f2: number
  f2Known: boolean
}

export const ZERO_SUMS: Sums = { d2: 0, a2: 0, b2: 0, ab: 0, f2: 0, f2Known: true }

export function addLayer(s: Sums, l: Pick<DiffLayer, 'd2' | 'a2' | 'b2' | 'ab' | 'f2'>): Sums {
  return { d2: s.d2 + l.d2, a2: s.a2 + l.a2, b2: s.b2 + l.b2, ab: s.ab + l.ab, f2: s.f2 + (l.f2 ?? 0), f2Known: s.f2Known && l.f2 !== null }
}

export function sumsOf(layers: Array<Pick<DiffLayer, 'd2' | 'a2' | 'b2' | 'ab' | 'f2'>>): Sums {
  return layers.reduce(addLayer, ZERO_SUMS)
}

/** sqrt(d2 / a2): what the change is as a share of A. null when A is all zero and B is not ("new"). 0 when both are. */
export function rawChange(s: Pick<Sums, 'd2' | 'a2'>): number | null {
  if (s.d2 <= 0) return 0
  return s.a2 > 0 ? Math.sqrt(s.d2 / s.a2) : null
}

/** sqrt(max(0, d2 - f2) / a2): the change with the expected rounding noise taken off; an unknown f2 counts as 0. */
export function netChange(s: Sums): number | null {
  const net = Math.max(0, s.d2 - s.f2)
  if (net <= 0) return 0
  return s.a2 > 0 ? Math.sqrt(net / s.a2) : null
}

/** sum(ab) / sqrt(sum(a2) * sum(b2)), in -1..1; null when either side is all zero. */
export function cosine(s: Pick<Sums, 'a2' | 'b2' | 'ab'>): number | null {
  const den = Math.sqrt(s.a2 * s.b2)
  if (!(den > 0)) return null
  return Math.min(1, Math.max(-1, s.ab / den))
}

export function stateOf(s: Sums): DiffState {
  if (s.d2 <= 0) return 'identical'
  const raw = rawChange(s)
  if (raw === null) return 'new'
  if (raw < PRACTICALLY_IDENTICAL) return 'practically'
  if (s.f2Known && s.f2 > 0 && s.d2 <= ROUNDING_MARGIN * s.f2) return 'rounding'
  return 'changed'
}

/** The first three states count as "not changed" in the summary, the ratios and the ticks. */
export const isChanged = (st: DiffState): boolean => st === 'changed' || st === 'new'

/** "14.3 %", "1.47 %", "0.05 %"; a tiny change is never "0.0 %". */
export function formatChange(frac: number | null): string {
  if (frac === null) return 'new'
  const p = frac * 100
  if (frac < PRACTICALLY_IDENTICAL) return p === 0 ? '0 %' : '< 0.01 %'
  // Two decimals below 10 %, so that 1.43 % and 1.49 % can be told apart; one above.
  return `${p >= 9.995 ? p.toFixed(1) : p.toFixed(2)} %`
}

/** "0.9987"; a changed pair that rounds to 1 is "> 0.9999", never 1.000. */
export function formatCosine(c: number | null, changed: boolean): string {
  if (c === null) return '–'
  if (changed && c >= 0.99995) return '> 0.9999'
  return c.toFixed(4)
}

// ---- blocks ----

export interface DiffBlock {
  name: string
  layers: DiffLayer[]
  sums: Sums
  state: DiffState
  /** Net change (rounding taken off); null for "new". */
  change: number | null
  /** Change as measured, with nothing taken off. */
  raw: number | null
  cosine: number | null
  /** False for the layers no input of the block node covers. */
  covered: boolean
}

/** "transformer_blocks.3." for "transformer_blocks.3.attn.to_q.weight"; the first part ("img_in.") when no part is a number. */
export function prefixBlock(name: string): string {
  const parts = name.split('.')
  for (let i = 1; i < parts.length; i++) {
    if (/^\d+$/.test(parts[i])) return `${parts.slice(0, i + 1).join('.')}.`
  }
  return parts.length > 1 ? `${parts[0]}.` : name
}

/** ComfyUI's rule (ModelMergeBlocks.merge): of the inputs that are a prefix of the layer's name, the longest wins. null
 *  when none is. */
export function inputOf(inputs: readonly string[], name: string): string | null {
  let best: string | null = null
  for (const i of inputs) if (name.startsWith(i) && (best === null || i.length > best.length)) best = i
  return best
}

/** Name of the group of layers no input covers. */
export const UNCOVERED = 'Layers outside the block inputs'

function makeBlock(name: string, layers: DiffLayer[], covered: boolean): DiffBlock {
  const sums = sumsOf(layers)
  const state = stateOf(sums)
  return { name, layers, sums, state, change: netChange(sums), raw: rawChange(sums), cosine: cosine(sums), covered }
}

/** The layers in blocks, in the order the model has them. With the inputs of a block merge node the blocks are those
 *  inputs (layers by the longest prefix); without, the prefix up to the first number. */
export function groupLayers(layers: DiffLayer[], inputs: readonly string[] | null): DiffBlock[] {
  const groups = new Map<string, DiffLayer[]>()
  const outside: DiffLayer[] = []
  for (const l of layers) {
    const key = inputs ? inputOf(inputs, l.n) : prefixBlock(l.n)
    if (key === null) outside.push(l)
    else {
      const g = groups.get(key)
      if (g) g.push(l)
      else groups.set(key, [l])
    }
  }
  const blocks = [...groups].map(([name, ls]) => makeBlock(name, ls, true))
  if (outside.length > 0) blocks.push(makeBlock(UNCOVERED, outside, false))
  return blocks
}

export type BlockSort = 'model' | 'most'

/** Most changed first by the net change; blocks that are not changed keep the model's order after them. */
export function sortBlocks(blocks: DiffBlock[], sort: BlockSort): DiffBlock[] {
  if (sort === 'model') return blocks
  const rank = (b: DiffBlock): number => (!isChanged(b.state) ? -1 : b.change === null ? Infinity : b.change)
  return blocks.map((b, i) => ({ b, i })).sort((x, y) => rank(y.b) - rank(x.b) || x.i - y.i).map((x) => x.b)
}

export interface Overview {
  total: number
  differing: number
  /** Net change of everything, from the summed sums. */
  overall: number | null
  allIdentical: boolean
  /** Weights only one model has, and fixed tables that differ: not part of any block. */
  oneSided: number
  tables: number
}

export function overview(blocks: DiffBlock[], extra: { unmatched?: number; tables?: number } = {}): Overview {
  const all = sumsOf(blocks.flatMap((b) => b.layers))
  return {
    total: blocks.length,
    differing: blocks.filter((b) => isChanged(b.state)).length,
    overall: netChange(all),
    allIdentical: blocks.every((b) => b.state === 'identical'),
    oneSided: extra.unmatched ?? 0,
    tables: extra.tables ?? 0
  }
}

/** "16 of 32 blocks differ. Overall change 1.1 %." */
export function summaryText(o: Overview): string {
  if (o.total === 0) return 'The two models have no weights in common.'
  // The models are identical only when nothing is one-sided and no fixed table differs either.
  if (o.allIdentical) return o.oneSided === 0 && o.tables === 0 ? 'The two models are identical.' : 'All weights both models have are identical.'
  const blocks = o.total === 1 ? 'block' : 'blocks'
  if (o.differing === 0) return `No block differs beyond rounding. Overall change ${formatChange(o.overall)}.`
  return `${o.differing} of ${o.total} ${blocks} differ. Overall change ${formatChange(o.overall)}.`
}

/** The largest net change of the blocks that count as changed; 0 when none does. */
export function largestChange(blocks: DiffBlock[]): number {
  let max = 0
  for (const b of blocks) if (isChanged(b.state) && b.change !== null && b.change > max) max = b.change
  return max
}

// ---- per-block ratios ----

export const round2 = (v: number): number => Math.round(v * 100) / 100

/** Share of A of one block: 1 - strength * change / largest change, in steps of 0.01. A block that is not changed keeps A
 *  (1). A "new" block (A is zero there) counts as the most changed. */
export function shareOfA(b: DiffBlock, largest: number, strength: number): number {
  if (!isChanged(b.state)) return 1
  const rel = b.change === null || !(largest > 0) ? 1 : Math.min(1, b.change / largest)
  return Math.min(1, Math.max(0, round2(1 - strength * rel)))
}

export interface RatioPlan {
  /** Share of A by block name (a block merge node input). */
  values: Record<string, number>
  /** Changed layers no input of the node covers, which follow the node's first input. */
  uncovered: { names: string[]; first: string | null }
}

/** The values for a block merge node's inputs. Inputs that no layer matches are left out. */
export function planRatios(layers: DiffLayer[], inputs: readonly string[], strength: number): RatioPlan {
  const blocks = groupLayers(layers, inputs)
  // The scale is the most changed block that gets a value; the layers no input covers do not.
  const largest = largestChange(blocks.filter((b) => b.covered))
  const values: Record<string, number> = {}
  let outside: DiffBlock | null = null
  for (const b of blocks) {
    if (b.covered) values[b.name] = shareOfA(b, largest, strength)
    else outside = b
  }
  const out = outside as DiffBlock | null
  const names = out && isChanged(out.state) ? out.layers.map((l) => l.n) : []
  return { values, uncovered: { names, first: inputs[0] ?? null } }
}

/** What the slider does, in words, for the live preview. Like planRatios, it leaves out the layers no input covers. */
export function ratioPreview(blocks: DiffBlock[], strength: number): string {
  const own = blocks.filter((b) => b.covered)
  const largest = largestChange(own)
  const changed = own.filter((b) => isChanged(b.state))
  if (changed.length === 0) {
    const outside = blocks.some((b) => isChanged(b.state)) ? ' the node has an input for' : ''
    return `No block${outside} differs, so every block keeps model A (share of A 1).`
  }
  const shares = changed.map((b) => shareOfA(b, largest, strength))
  const least = Math.min(...shares)
  const most = Math.max(...shares)
  const top = changed.reduce((p, b) => ((b.change ?? Infinity) > (p.change ?? Infinity) ? b : p))
  return `The most changed block (${top.name}) gets a share of A of ${least.toFixed(2)}, the least changed one ${most.toFixed(2)}. Blocks that do not differ keep A (1.00).`
}

// ---- ticks for a sweep ----

/** The most changed blocks, in the order of the table ("Most changed": by net relative change, the same order as
 *  sortBlocks), taken from the top until together they hold at least half of the total net energy (d2 minus rounding
 *  noise). Layers no node input covers cannot be swept and are never ticked. Nothing when no block is changed. */
export function defaultTicks(blocks: DiffBlock[]): string[] {
  const energy = (b: DiffBlock): number => (b.covered && isChanged(b.state) ? Math.max(0, b.sums.d2 - b.sums.f2) : 0)
  const ranked = sortBlocks(blocks.filter((b) => b.covered), 'most')
    .map((b) => ({ b, e: energy(b) }))
    .filter((x) => x.e > 0)
  const total = ranked.reduce((n, x) => n + x.e, 0)
  if (!(total > 0)) return []
  const picked: string[] = []
  let held = 0
  for (const x of ranked) {
    picked.push(x.b.name)
    held += x.e
    if (held >= total / 2) break
  }
  return picked
}

/** The node inputs that cover the layers of the ticked blocks, in the node's order, and the ticked blocks none of whose
 *  layers any input covers (they cannot be swept, and are named to the user). */
export function mapTicks(blocks: DiffBlock[], ticked: ReadonlySet<string>, inputs: readonly string[]): { inputs: string[]; dropped: string[] } {
  const hit = new Set<string>()
  const dropped: string[] = []
  for (const b of blocks) {
    if (!ticked.has(b.name)) continue
    let any = false
    for (const l of b.layers) {
      const i = inputOf(inputs, l.n)
      if (i !== null) {
        hit.add(i)
        any = true
      }
    }
    if (!any) dropped.push(b.name)
  }
  return { inputs: inputs.filter((i) => hit.has(i)), dropped }
}

export const inputsOfBlocks = (blocks: DiffBlock[], ticked: ReadonlySet<string>, inputs: readonly string[]): string[] => mapTicks(blocks, ticked, inputs).inputs

/** The ticks as they are on screen for the grouping `inputs`: the default ones while the user has not ticked anything;
 *  the user's own ones, made under the grouping `tickInputs`, followed to the blocks of the current grouping through
 *  their layers (a name that no longer exists is never counted or kept). Uncovered layers are never ticked. */
export function currentTicks(layers: DiffLayer[], ticked: readonly string[] | null, tickInputs: readonly string[] | null, inputs: readonly string[] | null): Set<string> {
  const blocks = groupLayers(layers, inputs)
  if (ticked === null) return new Set(defaultTicks(blocks))
  const old = groupLayers(layers, tickInputs)
  const tickedLayers = new Set<string>()
  const was = new Set(ticked)
  for (const b of old) if (was.has(b.name)) for (const l of b.layers) tickedLayers.add(l.n)
  const out = new Set<string>()
  for (const b of blocks) if (b.covered && b.layers.some((l) => tickedLayers.has(l.n))) out.add(b.name)
  return out
}

// ---- the Merge form ----

/** The block node whose inputs name the blocks: only when the Merge form already holds these two models in mode Per block
 *  and its check chose a node. */
export function nodeInputsFor(merge: { recipe: MergeRecipe; check: MergeCheck | null }, recipe: DiffRecipe): string[] | null {
  const r = merge.recipe
  if (r.mode !== 'blocks' || !r.blockNode || r.kind !== recipe.kind || r.a !== recipe.a || r.b !== recipe.b) return null
  return merge.check?.blockNodes.find((n) => n.node === r.blockNode)?.inputs ?? null
}

/** A node that covers less of model A than this belongs to another model type: its inputs do not name A's blocks. */
export const NODE_MIN_MATCH = 0.5

export type Prepared = { ok: true; check: MergeCheck; node: BlockNodeOption } | { ok: false; reason: string }

/** The block node the merge check chose, or a plain reason why the form cannot be filled. */
export function chosenNode(check: MergeCheck, blockNode: string | null): Prepared {
  if (check.problems.length > 0) return { ok: false, reason: `The Merge check found a problem: ${check.problems[0]}` }
  for (const [label, info] of [
    ['A', check.a],
    ['B', check.b]
  ] as const) {
    if (!info || !info.readable) return { ok: false, reason: `The file header of model ${label} could not be read${info?.error ? ` (${info.error})` : ''}.` }
  }
  const node = blockNode ? check.blockNodes.find((n) => n.node === blockNode) : undefined
  if (!node || (node.match !== null && node.match < NODE_MIN_MATCH)) {
    return { ok: false, reason: check.blockNodes.length === 0 ? 'The connected ComfyUI has no block merge node.' : 'No block merge node of the connected ComfyUI fits model A.' }
  }
  return { ok: true, check, node }
}

export interface StartState {
  recipe: DiffRecipe
  /** Another heavy job (an extract, or a combine) is running. */
  otherRunning: boolean
  /** Which one it is, for the sentence; an extract when not given. */
  otherKind?: 'extract' | 'combine'
  running: boolean
  starting: boolean
  check: { problems: string[] } | null
  checkKey: string | null
  checking: boolean
  checkError: string | null
}

export const diffKey = (r: DiffRecipe): string => [r.kind, r.a, r.b].join('\u0000')

/** Why the Compare button is off, most useful reason first; null when it can be pressed. */
export function diffStartReason(s: StartState): string | null {
  const r = s.recipe
  if (s.running) return 'A comparison is running. Wait for it or cancel it.'
  if (s.otherRunning) return `${s.otherKind === 'combine' ? 'A combine' : 'An extract'} is running. Wait for it or cancel it.`
  if (s.starting) return 'Starting.'
  if (!r.a) return 'Choose model A.'
  if (!r.b) return 'Choose model B.'
  if (r.a === r.b) return 'A and B are the same file. Choose two different models.'
  if (s.checking) return 'The files are still being checked.'
  if (s.checkError) return `The files could not be checked: ${s.checkError}. Try again.`
  if (!s.check || s.checkKey !== diffKey(r)) return 'The files have not been checked yet.'
  if (s.check.problems.length > 0) {
    const more = s.check.problems.length - 1
    return `${s.check.problems[0]}${more > 0 ? ` (and ${more} more in the check)` : ''}`
  }
  return null
}

export function diffRecipeSummary(r: DiffRecipe): string {
  const stem = (n: string): string => n.replace(/\.safetensors$/i, '')
  return `${stem(r.b)} against ${stem(r.a)}${r.kind === 'checkpoint' ? ', image network of the checkpoints' : ''}`
}
