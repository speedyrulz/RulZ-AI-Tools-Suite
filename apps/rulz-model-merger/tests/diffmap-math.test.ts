import { describe, expect, it } from 'vitest'
import type { DiffLayer } from '../src/shared/diffmap'
import { DEFAULT_RECIPE, type MergeCheck, type ModelFileInfo } from '../src/shared/merge'
import {
  chosenNode,
  currentTicks,
  mapTicks,
  cosine,
  defaultTicks,
  diffStartReason,
  formatChange,
  formatCosine,
  groupLayers,
  inputOf,
  inputsOfBlocks,
  netChange,
  nodeInputsFor,
  overview,
  planRatios,
  prefixBlock,
  rawChange,
  ratioPreview,
  shareOfA,
  sortBlocks,
  stateOf,
  summaryText,
  sumsOf,
  UNCOVERED
} from '../src/renderer/src/lib/diffmap'

const L = (n: string, d2: number, a2 = 100, f2: number | null = 0, over: Partial<DiffLayer> = {}): DiffLayer => ({ n, s: [4, 4], d2, a2, b2: a2, ab: a2 - d2 / 2, f2, ...over })

describe('the math is made from sums', () => {
  it('relative change is sqrt(sum d2 / sum a2), never an average of ratios', () => {
    const big = L('x.0.a', 4, 100) // 20 %
    const small = L('x.0.b', 1, 10000) // 1 %
    const s = sumsOf([big, small])
    expect(rawChange(s)).toBeCloseTo(Math.sqrt(5 / 10100), 12)
    expect(rawChange(s)).not.toBeCloseTo((0.2 + 0.01) / 2, 3)
  })

  it('cosine is sum ab / sqrt(sum a2 * sum b2)', () => {
    const s = sumsOf([L('a', 2, 10, 0, { b2: 12, ab: 9 }), L('b', 1, 20, 0, { b2: 8, ab: 11 })])
    expect(cosine(s)).toBeCloseTo(20 / Math.sqrt(30 * 20), 12)
  })

  it('A all zero gives new or a dash, never Infinity or NaN', () => {
    const s = sumsOf([L('z', 5, 0, 0, { b2: 5, ab: 0 })])
    expect(rawChange(s)).toBeNull()
    expect(netChange(s)).toBeNull()
    expect(stateOf(s)).toBe('new')
    expect(formatChange(null)).toBe('new')
    expect(cosine(sumsOf([L('z', 0, 0, 0, { b2: 0, ab: 0 })]))).toBeNull()
    expect(formatCosine(null, true)).toBe('–')
    for (const t of [formatChange(rawChange(s)), formatChange(0), formatChange(1e-9), formatCosine(cosine(s), true)]) expect(t).not.toMatch(/Infinity|NaN/)
  })

  it('a tiny change is never 0.0 %', () => {
    expect(formatChange(2e-5)).toBe('< 0.01 %')
    expect(formatChange(1e-4)).toBe('0.01 %')
    expect(formatChange(0.00042)).toBe('0.04 %')
    expect(formatChange(0.0113)).toBe('1.13 %')
    // two decimals below 10 %, so that blocks of 1.43 % and 1.49 % can be told apart; one above
    expect(formatChange(0.0147)).toBe('1.47 %')
    expect(formatChange(0.0143)).not.toBe(formatChange(0.0149))
    expect(formatChange(0.0999)).toBe('9.99 %')
    expect(formatChange(0.09999)).toBe('10.0 %')
    expect(formatChange(0.143)).toBe('14.3 %')
    expect(formatChange(0)).toBe('0 %')
  })

  it('a changed pair never reads cosine 1', () => {
    expect(formatCosine(0.9999999, true)).toBe('> 0.9999')
    expect(formatCosine(0.99987, true)).toBe('0.9999')
    expect(formatCosine(0.9812345, true)).toBe('0.9812')
    expect(formatCosine(1, false)).toBe('1.0000')
  })

  it('the change has the expected rounding taken off; an unknown f2 counts as 0', () => {
    const known = sumsOf([L('a', 10, 1000, 6)])
    expect(netChange(known)).toBeCloseTo(Math.sqrt(4 / 1000), 12)
    expect(rawChange(known)).toBeCloseTo(Math.sqrt(10 / 1000), 12)
    const unknown = sumsOf([L('a', 10, 1000, null)])
    expect(netChange(unknown)).toBeCloseTo(Math.sqrt(10 / 1000), 12)
    expect(netChange(sumsOf([L('a', 5, 1000, 9)]))).toBe(0)
  })
})

describe('states', () => {
  it('names each one, and only the last two count as changed', () => {
    expect(stateOf(sumsOf([L('a', 0)]))).toBe('identical')
    expect(stateOf(sumsOf([L('a', 1e-6, 1000)]))).toBe('practically') // 3e-5 of A
    expect(stateOf(sumsOf([L('a', 10, 1000, 10)]))).toBe('rounding')
    expect(stateOf(sumsOf([L('a', 12, 1000, 10)]))).toBe('rounding') // up to 1.2 times
    expect(stateOf(sumsOf([L('a', 12.5, 1000, 10)]))).toBe('changed')
    expect(stateOf(sumsOf([L('a', 10, 1000, null)]))).toBe('changed')
    expect(stateOf(sumsOf([L('a', 10, 1000, 0)]))).toBe('changed')
    // one part without a known step: the block is not "within rounding"
    expect(stateOf(sumsOf([L('a', 10, 1000, 10), L('b', 0, 1000, null)]))).toBe('changed')
  })
})

describe('blocks', () => {
  it('names a block by the prefix up to the first number, else the first part', () => {
    expect(prefixBlock('transformer_blocks.3.attn.to_q.weight')).toBe('transformer_blocks.3.')
    expect(prefixBlock('double_blocks.12.img_attn.qkv.weight')).toBe('double_blocks.12.')
    expect(prefixBlock('img_in.weight')).toBe('img_in.')
    expect(prefixBlock('scale_shift_table')).toBe('scale_shift_table')
    expect(prefixBlock('a.b2.c')).toBe('a.')
  })

  it('maps a layer to the longest input that is a prefix (blocks.1 against blocks.10)', () => {
    const inputs = ['blocks.1', 'blocks.10', 'blocks.', 'img_in.']
    expect(inputOf(inputs, 'blocks.10.attn.weight')).toBe('blocks.10')
    expect(inputOf(inputs, 'blocks.1.attn.weight')).toBe('blocks.1')
    expect(inputOf(inputs, 'blocks.11.attn.weight')).toBe('blocks.1')
    expect(inputOf(inputs, 'blocks.2.attn.weight')).toBe('blocks.')
    expect(inputOf(inputs, 'final.weight')).toBeNull()
    expect(inputOf(['blocks.1.', 'blocks.10.'], 'blocks.10.x')).toBe('blocks.10.')
  })

  it('groups in the order of the model, with the uncovered layers last and named', () => {
    const layers = [L('img_in.weight', 1), L('blocks.0.a', 1), L('norm_out.weight', 1), L('blocks.1.a', 0), L('blocks.0.b', 1)]
    const free = groupLayers(layers, null)
    expect(free.map((b) => b.name)).toEqual(['img_in.', 'blocks.0.', 'norm_out.', 'blocks.1.'])
    expect(free[1].layers).toHaveLength(2)
    const bound = groupLayers(layers, ['blocks.0.', 'blocks.1.', 'img_in.'])
    expect(bound.map((b) => b.name)).toEqual(['img_in.', 'blocks.0.', 'blocks.1.', UNCOVERED])
    expect(bound[3].covered).toBe(false)
    expect(bound[3].layers.map((l) => l.n)).toEqual(['norm_out.weight'])
  })

  it('sorts the changed blocks first, most changed first; the others keep the model order', () => {
    const blocks = groupLayers([L('b.0.x', 0), L('b.1.x', 4), L('b.2.x', 0), L('b.3.x', 9), L('b.4.x', 1e-7)], null)
    expect(sortBlocks(blocks, 'model').map((b) => b.name)).toEqual(['b.0.', 'b.1.', 'b.2.', 'b.3.', 'b.4.'])
    expect(sortBlocks(blocks, 'most').map((b) => b.name)).toEqual(['b.3.', 'b.1.', 'b.0.', 'b.2.', 'b.4.'])
  })

  it('summarises from the sums of everything', () => {
    const layers = Array.from({ length: 32 }, (_, i) => L(`transformer_blocks.${i}.w`, i < 16 ? 1.21 : 0, 100))
    const o = overview(groupLayers(layers, null))
    expect(o).toMatchObject({ total: 32, differing: 16, allIdentical: false })
    expect(summaryText(o)).toBe('16 of 32 blocks differ. Overall change 7.78 %.')
    expect(summaryText(overview(groupLayers([L('a.0.x', 0), L('a.1.x', 0)], null)))).toBe('The two models are identical.')
    // one-sided weights or differing tables: only the weights both models have are identical
    const same = groupLayers([L('a.0.x', 0), L('a.1.x', 0)], null)
    expect(summaryText(overview(same, { unmatched: 0, tables: 0 }))).toBe('The two models are identical.')
    expect(summaryText(overview(same, { unmatched: 3 }))).toBe('All weights both models have are identical.')
    expect(summaryText(overview(same, { tables: 1 }))).toBe('All weights both models have are identical.')
    expect(summaryText(overview(groupLayers([L('a.0.x', 0), L('a.1.x', 1e-9)], null)))).toBe('No block differs beyond rounding. Overall change < 0.01 %.')
    expect(summaryText(overview([]))).toMatch(/no weights in common/)
  })
})

describe('per-block ratios', () => {
  const layers = [L('blocks.0.x', 4, 100), L('blocks.1.x', 1, 100), L('blocks.2.x', 0, 100), L('blocks.3.x', 0.25, 100), L('final.x', 9, 100)]
  const inputs = ['blocks.0.', 'blocks.1.', 'blocks.2.', 'blocks.3.']

  it('share of A = 1 - slider * change / largest change, rounded to 0.01, unchanged blocks 1', () => {
    const blocks = groupLayers(layers.slice(0, 4), inputs)
    const largest = 0.2
    expect(shareOfA(blocks[0], largest, 1)).toBe(0)
    expect(shareOfA(blocks[1], largest, 1)).toBe(0.5)
    expect(shareOfA(blocks[2], largest, 1)).toBe(1)
    expect(shareOfA(blocks[3], largest, 1)).toBe(0.75)
    expect(shareOfA(blocks[0], largest, 0.5)).toBe(0.5)
    expect(shareOfA(blocks[1], largest, 0.3)).toBe(0.85)
    expect(shareOfA(blocks[0], largest, 0)).toBe(1)
    const odd = groupLayers([L('b.0.x', 1, 3), L('b.1.x', 0.77, 3)], null)
    expect(shareOfA(odd[1], Math.sqrt(1 / 3), 1)).toBe(Math.round((1 - Math.sqrt(0.77)) * 100) / 100)
  })

  it('plans the values of the node inputs and names the layers no input covers', () => {
    const plan = planRatios(layers, inputs, 1)
    // the uncovered layer (final.x, changed 30 %) is not part of the node's values and does not set the scale
    expect(plan.values).toEqual({ 'blocks.0.': 0, 'blocks.1.': 0.5, 'blocks.2.': 1, 'blocks.3.': 0.75 })
    expect(plan.uncovered).toEqual({ names: ['final.x'], first: 'blocks.0.' })
    expect(planRatios(layers.slice(0, 4), inputs, 1).uncovered.names).toEqual([])
    // an uncovered layer that does not differ is not mentioned
    expect(planRatios([...layers.slice(0, 4), L('final.x', 0)], inputs, 1).uncovered.names).toEqual([])
  })

  it('a block of the node with no layer is left out; a new block counts as the most changed', () => {
    expect(planRatios([L('blocks.0.x', 1, 100)], ['blocks.0.', 'blocks.9.'], 1).values).toEqual({ 'blocks.0.': 0 })
    const withNew = planRatios([L('a.0.x', 1, 100), L('a.1.x', 3, 0, 0, { b2: 3, ab: 0 })], ['a.0.', 'a.1.'], 1)
    expect(withNew.values['a.1.']).toBe(0)
    expect(withNew.values['a.0.']).toBeLessThan(1)
  })

  it('describes what the slider does, and says so when nothing differs', () => {
    expect(ratioPreview(groupLayers(layers.slice(0, 4), inputs), 1)).toMatch(/blocks\.0\.\) gets a share of A of 0\.00, the least changed one 0\.75/)
    expect(ratioPreview(groupLayers([L('a.0.x', 0)], null), 1)).toMatch(/keeps model A/)
  })
})

describe('ticks for a sweep', () => {
  const blocks = (ds: number[]) => groupLayers(ds.map((d, i) => L(`b.${i}.x`, d)), null)

  it('the smallest set of the most changed blocks that holds at least half of the total d2', () => {
    expect(defaultTicks(blocks([1, 6, 1, 2]))).toEqual(['b.1.'])
    expect(defaultTicks(blocks([3, 3, 2, 2]))).toEqual(['b.0.', 'b.1.'])
    expect(defaultTicks(blocks([2, 2, 2, 2]))).toEqual(['b.0.', 'b.1.'])
  })

  it('ranks by net relative change, the order of "Most changed", not by absolute energy', () => {
    // X: 6.3 % of A but the most energy (4); Y: 31.6 % with 1; Z: 17.3 % with 3. Total 8, half 4.
    const bs = groupLayers([L('b.0.x', 4, 1000), L('b.1.x', 1, 10), L('b.2.x', 3, 100)], null)
    expect(sortBlocks(bs, 'most').map((b) => b.name)).toEqual(['b.1.', 'b.2.', 'b.0.'])
    expect(defaultTicks(bs)).toEqual(['b.1.', 'b.2.'])
    // the page's example: 1.49 % blocks are ticked before a 1.43 % block that holds more energy
    const live = groupLayers([L('b.0.x', 2.0449, 100), L('b.1.x', 2.2201, 100), L('b.2.x', 2.2201, 100), L('b.3.x', 2.0449, 100)], null)
    expect(defaultTicks(live)).toEqual(['b.1.', 'b.2.'])
  })

  it('never ticks the layers no input covers', () => {
    const bs = groupLayers([L('b.0.x', 1), L('out.x', 50)], ['b.0.'])
    expect(bs.map((b) => b.covered)).toEqual([true, false])
    expect(defaultTicks(bs)).toEqual(['b.0.'])
  })

  it('ticks follow a regrouping through their layers, and a name that does not exist is not kept', () => {
    const layers = [L('blocks.0.a', 1), L('blocks.0.b', 1), L('blocks.1.a', 1), L('final.x', 1)]
    const inputs = ['blocks.0.', 'blocks.1.']
    // by prefix the user ticked blocks.1. and final.; the node covers only the first
    expect([...currentTicks(layers, ['blocks.1.', 'final.'], null, inputs)]).toEqual(['blocks.1.'])
    // the other way round: ticked under the node's grouping, then the node is gone
    expect([...currentTicks(layers, ['blocks.0.'], inputs, null)]).toEqual(['blocks.0.'])
    // a finer node grouping: one tick becomes the blocks that hold its layers
    expect([...currentTicks(layers, ['blocks.0.'], null, ['blocks.0.a', 'blocks.0.b', 'blocks.1.'])].sort()).toEqual(['blocks.0.a', 'blocks.0.b'])
    // no ticks of the user: the default ones of the current grouping
    expect(currentTicks(layers, null, null, inputs).size).toBeGreaterThan(0)
    expect(currentTicks(layers, [], null, inputs).size).toBe(0)
    // a name that is not a block of the old grouping counts for nothing
    expect(currentTicks(layers, ['gone.'], null, inputs).size).toBe(0)
  })

  it('names the ticked blocks that no node input covers', () => {
    const layers = [L('blocks.0.a', 1), L('final.x', 1)]
    const bs = groupLayers(layers, null)
    expect(mapTicks(bs, new Set(['blocks.0.', 'final.']), ['blocks.0.'])).toEqual({ inputs: ['blocks.0.'], dropped: ['final.'] })
    expect(mapTicks(bs, new Set(['final.']), ['blocks.0.'])).toEqual({ inputs: [], dropped: ['final.'] })
  })

  it('nothing is ticked when nothing differs, and rounding is not change', () => {
    expect(defaultTicks(blocks([0, 0]))).toEqual([])
    expect(defaultTicks(blocks([1e-9, 0]))).toEqual([])
    // the rounding noise is taken off the energy: b.0 is mostly rounding
    const b = groupLayers([L('b.0.x', 100, 100, 99), L('b.1.x', 30, 100, 0)], null)
    expect(defaultTicks(b)).toEqual(['b.1.'])
  })

  it('maps ticked blocks to node inputs, in the node order', () => {
    const seen = groupLayers([L('blocks.0.x', 1), L('blocks.1.x', 1), L('blocks.10.x', 1), L('other.x', 1)], null)
    const inputs = ['blocks.10', 'blocks.1', 'blocks.0']
    expect(inputsOfBlocks(seen, new Set(['blocks.1.', 'blocks.10.']), inputs)).toEqual(['blocks.10', 'blocks.1'])
    expect(inputsOfBlocks(seen, new Set(['other.']), inputs)).toEqual([])
  })
})

describe('the Merge form', () => {
  const info = (readable = true, error: string | null = null): ModelFileInfo => ({ name: 'x', readable, error, sizeBytes: 1, tensorCount: 1, dtypes: {}, quantized: false, quantLabel: null, keyPrefix: '' })
  const node = (name: string, inputs: string[]) => ({ node: name, inputs, match: 1, activeInputs: inputs })
  const check = (over: Partial<MergeCheck> = {}): MergeCheck => ({
    a: info(),
    b: info(),
    c: null,
    compatible: true,
    problems: [],
    warnings: [],
    blockNodes: [node('ModelMergeQwen', ['blocks.0.'])],
    suggestedBlockNode: 'ModelMergeQwen',
    loras: [],
    ramNeededBytes: null,
    ramFreeBytes: null,
    ...over
  })

  it('knows the node inputs only while the form holds these two models in mode Per block', () => {
    const recipe = { ...DEFAULT_RECIPE, mode: 'blocks' as const, a: 'a', b: 'b', blockNode: 'ModelMergeQwen' }
    const d = { kind: 'diffusion' as const, a: 'a', b: 'b' }
    expect(nodeInputsFor({ recipe, check: check() }, d)).toEqual(['blocks.0.'])
    expect(nodeInputsFor({ recipe: { ...recipe, b: 'c' }, check: check() }, d)).toBeNull()
    expect(nodeInputsFor({ recipe: { ...recipe, mode: 'weighted' }, check: check() }, d)).toBeNull()
    expect(nodeInputsFor({ recipe: { ...recipe, kind: 'checkpoint' }, check: check() }, d)).toBeNull()
    expect(nodeInputsFor({ recipe, check: null }, d)).toBeNull()
  })

  it('gives a plain reason when no node fits, a header is unreadable or the check found a problem', () => {
    expect(chosenNode(check(), 'ModelMergeQwen')).toMatchObject({ ok: true })
    expect(chosenNode(check({ blockNodes: [{ ...node('ModelMergeFlux1', ['double_blocks.0.']), match: 0.01 }] }), 'ModelMergeFlux1')).toEqual({
      ok: false,
      reason: 'No block merge node of the connected ComfyUI fits model A.'
    })
    expect(chosenNode(check({ blockNodes: [] }), null)).toEqual({ ok: false, reason: 'The connected ComfyUI has no block merge node.' })
    expect(chosenNode(check(), null)).toMatchObject({ ok: false, reason: expect.stringContaining('No block merge node') })
    expect(chosenNode(check({ b: info(false, 'bad header') }), 'ModelMergeQwen')).toMatchObject({ ok: false, reason: expect.stringContaining('header of model B could not be read (bad header)') })
    expect(chosenNode(check({ a: null }), 'ModelMergeQwen')).toMatchObject({ ok: false })
    expect(chosenNode(check({ problems: ['Shapes differ.'] }), 'ModelMergeQwen')).toMatchObject({ ok: false, reason: expect.stringContaining('Shapes differ.') })
  })
})

describe('the Compare button', () => {
  const base = { recipe: { kind: 'diffusion' as const, a: 'a', b: 'b' }, otherRunning: false, running: false, starting: false, check: { problems: [] as string[] }, checkKey: 'diffusion\u0000a\u0000b', checking: false, checkError: null }
  it('says why it is off, and is on when everything is checked', () => {
    expect(diffStartReason(base)).toBeNull()
    expect(diffStartReason({ ...base, running: true })).toMatch(/comparison is running/)
    expect(diffStartReason({ ...base, otherRunning: true })).toMatch(/extract is running/)
    expect(diffStartReason({ ...base, recipe: { ...base.recipe, b: '' } })).toBe('Choose model B.')
    expect(diffStartReason({ ...base, recipe: { ...base.recipe, b: 'a' } })).toMatch(/same file/)
    expect(diffStartReason({ ...base, checkKey: 'other' })).toMatch(/not been checked/)
    expect(diffStartReason({ ...base, check: { problems: ['x', 'y'] } })).toBe('x (and 1 more in the check)')
  })
})
