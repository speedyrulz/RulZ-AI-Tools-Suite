import { describe, expect, it } from 'vitest'
import {
  axisLabel,
  axisPairProblem,
  blockKeysLabel,
  gridPageCount,
  gridPageLabel,
  gridRecordVersion,
  gridRowCount,
  gridRowLabel,
  gridRowOf,
  gridRowParts,
  gridYCount,
  ratioHasEffect,
  recipeForCell,
  recipeForValue,
  type GridAxis,
  type GridRequest
} from '../src/shared/grid'
import { DEFAULT_RECIPE, type MergeRecipe } from '../src/shared/merge'

const lora = (name: string, strength = 1): MergeRecipe['loras'][number] => ({ name, strength, clipStrength: 1 })
const recipe: MergeRecipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', ratio: 0.5, loras: [lora('one.safetensors'), lora('sub/two.safetensors')] }
const ratio = (values = [0.2, 0.8]): GridAxis => ({ kind: 'ratio', loraIndex: null, values })
const lora1 = (values = [0.5, 1, 1.5]): GridAxis => ({ kind: 'loraStrength', loraIndex: 1, values })
const blocks = (blockKeys: string[], values = [0, 1]): GridAxis => ({ kind: 'blockRatio', loraIndex: null, values, blockKeys })
const request = (over: Partial<GridRequest> = {}): GridRequest => ({ recipe, axis: ratio(), prompts: ['sunset', 'forest'], seed: 7, templatePath: 't.json', ...over })

describe('rows and pages', () => {
  it('means what it did before without a second setting', () => {
    const r = request({ prompts: ['a', 'b', 'c'] })
    expect([gridPageCount(r), gridYCount(r), gridRowCount(r)]).toEqual([3, 1, 3])
    expect(gridRowParts(r, 2)).toEqual({ page: 2, yi: 0 })
    expect(gridRowOf(r, 2, 0)).toBe(2)
    expect(gridRowLabel(r, 1)).toBe('b')
  })
  it('counts pages x Y values with a second setting, for prompts and for seeds', () => {
    const p = request({ axisY: lora1() })
    expect([gridPageCount(p), gridYCount(p), gridRowCount(p)]).toEqual([2, 3, 6])
    const s = request({ axisY: lora1(), rowKind: 'seeds', prompts: ['x'], seeds: [1, 2, 3, 4] })
    expect([gridPageCount(s), gridYCount(s), gridRowCount(s)]).toEqual([4, 3, 12])
  })
  it('gridRowParts and gridRowOf are inverse for every row', () => {
    for (const r of [request(), request({ axisY: lora1() }), request({ axisY: lora1(), rowKind: 'seeds', prompts: ['x'], seeds: [1, 2, 3] })]) {
      for (let row = 0; row < gridRowCount(r); row++) {
        const { page, yi } = gridRowParts(r, row)
        expect(gridRowOf(r, page, yi)).toBe(row)
        expect(page).toBeLessThan(gridPageCount(r))
        expect(yi).toBeLessThan(gridYCount(r))
      }
    }
    // Rows go page by page: page 1 starts after all of page 0's Y rows.
    expect(gridRowParts(request({ axisY: lora1() }), 4)).toEqual({ page: 1, yi: 1 })
  })
})

describe('labels', () => {
  it('labels a page by its prompt or seed', () => {
    expect(gridPageLabel(request({ axisY: lora1() }), 1)).toBe('forest')
    expect(gridPageLabel(request({ rowKind: 'seeds', prompts: ['x'], seeds: [11, 22] }), 1)).toBe('Seed 22')
  })
  it('labels a row by its Y value, then the page when there is more than one', () => {
    const one = request({ axisY: lora1(), prompts: ['sunset'] })
    expect(gridRowLabel(one, 1)).toBe('two strength 1')
    const two = request({ axisY: lora1() })
    expect(gridRowLabel(two, 0)).toBe('two strength 0.5, sunset')
    expect(gridRowLabel(two, 5)).toBe('two strength 1.5, forest')
    const seeds = request({ axisY: ratio([0.1, 0.9]), rowKind: 'seeds', prompts: ['x'], seeds: [3, 4] })
    expect(gridRowLabel(seeds, 3)).toBe('Ratio 0.9, Seed 4')
  })
  it('labels a block ratio axis', () => {
    expect(axisLabel(blocks(['double_blocks.3.']), recipe, 0.25)).toBe('double_blocks.3 ratio 0.25')
  })
  it('names a set of blocks', () => {
    expect(blockKeysLabel([])).toBe('no block')
    expect(blockKeysLabel(['input'])).toBe('input')
    expect(blockKeysLabel(['double_blocks.3.'])).toBe('double_blocks.3')
    expect(blockKeysLabel(['double_blocks.3'])).toBe('double_blocks.3')
    expect(blockKeysLabel(['double_blocks.0.', 'double_blocks.1.', 'double_blocks.2.'])).toBe('double_blocks 0-2')
    expect(blockKeysLabel(['double_blocks.2', 'double_blocks.0', 'double_blocks.1'])).toBe('double_blocks 0-2')
    expect(blockKeysLabel(['double_blocks.0.', 'double_blocks.2.', 'double_blocks.5.'])).toBe('double_blocks (3)')
    expect(blockKeysLabel(['double_blocks.0.', 'single_blocks.1.'])).toBe('2 blocks')
    expect(blockKeysLabel(['input', 'middle', 'out'])).toBe('3 blocks')
    expect(blockKeysLabel(['block1', 'block2'])).toBe('block 1-2')
  })
})

describe('axisPairProblem', () => {
  it('allows different settings', () => {
    expect(axisPairProblem(ratio(), lora1())).toBeNull()
    expect(axisPairProblem(lora1(), ratio())).toBeNull()
    expect(axisPairProblem(blocks(['a']), ratio())).toBeNull()
    expect(axisPairProblem({ kind: 'multiplier', loraIndex: null, values: [0, 1] }, blocks(['a']))).toBeNull()
  })
  it('refuses the same setting twice', () => {
    expect(axisPairProblem(ratio(), ratio())).toMatch(/two different settings/)
    expect(axisPairProblem({ kind: 'multiplier', loraIndex: null, values: [0, 1] }, { kind: 'multiplier', loraIndex: null, values: [1, 2] })).toMatch(/two different settings/)
  })
  it('lets two LoRAs through only when they differ', () => {
    expect(axisPairProblem({ ...lora1(), loraIndex: 0 }, lora1())).toBeNull()
    expect(axisPairProblem(lora1(), lora1())).toMatch(/two different LoRAs/)
  })
  it('lets two block groups through only when they share no block', () => {
    expect(axisPairProblem(blocks(['a', 'b']), blocks(['c']))).toBeNull()
    expect(axisPairProblem(blocks(['a', 'b']), blocks(['b', 'c']))).toMatch(/share a block/)
  })
  it('never pairs a model file sweep', () => {
    const m: GridAxis = { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a', 'b'] }
    expect(axisPairProblem(m, ratio())).toMatch(/Model file sweep/)
    expect(axisPairProblem(ratio(), m)).toMatch(/Model file sweep/)
  })
})

describe('ratioHasEffect', () => {
  const inputs = ['input', 'middle', 'out']
  const withBlocks = (b: Record<string, number>): MergeRecipe => ({ ...recipe, mode: 'blocks', blockNode: 'N', blocks: b })
  it('is true outside blocks mode and when the inputs are not known', () => {
    expect(ratioHasEffect(recipe, [], inputs)).toBe(true)
    expect(ratioHasEffect(withBlocks({ input: 0, middle: 0, out: 0 }), [ratio()], [])).toBe(true)
  })
  it('is false when every input has a value on the Merge page', () => {
    expect(ratioHasEffect(withBlocks({ input: 0, middle: 0, out: 0 }), [ratio()], inputs)).toBe(false)
    expect(ratioHasEffect(withBlocks({ input: 0, middle: 0 }), [ratio()], inputs)).toBe(true)
  })
  it('counts the blocks a block ratio axis sets, on either axis', () => {
    const r = withBlocks({ input: 0 })
    expect(ratioHasEffect(r, [ratio(), blocks(['middle'])], inputs)).toBe(true)
    expect(ratioHasEffect(r, [ratio(), blocks(['middle', 'out'])], inputs)).toBe(false)
    expect(ratioHasEffect(r, [blocks(['middle']), blocks(['out'])], inputs)).toBe(false)
  })
  it('is true for a checkpoint whose text encoder is merged: the ratio mixes it (CLIPMergeSimple)', () => {
    const all = { input: 0, middle: 0, out: 0 }
    const ckpt = (over: Partial<MergeRecipe> = {}): MergeRecipe => ({ ...withBlocks(all), kind: 'checkpoint', ...over })
    expect(ratioHasEffect(ckpt(), [ratio()], inputs)).toBe(true)
    // Not when the text encoder comes from A or B, or for diffusion models (no text encoder in the file).
    expect(ratioHasEffect(ckpt({ clip: 'a' }), [ratio()], inputs)).toBe(false)
    expect(ratioHasEffect(ckpt({ clip: 'b' }), [ratio()], inputs)).toBe(false)
    expect(ratioHasEffect(ckpt({ kind: 'diffusion' }), [ratio()], inputs)).toBe(false)
  })
})

describe('recipeForCell', () => {
  const r2 = request({ axisY: lora1() })
  it('equals recipeForValue without a second setting', () => {
    const r = request()
    expect(recipeForCell(r, { col: 1, row: 1 })).toEqual(recipeForValue(recipe, r.axis, 0.8))
  })
  it('applies the column value and the row\'s Y value', () => {
    const c = recipeForCell(r2, { col: 1, row: 4 }) // page 1, yi 1
    expect(c.ratio).toBe(0.8)
    expect(c.loras.map((l) => l.strength)).toEqual([1, 1])
    const d = recipeForCell(r2, { col: 0, row: 5 }) // yi 2
    expect(d.ratio).toBe(0.2)
    expect(d.loras[1].strength).toBe(1.5)
    expect(recipeForCell(r2, { col: 0, row: 0 }).loras[1].strength).toBe(0.5)
  })
  it('gives the same recipe with the settings in either order, and does not change the request', () => {
    const swapped = request({ axis: lora1(), axisY: ratio() })
    const a = recipeForCell(r2, { col: 1, row: 2 }) // ratio 0.8, strength 1.5
    const b = recipeForCell(swapped, { col: 2, row: 1 }) // strength 1.5, ratio 0.8
    expect(a).toEqual(b)
    expect(recipe.ratio).toBe(0.5)
    expect(recipe.loras[1].strength).toBe(1)
  })
  it('writes the swept blocks over the Merge page values and keeps the other blocks', () => {
    const base: MergeRecipe = { ...recipe, mode: 'blocks', blockNode: 'N', blocks: { input: 0.1, out: 0.3 } }
    const r = request({ recipe: base, axis: blocks(['input', 'middle'], [0, 1]), axisY: ratio([0.25, 0.75]), prompts: ['x'] })
    expect(recipeForCell(r, { col: 1, row: 1 })).toMatchObject({ ratio: 0.75, blocks: { input: 1, middle: 1, out: 0.3 } })
    expect(base.blocks).toEqual({ input: 0.1, out: 0.3 })
  })
})

describe('gridRecordVersion', () => {
  it('is 2 only for a second setting or a block ratio', () => {
    expect(gridRecordVersion(request())).toBeUndefined()
    expect(gridRecordVersion(request({ axis: lora1() }))).toBeUndefined()
    expect(gridRecordVersion(request({ axisY: lora1() }))).toBe(2)
    expect(gridRecordVersion(request({ axis: blocks(['a']) }))).toBe(2)
  })
})
