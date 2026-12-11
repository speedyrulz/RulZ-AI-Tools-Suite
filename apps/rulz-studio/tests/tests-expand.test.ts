import { describe, expect, it } from 'vitest'
import { MAX_SEED, TEST_MAX_CELLS, type TestAxis, type TestSpec } from '@shared/types'
import { expandTest, formatStrength, shortPrompt, validateSpec } from '../src/main/tests/expand'
import { checkpointStep, groupCheckpoints, stepLabel } from '../src/main/tests/groups'
import { makeRecipe, makeSettings } from './helpers/fakeRecipes'

const recipe = makeRecipe()

function spec(over: Partial<TestSpec> = {}): TestSpec {
  return {
    name: 'my test',
    base: makeSettings({
      values: { prompt: 'a cat on a roof', seed: 100, steps: 8, guidance: 3.5 },
      loras: [
        { file: 'krea2/a_001000.safetensors', strength: 1, triggers: ['catword'] },
        { file: 'krea2/b.safetensors', strength: 0.5, triggers: [] }
      ]
    }),
    x: { kind: 'loraStrength', loraIndex: 0, values: [0, 0.25, 0.75, 1] },
    seeds: [100],
    gpu: 'both',
    ...over
  }
}

describe('labels', () => {
  it('formats strengths with a trimmed fraction and one decimal at least', () => {
    expect(formatStrength(1)).toBe('1.0')
    expect(formatStrength(0)).toBe('0.0')
    expect(formatStrength(0.25)).toBe('0.25')
    expect(formatStrength(0.75)).toBe('0.75')
    expect(formatStrength(-1.5)).toBe('-1.5')
    expect(formatStrength(0.1 + 0.2)).toBe('0.3')
  })

  it('shortens prompts to 40 characters with an ellipsis', () => {
    expect(shortPrompt('short one')).toBe('short one')
    const long = 'x'.repeat(60)
    const s = shortPrompt(long)
    expect(s.length).toBe(40)
    expect(s.endsWith('…')).toBe(true)
    expect(shortPrompt('  a \n  b  ')).toBe('a b')
  })
})

describe('checkpoint groups', () => {
  it('reads the step number of a file name', () => {
    expect(checkpointStep('krea2/run-a_001384.safetensors')).toEqual({ stem: 'krea2/run-a', step: 1384 })
    expect(checkpointStep('run-step500.safetensors')).toEqual({ stem: 'run', step: 500 })
    expect(checkpointStep('run_s1200.safetensors')).toEqual({ stem: 'run', step: 1200 })
    expect(checkpointStep('RUN_000100.SAFETENSORS')).toEqual({ stem: 'RUN', step: 100 })
    expect(checkpointStep('plain.safetensors')).toBeUndefined()
    expect(checkpointStep('run_12.safetensors')).toBeUndefined() // fewer than three digits
    expect(stepLabel('a/b_001730.safetensors')).toBe('step 1730')
    expect(stepLabel('a/b.safetensors')).toBeUndefined()
  })

  it('keeps groups of two or more, ascending by step, sorted by stem, folder included', () => {
    const groups = groupCheckpoints([
      'z/run_000300.safetensors',
      'a/run_000100.safetensors',
      'z/run_000100.safetensors',
      'a/run_000050.safetensors',
      'solo_000100.safetensors',
      'other.safetensors',
      'z/run_000200.safetensors'
    ])
    expect(groups.map((g) => g.stem)).toEqual(['a/run', 'z/run'])
    expect(groups[0].files).toEqual([
      { file: 'a/run_000050.safetensors', step: 50 },
      { file: 'a/run_000100.safetensors', step: 100 }
    ])
    expect(groups[1].files.map((f) => f.step)).toEqual([100, 200, 300])
    expect(groupCheckpoints([])).toEqual([])
  })
})

describe('expandTest', () => {
  it('makes one column per x value and one row without y, and does not touch the base', () => {
    const s = spec()
    const before = JSON.stringify(s)
    const e = expandTest(s, recipe)
    expect(e.cols).toEqual(['0.0', '0.25', '0.75', '1.0'])
    expect(e.rows).toEqual([''])
    expect(e.cells.map((c) => c.settings.loras[0].strength)).toEqual([0, 0.25, 0.75, 1])
    expect(e.cells.every((c) => c.row === 0)).toBe(true)
    expect(e.cells.map((c) => c.col)).toEqual([0, 1, 2, 3])
    expect(e.cells[0].settings.loras[1].strength).toBe(0.5)
    expect(JSON.stringify(s)).toBe(before)
    expect(e.cells[0].settings).not.toBe(s.base)
  })

  it('orders rows y x prompts x seeds (outer to inner), cells row-major', () => {
    const s = spec({
      x: { kind: 'steps', values: [4, 8] },
      y: { kind: 'guidance', values: [1, 3.5] },
      prompts: ['first prompt', 'second prompt'],
      seeds: [1, 2]
    })
    const e = expandTest(s, recipe)
    expect(e.cols).toEqual(['4 steps', '8 steps'])
    expect(e.rows).toEqual([
      'cfg 1 · first prompt · seed 1',
      'cfg 1 · first prompt · seed 2',
      'cfg 1 · second prompt · seed 1',
      'cfg 1 · second prompt · seed 2',
      'cfg 3.5 · first prompt · seed 1',
      'cfg 3.5 · first prompt · seed 2',
      'cfg 3.5 · second prompt · seed 1',
      'cfg 3.5 · second prompt · seed 2'
    ])
    expect(e.cells.length).toBe(16)
    expect(e.cells.map((c) => [c.row, c.col]).slice(0, 4)).toEqual([[0, 0], [0, 1], [1, 0], [1, 1]])
    const c = e.cells[5] // row 2, col 1
    expect(c.row).toBe(2)
    expect(c.col).toBe(1)
    expect(c.settings.values).toMatchObject({ steps: 8, guidance: 1, prompt: 'second prompt', seed: 1 })
  })

  it('names only the parts that vary in the row label', () => {
    expect(expandTest(spec({ seeds: [5, 6] }), recipe).rows).toEqual(['seed 5', 'seed 6'])
    expect(expandTest(spec({ prompts: ['alpha', 'beta'] }), recipe).rows).toEqual(['alpha', 'beta'])
    // a y axis with one value does not vary
    const one = expandTest(spec({ y: { kind: 'guidance', values: [2] } }), recipe)
    expect(one.rows).toEqual([''])
    expect(one.cells[0].settings.values.guidance).toBe(2)
  })

  it('uses the base seed only, and the axis, when x or y is the seed', () => {
    const e = expandTest(spec({ x: { kind: 'seed', values: [7, 8, 9] }, seeds: [1, 2, 3] }), recipe)
    expect(e.cols).toEqual(['seed 7', 'seed 8', 'seed 9'])
    expect(e.rows).toEqual([''])
    expect(e.cells.map((c) => c.settings.values.seed)).toEqual([7, 8, 9])
    const y = expandTest(spec({ x: { kind: 'steps', values: [4] }, y: { kind: 'seed', values: [3, 4] }, seeds: [1, 2] }), recipe)
    expect(y.rows).toEqual(['seed 3', 'seed 4'])
    expect(y.cells.map((c) => c.settings.values.seed)).toEqual([3, 4])
  })

  it('applies each axis kind', () => {
    const f = (x: TestAxis): ReturnType<typeof expandTest> => expandTest(spec({ x }), recipe)
    const sampler = f({ kind: 'sampler', values: ['euler', 'dpmpp_2m'] })
    expect(sampler.cols).toEqual(['euler', 'dpmpp_2m'])
    expect(sampler.cells.map((c) => c.settings.values.sampler)).toEqual(['euler', 'dpmpp_2m'])
    const variant = f({ kind: 'variant', variantIds: ['turbo', 'other'] })
    expect(variant.cols).toEqual(['turbo', 'other'])
    expect(variant.cells.map((c) => c.settings.variantId)).toEqual(['turbo', 'other'])
    expect(variant.cells[1].settings.models).toEqual(recipe.variants[2].models)
    const rep = f({ kind: 'promptReplace', find: 'cat', replacements: ['dog', '', 'cat cat'] })
    expect(rep.cols).toEqual(['dog', '(empty)', 'cat cat'])
    expect(rep.cells.map((c) => c.settings.values.prompt)).toEqual(['a dog on a roof', 'a  on a roof', 'a cat cat on a roof'])
  })

  it('replaces text literally (not as a pattern, every occurrence) and after a prompt set prompt', () => {
    const lit = expandTest(
      spec({ x: { kind: 'promptReplace', find: 'a.c', replacements: ['$&-$$'] }, base: makeSettings({ values: { prompt: 'a.c abc a.c', seed: 1 } }) }),
      recipe
    )
    expect(lit.cells[0].settings.values.prompt).toBe('$&-$$ abc $&-$$')
    const withSet = expandTest(
      spec({ x: { kind: 'promptReplace', find: 'cat', replacements: ['fox'] }, prompts: ['one cat', 'two cats'] }),
      recipe
    )
    expect(withSet.cells.map((c) => c.settings.values.prompt)).toEqual(['one fox', 'two foxs'])
  })

  it('labels LoRA files by step, base name, and "no LoRA", and keeps triggers', () => {
    const e = expandTest(
      spec({ x: { kind: 'loraFile', loraIndex: 0, files: ['krea2/a_001000.safetensors', 'krea2/a_001730.safetensors', 'krea2/final.safetensors', ''] } }),
      recipe
    )
    expect(e.cols).toEqual(['step 1000', 'step 1730', 'final', 'no LoRA'])
    expect(e.cells[1].settings.loras[0]).toEqual({ file: 'krea2/a_001730.safetensors', strength: 1, triggers: ['catword'] })
    expect(e.cells[2].settings.loras[0].file).toBe('krea2/final.safetensors')
    expect(e.cells[3].settings.loras.map((l) => l.file)).toEqual(['krea2/b.safetensors'])
  })

  it('keeps indexes valid when one axis removes a LoRA and another sets another LoRA', () => {
    const e = expandTest(
      spec({
        x: { kind: 'loraFile', loraIndex: 0, files: ['', 'krea2/c.safetensors'] },
        y: { kind: 'loraStrength', loraIndex: 1, values: [0.2] }
      }),
      recipe
    )
    expect(e.cells[0].settings.loras).toEqual([{ file: 'krea2/b.safetensors', strength: 0.2, triggers: [] }])
    expect(e.cells[1].settings.loras.map((l) => [l.file, l.strength])).toEqual([['krea2/c.safetensors', 1], ['krea2/b.safetensors', 0.2]])
  })

  it('lets a loraLabel callback name files that are not step files', () => {
    const e = expandTest(spec({ x: { kind: 'loraFile', loraIndex: 0, files: ['krea2/final.safetensors'] } }), recipe, () => 'Final LoRA')
    expect(e.cols).toEqual(['Final LoRA'])
  })
})

describe('validateSpec', () => {
  const bad = (over: Partial<TestSpec>): string | undefined => validateSpec(spec(over), recipe)

  it('accepts a good spec', () => {
    expect(validateSpec(spec(), recipe)).toBeUndefined()
    expect(bad({ y: { kind: 'steps', values: [4, 8] }, prompts: ['p1', 'p2'], seeds: [1, 2, 3] })).toBeUndefined()
  })

  it('checks the name', () => {
    expect(bad({ name: '   ' })).toMatch(/name/)
    expect(bad({ name: 'x'.repeat(81) })).toMatch(/name/)
    expect(bad({ name: ' ' + 'x'.repeat(80) + ' ' })).toBeUndefined()
  })

  it('checks seeds', () => {
    expect(bad({ seeds: [] })).toMatch(/seed/)
    expect(bad({ seeds: Array.from({ length: 17 }, (_x, i) => i) })).toMatch(/seed/)
    expect(bad({ seeds: [-1] })).toMatch(/seed/)
    expect(bad({ seeds: [1.5] })).toMatch(/seed/)
    expect(bad({ seeds: [MAX_SEED + 2] })).toMatch(/seed/)
    expect(bad({ seeds: [MAX_SEED] })).toBeUndefined()
  })

  it('checks axis sizes and numbers', () => {
    expect(bad({ x: { kind: 'steps', values: [] } })).toMatch(/1 to 50/)
    expect(bad({ x: { kind: 'steps', values: Array.from({ length: 51 }, (_x, i) => i + 1) } })).toMatch(/1 to 50/)
    expect(bad({ x: { kind: 'loraStrength', loraIndex: 0, values: [Number.NaN] } })).toMatch(/strength/)
    expect(bad({ x: { kind: 'loraStrength', loraIndex: 0, values: [Infinity] } })).toMatch(/strength/)
    expect(bad({ x: { kind: 'loraStrength', loraIndex: 0, values: [4.1] } })).toMatch(/-4 to 4/)
    expect(bad({ x: { kind: 'loraStrength', loraIndex: 0, values: [-4, 4] } })).toBeUndefined()
    expect(bad({ x: { kind: 'steps', values: [0] } })).toMatch(/steps/)
    expect(bad({ x: { kind: 'steps', values: [201] } })).toMatch(/steps/)
    expect(bad({ x: { kind: 'steps', values: [4.5] } })).toMatch(/steps/)
    expect(bad({ x: { kind: 'steps', values: [1, 200] } })).toBeUndefined()
    expect(bad({ x: { kind: 'guidance', values: [-0.1] } })).toMatch(/guidance/)
    expect(bad({ x: { kind: 'guidance', values: [30.1] } })).toMatch(/guidance/)
    expect(bad({ x: { kind: 'guidance', values: [0, 30] } })).toBeUndefined()
    expect(bad({ x: { kind: 'seed', values: [-1] } })).toMatch(/seed/)
    expect(bad({ x: { kind: 'sampler', values: ['euler', ' '] } })).toMatch(/sampler/)
  })

  it('checks LoRA index and variants', () => {
    expect(bad({ x: { kind: 'loraStrength', loraIndex: 2, values: [1] } })).toMatch(/LoRA/)
    expect(bad({ x: { kind: 'loraStrength', loraIndex: -1, values: [1] } })).toMatch(/LoRA/)
    expect(bad({ x: { kind: 'loraFile', loraIndex: 5, files: ['a.safetensors'] } })).toMatch(/LoRA/)
    expect(bad({ x: { kind: 'variant', variantIds: ['turbo', 'nope'] } })).toMatch(/nope/)
    expect(bad({ x: { kind: 'variant', variantIds: ['turbo', 'fp4'] } })).toBeUndefined()
  })

  it('checks prompts and the text to replace', () => {
    expect(bad({ prompts: [] })).toMatch(/prompt/)
    expect(bad({ prompts: Array.from({ length: 51 }, (_x, i) => `p${i}`) })).toMatch(/prompt/)
    expect(bad({ prompts: ['ok', '  '] })).toMatch(/prompt/)
    expect(bad({ x: { kind: 'promptReplace', find: '', replacements: ['a'] } })).toMatch(/replace/)
    expect(bad({ x: { kind: 'promptReplace', find: 'dragon', replacements: ['a'] } })).toMatch(/dragon/)
    expect(bad({ x: { kind: 'promptReplace', find: 'cat', replacements: [''] } })).toBeUndefined()
    // present in one of the set's prompts is enough
    expect(bad({ x: { kind: 'promptReplace', find: 'dragon', replacements: ['a'] }, prompts: ['a cat', 'a dragon'] })).toBeUndefined()
  })

  it('does not let x and y vary the same thing, except two different LoRAs', () => {
    expect(bad({ x: { kind: 'steps', values: [1] }, y: { kind: 'steps', values: [2] } })).toMatch(/different/)
    expect(
      bad({ x: { kind: 'loraStrength', loraIndex: 0, values: [1] }, y: { kind: 'loraStrength', loraIndex: 0, values: [2] } })
    ).toMatch(/different/)
    expect(
      bad({ x: { kind: 'loraStrength', loraIndex: 0, values: [1] }, y: { kind: 'loraStrength', loraIndex: 1, values: [2] } })
    ).toBeUndefined()
    expect(
      bad({ x: { kind: 'loraFile', loraIndex: 0, files: ['a'] }, y: { kind: 'loraFile', loraIndex: 1, files: ['b'] } })
    ).toBeUndefined()
    expect(bad({ x: { kind: 'loraFile', loraIndex: 0, files: ['a'] }, y: { kind: 'loraStrength', loraIndex: 0, values: [1] } })).toBeUndefined()
  })

  it('limits the number of pictures', () => {
    const v = (n: number): number[] => Array.from({ length: n }, (_x, i) => i + 1)
    // 20 x 20 = 400 passes, 20 x 21 does not
    expect(bad({ x: { kind: 'steps', values: v(20) }, y: { kind: 'guidance', values: v(20) } })).toBeUndefined()
    expect(bad({ x: { kind: 'steps', values: v(20) }, y: { kind: 'guidance', values: v(21) } })).toMatch(String(TEST_MAX_CELLS))
    // seeds and prompts count too
    expect(bad({ x: { kind: 'steps', values: v(50) }, seeds: v(9) })).toMatch(/450/)
    expect(bad({ x: { kind: 'steps', values: v(50) }, seeds: v(8) })).toBeUndefined()
    // the seed axis ignores spec.seeds
    expect(bad({ x: { kind: 'seed', values: v(50) }, y: { kind: 'steps', values: v(8) }, seeds: v(16) })).toBeUndefined()
  })

  it('checks the recipe and variant of the base', () => {
    expect(bad({ base: makeSettings({ recipeId: 'other' }) })).toMatch(/recipe/)
    expect(bad({ base: makeSettings({ variantId: 'nope' }) })).toMatch(/nope/)
  })
})

describe('trigger words of a changed LoRA file', () => {
  const files = ['krea2/a_001000.safetensors', 'krea2/other.safetensors', 'krea2/unknown.safetensors', '']
  const catalog: Record<string, string[]> = { 'krea2/a_001000.safetensors': ['catword'], 'krea2/other.safetensors': ['otherword', 'second'] }
  const s = spec({ x: { kind: 'loraFile', loraIndex: 0, files } })

  it('takes the new file trigger words from the catalog, keeps the base ones for a file it does not know', () => {
    const e = expandTest(s, recipe, undefined, (f) => catalog[f])
    expect(e.cells[0].settings.loras[0].triggers).toEqual(['catword'])
    expect(e.cells[1].settings.loras[0].triggers).toEqual(['otherword', 'second'])
    expect(e.cells[2].settings.loras[0].triggers).toEqual(['catword']) // unknown file: the base triggers stay
    expect(e.cells[2].settings.loras[0].file).toBe('krea2/unknown.safetensors')
    expect(e.cells[3].settings.loras.map((l) => l.file)).toEqual(['krea2/b.safetensors']) // no LoRA: unchanged
    // the cell's list is its own copy
    expect(e.cells[1].settings.loras[0].triggers).not.toBe(catalog['krea2/other.safetensors'])
  })

  it('a known file without trigger words clears the base ones; without a catalog nothing changes', () => {
    const e = expandTest(s, recipe, undefined, (f) => (f === 'krea2/other.safetensors' ? [] : undefined))
    expect(e.cells[1].settings.loras[0].triggers).toEqual([])
    const plain = expandTest(s, recipe)
    expect(plain.cells[1].settings.loras[0].triggers).toEqual(['catword'])
  })
})

describe('promptReplace with a prompt set', () => {
  const bad = (over: Partial<TestSpec>): string | undefined => validateSpec(spec(over), recipe)

  it('looks for the text in the set prompts only, not in the base prompt', () => {
    // 'cat' is in the base prompt ('a cat on a roof') but in none of the set prompts
    expect(bad({ x: { kind: 'promptReplace', find: 'cat', replacements: ['dog'] }, prompts: ['one fox', 'two foxes'] })).toMatch(/cat/)
    expect(bad({ x: { kind: 'promptReplace', find: 'fox', replacements: ['dog'] }, prompts: ['one fox', 'two'] })).toBeUndefined()
  })

  it('refuses a find that is only whitespace', () => {
    expect(bad({ x: { kind: 'promptReplace', find: '   ', replacements: ['a'] } })).toMatch(/replace/)
    expect(bad({ x: { kind: 'promptReplace', find: '\n\t', replacements: ['a'] } })).toMatch(/replace/)
    expect(bad({ x: { kind: 'promptReplace', find: ' cat', replacements: ['a'] } })).toBeUndefined()
  })
})
