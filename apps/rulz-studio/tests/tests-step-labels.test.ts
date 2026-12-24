import { describe, expect, it } from 'vitest'
import type { TestSpec } from '@shared/types'
import { expandTest } from '../src/main/tests/expand'
import { makeRecipe, makeSettings } from './helpers/fakeRecipes'

const recipe = makeRecipe()
const cols = (files: string[], label?: (f: string) => string): string[] => {
  const spec: TestSpec = {
    name: 't',
    base: makeSettings({ values: { prompt: 'p', seed: 1 }, loras: [{ file: 'a.safetensors', strength: 1, triggers: [] }] }),
    x: { kind: 'loraFile', loraIndex: 0, files },
    seeds: [1],
    gpu: 'both'
  }
  return expandTest(spec, recipe, label).cols
}
const st = '.safetensors'

describe('step labels of different runs', () => {
  it('leaves labels that do not clash as they are', () => {
    expect(cols([`k/a_001000${st}`, `k/b_002000${st}`, `k/final${st}`, ''])).toEqual(['step 1000', 'step 2000', 'final', 'no LoRA'])
  })

  it('adds the run name only to the labels that clash', () => {
    expect(cols([`k/a_001000${st}`, `k/a_002000${st}`, `k/b_001000${st}`])).toEqual(['step 1000 (a)', 'step 2000', 'step 1000 (b)'])
  })

  it('adds the folder when the run names are the same', () => {
    expect(cols([`k/a_001000${st}`, `q/a_001000${st}`, `q/b_001000${st}`])).toEqual(['step 1000 (k/a)', 'step 1000 (q/a)', 'step 1000 (b)'])
  })

  it('tells apart two files of one run and step', () => {
    expect(cols([`k/a_001000${st}`, `k/a-s1000${st}`])).toEqual(['step 1000 (k/a_001000)', 'step 1000 (k/a-s1000)'])
  })

  it('copes with a likeness label equal to a step label, or to a lengthened one', () => {
    const named = (label: string) => () => label
    expect(cols([`k/a_001000${st}`, `k/final${st}`], named('step 1000'))).toEqual(['step 1000 (a)', 'step 1000 (final)'])
    const out = cols([`k/a_001000${st}`, `k/b_001000${st}`, `k/final${st}`], named('step 1000 (a)'))
    expect(new Set(out).size).toBe(3)
    expect(out[2]).toBe('step 1000 (a)')
  })

  it('stays unique when nothing longer is left', () => {
    // a likeness label that reads like the column without the LoRA: that column keeps its name
    expect(cols(['', `x${st}`], () => 'no LoRA')).toEqual(['no LoRA', 'no LoRA (x)'])
  })
})
