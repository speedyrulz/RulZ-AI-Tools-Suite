import { describe, expect, it } from 'vitest'
import type { ApiGraph } from '@shared/types'
import { checkGraph } from '../src/main/recipes'
import { goldenSettings, loraInfoFor, modelListsFromFixture, objectInfo, recipe, recipes } from './recipes-helpers'

const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T
const lists = modelListsFromFixture
const kreaGraph = (): ApiGraph => recipes.build(goldenSettings(recipe('krea2-turbo-t2i'), 'plain'), 'j', loraInfoFor('plain')).graph
const run = (g: ApiGraph, oi: Record<string, unknown> = objectInfo, l: Record<string, string[]> = lists()) =>
  checkGraph(g, oi, l, 'test-server')

describe('check: a good job', () => {
  it('passes, with the server id echoed', () => {
    expect(run(kreaGraph())).toEqual({ serverId: 'test-server', ok: true, missingNodes: [], missingModels: [], badValues: [] })
  })
  it('passes with no model lists (combo options are used)', () => {
    expect(checkGraph(kreaGraph(), objectInfo, {}, 's').ok).toBe(true)
  })
})

describe('check: missing nodes', () => {
  it('lists each missing class type once', () => {
    const g = kreaGraph()
    const oi = clone(objectInfo)
    delete oi.ConditioningZeroOut
    delete oi.VAEDecode
    g['extra'] = { class_type: 'VAEDecode', inputs: {} }
    const r = run(g, oi)
    expect([...r.missingNodes].sort()).toEqual(['ConditioningZeroOut', 'VAEDecode'])
    expect(r.ok).toBe(false)
  })
  it('names the RulZnodes loader when the pack is missing', () => {
    const g = recipes.build(goldenSettings(recipe('krea2-turbo-t2i'), 'combined'), 'j', loraInfoFor('combined')).graph
    const oi = clone(objectInfo)
    delete oi.RulZOFTLoRALoader
    expect(run(g, oi).missingNodes).toEqual(['RulZOFTLoRALoader'])
  })
})

describe('check: missing models', () => {
  it('reports a file the server does not list, per folder', () => {
    const l = lists()
    l.diffusion_models = ['something_else.safetensors']
    l.loras = []
    const g = recipes.build(goldenSettings(recipe('krea2-turbo-t2i'), 'loras'), 'j', loraInfoFor('loras')).graph
    const r = run(g, objectInfo, l)
    expect(r.missingModels).toEqual(
      expect.arrayContaining([
        { folder: 'diffusion_models', file: 'krea2/krea2_turbo_int8_convrot.safetensors' },
        { folder: 'loras', file: 'example_lora.safetensors' },
        { folder: 'loras', file: 'example_combined.safetensors' }
      ])
    )
    expect(r.missingModels).toHaveLength(3)
    expect(r.badValues).toEqual([]) // a missing file is not also a bad value
  })
  it('falls back to the combo options when no list is given for the folder', () => {
    const g = kreaGraph()
    g['30:12'].inputs.vae_name = 'nope.safetensors'
    const r = checkGraph(g, objectInfo, {}, 's')
    expect(r.missingModels).toEqual([{ folder: 'vae', file: 'nope.safetensors' }])
  })
  it('a model name that is not text is a bad value', () => {
    const g = kreaGraph()
    g['30:12'].inputs.vae_name = 5
    expect(run(g).badValues).toEqual([{ node: '30:12', input: 'vae_name', value: 5, reason: 'expected a file name' }])
  })
})

describe('check: bad values', () => {
  const bad = (mut: (g: ApiGraph) => void) => {
    const g = kreaGraph()
    mut(g)
    return run(g)
  }
  it('INT below min, above max, and not whole', () => {
    expect(bad((g) => { g['30:3'].inputs.steps = 0 }).badValues).toEqual([
      { node: '30:3', input: 'steps', value: 0, reason: 'below the minimum 1' }
    ])
    expect(bad((g) => { g['30:5'].inputs.width = 99999 }).badValues[0]).toMatchObject({ input: 'width', reason: 'above the maximum 16384' })
    expect(bad((g) => { g['30:3'].inputs.steps = 2.5 }).badValues[0]).toMatchObject({ reason: 'expected a whole number' })
  })
  it('FLOAT out of range and not a number', () => {
    expect(bad((g) => { g['30:3'].inputs.cfg = 101 }).badValues[0]).toMatchObject({ input: 'cfg', reason: 'above the maximum 100' })
    expect(bad((g) => { g['30:3'].inputs.cfg = -1 }).badValues[0]).toMatchObject({ reason: 'below the minimum 0' })
    expect(bad((g) => { g['30:3'].inputs.cfg = 'high' }).badValues[0]).toMatchObject({ reason: 'expected a number' })
  })
  it('COMBO not among the options (old form)', () => {
    const r = bad((g) => { g['30:3'].inputs.sampler_name = 'nope' })
    expect(r.badValues).toEqual([{ node: '30:3', input: 'sampler_name', value: 'nope', reason: 'not one of the choices the server offers' }])
  })
  it('STRING not text and BOOLEAN not true/false', () => {
    expect(bad((g) => { g['30:6'].inputs.text = 12 }).badValues[0]).toMatchObject({ input: 'text', reason: 'expected text' })
    const oi = {
      Flag: { input: { required: { on: ['BOOLEAN', { default: false }] } } }
    }
    const g: ApiGraph = { 1: { class_type: 'Flag', inputs: { on: 'yes' } } }
    expect(checkGraph(g, oi, {}, 's').badValues[0]).toMatchObject({ reason: 'expected true or false' })
    g[1].inputs.on = true
    expect(checkGraph(g, oi, {}, 's').ok).toBe(true)
  })
  it('an input the node does not have', () => {
    const r = bad((g) => { g['30:3'].inputs.bogus = 1 })
    expect(r.badValues).toEqual([{ node: '30:3', input: 'bogus', value: 1, reason: 'the server has no such input on this node' }])
  })
  it('a link into an input the node does not have is also reported', () => {
    const r = bad((g) => { g['30:3'].inputs.bogus = ['30:10', 0] })
    expect(r.badValues[0]).toMatchObject({ input: 'bogus' })
  })
  it('a required input that is missing', () => {
    const r = bad((g) => { delete g['30:3'].inputs.steps })
    expect(r.badValues).toEqual([{ node: '30:3', input: 'steps', value: undefined, reason: 'required input is missing' }])
  })
  it('links are not type-checked', () => {
    expect(bad((g) => { g['30:3'].inputs.steps = ['30:10', 0] }).ok).toBe(true)
  })
  it('collects several problems at once', () => {
    const r = bad((g) => {
      g['30:3'].inputs.steps = 0
      g['30:3'].inputs.cfg = 'x'
      g['30:3'].inputs.sampler_name = 'nope'
    })
    expect(r.badValues).toHaveLength(3)
    expect(r.ok).toBe(false)
  })
})

describe('check: object info forms and dynamic inputs', () => {
  const oi = {
    New: {
      input: {
        required: { mode: ['COMBO', { options: ['a', 'b'] }], n: ['INT', { min: 1, max: 4 }] },
        optional: { extra: ['COMBO', { options: ['x'] }] }
      }
    },
    Grow: {
      input: { required: { images: ['COMFY_AUTOGROW_V3', { template: {} }], text: ['STRING', {}] } }
    },
    Loader: { input: { required: { unet_name: ['COMBO', { options: ['m.safetensors'] }] } } }
  }
  it('understands the new COMBO form', () => {
    const g: ApiGraph = { 1: { class_type: 'New', inputs: { mode: 'c', n: 5, extra: 'x' } } }
    const r = checkGraph(g, oi, {}, 's')
    expect(r.badValues.map((b) => b.input).sort()).toEqual(['mode', 'n'])
    g[1].inputs = { mode: 'a', n: 4 }
    expect(checkGraph(g, oi, {}, 's').ok).toBe(true)
  })
  it('new-form model combos feed the missing-model check', () => {
    const g: ApiGraph = { 1: { class_type: 'Loader', inputs: { unet_name: 'zzz.safetensors' } } }
    expect(checkGraph(g, oi, {}, 's').missingModels).toEqual([{ folder: 'diffusion_models', file: 'zzz.safetensors' }])
  })
  it('does not flag names on a node with autogrow inputs, nor the autogrow input itself as missing', () => {
    const g: ApiGraph = { 1: { class_type: 'Grow', inputs: { text: 't', image_1: ['2', 0] } } }
    expect(checkGraph(g, oi, {}, 's').ok).toBe(true)
  })
  it('an object info entry without inputs counts as a class with no inputs', () => {
    const g: ApiGraph = { 1: { class_type: 'Empty', inputs: { a: 1 } } }
    const r = checkGraph(g, { Empty: { input: {} } }, {}, 's')
    expect(r.badValues).toHaveLength(1)
  })
})

describe('check: every recipe, unmodified, against the fixture', () => {
  it.each(recipes.list().map((r) => r.id))('%s has no problems', (id) => {
    const r = recipe(id)
    const g = clone(r.graph)
    // the recipe's own graph has the template placeholders: prefix and empty prompt are valid literals
    expect(run(g)).toMatchObject({ ok: true })
  })
})
