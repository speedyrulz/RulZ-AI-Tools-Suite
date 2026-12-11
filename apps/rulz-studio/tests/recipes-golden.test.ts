// Golden tests: fixed settings must build exactly the checked-in jobs in tests/fixtures/recipes/.
// To change a golden file on purpose: run `UPDATE_GOLDEN=1 node node_modules/vitest/vitest.mjs run tests/recipes-golden.test.ts`,
// then read the diff of tests/fixtures/recipes/*.expected.json before committing it.
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { ApiGraph } from '@shared/types'
import {
  FIXTURES_DIR, GOLDEN_CASES, GOLDEN_IDS, goldenSettings, loraInfoFor, modelListsFromFixture, objectInfo, recipe, recipes
} from './recipes-helpers'

function leafPaths(v: unknown, prefix = ''): Map<string, unknown> {
  const out = new Map<string, unknown>()
  const walk = (x: unknown, p: string): void => {
    if (x !== null && typeof x === 'object') for (const [k, y] of Object.entries(x)) walk(y, `${p}/${k}`)
    else out.set(p, x)
  }
  walk(v, prefix)
  return out
}

/** Leaf paths of `after` that differ from `before` (new nodes count as changed). */
function changed(before: ApiGraph, after: ApiGraph): string[] {
  const a = leafPaths(before)
  const out: string[] = []
  for (const [p, v] of leafPaths(after)) if (!a.has(p) || a.get(p) !== v) out.push(p)
  return out
}

const update = process.env.UPDATE_GOLDEN === '1'

describe.each(GOLDEN_IDS)('golden jobs: %s', (id) => {
  const r = recipe(id)
  for (const c of GOLDEN_CASES) {
    it(`${c}: builds the checked-in job and passes check`, () => {
      const built = recipes.build(goldenSettings(r, c), '20261210-120000-ab12', loraInfoFor(c))
      const file = join(FIXTURES_DIR, 'recipes', `${id}.${c}.expected.json`)
      if (update) writeFileSync(file, JSON.stringify(built, null, 2) + '\n')
      expect(existsSync(file), `missing ${file}: create it deliberately with UPDATE_GOLDEN=1`).toBe(true)
      expect(built).toEqual(JSON.parse(readFileSync(file, 'utf8')))
      const check = recipes.check(built.graph, objectInfo, modelListsFromFixture(), 'test-server')
      expect(check).toEqual({ serverId: 'test-server', ok: true, missingNodes: [], missingModels: [], badValues: [] })
    })
  }

  it('plain: changes only the targets, the model slots and the output prefix of the recipe graph', () => {
    const built = recipes.build(goldenSettings(r, 'plain'), 'job-1', loraInfoFor('plain'))
    const allowed = new Set<string>()
    for (const p of r.params) for (const t of p.targets) allowed.add(`/${t.node}/inputs/${t.input}`)
    for (const s of r.modelSlots) allowed.add(`/${s.target.node}/inputs/${s.target.input}`)
    allowed.add(`/${r.output.node}/inputs/filename_prefix`)
    const diff = changed(r.graph, built.graph)
    expect(diff.length).toBeGreaterThan(0)
    for (const p of diff) expect(allowed.has(p), `unexpected change at ${p}`).toBe(true)
    // the prefix is what lets Studio find the file after a server restart
    expect(built.graph[r.output.node].inputs.filename_prefix).toBe('RulZ Studio/job-1')
    expect(Object.keys(built.graph).sort()).toEqual(Object.keys(r.graph).sort())
  })

  it('with LoRAs: only the chain inputs and the new loader nodes differ from the plain job', () => {
    const plain = recipes.build(goldenSettings(r, 'plain'), 'job-1', loraInfoFor('plain'))
    const withLoras = recipes.build({ ...goldenSettings(r, 'loras'), values: goldenSettings(r, 'plain').values }, 'job-1', loraInfoFor('loras'))
    const chainInputs = new Set(r.loraChain.to.map((t) => `/${t.node}/inputs/${t.input}`))
    for (const p of changed(plain.graph, withLoras.graph)) {
      const isNew = /^\/studio_lora_\d+\//.test(p)
      const isChain = chainInputs.has(p.replace(/\/\d+$/, ''))
      const isPrompt = r.params.find((x) => x.key === 'prompt')!.targets.some((t) => p === `/${t.node}/inputs/${t.input}`)
      expect(isNew || isChain || isPrompt, `unexpected change at ${p}`).toBe(true)
    }
  })
})

describe('recipe specifics (hand-checked against the templates)', () => {
  it('Krea 2 Turbo: KSampler takes the model loader directly, negative is the zeroed prompt', () => {
    const g = recipe('krea2-turbo-t2i').graph
    expect(Object.keys(g).sort()).toEqual(['29', '30:10', '30:11', '30:12', '30:13', '30:3', '30:5', '30:6', '30:8'])
    expect(g['30:3'].inputs).toMatchObject({ steps: 8, cfg: 1, sampler_name: 'euler', scheduler: 'simple', model: ['30:10', 0], negative: ['30:13', 0] })
    expect(g['30:11'].inputs.type).toBe('krea2')
  })

  it('Qwen 2.1: the cache node sits between the model and the sampler; resolution stays 1024', () => {
    const g = recipe('qwen21-t2i').graph
    expect(g['459:480'].inputs.model).toEqual(['459:451', 0])
    expect(g['459:458'].inputs.model).toEqual(['459:480', 0])
    expect(g['459:452'].inputs.resolution).toBe(1024)
    expect(g['461'].class_type).toBe('SaveImage')
  })

  it('Qwen 2.1 Turbo: fixed sigmas, no steps or scheduler setting', () => {
    const r = recipe('qwen21-turbo-t2i')
    expect(r.params.map((p) => p.key)).toEqual(['prompt', 'negative', 'seed', 'guidance', 'sampler', 'width', 'height'])
    expect(r.graph['459:484'].inputs.sigmas).toBe('1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0')
    expect(r.graph['459:489'].inputs.model).toEqual(['459:490', 0])
    expect(r.loraChain.to).toEqual([{ node: '459:490', input: 'model' }])
  })

  it('every generation recipe has a promptStyle for the prompt helper, and it fits the limit', () => {
    for (const id of GOLDEN_IDS) {
      const s = recipe(id).promptStyle
      expect(typeof s, id).toBe('string')
      expect(s!.length, id).toBeGreaterThan(40)
      expect(s!.length, id).toBeLessThanOrEqual(800)
    }
  })

  it('Ideogram 4.6: guider takes the model, the scheduler profile is the 4.6 one, size is written to the latent and the scheduler', () => {
    const r = recipe('ideogram46-t2i')
    const g = r.graph
    expect(r.family).toBe('ideogram-4.6')
    expect(g['2'].inputs.type).toBe('ideogram4')
    expect(g['12']).toMatchObject({ class_type: 'BasicGuider', inputs: { model: ['1', 0], conditioning: ['9', 0] } })
    expect(g['15'].inputs).toMatchObject({ steps: 12, mu: 1.25, std: 2.25, alpha: 0.25 })
    expect(g['10'].inputs.sampler_name).toBe('euler')
    expect(r.loraChain).toEqual({ from: ['1', 0], to: [{ node: '12', input: 'model' }] })
    expect(r.params.map((p) => p.key)).toEqual(['prompt', 'seed', 'steps', 'sampler', 'width', 'height'])
    // no Magic Prompt path and no negative prompt
    expect(Object.values(g).map((n) => n.class_type).sort()).toEqual(
      ['BasicGuider', 'CLIPLoader', 'CLIPTextEncode', 'EmptyFlux2LatentImage', 'Ideogram4Scheduler', 'KSamplerSelect', 'RandomNoise', 'SamplerCustomAdvanced', 'SaveImage', 'UNETLoader', 'VAEDecode', 'VAELoader']
    )
    const built = recipes.build({ ...goldenSettings(r, 'plain'), values: { prompt: 'x', seed: 1, width: 1248, height: 832, steps: 10 } }, 'job-1', loraInfoFor('plain'))
    expect(built.graph['17'].inputs).toMatchObject({ width: 1248, height: 832 })
    expect(built.graph['15'].inputs).toMatchObject({ width: 1248, height: 832, steps: 10 })
    for (const [w, h] of r.sizes) {
      expect(w % 16).toBe(0)
      expect(h % 16).toBe(0)
      expect((w * h) / 1e6).toBeGreaterThan(0.9)
      expect((w * h) / 1e6).toBeLessThan(1.3)
    }
    expect(r.sizes[0]).toEqual([1024, 1024])
  })

  it('MOSS Image: skip-layer guidance sits between the model (with LoRAs) and the sampler, as in the templates; SFT and Base differ in the diffusion file only', () => {
    const r = recipe('moss-image-t2i')
    const g = r.graph
    expect(r.family).toBe('moss-image')
    expect(g['18:2'].inputs.type).toBe('moss_image')
    expect(g['18:15']).toMatchObject({
      class_type: 'SkipLayerGuidanceDiTSimple',
      inputs: { model: ['18:1', 0], double_layers: '', single_layers: '22', start_percent: 0, end_percent: 0.5 }
    })
    expect(g['18:7'].inputs).toMatchObject({ steps: 25, cfg: 2.5, sampler_name: 'er_sde', scheduler: 'simple', denoise: 1, model: ['18:15', 0] })
    expect(g['18:5'].inputs.text).toBe('nsfw, worst quality, bad anatomy, watermark, jpeg artifact')
    expect(r.loraChain).toEqual({ from: ['18:1', 0], to: [{ node: '18:15', input: 'model' }] })
    expect(r.variants.map((v) => v.id)).toEqual(['sft', 'base'])
    expect(r.variants[0].models.diffusion).toBe('moss_image_sft_int8_convrot.safetensors')
    expect(r.variants[1].models.diffusion).toBe('moss_image_base_int8_convrot.safetensors')
    const { diffusion: _a, ...sft } = r.variants[0].models
    const { diffusion: _b, ...base } = r.variants[1].models
    expect(sft).toEqual(base)
    const built = recipes.build({ ...goldenSettings(r, 'plain'), variantId: 'base' }, 'job-1', loraInfoFor('plain'))
    expect(built.graph['18:1'].inputs.unet_name).toBe('moss_image_base_int8_convrot.safetensors')
    for (const [w, h] of r.sizes) {
      expect(w % 16).toBe(0)
      expect(h % 16).toBe(0)
    }
    expect(r.sizes[0]).toEqual([1024, 1024])
  })

  it('MiniMax H3 Image: 2 MP-ish default, sizes are multiples of 32, 1 to 4 MP on offer', () => {
    const r = recipe('minimax-h3-image-t2i')
    expect(r.sizes[0]).toEqual([1440, 1440])
    for (const [w, h] of r.sizes) {
      expect(w % 32).toBe(0)
      expect(h % 32).toBe(0)
    }
    const mp = r.sizes.map(([w, h]) => (w * h) / 1e6)
    expect(Math.min(...mp)).toBeGreaterThan(0.9)
    expect(Math.max(...mp)).toBeLessThan(4.5)
    expect(r.variants[0].prefersNvfp4).toBe(true)
  })
})
