import { describe, expect, it } from 'vitest'
// Studio's own request check, imported from the sibling app (its only import is @shared/types, the identical copy).
import { parseBatchRequest } from '../../rulz-studio/src/main/validate'
import { videoFrames } from '../src/shared/video'
import { MAX_SEED, type LoraInfo, type RecipeSummary } from '../src/shared/types'
import { MAX_BATCH, newLoraEntry, toggleTrigger } from '../src/lib/create'
import {
  buildBatchRequest,
  buildVideoRequest,
  createBlocker,
  initialCreateForm,
  initialVideoForm,
  restoreCreateForm,
  restoreVideoForm,
  sanitizeSeed,
  videoBlocker,
  MAX_TEXT
} from '../src/lib/forms'

const param = (key: string, kind: string, def: string | number, extra = {}) => ({ key, label: key, kind, targets: [], default: def, ...extra })
const variant = { id: 'turbo', label: 'Turbo', models: { diffusion: 'k2.safetensors' }, defaults: {}, ramGiB: 10, vramMiB: 10000 }

const image = {
  id: 'krea2-turbo-t2i',
  version: 1,
  family: 'krea2',
  label: 'Krea 2',
  task: 'text-to-image',
  params: [
    param('prompt', 'text', ''),
    param('negative', 'text', ''),
    param('seed', 'seed', 0),
    param('steps', 'int', 8, { min: 1, max: 100 }),
    param('width', 'int', 1024, { min: 256, max: 2048, step: 16 }),
    param('height', 'int', 1024, { min: 256, max: 2048, step: 16 })
  ],
  modelSlots: [{ slot: 'diffusion', label: 'Model', target: { node: '1', input: 'unet_name' }, folder: 'diffusion_models' }],
  variants: [{ ...variant, hide: ['negative'] }],
  sizes: [[1024, 1024]]
} as unknown as RecipeSummary

const video = {
  id: 'h3-t2v',
  version: 1,
  family: 'minimax-h3-video',
  label: 'MiniMax H3 video',
  task: 'text-to-video',
  params: [
    param('prompt', 'text', ''),
    param('seed', 'seed', 0),
    param('width', 'int', 768, {}),
    param('height', 'int', 512, {}),
    param('length', 'int', 125, {}),
    param('knots', 'text', '1000, 750, 500, 250, 100, 40, 0', { advanced: true })
  ],
  modelSlots: [],
  variants: [{ ...variant, models: {} }],
  sizes: [[768, 512]]
} as unknown as RecipeSummary

const lora = (file: string, triggers: string[]): LoraInfo => ({ file, family: 'krea2', familySource: 'folder', adapter: 'lora', triggers, triggerSource: 'studio' })
const seq = (...v: number[]) => {
  let i = 0
  return () => v[i++ % v.length]
}

describe('Create: the request passes Studio\'s parseBatchRequest', () => {
  it('builds a random-seed batch', () => {
    const form = { ...initialCreateForm(image, 'both', seq(0.5)), count: 4 }
    form.values.prompt = 'a fox'
    const { req } = buildBatchRequest(image, form, ['launcher:1'], seq(0.25))
    const parsed = parseBatchRequest(JSON.parse(JSON.stringify(req)))
    expect(parsed.count).toBe(4)
    expect(parsed.seedMode).toBe('random')
    expect(parsed.gpu).toBe('both')
    expect(parsed.settings.values.prompt).toBe('a fox')
    expect(parsed.settings.values.seed).toBe(Math.floor(0.25 * (MAX_SEED + 1)))
    expect(parsed.settings.values.negative).toBeUndefined() // hidden by the variant
  })

  it('uses the typed seed in fixed mode and keeps the field', () => {
    const form = { ...initialCreateForm(image, 'both'), seedMode: 'fixed' as const, seed: 12345 }
    const b = buildBatchRequest(image, form, ['launcher:1'])
    expect(parseBatchRequest(b.req).settings.values.seed).toBe(12345)
    expect(b.nextSeed).toBe(12345)
  })

  it('counting up moves the field past the batch', () => {
    const form = { ...initialCreateForm(image, 'both'), seedMode: 'increment' as const, seed: 100, count: 8 }
    const b = buildBatchRequest(image, form, ['launcher:1'])
    expect(parseBatchRequest(b.req).seedMode).toBe('increment')
    expect(b.nextSeed).toBe(108)
  })

  it('counting up wraps past the largest seed', () => {
    const form = { ...initialCreateForm(image, 'both'), seedMode: 'increment' as const, seed: MAX_SEED, count: 1 }
    expect(buildBatchRequest(image, form, []).nextSeed).toBe(0)
  })

  it('a random-mode batch ignores a seed left in the field', () => {
    const form = { ...initialCreateForm(image, 'both'), seed: 777, count: 1 }
    const { req } = buildBatchRequest(image, form, [], seq(0.9))
    expect(req.settings.values.seed).not.toBe(777)
  })

  it('keeps the trigger words that are on and drops the ones switched off', () => {
    let entry = newLoraEntry(lora('krea2/fox.safetensors', ['foxy', 'redcoat']))
    entry = toggleTrigger(entry, 'redcoat')
    entry.strength = 0.75
    const form = { ...initialCreateForm(image, 'both'), loras: [entry] }
    const parsed = parseBatchRequest(buildBatchRequest(image, form, []).req)
    expect(parsed.settings.loras).toEqual([{ file: 'krea2/fox.safetensors', strength: 0.75, triggers: ['foxy'] }])
  })

  it('limits the batch to 1 to 64 pictures', () => {
    const base = initialCreateForm(image, 'both')
    expect(buildBatchRequest(image, { ...base, count: 0 }, []).req.count).toBe(1)
    expect(buildBatchRequest(image, { ...base, count: 500 }, []).req.count).toBe(MAX_BATCH)
    expect(buildBatchRequest(image, { ...base, count: Number.NaN }, []).req.count).toBe(1)
    expect(() => parseBatchRequest({ ...buildBatchRequest(image, base, []).req, count: 65 })).toThrow()
  })

  it('a named card stays when it is up, and becomes Both when it is not', () => {
    const base = initialCreateForm(image, 'both')
    expect(buildBatchRequest(image, base, ['launcher:2']).req.gpu).toBe('both')
    expect(buildBatchRequest(image, { ...base, gpu: 'launcher:1' }, ['launcher:1', 'launcher:2']).req.gpu).toBe('launcher:1')
    expect(buildBatchRequest(image, { ...base, gpu: 'launcher:1' }, ['launcher:2']).req.gpu).toBe('both')
  })

  it('blocks a prompt over the limit', () => {
    const form = initialCreateForm(image, 'both')
    form.values.prompt = 'x'.repeat(MAX_TEXT + 1)
    expect(createBlocker(form)).toMatch(/too long/)
    expect(() => parseBatchRequest(buildBatchRequest(image, form, []).req)).toThrow()
  })
})

describe('Video: the request passes Studio\'s parseBatchRequest', () => {
  it('builds one clip with a fixed seed chosen here', () => {
    const form = { ...initialVideoForm(video, 'both', seq(0.5)), prompt: 'a wave' }
    const { req, seed } = buildVideoRequest(video, form, ['launcher:1'], seq(0.1))
    const parsed = parseBatchRequest(JSON.parse(JSON.stringify(req)))
    expect(parsed.count).toBe(1)
    expect(parsed.seedMode).toBe('fixed')
    expect(parsed.settings.values.seed).toBe(seed)
    expect(parsed.settings.values.length).toBe(form.frames)
    expect(parsed.settings.values.prompt).toBe('a wave')
  })

  it('"same as last" reuses the last seed, and rolls when there is none', () => {
    const form = { ...initialVideoForm(video, 'both'), prompt: 'x', seedMode: 'last' as const, lastSeed: 4242 }
    expect(buildVideoRequest(video, form, []).seed).toBe(4242)
    expect(buildVideoRequest(video, { ...form, lastSeed: null }, [], seq(0.5)).seed).toBe(Math.floor(0.5 * (MAX_SEED + 1)))
  })

  it('sends the start frame reference and the source item', () => {
    const ref = 'input:' + 'ab'.repeat(32)
    const reference = { ...video, id: 'h3-r2v', task: 'reference-to-video', params: [...video.params, param('image', 'image', '')] } as unknown as RecipeSummary
    const form = { ...initialVideoForm(reference, 'both'), mode: 'reference' as const, prompt: 'x', reference: { ref, itemId: 'abc123', width: 512, height: 512 } }
    const parsed = parseBatchRequest(buildVideoRequest(reference, form, []).req)
    expect(parsed.settings.values.image).toBe(ref)
    expect(parsed.sourceItemId).toBe('abc123')
    // A photo from the phone has no gallery item.
    const photo = { ...form, reference: { ref, itemId: null, width: 512, height: 512 } }
    expect(parseBatchRequest(buildVideoRequest(reference, photo, []).req).sourceItemId).toBeUndefined()
  })

  it('needs a prompt, and a start frame in reference mode', () => {
    const form = initialVideoForm(video, 'both')
    expect(videoBlocker(form, video)).toMatch(/prompt/)
    expect(videoBlocker({ ...form, prompt: 'x' }, video)).toBeNull()
    expect(videoBlocker({ ...form, prompt: 'x', mode: 'reference' }, video)).toMatch(/start frame/)
    expect(videoBlocker(form, undefined)).toMatch(/not installed/)
  })
})

describe('keeping the last forms on the phone', () => {
  it('restores a Create form that went through JSON', () => {
    const form = { ...initialCreateForm(image, 'launcher:1'), count: 3, seedMode: 'fixed' as const, seed: 99 }
    form.values.prompt = 'saved'
    const back = restoreCreateForm(JSON.parse(JSON.stringify(form)), [image], [], 'both')
    expect(back).toMatchObject({ recipeId: image.id, count: 3, seed: 99, seedMode: 'fixed', gpu: 'launcher:1' })
    expect(back?.values.prompt).toBe('saved')
  })

  it('gives up on a form for a recipe that is gone, or junk', () => {
    const form = initialCreateForm(image, 'both')
    expect(restoreCreateForm(form, [], [], 'both')).toBeNull()
    expect(restoreCreateForm('junk', [image], [], 'both')).toBeNull()
    expect(restoreCreateForm(null, [image], [], 'both')).toBeNull()
  })

  it('repairs a damaged seed and count', () => {
    const form = { ...initialCreateForm(image, 'both'), seed: -5, count: 9999 }
    const back = restoreCreateForm(form, [image], [], 'both')
    expect(back?.seed).toBeGreaterThanOrEqual(0)
    expect(back?.seed).toBeLessThanOrEqual(MAX_SEED)
    expect(back?.count).toBe(MAX_BATCH)
    expect(sanitizeSeed('x', seq(0))).toBe(0)
    expect(sanitizeSeed(5)).toBe(5)
  })

  it('restores a Video form, and falls back to a fresh one on junk', () => {
    const form = { ...initialVideoForm(video, 'both'), prompt: 'kept', seedMode: 'fixed' as const, seed: 7 }
    const back = restoreVideoForm(JSON.parse(JSON.stringify(form)), [video], [], 'both')
    expect(back).toMatchObject({ prompt: 'kept', seed: 7, seedMode: 'fixed' })
    expect(restoreVideoForm(42, [video], [], 'both').prompt).toBe('')
  })

  it('restores frames and seconds together: they agree, whichever of them was damaged', () => {
    const saved = (seconds: unknown, frames: unknown) => restoreVideoForm({ seconds, frames }, [video], [], 'both')
    const agree = (f: { seconds: number; frames: number }) => expect(videoFrames(f.seconds)).toBe(f.frames)
    // Both fine.
    expect(saved(5, 124)).toMatchObject({ seconds: 5, frames: 124 })
    // They disagree: the frames (what is sent) win, the seconds follow them.
    const a = saved(10, 124)
    expect(a.frames).toBe(124)
    expect(a.seconds).toBeCloseTo(124 / 24)
    agree(a)
    // Only one of them saved.
    expect(saved(10, undefined)).toMatchObject({ seconds: 10, frames: videoFrames(10) })
    const b = saved('x', 243)
    expect(b.frames).toBe(243)
    agree(b)
    // A frame count off the 17 k + 5 steps, or out of range, is brought onto them.
    expect(saved(undefined, 100).frames).toBe(107)
    expect(saved(undefined, 5000).frames).toBe(362)
    expect(saved(100, undefined).seconds).toBe(15)
    for (const f of [saved(3, 7), saved(99, 1), saved(1.5, 40)]) agree(f)
    // Neither: the fresh form's own length.
    expect(saved(undefined, undefined)).toMatchObject({ seconds: 5, frames: videoFrames(5) })
  })
})
