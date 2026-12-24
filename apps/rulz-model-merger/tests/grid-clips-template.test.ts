// "Keep video clips": which clip a workflow makes, and the prompt that makes it as well. The prompt without the clip must stay
// inside the one with it node for node: that is what keeps the still image the same (CELLS_BUILT_ALIKE_SINCE in finish.ts).
import { describe, expect, it } from 'vitest'
import type { GridClipInfo, GridTemplateInfo } from '@shared/grid'
import { DEFAULT_RECIPE, type MergeRecipe } from '@shared/merge'
import { clipServerOf, rateLinkFits } from '../src/main/grid/clips'
import { buildGridPrompt, buildModelFilePrompt, inspectTemplate, type ClipNodes } from '../src/main/grid/template'
import { objectInfo, WORKFLOW } from './fixtures/twoGpu'
import { NEW_NODES, OLD_NODES, VIDEO_WORKFLOW, type Prompt } from './fixtures/videoComfy'

const recipe: MergeRecipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors' }
const flow = (over: Record<string, Prompt[string] | null>): Prompt => {
  const out = structuredClone(VIDEO_WORKFLOW)
  for (const [id, n] of Object.entries(over)) {
    if (n) out[id] = n
    else delete out[id]
  }
  return out
}
const look = (t: Prompt): GridTemplateInfo => {
  const info = inspectTemplate(t, 'v.json')
  expect(info.error).toBeNull()
  return info
}
const how = (over: Partial<ClipNodes> = {}): ClipNodes => ({ nested: true, even: true, prefix: 'rulz-clips/x', sound: true, fpsLink: false, ...over })
const both = (t: Prompt, over: Partial<ClipNodes> = {}): { plain: Prompt; clip: Prompt; only: Prompt } => {
  const info = look(t)
  const plain = buildGridPrompt(t, info, recipe, 'a dog', 7) as Prompt
  const clip = buildGridPrompt(t, info, recipe, 'a dog', 7, how(over)) as Prompt
  const only = Object.fromEntries(Object.entries(clip).filter(([id]) => !(id in plain)))
  // The still image is made by the very same nodes.
  expect(Object.fromEntries(Object.entries(clip).filter(([id]) => id in plain))).toEqual(plain)
  expect(plain['9']).toEqual({ class_type: 'PreviewImage', inputs: { images: ['8', 0] } })
  return { plain, clip, only }
}
const node = (class_type: string, inputs: Record<string, unknown>): Prompt[string] => ({ class_type, inputs })
const latent = (inputs: Record<string, unknown>): Prompt[string] => node('EmptyHunyuanLatentVideo', { width: 64, height: 64, batch_size: 1, ...inputs })

describe('what a workflow says about its clip', () => {
  const info = (over: Partial<GridClipInfo>): GridClipInfo => ({ frames: ['8', 0], fps: 24, fpsAssumed: false, audio: null, ...over })
  it.each<[string, Prompt, GridClipInfo]>([
    ['VHS_VideoCombine', flow({}), info({ fps: 16 })],
    ['VHS_VideoCombine with sound', flow({ '9': node('VHS_VideoCombine', { images: ['8', 0], frame_rate: 25, audio: ['20', 0] }), '20': node('LoadAudio', { audio: 'a.wav' }) }), info({ fps: 25, audio: ['20', 0] })],
    ['SaveWEBM', flow({ '9': node('SaveWEBM', { images: ['8', 0], fps: 12.5, codec: 'vp9', crf: 32, filename_prefix: 'x' }) }), info({ fps: 12.5 })],
    ['SaveAnimatedWEBP', flow({ '9': node('SaveAnimatedWEBP', { images: ['8', 0], fps: 6, lossless: true, quality: 80, method: 'default', filename_prefix: 'x' }) }), info({ fps: 6 })],
    [
      'SaveVideo behind CreateVideo, with sound',
      flow({ '9': node('SaveVideo', { video: ['21', 0], filename_prefix: 'x', format: 'auto', codec: 'auto' }), '21': node('CreateVideo', { images: ['8', 0], fps: 30, audio: ['20', 1] }), '20': node('VAEDecodeAudio', { samples: ['6', 0], vae: ['7', 0] }) }),
      info({ fps: 30, audio: ['20', 1] })
    ],
    ['a rate from a primitive', flow({ '9': node('VHS_VideoCombine', { images: ['8', 0], frame_rate: ['30', 0] }), '30': node('PrimitiveFloat', { value: 18 }) }), info({ fps: 18 })],
    ['a rate from a node that only holds a number', flow({ '9': node('SaveWEBM', { images: ['8', 0], fps: ['30', 0] }), '30': node('INTConstant', { value: 10 }) }), info({ fps: 10 })],
    ['a rate that is worked out', flow({ '9': node('SaveWEBM', { images: ['8', 0], fps: ['30', 0] }), '30': node('MathExpression', { value: 10, expression: 'a*2' }) }), info({ fpsAssumed: true, fpsLink: ['30', 0] })],
    ['a rate of 0 from a primitive', flow({ '9': node('SaveWEBM', { images: ['8', 0], fps: ['30', 0] }), '30': node('PrimitiveFloat', { value: 0 }) }), info({ fpsAssumed: true })],
    ['a rate link that leads nowhere', flow({ '9': node('SaveWEBM', { images: ['8', 0], fps: ['99', 0] }) }), info({ fpsAssumed: true })],
    ['no rate', flow({ '9': node('SaveAnimatedPNG', { images: ['8', 0] }) }), info({ fpsAssumed: true })],
    ['a rate CreateVideo does not take', flow({ '9': node('SaveWEBM', { images: ['8', 0], fps: 240 }) }), info({ fps: 120 })],
    ['a sound link that leads nowhere', flow({ '9': node('VHS_VideoCombine', { images: ['8', 0], frame_rate: 8, audio: ['99', 0] }) }), info({ fps: 8 })],
    ['a number of frames that is worked out', flow({ '5': latent({ length: ['31', 0] }), '31': node('MathExpression', { a: 1 }) }), info({ fps: 16 })]
  ])('%s', (_, t, expected) => {
    expect(look(t).clip).toEqual(expected)
  })

  it('has none for one frame, an image, or a video next to an image', () => {
    expect(look(flow({ '5': latent({ length: 1 }) })).clip).toBeUndefined()
    expect(look(flow({ '5': latent({ length: ['31', 0] }), '31': node('PrimitiveInt', { value: 1 }) })).clip).toBeUndefined()
    expect(look(flow({ '5': node('SVD_img2vid_Conditioning', { width: 64, height: 64, video_frames: 1 }) })).clip).toBeUndefined()
    expect(look(WORKFLOW as unknown as Prompt).clip).toBeUndefined()
    expect(look(flow({ '10': node('SaveImage', { images: ['8', 0] }) })).clip).toBeUndefined()
    // A length of something that is no picture says nothing.
    expect(look(flow({ '40': node('Trim', { length: 1 }), '6': node('KSampler', { ...VIDEO_WORKFLOW['6'].inputs, x: ['40', 0] }) })).clip).toBeDefined()
  })
})

describe('the prompt with a clip', () => {
  it('only adds the nodes that save an H.264 mp4 at the rate of the workflow', () => {
    expect(both(flow({})).only).toEqual({
      clip_even: node('ResizeImageMaskNode', { input: ['8', 0], resize_type: 'scale to multiple', 'resize_type.multiple': 2, scale_method: 'area' }),
      clip_make: node('CreateVideo', { images: ['clip_even', 0], fps: 16 }),
      clip_save: node('SaveVideo', { video: ['clip_make', 0], filename_prefix: 'rulz-clips/x', format: 'mp4', 'format.codec': 'h264' })
    })
    expect(both(flow({}), { nested: false, even: false }).only).toEqual({
      clip_make: node('CreateVideo', { images: ['8', 0], fps: 16 }),
      clip_save: node('SaveVideo', { video: ['clip_make', 0], filename_prefix: 'rulz-clips/x', format: 'mp4', codec: 'h264' })
    })
  })

  it('brings what only the sound needs, when sound is wanted, with the merge in place of the loader', () => {
    const t = flow({
      '9': node('SaveVideo', { video: ['21', 0] }),
      '21': node('CreateVideo', { images: ['8', 0], fps: 30, audio: ['20', 0] }),
      '20': node('VAEDecodeAudio', { samples: ['6', 0], vae: ['22', 0] }),
      '22': node('VAELoader', { vae_name: 'audio.safetensors' }),
      '23': node('PreviewAudio', { audio: ['20', 0] })
    })
    const { only } = both(t)
    expect(Object.keys(only).sort()).toEqual(['20', '22', 'clip_even', 'clip_make', 'clip_save'])
    expect(only.clip_make.inputs).toEqual({ images: ['clip_even', 0], fps: 30, audio: ['20', 0] })
    expect(Object.keys(both(t, { sound: false }).only)).toEqual(['clip_even', 'clip_make', 'clip_save'])
  })

  it('takes its rate from the link of the workflow when the server allows it, with what that needs', () => {
    const t = flow({ '9': node('VHS_VideoCombine', { images: ['8', 0], frame_rate: ['31', 2] }), '31': node('GetVideoComponents', { video: ['32', 0] }), '32': node('LoadVideo', { file: 'v.mp4' }) })
    const { only } = both(t, { fpsLink: true })
    expect(only.clip_make.inputs.fps).toEqual(['31', 2])
    expect(Object.keys(only).sort()).toEqual(['31', '32', 'clip_even', 'clip_make', 'clip_save'])
    expect(both(t).only.clip_make.inputs.fps).toBe(24)
    // A rate that is known stays the number it is.
    expect(both(flow({}), { fpsLink: true }).only.clip_make.inputs.fps).toBe(16)
  })

  it('finds free names', () => {
    const { only } = both(flow({ '3': node('CLIPTextEncode', { text: 'x', clip: ['clip_make', 0] }), clip_make: node('CLIPLoader', { clip_name: 'clip.safetensors' }) }))
    expect(Object.keys(only)).toEqual(['clip___even', 'clip___make', 'clip___save'])
  })

  it('works for model files too', () => {
    const info = look(flow({}))
    const plain = buildModelFilePrompt(VIDEO_WORKFLOW, info, 'c.safetensors', 'x', 1)
    const clip = buildModelFilePrompt(VIDEO_WORKFLOW, info, 'c.safetensors', 'x', 1, how())
    expect(clip).toMatchObject(plain)
    expect(Object.keys(clip)).toHaveLength(Object.keys(plain).length + 3)
  })

  it('is the plain prompt, byte for byte, when the workflow makes no clip', () => {
    for (const t of [WORKFLOW as unknown as Prompt, flow({ '5': latent({ length: 1 }) })]) {
      const info = look(t)
      expect(JSON.stringify(buildGridPrompt(t, info, recipe, 'x', 1, how()))).toBe(JSON.stringify(buildGridPrompt(t, info, recipe, 'x', 1)))
    }
  })
})

describe('what a server can do', () => {
  const info = (nodes: Record<string, unknown>): Record<string, unknown> => ({ ...objectInfo(), ...nodes })
  it('takes both ways ComfyUI has asked for the codec', () => {
    expect(clipServerOf(info(OLD_NODES))).toEqual({ nested: false, even: false })
    expect(clipServerOf(info(NEW_NODES))).toEqual({ nested: true, even: true })
    // Lists as older servers write them.
    const { video, filename_prefix } = OLD_NODES.SaveVideo.input.required
    expect(clipServerOf(info({ ...OLD_NODES, SaveVideo: { input: { required: { video, filename_prefix, format: [['auto', 'mp4'], {}], codec: [['h264'], {}] } } } }))).toEqual({ nested: false, even: false })
  })

  it('takes the link of the frame rate only for one number with decimals', () => {
    const t = flow({ '31': node('Rate', {}) })
    const fits = (rate: unknown, link: [string, number] = ['31', 1]): boolean => rateLinkFits(info({ Rate: rate }), t, link)
    expect(fits({ output: ['IMAGE', 'FLOAT'], output_is_list: [true, false] })).toBe(true)
    expect(fits({ output: ['IMAGE', 'FLOAT'] })).toBe(true)
    for (const bad of [undefined, null, {}, { output: 'FLOAT' }, { output: ['FLOAT', 'INT'] }, { output: ['IMAGE', '*'] }, { output: ['FLOAT'] }, { output: ['IMAGE', 'FLOAT'], output_is_list: [false, true] }]) expect(fits(bad), JSON.stringify(bad)).toBe(false)
    expect(fits({ output: ['FLOAT', 'FLOAT'] }, ['77', 1])).toBe(false)
    expect(rateLinkFits(info({}), t, undefined)).toBe(false)
  })

  it('says no when a node, mp4 or h264 is missing, or the list is odd', () => {
    const save = (format: unknown, codec?: unknown): unknown => ({ input: { required: { video: ['VIDEO'], format, codec } } })
    const { SaveVideo: _s, ...noSave } = OLD_NODES
    const { CreateVideo: _c, ...noCreate } = OLD_NODES
    for (const nodes of [
      {},
      noSave,
      noCreate,
      { ...OLD_NODES, SaveVideo: save([['auto', 'webm']], [['h264']]) },
      { ...OLD_NODES, SaveVideo: save([['mp4']], [['av1']]) },
      { ...NEW_NODES, SaveVideo: save(['COMFY_DYNAMICCOMBO_V3', { options: [{ key: 'mp4', inputs: { required: {} } }] }]) },
      { ...NEW_NODES, SaveVideo: save(['COMFY_DYNAMICCOMBO_V3', { options: 'x' }]) },
      { ...NEW_NODES, SaveVideo: null },
      { ...NEW_NODES, SaveVideo: 'x' }
    ]) {
      expect(clipServerOf(info(nodes)), JSON.stringify(nodes)).toBeNull()
    }
  })
})
