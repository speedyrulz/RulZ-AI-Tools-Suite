import type { StudioApi } from '@shared/ipc'
import type { JobsChange } from '@shared/jobsFeed'
import { PHONE_DEFAULT_PORT, PHONE_LINK_SCHEME, type PhonePairing, type PhoneStatus } from '@shared/phone'
import { ALREADY_UPSCALED, DEFAULT_HOW, type ClipUpscale, type ClipUpscaleSettings, type UpscalerState } from '@shared/clipUpscale'
import { madeSize } from '../lib/clipUpscale'
import type { LikenessRecord, Person, ScorerState } from '@shared/likeness'
import type { RentalState } from '@shared/rental'
import type { DatasetFolder, DatasetPreview, DatasetRequest } from '@shared/datasetExport'
import { EXTEND_DEFAULT_FRAMES, EXTEND_MIN_FRAMES, extendedFrames, extendProblem, isVideoTask } from '@shared/video'
import { isRentalId, rentalAlive } from '../lib/rental'
import { createFakeRental, type FakeRentalControls, type RentalScenario } from './fakeRental'
import type { Look } from '@shared/looks'
import type { SendArrival } from '@shared/sendTo'
import { reasonCounts, type ExtendPreview, type RenderReason } from '@shared/testExtend'
import { cleanLines, wildcardLinesProblem, wildcardNameProblem, type WildcardList } from '@shared/wildcards'
import {
  EMPTY_WORKFLOW_LAYOUT,
  WORKFLOW_COUNT_MAX,
  WORKFLOW_FAMILY,
  WORKFLOW_RECIPE_ID,
  type WorkflowField,
  type WorkflowForm,
  type WorkflowLayout,
  type WorkflowListEntry,
  type WorkflowOpenResult,
  type WorkflowRunRequest,
  type WorkflowValue
} from '@shared/workflows'
import type { GalleryQuery } from '@shared/gallery'
import type { LoraEntry } from '@shared/loraFiles'
import type { NotificationPage, NotificationSettings } from '@shared/notifications'
import {
  MAX_SEED,
  type BatchRequest,
  type ClipInfo,
  type ClipUpscaleHow,
  type HandoffTargets,
  type InputInfo,
  type Job,
  type JobSettings,
  type LibraryItem,
  type LibraryPage,
  type LoraInfo,
  type ParamKey,
  type PreviewFrame,
  type PromptHelperRequest,
  type PromptHelperResult,
  type PromptHelperStatus,
  type PromptPattern,
  type PromptSet,
  type RecipeCheck,
  type RecipeParam,
  type RecipeSummary,
  type ServerConfig,
  type ServerStatus,
  type StudioSettings,
  type CheckpointGroup,
  type TestAxis,
  type TestRun,
  type TestSpec,
  type TestStatus,
  TEST_MAX_CELLS,
  INPUT_MAX_SIDE
} from '@shared/types'

// A complete fake StudioApi with made-up data. Used by the tests, and installed by main.tsx when the page opens in a
// plain browser (no preload). Every file name here is invented.

const NOW = Date.UTC(2026, 11, 10, 12, 0, 0)

// ---------------------------------------------------------------------------------------------
// Canned data
// ---------------------------------------------------------------------------------------------
const SERVERS: ServerConfig[] = [
  { id: 'launcher:test-5060', name: '5060 Ti (:8188)', url: 'http://127.0.0.1:8188', source: 'launcher', enabled: true },
  { id: 'launcher:test-4060', name: '4060 Ti (:8189)', url: 'http://127.0.0.1:8189', source: 'launcher', enabled: true }
]

function statusFor(id: string, gpuName: string, vramTotal: number, vramFree: number, extra: Partial<ServerStatus> = {}): ServerStatus {
  return {
    id,
    online: true,
    checkedAt: NOW,
    comfyVersion: '0.48.0',
    gpuName,
    vramTotalMiB: vramTotal,
    vramFreeMiB: vramFree,
    ramTotalGiB: 78.5,
    ramFreeGiB: 55.2,
    queueRunning: 0,
    queuePending: 0,
    studioRunning: 0,
    studioPending: 0,
    otherJobs: 0,
    ...extra
  }
}

function param(key: ParamKey, label: string, kind: RecipeParam['kind'], def: string | number, extra: Partial<RecipeParam> = {}): RecipeParam {
  return { key, label, kind, targets: [], default: def, ...extra }
}

const SIZE_PARAMS = [
  param('width', 'Width', 'int', 1024, { min: 256, max: 2048, step: 16 }),
  param('height', 'Height', 'int', 1024, { min: 256, max: 2048, step: 16 })
]

function commonParams(steps: number, guidance: number, sampler: string, scheduler: string): RecipeParam[] {
  return [
    param('prompt', 'Prompt', 'text', ''),
    param('negative', 'Negative prompt', 'text', ''),
    param('seed', 'Seed', 'seed', 0),
    param('steps', 'Steps', 'int', steps, { min: 1, max: 100, step: 1, advanced: true }),
    param('guidance', 'Guidance', 'float', guidance, { min: 0, max: 20, step: 0.1, advanced: true }),
    param('sampler', 'Sampler', 'choice', sampler, { advanced: true }),
    param('scheduler', 'Scheduler', 'choice', scheduler, { advanced: true }),
    ...SIZE_PARAMS
  ]
}

const SLOTS = [
  { slot: 'diffusion', label: 'Diffusion model', target: { node: '1', input: 'unet_name' }, folder: 'diffusion_models' as const },
  { slot: 'textEncoder', label: 'Text encoder', target: { node: '2', input: 'clip_name' }, folder: 'text_encoders' as const },
  { slot: 'vae', label: 'VAE', target: { node: '3', input: 'vae_name' }, folder: 'vae' as const }
]

export const FAKE_RECIPES: RecipeSummary[] = [
  {
    id: 'krea2-turbo-t2i',
    version: 1,
    family: 'krea2',
    label: 'Krea 2 Turbo',
    task: 'text-to-image',
    promptStyle: 'Krea 2 reads natural sentences: subject, setting, light and mood.',
    params: commonParams(8, 1, 'euler', 'simple'),
    modelSlots: SLOTS,
    variants: [
      {
        id: 'int8',
        label: 'int8',
        models: { diffusion: 'krea2/example-krea2-turbo-int8.safetensors', textEncoder: 'example-krea2-te.safetensors', vae: 'example-krea2-vae.safetensors' },
        defaults: {},
        ramGiB: 17,
        vramMiB: 12800,
        hide: ['negative', 'guidance']
      },
      {
        id: 'nvfp4',
        label: 'nvfp4 (RTX 50 series)',
        models: { diffusion: 'krea2/example-krea2-turbo-nvfp4.safetensors', textEncoder: 'example-krea2-te.safetensors', vae: 'example-krea2-vae.safetensors' },
        defaults: {},
        ramGiB: 10,
        vramMiB: 8000,
        prefersNvfp4: true,
        hide: ['negative', 'guidance']
      }
    ],
    sizes: [[1024, 1024], [832, 1216], [1216, 832]]
  },
  {
    id: 'qwen21-base-t2i',
    version: 1,
    family: 'qwen-image-2.1',
    label: 'Qwen-Image 2.1 Base',
    task: 'text-to-image',
    params: commonParams(30, 4, 'euler', 'simple'),
    modelSlots: SLOTS,
    variants: [
      {
        id: 'bf16',
        label: 'bf16',
        models: { diffusion: 'qwen21/example-qwen21-base.safetensors', textEncoder: 'example-qwen21-te.safetensors', vae: 'example-qwen21-vae.safetensors' },
        defaults: {},
        ramGiB: 24,
        vramMiB: 14000
      }
    ],
    sizes: [[1328, 1328], [1104, 1472], [1472, 1104]]
  },
  {
    id: 'qwen21-turbo-t2i',
    version: 1,
    family: 'qwen-image-2.1',
    label: 'Qwen-Image 2.1 Turbo',
    task: 'text-to-image',
    params: commonParams(8, 1, 'euler', 'simple'),
    modelSlots: SLOTS,
    variants: [
      {
        id: 'turbo',
        label: 'Turbo',
        models: { diffusion: 'qwen21/example-qwen21-turbo.safetensors', textEncoder: 'example-qwen21-te.safetensors', vae: 'example-qwen21-vae.safetensors' },
        defaults: {},
        ramGiB: 24,
        vramMiB: 14000,
        hide: ['negative', 'guidance']
      }
    ],
    sizes: [[1328, 1328], [1104, 1472], [1472, 1104]]
  },
  {
    id: 'minimax-h3-image-t2i',
    version: 1,
    family: 'minimax-h3-image',
    label: 'MiniMax H3 Image',
    task: 'text-to-image',
    params: commonParams(20, 3.5, 'euler', 'simple'),
    modelSlots: SLOTS,
    variants: [
      {
        id: 'base',
        label: 'Base',
        models: { diffusion: 'h3image/example-h3-image.safetensors', textEncoder: 'example-h3-te.safetensors', vae: 'example-h3-vae.safetensors' },
        defaults: {},
        ramGiB: 20,
        vramMiB: 13000
      },
      {
        id: 'turbo',
        label: 'Turbo',
        models: { diffusion: 'h3image/example-h3-image-turbo.safetensors', textEncoder: 'example-h3-te.safetensors', vae: 'example-h3-vae.safetensors' },
        defaults: { steps: 8, guidance: 1 },
        ramGiB: 20,
        vramMiB: 13000,
        hide: ['negative']
      }
    ],
    sizes: [[1024, 1024], [896, 1152], [1152, 896]]
  }
]

// M3: one edit recipe per task (made-up ids and files, like the rest of this file).
function editParams(kind: 'i2i' | 'inpaint' | 'upscale' | 'edit', steps: number): RecipeParam[] {
  const common = [param('prompt', 'Prompt', 'text', ''), param('seed', 'Seed', 'seed', 0), param('steps', 'Steps', 'int', steps, { min: 1, max: 100, step: 1, advanced: true })]
  const image = param('image', 'Picture', 'image', '')
  const size = [param('width', 'Width', 'int', 1024, { min: 256, max: 4096, step: 16 }), param('height', 'Height', 'int', 1024, { min: 256, max: 4096, step: 16 })]
  if (kind === 'i2i') return [...common, param('negative', 'Negative prompt', 'text', ''), image, param('denoise', 'Denoise', 'float', 0.7, { min: 0.05, max: 1, step: 0.05 }), ...size]
  if (kind === 'inpaint')
    return [
      ...common,
      image,
      param('mask', 'Mask', 'mask', ''),
      param('denoise', 'Denoise', 'float', 1, { min: 0.05, max: 1, step: 0.05 }),
      param('maskGrow', 'Grow the mask', 'int', 8, { min: 0, max: 64, step: 1 }),
      param('maskBlend', 'Soft edge', 'int', 32, { min: 0, max: 128, step: 1 })
    ]
  if (kind === 'upscale') {
    const big = [param('width', 'Width', 'int', 1024, { min: 64, max: INPUT_MAX_SIDE, step: 16 }), param('height', 'Height', 'int', 1024, { min: 64, max: INPUT_MAX_SIDE, step: 16 })]
    return [...common, image, param('denoise', 'Denoise', 'float', 0.3, { min: 0.05, max: 1, step: 0.05 }), ...big]
  }
  return [...common, image, ...size]
}

function editRecipe(id: string, base: RecipeSummary, kind: 'i2i' | 'inpaint' | 'upscale' | 'edit', extra: Partial<RecipeSummary> = {}): RecipeSummary {
  const task = kind === 'i2i' ? 'image-to-image' : kind === 'inpaint' ? 'inpaint' : kind === 'upscale' ? 'upscale' : 'edit'
  const names = { i2i: 'image to image', inpaint: 'inpaint', upscale: 'upscale', edit: 'edit' }
  return {
    ...structuredClone(base),
    id,
    task,
    label: `${base.label} ${names[kind]}`,
    params: editParams(kind, base.params.find((p) => p.key === 'steps')?.default as number),
    ...extra
  }
}

const UPSCALE_MODEL_RECIPE: RecipeSummary = {
  id: 'upscale-model',
  version: 1,
  family: 'upscale-model',
  label: 'Upscale model only',
  task: 'upscale',
  params: [
    param('image', 'Picture', 'image', ''),
    param('width', 'Width', 'int', 2048, { min: 256, max: INPUT_MAX_SIDE, step: 16 }),
    param('height', 'Height', 'int', 2048, { min: 256, max: INPUT_MAX_SIDE, step: 16 })
  ],
  modelSlots: [{ slot: 'upscaler', label: 'Upscale model', target: { node: '1', input: 'model_name' }, folder: 'upscale_models' }],
  variants: [{ id: 'default', label: 'Default', models: { upscaler: 'example-upscaler-4x.pth' }, defaults: {}, ramGiB: 2, vramMiB: 2000 }],
  sizes: []
}

export const FAKE_LORAS: LoraInfo[] = [
  { file: 'krea2/example_style.safetensors', family: 'krea2', familySource: 'folder', adapter: 'lora', triggers: ['examplestyle'], triggerSource: 'studio', sizeBytes: 150_000_000 },
  { file: 'krea2/example_detail.safetensors', family: 'krea2', familySource: 'notes', adapter: 'lokr', triggers: [], triggerSource: 'none', sizeBytes: 60_000_000 },
  { file: 'qwen21/example_person.safetensors', family: 'qwen-image-2.1', familySource: 'notes', adapter: 'lora', triggers: ['examplewoman', 'portrait photo'], triggerSource: 'notes', sizeBytes: 220_000_000 },
  { file: 'qwen21/example_combined.safetensors', family: 'qwen-image-2.1', familySource: 'layers', adapter: 'rulz-combined', triggers: ['examplecombo'], triggerSource: 'studio', sizeBytes: 310_000_000 },
  { file: 'h3image/example_h3.safetensors', family: 'minimax-h3-image', familySource: 'notes', adapter: 'lora', triggers: ['exampleh3'], triggerSource: 'studio', sizeBytes: 180_000_000 },
  { file: 'misc/example_unknown.safetensors', familySource: 'unknown', adapter: 'unknown', triggers: [], triggerSource: 'none', sizeBytes: 90_000_000 }
]

/** M4: one video LoRA, and the Pika adapter file that lives in the same folder (the Video page must not offer it). */
const VIDEO_LORAS: LoraInfo[] = [
  { file: 'h3video/example_motion.safetensors', family: 'minimax-h3-video', familySource: 'notes', adapter: 'lora', triggers: ['examplemotion'], triggerSource: 'studio', sizeBytes: 120_000_000 },
  { file: 'h3video/example-pika-h3-flex.safetensors', family: 'minimax-h3-video', familySource: 'folder', adapter: 'lora', triggers: [], triggerSource: 'none', sizeBytes: 400_000_000 }
]

/** Saved steps of two training runs and one of unknown family, for the Test page's checkpoint compare. */
const CHECKPOINT_LORAS: LoraInfo[] = [
  ...[500, 1000, 1500, 2000].map((n): LoraInfo => ({ file: `krea2/example-run-a_${String(n).padStart(6, '0')}.safetensors`, family: 'krea2', familySource: 'notes', adapter: 'lora', triggers: ['examplerun'], triggerSource: 'studio', sizeBytes: 150_000_000 })),
  ...[800, 1600, 2400].map((n): LoraInfo => ({ file: `qwen21/example-run-b_${String(n).padStart(6, '0')}.safetensors`, family: 'qwen-image-2.1', familySource: 'notes', adapter: 'lora', triggers: [], triggerSource: 'none', sizeBytes: 220_000_000 })),
  ...[100, 200].map((n): LoraInfo => ({ file: `misc/example-run-c_${String(n).padStart(4, '0')}.safetensors`, familySource: 'unknown', adapter: 'unknown', triggers: [], triggerSource: 'none', sizeBytes: 90_000_000 }))
]

const FILES: Record<string, string[]> = {
  diffusion_models: [
    'krea2/example-krea2-turbo-int8.safetensors',
    'krea2/example-krea2-turbo-nvfp4.safetensors',
    'qwen21/example-qwen21-base.safetensors',
    'qwen21/example-qwen21-turbo.safetensors',
    'h3image/example-h3-image.safetensors',
    'h3image/example-h3-image-turbo.safetensors',
    'h3video/example-h3-video.safetensors'
  ],
  text_encoders: ['example-krea2-te.safetensors', 'example-qwen21-te.safetensors', 'example-h3-te.safetensors'],
  vae: ['example-krea2-vae.safetensors', 'example-qwen21-vae.safetensors', 'example-h3-vae.safetensors', 'example-h3-video-vae.safetensors', 'example-h3-audio-vae.safetensors'],
  loras: FAKE_LORAS.map((l) => l.file),
  upscale_models: ['example-upscaler-4x.pth']
}

const DEFAULT_SETTINGS: StudioSettings = {
  theme: 'dark',
  libraryDir: 'D:\\Example\\RulZ Studio',
  clientId: 'test-client',
  manualServers: [],
  disabledServerIds: [],
  ramMarginGiB: 12,
  defaultGpu: 'both',
  promptHelper: { url: 'http://127.0.0.1:1234', model: '' }
}

// ---------------------------------------------------------------------------------------------
// Pictures: small SVGs as data URLs, so the page needs no files
// ---------------------------------------------------------------------------------------------
function hueOf(text: string): number {
  let h = 0
  for (const c of text) h = (h * 31 + c.charCodeAt(0)) % 360
  return h
}

export function svgDataUrl(label: string, w = 256, h = 256): string {
  const hue = hueOf(label)
  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">` +
    `<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="hsl(${hue},55%,35%)"/>` +
    `<stop offset="1" stop-color="hsl(${(hue + 60) % 360},60%,18%)"/></linearGradient></defs>` +
    `<rect width="100%" height="100%" fill="url(#g)"/>` +
    `<text x="50%" y="50%" fill="white" fill-opacity="0.7" font-family="sans-serif" font-size="${Math.round(w / 14)}" text-anchor="middle">${label}</text></svg>`
  return `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`
}

// ---------------------------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------------------------
// (the edit recipes are added below, after sampleSettings is defined, so the sample items above keep their places)
export function sampleSettings(recipe: RecipeSummary, seed: number, prompt: string, loras: JobSettings['loras'] = []): JobSettings {
  const variant = recipe.variants[0]
  const values: JobSettings['values'] = { prompt, seed, width: recipe.sizes[0][0], height: recipe.sizes[0][1] }
  for (const p of recipe.params) {
    if (p.key === 'prompt' || p.key === 'seed' || p.key === 'width' || p.key === 'height') continue
    if (variant.hide?.includes(p.key)) continue
    values[p.key] = variant.defaults[p.key] ?? p.default
  }
  return { recipeId: recipe.id, recipeVersion: recipe.version, variantId: variant.id, values, models: { ...variant.models }, loras }
}

FAKE_RECIPES.push(
  editRecipe('krea2-turbo-i2i', FAKE_RECIPES[0], 'i2i'),
  editRecipe('krea2-turbo-inpaint', FAKE_RECIPES[0], 'inpaint'),
  editRecipe('krea2-turbo-upscale', FAKE_RECIPES[0], 'upscale'),
  editRecipe('qwen21-base-i2i', FAKE_RECIPES[1], 'i2i'),
  editRecipe('qwen21-turbo-i2i', FAKE_RECIPES[2], 'i2i'),
  editRecipe('qwen21-turbo-edit', FAKE_RECIPES[2], 'edit'),
  editRecipe('minimax-h3-image-i2i', FAKE_RECIPES[3], 'i2i', { untested: true }),
  UPSCALE_MODEL_RECIPE
)

// M4: the two MiniMax H3 video recipes (made-up files, like the rest of this file).
const VIDEO_KNOTS = '1000, 750, 500, 250, 100, 40, 0'
const VIDEO_SLOTS: RecipeSummary['modelSlots'] = [
  { slot: 'diffusion', label: 'Diffusion model', target: { node: '1', input: 'unet_name' }, folder: 'diffusion_models' },
  { slot: 'textEncoder', label: 'Text encoder', target: { node: '2', input: 'clip_name' }, folder: 'text_encoders' },
  { slot: 'vae', label: 'VAE', target: { node: '3', input: 'vae_name' }, folder: 'vae' },
  { slot: 'audioVae', label: 'Audio VAE', target: { node: '4', input: 'vae_name' }, folder: 'vae', filter: 'audio' },
  { slot: 'adapter', label: 'Adapter file', target: { node: '5', input: 'lora_name' }, folder: 'loras', filter: 'pika' }
]

function videoRecipe(id: string, task: 'text-to-video' | 'reference-to-video' | 'extend-video', label: string): RecipeSummary {
  return {
    id,
    version: 1,
    family: 'minimax-h3-video',
    label,
    task,
    params: [
      param('prompt', 'Prompt', 'text', ''),
      param('seed', 'Seed', 'seed', 0),
      param('width', 'Width', 'int', 1024, { min: 256, max: 1536, step: 32 }),
      param('height', 'Height', 'int', 576, { min: 256, max: 1536, step: 32 }),
      task === 'extend-video' ? param('length', 'Length (frames)', 'int', EXTEND_DEFAULT_FRAMES, { min: EXTEND_MIN_FRAMES, max: 362, step: 17 }) : param('length', 'Length (frames)', 'int', 124, { min: 22, max: 362, step: 17 }),
      param('knots', 'Knots', 'text', VIDEO_KNOTS, { advanced: true }),
      ...(task === 'reference-to-video' ? [param('image', 'Reference picture', 'image', '')] : []),
      ...(task === 'extend-video' ? [param('clip', 'Clip to extend', 'video', '')] : [])
    ],
    modelSlots: VIDEO_SLOTS,
    variants: [
      {
        id: 'default',
        label: 'Pruned (int8), RTX 50',
        models: {
          diffusion: 'h3video/example-h3-video.safetensors',
          textEncoder: 'example-h3-te.safetensors',
          vae: 'example-h3-video-vae.safetensors',
          audioVae: 'example-h3-audio-vae.safetensors',
          adapter: 'h3video/example-pika-h3-flex.safetensors'
        },
        defaults: {},
        ramGiB: 40,
        vramMiB: 14336,
        prefersNvfp4: true,
        requiresRtx50: true
      }
    ],
    sizes: [
      [1024, 576],
      [768, 448],
      [576, 1024]
    ]
  }
}

export const FAKE_VIDEO_RECIPES: RecipeSummary[] = [
  videoRecipe('minimax-h3-video-t2v', 'text-to-video', 'MiniMax H3 video, text'),
  videoRecipe('minimax-h3-video-r2v', 'reference-to-video', 'MiniMax H3 video, reference picture')
]
FAKE_RECIPES.push(...FAKE_VIDEO_RECIPES)

/** The extend recipe: added by createFakeStudio({ withVideo: true }) only, so the pages that count recipes keep their numbers. */
export const FAKE_EXTEND_RECIPE: RecipeSummary = videoRecipe('minimax-h3-video-extend', 'extend-video', 'MiniMax H3 video (extend a clip)')

/** The stored clip an extension of `item` goes on from (what the real clipFromItem copies into the input store). */
export function fakeClipInfo(item: LibraryItem): ClipInfo {
  return {
    ref: `clip:${fakeRef(`clip:${item.id}`).slice('input:'.length)}`,
    width: item.width,
    height: item.height,
    frames: item.video?.frames ?? 0,
    joins: [...(item.clip?.joins ?? [])],
    bytes: 4_000_000
  }
}

/** A clip that was extended once (124 + 141 - 39 = 226 frames), filed as a new item from the finished clip of makeVideoItem(). */
export function makeExtendedVideoItem(): LibraryItem {
  const source = makeVideoItem()
  const info = fakeClipInfo(source)
  const base = makeItem(8, FAKE_EXTEND_RECIPE, SERVERS[0], 'the sailor reaches the end of the wall and the gulls take off, waves and wind')
  const frames = extendedFrames(info.frames, EXTEND_DEFAULT_FRAMES)
  return {
    ...base,
    id: '20261210-120008-ab8c-1',
    file: 'D:\\Example\\RulZ Studio\\20261210-120008-ab8c-1.mp4',
    sidecar: 'D:\\Example\\RulZ Studio\\20261210-120008-ab8c-1.json',
    kind: 'video',
    video: { fps: 24, frames, durationS: frames / 24 },
    clip: { joins: [info.frames] },
    sourceItemId: source.id,
    settings: { ...base.settings, values: { ...base.settings.values, length: EXTEND_DEFAULT_FRAMES, knots: VIDEO_KNOTS, clip: info.ref }, models: { ...base.settings.models } }
  }
}

/** The clip of makeVideoItem() (or another one) after RulZ Video Upscaler made it larger. */
export function makeUpscaledItem(source: LibraryItem = makeVideoItem(), how: ClipUpscaleHow = DEFAULT_HOW): LibraryItem {
  const id = source.id.replace(/-1$/, '') + `-up-${how.size}-${how.speed}-1`
  return {
    ...structuredClone(source),
    id,
    file: `D:\\Example\\RulZ Studio\\${id}.mp4`,
    sidecar: `D:\\Example\\RulZ Studio\\${id}.json`,
    ...madeSize(source, how.size),
    createdAt: source.createdAt + 60_000,
    sourceItemId: source.id,
    upscaled: { ...how },
    recipeLabel: `${source.recipeLabel} (upscaled)`,
    timings: {},
    rating: 0,
    tags: [...source.tags, 'upscaled']
  }
}

/** Clips to look at on the Queue page: one runs, one waits, the others ended in every way. Newest first. */
export function sampleClipUpscales(): ClipUpscale[] {
  const clip = makeVideoItem()
  const entry = (n: number, patch: Partial<ClipUpscale>): ClipUpscale => ({
    id: `up-${n}`,
    itemId: `example-clip-${n}`,
    title: 'a sailor walks along a harbour wall at dusk, gulls overhead',
    how: { ...DEFAULT_HOW },
    state: 'waiting',
    auto: false,
    addedAt: NOW - n * 60_000,
    ...patch
  })
  return [
    entry(1, { title: 'a paper boat drifts across a pond in the rain', auto: true, doing: 'Waiting for its turn' }),
    entry(2, { itemId: clip.id, how: { size: '2k', speed: 'full' }, state: 'running', startedAt: NOW, doing: 'Upscaling shot 2 of 3', progress: 0.42, left: 8100 }),
    entry(3, { title: 'a market street at night, neon signs in the puddles', state: 'failed', error: 'The graphics card ran out of memory.', finishedAt: NOW }),
    entry(4, { title: '', state: 'cancelled', finishedAt: NOW }),
    entry(5, { itemId: clip.id, state: 'done', finishedAt: NOW, resultId: makeUpscaledItem(clip).id })
  ]
}

/** A finished 5 second clip for the Gallery (the fake has no real mp4; the tile and player are drawn all the same). */
export function makeVideoItem(): LibraryItem {
  const recipe = FAKE_VIDEO_RECIPES[0]
  const base = makeItem(7, recipe, SERVERS[0], 'a sailor walks along a harbour wall at dusk, gulls overhead')
  return {
    ...base,
    id: '20261210-120007-ab7c-1',
    file: 'D:\\Example\\RulZ Studio\\20261210-120007-ab7c-1.mp4',
    sidecar: 'D:\\Example\\RulZ Studio\\20261210-120007-ab7c-1.json',
    kind: 'video',
    video: { fps: 24, frames: 124, durationS: 124 / 24 },
    settings: { ...base.settings, values: { ...base.settings.values, length: 124, knots: VIDEO_KNOTS }, models: { ...base.settings.models } }
  }
}

function makeItem(i: number, recipe: RecipeSummary, server: ServerConfig, prompt: string, extra: Partial<LibraryItem> = {}): LibraryItem {
  const jobId = `20261210-1200${String(i).padStart(2, '0')}-ab${i}c`
  const settings = sampleSettings(recipe, 1000 + i, prompt, i % 2 ? [{ file: 'qwen21/example_person.safetensors', strength: 0.8, triggers: ['examplewoman'] }] : [])
  return {
    id: `${jobId}-1`,
    file: `D:\\Example\\RulZ Studio\\${jobId}-1.png`,
    sidecar: `D:\\Example\\RulZ Studio\\${jobId}-1.json`,
    kind: 'image',
    width: Number(settings.values.width),
    height: Number(settings.values.height),
    createdAt: NOW - i * 3600_000,
    jobId,
    batchId: `batch-${Math.ceil(i / 2)}`,
    promptId: `prompt-${i}`,
    settings,
    sentPrompt: i % 2 ? `examplewoman, ${prompt}` : prompt,
    family: recipe.family,
    recipeLabel: recipe.label,
    server: { id: server.id, name: server.name, url: server.url, gpuName: server.name.split(' (')[0] },
    timings: { queuedAt: NOW - i * 3600_000, startedAt: NOW - i * 3600_000 + 1500, finishedAt: NOW - i * 3600_000 + 25_000, execS: 23.5 },
    rating: i % 3,
    tags: i % 2 ? ['test'] : [],
    apiPrompt: {},
    ...extra
  }
}

function sampleItems(): LibraryItem[] {
  const [krea, qwenBase, qwenTurbo, h3] = FAKE_RECIPES
  return [
    makeItem(1, krea, SERVERS[0], 'a lighthouse on a cliff at dusk, long exposure'),
    makeItem(2, qwenBase, SERVERS[1], 'a small workshop full of clocks, warm light'),
    makeItem(3, qwenTurbo, SERVERS[0], 'portrait of a sailor, soft window light', { rating: 4, tags: ['portrait', 'keeper'] }),
    makeItem(4, h3, SERVERS[1], 'a market street in the rain, neon signs'),
    makeItem(5, krea, SERVERS[0], 'macro photo of a dewdrop on a leaf', { rating: 5, tags: ['keeper'] }),
    makeItem(6, qwenBase, SERVERS[0], 'a paper boat on a pond, overhead view')
  ]
}

function sampleJobs(): Job[] {
  const recipe = FAKE_RECIPES[0]
  const base = (index: number, patch: Partial<Job>): Job => ({
    id: `20261210-120900-live${index}`,
    batchId: 'batch-live',
    index,
    settings: sampleSettings(recipe, 777 + index, 'a lighthouse on a cliff at dusk'),
    sentPrompt: 'a lighthouse on a cliff at dusk',
    state: 'queued',
    createdAt: NOW + index,
    resultIds: [],
    ...patch
  })
  return [
    base(0, { state: 'running', serverId: SERVERS[0].id, startedAt: NOW, queuedAt: NOW, progress: { value: 12, max: 20 } }),
    base(1, { state: 'queued', serverId: SERVERS[1].id, queuedAt: NOW }),
    base(2, { state: 'waiting', waitReason: 'Waiting: 4060 Ti (:8189) needs 50.4 GiB free RAM, has 42.7', canFreeMemory: '4060 Ti (:8189)' })
  ]
}

// ---------------------------------------------------------------------------------------------
// The fake
// ---------------------------------------------------------------------------------------------
export interface FakeState {
  servers: ServerConfig[]
  statuses: ServerStatus[]
  recipes: RecipeSummary[]
  loras: LoraEntry[]
  files: Record<string, string[]>
  jobs: Job[]
  items: LibraryItem[]
  settings: StudioSettings
  targets: HandoffTargets
  /** serverId -> files that server lacks (makes recipes.check fail for it). */
  missing: Record<string, { folder: string; file: string }[]>
  submitted: BatchRequest[]
  queries: GalleryQuery[]
  trashed: string[]
  calls: string[]
  tests: TestStatus[]
  promptSets: PromptSet[]
  /** Grid pictures saved by tests.saveGrid, by test id. */
  savedGrids: Record<string, Uint8Array>
  /** M3: the input store, by ref. */
  inputs: Record<string, InputInfo>
  /** Stored clips (extend), by ref. Delete an entry to make the file "gone". */
  clips: Record<string, ClipInfo>
  /** What the next inputs.pickFile() returns (null = the dialog was cancelled). */
  nextPick: InputInfo | null
  /** M5: batches sent by queue.submitList. */
  submittedLists: { jobs: { settings: JobSettings; promptPattern?: PromptPattern }[]; gpu: string; sourceItemId?: string }[]
  /** Saved looks and wildcard lists (the window's own calls; the order of ids follows the saves). */
  looks: Look[]
  wildcardLists: WildcardList[]
  /** M5: the prompt helper. `answer` makes the prompts of a request (or throws a sentence); `hold` keeps requests
   *  waiting until released (to see the spinner and Cancel); `requests` lists what was asked. */
  helper: {
    status: PromptHelperStatus
    answer: (req: PromptHelperRequest) => string[]
    error: string | null
    hold: boolean
    requests: PromptHelperRequest[]
    waiting: { req: PromptHelperRequest; release: () => void; cancel: () => void }[]
  }
  /** Phone access: on/off, port, the connected phones (made up), and the pairing code. */
  phone: PhoneStatus
  phoneToken: string
  /** "Send to": what the main process holds for the window (sendTo.pending), what the window finished (sendTo.done), the
   *  servers its fresh LoRA reads asked (undefined: no server given), and the LoRAs only a fresh read lists (a file that
   *  was copied to the server since the cached list was made). */
  sendTo: { pending: SendArrival[]; done: string[]; freshReads: (string | undefined)[]; appearing: LoraInfo[] }
  /** Likeness scores: what the scorer says, the people, the records by test, what the next pick returns, and the
   *  calls made (score, cancel, redrawGrid, downloadModels). */
  workflows: FakeWorkflowsState
  /** Export for training: what the folder dialog answers next (null = cancelled), and the runs that were asked for. */
  datasetFolder: DatasetFolder | null
  datasetRuns: DatasetRequest[]
  likeness: {
    scorer: ScorerState
    people: Person[]
    records: LikenessRecord[]
    nextPick: string[]
    /** Test ids whose record get() throws for (a failing call). */
    failGet: boolean
    savedScoresAt: Record<string, number | undefined>
    scoredWith: { testId: string; personId: string }[]
    runWith: (string | undefined)[]
  }
  /** RulZ Video Upscaler: whether it is there, the list (newest first) and the settings. */
  clipUpscale: {
    upscaler: UpscalerState
    list: ClipUpscale[]
    settings: ClipUpscaleSettings
    /** A sentence: the next add or setSettings throws it. */
    fail: string | null
  }
}

/** The Workflows page's side of the fake: the saved workflows of the (shared) servers, and what the page did. */
export interface FakeWorkflowsState {
  entries: FakeWorkflowEntry[]
  /** Paths whose form was updated ("Update the form"). */
  updated: Record<string, true>
  layouts: Record<string, WorkflowLayout>
  /** What each workflow was last run with, by path. */
  last: Record<string, { values: Record<string, WorkflowValue>; seedModes: Record<string, 'random' | 'fixed' | 'increment'>; count: number }>
  runs: WorkflowRunRequest[]
  /** A sentence: the next saveLayout call throws it. */
  failSave: string | null
  /** A sentence: list() throws it. */
  failList: string | null
}

export interface FakeControls {
  state: FakeState
  /** The rental: its state, what the page sent, and a switch for its phase (also reflected in the server list). */
  rental: FakeRentalControls
  /** A notification was clicked. */
  openPage(page: NotificationPage): void
  setOnline(serverId: string, online: boolean): void
  setMissing(serverId: string, files: { folder: string; file: string }[]): void
  /** A notice about all jobs. */
  emitJobs(): void
  /** Just this notice. */
  sendJobs(change: JobsChange): void
  emitPreview(frame: PreviewFrame): void
  emitServers(): void
  /** The main process says that something may be waiting in sendTo.pending. */
  emitSendTo(): void
  emitLibraryAdded(items: LibraryItem[]): void
  /** Moves the first running job to done (adding a picture), or starts the next queued one. Returns the new item. */
  advance(): LibraryItem | null
  /** Moves the first unfinished test cell on (queued -> running -> done, adding its picture). Returns true when something moved. */
  advanceTests(): boolean
  emitTests(): void
  /** The likeness records changed (sent before the tests event in the real app). */
  emitLikeness(): void
  emitClipUpscales(): void
  /** Changes an entry of the upscale list and sends the list. */
  setClipUpscale(id: string, patch: Partial<ClipUpscale>): void
  /** Ends an upscale well: adds the larger clip to the library and returns it. */
  finishClipUpscale(id: string): LibraryItem
  /** Calls advance() every ms until the returned stop function runs. */
  startAuto(ms: number): () => void
}

export type FakeStudio = StudioApi & { fake: FakeControls }

type Listener<T> = (value: T) => void

function matches(item: LibraryItem, q: GalleryQuery, reused: string[]): boolean {
  if (q.text && !String(item.settings.values.prompt ?? '').toLowerCase().includes(q.text.toLowerCase())) return false
  if (q.family && item.family !== q.family) return false
  if (q.recipeId && item.settings.recipeId !== q.recipeId) return false
  if (q.lora && !item.settings.loras.some((l) => l.file.toLowerCase().includes(q.lora!.toLowerCase()))) return false
  if (q.model && !Object.values(item.settings.models).some((m) => m.toLowerCase().includes(q.model!.toLowerCase()))) return false
  if (q.tag && !item.tags.includes(q.tag)) return false
  if (q.kind && item.kind !== q.kind) return false
  // the pictures a test took over from an older one carry the id of that one
  if (q.testId && item.testId !== q.testId && !(item.kind !== 'grid' && reused.includes(item.jobId))) return false
  if (q.batchId && item.batchId !== q.batchId) return false
  if (q.minRating !== undefined && item.rating < q.minRating) return false
  if (q.from !== undefined && item.createdAt < q.from) return false
  if (q.to !== undefined && item.createdAt > q.to) return false
  return true
}

// ---------------------------------------------------------------------------------------------
// LoRA tests: labels and counts the way the real main process makes them (roughly)
// ---------------------------------------------------------------------------------------------
function stepOrName(file: string): string {
  const m = /_(\d+)\.safetensors$/i.exec(file)
  if (m) return `step ${Number(m[1])}`
  const name = file.slice(file.lastIndexOf('/') + 1)
  return name.replace(/\.safetensors$/i, '')
}

function axisLabels(a: TestAxis): string[] {
  switch (a.kind) {
    case 'loraStrength':
      return a.values.map(String)
    case 'loraFile':
      return a.files.map((f) => (f === '' ? 'no LoRA' : stepOrName(f)))
    case 'variant':
      return [...a.variantIds]
    case 'steps':
      return a.values.map((v) => `${v} steps`)
    case 'guidance':
      return a.values.map((v) => `guidance ${v}`)
    case 'sampler':
      return [...a.values]
    case 'seed':
      return a.values.map((v) => `seed ${v}`)
    case 'promptReplace':
      return a.replacements.map((r) => (r === '' ? '(removed)' : r))
  }
}

function previewSpec(spec: TestSpec, recipes: RecipeSummary[]): { cells: number; cols: string[]; rows: string[] } {
  const recipe = recipes.find((r) => r.id === spec.base.recipeId)
  if (!recipe) throw new Error(`The recipe ${spec.base.recipeId} is not installed.`)
  const check = (a: TestAxis, name: string): void => {
    if ((a.kind === 'loraStrength' || a.kind === 'loraFile') && (a.loraIndex < 0 || a.loraIndex >= spec.base.loras.length)) {
      throw new Error(`The base settings have no LoRA number ${a.loraIndex + 1}.`)
    }
    if (axisLabels(a).length === 0) throw new Error(`The ${name} has no values.`)
    if (a.kind === 'variant') for (const id of a.variantIds) if (!recipe.variants.some((v) => v.id === id)) throw new Error(`The recipe has no variant ${id}.`)
  }
  check(spec.x, 'columns')
  if (spec.y) check(spec.y, 'rows')
  if (spec.seeds.length < 1 || spec.seeds.length > 16) throw new Error('Use between 1 and 16 seeds.')
  const cols = axisLabels(spec.x)
  const yLabels = spec.y ? axisLabels(spec.y) : [null]
  const prompts = spec.prompts && spec.prompts.length > 0 ? spec.prompts : [null]
  const seedVaries = spec.x.kind === 'seed' || spec.y?.kind === 'seed'
  const seeds = seedVaries ? [spec.base.values.seed ?? 0] : spec.seeds
  const rows: string[] = []
  for (const yl of yLabels)
    for (const p of prompts)
      for (const sd of seeds) {
        const parts: string[] = []
        if (yl !== null) parts.push(yl)
        if (p !== null) parts.push(p.length > 40 ? `${p.slice(0, 39)}...` : p)
        if (seeds.length > 1) parts.push(`seed ${sd}`)
        rows.push(parts.join(' \u00b7 '))
      }
  return { cells: cols.length * rows.length, cols, rows }
}

function applyAxis(s: JobSettings, a: TestAxis | undefined, i: number, recipe: RecipeSummary, loras: LoraEntry[], leftOut: Set<number>): void {
  switch (a?.kind) {
    case 'loraStrength':
      s.loras[a.loraIndex].strength = a.values[i]
      break
    case 'loraFile': {
      const file = a.files[i]
      if (file === '') leftOut.add(a.loraIndex)
      else s.loras[a.loraIndex] = { ...s.loras[a.loraIndex], file, triggers: loras.find((l) => l.file === file)?.triggers ?? s.loras[a.loraIndex].triggers }
      break
    }
    case 'variant': {
      const v = recipe.variants.find((x) => x.id === a.variantIds[i])
      if (v) Object.assign(s, { variantId: v.id, models: { ...v.models } })
      break
    }
    case 'steps':
    case 'guidance':
    case 'seed':
    case 'sampler':
      s.values[a.kind] = a.values[i]
      break
    case 'promptReplace':
      s.values.prompt = String(s.values.prompt ?? '').split(a.find).join(a.replacements[i])
      break
    default:
      break
  }
}

/** What each cell of a test renders, row by row. */
function cellSettings(spec: TestSpec, recipe: RecipeSummary, loras: LoraEntry[]): JobSettings[] {
  const seedVaries = spec.x.kind === 'seed' || spec.y?.kind === 'seed'
  const out: JobSettings[] = []
  const ys = spec.y ? axisLabels(spec.y).length : 1
  for (let y = 0; y < ys; y++)
    for (const prompt of spec.prompts?.length ? spec.prompts : [undefined])
      for (const seed of seedVaries ? [undefined] : spec.seeds)
        for (let x = 0; x < axisLabels(spec.x).length; x++) {
          const s = structuredClone(spec.base)
          const leftOut = new Set<number>()
          if (prompt !== undefined) s.values.prompt = prompt
          if (seed !== undefined) s.values.seed = seed
          applyAxis(s, spec.y, y, recipe, loras, leftOut)
          applyAxis(s, spec.x, x, recipe, loras, leftOut)
          s.loras = s.loras.filter((_l, i) => !leftOut.has(i))
          out.push(s)
        }
  return out
}

/** A made-up input reference: 'input:' and 64 hex digits that depend on the text. */
export function fakeRef(text: string): string {
  let h1 = 0x811c9dc5
  let h2 = 0x01000193
  for (let i = 0; i < text.length; i++) {
    h1 = Math.imul(h1 ^ text.charCodeAt(i), 0x01000193)
    h2 = Math.imul(h2 + text.charCodeAt(i), 0x85ebca6b) ^ (h2 >>> 13)
  }
  const part = (n: number): string => (n >>> 0).toString(16).padStart(8, '0')
  let out = ''
  let a = h1
  let b = h2
  for (let i = 0; i < 8; i++) {
    a = Math.imul(a ^ (b >>> 7), 0x9e3779b1) + i
    b = Math.imul(b ^ (a >>> 11), 0x85ebca6b) + i
    out += part(a ^ b)
  }
  return `input:${out}`
}

function pngSize(png: Uint8Array): { width: number; height: number } | null {
  if (png.length < 24) return null
  const dv = new DataView(png.buffer, png.byteOffset, png.byteLength)
  return { width: dv.getUint32(16), height: dv.getUint32(20) }
}

const isFinishedCell = (c: TestStatus['cells'][number]): boolean => ['done', 'failed', 'cancelled', 'gone'].includes(c.state)

function refreshNeedsGrid(t: TestStatus): void {
  t.needsGrid = !t.run.gridItemId && t.cells.length > 0 && t.cells.every(isFinishedCell) && t.cells.some((c) => c.state === 'done')
}

// ---------------------------------------------------------------------------------------------
// Workflows as forms (the Workflows page): three made-up workflows
// ---------------------------------------------------------------------------------------------
const wfHex = (text: string): string => fakeRef(text).slice('input:'.length)

function wfField(node: string, name: string, f: Pick<WorkflowField, 'label' | 'group' | 'kind' | 'role'> & Partial<WorkflowField>): WorkflowField {
  return { id: `|${node}|${name}|WIDGET`, value: null, targets: [{ node, input: name }], ...f }
}

const SAMPLERS = ['euler', 'euler_ancestral', 'heun', 'dpm_2', 'dpmpp_2m', 'dpmpp_2m_sde', 'dpmpp_3m_sde', 'ddim', 'uni_pc', 'lcm']
const SCHEDULERS = ['normal', 'karras', 'exponential', 'simple', 'beta']
/** The "input folder" of the fake servers: enough names to need the searchable box. */
const FAKE_INPUT_FILES = ['example_portrait.png', ...Array.from({ length: 160 }, (_, i) => `scan_${String(i + 1).padStart(4, '0')}.png`)]

function harbourForm(version: 1 | 2): WorkflowForm {
  const fields: WorkflowField[] = [
    wfField('6', 'text', { label: 'text', group: 'Positive prompt', kind: 'multiline', role: 'prompt', value: 'a harbour at dusk, boats moored along the quay, soft light' }),
    wfField('7', 'text', { label: 'text', group: 'Negative prompt', kind: 'multiline', role: 'negative', value: 'blurry, low quality, watermark' }),
    wfField('4', 'ckpt_name', { label: 'ckpt_name', group: 'Load Checkpoint', kind: 'choice', role: 'model', value: 'sdxl/example_base_1.0.safetensors' }),
    wfField('11', 'lora_name', { label: 'lora_name', group: 'Load LoRA', kind: 'choice', role: 'lora', value: 'sdxl/example_harbour.safetensors' }),
    wfField('11', 'strength_model', { label: 'strength_model', group: 'Load LoRA', kind: 'float', role: 'loraStrength', value: 0.8, min: -2, max: 2, step: 0.05 }),
    wfField('5', 'width', { label: 'width', group: 'Empty Latent Image', kind: 'int', role: 'size', value: 1024, min: 64, max: 8192, step: 8 }),
    wfField('5', 'height', { label: 'height', group: 'Empty Latent Image', kind: 'int', role: 'size', value: 1024, min: 64, max: 8192, step: 8 }),
    wfField('3', 'seed', { label: 'seed', group: 'KSampler', kind: 'int', role: 'seed', value: 156680208700286, seedMode: 'random', min: 0, max: Number.MAX_SAFE_INTEGER }),
    wfField('3', 'steps', { label: 'steps', group: 'KSampler', kind: 'int', role: 'other', value: 24, min: 1, max: 100, step: 1 }),
    wfField('3', 'cfg', { label: 'cfg', group: 'KSampler', kind: 'float', role: 'other', value: 7, min: 0, max: 30, step: 0.1 }),
    wfField('3', 'sampler_name', { label: 'sampler_name', group: 'KSampler', kind: 'choice', role: 'other', value: 'dpmpp_2m' }),
    wfField('3', 'scheduler', { label: 'scheduler', group: 'KSampler', kind: 'choice', role: 'other', value: 'karras' }),
    wfField('3', 'denoise', { label: 'denoise', group: 'KSampler', kind: 'float', role: 'other', value: 1, min: 0, max: 1, step: 0.01 }),
    wfField('5', 'batch_size', { label: 'batch_size', group: 'Empty Latent Image', kind: 'int', role: 'other', value: 1, min: 1, max: 16, step: 1 })
  ]
  if (version === 1) {
    fields.splice(5, 0, wfField('11', 'strength_clip', { label: 'strength_clip', group: 'Load LoRA', kind: 'float', role: 'loraStrength', value: 0.8, min: -2, max: 2, step: 0.05 }))
  } else {
    fields.push(wfField('14', 'scale_by', { label: 'scale_by', group: 'Upscale Image By', kind: 'float', role: 'other', value: 1.5, min: 0.25, max: 4, step: 0.05 }))
  }
  return {
    id: wfHex(`harbour-v${version}`),
    name: 'Harbour at dusk',
    path: 'Harbour at dusk.json',
    fields,
    choices: {
      '|4|ckpt_name|WIDGET': ['sdxl/example_base_1.0.safetensors', 'sdxl/example_refined_1.0.safetensors', 'sd15/example_v1-5.safetensors'],
      '|11|lora_name|WIDGET': ['sdxl/example_harbour.safetensors', 'sdxl/example_film_grain.safetensors', 'sdxl/example_long_exposure.safetensors'],
      '|3|sampler_name|WIDGET': SAMPLERS,
      '|3|scheduler|WIDGET': SCHEDULERS
    },
    outputs: [{ kind: 'image', title: 'Save Image' }],
    notes: ['One Preview Image node is not filed: only Save Image results come back to the Gallery.'],
    servers: [
      { id: SERVERS[0].id, ok: true, missingNodes: [] },
      { id: SERVERS[1].id, ok: true, missingNodes: [] }
    ]
  }
}

function portraitForm(): WorkflowForm {
  return {
    id: wfHex('portrait-v1'),
    name: 'Portrait from a picture',
    path: 'portraits/Portrait from a picture.json',
    fields: [
      wfField('10', 'image', { label: 'image', group: 'Load Image', kind: 'image', role: 'picture', value: 'example_portrait.png' }),
      wfField('6', 'text', { label: 'text', group: 'Positive prompt', kind: 'multiline', role: 'prompt', value: 'a portrait, soft window light, film grain' }),
      wfField('4', 'unet_name', { label: 'unet_name', group: 'Load Diffusion Model', kind: 'choice', role: 'model', value: 'qwen/example_edit.safetensors' }),
      wfField('3', 'seed', { label: 'seed', group: 'KSampler', kind: 'int', role: 'seed', value: 42, seedMode: 'fixed', min: 0, max: Number.MAX_SAFE_INTEGER }),
      wfField('3', 'denoise', { label: 'denoise', group: 'KSampler', kind: 'float', role: 'other', value: 0.55, min: 0, max: 1, step: 0.01 }),
      wfField('3', 'steps', { label: 'steps', group: 'KSampler', kind: 'int', role: 'other', value: 20, min: 1, max: 100, step: 1 }),
      wfField('12', 'frames', { label: 'frames', group: 'Make Clip', kind: 'int', role: 'other', value: 49, min: 9, max: 121, step: 4 }),
      wfField('13', 'mode', { label: 'mode', group: 'Switch', kind: 'readonly', role: 'other', value: 'portrait then clip' })
    ],
    choices: {
      '|10|image|WIDGET': FAKE_INPUT_FILES,
      '|4|unet_name|WIDGET': ['qwen/example_edit.safetensors', 'qwen/example_edit_fp8.safetensors']
    },
    outputs: [
      { kind: 'image', title: 'Save Image' },
      { kind: 'video', title: 'Save Video' }
    ],
    notes: [],
    servers: [
      { id: SERVERS[0].id, ok: true, missingNodes: [] },
      { id: SERVERS[1].id, ok: false, missingNodes: ['RulZExampleClipMaker'] }
    ]
  }
}

interface FakeWorkflowEntry {
  entry: WorkflowListEntry
  /** The workflow as it was when the form was first made, and after "Update the form". */
  forms: { v1: WorkflowForm; v2?: WorkflowForm }
  /** Set: the open call refuses it with these problems. */
  refused?: Extract<WorkflowOpenResult, { ok: false }>
  /** ComfyUI has a newer version than the stored form. */
  newer?: boolean
}

export function makeFakeWorkflows(): FakeWorkflowEntry[] {
  return [
    { entry: { path: 'Harbour at dusk.json', name: 'Harbour at dusk', modified: NOW - 2 * 3600_000 }, forms: { v1: harbourForm(1), v2: harbourForm(2) }, newer: true },
    { entry: { path: 'portraits/Portrait from a picture.json', name: 'Portrait from a picture', modified: NOW - 30 * 3600_000 }, forms: { v1: portraitForm() } },
    {
      entry: { path: 'Describe with OpenRouter.json', name: 'Describe with OpenRouter', modified: NOW - 90 * 3600_000 },
      forms: { v1: { ...portraitForm(), id: wfHex('openrouter-v1'), name: 'Describe with OpenRouter', path: 'Describe with OpenRouter.json' } },
      refused: {
        ok: false,
        reason: 'key',
        problems: [
          'The node "OpenRouter Vision" has a key typed into its api_key field. RulZ Render never sends or stores a key. Take it out in ComfyUI, save the workflow again and press Refresh.'
        ]
      }
    }
  ]
}

/** A finished picture of the Harbour workflow, for the Gallery (the pictures a run makes look the same). */
export function makeWorkflowItem(i = 9, form: WorkflowForm = harbourForm(1)): LibraryItem {
  const values: Record<string, string | number | boolean> = {}
  for (const f of form.fields) if (f.value !== null) values[f.id] = f.value
  const prompt = String(values['|6|text|WIDGET'] ?? '')
  values['|3|steps|WIDGET'] = 30
  values['|3|seed|WIDGET'] = 4242 + i
  const base = makeItem(i, FAKE_RECIPES[0], SERVERS[0], prompt)
  return {
    ...base,
    family: WORKFLOW_FAMILY,
    recipeLabel: form.name,
    sentPrompt: '',
    settings: {
      recipeId: WORKFLOW_RECIPE_ID,
      recipeVersion: 1,
      variantId: WORKFLOW_RECIPE_ID,
      values: { prompt, seed: 4242 + i },
      models: { m1: 'sdxl/example_base_1.0.safetensors' },
      loras: [{ file: 'sdxl/example_harbour.safetensors', strength: 0.8, triggers: [] }],
      workflow: { snapshot: form.id, name: form.name, values }
    }
  }
}

/** The export's rules as far as the pages show them (the real ones are in main/library/exportDataset.ts). */
function datasetPreview(state: FakeState, ids: string[], word: string): DatasetPreview {
  const out: DatasetPreview = { pictures: [], skipped: [] }
  for (const id of ids) {
    const item = state.items.find((i) => i.id === id)
    if (!item) out.skipped.push({ id, reason: 'missing' })
    else if (item.kind === 'video') out.skipped.push({ id, reason: 'clip' })
    else if (item.kind === 'grid') out.skipped.push({ id, reason: 'grid' })
    else {
      const task = state.recipes.find((r) => r.id === item.settings.recipeId)?.task
      const prompt = String(item.settings.values.prompt ?? '')
      const caption = (word.trim() ? prompt.split(word.trim()).join('') : prompt).replace(/\s+/g, ' ').trim()
      if (task === 'edit') out.pictures.push({ id, caption: null, noCaption: 'instruction' })
      else if (!caption) out.pictures.push({ id, caption: null, noCaption: 'no-prompt' })
      else out.pictures.push({ id, caption, ...(task === 'inpaint' ? { inpaint: true as const } : {}) })
    }
  }
  return out
}

/** `withVideo` adds the two video LoRA files, the extend recipe and one finished clip (the tests of the other pages leave it off).
 *  `withExtended` also adds a clip that was extended once, with its source clip's file stored. */
export function createFakeStudio(opts: { withVideo?: boolean; withExtended?: boolean; withUpscales?: boolean; noUpscaler?: boolean; rental?: RentalScenario } = {}): FakeStudio {
  const state: FakeState = {
    servers: structuredClone(SERVERS),
    statuses: [
      statusFor(SERVERS[0].id, 'RTX 5060 Ti', 16283, 14945, { studioRunning: 1, queueRunning: 1 }),
      statusFor(SERVERS[1].id, 'RTX 4060 Ti', 16380, 15210, { studioPending: 1, queuePending: 2, otherJobs: 1, ramFreeGiB: 40.1 })
    ],
    recipes: structuredClone(FAKE_RECIPES),
    loras: structuredClone(FAKE_LORAS),
    files: structuredClone(FILES),
    jobs: sampleJobs(),
    items: sampleItems(),
    settings: structuredClone(DEFAULT_SETTINGS),
    targets: { imageTournament: 'C:\\Example\\ImageTournament.exe', imageGrid: undefined, comfyLauncher: 'C:\\Example\\Launcher.exe' },
    missing: {},
    submitted: [],
    queries: [],
    trashed: [],
    calls: [],
    tests: [],
    promptSets: [
      {
        id: 'ps-1',
        name: 'Portraits',
        prompts: ['portrait of a sailor, soft window light', 'a woman reading in a train carriage, warm light', 'close-up of an old fisherman laughing']
      }
    ],
    savedGrids: {},
    inputs: {},
    clips: {},
    nextPick: null,
    submittedLists: [],
    looks: [],
    wildcardLists: [],
    helper: {
      status: {
        state: 'running',
        models: [
          { id: 'example-model-8b', loaded: true, cloud: false },
          { id: 'example-model-3b', loaded: false, cloud: false },
          { id: 'openrouter/example/free-model', loaded: true, cloud: true }
        ],
        message: 'Running at http://127.0.0.1:1234, 1 local model loaded.'
      },
      answer: (req) =>
        req.action === 'variations'
          ? Array.from({ length: req.count ?? 4 }, (_, i) => `${req.prompt}, variation ${i + 1}`)
          : [req.action === 'expand' ? `${req.prompt}, in rich detail` : `${req.prompt} (rewritten)`],
      error: null,
      hold: false,
      requests: [],
      waiting: []
    },
    phone: { enabled: false, state: 'off', port: PHONE_DEFAULT_PORT, addresses: ['100.64.0.10'], clients: [] },
    phoneToken: 'example-pairing-code-not-real',
    sendTo: { pending: [], done: [], freshReads: [], appearing: [] },
    datasetFolder: { path: 'D:\\Example\\Dataset', firstNumber: 1 },
    datasetRuns: [],
    workflows: { entries: makeFakeWorkflows(), updated: {}, layouts: {}, last: {}, runs: [], failSave: null, failList: null },
    likeness: {
      scorer: { state: 'ready', trainerVersion: '4.117.0', secondFace: true, missingMB: 0 },
      people: [],
      records: [],
      nextPick: [],
      failGet: false,
      savedScoresAt: {},
      scoredWith: [],
      runWith: []
    },
    clipUpscale: {
      upscaler: opts.noUpscaler ? { ok: false, reason: 'RulZ Video Upscaler is not installed. Install it with the RulZ AI Tools Suite.' } : { ok: true },
      list: [],
      settings: { ...DEFAULT_HOW, auto: false },
      fail: null
    }
  }
  state.loras.push(...structuredClone(CHECKPOINT_LORAS))
  if (opts.withVideo) {
    state.loras.push(...structuredClone(VIDEO_LORAS))
    state.files.loras = state.loras.map((l) => l.file)
    state.items.unshift(makeVideoItem())
    state.recipes.push(structuredClone(FAKE_EXTEND_RECIPE))
    if (opts.withExtended) {
      const extended = makeExtendedVideoItem()
      state.items.unshift(extended)
      const info = fakeClipInfo(makeVideoItem())
      state.clips[info.ref] = info
    }
    if (opts.withUpscales) {
      state.items.unshift(makeUpscaledItem())
      state.clipUpscale.list = sampleClipUpscales()
    }
  }

  let built = false
  const rentalFake = createFakeRental(
    {
      syncServer(server, online) {
        // the rental's server comes and goes with the rental, with its status; the servers event follows
        state.servers = state.servers.filter((s) => s.source !== 'rental')
        state.statuses = state.statuses.filter((s) => !s.id.startsWith('rental:'))
        if (server) {
          state.servers.push(structuredClone(server))
          state.statuses.push(statusFor(server.id, 'RTX 5070 Ti', 16303, 15100, { online, ramTotalGiB: 129.7, ramFreeGiB: 100 }))
        }
        emitServersLater()
      }
    },
    opts.rental ?? 'none'
  )
  const rentalCbs = new Set<Listener<RentalState>>()
  const openPageCbs = new Set<(page: NotificationPage) => void>()
  const notifications: NotificationSettings = { rental: true }
  rentalFake.subscribe((s) => rentalCbs.forEach((cb) => cb(s)))
  const jobsCbs = new Set<Listener<JobsChange>>()
  const previewCbs = new Set<Listener<PreviewFrame>>()
  const serverCbs = new Set<Listener<ServerStatus[]>>()
  const addedCbs = new Set<Listener<LibraryItem[]>>()
  const testsCbs = new Set<Listener<TestStatus[]>>()
  const phoneCbs = new Set<Listener<PhoneStatus>>()
  const sendToCbs = new Set<() => void>()
  const likenessCbs = new Set<Listener<LikenessRecord[]>>()
  const clipUpscaleCbs = new Set<Listener<ClipUpscale[]>>()
  const gridUrls = new Map<string, string>()
  let counter = 100

  const call = (name: string): void => {
    state.calls.push(name)
  }
  const sendJobs = (change: JobsChange): void => jobsCbs.forEach((cb) => cb(change))
  const emitJobs = (): void => sendJobs({ ids: state.jobs.map((j) => j.id), changed: structuredClone(state.jobs) })
  const emitServers = (): void => serverCbs.forEach((cb) => cb(structuredClone(state.statuses)))
  function emitServersLater(): void {
    // the first sync runs while the fake is being built, before emitServers exists
    if (built) emitServers()
    else queueMicrotask(() => emitServers())
  }
  const emitAdded = (items: LibraryItem[]): void => addedCbs.forEach((cb) => cb(structuredClone(items)))
  const emitTests = (): void => testsCbs.forEach((cb) => cb(structuredClone(state.tests)))
  const emitLikeness = (): void => likenessCbs.forEach((cb) => cb(structuredClone(state.likeness.records)))
  const emitClipUpscales = (): void => clipUpscaleCbs.forEach((cb) => cb(structuredClone(state.clipUpscale.list)))
  const setClipUpscale = (id: string, patch: Partial<ClipUpscale>): void => {
    state.clipUpscale.list = state.clipUpscale.list.map((u) => (u.id === id ? { ...u, ...patch } : u))
    emitClipUpscales()
  }
  const failClipUpscale = (): void => {
    const sentence = state.clipUpscale.fail
    state.clipUpscale.fail = null
    if (sentence) throw new Error(sentence)
  }
  const emitPhone = (): void => phoneCbs.forEach((cb) => cb(structuredClone(state.phone)))
  const fakePairing = (): PhonePairing => {
    const host = state.phone.addresses[0] ?? ''
    const params = new URLSearchParams({ host, port: String(state.phone.port), token: state.phoneToken, name: 'example-pc' })
    const url = `${PHONE_LINK_SCHEME}://pair?${params}`
    const qrSvg =
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 8"><rect width="8" height="8" fill="#fff"/><path d="M1 1h2v2H1zM5 1h2v2H5zM1 5h2v2H1zM4 4h1v1H4zM6 5h1v2H6z" fill="#000"/></svg>'
    return { url, qrSvg, host, port: state.phone.port, token: state.phoneToken, name: 'example-pc' }
  }
  const itemOrThrow = (id: string): LibraryItem => {
    const item = state.items.find((i) => i.id === id)
    if (!item) throw new Error(`No picture ${id}`)
    return item
  }
  const onlineIds = (): string[] =>
    state.servers.filter((s) => s.enabled && state.statuses.find((t) => t.id === s.id)?.online).map((s) => s.id)

  /** The clip an extension made: the old clip plus the render without the 39 frames that are cut. */
  function videoFields(recipe: RecipeSummary, values: JobSettings['values']): Partial<LibraryItem> {
    const length = Number(values.length ?? 124)
    if (recipe.task !== 'extend-video') return { kind: 'video', video: { fps: 24, frames: length, durationS: length / 24 } }
    const old = state.clips[String(values.clip ?? '')]
    const frames = extendedFrames(old?.frames ?? 124, length)
    return { kind: 'video', video: { fps: 24, frames, durationS: frames / 24 }, clip: { joins: [...(old?.joins ?? []), old?.frames ?? 124] } }
  }

  function advance(): LibraryItem | null {
    const running = state.jobs.find((j) => j.state === 'running')
    if (running) {
      const recipe = state.recipes.find((r) => r.id === running.settings.recipeId) ?? state.recipes[0]
      const server = state.servers.find((s) => s.id === running.serverId) ?? state.servers[0]
      counter++
      const item = makeItem(counter, recipe, server, String(running.settings.values.prompt ?? ''), {
        id: `${running.id}-1`,
        jobId: running.id,
        batchId: running.batchId,
        settings: structuredClone(running.settings),
        sentPrompt: running.sentPrompt,
        createdAt: Date.now(),
        ...(running.settings.workflow ? { family: WORKFLOW_FAMILY, recipeLabel: running.settings.workflow.name } : {}),
        ...(running.promptPattern ? { promptPattern: structuredClone(running.promptPattern) } : {}),
        ...(running.sourceItemId ? { sourceItemId: running.sourceItemId } : {}),
        ...(isVideoTask(recipe.task) ? videoFields(recipe, running.settings.values) : {})
      })
      state.items.unshift(item)
      running.state = 'done'
      running.finishedAt = Date.now()
      running.progress = undefined
      running.resultIds = [item.id]
      emitJobs()
      emitAdded([item])
      return item
    }
    const next = state.jobs.find((j) => j.state === 'queued' || j.state === 'waiting')
    if (next) {
      next.state = 'running'
      next.serverId = next.serverId ?? next.pinnedServerId ?? onlineIds()[0]
      next.startedAt = Date.now()
      next.waitReason = undefined
      next.progress = { value: 0, max: 20 }
      emitJobs()
    }
    return null
  }

  function advanceTests(): boolean {
    for (const t of state.tests) {
      const running = t.cells.findIndex((c) => c.state === 'running')
      if (running >= 0) {
        const cell = t.run.cells[running]
        const recipe = state.recipes.find((r) => r.id === t.run.spec.base.recipeId) ?? state.recipes[0]
        const server = state.servers[running % state.servers.length]
        counter++
        const item = makeItem(counter, recipe, server, String(t.run.spec.base.values.prompt ?? ''), {
          id: `${cell.jobId}-1`,
          jobId: cell.jobId,
          batchId: t.run.id,
          testId: t.run.id,
          settings: cellSettings(t.run.spec, recipe, state.loras)[running] ?? structuredClone(t.run.spec.base),
          createdAt: Date.now(),
          timings: { queuedAt: Date.now(), startedAt: Date.now(), finishedAt: Date.now() },
          tags: [`test:${t.run.spec.name}`]
        })
        state.items.unshift(item)
        t.cells[running] = { state: 'done', itemId: item.id }
        refreshNeedsGrid(t)
        emitTests()
        emitAdded([item])
        return true
      }
      const queued = t.cells.findIndex((c) => c.state === 'queued')
      if (queued >= 0) {
        t.cells[queued] = { state: 'running' }
        emitTests()
        return true
      }
    }
    return false
  }

  /** Puts a test in the list; `reused` names the finished job of each cell that needs no new picture. */
  function addTest(spec: TestSpec, p: { cols: string[]; rows: string[] }, reused: (string | undefined)[]): TestStatus {
    counter++
    const id = `20261210-140000-t${counter}`
    const cells: TestRun['cells'] = []
    for (let row = 0; row < p.rows.length; row++)
      for (let col = 0; col < p.cols.length; col++) {
        const i = row * p.cols.length + col
        cells.push({ col, row, jobId: reused[i] ?? `${id}-${i}` })
      }
    const run: TestRun = { id, createdAt: Date.now(), spec: structuredClone(spec), cols: p.cols, rows: p.rows, cells }
    const status: TestStatus = {
      run,
      cells: cells.map((c, i) => (reused[i] ? { state: 'done' as const, itemId: `${c.jobId}-1` } : { state: 'queued' as const })),
      needsGrid: false
    }
    refreshNeedsGrid(status)
    state.tests.unshift(status)
    emitTests()
    return structuredClone(status)
  }

  /** The rules of src/main/tests/reuse.ts, with the settings in the place of the built job. */
  function planExtend(testId: string, spec: TestSpec): { preview: ExtendPreview; jobIds: (string | undefined)[] } {
    const p = previewSpec(spec, state.recipes)
    const old = state.tests.find((t) => t.run.id === testId)
    if (!old) throw new Error('The test to extend is not in the list any more.')
    if (!old.cells.every(isFinishedCell)) throw new Error('The test to extend is still being made. Wait until it is finished, or cancel it.')
    const recipe = state.recipes.find((r) => r.id === spec.base.recipeId)!
    const oldRecipe = state.recipes.find((r) => r.id === old.run.spec.base.recipeId) ?? recipe
    const was = cellSettings(old.run.spec, oldRecipe, state.loras)
    const choice = (s: JobSettings): string => JSON.stringify([s.recipeId, s.variantId, s.values, s.models, s.loras.map((l) => [l.file, l.strength])])
    const reasons: RenderReason[] = []
    let unknownDates = 0
    const jobIds = cellSettings(spec, recipe, state.loras).map((want) => {
      const i = was.findIndex((s) => choice(s) === choice(want))
      const cell = old.cells[i]
      const item = cell?.state === 'done' ? state.items.find((x) => x.id === cell.itemId) : undefined
      const dates = want.loras.map((l) => state.loras.find((x) => x.file === l.file)?.addedAt)
      let why: RenderReason | undefined
      if (!cell) why = 'added'
      else if (cell.state === 'failed' || cell.state === 'cancelled') why = 'lost'
      else if (!item) why = 'gone'
      else if (JSON.stringify(item.settings.loras.map((l) => l.triggers)) !== JSON.stringify(want.loras.map((l) => l.triggers))) why = 'changed'
      else if (dates.some((at) => at !== undefined && at > (item.timings.queuedAt ?? 0))) why = 'newerLora'
      if (why) {
        reasons.push(why)
        return undefined
      }
      if (dates.includes(undefined)) unknownDates++
      return item!.jobId
    })
    return { preview: { ...p, reused: p.cells - reasons.length, render: reasons.length, why: reasonCounts(reasons), unknownDates }, jobIds }
  }

  const api: StudioApi = {
    servers: {
      async list() {
        return structuredClone(state.servers)
      },
      async status() {
        return structuredClone(state.statuses)
      },
      async refresh() {
        call('servers.refresh')
        return structuredClone(state.statuses)
      },
      async addManual(name, url) {
        state.servers.push({ id: `manual:${url}`, name, url, source: 'manual', enabled: true })
        return structuredClone(state.servers)
      },
      async removeManual(id) {
        state.servers = state.servers.filter((s) => s.id !== id)
        state.statuses = state.statuses.filter((s) => s.id !== id)
        return structuredClone(state.servers)
      },
      async setEnabled(id, enabled) {
        const s = state.servers.find((x) => x.id === id)
        if (s) s.enabled = enabled
        return structuredClone(state.servers)
      },
      async openPage(id) {
        call(`servers.openPage:${id}`)
      },
      async setComfyFolder(id, folder) {
        call(`servers.setComfyFolder:${id}:${folder ?? ''}`)
        // a folder named "nowhere" is the one that does not exist
        if (folder && /nowhere/i.test(folder)) return { saved: false, problem: 'That folder does not exist.', servers: structuredClone(state.servers) }
        const { [id]: _old, ...rest } = state.settings.comfyFolders ?? {}
        state.settings = { ...state.settings, comfyFolders: folder ? { ...rest, [id]: folder } : rest }
        const s = state.servers.find((x) => x.id === id)
        if (s) {
          if (folder) s.comfyRoot = folder
          else delete s.comfyRoot
        }
        return { saved: true, servers: structuredClone(state.servers) }
      }
    },
    modelsCheck: {
      async run() {
        call('modelsCheck.run')
        return {
          checkedAt: NOW,
          servers: state.servers
            .filter((s) => s.source !== 'rental')
            .map((s) => {
              const online = state.statuses.find((t) => t.id === s.id)?.online ?? false
              const lacking = state.missing[s.id] ?? []
              const recipes = state.recipes.map((r) => ({
                recipeId: r.id,
                variantId: r.variants[0]?.id ?? '',
                label: r.label,
                ok: lacking.length === 0,
                missingNodes: [],
                missingFiles: lacking,
                otherProblems: 0
              }))
              return {
                serverId: s.id,
                name: s.name,
                online,
                ...(online ? {} : { error: 'This server is not answering, so it was not checked.' }),
                recipes: online ? recipes : [],
                missingFiles: online ? lacking.map((m) => ({ ...m, recipes: recipes.map((r) => r.label) })) : [],
                missingBytes: 0,
                unknownFiles: online ? lacking.length : 0,
                ...(s.comfyRoot ? { modelsFolder: `${s.comfyRoot}\\models` } : {}),
                canOpenFolder: !!s.comfyRoot
              }
            })
        }
      },
      async openFolder(id) {
        call(`modelsCheck.openFolder:${id}`)
      }
    },
    rental: rentalFake.api,
    recipes: {
      async list() {
        return structuredClone(state.recipes)
      },
      async check(recipeId, variantId, models) {
        call(`recipes.check:${recipeId}:${variantId}`)
        void models
        const out: RecipeCheck[] = []
        for (const id of onlineIds()) {
          const missingModels = state.missing[id] ?? []
          out.push({ serverId: id, ok: missingModels.length === 0, missingNodes: [], missingModels, badValues: [] })
        }
        return out
      }
    },
    models: {
      async list(folder) {
        return [...(state.files[folder] ?? [])]
      },
      async loras() {
        return structuredClone(state.loras)
      },
      async rescan() {
        call('models.rescan')
      },
      async setTriggers(file, words) {
        const l = state.loras.find((x) => x.file === file)
        if (!l) throw new Error(`No LoRA ${file}`)
        l.triggers = [...words]
        l.triggerSource = words.length ? 'studio' : l.triggerSource
        return structuredClone(l)
      }
    },
    inputs: {
      async fromItem(itemId) {
        const item = itemOrThrow(itemId)
        const info: InputInfo = { ref: fakeRef(`item:${itemId}`), kind: 'image', width: item.width, height: item.height, bytes: 1000 }
        state.inputs[info.ref] = info
        return structuredClone(info)
      },
      async add(png, kind) {
        const size = pngSize(png) ?? { width: 64, height: 64 }
        if (size.width > INPUT_MAX_SIDE || size.height > INPUT_MAX_SIDE) throw new Error('That picture is too big')
        const info: InputInfo = { ref: fakeRef(`bytes:${Array.from(png).join(',')}`), kind, width: size.width, height: size.height, bytes: png.length }
        state.inputs[info.ref] = info
        return structuredClone(info)
      },
      async clipFromItem(itemId) {
        call(`inputs.clipFromItem:${itemId}`)
        const item = itemOrThrow(itemId)
        if (item.kind !== 'video' || !item.video) throw new Error('Only a clip can be extended.')
        if (item.settings.workflow) throw new Error('A clip a workflow made cannot be extended here.')
        if (!isVideoTask(state.recipes.find((r) => r.id === item.settings.recipeId)?.task)) throw new Error('Only clips made with the MiniMax H3 video recipes can be extended.')
        const problem = extendProblem(item.video.frames)
        if (problem) throw new Error(problem)
        const info = fakeClipInfo(item)
        state.clips[info.ref] = info
        return structuredClone(info)
      },
      async clipInfo(ref) {
        const info = state.clips[ref]
        return info ? structuredClone(info) : null
      },
      async pickFile() {
        call('inputs.pickFile')
        const info = state.nextPick
        if (info) state.inputs[info.ref] = info
        return info ? structuredClone(info) : null
      },
      async info(ref) {
        const info = state.inputs[ref]
        return info ? structuredClone(info) : null
      },
      mediaUrl(ref) {
        // 'input:<sha>' or 'clip:<sha>'
        return svgDataUrl(ref.slice(ref.indexOf(':') + 1).slice(0, 12))
      }
    },
    datasets: {
      async preview(ids, options) {
        call('datasets.preview')
        return datasetPreview(state, ids, options.removeWord)
      },
      async chooseFolder() {
        call('datasets.chooseFolder')
        return structuredClone(state.datasetFolder)
      },
      async run(req) {
        call('datasets.run')
        if (!state.datasetFolder) throw new Error('Choose a folder for the pictures first.')
        state.datasetRuns.push(structuredClone(req))
        const { pictures, skipped } = datasetPreview(state, req.ids, req.removeWord)
        const first = state.datasetFolder.firstNumber
        return {
          path: state.datasetFolder.path,
          written: pictures.map((_p, i) => `${String(first + i).padStart(3, '0')}.png`),
          captions: pictures.filter((p) => p.caption !== null).length,
          skipped,
          failed: []
        }
      },
      async openFolder() {
        call('datasets.openFolder')
      }
    },
    workflows: {
      async list(serverId) {
        call(`workflows.list:${serverId}`)
        if (state.workflows.failList) throw new Error(state.workflows.failList)
        return state.workflows.entries.map((e) => structuredClone(e.entry))
      },
      async open(serverId, path, update) {
        call(`workflows.open:${serverId}:${path}${update ? ':update' : ''}`)
        const e = state.workflows.entries.find((x) => x.entry.path === path)
        if (!e) throw new Error('That workflow is not on this server any more. Press Refresh on the list.')
        if (e.refused) return structuredClone(e.refused)
        if (update && e.forms.v2) state.workflows.updated[path] = true
        const form = state.workflows.updated[path] && e.forms.v2 ? e.forms.v2 : e.forms.v1
        const last = state.workflows.last[path]
        const exists = new Set(form.fields.map((f) => f.id))
        return {
          ok: true,
          form: structuredClone(form),
          layout: structuredClone(state.workflows.layouts[path] ?? EMPTY_WORKFLOW_LAYOUT),
          ...(last ? { last: { ...structuredClone(last), values: Object.fromEntries(Object.entries(last.values).filter(([id]) => exists.has(id))) } } : {}),
          changed: !!e.forms.v2 && !state.workflows.updated[path] && e.newer === true
        }
      },
      async openSnapshot(snapshot, serverId) {
        call(`workflows.openSnapshot:${snapshot.slice(0, 8)}:${serverId ?? ''}`)
        for (const e of state.workflows.entries) {
          const form = [e.forms.v1, e.forms.v2].find((f) => f?.id === snapshot)
          if (form) return { ok: true as const, form: structuredClone(form), layout: structuredClone(state.workflows.layouts[e.entry.path] ?? EMPTY_WORKFLOW_LAYOUT), changed: false }
        }
        throw new Error('The workflow this picture was made with is not stored on this PC any more.')
      },
      async saveLayout(snapshot, layout) {
        call(`workflows.saveLayout:${snapshot.slice(0, 8)}`)
        if (state.workflows.failSave) throw new Error(state.workflows.failSave)
        const e = state.workflows.entries.find((x) => [x.forms.v1, x.forms.v2].some((f) => f?.id === snapshot))
        if (!e) throw new Error('That form is not stored any more. Open the workflow again.')
        state.workflows.layouts[e.entry.path] = structuredClone(layout)
        return structuredClone(layout)
      },
      async run(req) {
        call('workflows.run')
        state.workflows.runs.push(structuredClone(req))
        const e = state.workflows.entries.find((x) => [x.forms.v1, x.forms.v2].some((f) => f?.id === req.snapshot))
        const form = e && [e.forms.v1, e.forms.v2].find((f) => f?.id === req.snapshot)
        if (!e || !form) throw new Error('That form is not stored any more. Open the workflow again.')
        if (!Number.isInteger(req.count) || req.count < 1 || req.count > WORKFLOW_COUNT_MAX) throw new Error(`Runs: 1 to ${WORKFLOW_COUNT_MAX}.`)
        state.workflows.last[e.entry.path] = { values: structuredClone(req.values), seedModes: structuredClone(req.seedModes), count: req.count }
        counter++
        const batchId = `batch-${counter}`
        const jobIds: string[] = []
        for (let i = 0; i < req.count; i++) {
          const values: Record<string, WorkflowValue> = {}
          for (const f of form.fields) {
            if (f.value !== null) values[f.id] = f.value
            const sent = req.values[f.id]
            if (sent !== undefined) values[f.id] = sent
            if (f.seedMode !== undefined) {
              const mode = req.seedModes[f.id] ?? f.seedMode
              const first = Number(req.values[f.id] ?? f.value ?? 0)
              values[f.id] = mode === 'increment' ? first + i : mode === 'random' ? (first + i * 7919) % MAX_SEED : first
            }
          }
          const id = `20261210-130000-${String(counter)}${i}`
          jobIds.push(id)
          const seedField = form.fields.find((f) => f.role === 'seed')
          state.jobs.push({
            id,
            batchId,
            index: i,
            settings: {
              recipeId: WORKFLOW_RECIPE_ID,
              recipeVersion: 1,
              variantId: WORKFLOW_RECIPE_ID,
              values: {
                prompt: String(values[form.fields.find((f) => f.role === 'prompt')?.id ?? ''] ?? ''),
                ...(seedField ? { seed: Number(values[seedField.id]) } : {})
              },
              models: {},
              loras: [],
              workflow: { snapshot: form.id, name: form.name, values }
            },
            sentPrompt: '',
            state: 'queued',
            pinnedServerId: req.gpu === 'both' ? undefined : req.gpu,
            createdAt: Date.now() + i,
            resultIds: []
          })
        }
        emitJobs()
        return { batchId, jobIds }
      }
    },
    promptHelper: {
      async status() {
        return structuredClone(state.helper.status)
      },
      async run(req): Promise<PromptHelperResult> {
        state.helper.requests.push(structuredClone(req))
        if (state.helper.hold) {
          await new Promise<void>((resolve, reject) => {
            state.helper.waiting.push({
              req,
              release: () => resolve(),
              cancel: () => reject(new Error('Cancelled.'))
            })
          })
          state.helper.waiting = state.helper.waiting.filter((w) => w.req.id !== req.id)
        }
        if (state.helper.error) throw new Error(state.helper.error)
        return { prompts: state.helper.answer(req) }
      },
      async cancel(requestId) {
        state.helper.waiting.find((w) => w.req.id === requestId)?.cancel()
      }
    },
    queue: {
      async submitList(req) {
        state.submittedLists.push(structuredClone(req))
        counter++
        const batchId = `batch-${counter}`
        const jobIds: string[] = []
        req.jobs.forEach((j, i) => {
          const id = `20261210-130000-${String(counter)}${i}`
          jobIds.push(id)
          state.jobs.push({
            id,
            batchId,
            index: i,
            settings: structuredClone(j.settings),
            sentPrompt: String(j.settings.values.prompt ?? ''),
            state: 'queued',
            pinnedServerId: req.gpu === 'both' ? undefined : req.gpu,
            createdAt: Date.now() + i,
            resultIds: [],
            ...(req.sourceItemId ? { sourceItemId: req.sourceItemId } : {}),
            ...(j.promptPattern ? { promptPattern: structuredClone(j.promptPattern) } : {})
          })
        })
        emitJobs()
        return { batchId, jobIds }
      },
      async submit(req) {
        state.submitted.push(structuredClone(req))
        counter++
        const batchId = `batch-${counter}`
        const jobIds: string[] = []
        const first = Number(req.settings.values.seed ?? 0)
        for (let i = 0; i < req.count; i++) {
          const seed = req.seedMode === 'fixed' ? first : req.seedMode === 'increment' ? first + i : (first + i * 7919) % MAX_SEED
          const id = `20261210-130000-${String(counter)}${i}`
          jobIds.push(id)
          const prompt = String(req.settings.values.prompt ?? '')
          state.jobs.push({
            id,
            batchId,
            index: i,
            settings: { ...structuredClone(req.settings), values: { ...req.settings.values, seed } },
            sentPrompt: prompt,
            state: 'queued',
            pinnedServerId: req.gpu === 'both' ? undefined : req.gpu,
            createdAt: Date.now() + i,
            resultIds: [],
            ...(req.sourceItemId ? { sourceItemId: req.sourceItemId } : {})
          })
        }
        emitJobs()
        return { batchId, jobIds }
      },
      async list() {
        return structuredClone(state.jobs)
      },
      async cancel(jobId) {
        const j = state.jobs.find((x) => x.id === jobId)
        if (j && (j.state === 'queued' || j.state === 'waiting' || j.state === 'running')) j.state = 'cancelled'
        emitJobs()
      },
      async cancelBatch(batchId) {
        for (const j of state.jobs) if (j.batchId === batchId && ['queued', 'waiting', 'running'].includes(j.state)) j.state = 'cancelled'
        emitJobs()
      },
      async cancelAll() {
        for (const j of state.jobs) if (['queued', 'waiting', 'running'].includes(j.state)) j.state = 'cancelled'
        emitJobs()
      },
      async retry(req) {
        call('queue.retry')
        if (req.jobIds.length === 0 || new Set(req.jobIds).size !== req.jobIds.length) throw new Error('A job can be retried only once.')
        if (isRentalId(req.gpu)) {
          if (!rentalAlive(rentalFake.controls.state.rental, req.gpu)) throw new Error('This rental is gone. You can run it again on your own card.')
        } else if (req.gpu !== 'both' && !state.servers.some((s) => s.id === req.gpu && s.enabled)) {
          throw new Error('That card is switched off or not in the server list any more. Choose another one.')
        }
        // all are checked before one is changed
        for (const id of req.jobIds) {
          const j = state.jobs.find((x) => x.id === id)
          if (!j) throw new Error('This job is not in the queue any more. It was retried already, or cleared.')
          if (j.state !== 'failed' && j.state !== 'cancelled') throw new Error(j.state === 'done' ? 'This job is done, so there is nothing to retry.' : 'This job has not ended yet.')
          if (j.testId && state.tests.some((t) => t.run.id === j.testId)) throw new Error('This picture belongs to a LoRA test. Go on with it on the Test page.')
          const { workflow, values } = j.settings
          if (workflow && isRentalId(req.gpu)) throw new Error('A workflow cannot run on a rented card. Run it on your own card.')
          if (workflow && !state.workflows.entries.some((e) => [e.forms.v1, e.forms.v2].some((f) => f?.id === workflow.snapshot))) throw new Error('That form is not stored any more. Open the workflow again.')
          for (const ref of [values.image, values.mask]) if (ref && !state.inputs[String(ref)]) throw new Error("The picture to edit is gone from RulZ Render's input folder")
          if (values.clip && !state.clips[String(values.clip)]) throw new Error("The clip to extend is gone from RulZ Render's input folder")
        }
        counter++
        const jobIds: string[] = []
        state.jobs = state.jobs.map((j) => {
          const n = req.jobIds.indexOf(j.id)
          if (n < 0) return j
          const id = `20261210-130000-r${String(counter)}-${n}`
          jobIds[n] = id
          return {
            id,
            batchId: j.batchId,
            index: j.index,
            settings: structuredClone(j.settings),
            sentPrompt: j.sentPrompt,
            state: 'waiting',
            pinnedServerId: req.gpu === 'both' ? undefined : req.gpu,
            createdAt: Date.now(),
            resultIds: [],
            ...(j.tags ? { tags: [...j.tags] } : {}),
            ...(j.sourceItemId ? { sourceItemId: j.sourceItemId } : {}),
            ...(j.promptPattern ? { promptPattern: structuredClone(j.promptPattern) } : {})
          }
        })
        emitJobs()
        return { jobIds }
      },
      async freeMemory(jobId) {
        const j = state.jobs.find((x) => x.id === jobId)
        if (!j?.canFreeMemory) throw new Error('This job does not wait for the memory of ComfyUI any more.')
        j.canFreeMemory = undefined
        emitJobs()
      },
      async clearFinished() {
        state.jobs = state.jobs.filter((j) => ['queued', 'waiting', 'running', 'collecting'].includes(j.state))
        emitJobs()
      }
    },
    library: {
      async query(q) {
        state.queries.push(structuredClone(q))
        const reused = state.tests.find((t) => t.run.id === q.testId)?.run.cells.map((c) => c.jobId) ?? []
        const all = state.items.filter((i) => matches(i, q, reused))
        const sort = q.sort ?? 'newest'
        all.sort((a, b) => (sort === 'oldest' ? a.createdAt - b.createdAt : sort === 'rating' ? b.rating - a.rating || b.createdAt - a.createdAt : b.createdAt - a.createdAt))
        const offset = q.offset ?? 0
        const page: LibraryPage = { items: structuredClone(all.slice(offset, offset + (q.limit ?? 200))), total: all.length }
        return page
      },
      async get(id) {
        const i = state.items.find((x) => x.id === id)
        return i ? structuredClone(i) : null
      },
      async setRating(id, rating) {
        const i = itemOrThrow(id)
        i.rating = rating
        return structuredClone(i)
      },
      async setTags(id, tags) {
        const i = itemOrThrow(id)
        i.tags = [...tags]
        return structuredClone(i)
      },
      async trash(ids) {
        const trashed: string[] = []
        for (const id of ids) {
          if (state.items.some((i) => i.id === id)) trashed.push(id)
        }
        state.items = state.items.filter((i) => !trashed.includes(i.id))
        state.trashed.push(...trashed)
        return { trashed, failed: ids.filter((id) => !trashed.includes(id)).map((id) => ({ id, error: 'Not found' })) }
      },
      async reveal(id) {
        call(`library.reveal:${id}`)
      },
      mediaUrl(id, thumb) {
        const saved = state.items.find((i) => i.id === id)?.kind === 'grid' ? state.savedGrids[id.replace(/-1$/, '')] : undefined
        if (saved && typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function') {
          let url = gridUrls.get(id)
          if (!url) {
            url = URL.createObjectURL(new Blob([saved as BlobPart], { type: 'image/png' }))
            gridUrls.set(id, url)
          }
          return url
        }
        const item = state.items.find((i) => i.id === id)
        const w = item?.width ?? 1024
        const h = item?.height ?? 1024
        const scale = (thumb ? 256 : 768) / Math.max(w, h)
        return svgDataUrl(item ? item.recipeLabel : id, Math.round(w * scale), Math.round(h * scale))
      },
      async tags() {
        return [...new Set(state.items.flatMap((i) => i.tags))].sort()
      },
      async rebuildIndex() {
        call('library.rebuildIndex')
        return { items: state.items.length, skipped: [] }
      }
    },
    handoff: {
      async targets() {
        return { ...state.targets }
      },
      async imageTournament(ids) {
        call(`handoff.imageTournament:${ids.join(',')}`)
      },
      async tournamentFolder() {
        return { path: 'D:\\RulZ Studio\\Tournament', files: 12, bytes: 25_600_000 }
      },
      async openTournamentFolder() {
        call('handoff.openTournamentFolder')
      },
      async imageGrid(ids) {
        call(`handoff.imageGrid:${ids.join(',')}`)
      },
      async openInComfy(id) {
        call(`handoff.openInComfy:${id}`)
      }
    },
    tests: {
      async run(spec, scorePersonId) {
        state.likeness.runWith.push(scorePersonId)
        const p = previewSpec(spec, state.recipes)
        if (p.cells > TEST_MAX_CELLS) throw new Error(`That would make ${p.cells} pictures. The most is ${TEST_MAX_CELLS}.`)
        return addTest(spec, p, [])
      },
      async previewExtend(testId, spec) {
        call('tests.previewExtend')
        return planExtend(testId, spec).preview
      },
      async extend(testId, spec, expectRender, scorePersonId) {
        call('tests.extend')
        const { preview, jobIds } = planExtend(testId, spec)
        if (preview.cells > TEST_MAX_CELLS) throw new Error(`That would make ${preview.cells} pictures. The most is ${TEST_MAX_CELLS}.`)
        if (preview.render > expectRender) {
          throw new Error(`Nothing was started: this test would now render ${preview.render} pictures, not ${expectRender}. Look at the new count, then run it again.`)
        }
        state.likeness.runWith.push(scorePersonId)
        return addTest(spec, preview, jobIds)
      },
      async preview(spec) {
        return previewSpec(spec, state.recipes)
      },
      async list() {
        return structuredClone(state.tests)
      },
      async saveGrid(testId, png, scoresAt) {
        state.likeness.savedScoresAt[testId] = scoresAt
        const t = state.tests.find((x) => x.run.id === testId)
        if (!t) throw new Error(`No test ${testId}`)
        if (t.run.gridItemId) throw new Error('This test already has a grid picture')
        if (png.length < 8 || png[0] !== 0x89 || png[1] !== 0x50 || png[2] !== 0x4e || png[3] !== 0x47) throw new Error('The grid picture is not a PNG')
        const size = pngSize(png)
        const recipe = state.recipes.find((r) => r.id === t.run.spec.base.recipeId) ?? state.recipes[0]
        const item = makeItem(1, recipe, state.servers[0], t.run.spec.name, {
          id: `${testId}-1`,
          kind: 'grid',
          testId,
          jobId: testId,
          batchId: testId,
          promptId: '',
          settings: structuredClone(t.run.spec.base),
          width: size?.width ?? 1024,
          height: size?.height ?? 1024,
          createdAt: Date.now(),
          tags: [`test:${t.run.spec.name}`],
          rating: 0,
          apiPrompt: {}
        })
        state.items.unshift(item)
        state.savedGrids[testId] = png
        t.run.gridItemId = item.id
        refreshNeedsGrid(t)
        emitTests()
        emitAdded([item])
        return item.id
      },
      async cancel(testId) {
        const t = state.tests.find((x) => x.run.id === testId)
        if (!t) return
        t.cells = t.cells.map((c) => (c.state === 'queued' || c.state === 'running' || c.state === 'waiting' ? { state: 'cancelled' as const } : c))
        refreshNeedsGrid(t)
        emitTests()
      },
      async remove(testId) {
        state.tests = state.tests.filter((x) => x.run.id !== testId)
        emitTests()
      },
      async checkpointGroups() {
        const byStem = new Map<string, { file: string; step: number }[]>()
        for (const l of state.loras) {
          const m = /^(.*)_(\d{3,})\.safetensors$/i.exec(l.file)
          if (!m) continue
          const list = byStem.get(m[1]) ?? []
          list.push({ file: l.file, step: Number(m[2]) })
          byStem.set(m[1], list)
        }
        const groups: CheckpointGroup[] = []
        for (const [stem, files] of byStem) if (files.length >= 2) groups.push({ stem, files: files.sort((a, b) => a.step - b.step) })
        return groups
      }
    },
    promptSets: {
      async list() {
        return structuredClone(state.promptSets)
      },
      async save(set) {
        if (!set.name.trim()) throw new Error('Give the set a name.')
        if (set.prompts.length < 1 || set.prompts.length > 50) throw new Error('A set holds 1 to 50 prompts.')
        const at = set.id ? state.promptSets.findIndex((p) => p.id === set.id) : -1
        if (at >= 0) state.promptSets[at] = { id: set.id!, name: set.name.trim(), prompts: [...set.prompts] }
        else state.promptSets.push({ id: `ps-${++counter}`, name: set.name.trim(), prompts: [...set.prompts] })
        return structuredClone(state.promptSets)
      },
      async remove(id) {
        state.promptSets = state.promptSets.filter((p) => p.id !== id)
        return structuredClone(state.promptSets)
      }
    },
    looks: {
      async list() {
        return structuredClone(state.looks)
      },
      async save(look) {
        call('looks.save')
        const name = look.name.trim()
        if (!name) throw new Error('Give the look a name.')
        const at = look.id ? state.looks.findIndex((l) => l.id === look.id) : -1
        if (state.looks.some((l, i) => i !== at && l.name.toLowerCase() === name.toLowerCase())) {
          throw new Error(`There is already a look named "${name}". Choose another name.`)
        }
        const now = Date.now()
        if (at >= 0) state.looks[at] = { ...structuredClone(look), id: state.looks[at].id, name, createdAt: state.looks[at].createdAt, updatedAt: now }
        else state.looks.push({ ...structuredClone(look), id: `look-${++counter}`, name, createdAt: now, updatedAt: now })
        return structuredClone(state.looks)
      },
      async remove(id) {
        call('looks.remove')
        state.looks = state.looks.filter((l) => l.id !== id)
        return structuredClone(state.looks)
      }
    },
    wildcards: {
      async list() {
        return structuredClone(state.wildcardLists)
      },
      async save(list) {
        call('wildcards.save')
        const name = list.name.trim()
        const problem = wildcardNameProblem(name) ?? wildcardLinesProblem(list.lines)
        if (problem) throw new Error(problem)
        const at = list.id ? state.wildcardLists.findIndex((l) => l.id === list.id) : -1
        if (state.wildcardLists.some((l, i) => i !== at && l.name.toLowerCase() === name.toLowerCase())) {
          throw new Error(`There is already a wildcard list named "${name}". Choose another name.`)
        }
        const entry = { id: at >= 0 ? state.wildcardLists[at].id : `wc-${++counter}`, name, lines: cleanLines(list.lines) }
        if (at >= 0) state.wildcardLists[at] = entry
        else state.wildcardLists.push(entry)
        return structuredClone(state.wildcardLists)
      },
      async remove(id) {
        call('wildcards.remove')
        state.wildcardLists = state.wildcardLists.filter((l) => l.id !== id)
        return structuredClone(state.wildcardLists)
      }
    },
    settings: {
      async get() {
        return structuredClone(state.settings)
      },
      async set(patch) {
        state.settings = { ...state.settings, ...structuredClone(patch) }
        return structuredClone(state.settings)
      },
      async chooseLibraryDir() {
        call('settings.chooseLibraryDir')
        state.settings = { ...state.settings, libraryDir: 'D:\\Example\\Other library' }
        return structuredClone(state.settings)
      }
    },
    app: {
      async version() {
        return '0.1.0'
      },
      async openExternal(url) {
        call(`app.openExternal:${url}`)
      }
    },
    phone: {
      async status() {
        return structuredClone(state.phone)
      },
      async setEnabled(enabled) {
        call(`phone.setEnabled:${enabled}`)
        state.phone = enabled
          ? {
              ...state.phone,
              enabled: true,
              state: 'on',
              dnsName: 'example-pc.tail0000.ts.net',
              clients: [{ id: '00000000-0000-4000-8000-000000000001', device: 'Pixel 9', address: '100.64.0.20', connectedAt: Date.now() - 60_000 }]
            }
          : { ...state.phone, enabled: false, state: 'off', clients: [] }
        emitPhone()
        return structuredClone(state.phone)
      },
      async pairing() {
        if (state.phone.state !== 'on') throw new Error('Phone access is off.')
        return fakePairing()
      },
      async newCode() {
        call('phone.newCode')
        state.phoneToken = `example-pairing-code-${++counter}`
        state.phone = { ...state.phone, clients: [] }
        emitPhone()
        return fakePairing()
      },
      async disconnect(clientId) {
        call(`phone.disconnect:${clientId}`)
        state.phone = { ...state.phone, clients: state.phone.clients.filter((c) => c.id !== clientId) }
        emitPhone()
      },
      async setPort(port) {
        if (!Number.isInteger(port) || port < 1024 || port > 65535) throw new Error('The port must be a whole number from 1024 to 65535.')
        state.phone = { ...state.phone, port }
        emitPhone()
        return structuredClone(state.phone)
      }
    },
    sendTo: {
      async pending() {
        call('sendTo.pending')
        return structuredClone(state.sendTo.pending)
      },
      async done(id) {
        call(`sendTo.done:${id}`)
        state.sendTo.done.push(id)
        state.sendTo.pending = state.sendTo.pending.filter((a) => a.id !== id)
      },
      // Like the main process: nothing while no server is online, an error for a server that is not.
      async loras(serverId) {
        call('sendTo.loras')
        state.sendTo.freshReads.push(serverId)
        const online = onlineIds()
        if (serverId && !online.includes(serverId)) throw new Error('That server is not online.')
        if (online.length === 0) return []
        return structuredClone([...state.loras, ...state.sendTo.appearing])
      }
    },
    likeness: {
      async state() {
        call('likeness.state')
        return structuredClone(state.likeness.scorer)
      },
      async downloadModels() {
        call('likeness.downloadModels')
        state.likeness.scorer = { state: 'ready', trainerVersion: '4.117.0', secondFace: true, missingMB: 0 }
        return structuredClone(state.likeness.scorer)
      },
      people: {
        async list() {
          return structuredClone(state.likeness.people)
        },
        async save(p) {
          call('likeness.people.save')
          if (p.id) state.likeness.people = state.likeness.people.map((x) => (x.id === p.id ? { ...structuredClone(p), id: p.id } : x))
          else state.likeness.people.push({ ...structuredClone(p), id: `person-${++counter}` })
          return structuredClone(state.likeness.people)
        },
        async remove(id) {
          call('likeness.people.remove')
          state.likeness.people = state.likeness.people.filter((x) => x.id !== id)
          return structuredClone(state.likeness.people)
        },
        async pick(kind) {
          call(`likeness.people.pick:${kind}`)
          return [...state.likeness.nextPick]
        }
      },
      async list() {
        return structuredClone(state.likeness.records)
      },
      async get(testId) {
        call(`likeness.get:${testId}`)
        if (state.likeness.failGet) throw new Error('The scores could not be read')
        return structuredClone(state.likeness.records.find((r) => r.testId === testId) ?? null)
      },
      async score(testId, personId) {
        call(`likeness.score:${testId}`)
        state.likeness.scoredWith.push({ testId, personId })
      },
      async cancel(testId) {
        call(`likeness.cancel:${testId}`)
      },
      async redrawGrid(testId) {
        call(`likeness.redrawGrid:${testId}`)
      }
    },
    clipUpscale: {
      async state() {
        call('clipUpscale.state')
        return { ...state.clipUpscale.upscaler }
      },
      async list() {
        return structuredClone(state.clipUpscale.list)
      },
      async add(itemIds, how) {
        call(`clipUpscale.add:${itemIds.join(',')}:${how.size}:${how.speed}`)
        failClipUpscale()
        const { upscaler } = state.clipUpscale
        if (!upscaler.ok) throw new Error(upscaler.reason)
        const clips = itemIds.map(itemOrThrow)
        if (clips.some((i) => i.kind !== 'video')) throw new Error('Only clips can be upscaled here.')
        if (clips.some((i) => i.upscaled)) throw new Error(ALREADY_UPSCALED)
        const busy = new Set(state.clipUpscale.list.filter((u) => u.state === 'waiting' || u.state === 'running').map((u) => u.itemId))
        const fresh = clips.filter((i) => !busy.has(i.id))
        for (const i of fresh) {
          state.clipUpscale.list.unshift({
            id: `up-${++counter}`,
            itemId: i.id,
            title: String(i.settings.values.prompt ?? ''),
            how: { ...how },
            state: 'waiting',
            auto: false,
            addedAt: Date.now(),
            doing: 'Waiting for ComfyUI to finish its work'
          })
        }
        emitClipUpscales()
        return { added: fresh.length }
      },
      async cancel(id) {
        call(`clipUpscale.cancel:${id}`)
        setClipUpscale(id, { state: 'cancelled', doing: undefined, progress: undefined, left: undefined, finishedAt: Date.now() })
      },
      async retry(id) {
        call(`clipUpscale.retry:${id}`)
        setClipUpscale(id, { state: 'waiting', error: undefined, finishedAt: undefined, doing: 'Waiting for ComfyUI to finish its work' })
      },
      async clearFinished() {
        call('clipUpscale.clearFinished')
        state.clipUpscale.list = state.clipUpscale.list.filter((u) => u.state === 'waiting' || u.state === 'running')
        emitClipUpscales()
      },
      async getSettings() {
        return { ...state.clipUpscale.settings }
      },
      async setSettings(settings) {
        call(`clipUpscale.setSettings:${settings.auto}:${settings.size}:${settings.speed}`)
        failClipUpscale()
        state.clipUpscale.settings = { ...settings }
        return { ...settings }
      }
    },
    notifications: {
      async get() {
        return { ...notifications }
      },
      async set(settings) {
        call(`notifications.set:${settings.rental}`)
        notifications.rental = settings.rental
        return { ...notifications }
      },
      async test() {
        call('notifications.test')
        return { error: null }
      }
    },
    on: {
      openPage(cb) {
        openPageCbs.add(cb)
        return () => openPageCbs.delete(cb)
      },
      likeness(cb) {
        likenessCbs.add(cb)
        return () => likenessCbs.delete(cb)
      },
      clipUpscales(cb) {
        clipUpscaleCbs.add(cb)
        return () => clipUpscaleCbs.delete(cb)
      },
      sendTo(cb) {
        sendToCbs.add(cb)
        return () => sendToCbs.delete(cb)
      },
      jobs(cb) {
        jobsCbs.add(cb)
        return () => jobsCbs.delete(cb)
      },
      preview(cb) {
        previewCbs.add(cb)
        return () => previewCbs.delete(cb)
      },
      servers(cb) {
        serverCbs.add(cb)
        return () => serverCbs.delete(cb)
      },
      libraryAdded(cb) {
        addedCbs.add(cb)
        return () => addedCbs.delete(cb)
      },
      tests(cb) {
        testsCbs.add(cb)
        return () => testsCbs.delete(cb)
      },
      phoneStatus(cb) {
        phoneCbs.add(cb)
        return () => phoneCbs.delete(cb)
      },
      rental(cb) {
        rentalCbs.add(cb)
        return () => rentalCbs.delete(cb)
      }
    }
  }

  const fake: FakeControls = {
    state,
    rental: rentalFake.controls,
    openPage(page) {
      openPageCbs.forEach((cb) => cb(page))
    },
    setOnline(serverId, online) {
      const s = state.statuses.find((x) => x.id === serverId)
      if (s) s.online = online
      emitServers()
    },
    setMissing(serverId, files) {
      state.missing[serverId] = files
    },
    emitJobs,
    sendJobs,
    emitPreview(frame) {
      previewCbs.forEach((cb) => cb(frame))
    },
    emitServers,
    emitSendTo: () => sendToCbs.forEach((cb) => cb()),
    emitLibraryAdded: emitAdded,
    advance,
    advanceTests,
    emitTests,
    emitLikeness,
    emitClipUpscales,
    setClipUpscale,
    finishClipUpscale(id) {
      const entry = state.clipUpscale.list.find((u) => u.id === id)
      if (!entry) throw new Error(`No upscale ${id}`)
      const item = makeUpscaledItem(itemOrThrow(entry.itemId), entry.how)
      state.items.unshift(item)
      setClipUpscale(id, { state: 'done', resultId: item.id, finishedAt: Date.now(), doing: undefined, progress: undefined, left: undefined })
      emitAdded([item])
      return item
    },
    startAuto(ms) {
      const t = setInterval(() => {
        advanceTests()
        const running = state.jobs.find((j) => j.state === 'running')
        if (running?.progress && running.progress.value < running.progress.max - 4) {
          running.progress = { ...running.progress, value: running.progress.value + 4 }
          previewCbs.forEach((cb) =>
            cb({ jobId: running.id, serverId: running.serverId ?? '', mime: 'image/jpeg', dataUrl: svgDataUrl(`step ${running.progress?.value}`) })
          )
          emitJobs()
        } else advance()
      }, ms)
      return () => clearInterval(t)
    }
  }

  built = true
  return Object.assign(api, { fake }) as FakeStudio
}
