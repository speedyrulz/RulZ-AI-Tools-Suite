// A fake RecipeService, and a harness that wires a real scheduler and library to fake servers.
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import type {
  ApiGraph,
  BatchRequest,
  ClipInfo,
  InputInfo,
  InputRef,
  Job,
  JobSettings,
  LibraryItem,
  LoraInfo,
  PreviewFrame,
  Recipe,
  ServerConfig,
  ServerStatus,
  StudioSettings
} from '@shared/types'
import { createHash } from 'node:crypto'
import { clipUploadName } from '@shared/types'
import type { BuiltJob, InputStore, RecipeService, ServerHandle } from '../../src/main/contracts'
import { jobInputRefs } from '../../src/main/recipes/build'
import { createLibrary } from '../../src/main/library'
import type { Library } from '../../src/main/contracts'
import { createScheduler, type QueueDone, type SchedulerExtras, type StudioScheduler } from '../../src/main/scheduler'
import { FakeComfy, makeTempDir, removeDir, type FakeComfyOptions } from './fakeClient'

export const GIB = 1024 ** 3

export function makeRecipe(): Recipe {
  const graph: ApiGraph = {
    '1': { class_type: 'Loader', inputs: { unet_name: 'x' } },
    '3': { class_type: 'KSampler', inputs: { seed: 0, model: ['1', 0] } },
    '9': { class_type: 'SaveImage', inputs: { filename_prefix: 'RulZ Studio/x', images: ['3', 0] } }
  }
  const variant = (id: string, extra: object = {}): Recipe['variants'][number] => ({
    id,
    label: id,
    models: { diffusion: 'example_diffusion.safetensors', textEncoder: 'example_te.safetensors' },
    defaults: {},
    ramGiB: 17,
    vramMiB: 12000,
    ...extra
  })
  return {
    id: 'test-recipe',
    version: 1,
    family: 'testfam',
    task: 'text-to-image',
    label: 'Test Recipe',
    source: 'tests',
    graph,
    params: [],
    modelSlots: [],
    variants: [variant('turbo'), variant('fp4', { prefersNvfp4: true }), variant('other', {})],
    loraChain: { from: ['1', 0], to: [] },
    output: { node: '9', input: 'filename_prefix', kind: 'image' },
    sizes: [[1024, 1024]],
    previewMethod: 'latent2rgb'
  }
}

/** An edit recipe on the same model files as makeRecipe(): an inpaint with a picture and a mask (M3). */
export function makeEditRecipe(): Recipe {
  const r = makeRecipe()
  r.id = 'test-edit'
  r.task = 'inpaint'
  r.label = 'Test Edit'
  r.graph['20'] = { class_type: 'LoadImage', inputs: { image: 'x.png' } }
  r.graph['21'] = { class_type: 'LoadImageMask', inputs: { image: 'x.png', channel: 'red' } }
  r.params = [
    ...PROMPT_SEED,
    { key: 'image', label: 'Picture', kind: 'image', targets: [{ node: '20', input: 'image' }], default: '' },
    { key: 'mask', label: 'Mask', kind: 'mask', targets: [{ node: '21', input: 'image' }], default: '' }
  ]
  return r
}

/** The prompt and seed params the scheduler's fake recipes have (it writes seeds only into recipes with one). */
const PROMPT_SEED: Recipe['params'] = [
  { key: 'prompt', label: 'Prompt', kind: 'text', targets: [{ node: '3', input: 'seed' }], default: '' },
  { key: 'seed', label: 'Seed', kind: 'seed', targets: [{ node: '3', input: 'seed' }], default: 0 }
]

/** A plain upscale (M3): a picture, no prompt and no seed. */
export function makeUpscaleRecipe(): Recipe {
  const r = makeRecipe()
  r.id = 'test-upscale'
  r.task = 'upscale'
  r.label = 'Test Upscale'
  r.graph['20'] = { class_type: 'LoadImage', inputs: { image: 'x.png' } }
  r.params = [{ key: 'image', label: 'Picture', kind: 'image', targets: [{ node: '20', input: 'image' }], default: '' }]
  return r
}

/** A video recipe (M4): its output node is a SaveVideo, and its only variant needs an RTX 50 card. */
export function makeVideoRecipe(): Recipe {
  const r = makeRecipe()
  r.id = 'test-video'
  r.family = 'testvideo'
  r.task = 'text-to-video'
  r.label = 'Test Video'
  r.graph['9'] = { class_type: 'SaveVideo', inputs: { filename_prefix: 'RulZ Studio/x', video: ['3', 0], format: 'auto', codec: 'auto' } }
  r.params = [...PROMPT_SEED]
  r.variants = [{ ...r.variants[0], id: 'rtx50', label: 'RTX 50', ramGiB: 40, vramMiB: 14000, prefersNvfp4: true, requiresRtx50: true }]
  r.output.kind = 'video'
  return r
}

/** An extension of a clip (M4): the video recipe plus a LoadVideo, with the size and length params the real one has. */
export function makeExtendRecipe(): Recipe {
  const r = makeVideoRecipe()
  r.id = 'test-extend'
  r.task = 'extend-video'
  r.label = 'Test Extend'
  r.graph['20'] = { class_type: 'LoadVideo', inputs: { file: '' } }
  r.graph['32'] = { class_type: 'EmptyImage', inputs: { width: 1024, height: 1024 } }
  r.params = [
    ...PROMPT_SEED,
    { key: 'width', label: 'Width', kind: 'int', targets: [{ node: '9', input: 'width' }, { node: '32', input: 'width' }], default: 1024, min: 256, max: 1536, step: 32 },
    { key: 'height', label: 'Height', kind: 'int', targets: [{ node: '9', input: 'height' }, { node: '32', input: 'height' }], default: 1024, min: 256, max: 1536, step: 32 },
    { key: 'length', label: 'Length (frames)', kind: 'int', targets: [{ node: '9', input: 'length' }], default: 141, min: 56, max: 362, step: 17 },
    { key: 'clip', label: 'Clip to extend', kind: 'video', targets: [{ node: '20', input: 'file' }], default: '' }
  ]
  r.graph['9'].inputs.width = 1024
  r.graph['9'].inputs.height = 1024
  r.graph['9'].inputs.length = 141
  return r
}

export function makeExtendSettings(clip: string, over: Partial<JobSettings> = {}): JobSettings {
  return makeSettings({
    recipeId: 'test-extend',
    variantId: 'rtx50',
    values: { prompt: 'she keeps walking', seed: 5, width: 1024, height: 1024, length: 141, clip },
    ...over
  })
}

export function makeVideoSettings(over: Partial<JobSettings> = {}): JobSettings {
  return makeSettings({ recipeId: 'test-video', variantId: 'rtx50', values: { prompt: 'a gull over the sea', seed: 5, width: 1024, height: 1024, length: 124 }, ...over })
}

export function makeSettings(over: Partial<JobSettings> = {}): JobSettings {
  return {
    recipeId: 'test-recipe',
    recipeVersion: 1,
    variantId: 'turbo',
    values: { prompt: 'a cat on a roof', seed: 100, steps: 8 },
    models: { diffusion: 'example_diffusion.safetensors', textEncoder: 'example_te.safetensors' },
    loras: [],
    ...over
  }
}

export interface FakeRecipeService extends RecipeService {
  buildCalls: string[]
  /** Makes build() throw for settings where this returns a message. */
  failWhen?: (s: JobSettings) => string | undefined
}

export function createFakeRecipes(): FakeRecipeService {
  const recipe = makeRecipe()
  recipe.params = [...PROMPT_SEED]
  const edit = makeEditRecipe()
  const upscale = makeUpscaleRecipe()
  const video = makeVideoRecipe()
  const extend = makeExtendRecipe()
  const all = [recipe, edit, upscale, video, extend]
  const svc: FakeRecipeService = {
    buildCalls: [],
    list: () => all,
    get: (id) => all.find((r) => r.id === id),
    check: (_graph, _info, _lists, serverId) => ({ serverId, ok: true, missingNodes: [], missingModels: [], badValues: [] }),
    build(settings, jobId): BuiltJob {
      svc.buildCalls.push(jobId)
      const fail = svc.failWhen?.(settings)
      if (fail) throw new Error(fail)
      const r = all.find((x) => x.id === settings.recipeId) ?? recipe
      const graph = structuredClone(r.graph)
      const inputs = jobInputRefs(r, settings)
      if (r === edit) {
        graph['20'].inputs.image = `rulz-studio/${String(settings.values.image).slice(6)}.png`
        graph['21'].inputs.image = `rulz-studio/${String(settings.values.mask).slice(6)}.png`
      }
      if (r === extend) {
        graph['20'].inputs.file = clipUploadName(String(settings.values.clip))
        graph['32'].inputs.width = Number(settings.values.width)
        graph['32'].inputs.height = Number(settings.values.height)
      }
      if (r === upscale) graph['20'].inputs.image = `rulz-studio/${String(settings.values.image).slice(6)}.png`
      graph['1'].inputs.unet_name = settings.models.diffusion
      graph['3'].inputs.seed = Number(settings.values.seed ?? 0)
      graph['9'].inputs.filename_prefix = `RulZ Studio/${jobId}`
      const models = [
        { folder: 'diffusion_models', file: settings.models.diffusion },
        { folder: 'text_encoders', file: settings.models.textEncoder },
        ...settings.loras.map((l) => ({ folder: 'loras', file: l.file }))
      ]
      // like build.ts: the base files only (LoRAs do not change which big files stay loaded)
      const base = models.filter((m) => m.folder !== 'loras').map((m) => m.file)
      const key = `${settings.variantId}|${base.sort().join('|')}`
      return { graph, sentPrompt: String(settings.values.prompt ?? ''), models, modelKey: key, inputs }
    }
  }
  return svc
}

/** An in-memory InputStore (M3): add() keeps bytes by their sha256; `drop` forgets a file (deleted from disk). */
export interface FakeInputStore extends InputStore {
  files: Map<InputRef, Uint8Array>
  /** Stored clips (M3 extension): putClip() keeps the bytes under 'clip:<sha256>' with the facts given. */
  clips: Map<string, ClipInfo>
  putClip(bytes: Uint8Array, facts: { width: number; height: number; frames: number; joins?: number[] }): string
  reads: InputRef[]
  /** read() waits for this before it answers. */
  readGate?: Promise<void>
  drop(ref: InputRef): void
}

export function createFakeInputs(): FakeInputStore {
  const files = new Map<InputRef, Uint8Array>()
  const kinds = new Map<InputRef, InputInfo['kind']>()
  const clips = new Map<string, ClipInfo>()
  const store: FakeInputStore = {
    files,
    clips,
    reads: [],
    async add(png, kind) {
      const ref = `input:${createHash('sha256').update(png).digest('hex')}`
      files.set(ref, png)
      kinds.set(ref, kind)
      return { ref, kind, width: 64, height: 48, bytes: png.length }
    },
    async addFile() {
      throw new Error('not in the fake')
    },
    async addClip() {
      throw new Error('not in the fake: put the clip in with putClip()')
    },
    clipInfo(ref) {
      const c = clips.get(ref)
      return c && files.has(ref) ? { ...c, joins: [...c.joins], bytes: (files.get(ref) as Uint8Array).length } : null
    },
    putClip(bytes, facts) {
      const ref = `clip:${createHash('sha256').update(bytes).digest('hex')}`
      files.set(ref, bytes)
      clips.set(ref, { ref, width: facts.width, height: facts.height, frames: facts.frames, joins: facts.joins ?? [], bytes: bytes.length })
      return ref
    },
    info(ref) {
      const b = files.get(ref)
      return b && !ref.startsWith('clip:') ? { ref, kind: kinds.get(ref) ?? 'image', width: 64, height: 48, bytes: b.length } : null
    },
    path: () => null,
    async read(ref) {
      store.reads.push(ref)
      if (store.readGate) await store.readGate
      return files.get(ref) ?? null
    },
    drop(ref) {
      files.delete(ref)
    }
  }
  return store
}

/** Deterministic random numbers (mulberry32). */
export function seededRandom(seed = 1): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export interface HarnessOptions {
  servers?: FakeComfyOptions[]
  settings?: Partial<StudioSettings>
  /** Size of each model file the fake fileSize reports, GiB (default 8: two files = 16 GiB). */
  fileGiB?: number | undefined
  pollMs?: number
  random?: () => number
  now?: () => number
  collectAttempts?: number
  collectRetryMs?: number
  /** Reuse folders of an earlier harness (a restart of the app). */
  dirs?: { root: string; appData: string }
  /** Reuse the servers of an earlier harness too (they keep their history and files). */
  fakes?: FakeComfy[]
  loraInfo?: (file: string) => LoraInfo | undefined
  /** Runs inside every fileSize call (the scheduler awaits it), e.g. to change a server while a pass is busy. */
  fileSizeHook?: (file: string) => void | Promise<void>
  postTimeoutMs?: number
  stopWaitMs?: number
  /** M3: the input store the scheduler reads uploads from (none: jobs with inputs are refused). */
  inputs?: InputStore
  uploadRetryMs?: number
  uploadTimeoutMs?: number
  /** Called when the queue runs empty (job notes). */
  onQueueDone?: (r: QueueDone) => void
  /** The rented card's manager, and the LoRA list read before its jobs are built. */
  rental?: SchedulerExtras['rental']
  readLoras?: SchedulerExtras['readLoras']
  workflows?: SchedulerExtras['workflows']
  /** Whether a LoRA test is still listed (none: every test counts as listed). */
  hasTest?: SchedulerExtras['hasTest']
}

export interface Harness {
  root: string
  appData: string
  settings: StudioSettings
  library: Library
  scheduler: StudioScheduler
  recipes: FakeRecipeService
  fakes: FakeComfy[]
  configs: ServerConfig[]
  /** What deps.servers() returns: remove one to switch its server off. */
  handles: ServerHandle[]
  /** File sizes by name; unset names report fileGiB. */
  sizes: Map<string, number | undefined>
  trashed: string[]
  jobsSeen: Job[][]
  previews: PreviewFrame[]
  statusSeen: ServerStatus[][]
  added: LibraryItem[][]
  submit(req: Partial<BatchRequest> & { count?: number }): { batchId: string; jobIds: string[] }
  job(id: string): Job
  /** Stops the scheduler and closes the library; removes the folders unless keep is true. */
  close(keep?: boolean): void
}

export function createHarness(o: HarnessOptions = {}): Harness {
  const root = o.dirs?.root ?? makeTempDir()
  const appData = o.dirs?.appData ?? join(root, 'appdata')
  mkdirSync(appData, { recursive: true })
  const settings: StudioSettings = {
    theme: 'dark',
    libraryDir: join(root, 'studio'),
    clientId: 'client-test',
    manualServers: [],
    disabledServerIds: [],
    ramMarginGiB: 12,
    defaultGpu: 'both',
    promptHelper: { url: 'http://127.0.0.1:1234', model: '' },
    ...o.settings
  }
  const specs = o.servers ?? [{ name: 'fast' }, { name: 'slow' }]
  const fakes = o.fakes ?? specs.map((s) => new FakeComfy(s))
  const configs: ServerConfig[] = fakes.map((_f, i) => ({
    id: `test:${specs[i].name ?? 'fake'}`,
    name: specs[i].name ?? 'fake',
    url: `http://127.0.0.1:${8188 + i}`,
    source: 'manual',
    enabled: true
  }))
  const handles: ServerHandle[] = fakes.map((f, i) => ({ config: configs[i], client: f }))
  const trashed: string[] = []
  const library = createLibrary({
    appDataDir: appData,
    getSettings: () => settings,
    trash: async (p) => {
      trashed.push(p)
    },
    makeThumbnail: async (_src, dest) => {
      mkdirSync(dirname(dest), { recursive: true })
      writeFileSync(dest, 'thumb')
    }
  })
  const recipes = createFakeRecipes()
  const sizes = new Map<string, number | undefined>()
  const fileGiB = 'fileGiB' in o ? o.fileGiB : 8
  const h: Harness = {
    root,
    appData,
    settings,
    library,
    recipes,
    fakes,
    configs,
    handles,
    sizes,
    trashed,
    jobsSeen: [],
    previews: [],
    statusSeen: [],
    added: [],
    scheduler: undefined as unknown as StudioScheduler,
    submit: (req) =>
      h.scheduler.submit({
        settings: req.settings ?? makeSettings(),
        count: req.count ?? 1,
        seedMode: req.seedMode ?? 'increment',
        gpu: req.gpu ?? 'both',
        ...(req.sourceItemId !== undefined ? { sourceItemId: req.sourceItemId } : {})
      }),
    job: (id) => {
      const j = h.scheduler.list().find((x) => x.id === id)
      if (!j) throw new Error(`No job ${id}`)
      return j
    },
    close: (keep = false) => {
      h.scheduler.stop()
      library.close()
      if (!keep) removeDir(root)
    }
  }
  h.scheduler = createScheduler({
    appDataDir: appData,
    servers: () => handles,
    recipes,
    library,
    loraInfo: o.loraInfo ?? (() => undefined),
    getSettings: () => settings,
    fileSize: async (_s, _folder, file) => {
      await o.fileSizeHook?.(file)
      if (sizes.has(file)) return sizes.get(file)
      return fileGiB === undefined ? undefined : fileGiB * GIB
    },
    onJobs: (j) => h.jobsSeen.push(j),
    onPreview: (f) => h.previews.push(f),
    onServers: (s) => h.statusSeen.push(s),
    onLibraryAdded: (i) => h.added.push(i),
    random: o.random ?? seededRandom(7),
    now: o.now,
    pollMs: o.pollMs ?? 600_000,
    collectAttempts: o.collectAttempts ?? 3,
    collectRetryMs: o.collectRetryMs ?? 10,
    postTimeoutMs: o.postTimeoutMs,
    stopWaitMs: o.stopWaitMs,
    inputs: o.inputs,
    uploadRetryMs: o.uploadRetryMs,
    uploadTimeoutMs: o.uploadTimeoutMs,
    onQueueDone: o.onQueueDone,
    rental: o.rental,
    readLoras: o.readLoras,
    workflows: o.workflows,
    hasTest: o.hasTest
  })
  return h
}
