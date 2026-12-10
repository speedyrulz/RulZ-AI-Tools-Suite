import type { StudioApi } from '@shared/ipc'
import {
  MAX_SEED,
  type BatchRequest,
  type HandoffTargets,
  type Job,
  type JobSettings,
  type LibraryItem,
  type LibraryPage,
  type LibraryQuery,
  type LoraInfo,
  type ParamKey,
  type PreviewFrame,
  type RecipeCheck,
  type RecipeParam,
  type RecipeSummary,
  type ServerConfig,
  type ServerStatus,
  type StudioSettings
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

export const FAKE_LORAS: LoraInfo[] = [
  { file: 'krea2/example_style.safetensors', family: 'krea2', familySource: 'folder', adapter: 'lora', triggers: ['examplestyle'], triggerSource: 'studio', sizeBytes: 150_000_000 },
  { file: 'krea2/example_detail.safetensors', family: 'krea2', familySource: 'notes', adapter: 'lokr', triggers: [], triggerSource: 'none', sizeBytes: 60_000_000 },
  { file: 'qwen21/example_person.safetensors', family: 'qwen-image-2.1', familySource: 'notes', adapter: 'lora', triggers: ['examplewoman', 'portrait photo'], triggerSource: 'notes', sizeBytes: 220_000_000 },
  { file: 'qwen21/example_combined.safetensors', family: 'qwen-image-2.1', familySource: 'layers', adapter: 'rulz-combined', triggers: ['examplecombo'], triggerSource: 'studio', sizeBytes: 310_000_000 },
  { file: 'h3image/example_h3.safetensors', family: 'minimax-h3-image', familySource: 'notes', adapter: 'lora', triggers: ['exampleh3'], triggerSource: 'studio', sizeBytes: 180_000_000 },
  { file: 'misc/example_unknown.safetensors', familySource: 'unknown', adapter: 'unknown', triggers: [], triggerSource: 'none', sizeBytes: 90_000_000 }
]

const FILES: Record<string, string[]> = {
  diffusion_models: [
    'krea2/example-krea2-turbo-int8.safetensors',
    'krea2/example-krea2-turbo-nvfp4.safetensors',
    'qwen21/example-qwen21-base.safetensors',
    'qwen21/example-qwen21-turbo.safetensors',
    'h3image/example-h3-image.safetensors',
    'h3image/example-h3-image-turbo.safetensors'
  ],
  text_encoders: ['example-krea2-te.safetensors', 'example-qwen21-te.safetensors', 'example-h3-te.safetensors'],
  vae: ['example-krea2-vae.safetensors', 'example-qwen21-vae.safetensors', 'example-h3-vae.safetensors'],
  loras: FAKE_LORAS.map((l) => l.file)
}

const DEFAULT_SETTINGS: StudioSettings = {
  theme: 'dark',
  libraryDir: 'D:\\Example\\RulZ Studio',
  clientId: 'test-client',
  manualServers: [],
  disabledServerIds: [],
  ramMarginGiB: 12,
  defaultGpu: 'both'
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
    base(2, { state: 'waiting', waitReason: 'Waiting for 11.3 GiB of free memory on the 4060 Ti (:8189)' })
  ]
}

// ---------------------------------------------------------------------------------------------
// The fake
// ---------------------------------------------------------------------------------------------
export interface FakeState {
  servers: ServerConfig[]
  statuses: ServerStatus[]
  recipes: RecipeSummary[]
  loras: LoraInfo[]
  files: Record<string, string[]>
  jobs: Job[]
  items: LibraryItem[]
  settings: StudioSettings
  targets: HandoffTargets
  /** serverId -> files that server lacks (makes recipes.check fail for it). */
  missing: Record<string, { folder: string; file: string }[]>
  submitted: BatchRequest[]
  queries: LibraryQuery[]
  trashed: string[]
  calls: string[]
}

export interface FakeControls {
  state: FakeState
  setOnline(serverId: string, online: boolean): void
  setMissing(serverId: string, files: { folder: string; file: string }[]): void
  emitJobs(): void
  emitPreview(frame: PreviewFrame): void
  emitServers(): void
  emitLibraryAdded(items: LibraryItem[]): void
  /** Moves the first running job to done (adding a picture), or starts the next queued one. Returns the new item. */
  advance(): LibraryItem | null
  /** Calls advance() every ms until the returned stop function runs. */
  startAuto(ms: number): () => void
}

export type FakeStudio = StudioApi & { fake: FakeControls }

type Listener<T> = (value: T) => void

function matches(item: LibraryItem, q: LibraryQuery): boolean {
  if (q.text && !String(item.settings.values.prompt ?? '').toLowerCase().includes(q.text.toLowerCase())) return false
  if (q.family && item.family !== q.family) return false
  if (q.recipeId && item.settings.recipeId !== q.recipeId) return false
  if (q.lora && !item.settings.loras.some((l) => l.file.toLowerCase().includes(q.lora!.toLowerCase()))) return false
  if (q.model && !Object.values(item.settings.models).some((m) => m.toLowerCase().includes(q.model!.toLowerCase()))) return false
  if (q.tag && !item.tags.includes(q.tag)) return false
  if (q.minRating !== undefined && item.rating < q.minRating) return false
  if (q.from !== undefined && item.createdAt < q.from) return false
  if (q.to !== undefined && item.createdAt > q.to) return false
  return true
}

export function createFakeStudio(): FakeStudio {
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
    calls: []
  }

  const jobsCbs = new Set<Listener<Job[]>>()
  const previewCbs = new Set<Listener<PreviewFrame>>()
  const serverCbs = new Set<Listener<ServerStatus[]>>()
  const addedCbs = new Set<Listener<LibraryItem[]>>()
  let counter = 100

  const call = (name: string): void => {
    state.calls.push(name)
  }
  const emitJobs = (): void => jobsCbs.forEach((cb) => cb(structuredClone(state.jobs)))
  const emitServers = (): void => serverCbs.forEach((cb) => cb(structuredClone(state.statuses)))
  const emitAdded = (items: LibraryItem[]): void => addedCbs.forEach((cb) => cb(structuredClone(items)))
  const itemOrThrow = (id: string): LibraryItem => {
    const item = state.items.find((i) => i.id === id)
    if (!item) throw new Error(`No picture ${id}`)
    return item
  }
  const onlineIds = (): string[] =>
    state.servers.filter((s) => s.enabled && state.statuses.find((t) => t.id === s.id)?.online).map((s) => s.id)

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
        createdAt: Date.now()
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
      next.serverId = next.serverId ?? onlineIds()[0]
      next.startedAt = Date.now()
      next.waitReason = undefined
      next.progress = { value: 0, max: 20 }
      emitJobs()
    }
    return null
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
      }
    },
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
      async setTriggers(file, words) {
        const l = state.loras.find((x) => x.file === file)
        if (!l) throw new Error(`No LoRA ${file}`)
        l.triggers = [...words]
        l.triggerSource = words.length ? 'studio' : l.triggerSource
        return structuredClone(l)
      }
    },
    queue: {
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
            resultIds: []
          })
        }
        emitJobs()
        return { batchId, jobIds }
      },
      async list() {
        return structuredClone(state.jobs)
      },
      async others() {
        return []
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
      async clearFinished() {
        state.jobs = state.jobs.filter((j) => ['queued', 'waiting', 'running', 'collecting'].includes(j.state))
        emitJobs()
      }
    },
    library: {
      async query(q) {
        state.queries.push(structuredClone(q))
        const all = state.items.filter((i) => matches(i, q))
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
      async imageGrid(ids) {
        call(`handoff.imageGrid:${ids.join(',')}`)
      },
      async openInComfy(id) {
        call(`handoff.openInComfy:${id}`)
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
    on: {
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
      }
    }
  }

  const fake: FakeControls = {
    state,
    setOnline(serverId, online) {
      const s = state.statuses.find((x) => x.id === serverId)
      if (s) s.online = online
      emitServers()
    },
    setMissing(serverId, files) {
      state.missing[serverId] = files
    },
    emitJobs,
    emitPreview(frame) {
      previewCbs.forEach((cb) => cb(frame))
    },
    emitServers,
    emitLibraryAdded: emitAdded,
    advance,
    startAuto(ms) {
      const t = setInterval(() => {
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

  return Object.assign(api, { fake }) as FakeStudio
}
