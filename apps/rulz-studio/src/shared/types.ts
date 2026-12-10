// RulZ Studio: the shared contract. Every module and the renderer code against these types.
// Changing a type here is an interface change: the orchestrator owns this file.

// ---------------------------------------------------------------------------------------------
// ComfyUI job format (what POST /prompt takes): node id -> { class_type, inputs }.
// An input value is a literal or a link [sourceNodeId, outputIndex].
// ---------------------------------------------------------------------------------------------
export type ApiLink = [string, number]
export type ApiInputValue = string | number | boolean | null | ApiLink | unknown[] | Record<string, unknown>
export interface ApiNode {
  class_type: string
  inputs: Record<string, ApiInputValue>
  _meta?: { title?: string; [k: string]: unknown }
}
export type ApiGraph = Record<string, ApiNode>

// ---------------------------------------------------------------------------------------------
// Servers
// ---------------------------------------------------------------------------------------------
export interface ServerConfig {
  id: string // stable: 'launcher:<profile name>' or 'manual:<url>'
  name: string // shown in the UI, e.g. "5060 Ti (:8188)"
  url: string // http://127.0.0.1:8188, no trailing slash
  source: 'launcher' | 'manual'
  enabled: boolean
  /** Linux path of the ComfyUI folder when the server runs in this PC's WSL (e.g. /home/<user>/ComfyUI);
   *  lets Studio read LoRA headers over \\wsl.localhost. Undefined for remote servers. */
  wslComfyRoot?: string
  wslDistro?: string // e.g. 'Ubuntu-24.04'
}

export interface ServerStatus {
  id: string
  online: boolean
  error?: string
  checkedAt: number // ms epoch
  comfyVersion?: string
  gpuName?: string // from /system_stats devices[0].name, cleaned ("NVIDIA GeForce RTX 5060 Ti" -> "RTX 5060 Ti")
  vramTotalMiB?: number
  vramFreeMiB?: number
  ramTotalGiB?: number
  ramFreeGiB?: number
  queueRunning: number // all clients
  queuePending: number // all clients
  studioRunning: number // Studio's own jobs on this server
  studioPending: number
  otherJobs: number // jobs of other programs (running + pending), never touched
  /** What Studio last ran here (model affinity); undefined after a restart of Studio until a job runs. */
  heldModelKey?: string
}

// ---------------------------------------------------------------------------------------------
// Recipes (files in apps/rulz-studio/recipes/*.json, validated on load)
// ---------------------------------------------------------------------------------------------
export interface NodeInputRef {
  node: string
  input: string
}

export type ParamKey =
  | 'prompt'
  | 'negative'
  | 'seed'
  | 'steps'
  | 'guidance'
  | 'sampler'
  | 'scheduler'
  | 'width'
  | 'height'
  | 'shift'

export interface RecipeParam {
  key: ParamKey
  label: string
  kind: 'text' | 'int' | 'float' | 'choice' | 'seed'
  /** Every place the value is written. Each target must be a literal input in `graph` (never a link). */
  targets: NodeInputRef[]
  default: string | number
  min?: number
  max?: number
  step?: number
  /** For kind 'choice'. When omitted, the allowed choices come from the server's object info for the first target. */
  choices?: string[]
  advanced?: boolean // shown under "More settings"
}

export interface ModelSlot {
  /** e.g. 'diffusion', 'textEncoder', 'vae' */
  slot: string
  label: string
  target: NodeInputRef // e.g. { node: '1', input: 'unet_name' }
  folder: 'diffusion_models' | 'text_encoders' | 'vae' | 'checkpoints' | 'loras' | 'upscale_models'
  /** Regex (JS source, case-insensitive) a server file name must match to be offered for this slot. */
  filter?: string
}

export interface RecipeVariant {
  id: string // 'turbo', 'base'
  label: string
  /** Default file per model slot (server-relative name, as /models/<folder> lists it). */
  models: Record<string, string>
  /** Parameter defaults for this variant (override RecipeParam.default). */
  defaults: Partial<Record<ParamKey, string | number>>
  /** Fallback only: WSL RAM a first load takes, GiB, used when the model files' sizes cannot be read (remote
   *  server). The scheduler normally sums the chosen files' sizes (measured: Krea 2 Turbo used 16.8 GiB). */
  ramGiB: number
  /** VRAM the variant needs free on a card that does not hold it yet, MiB. */
  vramMiB: number
  /** true when a model file is nvfp4: route to a card with native nvfp4 (RTX 50xx) when one is up. */
  prefersNvfp4?: boolean
  /** Parameters this variant hides (e.g. negative for distilled models). */
  hide?: ParamKey[]
}

export interface LoraChain {
  /** The MODEL output the first LoRA loader takes. */
  from: ApiLink
  /** Inputs that took `from` in `graph`; after inserting LoRAs they take the last loader's output. */
  to: NodeInputRef[]
}

/** One recipe = one graph. Models whose graphs differ (Qwen-Image 2.1 base uses KSampler, Turbo uses ManualSigmas +
 *  SamplerCustomAdvanced) are separate recipes of the same family; the Create page groups recipes by family.
 *  Variants of one recipe differ only in model files and defaults. */
export interface Recipe {
  id: string // 'krea2-turbo-t2i'
  version: number // bump when graph or targets change
  family: Family
  task: 'text-to-image'
  label: string // 'Krea 2'
  /** Where the graph came from, for the record: 'comfyui template image_krea2_turbo_t2i (templates 0.11.131), pruned'. */
  source: string
  graph: ApiGraph
  params: RecipeParam[]
  modelSlots: ModelSlot[]
  variants: RecipeVariant[]
  loraChain: LoraChain
  output: { node: string; input: 'filename_prefix'; kind: 'image' }
  /** Size presets [w, h]; the first is the default. */
  sizes: [number, number][]
  /** Sent as extra_data.preview_method with every job (G3: without it the server sends no previews). */
  previewMethod: 'auto' | 'latent2rgb' | 'taesd' | 'none'
}

export type Family = 'krea2' | 'qwen-image-2.1' | 'minimax-h3-image' | (string & {})

export interface RecipeSummary {
  id: string
  version: number
  family: Family
  label: string
  task: Recipe['task']
  params: RecipeParam[]
  modelSlots: ModelSlot[]
  variants: RecipeVariant[]
  sizes: [number, number][]
}

/** Result of checking a recipe (or a filled job) against one server. */
export interface RecipeCheck {
  serverId: string
  ok: boolean
  missingNodes: string[] // class_type names the server lacks
  missingModels: { folder: string; file: string }[]
  badValues: { node: string; input: string; value: unknown; reason: string }[]
}

// ---------------------------------------------------------------------------------------------
// LoRAs
// ---------------------------------------------------------------------------------------------
export type AdapterType = 'lora' | 'lokr' | 'loha' | 'oft' | 'boft' | 'rulz-combined' | 'unknown'

export interface LoraInfo {
  file: string // server-relative name under loras/, e.g. 'krea2/x.safetensors'
  family?: Family
  familySource: 'notes' | 'folder' | 'layers' | 'unknown'
  adapter: AdapterType
  /** Trigger words to offer, best source first (Studio's own list, Model Library, training notes). */
  triggers: string[]
  triggerSource: 'studio' | 'model-library' | 'notes' | 'none'
  /** Stable key for Studio's own trigger-word list: sha256 of the safetensors header bytes (hex), when readable. */
  headerHash?: string
  sizeBytes?: number
}

export interface LoraPick {
  file: string
  strength: number
  /** The trigger words in effect for this job (after the user switched some off). */
  triggers: string[]
}

// ---------------------------------------------------------------------------------------------
// Jobs and batches
// ---------------------------------------------------------------------------------------------
export type SeedMode = 'random' | 'fixed' | 'increment'
/** Seeds are integers 0..MAX_SEED (JSON-safe). */
export const MAX_SEED = Number.MAX_SAFE_INTEGER
export type GpuChoice = 'both' | string // 'both' or a ServerConfig.id

/** Everything needed to render one picture again. Stored in the settings file next to each result. */
export interface JobSettings {
  recipeId: string
  recipeVersion: number
  variantId: string
  /** Final values, by ParamKey (seed included, prompt WITHOUT trigger words). */
  values: Partial<Record<ParamKey, string | number>>
  /** Chosen file per model slot. */
  models: Record<string, string>
  loras: LoraPick[]
}

export interface BatchRequest {
  settings: JobSettings // values.seed is the first seed
  count: number // 1..64
  seedMode: SeedMode
  gpu: GpuChoice
}

export type JobState = 'waiting' | 'queued' | 'running' | 'collecting' | 'done' | 'failed' | 'cancelled'

export interface Job {
  id: string // 'yyyyMMdd-HHmmss-<4 base36>', unique; also the output file prefix 'RulZ Studio/<id>'
  batchId: string
  index: number // 0-based within the batch
  settings: JobSettings // with this job's final seed
  /** The prompt actually sent: trigger words + ', ' + prompt (triggers first, de-duplicated). */
  sentPrompt: string
  state: JobState
  serverId?: string
  promptId?: string
  pinnedServerId?: string // gpu choice was a single server
  waitReason?: string // shown in the queue while state is 'waiting'
  createdAt: number
  queuedAt?: number
  startedAt?: number
  finishedAt?: number
  progress?: { value: number; max: number; node?: string }
  error?: string
  resultIds: string[] // LibraryItem ids
}

export interface PreviewFrame {
  jobId: string
  serverId: string
  mime: 'image/jpeg' | 'image/png'
  dataUrl: string
}

/** Jobs of other programs on a server, listed but never touched. */
export interface OtherJob {
  serverId: string
  promptId: string
  state: 'running' | 'pending'
}

// ---------------------------------------------------------------------------------------------
// Library
// ---------------------------------------------------------------------------------------------
export interface LibraryItem {
  id: string // = '<jobId>-<n>' (n = 1-based output index)
  file: string // absolute path of the picture in the library folder
  sidecar: string // absolute path of the settings file (<same name>.json)
  kind: 'image'
  width: number
  height: number
  createdAt: number
  jobId: string
  batchId: string
  promptId: string
  settings: JobSettings
  sentPrompt: string
  family: Family
  recipeLabel: string
  server: { id: string; name: string; url: string; gpuName?: string }
  timings: { queuedAt?: number; startedAt?: number; finishedAt?: number; execS?: number }
  rating: number // 0..5
  tags: string[]
  /** Use these settings pins the new job to this server when it is online (G2 did not show that both cards give
   *  the same picture for the same seed). */
  /** The job ComfyUI ran (also embedded in the PNG by ComfyUI). */
  apiPrompt: ApiGraph
}

export interface LibraryQuery {
  text?: string // in prompt
  family?: Family
  recipeId?: string
  lora?: string // file name contains
  model?: string // diffusion file contains
  tag?: string
  minRating?: number
  from?: number // ms epoch
  to?: number
  sort?: 'newest' | 'oldest' | 'rating'
  offset?: number
  limit?: number // default 200
}

export interface LibraryPage {
  items: LibraryItem[]
  total: number
}

// ---------------------------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------------------------
export interface StudioSettings {
  theme: 'dark' | 'light'
  libraryDir: string // default <Documents>\RulZ Studio
  /** Studio's ComfyUI client id, made once and kept, so a restart sees its own jobs' events again. */
  clientId: string
  manualServers: { name: string; url: string; wslComfyRoot?: string; wslDistro?: string }[]
  disabledServerIds: string[]
  /** Minimum WSL RAM that must stay free after a model load, GiB (default 12). */
  ramMarginGiB: number
  defaultGpu: GpuChoice // default 'both'
  last?: { recipeId: string; settings: JobSettings; count: number; seedMode: SeedMode; gpu: GpuChoice }
}

// ---------------------------------------------------------------------------------------------
// Hand-off to other suite apps
// ---------------------------------------------------------------------------------------------
export interface HandoffTargets {
  imageTournament?: string // exe path when installed
  imageGrid?: string
  comfyLauncher?: string
}
