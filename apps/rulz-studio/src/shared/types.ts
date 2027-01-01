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
  id: string // stable: 'launcher:<profile name>', 'manual:<url>' or 'rental:<label>'
  name: string // shown in the UI, e.g. "5060 Ti (:8188)"
  url: string // http://127.0.0.1:8188, no trailing slash
  source: 'launcher' | 'manual' | 'rental'
  enabled: boolean
  /** Linux path of the ComfyUI folder when the server runs in this PC's WSL (e.g. /home/<user>/ComfyUI);
   *  lets Studio read LoRA headers over \\wsl.localhost. Undefined for remote servers. */
  wslComfyRoot?: string
  wslDistro?: string // e.g. 'Ubuntu-24.04'
  /** Windows folder of the ComfyUI install (e.g. C:\ai\ComfyUI) when the server runs on this PC outside WSL; lets Studio
   *  read model files and LoRA headers from disk. A server has this or the two WSL fields, never both. */
  comfyRoot?: string
  /** A rental: the computer it stands on, as a key for what is shared per machine (its address is a tunnel on 127.0.0.1). */
  machineId?: string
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
  // M3 edits
  | 'image' // the source picture: an InputRef
  | 'mask' // inpaint mask: an InputRef (white = change, black = keep; read from the red channel)
  | 'clip' // the clip an extension goes on from: a ClipRef
  | 'denoise' // 0..1, how much of the source is redrawn (image-to-image, inpaint, upscale second pass)
  | 'maskGrow' // pixels the mask is grown by before inpainting
  | 'maskBlend' // pixels the inpainted area is blended into the original over (soft edge)
  // M4 video
  | 'length' // frames of the clip (17 k + 5, 22..362; 24 frames per second)
  | 'knots' // the sampler's step knots on the 0..1000 grid, e.g. '1000, 750, 500, 250, 100, 40, 0'

export interface RecipeParam {
  key: ParamKey
  label: string
  /** 'image' and 'mask' hold an InputRef; the builder writes inputUploadName(ref) into a LoadImage / LoadImageMask
   *  literal, and the scheduler uploads the file to the chosen server just before sending (M3). 'video' holds a
   *  ClipRef and works the same way: clipUploadName(ref) goes into a LoadVideo literal. */
  kind: 'text' | 'int' | 'float' | 'choice' | 'seed' | 'image' | 'mask' | 'video'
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
  /** Fallback only: RAM a first load takes, GiB, used when the model files' sizes cannot be read (remote
   *  server). The scheduler normally sums the chosen files' sizes (measured: Krea 2 Turbo used 16.8 GiB). */
  ramGiB: number
  /** VRAM the variant needs free on a card that does not hold it yet, MiB. */
  vramMiB: number
  /** true when a model file is nvfp4: route to a card with native nvfp4 (RTX 50xx) when one is up. */
  prefersNvfp4?: boolean
  /** M4: a hard rule, not a preference: the variant runs only on an RTX 50 card (its text encoder is nvfp4). The
   *  scheduler never sends it to another card; the job waits ("needs an RTX 50 card") until one is up. */
  requiresRtx50?: boolean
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
  task: RecipeTask
  label: string // 'Krea 2'
  /** M5: a short note on the prompts this model likes, given to the prompt helper (LLM Suite) when it rewrites a
   *  prompt for the recipe's family. Optional; at most PROMPT_STYLE_MAX characters. */
  promptStyle?: string
  /** M3: shown with a 'Not tested yet' badge (edit recipes never rendered by the owner's tests). */
  untested?: boolean
  /** Where the graph came from, for the record: 'comfyui template image_krea2_turbo_t2i (templates 0.11.131), pruned'. */
  source: string
  graph: ApiGraph
  params: RecipeParam[]
  modelSlots: ModelSlot[]
  variants: RecipeVariant[]
  loraChain: LoraChain
  /** kind 'video' (M4): the node is a SaveVideo, and its .mp4 is filed in the library as a video. */
  output: { node: string; input: 'filename_prefix'; kind: 'image' | 'video' }
  /** Size presets [w, h]; the first is the default. */
  sizes: [number, number][]
  /** Sent as extra_data.preview_method with every job (G3: without it the server sends no previews). */
  previewMethod: 'auto' | 'latent2rgb' | 'taesd' | 'none'
}

export const PROMPT_STYLE_MAX = 800

/** M3: edits are recipes too, one per family and task. The Create and Test pages list only 'text-to-image'. */
export type RecipeTask = 'text-to-image' | 'image-to-image' | 'inpaint' | 'upscale' | 'edit' | 'text-to-video' | 'reference-to-video' | 'extend-video'

export type Family = 'krea2' | 'qwen-image-2.1' | 'minimax-h3-image' | 'minimax-h3-video' | (string & {})

export interface RecipeSummary {
  id: string
  version: number
  family: Family
  label: string
  task: Recipe['task']
  /** M5: see Recipe.promptStyle. */
  promptStyle?: string
  params: RecipeParam[]
  modelSlots: ModelSlot[]
  variants: RecipeVariant[]
  sizes: [number, number][]
  untested?: boolean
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

/** Wildcards: how the picks are made over a batch (one random pick per picture, or every combination once). */
export type PickMode = 'random' | 'every'

/** The prompt text with its `{a|b}` and `__list__` groups, and what is needed to make the same picks again. Kept on
 *  a job and on its picture; the prompt that was really sent stays in `sentPrompt` and the settings. */
export interface PromptPattern {
  text: string
  mode: PickMode
  /** The first seed of the batch (the picks of random mode come from it and the picture's place in the batch). */
  seed: number
  seedMode: SeedMode
  /** How many pictures the batch made. */
  count: number
}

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
  /** A saved ComfyUI workflow run as a form (recipeId 'workflow'): the snapshot it was made from (sha256 of its file in
   *  <libraryDir>/Workflows), the workflow's name, and every value by field id. The job is built from this block alone;
   *  values, models and loras above are then only copies for the gallery's search. Never sent to the phone. */
  workflow?: { snapshot: string; name: string; values: Record<string, string | number | boolean> }
}

export interface BatchRequest {
  settings: JobSettings // values.seed is the first seed
  count: number // 1..64
  seedMode: SeedMode
  gpu: GpuChoice
  /** M3: the gallery picture an edit started from (dropped by the scheduler when the library no longer has it). */
  sourceItemId?: string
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
  /** Only in what the window is sent, never saved: the job waits for RAM while the ComfyUI named here is idle, so the
   *  pages offer to have it let go of the models it keeps loaded. */
  canFreeMemory?: string
  createdAt: number
  queuedAt?: number
  startedAt?: number
  finishedAt?: number
  progress?: { value: number; max: number; node?: string }
  /** M4: set at the job's first progress event (`startedAt`, ms) and when the last step is reported (`doneAt`). A video
   *  job then spends about a minute decoding without any event, so the pages say "Decoding" from `doneAt` on. */
  sampling?: { startedAt: number; doneAt?: number }
  error?: string
  resultIds: string[] // LibraryItem ids
  /** Set for the cells of a LoRA test (M2): the library files the result with this test id. */
  testId?: string
  /** Tags the library gives each result when it is filed (M2: tests tag their cells). */
  tags?: string[]
  /** M3: the gallery picture an edit started from (filed on the result as LibraryItem.sourceItemId). */
  sourceItemId?: string
  /** Wildcards: the prompt text this job's prompt was picked from (filed on the result as LibraryItem.promptPattern). */
  promptPattern?: PromptPattern
}

/** Queue jobs whose settings differ (one per test cell). Seeds are used exactly as given. */
export interface JobListRequest {
  jobs: { settings: JobSettings; promptPattern?: PromptPattern }[] // 1..400 (the window's prompt batches hold 1..64)
  gpu: GpuChoice
  /** M5: the gallery picture the jobs started from (a reference video), copied to each job like BatchRequest's. */
  sourceItemId?: string
  testId?: string
  tags?: string[]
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
  /** 'grid' = the labelled picture of a LoRA test (id '<testId>-1', jobId = batchId = testId, promptId '',
   *  settings = the test's base settings, apiPrompt {}); its sidecar also holds `test` (the TestRun). */
  kind: 'image' | 'grid' | 'video'
  /** M4: a video's own facts (kind 'video': `file` is the .mp4, width and height are its picture size). */
  video?: VideoInfo
  /** An extended clip: the frame each added part starts at, oldest first ([124, 226] = a 124-frame clip extended
   *  twice). `sourceItemId` is the clip it went on from. */
  clip?: { joins: number[] }
  /** A clip RulZ Video Upscaler made bigger (src/shared/clipUpscale.ts): `sourceItemId` is the clip it was made from. It
   *  cannot be extended. */
  upscaled?: ClipUpscaleHow
  /** The LoRA test this picture belongs to (a cell or the grid itself). */
  testId?: string
  /** Grids only: the test as it was when the grid was saved (labels stay readable after the test is removed). */
  test?: TestRun
  /** M3: the gallery picture this edit started from (may since have been trashed). */
  sourceItemId?: string
  /** Wildcards: the prompt text with its groups, when the prompt of this picture was picked from one. */
  promptPattern?: PromptPattern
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

export interface ClipUpscaleHow {
  /** As many pixels as 1920 x 1080 or 2048 x 1152, in the clip's own shape: a square clip gets about 1472 x 1472 or 1536 x 1536. */
  size: 'fullhd' | '2k'
  /** full: more steps, slower. */
  speed: 'fast' | 'full'
}

/** What the library keeps about a video next to its settings: from the server's history metadata, or (when the
 *  server gave none) from the job's own settings. */
export interface VideoInfo {
  fps: number
  frames: number
  durationS: number
}

export interface LibraryQuery {
  text?: string // in prompt
  family?: Family
  recipeId?: string
  lora?: string // file name contains
  model?: string // diffusion file contains
  tag?: string
  kind?: 'image' | 'grid' | 'video'
  testId?: string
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
/** M5: the prompt helper talks to RulZ LLM Suite's OpenAI-compatible server on this PC. */
export const DEFAULT_PROMPT_HELPER_URL = 'http://127.0.0.1:1234'
export interface PromptHelperSettings {
  /** Address of LLM Suite's local server, no trailing slash. */
  url: string
  /** Model id to ask; '' = the first model LLM Suite lists. */
  model: string
}
export type PromptHelperAction = 'expand' | 'rewrite' | 'variations'
/** Variations: how many prompts one request asks for. */
export const PROMPT_VARIATIONS_MIN = 2
export const PROMPT_VARIATIONS_MAX = 8
export interface PromptHelperRequest {
  /** Chosen by the renderer ('<letters, digits, . _ ->', at most 60 characters); cancel() names it. */
  id: string
  action: PromptHelperAction
  prompt: string
  /** The recipe's promptStyle (what its model likes); '' or missing = none. */
  style?: string
  /** 'video' prompts describe motion and sound. */
  kind: 'image' | 'video'
  /** Variations only: how many prompts, PROMPT_VARIATIONS_MIN..MAX. */
  count?: number
}
/** One entry of LLM Suite's model list. A cloud entry (OpenRouter and the like) sends the prompt off this PC. */
export interface PromptHelperModel {
  id: string
  loaded: boolean
  cloud: boolean
}
/** What a helper request returns: one prompt for expand and rewrite, 1..count for variations. */
export interface PromptHelperResult {
  prompts: string[]
}
export interface PromptHelperStatus {
  state: 'running' | 'not-running' | 'no-model'
  /** The models LLM Suite lists (empty unless it answered). */
  models: PromptHelperModel[]
  /** One plain sentence for the status line. */
  message: string
}

export interface StudioSettings {
  theme: 'dark' | 'light'
  libraryDir: string // default <Documents>\RulZ Studio
  /** Studio's ComfyUI client id, made once and kept, so a restart sees its own jobs' events again. */
  clientId: string
  manualServers: { name: string; url: string; wslComfyRoot?: string; wslDistro?: string }[]
  disabledServerIds: string[]
  /** The ComfyUI folder on this PC the user gave for a server (by server id): it wins over the launcher's profile. Absent
   *  when none is set. */
  comfyFolders?: Record<string, string>
  /** Minimum RAM that must stay free after a model load, GiB (default 12). */
  ramMarginGiB: number
  defaultGpu: GpuChoice // default 'both'
  /** M5: the prompt helper's LLM Suite address and model. */
  promptHelper: PromptHelperSettings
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

// ---------------------------------------------------------------------------------------------
// LoRA tests (M2)
// ---------------------------------------------------------------------------------------------
/** One axis of a test. Values are applied to a copy of TestSpec.base for each cell. */
export type TestAxis =
  /** Strength of base.loras[loraIndex] (strength sweep). */
  | { kind: 'loraStrength'; loraIndex: number; values: number[] }
  /** File of base.loras[loraIndex] (checkpoint compare, or "LoRA" on an X/Y grid). '' = that LoRA left out
   *  (a baseline cell). Trigger words stay those of base.loras[loraIndex]. */
  | { kind: 'loraFile'; loraIndex: number; files: string[] }
  /** Model variant of base.recipeId; each cell uses that variant's default model files. */
  | { kind: 'variant'; variantIds: string[] }
  | { kind: 'steps' | 'guidance' | 'seed'; values: number[] }
  | { kind: 'sampler'; values: string[] }
  /** Every occurrence of `find` in the prompt replaced by each text in turn ('' allowed). */
  | { kind: 'promptReplace'; find: string; replacements: string[] }

export const TEST_MAX_CELLS = 400
/** Above this many pictures the Test page asks before it runs (owner's choice, 2026-12-10). */
export const TEST_CONFIRM_CELLS = 64

export interface TestSpec {
  name: string // shown on the grid and used in the tag; 1..80 chars
  base: JobSettings
  /** Columns. */
  x: TestAxis
  /** Optional second axis; rows. */
  y?: TestAxis
  /** A prompt set's prompts: each replaces base.values.prompt, as more rows (inside each y value). */
  prompts?: string[]
  /** The same seeds for every column: more rows (innermost). Ignored (base seed only) when x or y is 'seed'. 1..16. */
  seeds: number[]
  gpu: GpuChoice
}

export interface TestCell {
  col: number // index into TestRun.cols
  row: number // index into TestRun.rows
  jobId: string
}

export interface TestRun {
  id: string // same form as a job id; also the grid item's '<id>-1'
  createdAt: number
  spec: TestSpec
  /** Column labels (x values), e.g. '0.75', 'step 1730', 'no LoRA'. */
  cols: string[]
  /** Row labels: y value, prompt (shortened) and seed joined with ' · ', only the parts that vary. */
  rows: string[]
  cells: TestCell[] // cols.length * rows.length, row-major
  /** Set once the grid picture is saved. */
  gridItemId?: string
}

/** A test with its cells' live state, for the Test page. */
export interface TestStatus {
  run: TestRun
  /** Per cell, same order as run.cells. itemId = the cell's picture once filed. */
  cells: { state: JobState | 'gone'; itemId?: string; error?: string }[]
  /** Every cell is done, failed, cancelled or gone, at least one is done, and no grid is saved yet. */
  needsGrid: boolean
}

export interface PromptSet {
  id: string
  name: string
  prompts: string[] // 1..50, each 1..4000 chars
}

/** Files that look like saved steps of one training run: same name apart from a trailing step number. */
export interface CheckpointGroup {
  stem: string // e.g. 'krea2/run-a' for 'krea2/run-a_001384.safetensors'
  files: { file: string; step: number }[] // ascending step
}

// ---------------------------------------------------------------------------------------------
// Edits (M3)
// ---------------------------------------------------------------------------------------------
/** A picture or mask in Studio's input store: '<libraryDir>/Inputs/<sha256 of the PNG bytes>.png'. The store is
 *  content-addressed (the same bytes are kept once), outside 'Library/' (never indexed), and never emptied by
 *  Studio. Settings hold the ref, so an edit can be made again while its input file exists. */
export type InputRef = string // 'input:<64 lowercase hex>'
export const INPUT_REF_RE = /^input:[0-9a-f]{64}$/
/** The name a server's LoadImage / LoadImageMask reads: uploaded to its input folder under 'rulz-studio/'. */
export function inputUploadName(ref: InputRef): string {
  if (!INPUT_REF_RE.test(ref)) throw new Error(`Not an input reference: ${JSON.stringify(ref)}`)
  return `rulz-studio/${ref.slice('input:'.length)}.png`
}
/** A stored clip an extension goes on from: 'clip:<sha256 of the .mp4>', kept beside the pictures in
 *  '<libraryDir>/Inputs/<sha256>.mp4' (+ '<sha256>.json'). */
export type ClipRef = string
export const CLIP_REF_RE = /^clip:[0-9a-f]{64}$/
/** The name a server's LoadVideo reads: uploaded to its input folder under 'rulz-studio/'. */
export function clipUploadName(ref: ClipRef): string {
  if (!CLIP_REF_RE.test(ref)) throw new Error(`Not a clip reference: ${JSON.stringify(ref)}`)
  return `rulz-studio/${ref.slice('clip:'.length)}.mp4`
}
/** Facts of a stored clip. `joins` as in LibraryItem.clip ([] for a clip that was never extended). */
export interface ClipInfo {
  ref: ClipRef
  width: number
  height: number
  frames: number
  joins: number[]
  bytes: number
}
/** Largest width or height of a stored input, px. */
export const INPUT_MAX_SIDE = 8192
/** Image-to-image and prompt edits render at the source size, scaled down to at most this many megapixels and
 *  rounded down to multiples of EDIT_SIZE_STEP (the renderer fills width/height). Inpaint never rescales. */
export const EDIT_MAX_MP = 2.1
export const EDIT_SIZE_STEP = 16
/** Upscale: the window sets width/height to the source size x the chosen factor (1..4, default 2), rounded to
 *  EDIT_SIZE_STEP and lowered to at most this many megapixels. Upscale recipes read the picture, enlarge it 4x with
 *  the upscale model, scale it to width x height, then (all but family 'upscale-model') re-render it lightly. */
export const UPSCALE_MAX_OUTPUT_MP = 4.2

export interface InputInfo {
  ref: InputRef
  kind: 'image' | 'mask'
  width: number
  height: number
  bytes: number
}
