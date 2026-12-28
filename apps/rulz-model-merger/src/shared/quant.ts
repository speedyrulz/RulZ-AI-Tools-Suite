// Quantizing (plan Q0 + Q1): the app runs the bundled Model Quantization Optimizer ("mqo", engine/mqo) with the
// ComfyUI venv's Python on Windows (through engine/win/mqo_run.py). mqo writes files ComfyUI's stock UNETLoader opens.
// Format names are mqo's (docs/CONTRACTS.md): "bf16" = leave the layer as stored, "int8_convrot", "w6a8", "nvfp4".

export type QuantFormat = 'bf16' | 'int8_convrot' | 'w6a8' | 'nvfp4'
/** Formats a quick quantize can put every quantizable layer in. */
export type QuickQuantFormat = 'int8_convrot' | 'w6a8' | 'nvfp4'
export const QUICK_QUANT_FORMATS: QuickQuantFormat[] = ['int8_convrot', 'w6a8', 'nvfp4']

/** One Linear layer as `python -m mqo inspect <model> --json` lists it. */
export interface QuantLayer {
  /** State-dict key prefix without ".weight". */
  name: string
  block: string
  kind: string
  /** [out_features, in_features] */
  shape: [number, number]
  params: number
  /** Formats valid for this layer, "bf16" first. A layer with only "bf16" stays as stored. */
  allowed: QuantFormat[]
  /** Bytes of the layer's tensors in each allowed format. */
  bytes: Partial<Record<QuantFormat, number>>
  /** Stored dtype, e.g. "bf16", "fp16", "fp32". */
  dtype: string
  /** Why ComfyUI's own quantizer would leave this layer alone, or null. */
  protected: string | null
}

/** `mqo inspect --json` without its `metadata`. */
export interface QuantInspect {
  layers: QuantLayer[]
  total_params: number
  total_bytes: number
  tensor_count: number
  orig_dtype: string
  arch: string
  non_quantizable_bytes: number
  already_quantized: boolean
  notes: string[]
}

/** What the Quantize page shows about a source file before building. */
export interface QuantSourceInfo {
  /** Name relative to <models>/diffusion_models (forward slashes). */
  name: string
  sizeBytes: number | null
  inspect: QuantInspect | null
  /** Layers with at least one quantized format allowed. */
  quantizableLayers: number
  /** Layers mqo leaves as stored, with the reason (protection rule or "no format fits"). */
  keptLayers: Array<{ name: string; reason: string }>
  /** Quantizable layers whose shape does not fit a quick format: a quick quantize to it leaves them as stored. Only
   *  formats with such layers are listed. */
  unfitLayers?: Partial<Record<QuickQuantFormat, number>>
  /** Estimated file size per quick format: non_quantizable_bytes + each quantizable layer in that format when
   *  allowed, else its bf16 bytes. null when inspect failed. */
  estimates: Record<QuickQuantFormat, number> | null
  /** Block the build. */
  problems: string[]
  warnings: string[]
}

export interface QuickQuantRecipe {
  /** Name relative to <models>/diffusion_models. */
  source: string
  /** A quick quantize puts every layer in one format; 'mix' = a build of a saved mix (job.kind 'mix', see job.mix). */
  format: QuickQuantFormat | 'mix'
  /** File name stem; letters, digits, - _ . and spaces only (same rule as merges). */
  outputName: string
}

export type QuantJobStatus = 'running' | 'done' | 'error' | 'cancelled'
/** install = check the bundled engine; hash = sha256 of the source; build = mqo build; move = into the models folder. */
export type QuantStage = 'install' | 'hash' | 'build' | 'move'

export interface QuantOutput {
  /** Final path in <models>\diffusion_models\quantized\ (a Windows path; the name is kept from the WSL days). */
  wslPath: string
  /** Name as ComfyUI's UNETLoader lists it, e.g. "quantized/model_int8_convrot.safetensors". */
  modelName: string
  sizeBytes: number
  /** Layers per format, from mqo's build summary. */
  layers: Partial<Record<QuantFormat, number>>
  sidecarPath: string | null
}

export interface QuantJob {
  id: string
  /** 'quick' = every layer in recipe.format; 'mix' = a saved mix of a measured report (recipe.format is 'mix'). */
  kind: 'quick' | 'mix'
  /** kind 'mix' only (absent on older quick jobs): which mix was built and what it was expected to give. */
  mix?: QuantMixRef | null
  recipe: QuickQuantRecipe
  status: QuantJobStatus
  stage: QuantStage
  createdAt: number
  finishedAt: number | null
  /** Quantized layers done / total during the build stage. */
  progress: { done: number; total: number } | null
  error: string | null
  output: QuantOutput | null
  /** Folder of this run (`<base folder>\quant\<id>`): recipe, log, the built file until it is moved. */
  runDir: string | null
}

/** One line of a run's log (mqo's stdout and stderr). */
export interface QuantLogEvent {
  jobId: string
  text: string
}

/** What the engine check found on this PC. */
export interface QuantProbe {
  /** The engine can run: Python, torch and safetensors import, the ComfyUI folder exists. */
  ok: boolean
  engineVersion: string | null
  /** Source commit of the bundled mqo (engine/MQO_VERSION.json). */
  engineCommit: string | null
  /** The bundled engine files match engine/MQO_VERSION.json and the Windows wrapper is there (no copy is made). */
  installed: boolean
  python: string | null
  torch: string | null
  cuda: boolean | null
  comfyKitchen: string | null
  safetensors: string | null
  lpips: string | null
  /** psutil in ComfyUI's Python (ComfyUI needs it); null when it is missing or not checked. */
  psutil?: string | null
  /** The NVIDIA cards nvidia-smi lists, by name (index order); absent when not checked. */
  gpus?: string[]
  /** Free bytes: the smaller of the models folder's drive and the drive of the app's run folders. */
  freeDiskBytes?: number | null
  /** Memory free for new programs, in bytes. */
  freeRamBytes?: number | null
  problems: string[]
  warnings: string[]
}

/** What the queue answers to a job that asks for a rental: each one needs its own price check and confirmations. */
export const QUANT_QUEUE_NO_RENTAL = 'Measurements on a rented machine are not run from the queue. Start them on the Quantize page.'

/** Stored in <file>.recipe.json next to a quantized file. Secrets never appear here. */
export interface QuantRecord {
  app: 'RulZ Model Merger'
  appVersion: string
  kind: 'quick-quantize' | 'mix-quantize'
  /** kind 'mix-quantize' only. */
  mix?: QuantMixRef
  createdAt: string
  recipe: QuickQuantRecipe
  engineCommit: string | null
  sourceSha256: string
  /** The mqo recipe (schema mqo/1, kind recipe) the file was built from. */
  mqoRecipe: Record<string, unknown>
}

// ---------------------------------------------------------------------------------------------------------------
// Q2: measuring. `mqo run job.json` (no recipe) runs the user's own ComfyUI workflow in-process to capture real layer
// inputs (calibration), then measures each layer's error and speed per format and writes report.json
// (engine/mqo docs: docs/CONTRACTS.md in the mqo repo; the report shape is QuantReport below).

export const MEASURE_MAX_PROMPTS = 8
export const MEASURE_MAX_SEEDS = 8

/** cpu works but is very slow and gives no real speed numbers; gpu index = nvidia-smi (PCI bus) order. */
export type QuantDevice = { kind: 'gpu'; index: number } | { kind: 'cpu' }

export interface QuantMeasureRequest {
  /** Name relative to <models>/diffusion_models; must not be quantized already (same source check as quick). */
  source: string
  /** Windows path of an API-format ComfyUI workflow (read like the Sweep page's template). */
  workflowPath: string
  /** 1..MEASURE_MAX_PROMPTS non-empty prompts. */
  prompts: string[]
  /** 1..MEASURE_MAX_SEEDS integers 0..2^53-1. Runs = max(prompts, seeds), as mqo pairs them. */
  seeds: number[]
  /** Sampler steps per calibration run, 1..200. */
  steps: number
  /** Denoise steps whose layer inputs are captured, 1..steps (mqo calibration.timestep_samples). */
  timestepSamples: number
  /** Rows kept per layer and capture, 16..4096 (mqo calibration.max_tokens_per_layer). */
  maxTokensPerLayer: number
  /** Also time every layer in every format (mqo measure.benchmark). Speed numbers need a GPU. */
  benchmark: boolean
  device: QuantDevice
  /** mqo RAM guard (local.max_ram_gb / local.min_free_ram_gb); null = mqo's own default. */
  maxRamGb: number | null
  minFreeRamGb: number | null
  /**
   * Memory cap in GiB for the engine's process. On Windows it goes to the engine's memory guard (job local.max_ram_gb) and
   * only ever lowers its limit: with maxRamGb set, the smaller of the two; without it, the cap only when it is below the
   * guard's default (70 % of the PC's memory). Both null = the guard's own default. The run stops with exit 86 above it.
   */
  memCapGb: number | null
  /** Issue codes from quant:checkMeasure the user confirmed (e.g. the own server uses the same GPU). */
  confirmed: string[]
  /** Where it runs. Absent = "local". */
  target?: "local" | "vast"
  /** target "vast": the rental options (caps required). */
  vast?: QuantVastOptions | null
  /** target "vast": a remote source for the model instead of the local file (hf:, hf-bucket: or civitai:); null =
   *  upload the local file. The report then gets source null (pick the local file later; its checksum is checked). */
  remoteSource?: string | null
  /** target "vast": per extra model file the workflow loads, "<comfyFolder>/<name>" -> "local" (upload) or an hf: /
   *  hf-bucket: / civitai: source. Missing = "local". */
  extraSources?: Record<string, string>
  /** target "vast": builds on the rental, uploaded to an HF bucket. */
  build?: QuantRemoteBuild | null
  /** target "vast": the spend cap in USD the user confirmed for this start (must equal vast.maxTotalUsd). */
  confirmedCapUsd?: number | null
}

export const DEFAULT_MEASURE: Omit<QuantMeasureRequest, 'source' | 'workflowPath' | 'device'> = {
  prompts: [],
  seeds: [1],
  steps: 8,
  timestepSamples: 4,
  maxTokensPerLayer: 512,
  benchmark: true,
  maxRamGb: null,
  minFreeRamGb: null,
  memCapGb: 48,
  confirmed: []
}

export interface QuantMeasureIssue {
  /** 'block' stops the start; 'confirm' needs the user's tick (its code in request.confirmed); 'info' is shown only. */
  level: 'block' | 'confirm' | 'info'
  code: string
  message: string
}

/** What quant:checkMeasure found before a measurement. */
export interface QuantMeasureCheck {
  issues: QuantMeasureIssue[]
  /** Model files the workflow loads besides the source (text encoders, VAE, LoRAs ...), with where they were found. */
  extraFiles: Array<{ comfyFolder: string; name: string; found: boolean }>
  /** What the app changed in the workflow (the Sweep page's warnings: outputs left out, prompt source ...). */
  workflowWarnings: string[]
  /** Calibration runs (max of prompts and seeds). */
  runs: number
  /** target "vast": bytes of local files that would be uploaded to the rental (model and extra files with source
   *  "local"), so the page can warn; null for local runs. */
  uploadBytes?: number | null
}

/** Local: install, prepare, calibrate, measure. vast.ai adds: rent (offer + create + boot), upload (inputs to the
 *  instance), calibrate/measure (remote, same progress lines), build (remote builds + bucket uploads), fetch (results
 *  copied back), destroy (until the destroy is confirmed). */
export type QuantMeasureStage = 'install' | 'prepare' | 'rent' | 'upload' | 'calibrate' | 'measure' | 'build' | 'fetch' | 'destroy'
export type QuantMeasureStatus = 'running' | 'done' | 'error' | 'cancelled'

export interface QuantMeasureJob {
  id: string
  kind: 'measure'
  request: QuantMeasureRequest
  status: QuantMeasureStatus
  stage: QuantMeasureStage
  createdAt: number
  finishedAt: number | null
  /** calibrate: runs done/total ("[mqo] calibration run i/n"); measure: layers ("[mqo] measured i/n layers"). */
  progress: { done: number; total: number } | null
  error: string | null
  /** Run folder (job.json, workflow.json, calibration captures, report.json, run.log): `<base>\quant\<id>` on Windows. */
  runDir: string | null
  /** Bytes of the calibration captures still in the run folder (null = unknown). */
  captureBytes: number | null
  /** Set when done: the report stored in the app (see QuantReportMeta). */
  reportId: string | null
  /** target "vast" only: the rental (offer, instance, spend, destroy, uploads); null/absent for local runs. */
  rental?: QuantRentalState | null
}

/** One layer of an mqo report.json (schema mqo/1, kind report). */
export interface QuantReportLayer {
  name: string
  block: string
  kind: string
  /** null when an imported report has none (normalizeReport). */
  shape: [number, number] | null
  params: number
  calls_per_step?: number
  allowed: QuantFormat[]
  bytes: Partial<Record<QuantFormat, number>>
  error: Partial<Record<QuantFormat, { rel_mse: number; cosine?: number; model_mse?: number }>>
  /** "synthetic": measured on made-up inputs, because the workflow never ran the layer. */
  error_source?: string
  /** null when not benchmarked. */
  time_ms?: Partial<Record<QuantFormat, number>> | null
}

/** mqo report.json; unknown extra fields are kept. */
export interface QuantReport {
  schema: string
  kind: 'report'
  created?: string
  job_name?: string
  model: { name: string; source?: string; sha256: string; arch?: string; total_params?: number; orig_dtype?: string }
  run?: Record<string, unknown>
  formats?: QuantFormat[]
  non_quantizable_bytes: number
  baseline_step_ms?: number | null
  baseline_offloaded_bytes?: number | null
  layers: QuantReportLayer[]
  notes?: string[]
  [extra: string]: unknown
}

/** A report the app keeps (<userData>/quant/reports/<id>/report.json + meta.json + mixes.json). */
export interface QuantReportMeta {
  id: string
  /** Display name: the report's model name plus the date. */
  name: string
  origin: 'measured' | 'imported'
  /** Source file relative to diffusion_models when known (measured here, or picked after an import); null = pick one. */
  source: string | null
  modelName: string
  modelSha256: string
  /** sha256 of the report.json bytes (recipes carry it as report_sha256). */
  reportSha256: string
  createdAt: number
  layers: number
  /** baseline_step_ms present and every allowed format of every layer timed. */
  hasTiming: boolean
  /** The measurement job that made it, or null for an import. */
  measureJobId: string | null
}

// ---------------------------------------------------------------------------------------------------------------
// Q3: mixes. A mix is a named set of optimizer settings and pinned layers for one report; the optimizer
// (src/shared/quantOptimizer.ts, a port of the mqo dashboard) turns it into a per-layer format assignment.

export type QuantMixMode = 'error_budget' | 'vram_target'

export interface QuantOptimizerSettings {
  mode: QuantMixMode
  /** error_budget: highest allowed sum of rel_mse. */
  budget: number
  /** vram_target: target file size in decimal GB (1e9 bytes), as the dashboard. */
  targetGb: number
  /** 0..0.9: how much layer speed counts against size/error in the ranking (the dashboard's speed weight). */
  speedWeight: number
  /** A layer whose int8 rel_mse is above this starts at bf16 instead of int8 (error_budget mode). */
  int8Threshold: number
  /** Layers the user fixed to one format. */
  pins: Record<string, QuantFormat>
}

export interface QuantMix {
  id: string
  name: string
  settings: QuantOptimizerSettings
  createdAt: number
  updatedAt: number
}

/** Which mix a build used and what the optimizer expected (stored with the job and the sidecar). */
export interface QuantMixRef {
  reportId: string
  mixId: string
  mixName: string
  /** The estimate when the build started. */
  estimate: { bytes: number; stepMs: number | null; sumRelMse: number }
}

export interface QuantMixBuildRequest {
  reportId: string
  mixId: string
  /** File name stem (same rule as quick). */
  outputName: string
}

// ---------------------------------------------------------------------------------------------------------------
// Q4: verify. `mqo verify job.json --recipe recipe.json` renders the original model, optionally an all-int8 reference,
// and a quantized file with the user's workflow for the same seeds, then scores each image against the original's
// (SSIM, and LPIPS when the lpips package is installed) and records step time and sampling VRAM (verify.json).
// The quantized file is one this app built (it has a .recipe.json sidecar, QuantRecord): its source and mqo recipe
// come from the sidecar. The run folder links the file under the recipe's output_name, so mqo sees it is up to date
// and does not build it again.

export const VERIFY_MAX_SEEDS = 8

export interface QuantVerifyRequest {
  /** The quantized file, relative to <models>/diffusion_models (normally "quantized/<name>.safetensors"). */
  target: string
  /** Windows path of an API-format workflow with a Load Diffusion Model node (as for measuring). */
  workflowPath: string
  /** 1..MEASURE_MAX_PROMPTS prompts; seed i uses prompts[i % prompts.length] (mqo's pairing). */
  prompts: string[]
  /** 1..VERIFY_MAX_SEEDS integers 0..2^53-1: one image per seed and model. */
  seeds: number[]
  /** Sampler steps, 1..200. */
  steps: number
  /** Also build (in the run folder) and render an all-int8 reference of the same source. */
  referenceInt8: boolean
  device: QuantDevice
  maxRamGb: number | null
  minFreeRamGb: number | null
  memCapGb: number | null
  /** Issue codes from quant:checkVerify the user confirmed. */
  confirmed: string[]
}

export const DEFAULT_VERIFY: Omit<QuantVerifyRequest, 'target' | 'workflowPath' | 'device'> = {
  prompts: [],
  seeds: [11, 12, 13],
  steps: 8,
  referenceInt8: true,
  maxRamGb: null,
  minFreeRamGb: null,
  memCapGb: 48,
  confirmed: []
}

export interface QuantVerifyCheck {
  issues: QuantMeasureIssue[]
  /** From the target's sidecar: the original it was made from (relative to diffusion_models), null when unknown. */
  source: string | null
  /** What the target is: "int8_convrot", "nvfp4" or "mix: <name>" (from the sidecar), null when unknown. */
  targetLabel: string | null
  extraFiles: Array<{ comfyFolder: string; name: string; found: boolean }>
  workflowWarnings: string[]
  /** Images that will be rendered: seeds x (original + reference? + target). */
  images: number
}

/** reference = building the all-int8 reference; render = rendering images; score = SSIM/LPIPS. */
export type QuantVerifyStage = 'install' | 'prepare' | 'reference' | 'render' | 'score'

export interface QuantVerifySample {
  seed: number
  prompt: string
  /** Image file names inside the verification's folder (read with quant:verifyImage). */
  original: string
  target: string
  reference: string | null
  /** Against the original's image; null = not available. */
  ssim: number | null
  lpips: number | null
  referenceSsim: number | null
  referenceLpips: number | null
}

/** One model's numbers in a verification. */
export interface QuantVerifyModelStats {
  label: string
  bytes: number | null
  /** Mean step time while rendering, ms; null when not measured. */
  stepMs: number | null
  /** Peak VRAM of the whole workflow, bytes; null on the CPU. */
  peakVramBytes: number | null
  /** The diffusion model's own VRAM while sampling (verify.json sampling_vram.diffusion_bytes), bytes; null when unknown. */
  samplingVramBytes: number | null
  /** Part of the model that streamed from RAM while sampling, bytes; null when unknown. */
  offloadedBytes: number | null
  meanSsim: number | null
  meanLpips: number | null
}

export interface QuantVerifyResult {
  original: QuantVerifyModelStats
  reference: QuantVerifyModelStats | null
  target: QuantVerifyModelStats
  samples: QuantVerifySample[]
  /** mqo's notes (offloading, lpips missing ...). */
  notes: string[]
}

export type QuantVerifyStatus = 'running' | 'done' | 'error' | 'cancelled'

export interface QuantVerifyJob {
  id: string
  kind: 'verify'
  request: QuantVerifyRequest
  /** Filled at start from the sidecar. */
  source: string | null
  targetLabel: string | null
  status: QuantVerifyStatus
  stage: QuantVerifyStage
  createdAt: number
  finishedAt: number | null
  /** reference: layers i/n; render: images i/n over all sets. */
  progress: { done: number; total: number } | null
  error: string | null
  runDir: string | null
  /** Bytes of the all-int8 reference file left in the run folder (null = none); quant:deleteVerifyFiles removes it. */
  referenceBytes: number | null
  /** The identity (volume, file id) of a file the engine wrote under the link's name during this run, when it did: the only
   *  file of that name quant:deleteVerifyFiles may delete. Any other file there can be a last copy of the user's model. */
  engineFile?: { dev: string; ino: string } | null
  /** When done: the numbers and image names; images are copied to <userData>/quant/verify/<id>/. */
  result: QuantVerifyResult | null
}

/** lpips in the ComfyUI venv. */
export interface QuantLpipsStatus {
  installed: boolean
  version: string | null
}

// ---------------------------------------------------------------------------------------------------------------
// Q5: measuring (and optionally building + uploading) on a rented vast.ai GPU, through mqo's own runner
// (engine/mqo/remote/vast.py run_vast: offer search, rent, run, copy results back, ALWAYS destroy; detached local reaper
// + on-instance watchdog as backups). Keys live encrypted in the app (Electron safeStorage) and reach the engine only as
// environment variables of the run; never in a file, command line, job.json, log, error or history. Every started rental
// has a record in <app data>\quant\rentals until it is known to be gone (src/main/quant/rentals.ts).
// NOTE: HF_TOKEN and CIVITAI_TOKEN DO go to the rented host (mqo puts them in the instance env) unless
// vast.sendTokens is false, which build.upload forbids. The UI says so.

export type QuantKeyName = 'VAST_API_KEY' | 'HF_TOKEN' | 'CIVITAI_TOKEN'
export const QUANT_KEY_NAMES: QuantKeyName[] = ['VAST_API_KEY', 'HF_TOKEN', 'CIVITAI_TOKEN']

export type QuantKeySource = 'app' | 'env' | 'pc'

/** What the renderer may know about the keys: whether each is set, never a value. */
export interface QuantKeysStatus {
  /** Electron safeStorage can encrypt on this PC; when false nothing is stored (never plain text). */
  encryptionAvailable: boolean
  /** Whether a usable key exists, from any source in `from`. The preflight and the rental both go by this. */
  set: Record<QuantKeyName, boolean>
  /** Where the key in use comes from: the app's own store, the environment, or the files on this PC that the suite
   *  launcher and the other RulZ apps share (null = not set). The same lookup gives get(), so it never disagrees with `set`. */
  from: Record<QuantKeyName, QuantKeySource | null>
  /** The environment variable the key comes from when `from` is 'env', else null. */
  envVar: Record<QuantKeyName, string | null>
  /** True when the app's own saved key cannot be read (no encryption on this PC, or it does not decrypt): it is skipped,
   *  and `from` / `set` describe what is used instead (the environment, a file on this PC, or nothing). */
  appUnreadable: Record<QuantKeyName, boolean>
  /** The app's own SSH key pair (<app data>\ssh\id_ed25519; only this user, the administrators and Windows can read it). */
  sshKey: { exists: boolean; publicKey: string | null; fingerprint: string | null }
}

export interface QuantVastOptions {
  /** GPU names as vast.ai lists them, e.g. "RTX 5090". */
  gpuNames: string[]
  /** Highest $/hour of an offer (mqo vast.max_dph). */
  maxDph: number
  /** Spend cap in USD (required, > 0): mqo stops and destroys at this. Traffic is billed apart. */
  maxTotalUsd: number
  /** Time cap in hours (required, > 0). */
  maxHours: number
  minVramGb: number
  minRamGb: number
  diskGb: number
  /** Countries not to rent in (ISO codes; default ["CN"], where Hugging Face is blocked). */
  excludeCountries: string[]
  /** Give HF_TOKEN / CIVITAI_TOKEN to the instance (needed for gated or private files and for build.upload). */
  sendTokens: boolean
}

export const DEFAULT_VAST: QuantVastOptions = {
  gpuNames: ['RTX 5090'],
  maxDph: 0.9,
  maxTotalUsd: 3,
  maxHours: 2,
  minVramGb: 32,
  minRamGb: 48,
  diskGb: 100,
  excludeCountries: ['CN'],
  // Off: tokens stay on this PC unless the user turns it on (or a build with an upload needs them).
  sendTokens: false
}

/** One build on the rental (mqo job.build.targets): all-in-one-format, or a size-target mix made by mqo's optimize.py
 *  (only these two kinds: no pins, no error budget). */
export type QuantRemoteBuildTarget =
  | { kind: 'all'; format: QuickQuantFormat }
  | { kind: 'vram_target'; targetGb: number; speedWeight: number; tag: string }

export interface QuantRemoteBuild {
  /** 1..8 targets. */
  targets: QuantRemoteBuildTarget[]
  /** Required on vast: "hf-bucket:owner/bucket[/prefix]" (built files are uploaded there, not copied back). */
  upload: string
}

/** The offer mqo would rent now (from `mqo run job.json --dry-run`). The real run searches again: the cap binds. */
export interface QuantVastOffer {
  offerId: string
  /** vast.ai machine_id of the offer (null when mqo did not report it). The ignore list is by machine. */
  machineId?: number | null
  gpuName: string
  dph: number
  estimateHours: number
  estimateUsd: number
  capUsd: number
}

export interface QuantRentalState {
  offer: QuantVastOffer | null
  instanceId: number | null
  /** The instance's label (mqo-rmm-<run id>-<random>), shown for checking in the vast.ai console. */
  label: string | null
  /** $/hour of the rented instance. */
  rate: number | null
  /** When the instance was created (ms). */
  rentedAt: number | null
  /** Elapsed time x rate so far (USD; traffic not included). */
  spentUsd: number | null
  /** true = vast.ai confirmed the destroy; false = not confirmed (check the console); null = not known yet, never rented, or
   *  closed by the owner after looking at the vast.ai console (the job's error then says so, with the date). */
  destroyed: boolean | null
  /** From uploads.json when the job had a build block. */
  uploads: Array<{ name: string; remotePath: string | null; bytes: number | null; status: 'built' | 'uploaded' | 'failed'; error: string | null }>
  /** How many times a cancel could not be delivered to the engine: Cancel must then be pressed again. */
  stopFailed?: number
}

/** One ignored or favorite vast.ai machine (docs/vast-ignore-contract.md). */
export interface VastMachine {
  machineId: number
  /** ISO 8601 UTC. */
  added: string
  note: string
  /** Catalog id of the app that added it. */
  app: string | null
  gpu: string | null
  hostId: number | null
  /** Favorites: total $/hour seen when starred. */
  dph: number | null
}

export interface VastMachinesList {
  ignored: VastMachine[]
  favorites: VastMachine[]
  /** Set when the file could not be read; the list is then empty for filtering. */
  error: string | null
  file: string
}

/** A machine vast.ai lists. */
export interface QuantRentalInstance {
  id: number
  /** vast.ai's own word for its state ("running", "loading" ...); null when it gave none. */
  status: string | null
  /** $/hour; null when not known. */
  dph: number | null
}

/** A machine with this app's kind of label that no record of this copy of the app knows (another copy may own it). */
export interface QuantRentalStranger extends QuantRentalInstance {
  label: string
}

/**
 * One rental that is not known to be over. `running` = its run is going (or is stopping) in this app now; `alive` = the run
 * is over and vast.ai still lists its machine, which costs money, or listed it when it last gave an answer; `unknown` = it is not known whether the machine is gone;
 * `unchecked` = not asked yet in this session.
 */
export interface QuantOpenRental {
  /** Also the id of its measurement. */
  id: string
  /** The machine's exact label, for finding it in the vast.ai console. */
  label: string
  /** The model that was measured. */
  name: string
  startedAt: number
  state: 'running' | 'alive' | 'unknown' | 'unchecked'
  /** What this means and what to do, in plain sentences. */
  text: string
  /** The machines this run is known to have had; for `alive` exactly the ones that are still there. */
  machines: QuantRentalInstance[]
  gpuName: string | null
  dph: number | null
  capUsd: number
  maxHours: number
  /** When vast.ai was last asked about it in this session (ms), whatever came of it. */
  checkedAt: number | null
  /** "Destroy it now" may be offered for each of `machines` (quant:destroyRental). */
  canDestroy: boolean
  /** "I checked the vast.ai console" may be offered (quant:dismissRental). */
  canDismiss: boolean
}

/** Every rental the Quantize page must show (quant:rentals, quant:checkRentals, event quant:rentalsChanged). */
export interface QuantRentals {
  /** Newest first. Empty = nothing is open as far as this app knows. */
  open: QuantOpenRental[]
  /** Named only: never with a destroy button. From the last check of this session. */
  strangers: QuantRentalStranger[]
  /** Plain sentences the page must show as warnings: records that could not be read, a last check that failed. */
  problems: string[]
  /** A check or a destroy is going now. */
  checking: boolean
  /** When vast.ai last gave an answer in this session (ms); null = not yet. */
  checkedAt: number | null
}

export interface QuantRentalDestroy {
  /** The machine is confirmed destroyed. */
  ok: boolean
  message: string
  rentals: QuantRentals
}

export interface QuantRentalCheck {
  jobId: string
  label: string | null
  /** Instances still listed under the run's label (empty = none found); null = it is not known. */
  instances: number[] | null
  destroyed: boolean | null
  message: string
}
