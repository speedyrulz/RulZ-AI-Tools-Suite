// Quantizing (plan Q0 + Q1): the app runs the bundled Model Quantization Optimizer ("mqo", engine/mqo) in WSL with
// the ComfyUI venv. mqo writes files ComfyUI's stock UNETLoader opens. Format names are mqo's (docs/CONTRACTS.md):
// "bf16" = leave the layer as stored, "int8_convrot", "nvfp4".

export type QuantFormat = 'bf16' | 'int8_convrot' | 'nvfp4'
/** Formats a quick quantize can put every quantizable layer in. */
export type QuickQuantFormat = 'int8_convrot' | 'nvfp4'
export const QUICK_QUANT_FORMATS: QuickQuantFormat[] = ['int8_convrot', 'nvfp4']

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
  format: QuickQuantFormat
  /** File name stem; letters, digits, - _ . and spaces only (same rule as merges). */
  outputName: string
}

export type QuantJobStatus = 'running' | 'done' | 'error' | 'cancelled'
/** install = copy the engine into WSL; hash = sha256 of the source; build = mqo build; move = into the models folder. */
export type QuantStage = 'install' | 'hash' | 'build' | 'move'

export interface QuantOutput {
  /** Final WSL path in <models>/diffusion_models/quantized/. */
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
  kind: 'quick'
  recipe: QuickQuantRecipe
  status: QuantJobStatus
  stage: QuantStage
  createdAt: number
  finishedAt: number | null
  /** Quantized layers done / total during the build stage. */
  progress: { done: number; total: number } | null
  error: string | null
  output: QuantOutput | null
  /** WSL folder of this run: job files, recipe, log, the built file until it is moved. */
  runDir: string | null
}

/** One line of a run's log (mqo's stdout and stderr). */
export interface QuantLogEvent {
  jobId: string
  text: string
}

/** What the engine check found in WSL. */
export interface QuantProbe {
  /** The engine can run: Python, torch and safetensors import, the ComfyUI folder exists. */
  ok: boolean
  engineVersion: string | null
  /** Source commit of the bundled mqo (engine/MQO_VERSION.json). */
  engineCommit: string | null
  /** The engine copy in WSL matches the bundled files. */
  installed: boolean
  python: string | null
  torch: string | null
  cuda: boolean | null
  comfyKitchen: string | null
  safetensors: string | null
  lpips: string | null
  /** `systemd-run --user --scope` works (a kernel memory cap can be set for later measuring runs). */
  systemdRun: boolean
  problems: string[]
  warnings: string[]
}

/** Stored in <file>.recipe.json next to a quantized file. Secrets never appear here. */
export interface QuantRecord {
  app: 'RulZ Model Merger'
  appVersion: string
  kind: 'quick-quantize'
  createdAt: string
  recipe: QuickQuantRecipe
  engineCommit: string | null
  sourceSha256: string
  /** The mqo recipe (schema mqo/1, kind recipe) the file was built from. */
  mqoRecipe: Record<string, unknown>
}
