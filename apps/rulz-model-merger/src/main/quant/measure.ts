// Pure logic of the measuring run (Q2): request checks, the model files a workflow loads, job.json for `mqo run`, the
// run script, progress lines and the issue list of quant:checkMeasure. No I/O.
import { createHash } from 'node:crypto'
import type { GridTemplateInfo } from '@shared/grid'
import {
  MEASURE_MAX_PROMPTS,
  MEASURE_MAX_SEEDS,
  type QuantMeasureIssue,
  type QuantMeasureRequest
} from '@shared/quant'
import type { GpuInfo, OwnServerSettings } from '@shared/types'
import { bashPath } from '../server/scripts'
import { namePartProblem } from '../win/paths'
import { shellQuote } from '../server/wsl'
import { pythonExpr, START_TIME_OF } from './scripts'
import { validateVastRequest, vastJobBlocks } from './vast'

/** Free VRAM below this asks for a confirmation before a measurement. */
export const GPU_MIN_FREE_MIB = 4096
/** Maximum total size of custom node packs sent to a rented vast.ai machine (800 MiB). */
export const NODE_PACKS_MAX_BYTES = 800 * 1024 * 1024

export type NodePackMethod = 'git' | 'tracking' | 'file' | null

export interface NodePackInfo {
  name: string
  path: string
  method: NodePackMethod
  files: number
  bytes: number
  classes: string[]
  modified: string[]
  problem: string | null
}

export interface NodePacksResult {
  packs: NodePackInfo[]
  missing: string[]
  builtin: number
}

export interface CustomNodePackSpec {
  name: string
  source: string
}

type Nodes = Record<string, { class_type: string; inputs: Record<string, unknown> }>

// ---------------------------------------------------------------------------------------------------------------
// request

const isInt = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v)

/** Plain sentences for everything wrong with a request (empty = valid). Ranges are in QuantMeasureRequest's comments. */
export function validateMeasureRequest(req: QuantMeasureRequest): string[] {
  const out: string[] = []
  if (!req || typeof req !== 'object') return ['No measurement was given.']
  if (req.target !== undefined && req.target !== 'local' && req.target !== 'vast') return ['Choose where the measurement runs.']
  const vast = req.target === 'vast'
  const remote = vast && req.remoteSource !== undefined && req.remoteSource !== null
  if (!remote && (typeof req.source !== 'string' || req.source.trim() === '')) out.push('Choose the model file to measure.')
  if (typeof req.workflowPath !== 'string' || req.workflowPath.trim() === '') out.push('Choose a workflow file.')
  if (!Array.isArray(req.prompts) || req.prompts.length < 1 || req.prompts.length > MEASURE_MAX_PROMPTS) {
    out.push(`Give 1 to ${MEASURE_MAX_PROMPTS} prompts.`)
  } else if (req.prompts.some((p) => typeof p !== 'string' || p.trim() === '')) out.push('Every prompt needs some text.')
  if (!Array.isArray(req.seeds) || req.seeds.length < 1 || req.seeds.length > MEASURE_MAX_SEEDS) {
    out.push(`Give 1 to ${MEASURE_MAX_SEEDS} seeds.`)
  } else if (req.seeds.some((s) => !isInt(s) || s < 0 || s > Number.MAX_SAFE_INTEGER)) out.push('Seeds are whole numbers from 0 up.')
  if (!isInt(req.steps) || req.steps < 1 || req.steps > 200) out.push('Steps must be a whole number from 1 to 200.')
  else if (!isInt(req.timestepSamples) || req.timestepSamples < 1 || req.timestepSamples > req.steps) {
    out.push('Captured steps must be a whole number from 1 up to the number of steps.')
  }
  if (!isInt(req.maxTokensPerLayer) || req.maxTokensPerLayer < 16 || req.maxTokensPerLayer > 4096) {
    out.push('Rows per layer must be a whole number from 16 to 4096.')
  }
  if (typeof req.benchmark !== 'boolean') out.push('Timing must be on or off.')
  if (!Array.isArray(req.confirmed) || req.confirmed.some((c) => typeof c !== 'string')) out.push('The confirmations are not valid.')
  // A rental has its own options; the local memory settings do not apply to it. The device object is still required:
  // job.json reads it before the vast blocks replace the local block, and a missing one must be refused, not thrown.
  const d = req.device as { kind?: unknown; index?: unknown } | null
  if (!d || (d.kind !== 'cpu' && !(d.kind === 'gpu' && isInt(d.index) && (d.index as number) >= 0))) out.push('Choose a GPU or the CPU.')
  if (vast) return [...out, ...validateVastRequest(req)]
  const gb = (v: unknown): boolean => v === null || (typeof v === 'number' && Number.isFinite(v) && v > 0 && v <= 4096)
  if (!gb(req.maxRamGb)) out.push('The RAM limit must be a number of GB above 0.')
  if (!gb(req.minFreeRamGb)) out.push('The free RAM floor must be a number of GB above 0.')
  if (!gb(req.memCapGb)) out.push('The memory cap must be a number of GB above 0.')
  return out
}

/** Calibration runs mqo makes: it pairs prompts and seeds, cycling the shorter list. */
export function measureRuns(req: Pick<QuantMeasureRequest, 'prompts' | 'seeds'>): number {
  return Math.max(req.prompts?.length ?? 0, req.seeds?.length ?? 0)
}

// ---------------------------------------------------------------------------------------------------------------
// model files a workflow loads

/** Loader classes and, per file input, the ComfyUI model folder it reads (the main diffusion loader is not listed). */
const LOADERS: Record<string, Array<{ input: string; folder: string }>> = {
  CLIPLoader: [{ input: 'clip_name', folder: 'text_encoders' }],
  DualCLIPLoader: [1, 2].map((i) => ({ input: `clip_name${i}`, folder: 'text_encoders' })),
  TripleCLIPLoader: [1, 2, 3].map((i) => ({ input: `clip_name${i}`, folder: 'text_encoders' })),
  QuadrupleCLIPLoader: [1, 2, 3, 4].map((i) => ({ input: `clip_name${i}`, folder: 'text_encoders' })),
  VAELoader: [{ input: 'vae_name', folder: 'vae' }],
  LoraLoaderModelOnly: [{ input: 'lora_name', folder: 'loras' }],
  LoraLoader: [{ input: 'lora_name', folder: 'loras' }],
  CLIPVisionLoader: [{ input: 'clip_name', folder: 'clip_vision' }],
  UpscaleModelLoader: [{ input: 'model_name', folder: 'upscale_models' }],
  ControlNetLoader: [{ input: 'control_net_name', folder: 'controlnet' }],
  StyleModelLoader: [{ input: 'style_model_name', folder: 'style_models' }]
}
/** Folders ComfyUI also reads under an older name. */
const LEGACY_FOLDERS: Record<string, string[]> = { text_encoders: ['clip'] }
const MODEL_EXT = /\.(safetensors|sft|ckpt|pt|pth|bin|gguf)$/i

export interface WorkflowFile {
  /** Node ids that read it. */
  nodes: string[]
  comfyFolder: string
  /** The name as the workflow has it (may hold sub-folders). */
  name: string
  /** Where the file sits relative to the models folder, first candidate first. */
  candidates: string[]
}

/** Every model file the (pruned) workflow loads besides the node `skipId`, and loader nodes this app does not know. */
export function workflowFiles(nodes: Nodes, skipId: string): { files: WorkflowFile[]; unknown: string[] } {
  const files = new Map<string, WorkflowFile>()
  const unknown = new Set<string>()
  for (const [id, n] of Object.entries(nodes)) {
    if (id === skipId) continue
    const known = LOADERS[n.class_type]
    if (known) {
      for (const k of known) {
        const v = n.inputs[k.input]
        if (typeof v !== 'string' || v.trim() === '') continue
        const key = `${k.folder}\u0001${v}`
        const hit = files.get(key)
        if (hit) hit.nodes.push(id)
        else {
          files.set(key, {
            nodes: [id],
            comfyFolder: k.folder,
            name: v,
            candidates: [k.folder, ...(LEGACY_FOLDERS[k.folder] ?? [])].map((f) => `${f}/${v.replace(/\\/g, '/')}`)
          })
        }
      }
    } else {
      // Any other node that names a model file (a loader of a node pack, or a patch with its own file such as a
      // preview VAE): the file is neither checked nor sent, so say so.
      for (const v of Object.values(n.inputs)) {
        if (typeof v === 'string' && !/[\r\n]/.test(v) && MODEL_EXT.test(v.trim())) unknown.add(n.class_type)
      }
    }
  }
  return { files: [...files.values()], unknown: [...unknown] }
}

/**
 * A name a workflow may use: relative, no "..", no drive or absolute path, no control characters, and every part a name
 * Windows can hold (no device name such as NUL or COM1 with any extension, no ":" alternate stream, no trailing dot or
 * space).
 */
export function safeModelName(name: string): boolean {
  const n = name.replace(/\\/g, '/')
  if (n === '' || n.startsWith('/') || /^[A-Za-z]:/.test(n) || n.includes('\0') || /[\r\n]/.test(n)) return false
  return n.split('/').every((p) => p !== '' && p !== '.' && p !== '..' && namePartProblem(p) === null)
}

export function baseName(name: string): string {
  const parts = name.replace(/\\/g, '/').split('/')
  return parts[parts.length - 1]
}

export interface WorkflowInputFile {
  readers: Array<{ nodeId: string; input: string }>
  folder: 'input' | 'output' | 'temp'
  relativePath: string
  name: string
}

/** Input assets read by supported ComfyUI loaders, with distinct names for the staged input folder. */
export function workflowInputFiles(nodes: Nodes): WorkflowInputFile[] {
  const loaders: Record<string, { input: string; folder: WorkflowInputFile['folder'] }> = {
    LoadImage: { input: 'image', folder: 'input' }, LoadImageMask: { input: 'image', folder: 'input' },
    LoadImageOutput: { input: 'image', folder: 'output' }, LoadVideo: { input: 'file', folder: 'input' },
    LoadAudio: { input: 'audio', folder: 'input' }, VHS_LoadVideo: { input: 'video', folder: 'input' },
    VHS_LoadAudioUpload: { input: 'audio', folder: 'input' }
  }
  const files = new Map<string, WorkflowInputFile>()
  const names = new Set<string>()
  for (const [nodeId, node] of Object.entries(nodes)) {
    const loader = loaders[node.class_type]
    if (!loader) continue
    const value = node.inputs[loader.input]
    if (typeof value !== 'string' || !value.trim()) continue
    const annotation = / \[(input|output|temp)\]$/.exec(value)
    const folder = (annotation?.[1] ?? loader.folder) as WorkflowInputFile['folder']
    const relativePath = annotation ? value.slice(0, -annotation[0].length) : value
    const key = `${folder}\0${relativePath.replace(/\\/g, '/')}`
    const hit = files.get(key)
    if (hit) { hit.readers.push({ nodeId, input: loader.input }); continue }
    const base = baseName(relativePath)
    let name = base
    // Upper then lower case folds like Python's casefold (mqo checks names with it): "Straße" and "strasse" clash.
    const fold = (n: string): string => n.toUpperCase().toLowerCase()
    for (let i = 2; names.has(fold(name)); i++) name = `${i}_${base}`
    names.add(fold(name))
    files.set(key, { readers: [{ nodeId, input: loader.input }], folder, relativePath, name })
  }
  return [...files.values()]
}

export function flattenInputNames(workflow: Record<string, unknown>, files: WorkflowInputFile[]): Record<string, unknown> {
  const out = JSON.parse(JSON.stringify(workflow)) as Nodes
  for (const file of files) for (const reader of file.readers) {
    if (out[reader.nodeId]) out[reader.nodeId].inputs[reader.input] = file.name
  }
  return out
}

/**
 * Two workflow files of one folder that would get the same plain name once the folders are dropped (mqo gives ComfyUI
 * one folder per file, so the workflow names its files by their plain names). Returns the clashing names.
 */
export function nameClashes(files: WorkflowFile[]): string[] {
  const seen = new Map<string, string>()
  const clash = new Set<string>()
  for (const f of files) {
    const key = `${f.comfyFolder}/${baseName(f.name)}`
    const prev = seen.get(key)
    if (prev !== undefined && prev !== f.name) clash.add(baseName(f.name))
    seen.set(key, f.name)
  }
  return [...clash]
}

/** Sets every loader file input of the workflow to its plain name (the folder part is dropped), as job.json's extra files are named. */
export function flattenLoaderNames(workflow: Record<string, unknown>, files: WorkflowFile[]): Record<string, unknown> {
  const out = JSON.parse(JSON.stringify(workflow)) as Nodes
  for (const f of files) {
    for (const id of f.nodes) {
      const n = out[id]
      if (!n) continue
      for (const [k, v] of Object.entries(n.inputs)) if (v === f.name && typeof v === 'string') n.inputs[k] = baseName(f.name)
    }
  }
  return out
}

// ---------------------------------------------------------------------------------------------------------------
// job.json

export interface MeasureJobParts {
  name: string
  /** Absolute path of the diffusion model (a Windows path for a local run; a rental's paths are still WSL's). */
  modelPath: string
  modelNode: string
  extraFiles: Array<{ comfy_folder: string; name: string; source: string }>
  inputFiles?: Array<{ source: string; name: string }>
  /** target "vast" only: local ComfyUI custom node packs to upload and install on the rental. */
  customNodePacks?: CustomNodePackSpec[]
  runDir: string
  comfyRoot: string
  /**
   * This PC's physical memory in bytes (a local run): the memory cap then never raises the engine guard's limit above its
   * own default (70 % of it). Unknown: the cap is sent as it is.
   */
  totalRamBytes?: number | null
}

/**
 * The engine's process limit for a local run (job `local.max_ram_gb`). The memory cap used to be a systemd-run scope in
 * WSL; on Windows there is no such scope, so the cap goes to the engine's own memory guard instead (exit 86). mqo's
 * `max_ram_gb` REPLACES the guard's default limit (70 % of the PC's memory), so a cap may only lower that limit, never
 * raise it: with "Max RAM" set, the smaller of the two; without it, the smaller of the cap and the guard's default
 * (when this PC's memory is known). null = the guard's own default.
 */
export function effectiveMaxRamGb(req: Pick<QuantMeasureRequest, 'maxRamGb' | 'memCapGb'>, totalRamBytes: number | null = null): number | null {
  const ok = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v > 0
  const max = ok(req.maxRamGb) ? req.maxRamGb : null
  const cap = ok(req.memCapGb) ? req.memCapGb : null
  if (max !== null) return cap !== null ? Math.min(max, cap) : max
  if (cap === null) return null
  if (!ok(totalRamBytes)) return cap
  // The guard's own default for this PC (mqo ramguard.default_limits), to 0.01 GB below.
  const guardDefault = Math.floor(((totalRamBytes * GUARD_DEFAULT_FRACTION) / 1024 ** 3) * 100) / 100
  return cap < guardDefault ? cap : null
}

/** mqo ramguard.DEFAULT_LIMIT_FRACTION: the guard's process limit is this share of the machine's memory. */
const GUARD_DEFAULT_FRACTION = 0.7

/** The mqo/1 job file of a measurement (CONTRACTS.md "job.json"). Never holds a secret. */
export function buildJobJson(req: QuantMeasureRequest, p: MeasureJobParts, loadCustomNodes: boolean, ignoreMachines: number[] = [], favoriteMachines: number[] = []): Record<string, unknown> {
  const local: Record<string, unknown> = { comfy_root: p.comfyRoot, load_custom_nodes: loadCustomNodes }
  if (req.device?.kind === 'gpu') local.cuda_device = req.device.index
  const maxRam = effectiveMaxRamGb(req, p.totalRamBytes ?? null)
  if (maxRam !== null) local.max_ram_gb = maxRam
  if (req.minFreeRamGb !== null) local.min_free_ram_gb = req.minFreeRamGb
  const remote = req.target === 'vast'
  return {
    schema: 'mqo/1',
    kind: 'job',
    name: p.name,
    target: remote ? 'vast' : 'local',
    model: { source: remote && req.remoteSource ? req.remoteSource : p.modelPath },
    workflow: 'workflow.json',
    // For a rental the caller has already put each file's remote source (from extraSources) in place of its path.
    extra_files: p.extraFiles,
    ...(p.inputFiles?.length ? { input_files: p.inputFiles } : {}),
    ...(remote && p.customNodePacks?.length ? { custom_node_packs: p.customNodePacks } : {}),
    model_node: p.modelNode,
    calibration: {
      prompts: req.prompts.map((t) => t.trim()),
      seeds: req.seeds,
      steps: req.steps,
      max_tokens_per_layer: req.maxTokensPerLayer,
      timestep_samples: req.timestepSamples
    },
    measure: { formats: ['int8_convrot', 'nvfp4'], benchmark: req.benchmark, bench_iters: 20 },
    verify: { enabled: false },
    output: { dir: p.runDir },
    ...(remote ? vastJobBlocks(req, ignoreMachines, favoriteMachines) : { local })
  }
}

/** A job name mqo accepts as a folder-safe label: the model stem, letters/digits/-_. only. */
export function measureJobName(source: string): string {
  const stem = baseName(source).replace(/\.safetensors$/i, '')
  const clean = stem.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '')
  return `measure-${clean || 'model'}`.slice(0, 80)
}

// ---------------------------------------------------------------------------------------------------------------
// run script

export interface MeasureScriptOptions {
  /** Absolute run folder (holds job.json): `<base>\quant\<id>` for a local run. */
  cwd: string
  installDir: string
  device: QuantMeasureRequest['device']
  /** Kernel memory cap in GiB through systemd-run; null/undefined = none. */
  memCapGb?: number | null
  /** `systemd-run --user --scope` works in the distro. */
  systemdRun: boolean
  args: string[]
}

/**
 * `python -m mqo <args>` for a measurement, with identity lines first. A GPU run keeps CUDA_VISIBLE_DEVICES as it is
 * (mqo sets it from local.cuda_device; with PCI_BUS_ID order that number is the nvidia-smi index); a CPU run empties it.
 * With a cap and systemd-run, `exec systemd-run --scope` replaces bash and then the command itself, so the pid printed
 * first stays the Python process.
 */
export function buildMeasureScript(s: OwnServerSettings, o: MeasureScriptOptions): string {
  const python = `${pythonExpr(s)} -m mqo ${o.args.map(shellQuote).join(' ')}`
  const cap = o.memCapGb !== null && o.memCapGb !== undefined && o.systemdRun ? Math.max(1, Math.round(o.memCapGb)) : null
  const lines = [
    `RULZ_COMFY="$(cd ${bashPath(s.comfyDir)} 2>/dev/null && pwd -P)" || { echo "RULZ_ERR=The ComfyUI folder was not found."; exit 3; }`,
    `cd -- ${shellQuote(o.cwd)} || { echo "RULZ_ERR=The run folder was not found."; exit 3; }`,
    `RULZ_START="${START_TIME_OF('$$')}"`,
    'echo "RULZ_PID=$$"',
    'echo "RULZ_START=$RULZ_START"',
    ...(o.device.kind === 'cpu' ? ['export CUDA_VISIBLE_DEVICES='] : []),
    'export CUDA_DEVICE_ORDER=PCI_BUS_ID',
    'export PYTHONUNBUFFERED=1',
    `export PYTHONPATH=${shellQuote(o.installDir)}`,
    'export MQO_COMFY_ROOT="$RULZ_COMFY"',
    cap !== null ? `exec systemd-run --user --scope -q -p MemoryMax=${cap}G -p MemorySwapMax=0 -- ${python}` : `exec ${python}`,
    ''
  ]
  return lines.join('\n')
}

/** Prints RULZ_CHK_SYSTEMD=0|1 and RULZ_CHK_LPIPS=<version or empty>; starts no GPU work and imports no torch. */
export function buildCheckEnvScript(s: OwnServerSettings): string {
  return [
    `RULZ_COMFY="$(cd ${bashPath(s.comfyDir)} 2>/dev/null && pwd -P)" || RULZ_COMFY=""`,
    'if systemd-run --user --scope -q -p MemoryMax=1G -p MemorySwapMax=0 true >/dev/null 2>&1; then echo "RULZ_CHK_SYSTEMD=1"; else echo "RULZ_CHK_SYSTEMD=0"; fi',
    'export CUDA_VISIBLE_DEVICES=',
    `PY=${pythonExpr(s)}`,
    'V="$("$PY" -c "from importlib import metadata; print(metadata.version(\'lpips\'))" 2>/dev/null | tail -n 1)"',
    'echo "RULZ_CHK_LPIPS=$V"',
    'true',
    ''
  ].join('\n')
}

export function parseCheckEnv(stdout: string): { systemdRun: boolean; lpips: string | null } {
  const lp = /^RULZ_CHK_LPIPS=(.*)$/m.exec(stdout)?.[1]?.replace(/\r$/, '').trim()
  return { systemdRun: /^RULZ_CHK_SYSTEMD=1/m.test(stdout), lpips: lp ? lp : null }
}

export interface NodePacksScriptOptions {
  /** Absolute ComfyUI folder in WSL. */
  comfyRoot: string
  /** Absolute WSL path of the pruned API-format workflow JSON. */
  workflowPath: string
  /** Absolute WSL folder holding the bundled mqo package. */
  installDir: string
}

const NODE_PACKS_START = 'RULZ_NODE_PACKS_START'
const NODE_PACKS_END = 'RULZ_NODE_PACKS_END'

/** Runs `mqo node-packs` on CPU (CUDA_VISIBLE_DEVICES empty for this command only) and wraps stdout in markers. */
export function buildNodePacksScript(s: OwnServerSettings, o: NodePacksScriptOptions): string {
  return [
    `RULZ_COMFY=${shellQuote(o.comfyRoot)}`,
    'export PYTHONUNBUFFERED=1',
    `export PYTHONPATH=${shellQuote(o.installDir)}`,
    `echo ${NODE_PACKS_START}`,
    `CUDA_VISIBLE_DEVICES= ${pythonExpr(s)} -m mqo node-packs --comfy-root ${shellQuote(o.comfyRoot)} --workflow ${shellQuote(o.workflowPath)}`,
    'RULZ_RC=$?',
    'echo ""',
    `echo ${NODE_PACKS_END}`,
    'exit "$RULZ_RC"',
    ''
  ].join('\n')
}

export interface SourceCheckScriptOptions {
  /** Absolute WSL folder holding the bundled mqo package. */
  installDir: string
  /** Remote sources (`hf:`, `civitai:`) to look up. */
  sources: string[]
  /** Pass --tokens: mqo reads HF_TOKEN / CIVITAI_TOKEN from the environment (never from the command line). */
  tokens: boolean
}

const SOURCE_CHECK_START = 'RULZ_SOURCE_CHECK_START'
const SOURCE_CHECK_END = 'RULZ_SOURCE_CHECK_END'

/** Runs `mqo check-sources` (no torch, no ComfyUI) and wraps stdout in markers. */
export function buildSourceCheckScript(s: OwnServerSettings, o: SourceCheckScriptOptions): string {
  const args = ['-m mqo check-sources', ...(o.tokens ? ['--tokens'] : []), ...o.sources.map(shellQuote)].join(' ')
  return [
    // pythonExpr resolves a relative interpreter (the ComfyUI venv) against $RULZ_COMFY
    `RULZ_COMFY="$(cd ${bashPath(s.comfyDir)} 2>/dev/null && pwd -P)" || RULZ_COMFY=""`,
    'export PYTHONUNBUFFERED=1',
    `export PYTHONPATH=${shellQuote(o.installDir)}`,
    `echo ${SOURCE_CHECK_START}`,
    `${pythonExpr(s)} ${args}`,
    'RULZ_RC=$?',
    'echo ""',
    `echo ${SOURCE_CHECK_END}`,
    'exit "$RULZ_RC"',
    ''
  ].join('\n')
}

export type SourceStatus = 'ok' | 'not-found' | 'denied' | 'unreachable' | 'invalid' | 'skipped'

export interface SourceCheckEntry {
  source: string
  status: SourceStatus
  detail: string
}

const SOURCE_STATUSES = new Set<string>(['ok', 'not-found', 'denied', 'unreachable', 'invalid', 'skipped'])

/** Parses `mqo check-sources` stdout (markers optional, log lines before the JSON tolerated). */
export function parseSourceCheck(stdout: string): SourceCheckEntry[] {
  let slice = stdout
  const startMatch = new RegExp(`^${SOURCE_CHECK_START}\\r?$`, 'm').exec(stdout)
  if (startMatch) {
    const afterStart = stdout.slice(startMatch.index + startMatch[0].length)
    const endMatch = new RegExp(`^${SOURCE_CHECK_END}\\r?$`, 'm').exec(afterStart)
    slice = endMatch ? afterStart.slice(0, endMatch.index) : afterStart
  }
  const raw = trailingJsonObject(slice)
  if (!raw) throw new Error('mqo check-sources printed no valid JSON.')
  if (raw.schema !== 'mqo/1' || raw.kind !== 'source-check' || !Array.isArray(raw.sources)) {
    throw new Error('mqo check-sources returned an unexpected result.')
  }
  const out: SourceCheckEntry[] = []
  for (const item of raw.sources) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) throw new Error('mqo check-sources returned an invalid entry.')
    const e = item as Record<string, unknown>
    if (typeof e.source !== 'string' || e.source === '') throw new Error('mqo check-sources returned an entry without a source.')
    if (typeof e.status !== 'string' || !SOURCE_STATUSES.has(e.status)) throw new Error('mqo check-sources returned an unknown status.')
    if (typeof e.detail !== 'string') throw new Error('mqo check-sources returned an entry without a detail.')
    out.push({ source: e.source, status: e.status as SourceStatus, detail: e.detail })
  }
  return out
}

function extractBalancedObject(text: string, start: number): { json: string; end: number } | null {
  let depth = 0
  let inString = false
  let escape = false
  for (let i = start; i < text.length; i++) {
    const ch = text[i]
    if (inString) {
      if (escape) escape = false
      else if (ch === '\\') escape = true
      else if (ch === '"') inString = false
      continue
    }
    if (ch === '"') inString = true
    else if (ch === '{') depth++
    else if (ch === '}') {
      depth--
      if (depth === 0) return { json: text.slice(start, i + 1), end: i + 1 }
    }
  }
  return null
}

function nextNonSpace(text: string, from: number): string {
  for (let i = from; i < text.length; i++) {
    const c = text[i]
    if (c !== ' ' && c !== '\t' && c !== '\r' && c !== '\n') return c
  }
  return ''
}

/**
 * The JSON object that ends the output (only whitespace after it), starting at the beginning of a line; log lines
 * before it are ignored. null when the output does not end with a complete object.
 */
function trailingJsonObject(text: string): Record<string, unknown> | null {
  const body = text.replace(/\s+$/, '')
  for (let at = body.lastIndexOf('{'); at >= 0; at = at > 0 ? body.lastIndexOf('{', at - 1) : -1) {
    if (at > 0 && body[at - 1] !== '\n') continue
    const next = nextNonSpace(body, at + 1)
    if (next !== '"' && next !== '}') continue
    const found = extractBalancedObject(body, at)
    if (!found || body.slice(found.end).trim() !== '') continue
    try {
      const parsed = JSON.parse(found.json)
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed as Record<string, unknown>
    } catch {
      // not valid JSON from here; an earlier line start may hold the object
    }
  }
  return null
}

const PACK_METHODS = new Set(['git', 'tracking', 'file'])

/** Parses `mqo node-packs` stdout (with or without wrapper markers, tolerating surrounding log lines). */
export function parseNodePacks(stdout: string): NodePacksResult {
  let slice = stdout
  const startMatch = new RegExp(`^${NODE_PACKS_START}\\r?$`, 'm').exec(stdout)
  if (startMatch) {
    const afterStart = stdout.slice(startMatch.index + startMatch[0].length)
    const endMatch = new RegExp(`^${NODE_PACKS_END}\\r?$`, 'm').exec(afterStart)
    slice = endMatch ? afterStart.slice(0, endMatch.index) : afterStart
  }
  // mqo prints the result last: it must run to the end of the output, so an earlier complete object (a log line) can
  // never stand in for a cut-off result.
  const raw = trailingJsonObject(slice)
  if (!raw) {
    const err = /RULZ_ERR=([^\r\n]*)/.exec(stdout)?.[1]?.trim()
    throw new Error(err || 'mqo node-packs printed no valid JSON.')
  }
  if (raw.schema !== 'mqo/1' || raw.kind !== 'node-packs') {
    throw new Error('mqo node-packs returned an unexpected result.')
  }
  if (!Array.isArray(raw.packs) || !Array.isArray(raw.missing)) {
    throw new Error('mqo node-packs returned an unexpected result.')
  }
  if (typeof raw.builtin !== 'number' || !Number.isFinite(raw.builtin) || raw.builtin < 0) {
    throw new Error('mqo node-packs returned an invalid builtin node count.')
  }
  if (!raw.missing.every((m) => typeof m === 'string')) {
    throw new Error('mqo node-packs returned an invalid missing node list.')
  }
  const packs: NodePackInfo[] = []
  for (const item of raw.packs) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      throw new Error('mqo node-packs returned an invalid pack entry.')
    }
    const p = item as Record<string, unknown>
    if (typeof p.name !== 'string' || p.name.trim() === '') {
      throw new Error('mqo node-packs returned a pack without a name.')
    }
    if (typeof p.path !== 'string') {
      throw new Error(`mqo node-packs returned an invalid path for ${p.name}.`)
    }
    if (p.method !== null && (typeof p.method !== 'string' || !PACK_METHODS.has(p.method))) {
      throw new Error(`mqo node-packs returned an unknown method for ${p.name}.`)
    }
    if (typeof p.files !== 'number' || !Number.isFinite(p.files) || p.files < 0) {
      throw new Error(`mqo node-packs returned an invalid file count for ${p.name}.`)
    }
    if (typeof p.bytes !== 'number' || !Number.isFinite(p.bytes) || p.bytes < 0) {
      throw new Error(`mqo node-packs returned an invalid size for ${p.name}.`)
    }
    if (!Array.isArray(p.classes) || !p.classes.every((c) => typeof c === 'string')) {
      throw new Error(`mqo node-packs returned an invalid node list for ${p.name}.`)
    }
    if (p.modified !== undefined && (!Array.isArray(p.modified) || !p.modified.every((m) => typeof m === 'string'))) {
      throw new Error(`mqo node-packs returned an invalid modified file list for ${p.name}.`)
    }
    const modified = Array.isArray(p.modified) ? (p.modified as string[]) : []
    if (p.problem !== null && typeof p.problem !== 'string') {
      throw new Error(`mqo node-packs returned an invalid problem for ${p.name}.`)
    }
    const problem = typeof p.problem === 'string' && p.problem.trim() !== '' ? p.problem.trim() : null
    if (!problem && p.path.trim() === '') {
      throw new Error(`mqo node-packs returned an empty path for ${p.name}.`)
    }
    packs.push({
      name: p.name,
      path: p.path,
      method: p.method as NodePackMethod,
      files: p.files,
      bytes: p.bytes,
      classes: p.classes as string[],
      modified,
      problem
    })
  }
  return { packs, missing: raw.missing as string[], builtin: raw.builtin }
}

/** Human-readable byte size for custom node packs (B, KB, MB, GB). */
export function formatPackBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 B'
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${Math.round(bytes)} B`
}

const NODE_PACK_MODIFIED_SHOWN = 5

/** Plain-English confirmation text listing custom node packs, file counts, sizes and any locally modified files. */
export function formatNodePacksConfirm(packs: NodePackInfo[]): string {
  const list = packs
    .map((p) => {
      const files = `${p.files} ${p.files === 1 ? 'file' : 'files'}`
      const size = formatPackBytes(p.bytes)
      if (p.modified.length === 0) return `${p.name} (${files}, ${size})`
      // quoted, so a path holding ", " or odd characters cannot pass for two files
      const shown = p.modified.slice(0, NODE_PACK_MODIFIED_SHOWN).map((m) => JSON.stringify(m)).join(', ')
      const rest = p.modified.length - NODE_PACK_MODIFIED_SHOWN
      const paths = rest > 0 ? `${shown}, and ${rest} more` : shown
      const changed = `${p.modified.length} ${p.modified.length === 1 ? 'file' : 'files'} changed since the last commit`
      return `${p.name} (${files}, ${size}, ${changed}: ${paths})`
    })
    .join(', ')
  const lead =
    packs.length === 1
      ? 'Send this node pack to the rented machine and install it there'
      : 'Send these node packs to the rented machine and install them there'
  return `${lead}: ${list}. Only each pack's own files are sent (git-tracked files or the pack's registry file list); files that look like keys or passwords are refused.`
}

/**
 * The confirm code of a pack list: `node-packs-<fingerprint>` of the names, file counts, sizes and changed files the
 * user saw. A different list at the start gets a different code, so an earlier tick never covers packs not shown.
 */
export function nodePacksConfirmCode(packs: NodePackInfo[]): string {
  const seen = packs.map((p) => [p.name, p.path, p.files, p.bytes, p.modified])
  return `node-packs-${createHash('sha256').update(JSON.stringify(seen)).digest('hex').slice(0, 12)}`
}

/** For every wanted file the first candidate that exists: `RULZ_XFILE|<index>|<absolute path>` (nothing when none exists). */
export function buildFindFilesScript(modelsAbs: string, wanted: string[][]): string {
  const base = modelsAbs.replace(/\/+$/, '')
  const lines: string[] = []
  wanted.forEach((cands, i) => {
    const list = cands.map((c) => shellQuote(`${base}/${c}`)).join(' ')
    lines.push(`for P in ${list}; do if [ -f "$P" ]; then echo "RULZ_XFILE|${i}|$P"; break; fi; done`)
  })
  lines.push('true', '')
  return lines.join('\n')
}

export function parseFoundFiles(stdout: string): Map<number, string> {
  const out = new Map<number, string>()
  for (const raw of stdout.split('\n')) {
    const m = /^RULZ_XFILE\|(\d+)\|(\/.*)$/.exec(raw.replace(/\r$/, ''))
    if (m) out.set(Number(m[1]), m[2])
  }
  return out
}

/** Check absolute input paths in one WSL call using the same protocol as model file checks. */
export function buildFindInputFilesScript(files: Array<{ path: string; base: string }>): string {
  // A file counts only when its real path (symlinks followed) stays inside its ComfyUI folder, so a symlink in
  // ComfyUI/input can never send a file from elsewhere (an SSH key, say) to a rented machine. The real path is reported.
  const lines = files.map(
    (f, i) =>
      `P=${shellQuote(f.path)}; B=${shellQuote(f.base)}; if [ -f "$P" ]; then R=$(realpath -e -- "$P" 2>/dev/null) && RB=$(realpath -e -- "$B" 2>/dev/null) && case "$R" in "$RB"/*) echo "RULZ_XFILE|${i}|$R";; esac; fi`
  )
  return [...lines, 'true', ''].join('\n')
}

export function parseFoundInputFiles(stdout: string): Map<number, string> {
  return parseFoundFiles(stdout)
}

/** `du -sb` of the calibration folder: RULZ_DU=<bytes> (0 when the folder is missing). */
export function buildCaptureSizeScript(runDir: string): string {
  return [`D=${shellQuote(`${runDir.replace(/\/+$/, '')}/${CAPTURE_DIR}`)}`, 'if [ -d "$D" ]; then echo "RULZ_DU=$(du -sb -- "$D" 2>/dev/null | cut -f1)"; else echo "RULZ_DU=0"; fi', 'true', ''].join('\n')
}

export function parseCaptureSize(stdout: string): number | null {
  const m = /RULZ_DU=(\d+)/.exec(stdout)
  return m ? Number(m[1]) : null
}

/** Where mqo writes the layer captures of a run (engine calibrate.py: `<out_dir>/calibration`). */
export const CAPTURE_DIR = 'calibration'

/**
 * Deletes only `<runDir>/calibration`; refuses a symlink, and refuses when the run folder's physical path (every link
 * resolved) is no longer exactly the recorded one (runDir was recorded with `pwd -P` when the run started). The caller
 * has checked runDir with isRunDir.
 */
export function buildDeleteCapturesScript(runDir: string): string {
  const run = runDir.replace(/\/+$/, '')
  return [
    `RUN=${shellQuote(run)}`,
    'REAL="$(cd -P -- "$RUN" 2>/dev/null && pwd -P)" || REAL=""',
    'if [ "$REAL" != "$RUN" ]; then echo "RULZ_ERR=The run folder has moved or is reached through a link, so nothing was deleted."; exit 3; fi',
    `D=${shellQuote(`${run}/${CAPTURE_DIR}`)}`,
    'if [ -L "$D" ]; then echo "RULZ_ERR=The captures folder is a link and was left alone."; exit 3; fi',
    'if [ -d "$D" ]; then rm -rf -- "$D" || { echo "RULZ_ERR=The captures could not be deleted."; exit 4; }; fi',
    'echo RULZ_DELETED=1',
    'true',
    ''
  ].join('\n')
}

// ---------------------------------------------------------------------------------------------------------------
// progress

export type MeasureProgress = { stage: 'calibrate'; done: number; total: number } | { stage: 'measure'; done: number; total: number }

/** `[mqo] calibration run i/n seed=...` -> runs done = i - 1; `[mqo] measured i/n layers` -> layers done = i. */
export function parseMeasureLine(line: string): MeasureProgress | null {
  const c = /\[mqo\] calibration run (\d+)\/(\d+)/.exec(line)
  if (c) return { stage: 'calibrate', done: Math.max(0, Number(c[1]) - 1), total: Number(c[2]) }
  const m = /\[mqo\] measured (\d+)\/(\d+) layers/.exec(line)
  if (m) return { stage: 'measure', done: Number(m[1]), total: Number(m[2]) }
  return null
}

// ---------------------------------------------------------------------------------------------------------------
// issues

export function gibText(mib: number): string {
  return `${(mib / 1024).toFixed(1)} GiB`
}

export function isBlackwell(gpu: GpuInfo | undefined, computeCap: number | null | undefined): boolean {
  if (typeof computeCap === 'number' && Number.isFinite(computeCap)) return computeCap >= 10
  return !!gpu && /RTX\s*50/i.test(gpu.name)
}

export interface DeviceFacts {
  gpus: GpuInfo[]
  computeCaps: Record<number, number>
  /** The own ComfyUI server is starting or running on this GPU index. */
  ownServerGpu: number | null
  /** Always false on Windows (kept for the vast checks, which do not use it). The memory cap needs no tool now. */
  systemdRun?: boolean
  lpips: string | null
}

/** Issues that come from the chosen device, memory cap and tools (not from the files). */
export function deviceIssues(req: QuantMeasureRequest, f: DeviceFacts): QuantMeasureIssue[] {
  const out: QuantMeasureIssue[] = []
  if (req.device?.kind === 'cpu') {
    out.push({ level: 'confirm', code: 'cpu-slow', message: 'Measuring on the CPU takes hours and gives no speed numbers.' })
  } else if (req.device?.kind === 'gpu') {
    const idx = req.device.index
    const gpu = f.gpus.find((g) => g.index === idx)
    if (!gpu) {
      out.push({ level: 'block', code: 'gpu-missing', message: `GPU ${idx} was not found. Check nvidia-smi or choose another device.` })
    } else {
      if (f.ownServerGpu === idx) {
        out.push({
          level: 'confirm',
          code: 'gpu-own-server',
          message: `The app's own ComfyUI server runs on GPU ${idx} (${gpu.name}), so the measurement may run out of memory. Stop it on the Server page, or confirm to go on.`
        })
      }
      const free = gpu.memoryTotalMiB - gpu.memoryUsedMiB
      if (gpu.memoryTotalMiB > 0 && free < GPU_MIN_FREE_MIB) {
        out.push({
          level: 'confirm',
          code: 'gpu-busy',
          message: `GPU ${idx} (${gpu.name}) has ${gibText(Math.max(0, free))} free (${gibText(gpu.memoryUsedMiB)} of ${gibText(gpu.memoryTotalMiB)} used). The measurement may run out of memory.`
        })
      }
      if (req.benchmark && !isBlackwell(gpu, f.computeCaps[idx])) {
        out.push({ level: 'info', code: 'no-nvfp4-speed', message: 'nvfp4 speed cannot be timed on this card; its error is still measured.' })
      }
    }
  }
  if (!f.lpips) out.push({ level: 'info', code: 'lpips-missing', message: 'The lpips package is not installed. Measuring does not need it; Verify uses it for its LPIPS score.' })
  return out
}

/** Reasons a workflow cannot be measured, from its inspection (blocks) and the wording of its warnings. */
export function measureWorkflowProblem(info: GridTemplateInfo): string | null {
  if (info.error) return info.error
  if (!info.modelLoader) return 'The workflow has no model loader.'
  if (info.modelLoader.classType !== 'UNETLoader') return 'A diffusion-model workflow with Load Diffusion Model is needed; this one loads a checkpoint.'
  if (!info.promptInput) return 'The workflow has no prompt input.'
  return null
}

/** The Sweep page's inspection notes reworded for a measurement (merge and grid sentences dropped or changed). */
export function measureWarnings(warnings: string[]): string[] {
  const out: string[] = []
  for (const w of warnings) {
    if (/so only (diffusion-model|checkpoint) merges fit it/.test(w)) continue
    if (/own LoRA loaders/.test(w)) out.push('The workflow has its own LoRA loaders; they are part of the model that is measured.')
    else if (/the grid replaces it/.test(w)) out.push(w.replace('the grid replaces it with your prompts', 'the measurement replaces it with your prompts'))
    else out.push(w.replace(/\bThe template\b/g, 'The workflow').replace(/\btemplate\b/g, 'workflow'))
  }
  return out
}

/** `nvidia-smi --query-gpu=index,compute_cap` rows -> { index: capability }. */
export function parseComputeCaps(csv: string): Record<number, number> {
  const out: Record<number, number> = {}
  for (const raw of csv.split(/\r?\n/)) {
    const [i, c] = raw.split(',').map((p) => p.trim())
    if (!/^\d+$/.test(i ?? '')) continue
    const v = Number.parseFloat(c ?? '')
    if (Number.isFinite(v)) out[Number(i)] = v
  }
  return out
}
