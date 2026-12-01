// Pure logic of the measuring run (Q2): request checks, the model files a workflow loads, job.json for `mqo run`, the
// run script, progress lines and the issue list of quant:checkMeasure. No I/O.
import type { GridTemplateInfo } from '@shared/grid'
import {
  MEASURE_MAX_PROMPTS,
  MEASURE_MAX_SEEDS,
  type QuantMeasureIssue,
  type QuantMeasureRequest
} from '@shared/quant'
import type { GpuInfo, OwnServerSettings } from '@shared/types'
import { bashPath } from '../server/scripts'
import { shellQuote } from '../server/wsl'
import { pythonExpr, START_TIME_OF } from './scripts'
import { validateVastRequest, vastJobBlocks } from './vast'

/** Free VRAM below this asks for a confirmation before a measurement. */
export const GPU_MIN_FREE_MIB = 4096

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
    } else if (/loader/i.test(n.class_type)) {
      for (const [k, v] of Object.entries(n.inputs)) {
        if (/_name\d*$/.test(k) && typeof v === 'string' && MODEL_EXT.test(v)) unknown.add(n.class_type)
      }
    }
  }
  return { files: [...files.values()], unknown: [...unknown] }
}

/** A name a workflow may use: relative, no "..", no drive or absolute path, no control characters. */
export function safeModelName(name: string): boolean {
  const n = name.replace(/\\/g, '/')
  if (n === '' || n.startsWith('/') || /^[A-Za-z]:/.test(n) || n.includes('\0') || /[\r\n]/.test(n)) return false
  return n.split('/').every((p) => p !== '' && p !== '.' && p !== '..')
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
    for (let i = 2; names.has(name.toLowerCase()); i++) name = `${i}_${base}`
    names.add(name.toLowerCase())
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
  /** Absolute WSL path of the diffusion model. */
  modelPath: string
  modelNode: string
  extraFiles: Array<{ comfy_folder: string; name: string; source: string }>
  inputFiles?: Array<{ source: string; name: string }>
  runDir: string
  comfyRoot: string
}

/** The mqo/1 job file of a measurement (CONTRACTS.md "job.json"). Never holds a secret. */
export function buildJobJson(req: QuantMeasureRequest, p: MeasureJobParts, loadCustomNodes: boolean): Record<string, unknown> {
  const local: Record<string, unknown> = { comfy_root: p.comfyRoot, load_custom_nodes: loadCustomNodes }
  if (req.device?.kind === 'gpu') local.cuda_device = req.device.index
  if (req.maxRamGb !== null) local.max_ram_gb = req.maxRamGb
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
    ...(remote ? vastJobBlocks(req) : { local })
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
  /** Absolute WSL run folder (holds job.json). */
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
export function buildFindInputFilesScript(paths: string[]): string {
  return buildFindFilesScript('', paths.map((path) => [path.replace(/^\//, '')]))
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
  systemdRun: boolean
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
  if (req.memCapGb !== null && req.memCapGb !== undefined && !f.systemdRun) {
    out.push({
      level: 'confirm',
      code: 'no-mem-cap',
      message: 'systemd-run is not available in WSL, so the memory cap cannot be set. The RAM guard of mqo still applies.'
    })
  }
  if (!f.lpips) out.push({ level: 'info', code: 'lpips-missing', message: 'The lpips package is not installed. It is only needed for the later image check.' })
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
