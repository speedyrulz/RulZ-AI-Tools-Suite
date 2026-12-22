// Pure logic of the verify run (Q4): request checks, the sidecar of a quantized file, job.json for `mqo verify`,
// progress lines, and the mapping of verify.json to the app's
// QuantVerifyResult. No I/O.
import { MEASURE_MAX_PROMPTS, VERIFY_MAX_SEEDS, type QuantRecord, type QuantVerifyModelStats, type QuantVerifyRequest, type QuantVerifyResult, type QuantVerifySample } from '@shared/quant'
import { namePartProblem } from '../win/paths'
import { baseName, effectiveMaxRamGb, type MeasureJobParts } from './measure'

const isInt = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v)

/** The only reference format a verification builds. */
export const VERIFY_REFERENCE_FORMAT = 'int8_convrot'

// ---------------------------------------------------------------------------------------------------------------
// request

/** Plain sentences for everything wrong with a request (empty = valid). Ranges are in QuantVerifyRequest's comments. */
export function validateVerifyRequest(req: QuantVerifyRequest): string[] {
  const out: string[] = []
  if (!req || typeof req !== 'object') return ['No verification was given.']
  if (typeof req.target !== 'string' || req.target.trim() === '') out.push('Choose the quantized file to verify.')
  else if (!/\.safetensors$/i.test(req.target.trim())) out.push('The quantized file must be a .safetensors file.')
  if (typeof req.workflowPath !== 'string' || req.workflowPath.trim() === '') out.push('Choose a workflow file.')
  if (!Array.isArray(req.prompts) || req.prompts.length < 1 || req.prompts.length > MEASURE_MAX_PROMPTS) {
    out.push(`Give 1 to ${MEASURE_MAX_PROMPTS} prompts.`)
  } else if (req.prompts.some((p) => typeof p !== 'string' || p.trim() === '')) out.push('Every prompt needs some text.')
  if (!Array.isArray(req.seeds) || req.seeds.length < 1 || req.seeds.length > VERIFY_MAX_SEEDS) {
    out.push(`Give 1 to ${VERIFY_MAX_SEEDS} seeds.`)
  } else if (req.seeds.some((s) => !isInt(s) || s < 0 || s > Number.MAX_SAFE_INTEGER)) out.push('Seeds are whole numbers from 0 up.')
  if (!isInt(req.steps) || req.steps < 1 || req.steps > 200) out.push('Steps must be a whole number from 1 to 200.')
  if (typeof req.referenceInt8 !== 'boolean') out.push('The all-int8 reference must be on or off.')
  const d = req.device as { kind?: unknown; index?: unknown } | null
  if (!d || (d.kind !== 'cpu' && !(d.kind === 'gpu' && isInt(d.index) && (d.index as number) >= 0))) out.push('Choose a GPU or the CPU.')
  const gb = (v: unknown): boolean => v === null || (typeof v === 'number' && Number.isFinite(v) && v > 0 && v <= 4096)
  if (!gb(req.maxRamGb)) out.push('The RAM limit must be a number of GB above 0.')
  if (!gb(req.minFreeRamGb)) out.push('The free RAM floor must be a number of GB above 0.')
  if (!gb(req.memCapGb)) out.push('The memory cap must be a number of GB above 0.')
  if (!Array.isArray(req.confirmed) || req.confirmed.some((c) => typeof c !== 'string')) out.push('The confirmations are not valid.')
  return out
}

/** Images a verification renders: one per seed for the original, the target and (when asked) the all-int8 reference. */
export function verifyImages(req: Pick<QuantVerifyRequest, 'seeds' | 'referenceInt8'>): number {
  const seeds = Array.isArray(req.seeds) ? req.seeds.length : 0
  return seeds * (2 + (req.referenceInt8 ? 1 : 0))
}

// ---------------------------------------------------------------------------------------------------------------
// the sidecar (<file>.recipe.json) of a file this app built

/**
 * A plain model file name in the run folder: letters, digits, space, - _ . only, no leading dot, ending in
 * `.safetensors` (the names this app gives its outputs). So the link can never sit where mqo writes a cache or
 * temporary file (which would then be written through the link into the user's model).
 */
export function safeOutputName(name: unknown): name is string {
  return typeof name === 'string' && name.length <= 200 && /^[A-Za-z0-9 _-][A-Za-z0-9 ._-]*\.safetensors$/.test(name)
}

/** The link name must also not be a name the engine writes itself in the run folder (an all-<format> reference). */
export function safeLinkName(name: unknown): name is string {
  // namePartProblem: also no Windows device name (con.safetensors, nul.safetensors, com1.x.safetensors ...).
  return safeOutputName(name) && !/_mqo_all_[a-z0-9_]+\.safetensors$/i.test(name) && namePartProblem(name) === null
}

export interface SidecarFacts {
  record: QuantRecord
  /** Name relative to diffusion_models. */
  source: string
  sourceSha256: string
  /** mqoRecipe.output_name: the name the run folder links the target under. */
  outputName: string
  label: string
}

/** Reads a sidecar's text; an `error` is a sentence for the user. */
export function parseSidecar(text: string): SidecarFacts | { error: string } {
  let raw: unknown
  try {
    raw = JSON.parse(text.charCodeAt(0) === 0xfeff ? text.slice(1) : text)
  } catch {
    return { error: 'its recipe file is not valid JSON.' }
  }
  const r = raw as Partial<QuantRecord> | null
  if (!r || typeof r !== 'object' || r.app !== 'RulZ Model Merger') return { error: 'its recipe file was not written by this app.' }
  const mq = r.mqoRecipe as Record<string, unknown> | undefined
  if (!mq || typeof mq !== 'object' || Array.isArray(mq)) return { error: 'its recipe file has no mqo recipe.' }
  const source = r.recipe?.source
  if (typeof source !== 'string' || source.trim() === '') return { error: 'its recipe file does not say which model it was made from.' }
  const sha = r.sourceSha256
  if (typeof sha !== 'string' || !/^[0-9a-fA-F]{64}$/.test(sha)) return { error: 'its recipe file has no checksum of the original model.' }
  if (!safeLinkName(mq.output_name)) return { error: 'its recipe file names an output file that cannot be used.' }
  const kind = r.kind === 'mix-quantize' ? 'mix-quantize' : r.kind === 'quick-quantize' ? 'quick-quantize' : null
  if (!kind) return { error: 'its recipe file is of an unknown kind.' }
  const fmt = r.recipe?.format
  const label = kind === 'mix-quantize' ? `mix: ${r.mix?.mixName || fmt || 'mix'}` : String(fmt ?? 'quantized')
  // Not trimmed: Windows allows a name that starts with a space.
  return { record: r as QuantRecord, source, sourceSha256: sha.toLowerCase(), outputName: mq.output_name, label }
}

/** mqo's name for the all-<format> reference file: `<stem of the source file>_mqo_all_<format>.safetensors`. */
export function referenceFileName(source: string, fmt: string = VERIFY_REFERENCE_FORMAT): string {
  const base = baseName(source)
  const dot = base.lastIndexOf('.')
  const stem = dot > 0 ? base.slice(0, dot) : base
  return `${stem}_mqo_all_${fmt}.safetensors`
}

// ---------------------------------------------------------------------------------------------------------------
// job.json

export interface VerifyJobParts extends MeasureJobParts {
  lpips: boolean
}

/** The mqo/1 job file of a verification (CONTRACTS.md "job.json"). Never holds a secret. */
export function buildVerifyJobJson(req: QuantVerifyRequest, p: VerifyJobParts, loadCustomNodes: boolean): Record<string, unknown> {
  const local: Record<string, unknown> = { comfy_root: p.comfyRoot, load_custom_nodes: loadCustomNodes }
  if (req.device.kind === 'gpu') local.cuda_device = req.device.index
  const maxRam = effectiveMaxRamGb(req, p.totalRamBytes ?? null)
  if (maxRam !== null) local.max_ram_gb = maxRam
  if (req.minFreeRamGb !== null) local.min_free_ram_gb = req.minFreeRamGb
  return {
    schema: 'mqo/1',
    kind: 'job',
    name: p.name,
    target: 'local',
    model: { source: p.modelPath },
    workflow: 'workflow.json',
    extra_files: p.extraFiles,
    ...(p.inputFiles?.length ? { input_files: p.inputFiles } : {}),
    model_node: p.modelNode,
    calibration: { prompts: req.prompts.map((t) => t.trim()), steps: req.steps },
    verify: { enabled: true, seeds: req.seeds, lpips: p.lpips, references: req.referenceInt8 ? [VERIFY_REFERENCE_FORMAT] : [] },
    output: { dir: p.runDir },
    local
  }
}

/** A job name mqo accepts as a folder-safe label. */
export function verifyJobName(target: string): string {
  const stem = baseName(target).replace(/\.safetensors$/i, '')
  const clean = stem.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '')
  return `verify-${clean || 'model'}`.slice(0, 80)
}

// ---------------------------------------------------------------------------------------------------------------
// the reuse check

/** What engine/win/verify_reuse.py printed: whether mqo will use the linked file as it is; null when it could not tell. */
export function parseUpToDate(stdout: string): boolean | null {
  const m = /^RULZ_UPTODATE=([01?])/m.exec(stdout)
  if (!m || m[1] === '?') return null
  return m[1] === '1'
}

// ---------------------------------------------------------------------------------------------------------------
// progress

export type VerifyProgress =
  | { stage: 'reference'; done: number; total: number }
  | { stage: 'render'; tag: string; seed: number }
  | { stage: 'wrote'; path: string }

/**
 * `[mqo] quantized i/n layers` -> building the reference; `[mqo] verify <tag> seed=<n>` -> a render starts (the caller
 * counts them); `[mqo] wrote <path> (<bytes> bytes)` -> mqo built a file.
 */
export function parseVerifyLine(line: string): VerifyProgress | null {
  const q = /\[mqo\] quantized (\d+)\/(\d+) layers/.exec(line)
  if (q) return { stage: 'reference', done: Number(q[1]), total: Number(q[2]) }
  const v = /\[mqo\] verify (\S+) seed=(\d+)/.exec(line)
  if (v) return { stage: 'render', tag: v[1], seed: Number(v[2]) }
  const w = /^\[mqo\] wrote (.+) \(\d+ bytes\)\s*$/.exec(line.trim())
  if (w) return { stage: 'wrote', path: w[1] }
  return null
}

// ---------------------------------------------------------------------------------------------------------------
// verify.json -> result

const IMAGE_PATH = /^verify\/([A-Za-z0-9._-]{1,120}\.png)$/

/** The file name inside the run's verify/ folder, or null for anything else (so a crafted path never leaves the folder). */
export function imageFileName(p: unknown): string | null {
  if (typeof p !== 'string') return null
  const m = IMAGE_PATH.exec(p)
  return m && !m[1].startsWith('.') ? m[1] : null
}

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
const obj = (v: unknown): Record<string, unknown> | null => (v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null)

/** Every image file name a mapped result names (for copying). */
export function resultImages(r: QuantVerifyResult): string[] {
  const out = new Set<string>()
  for (const s of r.samples) {
    out.add(s.original)
    out.add(s.target)
    if (s.reference) out.add(s.reference)
  }
  return [...out]
}

export interface VerifyMapLabels {
  original: string
  target: string
}

/** Maps mqo's verify.json to the app's result. Throws a plain Error when the file is not a verify result. */
export function mapVerifyJson(text: string, labels: VerifyMapLabels): QuantVerifyResult {
  let raw: unknown
  try {
    raw = JSON.parse(text.charCodeAt(0) === 0xfeff ? text.slice(1) : text)
  } catch {
    throw new Error('verify.json is not valid JSON.')
  }
  const v = obj(raw)
  if (!v || v.kind !== 'verify' || !Array.isArray(v.samples)) throw new Error('verify.json is not a verification result.')
  const speed = obj(v.speed) ?? {}
  const peak = obj(speed.peak_vram_bytes) ?? {}
  const sampling = obj(speed.sampling_vram) ?? {}
  const side = (s: unknown): { diffusion: number | null; offloaded: number | null } => {
    const o = obj(s)
    return { diffusion: o ? num(o.diffusion_bytes) : null, offloaded: o ? num(o.offloaded_bytes) : null }
  }
  const mean = obj(v.mean) ?? {}
  const refs = Array.isArray(v.references) ? v.references : []
  const ref = obj(refs[0])
  const refSamples = ref && Array.isArray(ref.samples) ? ref.samples : []

  const samples: QuantVerifySample[] = []
  v.samples.forEach((raw, i) => {
    const s = obj(raw)
    if (!s) throw new Error('verify.json has a sample that cannot be read.')
    const original = imageFileName(s.baseline)
    const target = imageFileName(s.mixed)
    if (!original || !target) throw new Error('verify.json names an image outside the verify folder.')
    const rs = obj(refSamples[i])
    let reference: string | null = null
    if (rs) {
      reference = imageFileName(rs.image)
      if (!reference) throw new Error('verify.json names an image outside the verify folder.')
    }
    samples.push({
      seed: num(s.seed) ?? 0,
      prompt: typeof s.prompt === 'string' ? s.prompt : '',
      original,
      target,
      reference,
      ssim: num(s.ssim),
      lpips: num(s.lpips),
      referenceSsim: rs ? num(rs.ssim) : null,
      referenceLpips: rs ? num(rs.lpips) : null
    })
  })

  const o = side(sampling.bf16)
  const t = side(sampling.mixed)
  const original: QuantVerifyModelStats = {
    label: labels.original,
    bytes: num(v.original_bytes),
    stepMs: num(speed.baseline_step_ms),
    peakVramBytes: num(peak.bf16),
    samplingVramBytes: o.diffusion,
    offloadedBytes: o.offloaded,
    meanSsim: null,
    meanLpips: null
  }
  const target: QuantVerifyModelStats = {
    label: labels.target,
    bytes: num(v.model_bytes),
    stepMs: num(speed.mixed_step_ms),
    peakVramBytes: num(peak.mixed),
    samplingVramBytes: t.diffusion,
    offloadedBytes: t.offloaded,
    meanSsim: num(mean.ssim),
    meanLpips: num(mean.lpips)
  }
  let reference: QuantVerifyModelStats | null = null
  if (ref) {
    const r = side(ref.sampling_vram)
    const rm = obj(ref.mean) ?? {}
    reference = {
      label: `All ${typeof ref.format === 'string' ? ref.format : VERIFY_REFERENCE_FORMAT}`,
      bytes: num(ref.model_bytes),
      stepMs: num(ref.step_ms),
      peakVramBytes: num(ref.peak_vram_bytes),
      samplingVramBytes: r.diffusion,
      offloadedBytes: r.offloaded,
      meanSsim: num(rm.ssim),
      meanLpips: num(rm.lpips)
    }
  }
  const notes = Array.isArray(v.notes) ? v.notes.filter((n): n is string => typeof n === 'string') : []
  return { original, reference, target, samples, notes }
}

/** The message when the pre-check finds that the target does not match its recipe file or the original (nothing was built). */
export const MISMATCH_MESSAGE = 'This file does not match the recipe file next to it (or the original model changed since), so it cannot be verified as it is.'

/** The message when mqo built the target again (it would have replaced the link, never the file the link points to). */
export const REBUILT_MESSAGE = 'The target was built again instead of reused; its recipe no longer matches the file.'
