// Pure logic of the verify run (Q4): request checks, the sidecar of a quantized file, job.json for `mqo verify`, the
// scripts that link the target into the run folder, progress lines, and the mapping of verify.json to the app's
// QuantVerifyResult. No I/O.
import { MEASURE_MAX_PROMPTS, VERIFY_MAX_SEEDS, type QuantRecord, type QuantVerifyModelStats, type QuantVerifyRequest, type QuantVerifyResult, type QuantVerifySample } from '@shared/quant'
import type { OwnServerSettings } from '@shared/types'
import { bashPath } from '../server/scripts'
import { namePartProblem } from '../win/paths'
import { shellQuote } from '../server/wsl'
import { baseName, effectiveMaxRamGb, type MeasureJobParts } from './measure'
import { isRunDir, pythonExpr, START_TIME_OF } from './scripts'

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
  return { record: r as QuantRecord, source: source.trim(), sourceSha256: sha.toLowerCase(), outputName: mq.output_name, label }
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
// scripts

/** Lists `<models>/diffusion_models/**.safetensors` that have a sidecar: `RULZ_SIDECAR|<relative path>`. */
export function buildListSidecarsScript(modelsAbs: string): string {
  const dir = `${modelsAbs.replace(/\/+$/, '')}/diffusion_models`
  return [
    `cd ${shellQuote(dir)} 2>/dev/null || exit 0`,
    'find -L . -type f -name "*.safetensors" -print0 2>/dev/null | while IFS= read -r -d "" f; do',
    '  case "$f" in *[[:cntrl:]]*) continue;; esac',
    '  if [ -f "$f.recipe.json" ]; then echo "RULZ_SIDECAR|${f#./}"; fi',
    'done',
    'true',
    ''
  ].join('\n')
}

export function parseSidecarList(stdout: string): string[] {
  const out = new Set<string>()
  for (const raw of stdout.split('\n')) {
    const line = raw.replace(/\r$/, '')
    if (!line.startsWith('RULZ_SIDECAR|')) continue
    const name = line.slice('RULZ_SIDECAR|'.length)
    if (!name || !name.endsWith('.safetensors') || name.split('/').some((p) => p === '' || p === '.' || p === '..')) continue
    out.add(name)
  }
  return [...out].sort((a, b) => a.localeCompare(b, 'en', { sensitivity: 'base', numeric: true }) || (a < b ? -1 : a > b ? 1 : 0))
}

/**
 * Links the target into the run folder under the recipe's output name (`ln -s -- <absolute target> <name>`). The
 * name is a plain file name (checked by the caller and again here), so the link cannot land outside the run folder.
 */
export function buildLinkScript(runDir: string, linkName: string, target: string): string {
  if (!isRunDir(runDir)) throw new Error('Not a run folder of this app.')
  if (!safeLinkName(linkName)) throw new Error('Invalid output name.')
  if (!target.startsWith('/') || target.includes('\0')) throw new Error('Invalid target path.')
  return [
    `cd -- ${shellQuote(runDir)} || { echo "RULZ_ERR=The run folder was not found."; exit 3; }`,
    `if [ -e ${shellQuote(linkName)} ] || [ -L ${shellQuote(linkName)} ]; then echo "RULZ_ERR=The run folder already has a file named that."; exit 3; fi`,
    `[ -f ${shellQuote(target)} ] || { echo "RULZ_ERR=The quantized file was not found."; exit 3; }`,
    `ln -s -- ${shellQuote(target)} ${shellQuote(linkName)} || { echo "RULZ_ERR=The link to the quantized file could not be made."; exit 3; }`,
    'echo RULZ_LINKED=1',
    'true',
    ''
  ].join('\n')
}

/**
 * Asks mqo itself (its `_up_to_date`, the check `mqo verify` makes) whether the linked target counts as built from
 * recipe.json and the original with checksum `modelSha`, so a mismatch is found before mqo builds anything. Imports
 * torch on the CPU only; starts no GPU work. Prints `RULZ_UPTODATE=1|0`, or `RULZ_UPTODATE=?` when it could not tell.
 */
export function buildUpToDateScript(s: OwnServerSettings, o: { runDir: string; installDir: string; linkName: string; modelSha: string }): string {
  if (!isRunDir(o.runDir)) throw new Error('Not a run folder of this app.')
  if (!safeLinkName(o.linkName) || !/^[0-9a-f]{64}$/.test(o.modelSha)) throw new Error('Invalid check arguments.')
  const py = [
    'import os',
    'from pathlib import Path',
    'try:',
    '    from mqo import build, pipeline',
    "    recipe = build.load_recipe('recipe.json')",
    "    ok = pipeline._up_to_date(Path(os.environ['RULZ_LINK']), recipe, os.environ['RULZ_SHA'])",
    "    print('RULZ_UPTODATE=' + ('1' if ok else '0'))",
    'except Exception as e:',
    "    print('RULZ_UPTODATE=?')",
    "    print('RULZ_UPTODATE_WHY=' + type(e).__name__ + ': ' + (str(e).splitlines() or [''])[0])"
  ].join('\n')
  return [
    `RULZ_COMFY="$(cd ${bashPath(s.comfyDir)} 2>/dev/null && pwd -P)" || { echo "RULZ_ERR=The ComfyUI folder was not found."; exit 3; }`,
    `cd -- ${shellQuote(o.runDir)} || { echo "RULZ_ERR=The run folder was not found."; exit 3; }`,
    'export CUDA_VISIBLE_DEVICES=',
    'export PYTHONUNBUFFERED=1',
    `export PYTHONPATH=${shellQuote(o.installDir)}`,
    'export MQO_COMFY_ROOT="$RULZ_COMFY"',
    `export RULZ_LINK=${shellQuote(`${o.runDir.replace(/\/+$/, '')}/${o.linkName}`)}`,
    `export RULZ_SHA=${shellQuote(o.modelSha)}`,
    `${pythonExpr(s)} - <<'RULZ_PY' 2>&1 | grep '^RULZ_UPTODATE' || echo "RULZ_UPTODATE=?"`,
    py,
    'RULZ_PY',
    'true',
    ''
  ].join('\n')
}

export function parseUpToDate(stdout: string): boolean | null {
  const m = /^RULZ_UPTODATE=([01?])/m.exec(stdout)
  if (!m || m[1] === '?') return null
  return m[1] === '1'
}

/** `RULZ_REFSIZE=<bytes>` of a regular file in the run folder (a link counts as none); 0 when it is not there. */
export function buildRefSizeScript(runDir: string, refName: string): string {
  if (!isRunDir(runDir)) throw new Error('Not a run folder of this app.')
  if (!safeOutputName(refName)) throw new Error('Invalid file name.')
  const f = `${runDir.replace(/\/+$/, '')}/${refName}`
  return [`F=${shellQuote(f)}`, 'if [ -f "$F" ] && [ ! -L "$F" ]; then echo "RULZ_REFSIZE=$(stat -c %s -- "$F" 2>/dev/null)"; else echo "RULZ_REFSIZE=0"; fi', 'true', ''].join('\n')
}

export function parseRefSize(stdout: string): number | null {
  const m = /RULZ_REFSIZE=(\d+)/.exec(stdout)
  return m ? Number(m[1]) : null
}

/**
 * Deletes the all-int8 reference file of a verification (`<refName>` and `<refName>.partial`, plain files only) and
 * removes the target's link (a link only: `[ -L ]`, then `rm --` of the link itself, never what it points to). Refuses
 * when the run folder's physical path (every link resolved) is not exactly the recorded one. The caller has checked
 * runDir with isRunDir.
 */
export function buildDeleteVerifyFilesScript(runDir: string, refName: string, linkName: string | null): string {
  if (!isRunDir(runDir)) throw new Error('Not a run folder of this app.')
  if (!safeOutputName(refName)) throw new Error('Invalid file name.')
  if (linkName !== null && !safeLinkName(linkName)) throw new Error('Invalid output name.')
  const run = runDir.replace(/\/+$/, '')
  const lines = [
    `RUN=${shellQuote(run)}`,
    'REAL="$(cd -P -- "$RUN" 2>/dev/null && pwd -P)" || REAL=""',
    'if [ "$REAL" != "$RUN" ]; then echo "RULZ_ERR=The run folder has moved or is reached through a link, so nothing was deleted."; exit 3; fi',
    `R=${shellQuote(`${run}/${refName}`)}`,
    'if [ -L "$R" ]; then echo "RULZ_ERR=The reference file is a link and was left alone."; exit 3; fi',
    'if [ -f "$R" ]; then rm -f -- "$R" || { echo "RULZ_ERR=The reference file could not be deleted."; exit 4; }; fi',
    'if [ -f "$R.partial" ] && [ ! -L "$R.partial" ]; then rm -f -- "$R.partial"; fi'
  ]
  if (linkName !== null) {
    lines.push(`L=${shellQuote(`${run}/${linkName}`)}`, 'if [ -L "$L" ]; then rm -- "$L" || { echo "RULZ_ERR=The link could not be removed."; exit 4; }; fi')
  }
  lines.push('echo RULZ_DELETED=1', 'true', '')
  return lines.join('\n')
}

/** Removes the unfinished `<name>.partial` files mqo leaves in the run folder after a stop (plain files only). */
export function buildVerifyCleanupScript(runDir: string, names: string[]): string {
  if (!isRunDir(runDir)) throw new Error('Not a run folder of this app.')
  if (names.some((n) => !safeOutputName(n))) throw new Error('Invalid file name.')
  return [
    `cd -- ${shellQuote(runDir)} 2>/dev/null || exit 0`,
    ...names.map((n) => `if [ -f ${shellQuote(`${n}.partial`)} ] && [ ! -L ${shellQuote(`${n}.partial`)} ]; then rm -f -- ${shellQuote(`${n}.partial`)}; fi`),
    'true',
    ''
  ].join('\n')
}

/** `<python> -m pip install lpips` in the ComfyUI folder, with identity lines so it can be stopped. Nothing else is installed. */
export function buildLpipsInstallScript(s: OwnServerSettings): string {
  return [
    `RULZ_COMFY="$(cd ${bashPath(s.comfyDir)} 2>/dev/null && pwd -P)" || { echo "RULZ_ERR=The ComfyUI folder was not found."; exit 3; }`,
    'cd -- "$RULZ_COMFY" || exit 3',
    `RULZ_START="${START_TIME_OF('$$')}"`,
    'echo "RULZ_PID=$$"',
    'echo "RULZ_START=$RULZ_START"',
    'export PYTHONUNBUFFERED=1',
    `exec ${pythonExpr(s)} -m pip install lpips`,
    ''
  ].join('\n')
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
