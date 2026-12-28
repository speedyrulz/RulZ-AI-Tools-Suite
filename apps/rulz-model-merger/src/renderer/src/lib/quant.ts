// Pure helpers for the Quantize page (no React, no IPC).
import type { QuantFormat, QuantJob, QuantJobStatus, QuantMixRef, QuantProbe, QuantSourceInfo, QuickQuantFormat, QuickQuantRecipe } from '@shared/quant'
import { QUICK_QUANT_FORMATS } from '@shared/quant'
import type { MergeJob } from '@shared/merge'
import { splitName, validOutputName } from './merge'

export const QUANT_NAME_MAX = 80

export const QUICK_FORMAT_LABEL: Record<QuickQuantFormat, string> = { int8_convrot: 'int8', w6a8: 'w6a8', nvfp4: 'nvfp4' }

export const QUICK_FORMAT_TEXT: Record<QuickQuantFormat, string> = {
  int8_convrot: 'Near-lossless, about half the size of bf16, runs on any recent NVIDIA card.',
  w6a8: 'Close to int8 in quality, about 39% of bf16, a little slower than int8 (about 9% on an RTX PRO 6000). RTX 20-series and newer.',
  nvfp4: 'Smallest, about a quarter of bf16, runs fast only on RTX 50-series (Blackwell). More quality loss.'
}

const SUFFIX: Record<QuickQuantFormat, string> = { int8_convrot: '_int8', w6a8: '_w6a8', nvfp4: '_nvfp4' }

/** Allowed characters of an output name, at most QUANT_NAME_MAX long (the merge rule plus a length cap). */
export function validQuantName(name: string): boolean {
  return validOutputName(name) && name.trim().length <= QUANT_NAME_MAX
}

/** File name of a source without folder and extension. */
export function sourceStem(source: string): string {
  return splitName(source).file.replace(/\.(safetensors|ckpt|pt|pth|bin|gguf)$/i, '')
}

/** Which quick formats leave some quantizable layers as stored, or '' when every format takes them all. */
export function unfitText(unfit: QuantSourceInfo['unfitLayers']): string {
  const parts = QUICK_QUANT_FORMATS.filter((f) => unfit?.[f]).map((f) => `${unfit![f]!.toLocaleString('en-US')} as ${QUICK_FORMAT_LABEL[f]}`)
  return parts.length ? `Quantizable layers that stay as stored because their shape does not fit: ${parts.join(', ')}.` : ''
}

/** "<source stem>_int8", "_w6a8" or "_nvfp4", cleaned to the allowed characters. */
export function defaultOutputName(source: string, format: QuickQuantFormat): string {
  return nameWithSuffix(source, SUFFIX[format])
}

/** "<source stem><suffix>" cleaned to the allowed characters and at most QUANT_NAME_MAX long. */
export function nameWithSuffix(source: string, suffix: string): string {
  const stem = sourceStem(source)
    .replace(/[^A-Za-z0-9._ -]+/g, '_')
    .replace(/^[.\s_]+/, '')
    .slice(0, Math.max(1, QUANT_NAME_MAX - suffix.length))
    .trim()
  return `${stem || 'model'}${suffix}`
}

/** Bytes as "x.y GiB" or "n MiB". */
export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return 'unknown'
  const mib = bytes / 1024 ** 2
  return mib >= 1024 ? `${(mib / 1024).toFixed(1)} GiB` : `${Math.max(0, Math.round(mib))} MiB`
}

/** Parameter count as "12.3 B" / "456 M". */
export function formatParams(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return 'unknown'
  return n >= 1e9 ? `${(n / 1e9).toFixed(1)} B` : `${Math.round(n / 1e6).toLocaleString('en-US')} M`
}

/** Saving of `after` against `before` as a whole percent (0 when it cannot be computed). */
export function savingPercent(before: number | null | undefined, after: number | null | undefined): number {
  if (!before || before <= 0 || after === null || after === undefined) return 0
  return Math.max(0, Math.round((1 - after / before) * 100))
}

/** "6.3 GiB (saves 48%)". */
export function estimateText(before: number | null | undefined, after: number): string {
  const pct = savingPercent(before, after)
  return pct > 0 ? `${formatBytes(after)} (saves ${pct}%)` : formatBytes(after)
}

export const QUANT_JOB_STATUS: Record<QuantJobStatus, { label: string; tone: 'ok' | 'warn' | 'danger' | 'idle'; busy: boolean }> = {
  running: { label: 'Running', tone: 'warn', busy: true },
  done: { label: 'Done', tone: 'ok', busy: false },
  error: { label: 'Failed', tone: 'danger', busy: false },
  cancelled: { label: 'Cancelled', tone: 'idle', busy: false }
}

export function quantJobIsActive(status: QuantJobStatus): boolean {
  return status === 'running'
}

/** What a running job is doing, in words. */
export function stageText(job: Pick<QuantJob, 'stage' | 'progress'>): string {
  switch (job.stage) {
    case 'install':
      return 'Installing engine'
    case 'hash':
      return 'Hashing the source'
    case 'build':
      return job.progress && job.progress.total > 0
        ? `Quantizing ${job.progress.done.toLocaleString('en-US')} of ${job.progress.total.toLocaleString('en-US')} layers`
        : 'Quantizing'
    case 'move':
      return 'Moving into the models folder'
    default:
      return 'Working'
  }
}

/** 0..1 of the build stage; null when no layer count is known (or another stage runs). */
export function quantFraction(job: Pick<QuantJob, 'stage' | 'progress'>): number | null {
  const p = job.progress
  if (job.stage !== 'build' || !p || p.total <= 0) return null
  return Math.min(1, Math.max(0, p.done / p.total))
}

/** Keeps the newest state of each job, newest first. A finished job is never replaced by a running one. */
export function upsertQuantJob(jobs: QuantJob[], job: QuantJob): QuantJob[] {
  const i = jobs.findIndex((j) => j.id === job.id)
  let next: QuantJob[]
  if (i < 0) next = [job, ...jobs]
  else {
    const old = jobs[i]
    if (old.status !== 'running' && job.status === 'running') return jobs
    next = jobs.slice()
    next[i] = job
  }
  return next.sort((a, b) => b.createdAt - a.createdAt)
}

export const LOG_MAX_CHARS = 400_000

/** Adds a chunk to a log, dropping the oldest text past LOG_MAX_CHARS (cut at a line start). */
export function appendLog(text: string, chunk: string): string {
  const all = text + chunk
  if (all.length <= LOG_MAX_CHARS) return all
  const cut = all.slice(all.length - LOG_MAX_CHARS)
  const nl = cut.indexOf('\n')
  return nl >= 0 ? cut.slice(nl + 1) : cut
}

/** A fetched log snapshot plus the events that arrived while it was being fetched (they may already be inside it). */
export function mergeSnapshot(snapshot: string, live: string): string {
  if (live === '' || snapshot.endsWith(live)) return snapshot
  // The first live lines may already be at the end of the snapshot (read before they were sent): skip the longest
  // whole-line overlap between the snapshot's end and the start of the live text.
  for (let k = Math.min(snapshot.length, live.length); k > 0; k--) {
    if (live[k - 1] !== '\n') continue
    const at = snapshot.length - k
    if (at > 0 && snapshot[at - 1] !== '\n') continue // the match must start at a line start in the snapshot too
    if (snapshot.endsWith(live.slice(0, k))) return appendLog(snapshot, live.slice(k))
  }
  return appendLog(snapshot, live)
}

export interface QuantBlockState {
  probe: QuantProbe | null
  probing: boolean
  probeError: string | null
  source: string | null
  info: QuantSourceInfo | null
  inspecting: boolean
  inspectError: string | null
  outputName: string
  jobs: Array<Pick<QuantJob, 'status'>>
  starting: boolean
  /** A measurement is running (the page adds it; the store does not know the measure store). */
  measureBusy?: boolean
  /** A verification is running. */
  verifyBusy?: boolean
  lpipsBusy?: boolean
}

/** Why Quantize cannot start now (one plain sentence), or null. */
export function quantBlockReason(s: QuantBlockState): string | null {
  if (s.lpipsBusy) return 'lpips is being installed.'
  if (s.jobs.some((j) => quantJobIsActive(j.status))) return 'A quantize run is going.'
  if (s.measureBusy) return 'A measure run is going.'
  if (s.verifyBusy) return 'A verify run is going.'
  if (s.starting) return 'Starting.'
  const engine = engineBlockReason(s)
  if (engine) return engine
  return sourceBlockReason(s) ?? nameBlockReason(s.outputName)
}

/** Why the engine cannot be used now, or null. */
export function engineBlockReason(s: Pick<QuantBlockState, 'probe' | 'probing' | 'probeError'>): string | null {
  if (s.probing) return 'The engine is being checked.'
  if (s.probeError) return `The engine could not be checked: ${s.probeError}`
  if (!s.probe) return 'The engine has not been checked yet.'
  if (!s.probe.ok) return s.probe.problems[0] ?? 'The engine is not ready.'
  return null
}

/** Why the chosen source cannot be used now, or null. */
export function sourceBlockReason(s: Pick<QuantBlockState, 'source' | 'info' | 'inspecting' | 'inspectError'>): string | null {
  if (!s.source) return 'Pick a source file.'
  if (s.inspecting) return 'The source is being read.'
  if (s.inspectError) return `The source could not be read: ${s.inspectError}`
  if (!s.info) return 'The source has not been read yet.'
  if (s.info.problems.length > 0) return 'Fix the problems with the source first.'
  return null
}

function nameBlockReason(name: string): string | null {
  return validQuantName(name) ? null : `Give the output a valid name (letters, digits, spaces and - _ . only, at most ${QUANT_NAME_MAX} characters).`
}

export function buildQuantRecipe(source: string, format: QuickQuantFormat, outputName: string): QuickQuantRecipe {
  return { source, format, outputName: outputName.trim() }
}

/** One line about a quantize recipe. */
export function quantRecipeSummary(r: QuickQuantRecipe | null | undefined, mix?: QuantMixRef | null): string {
  if (!r || typeof r.source !== 'string') return ''
  const fmt = quantFormatLabel(r.format, mix)
  return `${sourceStem(r.source)} to ${fmt}, saved as ${r.outputName}`
}

/** "int8" / "w6a8" / "nvfp4", or "mix: <name>" for a mix build ("mix" alone when the name is unknown). */
export function quantFormatLabel(format: QuickQuantFormat | 'mix' | string, mix?: QuantMixRef | null): string {
  if (format === 'mix') return mix?.mixName ? `mix: ${mix.mixName}` : 'mix'
  return QUICK_FORMAT_LABEL[format as QuickQuantFormat] ?? String(format)
}

/** "int8 1440, bf16 12" for a build summary (zero counts left out). */
export function layerCountsText(layers: Partial<Record<QuantFormat, number>>): string {
  const label = (f: string): string => (f === 'int8_convrot' ? 'int8' : f)
  return (Object.entries(layers) as Array<[string, number | undefined]>)
    .filter(([, n]) => typeof n === 'number' && n > 0)
    .map(([f, n]) => `${label(f)} ${(n as number).toLocaleString('en-US')}`)
    .join(', ')
}

/** Part of a WSL path after ".../diffusion_models/" (forward slashes); null when the path is not inside that folder. */
export function diffusionRelName(path: string | null | undefined): string | null {
  if (!path) return null
  const p = path.replace(/\\/g, '/')
  const marker = '/diffusion_models/'
  const i = p.lastIndexOf(marker)
  if (i < 0) return null
  const rel = p.slice(i + marker.length)
  return rel === '' ? null : rel
}

export type QuantizeThisState = { show: false } | { show: true; disabled: boolean; reason: string | null; name: string | null }

/**
 * The "Quantize this" button of a finished merge. Shown for a done diffusion-model merge. Disabled until the file is
 * inside the models folder. Hidden when the merge check currently on screen shows that source A (the format the merge
 * saves in) is quantized. The job itself does not record whether A was quantized, so otherwise the button stays and the
 * Quantize page's source check blocks a file that is already quantized.
 */
export function quantizeThisState(job: MergeJob, checkA: { name: string; quantized: boolean } | null): QuantizeThisState {
  if (job.status !== 'done' || job.recipe.kind !== 'diffusion' || !job.output) return { show: false }
  if (checkA && checkA.quantized && checkA.name === job.recipe.a) return { show: false }
  const name = diffusionRelName(job.output.movedTo)
  if (!name) return { show: true, disabled: true, reason: 'Move it into models first.', name: null }
  return { show: true, disabled: false, reason: null, name }
}

/** Why "Add to queue" is off on the Quantize page: the form's reasons only (running or starting work does not matter). */
export function quantQueueReason(s: QuantBlockState): string | null {
  return quantBlockReason({ ...s, jobs: [], starting: false, measureBusy: false, verifyBusy: false, lpipsBusy: false })
}
