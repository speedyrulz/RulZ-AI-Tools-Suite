// Pure logic of the Quantize feature: the mqo recipe, size estimates, the source check, mqo output parsing, exit-code
// messages and the probe parser. No I/O.
import type { QuantFormat, QuantInspect, QuantLayer, QuantProbe, QuantSourceInfo, QuickQuantFormat } from '@shared/quant'
import { QUICK_QUANT_FORMATS } from '@shared/quant'
import { loadableFormats } from '@shared/quantOptimizer'
import { sanitizeOutputName } from '../merge/graph'

export const ALREADY_QUANTIZED_PROBLEM = 'This file is already quantized. Quantize its bf16 or fp16 original instead.'

/** The output stem: ".safetensors" removed, then the same rule as merges. */
export function outputStem(outputName: string): string {
  return sanitizeOutputName((outputName ?? '').trim().replace(/\.safetensors$/i, ''))
}

export function isQuickFormat(f: unknown): f is QuickQuantFormat {
  return typeof f === 'string' && (QUICK_QUANT_FORMATS as string[]).includes(f)
}

/** Layers with at least one quantized format allowed (mqo's `quantizable`). */
export function quantizableLayers(insp: QuantInspect): QuantLayer[] {
  return insp.layers.filter((l) => l.allowed.length > 1)
}

export function keptLayers(insp: QuantInspect): Array<{ name: string; reason: string }> {
  return insp.layers.filter((l) => l.allowed.length <= 1).map((l) => ({ name: l.name, reason: l.protected || 'no format fits' }))
}

/** non_quantizable_bytes + each quantizable layer in `fmt` when allowed, else its bf16 bytes. */
export function estimateBytes(insp: QuantInspect, fmt: QuickQuantFormat): number {
  let total = insp.non_quantizable_bytes
  for (const l of quantizableLayers(insp)) {
    total += l.allowed.includes(fmt) ? (l.bytes[fmt] ?? l.bytes.bf16 ?? 0) : (l.bytes.bf16 ?? 0)
  }
  return total
}

/** mqo's own reference recipe (schema mqo/1): every layer that allows `fmt`, the rest as stored. */
export function buildMqoRecipe(insp: QuantInspect, sourceName: string, sourceSha256: string, fmt: QuickQuantFormat, stem: string): Record<string, unknown> {
  const layers: Record<string, QuantFormat> = {}
  for (const l of quantizableLayers(insp)) if (l.allowed.includes(fmt)) layers[l.name] = fmt
  return {
    schema: 'mqo/1',
    kind: 'recipe',
    model: { name: sourceName.split('/').pop() ?? sourceName, sha256: sourceSha256 },
    mode: 'reference',
    default_format: 'bf16',
    layers,
    output_name: `${stem}.safetensors`
  }
}

function gib(n: number): string {
  return `${(n / 1024 ** 3).toFixed(1)} GB`
}

/** The source check shown before a build. `inspect` null = mqo failed (`inspectError` says why). */
export function analyzeSource(name: string, sizeBytes: number | null, insp: QuantInspect | null, inspectError: string | null, freeBytes: number | null): QuantSourceInfo {
  const problems: string[] = []
  const warnings: string[] = []
  if (!insp) {
    problems.push(inspectError || 'The file could not be read.')
    return { name, sizeBytes, inspect: null, quantizableLayers: 0, keptLayers: [], estimates: null, problems, warnings }
  }
  const quantizable = quantizableLayers(insp).length
  const estimates = { int8_convrot: estimateBytes(insp, 'int8_convrot'), nvfp4: estimateBytes(insp, 'nvfp4') } as Record<QuickQuantFormat, number>
  if (insp.already_quantized) problems.push(ALREADY_QUANTIZED_PROBLEM)
  else if (quantizable === 0) problems.push('This file has no layers that can be quantized.')
  if (/fp8|float8/i.test(insp.orig_dtype)) {
    warnings.push(`The file is stored as ${insp.orig_dtype}. Quantizing a model that was already reduced to 8 bits loses more quality than quantizing its bf16 or fp16 original.`)
  }
  if (freeBytes !== null) {
    const need = Math.max(estimates.int8_convrot, estimates.nvfp4)
    if (freeBytes < need) warnings.push(`The models folder has ${gib(freeBytes)} free; the result needs about ${gib(need)}.`)
  }
  for (const n of insp.notes ?? []) if (n && !warnings.includes(n)) warnings.push(n)
  return { name, sizeBytes, inspect: insp, quantizableLayers: quantizable, keptLayers: keptLayers(insp), estimates, problems, warnings }
}

/** The JSON object an mqo command printed on stdout: from the first line that starts with "{" to the end. */
export function parseJsonOutput(stdout: string): unknown {
  const lines = stdout.split(/\r?\n/)
  const at = lines.findIndex((l) => l.startsWith('{'))
  if (at < 0) throw new Error('mqo printed no JSON.')
  return JSON.parse(lines.slice(at).join('\n'))
}

/** `mqo inspect --json` result without `metadata`, shape-checked. */
export function parseInspect(stdout: string): QuantInspect {
  const raw = parseJsonOutput(stdout) as Record<string, unknown> | null
  if (!raw || typeof raw !== 'object' || !Array.isArray(raw.layers)) throw new Error('mqo inspect returned an unexpected result.')
  const num = (k: string): number => (typeof raw[k] === 'number' && Number.isFinite(raw[k]) ? (raw[k] as number) : 0)
  const layers: QuantLayer[] = (raw.layers as Array<Record<string, unknown>>).map((l) => ({
    name: String(l.name),
    block: String(l.block ?? ''),
    kind: String(l.kind ?? ''),
    shape: (Array.isArray(l.shape) ? [Number(l.shape[0]), Number(l.shape[1])] : [0, 0]) as [number, number],
    params: Number(l.params ?? 0),
    allowed: loadableFormats(String(l.name), (Array.isArray(l.allowed) ? l.allowed : ['bf16']) as QuantFormat[]),
    bytes: (l.bytes && typeof l.bytes === 'object' ? l.bytes : {}) as Partial<Record<QuantFormat, number>>,
    dtype: String(l.dtype ?? ''),
    protected: typeof l.protected === 'string' ? l.protected : null
  }))
  return {
    layers,
    total_params: num('total_params'),
    total_bytes: num('total_bytes'),
    tensor_count: num('tensor_count'),
    orig_dtype: typeof raw.orig_dtype === 'string' ? raw.orig_dtype : '',
    arch: typeof raw.arch === 'string' ? raw.arch : '',
    non_quantizable_bytes: num('non_quantizable_bytes'),
    already_quantized: raw.already_quantized === true,
    notes: Array.isArray(raw.notes) ? raw.notes.map(String) : []
  }
}

export interface BuildSummary {
  out: string
  bytes: number | null
  layers: Partial<Record<QuantFormat, number>>
}

export function parseBuildSummary(stdout: string): BuildSummary | null {
  try {
    const raw = parseJsonOutput(stdout) as Record<string, unknown>
    const layers: Partial<Record<QuantFormat, number>> = {}
    if (raw.layers && typeof raw.layers === 'object') {
      for (const [k, v] of Object.entries(raw.layers as Record<string, unknown>)) if (typeof v === 'number') layers[k as QuantFormat] = v
    }
    return { out: typeof raw.out === 'string' ? raw.out : '', bytes: typeof raw.bytes === 'number' ? raw.bytes : null, layers }
  } catch {
    return null
  }
}

/** `[mqo] quantized 20/312 layers` -> {done, total}. */
export function parseProgressLine(line: string): { done: number; total: number } | null {
  const m = /\[mqo\] quantized (\d+)\/(\d+) layers/.exec(line)
  return m ? { done: Number(m[1]), total: Number(m[2]) } : null
}

/** The `<msg>` of the last `mqo: error: <msg>` line, or null. */
export function mqoErrorMessage(stderr: string): string | null {
  const found = stderr
    .split(/\r?\n/)
    .map((l) => /^mqo: error: (.*)$/.exec(l.trim()))
    .filter((m): m is RegExpExecArray => !!m)
    .pop()
  return found ? found[1].trim() : null
}

function lastLines(text: string, n: number): string[] {
  return text
    .split(/\r?\n/)
    .map((l) => l.trimEnd())
    .filter((l) => l.trim() !== '')
    .slice(-n)
}

/** What a failed mqo exit means, as a plain sentence. `log` = the run's stdout+stderr lines. */
export function exitMessage(code: number | null, log: string): string {
  const mqo = mqoErrorMessage(log)
  if (code === 2) return mqo ? `mqo: ${mqo}` : 'mqo stopped with a checked error.'
  if (code === 86) {
    const last = lastLines(log, 1)[0]
    return `The memory guard stopped the run before the machine ran out of memory.${last ? ` ${last}` : ''}`
  }
  if (code === 130) return 'The run was interrupted.'
  const tail = lastLines(log, 40).join('\n')
  const head = code === null ? 'mqo did not finish' : `mqo crashed (exit code ${code})`
  return tail ? `${head}. Last log lines:\n${tail}` : `${head}.`
}

/** The message of a failed `mqo inspect` (or other quick call). */
export function quickFailure(code: number | null, stderr: string, stdout = ''): string {
  const mqo = mqoErrorMessage(stderr)
  if (mqo) return mqo
  if (code === null) return stderr.trim() || 'The engine did not answer in time.'
  const err = /RULZ_ERR=([^\r\n]*)/.exec(stdout)
  if (err) return err[1]
  const tail = lastLines(stderr, 6).join('\n')
  return tail ? `mqo stopped (exit code ${code}): ${tail}` : `mqo stopped (exit code ${code}).`
}

/** Splits a text stream into lines (handles \r\n and a lone \r from progress bars); keeps the unfinished tail. */
export class LineSplitter {
  private rest = ''
  push(chunk: string): string[] {
    const text = this.rest + chunk
    const parts = text.split(/\r\n|\n|\r/)
    this.rest = parts.pop() ?? ''
    return parts
  }
  flush(): string[] {
    const r = this.rest
    this.rest = ''
    return r === '' ? [] : [r]
  }
}

export interface ProbeFacts {
  /** The bundled engine's manifest was read. */
  engineVersion: string | null
  engineCommit: string | null
  installed: boolean
  installError: string | null
  /** The ComfyUI folder holds a "comfy" folder (checked by the app); absent: read from a RULZ_COMFYDIR line. */
  comfyDir?: boolean
  /** The NVIDIA cards nvidia-smi lists, by name; null when they could not be listed; absent: a RULZ_NVIDIA line. */
  gpus?: string[] | null
  freeDiskBytes?: number | null
  freeRamBytes?: number | null
  /** The lpips version in the app's own folder (what Verify uses); absent: a RULZ_LPIPS line. */
  lpips?: string | null
}

/** What the probe says about memory on Windows, where WSL's kernel cap (systemd-run) no longer exists. */
export const MEMORY_GUARD_NOTE =
  "Runs are protected by the engine's memory guard: it stops a run before this PC runs out of memory. It checks four times a second, so it is a safety net, not a hard limit; close other large programs before a big run."

/** Turns the probe's RULZ_ lines and the app's own facts into a QuantProbe. */
export function parseProbe(stdout: string, facts: ProbeFacts): QuantProbe {
  const val = (key: string): string | null => {
    const m = new RegExp(`^RULZ_${key}=(.*)$`, 'm').exec(stdout)
    const v = m ? m[1].replace(/\r$/, '').trim() : ''
    return v === '' ? null : v
  }
  const python = val('PYTHON')
  const torch = val('TORCH')
  const safetensors = val('SAFETENSORS')
  const lpips = facts.lpips !== undefined ? facts.lpips : val('LPIPS')
  const psutil = val('PSUTIL')
  const psutilErr = val('PSUTIL_ERR')
  const comfyDir = facts.comfyDir ?? val('COMFYDIR') === '1'
  const systemdRun = val('SYSTEMD') === '1'
  const problems: string[] = []
  const warnings: string[] = []
  if (facts.installError) problems.push(`The bundled engine cannot be used: ${facts.installError}`)
  if (!comfyDir) problems.push('The ComfyUI folder was not found (it should hold a "comfy" folder). Check the folder on the Server page.')
  if (!python) problems.push('Python could not be started from the ComfyUI environment. Check the Python setting on the Server page.')
  else if (!torch) problems.push(`Python has no working torch: ${val('TORCH_ERR') ?? 'import failed'}.`)
  if (python && !safetensors) problems.push(`Python has no working safetensors: ${val('SAFETENSORS_ERR') ?? 'import failed'}.`)
  // Only a probe that asked (the Windows one prints PSUTIL or PSUTIL_ERR): ComfyUI, which the engine loads, cannot start without it.
  if (python && !psutil && psutilErr) problems.push(`Python has no working psutil, which ComfyUI needs: ${psutilErr}.`)
  if (!lpips) warnings.push('The lpips package is not installed. Quantizing and measuring do not need it; Verify uses it for its LPIPS score. Install lpips adds it to a folder of this app.')
  warnings.push(MEMORY_GUARD_NOTE)
  const ok = !!python && !!torch && !!safetensors && comfyDir && !facts.installError && !(psutilErr && !psutil)
  const cuda = facts.gpus !== undefined ? (facts.gpus === null ? null : facts.gpus.length > 0) : val('NVIDIA') === null ? null : val('NVIDIA') === '1'
  return {
    ok,
    engineVersion: facts.engineVersion,
    engineCommit: facts.engineCommit,
    installed: facts.installed,
    python,
    torch,
    cuda,
    comfyKitchen: val('KITCHEN'),
    safetensors,
    lpips,
    systemdRun,
    ...(psutil || psutilErr ? { psutil } : {}),
    ...(facts.gpus ? { gpus: [...facts.gpus] } : {}),
    ...(facts.freeDiskBytes !== undefined ? { freeDiskBytes: facts.freeDiskBytes } : {}),
    ...(facts.freeRamBytes !== undefined ? { freeRamBytes: facts.freeRamBytes } : {}),
    problems,
    warnings
  }
}
