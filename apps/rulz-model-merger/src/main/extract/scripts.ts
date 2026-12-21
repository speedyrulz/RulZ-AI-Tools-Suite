// Pure builders for "Extract a LoRA" on Windows: what the process host runs (the ComfyUI Python, extract_lora.py, its
// job file) and the parser of what extract_lora.py prints.
import type { ExtractKept } from '@shared/extract'
import type { OwnServerSettings } from '@shared/types'
import type { ChildSpec } from '../proc/childRun'
import { comfyDirOf, pythonOf } from '../server/launch'
import { pythonEnv } from '../win/env'

/** The smaller of the known sizes (the file is written in one folder and then moved to the other); null when none is known. */
export function minKnown(values: Array<number | null | undefined>): number | null {
  const known = values.filter((v): v is number => typeof v === 'number' && Number.isFinite(v) && v >= 0)
  return known.length ? Math.min(...known) : null
}

export interface ExtractScriptOptions {
  /** Folder of the job (holds the Python script and the job file); the script's working folder. */
  jobDir: string
  scriptPath: string
  jobPath: string
  /** Memory limit of the process (a job-object limit on committed memory). */
  memCapBytes: number
}

/**
 * Runs extract_lora.py with ComfyUI's Python on the CPU: `python <script> <job file> <ComfyUI folder>`. No window, no
 * GPU (-1, not empty: an empty value still shows the GPUs to torch on some systems), nothing written into the ComfyUI
 * folder (no .pyc files either). The memory limit is applied by the process host.
 */
export function buildExtractSpec(s: Pick<OwnServerSettings, 'comfyDir' | 'python'>, o: ExtractScriptOptions, base?: NodeJS.ProcessEnv): ChildSpec {
  return {
    python: pythonOf(s),
    args: [o.scriptPath, o.jobPath, comfyDirOf(s)],
    cwd: o.jobDir,
    env: pythonEnv({ CUDA_VISIBLE_DEVICES: '-1' }, base),
    memLimitBytes: o.memCapBytes
  }
}

/** What extract_lora.py reports at the end (RULZ_RESULT). */
export interface ExtractSummary {
  bytes: number
  layers: number
  diffs: number
  unchanged: number
  unmatched: number
  unmatchedSample: string[]
  kept: ExtractKept | null
  quantized: boolean
  /** Fixed tables of the model that differ; ComfyUI's LoRA loader cannot change those. */
  tables: number
}

export type ExtractLine =
  | { type: 'progress'; done: number; total: number }
  | { type: 'error'; message: string }
  | { type: 'result'; summary: ExtractSummary | null }

const isCount = (v: unknown): v is number => Number.isSafeInteger(v) && (v as number) >= 0
const isShare = (v: unknown): v is number => typeof v === 'number' && v >= 0 && v <= 1

export function parseSummary(text: string): ExtractSummary | null {
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch {
    return null
  }
  if (raw === null || typeof raw !== 'object') return null
  const r = raw as Record<string, unknown>
  if (![r.bytes, r.layers, r.diffs, r.unchanged, r.unmatched, r.tables].every(isCount)) return null
  if (typeof r.quantized !== 'boolean') return null
  if (!Array.isArray(r.unmatchedSample) || !r.unmatchedSample.every((x) => typeof x === 'string')) return null
  const k = r.kept as Record<string, unknown> | null
  if (k !== null && (typeof k !== 'object' || !isShare(k.overall) || !isShare(k.min) || typeof k.minLayer !== 'string')) return null
  // A pair without a kept share (or the other way round) is not a result of this script.
  if ((k === null) !== (r.layers === 0)) return null
  return {
    bytes: r.bytes as number,
    layers: r.layers as number,
    diffs: r.diffs as number,
    unchanged: r.unchanged as number,
    unmatched: r.unmatched as number,
    unmatchedSample: r.unmatchedSample as string[],
    kept: k === null ? null : { overall: k.overall as number, min: k.min as number, minLayer: k.minLayer as string },
    quantized: r.quantized,
    tables: r.tables as number
  }
}

/** One line of the script's stdout, or null when it is ComfyUI's own output. */
export function parseExtractLine(line: string): ExtractLine | null {
  let m = /^RULZ_PROGRESS=(\d+)\/(\d+)$/.exec(line)
  if (m) return { type: 'progress', done: Number(m[1]), total: Number(m[2]) }
  m = /^RULZ_ERR=(.+)$/.exec(line)
  if (m) return { type: 'error', message: m[1] }
  m = /^RULZ_RESULT=(.+)$/.exec(line)
  if (m) return { type: 'result', summary: parseSummary(m[1]) }
  return null
}
