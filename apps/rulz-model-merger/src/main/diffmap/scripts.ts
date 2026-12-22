// Spec builder and output parser of "Compare models". What runs is the extract's: a Python file with a job file and the
// ComfyUI folder, on the CPU, under a memory limit, started through the process host.
import type { DiffLayer, DiffSummary } from '@shared/diffmap'
import type { OwnServerSettings } from '@shared/types'
import { buildExtractSpec, type ExtractScriptOptions } from '../extract/scripts'
import type { ChildSpec } from '../proc/childRun'

export type DiffScriptOptions = ExtractScriptOptions

export function buildDiffSpec(s: Pick<OwnServerSettings, 'comfyDir' | 'python'>, o: DiffScriptOptions, base?: NodeJS.ProcessEnv): ChildSpec {
  return buildExtractSpec(s, o, base)
}

export type DiffLine =
  | { type: 'progress'; done: number; total: number }
  | { type: 'error'; message: string }
  /** layer is null when the line is not a valid layer. */
  | { type: 'layer'; layer: DiffLayer | null }
  | { type: 'result'; summary: DiffSummary | null }

const isCount = (v: unknown): v is number => Number.isSafeInteger(v) && (v as number) >= 0
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

function parseJson(text: string): Record<string, unknown> | null {
  try {
    const raw: unknown = JSON.parse(text)
    return raw !== null && typeof raw === 'object' && !Array.isArray(raw) ? (raw as Record<string, unknown>) : null
  } catch {
    return null
  }
}

export function parseLayer(text: string): DiffLayer | null {
  const r = parseJson(text)
  if (!r || typeof r.n !== 'string' || !r.n) return null
  if (!Array.isArray(r.s) || !r.s.every(isCount)) return null
  if (!isNum(r.d2) || !isNum(r.a2) || !isNum(r.b2) || !isNum(r.ab) || r.d2 < 0 || r.a2 < 0 || r.b2 < 0) return null
  if (r.f2 !== null && (!isNum(r.f2) || r.f2 < 0)) return null
  return { n: r.n, s: r.s as number[], d2: r.d2, a2: r.a2, b2: r.b2, ab: r.ab, f2: r.f2 as number | null }
}

export function parseSummary(text: string): DiffSummary | null {
  const r = parseJson(text)
  if (!r) return null
  if (![r.layers, r.unchanged, r.unmatched, r.tables].every(isCount)) return null
  if (typeof r.quantized !== 'boolean' || typeof r.bothInt8 !== 'boolean') return null
  if (!Array.isArray(r.unmatchedSample) || !r.unmatchedSample.every((x) => typeof x === 'string')) return null
  return {
    layers: r.layers as number,
    unchanged: r.unchanged as number,
    unmatched: r.unmatched as number,
    unmatchedSample: r.unmatchedSample as string[],
    quantized: r.quantized,
    tables: r.tables as number,
    bothInt8: r.bothInt8
  }
}

/** One line of the script's stdout, or null when it is ComfyUI's own output. */
export function parseDiffLine(line: string): DiffLine | null {
  let m = /^RULZ_PROGRESS=(\d+)\/(\d+)$/.exec(line)
  if (m) return { type: 'progress', done: Number(m[1]), total: Number(m[2]) }
  m = /^RULZ_ERR=(.+)$/.exec(line)
  if (m) return { type: 'error', message: m[1] }
  m = /^RULZ_LAYER=(.+)$/.exec(line)
  if (m) return { type: 'layer', layer: parseLayer(m[1]) }
  m = /^RULZ_RESULT=(.+)$/.exec(line)
  if (m) return { type: 'result', summary: parseSummary(m[1]) }
  return null
}
