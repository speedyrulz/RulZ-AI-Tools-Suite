// Script builder and output parser of "Combine fine-tunes". The bash script is the extract's: it starts a Python file with a
// job file (and the ComfyUI folder, which this one does not use), on the CPU, niced, under a memory limit.
import type { OwnServerSettings } from '@shared/types'
import { buildExtractScript, type ExtractScriptOptions } from '../extract/scripts'

export type CombineScriptOptions = ExtractScriptOptions

export function buildCombineScript(s: OwnServerSettings, o: CombineScriptOptions): string {
  return buildExtractScript(s, o)
}

/** What combine_models.py reports at the end (RULZ_RESULT). */
export interface CombineSummary {
  bytes: number
  combined: number
  single: number
  unchanged: number
  copied: number
  /** One letter per tensor of the plan: c combined, s one fine-tune's change, u unchanged, - copied. */
  kinds: string
}

export type CombineLine =
  | { type: 'progress'; done: number; total: number }
  | { type: 'error'; message: string }
  /** summary is null when the line is not a valid result. */
  | { type: 'result'; summary: CombineSummary | null }

export function parseSummary(text: string): CombineSummary | null {
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch {
    return null
  }
  if (raw === null || typeof raw !== 'object') return null
  const { bytes, combined, single, unchanged, copied, kinds } = raw as Record<string, unknown>
  if (!Number.isSafeInteger(bytes) || (bytes as number) <= 0 || typeof kinds !== 'string' || !/^[csu-]+$/.test(kinds)) return null
  const count = (letter: string): number => kinds.split(letter).length - 1
  if (count('c') !== combined || count('s') !== single || count('u') !== unchanged || count('-') !== copied) return null
  return { bytes, combined, single, unchanged, copied, kinds } as CombineSummary
}

/** One line of the script's stdout (not the pid and start lines, which the shared child runner takes), or null. */
export function parseCombineLine(line: string): CombineLine | null {
  let m = /^RULZ_PROGRESS=(\d+)\/(\d+)$/.exec(line)
  if (m) return { type: 'progress', done: Number(m[1]), total: Number(m[2]) }
  m = /^RULZ_ERR=(.+)$/.exec(line)
  if (m) return { type: 'error', message: m[1] }
  m = /^RULZ_RESULT=(.+)$/.exec(line)
  if (m) return { type: 'result', summary: parseSummary(m[1]) }
  return null
}

/** Hashes of the base model's own data, which are wrong for the result, and what an older run of this app noted in it. */
const NOT_KEPT = new Set(['modelspec.hash_sha256', 'sshs_model_hash', 'sshs_legacy_hash', 'rulz_model_merger', 'recipe'])

/** The metadata of the result: the base model's own, and this app's record. */
export function combineMetadata(a: Record<string, string>, record: string): Record<string, string> {
  return { ...Object.fromEntries(Object.entries(a).filter(([k]) => !NOT_KEPT.has(k))), rulz_model_merger: record }
}
