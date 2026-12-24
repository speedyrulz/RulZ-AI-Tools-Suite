// Spec builder and output parser of "Combine fine-tunes". What the process host runs is the extract's: ComfyUI's Python with
// the script, its job file and the ComfyUI folder (which this script does not use), on the CPU, under a memory limit.
import type { OwnServerSettings } from '@shared/types'
import { buildExtractSpec, type ExtractScriptOptions } from '../extract/scripts'
import type { ChildSpec } from '../proc/childRun'

export type CombineScriptOptions = ExtractScriptOptions

export function buildCombineSpec(s: Pick<OwnServerSettings, 'comfyDir' | 'python'>, o: CombineScriptOptions, base?: NodeJS.ProcessEnv): ChildSpec {
  return buildExtractSpec(s, o, base)
}

/** Layers of one fine-tune (from 1) that hold no numbers at all, by their names in its file. */
export interface ScriptNonFinite {
  tune: number
  layers: string[]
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
  /** Fine-tunes with layers that hold no numbers at all (taken as no change), in order; only set when the script sent it. */
  nonFinite?: ScriptNonFinite[]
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
  const { bytes, combined, single, unchanged, copied, kinds, nonFinite } = raw as Record<string, unknown>
  if (!Number.isSafeInteger(bytes) || (bytes as number) <= 0 || typeof kinds !== 'string' || !/^[csu-]+$/.test(kinds)) return null
  const count = (letter: string): number => kinds.split(letter).length - 1
  if (count('c') !== combined || count('s') !== single || count('u') !== unchanged || count('-') !== copied) return null
  const summary = { bytes, combined, single, unchanged, copied, kinds } as CombineSummary
  if (nonFinite === undefined) return summary
  // Fine-tunes in rising order, each with at least one layer name and no name twice.
  if (!Array.isArray(nonFinite)) return null
  let last = 0
  for (const n of nonFinite as unknown[]) {
    const e = n as Record<string, unknown> | null
    if (e === null || typeof e !== 'object' || !Number.isSafeInteger(e.tune) || (e.tune as number) <= last) return null
    const layers = e.layers
    if (!Array.isArray(layers) || layers.length === 0 || !layers.every((l) => typeof l === 'string' && l !== '') || new Set(layers).size !== layers.length) return null
    last = e.tune as number
  }
  summary.nonFinite = (nonFinite as Array<{ tune: number; layers: string[] }>).map((e) => ({ tune: e.tune, layers: [...e.layers] }))
  return summary
}

/** One line of the script's stdout, or null when it is not one of the script's own. */
export function parseCombineLine(line: string): CombineLine | null {
  let m = /^RULZ_PROGRESS=(\d+)\/(\d+)$/.exec(line)
  if (m) return { type: 'progress', done: Number(m[1]), total: Number(m[2]) }
  m = /^RULZ_ERR=(.+)$/.exec(line)
  if (m) return { type: 'error', message: m[1] }
  m = /^RULZ_RESULT=(.+)$/.exec(line)
  if (m) return { type: 'result', summary: parseSummary(m[1]) }
  return null
}

/** Hashes of the base model's own data, which are wrong for the result, and what an earlier run of this app noted in it
 *  (modelmerger_recipe: the Merge page's recipe, which would describe the base model's own merge). */
const NOT_KEPT = new Set(['modelspec.hash_sha256', 'sshs_model_hash', 'sshs_legacy_hash', 'rulz_model_merger', 'modelmerger_recipe', 'recipe'])

/** The metadata of the result: the base model's own, and this app's record. */
export function combineMetadata(a: Record<string, string>, record: string): Record<string, string> {
  return { ...Object.fromEntries(Object.entries(a).filter(([k]) => !NOT_KEPT.has(k))), rulz_model_merger: record }
}
