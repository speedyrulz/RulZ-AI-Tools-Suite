// What the process host runs for the scores of a sweep (the ComfyUI Python and score_images.py), and the parser of what
// the script prints.
import type { LpipsAbsent } from '@shared/scores'
import type { OwnServerSettings } from '@shared/types'
import { withLpipsPath } from '../lpips/lpips'
import type { ChildSpec } from '../proc/childRun'
import { comfyDirOf, pythonOf } from '../server/launch'
import { pythonEnv } from '../win/env'

export interface ScoreScriptOptions {
  jobDir: string
  scriptPath: string
  jobPath: string
  /** The folder the app installed lpips into, when it exists: it is put at the END of PYTHONPATH. */
  lpipsDir?: string | null
}

/**
 * Runs score_images.py with ComfyUI's Python on the CPU: `python <script> <job file> <ComfyUI folder>`. No window, no GPU
 * (-1, not empty: an empty value still shows the GPUs to torch on some systems), nothing written into the ComfyUI folder
 * or the engine folder (no .pyc files). Only a PYTHONPATH that already exists keeps its entries, in front of the lpips folder.
 */
export function buildScoreSpec(s: Pick<OwnServerSettings, 'comfyDir' | 'python'>, o: ScoreScriptOptions, base: NodeJS.ProcessEnv = process.env): ChildSpec {
  const existing = Object.entries(base).find(([k]) => k.toLowerCase() === 'pythonpath')?.[1]
  const path = withLpipsPath(existing, o.lpipsDir ?? null)
  return {
    python: pythonOf(s),
    args: [o.scriptPath, o.jobPath, comfyDirOf(s)],
    cwd: o.jobDir,
    env: pythonEnv({ CUDA_VISIBLE_DEVICES: '-1', ...(path !== undefined ? { PYTHONPATH: path } : {}) }, base)
  }
}

export interface ScoreSummary {
  ssim: Array<number | null>
  lpips: Array<number | null> | null
  lpipsAbsent: LpipsAbsent | null
  notes: string[]
}

export type ScoreLine =
  | { type: 'progress'; done: number; total: number }
  | { type: 'error'; message: string }
  | { type: 'result'; summary: ScoreSummary | null }

const numOrNull = (v: unknown): boolean => v === null || (typeof v === 'number' && Number.isFinite(v))

/** The result of the script, checked: lists of the expected length with finite numbers or null. */
export function parseScoreSummary(text: string, expected: number): ScoreSummary | null {
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch {
    return null
  }
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) return null
  const r = raw as Record<string, unknown>
  const list = (v: unknown): v is Array<number | null> => Array.isArray(v) && v.length === expected && v.every(numOrNull)
  if (!list(r.ssim)) return null
  if (r.lpips !== null && !list(r.lpips)) return null
  if (!Array.isArray(r.notes) || !r.notes.every((n) => typeof n === 'string')) return null
  let absent: LpipsAbsent | null = null
  if (r.lpipsAbsent !== null && r.lpipsAbsent !== undefined) {
    const a = r.lpipsAbsent as Record<string, unknown>
    if (typeof a !== 'object' || (a.code !== 'notInstalled' && a.code !== 'noWeights' && a.code !== 'other') || typeof a.message !== 'string') return null
    absent = { code: a.code, message: a.message.slice(0, 300) }
  }
  if (r.lpips === null && absent === null) absent = { code: 'other', message: 'LPIPS was not computed.' }
  return { ssim: r.ssim, lpips: (r.lpips as Array<number | null> | null) ?? null, lpipsAbsent: r.lpips === null ? absent : null, notes: (r.notes as string[]).slice(0, 25).map((n) => n.slice(0, 300)) }
}

/** One line of the script's stdout, or null when it is not one of ours. */
export function parseScoreLine(line: string, expected: number): ScoreLine | null {
  let m = /^RULZ_PROGRESS=(\d+)\/(\d+)$/.exec(line)
  if (m) return { type: 'progress', done: Number(m[1]), total: Number(m[2]) }
  m = /^RULZ_ERR=(.+)$/.exec(line)
  if (m) return { type: 'error', message: m[1] }
  m = /^RULZ_RESULT=(.+)$/.exec(line)
  if (m) return { type: 'result', summary: parseScoreSummary(m[1], expected) }
  return null
}
