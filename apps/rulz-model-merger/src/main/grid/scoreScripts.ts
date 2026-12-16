// Pure builders for the bash script that runs score_images.py in WSL, and the parser of what the script prints.
// Every path is quoted with shellQuote/bashPath; scripts are LF only.
import type { LpipsAbsent } from '@shared/scores'
import type { OwnServerSettings } from '@shared/types'
import { pythonExpr, START_TIME_OF } from '../quant/scripts'
import { bashPath } from '../server/scripts'
import { shellQuote } from '../server/wsl'

export interface ScoreScriptOptions {
  jobDir: string
  scriptPath: string
  jobPath: string
}

/** Starts score_images.py on the CPU, niced. Every step is an `exec`, so RULZ_PID stays the Python process. */
export function buildScoreScript(s: OwnServerSettings, o: ScoreScriptOptions): string {
  return [
    `RULZ_COMFY="$(cd ${bashPath(s.comfyDir)} 2>/dev/null && pwd -P)" || { echo "RULZ_ERR=The ComfyUI folder was not found."; exit 3; }`,
    `cd -- ${shellQuote(o.jobDir)} || { echo "RULZ_ERR=The job folder was not found."; exit 3; }`,
    `RULZ_START="${START_TIME_OF('$$')}"`,
    'echo "RULZ_PID=$$"',
    'echo "RULZ_START=$RULZ_START"',
    // -1, not empty: an empty value still shows the GPUs to torch on some systems.
    'export CUDA_VISIBLE_DEVICES=-1',
    'export PYTHONUNBUFFERED=1',
    // Nothing is written into the ComfyUI folder or the engine folder, not even __pycache__.
    'export PYTHONDONTWRITEBYTECODE=1',
    `exec nice -n 10 ${pythonExpr(s)} ${shellQuote(o.scriptPath)} ${shellQuote(o.jobPath)} "$RULZ_COMFY"`,
    ''
  ].join('\n')
}

export interface ScoreSummary {
  ssim: Array<number | null>
  lpips: Array<number | null> | null
  lpipsAbsent: LpipsAbsent | null
  notes: string[]
}

export type ScoreLine =
  | { type: 'pid'; pid: number }
  | { type: 'start'; start: string }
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
  let m = /^RULZ_PID=(\d+)$/.exec(line)
  if (m) return { type: 'pid', pid: Number(m[1]) }
  m = /^RULZ_START=(\d+)$/.exec(line)
  if (m) return { type: 'start', start: m[1] }
  m = /^RULZ_PROGRESS=(\d+)\/(\d+)$/.exec(line)
  if (m) return { type: 'progress', done: Number(m[1]), total: Number(m[2]) }
  m = /^RULZ_ERR=(.+)$/.exec(line)
  if (m) return { type: 'error', message: m[1] }
  m = /^RULZ_RESULT=(.+)$/.exec(line)
  if (m) return { type: 'result', summary: parseScoreSummary(m[1], expected) }
  return null
}
