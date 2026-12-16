// Finds the installed RulZ AI Trainer. The suite launcher records every install in
// %APPDATA%\RulZ AI Tools Suite\installed.json (app id -> dir, version = a commit hash, so the real version is read
// from <dir>\rulztrainer\__init__.py). Only an app that is not packaged may be pointed elsewhere, for development and tests.
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { MIN_TRAINER_VERSION } from '@shared/likeness'

export const NOT_INSTALLED = 'RulZ AI Trainer is not installed. Install it from the RulZ AI Tools Suite launcher to score likeness.'
export const VENV_MISSING = 'The Python of RulZ AI Trainer is missing. Reinstall RulZ AI Trainer from the RulZ AI Tools Suite launcher.'
export const DOES_NOT_START = 'RulZ AI Trainer is installed, but its scoring command does not start. Update or reinstall it from the RulZ AI Tools Suite launcher.'

export interface Trainer {
  dir: string
  python: string
  version: string
  /** Only from STUDIO_TRAINER_MODELS in a development run. */
  modelsDir?: string
}

export type TrainerLookup = { ok: true; trainer: Trainer } | { ok: false; reason: string }

export interface FindTrainerDeps {
  /** %APPDATA% */
  appData: string
  env: NodeJS.ProcessEnv
  packaged: boolean
  exists?: (path: string) => boolean
  readText?: (path: string) => string
}

/** Numbers of '4.117.0' (or '4.117.0rc1'); null when there are none. */
function parts(v: string): number[] | null {
  const m = /^\s*v?(\d+(?:\.\d+)*)/.exec(v)
  return m ? m[1].split('.').map(Number) : null
}

/** True when a is at least b. A version that cannot be read is never enough. */
export function versionAtLeast(a: string, b: string): boolean {
  const x = parts(a)
  const y = parts(b)
  if (!x || !y) return false
  for (let i = 0; i < Math.max(x.length, y.length); i++) {
    const p = x[i] ?? 0
    const q = y[i] ?? 0
    if (p !== q) return p > q
  }
  return true
}

export function findTrainer(d: FindTrainerDeps): TrainerLookup {
  const exists = d.exists ?? existsSync
  const readText = d.readText ?? ((p: string) => readFileSync(p, 'utf8'))
  let dir: string | undefined
  let python: string | undefined
  let modelsDir: string | undefined
  if (!d.packaged && d.env.STUDIO_TRAINER_DIR) {
    dir = d.env.STUDIO_TRAINER_DIR
    python = d.env.STUDIO_TRAINER_PYTHON || undefined
    modelsDir = d.env.STUDIO_TRAINER_MODELS || undefined
  } else {
    try {
      const data: unknown = JSON.parse(readText(join(d.appData, 'RulZ AI Tools Suite', 'installed.json')))
      const entry = data && typeof data === 'object' && !Array.isArray(data) ? (data as Record<string, unknown>)['rulz-trainer'] : undefined
      const e = entry as { dir?: unknown } | null | undefined
      if (e && typeof e.dir === 'string' && e.dir.trim() !== '') dir = e.dir
    } catch {
      // no list, or an unreadable one: not installed as far as Studio can tell
    }
  }
  if (!dir || !exists(dir)) return { ok: false, reason: NOT_INSTALLED }
  let version: string | undefined
  try {
    version = /__version__\s*=\s*['"]([^'"]+)['"]/.exec(readText(join(dir, 'rulztrainer', '__init__.py')))?.[1]
  } catch {
    return { ok: false, reason: NOT_INSTALLED }
  }
  if (!version || !versionAtLeast(version, MIN_TRAINER_VERSION)) {
    const has = version ? `version ${version}` : 'an unknown version'
    return { ok: false, reason: `The installed RulZ AI Trainer is ${has}, and scoring likeness needs version ${MIN_TRAINER_VERSION} or newer. Update it from the RulZ AI Tools Suite launcher.` }
  }
  const py = python ?? join(dir, 'venv', 'Scripts', 'python.exe')
  if (!exists(py)) return { ok: false, reason: VENV_MISSING }
  return { ok: true, trainer: { dir, python: py, version, ...(modelsDir ? { modelsDir } : {}) } }
}
