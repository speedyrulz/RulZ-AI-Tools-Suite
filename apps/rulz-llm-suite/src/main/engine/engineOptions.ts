// Options that only some llama.cpp builds have (the fork's automatic MoE GPU cache, its repeated-text speed-up and its decensor). A build is
// asked once with --help; a load only passes an option that the build lists, that the model and the extra arguments allow,
// and says in the log for every wanted option it leaves out. A load never fails because of these options.
import { promises as fs } from 'node:fs'
import { dirname, resolve } from 'node:path'
import type { EngineOptionSupport, LoadConfig, ModelEntry } from '@shared/types'
import { decensorExtraArg, moeCacheExtraArg, specTypeExtraArg } from '@shared/engineOptions'
import { runCapture } from './process'

/** Whether a build lists an option; 'failed' = it could not be asked. */
export type OptionSupport = 'yes' | 'no' | 'failed'

export interface EngineSupport {
  moeCache: OptionSupport
  /** --moe-cache-file: the cache can start with the experts it held before. Newer builds of the fork only. */
  moeCacheFile: OptionSupport
  ngramSuffix: OptionSupport
  decensor: OptionSupport
}

/** Every flag of the cache must be known: llama-server does not start with one it does not know. */
const MOE_CACHE_FLAGS = [/--moe-cache-fit(?![\w-])/, /--moe-cache-cpu-share(?![\w-])/, /--endpoint-moe-cache(?![\w-])/]
const MOE_CACHE_FILE_FLAG = /--moe-cache-file(?![\w-])/
/** Both flags must be listed: the strength is passed with the option. */
const DECENSOR_FLAGS = [/--decensor(?![\w-])/, /--decensor-strength(?![\w-])/]
const HELP_TIMEOUT_MS = 15_000
/** How long a build that did not answer is not asked again: each try can hold up a load for the whole timeout. */
const HELP_RETRY_MS = 10 * 60_000
const MAX_CHECKED_ENGINES = 8

/** The help text of --spec-type: its line and the indented lines under it, up to the next option. */
function specTypeHelp(help: string): string {
  const lines = help.split(/\r?\n/)
  const at = lines.findIndex((l) => /^\s{0,8}(?:-[\w-]+,\s*)*--spec-type(?![\w-])/.test(l))
  if (at < 0) return ''
  const out = [lines[at]]
  for (const l of lines.slice(at + 1)) {
    if (/^\s{0,4}-{1,2}[A-Za-z]/.test(l)) break
    out.push(l)
  }
  return out.join('\n')
}

/** What a build's --help says about the options. */
export function parseEngineHelp(help: string): EngineSupport {
  const moeCache = MOE_CACHE_FLAGS.every((f) => f.test(help))
  return {
    moeCache: moeCache ? 'yes' : 'no',
    // The file is written through the cache's endpoint, so it needs the cache.
    moeCacheFile: moeCache && MOE_CACHE_FILE_FLAG.test(help) ? 'yes' : 'no',
    // A value of --spec-type; the --spec-ngram-suffix-* options of other builds must not count.
    ngramSuffix: /(?<![\w-])ngram-suffix(?![\w-])/.test(specTypeHelp(help)) ? 'yes' : 'no',
    decensor: DECENSOR_FLAGS.every((f) => f.test(help)) ? 'yes' : 'no'
  }
}

const ALL_FAILED: EngineSupport = { moeCache: 'failed', moeCacheFile: 'failed', ngramSuffix: 'failed', decensor: 'failed' }

export interface EngineOptionsOptions {
  /** Runs llama-server --help; injectable for tests. */
  capture?: typeof runCapture
}

export class EngineOptions {
  private readonly cache = new Map<string, { answer: Promise<EngineSupport | 'failed'>; until: number }>()
  private last: EngineSupport | null = null

  constructor(private readonly opts: EngineOptionsOptions = {}) {}

  /** Asked once per build (path, size and modification time), and after a failed try again 10 minutes later. Never rejects. */
  async support(exe: string): Promise<EngineSupport> {
    let key: string
    try {
      const s = await fs.stat(exe)
      key = `${resolve(exe)}|${s.size}|${s.mtimeMs}`
    } catch {
      return this.remember(ALL_FAILED)
    }
    const known = this.cache.get(key)
    if (known && Date.now() < known.until) return this.remember(await known.answer)
    const answer = (this.opts.capture ?? runCapture)(exe, ['--help'], dirname(exe), HELP_TIMEOUT_MS).then(
      (r): EngineSupport | 'failed' => (r.code !== 0 ? 'failed' : parseEngineHelp(r.output)),
      (): 'failed' => 'failed'
    )
    const asked = { answer, until: Infinity }
    this.cache.set(key, asked)
    if (this.cache.size > MAX_CHECKED_ENGINES) this.cache.delete(this.cache.keys().next().value!)
    const result = await answer
    if (result === 'failed') asked.until = Date.now() + HELP_RETRY_MS
    return this.remember(result)
  }

  /** The latest answer, for code that cannot wait (the memory estimate); null before the first one. */
  known(): EngineSupport | null {
    return this.last
  }

  private remember(r: EngineSupport | 'failed'): EngineSupport {
    const out: EngineSupport = r === 'failed' ? ALL_FAILED : r
    this.last = out
    return out
  }
}

/** For the load form and the estimate: a failed ask is 'unknown'. */
export function toOptionSupport(s: EngineSupport | null): EngineOptionSupport {
  const one = (v: OptionSupport | undefined): 'yes' | 'no' | 'unknown' => (v === 'yes' || v === 'no' ? v : 'unknown')
  return { moeCache: one(s?.moeCache), moeCacheFile: one(s?.moeCacheFile), ngramSuffix: one(s?.ngramSuffix), decensor: one(s?.decensor) }
}

const MOE_ENV = /^LLAMA_ARG_(MOE_CACHE|CPU_MOE|N_CPU_MOE)/i
const SPEC_ENV = /^LLAMA_ARG_SPEC_TYPE$/i
const DECENSOR_ENV = /^LLAMA_ARG_DECENSOR$/i

/** The extra argument or environment variable that decides what `moeCache` would, or null. */
export function moeCacheConflict(extraArgs: string, env: NodeJS.ProcessEnv): string | null {
  const flag = moeCacheExtraArg(extraArgs)
  if (flag) return `the extra argument ${flag}`
  const variable = Object.keys(env).find((k) => MOE_ENV.test(k))
  return variable ? `the environment variable ${variable}` : null
}

/** The extra argument or environment variable that sets --spec-type already, or null. */
export function specTypeConflict(extraArgs: string, env: NodeJS.ProcessEnv): string | null {
  const flag = specTypeExtraArg(extraArgs)
  if (flag) return `the extra argument ${flag}`
  const variable = Object.keys(env).find((k) => SPEC_ENV.test(k))
  return variable ? `the environment variable ${variable}` : null
}

/** The extra argument or environment variable that sets the decensor already (or a control vector, which stops it), or null. */
export function decensorConflict(extraArgs: string, env: NodeJS.ProcessEnv): string | null {
  const flag = decensorExtraArg(extraArgs)
  if (flag) return `the extra argument ${flag}`
  const variable = Object.keys(env).find((k) => DECENSOR_ENV.test(k))
  return variable ? `the environment variable ${variable}` : null
}

/** What a load passes for the options, and a log line for each wanted option that is left out. */
export interface EngineOptionsPlan {
  moeCache: boolean
  /** The cache starts with the experts it held before (--moe-cache-file); only ever with `moeCache`. */
  moeCacheFile: boolean
  ngramSuffix: boolean
  /** The decensor (--decensor): 'auto' lets the build work the map out, 'file' uses `decensorFile`. */
  decensor: 'off' | 'auto' | 'file'
  decensorFile: string | null
  decensorStrength: number
  notes: string[]
}

export const NO_ENGINE_OPTIONS: EngineOptionsPlan = { moeCache: false, moeCacheFile: false, ngramSuffix: false, decensor: 'off', decensorFile: null, decensorStrength: 1, notes: [] }

/**
 * Whether a load with this config can get the cache, for estimates made before a load has asked the build: an extra argument
 * or environment variable that decides where the experts go rules it out, as it does in engineOptionsFor. `unknown` is the
 * answer while the build has not said.
 */
export function moeCacheForEstimate(cfg: Pick<LoadConfig, 'extraArgs'>, known: EngineSupport | null, env: NodeJS.ProcessEnv, unknown: 'yes' | 'no'): 'yes' | 'no' {
  if (moeCacheConflict(cfg.extraArgs, env)) return 'no'
  return known?.moeCache === 'yes' || known?.moeCache === 'no' ? known.moeCache : unknown
}

const left = (what: string, why: string): string => `[option skipped] ${what}: ${why}`

/**
 * Decides which of the engine options a load really gets. Pure: the caller supplies what the build answered, and the
 * environment llama-server will start with.
 */
export function engineOptionsFor(cfg: LoadConfig, model: Pick<ModelEntry, 'info'>, support: EngineSupport, env: NodeJS.ProcessEnv): EngineOptionsPlan {
  const notes: string[] = []
  let moeCache = false
  let moeCacheFile = false
  let ngramSuffix = false
  let decensor: EngineOptionsPlan['decensor'] = 'off'
  let decensorFile: string | null = null

  // A model without experts has nothing to cache; llama.cpp would only warn.
  if (cfg.moeCache && (model.info?.expertCount ?? 0) > 0) {
    const what = 'Automatic GPU cache'
    const conflict = moeCacheConflict(cfg.extraArgs, env)
    if (support.moeCache === 'failed') notes.push(left(what, 'the options of this llama.cpp build could not be read'))
    else if (support.moeCache === 'no') notes.push(left(what, 'this llama.cpp build does not have it'))
    else if (cfg.gpuLayers === 0) notes.push(left(what, 'no layers go to the GPU'))
    else if (conflict) notes.push(left(what, `${conflict} sets where the experts go`))
    else moeCache = true
    // Only said for a load that gets the cache: without it there is nothing to remember.
    if (moeCache && cfg.moeCacheKeep) {
      if (support.moeCacheFile === 'yes') moeCacheFile = true
      else notes.push(left('Remember the cached experts', 'this llama.cpp build does not have it'))
    }
  }

  if (cfg.ngramSuffix) {
    const what = 'Faster repeated text'
    const conflict = specTypeConflict(cfg.extraArgs, env)
    if (support.ngramSuffix === 'failed') notes.push(left(what, 'the options of this llama.cpp build could not be read'))
    else if (support.ngramSuffix === 'no') notes.push(left(what, 'this llama.cpp build does not have it'))
    else if (conflict) notes.push(left(what, `${conflict} sets the speculative decoding type`))
    else ngramSuffix = true
  }

  if (cfg.decensor === 'auto' || cfg.decensor === 'file') {
    const what = 'Decensor'
    const conflict = decensorConflict(cfg.extraArgs, env)
    const file = cfg.decensor === 'file' ? (cfg.decensorFile ?? '').trim() : ''
    if (support.decensor === 'failed') notes.push(left(what, 'the options of this llama.cpp build could not be read'))
    else if (support.decensor === 'no') notes.push(left(what, 'this llama.cpp build does not have it'))
    else if (conflict) notes.push(left(what, `${conflict} already sets or blocks it`))
    else if (cfg.decensor === 'file' && !file) notes.push(left(what, 'no map file is chosen'))
    else if (cfg.decensor === 'file' && !/\.gguf$/i.test(file)) notes.push(left(what, 'the map file is not a .gguf file'))
    else {
      decensor = cfg.decensor
      decensorFile = file || null
    }
  }
  const decensorStrength = Number.isFinite(cfg.decensorStrength) ? cfg.decensorStrength : 1
  return { moeCache, moeCacheFile, ngramSuffix, decensor, decensorFile, decensorStrength, notes }
}

/** A plan whose map file is missing is turned off, with a log line; the load goes on without it. Never rejects. */
export async function checkDecensorFile(plan: EngineOptionsPlan): Promise<EngineOptionsPlan> {
  if (plan.decensor !== 'file' || !plan.decensorFile) return plan
  try {
    if ((await fs.stat(plan.decensorFile)).isFile()) return plan
  } catch {
    // falls through: the file cannot be read
  }
  return { ...plan, decensor: 'off', decensorFile: null, notes: [...plan.notes, left('Decensor', 'the map file was not found')] }
}
