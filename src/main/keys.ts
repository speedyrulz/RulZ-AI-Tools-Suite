// The Keys section of Settings: the Hugging Face token, the vast.ai API key and the Civitai token, kept in the same
// plain files the Python apps read, so every app finds a key saved here. A port of the RulZ AI Trainer's
// apps/RulzTrainer/rulztrainer/app/keystores.py (the stores, their texts) and keyroutes.py's check_value.
//
// What nothing here ever does: log or put into a text a key's value; contact the network. Nothing returns a value
// either, except readVast, which is for the main process only (never reachable by IPC). Status reads a key file only to
// learn whether it holds any text, and drops the text at once. The home folder and the environment are given to
// createKeyStores (index.ts passes os.homedir() and process.env; tests a temporary folder and a plain object).

import { randomBytes } from 'node:crypto'
import * as nodeFs from 'node:fs/promises'
import path from 'node:path'
import type { KeyName, KeyResult, KeysStatus, KeyStatus } from '@shared/ipc'

export const KEY_NAMES: readonly KeyName[] = ['hf', 'vast', 'civitai']

export const TITLES: Record<KeyName, string> = {
  hf: 'Hugging Face token',
  vast: 'vast.ai API key',
  civitai: 'Civitai token'
}

/** The file functions the stores use (node:fs/promises; tests wrap or replace some). */
export type KeyFs = Pick<typeof nodeFs, 'realpath' | 'lstat' | 'stat' | 'readlink' | 'mkdir' | 'open' | 'rename' | 'unlink' | 'readFile' | 'chmod' | 'readdir'>

export interface KeyStoreDeps {
  /** The user's home folder. */
  home: string
  /** The environment the apps see. */
  env: Readonly<Record<string, string | undefined>>
  fs?: KeyFs
  /** The wait between rename attempts (tests pass one that doesn't wait). */
  sleep?: (ms: number) => Promise<void>
  /** File and folder modes exist (not on Windows, where the files live in the user's profile). */
  posix?: boolean
}

export interface KeyStores {
  /** Where each key comes from, never its value. Never throws. */
  status(): Promise<KeysStatus>
  /** Checks and saves a typed key. Never throws; no returned text holds the value. */
  save(name: unknown, value: unknown): Promise<KeyResult>
  /** Removes the saved key file. Never throws. */
  clear(name: unknown): Promise<KeyResult>
  /**
   * The vast.ai API key itself, for the main process' own calls to vast.ai (rentals.ts): from the first place that
   * status('vast') would name; null when there is none or it cannot be a key. MAIN PROCESS ONLY: no IPC handler may
   * call this or return what it gives. Never throws, never logs.
   */
  readVast(): Promise<string | null>
}

// ---------------------------------------------------------------- the typed value (keyroutes.check_value)

export const MAX_VALUE = 512
/** Printable ASCII without spaces: every one of these keys is. */
const PRINTABLE = /^[\x21-\x7e]+$/
/** A store's text holding the value (this long or longer) is never returned. */
const SECRET_MIN = 4

/** The trimmed value, or why it can't be a key (a fixed text, never the value). */
export function checkValue(value: unknown): { value: string } | { error: string } {
  if (typeof value !== 'string') return { error: 'The key is empty.' }
  const v = value.trim()
  if (!v) return { error: 'The key is empty.' }
  if (v.length > MAX_VALUE) return { error: `That is longer than any of these keys (${MAX_VALUE} characters at most).` }
  if (v.includes('\n') || v.includes('\r')) return { error: 'The key must be one line.' }
  if (!PRINTABLE.test(v)) return { error: 'The key may hold only letters, digits and punctuation (no spaces).' }
  return { value: v }
}

// ---------------------------------------------------------------- texts (keystores.py, webui.py, modellink.py)

export const LINK_NOTE = ' (It was a link: the link was removed, the file it pointed to is kept.)'
export const HF_ORG_REFUSAL = 'That is an organization token: use your personal access token.'
export const CIVITAI_FORMAT_REFUSAL =
  'That does not look like a Civitai API key (make one under Account settings > API keys on civitai.com).'
const CIVITAI_FORMAT = /^[A-Za-z0-9_-]{16,128}$/
export const VAST_OLD_NOTE =
  ' The old key file ~/.vast_api_key still holds a key, which the vastai CLI and the RulZ apps still use: delete that file to remove it too.'

const envRefusal = (name: KeyName, envName: string): string =>
  `The ${TITLES[name]} comes from ${envName} in the environment; it cannot be removed here. Remove that variable where it is set.`
const envStillUsed = (envName: string): string => ` ${envName} in the environment is still used instead of it.`
const saveFailed = (name: KeyName): string => `The ${TITLES[name]} could not be saved on this PC.`
const clearFailed = (name: KeyName): string => `The saved ${TITLES[name]} could not be removed.`
const readFailed = (name: KeyName): string => `The ${TITLES[name]} could not be read.`

// ---------------------------------------------------------------- files

const code = (e: unknown): string | undefined => (e as NodeJS.ErrnoException | null)?.code
const RENAME_RETRY = new Set(['EPERM', 'EBUSY', 'EACCES'])

/** Looks a name up in the given environment: exactly, else ignoring case (Windows' variables are). */
function lookup(env: KeyStoreDeps['env'], name: string): string | undefined {
  if (Object.prototype.hasOwnProperty.call(env, name)) return env[name]
  const lower = name.toLowerCase()
  const key = Object.keys(env).find((k) => k.toLowerCase() === lower)
  return key === undefined ? undefined : env[key]
}

/** Python's os.path.expanduser for `~` and `~/...` (with the given home). */
function expandUser(p: string, home: string): string {
  if (p === '~') return home
  if (p.startsWith('~/') || p.startsWith('~\\')) return path.join(home, p.slice(2))
  return p
}

/** Python's os.path.expandvars on Windows: %VAR%, ${VAR} and $VAR from the given environment; unknown ones stay. */
function expandVars(p: string, env: KeyStoreDeps['env']): string {
  return p.replace(/%([^%]+)%|\$\{([^}]+)\}|\$([A-Za-z0-9_-]+)/g, (whole, a?: string, b?: string, c?: string) => {
    const v = lookup(env, (a ?? b ?? c) as string)
    return v === undefined ? whole : v
  })
}

const expand = (p: string, home: string, env: KeyStoreDeps['env']): string => expandVars(expandUser(p, home), env)

/**
 * The token file huggingface_hub reads: HF_TOKEN_PATH, else <HF_HOME>/token, else
 * <XDG_CACHE_HOME or ~/.cache>/huggingface/token (with ~ and variables expanded, as the library does).
 */
export function hfTokenPath(home: string, env: KeyStoreDeps['env']): string {
  const tokenPath = env.HF_TOKEN_PATH
  if (tokenPath) return path.normalize(expand(tokenPath, home, env))
  const hfHome = env.HF_HOME || path.join(env.XDG_CACHE_HOME || '~/.cache', 'huggingface')
  return path.join(expand(hfHome, home, env), 'token')
}

export const vastCliFile = (home: string): string => path.join(home, '.config', 'vastai', 'vast_api_key')
export const vastOldFile = (home: string): string => path.join(home, '.vast_api_key')
export const civitaiFile = (home: string): string => path.join(home, '.rulztrainer', 'civitai_token.json')

/** The file a path names: a link's final target (also when that target doesn't exist yet), else the path itself. */
async function resolveTarget(fs: KeyFs, p: string): Promise<string> {
  for (let hops = 0; hops < 40; hops++) {
    try {
      return await fs.realpath(p)
    } catch (e) {
      if (code(e) !== 'ENOENT') throw e
    }
    let link: boolean
    try {
      link = (await fs.lstat(p)).isSymbolicLink()
    } catch (e) {
      if (code(e) === 'ENOENT') return p
      throw e
    }
    if (!link) return p
    p = path.resolve(path.dirname(p), await fs.readlink(p))
  }
  throw new Error('Too many links.')
}

async function exists(fs: KeyFs, p: string): Promise<boolean> {
  try {
    await fs.stat(p)
    return true
  } catch (e) {
    if (code(e) === 'ENOENT') return false
    throw e
  }
}

/**
 * keystores.write_secret: writes `text` whole. A new owner-only temporary file beside the target, then renamed over it
 * (retried while Windows holds the file), so no partial key file is ever left; the temporary file is always removed.
 * A key file that is a link is written through: the file it points to is replaced and the link stays. A folder is made
 * owner-only only when this call made it.
 */
async function writeSecret(deps: Required<Pick<KeyStoreDeps, 'fs' | 'sleep' | 'posix'>>, file: string, text: string): Promise<void> {
  const { fs, sleep, posix } = deps
  const target = await resolveTarget(fs, file)
  const dir = path.dirname(target)
  const missing: string[] = []
  for (let probe = dir; !(await exists(fs, probe)) && path.dirname(probe) !== probe; probe = path.dirname(probe)) {
    missing.push(probe)
  }
  await fs.mkdir(dir, { recursive: true })
  if (posix) for (const made of missing) await fs.chmod(made, 0o700).catch(() => undefined)
  const name = path.basename(target)
  await removeStaleTemps(deps, dir, name)
  const tmp = path.join(dir, `.${name}.${process.pid}-${randomBytes(4).toString('hex')}.tmp`)
  // (only a temporary file this call made is ever removed: not one whose `wx` open failed, which may be another's)
  let created = false
  let renamed = false
  try {
    const handle = await fs.open(tmp, 'wx', 0o600)
    created = true
    try {
      await handle.writeFile(text, 'utf8')
    } finally {
      await handle.close()
    }
    for (let attempt = 1; ; attempt++) {
      try {
        await fs.rename(tmp, target)
        renamed = true
        break
      } catch (e) {
        if (attempt >= 20 || !RENAME_RETRY.has(code(e) ?? '')) throw e
        await sleep(50)
      }
    }
    // (made 0o600 by open already; this only matters where a file system ignores that)
    if (posix) await fs.chmod(target, 0o600).catch(() => undefined)
  } finally {
    if (created && !renamed) await unlinkRetrying(deps, tmp)
  }
}

/** Removes a file, retried while Windows holds it (20 times, 50 ms apart, like the rename). Never throws. */
async function unlinkRetrying(deps: Required<Pick<KeyStoreDeps, 'fs' | 'sleep'>>, p: string): Promise<void> {
  for (let attempt = 1; ; attempt++) {
    try {
      await deps.fs.unlink(p)
      return
    } catch (e) {
      if (code(e) === 'ENOENT' || attempt >= 20 || !RENAME_RETRY.has(code(e) ?? '')) return
      await deps.sleep(50)
    }
  }
}

/**
 * Removes the temporary files an earlier save of this key file left when it was cut short (a crash, a power cut):
 * only names of exactly this module's (and keystores.write_secret's) form, `.<name>.<digits>-<8 hex>.tmp`, and only
 * plain files last changed more than STALE_TEMP_MS ago: a newer one may belong to a save running right now in another
 * program (the Python apps name theirs the same way). Never throws.
 */
async function removeStaleTemps(deps: Required<Pick<KeyStoreDeps, 'fs' | 'sleep'>>, dir: string, name: string): Promise<void> {
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const stale = new RegExp(`^\\.${escaped}\\.\\d+-[0-9a-f]{8}\\.tmp$`)
  let entries: string[]
  try {
    entries = await deps.fs.readdir(dir)
  } catch {
    return
  }
  for (const entry of entries) {
    if (!stale.test(entry)) continue
    const file = path.join(dir, entry)
    try {
      const st = await deps.fs.lstat(file)
      if (!st.isFile() || Date.now() - st.mtimeMs <= STALE_TEMP_MS) continue
    } catch {
      continue
    }
    await unlinkRetrying(deps, file)
  }
}

/** How old a leftover temporary file must be before a save removes it (10 minutes). */
export const STALE_TEMP_MS = 10 * 60 * 1000

/** Whether a key file holds anything but white space (the text is dropped at once). */
async function hasText(fs: KeyFs, p: string): Promise<boolean> {
  try {
    return (await fs.readFile(p, 'utf8')).trim().length > 0
  } catch {
    return false
  }
}

/** Removes the key file as given: a link itself, never the file it points to. What was removed, or null (nothing). */
async function removeFile(fs: KeyFs, p: string): Promise<'file' | 'link' | null> {
  let kind: 'file' | 'link'
  try {
    kind = (await fs.lstat(p)).isSymbolicLink() ? 'link' : 'file'
  } catch (e) {
    if (code(e) === 'ENOENT') return null
    throw e
  }
  try {
    await fs.unlink(p)
  } catch (e) {
    if (code(e) === 'ENOENT') return null
    throw e
  }
  return kind
}

/** Whether two paths name the same file (links followed; Windows paths compared without case). */
async function sameFile(fs: KeyFs, a: string, b: string): Promise<boolean> {
  const real = (p: string): Promise<string> => fs.realpath(p).catch(() => path.resolve(p))
  const [ra, rb] = await Promise.all([real(a), real(b)])
  return process.platform === 'win32' ? ra.toLowerCase() === rb.toLowerCase() : ra === rb
}

// ---------------------------------------------------------------- the stores

/** A refusal or answer of a store (its text never holds the value: see guardRefusal). */
class Refused extends Error {}

interface Store {
  status(): Promise<KeyStatus>
  save(value: string): Promise<string>
  clear(): Promise<string>
}

export function createKeyStores(deps: KeyStoreDeps): KeyStores {
  const { home, env } = deps
  const io = {
    fs: deps.fs ?? nodeFs,
    sleep: deps.sleep ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms))),
    posix: deps.posix ?? process.platform !== 'win32'
  }
  const fs = io.fs
  const nonBlank = (name: string): boolean => (env[name] ?? '').trim().length > 0

  const hf: Store = {
    async status() {
      const envName = ['HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'].find(nonBlank)
      if (envName) return { set: true, from: 'env', envName, line: `Hugging Face token: from ${envName}` }
      if (await hasText(fs, hfTokenPath(home, env))) return { set: true, from: 'saved', line: 'Hugging Face token: saved on this PC' }
      return { set: false, from: null, line: 'Hugging Face token: not set' }
    },
    async save(value) {
      if (value.startsWith('api_org')) throw new Refused(HF_ORG_REFUSAL)
      await writeSecret(io, hfTokenPath(home, env), value)
      const envName = ['HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'].find(nonBlank)
      return 'Hugging Face token saved on this PC (not checked online).' + (envName ? envStillUsed(envName) : '')
    },
    async clear() {
      const envName = ['HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'].find(nonBlank)
      if (envName) throw new Refused(envRefusal('hf', envName))
      const removed = await removeFile(fs, hfTokenPath(home, env))
      if (!removed) return 'No saved Hugging Face token to remove.'
      return 'Saved Hugging Face token removed.' + (removed === 'link' ? LINK_NOTE : '')
    }
  }

  const VAST_ENV = 'VAST_API_KEY'
  const vastWarning = async (): Promise<string | undefined> => {
    const xdg = env.XDG_CONFIG_HOME
    if (!xdg) return undefined
    const file = path.join(xdg, 'vastai', 'vast_api_key')
    if (!(await hasText(fs, file)) || (await sameFile(fs, file, vastCliFile(home)))) return undefined
    return (
      `XDG_CONFIG_HOME's key file (${file}) holds a key too: the Training Captioner, LLM Suite and Huggingface Manager read that file first, ` +
      'so they may use a different key.'
    )
  }
  const vast: Store = {
    async status() {
      // (with VAST_API_KEY set those apps use it before any file, so the warning would not be true)
      const warning = nonBlank(VAST_ENV) ? undefined : await vastWarning()
      const extra = warning ? { warning } : {}
      if (nonBlank(VAST_ENV)) return { set: true, from: 'env', envName: VAST_ENV, line: `vast.ai API key: from ${VAST_ENV}`, ...extra }
      if (await hasText(fs, vastCliFile(home)))
        return { set: true, from: 'saved', line: "vast.ai API key: saved on this PC (the vastai CLI's key file)", ...extra }
      if (await hasText(fs, vastOldFile(home)))
        return { set: true, from: 'old', line: 'vast.ai API key: saved on this PC (the old ~/.vast_api_key)', ...extra }
      return { set: false, from: null, line: 'vast.ai API key: not set', ...extra }
    },
    async save(value) {
      await writeSecret(io, vastCliFile(home), value)
      const message = "vast.ai API key saved on this PC (the vastai CLI's key file; not checked online)."
      if (nonBlank(VAST_ENV)) return message + envStillUsed(VAST_ENV)
      // (the same rule as status: a key file under XDG_CONFIG_HOME that those apps read first)
      const warning = await vastWarning()
      return warning ? `${message} ${warning}` : message
    },
    async clear() {
      if (nonBlank(VAST_ENV)) throw new Refused(envRefusal('vast', VAST_ENV))
      const removed = await removeFile(fs, vastCliFile(home))
      let message = removed
        ? 'Saved vast.ai API key removed: the vastai CLI and the other RulZ apps no longer have it.' + (removed === 'link' ? LINK_NOTE : '')
        : 'No saved vast.ai API key to remove.'
      if (await hasText(fs, vastOldFile(home))) message += VAST_OLD_NOTE
      return message
    }
  }

  const CIVITAI_ENV = 'CIVITAI_TOKEN'
  /** Whether the saved file holds a token: JSON with a non-blank string `token` (anything else counts as none). */
  const civitaiSaved = async (): Promise<boolean> => {
    try {
      const data: unknown = JSON.parse(await fs.readFile(civitaiFile(home), 'utf8'))
      if (!data || typeof data !== 'object' || Array.isArray(data)) return false
      const token = (data as { token?: unknown }).token
      return typeof token === 'string' && token.trim().length > 0
    } catch {
      return false
    }
  }
  const civitai: Store = {
    async status() {
      if (nonBlank(CIVITAI_ENV)) return { set: true, from: 'env', envName: CIVITAI_ENV, line: `Civitai token: from ${CIVITAI_ENV}` }
      if (await civitaiSaved()) return { set: true, from: 'saved', line: 'Civitai token: saved on this PC' }
      return { set: false, from: null, line: 'Civitai token: not set' }
    },
    async save(value) {
      if (!CIVITAI_FORMAT.test(value)) throw new Refused(CIVITAI_FORMAT_REFUSAL)
      await writeSecret(io, civitaiFile(home), JSON.stringify({ version: 1, token: value }, null, 1))
      return 'Civitai token saved on this PC.' + (nonBlank(CIVITAI_ENV) ? envStillUsed(CIVITAI_ENV) : '')
    },
    async clear() {
      if (nonBlank(CIVITAI_ENV)) throw new Refused(envRefusal('civitai', CIVITAI_ENV))
      const removed = await removeFile(fs, civitaiFile(home))
      if (!removed) return 'No saved Civitai token to remove.'
      return 'Saved Civitai token removed.' + (removed === 'link' ? LINK_NOTE : '')
    }
  }

  const stores: Record<KeyName, Store> = { hf, vast, civitai }
  const isName = (name: unknown): name is KeyName => name === 'hf' || name === 'vast' || name === 'civitai'

  /** Saves and removals run one after another, in call order. */
  let chain: Promise<unknown> = Promise.resolve()
  const queue = <T>(task: () => Promise<T>): Promise<T> => {
    const next = chain.catch(() => undefined).then(task)
    chain = next
    return next
  }

  return {
    async status() {
      const out = {} as KeysStatus
      for (const name of KEY_NAMES) {
        try {
          out[name] = await stores[name].status()
        } catch {
          out[name] = { set: false, from: null, line: readFailed(name) }
        }
      }
      return out
    },

    save(name, raw) {
      if (!isName(name)) return Promise.resolve({ ok: false, message: 'No such key.' })
      const checked = checkValue(raw)
      if ('error' in checked) return Promise.resolve({ ok: false, message: checked.error })
      const value = checked.value
      return queue(async (): Promise<KeyResult> => {
        try {
          const message = await stores[name].save(value)
          // (a text that quotes the value is never returned)
          return { ok: true, message: value.length >= SECRET_MIN && message.includes(value) ? `${TITLES[name]} saved on this PC.` : message }
        } catch (e) {
          if (e instanceof Refused) return { ok: false, message: e.message.includes(value) ? `The ${TITLES[name]} was refused.` : e.message }
          return { ok: false, message: saveFailed(name) }
        }
      })
    },

    clear(name) {
      if (!isName(name)) return Promise.resolve({ ok: false, message: 'No such key.' })
      return queue(async (): Promise<KeyResult> => {
        try {
          return { ok: true, message: await stores[name].clear() }
        } catch (e) {
          return { ok: false, message: e instanceof Refused ? e.message : clearFailed(name) }
        }
      })
    },

    async readVast() {
      const fileText = (p: string): Promise<string> => fs.readFile(p, 'utf8').catch(() => '')
      try {
        // The same order as vast.status(): the first place that holds any text decides, also when it holds no usable key.
        let text = env[VAST_ENV] ?? ''
        if (!text.trim()) text = await fileText(vastCliFile(home))
        if (!text.trim()) text = await fileText(vastOldFile(home))
        const checked = checkValue(text)
        return 'value' in checked ? checked.value : null
      } catch {
        return null
      }
    }
  }
}
