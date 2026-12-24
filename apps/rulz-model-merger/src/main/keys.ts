import { randomBytes } from 'node:crypto'
import { mkdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join, normalize } from 'node:path'
import { QUANT_KEY_NAMES, type QuantKeyName, type QuantKeySource, type QuantKeysStatus } from '@shared/quant'

export interface KeyEncryption {
  isEncryptionAvailable(): boolean
  encryptString(value: string): Buffer
  decryptString(value: Buffer): string
}

/** Where the fallback lookups look. Tests pass a temporary home and a plain object; the app passes nothing. */
export interface KeyStoreOptions {
  home?: string
  env?: Record<string, string | undefined>
}

/** What a key found in the environment or a file must be: trimmed printable ASCII without spaces, 4 to 512 characters (the
 *  Trainer's cap; under 4 the masker cannot hide it, so it counts as not set). A saved key keeps the app's own rule (setMany). */
const FALLBACK_FORMAT = /^[\x21-\x7e]{4,512}$/
export function fallbackFormatOk(value: string): boolean {
  return FALLBACK_FORMAT.test(value)
}

/** The environment variables that can hold each key, in the order they are read (the first one that is set wins). */
const ENV_NAMES: Record<QuantKeyName, string[]> = {
  VAST_API_KEY: ['VAST_API_KEY'],
  HF_TOKEN: ['HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'],
  CIVITAI_TOKEN: ['CIVITAI_TOKEN']
}

/** A key file is a few dozen characters; anything bigger is not one. */
const MAX_KEY_FILE_BYTES = 64 * 1024
/** What a file over the size limit reads as: text that can never pass the format check. */
const TOO_BIG = '<file too big>'

/** What one lookup found: the key in use (null = none), where it comes from, and whether the app's own saved key was
 *  skipped because it cannot be read (no encryption on this PC, it does not decrypt, or keys.json is damaged). */
export interface KeyReading {
  value: string | null
  from: QuantKeySource | null
  envVar: string | null
  appUnreadable: boolean
}

/** What keys.json holds: the encrypted values, or `damaged` when the file is not a key store any more. */
interface OwnKeys {
  values: Partial<Record<QuantKeyName, string>>
  damaged: boolean
}

type Fallback = { value: string; from: 'env'; envVar: string } | { value: string; from: 'pc'; envVar: null } | null

/** Python's os.path.expanduser for `~` and `~/...` (with the given home), as the suite launcher does it. */
function expandUser(p: string, home: string): string {
  if (p === '~') return home
  if (p.startsWith('~/') || p.startsWith('~\\')) return join(home, p.slice(2))
  return p
}

/**
 * Values are encrypted individually; callers outside the main process receive only status.
 *
 * A key is looked up in this order, and status(), get() and read() all use the one lookup (resolve), so they always agree:
 *  1. the app's own encrypted store (keys.json), when it can be read: a saved key that cannot be decrypted (or no
 *     encryption on this PC, or a damaged keys.json) is skipped and flagged as appUnreadable;
 *  2. the environment (HF_TOKEN, else HUGGING_FACE_HUB_TOKEN; VAST_API_KEY; CIVITAI_TOKEN): the first variable that is
 *     set decides, and one that fails the format check means not set (the files are not tried);
 *  3. the plain files the suite launcher and the other RulZ apps read and write (Hugging Face's token file, the vastai
 *     CLI's key files, ~/.rulztrainer/civitai_token.json): the first vast file that has any text decides.
 * A value from 2 or 3 must pass fallbackFormatOk. Writes only ever go to the app's own store.
 */
export class KeyStore {
  private readonly path: string
  private readonly home: string
  private readonly env: Record<string, string | undefined>
  constructor(userData: string, private readonly encryption: KeyEncryption, options: KeyStoreOptions = {}) {
    this.path = join(userData, 'keys.json')
    this.home = options.home ?? homedir()
    this.env = options.env ?? process.env
  }

  /** The saved (still encrypted) keys. A file that is there but holds no key store (empty or cut off, say after a power
   *  loss) reads as empty and `damaged`. Throws only when the file cannot be read at all (locked, no permission): it may
   *  be fine, so nothing may be written over it. */
  private readOwn(): OwnKeys {
    let text: string
    try {
      text = readFileSync(this.path, 'utf8')
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code === 'ENOENT') return { values: {}, damaged: false }
      throw new Error(`The encrypted key store could not be read (${this.path}): ${(e as Error).message}`)
    }
    let data: unknown = null
    try {
      data = JSON.parse(text)
    } catch {
      /* damaged */
    }
    if (!data || typeof data !== 'object' || Array.isArray(data)) return { values: {}, damaged: true }
    const values: OwnKeys['values'] = {}
    for (const name of QUANT_KEY_NAMES) {
      const value = (data as Record<string, unknown>)[name]
      if (typeof value === 'string' && value) values[name] = value
    }
    return { values, damaged: false }
  }

  // ---- the fallback lookups (environment, then the files on this PC) ----

  private envValue(name: string): string {
    return (this.env[name] ?? '').trim()
  }

  /** Looks a name up in the given environment: exactly, else ignoring case (Windows' variables are). */
  private envLookup(name: string): string | undefined {
    if (Object.prototype.hasOwnProperty.call(this.env, name)) return this.env[name]
    const lower = name.toLowerCase()
    const key = Object.keys(this.env).find((k) => k.toLowerCase() === lower)
    return key === undefined ? undefined : this.env[key]
  }

  /** Python's os.path.expandvars on Windows, in one pass: %VAR%, ${VAR} and $VAR (a name takes letters, digits, _ and -,
   *  so `$X-hf` is one name); unknown ones stay as written. The same as the suite launcher's. */
  private expandVars(p: string): string {
    return p.replace(/%([^%]+)%|\$\{([^}]+)\}|\$([A-Za-z0-9_-]+)/g, (whole, a?: string, b?: string, c?: string) => {
      const v = this.envLookup((a ?? b ?? c) as string)
      return v === undefined ? whole : v
    })
  }

  private expand(p: string): string {
    return this.expandVars(expandUser(p, this.home))
  }

  /** The token file huggingface_hub reads, as the launcher finds it: HF_TOKEN_PATH, else <HF_HOME>/token, else
   *  <XDG_CACHE_HOME or ~/.cache>/huggingface/token. */
  private hfTokenPath(): string {
    const tokenPath = this.env.HF_TOKEN_PATH
    if (tokenPath) return normalize(this.expand(tokenPath))
    const hfHome = this.env.HF_HOME || join(this.env.XDG_CACHE_HOME || '~/.cache', 'huggingface')
    return join(this.expand(hfHome), 'token')
  }

  /** A key file's trimmed text, or '' (no file, empty or unreadable). A file too big to be a key file does have text: it
   *  gives a value that fails the format check, so it decides (not set) like any other malformed file. */
  private fileText(path: string): string {
    try {
      if (statSync(path).size > MAX_KEY_FILE_BYTES) return TOO_BIG
      return readFileSync(path, 'utf8').trim()
    } catch {
      return ''
    }
  }

  /** The Civitai token in its JSON file: a non-blank string `token` of an object; anything else is none. */
  private civitaiFromFile(text: string): string {
    try {
      const data: unknown = JSON.parse(text)
      if (!data || typeof data !== 'object' || Array.isArray(data)) return ''
      const token = (data as Record<string, unknown>).token
      return typeof token === 'string' ? token.trim() : ''
    } catch {
      return ''
    }
  }

  /** The key from the environment or the PC files, never one that fails the format check. */
  private fallback(name: QuantKeyName): Fallback {
    const envVar = ENV_NAMES[name].find((n) => this.envValue(n))
    if (envVar) {
      const value = this.envValue(envVar)
      return fallbackFormatOk(value) ? { value, from: 'env', envVar } : null
    }
    let value = ''
    if (name === 'HF_TOKEN') {
      value = this.fileText(this.hfTokenPath())
    } else if (name === 'VAST_API_KEY') {
      // The first file that has any text decides (a bad one is not skipped for the next).
      for (const file of [join(this.home, '.config', 'vastai', 'vast_api_key'), join(this.home, '.vast_api_key')]) {
        value = this.fileText(file)
        if (value) break
      }
    } else {
      value = this.civitaiFromFile(this.fileText(join(this.home, '.rulztrainer', 'civitai_token.json')))
    }
    return value && fallbackFormatOk(value) ? { value, from: 'pc', envVar: null } : null
  }

  /** The one lookup behind status(), get() and read(). */
  private resolve(name: QuantKeyName, own: OwnKeys): KeyReading {
    // A damaged file may have held this key.
    let appUnreadable = own.damaged
    const blob = own.values[name]
    if (blob) {
      try {
        if (!this.encryption.isEncryptionAvailable()) throw new Error('unavailable')
        const value = this.encryption.decryptString(Buffer.from(blob, 'base64'))
        if (!value) throw new Error('empty')
        return { value, from: 'app', envVar: null, appUnreadable: false }
      } catch {
        appUnreadable = true
      }
    }
    const found = this.fallback(name)
    return { value: found?.value ?? null, from: found?.from ?? null, envVar: found?.envVar ?? null, appUnreadable }
  }

  status(): QuantKeysStatus {
    const own = this.readOwn()
    const set = {} as Record<QuantKeyName, boolean>
    const from = {} as Record<QuantKeyName, QuantKeySource | null>
    const envVar = {} as Record<QuantKeyName, string | null>
    const appUnreadable = {} as Record<QuantKeyName, boolean>
    for (const name of QUANT_KEY_NAMES) {
      const r = this.resolve(name, own)
      set[name] = r.value !== null
      from[name] = r.from
      envVar[name] = r.envVar
      appUnreadable[name] = r.appUnreadable
    }
    return { encryptionAvailable: this.encryption.isEncryptionAvailable(), set, from, envVar, appUnreadable, sshKey: { exists: false, publicKey: null, fingerprint: null } }
  }

  /** The key in use and where it comes from, from one lookup. Throws only when the own store file cannot be read at all (a damaged one is skipped). */
  read(name: QuantKeyName): KeyReading {
    if (!QUANT_KEY_NAMES.includes(name)) throw new Error('Unknown key name.')
    return this.resolve(name, this.readOwn())
  }

  get(name: QuantKeyName): string | null {
    return this.read(name).value
  }

  set(name: QuantKeyName, value: string): QuantKeysStatus {
    return this.setMany({ [name]: value })
  }

  /** Stores (or with "" clears) several keys in one atomic write. Only the app's own store is written. */
  private setMany(changes: Partial<Record<QuantKeyName, string>>): QuantKeysStatus {
    for (const [name, value] of Object.entries(changes)) {
      if (!QUANT_KEY_NAMES.includes(name as QuantKeyName) || typeof value !== 'string') throw new Error('Invalid key.')
      if (value.length > 4096 || /[\s\0]/.test(value)) throw new Error(`${name} must be one line without spaces.`)
      if (value.length > 0 && value.length < 16) {
        throw new Error(`${name} must be at least 16 characters. A vast.ai, Hugging Face or Civitai key is longer than that.`)
      }
    }
    // Encryption is needed to store a key, not to clear one.
    if (!this.encryption.isEncryptionAvailable() && Object.values(changes).some((v) => v)) {
      throw new Error('Encryption is unavailable on this PC, so no key was stored.')
    }
    const { values, damaged } = this.readOwn()
    for (const [name, value] of Object.entries(changes) as Array<[QuantKeyName, string]>) {
      if (value) values[name] = this.encryption.encryptString(value).toString('base64')
      else delete values[name]
    }
    mkdirSync(dirname(this.path), { recursive: true })
    // The damaged file is kept under another name. When that fails, nothing is written.
    if (damaged) renameSync(this.path, `${this.path.replace(/\.json$/, '')}.damaged-${Date.now()}.json`)
    const temporary = `${this.path}.${randomBytes(8).toString('hex')}.tmp`
    try {
      writeFileSync(temporary, JSON.stringify(values), { encoding: 'utf8', mode: 0o600, flag: 'wx' })
      renameSync(temporary, this.path)
    } finally {
      try { unlinkSync(temporary) } catch { /* already renamed */ }
    }
    return this.status()
  }

  /** KEY=VALUE lines as mqo's config.py reads them (optional "export ", quotes stripped); only the three names, and
   *  only non-empty values (an empty line in the file never clears a stored key). Returns the names found. */
  importEnv(text: string): { status: QuantKeysStatus; found: QuantKeyName[] } {
    if (typeof text !== 'string') throw new Error('Invalid environment file.')
    const changes: Partial<Record<QuantKeyName, string>> = {}
    for (const raw of text.split(/\r?\n/)) {
      let line = raw.trim()
      if (line.startsWith('export ')) line = line.slice(7).trimStart()
      const i = line.indexOf('=')
      if (i < 0) continue
      const name = line.slice(0, i).trim() as QuantKeyName
      if (!QUANT_KEY_NAMES.includes(name)) continue
      const value = line.slice(i + 1).trim().replace(/^["']+|["']+$/g, '')
      if (value) changes[name] = value
    }
    const found = Object.keys(changes) as QuantKeyName[]
    return { status: found.length ? this.setMany(changes) : this.status(), found }
  }
}
