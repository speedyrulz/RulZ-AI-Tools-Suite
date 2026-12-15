import { randomBytes } from 'node:crypto'
import { mkdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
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

/** The same format rule a saved key must pass: one line, no spaces, 16 to 4096 characters. */
export function keyFormatOk(value: string): boolean {
  return value.length >= 16 && value.length <= 4096 && !/[\s\0]/.test(value)
}

/** The environment variables that can hold each key, in the order they are read. */
const ENV_NAMES: Record<QuantKeyName, string[]> = {
  VAST_API_KEY: ['VAST_API_KEY'],
  HF_TOKEN: ['HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'],
  CIVITAI_TOKEN: ['CIVITAI_TOKEN']
}

/** A key file is a few dozen characters; anything bigger is not one. */
const MAX_KEY_FILE_BYTES = 64 * 1024

const BOM_AT_START = new RegExp(`^${String.fromCharCode(0xfeff)}`)

type Located =
  | { from: 'app'; blob: string }
  | { from: 'env'; value: string; envVar: string }
  | { from: 'pc'; value: string }

/**
 * Values are encrypted individually; callers outside the main process receive only status.
 *
 * A key is looked up in this order, and status() and get() both use the one lookup (locate), so they always agree:
 *  1. the app's own encrypted store (keys.json);
 *  2. the environment (HF_TOKEN, then HUGGING_FACE_HUB_TOKEN; VAST_API_KEY; CIVITAI_TOKEN);
 *  3. the plain files the suite launcher and the other RulZ apps read and write (Hugging Face's token file, the vastai
 *     CLI's key files, ~/.rulztrainer/civitai_token.json).
 * A value from 2 or 3 must pass the same format check as a saved key; one that fails counts as not set. Writes only ever
 * go to the app's own store.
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

  private read(): Partial<Record<QuantKeyName, string>> {
    try {
      const data: unknown = JSON.parse(readFileSync(this.path, 'utf8'))
      if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error()
      const result: Partial<Record<QuantKeyName, string>> = {}
      for (const name of QUANT_KEY_NAMES) {
        const value = (data as Record<string, unknown>)[name]
        if (typeof value === 'string' && value) result[name] = value
      }
      return result
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code === 'ENOENT') return {}
      throw new Error('The encrypted key store could not be read.')
    }
  }

  // ---- the fallback lookups (environment, then the files on this PC) ----

  private envValue(name: string): string {
    return (this.env[name] ?? '').trim()
  }

  /** An environment variable by name, ignoring case (Windows names are not case-sensitive). */
  private envLookup(name: string): string | undefined {
    if (this.env[name] !== undefined) return this.env[name]
    const wanted = name.toLowerCase()
    for (const [k, v] of Object.entries(this.env)) if (k.toLowerCase() === wanted) return v
    return undefined
  }

  /** "~" and %VAR% / $VAR / ${VAR} in a configured path; a variable that is not set is left as written. */
  private expand(path: string): string {
    let p = path
    if (p === '~' || p.startsWith('~/') || p.startsWith('~\\')) p = this.home + p.slice(1)
    p = p.replace(/%([^%]+)%/g, (all, v: string) => this.envLookup(v) ?? all)
    p = p.replace(/\$\{(\w+)\}|\$(\w+)/g, (all, a?: string, b?: string) => this.envLookup((a ?? b) as string) ?? all)
    return resolve(p)
  }

  private fileText(path: string): string | null {
    try {
      if (statSync(path).size > MAX_KEY_FILE_BYTES) return null
      return readFileSync(path, 'utf8').replace(BOM_AT_START, '').trim()
    } catch {
      return null
    }
  }

  /** huggingface_hub's own rule: HF_TOKEN_PATH, else <HF_HOME>/token, else <XDG_CACHE_HOME or ~/.cache>/huggingface/token. */
  private hfTokenPath(): string {
    const direct = this.envValue('HF_TOKEN_PATH')
    if (direct) return this.expand(direct)
    const hfHome = this.envValue('HF_HOME')
    if (hfHome) return join(this.expand(hfHome), 'token')
    const cache = this.envValue('XDG_CACHE_HOME')
    return join(this.expand(cache || join('~', '.cache')), 'huggingface', 'token')
  }

  /** The files that can hold a key, in the order they are read. */
  private keyFiles(name: QuantKeyName): string[] {
    if (name === 'HF_TOKEN') return [this.hfTokenPath()]
    if (name === 'VAST_API_KEY') return [join(this.home, '.config', 'vastai', 'vast_api_key'), join(this.home, '.vast_api_key')]
    return [join(this.home, '.rulztrainer', 'civitai_token.json')]
  }

  /** The key a file holds, or null (no file, empty, unreadable, or not shaped like the file for that key). */
  private fileValue(name: QuantKeyName, path: string): string | null {
    const text = this.fileText(path)
    if (!text) return null
    if (name !== 'CIVITAI_TOKEN') return text
    try {
      const data: unknown = JSON.parse(text)
      if (!data || typeof data !== 'object' || Array.isArray(data)) return null
      const token = (data as Record<string, unknown>).token
      return typeof token === 'string' && token.trim() ? token.trim() : null
    } catch {
      return null
    }
  }

  /** The one lookup behind status() and get(): which source gives this key, never a value that fails the format check. */
  private locate(name: QuantKeyName, own: Partial<Record<QuantKeyName, string>>): Located | null {
    const blob = own[name]
    if (blob) return { from: 'app', blob }
    for (const envVar of ENV_NAMES[name]) {
      const value = this.envValue(envVar)
      if (value && keyFormatOk(value)) return { from: 'env', value, envVar }
    }
    for (const file of this.keyFiles(name)) {
      const value = this.fileValue(name, file)
      if (value && keyFormatOk(value)) return { from: 'pc', value }
    }
    return null
  }

  status(): QuantKeysStatus {
    const own = this.read()
    const set = {} as Record<QuantKeyName, boolean>
    const from = {} as Record<QuantKeyName, QuantKeySource | null>
    const envVar = {} as Record<QuantKeyName, string | null>
    for (const name of QUANT_KEY_NAMES) {
      const found = this.locate(name, own)
      set[name] = found !== null
      from[name] = found?.from ?? null
      envVar[name] = found?.from === 'env' ? found.envVar : null
    }
    return { encryptionAvailable: this.encryption.isEncryptionAvailable(), set, from, envVar, sshKey: { exists: false, publicKey: null, fingerprint: null } }
  }

  get(name: QuantKeyName): string | null {
    if (!QUANT_KEY_NAMES.includes(name)) throw new Error('Unknown key name.')
    const found = this.locate(name, this.read())
    if (!found) return null
    if (found.from !== 'app') return found.value
    if (!this.encryption.isEncryptionAvailable()) throw new Error('Encryption is unavailable.')
    try { return this.encryption.decryptString(Buffer.from(found.blob, 'base64')) } catch { throw new Error('The key could not be decrypted.') }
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
    if (!this.encryption.isEncryptionAvailable()) throw new Error('Encryption is unavailable on this PC, so no key was stored.')
    const values = this.read()
    for (const [name, value] of Object.entries(changes) as Array<[QuantKeyName, string]>) {
      if (value) values[name] = this.encryption.encryptString(value).toString('base64')
      else delete values[name]
    }
    mkdirSync(dirname(this.path), { recursive: true })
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
