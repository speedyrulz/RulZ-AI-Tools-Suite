import { randomBytes } from 'node:crypto'
import { mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { QUANT_KEY_NAMES, type QuantKeyName, type QuantKeysStatus } from '@shared/quant'

export interface KeyEncryption {
  isEncryptionAvailable(): boolean
  encryptString(value: string): Buffer
  decryptString(value: Buffer): string
}

/** Values are encrypted individually; callers outside the main process receive only status. */
export class KeyStore {
  private readonly path: string
  constructor(userData: string, private readonly encryption: KeyEncryption) {
    this.path = join(userData, 'keys.json')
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

  status(): QuantKeysStatus {
    const values = this.read()
    return {
      encryptionAvailable: this.encryption.isEncryptionAvailable(),
      set: { VAST_API_KEY: !!values.VAST_API_KEY, HF_TOKEN: !!values.HF_TOKEN, CIVITAI_TOKEN: !!values.CIVITAI_TOKEN },
      sshKey: { exists: false, publicKey: null, fingerprint: null }
    }
  }

  get(name: QuantKeyName): string | null {
    if (!QUANT_KEY_NAMES.includes(name)) throw new Error('Unknown key name.')
    const value = this.read()[name]
    if (!value) return null
    if (!this.encryption.isEncryptionAvailable()) throw new Error('Encryption is unavailable.')
    try { return this.encryption.decryptString(Buffer.from(value, 'base64')) } catch { throw new Error('The key could not be decrypted.') }
  }

  set(name: QuantKeyName, value: string): QuantKeysStatus {
    return this.setMany({ [name]: value })
  }

  /** Stores (or with "" clears) several keys in one atomic write. */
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
