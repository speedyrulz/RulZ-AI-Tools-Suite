// The vast.ai key and the Hugging Face token. A key typed in the app is kept encrypted (Electron's safeStorage); without
// encryption it is refused, never written as text. Main process only: the window gets state(), two booleans.
// Ported from apps/rulz-llm-suite/src/main/remote/secrets.ts (last changed in f74a3056). Different from the source: a file
// name of Studio's own, the parts for production are in here (storedSecrets), and what safeStorage says when it fails is
// not repeated.
import { randomBytes } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'
import type { RentalSecretsState } from '@shared/rental'

/** In Studio's user data folder. */
export const SECRETS_FILE_NAME = 'rental-secrets.json'

export interface SecretsDeps {
  /** Electron's safeStorage in production. */
  available: () => boolean
  encrypt: (plain: string) => Buffer
  decrypt: (data: Buffer) => string
  /** The text of a file, or null when it does not exist or cannot be read. */
  readFile: (path: string) => Promise<string | null>
  /** Writes JSON atomically. */
  writeFile: (path: string, data: unknown) => Promise<void>
  env: Record<string, string | undefined>
  homedir: string
  join: (...parts: string[]) => string
  /** <userData>/rental-secrets.json */
  filePath: string
}

type Kind = 'vast' | 'hf'
const MIN_SCRUB_LENGTH = 8

/** What the rental code needs of the store. `source` says where a value was found; like the value it stays in the main process. */
export interface Secrets {
  vastKey(): Promise<{ value: string; source: string } | null>
  hfToken(): Promise<{ value: string; source: string } | null>
  setVastKey(value: string): Promise<void>
  setHfToken(value: string): Promise<void>
  /** What the window may know. */
  state(): Promise<RentalSecretsState>
  /** Replaces every known secret in `text` with ***. */
  scrub(text: string): string
}

export class SecretStore implements Secrets {
  /** Every secret value seen, so scrub() can remove it from log lines. Truly private: printing the store must not show it. */
  readonly #known = new Set<string>()

  /** Private as well: it holds the environment, with the keys that are set there. */
  readonly #deps: SecretsDeps
  #saving: Promise<void> = Promise.resolve()

  constructor(deps: SecretsDeps) {
    this.#deps = deps
  }

  private async readSaved(): Promise<Partial<Record<Kind, string>>> {
    const text = await this.#deps.readFile(this.#deps.filePath)
    if (!text) return {}
    try {
      const raw = JSON.parse(text.charCodeAt(0) === 0xfeff ? text.slice(1) : text) as Record<string, unknown>
      const out: Partial<Record<Kind, string>> = {}
      for (const k of ['vast', 'hf'] as const) {
        const b64 = raw?.[k]
        if (typeof b64 !== 'string' || !b64) continue
        try {
          const plain = this.#deps.decrypt(Buffer.from(b64, 'base64')).trim()
          if (plain) out[k] = plain
        } catch {
          // Encrypted under another login or machine: same as not saved.
        }
      }
      return out
    } catch {
      return {}
    }
  }

  private async readTrimmed(path: string): Promise<string | null> {
    const t = (await this.#deps.readFile(path))?.trim()
    return t ? t : null
  }

  private remember(value: string | undefined | null): void {
    if (value && value.length >= MIN_SCRUB_LENGTH) this.#known.add(value)
  }

  /** Candidates in priority order; every value found is remembered for scrub(). */
  private async lookup(kind: Kind): Promise<{ value: string; source: string } | null> {
    const { env, homedir, join } = this.#deps
    const found: { value: string; source: string }[] = []
    const add = (value: string | null | undefined, source: string): void => {
      const v = value?.trim()
      if (!v) return
      this.remember(v)
      found.push({ value: v, source })
    }
    add((await this.readSaved())[kind], 'saved in this app')
    if (kind === 'vast') {
      add(env.VAST_API_KEY, 'VAST_API_KEY environment variable')
      const files: string[] = []
      if (env.XDG_CONFIG_HOME) files.push(join(env.XDG_CONFIG_HOME, 'vastai', 'vast_api_key'))
      files.push(join(homedir, '.config', 'vastai', 'vast_api_key'), join(homedir, '.vast_api_key'))
      for (const f of files) add(await this.readTrimmed(f), `vastai CLI (${f})`)
    } else {
      add(env.HF_TOKEN, 'HF_TOKEN environment variable')
      const files: string[] = []
      if (env.HF_HOME) files.push(join(env.HF_HOME, 'token'))
      files.push(join(homedir, '.cache', 'huggingface', 'token'))
      for (const f of files) add(await this.readTrimmed(f), `Hugging Face CLI (${f})`)
    }
    return found[0] ?? null
  }

  vastKey(): Promise<{ value: string; source: string } | null> {
    return this.lookup('vast')
  }
  hfToken(): Promise<{ value: string; source: string } | null> {
    return this.lookup('hf')
  }

  /** One after the other: each save reads the file to keep the other secret. */
  private save(kind: Kind, value: string): Promise<void> {
    const run = this.#saving.then(() => this.saveNow(kind, value))
    this.#saving = run.catch(() => undefined)
    return run
  }

  private async saveNow(kind: Kind, value: string): Promise<void> {
    const v = value.trim()
    const file: Record<string, string> = {}
    // Keep the other secret's ciphertext as it is on disk.
    const text = await this.#deps.readFile(this.#deps.filePath)
    if (text) {
      try {
        const raw = JSON.parse(text) as Record<string, unknown>
        for (const k of ['vast', 'hf']) if (typeof raw[k] === 'string' && raw[k]) file[k] = raw[k] as string
      } catch {
        // An unreadable file is replaced.
      }
    }
    if (v) {
      if (!this.#deps.available()) {
        throw new Error('This PC cannot encrypt the key for saving. Set it as an environment variable instead (VAST_API_KEY or HF_TOKEN).')
      }
      this.remember(v)
      try {
        file[kind] = this.#deps.encrypt(v).toString('base64')
      } catch {
        // The reason could repeat what was to be encrypted.
        throw new Error('This PC could not encrypt the key, so it was not saved.')
      }
    } else {
      delete file[kind]
    }
    await this.#deps.writeFile(this.#deps.filePath, file)
  }

  setVastKey(value: string): Promise<void> {
    return this.save('vast', value)
  }
  setHfToken(value: string): Promise<void> {
    return this.save('hf', value)
  }

  async state(): Promise<RentalSecretsState> {
    const [vast, hf] = await Promise.all([this.vastKey(), this.hfToken()])
    return { vastKeySet: vast !== null, hfTokenSet: hf !== null }
  }

  scrub(text: string): string {
    let out = text
    // Longest first, so a secret that contains another is removed whole.
    for (const s of [...this.#known].sort((a, b) => b.length - a.length)) out = out.split(s).join('***')
    return out
  }
}

/** The part of Electron's safeStorage that is used; handed in, so this file runs without Electron. */
export interface SafeStorageLike {
  isEncryptionAvailable(): boolean
  encryptString(plain: string): Buffer
  decryptString(data: Buffer): string
}

async function writeAtomic(path: string, data: unknown): Promise<void> {
  await fs.mkdir(dirname(path), { recursive: true })
  const tmp = `${path}.tmp-${process.pid}-${randomBytes(4).toString('hex')}`
  try {
    await fs.writeFile(tmp, `${JSON.stringify(data, null, 2)}\n`, { encoding: 'utf8', mode: 0o600 })
    await fs.rename(tmp, path)
  } catch (e) {
    await fs.rm(tmp, { force: true }).catch(() => undefined)
    throw e
  }
}

/** The store as the app uses it: <userDataDir>/rental-secrets.json, encrypted with Electron's safeStorage. */
export function storedSecrets(
  safeStorage: SafeStorageLike,
  userDataDir: string,
  from: { env?: Record<string, string | undefined>; homedir?: string } = {}
): SecretStore {
  return new SecretStore({
    available: () => safeStorage.isEncryptionAvailable(),
    encrypt: (p) => safeStorage.encryptString(p),
    decrypt: (d) => safeStorage.decryptString(d),
    readFile: (p) => fs.readFile(p, 'utf8').catch(() => null),
    writeFile: writeAtomic,
    env: from.env ?? process.env,
    homedir: from.homedir ?? homedir(),
    join,
    filePath: join(userDataDir, SECRETS_FILE_NAME)
  })
}
