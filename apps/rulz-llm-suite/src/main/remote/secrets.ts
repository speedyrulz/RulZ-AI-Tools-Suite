// The vast.ai key and the Hugging Face token (docs/vast-design.md, section 3). A key typed in the app is kept encrypted
// (Electron safeStorage in production); without encryption it is refused, never written as text.
import { promises as fs } from 'node:fs'
import type { Secrets } from './contract'

export interface SecretsDeps {
  /** Electron's safeStorage in production. */
  available: () => boolean
  encrypt: (plain: string) => Buffer
  decrypt: (data: Buffer) => string
  /** The text of a file, or null when it does not exist. Throws when it exists but cannot be read (readTextFile in production). */
  readFile: (path: string) => Promise<string | null>
  /** Writes JSON atomically (writeJsonAtomic in production). */
  writeFile: (path: string, data: unknown) => Promise<void>
  env: Record<string, string | undefined>
  homedir: string
  join: (...parts: string[]) => string
  /** remote-secrets.json */
  filePath: string
}

type Kind = 'vast' | 'hf'
const MIN_SCRUB_LENGTH = 8
const READ_TRIES = 6

/** Whether a key can be sent in a request header. With a line break or another odd character the request fails, quoting the key. */
export const isSendable = (key: string): boolean => /^[\x21-\x7e]+$/.test(key)

export const BAD_HF_TOKEN = 'The Hugging Face token has characters that are not allowed, such as a line break or a space. Set it again on the vast.ai page.'

/** The Authorization header for Hugging Face; throws a sentence without the token when it cannot be sent. */
export function hfBearer(token: string): string {
  if (!isSendable(token)) throw new Error(BAD_HF_TOKEN)
  return `Bearer ${token}`
}

/** The text of a file; null only when there is none, so a locked file is never taken for a missing one. */
export async function readTextFile(path: string): Promise<string | null> {
  try {
    return await fs.readFile(path, 'utf8')
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code
    if (code === 'ENOENT' || code === 'ENOTDIR') return null
    throw err
  }
}

export class SecretStore implements Secrets {
  /** Every secret value seen, so scrub() can remove it from log lines. */
  private readonly known = new Set<string>()
  /** The last save; the next one waits for it, since each reads the file and writes it back. */
  private saving: Promise<void> = Promise.resolve()

  constructor(private readonly deps: SecretsDeps) {}

  /** remote-secrets.json, tried again while another program (antivirus, backup) has it open for a moment. */
  private async readOwn(): Promise<string | null> {
    for (let attempt = 1; ; attempt++) {
      try {
        return (await this.deps.readFile(this.deps.filePath))?.replace(/^\uFEFF/, '') ?? null
      } catch (err) {
        if (attempt >= READ_TRIES) throw err
        await new Promise((r) => setTimeout(r, 50 * attempt))
      }
    }
  }

  /** `vastProblem`: why a vast.ai key that is (or may be) saved cannot be used. */
  private async readSaved(): Promise<{ keys: Partial<Record<Kind, string>>; vastProblem: string | null }> {
    const keys: Partial<Record<Kind, string>> = {}
    let vastProblem: string | null = null
    let text: string | null
    try {
      text = await this.readOwn()
    } catch {
      return { keys, vastProblem: `The saved vast.ai API key could not be read, maybe because another program has ${this.deps.filePath} open. No other key is used in its place. Try again in a moment.` }
    }
    // An empty file is a damaged one: a key was saved in it.
    if (text === null) return { keys, vastProblem }
    try {
      const raw = JSON.parse(text) as Record<string, unknown>
      for (const k of ['vast', 'hf'] as const) {
        const b64 = raw?.[k]
        if (typeof b64 !== 'string' || !b64) continue
        try {
          const plain = this.deps.decrypt(Buffer.from(b64, 'base64')).trim()
          if (plain) keys[k] = plain
        } catch {
          // Encrypted under another login or machine.
          if (k === 'vast') vastProblem = 'The saved vast.ai API key could not be decrypted: it was saved under another Windows login or on another PC. Paste it again on the vast.ai page, or choose Forget saved.'
        }
      }
    } catch {
      vastProblem = `The file with the saved vast.ai API key (${this.deps.filePath}) is damaged. Paste the key again on the vast.ai page, or choose Forget saved.`
    }
    return { keys, vastProblem }
  }

  private async readTrimmed(path: string): Promise<string | null> {
    const t = (await this.deps.readFile(path).catch(() => null))?.trim()
    return t ? t : null
  }

  private remember(value: string | undefined | null): void {
    if (value && value.length >= MIN_SCRUB_LENGTH) this.known.add(value)
  }

  /** Candidates in priority order; every value found is remembered for scrub(). */
  private async lookup(kind: Kind): Promise<{ value: string; source: string } | null> {
    const { env, homedir, join } = this.deps
    const found: { value: string; source: string }[] = []
    const add = (value: string | null | undefined, source: string): void => {
      const v = value?.trim()
      if (!v) return
      this.remember(v)
      found.push({ value: v, source })
    }
    const saved = await this.readSaved()
    // A key from elsewhere may belong to another account, where the rentals made with the saved one look destroyed.
    if (kind === 'vast' && saved.vastProblem) throw new Error(saved.vastProblem)
    add(saved.keys[kind], 'saved in this app')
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

  private save(kind: Kind, value: string): Promise<void> {
    const run = this.saving.then(() => this.saveNow(kind, value))
    this.saving = run.catch(() => undefined)
    return run
  }

  private async saveNow(kind: Kind, value: string): Promise<void> {
    const v = value.trim()
    if (v && !isSendable(v)) {
      this.remember(v)
      throw new Error(`The ${kind === 'vast' ? 'vast.ai API key' : 'Hugging Face token'} has characters that are not allowed, such as a line break, a space or "…". Copy the whole key again.`)
    }
    const file: Record<string, string> = {}
    // Keep the other secret's ciphertext as it is on disk.
    const text = await this.readOwn().catch(() => {
      throw new Error(`The saved keys (${this.deps.filePath}) could not be read, so nothing was changed. Close other programs that have the file open, then try again.`)
    })
    if (text) {
      try {
        const raw = JSON.parse(text) as Record<string, unknown>
        for (const k of ['vast', 'hf']) if (typeof raw[k] === 'string' && raw[k]) file[k] = raw[k] as string
      } catch {
        // An unreadable file is replaced.
      }
    }
    if (v) {
      if (!this.deps.available()) {
        throw new Error('This PC cannot encrypt the key for saving. Set it as an environment variable instead (VAST_API_KEY or HF_TOKEN).')
      }
      this.remember(v)
      file[kind] = this.deps.encrypt(v).toString('base64')
    } else {
      delete file[kind]
    }
    await this.deps.writeFile(this.deps.filePath, file)
  }

  setVastKey(value: string): Promise<void> {
    return this.save('vast', value)
  }
  setHfToken(value: string): Promise<void> {
    return this.save('hf', value)
  }

  scrub(text: string): string {
    let out = text
    // Longest first, so a secret that contains another is removed whole.
    for (const s of [...this.known].sort((a, b) => b.length - a.length)) out = out.split(s).join('***')
    return out
  }
}
