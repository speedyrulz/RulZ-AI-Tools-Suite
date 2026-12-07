// The optional GitHub token from Settings: kept in github-token.json, encrypted with Windows' DPAPI (Electron's
// safeStorage, tied to the Windows account), never in settings.json, and never handed to the window or written to a log.

import { rm } from 'node:fs/promises'
import type { GitHubTokenStatus } from '@shared/ipc'
import { readLocked, writeJson } from './store'

/** What encrypts the token on disk: Electron's safeStorage in the launcher, a stand-in in tests. */
export interface Cipher {
  isEncryptionAvailable(): boolean
  encryptString(s: string): Buffer
  decryptString(b: Buffer): string
}

export const NO_ENCRYPTION = "Windows encryption isn't available, so the token can't be stored safely. It was not saved."
export const TOKEN_REJECTED = "GitHub didn't accept this token. Check you copied all of it and that it hasn't expired."

const MAX_LENGTH = 255

/**
 * The token as it will be sent (trimmed), or why it can't be one. Only printable ASCII is allowed: anything else can't go
 * in a header, and a space or line break inside means more than the token was pasted. Prefixes aren't checked: classic
 * (ghp_), fine-grained (github_pat_) and OAuth (gho_) tokens all work.
 */
export function checkTokenFormat(raw: string): { token: string } | { error: string } {
  const token = typeof raw === 'string' ? raw.trim() : ''
  if (!token) return { error: 'Paste a token first.' }
  let printable = token.length <= MAX_LENGTH
  for (let i = 0; printable && i < token.length; i++) {
    const c = token.charCodeAt(i)
    printable = c >= 0x21 && c <= 0x7e
  }
  if (!printable) return { error: "That doesn't look like a GitHub token: it has spaces or unusual characters." }
  return { token }
}

/** github-token.json: `{ "version": 1, "encrypted": "<base64>" }`. */
export class GitHubTokenStore {
  /** Saves and removals run one after another, in call order. */
  private chain: Promise<void> = Promise.resolve()

  constructor(
    private readonly file: string,
    private readonly cipher: Cipher
  ) {}

  /**
   * The saved token. A missing file is no token; a file that can't be read (locked, damaged, saved under another
   * Windows account or on another PC) is no token too, with `unreadable` set so Settings can ask for it again.
   * Never throws.
   */
  async load(): Promise<{ token: string | null; unreadable: boolean }> {
    let text: string
    try {
      text = await readLocked(this.file)
    } catch (e) {
      return { token: null, unreadable: (e as NodeJS.ErrnoException).code !== 'ENOENT' }
    }
    try {
      const data: unknown = JSON.parse(text)
      if (!data || typeof data !== 'object' || Array.isArray(data)) return { token: null, unreadable: true }
      const { version, encrypted } = data as { version?: unknown; encrypted?: unknown }
      if (version !== 1 || typeof encrypted !== 'string' || !encrypted) return { token: null, unreadable: true }
      const checked = checkTokenFormat(this.cipher.decryptString(Buffer.from(encrypted, 'base64')))
      return 'token' in checked ? { token: checked.token, unreadable: false } : { token: null, unreadable: true }
    } catch {
      return { token: null, unreadable: true }
    }
  }

  /** Encrypts and saves the token (atomically). Without Windows encryption nothing is written. */
  save(token: string): Promise<void> {
    return this.queue(async () => {
      if (!this.cipher.isEncryptionAvailable()) throw new Error(NO_ENCRYPTION)
      const encrypted = this.cipher.encryptString(token).toString('base64')
      await writeJson(this.file, { version: 1, encrypted })
    })
  }

  /** Deletes the saved token; fine when there is none. */
  clear(): Promise<void> {
    return this.queue(() => rm(this.file, { force: true }))
  }

  private queue(task: () => Promise<void>): Promise<void> {
    const next = this.chain.catch(() => undefined).then(task)
    this.chain = next
    return next
  }
}

/** What GitHubTokenSettings works with: the launcher passes safeStorage's check and github.ts's functions. */
export interface TokenSettingsDeps {
  store: Pick<GitHubTokenStore, 'load' | 'save' | 'clear'>
  isEncryptionAvailable(): boolean
  checkToken(candidate: string): Promise<'ok' | 'rejected' | 'unreachable'>
  setToken(t: string | null): void
  tokenState(): { active: boolean; rejected: boolean }
}

/**
 * The token setting behind Settings' GitHub section (the github:* IPC channels). Each change runs whole (format check,
 * encryption check, GitHub's check, file, token in use) and one at a time, in call order: a slow Save can't finish after
 * a later Remove or Save and bring its token back. Statuses and errors never hold the token.
 */
export class GitHubTokenSettings {
  private saved = false
  private unreadable = false
  private chain: Promise<unknown> = Promise.resolve()

  constructor(private readonly deps: TokenSettingsDeps) {}

  /** At start-up, before anything asks GitHub: the saved token goes into use. */
  async load(): Promise<void> {
    const loaded = await this.deps.store.load()
    this.deps.setToken(loaded.token)
    this.saved = loaded.token !== null
    this.unreadable = loaded.unreadable
  }

  status(): GitHubTokenStatus {
    return { saved: this.saved, rejected: this.deps.tokenState().rejected, unreadable: this.unreadable }
  }

  /** Checks `raw` with GitHub and saves it, or with null removes the saved token. Throws when it can't be used. */
  set(raw: string | null): Promise<GitHubTokenStatus> {
    const next = this.chain.catch(() => undefined).then(() => this.apply(raw))
    this.chain = next
    return next
  }

  private async apply(raw: string | null): Promise<GitHubTokenStatus> {
    if (raw === null) {
      await this.deps.store.clear()
      this.deps.setToken(null)
      this.saved = false
      this.unreadable = false
      return this.status()
    }
    const checked = checkTokenFormat(raw)
    if ('error' in checked) throw new Error(checked.error)
    // Before asking GitHub: a token that can't be stored safely isn't sent anywhere.
    if (!this.deps.isEncryptionAvailable()) throw new Error(NO_ENCRYPTION)
    const answer = await this.deps.checkToken(checked.token)
    if (answer === 'rejected') throw new Error(TOKEN_REJECTED)
    await this.deps.store.save(checked.token)
    this.deps.setToken(checked.token)
    this.saved = true
    this.unreadable = false
    return answer === 'unreachable' ? { ...this.status(), unchecked: true } : this.status()
  }
}
