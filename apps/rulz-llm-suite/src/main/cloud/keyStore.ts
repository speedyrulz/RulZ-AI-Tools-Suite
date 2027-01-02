// The OpenRouter key: its own encrypted file (cloud-secrets.json). No environment variable and no other file is read: a key
// found elsewhere must not start spending (docs/cloud-design.md, section 11).
import { promises as fs } from 'node:fs'
import { writeJsonAtomic } from '../util/jsonFile'

export interface KeyStoreDeps {
  path: string
  safeStorage: { isEncryptionAvailable(): boolean; encryptString(text: string): Buffer; decryptString(data: Buffer): string }
  write?: (path: string, data: unknown) => Promise<void>
}

const MIN_SCRUB_LENGTH = 6
const READ_TRIES = 6
/** OpenRouter keys look like this: removed from any text even when the store never saw them. */
const KEY_SHAPE = /sk-or-[A-Za-z0-9_-]{6,}/g

export class CloudKeyStore {
  private key: string | null = null
  /** Why a key that is saved cannot be used. */
  private trouble: string | null = null
  /** The file was locked: worth another read later. */
  private locked = false
  private reading: Promise<void> | null = null
  /** Goes up with every save and forget: a read that began before one is out of date. */
  private changes = 0
  /** Every key value seen (saved, or only tried), so scrub() can remove it. */
  private readonly known = new Set<string>()

  constructor(private readonly deps: KeyStoreDeps) {}

  /** Reads the saved key. When there is one that cannot be used, `problem` says why. */
  load(): Promise<void> {
    this.reading ??= this.read().finally(() => (this.reading = null))
    return this.reading
  }

  /** Reads the key again when the file was locked before. */
  async retry(): Promise<void> {
    if (this.locked) await this.load()
  }

  get problem(): string | null {
    return this.trouble
  }

  /** The file's text, tried again while another program (antivirus, backup) has it open for a moment; null = no file. */
  private async readText(): Promise<string | null> {
    for (let attempt = 1; ; attempt++) {
      try {
        return (await fs.readFile(this.deps.path, 'utf8')).replace(/^\uFEFF/, '')
      } catch (err) {
        const code = (err as NodeJS.ErrnoException).code
        if (code === 'ENOENT' || code === 'ENOTDIR') return null
        if (attempt >= READ_TRIES) throw err
        await new Promise((r) => setTimeout(r, 50 * attempt))
      }
    }
  }

  private async read(): Promise<void> {
    const before = this.changes
    let text: string | null = null
    let locked = false
    try {
      text = await this.readText()
    } catch {
      locked = true
    }
    if (this.changes !== before) return
    this.key = null
    this.locked = locked
    this.trouble = locked ? 'The saved OpenRouter key could not be read, maybe because another program has the file open. Try again in a moment.' : null
    if (!text) return
    let raw: Record<string, unknown>
    try {
      raw = JSON.parse(text) as Record<string, unknown>
    } catch {
      this.trouble = 'The file with the saved OpenRouter key is damaged. Paste the key again on the OpenRouter page.'
      return
    }
    const b64 = raw?.key
    if (typeof b64 !== 'string' || !b64) return
    try {
      const plain = this.deps.safeStorage.decryptString(Buffer.from(b64, 'base64')).trim()
      if (plain) {
        this.key = plain
        this.remember(plain)
      }
    } catch {
      this.trouble = 'The saved OpenRouter key could not be decrypted: it was saved under another Windows login or on another PC. Paste it again on the OpenRouter page.'
    }
  }

  get(): string | null {
    return this.key
  }

  /** Notes a key (also one that is only being tried) for scrub(). */
  remember(key: string): void {
    const k = key.trim()
    if (k.length >= MIN_SCRUB_LENGTH) this.known.add(k)
  }

  /** Saves a key encrypted. Without encryption on this PC it is refused: it is never written as text. */
  async save(key: string): Promise<void> {
    const k = key.trim()
    if (!k) return this.clear()
    this.remember(k)
    if (!this.deps.safeStorage.isEncryptionAvailable()) {
      throw new Error('This PC cannot encrypt the key for saving, so the app will not keep it.')
    }
    await (this.deps.write ?? writeJsonAtomic)(this.deps.path, { key: this.deps.safeStorage.encryptString(k).toString('base64') })
    this.changed(k)
  }

  async clear(): Promise<void> {
    await (this.deps.write ?? writeJsonAtomic)(this.deps.path, {})
    this.changed(null)
  }

  private changed(key: string | null): void {
    this.changes++
    this.key = key
    this.trouble = null
    this.locked = false
  }

  scrub(text: string): string {
    let out = text
    // Longest first, so a key that contains another is removed whole.
    for (const s of [...this.known].sort((a, b) => b.length - a.length)) out = out.split(s).join('***')
    return out.replace(KEY_SHAPE, '***').replace(/(Bearer\s+)[^\s"']+/gi, '$1***')
  }
}
