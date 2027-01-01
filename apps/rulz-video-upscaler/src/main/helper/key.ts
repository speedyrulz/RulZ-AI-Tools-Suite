// The keys for the servers, encrypted by Windows, in a file of their own. Each belongs to one server and is given out for no other.
import { fileProblem, UserError } from '../errors'
import { isRecord, JsonFile } from '../files'

/** The part of Electron's safeStorage that is used. */
export interface SafeStorage {
  isEncryptionAvailable(): boolean
  encryptString(text: string): Buffer
  decryptString(data: Buffer): string
}

/** Shorter ones are words such as "ollama", which some people put where a server wants any key. Taking them out would garble every sentence. */
const MIN_SCRUB = 8
const MOST = 1000
/** Keys that nobody gave to this app. A bearer is also a person, so what follows has to look like a key. */
const SHAPES = [/\bsk-[A-Za-z0-9_-]{8,}/g, /(Bearer\s+)(?=[^\s"']*\d)[^\s"']{16,}/gi]

export class HelperKey {
  private readonly file: JsonFile
  /** By the origin of the server. `saved`: as it stands in the file. */
  private readonly keys = new Map<string, { text: string; saved: string }>()
  /** Every key there was since the app was started. */
  private readonly seen = new Set<string>()

  constructor(
    path: string,
    private readonly safe: SafeStorage
  ) {
    this.file = new JsonFile(path)
    const saved = this.file.read()
    for (const [origin, key] of Object.entries(isRecord(saved) ? saved : {})) {
      if (typeof key !== 'string' || !key) continue
      try {
        this.keep(origin, this.safe.decryptString(Buffer.from(key, 'base64')), key)
      } catch {
        // Encrypted on another PC or for another person: the same as none.
      }
    }
  }

  private keep(origin: string, text: string, saved: string): void {
    if (!isKey(text)) return
    this.keys.set(origin, { text, saved })
    if (text.length >= MIN_SCRUB) this.seen.add(text)
  }

  /** null when there is none for this server. */
  for(origin: string): string | null {
    return this.keys.get(origin)?.text ?? null
  }

  private get all(): Record<string, string> {
    return Object.fromEntries([...this.keys].map(([origin, { saved }]) => [origin, saved]))
  }

  async set(origin: string, given: string): Promise<void> {
    const text = given.trim()
    if (!isKey(text)) throw new UserError('This is not a key: it has spaces or letters that no key has. Copy it once more.')
    if (!this.safe.isEncryptionAvailable()) throw new UserError('Windows cannot encrypt the key on this PC, so the app does not keep it.')
    this.keep(origin, text, this.safe.encryptString(text).toString('base64'))
    await this.file.write(this.all).catch((e: unknown) => {
      throw new UserError(`${fileProblem(e, 'The key could not be saved')} It counts until the app is closed.`)
    })
  }

  async forget(origin: string): Promise<void> {
    this.keys.delete(origin)
    await this.file.wipe(this.all).catch((e: unknown) => {
      throw new UserError(fileProblem(e, 'The key is not used any more, but it could not be deleted from the disk'))
    })
  }

  /** Takes every key out of a text. */
  scrub(text: string): string {
    let out = text
    for (const key of [...this.seen].sort((a, b) => b.length - a.length)) out = out.replaceAll(key, '***')
    return SHAPES.reduce((t, shape) => t.replace(shape, (_all, before: unknown) => `${typeof before === 'string' ? before : ''}***`), out)
  }

  idle(): Promise<void> {
    return this.file.idle()
  }
}

/** What can stand in a header. */
const isKey = (text: string): boolean => text.length <= MOST && /^[\x21-\x7e]+$/.test(text)
