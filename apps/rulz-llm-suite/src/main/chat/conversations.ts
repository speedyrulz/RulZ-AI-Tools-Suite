import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import { shell } from 'electron'
import { STALE_COPY_TEXT } from '@shared/batch'
import type { Conversation, ConversationSummary } from '@shared/types'
import { parseChatAdapters, parseSampling } from '../settings/schema'
import { readJson, writeJsonAtomic } from '../util/jsonFile'

const ID_RE = /^[\w-]{1,64}$/

function summarize(c: Conversation): ConversationSummary {
  return {
    id: c.id,
    title: c.title,
    folder: c.folder,
    pinned: c.pinned,
    updatedAt: c.updatedAt,
    messageCount: c.messages.length,
    modelId: c.modelId,
    ...(c.re ? { reOutcome: c.re.outcome, reTarget: c.re.target, rePracticeTask: c.re.practice?.taskId } : {})
  }
}

interface IndexEntry {
  summary: ConversationSummary
  size: number
  mtimeMs: number
}

interface IndexFile {
  v: number
  entries: Record<string, IndexEntry>
}

// 2: summaries carry the RE session fields.
const INDEX_VERSION = 2

export class DeletedConversationError extends Error {
  constructor() {
    super('This chat was deleted, so it was not saved.')
  }
}

/** The window's save of a chat was refused: the practice pool owns the chat, or the window's copy is older than the pool's last save. */
export class StaleConversationError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'StaleConversationError'
  }
}

/**
 * One JSON file per conversation, plus a list of folder names. Summaries are kept in an index
 * checked against each file's size and mtime, so listing chats doesn't read every chat (images
 * included) in full.
 */
export class ConversationStore {
  private summaries: Map<string, ConversationSummary> | null = null
  private loading: Promise<void> | null = null
  private index: Record<string, IndexEntry> = {}
  private indexTimer: ReturnType<typeof setTimeout> | null = null
  /** Chats deleted this session; a reply that finishes afterwards must not write them back. */
  private deleted = new Set<string>()
  /** Chats a practice session is writing now; the window may not save or delete them. */
  private owned = new Set<string>()
  /** The newest poolRev the pool saved per chat (this app run); a window copy with a lower one is stale. */
  private newest = new Map<string, number>()
  private foldersUnreadable = false
  private readonly foldersPath: string
  private readonly indexPath: string

  constructor(private readonly dir: string) {
    this.foldersPath = join(dir, '..', 'folders.json')
    this.indexPath = join(dir, '..', 'conversations-index.json')
  }

  private file(id: string): string {
    if (!ID_RE.test(id)) throw new Error(`Invalid conversation id: ${id}`)
    return join(this.dir, `${id}.json`)
  }

  async list(): Promise<ConversationSummary[]> {
    if (!this.summaries) {
      // One load shared by callers that arrive while it runs; a failed load is forgotten so the next call retries.
      this.loading ??= this.loadSummaries().finally(() => {
        this.loading = null
      })
      await this.loading
    }
    return [...this.summaries!.values()].sort((a, b) => b.updatedAt - a.updatedAt)
  }

  private async loadSummaries(): Promise<void> {
    {
      const summaries = new Map<string, ConversationSummary>()
      await fs.mkdir(this.dir, { recursive: true })
      // Only a cache: if it can't be read, every chat file is read instead.
      const saved = await readJson<IndexFile | null>(this.indexPath, null).catch(() => null)
      const known = saved?.v === INDEX_VERSION && saved.entries ? saved.entries : {}
      const next: Record<string, IndexEntry> = {}
      let changed = false
      for (const name of await fs.readdir(this.dir)) {
        if (!name.endsWith('.json')) continue
        const path = join(this.dir, name)
        const st = await fs.stat(path).catch(() => null)
        if (!st) continue
        const hit = known[name]
        if (hit && hit.size === st.size && hit.mtimeMs === st.mtimeMs) {
          next[name] = hit
          summaries.set(hit.summary.id, hit.summary)
          continue
        }
        changed = true
        // A locked chat is left out of this listing rather than failing the whole list.
        const c = await readJson<Conversation | null>(path, null).catch((err) => {
          console.error(`Could not read ${path}:`, err)
          return null
        })
        if (!c?.id || !Array.isArray(c.messages)) continue
        const summary = summarize(c)
        next[name] = { summary, size: st.size, mtimeMs: st.mtimeMs }
        summaries.set(c.id, summary)
      }
      if (Object.keys(known).some((name) => !next[name])) changed = true
      this.index = next
      this.summaries = summaries
      if (changed) this.saveIndexSoon()
    }
  }

  /** The index is only a cache (checked against size and mtime), so it is written lazily. */
  private saveIndexSoon(): void {
    if (this.indexTimer) clearTimeout(this.indexTimer)
    this.indexTimer = setTimeout(() => {
      this.indexTimer = null
      const file: IndexFile = { v: INDEX_VERSION, entries: this.index }
      void writeJsonAtomic(this.indexPath, file).catch(() => undefined)
    }, 1000)
  }

  async get(id: string): Promise<Conversation | null> {
    const c = await readJson<Conversation | null>(this.file(id), null)
    // Chats saved by older versions lack newer sampling fields.
    // An adapters value that isn't a list (damaged or from another version) becomes null: the model's defaults.
    return c ? { ...c, sampling: parseSampling(c.sampling), ...(c.adapters === undefined ? {} : { adapters: parseChatAdapters(c.adapters) }) } : null
  }

  /** The pool starts writing this chat: saves and deletes from the window are refused until release(). */
  own(id: string): void {
    this.owned.add(id)
  }

  /** The pool is done with the chat. Saves from the window work again, with a copy at the pool's last revision or newer. */
  release(id: string): void {
    this.owned.delete(id)
  }

  isOwned(id: string): boolean {
    return this.owned.has(id)
  }

  /** Ids of the chats the pool owns now. */
  ownedIds(): string[] {
    return [...this.owned]
  }

  /** A save from the window. Refused while the pool owns the chat or when the copy is older than the pool's last save. */
  async save(c: Conversation): Promise<ConversationSummary> {
    if (this.owned.has(c.id)) throw new StaleConversationError(`The batch run is using this chat, so ${STALE_COPY_TEXT}`)
    const known = this.newest.get(c.id)
    if (known !== undefined && (c.poolRev ?? 0) < known) {
      throw new StaleConversationError(`A batch run changed this chat after this copy was made, so ${STALE_COPY_TEXT}`)
    }
    return this.write(c)
  }

  /** A save by the practice pool: records the chat's revision first, so a window copy older than it is refused from now on. */
  async savePool(c: Conversation): Promise<ConversationSummary> {
    const rev = c.poolRev ?? 0
    this.newest.set(c.id, Math.max(this.newest.get(c.id) ?? 0, rev))
    return this.write(c)
  }

  private async write(c: Conversation): Promise<ConversationSummary> {
    const path = this.file(c.id)
    if (this.deleted.has(c.id)) throw new DeletedConversationError()
    // Indented, the probabilities of every token take three times the space and twice the time.
    await writeJsonAtomic(path, c, c.messages.some((m) => !!m.tokenProbs))
    // Deleted while the write was in flight: take the file back out.
    if (this.deleted.has(c.id)) {
      await fs.rm(path, { force: true }).catch(() => undefined)
      throw new DeletedConversationError()
    }
    const s = summarize(c)
    ;(await this.ensureLoaded()).set(c.id, s)
    const st = await fs.stat(path).catch(() => null)
    if (st) {
      this.index[`${c.id}.json`] = { summary: s, size: st.size, mtimeMs: st.mtimeMs }
      this.saveIndexSoon()
    }
    return s
  }

  async delete(id: string): Promise<void> {
    if (this.owned.has(id)) throw new StaleConversationError('The batch run is using this chat, so it cannot be deleted now.')
    const path = this.file(id)
    this.deleted.add(id)
    try {
      // Move to the Recycle Bin so a mistaken delete can be undone from Windows.
      await shell.trashItem(path).catch(() => fs.rm(path, { force: true }))
    } catch (err) {
      // The chat is still there and the renderer keeps it, so its saves must work again.
      this.deleted.delete(id)
      throw err
    }
    ;(await this.ensureLoaded()).delete(id)
    delete this.index[`${id}.json`]
    this.saveIndexSoon()
  }

  async listFolders(): Promise<string[]> {
    try {
      const folders = await readJson<string[]>(this.foldersPath, [])
      this.foldersUnreadable = false
      return folders
    } catch (err) {
      // The chats still open; saving folders is refused so the real list isn't replaced.
      console.error(`Could not read ${this.foldersPath}:`, err)
      this.foldersUnreadable = true
      return []
    }
  }

  async saveFolders(folders: string[]): Promise<void> {
    if (this.foldersUnreadable) {
      throw new Error("The folder list couldn't be read when RulZ LLM Suite started, so it wasn't overwritten. Restart the app to load it.")
    }
    await writeJsonAtomic(this.foldersPath, [...new Set(folders.filter((f) => f.trim()))])
  }

  private async ensureLoaded(): Promise<Map<string, ConversationSummary>> {
    if (!this.summaries) await this.list()
    return this.summaries!
  }
}
