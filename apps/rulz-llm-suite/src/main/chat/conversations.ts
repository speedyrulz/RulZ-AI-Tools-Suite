import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import { shell } from 'electron'
import { STALE_COPY_TEXT } from '@shared/batch'
import { type ChatSearchHit, type ChatSearchResult, SEARCH_HITS_PER_CHAT, SEARCH_MAX_CHATS, type SearchPlace, searchPattern, searchPlaces, snippetAt } from '@shared/chatSearch'
import type { Conversation, ConversationSummary, FolderProject, FolderProjectEntry, ReSession } from '@shared/types'
import { parseChatAdapters, parseFolderProject, parseFolderSettings, parseSampling } from '../settings/schema'
import { corruptName, readJson, writeJsonAtomic } from '../util/jsonFile'
import { mapLimit } from '../util/mapLimit'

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

/** The searched text of a chat, newest message first, and the state of the file it was read from. */
interface SearchText {
  size: number
  mtimeMs: number
  places: (SearchPlace & { messageId: string })[]
}

/** What an RE session is about (target, outcome, practice task...), and the state of the chat file it was read from. */
interface ReEntry {
  size: number
  mtimeMs: number
  re: ReSession | undefined
}

/** The text of the searched chats stays in memory this long after the last search. */
const SEARCH_KEEP_MS = 5 * 60_000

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
 * One JSON file per conversation, plus a list of folder names and the folders' project settings. Summaries are kept in an index
 * checked against each file's size and mtime, so listing chats doesn't read every chat (images
 * included) in full.
 */
export class ConversationStore {
  private summaries: Map<string, ConversationSummary> | null = null
  private loading: Promise<void> | null = null
  private index: Record<string, IndexEntry> = {}
  private indexTimer: ReturnType<typeof setTimeout> | null = null
  /** Chat files that could not be read for the list (still locked): every later listing tries them again. */
  private unread = new Set<string>()
  /** Chats deleted this session; a reply that finishes afterwards must not write them back. */
  private deleted = new Set<string>()
  /** Chats a practice session is writing now; the window may not save or delete them. */
  private owned = new Set<string>()
  /** The newest poolRev the pool saved per chat (this app run); a window copy with a lower one is stale. */
  private newest = new Map<string, number>()
  /** Text of the chats searched so far, without images; only in memory. */
  private searchTexts = new Map<string, SearchText>()
  private searchSeq = 0
  private searchKeepTimer: ReturnType<typeof setTimeout> | null = null
  /** The RE sessions of the chats asked for so far; only in memory. */
  private reSessions = new Map<string, ReEntry>()
  private foldersUnreadable = false
  /** The folders' project settings as they are on disk; null until they are read. A Map, so names like '__proto__' are plain keys. */
  private projects: Map<string, FolderProject> | null = null
  private projectsUnreadable = false
  private projectsChain: Promise<unknown> = Promise.resolve()
  private readonly foldersPath: string
  /** Its own file, so older versions keep reading folders.json. */
  private readonly projectsPath: string
  private readonly indexPath: string

  constructor(private readonly dir: string) {
    this.foldersPath = join(dir, '..', 'folders.json')
    this.projectsPath = join(dir, '..', 'folder-settings.json')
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
    } else if (this.unread.size) {
      this.loading ??= this.readUnread().finally(() => {
        this.loading = null
      })
      await this.loading
    }
    return [...this.summaries!.values()].sort((a, b) => b.updatedAt - a.updatedAt)
  }

  /** The chats the last listing left out because their files could not be read. */
  unreadIds(): string[] {
    return [...this.unread].map((name) => name.slice(0, -'.json'.length))
  }

  private async readUnread(): Promise<void> {
    await mapLimit([...this.unread], 8, async (name) => {
      const path = join(this.dir, name)
      const st = await fs.stat(path).catch(() => null)
      // One quick look first: readJson waits for a lock, and this runs on every listing.
      const fh = st && (await fs.open(path, 'r').catch(() => null))
      await fh?.close().catch(() => undefined)
      if (st && !fh) return
      try {
        const c = st ? await readJson<Conversation | null>(path, null) : null
        // Saved or deleted meanwhile: what that left in the list is newer.
        if (!this.unread.delete(name) || !st || !c?.id || !Array.isArray(c.messages) || this.deleted.has(c.id) || this.index[name]) return
        const summary = summarize(c)
        this.summaries!.set(c.id, summary)
        this.index[name] = { summary, size: st.size, mtimeMs: st.mtimeMs }
        this.saveIndexSoon()
      } catch {
        // Still locked; the next listing tries again.
      }
    })
  }

  private async loadSummaries(): Promise<void> {
    {
      const summaries = new Map<string, ConversationSummary>()
      await fs.mkdir(this.dir, { recursive: true })
      // Only a cache: if it can't be read, every chat file is read instead.
      const saved = await readJson<IndexFile | null>(this.indexPath, null).catch(() => null)
      const known = saved?.v === INDEX_VERSION && saved.entries ? saved.entries : {}
      const next: Record<string, IndexEntry> = {}
      const unread = new Set<string>()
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
        // A locked chat is left out of this listing rather than failing the whole list; the next one tries it again.
        const c = await readJson<Conversation | null>(path, null).catch((err) => {
          console.error(`Could not read ${path}:`, err)
          unread.add(name)
          return null
        })
        if (!c?.id || !Array.isArray(c.messages)) continue
        const summary = summarize(c)
        next[name] = { summary, size: st.size, mtimeMs: st.mtimeMs }
        summaries.set(c.id, summary)
      }
      if (Object.keys(known).some((name) => !next[name])) changed = true
      this.index = next
      this.unread = unread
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

  /**
   * The RE sessions of these chats, in their order; chats without one or that cannot be read are left out. A chat is read
   * again only when its file changed. The `re` objects are kept here: do not change them.
   */
  async reChats(chats: ConversationSummary[]): Promise<{ id: string; title: string; updatedAt: number; modelId: string | null; re: ReSession }[]> {
    const sessions = await mapLimit(chats, 8, (s) => this.reSession(s.id))
    return chats.flatMap((s, i) => {
      const re = sessions[i]
      return re ? [{ id: s.id, title: s.title, updatedAt: s.updatedAt, modelId: s.modelId, re }] : []
    })
  }

  private async reSession(id: string): Promise<ReSession | undefined> {
    try {
      const { size, mtimeMs } = await fs.stat(this.file(id))
      const known = this.reSessions.get(id)
      if (known && known.size === size && known.mtimeMs === mtimeMs) return known.re
      const re = (await this.get(id))?.re
      if (!this.deleted.has(id)) this.reSessions.set(id, { size, mtimeMs, re })
      return re
    } catch {
      this.reSessions.delete(id)
      return undefined
    }
  }

  /**
   * Finds text inside the chats, newest chat first. The first search reads every chat, later ones only the changed files,
   * until SEARCH_KEEP_MS after the last one. null = a newer search took its place.
   */
  async search(query: string): Promise<ChatSearchResult | null> {
    const seq = ++this.searchSeq
    // Not while a search runs: it would read the chats a second time.
    if (this.searchKeepTimer) clearTimeout(this.searchKeepTimer)
    try {
      return await this.searchChats(query, seq)
    } finally {
      if (seq === this.searchSeq) {
        this.searchKeepTimer = setTimeout(() => this.searchTexts.clear(), SEARCH_KEEP_MS)
        this.searchKeepTimer.unref?.()
      }
    }
  }

  private async searchChats(query: string, seq: number): Promise<ChatSearchResult | null> {
    const out: ChatSearchResult = { results: [], truncated: false, unreadable: 0 }
    const pattern = searchPattern(query)
    if (!pattern) return out
    for (const s of await this.list()) {
      // The rest of the app gets its turn between two chats.
      await new Promise((r) => setImmediate(r))
      if (seq !== this.searchSeq) return null
      const places = await this.searchText(s.id)
      if (this.deleted.has(s.id)) continue
      if (!places) {
        out.unreadable++
        continue
      }
      let total = 0
      const hits: ChatSearchHit[] = []
      for (const { messageId, field, block, text } of places) {
        const m = pattern.exec(text)
        if (!m) continue
        total++
        if (hits.length < SEARCH_HITS_PER_CHAT) hits.push({ messageId, field, ...(block === undefined ? {} : { block }), ...snippetAt(text, m.index, m[0].length) })
      }
      if (!total) continue
      if (out.results.length === SEARCH_MAX_CHATS) {
        out.truncated = true
        break
      }
      out.results.push({ chatId: s.id, title: s.title, updatedAt: s.updatedAt, total, hits })
    }
    return seq === this.searchSeq ? out : null
  }

  /** A chat's searched text, read again only when its file changed; null when the file cannot be read. */
  private async searchText(id: string): Promise<SearchText['places'] | null> {
    try {
      const path = this.file(id)
      const { size, mtimeMs } = await fs.stat(path)
      const known = this.searchTexts.get(id)
      if (known && known.size === size && known.mtimeMs === mtimeMs) return known.places
      const c = await readJson<Conversation | null>(path, null)
      if (!Array.isArray(c?.messages)) throw new Error('not a chat')
      const places = c.messages.flatMap((m) => (m?.id ? searchPlaces(m).map((p) => ({ ...p, messageId: m.id })) : [])).reverse()
      // Deleted while it was read: its text must not stay in memory.
      if (!this.deleted.has(id)) this.searchTexts.set(id, { size, mtimeMs, places })
      return places
    } catch {
      this.searchTexts.delete(id)
      return null
    }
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
    this.searchTexts.delete(c.id)
    this.reSessions.delete(c.id)
    const s = summarize(c)
    ;(await this.ensureLoaded()).set(c.id, s)
    this.unread.delete(`${c.id}.json`)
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
      // Move to the Recycle Bin so a mistaken delete can be undone from Windows. When that fails the chat stays: the
      // window promised the Recycle Bin, so the file is never deleted for good instead.
      await shell.trashItem(path).catch(async (err: unknown) => {
        const gone = await fs.stat(path).then(
          () => false,
          (e: NodeJS.ErrnoException) => e.code === 'ENOENT'
        )
        if (!gone) throw new Error(`The chat could not be moved to the Recycle Bin, so it was kept: ${err instanceof Error ? err.message : String(err)}`)
      })
    } catch (err) {
      // The chat is still there and the renderer keeps it, so its saves must work again.
      this.deleted.delete(id)
      throw err
    }
    ;(await this.ensureLoaded()).delete(id)
    this.unread.delete(`${id}.json`)
    this.searchTexts.delete(id)
    this.reSessions.delete(id)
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

  /** Every folder's project settings. Throws when the file cannot be read: no settings are saved then until a later call has read it. */
  folderSettings(): Promise<FolderProjectEntry[]> {
    return this.projectsTurn(async () => [...(await this.loadProjects())])
  }

  /** Saves one folder's project settings; null, or settings that set nothing, forgets them. Memory only changes when the file was written. */
  saveFolderSettings(folder: string, project: FolderProject | null): Promise<void> {
    return this.projectsTurn(async () => {
      if (typeof folder !== 'string' || !folder.trim()) throw new Error('A folder needs a name.')
      if (this.projectsUnreadable) throw new Error("The project settings of the chat folders couldn't be read, so they weren't overwritten.")
      const next = new Map(await this.loadProjects())
      const parsed = parseFolderProject(project)
      if (parsed) next.set(folder, parsed)
      else if (!next.delete(folder)) return
      await writeJsonAtomic(this.projectsPath, Object.fromEntries(next))
      this.projects = next
    })
  }

  /** Reads and changes of the settings go one after another, so none is lost. */
  private projectsTurn<T>(fn: () => Promise<T>): Promise<T> {
    const run = this.projectsChain.then(fn)
    this.projectsChain = run.catch(() => undefined)
    return run
  }

  private async loadProjects(): Promise<Map<string, FolderProject>> {
    if (this.projects) return this.projects
    try {
      const raw = await readJson<unknown>(this.projectsPath, undefined)
      if (raw && typeof raw === 'object' && !Array.isArray(raw)) this.projects = new Map(parseFolderSettings(raw))
      else {
        // Missing, or damaged and moved aside by readJson. Valid JSON of another kind is moved aside here.
        if (raw !== undefined) await fs.rename(this.projectsPath, corruptName(this.projectsPath))
        const gone = await fs.stat(this.projectsPath).then(
          () => false,
          (err: NodeJS.ErrnoException) => err.code === 'ENOENT'
        )
        if (!gone) throw new Error('The file is damaged and could not be moved aside.')
        this.projects = new Map()
      }
      this.projectsUnreadable = false
      return this.projects
    } catch (err) {
      console.error(`Could not read ${this.projectsPath}:`, err)
      this.projectsUnreadable = true
      throw new Error("The project settings of the chat folders couldn't be read. The file was left as it is.")
    }
  }

  private async ensureLoaded(): Promise<Map<string, ConversationSummary>> {
    if (!this.summaries) await this.list()
    return this.summaries!
  }
}
