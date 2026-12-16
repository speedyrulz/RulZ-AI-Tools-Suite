// Fast resume (docs/feature-plan-2026-12.md, feature 5), with llama-server's own disk prompt cache (--cache-disk). When a
// model on this PC closes normally, llama-server writes its processed long prompts into a folder, and the next load reads
// them back instead of processing them again. llama-server decides what it saves, reads and replaces; this module decides
// whether a load takes part, which folder and how much room it gets, and who each file belongs to.
//
// The files hold the prompt text unencrypted, so deleting a chat must delete them. The rules:
// - Owners are written to the index BEFORE a request reaches the server, and when the run ends every new file gets ALL owners
//   of the run. Deleting one chat can so take another chat's file too: that costs speed only, and text of a deleted chat
//   never stays.
// - A file nobody is known to own is deleted.
// - Only names llama-server writes are deleted, directly inside a folder named with 64 hex digits, directly inside the root.
//   Links and junctions are never followed and nothing is deleted recursively.
import { createHash } from 'node:crypto'
import { promises as fs, type Stats } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import type { PromptCacheSettings } from '@shared/types'
import { readJson, writeJsonAtomic } from '../util/jsonFile'
import { runCapture, splitArgs } from './process'

/** Shorter prompts are processed again quickly enough; also llama-server's --cache-disk-min-tokens. */
export const PROMPT_CACHE_MIN_TOKENS = 8000
const MiB = 1024 ** 2
const GB = 1024 ** 3
/** Space left alone on the drive. */
const KEEP_FREE_BYTES = 10 * GB
/** With less room than this a load does not take part. */
const MIN_ROOM_BYTES = GB
/** What a close can write: llama-server's RAM cache, full. Room is made for this much, and kept for each running model. */
const ONE_CLOSE_BYTES = 8 * GB
const HELP_TIMEOUT_MS = 15_000
const MAX_CHECKED_ENGINES = 8

const FOLDER_NAME = /^[0-9a-f]{64}$/
const CACHE_FILE = /^[0-9a-f]{16}-[0-9a-f]{32}\.cache$/
const TEMP_FILE = /^[0-9a-f]{16}-[0-9a-f]{32}\.cache\.tmp$/
const LOCK_FILE = '.lock'

/** Who a saved file can belong to, besides 'api' (other programs) and 'other' (anything else that used the model). */
const OWNER = /^(chat|writing|compare|adventure):./

/** The owner a request is recorded under. */
export const ownerOf = (key: unknown): string => (typeof key === 'string' && (key === 'api' || OWNER.test(key)) ? key : 'other')

/** Whether this llama-server knows the disk prompt cache; 'failed' = it could not be asked. */
export type CacheSupport = 'yes' | 'no' | 'failed'

export interface CacheLoad {
  exe: string
  /** The extra arguments of the load settings, as typed. */
  extraArgs: string
  /** The environment llama-server starts with. */
  env: NodeJS.ProcessEnv
}

/** What a load that takes part passes to llama-server. */
export interface CacheGrant {
  dir: string
  maxMiB: number
}

interface RunRecord {
  folder: string
  /** Files that were there when it started, so are not its own. */
  present: string[]
  owners: string[]
  /** Files deleted with their chat while it ran: when llama-server writes one again (same name, same text) it goes again. */
  purged: string[]
  /** Everything it writes is deleted when it ends: one of its chats was deleted, or an owner could not be recorded. */
  discard?: boolean
}

interface Index {
  version: 1
  /** `<folder>/<name>` to its owners. */
  files: Record<string, string[]>
  /** Instances running now, or cut off by a crash, by instance id. */
  runs: Record<string, RunRecord>
  /** Files that must go and could not be deleted yet. */
  pending: string[]
}

interface FoundFile {
  name: string
  size: number
  mtimeMs: number
}

interface FolderContent {
  files: FoundFile[]
  temps: FoundFile[]
  /** Names that are not a cache file (the lock file, anything foreign). */
  rest: string[]
}

export interface PromptCacheOptions {
  /** `<userData>/prompt-cache`. */
  root: string
  settings: () => PromptCacheSettings
  /** Runs llama-server --help; injectable for tests. */
  capture?: typeof runCapture
  /** Free bytes on the drive of a folder; injectable for tests. */
  freeBytes?: (dir: string) => Promise<number>
  /** Writes the index; injectable for tests. */
  writeIndex?: (path: string, data: unknown) => Promise<void>
}

const errorCode = (err: unknown): string | undefined => (err as NodeJS.ErrnoException | undefined)?.code
const isMissing = (err: unknown): boolean => errorCode(err) === 'ENOENT' || errorCode(err) === 'ENOTDIR'
const keyOf = (folder: string, name: string): string => `${folder}/${name}`
const splitKey = (key: string): [folder: string, name: string] => {
  const [folder = '', name = ''] = key.split('/')
  return [folder, name]
}
const validKey = (key: unknown): key is string => {
  if (typeof key !== 'string' || key.split('/').length !== 2) return false
  const [folder, name] = splitKey(key)
  return FOLDER_NAME.test(folder) && CACHE_FILE.test(name)
}
const strings = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : [])

/** The index as read from disk, with everything that does not look right left out (files without an entry are deleted). */
function parseIndex(raw: unknown): Index {
  const index: Index = { version: 1, files: {}, runs: {}, pending: [] }
  const r = raw as Partial<Index> | null
  if (!r || typeof r !== 'object' || r.version !== 1) return index
  for (const [key, owners] of Object.entries(r.files ?? {})) {
    if (validKey(key) && strings(owners).length) index.files[key] = strings(owners)
  }
  for (const [id, run] of Object.entries(r.runs ?? {})) {
    if (!run || typeof run !== 'object' || !FOLDER_NAME.test(run.folder)) continue
    index.runs[id] = { folder: run.folder, present: strings(run.present), owners: strings(run.owners), purged: strings(run.purged), ...(run.discard ? { discard: true } : {}) }
  }
  index.pending = strings(r.pending).filter(validKey)
  return index
}

const CACHE_FLAGS = ['--cache-ram', '--cache-disk']
const OTHER_BLOCKED_FLAGS = new Set(['-cram', '-cdisk', '--embedding', '--embeddings', '--rerank', '--reranking', '--pooling'])
const BLOCKED_ENV = /^LLAMA_ARG_(CACHE_RAM|CACHE_DISK|EMBEDDING|RERANK|POOLING)/i

/** Why a load cannot take part, judged from its extra arguments and environment; null when it can. */
export function promptCacheBlocked(load: Pick<CacheLoad, 'extraArgs' | 'env'>): string | null {
  for (const token of splitArgs(load.extraArgs)) {
    if (!token.startsWith('-')) continue
    const name = token.split('=')[0]
    // llama.cpp reads --cache_ram as --cache-ram.
    const flag = name.startsWith('--') ? name.replace(/_/g, '-') : name
    if (OTHER_BLOCKED_FLAGS.has(flag) || CACHE_FLAGS.some((f) => flag.startsWith(f))) return `the extra argument ${name}`
  }
  const variable = Object.keys(load.env).find((k) => BLOCKED_ENV.test(k))
  return variable ? `the environment variable ${variable}` : null
}

/** Path, size and modification time of llama-server.exe and of every DLL beside it. */
async function engineFiles(exe: string): Promise<[path: string, size: number, mtimeMs: number][]> {
  const dir = dirname(resolve(exe))
  const dlls = (await fs.readdir(dir)).filter((n) => n.toLowerCase().endsWith('.dll')).sort()
  const out: [string, number, number][] = []
  for (const path of [resolve(exe), ...dlls.map((n) => join(dir, n))]) {
    const s = await fs.stat(path)
    if (s.isFile()) out.push([path, s.size, s.mtimeMs])
  }
  return out
}

/**
 * The folder of a load. llama-server checks the model, projector, draft and adapter files itself, but not its own build
 * or options such as --override-kv, so those choose the folder: files are only ever read by the same build with the same
 * extra arguments and llama.cpp environment.
 */
export async function validityFolder(load: CacheLoad): Promise<string> {
  const env = Object.keys(load.env)
    .filter((k) => /^(LLAMA|GGML)_/i.test(k))
    .map((k) => [k.toUpperCase(), load.env[k] ?? ''])
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
  const parts = { v: 1, engine: await engineFiles(load.exe), args: splitArgs(load.extraArgs), env }
  return createHash('sha256').update(JSON.stringify(parts)).digest('hex')
}

export class PromptCache {
  private index: Index | null = null
  private readonly indexPath: string
  /** Every operation on the files and the index takes its turn here. */
  private tail: Promise<unknown> = Promise.resolve()
  private readonly support = new Map<string, Promise<CacheSupport>>()
  /** Deleted in this session: a late request of one of them must not be saved. */
  private readonly deletedOwners = new Set<string>()
  /** Owners known to be on disk, per run, so most requests wait for nothing. */
  private readonly noted = new Map<string, Set<string>>()
  /** The size limit each run was started with, in bytes. */
  private readonly granted = new Map<string, number>()

  constructor(private readonly opts: PromptCacheOptions) {
    this.indexPath = join(opts.root, 'index.json')
  }

  get folder(): string {
    return this.opts.root
  }

  enabled(): boolean {
    return this.opts.settings().enabled
  }

  /**
   * Settles what a crash left and cleans up. Called at app start, after orphan servers were killed; every other call
   * waits for it. It runs with the setting off too: deleting must always work.
   */
  init(): Promise<void> {
    return this.idle()
  }

  /** Resolves once every operation asked for so far is done. */
  idle(): Promise<void> {
    return this.locked(async () => undefined)
  }

  // ---------- a run ----------

  /** Whether llama-server has the disk prompt cache: asked once per build, again after a failed try. */
  async supports(exe: string): Promise<CacheSupport> {
    let key: string
    try {
      const s = await fs.stat(exe)
      key = `${resolve(exe)}|${s.size}|${s.mtimeMs}`
    } catch {
      return 'failed'
    }
    let p = this.support.get(key)
    if (!p) {
      p = (this.opts.capture ?? runCapture)(exe, ['--help'], dirname(exe), HELP_TIMEOUT_MS).then(
        (r): CacheSupport => (r.code !== 0 ? 'failed' : r.output.includes('--cache-disk-max-size') ? 'yes' : 'no'),
        (): CacheSupport => 'failed'
      )
      this.support.set(key, p)
      if (this.support.size > MAX_CHECKED_ENGINES) this.support.delete(this.support.keys().next().value!)
    }
    const result = await p
    if (result === 'failed' && this.support.get(key) === p) this.support.delete(key)
    return result
  }

  /**
   * Called before a server is started on this PC: what to pass for the disk cache, or null when the load does not take
   * part. The run is on record before this resolves; `end` must follow, also when the server never starts. Never rejects.
   */
  async begin(instanceId: string, load: CacheLoad): Promise<CacheGrant | null> {
    try {
      if (!this.enabled() || promptCacheBlocked(load)) return null
      // llama-server reads the path from its command line, which is not safe for other characters on Windows.
      if (/[^\x20-\x7e]/.test(this.opts.root)) return null
      if ((await this.supports(load.exe)) !== 'yes') return null
      const folder = await validityFolder(load)
      return await this.locked((index) => this.beginRun(index, instanceId, folder))
    } catch (err) {
      console.error('Fast resume is off for this load:', err)
      return null
    }
  }

  private async beginRun(index: Index, instanceId: string, folder: string): Promise<CacheGrant | null> {
    const dir = join(this.opts.root, folder)
    await fs.mkdir(this.opts.root, { recursive: true })
    if (!(await this.ownRoot())) return null
    await fs.mkdir(dir, { recursive: true })
    if (!(await this.ownFolder(folder))) return null
    const limit = this.limitBytes()
    // Without this, the files of an engine or settings no longer used would hold the whole limit for good.
    await this.evict(index, limit - Math.min(ONE_CLOSE_BYTES, Math.max(MIN_ROOM_BYTES, limit / 2)), folder)
    const others = await this.usedBytes(index, folder)
    const content = await this.sweepFolder(index, folder)
    const own = content.files.reduce((sum, f) => sum + f.size, 0)
    const free = await (this.opts.freeBytes ?? freeBytesOf)(dir)
    const room = Math.min(limit - others, own + free - KEEP_FREE_BYTES)
    if (!(room >= MIN_ROOM_BYTES)) {
      await this.save(index).catch(() => undefined)
      return null
    }
    index.runs[instanceId] = { folder, present: content.files.map((f) => f.name), owners: [], purged: [] }
    try {
      await this.save(index)
    } catch (err) {
      delete index.runs[instanceId]
      throw err
    }
    this.granted.set(instanceId, room)
    return { dir, maxMiB: Math.floor(room / MiB) }
  }

  /**
   * Records whose text a request carries, on disk, before the request is sent. False: it could not be recorded (or the
   * chat was just deleted), and whatever this run saves is deleted when it ends. Never rejects.
   */
  async noteOwner(instanceId: string, owner: string): Promise<boolean> {
    if (this.keeps(instanceId) && this.noted.get(instanceId)?.has(owner)) return true
    return this.locked(async (index) => {
      const run = index.runs[instanceId]
      if (!run) return false
      if (!run.owners.includes(owner)) run.owners.push(owner)
      if (this.deletedOwners.has(owner)) run.discard = true
      try {
        await this.save(index)
      } catch (err) {
        console.error('Could not record a request for fast resume; this model saves nothing:', err)
        run.discard = true
      }
      if (run.discard) return false
      const noted = this.noted.get(instanceId) ?? new Set<string>()
      this.noted.set(instanceId, noted.add(owner))
      return true
    }).catch(() => false)
  }

  /** True while what this run saves will be kept: otherwise there is no point in letting it save. */
  keeps(instanceId: string): boolean {
    const run = this.index?.runs[instanceId]
    return !!run && !run.discard
  }

  /**
   * A run ended, in whatever way. Its new files get its owners, or go. `assumed`: its process may still be running (it did
   * not answer to a forced kill), so the record stays and the next app start deletes what it still writes. Never rejects.
   */
  async end(instanceId: string, assumed = false): Promise<void> {
    await this.locked(async (index) => {
      const run = index.runs[instanceId]
      if (!run) return
      if (assumed) {
        run.discard = true
        await this.doomNewFiles(index, run)
      } else {
        await this.settle(index, instanceId)
        this.noted.delete(instanceId)
        this.granted.delete(instanceId)
      }
      await this.saveAndCleanUp(index)
    }).catch((err) => console.error('Could not tidy up after a model was unloaded (fast resume):', err))
  }

  /**
   * The sizes of the files in a run's folder, as text that changes while llama-server writes. Read outside the turn the other
   * operations take: it changes nothing, and a close must see progress also while one of them waits for the disk.
   */
  async progress(instanceId: string): Promise<string> {
    const run = this.index?.runs[instanceId]
    if (!run || !(await this.ownFolder(run.folder))) return ''
    const dir = join(this.opts.root, run.folder)
    const out: string[] = []
    for (const name of await fs.readdir(dir)) {
      if (!CACHE_FILE.test(name) && !TEMP_FILE.test(name)) continue
      // Asked of the file itself: the folder's listing can show an old size while it is being written.
      const size = await fs.lstat(join(dir, name)).then((s) => s.size, () => -1)
      out.push(`${name}:${size}`)
    }
    return out.sort().join(' ')
  }

  // ---------- deleting ----------

  /** A chat, Writing project or adventure was deleted: so is every saved file that may hold its text. Never rejects. */
  deleteOwner(owner: string): Promise<void> {
    this.deletedOwners.add(owner)
    return this.deleteWhere((o) => o === owner)
  }

  /** As deleteOwner, for every owner of one kind ('writing:'): used when the deleted one's id cannot be read. */
  deleteOwnersOfKind(prefix: string): Promise<void> {
    return this.deleteWhere((o) => o.startsWith(prefix))
  }

  private async deleteWhere(match: (owner: string) => boolean): Promise<void> {
    await this.locked(async (index) => {
      let changed = false
      for (const run of Object.values(index.runs)) {
        if (!run.owners.some(match)) continue
        changed = true
        // On disk before anything is deleted: a crash or a logoff from here on changes nothing.
        run.discard = true
        await this.doomNewFiles(index, run).catch((err) => console.error('Could not read a saved chat folder:', err))
      }
      for (const [key, owners] of Object.entries(index.files)) {
        if (!owners.some(match)) continue
        changed = true
        this.doom(index, key)
      }
      if (changed) await this.saveAndCleanUp(index)
    }).catch((err) => console.error('Could not delete the saved context of a deleted chat:', err))
  }

  /** Deletes every saved file. Models still loaded save their chats again when they are unloaded. */
  clear(): Promise<void> {
    return this.locked(async (index) => {
      for (const folder of await this.folders()) {
        for (const f of (await this.read(folder)).files) this.doom(index, keyOf(folder, f.name), false)
      }
      index.files = {}
      await this.saveAndCleanUp(index)
      if (index.pending.length) throw new Error('Some saved chats are in use and could not be deleted yet. It is tried again when a model is unloaded and when the app starts.')
    })
  }

  /** Applies the size limit now (it was changed). */
  async enforceLimit(): Promise<void> {
    await this.locked((index) => this.saveAndCleanUp(index)).catch((err) => console.error('Could not apply the size limit of fast resume:', err))
  }

  /** What the saved files take on disk. */
  usage(): Promise<{ bytes: number; files: number }> {
    return this.locked(async () => {
      let bytes = 0
      let files = 0
      for (const folder of await this.folders()) {
        const content = await this.read(folder)
        for (const f of [...content.files, ...content.temps]) bytes += f.size
        files += content.files.length
      }
      return { bytes, files }
    })
  }

  // ---------- inside the lock ----------

  private locked<T>(fn: (index: Index) => Promise<T>): Promise<T> {
    const next = this.tail.then(async () => {
      this.index ??= await this.open()
      return fn(this.index)
    })
    this.tail = next.catch(() => undefined)
    return next
  }

  /** The first operation: reads the index, settles the runs a crash cut off, and cleans up. */
  private async open(): Promise<Index> {
    // An index that cannot be read knows no owners, so every file goes.
    const index = parseIndex(await readJson<unknown>(this.indexPath, null).catch(() => null))
    try {
      if (!(await this.ownRoot())) return index
      for (const id of Object.keys(index.runs)) {
        await this.settle(index, id).catch((err) => console.error('Could not settle a saved chat folder:', err))
      }
      await this.saveAndCleanUp(index)
    } catch (err) {
      console.error('Could not clean up the saved chats of fast resume:', err)
    }
    return index
  }

  private limitBytes(): number {
    return this.opts.settings().maxGB * GB
  }

  private async save(index: Index): Promise<void> {
    // Never through a link in place of the root.
    if (!(await this.ownRoot())) throw new Error(`${this.opts.root} is not a folder of the app.`)
    await (this.opts.writeIndex ?? writeJsonAtomic)(this.indexPath, index)
  }

  /** Writes what is about to be deleted, deletes it, applies the limit and writes the result. */
  private async saveAndCleanUp(index: Index): Promise<void> {
    if (!(await this.ownRoot())) return
    const log = (err: unknown): void => console.error('Could not save the list of saved chats:', err)
    // When the list cannot be written the files go all the same.
    await this.save(index).catch(log)
    const before = JSON.stringify(index)
    await this.deletePending(index)
    for (const folder of await this.folders()) await this.sweepFolder(index, folder)
    await this.evict(index, this.limitBytes())
    for (const folder of await this.folders()) await this.removeIfEmpty(index, folder)
    if (JSON.stringify(index) !== before) await this.save(index).catch(log)
  }

  private active(index: Index, folder: string): RunRecord[] {
    return Object.values(index.runs).filter((r) => r.folder === folder)
  }

  /** A file must go. `purge`: for good, so also when a running server writes it again (its text is a deleted chat's). */
  private doom(index: Index, key: string, purge = true): void {
    const [folder, name] = splitKey(key)
    delete index.files[key]
    if (!index.pending.includes(key)) index.pending.push(key)
    for (const run of this.active(index, folder)) {
      run.present = run.present.filter((n) => n !== name)
      if (purge && !run.purged.includes(name)) run.purged.push(name)
    }
  }

  /** New in a run: not there at its start, or (written by another run meanwhile) not given an owner yet. */
  private isNew(index: Index, run: RunRecord, name: string): boolean {
    return !run.present.includes(name) || !index.files[keyOf(run.folder, name)]
  }

  private async doomNewFiles(index: Index, run: RunRecord): Promise<void> {
    for (const f of (await this.read(run.folder)).files) {
      if (this.isNew(index, run, f.name)) this.doom(index, keyOf(run.folder, f.name))
    }
  }

  /** Ends a run's record: its new files get the owners of every run on that folder, or are marked to go. */
  private async settle(index: Index, instanceId: string): Promise<void> {
    const run = index.runs[instanceId]
    const { files } = await this.read(run.folder)
    const owners = this.active(index, run.folder).flatMap((r) => r.owners)
    delete index.runs[instanceId]
    for (const { name } of files) {
      const key = keyOf(run.folder, name)
      if (index.pending.includes(key)) continue
      const isNew = this.isNew(index, run, name)
      if (run.purged.includes(name) || (run.discard && isNew)) this.doom(index, key)
      else if (isNew) index.files[key] = [...new Set([...(index.files[key] ?? []), ...(owners.length ? owners : ['other'])])]
    }
  }

  private async deletePending(index: Index): Promise<void> {
    const left: string[] = []
    for (const key of index.pending) if (!(await this.unlinkOwn(...splitKey(key)))) left.push(key)
    index.pending = left
  }

  /** In a folder no run uses: temporary files and files without a known owner go. Returns what is there now. */
  private async sweepFolder(index: Index, folder: string): Promise<FolderContent> {
    const content = await this.read(folder)
    if (this.active(index, folder).length) return content
    const temps: FoundFile[] = []
    for (const f of content.temps) if (!(await this.unlinkOwn(folder, f.name))) temps.push(f)
    const files: FoundFile[] = []
    for (const f of content.files) {
      const key = keyOf(folder, f.name)
      if (index.files[key]) files.push(f)
      else if (!(await this.unlinkOwn(folder, f.name))) {
        this.doom(index, key)
        files.push(f)
      }
    }
    // Files llama-server replaced or dropped itself.
    const there = new Set(files.map((f) => keyOf(folder, f.name)))
    for (const key of Object.keys(index.files)) if (key.startsWith(`${folder}/`) && !there.has(key)) delete index.files[key]
    return { ...content, files, temps }
  }

  /**
   * Bytes in use by the folders other than `except`. With `except` (a load is being given its room) a folder with a run also
   * counts what that run may write when it closes; not its whole limit, or the first model loaded would leave nothing for
   * a second one.
   */
  private async usedBytes(index: Index, except?: string): Promise<number> {
    let total = 0
    for (const folder of await this.folders()) {
      if (folder === except) continue
      const { files, temps } = await this.read(folder)
      const size = [...files, ...temps].reduce((sum, f) => sum + f.size, 0)
      const runs = Object.keys(index.runs).filter((id) => index.runs[id].folder === folder)
      const most = Math.max(0, ...runs.map((id) => this.granted.get(id) ?? 0))
      total += except === undefined ? size : Math.max(size, Math.min(size + ONE_CLOSE_BYTES, most))
    }
    return total
  }

  /**
   * Deletes the least recently used files until the folders (other than `except`) are under `target` bytes. Folders with a
   * run are left alone: llama-server keeps its own limit there.
   */
  private async evict(index: Index, target: number, except?: string): Promise<void> {
    let total = await this.usedBytes(index, except)
    if (total <= target) return
    const candidates: { key: string; size: number; mtimeMs: number }[] = []
    for (const folder of await this.folders()) {
      if (folder === except || this.active(index, folder).length) continue
      for (const f of (await this.read(folder)).files) candidates.push({ key: keyOf(folder, f.name), size: f.size, mtimeMs: f.mtimeMs })
    }
    candidates.sort((a, b) => a.mtimeMs - b.mtimeMs)
    for (const c of candidates) {
      if (total <= target) return
      if (await this.unlinkOwn(...splitKey(c.key))) {
        delete index.files[c.key]
        total -= c.size
      } else this.doom(index, c.key)
    }
  }

  private async removeIfEmpty(index: Index, folder: string): Promise<void> {
    if (this.active(index, folder).length) return
    const { files, temps, rest } = await this.read(folder)
    if (files.length || temps.length || rest.some((n) => n !== LOCK_FILE) || !(await this.ownFolder(folder))) return
    const dir = join(this.opts.root, folder)
    try {
      if (rest.length) {
        if (!(await fs.lstat(join(dir, LOCK_FILE))).isFile()) return
        await fs.unlink(join(dir, LOCK_FILE))
      }
      // Fails when something is in it after all.
      await fs.rmdir(dir)
    } catch {
      // tried again at the next clean-up
    }
  }

  // ---------- the files ----------

  private ownRoot(): Promise<boolean> {
    return isRealFolder(this.opts.root)
  }

  private async ownFolder(folder: string): Promise<boolean> {
    return FOLDER_NAME.test(folder) && (await this.ownRoot()) && (await isRealFolder(join(this.opts.root, folder)))
  }

  private async folders(): Promise<string[]> {
    if (!(await this.ownRoot())) return []
    const out: string[] = []
    for (const name of await fs.readdir(this.opts.root)) if (FOLDER_NAME.test(name) && (await this.ownFolder(name))) out.push(name)
    return out
  }

  private async read(folder: string): Promise<FolderContent> {
    const out: FolderContent = { files: [], temps: [], rest: [] }
    if (!(await this.ownFolder(folder))) return out
    const dir = join(this.opts.root, folder)
    for (const name of await fs.readdir(dir)) {
      const list = CACHE_FILE.test(name) ? out.files : TEMP_FILE.test(name) ? out.temps : null
      let s: Stats | null = null
      if (list) {
        try {
          s = await fs.lstat(join(dir, name))
        } catch (err) {
          // Renamed or replaced by llama-server since the folder was read.
          if (isMissing(err)) continue
          throw err
        }
      }
      if (list && s?.isFile()) list.push({ name, size: s.size, mtimeMs: s.mtimeMs })
      else out.rest.push(name)
    }
    return out
  }

  /** Deletes one cache file. True when it is gone, or is not one of ours; false when it could not be deleted now. */
  private async unlinkOwn(folder: string, name: string): Promise<boolean> {
    if (!CACHE_FILE.test(name) && !TEMP_FILE.test(name)) return true
    try {
      if (!(await this.ownFolder(folder))) return true
      const path = join(this.opts.root, folder, name)
      if (!(await fs.lstat(path)).isFile()) return true
      await fs.unlink(path)
      return true
    } catch (err) {
      return isMissing(err)
    }
  }
}

/** A folder itself, not a link or junction to one. Throws when it cannot be told. */
async function isRealFolder(path: string): Promise<boolean> {
  try {
    const s = await fs.lstat(path)
    return s.isDirectory() && !s.isSymbolicLink()
  } catch (err) {
    if (isMissing(err)) return false
    throw err
  }
}

async function freeBytesOf(dir: string): Promise<number> {
  const s = await fs.statfs(dir)
  return s.bavail * s.bsize
}
