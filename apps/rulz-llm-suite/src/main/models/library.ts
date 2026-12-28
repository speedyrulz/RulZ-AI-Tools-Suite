import { promises as fs, watch, type FSWatcher } from 'node:fs'
import { basename, dirname, join, relative, sep } from 'node:path'
import type { AdapterEntry, BasaltPack, GgufInfo, ModelEntry, SidecarFile } from '@shared/types'
import { DRAFT_PREFIX, draftKind, draftKindOfArchitecture } from '@shared/draft'
import { PLE_TENSOR } from '@shared/ple'
export { draftKind, PLE_TENSOR }
import { basaltPartPath, readBasaltHeader, readBasaltPack } from '../basalt/pack'
import { readJson, writeJsonAtomic } from '../util/jsonFile'
import { withoutTensorSizes } from './catalog'
import { type GgufHeader, infoFromHeaders, QUANT_TAGS, readGgufHeaderAsync } from './gguf'

export interface ScannedFile {
  path: string
  sizeBytes: number
  mtimeMs: number
  info: GgufInfo | null
  error?: string
  /** Only for a .basalt file. */
  basalt?: PackFile
}

/** What a .basalt file is in its pack. */
export interface PackFile {
  /** 0 = the first (or only) file. */
  part: number
  /** How many files the pack is split into; 1 when the header cannot be read. */
  parts: number
  /** Only for the first file, and only when the whole pack can be read. */
  pack?: BasaltPack
}

export type FileKind = 'model' | 'mmproj' | 'draft' | 'adapter' | 'shard' | 'ple'

/** A GGUF that holds only a per-layer embedding table: a companion of a model, never a model of its own. */
export function isPleOnly(info: GgufInfo | null): boolean {
  const names = info?.tensorSizes ? Object.keys(info.tensorSizes) : []
  return names.length === 1 && names[0] === PLE_TENSOR
}

const SHARD_RE = /-(\d{5})-of-(\d{5})\.gguf$/i

/** A Basalt pack, whichever of its files. */
const isPackFile = (path: string): boolean => /\.basalt$/i.test(path)

export function classifyFile(fileName: string, info: GgufInfo | null): FileKind {
  const shard = fileName.match(SHARD_RE)
  if (shard && Number(shard[1]) !== 1) return 'shard'
  if (info?.architecture === 'clip' || info?.type === 'mmproj' || /mmproj/i.test(fileName)) return 'mmproj'
  // An architecture only draft heads have settles it, whatever the file is called.
  if (draftKindOfArchitecture(info?.architecture)) return 'draft'
  // A draft head is tiny next to its model; a full model with "MTP" in its name stays a model.
  if (draftKind(fileName) && (DRAFT_PREFIX.test(fileName) || info?.architecture?.endsWith('-assistant'))) return 'draft'
  if (info?.type === 'adapter') return 'adapter'
  if (isPleOnly(info)) return 'ple'
  return 'model'
}

/** The file name without its extension and part number. The files of a split pack are NAME-01.basalt, NAME-02.basalt, ... */
export function displayName(fileName: string): string {
  return fileName.replace(SHARD_RE, '').replace(/\.gguf$|(?:-01)?\.basalt$/i, '')
}

function toId(root: string, path: string): string {
  return relative(root, path).split(sep).join('/')
}

/** Words that name a file's role or precision rather than the model it belongs to. */
const NOT_MODEL_WORDS = new Set(['mmproj', 'draft', 'ple', 'model', 'i1', 'f16', 'f32', 'bf16', 'fp16', 'fp32', 'fp8'])

/**
 * The model a file belongs to, as name tokens: "mmproj-gemma-3-12b-it-f16" and
 * "gemma-3-12b-it-Q4_K_M" both give gemma/3/12b/it. Empty for generic names like "mmproj-BF16".
 */
export function modelTokens(fileName: string): string[] {
  const base = displayName(fileName)
    .replace(/\s*\(\d+\)$/, '') // "(1)" left by a repeated download
    .replace(QUANT_TAGS, '')
    .toLowerCase()
  return base.split(/[^a-z0-9]+/).filter((t) => t && !NOT_MODEL_WORDS.has(t) && !draftKind(t))
}

const isPrefix = (a: string[], b: string[]): boolean => a.length <= b.length && a.every((t, i) => t === b[i])

/** The model tokens of a file's name. */
type TokensOf = (f: ScannedFile) => string[]

/** How well a sidecar's name fits a model: 2 = same model, 0 = says nothing, -1 = another model. */
function nameFit(sidecar: ScannedFile, model: ScannedFile, tokensOf: TokensOf): number {
  const s = tokensOf(sidecar)
  const m = tokensOf(model)
  // Projectors converted with their model usually carry its general.name, even when the file is just "mmproj-F16".
  const sameName = !!sidecar.info?.name && sidecar.info.name.toLowerCase() === model.info?.name?.toLowerCase()
  if ((s.length && (isPrefix(s, m) || isPrefix(m, s))) || sameName) return 2
  return s.length ? -1 : 0
}

/** True when every model base name extends another, as with several quants of one model in its own folder. */
function oneModelFamily(models: ScannedFile[], tokensOf: TokensOf): boolean {
  const bases = models.map(tokensOf).sort((a, b) => a.length - b.length)
  return bases.every((b, i) => i === 0 || isPrefix(bases[i - 1], b))
}

/**
 * The Basalt packs among the scanned files, one entry per pack. A pack holds its drafter and its vision encoder itself, so
 * it has no sidecars.
 */
function groupPacks(root: string, packs: ScannedFile[]): ModelEntry[] {
  const byPath = new Map(packs.map((f) => [f.path.toLowerCase(), f]))
  const firsts = packs
    .filter((f) => !f.basalt?.part)
    .map((first) => {
      const later = Array.from({ length: (first.basalt?.parts ?? 1) - 1 }, (_, i) => byPath.get(basaltPartPath(first.path, i + 1)?.toLowerCase() ?? ''))
      // A whole pack of its own that only has such a name stays a model: deleting this one must not delete it.
      return { first, later: later.filter((f) => f !== undefined && !f.basalt?.pack) as ScannedFile[] }
    })
  // A later file whose own header cannot be read is not a model of its own either: its pack says what is wrong with it.
  const claimed = new Set(firsts.flatMap((p) => p.later))
  return firsts
    .filter((p) => !claimed.has(p.first))
    .map(({ first, later }): ModelEntry => {
      const files = [first, ...later]
      const folder = toId(root, dirname(first.path))
      return {
        id: toId(root, first.path),
        name: displayName(basename(first.path)),
        folder: folder === '.' ? '' : folder,
        path: first.path,
        files: files.map((f) => f.path),
        sizeBytes: files.reduce((sum, f) => sum + f.sizeBytes, 0),
        info: first.info,
        error: first.error,
        modifiedAt: Math.max(...files.map((f) => f.mtimeMs)),
        engine: 'basalt',
        ...(first.basalt?.pack ? { basalt: first.basalt.pack } : {})
      }
    })
}

/** Groups scanned files into models: GGUF files with their shards and same-folder sidecars, and Basalt packs. Pure; unit-tested. */
export function groupModels(root: string, scanned: ScannedFile[]): ModelEntry[] {
  // Packs are kept out of everything below: next to one, a GGUF model keeps the projector and the draft it has without it.
  const files = scanned.filter((f) => !isPackFile(f.path))
  const byDir = new Map<string, ScannedFile[]>()
  for (const f of files) {
    const d = dirname(f.path)
    const list = byDir.get(d)
    if (list) list.push(f)
    else byDir.set(d, [f])
  }
  // Every model is compared with every sidecar of its folder, so each name is only taken apart once.
  const tokens = new Map<string, string[]>()
  const tokensOf: TokensOf = (f) => {
    let t = tokens.get(f.path)
    if (!t) tokens.set(f.path, (t = modelTokens(basename(f.path))))
    return t
  }

  // A draft can sit in a folder of its own, or next to one that fits the model better: it is still a choice.
  const drafts = files
    .filter((f) => classifyFile(basename(f.path), f.info) === 'draft')
    .map((f): SidecarFile => ({ path: f.path, sizeBytes: f.sizeBytes, kind: draftKind(basename(f.path), f.info?.architecture) }))

  const models: ModelEntry[] = []
  for (const [dir, dirFiles] of byDir) {
    const kinds = dirFiles
      .map((f) => ({ f, kind: classifyFile(basename(f.path), f.info) }))
      .sort((a, b) => basename(a.f.path).localeCompare(basename(b.f.path)))
    const modelFiles = kinds.filter((k) => k.kind === 'model').map((k) => k.f)
    // Generic sidecars ("mmproj-BF16") only go with a folder that holds one model. In a shared
    // folder such as a flat C:\LLM they could belong to any model, and a wrong projector fails the load.
    const anyFits = oneModelFamily(modelFiles, tokensOf)
    const sidecar = (kind: FileKind, model: ScannedFile): SidecarFile | undefined => {
      let best: { f: ScannedFile; fit: number } | undefined
      for (const k of kinds) {
        if (k.kind !== kind) continue
        const fit = nameFit(k.f, model, tokensOf)
        if (!best || fit > best.fit) best = { f: k.f, fit }
      }
      if (!best || (best.fit < 2 && !anyFits)) return undefined
      const out: SidecarFile = { path: best.f.path, sizeBytes: best.f.sizeBytes }
      if (kind === 'draft') out.kind = draftKind(basename(best.f.path), best.f.info?.architecture)
      return out
    }
    // A PLE table only goes with a model of its architecture that does not hold the table itself.
    const pleFor = (model: ScannedFile): SidecarFile | undefined => {
      if (!model.info || model.info.tensorSizes?.[PLE_TENSOR] !== undefined) return undefined
      const ple = sidecar('ple', model)
      const file = ple && dirFiles.find((d) => d.path === ple.path)
      return file?.info?.architecture === model.info.architecture ? ple : undefined
    }

    for (const { f, kind } of kinds) {
      if (kind !== 'model') continue
      const mmproj = sidecar('mmproj', f)
      const draftFile = sidecar('draft', f)
      const ple = pleFor(f)
      const name = basename(f.path)
      const shardMatch = name.match(SHARD_RE)
      let shardFiles = [f]
      if (shardMatch) {
        const prefix = name.slice(0, shardMatch.index)
        shardFiles = dirFiles
          .filter((o) => {
            const m = basename(o.path).match(SHARD_RE)
            return m && basename(o.path).slice(0, m.index) === prefix && m[2] === shardMatch[2]
          })
          .sort((a, b) => a.path.localeCompare(b.path))
      }
      const folder = toId(root, dir)
      models.push({
        id: toId(root, f.path),
        name: displayName(name),
        folder: folder === '.' ? '' : folder,
        path: f.path,
        files: shardFiles.map((s) => s.path),
        sizeBytes: shardFiles.reduce((sum, s) => sum + s.sizeBytes, 0),
        mmproj,
        ...(ple ? { ple } : {}),
        // Built-in MTP layers were trained with the model, so they win over a separate head.
        draft: f.info?.mtpLayers ? { path: f.path, sizeBytes: 0, kind: 'mtp', builtIn: true } : draftFile,
        draftSidecar: draftFile,
        ...(drafts.length ? { libraryDrafts: drafts } : {}),
        info: f.info,
        error: f.error,
        modifiedAt: Math.max(...shardFiles.map((s) => s.mtimeMs))
      })
    }
  }
  models.push(...groupPacks(root, scanned.filter((f) => isPackFile(f.path))))
  return models.sort((a, b) => a.id.localeCompare(b.id))
}

/** The LoRA adapter files among the scanned ones (never listed as models). Pure; unit-tested. */
export function groupAdapters(root: string, files: ScannedFile[]): AdapterEntry[] {
  return files
    .filter((f) => !isPackFile(f.path) && classifyFile(basename(f.path), f.info) === 'adapter')
    .map((f) => ({
      id: toId(root, f.path),
      name: displayName(basename(f.path)),
      path: f.path,
      sizeBytes: f.sizeBytes,
      architecture: f.info?.architecture ?? 'unknown',
      info: f.info,
      error: f.error,
      modifiedAt: f.mtimeMs
    }))
    .sort((a, b) => a.id.localeCompare(b.id))
}

async function walk(dir: string, depth: number, out: { path: string; size: number; mtimeMs: number }[]): Promise<void> {
  if (depth > 8) return
  let entries
  try {
    entries = await fs.readdir(dir, { withFileTypes: true })
  } catch {
    return
  }
  for (const e of entries) {
    if (e.name.startsWith('.')) continue
    const full = join(dir, e.name)
    let isDir = e.isDirectory()
    let isFile = e.isFile()
    if (e.isSymbolicLink()) {
      const st = await fs.stat(full).catch(() => null)
      isDir = !!st?.isDirectory()
      isFile = !!st?.isFile()
    }
    // Some folders are themselves named "*.gguf", so the isFile check matters.
    if (isDir) await walk(full, depth + 1, out)
    else if (isFile && (/\.gguf$/i.test(e.name) || isPackFile(e.name))) {
      const st = await fs.stat(full).catch(() => null)
      if (st) out.push({ path: full, size: st.size, mtimeMs: st.mtimeMs })
    }
  }
}

/** Bump when GgufInfo gains fields or its derivation changes, so cached metadata is re-read. */
const CACHE_VERSION = 9
/** The same for what is read from .basalt files, so that a change there does not read every GGUF again. */
const PACK_CACHE_VERSION = 1

interface CacheEntry {
  v?: number
  size: number
  mtimeMs: number
  info: GgufInfo | null
  error?: string
  /** For a split model's first shard: sizes and dates of the other shards when it was read. */
  shards?: string
  /** For a .basalt file. */
  basalt?: PackFile
}

interface FoundFile {
  path: string
  size: number
  mtimeMs: number
}

const SHARD_TAIL = /^-(\d{5})-of-(\d{5})\.gguf$/i

/** The other files of a split model, for its first shard (the one with the metadata). */
export function otherShards<T extends { path: string }>(path: string, found: T[]): T[] {
  const m = basename(path).match(SHARD_RE)
  if (!m || Number(m[1]) !== 1) return []
  const prefix = path.slice(0, path.length - m[0].length)
  return found
    .filter((o) => o.path !== path && o.path.startsWith(prefix) && SHARD_TAIL.exec(o.path.slice(prefix.length))?.[2] === m[2])
    .sort((a, b) => a.path.localeCompare(b.path))
}

/** The other files beside the first one of a split pack. */
function otherPackFiles<T extends { path: string }>(path: string, found: T[]): T[] {
  const first = /-01\.basalt$/.exec(path)
  if (!first) return []
  const prefix = path.slice(0, first.index).toLowerCase()
  return found.filter((o) => o.path !== path && o.path.toLowerCase().startsWith(prefix) && /^-\d\d\.basalt$/i.test(o.path.slice(prefix.length)))
}

/** Split shards only hold a short header and their tensor list, so a small first read covers them. */
const SHARD_FIRST_READ = 1 << 20

/** The file could not be opened or read (locked, no permission), which says nothing about what is in it. */
const isFsError = (err: unknown): boolean => typeof (err as NodeJS.ErrnoException)?.code === 'string'

/** `unread`: a shard could not be opened, so the info is incomplete for now. */
async function ggufInfo(path: string, shards: string[]): Promise<{ info: GgufInfo; unread: boolean }> {
  const header = await readGgufHeaderAsync(path)
  const others: (GgufHeader | null)[] = []
  let unread = false
  for (const s of shards) {
    others.push(
      await readGgufHeaderAsync(s, SHARD_FIRST_READ).catch((err) => {
        unread ||= isFsError(err)
        return null // a shard still downloading
      })
    )
  }
  return { info: infoFromHeaders(header, others, basename(path)), unread }
}

/** What a .basalt file is. Its description is megabytes of JSON, so it is only read for the first file, and once per change. */
async function packInfo(path: string): Promise<Pick<CacheEntry, 'info' | 'error' | 'basalt'> & { unread: boolean }> {
  let basalt: PackFile = { part: 0, parts: 1 }
  try {
    const { header } = await readBasaltHeader(path)
    basalt = { part: header.part, parts: header.extraParts + 1 }
    if (header.part) return { info: null, basalt, unread: false }
    const { info, pack } = await readBasaltPack(path)
    return { info, basalt: { ...basalt, pack }, unread: false }
  } catch (err) {
    return { info: null, error: (err as Error).message, basalt, unread: isFsError(err) }
  }
}

/** Files that downloaders and editors write before or while saving the real one. */
const TEMP_FILE = /(\.(part|partial|tmp|temp|crdownload|download|incomplete|aria2)|~)$/i

/**
 * What the window would see of a list, to tell whether it changed. The tensor sizes are not sent and are most of the text, so
 * only whether they are known counts (an estimate made without them is out of date once they are).
 */
const signature = (root: string, list: { info: GgufInfo | null }[]): string =>
  JSON.stringify([root, list.map((e) => !!e.info?.tensorSizes), withoutTensorSizes(list)])

/** Scans the models folder, caches the files' metadata, and watches for changes. */
export class ModelLibrary {
  private models: ModelEntry[] = []
  private adapters: AdapterEntry[] = []
  /** The signatures of the lists last given to the callbacks; null before the first scan, which is always published. */
  private published: { models: string | null; adapters: string | null } = { models: null, adapters: null }
  private cache: Record<string, CacheEntry> = {}
  private cacheLoaded = false
  private watcher: FSWatcher | null = null
  private watchedDir = ''
  private debounce: NodeJS.Timeout | null = null
  /** `started`: it may have listed the folder already. `again`: the scan that follows it, for those who asked since. */
  private scanning: { root: string; promise: Promise<ModelEntry[]>; started: boolean; again: Promise<ModelEntry[]> | null } | null = null

  constructor(
    private readonly cachePath: string,
    private readonly getRoot: () => string,
    /** Called after the first scan, and after a later one only when its list differs. */
    private readonly onChange: (models: ModelEntry[]) => void,
    private readonly onAdaptersChange: (adapters: AdapterEntry[]) => void = () => undefined
  ) {}

  list(): ModelEntry[] {
    return this.models
  }

  get(id: string): ModelEntry | undefined {
    return this.models.find((m) => m.id === id)
  }

  listAdapters(): AdapterEntry[] {
    return this.adapters
  }

  getAdapter(id: string): AdapterEntry | undefined {
    return this.adapters.find((a) => a.id === id)
  }

  scan(): Promise<ModelEntry[]> {
    const root = this.getRoot()
    const cur = this.scanning
    if (cur?.root === root) {
      if (!cur.started) return cur.promise
      // Files added since the running scan listed the folder need another one.
      cur.again ??= cur.promise.then(() => undefined, () => undefined).then(() => this.scan())
      return cur.again
    }
    // A scan of the previous folder may still be running; this one starts after it, so the
    // new folder's models are the ones that end up shown.
    const before = cur?.promise.catch(() => undefined) ?? Promise.resolve()
    const run: NonNullable<ModelLibrary['scanning']> = {
      root,
      promise: before.then(() => {
        run.started = true
        return this.doScan(root)
      }),
      started: false,
      again: null
    }
    this.scanning = run
    const done = (): void => {
      if (this.scanning !== run) return
      this.scanning = null
      // The folder changed during the scan without anyone asking for a new one.
      if (this.getRoot() !== root) void this.scan().catch(() => undefined)
    }
    void run.promise.then(done, done)
    return run.promise
  }

  private async doScan(root: string): Promise<ModelEntry[]> {
    if (!this.cacheLoaded) {
      // Only a cache: if it can't be read, the headers are read again and the file rewritten.
      this.cache = await readJson<Record<string, CacheEntry>>(this.cachePath, {}).catch(() => ({}))
      this.cacheLoaded = true
    }
    const found: FoundFile[] = []
    await walk(root, 0, found)

    let dirty = false
    const seen = new Set<string>()
    const files: ScannedFile[] = []
    for (const f of found) {
      seen.add(f.path)
      let entry = this.cache[f.path]
      const isPack = isPackFile(f.path)
      const version = isPack ? PACK_CACHE_VERSION : CACHE_VERSION
      const shards = isPack ? otherPackFiles(f.path, found) : otherShards(f.path, found)
      const shardSig = shards.length ? shards.map((s) => `${s.size}:${s.mtimeMs}`).join(',') : undefined
      if (
        !entry ||
        entry.v !== version ||
        entry.size !== f.size ||
        entry.mtimeMs !== f.mtimeMs ||
        entry.shards !== shardSig
      ) {
        const shard = basename(f.path).match(SHARD_RE)
        let unread = false
        if (isPack) {
          const got = await packInfo(f.path)
          unread = got.unread
          entry = { v: version, size: f.size, mtimeMs: f.mtimeMs, shards: shardSig, info: got.info, error: got.error, basalt: got.basalt }
        } else if (shard && Number(shard[1]) !== 1) {
          entry = { v: CACHE_VERSION, size: f.size, mtimeMs: f.mtimeMs, info: null }
        } else {
          const base = { v: CACHE_VERSION, size: f.size, mtimeMs: f.mtimeMs, shards: shardSig }
          try {
            const got = await ggufInfo(f.path, shards.map((s) => s.path))
            entry = { ...base, info: got.info }
            unread = got.unread
          } catch (err) {
            unread = isFsError(err)
            entry = { ...base, info: null, error: (err as Error).message }
          }
        }
        // A file that is only locked right now is read again by the next scan.
        if (!unread) {
          this.cache[f.path] = entry
          dirty = true
        }
        await new Promise((r) => setImmediate(r))
      }
      files.push({ path: f.path, sizeBytes: f.size, mtimeMs: f.mtimeMs, info: entry.info, error: entry.error, ...(entry.basalt ? { basalt: entry.basalt } : {}) })
    }
    // Only this folder's entries: a plain prefix would also drop a sibling's, like C:\LLM2 for C:\LLM.
    const under = root.endsWith(sep) ? root : root + sep
    for (const p of Object.keys(this.cache)) {
      if (!seen.has(p) && p.startsWith(under)) {
        delete this.cache[p]
        dirty = true
      }
    }
    if (dirty) await writeJsonAtomic(this.cachePath, this.cache).catch((err) => console.warn(`Could not save the model scan cache: ${(err as Error).message}`))

    const models = groupModels(root, files)
    const adapters = groupAdapters(root, files)
    // The models folder changed while this scan ran; the scan of the new folder publishes instead.
    if (this.getRoot() !== root) return models
    this.models = models
    this.adapters = adapters
    this.ensureWatcher(root)
    // Most scans find nothing new (a finished download is scanned twice, for one).
    const modelsSig = signature(root, models)
    if (modelsSig !== this.published.models) {
      this.published.models = modelsSig
      this.onChange(this.models)
    }
    const adaptersSig = signature(root, adapters)
    if (adaptersSig !== this.published.adapters) {
      this.published.adapters = adaptersSig
      this.onAdaptersChange(this.adapters)
    }
    return this.models
  }

  private ensureWatcher(root: string): void {
    if (this.watcher && this.watchedDir === root) return
    this.watcher?.close()
    this.watcher = null
    this.watchedDir = root
    try {
      this.watcher = watch(root, { recursive: true }, (_event, file) => {
        // Partial downloads change constantly; the finished file's rename triggers the scan.
        // Anything else counts, including folders with dots in their names ("Qwen3.5").
        const name = String(file ?? '')
        if (name && TEMP_FILE.test(name)) return
        if (this.debounce) clearTimeout(this.debounce)
        this.debounce = setTimeout(() => void this.scan().catch(() => undefined), 2000)
      })
      this.watcher.on('error', () => {
        this.watcher?.close()
        this.watcher = null
      })
    } catch {
      this.watcher = null
    }
  }

  dispose(): void {
    this.watcher?.close()
    if (this.debounce) clearTimeout(this.debounce)
  }
}
