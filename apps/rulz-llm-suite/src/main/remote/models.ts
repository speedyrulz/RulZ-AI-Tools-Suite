// Remote model definitions (docs/vast-design.md, section 6): saved in remote-models.json, shown as ModelEntry, and
// turned into the list of files a rental needs.
import { statSync } from 'node:fs'
import { basename } from 'node:path'
import {
  engineOfSource,
  isRemoteModelId,
  ninferArtifactOf,
  NINFER_CAPACITY_KEEP,
  ninferSourceProblem,
  NINFER_FILE,
  REMOTE_MODEL_PREFIX,
  REMOTE_SLUG,
  withCapacity,
  withQuality,
  type NinferCapacity,
  type NinferQuality,
  type RemoteModelArch,
  type RemoteModelDef,
  type RemoteModelSource
} from '@shared/remote'
import type { AdapterEntry, LoadConfig, ModelEntry } from '@shared/types'
import { readJson, writeJsonAtomic } from '../util/jsonFile'
import { FILE_NAME_RE } from './ssh'

export const REMOTE_FOLDER = 'vast.ai'

// ---------- Validation ----------

export const REPO_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/
export const REVISION_RE = /^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$/

/** A path inside a repo: no empty, `.` or `..` parts, no backslash or control characters. Returns it without a leading slash. */
function cleanRepoPath(raw: unknown, what: string, required: boolean, ninfer = false): string {
  const s = typeof raw === 'string' ? raw.trim().replace(/^\/+/, '') : ''
  if (!s) {
    if (required) throw new Error(`${what} is empty.`)
    return ''
  }
  // eslint-disable-next-line no-control-regex
  if (/[\\\u0000-\u001f]/.test(s)) throw new Error(`${what} has characters that are not allowed.`)
  const parts = s.split('/')
  if (parts.some((p) => !p || p === '.' || p === '..')) throw new Error(`${what} must not contain empty parts or "..".`)
  if (!/\.gguf$/i.test(s) && !(ninfer && NINFER_FILE.test(s))) throw new Error(ninfer ? `${what} must be a .gguf or .ninfer file.` : `${what} must be a .gguf file.`)
  return s
}

export function validateSource(raw: unknown): RemoteModelSource {
  const r = (raw ?? {}) as Record<string, unknown>
  if (r.kind === 'local') {
    const id = typeof r.modelId === 'string' ? r.modelId.trim() : ''
    if (!id) throw new Error('Choose a model from the library.')
    if (isRemoteModelId(id)) throw new Error('A remote model cannot be made from another remote model.')
    if (/\.basalt$/i.test(id)) throw new Error(`${basename(id)} is a Basalt pack, which runs on this PC only. Choose a GGUF model for a rental.`)
    return { kind: 'local', modelId: id }
  }
  if (r.kind === 'hf') {
    const repo = typeof r.repo === 'string' ? r.repo.trim() : ''
    if (!REPO_RE.test(repo) || repo.includes('..')) throw new Error('The repository must look like owner/name.')
    const revision = typeof r.revision === 'string' && r.revision.trim() ? r.revision.trim() : 'main'
    if (!REVISION_RE.test(revision) || revision.includes('..')) throw new Error('The revision is not valid.')
    const src: RemoteModelSource = {
      kind: 'hf',
      repo,
      bucket: r.bucket === true,
      revision,
      file: cleanRepoPath(r.file, 'The file', true, true),
      mmproj: cleanRepoPath(r.mmproj, 'The projector file', false)
    }
    const problem = ninferSourceProblem(src)
    if (problem) throw new Error(problem)
    return src
  }
  throw new Error('The model source must be a library model or a Hugging Face file.')
}

/** What a read architecture belongs to: the file it was read from. Same key = the same bytes, so the read still holds. */
export function archSourceKey(src: RemoteModelSource): string {
  return src.kind === 'hf' ? JSON.stringify([src.repo, src.bucket, src.revision, src.file]) : ''
}

/** A stored architecture, or undefined when it does not look like one. */
export function cleanArch(raw: unknown): RemoteModelArch | undefined {
  const r = (raw ?? {}) as Record<string, unknown>
  const architecture = typeof r.architecture === 'string' ? r.architecture.trim() : ''
  // llama.cpp names: lower case letters, digits, dot, dash, underscore.
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(architecture)) return undefined
  const name = typeof r.name === 'string' ? r.name.trim().slice(0, 200) : ''
  return name ? { architecture, name } : { architecture }
}

const count = (v: unknown, max = Number.MAX_SAFE_INTEGER): number | null => (typeof v === 'number' && Number.isSafeInteger(v) && v > 0 && v <= max ? v : null)
const gpuName = (v: unknown): string | null => (typeof v === 'string' && v.trim() && v.length <= 80 ? v.trim() : null)

/** Stored capacity records that look right, newest first, one per key, at most NINFER_CAPACITY_KEEP. */
export function cleanCapacity(raw: unknown): NinferCapacity[] {
  const valid: NinferCapacity[] = []
  for (const x of (Array.isArray(raw) ? raw : []).slice(0, 50)) {
    const r = (x ?? {}) as Record<string, unknown>
    const gpu = gpuName(r.gpu)
    const kv = typeof r.kv === 'string' && /^[a-z0-9_]{1,16}$/.test(r.kv) ? r.kv : null
    const parallel = count(r.parallel, 1024)
    const maxContext = count(r.maxContext, 1 << 24)
    const tokens = count(r.tokens)
    const at = count(r.at)
    if (!gpu || !kv || !parallel || !maxContext || !tokens || !at || typeof r.vision !== 'boolean' || typeof r.draft !== 'boolean') continue
    valid.push({ gpu, kv, vision: r.vision, draft: r.draft, parallel, maxContext, tokens, at })
  }
  // Oldest first, so each newer one replaces the record of its key and ends up in front.
  return valid.sort((a, b) => a.at - b.at).reduce<NinferCapacity[]>((list, c) => withCapacity(list, c), []).slice(0, NINFER_CAPACITY_KEEP)
}

/** Stored quality checks that look right, newest first, one per GPU. */
export function cleanQuality(raw: unknown): NinferQuality[] {
  const valid: NinferQuality[] = []
  for (const x of (Array.isArray(raw) ? raw : []).slice(0, 50)) {
    const r = (x ?? {}) as Record<string, unknown>
    const gpu = gpuName(r.gpu)
    const ok = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v > 0
    const scoredTokens = count(r.scoredTokens)
    const at = count(r.at)
    if (!gpu || !ok(r.perplexity) || !ok(r.seconds) || !scoredTokens || !at) continue
    valid.push({ gpu, perplexity: r.perplexity, scoredTokens, seconds: r.seconds, at })
  }
  return valid.sort((a, b) => a.at - b.at).reduce<NinferQuality[]>((list, q) => withQuality(list, q), [])
}

/** A folder name from a model name: lower case, [a-z0-9._-], at most 60 characters, unique among `taken`. */
export function makeSlug(name: string, taken: ReadonlySet<string>): string {
  let base = name
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, '-')
    .replace(/^[^a-z0-9]+/, '')
    .replace(/[-._]+$/, '')
    .slice(0, 52)
    .replace(/[-._]+$/, '')
  if (!base) base = 'model'
  let slug = base
  for (let n = 2; taken.has(REMOTE_MODEL_PREFIX + slug); n++) slug = `${base}-${n}`
  if (!REMOTE_SLUG.test(slug)) throw new Error('Could not make a folder name for this model.')
  return slug
}

export const slugOf = (modelId: string): string => modelId.slice(REMOTE_MODEL_PREFIX.length)

export type RemoteModelInput = Omit<RemoteModelDef, 'id' | 'createdAt'> & { id?: string }

// ---------- Store ----------

interface StoreFile {
  version: 1
  models: RemoteModelDef[]
}

export class RemoteModelStore {
  private defs: RemoteModelDef[] = []
  private loading: Promise<void> | null = null
  private failed = false
  /** Changes run one after another, so a background architecture read never writes over a save or delete (or the reverse). */
  private chain: Promise<unknown> = Promise.resolve()

  private serial<T>(job: () => Promise<T>): Promise<T> {
    const run = this.chain.then(job)
    this.chain = run.catch(() => undefined)
    return run
  }

  constructor(
    private readonly path: string,
    private readonly now: () => number = Date.now
  ) {}

  /** Why the list is empty although models may be saved; null = the file was read. */
  error(): string | null {
    return this.failed ? `The saved remote models (${this.path}) could not be read, maybe because another program has the file open. The app tries again every few seconds.` : null
  }

  /** Reads the file once; call it at start. Entries that do not validate are dropped. A read that failed is made again by the next call. */
  load(): Promise<void> {
    this.loading ??= (async () => {
      const file = await readJson<Partial<StoreFile>>(this.path, {})
      const kept: RemoteModelDef[] = []
      for (const d of Array.isArray(file.models) ? file.models : []) {
        try {
          kept.push(this.normalize(d, new Set(kept.map((k) => k.id))))
        } catch (err) {
          console.warn(`Dropped a remote model definition from ${this.path}: ${(err as Error).message}`)
        }
      }
      this.defs = kept
      this.failed = false
    })().catch((err) => {
      this.failed = true
      this.loading = null
      throw err
    })
    return this.loading
  }

  list(): RemoteModelDef[] {
    return this.defs.map((d) => structuredClone(d))
  }

  get(id: string): RemoteModelDef | undefined {
    const d = this.defs.find((x) => x.id === id)
    return d ? structuredClone(d) : undefined
  }

  private normalize(raw: unknown, taken: ReadonlySet<string>, createdAt = this.now()): RemoteModelDef {
    const r = (raw ?? {}) as Record<string, unknown>
    const name = typeof r.name === 'string' ? r.name.trim() : ''
    if (!name) throw new Error('Give the model a name.')
    if (name.length > 120) throw new Error('The name is too long.')
    const source = validateSource(r.source)
    let id = typeof r.id === 'string' && r.id ? r.id : ''
    if (id) {
      if (!id.startsWith(REMOTE_MODEL_PREFIX) || !REMOTE_SLUG.test(slugOf(id))) throw new Error('The model id is not valid.')
    } else {
      id = REMOTE_MODEL_PREFIX + makeSlug(name, taken)
    }
    const when = typeof r.createdAt === 'number' && Number.isFinite(r.createdAt) ? r.createdAt : createdAt
    // A NInfer file is not a GGUF: there is no architecture to read from it. What its loads and checks measured is kept.
    if (engineOfSource(source) === 'ninfer') {
      const def: RemoteModelDef = { id, name, source, createdAt: when, engine: 'ninfer' }
      const capacity = cleanCapacity(r.ninferCapacity)
      const quality = cleanQuality(r.ninferQuality)
      if (capacity.length) def.ninferCapacity = capacity
      if (quality.length) def.ninferQuality = quality
      return def
    }
    const arch = source.kind === 'hf' ? cleanArch(r.arch) : undefined
    return arch ? { id, name, source, createdAt: when, arch } : { id, name, source, createdAt: when }
  }

  save(input: RemoteModelInput): Promise<RemoteModelDef> {
    return this.serial(() => this.saveNow(input))
  }

  private async saveNow(input: RemoteModelInput): Promise<RemoteModelDef> {
    await this.load()
    const existing = input.id ? this.defs.find((d) => d.id === input.id) : undefined
    const others = new Set(this.defs.filter((d) => d !== existing).map((d) => d.id))
    // The architecture is never taken from the caller: it stays only while the file it was read from is the same.
    const same = !!existing && archSourceKey(existing.source) === archSourceKey(validateSource(input.source))
    const keep = same && existing.arch ? existing.arch : undefined
    // The measurements of a NInfer model are never taken from the caller either: they stay while it is the same file.
    const measured = { ninferCapacity: same ? existing.ninferCapacity : undefined, ninferQuality: same ? existing.ninferQuality : undefined }
    const def = this.normalize({ ...input, ...measured, arch: keep, createdAt: existing?.createdAt }, others)
    if (!existing && this.defs.some((d) => d.id === def.id)) throw new Error('A remote model with this id exists already.')
    const next = existing ? this.defs.map((d) => (d === existing ? def : d)) : [...this.defs, def]
    await this.persist(next)
    this.defs = next
    return structuredClone(def)
  }

  /** Stores the architecture read for a model, unless it was changed or removed while the read ran (`key` = archSourceKey at the start). */
  setArch(id: string, key: string, arch: RemoteModelArch): Promise<boolean> {
    return this.serial(() => this.setArchNow(id, key, arch))
  }

  private async setArchNow(id: string, key: string, arch: RemoteModelArch): Promise<boolean> {
    await this.load()
    const existing = this.defs.find((d) => d.id === id)
    const clean = cleanArch(arch)
    if (!existing || !clean || existing.source.kind !== 'hf' || existing.engine === 'ninfer' || archSourceKey(existing.source) !== key) return false
    const next = this.defs.map((d) => (d === existing ? { ...d, arch: clean } : d))
    await this.persist(next)
    this.defs = next
    return true
  }

  /** Keeps what a load of a NInfer model reported about its room for context. False when the model is gone or not NInfer. */
  addCapacity(id: string, rec: NinferCapacity): Promise<boolean> {
    return this.serial(() => this.measure(id, (d) => ({ ...d, ninferCapacity: withCapacity(d.ninferCapacity, rec) })))
  }

  /** Keeps a quality check of a NInfer model. False when the model is gone or not NInfer. */
  addQuality(id: string, rec: NinferQuality): Promise<boolean> {
    return this.serial(() => this.measure(id, (d) => ({ ...d, ninferQuality: withQuality(d.ninferQuality, rec) })))
  }

  private async measure(id: string, change: (d: RemoteModelDef) => RemoteModelDef): Promise<boolean> {
    await this.load()
    const existing = this.defs.find((d) => d.id === id)
    if (!existing || existing.engine !== 'ninfer') return false
    const def = this.normalize(change(existing), new Set(this.defs.filter((d) => d !== existing).map((d) => d.id)))
    const next = this.defs.map((d) => (d === existing ? def : d))
    await this.persist(next)
    this.defs = next
    return true
  }

  delete(id: string): Promise<boolean> {
    return this.serial(() => this.deleteNow(id))
  }

  private async deleteNow(id: string): Promise<boolean> {
    await this.load()
    if (!this.defs.some((d) => d.id === id)) return false
    const next = this.defs.filter((d) => d.id !== id)
    await this.persist(next)
    this.defs = next
    return true
  }

  private persist(models: RemoteModelDef[]): Promise<void> {
    const file: StoreFile = { version: 1, models }
    return writeJsonAtomic(this.path, file)
  }
}

// ---------- As a model in the lists ----------

/** The model as the lists show it. A library source copies its information; one that left the library says so. */
export function toModelEntry(def: RemoteModelDef, getModel: (id: string) => ModelEntry | undefined): ModelEntry {
  const base: ModelEntry = {
    id: def.id,
    name: def.name,
    folder: REMOTE_FOLDER,
    path: '',
    files: [],
    sizeBytes: 0,
    info: null,
    modifiedAt: def.createdAt,
    remote: true
  }
  const artifact = ninferArtifactOf(def.source)
  if (def.source.kind === 'hf' && artifact) {
    // NInfer: one file with everything (vision included); its size is known from the table, not read.
    return {
      ...base,
      path: `hf:${def.source.repo}/${def.source.file}`,
      sizeBytes: artifact.sizeBytes,
      remoteEngine: 'ninfer',
      ...(def.ninferCapacity?.length ? { ninferCapacity: def.ninferCapacity.map((c) => ({ ...c })) } : {})
    }
  }
  if (def.source.kind === 'hf') {
    // The projector is listed (size unknown) so that --mmproj is passed and the model shows as a vision model. Nothing on
    // this PC opens the path: it only names the file.
    const mmproj = def.source.mmproj ? { path: `hf:${def.source.repo}/${def.source.mmproj}`, sizeBytes: 0 } : undefined
    return { ...base, path: `hf:${def.source.repo}/${def.source.file}`, mmproj, ...(def.arch ? { remoteArch: { ...def.arch } } : {}) }
  }
  const src = getModel(def.source.modelId)
  if (!src) {
    return { ...base, error: `The library model "${def.source.modelId}" this was made from is no longer in the library.` }
  }
  return {
    ...base,
    path: src.path,
    files: [...src.files],
    sizeBytes: src.sizeBytes,
    mmproj: src.mmproj,
    ...(src.ple ? { ple: src.ple } : {}),
    draft: src.draft,
    draftSidecar: src.draftSidecar,
    info: src.info,
    modifiedAt: src.modifiedAt
  }
}

// ---------- Files ----------

export interface RemoteFile {
  role: 'main' | 'mmproj' | 'ple' | 'draft' | 'adapter'
  /** Name inside models/<slug>/ on the instance. */
  name: string
  /** A file on this PC to upload; null for a download. */
  localPath: string | null
  /** A download address; null for an upload. */
  url: string | null
  /** Bytes; null = not known yet (a download is asked, an upload is read from disk). */
  size: number | null
  sha256: string | null
  /** A download that needs the Hugging Face token; undefined = not known. */
  gated?: boolean
}

const enc = (s: string): string => s.split('/').map(encodeURIComponent).join('/')

/** The download address of a file of a model repo or bucket. */
export function hfUrl(src: Extract<RemoteModelSource, { kind: 'hf' }>, file: string): string {
  if (src.bucket) return `https://huggingface.co/buckets/${enc(src.repo)}/resolve/${enc(file)}`
  return `https://huggingface.co/${enc(src.repo)}/resolve/${encodeURIComponent(src.revision)}/${enc(file)}`
}

const SHARD_NAME = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i

/** The files of a split GGUF named by any of its parts (the repo path of each), or just the file. */
export function expandShards(file: string): string[] {
  const dir = file.includes('/') ? file.slice(0, file.lastIndexOf('/') + 1) : ''
  const m = SHARD_NAME.exec(file.slice(dir.length))
  if (!m) return [file]
  const total = Number(m[3])
  if (!Number.isInteger(total) || total < 1 || total > 999) return [file]
  const out: string[] = []
  for (let i = 1; i <= total; i++) out.push(`${dir}${m[1]}-${String(i).padStart(5, '0')}-of-${m[3]}.gguf`)
  return out
}

/** A name that passes FILE_NAME_RE: unusual characters become `_`. */
function cleanName(raw: string): string {
  let n = raw.replace(/[^A-Za-z0-9._+-]+/g, '_').replace(/^[^A-Za-z0-9]+/, '')
  if (n.endsWith('.part')) n = `${n}.gguf`
  n = n.replace(/\.\.+/g, '.')
  if (!n) n = 'file.gguf'
  return n.slice(-200).replace(/^[^A-Za-z0-9]+/, '') || 'file.gguf'
}

/**
 * Whether the instance's record of a file still holds: it is on disk with the recorded size, the size is the expected one
 * when known, a Hugging Face file comes from the same address as now (a line without a source is accepted), and an
 * uploaded file is still the one that was sent: its cached hash is the recorded one or, when it was not hashed since the
 * app started, its modification time is (`local.source`). A file that only got a new date is checked again by Set up.
 */
export function recordedComplete(f: RemoteFile, c: { size: number; sha256: string; source: string } | undefined, onDisk: number | undefined, local?: { sha256?: string; source?: string }): boolean {
  if (!c || onDisk === undefined || onDisk !== c.size) return false
  if (f.size !== null && f.size !== c.size) return false
  if (f.url && c.source !== '-' && c.source !== f.url) return false
  if (f.localPath) {
    if (local?.sha256 && c.sha256 !== '-') return c.sha256 === local.sha256
    if (local?.source && c.source.startsWith('pc:') && c.source !== local.source) return false
  }
  return true
}

export interface FileListDeps {
  getModel: (id: string) => ModelEntry | undefined
  getAdapter?: (id: string) => AdapterEntry | undefined
  /** The load config whose draft and adapters go with the model; none = the model's own draft file only. */
  config?: LoadConfig
  /**
   * The load settings of the model's modes. Their drafts and adapters go with the model too (after the ones of `config`),
   * so a load in any mode finds its files on the rental.
   */
  extra?: LoadConfig[]
  /**
   * Only the files this load config needs, named as they are in the full list (the one a rental was set up with), so two
   * loads with different drafts or adapters each find their own files. Without it: every file.
   */
  for?: LoadConfig
  /** Size of a local file; default reads the disk. */
  localSize?: (path: string) => number | null
}

const diskSize = (path: string): number | null => {
  try {
    return statSync(path).size
  } catch {
    return null
  }
}

/**
 * The files a rental needs for a model, with their roles and names on the instance (unique within the folder).
 * Throws a sentence when a library source is gone. Main parts keep their names so split files still find each other.
 */
export function fileList(def: RemoteModelDef, deps: FileListDeps): RemoteFile[] {
  const all = buildFileList(def, deps, [deps.config, ...(deps.extra ?? [])])
  if (!deps.for) return all
  const keyOf = (f: RemoteFile): string => `${f.role}|${f.localPath ?? f.url ?? f.name}`
  const named = new Map(all.map((f) => [keyOf(f), f]))
  // A file the full list does not know (a config nothing was set up for) keeps its own name, as before.
  return buildFileList(def, deps, [deps.for]).map((f) => named.get(keyOf(f)) ?? f)
}

function buildFileList(def: RemoteModelDef, deps: FileListDeps, configs: (LoadConfig | undefined)[]): RemoteFile[] {
  const size = deps.localSize ?? diskSize
  const used = new Set<string>()
  const files: RemoteFile[] = []
  const uniqueName = (raw: string, role: RemoteFile['role']): string => {
    let name = cleanName(raw)
    // Nothing was left of the name before the part number: llama.cpp only loads split files that have one.
    if (/^\d{5}-of-\d{5}\.gguf$/i.test(name)) name = `model-${name}`
    if (used.has(name)) name = cleanName(`${role}-${name}`)
    for (let n = 2; used.has(name); n++) name = cleanName(`${role}-${n}-${raw}`)
    if (!FILE_NAME_RE.test(name)) throw new Error(`Cannot name ${raw} on the instance.`)
    used.add(name)
    return name
  }
  const local = (role: RemoteFile['role'], path: string, knownSize: number | null = null): void => {
    files.push({ role, name: uniqueName(basename(path.replace(/\\/g, '/')), role), localPath: path, url: null, size: knownSize ?? size(path), sha256: null })
  }

  const has = (role: RemoteFile['role'], path: string): boolean => files.some((f) => f.role === role && f.localPath === path)

  const src = def.source
  let draftSource: ModelEntry | null = null
  if (src.kind === 'hf') {
    const artifact = ninferArtifactOf(src)
    if (artifact) {
      // Size and sha256 are known, so the download is checked against them.
      files.push({ role: 'main', name: uniqueName(artifact.file.slice(artifact.file.lastIndexOf('/') + 1), 'main'), localPath: null, url: hfUrl(src, src.file), size: artifact.sizeBytes, sha256: artifact.sha256 })
      return files
    }
    for (const f of expandShards(src.file)) files.push({ role: 'main', name: uniqueName(f.slice(f.lastIndexOf('/') + 1), 'main'), localPath: null, url: hfUrl(src, f), size: null, sha256: null })
    if (src.mmproj) files.push({ role: 'mmproj', name: uniqueName(src.mmproj.slice(src.mmproj.lastIndexOf('/') + 1), 'mmproj'), localPath: null, url: hfUrl(src, src.mmproj), size: null, sha256: null })
  } else {
    const model = deps.getModel(src.modelId)
    if (!model) throw new Error(`The library model "${src.modelId}" is no longer in the library, so there is nothing to upload.`)
    const parts = model.files.length ? model.files : [model.path]
    for (const p of parts) local('main', p)
    if (model.mmproj) local('mmproj', model.mmproj.path, model.mmproj.sizeBytes || null)
    if (model.ple) local('ple', model.ple.path, model.ple.sizeBytes || null)
    draftSource = model
  }
  // One config after another, the default first: a mode added later never takes a name the default's files already have.
  for (const c of configs) {
    if (draftSource && (!c || c.useDraft)) {
      const sidecar = draftSource.draftSidecar
      if (c?.draftFile && c.draftFile !== 'builtin') {
        if (!has('draft', c.draftFile)) local('draft', c.draftFile)
      } else if (sidecar && c?.draftFile !== 'builtin') {
        if (!has('draft', sidecar.path)) local('draft', sidecar.path, sidecar.sizeBytes || null)
      }
    }
    for (const a of c?.adapters ?? []) {
      const entry = deps.getAdapter?.(a.id)
      if (!entry || has('adapter', entry.path)) continue
      local('adapter', entry.path, entry.sizeBytes || null)
    }
  }
  return files
}
