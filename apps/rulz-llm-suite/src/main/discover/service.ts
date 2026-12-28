// Discover: Hugging Face search, a repository's choices, the fit verdict and the downloads, behind one object that
// index.ts wires to the 'discover:*' channels. No Electron import: index.ts hands in the pieces it needs.
import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import { isBasalt } from '@shared/basalt'
import type {
  DiscoverDownload,
  DiscoverDownloadRequest,
  DiscoverRepoFiles,
  DiscoverSearchResult,
  DiscoverVerdict,
  DiscoverVerdictRequest,
  ModelUpdateReport
} from '@shared/discover'
import type { LoadConfig, MemoryEstimate, ModelEntry } from '@shared/types'
import { REPO_RE, REVISION_RE, validateSource } from '../remote/models'
import { groupRepoFiles } from './choices'
import { DownloadManager, resolveTarget, type DiskRoom, type EnqueueFile } from './downloads'
import { HubError, listRepoFiles, refusedMessage, repoInfo, searchRepos, type FetchFn, type HubDeps, type RepoFile } from './hub'
import { ModelUpdates } from './updates'
import { VerdictService } from './verdict'

export interface DiscoverDeps {
  fetch: FetchFn
  /** The Hugging Face token the app stores for the vast.ai page. */
  hfToken: () => Promise<string | null>
  /** The app's data folder: the download list is kept in it. */
  userData: string
  modelsDir: () => string
  defaultLoad: () => LoadConfig
  fit: (model: ModelEntry, cfg: LoadConfig) => MemoryEstimate
  /** Moves a file to the Recycle Bin. */
  trash: (path: string) => Promise<void>
  /** A file was put into the models folder: My Models should look again. */
  onDownloaded: () => void
  onChange: (list: DiscoverDownload[]) => void
  /** The models in the models folder, for the update check. */
  models?: () => ModelEntry[]
  /** True while any instance of the model runs: an update is refused then. */
  isLoaded?: (modelId: string) => boolean
  onUpdates?: (report: ModelUpdateReport) => void
  // For tests:
  freeBytes?: (dir: string) => Promise<number | null>
  connections?: number
  minChunkBytes?: number
  retryDelaysMs?: number[]
  sleep?: (ms: number, signal: AbortSignal) => Promise<void>
  now?: () => number
}

interface Listing {
  repo: string
  revision: string
  gated: boolean
  private: boolean
  files: RepoFile[]
  at: number
}

const LISTING_TTL_MS = 10 * 60 * 1000
const LISTING_MAX = 24

export function cleanRepo(v: unknown): string {
  const repo = typeof v === 'string' ? v.trim() : ''
  if (!REPO_RE.test(repo) || repo.includes('..')) throw new Error('The repository must look like owner/name.')
  return repo
}

export function cleanRevision(v: unknown): string | null {
  if (v === undefined || v === null || v === '') return null
  if (typeof v !== 'string' || !REVISION_RE.test(v) || v.includes('..')) throw new Error('The revision is not valid.')
  return v
}

/**
 * Refuses a path in a repository that is not a plain .basalt path: the checks validateSource makes for a GGUF. That one
 * also decides what a rental can run, and a rental has no Basalt, so it keeps refusing packs.
 */
export function checkPackPath(path: string): void {
  // eslint-disable-next-line no-control-regex
  if (/[\\\u0000-\u001f]/.test(path)) throw new Error('The file has characters that are not allowed.')
  if (path.split('/').some((p) => !p || p === '.' || p === '..')) throw new Error('The file must not contain empty parts or "..".')
  if (!/\.basalt$/i.test(path)) throw new Error('The file must be a .basalt file.')
}

export class DiscoverService {
  private readonly hub: HubDeps
  private readonly manager: DownloadManager
  private readonly verdicts: VerdictService
  readonly updates: ModelUpdates
  private listings = new Map<string, Listing>()
  private readonly now: () => number

  constructor(private readonly deps: DiscoverDeps) {
    this.now = deps.now ?? Date.now
    this.hub = { fetch: deps.fetch, token: deps.hfToken }
    this.verdicts = new VerdictService({ hub: this.hub, defaultLoad: deps.defaultLoad, fit: deps.fit, now: deps.now })
    this.updates = new ModelUpdates({
      hub: this.hub,
      userData: deps.userData,
      modelsDir: deps.modelsDir,
      models: () => deps.models?.() ?? [],
      onChange: (r) => deps.onUpdates?.(r),
      now: deps.now
    })
    this.manager = new DownloadManager({
      fetch: deps.fetch,
      token: deps.hfToken,
      modelsDir: deps.modelsDir,
      statePath: join(deps.userData, 'discover-downloads.json'),
      trash: deps.trash,
      freeBytes: deps.freeBytes,
      onChange: deps.onChange,
      onDone: (_d, file) => {
        if (file) this.updates.record(file)
        deps.onDownloaded()
      },
      connections: deps.connections,
      minChunkBytes: deps.minChunkBytes,
      retryDelaysMs: deps.retryDelaysMs,
      sleep: deps.sleep,
      now: deps.now
    })
  }

  async init(): Promise<void> {
    await this.manager.init()
    await this.updates.init()
  }

  async dispose(): Promise<void> {
    await this.manager.dispose()
    await this.updates.flush()
  }

  // ---------- Model update notices ----------

  updateReport(): ModelUpdateReport {
    return this.updates.get()
  }

  checkUpdates(modelId?: string): Promise<ModelUpdateReport> {
    return this.updates.check(modelId)
  }

  /** Queues the newest version of a model's changed files; each replaces the old file once it is checked. */
  async downloadUpdate(modelId: string): Promise<DiscoverDownload[]> {
    if (this.deps.isLoaded?.(modelId)) throw new Error('Unload the model first: Windows does not let a file in use be replaced.')
    const files = await this.updates.updateFiles(modelId)
    return this.manager.enqueue(files)
  }

  // ---------- Search and files ----------

  search(raw: unknown): Promise<DiscoverSearchResult> {
    return searchRepos(this.hub, raw)
  }

  /** The repository's files at `revision` (the newest commit when none), from the cache while it is fresh. */
  private async listing(repo: string, revision: string | null): Promise<Listing> {
    const cached = (rev: string): Listing | null => {
      const hit = this.listings.get(`${repo}@${rev}`)
      return hit && this.now() - hit.at < LISTING_TTL_MS ? hit : null
    }
    // A verdict or download of a commit whose list is known needs nothing from the info; only the newest commit is asked for.
    const known = revision !== null ? cached(revision) : null
    if (known) return known
    const info = await repoInfo(this.hub, repo)
    const rev = revision ?? info.sha ?? 'main'
    const hit = cached(rev)
    if (hit) return hit
    const files = await listRepoFiles(this.hub, repo, rev)
    const listing: Listing = { repo, revision: rev, gated: info.gated, private: info.private, files, at: this.now() }
    // Only a commit id is cached for good; "main" moves.
    if (/^[0-9a-f]{40}$/.test(rev)) {
      if (this.listings.size >= LISTING_MAX) this.listings.delete(this.listings.keys().next().value as string)
      this.listings.set(`${repo}@${rev}`, listing)
    }
    return listing
  }

  async repo(rawRepo: unknown, rawRevision?: unknown): Promise<DiscoverRepoFiles> {
    const repo = cleanRepo(rawRepo)
    const l = await this.listing(repo, cleanRevision(rawRevision))
    const { choices, extras } = groupRepoFiles(l.files)
    const withDisk = await Promise.all(
      choices.map(async (c) => ({ ...c, onDisk: await this.onDisk(repo, c.files) }))
    )
    return { repo, revision: l.revision, gated: l.gated, private: l.private, choices: withDisk, extras }
  }

  /** True when every file is in the models folder with the listed size. */
  private async onDisk(repo: string, files: { path: string; sizeBytes: number }[]): Promise<boolean> {
    if (!files.length) return false
    try {
      for (const f of files) {
        const target = await resolveTarget(this.deps.modelsDir(), `${repo}/${f.path}`)
        const st = await fs.stat(target).catch(() => null)
        if (!st?.isFile() || st.size !== f.sizeBytes) return false
      }
      return true
    } catch {
      return false
    }
  }

  private async choiceOf(rawRepo: unknown, rawRevision: unknown, choiceId: unknown): Promise<{ l: Listing; choice: ReturnType<typeof groupRepoFiles>['choices'][number]; extras: ReturnType<typeof groupRepoFiles>['extras'] }> {
    const repo = cleanRepo(rawRepo)
    const l = await this.listing(repo, cleanRevision(rawRevision))
    const { choices, extras } = groupRepoFiles(l.files)
    const choice = typeof choiceId === 'string' ? choices.find((c) => c.id === choiceId) : undefined
    if (!choice) throw new Error('That choice is not in the repository. Search again.')
    return { l, choice, extras }
  }

  async verdict(req: DiscoverVerdictRequest): Promise<DiscoverVerdict> {
    const { l, choice } = await this.choiceOf(req?.repo, req?.revision, req?.choiceId)
    if (!choice.files.length) throw new Error('This choice has no files.')
    if (!choice.complete) {
      const part = isBasalt(choice) ? 'file' : 'shard'
      return {
        repo: l.repo, revision: l.revision, choiceId: choice.id, state: 'unknown',
        reason: `Not rated: ${choice.missing.length} ${part}${choice.missing.length === 1 ? ' is' : 's are'} missing in the repository (${choice.missing.join(', ')}).`,
        basis: 'fileSize', estimate: null, modelBytes: choice.sizeBytes, freeVramBytes: null, totalVramBytes: null,
        contextLength: null, architecture: null, layers: null, checkedAt: Date.now()
      }
    }
    if (isBasalt(choice)) {
      // Without a usable models folder the room is not known; the download itself says what is wrong with the folder.
      const room = await this.manager
        .room(choice.files.map((f) => ({ target: `${l.repo}/${f.path}`, size: f.sizeBytes })))
        .catch((): DiskRoom => ({ needBytes: choice.sizeBytes, freeBytes: null, enough: true }))
      return this.verdicts.pack(l.repo, l.revision, choice, room)
    }
    return this.verdicts.verdict(l.repo, l.revision, { ...choice, onDisk: false })
  }

  // ---------- Downloads ----------

  downloads(): DiscoverDownload[] {
    return this.manager.list()
  }

  async download(req: DiscoverDownloadRequest): Promise<DiscoverDownload[]> {
    const { l, choice, extras } = await this.choiceOf(req?.repo, req?.revision, req?.choiceId)
    if (!choice.complete) {
      throw new Error(`This choice is missing ${choice.missing.length} file${choice.missing.length === 1 ? '' : 's'} in the repository, so it cannot be downloaded.`)
    }
    // A gated or private repository cannot be downloaded without a token; say so before queueing.
    if ((l.gated || l.private) && !(await this.deps.hfToken().catch(() => null))) throw new HubError(refusedMessage(false), 401, true)
    const want = Array.isArray(req.extras) ? req.extras : []
    const extraFiles = want.map((p) => {
      const e = extras.find((x) => x.path === p)
      if (!e) throw new Error('One of the extra files is not in the repository.')
      return e
    })
    const first = `${l.repo}/${choice.files[0].path}`
    const folder = first.slice(0, first.lastIndexOf('/'))
    const files: EnqueueFile[] = []
    const add = (path: string, target: string, size: number, sha256: string | null, role: EnqueueFile['role']): void => {
      if (isBasalt(choice)) checkPackPath(path)
      // The same checks the vast.ai page applies to a file path: repository, revision and a .gguf path without "..".
      else validateSource({ kind: 'hf', repo: l.repo, bucket: false, revision: l.revision, file: path })
      files.push({ repo: l.repo, revision: l.revision, path, target, size, sha256, role, group: choice.id })
    }
    for (const f of choice.files) add(f.path, `${l.repo}/${f.path}`, f.sizeBytes, f.sha256, 'model')
    for (const e of extraFiles) add(e.path, `${folder}/${e.name}`, e.sizeBytes, e.sha256, e.kind)
    return this.manager.enqueue(files)
  }

  pause(id: string): void {
    this.manager.pause(id)
  }
  resume(id: string): void {
    this.manager.resume(id)
  }
  cancel(id: string): Promise<void> {
    return this.manager.cancel(id)
  }
  clear(): void {
    this.manager.clear()
  }
}
