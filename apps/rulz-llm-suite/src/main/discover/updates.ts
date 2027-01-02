// Model update notices (0.71.0): tells whether the Hugging Face repository a model came from has a newer version of its
// files (a re-uploaded quant, a fixed chat template) or no longer has them. A file Discover downloaded is compared by the
// Hub's sha256, kept when the download finished; a file from elsewhere that sits in "<models>/<owner>/<repo>/<path>" is
// compared by size only. Nothing here downloads: the service queues an update with `replace` set, and the old file goes
// to the Recycle Bin only once the new one is checked. No Electron import.
import { promises as fs } from 'node:fs'
import { isAbsolute, join, relative, sep } from 'node:path'
import type { ModelSourceRecord, ModelUpdateFile, ModelUpdateReport, ModelUpdateState, ModelUpdateStatus } from '@shared/discover'
import { isLocalModel } from '@shared/cloud'
import type { ModelEntry } from '@shared/types'
import { readJson, writeJsonAtomic } from '../util/jsonFile'
import { REPO_RE } from '../remote/models'
import type { EnqueueFile, FinishedFile } from './downloads'
import { HubError, listRepoFiles, repoInfo, type HubDeps, type RepoFile } from './hub'

export interface UpdateDeps {
  hub: HubDeps
  userData: string
  modelsDir: () => string
  /** The models on this PC (rentals and OpenRouter models are left out by the checker). */
  models: () => ModelEntry[]
  onChange: (report: ModelUpdateReport) => void
  now?: () => number
}

interface SourcesFile {
  version: 1
  /** By path relative to the models folder, forward slashes, lower case on Windows. */
  files: Record<string, ModelSourceRecord>
}

interface ReportFile {
  version: 1
  models: ModelUpdateStatus[]
  skipped: number
  checkedAt: number | null
}

/** A file of a model with where it came from. */
interface Tracked {
  localPath: string
  rel: string
  role: ModelUpdateFile['role']
  repo: string
  path: string
  record: ModelSourceRecord | null
}

interface Listing {
  revision: string | null
  lastModified: string | null
  files: RepoFile[]
}

const MAX_SOURCES = 5000
/** Repositories a check reads at the same time. */
const CHECK_AT_ONCE = 6

const relKey = (rel: string): string => (process.platform === 'win32' ? rel.toLowerCase() : rel)

/** The path of `abs` relative to the models folder with forward slashes, or null when it is not inside it. */
export function relToModels(root: string, abs: string): string | null {
  if (!root || !isAbsolute(root) || !isAbsolute(abs)) return null
  const rel = relative(root, abs)
  if (!rel || rel.startsWith('..') || isAbsolute(rel)) return null
  return rel.split(sep).join('/')
}

/** "owner/repo/path…" read from a path in the models folder (Discover's layout); null when it does not look like one. */
export function inferSource(rel: string): { repo: string; path: string } | null {
  const parts = rel.split('/')
  if (parts.length < 3) return null
  const repo = `${parts[0]}/${parts[1]}`
  if (!REPO_RE.test(repo) || repo.includes('..')) return null
  return { repo, path: parts.slice(2).join('/') }
}

export function cleanRecord(raw: unknown): ModelSourceRecord | null {
  const r = (raw ?? {}) as Record<string, unknown>
  if (typeof r.repo !== 'string' || !REPO_RE.test(r.repo)) return null
  if (typeof r.revision !== 'string' || !r.revision || r.revision.length > 100) return null
  if (typeof r.path !== 'string' || !r.path || r.path.length > 600 || r.path.split('/').includes('..')) return null
  if (typeof r.size !== 'number' || !Number.isSafeInteger(r.size) || r.size < 0) return null
  const sha256 = typeof r.sha256 === 'string' && /^[0-9a-f]{64}$/.test(r.sha256) ? r.sha256 : null
  return { repo: r.repo, revision: r.revision, path: r.path, sha256, size: r.size, at: typeof r.at === 'number' ? r.at : 0 }
}

/** The state of a model from its files: a changed file wins over a removed one. */
export function overallState(files: ModelUpdateFile[]): ModelUpdateState {
  if (files.some((f) => f.state === 'changed')) return 'updated'
  if (files.some((f) => f.state === 'removed')) return 'removed'
  return 'current'
}

/** Compares one local file with the repository's newest listing. */
export function compareFile(t: Tracked, localBytes: number, listing: RepoFile[]): ModelUpdateFile {
  const remote = listing.find((f) => f.path === t.path) ?? null
  const base = { localPath: t.localPath, path: t.path, role: t.role, localBytes }
  if (!remote) return { ...base, state: 'removed', by: t.record?.sha256 ? 'sha256' : 'size', remoteBytes: null }
  // The recorded hash says nothing about a file that was replaced by hand since.
  if (t.record?.sha256 && remote.sha256 && t.record.size === localBytes) {
    return { ...base, state: remote.sha256 === t.record.sha256 ? 'same' : 'changed', by: 'sha256', remoteBytes: remote.size }
  }
  return { ...base, state: remote.size === localBytes ? 'same' : 'changed', by: 'size', remoteBytes: remote.size }
}

function hubError(err: unknown): string {
  if (err instanceof HubError) {
    if (err.status === 404) return 'Hugging Face has no such repository any more (or it was renamed).'
    return err.message
  }
  const m = err instanceof Error ? err.message : String(err)
  if (/^fetch failed$/i.test(m)) return 'The connection to Hugging Face failed.'
  return m.length > 300 ? `${m.slice(0, 300)}...` : m
}

export class ModelUpdates {
  private sources: Record<string, ModelSourceRecord> = {}
  private report: ReportFile = { version: 1, models: [], skipped: 0, checkedAt: null }
  private running: Promise<ModelUpdateReport> | null = null
  /** The model the running check is about; null = all of them. */
  private runningFor: string | null = null
  /** The list of sources could not be read at the start (locked): it is read again before anything is written over it. */
  private unread = false
  private saving: Promise<void> = Promise.resolve()
  private readonly now: () => number

  constructor(private readonly deps: UpdateDeps) {
    this.now = deps.now ?? Date.now
  }

  private get sourcesPath(): string {
    return join(this.deps.userData, 'model-sources.json')
  }
  private get reportPath(): string {
    return join(this.deps.userData, 'model-updates.json')
  }

  async init(): Promise<void> {
    try {
      this.sources = await this.readSources()
    } catch (err) {
      this.unread = true
      console.warn(`The list of where the models came from could not be read; it is tried again before it is saved: ${(err as Error).message}`)
    }
    const rep = await readJson<Partial<ReportFile>>(this.reportPath, {}).catch(() => ({}) as Partial<ReportFile>)
    if (Array.isArray(rep.models)) {
      this.report = {
        version: 1,
        models: rep.models.filter((m) => m && typeof m.modelId === 'string' && typeof m.repo === 'string' && Array.isArray(m.files)),
        skipped: typeof rep.skipped === 'number' ? rep.skipped : 0,
        checkedAt: typeof rep.checkedAt === 'number' ? rep.checkedAt : null
      }
    }
  }

  private async readSources(): Promise<Record<string, ModelSourceRecord>> {
    const src = await readJson<Partial<SourcesFile> | null>(this.sourcesPath, {})
    const out: Record<string, ModelSourceRecord> = {}
    for (const [k, v] of Object.entries(src?.files && typeof src.files === 'object' ? src.files : {})) {
      const rec = cleanRecord(v)
      if (rec && k.length <= 1000) out[k] = rec
    }
    return out
  }

  get(): ModelUpdateReport {
    return { models: this.report.models, skipped: this.report.skipped, checkedAt: this.report.checkedAt, running: !!this.running }
  }

  /** The record of a file, by its absolute path. */
  sourceOf(abs: string): ModelSourceRecord | null {
    const rel = relToModels(this.deps.modelsDir(), abs)
    return rel ? (this.sources[relKey(rel)] ?? null) : null
  }

  /** A download finished: remember where the file came from, and mark it current in the last report. */
  record(file: FinishedFile): void {
    const rel = relToModels(this.deps.modelsDir(), file.target)
    if (!rel) return
    this.sources[relKey(rel)] = { repo: file.repo, revision: file.revision, path: file.path, sha256: file.sha256, size: file.size, at: this.now() }
    const keys = Object.keys(this.sources)
    if (keys.length > MAX_SOURCES) {
      keys.sort((a, b) => this.sources[a].at - this.sources[b].at)
      for (const k of keys.slice(0, keys.length - MAX_SOURCES)) delete this.sources[k]
    }
    let touched = false
    const key = relKey(file.target)
    this.report.models = this.report.models.map((m) => {
      if (!m.files.some((f) => relKey(f.localPath) === key)) return m
      touched = true
      const files = m.files.map((f) => (relKey(f.localPath) === key ? { ...f, state: 'same' as const, localBytes: file.size, remoteBytes: file.size, by: file.sha256 ? ('sha256' as const) : f.by } : f))
      const next = overallState(files)
      // With an error, another of its repositories could not be read: nothing says that file is current.
      return { ...m, files, state: m.state === 'unknown' || (m.error && next === 'current') ? 'unknown' : next }
    })
    this.save(true, touched)
    if (touched) this.deps.onChange(this.get())
  }

  private save(sources: boolean, report: boolean): void {
    const s = sources ? structuredClone(this.sources) : null
    const r = report ? structuredClone(this.report) : null
    this.saving = this.saving
      .then(async () => {
        if (s && this.unread) {
          const late = await this.readSources()
          this.unread = false
          // What was recorded since is newer.
          this.sources = { ...late, ...this.sources }
          for (const k of Object.keys(late)) s[k] ??= late[k]
        }
        if (s) await writeJsonAtomic(this.sourcesPath, { version: 1, files: s } satisfies SourcesFile)
        if (r) await writeJsonAtomic(this.reportPath, r)
      })
      .catch((err) => console.warn(`Could not save the model update list: ${(err as Error).message}`))
  }

  flush(): Promise<void> {
    return this.saving
  }

  /** The files of a model with where they came from; empty when none can be tied to a repository. */
  tracked(model: ModelEntry): Tracked[] {
    const root = this.deps.modelsDir()
    const out: Tracked[] = []
    const add = (abs: string, role: Tracked['role']): void => {
      const rel = relToModels(root, abs)
      if (!rel || out.some((t) => t.rel === rel)) return
      const record = this.sources[relKey(rel)] ?? null
      // Projectors and drafts are saved beside the model under their own names, so only a record ties them to a repository.
      const src = record ? { repo: record.repo, path: record.path } : role === 'model' ? inferSource(rel) : null
      if (src) out.push({ localPath: abs, rel, role, repo: src.repo, path: src.path, record })
    }
    for (const f of model.files.length ? model.files : [model.path]) add(f, 'model')
    if (model.mmproj) add(model.mmproj.path, 'mmproj')
    if (model.draftSidecar && !model.draftSidecar.builtIn) add(model.draftSidecar.path, 'draft')
    return out
  }

  /**
   * Compares every model (or one) with its repository. One check at a time; a second call joins the first when that one
   * covers what it asks for, and otherwise runs after it.
   */
  check(modelId?: string): Promise<ModelUpdateReport> {
    if (this.running) {
      if (this.runningFor === null || this.runningFor === modelId) return this.running
      const next = (): Promise<ModelUpdateReport> => this.check(modelId)
      return this.running.then(next, next)
    }
    this.runningFor = modelId ?? null
    const run = this.runCheck(modelId).finally(() => {
      this.running = null
      this.deps.onChange(this.get())
    })
    this.running = run
    this.deps.onChange(this.get())
    return run
  }

  private async runCheck(modelId?: string): Promise<ModelUpdateReport> {
    const all = this.deps.models().filter((m) => isLocalModel(m) && !m.error)
    const models = modelId ? all.filter((m) => m.id === modelId) : all
    if (modelId && !models.length) throw new Error('That model is not in the models folder.')
    const listings = new Map<string, Listing | { error: string }>()
    const listing = async (repo: string): Promise<Listing | { error: string }> => {
      const hit = listings.get(repo)
      if (hit) return hit
      let got: Listing | { error: string }
      try {
        const info = await repoInfo(this.deps.hub, repo)
        const revision = info.sha
        got = { revision, lastModified: info.lastModified, files: await listRepoFiles(this.deps.hub, repo, revision ?? 'main') }
      } catch (err) {
        got = { error: hubError(err) }
      }
      listings.set(repo, got)
      return got
    }
    // Every repository is read first: a download that finishes meanwhile is then compared as the new file it is.
    // A few at a time, each repository once: one after another, sixty of them took a quarter of a minute.
    const repos = [...new Set(models.flatMap((m) => this.tracked(m).map((t) => t.repo)))]
    await Promise.all(
      Array.from({ length: CHECK_AT_ONCE }, async () => {
        for (let repo = repos.shift(); repo !== undefined; repo = repos.shift()) await listing(repo)
      })
    )
    const results: ModelUpdateStatus[] = []
    let skipped = 0
    for (const m of models) {
      const tracked = this.tracked(m)
      if (!tracked.length) {
        skipped++
        continue
      }
      const primary = tracked[0].repo
      const files: ModelUpdateFile[] = []
      let error: string | null = null
      let main: Listing | null = null
      for (const t of tracked) {
        const l = await listing(t.repo)
        if ('error' in l) {
          error ??= l.error
          continue
        }
        if (t.repo === primary) main = l
        const st = await fs.stat(t.localPath).catch(() => null)
        if (!st?.isFile()) continue
        files.push(compareFile(t, st.size, l.files))
      }
      const compared = overallState(files)
      // "Current" would claim that the file of the unread repository was checked too.
      const state: ModelUpdateState = error && compared === 'current' ? 'unknown' : compared
      results.push({
        modelId: m.id,
        repo: primary,
        state,
        revision: main?.revision ?? null,
        lastModified: main?.lastModified ?? null,
        files,
        error,
        checkedAt: this.now()
      })
    }
    if (modelId) {
      // One model: replace its entry, keep the others.
      this.report.models = [...this.report.models.filter((m) => m.modelId !== modelId), ...results]
    } else {
      this.report = { version: 1, models: results, skipped, checkedAt: this.now() }
    }
    this.save(false, true)
    return this.get()
  }

  /** The files to queue for a model's update, from a fresh check of it. Throws when nothing changed. */
  async updateFiles(modelId: string): Promise<EnqueueFile[]> {
    await this.check(modelId)
    const status = this.report.models.find((m) => m.modelId === modelId)
    if (!status) throw new Error('This model could not be tied to a Hugging Face repository.')
    if (status.state === 'unknown') throw new Error(status.error ?? 'The repository could not be read.')
    const changed = status.files.filter((f) => f.state === 'changed')
    if (!changed.length) throw new Error(status.state === 'removed' ? 'The repository no longer has this model\'s files, so there is nothing to download.' : 'This model is already the newest version.')
    const model = this.deps.models().find((m) => m.id === modelId)
    if (!model) throw new Error('That model is not in the models folder.')
    const root = this.deps.modelsDir()
    const byFile = new Map(this.tracked(model).map((t) => [t.localPath, t]))
    const listings = new Map<string, { revision: string; files: RepoFile[] }>()
    const out: EnqueueFile[] = []
    for (const f of changed) {
      const t = byFile.get(f.localPath)
      const rel = relToModels(root, f.localPath)
      if (!t || !rel) throw new Error('The model\'s files changed while checking. Check for updates again.')
      let l = listings.get(t.repo)
      if (!l) {
        const info = await repoInfo(this.deps.hub, t.repo)
        if (!info.sha) throw new Error('Hugging Face did not say which version is the newest. Try again later.')
        l = { revision: info.sha, files: await listRepoFiles(this.deps.hub, t.repo, info.sha) }
        listings.set(t.repo, l)
      }
      const remote = l.files.find((r) => r.path === f.path)
      if (!remote) throw new Error('The repository changed again while checking. Check for updates again.')
      out.push({ repo: t.repo, revision: l.revision, path: f.path, target: rel, size: remote.size, sha256: remote.sha256, role: f.role, group: `update:${modelId}`, replace: true })
    }
    return out
  }
}
