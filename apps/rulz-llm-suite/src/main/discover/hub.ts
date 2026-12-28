// Hugging Face Hub requests for the Discover page: search, a repository's file list, and one request function that
// follows redirects by hand so the token is only ever sent to huggingface.co. No Electron here; `fetch` is injected.
import { BAD_HF_TOKEN, isSendable } from '../remote/secrets'
import type { DiscoverFormat, DiscoverRepo, DiscoverSearchRequest, DiscoverSearchResult, DiscoverSort } from '@shared/discover'

export type FetchFn = typeof fetch

export interface HubDeps {
  fetch: FetchFn
  /** The saved Hugging Face token, or null. Only ever sent to huggingface.co. */
  token: () => Promise<string | null>
}

export const HF_ORIGIN = 'https://huggingface.co'
const USER_AGENT = 'rulz-llm-suite'
const MAX_REDIRECTS = 5

const parseUrl = (u: string, base: string): URL | null => (URL.canParse(u, base) ? new URL(u, base) : null)
export const isHfHost = (u: URL): boolean => u.protocol === 'https:' && u.hostname === 'huggingface.co' && u.port === ''

/** A Hub answer that is an error the user can be told about. Its message never holds a token. */
export class HubError extends Error {
  constructor(
    message: string,
    readonly status: number,
    /** 401 or 403: the repository is gated or private. */
    readonly refused = false
  ) {
    super(message)
  }
}

export function refusedMessage(triedToken: boolean): string {
  return triedToken
    ? 'Hugging Face refused access with the saved token. Accept this repository\'s terms on huggingface.co with the same account, or set a token with access on the vast.ai page.'
    : 'This repository is gated or private. Accept its terms on huggingface.co, then set a Hugging Face token on the vast.ai page.'
}

export function statusMessage(status: number): string {
  if (status === 404) return 'Hugging Face has no such repository or file.'
  if (status === 429) return 'Hugging Face is limiting requests right now. Try again in a minute.'
  if (status >= 500) return `Hugging Face had a problem (error ${status}). Try again later.`
  return `Hugging Face answered with error ${status}.`
}

export interface RequestInitLite {
  method?: string
  headers?: Record<string, string>
  signal?: AbortSignal
}

/**
 * One request with redirects followed by hand (at most 5): the Authorization header is added only while the address
 * being asked is https://huggingface.co, so the redirect to the file storage (another host) never carries it. The
 * answer's body is not read.
 */
export async function hubRequest(deps: HubDeps, url: string, init: RequestInitLite, token: string | null): Promise<Response> {
  let at = url
  for (let hop = 0; ; hop++) {
    const u = parseUrl(at, HF_ORIGIN)
    if (!u || u.protocol !== 'https:') throw new HubError('Hugging Face sent an address that is not secure.', 0)
    const headers: Record<string, string> = { 'User-Agent': USER_AGENT, ...init.headers }
    if (token && isHfHost(u)) {
      // fetch would refuse the header with an error that quotes the token.
      if (!isSendable(token)) throw new HubError(BAD_HF_TOKEN, 0, true)
      headers.Authorization = `Bearer ${token}`
    } else delete headers.Authorization
    const res = await deps.fetch(u.href, { method: init.method ?? 'GET', headers, redirect: 'manual', signal: init.signal })
    const loc = res.status >= 300 && res.status < 400 ? res.headers.get('location') : null
    if (!loc) return res
    await res.body?.cancel().catch(() => undefined)
    if (hop >= MAX_REDIRECTS) throw new HubError('Hugging Face sent too many redirects.', res.status)
    // A relative Location is read against the address that sent it.
    const next = parseUrl(loc, u.href)
    if (!next) throw new HubError('Hugging Face sent an address that could not be read.', res.status)
    at = next.href
  }
}

export interface HubAnswer {
  res: Response
  /** Whether the token was sent (it is sent only after the first try was refused). */
  withToken: boolean
}

/**
 * Asks without the token first, and again with it when that was refused (401, 403) or not found (404: a private
 * repository looks missing to anyone without access). `useToken` = a first try with the token already (a download that
 * learned the repository needs it).
 */
export async function hubGet(deps: HubDeps, url: string, init: RequestInitLite = {}, useToken = false): Promise<HubAnswer> {
  const token = await deps.token().catch(() => null)
  if (useToken && token) return { res: await hubRequest(deps, url, init, token), withToken: true }
  const first = await hubRequest(deps, url, init, null)
  if (token && (first.status === 401 || first.status === 403 || first.status === 404)) {
    await first.body?.cancel().catch(() => undefined)
    return { res: await hubRequest(deps, url, init, token), withToken: true }
  }
  return { res: first, withToken: false }
}

/** The error to throw for a non-OK Hub answer. */
export function hubFailure(res: Response, withToken: boolean): HubError {
  if (res.status === 401 || res.status === 403) return new HubError(refusedMessage(withToken), res.status, true)
  return new HubError(statusMessage(res.status), res.status)
}

async function hubJson<T>(deps: HubDeps, url: string): Promise<{ body: T; link: string | null }> {
  const { res, withToken } = await hubGet(deps, url, { headers: { Accept: 'application/json' } })
  if (!res.ok) {
    await res.body?.cancel().catch(() => undefined)
    throw hubFailure(res, withToken)
  }
  let body: T
  try {
    body = (await res.json()) as T
  } catch {
    throw new HubError('Hugging Face sent an answer that could not be read.', res.status)
  }
  return { body, link: res.headers.get('link') }
}

/** The address of `rel="next"` in a Link header, or null. */
export function nextLink(link: string | null): string | null {
  if (!link) return null
  for (const part of link.split(/,\s*(?=<)/)) {
    const m = /^\s*<([^>]+)>\s*;\s*rel="?next"?/i.exec(part)
    if (m) return m[1]
  }
  return null
}

// ---------- Search ----------

const SORTS: readonly DiscoverSort[] = ['downloads', 'lastModified', 'likes']
const CURSOR_RE = /^[A-Za-z0-9%_=+/.~-]{1,4000}$/
export const MAX_QUERY = 200

export interface CleanSearch {
  query: string
  format: DiscoverFormat
  sort: DiscoverSort
  limit: number
  cursor: string | null
}

export function cleanSearch(raw: unknown): CleanSearch {
  const r = (raw ?? {}) as Partial<DiscoverSearchRequest>
  const query = typeof r.query === 'string' ? r.query.trim() : ''
  if (query.length > MAX_QUERY) throw new Error('The search text is too long.')
  const format: DiscoverFormat = r.format === 'basalt' ? 'basalt' : 'gguf'
  const sort = SORTS.includes(r.sort as DiscoverSort) ? (r.sort as DiscoverSort) : 'downloads'
  const limit = typeof r.limit === 'number' && Number.isFinite(r.limit) ? Math.min(100, Math.max(1, Math.floor(r.limit))) : 30
  const cursor = typeof r.cursor === 'string' && r.cursor ? r.cursor : null
  if (cursor && !CURSOR_RE.test(cursor)) throw new Error('The page marker is not valid.')
  return { query, format, sort, limit, cursor }
}

export function searchUrl(req: CleanSearch): string {
  const p = new URLSearchParams()
  // The Hub's tag for the format. It sets "gguf" itself; "basalt" comes from the authors, so a few of those hold no pack.
  p.set('filter', req.format)
  if (req.query) p.set('search', req.query)
  p.set('sort', req.sort)
  p.set('direction', '-1')
  p.set('limit', String(req.limit))
  // `expand` keeps the answer to these fields (without it each entry carries the whole file list).
  for (const f of ['author', 'downloads', 'likes', 'lastModified', 'gated', 'private']) p.append('expand[]', f)
  if (req.cursor) p.set('cursor', decodeURIComponent(req.cursor))
  return `${HF_ORIGIN}/api/models?${p.toString()}`
}

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)

/** One entry of the Hub's model list as a DiscoverRepo; null when it has no usable id. */
export function parseRepo(raw: unknown): DiscoverRepo | null {
  const r = (raw ?? {}) as Record<string, unknown>
  const id = typeof r.id === 'string' ? r.id : typeof r.modelId === 'string' ? r.modelId : ''
  const slash = id.indexOf('/')
  if (slash <= 0 || slash === id.length - 1) return null
  return {
    id,
    author: typeof r.author === 'string' && r.author ? r.author : id.slice(0, slash),
    name: id.slice(slash + 1),
    downloads: num(r.downloads),
    likes: num(r.likes),
    lastModified: typeof r.lastModified === 'string' ? r.lastModified : null,
    gated: !!r.gated,
    private: r.private === true
  }
}

export function parseSearch(body: unknown, link: string | null): DiscoverSearchResult {
  const repos = (Array.isArray(body) ? body : []).map(parseRepo).filter((r): r is DiscoverRepo => r !== null)
  let nextCursor: string | null = null
  const next = nextLink(link)
  if (next && URL.canParse(next)) nextCursor = new URL(next).searchParams.get('cursor')
  return { repos, nextCursor: nextCursor ? encodeURIComponent(nextCursor) : null }
}

export async function searchRepos(deps: HubDeps, raw: unknown): Promise<DiscoverSearchResult> {
  const req = cleanSearch(raw)
  const { body, link } = await hubJson<unknown>(deps, searchUrl(req))
  return parseSearch(body, link)
}

// ---------- A repository ----------

export interface RepoInfo {
  /** The commit the newest revision points at; null when the Hub did not say. */
  sha: string | null
  /** ISO date of the last change, when the Hub said. */
  lastModified: string | null
  gated: boolean
  private: boolean
}

const encodePath = (p: string): string => p.split('/').map(encodeURIComponent).join('/')

export async function repoInfo(deps: HubDeps, repo: string): Promise<RepoInfo> {
  const { body } = await hubJson<Record<string, unknown>>(deps, `${HF_ORIGIN}/api/models/${encodePath(repo)}`)
  const sha = typeof body.sha === 'string' && /^[0-9a-f]{40}$/.test(body.sha) ? body.sha : null
  const lastModified = typeof body.lastModified === 'string' && body.lastModified.length <= 40 ? body.lastModified : null
  return { sha, lastModified, gated: !!body.gated, private: body.private === true }
}

export interface RepoFile {
  path: string
  size: number
  /** Lower case hex of the LFS sha256; null for a file not kept with LFS. */
  sha256: string | null
}

/** The files among the Hub's tree entries (folders are left out). */
export function parseTree(body: unknown): RepoFile[] {
  const out: RepoFile[] = []
  for (const e of Array.isArray(body) ? body : []) {
    const r = (e ?? {}) as Record<string, unknown>
    if (r.type !== 'file' || typeof r.path !== 'string') continue
    const lfs = (r.lfs ?? {}) as Record<string, unknown>
    const size = num(lfs.size) ?? num(r.size)
    if (size === null) continue
    const sha = typeof lfs.oid === 'string' && /^[0-9a-fA-F]{64}$/.test(lfs.oid) ? lfs.oid.toLowerCase() : null
    out.push({ path: r.path, size, sha256: sha })
  }
  return out
}

const MAX_TREE_PAGES = 60

/** Every file of the repository at `revision`, following the Hub's pages. */
export async function listRepoFiles(deps: HubDeps, repo: string, revision: string): Promise<RepoFile[]> {
  let url: string | null = `${HF_ORIGIN}/api/models/${encodePath(repo)}/tree/${encodeURIComponent(revision)}?recursive=true`
  const files: RepoFile[] = []
  for (let page = 0; url && page < MAX_TREE_PAGES; page++) {
    const { body, link } = await hubJson<unknown>(deps, url)
    files.push(...parseTree(body))
    const next: string | null = nextLink(link)
    const nextUrl: URL | null = next ? parseUrl(next, url as string) : null
    // Only the Hub's own next page; anything else ends the list.
    url = nextUrl && isHfHost(nextUrl) ? nextUrl.href : null
  }
  return files
}

/** The download address of a file at a revision. */
export function resolveUrl(repo: string, revision: string, path: string): string {
  return `${HF_ORIGIN}/${encodePath(repo)}/resolve/${encodeURIComponent(revision)}/${encodePath(path)}`
}
