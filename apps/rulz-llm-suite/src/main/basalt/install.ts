// The pieces of installing Basalt: which release there is and whether it can be trusted, the pinned downloads it needs
// besides (uv, cuBLAS), and the environments of their processes. service.ts puts them together.
import { promises as fs } from 'node:fs'
import { delimiter, join, relative } from 'node:path'
import { GITHUB_REPO } from '@shared/basalt'
import { verifyMinisign } from './minisign'
import type { Runner, RunResult } from './run'

/** The minisign keys of the repositories whose releases are signed (docs/release-manifest.md of Basalt), by lower-case name. */
const KEYS: Record<string, string> = { 'jesdga95/basalt': 'RWRhA2IaIZdjqpYwsI09d0kn79OedZqql6BE0BIpxuM49IRvLdET+a65' }

/** A download that is the same for every version of Basalt, so its checksum is part of the app. */
export interface Pinned {
  name: string
  version: string
  url: string
  host: string
  size: number
  sha256: string
}

/** The uv release Basalt itself pins (cmake/python_env.cmake); it makes the Python environment. */
export const UV: Pinned = {
  name: 'uv',
  version: '0.12.19',
  url: 'https://github.com/astral-sh/uv/releases/download/0.12.19/uv-x86_64-pc-windows-msvc.zip',
  host: 'github.com',
  size: 17_955_780,
  sha256: '6dbb02d79e419522f1c500f0adb1cddcff0cda7d59b0d66ea7f5e3b4a1b2f5f0'
}

/** The CUDA version whose libraries the app can fetch; Basalt looks for cuBLAS by this number. */
const CUDA_MAJOR = 13

/** cuBLAS of CUDA 13.0.2, the toolkit Basalt's releases for Windows are built with. */
export const CUBLAS: Pinned = {
  name: 'cuBLAS',
  version: '13.1.0.3',
  url: 'https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-13.1.0.3-archive.zip',
  host: 'developer.download.nvidia.com',
  size: 403_672_823,
  sha256: '4ac4847bbe4f7709b244956fcfc32197a2954ee70b155cb67eebd9ee26f7e339'
}
export const CUBLAS_DLLS = ['cublas64_13.dll', 'cublasLt64_13.dll']

export interface Release {
  version: string
  tag: string
  /** The lowest NVIDIA driver, as its major number; null = not said. */
  minDriver: string | null
  asset: { name: string; size: number; sha256: string }
}

const VERSION = /^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z][0-9A-Za-z.+-]{0,40})?$/
/** One part of a URL: nothing that could lead out of its folder. */
const NAME = /^[A-Za-z0-9][A-Za-z0-9._+-]{0,150}$/
const SHA256 = /^[0-9a-f]{64}$/i
const MAX_ASSET_BYTES = 8 * 1024 ** 3
const plain = (v: unknown): v is string => typeof v === 'string' && NAME.test(v) && !v.includes('..')

/** The Windows archive in the text of a release.json. Throws a sentence when there is none this app can install. */
export function parseRelease(json: string): Release {
  let doc: Record<string, unknown>
  try {
    doc = JSON.parse(json) as Record<string, unknown>
  } catch {
    doc = {}
  }
  if (typeof doc?.schema === 'number' && doc.schema !== 1) throw new Error('The newest Basalt release describes itself in a way this version of LLM Suite does not know. Update LLM Suite.')
  const { version, tag, min_driver: driver } = doc ?? {}
  if (doc?.schema !== 1 || typeof version !== 'string' || !VERSION.test(version) || !plain(tag) || !Array.isArray(doc.assets)) throw new Error('The newest Basalt release has a release.json that cannot be read.')
  const asset = (doc.assets as (Record<string, unknown> | null)[]).find((a) => a?.platform === 'windows-x64')
  if (!asset) throw new Error(`Basalt ${version} has no build for Windows.`)
  const { name, size, sha256, cuda_version: cuda } = asset
  if (!plain(name) || !name.endsWith('.zip') || typeof size !== 'number' || !Number.isSafeInteger(size) || size <= 0 || size > MAX_ASSET_BYTES || typeof sha256 !== 'string' || !SHA256.test(sha256))
    throw new Error('The newest Basalt release has a release.json that cannot be read.')
  const major = typeof cuda === 'string' ? Number.parseInt(cuda, 10) : CUDA_MAJOR
  if (major !== CUDA_MAJOR) throw new Error(`Basalt ${version} needs CUDA ${cuda as string}, which this version of LLM Suite cannot set up. Update LLM Suite.`)
  return {
    version,
    tag,
    minDriver: typeof driver === 'number' && Number.isFinite(driver) ? String(driver) : null,
    asset: { name, size, sha256: sha256.toLowerCase() }
  }
}

/** Whether version `a` is newer than `b`. "1.2.0-rc1" comes before "1.2.0". */
export function isNewer(a: string, b: string): boolean {
  const parts = (v: string): { core: number[]; rest: string } => {
    const m = /^(\d+)\.(\d+)\.(\d+)(.*)$/.exec(v)
    return m ? { core: m.slice(1, 4).map(Number), rest: m[4] } : { core: [0, 0, 0], rest: v }
  }
  const x = parts(a)
  const y = parts(b)
  const i = x.core.findIndex((n, at) => n !== y.core[at])
  if (i >= 0) return x.core[i] > y.core[i]
  if (!x.rest || !y.rest) return !x.rest && !!y.rest
  return x.rest.localeCompare(y.rest, 'en', { numeric: true }) > 0
}

/** The folder of an installed release: two builds of one version (of a fork, say) never share one. */
export const folderOf = (r: Release): string => `${r.version}-${r.asset.sha256.slice(0, 8)}`
export const isVersionFolder = (name: string): boolean => /^\d+\.\d+\.\d+[0-9A-Za-z.+-]*-[0-9a-f]{8}$/.test(name) && !name.includes('..')

// ---------- Downloads ----------

/** What a failed download or a failed write means for the person. */
export function explain(e: unknown, what: string, host: string): Error {
  const err = e as NodeJS.ErrnoException & { cause?: NodeJS.ErrnoException }
  const code = err.code ?? err.cause?.code
  if (code === 'ENOSPC') return new Error(`${what} could not be saved: the disk with the app's data folder is full. Free some space and try again.`)
  if (code && /CERT|SELF_SIGNED|UNABLE_TO/.test(code)) return new Error(`${what} could not be downloaded: the secure connection to ${host} was refused (${code}). A virus scanner or a company network may be opening it.`)
  // Node's fetch says only "fetch failed" or "terminated"; the reason is in the cause.
  if (err instanceof TypeError || err.name === 'TimeoutError') return new Error(`${what} could not be downloaded: no connection to ${host}${code ? ` (${code})` : ''}. Check the internet connection and any proxy or firewall, then try again.`)
  const why = /[.!?]$/.test(err.message) ? err.message : `${err.message}.`
  return new Error(`${what} could not be downloaded. ${why}`)
}

const MANIFEST_MS = 30_000
const MAX_MANIFEST_BYTES = 1024 * 1024

async function fetchSmall(f: typeof fetch, url: string, signal: AbortSignal | undefined): Promise<Uint8Array | null> {
  const limit = AbortSignal.timeout(MANIFEST_MS)
  const res = await f(url, { signal: signal ? AbortSignal.any([signal, limit]) : limit, headers: { 'User-Agent': 'RulZ-LLM-Suite' } })
  if (res.status === 404) return null
  if (!res.ok) throw new Error(`GitHub answered ${res.status}.`)
  if (res.url && !res.url.startsWith('https:')) throw new Error('GitHub sent the app to an address that is not secure.')
  const body = new Uint8Array(await res.arrayBuffer())
  if (body.length > MAX_MANIFEST_BYTES) throw new Error('The file is far too large.')
  return body
}

/**
 * The newest release of a repository. For a repository whose key the app knows the signature has to be right; another
 * one is taken as GitHub serves it.
 */
export async function newestRelease(repo: string, f: typeof fetch, signal?: AbortSignal): Promise<Release> {
  if (!GITHUB_REPO.test(repo)) throw new Error(`"${repo}" is not a GitHub repository. Write it as owner/name.`)
  const base = `https://github.com/${repo}/releases/latest/download/release.json`
  const key = KEYS[repo.toLowerCase()]
  const what = 'The list of Basalt releases'
  let manifest: Uint8Array | null
  let signature: Uint8Array | null
  try {
    ;[manifest, signature] = await Promise.all([fetchSmall(f, base, signal), key ? fetchSmall(f, `${base}.minisig`, signal) : null])
  } catch (e) {
    throw explain(e, what, 'github.com')
  }
  if (!manifest) throw new Error(`github.com/${repo} has no release that LLM Suite can install (a release needs a release.json).`)
  if (key) {
    try {
      if (!signature) throw new Error('It has no signature.')
      verifyMinisign(manifest, new TextDecoder().decode(signature), key)
    } catch (e) {
      throw new Error(`The newest release of ${repo} is not signed with the key this app knows, so the app does not use it. ${(e as Error).message}`)
    }
  }
  return parseRelease(new TextDecoder().decode(manifest))
}

export const assetUrl = (repo: string, r: Release): string => `https://github.com/${repo}/releases/download/${encodeURIComponent(r.tag)}/${encodeURIComponent(r.asset.name)}`

// ---------- Files ----------

/** Whether a folder is an install root: its program in bin (where every build puts it) and the Python server beside that. */
export const isRoot = async (root: string, exeName: string): Promise<boolean> => (await isFile(join(root, 'bin', exeName))) && (await isFile(join(root, 'serve', 'server.py')))

/**
 * The install root in what the person or an archive gave: the root itself, its bin folder, basalt.exe, or a folder with
 * the root in it. (Basalt itself takes the folder above the one its program is in.) Null when there is none.
 */
export async function findRoot(given: string, exeName: string): Promise<string | null> {
  for (const root of [given, join(given, '..'), join(given, '..', '..')]) if (await isRoot(root, exeName)) return root
  const inside = await fs.readdir(given, { withFileTypes: true }).catch(() => [])
  for (const e of inside) if (e.isDirectory() && (await isRoot(join(given, e.name), exeName))) return join(given, e.name)
  return null
}

export const isFile = (path: string): Promise<boolean> =>
  fs.stat(path).then(
    (s) => s.isFile(),
    () => false
  )

/** Moves a file or folder. A virus scanner often still reads what was just unpacked, and Windows then refuses for a moment. */
export async function move(from: string, to: string, attempts = 20): Promise<void> {
  for (let left = attempts - 1; ; left--) {
    try {
      return await fs.rename(from, to)
    } catch (e) {
      if (!/^(EPERM|EBUSY|EACCES)$/.test((e as NodeJS.ErrnoException).code ?? '') || left <= 0) throw e
      await new Promise((r) => setTimeout(r, 300))
    }
  }
}

export const removeAll = (path: string): Promise<void> => fs.rm(path, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 })

/**
 * Unpacks a zip with Windows' own tar.exe (bsdtar, Windows 10 1803 and later). It works in the target folder with a
 * relative path, because that tar cannot take a path with letters outside the system's code page.
 */
export async function tarUnzip(runner: Runner, zip: string, dir: string, signal: AbortSignal): Promise<void> {
  const tar = join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'tar.exe')
  const r = await runner.run(tar, ['-xf', relative(dir, zip)], { cwd: dir, env: process.env, timeoutMs: 15 * 60_000, signal })
  if (r.code !== 0) throw new Error(`The download could not be unpacked: ${r.timedOut ? 'it took too long' : (r.error?.message ?? (r.lines.slice(-3).join(' ') || `tar.exe ended with exit code ${r.code}`))}`)
}

// ---------- Processes ----------

/** Settings of another Python, of conda and of uv, which would lead Basalt's own Python astray. */
const FOREIGN = /^(PYTHON|CONDA_|UV_|VIRTUAL_ENV|__PYVENV)/i

/** The app's engine environment for Basalt's processes: nothing of another Python, and cuBLAS first on the PATH. */
export function basaltEnv(base: NodeJS.ProcessEnv, cublasDir: string | null): NodeJS.ProcessEnv {
  const env = Object.fromEntries(Object.entries(base).filter(([k]) => !FOREIGN.test(k)))
  if (cublasDir) {
    // Windows calls it "Path"; a second spelling beside it would hide one of the two.
    const key = Object.keys(env).find((k) => k.toLowerCase() === 'path') ?? 'PATH'
    env[key] = env[key] ? `${cublasDir}${delimiter}${env[key]}` : cublasDir
  }
  return env
}

/**
 * The environment of `uv sync`: its cache and the Python it downloads stay in the app's folder, and it reads no settings
 * of the person's own uv. `managed`: only a Python uv downloaded itself will do. That must be off for an environment
 * that already works with another Python, because uv would delete it and make a new one.
 */
export function uvEnv(base: NodeJS.ProcessEnv, dataDir: string, managed: boolean): NodeJS.ProcessEnv {
  return {
    ...basaltEnv(base, null),
    UV_CACHE_DIR: join(dataDir, 'cache'),
    UV_PYTHON_INSTALL_DIR: join(dataDir, 'python'),
    UV_PYTHON_BIN_DIR: join(dataDir, 'python', 'bin'),
    UV_PYTHON_DOWNLOADS: 'automatic',
    ...(managed ? { UV_MANAGED_PYTHON: '1' } : {}),
    // Neither the registry nor the PATH of the PC hears of it.
    UV_PYTHON_INSTALL_REGISTRY: '0',
    UV_PYTHON_NO_REGISTRY: '1',
    UV_PYTHON_INSTALL_BIN: '0',
    UV_NO_CONFIG: '1',
    UV_NO_PROGRESS: '1',
    NO_COLOR: '1'
  }
}

/** `inexact` leaves packages alone that someone added to the environment. */
export const uvSyncArgs = (inexact: boolean): string[] => ['sync', '--locked', '--no-default-groups', ...(inexact ? ['--inexact'] : [])]

/** What a failed `uv sync` means. uv writes "error: ..." and then one "cause: ..." line per step down. */
export function uvProblem(r: RunResult): string {
  const start = "Basalt's Python environment could not be set up"
  if (r.timedOut) return `${start}: it took too long. Try again with a faster connection.`
  if (r.error) return `${start}: uv.exe could not be started (${r.error.message}). A virus scanner may have blocked it.`
  const error = r.lines.find((l) => /^error:/i.test(l.trim()))?.trim().replace(/^error:\s*/i, '')
  const causes = r.lines.filter((l) => /^\s*(cause|caused by):/i.test(l)).map((l) => l.replace(/^\s*[a-z ]+:\s*/i, '').trim())
  if ([error, ...causes].some((l) => /not enough space|no space left|os error (28|112)\b/i.test(l ?? ''))) return `${start}: the disk with the app's data folder is full. Free some space and try again.`
  if ([error, ...causes].some((l) => /error sending request|client error|failed to (download|fetch)|request failed/i.test(l ?? '')))
    return `${start}: uv could not download Python or its packages${causes.length ? ` (${causes.at(-1)})` : ''}. Check the internet connection and any proxy or firewall, then try again.`
  const why = [error ?? r.lines.at(-1) ?? `uv ended with exit code ${r.code}`, ...causes.slice(-1)].join(': ')
  return `${start}. uv says: ${/[.!?]$/.test(why) ? why : `${why}.`}`
}
