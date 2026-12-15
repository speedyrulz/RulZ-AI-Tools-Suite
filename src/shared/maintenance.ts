// The pure parts of the Maintenance page: reading what a check finds (torch's CUDA tag, the driver's CUDA, onnxruntime
// packages, the WSL list, free space), sorting an app's folders for the disk use list, the one rule for what Clean up may
// move to the Recycle Bin, and the plain-text report. Nothing here touches the disk or starts a program.
import type { CatalogApp } from './types'

/** Sizes as the launcher writes them everywhere ("1.2 GB"); "—" for a size that isn't known. */
export function formatSize(bytes: number | null | undefined, digits = 1): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return '—'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let v = bytes
  let i = 0
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024
    i++
  }
  return `${v.toFixed(i >= 2 ? digits : 0)} ${units[i]}`
}

// ---------- What a check reports ----------

/** ok = fine, warn = worth a look, danger = something is broken. Always shown as an icon and a word, never colour only. */
export type Level = 'ok' | 'warn' | 'danger'

export interface CheckItem {
  level: Level
  text: string
}

/** One app's row on the Maintenance page. */
export interface CheckRow {
  appId: string
  name: string
  /** The worst level among the items. */
  level: Level
  items: CheckItem[]
  /** Setup is unfinished or the environment's Python doesn't run: the Repair button applies. */
  repair: boolean
}

const RANK: Record<Level, number> = { ok: 0, warn: 1, danger: 2 }

export function worstLevel(items: readonly CheckItem[]): Level {
  let worst: Level = 'ok'
  for (const i of items) if (RANK[i.level] > RANK[worst]) worst = i.level
  return worst
}

export const LEVEL_WORD: Record<Level, string> = { ok: 'OK', warn: 'Warning', danger: 'Problem' }

// ---------- torch, the driver and onnxruntime ----------

export interface CudaVersion {
  major: number
  minor: number
}

export interface TorchInfo {
  /** "2.9.0+cu128" as written in the package, without the "Version: " */
  version: string
  /** cuda: a "+cuNNN" build. cpu: "+cpu". other: another tag (rocm, xpu). plain: no tag (on Windows PyPI that is the CPU build). */
  build: 'cuda' | 'cpu' | 'other' | 'plain'
  cuda: CudaVersion | null
}

/** Reads the "Version:" line of a package's METADATA. The text may be only its first few KB. */
export function parseTorchVersion(metadata: string): TorchInfo | null {
  const m = /^Version:[ \t]*(\S+)[ \t]*$/m.exec(metadata)
  if (!m) return null
  const version = m[1]
  const tag = /\+(.+)$/.exec(version)?.[1]?.toLowerCase()
  if (!tag) return { version, build: 'plain', cuda: null }
  if (tag === 'cpu') return { version, build: 'cpu', cuda: null }
  const cu = /^cu(\d{2,4})$/.exec(tag)
  if (cu) {
    // cu118 = 11.8, cu128 = 12.8, cu130 = 13.0: the last digit is the minor version.
    const digits = cu[1]
    return { version, build: 'cuda', cuda: { major: Number(digits.slice(0, -1)), minor: Number(digits.slice(-1)) } }
  }
  return { version, build: 'other', cuda: null }
}

/** The CUDA version in the header of a plain `nvidia-smi` ("CUDA Version: 12.9"); null when it isn't there. */
export function parseDriverCuda(out: string | null): CudaVersion | null {
  const m = out ? /CUDA Version:\s*(\d+)\.(\d+)/i.exec(out) : null
  return m ? { major: Number(m[1]), minor: Number(m[2]) } : null
}

/** True when the PyTorch build needs a newer CUDA than the driver offers. */
export function torchNeedsNewerDriver(torch: CudaVersion, driver: CudaVersion): boolean {
  return torch.major > driver.major || (torch.major === driver.major && torch.minor > driver.minor)
}

export const cudaText = (v: CudaVersion): string => `${v.major}.${v.minor}`

/** The name of a package's dist-info folder among the entries of site-packages ("torch-2.9.0+cu128.dist-info"), or null. */
export function findDistInfo(entries: readonly string[], pkg: string): string | null {
  // dist-info names write "-" of a package name as "_" ("onnxruntime_gpu-1.20.1.dist-info").
  const want = pkg.toLowerCase().replace(/-/g, '_')
  for (const e of entries) {
    const m = /^(.+?)-\d[^\\/]*\.dist-info$/i.exec(e)
    if (m && m[1].toLowerCase().replace(/-/g, '_') === want) return e
  }
  return null
}

/** Both the CPU and the GPU onnxruntime are installed: the CPU one wins and the GPU one is never used. */
export function onnxruntimeClash(entries: readonly string[]): boolean {
  return findDistInfo(entries, 'onnxruntime') !== null && findDistInfo(entries, 'onnxruntime-gpu') !== null
}

export const ONNX_FIX = 'Uninstall onnxruntime and keep onnxruntime-gpu: in the app\'s folder run .venv\\Scripts\\python.exe -m pip uninstall onnxruntime, then pip install --force-reinstall onnxruntime-gpu.'

// ---------- WSL ----------

/** The names `wsl.exe -l -q` prints. Its output is UTF-16 (little endian) with NULs; plain text is read as it is. */
export function decodeWslList(raw: Buffer | string): string[] {
  let text: string
  if (typeof raw === 'string') text = raw
  else if (raw.length >= 2 && (raw[0] === 0xff && raw[1] === 0xfe)) text = raw.toString('utf16le')
  else if (raw.length >= 2 && (raw[1] === 0 || raw[0] === 0)) text = raw.toString('utf16le')
  else text = raw.toString('utf8')
  return text
    .replace(/\ufeff/g, '')
    .replace(/\u0000/g, '')
    .split(/\r?\n/)
    .map((l) => l.replace(/\(Default\)/i, '').trim())
    .filter(Boolean)
}

export const WSL_DISTRO = 'Ubuntu-24.04'

export function hasDistro(list: readonly string[], name = WSL_DISTRO): boolean {
  return list.some((d) => d.toLowerCase() === name.toLowerCase())
}

/** The apps that run inside WSL (read from their catalog entries and READMEs). */
export const WSL_APPS: ReadonlySet<string> = new Set(['comfyui-launcher', 'model-merger', 'workflow-to-bucket'])

/** Source apps whose Python environment lives inside WSL, not in the install folder. */
const NO_WINDOWS_VENV: ReadonlySet<string> = new Set(['workflow-to-bucket'])

/** The folder names a Python environment is made under (what the apps' setup steps and install.bat files create). */
export function venvNames(app: CatalogApp): string[] {
  if (app.install.kind !== 'source' || NO_WINDOWS_VENV.has(app.id)) return []
  const named: string[] = []
  const steps = app.install.setup.map((s) => s.run.join(' '))
  const launch = [app.launch.target, ...(app.launch.args ?? [])].join(' ')
  for (const text of [...steps, launch]) {
    // "python -m venv .venv" names the folder; ".venv\Scripts\python.exe" is a path into it.
    const found = [...text.matchAll(/-m venv\s+(\.venv|venv)(?=\s|$)/g), ...text.matchAll(/(?:^|[\s\\/])(\.venv|venv)[\\/]/g)]
    for (const m of found) if (!named.includes(m[1])) named.push(m[1])
  }
  for (const n of ['.venv', 'venv']) if (!named.includes(n)) named.push(n)
  return named
}

// ---------- Free space ----------

export const GB = 1024 ** 3
export const FREE_WARN = 20 * GB
export const FREE_DANGER = 5 * GB

export function freeSpaceLevel(freeBytes: number): Level {
  return freeBytes < FREE_DANGER ? 'danger' : freeBytes < FREE_WARN ? 'warn' : 'ok'
}

/** "D:" of "D:\Apps\X"; null for a path without a drive letter. */
export function driveOf(path: string): string | null {
  const m = /^([a-z]:)[\\/]/i.exec(path)
  return m ? m[1].toUpperCase() : null
}

// ---------- Disk use ----------

export type DiskKind = 'program' | 'venv' | 'models' | 'outputs' | 'other'

export const DISK_KINDS: readonly DiskKind[] = ['program', 'venv', 'models', 'outputs', 'other']
export const DISK_KIND_LABEL: Record<DiskKind, string> = {
  program: 'Program',
  venv: 'Python environment',
  models: 'Models',
  outputs: 'Outputs',
  other: 'Other'
}

// The top-level folder names the apps use (their READMEs and catalog entries): models are downloaded base models and
// weights, outputs are what training and rendering write. A folder in none of the lists is the program's own.
const VENV_DIRS = new Set(['.venv', 'venv'])
const MODEL_DIRS = new Set(['models', 'model', 'checkpoints', 'weights', 'llama.cpp', 'llama-cpp'])
const OUTPUT_DIRS = new Set(['output', 'outputs', 'runs', 'samples', 'loras', 'exports', 'results', 'renders'])
const OTHER_DIRS = new Set(['datasets', 'data', 'cache', '.cache', 'logs', 'temp', 'tmp', 'downloads', '.git', 'backups'])

/** Which kind a top-level entry of an install folder belongs to. `isDir` false = a file in the folder's root. */
export function classifyTopLevel(name: string, isDir: boolean): DiskKind {
  if (!isDir) return 'program'
  const n = name.toLowerCase()
  if (VENV_DIRS.has(n)) return 'venv'
  if (MODEL_DIRS.has(n)) return 'models'
  if (OUTPUT_DIRS.has(n)) return 'outputs'
  if (OTHER_DIRS.has(n)) return 'other'
  return 'program'
}

export interface DiskApp {
  appId: string
  name: string
  dir: string
  total: number
  program: number
  venv: number
  models: number
  outputs: number
  other: number
}

export interface DiskCache {
  id: 'huggingface' | 'pip' | 'torch'
  label: string
  path: string
  /** null: the folder isn't there. */
  bytes: number | null
}

export interface DiskReport {
  measuredAt: number
  apps: DiskApp[]
  caches: DiskCache[]
}

export interface DiskProgress {
  files: number
  /** What is being counted now (an app's name or a cache's label). */
  label: string
}

/** The shared caches' folders: HF_HOME / TORCH_HOME when set, else the default under the home folder. */
export function cacheFolders(env: Record<string, string | undefined>, home: string): { id: DiskCache['id']; label: string; path: string }[] {
  const join = (...p: string[]): string => p.join('\\').replace(/[\\/]+$/, '')
  const local = env.LOCALAPPDATA || join(home, 'AppData', 'Local')
  return [
    { id: 'huggingface', label: 'Hugging Face cache', path: env.HF_HOME?.trim() || join(home, '.cache', 'huggingface') },
    { id: 'pip', label: 'pip cache', path: join(local, 'pip', 'Cache') },
    { id: 'torch', label: 'PyTorch cache', path: env.TORCH_HOME?.trim() || join(home, '.cache', 'torch') }
  ]
}

/** What the disk use list shows for a cache that was measured earlier but isn't there now, and the like. */
export function cleanDiskReport(raw: unknown): DiskReport | null {
  if (!raw || typeof raw !== 'object') return null
  const r = raw as Partial<DiskReport>
  if (typeof r.measuredAt !== 'number' || !Array.isArray(r.apps) || !Array.isArray(r.caches)) return null
  const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : 0)
  const apps: DiskApp[] = []
  for (const a of r.apps as Partial<DiskApp>[]) {
    if (!a || typeof a.appId !== 'string' || typeof a.name !== 'string' || typeof a.dir !== 'string') continue
    apps.push({
      appId: a.appId,
      name: a.name,
      dir: a.dir,
      total: num(a.total),
      program: num(a.program),
      venv: num(a.venv),
      models: num(a.models),
      outputs: num(a.outputs),
      other: num(a.other)
    })
  }
  const caches: DiskCache[] = []
  for (const c of r.caches as Partial<DiskCache>[]) {
    if (!c || (c.id !== 'huggingface' && c.id !== 'pip' && c.id !== 'torch') || typeof c.label !== 'string' || typeof c.path !== 'string') continue
    caches.push({ id: c.id, label: c.label, path: c.path, bytes: typeof c.bytes === 'number' && Number.isFinite(c.bytes) ? c.bytes : null })
  }
  return { measuredAt: r.measuredAt, apps, caches }
}

// ---------- Clean up ----------

export interface Install {
  appId: string
  /** The install folder as the launcher recorded it. */
  dir: string
  /** Installed by the launcher (only those have leftovers of its own). */
  managed: boolean
}

export type LeftoverKind = 'old' | 'new'

export interface CleanupItem {
  /** The folder to move to the Recycle Bin. */
  path: string
  kind: 'old' | 'new' | 'pip'
  /** The app it belongs to (leftovers), or null for the pip cache. */
  appId: string | null
  label: string
  bytes: number
}

const norm = (p: string): string => p.replace(/\//g, '\\').replace(/\\+$/, '').toLowerCase()

/**
 * The two folders next to an install folder that the launcher itself leaves behind (archive.ts: stagingDir and
 * backupDir). Only these exact names, only next to a launcher-made install.
 */
export function leftoverPaths(install: Install): { path: string; kind: LeftoverKind }[] {
  if (!install.managed || !install.dir.trim()) return []
  const dir = install.dir.replace(/[\\/]+$/, '')
  return [
    { path: `${dir}.rulz-old`, kind: 'old' },
    { path: `${dir}.rulz-new`, kind: 'new' }
  ]
}

export type CleanupVerdict =
  | { ok: true; kind: 'old' | 'new' | 'pip'; appId: string | null }
  | { ok: false; reason: string }

export interface CleanupContext {
  installs: readonly Install[]
  /** The pip cache folder, as measured (see cacheFolders). */
  pipCache: string
  /** appId -> a job (install, update, repair, uninstall) is running or about to start. */
  busy: (appId: string) => boolean
  /** Any job at all is running (pip is used by every setup). */
  anyBusy: () => boolean
  /** Whether the app's install folder is there: with no folder, a ".rulz-old" is the only copy of the app. */
  installPresent: (dir: string) => boolean
}

/**
 * The one rule for Clean up: a path is allowed only when it is exactly "<install dir>.rulz-old" or ".rulz-new" of a
 * launcher-made install with no job running (and, for ".rulz-old", with the install folder in place), or exactly the pip
 * cache folder while no job runs. Whether the folder is a link is checked by the caller with lstat, right before the move.
 */
export function cleanupVerdict(path: string, ctx: CleanupContext): CleanupVerdict {
  const p = norm(path)
  if (!p) return { ok: false, reason: 'No folder given' }
  if (p === norm(ctx.pipCache)) {
    return ctx.anyBusy() ? { ok: false, reason: 'An install, update or repair is running: pip is in use' } : { ok: true, kind: 'pip', appId: null }
  }
  for (const install of ctx.installs) {
    for (const c of leftoverPaths(install)) {
      if (norm(c.path) !== p) continue
      if (ctx.busy(install.appId)) return { ok: false, reason: 'An install, update or repair of this app is running' }
      if (c.kind === 'old' && !ctx.installPresent(install.dir)) {
        return { ok: false, reason: 'The install folder is missing, so this is the only copy of the app' }
      }
      return { ok: true, kind: c.kind, appId: install.appId }
    }
  }
  return { ok: false, reason: 'Not a folder the launcher leaves behind' }
}

export interface CleanupResult {
  /** Paths moved to the Recycle Bin. */
  moved: string[]
  /** Paths left alone, each with the plain reason. */
  failed: { path: string; reason: string }[]
}

// ---------- The report ----------

/** Replaces the user's home folder (either slash, any case) with %USERPROFILE%, so the report holds no user name. */
export function redactHome(text: string, home: string): string {
  const h = home.trim().replace(/[\\/]+$/, '')
  if (!h) return text
  const escaped = h
    .split(/[\\/]+/)
    .map((part) => part.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
    .join('[\\\\/]+')
  return text.replace(new RegExp(escaped, 'gi'), '%USERPROFILE%')
}

export function reportText(rows: readonly CheckRow[], home: string, at: Date = new Date()): string {
  const lines: string[] = [`RulZ AI Tools Suite health check, ${at.toISOString().slice(0, 16).replace('T', ' ')}`, '']
  for (const row of rows) {
    lines.push(`${row.name}: ${LEVEL_WORD[row.level]}`)
    for (const i of row.items) lines.push(`  ${LEVEL_WORD[i.level]}: ${i.text}`)
    lines.push('')
  }
  if (!rows.length) lines.push('No apps are installed.')
  return redactHome(lines.join('\n').trimEnd() + '\n', home)
}
