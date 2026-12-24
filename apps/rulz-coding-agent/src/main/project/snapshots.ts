// Restore points for "Undo last task". With git installed, each project gets its own repository in
// the app's data folder (never a .git inside the project, so the owner's own repositories are
// untouched). Without git, files the agent changes are copied aside before each change.
import { execFile, spawn } from 'node:child_process'
import { promises as fs, type Dirent } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import type { ChangedFile, TaskRecord } from '@shared/types'
import { SKIP_DIRS } from '../agent/fileTools'
import { toRel } from '../agent/pathGuard'
import { findProgram } from '../agent/syntaxCheck'
import { writeJsonAtomic } from '../util/jsonFile'

export type Snapshot = NonNullable<TaskRecord['snapshot']>

/** Never put into restore points: installed packages, build output, caches. */
export const SNAPSHOT_EXCLUDES = [
  'node_modules/',
  'dist/',
  'out/',
  '.venv/',
  'venv/',
  '__pycache__/',
  '*.pyc',
  '.next/',
  '.cache/',
  '.parcel-cache/',
  'coverage/',
  '.pytest_cache/',
  '.mypy_cache/',
  '*.log',
  'Thumbs.db',
  '.DS_Store',
  // Big build folders their tools rebuild. Restore points don't follow the project's own
  // .gitignore (it often lists files that matter, like .env), so these are named here.
  'target/',
  '.gradle/',
  '.tox/',
  '.nox/',
  '.turbo/',
  '.svelte-kit/',
  '.nuxt/',
  '.angular/',
  '.terraform/'
]

/** Folder names the project walk doesn't go into: the excluded folders above. */
const EXCLUDED_DIRS = new Set([...SKIP_DIRS, ...SNAPSHOT_EXCLUDES.filter((p) => p.endsWith('/')).map((p) => p.slice(0, -1).toLowerCase())])

const splitZ = (out: string | Buffer): string[] => String(out).split('\0').filter(Boolean)

/**
 * Attributes for every file, ahead of the project's own .gitattributes: files are stored and put
 * back byte for byte (no line-ending changes, no LFS or other filters).
 */
const PLAIN_ATTRIBUTES = '* -text -eol -filter -ident -working-tree-encoding\n'

/** Files bigger than this (videos, models…) are left out of restore points. */
const BIG_FILE_BYTES = 50 * 1024 * 1024

export interface Snapshotter {
  readonly kind: 'git' | 'copy'
  begin(taskId: string, label: string): Promise<Snapshot>
  /** Called before the agent changes a file (only the copy fallback needs it). */
  beforeChange(snapshot: Snapshot, rel: string): Promise<void>
  /**
   * Files changed since the snapshot, or null when only the agent's own changes are known.
   * `rescan` (default true) first looks for new very large files to leave out, a walk over the project.
   */
  changedSince(snapshot: Snapshot, opts?: { rescan?: boolean }): Promise<ChangedFile[] | null>
  /**
   * A file's content at the snapshot: null when it didn't exist, undefined when unknown. With `maxBytes`, only that
   * much of its start is kept in memory (a big file may be needed only to say it is too big).
   */
  fileBefore(snapshot: Snapshot, rel: string, maxBytes?: number): Promise<Buffer | null | undefined>
  restore(snapshot: Snapshot, label: string): Promise<void>
}

/** The value of a settled promise, or its error thrown. */
function settled<T>(r: PromiseSettledResult<T>): T {
  if (r.status === 'rejected') throw r.reason
  return r.value
}

let gitChecked: Promise<boolean> | null = null

export function gitInstalled(): Promise<boolean> {
  gitChecked ??= findProgram('git', tmpdir()).then(
    (git) => !!git && new Promise<boolean>((resolve) => void execFile(git, ['--version'], { cwd: dirname(git), windowsHide: true }, (err) => resolve(!err)))
  )
  return gitChecked
}

/** Whether git can be used for this project: one that is only inside the project is never run. */
export async function gitUsable(root: string): Promise<boolean> {
  return (await gitInstalled()) && !!(await findProgram('git', root))
}

/**
 * Whether a file is there but can't be read now: another program has it locked, or access is denied. Read to its end,
 * since Windows opens a file of which only a part is locked.
 */
async function isUnreadable(abs: string): Promise<boolean> {
  try {
    const file = await fs.open(abs, 'r')
    try {
      const chunk = Buffer.allocUnsafe(1024 * 1024)
      while ((await file.read(chunk, 0, chunk.length, null)).bytesRead > 0);
    } finally {
      await file.close()
    }
    return false
  } catch (e) {
    return ['EBUSY', 'EPERM', 'EACCES'].includes((e as NodeJS.ErrnoException).code ?? '')
  }
}

/**
 * What a restore point did not cover: `leftOut` existed when it was made but isn't in it (files and
 * whole folders), `kept` are folders inside those that were covered after all (a repository of its
 * own in a big ignored folder). Undo never deletes a file whose earlier existence it can't know.
 */
interface Coverage {
  leftOut: string[]
  kept: string[]
  /** What `leftOut` was on the disk (see diskId), so it is known again when the task moved or renamed it. */
  ids?: string[]
  /** When the restore point was begun (ms); its commit only has whole seconds. */
  at?: number
}

/** Paths are compared without case: Windows takes Video.mp4 and video.mp4 for the same file. */
const pathKey = (rel: string): string => rel.replace(/\/$/, '').toLowerCase()

/** Whether a path is one the restore point left out, or lies in such a folder (the nearest folder named decides). */
function leftOutTest(c: Coverage): (rel: string) => boolean {
  const leftOut = new Set(c.leftOut.map(pathKey))
  const kept = new Set(c.kept.map(pathKey))
  return (rel) => {
    if (!leftOut.size) return false
    for (let p = pathKey(rel); p; p = p.slice(0, Math.max(0, p.lastIndexOf('/')))) {
      if (kept.has(p)) return false
      if (leftOut.has(p)) return true
    }
    return false
  }
}

/**
 * What a file or folder is on its disk, wherever it is moved to: its file number, and when it was made (a
 * number is used again once its file is deleted). Null when it can't be read or the disk doesn't keep these.
 */
async function diskId(abs: string): Promise<string | null> {
  const st = await fs.lstat(abs, { bigint: true }).catch(() => null)
  return st && st.ino > 0n && st.birthtimeNs > 0n ? `${st.ino}:${st.birthtimeNs}` : null
}

/** `fn` for every item, a batch at a time. */
async function inBatches<T, R>(items: T[], fn: (item: T) => Promise<R>): Promise<R[]> {
  const out: R[] = []
  for (let i = 0; i < items.length; i += 256) out.push(...(await Promise.all(items.slice(i, i + 256).map(fn))))
  return out
}

/** Git folders whose leftover lock files were cleared since the app started. */
const unlocked = new Map<string, Promise<void>>()

/**
 * A git that was killed (a power cut, the app ended) leaves its lock files, and every later restore
 * point and Undo would fail on them. Nothing but this app uses these git folders, so any lock found
 * when one is first used is a leftover. Only then: later ones can belong to a git that is running.
 */
function clearStaleLocks(gitDir: string): Promise<void> {
  const walk = async (dir: string): Promise<void> => {
    for (const e of await fs.readdir(dir, { withFileTypes: true }).catch((): Dirent[] => [])) {
      const abs = join(dir, e.name)
      if (e.isFile() && e.name.endsWith('.lock')) await fs.rm(abs, { force: true }).catch(() => undefined)
      else if (e.isDirectory() && (dir !== gitDir || e.name === 'refs')) await walk(abs)
    }
  }
  let done = unlocked.get(gitDir)
  if (!done) unlocked.set(gitDir, (done = walk(gitDir)))
  return done
}

export class GitSnapshots implements Snapshotter {
  readonly kind = 'git' as const
  private ready: Promise<void> | null = null

  constructor(
    private readonly gitDir: string,
    private readonly workTree: string
  ) {}

  private fullArgs(args: string[]): string[] {
    return [
      '--git-dir',
      this.gitDir,
      '--work-tree',
      this.workTree,
      '-c',
      'core.autocrlf=false',
      '-c',
      'core.safecrlf=false',
      '-c',
      'core.quotepath=false',
      '-c',
      'core.longpaths=true',
      '-c',
      'user.name=RulZ Coding Agent',
      '-c',
      'user.email=agent@rulz.local',
      '-c',
      'commit.gpgsign=false',
      // The owner's own git hooks (set for the whole computer) are not for this repository: this folder never exists.
      '-c',
      `core.hooksPath=${join(this.gitDir, 'rulz-no-hooks')}`,
      '-c',
      'core.fsmonitor=false',
      ...args
    ]
  }

  /** Git by its full path: Windows looks for a bare "git" in the current folder first, and that is the project. */
  private async program(): Promise<string> {
    const git = await findProgram('git', this.workTree)
    if (!git) throw new Error('Git was not found on this computer (one inside the project is never used).')
    return git
  }

  private async git(args: string[], opts: { buffer?: boolean; input?: string } = {}): Promise<string | Buffer> {
    const program = await this.program()
    return new Promise((resolve, reject) => {
      const child = execFile(
        program,
        this.fullArgs(args),
        { cwd: this.workTree, windowsHide: true, maxBuffer: 256 * 1024 * 1024, encoding: opts.buffer ? 'buffer' : 'utf8' },
        (err, stdout, stderr) => {
          if (err) reject(new Error(`git ${args[0]} failed: ${String(stderr || err.message).trim()}`))
          else resolve(stdout)
        }
      )
      if (opts.input !== undefined) child.stdin?.end(opts.input)
    })
  }

  /**
   * The first `maxBytes` bytes git prints. Once they are here the pipe is closed, which ends git, instead of reading a
   * big file to its end only to drop it.
   */
  private async gitHead(args: string[], maxBytes: number): Promise<Buffer> {
    const program = await this.program()
    return new Promise((resolve, reject) => {
      const child = spawn(program, this.fullArgs(args), { cwd: this.workTree, windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] })
      // First: a program that could not be started has no stdout, and says so only through this event.
      child.on('error', reject)
      const kept: Buffer[] = []
      let room = maxBytes
      child.stdout?.on('error', () => undefined)
      child.stdout?.on('data', (d: Buffer) => {
        if (room <= 0) return
        kept.push(d.length > room ? d.subarray(0, room) : d)
        room -= d.length
        if (room > 0) return
        resolve(Buffer.concat(kept))
        child.stdout?.destroy()
      })
      child.on('close', (code) => (code === 0 ? resolve(Buffer.concat(kept)) : reject(new Error(`git ${args[0]} failed (${code}).`))))
    })
  }

  private get specPath(): string {
    return join(this.gitDir, 'info', 'rulz-add-pathspec')
  }

  private ensure(): Promise<void> {
    this.ready ??= (async () => {
      await clearStaleLocks(this.gitDir)
      const exists = await fs.stat(join(this.gitDir, 'HEAD')).then(() => true, () => false)
      if (!exists) {
        await fs.mkdir(dirname(this.gitDir), { recursive: true })
        const program = await this.program()
        await new Promise<void>((resolve, reject) =>
          execFile(program, ['init', '--quiet', '--bare', this.gitDir], { windowsHide: true }, (err) => (err ? reject(err) : resolve()))
        )
        await this.git(['config', 'core.bare', 'false'])
        await this.git(['config', 'gc.auto', '0'])
      }
    })().catch((e) => {
      this.ready = null
      throw e
    })
    return this.ready
  }

  /**
   * Walks the project and writes our own exclude list (with the very large files it found), the
   * attributes that keep files byte for byte, and the pathspecs `git add` uses (the whole project
   * apart from folders with a repository of their own, which it returns with the very large files).
   */
  private async writeExcludes(): Promise<{ big: string[]; nested: string[] }> {
    const { big, nested } = await scanProject(this.workTree)
    const lines = ['# Managed by RulZ Coding Agent', ...SNAPSHOT_EXCLUDES, ...big.map((p) => `/${p.replace(/([*?[\]!#])/g, '\\$1')}`)]
    await fs.mkdir(join(this.gitDir, 'info'), { recursive: true })
    await fs.writeFile(join(this.gitDir, 'info', 'exclude'), lines.join('\n') + '\n', 'utf8')
    await fs.writeFile(join(this.gitDir, 'info', 'attributes'), PLAIN_ATTRIBUTES, 'utf8')
    // `git add` fails when a pathspec names a folder that is ignored, even one to leave out. It doesn't go into
    // those by itself, so they aren't named. (check-ignore also "fails" when nothing is ignored.)
    const ignored = nested.length
      ? new Set(splitZ(await this.git(['check-ignore', '--no-index', '-z', '--stdin'], { input: nested.join('\0') + '\0' }).catch(() => '')))
      : new Set<string>()
    const spec = ['.', ...nested.filter((p) => !ignored.has(p)).map((p) => `:(exclude,literal)${p}`)]
    await fs.writeFile(this.specPath, spec.join('\n') + '\n', 'utf8')
    return { big, nested }
  }

  /** Takes files out of the next commit, whatever is on the disk. */
  private async forget(paths: string[]): Promise<void> {
    if (paths.length) await this.git(['update-index', '-z', '--force-remove', '--stdin'], { input: paths.join('\0') + '\0' })
  }

  /**
   * After a `git add` that failed for some files: when all it couldn't take are files that can't be read now, those are
   * left out of the commit (an older version of one must not pass for its content) and returned. Null: something else is wrong.
   */
  private async leaveUnreadable(nested: string[]): Promise<string[] | null> {
    const left = [...new Set(splitZ(await this.git(['ls-files', '--others', '--modified', '--exclude-standard', '-z'])))].filter(
      (p) => !nested.some((dir) => p === `${dir}/` || p.startsWith(`${dir}/`))
    )
    if (!left.length) return null
    const locked = await inBatches(left, (p) => isUnreadable(join(this.workTree, p)))
    if (locked.includes(false)) return null
    await this.forget(left)
    return left
  }

  /** `unread`: the files of `leftOut` that are left out because they couldn't be read. */
  private async commitAll(message: string): Promise<{ commit: string; coverage: Coverage; unread: string[] }> {
    const { big, nested } = await this.writeExcludes()
    const leftOut = [...big]
    const unread: string[] = []
    // Everything git takes by itself: changed and deleted files, and new ones neither the
    // project's .gitignore nor our list leaves out. (Folders with a repository of their own are
    // left out here: git refuses one without commits and stores one with commits as a bare link.)
    const add = ['add', '--all', `--pathspec-from-file=${this.specPath}`]
    await this.git([...add.slice(0, 2), '--ignore-errors', ...add.slice(2)]).catch(async () => {
      const locked = await this.leaveUnreadable(nested)
      if (locked) unread.push(...locked)
      else await this.git(add)
    })
    // Then the rest, file by file: new files only the project's .gitignore leaves out, and the
    // files of those folders (their own .git is never touched).
    const inNested = (await Promise.all(nested.map((rel) => filesUnder(this.workTree, rel, { leftOut })))).flatMap((f) => f ?? [])
    const tracked = nested.length ? splitZ(await this.git(['ls-files', '-z', '--', ...nested.map((rel) => `:(literal)${rel}`)])) : []
    // What was one file (or a bare link to a repository) and is such a folder now: git can't hold both.
    const nestedSet = new Set(nested)
    const replaced = tracked.filter((p) => nestedSet.has(p))
    await this.forget(replaced)
    const paths = [...new Set([...(await this.ignoredKept(leftOut)), ...inNested, ...tracked.filter((p) => !nestedSet.has(p))])]
    const take = (files: string[]): Promise<unknown> => this.git(['update-index', '--add', '--remove', '-z', '--stdin'], { input: files.join('\0') + '\0' })
    if (paths.length) {
      await take(paths).catch(async (e) => {
        // One file that can't be read fails them all: go on without those that can't.
        const locked = await inBatches(paths, (p) => isUnreadable(join(this.workTree, p)))
        if (!locked.includes(true)) throw e
        const out = paths.filter((_p, i) => locked[i])
        await this.forget(out)
        unread.push(...out)
        const rest = paths.filter((_p, i) => !locked[i])
        if (rest.length) await take(rest)
      })
    }
    leftOut.push(...unread)
    await this.git(['commit', '--quiet', '--allow-empty', '--no-verify', '-m', message])
    return { commit: String(await this.git(['rev-parse', 'HEAD'])).trim(), coverage: { leftOut, kept: nested }, unread }
  }

  /**
   * New files the project's own .gitignore leaves out but restore points keep, because that list
   * often names files that matter (.env, a data folder). Only our own list counts for leaving
   * things out, except that a whole ignored folder that is big (build output such as bin/ or
   * Library/) stays out, as before. What stays out is added to `leftOut`.
   */
  private async ignoredKept(leftOut: string[] = []): Promise<string[]> {
    const ignored = splitZ(await this.git(['ls-files', '--others', '--ignored', '--exclude-standard', '--directory', '-z']))
    const big = await this.bigFiles()
    const out: string[] = []
    // Git also names a folder in which only some patterns ignore everything (*.png), next to its files.
    const listedInside = new Set(ignored.map((e) => e.replace(/[^/]*\/?$/, '')))
    for (const entry of ignored) {
      const parts = entry.replace(/\/$/, '').split('/')
      // Left out by our own list (git doesn't say which list ignored it).
      if (parts.slice(0, entry.endsWith('/') ? undefined : -1).some((p) => EXCLUDED_DIRS.has(p.toLowerCase()))) {
        leftOut.push(entry)
        continue
      }
      if (!entry.endsWith('/')) {
        if (!big.has(entry) && !EXCLUDED_FILES.some((re) => re.test(parts[parts.length - 1]))) out.push(entry)
        else leftOut.push(entry)
        continue
      }
      const inside: string[] = []
      const files = await filesUnder(this.workTree, entry.slice(0, -1), { maxFiles: KEPT_DIR_MAX_FILES, maxBytes: KEPT_DIR_MAX_BYTES, leftOut: inside })
      if (files) for (const f of files) out.push(f)
      if (files) for (const f of inside) leftOut.push(f)
      else if (!listedInside.has(entry)) leftOut.push(entry)
    }
    return out
  }

  /** The very large files the last walk found (written into the exclude list). */
  private async bigFiles(): Promise<Set<string>> {
    const text = await fs.readFile(join(this.gitDir, 'info', 'exclude'), 'utf8').catch(() => '')
    return new Set(
      text
        .split('\n')
        .filter((l) => l.startsWith('/'))
        .map((l) => l.slice(1).replace(/\\([*?[\]!#])/g, '$1'))
    )
  }

  async begin(_taskId: string, label: string): Promise<Snapshot> {
    await this.ensure()
    const at = Date.now()
    const { commit, coverage } = await this.commitAll(`Before: ${label}`)
    coverage.at = at
    coverage.ids = (await inBatches(coverage.leftOut, (rel) => diskId(join(this.workTree, rel)))).filter((id) => id !== null)
    // Without this file (it couldn't be written, or an older version made the restore point), Undo is only more careful.
    await fs
      .mkdir(dirname(this.coveragePath(commit)), { recursive: true })
      .then(() => fs.writeFile(this.coveragePath(commit), JSON.stringify(coverage), 'utf8'))
      .catch(() => undefined)
    return { kind: 'git', commit }
  }

  private coveragePath(commit: string): string {
    return join(this.gitDir, 'rulz-left-out', `${commit}.json`)
  }

  /** What a restore point left out, or null when that isn't known. */
  private async coverageOf(commit: string): Promise<Coverage | null> {
    try {
      const c = JSON.parse(await fs.readFile(this.coveragePath(commit), 'utf8')) as Coverage
      return Array.isArray(c.leftOut) && Array.isArray(c.kept) ? c : null
    } catch {
      return null
    }
  }

  async beforeChange(): Promise<void> {}

  async changedSince(snapshot: Snapshot, opts: { rescan?: boolean } = {}): Promise<ChangedFile[]> {
    if (snapshot.kind !== 'git') return []
    await this.ensure()
    // The exclude list was written when the restore point was made; refreshing it walks the project.
    if (opts.rescan ?? true) await this.writeExcludes()
    // Three looks that don't depend on each other, at the same time: this runs after every command, and starting git is
    // slow on Windows. All are waited for, also when one fails, so none still runs when the next restore point begins.
    const [diffRead, othersRead, keptRead] = await Promise.allSettled([
      this.git(['diff', '--name-status', '--no-renames', '-z', snapshot.commit]),
      this.git(['ls-files', '--others', '--exclude-standard', '-z']),
      this.ignoredKept()
    ])
    const out: ChangedFile[] = []
    const diff = String(settled(diffRead)).split('\0')
    for (let i = 0; i + 1 < diff.length; i += 2) {
      const status = diff[i]
      const path = diff[i + 1]
      if (!path) continue
      out.push({ path, change: status.startsWith('D') ? 'deleted' : status.startsWith('A') ? 'created' : 'changed' })
    }
    const created = splitZ(settled(othersRead))
    for (const path of created) {
      // A new folder with a repository of its own is listed as just the folder: list its files.
      if (path.endsWith('/')) for (const p of (await filesUnder(this.workTree, path.slice(0, -1))) ?? []) out.push({ path: p, change: 'created' })
      else out.push({ path, change: 'created' })
    }
    for (const path of settled(keptRead)) out.push({ path, change: 'created' })
    // What the restore point left out was there before, so it isn't new (it may have shrunk, or no longer be ignored).
    const coverage = await this.coverageOf(snapshot.commit)
    const wasLeftOut = coverage ? leftOutTest(coverage) : () => false
    return out.filter((f) => f.change !== 'created' || !wasLeftOut(f.path)).sort((a, b) => a.path.localeCompare(b.path))
  }

  async fileBefore(snapshot: Snapshot, rel: string, maxBytes?: number): Promise<Buffer | null> {
    if (snapshot.kind !== 'git') return null
    await this.ensure()
    try {
      if (maxBytes !== undefined) return await this.gitHead(['show', `${snapshot.commit}:${rel}`], maxBytes)
      return (await this.git(['show', `${snapshot.commit}:${rel}`], { buffer: true })) as Buffer
    } catch {
      return null
    }
  }

  async restore(snapshot: Snapshot, label: string): Promise<void> {
    if (snapshot.kind !== 'git') throw new Error('This restore point was not made with git.')
    await this.ensure()
    // Keep the current state too, so an undo can itself be recovered by hand.
    const { commit: current, unread } = await this.commitAll(`Before undo: ${label}`)
    await this.git(['update-ref', `refs/rulz/undone/${Date.now()}`, current])
    // The reset deletes every file git follows now that the restore point doesn't have. That is right for what
    // the task created, but not for what was there before and was left out: git forgets those first, so the
    // reset leaves them as they are.
    const keep = await this.notKnownAsNew(snapshot.commit, current)
    await this.forget(keep)
    await this.git(['reset', '--quiet', '--hard', snapshot.commit])
    if (!unread.length) return
    // The reset put back (or failed on) the locked files the restore point has. A new one was left alone: say so.
    const coverage = await this.coverageOf(snapshot.commit)
    const wasLeftOut = coverage ? leftOutTest(coverage) : () => false
    const had = new Set(splitZ(await this.git(['ls-tree', '-r', '--name-only', '-z', snapshot.commit])))
    const still = unread.filter((p) => !had.has(p) && !wasLeftOut(p))
    if (!still.length) return
    const names = still.slice(0, 5).join(', ') + (still.length > 5 ? ` and ${still.length - 5} more` : '')
    throw new Error(`The other files were put back, but these new files are still there, because another program has them open: ${names}. Close that program and undo again.`)
  }

  /** Files in `current` but not in the restore point which the task can't be said to have created. */
  private async notKnownAsNew(commit: string, current: string): Promise<string[]> {
    // ":100644 100644 <old id> <new id> A", then the path.
    const raw = splitZ(await this.git(['diff-tree', '-r', '-z', '--raw', '--no-abbrev', '--no-renames', '--diff-filter=A', commit, current]))
    const added: { path: string; id: string }[] = []
    for (let i = 0; i + 1 < raw.length; i += 2) added.push({ path: raw[i + 1], id: raw[i].split(' ')[3] })
    if (!added.length) return []
    const coverage = await this.coverageOf(commit)
    const links: string[] = []
    // "<mode> <type> <id>\t<path>"
    for (const line of splitZ(await this.git(['ls-tree', '-r', '-z', commit]))) {
      // A repository of its own that git stored as a bare link: its files were never looked at.
      if (line.startsWith('160000 ')) links.push(line.slice(line.indexOf('\t') + 1))
    }
    const wasLeftOut = leftOutTest({ leftOut: [...(coverage?.leftOut ?? []), ...links], kept: coverage?.kept ?? [] })
    const madeAt = coverage?.at ?? parseInt(String(await this.git(['rev-list', '-1', '--timestamp', commit])), 10) * 1000
    const keep: string[] = []
    const unsure: { path: string; id: string }[] = []
    const wasMoved = this.movedTest(new Set(coverage?.ids ?? []))
    const moved = await inBatches(added, (f) => wasMoved(f.path))
    added.forEach((f, i) => void (wasLeftOut(f.path) || moved[i] ? keep.push(f.path) : unsure.push(f)))
    // A file older than the restore point which that doesn't have: something left out that the task took out
    // of its folder, or a file from elsewhere. One written since then is the task's own, unless nothing says
    // what was left out: a left-out file may then have been changed where it was.
    const stats = await inBatches(unsure, (f) => fs.lstat(join(this.workTree, f.path)).catch(() => null))
    const older = new Map<string, string[]>()
    unsure.forEach((f, i) => {
      const st = stats[i]
      // A birth time of 0 means the disk doesn't keep one.
      if (!st || st.birthtimeMs <= 0 || st.birthtimeMs >= madeAt || (coverage && st.mtimeMs >= madeAt)) return
      const same = older.get(f.id)
      if (same) same.push(f.path)
      else older.set(f.id, [f.path])
    })
    if (!older.size) return keep
    // Or it is one the restore point does have, moved: it comes back under its old name, where it is missing
    // now. (The same content still in its place, such as an empty file, says nothing about this one.)
    const back = new Map<string, number>()
    const gone = splitZ(await this.git(['diff-tree', '-r', '-z', '--raw', '--no-abbrev', '--no-renames', '--diff-filter=DMT', commit, current]))
    for (let i = 0; i + 1 < gone.length; i += 2) {
      const id = gone[i].split(' ')[2]
      back.set(id, (back.get(id) ?? 0) + 1)
    }
    for (const [id, paths] of older) if (paths.length > (back.get(id) ?? 0)) for (const p of paths) keep.push(p)
    return keep
  }

  /** Whether a file, or a folder it is in, is one of these (see diskId). */
  private movedTest(ids: Set<string>): (rel: string) => Promise<boolean> {
    const known = new Map<string, Promise<boolean>>()
    const test = (rel: string): Promise<boolean> => {
      if (!rel || !ids.size) return Promise.resolve(false)
      let found = known.get(rel)
      if (!found) {
        found = diskId(join(this.workTree, rel)).then((id) => (id !== null && ids.has(id)) || test(rel.slice(0, Math.max(0, rel.lastIndexOf('/')))))
        known.set(rel, found)
      }
      return found
    }
    return test
  }
}

/**
 * Walks the project (not the excluded folders): files too big for restore points, and folders
 * other than the project itself that hold a git repository of their own (a .git folder, or a .git
 * file as in submodules and worktrees).
 */
async function scanProject(root: string): Promise<{ big: string[]; nested: string[] }> {
  const big: string[] = []
  const nested: string[] = []
  let level = [root]
  let scanned = 0
  while (level.length && scanned < 50_000) {
    const next: string[] = []
    for (const dir of level) {
      let entries: Dirent[]
      try {
        entries = await fs.readdir(dir, { withFileTypes: true })
      } catch {
        continue
      }
      const filesHere: string[] = []
      for (const e of entries) {
        scanned++
        const abs = join(dir, e.name)
        if (e.name.toLowerCase() === '.git') {
          if (dir !== root) nested.push(toRel(root, dir))
        } else if (e.isDirectory()) {
          if (!EXCLUDED_DIRS.has(e.name.toLowerCase()) && !e.isSymbolicLink()) next.push(abs)
        } else if (e.isFile()) filesHere.push(abs)
      }
      const sizes = await sizesOf(filesHere)
      filesHere.forEach((abs, i) => {
        if (sizes[i] > BIG_FILE_BYTES) big.push(toRel(root, abs))
      })
    }
    level = next
  }
  return { big, nested }
}

const STAT_BATCH = 256

/** File sizes (0 for one that can't be read), looked at a batch at a time: a folder can hold tens of thousands. */
async function sizesOf(paths: string[]): Promise<number[]> {
  const out: number[] = []
  for (let i = 0; i < paths.length; i += STAT_BATCH) {
    out.push(...(await Promise.all(paths.slice(i, i + STAT_BATCH).map((abs) => fs.stat(abs).then((s) => s.size, () => 0)))))
  }
  return out
}

/** Excluded file names (`*.log`, `Thumbs.db`, …) as tests. */
const EXCLUDED_FILES = SNAPSHOT_EXCLUDES.filter((p) => !p.endsWith('/')).map(
  (p) => new RegExp(`^${p.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*')}$`, 'i')
)

/** A folder the project's .gitignore leaves out as a whole is kept in restore points only up to this size. */
const KEPT_DIR_MAX_FILES = 1000
const KEPT_DIR_MAX_BYTES = 100 * 1024 * 1024

/**
 * Every file under a project folder (relative to the project), leaving out .git, the excluded
 * folders and files, and very large files (all but .git added to `leftOut`). Null when the folder is
 * over the given limits.
 */
async function filesUnder(root: string, rel: string, limits: { maxFiles?: number; maxBytes?: number; leftOut?: string[] } = {}): Promise<string[] | null> {
  const out: string[] = []
  let bytes = 0
  const skip = (abs: string): void => void limits.leftOut?.push(toRel(root, abs))
  const over = (): boolean => out.length > (limits.maxFiles ?? Infinity) || bytes > (limits.maxBytes ?? Infinity)
  const walk = async (dir: string): Promise<void> => {
    let entries: Dirent[]
    try {
      entries = await fs.readdir(dir, { withFileTypes: true })
    } catch {
      skip(dir)
      return
    }
    const files: string[] = []
    const dirs: string[] = []
    for (const e of entries) {
      const abs = join(dir, e.name)
      if (e.isDirectory()) {
        if (!EXCLUDED_DIRS.has(e.name.toLowerCase()) && !e.isSymbolicLink()) dirs.push(abs)
        else if (e.name.toLowerCase() !== '.git') skip(abs)
      } else if (e.isFile() && !EXCLUDED_FILES.some((re) => re.test(e.name))) files.push(abs)
      else if (e.name.toLowerCase() !== '.git') skip(abs)
    }
    // A batch at a time: a folder of tens of thousands of files is over the limits after the first few batches.
    for (let i = 0; i < files.length; i += STAT_BATCH) {
      if (over()) return
      const part = files.slice(i, i + STAT_BATCH)
      const sizes = await sizesOf(part)
      part.forEach((abs, k) => {
        if (sizes[k] > BIG_FILE_BYTES) return skip(abs)
        out.push(toRel(root, abs))
        bytes += sizes[k]
      })
    }
    for (const d of dirs) {
      if (over()) return
      await walk(d)
    }
  }
  await walk(join(root, rel))
  return over() ? null : out
}

/** The first `maxBytes` bytes of a file (all of it when it is smaller). */
async function readHead(path: string, maxBytes: number): Promise<Buffer> {
  const file = await fs.open(path, 'r')
  try {
    const st = await file.stat()
    // Windows opens a folder and says its size is 0: it must not pass for an empty file.
    if (!st.isFile()) throw new Error(`"${path}" is not a file.`)
    const buf = Buffer.alloc(Math.min(maxBytes, st.size))
    let at = 0
    // One read may give less than was asked for.
    while (at < buf.length) {
      const { bytesRead } = await file.read(buf, at, buf.length - at, at)
      if (!bytesRead) break
      at += bytesRead
    }
    return buf.subarray(0, at)
  } finally {
    await file.close()
  }
}

/** Whether a file or folder still holds exactly what its copy does. */
async function sameContent(a: string, b: string): Promise<boolean> {
  try {
    const [sa, sb] = await Promise.all([fs.stat(a), fs.stat(b)])
    if (sa.isDirectory() !== sb.isDirectory()) return false
    if (!sa.isDirectory()) return sa.size === sb.size && (await fs.readFile(a)).equals(await fs.readFile(b))
    const [na, nb] = await Promise.all([fs.readdir(a), fs.readdir(b)])
    if (na.length !== nb.length) return false
    const names = new Set(nb)
    for (const n of na) if (!names.has(n) || !(await sameContent(join(a, n), join(b, n)))) return false
    return true
  } catch {
    // It can't be read (too big, locked): shown as changed, as nothing says it isn't.
    return false
  }
}

interface CopyManifest {
  /** Relative path → whether it existed before the task. */
  files: Record<string, 'existed' | 'absent'>
}

/** Fallback without git: copies each file aside the first time the agent changes it in a task. */
export class CopySnapshots implements Snapshotter {
  readonly kind = 'copy' as const

  constructor(
    private readonly backupRoot: string,
    private readonly workTree: string,
    private readonly trash: (abs: string) => Promise<void>
  ) {}

  private manifestPath = (dir: string): string => join(dir, 'manifest.json')

  /** The list of copied files; an error when it is missing or damaged, so that never passes for "nothing was copied". */
  private async readManifest(dir: string): Promise<CopyManifest> {
    const m = JSON.parse(await fs.readFile(this.manifestPath(dir), 'utf8')) as CopyManifest | null
    if (!m?.files || typeof m.files !== 'object' || Array.isArray(m.files)) throw new Error('The list has no files in it.')
    // Without a prototype: a file can be named "constructor".
    return { files: Object.assign(Object.create(null) as CopyManifest['files'], m.files) }
  }

  /** The same for showing changes only: empty when it can't be read. */
  private manifest(dir: string): Promise<CopyManifest> {
    return this.readManifest(dir).catch(() => ({ files: Object.create(null) as CopyManifest['files'] }))
  }

  async begin(taskId: string): Promise<Snapshot> {
    const dir = join(this.backupRoot, taskId)
    await fs.mkdir(join(dir, 'files'), { recursive: true })
    await writeJsonAtomic(this.manifestPath(dir), { files: {} }, { compact: true })
    return { kind: 'copy', dir }
  }

  async beforeChange(snapshot: Snapshot, rel: string): Promise<void> {
    if (snapshot.kind !== 'copy' || !rel) return
    const m = await this.readManifest(snapshot.dir).catch(() => {
      throw new Error(
        `"${rel}" was not changed: this task's backup is missing or damaged, so the change could not be undone. Trying again won't help. Tell the owner, who can send a new message to start a task with a new backup.`
      )
    })
    if (m.files[rel]) return
    const src = join(this.workTree, rel)
    const exists = await fs.stat(src).then(() => true, () => false)
    // force: false keeps what is already there: a folder copied after one of its files was changed must not
    // overwrite that file's older (first) copy in the backup.
    if (exists) await fs.cp(src, join(snapshot.dir, 'files', rel), { recursive: true, force: false, errorOnExist: false })
    m.files[rel] = exists ? 'existed' : 'absent'
    await writeJsonAtomic(this.manifestPath(snapshot.dir), m, { compact: true })
  }

  async changedSince(snapshot: Snapshot): Promise<ChangedFile[] | null> {
    if (snapshot.kind !== 'copy') return null
    const m = await this.manifest(snapshot.dir)
    const out: ChangedFile[] = []
    for (const [path, before] of Object.entries(m.files)) {
      const now = await fs.stat(join(this.workTree, path)).then(() => true, () => false)
      if (before === 'absent' && now) out.push({ path, change: 'created' })
      // Copied aside for a change that then failed (an edit whose text wasn't in the file).
      else if (before === 'existed' && now && (await sameContent(join(this.workTree, path), join(snapshot.dir, 'files', path)))) continue
      else if (before === 'existed') out.push({ path, change: now ? 'changed' : 'deleted' })
    }
    return out.sort((a, b) => a.path.localeCompare(b.path))
  }

  async fileBefore(snapshot: Snapshot, rel: string, maxBytes?: number): Promise<Buffer | null | undefined> {
    if (snapshot.kind !== 'copy') return undefined
    const m = await this.manifest(snapshot.dir)
    if (!m.files[rel]) return undefined
    if (m.files[rel] === 'absent') return null
    const copy = join(snapshot.dir, 'files', rel)
    return (maxBytes === undefined ? fs.readFile(copy) : readHead(copy, maxBytes)).catch(() => undefined)
  }

  async restore(snapshot: Snapshot, label = ''): Promise<void> {
    if (snapshot.kind !== 'copy') throw new Error('This restore point was not made by copying files.')
    const damaged = (): never => {
      throw new Error(`The backup of the task${label ? ` "${label}"` : ''} is missing or damaged, so the files that task changed were not put back.`)
    }
    const m = await this.readManifest(snapshot.dir).catch(damaged)
    // Every copy must be there before the first file is moved away. (A copied link counts also when what it points to is gone.)
    const copied = Object.keys(m.files).filter((rel) => m.files[rel] === 'existed')
    await inBatches(copied, (rel) => fs.lstat(join(snapshot.dir, 'files', rel))).catch(damaged)
    // Newest entry first, so the oldest copy of a path goes back last and wins (a folder copied after
    // one of its files was changed holds the changed file; that file's own, older copy must replace it).
    for (const [rel, before] of Object.entries(m.files).reverse()) {
      const target = join(this.workTree, rel)
      const exists = await fs.stat(target).then(() => true, () => false)
      if (before === 'absent') {
        if (exists) await this.trash(target)
      } else {
        if (exists) await this.trash(target)
        await fs.mkdir(dirname(target), { recursive: true })
        await fs.cp(join(snapshot.dir, 'files', rel), target, { recursive: true })
      }
    }
  }
}
