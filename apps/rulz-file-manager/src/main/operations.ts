// Copy, move and recycle. The numbered "Rules for the user's files" in docs/design.md are the specification; the comments
// name the rule that a step follows. No electron import: the Recycle Bin comes in as a function.
import { randomUUID } from 'node:crypto'
import type { FileHandle } from 'node:fs/promises'
import { win32 } from 'node:path'
import type { ConflictChoice, OperationProgress, OperationResult, PasteConflict, Problem } from '@shared/types'
import { Cancelled, reasonFor, Refused } from './errors'
import { errorCode, lookUp, type FileSystem, type Stats } from './fileSystem'
import { copyNames, keepBothNames, newFolderNames, type NameSeries } from './names'
import { baseName, childOf, fullPath, isAtOrInsideAny, isInRecycleBin, isRoot, isShellSafe, nameProblem, sameText } from './paths'
import type { ReadRecycleLimit } from './recycleLimits'
import { isInsideFolder, isSameThing, sameFolderAs } from './sameFile'

export interface EngineDeps {
  fs: FileSystem
  /** shell.trashItem */
  trashItem: (path: string) => Promise<void>
  recycleLimit: ReadRecycleLimit
  /** Lets go of the app's own watchers in a folder that is about to be renamed or recycled; the answer takes them up again. */
  releaseFolder?: (path: string) => () => void
  /** Files from this size on are copied in pieces. */
  largeFile?: number
  pieceSize?: number
  wait?: (ms: number) => Promise<void>
}

export interface Reporter {
  signal: AbortSignal
  progress(change: Partial<Omit<OperationProgress, 'id' | 'kind' | 'target'>>): void
}

export interface TransferPlan {
  mode: 'copy' | 'move'
  sources: string[]
  target: string
  /** The names the user was asked about, and the answer. */
  conflicts: string[]
  choice: ConflictChoice
}

const LARGE_FILE = 64 * 1024 * 1024
const PIECE = 4 * 1024 * 1024
const MAX_NAMES = 10_000

const isFile = (st: Stats): boolean => st.isFile() && !st.isSymbolicLink()
const isFolder = (st: Stats): boolean => st.isDirectory() && !st.isSymbolicLink()
/** The same file, with size and modified time as they were: nobody wrote to it or put another in its place. */
const unchanged = (now: Stats, before: Stats): boolean => isFile(now) && now.ino === before.ino && now.size === before.size && now.mtimeNs === before.mtimeNs

/** The error codes that a program causes which has the file open for a moment (a virus scanner, a search). */
const PASSING = ['EBUSY', 'EPERM', 'EACCES']

export class Engine {
  private readonly fs: FileSystem
  private readonly wait: (ms: number) => Promise<void>

  constructor(private readonly deps: EngineDeps) {
    this.fs = deps.fs
    this.wait = deps.wait ?? ((ms) => new Promise((r) => setTimeout(r, ms)))
  }

  /** Rule 2: the target is looked up right before every rename; answers false when the name is taken. */
  async moveIfFree(from: string, to: string): Promise<boolean> {
    for (let tries = 0; ; tries++) {
      if (await lookUp(this.fs, to)) return false
      try {
        await this.fs.rename(from, to)
        return true
      } catch (e) {
        if (tries >= 3 || !PASSING.includes(errorCode(e))) throw e
        await this.wait(100)
      }
    }
  }

  private async released<T>(path: string, work: () => Promise<T>): Promise<T> {
    const restore = this.deps.releaseFolder?.(path)
    try {
      return await work()
    } finally {
      restore?.()
    }
  }

  async newFolder(parent: string): Promise<string> {
    for (let n = 0; n < MAX_NAMES; n++) {
      const path = childOf(parent, newFolderNames(n))
      try {
        await this.fs.mkdir(path)
        return path
      } catch (e) {
        if (errorCode(e) !== 'EEXIST') throw e
      }
    }
    throw new Refused('No free name was found for the new folder.')
  }

  async rename(path: string, newName: string): Promise<string> {
    assertMovable(path)
    const problem = nameProblem(newName)
    if (problem) throw new Refused(problem)
    const source = await this.fs.lstat(path)
    const folder = win32.dirname(path)
    const to = childOf(folder, newName)
    if (to === path) return path
    const taken = (): Refused => new Refused(`"${newName}" already exists in this folder.`)
    return this.released(path, async () => {
      const there = await lookUp(this.fs, to)
      if (there) {
        // Rule 2: only the capitals change, and what is there is the thing itself (not a second name of the same file)
        if (!sameText(baseName(path), newName) || !(await isSameThing(this.fs, path, source, to, there))) throw taken()
        const names = (await this.fs.readdir(folder)).filter((d) => sameText(d.name, newName))
        if (names.length !== 1) throw taken()
        await this.fs.rename(path, to)
        return to
      }
      if (!(await this.moveIfFree(path, to))) throw taken()
      return to
    })
  }

  /** The names in `target` that the sources would clash with, and the names that several of the sources have. */
  async conflicts(sources: readonly string[], target: string): Promise<PasteConflict[]> {
    const found = new Map<string, PasteConflict>()
    /** The names that are free in `target`, with whether the first source of that name is a folder. */
    const free = new Map<string, boolean>()
    const isTarget = sameFolderAs(this.fs, target)
    for (const source of distinct(sources)) {
      const name = baseName(source)
      if (name === '' || isRoot(source)) continue
      try {
        const from = await lookUp(this.fs, source)
        if (!from) continue
        const there = await lookUp(this.fs, childOf(target, name))
        const key = name.toLowerCase()
        if (!there) {
          const first = free.get(key)
          free.set(key, first || isFolder(from))
          if (first !== undefined) found.set(key, { name, isFolder: first || isFolder(from), severalSources: true })
          continue
        }
        if (await isTarget(win32.dirname(source))) continue
        found.set(key, { name, isFolder: isFolder(from) || isFolder(there) || (found.get(key)?.isFolder ?? false) })
      } catch {
        /* the paste itself reports it */
      }
    }
    return [...found.values()]
  }

  transfer(plan: TransferPlan, report: Reporter): Promise<OperationResult> {
    return new Transfer(this.deps, plan, report, this).run()
  }

  async recycle(paths: readonly string[], report: Reporter): Promise<OperationResult> {
    const problems: Problem[] = []
    const gone = new Set<string>()
    const all = distinct(paths)
    report.progress({ totalFiles: all.length, totalBytes: null })
    for (const [i, path] of all.entries()) {
      if (report.signal.aborted) return { created: [], problems, cancelled: true }
      report.progress({ current: baseName(path), doneFiles: i })
      if (isAtOrInsideAny(path, gone)) continue // went along with its folder
      try {
        const note = await this.recycleOne(path, report.signal)
        gone.add(path.toLowerCase())
        if (note) problems.push({ path, reason: note })
      } catch (e) {
        if (e instanceof Cancelled) return { created: [], problems, cancelled: true }
        problems.push({ path, reason: reasonFor(e) }) // rule 9
      }
    }
    report.progress({ doneFiles: all.length })
    return { created: [], problems, cancelled: false }
  }

  /** Rule 1, everything that is checked before Windows is asked. Throws with the reason. */
  async assertRecyclable(path: string, signal: AbortSignal): Promise<Stats> {
    assertMovable(path)
    if (!isShellSafe(path)) {
      throw new Refused('Windows cannot recycle something whose name or folder ends with a dot or a space, or has a name that Windows keeps for itself.')
    }
    if (isInRecycleBin(path)) throw new Refused('This is in the Recycle Bin already. Deleting it there would remove it for good, so nothing was deleted.')
    const st = await this.fs.lstat(path)
    if (st.isSymbolicLink()) throw new Refused('This is a link. Links cannot be deleted in this version.') // rule 6
    if (!st.isFile() && !st.isDirectory()) throw new Refused('This is not an ordinary file or folder.')
    if (st.isDirectory() && (await this.fs.stat(win32.dirname(path))).dev !== st.dev) {
      throw new Refused('Another drive is mounted here, so it was not deleted.')
    }
    const limit = await this.deps.recycleLimit(path)
    if (!limit.ok) throw new Refused(limit.reason)
    const size = st.isFile() ? Number(st.size) : await this.folderSize(path, st, signal)
    if (size === null) {
      throw new Refused('The size of this folder could not be counted completely, so it is not certain that it fits in the Recycle Bin. Nothing was deleted.')
    }
    if (size >= limit.bytes) throw new Refused("This is larger than the drive's Recycle Bin. Windows would delete it for good, so nothing was deleted.")
    return st
  }

  /**
   * Moves one thing to the Recycle Bin and looks whether it is gone. Answers null, or a note when Windows reported an error
   * although it is gone. Throws while it is still there.
   */
  async recycleOne(path: string, signal: AbortSignal): Promise<string | null> {
    const st = await this.assertRecyclable(path, signal)
    if (signal.aborted) throw new Cancelled()
    return this.released(path, async () => {
      // Rule 10: still the thing that was measured
      const now = await this.fs.lstat(path)
      if (now.ino !== st.ino || (st.isFile() ? !unchanged(now, st) : !isFolder(now))) {
        throw new Refused('It changed while it was being checked, so nothing was deleted. Try again.')
      }
      let failed = false
      try {
        await this.deps.trashItem(path)
      } catch {
        failed = true
      }
      if (await lookUp(this.fs, path)) {
        throw new Refused('Windows could not move this to the Recycle Bin. It may be in use, or the drive has no Recycle Bin. It is still here.')
      }
      return failed ? 'Windows reported an error, but it is gone from here. Look for it in the Recycle Bin.' : null
    })
  }

  /** Bytes of everything in a folder, or null when a part could not be counted. Links are not followed (rule 6). */
  private async folderSize(folder: string, st: Stats, signal: AbortSignal): Promise<number | null> {
    let bytes = 0
    const open = [folder]
    try {
      for (let at = open.pop(); at !== undefined; at = open.pop()) {
        for (const entry of await this.fs.readdir(at)) {
          if (signal.aborted) throw new Cancelled()
          const child = childOf(at, entry.name)
          const s = await this.fs.lstat(child)
          if (s.isSymbolicLink()) continue
          if (s.dev !== st.dev) return null // another drive, mounted in here
          if (s.isDirectory()) open.push(child)
          else bytes += Number(s.size)
        }
      }
    } catch (e) {
      if (e instanceof Cancelled) throw e
      return null
    }
    return bytes
  }
}

/** Rule 11 for things that are copied, moved, renamed or recycled. */
function assertMovable(path: string): void {
  if (fullPath(path) !== path) throw new Refused('This is not a full path.')
  if (isRoot(path)) throw new Refused('A whole drive or network share cannot be renamed, moved, copied or deleted.')
}

function distinct(paths: readonly string[]): string[] {
  const seen = new Set<string>()
  return paths.filter((p) => !seen.has(p.toLowerCase()) && !!seen.add(p.toLowerCase()))
}

function clash(name: string): Refused {
  return new Refused(`"${name}" already exists there, so this was left out. Nothing was replaced.`)
}

const temporaryIn = (folder: string): string => childOf(folder, `~rulz-${randomUUID()}.tmp`)

/** One paste. */
class Transfer {
  private readonly fs: FileSystem
  private readonly created: string[] = []
  /** The same paths in lower case. */
  private readonly madeHere = new Set<string>()
  private readonly problems: Problem[] = []
  private readonly asked: Set<string>
  private readonly done = { files: 0, bytes: 0 }
  private readonly total = { files: 0, bytes: 0 }
  private counted = false
  /** A folder that turns into the target (or stops being it) during the paste does no harm: names are checked for each source. */
  private readonly isTarget: (folder: string) => Promise<boolean>

  constructor(
    private readonly deps: EngineDeps,
    private readonly plan: TransferPlan,
    private readonly report: Reporter,
    private readonly engine: Engine
  ) {
    this.fs = deps.fs
    this.asked = new Set(plan.conflicts.map((n) => n.toLowerCase()))
    this.isTarget = sameFolderAs(deps.fs, plan.target)
  }

  private made(path: string): void {
    this.created.push(path)
    this.madeHere.add(path.toLowerCase())
  }

  private get moving(): boolean {
    return this.plan.mode === 'move'
  }

  private checkCancel(): void {
    if (this.report.signal.aborted) throw new Cancelled()
  }

  private problem(path: string, reason: string): void {
    this.problems.push({ path, reason })
  }

  async run(): Promise<OperationResult> {
    const { target } = this.plan
    if (fullPath(target) !== target) throw new Refused('This is not a full path.')
    if (!(await this.fs.stat(target)).isDirectory()) throw new Refused('The target is not a folder.')
    const sources = distinct(this.plan.sources)
    this.report.progress({ totalFiles: sources.length, totalBytes: null })
    const moved = new Set<string>()
    try {
      if (!this.moving) await this.count(sources)
      for (const [i, source] of sources.entries()) {
        this.checkCancel()
        if (isAtOrInsideAny(source, moved)) continue // went along with its folder
        this.report.progress({ current: baseName(source) })
        try {
          await this.one(source, sources.slice(i))
          if (this.moving && (await lookUp(this.fs, source)) === null) moved.add(source.toLowerCase())
        } catch (e) {
          if (e instanceof Cancelled) throw e
          this.problem(source, reasonFor(e)) // rule 9
        }
        if (!this.counted) this.report.progress({ doneFiles: ++this.done.files })
      }
    } catch (e) {
      if (!(e instanceof Cancelled)) throw e
      return { created: this.created, problems: this.problems, cancelled: true }
    }
    return { created: this.created, problems: this.problems, cancelled: false }
  }

  /** Files and bytes for the progress bar. What cannot be read is left out here and reported by the copy itself. */
  private async count(sources: readonly string[]): Promise<void> {
    this.counted = true
    const open: { path: string; dev?: bigint }[] = sources.map((path) => ({ path }))
    for (let at = open.pop(); at !== undefined; at = open.pop()) {
      this.checkCancel()
      try {
        const st = await this.fs.lstat(at.path)
        if (st.isSymbolicLink() || (at.dev !== undefined && st.dev !== at.dev)) continue
        if (st.isDirectory()) {
          for (const d of await this.fs.readdir(at.path)) open.push({ path: childOf(at.path, d.name), dev: st.dev })
        } else {
          this.total.files++
          this.total.bytes += Number(st.size)
        }
      } catch {
        /* the copy reports it */
      }
    }
    this.done.files = 0
    this.report.progress({ doneFiles: 0, totalFiles: this.total.files, doneBytes: 0, totalBytes: this.total.bytes })
  }

  private advance(bytes: number, files = 0): void {
    this.done.bytes += bytes
    this.done.files += files
    this.report.progress({ doneBytes: this.done.bytes, doneFiles: this.done.files })
  }

  /** `rest` are the sources from this one on: counted when the first one turns out to go to another drive. */
  private async one(source: string, rest: readonly string[]): Promise<void> {
    const { target, choice } = this.plan
    assertMovable(source)
    const st = await this.fs.lstat(source)
    if (st.isSymbolicLink() && !this.moving) throw new Refused('This is a link. Links are not copied in this version.') // rule 6
    if (!st.isSymbolicLink() && !st.isFile() && !st.isDirectory()) throw new Refused('This is not an ordinary file or folder.')
    const parent = win32.dirname(source)
    if (isFolder(st) && (await this.fs.stat(parent)).dev !== st.dev) throw new Refused('Another drive is mounted here, so it was left out.')

    const name = baseName(source)
    const here = await this.isTarget(parent)
    if (here && this.moving) throw new Refused('It is already in this folder.')
    if (isFolder(st) && (await isInsideFolder(this.fs, target, source))) {
      throw new Refused('A folder cannot be put into itself or into a folder inside it.') // rule 7
    }
    if (here) return this.put(source, st, copyNames(name, isFolder(st)), rest)

    const final = childOf(target, name)
    const there = await lookUp(this.fs, final)
    if (!there) return this.put(source, st, null, rest)

    // Rule 10: only a clash that the user was asked about. What this paste has just put there is never replaced; "Keep both" keeps it.
    if (!this.asked.has(name.toLowerCase()) || (choice !== 'keep-both' && this.madeHere.has(final.toLowerCase()))) throw clash(name)
    if (choice === 'skip') return
    if (choice === 'replace') {
      if (st.isSymbolicLink() || there.isSymbolicLink()) throw new Refused('A link cannot replace something or be replaced, so this was left out.')
      if (await isSameThing(this.fs, source, st, final, there)) throw new Refused('Both are the same file, so this was left out.')
      if (st.isFile() && there.isFile()) return this.replace(source, st, final, there, rest) // rule 3
      // Rule 4: a folder is on one side, so both are kept
    }
    return this.put(source, st, keepBothNames(name, isFolder(st)), rest)
  }

  /** Offers the names in order until `take` gets one. Without a series only the thing's own name: a clash is then reported. */
  private async takeName(source: string, series: NameSeries | null, take: (final: string) => Promise<boolean>): Promise<string> {
    const name = baseName(source)
    if (!series) {
      const final = childOf(this.plan.target, name)
      if (!(await take(final))) throw clash(name)
      return final
    }
    for (let n = 0; n < MAX_NAMES; n++) {
      const candidate = series(n)
      if (candidate.length > 255) throw new Refused('The name is too long to add something to it.')
      const final = childOf(this.plan.target, candidate)
      if (await take(final)) return final
    }
    throw new Refused('No free name was found.')
  }

  /** Puts a source into the target under its own name or the first free one of a series. */
  private async put(source: string, st: Stats, series: NameSeries | null, rest: readonly string[]): Promise<void> {
    if (this.moving) {
      const restore = this.deps.releaseFolder?.(source)
      try {
        this.made(await this.takeName(source, series, (final) => this.engine.moveIfFree(source, final)))
        return
      } catch (e) {
        if (errorCode(e) !== 'EXDEV') throw e // rule 5: another drive is known by this error only
      } finally {
        restore?.()
      }
      if (st.isSymbolicLink()) throw new Refused('This is a link. Links are not moved to another drive.')
      if (!this.counted) await this.count(rest)
    }
    if (st.isDirectory()) return this.putFolder(source, st, series)

    const temp = await this.copyToTemporary(source, st, this.plan.target)
    let final: string
    try {
      this.checkCancel()
      final = await this.takeName(source, series, (path) => this.giveName(temp, path))
    } catch (e) {
      await this.removeOwn(temp)
      throw e
    }
    this.made(final)
    if (this.moving) await this.removeSourceFile(source, st, final)
  }

  private async putFolder(source: string, st: Stats, series: NameSeries | null): Promise<void> {
    const final = await this.takeName(source, series, (path) => this.makeFolder(path))
    this.made(final)
    const restore = this.moving ? this.deps.releaseFolder?.(source) : undefined
    try {
      const complete = await this.copyInto(source, st, final)
      if (this.moving && complete) await this.removeSourceFolder(source)
    } finally {
      restore?.()
    }
  }

  /** Plain mkdir; false when the name is taken. */
  private async makeFolder(path: string): Promise<boolean> {
    try {
      await this.fs.mkdir(path)
      return true
    } catch (e) {
      if (errorCode(e) === 'EEXIST') return false
      throw e
    }
  }

  /** Copies (or moves to another drive) what is in a folder. True when nothing was left out. */
  private async copyInto(from: string, fromStats: Stats, to: string): Promise<boolean> {
    let names: string[]
    try {
      names = (await this.fs.readdir(from)).map((d) => d.name)
    } catch (e) {
      this.problem(from, reasonFor(e))
      return false
    }
    let complete = true
    for (const name of names) {
      this.checkCancel()
      const source = childOf(from, name)
      try {
        if (!(await this.copyChild(source, fromStats, childOf(to, name), to))) complete = false
      } catch (e) {
        if (e instanceof Cancelled) throw e
        complete = false
        this.problem(source, reasonFor(e)) // rule 9
      }
    }
    return complete
  }

  private async copyChild(source: string, parent: Stats, final: string, folder: string): Promise<boolean> {
    const st = await this.fs.lstat(source)
    if (st.isSymbolicLink()) throw new Refused('This is a link, so it was left out.') // rule 6
    if (st.dev !== parent.dev) throw new Refused('Another drive is mounted here, so it was left out.')
    if (st.isDirectory()) {
      if (!(await this.makeFolder(final))) throw clash(baseName(final))
      if (!(await this.copyInto(source, st, final))) return false
      if (this.moving) await this.removeSourceFolder(source)
      return true
    }
    if (!st.isFile()) throw new Refused('This is not an ordinary file or folder.')
    const temp = await this.copyToTemporary(source, st, folder)
    try {
      this.checkCancel()
      if (!(await this.giveName(temp, final))) throw clash(baseName(final))
    } catch (e) {
      await this.removeOwn(temp)
      throw e
    }
    if (this.moving) await this.removeSourceFile(source, st, final)
    return true
  }

  /**
   * A complete copy under a temporary name in `folder`, made with exclusive create. Nothing of it is left when it fails.
   * `strict` (the source or an old file will go): on the disk, and the source did not change meanwhile.
   */
  private async copyToTemporary(source: string, st: Stats, folder: string, strict = this.moving): Promise<string> {
    this.checkCancel()
    this.report.progress({ current: baseName(source) })
    const temp = temporaryIn(folder)
    const before = this.done.bytes
    if (Number(st.size) >= (this.deps.largeFile ?? LARGE_FILE)) await this.copyLarge(source, st, temp)
    else {
      try {
        await this.fs.copyFile(source, temp)
      } catch (e) {
        // EEXIST is the one failure where the file under this name is not ours
        if (errorCode(e) !== 'EEXIST') await this.removeOwn(temp)
        throw e
      }
    }
    if (strict) {
      try {
        await this.flush(temp)
        const copy = await this.fs.lstat(temp)
        if (copy.size !== st.size || !unchanged(await this.fs.lstat(source), st)) {
          throw new Refused('The file changed while it was being copied, so it was left as it is.')
        }
      } catch (e) {
        await this.removeOwn(temp)
        throw e
      }
    }
    this.advance(Number(st.size) - (this.done.bytes - before), 1)
    return temp
  }

  /** In pieces, for the progress bar and Cancel (rule 8). Keeps the modified time and the "came from the internet" mark. */
  private async copyLarge(source: string, st: Stats, temp: string): Promise<void> {
    let from: FileHandle | undefined
    let to: FileHandle | undefined
    let made = false
    try {
      from = await this.fs.open(source, 'r')
      to = await this.fs.open(temp, 'wx')
      made = true
      const piece = Buffer.allocUnsafe(this.deps.pieceSize ?? PIECE)
      for (;;) {
        this.checkCancel()
        const { bytesRead } = await from.read(piece, 0, piece.length, null)
        if (bytesRead === 0) break
        for (let written = 0; written < bytesRead; ) {
          written += (await to.write(piece, written, bytesRead - written, null)).bytesWritten
        }
        this.advance(bytesRead)
      }
      await to.close()
      to = undefined
      await this.copyMark(source, temp)
      await this.fs.utimes(temp, Date.now() / 1000, Number(st.mtimeNs) / 1e9)
    } catch (e) {
      await to?.close().catch(() => undefined)
      if (made) await this.removeOwn(temp)
      throw e
    } finally {
      await from?.close().catch(() => undefined)
    }
  }

  private async copyMark(source: string, temp: string): Promise<void> {
    let mark: Buffer
    try {
      mark = await this.fs.readFile(`${source}:Zone.Identifier`)
    } catch {
      return // no mark, or a drive without streams
    }
    try {
      await this.fs.writeFile(`${temp}:Zone.Identifier`, mark)
    } catch {
      /* a drive without streams (FAT, exFAT) cannot keep it; File Explorer loses it there too */
    }
  }

  /** Rule 5: on the disk, not only in Windows' memory, before the source goes. */
  private async flush(path: string): Promise<void> {
    let handle: FileHandle
    let readOnly = false
    try {
      handle = await this.fs.open(path, 'r+')
    } catch (e) {
      if (!['EPERM', 'EACCES'].includes(errorCode(e))) throw e
      // the copy of a read-only file is read-only too
      await this.fs.chmod(path, 0o666)
      readOnly = true
      handle = await this.fs.open(path, 'r+')
    }
    try {
      await handle.sync()
    } finally {
      await handle.close()
    }
    if (readOnly) await this.fs.chmod(path, 0o444)
  }

  /** Rule 2: a finished copy gets its final name with a hard link, which fails when the name is taken; false then. */
  private async giveName(temp: string, final: string): Promise<boolean> {
    try {
      await this.fs.link(temp, final)
    } catch (e) {
      if (errorCode(e) === 'EEXIST') return false
      return this.engine.moveIfFree(temp, final) // this drive has no links
    }
    try {
      await this.fs.unlink(temp)
    } catch {
      this.problem(final, `The file is complete, but its second, temporary name could not be removed: ${temp}`)
    }
    return true
  }

  /** Removes an unfinished copy that this operation made itself. */
  private async removeOwn(temp: string): Promise<void> {
    try {
      await this.fs.unlink(temp)
    } catch (e) {
      if (errorCode(e) !== 'ENOENT') this.problem(temp, 'This unfinished copy could not be removed. You can delete it.')
    }
  }

  /** Rule 5: only when the copy is whole and nobody changed the source meanwhile. */
  private async removeSourceFile(source: string, st: Stats, final: string): Promise<void> {
    const copy = await lookUp(this.fs, final)
    if (!copy || !isFile(copy) || copy.size !== st.size) throw new Refused('The copy could not be confirmed, so the original was kept.')
    if (!unchanged(await this.fs.lstat(source), st)) throw new Refused('The original changed while it was being moved, so it was kept as well.')
    await this.fs.unlink(source)
  }

  /** Rule 5: a plain rmdir, which fails when something is left. Looked up first: rmdir would remove a junction. */
  private async removeSourceFolder(folder: string): Promise<void> {
    if (!isFolder(await this.fs.lstat(folder))) throw new Refused('The original folder changed while it was being moved, so it was kept.')
    try {
      await this.fs.rmdir(folder)
    } catch (e) {
      if (['ENOTEMPTY', 'EEXIST'].includes(errorCode(e))) throw new Refused('The original folder was kept because something is still in it.')
      throw e
    }
  }

  /** Rule 3. `old` is what was at `final` when this item started. */
  private async replace(source: string, st: Stats, final: string, old: Stats, rest: readonly string[]): Promise<void> {
    const { signal } = this.report
    // before a long copy: could the old file go to the Recycle Bin at all?
    await this.engine.assertRecyclable(final, signal)
    let temp = ''
    if (this.moving) {
      const name = temporaryIn(this.plan.target)
      try {
        if (!(await this.engine.moveIfFree(source, name))) throw clash(baseName(name))
        temp = name
      } catch (e) {
        if (errorCode(e) !== 'EXDEV') throw e
        if (!this.counted) await this.count(rest)
      }
    }
    const renamed = temp !== ''
    if (!renamed) temp = await this.copyToTemporary(source, st, this.plan.target, true)

    let note: string | null = null
    try {
      this.checkCancel()
      // Rule 10: still the file that the user was asked about
      const now = await lookUp(this.fs, final)
      if (now) {
        if (!unchanged(now, old)) throw new Refused('The existing file changed meanwhile, so it was not replaced.')
        note = await this.engine.recycleOne(final, signal)
      }
    } catch (e) {
      if (renamed) await this.moveBack(temp, source)
      else await this.removeOwn(temp)
      throw e
    }
    // No cancel point from here on: the old file is in the Recycle Bin.
    let named = false
    let why = 'something else took it meanwhile.'
    try {
      named = await this.giveName(temp, final)
    } catch (e) {
      why = reasonFor(e)
    }
    if (!named) {
      const where = renamed ? '' : ' The original is still where it was.'
      throw new Refused(`The old file is in the Recycle Bin, but the new one could not get its name: ${why} The new file is complete, as ${temp}.${where}`)
    }
    this.made(final)
    if (note) this.problem(final, note)
    if (this.moving && !renamed) await this.removeSourceFile(source, st, final)
  }

  private async moveBack(temp: string, source: string): Promise<void> {
    let why = 'something else has it now.'
    try {
      if (await this.engine.moveIfFree(temp, source)) return
    } catch (e) {
      why = reasonFor(e)
    }
    this.problem(source, `The file could not get its old name back: ${why} It is complete, as ${temp}.`)
  }
}
