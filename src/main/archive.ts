import { cp, lstat, mkdir, readdir, readFile, realpath, rename, rm, rmdir, stat } from 'node:fs/promises'
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import type { ZipFile } from 'yauzl'

/**
 * The folder to install into, tidied up ("D:/Apps/X\" and Explorer's quoted "Copy as path" both give D:\Apps\X). It
 * must be a full path below a drive, and either not exist yet or be an empty folder: a failed install deletes the
 * folder again, so it must not hold anything of the user's. A file there is refused, not replaced.
 */
export async function installFolder(raw: string): Promise<string> {
  const input = raw.trim().replace(/^"(.*)"$/, '$1')
  if (!isAbsolute(input) || !/^[a-z]:[\\/]/i.test(input)) throw new Error('Choose a full folder path, such as D:\\Apps.')
  // Also drops a trailing backslash, which would put the staging folder (stagingDir) inside the install folder.
  const dir = resolve(input)
  if (dirname(dir) === dir) throw new Error('Choose a folder, not a whole drive, such as D:\\Apps.')
  // cmd.exe, which runs the apps' .bat setup and start files, replaces %NAME% with a Windows setting even in quotes.
  const named = /%[^%\\]+%/.exec(dir)
  if (named) throw new Error(`Choose a folder without "${named[0]}" in its path: Windows reads it as the name of a setting.`)
  // The launcher's own working folders next to an app's folder: an update deletes and replaces them.
  if (/\.rulz-(new|old)(\\|$)/i.test(dir)) throw new Error('Choose another folder: names ending in .rulz-new or .rulz-old are used by the launcher.')
  let entries: string[]
  try {
    entries = await readdir(dir)
  } catch (e) {
    const code = (e as NodeJS.ErrnoException).code
    if (code === 'ENOENT') return withoutLeftoverBackup(dir)
    if (code === 'ENOTDIR') throw new Error(`${dir} is a file. Choose a folder.`)
    throw new Error(`Can't use ${dir}: ${e instanceof Error ? e.message : String(e)}`)
  }
  if (entries.length) throw new Error(`Choose an empty folder: ${dir} already has files in it.`)
  return withoutLeftoverBackup(dir)
}

/**
 * Strict existence check: a stat that fails for another reason than "not there" (a lock, say) throws, so it is never
 * taken for "absent" where that would lead to deleting a backup. exists() below is the lenient one.
 */
export async function present(path: string): Promise<boolean> {
  try {
    await stat(path)
    return true
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code === 'ENOENT') return false
    throw e
  }
}

/** A leftover backup next to a fresh install folder would be restored into it by swapInto, then deleted if the install fails. */
async function withoutLeftoverBackup(dir: string): Promise<string> {
  if (await present(backupDir(dir))) {
    throw new Error(`A previous version of an app is kept in ${backupDir(dir)}. Rename or delete it, or choose another folder.`)
  }
  return dir
}

/**
 * Windows refuses a rename while another program (an antivirus scan of files just written, say) has a file open;
 * that passes quickly, so a few tries are made before giving up.
 */
export async function renameRetrying(from: string, to: string): Promise<void> {
  for (let attempt = 1; ; attempt++) {
    try {
      return await rename(from, to)
    } catch (e) {
      const code = (e as NodeJS.ErrnoException).code
      if (attempt >= 5 || (code !== 'EPERM' && code !== 'EBUSY' && code !== 'EACCES')) throw e
      await new Promise((r) => setTimeout(r, 50 * attempt))
    }
  }
}

/**
 * Where a new version is unpacked before it replaces `dir`, and where the old one waits until the swap is done. The
 * launcher deletes both whenever it finds them, so their names are its own: a "<dir>.old" could be the user's backup.
 */
export function stagingDir(dir: string): string {
  return `${dir}.rulz-new`
}

export function backupDir(dir: string): string {
  return `${dir}.rulz-old`
}

/** Whether a zip entry is a symbolic link (the Unix file type in the upper half of its attributes). */
export function isLinkEntry(entry: { externalFileAttributes: number }): boolean {
  return ((entry.externalFileAttributes >>> 16) & 0o170000) === 0o120000
}

/**
 * Makes a file that can't be written (a full drive, a file an antivirus refuses) end the extraction with its error.
 * extract-zip then destroys the stream it reads the entry from and waits for that stream's 'close', but the one yauzl
 * hands out for a compressed entry has a destroy() of its own that never sends it: the extraction would wait for ever.
 */
function closeDestroyedStreams(zipfile: ZipFile): void {
  const open = zipfile.openReadStream.bind(zipfile) as ZipFile['openReadStream']
  // (extract-zip only uses the form without options)
  zipfile.openReadStream = ((entry: Parameters<typeof open>[0], done: Parameters<typeof open>[1]) =>
    open(entry, (err, stream) => {
      if (stream && entry.compressionMethod !== 0) {
        const destroy = stream.destroy
        let closed = false
        stream.once('close', () => (closed = true))
        stream.destroy = function (error) {
          destroy.call(stream, error)
          setImmediate(() => {
            if (!closed) stream.emit('close')
          })
          return stream
        }
      }
      done(err, stream)
    })) as ZipFile['openReadStream']
}

/**
 * Extracts a zip, reporting progress as a 0..1 fraction of entries. A zip with a symbolic link is refused before the
 * link is made: extract-zip does not check where one leads, and later entries would be written through it, outside
 * `dest` (GHSA-jmr9-qjv8-65gv, GHSA-7pqw-9j4j-h8q3; there is no fixed extract-zip).
 */
export async function extractZip(zip: string, dest: string, onProgress?: (fraction: number) => void): Promise<void> {
  await mkdir(dest, { recursive: true })
  let done = 0
  let first = true
  // Loaded here: only an install unpacks something, and every start of the launcher would pay for it.
  const { default: extract } = await import('extract-zip')
  await extract(zip, {
    dir: dest,
    onEntry: (entry, zipfile) => {
      if (first) closeDestroyedStreams(zipfile)
      first = false
      if (isLinkEntry(entry)) throw new Error(`The download holds a link (${entry.fileName}), which the launcher does not unpack.`)
      done++
      if (done % 25 === 0) onProgress?.(done / zipfile.entryCount)
    }
  })
  onProgress?.(1)
}

/** If `dir` holds nothing but one folder (how most zips are packed), moves that folder's contents up. */
export async function flattenSingleFolder(dir: string): Promise<void> {
  const entries = await readdir(dir, { withFileTypes: true })
  if (entries.length !== 1 || !entries[0].isDirectory()) return
  // Renamed out of the way first: the folder may hold something with its own name (App\App\...).
  const inner = join(dir, `.rulz-flatten-${process.pid}`)
  await renameRetrying(join(dir, entries[0].name), inner)
  for (const name of await readdir(inner)) await renameRetrying(join(inner, name), join(dir, name))
  await rm(inner, { recursive: true, force: true })
}

/** Finds a file by name up to `depth` folders below `dir` (breadth first). */
export async function findFile(dir: string, name: string, depth = 3): Promise<string | null> {
  let level = [dir]
  for (let d = 0; d <= depth && level.length; d++) {
    const next: string[] = []
    for (const folder of level) {
      const entries = await readdir(folder, { withFileTypes: true }).catch(() => [])
      for (const e of entries) {
        if (e.isFile() && e.name.toLowerCase() === name.toLowerCase()) return join(folder, e.name)
        if (e.isDirectory()) next.push(join(folder, e.name))
      }
    }
    level = next
  }
  return null
}

export async function exists(path: string): Promise<boolean> {
  return stat(path).then(
    () => true,
    () => false
  )
}

/**
 * Puts a freshly extracted folder in place of `dir`. The old folder is renamed aside first, so a locked file
 * (the app is still running) fails cleanly and leaves the old version untouched.
 */
export async function swapInto(staged: string, dir: string): Promise<void> {
  const old = backupDir(dir)
  const hadOld = await present(dir)
  if (!hadOld && (await present(old))) {
    // An earlier update died between its two renames: the backup is the only copy of the app, so it is put back, never deleted.
    try {
      await renameRetrying(old, dir)
    } catch (e) {
      throw new Error(`The previous version is kept in ${old} and could not be put back (${e instanceof Error ? e.message : String(e)}). Rename that folder to ${dir} and try again.`)
    }
    return swapInto(staged, dir)
  }
  await rm(old, { recursive: true, force: true })
  if (hadOld) {
    try {
      await renameRetrying(dir, old)
    } catch {
      throw new Error('Some of its files are in use. Close the app and try again.')
    }
  }
  try {
    await renameRetrying(staged, dir)
  } catch (e) {
    if (hadOld) {
      try {
        await renameRetrying(old, dir)
      } catch {
        // Swallowing this would leave the only copy in the backup folder for the next update to delete.
        throw new Error(`The new version could not be put in place (${e instanceof Error ? e.message : String(e)}) and the old version is kept in ${old}. Rename that folder to ${dir} to get it back.`)
      }
    }
    throw e
  }
  await rm(old, { recursive: true, force: true }).catch(() => undefined)
}

/** Every file below `dir`, as paths relative to it (with "/" between the folders), in no particular order. */
export async function listFiles(dir: string): Promise<string[]> {
  const out: string[] = []
  const walk = async (folder: string): Promise<void> => {
    for (const e of await readdir(folder, { withFileTypes: true })) {
      const full = join(folder, e.name)
      if (e.isDirectory()) await walk(full)
      else if (e.isFile()) out.push(relative(dir, full).split(sep).join('/'))
    }
  }
  await walk(dir)
  return out
}

export interface RemoveOptions {
  /**
   * A folder holding the files as they were installed (the unpacked archive of the installed version). A listed file
   * is deleted only when its bytes equal its copy there: one the user changed since is kept.
   */
  reference?: string
  /** Where the files that are skipped are said. */
  log?: (line: string) => void
}

/** `p` is `root` or below it. Windows paths compare without regard to case. */
function within(root: string, p: string): boolean {
  const fold = (x: string): string => (process.platform === 'win32' ? x.toLowerCase() : x)
  const r = fold(root)
  const q = fold(p)
  return q === r || q.startsWith(r.endsWith(sep) ? r : r + sep)
}

/** Both files have the same bytes; false when either can't be read. */
async function sameBytes(a: string, b: string): Promise<boolean> {
  try {
    const [sa, sb] = await Promise.all([stat(a), stat(b)])
    if (!sa.isFile() || !sb.isFile() || sa.size !== sb.size) return false
    const [ba, bb] = await Promise.all([readFile(a), readFile(b)])
    return ba.equals(bb)
  } catch {
    return false
  }
}

/**
 * Whether the listed file can be deleted without going through a link: every folder on its way from `root` and the file
 * itself are looked at with lstat, and none may be a symbolic link or a junction (a junction is a folder that points
 * elsewhere, say a models folder the owner moved to another drive; stat, rm and rmdir would follow it). A folder lstat
 * calls plain must also resolve to a place below the real install folder. 'missing' and 'other' (not a plain file)
 * need no action, 'link' is reported.
 */
async function pathState(root: string, realRoot: string, rel: string): Promise<'file' | 'missing' | 'link' | 'other'> {
  const parts = relative(root, resolve(root, rel)).split(sep)
  let here = root
  for (let i = 0; i < parts.length; i++) {
    here = join(here, parts[i])
    const s = await lstat(here).catch(() => null)
    if (!s) return 'missing'
    if (s.isSymbolicLink()) return 'link'
    if (i === parts.length - 1) {
      if (!s.isFile()) return 'other'
      const real = await realpath(here).catch(() => null)
      return real && within(realRoot, real) ? 'file' : 'link'
    }
    if (!s.isDirectory()) return 'other'
    const real = await realpath(here).catch(() => null)
    if (!real || !within(realRoot, real)) return 'link'
  }
  return 'other'
}

/**
 * Deletes the listed files (paths relative to `dir`) and then the folders they leave empty, below `dir` only. Only the
 * listed files are touched: anything else in a folder (a venv, models, the user's files) keeps the folder alive.
 * Nothing is ever deleted through a link: a file under a symlink or junction, or a link itself, is skipped (and said).
 * With `reference`, a file that differs from the installed copy is kept too.
 */
export async function removeListedFiles(dir: string, files: readonly string[], o: RemoveOptions = {}): Promise<void> {
  const root = resolve(dir)
  const say = o.log ?? ((): void => undefined)
  const realRoot = await realpath(root).catch(() => null)
  if (!realRoot) return
  const folders = new Set<string>()
  for (const rel of files) {
    const full = resolve(root, rel)
    // Paths come from an archive that was just unpacked, but a name that climbs out of the folder is never followed.
    if (!full.startsWith(root + sep)) continue
    const state = await pathState(root, realRoot, rel)
    if (state === 'link') {
      say(`kept, reached through a link: ${rel}`)
      continue
    }
    if (state !== 'file') continue
    if (o.reference && !(await sameBytes(full, resolve(o.reference, rel)))) {
      say(`kept, changed since install: ${rel}`)
      continue
    }
    await rm(full, { force: true })
    for (let d = dirname(full); d.length > root.length; d = dirname(d)) folders.add(d)
  }
  // Deepest first; a folder that still holds something fails to go and stays.
  for (const d of [...folders].sort((a, b) => b.length - a.length)) await rmdir(d).catch(() => undefined)
}

/** Copies `src` over `dir`, replacing files that exist in both and keeping everything else in `dir`. */
export async function overlay(src: string, dir: string): Promise<void> {
  await cp(src, dir, { recursive: true, force: true })
}
