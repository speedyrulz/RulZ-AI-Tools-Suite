// "Bring it back" after Undo, the part that touches the project's files. Git is not asked to write them: it silently
// writes over files that restore points leave out (very large ones, excluded folders). Here nothing is written over or
// deleted: a file that has to make room is first moved aside and looked at, and a new one only goes where nothing is.
import { createHash } from 'node:crypto'
import { constants, createReadStream, promises as fs, type Stats } from 'node:fs'
import { basename, isAbsolute, join } from 'node:path'

/** Why an undo can't be brought back. `files` can be empty (nothing of it is left to bring back). */
export interface NoBringBack {
  reason: 'missing' | 'changed' | 'in-the-way'
  files: string[]
}

/** A file as git keeps it: its mode ("100755" can be run, "120000" is a link) and the id of its content. */
export interface Held {
  mode: string
  id: string
}

/** One path that differs: as it is after the undo, and as it was before it. Null: not there. */
export interface Change {
  path: string
  from: Held | null
  to: Held | null
}

/** Where files wait while they are replaced. In the project, as moving a file to another disk is not one step. */
export const ASIDE_DIR = '.rulz-bring-back'

const LINK = '120000'
const onWindows = process.platform === 'win32'
/** Windows and macOS take Readme.md and README.md for the same file. */
const nameKey = (rel: string): string => (onWindows || process.platform === 'darwin' ? rel.toLowerCase() : rel)
export const codeOf = (e: unknown): string => String((e as NodeJS.ErrnoException | null)?.code ?? '')
const parentOf = (rel: string): string => rel.slice(0, Math.max(0, rel.lastIndexOf('/')))

/** The folders a path is in, from the top. */
function foldersOf(rel: string): string[] {
  const out: string[] = []
  for (let i = rel.indexOf('/'); i > 0; i = rel.indexOf('/', i + 1)) out.push(rel.slice(0, i))
  return out
}

/** What is at a path (a link itself, not what it leads to), or null when nothing is. Any other trouble is an error. */
async function look(abs: string): Promise<Stats | null> {
  try {
    return await fs.lstat(abs)
  } catch (e) {
    if (codeOf(e) === 'ENOENT' || codeOf(e) === 'ENOTDIR') return null
    throw e
  }
}

/** The first folder on the way to a path that is no real folder (a link or junction can lead out of the project). */
async function notAFolder(root: string, rel: string): Promise<string | null> {
  for (const dir of foldersOf(rel)) if (!(await look(join(root, dir)))?.isDirectory()) return dir
  return null
}

/** The id git gives this content (`like` says which kind of id the repository uses). */
function idOfBytes(bytes: Buffer, like: string): string {
  return createHash(like.length === 64 ? 'sha256' : 'sha1').update(`blob ${bytes.length}\0`).update(bytes).digest('hex')
}

async function idOfFile(abs: string, size: number, like: string): Promise<string> {
  const hash = createHash(like.length === 64 ? 'sha256' : 'sha1').update(`blob ${size}\0`)
  for await (const part of createReadStream(abs)) hash.update(part as Buffer)
  return hash.digest('hex')
}

/** The ids a link can have in git, which on Windows may have written its target with other slashes. */
async function idsOfLink(abs: string, like: string): Promise<string[]> {
  const to = await fs.readlink(abs)
  return [to, ...(onWindows ? [to.replaceAll('\\', '/')] : [])].map((t) => idOfBytes(Buffer.from(t), like))
}

/** Whether exactly this file or link is at a path. `strict`: an error when it is there but can't be read now. */
export async function holds(abs: string, held: Held, strict = false): Promise<boolean> {
  try {
    const st = await fs.lstat(abs)
    if (st.isSymbolicLink()) return held.mode === LINK && (await idsOfLink(abs, held.id)).includes(held.id)
    // Where it may not make links, git on Windows writes a small file with the link's target instead.
    if (!st.isFile() || (held.mode === LINK && !onWindows)) return false
    return (await idOfFile(abs, st.size, held.id)) === held.id
  } catch (e) {
    if (strict && LOCKED.has(codeOf(e))) throw e
    // Gone, or it can't be read: nothing says it is the same.
    return false
  }
}

/** Whether a file can be run just as it should (Windows has no such mark). */
const runsLike = (st: Stats, held: Held): boolean => onWindows || !st.isFile() || ((st.mode & 0o100) !== 0) === (held.mode === '100755')

/**
 * What sits where something has to come back, and the paths that need no writing: the very file is there already
 * (one restore points leave out, which the undo therefore kept). `sizes` are those of the contents by id, `emptied` the
 * folders stillToDo gives.
 */
export async function inTheWay(root: string, changes: Change[], sizes: Map<string, number>, emptied: string[]): Promise<{ files: string[]; there: Set<string> }> {
  const leaving = new Set(changes.filter((c) => c.from && !c.to).map((c) => nameKey(c.path)))
  const foldersLeaving = new Set([...[...leaving].flatMap(foldersOf), ...emptied.map(nameKey)])
  const files = new Set<string>()
  const there = new Set<string>()
  /** What a folder holds that does not leave. A folder without anything that leaves is named as a whole. */
  const staying = async (dir: string): Promise<void> => {
    for (const e of await fs.readdir(join(root, dir), { withFileTypes: true })) {
      const rel = `${dir}/${e.name}`
      if (e.isDirectory() && foldersLeaving.has(nameKey(rel))) await staying(rel)
      else if (e.isDirectory() || !leaving.has(nameKey(rel))) files.add(rel)
    }
  }
  // Many files come back to the same few folders.
  const folders = new Map<string, Promise<'folder' | 'free' | 'taken'>>()
  const folder = (rel: string): Promise<'folder' | 'free' | 'taken'> => {
    if (!rel) return Promise.resolve('folder')
    let state = folders.get(rel)
    if (!state) {
      state = (async () => {
        const above = await folder(parentOf(rel))
        if (above !== 'folder') return above
        const st = await look(join(root, rel))
        if (st?.isDirectory()) return 'folder'
        if (!st || leaving.has(nameKey(rel))) return 'free'
        files.add(rel)
        return 'taken'
      })()
      folders.set(rel, state)
    }
    return state
  }
  for (const c of changes) {
    if (c.from || !c.to) continue
    try {
      if ((await folder(parentOf(c.path))) !== 'folder') continue
      const abs = join(root, c.path)
      const st = await look(abs)
      if (!st) continue
      if (st.isDirectory()) {
        // An empty folder that does not leave is one the owner made: restore points don't know those.
        if (foldersLeaving.has(nameKey(c.path)) || (await fs.readdir(abs)).length) await staying(c.path)
        else files.add(c.path)
      } else if (!leaving.has(nameKey(c.path))) {
        const same = (st.isSymbolicLink() || st.size === sizes.get(c.to.id)) && runsLike(st, c.to)
        if (same && (await holds(abs, c.to))) there.add(c.path)
        else files.add(c.path)
      }
    } catch {
      // It can't be looked at, so nothing says the place is free.
      files.add(c.path)
    }
  }
  return { files: [...files].sort(), there }
}

/** The files after the undo that are no longer what they were then (among those that would change or go). */
export async function notAsAfterUndo(root: string, changes: Change[]): Promise<string[]> {
  const out: string[] = []
  for (const c of changes) {
    if (!c.from) continue
    const same = !(await notAFolder(root, c.path).catch(() => c.path)) && (await step(c.path, () => holds(join(root, c.path), c.from!, true), 'read'))
    if (!same) out.push(c.path)
  }
  return out
}

/** A file in the hidden folder, and what git would call its content. */
interface Waiting {
  abs: string
  ids: string[]
}

/** What earlier tries at the same undo left in the hidden folder, or null when there were none. */
async function leftWaiting(root: string, name: string, like: string): Promise<{ folders: string[]; files: Waiting[] } | null> {
  const top = join(root, ASIDE_DIR)
  if (!(await look(top))?.isDirectory()) return null
  const folders = (await fs.readdir(top, { withFileTypes: true })).filter((e) => e.isDirectory() && e.name.startsWith(`${name}-`)).map((e) => join(top, e.name))
  const files: Waiting[] = []
  for (const dir of folders) {
    for (const e of await fs.readdir(dir, { withFileTypes: true })) {
      const abs = join(dir, e.name)
      if (e.isSymbolicLink()) files.push({ abs, ids: await idsOfLink(abs, like) })
      else if (e.isFile()) files.push({ abs, ids: [await idOfFile(abs, (await fs.lstat(abs)).size, like)] })
    }
  }
  return folders.length ? { folders, files } : null
}

/** Whether a path is written like this on the disk: Windows finds README.md at readme.md too. */
async function spelledSo(root: string, rel: string): Promise<boolean> {
  for (const part of [...foldersOf(rel), rel]) if (!(await fs.readdir(join(root, parentOf(part)))).includes(basename(part))) return false
  return true
}

/** What is at a path of these changes, or null when nothing is or a folder above it is none. */
function finder(root: string, changes: Change[]): (rel: string) => Promise<Stats | null> {
  const seen = new Set<string>()
  const twice = new Set(changes.map((c) => nameKey(c.path)).filter((k) => seen.size === seen.add(k).size))
  return async (rel) => {
    const st = (await notAFolder(root, rel)) ? null : await look(join(root, rel))
    // Only the capital letters of a name differ: what is found there may be the other one of the two.
    return st && twice.has(nameKey(rel)) && !(await spelledSo(root, rel)) ? null : st
  }
}

/** What is left to do of a bring-back that was cut off (see stillToDo). */
export interface LeftToDo {
  changes: Change[]
  /** The paths of the files that are back already, and of those that wait in the hidden folder. */
  begun: Set<string>
  /** The folders those waiting were in. They are to go when they are empty, as if the files left them now. */
  emptied: string[]
  /** What others put in a folder that has taken the place of a waiting file. */
  strays: string[]
}

/**
 * The app can end in the middle of the writing. What is left to do then: without the files that are back already, and
 * with those that wait in the hidden folder as gone from their place.
 */
export async function stillToDo(root: string, changes: Change[], name: string): Promise<LeftToDo> {
  const begun = new Set<string>()
  const emptied = new Set<string>()
  const strays: string[] = []
  const like = changes.map((c) => c.from ?? c.to)[0]?.id
  const left = like ? await leftWaiting(root, name, like) : null
  if (!left) return { changes, begun, emptied: [], strays }
  const waiting = new Set(left.files.flatMap((f) => f.ids))
  const find = finder(root, changes)
  const isBack = async (rel: string, st: Stats, to: Held): Promise<boolean> => runsLike(st, to) && (await holds(join(root, rel), to))
  const coming = new Map(changes.flatMap((c) => (c.to ? [[nameKey(c.path), c.to] as const] : [])))
  const foldersComing = new Set([...coming.keys()].flatMap(foldersOf))
  const lookForStrays = async (dir: string): Promise<void> => {
    for (const e of await fs.readdir(join(root, dir), { withFileTypes: true })) {
      const rel = `${dir}/${e.name}`
      const to = coming.get(nameKey(rel))
      if (e.isDirectory() && foldersComing.has(nameKey(rel))) await lookForStrays(rel)
      else if (!to || !(await isBack(rel, await fs.lstat(join(root, rel)), to))) strays.push(rel)
    }
  }
  const out: Change[] = []
  for (const c of changes) {
    const st = await find(c.path)
    // Its place can already be taken by the folder other files come back to.
    const replaced = !!st?.isDirectory() && !c.to && foldersComing.has(nameKey(c.path))
    if (st && c.to && (await isBack(c.path, st, c.to))) begun.add(c.path)
    else if ((!st || replaced) && c.from && waiting.has(c.from.id)) {
      begun.add(c.path)
      if (replaced) await lookForStrays(c.path)
      if (c.to) out.push({ ...c, from: null })
      else for (const dir of foldersOf(c.path)) emptied.add(dir)
    } else out.push(c)
  }
  return { changes: out, begun, emptied: [...emptied], strays }
}

/**
 * Whether everything is as before the undo already. The app can end after the last file came back, but before the
 * project was saved with it; then only that is left to do.
 */
export async function allBack(root: string, changes: Change[]): Promise<boolean> {
  const find = finder(root, changes)
  for (const c of changes) {
    const st = await find(c.path)
    if (c.to ? !st || !runsLike(st, c.to) || !(await holds(join(root, c.path), c.to)) : st && !st.isDirectory()) return false
  }
  return true
}

/** Once all is back: deletes what earlier tries left waiting, but only files that are saved as from after the undo. */
export async function dropWaiting(root: string, changes: Change[], name: string): Promise<void> {
  const known = new Set(changes.flatMap((c) => (c.from ? [c.from.id] : [])))
  const like = [...known][0]
  const left = like ? await leftWaiting(root, name, like) : null
  if (!left) return
  for (const f of left.files) if (f.ids.some((id) => known.has(id))) await fs.unlink(f.abs).catch(() => undefined)
  for (const dir of [...left.folders, join(root, ASIDE_DIR)]) await fs.rmdir(dir).catch(() => undefined)
}

const named = (files: string[]): string => files.slice(0, 5).join(', ') + (files.length > 5 ? ` and ${files.length - 5} more` : '')

/** Why it can't be brought back, for the owner to read. */
export function noBringBackText(why: NoBringBack): string {
  const files = named(why.files)
  if (why.reason === 'changed') return `These files changed after the undo: ${files}. The undone work can only come back safely when nothing changed since, so nothing was changed now.`
  if (why.reason === 'in-the-way') return `Something else is now where files have to come back: ${files}. Move or rename it, then try again. Nothing was changed.`
  return why.files.length
    ? `This can't be brought back completely: these files could not be saved before the undo, or their saved copy is damaged: ${files}. Nothing was changed.`
    : "What I need for bringing this back is no longer saved, or it is damaged. Nothing was changed."
}

/** Something that ended the writing, in words the owner can read. `theirs`: a path another program changed meanwhile. */
class Stopped extends Error {
  constructor(
    message: string,
    readonly theirs?: string
  ) {
    super(message)
  }
}
const changedNow = (rel: string): Stopped => new Stopped(`"${rel}" changed just now.`, rel)

const FULL = new Set(['ENOSPC', 'EDQUOT'])
const messageOf = (e: unknown): string => (e instanceof Error ? e.message : String(e))

function whyStopped(e: unknown): string {
  if (e instanceof Stopped) return e.message
  if (FULL.has(codeOf(e))) return 'the disk is full.'
  return `the disk gave an error (${messageOf(e)}).`
}

const LOCKED = new Set(['EBUSY', 'EPERM', 'EACCES'])

/** A step on one file, tried again for a moment: on Windows a virus scanner often holds a file open just that long. */
async function step<T>(rel: string, fn: () => Promise<T>, what: 'changed' | 'read' = 'changed'): Promise<T> {
  for (let tries = 0; ; tries++) {
    try {
      return await fn()
    } catch (e) {
      const code = codeOf(e)
      if (LOCKED.has(code) && tries < 4) await new Promise((r) => setTimeout(r, 50 * 2 ** tries))
      else if (LOCKED.has(code)) throw new Stopped(`"${rel}" can't be ${what} now. It may be open in another program: close that and try again.`)
      else if (code === 'EEXIST') throw new Stopped(`something new appeared at "${rel}" just now.`, rel)
      else if (code === 'ENOENT') throw changedNow(rel)
      else throw e
    }
  }
}

/** Makes a link. On Windows a folder elsewhere is linked with a junction, which needs no special rights. */
async function makeLink(target: string, abs: string): Promise<void> {
  const junction = onWindows && isAbsolute(target) && (await fs.stat(target).then((s) => s.isDirectory(), () => false))
  await fs.symlink(target, abs, junction ? 'junction' : undefined)
}

/** Tries the links that have to come back in a folder of ours: Windows often doesn't allow them, and that must show before anything is written. */
export async function tryLinks(changes: Change[], saved: Map<string, string>, dir: string): Promise<void> {
  for (const { path, to } of changes) {
    if (to?.mode !== LINK) continue
    const test = join(dir, 'link')
    await makeLink(await fs.readFile(saved.get(path)!, 'utf8'), test).catch(() => {
      throw new Stopped(`"${path}" is a link to another file or folder, and this computer does not let the app make links.`)
    })
    await fs.unlink(test)
  }
}

/** The writing ended, and not all of it could be taken back: the message says which files that is about. */
export class HalfWay extends Error {}

/** Nothing was written, or all of it was taken back. */
const untouched = (why: string): Error => new Error(`Nothing was brought back: ${why} Your files are as they were before you tried.`)

/** An error before the first write. */
export const notStarted = (e: unknown): Error =>
  untouched(e instanceof Stopped || FULL.has(codeOf(e)) ? whyStopped(e) : `the saved work or your files could not be looked at now (${messageOf(e)}).`)

/**
 * Makes exactly these changes. `saved` has the contents to put back, as files outside the project, by path. When a
 * step fails, all earlier ones are taken back; the error says whether that worked. `name` is that of the undo, `earlier`
 * the folders an earlier try emptied.
 */
export async function putBack(root: string, changes: Change[], saved: Map<string, string>, name: string, earlier: string[]): Promise<void> {
  const at = (rel: string): string => join(root, rel)
  /** A new folder each time: an earlier try may have left the only copy of a file in its own. */
  let aside = ''
  /** How to take back each step done so far. */
  const back: (() => Promise<unknown>)[] = []
  /** Files moved aside that are known to be the ones from after the undo. */
  const done: string[] = []
  let count = 0

  const checkFolders = async (rel: string): Promise<void> => {
    const bad = await notAFolder(root, rel)
    if (bad) throw changedNow(bad)
  }
  /** Moves a file back, never over another one. */
  const giveBack = async (spot: string, rel: string): Promise<void> => {
    await checkFolders(rel)
    if ((await fs.lstat(spot)).isFile()) {
      // A second name can't replace anything; not every disk has them.
      const linked = await fs.link(spot, at(rel)).then(() => true, (e) => {
        if (codeOf(e) === 'EEXIST') throw e
        return false
      })
      if (linked) return fs.unlink(spot)
    }
    if (await look(at(rel))) throw new Stopped(`something is at "${rel}".`)
    await step(rel, () => fs.rename(spot, at(rel)))
  }
  /** Moves a file aside, and only then looks whether it is the one meant: it can't be changed in between that way. */
  const takeAside = async (rel: string, held: Held): Promise<string> => {
    await checkFolders(rel)
    const spot = at(`${aside}/${count++}`)
    await step(rel, () => fs.rename(at(rel), spot))
    if (await holds(spot, held)) return spot
    await giveBack(spot, rel)
    throw changedNow(rel)
  }
  const makeFolder = async (rel: string): Promise<void> => {
    const st = await look(at(rel))
    // Never on through a link.
    if (st && !st.isDirectory()) throw changedNow(rel)
    if (st) return
    await step(rel, () => fs.mkdir(at(rel)))
    back.push(() => fs.rmdir(at(rel)))
  }

  try {
    if (changes.length) {
      await makeFolder(ASIDE_DIR)
      aside = `${ASIDE_DIR}/${basename(await step(ASIDE_DIR, () => fs.mkdtemp(at(`${ASIDE_DIR}/${name}-`))))}`
      back.push(() => fs.rmdir(at(aside)))
    }
    // Everything that has to make room first: a file that is open in another program shows here, early.
    for (const c of changes) {
      if (!c.from) continue
      const spot = await takeAside(c.path, c.from)
      done.push(spot)
      back.push(() => giveBack(spot, c.path))
    }
    // Folders that are empty by that go too, as restore points don't know empty folders.
    const needed = new Set(changes.filter((c) => c.to).flatMap((c) => foldersOf(c.path)))
    const emptied = new Set([...earlier, ...changes.filter((c) => c.from && !c.to).flatMap((c) => foldersOf(c.path))])
    for (const dir of [...emptied].filter((d) => !needed.has(d)).sort((a, b) => b.length - a.length)) {
      const gone = await fs.rmdir(at(dir)).then(() => true, () => false)
      if (gone) back.push(() => fs.mkdir(at(dir)))
    }
    for (const c of changes) {
      const to = c.to
      if (!to) continue
      for (const dir of foldersOf(c.path)) await makeFolder(dir)
      await checkFolders(c.path)
      const from = saved.get(c.path)!
      // Neither ever replaces something that is there.
      if (to.mode === LINK) {
        const target = await fs.readFile(from, 'utf8')
        await step(c.path, () => makeLink(target, at(c.path)))
      } else await step(c.path, () => fs.copyFile(from, at(c.path), constants.COPYFILE_EXCL))
      back.push(async () => fs.unlink(await takeAside(c.path, to)))
    }
  } catch (e) {
    for (const undo of back.reverse()) await undo().catch(() => undefined)
    // Looked at again instead of trusted: what is said about the files has to be true.
    const wrong: string[] = []
    const files = new Set(changes.flatMap((c) => (c.from ? [nameKey(c.path)] : [])))
    const folders = new Set([...[...files].flatMap(foldersOf), ...earlier.map(nameKey)])
    for (const c of changes) {
      const reached = !(await notAFolder(root, c.path).catch(() => c.path))
      if (c.from) {
        if (!reached || !(await holds(at(c.path), c.from))) wrong.push(c.path)
        continue
      }
      const st = reached ? await look(at(c.path)).catch(() => undefined) : null
      // After the undo there can be a folder here, or the same file with other capitals: that one is looked at by itself.
      if (st !== null && !(st && (st.isDirectory() ? folders : files).has(nameKey(c.path)))) wrong.push(c.path)
    }
    const strays = aside !== '' && (await fs.readdir(at(aside)).catch(() => [])).length > 0
    // What another program did to the file that stopped it is not our doing, and is left as it is.
    const theirs = e instanceof Stopped ? e.theirs : undefined
    if (!strays && wrong.every((f) => theirs !== undefined && (f === theirs || f.startsWith(`${theirs}/`)))) throw untouched(whyStopped(e))
    throw new HalfWay(
      `Bringing it back stopped half way: ${whyStopped(e)} ` +
        (wrong.length ? `These files are not as they were before you tried: ${named(wrong)}. ` : '') +
        (strays ? `Files that could not be put back in their place are in the folder "${aside}" of the project. ` : '') +
        'All other files are as they were, and everything the undo took away is still saved.'
    )
  }
  // It is all there now. A file aside that can't be deleted does no harm: restore points leave the folder out.
  for (const spot of done) await fs.unlink(spot).catch(() => undefined)
  if (aside) await fs.rmdir(at(aside)).catch(() => undefined)
  await fs.rmdir(at(ASIDE_DIR)).catch(() => undefined)
}
