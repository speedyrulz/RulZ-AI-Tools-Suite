// In-project trash: deleted scenes, chapters and entries are moved to .rulz/trash/<stamp>/ with a manifest
// (data safety rule 9). Files keep their relative path inside the stamp folder.
import { promises as fs } from 'node:fs'
import { dirname, join } from 'node:path'
import { GUIDED_TRASH_PATH } from '@shared/guidedScene'
import type { NovelChapter, NovelScene, NovelTrashItem, NovelTrashOp } from '@shared/novel'
import { assertAppPath, cleanRelPath, readBytes, retryTransient, sha256, USER_PATH, writeBytesAtomic } from './files'
import { stampOf } from './history'

/** The prefix of every guided scene path (cleanRelPath's allowRulz for them). */
export const GUIDED_SCENES_PREFIX = '.rulz/guided/scenes/'

/** A trash `from` path that restoreFiles accepts: a user file, a journal, or a guided scene file (S3). */
export function restorableFrom(folder: string, from: unknown): string | null {
  if (typeof from !== 'string') return null
  try {
    if (GUIDED_TRASH_PATH.test(from)) return cleanRelPath(folder, from, GUIDED_SCENES_PREFIX)
    return cleanRelPath(folder, from, '.rulz/unsaved/')
  } catch {
    return null
  }
}

export type TrashOutline =
  | { kind: 'scene'; chapterId: string; index: number; scene: NovelScene }
  | { kind: 'chapter'; index: number; chapter: NovelChapter }

export interface TrashManifest {
  id: string
  deletedAt: string
  label: string
  files: { from: string; to: string }[]
  outline?: TrashOutline
  /** 'moving' while the files are being moved (a crash leaves it so); absent once complete. */
  status?: 'moving'
  /**
   * S3: the caller's id for this delete (a guided entry Undo's `trashId`, docs/guided-writing-design.md 11.5), so
   * findTrashOp can tell later whether the delete happened. The folder name stays the time stamp.
   */
  opId?: string
}

export const trashRoot = (folder: string): string => join(folder, '.rulz', 'trash')

async function exists(folder: string, path: string): Promise<boolean> {
  await assertAppPath(folder, path)
  return fs.access(path).then(
    () => true,
    () => false
  )
}

/** rename, or copy + delete across volumes (a project folder can be a junction onto another disk). */
async function moveFile(folder: string, from: string, to: string): Promise<void> {
  await assertAppPath(folder, from)
  await assertAppPath(folder, to)
  await fs.mkdir(dirname(to), { recursive: true })
  try {
    await retryTransient(() => fs.rename(from, to))
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== 'EXDEV') throw err
    await retryTransient(() => fs.copyFile(from, to))
    await retryTransient(() => fs.rm(from))
  }
}

/** Moves pairs back in reverse order; returns what could not be moved so the caller can say so. */
async function rollback(folder: string, moved: { src: string; dst: string }[]): Promise<string[]> {
  const failed: string[] = []
  for (const m of [...moved].reverse()) {
    try {
      await moveFile(folder, m.dst, m.src)
    } catch (err) {
      failed.push(`${m.dst} (${err instanceof Error ? err.message : String(err)})`)
    }
  }
  return failed
}

function withRollbackNote(err: unknown, failed: string[]): Error {
  const base = err instanceof Error ? err : new Error(String(err))
  if (!failed.length) return base
  return new Error(`${base.message} Some files could not be put back and stay where they are: ${failed.join('; ')}`)
}

/**
 * Moves the existing files among `rels` into a new trash folder and writes its manifest. If a move fails,
 * the ones already moved are put back and the error is thrown, so a delete is all or nothing. Files that do
 * not exist are skipped (a missing scene file can still be deleted from the outline).
 */
export async function moveToTrash(folder: string, rels: string[], label: string, outline?: TrashOutline, now = new Date(), opts: { opId?: string } = {}): Promise<TrashManifest> {
  const base = stampOf(now)
  let id = base
  for (let n = 2; await exists(folder, join(trashRoot(folder), id)); n++) id = `${base}-${n}`
  const dir = join(trashRoot(folder), id)
  await assertAppPath(folder, dir)
  const manifestPath = join(dir, 'manifest.json')
  const tmpDir = join(folder, '.rulz', 'tmp')
  const writeManifest = (m: TrashManifest): Promise<boolean> => writeBytesAtomic(folder, manifestPath, tmpDir, Buffer.from(JSON.stringify(m, null, 2), 'utf8'))
  const files: { from: string; to: string }[] = []
  const moved: { src: string; dst: string }[] = []
  try {
    const plan: { rel: string; src: string; to: string; dst: string }[] = []
    for (const rel of rels) {
      const src = join(folder, ...rel.split('/'))
      if (!(await exists(folder, src))) continue
      const to = `.rulz/trash/${id}/${rel}`
      plan.push({ rel, src, to, dst: join(folder, ...to.split('/')) })
    }
    const manifest: TrashManifest = {
      id,
      deletedAt: now.toISOString(),
      label,
      files: plan.map((x) => ({ from: x.rel, to: x.to })),
      ...(outline ? { outline } : {}),
      // In both manifest writes, the 'moving' one included: a crash mid-move must still be found by its opId.
      ...(opts.opId ? { opId: opts.opId } : {})
    }
    // The manifest goes first, so a crash in the middle of the moves leaves an item that can be listed and restored.
    await writeManifest({ ...manifest, status: 'moving' })
    for (const x of plan) {
      await moveFile(folder, x.src, x.dst)
      moved.push({ src: x.src, dst: x.dst })
      files.push({ from: x.rel, to: x.to })
    }
    await writeManifest(manifest)
    return manifest
  } catch (err) {
    const failed = await rollback(folder, moved)
    // Only a trash folder that holds no files any more loses its manifest.
    if (!failed.length && (await assertAppPath(folder, dir).then(() => true, () => false))) await fs.rm(join(dir, 'manifest.json'), { force: true }).catch(() => undefined)
    throw withRollbackNote(err, failed)
  }
}

/** Puts the moved files of a trashed set back; used when the outline write after a delete failed. */
export async function undoTrash(folder: string, manifest: TrashManifest): Promise<void> {
  const failed: string[] = []
  for (const f of manifest.files) {
    try {
      await moveFile(folder, join(folder, ...f.to.split('/')), join(folder, ...f.from.split('/')))
    } catch (err) {
      failed.push(`${f.from} (${err instanceof Error ? err.message : String(err)})`)
    }
  }
  if (failed.length) throw new Error(`Some deleted files could not be put back and stay in the trash: ${failed.join('; ')}`)
  await removeTrashFolder(folder, manifest.id)
}

/** After a restore whose outline write failed: moves the restored files back into their trash item. */
export async function returnToTrash(folder: string, manifest: TrashManifest): Promise<void> {
  const moved = manifest.files.map((f) => ({ src: join(folder, ...f.to.split('/')), dst: join(folder, ...f.from.split('/')) }))
  const failed = await rollback(folder, moved)
  if (failed.length) throw new Error(`Some restored files could not be moved back into the trash: ${failed.join('; ')}`)
}

export async function readManifest(folder: string, id: string): Promise<TrashManifest> {
  if (!/^[\w-]+$/.test(id)) throw new Error('That trash item does not exist.')
  await assertAppPath(folder, join(trashRoot(folder), id))
  try {
    const m = JSON.parse(await fs.readFile(join(trashRoot(folder), id, 'manifest.json'), 'utf8')) as TrashManifest
    if (!m || !Array.isArray(m.files)) throw new Error('bad manifest')
    // The folder name is the id; a manifest cannot claim another one.
    m.id = id
    return m
  } catch {
    throw new Error('That trash item does not exist or its manifest is unreadable.')
  }
}

/** Trash items, newest first. A folder with an unreadable manifest is skipped (its files stay). */
export async function listTrash(folder: string): Promise<NovelTrashItem[]> {
  await assertAppPath(folder, trashRoot(folder))
  let dirs: string[]
  try {
    dirs = (await fs.readdir(trashRoot(folder), { withFileTypes: true })).filter((e) => e.isDirectory()).map((e) => e.name)
  } catch {
    return []
  }
  const items: NovelTrashItem[] = []
  for (const id of dirs) {
    try {
      const m = await readManifest(folder, id)
      items.push({ id, deletedAt: m.deletedAt, label: m.status === 'moving' ? `${m.label} (interrupted)` : m.label, files: m.files.map((f) => f.from) })
    } catch {
      // not ours or damaged
    }
  }
  return items.sort((a, b) => (a.deletedAt < b.deletedAt ? 1 : a.deletedAt > b.deletedAt ? -1 : 0))
}

/**
 * S3: the trash item whose manifest carries `opId` (a guided entry Undo's trashId), with its status and the hash of
 * the trash copy of its first file (the deleted entry) when that copy exists. null when no manifest has it.
 */
export async function findTrashOp(folder: string, opId: string): Promise<NovelTrashOp | null> {
  if (typeof opId !== 'string' || !opId) return null
  await assertAppPath(folder, trashRoot(folder))
  let dirs: string[]
  try {
    dirs = (await fs.readdir(trashRoot(folder), { withFileTypes: true })).filter((e) => e.isDirectory()).map((e) => e.name)
  } catch {
    return null
  }
  for (const id of dirs) {
    let m: TrashManifest
    try {
      m = await readManifest(folder, id)
    } catch {
      continue
    }
    if (m.opId !== opId) continue
    let copyHash: string | null = null
    const first = m.files[0]
    if (first && typeof first.to === 'string') {
      try {
        const to = cleanRelPath(folder, first.to, '.rulz/trash/')
        if (to.toLowerCase().startsWith(`.rulz/trash/${id}/`.toLowerCase())) {
          const bytes = await readBytes(folder, join(folder, ...to.split('/')))
          copyHash = bytes ? sha256(bytes) : null
        }
      } catch {
        copyHash = null
      }
    }
    return { id, opId, status: m.status === 'moving' ? 'moving' : 'final', copyHash }
  }
  return null
}

/**
 * S3 (the entry Undo proof, docs/guided-writing-design.md 11.5): a manifest left 'moving' by a crash after its files
 * moved gets the same final write moveToTrash makes (the manifest without `status`). Nothing else changes.
 */
export async function finalizeTrashOp(folder: string, id: string): Promise<void> {
  const m = await readManifest(folder, id)
  if (m.status !== 'moving') return
  const { status: _moving, ...done } = m
  void _moving
  const path = join(trashRoot(folder), id, 'manifest.json')
  await assertAppPath(folder, path)
  const ok = await writeBytesAtomic(folder, path, join(folder, '.rulz', 'tmp'), Buffer.from(JSON.stringify(done, null, 2), 'utf8'))
  if (!ok) throw new Error('The trash item could not be finished.')
}

/** Moves the files of a trash item back. Refuses (moving nothing) if any target exists. */
export async function restoreFiles(folder: string, manifest: TrashManifest): Promise<void> {
  // A manifest is plain JSON on disk: its paths are untrusted. "to" must lie inside this item's own
  // folder; "from" must be a file the Writing page edits, or a journal under .rulz/unsaved.
  const pairs = manifest.files.flatMap((f) => {
    if (!f || typeof f.from !== 'string' || typeof f.to !== 'string') throw new Error('The trash item is damaged (bad file list).')
    const prefix = `.rulz/trash/${manifest.id}/`.toLowerCase()
    const to = cleanRelPath(folder, f.to, '.rulz/trash/')
    if (!to.toLowerCase().startsWith(prefix)) throw new Error('The trash item is damaged (a file points outside it).')
    // Inside the item, a second .rulz part is only the exact journal layout .rulz/unsaved/<name>.json, or (S3) a
    // guided scene file of exactly GUIDED_TRASH_PATH's form whose `from` is the same path.
    const inner = to.slice(prefix.length)
    const guided = GUIDED_TRASH_PATH.test(inner) && f.from === inner
    if (inner.split('/').some((seg) => seg.toLowerCase() === '.rulz') && !/^\.rulz\/unsaved\/[^/]+\.json$/i.test(inner) && !guided) {
      throw new Error('The trash item is damaged (a file points into the app folder).')
    }
    const from = guided ? cleanRelPath(folder, f.from, GUIDED_SCENES_PREFIX) : cleanRelPath(folder, f.from, '.rulz/unsaved/')
    if (!USER_PATH.test(from) && !/^\.rulz\/unsaved\/[^/]+\.json$/i.test(from) && !(guided && GUIDED_TRASH_PATH.test(from))) {
      throw new Error(`The trash item is damaged ("${f.from}" is not a restorable file).`)
    }
    return [{ from, to, src: join(folder, ...to.split('/')), dst: join(folder, ...from.split('/')) }]
  })
  // An item left by a crash during the moves lists every planned file; only those that arrived can come back.
  if (manifest.status === 'moving') {
    for (let i = pairs.length - 1; i >= 0; i--) if (!(await exists(folder, pairs[i].src))) pairs.splice(i, 1)
  }
  for (const p of pairs) {
    if (await exists(folder, p.dst)) throw new Error(`Cannot restore: "${p.from}" already exists. Rename or remove it first.`)
  }
  const moved: { src: string; dst: string }[] = []
  try {
    for (const p of pairs) {
      await moveFile(folder, p.src, p.dst)
      moved.push({ src: p.src, dst: p.dst })
    }
  } catch (err) {
    // rollback moves dst back to src, so the pairs are swapped here.
    const failed = await rollback(folder, moved.map((m) => ({ src: m.dst, dst: m.src })))
    throw withRollbackNote(err, failed)
  }
}

async function holdsFiles(d: string): Promise<boolean> {
  let entries
  try {
    entries = await fs.readdir(d, { withFileTypes: true })
  } catch {
    return false
  }
  for (const e of entries) {
    if (e.isDirectory() ? await holdsFiles(join(d, e.name)) : true) return true
  }
  return false
}

/**
 * Deletes the manifest and then every empty folder below the stamp folder; never removes a file. If any
 * file is still in the item (apart from the manifest) nothing is touched, so the item stays restorable.
 */
export async function removeTrashFolder(folder: string, id: string): Promise<void> {
  const dir = join(trashRoot(folder), id)
  await assertAppPath(folder, dir)
  const manifest = join(dir, 'manifest.json')
  const rest = (await fs.readdir(dir, { withFileTypes: true }).catch(() => [])).filter((e) => !(e.isFile() && e.name === 'manifest.json'))
  for (const e of rest) {
    if (!e.isDirectory() || (await holdsFiles(join(dir, e.name)))) return
  }
  await fs.rm(manifest, { force: true }).catch(() => undefined)
  const prune = async (d: string): Promise<void> => {
    let entries
    try {
      entries = await fs.readdir(d, { withFileTypes: true })
    } catch {
      return
    }
    for (const e of entries) if (e.isDirectory()) await prune(join(d, e.name))
    await fs.rmdir(d).catch(() => undefined)
  }
  await prune(dir)
}
