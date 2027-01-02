import { promises as fs } from 'node:fs'
import { dirname } from 'node:path'

const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

/** Windows briefly locks files (antivirus, indexer, backup); these errors are worth a retry. */
const TRANSIENT = new Set(['EBUSY', 'EPERM', 'EACCES', 'EAGAIN', 'EMFILE', 'ENFILE'])

/** Suffix for a file that no longer parses, e.g. "settings.json.corrupt-20261107T161900". */
export function corruptName(path: string, now = new Date()): string {
  return `${path}.corrupt-${now.toISOString().replace(/[-:]/g, '').replace(/\..*$/, '')}`
}

/**
 * Reads a JSON file. A missing file gives `fallback`. A file that doesn't parse is moved aside
 * (see corruptName) so the next write can't destroy it, and also gives `fallback`. A file that
 * exists but can't be read (still locked after a few retries, or no permission) throws: returning
 * the fallback there would let the caller overwrite the real data with defaults.
 * A damaged file is reported to `onDamaged` and to the listeners of onDamagedFile, so the user can be told.
 */
export async function readJson<T>(path: string, fallback: T, onDamaged?: (file: DamagedFile) => void): Promise<T> {
  let text: string
  for (let attempt = 0; ; attempt++) {
    try {
      text = await fs.readFile(path, 'utf8')
      break
    } catch (err) {
      const code = (err as NodeJS.ErrnoException).code
      if (code === 'ENOENT' || code === 'ENOTDIR') return fallback
      if (!TRANSIENT.has(code ?? '') || attempt >= 5) throw err
      await sleep(50 * (attempt + 1))
    }
  }
  try {
    return JSON.parse(text.replace(/^﻿/, '')) as T
  } catch {
    const file = await setAside(path)
    onDamaged?.(file)
    damaged.push(file)
    for (const fn of damagedListeners) fn(file)
    return fallback
  }
}

/** A JSON file that no longer parsed. `keptAs` is the copy, null when none could be made. */
export interface DamagedFile {
  path: string
  keptAs: string | null
}

const damaged: DamagedFile[] = []
const damagedListeners = new Set<(file: DamagedFile) => void>()

/** The damaged files found since the app started: most are found before a window can show a message. */
export function damagedFiles(): readonly DamagedFile[] {
  return damaged
}

export function onDamagedFile(fn: (file: DamagedFile) => void): () => void {
  damagedListeners.add(fn)
  return () => damagedListeners.delete(fn)
}

async function setAside(path: string): Promise<DamagedFile> {
  const target = corruptName(path)
  let kept = true
  try {
    await fs.rename(path, target)
  } catch {
    // Renaming fails while another process holds the file open; a copy still keeps the data.
    await fs.copyFile(path, target).catch((err) => {
      kept = false
      console.error(`Could not keep a copy of unreadable ${path}:`, err)
    })
  }
  console.warn(`${path} was not valid JSON; ${kept ? `kept it as ${target}` : 'no copy could be kept'} and used defaults.`)
  return { path, keptAs: kept ? target : null }
}

const writeQueues = new Map<string, Promise<void>>()

/**
 * Writes JSON via a temp file + rename so a crash never leaves a half-written file.
 * Writes to the same path are serialized. `compact` leaves the indentation out, for data that is mostly small numbers.
 */
export function writeJsonAtomic(path: string, data: unknown, compact = false): Promise<void> {
  const previous = writeQueues.get(path) ?? Promise.resolve()
  const next = previous.catch(() => undefined).then(() => doWrite(path, data, compact))
  writeQueues.set(path, next)
  // Handles the rejection on this branch only; the caller still gets it through `next`.
  const cleanup = (): void => {
    if (writeQueues.get(path) === next) writeQueues.delete(path)
  }
  void next.then(cleanup, cleanup)
  return next
}

async function doWrite(path: string, data: unknown, compact: boolean): Promise<void> {
  await fs.mkdir(dirname(path), { recursive: true })
  await writeTextAtomic(path, compact ? JSON.stringify(data) : JSON.stringify(data, null, 2))
}

/**
 * Writes text via a temp file + rename, retrying the rename while Windows locks the target. The
 * caller serializes writes to one path (the temp name is per process, not per call).
 */
export async function writeTextAtomic(path: string, text: string): Promise<void> {
  const tmp = `${path}.${process.pid}.tmp`
  const fh = await fs.open(tmp, 'w')
  try {
    await fh.writeFile(text, 'utf8')
    // Without this a power cut can leave the renamed file empty: the rename reaches the disk
    // before the data does.
    await fh.sync()
  } finally {
    await fh.close()
  }
  // Windows can briefly lock the target (antivirus, indexer); retry a few times.
  for (let attempt = 0; ; attempt++) {
    try {
      await fs.rename(tmp, path)
      return
    } catch (err) {
      if (attempt >= 5) {
        await fs.rm(tmp, { force: true }).catch(() => undefined)
        throw err
      }
      await sleep(50 * (attempt + 1))
    }
  }
}
