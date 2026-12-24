// The reference photos chosen last, kept in the app's data folder (<app data>\likeness\photos.json). Only the paths are
// kept: the photos stay where they are. The list is checked when it is read, and its paths only ever come from the main
// process's own file dialog.
import { mkdir, readFile, stat, writeFile } from 'node:fs/promises'
import { basename, extname, isAbsolute, join } from 'node:path'
import { MAX_PHOTOS, PHOTO_EXTENSIONS, type LikenessPhoto } from '@shared/likeness'
import { renameWithRetry } from '../win/retry'
import type { UsedPhoto } from './store'

export const PHOTOS_VERSION = 1

export function photoPathOk(p: unknown): p is string {
  return typeof p === 'string' && p.length <= 4096 && !p.includes('\0') && isAbsolute(p) && PHOTO_EXTENSIONS.includes(extname(p).slice(1).toLowerCase())
}

const clean = (list: unknown[]): string[] => [...new Set(list.filter(photoPathOk))].slice(0, MAX_PHOTOS)

/** The photos that are there, by name, size and modified time. */
export async function photoStamps(paths: string[]): Promise<UsedPhoto[]> {
  const out = await Promise.all(
    paths.map(async (path): Promise<UsedPhoto | null> => {
      try {
        const s = await stat(path)
        return s.isFile() ? { name: basename(path), size: s.size, mtimeMs: Math.floor(s.mtimeMs) } : null
      } catch {
        return null
      }
    })
  )
  return out.filter((x): x is UsedPhoto => x !== null)
}

/** Whether the chosen photos are the ones that were used, in any order. `gone`: the names of the chosen ones that are not
 *  there now (moved, or on a drive that is not connected). The choice did not change because of those. */
export function samePhotos(used: UsedPhoto[], here: UsedPhoto[], gone: string[]): boolean {
  const has = (list: UsedPhoto[], p: UsedPhoto): boolean => list.some((q) => q.name === p.name && q.size === p.size && q.mtimeMs === p.mtimeMs)
  return here.every((p) => has(used, p)) && used.every((p) => has(here, p) || gone.includes(p.name))
}

export class PhotoList {
  private seq = 0
  /** Set once the list was read or chosen: a choice still works when the file cannot be written. */
  private list: string[] | null = null

  constructor(private readonly dir: string) {}

  private path(): string {
    return join(this.dir, 'photos.json')
  }

  private async load(): Promise<{ photos: string[]; newer: boolean }> {
    try {
      const raw = JSON.parse((await readFile(this.path(), 'utf8')).replace(/^﻿/, '')) as { version?: unknown; photos?: unknown } | null
      if (typeof raw?.version === 'number' && raw.version > PHOTOS_VERSION) return { photos: [], newer: true }
      return { photos: raw?.version === PHOTOS_VERSION && Array.isArray(raw.photos) ? clean(raw.photos) : [], newer: false }
    } catch {
      return { photos: [], newer: false } // none yet, or damaged
    }
  }

  async get(): Promise<string[]> {
    this.list ??= (await this.load()).photos
    return [...this.list]
  }

  async set(paths: string[]): Promise<void> {
    this.list = clean(paths)
    // A newer app's list is left as it is: this choice then lasts until the app is closed.
    if ((await this.load()).newer) return
    try {
      await mkdir(this.dir, { recursive: true })
      const tmp = `${this.path()}.${++this.seq}.tmp`
      await writeFile(tmp, `${JSON.stringify({ version: PHOTOS_VERSION, photos: this.list }, null, 2)}\n`, 'utf8')
      await renameWithRetry(tmp, this.path())
    } catch (e) {
      // The code only: the message would name the files.
      console.warn('The list of reference photos could not be saved:', (e as NodeJS.ErrnoException).code ?? 'unknown error')
    }
  }

  /** The list with what is still there. */
  async photos(): Promise<LikenessPhoto[]> {
    return Promise.all(
      (await this.get()).map(async (path) => ({
        path,
        name: basename(path),
        missing: !(await stat(path).then(
          (s) => s.isFile(),
          () => false
        ))
      }))
    )
  }
}
