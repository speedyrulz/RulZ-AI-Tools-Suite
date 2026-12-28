// The few file system calls the app uses, as one object, so that tests can make any of them fail.
// index.ts passes Electron's `original-fs`: the patched `fs` would show an .asar file as a folder.
// Node opens every absolute path with the \\?\ prefix, so names over 260 characters and names that end with a dot work.
import * as nodeFs from 'node:fs'
import type { BigIntStats, Dirent } from 'node:fs'
import type { FileHandle } from 'node:fs/promises'

export type Stats = BigIntStats

export interface FileSystem {
  lstat(path: string): Promise<Stats>
  stat(path: string): Promise<Stats>
  readdir(path: string): Promise<Dirent[]>
  realpath(path: string): Promise<string>
  /** Plain mkdir: fails with EEXIST when the name is taken. */
  mkdir(path: string): Promise<void>
  rmdir(path: string): Promise<void>
  unlink(path: string): Promise<void>
  /** Replaces an existing file silently: look the target up first. */
  rename(from: string, to: string): Promise<void>
  /** Fails with EEXIST when the name is taken. */
  link(from: string, to: string): Promise<void>
  /** Copies one file; fails with EEXIST when the name is taken. */
  copyFile(from: string, to: string): Promise<void>
  open(path: string, flags: string): Promise<FileHandle>
  chmod(path: string, mode: number): Promise<void>
  /** Seconds since 1970. */
  utimes(path: string, accessed: number, modified: number): Promise<void>
  readFile(path: string): Promise<Buffer>
  writeFile(path: string, data: Uint8Array): Promise<void>
  /** The size of the drive that a path is on, and what is free on it for this user, in bytes. */
  space(path: string): Promise<{ total: number; free: number }>
}

export function nodeFileSystem(fs: typeof nodeFs = nodeFs): FileSystem {
  const p = fs.promises
  return {
    lstat: (path) => p.lstat(path, { bigint: true }),
    stat: (path) => p.stat(path, { bigint: true }),
    readdir: (path) => p.readdir(path, { withFileTypes: true }),
    realpath: (path) => p.realpath(path),
    mkdir: (path) => p.mkdir(path),
    rmdir: (path) => p.rmdir(path),
    unlink: (path) => p.unlink(path),
    rename: (from, to) => p.rename(from, to),
    link: (from, to) => p.link(from, to),
    copyFile: (from, to) => p.copyFile(from, to, fs.constants.COPYFILE_EXCL),
    open: (path, flags) => p.open(path, flags),
    chmod: (path, mode) => p.chmod(path, mode),
    utimes: (path, accessed, modified) => p.utimes(path, accessed, modified),
    readFile: (path) => p.readFile(path),
    writeFile: (path, data) => p.writeFile(path, data),
    space: async (path) => {
      const s = await p.statfs(path, { bigint: true })
      return { total: Number(s.blocks * s.bsize), free: Number(s.bavail * s.bsize) }
    }
  }
}

/** What is at a path, without following a link; null only when nothing is there. Any other trouble is thrown. */
export async function lookUp(fs: FileSystem, path: string): Promise<Stats | null> {
  try {
    return await fs.lstat(path)
  } catch (e) {
    if (errorCode(e) === 'ENOENT') return null
    throw e
  }
}

export function errorCode(e: unknown): string {
  const code = e && typeof e === 'object' ? (e as { code?: unknown }).code : undefined
  return typeof code === 'string' ? code : ''
}

/** Runs `work` over the items, at most `limit` at a time; the answers keep the order. */
export async function pooled<T, R>(items: readonly T[], limit: number, work: (item: T) => Promise<R>): Promise<R[]> {
  const out = new Array<R>(items.length)
  let next = 0
  const lane = async (): Promise<void> => {
    while (next < items.length) {
      const i = next++
      out[i] = await work(items[i])
    }
  }
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, lane))
  return out
}
