// Small JSON files of the likeness service: written atomically (temp file + rename). A file the app cannot read is moved
// to <name>.<time>.bad and never silently replaced; when even the move fails, writing to that file is refused.
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync, copyFileSync } from 'node:fs'
import { dirname } from 'node:path'

export function writeAtomicSync(file: string, data: string): void {
  mkdirSync(dirname(file), { recursive: true })
  const tmp = `${file}.tmp`
  for (let attempt = 0; ; attempt++) {
    try {
      writeFileSync(tmp, data)
      renameSync(tmp, file)
      return
    } catch (e) {
      rmSync(tmp, { force: true })
      // Windows can refuse a rename for a moment while a virus scanner holds the file
      if (attempt >= 2) throw e
    }
  }
}

const stamp = (): string => new Date().toISOString().replace(/[:.]/g, '-')

function freeName(file: string, ext: string): string {
  const base = `${file}.${stamp()}`
  let name = `${base}.${ext}`
  for (let n = 2; existsSync(name); n++) name = `${base}-${n}.${ext}`
  return name
}

/** Files that could not be kept safe (moved or copied aside): nothing may be written over them. */
const blocked = new Set<string>()

export function isBlocked(file: string): boolean {
  return blocked.has(file)
}

/** Moves an unreadable file aside. When that fails it copies it; when that fails too the file is blocked for writing. */
export function setAside(file: string): void {
  if (!existsSync(file)) return
  try {
    renameSync(file, freeName(file, 'bad'))
    blocked.delete(file)
    return
  } catch {
    // try a copy
  }
  try {
    copyFileSync(file, freeName(file, 'bad'))
    rmSync(file, { force: true })
    blocked.delete(file)
  } catch {
    blocked.add(file)
  }
}

/** Keeps a copy of a file (<name>.<time>.bad) and leaves the file where it is, so a later failure to write its
 *  replacement loses nothing. true when the copy was made. */
export function copyAside(file: string): boolean {
  try {
    copyFileSync(file, freeName(file, 'bad'))
    return true
  } catch {
    return false
  }
}

/** Reads and parses a JSON file. Missing = undefined. Unreadable or not JSON = set aside and undefined. */
export function readJsonFile(file: string): unknown {
  if (!existsSync(file)) return undefined
  try {
    return JSON.parse(readFileSync(file, 'utf8')) as unknown
  } catch {
    setAside(file)
    return undefined
  }
}

/** Writes a JSON file atomically; throws when the file is blocked (an unreadable original that could not be kept). */
export function writeJsonFile(file: string, value: unknown): void {
  if (blocked.has(file)) {
    // the next write tries to keep the old file again before it gives up
    setAside(file)
    if (blocked.has(file)) throw new Error('An unreadable file is in the way and could not be kept aside.')
  }
  writeAtomicSync(file, JSON.stringify(value))
}

export function removeFile(file: string): void {
  rmSync(file, { force: true })
}
