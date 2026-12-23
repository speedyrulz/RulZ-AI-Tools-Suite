// Saved looks and wildcard lists: <appDataDir>/looks.json and <appDataDir>/wildcards.json, next to prompt-sets.json.
// Written the way the likeness people are (src/main/likeness/files.ts: temp file + rename; an unreadable file is kept).
//
// An entry that cannot be used is never dropped quietly: the whole file is copied to <name>.<time>.bad first, and the
// entries that are fine are written back at once (not at the next save), so quitting without a save loses nothing. When
// that write fails, the original file stays in place and the good entries stay in memory. A save that fails to write
// changes nothing in memory and throws.
import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import { MAX_LOOKS, lookNameProblem, type Look, type LookInput } from '@shared/looks'
import { MAX_WILDCARD_LISTS, cleanLines, wildcardLinesProblem, wildcardNameProblem, type WildcardList } from '@shared/wildcards'
import { copyAside, readJsonFile, setAside, writeJsonFile } from '../likeness/files'
import { parseLook } from '../validate'

const isObj = (x: unknown): x is Record<string, unknown> => !!x && typeof x === 'object' && !Array.isArray(x)
const isNum = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x)
const ID_RE = /^[A-Za-z0-9._-]{1,120}$/

export interface NamedStore<T extends { id: string; name: string }, In> {
  list(): T[]
  /** Adds (no id, or an id that is not in the list) or replaces an entry; returns the list. */
  save(input: In): T[]
  remove(id: string): T[]
}

interface Spec<T extends { id: string; name: string }, In extends { id?: string; name: string }> {
  file: string
  /** The array's key in the file. */
  key: string
  /** A stored entry made fit for use, or null when it cannot be used. */
  read(x: unknown): T | null
  /** The entry a save makes (id and time known). */
  make(input: In, prev: T | undefined, id: string, now: number): T
  max: number
  maxMessage: string
  what: string
  prefix: string
  newId?: () => string
  now?: () => number
}

function createNamedStore<T extends { id: string; name: string }, In extends { id?: string; name: string }>(spec: Spec<T, In>): NamedStore<T, In> {
  const { file } = spec
  const now = spec.now ?? Date.now
  const newId = spec.newId ?? ((): string => `${spec.prefix}-${randomUUID()}`)
  let items: T[] = []
  /** The damaged file could not be copied aside: nothing may be written over it until a copy works. */
  let unsafe = false

  const raw = readJsonFile(file)
  if (raw !== undefined) {
    const list = isObj(raw) ? raw[spec.key] : undefined
    if (Array.isArray(list)) {
      const kept: T[] = []
      const ids = new Set<string>()
      for (const x of list) {
        const entry = spec.read(x)
        if (entry && !ids.has(entry.id)) {
          ids.add(entry.id)
          kept.push(entry)
        }
      }
      items = kept
      if (kept.length !== list.length) {
        if (copyAside(file)) {
          try {
            writeJsonFile(file, { version: 1, [spec.key]: kept })
          } catch (e) {
            // the original stays in place, and so does its copy; the entries that are fine work from memory
            console.warn(`RulZ Render: the good ${spec.what} could not be written back at once: ${e instanceof Error ? e.message : String(e)}`)
          }
        } else unsafe = true
      }
    } else setAside(file)
  }

  const write = (next: T[]): void => {
    if (unsafe) {
      if (!copyAside(file)) throw new Error(`The ${spec.what} file has an entry that cannot be read and could not be kept safe, so nothing was saved.`)
      unsafe = false
    }
    writeJsonFile(file, { version: 1, [spec.key]: next })
  }

  return {
    list: () => structuredClone(items),
    save(input) {
      const at = input.id !== undefined ? items.findIndex((x) => x.id === input.id) : -1
      const name = input.name.trim()
      if (items.some((x, i) => i !== at && x.name.toLowerCase() === name.toLowerCase())) {
        throw new Error(`There is already a ${spec.what} named "${name}". Choose another name.`)
      }
      if (at < 0 && items.length >= spec.max) throw new Error(spec.maxMessage)
      const entry = spec.make(input, at >= 0 ? items[at] : undefined, at >= 0 ? items[at].id : newId(), now())
      const next = at >= 0 ? items.map((x, i) => (i === at ? entry : x)) : [...items, entry]
      write(next)
      items = next
      return structuredClone(items)
    },
    remove(id) {
      if (!items.some((x) => x.id === id)) return structuredClone(items)
      const next = items.filter((x) => x.id !== id)
      write(next)
      items = next
      return structuredClone(items)
    }
  }
}

// ---- looks ------------------------------------------------------------------------------------------------------------------
function readLook(x: unknown): Look | null {
  if (!isObj(x) || typeof x.id !== 'string' || !ID_RE.test(x.id) || !isNum(x.createdAt) || !isNum(x.updatedAt)) return null
  try {
    const p = parseLook(x)
    return { id: x.id, name: p.name, createdAt: x.createdAt, updatedAt: x.updatedAt, settings: p.settings, before: p.before, after: p.after }
  } catch {
    return null
  }
}

export function createLooksStore(appDataDir: string, opts: { now?: () => number; newId?: () => string } = {}): NamedStore<Look, LookInput> {
  return createNamedStore<Look, LookInput>({
    file: join(appDataDir, 'looks.json'),
    key: 'looks',
    read: readLook,
    make: (input, prev, id, now) => {
      const problem = lookNameProblem(input.name)
      if (problem) throw new Error(problem)
      return {
        id,
        name: input.name.trim(),
        createdAt: prev?.createdAt ?? now,
        updatedAt: now,
        settings: structuredClone(input.settings),
        before: input.before,
        after: input.after
      }
    },
    max: MAX_LOOKS,
    maxMessage: `RulZ Render keeps up to ${MAX_LOOKS} looks. Remove one first.`,
    what: 'look',
    prefix: 'look',
    ...opts
  })
}

// ---- wildcard lists ---------------------------------------------------------------------------------------------------------
function readList(x: unknown): WildcardList | null {
  if (!isObj(x) || typeof x.id !== 'string' || !ID_RE.test(x.id) || typeof x.name !== 'string' || !Array.isArray(x.lines)) return null
  if (!x.lines.every((l) => typeof l === 'string')) return null
  const lines = cleanLines(x.lines as string[])
  if (wildcardNameProblem(x.name) || wildcardLinesProblem(lines)) return null
  return { id: x.id, name: x.name, lines }
}

export function createWildcardStore(
  appDataDir: string,
  opts: { newId?: () => string } = {}
): NamedStore<WildcardList, { id?: string; name: string; lines: string[] }> {
  return createNamedStore<WildcardList, { id?: string; name: string; lines: string[] }>({
    file: join(appDataDir, 'wildcards.json'),
    key: 'lists',
    read: readList,
    make: (input, _prev, id) => {
      const name = input.name.trim()
      const problem = wildcardNameProblem(name) ?? wildcardLinesProblem(input.lines)
      if (problem) throw new Error(problem)
      return { id, name, lines: cleanLines(input.lines) }
    },
    max: MAX_WILDCARD_LISTS,
    maxMessage: `RulZ Render keeps up to ${MAX_WILDCARD_LISTS} wildcard lists. Remove one first.`,
    what: 'wildcard list',
    prefix: 'wc',
    ...opts
  })
}
