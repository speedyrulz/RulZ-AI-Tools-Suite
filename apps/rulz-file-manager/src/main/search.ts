// Search by name in a folder and everything below it.
import type { Dirent } from 'node:fs'
import { SEARCH_LIMIT, type Entry, type SearchBatch } from '@shared/types'
import type { FileSystem } from './fileSystem'
import type { HiddenNames } from './hidden'
import { readEntry } from './listing'
import { childOf } from './paths'

const BATCH_MS = 100
/** Folders with results whose rows are being read at the same time. */
const READING = 4

/** Text anywhere in the name; with * or ? the whole name must fit. Never looks at capitals. */
export function nameMatcher(query: string): ((name: string) => boolean) | null {
  const text = query.trim()
  if (text === '') return null
  if (!/[*?]/.test(text)) {
    const needle = text.toLowerCase()
    return (name) => name.toLowerCase().includes(needle)
  }
  // one step at a time instead of a regular expression, which could take ages with many stars
  const pattern = [...text.replace(/\*+/g, '*').toLowerCase()]
  return (name) => {
    const chars = [...name.toLowerCase()]
    let p = 0
    let star = -1
    let from = 0
    let i = 0
    while (i < chars.length) {
      if (p < pattern.length && (pattern[p] === '?' || (pattern[p] !== '*' && pattern[p] === chars[i]))) {
        p++
        i++
      } else if (p < pattern.length && pattern[p] === '*') {
        star = p++
        from = i
      } else if (star >= 0) {
        p = star + 1
        i = ++from
      } else return false
    }
    while (pattern[p] === '*') p++
    return p === pattern.length
  }
}

export interface SearchDeps {
  fs: FileSystem
  hiddenNames: HiddenNames
  limit?: number
  now?: () => number
}

/** Sends batches until the search ends; after `signal` is aborted nothing more is sent. */
export async function search(
  deps: SearchDeps,
  request: { id: string; folder: string; query: string },
  signal: AbortSignal,
  send: (batch: SearchBatch) => void
): Promise<void> {
  const { fs } = deps
  const now = deps.now ?? Date.now
  const limit = deps.limit ?? SEARCH_LIMIT
  const matches = nameMatcher(request.query)
  let ready: Entry[] = []
  let found = 0
  let skippedFolders = 0
  let limited = false
  let sent = now()

  const flush = (finished: boolean): void => {
    if (signal.aborted) return
    send({ id: request.id, entries: ready, finished, limited, skippedFolders })
    ready = []
    sent = now()
  }

  const reading = new Set<Promise<void>>()
  const readRows = async (folder: string, dirents: Dirent[]): Promise<void> => {
    const hidden = await deps.hiddenNames(folder)
    for (const d of dirents) {
      if (signal.aborted) return
      ready.push(await readEntry(fs, folder, d, hidden.has(d.name)))
      if (now() - sent >= BATCH_MS) flush(false)
    }
  }

  let level: string[] = matches ? [request.folder] : []
  let rootDev: bigint | undefined
  // level by level: what is near comes first
  while (level.length > 0 && !signal.aborted && !limited) {
    const below: string[] = []
    for (const folder of level) {
      if (signal.aborted || limited) break
      let dirents: Dirent[]
      try {
        const isRoot = rootDev === undefined
        const st = await (isRoot ? fs.stat(folder) : fs.lstat(folder))
        rootDev ??= st.dev
        // rule 6: never through a link, nor into another drive that is mounted here
        if (st.isSymbolicLink() || st.dev !== rootDev) continue
        dirents = await fs.readdir(folder)
      } catch {
        skippedFolders++
        continue
      }
      const hits: Dirent[] = []
      for (const d of dirents) {
        if (d.isDirectory()) below.push(childOf(folder, d.name))
        if (limited || !matches!(d.name)) continue
        if (found === limit) limited = true
        else {
          found++
          hits.push(d)
        }
      }
      if (hits.length > 0) {
        const job: Promise<void> = readRows(folder, hits).finally(() => reading.delete(job))
        reading.add(job)
        if (reading.size >= READING) await Promise.race(reading)
      }
      if (now() - sent >= BATCH_MS) flush(false)
    }
    level = below
  }
  await Promise.all(reading)
  flush(true)
}

/** One search per window: a new one ends the one before. */
export class Searches {
  private readonly running = new Map<number, AbortController>()

  constructor(
    private readonly deps: SearchDeps,
    private readonly send: (owner: number, batch: SearchBatch) => void
  ) {}

  start(owner: number, id: string, folder: string, query: string): void {
    this.stop(owner)
    const stop = new AbortController()
    this.running.set(owner, stop)
    void search(this.deps, { id, folder, query }, stop.signal, (batch) => this.send(owner, batch))
      .catch((e) => {
        console.error('RulZ File Manager: the search failed:', e)
        if (!stop.signal.aborted) this.send(owner, { id, entries: [], finished: true, limited: false, skippedFolders: 1 })
      })
      .finally(() => {
        if (this.running.get(owner) === stop) this.running.delete(owner)
      })
  }

  stop(owner: number): void {
    this.running.get(owner)?.abort()
    this.running.delete(owner)
  }
}
