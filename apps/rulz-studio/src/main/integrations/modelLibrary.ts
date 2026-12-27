// Trigger words from RulZ Model Library's index (%APPDATA%\RulZ-Model-Library\index.sqlite), read-only.
// Model Library keeps no schema version number; this checks that the tables and columns it reads are there, and gives
// nothing for anything else (missing file, other layout, locked database): never an error.
import { existsSync } from 'node:fs'
import { join, win32 } from 'node:path'
import { DatabaseSync } from 'node:sqlite'

export function modelLibraryIndexPath(appData: string): string {
  return join(appData, 'RulZ-Model-Library', 'index.sqlite')
}

/** Splits "a, b" or "a; b" into words; drops empties and duplicates. */
export function splitTriggerWords(text: string): string[] {
  const out: string[] = []
  for (const w of text.split(/[,;\n]/)) {
    const t = w.trim()
    if (t && t.length <= 80 && !out.includes(t)) out.push(t)
  }
  return out
}

function columns(db: DatabaseSync, table: string): Set<string> {
  const rows = db.prepare(`PRAGMA table_info(${table})`).all() as { name: string }[]
  return new Set(rows.map((r) => r.name))
}

function jsonObject(text: unknown): Record<string, unknown> {
  if (typeof text !== 'string') return {}
  try {
    const v: unknown = JSON.parse(text)
    return v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {}
  } catch {
    return {}
  }
}

export interface ModelLibraryQuery {
  /** Absolute Linux path of the file in WSL (`<wslComfyRoot>/models/loras/<file>`). */
  linuxPath?: string
  /** Windows path of the file in a Windows ComfyUI folder (`<comfyRoot>\models\loras\<file>`). Model Library stores
   *  these as side 'win' with the path as its scan wrote it: backslashes, the case the folder was added with, so the
   *  match here ignores case. */
  winPath?: string
  /** SHA-256 of the whole file, when known. */
  sha256?: string
}

/** Without case for ASCII letters only, as SQLite's NOCASE compares. */
const foldCase = (s: string): string => s.replace(/[A-Z]+/g, (m) => m.toLowerCase())
/** normpath-like: backslashes, no doubled or closing separators. */
const cleanWinPath = (path: string): string => win32.normalize(path).replace(/[\\/]+$/, '')

type FileRow = { sha256?: unknown; run?: unknown } | undefined

/** Finds the row of a file by its path. For many files the paths are read once, as the index has no order by path. */
function pathFinder(db: DatabaseSync, many: boolean): (side: 'wsl' | 'win', path: string) => FileRow {
  if (!many) {
    return (side, path) =>
      db.prepare(`SELECT sha256, run FROM files WHERE side = ? AND path = ?${side === 'win' ? ' COLLATE NOCASE' : ''}`).get(side, path) as FileRow
  }
  const ids = new Map<string, number>()
  const keyOf = (side: string, path: string): string => `${side}|${side === 'win' ? foldCase(path) : path}`
  for (const r of db.prepare("SELECT rowid AS id, side, path FROM files WHERE side IN ('wsl', 'win')").iterate() as Iterable<{ id: number; side: string; path: unknown }>) {
    if (typeof r.path !== 'string') continue
    const key = keyOf(r.side, r.path)
    if (!ids.has(key)) ids.set(key, r.id)
  }
  const row = db.prepare('SELECT sha256, run FROM files WHERE rowid = ?')
  return (side, path) => {
    const id = ids.get(keyOf(side, path))
    return id === undefined ? undefined : (row.get(id) as FileRow)
  }
}

/** Trigger words for each LoRA, in the order asked: the linked RulZ Trainer run's `trigger_word`, else Civitai's
 *  `trained_words`. The index is opened once. */
export function readModelLibraryTriggersOf(indexPath: string, queries: ModelLibraryQuery[]): string[][] {
  const none = (): string[][] => queries.map(() => [])
  if (!existsSync(indexPath)) return none()
  let db: DatabaseSync | undefined
  try {
    db = new DatabaseSync(indexPath, { readOnly: true })
    db.exec('PRAGMA busy_timeout = 1000')
    const files = columns(db, 'files')
    for (const c of ['path', 'side', 'sha256', 'run']) if (!files.has(c)) return none()
    const byPath = pathFinder(db, queries.length > 1)
    const bySha = db.prepare('SELECT sha256, run FROM files WHERE sha256 = ?')
    const civ = columns(db, 'civitai')
    const civitai = civ.has('sha256') && civ.has('json') ? db.prepare('SELECT json FROM civitai WHERE sha256 = ?') : undefined
    return queries.map((q) => {
      let row: FileRow
      if (q.linuxPath) row = byPath('wsl', q.linuxPath)
      if (!row && q.winPath) row = byPath('win', cleanWinPath(q.winPath))
      if (!row && q.sha256) row = bySha.get(q.sha256.toLowerCase()) as FileRow
      if (!row) return []
      const runWord = jsonObject(row.run).trigger_word
      const fromRun = typeof runWord === 'string' ? splitTriggerWords(runWord) : []
      if (fromRun.length > 0) return fromRun
      const sha = typeof row.sha256 === 'string' ? row.sha256 : q.sha256
      if (!sha || !civitai) return []
      const c = civitai.get(sha) as { json?: unknown } | undefined
      const words = jsonObject(c?.json).trained_words
      return Array.isArray(words) ? words.filter((w): w is string => typeof w === 'string').flatMap(splitTriggerWords) : []
    })
  } catch {
    return none()
  } finally {
    try {
      db?.close()
    } catch {
      /* already closed */
    }
  }
}

/** Trigger words for one LoRA. */
export function readModelLibraryTriggers(indexPath: string, q: ModelLibraryQuery): string[] {
  return readModelLibraryTriggersOf(indexPath, [q])[0]
}
