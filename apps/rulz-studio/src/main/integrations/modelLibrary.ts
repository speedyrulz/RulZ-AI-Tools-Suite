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

/** Trigger words for one LoRA: the linked RulZ Trainer run's `trigger_word`, else Civitai's `trained_words`. */
export function readModelLibraryTriggers(indexPath: string, q: ModelLibraryQuery): string[] {
  if (!existsSync(indexPath)) return []
  let db: DatabaseSync | undefined
  try {
    db = new DatabaseSync(indexPath, { readOnly: true })
    db.exec('PRAGMA busy_timeout = 1000')
    const files = columns(db, 'files')
    for (const c of ['path', 'side', 'sha256', 'run']) if (!files.has(c)) return []
    let row: { sha256?: unknown; run?: unknown } | undefined
    if (q.linuxPath) {
      row = db.prepare("SELECT sha256, run FROM files WHERE side = 'wsl' AND path = ?").get(q.linuxPath) as typeof row
    }
    if (!row && q.winPath) {
      // normpath-like (backslashes, no doubled or closing separators), then compared without case (ASCII, as SQLite does)
      const path = win32.normalize(q.winPath).replace(/[\\/]+$/, '')
      row = db.prepare("SELECT sha256, run FROM files WHERE side = 'win' AND path = ? COLLATE NOCASE").get(path) as typeof row
    }
    if (!row && q.sha256) {
      row = db.prepare('SELECT sha256, run FROM files WHERE sha256 = ?').get(q.sha256.toLowerCase()) as typeof row
    }
    if (!row) return []
    const runWord = jsonObject(row.run).trigger_word
    const fromRun = typeof runWord === 'string' ? splitTriggerWords(runWord) : []
    if (fromRun.length > 0) return fromRun
    const sha = typeof row.sha256 === 'string' ? row.sha256 : q.sha256
    if (!sha) return []
    const civ = columns(db, 'civitai')
    if (!civ.has('sha256') || !civ.has('json')) return []
    const c = db.prepare('SELECT json FROM civitai WHERE sha256 = ?').get(sha) as { json?: unknown } | undefined
    const words = jsonObject(c?.json).trained_words
    return Array.isArray(words) ? words.filter((w): w is string => typeof w === 'string').flatMap(splitTriggerWords) : []
  } catch {
    return []
  } finally {
    try {
      db?.close()
    } catch {
      /* already closed */
    }
  }
}
