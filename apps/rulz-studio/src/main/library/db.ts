// The library index: a node:sqlite file that can always be rebuilt from the settings files next to the pictures.
import { existsSync, mkdirSync, rmSync } from 'node:fs'
import { dirname } from 'node:path'
import { DatabaseSync, type StatementSync } from 'node:sqlite'
import type { GalleryQuery } from '@shared/gallery'
import type { LibraryItem, LibraryPage } from '@shared/types'
import { WORKFLOW_RECIPE_ID } from '@shared/workflows'

export const SCHEMA_VERSION = 2
const DEFAULT_LIMIT = 200

const SCHEMA = `
CREATE TABLE schema_version (version INTEGER NOT NULL);
CREATE TABLE items (
  id TEXT PRIMARY KEY,
  job_id TEXT NOT NULL,
  batch_id TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  family TEXT NOT NULL,
  recipe_id TEXT NOT NULL,
  prompt_lc TEXT NOT NULL,
  loras_lc TEXT NOT NULL,
  models_lc TEXT NOT NULL,
  rating INTEGER NOT NULL,
  sidecar TEXT NOT NULL,
  json TEXT NOT NULL,
  kind TEXT NOT NULL DEFAULT 'image',
  test_id TEXT NOT NULL DEFAULT ''
);
CREATE INDEX idx_items_created ON items(created_at);
CREATE INDEX idx_items_job ON items(job_id);
CREATE INDEX idx_items_test ON items(test_id);
CREATE TABLE tags (
  id TEXT NOT NULL,
  tag TEXT NOT NULL,
  tag_lc TEXT NOT NULL,
  PRIMARY KEY (id, tag_lc)
);
CREATE INDEX idx_tags_lc ON tags(tag_lc);
`

/** Indexes that came later than the schema. An index file without them is still good, so the version stays the same: a new
 *  one would read the whole library again, and an older RulZ Render could not go on with the file. Without them the
 *  filters and orders below read every row, its long json included. */
const LATER_INDEXES = `
CREATE INDEX IF NOT EXISTS idx_items_kind ON items(kind, created_at, id);
CREATE INDEX IF NOT EXISTS idx_items_family ON items(family, created_at, id);
CREATE INDEX IF NOT EXISTS idx_items_rating ON items(rating, created_at, id);
CREATE INDEX IF NOT EXISTS idx_items_batch ON items(batch_id);
`

/** A row here means the index was made empty and has not yet been filled from a readable library folder. */
const PENDING_SCAN = `CREATE TABLE IF NOT EXISTS scan_pending (x INTEGER NOT NULL); INSERT INTO scan_pending (x) VALUES (1);`

type Row = Record<string, unknown>

function removeDbFiles(path: string): void {
  for (const suffix of ['', '-wal', '-shm', '-journal']) rmSync(path + suffix, { force: true })
}

function openChecked(path: string): DatabaseSync {
  const db = new DatabaseSync(path)
  try {
    const v = db.prepare('SELECT version FROM schema_version').get() as Row | undefined
    if (!v || v.version !== SCHEMA_VERSION) throw new Error('another schema version')
    const check = db.prepare('PRAGMA quick_check').get() as Row | undefined
    if (!check || Object.values(check)[0] !== 'ok') throw new Error('damaged')
    db.prepare('SELECT count(*) AS c FROM items').get()
    db.prepare('SELECT count(*) AS c FROM tags').get()
    db.prepare('SELECT kind, test_id FROM items LIMIT 1').get()
    return db
  } catch (e) {
    db.close()
    throw e
  }
}

function itemRow(item: LibraryItem): unknown[] {
  const s = item.settings
  return [
    item.id,
    item.jobId,
    item.batchId,
    item.createdAt,
    String(item.family),
    s.recipeId,
    `${String(s.values.prompt ?? '')}\n${item.sentPrompt}`.toLowerCase(),
    s.loras.map((l) => l.file).join('\n').toLowerCase(),
    Object.values(s.models).join('\n').toLowerCase(),
    item.rating,
    item.sidecar,
    JSON.stringify(item),
    item.kind === 'grid' ? 'grid' : item.kind === 'video' ? 'video' : 'image',
    item.testId ?? ''
  ]
}

function likeEscape(s: string): string {
  return s.replace(/[\\%_]/g, (c) => `\\${c}`)
}

export class LibraryIndex {
  /** Kept ready: while a LoRA test runs, each job notice asks for every finished picture of it. */
  private readonly oneItem: StatementSync
  private readonly anyItem: StatementSync

  private constructor(
    private db: DatabaseSync,
    /** true when the index is empty and must be rebuilt from the settings files: the file was missing, damaged or of
     *  another version, and no rebuild from a readable library folder has finished since (see markScanned). */
    readonly fresh: boolean
  ) {
    try {
      db.exec(LATER_INDEXES)
    } catch (e) {
      // a full disk, say: the queries are only slower without them, and the next start tries again
      console.warn(`RulZ Render: could not add indexes to the library index: ${e instanceof Error ? e.message : String(e)}`)
    }
    this.oneItem = db.prepare('SELECT json FROM items WHERE id = ?')
    this.anyItem = db.prepare('SELECT 1 AS x FROM items WHERE id = ?')
  }

  static open(path: string): LibraryIndex {
    mkdirSync(dirname(path), { recursive: true })
    if (existsSync(path)) {
      try {
        const db = openChecked(path)
        return new LibraryIndex(db, LibraryIndex.pendingScan(db))
      } catch {
        // fall through: start a new index
      }
    }
    removeDbFiles(path)
    const db = new DatabaseSync(path)
    db.exec(SCHEMA)
    db.prepare('INSERT INTO schema_version (version) VALUES (?)').run(SCHEMA_VERSION)
    db.exec(PENDING_SCAN)
    return new LibraryIndex(db, true)
  }

  private static pendingScan(db: DatabaseSync): boolean {
    const t = db.prepare("SELECT 1 AS x FROM sqlite_master WHERE type = 'table' AND name = 'scan_pending'").get()
    if (t === undefined) return false
    return db.prepare('SELECT 1 AS x FROM scan_pending LIMIT 1').get() !== undefined
  }

  isPending(): boolean {
    return LibraryIndex.pendingScan(this.db)
  }

  /** A rebuild begins to change the index. If the app ends before markScanned, the next start fills it again: it would
   *  otherwise keep a mix of the old library folder and the new one. */
  markPending(): void {
    this.db.exec(PENDING_SCAN)
  }

  /** Called once the index has been filled from a readable library folder: from now on it counts as current. */
  markScanned(): void {
    try {
      this.db.exec('DELETE FROM scan_pending')
    } catch {
      // an index made before this table existed has nothing to clear
    }
  }

  close(): void {
    try {
      this.db.close()
    } catch {
      // already closed
    }
  }

  private tx(fn: () => void): void {
    this.db.exec('BEGIN')
    try {
      fn()
      this.db.exec('COMMIT')
    } catch (e) {
      this.db.exec('ROLLBACK')
      throw e
    }
  }

  /** Inside tx(). The statements are prepared once for all items: a rebuild writes tens of thousands. */
  private putAll(items: LibraryItem[]): void {
    const row = this.db.prepare(
      `INSERT OR REPLACE INTO items (id, job_id, batch_id, created_at, family, recipe_id, prompt_lc, loras_lc,
        models_lc, rating, sidecar, json, kind, test_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    )
    const untag = this.db.prepare('DELETE FROM tags WHERE id = ?')
    const tag = this.db.prepare('INSERT OR IGNORE INTO tags (id, tag, tag_lc) VALUES (?, ?, ?)')
    for (const item of items) {
      row.run(...(itemRow(item) as never[]))
      untag.run(item.id)
      for (const t of item.tags) tag.run(item.id, t, t.toLowerCase())
    }
  }

  upsert(item: LibraryItem): void {
    this.upsertAll([item])
  }

  upsertAll(items: LibraryItem[]): void {
    this.tx(() => this.putAll(items))
  }

  replaceAll(items: LibraryItem[]): void {
    this.tx(() => {
      this.db.exec('DELETE FROM items; DELETE FROM tags;')
      this.putAll(items)
    })
  }

  /** Removes every item whose id is not in `keep`. */
  removeOthers(keep: Set<string>): void {
    const gone = (this.db.prepare('SELECT id FROM items').all() as Row[]).map((r) => String(r.id)).filter((id) => !keep.has(id))
    if (gone.length === 0) return
    this.tx(() => {
      const item = this.db.prepare('DELETE FROM items WHERE id = ?')
      const tags = this.db.prepare('DELETE FROM tags WHERE id = ?')
      for (const id of gone) {
        item.run(id)
        tags.run(id)
      }
    })
  }

  remove(id: string): void {
    this.tx(() => {
      this.db.prepare('DELETE FROM items WHERE id = ?').run(id)
      this.db.prepare('DELETE FROM tags WHERE id = ?').run(id)
    })
  }

  get(id: string): LibraryItem | null {
    const r = this.oneItem.get(id) as Row | undefined
    return r ? (JSON.parse(String(r.json)) as LibraryItem) : null
  }

  has(id: string): boolean {
    return this.anyItem.get(id) !== undefined
  }

  /** See Library.testPictures(). */
  testPictures(testId: string, jobIds: string[]): { id: string; jobId: string }[] {
    const own = jobIds.length > 0 ? `(test_id = ? OR job_id IN (${jobIds.map(() => '?').join(', ')}))` : 'test_id = ?'
    // The "+" as in query(): the index of kind would walk through every picture of the library, for each test.
    const rows = this.db.prepare(`SELECT id, job_id FROM items WHERE ${own} AND +kind = 'image' ORDER BY created_at ASC, id ASC`).all(testId, ...jobIds) as Row[]
    return rows.map((r) => ({ id: String(r.id), jobId: String(r.job_id) }))
  }

  hasJob(jobId: string): boolean {
    return this.db.prepare('SELECT 1 AS x FROM items WHERE job_id = ? LIMIT 1').get(jobId) !== undefined
  }

  count(): number {
    return Number((this.db.prepare('SELECT count(*) AS c FROM items').get() as Row).c)
  }

  tags(): string[] {
    const rows = this.db.prepare('SELECT MIN(tag) AS tag FROM tags GROUP BY tag_lc ORDER BY tag_lc').all() as Row[]
    return rows.map((r) => String(r.tag))
  }

  query(q: GalleryQuery, opts: { hideWorkflowText?: boolean; jobIds?: string[] } = {}): LibraryPage {
    const where: string[] = []
    const args: (string | number)[] = []
    // A test, a tag or a batch names few pictures and is looked up first. The "+" keeps SQLite from taking the index of
    // one of these other columns instead, which can match most of the library.
    const plus = q.testId || q.tag?.trim() || q.batchId ? '+' : ''
    const like = (col: string, s: string): void => {
      where.push(`${col} LIKE ? ESCAPE '\\'`)
      args.push(`%${likeEscape(s.toLowerCase())}%`)
    }
    if (q.text?.trim()) {
      like('prompt_lc', q.text.trim())
      if (opts.hideWorkflowText) {
        where.push('recipe_id <> ?')
        args.push(WORKFLOW_RECIPE_ID)
      }
    }
    if (q.family) {
      where.push(`${plus}family = ?`)
      args.push(String(q.family))
    }
    if (q.recipeId) {
      where.push('recipe_id = ?')
      args.push(q.recipeId)
    }
    if (q.lora?.trim()) like('loras_lc', q.lora.trim())
    if (q.model?.trim()) like('models_lc', q.model.trim())
    if (q.tag?.trim()) {
      where.push('id IN (SELECT id FROM tags WHERE tag_lc = ?)')
      args.push(q.tag.trim().toLowerCase())
    }
    if (q.kind === 'image' || q.kind === 'grid' || q.kind === 'video') {
      where.push(`${plus}kind = ?`)
      args.push(q.kind)
    }
    if (q.testId) {
      const jobs = opts.jobIds ?? []
      // a reused picture belongs to another test, and that test's grid is not one of this test's pictures
      where.push(jobs.length > 0 ? `(test_id = ? OR (kind <> 'grid' AND job_id IN (${jobs.map(() => '?').join(', ')})))` : 'test_id = ?')
      args.push(q.testId, ...jobs)
    }
    if (q.batchId) {
      where.push('batch_id = ?')
      args.push(q.batchId)
    }
    if (q.minRating !== undefined && q.minRating > 0) {
      where.push(`${plus}rating >= ?`)
      args.push(q.minRating)
    }
    if (q.from !== undefined) {
      where.push('created_at >= ?')
      args.push(q.from)
    }
    if (q.to !== undefined) {
      where.push('created_at <= ?')
      args.push(q.to)
    }
    const w = where.length ? `WHERE ${where.join(' AND ')}` : ''
    const order =
      q.sort === 'oldest'
        ? 'created_at ASC, id ASC'
        : q.sort === 'rating'
          ? 'rating DESC, created_at DESC, id DESC'
          : 'created_at DESC, id DESC'
    const limit = Math.max(0, Math.floor(q.limit ?? DEFAULT_LIMIT))
    const offset = Math.max(0, Math.floor(q.offset ?? 0))
    const total = Number((this.db.prepare(`SELECT count(*) AS c FROM items ${w}`).get(...args) as Row).c)
    const rows = this.db
      .prepare(`SELECT json FROM items ${w} ORDER BY ${order} LIMIT ? OFFSET ?`)
      .all(...args, limit, offset) as Row[]
    return { items: rows.map((r) => JSON.parse(String(r.json)) as LibraryItem), total }
  }
}
