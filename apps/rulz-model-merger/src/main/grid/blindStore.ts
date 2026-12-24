// blind.json in a grid's folder: read with checks, written with tmp + rename, one queue per grid. A missing file is "no
// votes". As in testSets/store.ts, a damaged file is renamed to blind.damaged-<time>.json (never deleted), one with some
// broken votes is copied there first, and a newer-version file is never overwritten. The renderer names cells only: the
// file names come from the grid, and each vote keeps the size and time of the two pictures, so a vote stops counting when
// one of them is rendered again.
import { copyFile, readFile, stat, unlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { BLIND_VERSION, type BlindResult, type BlindState, type BlindVote } from '@shared/blind'
import { GRID_UNKNOWN, gridRowParts, type GridCellRef, type GridJob } from '@shared/grid'
import { renameWithRetry } from '../win/retry'

export const BLIND_FILE = 'blind.json'
export const BLIND_NEWER_TEXT = 'The blind votes of this grid were saved by a newer version of the app, so this version does not change them. Update the app to vote on this grid.'

/** Only the app's own cell names are ever opened, whatever grid.json holds. */
const IMAGE_NAME = /^c\d+-r\d+\.(png|jpe?g|webp)$/
const BAD_VOTE = 'That vote is not valid.'

interface Picture extends GridCellRef {
  file: string
  size: number
  mtimeMs: number
}

export interface StoredVote {
  left: Picture
  right: Picture
  result: BlindResult
  at: number
}

const isObj = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)
const isIndex = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v) && v >= 0
const isResult = (v: unknown): v is BlindResult => v === 'left' || v === 'right' || v === 'tie'
const cellKey = (c: GridCellRef): string => `${c.col}/${c.row}`
/** The same two cells, whichever side they were on. */
const pairKey = (a: GridCellRef, b: GridCellRef): string => [cellKey(a), cellKey(b)].sort().join('|')

function readCell(v: unknown): GridCellRef | null {
  return isObj(v) && isIndex(v.col) && isIndex(v.row) ? { col: v.col, row: v.row } : null
}

function readPicture(v: unknown): Picture | null {
  const cell = readCell(v)
  if (!cell || !isObj(v) || typeof v.file !== 'string' || !IMAGE_NAME.test(v.file)) return null
  if (typeof v.size !== 'number' || !Number.isFinite(v.size) || typeof v.mtimeMs !== 'number' || !Number.isFinite(v.mtimeMs)) return null
  return { ...cell, file: v.file, size: v.size, mtimeMs: v.mtimeMs }
}

export interface ParsedBlind {
  votes: StoredVote[]
  newer: boolean
  /** 'file': nothing in it can be read. 'votes': some votes were dropped. */
  damaged: 'file' | 'votes' | null
}

/** Votes that do not fit the shape are dropped, one by one. */
export function parseBlind(text: string): ParsedBlind {
  const broken: ParsedBlind = { votes: [], newer: false, damaged: 'file' }
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch {
    return broken
  }
  if (!isObj(raw) || typeof raw.version !== 'number' || !Number.isFinite(raw.version)) return broken
  if (raw.version > BLIND_VERSION) return { votes: [], newer: true, damaged: null }
  if (raw.version !== BLIND_VERSION || !Array.isArray(raw.votes)) return broken
  const votes: StoredVote[] = []
  for (const v of raw.votes as unknown[]) {
    if (!isObj(v) || !isResult(v.result)) continue
    const left = readPicture(v.left)
    const right = readPicture(v.right)
    if (left && right) votes.push({ left, right, result: v.result, at: typeof v.at === 'number' && Number.isFinite(v.at) ? v.at : 0 })
  }
  return { votes, newer: false, damaged: votes.length === raw.votes.length ? null : 'votes' }
}

interface BlindRead {
  votes: StoredVote[]
  /** Why the file is not written over, or null. */
  locked: string | null
}

export class BlindStore {
  private queues = new Map<string, Promise<void>>()
  private seq = 0
  /** What happened to a damaged file, by grid: kept for the session, so a dialog opened later still says it. */
  private notices = new Map<string, string>()

  constructor(
    private readonly gridsDir: string,
    private readonly getJob: (id: string) => Promise<GridJob | null>,
    private readonly now: () => number = Date.now
  ) {}

  /** What the Blind pick dialog needs: the pictures there are and the votes that count. */
  load(gridId: unknown): Promise<BlindState> {
    return this.queued(gridId, async (job) => {
      const pictures = new Map<string, Picture>()
      await Promise.all(
        job.cells.map(async (c) => {
          const p = await this.picture(job, c)
          if (p) pictures.set(cellKey(p), p)
        })
      )
      const read = await this.read(job.id)
      const same = (v: Picture): boolean => {
        const now = pictures.get(cellKey(v))
        return !!now && now.file === v.file && now.size === v.size && now.mtimeMs === v.mtimeMs
      }
      return {
        images: [...pictures.values()].map((p) => ({ col: p.col, row: p.row })),
        votes: read.votes.filter((v) => same(v.left) && same(v.right)).map((v): BlindVote => ({ left: { col: v.left.col, row: v.left.row }, right: { col: v.right.col, row: v.right.row }, result: v.result })),
        problem: read.locked,
        notice: this.notices.get(job.id) ?? null
      }
    })
  }

  /** Saves one vote; an earlier vote on the same two cells is replaced. */
  vote(gridId: unknown, vote: unknown): Promise<void> {
    return this.queued(gridId, async (job) => {
      if (job.status === 'running') throw new Error('This grid is still running. Wait for it to finish first.')
      const v = isObj(vote) ? vote : {}
      const left = readCell(v.left)
      const right = readCell(v.right)
      if (!left || !right || !isResult(v.result) || cellKey(left) === cellKey(right)) throw new Error(BAD_VOTE)
      const find = (c: GridCellRef) => job.cells.find((x) => x.col === c.col && x.row === c.row)
      const a = find(left)
      const b = find(right)
      // Both of the same prompt or seed, or the vote says nothing about the settings.
      if (!a || !b || gridRowParts(job.request, a.row).page !== gridRowParts(job.request, b.row).page) throw new Error(BAD_VOTE)
      const [pa, pb] = await Promise.all([this.picture(job, a), this.picture(job, b)])
      if (!pa || !pb) throw new Error('A picture of this pair is missing, so the vote was not saved.')
      const result = v.result
      await this.change(job.id, (votes) => [...votes.filter((x) => pairKey(x.left, x.right) !== pairKey(pa, pb)), { left: pa, right: pb, result, at: Date.now() }])
    })
  }

  /** Takes back the vote on these two cells. */
  undo(gridId: unknown, left: unknown, right: unknown): Promise<void> {
    return this.queued(gridId, async (job) => {
      const a = readCell(left)
      const b = readCell(right)
      if (!a || !b) throw new Error(BAD_VOTE)
      await this.change(job.id, (votes) => votes.filter((x) => pairKey(x.left, x.right) !== pairKey(a, b)))
    })
  }

  /** Start over: forgets every vote of the grid. */
  clear(gridId: unknown): Promise<void> {
    return this.queued(gridId, (job) => this.change(job.id, () => []))
  }

  /** Resolves when every write has ended (the app waits for it before it quits). */
  async whenIdle(): Promise<void> {
    while (this.queues.size > 0) await Promise.all(this.queues.values())
  }

  /**
   * Runs `fn` after earlier calls for the same grid. The call takes its place before anything is awaited, so the calls keep
   * their order, and only a grid the app knows gets as far as its folder.
   */
  private queued<T>(gridId: unknown, fn: (job: GridJob) => Promise<T>): Promise<T> {
    if (typeof gridId !== 'string') return Promise.reject(new Error(GRID_UNKNOWN))
    const previous = this.queues.get(gridId) ?? Promise.resolve()
    const run = previous.then(async () => {
      // getJob refuses ids that are not plain folder names.
      const job = await this.getJob(gridId)
      if (!job) throw new Error(GRID_UNKNOWN)
      return fn(job)
    })
    const settled = run.then(
      () => undefined,
      () => undefined
    )
    this.queues.set(gridId, settled)
    void settled.then(() => {
      if (this.queues.get(gridId) === settled) this.queues.delete(gridId)
    })
    return run
  }

  private async picture(job: GridJob, c: GridJob['cells'][number]): Promise<Picture | null> {
    if (c.status !== 'done' || typeof c.file !== 'string' || !IMAGE_NAME.test(c.file)) return null
    try {
      const s = await stat(join(this.gridsDir, job.id, c.file))
      return s.isFile() ? { col: c.col, row: c.row, file: c.file, size: s.size, mtimeMs: s.mtimeMs } : null
    } catch {
      return null
    }
  }

  private async read(gridId: string): Promise<BlindRead> {
    let text: string
    try {
      text = await readFile(join(this.gridsDir, gridId, BLIND_FILE), 'utf8')
    } catch (e) {
      // Only a missing file means "no votes": nothing is written over one that could not be read.
      if ((e as NodeJS.ErrnoException).code === 'ENOENT') return { votes: [], locked: null }
      throw new Error(`The saved votes of this grid could not be read: ${(e as Error).message}`)
    }
    const parsed = parseBlind(text.replace(/^\uFEFF/, ''))
    if (parsed.newer) return { votes: [], locked: BLIND_NEWER_TEXT }
    if (parsed.damaged === 'file') return this.setAside(gridId)
    if (parsed.damaged === 'votes') return this.dropBroken(gridId, parsed.votes)
    return { votes: parsed.votes, locked: null }
  }

  private damagedName(gridId: string): string {
    return join(this.gridsDir, gridId, BLIND_FILE.replace(/\.json$/, `.damaged-${this.now()}.json`))
  }

  private async setAside(gridId: string): Promise<BlindRead> {
    const name = this.damagedName(gridId)
    try {
      await renameWithRetry(join(this.gridsDir, gridId, BLIND_FILE), name)
    } catch (e) {
      // It could not be moved: leave it alone and do not write over it.
      return { votes: [], locked: `The saved votes of this grid were damaged, and the file could not be set aside (${(e as Error).message}), so votes are not saved.` }
    }
    this.notices.set(gridId, `The saved votes of this grid were damaged. The file was kept as ${name} and the votes start empty.`)
    return { votes: [], locked: null }
  }

  /** Some votes cannot be read: the file is copied aside first, so the next save does not lose them. */
  private async dropBroken(gridId: string, votes: StoredVote[]): Promise<BlindRead> {
    const name = this.damagedName(gridId)
    try {
      await copyFile(join(this.gridsDir, gridId, BLIND_FILE), name)
      await this.write(gridId, votes)
    } catch (e) {
      return { votes, locked: `Some saved votes could not be read, and the file could not be copied aside and repaired (${(e as Error).message}), so votes are not saved.` }
    }
    this.notices.set(gridId, `Some saved votes of this grid could not be read. The old file was kept as ${name}.`)
    return { votes, locked: null }
  }

  private async change(gridId: string, fn: (votes: StoredVote[]) => StoredVote[]): Promise<void> {
    const read = await this.read(gridId)
    if (read.locked) throw new Error(read.locked)
    await this.write(gridId, fn(read.votes))
  }

  private async write(gridId: string, votes: StoredVote[]): Promise<void> {
    const target = join(this.gridsDir, gridId, BLIND_FILE)
    const tmp = `${target}.${++this.seq}.tmp`
    try {
      await writeFile(tmp, `${JSON.stringify({ version: BLIND_VERSION, votes }, null, 2)}\n`, 'utf8')
      await renameWithRetry(tmp, target)
    } catch (e) {
      await unlink(tmp).catch(() => undefined)
      throw e
    }
  }
}
