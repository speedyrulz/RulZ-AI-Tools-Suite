// Pure logic of Blind pick: which settings are compared, the pairs, their random order and the ranking.
import type { BlindVote } from '@shared/blind'
import { axisLabel, gridPageCount, gridRowOf, gridRowParts, gridYCount, type GridCellRef, type GridJob } from '@shared/grid'
import { columnLabel, defaultGridId, starredCells } from './results'

/** A setting that is compared: a column, with a second setting a (column, second value) pair. */
export interface BlindCandidate {
  col: number
  yi: number
}

export interface BlindPair {
  key: string
  page: number
  a: BlindCandidate
  b: BlindCandidate
}

/** A pair as it is shown. */
export interface BlindTurn {
  key: string
  page: number
  left: GridCellRef
  right: GridCellRef
}

/** The grid Results shows: the one Blind pick was opened on (stores/blind.ts), else as usual. */
export function shownGridId(grids: GridJob[], selectedId: string | null, pinned: string | null): string | null {
  return defaultGridId(grids, pinned ?? selectedId)
}

export const BLIND_MIN = 2
export const BLIND_MAX = 8

export const blindCellId = (c: GridCellRef): string => `${c.col}/${c.row}`
export const candidateId = (c: BlindCandidate): string => `${c.col}/${c.yi}`

export function candidateOf(job: GridJob, cell: GridCellRef): BlindCandidate {
  return { col: cell.col, yi: gridRowParts(job.request, cell.row).yi }
}

export function candidateCell(job: GridJob, c: BlindCandidate, page: number): GridCellRef {
  return { col: c.col, row: gridRowOf(job.request, page, c.yi) }
}

/** The setting in words. Only the ranking and the chooser show it. */
export function candidateLabel(job: GridJob, c: BlindCandidate): string {
  const y = job.request.axisY
  const x = columnLabel(job, c.col)
  return y ? `${x}, ${axisLabel(y, job.request.recipe, y.values[c.yi] ?? Number.NaN)}` : x
}

/** Cells that have a picture, going by the job. The main process also looks on disk. */
export function doneCells(job: GridJob): Set<string> {
  return new Set(job.cells.filter((c) => c.status === 'done' && c.file).map(blindCellId))
}

/** The pages on which a candidate has a picture. */
export function candidatePages(job: GridJob, c: BlindCandidate, images: ReadonlySet<string>): GridCellRef[] {
  const cells = Array.from({ length: gridPageCount(job.request) }, (_, page) => candidateCell(job, c, page))
  return cells.filter((x) => images.has(blindCellId(x)))
}

const pairKey = (page: number, a: BlindCandidate, b: BlindCandidate): string => `${page}|${[candidateId(a), candidateId(b)].sort().join('|')}`

/** Every two candidates once per page; a pair with a missing picture is left out. */
export function blindPairs(job: GridJob, candidates: BlindCandidate[], images: ReadonlySet<string>): BlindPair[] {
  const out: BlindPair[] = []
  for (let page = 0; page < gridPageCount(job.request); page++) {
    const here = candidates.filter((c) => images.has(blindCellId(candidateCell(job, c, page))))
    for (let i = 0; i < here.length; i++) {
      for (let j = i + 1; j < here.length; j++) out.push({ key: pairKey(page, here[i], here[j]), page, a: here[i], b: here[j] })
    }
  }
  return out
}

/** The pair a vote is about, or '' when its cells are of two pages. */
export function voteKey(job: GridJob, v: BlindVote): string {
  const page = gridRowParts(job.request, v.left.row).page
  if (gridRowParts(job.request, v.right.row).page !== page) return ''
  return pairKey(page, candidateOf(job, v.left), candidateOf(job, v.right))
}

/** The votes about these pairs, one per pair (the newest), oldest first. */
export function votesFor(job: GridJob, pairs: BlindPair[], votes: BlindVote[]): BlindVote[] {
  const keys = new Set(pairs.map((p) => p.key))
  const by = new Map<string, BlindVote>()
  for (const v of votes) {
    const k = voteKey(job, v)
    if (!keys.has(k)) continue
    by.delete(k)
    by.set(k, v)
  }
  return [...by.values()]
}

/** The pairs still to judge, in random order with random sides. */
export function blindQueue(job: GridJob, pairs: BlindPair[], votes: BlindVote[], random: () => number = Math.random): BlindTurn[] {
  const judged = new Set(votes.map((v) => voteKey(job, v)))
  const turns = pairs
    .filter((p) => !judged.has(p.key))
    .map((p): BlindTurn => {
      const [l, r] = random() < 0.5 ? [p.a, p.b] : [p.b, p.a]
      return { key: p.key, page: p.page, left: candidateCell(job, l, p.page), right: candidateCell(job, r, p.page) }
    })
  for (let i = turns.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1))
    ;[turns[i], turns[j]] = [turns[j], turns[i]]
  }
  return turns
}

export interface BlindRank {
  candidate: BlindCandidate
  wins: number
  ties: number
  losses: number
  comparisons: number
  /** (wins + half the ties) / comparisons; null before the first comparison. */
  share: number | null
  place: number | null
}

/** Best first. Equal shares have the same place; settings never compared come last, without one. */
export function blindRanking(job: GridJob, candidates: BlindCandidate[], votes: BlindVote[]): BlindRank[] {
  const rows = new Map<string, BlindRank>(candidates.map((c) => [candidateId(c), { candidate: c, wins: 0, ties: 0, losses: 0, comparisons: 0, share: null, place: null }]))
  for (const v of votes) {
    const l = rows.get(candidateId(candidateOf(job, v.left)))
    const r = rows.get(candidateId(candidateOf(job, v.right)))
    if (!l || !r) continue
    l.comparisons++
    r.comparisons++
    if (v.result === 'tie') {
      l.ties++
      r.ties++
    } else {
      const [won, lost] = v.result === 'left' ? [l, r] : [r, l]
      won.wins++
      lost.losses++
    }
  }
  const out = [...rows.values()]
  for (const r of out) r.share = r.comparisons ? (r.wins + r.ties / 2) / r.comparisons : null
  out.sort((a, b) => (b.share ?? -1) - (a.share ?? -1))
  out.forEach((r, i) => {
    if (r.share === null) return
    r.place = i > 0 && out[i - 1].share === r.share ? out[i - 1].place : i + 1
  })
  return out
}

/** One thing the user can compare in a two-setting sweep. */
export interface BlindChoice {
  id: string
  label: string
  candidates: BlindCandidate[]
}

export type BlindPlan =
  | { kind: 'off'; reason: string }
  | { kind: 'go'; candidates: BlindCandidate[] }
  /** The starred settings of a two-setting sweep: said before the voting, with the rows and columns to take instead. */
  | { kind: 'starred'; candidates: BlindCandidate[]; rows: BlindChoice[]; cols: BlindChoice[] }
  /** rows: one second value, the columns are compared; cols: one column, the second values are compared. */
  | { kind: 'choose'; rows: BlindChoice[]; cols: BlindChoice[] }

const TOO_FEW = 'Blind pick needs finished images for 2 settings or more.'
const NO_PAIR = 'No two settings have an image of the same prompt or seed.'

/** What pressing Blind pick does: start, ask what to compare first, or nothing (with the reason). */
export function blindPlan(job: GridJob, favourites: GridCellRef[] | undefined = job.favourites): BlindPlan {
  if (job.status === 'running') return { kind: 'off', reason: 'Blind pick is off while the sweep runs.' }
  const images = doneCells(job)
  const cols = job.request.axis.values.length
  const ny = gridYCount(job.request)
  const withImages = (list: BlindCandidate[]): BlindCandidate[] => list.filter((c) => candidatePages(job, c, images).length > 0)
  const usable = (list: BlindCandidate[]): boolean => list.length >= BLIND_MIN && list.length <= BLIND_MAX && blindPairs(job, list, images).length > 0
  const all = withImages(Array.from({ length: cols * ny }, (_, i) => ({ col: i % cols, yi: Math.floor(i / cols) })))
  if (all.length < BLIND_MIN) return { kind: 'off', reason: TOO_FEW }

  if (!job.request.axisY) return usable(all) ? { kind: 'go', candidates: all } : { kind: 'off', reason: NO_PAIR }

  const starred = new Map(starredCells(job, favourites).map((c) => [candidateId(candidateOf(job, c)), candidateOf(job, c)]))
  const stars = withImages([...starred.values()].sort((a, b) => a.yi - b.yi || a.col - b.col))

  const y = job.request.axisY
  const rows = Array.from({ length: ny }, (_, yi) => ({
    id: `row-${yi}`,
    label: axisLabel(y, job.request.recipe, y.values[yi] ?? Number.NaN),
    candidates: withImages(Array.from({ length: cols }, (_, col) => ({ col, yi })))
  })).filter((c) => usable(c.candidates))
  const columns = Array.from({ length: cols }, (_, col) => ({
    id: `col-${col}`,
    label: columnLabel(job, col),
    candidates: withImages(Array.from({ length: ny }, (_, yi) => ({ col, yi })))
  })).filter((c) => usable(c.candidates))
  if (usable(stars)) return { kind: 'starred', candidates: stars, rows, cols: columns }
  return rows.length || columns.length ? { kind: 'choose', rows, cols: columns } : { kind: 'off', reason: NO_PAIR }
}

export type BlindKey = 'left' | 'right' | 'tie' | 'skip' | 'undo'

/** What a key means while voting, or null. A held key does not vote again and again. */
export function blindKey(e: { key: string; repeat?: boolean; ctrlKey?: boolean; metaKey?: boolean; altKey?: boolean }): BlindKey | null {
  if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return null
  if (e.key === 'ArrowLeft') return 'left'
  if (e.key === 'ArrowRight') return 'right'
  if (e.key === 'ArrowDown') return 'tie'
  if (e.key === 's' || e.key === 'S') return 'skip'
  if (e.key === 'Backspace') return 'undo'
  return null
}
