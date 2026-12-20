// Likeness scores for LoRA tests: types shared by the main process and the window, and the rules that turn scores into
// an answer. Kept out of types.ts on purpose: Studio for Android copies that file, and none of this reaches a phone.
// The scoring itself is done by RulZ AI Trainer (`python -m rulztrainer.scorecli`), on the CPU.
import type { TestAxis, TestRun } from './types'

export const SCORE_CONTRACT = 1
/** The first AI Trainer with the scoring command. */
export const MIN_TRAINER_VERSION = '4.117.0'
/** A folder with more photos than this is sampled evenly by the Trainer's command. */
export const MAX_REFERENCES = 24
/** A column wins only when it leads every other one by at least this many points on average... */
export const CLEAR_LEAD = 4
/** ...over at least this many comparable pairs; with fewer the answer is always called weak. */
export const ENOUGH_PAIRS = 4
/** When every column with the LoRA averages less than this for the body, the body scores say nothing (see counted). */
export const BODY_UNUSABLE = 10

/** Someone to compare with. Only the paths are kept: the photos stay where they are. */
export interface Person {
  id: string
  name: string // 1..60 chars
  /** Picture files, or folders of pictures (not searched deeper). 1..100 absolute paths. */
  photos: string[]
  /** Other photos for the body score; empty = the same photos. */
  bodyPhotos: string[]
}

export type ScorerState =
  | { state: 'ready'; trainerVersion: string; secondFace: boolean; missingMB: number }
  /** The Trainer is there but the models it cannot score without are not downloaded. */
  | { state: 'needs-models'; trainerVersion: string; secondFace: boolean; missingMB: number }
  /** No Trainer, too old, or it does not start: one plain sentence. */
  | { state: 'unavailable'; reason: string }

/** One picture's scores on the 0..100 scale. null = not measurable (no face, no body in the frame). */
export interface PictureScore {
  face: number | null
  secondFace: number | null
  body: number | null
  /** Face 0.7 + body 0.3, made by the Trainer's command. null whenever the person has usable face photos and this
   *  picture has no score for its face (never the body alone). */
  overall: number | null
  /** The same with the second face scorer in place of the first. */
  overallSecond: number | null
  /** Why a picture has no face score: 'no face', or the scorer's reason ('face too small (31 px)'). */
  faceNote?: string
}

export interface ColumnScore extends PictureScore {
  /** Pictures scored, and how many of them had a face score. */
  pictures: number
  withFace: number
  /** Lowest and highest overall of its pictures. */
  min: number | null
  max: number | null
  /** Pictures without the tested LoRA: shown, never named as the best. */
  baseline: boolean
}

export type LikenessPhase = 'waiting' | 'queued' | 'scoring' | 'done' | 'failed' | 'cancelled'

/** The scoring of one test: <appDataDir>/likeness/<testId>.json. */
export interface LikenessRecord {
  testId: string
  /** The person as they were when the test was scored. */
  person: Person
  phase: LikenessPhase
  /** phase 'scoring': what is happening, and 0..1 when known. */
  step?: string
  progress?: number
  /** phase 'failed': one plain sentence. */
  error?: string
  /** Set with phase 'done'. Kept while the test is scored again, until the new result replaces it. */
  result?: LikenessResult
  /** result.at of the scores drawn on the saved grid picture. */
  gridScoresAt?: number
}

export interface LikenessResult {
  at: number
  trainerVersion: string
  secondFace: boolean
  /** Same order as TestRun.cells; null = the cell has no picture (or it is gone). */
  cells: (PictureScore | null)[]
  /** Same order as TestRun.cols. */
  columns: ColumnScore[]
  /** The zero point: the test's own pictures without the LoRA, or the Trainer's usual value. */
  zeroPoint: 'baseline' | 'default'
  references: { faceUsed: number; faceFound: number; bodyUsed: number; bodyFound: number }
  /** Raw similarity (percent) that counts as 0 and as 100, per kind; null without that kind. */
  scale: Record<'face' | 'secondFace' | 'body', [number, number] | null>
  /** Changes when the photos, the models, the scale or the contract change; scores with another signature are not
   *  comparable. */
  signature: string
  notes: string[]
}

export interface LikenessApi {
  state(): Promise<ScorerState>
  /** Downloads the missing scoring models with the Trainer's own code; resolves when they are there. */
  downloadModels(): Promise<ScorerState>
  people: {
    list(): Promise<Person[]>
    /** Adds (no id) or replaces a person; returns the list. Throws when a path is not there. */
    save(p: Omit<Person, 'id'> & { id?: string }): Promise<Person[]>
    /** Forgets the person; photos and finished scores stay. */
    remove(id: string): Promise<Person[]>
    /** Opens a dialog; [] when cancelled. */
    pick(kind: 'files' | 'folder'): Promise<string[]>
  }
  list(): Promise<LikenessRecord[]>
  get(testId: string): Promise<LikenessRecord | null>
  /** Scores a test now, or when its pictures are done. Replaces an earlier result when finished. */
  score(testId: string, personId: string): Promise<void>
  cancel(testId: string): Promise<void>
  /** Moves the saved grid to the Recycle Bin, so the page draws it again with the scores. */
  redrawGrid(testId: string): Promise<void>
}

// ---------------------------------------------------------------------------------------------
// Rules (pure)
// ---------------------------------------------------------------------------------------------
/** Values of an axis (how many cells one prompt-and-seed block has along it). */
function axisLength(a: TestAxis | undefined): number {
  if (!a) return 1
  if (a.kind === 'loraFile') return a.files.length
  if (a.kind === 'variant') return a.variantIds.length
  if (a.kind === 'promptReplace') return a.replacements.length
  return a.values.length
}

/** Per cell: true when the LoRA the test changes is left out or at strength 0. What an axis does not set comes from the
 *  base settings (a file sweep at base strength 0 applies no LoRA at all). Rows are y x prompts x seeds. */
export function baselineCells(run: TestRun): boolean[] {
  const { x, y, base } = run.spec
  const perY = Math.max(1, Math.round(run.rows.length / Math.max(1, axisLength(y))))
  return run.cells.map((c) => {
    const picks = new Map<number, { off: boolean; strength: number | undefined }>()
    const apply = (a: TestAxis | undefined, i: number): void => {
      if (!a || (a.kind !== 'loraStrength' && a.kind !== 'loraFile')) return
      const p = picks.get(a.loraIndex) ?? { off: false, strength: base.loras?.[a.loraIndex]?.strength }
      if (a.kind === 'loraStrength') p.strength = a.values[i]
      else if (a.files[i] === '') p.off = true
      picks.set(a.loraIndex, p)
    }
    apply(x, c.col)
    apply(y, Math.floor(c.row / perY))
    return [...picks.values()].some((p) => p.off || p.strength === 0)
  })
}

export interface Counted {
  /** The result the answer, the table and the grid use. */
  result: LikenessResult
  /** The body scores were left out: overall is the face score. */
  facesOnly: boolean
}

/** The scores that count. Body scores near 0 in every column with the LoRA do not measure the LoRA: the pictures differ
 *  from the body photos in clothing or framing, and averaging them in only pulls every overall down. Then the faces
 *  alone count: overall becomes the face score and the pictures lose their body score. The columns keep theirs, so the
 *  table can show what was left out. Without face scores nothing changes (the body is all there is). */
export function counted(run: TestRun, r: LikenessResult): Counted {
  // the Trainer's own column scores: they are not the plain average of the pictures' scores
  const tested = r.columns.filter((c) => !c.baseline)
  const bodies = tested.flatMap((c) => (c.body === null ? [] : [c.body]))
  if (bodies.length === 0 || bodies.some((b) => b >= BODY_UNUSABLE) || tested.every((c) => c.face === null)) return { result: r, facesOnly: false }
  const base = baselineCells(run)
  const cells = r.cells.map((s) => (s ? { ...s, body: null, overall: s.face, overallSecond: s.secondFace } : null))
  const columns = r.columns.map((c, col) => {
    // a column's figures leave out its pictures without the LoRA, unless it has no others
    const own = run.cells.flatMap((cell, i) => {
      const face = cells[i]?.face ?? null
      return cell.col === col && face !== null && (c.baseline || !base[i]) ? [face] : []
    })
    return {
      ...c,
      overall: c.face,
      overallSecond: c.secondFace,
      min: own.length ? Math.min(...own) : null,
      max: own.length ? Math.max(...own) : null
    }
  })
  return { result: { ...r, cells, columns }, facesOnly: true }
}

export interface Verdict {
  kind: 'best' | 'tie' | 'none'
  /** Column indexes, best first: the winner, or the columns too close to call. */
  columns: number[]
  /** Average lead of the winner over the nearest other column. */
  lead: number | null
  /** Too few comparable pairs to rely on. */
  weak: boolean
  /** The other face scorer ranks another column first. */
  disagrees: number | null
}

type Pick = 'overall' | 'overallSecond'

/** Rounding in the averages must not turn a lead of exactly CLEAR_LEAD into less. */
const EPS = 1e-6

/** Average lead of column a over b on the rows where both have a score. Each pair is measured the same way: when only
 *  one of the two pictures has a body score, the faces alone are compared. */
function leadOf(run: TestRun, r: LikenessResult, base: boolean[], a: number, b: number, key: Pick): { lead: number; wins: number; pairs: number } {
  const at = (col: number): Map<number, PictureScore> => {
    const m = new Map<number, PictureScore>()
    run.cells.forEach((c, i) => {
      const s = r.cells[i]
      if (c.col === col && !base[i] && s && s[key] !== null) m.set(c.row, s)
    })
    return m
  }
  const A = at(a)
  const B = at(b)
  let sum = 0
  let wins = 0
  let pairs = 0
  for (const [row, s] of A) {
    const t = B.get(row)
    if (!t) continue
    const how = (s.body === null) === (t.body === null) ? key : key === 'overall' ? 'face' : 'secondFace'
    const u = s[how]
    const v = t[how]
    if (u === null || v === null) continue
    const d = u - v
    sum += d
    if (d > 0) wins++
    pairs++
  }
  return { lead: pairs ? sum / pairs : 0, wins, pairs }
}

function judge(run: TestRun, r: LikenessResult, key: Pick): Omit<Verdict, 'disagrees'> {
  const base = baselineCells(run)
  const order = r.columns
    .map((c, i) => ({ c, i }))
    .filter(({ c }) => !c.baseline && c[key] !== null)
    .sort((p, q) => (q.c[key] as number) - (p.c[key] as number))
    .map(({ i }) => i)
  if (order.length === 0) return { kind: 'none', columns: [], lead: null, weak: true }
  if (order.length === 1) return { kind: 'none', columns: order, lead: null, weak: true }
  // Every column is tried against every other: the averages include rows the others have no score for, so the column
  // with the best average need not be the one that wins the comparisons.
  const tryOne = (top: number): { close: number[]; lead: number; weak: boolean } => {
    const close: number[] = []
    let lead = Infinity
    let fewest = Infinity
    for (const other of order) {
      if (other === top) continue
      const d = leadOf(run, r, base, top, other, key)
      fewest = Math.min(fewest, d.pairs)
      lead = Math.min(lead, d.lead)
      if (d.pairs === 0 || d.lead < CLEAR_LEAD - EPS || d.wins * 2 <= d.pairs) close.push(other)
    }
    return { close, lead, weak: fewest < ENOUGH_PAIRS }
  }
  const tried = order.map((col) => ({ col, ...tryOne(col) }))
  const winner = tried.find((t) => t.close.length === 0)
  if (winner) return { kind: 'best', columns: [winner.col], lead: winner.lead, weak: winner.weak }
  const { col, close, lead, weak } = tried[0]
  return { kind: 'tie', columns: [col, ...close], lead, weak }
}

/** The answer of a scored test. */
export function verdict(run: TestRun, scored: LikenessResult): Verdict {
  const r = counted(run, scored).result
  const first = judge(run, r, 'overall')
  if (!r.secondFace) return { ...first, disagrees: null }
  const second = judge(run, r, 'overallSecond')
  const differs = first.columns.length > 0 && second.columns.length > 0 && first.columns[0] !== second.columns[0]
  // an unclear second ranking prefers nobody
  return { ...first, disagrees: differs && second.kind === 'best' ? second.columns[0] : null }
}
