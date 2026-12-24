// How much the images of a sweep look like a person, from reference photos: the types shared by the main process and the
// page, and the rules that turn scores into an answer. The scoring itself is done by RulZ AI Trainer
// (`python -m rulztrainer.scorecli`), on the CPU. The rules are those of RulZ Render's src/shared/likeness.ts; here a
// "group" is a column, or a column plus a value of the second setting, and pictures are compared on the same prompt or seed.
import { gridRowParts, recipeForCell, type GridCellRef, type GridJob, type GridRequest } from './grid'

export const SCORE_CONTRACT = 1
/** The first AI Trainer with the scoring command. */
export const MIN_TRAINER_VERSION = '4.117.0'
/** The most images one call of the command takes. */
export const MAX_IMAGES = 400
/** More photos than this are sampled evenly by the Trainer's command. */
export const MAX_REFERENCES = 24
/** The most photos the app remembers. */
export const MAX_PHOTOS = 200
export const PHOTO_EXTENSIONS = ['png', 'jpg', 'jpeg', 'webp', 'bmp']
/** A group wins only when it leads every other one by at least this many points on average... */
export const CLEAR_LEAD = 4
/** ...over at least this many comparable pairs; with fewer the answer is always called weak. */
export const ENOUGH_PAIRS = 4
/** When every group with the LoRA averages less than this for the body, the body scores say nothing (see counted). */
export const BODY_UNUSABLE = 10

export type ScorerState =
  | { state: 'ready'; trainerVersion: string; secondFace: boolean; missingMB: number }
  /** The Trainer is there but the models it cannot score without are not downloaded. */
  | { state: 'needs-models'; trainerVersion: string; secondFace: boolean; missingMB: number }
  /** No Trainer, too old, or it does not start: one plain sentence. */
  | { state: 'unavailable'; reason: string }

/** One image's scores on the 0..100 scale. null = not measurable (no face, no body in the frame). */
export interface PictureScore {
  face: number | null
  secondFace: number | null
  body: number | null
  /** Face 0.7 + body 0.3, made by the Trainer's command. null whenever the person has usable face photos and this image
   *  has no score for its face (never the body alone). */
  overall: number | null
  /** The same with the second face scorer in place of the first. */
  overallSecond: number | null
  /** Why an image has no face score: 'no face', or the scorer's reason ('face too small (31 px)'). */
  faceNote?: string
}

/** A column, or a column plus a value of the second setting, over all prompts or seeds. */
export interface GroupScore extends PictureScore {
  key: string
  col: number
  /** Index of the second setting's value; 0 without a second setting. */
  yi: number
  /** Images scored, and how many of them had a face score. */
  pictures: number
  withFace: number
  /** Lowest and highest overall of its images. */
  min: number | null
  max: number | null
  /** Scored as made without any LoRA (saved with the scores): shown, never named as the best. */
  baseline: boolean
}

/** What the last scoring of a grid was made with. */
export interface LikenessMeta {
  at: number
  trainerVersion: string
  secondFace: boolean
  /** The zero point: the sweep's own images without the LoRA, or the Trainer's usual value. */
  zeroPoint: 'baseline' | 'default'
  faceUsed: number
  faceFound: number
  bodyUsed: number
  bodyFound: number
  notes: string[]
}

/** The saved scores of a grid as they fit its images now. */
export interface LikenessView {
  /** Same order as job.cells; null where there is no score for the image that is there now. */
  cells: (PictureScore | null)[]
  /** Only the groups whose score was made from exactly the images they have now. */
  groups: GroupScore[]
  /** Finished images without a score of their own (new or changed since the scoring). */
  outdated: number
  /** null: this grid was not scored. */
  meta: LikenessMeta | null
  /** File names of the photos the scores were made with, when the photos chosen now are not those. */
  otherPhotos: string[] | null
  /** Why the grid cannot be scored (a file of a newer app, or one that cannot be read), or null. */
  blocked: string | null
}

export interface LikenessPhoto {
  path: string
  name: string
  missing: boolean
}

export interface LikenessStatus {
  scorer: ScorerState
  /** The reference photos chosen last. */
  photos: LikenessPhoto[]
}

export interface LikenessJobState {
  kind: 'score' | 'download'
  /** null for a download. */
  gridId: string | null
  status: 'running' | 'done' | 'error' | 'cancelled'
  step: string
  done: number | null
  total: number | null
  error: string | null
}

// ---------------------------------------------------------------------------------------------
// Rules (pure)
// ---------------------------------------------------------------------------------------------

export function groupKey(req: GridRequest, cell: GridCellRef): string {
  return req.axisY ? `${cell.col}/${gridRowParts(req, cell.row).yi}` : `${cell.col}`
}

/** True when no LoRA of the recipe is at work in this cell of a LoRA strength sweep. Which LoRA is the person's is not
 *  known, so one that is held at a strength, swept or not, means that there is no image "without the person's LoRA". The
 *  template's own LoRAs are not seen here: baselineGroups (main/likeness/baseline.ts) looks at them too. */
export function baselineCell(req: GridRequest, cell: GridCellRef): boolean {
  if (req.axis.kind !== 'loraStrength' && req.axisY?.kind !== 'loraStrength') return false
  const recipe = recipeForCell(req, cell)
  // a checkpoint's LoRA also works on the text encoder, with a strength of its own
  return recipe.loras.every((l) => l.strength === 0 && (recipe.kind !== 'checkpoint' || l.clipStrength === 0))
}

export interface Counted {
  /** The scores the answer and the table use. */
  cells: (PictureScore | null)[]
  groups: GroupScore[]
  /** The body scores were left out: overall is the face score. */
  facesOnly: boolean
}

/** The scores that count. Body scores near 0 in every group with the LoRA do not measure the LoRA: the images differ
 *  from the body photos in clothing or framing, and averaging them in only pulls every overall down. Then the faces
 *  alone count. The groups keep their body score, so the table can show what was left out. */
export function counted(job: GridJob, cells: (PictureScore | null)[], groups: GroupScore[]): Counted {
  // the Trainer's own group scores: they are not the plain average of the images' scores
  const tested = groups.filter((g) => !g.baseline)
  const bodies = tested.flatMap((g) => (g.body === null ? [] : [g.body]))
  if (bodies.length === 0 || bodies.some((b) => b >= BODY_UNUSABLE) || tested.every((g) => g.face === null)) return { cells, groups, facesOnly: false }
  const next = cells.map((s) => (s ? { ...s, body: null, overall: s.face, overallSecond: s.secondFace } : null))
  return {
    facesOnly: true,
    cells: next,
    groups: groups.map((g) => {
      const own = job.cells.flatMap((c, i) => {
        const face = next[i]?.face ?? null
        return face !== null && groupKey(job.request, c) === g.key ? [face] : []
      })
      return { ...g, overall: g.face, overallSecond: g.secondFace, min: own.length ? Math.min(...own) : null, max: own.length ? Math.max(...own) : null }
    })
  }
}

export interface Verdict {
  kind: 'best' | 'tie' | 'none'
  /** Group keys, best first: the winner, or the groups too close to call. */
  groups: string[]
  /** Average lead of the winner over the nearest other group. */
  lead: number | null
  /** Too few comparable pairs to rely on. */
  weak: boolean
  /** The other face scorer ranks another group first. */
  disagrees: string | null
  /** Groups left out of the ranking: no score for half or more of their images. */
  lost: string[]
  /** No winner because groups share a score on too few prompts or seeds, whatever their lead is. */
  apart: boolean
}

type Pick = 'overall' | 'overallSecond'

/** Rounding in the averages must not turn a lead of exactly CLEAR_LEAD into less. */
const EPS = 1e-6

/** Average lead of group a over b on the prompts or seeds where both have a score. Each pair is measured the same way:
 *  when only one of the two images has a body score, the faces alone are compared. */
function leadOf(job: GridJob, cells: (PictureScore | null)[], a: string, b: string, key: Pick): { lead: number; wins: number; pairs: number } {
  const at = (group: string): Map<number, PictureScore> => {
    const m = new Map<number, PictureScore>()
    job.cells.forEach((c, i) => {
      const s = cells[i]
      if (s && s[key] !== null && groupKey(job.request, c) === group) m.set(gridRowParts(job.request, c.row).page, s)
    })
    return m
  }
  const A = at(a)
  const B = at(b)
  let sum = 0
  let wins = 0
  let pairs = 0
  for (const [page, s] of A) {
    const t = B.get(page)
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

function judge(job: GridJob, c: Counted, key: Pick): Omit<Verdict, 'disagrees'> {
  const scored = (group: string): number => job.cells.filter((x, i) => (c.cells[i]?.[key] ?? null) !== null && groupKey(job.request, x) === group).length
  const tested = c.groups.filter((g) => !g.baseline)
  // A group that loses the face in half or more of its images must not win on the few that are left: those pairs would be
  // all that is compared. It does not stand in the way of the others either, like a group without any face. Counted over
  // the images that were scored: one that was never made (a cancelled sweep, a failed image) did not lose a face.
  const lost = tested.filter((g) => scored(g.key) * 2 <= g.pictures).map((g) => g.key)
  const order = tested.filter((g) => g[key] !== null && !lost.includes(g.key)).sort((p, q) => (q[key] as number) - (p[key] as number))
  if (order.length < 2) return { kind: 'none', groups: order.map((g) => g.key), lead: null, weak: true, lost, apart: false }
  // Every group is tried against every other: the averages include images the others have no score for, so the group
  // with the best average need not be the one that wins the comparisons.
  const tryOne = (top: GroupScore): { group: string; close: string[]; lead: number; weak: boolean; apart: boolean } => {
    const close: string[] = []
    let lead = Infinity
    let fewest = Infinity
    let apart = false
    for (const other of order) {
      if (other === top) continue
      const d = leadOf(job, c.cells, top.key, other.key, key)
      fewest = Math.min(fewest, d.pairs)
      lead = Math.min(lead, d.lead)
      // A win needs more than half of the images to be compared, of the group that has more of them: one with a single
      // image cannot beat one with four.
      const few = d.pairs * 2 <= Math.max(top.pictures, other.pictures)
      apart ||= few
      if (few || d.lead < CLEAR_LEAD - EPS || d.wins * 2 <= d.pairs) close.push(other.key)
    }
    return { group: top.key, close, lead, weak: fewest < ENOUGH_PAIRS, apart }
  }
  const tried = order.map(tryOne)
  const winner = tried.find((t) => t.close.length === 0)
  if (winner) return { kind: 'best', groups: [winner.group], lead: winner.lead, weak: winner.weak, lost, apart: false }
  // the best average, but not of a group that another one clearly beats on the images they share
  const { group, close, lead, weak, apart } = tried.find((t) => t.lead > -CLEAR_LEAD + EPS) ?? tried[0]
  return { kind: 'tie', groups: [group, ...close], lead, weak, lost, apart }
}

/** The answer of a scored grid. */
export function verdict(job: GridJob, cells: (PictureScore | null)[], groups: GroupScore[], secondFace: boolean): Verdict {
  const c = counted(job, cells, groups)
  const first = judge(job, c, 'overall')
  if (!secondFace) return { ...first, disagrees: null }
  const second = judge(job, c, 'overallSecond')
  const differs = first.groups.length > 0 && second.groups.length > 0 && first.groups[0] !== second.groups[0]
  // an unclear second ranking prefers nobody
  return { ...first, disagrees: differs && second.kind === 'best' ? second.groups[0] : null }
}
