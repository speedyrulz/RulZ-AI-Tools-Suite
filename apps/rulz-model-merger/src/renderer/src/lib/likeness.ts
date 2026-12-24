// Text and small rules of the likeness scores on the Results page (no React, no IPC). The rules that decide the answer
// are in src/shared/likeness.ts (verdict); this turns them into words.
import { axisLabel, type GridJob } from '@shared/grid'
import {
  CLEAR_LEAD,
  counted,
  verdict,
  type LikenessJobState,
  type LikenessMeta,
  type LikenessPhoto,
  type LikenessView,
  type PictureScore,
  type ScorerState
} from '@shared/likeness'

export const PHOTO_HELP =
  '8 to 20 clear photos of one person work best. Body scores need photos from the head to at least mid-thigh. The photos stay where they are: only their paths are remembered on this PC.'
export const OVERCOOK_NOTE = 'A high score can also come from an overcooked LoRA. Your own eye decides.'

/** A score with one decimal. */
export const fmtScore = (n: number): string => n.toFixed(1)

/** The name of a setting: the column, with the second setting's value when there is one. */
export function groupLabel(job: GridJob, col: number, yi: number): string {
  const { axis, axisY, recipe } = job.request
  const x = axisLabel(axis, recipe, axis.values[col] ?? Number.NaN)
  return axisY ? `${x}, ${axisLabel(axisY, recipe, axisY.values[yi] ?? Number.NaN)}` : x
}

/** Why there is no face score: the reason in the scorer's words, when it is more than "no face". */
const faceReason = (s: PictureScore): string | null => (s.faceNote && s.faceNote !== 'no face' ? s.faceNote : null)

/** The table's cells: what could not be measured is said in words, never as 0. */
export function scoreWords(s: PictureScore, meta: LikenessMeta, facesOnly: boolean): { overall: string; face: string; body: string } {
  const noFace = meta.faceUsed === 0 ? 'No face in the photos' : faceReason(s) ? `Not scored: ${faceReason(s)}` : 'No face found'
  const noBody = meta.bodyUsed === 0 ? 'No usable body in the photos' : 'No body found'
  return {
    overall: s.overall !== null ? fmtScore(s.overall) : 'No score',
    face: s.face !== null ? fmtScore(s.face) : noFace,
    body: facesOnly ? 'Not counted' : s.body !== null ? fmtScore(s.body) : noBody
  }
}

/** The line under an image: each number with its name. */
export function pictureText(s: PictureScore, meta: LikenessMeta, facesOnly: boolean): string {
  const noFace = meta.faceUsed === 0 ? 'Face: no face in the photos' : faceReason(s) ? `Face not scored: ${faceReason(s)}` : 'No face found'
  const noBody = meta.bodyUsed === 0 ? 'Body: no usable body in the photos' : 'No body found'
  return [
    s.overall !== null ? `Overall ${fmtScore(s.overall)}` : 'No overall score',
    s.face !== null ? `Face ${fmtScore(s.face)}` : noFace,
    facesOnly ? 'Body not counted' : s.body !== null ? `Body ${fmtScore(s.body)}` : noBody
  ].join(' · ')
}

export interface Answer {
  line: string
  /** Set when the averages differ clearly and it is still too close: why that is. */
  why: string | null
  /** Set when the body scores were left out. */
  facesOnly: string | null
  /** Set when too few images were compared. */
  weak: string | null
  /** Set when the second face scorer ranks another setting first. */
  warning: string | null
}

export const OUTDATED_ANSWER = 'No clear winner yet: some images have no current score. Score again.'
const FACES_ONLY_NOTE =
  'Only the faces count here: the body scores are near 0 in every setting. The images probably differ from the body photos in clothing or framing.'

function nameList(names: string[]): string {
  if (names.length <= 2) return names.join(' and ')
  if (names.length === 3) return `${names[0]}, ${names[1]} and ${names[2]}`
  return `${names.slice(0, 3).join(', ')} and ${names.length - 3} more`
}

/** The answer of a scored grid, as sentences. */
export function answerText(job: GridJob, view: LikenessView): Answer {
  const none: Answer = { line: OUTDATED_ANSWER, why: null, facesOnly: null, weak: null, warning: null }
  if (!view.meta || view.outdated > 0) return none
  const v = verdict(job, view.cells, view.groups, view.meta.secondFace)
  const name = (key: string): string => {
    const g = view.groups.find((x) => x.key === key)
    return g ? groupLabel(job, g.col, g.yi) : key
  }
  let line: string
  if (v.kind === 'best') line = `Best: ${name(v.groups[0])}, by ${fmtScore(v.lead ?? 0)} points`
  else if (v.kind === 'tie') line = `No clear winner: ${nameList(v.groups.map(name))} are too close to call`
  else line = v.groups.length === 1 ? 'No clear winner: only one setting could be scored' : 'No clear winner: nothing could be scored'
  return {
    line,
    why:
      v.kind === 'tie' && v.lead !== null && v.lead >= CLEAR_LEAD
        ? `${name(v.groups[0])} has the better average, but it does not win most of the direct comparisons (same prompt or seed).`
        : null,
    facesOnly: counted(job, view.cells, view.groups).facesOnly ? FACES_ONLY_NOTE : null,
    weak: v.kind !== 'none' && v.weak ? 'Weak result: too few images to rely on. More prompts or seeds help.' : null,
    warning: v.disagrees !== null ? `The second face scorer prefers ${name(v.disagrees)}. Look at the images yourself.` : null
  }
}

export function zeroPointText(meta: LikenessMeta): string {
  return meta.zeroPoint === 'baseline'
    ? 'Scores run from 0 to 100. 0 is this sweep’s own images with the LoRA at 0.'
    : 'Scores run from 0 to 100. 0 is what the Trainer usually gets for another person.'
}

export function referencesText(meta: LikenessMeta): string {
  const body = meta.bodyFound > 0 ? ` and ${meta.bodyUsed} of ${meta.bodyFound} for the body` : ''
  return `Photos used: ${meta.faceUsed} of ${meta.faceFound} for the face${body}. Overall is the face and the body together, the face counting more.`
}

/** "3 reference photos: a.jpg, b.jpg, c.jpg", the first few by name. */
export function photosText(photos: LikenessPhoto[]): string {
  const here = photos.filter((p) => !p.missing)
  if (here.length === 0) return 'No reference photos are chosen.'
  const names = here.slice(0, 5).map((p) => p.name)
  return `${here.length} reference ${here.length === 1 ? 'photo' : 'photos'}: ${names.join(', ')}${here.length > names.length ? ` and ${here.length - names.length} more` : ''}`
}

export function missingPhotosText(photos: LikenessPhoto[]): string | null {
  const gone = photos.filter((p) => p.missing).map((p) => p.name)
  return gone.length ? `Not there anymore: ${gone.join(', ')}.` : null
}

export interface BlockInput {
  job: GridJob
  scorer: ScorerState | null
  photos: LikenessPhoto[]
  view: LikenessView | undefined
  run: LikenessJobState | null
  /** A sweep is running. */
  sweepRunning: boolean
  /** SSIM / LPIPS scores are being made. */
  scoresRunning: boolean
}

/** Why the score button is off, or null. */
export function blockedReason(i: BlockInput): string | null {
  if (i.run?.status === 'running') {
    return i.run.kind === 'download'
      ? 'The scoring models are being downloaded. Wait for it to finish first.'
      : 'The likeness of a grid is being scored. Wait for it to finish or cancel it first.'
  }
  if (!i.scorer) return 'Checking RulZ AI Trainer.'
  if (i.scorer.state === 'unavailable') return i.scorer.reason
  if (i.view?.blocked) return i.view.blocked
  if (i.scorer.state === 'needs-models') return 'Download the scoring models first.'
  if (i.photos.length === 0) return 'Choose reference photos first.'
  if (i.photos.every((p) => p.missing)) return 'None of the chosen photos is there anymore. Choose photos again.'
  if (i.sweepRunning || i.job.status === 'running') return 'A sweep is running. Wait for it to finish first.'
  if (i.scoresRunning) return 'SSIM and LPIPS scores are being made. Wait for them to finish or cancel them first.'
  if (!i.job.cells.some((c) => c.status === 'done' && c.file)) return 'This grid has no images to score.'
  return null
}

/** The download button's text, or null when nothing is missing. */
export function downloadLabel(s: ScorerState | null): string | null {
  if (!s || s.state === 'unavailable' || (s.state === 'ready' && s.secondFace && s.missingMB === 0)) return null
  return s.missingMB > 0 ? `Download scoring models (${s.missingMB} MB)` : 'Download scoring models'
}
