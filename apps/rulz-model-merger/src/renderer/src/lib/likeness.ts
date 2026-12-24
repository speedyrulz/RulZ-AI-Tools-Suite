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
  '8 to 20 clear photos of one person work best. Body scores need photos from the head to at least mid-thigh. The photos stay where they are: the app remembers their paths, and saves their file names with the scores.'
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
  /** Set when it is too close for another reason than near averages: why that is. */
  why: string | null
  /** Set when the body scores were left out. */
  facesOnly: string | null
  /** Set when too few images were compared. */
  weak: string | null
  /** Set when the second face scorer ranks another setting first. */
  warning: string | null
  /** Set when settings are not ranked because most of their images have no score. */
  left: string | null
  /** Set when no reference photo had a face. */
  bodyOnly: string | null
}

export const OUTDATED_ANSWER = 'No clear winner yet: some images have no current score. Score again.'
const BODY_ONLY_NOTE = 'No reference photo had a usable face, so overall is the body score alone.'
const APART_WHY = 'Some settings have a score on too few of the same prompts or seeds to be compared.'
const FACES_ONLY_NOTE =
  'Only the faces count here: the body scores are near 0 in every setting. The images probably differ from the body photos in clothing or framing.'

function nameList(names: string[]): string {
  if (names.length <= 2) return names.join(' and ')
  if (names.length === 3) return `${names[0]}, ${names[1]} and ${names[2]}`
  return `${names.slice(0, 3).join(', ')} and ${names.length - 3} more`
}

/** The answer of a scored grid, as sentences. */
export function answerText(job: GridJob, view: LikenessView): Answer {
  const bodyOnly = view.meta?.faceUsed === 0 ? BODY_ONLY_NOTE : null
  const none: Answer = { line: OUTDATED_ANSWER, why: null, facesOnly: null, weak: null, warning: null, left: null, bodyOnly }
  if (!view.meta || view.outdated > 0) return none
  const v = verdict(job, view.cells, view.groups, view.meta.secondFace)
  const name = (key: string): string => {
    const g = view.groups.find((x) => x.key === key)
    return g ? groupLabel(job, g.col, g.yi) : key
  }
  let line: string
  if (v.kind === 'best') line = `Best: ${name(v.groups[0])}, by ${fmtScore(v.lead ?? 0)} points`
  else if (v.kind === 'tie') line = `No clear winner: ${nameList(v.groups.map(name))} are too close to call`
  else if (v.groups.length === 1) line = 'No clear winner: only one setting could be scored'
  else line = view.groups.some((g) => !g.baseline && g.overall !== null) ? 'No clear winner: no setting has a score for most of its images' : 'No clear winner: nothing could be scored'
  const score = view.meta.faceUsed === 0 ? 'body' : 'face'
  return {
    line,
    why:
      v.kind !== 'tie'
        ? null
        : v.apart
          ? APART_WHY
          : v.lead !== null && v.lead >= CLEAR_LEAD
            ? `${name(v.groups[0])} has the better average, but it does not win most of the direct comparisons (same prompt or seed).`
            : null,
    left:
      v.lost.length === 0
        ? null
        : v.lost.length === 1
          ? `${name(v.lost[0])} is not ranked: most of its images have no ${score} score.`
          : `${nameList(v.lost.map(name))} are not ranked: most of their images have no ${score} score.`,
    bodyOnly,
    facesOnly: counted(job, view.cells, view.groups).facesOnly ? FACES_ONLY_NOTE : null,
    weak: v.kind !== 'none' && v.weak ? 'Weak result: too few images to rely on. More prompts or seeds help.' : null,
    warning: v.disagrees !== null ? `The second face scorer prefers ${name(v.disagrees)}. Look at the images yourself.` : null
  }
}

export function zeroPointText(meta: LikenessMeta): string {
  return meta.zeroPoint === 'baseline'
    ? 'Scores run from 0 to 100. 0 is this sweep’s own images made with every LoRA at 0.'
    : 'Scores run from 0 to 100. 0 is what the Trainer usually gets for another person.'
}

export function referencesText(meta: LikenessMeta): string {
  const body = meta.bodyFound > 0 ? ` and ${meta.bodyUsed} of ${meta.bodyFound} for the body` : ''
  const overall = meta.faceUsed === 0 ? 'Overall is the body alone.' : 'Overall is the face and the body together, the face counting more.'
  return `Photos used: ${meta.faceUsed} of ${meta.faceFound} for the face${body}. ${overall}`
}

/** The first few names, and how many more there are. */
const fewNames = (names: string[]): string => `${names.slice(0, 5).join(', ')}${names.length > 5 ? ` and ${names.length - 5} more` : ''}`

/** Shown with scores that were made with other photos than the ones chosen now. */
export const otherPhotosText = (used: string[]): string => `Scored with other photos: ${fewNames(used)}. Score again to use the photos chosen now.`

/** "3 reference photos: a.jpg, b.jpg, c.jpg", the first few by name. */
export function photosText(photos: LikenessPhoto[]): string {
  const here = photos.filter((p) => !p.missing)
  if (here.length === 0) return 'No reference photos are chosen.'
  return `${here.length} reference ${here.length === 1 ? 'photo' : 'photos'}: ${fewNames(here.map((p) => p.name))}`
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
