// The request the scoring command is given for a test, and the result it writes turned into a LikenessResult.
// Groups are column indexes as strings, image ids are cell indexes as strings. The result is checked before it is trusted.
import { baselineCells, MAX_REFERENCES, SCORE_CONTRACT, type ColumnScore, type LikenessResult, type Person, type PictureScore } from '@shared/likeness'
import type { TestRun } from '@shared/types'

export interface ScoreRequest {
  contract: number
  faceReferences: string[]
  bodyReferences: string[]
  maxReferences: number
  secondFace: boolean
  images: { id: string; path: string; group: string; baseline: boolean }[]
}

/** `paths`: the picture file of each cell that has one (by cell index). */
export function buildRequest(run: TestRun, person: Person, paths: Map<number, string>): ScoreRequest {
  const base = baselineCells(run)
  const images: ScoreRequest['images'] = []
  run.cells.forEach((c, i) => {
    const path = paths.get(i)
    if (path) images.push({ id: String(i), path, group: String(c.col), baseline: base[i] })
  })
  return {
    contract: SCORE_CONTRACT,
    faceReferences: [...person.photos],
    bodyReferences: [...(person.bodyPhotos.length > 0 ? person.bodyPhotos : person.photos)],
    maxReferences: MAX_REFERENCES,
    secondFace: true,
    images
  }
}

const isObj = (x: unknown): x is Record<string, unknown> => !!x && typeof x === 'object' && !Array.isArray(x)
const isNum = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x)
/** The Trainer scales every score to 0..100 (rulztrainer.likeness.normalize clips to 0..NORM_MAX = 100). */
const inRange = (x: unknown): x is number | null => x === null || (isNum(x) && x >= 0 && x <= 100)
const isCount = (x: unknown): x is number => isNum(x) && Number.isInteger(x) && x >= 0

export class BadResult extends Error {}

function bad(why: string): never {
  throw new BadResult(why)
}

interface Facts {
  secondFace: boolean
  /** The request gave usable face photos: a picture with no face score has no overall either. */
  faceRefs: boolean
}

function score(o: Record<string, unknown>, what: string, f: Facts): PictureScore {
  for (const k of ['face', 'secondFace', 'body', 'overall', 'overallSecond']) {
    if (!inRange(o[k])) bad(`${what}: ${k} is not a number from 0 to 100, or null`)
  }
  if (f.faceRefs && o.face === null && o.overall !== null) bad(`${what}: an overall score without a face score`)
  if (!f.secondFace && (o.secondFace !== null || o.overallSecond !== null)) bad(`${what}: a second face score without the second face model`)
  if (o.secondFace === null && o.overallSecond !== null) bad(`${what}: a second overall score without a second face score`)
  const s: PictureScore = {
    face: o.face as number | null,
    secondFace: o.secondFace as number | null,
    body: o.body as number | null,
    overall: o.overall as number | null,
    overallSecond: o.overallSecond as number | null
  }
  if (typeof o.faceNote === 'string' && o.faceNote !== '') s.faceNote = o.faceNote.slice(0, 300)
  return s
}

function range(v: unknown, what: string, allowNull: boolean): [number, number] | null {
  if (v === null && allowNull) return null
  if (!Array.isArray(v) || v.length !== 2 || !isNum(v[0]) || !isNum(v[1])) bad(`${what} is not a pair of numbers`)
  return [v[0] as number, v[1] as number]
}

/**
 * Checks what the command wrote and maps it onto the test: cells aligned with run.cells, columns with run.cols.
 * `sent`: the cell indexes whose pictures were in the request. Throws BadResult (a reason for the console) when the
 * result does not fit the request.
 */
export function mapResult(raw: unknown, run: TestRun, sent: number[], now: number): LikenessResult {
  if (!isObj(raw)) bad('not an object')
  if (raw.contract !== SCORE_CONTRACT) bad('another contract')
  if (typeof raw.version !== 'string' || raw.version === '') bad('no version')
  if (typeof raw.secondFace !== 'boolean') bad('secondFace is not true or false')
  if (raw.zeroPoint !== 'baseline' && raw.zeroPoint !== 'default') bad('zeroPoint is not baseline or default')
  if (typeof raw.signature !== 'string' || raw.signature === '') bad('no signature')
  if (!Array.isArray(raw.notes) || !raw.notes.every((n) => typeof n === 'string')) bad('notes are not text')
  const refs = raw.references
  if (!isObj(refs) || !isCount(refs.faceFound) || !isCount(refs.faceUsed) || !isCount(refs.bodyFound) || !isCount(refs.bodyUsed)) bad('references are not counts')
  const sc = raw.scale
  if (!isObj(sc)) bad('no scale')
  const scale: LikenessResult['scale'] = {
    face: range(sc.face, 'scale.face', true),
    secondFace: range(sc.secondFace, 'scale.secondFace', true),
    body: range(sc.body, 'scale.body', true)
  }
  const facts: Facts = { secondFace: raw.secondFace, faceRefs: (refs.faceUsed as number) > 0 }

  // pictures: exactly the ones that were sent, each once
  const base = baselineCells(run)
  const wanted = new Set(sent.map(String))
  if (!Array.isArray(raw.images) || raw.images.length !== wanted.size) bad('the pictures do not match the request')
  const cells: (PictureScore | null)[] = run.cells.map(() => null)
  const seen = new Set<string>()
  for (const im of raw.images as unknown[]) {
    if (!isObj(im) || typeof im.id !== 'string' || !wanted.has(im.id) || seen.has(im.id)) bad('a picture is unknown or twice in the result')
    seen.add(im.id)
    cells[Number(im.id)] = score(im, `picture ${im.id}`, facts)
  }

  // groups: exactly the columns that had pictures. A group counts the pictures that are not baseline, or all of them
  // when every one is baseline (as the command does).
  const groupsWanted = new Set(sent.map((i) => String(run.cells[i].col)))
  if (!Array.isArray(raw.groups) || raw.groups.length !== groupsWanted.size) bad('the groups do not match the request')
  const byGroup = new Map<string, Record<string, unknown>>()
  const allBaseline = new Map<string, boolean>()
  for (const g of raw.groups as unknown[]) {
    if (!isObj(g) || typeof g.group !== 'string' || !groupsWanted.has(g.group) || byGroup.has(g.group)) bad('a group is unknown or twice in the result')
    const mine = sent.filter((i) => String(run.cells[i].col) === g.group)
    const counted = mine.filter((i) => !base[i])
    allBaseline.set(g.group, counted.length === 0)
    const rows = counted.length > 0 ? counted : mine
    if (!isCount(g.pictures) || g.pictures !== rows.length) bad(`group ${g.group}: the number of pictures does not match the request`)
    const faces = rows.filter((i) => cells[i]?.face !== null && cells[i]?.face !== undefined).length
    if (!isCount(g.withFace) || g.withFace > g.pictures || g.withFace < faces) bad(`group ${g.group}: withFace does not fit the pictures`)
    if (!inRange(g.min) || !inRange(g.max) || (g.min !== null && g.max !== null && g.min > g.max)) bad(`group ${g.group}: min and max are not a range`)
    score(g, `group ${g.group}`, facts)
    byGroup.set(g.group, g)
  }

  const columns: ColumnScore[] = run.cols.map((_, col) => {
    // a column is the baseline when every picture sent for it is one
    const g = byGroup.get(String(col))
    if (!g) {
      return { face: null, secondFace: null, body: null, overall: null, overallSecond: null, pictures: 0, withFace: 0, min: null, max: null, baseline: false }
    }
    return { ...score(g, `group ${col}`, facts), pictures: g.pictures as number, withFace: g.withFace as number, min: g.min as number | null, max: g.max as number | null, baseline: allBaseline.get(String(col)) === true }
  })

  return {
    at: now,
    trainerVersion: raw.version,
    secondFace: raw.secondFace,
    cells,
    columns,
    zeroPoint: raw.zeroPoint,
    references: { faceUsed: refs.faceUsed as number, faceFound: refs.faceFound as number, bodyUsed: refs.bodyUsed as number, bodyFound: refs.bodyFound as number },
    scale,
    signature: raw.signature,
    notes: (raw.notes as string[]).map((n) => n.slice(0, 500))
  }
}
