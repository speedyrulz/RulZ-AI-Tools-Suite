// The request the scoring command gets for a grid, and the result it writes turned into likeness.json. Image ids are
// cell indexes as strings, groups are groupKey(). The result is checked before it is trusted.
import { groupKey, MAX_REFERENCES, SCORE_CONTRACT } from '@shared/likeness'
import type { GridJob } from '@shared/grid'
import { isScore, LIKENESS_VERSION, readScore, type FileStamp, type LikenessFile, type StoredGroup, type StoredImage, type UsedPhoto } from './store'

/** One image of a grid as it was when it was sent. */
export interface SentImage extends FileStamp {
  /** Index in job.cells. */
  index: number
  file: string
}

/** `baseline`: the groups made without any LoRA (baselineGroups). */
export function buildRequest(job: GridJob, images: SentImage[], baseline: Set<string>, photos: string[], pathOf: (file: string) => string): Record<string, unknown> {
  return {
    contract: SCORE_CONTRACT,
    faceReferences: photos,
    bodyReferences: photos,
    maxReferences: MAX_REFERENCES,
    secondFace: true,
    images: images.map((im) => {
      const group = groupKey(job.request, job.cells[im.index])
      return { id: String(im.index), path: pathOf(im.file), group, baseline: baseline.has(group) }
    })
  }
}

export class BadResult extends Error {}

function bad(why: string): never {
  throw new BadResult(why)
}

const isObj = (x: unknown): x is Record<string, unknown> => !!x && typeof x === 'object' && !Array.isArray(x)
const isCount = (x: unknown): x is number => typeof x === 'number' && Number.isInteger(x) && x >= 0

/** Throws BadResult when what the command wrote does not fit what was sent. */
export function mapResult(raw: unknown, job: GridJob, sent: SentImage[], baseline: Set<string>, photos: UsedPhoto[], at: number, appVersion: string): LikenessFile {
  if (!isObj(raw)) bad('not an object')
  if (raw.contract !== SCORE_CONTRACT) bad('another contract')
  if (typeof raw.version !== 'string' || raw.version === '') bad('no version')
  if (typeof raw.secondFace !== 'boolean') bad('secondFace is not true or false')
  if (raw.zeroPoint !== 'baseline' && raw.zeroPoint !== 'default') bad('zeroPoint is not baseline or default')
  if (typeof raw.signature !== 'string' || raw.signature === '') bad('no signature')
  if (!Array.isArray(raw.notes) || !raw.notes.every((n) => typeof n === 'string')) bad('notes are not text')
  const refs = raw.references
  if (!isObj(refs) || !isCount(refs.faceFound) || !isCount(refs.faceUsed) || !isCount(refs.bodyFound) || !isCount(refs.bodyUsed)) bad('references are not counts')
  const secondFace = raw.secondFace
  const faceRefs = refs.faceUsed > 0

  const score = (o: Record<string, unknown>, what: string) => {
    const s = readScore(o)
    if (!s) bad(`${what}: a score is not a number from 0 to 100, or null`)
    if (faceRefs && s.face === null && s.overall !== null) bad(`${what}: an overall score without a face score`)
    if (!secondFace && (s.secondFace !== null || s.overallSecond !== null)) bad(`${what}: a second face score without the second face model`)
    return s
  }

  // images: exactly the ones that were sent, each once
  const wanted = new Map(sent.map((im) => [String(im.index), im]))
  if (!Array.isArray(raw.images) || raw.images.length !== wanted.size) bad('the images do not match the request')
  const images: StoredImage[] = []
  const faces = new Set<string>()
  const seen = new Set<string>()
  for (const v of raw.images as unknown[]) {
    if (!isObj(v) || typeof v.id !== 'string' || seen.has(v.id)) bad('an image is unknown or twice in the result')
    const im = wanted.get(v.id)
    if (!im) bad('an image is unknown or twice in the result')
    seen.add(v.id)
    const s = score(v, `image ${v.id}`)
    if (s.face !== null) faces.add(v.id)
    images.push({ file: im.file, size: im.size, mtimeMs: im.mtimeMs, ...s })
  }

  // groups: exactly the ones that had images
  const members = new Map<string, SentImage[]>()
  for (const im of sent) {
    const key = groupKey(job.request, job.cells[im.index])
    members.set(key, [...(members.get(key) ?? []), im])
  }
  if (!Array.isArray(raw.groups) || raw.groups.length !== members.size) bad('the groups do not match the request')
  const groups: StoredGroup[] = []
  const done = new Set<string>()
  for (const g of raw.groups as unknown[]) {
    if (!isObj(g) || typeof g.group !== 'string' || done.has(g.group)) bad('a group is unknown or twice in the result')
    const mine = members.get(g.group)
    if (!mine) bad('a group is unknown or twice in the result')
    done.add(g.group)
    if (!isCount(g.pictures) || g.pictures !== mine.length) bad(`group ${g.group}: the number of images does not match the request`)
    const withFace = mine.filter((im) => faces.has(String(im.index))).length
    if (!isCount(g.withFace) || g.withFace > g.pictures || g.withFace < withFace) bad(`group ${g.group}: withFace does not fit the images`)
    if (!isScore(g.min) || !isScore(g.max) || (g.min !== null && g.max !== null && g.min > g.max)) bad(`group ${g.group}: min and max are not a range`)
    groups.push({ files: mine.map((im) => im.file), pictures: g.pictures, withFace: g.withFace, min: g.min, max: g.max, baseline: baseline.has(g.group), ...score(g, `group ${g.group}`) })
  }

  return {
    version: LIKENESS_VERSION,
    app: 'RulZ Model Merger',
    appVersion,
    at,
    trainerVersion: raw.version,
    secondFace,
    zeroPoint: raw.zeroPoint,
    faceUsed: refs.faceUsed,
    faceFound: refs.faceFound,
    bodyUsed: refs.bodyUsed,
    bodyFound: refs.bodyFound,
    signature: raw.signature,
    photos,
    notes: (raw.notes as string[]).map((n) => n.slice(0, 500)),
    images,
    groups
  }
}
