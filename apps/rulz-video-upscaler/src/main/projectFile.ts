// A project as a file (.rulzupscale), described in docs/project-file.md. It can come from a stranger, so nothing in it is
// trusted: no path is taken from it, every size is limited before it is used, and what it holds goes through cleanProject.
import { promises as fs } from 'node:fs'
import { basename, extname } from 'node:path'
import { MAX_BOXES } from '@shared/geometry'
import { MAX_TAOMATE_PHOTOS, type Photo, type Project, type SourceInfo } from '@shared/types'
import { fileProblem, UserError } from './errors'
import { isRecord } from './files'
import { withoutNotes } from './photoNotes'
import { isPicture, PHOTO_TYPES } from './photos'

export const PROJECT_TYPE = 'rulzupscale'
export const isProject = (path: string): boolean => extname(path).slice(1).toLowerCase() === PROJECT_TYPE
const APP = 'rulz-video-upscaler'
/** Goes up when an older app would lose something of a newer file. */
const FORMAT = 1
const MB = 1024 * 1024
export const MAX_FILE = 100 * MB
export const MAX_PHOTOS = 60 * MB
/** Everything but the insides of texts. JSON takes many times its size in memory when it is all brackets. */
const MAX_BARE = 16 * MB
const MAX_DEPTH = 20
const MAX_KEYS = 200_000

const DAMAGED = 'This is not a project of RulZ Video Upscaler, or it is damaged.'
const damaged = (): never => {
  throw new UserError(DAMAGED)
}

export interface FileSource {
  name: string
  kind: SourceInfo['kind']
  bytes: number
  width: number
  height: number
  stamp: string
  seconds: number
}

export interface FilePhoto {
  name: string
  type: string
  data: Buffer
}

export interface ProjectFile {
  source: FileSource
  /** As it stands in the file: for cleanProject, after `placed`. */
  project: Record<string, unknown>
  photos: Record<string, unknown>
}

// ---------- writing ----------

export interface Composed {
  text: string
  photos: number
  /** Photos whose notes could not be taken out. */
  noted: string[]
  /** Photos that are not there any more, so the file is without them. */
  missing: string[]
}

/** `read`: the bytes of a kept photo, null when it is gone. When it is there and cannot be read, nothing is saved: whoever gets the
 *  file would miss the photo and nobody would know. */
export async function composeProject(version: string, info: SourceInfo, project: Project, read: (id: string) => Promise<Buffer | null>): Promise<Composed> {
  const photos: Record<string, { name: string; type: string; data: string }> = {}
  const noted: string[] = []
  const missing: string[] = []
  const numbers = new Map<string, string | null>()
  let bytes = 0
  const take = async (photo: Photo): Promise<string | null> => {
    const before = numbers.get(photo.id)
    if (before !== undefined) return before
    const data = await read(photo.id).catch((e) => {
      throw new UserError(`${fileProblem(e, `The photo ${photo.name} could not be read`)} The file was not saved.`)
    })
    if (!data) {
      missing.push(photo.name)
      numbers.set(photo.id, null)
      return null
    }
    const clean = withoutNotes(data)
    if (!clean) noted.push(photo.name)
    const kept = clean ?? data
    bytes += kept.length
    if (bytes > MAX_PHOTOS) throw new UserError('The photos of this project are larger than 60 MB together. Remove some first, or choose smaller copies.')
    const number = String(numbers.size + 1)
    numbers.set(photo.id, number)
    photos[number] = { name: photo.name, type: extname(photo.id).slice(1), data: kept.toString('base64') }
    return number
  }
  const { stamp, boxes, taomate, ...rest } = project
  const given = []
  for (const { id: _id, photo, ...box } of boxes) given.push({ ...box, photo: photo && (await take(photo)) })
  const shown = []
  for (const { id: _id, photo, ...one } of taomate.photos) shown.push({ ...one, photo: await take(photo) })
  const { name, kind, bytes: size, width, height } = info
  const text = JSON.stringify({ app: APP, format: FORMAT, saved: version, source: { name, kind, bytes: size, width, height, stamp }, project: { ...rest, boxes: given, taomate: { ...taomate, photos: shown } }, photos })
  // What is too large to be opened again is not written.
  const data = Buffer.from(text)
  if (data.length > MAX_FILE || !isSane(data) || keysIn(given) > MAX_KEYS) throw new UserError('This project is too large for a file. Remove some boxes or photos first.')
  return { text, photos: Object.keys(photos).length, noted, missing }
}

// ---------- reading ----------

/** Looks at the brackets before JSON.parse does: a file made only of them would fill the memory. */
function isSane(data: Buffer): boolean {
  let bare = 0
  let depth = 0
  for (let at = 0; at < data.length; at++) {
    if (++bare > MAX_BARE) return false
    const c = data[at]
    if (c === 0x5b || c === 0x7b) {
      if (++depth > MAX_DEPTH) return false
    } else if (c === 0x5d || c === 0x7d) depth--
    else if (c === 0x22) {
      for (;;) {
        at = data.indexOf(0x22, at + 1)
        if (at < 0) return false
        let slashes = 0
        while (data[at - 1 - slashes] === 0x5c) slashes++
        if (slashes % 2 === 0) break
      }
    }
  }
  return true
}

const keysIn = (boxes: readonly unknown[]): number => boxes.reduce((sum: number, b) => sum + (isRecord(b) && isRecord(b.keys) ? Object.keys(b.keys).length : 0), 0)
const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : [])
const within = (v: unknown, low: number, high: number): number => (typeof v === 'number' && v >= low && v <= high ? v : damaged())

export function parseProject(data: Buffer): ProjectFile {
  if (!isSane(data)) return damaged()
  let v: unknown
  try {
    v = JSON.parse(data.toString('utf8').replace(/^\uFEFF/, ''))
  } catch {
    return damaged()
  }
  if (!isRecord(v) || v.app !== APP || !Number.isInteger(v.format) || (v.format as number) < 1) return damaged()
  if ((v.format as number) > FORMAT) throw new UserError('This project was made with a newer version of the app. Update the app first.')
  const { source: s, project: p } = v
  if (!isRecord(s) || !isRecord(p) || !isRecord(p.clock) || (s.kind !== 'video' && s.kind !== 'image')) return damaged()
  const clock = { frames: within(p.clock.frames, 1, 1e8), fps: within(p.clock.fps, s.kind === 'image' ? 0 : 1e-6, 1000), start: within(p.clock.start, 0, 1e7) }
  for (const many of [list(p.cuts), list(p.skipped)]) if (many.length > 100_000) return damaged()
  if (keysIn(list(p.boxes)) > MAX_KEYS) return damaged()
  return {
    source: {
      name: typeof s.name === 'string' ? s.name : '',
      kind: s.kind,
      bytes: within(s.bytes, 0, 1e15),
      width: within(s.width, 1, 1e5),
      height: within(s.height, 1, 1e5),
      stamp: typeof s.stamp === 'string' ? s.stamp : '',
      seconds: s.kind === 'image' ? 0 : clock.frames / clock.fps
    },
    project: p,
    photos: isRecord(v.photos) ? v.photos : {}
  }
}

export async function readProject(path: string): Promise<ProjectFile> {
  const name = basename(path)
  let data: Buffer
  try {
    const file = await fs.open(path, 'r')
    try {
      const { size } = await file.stat()
      if (size > MAX_FILE) throw new UserError(`${name} is larger than 100 MB, so it is not a project of this app.`)
      data = Buffer.alloc(size)
      let at = 0
      for (let got = 1; at < size && got > 0; at += got) got = (await file.read(data, at, size - at, at)).bytesRead
      data = data.subarray(0, at)
    } finally {
      await file.close()
    }
  } catch (e) {
    throw e instanceof UserError ? e : new UserError(fileProblem(e, `${name} could not be opened`))
  }
  return parseProject(data)
}

const DEVICE = /^(con|prn|aux|nul|conin\$|conout\$|com[0-9¹²³]|lpt[0-9¹²³]) *(\.|$)/i

/** A plain file name on Windows, checked on the text alone: nothing that leads to another folder, a server, a device or a
 *  hidden stream of a file. */
export const isPlainName = (name: string): boolean => name.length <= 255 && !/[\p{Cc}\p{Cs}<>:"/\\|?*]/u.test(name) && !/^$|^\.+$|[. ]$/.test(name) && !DEVICE.test(name)

// ---------- does it belong to this video ----------

const lengthOf = (seconds: number): string => (seconds < 59.95 ? `${Number(seconds.toFixed(1))} seconds` : `${Math.floor(Math.round(seconds) / 60)} min ${Math.round(seconds) % 60} s`)
const shapeOf = (s: Pick<SourceInfo, 'kind' | 'width' | 'height' | 'seconds'>): string => `${s.width} x ${s.height}${s.kind === 'image' ? '' : ` and ${lengthOf(s.seconds)}`}`

const near = (a: number, b: number, share: number): boolean => Math.abs(a - b) <= share * Math.max(a, b)

/** same: the very file. alike: another one that the boxes fit on. Anything else is a sentence that says what does not fit. */
export function fits(source: FileSource, info: SourceInfo): 'same' | 'alike' | { no: string } {
  const what = (kind: SourceInfo['kind']): string => (kind === 'image' ? 'picture' : 'video')
  if (source.kind !== info.kind) return { no: `This project was made for a ${what(source.kind)}, and ${info.name} is a ${what(info.kind)}.` }
  if (source.bytes === info.bytes && source.width === info.width && source.height === info.height) return 'same'
  if (near(source.width / source.height, info.width / info.height, 0.01) && (info.kind === 'image' || near(source.seconds, info.seconds, 0.02))) return 'alike'
  return { no: `This project was made for a ${what(source.kind)} of ${shapeOf(source)}. ${info.name} has ${shapeOf(info)}, so the boxes would not fit.` }
}

/** Thousands of shots in a video that is not that long are a trap: they would freeze the window. Then the cuts are looked for again. The
 *  length alone says nothing, as the first look at a file is often wrong about it. */
export function cutsFit({ source, project }: ProjectFile, info: SourceInfo): boolean {
  return list(project.cuts).length <= 1000 || near(source.seconds, info.seconds, 0.05)
}

/** The project of the file for a source: boxes at its size, with photos the app keeps itself and ids it made itself. `keep`
 *  stores a photo; it is asked only for photos that are used. */
export async function placed(file: ProjectFile, info: SourceInfo, keep: (photo: FilePhoto) => Promise<Photo>): Promise<Record<string, unknown>> {
  const { project, source } = file
  const [sx, sy] = [info.width / source.width, info.height / source.height]
  const moved = (at: unknown): unknown => (Array.isArray(at) && typeof at[0] === 'number' && typeof at[1] === 'number' ? [at[0] * sx, at[1] * sy] : null)
  const kept = new Map<unknown, Photo | null>()
  let bytes = 0
  const photoOf = async (number: unknown): Promise<Photo | null> => {
    if (typeof number !== 'string') return null
    if (!kept.has(number)) {
      const given = Object.hasOwn(file.photos, number) ? file.photos[number] : null
      let photo: Photo | null = null
      if (isRecord(given) && typeof given.data === 'string' && typeof given.type === 'string' && PHOTO_TYPES.includes(given.type)) {
        const data = Buffer.from(given.data, 'base64')
        bytes += data.length
        if (bytes > MAX_PHOTOS) return damaged()
        if (isPicture(data)) photo = await keep({ name: typeof given.name === 'string' ? given.name.slice(0, 200) : '', type: given.type, data })
      }
      kept.set(number, photo)
    }
    return kept.get(number) ?? null
  }
  const boxes = []
  for (const [i, b] of list(project.boxes).slice(0, MAX_BOXES).entries()) {
    if (isRecord(b)) boxes.push({ ...b, id: `b${i + 1}`, photo: await photoOf(b.photo), keys: isRecord(b.keys) ? Object.fromEntries(Object.entries(b.keys).map(([f, at]) => [f, moved(at)])) : null })
  }
  const taomate = isRecord(project.taomate) ? project.taomate : {}
  const photos = []
  for (const [i, p] of list(taomate.photos).slice(0, MAX_TAOMATE_PHOTOS).entries()) if (isRecord(p)) photos.push({ ...p, id: `t${i + 1}`, photo: await photoOf(p.photo) })
  return { ...project, boxes, taomate: { ...taomate, photos } }
}

/** What did not survive, as a sentence, or ''. */
export function lostIn(file: ProjectFile, project: Project): string {
  const given = list(file.project.boxes)
  const boxes = given.length - project.boxes.length
  // `placed` numbered the boxes by their place in the file. A box that is gone took its photo with it.
  const bare = project.boxes.filter((b) => !b.photo && typeof (given[Number(b.id.slice(1)) - 1] as Record<string, unknown>).photo === 'string').length
  const photos = bare + list(isRecord(file.project.taomate) ? file.project.taomate.photos : null).length - project.taomate.photos.length
  const parts = [boxes > 0 && `${boxes} ${boxes === 1 ? 'box' : 'boxes'}`, photos > 0 && `${photos} ${photos === 1 ? 'photo' : 'photos'}`].filter(Boolean)
  return parts.length === 0 ? '' : `${parts.join(' and ')} in this project could not be used and ${boxes + photos === 1 ? 'was' : 'were'} left out.`
}
