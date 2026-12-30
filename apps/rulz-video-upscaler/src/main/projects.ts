// What the person set up for each source, kept by the source's stamp in projects.json, so that opening a file again brings
// it back. A project that comes from the window or from the file is checked field by field.
import { cleanCuts } from '@shared/geometry'
import type { Box, How, Mode, Photo, Project, SizeId, SourceInfo, Speed } from '@shared/types'
import { isRecord, JsonFile } from './files'

const KEEP = 200
const MAX_BOXES = 50
const MODES: readonly Mode[] = ['upscale', 'objects', 'hdr']
const SPEEDS: readonly Speed[] = ['fast', 'full']
const SIZE_IDS: readonly SizeId[] = ['fullhd', '2k']
const HOWS: readonly How[] = ['one', 'apart']

type Options = Pick<Project, 'mode' | 'speed' | 'size' | 'how'>
const FIRST: Options = { mode: 'upscale', speed: 'fast', size: 'fullhd', how: 'one' }

const oneOf = <T>(allowed: readonly T[], value: unknown, otherwise: T): T => (allowed.includes(value as T) ? (value as T) : otherwise)
const isNumber = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const between = (v: unknown, low: number, high: number, otherwise: number): number => (isNumber(v) ? Math.min(Math.max(v, low), high) : otherwise)
const text = (v: unknown, max: number): string => (typeof v === 'string' ? v.slice(0, max) : '')

const options = (v: unknown, image: boolean): Options => {
  const given = isRecord(v) ? v : {}
  const mode = oneOf(MODES, given.mode, FIRST.mode)
  return {
    // A picture has no HDR video to become, and only one shot.
    mode: image && mode === 'hdr' ? 'upscale' : mode,
    speed: oneOf(SPEEDS, given.speed, FIRST.speed),
    size: oneOf(SIZE_IDS, given.size, FIRST.size),
    how: image ? 'one' : oneOf(HOWS, given.how, FIRST.how)
  }
}

export type FindPhoto = (id: unknown, name: unknown) => Promise<Photo | null>

async function cleanBox(given: unknown, info: SourceInfo, findPhoto: FindPhoto): Promise<Box | null> {
  if (!isRecord(given) || typeof given.id !== 'string' || !/^[\w-]{1,64}$/.test(given.id) || !isRecord(given.keys)) return null
  const keys: Box['keys'] = {}
  for (const [frame, at] of Object.entries(given.keys)) {
    if (!/^\d{1,9}$/.test(frame) || Number(frame) >= Math.max(info.frames, 1) || !Array.isArray(at) || !isNumber(at[0]) || !isNumber(at[1])) continue
    keys[String(Number(frame))] = [between(at[0], 0, info.width, 0), between(at[1], 0, info.height, 0)]
  }
  if (Object.keys(keys).length === 0) return null
  return {
    id: given.id,
    name: text(given.name, 80),
    text: text(given.text, 2000),
    photo: isRecord(given.photo) ? await findPhoto(given.photo.id, given.photo.name) : null,
    size: between(given.size, 0.05, 1, 0.2),
    trust: between(given.trust, 0.4, 1, 1),
    moves: given.moves === true,
    keys
  }
}

/** A clean copy of a project for this source; what is not usable in it is left out. */
export async function cleanProject(given: unknown, info: SourceInfo, findPhoto: FindPhoto): Promise<Project> {
  const v = isRecord(given) ? given : {}
  const numbers = (list: unknown): number[] | null => (Array.isArray(list) ? list.filter(isNumber).slice(0, 100_000) : null)
  const found = info.kind === 'image' ? [0] : numbers(v.cuts)
  const cuts = found && cleanCuts(found, info.frames)
  const boxes: Box[] = []
  for (const one of Array.isArray(v.boxes) ? v.boxes.slice(0, MAX_BOXES) : []) {
    const box = await cleanBox(one, info, findPhoto)
    if (box && !boxes.some((b) => b.id === box.id)) boxes.push(box)
  }
  return {
    stamp: info.stamp,
    ...options(v, info.kind === 'image'),
    cuts,
    skipped: [...new Set(numbers(v.skipped) ?? [])].filter((s) => !!cuts?.includes(s)),
    boxes
  }
}

interface Saved {
  projects: Record<string, unknown>[]
  last: unknown
}

export class Projects {
  private readonly file: JsonFile
  private saved: Saved

  constructor(path: string) {
    this.file = new JsonFile(path)
    const read = this.file.read()
    const list = isRecord(read) && Array.isArray(read.projects) ? read.projects : []
    this.saved = { projects: list.filter((p) => isRecord(p) && typeof p.stamp === 'string').slice(-KEEP), last: isRecord(read) ? read.last : null }
  }

  /** The kept project of a source, or a new one with the options used last. */
  open(info: SourceInfo, findPhoto: FindPhoto): Promise<Project> {
    const kept = this.saved.projects.findLast((p) => p.stamp === info.stamp)
    return cleanProject(kept ?? this.saved.last, info, findPhoto)
  }

  /** Kept in memory at once; rejects when the file could not be written. */
  save(project: Project): Promise<void> {
    // The address of a photo only counts until the app is closed.
    const boxes = project.boxes.map((b) => ({ ...b, photo: b.photo && { id: b.photo.id, name: b.photo.name } }))
    const { mode, speed, size, how } = project
    this.saved = {
      projects: [...this.saved.projects.filter((p) => p.stamp !== project.stamp), { ...project, boxes }].slice(-KEEP),
      last: { mode, speed, size, how }
    }
    return this.file.write(this.saved)
  }

  /** null when that is not known: the saved projects were damaged, and whoever repairs them needs their photos. */
  usedPhotos(): Set<string> | null {
    if (this.file.damaged) return null
    const boxes = this.saved.projects.flatMap((p) => (Array.isArray(p.boxes) ? p.boxes : []))
    return new Set(boxes.flatMap((b) => (isRecord(b) && isRecord(b.photo) && typeof b.photo.id === 'string' ? [b.photo.id] : [])))
  }

  idle(): Promise<void> {
    return this.file.idle()
  }
}
