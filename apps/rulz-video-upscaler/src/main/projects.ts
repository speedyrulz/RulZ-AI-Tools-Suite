// What the person set up for each source, kept by the source's stamp in projects.json, so that opening a file again brings
// it back. A project that comes from the window or from the file is checked field by field.
import { cleanCuts, clockOf, MAX_ALL_KEYS, MAX_BOXES, MAX_KEYS, retime, sameClock } from '@shared/geometry'
import { MAX_TAOMATE_PHOTOS, MAX_TAOMATE_TEXT, NO_SKIN, REPAINT, SKIN_MOST_SEED, SKINS, type Box, type Clock, type How, type Mode, type Photo, type Project, type SizeId, type Skin, type SourceInfo, type Speed, type Taomate, type TaomatePhoto } from '@shared/types'
import { isFullPath, isRecord, JsonFile } from './files'
import { PHOTO_IDS } from './photos'

const KEEP = 200
const MODES: readonly Mode[] = ['upscale', 'objects', 'hdr', 'taomate', 'skin']
const SPEEDS: readonly Speed[] = ['fast', 'full']
const SIZE_IDS: readonly SizeId[] = ['fullhd', '2k']
const HOWS: readonly How[] = ['one', 'apart']

type Options = Pick<Project, 'mode' | 'speed' | 'size' | 'how' | 'faithful'>
const FIRST: Options = { mode: 'upscale', speed: 'fast', size: 'fullhd', how: 'one', faithful: true }

const oneOf = <T>(allowed: readonly T[], value: unknown, otherwise: T): T => (allowed.includes(value as T) ? (value as T) : otherwise)
const isNumber = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const between = (v: unknown, low: number, high: number, otherwise: number): number => (isNumber(v) ? Math.min(Math.max(v, low), high) : otherwise)
const text = (v: unknown, max: number): string => (typeof v === 'string' ? v.slice(0, max) : '')

const options = (v: unknown, image: boolean): Options => {
  const given = isRecord(v) ? v : {}
  const mode = oneOf(MODES, given.mode, FIRST.mode)
  return {
    // HDR and TaoMate are for videos, and a picture has only one shot.
    mode: image && (mode === 'hdr' || mode === 'taomate') ? 'upscale' : mode,
    speed: oneOf(SPEEDS, given.speed, FIRST.speed),
    size: oneOf(SIZE_IDS, given.size, FIRST.size),
    how: image ? 'one' : oneOf(HOWS, given.how, FIRST.how),
    faithful: typeof given.faithful === 'boolean' ? given.faithful : FIRST.faithful
  }
}

export type FindPhoto = (id: unknown, name: unknown) => Promise<Photo | null>

/** The clock a project was made by; without one it is the source's. */
export function cleanClock(v: unknown, info: SourceInfo): Clock {
  if (!isRecord(v) || !isNumber(v.frames) || v.frames < 1 || !isNumber(v.fps) || v.fps <= 0 || !isNumber(v.start) || v.start < 0) return clockOf(info)
  return { frames: Math.trunc(v.frames), fps: v.fps, start: v.start, counted: v.counted === true }
}

async function cleanBox(given: unknown, info: SourceInfo, frames: number, findPhoto: FindPhoto): Promise<Box | null> {
  if (!isRecord(given) || typeof given.id !== 'string' || !/^[\w-]{1,64}$/.test(given.id) || !isRecord(given.keys)) return null
  const keys: Box['keys'] = {}
  let count = 0
  for (const [frame, at] of Object.entries(given.keys)) {
    if (!/^\d{1,9}$/.test(frame) || Number(frame) >= Math.max(frames, 1) || !Array.isArray(at) || !isNumber(at[0]) || !isNumber(at[1])) continue
    keys[String(Number(frame))] = [between(at[0], 0, info.width, 0), between(at[1], 0, info.height, 0)]
    if (++count === MAX_KEYS) break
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

async function cleanTaomate(given: unknown, findPhoto: FindPhoto): Promise<Taomate> {
  const v = isRecord(given) ? given : {}
  const photos: TaomatePhoto[] = []
  for (const one of Array.isArray(v.photos) ? v.photos.slice(0, MAX_TAOMATE_PHOTOS) : []) {
    if (!isRecord(one) || typeof one.id !== 'string' || !/^[\w-]{1,64}$/.test(one.id) || !isRecord(one.photo) || photos.some((p) => p.id === one.id)) continue
    const photo = await findPhoto(one.photo.id, one.photo.name)
    if (photo) photos.push({ id: one.id, photo, text: text(one.text, MAX_TAOMATE_TEXT), shot: isNumber(one.shot) && one.shot >= 0 ? Math.trunc(one.shot) : null })
  }
  return { photos, text: text(v.text, 2000), repaint: between(v.repaint, REPAINT.min, REPAINT.max, REPAINT.start) }
}

export function cleanSkin(given: unknown): Skin {
  const v = isRecord(given) ? given : {}
  const share = (key: 'sharp' | 'strength' | 'pores' | 'lines' | 'freckles' | 'shine'): number => between(v[key], 0, 2, NO_SKIN[key])
  return {
    on: v.on === true, who: oneOf(SKINS, v.who, NO_SKIN.who), sharp: share('sharp'), strength: share('strength'), pores: share('pores'), lines: share('lines'),
    freckles: share('freckles'), shine: share('shine'), seed: Math.trunc(between(v.seed, 0, SKIN_MOST_SEED, 0))
  }
}

/** The settings as the engine takes them. */
export const skinFields = ({ on: _on, ...skin }: Skin): Omit<Skin, 'on'> => skin

/** A clean copy of a project for this source and its clock; what is not usable in it is left out. */
export async function cleanProject(given: unknown, info: SourceInfo, findPhoto: FindPhoto): Promise<Project> {
  const v = isRecord(given) ? given : {}
  const numbers = (list: unknown): number[] | null => (Array.isArray(list) ? list.filter(isNumber).slice(0, 100_000) : null)
  const found = info.kind === 'image' ? [0] : numbers(v.cuts)
  const clock = info.kind === 'image' ? clockOf(info) : cleanClock(v.clock, info)
  const cuts = found && cleanCuts(found, clock.frames)
  const boxes: Box[] = []
  const ids = new Set<string>()
  const starts = new Set(cuts)
  let places = 0
  for (const one of Array.isArray(v.boxes) ? v.boxes.slice(0, MAX_BOXES) : []) {
    const box = await cleanBox(one, info, clock.frames, findPhoto)
    if (!box || ids.has(box.id)) continue
    places += Object.keys(box.keys).length
    if (places > MAX_ALL_KEYS) break
    ids.add(box.id)
    boxes.push(box)
  }
  const project: Project = {
    stamp: info.stamp,
    clock: { ...clockOf(info), counted: info.counted || (clock.counted && sameClock(clock, info)) },
    ...options(v, info.kind === 'image'),
    cuts,
    // A single shot has no tick to switch it on again.
    skipped: cuts && cuts.length > 1 ? [...new Set(numbers(v.skipped) ?? [])].filter((s) => starts.has(s)) : [],
    boxes,
    taomate: await cleanTaomate(v.taomate, findPhoto),
    skin: cleanSkin(v.skin)
  }
  return withoutLone(retime(project, clock, info))
}

/** The only shot there is cannot be left out: the window shows no tick for it. */
export const withoutLone = (project: Project): Project => (project.cuts && project.cuts.length < 2 && project.skipped.length > 0 ? { ...project, skipped: [] } : project)

/** What the file says now, with a clock that somebody counted before in its place. */
export const atClock = (told: SourceInfo, clock: Clock): SourceInfo => (!told.counted && clock.counted ? { ...told, ...clock, counted: false, seconds: clock.frames / clock.fps } : told)

interface Saved {
  projects: Record<string, unknown>[]
  last: unknown
}

export class Projects {
  private readonly file: JsonFile
  private saved: Saved

  constructor(path: string) {
    this.file = new JsonFile(path)
    this.file.dropHalves()
    const read = this.file.read()
    // Something else in the file is damage too: its photos must not be tidied away.
    if (read !== null && (!isRecord(read) || !Array.isArray(read.projects))) this.file.keepDamaged()
    const list = isRecord(read) && Array.isArray(read.projects) ? read.projects : []
    this.saved = { projects: list.filter((p) => isRecord(p) && typeof p.stamp === 'string').slice(-KEEP), last: isRecord(read) ? read.last : null }
  }

  /** The kept project of a source, or a new one with the options used last. The clock of a file that was looked at before is
   *  better than what the file says now. */
  async open(told: SourceInfo, findPhoto: FindPhoto): Promise<{ info: SourceInfo; project: Project }> {
    const kept = this.saved.projects.findLast((p) => p.stamp === told.stamp)
    if (kept) kept.path = told.path // it may have been moved
    const info = atClock(told, cleanClock(kept?.clock, told))
    return { info, project: await cleanProject(kept ?? this.saved.last, info, findPhoto) }
  }

  has(stamp: string): boolean {
    return this.saved.projects.some((p) => p.stamp === stamp)
  }

  /** Where a source was when it was open the last time. Only known here, never told to the window or to a project file. */
  pathOf(stamp: string): string | null {
    const path = this.saved.projects.findLast((p) => p.stamp === stamp)?.path
    return isFullPath(path) ? path : null
  }

  /** The cuts the app found in a source, so that changes by hand can be told from them. Like `path` only known here. */
  foundIn(stamp: string): number[] | null {
    const found = this.saved.projects.findLast((p) => p.stamp === stamp)?.found
    return Array.isArray(found) ? found : null
  }

  /** Kept in memory at once; rejects when the file could not be written. `path`: where the source is, without one it stays
   *  where it was. `found`: the cuts as the app found them itself. */
  save(project: Project, path = this.pathOf(project.stamp), found = this.foundIn(project.stamp)): Promise<void> {
    // The address of a photo only counts until the app is closed.
    const boxes = project.boxes.map((b) => ({ ...b, photo: b.photo && { id: b.photo.id, name: b.photo.name } }))
    const taomate = { ...project.taomate, photos: project.taomate.photos.map((p) => ({ ...p, photo: { id: p.photo.id, name: p.photo.name } })) }
    const { mode, speed, size, how } = project  // staying true to the clip starts on for every file, and Real skin off
    this.saved = {
      projects: [...this.saved.projects.filter((p) => p.stamp !== project.stamp), { ...project, boxes, taomate, path, found }].slice(-KEEP),
      last: { mode, speed, size, how, skin: { ...project.skin, on: false } }
    }
    return this.file.write(this.saved)
  }

  /** Takes these photos out of every project. It counts at once; rejects when the file could not be written. */
  withoutPhoto(ids: readonly unknown[]): Promise<void> {
    const isIt = (v: unknown): boolean => isRecord(v) && isRecord(v.photo) && ids.includes(v.photo.id)
    // They are checked when they are opened, so anything can be in here.
    const projects = this.saved.projects.map((p) => ({
      ...p,
      ...(Array.isArray(p.boxes) ? { boxes: p.boxes.map((b) => (isIt(b) ? { ...b, photo: null } : b)) } : {}),
      ...(isRecord(p.taomate) && Array.isArray(p.taomate.photos) ? { taomate: { ...p.taomate, photos: p.taomate.photos.filter((t) => !isIt(t)) } } : {})
    }))
    this.saved = { ...this.saved, projects }
    return this.file.write(this.saved)
  }

  clear(): Promise<void> {
    this.saved = { projects: [], last: null }
    return this.file.wipe(this.saved)
  }

  /** null when that is not known: the saved projects were damaged. Whoever repairs the .bak needs its photos, so they count as used
   *  for as long as it is there. */
  usedPhotos(): Set<string> | null {
    const old = this.file.inBackup(PHOTO_IDS)
    if (!this.file.sure || !old) return null
    const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : [])
    const withPhotos = this.saved.projects.flatMap((p) => [...list(p.boxes), ...(isRecord(p.taomate) ? list(p.taomate.photos) : [])])
    return new Set([...old, ...withPhotos.flatMap((b) => (isRecord(b) && isRecord(b.photo) && typeof b.photo.id === 'string' ? [b.photo.id] : []))])
  }

  idle(): Promise<void> {
    return this.file.idle()
  }
}
