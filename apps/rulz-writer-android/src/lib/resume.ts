// "Where was I": the last project and scene per computer, and the place in each scene. Pure, so it can be tested.

export const PLACES_KEPT = 200
/** How much text on each side of the cursor is kept, to find the spot again after the text changed. */
export const CONTEXT = 40

export interface Cursor {
  at: number
  before: string
  after: string
}

export interface Place {
  projectId?: string
  scrollTop: number
  scrollHeight: number
  /** The text size and line spacing the scroll was seen with. */
  size: string
  /** Only once the owner tapped or typed in the scene. */
  cursor?: Cursor
  /** When it was last seen: the oldest are forgotten first. */
  at: number
}

export interface LastPlace {
  folder: string
  projectId?: string
  sceneId: string
  sceneTitle: string
}

export interface ResumeData {
  /** By computer: what the Continue card opens. */
  last: Record<string, LastPlace>
  /** By computer and folder: the scene a project opens on. */
  scenes: Record<string, LastPlace>
  /** By computer, folder and file. */
  places: Record<string, Place>
  /** By folder only: the last scenes of the version before, until the folder is written in again. */
  legacy: Record<string, string>
}

export const EMPTY_RESUME: ResumeData = { last: {}, scenes: {}, places: {}, legacy: {} }

export const folderKey = (computerId: string, folder: string): string => `${computerId}\n${folder}`
export const placeKey = (computerId: string, folder: string, path: string): string => `${computerId}\n${folder}\n${path}`

export function cursorAt(text: string, at: number): Cursor {
  return { at, before: text.slice(Math.max(0, at - CONTEXT), at), after: text.slice(at, at + CONTEXT) }
}

/**
 * Where the cursor goes in `text`: the same offset when the text around it still matches, else the one other place it
 * matches, else nowhere. A side shorter than CONTEXT reached the edge of the text, so it only matches at that edge.
 */
export function findCursor(text: string, c: Cursor): number | null {
  const around = c.before + c.after
  const fits = (p: number): boolean =>
    p >= c.before.length &&
    text.startsWith(around, p - c.before.length) &&
    (c.before.length >= CONTEXT || p === c.before.length) &&
    (c.after.length >= CONTEXT || p + c.after.length === text.length)
  if (fits(c.at)) return c.at
  // Only the end was saved: the one place left for it is the end of the text.
  if (c.after.length < CONTEXT) {
    const p = text.length - c.after.length
    return fits(p) ? p : null
  }
  let found: number | null = null
  for (let i = text.indexOf(around); i >= 0; i = text.indexOf(around, i + 1)) {
    if (!fits(i + c.before.length)) continue
    if (found !== null) return null
    found = i + c.before.length
  }
  return found
}

/** What is needed of the text box. */
export interface PlaceBox {
  value: string
  scrollTop: number
  scrollHeight: number
  selectionEnd: number
  setSelectionRange: (from: number, to: number) => void
}

/** The place as the box shows it now. `cursor` false (only scrolled): the cursor saved before stays. */
export function placeNow(box: PlaceBox, before: Place | undefined, o: { projectId?: string; size: string; cursor: boolean }, now: number): Place {
  const cursor = o.cursor ? cursorAt(box.value, box.selectionEnd) : before?.cursor
  return {
    ...(o.projectId !== undefined ? { projectId: o.projectId } : {}),
    scrollTop: box.scrollTop,
    scrollHeight: box.scrollHeight,
    size: o.size,
    ...(cursor ? { cursor } : {}),
    at: now
  }
}

/** Puts the box back where it was, without focusing it. Gives where the cursor went, null when it was not moved. */
export function applyPlace(box: PlaceBox, place: Place, size: string): number | null {
  const at = place.cursor ? findCursor(box.value, place.cursor) : null
  if (at !== null) box.setSelectionRange(at, at)
  const scale = place.size !== size && place.scrollHeight > 0 ? box.scrollHeight / place.scrollHeight : 1
  box.scrollTop = Math.round(place.scrollTop * scale)
  return at
}

/** Another project in the folder by now: what was kept is not about it. */
const same = (kept: string | undefined, now: string | undefined): boolean => kept === undefined || now === undefined || kept === now

export function sceneFor(data: ResumeData, computerId: string, folder: string, projectId: string | undefined): string | undefined {
  const kept = data.scenes[folderKey(computerId, folder)]
  if (kept) return same(kept.projectId, projectId) ? kept.sceneId : undefined
  return data.legacy[folder]
}

export function placeFor(data: ResumeData, key: string, projectId: string | undefined): Place | undefined {
  const kept = data.places[key]
  return kept && same(kept.projectId, projectId) ? kept : undefined
}

export function withLast(data: ResumeData, computerId: string, last: LastPlace): ResumeData {
  const { [last.folder]: _old, ...legacy } = data.legacy
  return { ...data, legacy, last: { ...data.last, [computerId]: last }, scenes: { ...data.scenes, [folderKey(computerId, last.folder)]: last } }
}

function pruned(places: Record<string, Place>): Record<string, Place> {
  const all = Object.entries(places)
  if (all.length <= PLACES_KEPT) return places
  return Object.fromEntries(all.sort((a, b) => b[1].at - a[1].at).slice(0, PLACES_KEPT))
}

export function withPlace(data: ResumeData, key: string, place: Place): ResumeData {
  return { ...data, places: pruned({ ...data.places, [key]: place }) }
}

/** What was read from the phone joined with what was noted before it could be read (which is newer). */
export function mergeResume(stored: ResumeData, memory: ResumeData): ResumeData {
  // A scene that was only scrolled meanwhile keeps the cursor stored for it.
  const places = { ...stored.places }
  for (const [key, p] of Object.entries(memory.places)) {
    const cursor = p.cursor ?? placeFor(stored, key, p.projectId)?.cursor
    places[key] = cursor ? { ...p, cursor } : p
  }
  const legacy = { ...stored.legacy, ...memory.legacy }
  for (const s of Object.values(memory.scenes)) delete legacy[s.folder]
  return {
    last: { ...stored.last, ...memory.last },
    scenes: { ...stored.scenes, ...memory.scenes },
    places: pruned(places),
    legacy
  }
}

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)
const isText = (v: unknown): v is string => typeof v === 'string'
const isLast = (v: unknown): boolean => isObject(v) && isText(v.folder) && isText(v.sceneId) && isText(v.sceneTitle)
const isCursor = (v: unknown): boolean => isObject(v) && typeof v.at === 'number' && isText(v.before) && isText(v.after)
const isPlace = (v: unknown): boolean =>
  isObject(v) && typeof v.scrollTop === 'number' && typeof v.scrollHeight === 'number' && isText(v.size) && typeof v.at === 'number' && (v.cursor === undefined || isCursor(v.cursor))

/** The usable part of a stored value, and whether all of it was. */
export function sanitizeResume(value: unknown): { value: ResumeData; sound: boolean } {
  let sound = isObject(value)
  const pick = <T>(map: unknown, ok: (v: unknown) => boolean): Record<string, T> => {
    if (!isObject(map)) {
      sound = false
      return {}
    }
    const good = Object.entries(map).filter(([, v]) => ok(v))
    if (good.length !== Object.keys(map).length) sound = false
    return Object.fromEntries(good) as Record<string, T>
  }
  const v = isObject(value) ? value : {}
  const data: ResumeData = {
    last: pick<LastPlace>(v.last, isLast),
    scenes: pick<LastPlace>(v.scenes, isLast),
    places: pick<Place>(v.places, isPlace),
    legacy: pick<string>(v.legacy, isText)
  }
  return { value: data, sound }
}
