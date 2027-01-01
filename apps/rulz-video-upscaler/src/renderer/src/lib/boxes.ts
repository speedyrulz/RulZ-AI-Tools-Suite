// Making and changing boxes. Every function gives a new project and leaves the old one alone, so undo can keep it.
import { centreAt, keyFrames, MAX_BOXES, shotOfBox, type Shot } from '@shared/geometry'
import type { Box, Followed, Project, SourceInfo } from '@shared/types'
import { clampCentre, shownMiddle } from './stage'

export const NEW_SIZE = 0.2
export const FULL = `A project holds up to ${MAX_BOXES} boxes. Remove one first.`

const change = (project: Project, id: string, to: (box: Box) => Box): Project => ({ ...project, boxes: project.boxes.map((b) => (b.id === id ? to(b) : b)) })

export const boxOf = (project: Pick<Project, 'boxes'> | null, id: string | null): Box | null => project?.boxes.find((b) => b.id === id) ?? null

export const boxesIn = (project: Pick<Project, 'boxes'>, shots: readonly Shot[], index: number): Box[] => project.boxes.filter((b) => shotOfBox(b, shots) === index)

function freeId(boxes: readonly Box[]): string {
  let n = boxes.length + 1
  while (boxes.some((b) => b.id === `b${n}`)) n++
  return `b${n}`
}

/** The first "Box 1", "Box 2" ... that no box has. */
export function freeName(boxes: readonly Box[]): string {
  let n = 1
  while (boxes.some((b) => b.name.trim().toLowerCase() === `box ${n}`)) n++
  return `Box ${n}`
}

export function addBox(project: Project, info: SourceInfo, frame: number, centre: [number, number], size = NEW_SIZE): { project: Project; id: string } {
  const id = freeId(project.boxes)
  const box: Box = {
    id, name: freeName(project.boxes), text: '', photo: null, size, trust: 1, moves: false,
    keys: { [String(frame)]: clampCentre(info, centre, size) }
  }
  return { project: { ...project, boxes: [...project.boxes, box] }, id }
}

export const patchBox = (project: Project, id: string, patch: Partial<Pick<Box, 'name' | 'text' | 'photo' | 'size' | 'trust'>>): Project => change(project, id, (b) => ({ ...b, ...patch }))

export const removeBox = (project: Project, id: string): Project => ({ ...project, boxes: project.boxes.filter((b) => b.id !== id) })

/** More places than this nobody set by hand: they are not listed one by one, and a drag takes those around it along. */
export const MANY_KEYS = 20

/** Puts the middle of the box somewhere. One that follows its subject gets a key on this frame, any other has one place. */
export function placeBox(project: Project, info: SourceInfo, id: string, frame: number, centre: [number, number], shot: Shot = { start: 0, end: Infinity }): Project {
  return change(project, id, (b) => {
    const at = clampCentre(info, centre, b.size)
    if (!b.moves) return { ...b, keys: { [String(keyFrames(b)[0] ?? frame)]: at } }
    return { ...b, keys: { ...b.keys, ...(keysIn(b, shot).length > MANY_KEYS && pulled(b, info, frame, at, shot)), [String(frame)]: at } }
  })
}

/** The places within half a second of this frame, which go along with it, the closer the more. Otherwise a box with a place on nearly
 *  every frame would jump there and back. */
function pulled(b: Box, info: SourceInfo, frame: number, to: [number, number], shot: Shot): Box['keys'] {
  const [x, y] = centreAt(b, frame, shot)
  const reach = Math.max(Math.round(info.fps / 2), 1)
  const moved: Box['keys'] = {}
  for (const f of keysIn(b, shot)) {
    const share = 1 - Math.abs(f - frame) / reach
    const [a, c] = b.keys[String(f)] as [number, number]
    if (share > 0) moved[String(f)] = shownMiddle(info, [a + (to[0] - x) * share, c + (to[1] - y) * share], b.size).map((n) => Math.round(n * 100) / 100) as [number, number]
  }
  return moved
}

/** The places the engine found for a box that goes with a face. Those outside of them stay, so a face that was lost can be followed
 *  again from the other side. A box that stood still had only one place for the whole shot, and that one goes. */
export function followed(project: Project, info: SourceInfo, id: string, { keys, size, from, to }: Followed): Project {
  return change(project, id, (b) => {
    const kept = b.moves ? Object.entries(b.keys).filter(([f]) => Number(f) < from || Number(f) > to) : []
    return { ...b, moves: true, size, keys: Object.fromEntries([...kept, ...Object.entries(keys).map(([f, at]) => [f, clampCentre(info, at, size)] as const)]) }
  })
}

/** What the person has to know about a face that was followed. */
export function followText({ from, to, ends: [before, after], size, tooLarge }: Followed, oldSize: number): string {
  const grown = tooLarge ? 'The box is as large as it can be, and the face is still larger.' : size > oldSize + 0.005 ? 'The box was made larger so that the whole face fits.' : ''
  if (!before && !after) return `The face is followed through the whole shot.${grown ? ` ${grown}` : ''}`
  const where = before && after ? `from frame ${from + 1} to ${to + 1}` : after ? `up to frame ${to + 1}` : `from frame ${from + 1} on`
  const ends = [before, after]
  const why = !ends.includes('near') ? 'it is out of sight' : ends.includes('gone') ? 'it is out of sight or somebody else comes too close' : 'somebody else comes too close'
  return `The face is followed ${where}. ${before && after ? 'Outside of that' : after ? 'After that' : 'Before that'} ${why}. Where you see it well again, put the box on it and press Follow the face once more.${grown ? ` ${grown}` : ''}`
}

/** "Follows it" on or off. Off keeps the place it has on the frame that is shown, for the whole shot. */
export function setMoves(project: Project, id: string, moves: boolean, frame: number, shot: Shot): Project {
  return change(project, id, (b) => {
    if (moves) return { ...b, moves }
    const [x, y] = centreAt(b, frame, shot)
    return { ...b, moves, keys: { [String(keyFrames(b)[0] ?? frame)]: [Math.round(x), Math.round(y)] } }
  })
}

/** Forgets the place on one frame. The last one stays: a box is always somewhere. */
export function dropKey(project: Project, id: string, frame: number): Project {
  return change(project, id, (b) => {
    if (keyFrames(b).length < 2) return b
    const keys = { ...b.keys }
    delete keys[String(frame)]
    return { ...b, keys }
  })
}

/** The keys that count: those inside the box's own shot. */
export const keysIn = (box: Box, shot: Shot): number[] => keyFrames(box).filter((f) => f >= shot.start && f < shot.end)

/** The same box in another shot. Its keys keep their distance from the start of the shot; those past its end are left out. */
export function copyBox(project: Project, id: string, from: Shot, to: Shot): { project: Project; id: string } | null {
  const box = boxOf(project, id)
  if (!box) return null
  const shift = to.start - from.start
  const keys: Box['keys'] = {}
  for (const f of keysIn(box, from)) if (f + shift < to.end) keys[String(f + shift)] = box.keys[String(f)] as [number, number]
  if (Object.keys(keys).length === 0) keys[String(to.start)] = centreAt(box, from.start, from)
  const copy: Box = { ...box, id: freeId(project.boxes), keys }
  return { project: { ...project, boxes: [...project.boxes, copy] }, id: copy.id }
}
