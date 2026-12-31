// Making and changing boxes. Every function gives a new project and leaves the old one alone, so undo can keep it.
import { centreAt, keyFrames, shotOfBox, type Shot } from '@shared/geometry'
import type { Box, Project, SourceInfo } from '@shared/types'
import { clampCentre } from './stage'

export const NEW_SIZE = 0.2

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

export function addBox(project: Project, info: SourceInfo, frame: number, centre: [number, number]): { project: Project; id: string } {
  const id = freeId(project.boxes)
  const box: Box = {
    id, name: freeName(project.boxes), text: '', photo: null, size: NEW_SIZE, trust: 1, moves: false,
    keys: { [String(frame)]: clampCentre(info, centre, NEW_SIZE) }
  }
  return { project: { ...project, boxes: [...project.boxes, box] }, id }
}

export const patchBox = (project: Project, id: string, patch: Partial<Pick<Box, 'name' | 'text' | 'photo' | 'size' | 'trust'>>): Project => change(project, id, (b) => ({ ...b, ...patch }))

export const removeBox = (project: Project, id: string): Project => ({ ...project, boxes: project.boxes.filter((b) => b.id !== id) })

/** Puts the middle of the box somewhere. One that follows its subject gets a key on this frame, any other has one place. */
export function placeBox(project: Project, info: SourceInfo, id: string, frame: number, centre: [number, number]): Project {
  return change(project, id, (b) => {
    const at = clampCentre(info, centre, b.size)
    return { ...b, keys: b.moves ? { ...b.keys, [String(frame)]: at } : { [String(keyFrames(b)[0] ?? frame)]: at } }
  })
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
