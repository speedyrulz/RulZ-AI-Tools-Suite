// The shots of the open video: cutting, joining and leaving out.
import { MIN_SHOT, shotsOf, type Shot } from '@shared/geometry'
import type { Project, SourceInfo } from '@shared/types'

export const cutsOf = (project: Pick<Project, 'cuts'>): number[] => (project.cuts && project.cuts.length > 0 ? project.cuts : [0])

export const shotList = (project: Pick<Project, 'cuts'>, info: Pick<SourceInfo, 'frames'>): Shot[] => shotsOf(cutsOf(project), info.frames)

export function shotAt(shots: readonly Shot[], frame: number): number {
  const index = shots.findIndex((shot) => frame >= shot.start && frame < shot.end)
  return index < 0 ? Math.max(0, frame < 0 ? 0 : shots.length - 1) : index
}

export const isIncluded = (project: Pick<Project, 'skipped'>, shot: Shot): boolean => !project.skipped.includes(shot.start)

export const includedShots = (project: Pick<Project, 'cuts' | 'skipped'>, info: Pick<SourceInfo, 'frames'>): Shot[] => shotList(project, info).filter((shot) => isIncluded(project, shot))

export type Edit = { ok: true; project: Project } | { ok: false; message: string }

/** The frame becomes the first one of a new shot. */
export function cutAt(project: Project, frames: number, frame: number): Edit {
  const cuts = cutsOf(project)
  if (cuts.includes(frame)) return { ok: false, message: 'This frame is already the first one of a shot.' }
  const shots = shotsOf(cuts, frames)
  const shot = shots[shotAt(shots, frame)] as Shot
  if (frame - shot.start < MIN_SHOT || shot.end - frame < MIN_SHOT) {
    return { ok: false, message: `This is too close to the start or the end of the shot. Each side of a cut needs at least ${MIN_SHOT} frames.` }
  }
  // The new shot is left out when the one it came from was.
  const skipped = project.skipped.includes(shot.start) ? [...project.skipped, frame].sort((a, b) => a - b) : project.skipped
  return { ok: true, project: { ...project, cuts: [...cuts, frame].sort((a, b) => a - b), skipped } }
}

/** Joins a shot with the one before it. */
export function joinWithBefore(project: Project, index: number): Edit {
  const cuts = cutsOf(project)
  const start = cuts[index]
  if (index <= 0 || start === undefined) return { ok: false, message: 'This is the first shot, so there is no cut before it.' }
  // A photo for this shot is now for the joined one, not for every shot.
  const taomate = { ...project.taomate, photos: project.taomate.photos.map((p) => (p.shot === start ? { ...p, shot: cuts[index - 1] ?? null } : p)) }
  // The only shot there is shows no tick, so it cannot stay left out.
  return { ok: true, project: { ...project, taomate, cuts: cuts.filter((c) => c !== start), skipped: cuts.length === 2 ? [] : project.skipped.filter((s) => s !== start) } }
}

export function toggleShot(project: Project, start: number): Project {
  const out = project.skipped.includes(start)
  return { ...project, skipped: out ? project.skipped.filter((s) => s !== start) : [...project.skipped, start].sort((a, b) => a - b) }
}

/** The frame that stands for a shot in the strip: its middle one. */
export const pictureFrame = (shot: Shot): number => Math.floor((shot.start + shot.end) / 2)
