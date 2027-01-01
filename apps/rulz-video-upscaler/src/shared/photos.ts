// Taking a photo of someone out of what was set up.
import type { Project } from './types'

/** The same without these photos (one picture can be kept under several ids): a box keeps its words, and a TaoMate photo goes with
 *  its words. Gives back the same object when none of them is in it. */
export function withoutPhoto<T extends Pick<Project, 'boxes' | 'taomate'>>(from: T, ids: readonly string[]): T {
  const inBoxes = from.boxes.some((b) => b.photo && ids.includes(b.photo.id))
  if (!inBoxes && !from.taomate.photos.some((p) => ids.includes(p.photo.id))) return from
  return {
    ...from,
    boxes: inBoxes ? from.boxes.map((b) => (b.photo && ids.includes(b.photo.id) ? { ...b, photo: null } : b)) : from.boxes,
    taomate: { ...from.taomate, photos: from.taomate.photos.filter((p) => !ids.includes(p.photo.id)) }
  }
}
