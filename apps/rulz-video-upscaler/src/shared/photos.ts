// Taking a photo of someone out of what was set up.
import type { Project } from './types'

/** The same without this photo: a box keeps its words, and a TaoMate photo goes with its words. Gives back the same object when
 *  the photo is not in it. */
export function withoutPhoto<T extends Pick<Project, 'boxes' | 'taomate'>>(from: T, id: string): T {
  const inBoxes = from.boxes.some((b) => b.photo?.id === id)
  if (!inBoxes && !from.taomate.photos.some((p) => p.photo.id === id)) return from
  return {
    ...from,
    boxes: inBoxes ? from.boxes.map((b) => (b.photo?.id === id ? { ...b, photo: null } : b)) : from.boxes,
    taomate: { ...from.taomate, photos: from.taomate.photos.filter((p) => p.photo.id !== id) }
  }
}
