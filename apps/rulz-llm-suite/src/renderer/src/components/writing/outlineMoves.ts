import type { NovelOutline, OutlineOp } from '@shared/novel'

/** The change that puts a scene before another one, or at the end of the chapter; null when there is nothing to move. */
export function sceneMove(outline: NovelOutline, sceneId: string, toChapterId: string, beforeSceneId: string | null): OutlineOp | null {
  const dest = outline.chapters.find((c) => c.id === toChapterId)
  if (!dest || sceneId === beforeSceneId) return null
  // Moves use the position in the destination after the item has left its old place.
  const rest = dest.scenes.filter((s) => s.id !== sceneId)
  const index = beforeSceneId ? rest.findIndex((s) => s.id === beforeSceneId) : rest.length
  return { op: 'moveScene', sceneId, toChapterId, index: index < 0 ? rest.length : index }
}

/** One place up or down, into the neighbouring chapter at the ends; null at the ends of the book. */
export function sceneNudge(outline: NovelOutline, sceneId: string, dir: -1 | 1): OutlineOp | null {
  const { chapters } = outline
  const ci = chapters.findIndex((c) => c.scenes.some((s) => s.id === sceneId))
  if (ci < 0) return null
  const chapter = chapters[ci]
  const si = chapter.scenes.findIndex((s) => s.id === sceneId)
  const to = si + dir
  if (to >= 0 && to < chapter.scenes.length) return { op: 'moveScene', sceneId, toChapterId: chapter.id, index: to }
  const next = chapters[ci + dir]
  return next ? { op: 'moveScene', sceneId, toChapterId: next.id, index: dir === -1 ? next.scenes.length : 0 } : null
}
