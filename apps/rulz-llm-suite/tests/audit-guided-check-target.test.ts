// Audit: the Story check's scene numbers. The request lists "Scene N" of each chapter and the findings' Open button
// resolves the model's "Chapter N, Scene M" against the outline: both must count the same scenes.
import { describe, expect, it } from 'vitest'
import type { NovelOutline } from '@shared/novel'
import { chapterGuideText, resolveCheckTarget } from '@shared/guidedPlanPrompts'

const scene = (id: string, title: string, beats: string) => ({ id, file: `${id}.md`, title, beats, summary: '', summaryOf: '', pov: null, present: [], targetWords: null, status: 'planned' })

describe('Story check scene numbers', () => {
  it('a scene listed as "Scene N" opens that scene, also after a scene with no beats and no summary', () => {
    const outline = {
      format: 1,
      chapters: [{ id: 'c-1', title: 'The harbour', act: '', summary: 'Mara leaves.', summaryOf: '', scenes: [scene('s-1', 'Quay', ''), scene('s-2', 'Squall', 'Waves.'), scene('s-3', 'Landfall', 'They land.')] }]
    } as unknown as NovelOutline
    const guide = chapterGuideText(outline, {}, { beats: true })
    const n = /Scene (\d+): Squall/.exec(guide)?.[1]
    expect(n).toBeDefined()
    expect(resolveCheckTarget(`Chapter 1, Scene ${n}`, { bible: [], outline, docs: [] })).toEqual({ kind: 'scene', chapterId: 'c-1', sceneId: 's-2' })
  })
})
