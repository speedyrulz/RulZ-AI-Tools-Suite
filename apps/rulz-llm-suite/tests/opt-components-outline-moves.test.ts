import { describe, expect, it } from 'vitest'
import type { NovelOutline } from '@shared/novel'
import { sceneMove, sceneNudge } from '../src/renderer/src/components/writing/outlineMoves'

/** 'a b|c' = chapters c0 with scenes a and b, c1 with scene c. */
const outline = (s: string): NovelOutline => ({ format: 1, chapters: s.split('|').map((c, i) => ({ id: `c${i}`, scenes: c.split(' ').filter(Boolean).map((id) => ({ id })) })) }) as unknown as NovelOutline
const move = (sceneId: string, toChapterId: string, index: number) => ({ op: 'moveScene', sceneId, toChapterId, index })

describe('scene moves in the outline tree', () => {
  it('drops before a scene, counted after the item has left its place', () => {
    expect(sceneMove(outline('a b c|d'), 'a', 'c0', 'c')).toEqual(move('a', 'c0', 1))
    expect(sceneMove(outline('a b c|d'), 'c', 'c0', 'a')).toEqual(move('c', 'c0', 0))
    expect(sceneMove(outline('a b c|d'), 'd', 'c0', 'b')).toEqual(move('d', 'c0', 1))
  })
  it('goes to the end of a chapter, also when the scene to drop before is gone', () => {
    expect(sceneMove(outline('a b|c'), 'c', 'c0', null)).toEqual(move('c', 'c0', 2))
    expect(sceneMove(outline('a b|c'), 'a', 'c0', null)).toEqual(move('a', 'c0', 1))
    expect(sceneMove(outline('a b|c'), 'c', 'c0', 'gone')).toEqual(move('c', 'c0', 2))
  })
  it('does nothing on itself or for an unknown chapter', () => {
    expect(sceneMove(outline('a b|c'), 'a', 'c0', 'a')).toBeNull()
    expect(sceneMove(outline('a b|c'), 'a', 'c9', null)).toBeNull()
  })
  it('nudges inside a chapter and into the neighbour, and stops at the ends of the book', () => {
    const o = outline('a b|c')
    expect(sceneNudge(o, 'b', -1)).toEqual(move('b', 'c0', 0))
    expect(sceneNudge(o, 'a', 1)).toEqual(move('a', 'c0', 1))
    expect(sceneNudge(o, 'b', 1)).toEqual(move('b', 'c1', 0))
    expect(sceneNudge(o, 'c', -1)).toEqual(move('c', 'c0', 2))
    expect(sceneNudge(o, 'a', -1)).toBeNull()
    expect(sceneNudge(o, 'c', 1)).toBeNull()
    expect(sceneNudge(o, 'gone', 1)).toBeNull()
  })
  it('follows the outline it is given, not the place the scene had before', () => {
    expect(sceneNudge(outline('a b|c'), 'b', 1)).toEqual(move('b', 'c1', 0))
    expect(sceneNudge(outline('a|c b d'), 'b', 1)).toEqual(move('b', 'c1', 2))
  })
})
