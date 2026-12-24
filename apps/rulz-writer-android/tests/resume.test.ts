import { describe, expect, it } from 'vitest'
import { applyPlace, cursorAt, EMPTY_RESUME, findCursor, mergeResume, PLACES_KEPT, placeFor, placeKey, placeNow, sanitizeResume, sceneFor, withLast, withPlace, type Place, type PlaceBox } from '../src/lib/resume'

const TEXT = 'The ferry left at dawn. Mara stood at the rail and watched the harbour shrink behind her. Nobody waved.'
const at = TEXT.indexOf('watched')

const box = (value: string, more: Partial<PlaceBox> = {}): PlaceBox => {
  const b: PlaceBox = {
    value,
    scrollTop: 0,
    scrollHeight: 1000,
    selectionEnd: value.length,
    setSelectionRange: (from, to) => {
      expect(from).toBe(to)
      b.selectionEnd = to
    },
    ...more
  }
  return b
}
const place = (more: Partial<Place> = {}): Place => ({ scrollTop: 300, scrollHeight: 1000, size: 'medium/normal', at: 1, ...more })

describe('the cursor', () => {
  it('goes back where the text around it still matches', () => {
    expect(findCursor(TEXT, cursorAt(TEXT, at))).toBe(at)
  })
  it('follows the text when something was added before it', () => {
    expect(findCursor(`Prologue. ${TEXT}`, cursorAt(TEXT, at))).toBe(at + 10)
  })
  it('is not restored when the text around it changed, or is there twice elsewhere', () => {
    expect(findCursor(TEXT.replace('watched', 'saw'), cursorAt(TEXT, at))).toBeNull()
    expect(findCursor(`X ${TEXT} ${TEXT}`, cursorAt(TEXT, at))).toBeNull()
  })
  it('at the end or the start stays only at the end or the start', () => {
    const end = cursorAt(TEXT, TEXT.length)
    expect(findCursor(TEXT, end)).toBe(TEXT.length)
    expect(findCursor(`${TEXT} More.`, end)).toBeNull()
    expect(findCursor(`Prologue. ${TEXT}`, end)).toBe(TEXT.length + 10)
    expect(findCursor(`New. ${TEXT}`, cursorAt(TEXT, 0))).toBeNull()
    expect(findCursor('', cursorAt('', 0))).toBe(0)
  })
})

describe('what is saved of a scene', () => {
  it('saves only the scroll until the owner taps or types', () => {
    const p = placeNow(box(TEXT, { scrollTop: 120 }), undefined, { size: 'medium/normal', cursor: false }, 5)
    expect(p).toEqual({ scrollTop: 120, scrollHeight: 1000, size: 'medium/normal', at: 5 })
  })
  it('saves the cursor after a tap, and keeps it while only scrolling', () => {
    const tapped = placeNow(box(TEXT, { selectionEnd: at }), undefined, { size: 's', cursor: true }, 1)
    expect(tapped.cursor?.at).toBe(at)
    expect(placeNow(box(TEXT, { scrollTop: 9 }), tapped, { size: 's', cursor: false }, 2).cursor).toEqual(tapped.cursor)
  })
})

describe('putting a scene back', () => {
  it('restores scroll and cursor', () => {
    const b = box(TEXT)
    expect(applyPlace(b, place({ cursor: cursorAt(TEXT, at) }), 'medium/normal')).toBe(at)
    expect([b.scrollTop, b.selectionEnd]).toEqual([300, at])
  })
  it('restores only the scroll when the cursor no longer fits', () => {
    const b = box('Something else entirely.')
    expect(applyPlace(b, place({ cursor: cursorAt(TEXT, at) }), 'medium/normal')).toBeNull()
    expect([b.scrollTop, b.selectionEnd]).toEqual([300, b.value.length])
  })
  it('scales the scroll when the text size changed, and not when only the text grew', () => {
    const scaled = box(TEXT, { scrollHeight: 1500 })
    applyPlace(scaled, place(), 'large/normal')
    expect(scaled.scrollTop).toBe(450)
    const grown = box(TEXT, { scrollHeight: 1500 })
    applyPlace(grown, place(), 'medium/normal')
    expect(grown.scrollTop).toBe(300)
  })
})

describe('the record', () => {
  const last = (folder: string, sceneId: string, projectId = 'p1') => ({ folder, projectId, sceneId, sceneTitle: sceneId })

  it('keeps the last project and scene per computer and folder', () => {
    let d = withLast(EMPTY_RESUME, 'pc1', last('A', 's1'))
    d = withLast(d, 'pc1', last('B', 's2'))
    d = withLast(d, 'pc2', last('A', 's3'))
    expect(d.last.pc1.folder).toBe('B')
    expect(d.last.pc2.sceneId).toBe('s3')
    expect(sceneFor(d, 'pc1', 'A', 'p1')).toBe('s1')
    expect(sceneFor(d, 'pc2', 'A', 'p1')).toBe('s3')
    expect(sceneFor(d, 'pc3', 'A', 'p1')).toBeUndefined()
  })

  it('ignores another project in the same folder', () => {
    let d = withLast(EMPTY_RESUME, 'pc1', last('A', 's1'))
    const key = placeKey('pc1', 'A', 'manuscript/a.md')
    d = withPlace(d, key, place({ projectId: 'p1' }))
    expect(sceneFor(d, 'pc1', 'A', 'p2')).toBeUndefined()
    expect(placeFor(d, key, 'p2')).toBeUndefined()
    expect(placeFor(d, key, 'p1')).toBeDefined()
  })

  it('uses the old last scenes until the folder is written in again', () => {
    const old = { ...EMPTY_RESUME, legacy: { A: 's7' } }
    expect(sceneFor(old, 'pc1', 'A', 'p1')).toBe('s7')
    expect(withLast(old, 'pc1', last('A', 's1')).legacy).toEqual({})
  })

  it(`keeps the places of ${PLACES_KEPT} scenes, the newest ones`, () => {
    let d = EMPTY_RESUME
    for (let i = 0; i <= PLACES_KEPT + 4; i++) d = withPlace(d, `k${i}`, place({ at: i }))
    expect(Object.keys(d.places)).toHaveLength(PLACES_KEPT)
    expect(d.places.k4).toBeUndefined()
    expect(d.places.k5).toBeDefined()
  })

  it('keeps the stored cursor of a scene that was only scrolled before the stored places could be read', () => {
    const cursor = { at: 3, before: 'abc', after: 'def' }
    const stored = withPlace(EMPTY_RESUME, 'k', place({ projectId: 'p1', cursor }))
    const scrolled = (projectId: string) => mergeResume(stored, withPlace(EMPTY_RESUME, 'k', place({ projectId, scrollTop: 77, cursor: undefined }))).places.k
    expect(scrolled('p1')).toMatchObject({ scrollTop: 77, cursor })
    expect(scrolled('p2').cursor).toBeUndefined()
  })

  it('uses what can be used of a damaged value', () => {
    expect(sanitizeResume({ places: { a: 'no', b: place() }, last: 3 })).toEqual({ value: { ...EMPTY_RESUME, places: { b: place() } }, sound: false })
    expect(sanitizeResume(withPlace(EMPTY_RESUME, 'b', place())).sound).toBe(true)
  })
})
