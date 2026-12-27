import type { LibraryItem } from '@shared/types'
import { MAX_SEED } from '@shared/types'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MaskBuffer } from '@renderer/components/edit/maskBuffer'
import { ModelsView } from '@renderer/components/rental/RentForm'
import { numberAddResult } from '@renderer/components/test/parts'
import { api } from '@renderer/lib/api'
import { nextSelection } from '@renderer/lib/gallery'
import { errorMessage, guard } from '@renderer/lib/notify'
import { onCtrlEnter } from '@renderer/lib/pageKeys'
import { readColumnSettings } from '@renderer/lib/testColumn'
import { choiceKey } from '@renderer/lib/rental'
import { useGallery } from '@renderer/stores/gallery'
import { useRental } from '@renderer/stores/rental'
import { boot, teardown, type Harness } from './helpers'

let h: Harness
beforeEach(async () => {
  h = await boot({ rental: 'none' })
})
afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  teardown()
})

describe('a bulk edit of the Gallery', () => {
  const g = () => useGallery.getState()
  function fill(n: number): void {
    const base = h.fake.fake.state.items[0]
    h.fake.fake.state.items = Array.from({ length: n }, (_, i): LibraryItem => ({ ...base, id: `p${i}`, createdAt: 1_000_000 - i, rating: 0, tags: [] }))
  }

  it('does not change the list once per picture', async () => {
    fill(200)
    await g().load()
    const clock = vi.spyOn(Date, 'now').mockReturnValue(5000)
    let lists = 0
    const off = useGallery.subscribe((s, before) => {
      if (s.items !== before.items) lists++
    })
    const ids = g().items.map((i) => i.id)
    await g().rateMany(ids, 4)
    await g().tagMany(ids, 'keep', 'add')
    off()
    clock.mockRestore()
    expect(g().items.every((i) => i.rating === 4 && i.tags.includes('keep'))).toBe(true)
    // One change for the stars and one for the tags: the clock stood still.
    expect(lists).toBe(2)
  })

  it('shows what is done so far while it runs, and an edit of one picture in between is kept', async () => {
    fill(3)
    await g().load()
    let now = 1000
    vi.spyOn(Date, 'now').mockImplementation(() => now)
    const real = api().library.setRating
    vi.spyOn(api().library, 'setRating').mockImplementation(async (id, rating) => {
      if (id === 'p1') {
        // p0 has 4 stars, but the list does not show it yet. The user gives it 1 star.
        expect(g().items[0].rating).toBe(0)
        await g().setRating('p0', 1)
        now += 1000
      }
      if (id === 'p2') expect(g().items.map((i) => i.rating)).toEqual([1, 4, 0])
      return real(id, rating)
    })
    await g().rateMany(['p0', 'p1', 'p2'], 4)
    expect(g().items.map((i) => i.rating)).toEqual([1, 4, 4])
  })

  it('a tag added to one picture during a bulk edit keeps the tag the bulk edit gave it', async () => {
    fill(2)
    await g().load()
    vi.spyOn(Date, 'now').mockReturnValue(5000)
    const real = api().library.setTags
    vi.spyOn(api().library, 'setTags').mockImplementation(async (id, tags) => {
      if (id === 'p1') {
        await new Promise((r) => setTimeout(r, 0))
        await g().addTag('p0', 'mine')
      }
      return real(id, tags)
    })
    await g().tagMany(['p0', 'p1'], 'keep', 'add')
    expect(g().items.map((i) => i.tags)).toEqual([['keep', 'mine'], ['keep']])
    expect(h.fake.fake.state.items[0].tags).toEqual(['keep', 'mine'])
  })

  it('Ctrl+Shift adds a range without repeating a picture, in the order picked', () => {
    const order = ['a', 'b', 'c', 'd']
    expect(nextSelection(order, ['c', 'a'], 'a', 'd', { ctrl: true, shift: true })).toEqual({ selected: ['c', 'a', 'b', 'd'], anchor: 'a' })
    expect(nextSelection(order, ['c'], 'b', 'a', { ctrl: false, shift: true })).toEqual({ selected: ['a', 'b'], anchor: 'b' })
  })
})

describe('Ctrl+Enter on a page', () => {
  it('starts, but not while a dialog is open, not on a repeat and not after it was taken off', () => {
    const page = new EventTarget()
    let dialog: object | null = null
    vi.stubGlobal('window', page)
    vi.stubGlobal('document', { querySelector: () => dialog })
    const start = vi.fn()
    const off = onCtrlEnter(start)
    const press = (keys: object = {}): Event => {
      const e = Object.assign(new Event('keydown', { cancelable: true }), { key: 'Enter', ctrlKey: true, repeat: false, ...keys })
      page.dispatchEvent(e)
      return e
    }
    expect(press().defaultPrevented).toBe(true)
    expect(start).toHaveBeenCalledTimes(1)
    dialog = {}
    expect(press().defaultPrevented).toBe(false)
    dialog = null
    press({ repeat: true })
    press({ ctrlKey: false })
    expect(start).toHaveBeenCalledTimes(1)
    off()
    press()
    expect(start).toHaveBeenCalledTimes(1)
  })
})

describe('seeds on a test axis', () => {
  it('are kept as they were typed', () => {
    const seeds = [396211977522668, 6726524494463552, 2615187976513696, MAX_SEED, 0]
    expect(numberAddResult(seeds.join(', '), [], { min: 0, max: MAX_SEED, integer: true })).toEqual({ values: seeds })
  })
})

describe('errors from the main process', () => {
  it('show without the text Electron puts in front', async () => {
    const wrapped = new Error("Error invoking remote method 'studio:library.setRating': Error: That picture is not in the library any more.")
    await guard(() => Promise.reject(wrapped))
    expect(h.errors).toEqual(['That picture is not in the library any more.'])
    expect(await readColumnSettings(['a'], () => Promise.reject(wrapped))).toEqual({ error: 'The pictures of this column could not be read: That picture is not in the library any more.' })
    expect(errorMessage(new Error('Plain.'))).toBe('Plain.')
    expect(errorMessage(undefined)).toBe('Something went wrong')
  })
})

describe('undo in the mask painter', () => {
  it('takes back the stroke that still runs, not the one before it', () => {
    const m = new MaskBuffer(60, 20)
    m.beginStroke()
    m.line(5, 10, 55, 10, 5, false)
    m.endStroke()
    const stripe = m.data.slice()
    m.beginStroke()
    m.line(40, 10, 55, 10, 6, true)
    expect(m.undo()).toBe(true)
    expect(m.data).toEqual(stripe)
    m.endStroke() // the button goes up
    expect(m.undo()).toBe(true)
    expect(m.isEmpty()).toBe(true)
    expect(m.canUndo).toBe(false)
  })
})

describe('a gated model of the rental form', () => {
  it('shows as ticked and can be unticked after the token was removed', async () => {
    const r = () => useRental.getState()
    await r().loadChoices()
    const gated = r().choices.find((c) => !c.unavailable && c.files.some((f) => f.gated))!
    const box = (picked: { recipeId: string; variantId: string }[]): string => {
      const out = renderToStaticMarkup(createElement(ModelsView, { infos: r().choices, picked, hfTokenSet: false, loaded: true, error: null, onToggle: () => undefined }))
      return out.split('<li').find((x) => x.includes(`>${gated.label}<`))!.match(/<input[^>]*>/)![0]
    }
    r().toggleChoice(gated)
    expect(r().picked.map(choiceKey)).toEqual([choiceKey(gated)])
    expect(box(r().picked)).toContain('checked=""')
    expect(box(r().picked)).not.toContain('disabled=""')
    r().toggleChoice(gated)
    expect(box(r().picked)).toContain('disabled=""')
  })
})
