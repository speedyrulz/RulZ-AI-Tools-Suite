import type { WindowItem } from '@shared/ipc'
import type { LibraryItem } from '@shared/types'
import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { Compare, sliderPosition } from '@renderer/components/gallery/Compare'
import { Actions, MarkButton, OriginalButtons, stepAvailable } from '@renderer/components/gallery/Detail'
import { detailKey, handleDetailKey, type KeyPress } from '@renderer/components/gallery/keys'
import { findOriginal, hasOriginal, NO_ORIGINAL } from '@renderer/components/gallery/original'
import { countLabel, Toolbar } from '@renderer/components/gallery/Toolbar'
import { TooltipProvider } from '@renderer/components/ui'
import { api } from '@renderer/lib/api'
import { EMPTY_FILTERS, filtersToQuery } from '@renderer/lib/gallery'
import { BulkEdit } from '@renderer/pages/GalleryPage'
import { useCatalog } from '@renderer/stores/catalog'
import { useGallery } from '@renderer/stores/gallery'
import { boot, teardown, type Harness } from './helpers'

// renderToString reads a store's initial state: serve the current one (same trick as smoke.test.tsx).
vi.mock('zustand', async (importOriginal) => {
  const z = await importOriginal<typeof import('zustand')>()
  return {
    ...z,
    create: () => (init: never) => {
      const store = z.createStore(init)
      const live = { ...store, getInitialState: store.getState }
      const hook = (selector: (s: unknown) => unknown) => z.useStore(live as never, selector as never)
      return Object.assign(hook, store)
    }
  }
})

const html = (el: () => ReturnType<typeof createElement>): string =>
  renderToString(createElement(TooltipProvider, null, createElement(el))).replaceAll('<!-- -->', '')

let h: Harness
const g = () => useGallery.getState()
const state = () => h.fake.fake.state
const settle = () => new Promise((r) => setTimeout(r, 0))
const ids = () => g().items.map((i) => i.id)

/** `n` pictures, newest first, p0 the newest; all unrated and untagged. */
function fill(n: number, patch: (i: number) => Partial<LibraryItem> = () => ({})): void {
  const base = state().items[0]
  state().items = Array.from({ length: n }, (_, i) => ({ ...base, id: `p${i}`, createdAt: 1_000_000 - i, rating: 0, tags: [], ...patch(i) }))
}

beforeEach(async () => {
  h = await boot()
})
afterEach(teardown)

describe('stepping past the loaded pictures', () => {
  it('waits for a reload under way at the end of the list, then opens the next picture and not the one before', async () => {
    fill(450)
    await g().load()
    await g().openDetail('p199')
    const reload = g().reload()
    useGallery.setState({ loading: true }) // as a page that this reload superseded leaves it
    await g().trashAndNext('p199')
    await reload
    expect(g().detailId).toBe('p200')
  })

  it('goes back from an original to its result, also after deleting an original that is not on the list', async () => {
    fill(3)
    const all = state().items
    g().setFilters({ sort: 'newest' })
    await g().load()
    useGallery.setState({ items: all.slice(0, 2), total: 2 })
    await g().openDetail('p0')
    await g().openOriginal('p2')
    expect(g()).toMatchObject({ detailId: 'p2', backTo: 'p0' })
    await g().trashAndNext('p2')
    expect(g()).toMatchObject({ detailId: 'p0', backTo: null })
  })

  it('reads the next page and opens its first picture, once however fast the key is pressed', async () => {
    fill(450)
    await g().load()
    await g().openDetail('p199')
    const before = state().queries.length
    await Promise.all([g().step(1), g().step(1), g().step(1)])
    expect(g().detailId).toBe('p200')
    expect(g().items).toHaveLength(400)
    expect(state().queries.length).toBe(before + 1)
  })

  it('reads from the start when a rating moved the order, so nothing is skipped or shown twice', async () => {
    fill(450, (i) => ({ rating: i < 200 ? 3 : 2 }))
    g().setFilters({ sort: 'rating' })
    await g().load()
    await g().openDetail('p199')
    // p0 falls behind all the others: offset 200 would now start at p201 and lose p200
    await g().setRating('p0', 1)
    await g().step(1)
    expect(state().queries.at(-1)).toMatchObject({ offset: 0, limit: 400 })
    expect(g().detailId).toBe('p200')
    expect(new Set(ids()).size).toBe(g().items.length)
  })

  it('asks for no more than 2000 at a time when it reads from the start', async () => {
    fill(2500)
    g().setFilters({ sort: 'rating' })
    await g().load()
    for (let i = 0; i < 10; i++) await g().loadMore()
    expect(g().items).toHaveLength(2200)
    await g().setRating('p0', 1)
    await g().loadMore()
    expect(g().items).toHaveLength(2400)
    expect(state().queries.slice(-2).map((q) => [q.offset, q.limit])).toEqual([
      [0, 2000],
      [2000, 400]
    ])
  })

  it('keeps Next on while there are more to read', () => {
    expect(stepAvailable([{ id: 'a' }], 'a', 2).next).toBe(true)
    expect(stepAvailable([{ id: 'a' }], 'a', 1).next).toBe(false)
    expect(stepAvailable([], 'a', 5)).toEqual({ prev: false, next: false })
  })
})

describe('delete from the detail', () => {
  it('asks first; after "do not ask again" it goes straight on, opening the next picture, without a toast per picture', async () => {
    fill(4)
    await g().load()
    await g().openDetail('p1')
    await g().requestDelete('p1')
    expect(g().confirmDelete).toBe('p1')
    expect(state().trashed).toEqual([])
    await g().answerDelete('p1', true)
    expect(g().detailId).toBe('p2')
    await g().requestDelete('p2')
    expect(g().confirmDelete).toBeNull()
    expect(g().detailId).toBe('p3')
    // the last one: back to the one before, and closed when none is left
    await g().requestDelete('p3')
    expect(g().detailId).toBe('p0')
    await g().requestDelete('p0')
    expect(g().detailId).toBeNull()
    expect(state().trashed).toEqual(['p1', 'p2', 'p3', 'p0'])
    expect(h.infos).toEqual([])
  })

  it('at the end of a page opens the first of the next one', async () => {
    fill(201)
    await g().load()
    await g().openDetail('p199')
    await g().trashAndNext('p199')
    expect(g().detailId).toBe('p200')
  })
})

describe('the selection', () => {
  it('rates pictures on and off the list and reports once', async () => {
    fill(202)
    await g().load()
    await g().rateMany(['p0', 'p201', 'gone'], 4)
    expect(state().items.filter((i) => i.rating === 4).map((i) => i.id)).toEqual(['p0', 'p201'])
    expect(h.errors).toHaveLength(1)
    expect(h.errors[0]).toMatch(/^Rated 2 pictures 4 stars, 1 failed: /)
    await g().rateMany(['p0'], 0)
    expect(h.infos).toEqual(['Cleared the rating of 1 picture'])
  })

  it('adds and removes a tag, reading the tag list once', async () => {
    fill(202, (i) => ({ tags: i === 0 ? ['old'] : [] }))
    await g().load()
    const tags = vi.spyOn(api().library, 'tags')
    await g().tagMany(['p0', 'p201'], 'keep', 'add')
    expect(state().items.filter((i) => i.tags.includes('keep')).map((i) => i.id)).toEqual(['p0', 'p201'])
    expect(tags).toHaveBeenCalledTimes(1)
    await g().tagMany(['p0', 'p201'], 'keep', 'remove')
    expect(state().items[0].tags).toEqual(['old'])
    expect(h.infos).toEqual(['Added the tag "keep" to 2 pictures', 'Removed the tag "keep" from 2 pictures'])
  })

  it('offers stars, add and remove', async () => {
    await g().load()
    g().toggleSelected(g().items[0].id)
    const { selected, items, tags, rateMany, tagMany } = g()
    const out = html(() => createElement(BulkEdit, { selected, items, tags, busy: false, rateMany, tagMany }))
    for (const text of ['aria-label="Rate the selected pictures"', 'Clear rating', 'Add tag', 'aria-label="Tag to remove from the selected pictures"', 'Remove tag</button>']) expect(out).toContain(text)
  })

  it('shows in the detail that a picture is marked', async () => {
    await g().load()
    const id = g().items[0].id
    const button = () => html(() => createElement(MarkButton, { id }))
    expect(button()).toContain('aria-pressed="false"')
    g().toggleSelected(id)
    expect(button()).toContain('Marked')
    g().toggleSelected(id)
    expect(g().selected).toEqual([])
  })
})

describe('show batch', () => {
  it('filters to the batch, with a badge to leave it', async () => {
    fill(3, (i) => ({ batchId: i === 2 ? 'other' : 'mine' }))
    await g().load()
    const item = g().items[0]
    const actions = (i: WindowItem) => html(() => createElement(Actions, { item: i, onClose: () => undefined }))
    expect(actions(item)).toContain('Show batch')
    expect(actions({ ...item, batchId: '' })).not.toContain('Show batch')
    expect(actions({ ...item, kind: 'grid' })).not.toContain('Show batch')
    g().showBatch('mine')
    await settle()
    expect(ids()).toEqual(['p0', 'p1'])
    expect(html(Toolbar)).toContain('Made together')
    expect(filtersToQuery({ ...EMPTY_FILTERS, batchId: 'mine' }).batchId).toBe('mine')
  })

  it('counts one picture as one', () => {
    expect(countLabel(1, { gridsOnly: false, videosOnly: false })).toBe('1 picture')
  })
})

describe('the keys', () => {
  const press = (key: string, extra: Partial<KeyPress> = {}) =>
    detailKey({ key, ctrlKey: false, altKey: false, metaKey: false, shiftKey: false, repeat: false, defaultPrevented: false, target: null, ...extra })

  it('move, rate, mark and delete', () => {
    expect(press('ArrowLeft')).toEqual({ do: 'step', delta: -1 })
    expect(press('ArrowRight')).toEqual({ do: 'step', delta: 1 })
    expect(press('3')).toEqual({ do: 'rate', rating: 3 })
    expect(press('0')).toEqual({ do: 'rate', rating: 0 })
    expect(press('M')).toEqual({ do: 'mark' })
    expect(press('Delete')).toEqual({ do: 'delete' })
    for (const key of ['Enter', ' ', '6']) expect(press(key)).toBeNull()
  })

  it('leave alone modified keys, a held Delete, handled events and what has the focus', () => {
    for (const extra of [{ ctrlKey: true }, { altKey: true }, { metaKey: true }, { defaultPrevented: true }]) expect(press('1', extra)).toBeNull()
    expect(press('Delete', { repeat: true })).toBeNull()
    for (const tag of ['input', 'textarea', 'select', 'video', '[contenteditable]', '[role="slider"]', '[data-own-keys]']) {
      const target = { closest: (selector: string) => (selector.includes(tag) ? {} : null) }
      expect(press('ArrowRight', { target })).toBeNull()
    }
    expect(press('ArrowRight', { target: { closest: () => null } })).not.toBeNull()
  })

  it('go to the open picture only, and to nothing while a question is on top or the picture is still being read', () => {
    const run = (key: string, patch: object = {}, windows = 1): string[] => {
      const calls: string[] = []
      const note = (name: string) => (...args: unknown[]) => void calls.push([name, ...args].join(' '))
      handleDetailKey(
        { key, ctrlKey: false, altKey: false, metaKey: false, shiftKey: false, repeat: false, defaultPrevented: false, target: null, preventDefault: note('prevent') },
        { detailId: 'a', detail: { id: 'a' }, confirmDelete: null, step: note('step'), setRating: note('rate'), toggleSelected: note('mark'), requestDelete: note('delete'), ...patch },
        windows
      )
      return calls
    }
    expect(run('3')).toEqual(['prevent', 'rate a 3'])
    expect(run('m')).toEqual(['prevent', 'mark a'])
    expect(run('Delete')).toEqual(['prevent', 'delete a'])
    for (const key of ['3', 'm', 'Delete']) expect(run(key, { detail: { id: 'before' } })).toEqual(['prevent'])
    expect(run('ArrowRight', { detail: null })).toEqual(['prevent', 'step 1'])
    expect(run('Delete', { confirmDelete: 'a' })).toEqual([])
    expect(run('Delete', {}, 2)).toEqual([])
    expect(run('Delete', { detailId: null })).toEqual([])
  })
})

describe('before and after', () => {
  const edit = (patch: Partial<LibraryItem> = {}, image = ''): LibraryItem => {
    const base = state().items[0]
    return { ...base, id: 'result', settings: { ...base.settings, recipeId: 'krea2-turbo-upscale', values: { image } }, ...patch }
  }

  it('is offered for pictures made on the Edit page only', () => {
    const recipes = useCatalog.getState().recipes
    expect(hasOriginal(edit(), recipes)).toBe(true)
    expect(hasOriginal(edit({ kind: 'video' }), recipes)).toBe(false)
    expect(hasOriginal(state().items[0], recipes)).toBe(false)
    const orphan = { ...edit({ tags: ['edit'] }) }
    orphan.settings = { ...orphan.settings, recipeId: 'removed' }
    expect(hasOriginal(orphan, recipes)).toBe(true)
    expect(hasOriginal({ ...orphan, tags: [] }, recipes)).toBe(false)
  })

  it('prefers the stored input, falls back to the source picture, and knows when both are gone', async () => {
    const source = state().items[1]
    const stored = await api().inputs.fromItem(source.id)
    expect(await findOriginal(edit({ sourceItemId: source.id }, stored.ref))).toEqual({ before: api().inputs.mediaUrl(stored.ref), sourceId: source.id })
    expect(await findOriginal(edit({ sourceItemId: source.id }, 'input:gone'))).toEqual({ before: api().library.mediaUrl(source.id), sourceId: source.id })
    expect(await findOriginal(edit({ sourceItemId: 'trashed' }, stored.ref))).toEqual({ before: api().inputs.mediaUrl(stored.ref), sourceId: null })
    expect(await findOriginal(edit({ sourceItemId: 'trashed' }, 'input:gone'))).toEqual({ before: null, sourceId: null })
  })

  it('has its buttons off with the reason when both are gone, and no Show original without a source', () => {
    const buttons = (before: string | null, sourceId: string | null) =>
      html(() => createElement(OriginalButtons, { original: { before, sourceId }, comparing: false, onCompare: () => undefined }))
    const gone = buttons(null, null)
    expect(gone).toContain(NO_ORIGINAL)
    expect(gone.match(/<button[^>]*disabled=""/g)).toHaveLength(2)
    expect(buttons('x', null)).not.toContain('Show original')
    expect(buttons('x', 'id')).toContain('Show original')
  })

  it('draws both into the box of the result, with a slider the keyboard moves', () => {
    const out = html(() => createElement(Compare, { before: 'b.png', after: 'a.png', width: 2048, height: 1024 }))
    for (const text of ['role="slider"', 'aria-valuenow="50"', 'tabindex="0"', 'aspect-ratio:2048 / 1024', 'Before', 'After', '100%']) expect(out).toContain(text)
    expect(sliderPosition('ArrowLeft', 50, false)).toBe(48)
    expect(sliderPosition('ArrowRight', 95, true)).toBe(100)
    expect(sliderPosition('Home', 50, false)).toBe(0)
    expect(sliderPosition('End', 50, false)).toBe(100)
    expect(sliderPosition('5', 50, false)).toBeNull()
  })
})
