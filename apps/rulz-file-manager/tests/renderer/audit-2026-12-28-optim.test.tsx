// Regression tests for the optimization audit of 28 December 2026: redrawing the list makes no new date formatter, a click or an
// arrow key does not go through the whole folder, and the window says when only the free space or only a change is asked for.
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Entry, FileManagerApi } from '@shared/types'
import { DEFAULT_SETTINGS } from '@shared/types'
import { formatDate } from '@renderer/format'
import * as S from '@renderer/selection'
import { FileManagerStore } from '@renderer/store'
import type { ThumbLoader } from '@renderer/thumbs'
import { miniDom, type MiniNode } from './miniDom'

const ROWS = 2000
const TIMES = [0, 1000, Date.UTC(2026, 0, 31, 23, 59), Date.UTC(2026, 6, 1, 12), Date.UTC(1999, 11, 31), -1e12]
const entries = Array.from({ length: ROWS }, (_, i): Entry => {
  const name = `${String(i).padStart(5, '0')}.png`
  return { name, path: `C:\\a\\${name}`, isFolder: false, isLink: false, hidden: false, size: 10, modified: Date.UTC(2026, 0, 1) + i * 60_000 }
})

let root: MiniNode
let store: FileManagerStore
let api: { drives: ReturnType<typeof vi.fn>; list: ReturnType<typeof vi.fn> }
let changed: (folder: string) => void
let unmount: () => void

beforeEach(async () => {
  const none = (): (() => undefined) => () => undefined
  const all = {
    version: 't',
    startFolder: async () => 'C:\\a',
    getSettings: async () => ({ ...DEFAULT_SETTINGS }),
    places: async () => [],
    drives: vi.fn(async () => []),
    list: vi.fn(async (path: string) => ({ ok: true, value: { path, parent: 'C:\\', entries } })),
    watch: async () => undefined,
    recycle: async () => ({ ok: true, value: { created: [], problems: [], cancelled: false } }),
    onFolderChanged: (l: (folder: string) => void) => ((changed = l), () => undefined),
    onProgress: none, onProblems: none, onFolderViews: none, onPins: none, onSearch: none
  }
  api = all
  root = miniDom({ files: all })
  store = new FileManagerStore(all as unknown as FileManagerApi)
  await store.boot()
  await vi.waitFor(() => expect(store.getState().rows).toHaveLength(ROWS))
  const { createRoot } = await import('react-dom/client')
  const { App } = await import('@renderer/App')
  const r = createRoot(root as unknown as Element)
  unmount = () => r.unmount()
  await act(() => r.render(<App store={store} thumbs={{ peek: () => null, request: () => () => undefined } as unknown as ThumbLoader} />))
})
afterEach(async () => {
  await act(() => unmount())
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('the Date modified column', () => {
  it('has the same text as before', () => {
    for (const ms of TIMES) {
      for (const locale of [undefined, 'en-US', 'de-DE', 'ja-JP']) {
        expect(formatDate(ms, locale)).toBe(new Date(ms).toLocaleString(locale, { dateStyle: 'short', timeStyle: 'short' }))
      }
    }
    expect([formatDate(null), formatDate(NaN)]).toEqual(['', ''])
  })

  it('makes no new formatter when the rows are drawn again', async () => {
    const text = formatDate(entries[0]!.modified)
    const slow = vi.spyOn(Date.prototype, 'toLocaleString')
    const made = vi.spyOn(Intl, 'DateTimeFormat')
    for (let i = 0; i < 5; i++) await act(() => store.moveFocus('ArrowDown', { ctrl: false, shift: false, cols: 1, page: 10 }))
    expect(root.textContent).toContain(text)
    expect([slow.mock.calls.length, made.mock.calls.length]).toEqual([0, 0])
  })
})

describe('a change of the selection', () => {
  it('looks up only what is selected', () => {
    const has = vi.fn((key: string) => key !== 'gone')
    const sel = S.selectMany(['a', 'gone', 'b'])
    expect([...S.reconcile(sel, { has }).selected]).toEqual(['a', 'b'])
    expect(has.mock.calls.length).toBeLessThanOrEqual(5) // three selected, the anchor and the focus
  })

  it('makes no set of the whole folder', async () => {
    const sizes: number[] = []
    const RealSet = Set
    vi.stubGlobal('Set', class<T> extends RealSet<T> {
      constructor(values?: Iterable<T> | null) {
        super(values)
        sizes.push(this.size)
      }
    })
    store.clickItem(entries[5]!.path, { ctrl: false, shift: false })
    store.moveFocus('ArrowDown', { ctrl: false, shift: false, cols: 1, page: 10 })
    vi.stubGlobal('Set', RealSet)
    expect([...store.getState().sel.selected]).toEqual([entries[6]!.path])
    expect(Math.max(...sizes)).toBe(1)
  })
})

describe('what the window asks for', () => {
  it('only the free space when it comes back to the front, the drives themselves at the start and after an operation', async () => {
    expect(api.drives.mock.calls).toEqual([[false]])
    await act(() => root.fire('focus'))
    expect(api.drives.mock.calls).toEqual([[false], [true]])
    store.clickItem(entries[0]!.path, { ctrl: false, shift: false })
    const removed = store.remove()
    await act(() => store.answerDialog('delete'))
    await act(() => removed)
    expect(api.drives.mock.calls).toEqual([[false], [true], [false]])
  })

  it('only what changed when Windows tells about a change, everything with F5', async () => {
    await act(() => store.refresh())
    expect(api.list.mock.lastCall).toEqual(['C:\\a', false])
    changed('C:\\a')
    await vi.waitFor(() => expect(api.list.mock.lastCall).toEqual(['C:\\a', true]))
  })
})
