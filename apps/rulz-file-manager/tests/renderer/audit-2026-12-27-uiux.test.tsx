// Regression tests for the UI audit of 27 December 2026: Enter in a question answers it, a folder that could not be opened
// does not leave the keys working on the list behind the message, and a search says when it found only hidden items.
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Entry, FileManagerApi, Listing, Result, SearchBatch } from '@shared/types'
import { DEFAULT_SETTINGS } from '@shared/types'
import { FileManagerStore } from '@renderer/store'
import type { ThumbLoader } from '@renderer/thumbs'
import { focused, miniDom, type MiniNode } from './miniDom'

const ent = (path: string, extra: Partial<Entry> = {}): Entry => ({ name: path.slice(path.lastIndexOf('\\') + 1), path, isFolder: false, isLink: false, hidden: false, size: 10, modified: 1000, ...extra })

let root: MiniNode
let store: FileManagerStore
let recycle: ReturnType<typeof vi.fn>
let sendSearch: (b: SearchBatch) => void
let unmount: () => void

const tick = (ms = 5): Promise<void> => act(() => new Promise<void>((r) => setTimeout(r, ms)))

beforeEach(async () => {
  recycle = vi.fn(async () => ({ ok: true, value: { created: [], problems: [], cancelled: false } }))
  const none = (): (() => undefined) => () => undefined
  const api = {
    version: 't',
    startFolder: async () => 'C:\\a',
    getSettings: async () => ({ ...DEFAULT_SETTINGS }),
    setSettings: async (c: object) => ({ ...DEFAULT_SETTINGS, ...c }),
    places: async () => [],
    drives: async () => [],
    list: async (path: string): Promise<Result<Listing>> =>
      path === 'C:\\a' ? { ok: true, value: { path, parent: 'C:\\', entries: [ent('C:\\a\\locked', { isFolder: true, size: null }), ent('C:\\a\\one.txt')] } } : { ok: false, error: 'Windows does not let you open it.' },
    watch: async () => undefined,
    onFolderChanged: none, onProgress: none, onProblems: none, onFolderViews: none, onPins: none,
    onSearch: (l: (b: SearchBatch) => void) => { sendSearch = l; return () => undefined },
    searchStart: vi.fn(async () => undefined), searchStop: async () => undefined,
    gitRepo: async () => false, dragCancel: async () => undefined, recycle
  }
  root = miniDom({ files: api })
  store = new FileManagerStore(api as unknown as FileManagerApi)
  await store.boot()
  vi.resetModules()
  const { createRoot } = await import('react-dom/client')
  const { App } = await import('@renderer/App')
  const r = createRoot(root as unknown as Element)
  unmount = () => r.unmount()
  await act(() => r.render(<App store={store} thumbs={{ peek: () => null, request: () => () => undefined } as unknown as ThumbLoader} />))
  await tick()
})
afterEach(async () => {
  await act(() => unmount())
  vi.unstubAllGlobals()
})

const press = async (key: string, extra: object = {}): Promise<boolean> => {
  let prevented = false
  await act(() => {
    const at = focused() ?? root
    const e = at.key(key, extra)
    prevented = e.defaultPrevented
    // The browser's own part: Enter presses the focused button.
    if (key === 'Enter' && !prevented && at.nodeName === 'BUTTON') at.click()
  })
  await tick()
  return prevented
}
const select = async (path: string): Promise<void> => {
  await act(() => store.contextOnItem(path, 0, 0))
  await act(() => store.closeMenu())
}

describe('a question', () => {
  it('starts on its answer, so Enter deletes', async () => {
    await select('C:\\a\\one.txt')
    await press('Delete')
    expect(focused()?.textContent).toBe('Delete')
    await press('Enter')
    expect(root.querySelector('[role="dialog"]')).toBeNull()
    expect(recycle).toHaveBeenCalledTimes(1)
  })

  it('does not take an Enter still held from before, and Esc cancels', async () => {
    await select('C:\\a\\one.txt')
    await press('Delete')
    expect(await press('Enter', { repeat: true })).toBe(true)
    await press('Escape')
    expect(root.querySelector('[role="dialog"]')).toBeNull()
    expect(recycle).not.toHaveBeenCalled()
  })
})

describe('a folder that cannot be opened', () => {
  const list = (): MiniNode => root.querySelector('#fm-list')!
  beforeEach(async () => {
    await select('C:\\a\\locked')
    await act(() => list().focus())
    await press('Enter')
    expect(root.querySelector('.fm-error')).not.toBeNull()
  })

  it('puts the focus on the message, and the list behind it is out of reach', async () => {
    expect(focused()?.textContent).toBe('Back to a')
    expect(list().hasAttribute('inert')).toBe(true)
    await press('Delete')
    expect(store.getState().dialog).toBeNull()
    await press('a', { ctrlKey: true })
    expect([...store.getState().sel.selected]).toEqual(['C:\\a\\locked'])
  })

  it('also takes the focus from a column heading of the list', async () => {
    await press('Escape')
    await act(() => root.querySelector('.fm-th__btn')!.focus())
    await act(() => store.navigate('C:\\a\\locked'))
    await tick()
    expect(focused()?.textContent).toBe('Back to a')
  })

  it('keeps the focus on the message after Settings', async () => {
    await act(() => store.openSettings(true))
    await act(() => store.openSettings(false))
    await tick()
    expect(focused()?.textContent).toBe('Back to a')
  })

  it('goes away with Esc, back to the list', async () => {
    expect(await press('Escape')).toBe(true)
    expect(root.querySelector('.fm-error')).toBeNull()
    expect(focused()).toBe(list())
    expect(list().hasAttribute('inert')).toBe(false)
    await press('Delete')
    expect(store.getState().dialog?.title).toContain('locked')
  })

  it('still lets the keys for moving around work', () => {
    const key = (k: string, extra: object = {}): boolean => store.handleKey({ key: k, ctrlKey: false, shiftKey: false, altKey: false, metaKey: false, ...extra })
    expect(key('l', { ctrlKey: true })).toBe(true)
    expect(key('v', { ctrlKey: true })).toBe(false)
    expect(key('F2')).toBe(false)
  })
})

describe('a search that finds only hidden files', () => {
  it('says so in the list and to a screen reader', async () => {
    await act(() => store.setQueryText('notes'))
    await tick(600)
    const id = store.getState().search!.id
    await act(() => sendSearch({ id, entries: [ent('C:\\a\\.notes.txt', { hidden: true })], finished: true, limited: false, skippedFolders: 0 }))
    await tick()
    expect(root.querySelector('.fm-note')?.textContent).toBe('Only hidden items match “notes”. You can show them in Settings.')
    expect(store.getState().announce).toBe('Only hidden items match')
  })
})
