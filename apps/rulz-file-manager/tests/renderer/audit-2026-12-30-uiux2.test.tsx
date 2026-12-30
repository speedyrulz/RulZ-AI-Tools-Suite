// Regression tests for the second UI audit (30 December 2026): a folder that disappears is left for one that is still
// there, the menu says why Git pull is greyed, the focus does not drop away with a button, Settings gives it back,
// a question is described, a message is said once, and long text and paths are not silently cut.
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Entry, FileManagerApi, Listing, OperationProgress, Result } from '@shared/types'
import { DEFAULT_SETTINGS } from '@shared/types'
import { FileManagerStore } from '@renderer/store'
import type { ThumbLoader } from '@renderer/thumbs'
import { focused, miniDom, MiniNode } from './miniDom'

const ent = (path: string, extra: Partial<Entry> = {}): Entry => ({ name: path.slice(path.lastIndexOf('\\') + 1), path, isFolder: false, isLink: false, hidden: false, size: 10, modified: 1000, ...extra })

let root: MiniNode
let store: FileManagerStore
let unmount: () => void
let gone: Set<string>
let repo: boolean
let sendProgress: (p: OperationProgress | null) => void

const tick = (ms = 5): Promise<void> => act(() => new Promise<void>((r) => setTimeout(r, ms)))

beforeEach(async () => {
  gone = new Set()
  repo = false
  const none = (): (() => undefined) => () => undefined
  const api = {
    version: 't',
    startFolder: async () => 'C:\\a\\b\\music',
    getSettings: async () => ({ ...DEFAULT_SETTINGS }),
    setSettings: async (c: object) => ({ ...DEFAULT_SETTINGS, ...c }),
    places: async () => [{ id: 'home', label: 'Home', path: 'C:\\home' }],
    drives: async () => [],
    list: async (path: string): Promise<Result<Listing>> => {
      if (gone.has(path)) return { ok: false, error: 'It was not found.' }
      const cut = path.lastIndexOf('\\')
      return { ok: true, value: { path, parent: cut > 2 ? path.slice(0, cut) : null, entries: [ent(`${path}\\one.zip`)] } }
    },
    watch: async () => undefined,
    onFolderChanged: none, onProblems: none, onFolderViews: none, onPins: none, onSearch: none,
    onProgress: (l: (p: OperationProgress | null) => void) => { sendProgress = l; return () => undefined },
    searchStart: async () => undefined, searchStop: async () => undefined,
    gitRepo: async () => repo, dragCancel: async () => undefined, cancelOperation: async () => undefined
  }
  root = miniDom({ files: api })
  Object.assign(MiniNode.prototype, { setSelectionRange: () => undefined }) // a name field selects its name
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

const key = async (name: string): Promise<void> => {
  await act(() => void (focused() ?? root).key(name))
  await tick()
}
const click = async (node: MiniNode): Promise<void> => {
  await act(() => { node.focus(); node.click() })
  await tick()
}
const goneAway = async (...paths: string[]): Promise<void> => {
  for (const p of paths) gone.add(p)
  await act(() => store.refresh())
  await tick()
}
const errorButton = (): MiniNode => root.querySelector('.fm-error [data-autofocus]')!

describe('the open folder disappears', () => {
  it('offers the folder above, and goes there', async () => {
    await goneAway('C:\\a\\b\\music')
    expect(errorButton().textContent).toBe('Go to the folder above')
    await click(errorButton())
    expect(store.getState().folder).toBe('C:\\a\\b')
    expect(store.getState().error).toBeNull()
  })

  it('goes past folders that are gone too, also with Esc', async () => {
    await goneAway('C:\\a\\b\\music', 'C:\\a\\b')
    await key('Escape')
    expect(store.getState().folder).toBe('C:\\a')
    expect(store.getState().error).toBeNull()
  })

  it('goes to the home folder when nothing above is left', async () => {
    await goneAway('C:\\a\\b\\music', 'C:\\a\\b', 'C:\\a', 'C:\\')
    await click(errorButton())
    expect(store.getState().folder).toBe('C:\\home')
  })

  it('still goes back when it is another folder that cannot be opened', async () => {
    gone.add('C:\\x')
    await act(() => store.navigate('C:\\x'))
    await tick()
    expect(errorButton().textContent).toBe('Back to music')
    await click(errorButton())
    expect(store.getState().folder).toBe('C:\\a\\b\\music')
  })
})

describe('Git pull in the menu', () => {
  const item = (): MiniNode => root.querySelector('[data-id="git-pull"]')!
  const open = async (): Promise<void> => {
    await act(() => store.contextOnEmpty(0, 0))
    await tick()
  }

  it('says why it is greyed', async () => {
    await open()
    expect(item().textContent).toBe('Git pullNot a Git repo')
    expect(item().getAttribute('aria-disabled')).toBe('true')
  })

  it('has no note in a repo', async () => {
    repo = true
    await open()
    expect(item().textContent).toBe('Git pull')
    expect(item().getAttribute('aria-disabled')).toBeNull()
  })
})

describe('the focus', () => {
  it('goes to the list after Dismiss', async () => {
    await act(() => store.toast('Path copied.'))
    await click(root.querySelector('.rz-toast button')!)
    expect(focused()?.id).toBe('fm-list')
  })

  it('goes to the list when the job with the Cancel button is over', async () => {
    await act(() => sendProgress({ id: 'j', kind: 'copy', doneFiles: 0, totalFiles: 2, doneBytes: 0, totalBytes: 10, current: 'one.zip', target: 'C:\\a' }))
    await click(root.querySelector('.fm-job button')!)
    await act(() => sendProgress(null))
    expect(focused()?.id).toBe('fm-list')
  })

  it('goes back to the button that opened Settings', async () => {
    const gear = root.named('Settings')!
    await click(gear)
    await key('Escape')
    expect(root.querySelector('[role="dialog"]')).toBeNull()
    expect(focused()).toBe(gear)
  })
})

describe('a screen reader', () => {
  it('hears what a question is about', async () => {
    await act(() => void store.ask({ title: 'Delete it?', paragraphs: ['It goes to the Recycle Bin.'], buttons: [{ id: 'ok', label: 'OK', kind: 'primary' }], cancelId: 'ok' }))
    const id = root.querySelector('[role="dialog"]')!.getAttribute('aria-describedby')!
    expect(root.querySelector(`#${id}`)?.textContent).toBe('It goes to the Recycle Bin.')
  })

  it('is told a message once', async () => {
    await act(() => { store.toast('Path copied.'); store.toast('It did not work.', 'error') })
    for (const text of ['Path copied.', 'It did not work.']) {
      const said = root.all().filter((n) => (n.hasAttribute('aria-live') || ['status', 'alert'].includes(n.getAttribute('role') ?? '')) && n.textContent.includes(text))
      expect(said.map((n) => n.getAttribute('class'))).toEqual(['fm-toasts'])
    }
  })

  it('can still reach the messages while a box is open', async () => {
    await act(() => store.toast('Cancelled.'))
    await act(() => void store.ask({ title: 'One thing did not work', buttons: [{ id: 'ok', label: 'OK', kind: 'primary' }], cancelId: 'ok' }))
    expect(root.querySelector('.fm-toasts')!.closest('[inert]')).toBeNull()
  })
})

describe('text that does not fit', () => {
  it('ends in an ellipsis and has the whole of it as a tooltip', () => {
    const cell = root.querySelector('.fm-cell--type')!
    expect(cell.querySelector('.fm-name')?.textContent).toBe(cell.textContent)
    expect(cell.getAttribute('title')).toBe(cell.textContent)
  })

  it('one problem is not called "each of these"', async () => {
    await act(() => void store.showProblems([{ path: 'D:\\one.jpg', reason: 'No Recycle Bin.' }]))
    expect(store.getState().dialog?.paragraphs).toEqual(['What happened is under its name:'])
  })

  it('a rename message stays inside the list', async () => {
    const real = MiniNode.prototype.getBoundingClientRect
    vi.spyOn(MiniNode.prototype, 'getBoundingClientRect').mockImplementation(function (this: MiniNode) {
      // the list ends at 800; the message would end at 900
      return this.getAttribute('class') === 'fm-rename__error' ? { left: 600, right: 900, width: 300 } : real.call(this)
    })
    await act(() => store.contextOnItem('C:\\a\\b\\music\\one.zip', 0, 0))
    await act(() => store.startRename())
    await act(() => store.commitRename('a:b'))
    await tick()
    expect(root.querySelector('.fm-rename__error')!.style.left).toBe('-100px')
    vi.restoreAllMocks()
  })

  it('a long address has a button for the folders it hides', async () => {
    expect(root.querySelector('.fm-address__more')).toBeNull()
    Object.assign(root.querySelector('.fm-address__strip')!, { scrollWidth: 2000 })
    Object.assign(window, { innerWidth: 800, innerHeight: 600 })
    await act(() => store.navigate('C:\\a\\b\\music\\deeper'))
    await tick()
    await click(root.querySelector('.fm-address__more')!)
    const items = root.querySelectorAll('[role="menuitem"]')
    expect(items.map((i) => i.textContent)).toEqual(['C:', 'a', 'b', 'music'])
    // the arrow keys, Home and End move among folder paths too
    items[0]!.focus()
    for (const [key, at] of [['ArrowDown', 1], ['End', 3], ['ArrowDown', 0], ['ArrowUp', 3], ['Home', 0]] as const) {
      await act(() => void focused()!.key(key))
      expect(focused()?.textContent, key).toBe(items[at]!.textContent)
    }
    // many folders scroll inside the window; the wheel over them does not close the menu
    const menu = root.querySelector('[role="menu"]')!
    expect(menu.style.maxHeight).toBe(`${588 / (store.getState().settings.zoom / 100)}px`)
    menu.scrollHeight = 2000
    await act(() => void items[0]!.fire('wheel'))
    expect(root.querySelector('[role="menu"]')).toBe(menu)
    await click(items[1]!)
    expect(store.getState().folder).toBe('C:\\a')
  })
})
