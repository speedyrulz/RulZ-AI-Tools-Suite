import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Entry, FileManagerApi, GitPullResult, Listing, PasteCheck, Problem, Result, SearchBatch } from '@shared/types'
import { DEFAULT_SETTINGS } from '@shared/types'
import { dropTarget } from '@renderer/drop'
import { actionById } from '@renderer/actions'
import { FileManagerStore, LOADING_DELAY_MS, SEARCH_DELAY_MS } from '@renderer/store'

function ent(path: string, isFolder = false, extra: Partial<Entry> = {}): Entry {
  const name = path.slice(path.lastIndexOf('\\') + 1)
  return { name, path, isFolder, isLink: false, hidden: false, size: isFolder ? null : 10, modified: 1000, ...extra }
}

interface Fixture {
  api: FileManagerApi
  store: FileManagerStore
  folders: Map<string, Entry[]>
  gates: Map<string, () => void>
  emitSearch(b: SearchBatch): void
  fn: Record<string, ReturnType<typeof vi.fn>>
}

/** A stand-in for window.files whose folder answers can be held back and released. */
function fixture(): Fixture {
  const folders = new Map<string, Entry[]>([
    ['C:\\', [ent('C:\\a', true), ent('C:\\b', true)]],
    ['C:\\a', [ent('C:\\a\\one.txt'), ent('C:\\a\\two.png'), ent('C:\\a\\three.txt'), ent('C:\\a\\sub', true)]],
    ['C:\\b', [ent('C:\\b\\x.txt')]]
  ])
  const hold = new Set<string>()
  const pinListeners = new Set<(p: string[]) => void>()
  const gates = new Map<string, () => void>()
  const search = new Set<(b: SearchBatch) => void>()
  const fn: Record<string, ReturnType<typeof vi.fn>> = {}
  const spy = <T extends (...a: never[]) => unknown>(name: string, impl: T): T => {
    fn[name] = vi.fn(impl)
    return fn[name] as unknown as T
  }
  const api = {
    version: 't',
    startFolder: async () => 'C:\\a',
    getSettings: async () => ({ ...DEFAULT_SETTINGS }),
    setSettings: async (c: object) => ({ ...DEFAULT_SETTINGS, ...c }),
    places: async () => [],
    drives: async () => [],
    list: spy('list', async (path: string): Promise<Result<Listing>> => {
      if (hold.has(path)) await new Promise<void>((r) => gates.set(path, r))
      const entries = folders.get(path)
      if (!entries) return { ok: false, error: 'That folder was not found.' }
      const cut = path.slice(0, path.lastIndexOf('\\'))
      const parent = path === 'C:\\' ? null : cut.endsWith(':') ? `${cut}\\` : cut
      return { ok: true, value: { path, parent, entries } }
    }),
    watch: async () => undefined,
    onFolderChanged: () => () => undefined,
    open: spy('open', async () => ({ ok: true as const, value: { folder: null } })),
    showInExplorer: async () => undefined,
    newWindow: async () => undefined,
    thumbnail: async () => null,
    newFolder: spy('newFolder', async (parent: string) => {
      const p = `${parent}\\New folder`
      folders.set(parent, [...(folders.get(parent) ?? []), ent(p, true)])
      return { ok: true as const, value: p }
    }),
    rename: spy('rename', async (path: string, name: string) => ({ ok: true as const, value: path.replace(/[^\\]+$/, name) })),
    clipboardSet: spy('clipboardSet', async () => ({ ok: true as const, value: null })),
    copyPathText: async () => undefined,
    pasteCheck: spy('pasteCheck', async (): Promise<Result<PasteCheck | null>> => ({ ok: true, value: null })),
    paste: spy('paste', async () => ({ ok: true as const, value: { created: [], problems: [], cancelled: false } })),
    recycle: spy('recycle', async () => ({ ok: true as const, value: { created: [], problems: [], cancelled: false } })),
    cancelOperation: async () => undefined,
    onProgress: () => () => undefined,
    onProblems: () => () => undefined,
    searchStart: spy('searchStart', async () => undefined),
    searchStop: spy('searchStop', async () => undefined),
    onSearch: (l: (b: SearchBatch) => void) => {
      search.add(l)
      return () => search.delete(l)
    },
    pin: spy('pin', async () => ({ ok: true as const, value: null })),
    dragOut: spy('dragOut', async () => ({ ok: true as const, value: null })),
    dragCancel: async () => undefined,
    pathOf: (file: File) => (file as unknown as { path: string }).path,
    dropCheck: spy('dropCheck', async (sources: string[], target: string): Promise<Result<PasteCheck>> => ({ ok: true, value: { id: 1, mode: 'copy', sources, target, conflicts: [] } })),
    setFolderView: spy('setFolderView', async () => ({ ok: true as const, value: null })),
    onFolderViews: () => () => undefined,
    onPins: (l: (p: string[]) => void) => {
      pinListeners.add(l)
      return () => pinListeners.delete(l)
    },
    gitRepo: spy('gitRepo', async (p: string) => p === 'C:\\a\\sub'),
    gitPull: spy('gitPull', async (): Promise<Result<GitPullResult>> => ({ ok: true, value: { name: 'sub', commits: 2 } })),
    openHelp: async () => undefined
  } as unknown as FileManagerApi
  const store = new FileManagerStore(api)
  return {
    api, store, folders, gates, fn,
    emitSearch: (b) => search.forEach((l) => l(b)),
    // holding is switched on through the exposed set
    ...({ hold, pinListeners } as object)
  } as Fixture & { hold: Set<string> }
}

async function boot(f: Fixture): Promise<void> {
  await f.store.boot()
  await vi.waitFor(() => expect(f.store.getState().folder).toBe('C:\\a'))
}

beforeEach(() => vi.useFakeTimers({ shouldAdvanceTime: true }))
afterEach(() => vi.useRealTimers())

describe('opening folders', () => {
  it('loads settings first, then lists the start folder (folders first)', async () => {
    const f = fixture()
    await boot(f)
    const s = f.store.getState()
    expect(s.ready).toBe(true)
    expect(s.rows.map((r) => r.name)).toEqual(['sub', 'one.txt', 'three.txt', 'two.png'])
  })

  it('ignores the answer of an older navigation', async () => {
    const f = fixture()
    await boot(f)
    const hold = (f as unknown as { hold: Set<string> }).hold
    hold.add('C:\\b')
    const slow = f.store.navigate('C:\\b')
    await f.store.navigate('C:\\')
    expect(f.store.getState().folder).toBe('C:\\')
    f.gates.get('C:\\b')?.()
    await slow
    expect(f.store.getState().folder).toBe('C:\\')
  })

  it('shows loading only after 200 ms', async () => {
    const f = fixture()
    await boot(f)
    const hold = (f as unknown as { hold: Set<string> }).hold
    hold.add('C:\\b')
    void f.store.navigate('C:\\b')
    await vi.advanceTimersByTimeAsync(LOADING_DELAY_MS - 50)
    expect(f.store.getState().loading).toBe(false)
    await vi.advanceTimersByTimeAsync(100)
    expect(f.store.getState().loading).toBe(true)
    f.gates.get('C:\\b')?.()
    await vi.waitFor(() => expect(f.store.getState().loading).toBe(false))
    expect(f.store.getState().folder).toBe('C:\\b')
  })

  it('an error stays on the page, the folder stays where it was', async () => {
    const f = fixture()
    await boot(f)
    await f.store.navigate('C:\\missing')
    const s = f.store.getState()
    expect(s.error?.message).toBe('That folder was not found.')
    expect(s.folder).toBe('C:\\a')
    f.store.dismissError()
    expect(f.store.getState().error).toBeNull()
  })

  it('going up selects the folder you came from', async () => {
    const f = fixture()
    await boot(f)
    f.store.up()
    await vi.waitFor(() => expect(f.store.getState().folder).toBe('C:\\'))
    expect([...f.store.getState().sel.selected]).toEqual(['C:\\a'])
  })

  it('Back brings back the selection and the scroll position', async () => {
    const f = fixture()
    await boot(f)
    f.store.clickItem('C:\\a\\two.png', { ctrl: false, shift: false })
    f.store.reportScroll(320)
    await f.store.navigate('C:\\b')
    f.store.back()
    await vi.waitFor(() => expect(f.store.getState().folder).toBe('C:\\a'))
    const s = f.store.getState()
    expect([...s.sel.selected]).toEqual(['C:\\a\\two.png'])
    expect(s.scrollRequest.top).toBe(320)
  })

  it('a refresh keeps the selection and does not ask for a new scroll position', async () => {
    const f = fixture()
    await boot(f)
    f.store.clickItem('C:\\a\\one.txt', { ctrl: false, shift: false })
    const nonce = f.store.getState().scrollRequest.nonce
    f.folders.set('C:\\a', [...(f.folders.get('C:\\a') as Entry[]), ent('C:\\a\\zzz.txt')])
    await f.store.refresh()
    const s = f.store.getState()
    expect(s.rows.length).toBe(5)
    expect([...s.sel.selected]).toEqual(['C:\\a\\one.txt'])
    expect(s.scrollRequest.nonce).toBe(nonce)
  })
})

describe('new folder and rename', () => {
  it('a new folder is selected and goes straight into renaming', async () => {
    const f = fixture()
    await boot(f)
    await f.store.newFolder()
    const s = f.store.getState()
    expect(s.renaming?.path).toBe('C:\\a\\New folder')
    expect([...s.sel.selected]).toEqual(['C:\\a\\New folder'])
  })

  it('saves once even when Enter is followed by the blur', async () => {
    const f = fixture()
    await boot(f)
    f.store.clickItem('C:\\a\\one.txt', { ctrl: false, shift: false })
    f.store.startRename()
    const first = f.store.commitRename('uno.txt')
    const second = f.store.commitRename('uno.txt')
    await Promise.all([first, second])
    expect(f.fn.rename).toHaveBeenCalledTimes(1)
  })

  it('asks once when the extension changes, and keeps the field when the answer is no', async () => {
    const f = fixture()
    await boot(f)
    f.store.clickItem('C:\\a\\one.txt', { ctrl: false, shift: false })
    f.store.startRename()
    const saving = f.store.commitRename('one.md')
    await vi.waitFor(() => expect(f.store.getState().dialog?.title).toMatch(/extension/))
    f.store.commitRename('one.md') // the blur caused by the box
    f.store.answerDialog('keep')
    await saving
    expect(f.fn.rename).not.toHaveBeenCalled()
    expect(f.store.getState().renaming?.busy).toBe(false)
  })

  it('an error keeps the field open and says why', async () => {
    const f = fixture()
    await boot(f)
    f.fn.rename?.mockResolvedValueOnce({ ok: false, error: 'There is already an item with that name.' })
    f.store.clickItem('C:\\a\\one.txt', { ctrl: false, shift: false })
    f.store.startRename()
    await f.store.commitRename('three.txt')
    expect(f.store.getState().renaming?.error).toBe('There is already an item with that name.')
    await f.store.commitRename('bad:name.txt')
    expect(f.store.getState().renaming?.error).toMatch(/cannot have/)
  })
})

describe('delete and paste', () => {
  it('delete uses the paths that were selected when the box opened', async () => {
    const f = fixture()
    await boot(f)
    f.store.clickItem('C:\\a\\one.txt', { ctrl: false, shift: false })
    const done = f.store.remove()
    expect(f.store.getState().dialog?.buttons.find((b) => b.autofocus)?.id).toBe('delete')
    f.store.clickItem('C:\\a\\two.png', { ctrl: false, shift: false }) // the selection changes meanwhile
    f.store.answerDialog('delete')
    await done
    expect(f.fn.recycle).toHaveBeenCalledWith(['C:\\a\\one.txt'])
  })

  it('cancelling the box deletes nothing', async () => {
    const f = fixture()
    await boot(f)
    f.store.clickItem('C:\\a\\one.txt', { ctrl: false, shift: false })
    const done = f.store.remove()
    f.store.answerDialog('cancel')
    await done
    expect(f.fn.recycle).not.toHaveBeenCalled()
  })

  it('paste with nothing to paste says so', async () => {
    const f = fixture()
    await boot(f)
    await f.store.paste()
    expect(f.store.getState().toasts.at(-1)?.text).toMatch(/no files to paste/)
  })

  it('paste with conflicts asks, lists up to 8 names and then "and N more"', async () => {
    const f = fixture()
    await boot(f)
    const names = Array.from({ length: 11 }, (_, i) => `f${i}.txt`)
    f.fn.pasteCheck?.mockResolvedValueOnce({
      ok: true, value: { id: 1, mode: 'copy', sources: names.map((n) => `C:\\b\\${n}`), target: 'C:\\a', conflicts: names.map((name) => ({ name, isFolder: false })) }
    })
    const done = f.store.paste()
    await vi.waitFor(() => expect(f.store.getState().dialog).not.toBeNull())
    const d = f.store.getState().dialog
    expect(d?.list?.length).toBe(8)
    expect(d?.more).toBe('and 3 more')
    expect(d?.paragraphs?.join(' ')).toMatch(/Recycle Bin/)
    expect(d?.paragraphs?.join(' ')).toMatch(/never merged/)
    f.store.answerDialog('replace')
    await done
    expect(f.fn.paste?.mock.calls[0]?.[1]).toBe('replace')
  })

  it('cancelling the conflict box pastes nothing', async () => {
    const f = fixture()
    await boot(f)
    f.fn.pasteCheck?.mockResolvedValueOnce({ ok: true, value: { id: 1, mode: 'copy', sources: ['C:\\b\\x.txt'], target: 'C:\\a', conflicts: [{ name: 'x.txt', isFolder: false }] } })
    const done = f.store.paste()
    await vi.waitFor(() => expect(f.store.getState().dialog).not.toBeNull())
    f.store.answerDialog('cancel')
    await done
    expect(f.fn.paste).not.toHaveBeenCalled()
  })

  it('moving into the folder the items are already in says so', async () => {
    const f = fixture()
    await boot(f)
    f.fn.pasteCheck?.mockResolvedValueOnce({ ok: true, value: { id: 1, mode: 'move', sources: ['C:\\a\\one.txt'], target: 'C:\\a', conflicts: [] } })
    await f.store.paste()
    expect(f.fn.paste).not.toHaveBeenCalled()
    expect(f.store.getState().toasts.at(-1)?.text).toMatch(/already in this folder/)
  })

  it('problems are listed in a box with the path and the reason; a cancel gives a toast', async () => {
    const f = fixture()
    await boot(f)
    f.fn.recycle?.mockResolvedValueOnce({ ok: true, value: { created: [], problems: [{ path: 'C:\\a\\one.txt', reason: 'It is in use.' }], cancelled: true } })
    f.store.clickItem('C:\\a\\one.txt', { ctrl: false, shift: false })
    const done = f.store.remove()
    f.store.answerDialog('delete')
    await vi.waitFor(() => expect(f.store.getState().dialog?.list?.[0]).toEqual({ primary: 'C:\\a\\one.txt', secondary: 'It is in use.' }))
    expect(f.store.getState().toasts.some((t) => /Cancelled/.test(t.text))).toBe(true)
    f.store.answerDialog('ok')
    await done
  })

  it('after a cancelled delete the search looks again instead of dropping files that are still there', async () => {
    const f = fixture()
    await boot(f)
    f.store.setQueryText('one')
    f.store.submitSearch()
    const id = f.store.getState().search?.id as string
    f.emitSearch({ id, entries: [ent('C:\\a\\sub\\one.txt')], finished: true, limited: false, skippedFolders: 0 })
    f.store.clickItem('C:\\a\\sub\\one.txt', { ctrl: false, shift: false })
    f.fn.recycle?.mockResolvedValueOnce({ ok: true, value: { created: [], problems: [], cancelled: true } })
    const done = f.store.remove()
    f.store.answerDialog('delete')
    await done
    expect(f.fn.searchStart).toHaveBeenCalledTimes(2)
  })

  it('a skipped item stays in the search results', async () => {
    const f = fixture()
    await boot(f)
    f.store.setQueryText('x')
    f.store.submitSearch()
    const id = f.store.getState().search?.id as string
    f.emitSearch({ id, entries: [ent('C:\\a\\sub\\x.txt'), ent('C:\\a\\sub\\xx.txt')], finished: true, limited: false, skippedFolders: 0 })
    f.fn.pasteCheck?.mockResolvedValueOnce({
      ok: true,
      value: { id: 1, mode: 'move', sources: ['C:\\a\\sub\\x.txt', 'C:\\a\\sub\\xx.txt'], target: 'C:\\a', conflicts: [{ name: 'x.txt', isFolder: false }] }
    })
    const done = f.store.paste()
    await vi.waitFor(() => expect(f.store.getState().dialog).not.toBeNull())
    f.store.answerDialog('skip')
    await done
    expect(f.store.getState().search?.entries.map((e) => e.name)).toEqual(['x.txt'])
  })

  it('cut paths look faded until the paste', async () => {
    const f = fixture()
    await boot(f)
    f.store.clickItem('C:\\a\\one.txt', { ctrl: false, shift: false })
    f.store.commands.cut()
    await vi.waitFor(() => expect(f.store.getState().cut.has('C:\\a\\one.txt')).toBe(true))
    await f.store.navigate('C:\\b')
    f.fn.pasteCheck?.mockResolvedValueOnce({ ok: true, value: { id: 1, mode: 'move', sources: ['C:\\a\\one.txt'], target: 'C:\\b', conflicts: [] } })
    await f.store.paste()
    expect(f.store.getState().cut.size).toBe(0)
  })
})

describe('open', () => {
  it('a folder opens in the window; more than 10 files ask first', async () => {
    const f = fixture()
    await boot(f)
    f.store.clickItem('C:\\a\\sub', { ctrl: false, shift: false })
    f.folders.set('C:\\a\\sub', [])
    await f.store.openSelected()
    expect(f.store.getState().folder).toBe('C:\\a\\sub')

    const many = Array.from({ length: 12 }, (_, i) => ent(`C:\\b\\f${i}.txt`))
    f.folders.set('C:\\b', many)
    await f.store.navigate('C:\\b')
    f.store.selectAll()
    const opening = f.store.openSelected()
    await vi.waitFor(() => expect(f.store.getState().dialog?.title).toMatch(/Open 12 items/))
    expect(f.fn.open).not.toHaveBeenCalled()
    f.store.answerDialog('open')
    await opening
    expect(f.fn.open).toHaveBeenCalledTimes(12)
  })
})

describe('search', () => {
  it('starts after a pause, needs a character, ignores other searches and ends with Esc', async () => {
    const f = fixture()
    await boot(f)
    f.store.setQueryText('tw')
    expect(f.fn.searchStart).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(SEARCH_DELAY_MS + 10)
    expect(f.fn.searchStart).toHaveBeenCalledTimes(1)
    const id = f.fn.searchStart?.mock.calls[0]?.[0] as string
    f.emitSearch({ id: 'other', entries: [ent('C:\\a\\stale.txt')], finished: false, limited: false, skippedFolders: 0 })
    f.emitSearch({ id, entries: [ent('C:\\a\\two.png')], finished: false, limited: false, skippedFolders: 0 })
    await vi.advanceTimersByTimeAsync(200)
    expect(f.store.getState().rows.map((r) => r.name)).toEqual(['two.png'])
    f.emitSearch({ id, entries: [], finished: true, limited: true, skippedFolders: 2 })
    expect(f.store.getState().search).toMatchObject({ finished: true, limited: true, skipped: 2 })
    expect(f.store.handleEscape()).toBe(true)
    expect(f.store.getState().search).toBeNull()
    expect(f.store.getState().queryText).toBe('')
    expect(f.fn.searchStop).toHaveBeenCalled()
    expect(f.store.getState().rows.length).toBe(4)
  })

  it('Enter starts at once; an empty field does not search', async () => {
    const f = fixture()
    await boot(f)
    f.store.setQueryText('  ')
    f.store.submitSearch()
    expect(f.fn.searchStart).not.toHaveBeenCalled()
    f.store.setQueryText('x')
    f.store.submitSearch()
    expect(f.fn.searchStart).toHaveBeenCalledTimes(1)
  })

  it('results that are gone after an operation are removed', async () => {
    const f = fixture()
    await boot(f)
    f.store.setQueryText('t')
    f.store.submitSearch()
    const id = f.fn.searchStart?.mock.calls[0]?.[0] as string
    f.emitSearch({ id, entries: [ent('C:\\a\\one.txt'), ent('C:\\a\\two.png')], finished: true, limited: false, skippedFolders: 0 })
    f.store.clickItem('C:\\a\\one.txt', { ctrl: false, shift: false })
    const done = f.store.remove()
    f.store.answerDialog('delete')
    await done
    expect(f.store.getState().rows.map((r) => r.name)).toEqual(['two.png'])
  })

  it('navigating ends the search', async () => {
    const f = fixture()
    await boot(f)
    f.store.setQueryText('t')
    f.store.submitSearch()
    await f.store.navigate('C:\\b')
    expect(f.store.getState().search).toBeNull()
    expect(f.store.getState().queryText).toBe('')
  })
})

describe('settings', () => {
  it('hidden entries are left out unless asked', async () => {
    const f = fixture()
    f.folders.set('C:\\a', [ent('C:\\a\\.secret', false, { hidden: true }), ent('C:\\a\\open.txt')])
    await boot(f)
    expect(f.store.getState().rows.length).toBe(1)
    await f.store.setSettings({ showHidden: true })
    expect(f.store.getState().rows.length).toBe(2)
  })
})

describe('found in review', () => {
  const plain = { ctrl: false, shift: false }
  const holdOf = (f: Fixture): Set<string> => (f as unknown as { hold: Set<string> }).hold

  it('a key held down pastes and opens once, but keeps moving through folders', async () => {
    const f = fixture()
    await boot(f)
    const v = { key: 'v', ctrlKey: true, shiftKey: false, altKey: false, metaKey: false }
    expect(f.store.handleKey(v)).toBe(true)
    expect(f.store.handleKey({ ...v, repeat: true })).toBe(true)
    expect(f.fn.pasteCheck).toHaveBeenCalledTimes(1)
    f.store.handleKey({ key: 'ArrowUp', ctrlKey: false, shiftKey: false, altKey: true, metaKey: false, repeat: true })
    await vi.waitFor(() => expect(f.store.getState().folder).toBe('C:\\'))
  })

  it('the window does not wait for the drives', async () => {
    const f = fixture()
    f.api.drives = () => new Promise(() => undefined)
    await boot(f)
    expect(f.store.getState().ready).toBe(true)
  })

  it('a search typed while a folder loads ends when the folder opens', async () => {
    const f = fixture()
    await boot(f)
    holdOf(f).add('C:\\b')
    const going = f.store.navigate('C:\\b')
    f.store.setQueryText('t')
    f.store.submitSearch()
    expect(f.store.getState().search).not.toBeNull()
    f.gates.get('C:\\b')?.()
    await going
    expect(f.store.getState().search).toBeNull()
    expect(f.fn.searchStop).toHaveBeenCalled()
    expect(f.store.getState().rows.map((r) => r.name)).toEqual(['x.txt'])
  })

  it('a refresh that overtakes another still selects and names the new folder', async () => {
    const f = fixture()
    await boot(f)
    holdOf(f).add('C:\\a')
    const p = 'C:\\a\\New folder'
    const making = f.store.newFolder()
    await vi.waitFor(() => expect(f.gates.has('C:\\a')).toBe(true))
    const first = f.gates.get('C:\\a')
    holdOf(f).clear()
    await f.store.refresh()
    first?.()
    await making
    expect(f.store.getState().sel.selected.has(p)).toBe(true)
    expect(f.store.getState().renaming?.path).toBe(p)
  })

  it('a rename ends when its file is gone, and the list gets the keys back', async () => {
    const f = fixture()
    await boot(f)
    f.store.clickItem('C:\\a\\one.txt', plain)
    f.store.startRename()
    const nonce = f.store.getState().focusRequest.nonce
    f.folders.set('C:\\a', [ent('C:\\a\\two.png')])
    await f.store.refresh()
    expect(f.store.getState().renaming).toBeNull()
    expect(f.store.getState().focusRequest).toEqual({ target: 'list', nonce: nonce + 1 })
  })

  it('renaming a folder in the results also moves what is inside it', async () => {
    const f = fixture()
    await boot(f)
    f.store.setQueryText('s')
    f.store.submitSearch()
    const id = f.fn.searchStart?.mock.calls[0]?.[0] as string
    f.emitSearch({ id, entries: [ent('C:\\a\\sub', true), ent('C:\\a\\sub\\s.txt'), ent('C:\\a\\subway.txt')], finished: true, limited: false, skippedFolders: 0 })
    f.store.clickItem('C:\\a\\sub', plain)
    f.store.startRename()
    await f.store.commitRename('new')
    expect(f.store.getState().rows.map((r) => r.path).sort()).toEqual(['C:\\a\\new', 'C:\\a\\new\\s.txt', 'C:\\a\\subway.txt'])
  })

  it('a long search text is cut, and a search that cannot start says so', async () => {
    const f = fixture()
    await boot(f)
    f.fn.searchStart?.mockRejectedValueOnce(new Error('no'))
    f.store.setQueryText('x'.repeat(5000))
    f.store.submitSearch()
    expect((f.fn.searchStart?.mock.calls[0]?.[2] as string).length).toBe(1000)
    await vi.waitFor(() => expect(f.store.getState().search?.finished).toBe(true))
    expect(f.store.getState().toasts.at(-1)?.tone).toBe('error')
  })

  it('each box of a queue is a new one', async () => {
    const f = fixture()
    await boot(f)
    void f.store.showProblems([{ path: 'a', reason: 'b' }])
    void f.store.showProblems([{ path: 'c', reason: 'd' }])
    const n = f.store.getState().dialogNonce
    f.store.answerDialog('ok')
    expect(f.store.getState().dialog).not.toBeNull()
    expect(f.store.getState().dialogNonce).not.toBe(n)
  })
})

describe('found in the audit', () => {
  const plain = { ctrl: false, shift: false }
  const change = async (f: Fixture): Promise<(path: string) => void> => {
    let tell: (path: string) => void = () => undefined
    f.api.onFolderChanged = (l) => ((tell = l), () => undefined)
    await boot(f)
    return (path) => tell(path)
  }

  it('a slow folder that keeps changing is listed once at a time, and the list follows', async () => {
    const f = fixture()
    const changed = await change(f)
    let running = 0
    let most = 0
    let n = 0
    f.api.list = async (path) => {
      most = Math.max(most, ++running)
      const entries = [ent(`C:\\a\\${++n}.txt`)]
      await new Promise((r) => setTimeout(r, 1500))
      running--
      return { ok: true, value: { path, parent: 'C:\\', entries } }
    }
    const shown = new Set<string>()
    for (let second = 0; second < 20; second++) {
      changed('C:\\a')
      await vi.advanceTimersByTimeAsync(1000)
      shown.add(f.store.getState().rows[0]?.name ?? '')
    }
    expect(most).toBe(1)
    expect(shown.size).toBeGreaterThanOrEqual(5)
    expect(n).toBeLessThanOrEqual(8) // it rests as long as it works
    changed('C:\\a')
    await vi.advanceTimersByTimeAsync(10_000)
    expect(f.store.getState().rows[0]?.name).toBe(`${n}.txt`)
    expect(running).toBe(0)
  })

  it('a change is not lost when its listing is overtaken by a folder that cannot be opened, nor does it hold up another folder', async () => {
    const f = fixture()
    const changed = await change(f)
    const hold = (f as unknown as { hold: Set<string> }).hold
    hold.add('C:\\a')
    changed('C:\\a')
    await vi.advanceTimersByTimeAsync(300)
    await f.store.navigate('C:\\missing')
    hold.clear()
    f.folders.set('C:\\a', [ent('C:\\a\\new.txt')])
    f.gates.get('C:\\a')?.()
    await vi.advanceTimersByTimeAsync(5000)
    expect(f.store.getState().rows.map((r) => r.name)).toEqual(['new.txt'])

    hold.add('C:\\a') // never answers again
    changed('C:\\a')
    await vi.advanceTimersByTimeAsync(300)
    await f.store.navigate('C:\\b')
    f.folders.set('C:\\b', [ent('C:\\b\\new.txt')])
    changed('C:\\b')
    await vi.advanceTimersByTimeAsync(300)
    expect(f.store.getState().rows.map((r) => r.name)).toEqual(['new.txt'])
  })

  it('the note about a folder that could not be opened stays when the open folder changes', async () => {
    const f = fixture()
    const changed = await change(f)
    await f.store.navigate('C:\\locked')
    changed('C:\\a')
    await vi.advanceTimersByTimeAsync(500)
    expect(f.fn.list).toHaveBeenCalledTimes(3)
    expect(f.store.getState().error?.path).toBe('C:\\locked')
    f.store.commands.refresh()
    expect(f.store.getState().error).toBeNull()
  })

  it('begins to watch with what the listing said about the folder', async () => {
    const f = fixture()
    const watch = vi.fn(async () => undefined)
    f.api.watch = watch
    f.api.list = async (path) => ({ ok: true, value: { path, parent: 'C:\\', entries: [], modified: 7 } })
    await boot(f)
    expect(watch).toHaveBeenLastCalledWith('C:\\a', 7)
  })

  it('a name that begins with a space is not changed by looking at it', async () => {
    const f = fixture()
    f.folders.set('C:\\a', [ent('C:\\a\\ notes.txt')])
    await boot(f)
    f.store.clickItem('C:\\a\\ notes.txt', plain)
    f.store.startRename()
    await f.store.commitRename(' notes.txt')
    expect(f.fn.rename).not.toHaveBeenCalled()
    expect(f.store.getState().renaming).toBeNull()
  })

  it('Back goes to a renamed folder under its new name', async () => {
    const f = fixture()
    f.folders.set('C:\\a\\sub', [])
    f.folders.set('C:\\a\\new', [])
    await boot(f)
    await f.store.navigate('C:\\a\\sub')
    await f.store.navigate('C:\\a')
    f.store.clickItem('C:\\a\\sub', plain)
    f.store.startRename()
    await f.store.commitRename('new')
    f.folders.delete('C:\\a\\sub')
    f.store.back()
    await vi.waitFor(() => expect(f.store.getState().folder).toBe('C:\\a\\new'))
    expect(f.store.getState().error).toBeNull()
  })

  it('Back and Forward go past a folder that is gone, and Try again keeps the way forward', async () => {
    const f = fixture()
    f.folders.set('C:\\a\\sub', [])
    await boot(f)
    await f.store.navigate('C:\\a\\sub')
    await f.store.navigate('C:\\b')
    f.folders.delete('C:\\a\\sub')
    f.store.back()
    await vi.waitFor(() => expect(f.store.getState().error?.path).toBe('C:\\a\\sub'))
    f.store.dismissError()
    f.store.back()
    await vi.waitFor(() => expect(f.store.getState().folder).toBe('C:\\a'))
    f.store.forward()
    await vi.waitFor(() => expect(f.store.getState().error?.path).toBe('C:\\a\\sub'))
    f.store.forward()
    await vi.waitFor(() => expect(f.store.getState().folder).toBe('C:\\b'))
    f.store.back()
    await vi.waitFor(() => expect(f.store.getState().error).not.toBeNull())
    f.folders.set('C:\\a\\sub', []) // the drive is back
    f.store.retryError()
    await vi.waitFor(() => expect(f.store.getState().folder).toBe('C:\\a\\sub'))
    expect(f.store.actionContext()).toMatchObject({ canBack: true, canForward: true })
  })

  it('several items with the same name: the question says so, and after Skip the first one is gone from the results', async () => {
    const f = fixture()
    await boot(f)
    f.store.setQueryText('x')
    f.store.submitSearch()
    const id = f.store.getState().search?.id as string
    const sources = ['C:\\a\\1\\x.txt', 'C:\\a\\2\\x.txt']
    f.emitSearch({ id, entries: sources.map((p) => ent(p)), finished: true, limited: false, skippedFolders: 0 })
    f.fn.pasteCheck?.mockResolvedValueOnce({ ok: true, value: { id: 1, mode: 'move', sources, target: 'C:\\a', conflicts: [{ name: 'x.txt', isFolder: false, severalSources: true }] } })
    f.fn.paste?.mockResolvedValueOnce({ ok: true, value: { created: ['C:\\a\\x.txt'], problems: [{ path: sources[1] as string, reason: 'r' }], cancelled: false } })
    void f.store.paste()
    await vi.waitFor(() => expect(f.store.getState().dialog?.title).toBe('Several items have the same name'))
    expect(f.store.getState().dialog?.buttons.map((b) => b.id)).toEqual(['cancel', 'skip', 'keep-both'])
    f.store.answerDialog('skip')
    await vi.waitFor(() => expect(f.store.getState().dialog?.list?.[0]?.primary).toBe(sources[1]))
    expect(f.store.getState().search?.entries.map((e) => e.path)).toEqual([sources[1]])
  })

  it('shows what did not work in an operation of a window that is closed', async () => {
    const f = fixture()
    let tell: (p: Problem[]) => void = () => undefined
    f.api.onProblems = (l) => ((tell = l), () => undefined)
    await boot(f)
    tell([{ path: 'C:\\x', reason: 'It is in use.' }])
    expect(f.store.getState().dialog?.list).toEqual([{ primary: 'C:\\x', secondary: 'It is in use.' }])
  })
})

describe('Git pull', () => {
  it('lights up in the menu of a folder in a repo, and is not there for a file', async () => {
    const f = fixture()
    await boot(f)
    f.store.contextOnItem('C:\\a\\sub', 0, 0)
    expect(f.store.actionContext().canPull).toBe(false)
    await vi.waitFor(() => expect(f.store.actionContext().canPull).toBe(true))
    expect(actionById('git-pull')?.when(f.store.actionContext())).toBe(true)
    f.store.contextOnItem('C:\\a\\one.txt', 0, 0)
    expect(actionById('git-pull')?.when(f.store.actionContext())).toBe(false)
    f.store.contextOnEmpty(0, 0)
    await vi.waitFor(() => expect(f.fn.gitRepo).toHaveBeenLastCalledWith('C:\\a'))
    expect(f.store.actionContext().canPull).toBe(false)
  })

  it('says how many commits came in, and shows what Git said when it fails', async () => {
    const f = fixture()
    await boot(f)
    f.store.clickItem('C:\\a\\sub', { ctrl: false, shift: false })
    const run = f.store.gitPull()
    expect(f.store.getState().pulling).toEqual(['C:\\a\\sub'])
    await f.store.gitPull()
    await run
    expect(f.fn.gitPull).toHaveBeenCalledTimes(1)
    expect(f.store.getState().pulling).toEqual([])
    expect(f.store.getState().toasts.at(-1)?.text).toBe('sub: pulled 2 new commits.')
    f.fn.gitPull?.mockResolvedValueOnce({ ok: false, error: 'Reason.\nfatal: x' })
    const failed = f.store.gitPull()
    await vi.waitFor(() => expect(f.store.getState().dialog?.paragraphs).toEqual(['Reason.', 'Git said:']))
    expect(f.store.getState().dialog?.list).toEqual([{ primary: 'fatal: x' }])
    f.store.answerDialog('ok')
    await failed
  })
})

describe('settings', () => {
  it('each folder keeps its own view; the others use the one from Settings', async () => {
    const f = fixture()
    f.folders.set('C:\\a\\sub', [])
    await boot(f)
    const view = (): string => f.store.actionContext().view
    f.store.runAction('view-icons')
    expect(f.fn.setFolderView).toHaveBeenLastCalledWith('C:\\a', 'icons')
    expect(view()).toBe('icons')
    await f.store.navigate('C:\\a\\sub')
    expect(view()).toBe('details')
    await f.store.setSettings({ zoom: 100 })
    await f.store.navigate('C:\\a')
    expect(view()).toBe('icons')
  })

  it('an older answer does not undo a newer change, as while the size slider is dragged', async () => {
    const f = fixture()
    await boot(f)
    const answers: (() => void)[] = []
    f.api.setSettings = (c) => new Promise((r) => answers.push(() => r({ ...DEFAULT_SETTINGS, ...c })))
    const both = [f.store.setSettings({ iconSize: 160 }), f.store.setSettings({ iconSize: 176 })]
    answers[0]?.()
    await both[0]
    expect(f.store.getState().settings.iconSize).toBe(176)
    answers[1]?.()
    await both[1]
    expect(f.store.getState().settings.iconSize).toBe(176)
  })
})

describe('files dropped into the window', () => {
  const file = (path: string): File => ({ path }) as unknown as File
  it('are copied to the folder; without a path, or already there, nothing happens', async () => {
    const f = fixture()
    await boot(f)
    await f.store.drop([file('D:\\x.txt'), file('')], 'C:\\a')
    expect(f.fn.dropCheck).toHaveBeenLastCalledWith(['D:\\x.txt'], 'C:\\a')
    expect(f.fn.paste).toHaveBeenLastCalledWith({ id: 1, mode: 'copy', sources: ['D:\\x.txt'], target: 'C:\\a', conflicts: [] }, 'keep-both')
    await f.store.drop([file('')], 'C:\\a')
    f.api.dropCheck = async (_s, target) => ({ ok: true, value: { id: 1, mode: 'copy', sources: [], target, conflicts: [] } })
    await f.store.drop([file('C:\\a\\one.txt')], 'C:\\a')
    expect(f.fn.paste).toHaveBeenCalledTimes(1)
  })

  it('go to the folder under the pointer, else the open one, and nowhere while a box is open', async () => {
    const f = fixture()
    await boot(f)
    const s = f.store.getState()
    const el = (o: { drop?: string; path?: string; list?: boolean }): Pick<Element, 'closest'> => ({
      closest: ((q: string) => (q === '[data-drop]' && o.drop ? { dataset: { drop: o.drop } } : q === '[data-path]' && o.path ? { dataset: { path: o.path } } : q === '#fm-list' && o.list ? {} : null)) as Element['closest']
    })
    expect(dropTarget(el({ drop: 'D:\\' }), s)).toBe('D:\\')
    expect(dropTarget(el({ path: 'C:\\a\\sub', list: true }), s)).toBe('C:\\a\\sub')
    expect(dropTarget(el({ path: 'C:\\a\\one.txt', list: true }), s)).toBe('C:\\a')
    expect(dropTarget(el({ list: true }), s)).toBe('C:\\a')
    expect(dropTarget(el({ list: true }), { ...s, settingsOpen: true })).toBeNull()
    expect(dropTarget(el({ list: true }), { ...s, loading: true })).toBeNull()
    expect(dropTarget(el({}), s)).toBeNull()
  })
})

describe('dragging out', () => {
  it('takes the selection along, the pressed item first, or only an item outside it', async () => {
    const f = fixture()
    await boot(f)
    const keys = f.store.getState().keys
    const [first, second, third] = keys as [string, string, string]
    f.store.clickItem(first, { ctrl: false, shift: false })
    f.store.clickItem(second, { ctrl: true, shift: false })
    await f.store.dragOut(second)
    expect(f.fn.dragOut).toHaveBeenLastCalledWith([second, first])
    await f.store.dragOut(third)
    expect(f.fn.dragOut).toHaveBeenLastCalledWith([third])
  })
})

describe('pinned folders', () => {
  it('a pin made in another window while this one starts is not lost', async () => {
    const f = fixture()
    f.api.places = async () => {
      ;(f as unknown as { pinListeners: Set<(p: string[]) => void> }).pinListeners.forEach((l) => l(['D:\\x']))
      return []
    }
    await boot(f)
    expect(f.store.getState().settings.pinned).toEqual(['D:\\x'])
    await f.store.setSettings({ zoom: 100 })
    expect(f.store.getState().settings.pinned).toEqual(['D:\\x'])
  })

  it('offers Pin or Unpin for one folder, and neither for a file or what the sidebar already has', async () => {
    const f = fixture()
    f.api.drives = async () => [{ path: 'C:\\', label: 'Disk', kind: 'fixed', total: null, free: null }]
    await boot(f)
    await vi.waitFor(() => expect(f.store.getState().drives).toHaveLength(1))
    const offered = (): string[] => ['pin', 'unpin'].filter((id) => actionById(id)?.when(f.store.actionContext()))
    f.store.contextOnItem('C:\\a\\sub', 0, 0)
    expect(offered()).toEqual(['pin'])
    f.store.runAction('pin')
    expect(f.fn.pin).toHaveBeenLastCalledWith('C:\\a\\sub', true)
    ;(f as unknown as { pinListeners: Set<(p: string[]) => void> }).pinListeners.forEach((l) => l(['C:\\A\\SUB']))
    expect(offered()).toEqual(['unpin'])
    f.store.contextOnItem('C:\\a\\one.txt', 0, 0)
    expect(offered()).toEqual([])
    f.store.contextOnEmpty(0, 0)
    expect(offered()).toEqual(['pin'])
    await f.store.navigate('C:\\')
    expect(offered()).toEqual([])
  })
})
