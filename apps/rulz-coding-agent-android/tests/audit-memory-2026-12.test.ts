import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { ProjectFileContent } from '../src/shared/types'
import { createBrowseStore } from '../src/lib/browseLogic'

const scope = { computer: 'c1', project: 'P1' }

describe('reading the open file again', () => {
  let answer: () => Promise<ProjectFileContent>
  const make = () =>
    createBrowseStore({
      list: async (_p, dir) => ({ dir, entries: [] }),
      read: () => answer(),
      isUnknown: () => false,
      isConnection: (e) => /connection/.test(String(e)),
      message: (e) => (e instanceof Error ? e.message : String(e))
    })
  const text = (t: string, size = t.length): ProjectFileContent => ({ path: 'a.ts', size, kind: 'text', text: t })
  let store: ReturnType<typeof make>
  beforeEach(async () => {
    answer = async () => text('one')
    store = make()
    store.getState().setScope(scope)
    await store.getState().openFile('a.ts')
  })

  it('keeps the copy in memory when nothing changed, instead of holding a second one', async () => {
    const before = store.getState().file
    await store.getState().refresh()
    expect(store.getState().file).toBe(before)
  })
  it('still shows a changed text, a changed size and a file that is no longer text', async () => {
    answer = async () => text('two')
    await store.getState().refresh()
    expect(store.getState().file).toMatchObject({ state: 'ready', content: { text: 'two' } })
    answer = async () => text('two', 99)
    await store.getState().refresh()
    expect(store.getState().file).toMatchObject({ content: { size: 99 } })
    answer = async () => ({ path: 'a.ts', size: 99, kind: 'tooLarge' })
    await store.getState().refresh()
    expect(store.getState().file).toMatchObject({ content: { kind: 'tooLarge' } })
  })
  it('replaces an error once the file can be read again', async () => {
    answer = async () => { throw new Error('gone') }
    await store.getState().refresh()
    expect(store.getState().file?.state).toBe('error')
    answer = async () => text('one')
    await store.getState().retryFile()
    expect(store.getState().file).toMatchObject({ state: 'ready', content: { text: 'one' } })
  })
  it('opening it anew always finishes loading', async () => {
    await store.getState().openFile('a.ts')
    expect(store.getState().file?.state).toBe('ready')
  })
})

describe('the coloured copy of the open file', () => {
  it('is kept while the file is open and let go when it closes, with the Browse tab not on the page', async () => {
    vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
    vi.stubGlobal('matchMedia', () => ({ matches: false, addEventListener: () => undefined }))
    const { useBrowse } = await import('../src/stores/browse')
    // Nothing renders it here, as when another tab or page is showing.
    const { shownFile } = await import('../src/components/FileBrowser')
    const code = 'const a = 1\n'
    useBrowse.setState({ scope, file: { path: 'a.ts', state: 'ready', content: { path: 'a.ts', size: code.length, kind: 'text', text: code } } })
    const first = shownFile(code, 'a.ts')
    expect(shownFile(code, 'a.ts')).toBe(first)
    // Another project was opened.
    useBrowse.getState().setScope({ computer: 'c1', project: 'P2' })
    const again = shownFile(code, 'a.ts')
    expect(again).not.toBe(first)
    expect(again).toEqual(first)
    vi.unstubAllGlobals()
  })
})
