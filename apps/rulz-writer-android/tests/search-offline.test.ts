import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { Mods, World } from './searchHarness'
import type { EntryHits, PreviewScene } from '../src/stores/search'

// F8 (docs/PLAN-ten-features.md): searching without the computer, the story bible as a group of its own, and opening an
// entry at the passage. Searching only reads: nothing is sent, and drafts and copies stay as they are.

const h = vi.hoisted(() => ({}) as World)
vi.mock('sonner', () => ({ toast: { error: () => undefined, success: () => undefined } }))
vi.mock('../src/lib/native', async () => (await import('./searchHarness')).nativeMock(h))
vi.mock('../src/stores/link', async () => (await import('./searchHarness')).linkStoreMock(h))
vi.mock('../src/lib/remote', async () => (await import('./searchHarness')).remoteMock(h))

const { boot, disconnect, diskText, E, emptyWorld, file, FOLDER, P, projectState, savedPaths, sent, settle } = await import('./searchHarness')

const MARA = '---\nname: Mara\nkind: character\naliases: [the pilot]\n---\nMara keeps a cat on the ferry.\n'
const PIER = '---\nname: Pier\nkind: place\n---\nNothing lives here.\n'

beforeEach(() => {
  Object.assign(h, emptyWorld())
  h.bible = ['mara', 'pier']
  h.files = new Map([
    [P('a.md'), file('The cat sat.\n')],
    [P('b.md'), file('No match here.\n')],
    [P('c.md'), file('A cat and a CAT.\n')],
    [P('d.md'), file('Cats, cat.\n')],
    [E('mara'), file(MARA)],
    [E('pier'), file(PIER)]
  ])
})

const draftKey = (path: string): string => `pc1\n${FOLDER}\n${path}`
const setDrafts = (list: Record<string, string>, over: Record<string, unknown> = {}): void => {
  h.prefs.drafts = JSON.stringify(Object.fromEntries(Object.entries(list).map(([path, text]) => [draftKey(path), { text, baseHash: 'old', savedAt: 1, projectId: 'p1', ...over }])))
}
async function copy(m: Mods, path: string, text = h.files.get(path)!.text, hash = h.files.get(path)!.hash): Promise<void> {
  await m.offlineDb.offlineDb().put(m.offlineDb.fileKey('pc1', FOLDER, path), { path, text, hash, readOnly: false })
}
const copiesNow = (m: Mods) => m.offlineDb.offlineDb().map('', (key, value) => [key, value])

async function search(m: Mods, query = 'cat') {
  m.search.useSearch.getState().setQuery(query)
  await m.search.useSearch.getState().search()
  return m.search.useSearch.getState().result!
}
const titles = (list: { sceneTitle: string; count?: number }[]): unknown[] => list.map((s) => [s.sceneTitle, s.count])

describe('search without the computer', () => {
  async function offline(): Promise<Mods> {
    const m = await boot(h)
    disconnect(h)
    return m
  }

  it('goes through drafts and copies, names what is not on the phone, and sends and changes nothing', async () => {
    setDrafts({ [P('c.md')]: 'A cat typed on the phone.\n' })
    const m = await offline()
    await copy(m, P('a.md'))
    await copy(m, P('b.md'))
    await copy(m, P('c.md'))
    const before = { drafts: h.prefs.drafts, copies: await copiesNow(m) }
    h.calls = []
    const r = await search(m)
    await settle()
    expect(r.copies).toBe(true)
    expect(titles(r.scenes)).toEqual([
      ['Dock', 1],
      ['Gull', 1]
    ])
    expect(r.notOnPhone.map((s) => s.sceneTitle)).toEqual(['Night'])
    expect(m.search.useSearch.getState().error).toBe('')
    expect(h.calls).toEqual([])
    expect({ drafts: h.prefs.drafts, copies: await copiesNow(m) }).toEqual(before)
  })

  it('asks nothing of the computer for a project open from the copy while connected', async () => {
    const m = await boot(h)
    m.project.useProject.setState({ fromCopy: true, copyRefused: 'It is damaged.' })
    await copy(m, P('a.md'))
    h.calls = []
    const r = await search(m)
    expect(r.copies).toBe(true)
    expect(titles(r.scenes)).toEqual([['Dock', 1]])
    expect(h.calls).toEqual([])
  })

  it('takes the open unsaved text over the draft and the copy', async () => {
    const m = await boot(h)
    await m.editor.useScene.getState().open(FOLDER, P('a.md'))
    await copy(m, P('a.md'))
    disconnect(h)
    m.editor.useScene.getState().edit('A cat, a cat, a cat.\n')
    setDrafts({})
    h.calls = []
    const r = await search(m)
    expect(r.scenes[0].count).toBe(3)
    expect(h.calls).toEqual([])
  })

  it('takes a draft over the copy, and leaves out another project’s draft', async () => {
    setDrafts({ [P('a.md')]: 'cat cat\n' })
    const all = JSON.parse(h.prefs.drafts)
    all[draftKey(P('b.md'))] = { text: 'cat cat cat\n', baseHash: 'old', savedAt: 1, projectId: 'other' }
    h.prefs.drafts = JSON.stringify(all)
    const m = await offline()
    await copy(m, P('a.md'))
    await copy(m, P('b.md'))
    const r = await search(m)
    expect(titles(r.scenes)).toEqual([['Dock', 2]])
  })

  it('does not name a planned scene that was never written', async () => {
    const m = await boot(h)
    m.project.useProject.setState({ state: projectState(h, { planned: ['s2'] }) })
    disconnect(h)
    await copy(m, P('a.md'))
    await copy(m, P('c.md'))
    const r = await search(m)
    expect(r.notOnPhone.map((s) => s.sceneTitle)).toEqual(['Night'])
  })

  it('searches the story bible from drafts and copies', async () => {
    setDrafts({ [E('pier')]: '---\nname: Pier\n---\nA cat waits at the pier.\n' })
    const m = await offline()
    await copy(m, E('mara'))
    await copy(m, E('pier'))
    const r = await search(m)
    expect(r.entries.map((e) => [e.name, e.count, e.unsent])).toEqual([
      ['Mara', 1, false],
      ['Pier', 1, true]
    ])
    expect(h.calls).toEqual([])
  })

  it('names a bible entry that is not on the phone', async () => {
    const m = await offline()
    await copy(m, E('mara'))
    const r = await search(m)
    expect(r.entriesNotOnPhone.map((e) => e.name)).toEqual(['Pier'])
  })
})

describe('search with the computer', () => {
  it('lists the story bible as its own group, apart from the scenes', async () => {
    const m = await boot(h)
    const r = await search(m)
    expect(r.copies).toBe(false)
    expect(r.scenes.map((s) => s.sceneTitle)).toEqual(['Dock', 'Gull', 'Night'])
    expect(r.total).toBe(5)
    expect(r.entries.map((e) => [e.entryId, e.name, e.count])).toEqual([['mara', 'Mara', 1]])
    expect(r.entryTotal).toBe(1)
    // The places are in the file text, front matter and all, as the editor shows it.
    const hit = r.entries[0].hits.at(0)
    expect(MARA.slice(hit.from, hit.to)).toBe('cat')
  })

  it('takes an unsent entry draft over the text on the computer', async () => {
    setDrafts({ [E('mara')]: 'Mara has a dog.\n', [E('pier')]: 'cat cat\n' })
    const m = await boot(h)
    const r = await search(m)
    expect(r.entries.map((e) => [e.name, e.count, e.unsent])).toEqual([['Pier', 2, true]])
    expect(sent(h, 'novel:readFile').map((c) => c.args[1])).not.toContain(E('mara'))
  })

  it('never takes a missing file for one without a match', async () => {
    const m = await boot(h)
    h.files.delete(P('c.md'))
    h.files.delete(E('pier'))
    const r = await search(m)
    expect(r.scenes.map((s) => s.sceneTitle)).toEqual(['Dock', 'Night'])
    expect(r.unread.map((u) => [u.ref.sceneTitle, u.reason])).toEqual([['Gull', m.search.MESSAGES.gone]])
    expect(r.unreadEntries.map((u) => [u.ref.name, u.reason])).toEqual([['Pier', m.search.MESSAGES.gone]])
    const s = m.search.useSearch.getState()
    s.setReplacement('dog')
    await s.buildPreview()
    expect(m.search.useSearch.getState().preview!.skipped.map((k) => [k.ref.sceneTitle, k.reason])).toEqual([['Gull', m.search.MESSAGES.missing]])
  })

  it('never lists a bible file in a preview, and a replace leaves the bible as it is', async () => {
    const m = await boot(h)
    await search(m)
    const s = m.search.useSearch.getState()
    s.setReplacement('dog')
    await s.buildPreview()
    const p = m.search.useSearch.getState().preview!
    expect([...p.scenes.map((x) => x.path), ...p.skipped.map((x) => x.ref.path)].filter((path) => !path.startsWith('manuscript/'))).toEqual([])
    await m.search.useSearch.getState().replace()
    expect(savedPaths(h).filter((path) => path.startsWith('bible/'))).toEqual([])
    expect(h.files.get(E('mara'))!.text).toBe(MARA)
    expect(diskText(h, 'a.md')).toBe('The dog sat.\n')
  })

  it('has a type for bible results that Replace can’t receive', async () => {
    const m = await boot(h)
    const entry: EntryHits = (await search(m)).entries[0]
    const attempt = (): void => {
      // @ts-expect-error a bible result is not a scene
      void m.search.useSearch.getState().goTo(entry, 0)
      // @ts-expect-error a bible result can't be a change of a preview
      const change: PreviewScene = entry
      void change
    }
    expect(attempt).toBeTypeOf('function')
    expect('path' in entry).toBe(false)
    expect('sceneId' in entry).toBe(false)
  })
})

describe('opening a bible result', () => {
  it('asks the Bible tab for the entry and selects the passage in its file text', async () => {
    const m = await boot(h)
    const entry = (await search(m)).entries[0]
    m.ui.useUi.getState().setTab('write')
    expect(await m.search.useSearch.getState().goToEntry(entry, entry.hits.at(0).from)).toBeNull()
    expect(m.ui.useUi.getState().tab).toBe('bible')
    const b = m.editor.useEntry.getState().buffer!
    const sel = m.editor.useEntry.getState().pendingSelection!
    expect(b.path).toBe(E('mara'))
    expect(b.text.slice(sel.from, sel.to)).toBe('cat')
    expect(sel.from).toBe(MARA.indexOf('cat'))
    expect(m.ui.useUi.getState().takeWantedEntry()).toBe('mara')
    expect(m.ui.useUi.getState().takeWantedEntry()).toBeNull()
  })

  it('works from the copy, with a draft gone on with', async () => {
    const text = 'Offline: a cat.\n'
    setDrafts({ [E('mara')]: text })
    const m = await boot(h)
    disconnect(h)
    await copy(m, E('mara'))
    const entry = (await search(m)).entries[0]
    expect(await m.search.useSearch.getState().goToEntry(entry, entry.hits.at(0).from)).toBeNull()
    const sel = m.editor.useEntry.getState().pendingSelection!
    expect(text.slice(sel.from, sel.to)).toBe('cat')
  })

  it('says so when the match is only in unsent text that is offered back', async () => {
    setDrafts({ [E('pier')]: 'A cat on the pier.\n' }, { needs: { why: 'changed', message: 'x' } })
    const m = await boot(h)
    const entry = (await search(m)).entries.find((e) => e.entryId === 'pier')!
    expect(await m.search.useSearch.getState().goToEntry(entry, entry.hits.at(0).from)).toContain('unsent text')
    expect(m.editor.useEntry.getState().offer).not.toBeNull()
  })

  it('stays where it is when the entry is gone from the story bible', async () => {
    const m = await boot(h)
    const entry = (await search(m)).entries[0]
    h.bible = ['pier']
    m.project.useProject.setState({ state: projectState(h) })
    expect(await m.search.useSearch.getState().goToEntry(entry, 0)).not.toBeNull()
    expect(m.ui.useUi.getState().tab).toBe('write')
  })
})

describe('what the search screen says', () => {
  const part = (sceneTotal: number, scenes: number, entryTotal: number, entries: number, incomplete = false) => ({ total: sceneTotal, scenes: { length: scenes }, entryTotal, entries: { length: entries }, query: 'cat', incomplete })

  it('counts scenes and the story bible apart', async () => {
    const { resultLine } = await import('../src/lib/search')
    expect(resultLine(part(3, 2, 0, 0))).toBe('3 matches in 2 scenes for “cat”.')
    expect(resultLine(part(1, 1, 2, 1))).toBe('1 match in 1 scene, and 2 in 1 story bible entry, for “cat”.')
    expect(resultLine(part(0, 0, 4, 2))).toBe('4 matches in 2 story bible entries for “cat”.')
    expect(resultLine(part(0, 0, 0, 0))).toBe('Nothing found for “cat”.')
  })

  it('does not claim there is nothing when some text could not be searched', async () => {
    const { resultLine } = await import('../src/lib/search')
    expect(resultLine(part(0, 0, 0, 0, true))).toBe('Nothing found for “cat” in what could be searched. See below.')
  })
})
