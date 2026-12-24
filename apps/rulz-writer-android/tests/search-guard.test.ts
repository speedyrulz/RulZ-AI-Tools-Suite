import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { Mods, World } from './searchHarness'

// F8's guard (docs/PLAN-ten-features.md): Replace, its preview and Undo send nothing for a project that is open from the
// phone's copy, one the computer refused, one that is not opened again yet after a reconnect, and one with another
// project id, also when that state begins midway through a run.

const h = vi.hoisted(() => ({}) as World)
vi.mock('sonner', () => ({ toast: { error: () => undefined, success: () => undefined } }))
vi.mock('../src/lib/native', async () => (await import('./searchHarness')).nativeMock(h))
vi.mock('../src/stores/link', async () => (await import('./searchHarness')).linkStoreMock(h))
vi.mock('../src/lib/remote', async () => (await import('./searchHarness')).remoteMock(h))

const { boot, disconnect, diskText, emit, emptyWorld, file, FOLDER, P, projectState, reconnect, savedPaths, SCENES, sent, settle } = await import('./searchHarness')

const START = { 'a.md': 'The cat sat.\n', 'b.md': 'No match here.\n', 'c.md': 'A cat and a CAT.\n', 'd.md': 'Cats, cat.\n' }
const DONE = { 'a.md': 'The dog sat.\n', 'b.md': 'No match here.\n', 'c.md': 'A dog and a dog.\n', 'd.md': 'dogs, dog.\n' }

beforeEach(() => {
  Object.assign(h, emptyWorld())
  h.files = new Map(Object.entries(START).map(([name, text]) => [P(name), file(text)]))
})

async function previewed(m: Mods): Promise<void> {
  const s = m.search.useSearch.getState()
  s.setQuery('cat')
  s.setReplacement('dog')
  await s.buildPreview()
}
async function replaced(m: Mods): Promise<void> {
  await previewed(m)
  await m.search.useSearch.getState().replace()
  await settle()
  for (const [name, text] of Object.entries(DONE)) expect(diskText(h, name)).toBe(text)
}
async function openScene(m: Mods, sceneId: string): Promise<void> {
  m.ui.useUi.getState().setScene(sceneId)
  await m.editor.useScene.getState().open(FOLDER, P(SCENES.find((s) => s.id === sceneId)!.file))
}

/** Each way the project can stop being usable, as it happens in the app. */
const STATES: { name: string; begin: (m: Mods) => void }[] = [
  { name: 'open from the phone’s copy', begin: (m) => m.project.useProject.setState({ fromCopy: true }) },
  { name: 'refused by the computer', begin: (m) => m.project.useProject.setState({ fromCopy: true, copyRefused: 'It is damaged.' }) },
  { name: 'another project in its folder (the store refuses it)', begin: (m) => m.project.useProject.getState().setState(projectState(h, { projectId: 'p2' })) },
  { name: 'another project id', begin: (m) => m.project.useProject.setState({ state: projectState(h, { projectId: 'p2' }) }) },
  { name: 'reconnected, not opened again yet', begin: () => reconnect(h) },
  {
    name: 'being opened again after a reconnect',
    begin: (m) => {
      h.before['novel:openProject'] = () => new Promise(() => undefined)
      reconnect(h)
      void m.project.useProject.getState().reopen(true)
    }
  }
]
/** Those that can be there before a preview is made (another project id is then just another project). */
const BEFORE = STATES.filter((s) => s.name !== 'another project id')

const traffic = (): number => sent(h, 'novel:readFile').length + sent(h, 'novel:saveFile').length

describe.each(BEFORE)('a project $name', ({ begin }) => {
  it('gets no preview, and nothing is asked', async () => {
    const m = await boot(h)
    begin(m)
    await settle()
    await previewed(m)
    expect(m.search.useSearch.getState().preview).toBeNull()
    expect(m.search.useSearch.getState().error).not.toBe('')
    expect(traffic()).toBe(0)
    expect(m.search.useSearch.getState().usable).toBe(false)
  })
})

describe.each(STATES)('a project $name', ({ begin }) => {
  it('is not replaced in, with a preview made before', async () => {
    const m = await boot(h)
    await openScene(m, 's1')
    await previewed(m)
    begin(m)
    await settle()
    h.calls = []
    await m.search.useSearch.getState().replace()
    expect(traffic()).toBe(0)
    for (const [name, text] of Object.entries(START)) expect(diskText(h, name)).toBe(text)
    expect(m.editor.useScene.getState().buffer?.text ?? START['a.md']).toBe(START['a.md'])
  })

  it('has nothing undone, and the undo record stays', async () => {
    const m = await boot(h)
    await openScene(m, 's1')
    await replaced(m)
    const record = h.prefs.searchReplace
    begin(m)
    await settle()
    h.calls = []
    await m.search.useSearch.getState().undo()
    expect(traffic()).toBe(0)
    for (const [name, text] of Object.entries(DONE)) expect(diskText(h, name)).toBe(text)
    expect(h.prefs.searchReplace).toBe(record)
  })

  it('gives no preview when it begins while the files are read', async () => {
    const m = await boot(h)
    let begun = false
    h.after['novel:readFile'] = () => {
      if (!begun) {
        begun = true
        begin(m)
      }
    }
    await previewed(m)
    expect(begun).toBe(true)
    expect(m.search.useSearch.getState().preview).toBeNull()
    expect(sent(h, 'novel:saveFile')).toHaveLength(0)
  })

  it('writes no replacement when it begins while unsaved typing is saved first', async () => {
    const m = await boot(h)
    await openScene(m, 's1')
    m.editor.useScene.getState().edit('The cat sat down.\n')
    await previewed(m)
    h.after['novel:saveFile'] = () => begin(m)
    h.calls = []
    await m.search.useSearch.getState().replace()
    // The one save is the owner's own typing, sent before the state began.
    expect(sent(h, 'novel:saveFile').map((c) => (c.args[0] as { text: string }).text)).toEqual(['The cat sat down.\n'])
    expect(sent(h, 'novel:readFile')).toHaveLength(0)
    expect(diskText(h, 'c.md')).toBe(START['c.md'])
  })

  it('stops a replace between two files', async () => {
    const m = await boot(h)
    await previewed(m)
    h.after['novel:saveFile'] = (args) => {
      if ((args[0] as { path: string }).path === P('a.md')) begin(m)
    }
    h.calls = []
    await m.search.useSearch.getState().replace()
    expect(savedPaths(h)).toEqual([P('a.md')])
    expect(diskText(h, 'c.md')).toBe(START['c.md'])
    expect(diskText(h, 'd.md')).toBe(START['d.md'])
    expect(m.search.useSearch.getState().run).toBeNull()
  })

  it('stops a replace between a read and its save', async () => {
    const m = await boot(h)
    await previewed(m)
    h.after['novel:readFile'] = (args) => {
      if (args[1] === P('c.md')) begin(m)
    }
    h.calls = []
    await m.search.useSearch.getState().replace()
    expect(savedPaths(h)).toEqual([P('a.md')])
    expect(diskText(h, 'c.md')).toBe(START['c.md'])
    expect(diskText(h, 'd.md')).toBe(START['d.md'])
  })

  it('stops a replace of the open scene between its read and its save', async () => {
    const m = await boot(h)
    await openScene(m, 's1')
    await previewed(m)
    h.after['novel:readFile'] = (args) => {
      if (args[1] === P('a.md')) begin(m)
    }
    h.calls = []
    await m.search.useSearch.getState().replace()
    expect(savedPaths(h)).toEqual([])
    expect(m.editor.useScene.getState().buffer?.text ?? START['a.md']).toBe(START['a.md'])
  })

  it('stops an undo between two files', async () => {
    const m = await boot(h)
    await replaced(m)
    h.after['novel:saveFile'] = (args) => {
      if ((args[0] as { path: string }).path === P('a.md')) begin(m)
    }
    h.calls = []
    await m.search.useSearch.getState().undo()
    expect(savedPaths(h)).toEqual([P('a.md')])
    expect(diskText(h, 'c.md')).toBe(DONE['c.md'])
    expect(diskText(h, 'd.md')).toBe(DONE['d.md'])
  })

  it('stops an undo between reading what to put back and saving it', async () => {
    const m = await boot(h)
    await replaced(m)
    // The second scene's earlier text is read from the phone, right before its save.
    let reads = 0
    h.onLoad = (key) => {
      if (key.startsWith('searchReplace.') && ++reads === 2) begin(m)
    }
    h.calls = []
    await m.search.useSearch.getState().undo()
    expect(savedPaths(h)).toEqual([P('a.md')])
    expect(diskText(h, 'c.md')).toBe(DONE['c.md'])
  })

  it('stops an undo of the open scene between its read and its save', async () => {
    const m = await boot(h)
    await openScene(m, 's1')
    await replaced(m)
    h.after['novel:readFile'] = (args) => {
      if (args[1] === P('a.md')) begin(m)
    }
    h.calls = []
    await m.search.useSearch.getState().undo()
    expect(savedPaths(h)).toEqual([])
    expect(diskText(h, 'a.md')).toBe(DONE['a.md'])
  })
})

describe('after a reconnect', () => {
  it('works again once the project has been opened again', async () => {
    const m = await boot(h)
    reconnect(h)
    expect(m.search.useSearch.getState().usable).toBe(false)
    await m.project.useProject.getState().reopen(true)
    await settle()
    expect(m.search.useSearch.getState().usable).toBe(true)
    await replaced(m)
    await m.search.useSearch.getState().undo()
    expect(diskText(h, 'a.md')).toBe(START['a.md'])
  })

  it('a change the computer announces is not taken for the project being open again', async () => {
    const m = await boot(h)
    reconnect(h)
    emit(h, { kind: 'state', folder: FOLDER, state: projectState(h) })
    expect(m.search.useSearch.getState().usable).toBe(false)
    await previewed(m)
    expect(traffic()).toBe(0)
  })

  it('stays off when the computer can’t open it again', async () => {
    const m = await boot(h)
    h.before['novel:openProject'] = () => {
      throw Object.assign(new Error('The folder is gone.'), { refused: true })
    }
    reconnect(h)
    await m.project.useProject.getState().reopen(true)
    await previewed(m)
    expect(sent(h, 'novel:readFile')).toHaveLength(0)
  })

  it('says nothing is usable while the computer can’t be reached', async () => {
    const m = await boot(h)
    expect(m.search.useSearch.getState().usable).toBe(true)
    disconnect(h)
    expect(m.search.useSearch.getState().usable).toBe(false)
  })
})

describe('a replace of another project in the same folder', () => {
  it('is not offered for Undo, and is offered again with its own project', async () => {
    let m = await boot(h)
    await replaced(m)
    const prefs = h.prefs
    m = await boot(h)
    h.prefs = prefs
    m.project.useProject.setState({ state: null })
    h.projectId = 'p2'
    m.project.useProject.setState({ state: projectState(h) })
    await settle()
    await m.search.useSearch.getState().loadRecord()
    expect(m.search.useSearch.getState().record).toBeNull()
    // (The preview warns that a replace here ends that Undo.)
    expect(m.search.useSearch.getState().otherRecord).toBe(true)
    h.calls = []
    await m.search.useSearch.getState().undo()
    expect(traffic()).toBe(0)
    m.project.useProject.setState({ state: null })
    h.projectId = 'p1'
    m.project.useProject.setState({ state: projectState(h) })
    await settle()
    await m.search.useSearch.getState().loadRecord()
    expect(m.search.useSearch.getState().otherRecord).toBe(false)
    await m.search.useSearch.getState().undo()
    expect(diskText(h, 'a.md')).toBe(START['a.md'])
  })
})
