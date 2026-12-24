import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelProjectState, NovelTextFile, SceneStatus } from '../src/shared/novel'

// Collecting a manuscript for export (docs/PLAN-ten-features.md, F2): which text each scene gets, what is said about it,
// and that nothing on the phone or the computer is changed on the way.

const h = vi.hoisted(() => ({
  connected: true,
  state: { kind: 'connected' } as { kind: string },
  linked: 'pc1' as string | null,
  computer: 'pc1',
  prefs: new Map<string, string>(),
  readFails: false,
  written: [] as string[],
  calls: [] as { channel: string; args: unknown[] }[],
  read: (async () => undefined) as (path: string) => Promise<unknown>,
  shared: [] as { title: string; name: string; mime: string; text: string }[]
}))

vi.mock('sonner', () => ({ toast: { error: () => undefined, success: () => undefined } }))
vi.mock('../src/stores/app', async () => {
  const { create } = await import('zustand')
  return { useApp: create(() => ({ offline: false, hasCopy: false, connectedOnce: false })) }
})
vi.mock('../src/lib/native', () => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown, onTrouble?: (why: string) => void) => {
    if (h.readFails) {
      onTrouble?.('failed')
      return fallback
    }
    const raw = h.prefs.get(key)
    return raw === undefined ? fallback : JSON.parse(raw)
  },
  savePref: async (key: string) => {
    h.written.push(key)
    return true
  }
}))
vi.mock('../src/stores/link', async () => {
  const { create } = await import('zustand')
  return {
    useLink: create(() => ({ computers: [], currentId: 'pc1' })),
    currentComputer: () => ({ id: h.computer }),
    linkedComputerId: () => h.linked
  }
})
vi.mock('../src/lib/remote', async (original) => {
  const real = await original<typeof import('../src/lib/remote')>()
  return {
    ...real,
    link: {
      get connected() {
        return h.connected
      },
      get state() {
        return h.state
      },
      get computerId() {
        return h.linked
      },
      invoke: async (channel: string, ...args: unknown[]) => {
        if (!h.connected) throw new real.NotSentError('Not connected.')
        h.calls.push({ channel, args })
        if (channel !== 'novel:readFile') throw new Error(`not expected: ${channel}`)
        return h.read(args[1] as string)
      },
      on: () => () => undefined,
      onState: () => () => undefined
    }
  }
})
vi.mock('../src/lib/share', () => ({
  shareFile: async (doc: { title: string; name: string; mime: string; text: string }) => {
    h.shared.push(doc)
    return 'shared'
  }
}))

const { useManuscriptExport } = await import('../src/stores/manuscriptExport')
const { useProject } = await import('../src/stores/project')
const { useScene, resetDraftCache } = await import('../src/stores/editor')
const { draftKey, loadBuffer } = await import('../src/lib/autosave')
const { memoryDb, setOfflineDb, offlineDb, fileKey } = await import('../src/lib/offlineDb')

const FOLDER = 'C:\\Novels\\Ferry'
const path = (id: string): string => `manuscript/${id}.md`
const file = (id: string, text: string, over: Partial<NovelTextFile> = {}): NovelTextFile => ({ path: path(id), text, hash: text === '' ? '' : `h-${text}`, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null, ...over })
const scene = (id: string, status: SceneStatus = 'draft') => ({ id, title: `Scene ${id}`, file: `${id}.md`, status, beats: '' })
const project = (over: { words?: Record<string, number>; orphans?: string[]; scenes?: ReturnType<typeof scene>[][]; id?: string } = {}): NovelProjectState =>
  ({
    folder: FOLDER,
    project: { id: over.id ?? 'p1', title: 'Ferry' },
    outline: { format: 1, chapters: (over.scenes ?? [[scene('a'), scene('b')], [scene('c')]]).map((scenes, i) => ({ id: `c${i + 1}`, title: i ? 'Far bank' : 'Night', act: '', summary: '', scenes })) },
    words: over.words ?? { [path('a')]: 2, [path('b')]: 2, [path('c')]: 2 },
    orphans: over.orphans ?? [],
    bible: []
  }) as unknown as NovelProjectState

let disk: Record<string, NovelTextFile>
const draft = (id: string, text: string, over: Record<string, unknown> = {}): [string, unknown] => [draftKey(FOLDER, path(id), 'pc1'), { text, baseHash: 'x', savedAt: 1, ...over }]
const setDrafts = (...list: [string, unknown][]): void => void h.prefs.set('drafts', JSON.stringify(Object.fromEntries(list)))
const copy = (id: string, text: string, readOnly = false): Promise<boolean> => offlineDb().put(fileKey('pc1', FOLDER, path(id)), { path: path(id), text, hash: text === '' ? '' : `h-${text}`, readOnly })

const run = async (scope: string | null = null) => {
  await useManuscriptExport.getState().collect(scope)
  return useManuscriptExport.getState()
}
const found = async (scope: string | null = null) => (await run(scope)).found!
const share = async (format: 'markdown' | 'text' = 'markdown'): Promise<string> => {
  await useManuscriptExport.getState().share(format)
  return h.shared.at(-1)!.text
}

beforeEach(() => {
  h.connected = true
  h.state = { kind: 'connected' }
  h.linked = 'pc1'
  h.computer = 'pc1'
  h.prefs.clear()
  h.readFails = false
  h.written = []
  h.calls = []
  h.shared = []
  disk = { [path('a')]: file('a', 'A disk'), [path('b')]: file('b', 'B disk'), [path('c')]: file('c', 'C disk') }
  h.read = async (p) => disk[p] ?? file(p.slice(11, -3), '')
  setOfflineDb(memoryDb())
  resetDraftCache()
  useScene.setState({ buffer: null, computerId: 'pc1', offer: null })
  useProject.setState({ state: project(), fromCopy: false, copyRefused: '' })
  useManuscriptExport.getState().reset()
})

describe('which text a scene gets', () => {
  it('unsaved text in the editor wins over the draft, the computer and the copy', async () => {
    setDrafts(draft('a', 'A draft'))
    useScene.setState({ buffer: { ...loadBuffer(FOLDER, disk[path('a')]), text: 'A typed' } })
    const f = await found()
    expect(f.unsent).toEqual(['Chapter 1: Scene a'])
    expect(await share()).toContain('A typed')
  })

  it('then the unsent draft, over a clean open scene and the computer', async () => {
    setDrafts(draft('a', 'A draft'))
    useScene.setState({ buffer: loadBuffer(FOLDER, disk[path('a')]) })
    expect((await found()).unsent).toEqual(['Chapter 1: Scene a'])
    expect(await share()).toContain('A draft')
  })

  it('then the open scene, then the computer', async () => {
    useScene.setState({ buffer: loadBuffer(FOLDER, disk[path('a')]) })
    const f = await found()
    expect(f.unsent).toEqual([])
    expect(f.copy).toEqual([])
    const text = await share()
    expect(text).toContain('A disk')
    expect(text).toContain('B disk')
  })

  it('takes the computer’s newer text over an open scene without unsent text', async () => {
    useScene.setState({ buffer: loadBuffer(FOLDER, file('a', 'A open')) })
    expect((await found()).copy).toEqual([])
    expect(await share()).toContain('A disk')
  })

  it('says so when the open scene could not be compared with the computer', async () => {
    useScene.setState({ buffer: loadBuffer(FOLDER, file('a', 'A open')) })
    h.read = async (p) => {
      if (p === path('a')) throw new Error('timeout')
      return disk[p]
    }
    expect((await found()).copy).toEqual(['Chapter 1: Scene a'])
    expect(await share()).toContain('A open')
  })

  it('takes the phone’s copy when the computer can’t be asked, and says so', async () => {
    h.connected = false
    await copy('a', 'A copy')
    await copy('b', 'B copy')
    await copy('c', 'C copy')
    useScene.setState({ buffer: loadBuffer(FOLDER, file('a', 'A open')) })
    const f = await found()
    expect(f.copy).toEqual(['Chapter 1: Scene a', 'Chapter 1: Scene b', 'Chapter 2: Scene c'])
    expect(await share()).toContain('B copy')
    expect(h.calls).toEqual([])
  })

  it('asks nothing for a project opened from the copy, though connected', async () => {
    useProject.setState({ fromCopy: true })
    await copy('b', 'B copy')
    const f = await found()
    expect(f.copy).toEqual(['Chapter 1: Scene b'])
    expect(h.calls).toEqual([])
  })

  it('falls back to the copy when one read fails, and stops asking after a new connection', async () => {
    await copy('b', 'B copy')
    await copy('c', 'C copy')
    h.read = async (p) => {
      if (p === path('a')) h.state = { kind: 'connected' }
      return disk[p]
    }
    const f = await found()
    expect(f.copy).toContain('Chapter 2: Scene c')
    expect(f.copy).toContain('Chapter 1: Scene b')
    expect(f.missing).toEqual(['Chapter 1: Scene a'])
  })
})

describe('missing scenes', () => {
  it('names a written scene the computer answers with an empty hash, and shares only after it was left out', async () => {
    delete disk[path('b')]
    const s = await run()
    expect(s.found!.missing).toEqual(['Chapter 1: Scene b'])
    await useManuscriptExport.getState().share('markdown')
    expect(h.shared).toEqual([])
    await useManuscriptExport.getState().share('markdown', true)
    expect(h.shared[0].text).toBe('# Ferry\n\n## Chapter 1: Night\n\nA disk\n\n## Chapter 2: Far bank\n\nC disk\n')
  })

  it('uses the phone’s text of a file that is gone on the computer, and names it', async () => {
    delete disk[path('b')]
    await copy('b', 'B copy')
    const f = await found()
    expect(f.gone).toEqual(['Chapter 1: Scene b'])
    expect(f.copy).toEqual([])
    expect(f.missing).toEqual([])
    expect(await share()).toContain('B copy')
  })

  it('leaves out a planned scene that was never written, and lists it', async () => {
    delete disk[path('b')]
    useProject.setState({ state: project({ scenes: [[scene('a'), scene('b', 'beats')], [scene('c')]], words: { [path('a')]: 2, [path('c')]: 2 } }) })
    await copy('b', '')
    const f = await found()
    expect(f.missing).toEqual([])
    expect(f.unwritten).toEqual(['Chapter 1: Scene b'])
    expect(await share()).not.toContain('Scene b')
  })

  it('names a planned scene whose text is only unsaved in the desktop app', async () => {
    delete disk[path('b')]
    useProject.setState({ state: project({ scenes: [[scene('a'), scene('b', 'idea')]], words: {} }) })
    h.read = async (p) => disk[p] ?? file('b', '', { journal: { text: 'typed', baseHash: '', savedAt: '' } })
    const f = await found()
    expect(f.missing).toEqual(['Chapter 1: Scene b'])
    expect(f.journal).toEqual(['Chapter 1: Scene b'])
  })
})

describe('what the summary says', () => {
  it('changed on both sides: a draft the computer refused as changed, or an open conflict', async () => {
    setDrafts(draft('b', 'B mine', { needs: { why: 'changed', message: '' } }))
    useScene.setState({ buffer: { ...loadBuffer(FOLDER, disk[path('a')]), text: 'A mine', conflict: { diskHash: 'z', diskText: 'A theirs' } } })
    const f = await found()
    expect(f.both).toEqual(['Chapter 1: Scene a', 'Chapter 1: Scene b'])
    const text = await share()
    expect(text).toContain('A mine')
    expect(text).toContain('B mine')
  })

  it('compares unsent text with the computer: changed there too, or unsaved in the desktop app', async () => {
    disk[path('a')] = file('a', 'A disk', { journal: { text: 'newer', baseHash: '', savedAt: '' } })
    setDrafts(draft('a', 'A mine', { baseHash: 'h-A disk' }), draft('b', 'B mine', { baseHash: 'h-older' }))
    useScene.setState({ buffer: { ...loadBuffer(FOLDER, file('c', 'C older')), text: 'C mine' } })
    const f = await found()
    expect(f.unsent).toHaveLength(3)
    expect(f.both).toEqual(['Chapter 1: Scene b', 'Chapter 2: Scene c'])
    expect(f.journal).toEqual(['Chapter 1: Scene a'])
  })

  it('does not call it changed when the computer holds the owner’s own unconfirmed save, or the same text', async () => {
    setDrafts(draft('a', 'A mine', { baseHash: 'h-older', unanswered: ['A disk'] }), draft('b', 'B disk', { baseHash: 'h-older' }))
    expect((await found()).both).toEqual([])
  })

  it('unsaved in the desktop app, read-only, and files outside the outline', async () => {
    disk[path('a')] = file('a', 'A disk', { journal: { text: 'newer', baseHash: '', savedAt: '' } })
    disk[path('b')] = file('b', 'B disk', { readOnly: true })
    useProject.setState({ state: project({ orphans: ['manuscript/old.md'] }) })
    const f = await found()
    expect(f.journal).toEqual(['Chapter 1: Scene a'])
    expect(f.readOnly).toEqual(['Chapter 1: Scene b'])
    expect(f.orphans).toEqual(['manuscript/old.md'])
    expect((await found('c2')).orphans).toEqual([])
  })

  it('leaves out another project’s drafts and counts them', async () => {
    setDrafts(draft('a', 'A foreign', { projectId: 'other' }))
    const f = await found()
    expect(f.leftOut).toBe(1)
    expect(f.unsent).toEqual([])
    expect(await share()).toContain('A disk')
  })

  it('refuses when the unsent text can’t be read', async () => {
    h.readFails = true
    const s = await run()
    expect(s.found).toBeNull()
    expect(s.error).toMatch(/unsent text/i)
    await useManuscriptExport.getState().share('markdown')
    expect(h.shared).toEqual([])
  })
})

describe('project or computer changing', () => {
  for (const [name, change] of [
    ['another computer', () => void (h.computer = 'pc2')],
    ['another project', () => void useProject.setState({ state: project({ id: 'p2' }) })],
    ['a folder that holds another project', () => void useProject.setState({ fromCopy: true, copyRefused: 'There is another project in its folder now.' })]
  ] as const) {
    it(`stops at ${name} while collecting`, async () => {
      h.read = async (p) => {
        change()
        return disk[p]
      }
      const s = await run()
      expect(s.found).toBeNull()
      expect(s.error).toMatch(/changed/)
    })

    it(`shares nothing after ${name}`, async () => {
      await run()
      change()
      await useManuscriptExport.getState().share('markdown')
      expect(h.shared).toEqual([])
    })
  }
})

describe('order, names and safety', () => {
  it('one chapter or the whole story, in outline order, with the file named after it', async () => {
    await run()
    expect(await share('text')).toBe('Ferry\n\nChapter 1: Night\n\nA disk\n\n* * *\n\nB disk\n\nChapter 2: Far bank\n\nC disk\n')
    expect(h.shared[0]).toMatchObject({ title: 'Ferry', name: 'Ferry.txt', mime: 'text/plain' })
    await run('c2')
    expect(await share()).toBe('# Ferry\n\n## Chapter 2: Far bank\n\nC disk\n')
    expect(h.shared[1]).toMatchObject({ name: 'Ferry - Chapter 2 Far bank.md', mime: 'text/markdown' })
  })

  it('saves nothing, sends nothing but reads, and leaves the drafts as they are', async () => {
    setDrafts(draft('a', 'A draft'))
    const before = h.prefs.get('drafts')
    await copy('b', 'B old')
    await run()
    await share()
    expect(h.calls.every((c) => c.channel === 'novel:readFile')).toBe(true)
    expect(h.written).toEqual([])
    expect(h.prefs.get('drafts')).toBe(before)
    expect(await offlineDb().get(fileKey('pc1', FOLDER, path('b')))).toMatchObject({ text: 'B old' })
  })
})
