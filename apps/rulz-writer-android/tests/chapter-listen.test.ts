import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelProjectState, NovelTextFile, SceneStatus } from '../src/shared/novel'

// Listening to a chapter (docs/PLAN-ten-features.md, F7): the order, which text each scene gets, what is skipped and
// named, and that nothing on the phone or the computer is changed.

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
  toasts: [] as { kind: string; text: string }[]
}))

vi.mock('sonner', () => {
  const say = (kind: string) => (text: string) => void h.toasts.push({ kind, text })
  return { toast: { error: say('error'), success: say('success'), info: say('info'), warning: say('warning'), dismiss: () => undefined } }
})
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

const { listenToChapter, useChapterListen } = await import('../src/stores/chapterListen')
const { setSpeechEngineForTests, stopReading, useSpeech, NO_VOICE_MESSAGE } = await import('../src/lib/speech')
const { useProject } = await import('../src/stores/project')
const { useScene, resetDraftCache } = await import('../src/stores/editor')
const { useUi } = await import('../src/stores/ui')
const { draftKey, loadBuffer } = await import('../src/lib/autosave')
const { memoryDb, setOfflineDb, offlineDb, fileKey } = await import('../src/lib/offlineDb')
const { chapterSections, unreadableNames, chapterOfKey, chapterKey } = await import('../src/lib/chapterListen')

const FOLDER = 'C:\\Novels\\Ferry'
const path = (id: string): string => `manuscript/${id}.md`
const file = (id: string, text: string, over: Partial<NovelTextFile> = {}): NovelTextFile => ({ path: path(id), text, hash: text === '' ? '' : `h-${text}`, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null, ...over })
const scene = (id: string, status: SceneStatus = 'draft') => ({ id, title: `Scene ${id}`, file: `${id}.md`, status, beats: '' })
const project = (scenes = [scene('a'), scene('b'), scene('c')], words: Record<string, number> = { [path('a')]: 2, [path('b')]: 2, [path('c')]: 2 }, id = 'p1'): NovelProjectState =>
  ({ folder: FOLDER, project: { id, title: 'Ferry' }, outline: { format: 1, chapters: [{ id: 'c1', title: 'Night', act: '', summary: '', scenes }] }, words, orphans: [], bible: [] }) as unknown as NovelProjectState

let disk: Record<string, NovelTextFile>
let cannot: boolean
/** What the voice was given, one list per queue; `done` ends the queue in hand. */
let spoken: string[][]
let done: () => void
const draft = (id: string, text: string, over: Record<string, unknown> = {}): [string, unknown] => [draftKey(FOLDER, path(id), 'pc1'), { text, baseHash: 'x', savedAt: 1, ...over }]
const setDrafts = (...list: [string, unknown][]): void => void h.prefs.set('drafts', JSON.stringify(Object.fromEntries(list)))
const copy = (id: string, text: string): Promise<boolean> => offlineDb().put(fileKey('pc1', FOLDER, path(id)), { path: path(id), text, hash: `h-${text}`, readOnly: false })
const settle = async (): Promise<void> => {
  for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 0))
}
const listen = async (): Promise<void> => {
  await listenToChapter('c1')
  await settle()
}
const finishSection = async (): Promise<void> => {
  done()
  await settle()
}
/** Everything the voice is given from here to the end of the reading. */
const heard = async (): Promise<string[]> => {
  for (let i = 0; i < 10 && useSpeech.getState().reading; i++) await finishSection()
  return spoken.flat()
}

beforeEach(() => {
  stopReading()
  h.connected = true
  h.state = { kind: 'connected' }
  h.linked = 'pc1'
  h.computer = 'pc1'
  h.prefs.clear()
  h.readFails = false
  h.written = []
  h.calls = []
  h.toasts = []
  disk = { [path('a')]: file('a', 'A disk'), [path('b')]: file('b', 'B disk'), [path('c')]: file('c', 'C disk') }
  h.read = async (p) => disk[p] ?? file(p.slice(11, -3), '')
  setOfflineDb(memoryDb())
  resetDraftCache()
  useScene.setState({ buffer: null, computerId: 'pc1', offer: null })
  useUi.setState({ sceneId: null })
  useProject.setState({ state: project(), fromCopy: false, copyRefused: '' })
  useChapterListen.setState({ chapterId: null, skipped: [] })
  cannot = false
  spoken = []
  setSpeechEngineForTests({
    available: async () => ({ ok: !cannot, maxLength: 4000 }),
    speak: async (chunks, _rate, cb) => {
      spoken.push(chunks)
      done = cb.onDone
      return true
    },
    stop: () => undefined
  })
})

describe('the chapter’s reading', () => {
  it('says each scene’s title and then its text, in the outline’s order, one section ahead', async () => {
    await listen()
    expect(spoken).toEqual([['Scene a', 'A disk']])
    expect(useSpeech.getState().key).toBe('chapter:c1')
    expect(useSpeech.getState().section).toMatchObject({ id: 'a', label: 'Scene a', kind: 'chapter' })
    expect(h.calls.map((c) => c.args[1])).toEqual([path('a'), path('b')])
    expect(await heard()).toEqual(['Scene a', 'A disk', 'Scene b', 'B disk', 'Scene c', 'C disk'])
  })

  it('takes unsaved typing, then a waiting draft (also one changed on both sides), then the computer', async () => {
    setDrafts(draft('a', 'A draft'), draft('b', 'B draft', { needs: { why: 'changed' } }))
    useScene.setState({ buffer: { ...loadBuffer(FOLDER, disk[path('a')]), text: 'A typed' } })
    await listen()
    expect(await heard()).toEqual(['Scene a', 'A typed', 'Scene b', 'B draft', 'Scene c', 'C disk'])
  })

  it('works offline from the phone’s copies, and names a scene without one', async () => {
    h.connected = false
    await copy('a', 'A copy')
    await copy('c', 'C copy')
    await listen()
    expect(await heard()).toEqual(['Scene a', 'A copy', 'Scene c', 'C copy'])
    expect(useChapterListen.getState().skipped).toEqual(['Scene b'])
    expect(h.toasts).toEqual([{ kind: 'warning', text: 'Skipped, the text can’t be read: Scene b.' }])
    expect(h.calls).toEqual([])
  })

  it('goes on from the copies when the connection drops between two scenes, and asks again when it is back', async () => {
    await copy('c', 'C copy')
    await listen()
    h.connected = false
    await finishSection()
    // (b was read ahead, c was not.)
    expect(await heard()).toEqual(['Scene a', 'A disk', 'Scene b', 'B disk', 'Scene c', 'C copy'])
    h.connected = true
    h.state = { kind: 'connected' }
    spoken = []
    await listen()
    expect(await heard()).toContain('C disk')
  })

  it('reads what was written in a scene ahead after it was loaded early', async () => {
    await listen()
    // Scene b is loaded by now, while a is read.
    useScene.setState({ buffer: loadBuffer(FOLDER, file('b', 'B disk')) })
    disk[path('b')] = file('b', 'B new')
    useScene.setState({ buffer: loadBuffer(FOLDER, file('b', 'B new')) })
    const all = (await heard()).join(' ')
    expect(all).toContain('B new')
    expect(all).not.toContain('B disk')
  })
  it('never reads a missing file as an empty scene', async () => {
    delete disk[path('b')]
    await listen()
    expect(await heard()).toEqual(['Scene a', 'A disk', 'Scene c', 'C disk'])
    expect(useChapterListen.getState().skipped).toEqual(['Scene b'])
  })

  it('leaves a planned scene out without calling it a failure', async () => {
    delete disk[path('b')]
    useProject.setState({ state: project([scene('a'), scene('b', 'beats'), scene('c')], {}) })
    await listen()
    expect(await heard()).toEqual(['Scene a', 'A disk', 'Scene c', 'C disk'])
    expect(useChapterListen.getState().skipped).toEqual([])
    expect(h.toasts).toEqual([])
  })

  it('says there is nothing to read in an empty chapter or one only planned', async () => {
    for (const scenes of [[], [scene('z', 'idea')]]) {
      useProject.setState({ state: project(scenes, {}) })
      h.toasts = []
      await listen()
      expect(spoken).toEqual([])
      expect(h.toasts).toEqual([{ kind: 'info', text: 'There is no text to read in this chapter yet.' }])
    }
  })

  it('names all of them once when no scene can be read', async () => {
    h.connected = false
    await listen()
    expect(spoken).toEqual([])
    expect(useSpeech.getState().reading).toBe(false)
    expect(useChapterListen.getState().skipped).toEqual(['Scene a', 'Scene b', 'Scene c'])
    expect(h.toasts.at(-1)).toEqual({ kind: 'warning', text: 'Skipped, the text can’t be read: Scene a, Scene b, Scene c.' })
    expect(h.toasts.every((t) => t.kind === 'warning')).toBe(true)
  })

  it('skips a scene deleted while reading; a moved one is still read', async () => {
    await listen()
    const moved = project([scene('a'), scene('b')])
    moved.outline.chapters.push({ id: 'c2', title: 'Far', act: '', summary: '', scenes: [scene('c')] } as never)
    useProject.setState({ state: moved })
    await finishSection()
    expect((await heard()).at(-1)).toBe('C disk')

    useProject.setState({ state: project() })
    spoken = []
    await listen()
    useProject.setState({ state: project([scene('a'), scene('b')]) })
    expect(await heard()).not.toContain('C disk')
    expect(useChapterListen.getState().skipped).toEqual(['Scene c'])
  })

  it('reads nothing more when another project is opened while a text is on its way', async () => {
    let answer: (f: NovelTextFile) => void = () => undefined
    h.read = () => new Promise((r) => (answer = r as typeof answer))
    const started = listenToChapter('c1')
    await settle()
    useProject.setState({ state: project(undefined, undefined, 'p2') })
    stopReading()
    answer(disk[path('a')])
    await started
    await settle()
    expect(spoken).toEqual([])
    expect(h.toasts).toEqual([])
  })

  it('does not start on a text it can’t be sure of: the unsent texts can’t be read', async () => {
    h.readFails = true
    await listen()
    expect(spoken).toEqual([])
    // (The drafts’ own notice may come too.)
    expect(h.toasts.at(-1)?.text).toContain('listening could read an older text')
    expect(h.calls).toEqual([])
  })

  it('says so without a voice', async () => {
    cannot = true
    await listen()
    expect(h.toasts).toEqual([{ kind: 'error', text: NO_VOICE_MESSAGE }])
  })

  it('only reads: nothing is written, sent, opened or changed', async () => {
    setDrafts(draft('a', 'A draft'))
    const kept = h.prefs.get('drafts')
    const buffer = { ...loadBuffer(FOLDER, disk[path('b')]), text: 'B typed' }
    useScene.setState({ buffer })
    await listen()
    await heard()
    expect(h.prefs.get('drafts')).toBe(kept)
    expect(h.written).toEqual([])
    expect(h.calls.every((c) => c.channel === 'novel:readFile')).toBe(true)
    expect(useScene.getState().buffer).toBe(buffer)
    expect(useUi.getState().sceneId).toBeNull()
  })
})

describe('the rules', () => {
  it('asks for a text only when the reading does', () => {
    const asked: string[] = []
    const sections = chapterSections(project().outline.chapters[0], async (id) => (asked.push(id), id))
    expect(sections.map((s) => [s.id, s.title, s.kind])).toEqual([['a', 'Scene a', 'chapter'], ['b', 'Scene b', 'chapter'], ['c', 'Scene c', 'chapter']])
    expect(asked).toEqual([])
  })

  it('names each skipped scene once, without the planned ones', () => {
    expect(unreadableNames(['New scene', 'New scene', 'B', 'B'], ['New scene'])).toEqual(['New scene', 'B'])
    expect(unreadableNames(['A'], ['A'])).toEqual([])
    expect(chapterOfKey(chapterKey('c1'))).toBe('c1')
    expect(chapterOfKey('adventure:1')).toBeNull()
    expect(chapterOfKey(null)).toBeNull()
  })
})
