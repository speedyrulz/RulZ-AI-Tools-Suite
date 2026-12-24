import { vi } from 'vitest'
import type { BibleEntry, NovelProjectState, NovelSaveRequest, SceneStatus } from '../src/shared/novel'
import { parseEntry } from '../src/shared/frontMatter'

// A pretend computer for the search tests of the guard and of reading offline, used with the real editor, project, ui,
// draft and search stores. Everything that lasts is in `World`, which the test file makes with vi.hoisted: this module
// holds no state, so it does not matter that modules are loaded again for every test.

export interface FakeFile {
  text: string
  hash: string
}

export interface World {
  proc: number
  connected: boolean
  state: { kind: string }
  linked: string
  current: string
  files: Map<string, FakeFile>
  bible: string[]
  projectId: string
  prefs: Record<string, string>
  stateListeners: { proc: number; fn: (st: { kind: string }) => void }[]
  eventListeners: { proc: number; fn: (c: unknown) => void }[]
  calls: { channel: string; args: unknown[] }[]
  /** Runs before the computer does a request; a returned promise is waited for. */
  before: Record<string, (args: unknown[]) => unknown>
  after: Record<string, (args: unknown[], result: unknown) => unknown>
  /** Called on every read of a preference. */
  onLoad: (key: string) => void
}

export const emptyWorld = (): World => ({ proc: 0, connected: true, state: { kind: 'connected' }, linked: 'pc1', current: 'pc1', files: new Map(), bible: [], projectId: 'p1', prefs: {}, stateListeners: [], eventListeners: [], calls: [], before: {}, after: {}, onLoad: () => undefined })

export const FOLDER = 'C:\\Novels\\Ferry'
export const hashOf = (text: string): string => {
  let x = 2166136261
  for (let i = 0; i < text.length; i++) x = Math.imul(x ^ text.charCodeAt(i), 16777619) >>> 0
  return `h${x.toString(16)}:${text.length}`
}
export const file = (text: string): FakeFile => ({ text, hash: hashOf(text) })

export const SCENES: { chapter: string; chapterTitle: string; id: string; file: string; title: string; status: SceneStatus }[] = [
  { chapter: 'c1', chapterTitle: 'Arrival', id: 's1', file: 'a.md', title: 'Dock', status: 'draft' },
  { chapter: 'c1', chapterTitle: 'Arrival', id: 's2', file: 'b.md', title: 'Ferry', status: 'draft' },
  { chapter: 'c2', chapterTitle: 'Storm', id: 's3', file: 'c.md', title: 'Gull', status: 'draft' },
  { chapter: 'c2', chapterTitle: 'Storm', id: 's4', file: 'd.md', title: 'Night', status: 'draft' }
]
export const P = (name: string): string => `manuscript/${name}`
export const E = (id: string): string => `bible/${id}.md`

export function projectState(w: World, over: { projectId?: string; planned?: string[] } = {}): NovelProjectState {
  const chapters = ['c1', 'c2'].map((id) => ({
    id,
    title: SCENES.find((s) => s.chapter === id)!.chapterTitle,
    act: '',
    summary: '',
    summaryOf: '',
    scenes: SCENES.filter((s) => s.chapter === id).map((s) => ({ id: s.id, title: s.title, file: s.file, beats: '', summary: '', summaryOf: '', status: over.planned?.includes(s.id) ? 'idea' : s.status, pov: null, present: [], sticky: [], targetWords: null }))
  }))
  const bible: BibleEntry[] = w.bible.map((id) => parseEntry(id, w.files.get(E(id))?.text ?? ''))
  return { folder: FOLDER, project: { id: over.projectId ?? w.projectId, title: 'Ferry' }, outline: { format: 1, chapters }, bible, words: {}, orphans: [] } as unknown as NovelProjectState
}

export function emit(w: World, change: unknown): void {
  for (const l of [...w.eventListeners]) if (l.proc === w.proc) l.fn(change)
}

export function run(w: World, channel: string, args: unknown[]): unknown {
  switch (channel) {
    case 'novel:openProject':
      return projectState(w)
    case 'novel:closeProject':
      return undefined
    case 'novel:readFile': {
      const path = String(args[1])
      const f = w.files.get(path)
      return { path, text: f?.text ?? '', hash: f?.hash ?? '', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null }
    }
    case 'novel:saveFile': {
      const req = args[0] as NovelSaveRequest
      const f = w.files.get(req.path)
      if ((f?.hash ?? '') !== req.baseHash) return { ok: false, reason: 'conflict', diskHash: f?.hash ?? '', diskText: f?.text ?? '' }
      const next = file(req.text)
      w.files.set(req.path, next)
      emit(w, { kind: 'text', folder: req.folder, path: req.path, hash: next.hash })
      return { ok: true, hash: next.hash }
    }
    default:
      throw new Error(`unexpected ${channel}`)
  }
}

export const nativeMock = (w: World) => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown) => {
    w.onLoad(key)
    return key in w.prefs ? JSON.parse(w.prefs[key]) : fallback
  },
  savePref: async (key: string, value: unknown) => {
    w.prefs[key] = JSON.stringify(value)
    return true
  },
  removePref: async (key: string) => {
    delete w.prefs[key]
    return true
  }
})

export async function linkStoreMock(w: World) {
  const { create } = await vi.importActual<typeof import('zustand')>('zustand')
  return {
    useLink: create(() => ({ computers: [], currentId: 'pc1' })),
    currentComputer: () => ({ id: w.current, name: w.current }),
    linkedComputerId: () => w.linked
  }
}

export async function remoteMock(w: World) {
  const real = await vi.importActual<typeof import('../src/lib/remote')>('../src/lib/remote')
  return {
    ...real,
    link: {
      get connected() {
        return w.connected
      },
      get state() {
        return w.state
      },
      get computerId() {
        return w.linked
      },
      onState: (fn: (st: { kind: string }) => void) => {
        w.stateListeners.push({ proc: w.proc, fn })
        return () => undefined
      },
      on: (_channel: string, fn: (c: unknown) => void) => {
        w.eventListeners.push({ proc: w.proc, fn })
        return () => undefined
      },
      invoke: async (channel: string, ...args: unknown[]) => {
        if (!w.connected) throw new real.NotSentError('Not connected to pc.')
        w.calls.push({ channel, args: structuredClone(args) })
        await w.before[channel]?.(args)
        const result = run(w, channel, args)
        await w.after[channel]?.(args, result)
        return result
      }
    }
  }
}

export const settle = async (): Promise<void> => {
  for (let i = 0; i < 30; i++) await new Promise<void>((r) => setImmediate(r))
}

export type Mods = {
  editor: typeof import('../src/stores/editor')
  project: typeof import('../src/stores/project')
  ui: typeof import('../src/stores/ui')
  search: typeof import('../src/stores/search')
  offlineDb: typeof import('../src/lib/offlineDb')
}

/** The app starts, with the project open on the computer. */
export async function boot(w: World): Promise<Mods> {
  w.proc++
  w.stateListeners = []
  w.eventListeners = []
  vi.resetModules()
  const offlineDb = await import('../src/lib/offlineDb')
  offlineDb.setOfflineDb(offlineDb.memoryDb())
  const editor = await import('../src/stores/editor')
  editor.resetDraftCache()
  const project = await import('../src/stores/project')
  const ui = await import('../src/stores/ui')
  const search = await import('../src/stores/search')
  editor.listenForFileChanges()
  project.listenForProjectChanges()
  ui.useUi.setState({ view: 'workspace', tab: 'write', sceneId: null })
  project.useProject.setState({ state: projectState(w), fromCopy: false, copyRefused: '' })
  await settle()
  w.calls = []
  return { editor, project, ui, search, offlineDb }
}

/** The connection is lost and made again. The project is not opened again by this. */
export function reconnect(w: World): void {
  for (const kind of ['connecting', 'connected']) {
    w.state = { kind }
    for (const l of [...w.stateListeners]) if (l.proc === w.proc) l.fn(w.state)
  }
}

export function disconnect(w: World): void {
  w.connected = false
  w.state = { kind: 'connecting' }
  for (const l of [...w.stateListeners]) if (l.proc === w.proc) l.fn(w.state)
}

export const sent = (w: World, channel: 'novel:saveFile' | 'novel:readFile') => w.calls.filter((c) => c.channel === channel)
export const savedPaths = (w: World): string[] => sent(w, 'novel:saveFile').map((c) => (c.args[0] as NovelSaveRequest).path)
export const diskText = (w: World, name: string): string | undefined => w.files.get(P(name))?.text
