import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelProjectState, NovelSaveRequest } from '../src/shared/novel'

// Search and Replace against a pretend computer, with the real editor (useScene), project and ui stores. The computer
// keeps files per computer, answers readFile and saveFile the way the desktop does (base-hash conflict, refuseIfJournal,
// read-only files, CRLF saved as LF, a change event for each write), and lets a test hold, lose or replace any answer.

interface FakeFile {
  text: string
  hash: string
  journal?: string
  readOnly?: boolean
}
type Hook = (args: unknown[]) => unknown

const h = vi.hoisted(() => {
  class RemoteError extends Error {}
  const s = {
    proc: 0,
    connected: true,
    /** The computer the socket belongs to, and the current one in the list. */
    linked: 'pc1',
    current: 'pc1',
    computers: {} as Record<string, Map<string, FakeFile>>,
    prefs: {} as Record<string, string>,
    prefFail: (_key: string): boolean => false,
    stateListeners: [] as { proc: number; fn: (st: { kind: string }) => void }[],
    eventListeners: [] as { proc: number; fn: (c: unknown) => void }[],
    calls: [] as { channel: string; args: unknown[] }[],
    before: {} as Record<string, Hook>,
    after: {} as Record<string, (args: unknown[], result: unknown) => unknown>
  }
  return { RemoteError, s }
})

const FOLDER = 'C:\\Novels\\Ferry'
const hashOf = (text: string): string => {
  let x = 2166136261
  for (let i = 0; i < text.length; i++) x = Math.imul(x ^ text.charCodeAt(i), 16777619) >>> 0
  return `h${x.toString(16)}:${text.length}`
}
const computerText = (t: string): string => t.replace(/\r\n/g, '\n').replace(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g, '\uFFFD')

function emit(change: unknown): void {
  for (const l of [...h.s.eventListeners]) if (l.proc === h.s.proc) l.fn(change)
}

/** The computer runs a request. */
function run(pc: string, channel: string, args: unknown[]): unknown {
  const files = h.s.computers[pc]
  switch (channel) {
    case 'novel:readFile': {
      const path = String(args[1])
      const f = files.get(path)
      if (!f) return { path, text: '', hash: '', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null }
      return { path, text: f.text, hash: f.hash, meta: { bom: false, eol: 'lf' }, readOnly: !!f.readOnly, journal: f.journal !== undefined ? { text: f.journal, baseHash: f.hash, savedAt: '' } : null }
    }
    case 'novel:saveFile': {
      const req = args[0] as NovelSaveRequest
      const f = files.get(req.path)
      if (f?.readOnly) return { ok: false, reason: 'readOnly' }
      if (req.refuseIfJournal && f?.journal !== undefined && f.journal !== f.text) return { ok: false, reason: 'journal' }
      if ((f?.hash ?? '') !== req.baseHash) return { ok: false, reason: 'conflict', diskHash: f?.hash ?? '', diskText: f?.text ?? '' }
      const text = computerText(req.text)
      if (f && f.text === text) return { ok: true, hash: f.hash }
      const next = { text, hash: hashOf(text) }
      files.set(req.path, next)
      emit({ kind: 'text', folder: req.folder, path: req.path, hash: next.hash })
      return { ok: true, hash: next.hash }
    }
    default:
      throw new h.RemoteError(`unexpected ${channel}`)
  }
}

// Mock factories run once per file (not again after vi.resetModules): a restart clears the listeners and timers of
// the old modules instead (see boot), and a request the old process sent is simply never answered.
vi.mock('../src/lib/native', () => {
  return {
    isNative: false,
    loadPref: async (key: string, fallback: unknown) => (key in h.s.prefs ? JSON.parse(h.s.prefs[key]) : fallback),
    savePref: async (key: string, value: unknown) => {
      if (h.s.prefFail(key)) return false
      h.s.prefs[key] = JSON.stringify(value)
      return true
    },
    removePref: async (key: string) => {
      if (h.s.prefFail(key)) return false
      delete h.s.prefs[key]
      return true
    }
  }
})
vi.mock('sonner', () => ({ toast: { error: () => undefined, success: () => undefined } }))
vi.mock('../src/stores/link', () => ({
  currentComputer: () => ({ id: h.s.current, name: h.s.current }),
  linkedComputerId: () => h.s.linked
}))
vi.mock('../src/lib/remote', () => {
  return {
    RemoteError: h.RemoteError,
    link: {
      get connected() {
        return h.s.connected
      },
      onState: (fn: (st: { kind: string }) => void) => {
        h.s.stateListeners.push({ proc: h.s.proc, fn })
        return () => undefined
      },
      on: (_channel: string, fn: (c: unknown) => void) => {
        h.s.eventListeners.push({ proc: h.s.proc, fn })
        return () => undefined
      },
      invoke: async (channel: string, ...args: unknown[]) => {
        h.s.calls.push({ channel, args: structuredClone(args) })
        if (!h.s.connected) throw new Error('Not connected to pc.')
        const pc = h.s.linked
        const pre = h.s.before[channel]
        if (pre) {
          const r = await pre(args)
          if (r !== undefined) return r
        }
        if (!h.s.connected || pc !== h.s.linked) throw new Error('Lost the connection to pc.')
        const result = run(pc, channel, args)
        const post = h.s.after[channel]
        if (post) {
          const r = await post(args, result)
          if (r !== undefined) return r
        }
        return result
      }
    }
  }
})

type Mods = {
  editor: typeof import('../src/stores/editor')
  project: typeof import('../src/stores/project')
  ui: typeof import('../src/stores/ui')
  search: typeof import('../src/stores/search')
}

const SCENES = [
  { chapter: 'c1', chapterTitle: 'Arrival', id: 's1', file: 'a.md', title: 'Dock' },
  { chapter: 'c1', chapterTitle: 'Arrival', id: 's2', file: 'b.md', title: 'Ferry' },
  { chapter: 'c2', chapterTitle: 'Storm', id: 's3', file: 'c.md', title: 'Gull' },
  { chapter: 'c2', chapterTitle: 'Storm', id: 's4', file: 'd.md', title: 'Night' }
]
const P = (file: string): string => `manuscript/${file}`

function projectState(): NovelProjectState {
  const chapters = ['c1', 'c2'].map((id) => ({
    id,
    title: SCENES.find((s) => s.chapter === id)!.chapterTitle,
    act: '',
    summary: '',
    summaryOf: '',
    scenes: SCENES.filter((s) => s.chapter === id).map((s) => ({ id: s.id, title: s.title, file: s.file, beats: '', summary: '', summaryOf: '', status: 'draft', pov: null, present: [], sticky: [], targetWords: null }))
  }))
  return { folder: FOLDER, outline: { format: 1, chapters } } as unknown as NovelProjectState
}

function world(texts: Record<string, string>): Map<string, FakeFile> {
  return new Map(Object.entries(texts).map(([file, text]) => [P(file), { text, hash: hashOf(text) }]))
}

const settle = async (): Promise<void> => {
  for (let i = 0; i < 30; i++) await new Promise<void>((r) => setImmediate(r))
}

async function boot(): Promise<Mods> {
  // A restart: nothing of the old modules runs again (their timers and listeners go).
  h.s.proc++
  vi.clearAllTimers()
  h.s.stateListeners = []
  h.s.eventListeners = []
  vi.resetModules()
  const editor = await import('../src/stores/editor')
  const project = await import('../src/stores/project')
  const ui = await import('../src/stores/ui')
  const search = await import('../src/stores/search')
  editor.listenForFileChanges()
  ui.useUi.setState({ view: 'workspace', tab: 'write', sceneId: null })
  project.useProject.setState({ state: projectState() })
  await settle()
  return { editor, project, ui, search }
}

/** Opens a scene the way the Workspace does: the ui picks it, the editor opens its file. */
async function openScene(m: Mods, sceneId: string): Promise<void> {
  const s = SCENES.find((x) => x.id === sceneId)!
  m.ui.useUi.getState().setScene(sceneId)
  await m.editor.useScene.getState().open(FOLDER, P(s.file))
}

const disk = (file: string, pc = 'pc1'): string | undefined => h.s.computers[pc].get(P(file))?.text
const saves = (file?: string) => h.s.calls.filter((c) => c.channel === 'novel:saveFile' && (!file || (c.args[0] as NovelSaveRequest).path === P(file)))
const deferred = <T = void>() => {
  let resolve!: (v: T) => void
  const promise = new Promise<T>((r) => (resolve = r))
  return { promise, resolve }
}

async function replaceAll(m: Mods, query: string, replacement: string, opts: { matchCase?: boolean; wholeWord?: boolean } = {}): Promise<void> {
  const st = m.search.useSearch.getState()
  st.setQuery(query)
  st.setReplacement(replacement)
  st.setMatchCase(!!opts.matchCase)
  st.setWholeWord(!!opts.wholeWord)
  await m.search.useSearch.getState().buildPreview()
}

const outcome = (m: Mods, file: string) => m.search.useSearch.getState().outcomes?.list.find((o) => o.ref.path === P(file))

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] })
  Object.assign(h.s, { connected: true, linked: 'pc1', current: 'pc1', prefs: {}, calls: [], before: {}, after: {}, stateListeners: [], eventListeners: [] })
  h.s.prefFail = () => false
  h.s.computers = {
    pc1: world({ 'a.md': 'The cat sat.\n', 'b.md': 'No match here.\n', 'c.md': 'A cat and a CAT.\n', 'd.md': 'Cats, cat.\n' }),
    pc2: world({ 'a.md': 'The cat sat.\n', 'b.md': 'No match here.\n', 'c.md': 'A cat and a CAT.\n', 'd.md': 'Cats, cat.\n' })
  }
})
afterEach(() => vi.useRealTimers())

describe('search', () => {
  it('finds matches in outline order, the open scene with its unsaved typing, with counts', async () => {
    const m = await boot()
    await openScene(m, 's3')
    m.editor.useScene.getState().edit('A cat and a CAT. One more cat typed.\n')
    m.search.useSearch.getState().setQuery('cat')
    await m.search.useSearch.getState().search()
    const r = m.search.useSearch.getState().result!
    expect(r.scenes.map((s) => [s.sceneTitle, s.count])).toEqual([
      ['Dock', 1],
      ['Gull', 3],
      ['Night', 2]
    ])
    expect(r.total).toBe(6)
    expect(r.scenes[1].chapterTitle).toBe('Storm')
    expect(r.scenes[1].hits.at(2).snippet.match).toBe('cat')
  })

  it('reads each file once and keeps it until a change event, a reconnect or another project', async () => {
    const m = await boot()
    const reads = (): number => h.s.calls.filter((c) => c.channel === 'novel:readFile').length
    m.search.useSearch.getState().setQuery('cat')
    await m.search.useSearch.getState().search()
    expect(reads()).toBe(4)
    await m.search.useSearch.getState().search()
    expect(reads()).toBe(4)
    // A change on the computer drops that file's copy only.
    const next = 'The dog sat.\n'
    h.s.computers.pc1.set(P('a.md'), { text: next, hash: hashOf(next) })
    emit({ kind: 'text', folder: FOLDER, path: P('a.md'), hash: hashOf(next) })
    await m.search.useSearch.getState().search()
    expect(reads()).toBe(5)
    expect(m.search.useSearch.getState().result!.scenes.map((s) => s.sceneTitle)).toEqual(['Gull', 'Night'])
    // A reconnect drops them all. (The app then opens the project again: until it has, nothing is read from the computer.)
    for (const l of h.s.stateListeners) if (l.proc === h.s.proc) l.fn({ kind: 'connected' })
    m.project.useProject.setState({ state: projectState() })
    await m.search.useSearch.getState().search()
    expect(reads()).toBe(9)
  })

  it('opens a hit in the Write tab with the match selected', async () => {
    const m = await boot()
    // The Workspace opens the scene the ui picks.
    m.ui.useUi.subscribe((u, prev) => {
      if (u.sceneId !== prev.sceneId && u.sceneId) {
        const s = SCENES.find((x) => x.id === u.sceneId)!
        void m.editor.useScene.getState().open(FOLDER, P(s.file))
      }
    })
    m.ui.useUi.getState().setTab('check')
    m.search.useSearch.getState().setQuery('CAT')
    m.search.useSearch.getState().setMatchCase(true)
    await m.search.useSearch.getState().search()
    const gull = m.search.useSearch.getState().result!.scenes.find((s) => s.sceneTitle === 'Gull')!
    const hit = gull.hits.at(0)
    const why = await m.search.useSearch.getState().goTo(gull, hit.from)
    expect(why).toBeNull()
    expect(m.ui.useUi.getState().tab).toBe('write')
    expect(m.ui.useUi.getState().sceneId).toBe('s3')
    const sel = m.editor.useScene.getState().pendingSelection!
    expect(disk('c.md')!.slice(sel.from, sel.to)).toBe('CAT')
  })
})

describe('preview', () => {
  it('lists each change per scene, ticked, and leaves out scenes it must not change', async () => {
    h.s.computers.pc1.set(P('b.md'), { text: 'cat on a read-only file', hash: hashOf('cat on a read-only file'), readOnly: true })
    h.s.computers.pc1.get(P('d.md'))!.journal = 'Cats, cat. Desktop typing.\n'
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    const p = m.search.useSearch.getState().preview!
    expect(p.scenes.map((s) => [s.sceneTitle, s.count, s.ticked])).toEqual([
      ['Dock', 1, true],
      ['Gull', 2, true]
    ])
    expect(p.scenes[1].changes.at(1).before.match).toBe('CAT')
    expect(p.scenes[1].changes.at(1).after.match).toBe('dog')
    expect(p.skipped.map((s) => [s.ref.sceneTitle, s.reason])).toEqual([
      ['Ferry', m.search.MESSAGES.readOnly],
      ['Night', m.search.MESSAGES.journal]
    ])
    // Nothing is written by a preview.
    expect(saves()).toHaveLength(0)
  })

  it('leaves out a scene with a draft on the phone, but not the open scene', async () => {
    h.s.prefs.drafts = JSON.stringify({ [`pc1\n${FOLDER}\n${P('c.md')}`]: { text: 'A cat typed offline.\n', baseHash: 'old', savedAt: 1 } })
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    const p = m.search.useSearch.getState().preview!
    expect(p.scenes.map((s) => s.sceneTitle)).toEqual(['Dock', 'Night'])
    expect(p.skipped).toEqual([expect.objectContaining({ reason: m.search.MESSAGES.draft })])
  })
})

describe('replace', () => {
  it('writes each ticked scene once, the open one through the editor, and Undo puts every one back', async () => {
    const m = await boot()
    await openScene(m, 's1')
    await replaceAll(m, 'cat', 'dog')
    m.search.useSearch.getState().tick(P('d.md'), false)
    await m.search.useSearch.getState().replace()
    expect(disk('a.md')).toBe('The dog sat.\n')
    expect(disk('c.md')).toBe('A dog and a dog.\n')
    expect(disk('d.md')).toBe('Cats, cat.\n')
    expect(m.editor.useScene.getState().buffer!.text).toBe('The dog sat.\n')
    expect(m.editor.useScene.getState().canUndo).toBe(true)
    const c = saves('c.md')
    expect(c).toHaveLength(1)
    expect(c[0].args[0]).toMatchObject({ baseHash: hashOf('A cat and a CAT.\n'), snapshot: true, refuseIfJournal: true })
    expect(saves('a.md')[0].args[0]).toMatchObject({ snapshot: true })
    expect(saves('d.md')).toHaveLength(0)
    const rec = m.search.useSearch.getState().record!
    expect(rec.status).toBe('done')
    expect(rec.entries.map((e) => [e.path, e.state, e.hashAfter])).toEqual([
      [P('a.md'), 'written', hashOf('The dog sat.\n')],
      [P('c.md'), 'written', hashOf('A dog and a dog.\n')]
    ])
    expect(m.search.useSearch.getState().outcomes!.list.map((o) => o.status)).toEqual(['written', 'written'])

    await m.search.useSearch.getState().undo()
    expect(disk('a.md')).toBe('The cat sat.\n')
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
    expect(m.editor.useScene.getState().buffer!.text).toBe('The cat sat.\n')
    expect(m.search.useSearch.getState().outcomes!.list.map((o) => o.status)).toEqual(['undone', 'undone'])
    expect(m.search.canUndoReplace(m.search.useSearch.getState().record)).toBe(false)
  })

  it('inserts $& and $1 literally', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', '$&-$1$$')
    await m.search.useSearch.getState().replace()
    expect(disk('a.md')).toBe('The $&-$1$$ sat.\n')
  })

  it('saves unsaved typing in the open scene first, and keeps it in the text Undo puts back', async () => {
    const m = await boot()
    await openScene(m, 's1')
    m.editor.useScene.getState().edit('The cat sat. Typed.\n')
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    expect(disk('a.md')).toBe('The dog sat. Typed.\n')
    await m.search.useSearch.getState().undo()
    expect(disk('a.md')).toBe('The cat sat. Typed.\n')
  })

  it('a save whose answer is lost after the computer wrote counts as written, and can be undone', async () => {
    const m = await boot()
    h.s.after['novel:saveFile'] = (args) => {
      if ((args[0] as NovelSaveRequest).path === P('c.md')) throw new Error('Your computer took too long to answer.')
    }
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    expect(disk('c.md')).toBe('A dog and a dog.\n')
    expect(outcome(m, 'c.md')!.status).toBe('written')
    const e = m.search.useSearch.getState().record!.entries.find((x) => x.path === P('c.md'))!
    expect(e).toMatchObject({ state: 'written', hashAfter: hashOf('A dog and a dog.\n') })
    h.s.after = {}
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
  })

  it('a save lost before the computer ran it counts as not written, and leaves no undo entry', async () => {
    const m = await boot()
    h.s.before['novel:saveFile'] = (args) => {
      if ((args[0] as NovelSaveRequest).path === P('c.md')) throw new Error('Your computer took too long to answer.')
    }
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
    expect(outcome(m, 'c.md')!.status).toBe('skipped')
    expect(m.search.useSearch.getState().record!.entries.map((e) => e.path)).toEqual([P('a.md'), P('d.md')])
  })

  it('an error answer after the computer wrote is settled by reading the file', async () => {
    const m = await boot()
    h.s.after['novel:saveFile'] = (args) => ((args[0] as NovelSaveRequest).path === P('a.md') ? { ok: false, reason: 'error', error: 'The disk hiccuped.' } : undefined)
    h.s.before['novel:saveFile'] = (args) => ((args[0] as NovelSaveRequest).path === P('c.md') ? { ok: false, reason: 'error', error: 'The disk is full.' } : undefined)
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    expect(outcome(m, 'a.md')!.status).toBe('written')
    expect(outcome(m, 'c.md')).toMatchObject({ status: 'skipped', reason: 'The disk is full.' })
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
  })

  it('a lost answer whose file then reads as something else could not be confirmed', async () => {
    const m = await boot()
    h.s.after['novel:saveFile'] = (args) => {
      if ((args[0] as NovelSaveRequest).path !== P('c.md')) return undefined
      // Another writer changes the file right after ours.
      const t = 'Someone else.\n'
      h.s.computers.pc1.set(P('c.md'), { text: t, hash: hashOf(t) })
      throw new Error('Lost the connection to pc.')
    }
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    expect(outcome(m, 'c.md')!.status).toBe('unconfirmed')
    expect(m.search.useSearch.getState().record!.entries.find((e) => e.path === P('c.md'))!.state).toBe('unknown')
    h.s.after = {}
    await m.search.useSearch.getState().undo()
    // Undo never overwrites what the other writer left.
    expect(disk('c.md')).toBe('Someone else.\n')
    expect(m.search.useSearch.getState().outcomes!.list.find((o) => o.ref.path === P('c.md'))).toMatchObject({ status: 'notUndone', reason: m.search.MESSAGES.changedSince })
  })

  it('a desktop edit between the preview and the write leaves that scene alone', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    const t = 'A cat and a CAT. Desktop.\n'
    h.s.computers.pc1.set(P('c.md'), { text: t, hash: hashOf(t) })
    await m.search.useSearch.getState().replace()
    expect(disk('c.md')).toBe(t)
    expect(saves('c.md')).toHaveLength(0)
    expect(outcome(m, 'c.md')).toMatchObject({ status: 'skipped', reason: m.search.MESSAGES.changed })
    expect(disk('a.md')).toBe('The dog sat.\n')
  })

  it('a desktop edit between the read and the save is a conflict: nothing written', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    h.s.before['novel:saveFile'] = (args) => {
      if ((args[0] as NovelSaveRequest).path !== P('c.md')) return undefined
      const t = 'Desktop wrote this.\n'
      h.s.computers.pc1.set(P('c.md'), { text: t, hash: hashOf(t) })
      return undefined
    }
    await m.search.useSearch.getState().replace()
    expect(disk('c.md')).toBe('Desktop wrote this.\n')
    expect(outcome(m, 'c.md')).toMatchObject({ status: 'skipped', reason: m.search.MESSAGES.changed })
    expect(m.search.useSearch.getState().record!.entries.some((e) => e.path === P('c.md'))).toBe(false)
  })

  it('unsaved changes in the desktop app found at the turn, or by the save itself, leave the scene alone', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    h.s.computers.pc1.get(P('a.md'))!.journal = 'The cat sat. Desktop.\n'
    h.s.before['novel:saveFile'] = (args) => {
      if ((args[0] as NovelSaveRequest).path === P('c.md')) h.s.computers.pc1.get(P('c.md'))!.journal = 'typing'
      return undefined
    }
    await m.search.useSearch.getState().replace()
    expect(outcome(m, 'a.md')).toMatchObject({ status: 'skipped', reason: m.search.MESSAGES.journal })
    expect(outcome(m, 'c.md')).toMatchObject({ status: 'skipped', reason: m.search.MESSAGES.journal })
    expect(saves('a.md')).toHaveLength(0)
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
    expect(disk('d.md')).toBe('dogs, dog.\n')
  })

  it('a file that became read-only is left alone', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    h.s.computers.pc1.get(P('c.md'))!.readOnly = true
    await m.search.useSearch.getState().replace()
    expect(outcome(m, 'c.md')).toMatchObject({ status: 'skipped', reason: m.search.MESSAGES.readOnly })
    expect(saves('c.md')).toHaveLength(0)
  })

  it('a draft that appears on the phone during the run keeps the scene out', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    // While the run reads Gull, the owner opens it, types, and the save fails: a draft on the phone. Then they go back.
    const hold = deferred()
    h.s.before['novel:readFile'] = async (args) => {
      if (String(args[1]) !== P('c.md') || !m.search.useSearch.getState().run) return undefined
      delete h.s.before['novel:readFile']
      h.s.before['novel:saveFile'] = (a) => {
        if ((a[0] as NovelSaveRequest).path === P('c.md') && !(a[0] as NovelSaveRequest).refuseIfJournal) throw new Error('Lost the connection to pc.')
        return undefined
      }
      await openScene(m, 's3')
      m.editor.useScene.getState().edit('A cat and a CAT. Typed on the phone.\n')
      await m.editor.useScene.getState().saveNow()
      await openScene(m, 's1')
      hold.resolve()
      return undefined
    }
    await m.search.useSearch.getState().replace()
    await hold.promise
    expect(outcome(m, 'c.md')).toMatchObject({ status: 'skipped', reason: m.search.MESSAGES.draft })
    expect(saves('c.md').filter((c) => (c.args[0] as NovelSaveRequest).refuseIfJournal)).toHaveLength(0)
    expect(await m.editor.hasDraftFor(FOLDER, P('c.md'))).toBe(true)
  })

  it('a scene opened in the editor during its turn is changed through the editor', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    h.s.before['novel:readFile'] = async (args) => {
      if (String(args[1]) !== P('c.md') || !m.search.useSearch.getState().run) return undefined
      delete h.s.before['novel:readFile']
      await openScene(m, 's3')
      return undefined
    }
    await m.search.useSearch.getState().replace()
    expect(disk('c.md')).toBe('A dog and a dog.\n')
    expect(m.editor.useScene.getState().buffer).toMatchObject({ path: P('c.md'), text: 'A dog and a dog.\n' })
    // One write: through the editor (no refuseIfJournal), none from the file path.
    expect(saves('c.md').map((c) => !!(c.args[0] as NovelSaveRequest).refuseIfJournal)).toEqual([false])
    expect(outcome(m, 'c.md')!.status).toBe('written')
  })

  it('stops when the phone switches to another computer, and never writes there', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    h.s.before['novel:readFile'] = async (args) => {
      if (String(args[1]) !== P('c.md') || !m.search.useSearch.getState().run) return undefined
      delete h.s.before['novel:readFile']
      h.s.linked = 'pc2'
      h.s.current = 'pc2'
      for (const l of h.s.stateListeners) if (l.proc === h.s.proc) l.fn({ kind: 'connecting' })
      for (const l of h.s.stateListeners) if (l.proc === h.s.proc) l.fn({ kind: 'connected' })
      return undefined
    }
    await m.search.useSearch.getState().replace()
    expect(disk('a.md')).toBe('The dog sat.\n')
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
    for (const f of ['a.md', 'b.md', 'c.md', 'd.md']) expect(disk(f, 'pc2')).toBe(h.s.computers.pc2.get(P(f))!.text)
    expect(disk('c.md', 'pc2')).toBe('A cat and a CAT.\n')
    expect(disk('a.md', 'pc2')).toBe('The cat sat.\n')
    // Nothing about the old computer's run is shown here; its record stays with that computer, and can be undone there.
    expect(m.search.useSearch.getState().run).toBeNull()
    expect(m.search.useSearch.getState().outcomes).toBeNull()
    expect(m.search.useSearch.getState().error).toBe(m.search.MESSAGES.replaceLeft)
    const heads = JSON.parse(h.s.prefs.searchReplace) as Record<string, { status: string; entries: { path: string; state: string }[] }>
    expect(Object.keys(heads)).toEqual([`pc1\n${FOLDER}`])
    expect(heads[`pc1\n${FOLDER}`]).toMatchObject({ status: 'done', entries: [{ path: P('a.md'), state: 'written' }] })
  })

  it('stops when the connection drops and comes back, and says so', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    h.s.before['novel:readFile'] = (args) => {
      if (String(args[1]) !== P('c.md') || !m.search.useSearch.getState().run) return undefined
      for (const l of h.s.stateListeners) if (l.proc === h.s.proc) l.fn({ kind: 'connecting' })
      for (const l of h.s.stateListeners) if (l.proc === h.s.proc) l.fn({ kind: 'connected' })
      return undefined
    }
    await m.search.useSearch.getState().replace()
    const o = m.search.useSearch.getState().outcomes!
    expect(o.note).toBe(m.search.MESSAGES.connection)
    expect(o.list.map((x) => x.status)).toEqual(['written', 'skipped', 'skipped'])
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
  })

  it('stops when the project is left', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    h.s.before['novel:readFile'] = (args) => {
      if (String(args[1]) === P('c.md') && m.search.useSearch.getState().run) m.project.useProject.setState({ state: null })
      return undefined
    }
    await m.search.useSearch.getState().replace()
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
    expect(disk('d.md')).toBe('Cats, cat.\n')
  })

  it('Stop ends the run after the scene being changed', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    h.s.before['novel:saveFile'] = (args) => {
      if ((args[0] as NovelSaveRequest).path === P('a.md')) m.search.useSearch.getState().stop()
      return undefined
    }
    await m.search.useSearch.getState().replace()
    expect(disk('a.md')).toBe('The dog sat.\n')
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
    expect(m.search.useSearch.getState().outcomes!.list.map((o) => [o.status, o.reason ?? ''])).toEqual([
      ['written', ''],
      ['skipped', m.search.MESSAGES.stopped],
      ['skipped', m.search.MESSAGES.stopped]
    ])
  })

  it('sends nothing for a scene whose undo record could not be kept', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    h.s.prefFail = (key) => key.startsWith('searchReplace.')
    await m.search.useSearch.getState().replace()
    expect(saves()).toHaveLength(0)
    expect(m.search.useSearch.getState().outcomes!.note).toBe(m.search.MESSAGES.notKept)
  })

  it('starts nothing when the record itself could not be kept', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    h.s.prefFail = (key) => key === 'searchReplace'
    await m.search.useSearch.getState().replace()
    expect(saves()).toHaveLength(0)
    expect(m.search.useSearch.getState().record).toBeNull()
  })

  it('allows one replace or undo at a time', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    const hold = deferred()
    h.s.before['novel:saveFile'] = () => hold.promise.then(() => undefined)
    const first = m.search.useSearch.getState().replace()
    await settle()
    await m.search.useSearch.getState().undo()
    expect(m.search.useSearch.getState().run?.kind).toBe('replace')
    await m.search.useSearch.getState().replace()
    expect(m.search.useSearch.getState().error).toBe('A replace or an undo is already under way.')
    hold.resolve()
    await first
    expect(m.search.useSearch.getState().outcomes!.list.every((o) => o.status === 'written')).toBe(true)
  })

  it('leaves the open scene alone while its conflict waits for an answer', async () => {
    const m = await boot()
    await openScene(m, 's1')
    await replaceAll(m, 'cat', 'dog')
    // Typing that meets a change on the computer: a conflict in the editor.
    const t = 'The cat sat. Desktop.\n'
    h.s.computers.pc1.set(P('a.md'), { text: t, hash: hashOf(t) })
    m.editor.useScene.getState().edit('The cat sat. Phone.\n')
    await m.editor.useScene.getState().saveNow()
    expect(m.editor.useScene.getState().buffer!.conflict).not.toBeNull()
    await m.search.useSearch.getState().replace()
    expect(outcome(m, 'a.md')).toMatchObject({ status: 'skipped', reason: m.search.MESSAGES.busy })
    expect(disk('a.md')).toBe(t)
  })
})

describe('undo and interrupted runs', () => {
  it('a run killed half way shows as interrupted, and Undo puts back what it wrote', async () => {
    let m = await boot()
    await replaceAll(m, 'cat', 'dog')
    let sent: NovelSaveRequest | null = null
    h.s.before['novel:saveFile'] = (args) => {
      const req = args[0] as NovelSaveRequest
      if (req.path !== P('c.md')) return undefined
      sent = req
      return new Promise(() => undefined)
    }
    void m.search.useSearch.getState().replace()
    await settle()
    expect(sent).not.toBeNull()
    // The computer ran the save, then the app was killed before the answer.
    run('pc1', 'novel:saveFile', [sent])
    h.s.before = {}
    m = await boot()
    await m.search.useSearch.getState().loadRecord()
    const st = m.search.useSearch.getState()
    expect(m.search.isInterrupted(st)).toBe(true)
    expect(m.search.canUndoReplace(st.record)).toBe(true)
    expect(st.record!.entries.map((e) => e.state)).toEqual(['written', 'sending'])
    // Never resumed by itself.
    expect(disk('d.md')).toBe('Cats, cat.\n')
    await m.search.useSearch.getState().undo()
    expect(disk('a.md')).toBe('The cat sat.\n')
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
    expect(m.search.isInterrupted(m.search.useSearch.getState())).toBe(false)
  })

  it('a run killed before the computer wrote: Undo finds nothing to put back for that scene', async () => {
    let m = await boot()
    await replaceAll(m, 'cat', 'dog')
    h.s.before['novel:saveFile'] = (args) => ((args[0] as NovelSaveRequest).path === P('a.md') ? new Promise(() => undefined) : undefined)
    void m.search.useSearch.getState().replace()
    await settle()
    h.s.before = {}
    m = await boot()
    await m.search.useSearch.getState().loadRecord()
    await m.search.useSearch.getState().undo()
    expect(disk('a.md')).toBe('The cat sat.\n')
    expect(m.search.useSearch.getState().outcomes!.list).toEqual([expect.objectContaining({ status: 'undone', reason: m.search.MESSAGES.notChanged })])
  })

  it('Undo leaves a scene that changed again after the replace', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    const t = 'A dog and a dog. Later.\n'
    h.s.computers.pc1.set(P('c.md'), { text: t, hash: hashOf(t) })
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBe(t)
    expect(disk('a.md')).toBe('The cat sat.\n')
    expect(m.search.useSearch.getState().outcomes!.list.find((o) => o.ref.path === P('c.md'))).toMatchObject({ status: 'notUndone', reason: m.search.MESSAGES.changedSince })
  })

  it('Undo of the open scene goes through the editor, and leaves it when the owner typed since', async () => {
    const m = await boot()
    await openScene(m, 's1')
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    m.editor.useScene.getState().edit('The dog sat. More.\n')
    await m.search.useSearch.getState().undo()
    expect(disk('a.md')).toBe('The dog sat. More.\n')
    expect(m.editor.useScene.getState().buffer!.text).toBe('The dog sat. More.\n')
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
  })

  it('an undo whose answer was lost after it landed counts as undone the next time', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    h.s.after['novel:saveFile'] = () => {
      throw new Error('Lost the connection to pc.')
    }
    h.s.after['novel:readFile'] = () => {
      throw new Error('Lost the connection to pc.')
    }
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
    expect(m.search.useSearch.getState().outcomes!.list.map((o) => o.status)).toEqual(['unconfirmed', 'unconfirmed', 'unconfirmed'])
    expect(m.search.canUndoReplace(m.search.useSearch.getState().record)).toBe(true)
    h.s.after = {}
    await m.search.useSearch.getState().undo()
    expect(m.search.useSearch.getState().outcomes!.list.map((o) => o.status)).toEqual(['undone', 'undone', 'undone'])
    expect(disk('a.md')).toBe('The cat sat.\n')
  })

  it('an undo that got no answer, in a scene edited on the desktop right after, could not be confirmed', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    const t = 'A cat and a CAT. Desktop.\n'
    h.s.after['novel:saveFile'] = (args) => {
      if ((args[0] as NovelSaveRequest).path !== P('c.md')) return undefined
      expect(disk('c.md')).toBe('A cat and a CAT.\n')
      h.s.computers.pc1.set(P('c.md'), { text: t, hash: hashOf(t) })
      throw new Error('Your computer took too long to answer.')
    }
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBe(t)
    expect(outcome(m, 'c.md')).toMatchObject({ status: 'unconfirmed', reason: m.search.MESSAGES.undoChanged })
    // Nothing is left to try in it.
    expect(m.search.canUndoReplace(m.search.useSearch.getState().record)).toBe(false)
  })

  it('an undo of a scene that was put back before, and is open now, counts as undone (not as changed since)', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    h.s.after['novel:saveFile'] = h.s.after['novel:readFile'] = () => {
      throw new Error('Lost the connection to pc.')
    }
    await m.search.useSearch.getState().undo()
    h.s.after = {}
    await openScene(m, 's3')
    await m.search.useSearch.getState().undo()
    expect(m.search.useSearch.getState().outcomes!.list.find((o) => o.ref.path === P('c.md'))).toMatchObject({ status: 'undone', reason: m.search.MESSAGES.alreadyUndone })
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
  })

  it('an editor that is behind the file does not use up the undo: it can be tried again', async () => {
    const m = await boot()
    await openScene(m, 's3')
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    expect(disk('c.md')).toBe('A dog and a dog.\n')
    // The editor holds an older text and hash (its reload is still on the way); the file is as the replace left it.
    const buffer = m.editor.useScene.getState().buffer!
    m.editor.useScene.setState({ buffer: { ...buffer, text: 'Older.\n', savedText: 'Older.\n', baseHash: 'older' } })
    await m.search.useSearch.getState().undo()
    expect(m.search.useSearch.getState().outcomes!.list.find((o) => o.ref.path === P('c.md'))!.status).toBe('notUndone')
    expect(disk('c.md')).toBe('A dog and a dog.\n')
    expect(m.search.canUndoReplace(m.search.useSearch.getState().record)).toBe(true)
    m.editor.useScene.setState({ buffer })
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
  })

  it('Undo leaves a scene with a draft on the phone, and offers Undo again', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    // Typing in Gull that could not be saved: a draft on the phone.
    h.s.before['novel:saveFile'] = (args) => {
      if (!(args[0] as NovelSaveRequest).refuseIfJournal) throw new Error('Lost the connection to pc.')
      return undefined
    }
    await openScene(m, 's3')
    m.editor.useScene.getState().edit('A dog and a dog. Phone.\n')
    await m.editor.useScene.getState().saveNow()
    await openScene(m, 's1')
    h.s.before = {}
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBe('A dog and a dog.\n')
    expect(m.search.useSearch.getState().outcomes!.list.find((o) => o.ref.path === P('c.md'))).toMatchObject({ status: 'notUndone', reason: m.search.MESSAGES.draft })
    expect(m.search.canUndoReplace(m.search.useSearch.getState().record)).toBe(true)
  })

  it('a new replace replaces the record (one per project), and the record is per computer', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    const first = m.search.useSearch.getState().record!.id
    await replaceAll(m, 'dog', 'fox')
    await m.search.useSearch.getState().replace()
    const heads = JSON.parse(h.s.prefs.searchReplace) as Record<string, { id: string }>
    expect(Object.keys(heads)).toEqual([`pc1\n${FOLDER}`])
    expect(heads[`pc1\n${FOLDER}`].id).not.toBe(first)
    // The first replace's texts are gone.
    expect(Object.keys(h.s.prefs).filter((k) => k.startsWith(`searchReplace.${first}.`))).toEqual([])
  })
})

const GONE = 'It is no longer on the computer, so it was left alone.'

describe('a scene deleted on the computer', () => {
  /** c.md holds only the query, so deleting the matches empties it; the others have no match. */
  const emptied = async (): Promise<Mods> => {
    h.s.computers.pc1 = world({ 'a.md': 'One.\n', 'b.md': 'Two.\n', 'c.md': 'cat', 'd.md': 'Three.\n' })
    return boot()
  }
  const lose = (): never => {
    throw new Error('Your computer took too long to answer.')
  }

  it('Undo never recreates it when the replace emptied it and got no answer', async () => {
    const m = await emptied()
    await replaceAll(m, 'cat', '')
    h.s.after['novel:saveFile'] = () => {
      h.s.after['novel:readFile'] = lose
      return lose()
    }
    await m.search.useSearch.getState().replace()
    expect(outcome(m, 'c.md')!.status).toBe('unconfirmed')
    h.s.after = {}
    h.s.computers.pc1.delete(P('c.md'))
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBeUndefined()
    expect(outcome(m, 'c.md')).toMatchObject({ status: 'notUndone', reason: GONE })
  })

  it('a missing file does not settle an unanswered save as written', async () => {
    const m = await emptied()
    await replaceAll(m, 'cat', '')
    h.s.after['novel:saveFile'] = () => {
      h.s.computers.pc1.delete(P('c.md'))
      return lose()
    }
    await m.search.useSearch.getState().replace()
    expect(outcome(m, 'c.md')).toMatchObject({ status: 'unconfirmed', reason: GONE })
    h.s.after = {}
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBeUndefined()
    expect(outcome(m, 'c.md')).toMatchObject({ status: 'notUndone', reason: GONE })
  })

  it('Undo never recreates it through the editor either', async () => {
    const m = await emptied()
    await replaceAll(m, 'cat', '')
    h.s.after['novel:saveFile'] = () => {
      h.s.after['novel:readFile'] = lose
      return lose()
    }
    await m.search.useSearch.getState().replace()
    h.s.after = {}
    h.s.computers.pc1.delete(P('c.md'))
    await openScene(m, 's3')
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBeUndefined()
    expect(outcome(m, 'c.md')).toMatchObject({ status: 'notUndone', reason: GONE })
  })

  it('an open scene deleted just before the editor saves the empty text is not reported as replaced', async () => {
    const m = await emptied()
    await openScene(m, 's3')
    await replaceAll(m, 'cat', '')
    h.s.before['novel:saveFile'] = () => {
      h.s.computers.pc1.delete(P('c.md'))
      return undefined
    }
    await m.search.useSearch.getState().replace()
    // The computer answered that the file is gone, so this save wrote nothing. (A missing file reads as empty text,
    // which the editor does not take for the emptied scene any more.)
    expect(outcome(m, 'c.md')).toMatchObject({ status: 'skipped', reason: GONE })
    h.s.before = {}
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBeUndefined()
  })

  for (const where of ['closed', 'open'] as const) {
    it(`a replaced scene (${where}) that was deleted is named as gone, and Undo works once it is back`, async () => {
      const m = await boot()
      if (where === 'open') await openScene(m, 's3')
      await replaceAll(m, 'cat', 'dog')
      await m.search.useSearch.getState().replace()
      const file = h.s.computers.pc1.get(P('c.md'))!
      h.s.computers.pc1.delete(P('c.md'))
      await m.search.useSearch.getState().undo()
      expect(disk('c.md')).toBeUndefined()
      expect(outcome(m, 'c.md')).toMatchObject({ status: 'notUndone', reason: GONE })
      expect(disk('a.md')).toBe('The cat sat.\n')
      // Restored from the desktop's trash.
      h.s.computers.pc1.set(P('c.md'), file)
      await m.search.useSearch.getState().undo()
      expect(disk('c.md')).toBe('A cat and a CAT.\n')
    })
  }

  it('an emptied file that still exists is put back', async () => {
    const m = await emptied()
    await replaceAll(m, 'cat', '')
    h.s.after['novel:saveFile'] = lose
    await m.search.useSearch.getState().replace()
    expect(disk('c.md')).toBe('')
    expect(outcome(m, 'c.md')!.status).toBe('written')
    h.s.after = {}
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBe('cat')
  })
})

describe('the undo of the replace before', () => {
  /** A finished replace cat -> dog, and a preview dog -> fox on top of it. */
  const second = async (): Promise<{ m: Mods; first: string }> => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    const first = m.search.useSearch.getState().record!.id
    await replaceAll(m, 'dog', 'fox')
    return { m, first }
  }
  const undoesTheFirst = async (m: Mods, first: string): Promise<void> => {
    expect(m.search.useSearch.getState().record!.id).toBe(first)
    await m.search.useSearch.getState().undo()
    expect(disk('a.md')).toBe('The cat sat.\n')
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
    expect(disk('d.md')).toBe('Cats, cat.\n')
  }

  it('stays when every scene of a new replace is skipped', async () => {
    const { m, first } = await second()
    for (const f of h.s.computers.pc1.values()) f.journal = 'desktop typing'
    await m.search.useSearch.getState().replace()
    const st = m.search.useSearch.getState()
    expect(st.outcomes!.list.every((o) => o.status === 'skipped')).toBe(true)
    expect(st.record!.id).toBe(first)
    // The result of the new replace does not offer the undo of the one before as its own.
    expect(m.search.canUndoOutcomes(st)).toBe(false)
    for (const f of h.s.computers.pc1.values()) delete f.journal
    await undoesTheFirst(m, first)
  })

  it('stays when every save of a new replace is refused, also after a restart', async () => {
    const { m, first } = await second()
    h.s.before['novel:saveFile'] = () => ({ ok: false, reason: 'journal' })
    await m.search.useSearch.getState().replace()
    expect(m.search.useSearch.getState().outcomes!.list.every((o) => o.status === 'skipped')).toBe(true)
    h.s.before = {}
    const again = await boot()
    await again.search.useSearch.getState().loadRecord()
    expect(again.search.isInterrupted(again.search.useSearch.getState())).toBe(false)
    await undoesTheFirst(again, first)
  })

  it('stays when the phone cannot keep the new record', async () => {
    const { m, first } = await second()
    h.s.prefFail = (key) => key === 'searchReplace'
    await m.search.useSearch.getState().replace()
    h.s.prefFail = () => false
    await undoesTheFirst(m, first)
  })

  it('comes back when a new replace was killed before it changed anything', async () => {
    const { m, first } = await second()
    h.s.before['novel:saveFile'] = () => new Promise(() => undefined)
    void m.search.useSearch.getState().replace()
    await settle()
    h.s.before = {}
    const again = await boot()
    await again.search.useSearch.getState().loadRecord()
    expect(again.search.isInterrupted(again.search.useSearch.getState())).toBe(true)
    await again.search.useSearch.getState().undo()
    expect(again.search.useSearch.getState().outcomes!.list.map((o) => o.reason)).toEqual([again.search.MESSAGES.notChanged])
    const st = again.search.useSearch.getState()
    expect(st.record!.id).toBe(first)
    expect(again.search.canUndoOutcomes(st)).toBe(false)
    await undoesTheFirst(again, first)
  })

  it('goes, with its texts, once the new replace changed a scene', async () => {
    const { m, first } = await second()
    h.s.before['novel:saveFile'] = (args) => ((args[0] as NovelSaveRequest).path === P('a.md') ? undefined : { ok: false, reason: 'journal' })
    await m.search.useSearch.getState().replace()
    await settle()
    const st = m.search.useSearch.getState()
    expect(st.record!.id).not.toBe(first)
    expect(st.record!.entries.map((e) => e.path)).toEqual([P('a.md')])
    expect(m.search.canUndoOutcomes(st)).toBe(true)
    expect(h.s.prefs.searchReplace).not.toContain(first)
    expect(Object.keys(h.s.prefs).filter((k) => k.startsWith(`searchReplace.${first}.`))).toEqual([])
  })
})

describe('a replace on top of one that can still be undone', () => {
  const DOGS = { 'a.md': 'The dog sat.\n', 'b.md': 'No match here.\n', 'c.md': 'A dog and a dog.\n', 'd.md': 'dogs, dog.\n' }
  type Heads = Record<string, { id: string; previous?: { id: string }; entries: { state: string }[] }>
  const top = () => (JSON.parse(h.s.prefs.searchReplace) as Heads)[`pc1\n${FOLDER}`]

  /** cat -> dog in three scenes, then dog -> fox whose first save is never answered and the app is closed. */
  const killedSecond = async (): Promise<{ m: Mods; first: string }> => {
    let m = await boot()
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    const first = m.search.useSearch.getState().record!.id
    await replaceAll(m, 'dog', 'fox')
    h.s.before['novel:saveFile'] = () => new Promise(() => undefined)
    void m.search.useSearch.getState().replace()
    await settle()
    h.s.before = {}
    m = await boot()
    await m.search.useSearch.getState().loadRecord()
    expect(top().previous!.id).toBe(first)
    return { m, first }
  }

  it('a kill before any write of the undo never strands the replace before it', async () => {
    const { m } = await killedSecond()
    // What the phone holds before each Preferences write of the undo, and at its end.
    const moments: Record<string, string>[] = []
    h.s.prefFail = () => {
      moments.push({ ...h.s.prefs })
      return false
    }
    await m.search.useSearch.getState().undo()
    await settle()
    h.s.prefFail = () => false
    moments.push({ ...h.s.prefs })
    expect(moments.length).toBeGreaterThan(2)
    for (const prefs of moments) {
      h.s.prefs = { ...prefs }
      h.s.computers.pc1 = world(DOGS)
      const again = await boot()
      await again.search.useSearch.getState().loadRecord()
      for (let i = 0; i < 3; i++) await again.search.useSearch.getState().undo()
      expect(disk('a.md')).toBe('The cat sat.\n')
      expect(disk('c.md')).toBe('A cat and a CAT.\n')
      expect(disk('d.md')).toBe('Cats, cat.\n')
    }
  })

  it('a record stranded by an earlier version is brought back at the start, its texts cleared only after the head is kept', async () => {
    const { first } = await killedSecond()
    const heads = JSON.parse(h.s.prefs.searchReplace) as Heads
    const stuck = heads[`pc1\n${FOLDER}`]
    for (const e of stuck.entries) e.state = 'undone'
    h.s.prefs.searchReplace = JSON.stringify(heads)
    const texts = `searchReplace.${stuck.id}.1`
    expect(h.s.prefs[texts]).toBeDefined()
    // The phone can't keep the new head: nothing is cleared, and Undo is offered all the same.
    h.s.prefFail = (key) => key === 'searchReplace'
    let m = await boot()
    await m.search.useSearch.getState().loadRecord()
    await settle()
    expect(m.search.useSearch.getState().record!.id).toBe(first)
    expect(h.s.prefs[texts]).toBeDefined()
    const order: string[] = []
    h.s.prefFail = (key) => {
      order.push(key)
      return false
    }
    m = await boot()
    await m.search.useSearch.getState().loadRecord()
    await settle()
    expect(order).toEqual(['searchReplace', texts])
    expect(top().id).toBe(first)
    expect(m.search.canUndoReplace(m.search.useSearch.getState().record)).toBe(true)
    await m.search.useSearch.getState().undo()
    expect(disk('a.md')).toBe('The cat sat.\n')
  })

  /** cat -> dog in three scenes, then dog -> fox in c.md only, which got no answer (but landed) and was then deleted. */
  const goneSecond = async (): Promise<{ m: Mods; first: string; file: FakeFile }> => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    const first = m.search.useSearch.getState().record!.id
    await replaceAll(m, 'dog', 'fox')
    for (const f of ['a.md', 'd.md']) m.search.useSearch.getState().tick(P(f), false)
    let file!: FakeFile
    h.s.after['novel:saveFile'] = () => {
      file = h.s.computers.pc1.get(P('c.md'))!
      h.s.computers.pc1.delete(P('c.md'))
      throw new Error('Your computer took too long to answer.')
    }
    await m.search.useSearch.getState().replace()
    h.s.after = {}
    expect(file.text).toBe('A fox and a fox.\n')
    expect(m.search.useSearch.getState().record!.id).not.toBe(first)
    return { m, first, file }
  }

  it('when only deleted scenes are left to undo, the replace before it can be undone', async () => {
    const { m } = await goneSecond()
    await m.search.useSearch.getState().undo()
    await m.search.useSearch.getState().undo()
    expect(disk('a.md')).toBe('The cat sat.\n')
    expect(disk('d.md')).toBe('Cats, cat.\n')
    // Never made again.
    expect(disk('c.md')).toBeUndefined()
    expect(outcome(m, 'c.md')).toMatchObject({ status: 'notUndone', reason: GONE })
  })

  it('the sheet is told which replace Undo is of, and which scenes are gone; also after a restart', async () => {
    let { m, first } = await goneSecond()
    for (let i = 0; i < 2; i++) {
      const offer = m.search.undoOffer(m.search.useSearch.getState().record)!
      expect(offer.record.id).toBe(first)
      expect(offer.record).toMatchObject({ query: 'cat', replacement: 'dog' })
      expect(offer.gone.map((g) => ({ query: g.query, scenes: g.scenes }))).toEqual([{ query: 'dog', scenes: ['Gull'] }])
      m = await boot()
      await m.search.useSearch.getState().loadRecord()
    }
  })

  it('a deleted scene that is back is undone first, then the replace before it, each on its own text', async () => {
    const { m, file } = await goneSecond()
    h.s.computers.pc1.set(P('c.md'), file)
    await m.search.useSearch.getState().undo()
    // The later replace comes first again: nothing is put back by this tap, and nothing of either undo is used up.
    expect(m.search.useSearch.getState().outcomes!.note).toContain('Gull')
    expect(disk('a.md')).toBe('The dog sat.\n')
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBe('A dog and a dog.\n')
    await m.search.useSearch.getState().undo()
    for (const [f, t] of Object.entries({ 'a.md': 'The cat sat.\n', 'c.md': 'A cat and a CAT.\n', 'd.md': 'Cats, cat.\n' })) expect(disk(f)).toBe(t)
  })

  it('a scene of the replace before that was found gone once, and is back, is reached behind a later replace with only deleted scenes', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    // d.md is deleted between the read and the save of the undo: the save is a conflict with no file.
    const night = h.s.computers.pc1.get(P('d.md'))!
    h.s.computers.pc1.delete(P('d.md'))
    await m.search.useSearch.getState().undo()
    expect(outcome(m, 'd.md')).toMatchObject({ status: 'notUndone', reason: GONE })
    const first = m.search.useSearch.getState().record!.id
    // A later replace that got no answer, and whose only scene was deleted.
    await replaceAll(m, 'sat', 'stood')
    h.s.after['novel:saveFile'] = () => {
      h.s.computers.pc1.delete(P('a.md'))
      throw new Error('Your computer took too long to answer.')
    }
    await m.search.useSearch.getState().replace()
    h.s.after = {}
    expect(m.search.useSearch.getState().record!.id).not.toBe(first)
    h.s.computers.pc1.set(P('d.md'), night)
    // This tap finds the later one's scene still gone, and the earlier one's back: that one is offered now.
    await m.search.useSearch.getState().undo()
    expect(outcome(m, 'a.md')).toMatchObject({ status: 'notUndone', reason: GONE })
    expect(m.search.undoOffer(m.search.useSearch.getState().record)!.record.id).toBe(first)
    await m.search.useSearch.getState().undo()
    expect(disk('d.md')).toBe('Cats, cat.\n')
    expect(disk('a.md')).toBeUndefined()
  })

  for (const held of ['a draft on the phone', 'an editor that could not load it'] as const) {
    it(`a deleted scene behind ${held} is named as gone, and does not block the replace before`, async () => {
      const m = await boot()
      await replaceAll(m, 'cat', 'dog')
      await m.search.useSearch.getState().replace()
      await replaceAll(m, 'dog', 'fox')
      for (const f of ['a.md', 'd.md']) m.search.useSearch.getState().tick(P(f), false)
      const lose = (): never => {
        throw new Error('Your computer took too long to answer.')
      }
      h.s.after['novel:saveFile'] = () => {
        h.s.after['novel:readFile'] = lose
        return lose()
      }
      await m.search.useSearch.getState().replace()
      h.s.after = {}
      if (held === 'a draft on the phone') {
        await openScene(m, 's3')
        h.s.before['novel:saveFile'] = lose
        m.editor.useScene.getState().edit('A fox and a fox. Phone.\n')
        await m.editor.useScene.getState().saveNow()
        await openScene(m, 's2')
        h.s.before = {}
        expect(await m.editor.hasDraftFor(FOLDER, P('c.md'))).toBe(true)
      } else m.ui.useUi.getState().setScene('s3')
      h.s.computers.pc1.delete(P('c.md'))
      await m.search.useSearch.getState().undo()
      expect(outcome(m, 'c.md')).toMatchObject({ status: 'notUndone', reason: GONE })
      await m.search.useSearch.getState().undo()
      expect(disk('a.md')).toBe('The cat sat.\n')
      expect(disk('c.md')).toBeUndefined()
    })
  }

  it('an undo of the replace before that landed as the phone switched computers is kept in its record, and recognised later', async () => {
    const { m, first } = await goneSecond()
    const to = (pc: string): void => {
      h.s.linked = h.s.current = pc
      for (const kind of ['connecting', 'connected']) for (const l of h.s.stateListeners) if (l.proc === h.s.proc) l.fn({ kind })
      m.project.useProject.setState({ state: null })
      m.project.useProject.setState({ state: projectState() })
    }
    // The save of a.md lands, its answer never comes: the phone is on pc2 by then.
    h.s.after['novel:saveFile'] = () => {
      to('pc2')
      throw new Error('Lost the connection to pc1.')
    }
    await m.search.useSearch.getState().undo()
    h.s.after = {}
    expect(disk('a.md')).toBe('The cat sat.\n')
    expect(disk('d.md')).toBe('dogs, dog.\n')
    expect(m.search.useSearch.getState().error).toBe(m.search.MESSAGES.undoLeft)
    expect(m.search.useSearch.getState().record).toBeNull()
    const before = (top() as unknown as { previous: { id: string; entries: { path: string; state: string }[] } }).previous
    expect(before.id).toBe(first)
    expect(before.entries.find((e) => e.path === P('a.md'))!.state).toBe('written')
    // Back on pc1: what landed is recognised, the rest is put back, pc2 was never written.
    to('pc1')
    await settle()
    await m.search.useSearch.getState().undo()
    expect(outcome(m, 'a.md')).toMatchObject({ status: 'undone', reason: m.search.MESSAGES.alreadyUndone })
    expect(disk('d.md')).toBe('Cats, cat.\n')
    expect(disk('a.md', 'pc2')).toBe('The cat sat.\n')
  })

  it('a scene restored while the replace before is being undone keeps both its undos', async () => {
    const { m, file } = await goneSecond()
    h.s.before['novel:saveFile'] = () => {
      h.s.computers.pc1.set(P('c.md'), file)
      return undefined
    }
    await m.search.useSearch.getState().undo()
    expect(disk('a.md')).toBe('The cat sat.\n')
    expect(disk('c.md')).toBe('A fox and a fox.\n')
    h.s.before = {}
    for (let i = 0; i < 3; i++) await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
  })

  it('a scene back after the replace before it was undone can still be undone through both', async () => {
    const { m, file } = await goneSecond()
    await m.search.useSearch.getState().undo()
    expect(disk('a.md')).toBe('The cat sat.\n')
    h.s.computers.pc1.set(P('c.md'), file)
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBe('A dog and a dog.\n')
    await m.search.useSearch.getState().undo()
    expect(disk('c.md')).toBe('A cat and a CAT.\n')
    expect(m.search.canUndoReplace(m.search.useSearch.getState().record)).toBe(false)
  })
})

describe('the texts kept for Undo', () => {
  const texts = (): string[] => Object.keys(h.s.prefs).filter((k) => k.startsWith('searchReplace.'))
  it('go once their scene is put back; the others stay', async () => {
    const m = await boot()
    await replaceAll(m, 'cat', 'dog')
    await m.search.useSearch.getState().replace()
    await settle()
    expect(texts()).toHaveLength(3)
    // One scene changed since: left alone, and Undo of it is over as well. One can't be saved now: still to undo.
    h.s.before['novel:saveFile'] = (args) => ((args[0] as NovelSaveRequest).path === P('d.md') ? { ok: false, reason: 'journal' } : undefined)
    await m.search.useSearch.getState().undo()
    await settle()
    expect(disk('a.md')).toBe('The cat sat.\n')
    const left = m.search.useSearch.getState().record!.entries.filter((e) => e.state === 'written')
    expect(left.map((e) => e.path)).toEqual([P('d.md')])
    expect(texts()).toHaveLength(1)
    h.s.before = {}
    await m.search.useSearch.getState().undo()
    await settle()
    expect(disk('d.md')).toBe('Cats, cat.\n')
    expect(texts()).toEqual([])
  })
})
