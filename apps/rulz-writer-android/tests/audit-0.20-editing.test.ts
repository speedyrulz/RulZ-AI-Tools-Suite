import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelProjectState, NovelSaveRequest, NovelSaveResult } from '../src/shared/novel'

// Editing findings of the 0.20 audit: a save the computer refuses, a scene restored there, typing undone over a change
// from there, the words of a save whose answer was lost, and the two sheets that wait while something changes.
// The real editor, project, draft sending and goal stores run against a pretend computer that answers at once.

const h = vi.hoisted(() => ({
  connected: false,
  state: { kind: 'idle' },
  prefs: new Map<string, string>(),
  stateListeners: new Set<(s: { kind: string }) => void>(),
  eventListeners: new Map<string, Set<(p: unknown) => void>>(),
  invoke: (async () => undefined) as (channel: string, args: unknown[]) => Promise<unknown>
}))

vi.mock('sonner', () => ({ toast: { error: () => undefined, success: () => undefined } }))
vi.mock('../src/lib/native', () => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown) => (h.prefs.has(key) ? (JSON.parse(h.prefs.get(key)!) as unknown) : fallback),
  savePref: async (key: string, value: unknown) => {
    h.prefs.set(key, JSON.stringify(value))
    return true
  }
}))
vi.mock('../src/stores/app', async () => {
  const { create } = await import('zustand')
  return { useApp: create(() => ({ offline: false, hasCopy: false, connectedOnce: false })) }
})
vi.mock('../src/stores/link', async () => {
  const { create } = await import('zustand')
  const useLink = create(() => ({ computers: [{ id: 'pc1', name: 'pc1' }], currentId: 'pc1' }))
  return { useLink, currentComputer: () => useLink.getState().computers[0], linkedComputerId: () => 'pc1' }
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
      computerId: 'pc1',
      invoke: (channel: string, ...args: unknown[]) => (h.connected ? h.invoke(channel, args) : Promise.reject(new real.NotSentError('Not connected to pc.'))),
      on: (channel: string, fn: (p: unknown) => void) => {
        if (!h.eventListeners.has(channel)) h.eventListeners.set(channel, new Set())
        h.eventListeners.get(channel)!.add(fn)
        return () => h.eventListeners.get(channel)!.delete(fn)
      },
      onState: (fn: (s: { kind: string }) => void) => {
        h.stateListeners.add(fn)
        return () => h.stateListeners.delete(fn)
      }
    }
  }
})

const F = 'C:\\Novels\\Ferry'
const A = 'manuscript/a.md'
const C = 'manuscript/c.md'

// ---- the computer ----------------------------------------------------------------------------------------------------

const hashOf = (text: string): string => `h:${text}`
/** The texts of its files, and the scenes in its outline (a scene may have no file yet). */
let files: Map<string, string>
let scenes: string[]
/** Answers for the next saves, which then write nothing. */
let refusals: NovelSaveResult[]
/** The next save is written, but its answer never arrives: gives what loses the connection. */
let loseAnswer: boolean
let lose: (() => void) | null

const stateNow = (): NovelProjectState =>
  ({
    folder: F,
    project: { id: 'p1', title: 'The Ferry' },
    outline: { version: 1, chapters: [{ id: 'c1', title: 'One', scenes: scenes.map((id) => ({ id, title: id, file: `${id}.md` })) }] },
    bible: [],
    words: {}
  }) as unknown as NovelProjectState
const emit = (change: unknown): void => {
  for (const fn of h.eventListeners.get('novel:changed') ?? []) fn(change)
}

function save(r: NovelSaveRequest): NovelSaveResult {
  const refused = refusals.shift()
  if (refused) return refused
  const text = files.get(r.path)
  if (text === r.text) return { ok: true, hash: hashOf(text) }
  if ((text === undefined ? '' : hashOf(text)) !== r.baseHash) return { ok: false, reason: 'conflict', diskHash: text === undefined ? '' : hashOf(text), diskText: text ?? '' }
  if (text === undefined && !scenes.some((id) => `manuscript/${id}.md` === r.path)) return { ok: false, reason: 'error', error: 'This scene is no longer in the outline, so it was not saved.' }
  files.set(r.path, r.text)
  return { ok: true, hash: hashOf(r.text) }
}

const answer = async (channel: string, args: unknown[]): Promise<unknown> => {
  if (channel === 'novel:openProject') return stateNow()
  if (channel === 'novel:readFile') {
    const text = files.get(String(args[1]))
    return { path: args[1], text: text ?? '', hash: text === undefined ? '' : hashOf(text), meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null }
  }
  if (channel === 'novel:saveFile') {
    const result = save(args[0] as NovelSaveRequest)
    if (!loseAnswer) return result
    loseAnswer = false
    return new Promise((_, reject) => (lose = () => reject(new Error('Lost the connection to pc.'))))
  }
  return undefined
}

// ---- the phone -------------------------------------------------------------------------------------------------------

const settle = async (): Promise<void> => {
  for (let i = 0; i < 80; i++) await Promise.resolve()
}
const wait = async (ms: number): Promise<void> => {
  await vi.advanceTimersByTimeAsync(ms)
  await settle()
}
const setLink = async (connected: boolean): Promise<void> => {
  h.connected = connected
  h.state = { kind: connected ? 'connected' : 'connecting' }
  if (!connected) lose?.()
  for (const fn of [...h.stateListeners]) fn(h.state)
  await settle()
}

async function start() {
  vi.resetModules()
  h.stateListeners.clear()
  h.eventListeners.clear()
  const offlineDb = await import('../src/lib/offlineDb')
  offlineDb.setOfflineDb(offlineDb.memoryDb())
  const editor = await import('../src/stores/editor')
  const project = await import('../src/stores/project')
  const sync = await import('../src/stores/draftSync')
  const goals = await import('../src/stores/goals')
  const { link } = await import('../src/lib/remote')
  project.listenForProjectChanges()
  editor.listenForFileChanges()
  sync.initDraftSync()
  // As App.tsx does it.
  link.onState((s) => {
    if (s.kind === 'connected') void sync.afterConnect()
  })
  return { scene: editor.useScene, project: project.useProject, goals: goals.useGoals, sync }
}
let app: Awaited<ReturnType<typeof start>>

const openScene = async (path: string): Promise<void> => {
  expect(await app.project.getState().open(F)).toBe(true)
  expect(await app.scene.getState().open(F, path)).toBe(true)
}

beforeEach(async () => {
  vi.useFakeTimers()
  h.prefs.clear()
  h.invoke = answer
  files = new Map([[A, 'Alpha one.']])
  scenes = ['a', 'c']
  refusals = []
  loseAnswer = false
  lose = null
  app = await start()
  await setLink(true)
})
afterEach(() => {
  vi.clearAllTimers()
  vi.useRealTimers()
})

describe('a save the computer answers with a refusal', () => {
  const answers: NovelSaveResult[] = [
    { ok: false, reason: 'error', error: 'The disk is full.' },
    { ok: false, reason: 'blocked' }
  ]
  for (const refused of answers) {
    it(`is tried again after "${refused.ok ? '' : refused.reason}", as the banner says`, async () => {
      await openScene(A)
      refusals = [refused]
      app.scene.getState().edit('Alpha, new.')
      await wait(1500)
      expect(app.scene.getState().buffer!.error).toBeTruthy()
      expect(files.get(A)).toBe('Alpha one.')
      await wait(10_000)
      expect(files.get(A)).toBe('Alpha, new.')
      expect(app.scene.getState().buffer!.error).toBeNull()
    })
  }
})

describe('text of a planned scene that was removed on the computer', () => {
  it('is sent when the scene is restored there', async () => {
    await openScene(C)
    await setLink(false)
    app.scene.getState().edit('Planned, now written.')
    expect(await app.scene.getState().leave()).toBe(true)
    scenes = ['a']
    await setLink(true)
    await wait(3000)
    expect(app.sync.waitingDrafts()).toMatchObject([{ path: C, text: 'Planned, now written.', state: 'needs' }])
    scenes = ['a', 'c']
    emit({ kind: 'state', folder: F, state: stateNow() })
    await wait(3000)
    expect(files.get(C)).toBe('Planned, now written.')
    expect(app.sync.waitingDrafts()).toEqual([])
  })

  it('is sent when the scene was deleted on the phone and is restored', async () => {
    await openScene(C)
    refusals = [1, 2].map(() => ({ ok: false, reason: 'error', error: 'The disk is full.' }))
    app.scene.getState().edit('Planned, now written.')
    await wait(1100)
    h.invoke = async (channel, args) => {
      if (channel === 'novel:trash') return []
      if (channel !== 'novel:deleteScene' && channel !== 'novel:restoreTrash') return answer(channel, args)
      scenes = channel === 'novel:deleteScene' ? ['a'] : ['a', 'c']
      return stateNow()
    }
    expect(await app.project.getState().deleteScene('c')).toBe(true)
    await wait(3000)
    expect(app.sync.waitingDrafts()).toMatchObject([{ path: C, text: 'Planned, now written.', state: 'needs' }])
    expect(await app.project.getState().restore('t1')).toBe(true)
    await wait(3000)
    expect(files.get(C)).toBe('Planned, now written.')
    expect(app.sync.waitingDrafts()).toEqual([])
  })
})

describe('typing undone after the file changed on the computer', () => {
  /** The computer changes the scene (or removes its file) under unsaved typing. */
  const changedUnderTyping = async (text: string | null): Promise<void> => {
    await openScene(A)
    app.scene.getState().edit('Alpha one. More.')
    if (text === null) files.delete(A)
    else files.set(A, text)
    emit(text === null ? { kind: 'deleted', folder: F, path: A } : { kind: 'text', folder: F, path: A, hash: hashOf(text) })
    await settle()
  }

  it('shows the computer’s text', async () => {
    await changedUnderTyping('From the desktop.')
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Alpha one. More.', changedOnDisk: 'changed' })
    app.scene.getState().undo()
    await wait(3000)
    expect(app.scene.getState().buffer).toMatchObject({ text: 'From the desktop.', changedOnDisk: 'none', conflict: null })
  })

  it('keeps the text on screen when the file was removed there', async () => {
    await changedUnderTyping(null)
    app.scene.getState().undo()
    await wait(3000)
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Alpha one.', changedOnDisk: 'deleted' })
  })
})

describe('the daily goal and a save whose answer was lost', () => {
  const counted = (): number => Object.values(app.goals.getState().days).reduce((n, d) => n + d.words, 0)

  it('counts its words once the computer is known to hold them, and the newer ones once', async () => {
    await app.goals.getState().init()
    await openScene(A)
    loseAnswer = true
    app.scene.getState().edit('Alpha one two three four.')
    await wait(1500)
    await setLink(false)
    app.scene.getState().edit('Alpha one two three four five.')
    expect(counted()).toBe(0)
    await setLink(true)
    await wait(8000)
    expect(files.get(A)).toBe('Alpha one two three four five.')
    expect(counted()).toBe(4)
  })

  it('counts its words, and not those of an AI text accepted before it was sent again', async () => {
    await app.goals.getState().init()
    await openScene(A)
    loseAnswer = true
    app.scene.getState().edit('Alpha one two three four.')
    await wait(1500)
    lose!()
    await settle()
    expect(counted()).toBe(0)
    expect(await app.scene.getState().applyText('A text of nine words written by the AI.')).toBe(true)
    expect(counted()).toBe(3)
  })

  it('counts nothing for a save that conflicts with somebody else’s text', async () => {
    await app.goals.getState().init()
    await openScene(A)
    files.set(A, 'From the desktop.')
    app.scene.getState().edit('Alpha one two three four.')
    await wait(3000)
    expect(app.scene.getState().buffer!.conflict).not.toBeNull()
    expect(counted()).toBe(0)
  })
})

describe('an outline edit that is answered while the sheet is in use', () => {
  const sent = { kind: 'beats' as const, key: 1, id: 'a', value: 'She sails.', before: '' }

  it('closes the sheet, or keeps what was typed after Done with what the computer has now', async () => {
    const { afterEdit } = await import('../src/components/OutlineSheet')
    expect(afterEdit(sent, sent, 'She sails.', 'ok')).toBeNull()
    const typed = { ...sent, value: 'She sails. He waits.' }
    expect(afterEdit(typed, sent, 'She sails.', 'ok')).toEqual({ ...typed, before: 'She sails.', conflict: false })
    expect(afterEdit(typed, sent, 'She sails.', 'conflict')).toEqual({ ...typed, conflict: true })
    expect(afterEdit(typed, sent, 'She sails.', 'error')).toBe(typed)
  })

  it('leaves a sheet alone that was opened meanwhile, also for the same scene', async () => {
    const { afterEdit } = await import('../src/components/OutlineSheet')
    const again = { ...sent, key: 2 }
    const other = { kind: 'new-chapter' as const, value: 'Two' }
    for (const result of ['ok', 'conflict'] as const) {
      expect(afterEdit(again, sent, 'She sails.', result)).toBe(again)
      expect(afterEdit(other, sent, 'She sails.', result)).toBe(other)
      expect(afterEdit(null, sent, 'She sails.', result)).toBeNull()
    }
  })
})

describe('Write with AI while the scene changes', () => {
  const snap = { folder: F, path: A, text: 'Alpha one.', baseHash: 'h1', selectionStart: 6, selectionEnd: 9 }

  it('starts on the text the selection was made in, with the newest base', async () => {
    const { snapshotNow } = await import('../src/components/WriteTab')
    expect(snapshotNow(snap, { folder: F, path: A, text: 'Alpha one.', baseHash: 'h2' })).toMatchObject({ text: 'Alpha one.', baseHash: 'h2', selectionStart: 6, selectionEnd: 9 })
  })

  it('does not start on another text, another scene or no scene', async () => {
    const { snapshotNow } = await import('../src/components/WriteTab')
    expect(snapshotNow(snap, { folder: F, path: A, text: 'From the desktop.', baseHash: 'h2' })).toBeNull()
    expect(snapshotNow(snap, { folder: F, path: C, text: 'Alpha one.', baseHash: 'h1' })).toBeNull()
    expect(snapshotNow(snap, null)).toBeNull()
  })
})
