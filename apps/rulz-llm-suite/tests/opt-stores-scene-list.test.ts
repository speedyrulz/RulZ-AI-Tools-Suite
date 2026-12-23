/// <reference lib="dom" />
// The guided scene store reads the whole project's scene list once per change, never two at a time, and not at all while the
// guided view is not on screen. Each test counts the guided:scenes and guided:scene calls of the real store with a fake window API.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GuidedSceneJob, GuidedSceneSummary, GuidedSceneView } from '../src/shared/guidedScene'

const invokeMock = vi.fn(async (_channel: string, ..._args: unknown[]) => undefined as unknown)
const listeners = vi.hoisted(() => ({}) as Record<string, ((payload: never) => void)[]>)

vi.mock('sonner', () => ({ toast: { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() } }))
vi.mock('../src/renderer/src/lib/api', () => ({
  invoke: (channel: string, ...args: unknown[]) => invokeMock(channel, ...args),
  on: (channel: string, fn: (payload: never) => void) => {
    ;(listeners[channel] ??= []).push(fn)
    return () => undefined
  },
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))
vi.mock('../src/renderer/src/stores/novel', async () => {
  const { create } = await import('zustand')
  return { useNovel: create(() => ({ folder: null as string | null, state: null as unknown, reloadState: async () => undefined })) }
})

import { useGuidedScene } from '../src/renderer/src/stores/guidedScene'

const FOLDER = 'C:/books/ferry'
const OTHER = 'C:/books/other'

const view = (rev: number, sceneId = 's1'): GuidedSceneView =>
  ({
    folder: FOLDER,
    sceneId,
    chapterId: 'c1',
    index: { format: 1, rev, sceneId, createdAt: 't', step: 'questions', rounds: [], plans: [], activePlan: null, planSaved: null, versions: [], activeVersion: null, fileBase: null, approving: null, approved: null },
    damaged: null,
    rounds: [],
    plan: null,
    change: null,
    continuity: null,
    damagedParts: [],
    staleBasis: [],
    file: { hash: 'fh', words: 0, journal: false },
    job: null
  }) as unknown as GuidedSceneView

const summary = (patch: Partial<GuidedSceneSummary> = {}): GuidedSceneSummary => ({ sceneId: 's1', step: 'questions', damaged: null, started: true, words: 0, approved: null, changedSinceApproval: false, continuity: null, rev: 1, continuityRev: 0, ...patch })
const job = (patch: Partial<GuidedSceneJob> = {}): GuidedSceneJob =>
  ({ id: 'j1', folder: FOLDER, sceneId: 's1', kind: 'plan', status: 'writing', versionId: null, progress: null, chars: 0, stream: null, raw: null, error: null, warnings: [], result: null, then: null, startedAt: 1, endedAt: null, ...patch }) as GuidedSceneJob
const list = (words: number) => ({ scenes: { s1: summary({ words }) }, next: null, finished: false })

const store = () => useGuidedScene.getState()
/** What GuidedView does when it is mounted and unmounted. */
const show = (on: boolean) => store().setShown(on)
const calls = (channel: string) => invokeMock.mock.calls.filter((c) => c[0] === channel)
const emit = (channel: string, payload: unknown) => (listeners[channel] ?? []).forEach((fn) => fn(payload as never))
const changed = (s: Partial<GuidedSceneSummary> = {}) => emit('guided:sceneChanged', { folder: FOLDER, sceneId: s.sceneId ?? 's1', summary: summary(s) })

let current: GuidedSceneView
function fakeMain(answers: Record<string, (...args: unknown[]) => unknown> = {}): void {
  invokeMock.mockImplementation(async (channel: string, ...args: unknown[]) => {
    if (answers[channel]) return answers[channel](...args)
    if (channel === 'guided:scenes') return list(1)
    if (channel === 'guided:scene') return args[1] === 's1' ? current : view(1, args[1] as string)
    if (channel === 'guided:sceneJobs') return []
    return undefined
  })
}

/** guided:scenes calls that stay open until the test answers them, oldest first. */
function heldLists() {
  const open: { folder: string; answer: (l: unknown) => void; fail: (e: Error) => void }[] = []
  const handler = (folder: unknown) => new Promise((answer, fail) => open.push({ folder: folder as string, answer, fail }))
  return { open, handler }
}

beforeEach(async () => {
  vi.useFakeTimers()
  invokeMock.mockReset()
  current = view(1)
  fakeMain()
  await store().init()
  show(true)
  store().enter(FOLDER)
  await store().openScene('s1')
  await vi.advanceTimersByTimeAsync(1000)
  invokeMock.mockClear()
})
afterEach(() => {
  store().enter(null)
  vi.useRealTimers()
})

describe('one list read per change', () => {
  it('a changing call and the event it causes share one read', async () => {
    fakeMain({
      'guided:sceneJob': () => {
        current = view(2)
        changed({ rev: 2 })
        return { ok: true, view: current, job: null, warnings: [] }
      }
    })
    await store().skipQuestions()
    await vi.advanceTimersByTimeAsync(400)
    expect(store().view?.index?.rev).toBe(2)
    expect(calls('guided:scenes')).toHaveLength(1)
  })

  it('a refused call, which has no event, still gets its read', async () => {
    fakeMain({ 'guided:sceneJob': () => ({ ok: false, reason: 'stale', message: 'stale', view: view(3) }) })
    await store().skipQuestions()
    await vi.advanceTimersByTimeAsync(400)
    expect(calls('guided:scenes')).toHaveLength(1)
  })

  it('a job that ends and its event share one read', async () => {
    emit('guided:sceneJob', job())
    current = view(2)
    changed({ rev: 2 })
    emit('guided:sceneJob', job({ status: 'done', endedAt: 2 }))
    await vi.advanceTimersByTimeAsync(400)
    expect(store().job).toBeNull()
    expect(calls('guided:scenes')).toHaveLength(1)
  })

  it('another scene\'s job that ends and its event share one read', async () => {
    emit('guided:sceneJob', job({ id: 'j2', sceneId: 's2' }))
    changed({ sceneId: 's2', rev: 2 })
    emit('guided:sceneJob', job({ id: 'j2', sceneId: 's2', status: 'done', endedAt: 2 }))
    await vi.advanceTimersByTimeAsync(400)
    expect(store().elsewhere).toBeNull()
    expect(calls('guided:scenes')).toHaveLength(1)
  })
})

describe('one list read at a time', () => {
  it('changes during a read give exactly one more read, after it, and its answer is the one shown', async () => {
    const held = heldLists()
    fakeMain({ 'guided:scenes': held.handler })
    changed({ words: 5 })
    await vi.advanceTimersByTimeAsync(300)
    expect(held.open).toHaveLength(1)
    changed({ words: 6 })
    await vi.advanceTimersByTimeAsync(300)
    changed({ words: 7 })
    await vi.advanceTimersByTimeAsync(300)
    expect(held.open).toHaveLength(1)
    held.open[0].answer(list(5))
    await vi.advanceTimersByTimeAsync(0)
    expect(held.open).toHaveLength(2)
    held.open[1].answer(list(7))
    await vi.advanceTimersByTimeAsync(1000)
    expect(held.open).toHaveLength(2)
    expect(store().list?.scenes.s1.words).toBe(7)
  })

  it('loadList during a read resolves only after a read that began after the call', async () => {
    const held = heldLists()
    fakeMain({ 'guided:scenes': held.handler })
    void store().loadList()
    let done = false
    const second = store().loadList().then(() => (done = true))
    held.open[0].answer(list(1))
    await vi.advanceTimersByTimeAsync(0)
    expect(done).toBe(false)
    held.open[1].answer(list(2))
    await second
    expect(store().list?.scenes.s1.words).toBe(2)
  })

  it('a read that fails still gives the read that waited for it', async () => {
    const held = heldLists()
    fakeMain({ 'guided:scenes': held.handler })
    void store().loadList()
    const second = store().loadList()
    held.open[0].fail(new Error('The drive is gone.'))
    await vi.advanceTimersByTimeAsync(0)
    expect(store().listError).toBe('The drive is gone.')
    held.open[1].answer(list(2))
    await second
    expect(store().listError).toBeNull()
    expect(store().list?.scenes.s1.words).toBe(2)
  })

  it('another project is read at once while the old project\'s read is open, and the old answer is dropped', async () => {
    const held = heldLists()
    fakeMain({ 'guided:scenes': held.handler })
    void store().loadList()
    void store().loadList()
    store().enter(OTHER)
    expect(held.open.map((h) => h.folder)).toEqual([FOLDER, OTHER])
    held.open[1].answer(list(20))
    await vi.advanceTimersByTimeAsync(0)
    held.open[0].answer(list(1))
    await vi.advanceTimersByTimeAsync(1000)
    expect(store().list?.scenes.s1.words).toBe(20)
    // The read that waited for the old project's is not sent either.
    expect(held.open).toHaveLength(2)
  })

  it('opening a scene does not lose the project list being read', async () => {
    const held = heldLists()
    fakeMain({ 'guided:scenes': held.handler })
    store().enter(FOLDER)
    await store().openScene('s1')
    held.open[0].answer(list(9))
    await vi.advanceTimersByTimeAsync(1000)
    expect(store().list?.scenes.s1.words).toBe(9)
    expect(held.open).toHaveLength(1)
  })
})

describe('while the guided view is not on screen', () => {
  it('autosaves of a scene file read nothing but still update the row; the guided view then reads the list once', async () => {
    show(false)
    for (let i = 1; i <= 5; i++) {
      changed({ words: i, changedSinceApproval: true })
      emit('novel:changed', { folder: FOLDER })
      emit('guided:changed', { folder: FOLDER, story: {}, kind: 'scenes' })
      await vi.advanceTimersByTimeAsync(1000)
    }
    expect(calls('guided:scenes')).toHaveLength(0)
    expect(calls('guided:scene')).toHaveLength(0)
    expect(store().list?.scenes.s1).toMatchObject({ words: 5, changedSinceApproval: true })
    // The scene loop opens its scene when it is shown again, before the view around it says so: one read for both.
    void store().openScene('s1')
    show(true)
    await vi.advanceTimersByTimeAsync(1000)
    expect(calls('guided:scenes')).toHaveLength(1)
    expect(calls('guided:scene')).toHaveLength(1)
  })

  it('the finished story updates a scene with the file as it is now, though it was edited while the view was away', async () => {
    const approved = (hash: string): GuidedSceneView => {
      const v = view(2)
      return { ...v, index: { ...v.index, step: 'approved', approved: { id: 'a1' } }, file: { hash, words: 5, journal: false } } as unknown as GuidedSceneView
    }
    current = approved('old')
    await store().reload()
    show(false)
    current = approved('new')
    emit('novel:changed', { folder: FOLDER })
    // Another pane than the scene loop is shown, so nothing opens the scene again.
    show(true)
    await vi.advanceTimersByTimeAsync(1000)
    fakeMain({ 'guided:updateContinuity': () => ({ ok: true, view: current, job: null, warnings: [] }) })
    await store().updateSceneContinuity('s1')
    expect(calls('guided:updateContinuity')[0][1]).toMatchObject({ approvalId: 'a1', fileHash: 'new' })
  })

  it('a change with no scene open is caught up too', async () => {
    store().closeScene()
    show(false)
    changed({ words: 4 })
    show(true)
    await vi.advanceTimersByTimeAsync(1000)
    expect(calls('guided:scenes')).toHaveLength(1)
  })

  it('going to the Editor and back with nothing changed reads nothing', async () => {
    show(false)
    show(true)
    await vi.advanceTimersByTimeAsync(1000)
    expect(calls('guided:scenes')).toHaveLength(0)
  })

  it('a job is still followed to its end, and the list is read on the way back', async () => {
    emit('guided:sceneJob', job())
    show(false)
    current = view(2)
    changed({ rev: 2 })
    emit('guided:sceneJob', job({ status: 'done', endedAt: 2 }))
    await vi.advanceTimersByTimeAsync(1000)
    expect(store().job).toBeNull()
    expect(store().view?.index?.rev).toBe(2)
    expect(calls('guided:scenes')).toHaveLength(0)
    show(true)
    await vi.advanceTimersByTimeAsync(1000)
    expect(calls('guided:scenes')).toHaveLength(1)
  })

  it('the other project\'s first list also answers changes that waited', async () => {
    show(false)
    changed({ words: 4 })
    store().enter(OTHER)
    await vi.advanceTimersByTimeAsync(1000)
    show(true)
    await vi.advanceTimersByTimeAsync(1000)
    expect(calls('guided:scenes')).toHaveLength(1)
  })
})
