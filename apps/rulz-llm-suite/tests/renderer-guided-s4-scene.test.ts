/// <reference lib="dom" />
// Guided writing S4, desktop: the scene store's new actions (Reopen, Cancel reopen, Update continuity, Check, Fix, earlier
// approvals) with a fake window API, and one test for each S3 fix made while building S4. No component is rendered.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import type { GuidedSceneView } from '../src/shared/guidedScene'

const invokeMock = vi.fn(async (_channel: string, ..._args: unknown[]) => undefined as unknown)
const listeners: Record<string, (payload: never) => void> = {}
const toastMock = vi.hoisted(() => ({ error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }))
const novelFake = vi.hoisted(() => ({ reloadState: vi.fn(async () => undefined), dismissFinding: vi.fn(async () => undefined) }))

vi.mock('sonner', () => ({ toast: toastMock }))
vi.mock('../src/renderer/src/lib/api', () => ({
  invoke: (channel: string, ...args: unknown[]) => invokeMock(channel, ...args),
  on: (channel: string, fn: (payload: never) => void) => {
    listeners[channel] = fn
    return () => undefined
  },
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))
vi.mock('../src/renderer/src/stores/novel', async () => {
  const { create } = await import('zustand')
  const useNovel = create(() => ({ folder: 'C:/books/ferry' as string | null, state: null as unknown, reloadState: novelFake.reloadState, dismissFinding: novelFake.dismissFinding }))
  return { useNovel }
})

import { acceptView, emptySheet, fixNoteId, parseStoredSheet, sceneChangeAction, serializeSheet, storedBoxCount } from '../src/renderer/src/lib/guidedSceneView'
import { useGuidedScene } from '../src/renderer/src/stores/guidedScene'

const FOLDER = 'C:/books/ferry'
const V = 'v-aaaaaaaaaa'

interface Opts {
  rev?: number
  step?: 'review' | 'approved'
  reopened?: boolean
  fileHash?: string
  words?: number
  continuityRev?: number
  sceneId?: string
  check?: boolean
}

/** An approved (or reopened, at Review) scene view with one saved version, in the shape main sends. */
function mk(o: Opts = {}): GuidedSceneView {
  const step = o.step ?? 'approved'
  const approval = { id: 'a1', versionId: V, textHash: 'hash-v1', fileHash: 'fh', at: '2026-12-03T10:00:00.000Z' }
  return {
    folder: FOLDER,
    sceneId: o.sceneId ?? 's1',
    chapterId: 'c1',
    index: {
      format: 1,
      rev: o.rev ?? 5,
      sceneId: o.sceneId ?? 's1',
      createdAt: 't',
      step,
      rounds: [],
      plans: [],
      activePlan: null,
      planSaved: null,
      versions: [{ id: V, from: 'draft', parent: null, planId: null, note: '', modelId: null, at: 't', finish: 'done', words: 10, textHash: 'hash-v1', beats: null }],
      activeVersion: V,
      fileBase: null,
      approving: null,
      approved: step === 'approved' ? approval : null,
      ...(o.reopened ? { reopened: { approval } } : {}),
      ...(o.check ? { check: { id: 'c-aaaaaaaaaa', versionId: V, textHash: 'hash-v1', at: 't', modelId: 'm', findings: [{ type: 'continuity', quote: 'red door', problem: 'p', conflictsWith: '', suggestion: 's', key: 'k-key' }], warnings: [] } } : {})
    },
    rounds: [],
    plan: null,
    change: null,
    continuity: {
      format: 1,
      rev: o.continuityRev ?? 1,
      approvalId: 'a1',
      versionId: V,
      fileHash: 'fh',
      status: 'saved',
      steps: { summary: 'done', entries: 'done', state: 'done', chapter: 'done' },
      items: [],
      notes: [],
      failures: [],
      runId: null
    },
    damaged: null,
    damagedParts: [],
    staleBasis: [],
    file: { hash: o.fileHash ?? 'fh', words: o.words ?? 10, journal: false },
    job: null
  } as unknown as GuidedSceneView
}

const ok = (v: GuidedSceneView): GuidedSceneResult => ({ ok: true, view: v, job: null, warnings: [] })

function fakeMain(views: Record<string, GuidedSceneView>, answers: Record<string, (...args: unknown[]) => unknown> = {}): void {
  invokeMock.mockImplementation(async (channel: string, ...args: unknown[]) => {
    if (answers[channel]) return answers[channel](...args)
    switch (channel) {
      case 'guided:scenes':
        return { scenes: {}, next: null, finished: false }
      case 'guided:scene':
        return views[args[1] as string]
      case 'guided:sceneJobs':
        return []
      case 'guided:versionText':
        return { text: 'The red door opened.', from: 0, length: 20, live: false, textHash: 'hash-v1' }
      default:
        return undefined
    }
  })
}

const store = () => useGuidedScene.getState()
const calls = (channel: string) => invokeMock.mock.calls.filter((c) => c[0] === channel)

describe('S4 scene store actions', () => {
  beforeEach(async () => {
    invokeMock.mockReset()
    fakeMain({})
    await store().init()
    invokeMock.mockReset()
    toastMock.error.mockClear()
    store().enter(null)
  })

  async function openScene(v: GuidedSceneView, answers: Record<string, (...args: unknown[]) => unknown> = {}) {
    fakeMain({ s1: v }, answers)
    store().enter(FOLDER)
    await store().openScene('s1')
  }

  it('Reopen sends the approval id and the file hash the screen showed, and takes the fresh view', async () => {
    const reopened = mk({ step: 'review', reopened: true, rev: 6 })
    await openScene(mk(), { 'guided:reopen': () => ok(reopened) })
    await store().reopen()
    expect(calls('guided:reopen')[0][1]).toEqual({ folder: FOLDER, sceneId: 's1', approvalId: 'a1', fileHash: 'fh' })
    expect(store().view?.index?.reopened).toBeTruthy()
    expect(store().view?.index?.step).toBe('review')
  })

  it('a stale Reopen shows the refusal and keeps the fresh view', async () => {
    const fresh = mk({ rev: 8, fileHash: 'other' })
    await openScene(mk(), { 'guided:reopen': () => ({ ok: false, reason: 'stale', message: 'The scene was changed on another screen. It has been reloaded.', view: fresh }) })
    await store().reopen()
    expect(store().banner?.text).toContain('changed on another screen')
    expect(store().view?.file.hash).toBe('other')
  })

  it('Cancel reopen sends the approval it was reopened from', async () => {
    await openScene(mk({ step: 'review', reopened: true }), { 'guided:cancelReopen': () => ok(mk({ rev: 7 })) })
    await store().cancelReopen()
    expect(calls('guided:cancelReopen')[0][1]).toEqual({ folder: FOLDER, sceneId: 's1', approvalId: 'a1' })
    expect(store().view?.index?.reopened).toBeUndefined()
  })

  it('Cancel reopen does nothing on a scene that is not reopened', async () => {
    await openScene(mk())
    await store().cancelReopen()
    expect(calls('guided:cancelReopen')).toHaveLength(0)
  })

  it('Update continuity sends the shown hash; unsaved Editor edits are refused once, as a banner with Open in the Editor', async () => {
    const changed = mk({ fileHash: 'new', words: 12 })
    await openScene(changed, { 'guided:updateContinuity': () => ({ ok: false, reason: 'conflict', cause: 'journal', message: 'The scene has unsaved edits in the Editor. Save or discard them first.', view: changed, canForce: false }) })
    await store().updateContinuity()
    expect(calls('guided:updateContinuity')[0][1]).toEqual({ folder: FOLDER, sceneId: 's1', approvalId: 'a1', fileHash: 'new' })
    expect(store().conflict).toBeNull()
    expect(store().banner).toMatchObject({ text: 'The scene has unsaved edits in the Editor. Save or discard them first.', action: 'openInEditor' })
  })

  it('an emptied file is refused once, as a banner with Open in the Editor', async () => {
    const changed = mk({ fileHash: 'new', words: 0 })
    await openScene(changed, { 'guided:updateContinuity': () => ({ ok: false, reason: 'stale', message: 'The scene file is empty, so there is no text to approve. Reopen the scene to approve a version again.', view: changed }) })
    await store().updateContinuity()
    expect(store().conflict).toBeNull()
    expect(store().banner).toMatchObject({ action: 'openInEditor' })
  })

  it('a real hash conflict shows the conflict panel only (reading the scene again helps)', async () => {
    const changed = mk({ fileHash: 'new', words: 12 })
    await openScene(changed, { 'guided:updateContinuity': () => ({ ok: false, reason: 'conflict', cause: 'file', message: 'The scene file changed.', view: changed, canForce: false }) })
    await store().updateContinuity()
    expect(store().conflict).toMatchObject({ action: 'update', cause: 'file', canForce: false })
    expect(store().banner).toBeNull()
  })

  it('a late Update continuity answer does not reach the scene now open', async () => {
    let release: (r: unknown) => void = () => undefined
    await openScene(mk({ fileHash: 'new' }), { 'guided:updateContinuity': () => new Promise((resolve) => (release = resolve)) })
    const pending = store().updateContinuity()
    fakeMain({ s2: mk({ sceneId: 's2' }) })
    await store().openScene('s2')
    release({ ok: false, reason: 'conflict', cause: 'size', message: 'too long', view: mk(), canForce: false })
    await pending
    expect(store().open?.sceneId).toBe('s2')
    expect(store().conflict).toBeNull()
  })

  it('Check sends the active version and its text hash', async () => {
    await openScene(mk({ step: 'review', reopened: true }), { 'guided:sceneJob': () => ok(mk({ step: 'review', reopened: true, rev: 9 })) })
    await store().checkScene()
    expect(calls('guided:sceneJob')[0][1]).toMatchObject({ folder: FOLDER, sceneId: 's1', kind: 'check', versionId: V, textHash: 'hash-v1' })
  })

  it('Fix sends the note as a part change with the finding key, and marks Fix waiting', async () => {
    let release: (r: unknown) => void = () => undefined
    await openScene(mk({ step: 'review', reopened: true, check: true }), { 'guided:sceneJob': () => new Promise((resolve) => (release = resolve)) })
    const id = fixNoteId(V, 'k-key')
    store().setTyped('fixNote', id, 'Make the door blue.')
    const pending = store().askFix(V, 'k-key', 'part', { from: 3, to: 20 })
    await vi.waitFor(() => expect(calls('guided:sceneJob')).toHaveLength(1))
    const req = calls('guided:sceneJob')[0][1] as Record<string, unknown>
    expect(req).toMatchObject({ kind: 'change', versionId: V, textHash: 'hash-v1', scope: 'part', note: 'Make the door blue.', range: { from: 3, to: 20 }, findingKey: 'k-key' })
    release(ok(mk({ step: 'review', reopened: true, check: true, rev: 9 })))
    await pending
  })

  it('a refused Fix keeps the typed note with its conflict choice and clears Fix waiting', async () => {
    const v1 = mk({ step: 'review', reopened: true, rev: 5, check: true })
    const v2 = mk({ step: 'review', reopened: true, rev: 6, check: true })
    await openScene(v1, { 'guided:sceneJob': () => ({ ok: false, reason: 'stale', message: 'stale', view: v2 }) })
    const id = fixNoteId(V, 'k-key')
    store().setTyped('fixNote', id, 'Make the door blue.')
    await store().askFix(V, 'k-key', 'part', { from: 3, to: 20 })
    expect(store().typedState('fixNote', id)).toMatchObject({ text: 'Make the door blue.', conflict: true })
  })

  it('shows the warnings of a refused result, and a busy refusal as a normal warning with its Try again', async () => {
    const msg = 'Continuity for this scene could not be finished: the model did not answer. Try again.'
    await openScene(mk(), { 'guided:reopen': () => ({ ok: false, reason: 'busy', message: msg, warnings: ['An item was left as it was.'] }) })
    toastMock.warning.mockClear()
    await store().reopen()
    expect(store().banner).toEqual({ tone: 'warn', text: msg })
    expect(toastMock.warning).toHaveBeenCalledWith('An item was left as it was.')
    // The scene is still approved and Reopen is still offered, so Try again is the same button.
    expect(store().view?.index?.step).toBe('approved')
  })

  it('Update continuity from Story finished uses the list row without reading the scene, and falls back when the row lacks the fields', async () => {
    fakeMain({}, { 'guided:updateContinuity': () => ok(mk()) })
    store().enter(FOLDER)
    const row = { sceneId: 's1', step: 'approved', damaged: null, started: true, words: 3, approved: { at: 't', fileHash: 'fh' }, changedSinceApproval: true, continuity: null, rev: 5, continuityRev: 1, approvalId: 'a7', fileHash: 'newhash' }
    useGuidedScene.setState({ list: { scenes: { s1: row }, next: null, finished: true } as never })
    expect(await store().updateSceneContinuity('s1')).toBeNull()
    expect(calls('guided:scene')).toHaveLength(0)
    expect(calls('guided:updateContinuity')[0][1]).toEqual({ folder: FOLDER, sceneId: 's1', approvalId: 'a7', fileHash: 'newhash' })

    invokeMock.mockClear()
    fakeMain({ s1: mk({ fileHash: 'filehash', words: 9 }) }, { 'guided:updateContinuity': () => ok(mk()) })
    const old = { ...row } as Record<string, unknown>
    delete old.approvalId
    delete old.fileHash
    useGuidedScene.setState({ list: { scenes: { s1: old }, next: null, finished: true } as never })
    expect(await store().updateSceneContinuity('s1')).toBeNull()
    expect(calls('guided:scene')).toHaveLength(1)
    expect(calls('guided:updateContinuity')[0][1]).toEqual({ folder: FOLDER, sceneId: 's1', approvalId: 'a1', fileHash: 'filehash' })
  })

  it('a scene-changed event keeps the written-before lines the list gave the row', async () => {
    await openScene(mk())
    const line = { sceneId: 's3', label: 'Written before Chapter 1, Scene 1 was approved again.' }
    const base = { sceneId: 's1', step: 'approved', damaged: null, started: true, words: 3, approved: null, changedSinceApproval: false, continuity: null, rev: 5, continuityRev: 1 }
    useGuidedScene.setState({ list: { scenes: { s1: { ...base, writtenBefore: [line] } }, next: null, finished: false } as never })
    listeners['guided:sceneChanged']({ folder: FOLDER, sceneId: 's1', summary: { ...base, rev: 6 } } as never)
    expect(store().list?.scenes.s1.rev).toBe(6)
    expect(store().list?.scenes.s1.writtenBefore).toEqual([line])
  })

  it('a Fix without a note is not sent', async () => {
    await openScene(mk({ step: 'review', reopened: true }))
    await store().askFix(V, 'k-key', 'whole')
    expect(calls('guided:sceneJob')).toHaveLength(0)
  })

  it('reads a superseded record once, and drops the answer after the scene is left', async () => {
    const record = { approvalId: 'a0', items: [], steps: {} }
    await openScene(mk(), { 'guided:supersededRecord': () => ({ record, damaged: null }) })
    await store().loadSuperseded('a0')
    expect(calls('guided:supersededRecord')[0].slice(1)).toEqual([FOLDER, 's1', 'a0'])
    expect(store().superseded.a0).toEqual({ record, damaged: null })
    await store().loadSuperseded('a0')
    expect(calls('guided:supersededRecord')).toHaveLength(1)

    let release: (r: unknown) => void = () => undefined
    await openScene(mk(), { 'guided:supersededRecord': () => new Promise((resolve) => (release = resolve)) })
    const pending = store().loadSuperseded('a9')
    expect(store().superseded.a9).toBe('loading')
    store().closeScene()
    release({ record, damaged: null })
    await pending
    expect(store().superseded.a9).toBeUndefined()
  })

  it('shows a damaged superseded record as its sentence', async () => {
    await openScene(mk(), { 'guided:supersededRecord': () => ({ record: null, damaged: 'This record is damaged.' }) })
    await store().loadSuperseded('a0')
    expect(store().superseded.a0).toEqual({ record: null, damaged: 'This record is damaged.' })
  })
})

describe('S3 fixes found while building S4', () => {
  const open = { folder: FOLDER, sceneId: 's1' }

  it('accepts a fresh view whose new continuity record starts again at rev 0', () => {
    const shown = mk({ rev: 5, continuityRev: 4 })
    // Approve after Reopen: the index rev went up, the new record restarts at 0.
    expect(acceptView(open, shown, mk({ rev: 6, continuityRev: 0 }))).toBe(true)
    // Same index rev: continuity's own rev still orders the two.
    expect(acceptView(open, shown, mk({ rev: 5, continuityRev: 3 }))).toBe(false)
    expect(acceptView(open, shown, mk({ rev: 5, continuityRev: 4 }))).toBe(true)
    // A lower index rev is old whatever its continuity says.
    expect(acceptView(open, shown, mk({ rev: 4, continuityRev: 9 }))).toBe(false)
  })

  it('follows a scene change with a higher index rev even when its continuity rev is lower', () => {
    const shown = mk({ rev: 5, continuityRev: 4 })
    const row = { sceneId: 's1', step: 'approved', damaged: null, started: true, words: 1, approved: null, changedSinceApproval: false, continuity: null, rev: 5, continuityRev: 4 }
    const change = (rev: number, continuityRev: number) => ({ folder: FOLDER, sceneId: 's1', summary: { ...row, rev, continuityRev } as never })
    expect(sceneChangeAction(open, shown, row as never, change(6, 0))).toEqual({ row: 'set', reload: true })
    expect(sceneChangeAction(open, shown, row as never, change(5, 3))).toEqual({ row: 'ignore', reload: false })
    expect(sceneChangeAction(open, shown, row as never, change(4, 9))).toEqual({ row: 'ignore', reload: false })
  })

  it('keeps the text typed in answer boxes 6 to 8', () => {
    const sheet = emptySheet(8)
    sheet.boxes[5].text = 'sixth'
    sheet.boxes[7].text = 'eighth'
    const json = serializeSheet(sheet)
    expect(storedBoxCount(json)).toBe(8)
    const back = parseStoredSheet(json)
    expect(back.boxes).toHaveLength(8)
    expect(back.boxes[5].text).toBe('sixth')
    expect(back.boxes[7].text).toBe('eighth')
    expect(storedBoxCount('not json')).toBe(0)
  })

  it('lists typed boxes 6 to 8 as Not sent text', async () => {
    invokeMock.mockReset()
    fakeMain({ s1: mk() })
    await store().init()
    store().enter(FOLDER)
    await store().openScene('s1')
    const sheet = emptySheet(8)
    sheet.boxes[6].text = 'seventh answer'
    store().setTyped('answers', 'r1', serializeSheet(sheet))
    expect(store().unsentLabels()).toHaveLength(1)
  })
})
