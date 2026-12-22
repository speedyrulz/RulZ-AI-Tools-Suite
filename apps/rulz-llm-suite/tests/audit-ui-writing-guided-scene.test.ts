/// <reference lib="dom" />
// The scene loop's store (stores/guidedScene.ts) with a fake main: typed text on a stale answer, and version texts.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GuidedSceneView } from '../src/shared/guidedScene'

const invokeMock = vi.fn(async (_channel: string, ..._args: unknown[]) => undefined as unknown)

vi.mock('sonner', () => ({ toast: { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() } }))
vi.mock('../src/renderer/src/lib/api', () => ({
  invoke: (channel: string, ...args: unknown[]) => invokeMock(channel, ...args),
  on: () => () => undefined,
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))
vi.mock('../src/renderer/src/stores/novel', async () => {
  const { create } = await import('zustand')
  return { useNovel: create(() => ({ folder: 'C:/books/ferry' as string | null, state: null as unknown, reloadState: async () => undefined })) }
})

import { useGuidedScene } from '../src/renderer/src/stores/guidedScene'

const FOLDER = 'C:/books/ferry'
const PLAN = { beats: ['a', 'b', 'c'], pov: null, present: [], missingPov: null, missingPresent: [], where: '', mood: '', mustInclude: [], avoid: [], targetWords: 1200, ending: '' }

function view(rev: number, step: string, over: { planId?: string; versionId?: string } = {}): GuidedSceneView {
  const { planId = null, versionId = null } = over
  return {
    folder: FOLDER,
    sceneId: 's1',
    chapterId: 'c1',
    index: {
      format: 1,
      rev,
      sceneId: 's1',
      createdAt: 't',
      step,
      rounds: [{ id: 'r1', at: 't', submitted: true }],
      plans: planId ? [{ id: planId, at: 't', from: 'ai' }] : [],
      activePlan: planId,
      planSaved: null,
      versions: versionId ? [{ id: versionId, from: 'draft', parent: null, planId: null, note: '', modelId: null, at: 't', finish: 'done', words: 2, textHash: 'h', beats: null }] : [],
      activeVersion: versionId,
      fileBase: null,
      approving: null,
      approved: null
    },
    damaged: null,
    rounds: [],
    plan: planId ? { id: planId, at: 't', from: 'ai', jobId: null, modelId: null, roundIds: ['r1'], note: '', plan: PLAN, basis: [], warnings: [] } : null,
    change: null,
    continuity: null,
    damagedParts: [],
    staleBasis: [],
    file: { hash: 'fh', words: 0, journal: false },
    job: null
  } as unknown as GuidedSceneView
}

const store = () => useGuidedScene.getState()

function fakeMain(v: GuidedSceneView, answers: Record<string, () => unknown>): void {
  invokeMock.mockImplementation(async (channel: string) => {
    if (answers[channel]) return answers[channel]()
    if (channel === 'guided:scenes') return { scenes: {}, next: null, finished: false }
    if (channel === 'guided:scene') return v
    if (channel === 'guided:sceneJobs') return []
    return undefined
  })
}

describe('stores/guidedScene', () => {
  beforeEach(async () => {
    fakeMain(view(1, 'plan'), {})
    await store().init()
    store().enter(null)
    store().enter(FOLDER)
  })

  it('a note typed for a plan that was replaced on another screen is shown as Not sent when the send is refused as stale', async () => {
    fakeMain(view(1, 'plan', { planId: 'p1' }), {
      'guided:sceneJob': () => ({ ok: false, reason: 'stale', message: 'This scene was changed on another screen.', view: view(2, 'plan', { planId: 'p2' }) })
    })
    await store().openScene('s1')
    store().setTyped('planNote', 'p1', 'Make the stranger lie.')
    await store().changePlan()
    expect(store().view?.index?.activePlan).toBe('p2')
    expect(store().orphans.map((o) => o.text).join('\n')).toContain('Make the stranger lie.')
  })

  it('a note that was sent leaves nothing under Not sent, also when a newer view arrives before the answer', async () => {
    fakeMain(view(1, 'plan', { planId: 'p1' }), {})
    await store().openScene('s1')
    store().setTyped('planNote', 'p1', 'Make the stranger lie.')
    let release: (r: unknown) => void = () => undefined
    const next = view(2, 'plan', { planId: 'p2' })
    fakeMain(next, { 'guided:sceneJob': () => new Promise((r) => (release = r)) })
    const sent = store().changePlan()
    await store().reload()
    expect(store().view?.index?.activePlan).toBe('p2')
    release({ ok: true, view: next, job: null, warnings: [] })
    await sent
    expect(store().orphans).toEqual([])
  })

  it('a note whose send fails after its plan was replaced is shown as Not sent', async () => {
    fakeMain(view(1, 'plan', { planId: 'p1' }), {})
    await store().openScene('s1')
    store().setTyped('planNote', 'p1', 'Make the stranger lie.')
    let fail: (e: Error) => void = () => undefined
    fakeMain(view(2, 'plan', { planId: 'p2' }), { 'guided:sceneJob': () => new Promise((_r, j) => (fail = j)) })
    const sent = store().changePlan()
    await store().reload()
    fail(new Error('No answer.'))
    await sent
    expect(store().orphans.map((o) => o.text)).toEqual(['Make the stranger lie.'])
  })

  it('a version that could not be read is not offered as an empty text, and is read again with the next view', async () => {
    fakeMain(view(1, 'review', { versionId: 'v1' }), {
      'guided:versionText': () => {
        throw new Error('The drive is gone.')
      }
    })
    await store().openScene('s1')
    await vi.waitFor(() => expect(store().banner?.text).toContain('could not be read'))
    store().beginVersionEdit()
    expect(store().typedState('versionEdit', 'v1').dirty).toBe(false)
    fakeMain(view(2, 'review', { versionId: 'v1' }), { 'guided:versionText': () => ({ text: 'One.', from: 0, length: 4, live: false, textHash: 'h' }) })
    await store().reload()
    await vi.waitFor(() => expect(store().text.text).toBe('One.'))
  })

  it('versionText waits for the text of the active version instead of answering with an empty one', async () => {
    fakeMain(view(1, 'review', { versionId: 'v1' }), {
      'guided:versionText': () => new Promise((r) => setTimeout(() => r({ text: 'One.\n\nTwo.', from: 0, length: 10, live: false, textHash: 'h' }), 5))
    })
    await store().openScene('s1')
    // What Changes to review and Compare ask for as soon as the scene shows.
    expect(await store().versionText('v1')).toBe('One.\n\nTwo.')
  })
})
