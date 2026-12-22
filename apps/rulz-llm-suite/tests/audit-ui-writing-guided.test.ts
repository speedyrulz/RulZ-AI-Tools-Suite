/// <reference lib="dom" />
// The guided wizards' store (stores/guided.ts) with a fake main: AI help across a first Save, and New project.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_GUIDED_SETUP, type GuidedJob } from '../src/shared/guided'

const invokeMock = vi.fn(async (_channel: string, ..._args: unknown[]) => undefined as unknown)
const listeners: Record<string, (payload: never) => void> = {}
const novelFake = vi.hoisted(() => ({ createProject: vi.fn(async (_title: string) => false) }))

vi.mock('sonner', () => ({ toast: { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() } }))
vi.mock('../src/renderer/src/lib/aiBusy', () => ({ aiBusyReason: () => null, aiBusy: () => false }))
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
  const state = { folder: 'C:/books/ferry', project: { title: 'Ferry', povTense: '' }, bible: [], style: { text: '', hash: '' }, outline: { format: 1, chapters: [] }, words: {}, blocked: null }
  return {
    useNovel: create(() => ({ folder: 'C:/books/ferry' as string | null, state: state as unknown, reloadState: async () => undefined, createProject: novelFake.createProject })),
    flushAll: async () => ({ ok: true, failed: [] })
  }
})

import { useGuided } from '../src/renderer/src/stores/guided'

const FOLDER = 'C:/books/ferry'
let story: unknown

const job = (status: GuidedJob['status'], extra: Partial<GuidedJob> = {}): GuidedJob => ({ id: 'j1', folder: FOLDER, kind: 'fill', template: 'character', fieldId: null, status, text: '', result: null, error: null, warnings: [], startedAt: 1, endedAt: null, ...extra })

beforeEach(async () => {
  story = { format: 1, rev: 1, createdAt: '2026-12-11T10:00:00.000Z', setup: { ...DEFAULT_GUIDED_SETUP } }
  invokeMock.mockReset()
  invokeMock.mockImplementation(async (channel: string) => {
    if (channel === 'guided:get') return { story, damaged: null, docs: [] }
    if (channel === 'guided:jobs' || channel === 'guided:planJobs') return []
    if (channel === 'guided:assist') return job('queued')
    if (channel === 'guided:saveDoc') return { ok: true, hash: 'h1', entryId: 'mara', rev: null }
    if (channel === 'novel:readFile') return { path: '', text: '', hash: '', meta: {}, readOnly: false, journal: null }
    if (channel === 'guided:start') return story
    return undefined
  })
  novelFake.createProject.mockClear()
  await useGuided.getState().init()
  useGuided.getState().enter(null)
  useGuided.getState().enter(FOLDER)
  await vi.waitFor(() => expect(useGuided.getState().loaded).toBe(true))
})

describe('stores/guided', () => {
  it('the suggestions of a running Fill reach a new entry that was saved meanwhile', async () => {
    const g = useGuided.getState()
    g.openNew('character', { name: 'Mara', line: 'A ferry pilot.' })
    const key = Object.keys(useGuided.getState().drafts)[0]
    await g.assist(key, 'fill')
    expect(await g.save(key)).toBe(true)
    expect(useGuided.getState().drafts['entry:mara']).toBeDefined()
    listeners['guided:job'](job('done', { result: { values: { role: 'Rival' } }, endedAt: 2 }) as never)
    const d = useGuided.getState().drafts['entry:mara']
    expect(d.aids.suggestions).toEqual({ role: 'Rival' })
    expect(d.jobId).toBeNull()
  })

  it('an AI help call that answers after the save of a new entry finds the entry', async () => {
    const g = useGuided.getState()
    g.openNew('character', { name: 'Mara', line: 'A ferry pilot.' })
    const key = Object.keys(useGuided.getState().drafts)[0]
    const base = invokeMock.getMockImplementation()!
    let release: (j: GuidedJob) => void = () => undefined
    invokeMock.mockImplementation((channel: string, ...args: unknown[]) => (channel === 'guided:assist' ? new Promise((r) => (release = r as typeof release)) : base(channel, ...args)))
    const helped = g.assist(key, 'fill')
    expect(await g.save(key)).toBe(true)
    release(job('queued'))
    await helped
    expect(useGuided.getState().drafts['entry:mara'].jobId).toBe('j1')
    listeners['guided:job'](job('done', { result: { values: { role: 'Rival' } }, endedAt: 2 }) as never)
    expect(useGuided.getState().drafts['entry:mara'].aids.suggestions).toEqual({ role: 'Rival' })
  })

  it('New project does not turn the open project into a guided story when that one could not be closed', async () => {
    // Its unsaved text could not be kept, so useNovel.createProject answers false with the old project still open.
    story = null
    await useGuided.getState().refresh()
    invokeMock.mockClear()
    await useGuided.getState().createProject('The new one', 'guided')
    expect(novelFake.createProject).toHaveBeenCalledWith('The new one')
    expect(invokeMock.mock.calls.filter((c) => c[0] === 'guided:start')).toEqual([])
  })
})
