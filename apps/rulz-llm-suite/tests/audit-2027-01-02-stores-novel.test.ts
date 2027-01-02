/// <reference lib="dom" />
// The Writing page's store (stores/novel.ts) with a fake window API: late answers, deletes and proposals.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelProjectState } from '@shared/novel'
import { defaultProject } from '@shared/novelPrompts'
import { gateFake, type GateFake } from './helpers/gateFake'

const h = vi.hoisted(() => ({ toast: { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() } }))
vi.mock('sonner', () => ({ toast: h.toast }))

const A = 'C:\\novels\\a'
const B = 'C:\\novels\\b'
const S1 = 'manuscript/s1.md'

const scene = (id: string) => ({ id, title: id, file: `${id}.md`, beats: 'Beats.', summary: '', summaryOf: '', status: 'beats' as const, pov: null, present: [] as string[], sticky: [] as string[], targetWords: null })

function projectState(folder: string, title: string, sceneIds = ['s1', 's2']): NovelProjectState {
  return {
    folder,
    project: defaultProject(title),
    outline: { format: 1, chapters: [{ id: 'c1', title: `${title} one`, act: '', summary: '', summaryOf: '', scenes: sceneIds.map(scene) }] },
    bible: [],
    style: { path: 'style.md', text: '', hash: 'hs', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null },
    words: Object.fromEntries(sceneIds.map((id) => [`manuscript/${id}.md`, 3])),
    missing: [],
    orphans: [],
    blocked: null,
    state: { facts: [], invalid: [], problem: null, canReset: false },
    dismissed: {},
    checksProblem: null
  }
}

describe('Writing store: history, versions and files on disk', () => {
  let calls: { channel: string; args: unknown[] }[]
  let answers: Record<string, (...args: unknown[]) => unknown>
  let lock: GateFake
  const listeners = new Map<string, ((p: unknown) => void)[]>()
  const emit = (ch: string, p: unknown): void => (listeners.get(ch) ?? []).forEach((f) => f(p))

  const load = async () => {
    vi.resetModules()
    const { useNovel } = await import('../src/renderer/src/stores/novel')
    await useNovel.getState().init()
    await useNovel.getState().openProject(A)
    return useNovel
  }

  beforeEach(() => {
    vi.useFakeTimers()
    vi.clearAllMocks()
    calls = []
    listeners.clear()
    answers = {}
    lock = gateFake()
    const invoke = async (channel: string, ...args: unknown[]): Promise<unknown> => {
      calls.push({ channel, args })
      const g = lock.handle(channel, args)
      if (g) return g.value
      if (answers[channel]) return answers[channel](...args)
      if (channel === 'novel:openProject') return args[0] === B ? projectState(B, 'B') : projectState(A, 'A')
      if (channel === 'novel:readFile') return { path: args[1], text: 'Some text.', hash: 'h1', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null }
      if (channel === 'novel:saveFile') return { ok: true, hash: 'h2' }
      if (channel === 'novel:outlinePatch') return projectState(A, 'A')
      return undefined
    }
    vi.stubGlobal('window', { rulz: { invoke, on: (ch: string, fn: (p: unknown) => void) => { listeners.set(ch, [...(listeners.get(ch) ?? []), fn]); return () => undefined } }, addEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) })
    vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('restoring from the history first keeps the text typed since the last save', async () => {
    const useNovel = await load()
    await useNovel.getState().selectScene('s1')
    answers['novel:readSnapshot'] = () => 'Old version.'
    useNovel.getState().edit(S1, 'Some text. A new paragraph just typed.')
    await useNovel.getState().restoreSnapshot(S1, 'snap')
    const written = calls.filter((c) => c.channel === 'novel:saveFile').map((c) => (c.args[0] as { text: string }).text)
    expect(written.at(-1)).toBe('Old version.')
    expect(written).toContain('Some text. A new paragraph just typed.')
  })

  it('the text of version 1 does not come back as the text of version 2', async () => {
    const useNovel = await load()
    const { registerEditor } = await import('../src/renderer/src/stores/novel')
    const { useModels } = await import('../src/renderer/src/stores/models')
    useModels.setState({
      models: [{ id: 'm1', name: 'M' }],
      instances: [{ instanceId: 'i', modelId: 'm1', modelName: 'M', status: 'ready', progress: 1, contextLength: 32768, adapters: [], config: {} }],
      activeModelId: 'm1'
    } as never)
    answers['chat:countTokens'] = () => 100
    answers['chat:countText'] = () => 10
    await useNovel.getState().selectScene('s1')
    registerEditor(S1, { selection: () => ({ from: 10, to: 10 }) } as never)
    const run = useNovel.getState().runAction({ action: 'continue', alternatives: 2 })
    const reqs = (): string[] => calls.filter((c) => c.channel === 'chat:start').map((c) => (c.args[0] as { requestId: string }).requestId)
    await vi.waitFor(() => expect(reqs()).toHaveLength(1))
    emit('chat:event', { type: 'delta', requestId: reqs()[0], content: 'FIRST VERSION' })
    emit('chat:event', { type: 'done', requestId: reqs()[0], stats: { stopReason: 'stop' } })
    for (let i = 0; i < 20 && reqs().length < 2; i++) await vi.advanceTimersByTimeAsync(1)
    expect(reqs()).toHaveLength(2)
    expect(useNovel.getState().gen).toMatchObject({ alt: 2, phase: 'waiting', text: '' })
    await vi.advanceTimersByTimeAsync(300)
    const gen = useNovel.getState().gen
    useNovel.getState().stop()
    emit('chat:event', { type: 'done', requestId: reqs()[1], stats: { stopReason: 'stopped' } })
    await run
    expect(gen).toMatchObject({ alt: 2, phase: 'waiting', text: '' })
  })

  it('"Changed on disk" goes away when the deleted file is back with the same text', async () => {
    const useNovel = await load()
    await useNovel.getState().selectScene('s1')
    emit('novel:changed', { kind: 'deleted', folder: A, path: S1 })
    await vi.advanceTimersByTimeAsync(10)
    expect(useNovel.getState().buffers[S1].changedOnDisk).toBe(true)
    emit('novel:changed', { kind: 'text', folder: A, path: S1, hash: 'h1' })
    await vi.advanceTimersByTimeAsync(5000)
    expect(useNovel.getState().buffers[S1].changedOnDisk).toBe(false)
  })

  it('nothing is restored when the text as it is now cannot be saved', async () => {
    const useNovel = await load()
    await useNovel.getState().selectScene('s1')
    answers['novel:readSnapshot'] = () => 'Old version.'
    answers['novel:saveFile'] = () => ({ ok: false, reason: 'error', error: 'disk full' })
    useNovel.getState().edit(S1, 'Just typed.')
    await useNovel.getState().restoreSnapshot(S1, 'snap')
    expect(useNovel.getState().buffers[S1].text).toBe('Just typed.')
    expect(h.toast.error).toHaveBeenCalledWith('The text as it is now could not be saved, so nothing was restored.')
  })

  it('the warning stays while the file on disk is another one', async () => {
    const useNovel = await load()
    await useNovel.getState().selectScene('s1')
    useNovel.getState().edit(S1, 'Just typed.')
    answers['novel:saveFile'] = () => new Promise(() => undefined)
    answers['novel:readFile'] = (_f, path) => ({ path, text: 'Other.', hash: 'h9', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
    emit('novel:changed', { kind: 'text', folder: A, path: S1, hash: 'h9' })
    await vi.advanceTimersByTimeAsync(10)
    expect(useNovel.getState().buffers[S1].changedOnDisk).toBe(true)
  })

  it('a closing window names the scene that is neither saved nor in the journal', async () => {
    const useNovel = await load()
    await useNovel.getState().selectScene('s1')
    useNovel.getState().edit(S1, 'Just typed.')
    answers['novel:journal'] = () => Promise.reject(new Error('disk full'))
    answers['novel:saveFile'] = () => ({ ok: false, reason: 'error', error: 'disk full' })
    emit('novel:flush', undefined)
    await vi.advanceTimersByTimeAsync(3000)
    expect(calls.filter((c) => c.channel === 'novel:flushDone').map((c) => c.args)).toEqual([[['s1']]])
  })

  for (const missing of [false, true])
    it(missing ? 'a scene before this one without a file is skipped' : 'a scene before this one that cannot be read is not replaced by an earlier one', async () => {
      const three = { ...projectState(A, 'A', ['s1', 's2', 's3']), missing: missing ? ['manuscript/s2.md'] : [] }
      answers['novel:openProject'] = () => three
      answers['novel:readFile'] = (_f, path) => {
        if (path === 'manuscript/s2.md') throw new Error('EBUSY')
        return { path, text: path === S1 ? 'TEXT OF SCENE ONE' : '', hash: 'h1', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null }
      }
      const useNovel = await load()
      const { registerEditor } = await import('../src/renderer/src/stores/novel')
      const { useModels } = await import('../src/renderer/src/stores/models')
      useModels.setState({
        models: [{ id: 'm1', name: 'M' }],
        instances: [{ instanceId: 'i', modelId: 'm1', modelName: 'M', status: 'ready', progress: 1, contextLength: 32768, adapters: [], config: {} }],
        activeModelId: 'm1'
      } as never)
      answers['chat:countTokens'] = () => 100
      answers['chat:countText'] = () => 10
      await useNovel.getState().selectScene('s3')
      registerEditor('manuscript/s3.md', { selection: () => ({ from: 0, to: 0 }) } as never)
      const run = useNovel.getState().runAction({ action: 'draftScene' })
      const reqs = (): { requestId: string; messages: unknown }[] => calls.filter((c) => c.channel === 'chat:start').map((c) => c.args[0] as never)
      for (let i = 0; i < 50 && !reqs().length; i++) await vi.advanceTimersByTimeAsync(1)
      emit('chat:event', { type: 'done', requestId: reqs()[0].requestId, stats: { stopReason: 'stop' } })
      await run
      expect(JSON.stringify(reqs()[0].messages).includes('TEXT OF SCENE ONE')).toBe(missing)
      expect(h.toast.warning).toHaveBeenCalledTimes(missing ? 0 : 1)
    })
})
