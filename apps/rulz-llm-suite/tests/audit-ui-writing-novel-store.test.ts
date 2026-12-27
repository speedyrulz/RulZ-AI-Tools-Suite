/// <reference lib="dom" />
// The Writing page's store (stores/novel.ts) with a fake window API: late answers, deletes and proposals.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelProjectState } from '@shared/novel'
import { defaultProject } from '@shared/novelPrompts'
import { gateFake, type GateFake } from './helpers/gateFake'

vi.mock('sonner', () => ({ toast: { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() } }))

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

describe('novel store', () => {
  let calls: { channel: string; args: unknown[] }[]
  let answers: Record<string, (...args: unknown[]) => unknown>
  let lock: GateFake

  const load = async () => {
    vi.resetModules()
    const { useNovel } = await import('../src/renderer/src/stores/novel')
    await useNovel.getState().init()
    await useNovel.getState().openProject(A)
    return useNovel
  }
  const count = (channel: string): number => calls.filter((c) => c.channel === channel).length

  beforeEach(() => {
    vi.useFakeTimers()
    calls = []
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
    vi.stubGlobal('window', { rulz: { invoke, on: () => () => undefined }, addEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) })
    vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('an outline answer of the project that was left does not replace the outline of the one now open', async () => {
    const useNovel = await load()
    let release: (st: NovelProjectState) => void = () => undefined
    answers['novel:outlinePatch'] = () => new Promise((r) => (release = r as typeof release))
    const patched = useNovel.getState().setScene('s1', 'title', 'New title')
    await useNovel.getState().openProject(B)
    expect(useNovel.getState().folder).toBe(B)
    release(projectState(A, 'A'))
    await patched
    expect(useNovel.getState().state?.folder).toBe(B)
  })

  it.each(['s2', 'entry'])('a scene that is read slowly does not replace what was clicked after it (%s)', async (then) => {
    const useNovel = await load()
    let release: () => void = () => undefined
    const file = (path: unknown) => ({ path, text: 'Some text.', hash: 'h1', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
    useNovel.setState({ state: projectState(A, 'A', ['s1', 's2', 's3']) })
    answers['novel:readFile'] = (_folder, path) => (path === 'manuscript/s3.md' ? new Promise((r) => (release = () => r(file(path)))) : file(path))
    const slow = useNovel.getState().selectScene('s3')
    await (then === 's2' ? useNovel.getState().selectScene('s2') : useNovel.getState().selectEntry('mara'))
    release()
    await slow
    expect(useNovel.getState().target).toEqual(then === 's2' ? { kind: 'scene', id: 's2' } : { kind: 'entry', id: 'mara' })
    // Its text is not kept for nobody, and the scene still opens when it is clicked again.
    expect(useNovel.getState().buffers['manuscript/s3.md']).toBeUndefined()
    const again = useNovel.getState().selectScene('s3')
    release()
    await again
    expect(useNovel.getState().target).toEqual({ kind: 'scene', id: 's3' })
  })

  it('a double click on a scene opens it with its text', async () => {
    const useNovel = await load()
    useNovel.setState({ state: projectState(A, 'A', ['s1', 's2']) })
    answers['novel:readFile'] = (_folder, path) => ({ path, text: 'Some text.', hash: 'h1', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
    await Promise.all([useNovel.getState().selectScene('s2'), useNovel.getState().selectScene('s2')])
    expect(useNovel.getState().target).toEqual({ kind: 'scene', id: 's2' })
    expect(useNovel.getState().buffers['manuscript/s2.md']?.text).toBe('Some text.')
  })

  it.each(['plan', 'summary'])('Stop while a request is being counted sends nothing (%s)', async (what) => {
    const useNovel = await load()
    const { useModels } = await import('../src/renderer/src/stores/models')
    useModels.setState({
      models: [{ id: 'm1', name: 'M' }],
      instances: [{ instanceId: 'i', modelId: 'm1', modelName: 'M', status: 'ready', progress: 1, contextLength: 32768, adapters: [], config: {} }],
      activeModelId: 'm1'
    } as never)
    let release: () => void = () => undefined
    const counting = new Promise<void>((r) => (release = r))
    answers['chat:countTokens'] = () => counting.then(() => 500)
    const run = what === 'plan' ? useNovel.getState().planChapters(5, '') : useNovel.getState().summarizeScene('s1')
    await vi.waitFor(() => expect(count('chat:countTokens')).toBeGreaterThan(0))
    expect(useNovel.getState().gen?.phase).toBe('preparing')
    useNovel.getState().stop()
    release()
    await vi.waitFor(() => expect(useNovel.getState().gen).toBeNull())
    await run
    expect(count('chat:start')).toBe(0)
    expect(useNovel.getState().proposal).toBeNull()
  })

  it('project settings of the project that was left are not shown in the one now open', async () => {
    const useNovel = await load()
    let release: (p: unknown) => void = () => undefined
    answers['novel:projectPatch'] = () => new Promise((r) => (release = r))
    const patched = useNovel.getState().patchProject({ modelId: 'model-of-a' })
    await useNovel.getState().openProject(B)
    release({ ...defaultProject('A'), modelId: 'model-of-a' })
    await patched
    expect(useNovel.getState().state?.project.title).toBe('B')
    expect(useNovel.getState().state?.project.modelId).toBeNull()
  })

  it('an entry made in the project that was left is not added to the one now open', async () => {
    const useNovel = await load()
    let release: (e: unknown) => void = () => undefined
    answers['novel:createEntry'] = () => new Promise((r) => (release = r))
    const made = useNovel.getState().createEntry('Mara', 'character')
    await useNovel.getState().openProject(B)
    release({ id: 'mara', name: 'Mara', kind: 'character', aliases: [], triggers: [], priority: 50, always: false, body: '', problems: [] })
    await made
    expect(useNovel.getState().state?.bible).toEqual([])
    expect(useNovel.getState().target).toEqual({ kind: 'scene', id: 's1' })
  })

  it('createProject says when nothing was created because the open project stays open', async () => {
    const useNovel = await load()
    answers['novel:createProject'] = () => projectState(B, 'B')
    answers['novel:saveFile'] = answers['novel:journal'] = () => {
      throw new Error('The disk is full.')
    }
    useNovel.getState().edit(S1, 'Precious.')
    expect(await useNovel.getState().createProject('B')).toBe(false)
    expect(useNovel.getState().folder).toBe(A)
    delete answers['novel:saveFile']
    expect(await useNovel.getState().createProject('B')).toBe(true)
    expect(useNovel.getState().folder).toBe(B)
  })

  it('deleting the scene of a pending change ends that change', async () => {
    const useNovel = await load()
    const b = useNovel.getState().buffers[S1]
    useNovel.setState({
      pending: { id: 'p', recId: '00000000000000aa', viewed: [0], path: S1, sceneId: 's1', action: 'continue', label: 'Continue', baseText: b.text, baseHash: b.baseHash, version: b.version, alts: [{ text: `${b.text}\n\nNew.`, generated: 'New.', seed: 1 }], active: 0, newSticky: [], again: { action: 'continue', note: '', selection: null, cursor: 0, count: 1 } }
    })
    answers['novel:deleteScene'] = () => projectState(A, 'A', ['s2'])
    await useNovel.getState().deleteScene('s1')
    expect(useNovel.getState().buffers[S1]).toBeUndefined()
    expect(useNovel.getState().pending).toBeNull()
  })

  it('accepting a planned chapter list twice while it is being saved adds it once', async () => {
    const useNovel = await load()
    let release: (st: NovelProjectState) => void = () => undefined
    answers['novel:outlinePatch'] = () => new Promise((r) => (release = r as typeof release))
    useNovel.setState({ proposal: { id: 'x', kind: 'chapters', targetId: null, title: 'Plan', status: 'ready', raw: '', error: null, summaryOf: '', again: { count: 1, note: '' }, chapters: { chapters: [{ title: 'Two', act: '', summary: '' }] } } })
    const first = useNovel.getState().acceptProposal()
    const second = useNovel.getState().acceptProposal()
    expect(count('novel:outlinePatch')).toBe(1)
    release(projectState(A, 'A'))
    await Promise.all([first, second])
  })

  it('Summarize all that could not start its first scene leaves no queue behind', async () => {
    const useNovel = await load()
    // The first scene has an edit that cannot be saved, so nothing is summarized.
    useNovel.getState().edit(S1, 'Changed.')
    answers['novel:saveFile'] = () => {
      throw new Error('The disk is full.')
    }
    await useNovel.getState().summarizeAll()
    expect(useNovel.getState().proposal).toBeNull()
    expect(useNovel.getState().summarizeQueue).toEqual([])
  })

  it('Summarize all without a model leaves no queue behind', async () => {
    const useNovel = await load()
    await useNovel.getState().summarizeAll()
    expect(useNovel.getState().proposal).toBeNull()
    expect(useNovel.getState().summarizeQueue).toEqual([])
  })

  it('an Accept that could not be saved can be pressed again', async () => {
    const useNovel = await load()
    answers['novel:outlinePatch'] = () => {
      throw new Error('The disk is full.')
    }
    useNovel.setState({ proposal: { id: 'x', kind: 'chapters', targetId: null, title: 'Plan', status: 'ready', raw: '', error: null, summaryOf: '', again: { count: 1, note: '' }, chapters: { chapters: [{ title: 'Two', act: '', summary: '' }] } } })
    await useNovel.getState().acceptProposal()
    expect(useNovel.getState().proposal?.id).toBe('x')
    delete answers['novel:outlinePatch']
    await useNovel.getState().acceptProposal()
    expect(useNovel.getState().proposal).toBeNull()
  })

  it('an edit that could not be saved or kept is tried again after a refused close', async () => {
    const useNovel = await load()
    const fail = (): never => {
      throw new Error('The disk is full.')
    }
    answers['novel:saveFile'] = fail
    answers['novel:journal'] = fail
    useNovel.getState().edit(S1, 'Precious.')
    expect(await useNovel.getState().closeProject()).toBe(false)
    // The disk works again; the author types nothing more.
    delete answers['novel:journal']
    answers['novel:saveFile'] = () => ({ ok: true, hash: 'h2' })
    await vi.advanceTimersByTimeAsync(6000)
    expect(useNovel.getState().buffers[S1]).toMatchObject({ text: 'Precious.', dirty: false })
  })
})
