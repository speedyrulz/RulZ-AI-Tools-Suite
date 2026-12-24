import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelTextFile } from '../src/shared/novel'
import type { WritingJob } from '../src/shared/phone'

// Accepting parts of an AI result, through the real editor, jobs and choices: what is saved, one Undo step, and nothing
// lost when it is refused.

type Call = { channel: string; args: unknown[]; resolve: (v: unknown) => void; reject: (e: Error) => void }
const h = vi.hoisted(() => ({ prefs: {} as Record<string, unknown>, calls: [] as unknown[], listeners: {} as Record<string, (v: unknown) => void>, toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('sonner', () => ({ toast: h.toast }))
vi.mock('../src/lib/native', () => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown) => (key in h.prefs ? structuredClone(h.prefs[key]) : fallback),
  savePref: async (key: string, value: unknown) => {
    h.prefs[key] = structuredClone(value)
    return true
  }
}))
vi.mock('../src/stores/link', () => ({ currentComputer: () => ({ id: 'pc1' }), useLink: { getState: () => ({ currentId: 'pc1' }) } }))
vi.mock('../src/lib/remote', () => ({
  NotSentError: class extends Error {},
  link: {
    connected: true,
    computerId: 'pc1',
    invoke: (channel: string, ...args: unknown[]) => new Promise((resolve, reject) => h.calls.push({ channel, args, resolve, reject })),
    on: (channel: string, fn: (v: unknown) => void) => {
      h.listeners[channel] = fn
      return () => undefined
    },
    onState: () => () => undefined
  }
}))

const { acceptResult, STALE_MESSAGE, WRONG_SCENE_MESSAGE, NOT_SAVED_MESSAGE, NOTHING_TICKED_MESSAGE, NO_TEXT_MESSAGE, UNCHANGED_MESSAGE } = await import('../src/lib/accept')
const { acceptEnv } = await import('../src/components/ResultParts')
const { resetDraftCache, useScene } = await import('../src/stores/editor')
const { useJobs } = await import('../src/stores/jobs')
const { useProject } = await import('../src/stores/project')
const { useResultPicks, pickKey } = await import('../src/stores/resultPicks')

const flush = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const calls = (): Call[] => h.calls as Call[]
const pending = (channel: string): Call[] => calls().filter((c) => c.channel === channel)
const take = (channel: string): Call => {
  const i = calls().findIndex((c) => c.channel === channel)
  if (i < 0) throw new Error(`no pending ${channel}`)
  return calls().splice(i, 1)[0]
}
type Save = { text: string; baseHash: string; snapshot?: boolean }
const file = (text: string, hash: string, path = 'manuscript/a.md'): NovelTextFile => ({ path, text, hash, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })

const SCENE = 'Mara ran. The end.'
const scene = (id: string, name: string) => ({ id, title: id, file: name, beats: '', summary: '', summaryOf: '', status: 'draft', pov: null, present: [], sticky: [], targetWords: null })
const outline = { chapters: [{ id: 'c', title: 'One', act: '', summary: '', summaryOf: '', scenes: [scene('s1', 'a.md'), scene('s2', 'b.md')] }] }

const job = (over: Partial<WritingJob> = {}): WritingJob => ({
  id: 'j',
  folder: 'F',
  request: { folder: 'F', action: 'continue', sceneId: 's1', baseHash: 'h1', cursor: 9, selection: null, note: '' },
  label: 'Continue',
  status: 'done',
  alt: 1,
  of: 2,
  progress: null,
  partial: '',
  result: {
    kind: 'prose',
    alts: [
      { text: 'Mara ran.\n\nA.\n\nB.\n\nC.\n\n The end.', generated: 'A.\n\nB.\n\nC.', seed: 1 },
      { text: 'Mara ran.\n\nD.\n\n The end.', generated: 'D.', seed: 2 }
    ],
    newSticky: []
  },
  error: null,
  warnings: [],
  startedAt: 1,
  endedAt: 2,
  ...over
})
const accept = (alt = 0) => acceptResult(acceptEnv, 'j', alt)
const off = (list: number[], of = 3): void => useResultPicks.getState().setOff(job(), 0, SCENE, list, of, {})
const edit = (text: string, alt = 0): void => useResultPicks.getState().setEdit(job(), alt, SCENE, text, {})
const pick = (alt = 0) => useResultPicks.getState().picks[pickKey('pc1', 'j', alt)]
const text = (): string | undefined => useScene.getState().buffer?.text

beforeEach(async () => {
  useScene.getState().drop()
  h.calls = []
  h.prefs = {}
  h.toast.error.mockClear()
  resetDraftCache()
  useResultPicks.setState({ picks: {}, kept: {} })
  useProject.setState({ state: { folder: 'F', project: { id: 'p1', title: 'Ferry' }, outline } as never, fromCopy: false })
  useJobs.setState({ jobs: { j: job() }, memos: { j: { text: SCENE, baseHash: 'h1', at: Date.now(), folder: 'F' } }, receivedAt: {}, removedAt: {} })
  const p = useScene.getState().open('F', 'manuscript/a.md')
  await flush()
  take('novel:readFile').resolve(file(SCENE, 'h1'))
  await p
})

describe('accepting parts of a result', () => {
  it('saves the ticked parts once, with a snapshot, as one Undo step', async () => {
    off([1])
    const done = accept()
    const again = accept()
    await flush()
    expect(pending('novel:saveFile')).toHaveLength(1)
    const save = take('novel:saveFile')
    expect(save.args[0] as Save).toMatchObject({ text: 'Mara ran.\n\nA.\n\nC.\n\n The end.', baseHash: 'h1', snapshot: true })
    save.resolve({ ok: true, hash: 'h2' })
    await flush()
    expect(pending('writing:dismiss')).toHaveLength(1)
    take('writing:dismiss').resolve(null)
    expect(await done).toEqual({ ok: true })
    expect(await again).toBeNull()
    // A tap after it is done finds no job any more.
    expect(await accept()).toBeNull()
    expect(useJobs.getState().jobs.j).toBeUndefined()
    expect(useResultPicks.getState()).toMatchObject({ picks: {}, kept: {} })
    useScene.getState().undo()
    expect(text()).toBe(SCENE)
    expect(useScene.getState().canUndo).toBe(false)
  })

  it('untouched gives the computer’s text to the letter, and typed text goes in its place', async () => {
    void accept()
    await flush()
    const first = take('novel:saveFile')
    expect((first.args[0] as Save).text).toBe((job().result as { alts: { text: string }[] }).alts[0].text)
    first.resolve({ ok: false, reason: 'error', error: 'Disk full.' })
    await flush()
    edit('Mine.')
    void accept()
    await flush()
    const second = take('novel:saveFile')
    expect((second.args[0] as Save).text).toBe('Mara ran.\n\nMine.\n\n The end.')
    second.resolve({ ok: true, hash: 'h2' })
    await flush()
  })

  it('takes the choice as it is at the tap', async () => {
    off([0])
    off([0, 1])
    void accept()
    await flush()
    const save = take('novel:saveFile')
    expect((save.args[0] as Save).text).toBe('Mara ran.\n\nC.\n\n The end.')
    save.resolve({ ok: true, hash: 'h2' })
    await flush()
  })

  it.each([
    ['refused', { ok: false, reason: 'error', error: 'Disk full.' }],
    ['in conflict', { ok: false, reason: 'conflict', diskHash: 'hx', diskText: 'Other.' }]
  ])('a save that is %s keeps the scene, the result and the choice', async (_name, answer) => {
    off([1])
    edit('Second.', 1)
    const done = accept()
    await flush()
    take('novel:saveFile').resolve(answer)
    expect(await done).toEqual({ ok: false, reason: NOT_SAVED_MESSAGE })
    expect(text()).toBe(SCENE)
    expect(useScene.getState().canUndo).toBe(false)
    expect(useJobs.getState().jobs.j).toBeDefined()
    expect(pick()?.off).toEqual([1])
    expect(pick(1)?.edit).toBe('Second.')
    expect(pending('writing:dismiss')).toHaveLength(0)
  })

  it('a scene that changed is left alone, with the result and the choice', async () => {
    edit('Mine.')
    useScene.getState().edit('Mara ran. Then more. The end.')
    expect(await accept()).toEqual({ ok: false, reason: STALE_MESSAGE })
    expect(text()).toBe('Mara ran. Then more. The end.')
    expect(pick()?.edit).toBe('Mine.')
    expect(useJobs.getState().jobs.j).toBeDefined()
    // Changed back, it fits again.
    useScene.getState().edit(SCENE)
    void accept()
    await flush()
    const save = take('novel:saveFile')
    expect((save.args[0] as Save).text).toBe('Mara ran.\n\nMine.\n\n The end.')
    save.resolve({ ok: true, hash: 'h2' })
    await flush()
  })

  it('another scene on screen, or a scene that is gone, takes nothing', async () => {
    const p = useScene.getState().open('F', 'manuscript/b.md')
    await flush()
    take('novel:readFile').resolve(file(SCENE, 'h1', 'manuscript/b.md'))
    await p
    expect(await accept()).toEqual({ ok: false, reason: WRONG_SCENE_MESSAGE })
    useProject.setState({ state: { folder: 'F', project: { id: 'p1', title: 'Ferry' }, outline: { chapters: [] } } as never })
    expect(await accept()).toEqual({ ok: false, reason: WRONG_SCENE_MESSAGE })
    expect(pending('novel:saveFile')).toHaveLength(0)
  })

  it('does nothing when the scene would stay as it is, and keeps the result', async () => {
    off([0, 1, 2])
    expect(await accept()).toEqual({ ok: false, reason: NOTHING_TICKED_MESSAGE })
    edit('  ')
    expect(await accept()).toEqual({ ok: false, reason: NO_TEXT_MESSAGE })
    useResultPicks.setState({ picks: {} })
    const same = job({ request: { ...job().request, action: 'rewrite', selection: { from: 0, to: 9 } }, result: { kind: 'prose', alts: [{ text: SCENE, generated: 'Mara ran.', seed: 1 }], newSticky: [] } })
    useJobs.setState({ jobs: { j: same } })
    expect(await accept()).toEqual({ ok: false, reason: UNCHANGED_MESSAGE })
    // Also when the text it was written from is not known any more.
    useJobs.setState({ memos: {} })
    expect(await accept()).toEqual({ ok: false, reason: UNCHANGED_MESSAGE })
    expect(useJobs.getState().jobs.j).toBeDefined()
    expect(pending('novel:saveFile')).toHaveLength(0)
  })

  it('without the remembered text it is taken as a whole; the text kept with a choice serves as well', async () => {
    useJobs.setState({ memos: {} })
    edit('Mine.')
    void accept()
    await flush()
    const save = take('novel:saveFile')
    expect((save.args[0] as Save).text).toBe('Mara ran.\n\nMine.\n\n The end.')
    save.resolve({ ok: false, reason: 'error', error: 'x' })
    await flush()
    useResultPicks.setState({ picks: {} })
    useScene.getState().edit(SCENE)
    void accept()
    await flush()
    const whole = take('novel:saveFile')
    expect((whole.args[0] as Save).text).toBe('Mara ran.\n\nA.\n\nB.\n\nC.\n\n The end.')
    whole.resolve({ ok: true, hash: 'h2' })
    await flush()
  })

  it('text typed in another alternative becomes kept text', async () => {
    edit('First.')
    edit('Second.', 1)
    void accept()
    await flush()
    take('novel:saveFile').resolve({ ok: true, hash: 'h2' })
    await flush()
    expect(Object.values(useResultPicks.getState().kept).map((k) => k.text)).toEqual(['Second.'])
  })

  it('a stopped job’s result is accepted the same way, with its story bible entries', async () => {
    const stopped = job({ status: 'stopped' })
    if (stopped.result?.kind === 'prose') stopped.result.newSticky = ['mara']
    useJobs.setState({ jobs: { j: stopped } })
    const done = accept()
    await flush()
    take('novel:saveFile').resolve({ ok: true, hash: 'h2' })
    await flush()
    const patch = calls().find((c) => c.channel.startsWith('novel:') && JSON.stringify(c.args).includes('sticky'))!
    expect(JSON.stringify(patch.args)).toContain('["mara"]')
    patch.resolve({ folder: 'F', project: { id: 'p1', title: 'Ferry' }, outline })
    await flush()
    take('writing:dismiss').resolve(null)
    expect(await done).toEqual({ ok: true })
  })

  it('adds no entries to another project opened while the scene was saved', async () => {
    const j = job()
    if (j.result?.kind === 'prose') j.result.newSticky = ['mara']
    useJobs.setState({ jobs: { j } })
    void accept()
    await flush()
    useProject.setState({ state: { folder: 'G', project: { id: 'p2', title: 'Other' }, outline } as never })
    take('novel:saveFile').resolve({ ok: true, hash: 'h2' })
    await flush()
    expect(calls().some((c) => JSON.stringify(c.args).includes('sticky'))).toBe(false)
    expect(pending('writing:dismiss')).toHaveLength(1)
  })
})
