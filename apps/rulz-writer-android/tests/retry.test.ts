import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { WritingJob, WritingRunRequest } from '../src/shared/phone'

// Retry: the same request apart from the note, and never an old selection or cursor against changed text.

type Call = { channel: string; args: unknown[]; resolve: (v: unknown) => void; reject: (e: Error) => void }
const h = vi.hoisted(() => ({ prefs: {} as Record<string, unknown>, calls: [] as unknown[], listeners: {} as Record<string, (v: unknown) => void>, connected: true, toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('sonner', () => ({ toast: h.toast }))
vi.mock('../src/lib/native', () => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown) => (key in h.prefs ? structuredClone(h.prefs[key]) : fallback),
  savePref: async (key: string, value: unknown) => {
    h.prefs[key] = structuredClone(value)
    return true
  }
}))
vi.mock('../src/stores/link', () => ({ currentComputer: () => ({ id: 'pc1' }), useLink: Object.assign(() => 'connected', { getState: () => ({ currentId: 'pc1' }) }) }))
vi.mock('../src/lib/remote', () => ({
  NotSentError: class extends Error {},
  link: {
    get connected() {
      return h.connected
    },
    computerId: 'pc1',
    invoke: (channel: string, ...args: unknown[]) => new Promise((resolve, reject) => h.calls.push({ channel, args, resolve, reject })),
    on: (channel: string, fn: (v: unknown) => void) => {
      h.listeners[channel] = fn
      return () => undefined
    },
    onState: () => () => undefined
  }
}))

const { retryJob, retryBlock, retryNeed } = await import('../src/lib/retry')
const { retryEnv } = await import('../src/components/JobCards')
const { resetDraftCache, useScene } = await import('../src/stores/editor')
const { useJobs } = await import('../src/stores/jobs')
const { useProject } = await import('../src/stores/project')
const { useResultPicks, pickKey } = await import('../src/stores/resultPicks')
const { loadBuffer } = await import('../src/lib/autosave')
const { PROSE_ACTIONS, proseRequest } = await import('../src/lib/runs')

const flush = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const calls = (): Call[] => h.calls as Call[]
const pending = (channel: string): Call[] => calls().filter((c) => c.channel === channel)
const SCENE = 'Mara ran. The end.'
const scene = (id: string, name: string) => ({ id, title: id, file: name, beats: '', summary: '', summaryOf: '', status: 'draft', pov: null, present: [], sticky: [], targetWords: null })
const outline = { chapters: [{ id: 'c', title: 'One', act: '', summary: '', summaryOf: '', scenes: [scene('s1', 'a.md'), scene('s2', 'b.md')] }] }
const buffer = (text: string, hash = 'h1', readOnly = false, path = 'manuscript/a.md') => loadBuffer('F', { path, text, hash, meta: { bom: false, eol: 'lf' }, readOnly, journal: null })
const openScene = (text: string, hash = 'h1', readOnly = false): void => void useScene.setState({ computerId: 'pc1', buffer: buffer(text, hash, readOnly) })

const requestFor = (id: string): WritingRunRequest => {
  const def = PROSE_ACTIONS.find((a) => a.id === id)!
  return proseRequest('F', 's1', def, { text: SCENE, baseHash: 'h1', selectionStart: 0, selectionEnd: def.needsSelection ? 9 : 9 }, 'colder', 3)
}
const jobOf = (req: WritingRunRequest, over: Partial<WritingJob> = {}): WritingJob => {
  const { text: _t, ...request } = req
  return { id: 'j', folder: 'F', request, label: 'x', status: 'done', alt: 1, of: 3, progress: null, partial: '', result: { kind: 'prose', alts: [{ text: 'A', generated: 'A', seed: 1 }], newSticky: [] }, error: null, warnings: [], startedAt: 1, endedAt: 2, ...over }
}
const put = (job: WritingJob, memo: string | null = SCENE): void =>
  void useJobs.setState({ jobs: { [job.id]: job }, memos: memo === null ? {} : { [job.id]: { text: memo, baseHash: 'h1', at: Date.now(), folder: 'F' } } })
/** Runs a retry and answers writing:run; returns what was sent. */
async function sent(job: WritingJob, note: string, chosen?: { text: string; from: number; to: number }): Promise<{ req: WritingRunRequest; out: unknown }> {
  const p = retryJob(retryEnv, job.id, note, chosen)
  await flush()
  const [call] = pending('writing:run')
  if (!call) throw new Error(`nothing sent: ${JSON.stringify(await p)}`)
  calls().splice(calls().indexOf(call), 1)
  const req = call.args[0] as WritingRunRequest
  call.resolve(jobOf(req, { id: 'new', status: 'preparing', result: null }))
  return { req, out: await p }
}

beforeEach(() => {
  h.prefs = {}
  h.calls = []
  h.connected = true
  resetDraftCache()
  useProject.setState({ state: { folder: 'F', project: { id: 'p1', title: 'Ferry' }, outline, bible: [] } as never, fromCopy: false })
  useJobs.setState({ jobs: {}, memos: {}, receivedAt: {}, removedAt: {} })
  useResultPicks.setState({ picks: {}, kept: {} })
  openScene(SCENE)
})

describe('the same request apart from the note', () => {
  for (const def of PROSE_ACTIONS) {
    it(def.id, async () => {
      const req = requestFor(def.id)
      put(jobOf(req))
      expect(retryNeed(retryEnv, jobOf(req))).toEqual({ kind: 'same' })
      const got = await sent(jobOf(req), '  warmer  ')
      expect(got.req).toStrictEqual({ ...req, note: 'warmer' })
      expect(got.out).toEqual({ ok: true, id: 'new' })
    })
  }
  it('keeps the old result, its ticks and typed text', async () => {
    const job = jobOf(requestFor('continue'))
    put(job)
    useResultPicks.getState().setEdit(job, 0, SCENE, 'mine', {})
    await sent(job, 'again')
    expect(useJobs.getState().jobs.j).toEqual(job)
    expect(useResultPicks.getState().picks[pickKey('pc1', 'j', 0)].edit).toBe('mine')
    expect(pending('writing:dismiss')).toHaveLength(0)
  })
  it('a failed job and a stopped one without a result can be retried', async () => {
    for (const status of ['error', 'stopped'] as const) {
      const req = requestFor('expand')
      const job = jobOf(req, { status, result: null, error: 'boom' })
      put(job)
      expect((await sent(job, 'colder')).req).toStrictEqual(req)
    }
  })
  it('sends the hash the unchanged text sits on now', async () => {
    const job = jobOf(requestFor('continue'))
    put(job)
    openScene(SCENE, 'h2')
    expect((await sent(job, 'colder')).req.baseHash).toBe('h2')
  })
  it('uses the text kept with a pick when the memo is gone', async () => {
    const job = jobOf(requestFor('continue'))
    put(job, null)
    useResultPicks.getState().setEdit(job, 0, SCENE, 'mine', {})
    expect((await sent(job, 'colder')).req.text).toBe(SCENE)
  })
})

describe('a scene that changed', () => {
  it('never reruns with the old selection or cursor', async () => {
    for (const id of ['continue', 'rewrite:vivid', 'dialogue']) {
      const job = jobOf(requestFor(id))
      put(job)
      openScene('New. ' + SCENE, 'h2')
      expect(retryNeed(retryEnv, job)).toEqual({ kind: 'passage', selection: id === 'rewrite:vivid' })
      expect(await retryJob(retryEnv, 'j', 'n')).toMatchObject({ ok: false })
    }
    expect(pending('writing:run')).toHaveLength(0)
  })
  it('sends the passage chosen in the new text, with the rest of the request and the note', async () => {
    const job = jobOf(requestFor('rewrite:vivid'))
    put(job)
    const text = 'New. ' + SCENE
    openScene(text, 'h2')
    const got = await sent(job, 'warmer', { text, from: 5, to: 14 })
    expect(got.req).toStrictEqual({ ...requestFor('rewrite:vivid'), note: 'warmer', text, baseHash: 'h2', cursor: 14, selection: { from: 5, to: 14 } })
  })
  it('takes a cursor alone for Continue, and no selection', async () => {
    const job = jobOf(requestFor('continue'))
    put(job)
    const text = SCENE + ' More.'
    openScene(text, 'h2')
    const got = await sent(job, 'n', { text, from: text.length, to: text.length })
    expect(got.req).toMatchObject({ text, cursor: text.length, selection: null })
  })
  it('refuses a passage chosen in a text that changed again, and a selection action without a selection', async () => {
    const job = jobOf(requestFor('condense'))
    put(job)
    openScene('New. ' + SCENE, 'h2')
    expect(await retryJob(retryEnv, 'j', 'n', { text: SCENE, from: 0, to: 4 })).toMatchObject({ ok: false })
    expect(await retryJob(retryEnv, 'j', 'n', { text: 'New. ' + SCENE, from: 3, to: 3 })).toMatchObject({ ok: false })
    expect(pending('writing:run')).toHaveLength(0)
  })
  it('asks again when the text it was written from is not known', async () => {
    const job = jobOf(requestFor('continue'))
    put(job, null)
    expect(retryNeed(retryEnv, job)).toEqual({ kind: 'passage', selection: false })
    expect(await retryJob(retryEnv, 'j', 'n')).toMatchObject({ ok: false })
  })
  it('a draft needs no passage and uses the text as it is now', async () => {
    const job = jobOf(requestFor('draftScene'))
    put(job)
    openScene('Other.', 'h2')
    expect(retryNeed(retryEnv, job)).toEqual({ kind: 'draft' })
    expect((await sent(job, 'n')).req).toMatchObject({ text: 'Other.', baseHash: 'h2', cursor: 6, selection: null })
  })
  it('another scene on screen: nothing is sent', async () => {
    const job = jobOf(requestFor('continue'))
    put(job)
    useScene.setState({ buffer: buffer(SCENE, 'h1', false, 'manuscript/b.md') })
    expect(retryNeed(retryEnv, job)).toEqual({ kind: 'elsewhere' })
    expect(await retryJob(retryEnv, 'j', 'n')).toMatchObject({ ok: false })
  })
})

describe('when Retry is off', () => {
  const job = (): WritingJob => jobOf(requestFor('continue'))
  const off = async (words: RegExp): Promise<void> => {
    expect(retryBlock(retryEnv, job())).toMatch(words)
    expect(await retryJob(retryEnv, 'j', 'n')).toMatchObject({ ok: false, reason: expect.stringMatching(words) })
    expect(pending('writing:run')).toHaveLength(0)
  }
  it('while any job runs', async () => {
    put(job())
    useJobs.setState((s) => ({ jobs: { ...s.jobs, r: jobOf(requestFor('continue'), { id: 'r', folder: 'G', status: 'writing', result: null }) } }))
    await off(/running/)
  })
  it('offline, or the project from the copy', async () => {
    put(job())
    h.connected = false
    await off(/computer/)
    h.connected = true
    useProject.setState({ fromCopy: true })
    await off(/computer/)
  })
  it('read-only', async () => {
    put(job())
    openScene(SCENE, 'h1', true)
    await off(/read-only/)
  })
  it('the scene is gone', async () => {
    put(job())
    useProject.setState({ state: { folder: 'F', project: { id: 'p1' }, outline: { chapters: [] }, bible: [] } as never })
    await off(/not in the project/)
  })
  it('a note that is needed and empty', async () => {
    const j = jobOf(requestFor('rewrite:custom'))
    put(j)
    expect(await retryJob(retryEnv, 'j', '  ')).toMatchObject({ ok: false })
    expect(pending('writing:run')).toHaveLength(0)
  })
})

describe('sending', () => {
  it('a double tap sends once', async () => {
    put(jobOf(requestFor('continue')))
    const a = retryJob(retryEnv, 'j', 'n')
    const b = retryJob(retryEnv, 'j', 'n')
    await flush()
    expect(pending('writing:run')).toHaveLength(1)
    expect(await b).toBeNull()
    pending('writing:run')[0].resolve(jobOf(requestFor('continue'), { id: 'new' }))
    await a
  })
  it('the typed retry note goes with its job', async () => {
    const { useSavedNotes } = await import('../src/stores/savedNotes')
    await useSavedNotes.getState().ready()
    put(jobOf(requestFor('continue')))
    useSavedNotes.getState().setDraft('retry:pc1\nj', 'typed')
    useSavedNotes.getState().setDraft('retry:pc1\nother', 'stays')
    void useJobs.getState().dismiss('j')
    expect(useSavedNotes.getState().drafts).toEqual({ 'retry:pc1\nother': 'stays' })
  })
  it('a refused start leaves the old result, and can be tried again', async () => {
    const job = jobOf(requestFor('continue'))
    put(job)
    const p = retryJob(retryEnv, 'j', 'n')
    await flush()
    pending('writing:run')[0].reject(new Error('busy'))
    expect(await p).toMatchObject({ ok: false })
    expect(useJobs.getState().jobs.j).toEqual(job)
    h.calls = []
    await sent(job, 'n')
  })
  it('a summary reads the scene as it is now', async () => {
    const request = { folder: 'F', action: 'summarizeScene' as const, sceneId: 's1', baseHash: 'h0', cursor: 3, selection: null, note: '' }
    const job = jobOf({ ...request, text: 'old' }, { result: null, status: 'error' })
    put(job, null)
    expect(retryNeed(retryEnv, job)).toEqual({ kind: 'summary' })
    expect((await sent(job, '')).req).toStrictEqual({ ...request, text: SCENE, baseHash: 'h1', cursor: SCENE.length })
  })
  it('an outline plan is the same request apart from the note', async () => {
    const request = { folder: 'F', action: 'outlineScenes' as const, sceneId: null, chapterId: 'c', text: '', baseHash: '', cursor: 0, selection: null, note: 'a', count: 4 }
    const job = jobOf(request, { result: null, status: 'error' })
    put(job, null)
    expect((await sent(job, 'b')).req).toStrictEqual({ ...request, note: 'b' })
  })
})
