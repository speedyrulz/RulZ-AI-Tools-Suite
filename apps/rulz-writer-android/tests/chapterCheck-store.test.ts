import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { CheckFinding } from '../src/shared/novel'
import type { WritingJob } from '../src/shared/phone'
import { newRun, type ChapterRun } from '../src/lib/chapterCheck'
import { reduceJobs } from '../src/lib/jobs'

const h = vi.hoisted(() => ({
  prefs: new Map<string, unknown>(),
  connected: true,
  computer: 'pc1' as string | null,
  buffer: null as null | Record<string, unknown>,
  drafts: new Set<string>(),
  stateListeners: [] as Array<(s: { kind: string }) => void>,
  resumeListeners: [] as Array<() => void>
}))

vi.mock('../src/lib/native', () => ({
  loadPref: async (key: string, fallback: unknown) => (h.prefs.has(key) ? JSON.parse(JSON.stringify(h.prefs.get(key))) : fallback),
  onResume: (fn: () => void) => void h.resumeListeners.push(fn),
  savePref: async (key: string, value: unknown) => {
    h.prefs.set(key, JSON.parse(JSON.stringify(value ?? null)))
    return true
  }
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), message: vi.fn(), info: vi.fn() } }))

interface Server {
  jobs: Map<string, WritingJob>
  files: Record<string, string>
  busy: boolean
  loseAnswer: boolean
  failList: boolean
  sneak: boolean
  hold: boolean
  held: Array<() => void>
  next: number
  calls: Array<{ channel: string; args: unknown[] }>
}
const server: Server = { jobs: new Map(), files: {}, busy: false, loseAnswer: false, failList: false, sneak: false, hold: false, held: [], next: 1, calls: [] }
const hashOf = (text: string): string => `h:${text}`

vi.mock('../src/lib/remote', () => ({
  link: {
    get connected() {
      return h.connected
    },
    onState: (fn: (s: { kind: string }) => void) => void h.stateListeners.push(fn),
    on: () => () => undefined,
    invoke: async (channel: string, ...args: unknown[]) => {
      server.calls.push({ channel, args })
      if (!h.connected) throw new Error('Not connected.')
      switch (channel) {
        case 'novel:readFile': {
          const text = server.files[args[1] as string]
          if (text === undefined) throw new Error('No such file.')
          return { text, hash: hashOf(text) }
        }
        case 'writing:jobs':
          if (server.failList) throw new Error('The list failed.')
          return [...server.jobs.values()].filter((j) => j.folder === args[0])
        case 'writing:run': {
          const req = args[0] as WritingJob['request'] & { text?: string }
          const { text: _text, ...request } = req
          if (server.busy) {
            // Another phone's check for the same text appears while this request is refused.
            if (server.sneak) server.jobs.set('theirs', makeJob('theirs', request))
            throw new Error('Another job is running.')
          }
          const job = makeJob(`j${server.next++}`, request)
          server.jobs.set(job.id, job)
          if (server.hold) await new Promise<void>((r) => server.held.push(r))
          if (server.loseAnswer) {
            server.loseAnswer = false
            throw new Error('The computer did not answer.')
          }
          return job
        }
        case 'writing:abort': {
          const j = server.jobs.get(args[0] as string)
          if (j) server.jobs.set(j.id, { ...j, status: 'stopped' })
          return undefined
        }
        case 'writing:dismiss':
          server.jobs.delete(args[0] as string)
          return undefined
        default:
          return undefined
      }
    }
  }
}))
vi.mock('../src/stores/link', () => ({ linkedComputerId: () => h.computer }))
vi.mock('../src/stores/editor', () => ({
  useScene: { getState: () => ({ buffer: h.buffer, saveNow: async () => undefined }) },
  hasDraftFor: async (_folder: string, path: string) => h.drafts.has(path),
  discardDraftFor: async () => undefined
}))

const mod = await import('../src/stores/chapterCheck')
const { useChapterCheck, isChapterCheckJob, setChapterSummarySink } = mod
const chapterTiming = (mod as unknown as { chapterTiming?: { retryMs: number; pollMs: number } }).chapterTiming
const { toast } = await import('sonner')
const { useJobs } = await import('../src/stores/jobs')
const { useProject } = await import('../src/stores/project')

function makeJob(id: string, request: WritingJob['request'], extra: Partial<WritingJob> = {}): WritingJob {
  return {
    id,
    folder: request.folder,
    request,
    label: 'Check',
    status: 'writing',
    alt: 1,
    of: 1,
    progress: null,
    partial: '',
    result: null,
    error: null,
    warnings: [],
    startedAt: Date.now(),
    endedAt: null,
    ...extra
  }
}

const finding = (quote: string): CheckFinding => ({ type: 'continuity', quote, problem: 'Does not fit.', conflictsWith: '', suggestion: '' })

/** The computer finishes a job and the phone hears about it (a writing:job event). */
function finishJob(id: string, findings: CheckFinding[] = []): void {
  const j = server.jobs.get(id)!
  const done: WritingJob = { ...j, status: 'done', endedAt: Date.now(), result: { kind: 'check', sceneId: j.request.sceneId!, findings } }
  server.jobs.set(id, done)
  useJobs.setState((s) => ({ jobs: reduceJobs(s.jobs, { type: 'update', job: done }), receivedAt: { ...s.receivedAt, [id]: Date.now() } }))
}
function failJob(id: string, error: string): void {
  const j = server.jobs.get(id)!
  const bad: WritingJob = { ...j, status: 'error', error }
  server.jobs.set(id, bad)
  useJobs.setState((s) => ({ jobs: reduceJobs(s.jobs, { type: 'update', job: bad }), receivedAt: { ...s.receivedAt, [id]: Date.now() } }))
}

const flush = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
async function until(cond: () => boolean, what = 'condition'): Promise<void> {
  for (let i = 0; i < 200; i++) {
    if (cond()) return
    await flush()
  }
  throw new Error(`Timed out waiting for ${what}`)
}
const runs = (): Array<WritingJob['request']> => server.calls.filter((c) => c.channel === 'writing:run').map((c) => c.args[0] as WritingJob['request'])
const run = (): ChapterRun => useChapterCheck.getState().run!
const serverJob = (sceneId: string): WritingJob => [...server.jobs.values()].find((j) => j.request.sceneId === sceneId)!

const K = 'pc1\nF' // computer and folder, as the store keys stored findings
const FILES = { 'manuscript/a.md': 'Alpha text.', 'manuscript/b.md': 'Beta text.', 'manuscript/c.md': 'Gamma text.' }

function openProject(): void {
  useProject.setState({
    state: {
      folder: 'F',
      project: { title: 'Book' },
      dismissed: {},
      outline: {
        format: 1,
        chapters: [
          {
            id: 'c1',
            title: 'One',
            scenes: [
              { id: 's1', title: 'Scene A', file: 'a.md' },
              { id: 's2', title: 'Scene B', file: 'b.md' },
              { id: 's3', title: 'Scene C', file: 'c.md' }
            ]
          }
        ]
      }
    } as never
  })
}

let notes: Array<{ title: string; body: string }> = []

beforeEach(async () => {
  // Leave any loop of an earlier test: stopping bumps the generation.
  await useChapterCheck.getState().stop()
  h.prefs.clear()
  h.connected = true
  h.computer = 'pc1'
  h.buffer = null
  h.drafts.clear()
  server.jobs.clear()
  server.files = { ...FILES }
  server.busy = false
  server.loseAnswer = false
  server.failList = false
  server.sneak = false
  server.hold = false
  server.held.length = 0
  server.next = 1
  server.calls.length = 0
  useChapterCheck.setState({ run: null, findings: {}, loaded: false })
  useJobs.setState({ jobs: {}, memos: {}, receivedAt: {}, removedAt: {} })
  openProject()
  notes = []
  vi.mocked(toast.success).mockClear()
  if (chapterTiming) Object.assign(chapterTiming, { retryMs: 5, pollMs: 15 })
  setChapterSummarySink(async (s) => (notes.push(s), 'sent'))
  await useChapterCheck.getState().init()
})

describe('a chapter run', () => {
  it('checks the scenes in order, one job at a time, and keeps the findings per scene and hash', async () => {
    expect(await useChapterCheck.getState().start('c1')).toBe(true)
    await until(() => runs().length === 1, 'first job')
    expect(runs()[0]).toMatchObject({ action: 'checkScene', sceneId: 's1', baseHash: hashOf('Alpha text.') })
    expect(run().index).toBe(0)
    await flush()
    expect(runs()).toHaveLength(1) // the next scene waits for the first job

    finishJob('j1', [finding('one')])
    await until(() => runs().length === 2, 'second job')
    expect(runs()[1]).toMatchObject({ sceneId: 's2' })
    finishJob('j2')
    await until(() => runs().length === 3)
    finishJob('j3', [finding('a'), finding('b')])
    await until(() => run().status === 'finished', 'finish')

    const stored = useChapterCheck.getState().findings[K]
    expect(stored.s1).toMatchObject({ hash: hashOf('Alpha text.') })
    expect(stored.s1.findings).toHaveLength(1)
    expect(stored.s2.findings).toHaveLength(0)
    expect(stored.s3.findings).toHaveLength(2)
    expect(h.prefs.get('chapterCheckFindings2')).toBeTruthy()
    // The finished jobs were dismissed on the computer; the phone keeps its own copy.
    expect(server.jobs.size).toBe(0)
    expect(notes).toHaveLength(1)
    expect(notes[0].body).toBe('3 scenes checked, 3 possible problems found.')
  })

  it('skips empty scenes, scenes with a phone draft and scenes already checked for the same text', async () => {
    server.files['manuscript/a.md'] = '   '
    h.drafts.add('manuscript/b.md')
    useChapterCheck.setState({ findings: { [K]: { s3: { hash: hashOf('Gamma text.'), findings: [], at: 1 } } } })
    await useChapterCheck.getState().start('c1')
    await until(() => run().status === 'finished')
    expect(runs()).toHaveLength(0)
    expect(run().outcomes.s1).toMatchObject({ kind: 'skipped', reason: 'has no text' })
    expect(run().outcomes.s2).toMatchObject({ kind: 'skipped' })
    expect(run().outcomes.s3).toMatchObject({ kind: 'skipped', reason: expect.stringContaining('already checked') })
    expect(notes[0].body).toContain('3 skipped')
  })

  it('checks a changed scene again and leaves the unchanged ones', async () => {
    await useChapterCheck.getState().start('c1')
    for (const n of [1, 2, 3]) {
      await until(() => server.jobs.has(`j${n}`), `job ${n}`)
      finishJob(`j${n}`, [finding(`q${n}`)])
    }
    await until(() => run().status === 'finished')
    useChapterCheck.getState().clearRun()
    server.calls.length = 0

    server.files['manuscript/b.md'] = 'Beta text, rewritten.'
    await useChapterCheck.getState().start('c1')
    await until(() => runs().length === 1)
    expect(runs()[0]).toMatchObject({ sceneId: 's2', baseHash: hashOf('Beta text, rewritten.') })
    finishJob('j4')
    await until(() => run().status === 'finished')
    expect(runs()).toHaveLength(1)
    expect(useChapterCheck.getState().findings[K].s2.hash).toBe(hashOf('Beta text, rewritten.'))
    expect(useChapterCheck.getState().findings[K].s1.findings).toHaveLength(1)
  })

  it('uses the open buffer for the open scene, and skips it while it has unsaved text', async () => {
    const buf = (text: string, savedText: string): Record<string, unknown> => ({
      folder: 'F',
      path: 'manuscript/a.md',
      text,
      savedText,
      baseHash: hashOf(savedText),
      conflict: null,
      unconfirmed: false
    })
    h.buffer = buf('Alpha typed here.', 'Alpha typed here.')
    server.files['manuscript/b.md'] = ''
    server.files['manuscript/c.md'] = ''
    await useChapterCheck.getState().start('c1')
    await until(() => runs().length === 1)
    expect(runs()[0]).toMatchObject({ sceneId: 's1', baseHash: hashOf('Alpha typed here.') })
    expect(server.calls.some((c) => c.channel === 'novel:readFile' && c.args[1] === 'manuscript/a.md')).toBe(false)
    await useChapterCheck.getState().stop()

    useChapterCheck.getState().clearRun()
    server.calls.length = 0
    h.buffer = buf('Alpha edited, not saved.', 'Alpha typed here.')
    await useChapterCheck.getState().start('c1')
    await until(() => run().status === 'finished')
    expect(runs()).toHaveLength(0)
    expect(run().outcomes.s1).toMatchObject({ kind: 'skipped', reason: 'still has unsaved text' })
  })
})

describe('jobs the computer already holds', () => {
  it('adopts a running job for the scene and text instead of starting another', async () => {
    const existing = makeJob('old1', { folder: 'F', action: 'checkScene', sceneId: 's1', baseHash: hashOf('Alpha text.'), cursor: 0, selection: null, note: '' })
    server.jobs.set('old1', existing)
    await useChapterCheck.getState().start('c1')
    await until(() => run().jobId === 'old1')
    expect(run().ownsJob).toBe(false)
    expect(runs()).toHaveLength(0)
    finishJob('old1', [finding('x')])
    await until(() => runs().length === 1) // moved on to s2 with a new job
    expect(runs()[0].sceneId).toBe('s2')
    expect(useChapterCheck.getState().findings[K].s1.findings).toHaveLength(1)
  })

  it('adopts a finished job without starting one', async () => {
    const request = { folder: 'F', action: 'checkScene' as const, sceneId: 's1', baseHash: hashOf('Alpha text.'), cursor: 0, selection: null, note: '' }
    server.jobs.set('old1', makeJob('old1', request, { status: 'done', result: { kind: 'check', sceneId: 's1', findings: [finding('kept')] } }))
    server.files['manuscript/b.md'] = ''
    server.files['manuscript/c.md'] = ''
    await useChapterCheck.getState().start('c1')
    await until(() => run().status === 'finished')
    expect(runs()).toHaveLength(0)
    expect(useChapterCheck.getState().findings[K].s1.findings[0].quote).toBe('kept')
  })

  it('adopts the job when the answer to writing:run was lost, and Stop leaves it running (it is not proven ours)', async () => {
    server.loseAnswer = true
    await useChapterCheck.getState().start('c1')
    await until(() => run().jobId === 'j1')
    expect(runs()).toHaveLength(1) // not started a second time
    expect(run().ownsJob).toBe(false)
    await useChapterCheck.getState().stop()
    expect(server.calls.some((c) => c.channel === 'writing:abort')).toBe(false)
  })

  it('after a restart, a run saved before it learned the job id adopts the job the computer holds', async () => {
    // The app was killed between the computer starting the job and the phone saving its id.
    const request = { folder: 'F', action: 'checkScene' as const, sceneId: 's1', baseHash: hashOf('Alpha text.'), cursor: 0, selection: null, note: '' }
    server.jobs.set('j9', makeJob('j9', request))
    const saved = newRun({ folder: 'F', computerId: 'pc1', chapterId: 'c1', chapterTitle: 'One', sceneIds: ['s1', 's2', 's3'], now: 1 })
    h.prefs.set('chapterCheckRun', saved)
    await useChapterCheck.getState().stop()
    useChapterCheck.setState({ run: null })
    await useChapterCheck.getState().init()
    await until(() => run().jobId === 'j9')
    expect(runs()).toHaveLength(0)
  })
})

describe('pause, errors and Stop', () => {
  it('pauses when the computer refuses because it is busy, and Resume goes on', async () => {
    server.busy = true
    await useChapterCheck.getState().start('c1')
    await until(() => run().status === 'paused')
    expect(run().reason).toMatch(/busy/)
    expect(run().index).toBe(0)
    expect(server.jobs.size).toBe(0)

    server.busy = false
    useChapterCheck.getState().resume()
    await until(() => server.jobs.size === 1)
    expect(run().status).toBe('running')
    expect(serverJob('s1')).toBeTruthy()
  })

  it('records an error on one scene and moves on', async () => {
    await useChapterCheck.getState().start('c1')
    await until(() => server.jobs.has('j1'))
    failJob('j1', 'The model ran out of memory.')
    await until(() => server.jobs.has('j2'))
    expect(run().outcomes.s1).toMatchObject({ kind: 'failed', message: 'The model ran out of memory.' })
    finishJob('j2')
    await until(() => server.jobs.has('j3'))
    finishJob('j3')
    await until(() => run().status === 'finished')
    expect(notes[0].body).toBe('2 scenes checked, nothing found, 1 didn’t finish.')
  })

  it('Stop aborts the job the run started and cancels the rest', async () => {
    await useChapterCheck.getState().start('c1')
    await until(() => server.jobs.has('j1'))
    await useChapterCheck.getState().stop()
    expect(server.calls.filter((c) => c.channel === 'writing:abort').map((c) => c.args[0])).toEqual(['j1'])
    expect(run().status).toBe('stopped')
    finishJob('j1') // a late event changes nothing
    await flush()
    expect(runs()).toHaveLength(1)
    expect(Object.keys(run().outcomes)).toHaveLength(0)
  })

  it('Stop leaves a job it only adopted running', async () => {
    const request = { folder: 'F', action: 'checkScene' as const, sceneId: 's1', baseHash: hashOf('Alpha text.'), cursor: 0, selection: null, note: '' }
    server.jobs.set('theirs', makeJob('theirs', request))
    await useChapterCheck.getState().start('c1')
    await until(() => run().jobId === 'theirs')
    await useChapterCheck.getState().stop()
    expect(server.calls.some((c) => c.channel === 'writing:abort')).toBe(false)
    expect(server.jobs.get('theirs')!.status).toBe('writing')
  })

  it('aborts a job whose answer arrives after Stop', async () => {
    await useChapterCheck.getState().start('c1')
    // Stop while the first scene is still being read (before writing:run goes out is too early to see; stop at once).
    await useChapterCheck.getState().stop()
    await flush()
    await flush()
    const started = [...server.jobs.keys()]
    const aborted = server.calls.filter((c) => c.channel === 'writing:abort').map((c) => c.args[0])
    expect(aborted.sort()).toEqual(started.sort())
  })
})

describe('restart and reconnect', () => {
  it('a restart in the middle resumes at the right scene and waits for the running job', async () => {
    const saved: ChapterRun = {
      ...newRun({ folder: 'F', computerId: 'pc1', chapterId: 'c1', chapterTitle: 'One', sceneIds: ['s1', 's2', 's3'], now: 1 }),
      index: 1,
      outcomes: { s1: { kind: 'checked', jobId: 'j1', hash: hashOf('Alpha text.'), findings: 1 } },
      jobId: 'j2',
      jobHash: hashOf('Beta text.'),
      ownsJob: true
    }
    server.next = 3
    server.jobs.set('j2', makeJob('j2', { folder: 'F', action: 'checkScene', sceneId: 's2', baseHash: hashOf('Beta text.'), cursor: 0, selection: null, note: '' }))
    h.prefs.set('chapterCheckRun', saved)
    await useChapterCheck.getState().stop()
    useChapterCheck.setState({ run: null })
    await useChapterCheck.getState().init()
    await until(() => !!useJobs.getState().jobs.j2, 'the job is listed after refresh')
    await flush()
    expect(runs()).toHaveLength(0)
    expect(run().index).toBe(1)
    expect(isChapterCheckJob('j2')).toBe(true)

    // While the app was closed the job finished: the computer says so on the next listing.
    finishJob('j2', [finding('z')])
    await until(() => server.jobs.has('j3'))
    expect(runs().map((r) => r.sceneId)).toEqual(['s3'])
    expect(run().outcomes.s1).toBeTruthy()
    expect(run().outcomes.s2).toMatchObject({ kind: 'checked', findings: 1 })
  })

  it('a job the computer no longer holds is looked for again', async () => {
    await useChapterCheck.getState().start('c1')
    await until(() => server.jobs.has('j1'))
    // The computer lost it (it keeps only 50 jobs); after a reconnect the listing no longer has it.
    server.jobs.delete('j1')
    h.stateListeners.forEach((fn) => fn({ kind: 'connected' }))
    await until(() => server.jobs.has('j2'))
    expect(runs().map((r) => r.sceneId)).toEqual(['s1', 's1'])
  })

  it('waits while disconnected and goes on after the reconnect', async () => {
    h.prefs.set('chapterCheckRun', newRun({ folder: 'F', computerId: 'pc1', chapterId: 'c1', chapterTitle: 'One', sceneIds: ['s1', 's2', 's3'], now: 1 }))
    h.connected = false
    await useChapterCheck.getState().stop()
    useChapterCheck.setState({ run: null })
    await useChapterCheck.getState().init()
    await flush()
    await flush()
    expect(runs()).toHaveLength(0)
    expect(run().status).toBe('running')

    h.connected = true
    h.stateListeners.forEach((fn) => fn({ kind: 'connected' }))
    await until(() => runs().length === 1)
  })

  it('does not go on with a computer other than the one it started on', async () => {
    const saved = newRun({ folder: 'F', computerId: 'pc1', chapterId: 'c1', chapterTitle: 'One', sceneIds: ['s1', 's2', 's3'], now: 1 })
    h.prefs.set('chapterCheckRun', saved)
    h.computer = 'pc2'
    await useChapterCheck.getState().stop()
    useChapterCheck.setState({ run: null })
    await useChapterCheck.getState().init()
    await until(() => run().status === 'paused')
    expect(run().reason).toMatch(/another computer/)
    expect(runs()).toHaveLength(0)
    useChapterCheck.getState().resume()
    expect(run().status).toBe('paused')
  })
})

describe('isChapterCheckJob', () => {
  it('is true for the job of the run that is going, false for other jobs and after the run', async () => {
    await useChapterCheck.getState().start('c1')
    await until(() => server.jobs.has('j1'))
    expect(isChapterCheckJob('j1')).toBe(true)
    expect(isChapterCheckJob('other')).toBe(false)
    await useChapterCheck.getState().stop()
    expect(isChapterCheckJob('j1')).toBe(false)
  })
})

const allStored = (): Record<string, { hash: string; findings: CheckFinding[] }> => Object.assign({}, ...Object.values(useChapterCheck.getState().findings))
function openOtherProject(): void {
  useProject.setState({ state: { folder: 'G', project: { title: 'Other' }, dismissed: {}, outline: { format: 1, chapters: [] } } as never })
}

describe('timing fixes', () => {
  it('the poll deadline survives wake-ups from unrelated job updates', async () => {
    await useChapterCheck.getState().start('c1')
    await until(() => server.jobs.has('j1'))
    const j = server.jobs.get('j1')!
    server.jobs.set('j1', { ...j, status: 'done', result: { kind: 'check', sceneId: 's1', findings: [] } })
    let n = 0
    const noise = setInterval(() => useJobs.setState((s) => ({ receivedAt: { ...s.receivedAt, noise: n++ } })), 3)
    try {
      await until(() => run().index === 1, 'the refresh despite the noise')
    } finally {
      clearInterval(noise)
    }
  })

  it('a summary whose notification fails after the app came back is toasted at once', async () => {
    setChapterSummarySink(async () => {
      h.resumeListeners.forEach((fn) => fn())
      return 'failed'
    })
    server.files = { 'manuscript/a.md': '', 'manuscript/b.md': '', 'manuscript/c.md': '' }
    await useChapterCheck.getState().start('c1')
    await until(() => run().status === 'finished')
    await until(() => vi.mocked(toast.success).mock.calls.length === 1)
  })
})

describe('fix round', () => {
  it('A: a result that arrives while another project is open is kept until its own project is open, and no findings are wiped', async () => {
    await useChapterCheck.getState().start('c1')
    await until(() => server.jobs.has('j1'))
    finishJob('j1', [finding('first')])
    await until(() => server.jobs.has('j2'))
    openOtherProject()
    finishJob('j2', [finding('second')])
    await flush()
    await flush()
    expect(allStored().s1?.findings).toHaveLength(1)
    expect(allStored().s2).toBeUndefined()
    expect(run().index).toBe(1)
    expect(run().jobId).toBe('j2')
    openProject()
    await until(() => run().index === 2)
    expect(allStored().s1?.findings).toHaveLength(1)
    expect(allStored().s2?.findings).toHaveLength(1)
  })

  it('B: a job found after a refused start is adopted but not owned, so Stop does not abort it', async () => {
    server.busy = true
    server.sneak = true
    await useChapterCheck.getState().start('c1')
    await until(() => run().jobId === 'theirs')
    expect(run().ownsJob).toBe(false)
    await useChapterCheck.getState().stop()
    expect(server.calls.some((c) => c.channel === 'writing:abort')).toBe(false)
  })

  it('C: a failed listing after a restart does not make the run start a duplicate job', async () => {
    const request = { folder: 'F', action: 'checkScene' as const, sceneId: 's1', baseHash: hashOf('Alpha text.'), cursor: 0, selection: null, note: '' }
    server.jobs.set('j7', makeJob('j7', request))
    server.failList = true
    h.prefs.set('chapterCheckRun', { ...newRun({ folder: 'F', computerId: 'pc1', chapterId: 'c1', chapterTitle: 'One', sceneIds: ['s1', 's2', 's3'], now: 1 }), jobId: 'j7', jobHash: hashOf('Alpha text.'), ownsJob: true })
    await useChapterCheck.getState().stop()
    useChapterCheck.setState({ run: null })
    await useChapterCheck.getState().init()
    await new Promise((r) => setTimeout(r, 40))
    expect(runs()).toHaveLength(0)
    expect(run().jobId).toBe('j7')
    expect(run().status).toBe('paused')
    server.failList = false
    useChapterCheck.getState().resume()
    await until(() => !!useJobs.getState().jobs.j7, 'the job after a good listing')
    expect(runs()).toHaveLength(0)
    finishJob('j7')
    await until(() => run().index === 1)
  })

  it('C: a job that finished while its events were missed is picked up by the periodic refresh', async () => {
    await useChapterCheck.getState().start('c1')
    await until(() => server.jobs.has('j1'))
    const j = server.jobs.get('j1')!
    server.jobs.set('j1', { ...j, status: 'done', result: { kind: 'check', sceneId: 's1', findings: [finding('late')] } })
    await until(() => run().index === 1, 'the refresh to notice')
    expect(allStored().s1?.findings[0].quote).toBe('late')
  })

  it('C: three failed refreshes while waiting pause the run with Resume', async () => {
    await useChapterCheck.getState().start('c1')
    await until(() => server.jobs.has('j1'))
    server.failList = true
    await until(() => run().status === 'paused', 'a pause')
    expect(run().jobId).toBe('j1')
    server.failList = false
    useChapterCheck.getState().resume()
    finishJob('j1')
    await until(() => run().index === 1)
  })

  it('D: findings of another computer at the same path are neither used nor shown', async () => {
    await useChapterCheck.getState().start('c1')
    for (const n of [1, 2, 3]) {
      await until(() => server.jobs.has(`j${n}`))
      finishJob(`j${n}`)
    }
    await until(() => run().status === 'finished')
    useChapterCheck.getState().clearRun()
    server.calls.length = 0
    h.computer = 'pc2'
    await useChapterCheck.getState().start('c1')
    await until(() => runs().length === 1)
    expect(runs()[0].sceneId).toBe('s1')
  })

  it('F: an adopted job is not suppressed for alerts and is not dismissed on the computer, but its findings are taken', async () => {
    const request = { folder: 'F', action: 'checkScene' as const, sceneId: 's1', baseHash: hashOf('Alpha text.'), cursor: 0, selection: null, note: '' }
    server.jobs.set('theirs', makeJob('theirs', request))
    await useChapterCheck.getState().start('c1')
    await until(() => run().jobId === 'theirs')
    expect(isChapterCheckJob('theirs')).toBe(false)
    finishJob('theirs', [finding('x')])
    await until(() => run().index === 1)
    expect(allStored().s1?.findings).toHaveLength(1)
    expect(server.calls.some((c) => c.channel === 'writing:dismiss' && c.args[0] === 'theirs')).toBe(false)
  })

  it('G: a loop that ends does not clear the marker of the job a newer loop is starting', async () => {
    server.hold = true
    await useChapterCheck.getState().start('c1')
    await until(() => server.held.length === 1)
    await useChapterCheck.getState().stop()
    server.jobs.delete('j1')
    useChapterCheck.getState().clearRun()
    await useChapterCheck.getState().start('c1')
    await until(() => server.held.length === 2)
    server.held[0]() // the first loop's answer comes in and that loop ends
    await flush()
    await flush()
    const second = server.jobs.get('j2')!
    useJobs.setState((s) => ({ jobs: reduceJobs(s.jobs, { type: 'update', job: second }) }))
    expect(isChapterCheckJob('j2')).toBe(true)
    server.held[1]()
  })

  it('H: when the notification fails the summary is toasted when the app is next in the foreground', async () => {
    setChapterSummarySink(async () => 'failed')
    server.files = { 'manuscript/a.md': '', 'manuscript/b.md': '', 'manuscript/c.md': '' }
    await useChapterCheck.getState().start('c1')
    await until(() => run().status === 'finished')
    await flush()
    expect(toast.success).not.toHaveBeenCalled()
    h.resumeListeners.forEach((fn) => fn())
    expect(toast.success).toHaveBeenCalledTimes(1)
  })

  it('H: when the app is in the foreground the summary is toasted at once', async () => {
    setChapterSummarySink(async () => 'foreground')
    server.files = { 'manuscript/a.md': '', 'manuscript/b.md': '', 'manuscript/c.md': '' }
    await useChapterCheck.getState().start('c1')
    await until(() => run().status === 'finished')
    await until(() => vi.mocked(toast.success).mock.calls.length === 1)
  })
})
