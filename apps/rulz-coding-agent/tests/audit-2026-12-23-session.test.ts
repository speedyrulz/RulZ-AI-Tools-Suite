// Regression tests of the 2026-12-23 audit: saving that fails, requests the model never got, damaged project files, batch runs.
import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync, promises as fs } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { afterAll, afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_BATCH_OPTIONS, summarize } from '@shared/batch'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { requestItem, whyNotDelete } from '@shared/history'
import type { BatchOptions, BatchRun, TaskRecord, TimelineItem } from '@shared/types'
import { BatchRunner, BatchStore } from '../src/main/agent/batch'
import { QueueRunner, type QueueDeps } from '../src/main/agent/queue'
import { ProjectSession } from '../src/main/agent/session'
import { CopySnapshots } from '../src/main/project/snapshots'
import { emptyProject, projectKey, ProjectStore, trimForSave, type ProjectData } from '../src/main/project/store'
import { RulzClient, ServerError } from '../src/main/rulz/client'
import { startMockRulz, type MockOptions } from './helpers/mockRulz'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-audit-1223-session-'))
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))
const closers: (() => Promise<void>)[] = []
afterEach(async () => {
  for (const c of closers.splice(0)) await c()
})

const MODEL = 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M'
const call = (name: string, args: unknown): { name: string; args: unknown } => ({ name, args })
let n = 0

async function harness(mock: MockOptions, o: { settings?: object } = {}) {
  const m = await startMockRulz(mock)
  const root = join(base, `project-${++n}`)
  const dataDir = join(base, `data-${n}`)
  mkdirSync(root)
  const store = new ProjectStore(dataDir)
  const trash = async (abs: string): Promise<void> => {
    mkdirSync(join(dataDir, 'trash'), { recursive: true })
    await fs.rename(abs, join(dataDir, 'trash', `${Date.now()}-${basename(abs)}`))
  }
  const client = new RulzClient(() => ({ url: m.url, apiKey: '' }))
  const ended: ((t: TaskRecord) => void)[] = []
  const settings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: MODEL, ...o.settings }
  let runner: BatchRunner | null = null
  let onEnd: (() => unknown) | null = null
  const s: ProjectSession = new ProjectSession(emptyProject(root), {
    client,
    settings: () => settings,
    store,
    emit: (e) => {
      if (e.type === 'prompt' && e.prompt?.kind === 'question') {
        const id = e.prompt.id
        setTimeout(() => s.answer(id, { kind: 'question', text: 'Blue' }), 5)
      }
      if (e.type === 'prompt' && e.prompt?.kind === 'stuck') {
        const id = e.prompt.id
        setTimeout(() => s.answer(id, { kind: 'stuck', decision: 'change', text: 'Use another way' }), 5)
      }
      if (e.type === 'task-end') onEnd?.()
      runner?.onAgentEvent(e)
      if (e.type === 'task-end') ended.shift()?.(e.task)
    },
    activity: () => undefined,
    models: () => [{ id: MODEL, loaded: true, loadedContext: 65536 }],
    refreshModels: () => undefined,
    snapshotter: async () => new CopySnapshots(store.backupDir(root), root, trash),
    trash,
    checkSyntax: async () => null
  })
  const batchStore = new BatchStore(join(dataDir, 'batch-runs.json'))
  runner = new BatchRunner({ client, store: batchStore, session: () => s, modelName: () => MODEL, broadcast: () => undefined })
  closers.push(async () => {
    s.stop()
    await runner!.idle()
    await runner!.flush()
    await s.close().catch(() => undefined)
    await m.close().catch(() => undefined)
  })
  const end = (): Promise<TaskRecord> => new Promise((r) => ended.push(r))
  return {
    s,
    m,
    root,
    store,
    client,
    onEnd: (f: () => unknown): void => void (onEnd = f),
    run: (text: string, opts?: Parameters<ProjectSession['start']>[1]): Promise<TaskRecord> => {
      const e = end()
      s.start(text, opts)
      return e
    },
    redo: async (id: string): Promise<TaskRecord> => {
      const e = end()
      await s.redo(id)
      return e
    },
    lastUser: (): string => m.requests.filter((r) => r.body.stream).at(-1)!.body.messages!.filter((x) => x.role === 'user').at(-1)!.content,
    batch: async (options: Partial<BatchOptions>, record = true): Promise<BatchRun> => {
      await runner!.start(root, '', { ...DEFAULT_BATCH_OPTIONS, ...options }, record)
      await runner!.idle()
      return batchStore.list()[0]
    }
  }
}

const wait = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

describe('session-1: a project that cannot be saved', () => {
  it('is told once, and again only after a save worked in between', async () => {
    const h = await harness({ turns: () => ({ content: 'Done.' }) })
    const told = (): number => h.s.data.timeline.filter((i) => i.kind === 'notice' && i.tone === 'warn' && i.text.includes("couldn't save this project")).length
    const real = h.store.save.bind(h.store)
    let tries = 0
    let fails = true
    h.store.save = (d) => {
      tries++
      return fails ? Promise.reject(new Error('ENOSPC: no space left on device')) : real(d)
    }
    expect((await h.run('Make a')).outcome).toBe('done')
    await wait(200)
    expect(told()).toBe(1)
    expect(JSON.stringify(h.s.data.timeline)).toContain('ENOSPC')
    // The notice's own save fails too, and that is the end of it.
    for (let i = 0; i < 100 && tries < 2; i++) await wait(100)
    await wait(3000)
    expect(tries).toBe(2)
    expect(told()).toBe(1)
    await h.run('Make b')
    await wait(200)
    expect(told()).toBe(1)
    fails = false
    await h.s.saveNow()
    fails = true
    await h.run('Make c')
    await wait(200)
    expect(told()).toBe(2)
    // What the owner does still hears of it directly.
    await expect(h.s.setMemory('x')).rejects.toThrow('ENOSPC')
    fails = false
  }, 30_000)
})

it('session-1: a queue change that cannot be saved is told too', async () => {
  const h = await harness({})
  const real = h.store.save.bind(h.store)
  h.store.save = () => Promise.reject(new Error('EPERM: locked'))
  const queue = new QueueRunner({ session: () => h.s, broadcast: () => undefined } as unknown as QueueDeps)
  queue.add(h.root, 'Make a')
  await wait(50)
  expect(h.s.data.timeline.map((i) => i.kind === 'notice' && i.text)).toEqual([expect.stringContaining('EPERM: locked')])
  h.store.save = real
})

describe('session-3: a request the model never got', () => {
  const broken = async (turns: MockOptions['turns'] = () => ({ content: 'ok' })) => {
    const state = { bad: true }
    const h = await harness({ propsFor: () => (state.bad ? { status: 503, error: 'out of memory' } : undefined), turns })
    return { h, state }
  }

  it('is told with the next request, once', async () => {
    const { h, state } = await broken()
    expect((await h.run('Build a recipe book with a search box')).outcome).toBe('error')
    state.bad = false
    await h.run('I closed the other program, please try again')
    expect(h.lastUser()).toMatch(/earlier request "Build a recipe book with a search box" never reached you[\s\S]*\n\nI closed the other program, please try again$/)
    await h.run('Now add a title')
    expect(h.lastUser()).toBe('Now add a title')
  }, 30_000)

  it('is not told when the same request is sent again, or it was deleted, or in a practice task', async () => {
    const { h, state } = await broken()
    await h.run('Build a shop')
    const gone = await h.run('Build a zoo')
    await h.s.deleteItem(requestItem(h.s.data.timeline, gone.id)!.id)
    state.bad = false
    await h.run('Do the practice task', { batch: true })
    expect(h.lastUser()).toBe('Do the practice task')
    state.bad = true
    await h.run('Build a shop')
    state.bad = false
    await h.run('Build a shop')
    expect(h.lastUser()).toBe('Build a shop')
  }, 30_000)

  it('is forgotten when it is deleted after a later request told of it', async () => {
    const { h, state } = await broken()
    const texts = ['Build a shop', 'Build a zoo', `Build a farm ${'x'.repeat(3000)}`]
    const ids: string[] = []
    for (const t of texts) ids.push((await h.run(t)).id)
    const remove = (id: string): Promise<void> => h.s.deleteItem(requestItem(h.s.data.timeline, id)!.id)
    state.bad = false
    const told = await h.run('Hello')
    for (const t of ['a shop', 'a zoo', 'a farm']) expect(h.lastUser()).toContain(t)
    await remove(ids[1])
    await h.run('And now?')
    const sent = (): string => JSON.stringify(h.m.requests.filter((r) => r.body.stream).at(-1)!.body.messages)
    expect(sent()).not.toMatch(/a zoo|deleted their earlier/)
    expect(h.s.data.messages[0].content).toMatch(/^\[Note: [^\]]*a shop[^\]]*\]\n\[Note: [^\]]*a farm[^\]]*\]\n\nHello$/)
    // The one that told goes: its notes move on, and can still be taken out there.
    await remove(told.id)
    await remove(ids[2])
    await remove(ids[0])
    expect(h.s.data.messages[0].content).toBe('And now?')
    expect(h.s.data.messages[0].notes).toBeUndefined()
    expect(h.s.data.notes).toEqual([])
  }, 30_000)

  it('is taken back with a note when the request that told of it is only in the summary', async () => {
    const { h, state } = await broken()
    const { id } = await h.run('Build a zoo')
    state.bad = false
    await h.run('Hello')
    h.s.data.messages = []
    h.s.data.summary = 'The owner once asked for a zoo.'
    await h.s.deleteItem(requestItem(h.s.data.timeline, id)!.id)
    expect(h.s.data.notes).toEqual([expect.stringMatching(/^The owner deleted their earlier request "Build a zoo"/)])
  }, 30_000)

  it('is cut to a limited size and number', async () => {
    const { h, state } = await broken()
    for (let i = 0; i < 5; i++) await h.run(`R${i} ${'x'.repeat(3000)}`)
    state.bad = false
    await h.run('try again')
    expect(h.lastUser().length).toBeLessThan(5000)
    expect(h.lastUser()).toContain('"R4 ')
    expect(h.lastUser()).not.toContain('"R0 ')
  }, 30_000)
})

describe('session-4: the request of a very long task', () => {
  const task = (id: string): TaskRecord => ({ id, title: id, startedAt: 0, outcome: 'done', steps: [], files: [] })
  const user = (id: string, taskId: string, text: string, extra: object = {}): TimelineItem => ({ id, kind: 'user', text, taskId, ...extra })
  const replies = (taskId: string, count: number): TimelineItem[] => Array.from({ length: count }, (_, i) => ({ id: `${taskId}-a${i}`, kind: 'assistant' as const, text: `r${i}`, taskId }))

  it('is kept when the file is trimmed, and Run again sends it', async () => {
    const h = await harness({ turns: () => ({ content: 'ok' }) })
    h.s.data.tasks = [task('OLD'), task('T')]
    h.s.data.timeline = [user('o', 'OLD', 'Old one'), ...replies('OLD', 5), user('u', 'T', 'Build a shop with a cart'), ...replies('T', 300), user('x', 'T', 'Blue', { answer: true }), ...replies('T', 310)]
    h.s.data = trimForSave(h.s.data)
    expect(h.s.data.timeline).toHaveLength(601)
    expect(h.s.data.timeline.filter((i) => i.taskId === 'OLD')).toEqual([])
    // Trimmed again (saved, opened, saved): still there, once.
    expect(trimForSave(h.s.data).timeline.filter((i) => i.id === 'u')).toHaveLength(1)
    await h.redo('T')
    expect(h.lastUser()).toMatch(/\n\nBuild a shop with a cart$/)
  }, 30_000)

  it('an Undo notice about an older task does not bring that task back', () => {
    const timeline: TimelineItem[] = [user('o', 'OLD', 'Old one'), ...replies('OLD', 3), { id: 'n', kind: 'notice', text: 'Undone', tone: 'ok', taskId: 'OLD' }, user('u', 'T', 'New'), ...replies('T', 598)]
    const kept = trimForSave({ ...emptyProject('/x'), timeline, tasks: [task('OLD'), task('T')] }).timeline
    expect(kept.map((i) => i.id).slice(0, 2)).toEqual(['n', 'u'])
  })

  it('answers to a question or a stuck prompt are marked, and are never taken for the request', async () => {
    const same = { toolCalls: [call('read_file', { path: 'missing.txt' })] }
    const h = await harness({ turns: [{ toolCalls: [call('ask_user', { question: 'Which colour?' })] }, same, same, same, { content: 'Done.' }] })
    const t = await h.run('Build it')
    const users = h.s.data.timeline.filter((i) => i.kind === 'user')
    expect(users.map((i) => [i.text, i.kind === 'user' && !!i.answer])).toEqual([['Build it', false], ['Blue', true], ['Use another way', true]])
    const without = h.s.data.timeline.filter((i) => i !== users[0])
    expect(requestItem(without, t.id)).toBeUndefined()
    expect(whyNotDelete(h.s.data.timeline, h.s.data.tasks, users[1].id, false)).toMatch(/Notes belong/)
  }, 30_000)
})

describe('session-5 and files-11: saved files with a damaged shape', () => {
  const put = (dir: string, path: string, data: unknown): string => {
    const file = join(dir, 'projects', `${projectKey(path)}.json`)
    mkdirSync(dirname(file), { recursive: true })
    writeFileSync(file, JSON.stringify(data))
    return file
  }
  const copies = (file: string): string[] => readdirSync(dirname(file)).filter((f) => f.includes('.corrupt-'))

  it('opens a project without a task list, with nothing to keep aside', async () => {
    const dir = join(base, 'shape-1')
    const file = put(dir, '/x', { version: 1, path: '/x', memory: 'Keep me' })
    const data = await new ProjectStore(dir).load('/x')
    expect(data).toMatchObject({ tasks: [], timeline: [], messages: [], notes: [], memory: 'Keep me' })
    expect(copies(file)).toEqual([])
  })

  it('leaves out the damaged parts, keeps the rest, and keeps a copy of the file', async () => {
    const dir = join(base, 'shape-2')
    const good = { id: 'u', kind: 'user', text: 'Hi', taskId: 't' }
    const damaged = { version: 1, path: '/x', tasks: [null, { id: 't', title: 'Hi', outcome: 'running', startedAt: 1 }], timeline: [null, good, { id: 5 }], messages: null, notes: 'x', memory: null, checks: null, queue: [null] }
    const file = put(dir, '/x', damaged)
    const store = new ProjectStore(dir)
    const data = await store.load('/x')
    expect(data.tasks).toEqual([{ id: 't', title: 'Hi', outcome: 'stopped', startedAt: 1, steps: [], files: [] }])
    expect(data).toMatchObject({ timeline: [good], messages: [], notes: [], memory: '', queue: [] })
    expect(copies(file)).toHaveLength(1)
    expect(JSON.parse(await fs.readFile(join(dirname(file), copies(file)[0]), 'utf8'))).toEqual(damaged)
    await store.save(data)
    await store.load('/x')
    expect(copies(file)).toHaveLength(1)
  })

  it('does not touch a healthy project', async () => {
    const dir = join(base, 'shape-3')
    const store = new ProjectStore(dir)
    const data: ProjectData = { ...emptyProject('/x'), timeline: [{ id: 'n', kind: 'notice', text: 'x', tone: 'info' }], messages: [{ role: 'user', content: 'a', task: 't' }] }
    await store.save(data)
    expect(await store.load('/x')).toEqual(data)
    expect(readdirSync(join(dir, 'projects'))).toHaveLength(1)
  })

  it('skips damaged entries of the recent list and the batch scoreboard', async () => {
    const dir = join(base, 'shape-4')
    mkdirSync(dir)
    writeFileSync(join(dir, 'recent-projects.json'), JSON.stringify([null, { name: 'a' }, { path: '/old', name: 'old', lastOpened: 1 }]))
    const list = await new ProjectStore(dir).touch({ path: '/new', name: 'new', lastOpened: 2 })
    expect(list.map((p) => p.path)).toEqual(['/new', '/old'])
    const run = { id: 'a', createdAt: 1, status: 'running', options: DEFAULT_BATCH_OPTIONS, items: [{ taskId: 'x', status: 'solved' }] }
    writeFileSync(join(dir, 'runs.json'), JSON.stringify([{ ...run, id: 'b', items: [null] }, run]))
    const runs = new BatchStore(join(dir, 'runs.json'))
    await runs.load()
    expect(runs.list().map((r) => r.id)).toEqual(['a'])
  })
})

describe('session-2: a batch run whose LLM Suite goes away', () => {
  it('stops after three server errors in a row, and those tasks stay pending', async () => {
    const h = await harness({ turns: () => ({ content: 'ANSWER: 42' }) })
    let first = true
    h.onEnd(() => {
      if (first) h.client.preparePractice = () => Promise.reject(new TypeError('fetch failed'))
      first = false
    })
    const run = await h.batch({ attempts: 10 })
    expect(run.items[0].status).toBe('solved')
    expect(run.items.slice(1).map((i) => i.status)).toEqual(Array(19).fill('pending'))
    expect(run.items[1].error).toBeUndefined()
    expect(run.status).toBe('stopped')
    expect(run.stopNote).toMatch(/^3 tasks in a row failed with a server or connection error/)
  }, 30_000)

  it('goes on when it is the practice tasks that cannot be prepared, and says why each one failed', async () => {
    const h = await harness({ turns: () => ({ content: 'ANSWER: 42' }) })
    const prepare = h.client.preparePractice.bind(h.client)
    const why = "Practice task a cannot start: the kit's copy of its binary is missing."
    let calls = 0
    h.client.preparePractice = (id) => (++calls <= 3 ? Promise.reject(new ServerError(why, 400)) : prepare(id))
    const run = await h.batch({ attempts: 5 })
    expect(run.items.map((i) => i.status)).toEqual([...Array(3).fill('error'), ...Array(7).fill('solved')])
    expect(run.items[0].error).toBe(why)
    expect(run.stopNote).toBeUndefined()
  }, 30_000)

  it('names the last error when it stops', async () => {
    const h = await harness({})
    h.client.preparePractice = () => Promise.reject(new ServerError('The disk is full.', 500))
    const run = await h.batch({ attempts: 5 })
    expect(run.items.map((i) => i.status)).toEqual(Array(10).fill('pending'))
    expect(run.stopNote).toMatch(/^3 tasks in a row failed.* The last error: The disk is full\.$/)
  }, 30_000)

  it('counts failed model requests too, and only failures in a row', async () => {
    let ended = 0
    // Errors 1 and 2, a good one, then errors for ever.
    const h = await harness({ turns: () => (ended === 2 ? { content: 'ANSWER: 42' } : { status: 400, error: 'broken template' }) })
    h.onEnd(() => ended++)
    const run = await h.batch({ attempts: 5 })
    expect(run.items.map((x) => x.status)).toEqual(['error', 'error', 'solved', ...Array(7).fill('pending')])
    expect(run.status).toBe('stopped')
  }, 30_000)

  it('shows a lost connection in plain words, and the Suite its own sentence', async () => {
    const h = await harness({ turns: () => ({ content: 'ANSWER: 42' }) })
    h.client.preparePractice = () => Promise.reject(new TypeError('fetch failed'))
    const run = await h.batch({ maxTasks: 1 })
    expect(run.items[0].error).toMatch(/^I lost the connection to RulZ LLM Suite/)
  }, 30_000)
})

describe('session-6: a batch task whose model gets stuck', () => {
  const turns: MockOptions['turns'] = (_r, i) => ({ toolCalls: [call('list_files', { path: `d${i}` })] })

  it('counts as a failed try and is told to the Suite', async () => {
    const h = await harness({ turns: () => ({ toolCalls: [call('read_file', { path: 'missing.txt' })] }) })
    const run = await h.batch({ maxTasks: 1 })
    expect(run.items[0]).toMatchObject({ status: 'no-answer', error: 'Stopped: the agent got stuck.' })
    expect(summarize(run)).toMatchObject({ scored: 1, rate: 0 })
    // The task itself still ended as an error.
    expect(h.s.data.tasks[0].outcome).toBe('error')
    expect(h.m.reSessions.filter((r) => r.body.outcome).map((r) => r.body.outcome)).toEqual(['failed'])
  }, 30_000)

  it('also at the step limit, and says nothing to the Suite when the run is not recorded', async () => {
    const h = await harness({ turns }, { settings: { maxSteps: 3 } })
    const run = await h.batch({ maxTasks: 1 }, false)
    expect(run.items[0].status).toBe('no-answer')
    expect(h.m.reSessions.filter((r) => r.body.outcome)).toEqual([])
  }, 30_000)
})
