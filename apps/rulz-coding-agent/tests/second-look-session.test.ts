// "Second look" in the project session: who may be looked at, what reaches the model, and that nothing else changes.
import { copyFileSync, mkdirSync, mkdtempSync, promises as fs, readFileSync, renameSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { REVIEW_BUSY, whyNotFixReview, whyNotReview } from '@shared/history'
import type { AgentEvent, AppSettings, ModelInfo, PromptAnswer, TaskRecord, TimelineItem } from '@shared/types'
import { CODING_HANDS_OFF_CHANNELS } from '../src/main/agent/codingRuns'
import { fixReviewTask, FIX_REVIEW_SHOWN, REVIEW_SYSTEM, reviewReplyTokens } from '../src/main/agent/secondLook'
import { ProjectSession } from '../src/main/agent/session'
import { ProjectSwitcher } from '../src/main/project/projectSwitch'
import { CopySnapshots, GitSnapshots, gitInstalled, type Snapshotter } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore } from '../src/main/project/store'
import { isComputerOnly } from '../src/main/remote/server'
import { RulzClient } from '../src/main/rulz/client'
import { startMockRulz, type MockOptions, type MockRequest, type MockTurn } from './helpers/mockRulz'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-second-look-'))
afterAll(() => rmSync(base, { recursive: true, force: true }))
let counter = 0
const hasGit = await gitInstalled()
const MODEL = 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M'

const call = (name: string, args: unknown) => ({ name, args })
const write = (path: string, content = path): MockTurn => ({ toolCalls: [call('write_file', { path, content, summary: 'Writing' })] })
const done: MockTurn = { content: 'I wrote the file.' }
const found: MockTurn = { content: 'Done: the file was written.\n- Bug: app.js never adds the numbers.\n- Missing: there is no button.\nFINDINGS: 2' }
const fine: MockTurn = { content: 'Done: all of it.\nFINDINGS: 0' }

/** True for a "Second look" request, so a script can answer by what was asked. */
const isReview = (req: MockRequest): boolean => req.body.messages?.[0]?.content === REVIEW_SYSTEM

interface Options {
  settings?: Partial<AppSettings>
  models?: ModelInfo[]
  mock?: Omit<MockOptions, 'turns'>
  useGit?: boolean
}

async function harness(turns: MockTurn[] | ((req: MockRequest, i: number) => MockTurn), opts: Options = {}) {
  const mock = await startMockRulz({ ...opts.mock, turns })
  const n = ++counter
  const root = join(base, `project-${n}`)
  mkdirSync(root, { recursive: true })
  const dataDir = join(base, `data-${n}`)
  const store = new ProjectStore(dataDir)
  const settings: AppSettings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: MODEL, ...opts.settings }
  const events: AgentEvent[] = []
  const ended: ((t: TaskRecord) => void)[] = []
  const trash = async (abs: string): Promise<void> => {
    mkdirSync(join(dataDir, 'trash'), { recursive: true })
    await fs.rename(abs, join(dataDir, 'trash', `${Date.now()}-${basename(abs)}`))
  }
  const reply: { to: (e: AgentEvent & { type: 'prompt' }) => PromptAnswer } = {
    to: (e) =>
      e.prompt!.kind === 'approval' ? { kind: 'approval', decision: 'allow' } : e.prompt!.kind === 'question' ? { kind: 'question', text: 'The blue one.' } : { kind: 'stuck', decision: 'continue' }
  }
  const session: ProjectSession = new ProjectSession(emptyProject(root), {
    client: new RulzClient(() => ({ url: mock.url, apiKey: '' })),
    settings: () => settings,
    store,
    emit: (e) => {
      events.push(e)
      if (e.type === 'prompt' && e.prompt) setTimeout(() => session.answer(e.prompt!.id, reply.to(e)), 5)
      if (e.type === 'task-end') ended.shift()?.(e.task)
    },
    activity: () => undefined,
    models: () => opts.models ?? [{ id: MODEL, loaded: true, loadedContext: 65536 }],
    refreshModels: () => undefined,
    snapshotter: async (): Promise<Snapshotter> => ((opts.useGit ?? hasGit) ? new GitSnapshots(store.snapshotDir(root), root) : new CopySnapshots(store.backupDir(root), root, trash)),
    trash
  })
  const run = (text: string, start: Parameters<ProjectSession['start']>[1] = {}): Promise<TaskRecord> => {
    const end = new Promise<TaskRecord>((resolve) => ended.push(resolve))
    session.start(text, start)
    return end
  }
  return {
    session,
    root,
    events,
    requests: mock.requests,
    settings,
    run,
    nextEnd: () => new Promise<TaskRecord>((resolve) => ended.push(resolve)),
    close: async () => {
      await session.close()
      await mock.close()
    }
  }
}

type Harness = Awaited<ReturnType<typeof harness>>
const notices = (h: Harness) => h.session.data.timeline.filter((i): i is Extract<TimelineItem, { kind: 'notice' }> => i.kind === 'notice')
const lastNotice = (h: Harness) => notices(h).at(-1)!
const reviews = (h: Harness) => h.requests.filter(isReview)
const sentText = (req: MockRequest): string => JSON.stringify(req.body.messages)
/** Everything a review must leave alone. */
const untouched = (s: ProjectSession): string => {
  const { messages, context, tasks } = s.data
  return JSON.stringify({ messages, context, tasks: tasks.map(({ review: _review, cost: _cost, ...rest }) => rest) })
}
async function until(what: () => boolean, ms = 5000): Promise<void> {
  const end = Date.now() + ms
  while (!what()) {
    if (Date.now() > end) throw new Error('timed out')
    await new Promise((r) => setTimeout(r, 10))
  }
}

describe('"Second look": the report', () => {
  it('asks the same model in a fresh request without tools and keeps the report with the task', async () => {
    const h = await harness([write('app.js', 'const sum = 1\n'), done, { ...found, cost: 0.02 }], {
      settings: { modelSampling: { [MODEL]: { temperature: 0.55, thinking: 'off' } } },
      mock: { nCtx: 65536, timings: () => ({ cache_n: 0, prompt_n: 900, predicted_n: 20 }) }
    })
    const task = await h.run('Make a sum app')
    const before = untouched(h.session)
    await h.session.secondLook(task.id)

    const [req] = reviews(h)
    expect(req.body.tools).toBeUndefined()
    expect(req.body.messages!.map((m) => m.role)).toEqual(['system', 'user'])
    expect(req.body.model).toBe(MODEL)
    expect(req.body.max_tokens).toBe(reviewReplyTokens(65536))
    expect(req.body.temperature).toBe(0.55)
    expect(req.body.chat_template_kwargs).toEqual({ enable_thinking: false })
    expect(req.mode).toBe('coding')
    expect(req.rental).toBe('deny')
    expect(sentText(req)).toContain('Make a sum app')
    expect(sentText(req)).toContain('const sum = 1')
    expect(sentText(req)).toContain('I wrote the file.')

    expect(task.review).toMatchObject({ status: 'done', findings: 2, leftOut: [] })
    expect(task.cost).toBeCloseTo(0.02)
    expect(untouched(h.session)).toBe(before)
    expect(h.session.data.tasks).toHaveLength(1)
    expect(h.session.isRunning).toBe(false)
    expect(h.session.busyWith).toBeNull()
    expect(lastNotice(h)).toMatchObject({ review: true, taskId: task.id, tone: 'warn' })
    // The phone app shows the notice's own words.
    expect(lastNotice(h).text).toContain('2 possible problems')
    expect(lastNotice(h).text).toContain('app.js never adds the numbers')
    expect(h.events.filter((e) => e.type === 'review').map((e) => e.type === 'review' && e.review?.taskId)).toEqual([task.id, task.id, undefined])
    await h.close()
  })

  it('says plainly when it found nothing, and "Look again" replaces the report and its one notice', async () => {
    const h = await harness([write('app.js'), done, found, fine])
    const task = await h.run('Make an app')
    await h.session.secondLook(task.id)
    const id = lastNotice(h).id
    await h.session.secondLook(task.id)
    expect(task.review).toMatchObject({ status: 'done', findings: 0 })
    expect(notices(h).filter((n) => n.review)).toHaveLength(1)
    expect(lastNotice(h)).toMatchObject({ id, tone: 'ok', text: "**Second look:** I found nothing wrong by reading the code. I didn't run the app." })
    await h.close()
  })

  it.each([
    ['cut off', { content: 'Done: a lot.\nFINDINGS: 0', finish: 'length' }],
    ['empty', { content: '' }],
    ['without the count', { content: 'Looks fine to me.' }]
  ])('keeps an answer that is %s as not finished, never as all fine', async (_, turn: MockTurn) => {
    const h = await harness([write('app.js'), done, turn])
    const task = await h.run('Make an app')
    await h.session.secondLook(task.id)
    expect(task.review).toMatchObject({ status: 'incomplete' })
    expect(task.review!.why).toBeTruthy()
    expect(lastNotice(h).tone).toBe('warn')
    expect(lastNotice(h).text).toContain('did not finish')
    expect(lastNotice(h).text).not.toContain('nothing wrong')
    await h.close()
  })

  it('stores nothing after a server error, says so, and can be tried again', async () => {
    const h = await harness([write('app.js'), done, { status: 500, error: 'the model fell over' }, fine])
    const task = await h.run('Make an app')
    const before = untouched(h.session)
    await h.session.secondLook(task.id)
    expect(task.review).toBeUndefined()
    expect(lastNotice(h).text).toContain("The second look didn't finish, so there is no report.")
    expect(lastNotice(h).text).toContain('the model fell over')
    expect(lastNotice(h).review).toBeUndefined()
    expect(untouched(h.session)).toBe(before)
    expect(whyNotReview(h.session.data.tasks, task.id, false)).toBeNull()
    await h.session.secondLook(task.id)
    expect(task.review).toMatchObject({ status: 'done' })
    await h.close()
  })

  it('tries once more with less of the changes when the model says it is too long', async () => {
    let asked = 0
    const h = await harness((req) => {
      if (isReview(req)) return asked++ ? fine : { status: 400, error: 'the request exceeds the available context size' }
      return req.body.messages!.some((m) => m.role === 'tool') ? done : write('big.txt', 'a line of the file\n'.repeat(3000))
    }, { mock: { nCtx: 16384 }, models: [{ id: MODEL, loaded: true, loadedContext: 16384 }] })
    const task = await h.run('Write a long file')
    await h.session.secondLook(task.id)
    expect(reviews(h)).toHaveLength(2)
    expect(sentText(reviews(h)[1]).length).toBeLessThan(sentText(reviews(h)[0]).length)
    expect(task.review).toMatchObject({ status: 'done', leftOut: [{ path: 'big.txt' }] })
    await h.close()
  })

  it("tells the reviewer the owner's answers, notes and earlier requests", async () => {
    const ask: MockTurn = { toolCalls: [call('ask_user', { question: 'Which colour?' })] }
    const h = await harness([write('a.txt'), done, ask, write('b.txt'), done, fine])
    await h.run('First request about apples')
    const task = await h.run('Second request about pears')
    h.session.data.memory = 'Always use tabs.'
    // As when the owner pointed at a part of the page for the answer.
    const said = h.session.data.timeline.findLast((i) => i.kind === 'user')!
    Object.assign(said, { pointed: [{ page: 'index.html', path: '/index.html', tag: 'button', label: 'Button "Buy"', text: 'Buy', selector: '#buy', html: '' }] })
    await h.session.secondLook(task.id)
    const text = String(reviews(h)[0].body.messages![1].content)
    expect(text).toContain('First request about apples')
    expect(text).toContain('Second request about pears')
    expect(text).toContain('(asked: Which colour?) The blue one.')
    expect(text).toContain('selector: #buy')
    expect(text).toContain('Always use tabs.')
    await h.close()
  })

  it("sends the approved plan and the owner's own words for a built plan", async () => {
    const h = await harness([write('a.txt'), done, fine])
    const task = await h.run('Build the approved plan', { shown: 'Build this', approvedPlan: '1. Add a list of pears.' })
    await h.session.secondLook(task.id)
    const text = String(reviews(h)[0].body.messages![1].content)
    expect(text).toContain('Add a list of pears.')
    expect(text).toContain('Build the approved plan')
    await h.close()
  })
})

describe('"Second look": what a command did', () => {
  /** There may be no PowerShell here, so what the command does is done while the model "answers". */
  const setup = async (act: (root: string) => void, opts: Options = {}) => {
    let root = ''
    const h = await harness((req, i) => {
      if (isReview(req)) return fine
      if (i > 0) return done
      act(root)
      return { toolCalls: [call('run_command', { command: 'echo ok', reason: 'Trying' }), call('write_file', { path: 'app.js', content: 'const a = 1\n', summary: 'Writing' })] }
    }, opts)
    root = h.root
    return h
  }
  const SECRET = 'APP_LOGIN=correct-horse-9-battery\nNAME=Shop\n'
  const at = (root: string, rel: string) => join(root, rel)

  it.skipIf(!hasGit).each([
    ['renamed', '.env', (root: string) => renameSync(at(root, '.env'), at(root, 'settings.txt')), SECRET],
    ['copied', '.env', (root: string) => copyFileSync(at(root, '.env'), at(root, 'settings.txt')), SECRET],
    ['copied from a subfolder', 'server/.env', (root: string) => copyFileSync(at(root, 'server/.env'), at(root, 'settings.txt')), SECRET],
    ['copied and rewritten', '.env', (root: string) => writeFileSync(at(root, 'settings.txt'), 'a\nb\nlogin: "correct-horse-9-battery"\nc\n'), SECRET],
    ['UTF-16', '.env', (root: string) => writeFileSync(at(root, 'settings.txt'), SECRET), Buffer.from(`\uFEFF${SECRET}`, 'utf16le')]
  ])('a %s private file is not sent under another name', async (_name, file, act, content) => {
    const h = await setup(act)
    mkdirSync(join(h.root, 'server'), { recursive: true })
    writeFileSync(join(h.root, file), content)
    const task = await h.run('Tidy the settings, the login is correct-horse-9-battery')
    expect(task.files.map((f) => f.path)).toContain('settings.txt')
    await h.session.secondLook(task.id)
    expect(reviews(h)).toHaveLength(1)
    expect(sentText(reviews(h)[0])).toContain('settings.txt')
    expect(sentText(reviews(h)[0])).not.toContain('correct-horse-9')
    expect(task.review!.leftOut.map((f) => f.path)).toContain('settings.txt')
    expect(lastNotice(h).tone).toBe('warn')
    await h.close()
  })

  it('without Git, says that files made by commands are not in the report', async () => {
    const h = await setup(() => undefined, { useGit: false })
    const task = await h.run('Make an app')
    await h.session.secondLook(task.id)
    expect(task.review).toMatchObject({ status: 'done', unlisted: true })
    expect(sentText(reviews(h)[0])).toContain('do not call them missing')
    expect(lastNotice(h)).toMatchObject({ tone: 'warn' })
    expect(lastNotice(h).text).toContain("I can't see which files")
    await h.close()
  })

  it('a task started by a button is checked against what it was asked, not the words of the button', async () => {
    const h = await harness([write('app.js'), done, fine])
    const task = await h.run('Repair the total of the pears', { shown: 'Fix this' })
    await h.session.secondLook(task.id)
    expect(sentText(reviews(h)[0])).toContain('Repair the total of the pears')
    await h.close()
  })
})

describe('"Second look": Stop, closing and switching', () => {
  const slow: MockTurn = { ...fine, pause: 1500 }

  it('Stop ends it at once: no report, a plain sentence, everything as before', async () => {
    const h = await harness([write('app.js'), done, { ...fine, delay: 1500 }, fine])
    const task = await h.run('Make an app')
    const before = untouched(h.session)
    const looking = h.session.secondLook(task.id)
    await until(() => reviews(h).length === 1)
    expect(h.session.busyWith).toBe(REVIEW_BUSY)
    expect(h.session.state('p', 0).reviewing).toMatchObject({ taskId: task.id })
    // The computer stays awake for it (index.ts).
    expect([h.session.isRunning, h.session.isReviewing]).toEqual([false, true])
    // Stop on a task is for tasks.
    h.session.stop()
    expect(h.session.busyWith).toBe(REVIEW_BUSY)
    const at = Date.now()
    h.session.stopReview()
    await looking
    expect(Date.now() - at).toBeLessThan(1000)
    expect(task.review).toBeUndefined()
    expect(lastNotice(h).text).toBe('Second look stopped. Nothing was changed.')
    expect(untouched(h.session)).toBe(before)
    expect(h.session.state('p', 0).reviewing).toBeNull()
    expect(h.session.isReviewing).toBe(false)
    expect(h.session.busyWith).toBeNull()
    await h.session.secondLook(task.id)
    expect(task.review).toMatchObject({ status: 'done' })
    await h.close()
  })

  it('refuses a task, undo, run again, delete and another look while it runs', async () => {
    const h = await harness([write('app.js'), done, slow])
    const task = await h.run('Make an app')
    const request = h.session.data.timeline.find((i) => i.kind === 'user')!
    const looking = h.session.secondLook(task.id)
    const busy = `Wait for ${REVIEW_BUSY} to finish first.`
    expect(() => h.session.start('Another thing')).toThrow(busy)
    await expect(h.session.undo(task.id)).rejects.toThrow(busy)
    await expect(h.session.redo(task.id)).rejects.toThrow(busy)
    await expect(h.session.deleteItem(request.id)).rejects.toThrow(busy)
    await expect(h.session.secondLook(task.id)).rejects.toThrow(busy)
    h.session.stopReview()
    await looking
    await h.close()
  })

  it('closing during a review does not wait for the model and stores nothing', async () => {
    const h = await harness([write('app.js'), done, { ...fine, delay: 3000 }])
    const task = await h.run('Make an app')
    const looking = h.session.secondLook(task.id)
    await until(() => reviews(h).length === 1)
    const count = h.session.data.timeline.length
    const at = Date.now()
    await h.session.close()
    await looking
    expect(Date.now() - at).toBeLessThan(1000)
    expect(task.review).toBeUndefined()
    expect(h.session.data.timeline).toHaveLength(count)
    await h.close()
  })

  it('a project switch says to press Stop, and works once stopped', async () => {
    const h = await harness([write('app.js'), done, slow])
    const task = await h.run('Make an app')
    let open: ProjectSession | null = h.session
    const switcher = new ProjectSwitcher<ProjectSession, { stop(): Promise<void> }, string>({
      current: () => ({ session: open, runner: null }),
      release: () => (open = null),
      guard: () => undefined,
      dropUploads: () => undefined,
      already: () => null,
      create: async (abs) => abs
    })
    const looking = h.session.secondLook(task.id)
    await expect(switcher.open('elsewhere')).rejects.toThrow('press Stop first')
    expect(open).toBe(h.session)
    h.session.stopReview()
    await looking
    await expect(switcher.open('elsewhere')).resolves.toBe('elsewhere')
    await h.close()
  })
})

describe('"Second look": what comes after', () => {
  it('the next task works and its requests hold nothing of the review', async () => {
    const h = await harness([write('app.js'), done, found, write('b.txt'), done])
    const first = await h.run('Make an app')
    await h.session.secondLook(first.id)
    const next = await h.run('Add another file')
    expect(next.outcome).toBe('done')
    for (const req of h.requests.slice(-2)) expect(sentText(req)).not.toContain('never adds the numbers')
    expect(first.review).toBeDefined()
    // Only the latest task.
    await expect(h.session.secondLook(first.id)).rejects.toThrow('only take a second look at your latest task')
    expect(() => h.session.fixReview(first.id)).toThrow('out of date')
    await h.close()
  })

  it('"Fix these" starts a normal task from the problem lines', async () => {
    const h = await harness([write('app.js'), done, found, write('app.js', 'fixed'), done])
    const task = await h.run('Make an app')
    await h.session.secondLook(task.id)
    const end = h.nextEnd()
    h.session.fixReview(task.id)
    const fix = await end
    expect(fix.outcome).toBe('done')
    expect(fix.unattended).toBeUndefined()
    expect(h.session.data.timeline.find((i) => i.kind === 'user' && i.taskId === fix.id)).toMatchObject({ text: FIX_REVIEW_SHOWN })
    const sent = h.requests.at(-2)!.body.messages!.filter((m) => m.role === 'user').at(-1)!.content
    expect(sent).toContain(fixReviewTask(task.review!))
    await h.close()
  })

  it('"Fix these" is refused when there is nothing to fix', async () => {
    const h = await harness([write('app.js'), done, fine])
    const task = await h.run('Make an app')
    expect(() => h.session.fixReview(task.id)).toThrow('That report is gone.')
    await h.session.secondLook(task.id)
    expect(() => h.session.fixReview(task.id)).toThrow('nothing to fix')
    await h.close()
  })

  it('Undo removes the report and its notice; Undo and Continue work as before', async () => {
    const h = await harness([write('app.js'), done, found])
    const task = await h.run('Make an app')
    await h.session.secondLook(task.id)
    await h.session.undo(task.id)
    expect(task.undone).toBe(true)
    expect(task.review).toBeUndefined()
    expect(notices(h).some((n) => n.review)).toBe(false)
    await expect(h.session.secondLook(task.id)).rejects.toThrow('undone')
    await h.close()
  })

  it('a reply can be deleted and the report stays; the request cannot until the task is undone', async () => {
    const h = await harness([write('app.js'), done, found])
    const task = await h.run('Make an app')
    await h.session.secondLook(task.id)
    const items = () => h.session.data.timeline
    await expect(h.session.deleteItem(items().find((i) => i.kind === 'user')!.id)).rejects.toThrow('Undo it first')
    await h.session.deleteItem(items().find((i) => i.kind === 'assistant')!.id)
    expect(task.review).toBeDefined()
    await h.close()
  })

  it('Run again removes the report with the exchange it replaces', async () => {
    const h = await harness([write('app.js'), done, found, write('app.js', 'two'), done])
    const task = await h.run('Make an app')
    await h.session.secondLook(task.id)
    const end = h.nextEnd()
    await h.session.redo(task.id)
    const again = await end
    expect(again.outcome).toBe('done')
    expect(h.session.data.tasks.every((t) => !t.review)).toBe(true)
    expect(notices(h).some((n) => n.review)).toBe(false)
    await h.close()
  })
})

describe('"Second look": private files', () => {
  it('never sends a .env, nor what a link to it, to outside the project or to nowhere leads to', async () => {
    const outside = join(base, 'outside-secret.txt')
    writeFileSync(outside, 'SECRET-OUTSIDE')
    const h = await harness([
      { toolCalls: ['.env', 'link.txt', 'out.txt', 'gone.txt', 'dir/key.txt', 'app.js'].map((p) => call('write_file', { path: p, content: `plain ${p}`, summary: 'Writing' })) },
      done,
      fine
    ])
    const task = await h.run('Make the files')
    writeFileSync(join(h.root, '.env'), 'SECRET-ENV')
    mkdirSync(join(h.root, '.ssh'))
    writeFileSync(join(h.root, '.ssh', 'key.txt'), 'SECRET-SSH')
    for (const name of ['link.txt', 'out.txt', 'gone.txt']) rmSync(join(h.root, name), { force: true })
    symlinkSync(join(h.root, '.env'), join(h.root, 'link.txt'))
    symlinkSync(outside, join(h.root, 'out.txt'))
    symlinkSync(join(h.root, 'nowhere'), join(h.root, 'gone.txt'))
    rmSync(join(h.root, 'dir'), { recursive: true })
    symlinkSync(join(h.root, '.ssh'), join(h.root, 'dir'), 'dir')
    expect(task.files.map((f) => f.path).sort()).toEqual(['.env', 'app.js', 'dir/key.txt', 'gone.txt', 'link.txt', 'out.txt'])

    await h.session.secondLook(task.id)
    const text = sentText(reviews(h)[0])
    expect(text).not.toContain('SECRET')
    expect(text).toContain('plain app.js')
    expect(task.review!.leftOut.sort((a, b) => a.path.localeCompare(b.path))).toEqual(
      ['.env', 'dir/key.txt', 'gone.txt', 'link.txt', 'out.txt'].map((path) => ({ path, why: 'sensitive' }))
    )
    await h.close()
  })

  it('does not ask the model when no changed file may be shown', async () => {
    const h = await harness([write('.env', 'KEY=SECRET'), done])
    const task = await h.run('Save my key')
    await h.session.secondLook(task.id)
    expect(reviews(h)).toHaveLength(0)
    expect(task.review).toMatchObject({ status: 'incomplete', findings: 0, leftOut: [{ path: '.env', why: 'sensitive' }] })
    await h.close()
  })
})

describe('"Second look": rented computers and OpenRouter', () => {
  const cases: [string, Partial<ModelInfo>, 'modelRental' | 'modelCloud'][] = [
    ['a rented computer', { rental: { label: null, reconnecting: false } }, 'modelRental'],
    ['OpenRouter', { cloud: { provider: 'Qwen', free: false } }, 'modelCloud']
  ]

  it.each(cases)("sends nothing to a model on %s without the owner's choice of it", async (_, where, yes) => {
    let moved = false
    const local: ModelInfo = { id: MODEL, loaded: true, loadedContext: 65536 }
    const h = await harness([write('app.js'), done, fine], {
      // The model moves after the task ran on this computer.
      get models() {
        return [moved ? { ...local, ...where } : local]
      }
    })
    const task = await h.run('Make an app')
    moved = true
    const count = h.requests.length
    await h.session.secondLook(task.id)
    expect(h.requests).toHaveLength(count)
    expect(task.review).toBeUndefined()
    expect(lastNotice(h).text).toContain("The second look didn't finish")

    h.settings[yes] = true
    await h.session.secondLook(task.id)
    expect(reviews(h)).toHaveLength(1)
    // As for a task: a rental the owner chose, and OpenRouter (no rental), go without the header that refuses rentals.
    expect(reviews(h)[0].rental).toBeUndefined()
    await h.close()
  })
})

describe('"Second look": which tasks', () => {
  const task = (over: Partial<TaskRecord> = {}): TaskRecord => ({
    id: 't',
    title: 'T',
    startedAt: 1,
    outcome: 'done',
    files: [{ path: 'a', change: 'created' }],
    steps: [],
    snapshot: { kind: 'git', commit: 'c' },
    ...over
  })
  const why = (over: Partial<TaskRecord>): string | null => whyNotReview([task(over)], 't', false)

  it('only the latest finished task that changed files, with a restore point, started by the owner', () => {
    expect(why({})).toBeNull()
    expect(why({ request: { text: 'x', approvedPlan: 'p' } })).toBeNull()
    expect(whyNotReview([task()], 't', true)).toBeTruthy()
    expect(whyNotReview([task(), task({ id: 'u' })], 't', false)).toBeTruthy()
    const not: Partial<TaskRecord>[] = [
      { outcome: 'stopped' },
      { outcome: 'error' },
      { undone: true },
      { files: [] },
      { snapshot: undefined },
      { unattended: true },
      { re: {} as TaskRecord['re'] },
      { request: { text: 'x', readOnly: 'ask' } },
      { request: { text: 'x', check: true } },
      { request: { text: 'x', howToRun: true } },
      { request: { text: 'x', share: true } },
      { request: { text: 'x', savedChecks: ['c1'] } }
    ]
    for (const over of not) expect(why(over), JSON.stringify(over)).toBeTruthy()
  })

  it('marks a batch run\'s task as nobody watching', async () => {
    const h = await harness([write('a.txt'), done])
    const batch = await h.run('From a batch', { batch: true })
    expect(batch.unattended).toBe(true)
    await expect(h.session.secondLook(batch.id)).rejects.toThrow("isn't possible")
    await h.close()
  })

  it('"Fix these" needs a report with problems', () => {
    const review = { at: 1, status: 'done' as const, text: '', findings: 1, leftOut: [] }
    expect(whyNotFixReview([task({ review })], 't', false)).toBeNull()
    expect(whyNotFixReview([task({ review }), task({ id: 'u', files: [] })], 't', false)).toBeNull()
    expect(whyNotFixReview([task({ review }), task({ id: 'u' })], 't', false)).toBeTruthy()
    expect(whyNotFixReview([task({ review: { ...review, findings: 0 } })], 't', false)).toBeTruthy()
  })
})

describe('"Second look": only this computer', () => {
  const main = readFileSync(new URL('../src/main/index.ts', import.meta.url), 'utf8')

  it.each(['review:start', 'review:stop', 'review:fix'])('%s is refused to phones and to coding practice, and checks the session', (channel) => {
    expect(isComputerOnly(channel)).toBe(true)
    expect(CODING_HANDS_OFF_CHANNELS).toContain(channel)
    const body = main.slice(main.indexOf(`handle('${channel}'`)).split('\n  })')[0]
    expect(body).toContain('assertIdle()')
    expect(body).toContain('requireSession(path)')
  })
})
