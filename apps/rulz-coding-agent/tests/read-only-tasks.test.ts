// "Just ask" and "Plan first": they only read, take no restore point, every Undo passes over them, and "Build this"
// turns an approved plan into a normal task.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync, promises as fs } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterAll, describe, expect, it, vi } from 'vitest'
import { contentText } from '@shared/content'
import { DEFAULT_SETTINGS, MAX_PLAN_CHARS } from '@shared/defaults'
import type { AgentEvent, AppSettings, PromptAnswer, TaskRecord, TimelineItem } from '@shared/types'
import { AttachmentStore } from '../src/main/agent/attachments'
import { CODING_HANDS_OFF_CHANNELS } from '../src/main/agent/codingRuns'
import * as commands from '../src/main/agent/commands'
import { askTask, buildPlanTask, planTask } from '../src/main/agent/prompt'
import type { SavedCheck } from '../src/main/agent/savedChecks'
import { ProjectSession, readOnlyArgument, type SessionDeps } from '../src/main/agent/session'
import { ToolServers } from '../src/main/mcp/toolServers'
import { CopySnapshots, GitSnapshots, gitInstalled, type Snapshotter } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore } from '../src/main/project/store'
import { isComputerOnly } from '../src/main/remote/server'
import { RulzClient } from '../src/main/rulz/client'
import { fakeToolConfig } from './helpers/fakeTools'
import { startMockRulz, type MockRequest, type MockTurn } from './helpers/mockRulz'
import { buildPdf, InProcessPdfReader } from './helpers/pdfBuilder'

// Watched, so a command that slipped past the refusal is seen even where it could not run.
vi.mock('../src/main/agent/commands', async (original) => {
  const real = await original<typeof import('../src/main/agent/commands')>()
  return { ...real, runCommand: vi.fn(real.runCommand) }
})

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-readonly-'))
afterAll(() => rmSync(base, { recursive: true, force: true }))
let counter = 0
const hasGit = await gitInstalled()

interface HarnessOptions {
  useGit?: boolean
  checkPage?: SessionDeps['checkPage']
  toolServers?: SessionDeps['toolServers']
  settings?: Partial<AppSettings>
  vision?: boolean
  /** The restore point fails: for a read-only task it must never even be asked. */
  noRestorePoint?: boolean
}

async function harness(turns: MockTurn[] | ((req: MockRequest, i: number) => MockTurn), opts: HarnessOptions = {}) {
  const mock = await startMockRulz({ turns, ...(opts.vision === undefined ? {} : { vision: opts.vision }) })
  const n = ++counter
  const root = join(base, `project-${n}`)
  mkdirSync(root, { recursive: true })
  const dataDir = join(base, `data-${n}`)
  const store = new ProjectStore(dataDir)
  const reader = new InProcessPdfReader()
  const attachments = new AttachmentStore(dataDir, reader)
  const settings: AppSettings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M', ...opts.settings }
  const events: AgentEvent[] = []
  const ended: ((t: TaskRecord) => void)[] = []
  const trash = async (abs: string): Promise<void> => {
    mkdirSync(join(dataDir, 'trash'), { recursive: true })
    await fs.rename(abs, join(dataDir, 'trash', `${Date.now()}-${basename(abs)}`))
  }
  const snapshotter = vi.fn(async (): Promise<Snapshotter> => {
    if (opts.noRestorePoint) throw new Error('git broke')
    return (opts.useGit ?? hasGit) ? new GitSnapshots(store.snapshotDir(root), root) : new CopySnapshots(store.backupDir(root), root, trash)
  })
  const prompts: string[] = []
  const reply: { to: (e: AgentEvent & { type: 'prompt' }) => PromptAnswer | null } = {
    to: (e) =>
      e.prompt!.kind === 'approval'
        ? { kind: 'approval', decision: 'allow' }
        : e.prompt!.kind === 'question'
          ? { kind: 'question', text: 'The blue one.' }
          : { kind: 'stuck', decision: 'continue' }
  }
  const session: ProjectSession = new ProjectSession(emptyProject(root), {
    client: new RulzClient(() => ({ url: mock.url, apiKey: '' })),
    settings: () => settings,
    store,
    emit: (e) => {
      events.push(e)
      if (e.type === 'prompt' && e.prompt) {
        prompts.push(e.prompt.kind)
        const answer = reply.to(e)
        if (answer) setTimeout(() => session.answer(e.prompt!.id, answer), 5)
      }
      if (e.type === 'task-end') ended.shift()?.(e.task)
    },
    activity: () => undefined,
    models: () => [
      { id: settings.model, loaded: true, loadedContext: 65536 },
      { id: 'another-model', loaded: false }
    ],
    refreshModels: () => undefined,
    snapshotter,
    trash,
    checkPage: opts.checkPage,
    toolServers: opts.toolServers,
    pdf: { reader, attachments }
  })
  const nextEnd = (): Promise<TaskRecord> => new Promise((resolve) => ended.push(resolve))
  return {
    session,
    root,
    store,
    events,
    prompts,
    reply,
    snapshotter,
    attachments,
    requests: mock.requests,
    nextEnd,
    run: (text: string, start: Parameters<ProjectSession['start']>[1] = {}) => {
      const done = nextEnd()
      session.start(text, start)
      return done
    },
    pdf: async (name = 'spec.pdf') => {
      const file = join(base, `${n}-${name}`)
      writeFileSync(file, buildPdf([['The list is blue.']]))
      return attachments.attachPath(root, file)
    },
    close: async () => {
      await session.close()
      await mock.close()
    }
  }
}

const call = (name: string, args: unknown) => ({ name, args })
const write = (path: string, content = path): MockTurn => ({ toolCalls: [call('write_file', { path, content, summary: 'Writing' })] })
const done: MockTurn = { content: 'Done.' }
const PLAN = 'I looked at the files.\n\nPLAN:\n1. Add a button.\n2. Make it save.'
const STEPS = '1. Add a button.\n2. Make it save.'
const plan: MockTurn = { content: PLAN }

type Body = MockRequest['body']
const toolNames = (body: Body): string[] => (body.tools as { function: { name: string } }[]).map((t) => t.function.name).sort()
const userTexts = (body: Body): string[] => body.messages!.filter((m) => m.role === 'user').map((m) => (typeof m.content === 'string' ? m.content : JSON.stringify(m.content)))
const lastUser = (body: Body): string => userTexts(body).at(-1)!
const results = (body: Body): string[] => body.messages!.filter((m) => m.role === 'tool').map((m) => m.content)
const notices = (s: ProjectSession, taskId: string) => s.data.timeline.filter((i): i is Extract<TimelineItem, { kind: 'notice' }> => i.kind === 'notice' && i.taskId === taskId)
const userItem = (s: ProjectSession, taskId: string) => s.data.timeline.find((i): i is Extract<TimelineItem, { kind: 'user' }> => i.kind === 'user' && i.taskId === taskId)!
const statuses = (events: AgentEvent[]): string[] => events.flatMap((e) => (e.type === 'status' && e.status.phase !== 'idle' ? [e.status.text] : []))

const ASK_TOOLS = ['ask_user', 'find_files', 'list_files', 'read_file', 'read_pdf', 'search_text']
const ASK_NOTICE = "This answer comes from reading your project's files. I didn't run or change anything."
const PLAN_NOTICE = 'Here is my plan. Press **Review plan** to read or change it, then let me build it.'
/** Only the wrapper of a read-only request says this. */
const LIMITS = /you can only READ the project/

describe('the mode sent with "task:start"', () => {
  it('is nothing, "ask" or "plan"; anything else is refused with a sentence', () => {
    expect(readOnlyArgument(undefined)).toBeUndefined()
    // The phone sends its arguments as JSON, where a missing one is null.
    expect(readOnlyArgument(null)).toBeUndefined()
    expect(readOnlyArgument('ask')).toBe('ask')
    expect(readOnlyArgument('plan')).toBe('plan')
    for (const bad of ['build', '', 'Ask', 0, false, {}, ['ask']]) expect(() => readOnlyArgument(bad), JSON.stringify(bad)).toThrow(/Just ask/)
  })

  it('"task:buildPlan" is for this computer only and waits while a coding practice run goes', () => {
    expect(isComputerOnly('task:buildPlan')).toBe(true)
    expect(CODING_HANDS_OFF_CHANNELS.has('task:buildPlan')).toBe(true)
    const index = readFileSync(join(__dirname, '..', 'src', 'main', 'index.ts'), 'utf8')
    expect(index).toContain("handle('task:buildPlan'")
  })
})

describe('a read-only task can only read', () => {
  it.each(['ask', 'plan'] as const)('"%s" is offered exactly the reading tools, even with tool servers and saved checks set up', async (mode) => {
    const servers = new ToolServers(fakeToolConfig(base))
    const start = vi.spyOn(servers, 'start')
    const h = await harness([plan], { toolServers: servers, checkPage: async () => Promise.reject(new Error('no')), vision: true })
    try {
      await h.run('What is this?', { readOnly: mode })
      expect(toolNames(h.requests[0].body)).toEqual(ASK_TOOLS)
      expect(h.requests[0].body.messages![0].content).not.toContain('## Extra tools')
      expect(start).not.toHaveBeenCalled()
    } finally {
      await h.close()
      await servers.dispose()
    }
  }, 60_000)

  it.each(['ask', 'plan'] as const)('"%s": every other tool is refused before anything happens', async (mode) => {
    const servers = new ToolServers(fakeToolConfig(base))
    const start = vi.spyOn(servers, 'start')
    const outside = vi.spyOn(servers, 'call')
    const checkPage = vi.fn(async () => Promise.reject(new Error('no')))
    const calls = [
      call('write_file', { path: 'new.txt', content: 'x' }),
      call('edit_file', { path: 'keep.txt', old_text: 'keep', new_text: 'gone' }),
      call('delete_path', { path: 'keep.txt' }),
      call('run_command', { command: 'echo x > ran.txt' }),
      call('start_background_command', { command: 'echo x > ran.txt' }),
      call('check_background_command', { id: 'bg1' }),
      call('stop_background_command', { id: 'bg1' }),
      call('check_page', { page: 'index.html' }),
      call('save_check', { name: 'Adding', page: 'index.html', actions: '[{"do":"click","target":"Add"}]', expect_text: '["milk"]' }),
      call('load_skill', { name: 'anything' }),
      call('set_plan', { items: ['[ ] one'] }),
      call('find_tools', { query: 'letters' }),
      call('load_tools', { names: ['fake__count_letters'] }),
      call('fake__count_letters', { text: 'abc' }),
      call('format_disk', {}),
      // Broken arguments: the refusal still comes first, not the argument error.
      call('write_file', '{"path": "new.txt", "content": ')
    ]
    const h = await harness([{ toolCalls: calls }, plan], { toolServers: servers, checkPage, settings: { approval: 'handsoff' } })
    try {
      writeFileSync(join(h.root, 'keep.txt'), 'keep')
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      vi.mocked(commands.runCommand).mockClear()
      const background = vi.spyOn(h.session.background, 'run')
      const task = await h.run('Do things', { readOnly: mode })
      expect(task.outcome).toBe('done')
      expect(readFileSync(join(h.root, 'keep.txt'), 'utf8')).toBe('keep')
      expect(existsSync(join(h.root, 'new.txt'))).toBe(false)
      expect(existsSync(join(h.root, 'ran.txt'))).toBe(false)
      expect(commands.runCommand).not.toHaveBeenCalled()
      expect(background).not.toHaveBeenCalled()
      expect(start).not.toHaveBeenCalled()
      expect(outside).not.toHaveBeenCalled()
      expect(checkPage).not.toHaveBeenCalled()
      expect(h.prompts.filter((p) => p === 'approval')).toEqual([])
      expect(task.plan).toBeUndefined()
      expect(h.session.data.checks).toBeUndefined()
      expect(task.files).toEqual([])
      expect(task.steps.map((s) => s.tool)).toEqual(calls.map((c) => c.name))
      expect(task.steps.every((s) => s.status === 'refused')).toBe(true)
      const texts = results(h.requests[1].body)
      expect(texts).toHaveLength(calls.length)
      for (const t of texts) {
        expect(t).toMatch(/only reads your project/)
        expect(t).toContain('list_files, find_files, search_text, read_file, read_pdf and ask_user')
        if (mode === 'plan') expect(t).toContain('Put that work in your plan')
        else expect(t).not.toContain('your plan')
      }
    } finally {
      await h.close()
      await servers.dispose()
    }
  }, 60_000)

  it('reads files and asks the owner, and "Plan first" asks at most 3 times', async () => {
    const q = (n: number) => call('ask_user', { question: `Question ${n}?` })
    const h = await harness([{ toolCalls: [call('read_file', { path: 'a.txt' })] }, { toolCalls: [q(1), q(2), q(3), q(4)] }, plan])
    try {
      writeFileSync(join(h.root, 'a.txt'), 'hello there')
      const task = await h.run('Plan it', { readOnly: 'plan' })
      expect(results(h.requests[1].body)[0]).toContain('hello there')
      expect(h.prompts).toEqual(['question', 'question', 'question'])
      const texts = results(h.requests[2].body)
      expect(texts.slice(1, 4).every((t) => t.includes('The blue one.'))).toBe(true)
      expect(texts[4]).toMatch(/3 questions.*best assumption.*name the assumption/s)
      expect(task.steps.at(-1)).toMatchObject({ tool: 'ask_user', status: 'refused' })
      // The limit is each task's own.
      expect(task.proposal).toBe(STEPS)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('has no limit on questions outside "Plan first"', async () => {
    const q = (n: number) => call('ask_user', { question: `Question ${n}?` })
    const h = await harness([{ toolCalls: [q(1), q(2), q(3), q(4)] }, done])
    try {
      await h.run('Tell me', { readOnly: 'ask' })
      expect(h.prompts).toHaveLength(4)
    } finally {
      await h.close()
    }
  }, 60_000)

  it.each(['done', 'stopped', 'error'] as const)('takes no restore point and is marked unchanged when it ends %s', async (how) => {
    const turns: MockTurn[] = how === 'error' ? [{ status: 500, error: 'broken' }] : how === 'stopped' ? [{ content: 'Hi.', delay: 300 }] : [done]
    const h = await harness(turns, { noRestorePoint: true })
    try {
      const ended = h.run('What is this?', { readOnly: 'ask' })
      expect(h.session.data.tasks[0].unchanged).toBe(true)
      if (how === 'stopped') setTimeout(() => h.session.stop(), 50)
      const task = await ended
      expect(task.outcome).toBe(how)
      expect(h.snapshotter).not.toHaveBeenCalled()
      expect(task.snapshot).toBeUndefined()
      expect(task.unchanged).toBe(true)
      expect(statuses(h.events).join('\n')).not.toMatch(/restore point/)
      expect(notices(h.session, task.id).map((i) => i.text).join('\n')).not.toMatch(/restore point|Undo/)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('runs no saved checks, says nothing about them, and the next normal task does', async () => {
    const saved: SavedCheck = { v: 1, id: 'c0', name: 'Adding', page: { kind: 'file', path: 'index.html' }, actions: [{ do: 'click', target: 'Add' }], expectText: ['milk'], expectAbsent: [], createdBy: 'earlier', createdAt: 1 }
    const checkPage = vi.fn(async (target: { url: string }) => ({ url: target.url, title: 'List', messages: [], failedRequests: [], text: 'milk', controls: [], visuals: 0, steps: [] }))
    const h = await harness([done, write('a.txt'), done], { checkPage: checkPage as SessionDeps['checkPage'] })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      h.session.data.checks = [saved]
      await h.run('What is this?', { readOnly: 'ask' })
      expect(checkPage).not.toHaveBeenCalled()
      expect(lastUser(h.requests[0].body)).not.toContain('c0')
      expect(h.requests[0].body.messages![0].content).not.toContain('save_check')
      await h.run('Write a')
      expect(lastUser(h.requests[1].body)).toContain('c0')
      expect(checkPage).toHaveBeenCalledTimes(1)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('leaves the loaded tools alone, and the next normal task may write and hears no read-only rule', async () => {
    const servers = new ToolServers(fakeToolConfig(base))
    const h = await harness([{ toolCalls: [call('load_tools', { names: ['fake__count_letters'] })] }, done, { content: 'It is a list.' }, write('b.txt'), done], { toolServers: servers })
    try {
      await h.run('Load a tool')
      await h.run('What is this?', { readOnly: 'ask' })
      expect(toolNames(h.requests[2].body)).toEqual(ASK_TOOLS)
      await h.run('Write b')
      const body = h.requests[3].body
      expect(toolNames(body)).toEqual(expect.arrayContaining(['write_file', 'run_command', 'fake__count_letters']))
      expect(lastUser(body)).not.toMatch(LIMITS)
      // Nor does the earlier request still carry it: a summary of it could make the model believe the limit holds.
      expect(userTexts(body).join('\n')).not.toMatch(LIMITS)
      expect(userTexts(body).join('\n')).toContain('What is this?')
      expect(existsSync(join(h.root, 'b.txt'))).toBe(true)
    } finally {
      await h.close()
      await servers.dispose()
    }
  }, 60_000)

  it.each(['ask', 'plan'] as const)('a stopped "%s" without a reply does not pass its limits on to the next request', async (mode) => {
    const h = await harness([{ content: 'late', delay: 300 }, done])
    try {
      const ended = h.run('First question', { readOnly: mode, attachments: [await h.pdf()] })
      setTimeout(() => h.session.stop(), 50)
      await ended
      await h.run('Now build it')
      const sent = lastUser(h.requests.at(-1)!.body)
      expect(sent).toContain('Now build it')
      expect(sent).toContain('First question')
      expect(sent).not.toMatch(LIMITS)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('is not offered help from another model when stuck', async () => {
    const bad = call('write_file', { path: 'x', content: 'x' })
    const h = await harness([{ toolCalls: [bad, bad, bad] }, done])
    try {
      await h.run('Do it', { readOnly: 'ask' })
      const prompts = h.events.flatMap((e) => (e.type === 'prompt' && e.prompt?.kind === 'stuck' ? [e.prompt] : []))
      expect(prompts).toHaveLength(1)
      expect(prompts[0]).not.toHaveProperty('others')
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe('what a read-only request keeps', () => {
  it.each(['ask', 'plan'] as const)('"%s": the model gets the wrapped words, the conversation the words', async (mode) => {
    const wrap = mode === 'ask' ? askTask : planTask
    const h = await harness([plan])
    try {
      const task = await h.run('  How does saving work?  ', { readOnly: mode })
      expect(lastUser(h.requests[0].body)).toContain(wrap('How does saving work?'))
      expect(task.title).toBe('How does saving work?')
      expect(userItem(h.session, task.id)).toMatchObject({ text: 'How does saving work?', mode })
      expect(task.request).toMatchObject({ text: 'How does saving work?', readOnly: mode })
    } finally {
      await h.close()
    }
  }, 30_000)

  it('works with only attached files, and starts nothing with neither text nor files', async () => {
    const h = await harness([done])
    try {
      h.session.start('   ', { readOnly: 'ask' })
      expect(h.session.data.tasks).toEqual([])
      const task = await h.run('', { readOnly: 'ask', attachments: [await h.pdf()] })
      expect(userItem(h.session, task.id).text).toBe('Attached 1 PDF')
      expect(task.request).toMatchObject({ text: '', readOnly: 'ask' })
      expect(lastUser(h.requests[0].body)).toContain(askTask(''))
      expect(lastUser(h.requests[0].body)).not.toContain('Attached 1 PDF')
    } finally {
      await h.close()
    }
  }, 30_000)
})

describe('how a read-only task ends', () => {
  it('"Just ask" says the answer comes from reading', async () => {
    const h = await harness([{ reasoning: 'thinking', content: 'It saves to a file.' }])
    try {
      const task = await h.run('How does saving work?', { readOnly: 'ask' })
      expect(notices(h.session, task.id).at(-1)).toMatchObject({ text: ASK_NOTICE, tone: 'info' })
      expect(task.proposal).toBeUndefined()
    } finally {
      await h.close()
    }
  }, 30_000)

  it('"Just ask" says nothing of the sort when the answer was cut off or never came', async () => {
    const cut: MockTurn = { content: 'It saves', finish: 'length' }
    const h = await harness([cut, cut, cut, cut, { toolCalls: [call('list_files', {})] }, {}, {}, {}, {}])
    try {
      const first = await h.run('How?', { readOnly: 'ask' })
      const second = await h.run('And now?', { readOnly: 'ask' })
      for (const t of [first, second]) expect(notices(h.session, t.id).map((n) => n.text)).not.toContain(ASK_NOTICE)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('"Plan first" keeps the plan without the thinking, on the task the screens get and on disk', async () => {
    const h = await harness([{ reasoning: 'PLAN:\nsecret thought', content: `<think>PLAN:\nanother</think>\n${PLAN}` }])
    try {
      const task = await h.run('Add saving', { readOnly: 'plan' })
      expect(task.proposal).toBe(STEPS)
      expect(h.events.find((e) => e.type === 'task-end')).toMatchObject({ task: { proposal: STEPS } })
      expect(notices(h.session, task.id).at(-1)).toMatchObject({ text: PLAN_NOTICE, tone: 'ok', reviewPlan: true })
      // Saved by the task's own end, which comes right after 'task-end'.
      await vi.waitFor(async () => expect((await h.store.load(h.root)).tasks[0]?.proposal).toBe(STEPS))
    } finally {
      await h.close()
    }
  }, 30_000)

  it('"Plan first" keeps the whole of a plan that took two replies, cut to the longest allowed', async () => {
    const h = await harness([{ content: 'PLAN:\n1. First.', finish: 'length' }, { content: '2. Second.' }, { content: `PLAN:\n${'a'.repeat(MAX_PLAN_CHARS + 500)}` }])
    try {
      expect((await h.run('Add saving', { readOnly: 'plan' })).proposal).toBe('1. First.\n2. Second.')
      const long = await h.run('A long one', { readOnly: 'plan' })
      expect(long.proposal).toHaveLength(MAX_PLAN_CHARS)
      // The owner approves this text, so they must know its end is missing.
      expect(notices(h.session, long.id).at(-1)).toMatchObject({ text: expect.stringMatching(/too long.*end is missing/), tone: 'warn', reviewPlan: true })
    } finally {
      await h.close()
    }
  }, 30_000)

  it('"Plan first" keeps the plan when a note during it gets one more reply, but a new list replaces it', async () => {
    const short = 'Noted, I will keep it blue.'
    const fresh = 'Here it is again:\n1. Add a blue button.\n2. Make it save.'
    const h = await harness([{ content: PLAN, delay: 300 }, { content: short }, { content: PLAN, delay: 300 }, { content: fresh }])
    try {
      for (const [last, kept] of [[short, STEPS], [fresh, fresh]]) {
        const ended = h.run('Add saving', { readOnly: 'plan' })
        const before = h.requests.length
        await vi.waitFor(() => expect(h.requests.length).toBeGreaterThan(before))
        h.session.addNote('Keep it blue')
        const task = await ended
        expect(contentText(h.session.data.messages.at(-1)!.content)).toBe(last)
        expect(task.proposal).toBe(kept)
      }
    } finally {
      await h.close()
    }
  }, 30_000)

  it('"Plan first" warns when no plan came, and never takes a question for one', async () => {
    const cut: MockTurn = { content: 'PLAN:\n1. Half', finish: 'length' }
    const h = await harness([cut, cut, cut, cut, { toolCalls: [call('ask_user', { question: 'Which colour?' })] }, {}, {}, {}, {}])
    try {
      for (const task of [await h.run('One', { readOnly: 'plan' }), await h.run('Two', { readOnly: 'plan' })]) {
        expect(task.outcome).toBe('done')
        expect(task.proposal).toBeUndefined()
        const last = notices(h.session, task.id).at(-1)!
        expect(last).toMatchObject({ tone: 'warn', text: expect.stringContaining('plan') })
        expect(last.reviewPlan).toBeUndefined()
      }
    } finally {
      await h.close()
    }
  }, 60_000)

  it.each(['stopped', 'error'] as const)('"Plan first" keeps no plan from a task that ends %s', async (how) => {
    const first: MockTurn = { content: PLAN, toolCalls: [call('list_files', {})] }
    const h = await harness([first, how === 'error' ? { status: 500, error: 'broken' } : { content: 'x', delay: 2000 }])
    try {
      const ended = h.run('Add saving', { readOnly: 'plan' })
      if (how === 'stopped') await vi.waitFor(() => expect(h.requests).toHaveLength(2)).then(() => h.session.stop())
      const task = await ended
      expect(task.outcome).toBe(how)
      expect(task.proposal).toBeUndefined()
      expect(notices(h.session, task.id).some((n) => n.reviewPlan)).toBe(false)
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe('"Build this"', () => {
  it('starts a normal task with the request, the approved plan and the attachments', async () => {
    const h = await harness([plan, write('a.txt'), done])
    try {
      const pdf = await h.pdf()
      const planned = await h.run('Add saving', { readOnly: 'plan', attachments: [pdf] })
      const ended = h.nextEnd()
      const ready = vi.fn()
      await h.session.buildPlan(planned.id, '  1. Add a red button.  ', ready)
      const built = await ended
      expect(ready).toHaveBeenCalledTimes(1)
      expect(built.request).toEqual(expect.objectContaining({ text: 'Add saving', approvedPlan: '1. Add a red button.', attachments: [pdf.id] }))
      expect(built.request!.readOnly).toBeUndefined()
      expect(userItem(h.session, built.id)).toMatchObject({ text: 'Add saving', mode: 'build', attachments: [{ id: pdf.id }] })
      const body = h.requests[1].body
      expect(lastUser(body)).toContain(buildPlanTask('Add saving', '1. Add a red button.'))
      expect(lastUser(body)).toContain(pdf.id)
      expect(toolNames(body)).toContain('write_file')
      expect(userTexts(body).join('\n')).not.toMatch(LIMITS)
      expect(existsSync(join(h.root, 'a.txt'))).toBe(true)
      expect(built.snapshot).toBeDefined()
      // The plan survives the project being closed and opened again.
      await h.session.saveNow()
      const loaded = await h.store.load(h.root)
      expect(loaded.tasks[1].request).toMatchObject({ approvedPlan: '1. Add a red button.' })
      expect(loaded.timeline.filter((i) => i.kind === 'user').map((i) => i.kind === 'user' && i.mode)).toEqual(['plan', 'build'])
    } finally {
      await h.close()
    }
  }, 60_000)

  it('shows the label, and does not take it for the words, when the request was only files', async () => {
    const h = await harness([plan, done])
    try {
      const planned = await h.run('', { readOnly: 'plan', attachments: [await h.pdf()] })
      const ended = h.nextEnd()
      await h.session.buildPlan(planned.id, STEPS)
      const built = await ended
      expect(userItem(h.session, built.id).text).toBe('Attached 1 PDF')
      expect(built.request!.text).toBe('')
      expect(lastUser(h.requests[1].body)).toContain(buildPlanTask('', STEPS))
    } finally {
      await h.close()
    }
  }, 60_000)

  it('refuses with a sentence, and starts nothing', async () => {
    const h = await harness([plan, { content: 'Hi.' }, {}, {}, {}, {}, { content: 'slow', delay: 300 }])
    try {
      const planned = await h.run('Add saving', { readOnly: 'plan' })
      const asked = await h.run('What?', { readOnly: 'ask' })
      const empty = await h.run('Plan again', { readOnly: 'plan' })
      const count = h.session.data.tasks.length
      await expect(h.session.buildPlan(asked.id, STEPS)).rejects.toThrow(/Plan first/)
      await expect(h.session.buildPlan('nothing', STEPS)).rejects.toThrow(/Plan first/)
      await expect(h.session.buildPlan(empty.id, STEPS)).rejects.toThrow(/without a plan/)
      await expect(h.session.buildPlan(planned.id, 7)).rejects.toThrow(/text/)
      await expect(h.session.buildPlan(planned.id, '  \n ')).rejects.toThrow(/empty/)
      await expect(h.session.buildPlan(planned.id, 'a'.repeat(MAX_PLAN_CHARS + 1))).rejects.toThrow(/too long/)
      await expect(
        h.session.buildPlan(planned.id, STEPS, () => {
          throw new Error('A batch run is going.')
        })
      ).rejects.toThrow(/batch run/)
      expect(h.session.data.tasks).toHaveLength(count)

      const ended = h.run('Something else')
      await expect(h.session.buildPlan(planned.id, STEPS)).rejects.toThrow(/already running/)
      await ended

      // Its request was deleted: the owner said not to act on it any more.
      await h.session.deleteItem(userItem(h.session, planned.id).id)
      await expect(h.session.buildPlan(planned.id, STEPS)).rejects.toThrow(/deleted|replaced/)

      await h.session.close()
      await expect(h.session.buildPlan(planned.id, STEPS)).rejects.toThrow(/closed/)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('refuses pictures for a model that cannot see them, before anything starts', async () => {
    const h = await harness([plan])
    try {
      const planned = await h.run('Like this', { readOnly: 'plan', attachments: [await h.pdf()] })
      // Turned into a picture for this test: only its kind matters before the start.
      userItem(h.session, planned.id).attachments![0].kind = 'image'
      vi.spyOn(h.session, 'requireVision').mockRejectedValue(new Error('This model cannot see pictures.'))
      await expect(h.session.buildPlan(planned.id, STEPS)).rejects.toThrow(/cannot see pictures/)
      expect(h.session.data.tasks).toHaveLength(1)
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe('running a request again', () => {
  it.each(['ask', 'plan'] as const)('"%s" keeps its mode, edited or not, and never the earlier words', async (mode) => {
    const wrap = mode === 'ask' ? askTask : planTask
    const h = await harness([plan, plan, plan])
    try {
      const first = await h.run('First words', { readOnly: mode })
      let ended = h.nextEnd()
      await h.session.redo(first.id)
      const second = await ended
      expect(second.request).toMatchObject({ text: 'First words', readOnly: mode })
      expect(userItem(h.session, second.id)).toMatchObject({ text: 'First words', mode })
      expect(lastUser(h.requests[1].body)).toContain(wrap('First words'))
      ended = h.nextEnd()
      await h.session.redo(second.id, 'Other words')
      const third = await ended
      expect(third.request).toMatchObject({ text: 'Other words', readOnly: mode })
      expect(userItem(h.session, third.id)).toMatchObject({ text: 'Other words', mode })
      expect(toolNames(h.requests[2].body)).toEqual(ASK_TOOLS)
      expect(userTexts(h.requests[2].body).join('\n')).toContain(wrap('Other words'))
      expect(userTexts(h.requests[2].body).join('\n')).not.toContain('First words')
      expect(h.snapshotter).not.toHaveBeenCalled()
    } finally {
      await h.close()
    }
  }, 60_000)

  it('does not take the label of attached files for words', async () => {
    const h = await harness([done, done, done])
    try {
      const first = await h.run('', { readOnly: 'ask', attachments: [await h.pdf()] })
      let ended = h.nextEnd()
      await h.session.redo(first.id)
      const second = await ended
      expect(second.request).toMatchObject({ text: '', readOnly: 'ask' })
      expect(userItem(h.session, second.id)).toMatchObject({ text: 'Attached 1 PDF', attachments: [expect.anything()] })
      ended = h.nextEnd()
      // The edit box holds the label, unchanged.
      await h.session.redo(second.id, 'Attached 1 PDF')
      expect((await ended).request!.text).toBe('')
      expect(lastUser(h.requests[2].body)).toContain(askTask(''))
    } finally {
      await h.close()
    }
  }, 60_000)

  it('"Build this" keeps the approved plan, after putting its files back', async () => {
    const h = await harness([plan, write('a.txt'), done, write('b.txt'), done, done])
    try {
      const planned = await h.run('Add saving', { readOnly: 'plan' })
      let ended = h.nextEnd()
      await h.session.buildPlan(planned.id, STEPS)
      const built = await ended
      ended = h.nextEnd()
      await h.session.redo(built.id, 'Add loading too')
      const edited = await ended
      expect(existsSync(join(h.root, 'a.txt'))).toBe(false)
      expect(edited.request).toMatchObject({ text: 'Add loading too', approvedPlan: STEPS })
      expect(userItem(h.session, edited.id)).toMatchObject({ text: 'Add loading too', mode: 'build' })
      expect(lastUser(h.requests[3].body)).toContain(buildPlanTask('Add loading too', STEPS))
      expect(lastUser(h.requests[3].body)).not.toContain('Add saving\n')
      ended = h.nextEnd()
      await h.session.redo(edited.id)
      const again = await ended
      expect(again.request).toMatchObject({ text: 'Add loading too', approvedPlan: STEPS })
      expect(userItem(h.session, again.id)).toMatchObject({ text: 'Add loading too', mode: 'build' })
      expect(lastUser(h.requests[5].body)).toContain(buildPlanTask('Add loading too', STEPS))
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe.each([
  ['git', true],
  ['copy', false]
])('Undo passes over read-only tasks (%s restore points)', (_name, useGit) => {
  const run = it.skipIf(useGit && !hasGit)

  run('undoes the last task that could change something', async () => {
    const h = await harness([write('a.txt'), done, plan, { content: 'Yes.' }], { useGit })
    try {
      const built = await h.run('Write a')
      const planned = await h.run('Plan more', { readOnly: 'plan' })
      const asked = await h.run('Sure?', { readOnly: 'ask' })
      expect(h.session.canUndo()?.id).toBe(built.id)
      await h.session.undo()
      expect(existsSync(join(h.root, 'a.txt'))).toBe(false)
      expect([built.undone, planned.undone, asked.undone]).toEqual([true, true, true])
      expect(h.session.data.notes.at(-1)).not.toMatch(/Plan more|Sure/)
      expect(h.session.data.timeline.at(-1)).toMatchObject({ text: expect.not.stringContaining('later task') })
      await expect(h.session.undo()).rejects.toThrow(/nothing to undo/)
    } finally {
      await h.close()
    }
  }, 60_000)

  run('goes back past one, and leaves it out of the later tasks it names', async () => {
    const h = await harness([write('a.txt'), done, { content: 'Yes.' }, write('b.txt'), done], { useGit })
    try {
      const first = await h.run('Write a')
      const asked = await h.run('Sure?', { readOnly: 'ask' })
      await h.run('Write b')
      await h.session.undo(first.id)
      expect(existsSync(join(h.root, 'a.txt'))).toBe(false)
      expect(existsSync(join(h.root, 'b.txt'))).toBe(false)
      expect(asked.undone).toBe(true)
      expect(h.session.data.notes.at(-1)).toContain('(the later tasks "Write b" were undone too)')
    } finally {
      await h.close()
    }
  }, 60_000)

  run('has nothing to undo after only reading', async () => {
    const h = await harness([done], { useGit })
    try {
      const asked = await h.run('Sure?', { readOnly: 'ask' })
      expect(h.session.canUndo()).toBeUndefined()
      await expect(h.session.undo()).rejects.toThrow(/nothing to undo/)
      await expect(h.session.undo(asked.id)).rejects.toThrow(/only read/)
      expect(h.snapshotter).not.toHaveBeenCalled()
      expect(asked.undone).toBeUndefined()
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe('a normal task without a restore point', () => {
  it('still blocks going back past it with copied files', async () => {
    const h = await harness([write('a.txt'), done, write('b.txt'), done, done], { useGit: false })
    try {
      const first = await h.run('Write a')
      const second = await h.run('Write b')
      await h.run('Sure?', { readOnly: 'ask' })
      delete second.snapshot
      await expect(h.session.undo(first.id)).rejects.toThrow(/before "Write b"/)
      expect(existsSync(join(h.root, 'a.txt'))).toBe(true)
      expect(first.undone).toBeUndefined()
      // Nor does "Undo last task" go past it.
      expect(h.session.canUndo()).toBeUndefined()
    } finally {
      await h.close()
    }
  }, 60_000)
})
