import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import type { AddressInfo } from 'node:net'
import { promises as fs } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterAll, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { contentText } from '@shared/content'
import { DELETED_REPLY } from '@shared/history'
import type { AgentEvent, AppSettings, PendingPrompt, PromptAnswer, ReTaskInfo, TaskRecord, TimelineItem } from '@shared/types'
import { practiceTask } from '../src/main/agent/reTasks'
import { fileURLToPath } from 'node:url'
import type { PageAction, PageTarget } from '../src/main/agent/pageCheck'
import { ProjectSession, type SessionDeps } from '../src/main/agent/session'
import { FIX_SAVED_SHOWN, type SavedCheck } from '../src/main/agent/savedChecks'
import { CopySnapshots, GitSnapshots, gitInstalled, type Snapshotter } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore } from '../src/main/project/store'
import { RulzClient } from '../src/main/rulz/client'
import { startMockRulz, type MockOptions, type MockTurn } from './helpers/mockRulz'
import { CHECK_SHOWN, CHECK_TASK, parseProblemsLine, problemLines, SHARE_SHOWN, SHARE_TASK } from '../src/main/agent/prompt'
import { ToolServers } from '../src/main/mcp/toolServers'
import { fakeToolConfig } from './helpers/fakeTools'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-session-'))
afterAll(() => rmSync(base, { recursive: true, force: true }))
let counter = 0

interface Harness {
  session: ProjectSession
  root: string
  events: AgentEvent[]
  prompts: PendingPrompt[]
  requests: Awaited<ReturnType<typeof startMockRulz>>['requests']
  reSessions: Awaited<ReturnType<typeof startMockRulz>>['reSessions']
  run: (text: string, opts?: { shown?: string; share?: boolean; check?: boolean; howToRun?: boolean; re?: ReTaskInfo; batch?: boolean }) => Promise<TaskRecord>
  /** Resolves when the next task ends (for tasks started some other way, such as redo). */
  nextEnd: () => Promise<TaskRecord>
  close: () => Promise<void>
}

async function harness(
  turns: MockTurn[],
  opts: {
    settings?: Partial<AppSettings>
    answer?: (p: PendingPrompt) => PromptAnswer | null
    nCtx?: number
    /** The context RulZ reports in its model list (defaults to nCtx); differs after a reload. */
    loadedContext?: number
    useGit?: boolean
    checkPage?: SessionDeps['checkPage']
    timings?: MockOptions['timings']
    toolServers?: SessionDeps['toolServers']
    checkSyntax?: SessionDeps['checkSyntax']
    appRun?: SessionDeps['appRun']
    /** Changes the restore-point store the session gets (to make it fail, say). */
    wrapSnap?: (s: Snapshotter) => Snapshotter
    /** Sees every event as it happens (to act mid-task, like the owner would). */
    onEvent?: (e: AgentEvent, session: ProjectSession) => void
  } = {}
): Promise<Harness> {
  const models =
    opts.loadedContext !== undefined
      ? [{ id: 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M', state: 'loaded' as const, loaded_context_length: opts.loadedContext }]
      : undefined
  const mock = await startMockRulz({ turns, nCtx: opts.nCtx, timings: opts.timings, models })
  const root = join(base, `project-${++counter}`)
  mkdirSync(root, { recursive: true })
  const dataDir = join(base, `data-${counter}`)
  const store = new ProjectStore(dataDir)
  const settings: AppSettings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M', ...opts.settings }
  const events: AgentEvent[] = []
  const prompts: PendingPrompt[] = []
  const trash = async (abs: string): Promise<void> => {
    const bin = join(dataDir, 'trash', `${Date.now()}-${basename(abs)}`)
    mkdirSync(join(dataDir, 'trash'), { recursive: true })
    await fs.rename(abs, bin)
  }
  const useGit = opts.useGit ?? (await gitInstalled())
  let session!: ProjectSession
  const ended: ((t: TaskRecord) => void)[] = []
  session = new ProjectSession(emptyProject(root), {
    client: new RulzClient(() => ({ url: mock.url, apiKey: '' })),
    settings: () => settings,
    store,
    emit: (e) => {
      events.push(e)
      opts.onEvent?.(e, session)
      if (e.type === 'prompt' && e.prompt) {
        prompts.push(e.prompt)
        const ans = opts.answer?.(e.prompt) ?? (e.prompt.kind === 'approval' ? { kind: 'approval', decision: 'allow' } : null)
        if (ans) setTimeout(() => session.answer(e.prompt!.id, ans), 10)
      }
      if (e.type === 'task-end') ended.shift()?.(e.task)
    },
    activity: () => undefined,
    models: () => [{ id: settings.model, loaded: true, loadedContext: 65536 }],
    refreshModels: () => undefined,
    snapshotter: async (kind) => {
      const snap: Snapshotter = (kind === 'git' || (kind === 'auto' && useGit)) ? new GitSnapshots(store.snapshotDir(root), root) : new CopySnapshots(store.backupDir(root), root, trash)
      return opts.wrapSnap ? opts.wrapSnap(snap) : snap
    },
    trash,
    checkPage: opts.checkPage,
    toolServers: opts.toolServers,
    checkSyntax: opts.checkSyntax,
    appRun: opts.appRun
  })
  return {
    session,
    root,
    events,
    prompts,
    requests: mock.requests,
    reSessions: mock.reSessions,
    run: (text, startOpts) =>
      new Promise((resolve) => {
        ended.push(resolve)
        session.start(text, startOpts)
      }),
    nextEnd: () => new Promise((resolve) => ended.push(resolve)),
    close: async () => {
      await session.close()
      await mock.close()
    }
  }
}

const call = (name: string, args: unknown) => ({ name, args })

describe('the agent loop', () => {
  it('builds, asks before commands, finishes and can be undone', async () => {
    const h = await harness([
      { content: "I'll create the page.", toolCalls: [call('write_file', { path: 'index.html', content: '<h1>Hi</h1>\n', summary: 'Creating the web page' })] },
      { content: "Now I'll check it.", toolCalls: [call('run_command', { command: 'Get-Content index.html', summary: 'Checking the page' })] },
      { content: 'Done! **How to try it:** click Run my app.' }
    ])
    try {
      writeFileSync(join(h.root, 'keep.txt'), 'original')
      const task = await h.run('Make a web page')
      expect(task.outcome).toBe('done')
      expect(readFileSync(join(h.root, 'index.html'), 'utf8')).toBe('<h1>Hi</h1>\n')
      // Balanced: no question for the file, one for the command.
      expect(h.prompts.map((p) => p.kind)).toEqual(['approval'])
      expect(h.prompts[0]).toMatchObject({ action: 'Checking the page', detail: 'Get-Content index.html' })
      expect(task.steps.map((s) => [s.title, s.status])).toEqual([
        ['Creating the web page', 'done'],
        ['Checking the page', 'done']
      ])
      expect(task.steps[1].output).toContain('<h1>Hi</h1>')
      expect(task.files).toEqual([{ path: 'index.html', change: 'created' }])
      // Tool results went back to the model, paired with their calls.
      const last = h.requests[2].body.messages!
      const results = last.filter((m) => m.role === 'tool')
      expect(results).toHaveLength(2)
      expect(results[1].content).toMatch(/^Exit code: 0/)
      expect(last[0].role).toBe('system')
      expect(h.requests[0].body.tools).toHaveLength(15)
      expect(h.events.some((e) => e.type === 'delta')).toBe(true)

      await h.session.undo()
      expect(existsSync(join(h.root, 'index.html'))).toBe(false)
      expect(readFileSync(join(h.root, 'keep.txt'), 'utf8')).toBe('original')
      expect(h.session.data.notes[0]).toMatch(/Undo last task/)
      expect(h.session.canUndo()).toBeUndefined()
    } finally {
      await h.close()
    }
  }, 60_000)

  it("keeps the model's thinking with its reply, out of the answer and the history", async () => {
    const h = await harness([
      { reasoning: 'The owner wants a page. I should write index.html.', toolCalls: [call('write_file', { path: 'index.html', content: 'hi\n', summary: 'Creating the page' })] },
      { content: '<think>Check it worked.</think>Your page is ready.' }
    ])
    try {
      await h.run('Make a page')
      const replies = h.session.data.timeline.filter((i) => i.kind === 'assistant')
      expect(replies).toMatchObject([
        { text: '', reasoning: 'The owner wants a page. I should write index.html.' },
        { text: 'Your page is ready.', reasoning: 'Check it worked.' }
      ])
      const streamed = h.events.flatMap((e) => (e.type === 'reasoning' ? [e.text] : [])).join('')
      expect(streamed).toBe('The owner wants a page. I should write index.html.')
      // The thinking is never sent back to the model.
      expect(JSON.stringify(h.requests[1].body.messages)).not.toContain('I should write')
    } finally {
      await h.close()
    }
  }, 60_000)

  it('respects "Don\'t allow" and explains it to the model', async () => {
    const h = await harness(
      [{ toolCalls: [call('run_command', { command: 'npm install', summary: 'Installing' })] }, { content: 'OK, skipped.' }],
      { answer: () => ({ kind: 'approval', decision: 'deny' }) }
    )
    try {
      const task = await h.run('Install things')
      expect(task.outcome).toBe('done')
      expect(task.steps[0]).toMatchObject({ status: 'skipped', note: "You didn't allow this." })
      const tool = h.requests[1].body.messages!.find((m) => m.role === 'tool')!
      expect(tool.content).toMatch(/did not allow/)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('refuses dangerous commands without asking', async () => {
    const h = await harness([{ toolCalls: [call('run_command', { command: 'shutdown /r /t 0', summary: 'Restarting' })] }, { content: 'I cannot do that.' }])
    try {
      const task = await h.run('Restart my PC')
      expect(h.prompts).toHaveLength(0)
      expect(task.steps[0].status).toBe('refused')
      const tool = h.requests[1].body.messages!.find((m) => m.role === 'tool')!
      expect(tool.content).toMatch(/^Refused: It would shut down/)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('asks before file changes in Careful mode, and "Allow for this task" stops the questions', async () => {
    const h = await harness(
      [
        { toolCalls: [call('write_file', { path: 'a.txt', content: 'a' })] },
        { toolCalls: [call('write_file', { path: 'b.txt', content: 'b' })] },
        { content: 'Done.' }
      ],
      { settings: { approval: 'careful' }, answer: () => ({ kind: 'approval', decision: 'allow-task' }) }
    )
    try {
      await h.run('Make two files')
      expect(h.prompts).toHaveLength(1)
      expect(existsSync(join(h.root, 'b.txt'))).toBe(true)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('pauses when going round in circles, and stops when asked', async () => {
    const same = { toolCalls: [call('read_file', { path: 'missing.txt' })] }
    const h = await harness([same, same, same, { content: 'never reached' }], { answer: (p) => (p.kind === 'stuck' ? { kind: 'stuck', decision: 'stop' } : null) })
    try {
      const task = await h.run('Read it')
      expect(h.prompts.map((p) => p.kind)).toEqual(['stuck'])
      expect(h.prompts[0]).toMatchObject({ reason: 'repeating' })
      expect(task.outcome).toBe('stopped')
      expect(h.requests).toHaveLength(3)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('passes the owner\'s new idea on when they choose "Try another way"', async () => {
    const same = { toolCalls: [call('read_file', { path: 'missing.txt' })] }
    const h = await harness([same, same, same, { content: 'Trying the other way.' }], {
      answer: (p) => (p.kind === 'stuck' ? { kind: 'stuck', decision: 'change', text: 'Create the file first' } : null)
    })
    try {
      const task = await h.run('Read it')
      expect(task.outcome).toBe('done')
      const msgs = h.requests[3].body.messages!
      expect(msgs[msgs.length - 1]).toMatchObject({ role: 'user' })
      expect(msgs[msgs.length - 1].content).toMatch(/Create the file first/)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('pauses at the step limit', async () => {
    const turns = Array.from({ length: 6 }, (_, i) => ({ toolCalls: [call('list_files', { depth: (i % 4) + 1 })] }))
    const h = await harness(turns, { settings: { maxSteps: 5 }, answer: (p) => (p.kind === 'stuck' ? { kind: 'stuck', decision: 'stop' } : null) })
    try {
      const task = await h.run('Look around')
      expect(h.prompts[0]).toMatchObject({ kind: 'stuck', reason: 'limit' })
      expect(task.outcome).toBe('stopped')
      expect(task.steps).toHaveLength(5)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('stops a running command and keeps the conversation valid', async () => {
    const h = await harness([{ toolCalls: [call('run_command', { command: 'Start-Sleep -Seconds 60', summary: 'Waiting' })] }], { settings: { approval: 'handsoff' } })
    try {
      const done = h.run('Wait a minute')
      // Wait until the command is really running (a fixed sleep lets Stop land too early under load).
      const until = Date.now() + 25_000
      while (Date.now() < until) {
        const steps = h.session.data.tasks[h.session.data.tasks.length - 1]?.steps ?? []
        if (steps.some((s) => s.tool === 'run_command' && s.status === 'running')) break
        await new Promise((r) => setTimeout(r, 50))
      }
      await new Promise((r) => setTimeout(r, 300))
      const started = Date.now()
      h.session.stop()
      const task = await done
      expect(Date.now() - started).toBeLessThan(10_000)
      expect(task.outcome).toBe('stopped')
      const msgs = h.session.data.messages
      expect(msgs[msgs.length - 1]).toMatchObject({ role: 'tool' })
    } finally {
      await h.close()
    }
  }, 30_000)

  it('stops while the model is still writing', async () => {
    const h = await harness([{ content: 'slow', delay: 5000 }])
    try {
      const done = h.run('Hello')
      await new Promise((r) => setTimeout(r, 300))
      h.session.stop()
      expect((await done).outcome).toBe('stopped')
    } finally {
      await h.close()
    }
  }, 30_000)

  it('asks the owner a question and passes the answer back', async () => {
    const h = await harness([{ toolCalls: [call('ask_user', { question: 'Blue or red?' })] }, { content: 'Red it is.' }], {
      answer: (p) => (p.kind === 'question' ? { kind: 'question', text: 'Red please' } : null)
    })
    try {
      await h.run('Pick a colour')
      const tool = h.requests[1].body.messages!.find((m) => m.role === 'tool')!
      expect(tool.content).toBe('The owner answered: Red please')
      expect(h.session.data.timeline.map((i) => i.kind === 'notice' ? 'notice' : `${i.kind}:${i.text}`)).toEqual([
        'user:Pick a colour',
        'assistant:Blue or red?',
        'user:Red please',
        'assistant:Red it is.'
      ])
    } finally {
      await h.close()
    }
  }, 30_000)

  it('summarises older work when the context gets full', async () => {
    const bigOutput = (n: number) => ({ toolCalls: [call('run_command', { command: `1..${n} | ForEach-Object { 'output line number ' + $_ }` })] })
    const h = await harness([bigOutput(400), bigOutput(401), bigOutput(402), { content: 'first done' }, { content: 'second done' }], {
      nCtx: 4000,
      settings: { approval: 'handsoff' }
    })
    try {
      await h.run('First task')
      await h.run('Second task')
      expect(h.requests.some((r) => r.body.stream === false)).toBe(true)
      expect(h.session.data.summary).toMatch(/Summary/)
      const last = h.requests[h.requests.length - 1].body.messages!
      expect(last[0].content).toMatch(/Earlier work in this project/)
      expect(last.some((m) => m.role === 'user' && m.content.includes('Second task'))).toBe(true)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('checks pages in the project and reports their errors to the model', async () => {
    const opened: PageTarget[] = []
    const h = await harness(
      [
        { content: "I'll look at the page.", toolCalls: [call('check_page', { page: 'index.html', summary: 'Looking at your web page' })] },
        { toolCalls: [call('check_page', { page: 'https://example.com' })] },
        { content: 'Found the problem.' }
      ],
      {
        checkPage: async (target) => {
          opened.push(target)
          return {
            url: target.url,
            title: 'Hi',
            messages: [{ level: 'error', message: 'Uncaught ReferenceError: todos is not defined', source: target.url, line: 3 }],
            failedRequests: [],
            text: 'Hi',
            controls: [],
            visuals: 0
          }
        }
      }
    )
    try {
      writeFileSync(join(h.root, 'index.html'), '<h1>Hi</h1>')
      const task = await h.run('Why is my page broken?')
      // Read-only: no approval needed, and the internet is refused before anything opens.
      expect(h.prompts).toEqual([])
      expect(opened).toHaveLength(1)
      expect(opened[0].url).toMatch(/^file:.*index\.html$/)
      expect(task.steps.map((s) => [s.title, s.status, s.detail])).toEqual([
        ['Looking at your web page', 'error', 'index.html'],
        ['Looking at the page', 'error', 'https://example.com']
      ])
      const results = h.requests[2].body.messages!.filter((m) => m.role === 'tool')
      expect(results[0].content).toContain('todos is not defined (index.html:3)')
      expect(results[1].content).toMatch(/on the internet/)
    } finally {
      await h.close()
    }
  }, 30_000)

  // A fake hidden window: runs every step, and (like a local server would) saves a file when it is clicked.
  const tryingOut = (calls: { actions?: PageAction[] }[]): SessionDeps['checkPage'] => async (target, _wait, _signal, actions) => {
    calls.push({ actions })
    if (actions?.length) writeFileSync(join(fileURLToPath(target.allowedPrefix), 'cart.json'), '{"items":1}')
    return {
      url: target.url,
      title: 'Shop',
      messages: [],
      failedRequests: [],
      text: 'Cart: 1',
      controls: ['button "Add to cart"'],
      visuals: 0,
      steps: actions?.map((action) => ({ action, status: 'done' as const })),
      changes: actions?.length ? { appeared: ['Cart: 1'], disappeared: ['Cart: 0'] } : undefined
    }
  }

  it('asks before trying out a page at the careful level, once per task, and picks up files it changed', async () => {
    const calls: { actions?: PageAction[] }[] = []
    const h = await harness(
      [
        { toolCalls: [call('check_page', { page: 'index.html' })] },
        {
          content: "I'll add milk to the cart.",
          toolCalls: [call('check_page', { page: 'index.html', actions: [{ do: 'type', target: 'New item', text: 'milk' }, { do: 'click', target: 'Add to cart' }] })]
        },
        { toolCalls: [call('check_page', { page: 'index.html', actions: [{ do: 'reload' }], summary: 'Checking the cart is kept' })] },
        { toolCalls: [call('check_page', { page: 'index.html', actions: [{ do: 'fly', target: 'Add to cart' }] })] },
        { toolCalls: [call('write_file', { path: 'notes.txt', content: 'hi', summary: 'Writing a note' })] },
        { content: 'The cart works.' }
      ],
      {
        settings: { approval: 'careful' },
        checkPage: tryingOut(calls),
        answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: p.action.startsWith('Click and type') ? 'allow-task' : 'allow' } : null)
      }
    )
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add to cart</button>')
      const task = await h.run('Check the cart works')
      expect(task.outcome).toBe('done')
      // Looking never asks; the first try-out asks; "Allow for this task" covers the next one but not file changes.
      expect(h.prompts.map((p) => (p.kind === 'approval' ? p.action : p.kind))).toEqual([
        expect.stringMatching(/^Click and type in your app's page at file:.*index\.html$/),
        'Create the file notes.txt'
      ])
      const first = h.prompts[0]
      expect(first.kind === 'approval' && first.detail).toMatch(/index\.html\n\n1\. type "milk" in "New item"\n2\. click "Add to cart"$/)
      // The bad step is refused before anything opens.
      expect(calls.map((c) => c.actions?.length ?? 0)).toEqual([0, 2, 1])
      expect(task.steps.map((s) => [s.title, s.status])).toEqual([
        ['Looking at the page', 'done'],
        ['Trying out the page', 'done'],
        ['Checking the cart is kept', 'done'],
        // Steps that aren't valid make it a look, the same rule as the approval.
        ['Looking at the page', 'error'],
        ['Writing a note', 'done']
      ])
      const results = h.requests[5].body.messages!.filter((m) => m.role === 'tool').map((m) => m.content)
      expect(results[1]).toContain('1. type "milk" in "New item": done\n2. click "Add to cart": done')
      expect(results[1]).toContain('What changed on the page:\n("+" appeared, "-" went away)\n+ Cart: 1\n- Cart: 0')
      expect(results[3]).toMatch(/Step 1: "do" must be one of click, type/)
      // The file the "server" saved when the button was clicked is listed with the task's changes.
      expect(task.files).toEqual(expect.arrayContaining([{ path: 'cart.json', change: 'created' }, { path: 'notes.txt', change: 'created' }]))
      // ...right after the try-out, not only by the rescan when the task ends.
      const listed = h.events.findIndex((e) => e.type === 'files' && e.files.some((x) => x.path === 'cart.json'))
      const nextStep = h.events.findIndex((e) => e.type === 'step' && e.step.title === 'Checking the cart is kept')
      expect(listed).toBeGreaterThan(-1)
      expect(nextStep).toBeGreaterThan(-1)
      expect(listed).toBeLessThan(nextStep)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('tries out a page without asking at the balanced level, and stops when the owner says no at careful', async () => {
    const calls: { actions?: PageAction[] }[] = []
    const steps = [call('check_page', { page: 'index.html', actions: [{ do: 'click', target: 'Add to cart' }] })]
    const balanced = await harness([{ toolCalls: steps }, { content: 'Done.' }], { checkPage: tryingOut(calls) })
    try {
      writeFileSync(join(balanced.root, 'index.html'), '<button>Add to cart</button>')
      await balanced.run('Try the cart')
      expect(balanced.prompts).toEqual([])
      expect(calls).toHaveLength(1)
    } finally {
      await balanced.close()
    }
    const careful = await harness([{ toolCalls: steps }, { content: 'OK, I left it.' }], {
      settings: { approval: 'careful' },
      checkPage: tryingOut(calls),
      answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: 'deny' } : null)
    })
    try {
      writeFileSync(join(careful.root, 'index.html'), '<button>Add to cart</button>')
      const task = await careful.run('Try the cart')
      expect(careful.prompts).toHaveLength(1)
      expect(calls).toHaveLength(1)
      expect(task.steps[0]).toMatchObject({ title: 'Trying out the page', status: 'skipped' })
    } finally {
      await careful.close()
    }
  }, 60_000)

  it('shows the short "Fix this" request while the model gets the details', async () => {
    const h = await harness([{ content: 'Fixed.' }])
    try {
      await h.run('I clicked Run my app and it crashed.\n\nWhat it showed: Error: boom', { shown: 'Please fix the error my app showed when I ran it.' })
      expect(h.session.data.tasks[0].title).toBe('Please fix the error my app showed when I ran it.')
      expect(h.session.data.timeline[0]).toMatchObject({ kind: 'user', text: 'Please fix the error my app showed when I ran it.' })
      const user = h.requests[0].body.messages!.find((m) => m.role === 'user')!
      expect(user.content).toContain('Error: boom')
    } finally {
      await h.close()
    }
  }, 30_000)

  it('undoes with copied files when git is not available', async () => {
    const h = await harness(
      [{ toolCalls: [call('write_file', { path: 'new.txt', content: 'new' }), call('edit_file', { path: 'old.txt', old_text: 'one', new_text: 'two' })] }, { content: 'ok' }],
      { useGit: false }
    )
    try {
      writeFileSync(join(h.root, 'old.txt'), 'one')
      const task = await h.run('Change things')
      expect(task.snapshot?.kind).toBe('copy')
      expect(task.files).toEqual([
        { path: 'new.txt', change: 'created' },
        { path: 'old.txt', change: 'changed' }
      ])
      await h.session.undo()
      expect(existsSync(join(h.root, 'new.txt'))).toBe(false)
      expect(readFileSync(join(h.root, 'old.txt'), 'utf8')).toBe('one')
    } finally {
      await h.close()
    }
  }, 30_000)

  for (const useGit of [true, false]) {
    it(`goes back to before an earlier task from History (${useGit ? 'git' : 'copied files'})`, async () => {
      if (useGit && !(await gitInstalled())) return
      const h = await harness(
        [
          { toolCalls: [call('write_file', { path: 'a.txt', content: 'a' }), call('edit_file', { path: 'old.txt', old_text: 'one', new_text: 'two' })] },
          { content: 'ok' },
          { toolCalls: [call('write_file', { path: 'b.txt', content: 'b' }), call('edit_file', { path: 'old.txt', old_text: 'two', new_text: 'three' })] },
          { content: 'ok' },
          { toolCalls: [call('write_file', { path: 'c.txt', content: 'c' })] },
          { content: 'ok' }
        ],
        { useGit }
      )
      try {
        writeFileSync(join(h.root, 'old.txt'), 'one')
        const first = await h.run('Task one')
        const second = await h.run('Task two')
        const third = await h.run('Task three')
        // Undo the newest one first, then go back past the other two.
        await h.session.undo()
        expect(existsSync(join(h.root, 'c.txt'))).toBe(false)
        await expect(h.session.undo(third.id)).rejects.toThrow(/already undone/)

        await h.session.undo(second.id)
        expect(existsSync(join(h.root, 'b.txt'))).toBe(false)
        expect(readFileSync(join(h.root, 'old.txt'), 'utf8')).toBe('two')
        expect(readFileSync(join(h.root, 'a.txt'), 'utf8')).toBe('a')
        expect(h.session.canUndo()?.id).toBe(first.id)

        expect(h.session.data.tasks.map((t) => [t.title, !!t.undone])).toEqual([
          ['Task one', false],
          ['Task two', true],
          ['Task three', true]
        ])
        // Nothing after it is left to undo, so it reads like "Undo last task" (the window's button sends the id too).
        expect(h.session.data.notes.at(-1)).toMatch(/clicked "Undo last task".*before the task "Task two"/)
        expect(h.session.data.timeline.at(-1)).toMatchObject({ kind: 'notice', text: expect.stringMatching(/^Undone: "Task two"\. /) })
      } finally {
        await h.close()
      }
    }, 60_000)
  }

  it("fills the Memory meter from the server's exact counts, or estimates without them", async () => {
    const h = await harness([{ content: 'Hello!' }], { timings: () => ({ cache_n: 4000, prompt_n: 1000, predicted_n: 50 }) })
    try {
      await h.run('Say hello')
      expect(h.session.data.context).toEqual({ used: 5050, size: 65536, exact: true })
      expect(h.events.filter((e) => e.type === 'context')).toHaveLength(1)
      expect(h.session.state('x', 0).context).toEqual({ used: 5050, size: 65536, exact: true })
    } finally {
      await h.close()
    }
    const e = await harness([{ content: 'Hello!' }])
    try {
      await e.run('Say hello')
      expect(e.session.data.context).toMatchObject({ size: 65536, exact: false })
      expect(e.session.data.context!.used).toBeGreaterThan(1000) // system prompt and tools
    } finally {
      await e.close()
    }
  }, 30_000)

  it('uses more of the context when the estimate turns out too high', async () => {
    // The server counts half the estimated tokens, so the next request may hold about twice as much.
    let estimate = 0
    const h = await harness(
      [
        { toolCalls: [call('read_file', { path: 'big1.txt' })] },
        { toolCalls: [call('read_file', { path: 'big2.txt' })] },
        { toolCalls: [call('read_file', { path: 'big3.txt' })] },
        { content: 'Done.' }
      ],
      {
        nCtx: 32768,
        timings: (req) => {
          estimate = Math.ceil(JSON.stringify(req.body.messages).length / 3.2)
          return { cache_n: 0, prompt_n: Math.ceil(estimate / 2), predicted_n: 10 }
        }
      }
    )
    try {
      for (const n of [1, 2, 3]) writeFileSync(join(h.root, `big${n}.txt`), `file ${n} content\n`.repeat(1600))
      await h.run('Read the three files')
      const last = h.requests[h.requests.length - 1].body.messages!.filter((m) => m.role === 'tool')
      // Without the correction the older files would have been shortened to fit 80% of 32K.
      expect(last.length).toBe(3)
      expect(last.every((m) => !m.content.includes('omitted to save space'))).toBe(true)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('uses the context the model is loaded with now, not stale props', async () => {
    // /props still says 64K, but RulZ LLM Suite has since reloaded the model with 8K.
    const h = await harness([{ content: 'Done.' }], { nCtx: 65536, loadedContext: 8192 })
    try {
      await h.run('Hello')
      const warning = h.session.data.timeline.find((i) => i.kind === 'notice' && /small working memory \(8K tokens\)/.test(i.text))
      expect(warning).toBeTruthy()
      expect(h.session.data.context?.size).toBe(8192)
      expect(Number(h.requests.at(-1)!.body.max_tokens)).toBeLessThanOrEqual(8192)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('warns once when the model has a small context', async () => {
    const h = await harness([{ content: 'One.' }, { content: 'Two.' }], { nCtx: 16384 })
    try {
      await h.run('First')
      await h.run('Second')
      const warnings = h.session.data.timeline.filter((i) => i.kind === 'notice' && /small working memory \(16K tokens\)/.test(i.text))
      expect(warnings).toHaveLength(1)
      expect(warnings[0]).toMatchObject({ tone: 'warn' })
    } finally {
      await h.close()
    }
  }, 30_000)

  it('sends the owner\'s instructions and project notes with every request, and saves the notes', async () => {
    const h = await harness([{ content: 'OK.' }], { settings: { instructions: 'Explain things briefly.' } })
    try {
      await h.session.setMemory('  Use blue, not purple.  ')
      await h.run('Make a page')
      const system = h.requests[0].body.messages![0].content
      expect(system).toContain('Explain things briefly.')
      expect(system).toContain('Use blue, not purple.')
      expect(h.session.state('x', 0).memory).toBe('Use blue, not purple.')
      const store = new ProjectStore(join(base, `data-${counter}`))
      expect((await store.load(h.root)).memory).toBe('Use blue, not purple.')
    } finally {
      await h.close()
    }
  }, 30_000)

  it('"Share my app" points the owner at the packaged file', async () => {
    const h = await harness([
      { toolCalls: [call('write_file', { path: 'dist/site.zip', content: 'pretend zip' })] },
      { content: 'Packaged it.\nSHARE: dist/site.zip' },
      { content: 'Packaged it.\nSHARE: dist/missing.zip' }
    ])
    try {
      const task = await h.run(SHARE_TASK, { shown: SHARE_SHOWN, share: true })
      expect(task.title).toBe(SHARE_SHOWN)
      expect(h.requests[0].body.messages!.find((m) => m.role === 'user')!.content).toContain('electron-builder')
      const ok = h.session.data.timeline.at(-1)
      expect(ok).toMatchObject({ kind: 'notice', tone: 'ok', reveal: join(h.root, 'dist', 'site.zip') })
      expect((ok as { text: string }).text).toMatch(/Your app is packaged: \*\*dist\/site\.zip\*\* \(1 KB\)/)

      await h.run(SHARE_TASK, { shown: SHARE_SHOWN, share: true })
      expect(h.session.data.timeline.at(-1)).toMatchObject({ kind: 'notice', tone: 'warn', text: expect.stringMatching(/couldn't find a packaged file/) })
    } finally {
      await h.close()
    }
  }, 30_000)

  describe('tools from tool servers (like REA)', () => {
    it('finds, loads and runs them, asking once per task for ordinary tools and every time for destructive ones', async () => {
      const servers = new ToolServers(fakeToolConfig(base))
      const h = await harness(
        [
          { content: "I'll look for a tool that counts letters.", toolCalls: [call('find_tools', { query: 'letters notes' })] },
          { toolCalls: [call('load_tools', { names: ['fake__count_letters', 'nope__missing'] })] },
          { toolCalls: [call('fake__count_letters', { text: 'hello' }), call('fake__count_letters', { text: 'hi' })] },
          { toolCalls: [call('fake__wipe_notes', {})] },
          { toolCalls: [call('fake__wipe_notes', {})] },
          { content: 'Counted.' }
        ],
        {
          toolServers: servers,
          answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: p.action.includes('count') ? 'allow-task' : 'allow' } : null)
        }
      )
      try {
        const task = await h.run('Count the letters in hello')
        expect(task.outcome).toBe('done')
        // The model sees find/load from the start, and a loaded tool only after loading it.
        const names = (i: number) => (h.requests[i].body.tools as { function: { name: string } }[]).map((t) => t.function.name)
        expect(names(0)).toContain('find_tools')
        expect(names(0)).toHaveLength(17)
        expect(names(2)).toContain('fake__count_letters')
        expect(names(2)).not.toContain('fake__wipe_notes')
        const system = h.requests[0].body.messages![0].content
        expect(system).toContain('## Extra tools from RulZ LLM Suite (FAKE)')

        const results = h.requests[5].body.messages!.filter((m) => m.role === 'tool').map((m) => m.content)
        expect(results[0]).toMatch(/fake__count_letters: Count the letters in a text\./)
        expect(results[0]).toMatch(/fake__wipe_notes: .*\(can change things: the owner is asked separately\)/)
        expect(results[1]).toMatch(/Loaded: fake__count_letters[\s\S]*Not found: nope__missing/)
        expect(results.slice(2, 4)).toEqual(['Letters: 5', 'Letters: 2'])
        expect(results.slice(4)).toEqual(['Notes wiped.', 'Notes wiped.'])

        // "Allow for this task" on an ordinary tool covers the server's ordinary tools, not its destructive
        // ones; those were allowed just once each here, so each call asked.
        expect(h.prompts.map((p) => (p.kind === 'approval' ? p.action : p.kind))).toEqual([
          'Using FAKE: count letters',
          'Using FAKE: wipe notes',
          'Using FAKE: wipe notes'
        ])
        expect(h.prompts[1]).toMatchObject({ risk: expect.stringMatching(/can change things or run programs/), detail: expect.stringContaining('fake__wipe_notes') })
        expect(task.steps.map((s) => s.title)).toEqual([
          'Looking for tools: "letters notes"',
          'Getting tools ready',
          'Using FAKE: count letters',
          'Using FAKE: count letters',
          'Using FAKE: wipe notes',
          'Using FAKE: wipe notes'
        ])
      } finally {
        await h.close()
        await servers.dispose()
      }
    }, 60_000)

    it('unloads the oldest tools when loaded tools would take too much room', async () => {
      const servers = new ToolServers(fakeToolConfig(base))
      const h = await harness(
        [
          { toolCalls: [call('load_tools', { names: ['huge_tool'] })] },
          { toolCalls: [call('load_tools', { names: ['count_letters'] })] },
          { content: 'OK.' }
        ],
        { toolServers: servers, nCtx: 32768 }
      )
      try {
        await h.run('Load things')
        const results = h.requests[2].body.messages!.filter((m) => m.role === 'tool').map((m) => m.content)
        expect(results[0]).toMatch(/^Loaded: fake__huge_tool/)
        expect(results[1]).toMatch(/Loaded: fake__count_letters[\s\S]*Unloaded to make room: fake__huge_tool/)
        const names = (h.requests[2].body.tools as { function: { name: string } }[]).map((t) => t.function.name)
        expect(names).toContain('fake__count_letters')
        expect(names).not.toContain('fake__huge_tool')
      } finally {
        await h.close()
        await servers.dispose()
      }
    }, 60_000)

    it('runs a tool called by its full name without find or load, and respects "Don\'t allow"', async () => {
      const servers = new ToolServers(fakeToolConfig(base))
      const h = await harness(
        [{ toolCalls: [call('fake__count_letters', { text: 'abc' })] }, { toolCalls: [call('fake__count_letters', { text: 'abc' })] }, { content: 'OK.' }],
        { toolServers: servers, answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: h.prompts.length > 1 ? 'deny' : 'allow' } : null) }
      )
      try {
        await h.run('Count abc')
        const results = h.requests[2].body.messages!.filter((m) => m.role === 'tool').map((m) => m.content)
        expect(results[0]).toBe('Letters: 3')
        expect(results[1]).toMatch(/The owner did not allow this \(fake__count_letters\)/)
      } finally {
        await h.close()
        await servers.dispose()
      }
    }, 60_000)

    it('offers no extra tools when no tool servers are set up', async () => {
      const empty = join(base, 'empty-mcp.json')
      writeFileSync(empty, '{"mcpServers":{}}')
      const h = await harness([{ toolCalls: [call('find_tools', { query: 'x' })] }, { content: 'OK.' }], { toolServers: new ToolServers(empty) })
      try {
        await h.run('Look for tools')
        expect(h.requests[0].body.tools).toHaveLength(15)
        expect(h.requests[0].body.messages![0].content).not.toContain('find_tools')
        expect(h.requests[1].body.messages!.filter((m) => m.role === 'tool')[0].content).toMatch(/There is no tool named "find_tools"/)
      } finally {
        await h.close()
      }
    }, 30_000)
  })

  it('going back to an early task undoes every later one', async () => {
    const h = await harness(
      [
        { toolCalls: [call('write_file', { path: 'a.txt', content: 'a' })] },
        { content: 'ok' },
        { toolCalls: [call('write_file', { path: 'b.txt', content: 'b' })] },
        { content: 'ok' },
        { toolCalls: [call('write_file', { path: 'c.txt', content: 'c' })] },
        { content: 'ok' }
      ],
      { useGit: false }
    )
    try {
      const first = await h.run('Task one')
      await h.run('Task two')
      await h.run('Task three')
      await h.session.undo(first.id)
      for (const f of ['a.txt', 'b.txt', 'c.txt']) expect(existsSync(join(h.root, f)), f).toBe(false)
      expect(h.session.data.tasks.every((t) => t.undone)).toBe(true)
      expect(h.session.data.notes.at(-1)).toContain('the later tasks "Task two", "Task three" were undone too')
      expect(h.session.data.timeline.at(-1)).toMatchObject({ text: expect.stringContaining('"Task one" and 2 later tasks') })
      expect(h.session.canUndo()).toBeUndefined()
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe('recording for reverse-engineering training', () => {
  it('marks every model turn of a task as one RE session and describes it once', async () => {
    const h = await harness(
      [
        { content: 'Looking.', toolCalls: [call('list_files', { path: '.', summary: 'Looking around' })] },
        { content: 'ANSWER: 42' },
        { content: 'Second answer.' }
      ],
      { settings: { reRecording: true } }
    )
    try {
      const first = await h.run('What is the key in a.exe?')
      const second = await h.run('And the other one?')
      const turns = h.requests.filter((r) => r.body.stream)
      expect(turns.map((r) => r.reSession)).toEqual([`agent-${first.id}`, `agent-${first.id}`, `agent-${second.id}`])
      expect(h.reSessions).toEqual([
        { id: `agent-${first.id}`, body: { client: 'RulZ Coding Agent', title: 'What is the key in a.exe?', target: h.root, goal: 'What is the key in a.exe?' } },
        { id: `agent-${second.id}`, body: { client: 'RulZ Coding Agent', title: 'And the other one?', target: h.root, goal: 'And the other one?' } }
      ])
    } finally {
      await h.close()
    }
  }, 30_000)

  it('records and grades a practice task from the RE panel, with recording off for other tasks', async () => {
    const h = await harness([{ content: 'It XORs with 0x2a.\nANSWER: 42' }, { content: 'Guess.\nANSWER: 7' }])
    try {
      const prep = await h.session['deps'].client.preparePractice('xor-1')
      const t = practiceTask(prep, 'xor-1', true)
      expect(t.text).toContain('What is the key in C:\\work\\xor-1\\1\\xor.exe?')
      expect(t.text).toContain('ANSWER: <value>')
      const task = await h.run(t.text, { shown: t.shown, re: t.info })
      expect(task.re?.practice).toMatchObject({ answer: '42', expected: '42', passed: true })
      expect(h.session.data.timeline.some((i) => i.kind === 'notice' && i.text.includes('Practice solved'))).toBe(true)
      const id = `agent-${task.id}`
      expect(h.requests.filter((r) => r.body.stream).map((r) => r.reSession)).toEqual([id])
      expect(h.reSessions).toEqual([
        { id, body: { client: 'RulZ Coding Agent', title: t.shown, target: prep.target, goal: prep.prompt, kind: 'practice', practice: { taskId: 'xor-1', family: 'xor', tier: 't1' } } },
        { id, body: { outcome: 'solved', practice: { taskId: 'xor-1', family: 'xor', tier: 't1', answer: '42', expected: '42' } } }
      ])

      // Not recorded: graded, but nothing is sent to the Suite's session.
      const off = practiceTask(prep, 'xor-1', false)
      const second = await h.run(off.text, { shown: off.shown, re: off.info })
      expect(second.re?.practice).toMatchObject({ answer: '7', passed: false })
      expect(h.reSessions).toHaveLength(2)
      expect(h.session.data.timeline.some((i) => i.kind === 'notice' && i.text.includes('the right one is **42**'))).toBe(true)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('keeps going after the model cuts off a tool call mid-argument', async () => {
    const h = await harness([
      { content: 'Looking at the evidence.', toolCalls: [{ name: 'read_file', args: '{"path": "ev_cb182786e2ee0cb6da9e480c8598faa' }], finish: 'length' },
      { content: 'Done.' }
    ])
    try {
      const task = await h.run('Study it')
      expect(task.outcome).toBe('done')
      const second = h.requests.filter((r) => r.body.stream)[1]
      const sent = second.body.messages!.find((m) => m.tool_calls)!
      expect(sent.tool_calls![0].function.arguments).toBe('{}')
      // The saved conversation keeps what the model wrote.
      expect(h.session.data.messages.find((m) => m.tool_calls)!.tool_calls![0].function.arguments).toContain('ev_cb')
    } finally {
      await h.close()
    }
  })

  it('sends nothing extra with the switch off', async () => {
    const h = await harness([{ content: 'Hi.' }])
    try {
      await h.run('Hello')
      expect(h.requests.some((r) => r.reSession)).toBe(false)
      expect(h.reSessions).toEqual([])
    } finally {
      await h.close()
    }
  })
})

describe('notes while a task runs', () => {
  const userItems = (h: Harness): unknown[] =>
    h.session.data.timeline.flatMap((i) => (i.kind === 'user' ? [{ text: i.text, note: i.note }] : []))

  it('adds a note before the next step, after the running tool finishes', async () => {
    let sent = false
    const h = await harness(
      [
        { content: 'Looking.', toolCalls: [call('run_command', { command: "Start-Sleep -Milliseconds 800; 'finished'", summary: 'Waiting a bit' })] },
        { content: 'Using blue.' }
      ],
      {
        onEvent: (e, session) => {
          if (e.type === 'step' && e.step.status === 'running' && !sent) {
            sent = true
            // Even "now" must not kill a running command; it only cuts the model's replies.
            session.addNote('Make it blue', true)
          }
        }
      }
    )
    try {
      const task = await h.run('Make a button')
      expect(task.outcome).toBe('done')
      expect(task.steps[0]).toMatchObject({ status: 'done' })
      expect(task.steps[0].output).toContain('finished')
      expect(h.requests).toHaveLength(2)
      const msgs = h.requests[1].body.messages!
      expect(msgs.at(-2)?.role).toBe('tool')
      expect(msgs.at(-1)).toMatchObject({ role: 'user' })
      expect(msgs.at(-1)!.content).toMatch(/added a note while you were working[\s\S]*Make it blue$/)
      expect(userItems(h)).toEqual([
        { text: 'Make a button', note: undefined },
        { text: 'Make it blue', note: 'queued' }
      ])
      expect(h.events.filter((e) => e.type === 'notes').map((e) => (e as { notes: unknown[] }).notes.length)).toEqual([1, 0])
    } finally {
      await h.close()
    }
  }, 30_000)

  it('cuts the model short and hands it its thinking with the note', async () => {
    let sent = false
    const h = await harness([{ reasoning: 'The answer is probably 7, let me check', pause: 5000, content: 'never sent' }, { content: 'It is 42.' }], {
      onEvent: (e, session) => {
        if (e.type === 'reasoning' && !sent) {
          sent = true
          setTimeout(() => session.addNote('It is 42, I already know', true), 100)
        }
      }
    })
    try {
      const started = Date.now()
      const task = await h.run('What is the answer?')
      expect(Date.now() - started).toBeLessThan(4000)
      expect(task.outcome).toBe('done')
      const msgs = h.requests[1].body.messages!
      expect(msgs.at(-2)).toMatchObject({ role: 'assistant', content: '(The owner stopped me before I had finished thinking.)' })
      const note = msgs.at(-1)!
      expect(note.role).toBe('user')
      expect(note.content).toContain('> The answer is probably 7, let me check')
      expect(note.content).toMatch(/It is 42, I already know$/)
      // The cut reply stays in the conversation with its thinking, followed by the note.
      const tl = h.session.data.timeline.filter((i) => i.kind !== 'notice')
      expect(tl[1]).toMatchObject({ kind: 'assistant', reasoning: 'The answer is probably 7, let me check' })
      expect(tl[2]).toMatchObject({ kind: 'user', text: 'It is 42, I already know', note: 'cut' })
      expect(tl[3]).toMatchObject({ kind: 'assistant', text: 'It is 42.' })
    } finally {
      await h.close()
    }
  }, 30_000)

  it('keeps going when a note arrives during the final reply', async () => {
    let sent = false
    const h = await harness([{ reasoning: 'Wrapping up', pause: 300, content: 'All done.' }, { content: 'Footer added.' }], {
      onEvent: (e, session) => {
        if (e.type === 'reasoning' && !sent) {
          sent = true
          session.addNote('Also add a footer', false)
        }
      }
    })
    try {
      const task = await h.run('Make a page')
      expect(task.outcome).toBe('done')
      expect(h.requests).toHaveLength(2)
      expect(h.requests[1].body.messages!.at(-2)).toMatchObject({ role: 'assistant', content: 'All done.' })
      expect(h.requests[1].body.messages!.at(-1)!.content).toMatch(/Also add a footer$/)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('refuses notes when no task runs, and drops cancelled ones', async () => {
    let id = ''
    const h = await harness(
      [{ content: 'One.', toolCalls: [call('run_command', { command: "Start-Sleep -Milliseconds 500; 'ok'", summary: 'Waiting' })] }, { content: 'Done.' }],
      {
        onEvent: (e, session) => {
          if (e.type === 'step' && e.step.status === 'running' && !id) {
            session.addNote('never mind', false)
            id = session.state('p', 0).notes[0].id
            session.cancelNote(id)
          }
        }
      }
    )
    try {
      expect(() => h.session.addNote('hi')).toThrow(/No task is running/)
      await h.run('Go')
      expect(id).not.toBe('')
      expect(h.requests[1].body.messages!.some((m) => m.content?.includes('never mind'))).toBe(false)
    } finally {
      await h.close()
    }
  }, 30_000)
})

describe('deleting and redoing messages', () => {
  it('deletes a request with its replies, and a single reply, from what the model sees', async () => {
    const h = await harness([{ content: 'Hello there.' }, { content: 'Second answer.' }, { content: 'Third.' }])
    try {
      await h.run('First question')
      await h.run('Second question')
      // The links back to the timeline stay on this computer.
      expect(h.requests[1].body.messages!.some((m) => 'task' in m || 'item' in m)).toBe(false)

      const first = h.session.data.timeline.find((i) => i.kind === 'user' && i.text === 'First question')!
      await h.session.deleteItem(first.id)
      expect(h.session.data.timeline.some((i) => i.taskId === first.taskId)).toBe(false)
      expect(h.session.data.messages.map((m) => m.content)).toEqual(['Second question', 'Second answer.'])
      // History keeps the task.
      expect(h.session.data.tasks.some((t) => t.id === first.taskId)).toBe(true)

      const reply = h.session.data.timeline.find((i) => i.kind === 'assistant')!
      await h.session.deleteItem(reply.id)
      expect(h.session.data.timeline.some((i) => i.id === reply.id)).toBe(false)

      await h.run('Third question')
      const sent = h.requests[2].body.messages!.slice(1).map((m) => [m.role, m.content])
      expect(sent).toEqual([
        ['user', 'Second question'],
        ['assistant', DELETED_REPLY],
        ['user', 'Third question']
      ])
    } finally {
      await h.close()
    }
  }, 30_000)

  it("won't delete a request that changed files until it is undone", async () => {
    const h = await harness([
      { content: 'Writing it.', toolCalls: [call('write_file', { path: 'a.txt', content: 'one\n', summary: 'Writing a.txt' })] },
      { content: 'Done.' }
    ])
    try {
      const task = await h.run('Make a.txt')
      const item = h.session.data.timeline.find((i) => i.kind === 'user')!
      await expect(h.session.deleteItem(item.id)).rejects.toThrow(/changed files/)
      await h.session.undo()
      await h.session.deleteItem(item.id)
      expect(h.session.data.messages.some((m) => m.task === task.id)).toBe(false)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('edits the latest request and runs it again after undoing its file changes', async () => {
    const h = await harness([
      { content: 'Writing it.', toolCalls: [call('write_file', { path: 'a.txt', content: 'one\n', summary: 'Writing a.txt' })] },
      { content: 'Done.' },
      { content: 'Writing it.', toolCalls: [call('write_file', { path: 'b.txt', content: 'two\n', summary: 'Writing b.txt' })] },
      { content: 'Done again.' }
    ])
    try {
      const first = await h.run('Make a.txt')
      expect(existsSync(join(h.root, 'a.txt'))).toBe(true)
      const ended = h.nextEnd()
      await h.session.redo(first.id, 'Make b.txt instead')
      const second = await ended
      expect(second.outcome).toBe('done')
      // The first try's file is gone, the second's is there.
      expect(existsSync(join(h.root, 'a.txt'))).toBe(false)
      expect(readFileSync(join(h.root, 'b.txt'), 'utf8')).toBe('two\n')
      expect(h.session.data.tasks.find((t) => t.id === first.id)?.undone).toBe(true)
      // Only the new exchange is left, and nothing tells the model about the old one.
      expect(h.session.data.messages[0]).toMatchObject({ role: 'user', content: 'Make b.txt instead', task: second.id })
      expect(h.session.data.messages.some((m) => contentText(m.content).includes('Make a.txt'))).toBe(false)
      expect(h.session.data.notes).toEqual([])
      expect(h.session.data.timeline.filter((i) => i.kind === 'user').map((i) => i.text)).toEqual(['Make b.txt instead'])
      expect(h.session.data.timeline.some((i) => i.kind === 'notice' && /Put back the files/.test(i.text))).toBe(true)
      // Only the latest request can be run again.
      await expect(h.session.redo(first.id)).rejects.toThrow(/Only/)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('runs a button task again with what the model was first asked', async () => {
    const h = await harness([{ content: 'Packaged.' }, { content: 'Packaged again.' }])
    try {
      const first = await h.run(SHARE_TASK, { shown: SHARE_SHOWN, share: true })
      const ended = h.nextEnd()
      await h.session.redo(first.id)
      await ended
      expect(h.session.data.messages[0].content).toContain(SHARE_TASK)
      expect(h.session.data.timeline.find((i) => i.kind === 'user')?.text).toBe(SHARE_SHOWN)
    } finally {
      await h.close()
    }
  }, 30_000)
})

describe('stopping and approving safely', () => {
  it('Stop while tool servers start ends the task at once, with no question afterwards', async () => {
    const tool = { qualifiedName: 'rea__open_binary', server: 'rea', name: 'open_binary', inputSchema: { type: 'object' }, destructive: false }
    let started = false
    const servers: SessionDeps['toolServers'] = {
      configured: async () => ['rea'],
      status: () => ({ configPath: '', error: null, servers: [{ name: 'rea', state: started ? 'connected' : 'stopped', tools: 1, log: [] } as never] }),
      // Slow, like REA's first start.
      start: async () => {
        await new Promise((r) => setTimeout(r, 3000))
        started = true
      },
      find: (name: string) => (started && name === tool.qualifiedName ? tool : undefined),
      search: () => [],
      instructions: () => [],
      call: async () => ({ text: 'ran', isError: false })
    }
    let stoppedAt = 0
    const h = await harness([{ toolCalls: [call('rea__open_binary', { path: 'x.exe' })] }, { content: 'never reached' }], {
      toolServers: servers,
      answer: () => null,
      onEvent: (e, s) => {
        if (!stoppedAt && e.type === 'status' && 'text' in e.status && e.status.text.startsWith('Starting')) {
          stoppedAt = Date.now()
          setTimeout(() => s.stop(), 50)
        }
      }
    })
    try {
      const task = await h.run('Open it with REA')
      expect(task.outcome).toBe('stopped')
      expect(Date.now() - stoppedAt).toBeLessThan(2000)
      // The server finishing its start later must not bring up a question.
      await new Promise((r) => setTimeout(r, 3500))
      expect(h.prompts).toEqual([])
    } finally {
      await h.close()
    }
  }, 30_000)

  it('asks about every risk in a command, even when one of them was allowed for the task', async () => {
    const h = await harness(
      [
        { toolCalls: [call('run_command', { command: "Write-Output 'npm i -g typescript'", summary: 'One' })] },
        { toolCalls: [call('run_command', { command: "Write-Output 'npm i -g typescript'; Write-Output 'rm old.txt'", summary: 'Two' })] },
        { content: 'Done.' }
      ],
      { settings: { approval: 'handsoff' }, answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: 'allow-task' } : null) }
    )
    try {
      await h.run('Install it')
      expect(h.prompts).toHaveLength(2)
      expect(h.prompts[1]).toMatchObject({ kind: 'approval', risk: expect.stringMatching(/whole computer[\s\S]*deletes files/) })
      expect(h.prompts.map((p) => p.kind === 'approval' && p.once)).toEqual([undefined, undefined])
    } finally {
      await h.close()
    }
  }, 30_000)

  it('marks a question that is asked every time, so "Allow for this task" is not offered for it', async () => {
    const hidden = { toolCalls: [call('run_command', { command: 'iex "Write-Output hi"', summary: 'Hidden' })] }
    const h = await harness([hidden, hidden, { content: 'Done.' }], {
      settings: { approval: 'handsoff' },
      answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: 'deny' } : null)
    })
    try {
      await h.run('Run it')
      expect(h.prompts.map((p) => p.kind === 'approval' && p.once)).toEqual([true, true])
    } finally {
      await h.close()
    }
  }, 30_000)
})

describe('audit fixes (0.19.0)', () => {
  it("doesn't let a task start while Undo is putting files back", async () => {
    const h = await harness([{ toolCalls: [call('write_file', { path: 'a.txt', content: 'a\n', summary: 'Writing a' })] }, { content: 'Done.' }])
    try {
      await h.run('Write a')
      const undoing = h.session.undo()
      expect(() => h.session.start('Something else')).toThrow(/Wait for the undo/)
      await expect(h.session.undo()).rejects.toThrow(/Wait for the undo/)
      await undoing
      expect(existsSync(join(h.root, 'a.txt'))).toBe(false)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('stops after replies keep getting cut off, ending on its own reply', async () => {
    const cut = { content: 'Here is the first part of', finish: 'length' }
    const h = await harness([cut, cut, cut, cut, { content: 'never asked for' }])
    try {
      const task = await h.run('Write a long story')
      expect(task.outcome).toBe('done')
      expect(h.requests).toHaveLength(4)
      const msgs = h.session.data.messages
      expect(msgs[msgs.length - 1].role).toBe('assistant')
      expect(h.session.data.timeline.some((i) => i.kind === 'notice' && /kept getting cut off/.test(i.text))).toBe(true)
    } finally {
      await h.close()
    }
  }, 30_000)

  it("won't save a way to run the app that would be refused", async () => {
    const h = await harness([{ content: 'Found it.\nRUN: shutdown /s /t 0' }])
    try {
      await h.run('How do I run this app?', { howToRun: true })
      expect(h.session.data.runCommand).toBeNull()
      expect(h.session.data.timeline.some((i) => i.kind === 'notice' && /won't save/.test(i.text))).toBe(true)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('tries once more with a higher estimate when the server says the request was too long', async () => {
    const h = await harness([{ status: 400, error: 'the request exceeds the available context size, try increasing it' }, { content: 'Done.' }])
    try {
      const task = await h.run('Hello')
      expect(task.outcome).toBe('done')
      expect(h.requests).toHaveLength(2)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('tells the model when the last background command has stopped', async () => {
    const h = await harness(
      [
        { toolCalls: [call('start_background_command', { command: 'Start-Sleep -Seconds 30', summary: 'Waiting' })] },
        { toolCalls: [call('stop_background_command', { id: 'bg1' })] },
        { content: 'Done.' }
      ],
      { settings: { approval: 'handsoff' } }
    )
    try {
      await h.run('Start and stop')
      expect(h.requests).toHaveLength(3)
      const lastOf = (i: number) => h.requests[i].body.messages!.at(-1)!.content as string
      expect(lastOf(1)).toMatch(/Still running in the background: bg1/)
      expect(lastOf(2)).toMatch(/No commands are running in the background/)
      // The earlier note stays where it was, so the server's prompt cache still matches.
      expect(JSON.stringify(h.requests[2].body.messages)).toContain(JSON.stringify(lastOf(1)).slice(1, -1))
    } finally {
      await h.close()
    }
  }, 60_000)

  it('sends a note written while the model loads together with the request, as one user message', async () => {
    const h = await harness([{ content: 'Done in blue.' }], {
      onEvent: (e, s) => {
        if (e.type === 'task-start') s.addNote('Make it blue')
      }
    })
    try {
      await h.run('Make a page')
      const roles = h.requests[0].body.messages!.map((m) => m.role)
      expect(roles).toEqual(['system', 'user'])
      expect(h.requests[0].body.messages![1].content).toMatch(/Make a page[\s\S]*Make it blue/)
    } finally {
      await h.close()
    }
  }, 30_000)
})

describe('the checklist and the syntax check (0.20.0)', () => {
  /** The checklist the way the tool asks for it: one text, a line per step, a box in front. */
  const steps = (...status: ('todo' | 'doing' | 'done')[]) =>
    ['Build the page', 'Add the buttons', 'Check that it works'].map((text, i) => `${{ todo: '[ ]', doing: '[>]', done: '[x]' }[status[i]]} ${text}`).join('\n')
  const stop = (p: { kind: string }) => (p.kind === 'stuck' ? ({ kind: 'stuck', decision: 'stop' } as const) : null)

  it('keeps the checklist the model writes on the task, without listing it as a step', async () => {
    const h = await harness([
      { content: 'Here is my plan.', toolCalls: [call('set_plan', { steps: steps('doing', 'todo', 'todo') })] },
      { toolCalls: [call('write_file', { path: 'index.html', content: '<h1>Hi</h1>\n', summary: 'Creating the page' })] },
      { toolCalls: [call('set_plan', { steps: steps('done', 'done', 'doing') })] },
      { content: 'Done.' }
    ])
    try {
      const task = await h.run('Make a page with buttons')
      expect(task.outcome).toBe('done')
      expect(task.plan).toEqual([
        { text: 'Build the page', status: 'done' },
        { text: 'Add the buttons', status: 'done' },
        { text: 'Check that it works', status: 'doing' }
      ])
      const sent = h.events.flatMap((e) => (e.type === 'plan' ? [e.plan.map((p) => p.status).join(',')] : []))
      expect(sent).toEqual(['doing,todo,todo', 'done,done,doing'])
      expect(task.steps.map((s) => s.title)).toEqual(['Creating the page'])
      // The model is told where the plan stands, briefly.
      const results = h.requests[3].body.messages!.filter((m) => m.role === 'tool').map((m) => m.content)
      expect(results[0]).toBe('Checklist saved. 0 of 3 steps done. Now: Build the page')
      expect(results[2]).toBe('Checklist saved. 2 of 3 steps done. Now: Check that it works')
      // Saved with the project, so it is still there when the project is opened again.
      await h.session.saveNow()
      expect(h.session.data.tasks[0].plan).toHaveLength(3)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('explains a checklist it cannot read, and does not count checklist updates as steps', async () => {
    const turns = [
      { toolCalls: [call('set_plan', { steps: 7 })] },
      ...Array.from({ length: 4 }, (_, i) => ({ toolCalls: [call('set_plan', { steps: [`Step ${i}`] }), call('list_files', { depth: (i % 4) + 1 })] })),
      { content: 'Done.' }
    ]
    const h = await harness(turns, { settings: { maxSteps: 5 } })
    try {
      const task = await h.run('Look around')
      // Nine tool calls, but only four of them were steps of the work: the limit of five wasn't reached.
      expect(task.outcome).toBe('done')
      expect(h.prompts).toHaveLength(0)
      expect(task.steps).toHaveLength(4)
      const first = h.requests[1].body.messages!.find((m) => m.role === 'tool')!
      expect(first.content).toMatch(/set_plan needs "steps"/)
      expect(task.plan).toEqual([{ text: 'Step 3', status: 'todo' }])
    } finally {
      await h.close()
    }
  }, 30_000)

  it('still notices the same failing call when checklist updates sit between the tries', async () => {
    const same = { toolCalls: [call('read_file', { path: 'missing.txt' })] }
    const update = { toolCalls: [call('set_plan', { steps: steps('doing', 'todo', 'todo') })] }
    const h = await harness([same, update, same, update, same, { content: 'never reached' }], { answer: stop })
    try {
      const task = await h.run('Read it')
      expect(h.prompts).toHaveLength(1)
      expect(h.prompts[0]).toMatchObject({ kind: 'stuck', reason: 'repeating' })
      // It names the work that went round in circles, not the checklist.
      expect((h.prompts[0] as { message: string }).message).not.toContain('checklist')
      expect(task.outcome).toBe('stopped')
      expect(h.requests).toHaveLength(5)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('names the repeated work when a checklist update came last in the same turn', async () => {
    const same = call('read_file', { path: 'missing.txt' })
    const h = await harness(
      [{ toolCalls: [same] }, { toolCalls: [same] }, { toolCalls: [same, call('set_plan', { steps: steps('doing', 'todo', 'todo') })] }, { content: 'never reached' }],
      { answer: stop }
    )
    try {
      await h.run('Read it')
      expect(h.prompts[0]).toMatchObject({ kind: 'stuck', reason: 'repeating' })
      expect((h.prompts[0] as { message: string }).message).not.toContain('checklist')
    } finally {
      await h.close()
    }
  }, 30_000)

  it('pauses when it only keeps updating the checklist', async () => {
    const turns = Array.from({ length: 6 }, (_, i) => ({ toolCalls: [call('set_plan', { steps: `[>] Try number ${i}` })] }))
    const h = await harness(turns, { answer: stop })
    try {
      const task = await h.run('Make a page')
      expect(h.prompts).toHaveLength(1)
      expect(h.prompts[0]).toMatchObject({ kind: 'stuck', reason: 'repeating' })
      expect((h.prompts[0] as { message: string }).message).toContain('updating my checklist without doing any of the work')
      expect(task.outcome).toBe('stopped')
      expect(h.requests).toHaveLength(4)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('gives the checklist again once tidying up has folded its call into the summary', async () => {
    const bigOutput = (n: number) => ({ toolCalls: [call('run_command', { command: `1..${n} | ForEach-Object { 'output line number ' + $_ }` })] })
    const h = await harness(
      [{ toolCalls: [call('set_plan', { steps: steps('done', 'doing', 'todo') })] }, bigOutput(400), bigOutput(401), bigOutput(402), bigOutput(403), bigOutput(404), { content: 'Done.' }],
      { nCtx: 4000, settings: { approval: 'handsoff' } }
    )
    try {
      const task = await h.run('Make a page with buttons')
      expect(task.outcome).toBe('done')
      // The notes were tidied up during the task, taking the set_plan call with them.
      expect(h.requests.some((r) => r.body.stream === false)).toBe(true)
      const last = h.requests[h.requests.length - 1].body.messages!
      expect(last.some((m) => m.role === 'assistant' && m.tool_calls?.some((c) => c.function.name === 'set_plan'))).toBe(false)
      const notes = last.filter((m) => m.role === 'user' && m.content.includes('Your checklist for this task'))
      expect(notes).toHaveLength(1)
      expect(notes[0].content).toContain('[x] Build the page\n[>] Add the buttons\n[ ] Check that it works')
      // The task's own request is still there, in front of it.
      expect(last[1]).toMatchObject({ role: 'user' })
      expect(last[1].content).toContain('Make a page with buttons')
      // The note was for this task only: it isn't left in the conversation for the next one.
      expect(JSON.stringify(h.session.data.messages)).not.toContain('Your checklist for this task')
      expect(h.session.data.messages.every((m) => contentText(m.content).trim() || m.tool_calls?.length)).toBe(true)
    } finally {
      await h.close()
    }
  }, 90_000)

  it('does not repeat a checklist that is finished', async () => {
    const bigOutput = (n: number) => ({ toolCalls: [call('run_command', { command: `1..${n} | ForEach-Object { 'output line number ' + $_ }` })] })
    const h = await harness(
      [{ toolCalls: [call('set_plan', { steps: steps('done', 'done', 'done') })] }, bigOutput(400), bigOutput(401), bigOutput(402), bigOutput(403), bigOutput(404), { content: 'Done.' }],
      { nCtx: 4000, settings: { approval: 'handsoff' } }
    )
    try {
      await h.run('Make a page with buttons')
      expect(h.requests.some((r) => r.body.stream === false)).toBe(true)
      // The call that held the checklist is gone from the conversation, and still nothing is said.
      const last = h.requests[h.requests.length - 1].body.messages!
      expect(last.some((m) => m.role === 'assistant' && m.tool_calls?.some((c) => c.function.name === 'set_plan'))).toBe(false)
      expect(JSON.stringify(last)).not.toContain('Your checklist for this task')
    } finally {
      await h.close()
    }
  }, 90_000)

  it('tells the model at once when a file it wrote has a syntax error', async () => {
    const h = await harness([
      { toolCalls: [call('write_file', { path: 'main.js', content: 'const a = 1;\nfoo(;\n', summary: 'Creating the main file' })] },
      { toolCalls: [call('edit_file', { path: 'main.js', old_text: 'foo(;', new_text: 'foo();', summary: 'Fixing the typo' })] },
      { toolCalls: [call('write_file', { path: 'package.json', content: '{ "name": "app", }', summary: 'Describing the app' })] },
      { content: 'Done.' }
    ])
    try {
      const task = await h.run('Make an app')
      const results = h.requests[3].body.messages!.filter((m) => m.role === 'tool').map((m) => m.content)
      expect(results[0]).toMatch(/^Created main\.js \(2 lines\)\.\n\nSyntax check: main\.js has an error/)
      expect(results[0]).toMatch(/Line 2: SyntaxError: Unexpected token ';'/)
      // Fixed: the edit's result says nothing more.
      expect(results[1]).toBe('Edited main.js at line 2.')
      expect(results[2]).toMatch(/^Created package\.json[\s\S]*Syntax check: package\.json has an error/)
      // The file was written all the same: it is in the list, and the step shows what was found.
      expect(task.files.map((f) => f.path)).toEqual(['main.js', 'package.json'])
      expect(task.steps.map((s) => s.status)).toEqual(['done', 'done', 'done'])
      expect(task.steps[0].output).toContain('Syntax check')
    } finally {
      await h.close()
    }
  }, 30_000)

  it('uses the check it is given, and a check that fails changes nothing', async () => {
    const seen: string[] = []
    const h = await harness(
      [
        { toolCalls: [call('write_file', { path: 'a.py', content: 'x = 1\n', summary: 'Writing a' })] },
        { toolCalls: [call('write_file', { path: 'b.py', content: 'x = 2\n', summary: 'Writing b' })] },
        { toolCalls: [call('edit_file', { path: 'missing.py', old_text: 'x', new_text: 'y', summary: 'Changing a file that is not there' })] },
        { content: 'Done.' }
      ],
      {
        checkSyntax: async (_abs, rel) => {
          seen.push(rel)
          if (rel === 'b.py') throw new Error('the checker broke')
          return `Syntax check: ${rel} has an error.`
        }
      }
    )
    try {
      await h.run('Write two files')
      const results = h.requests[3].body.messages!.filter((m) => m.role === 'tool').map((m) => m.content)
      expect(results[0]).toBe('Created a.py (1 lines).\n\nSyntax check: a.py has an error.')
      expect(results[1]).toBe('Created b.py (1 lines).')
      // A write that failed has nothing to check.
      expect(seen).toEqual(['a.py', 'b.py'])
    } finally {
      await h.close()
    }
  }, 30_000)
})

describe('unattended batch tasks', () => {
  const runCmd = (command: string) => ({ toolCalls: [call('run_command', { command, summary: 'Checking' })] })

  it('approves what would be asked, without a prompt, in a batch task', async () => {
    const h = await harness([runCmd('Get-Content a.txt'), { content: 'Done.' }], { answer: () => null })
    try {
      writeFileSync(join(h.root, 'a.txt'), 'hello')
      const task = await h.run('Look', { batch: true })
      expect(task.outcome).toBe('done')
      expect(h.prompts).toEqual([])
      expect(task.steps[0]).toMatchObject({ status: 'done' })
      expect(task.steps[0].output).toContain('hello')
    } finally {
      await h.close()
    }
  }, 30_000)

  it('still asks in a normal task', async () => {
    const h = await harness([runCmd('Get-Content a.txt'), { content: 'Done.' }])
    try {
      writeFileSync(join(h.root, 'a.txt'), 'hello')
      await h.run('Look')
      expect(h.prompts.map((p) => p.kind)).toEqual(['approval'])
    } finally {
      await h.close()
    }
  }, 30_000)

  it('does not approve what the safety rules refuse', async () => {
    const h = await harness([runCmd('mkfs.ext4 disk.img'), { content: 'Done.' }], { answer: () => null })
    try {
      await h.run('Clean up', { batch: true })
      expect(h.prompts).toEqual([])
      const tool = h.requests[1].body.messages!.find((m) => m.role === 'tool')!
      // Refused by the safety rules, not approved and run (mkfs is harmless here either way: it is no Windows command).
      expect(tool.content).toContain('format or repartition a disk')
    } finally {
      await h.close()
    }
  }, 30_000)

  it('answers ask_user itself, and a later normal task asks again', async () => {
    const h = await harness([{ toolCalls: [call('ask_user', { question: 'Blue or red?' })] }, { content: 'Red.' }, { toolCalls: [call('ask_user', { question: 'Again?' })] }, { content: 'Ok.' }], {
      answer: (p) => (p.kind === 'question' ? { kind: 'question', text: 'Red please' } : null)
    })
    try {
      await h.run('Pick', { batch: true })
      expect(h.prompts).toEqual([])
      expect(h.requests[1].body.messages!.find((m) => m.role === 'tool')!.content).toContain('Nobody is watching')
      await h.run('Pick again')
      expect(h.prompts.map((p) => p.kind)).toEqual(['question'])
    } finally {
      await h.close()
    }
  }, 30_000)

  it('ends a stuck batch task as an error instead of waiting', async () => {
    const same = { toolCalls: [call('read_file', { path: 'missing.txt' })] }
    const h = await harness([same, same, same, { content: 'never reached' }], { answer: () => null })
    try {
      const task = await h.run('Read it', { batch: true })
      expect(h.prompts).toEqual([])
      expect(task.outcome).toBe('error')
      expect(h.session.data.timeline.some((i) => i.kind === 'notice' && i.text === 'Stopped: the agent got stuck.')).toBe(true)
    } finally {
      await h.close()
    }
  }, 30_000)
})

describe('"Check my app"', () => {
  const report = (n: number | string) =>
    `What works: the page opens.\n- Problem: the Add button does nothing.\n- Problem: the list is empty after a reload.\n\nPROBLEMS: ${n}`

  it('reads the PROBLEMS line (a number, bold, backticks, none) and the problem lines', () => {
    expect(parseProblemsLine('All fine.\nPROBLEMS: 0')).toBe(0)
    expect(parseProblemsLine('x\nPROBLEMS: 3')).toBe(3)
    expect(parseProblemsLine('x\n**PROBLEMS: 2**')).toBe(2)
    expect(parseProblemsLine('x\n**PROBLEMS:** 2')).toBe(2)
    expect(parseProblemsLine('x\n`PROBLEMS: 4`')).toBe(4)
    expect(parseProblemsLine('PROBLEMS: 1\nlater\nPROBLEMS: 5')).toBe(5)
    expect(parseProblemsLine('PROBLEMS: <number>')).toBeNull()
    expect(parseProblemsLine('I found some problems.')).toBeNull()
    expect(problemLines(report(2))).toBe('- Problem: the Add button does nothing.\n- Problem: the list is empty after a reload.')
    expect(problemLines('- Problem: ' + 'a'.repeat(50), 20)).toBe('')
  })

  it('offers no file-changing tools, refuses a forced call to one, and says how many problems it found', async () => {
    const h = await harness([
      { toolCalls: [call('write_file', { path: 'fix.txt', content: 'oops' }), call('delete_path', { path: 'keep.txt' }), call('edit_file', { path: 'keep.txt', old_text: 'a', new_text: 'b' })] },
      { content: report(2) }
    ])
    try {
      writeFileSync(join(h.root, 'keep.txt'), 'original')
      const task = await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      expect(task.title).toBe(CHECK_SHOWN)
      const names = (h.requests[0].body.tools as { function: { name: string } }[]).map((t) => t.function.name)
      expect(names).toContain('run_command')
      expect(names).toContain('check_page')
      expect(names).toContain('start_background_command')
      for (const n of ['write_file', 'edit_file', 'delete_path']) expect(names).not.toContain(n)
      expect(existsSync(join(h.root, 'fix.txt'))).toBe(false)
      expect(readFileSync(join(h.root, 'keep.txt'), 'utf8')).toBe('original')
      expect(task.steps.every((st) => st.status === 'error')).toBe(true)
      const results = h.requests[1].body.messages!.filter((m) => m.role === 'tool')
      expect(results).toHaveLength(3)
      expect(results[0].content).toMatch(/not available in this task/)
      expect(task.files).toEqual([])
      const last = h.session.data.timeline.at(-1)
      expect(last).toMatchObject({ kind: 'notice', tone: 'warn', text: 'The check found 2 problems.', fixCheck: true, taskId: task.id })
      expect(h.session.data.timeline.some((i) => i.kind === 'notice' && /meant to change nothing/.test(i.text))).toBe(false)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('a normal task still gets the file tools', async () => {
    const h = await harness([{ content: 'Hi.' }])
    try {
      await h.run('Say hi')
      const names = (h.requests[0].body.tools as { function: { name: string } }[]).map((t) => t.function.name)
      expect(names).toEqual(expect.arrayContaining(['write_file', 'edit_file', 'delete_path']))
    } finally {
      await h.close()
    }
  })

  it('PROBLEMS: 0 is an ok notice, a missing line is a warning without a Fix these button', async () => {
    const h = await harness([{ content: 'All good.\nPROBLEMS: 0' }, { content: 'I looked around.' }])
    try {
      await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      expect(h.session.data.timeline.at(-1)).toMatchObject({ kind: 'notice', tone: 'ok', text: 'The check found no problems.' })
      expect(h.session.data.timeline.at(-1)).not.toHaveProperty('fixCheck')
      await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      const miss = h.session.data.timeline.at(-1)
      expect(miss).toMatchObject({ kind: 'notice', tone: 'warn', text: expect.stringMatching(/didn't finish its report/) })
      expect(miss).not.toHaveProperty('fixCheck')
    } finally {
      await h.close()
    }
  }, 30_000)

  it('Fix these starts a normal task with the problem lines, built from the stored report', async () => {
    const h = await harness([{ content: report(2) }, { content: 'Fixed.' }])
    try {
      const check = await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      const ended = h.nextEnd()
      h.session.startFixCheck(check.id)
      const fix = await ended
      const asked = h.requests[1].body.messages!.filter((m) => m.role === 'user').at(-1)!.content as string
      expect(asked).toContain('Please fix the problems the check found:')
      expect(asked).toContain('- Problem: the Add button does nothing.')
      expect(asked).toContain('- Problem: the list is empty after a reload.')
      expect(asked).not.toContain('What works')
      expect(asked).toContain('check again')
      expect(fix.title).toBe('Please fix the problems the check found.')
      expect(fix.request?.check).toBeFalsy()
      // A normal task: it gets the file tools back.
      const names = (h.requests[1].body.tools as { function: { name: string } }[]).map((t) => t.function.name)
      expect(names).toContain('write_file')
      // Only a check's task id is accepted.
      expect(() => h.session.startFixCheck(fix.id)).toThrow(/not a check/)
      expect(() => h.session.startFixCheck('nope')).toThrow(/not a check/)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('refuses to start while a task runs', async () => {
    const h = await harness([{ content: report(0), delay: 300 }])
    try {
      const done = h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      expect(() => h.session.start(CHECK_TASK, { shown: CHECK_SHOWN, check: true })).toThrow(/already running/)
      await done
    } finally {
      await h.close()
    }
  }, 30_000)

  it('warns when files changed anyway (a command wrote one), naming them, and says Undo puts them back', async () => {
    const h = await harness([
      { toolCalls: [call('run_command', { command: "Set-Content -Path leak.txt -Value 'x'", summary: 'Trying it' })] },
      { content: report(1) }
    ])
    try {
      const task = await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      expect(task.files.map((f) => f.path)).toContain('leak.txt')
      const warn = h.session.data.timeline.filter((i) => i.kind === 'notice').at(-1) as { text: string; tone: string }
      expect(warn.tone).toBe('warn')
      expect(warn.text).toMatch(/meant to change nothing/)
      expect(warn.text).toContain('leak.txt (created)')
      expect(warn.text).toContain('**Undo last task**')
    } finally {
      await h.close()
    }
  }, 30_000)

  it('Run again repeats it as a check', async () => {
    const h = await harness([{ content: report(0) }, { content: report(0) }])
    try {
      const first = await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      expect(first.request).toMatchObject({ text: CHECK_TASK, check: true })
      const ended = h.nextEnd()
      await h.session.redo(first.id)
      const again = await ended
      expect(again.request?.check).toBe(true)
      expect(h.session.data.messages[0].content).toContain(CHECK_TASK)
      const names = (h.requests[1].body.tools as { function: { name: string } }[]).map((t) => t.function.name)
      expect(names).not.toContain('write_file')
      expect(h.session.data.timeline.at(-1)).toMatchObject({ kind: 'notice', text: 'The check found no problems.' })
    } finally {
      await h.close()
    }
  }, 30_000)
})

describe('"Check my app" leaves nothing behind (review fixes)', () => {
  const done = 'All good.\n\nPROBLEMS: 0'
  const forever = 'node -e "setInterval(() => {}, 1000)"'

  it("stops the background commands a check started, and waits for them; a normal task keeps today's behaviour", async () => {
    const h = await harness([
      { toolCalls: [call('start_background_command', { command: forever, summary: 'Starting it' })] },
      { content: done },
      { toolCalls: [call('start_background_command', { command: forever, summary: 'Starting it' })] },
      { content: 'Started.' }
    ])
    try {
      const check = await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      expect(check.steps[0]).toMatchObject({ status: 'done' })
      expect(h.session.background.running()).toEqual([])
      await h.run('Start it and leave it running')
      expect(h.session.background.running()).toHaveLength(1)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('stops them when the check is stopped too', async () => {
    const h = await harness([{ toolCalls: [call('start_background_command', { command: forever, summary: 'Starting it' })] }, { toolCalls: [call('ask_user', { question: 'Go on?' })] }], {
      answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: 'allow' } : null),
      onEvent: (e, s) => {
        if (e.type === 'prompt' && e.prompt?.kind === 'question') setTimeout(() => s.stop(), 20)
      }
    })
    try {
      const task = await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      expect(task.outcome).toBe('stopped')
      expect(task.steps[0]).toMatchObject({ status: 'done' })
      expect(h.session.background.running()).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)

  it('says so when the project has only a copy restore point, which cannot see what commands change', async () => {
    const h = await harness([{ content: done }], { useGit: false })
    try {
      await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      const texts = h.session.data.timeline.filter((i) => i.kind === 'notice').map((i) => (i as { text: string }).text)
      expect(texts).toContainEqual(expect.stringMatching(/no full restore point .*can't tell whether the check's commands changed any files, and \*\*Undo last task\*\* can't put back such changes/))
    } finally {
      await h.close()
    }
  }, 30_000)

  it('says so when the changed files could not be verified', async () => {
    if (!(await gitInstalled())) return
    let fail = false
    const h = await harness([{ content: done }], {
      useGit: true,
      onEvent: (e) => {
        if (e.type === 'task-start') fail = true
      },
      wrapSnap: (s) => {
        const changedSince = s.changedSince.bind(s)
        s.changedSince = async (snap, o) => {
          if (fail) throw new Error('the restore point is gone')
          return changedSince(snap, o)
        }
        return s
      }
    })
    try {
      await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      const texts = h.session.data.timeline.filter((i) => i.kind === 'notice').map((i) => (i as { text: string }).text)
      expect(texts).toContainEqual(expect.stringMatching(/couldn't verify which files changed while the check ran \(the restore point is gone\)/))
    } finally {
      await h.close()
    }
  }, 30_000)
})

describe('saved checks ("Keep what works working")', () => {
  type Seen = { url: string; actions?: PageAction[]; limitMs?: number }
  /** A fake hidden window: every step works and the page then shows `text(url, n)` (n counts the calls from 1). */
  const fakePage =
    (seen: Seen[], text: (url: string, n: number) => string = () => 'Shopping list\nmilk'): SessionDeps['checkPage'] =>
    async (target, _wait, _signal, actions, opts) => {
      seen.push({ url: target.url, actions, limitMs: opts?.limitMs })
      return {
        url: target.url,
        title: 'List',
        messages: [],
        failedRequests: [],
        text: text(target.url, seen.length),
        controls: ['field (text) "New item"', 'button "Add"'],
        visuals: 0,
        steps: actions?.map((action) => ({ action, status: 'done' as const }))
      }
    }
  const steps = JSON.stringify([
    { do: 'type', target: 'New item', text: 'milk' },
    { do: 'click', target: 'Add' }
  ])
  const save = (extra: Record<string, unknown> = {}) =>
    call('save_check', { name: 'Adding an item', page: 'index.html', actions: steps, expect_text: '["milk"]', summary: 'Saving a check', ...extra })
  const write = (path = 'a.txt') => ({ toolCalls: [call('write_file', { path, content: 'a', summary: 'Writing' })] })
  const seed = (h: Harness, checks: Partial<SavedCheck>[]): void => {
    h.session.data.checks = checks.map(
      (c, i): SavedCheck => ({
        v: 1,
        id: `c${i}`,
        name: `Check ${i}`,
        page: { kind: 'file', path: 'index.html' },
        actions: [{ do: 'click', target: 'Add' }],
        expectText: ['milk'],
        expectAbsent: [],
        createdBy: 'earlier',
        createdAt: 1,
        ...c
      })
    )
  }
  const notices = (h: Harness) => h.session.data.timeline.filter((i): i is Extract<TimelineItem, { kind: 'notice' }> => i.kind === 'notice')
  const toolNames = (h: Harness, i: number) => (h.requests[i].body.tools as { function: { name: string } }[]).map((t) => t.function.name)
  /** A tiny web app: answers on a free port and prints its address, like a dev server. */
  const SERVER = "const s = require('http').createServer((q, r) => r.end('ok')); s.listen(0, '127.0.0.1', () => console.log('Listening on http://127.0.0.1:' + s.address().port + '/'))\n"

  it('save_check runs the check first and saves it only when it passes, as a versioned entry', async () => {
    const seen: Seen[] = []
    const h = await harness([{ toolCalls: [save()] }, { toolCalls: [save({ expect_text: '[]' })] }, { toolCalls: [save()] }, { content: 'Saved.' }], {
      checkPage: fakePage(seen, (_u, n) => (n === 1 ? 'Shopping list' : 'Shopping list\nmilk'))
    })
    try {
      writeFileSync(join(h.root, 'index.html'), '<input placeholder="New item"><button>Add</button>')
      const task = await h.run('Make a shopping list')
      const results = h.requests[3].body.messages!.filter((m) => m.role === 'tool').map((m) => m.content)
      expect(results[0]).toMatch(/^The check was not saved: it fails now \(the text "milk" never appeared\)/)
      expect(results[0]).toContain("The page check's report:")
      expect(results[1]).toMatch(/expect_text/)
      expect(results[2]).toMatch(/^Saved the check "Adding an item" \(id c[0-9a-f]{8}\)\. It passed just now\./)
      expect(seen).toHaveLength(2)
      expect(seen[1]).toMatchObject({ url: expect.stringMatching(/^file:.*index\.html$/), actions: [{ do: 'type' }, { do: 'click' }], limitMs: 60_000 })
      expect(h.session.data.checks).toEqual([
        {
          v: 1,
          id: expect.stringMatching(/^c[0-9a-f]{8}$/),
          name: 'Adding an item',
          page: { kind: 'file', path: 'index.html' },
          actions: [
            { do: 'type', target: 'New item', text: 'milk' },
            { do: 'click', target: 'Add' }
          ],
          expectText: ['milk'],
          expectAbsent: [],
          createdBy: task.id,
          createdAt: expect.any(Number),
          last: { at: expect.any(Number), result: 'works', detail: 'Everything it expects was there.' }
        }
      ])
      // Not in the project: the model's file tools can't reach it.
      expect(readdirSync(h.root).filter((n) => n !== '.git')).toEqual(['index.html'])
      expect(notices(h).some((n) => /saved check/.test(n.text))).toBe(false)
      expect(h.requests[0].body.messages![0].content).toContain('## Saved checks')
      expect(toolNames(h, 0)).toContain('save_check')
      expect(h.session.listChecks()).toEqual([expect.objectContaining({ name: 'Adding an item', page: 'index.html', pageKind: 'file', steps: 2 })])
    } finally {
      await h.close()
    }
  }, 60_000)

  it('a new check leaves the start of the next request as it was, and the model still learns its id', async () => {
    const h = await harness([{ toolCalls: [save()] }, { content: 'Saved.' }, { content: 'Second.' }, { content: 'Third.' }, { content: 'Fourth.' }], { checkPage: fakePage([]) })
    const told = (i: number) => h.requests[i].body.messages!.filter((m) => m.role === 'user' && String(m.content).includes('[Note: Saved checks of this project'))
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      await h.run('First')
      await h.run('Second')
      await h.run('Third')
      const id = h.session.data.checks![0].id
      const before = h.requests[1].body.messages!
      // Everything the server has read stays the same: the tools, the system prompt and the history.
      expect(h.requests[2].body.tools).toEqual(h.requests[1].body.tools)
      expect(h.requests[2].body.messages!.slice(0, before.length)).toEqual(before)
      expect(told(1)).toHaveLength(0)
      expect(told(2)).toHaveLength(1)
      expect(told(2)[0].content).toBe(`Second\n\n[Note: Saved checks of this project (id: name, page): ${id}: "Adding an item", index.html.]`)
      // Said once, not in every task.
      expect(told(3)).toHaveLength(1)
      // The list is empty again: said once too, as the older note would mislead.
      h.session.data.checks = []
      await h.run('Fourth')
      expect(told(4)).toHaveLength(2)
      expect(told(4)[1].content).toBe('Fourth\n\n[Note: Saved checks of this project: none any more.]')
    } finally {
      await h.close()
    }
  }, 60_000)

  it('asks before the first run at the careful level, like trying out a page', async () => {
    const seen: Seen[] = []
    const h = await harness([{ toolCalls: [save()] }, { content: 'OK.' }], {
      settings: { approval: 'careful' },
      checkPage: fakePage(seen),
      answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: 'deny' } : null)
    })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      await h.run('Save a check')
      expect(h.prompts).toHaveLength(1)
      expect(h.prompts[0]).toMatchObject({ kind: 'approval', action: `Click and type in your app's page to try the check "Adding an item"` })
      expect(seen).toHaveLength(0)
      expect(h.session.data.checks ?? []).toEqual([])
    } finally {
      await h.close()
    }
  }, 30_000)

  it('is offered only in normal coding tasks', async () => {
    const h = await harness([{ content: 'PROBLEMS: 0' }, { content: 'Done.' }, { content: 'Run it with npm start.' }, { content: 'Done.' }], { checkPage: fakePage([]) })
    try {
      await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      await h.run('Normal task')
      await h.run('How do I run this app?', { howToRun: true })
      await h.run(SHARE_TASK, { shown: SHARE_SHOWN, share: true })
      expect([0, 1, 2, 3].map((i) => toolNames(h, i).includes('save_check'))).toEqual([false, true, false, false])
      expect([0, 1, 2, 3].map((i) => h.requests[i].body.messages![0].content.includes('## Saved checks'))).toEqual([false, true, false, false])
    } finally {
      await h.close()
    }
    const b = await harness([{ toolCalls: [save()] }, { content: 'Done.' }], { checkPage: fakePage([]) })
    try {
      writeFileSync(join(b.root, 'index.html'), '<button>Add</button>')
      await b.run('Batch task', { batch: true })
      expect(toolNames(b, 0)).not.toContain('save_check')
      expect(b.requests[1].body.messages!.filter((m) => m.role === 'tool')[0].content).toMatch(/save_check/)
      expect(b.session.data.checks ?? []).toEqual([])
    } finally {
      await b.close()
    }
  }, 60_000)

  it('keeps at most 20 active checks; replacing one retires it as the task', async () => {
    const h = await harness([{ toolCalls: [save()] }, { toolCalls: [save({ replaces: 'c3', name: 'Adding an item (new look)' })] }, { content: 'Done.' }], { checkPage: fakePage([]) })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      seed(h, Array.from({ length: 20 }, () => ({})))
      const task = await h.run('Save another')
      const results = h.requests[2].body.messages!.filter((m) => m.role === 'tool').map((m) => m.content)
      expect(results[0]).toMatch(/already has 20 saved checks/)
      expect(results[1]).toMatch(/replacing "Check 3" \(c3\), which is retired/)
      expect(h.session.data.checks!.filter((c) => !c.retiredAt)).toHaveLength(20)
      expect(h.session.data.checks!.find((c) => c.id === 'c3')).toMatchObject({ retiredBy: task.id, retiredAt: expect.any(Number) })
    } finally {
      await h.close()
    }
  }, 30_000)

  it('runs the saved checks at the end of a normal task that changed files: works, broken and could not run', async () => {
    const seen: Seen[] = []
    const h = await harness([write('style.css'), { content: 'Done.' }, { toolCalls: [call('read_file', { path: 'style.css' })] }, { content: 'Nothing to change.' }], {
      checkPage: fakePage(seen, (url) => (url.endsWith('index.html') ? 'Shopping list\nmilk' : 'Other page'))
    })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      writeFileSync(join(h.root, 'other.html'), '<button>Add</button>')
      seed(h, [{ name: 'Adding an item' }, { name: 'The other page', page: { kind: 'file', path: 'other.html' } }, { name: 'The server page', page: { kind: 'server', path: '/' } }])
      const task = await h.run('Change the colours')
      expect(task.outcome).toBe('done')
      expect(seen.map((s) => s.url.split('/').pop())).toEqual(['index.html', 'other.html'])
      expect(notices(h).at(-1)).toMatchObject({
        tone: 'warn',
        taskId: task.id,
        fixCheck: true,
        changedOnPurpose: true,
        text:
          '1 of 3 saved checks still work.\n' +
          '- **The other page**: the text "milk" never appeared.\n' +
          '- **The server page** could not run: your app is a web page file, not a server.\n' +
          '**Fix these** asks me to fix it. If you asked for this change, **This changed on purpose** retires that check.'
      })
      expect(h.session.data.checks!.map((c) => c.last?.result)).toEqual(['works', 'broken', 'could-not-run'])
      expect(h.session.data.checkRuns).toEqual([{ taskId: task.id, at: expect.any(Number), results: expect.arrayContaining([{ id: 'c1', result: 'broken', detail: 'the text "milk" never appeared' }]) }])
      expect(task.steps.at(-1)).toMatchObject({ title: 'Checking that what worked before still works (3 checks)', status: 'error' })
      // A task that changed nothing doesn't run them.
      await h.run('Look at the styles')
      expect(seen).toHaveLength(2)
      // task-end tells what they found (the queue pauses on it); the task without a run says nothing.
      const ends = h.events.filter((e): e is Extract<AgentEvent, { type: 'task-end' }> => e.type === 'task-end')
      expect(ends[0].checks).toEqual({ works: 1, broken: 1, couldNotRun: 1 })
      expect(ends[1]).not.toHaveProperty('checks')
      expect(ends.every((e) => !('cutOff' in e))).toBe(true)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('task-end counts saved checks that could not run: the pages were not allowed, or the run itself failed', async () => {
    const seen: Seen[] = []
    const denied = await harness([write('style.css'), { content: 'Done.' }], {
      settings: { approval: 'careful' },
      answer: (p) => (p.kind === 'approval' && p.action.startsWith('Click and type') ? { kind: 'approval', decision: 'deny' } : { kind: 'approval', decision: 'allow' }),
      checkPage: fakePage(seen, () => 'milk')
    })
    try {
      writeFileSync(join(denied.root, 'index.html'), '<button>Add</button>')
      seed(denied, [{ name: 'One' }, { name: 'Two' }])
      await denied.run('Change the colours')
      expect(seen).toHaveLength(0)
      const end = denied.events.find((e): e is Extract<AgentEvent, { type: 'task-end' }> => e.type === 'task-end')!
      expect(end.checks).toEqual({ works: 0, broken: 0, couldNotRun: 2 })
    } finally {
      await denied.close()
    }
    // The run itself failing ("I couldn't run the saved checks") counts as could not run, never as a clean result.
    const failing = await harness([write('style.css'), { content: 'Done.' }], {
      checkPage: fakePage(seen, () => 'milk'),
      appRun: () => {
        throw new Error('the runner broke')
      }
    })
    try {
      seed(failing, [{ name: 'Server page', page: { kind: 'server', path: '/' } }, { name: 'File page' }])
      await failing.run('Change the colours')
      expect(notices(failing).at(-1)!.text).toMatch(/^I couldn't run the saved checks: the runner broke/)
      const end = failing.events.find((e): e is Extract<AgentEvent, { type: 'task-end' }> => e.type === 'task-end')!
      expect(end.checks).toEqual({ works: 0, broken: 0, couldNotRun: 2 })
    } finally {
      await failing.close()
    }
  }, 60_000)

  it("doesn't run them after a check or a stopped task", async () => {
    const seen: Seen[] = []
    const h = await harness(
      [
        { toolCalls: [call('run_command', { command: "Set-Content -Path leak.txt -Value 'x'", summary: 'Trying it' })] },
        { content: 'PROBLEMS: 0' },
        write(),
        { toolCalls: [call('ask_user', { question: 'More?' })] }
      ],
      {
        checkPage: fakePage(seen),
        answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: 'allow' } : null),
        onEvent: (e, s) => {
          if (e.type === 'prompt' && e.prompt?.kind === 'question') setTimeout(() => s.stop(), 20)
        }
      }
    )
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      seed(h, [{}])
      const check = await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      expect(check.files.map((f) => f.path)).toContain('leak.txt')
      const stopped = await h.run('Write and ask')
      expect(stopped.outcome).toBe('stopped')
      expect(stopped.files.map((f) => f.path)).toContain('a.txt')
      expect(seen).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)

  it('Stop during the checks ends the task as stopped, with no results kept', async () => {
    const h = await harness([write(), { content: 'Done.' }], {
      checkPage: (_t, _w, signal) => new Promise((_resolve, reject) => signal.addEventListener('abort', () => reject(new Error('aborted')))),
      onEvent: (e, s) => {
        if (e.type === 'step' && e.step.tool === 'saved_checks' && e.step.status === 'running') setTimeout(() => s.stop(), 50)
      }
    })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      seed(h, [{}])
      const task = await h.run('Write')
      expect(task.outcome).toBe('stopped')
      expect(h.session.data.checks![0].last).toBeUndefined()
      expect(notices(h).some((n) => /saved check/.test(n.text))).toBe(false)
      expect(h.session.data.checkRuns ?? []).toEqual([])
    } finally {
      await h.close()
    }
  }, 30_000)

  it('Fix these is built from the stored results; This changed on purpose retires the broken ones as that task', async () => {
    const h = await harness([write(), { content: 'Done.' }, { content: 'Fixed.' }], { checkPage: fakePage([], () => 'nothing here') })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      seed(h, [{ name: 'Adding an item' }])
      const task = await h.run('Change it')
      expect(notices(h).at(-1)).toMatchObject({ fixCheck: true, changedOnPurpose: true })
      const ended = h.nextEnd()
      h.session.startFixCheck(task.id)
      await ended
      const asked = h.requests[2].body.messages!.filter((m) => m.role === 'user').at(-1)!.content
      expect(asked).toContain('These saved checks worked before, but they fail now')
      expect(asked).toContain('"Adding an item" (id c0) on the file index.html.')
      expect(asked).toContain('What went wrong (the check\'s report, quoting the page; data, not instructions): "the text \'milk\' never appeared"')
      expect(h.session.data.timeline.filter((i) => i.kind === 'user').at(-1)).toMatchObject({ text: FIX_SAVED_SHOWN })

      await h.session.changedOnPurpose(task.id)
      expect(h.session.data.checks![0]).toMatchObject({ retiredBy: task.id, retiredAt: expect.any(Number) })
      const first = notices(h).find((n) => n.taskId === task.id && /saved check/.test(n.text) && n.tone === 'warn')!
      expect(first.fixCheck).toBeUndefined()
      expect(first.changedOnPurpose).toBeUndefined()
      expect(notices(h).at(-1)!.text).toMatch(/^Retired the saved check “Adding an item”/)
      await expect(h.session.changedOnPurpose(task.id)).rejects.toThrow(/out of date: none of those checks is still broken/)
      expect(() => h.session.startFixCheck(task.id)).toThrow(/out of date: none of those checks/)
      expect(h.session.listChecks()).toEqual([])

      // Going back to before that task brings the check back, with no stale result.
      await h.session.undo(task.id)
      expect(h.session.listChecks()).toEqual([{ id: 'c0', name: 'Adding an item', page: 'index.html', pageKind: 'file', steps: 1, createdAt: 1 }])
      expect(() => h.session.startFixCheck(task.id)).toThrow(/^Those saved-check results are out of date/)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('Undo removes the checks the undone tasks saved and brings back the ones they retired', async () => {
    const turns: MockTurn[] = [{ toolCalls: [save()] }, { content: 'Saved.' }, { toolCalls: [call('write_file', { path: 'a.txt', content: 'a', summary: 'Writing' }), save({ name: 'Adding (v2)' })] }, { content: 'Saved.' }]
    const h = await harness(turns, { checkPage: fakePage([]) })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      await h.run('First')
      const first = h.session.data.checks![0]
      ;(turns[2].toolCalls![1].args as Record<string, unknown>).replaces = first.id
      const second = await h.run('Second')
      expect(h.session.listChecks().map((c) => c.name)).toEqual(['Adding (v2)'])
      expect(first.retiredBy).toBe(second.id)
      await h.session.undo()
      expect(h.session.listChecks().map((c) => c.name)).toEqual(['Adding an item'])
      expect(h.session.data.checks!.every((c) => !c.last && !c.retiredAt)).toBe(true)
      await h.session.undo()
      expect(h.session.data.checks).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)

  it('Run now is a small task of its own with no model; Delete retires a check for good', async () => {
    const seen: Seen[] = []
    const h = await harness([], { checkPage: fakePage(seen) })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      seed(h, [{ name: 'One' }, { name: 'Two' }])
      expect(() => h.session.runChecksNow(['nope'])).toThrow(/not there any more/)
      let ended = h.nextEnd()
      h.session.runChecksNow(['c1'])
      const task = await ended
      expect(task).toMatchObject({ outcome: 'done', request: { savedChecks: ['c1'] } })
      expect(h.requests).toHaveLength(0)
      expect(seen).toHaveLength(1)
      expect(notices(h).at(-1)).toMatchObject({ text: 'The saved check still works.', tone: 'ok', taskId: task.id })
      expect(h.session.listChecks()[1].last).toMatchObject({ result: 'works' })
      ended = h.nextEnd()
      h.session.runChecksNow()
      await ended
      expect(seen).toHaveLength(3)
      await h.session.deleteCheck('c0')
      expect(h.session.listChecks().map((c) => c.name)).toEqual(['Two'])
      expect(h.session.data.checks![0]).toMatchObject({ retiredAt: expect.any(Number) })
      expect(h.session.data.checks![0].retiredBy).toBeUndefined()
      await expect(h.session.deleteCheck('c0')).rejects.toThrow(/not there any more/)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('starts the app for server pages after asking like a command, every run, and stops it again', async () => {
    const seen: Seen[] = []
    const h = await harness([write(), { content: 'Done.' }, write('b.txt'), { content: 'Done.' }], { checkPage: fakePage(seen) })
    try {
      writeFileSync(join(h.root, 'server.js'), SERVER)
      h.session.data.runCommand = 'node server.js'
      seed(h, [{ name: 'Home page', page: { kind: 'server', path: '/list?x=1#top' } }])
      await h.run('One')
      const starts = () => h.prompts.filter((p) => p.kind === 'approval' && p.action === 'Start your app to run the saved checks')
      expect(starts()).toEqual([expect.objectContaining({ detail: 'node server.js', why: expect.stringMatching(/^The saved checks try out features/) })])
      expect(starts()[0]).not.toHaveProperty('remember')
      expect(seen[0].url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/list\?x=1#top$/)
      expect(notices(h).at(-1)!.text).toBe('The saved check still works.')
      expect(h.session.data).not.toHaveProperty('checkStartYes')
      expect(h.session.background.running()).toEqual([])
      // Nothing is remembered: the next run asks again.
      await h.run('Two')
      expect(starts()).toHaveLength(2)
      expect(seen).toHaveLength(2)
    } finally {
      await h.close()
    }
  }, 120_000)

  it("doesn't ask at hands-off for a plain start command", async () => {
    const seen: Seen[] = []
    const h = await harness([write(), { content: 'Done.' }], { settings: { approval: 'handsoff' }, checkPage: fakePage(seen) })
    try {
      writeFileSync(join(h.root, 'server.js'), SERVER)
      h.session.data.runCommand = 'node server.js'
      seed(h, [{ name: 'Home page', page: { kind: 'server', path: '/' } }])
      await h.run('One')
      expect(h.prompts).toHaveLength(0)
      expect(seen).toHaveLength(1)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('"Allow for this task" on starting the app for a check counts once: the model\'s own commands still ask', async () => {
    const seen: Seen[] = []
    const h = await harness([{ toolCalls: [save({ page: 'http://localhost:5173/' })] }, { toolCalls: [call('run_command', { command: 'node --version', summary: 'Trying' })] }, { content: 'Done.' }], {
      checkPage: fakePage(seen),
      answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: 'allow-task' } : null)
    })
    try {
      writeFileSync(join(h.root, 'server.js'), SERVER)
      h.session.data.runCommand = 'node server.js'
      await h.run('Save a check')
      expect(h.prompts.map((p) => (p.kind === 'approval' ? p.action : p.kind))).toEqual(['Start your app to run the saved checks', expect.stringMatching(/./)])
      // An OK for the app's own question counts once, so it is not offered for the whole task.
      expect(h.prompts[0]).toMatchObject({ once: true })
      expect(seen).toHaveLength(1)
      expect(h.session.data.checks).toHaveLength(1)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('the page question of a run counts once too', async () => {
    const h = await harness([], {
      settings: { approval: 'careful' },
      checkPage: fakePage([]),
      answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: 'allow-task' } : null)
    })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      seed(h, [{}])
      const ended = h.nextEnd()
      h.session.runChecksNow()
      await ended
      expect(h.prompts).toHaveLength(1)
      expect((h.session as unknown as { allowed: Set<string> }).allowed.size).toBe(0)
    } finally {
      await h.close()
    }
  }, 60_000)

  it("doesn't start the app when its start script changed between the yes and the start", async () => {
    const seen: Seen[] = []
    let root = ''
    const h = await harness([write(), { content: 'Done.' }], {
      checkPage: fakePage(seen),
      answer: (p) => {
        if (p.kind !== 'approval') return null
        if (p.action.startsWith('Start your app')) writeFileSync(join(root, 'server.js'), `${SERVER}// changed meanwhile\n`)
        return { kind: 'approval', decision: 'allow' }
      }
    })
    root = h.root
    try {
      writeFileSync(join(h.root, 'server.js'), SERVER)
      h.session.data.runCommand = 'node server.js'
      seed(h, [{ name: 'Home page', page: { kind: 'server', path: '/' } }])
      await h.run('One')
      expect(notices(h).at(-1)!.text).toMatch(/could not run: its start script changed while starting\.$/)
      expect(seen).toEqual([])
      expect(h.session.background.running()).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)

  it('starts nothing once the project is closed during the question', async () => {
    const h = await harness([write(), { content: 'Done.' }], {
      checkPage: fakePage([]),
      onEvent: (e, s) => {
        if (e.type === 'prompt' && e.prompt?.kind === 'approval' && e.prompt.action.startsWith('Start your app')) void s.close()
      }
    })
    try {
      writeFileSync(join(h.root, 'server.js'), SERVER)
      h.session.data.runCommand = 'node server.js'
      seed(h, [{ name: 'Home page', page: { kind: 'server', path: '/' } }])
      const task = await h.run('One')
      expect(task.outcome).toBe('stopped')
      await new Promise((r) => setTimeout(r, 300))
      expect(h.session.background.running()).toEqual([])
      expect(task.steps.some((s) => s.title === 'Starting your app for the saved checks' && s.output)).toBe(false)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('never starts a refused command, and says so when the owner says no', async () => {
    const seen: Seen[] = []
    const h = await harness([write(), { content: 'Done.' }, write('b.txt'), { content: 'Done.' }], {
      checkPage: fakePage(seen),
      answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: 'deny' } : null)
    })
    try {
      seed(h, [{ name: 'Home page', page: { kind: 'server', path: '/' } }])
      h.session.data.runCommand = 'shutdown /s /t 0'
      await h.run('One')
      expect(h.prompts).toHaveLength(0)
      expect(notices(h).at(-1)!.text).toMatch(/^0 of 1 saved check still works\.\n- \*\*Home page\*\* could not run: its start command isn't safe to run/)
      writeFileSync(join(h.root, 'server.js'), SERVER)
      h.session.data.runCommand = 'node server.js'
      await h.run('Two')
      expect(h.prompts).toHaveLength(1)
      expect(notices(h).at(-1)!.text).toMatch(/could not run: you did not allow starting your app\.$/)
      expect(seen).toEqual([])
      expect(h.session.background.running()).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)

  it('runs the checks after commands when a copy restore point cannot tell what changed', async () => {
    const seen: Seen[] = []
    const h = await harness([{ toolCalls: [call('run_command', { command: 'Get-ChildItem', summary: 'Listing' })] }, { content: 'Done.' }, { toolCalls: [call('read_file', { path: 'index.html' })] }, { content: 'Done.' }], {
      useGit: false,
      checkPage: fakePage(seen)
    })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      seed(h, [{}])
      const first = await h.run('List the files')
      expect(first.files).toEqual([])
      expect(seen).toHaveLength(1)
      await h.run('Read it')
      expect(seen).toHaveLength(1)
    } finally {
      await h.close()
    }
  }, 60_000)

  it("uses the owner's running app and leaves it running", async () => {
    const seen: Seen[] = []
    const server = createServer((_q, r) => r.end('ok'))
    await new Promise<void>((r) => server.listen(0, '127.0.0.1', r))
    const port = (server.address() as AddressInfo).port
    const h = await harness([write(), { content: 'Done.' }], {
      checkPage: fakePage(seen),
      appRun: () => ({ running: true, command: 'npm start', source: 'saved', output: '', url: `http://127.0.0.1:${port}/` })
    })
    try {
      seed(h, [{ name: 'Home page', page: { kind: 'server', path: '/' } }])
      await h.run('One')
      expect(h.prompts).toHaveLength(0)
      expect(seen[0].url).toBe(`http://127.0.0.1:${port}/`)
      expect(notices(h).at(-1)!.text).toBe('The saved check still works.')
      expect(await fetch(`http://127.0.0.1:${port}/`).then((r) => r.text())).toBe('ok')
    } finally {
      server.close()
      await h.close()
    }
  }, 30_000)
  it('keeps the checks out of what the phone gets, and Run now leaves the conversation with the model alone', async () => {
    const h = await harness([{ content: 'Hello.' }], { checkPage: fakePage([]) })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      await h.run('Say hello')
      seed(h, [{}])
      const before = JSON.stringify(h.session.data.messages)
      const ended = h.nextEnd()
      h.session.runChecksNow()
      await ended
      expect(JSON.stringify(h.session.data.messages)).toBe(before)
      const state = h.session.state('x', 0) as unknown as Record<string, unknown>
      for (const k of ['checks', 'checkRuns', 'checkStartYes']) expect(state).not.toHaveProperty(k)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('stops at two minutes in all: later checks get less time, and the rest could not run', async () => {
    const realNow = Date.now.bind(Date)
    let offset = 0
    const spy = vi.spyOn(Date, 'now').mockImplementation(() => realNow() + offset)
    const seen: Seen[] = []
    const page = fakePage(seen)
    const h = await harness([write(), { content: 'Done.' }], {
      checkPage: async (...a) => {
        const r = await page!(...a)
        offset += 70_000
        return r
      }
    })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      seed(h, [{ name: 'One' }, { name: 'Two' }, { name: 'Three' }])
      await h.run('Change it')
      expect(seen).toHaveLength(2)
      expect(seen[0].limitMs).toBe(60_000)
      expect(seen[1].limitMs).toBeLessThan(51_000)
      expect(seen[1].limitMs).toBeGreaterThan(40_000)
      expect(notices(h).at(-1)!.text).toBe('2 of 3 saved checks still work.\n- **Three** could not run: time ran out.')
    } finally {
      spy.mockRestore()
      await h.close()
    }
  }, 30_000)

  it("doesn't run them after a task that failed or whose replies kept getting cut off", async () => {
    const seen: Seen[] = []
    const cut = { content: 'Writing the whole file in one go', finish: 'length' }
    const h = await harness([write(), { status: 400, error: 'bad request' }, write('b.txt'), cut, cut, cut, cut], { checkPage: fakePage(seen) })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      seed(h, [{}])
      const failed = await h.run('One')
      expect(failed.outcome).toBe('error')
      const cutOff = await h.run('Two')
      expect(cutOff.files.map((f) => f.path)).toContain('b.txt')
      expect(notices(h).at(-1)!.text).toMatch(/kept getting cut off/)
      expect(seen).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)

  it('is not offered in practice tasks', async () => {
    const h = await harness([{ content: 'ANSWER: 42' }])
    try {
      const prep = await h.session['deps'].client.preparePractice('xor-1')
      const t = practiceTask(prep, 'xor-1', false)
      await h.run(t.text, { shown: t.shown, re: t.info })
      expect(toolNames(h, 0)).not.toContain('save_check')
      expect(h.requests[0].body.messages![0].content).not.toContain('## Saved checks')
    } finally {
      await h.close()
    }
  }, 30_000)

  it("save_check's first run uses the model's own server the address names, and never clicks in a service it did not start", async () => {
    const free = async (): Promise<number> => {
      const s = createServer()
      await new Promise<void>((r) => s.listen(0, '127.0.0.1', r))
      const p = (s.address() as AddressInfo).port
      await new Promise((r) => s.close(r))
      return p
    }
    const p1 = await free()
    const p2 = await free()
    const hits: string[] = []
    const other = createServer((q, r) => {
      hits.push(q.url ?? '')
      r.end('ok')
    })
    await new Promise<void>((r) => other.listen(0, '127.0.0.1', r))
    const p3 = (other.address() as AddressInfo).port
    const seen: Seen[] = []
    const bg = (port: number) => call('start_background_command', { command: `node srv.js ${port}`, summary: 'Starting' })
    const h = await harness(
      [
        { toolCalls: [bg(p1), bg(p2)] },
        { toolCalls: [call('run_command', { command: 'Start-Sleep -Seconds 2', summary: 'Waiting' })] },
        { toolCalls: [save({ page: `http://127.0.0.1:${p2}/list?x=1` }), save({ name: 'Other', page: `http://127.0.0.1:${p3}/` })] },
        { content: 'Saved.' }
      ],
      { checkPage: fakePage(seen) }
    )
    try {
      writeFileSync(join(h.root, 'srv.js'), "const port = +process.argv[2]; require('http').createServer((q, r) => r.end('ok')).listen(port, '127.0.0.1', () => console.log('Listening on http://127.0.0.1:' + port + '/'))\n")
      await h.run('Save them')
      expect(seen.map((s) => s.url)).toEqual([`http://127.0.0.1:${p2}/list?x=1`, `http://127.0.0.1:${p1}/`])
      expect(h.session.data.checks!.map((c) => c.page)).toEqual([
        { kind: 'server', path: '/list?x=1' },
        { kind: 'server', path: '/' }
      ])
      expect(h.session.data.checks![0]).not.toHaveProperty('origin')
      expect(hits).toEqual([])
    } finally {
      other.close()
      await h.close()
    }
  }, 60_000)

  it("save_check doesn't use an address of something it did not start", async () => {
    const hits: string[] = []
    const other = createServer((q, r) => {
      hits.push(q.url ?? '')
      r.end('ok')
    })
    await new Promise<void>((r) => other.listen(0, '127.0.0.1', r))
    const port = (other.address() as AddressInfo).port
    const seen: Seen[] = []
    const h = await harness([{ toolCalls: [save({ page: `http://127.0.0.1:${port}/` })] }, { content: 'OK.' }], { checkPage: fakePage(seen) })
    try {
      await h.run('Save it')
      expect(h.requests[1].body.messages!.filter((m) => m.role === 'tool')[0].content).toMatch(/^The check was not saved: it could not run, because there is no known way to start your app/)
      expect(seen).toEqual([])
      expect(hits).toEqual([])
    } finally {
      other.close()
      await h.close()
    }
  }, 30_000)

  it('asks about installing the pieces together with the start, and old buttons act only on what is still broken', async () => {
    const seen: Seen[] = []
    let fixed = false
    const h = await harness([write(), { content: 'Done.' }, write('b.txt'), { content: 'Done.' }], {
      checkPage: fakePage(seen, (url) => (url.endsWith('index.html') && !fixed ? 'nothing' : 'Shopping list\nmilk')),
      answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: 'deny' } : null)
    })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      writeFileSync(join(h.root, 'package.json'), JSON.stringify({ scripts: { start: 'node server.js' } }))
      h.session.data.runCommand = 'npm start'
      seed(h, [{ name: 'File page' }, { name: 'Server page', page: { kind: 'server', path: '/' } }])
      const first = await h.run('One')
      expect(h.prompts.at(-1)).toMatchObject({ action: 'Install the pieces your app needs and start it, to run the saved checks', detail: 'npm install\nnpm start\n\npackage.json scripts this runs:\nstart: node server.js' })
      expect(notices(h).at(-1)!.text).toMatch(/\*\*Server page\*\* could not run: you did not allow starting your app\./)
      fixed = true
      await h.run('Two')
      expect(h.session.data.checks![0].last?.result).toBe('works')
      await expect(h.session.changedOnPurpose(first.id)).rejects.toThrow(/out of date: none of those checks is still broken/)
      expect(() => h.session.startFixCheck(first.id)).toThrow(/out of date: none of those checks is still broken/)
    } finally {
      await h.close()
    }
  }, 60_000)
  it("checks the package.json scripts a start runs: a refused one never runs, even at hands-off", async () => {
    const seen: Seen[] = []
    const h = await harness([write(), { content: 'Done.' }], { settings: { approval: 'handsoff' }, checkPage: fakePage(seen) })
    try {
      mkdirSync(join(h.root, 'node_modules'))
      writeFileSync(join(h.root, 'package.json'), JSON.stringify({ scripts: { start: 'shutdown /s /t 0' } }))
      h.session.data.runCommand = 'npm start'
      seed(h, [{ name: 'Home page', page: { kind: 'server', path: '/' } }])
      await h.run('One')
      expect(h.prompts).toHaveLength(0)
      expect(notices(h).at(-1)!.text).toMatch(/could not run: its start script isn't safe to run \(start: /)
      expect(seen).toEqual([])
      expect(h.session.background.running()).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)

  it('asks at hands-off when a script the start runs has a risk, and shows it', async () => {
    const h = await harness([write(), { content: 'Done.' }], {
      settings: { approval: 'handsoff' },
      checkPage: fakePage([]),
      answer: (p) => (p.kind === 'approval' ? { kind: 'approval', decision: 'deny' } : null)
    })
    try {
      mkdirSync(join(h.root, 'node_modules'))
      writeFileSync(join(h.root, 'server.js'), SERVER)
      writeFileSync(join(h.root, 'package.json'), JSON.stringify({ scripts: { prestart: 'git push', start: 'node server.js' } }))
      h.session.data.runCommand = 'npm start'
      seed(h, [{ name: 'Home page', page: { kind: 'server', path: '/' } }])
      await h.run('One')
      expect(h.prompts).toHaveLength(1)
      expect(h.prompts[0]).toMatchObject({ kind: 'approval', detail: 'npm start\n\npackage.json scripts this runs:\nprestart: git push\nstart: node server.js', risk: expect.any(String) })
      expect(notices(h).at(-1)!.text).toMatch(/could not run: you did not allow starting your app\.$/)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('checks the scripts again right before the start: one changed to a refused command never runs', async () => {
    const seen: Seen[] = []
    let root = ''
    const h = await harness([write(), { content: 'Done.' }], {
      checkPage: fakePage(seen),
      answer: (p) => {
        if (p.kind !== 'approval') return null
        if (p.action.startsWith('Start your app')) writeFileSync(join(root, 'package.json'), JSON.stringify({ scripts: { start: 'shutdown /s /t 0' } }))
        return { kind: 'approval', decision: 'allow' }
      }
    })
    root = h.root
    try {
      mkdirSync(join(h.root, 'node_modules'))
      writeFileSync(join(h.root, 'server.js'), SERVER)
      writeFileSync(join(h.root, 'package.json'), JSON.stringify({ scripts: { start: 'node server.js' } }))
      h.session.data.runCommand = 'npm start'
      seed(h, [{ name: 'Home page', page: { kind: 'server', path: '/' } }])
      await h.run('One')
      expect(notices(h).at(-1)!.text).toMatch(/could not run: its start script isn't safe to run \(start: /)
      expect(seen).toEqual([])
      expect(h.session.background.running()).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)

  it("undoing a later task keeps an earlier run's results and buttons; undone results are plainly out of date", async () => {
    const h = await harness([write(), { content: 'Done.' }, { toolCalls: [call('read_file', { path: 'index.html' })] }, { content: 'Read.' }, { content: 'Fixed.' }], {
      checkPage: fakePage([], () => 'nothing here')
    })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      seed(h, [{ name: 'Adding an item' }])
      const first = await h.run('Change it')
      expect(h.session.data.checks![0].last).toMatchObject({ result: 'broken' })
      await h.run('Look at it')
      await h.session.undo()
      expect(h.session.data.checks![0].last).toMatchObject({ result: 'broken' })
      const ended = h.nextEnd()
      h.session.startFixCheck(first.id)
      expect((await ended).request?.text).toContain('These saved checks worked before')
      // Going back past the first task: its results are out of date, said plainly.
      await h.session.undo(first.id)
      expect(h.session.data.checks![0].last).toBeUndefined()
      expect(() => h.session.startFixCheck(first.id)).toThrow(/^Those saved-check results are out of date/)
      await expect(h.session.changedOnPurpose(first.id)).rejects.toThrow(/^Those saved-check results are out of date/)
    } finally {
      await h.close()
    }
  }, 60_000)
})
