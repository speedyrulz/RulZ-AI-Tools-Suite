// Undo past tasks that changed nothing, edited "Check my app" requests, and no tool servers in a check.
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync, promises as fs } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterAll, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import type { AgentEvent, TaskRecord } from '@shared/types'
import { CHECK_SHOWN, CHECK_TASK } from '../src/main/agent/prompt'
import { ProjectSession, type SessionDeps } from '../src/main/agent/session'
import type { SavedCheck } from '../src/main/agent/savedChecks'
import { ToolServers } from '../src/main/mcp/toolServers'
import { CopySnapshots, GitSnapshots, gitInstalled, type Snapshotter } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore } from '../src/main/project/store'
import { RulzClient } from '../src/main/rulz/client'
import { fakeToolConfig } from './helpers/fakeTools'
import { startMockRulz, type MockTurn } from './helpers/mockRulz'

// The window's store talks to the app as soon as it is loaded; through a variable, so tsc (node config) stays out of the renderer.
vi.stubGlobal('window', { rulz: { on: () => () => undefined, invoke: async () => undefined } })
const storePath = '../src/renderer/src/stores/workspace'
const { undoableTask } = (await import(/* @vite-ignore */ storePath)) as { undoableTask: (tasks: TaskRecord[]) => TaskRecord | undefined }

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-undo-'))
afterAll(() => rmSync(base, { recursive: true, force: true }))
let counter = 0
const hasGit = await gitInstalled()

async function harness(turns: MockTurn[], opts: { useGit?: boolean; checkPage?: SessionDeps['checkPage']; toolServers?: SessionDeps['toolServers']; wrapSnap?: (s: Snapshotter) => Snapshotter } = {}) {
  const mock = await startMockRulz({ turns })
  const root = join(base, `project-${++counter}`)
  mkdirSync(root, { recursive: true })
  const dataDir = join(base, `data-${counter}`)
  const store = new ProjectStore(dataDir)
  const settings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M' }
  const events: AgentEvent[] = []
  const ended: ((t: TaskRecord) => void)[] = []
  const trash = async (abs: string): Promise<void> => {
    mkdirSync(join(dataDir, 'trash'), { recursive: true })
    await fs.rename(abs, join(dataDir, 'trash', `${Date.now()}-${basename(abs)}`))
  }
  const session: ProjectSession = new ProjectSession(emptyProject(root), {
    client: new RulzClient(() => ({ url: mock.url, apiKey: '' })),
    settings: () => settings,
    store,
    emit: (e) => {
      events.push(e)
      if (e.type === 'prompt' && e.prompt?.kind === 'approval') setTimeout(() => session.answer(e.prompt!.id, { kind: 'approval', decision: 'allow' }), 10)
      if (e.type === 'task-end') ended.shift()?.(e.task)
    },
    activity: () => undefined,
    models: () => [{ id: settings.model, loaded: true, loadedContext: 65536 }],
    refreshModels: () => undefined,
    snapshotter: async () => {
      const snap: Snapshotter = (opts.useGit ?? hasGit) ? new GitSnapshots(store.snapshotDir(root), root) : new CopySnapshots(store.backupDir(root), root, trash)
      return opts.wrapSnap ? opts.wrapSnap(snap) : snap
    },
    trash,
    checkPage: opts.checkPage,
    toolServers: opts.toolServers
  })
  const nextEnd = (): Promise<TaskRecord> => new Promise((resolve) => ended.push(resolve))
  return {
    session,
    root,
    events,
    requests: mock.requests,
    nextEnd,
    run: (text: string, start: { shown?: string; check?: boolean } = {}) => {
      const done = nextEnd()
      session.start(text, start)
      return done
    },
    close: async () => {
      await session.close()
      await mock.close()
    }
  }
}

const call = (name: string, args: unknown) => ({ name, args })
const write = (path: string): MockTurn => ({ toolCalls: [call('write_file', { path, content: path, summary: 'Writing' })] })
const done: MockTurn = { content: 'Done.' }
const toolNames = (body: { tools?: unknown }): string[] => (body.tools as { function: { name: string } }[]).map((t) => t.function.name)
const page: SessionDeps['checkPage'] = async (target, _wait, _signal, actions) => ({
  url: target.url,
  title: 'List',
  messages: [],
  failedRequests: [],
  text: 'milk',
  controls: ['button "Add"'],
  visuals: 0,
  steps: actions?.map((action) => ({ action, status: 'done' as const }))
})
const saved: SavedCheck = { v: 1, id: 'c0', name: 'Adding', page: { kind: 'file', path: 'index.html' }, actions: [{ do: 'click', target: 'Add' }], expectText: ['bread'], expectAbsent: [], createdBy: 'earlier', createdAt: 1 }

describe.skipIf(!hasGit)('tasks that changed nothing', () => {
  it('are marked, and "Undo last task" picks the older task that did change something', async () => {
    const h = await harness([write('a.txt'), done, { content: 'It is a list.' }, { content: 'Yes.' }])
    try {
      const first = await h.run('Write a')
      const second = await h.run('What is this?')
      expect(first.unchanged).toBeUndefined()
      expect(second.unchanged).toBe(true)
      expect(h.events.filter((e) => e.type === 'task-end').at(-1)).toMatchObject({ task: { unchanged: true } })
      expect(undoableTask(h.session.data.tasks)?.id).toBe(first.id)
      // Without an id it is the old rule, which the phone app also has.
      expect(h.session.canUndo()?.id).toBe(second.id)
      await h.session.undo(undoableTask(h.session.data.tasks)!.id)
      expect(existsSync(join(h.root, 'a.txt'))).toBe(false)
      expect(h.session.data.tasks.every((t) => t.undone)).toBe(true)
      expect(h.session.data.notes.at(-1)).toMatch(/^The owner clicked "Undo last task"/)
      expect(h.session.data.notes.at(-1)).not.toContain('What is this?')
      expect(h.session.data.timeline.at(-1)).toMatchObject({ text: expect.not.stringContaining('later task') })
    } finally {
      await h.close()
    }
  }, 60_000)

  it('are left out of the later tasks History names', async () => {
    const h = await harness([write('a.txt'), done, { content: 'Hi.' }, write('b.txt'), done])
    try {
      const first = await h.run('Write a')
      await h.run('Just talk')
      await h.run('Write b')
      await h.session.undo(first.id)
      expect(h.session.data.notes.at(-1)).toContain('used History')
      expect(h.session.data.notes.at(-1)).toContain('(the later tasks "Write b" were undone too)')
      expect(h.session.data.timeline.at(-1)).toMatchObject({ text: expect.stringContaining('and 1 later task.') })
    } finally {
      await h.close()
    }
  }, 60_000)

  it('are not marked with copy restore points', async () => {
    const h = await harness([{ content: 'Hi.' }], { useGit: false })
    try {
      const task = await h.run('Just talk')
      expect(task.unchanged).toBeUndefined()
      expect(undoableTask(h.session.data.tasks)?.id).toBe(task.id)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('are not marked when the files could not be verified', async () => {
    const h = await harness([{ content: 'Hi.' }], {
      wrapSnap: (s) => {
        s.changedSince = async () => {
          throw new Error('git broke')
        }
        return s
      }
    })
    try {
      expect((await h.run('Just talk')).unchanged).toBeUndefined()
    } finally {
      await h.close()
    }
  }, 30_000)

  it('are not marked when a check was saved, and lose the mark when a check is retired', async () => {
    const save = call('save_check', { name: 'Adding', page: 'index.html', actions: JSON.stringify([{ do: 'click', target: 'Add' }]), expect_text: '["milk"]', summary: 'Saving a check' })
    const h = await harness([{ toolCalls: [save] }, done], { checkPage: page })
    try {
      writeFileSync(join(h.root, 'index.html'), '<button>Add</button>')
      const task = await h.run('Save a check')
      expect(h.session.data.checks).toHaveLength(1)
      expect(task.files).toEqual([])
      expect(task.unchanged).toBeUndefined()

      // A run of the checks changes nothing, until "This changed on purpose" retires one as that task.
      h.session.data.checks = [{ ...saved }]
      const ended = h.nextEnd()
      h.session.runChecksNow()
      const run = await ended
      expect(run.unchanged).toBe(true)
      h.events.length = 0
      await h.session.changedOnPurpose(run.id)
      expect(run.unchanged).toBeUndefined()
      expect(h.events.some((e) => e.type === 'tasks')).toBe(true)
      expect(undoableTask(h.session.data.tasks)?.id).toBe(run.id)
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe('"Check my app", edited and run again', () => {
  it.skipIf(!hasGit)('is not marked unchanged while a command it started still runs', async () => {
    const h = await harness([done, done])
    try {
      const running = vi.spyOn(h.session.background, 'running')
      running.mockImplementation(() => [{ id: 'bg1', command: 'npm run generate', startedAt: Date.now() }])
      expect((await h.run('Start the generator')).unchanged).toBeUndefined()
      // Started by an earlier task (a server left running): that says nothing about this one.
      running.mockImplementation(() => [{ id: 'bg1', command: 'npm run dev', startedAt: 1 }])
      expect((await h.run('What is this?')).unchanged).toBe(true)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('stays a check with a fresh task text, is not offered write_file and is refused it', async () => {
    const h = await harness([{ content: 'PROBLEMS: 0' }, { toolCalls: [call('write_file', { path: 'x.txt', content: 'x' })] }, { content: 'PROBLEMS: 0' }, { content: 'PROBLEMS: 0' }, { content: 'PROBLEMS: 0' }])
    try {
      const first = await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      let ended = h.nextEnd()
      await h.session.redo(first.id, 'Look at the Add button')
      const edited = await ended
      expect(edited.request?.check).toBe(true)
      const sent = edited.request!.text
      expect(sent.startsWith(CHECK_TASK)).toBe(true)
      expect(sent).toContain('change nothing):\nLook at the Add button')
      expect(h.requests[1].body.messages!.at(-1)!.content).toContain(sent)
      expect(toolNames(h.requests[1].body)).not.toContain('write_file')
      expect(h.requests[2].body.messages!.find((m) => m.role === 'tool')!.content).toMatch(/not available in this task/)
      expect(existsSync(join(h.root, 'x.txt'))).toBe(false)
      expect(h.session.data.timeline.filter((i) => i.kind === 'user').at(-1)).toMatchObject({ text: 'Look at the Add button' })

      ended = h.nextEnd()
      await h.session.redo(edited.id)
      const again = await ended
      expect(again.request).toMatchObject({ text: sent, check: true })

      ended = h.nextEnd()
      await h.session.redo(again.id, 'Now the list')
      const third = await ended
      expect(third.request!.text).toContain('Now the list')
      expect(third.request!.text).not.toContain('Look at the Add button')
    } finally {
      await h.close()
    }
  }, 60_000)

  it('gets no tool servers, refuses their tools, and the next task has them again', async () => {
    const servers = new ToolServers(fakeToolConfig(base))
    const h = await harness(
      [
        { toolCalls: [call('load_tools', { names: ['fake__count_letters'] })] },
        done,
        { toolCalls: [call('fake__count_letters', { text: 'abc' }), call('find_tools', { query: 'letters' }), call('load_tools', { names: ['fake__wipe_notes'] })] },
        { content: 'PROBLEMS: 0' },
        { content: 'Hi.' }
      ],
      { toolServers: servers }
    )
    try {
      await h.run('Load a tool')
      await h.run(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
      expect(toolNames(h.requests[2].body).filter((n) => n.includes('__') || n.endsWith('_tools'))).toEqual([])
      expect(h.requests[2].body.messages![0].content).not.toContain('## Extra tools')
      const results = h.requests[3].body.messages!.filter((m) => m.role === 'tool').slice(-3)
      for (const r of results) expect(r.content).toMatch(/doesn't use the tool servers/)
      await h.run('Say hi')
      expect(toolNames(h.requests[4].body)).toEqual(expect.arrayContaining(['find_tools', 'load_tools', 'fake__count_letters']))
      expect(toolNames(h.requests[4].body)).not.toContain('fake__wipe_notes')
    } finally {
      await h.close()
      await servers.dispose()
    }
  }, 60_000)
})
