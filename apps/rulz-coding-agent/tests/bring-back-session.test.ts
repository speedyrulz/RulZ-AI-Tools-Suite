// "Bring it back" in the project session: what must be refused, and that files, marks, saved checks, reports and the
// model's notes come back together. A real session with real git; what git alone does is in bring-back.test.ts.
import { existsSync, mkdirSync, mkdtempSync, promises as fs, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { undosLostWith } from '@shared/history'
import type { AgentEvent, TaskRecord, TimelineItem } from '@shared/types'
import { CODING_HANDS_OFF_CHANNELS } from '../src/main/agent/codingRuns'
import type { SavedCheck } from '../src/main/agent/savedChecks'
import { REVIEW_SYSTEM } from '../src/main/agent/secondLook'
import { ProjectSession, type SessionDeps } from '../src/main/agent/session'
import { MAX_UNDOS } from '../src/main/agent/undos'
import { HalfWay } from '../src/main/project/bringBack'
import { CopySnapshots, GitSnapshots, gitInstalled, type Snapshotter } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore, type ProjectData } from '../src/main/project/store'
import { isComputerOnly } from '../src/main/remote/server'
import { RulzClient } from '../src/main/rulz/client'
import { startMockRulz, type MockRequest, type MockTurn } from './helpers/mockRulz'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-bring-'))
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }), 120_000)
const hasGit = await gitInstalled()
const MODEL = 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M'
let counter = 0

const write = (path: string, content = path): MockTurn => ({ toolCalls: [{ name: 'write_file', args: { path, content, summary: 'Writing' } }] })
const done: MockTurn = { content: 'Done.' }
const isReview = (req: MockRequest): boolean => req.body.messages?.[0]?.content === REVIEW_SYSTEM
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
const check = (id: string, over: Partial<SavedCheck> = {}): SavedCheck => ({
  v: 1,
  id,
  name: id,
  page: { kind: 'file', path: 'index.html' },
  actions: [{ do: 'click', target: 'Add' }],
  expectText: ['milk'],
  expectAbsent: [],
  createdBy: 'earlier',
  createdAt: 1,
  ...over
})

interface Options {
  useGit?: boolean
  checkPage?: SessionDeps['checkPage']
  wrapSnap?: (s: Snapshotter) => Snapshotter
}

async function harness(turns: MockTurn[] | ((req: MockRequest, i: number) => MockTurn), opts: Options = {}) {
  const mock = await startMockRulz({ turns })
  const root = join(base, `project-${++counter}`)
  const dataDir = join(base, `data-${counter}`)
  mkdirSync(root, { recursive: true })
  const store = new ProjectStore(dataDir)
  const settings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: MODEL }
  const events: AgentEvent[] = []
  const ended: ((t: TaskRecord) => void)[] = []
  const env = { git: opts.useGit ?? true }
  const trash = async (abs: string): Promise<void> => {
    mkdirSync(join(dataDir, 'trash'), { recursive: true })
    await fs.rename(abs, join(dataDir, 'trash', `${Date.now()}-${basename(abs)}`))
  }
  const open = (data: ProjectData): ProjectSession => {
    const session: ProjectSession = new ProjectSession(data, {
      client: new RulzClient(() => ({ url: mock.url, apiKey: '' })),
      settings: () => settings,
      store,
      emit: (e) => {
        events.push(e)
        if (e.type === 'prompt' && e.prompt?.kind === 'approval') setTimeout(() => session.answer(e.prompt!.id, { kind: 'approval', decision: 'allow' }), 5)
        if (e.type === 'task-end') ended.shift()?.(e.task)
      },
      activity: () => undefined,
      models: () => [{ id: MODEL, loaded: true, loadedContext: 65536 }],
      refreshModels: () => undefined,
      snapshotter: async (kind) => {
        const snap: Snapshotter = kind === 'git' || (kind === 'auto' && env.git) ? new GitSnapshots(store.snapshotDir(root), root) : new CopySnapshots(store.backupDir(root), root, trash)
        return opts.wrapSnap ? opts.wrapSnap(snap) : snap
      },
      trash,
      checkPage: opts.checkPage
    })
    return session
  }
  const h = {
    session: open(emptyProject(root)),
    root,
    events,
    env,
    store,
    requests: mock.requests,
    at: (rel: string) => join(root, rel),
    read: (rel: string) => (existsSync(join(root, rel)) ? readFileSync(join(root, rel), 'utf8') : null),
    nextEnd: () => new Promise<TaskRecord>((resolve) => ended.push(resolve)),
    run: (text: string, start: Parameters<ProjectSession['start']>[1] = {}): Promise<TaskRecord> => {
      const end = h.nextEnd()
      h.session.start(text, start)
      return end
    },
    /** The app is closed and opened again; `edit` changes the saved file in between. */
    restart: async (edit?: (data: Record<string, unknown>) => void) => {
      await h.session.close()
      const data = await store.load(root)
      edit?.(data as unknown as Record<string, unknown>)
      await store.save(data)
      h.session = open(await store.load(root))
      await h.session.checkUndos()
    },
    close: async () => {
      await h.session.close()
      await mock.close()
    }
  }
  return h
}
type Harness = Awaited<ReturnType<typeof harness>>
type Notice = Extract<TimelineItem, { kind: 'notice' }>

const state = (h: Harness) => h.session.state('p', 0)
const notices = (h: Harness): Notice[] => h.session.data.timeline.filter((i): i is Notice => i.kind === 'notice')
/** The notice that has the button now. */
const button = (h: Harness): string | undefined => state(h).undos?.filter((u) => !u.noGit && !u.lost).at(-1)?.notice
const back = (h: Harness, prepare?: () => Promise<void>): Promise<void> => h.session.bringBack(button(h), prepare)
const request = (h: Harness, taskId: string): string => h.session.data.timeline.find((i) => i.kind === 'user' && i.taskId === taskId)!.id
const undone = (h: Harness): boolean[] => h.session.data.tasks.map((t) => !!t.undone)
const lastSent = (h: Harness): string => String(h.requests.at(-1)!.body.messages!.filter((m) => m.role === 'user').at(-1)!.content)
async function using(h: Harness, fn: () => Promise<void>): Promise<void> {
  try {
    await fn()
  } finally {
    await h.close()
  }
}

describe.skipIf(!hasGit)('"Bring it back" is refused', { timeout: 60_000 }, () => {
  /** One task made a.txt and is undone. `turns` are for what comes after. */
  const undoneOnce = async (turns: MockTurn[] = [], opts?: Options): Promise<Harness> => {
    const h = await harness([write('a.txt'), done, ...turns], opts)
    const task = await h.run('Write a')
    await h.session.undo(task.id)
    expect(h.read('a.txt')).toBeNull()
    expect(notices(h).at(-1)!.id).toBe(button(h))
    return h
  }
  /** Refused with this sentence, and nothing of files, marks, checks or conversation changed. */
  const refused = async (h: Harness, notice: string | undefined, why: RegExp): Promise<void> => {
    const before = JSON.stringify([h.session.data.tasks, h.session.data.timeline, h.session.data.notes, h.session.data.checks, h.read('a.txt')])
    let stopped = false
    await expect(h.session.bringBack(notice, async () => void (stopped = true))).rejects.toThrow(why)
    expect(JSON.stringify([h.session.data.tasks, h.session.data.timeline, h.session.data.notes, h.session.data.checks, h.read('a.txt')])).toBe(before)
    // The owner's app is only stopped when it really goes on.
    expect(stopped).toBe(false)
  }

  it('when files changed since: named, and the owner\'s edit stays', async () => {
    const h = await undoneOnce()
    await using(h, async () => {
      writeFileSync(h.at('mine.txt'), 'by hand')
      await refused(h, button(h), /changed after the undo: mine\.txt/)
      expect(h.read('mine.txt')).toBe('by hand')
      // The owner takes the edit away: then it works.
      rmSync(h.at('mine.txt'))
      await back(h)
      expect(h.read('a.txt')).toBe('a.txt')
    })
  })

  it('when something is in the way', async () => {
    const h = await harness([write('logs/a.txt'), done])
    await using(h, async () => {
      const task = await h.run('Write a')
      await h.session.undo(task.id)
      mkdirSync(h.at('logs/a.txt/node_modules'), { recursive: true })
      writeFileSync(h.at('logs/a.txt/node_modules/x.js'), 'mine')
      await refused(h, button(h), /Something else is now where files have to come back/)
      expect(h.read('logs/a.txt/node_modules/x.js')).toBe('mine')
    })
  })

  it('once a task that can change files has started, also one that was stopped or failed; the button is gone at once', async () => {
    for (const end of ['done', 'stopped', 'error'] as const) {
      const h = await undoneOnce([end === 'error' ? { status: 400, error: 'No.' } : { content: 'Hi.', delay: end === 'stopped' ? 3000 : 0 }])
      await using(h, async () => {
        const notice = button(h)
        const ended = h.nextEnd()
        h.session.start('Say hi')
        expect(button(h)).toBeUndefined()
        expect(h.events.findLast((e) => e.type === 'undos')).toMatchObject({ undos: [] })
        await expect(h.session.bringBack(notice)).rejects.toThrow('has started since')
        if (end === 'stopped') h.session.stop()
        expect((await ended).outcome).toBe(end)
        await refused(h, notice, /has started since/)
      })
    }
  })

  it('but not after "Just ask" and "Plan first", which it waits for', async () => {
    const h = await undoneOnce([{ content: 'It is empty.', delay: 500 }, { content: 'A plan.' }])
    await using(h, async () => {
      const ended = h.nextEnd()
      h.session.start('What is here?', { readOnly: 'ask' })
      await expect(back(h)).rejects.toThrow('Wait for the current task to finish')
      await ended
      expect(lastSent(h)).toContain('Undo last task')
      await h.run('Plan it', { readOnly: 'plan' })
      await back(h)
      expect(h.read('a.txt')).toBe('a.txt')
      expect(undone(h)).toEqual([false, false, false])
      expect(h.session.data.notes).toHaveLength(1)
    })
  })

  it('while another operation runs, and a double click brings back only one undo', async () => {
    const h = await harness([write('a.txt'), done, write('b.txt'), done])
    await using(h, async () => {
      const a = await h.run('Write a')
      const b = await h.run('Write b')
      await h.session.undo(b.id)
      await h.session.undo(a.id)
      const notice = button(h)
      const first = h.session.bringBack(notice)
      expect(h.session.busyWith).toBeTruthy()
      await expect(h.session.bringBack(notice)).rejects.toThrow('to finish first')
      expect(() => h.session.start('Something else')).toThrow('to finish first')
      await first
      await expect(h.session.bringBack(notice)).rejects.toThrow("can't be brought back any more")
      expect([h.read('a.txt'), h.read('b.txt')]).toEqual(['a.txt', null])
      expect(undone(h)).toEqual([false, true])
    })
  })

  it('while a second look runs', async () => {
    const h = await harness((req, i) => (isReview(req) ? { content: 'Fine.\nFINDINGS: 0', delay: 500 } : ([write('a.txt'), done][i] ?? done)))
    await using(h, async () => {
      const task = await h.run('Write a')
      await h.session.undo(task.id)
      const notice = button(h)
      await back(h)
      const look = h.session.secondLook(task.id)
      await expect(h.session.bringBack(notice)).rejects.toThrow('to finish first')
      await look
      expect(h.read('a.txt')).toBe('a.txt')
    })
  })

  it('for an older undo while a newer one is there', async () => {
    const h = await harness([write('a.txt'), done, write('b.txt'), done])
    await using(h, async () => {
      const a = await h.run('Write a')
      const b = await h.run('Write b')
      await h.session.undo(b.id)
      const older = button(h)
      await h.session.undo(a.id)
      await refused(h, older, /undone after this/)
    })
  })

  it('without git: no button after an undo with copied files, and none when git is gone later', async () => {
    const copied = await harness([write('a.txt'), done], { useGit: false })
    await using(copied, async () => {
      await copied.session.undo((await copied.run('Write a')).id)
      expect(copied.read('a.txt')).toBeNull()
      expect(state(copied).undos).toEqual([])
    })
    const h = await undoneOnce()
    await using(h, async () => {
      const notice = button(h)
      h.env.git = false
      await refused(h, notice, /without Git/)
      await h.restart()
      expect(button(h)).toBeUndefined()
      // Git is back: so is the button.
      h.env.git = true
      await h.restart()
      expect(button(h)).toBe(notice)
      await back(h)
      expect(h.read('a.txt')).toBe('a.txt')
    })
  })

  it('when its restore point is gone: said once, then there is no button', async () => {
    const h = await undoneOnce()
    await using(h, async () => {
      rmSync(join(h.store.snapshotDir(h.root), 'refs/rulz'), { recursive: true, force: true })
      await refused(h, button(h), /no longer saved/)
      expect(button(h)).toBeUndefined()
      await h.restart()
      expect(button(h)).toBeUndefined()
    })
  })

  it('when what it saved can not be read just now: the button stays, and it works later', async () => {
    let fail = false
    const h = await undoneOnce([], {
      wrapSnap: (s) => {
        const inside = s as unknown as { git: (args: string[], opts?: object) => Promise<unknown> }
        const run = inside.git.bind(s)
        inside.git = (args, opts) => (fail && args[0] === 'diff-tree' ? Promise.reject(new Error('git diff-tree failed: made up')) : run(args, opts))
        return s
      }
    })
    await using(h, async () => {
      const notice = button(h)
      fail = true
      await refused(h, notice, /could not be looked at now/)
      expect(button(h)).toBe(notice)
      fail = false
      await back(h)
      expect(h.read('a.txt')).toBe('a.txt')
    })
  })

  it('when the state after the undo could not be saved: no button on it, nor on an older undo', async () => {
    let fail = false
    const h = await harness([write('a.txt'), done, write('b.txt'), done], {
      wrapSnap: (s) => {
        const restore = s.restore.bind(s)
        s.restore = async (...args) => {
          const point = await restore(...args)
          return fail ? null : point
        }
        return s
      }
    })
    await using(h, async () => {
      const a = await h.run('Write a')
      const b = await h.run('Write b')
      await h.session.undo(b.id)
      expect(button(h)).toBeTruthy()
      fail = true
      await h.session.undo(a.id)
      expect(state(h).undos).toEqual([])
    })
  })

  it('when putting the files back fails: the marks stay, the reason is read, and it can be tried again', async () => {
    let fail = true
    const h = await undoneOnce([], {
      wrapSnap: (s) => {
        const bring = s.bringBack!.bind(s)
        s.bringBack = async (point) => {
          if (fail) throw new Error('Nothing was brought back: the disk is full.')
          return bring(point)
        }
        return s
      }
    })
    await using(h, async () => {
      const before = JSON.stringify([h.session.data.tasks, h.session.data.timeline, h.session.data.notes])
      await expect(back(h)).rejects.toThrow('the disk is full')
      expect(JSON.stringify([h.session.data.tasks, h.session.data.timeline, h.session.data.notes])).toBe(before)
      fail = false
      await back(h)
      expect(h.read('a.txt')).toBe('a.txt')
    })
  })

  it('after "Run again": neither that undo nor an older one gets a button', async () => {
    const h = await harness([write('a.txt'), done, write('b.txt'), done, write('b.txt', 'again'), done, write('b.txt', 'third'), done])
    await using(h, async () => {
      const a = await h.run('Write a')
      const b = await h.run('Write b')
      await h.session.undo(b.id)
      await back(h)
      let ended = h.nextEnd()
      await h.session.redo(b.id)
      expect(state(h).undos).toEqual([])
      const again = await ended
      expect(state(h).undos).toEqual([])
      expect(h.read('b.txt')).toBe('again')
      // The model forgot the first try, so it must not hear that its work is there.
      expect(lastSent(h)).toBe('Write b')

      // The request was undone already, and so was an older one: both ways back end with the new run.
      await h.session.undo(again.id)
      await h.session.undo(a.id)
      const [older, newer] = state(h).undos!.map((u) => u.notice)
      ended = h.nextEnd()
      await h.session.redo(again.id)
      await ended
      expect(state(h).undos).toEqual([])
      await refused(h, older, /can't be brought back any more/)
      await refused(h, newer, /has started since/)
    })
  })

  it('"Run again" still tells the model of an undo that took more than this task, brought back before', async () => {
    const h = await harness([write('a.txt'), done, write('b.txt'), done, write('b.txt', 'again'), done])
    await using(h, async () => {
      const a = await h.run('Write a')
      const b = await h.run('Write b')
      await h.session.undo(a.id)
      await back(h)
      const ended = h.nextEnd()
      await h.session.redo(b.id)
      await ended
      // Both, in the order they happened.
      expect(lastSent(h)).toMatch(/undid the task "Write a" \(and the later tasks "Write b"\)[\s\S]*Undo last task[\s\S]*before the task "Write b"/)
    })
  })

  it('"Run again" of a question changes no files and keeps the button', async () => {
    const h = await undoneOnce([{ content: 'Empty.' }, { content: 'Still empty.' }])
    await using(h, async () => {
      const asked = await h.run('What is here?', { readOnly: 'ask' })
      const ended = h.nextEnd()
      await h.session.redo(asked.id)
      await ended
      await back(h)
      expect(h.read('a.txt')).toBe('a.txt')
    })
  })

  it('half way: that stays in the conversation, as a message that fades is no record of which files it was', async () => {
    const h = await undoneOnce([], {
      wrapSnap: (s) => {
        s.bringBack = async () => {
          throw new HalfWay('Bringing it back stopped half way: the disk is full. These files are not as they were before you tried: a.txt.')
        }
        return s
      }
    })
    await using(h, async () => {
      const before = JSON.stringify([h.session.data.tasks, h.session.data.notes, h.session.data.undos])
      await expect(back(h)).rejects.toThrow('half way')
      expect(JSON.stringify([h.session.data.tasks, h.session.data.notes, h.session.data.undos])).toBe(before)
      const said = { tone: 'error', text: expect.stringContaining('not as they were before you tried: a.txt') }
      expect(notices(h).at(-1)).toMatchObject(said)
      expect((await h.store.load(h.root)).timeline.at(-1)).toMatchObject(said)
    })
  })

  // Queue and batch are kept out by assertIdle, which lives in index.ts and can't run here: only that it is asked is seen.
  it('from a phone and in coding practice; its handler asks whether a queue or a batch runs', () => {
    expect(isComputerOnly('task:bringBack')).toBe(true)
    expect(CODING_HANDS_OFF_CHANNELS).toContain('task:bringBack')
    const main = readFileSync(new URL('../src/main/index.ts', import.meta.url), 'utf8').replace(/\r\n/g, '\n')
    const body = main.slice(main.indexOf("handle('task:bringBack'")).split('\n  })')[0]
    expect(body).toContain('assertIdle()')
    expect(body).toContain('requireSession(path)')
  })
})

describe.skipIf(!hasGit)('"Bring it back" after Undo', { timeout: 60_000 }, () => {
  it('returns files, marks and the truth for the model, again and again', async () => {
    const h = await harness([write('a.txt'), done, write('b.txt'), done, write('c.txt'), done])
    await using(h, async () => {
      const a = await h.run('Write a')
      const b = await h.run('Write b')
      for (let round = 0; round < 3; round++) {
        await h.session.undo(a.id)
        expect([h.read('a.txt'), h.read('b.txt')]).toEqual([null, null])
        expect(undone(h)).toEqual([true, true])
        let stopped = 0
        await back(h, async () => void stopped++)
        expect(stopped).toBe(1)
        expect([h.read('a.txt'), h.read('b.txt')]).toEqual(['a.txt', 'b.txt'])
        expect(undone(h)).toEqual([false, false])
        expect(button(h)).toBeUndefined()
        expect(notices(h).at(-1)).toMatchObject({ tone: 'ok', text: expect.stringMatching(/^Brought back: "Write a" and 1 later task\./) })
      }
      // The model never heard of these undos: one note says what is so now, not six.
      expect(h.session.data.notes).toHaveLength(1)
      // Undo of the newer one alone, by its own restore point.
      await h.session.undo(b.id)
      expect([h.read('a.txt'), h.read('b.txt')]).toEqual(['a.txt', null])
      await back(h)
      await h.run('Write c')
      expect(lastSent(h)).toMatch(/undid the task "Write a" \(and the later tasks "Write b"\)[^\]]*was in the project again/)
      expect(lastSent(h)).toContain('undid the task "Write b"')
      expect(lastSent(h)).not.toContain('is gone')
      expect(h.read('c.txt')).toBe('c.txt')
      expect(h.session.data.tasks[2].files.map((f) => f.path)).toEqual(['c.txt'])
      // And the way back over all of it still works.
      await h.session.undo(a.id)
      expect([h.read('a.txt'), h.read('b.txt'), h.read('c.txt')]).toEqual([null, null, null])
    })
  })

  it('tells the window of the tasks before the button, so "Undo last task" is never about another task meanwhile', async () => {
    const h = await harness([write('a.txt'), done, write('b.txt'), done])
    await using(h, async () => {
      await h.run('Write a')
      const b = await h.run('Write b')
      const told = async (what: Promise<void>): Promise<string[]> => {
        h.events.length = 0
        await what
        return h.events.map((e) => e.type).filter((t) => t === 'tasks' || t === 'undos').slice(0, 2)
      }
      expect(await told(h.session.undo(b.id).then(() => undefined))).toEqual(['tasks', 'undos'])
      expect(await told(back(h))).toEqual(['tasks', 'undos'])
    })
  })

  it('goes back through several undos, newest first, also after a restart', async () => {
    const h = await harness([write('a.txt'), done, write('b.txt'), done])
    await using(h, async () => {
      const a = await h.run('Write a')
      const b = await h.run('Write b')
      await h.session.undo(b.id)
      const older = button(h)
      await h.session.undo(a.id)
      await h.restart()
      expect(button(h)).not.toBe(older)
      await back(h)
      expect(undone(h)).toEqual([false, true])
      expect(button(h)).toBe(older)
      // Saved at once: a crash now loses nothing of it.
      const saved = await h.store.load(h.root)
      expect(saved.tasks.map((t) => !!t.undone)).toEqual([false, true])
      expect(saved.undos!.map((u) => u.notice)).toEqual([older])
      await back(h)
      expect([h.read('a.txt'), h.read('b.txt')]).toEqual(['a.txt', 'b.txt'])
      expect(undone(h)).toEqual([false, false])
      expect(state(h).undos).toEqual([])
    })
  })

  it('marks only the tasks of that undo: one undone before it stays undone', async () => {
    const h = await harness([write('a.txt'), done, write('b.txt'), done, { content: 'Hm.' }])
    await using(h, async () => {
      const a = await h.run('Write a')
      const b = await h.run('Write b')
      await h.session.undo(b.id)
      await h.run('Which files are there?', { readOnly: 'ask' })
      await h.session.undo(a.id)
      expect(undone(h)).toEqual([true, true, true])
      await back(h)
      expect(undone(h)).toEqual([false, true, false])
    })
  })

  it('stops background commands, but only once nothing stands in the way', async () => {
    const h = await harness([write('a.txt'), done])
    await using(h, async () => {
      await h.session.undo((await h.run('Write a')).id)
      const calls: string[] = []
      h.session.background.stopAll = async () => void calls.push('commands')
      writeFileSync(h.at('mine.txt'), 'x')
      await expect(back(h, async () => void calls.push('app'))).rejects.toThrow('mine.txt')
      expect(calls).toEqual([])
      rmSync(h.at('mine.txt'))
      await back(h, async () => void calls.push('app'))
      expect(calls).toEqual(['app', 'commands'])
    })
  })

  it('returns the saved checks, their results and who retired them; one the owner deleted since stays deleted', async () => {
    const save = (name: string, replaces?: string): MockTurn => ({
      toolCalls: [{ name: 'save_check', args: { name, page: 'index.html', actions: JSON.stringify([{ do: 'click', target: 'Add' }]), expect_text: '["milk"]', summary: 'Saving', ...(replaces ? { replaces } : {}) } }]
    })
    const h = await harness([write('index.html', '<button>Add</button>'), save('New one', 'old'), done], { checkPage: page })
    await using(h, async () => {
      h.session.data.checks = [check('old'), check('other'), check('deleted')]
      const task = await h.run('Change the list')
      const checks = JSON.stringify(h.session.data.checks)
      const runs = JSON.stringify(h.session.data.checkRuns)
      expect(h.session.data.checks).toHaveLength(4)
      expect(h.session.data.checkRuns).toHaveLength(1)

      await h.session.undo(task.id)
      expect(h.session.listChecks().map((c) => c.id)).toEqual(['old', 'other', 'deleted'])
      expect(h.session.data.checkRuns).toEqual([])
      await back(h)
      expect(JSON.stringify(h.session.data.checks)).toBe(checks)
      expect(JSON.stringify(h.session.data.checkRuns)).toBe(runs)

      await h.session.undo(task.id)
      await h.session.deleteCheck('deleted')
      await h.session.deleteCheck('old')
      await h.restart()
      await back(h)
      expect(h.session.listChecks().map((c) => c.name)).toEqual(['other', 'New one'])
      // Deleted by the owner, not retired by the task: undoing that again must not revive them.
      await h.session.undo(task.id)
      expect(h.session.listChecks().map((c) => c.id)).toEqual(['other'])
    })
  })

  it('returns the second look, in its place in the conversation', async () => {
    const h = await harness((req, i) => (isReview(req) ? { content: 'Done.\n- Bug: x.\nFINDINGS: 1' } : [write('a.txt'), done][i] ?? { content: 'Hm.' }))
    await using(h, async () => {
      const task = await h.run('Write a')
      await h.session.secondLook(task.id)
      await h.run('What is this?', { readOnly: 'ask' })
      const report = JSON.stringify(task.review)
      const before = h.session.data.timeline.map((i) => i.id)
      await h.session.undo(task.id)
      expect(h.session.data.tasks[0].review).toBeUndefined()
      expect(notices(h).some((n) => n.review)).toBe(false)
      await h.restart()
      await back(h)
      expect(JSON.stringify(h.session.data.tasks[0].review)).toBe(report)
      expect(h.session.data.timeline.map((i) => i.id).slice(0, before.length)).toEqual(before)
      expect(notices(h).filter((n) => n.review)).toHaveLength(1)
    })
  })

  it('deleting an undone request forgets its undo and the older ones, not the newer', async () => {
    const h = await harness([write('a.txt'), done, write('b.txt'), done, write('c.txt'), done, { content: 'Hm.' }])
    await using(h, async () => {
      const tasks = [await h.run('Write a'), await h.run('Write b'), await h.run('Write c')]
      for (const t of [...tasks].reverse()) await h.session.undo(t.id)
      const asked = await h.run('What now?', { readOnly: 'ask' })
      const lost = (id: string): number => undosLostWith(state(h).undos, id)
      // What the delete dialog says before.
      expect(tasks.map((t) => lost(t.id))).toEqual([3, 2, 1])
      expect(lost(asked.id)).toBe(0)
      await h.session.deleteItem(request(h, asked.id))
      expect(state(h).undos).toHaveLength(3)

      const points = h.session.data.undos!.map((u) => u.point.id)
      await h.session.deleteItem(request(h, tasks[1].id))
      expect(h.session.data.undos!.map((u) => u.point.id)).toEqual([points[2]])
      const refs = readdirRefs(h)
      expect(refs).toEqual([points[2]])
      expect(lost(tasks[1].id)).toBe(0)
      await back(h)
      expect([h.read('a.txt'), h.read('b.txt'), h.read('c.txt')]).toEqual(['a.txt', null, null])
      expect(state(h).undos).toEqual([])
    })
  })

  it('an undone request is not deleted from a phone, which can not say what is lost with it', async () => {
    const h = await harness([write('a.txt'), done, { content: 'Hm.' }])
    await using(h, async () => {
      const task = await h.run('Write a')
      await h.session.undo(task.id)
      const asked = await h.run('What now?', { readOnly: 'ask' })
      const before = JSON.stringify(h.session.data)
      await expect(h.session.deleteItem(request(h, task.id), true)).rejects.toThrow(/can still be brought back.*Delete it on your computer/)
      expect(JSON.stringify(h.session.data)).toBe(before)
      expect(readdirRefs(h)).toHaveLength(1)
      // What loses nothing still works from there.
      await h.session.deleteItem(request(h, asked.id), true)
      expect(button(h)).toBeTruthy()
      await back(h)
      expect(h.read('a.txt')).toBe('a.txt')
      // The handler says who asks.
      const main = readFileSync(new URL('../src/main/index.ts', import.meta.url), 'utf8').replace(/\r\n/g, '\n')
      expect(main.slice(main.indexOf("handle('task:deleteItem'")).split('\n  })')[0]).toContain('s.deleteItem(itemId, currentCaller() !== WINDOW_CALLER)')
    })
  })

  it('while git is not found there is no button, but deleting the request still says what is lost', async () => {
    const h = await harness([write('a.txt'), done])
    await using(h, async () => {
      const task = await h.run('Write a')
      await h.session.undo(task.id)
      h.env.git = false
      await h.restart()
      expect(button(h)).toBeUndefined()
      expect(undosLostWith(state(h).undos, task.id)).toBe(1)
      await expect(h.session.deleteItem(request(h, task.id), true)).rejects.toThrow('Delete it on your computer')
      await h.session.deleteItem(request(h, task.id))
      expect(h.session.data.undos).toEqual([])
    })
  })

  it('while what it saved is not there, there is no button, but deleting the request still says what is lost', async () => {
    const h = await harness([write('a.txt'), done, write('b.txt'), done])
    await using(h, async () => {
      const a = await h.run('Write a')
      const b = await h.run('Write b')
      await h.session.undo(b.id)
      await h.session.undo(a.id)
      const ref = join(h.store.snapshotDir(h.root), 'refs/rulz/after-undo', h.session.data.undos!.at(-1)!.point.id)
      const saved = readFileSync(ref)
      rmSync(ref)
      const pressed = button(h)
      await expect(h.session.bringBack(pressed)).rejects.toThrow('no longer saved')
      for (const restart of [false, true]) {
        if (restart) await h.restart()
        expect(button(h)).toBeUndefined()
        expect(state(h).undos).toMatchObject([{ lost: true }, { lost: true }])
        expect([a, b].map((t) => undosLostWith(state(h).undos, t.id))).toEqual([2, 1])
        const why = await h.session.deleteItem(request(h, a.id), true).then(() => '', (e: Error) => e.message)
        expect(why).toMatch(/can't bring its work back right now.*Delete it on your computer/)
        expect(why).not.toContain('can still be brought back')
      }
      // It turns up again: so does the button.
      writeFileSync(ref, saved)
      await h.restart()
      expect(button(h)).toBe(pressed)
      await back(h)
      expect(h.read('a.txt')).toBe('a.txt')
    })
  })

  it('ended after the files were back, but before that was saved: a press finishes it', async () => {
    const h = await harness([write('a.txt'), done, write('a.txt', 'two'), done])
    await using(h, async () => {
      const a = await h.run('Write a')
      await h.run('Write more')
      await h.session.undo(a.id)
      await new GitSnapshots(h.store.snapshotDir(h.root), h.root).bringBack(h.session.data.undos![0].point)
      await h.restart()
      expect([h.read('a.txt'), undone(h)]).toEqual(['two', [true, true]])
      await back(h)
      expect([h.read('a.txt'), undone(h)]).toEqual(['two', [false, false]])
      expect(h.session.data.notes).toHaveLength(1)
      expect(h.session.data.notes[0]).toContain('was in the project again')
      expect(button(h)).toBeUndefined()
      await h.session.undo(a.id)
      expect(h.read('a.txt')).toBeNull()
    })
  })

  it('says so while files and marks are changing, for the app to wait with closing', async () => {
    const h = await harness([write('a.txt'), done])
    await using(h, async () => {
      const task = await h.run('Write a')
      expect(h.session.restoring).toBe(false)
      const undo = h.session.undo(task.id)
      expect(h.session.restoring).toBe(true)
      await undo
      expect(h.session.restoring).toBe(false)
      const bring = back(h)
      expect(h.session.restoring).toBe(true)
      await bring
      expect(h.session.restoring).toBe(false)
    })
  })

  it('and while "Run again" puts files back, but not during the task it starts', async () => {
    const seen: boolean[] = []
    let note = (): void => undefined
    const h = await harness([write('a.txt'), done, { content: 'Hm.', delay: 300 }], {
      wrapSnap: (s) => {
        const restore = s.restore.bind(s)
        s.restore = async (...args) => {
          note()
          const point = await restore(...args)
          note()
          return point
        }
        return s
      }
    })
    await using(h, async () => {
      note = () => void seen.push(h.session.restoring)
      const task = await h.run('Write a')
      const ended = h.nextEnd()
      await h.session.redo(task.id, undefined, async () => note())
      expect(h.session.isRunning).toBe(true)
      note()
      await ended
      expect(seen).toEqual([false, true, true, false])
      expect(h.read('a.txt')).toBeNull()
      // The app that is closing then stops that task too, so it does not go on until the time is up.
      const main = readFileSync(new URL('../src/main/index.ts', import.meta.url), 'utf8').replace(/\r\n/g, '\n')
      expect(main).toMatch(/while \(\(s\.isRunning \|\| s\.restoring\).*\{\n\s+\/\/.*\n\s+s\.stop\(\)/)
    })
  })

  // index.ts can't run here: only that it is asked is seen.
  it('the app and its preview do not start meanwhile, but do during a second look', () => {
    const main = readFileSync(new URL('../src/main/index.ts', import.meta.url), 'utf8').replace(/\r\n/g, '\n')
    for (const channel of ['run:start', 'run:preview']) expect(main.slice(main.indexOf(`handle('${channel}'`)).split('\n  })')[0]).toContain('assertFilesStay(path)')
    expect(main.slice(main.indexOf('const assertFilesStay')).split('\n  }')[0]).toContain('s.busyWith && s.busyWith !== REVIEW_BUSY')
  })

  it(`keeps the last ${MAX_UNDOS} undos`, async () => {
    const h = await harness([write('a.txt'), done])
    await using(h, async () => {
      const task = await h.run('Write a')
      const forgotten: string[] = []
      const real = GitSnapshots.prototype.forgetUndone
      GitSnapshots.prototype.forgetUndone = async (point) => void forgotten.push(point.id)
      try {
        await h.session.undo(task.id)
        const [entry] = h.session.data.undos!
        h.session.data.undos = Array.from({ length: MAX_UNDOS }, (_, i) => ({ ...entry, point: { ...entry.point, id: String(i) } }))
        delete h.session.data.tasks[0].undone
        await h.session.undo(task.id)
      } finally {
        GitSnapshots.prototype.forgetUndone = real
      }
      expect(h.session.data.undos).toHaveLength(MAX_UNDOS)
      expect(forgotten).toEqual(['0'])
    })
  })
})

function readdirRefs(h: Harness): string[] {
  const dir = join(h.store.snapshotDir(h.root), 'refs/rulz/undone')
  return existsSync(dir) ? readdirSync(dir).sort() : []
}

describe.skipIf(!hasGit)('a saved project with undos that is old, damaged or was used by another version', { timeout: 60_000 }, () => {
  const undoneTwice = async (turns: MockTurn[] = []): Promise<Harness> => {
    const h = await harness([write('a.txt'), done, write('b.txt'), done, ...turns])
    const a = await h.run('Write a')
    const b = await h.run('Write b')
    await h.session.undo(b.id)
    await h.session.undo(a.id)
    return h
  }

  it('opens without a button when the list is no list, or its newest entry is broken', async () => {
    const h = await undoneTwice()
    await using(h, async () => {
      const good = structuredClone(h.session.data.undos!)
      const broken: unknown[] = [
        null,
        'x',
        {},
        [null],
        [good[0], 7],
        [good[0], { ...good[1], point: { ...good[1].point, before: '--output=/tmp/x' } }],
        [good[0], { ...good[1], point: null }],
        [good[0], { ...good[1], tasks: ['nobody'] }],
        [good[0], { ...good[1], tasks: 'x' }],
        [good[0], { ...good[1], notice: 3 }],
        [good[0], { ...good[1], last: 'nobody' }],
        [good[0], { ...good[1], removed: [{ id: 'x' }] }],
        [good[0], { ...good[1], changed: null }],
        [good[0], { ...good[1], runs: [{}] }],
        [good[0], { ...good[1], reviews: [{ task: 'x', report: null }] }],
        [good[0], { ...good[1], notices: [{ item: null, after: null }] }]
      ]
      for (const undos of broken) {
        await h.restart((d) => void (d.undos = undos))
        expect(state(h).undos, JSON.stringify(undos)).toEqual([])
      }
      // The older one is broken: the newest still works.
      await h.restart((d) => void (d.undos = [null, good[1]]))
      await back(h)
      expect([h.read('a.txt'), h.read('b.txt')]).toEqual(['a.txt', null])
      // A project saved before this version.
      await h.restart((d) => void delete d.undos)
      expect(state(h).undos).toEqual([])
    })
  })

  it('no button when another version of the app deleted a request: its work must not come back without it', async () => {
    const h = await undoneTwice()
    await using(h, async () => {
      const [a, b] = h.session.data.tasks.map((t) => t.id)
      const without = (id: string) => (d: Record<string, unknown>) => void (d.timeline = (d.timeline as TimelineItem[]).filter((i) => i.taskId !== id))
      await h.restart(without(b))
      // The newest took only a: that one still works, and there is none to the undo of b after it.
      expect(state(h).undos).toHaveLength(1)
      await back(h)
      expect([h.read('a.txt'), h.read('b.txt')]).toEqual(['a.txt', null])
      expect(button(h)).toBeUndefined()
      await h.session.undo(a)
      await h.restart(without(a))
      expect(state(h).undos).toEqual([])
    })
    // One undo over both, and the later request is gone.
    const g = await harness([write('a.txt'), done, write('b.txt'), done])
    await using(g, async () => {
      const a = await g.run('Write a')
      const b = await g.run('Write b')
      await g.session.undo(a.id)
      await g.restart((d) => void (d.timeline = (d.timeline as TimelineItem[]).filter((i) => i.taskId !== b.id)))
      expect(state(g).undos).toEqual([])
    })
  })

  it('no button when another version of the app started a task since, or took back the undone mark', async () => {
    const h = await undoneTwice()
    await using(h, async () => {
      const other: TaskRecord = { id: 'other', title: 'Elsewhere', startedAt: 1, outcome: 'done', steps: [], files: [] }
      await h.restart((d) => void (d.tasks as TaskRecord[]).push({ ...other, request: { text: 'x', readOnly: 'ask' } }))
      expect(button(h)).toBeTruthy()
      await h.restart((d) => void (d.tasks as TaskRecord[]).push(other))
      expect(button(h)).toBeUndefined()
    })
    const g = await undoneTwice()
    await using(g, async () => {
      await g.restart((d) => void delete (d.tasks as TaskRecord[])[0].undone)
      expect(button(g)).toBeUndefined()
    })
  })
})
