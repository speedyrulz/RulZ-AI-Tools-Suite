// Coding practice runs: the loop (a fresh folder per task, opened as the project, graded by the app), the time limit,
// stopping, going back to the owner's project (also after a crash), the lock shared with the other runs, the yes for
// a model off this computer, a model or settings change, the saved runs file, what a run measures and the scoreboard.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { promises as fs } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, describe, expect, it } from 'vitest'
import { codingScoreboard, planCodingRun, summarizeCodingRun } from '@shared/coding'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { CLOUD_NEEDS_YES, CLOUD_OLD_APP, RENTAL_NEEDS_YES, type ModelChoice } from '@shared/modes'
import type { CodingKit, CodingRun, CodingState, ModelModes } from '@shared/types'
import { codingKitDir, CODING_KIT_RESOURCE, loadCodingKit, type CheckPageFn } from '../src/main/agent/codingKit'
import { CODING_ACTIVE_MESSAGE, CODING_OWNER, CodingRunner, CodingStore, readCodingIdentity } from '../src/main/agent/codingRuns'
import type { PageReport } from '../src/main/agent/pageCheck'
import { ProjectSession } from '../src/main/agent/session'
import { ProjectSwitcher } from '../src/main/project/projectSwitch'
import { CopySnapshots } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore } from '../src/main/project/store'
import { RulzClient } from '../src/main/rulz/client'
import { isComputerOnly } from '../src/main/remote/server'
import { startMockRulz, type MockRequest, type MockTurn } from './helpers/mockRulz'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-coding-'))
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }))
let counter = 0

const MODEL = 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M'
const call = (name: string, args: unknown) => ({ name, args })
const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))
const until = async (test: () => boolean, ms = 10_000): Promise<void> => {
  const end = Date.now() + ms
  while (!test()) {
    if (Date.now() > end) throw new Error('timed out waiting')
    await sleep(10)
  }
}

const check = (expect: string) => ({ name: `Shows ${expect}`, page: { kind: 'file' as const, path: 'index.html' }, actions: [{ do: 'wait', seconds: 0 }], expectText: [expect], expectAbsent: [] })
const KIT: CodingKit = {
  v: 1,
  version: '9.9.9',
  tasks: [
    { id: 'alpha', family: 'build', tier: 1, title: 'Alpha', prompt: 'Make ALPHA-TASK.', starter: null, checks: [check('alpha works')] },
    { id: 'beta', family: 'fix', tier: 2, title: 'Beta', prompt: 'Make BETA-TASK.', starter: null, checks: [check('beta works')] }
  ]
}

/** Writes index.html with `text` for the task named in the request, then says it is done. */
function writer(texts: Record<string, string>, extra: { delayFor?: string; failFor?: string } = {}) {
  return (req: MockRequest): MockTurn => {
    const msgs = req.body.messages ?? []
    const user = [...msgs].reverse().find((m) => m.role === 'user')?.content ?? ''
    const which = Object.keys(texts).find((k) => user.includes(k)) ?? ''
    if (extra.failFor && which === extra.failFor) return { status: 500, error: 'the server broke' }
    if (msgs.at(-1)?.role === 'tool') return { content: 'Done.' }
    if (extra.delayFor && which === extra.delayFor) return { delay: 20_000, content: 'Still thinking.' }
    return { content: 'Writing it.', toolCalls: [call('write_file', { path: 'index.html', content: texts[which] ?? '', summary: 'Making the page' })] }
  }
}

/** A stand-in for the check window: the page's text is the file's text; `failWindow` makes the window fail. */
function fakeCheckPage(opts: { failWindow?: boolean } = {}): CheckPageFn {
  return async (target) => {
    if (opts.failWindow) return { url: target.url, title: '', crashed: 'check_page could not set up its window.', messages: [], failedRequests: [], text: '', controls: [], visuals: 0 } as PageReport
    const text = await fs.readFile(fileURLToPath(target.url), 'utf8')
    return { url: target.url, title: '', messages: [], failedRequests: [], text, controls: [], visuals: 0, steps: [] } as PageReport
  }
}

async function harness(turns: (req: MockRequest, i: number) => MockTurn, opts: { msPerMinute?: number; model?: () => ModelChoice; failWindow?: boolean; identity?: () => Promise<{ fingerprint: string; settings: string; contextSize: number | null }>; othersIdle?: () => void; rentalModel?: boolean } = {}) {
  const mock = await startMockRulz({ turns, ...(opts.rentalModel ? { models: [{ id: MODEL, state: 'loaded' as const, rental: { label: 'RTX test', reconnecting: false } }] } : {}) })
  const n = ++counter
  const owner = join(base, `owner-${n}`)
  mkdirSync(owner, { recursive: true })
  const dataDir = join(base, `data-${n}`)
  const store = new ProjectStore(dataDir)
  const settings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: MODEL }
  const client = new RulzClient(() => ({ url: mock.url, apiKey: '' }))
  const states: CodingState[] = []
  const opened: string[] = []
  let session: ProjectSession | null = null
  let runner!: CodingRunner
  const trash = async (abs: string): Promise<void> => {
    mkdirSync(join(dataDir, 'trash'), { recursive: true })
    await fs.rename(abs, join(dataDir, 'trash', `${Date.now()}-${basename(abs)}`))
  }
  const make = (root: string): ProjectSession =>
    new ProjectSession(emptyProject(root), {
      client,
      settings: () => settings,
      store,
      emit: (e) => runner.onAgentEvent(e),
      activity: () => undefined,
      models: () => [{ id: MODEL, loaded: true, loadedContext: 65536 }],
      refreshModels: () => undefined,
      snapshotter: async () => new CopySnapshots(store.backupDir(root), root, trash),
      trash
    })
  const returnFile = join(dataDir, 'coding-return.json')
  const returnSeen: (string | null)[] = []
  const switcher = new ProjectSwitcher<ProjectSession, { stop(): Promise<void> }, void>({
    current: () => ({ session, runner: null }),
    release: () => {
      session = null
    },
    guard: (who) => {
      if (who !== CODING_OWNER) runner.assertIdle()
    },
    dropUploads: () => undefined,
    already: () => null,
    create: async (abs) => {
      // The project to go back to is on disk before any switch.
      returnSeen.push(existsSync(returnFile) ? (JSON.parse(readFileSync(returnFile, 'utf8')) as { path: string | null }).path : 'missing')
      opened.push(abs)
      session = make(abs)
    }
  })
  session = make(owner)
  const codingStore = new CodingStore(join(dataDir, 'coding-runs.json'))
  let fingerprint = 'fp-1'
  runner = new CodingRunner({
    store: codingStore,
    kitDir: join(base, 'no-kit-dir'),
    loadKit: async () => KIT,
    practiceRoot: join(dataDir, 'coding-practice'),
    returnFile,
    openProject: (p) => switcher.open(p, CODING_OWNER),
    closeProject: () => switcher.close(CODING_OWNER),
    currentProject: () => session?.root ?? null,
    session: () => session,
    model: opts.model ?? (() => ({ ok: true, model: MODEL, rental: false })),
    identity: opts.identity ?? (async () => ({ fingerprint, settings: 'temperature 0.7 · 64K context', contextSize: 65536 })),
    checkPage: fakeCheckPage({ failWindow: opts.failWindow }),
    othersIdle: opts.othersIdle ?? (() => undefined),
    appVersion: '0.0.1-test',
    broadcast: (s) => states.push(s),
    msPerMinute: opts.msPerMinute ?? 60_000
  })
  return {
    mock,
    owner,
    dataDir,
    runner,
    codingStore,
    states,
    opened,
    returnSeen,
    returnFile,
    switcher,
    session: () => session,
    setFingerprint: (f: string) => (fingerprint = f),
    runFile: join(dataDir, 'coding-runs.json'),
    finished: async (): Promise<CodingRun> => {
      await runner.idle()
      await runner.flush()
      return codingStore.list()[0]
    },
    close: async () => {
      session?.stop()
      await runner.idle()
      await runner.flush()
      await session?.close()
      await mock.close()
    }
  }
}

describe('coding practice runs', () => {
  it('runs each task in a fresh folder, grades it, records what it measured and goes back to the owner\'s project', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works', 'BETA-TASK': 'nothing here' }))
    try {
      const state = await h.runner.start({ kind: 'all' }, 1)
      expect(state.activeId).not.toBeNull()
      expect(() => h.runner.assertIdle()).toThrow(CODING_ACTIVE_MESSAGE)
      const run = await h.finished()
      expect(run.status).toBe('done')
      expect(run.items.map((i) => [i.taskId, i.status])).toEqual([
        ['alpha', 'works'],
        ['beta', 'broken']
      ])
      expect(run.items[1].checks?.[0]).toMatchObject({ name: 'Shows beta works', result: 'broken' })
      expect(run.items.every((i) => i.taskRecordId && typeof i.ms === 'number' && i.toolRounds === 1)).toBe(true)
      // Each item had its own folder under the practice root, made for this run.
      const folders = run.items.map((i) => i.folder!)
      expect(folders).toEqual([join(h.dataDir, 'coding-practice', run.id, 'alpha-1'), join(h.dataDir, 'coding-practice', run.id, 'beta-1')])
      expect(readFileSync(join(folders[0], 'index.html'), 'utf8')).toBe('alpha works')
      // Opened one after the other, then the owner's project again; the return file was there before the first switch and is gone now.
      expect(h.opened).toEqual([...folders, h.owner])
      expect(h.returnSeen[0]).toBe(h.owner)
      expect(existsSync(h.returnFile)).toBe(false)
      expect(h.session()?.root).toBe(h.owner)
      expect(run.identity).toEqual({ model: MODEL, fingerprint: 'fp-1', settings: 'temperature 0.7 · 64K context', contextSize: 65536, kitVersion: '9.9.9', appVersion: '0.0.1-test' })
      expect(run).toMatchObject({ selection: { kind: 'all' }, attempts: 1, minutesPerTask: 15 })
      // Saved as { v: 1, runs }.
      const onDisk = JSON.parse(readFileSync(h.runFile, 'utf8')) as { v: number; runs: CodingRun[] }
      expect(onDisk.v).toBe(1)
      expect(onDisk.runs[0].id).toBe(run.id)
      expect(h.states.at(-1)).toMatchObject({ activeId: null, stopping: null })
      expect(() => h.runner.assertIdle()).not.toThrow()
    } finally {
      await h.close()
    }
  }, 60_000)

  it('runs every task once before any second try, and only the chosen family or task', async () => {
    expect(planCodingRun(KIT.tasks, { kind: 'all' }, 2).map((i) => `${i.taskId}-${i.attempt}`)).toEqual(['alpha-1', 'beta-1', 'alpha-2', 'beta-2'])
    expect(planCodingRun(KIT.tasks, { kind: 'family', family: 'fix' }, 1).map((i) => i.taskId)).toEqual(['beta'])
    expect(planCodingRun(KIT.tasks, { kind: 'task', taskId: 'alpha' }, 9).map((i) => i.attempt)).toEqual([1, 2, 3])
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }))
    try {
      await expect(h.runner.start({ kind: 'task', taskId: 'nope' }, 1)).rejects.toThrow('No tasks match.')
      expect(h.runner.active).toBe(false)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('stops a task at the time limit and grades the folder as it is', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works', 'BETA-TASK': 'beta works' }, { delayFor: 'ALPHA-TASK' }), { msPerMinute: 300 })
    try {
      await h.runner.start({ kind: 'all' }, 1)
      const run = await h.finished()
      expect(run.items.map((i) => [i.status, !!i.timedOut])).toEqual([
        ['broken', true],
        ['works', false]
      ])
      expect(run.items[0].checks?.[0].detail).toBe('index.html is missing')
      expect(run.items[0].ms).toBeGreaterThanOrEqual(250)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('a check window that fails is "could not run", not counted against the model', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }), { failWindow: true })
    try {
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      const run = await h.finished()
      expect(run.items[0].status).toBe('could-not-run')
      expect(summarizeCodingRun(run).score).toEqual({ solved: 0, tried: 0 })
    } finally {
      await h.close()
    }
  }, 60_000)

  it('a server error is an error item (not scored), and the run goes on', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works', 'BETA-TASK': 'beta works' }, { failFor: 'ALPHA-TASK' }))
    try {
      await h.runner.start({ kind: 'all' }, 1)
      const run = await h.finished()
      expect(run.items.map((i) => i.status)).toEqual(['error', 'works'])
      expect(run.items[0].error).toBeTruthy()
      expect(summarizeCodingRun(run).score).toEqual({ solved: 1, tried: 1 })
    } finally {
      await h.close()
    }
  }, 60_000)

  it('stop now stops the task in progress, leaves the rest and reopens the owner\'s project', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works', 'BETA-TASK': 'beta works' }, { delayFor: 'ALPHA-TASK' }))
    try {
      await h.runner.start({ kind: 'all' }, 1)
      await until(() => h.mock.requests.length > 0)
      expect(h.runner.stop('now').stopping).toBe('now')
      const run = await h.finished()
      expect(run.status).toBe('stopped')
      expect(run.items.map((i) => i.status)).toEqual(['stopped', 'pending'])
      expect(h.session()?.root).toBe(h.owner)
      expect(existsSync(h.returnFile)).toBe(false)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('stop after this task finishes the task in progress', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works', 'BETA-TASK': 'beta works' }))
    try {
      await h.runner.start({ kind: 'all' }, 1)
      h.runner.stop('after')
      const run = await h.finished()
      expect(run.items.map((i) => i.status)).toEqual(['works', 'pending'])
      expect(h.opened.at(-1)).toBe(h.owner)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('the owner pressing Stop on the task counts it as stopped and goes on', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works', 'BETA-TASK': 'beta works' }, { delayFor: 'ALPHA-TASK' }))
    try {
      await h.runner.start({ kind: 'all' }, 1)
      await until(() => h.mock.requests.length > 0)
      h.session()!.stop()
      const run = await h.finished()
      expect(run.items.map((i) => i.status)).toEqual(['stopped', 'works'])
    } finally {
      await h.close()
    }
  }, 60_000)

  it('goes back to no project when none was open, and when the folder that was open is gone', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }))
    try {
      await h.switcher.close(CODING_OWNER)
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      expect(JSON.parse(readFileSync(h.returnFile, 'utf8'))).toMatchObject({ v: 1, path: null })
      await h.finished()
      expect(h.session()).toBeNull()
      expect(existsSync(h.returnFile)).toBe(false)
      // Now with a project whose folder goes away during the run.
      const gone = join(h.dataDir, 'soon-gone')
      mkdirSync(gone)
      await h.switcher.open(gone, CODING_OWNER)
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      rmSync(gone, { recursive: true })
      const run = await h.finished()
      expect(run.stopNote).toMatch(/is gone, so no project was reopened/)
      expect(h.session()).toBeNull()
      expect(existsSync(h.returnFile)).toBe(false)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('after a crash, the owner\'s project opens again at the next start and the file is cleared', async () => {
    const h = await harness(writer({}))
    try {
      await h.switcher.close(CODING_OWNER)
      writeFileSync(h.returnFile, JSON.stringify({ v: 1, runId: 'x', path: h.owner }))
      // A run marked running in the saved file was cut off: it shows as stopped.
      const cut: CodingRun = { id: 'cut', createdAt: 1, status: 'running', selection: { kind: 'all' }, attempts: 1, minutesPerTask: 15, identity: { model: MODEL, fingerprint: 'f', settings: '', contextSize: null, kitVersion: '1', appVersion: '1' }, items: [{ taskId: 'alpha', family: 'build', tier: 1, attempt: 1, status: 'running' }] }
      writeFileSync(h.runFile, JSON.stringify({ v: 1, runs: [cut] }))
      await h.runner.recover()
      expect(h.session()?.root).toBe(h.owner)
      expect(existsSync(h.returnFile)).toBe(false)
      const s = await h.runner.state()
      expect(s.runs[0]).toMatchObject({ status: 'stopped', items: [{ status: 'stopped' }] })
      // A folder that is gone: nothing opens, the file is cleared all the same.
      await h.switcher.close(CODING_OWNER)
      writeFileSync(h.returnFile, JSON.stringify({ v: 1, runId: 'x', path: join(h.dataDir, 'not-there') }))
      await h.runner.recover()
      expect(h.session()).toBeNull()
      expect(existsSync(h.returnFile)).toBe(false)
      // No file: nothing happens.
      await h.runner.recover()
      expect(h.session()).toBeNull()
    } finally {
      await h.close()
    }
  }, 60_000)

  it('a failed reopen leaves the file for the next start', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }))
    try {
      // The owner's project fails to open again (the app closing, say): the next start must still find it.
      const open = h.switcher.open.bind(h.switcher)
      let refuse = false
      h.switcher.open = (abs: string, who?: string) => (refuse && abs === h.owner ? Promise.reject(new Error('The app is closing.')) : open(abs, who))
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      refuse = true
      const run = await h.finished()
      expect(run.stopNote).toMatch(/could not be reopened \(The app is closing\.\)/)
      expect(JSON.parse(readFileSync(h.returnFile, 'utf8'))).toMatchObject({ path: h.owner })
    } finally {
      await h.close()
    }
  }, 60_000)

  it('never runs with an RE batch run, the queue or a save to GitHub, and none of them (or a project switch) runs with it', async () => {
    let other: string | null = 'A batch run is going. Stop it first.'
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }, { delayFor: 'ALPHA-TASK' }), {
      othersIdle: () => {
        if (other) throw new Error(other)
      }
    })
    try {
      await expect(h.runner.start({ kind: 'all' }, 1)).rejects.toThrow('A batch run is going. Stop it first.')
      other = null
      await h.runner.start({ kind: 'all' }, 1)
      await expect(h.runner.start({ kind: 'all' }, 1)).rejects.toThrow('A coding practice run is already going.')
      // The switcher's guard refuses everyone but the run itself.
      await expect(h.switcher.open(h.owner)).rejects.toThrow(CODING_ACTIVE_MESSAGE)
      await expect(h.runner.delete(h.codingStore.list()[0].id)).rejects.toThrow('That run is going now. Stop it first.')
      h.runner.stop('now')
      await h.finished()
    } finally {
      await h.close()
    }
  }, 60_000)

  it('refuses to start while a task is running in the open project', async () => {
    const h = await harness(writer({}, {}))
    try {
      h.session()!.start('hello')
      await expect(h.runner.start({ kind: 'all' }, 1)).rejects.toThrow('A task is running.')
    } finally {
      await h.close()
    }
  }, 60_000)

  it('asks for a yes for a model on OpenRouter or a rented computer', async () => {
    let choice: ModelChoice = { ok: true, model: MODEL, rental: false, cloud: true }
    // The mock serves the model as a rental, so a task request without the yes would get a 409.
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }), { model: () => choice, rentalModel: true })
    try {
      await expect(h.runner.start({ kind: 'all' }, 1)).rejects.toThrow(CLOUD_OLD_APP)
      await expect(h.runner.start({ kind: 'all' }, 1, false)).rejects.toThrow(CLOUD_NEEDS_YES)
      choice = { ok: true, model: MODEL, rental: true }
      await expect(h.runner.start({ kind: 'all' }, 1, false)).rejects.toThrow(RENTAL_NEEDS_YES)
      choice = { ok: false, reason: 'No model.' }
      await expect(h.runner.start({ kind: 'all' }, 1, true)).rejects.toThrow('No model.')
      choice = { ok: true, model: MODEL, rental: true }
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1, true)
      const run = await h.finished()
      expect(run).toMatchObject({ offMachineOk: true, identity: { rental: true }, items: [{ status: 'works' }] })
      // The yes went with the task's own requests.
      const chats = h.mock.headerLog.filter((r) => r.path.includes('chat'))
      expect(chats.length).toBeGreaterThan(0)
      expect(chats.every((r) => r.rental !== 'deny')).toBe(true)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('stops when the model changes during the run', async () => {
    let model = MODEL
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works', 'BETA-TASK': 'beta works' }), { model: () => ({ ok: true, model, rental: false }) })
    try {
      await h.runner.start({ kind: 'all' }, 1)
      await until(() => h.codingStore.list()[0]?.items[0].status === 'running')
      model = 'Another-Model'
      const run = await h.finished()
      expect(run.status).toBe('stopped')
      expect(run.items.map((i) => i.status)).toEqual(['works', 'pending'])
      expect(run.stopNote).toMatch(/The model changed during the run \(to Another-Model\)/)
      expect(h.session()?.root).toBe(h.owner)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('stops when the settings change during the run, but not when they cannot be read', async () => {
    let fail = false
    let fp = 'fp-1'
    const identity = async () => {
      if (fail) throw new Error('LLM Suite did not answer')
      return { fingerprint: fp, settings: fp === 'fp-1' ? 'temperature 0.7' : 'temperature 1', contextSize: 4096 }
    }
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works', 'BETA-TASK': 'beta works' }), { identity })
    try {
      await h.runner.start({ kind: 'all' }, 2)
      await until(() => h.codingStore.list()[0]?.items[0].status === 'running')
      fail = true
      await until(() => h.codingStore.list()[0]?.items[1].status === 'running', 20_000)
      fail = false
      fp = 'fp-2'
      const run = await h.finished()
      expect(run.items.map((i) => i.status)).toEqual(['works', 'works', 'pending', 'pending'])
      expect(run.stopNote).toMatch(/settings changed during the run \(now: temperature 1\)/)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('deletes a run with its folders', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }))
    try {
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      const run = await h.finished()
      const removed: string[] = []
      const s = await h.runner.delete(run.id, async (id) => void removed.push(id))
      expect(removed).toEqual([run.id])
      expect(s.runs).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe('the saved coding runs file', () => {
  const file = (name: string): string => join(base, `store-${++counter}-${name}`)
  const run = (id: string, at: number): CodingRun => ({ id, createdAt: at, status: 'done', selection: { kind: 'all' }, attempts: 1, minutesPerTask: 15, identity: { model: 'm', fingerprint: 'f', settings: '', contextSize: null, kitVersion: '1.0.0', appVersion: '1' }, items: [] })

  it('a missing file is empty, and saves are { v: 1, runs } with at most the newest 200', async () => {
    const p = file('runs.json')
    const s = new CodingStore(p, 2)
    await s.load()
    expect(s.list()).toEqual([])
    await s.put(run('a', 1))
    await s.put(run('b', 3))
    await s.put(run('c', 2))
    expect(s.list().map((r) => r.id)).toEqual(['b', 'c'])
    expect(JSON.parse(readFileSync(p, 'utf8'))).toMatchObject({ v: 1, runs: [{ id: 'b' }, { id: 'c' }] })
  })

  it('a file that cannot be read is kept aside and the runs start empty', async () => {
    const p = file('runs.json')
    writeFileSync(p, '{ "v": 1, "runs": [ broken')
    const s = new CodingStore(p)
    await s.load()
    expect(s.list()).toEqual([])
    const dir = join(p, '..')
    expect((await fs.readdir(dir)).some((n) => n.startsWith(`${basename(p)}.corrupt-`))).toBe(true)
  })

  it('a file of a newer version is never written over, and a run is refused', async () => {
    const p = file('runs.json')
    const newer = JSON.stringify({ v: 2, runs: [{ anything: true }] })
    writeFileSync(p, newer)
    const s = new CodingStore(p)
    await s.load()
    expect(s.newerFile).toBe(true)
    await expect(s.put(run('a', 1))).rejects.toThrow(/newer version/)
    expect(readFileSync(p, 'utf8')).toBe(newer)
  })

  it('drops entries that are not runs, and a plain list (no version) reads as empty', async () => {
    const p = file('runs.json')
    writeFileSync(p, JSON.stringify({ v: 1, runs: [run('a', 1), { id: 3 }, null] }))
    const s = new CodingStore(p)
    await s.load()
    expect(s.list().map((r) => r.id)).toEqual(['a'])
    const q = file('runs.json')
    writeFileSync(q, JSON.stringify([run('a', 1)]))
    const t = new CodingStore(q)
    await t.load()
    expect(t.list()).toEqual([])
  })

  it('marks the items of cleaned-up runs as having no folder', async () => {
    const p = file('runs.json')
    const s = new CodingStore(p)
    await s.load()
    await s.put({ ...run('a', 1), items: [{ taskId: 'x', family: 'build', tier: 1, attempt: 1, status: 'works', folder: 'C:\\x' }] })
    await s.markFoldersGone(new Set(['a']))
    expect(s.get('a')!.items[0].folderGone).toBe(true)
  })
})

describe('the scoreboard', () => {
  const item = (family: 'build' | 'fix', status: 'works' | 'broken' | 'could-not-run' | 'error', ms = 1000) => ({ taskId: 't', family, tier: 1, attempt: 1, status, ms })
  const run = (id: string, model: string, fingerprint: string, kitVersion: string, items: ReturnType<typeof item>[], at = 1): CodingRun => ({ id, createdAt: at, status: 'done', selection: { kind: 'all' }, attempts: 1, minutesPerTask: 15, identity: { model, fingerprint, settings: `s-${fingerprint}`, contextSize: null, kitVersion, appVersion: '1' }, items })

  it('groups by model, settings and kit version, never mixing kit versions', () => {
    const rows = codingScoreboard([
      run('1', 'A', 'f1', '1.0.0', [item('build', 'works', 1000), item('fix', 'broken', 3000)]),
      run('2', 'A', 'f1', '1.0.0', [item('build', 'works', 2000), item('build', 'could-not-run', 99_000)], 2),
      run('3', 'A', 'f1', '2.0.0', [item('build', 'broken')]),
      run('4', 'A', 'f2', '1.0.0', [item('build', 'works')]),
      run('5', 'B', 'f1', '1.0.0', [item('fix', 'error')])
    ])
    expect(rows.map((r) => [r.model, r.fingerprint, r.kitVersion, r.runs, `${r.score.solved}/${r.score.tried}`])).toEqual([
      ['A', 'f2', '1.0.0', 1, '1/1'],
      ['A', 'f1', '1.0.0', 2, '2/3'],
      ['A', 'f1', '2.0.0', 1, '0/1'],
      ['B', 'f1', '1.0.0', 1, '0/0']
    ])
    const a = rows[1]
    expect(a.families).toEqual({ build: { solved: 2, tried: 2 }, fix: { solved: 0, tried: 1 } })
    // Could-not-run and errors are not counted, in the score or the time.
    expect(a.averageMs).toBe(2000)
    expect(a.settings).toBe('s-f1')
  })
})

describe('what a run measures', () => {
  const modes = (sampling: Record<string, unknown> | null, prompt = '', apiOverride: Record<string, unknown> | null = null): ModelModes => ({
    id: MODEL,
    state: 'ready',
    instance: 'i1',
    apiOverride,
    modes: { coding: { ownLoad: false, sampling, thinking: null, systemPrompt: prompt, matches: true }, re: { ownLoad: false, sampling: null, thinking: null, systemPrompt: '', matches: true } }
  })
  const client = (nCtx: number | undefined, m: ModelModes | null, seen: { headers?: Record<string, string>; refresh?: boolean }[] = []) => ({
    modelProps: async (_model: string, _s?: AbortSignal, headers?: Record<string, string>, refresh?: boolean) => (seen.push({ headers, refresh }), { nCtx }),
    modelModes: async () => m
  })
  const choice = { model: MODEL, rental: false }

  it('is the same for the same effective settings, and changes with sampling, the API override, the prompt or the context size', async () => {
    const seen: { headers?: Record<string, string>; refresh?: boolean }[] = []
    const a = await readCodingIdentity(client(65536, modes({ temperature: 0.7, top_p: 0.8 }), seen), choice, undefined, false)
    // The model's properties are asked for fresh (this loads the model, so the context is the one it runs with).
    expect(seen[0].refresh).toBe(true)
    expect(a.contextSize).toBe(65536)
    expect(a.settings).toMatch(/temperature 0\.7 · top_p 0\.8 · .*64K context/)
    const same = await readCodingIdentity(client(65536, { ...modes({ top_p: 0.8, temperature: 0.7 }), instance: 'other', state: 'loading' }), choice, undefined, false)
    expect(same.fingerprint).toBe(a.fingerprint)
    const others = await Promise.all([
      readCodingIdentity(client(65536, modes({ temperature: 0.2, top_p: 0.8 })), choice, undefined, false),
      readCodingIdentity(client(65536, modes({ temperature: 0.7, top_p: 0.8 }, '', { temperature: 1.5 })), choice, undefined, false),
      readCodingIdentity(client(65536, modes({ temperature: 0.7, top_p: 0.8 }, 'Be terse.')), choice, undefined, false),
      readCodingIdentity(client(32768, modes({ temperature: 0.7, top_p: 0.8 })), choice, undefined, false)
    ])
    for (const o of others) expect(o.fingerprint).not.toBe(a.fingerprint)
    expect(others[1].settings).toMatch(/temperature 1\.5/)
    expect(others[2].settings).toMatch(/own Coding prompt/)
  })

  it('uses this app\'s own values when LLM Suite has no mode settings', async () => {
    const a = await readCodingIdentity(client(undefined, null), choice, undefined, false)
    const b = await readCodingIdentity(client(undefined, null), choice, { temperature: 0.1 }, false)
    expect(a.contextSize).toBeNull()
    expect(a.fingerprint).not.toBe(b.fingerprint)
  })

  it('sends the rental header only with the yes', async () => {
    const seen: { headers?: Record<string, string> }[] = []
    await readCodingIdentity(client(1, null, seen), { model: MODEL, rental: true }, undefined, false)
    await readCodingIdentity(client(1, null, seen), { model: MODEL, rental: true }, undefined, true)
    expect(JSON.stringify(seen[0].headers)).not.toBe(JSON.stringify(seen[1].headers))
  })
})

describe('from the phone', () => {
  it('only reads coding practice: starting, stopping and removing runs is for the computer', () => {
    for (const c of ['coding:start', 'coding:stop', 'coding:delete']) expect(isComputerOnly(c), c).toBe(true)
    for (const c of ['coding:state', 'coding:kit']) expect(isComputerOnly(c), c).toBe(false)
  })
})

describe('the switcher owner', () => {
  it('passes the owner to the guard, so a coding run\'s own switches get through while others are refused', async () => {
    const seen: (string | undefined)[] = []
    const sw = new ProjectSwitcher({
      current: () => ({ session: null, runner: null }),
      release: () => undefined,
      guard: (owner?: string) => {
        seen.push(owner)
        if (owner !== CODING_OWNER) throw new Error(CODING_ACTIVE_MESSAGE)
      },
      dropUploads: () => undefined,
      already: () => null,
      create: async (abs: string) => abs
    })
    await expect(sw.open('C:\\x')).rejects.toThrow(CODING_ACTIVE_MESSAGE)
    await expect(sw.open('C:\\x', CODING_OWNER)).resolves.toBe('C:\\x')
    await expect(sw.close()).rejects.toThrow(CODING_ACTIVE_MESSAGE)
    await sw.close(CODING_OWNER)
    expect(seen).toEqual([undefined, CODING_OWNER, undefined, CODING_OWNER])
  })
})

describe('the shipped kit', () => {
  it('is found in the source tree in dev and next to the resources when packaged, where electron-builder puts it', () => {
    const appRoot = join(__dirname, '..')
    expect(codingKitDir(false, 'C:\\ignored', join(appRoot, 'out', 'main'))).toBe(join(appRoot, 'resources', 'coding-kit'))
    expect(codingKitDir(true, 'C:\\Program Files\\RulZ Coding Agent\\resources', 'C:\\x')).toBe(join('C:\\Program Files\\RulZ Coding Agent\\resources', CODING_KIT_RESOURCE))
    // electron-builder.yml copies resources/coding-kit to <resources>/coding-kit, the folder codingKitDir looks in when packaged.
    const yml = readFileSync(join(appRoot, 'electron-builder.yml'), 'utf8').replace(/\r\n/g, '\n')
    expect(yml).toMatch(new RegExp(`extraResources:[\\s\\S]*- from: resources/coding-kit\\n\\s+to: ${CODING_KIT_RESOURCE}\\n`))
  })

  it('loads, with eight tasks in two families, prompts that name index.html, and starters only for the fix tasks', async () => {
    const kit = await loadCodingKit(join(__dirname, '..', 'resources', 'coding-kit'))
    expect(kit.version).toMatch(/^\d+\.\d+\.\d+$/)
    expect(kit.tasks).toHaveLength(8)
    expect(new Set(kit.tasks.map((t) => t.family))).toEqual(new Set(['build', 'fix']))
    for (const t of kit.tasks) {
      expect(t.prompt).toContain('index.html')
      expect(!!t.starter).toBe(t.family === 'fix')
      // Every id a check targets is named in the prompt.
      for (const c of t.checks) for (const a of c.actions) if (a.target?.startsWith('#')) expect(t.prompt, `${t.id}: ${a.target}`).toContain(`"${a.target.slice(1)}"`)
    }
  })
})
