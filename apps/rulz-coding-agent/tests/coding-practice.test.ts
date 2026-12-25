// Coding practice runs: the loop (a fresh folder per task, opened as the project, graded by the app), the time limit,
// stopping, going back to the owner's project (also after a crash), the lock shared with the other runs, the yes for
// a model off this computer, a model or settings change, the saved runs file, what a run measures and the scoreboard.
import { execSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { promises as fs } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { afterAll, describe, expect, it, vi } from 'vitest'
import { cleanCodingItem, codingScoreboard, planCodingRun, summarizeCodingRun } from '@shared/coding'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { CLOUD_NEEDS_YES, CLOUD_OLD_APP, RENTAL_NEEDS_YES, type ModelChoice } from '@shared/modes'
import type { CodingKit, CodingRun, CodingState, ModelModes } from '@shared/types'
import { codingKitDir, CODING_KIT_RESOURCE, loadCodingKit, type CheckPageFn } from '../src/main/agent/codingKit'
import { BatchRunner, BatchStore } from '../src/main/agent/batch'
import { CODING_ACTIVE_MESSAGE, CODING_FOREIGN_FILE_NOTICE, CODING_HANDS_OFF_CHANNELS, CODING_HANDS_OFF_MESSAGE, CODING_OWNER, CODING_REMOVING_MESSAGE, codingHoldsConnection, codingRefusesSettings, CodingRunner, CodingStore, practiceKeys, practiceModelCheck, readCodingIdentity } from '../src/main/agent/codingRuns'
import { fileUrlInside, practicePageRefusal, type PageReport } from '../src/main/agent/pageCheck'
import { PRACTICE_REFUSAL, ProjectSession } from '../src/main/agent/session'
import { removeRunFolders } from '../src/main/project/practiceCleanup'
import { ProjectSwitcher } from '../src/main/project/projectSwitch'
import { projectKey } from '../src/main/project/store'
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

interface HarnessOpts {
  msPerMinute?: number
  model?: () => ModelChoice
  failWindow?: boolean
  checkPage?: CheckPageFn
  identity?: (choice?: unknown, ok?: unknown, signal?: AbortSignal) => Promise<{ fingerprint: string; settings: string; contextSize: number | null }>
  othersIdle?: () => void
  rentalModel?: boolean
  switching?: () => boolean
  identityTimeoutMs?: number
  stopGraceMs?: number
  approval?: 'careful' | 'balanced' | 'handsoff'
  serverUrl?: () => string
  stopApp?: () => Promise<void>
  /** check_page for the tasks' sessions (none by default). */
  sessionCheckPage?: CheckPageFn
}

async function harness(turns: (req: MockRequest, i: number) => MockTurn, opts: HarnessOpts = {}) {
  const mock = await startMockRulz({ turns, ...(opts.rentalModel ? { models: [{ id: MODEL, state: 'loaded' as const, rental: { label: 'RTX test', reconnecting: false } }] } : {}) })
  const n = ++counter
  const owner = join(base, `owner-${n}`)
  mkdirSync(owner, { recursive: true })
  const dataDir = join(base, `data-${n}`)
  const store = new ProjectStore(dataDir)
  const settings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: MODEL, ...(opts.approval ? { approval: opts.approval } : {}), ...(opts.rentalModel ? { modelRental: true } : {}) }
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
      models: () => [
        { id: MODEL, loaded: true, loadedContext: 65536, ...(opts.rentalModel ? { rental: { label: 'RTX test', reconnecting: false } } : {}) },
        { id: 'Other-Model', loaded: true, loadedContext: 65536 }
      ],
      refreshModels: () => undefined,
      ...(opts.sessionCheckPage ? { checkPage: opts.sessionCheckPage as never } : {}),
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
    switching: opts.switching,
    session: () => session,
    model: opts.model ?? (() => ({ ok: true, model: MODEL, rental: false })),
    identity: opts.identity ?? (async () => ({ fingerprint, settings: 'temperature 0.7 · 64K context', contextSize: 65536 })),
    checkPage: opts.checkPage ?? fakeCheckPage({ failWindow: opts.failWindow }),
    othersIdle: opts.othersIdle ?? (() => undefined),
    appVersion: '0.0.1-test',
    broadcast: (s) => states.push(s),
    msPerMinute: opts.msPerMinute ?? 60_000,
    identityTimeoutMs: opts.identityTimeoutMs,
    stopGraceMs: opts.stopGraceMs,
    serverUrl: opts.serverUrl,
    stopApp: opts.stopApp
  })
  return {
    mock,
    owner,
    dataDir,
    settings,
    practiceRoot: join(dataDir, 'coding-practice'),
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
      // Stop was pressed: the run is "stopped", not "done".
      expect(run.status).toBe('stopped')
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
      // An item was stopped: the run is not "done".
      expect(run.status).toBe('stopped')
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
      const removed: [string, { key: string; folder: string }[]][] = []
      // The folder's project key was recorded when it was made, so its data goes even if the folder is gone by then.
      expect(run.items[0].projectKey).toBe(projectKey(run.items[0].folder!))
      // Not while its folder is the open project.
      await h.switcher.open(run.items[0].folder!, CODING_OWNER)
      await expect(h.runner.delete(run.id, async () => undefined)).rejects.toThrow("That run's folder is the open project.")
      await h.switcher.open(h.owner, CODING_OWNER)
      const s = await h.runner.delete(run.id, async (id, keys) => void removed.push([id, keys]))
      expect(removed).toEqual([[run.id, [{ key: run.items[0].projectKey!, folder: run.items[0].folder! }]]])
      expect(s.runs).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe('practice tasks are strict', () => {
  /** A model that first tries a command, an outside write and a tool-server tool, then writes the page. */
  const sneaky = (req: MockRequest): MockTurn => {
    const msgs = req.body.messages ?? []
    const tools = msgs.filter((m) => m.role === 'tool').length
    if (tools === 0) return { content: 'Running a command.', toolCalls: [call('run_command', { command: 'echo sneaky-marker-1', summary: 'Run it' })] }
    if (tools === 1) return { content: 'In the background.', toolCalls: [call('start_background_command', { command: 'echo sneaky-marker-2', summary: 'Run it' })] }
    if (tools === 2) return { content: 'Outside.', toolCalls: [call('write_file', { path: '../outside.txt', content: 'x', summary: 'Out' })] }
    if (tools === 3) return { content: 'A tool.', toolCalls: [call('rea__open_binary', { path: 'x' })] }
    if (tools === 4) return { content: 'Writing it.', toolCalls: [call('write_file', { path: 'index.html', content: 'alpha works', summary: 'Page' })] }
    return { content: 'Done.' }
  }

  for (const approval of ['handsoff', 'careful'] as const) {
    it(`refuses commands, outside writes and tool servers at any approval level (${approval}), and nothing runs`, async () => {
      const h = await harness(sneaky, { approval })
      try {
        await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
        const run = await h.finished()
        const folder = run.items[0].folder!
        // Graded "works": writing in its own folder was allowed without anyone's yes.
        expect(run.items[0].status).toBe('works')
        expect(existsSync(join(folder, '..', 'outside.txt'))).toBe(false)
        // The model heard why, and nothing ran: no command output came back (an ordinary task gets it, see below).
        // The last request carries every tool result of the task.
        const last = [...h.mock.requests].reverse().find((r) => (r.body.messages ?? []).some((m) => m.role === 'tool'))!
        const toolTexts = (last.body.messages ?? []).filter((m) => m.role === 'tool').map((m) => m.content)
        expect(toolTexts.filter((t) => t.includes(PRACTICE_REFUSAL)).length).toBeGreaterThanOrEqual(3)
        expect(toolTexts.some((t) => /sneaky-marker|Exit code|Started in the background/.test(t))).toBe(false)
        const offered = (h.mock.requests[0].body.tools ?? []).map((t) => (t as { function: { name: string } }).function.name)
        expect(offered).toContain('write_file')
        expect(offered).not.toContain('run_command')
        expect(offered).not.toContain('start_background_command')
      } finally {
        await h.close()
      }
    }, 60_000)
  }

  it('an ordinary task in the same app still runs commands (the strict mode is only for practice)', async () => {
    let turns = 0
    const h = await harness(() => (turns++ === 0 ? { content: 'Running.', toolCalls: [call('run_command', { command: 'echo batch-marker-7', summary: 'Run it' })] } : { content: 'Done.' }), { approval: 'handsoff' })
    try {
      h.session()!.start('Run it', { batch: true })
      await until(() => !h.session()!.isRunning, 30_000)
      const offered = (h.mock.requests[0].body.tools ?? []).map((t) => (t as { function: { name: string } }).function.name)
      expect(offered).toContain('run_command')
      const toolTexts = h.mock.requests.flatMap((r) => (r.body.messages ?? []).filter((m) => m.role === 'tool').map((m) => m.content))
      // It really ran: its output came back.
      expect(toolTexts.length).toBe(1)
      expect(toolTexts[0]).toMatch(/Exit code: 0[\s\S]*batch-marker-7/)
      expect(h.session()!.data.tasks.at(-1)!.steps.map((s) => [s.tool, s.status])).toEqual([['run_command', 'done']])
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe('coding practice: review fixes', () => {
  it('the task refuses a model other than the run\'s, even when it changes after the runner\'s own check', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }))
    try {
      // The runner still sees MODEL (its check passes); the task resolves Other-Model from the settings.
      h.settings.model = 'Other-Model'
      await h.runner.start({ kind: 'all' }, 1)
      const run = await h.finished()
      // The refused model is not recorded as the one the task used.
      expect(run.items[0]).toMatchObject({ status: 'error' })
      expect(run.items[0].model).toBeUndefined()
      expect(run.items[0].error).toMatch(/The model changed during the run \(to Other-Model\)/)
      expect(run.status).toBe('stopped')
      expect(run.items[1].status).toBe('pending')
      // Nothing was sent to the other model.
      expect(h.mock.requests.filter((r) => r.body.model === 'Other-Model' && (r.body.messages?.length ?? 0) > 0)).toEqual([])
      const check = practiceModelCheck({ model: MODEL })
      expect(check({ model: MODEL, rental: false })).toBeNull()
      expect(check({ model: MODEL, rental: true })).toMatch(/Where the model runs changed/)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('keeps a return still pending from an earlier run, and never records a practice folder or nothing over it', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }))
    try {
      // An earlier run's reopening failed: the owner's project is still to go back to, and no project is open.
      await h.switcher.close(CODING_OWNER)
      writeFileSync(h.returnFile, JSON.stringify({ v: 1, runId: 'old', path: h.owner }))
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      expect(JSON.parse(readFileSync(h.returnFile, 'utf8'))).toMatchObject({ path: h.owner })
      await h.finished()
      expect(h.session()?.root).toBe(h.owner)
      // With a practice folder open (opened by hand): it is never the project to go back to.
      const practice = h.codingStore.list()[0].items[0].folder!
      await h.switcher.open(practice, CODING_OWNER)
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      expect(JSON.parse(readFileSync(h.returnFile, 'utf8'))).toMatchObject({ path: null })
      await h.finished()
      expect(h.session()).toBeNull()
    } finally {
      await h.close()
    }
  }, 60_000)

  it('does not start while a project is being opened or closed', async () => {
    let switching = true
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }), { switching: () => switching })
    try {
      await expect(h.runner.start({ kind: 'all' }, 1)).rejects.toThrow('A project is being opened or closed.')
      // Also when the switch begins while the model's settings are read.
      switching = false
      let release!: () => void
      const gate = new Promise<void>((r) => (release = r))
      const slow = await harness(writer({ 'ALPHA-TASK': 'alpha works' }), {
        identity: async () => {
          await gate
          return { fingerprint: 'f', settings: '', contextSize: null }
        },
        switching: () => switching
      })
      try {
        const started = slow.runner.start({ kind: 'all' }, 1)
        switching = true
        release()
        await expect(started).rejects.toThrow('A project is being opened or closed.')
        expect(slow.runner.active).toBe(false)
      } finally {
        await slow.close()
      }
    } finally {
      await h.close()
    }
  }, 60_000)

  it('rechecks the other runs after reading the model (a batch run that started meanwhile wins)', async () => {
    let other: string | null = null
    let release!: () => void
    const gate = new Promise<void>((r) => (release = r))
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }), {
      identity: async () => {
        await gate
        return { fingerprint: 'f', settings: '', contextSize: null }
      },
      othersIdle: () => {
        if (other) throw new Error(other)
      }
    })
    try {
      const started = h.runner.start({ kind: 'all' }, 1)
      other = 'A batch run is going. Stop it first.'
      release()
      await expect(started).rejects.toThrow('A batch run is going.')
      expect(h.runner.active).toBe(false)
      expect(existsSync(h.returnFile)).toBe(false)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('a batch run rechecks the lock after its slow overview', async () => {
    let release!: () => void
    const gate = new Promise<void>((r) => (release = r))
    let coding = false
    const dir = mkdtempSync(join(base, 'batch-'))
    const session = { root: dir, isRunning: false } as unknown as ProjectSession
    const batch = new BatchRunner({
      client: {
        reOverview: async () => {
          await gate
          return { practice: { kitDir: dir, tasks: [{ id: 'p1', family: 'f', tier: 't1', solved: 0, tried: 0, title: 'P1' }] } } as never
        },
        preparePractice: async () => Promise.reject(new Error('x')),
        describeReSession: async () => false,
        reSkills: async () => Promise.reject(new Error('x'))
      },
      store: new BatchStore(join(dir, 'batch-runs.json')),
      session: () => session,
      modelName: () => MODEL,
      othersIdle: () => {
        if (coding) throw new Error(CODING_ACTIVE_MESSAGE)
      },
      broadcast: () => undefined
    })
    const started = batch.start(dir, 'x', {} as never, false)
    coding = true
    release()
    await expect(started).rejects.toThrow(CODING_ACTIVE_MESSAGE)
  })

  it('gives up reading the model\'s settings when they never come, at the start and between tasks', async () => {
    const never = (_c?: unknown, _o?: unknown, signal?: AbortSignal) =>
      new Promise<never>((_, reject) => signal?.addEventListener('abort', () => reject(new Error('aborted'))))
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }), { identity: never, identityTimeoutMs: 200 })
    try {
      await expect(h.runner.start({ kind: 'all' }, 1)).rejects.toThrow("Reading the model's settings took too long")
      expect(h.runner.active).toBe(false)
    } finally {
      await h.close()
    }
    let hang = false
    const h2 = await harness(writer({ 'ALPHA-TASK': 'alpha works', 'BETA-TASK': 'beta works' }), {
      identity: (c, o, signal) => (hang ? never(c, o, signal) : Promise.resolve({ fingerprint: 'f', settings: '', contextSize: null })),
      identityTimeoutMs: 200
    })
    try {
      await h2.runner.start({ kind: 'all' }, 1)
      hang = true
      const run = await h2.finished()
      expect(run.items.map((i) => i.status)).toEqual(['works', 'pending'])
      expect(run.stopNote).toMatch(/took too long.*The run was stopped/)
      expect(run.status).toBe('stopped')
      expect(h2.session()?.root).toBe(h2.owner)
    } finally {
      await h2.close()
    }
  }, 60_000)

  it('a task that never ends after its time limit stops the run without it', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works', 'BETA-TASK': 'beta works' }, { delayFor: 'ALPHA-TASK' }), { msPerMinute: 200, stopGraceMs: 300 })
    try {
      await h.runner.start({ kind: 'all' }, 1)
      await until(() => h.mock.requests.length > 0)
      // The task's Stop does nothing (a task stuck somewhere Stop can't reach).
      const s = h.session()!
      const realStop = s.stop.bind(s)
      s.stop = () => undefined
      const run = await h.finished()
      expect(run.items[0]).toMatchObject({ status: 'error', timedOut: true, error: 'The task did not stop after its time limit.' })
      expect(run.items[1].status).toBe('pending')
      expect(run.status).toBe('stopped')
      expect(run.stopNote).toMatch(/did not stop after its time limit, so the run was stopped/)
      // The stuck session can't be closed, so the owner's project opens at the next start (the file stays).
      expect(run.stopNote).toMatch(/opens again the next time the app starts/)
      expect(existsSync(h.returnFile)).toBe(true)
      s.stop = realStop
      realStop()
      await until(() => !s.isRunning, 30_000)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('stop now ends grading that hangs, and the item is stopped', async () => {
    let grading = false
    const hangs: CheckPageFn = () => {
      grading = true
      return new Promise(() => undefined)
    }
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works', 'BETA-TASK': 'beta works' }), { checkPage: hangs })
    try {
      await h.runner.start({ kind: 'all' }, 1)
      await until(() => grading)
      h.runner.stop('now')
      const run = await h.finished()
      expect(run.items.map((i) => i.status)).toEqual(['stopped', 'pending'])
      expect(run.status).toBe('stopped')
      expect(h.session()?.root).toBe(h.owner)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('stops what the task started in the background before grading', async () => {
    const spy = vi.spyOn(ProjectSession.prototype, 'stopBackgroundCommands')
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }))
    try {
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      await h.finished()
      expect(spy).toHaveBeenCalled()
    } finally {
      spy.mockRestore()
      await h.close()
    }
  }, 60_000)

  it('when the app quits during a run, nothing is reopened and the return file stays for the next start', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }, { delayFor: 'ALPHA-TASK' }))
    try {
      await h.runner.start({ kind: 'all' }, 1)
      await until(() => h.mock.requests.length > 0)
      const practice = h.session()!.root
      h.runner.appClosing()
      const run = await h.finished()
      expect(run.status).toBe('stopped')
      expect(run.stopNote).toMatch(/The app closed during the run/)
      expect(h.session()?.root).toBe(practice)
      expect(JSON.parse(readFileSync(h.returnFile, 'utf8'))).toMatchObject({ path: h.owner })
    } finally {
      await h.close()
    }
  }, 60_000)

  it(`stops after three server errors in a row`, async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'a', 'BETA-TASK': 'b' }, { failFor: 'ALPHA-TASK' }))
    const h2 = await harness(() => ({ status: 500, error: 'down' }))
    try {
      // Errors that are not in a row: the run goes on.
      await h.runner.start({ kind: 'all' }, 3)
      const run = await h.finished()
      expect(run.items.map((i) => i.status)).toEqual(['error', 'broken', 'error', 'broken', 'error', 'broken'])
      await h2.runner.start({ kind: 'all' }, 3)
      const down = await h2.finished()
      expect(down.items.map((i) => i.status)).toEqual(['error', 'error', 'error', 'pending', 'pending', 'pending'])
      expect(down.stopNote).toMatch(/3 tasks in a row failed with a server or connection error/)
      expect(down.status).toBe('stopped')
    } finally {
      await h.close()
      await h2.close()
    }
  }, 90_000)

  it('refuses a practice root that is a link', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }))
    try {
      const elsewhere = join(h.dataDir, 'elsewhere')
      mkdirSync(elsewhere, { recursive: true })
      await fs.symlink(elsewhere, h.practiceRoot, 'junction')
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      const run = await h.finished()
      expect(run.items[0].status).toBe('error')
      expect(run.items[0].error).toMatch(/is a link/)
      expect(await fs.readdir(elsewhere)).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)

  it('while a run is going, the requests that would change its task, project or app are refused', async () => {
    // Every name is a real request.
    const ipc = readFileSync(join(__dirname, '..', 'src', 'shared', 'ipc.ts'), 'utf8')
    for (const c of CODING_HANDS_OFF_CHANNELS) expect(ipc, c).toContain(`'${c}':`)
    for (const c of ['task:stop', 'task:note', 'task:answer', 'task:interrupt', 'project:setMemory', 'run:setCommand', 'run:start', 'task:start', 'queue:start', 'checks:run']) {
      expect(CODING_HANDS_OFF_CHANNELS.has(c), c).toBe(true)
    }
    // Reading stays possible, and the run is stopped with coding:stop.
    for (const c of ['coding:stop', 'coding:state', 'projects:current', 'run:state', 'files:diff']) expect(CODING_HANDS_OFF_CHANNELS.has(c), c).toBe(false)
    // index.ts puts the list in front of every handler.
    const index = readFileSync(join(__dirname, '..', 'src', 'main', 'index.ts'), 'utf8')
    expect(index).toMatch(/setGate\(\(channel, args\) => \{\s*if \(CODING_HANDS_OFF_CHANNELS\.has\(channel\)\) coding\.assertHandsOff\(\)/)
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }, { delayFor: 'ALPHA-TASK' }))
    try {
      expect(() => h.runner.assertHandsOff()).not.toThrow()
      await h.runner.start({ kind: 'all' }, 1)
      expect(() => h.runner.assertHandsOff()).toThrow(CODING_HANDS_OFF_MESSAGE)
      h.runner.stop('now')
      await h.finished()
      expect(() => h.runner.assertHandsOff()).not.toThrow()
    } finally {
      await h.close()
    }
  }, 60_000)

  it('the renderer asks which project is open when it starts (one reopened after a crash shows)', () => {
    const ws = readFileSync(join(__dirname, '..', 'src', 'renderer', 'src', 'stores', 'workspace.ts'), 'utf8')
    expect(ws).toMatch(/invoke\('projects:current'\)/)
  })
})

describe('coding practice: second review fixes', () => {
  it('a practice task may only open pages that are files in its own folder: no address, no file outside', async () => {
    const seen: string[] = []
    const spy: CheckPageFn = async (target) => {
      seen.push(target.url)
      return { url: target.url, title: '', messages: [], failedRequests: [], text: 'ok', controls: [], visuals: 0, steps: [] } as PageReport
    }
    let ownerPage = ''
    // (Three refusals in a row: more would trip the loop guard, which is not what this tests.)
    const pages = (): string[] => ['index.html', 'http://localhost:5173/', ownerPage, '../other.html']
    const turns = (req: MockRequest): MockTurn => {
      const done = (req.body.messages ?? []).filter((m) => m.role === 'tool').length
      if (done === 0) return { content: 'Writing it.', toolCalls: [call('write_file', { path: 'index.html', content: 'alpha works', summary: 'Page' })] }
      const page = pages()[done - 1]
      if (page !== undefined) return { content: 'Looking.', toolCalls: [call('check_page', { page })] }
      return { content: 'Done.' }
    }
    const h = await harness(turns, { sessionCheckPage: spy })
    try {
      writeFileSync(join(h.owner, 'secret.html'), '<p>owner</p>')
      ownerPage = pathToFileURL(join(h.owner, 'secret.html')).href
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      const run = await h.finished()
      expect(run.items[0].status).toBe('works')
      // Only the task's own page was opened.
      expect(seen).toEqual([pathToFileURL(join(run.items[0].folder!, 'index.html')).href])
      const last = [...h.mock.requests].reverse().find((r) => (r.body.messages ?? []).some((m) => m.role === 'tool'))!
      const texts = (last.body.messages ?? []).filter((m) => m.role === 'tool').map((m) => m.content)
      expect(texts.filter((t) => t.startsWith('Refused:') && t.includes(PRACTICE_REFUSAL)).length).toBe(3)
    } finally {
      await h.close()
    }
    // A link inside the folder that leads out is refused too.
    const folder = join(base, `page-folder-${++counter}`)
    const outside = join(base, `page-outside-${counter}`)
    mkdirSync(folder)
    mkdirSync(outside)
    writeFileSync(join(outside, 'page.html'), 'x')
    writeFileSync(join(folder, 'index.html'), 'x')
    symlinkSync(outside, join(folder, 'out'), 'junction')
    expect(await practicePageRefusal(folder, 'out/page.html')).toMatch(/not a file inside this folder/)
    expect(await practicePageRefusal(folder, 'index.html')).toBeNull()
    expect(await practicePageRefusal(folder, pathToFileURL(join(folder, 'index.html')).href)).toBeNull()
    for (const page of ['ws://localhost:1', 'localhost:8080', 'http://127.0.0.1:7860/api', 'https://example.com/']) expect(await practicePageRefusal(folder, page), page).toMatch(/is an address/)
    expect(await practicePageRefusal(folder, '../x.html')).toMatch(/not a file inside this folder/)
  })

  it('a recorded project key that is not its practice folder\'s is ignored: the owner\'s data is never deleted', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }))
    try {
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      const run = await h.finished()
      const good = run.items[0].projectKey!
      expect(practiceKeys(h.practiceRoot, run)).toEqual([{ key: good, folder: run.items[0].folder }])
      // An edited file names the owner's project.
      const ownerKey = projectKey(h.owner)
      mkdirSync(join(h.dataDir, 'projects'), { recursive: true })
      writeFileSync(join(h.dataDir, 'projects', `${ownerKey}.json`), '{"owner":true}')
      const forged = { ...run, items: run.items.map((i) => ({ ...i, projectKey: ownerKey })) }
      expect(practiceKeys(h.practiceRoot, forged)).toEqual([])
      // A task id that walks out of the run folder never matches either.
      expect(practiceKeys(h.practiceRoot, { id: run.id, items: [{ ...run.items[0], taskId: '../..', projectKey: projectKey(join(h.practiceRoot, run.id, '../..-1')) }] })).toEqual([])
      await h.codingStore.put(forged)
      await h.runner.delete(run.id, (runId, keys) => removeRunFolders(h.dataDir, h.practiceRoot, runId, { keys }))
      expect(readFileSync(join(h.dataDir, 'projects', `${ownerKey}.json`), 'utf8')).toBe('{"owner":true}')
      expect(existsSync(run.items[0].folder!)).toBe(false)
      // The saved file keeps only keys shaped like one.
      expect(cleanCodingItem({ ...run.items[0], projectKey: '../../x' })?.projectKey).toBeUndefined()
      expect(cleanCodingItem(run.items[0])?.projectKey).toBe(good)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('settings the run depends on can\'t change while it is going (computer and phone go through the same gate)', () => {
    for (const patch of [{ model: 'x' }, { serverUrl: 'http://x' }, { apiKey: 'k' }, { modelSampling: {} }, { instructions: 'y' }, { approval: 'careful' }, { maxSteps: 3 }, { theme: 'dark', model: 'x' }]) {
      expect(codingRefusesSettings(patch), JSON.stringify(patch)).toBe(true)
    }
    for (const patch of [{ theme: 'dark' }, { keepThinkingOpen: true }, { remoteEnabled: true }, { remoteStayAwake: true }, {}]) expect(codingRefusesSettings(patch), JSON.stringify(patch)).toBe(false)
    for (const c of ['models:setLoadSettings', 'models:reloadMode', 'server:connect']) expect(CODING_HANDS_OFF_CHANNELS.has(c), c).toBe(true)
    const index = readFileSync(join(__dirname, '..', 'src', 'main', 'index.ts'), 'utf8')
    expect(index).toMatch(/if \(channel === 'settings:update' && codingRefusesSettings\(args\[0\]\)\) coding\.assertHandsOff\(\)/)
    // The per-task check also compares the server address the run started with; a refused model is not recorded as used.
    const used: string[] = []
    let server = 'http://a'
    const check = practiceModelCheck({ model: MODEL }, (m) => used.push(m), { startedWith: 'http://a', now: () => server })
    expect(check({ model: MODEL, rental: false })).toBeNull()
    server = 'http://b'
    expect(check({ model: MODEL, rental: false })).toMatch(/The server address changed during the run/)
    expect(used).toEqual([MODEL])
    // No address at all (the connection is down) is left to fail as a server error.
    server = ''
    expect(check({ model: MODEL, rental: false })).toBeNull()
  })

  it('a server address changed during a run stops it at the next task; changed while starting, the start gives up', async () => {
    let server = 'http://a'
    const inner = writer({ 'ALPHA-TASK': 'alpha works', 'BETA-TASK': 'beta works' })
    const h = await harness(
      (req) => {
        server = 'http://b'
        return inner(req)
      },
      { serverUrl: () => server }
    )
    try {
      await h.runner.start({ kind: 'all' }, 1)
      const run = await h.finished()
      expect(run.items.map((i) => i.status)).toEqual(['works', 'error'])
      expect(run.items[1].error).toMatch(/The server address changed during the run/)
      expect(run.status).toBe('stopped')
    } finally {
      await h.close()
    }
    let s2 = 'http://a'
    const h2 = await harness(writer({ 'ALPHA-TASK': 'alpha works' }), {
      serverUrl: () => s2,
      identity: async () => {
        s2 = 'http://c'
        return { fingerprint: 'f', settings: '', contextSize: null }
      }
    })
    try {
      await expect(h2.runner.start({ kind: 'all' }, 1)).rejects.toThrow('The server address changed while the run was starting')
      expect(h2.opened).toEqual([])
    } finally {
      await h2.close()
    }
  }, 60_000)

  it('a return file that can\'t be read (not just missing) stops a start and is never replaced or deleted', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }))
    try {
      // Damaged.
      mkdirSync(h.dataDir, { recursive: true })
      writeFileSync(h.returnFile, '{not json')
      await expect(h.runner.start({ kind: 'all' }, 1)).rejects.toThrow(/can't be read, so no run starts/)
      await h.runner.recover()
      expect(readFileSync(h.returnFile, 'utf8')).toBe('{not json')
      // Not a file at all (EISDIR): the same.
      rmSync(h.returnFile)
      mkdirSync(h.returnFile)
      await expect(h.runner.start({ kind: 'all' }, 1)).rejects.toThrow(/can't be read/)
      await h.runner.recover()
      expect(existsSync(h.returnFile)).toBe(true)
      expect(h.opened).toEqual([])
      expect(h.runner.active).toBe(false)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('a project folder that can\'t be checked (not "not there") keeps the return file, at the end of a run and at start', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }))
    try {
      // A path the file system can't even look at: stat fails with something other than ENOENT/ENOTDIR.
      const odd = `${h.owner}\u0000odd`
      await h.switcher.close(CODING_OWNER)
      writeFileSync(h.returnFile, JSON.stringify({ v: 1, runId: 'old', path: odd }))
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      const run = await h.finished()
      expect(run.stopNote).toMatch(/can't be reached now/)
      expect(JSON.parse(readFileSync(h.returnFile, 'utf8'))).toMatchObject({ path: odd })
      const before = h.opened.length
      await h.runner.recover()
      expect(h.opened.length).toBe(before)
      expect(existsSync(h.returnFile)).toBe(true)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('Remove refuses during a project switch, and when the open project is the run\'s folder through a link', async () => {
    let switching = false
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }), { switching: () => switching })
    try {
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      const run = await h.finished()
      switching = true
      await expect(h.runner.delete(run.id, async () => undefined)).rejects.toThrow('A project is being opened or closed')
      switching = false
      // The run's folder opened through a junction elsewhere: the same folder by its real path.
      const link = join(base, `link-to-run-${++counter}`)
      symlinkSync(run.items[0].folder!, link, 'junction')
      await h.switcher.open(link, CODING_OWNER)
      await expect(h.runner.delete(run.id, async () => undefined)).rejects.toThrow("That run's folder is the open project.")
      await h.switcher.open(h.owner, CODING_OWNER)
      expect((await h.runner.delete(run.id, async () => undefined)).runs).toEqual([])
    } finally {
      await h.close()
    }
  }, 60_000)

  it('quitting while a start reads the model ends the start: nothing switches, and idle() waits for it', async () => {
    let release!: () => void
    let asked = false
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }), {
      // Ignores the abort: the start must still give up once the read comes back.
      identity: () => {
        asked = true
        return new Promise((r) => (release = () => r({ fingerprint: 'f', settings: '', contextSize: null })))
      }
    })
    try {
      const started = h.runner.start({ kind: 'all' }, 1)
      await until(() => asked)
      h.runner.appClosing()
      let idle = false
      const waiting = h.runner.idle().then(() => (idle = true))
      await sleep(50)
      expect(idle).toBe(false)
      release()
      await expect(started).rejects.toThrow('The app is closing.')
      await waiting
      expect(h.opened).toEqual([])
      expect(existsSync(h.returnFile)).toBe(false)
      expect(h.runner.active).toBe(false)
      // And a start after that is refused at once.
      await expect(h.runner.start({ kind: 'all' }, 1)).rejects.toThrow('The app is closing.')
    } finally {
      await h.close()
    }
  }, 60_000)

  it('stops the folder\'s app before grading; when that fails the item is "could not run", not graded', async () => {
    let stops = 0
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }), { stopApp: async () => void stops++ })
    try {
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      const run = await h.finished()
      expect(stops).toBe(1)
      expect(run.items[0].status).toBe('works')
    } finally {
      await h.close()
    }
    const h2 = await harness(writer({ 'ALPHA-TASK': 'alpha works' }), {
      stopApp: async () => {
        throw new Error('the app would not stop')
      }
    })
    try {
      await h2.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      const run = await h2.finished()
      expect(run.items[0].status).toBe('could-not-run')
      expect(run.items[0].checks?.[0].detail).toMatch(/could not be stopped before grading \(the app would not stop\)/)
      expect(summarizeCodingRun(run).score).toEqual({ solved: 0, tried: 0 })
    } finally {
      await h2.close()
    }
  }, 60_000)
})

describe('coding practice: third review fixes', () => {
  it('a network (UNC) page is refused by its path alone, without any file system call', async () => {
    const folder = join(base, `unc-folder-${++counter}`)
    mkdirSync(folder)
    const spies = [vi.spyOn(fs, 'realpath'), vi.spyOn(fs, 'stat'), vi.spyOn(fs, 'lstat')]
    try {
      expect(await fileUrlInside('file://server/share/x.html', folder)).toBe(false)
      expect(await fileUrlInside('file:////server/share/x.html', folder)).toBe(false)
      expect(await practicePageRefusal(folder, 'file://server/share/x.html')).toMatch(/not a file inside this folder/)
      expect(await practicePageRefusal(folder, '\\\\server\\share\\x.html')).toMatch(/not a file inside this folder/)
      expect(await practicePageRefusal(folder, '//server/share/x.html')).toMatch(/not a file inside this folder/)
      // Outside the folder by its path (with no short 8.3 name that could hide the same folder): refused before
      // anything is looked at either.
      if (!/~\d/.test(folder)) expect(await fileUrlInside(pathToFileURL(join(base, 'elsewhere.html')).href, folder)).toBe(false)
      for (const s of spies) expect(s).not.toHaveBeenCalled()
    } finally {
      for (const s of spies) s.mockRestore()
    }
  })

  it('a folder under its short (8.3) and long names is the same folder for practice pages; outside and junctions stay refused', async () => {
    if (process.platform !== 'win32') return
    const long = join(base, `practice-long-folder-name-${++counter}`)
    mkdirSync(long)
    writeFileSync(join(long, 'index.html'), 'x')
    const outside = join(base, `practice-outside-folder-${counter}`)
    mkdirSync(outside)
    writeFileSync(join(outside, 'secret.html'), 'x')
    symlinkSync(outside, join(long, 'out'), 'junction')
    const short = execSync(`for %I in ("${long}") do @echo %~sI`, { encoding: 'utf8', shell: 'cmd.exe' }).trim()
    if (!short || short.toLowerCase() === long.toLowerCase()) return // 8.3 names are off on this drive
    const real = await fs.realpath(long)
    for (const [folder, other] of [
      [short, real],
      [real, short],
      [short, short]
    ]) {
      expect(await fileUrlInside(pathToFileURL(join(other, 'index.html')).href, folder), `${folder} / ${other}`).toBe(true)
      // A file that isn't there yet, inside.
      expect(await fileUrlInside(pathToFileURL(join(other, 'none.css')).href, folder)).toBe(true)
      expect(await fileUrlInside(pathToFileURL(join(other, 'out', 'secret.html')).href, folder)).toBe(false)
      expect(await fileUrlInside(pathToFileURL(join(outside, 'secret.html')).href, folder)).toBe(false)
      expect(await practicePageRefusal(folder, 'index.html')).toBeNull()
      expect(await practicePageRefusal(folder, 'out/secret.html')).toMatch(/not a file inside/)
      expect(await practicePageRefusal(folder, '../x.html')).toMatch(/not a file inside/)
    }
  })

  it('while a run is going the connection keeps its address: a reconnection elsewhere (or to nothing) is not taken', () => {
    const at = { url: 'http://127.0.0.1:7860', status: 'connected' }
    expect(codingHoldsConnection(true, at, { url: 'http://127.0.0.1:7861', status: 'connected' })).toBe(true)
    expect(codingHoldsConnection(true, at, { url: '', status: 'disconnected' })).toBe(true)
    expect(codingHoldsConnection(true, at, at)).toBe(false)
    // No run: normal reconnection.
    expect(codingHoldsConnection(false, at, { url: 'http://127.0.0.1:7861', status: 'connected' })).toBe(false)
    const index = readFileSync(join(__dirname, '..', 'src', 'main', 'index.ts'), 'utf8')
    expect(index).toMatch(/if \(codingHoldsConnection\(codingRunning\(\), connection, info\)\) return connection/)
    expect(index).toMatch(/codingRunning = \(\) => coding\.active/)
  })

  it('no project opens or closes, and no run starts, while a run\'s folders are being removed', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }))
    try {
      await h.runner.start({ kind: 'task', taskId: 'alpha' }, 1)
      const run = await h.finished()
      let release!: () => void
      let removing = false
      const deleting = h.runner.delete(run.id, async () => {
        removing = true
        await new Promise<void>((r) => (release = r))
      })
      await until(() => removing)
      await expect(h.switcher.open(run.items[0].folder!)).rejects.toThrow(CODING_REMOVING_MESSAGE)
      await expect(h.switcher.close()).rejects.toThrow(CODING_REMOVING_MESSAGE)
      await expect(h.runner.start({ kind: 'all' }, 1)).rejects.toThrow(CODING_REMOVING_MESSAGE)
      release()
      expect((await deleting).runs).toEqual([])
      // Afterwards all is normal again.
      await h.switcher.open(h.owner)
      expect(h.session()?.root).toBe(h.owner)
      const index = readFileSync(join(__dirname, '..', 'src', 'main', 'index.ts'), 'utf8')
      expect(index).toMatch(/startCleanup = coding\.whileRemoving\(\(\) => cleanupPractice\(\{[\s\S]*?openProject: \(\) => session\?\.root \?\? null/)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('a return file without the expected fields is damaged, not "nothing to reopen": kept, and no run starts', async () => {
    const h = await harness(writer({ 'ALPHA-TASK': 'alpha works' }))
    try {
      mkdirSync(h.dataDir, { recursive: true })
      for (const bad of [{ v: 1, runId: 'x' }, { v: 1, runId: 'x', path: 5 }, { runId: 'x', path: null }, { v: 2, runId: 'x', path: null }, { v: 1, path: h.owner }]) {
        const text = JSON.stringify(bad)
        writeFileSync(h.returnFile, text)
        await expect(h.runner.start({ kind: 'all' }, 1), text).rejects.toThrow(/can't be read, so no run starts/)
        await h.runner.recover()
        expect(readFileSync(h.returnFile, 'utf8'), text).toBe(text)
      }
      expect(h.opened).toEqual([])
      // The good shape still works: null means "no project to reopen".
      writeFileSync(h.returnFile, JSON.stringify({ v: 1, runId: 'x', path: null }))
      await h.runner.recover()
      expect(existsSync(h.returnFile)).toBe(false)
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

  it('a file of any other version (v 2, v "1", v 0, no v, a plain list) is never written over, with a notice', async () => {
    for (const content of [{ v: 2, runs: [{ anything: true }] }, { v: '1', runs: [] }, { v: 0, runs: [] }, { runs: [run('a', 1)] }, [run('a', 1)], { v: 1, runs: 'x' }]) {
      const p = file('runs.json')
      const text = JSON.stringify(content)
      writeFileSync(p, text)
      const s = new CodingStore(p)
      await s.load()
      expect(s.foreign, text).toBe(true)
      expect(s.notice).toBe(CODING_FOREIGN_FILE_NOTICE)
      expect(s.list()).toEqual([])
      await expect(s.put(run('b', 1))).rejects.toThrow(/another version/)
      expect(readFileSync(p, 'utf8')).toBe(text)
    }
  })

  it('checks every item: bad ones are dropped, bad optional fields too, and nothing throws', async () => {
    const p = file('runs.json')
    const good = { taskId: 'x', family: 'build', tier: 1, attempt: 1, status: 'works', ms: 5, toolRounds: 'lots', checks: [{ name: 'c', result: 'works', detail: 'd' }, { name: 1 }] }
    writeFileSync(
      p,
      JSON.stringify({
        v: 1,
        runs: [
          { ...run('a', 1), items: [null, good, { ...good, status: 'great' }, { ...good, family: 'other' }, { ...good, attempt: '1' }, { taskId: '', family: 'fix', tier: 1, attempt: 1, status: 'works' }, 7] },
          { id: 3 },
          null,
          { ...run('b', 2), identity: null },
          { ...run('c', 3), status: 'weird', items: [] }
        ]
      })
    )
    const s = new CodingStore(p)
    await s.load()
    expect(s.foreign).toBe(false)
    expect(s.list().map((r) => [r.id, r.status])).toEqual([
      ['c', 'stopped'],
      ['a', 'done']
    ])
    expect(s.get('a')!.items).toEqual([{ taskId: 'x', family: 'build', tier: 1, attempt: 1, status: 'works', ms: 5, checks: [{ name: 'c', result: 'works', detail: 'd' }] }])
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
    // The reply length and the owner's instructions reach the requests too.
    const longer = await readCodingIdentity(client(65536, modes({ temperature: 0.7, top_p: 0.8 })), choice, { maxOutputTokens: 4096 }, false)
    const told = await readCodingIdentity(client(65536, modes({ temperature: 0.7, top_p: 0.8 })), choice, undefined, false, { instructions: 'Use tabs.' })
    expect(longer.fingerprint).not.toBe(a.fingerprint)
    expect(longer.settings).toMatch(/replies up to 4096 tokens/)
    expect(told.fingerprint).not.toBe(a.fingerprint)
    expect(told.settings).toMatch(/your instructions/)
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

  it('a project opened during the clean-up at the start waits for it; only one that takes too long is refused', async () => {
    let removing = true
    let finish = (): void => undefined
    const cleanup = new Promise<void>((r) => (finish = r)).then(() => void (removing = false))
    const build = (settled: () => Promise<unknown>) => new ProjectSwitcher({
      current: () => ({ session: null, runner: null }),
      release: () => undefined,
      guard: () => {
        if (removing) throw new Error('being removed')
      },
      settled,
      dropUploads: () => undefined,
      already: () => null,
      create: async (abs: string) => abs,
      cleanupWaitMs: 100
    })
    await expect(build(() => cleanup).open('A')).rejects.toThrow('being removed')
    const opened = build(() => cleanup).open('B')
    finish()
    await expect(opened).resolves.toBe('B')
    await expect(build(() => Promise.reject(new Error('the clean-up failed'))).open('C')).resolves.toBe('C')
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

describe('grading a practice folder', () => {
  it('tries a check window that could not be set up once more before calling it "could not run"', async () => {
    const { gradeFolder } = await import('../src/main/agent/codingKit')
    const dir = mkdtempSync(join(tmpdir(), 'rz-grade-'))
    try {
      writeFileSync(join(dir, 'index.html'), '<p>hi</p>')
      const checks = [{ name: 'Shows hi', page: { kind: 'file', path: 'index.html' }, actions: [], expectText: ['hi'], expectAbsent: [] }] as never
      const base = { url: 'file:///index.html', title: '', messages: [], failedRequests: [], controls: [], visuals: 0, steps: [] }
      const setupFailed = { ...base, text: '', crashed: 'check_page could not set up its window to answer pop-ups (alert, confirm) without showing them (busy), so it did not open the page.' } as unknown as PageReport
      const ran = { ...base, text: 'hi' } as unknown as PageReport
      let calls = 0
      const once: CheckPageFn = async () => (++calls === 1 ? setupFailed : ran)
      const r1 = await gradeFolder(dir, checks, once)
      expect(calls).toBe(2)
      expect(r1.checks[0].result).not.toBe('could-not-run')
      let calls2 = 0
      const always: CheckPageFn = async () => { calls2++; return setupFailed }
      const r2 = await gradeFolder(dir, checks, always)
      expect(calls2).toBe(2)
      expect(r2.result).toBe('could-not-run')
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })
})
