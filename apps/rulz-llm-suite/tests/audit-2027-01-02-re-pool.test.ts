// The practice pool when a run is resumed, stopped early, or loses its kit.
import { mkdirSync, mkdtempSync, promises as fsp, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { DEFAULT_BATCH_OPTIONS, summarize, type BatchRun } from '@shared/batch'
import type { BatchStartRequest } from '@shared/ipc'
import { DEFAULT_BATCH_TARGET } from '@shared/remote'
import type { Conversation } from '@shared/types'
import { KitUnavailableError, preparePractice } from '../src/main/re/practice'
import { PracticePool, type PoolDeps } from '../src/main/re/pool'
import type { SessionResult, SessionSpec } from '../src/main/re/session'

const request = (tasks: number, lanes = 1): BatchStartRequest => ({
  tasks: Array.from({ length: tasks }, (_, i) => ({ id: `t${i + 1}`, family: 'xor', tier: 'easy', binary: 'a.exe', prompt: 'Solve {exe}', set: 'original' })),
  options: DEFAULT_BATCH_OPTIONS,
  label: 'test',
  kitDir: 'kit',
  modelId: 'm/model.gguf',
  solved: [],
  target: { ...DEFAULT_BATCH_TARGET, hosts: [{ kind: 'local' }], sessionsPerHost: lanes, contextPerSession: lanes > 1 ? 65536 : null }
})

const conversation = (id: string, taskId: string): Conversation =>
  ({ id, messages: [], re: { target: 't', goal: 'g', collect: true, outcome: 'solved', autoGraded: true, practice: { taskId, family: 'xor', tier: 'easy' } } }) as unknown as Conversation

/** A pool over fakes. `hang` names tasks whose session runs until it is stopped. */
function make(hang: string[] = []) {
  const stored = new Map<string, BatchRun>()
  const specs: SessionSpec[] = []
  const settings = { re: { maxToolRounds: 80, collect: true, kitDir: 'kit' } }
  let n = 0
  const deps: PoolDeps = {
    now: () => 1_000_000,
    sleep: () => new Promise((r) => setImmediate(r)),
    uid: () => `u${++n}`,
    store: { save: async (run) => void stored.set(run.id, structuredClone(run)), get: async (id) => stored.get(id) },
    conversations: { own: () => undefined, release: () => undefined, savePool: async (c) => ({ id: c.id }) as never, get: async () => null },
    events: { batchChanged: () => undefined, poolChats: () => undefined, chatLive: () => undefined, conversationSaved: () => undefined },
    busy: () => null,
    prepareHosts: async () => [{ instanceId: 'i', hostLabel: 'This PC', dollarsPerHour: 0, modelName: 'model', contextLength: 131072, adapters: undefined }],
    useHost: () => () => undefined,
    servers: () => [],
    openScope: () => ({ beginTask: () => undefined, callTool: async () => ({ text: '', isError: false }), close: async () => undefined }),
    settings: () => settings as never,
    chat: { start: async () => undefined, abort: () => undefined, releaseTurn: () => undefined },
    instance: () => ({ hasVision: false }),
    instanceState: () => 'ready',
    prepare: async (_kit, taskId) => ({ target: taskId, prompt: 'p', family: 'xor', tier: 'easy' }),
    grade: async () => ({ answer: '42', passed: true, expected: '42' }),
    onEnded: () => undefined,
    staggerMs: 0,
    runSession: async (_d, spec): Promise<SessionResult> => {
      specs.push(spec)
      const taskId = spec.practice.taskId
      const base = { conversation: conversation(spec.conversationId, taskId), timedOut: false, lost: false, replyAt: 1_000_000 }
      if (!hang.includes(taskId)) return { ...base, end: 'done', aborted: null }
      await new Promise<void>((r) => spec.signal.addEventListener('abort', () => r()))
      return { ...base, end: 'stopped', aborted: spec.signal.reason as 'stopNow' | 'skip' }
    }
  }
  return { pool: new PracticePool(deps), deps, stored, specs, settings }
}

const until = async (test: () => boolean): Promise<void> => {
  for (let i = 0; !test(); i++) {
    if (i > 1000) throw new Error('timed out waiting')
    await new Promise((r) => setTimeout(r, 2))
  }
}

describe('a batch run', () => {
  it('gives every task the tool round limit the run recorded, also after the setting changed', async () => {
    const hang = ['t2']
    const m = make(hang)
    const run = await m.pool.start(request(3))
    await until(() => m.specs.length === 2)
    m.pool.stop('now')
    await m.pool.whenIdle()
    m.settings.re.maxToolRounds = 10
    hang.length = 0
    await m.pool.resume(run.id, request(1).target!)
    await m.pool.whenIdle()
    expect(m.pool.lastRun!.maxToolRounds).toBe(80)
    expect(m.specs.map((s) => s.maxToolRounds)).toEqual([80, 80, 80, 80])
  })

  /** The pool with the real distance between lanes, whose waits never end by themselves. */
  const slowLanes = (hang: string[] = []) => {
    const m = make(hang)
    m.deps.staggerMs = undefined
    m.deps.sleep = (ms) => (ms >= 3000 ? new Promise<void>(() => undefined) : new Promise((r) => setImmediate(r)))
    return m
  }
  const ended = (pool: PracticePool): Promise<unknown> => Promise.race([pool.whenIdle().then(() => 'ended'), new Promise((r) => setTimeout(() => r('still running'), 1000))])

  it('stops at once although most of its lanes have not started', async () => {
    const m = slowLanes(['t1'])
    await m.pool.start(request(20, 8))
    await until(() => m.specs.length === 1)
    m.pool.stop('now')
    expect(await ended(m.pool)).toBe('ended')
    expect(m.pool.lastRun!.items.every((i) => i.status === 'pending')).toBe(true)
  })

  it('ends with its last task, not with the start of its last lane', async () => {
    const m = slowLanes()
    await m.pool.start(request(2, 8))
    expect(await ended(m.pool)).toBe('ended')
    expect(m.pool.lastRun!.status).toBe('done')
  })

  it('stops with its tasks untouched when the kit cannot be read, and goes on once it is back', async () => {
    const m = make()
    const fine = m.deps.prepare
    let n = 0
    // The real reader on a folder that is not there, as with a drive that was unplugged.
    m.deps.prepare = async (kit, id) => (++n > 1 ? preparePractice('/no/such/kit', '/no/such/work', id).then(() => fine(kit, id)) : fine(kit, id))
    const run = await m.pool.start(request(50))
    await m.pool.whenIdle()
    const s = summarize(m.pool.lastRun!)
    expect(s.counts.error).toBe(0)
    expect(s.finished).toBe(1)
    expect(m.pool.lastRun).toMatchObject({ status: 'stopped', stopReason: expect.stringContaining('cannot be read') })
    m.deps.prepare = fine
    await m.pool.resume(run.id, request(1).target!)
    await m.pool.whenIdle()
    expect(m.pool.lastRun!.status).toBe('done')
  })

  it('still counts one task that cannot be prepared as an error and goes on', async () => {
    const m = make()
    const fine = m.deps.prepare
    m.deps.prepare = async (kit, id) => {
      if (id === 't2') throw new Error('its binary is missing')
      return fine(kit, id)
    }
    await m.pool.start(request(3))
    await m.pool.whenIdle()
    expect(m.pool.lastRun!.items.map((i) => i.status)).toEqual(['solved', 'error', 'solved'])
  })
})

it('a practice kit that another program holds for a moment is read again, and one that is gone fails at once', async () => {
  const kit = mkdtempSync(join(tmpdir(), 'rulz-kit-'))
  try {
    mkdirSync(join(kit, 'build', 'bin', 't1'), { recursive: true })
    writeFileSync(join(kit, 'build', 'bin', 't1', 't1.exe'), 'MZ')
    writeFileSync(join(kit, 'build', 'tasks.jsonl'), JSON.stringify({ id: 't1', binary: 't1.exe', prompt: 'Open {exe}', family: 'f', tier: 1 }))
    const real = fsp.readFile
    let held = 1
    vi.spyOn(fsp, 'readFile').mockImplementation(((...a: unknown[]) => (String(a[0]).endsWith('tasks.jsonl') && held-- > 0 ? Promise.reject(Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' })) : (real as (...b: unknown[]) => unknown)(...a))) as never)
    expect((await preparePractice(kit, join(kit, 'work'), 't1')).task.id).toBe('t1')
    held = 100
    await expect(preparePractice(kit, join(kit, 'work'), 't1')).rejects.toThrow(KitUnavailableError)
    expect(held).toBe(97)
    await expect(preparePractice(join(kit, 'gone'), join(kit, 'work'), 't1')).rejects.toThrow(KitUnavailableError)
  } finally {
    vi.restoreAllMocks()
    rmSync(kit, { recursive: true, force: true })
  }
})
