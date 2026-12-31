// The practice pool (src/main/re/pool.ts): lanes over hosts, claiming, stops, losses, cost and saving, with a
// scripted session runner in place of runSession and fakes for everything the pool reaches.
import { describe, expect, it } from 'vitest'
import { cleanBatchOptions, DEFAULT_BATCH_OPTIONS, settleRun, summarize, summarizeByModel, type BatchRun } from '@shared/batch'
import { DEFAULT_BATCH_TARGET, type BatchTarget } from '@shared/remote'
import type { BatchStartRequest } from '@shared/ipc'
import type { Conversation, RePracticeTask } from '@shared/types'
import { LANE_STAGGER_MS, PracticePool, type PoolDeps, type PoolHost, type PoolScope } from '../src/main/re/pool'
import { cleanRun } from '../src/main/re/batches'
import { poolHandlers } from '../src/main/re/poolIpc'
import type { SessionDeps, SessionResult, SessionSpec } from '../src/main/re/session'
import { ModelGate } from '../src/main/modelGate'

const task = (id: string, family = 'xor'): RePracticeTask => ({ id, family, tier: 'easy', binary: `${id}.exe`, prompt: `Solve {exe}`, set: 'original' })
const tasks = (n: number): RePracticeTask[] => Array.from({ length: n }, (_, i) => task(`t${String(i + 1).padStart(2, '0')}`))

const host = (n: number, o: Partial<PoolHost> = {}): PoolHost => ({
  instanceId: `inst-${n}`,
  hostLabel: n === 0 ? 'This PC' : `RTX 4090 (${n})`,
  dollarsPerHour: n === 0 ? 0 : 0.5,
  ...(n === 0 ? {} : { rentalId: n }),
  modelName: 'model',
  contextLength: 131072,
  adapters: undefined,
  ...o
})

const target = (hosts: number[], sessions: number, extra: Partial<BatchTarget> = {}): BatchTarget => ({
  hosts: hosts.map((n) => (n === 0 ? { kind: 'local' as const } : { kind: 'vast' as const, rentalId: n })),
  sessionsPerHost: sessions,
  contextPerSession: sessions > 1 ? 65536 : null,
  stopRentalsAfter: false,
  ...extra
})

const request = (n: number, t: BatchTarget = DEFAULT_BATCH_TARGET, extra: Partial<BatchStartRequest> = {}): BatchStartRequest => ({
  tasks: tasks(n),
  options: DEFAULT_BATCH_OPTIONS,
  label: 'test',
  kitDir: 'C:\\kit',
  modelId: 'm/model.gguf',
  solved: [],
  target: t,
  ...extra
})

type Behavior = 'solved' | 'wrong' | 'lost' | 'hang' | 'error' | 'fatal'

/** The sentence a 'fatal' session of this task ends with. */
const fatalText = (taskId: string): string => `Fatal for ${taskId}: the spending limit is used up.`

const cloudHost = (o: Partial<PoolHost> = {}): PoolHost => host(0, { instanceId: 'cloud-1', hostLabel: 'OpenRouter', dollarsPerHour: 3, cloud: true, ...o })
const cloudTarget = (sessions: number, extra: Partial<BatchTarget> = {}): BatchTarget => ({
  hosts: [{ kind: 'cloud' }],
  sessionsPerHost: sessions,
  contextPerSession: null,
  stopRentalsAfter: false,
  ...extra
})

function convOf(id: string, taskId: string, outcome: 'solved' | 'failed'): Conversation {
  return {
    id,
    messages: [{ id: 'm', role: 'assistant', content: 'ANSWER: 42', createdAt: 0, stats: { promptTokens: 100, predictedTokens: 10 } }],
    re: { target: 't', goal: 'g', collect: true, outcome, autoGraded: true, practice: { taskId, family: 'xor', tier: 'easy', answer: '42', expected: '42' } }
  } as unknown as Conversation
}

interface Setup {
  hosts?: PoolHost[]
  /** Per task id. */
  behave?: (taskId: string, instanceId: string, spec: SessionSpec) => Behavior
  busy?: string | null
  openScope?: (opts: { alone: boolean }) => PoolScope
  prepareHosts?: PoolDeps['prepareHosts']
  states?: Record<string, 'ready' | 'reconnecting' | 'gone'>
  /** Lanes start this far apart; default none (the test for the real stagger passes 'default'). */
  stagger?: 'default'
  /** Each session takes this long (real time) before it ends. */
  delayMs?: number
}

function make(o: Setup = {}) {
  const hosts = o.hosts ?? [host(0)]
  const clock = { t: 1_000_000 }
  const log = {
    runs: [] as { taskId: string; instanceId: string; conversationId: string; modelId?: string | null }[],
    saves: [] as BatchRun[],
    changes: [] as { run: BatchRun; active: boolean; stopping: string | null }[],
    chats: [] as string[][],
    owned: new Set<string>(),
    released: [] as string[],
    ended: [] as { run: BatchRun; rentals: number[]; stopped: boolean }[],
    scopesOpened: 0,
    scopesClosed: 0,
    beginTasks: 0,
    sleeps: [] as number[],
    usedHosts: new Set<string>(),
    maxRunning: 0,
    maxPerHost: new Map<string, number>(),
    warn: [] as string[],
    prepared: [] as { target: BatchTarget; load: unknown; modelId?: string; args?: number; keep?: string[] }[]
  }
  const running = new Map<string, number>()
  const stored = new Map<string, BatchRun>()
  const states = o.states ?? {}
  let n = 0
  const signals = new Map<string, AbortSignal>()
  const deps: PoolDeps = {
    now: () => clock.t,
    sleep: async (ms) => {
      log.sleeps.push(ms)
      await new Promise((r) => setImmediate(r))
    },
    uid: () => `u${++n}`,
    store: {
      save: async (run) => {
        log.saves.push(structuredClone(run))
        stored.set(run.id, structuredClone(run))
      },
      get: async (id) => stored.get(id)
    },
    conversations: {
      own: (id) => void log.owned.add(id),
      release: (id) => {
        log.owned.delete(id)
        log.released.push(id)
      },
      savePool: async (c) => ({ id: c.id }) as never,
      get: async () => null
    },
    events: {
      batchChanged: (run, active, stopping) => void log.changes.push({ run, active, stopping }),
      poolChats: (ids) => void log.chats.push(ids),
      chatLive: () => undefined,
      conversationSaved: () => undefined
    },
    busy: () => o.busy ?? null,
    prepareHosts: async (...args: Parameters<PoolDeps['prepareHosts']>) => {
      const [t, model, load] = args
      log.prepared.push({ target: t, load, modelId: model, args: args.length, keep: args[3] })
      if (o.prepareHosts) return o.prepareHosts(...args)
      return hosts
    },
    useHost: (id) => {
      log.usedHosts.add(id)
      return () => void log.usedHosts.delete(id)
    },
    servers: () => [],
    openScope: (opts) => {
      if (o.openScope) return o.openScope(opts)
      log.scopesOpened++
      return {
        beginTask: () => void log.beginTasks++,
        callTool: async () => ({ text: '', isError: false }),
        close: async () => void log.scopesClosed++
      }
    },
    settings: () => ({ re: { maxToolRounds: 80, collect: true, kitDir: 'C:\\kit' } }) as never,
    chat: { start: async () => undefined, abort: () => undefined, releaseTurn: () => undefined },
    instance: () => ({ hasVision: false }),
    instanceState: (id) => states[id] ?? 'ready',
    prepare: async (_kit, taskId) => ({ target: `C:\\work\\${taskId}.exe`, prompt: `Solve ${taskId}`, family: 'xor', tier: 'easy', source: { set: 'original', fingerprint: '0123456789abcdef' } }),
    grade: async () => ({ answer: '42', passed: true, expected: '42' }),
    onEnded: (run, rentals, stopped) => void log.ended.push({ run, rentals, stopped }),
    warn: (m) => void log.warn.push(m),
    staggerMs: o.stagger === 'default' ? undefined : 0,
    runSession: async (_d: SessionDeps, spec: SessionSpec): Promise<SessionResult> => {
      const taskId = spec.practice.taskId
      log.runs.push({ taskId, instanceId: spec.instanceId, conversationId: spec.conversationId, modelId: spec.modelId })
      signals.set(spec.conversationId, spec.signal)
      running.set(spec.instanceId, (running.get(spec.instanceId) ?? 0) + 1)
      const total = [...running.values()].reduce((a, b) => a + b, 0)
      log.maxRunning = Math.max(log.maxRunning, total)
      log.maxPerHost.set(spec.instanceId, Math.max(log.maxPerHost.get(spec.instanceId) ?? 0, running.get(spec.instanceId)!))
      try {
        const b = o.behave?.(taskId, spec.instanceId, spec) ?? 'solved'
        const base = { timedOut: false, lost: false, aborted: null, replyAt: clock.t }
        if (b === 'hang') {
          await new Promise<void>((resolve) => spec.signal.addEventListener('abort', () => resolve()))
          const reason = spec.signal.reason as 'stopNow' | 'skip'
          return { ...base, conversation: convOf(spec.conversationId, taskId, 'failed'), end: 'stopped', aborted: reason }
        }
        // Let the other lanes run in between.
        await new Promise((r) => setTimeout(r, o.delayMs ?? 0))
        clock.t += 60_000
        if (b === 'fatal') return { ...base, conversation: convOf(spec.conversationId, taskId, 'failed'), end: 'error', fatal: fatalText(taskId) }
        if (b === 'lost') return { ...base, conversation: convOf(spec.conversationId, taskId, 'failed'), end: 'error', lost: true }
        if (b === 'error') throw new Error('boom')
        return { ...base, conversation: convOf(spec.conversationId, taskId, b === 'solved' ? 'solved' : 'failed'), end: 'done' }
      } finally {
        running.set(spec.instanceId, running.get(spec.instanceId)! - 1)
      }
    }
  }
  const pool = new PracticePool(deps)
  const waitFor = async (test: () => boolean, ms = 2000): Promise<void> => {
    const t0 = Date.now()
    while (!test()) {
      if (Date.now() - t0 > ms) throw new Error('timed out waiting')
      await new Promise((r) => setTimeout(r, 2))
    }
  }
  return { pool, deps, log, clock, stored, waitFor, signals, states }
}

const items = (r: BatchRun) => r.items.map((i) => `${i.taskId}:${i.status}`)

describe('PracticePool', () => {
  it('runs one local lane through every task in order, as the old loop did', async () => {
    const t = make({ behave: (id) => (id === 't02' ? 'wrong' : 'solved') })
    const run = await t.pool.start(request(3))
    expect(run).toMatchObject({ status: 'running', modelId: 'm/model.gguf', modelName: 'model', contextLength: 131072, maxToolRounds: 80, kitDir: 'C:\\kit', label: 'test' })
    expect(run.hosts).toEqual([{ label: 'This PC', dollarsPerHour: 0 }])
    await t.pool.whenIdle()
    expect(t.log.runs.map((r) => r.taskId)).toEqual(['t01', 't02', 't03'])
    const final = t.stored.get(run.id)!
    expect(final.status).toBe('done')
    expect(items(final)).toEqual(['t01:solved', 't02:wrong', 't03:solved'])
    expect(final.items[0]).toMatchObject({ answer: '42', toolRounds: 0, promptTokens: 100, outputTokens: 10, host: 'This PC' })
    expect(final.items[0].conversationId).toBe(t.log.runs[0].conversationId)
    expect(final.finishedAt).toBeDefined()
    expect(summarize(final)).toMatchObject({ solved: 2, scored: 3 })
    // Loaded as it is (no parallel settings) for one session.
    expect(t.log.prepared[0].load).toBeNull()
    expect(t.log.ended).toHaveLength(1)
    expect(t.log.ended[0].rentals).toEqual([])
    expect(t.log.usedHosts.size).toBe(0)
  })

  it('runs 3 sessions on each of 2 hosts, loading the model for them, and never gives a task to two lanes', async () => {
    const t = make({ hosts: [host(1), host(2)] })
    const run = await t.pool.start(request(12, target([1, 2], 3)))
    expect(t.log.prepared[0].load).toEqual({ parallel: 3, contextLength: 65536 * 3 })
    expect(t.log.scopesOpened).toBe(6)
    await t.pool.whenIdle()
    const taskIds = t.log.runs.map((r) => r.taskId)
    expect(taskIds).toHaveLength(12)
    expect(new Set(taskIds).size).toBe(12)
    expect(t.log.maxRunning).toBe(6)
    expect([...t.log.maxPerHost.values()]).toEqual([3, 3])
    const final = t.stored.get(run.id)!
    expect(final.status).toBe('done')
    expect(final.items.every((i) => i.status === 'solved')).toBe(true)
    expect(new Set(final.items.map((i) => i.host))).toEqual(new Set(['RTX 4090 (1)', 'RTX 4090 (2)']))
    // Every lane's scope was closed, once.
    expect(t.log.scopesClosed).toBe(6)
    // Every task begins in a fresh scope state.
    expect(t.log.beginTasks).toBe(12)
  })

  it('runs a real session end to end on a lane: chat saved by the pool, graded, scored', async () => {
    const t = make()
    delete t.deps.runSession
    const savedChats: Conversation[] = []
    t.deps.conversations.savePool = async (c) => {
      savedChats.push(structuredClone(c))
      return { id: c.id } as never
    }
    t.deps.settings = () =>
      ({
        toolsEnabled: true, toolMode: 'auto', toolBudgetTokens: 6000, disabledTools: [], confirmToolCalls: true, allowedTools: [],
        defaultSampling: {}, contextOverflow: 'truncateMiddle', compactToolResults: false, keepFullToolResults: 3,
        re: { maxToolRounds: 80, toolBudgetTokens: 16000, kitDir: 'C:\kit', autoApproveStatic: true, collect: true }
      }) as never
    t.deps.chat = {
      start: async (req, onEvent) => {
        onEvent({ type: 'delta', requestId: req.requestId, content: 'ANSWER: 42' })
        onEvent({ type: 'done', requestId: req.requestId, stats: { stopReason: 'stop', promptTokens: 50, predictedTokens: 5 } })
      },
      abort: () => undefined,
      releaseTurn: () => undefined
    }
    const run = await t.pool.start(request(2))
    await t.pool.whenIdle()
    const final = t.stored.get(run.id)!
    expect(items(final)).toEqual(['t01:solved', 't02:solved'])
    expect(final.items[0]).toMatchObject({ answer: '42', promptTokens: 50, outputTokens: 5, toolRounds: 0 })
    // The chat went through the pool's save with a rising revision, and the last copy is graded.
    const mine = savedChats.filter((c) => c.id === final.items[0].conversationId)
    expect(mine.map((c) => c.poolRev)).toEqual([1, 2, 3])
    expect(mine.at(-1)!.title).toBe('Practice: t01')
    expect(mine.at(-1)!.re).toMatchObject({ outcome: 'solved', autoGraded: true })
    expect(t.log.owned.size).toBe(0)
  })

  it('starts lanes 3 seconds apart', async () => {
    const t = make({ hosts: [host(1)], stagger: 'default' })
    await t.pool.start(request(4, target([1], 4)))
    await t.pool.whenIdle()
    expect(LANE_STAGGER_MS).toBe(3000)
    expect(t.log.sleeps.filter((s) => s >= 3000).sort((a, b) => a - b)).toEqual([3000, 6000, 9000])
  })

  it('keeps the order of attempts: every task has its first try before any second', async () => {
    const t = make({ hosts: [host(1)] })
    const run = await t.pool.start(request(2, target([1], 2), { options: { ...DEFAULT_BATCH_OPTIONS, attempts: 2 } }))
    await t.pool.whenIdle()
    expect(t.log.runs.map((r) => r.taskId)).toEqual(['t01', 't02', 't01', 't02'])
    expect(t.stored.get(run.id)!.items.map((i) => i.attempt)).toEqual([1, 1, 2, 2])
  })

  it('"stop after" lets the tasks in progress finish and starts no more', async () => {
    const t = make({ hosts: [host(1)], behave: () => 'solved', delayMs: 30 })
    const run = await t.pool.start(request(10, target([1], 2)))
    await t.waitFor(() => t.log.runs.length >= 2)
    t.pool.stop('after')
    expect(t.pool.stopping).toBe('after')
    await t.pool.whenIdle()
    const final = t.stored.get(run.id)!
    expect(final.status).toBe('stopped')
    const done = final.items.filter((i) => i.status === 'solved')
    expect(done.length).toBeGreaterThanOrEqual(2)
    expect(done.length).toBeLessThan(10)
    expect(final.items.filter((i) => i.status === 'pending').length).toBe(10 - done.length)
    expect(t.pool.activeId).toBeNull()
  })

  it('"stop now" stops the sessions and puts their tasks back to pending, in a chat they leave behind', async () => {
    const t = make({ hosts: [host(1)], behave: () => 'hang' })
    const run = await t.pool.start(request(6, target([1], 2)))
    await t.waitFor(() => t.log.runs.length >= 2)
    t.pool.stop('now')
    await t.pool.whenIdle()
    const final = t.stored.get(run.id)!
    expect(final.status).toBe('stopped')
    expect(final.items.every((i) => i.status === 'pending')).toBe(true)
    expect(final.items.every((i) => i.conversationId === undefined && i.startedAt === undefined)).toBe(true)
    expect([...t.signals.values()].every((s) => s.aborted && s.reason === 'stopNow')).toBe(true)
    // 'now' outranks a later 'after'.
    t.pool.stop('after')
    expect(t.pool.stopping).toBeNull()
  })

  it('"skip" stops one session: its task is stopped and the lane takes the next', async () => {
    const t = make({ behave: (id) => (id === 't01' ? 'hang' : 'solved') })
    const run = await t.pool.start(request(3))
    await t.waitFor(() => t.log.runs.length === 1)
    t.pool.skip(t.log.runs[0].conversationId)
    await t.pool.whenIdle()
    expect(items(t.stored.get(run.id)!)).toEqual(['t01:stopped', 't02:solved', 't03:solved'])
    expect(t.stored.get(run.id)!.status).toBe('done')
  })

  it('owns each chat from before its session starts until its last save, and tells the window', async () => {
    const t = make({ delayMs: 30 })
    await t.pool.start(request(2))
    await t.waitFor(() => t.log.runs.length === 1)
    const id = t.log.runs[0].conversationId
    expect(t.log.owned.has(id)).toBe(true)
    expect(t.pool.poolChats()).toEqual([id])
    await t.pool.whenIdle()
    expect(t.log.owned.size).toBe(0)
    expect(t.pool.poolChats()).toEqual([])
    expect(t.log.chats[0]).toEqual([id])
    expect(t.log.chats.at(-1)).toEqual([])
  })

  describe('taking the pool', () => {
    const stoppedRun = async (t: ReturnType<typeof make>): Promise<string> => {
      const run = await t.pool.start(request(3))
      await t.pool.whenIdle()
      const saved = t.stored.get(run.id)!
      t.stored.set(run.id, { ...saved, status: 'stopped', items: saved.items.map((i) => ({ ...i, status: 'pending' as const })) })
      return run.id
    }

    it('lets only one of two resumes (or a resume and a start) through, though the store answers slowly', async () => {
      let hang = false
      const t = make({ behave: () => (hang ? 'hang' : 'solved') })
      const id = await stoppedRun(t)
      hang = true
      const get = t.deps.store.get
      t.deps.store.get = async (x) => {
        await new Promise((r) => setTimeout(r, 10))
        return get(x)
      }
      const results = await Promise.allSettled([t.pool.resume(id, DEFAULT_BATCH_TARGET), t.pool.resume(id, DEFAULT_BATCH_TARGET), t.pool.start(request(1))])
      expect(results.filter((r) => r.status === 'fulfilled')).toHaveLength(1)
      expect(results.filter((r) => r.status === 'rejected').every((r) => /already running/.test(String((r as PromiseRejectedResult).reason)))).toBe(true)
      t.pool.stop('now')
      await t.pool.whenIdle()
    })

    it('stays taken until the last save of a run is written, though the window was told it ended', async () => {
      const t = make()
      const save = t.deps.store.save
      let release!: () => void
      const gate = new Promise<void>((r) => (release = r))
      t.deps.store.save = async (run) => {
        if (run.status === 'done') await gate
        return save(run)
      }
      const run = await t.pool.start(request(2))
      await t.waitFor(() => t.log.changes.some((c) => c.run.id === run.id && !c.active))
      expect(t.pool.activeId).toBeNull()
      expect(t.pool.busy).toBe(true)
      await expect(t.pool.start(request(1))).rejects.toThrow('A batch run is already running.')
      release()
      await t.pool.whenIdle()
      expect(t.pool.busy).toBe(false)
      expect(t.log.scopesClosed).toBe(1)
      await expect(t.pool.start(request(1))).resolves.toBeDefined()
      await t.pool.whenIdle()
    })

    it('does not begin a run when the app closes while the model loads, and acquires nothing', async () => {
      let release!: () => void
      const gate = new Promise<void>((r) => (release = r))
      const t = make({ hosts: [host(1)], prepareHosts: async () => (await gate, [host(1)]) })
      const started = t.pool.start(request(2, target([1], 1)))
      const outcome = started.then(
        () => 'started',
        (e: Error) => e.message
      )
      await new Promise((r) => setTimeout(r, 5))
      await t.pool.dispose()
      release()
      expect(await outcome).toMatch(/closing/)
      expect(t.log.scopesOpened).toBe(0)
      expect(t.log.usedHosts.size).toBe(0)
      expect(t.log.saves).toHaveLength(0)
      expect(t.pool.busy).toBe(false)
    })

    it('also checks the app is not closing before a resume begins', async () => {
      let release!: () => void
      const gate = new Promise<void>((r) => (release = r))
      const t = make()
      const id = await stoppedRun(t)
      t.deps.prepareHosts = async () => (await gate, [host(0)])
      const resumed = t.pool.resume(id, DEFAULT_BATCH_TARGET).then(
        () => 'resumed',
        (e: Error) => e.message
      )
      await new Promise((r) => setTimeout(r, 5))
      await t.pool.dispose()
      release()
      expect(await resumed).toMatch(/closing/)
      expect(t.log.usedHosts.size).toBe(0)
    })

    it('records which set and program each task is from', async () => {
      const seen: SessionSpec['practice'][] = []
      const t = make({ behave: (_id, _inst, spec) => (seen.push(spec.practice), 'solved') })
      await t.pool.start(request(1))
      await t.pool.whenIdle()
      expect(seen).toMatchObject([{ family: 'xor', set: 'original', fingerprint: '0123456789abcdef' }])
    })

    it('tells openScope whether the lane is alone; a rented host never shares REA', async () => {
      const seen: boolean[] = []
      const open = (opts: { alone: boolean }): PoolScope => {
        seen.push(opts.alone)
        return { beginTask: () => undefined, callTool: async () => ({ text: '', isError: false }), close: async () => undefined }
      }
      const one = make({ openScope: open })
      await one.pool.start(request(1))
      await one.pool.whenIdle()
      const many = make({ hosts: [host(1)], openScope: open })
      await many.pool.start(request(2, target([1], 2)))
      await many.pool.whenIdle()
      const rented = make({ hosts: [host(1)], openScope: open })
      await rented.pool.start(request(1, target([1], 1)))
      await rented.pool.whenIdle()
      expect(seen).toEqual([true, false, false, false])
    })

    it('runs a lane on a cloud host with the rental fence and never on the shared REA', async () => {
      const alone: boolean[] = []
      const remote: (boolean | undefined)[] = []
      const open = (opts: { alone: boolean }): PoolScope => {
        alone.push(opts.alone)
        return { beginTask: () => undefined, callTool: async () => ({ text: '', isError: false }), close: async () => undefined }
      }
      const t = make({ hosts: [cloudHost()], openScope: open, behave: (_id, _inst, spec) => (remote.push(spec.remote), 'solved') })
      await t.pool.start(request(2, cloudTarget(1)))
      await t.pool.whenIdle()
      expect(alone).toEqual([false])
      expect(remote).toEqual([true, true])
      // A lane on this PC and on a rental keep their own rules.
      const local: (boolean | undefined)[] = []
      const l = make({ behave: (_id, _inst, spec) => (local.push(spec.remote), 'solved') })
      await l.pool.start(request(1))
      await l.pool.whenIdle()
      const rented: (boolean | undefined)[] = []
      const r = make({ hosts: [host(1)], behave: (_id, _inst, spec) => (rented.push(spec.remote), 'solved') })
      await r.pool.start(request(1, target([1], 1)))
      await r.pool.whenIdle()
      expect([local, rented]).toEqual([[false], [true]])
    })

    it('marks a task whose chat could not be saved as an error instead of recording its grade', async () => {
      const t = make()
      const inner = t.deps.runSession!
      t.deps.runSession = async (d, spec) => ({ ...(await inner(d, spec)), saveError: 'EBUSY: resource busy' })
      const run = await t.pool.start(request(1))
      await t.pool.whenIdle()
      const [item] = t.stored.get(run.id)!.items
      expect(item).toMatchObject({ status: 'error', error: 'The chat could not be saved: EBUSY: resource busy' })
      expect(item.answer).toBeUndefined()
      // The chat is let go after its last save, not before.
      expect(t.log.owned.size).toBe(0)
    })
  })

  describe('losing an instance', () => {
    it('returns the task to pending, ends that host\'s lane, and the run goes on with the other host', async () => {
      const t = make({ hosts: [host(1), host(2)], behave: (_id, inst) => (inst === 'inst-1' ? 'lost' : 'solved') })
      // The first host is gone once its first session is reported lost.
      t.states['inst-1'] = 'gone'
      const run = await t.pool.start(request(6, target([1, 2], 1)))
      await t.pool.whenIdle()
      const final = t.stored.get(run.id)!
      expect(final.status).toBe('done')
      expect(final.items.every((i) => i.status === 'solved' && i.host === 'RTX 4090 (2)')).toBe(true)
      expect(t.log.runs.filter((r) => r.instanceId === 'inst-1').length).toBeLessThanOrEqual(1)
    })

    it('counts the loss on the item, and a task lost twice becomes an error', async () => {
      const t = make({ hosts: [host(1)], behave: () => 'lost' })
      // Reachable again each time, so the lane carries on and loses the same task twice.
      const run = await t.pool.start(request(1))
      await t.pool.whenIdle()
      const [item] = t.stored.get(run.id)!.items
      expect(item).toMatchObject({ status: 'error', lost: 2 })
      expect(item.error).toMatch(/instance was lost 2 times/)
    })

    it('stops the run, resumable, when no lane is left', async () => {
      const t = make({ hosts: [host(1), host(2)], behave: () => 'lost' })
      t.states['inst-1'] = 'gone'
      t.states['inst-2'] = 'gone'
      const run = await t.pool.start(request(4, target([1, 2], 1)))
      await t.pool.whenIdle()
      const final = t.stored.get(run.id)!
      expect(final.status).toBe('stopped')
      expect(final.items.filter((i) => i.status === 'pending')).toHaveLength(4 - final.items.filter((i) => i.status !== 'pending').length)
      expect(final.items.filter((i) => i.status === 'pending').length).toBeGreaterThanOrEqual(2)
    })

    it('ends a lane at once whose instance is gone before it claims anything', async () => {
      const t = make({ hosts: [host(1), host(2)] })
      t.states['inst-1'] = 'gone'
      const run = await t.pool.start(request(4, target([1, 2], 1)))
      await t.pool.whenIdle()
      expect(t.log.runs.every((r) => r.instanceId === 'inst-2')).toBe(true)
      expect(t.stored.get(run.id)!.status).toBe('done')
    })
  })

  it('records a task that cannot be prepared or whose session throws, and carries on', async () => {
    const t = make({ behave: (id) => (id === 't01' ? 'error' : 'solved') })
    t.deps.prepare = async (_k, id) => {
      if (id === 't02') throw new Error('No copy of t02.')
      return { target: 'x', prompt: 'p', family: 'xor', tier: 'easy' }
    }
    const run = await t.pool.start(request(3))
    await t.pool.whenIdle()
    const final = t.stored.get(run.id)!
    expect(items(final)).toEqual(['t01:error', 't02:error', 't03:solved'])
    expect(final.items[0].error).toBe('boom')
    expect(final.items[1].error).toBe('No copy of t02.')
    // A chat that was owned is let go even when its session threw.
    expect(t.log.owned.size).toBe(0)
  })

  describe('refusing', () => {
    it('refuses a second run, an empty selection, and a busy PC with a sentence', async () => {
      const t = make({ behave: () => 'hang' })
      await t.pool.start(request(2))
      await expect(t.pool.start(request(2))).rejects.toThrow('A batch run is already running.')
      t.pool.stop('now')
      await t.pool.whenIdle()
      await expect(t.pool.start({ ...request(2), tasks: [] })).rejects.toThrow('No practice tasks match this selection.')
      const busy = make({ busy: 'A benchmark is running.' })
      await expect(busy.pool.start(request(2))).rejects.toThrow('A benchmark is running.')
      expect(busy.log.prepared).toHaveLength(0)
    })

    it('fails before it exists when a scope cannot open, and lets everything go', async () => {
      let opened = 0
      let closed = 0
      const t = make({
        hosts: [host(1)],
        openScope: () => {
          if (opened === 2) throw new Error('REA is not connected. Open the MCP page, fix it, and start the run again.')
          opened++
          return { beginTask: () => undefined, callTool: async () => ({ text: '', isError: false }), close: async () => void closed++ }
        }
      })
      await expect(t.pool.start(request(4, target([1], 4)))).rejects.toThrow(/REA is not connected/)
      expect(closed).toBe(2)
      expect(t.log.usedHosts.size).toBe(0)
      expect(t.pool.activeId).toBeNull()
      expect(t.log.saves).toHaveLength(0)
      // The pool is free again.
      expect(t.pool.busy).toBe(false)
    })

    it('fails with the hosts\' sentence when they cannot be prepared, and with different adapters', async () => {
      const t = make({ prepareHosts: async () => Promise.reject(new Error('Rental 5 is not running.')) })
      await expect(t.pool.start(request(2))).rejects.toThrow('Rental 5 is not running.')
      const mixed = make({ hosts: [host(1, { adapters: [{ name: 'a', scale: 1 }] }), host(2)] })
      await expect(mixed.pool.start(request(2, target([1, 2], 1)))).rejects.toThrow(/different adapters/)
    })
  })

  describe('the model gate', () => {
    it('refuses a run with a host on this PC while another job holds the gate, before loading anything', async () => {
      const t = make()
      const gate = new ModelGate()
      t.deps.gate = gate
      gate.take('guided:1')
      await expect(t.pool.start(request(2))).rejects.toThrow('LLM Suite is already writing a guided writing step on the computer.')
      expect(t.log.prepared).toHaveLength(0)
      expect(t.pool.busy).toBe(false)
    })

    it('holds the gate as batch: from the start to the end of a run on this PC', async () => {
      const t = make({ behave: () => 'hang' })
      const gate = new ModelGate()
      t.deps.gate = gate
      await t.pool.start(request(2))
      expect(gate.heldBy()).toBe('batch:run')
      // Nothing else may start meanwhile, e.g. a window chat request or an adventure job.
      expect(gate.take('adventure:1')).toBe('LLM Suite is already writing a practice or batch run on the computer.')
      t.pool.stop('now')
      await t.pool.whenIdle()
      expect(gate.heldBy()).toBeNull()
    })

    it('lets the gate go when the run fails before it begins, and when a resume is refused', async () => {
      const t = make({ prepareHosts: async () => Promise.reject(new Error('Out of memory.')) })
      const gate = new ModelGate()
      t.deps.gate = gate
      await expect(t.pool.start(request(2))).rejects.toThrow('Out of memory.')
      expect(gate.heldBy()).toBeNull()
      await expect(t.pool.resume('nope', DEFAULT_BATCH_TARGET)).rejects.toThrow('That batch run is gone.')
      expect(gate.heldBy()).toBeNull()
      const held = gate.take('chat:1') as () => void
      await expect(t.pool.resume('nope', DEFAULT_BATCH_TARGET)).rejects.toThrow('LLM Suite is already writing a chat reply on the computer.')
      held()
    })

    it('takes the gate for a run on rentals alone: a rental counts as local', async () => {
      const t = make({ hosts: [host(1)], behave: () => 'hang' })
      const gate = new ModelGate()
      t.deps.gate = gate
      const held = gate.take('guided:1') as () => void
      await expect(t.pool.start(request(2, target([1], 1)))).rejects.toThrow('LLM Suite is already writing a guided writing step on the computer.')
      expect(t.log.runs).toHaveLength(0)
      held()
      await t.pool.start(request(2, target([1], 1)))
      expect(gate.heldBy()).toBe('batch:run')
      t.pool.stop('now')
      await t.pool.whenIdle()
      expect(gate.heldBy()).toBeNull()
    })

    it('does not take the gate for a run on OpenRouter alone', async () => {
      const t = make({ hosts: [cloudHost()], behave: () => 'hang' })
      const gate = new ModelGate()
      t.deps.gate = gate
      const held = gate.take('chat:1') as () => void
      await t.pool.start(request(2, cloudTarget(1)))
      expect(gate.heldBy()).toBe('chat:1')
      t.pool.stop('now')
      await t.pool.whenIdle()
      held()
    })
  })

  describe('resuming', () => {
    it('runs the pending tasks of a stopped run and keeps its results and cost', async () => {
      const t = make({ hosts: [host(1)], behave: (id) => (id === 't01' ? 'solved' : 'hang') })
      const run = await t.pool.start(request(3))
      await t.waitFor(() => t.log.runs.length >= 2)
      t.pool.stop('now')
      await t.pool.whenIdle()
      const stopped = t.stored.get(run.id)!
      expect(items(stopped)).toEqual(['t01:solved', 't02:pending', 't03:pending'])
      const costBefore = stopped.cost
      t.log.runs.length = 0
      const o = { behave: undefined }
      void o
      const again = await t.pool.resume(run.id, DEFAULT_BATCH_TARGET)
      expect(again.status).toBe('running')
      await t.waitFor(() => t.log.runs.length >= 1)
      t.pool.stop('now')
      await t.pool.whenIdle()
      expect(t.stored.get(run.id)!.items[0].status).toBe('solved')
      expect(t.log.runs.map((r) => r.taskId)).not.toContain('t01')
      if (costBefore !== undefined) expect(t.stored.get(run.id)!.cost).toBeGreaterThanOrEqual(costBefore)
    })

    it('refuses other adapters, a finished run, an unknown run, and hosts that cannot be prepared', async () => {
      const t = make({ hosts: [host(1, { adapters: [{ name: 'lora', scale: 0.8 }] })] })
      const run = await t.pool.start(request(2))
      expect(run.adapters).toEqual([{ name: 'lora', scale: 0.8 }])
      t.pool.stop('now')
      await t.pool.whenIdle()
      const saved = t.stored.get(run.id)!
      t.stored.set(run.id, { ...saved, status: 'stopped', items: saved.items.map((i) => ({ ...i, status: 'pending' as const })) })
      const other = make({ hosts: [host(1, { adapters: [{ name: 'other', scale: 1 }] })] })
      other.stored.set(run.id, structuredClone(t.stored.get(run.id)!))
      await expect(other.pool.resume(run.id, DEFAULT_BATCH_TARGET)).rejects.toThrow(/This run used other adapters \(\+ lora x0\.8\)/)
      await expect(t.pool.resume('nope', DEFAULT_BATCH_TARGET)).rejects.toThrow('That batch run is gone.')
      t.stored.set(run.id, { ...saved, status: 'done', items: saved.items.map((i) => ({ ...i, status: 'solved' as const })) })
      await expect(t.pool.resume(run.id, DEFAULT_BATCH_TARGET)).rejects.toThrow('Every task of this run has been tried.')
      t.stored.set(run.id, { ...saved, status: 'stopped' })
      t.deps.prepareHosts = async () => Promise.reject(new Error('Rental 1 is stopped.'))
      await expect(t.pool.resume(run.id, DEFAULT_BATCH_TARGET)).rejects.toThrow('Rental 1 is stopped.')
    })
  })

  describe('a cloud host', () => {
    it('clamps the sessions at once to the cloud limit, whatever the target or the host says', async () => {
      const t = make({ hosts: [cloudHost()], delayMs: 5 })
      const run = await t.pool.start(request(10, cloudTarget(8)))
      expect(run.target).toMatchObject({ sessionsPerHost: 4 })
      expect(t.log.scopesOpened).toBe(4)
      await t.pool.whenIdle()
      expect(t.log.maxRunning).toBe(4)
      // The host is what says it is a cloud one: a target that does not say so is capped as well.
      const u = make({ hosts: [cloudHost()], delayMs: 5 })
      await u.pool.start(request(10, target([0], 8)))
      expect(u.log.scopesOpened).toBe(4)
      await u.pool.whenIdle()
      expect(u.log.maxRunning).toBe(4)
      // A local host still gets what was validated.
      const l = make({ delayMs: 5 })
      const lrun = await l.pool.start(request(10, target([0], 6)))
      expect(lrun.target).toMatchObject({ sessionsPerHost: 6 })
      expect(l.log.scopesOpened).toBe(6)
      await l.pool.whenIdle()
    })

    it('accrues no cost by the hour, and is never one of the rentals to stop', async () => {
      const t = make({ hosts: [cloudHost()] })
      const run = await t.pool.start(request(3, cloudTarget(2, { stopRentalsAfter: true })))
      expect(run.hosts).toEqual([{ label: 'OpenRouter', dollarsPerHour: 0 }])
      await t.pool.whenIdle()
      const final = t.stored.get(run.id)!
      expect(final.status).toBe('done')
      expect(final.cost).toBeUndefined()
      expect(t.log.ended[0].rentals).toEqual([])
    })

    it('does not mark a cloud host that has a rental id as a rental to stop', async () => {
      const t = make({ hosts: [cloudHost({ rentalId: 9 })] })
      await t.pool.start(request(1, cloudTarget(1, { stopRentalsAfter: true })))
      await t.pool.whenIdle()
      expect(t.log.ended[0].rentals).toEqual([])
    })
  })

  describe('a fatal error', () => {
    it('puts the task back to pending and ends the run with the sentence, which is saved', async () => {
      const t = make({ hosts: [cloudHost()], behave: (id) => (id === 't02' ? 'fatal' : 'solved') })
      const run = await t.pool.start(request(5, cloudTarget(1)))
      await t.pool.whenIdle()
      const final = t.stored.get(run.id)!
      expect(final.status).toBe('stopped')
      expect(final.stopReason).toBe(fatalText('t02'))
      expect(items(final)).toEqual(['t01:solved', 't02:pending', 't03:pending', 't04:pending', 't05:pending'])
      expect(final.items[1].conversationId).toBeUndefined()
      expect(final.items[1].startedAt).toBeUndefined()
      expect(final.items[1].error).toBeUndefined()
      // No lane claimed another task.
      expect(t.log.runs.map((r) => r.taskId)).toEqual(['t01', 't02'])
      expect(t.pool.activeId).toBeNull()
      expect(t.log.usedHosts.size).toBe(0)
      expect(t.log.scopesClosed).toBe(1)
      // The window was told it is stopping, with the sentence on the run.
      expect(t.log.changes.some((c) => c.stopping === 'after' && c.run.stopReason === fatalText('t02'))).toBe(true)
    })

    it('lets the other lanes finish the request they are in, as "stop after this" does, and starts no more', async () => {
      const t = make({ hosts: [cloudHost()], delayMs: 20, behave: (id) => (id === 't01' ? 'fatal' : 'solved') })
      const run = await t.pool.start(request(10, cloudTarget(3)))
      await t.pool.whenIdle()
      const final = t.stored.get(run.id)!
      expect(final.stopReason).toBe(fatalText('t01'))
      expect(t.log.runs).toHaveLength(3)
      expect(items(final).slice(0, 3)).toEqual(['t01:pending', 't02:solved', 't03:solved'])
      expect(final.items.slice(3).every((i) => i.status === 'pending')).toBe(true)
      expect(final.status).toBe('stopped')
    })

    it('puts both tasks back when two lanes meet it at once, and keeps the first sentence', async () => {
      const t = make({ hosts: [cloudHost()], delayMs: 20, behave: (id) => (id === 't01' || id === 't02' ? 'fatal' : 'solved') })
      const run = await t.pool.start(request(6, cloudTarget(2)))
      await t.pool.whenIdle()
      const final = t.stored.get(run.id)!
      expect(items(final)).toEqual(['t01:pending', 't02:pending', 't03:pending', 't04:pending', 't05:pending', 't06:pending'])
      expect(final.stopReason).toBe(fatalText('t01'))
      expect(final.items.every((i) => i.conversationId === undefined)).toBe(true)
      expect(t.log.runs).toHaveLength(2)
    })

    it('does not outrank "stop now", and a task cut off by it still goes back', async () => {
      const t = make({ hosts: [cloudHost()], delayMs: 20, behave: (id) => (id === 't01' ? 'fatal' : 'hang') })
      const run = await t.pool.start(request(4, cloudTarget(2)))
      await t.waitFor(() => t.log.runs.length >= 2)
      // t01 ends fatal soon; t02 hangs until stopped.
      await t.waitFor(() => t.log.changes.some((c) => c.run.stopReason))
      expect(t.pool.stopping).toBe('after')
      t.pool.stop('now')
      expect(t.pool.stopping).toBe('now')
      await t.pool.whenIdle()
      const final = t.stored.get(run.id)!
      expect(items(final)).toEqual(['t01:pending', 't02:pending', 't03:pending', 't04:pending'])
      expect(final.stopReason).toBe(fatalText('t01'))
    })

    it('ignores a fatal sentence on a session that hit the time limit', async () => {
      const t = make({ hosts: [cloudHost()] })
      t.deps.runSession = async (_d, spec) => ({
        conversation: convOf(spec.conversationId, spec.practice.taskId, 'failed'),
        end: 'stopped',
        timedOut: true,
        lost: false,
        aborted: 'timeout',
        replyAt: 1,
        fatal: 'late'
      })
      const run = await t.pool.start(request(2, cloudTarget(1)))
      await t.pool.whenIdle()
      const final = t.stored.get(run.id)!
      expect(final.stopReason).toBeUndefined()
      expect(items(final)).toEqual(['t01:timeout', 't02:timeout'])
    })

    it('is cleared when the run is resumed, and the tasks start again', async () => {
      let mode: Behavior = 'fatal'
      const t = make({ hosts: [cloudHost()], behave: () => mode })
      const run = await t.pool.start(request(3, cloudTarget(1)))
      await t.pool.whenIdle()
      expect(t.stored.get(run.id)!.stopReason).toBe(fatalText('t01'))
      mode = 'solved'
      t.log.runs.length = 0
      const again = await t.pool.resume(run.id, cloudTarget(1))
      expect(again).not.toHaveProperty('stopReason')
      await t.pool.whenIdle()
      const final = t.stored.get(run.id)!
      expect(final.status).toBe('done')
      expect(final).not.toHaveProperty('stopReason')
      expect(items(final)).toEqual(['t01:solved', 't02:solved', 't03:solved'])
      expect(t.log.saves.some((s) => s.stopReason === undefined && s.status === 'running')).toBe(true)
    })
  })

  describe('cost and rentals', () => {
    it('counts each rented host once, for as long as its lanes ran, not once per lane', async () => {
      const t = make({ hosts: [host(1, { dollarsPerHour: 3.6 })] })
      // Two lanes; each task advances the clock a minute.
      const run = await t.pool.start(request(4, target([1], 2)))
      await t.pool.whenIdle()
      const final = t.stored.get(run.id)!
      const hours = (t.clock.t - run.createdAt) / 3_600_000
      expect(final.cost).toBeCloseTo(3.6 * hours, 3)
      expect(final.cost).toBeGreaterThan(0)
    })

    it('records no cost for this PC', async () => {
      const t = make()
      const run = await t.pool.start(request(2))
      await t.pool.whenIdle()
      expect(t.stored.get(run.id)!.cost).toBeUndefined()
    })

    it('asks for the rentals to be stopped only when the target says so', async () => {
      const a = make({ hosts: [host(1), host(2)] })
      await a.pool.start(request(2, target([1, 2], 1, { stopRentalsAfter: true })))
      await a.pool.whenIdle()
      expect(a.log.ended[0].rentals.sort()).toEqual([1, 2])
      const b = make({ hosts: [host(1)] })
      await b.pool.start(request(2, target([1], 1)))
      await b.pool.whenIdle()
      expect(b.log.ended[0].rentals).toEqual([])
    })

    it('releases a host as soon as its lanes are done', async () => {
      const t = make({ hosts: [host(1), host(2)], behave: (_id, inst) => (inst === 'inst-1' ? 'solved' : 'hang') })
      await t.pool.start(request(2, target([1, 2], 1)))
      await t.waitFor(() => t.log.runs.length === 2)
      await t.waitFor(() => !t.log.usedHosts.has('inst-1'))
      expect(t.log.usedHosts.has('inst-2')).toBe(true)
      t.pool.stop('now')
      await t.pool.whenIdle()
      expect(t.log.usedHosts.size).toBe(0)
    })
  })

  describe('saving', () => {
    it('saves the run at most once a second while it runs, and always at the end', async () => {
      const t = make({ hosts: [host(1)] })
      const run = await t.pool.start(request(40, target([1], 4)))
      await t.pool.whenIdle()
      // The clock only moved in whole minutes, but never while a save was due: far fewer saves than changes.
      expect(t.log.changes.length).toBeGreaterThan(80)
      expect(t.log.saves.length).toBeLessThan(t.log.changes.length / 2)
      expect(t.log.saves.at(-1)).toMatchObject({ id: run.id, status: 'done' })
    })

    it('tells the window about every change, with the stop mode', async () => {
      const t = make({ behave: () => 'hang' })
      await t.pool.start(request(2))
      await t.waitFor(() => t.log.runs.length === 1)
      t.pool.stop('after')
      expect(t.log.changes.at(-1)).toMatchObject({ active: true, stopping: 'after' })
      t.pool.stop('now')
      await t.pool.whenIdle()
      expect(t.log.changes.at(-1)).toMatchObject({ active: false, stopping: null })
      expect(t.log.changes.at(-1)!.run.status).toBe('stopped')
    })

    it('on app quit stops the sessions, puts running tasks back to pending and saves', async () => {
      const t = make({ behave: () => 'hang' })
      const run = await t.pool.start(request(3))
      await t.waitFor(() => t.log.runs.length === 1)
      await t.pool.dispose()
      const final = t.stored.get(run.id)!
      expect(final.status).toBe('stopped')
      expect(items(final)).toEqual(['t01:pending', 't02:pending', 't03:pending'])
      await t.pool.whenIdle()
      // The lane ending afterwards changes nothing.
      expect(t.stored.get(run.id)!.status).toBe('stopped')
      await expect(t.pool.start(request(1))).rejects.toThrow(/closing/)
    })
  })

  describe('watching', () => {
    it('hands the chat as saved to the window that starts watching it', async () => {
      const t = make()
      t.deps.conversations.get = async (id) => ({ id }) as Conversation
      expect(await t.pool.watch('abc')).toEqual({ id: 'abc' })
      expect(await t.pool.watch(null)).toBeNull()
    })
  })

  describe('the IPC handlers', () => {
    it('check what the window sends', async () => {
      const t = make()
      const h = poolHandlers(t.pool, async () => undefined)
      await expect(h['re:batchStart'](null as never)).rejects.toThrow('Not a batch run request.')
      await expect(h['re:batchStart']({ ...request(1), tasks: 'x' } as never)).rejects.toThrow('no tasks')
      await expect(h['re:batchStart']({ ...request(1), kitDir: '' })).rejects.toThrow(/kit folder/)
      await expect(h['re:batchStart']({ ...request(1), modelId: '' })).rejects.toThrow(/no model/)
      await expect(h['re:batchStart']({ ...request(1), tasks: Array.from({ length: 20001 }, () => task('x')) })).rejects.toThrow(/Too many tasks/)
      await expect(h['re:batchResume']('../evil', DEFAULT_BATCH_TARGET)).rejects.toThrow('Not a batch run id.')
      expect(() => h['re:batchStop']('whenever' as never)).toThrow(/Stop how/)
      expect(() => h['re:batchSkip']('a/b')).toThrow('Not a chat id.')
      await expect(h['re:watch']('a b' as never)).rejects.toThrow('Not a chat id.')
      // A target outside what is allowed is cleaned, not trusted: 99 sessions become at most 8.
      const run = await h['re:batchStart']({ ...request(1), target: { hosts: [{ kind: 'local' }], sessionsPerHost: 99, contextPerSession: 'x' } as never })
      expect(run.target).toMatchObject({ sessionsPerHost: 8, contextPerSession: null })
      await t.pool.whenIdle()
      // Bad task rows are dropped; good ones kept.
      const t2 = make()
      const h2 = poolHandlers(t2.pool, async () => undefined)
      const r2 = await h2['re:batchStart']({ ...request(1), tasks: [task('ok-1'), { id: '../x' }, 7] as never })
      expect(r2.items.map((i) => i.taskId)).toEqual(['ok-1'])
      await t2.pool.whenIdle()
    })

    it('refuse to delete the run that is running', async () => {
      const t = make({ behave: () => 'hang' })
      const deleted: string[] = []
      const h = poolHandlers(t.pool, async (id) => void deleted.push(id))
      const run = await h['re:batchStart'](request(1))
      await expect(h['re:deleteBatch'](run.id)).rejects.toThrow('This batch run is running; stop it first.')
      h['re:batchStop']('now')
      await t.pool.whenIdle()
      await h['re:deleteBatch'](run.id)
      expect(deleted).toEqual([run.id])
      expect(h['re:poolChats']()).toEqual([])
    })
  })

  it('says whether someone stopped the run: not for its end, a fatal error or lost hosts', async () => {
    const plain = make()
    await plain.pool.start(request(2))
    await plain.pool.whenIdle()
    expect(plain.log.ended.map((e) => e.stopped)).toEqual([false])

    const fatal = make({ behave: () => 'fatal' })
    await fatal.pool.start(request(2))
    await fatal.pool.whenIdle()
    expect(fatal.log.ended.map((e) => [e.run.status, e.stopped])).toEqual([['stopped', false]])

    for (const mode of ['now', 'after'] as const) {
      const t = make({ delayMs: 20, behave: () => (mode === 'now' ? 'hang' : 'solved') })
      await t.pool.start(request(4))
      await t.waitFor(() => t.log.runs.length === 1)
      t.pool.stop(mode)
      await t.pool.whenIdle()
      expect(t.log.ended.map((e) => [e.run.status, e.stopped])).toEqual([['stopped', true]])
    }

    // The next run of the same pool starts without it.
    const again = make({ delayMs: 20 })
    await again.pool.start(request(4))
    await again.waitFor(() => again.log.runs.length === 1)
    again.pool.stop('after')
    await again.pool.whenIdle()
    await again.pool.start(request(1))
    await again.pool.whenIdle()
    expect(again.log.ended.map((e) => e.stopped)).toEqual([true, false])
  })
})

// ---------- Several models on this PC in one run ----------

/** This PC's instance of a model: its own id, a name from the id. */
const modelHost = (modelId: string, o: Partial<PoolHost> = {}): PoolHost => host(0, { instanceId: `inst-${modelId}`, modelName: modelId.toUpperCase(), ...o })

/** Models a and b on this PC, `sessions` lanes each. */
const multiRequest = (n: number, split: 'all' | 'share', extra: Partial<BatchStartRequest> = {}, sessions = 1): BatchStartRequest =>
  request(n, target([0], sessions), { modelId: 'a', moreModels: [{ modelId: 'b', solved: [] }], split, ...extra })

function makeMulti(o: Setup = {}) {
  const t = make({ prepareHosts: async (_t, id) => [modelHost(id)], ...o })
  t.deps.modelInfo = (id) => (['a', 'b', 'c'].includes(id) ? { name: id.toUpperCase(), kind: 'local' } : undefined)
  return t
}

/** The item a session's chat belongs to. */
const itemOf = (run: BatchRun, conversationId: string) => run.items.find((i) => i.conversationId === conversationId)!

describe('PracticePool with several models', () => {
  it('holds a ready model while the next one loads, so idle-unload cannot take it', async () => {
    const heldWhenLoading: Record<string, string[]> = {}
    const t = makeMulti({
      behave: () => 'hang',
      prepareHosts: async (_t, id) => {
        heldWhenLoading[id] = Object.keys(users).filter((k) => users[k] > 0)
        return [modelHost(id)]
      }
    })
    // Counted like InstanceManager.acquire (users++ / users--), not as a set.
    const users: Record<string, number> = {}
    t.deps.useHost = (id) => {
      users[id] = (users[id] ?? 0) + 1
      let done = false
      return () => {
        if (!done) users[id]--
        done = true
      }
    }
    await t.pool.start(multiRequest(2, 'all'))
    expect(heldWhenLoading).toEqual({ a: [], b: ['inst-a'] })
    // After the start only the run's own hold of each host is left.
    expect(users).toEqual({ 'inst-a': 1, 'inst-b': 1 })
    t.pool.stop('now')
    await t.pool.whenIdle()
    expect(users).toEqual({ 'inst-a': 0, 'inst-b': 0 })
  })

  it('all: every model runs every task, each lane only its own model, and the results are tagged', async () => {
    const t = makeMulti({ delayMs: 2, behave: (_id, inst) => (inst === 'inst-b' ? 'wrong' : 'solved') })
    const run = await t.pool.start(multiRequest(3, 'all'))
    expect(run.models).toEqual([
      { modelId: 'a', modelName: 'A', contextLength: 131072 },
      { modelId: 'b', modelName: 'B', contextLength: 131072 }
    ])
    expect(run.split).toBe('all')
    expect(run).toMatchObject({ modelId: 'a', modelName: 'A' })
    expect(run.hosts).toEqual([
      { label: 'This PC · A', dollarsPerHour: 0 },
      { label: 'This PC · B', dollarsPerHour: 0 }
    ])
    // One load per model, one after another, each keeping only the models prepared before it.
    expect(t.log.prepared.map((p) => [p.modelId, p.keep])).toEqual([
      ['a', []],
      ['b', ['a']]
    ])
    expect(t.log.scopesOpened).toBe(2)
    await t.pool.whenIdle()
    const final = t.stored.get(run.id)!
    expect(final.status).toBe('done')
    expect(final.items.map((i) => `${i.modelId}:${i.taskId}`)).toEqual(['a:t01', 'a:t02', 'a:t03', 'b:t01', 'b:t02', 'b:t03'])
    expect(t.log.runs).toHaveLength(6)
    for (const r of t.log.runs) {
      const item = itemOf(final, r.conversationId)
      // The lane of model X ran only X's items, with X as the session's model.
      expect(r.instanceId).toBe(`inst-${item.modelId}`)
      expect(r.modelId).toBe(item.modelId)
      expect(item.host).toBe(`This PC · ${item.modelId!.toUpperCase()}`)
    }
    expect(summarizeByModel(final).map((m) => [m.modelId, m.summary.solved, m.summary.scored])).toEqual([
      ['a', 3, 3],
      ['b', 0, 3]
    ])
    expect(t.log.usedHosts.size).toBe(0)
  })

  it('share: each task runs once, stamped with the model that ran it', async () => {
    const t = makeMulti({ delayMs: 3 })
    const run = await t.pool.start(multiRequest(6, 'share'))
    expect(run.items).toHaveLength(6)
    await t.pool.whenIdle()
    const final = t.stored.get(run.id)!
    expect(final.status).toBe('done')
    expect(t.log.runs).toHaveLength(6)
    expect(new Set(t.log.runs.map((r) => r.taskId)).size).toBe(6)
    for (const r of t.log.runs) {
      const item = itemOf(final, r.conversationId)
      expect(item.modelId).toBe(r.modelId)
      expect(r.instanceId).toBe(`inst-${item.modelId}`)
    }
    // Both models took tasks.
    expect(new Set(final.items.map((i) => i.modelId))).toEqual(new Set(['a', 'b']))
    const per = summarizeByModel(final)
    expect(per[0].summary.scored + per[1].summary.scored).toBe(6)
  })

  it('share: a task that goes back to pending is nobody\u2019s again; in all it stays with its model', async () => {
    for (const split of ['share', 'all'] as const) {
      const t = makeMulti({ behave: () => 'hang' })
      const run = await t.pool.start(multiRequest(2, split))
      await t.waitFor(() => t.log.runs.length === 2)
      expect(t.pool.activeId).toBe(run.id)
      t.pool.stop('now')
      await t.pool.whenIdle()
      const final = t.stored.get(run.id)!
      expect(final.status).toBe('stopped')
      expect(final.items.every((i) => i.status === 'pending')).toBe(true)
      if (split === 'share') expect(final.items.map((i) => i.modelId)).toEqual([undefined, undefined])
      else expect(final.items.map((i) => i.modelId)).toEqual(['a', 'a', 'b', 'b'])
    }
  })

  it('share: a lost instance puts the task back without its stamp', async () => {
    let lost = true
    const t = makeMulti({
      behave: (id) => {
        if (id === 't01' && lost) {
          lost = false
          return 'lost'
        }
        return 'solved'
      }
    })
    const run = await t.pool.start(multiRequest(1, 'share'))
    await t.pool.whenIdle()
    const saves = t.log.changes.map((c) => c.run).filter((s) => s.id === run.id)
    // In between, the item was pending again with no model.
    expect(saves.some((s) => s.items[0].status === 'pending' && s.items[0].lost === 1 && s.items[0].modelId === undefined)).toBe(true)
    const final = t.stored.get(run.id)!
    expect(final.items[0]).toMatchObject({ status: 'solved', lost: 1 })
    expect(['a', 'b']).toContain(final.items[0].modelId)
  })

  it('all: only unsolved is per model; share leaves out a task only when every model solved it', async () => {
    const t = makeMulti()
    const run = await t.pool.start(
      multiRequest(3, 'all', { options: { ...DEFAULT_BATCH_OPTIONS, onlyUnsolved: true }, solved: ['t01'], moreModels: [{ modelId: 'b', solved: ['t02', 't03'] }] })
    )
    expect(run.items.map((i) => `${i.modelId}:${i.taskId}`)).toEqual(['a:t02', 'a:t03', 'b:t01'])
    await t.pool.whenIdle()
    const t2 = makeMulti()
    const r2 = await t2.pool.start(
      multiRequest(3, 'share', { options: { ...DEFAULT_BATCH_OPTIONS, onlyUnsolved: true }, solved: ['t01', 't02'], moreModels: [{ modelId: 'b', solved: ['t02', 't03'] }] })
    )
    expect(r2.items.map((i) => i.taskId)).toEqual(['t01', 't03'])
    await t2.pool.whenIdle()
  })

  it('each load keeps only the models prepared before it, so a later model may still make room', async () => {
    const t = makeMulti()
    const run = await t.pool.start(multiRequest(1, 'all', { moreModels: [{ modelId: 'b', solved: [] }, { modelId: 'c', solved: [] }] }))
    expect(t.log.prepared.map((p) => [p.modelId, p.keep])).toEqual([
      ['a', []],
      ['b', ['a']],
      ['c', ['a', 'b']]
    ])
    expect(run.models?.map((m) => m.modelId)).toEqual(['a', 'b', 'c'])
    await t.pool.whenIdle()
  })

  it('refuses several models with a rental or OpenRouter, too many lanes, or a model not on this PC', async () => {
    const t = makeMulti()
    await expect(t.pool.start(multiRequest(2, 'all', { target: target([0, 1], 1) }))).rejects.toThrow('Several models can only run on this PC.')
    await expect(t.pool.start(multiRequest(2, 'all', { target: cloudTarget(1) }))).rejects.toThrow('Several models can only run on this PC.')
    await expect(t.pool.start(multiRequest(2, 'all', { moreModels: [{ modelId: 'b', solved: [] }, { modelId: 'c', solved: [] }] }, 8))).rejects.toThrow(/At most 16 tasks at once/)
    t.deps.modelInfo = (id) => (id === 'b' ? { name: 'B', kind: 'remote' } : { name: id, kind: 'local' })
    await expect(t.pool.start(multiRequest(2, 'all'))).rejects.toThrow('B does not run on this PC.')
    expect(t.log.prepared).toEqual([])
    expect(t.pool.busy).toBe(false)
    // The IPC handler refuses it too, before the pool sees it.
    const h = poolHandlers(t.pool, async () => undefined)
    await expect(h['re:batchStart']({ ...multiRequest(2, 'all'), target: target([0, 2], 1) })).rejects.toThrow('Several models can only run on this PC.')
    await expect(h['re:batchStart']({ ...multiRequest(2, 'all'), target: cloudTarget(1) })).rejects.toThrow('Several models can only run on this PC.')
    await expect(h['re:batchStart']({ ...multiRequest(2, 'all'), split: 'half' as never })).rejects.toThrow(/Split the tasks how/)
  })

  it('a start through the IPC handler keeps the extra models and the split', async () => {
    const t = makeMulti()
    const h = poolHandlers(t.pool, async () => undefined)
    // The first model repeated as an extra is dropped, not run twice.
    const run = await h['re:batchStart']({ ...multiRequest(2, 'share'), moreModels: [{ modelId: 'a', solved: [] }, { modelId: 'b', solved: ['t01', 'bad id'] }] })
    expect(run.models?.map((m) => m.modelId)).toEqual(['a', 'b'])
    expect(run.split).toBe('share')
    await t.pool.whenIdle()
    // A request with one model only is a single-model run, as before.
    const t2 = make()
    const r2 = await poolHandlers(t2.pool, async () => undefined)['re:batchStart']({ ...request(1), moreModels: [] })
    expect(r2.models).toBeUndefined()
    expect(r2.split).toBeUndefined()
    await t2.pool.whenIdle()
  })

  it('resumes a run with several models with the same models, after a round trip through the store', async () => {
    let behave: Behavior = 'hang'
    const t = makeMulti({ behave: () => behave })
    const run = await t.pool.start(multiRequest(2, 'all'))
    await t.waitFor(() => t.log.runs.length === 2)
    t.pool.stop('now')
    await t.pool.whenIdle()
    // As read back from disk.
    t.stored.set(run.id, cleanRun(JSON.parse(JSON.stringify(t.stored.get(run.id)))) as BatchRun)
    expect(t.stored.get(run.id)!.models?.map((m) => m.modelId)).toEqual(['a', 'b'])
    behave = 'solved'
    t.log.prepared.length = 0
    const resumed = await t.pool.resume(run.id, target([0], 1))
    expect(t.log.prepared.map((p) => [p.modelId, p.keep])).toEqual([
      ['a', []],
      ['b', ['a']]
    ])
    expect(resumed.models?.map((m) => m.modelId)).toEqual(['a', 'b'])
    await t.pool.whenIdle()
    const final = t.stored.get(run.id)!
    expect(final.status).toBe('done')
    expect(final.items.map((i) => `${i.modelId}:${i.status}`)).toEqual(['a:solved', 'a:solved', 'b:solved', 'b:solved'])
    for (const r of t.log.runs.slice(2)) expect(r.instanceId).toBe(`inst-${itemOf(final, r.conversationId).modelId}`)
  })

  it('refuses to resume when a model is gone, its adapters changed, or the target is not this PC alone', async () => {
    let adapters: Record<string, PoolHost['adapters']> = { b: [{ name: 'lora', scale: 1 }] }
    const t = make({ behave: () => 'hang', prepareHosts: async (_t, id) => [modelHost(id, { adapters: adapters[id] })] })
    const run = await t.pool.start(multiRequest(1, 'all'))
    expect(run.models?.[1].adapters).toEqual([{ name: 'lora', scale: 1 }])
    await t.waitFor(() => t.log.runs.length === 2)
    t.pool.stop('now')
    await t.pool.whenIdle()
    t.stored.set(run.id, cleanRun(JSON.parse(JSON.stringify(t.stored.get(run.id)))) as BatchRun)
    expect(t.stored.get(run.id)!.models?.[1].adapters).toEqual([{ name: 'lora', scale: 1 }])

    t.deps.modelInfo = (id) => (id === 'b' ? undefined : { name: id, kind: 'local' })
    t.log.prepared.length = 0
    await expect(t.pool.resume(run.id, target([0], 1))).rejects.toThrow('B is no longer in your models, so this run cannot use it.')
    expect(t.log.prepared).toEqual([])
    t.deps.modelInfo = (id) => ({ name: id, kind: 'local' })
    await expect(t.pool.resume(run.id, target([0, 3], 1))).rejects.toThrow('Several models can only run on this PC.')
    adapters = {}
    await expect(t.pool.resume(run.id, target([0], 1))).rejects.toThrow('B used other adapters in this run (+ lora x1).')
    expect(t.pool.busy).toBe(false)
    adapters = { b: [{ name: 'lora', scale: 1 }] }
    await t.pool.resume(run.id, target([0], 1))
    t.pool.stop('now')
    await t.pool.whenIdle()
  })

  it('an old saved run without the new fields loads and resumes as before', async () => {
    const t = make()
    const old = {
      id: 'old-run',
      label: 'base',
      createdAt: 5,
      status: 'running',
      modelId: 'm/model.gguf',
      modelName: 'model',
      contextLength: 131072,
      maxToolRounds: 80,
      kitDir: 'C:\\kit',
      options: DEFAULT_BATCH_OPTIONS,
      items: [
        { taskId: 't01', family: 'xor', tier: 'easy', attempt: 1, status: 'solved', conversationId: 'c1', host: 'This PC' },
        { taskId: 't02', family: 'xor', tier: 'easy', attempt: 1, status: 'running', startedAt: 7 }
      ],
      target: DEFAULT_BATCH_TARGET,
      hosts: [{ label: 'This PC', dollarsPerHour: 0 }]
    }
    const loaded = settleRun(cleanRun(old)!)
    expect(loaded.models).toBeUndefined()
    expect(loaded.split).toBeUndefined()
    expect(loaded.items.map((i) => [i.status, i.modelId])).toEqual([
      ['solved', undefined],
      ['pending', undefined]
    ])
    expect(summarizeByModel(loaded)).toEqual([])
    t.stored.set(old.id, loaded)
    await t.pool.resume(old.id, DEFAULT_BATCH_TARGET)
    await t.pool.whenIdle()
    // Prepared exactly as before (no keep list), the session run as the run's model.
    expect(t.log.prepared.map((p) => [p.modelId, p.args])).toEqual([['m/model.gguf', 3]])
    expect(t.log.runs.map((r) => [r.taskId, r.modelId])).toEqual([['t02', 'm/model.gguf']])
    const final = t.stored.get(old.id)!
    expect(final.status).toBe('done')
    expect(final.models).toBeUndefined()
    expect(final.items.every((i) => i.modelId === undefined)).toBe(true)
    // A single-model start passes no keep list either.
    const t2 = make()
    await t2.pool.start(request(1))
    await t2.pool.whenIdle()
    expect(t2.log.prepared[0].args).toBe(3)
  })
})

describe('skills in a batch run', () => {
  const run = async (options: Partial<BatchRun['options']>, n = 2) => {
    const specs: SessionSpec[] = []
    const t = make({ behave: (_id, _inst, spec) => (specs.push(spec), 'solved') })
    const started = await t.pool.start(request(n, DEFAULT_BATCH_TARGET, { options: cleanBatchOptions({ ...DEFAULT_BATCH_OPTIONS, ...options }) }))
    await t.pool.whenIdle()
    return { t, specs, id: started.id }
  }

  it('gives every session of a run with skills on the skills flag, and records it with the run', async () => {
    const { t, specs, id } = await run({ skills: true })
    expect(specs.map((s) => s.skills)).toEqual([true, true])
    expect(t.stored.get(id)!.options.skills).toBe(true)
  })

  it('gives sessions of a run with skills off, or an older run without the option, no skills', async () => {
    for (const options of [{}, { skills: false }]) {
      const { t, specs, id } = await run(options)
      expect(specs.map((s) => s.skills)).toEqual([false, false])
      expect(t.stored.get(id)!.options.skills).toBeUndefined()
    }
  })

  it('reads a saved run without the option as off and keeps skills on a saved run that has it', () => {
    const base = { id: 'r', label: '', createdAt: 1, status: 'done', modelId: 'm', modelName: 'm', contextLength: null, maxToolRounds: 80, kitDir: 'k', items: [] }
    const old = cleanRun({ ...base, options: { family: '', onlyUnsolved: false, maxTasks: 0, attempts: 1, minutesPerTask: 30 } })!
    expect(old.options.skills).toBeUndefined()
    const on = cleanRun({ ...base, options: { ...DEFAULT_BATCH_OPTIONS, skills: true } })!
    expect(on.options.skills).toBe(true)
  })

  it('keeps the run setting when it is resumed', async () => {
    const specs: SessionSpec[] = []
    let phase: 'hang' | 'solved' = 'hang'
    const t = make({ behave: (_id, _inst, spec) => (specs.push(spec), phase) })
    const started = await t.pool.start(request(2, DEFAULT_BATCH_TARGET, { options: { ...DEFAULT_BATCH_OPTIONS, skills: true } }))
    await t.waitFor(() => specs.length >= 1)
    t.pool.stop('now')
    await t.pool.whenIdle()
    expect(t.stored.get(started.id)!.status).toBe('stopped')
    phase = 'solved'
    specs.length = 0
    await t.pool.resume(started.id, DEFAULT_BATCH_TARGET)
    await t.pool.whenIdle()
    expect(specs.length).toBeGreaterThan(0)
    expect(specs.every((s) => s.skills === true)).toBe(true)
    expect(t.stored.get(started.id)!.options.skills).toBe(true)
  })

  it('passes the skills section through to the sessions it runs', async () => {
    const t = make()
    t.deps.skillsSection = async () => 'Skills\n- a: b'
    let seen: SessionDeps | null = null
    const inner = t.deps.runSession!
    t.deps.runSession = async (d, spec) => ((seen = d), inner(d, spec))
    await t.pool.start(request(1, DEFAULT_BATCH_TARGET, { options: { ...DEFAULT_BATCH_OPTIONS, skills: true } }))
    await t.pool.whenIdle()
    expect(await seen!.skillsSection!()).toBe('Skills\n- a: b')
  })
})

describe('function triage in a batch run', () => {
  const run = async (options: Partial<BatchRun['options']>, n = 2) => {
    const specs: SessionSpec[] = []
    const t = make({ behave: (_id, _inst, spec) => (specs.push(spec), 'solved') })
    const started = await t.pool.start(request(n, DEFAULT_BATCH_TARGET, { options: cleanBatchOptions({ ...DEFAULT_BATCH_OPTIONS, ...options }) }))
    await t.pool.whenIdle()
    return { t, specs, id: started.id }
  }

  it('gives every session of a run with triage on the flag, and records it with the run', async () => {
    const { t, specs, id } = await run({ triage: true })
    expect(specs.map((s) => s.triage)).toEqual([true, true])
    expect(t.stored.get(id)!.options.triage).toBe(true)
  })

  it('gives sessions of a run with triage off, or an older run, none', async () => {
    for (const options of [{}, { triage: false }]) {
      const { t, specs, id } = await run(options)
      expect(specs.map((s) => s.triage)).toEqual([false, false])
      expect(t.stored.get(id)!.options.triage).toBeUndefined()
    }
  })
})
