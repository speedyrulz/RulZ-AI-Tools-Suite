// The batch API for other apps: the adapter override, the pool's handling of it, the service behind
// /v1/re/sets and /v1/re/batches (with a fake pool, generator and kit), and the HTTP rules (auth, Origin, Host, LAN).
import http from 'node:http'
import { describe, expect, it } from 'vitest'
import { cleanBatchOptions, cleanBatchRun, DEFAULT_BATCH_OPTIONS, type BatchRun, type BatchStop } from '@shared/batch'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { BatchStartRequest } from '@shared/ipc'
import { DEFAULT_BATCH_TARGET } from '@shared/remote'
import type { AdapterEntry, Conversation, LoadConfig, LoadedInstance, ModelEntry, RePracticeInfo, RePracticeTask } from '@shared/types'
import { cleanOverride, loadedMatches, loadWithOverride, overrideToLoad, settleAdapters } from '../src/main/re/adapterOverride'
import { BatchApiError, ReBatchService, type BatchApiDeps, type BatchPool, type ReBatchApi } from '../src/main/re/batchApi'
import { cleanRun } from '../src/main/re/batches'
import { PracticePool, type PoolDeps, type PoolHost } from '../src/main/re/pool'
import type { SessionDeps, SessionResult, SessionSpec } from '../src/main/re/session'
import { ApiServer } from '../src/main/server/apiServer'

// ---------- fixtures ----------

const model = (o: Partial<ModelEntry> = {}): ModelEntry =>
  ({
    id: 'Q/qwen3-8b.gguf',
    name: 'qwen3-8b',
    folder: 'Q',
    path: 'C:\\LLM\\Q\\qwen3-8b.gguf',
    files: [],
    sizeBytes: 1,
    info: { architecture: 'qwen3', name: 'Qwen3 8B', contextLength: 40960 },
    modifiedAt: 0,
    ...o
  }) as unknown as ModelEntry

const adapter = (name: string, o: Partial<AdapterEntry> = {}): AdapterEntry =>
  ({ id: `lora/${name}.gguf`, name, path: `C:\\LLM\\lora\\${name}.gguf`, sizeBytes: 100, architecture: 'qwen3', info: null, modifiedAt: 0, ...o }) as AdapterEntry

const task = (id: string, set = 'fresh-1', family = 'xor'): RePracticeTask => ({ id, family, tier: 'easy', binary: `${id}.exe`, prompt: 'Solve {exe}', set })

const practiceInfo = (): RePracticeInfo => ({
  kitDir: 'C:\\kit',
  tasks: [task('a1'), task('a2', 'fresh-1', 'pe'), task('o1', 'original')],
  sets: [
    { id: 'original', label: 'Original', count: 1, families: ['xor'] },
    { id: 'fresh-1', label: 'Fresh', count: 2, families: ['xor', 'pe'], seed: 7, created: '2026-12-05' }
  ]
})

// ---------- the override helpers ----------

describe('the adapter override', () => {
  const names = ['step3', 'step4']
  it('accepts names from adapter_choices only, once each, with strengths in range', () => {
    expect(cleanOverride(undefined, names)).toEqual({ ok: true, adapters: [] })
    expect(cleanOverride([], names)).toEqual({ ok: true, adapters: [] })
    expect(cleanOverride([{ name: 'step3' }, { name: 'step4', scale: 0.5 }], names)).toEqual({ ok: true, adapters: [{ name: 'step3', scale: 1 }, { name: 'step4', scale: 0.5 }] })
    for (const bad of ['x', {}, [{ name: 'nope' }], [{ name: 'C:\\evil.gguf' }], [{ name: 'step3' }, { name: 'step3' }], [{ name: 'step3', scale: 9 }], [{ name: 'step3', scale: '1' }], [{ scale: 1 }], [1]]) {
      expect(cleanOverride(bad, names).ok, JSON.stringify(bad)).toBe(false)
    }
    const unknown = cleanOverride([{ name: '../../x' }], names)
    expect(unknown.ok === false && unknown.error).toMatch(/not one of this model's adapter_choices/)
    expect(cleanOverride([1, 2, 3, 4, 5].map((i) => ({ name: `a${i}` })), ['a1', 'a2', 'a3', 'a4', 'a5']).ok).toBe(false)
  })

  it('maps names to library files and refuses a missing or ambiguous one', () => {
    const m = model()
    const entries = [adapter('step3'), adapter('twin'), adapter('twin', { id: 'other/twin.gguf' }), adapter('wrongarch', { architecture: 'llama' })]
    expect(overrideToLoad([{ name: 'step3', scale: 0.8 }], m, entries)).toEqual({ ok: true, load: [{ id: 'lora/step3.gguf', scale: 0.8 }] })
    const twin = overrideToLoad([{ name: 'twin', scale: 1 }], m, entries)
    expect(twin.ok === false && twin.error).toMatch(/Two adapter files are called "twin"/)
    expect(overrideToLoad([{ name: 'wrongarch', scale: 1 }], m, entries).ok).toBe(false)
  })
})

describe('loadWithOverride and settleAdapters', () => {
  const m = model()
  const entries = [adapter('step3')]
  const inst = (adapters: { name: string; scale: number }[], id = 'i1'): LoadedInstance =>
    ({ instanceId: id, modelId: m.id, status: 'ready', adapters: adapters.map((a) => ({ id: `lora/${a.name}.gguf`, name: a.name, path: '', scale: a.scale })), config: DEFAULT_LOAD_CONFIG }) as unknown as LoadedInstance

  function rig(_ready: LoadedInstance | undefined, saved: LoadConfig = { ...DEFAULT_LOAD_CONFIG, adapters: [] }) {
    const calls: LoadConfig[] = []
    const base = structuredClone(saved)
    const deps = {
      load: async (config: LoadConfig) => {
        calls.push(config)
        // The load skips files that could not be passed to llama-server, as the real one does.
        return inst((config.adapters ?? []).map((a) => ({ name: a.id.replace(/^lora\//, '').replace(/\.gguf$/, ''), scale: a.scale })))
      },
      base: () => base,
      adapters: () => entries
    }
    return { calls, base, deps, saved }
  }

  it('reloads a model that has other adapters with the override and leaves the saved settings alone', async () => {
    const r = rig(inst([]))
    const out = await loadWithOverride(m, [{ name: 'step3', scale: 1 }], null, r.deps)
    expect(r.calls).toHaveLength(1)
    expect(r.calls[0].adapters).toEqual([{ id: 'lora/step3.gguf', scale: 1 }])
    expect(out.adapters.map((a) => a.name)).toEqual(['step3'])
    expect(loadedMatches(out.adapters, [{ name: 'step3', scale: 1 }])).toBe(true)
    // Never saved: the settings object the pool read from is as it was, and the load got its own copy.
    expect(r.base.adapters).toEqual([])
    expect(r.calls[0]).not.toBe(r.base)
  })

  it('always asks for one load of the saved settings plus the run\'s adapters, whatever is loaded', async () => {
    // The instance manager reuses an instance whose config is exactly this and reloads any other, so a model loaded
    // earlier with another context or adapters can never make the two arms of a comparison run differently.
    const saved = { ...DEFAULT_LOAD_CONFIG, adapters: [], contextLength: 16384 }
    for (const adapters of [[], [{ name: 'step3', scale: 1 }]]) {
      const r = rig(inst([]), saved)
      const out = await loadWithOverride(m, adapters, null, r.deps)
      expect(r.calls).toHaveLength(1)
      expect(r.calls[0]).toEqual({ ...saved, adapters: adapters.map((a) => ({ id: `lora/${a.name}.gguf`, scale: a.scale })) })
      expect(r.calls[0].contextLength).toBe(16384)
      expect(out.adapters.map((a) => a.name)).toEqual(adapters.map((a) => a.name))
    }
    // A new parallel/context load is part of that config.
    const par = rig(undefined)
    await loadWithOverride(m, [{ name: 'step3', scale: 1 }], { parallel: 2, contextLength: 65536 }, par.deps)
    expect(par.calls[0]).toMatchObject({ parallel: 2, contextLength: 65536 })
  })

  it('refuses a model that came up without all its adapters', async () => {
    const r = rig(undefined)
    r.deps.load = async () => inst([])
    await expect(loadWithOverride(m, [{ name: 'step3', scale: 1 }], null, r.deps)).rejects.toThrow(/could not all be loaded/)
    await expect(loadWithOverride(m, [{ name: 'gone', scale: 1 }], null, rig(undefined).deps)).rejects.toThrow(/not one of/)
  })

  it('unloads at the end only what the saved settings do not describe', async () => {
    const unloaded: string[] = []
    const deps = (loaded: LoadedInstance[], saved: { name: string; scale: number }[]) => ({
      loaded: () => loaded,
      saved: () => saved,
      unload: async (id: string) => void unloaded.push(id)
    })
    expect(await settleAdapters(m.id, deps([inst([{ name: 'step3', scale: 1 }], 'a')], []))).toBe(1)
    expect(unloaded).toEqual(['a'])
    unloaded.length = 0
    expect(await settleAdapters(m.id, deps([inst([], 'b')], []))).toBe(0)
    expect(await settleAdapters(m.id, deps([inst([{ name: 'step3', scale: 1 }], 'c')], [{ name: 'step3', scale: 1 }]))).toBe(0)
    // Loaded plain while the settings want an adapter: it differs too.
    expect(await settleAdapters(m.id, deps([inst([], 'd')], [{ name: 'step3', scale: 1 }]))).toBe(1)
    expect(unloaded).toEqual(['d'])
  })
})

// ---------- the pool with an override ----------

describe('the pool with an API override', () => {
  const host = (adapters: PoolHost['adapters']): PoolHost => ({ instanceId: 'inst-1', hostLabel: 'This PC', dollarsPerHour: 0, modelName: 'qwen3-8b', contextLength: 16384, adapters })

  function make(o: { adapters?: PoolHost['adapters']; busy?: string | null; openScopeFails?: boolean; failAfterLoad?: boolean; endThrows?: boolean } = {}) {
    const log = { prepared: [] as unknown[][], settled: [] as string[], ended: [] as BatchRun[], saves: [] as BatchRun[] }
    const stored = new Map<string, BatchRun>()
    let n = 0
    const deps: PoolDeps = {
      now: () => 1_000_000,
      sleep: async () => undefined,
      uid: () => `u${++n}`,
      store: {
        save: async (run) => {
          stored.set(run.id, structuredClone(run))
          log.saves.push(structuredClone(run))
        },
        get: async (id) => stored.get(id)
      },
      conversations: { own: () => undefined, release: () => undefined, savePool: async (c) => ({ id: c.id }) as never, get: async () => null },
      events: {
        batchChanged: (_run, active) => {
          if (o.endThrows && !active) throw new Error('the window is gone')
        },
        poolChats: () => undefined, chatLive: () => undefined, conversationSaved: () => undefined
      },
      busy: () => o.busy ?? null,
      prepareHosts: async (...args) => {
        log.prepared.push(args)
        if (o.busy) throw new Error(o.busy)
        // The load happened (the model is up with the adapters) but the check of what came up refuses the run.
        if ((o as { failAfterLoad?: boolean }).failAfterLoad) throw new Error('The adapters could not all be loaded (see the model log). The run did not start.')
        const override = args[4]
        return [host(override ? override.map((a) => ({ ...a })) : o.adapters)]
      },
      settleAdapters: async (id) => void log.settled.push(id),
      useHost: () => () => undefined,
      servers: () => [],
      openScope: () => {
        if (o.openScopeFails || (o as { openScope?: boolean }).openScope) throw new Error('no scope')
        return { beginTask: () => undefined, callTool: async () => ({ text: '', isError: false }), close: async () => undefined }
      },
      settings: () => ({ re: { maxToolRounds: 80, collect: true, kitDir: 'C:\\kit' } }) as never,
      chat: { start: async () => undefined, abort: () => undefined, releaseTurn: () => undefined },
      instance: () => ({ hasVision: false }),
      instanceState: () => 'ready',
      prepare: async (_k, id) => ({ target: `C:\\w\\${id}.exe`, prompt: 'p', family: 'xor', tier: 'easy' }),
      grade: async () => ({ answer: '1', passed: true, expected: '1' }),
      onEnded: (run) => void log.ended.push(run),
      staggerMs: 0,
      runSession: async (_d: SessionDeps, spec: SessionSpec): Promise<SessionResult> =>
        ({
          timedOut: false,
          lost: false,
          aborted: null,
          replyAt: 1,
          end: 'done',
          conversation: {
            id: spec.conversationId,
            messages: [{ id: 'm', role: 'assistant', content: 'ANSWER: 1', createdAt: 0, stats: { promptTokens: 10, predictedTokens: 1 } }],
            re: { target: 't', goal: 'g', collect: true, outcome: 'solved', autoGraded: true, practice: { taskId: spec.practice.taskId, family: 'xor', tier: 'easy', answer: '1', expected: '1' } }
          } as unknown as Conversation
        }) as SessionResult
    }
    return { pool: new PracticePool(deps), log, stored, deps, fail: o as { openScopeFails?: boolean } & { openScope?: boolean } }
  }

  const request = (extra: Partial<BatchStartRequest> = {}): BatchStartRequest => ({
    tasks: [task('a1'), task('a2')],
    options: DEFAULT_BATCH_OPTIONS,
    label: 'arm',
    kitDir: 'C:\\kit',
    modelId: 'Q/qwen3-8b.gguf',
    solved: [],
    target: DEFAULT_BATCH_TARGET,
    ...extra
  })

  it('applies the override when it loads, records it, and settles the model when the run ends', async () => {
    const t = make()
    const run = await t.pool.start(request({ api: { setId: 'fresh-1', adapters: [{ name: 'step3', scale: 1 }] } }))
    expect(t.log.prepared[0][4]).toEqual([{ name: 'step3', scale: 1 }])
    expect(run).toMatchObject({ source: 'api', setId: 'fresh-1', adapters: [{ name: 'step3', scale: 1 }] })
    await t.pool.whenIdle()
    expect(t.log.settled).toEqual(['Q/qwen3-8b.gguf'])
    expect(t.stored.get(run.id)).toMatchObject({ status: 'done', source: 'api', setId: 'fresh-1' })
  })

  it('an empty override is still an override ([] = plain), and a window run has none and settles nothing', async () => {
    const t = make({ adapters: [{ name: 'loaded', scale: 1 }] })
    const run = await t.pool.start(request({ api: { setId: 'original', adapters: [] } }))
    expect(t.log.prepared[0]).toHaveLength(5)
    expect(t.log.prepared[0][4]).toEqual([])
    expect(run.adapters).toBeUndefined()
    await t.pool.whenIdle()
    expect(t.log.settled).toHaveLength(1)

    const w = make({ adapters: [{ name: 'loaded', scale: 1 }] })
    const wrun = await w.pool.start(request())
    expect(w.log.prepared[0]).toHaveLength(3)
    expect(wrun.source).toBeUndefined()
    await w.pool.whenIdle()
    expect(w.log.settled).toEqual([])
  })

  it('re-applies the recorded adapters on resume (and none for [])', async () => {
    const t = make()
    const run = await t.pool.start(request({ api: { setId: 'fresh-1', adapters: [{ name: 'step3', scale: 0.8 }] } }))
    await t.pool.whenIdle()
    // Make it resumable: one task never had its try.
    const saved = t.stored.get(run.id)!
    t.stored.set(run.id, { ...saved, status: 'stopped', items: saved.items.map((i, k) => (k === 0 ? { ...i, status: 'pending' as const } : i)) })
    t.log.prepared.length = 0
    t.log.settled.length = 0
    await t.pool.resume(run.id, DEFAULT_BATCH_TARGET)
    expect(t.log.prepared[0][4]).toEqual([{ name: 'step3', scale: 0.8 }])
    await t.pool.whenIdle()
    expect(t.log.settled).toHaveLength(1)

    const plain = make()
    const prun = await plain.pool.start(request({ api: { setId: 'fresh-1', adapters: [] } }))
    await plain.pool.whenIdle()
    const psaved = plain.stored.get(prun.id)!
    plain.stored.set(prun.id, { ...psaved, status: 'stopped', items: psaved.items.map((i, k) => (k === 0 ? { ...i, status: 'pending' as const } : i)) })
    plain.log.prepared.length = 0
    await plain.pool.resume(prun.id, DEFAULT_BATCH_TARGET)
    expect(plain.log.prepared[0][4]).toEqual([])
  })

  it('settles when the run fails after the model was loaded, but not when nothing was loaded', async () => {
    const failed = make({ openScopeFails: true })
    await expect(failed.pool.start(request({ api: { setId: 'fresh-1', adapters: [{ name: 'step3', scale: 1 }] } }))).rejects.toThrow('no scope')
    expect(failed.log.settled).toEqual(['Q/qwen3-8b.gguf'])
    const busy = make({ busy: 'A reply is still being written on this PC.' })
    await expect(busy.pool.start(request({ api: { setId: 'fresh-1', adapters: [{ name: 'step3', scale: 1 }] } }))).rejects.toThrow(/reply is still/)
    expect(busy.log.settled).toEqual([])
  })

  it('settles when a resume fails after the model was loaded with the recorded adapters', async () => {
    const t = make({ openScopeFails: false })
    const run = await t.pool.start(request({ api: { setId: 'fresh-1', adapters: [{ name: 'step3', scale: 1 }] } }))
    await t.pool.whenIdle()
    const saved = t.stored.get(run.id)!
    t.stored.set(run.id, { ...saved, status: 'stopped', items: saved.items.map((i, k) => (k === 0 ? { ...i, status: 'pending' as const } : i)) })
    t.log.settled.length = 0
    t.fail.openScope = true
    await expect(t.pool.resume(run.id, DEFAULT_BATCH_TARGET)).rejects.toThrow('no scope')
    expect(t.log.settled).toEqual(['Q/qwen3-8b.gguf'])
  })

  it('a client that starts its next run when the last one reads done is not refused while the model is settled', async () => {
    const t = make()
    let release!: () => void
    const gate = new Promise<void>((r) => (release = r))
    t.deps.settleAdapters = async (id) => {
      t.log.settled.push(id)
      await gate
    }
    const svc = new ReBatchService({
      kitDir: () => 'C:\\kit',
      practice: async () => practiceInfo(),
      generator: { running: false, listFamilies: async () => [], generate: async () => ({ setId: '' }) },
      pool: t.pool,
      store: { get: async (id) => t.stored.get(id), list: async () => [...t.stored.values()] },
      models: () => [model()],
      adapters: () => [adapter('step3')],
      changed: () => undefined,
      uid: () => 'x'
    })
    const body = { label: 'a', setId: 'fresh-1', modelId: 'qwen3-8b', adapters: [{ name: 'step3' }], options: {} }
    const first = await svc.startBatch(body)
    // The run is done as far as a client can read it, while the pool still settles the model.
    for (let i = 0; i < 200 && (await svc.getBatch(first.id)).status !== 'done'; i++) await new Promise((r) => setTimeout(r, 2))
    expect((await svc.getBatch(first.id)).status).toBe('done')
    await new Promise((r) => setTimeout(r, 5))
    expect(t.pool.busy).toBe(true)
    expect(t.pool.activeId).toBeNull()
    let second: { id: string } | null = null
    const pending = svc.startBatch({ ...body, adapters: [] }).then((r) => (second = r))
    await new Promise((r) => setTimeout(r, 20))
    // Waiting, not refused, and nothing was started yet.
    expect(second).toBeNull()
    expect(t.log.prepared).toHaveLength(1)
    release()
    await pending
    expect(second).not.toBeNull()
    expect(t.log.prepared).toHaveLength(2)
    expect(t.log.prepared[1][4]).toEqual([])
  })

  it('settles when the check of the loaded adapters fails (start and resume), and when closing the run throws', async () => {
    const t = make({ failAfterLoad: true })
    await expect(t.pool.start(request({ api: { setId: 'fresh-1', adapters: [{ name: 'step3', scale: 1 }] } }))).rejects.toThrow(/could not all be loaded/)
    expect(t.log.settled).toEqual(['Q/qwen3-8b.gguf'])
    // A resume of a run whose adapters were recorded: the same.
    const ok = make()
    const run = await ok.pool.start(request({ api: { setId: 'fresh-1', adapters: [{ name: 'step3', scale: 1 }] } }))
    await ok.pool.whenIdle()
    const saved = ok.stored.get(run.id)!
    ok.stored.set(run.id, { ...saved, status: 'stopped', items: saved.items.map((i, k) => (k === 0 ? { ...i, status: 'pending' as const } : i)) })
    ok.log.settled.length = 0
    ;(ok.fail as { failAfterLoad?: boolean }).failAfterLoad = true
    await expect(ok.pool.resume(run.id, DEFAULT_BATCH_TARGET)).rejects.toThrow(/could not all be loaded/)
    expect(ok.log.settled).toEqual(['Q/qwen3-8b.gguf'])
    // Closing the run fails (telling the window throws): the model is settled all the same.
    const closing = make({ endThrows: true })
    await closing.pool.start(request({ api: { setId: 'fresh-1', adapters: [{ name: 'step3', scale: 1 }] } }))
    await closing.pool.whenIdle()
    expect(closing.log.settled).toEqual(['Q/qwen3-8b.gguf'])
  })

  it('through the real pool and the override loader, nothing is ever saved to the model settings', async () => {
    const m = model()
    const saved: LoadConfig = { ...DEFAULT_LOAD_CONFIG, adapters: [] }
    const saves: unknown[] = []
    const loads: LoadConfig[] = []
    let current: LoadedInstance | undefined
    const instances = {
      load: async (config: LoadConfig) => {
        loads.push(config)
        current = { instanceId: 'i' + loads.length, modelId: m.id, status: 'ready', config, contextLength: 16384, adapters: (config.adapters ?? []).map((a) => ({ id: a.id, name: a.id.replace(/^lora\//, '').replace(/\.gguf$/, ''), path: '', scale: a.scale })) } as unknown as LoadedInstance
        return current
      },
      unload: async () => void (current = undefined)
    }
    const t = make()
    t.deps.prepareHosts = async (_t, _m, load, _k, adapters) => {
      const inst = await loadWithOverride(m, adapters ?? [], load, { load: instances.load, base: () => saved, adapters: () => [adapter('step3')] })
      return [{ instanceId: inst.instanceId, hostLabel: 'This PC', dollarsPerHour: 0, modelName: 'qwen3-8b', contextLength: 16384, adapters: inst.adapters.map((a) => ({ name: a.name, scale: a.scale })) }]
    }
    t.deps.settleAdapters = (id) =>
      settleAdapters(id, { loaded: () => (current ? [current] : []), saved: () => [], unload: async () => void (await instances.unload()) }).then(() => undefined)
    // (the saved settings have no write path here at all: a save would be a call on a dependency that does not exist)
    const pool = new PracticePool(t.deps)
    await pool.start(request({ api: { setId: 'fresh-1', adapters: [{ name: 'step3', scale: 1 }] } }))
    await pool.whenIdle()
    expect(loads).toHaveLength(1)
    expect(loads[0].adapters).toEqual([{ id: 'lora/step3.gguf', scale: 1 }])
    expect(saved.adapters).toEqual([])
    expect(saves).toEqual([])
    // The model stayed loaded with an adapter the settings do not describe: it is unloaded when the run ends.
    expect(current).toBeUndefined()
    // A plain run on a model the settings describe as plain stays loaded.
    await pool.start(request({ api: { setId: 'fresh-1', adapters: [] } }))
    await pool.whenIdle()
    expect(loads[1].adapters).toEqual([])
    expect(current).toBeDefined()
  })

  it('keeps source and setId in a saved run', () => {
    const run = { id: 'r1', label: 'x', createdAt: 1, status: 'done', modelId: 'm', modelName: 'm', contextLength: 1, maxToolRounds: 80, kitDir: '', options: cleanBatchOptions({}), items: [], source: 'api', setId: 'fresh-1', adapters: [{ name: 'step3', scale: 1 }] }
    expect(cleanBatchRun(run)).toMatchObject({ source: 'api', setId: 'fresh-1' })
    expect(cleanRun(run)).toMatchObject({ source: 'api', setId: 'fresh-1', adapters: [{ name: 'step3', scale: 1 }] })
    expect(cleanBatchRun({ ...run, source: 'window', setId: '' })).not.toHaveProperty('source')
  })
})

// ---------- the service ----------

describe('ReBatchService', () => {
  const runOf = (o: Partial<BatchRun> = {}): BatchRun => ({
    id: 'run1',
    label: 'base',
    createdAt: 5,
    status: 'running',
    modelId: 'Q/qwen3-8b.gguf',
    modelName: 'qwen3-8b',
    contextLength: 16384,
    maxToolRounds: 80,
    kitDir: 'C:\\kit',
    options: cleanBatchOptions({}),
    source: 'api',
    setId: 'fresh-1',
    adapters: [{ name: 'step3', scale: 1 }],
    items: [
      { taskId: 'a1', family: 'xor', tier: 'easy', attempt: 1, status: 'solved', answer: '1', ms: 5, toolRounds: 3 },
      { taskId: 'a2', family: 'pe', tier: 'easy', attempt: 1, status: 'running' }
    ],
    ...o
  })

  function make(o: { models?: ModelEntry[]; busy?: boolean; starting?: boolean; running?: boolean; info?: RePracticeInfo; startFails?: string; kitDir?: string; slowFamilies?: boolean } = {}) {
    const started: BatchStartRequest[] = []
    const stops: BatchStop[] = []
    const generated: { kitDir: string; req: unknown; resolve: (id: string) => void; reject: (e: Error) => void; progress: (p: { done: number; total: number; line: string }) => void }[] = []
    let n = 0
    let live: BatchRun | null = null
    let active: string | null = null
    const saved = new Map<string, BatchRun>()
    const changes: number[] = []
    const pool: BatchPool = {
      get busy() {
        return o.busy ?? false
      },
      get activeId() {
        return active
      },
      get isStarting() {
        return o.starting ?? false
      },
      get stopping() {
        return null
      },
      get lastRun() {
        return live
      },
      whenIdle: async () => undefined,
      start: async (req) => {
        if (o.startFails) throw new Error(o.startFails)
        started.push(req)
        live = runOf({ id: `run${started.length}`, label: req.label, options: req.options, adapters: req.api?.adapters.length ? req.api.adapters : undefined, setId: req.api?.setId })
        active = live.id
        return live
      },
      stop: (m) => void stops.push(m)
    }
    let releaseFamilies: () => void = () => undefined
    const familiesGate = new Promise<void>((r) => (releaseFamilies = r))
    const deps: BatchApiDeps = {
      kitDir: () => o.kitDir ?? 'C:\\kit',
      practice: async () => o.info ?? practiceInfo(),
      generator: {
        get running() {
          return o.running ?? false
        },
        listFamilies: async () => {
          if (o.slowFamilies) await familiesGate
          return ['pe', 'xor']
        },
        generate: (kitDir, req, progress) =>
          new Promise((resolve, reject) => {
            generated.push({ kitDir, req, progress, resolve: (setId) => resolve({ setId }), reject })
          })
      },
      pool,
      store: { get: async (id) => saved.get(id), list: async () => [...saved.values()] },
      models: () => o.models ?? [model()],
      adapters: () => [adapter('step3'), adapter('step4')],
      changed: () => void changes.push(1),
      uid: () => `job${++n}`
    }
    return { svc: new ReBatchService(deps), releaseFamilies: () => releaseFamilies(), started, stops, generated, saved, changes, setLive: (r: BatchRun | null, a: string | null = null) => ((live = r), (active = a)) }
  }

  const body = (extra: Record<string, unknown> = {}): Record<string, unknown> => ({
    label: 'arm A',
    setId: 'fresh-1',
    modelId: 'qwen3-8b',
    adapters: [{ name: 'step3', scale: 1 }],
    options: { attempts: 2, maxTasks: 3, minutesPerTask: 10 },
    ...extra
  })
  const fails = async (p: Promise<unknown>, status: number, text: RegExp): Promise<void> => {
    const e = await p.then(() => null, (x: unknown) => x)
    expect(e).toBeInstanceOf(BatchApiError)
    expect((e as BatchApiError).status).toBe(status)
    expect((e as BatchApiError).message).toMatch(text)
  }

  it('lists the kit\'s sets', async () => {
    const t = make()
    expect(await t.svc.listSets()).toEqual({
      object: 'list',
      data: [
        { id: 'original', label: 'Original', count: 1, families: ['xor'], seed: null, created: null },
        { id: 'fresh-1', label: 'Fresh', count: 2, families: ['xor', 'pe'], seed: 7, created: '2026-12-05' }
      ]
    })
    const empty = make({ info: { kitDir: 'C:\\kit', tasks: [], sets: [], error: 'No practice tasks yet.' } })
    expect(await empty.svc.listSets()).toMatchObject({ data: [], error: 'No practice tasks yet.' })
  })

  it('starts a batch with the override and the set\'s tasks, onlyUnsolved forced off, and answers its id', async () => {
    const t = make()
    expect(await t.svc.startBatch(body({ options: { attempts: 2, onlyUnsolved: true, skills: true, triage: true } }))).toEqual({ id: 'run1' })
    const req = t.started[0]
    expect(req.api).toEqual({ setId: 'fresh-1', adapters: [{ name: 'step3', scale: 1 }] })
    expect(req.modelId).toBe('Q/qwen3-8b.gguf')
    expect(req.tasks.map((x) => x.id)).toEqual(['a1', 'a2'])
    expect(req.options).toMatchObject({ attempts: 2, onlyUnsolved: false, skills: true, triage: true })
    expect(req.solved).toEqual([])
    expect(req.target).toEqual({ ...DEFAULT_BATCH_TARGET, hosts: [{ kind: 'local' }] })
    expect(req.moreModels).toBeUndefined()
    // No adapters = plain, as an explicit [] (an override), never "whatever is loaded".
    await t.svc.startBatch(body({ adapters: undefined }))
    expect(t.started[1].api?.adapters).toEqual([])
  })

  it('refuses what it should', async () => {
    const t = make()
    await fails(t.svc.startBatch(body({ label: '' })), 400, /label/)
    await fails(t.svc.startBatch(body({ setId: 5 })), 400, /setId/)
    await fails(t.svc.startBatch(body({ modelId: 'nope' })), 404, /not found/)
    await fails(t.svc.startBatch(body({ setId: 'zzz' })), 404, /no task set/)
    await fails(t.svc.startBatch(body({ adapters: [{ name: 'C:\\x\\evil.gguf' }] })), 400, /not one of this model's adapter_choices/)
    await fails(t.svc.startBatch(body({ adapters: [{ name: 'step3', scale: 50 }] })), 400, /strength/)
    await fails(t.svc.startBatch(body({ options: { attempts: 0 } })), 400, /attempts/)
    await fails(t.svc.startBatch(body({ options: { minutesPerTask: 'x' } })), 400, /minutesPerTask/)
    await fails(t.svc.startBatch(body({ options: { triage: 'yes' } })), 400, /options\.triage/)
    await fails(t.svc.startBatch(body({ options: [] })), 400, /options/)
    expect(t.started).toHaveLength(0)
    await fails(make({ busy: true }).svc.startBatch(body()), 409, /already running/)
    await fails(make({ startFails: 'A reply is still being written on this PC.' }).svc.startBatch(body()), 409, /reply is still/)
    // This PC only: a rental's or OpenRouter's model.
    await fails(make({ models: [model({ remote: { rentalId: 1 } as never })] }).svc.startBatch(body({ adapters: [] })), 409, /this PC only/)
    await fails(make({ models: [model({ id: 'openrouter/x/y', name: 'y', cloud: {} as never })] }).svc.startBatch(body({ modelId: 'openrouter/x/y', adapters: [] })), 409, /this PC only/)
    // A set without tasks.
    const none = make({ info: { ...practiceInfo(), tasks: [] } })
    await fails(none.svc.startBatch(body()), 400, /No practice tasks/)
  })

  it('reports a run with its adapters, context, set, options and every task\'s result', async () => {
    const t = make()
    t.setLive(runOf(), 'run1')
    const v = await t.svc.getBatch('run1')
    expect(v).toMatchObject({
      object: 're.batch',
      id: 'run1',
      status: 'running',
      source: 'api',
      adapters: [{ name: 'step3', scale: 1 }],
      modelName: 'qwen3-8b',
      contextLength: 16384,
      maxToolRounds: 80,
      setId: 'fresh-1',
      items: { total: 2, finished: 1 },
      summary: { solved: 1, scored: 1, total: 2 }
    })
    expect(v.options).toMatchObject({ onlyUnsolved: false })
    expect(v.tasks).toEqual([
      { taskId: 'a1', family: 'xor', tier: 'easy', attempt: 1, status: 'solved', finished: true, answer: '1', ms: 5, toolRounds: 3 },
      { taskId: 'a2', family: 'pe', tier: 'easy', attempt: 1, status: 'running', finished: false }
    ])
    // A saved run (not the pool's) is read from the store; unknown ids are 404, odd ids 400.
    t.setLive(null)
    t.saved.set('old', runOf({ id: 'old', status: 'done', adapters: undefined, source: undefined, setId: undefined }))
    expect(await t.svc.getBatch('old')).toMatchObject({ id: 'old', source: 'window', adapters: [], setId: null, status: 'done' })
    await fails(t.svc.getBatch('missing'), 404, /No such batch/)
    await fails(t.svc.getBatch('../x'), 400, /ids/)
  })

  it('lists runs newest first with the live one from the pool, and stops only the running one', async () => {
    const t = make()
    t.saved.set('old', runOf({ id: 'old', createdAt: 1, status: 'done' }))
    t.saved.set('run1', runOf({ id: 'run1', createdAt: 5, items: [] }))
    t.setLive(runOf({ id: 'run1', createdAt: 5 }), 'run1')
    const list = (await t.svc.listBatches()) as { active: string; data: { id: string; items: { total: number } }[] }
    expect(list.active).toBe('run1')
    expect(list.data.map((r) => r.id)).toEqual(['run1', 'old'])
    expect(list.data[0].items.total).toBe(2)

    expect(await t.svc.stopBatch('run1', {})).toEqual({ id: 'run1', stopping: 'after' })
    expect(await t.svc.stopBatch('run1', { mode: 'now' })).toEqual({ id: 'run1', stopping: 'now' })
    expect(t.stops).toEqual(['after', 'now'])
    await fails(t.svc.stopBatch('run1', { mode: 'later' }), 400, /after/)
    await fails(t.svc.stopBatch('old', {}), 409, /not running/)
    await fails(t.svc.stopBatch('nope', {}), 404, /No such/)
  })

  it('generates a set in the background: id at once, progress, the new set id, errors', async () => {
    const t = make()
    const { id } = await t.svc.startSet({ label: 'Fresh seed', perFamily: 3, seed: 99 })
    expect(id).toBe('job1')
    // The generator got the checked request: every family the kit lists, the seed fixed.
    expect(t.generated[0]).toMatchObject({ kitDir: 'C:\\kit', req: { label: 'Fresh seed', perFamily: 3, families: ['pe', 'xor'], seed: 99 } })
    expect(await t.svc.getSet(id)).toMatchObject({ object: 're.set.job', status: 'running', seed: 99, progress: { done: 0, total: 0 } })
    t.generated[0].progress({ done: 4, total: 6, line: 'x' })
    expect(await t.svc.getSet(id)).toMatchObject({ progress: { done: 4, total: 6 } })
    t.generated[0].resolve('fresh-seed-ab12')
    await new Promise((r) => setTimeout(r, 0))
    expect(await t.svc.getSet(id)).toMatchObject({ status: 'done', setId: 'fresh-seed-ab12' })
    expect(t.changes).toHaveLength(1)

    const bad = await t.svc.startSet({ label: 'Again', perFamily: 1, families: ['xor'] })
    t.generated[1].reject(new Error('The generator failed (exit code 1).'))
    await new Promise((r) => setTimeout(r, 0))
    expect(await t.svc.getSet(bad.id)).toMatchObject({ status: 'error', error: 'The generator failed (exit code 1).', families: ['xor'] })
    // An existing set is found by its own id; unknown ids are 404.
    expect(await t.svc.getSet('fresh-1')).toMatchObject({ object: 're.set', status: 'done', setId: 'fresh-1', count: 2, seed: 7 })
    await fails(t.svc.getSet('nope'), 404, /No such/)
  })

  it('takes the generator slot before it lists the families, so two requests cannot both pass', async () => {
    const t = make({ slowFamilies: true })
    const first = t.svc.startSet({ label: 'one', perFamily: 1 })
    await fails(t.svc.startSet({ label: 'two', perFamily: 1 }), 409, /already being generated/)
    t.releaseFamilies()
    await first
    expect(t.generated).toHaveLength(1)
    // The slot is free again once the first has handed over to the generator (or failed).
    await fails(t.svc.startSet({ label: 'bad', perFamily: 0 }), 400, /Tasks per family/)
  })

  it('refuses at once while another run is loading its model, and without a usable kit', async () => {
    await fails(make({ busy: true, starting: true }).svc.startBatch(body()), 409, /already running/)
    await fails(make({ kitDir: ' ' }).svc.startBatch(body()), 409, /No practice kit folder/)
    const broken = make({ info: { kitDir: 'C:\\kit', tasks: [], sets: [], error: 'No practice tasks in C:\\kit yet.' } })
    await fails(broken.svc.startBatch(body()), 409, /No practice tasks in C:/)
  })

  it('stops a run that begins after the caller went away', async () => {
    const t = make()
    const ctrl = new AbortController()
    ctrl.abort()
    await fails(t.svc.startBatch(body(), ctrl.signal), 409, /went away/)
    expect(t.stops).toEqual(['now'])
    const ok = make()
    await ok.svc.startBatch(body(), new AbortController().signal)
    expect(ok.stops).toEqual([])
  })

  it('checks a set request before it starts anything', async () => {
    const t = make()
    await fails(t.svc.startSet({ perFamily: 3 }), 400, /label/)
    await fails(t.svc.startSet({ label: 'x', perFamily: 0 }), 400, /Tasks per family/)
    await fails(t.svc.startSet({ label: 'x', perFamily: 2, families: ['nope'] }), 400, /no family called nope/)
    await fails(t.svc.startSet({ label: 'x', perFamily: 2, seed: -1 }), 400, /seed/)
    expect(t.generated).toHaveLength(0)
    await fails(make({ running: true }).svc.startSet({ label: 'x', perFamily: 2 }), 409, /already being generated/)
  })
})

// ---------- the HTTP rules ----------

describe('/v1/re/sets and /v1/re/batches over HTTP', () => {
  const freePort = async (): Promise<number> => {
    const s = http.createServer()
    await new Promise<void>((r) => s.listen(0, '127.0.0.1', () => r()))
    const port = (s.address() as { port: number }).port
    await new Promise<void>((r) => s.close(() => r()))
    return port
  }

  async function withServer(
    o: { bind?: 'localhost' | 'lan'; apiKey?: string; api?: ReBatchApi | null },
    fn: (c: { base: string; port: number; calls: string[]; saved: { count: number } }) => Promise<void>
  ): Promise<void> {
    const calls: string[] = []
    const saved = { count: 0 }
    const rec = <T>(name: string, v: T) => async (...args: unknown[]): Promise<T> => {
      calls.push(`${name} ${JSON.stringify(args)}`)
      return v
    }
    const api: ReBatchApi = {
      listSets: rec('listSets', { object: 'list' as const, data: [] }),
      startSet: rec('startSet', { id: 'job1' }),
      getSet: async (id) => {
        calls.push(`getSet ${id}`)
        if (id === 'nope') throw new BatchApiError(404, 'No such task set or set job.')
        return { object: 're.set.job', id, status: 'running', label: 'x', seed: 1, perFamily: 1, families: [], progress: { done: 0, total: 0 } }
      },
      startBatch: async (b) => {
        calls.push(`startBatch ${JSON.stringify(b)}`)
        if (b.label === 'busy') throw new BatchApiError(409, 'A batch run is already running.')
        if (b.label === 'bad') throw new BatchApiError(400, 'label must be a string.')
        return { id: 'run1' }
      },
      getBatch: rec('getBatch', { object: 're.batch' }),
      listBatches: rec('listBatches', { object: 'list', data: [] }),
      stopBatch: rec('stopBatch', { id: 'run1', stopping: 'after' as BatchStop })
    }
    const port = await freePort()
    const server = new ApiServer({
      instances: { list: () => [], readyFor: () => undefined, acquire: () => () => undefined, idleSince: () => null } as never,
      getModels: () => [],
      getSettings: () => ({ autoStart: false, port, bind: o.bind ?? 'localhost', apiKey: o.apiKey ?? '', cors: false, idleUnloadMinutes: 0, defaultModelId: '', unknownModelFallback: true }),
      getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
      // The override is never saved: a save of load settings during any batch call fails the test.
      setLoadDefaults: async () => void saved.count++,
      estimate: () => null,
      gpus: () => [],
      onStatus: () => undefined,
      onRequest: () => undefined,
      re: {
        enabled: () => false,
        record: () => undefined,
        session: async () => null,
        update: async () => ({}) as never,
        overview: async () => ({}) as never,
        preparePractice: async () => ({ target: '', prompt: '', family: '', tier: '' }),
        gradePractice: async () => ({ answer: null, passed: false, expected: '' }),
        setKit: async () => ({ kitDir: '', tasks: [], sets: [] }),
        ...(o.api === null ? {} : { batches: o.api ?? api })
      }
    })
    // A LAN bind listens on 0.0.0.0; the test reaches it on 127.0.0.1 all the same.
    await server.start()
    try {
      await fn({ base: `http://127.0.0.1:${port}`, port, calls, saved })
    } finally {
      await server.stop()
    }
  }

  const json = (body: unknown, headers: Record<string, string> = {}): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(body) })
  const viaHost = (port: number, path: string, host: string, method = 'GET'): Promise<{ status: number; body: string }> =>
    new Promise((resolve, reject) => {
      const req = http.request({ host: '127.0.0.1', port, path, method, headers: { Host: host, 'Content-Type': 'application/json' } }, (res) => {
        let body = ''
        res.on('data', (c) => (body += c))
        res.on('end', () => resolve({ status: res.statusCode ?? 0, body }))
      })
      req.on('error', reject)
      req.end(method === 'POST' ? '{}' : undefined)
    })

  it('routes every call to the service', async () => {
    await withServer({}, async ({ base, calls, saved }) => {
      expect(await (await fetch(`${base}/v1/re/sets`)).json()).toEqual({ object: 'list', data: [] })
      const gen = await fetch(`${base}/v1/re/sets`, json({ label: 'x', perFamily: 3 }))
      expect(gen.status).toBe(200)
      expect(await gen.json()).toEqual({ id: 'job1' })
      expect((await fetch(`${base}/v1/re/sets/job1`)).status).toBe(200)
      expect(await (await fetch(`${base}/v1/re/batches`)).json()).toEqual({ object: 'list', data: [] })
      const start = await fetch(`${base}/v1/re/batches`, json({ label: 'arm', setId: 's', modelId: 'm', adapters: [] }))
      expect(await start.json()).toEqual({ id: 'run1' })
      expect((await fetch(`${base}/v1/re/batches/run%2D1`)).status).toBe(200)
      // A malformed %-escape is the caller's mistake, not a server error.
      expect((await fetch(`${base}/v1/re/batches/%E0%A4%A`)).status).toBe(400)
      const stop = await fetch(`${base}/v1/re/batches/run1/stop`, json({ mode: 'now' }))
      expect(await stop.json()).toEqual({ id: 'run1', stopping: 'after' })
      expect(calls).toContain('stopBatch ["run1",{"mode":"now"}]')
      expect(calls).toContain('getBatch ["run-1"]')
      expect(calls.some((c) => c.startsWith('startBatch {"label":"arm"'))).toBe(true)
      // Wrong methods and shapes are 404s.
      for (const [method, path] of [['DELETE', '/v1/re/batches/run1'], ['GET', '/v1/re/batches/run1/stop'], ['POST', '/v1/re/batches/run1'], ['POST', '/v1/re/sets/x'], ['GET', '/v1/re/sets/a/b']]) {
        expect((await fetch(`${base}${path}`, { method, headers: { 'Content-Type': 'application/json' }, body: method === 'POST' ? '{}' : undefined })).status, `${method} ${path}`).toBe(404)
      }
      // The saved load settings are never touched by a batch call.
      expect(saved.count).toBe(0)
    })
  })

  it('maps the service\'s refusals to their statuses', async () => {
    await withServer({}, async ({ base }) => {
      const busy = await fetch(`${base}/v1/re/batches`, json({ label: 'busy' }))
      expect(busy.status).toBe(409)
      expect(await busy.json()).toMatchObject({ error: { type: 'invalid_request_error', message: 'A batch run is already running.' } })
      expect((await fetch(`${base}/v1/re/batches`, json({ label: 'bad' }))).status).toBe(400)
      const missing = await fetch(`${base}/v1/re/sets/nope`)
      expect(missing.status).toBe(404)
      expect(await missing.json()).toMatchObject({ error: { type: 'not_found_error' } })
      const notJson = await fetch(`${base}/v1/re/batches`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '[1]' })
      expect(notJson.status).toBe(400)
    })
  })

  it('wants the API key when one is set', async () => {
    await withServer({ apiKey: 'secret' }, async ({ base }) => {
      expect((await fetch(`${base}/v1/re/sets`)).status).toBe(401)
      expect((await fetch(`${base}/v1/re/batches`, json({ label: 'x' }))).status).toBe(401)
      const ok = await fetch(`${base}/v1/re/batches`, { headers: { Authorization: 'Bearer secret' } })
      expect(ok.status).toBe(200)
    })
  })

  it('refuses a web page: Origin on any call, a foreign Host on any call', async () => {
    await withServer({}, async ({ base, port, calls }) => {
      for (const path of ['/v1/re/sets', '/v1/re/sets/x', '/v1/re/batches', '/v1/re/batches/x']) {
        const get = await fetch(`${base}${path}`, { headers: { Origin: 'https://example.com' } })
        expect(get.status, path).toBe(403)
        expect(await get.json()).toMatchObject({ error: { type: 'permission_error' } })
        const rebound = await viaHost(port, path, 'evil.example.com')
        expect(rebound.status, path).toBe(403)
        expect(JSON.parse(rebound.body)).toMatchObject({ error: { message: 'Batch calls cannot come from a web page.' } })
      }
      for (const path of ['/v1/re/sets', '/v1/re/batches', '/v1/re/batches/x/stop']) {
        expect((await fetch(`${base}${path}`, json({}, { Origin: 'https://example.com' }))).status, path).toBe(403)
        expect((await viaHost(port, path, 'evil.example.com', 'POST')).status, path).toBe(403)
      }
      expect(calls).toEqual([])
    })
  })

  it('wants a JSON content type on POSTs', async () => {
    await withServer({}, async ({ base, calls }) => {
      for (const path of ['/v1/re/sets', '/v1/re/batches', '/v1/re/batches/x/stop']) {
        const r = await fetch(`${base}${path}`, { method: 'POST', headers: { 'Content-Type': 'text/plain' }, body: '{}' })
        expect(r.status, path).toBe(415)
        expect((await fetch(`${base}${path}`, { method: 'POST', body: '{}' })).status, path).toBe(415)
      }
      expect(calls).toEqual([])
    })
  })

  it('refuses POSTs on a network bind without an API key, but still reads', async () => {
    await withServer({ bind: 'lan' }, async ({ base, calls }) => {
      for (const path of ['/v1/re/sets', '/v1/re/batches', '/v1/re/batches/x/stop']) {
        const r = await fetch(`${base}${path}`, json({ label: 'x' }))
        expect(r.status, path).toBe(403)
        expect(await r.json()).toMatchObject({ error: { type: 'permission_error', message: expect.stringContaining('API key') } })
      }
      expect(calls).toEqual([])
      expect((await fetch(`${base}/v1/re/batches`)).status).toBe(200)
    })
    await withServer({ bind: 'lan', apiKey: 'k' }, async ({ base }) => {
      const r = await fetch(`${base}/v1/re/batches`, json({ label: 'arm' }, { Authorization: 'Bearer k' }))
      expect(r.status).toBe(200)
    })
  })

  it('answers 404 when the app has no batch service', async () => {
    await withServer({ api: null }, async ({ base }) => {
      expect((await fetch(`${base}/v1/re/sets`)).status).toBe(404)
      expect((await fetch(`${base}/v1/re/batches`, json({}))).status).toBe(404)
    })
  })
})
