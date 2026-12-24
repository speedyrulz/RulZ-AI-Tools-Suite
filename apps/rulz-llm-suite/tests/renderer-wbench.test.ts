/// <reference lib="dom" />
// Writing benchmark, renderer side: the shared busy check, the run loop with fake deps, the vote and
// what the vote panel may show. No component is rendered.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SAMPLING } from '../src/shared/defaults'
import type { InstanceAdapter } from '../src/shared/types'
import { BUILTIN_PROMPTS, newRun, type BenchCandidate, type WritingBenchRun } from '../src/shared/writingBench'
import {
  adaptersLoaded,
  applyVote,
  candidateSettings,
  pairToShow,
  pairView,
  requestAdapters,
  runProgress,
  runWbenchLoop,
  sameLoadConfig,
  type BenchReply,
  type BenchReplyInput,
  type BenchReplyResult,
  type WbenchDeps,
  type WbenchStop
} from '../src/renderer/src/lib/wbenchRunner'
import { gateFake } from './helpers/gateFake'

const invokeMock = vi.fn(async (_channel: string, ..._args: unknown[]) => undefined as unknown)
const apiListeners = new Map<string, (p: unknown) => void>()
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }) }))
vi.mock('../src/renderer/src/lib/api', () => ({
  invoke: (channel: string, ...args: unknown[]) => invokeMock(channel, ...args),
  on: (ch: string, fn: (p: unknown) => void) => (apiListeners.set(ch, fn), () => undefined),
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))

const cand = (id: string): BenchCandidate => ({ id, label: `Label ${id}`, modelId: `${id}.gguf`, modelName: id, adapters: [], sampling: DEFAULT_SAMPLING, load: null })

function makeRun(): WritingBenchRun {
  // 2 prompts x 2 candidates x 2 seeds = 8 outputs, grouped by candidate.
  return newRun({ label: 't', prompts: BUILTIN_PROMPTS.slice(0, 2), candidates: [cand('c1'), cand('c2')], seeds: [11, 22], maxTokens: 100 }, '2026-01-01T00:00:00.000Z', 'run1')
}

interface Rig {
  deps: WbenchDeps
  run: () => WritingBenchRun
  saves: WritingBenchRun[]
  prepared: string[]
  requests: BenchReplyInput[]
  stopping: { value: WbenchStop | null }
  busy: { value: string | null }
  texts: (string | null)[]
}

/** Fake deps. `reply` decides what each request returns. */
function rig(reply: (n: number, input: BenchReplyInput, rigRef: Rig) => BenchReply, start = makeRun()): Rig {
  let current = start
  const r = {
    saves: [] as WritingBenchRun[],
    prepared: [] as string[],
    requests: [] as BenchReplyInput[],
    stopping: { value: null as WbenchStop | null },
    busy: { value: null as string | null },
    texts: [] as (string | null)[]
  } as Rig
  r.run = () => current
  r.deps = {
    now: () => 1_700_000_000_000,
    sleep: (ms) => new Promise((res) => setTimeout(res, Math.min(ms, 2))),
    rand: () => 0.1,
    stopping: () => r.stopping.value,
    busyReason: () => r.busy.value,
    getRun: () => current,
    patchRun: (fn) => (current = fn(current)),
    save: async (run) => void r.saves.push(run),
    prepare: async (c) => {
      r.prepared.push(c.id)
      return { adapters: null }
    },
    startReply: (input) => {
      r.requests.push(input)
      return reply(r.requests.length, input, r)
    },
    onText: (k, t) => void r.texts.push(k === null ? null : t)
  }
  return r
}

const ok = (text = 'Some prose.', finish: BenchReplyResult['finish'] = 'stop'): BenchReply => ({ done: Promise.resolve({ text, error: null, stopped: false, finish }), abort: () => undefined })

describe('writing benchmark loop', () => {
  it('writes outputs in stored order, loads each candidate once, saves after every output and adds pairs', async () => {
    const r = rig((n) => ok(`text ${n}`))
    const res = await runWbenchLoop(r.deps)
    expect(res.error).toBeUndefined()
    expect(res.busy).toBeUndefined()
    // Order = stored order: candidate c1's four outputs, then c2's four.
    expect(r.requests.map((q) => q.modelId)).toEqual(['c1.gguf', 'c1.gguf', 'c1.gguf', 'c1.gguf', 'c2.gguf', 'c2.gguf', 'c2.gguf', 'c2.gguf'])
    expect(r.requests.map((q) => q.seed)).toEqual([11, 22, 11, 22, 11, 22, 11, 22])
    expect(r.requests.every((q) => q.maxTokens === 100)).toBe(true)
    // One load per candidate group.
    expect(r.prepared).toEqual(['c1', 'c2'])
    // One save per output, plus the final one.
    expect(r.saves.length).toBe(9)
    expect(r.saves[0].outputs.filter((o) => o.status === 'done')).toHaveLength(1)
    expect(r.saves[3].outputs.filter((o) => o.status === 'done')).toHaveLength(4)
    expect(r.saves[3].pairs).toHaveLength(0)
    // Pairs appear as soon as the second candidate's output for the same prompt and seed is done.
    expect(r.saves[4].pairs).toHaveLength(1)
    const end = r.run()
    expect(end.status).toBe('done')
    expect(end.pairs).toHaveLength(4)
    expect(end.outputs.every((o) => o.status === 'done' && o.finish === 'stop' && o.ms !== null)).toBe(true)
    expect(end.outputs[0].text).toBe('text 1')
    // The live text is cleared when the loop ends.
    expect(r.texts.at(-1)).toBeNull()
  })

  it('records a reply cut off at the token limit and a failed reply', async () => {
    const r = rig((n) =>
      n === 1
        ? ok('cut', 'length')
        : n === 2
          ? { done: Promise.resolve({ text: 'part', error: 'boom', stopped: false, finish: null }), abort: () => undefined }
          : ok()
    )
    await runWbenchLoop(r.deps)
    const outs = r.run().outputs
    expect(outs[0]).toMatchObject({ status: 'done', finish: 'length' })
    expect(outs[1]).toMatchObject({ status: 'failed', finish: 'error', error: 'boom', text: 'part' })
    // The failed output makes no pair; the run is still done (nothing is left pending).
    expect(r.run().status).toBe('done')
    expect(r.run().pairs.length).toBe(3)
  })

  it('stops with a message when something else is using the model', async () => {
    const r = rig((n, _i, rg) => {
      if (n === 2) rg.busy.value = 'A chat reply is running.'
      return ok()
    })
    const res = await runWbenchLoop(r.deps)
    expect(res.busy).toBe('A chat reply is running.')
    expect(r.requests).toHaveLength(2)
    expect(r.run().status).toBe('stopped')
    expect(r.run().outputs.filter((o) => o.status === 'done')).toHaveLength(2)
    expect(r.run().outputs.filter((o) => o.status === 'pending')).toHaveLength(6)
  })

  it('refuses to start a step while busy', async () => {
    const r = rig(() => ok())
    r.busy.value = 'A batch run is running.'
    const res = await runWbenchLoop(r.deps)
    expect(res.busy).toBe('A batch run is running.')
    expect(r.requests).toHaveLength(0)
    expect(r.prepared).toHaveLength(0)
    expect(r.run().status).toBe('stopped')
  })

  it('Stop after this finishes the output in progress and stops', async () => {
    const r = rig((n, _i, rg) => {
      if (n === 3) rg.stopping.value = 'after'
      return ok()
    })
    const res = await runWbenchLoop(r.deps)
    expect(res.error).toBeUndefined()
    expect(r.requests).toHaveLength(3)
    expect(r.run().outputs.filter((o) => o.status === 'done')).toHaveLength(3)
    expect(r.run().status).toBe('stopped')
    // The last save carries the stopped status.
    expect(r.saves.at(-1)?.status).toBe('stopped')
  })

  it('Stop now aborts the reply and puts the output back to pending', async () => {
    let aborted = 0
    const r = rig((n, _i, rg) => {
      if (n < 3) return ok()
      let finish: (v: BenchReplyResult) => void = () => undefined
      const done = new Promise<BenchReplyResult>((res) => (finish = res))
      // The user presses Stop now while the third output is being written.
      setTimeout(() => (rg.stopping.value = 'now'), 5)
      return {
        done,
        abort: () => {
          aborted++
          finish({ text: 'half a sentence', error: null, stopped: true, finish: null })
        }
      }
    })
    const res = await runWbenchLoop(r.deps)
    expect(res.error).toBeUndefined()
    expect(aborted).toBe(1)
    const run = r.run()
    expect(run.status).toBe('stopped')
    expect(run.outputs.filter((o) => o.status === 'done')).toHaveLength(2)
    expect(run.outputs[2]).toMatchObject({ status: 'pending', text: '', finish: null, error: null, ms: null })
    // Resuming picks the same output up again.
    expect(run.outputs.find((o) => o.status === 'pending')?.key).toBe(run.outputs[2].key)
    // The partial text is not left on screen.
    expect(r.texts.at(-1)).toBeNull()
  })

  it('stops with an error, without touching outputs, when the model cannot be loaded', async () => {
    const r = rig(() => ok())
    r.deps.prepare = async () => null
    const res = await runWbenchLoop(r.deps)
    expect(res.error).toMatch(/Could not load c1/)
    expect(r.requests).toHaveLength(0)
    expect(r.run().outputs.every((o) => o.status === 'pending')).toBe(true)
    expect(r.run().status).toBe('stopped')
  })

  it('keeps going when a save fails', async () => {
    const r = rig(() => ok())
    r.deps.save = async () => {
      throw new Error('disk full')
    }
    const res = await runWbenchLoop(r.deps)
    expect(res.error).toBeUndefined()
    expect(r.run().status).toBe('done')
  })
})

describe('adapters for a request', () => {
  const loaded: InstanceAdapter[] = [
    { id: 'a.gguf', name: 'a', path: 'p/a.gguf', scale: 1 },
    { id: 'b.gguf', name: 'b', path: 'p/b.gguf', scale: 1 }
  ]
  it('sends the wanted strengths and switches the other loaded adapters off', () => {
    expect(requestAdapters(loaded, [{ id: 'b.gguf', scale: 0.7 }])).toEqual([
      { id: 'a.gguf', scale: 0 },
      { id: 'b.gguf', scale: 0.7 }
    ])
    expect(requestAdapters([], [])).toBeNull()
  })
  it('knows when the loaded instance already has what a candidate wants', () => {
    expect(adaptersLoaded(loaded, [])).toBe(true)
    expect(adaptersLoaded(loaded, [{ id: 'a.gguf', scale: 1 }])).toBe(true)
    expect(adaptersLoaded(loaded, [{ id: 'c.gguf', scale: 1 }])).toBe(false)
    expect(adaptersLoaded([], [{ id: 'a.gguf', scale: 1 }])).toBe(false)
  })
})

describe('load settings of a candidate', () => {
  it('compares load configs apart from their adapters', () => {
    const a = { ...DEFAULT_LOAD_CONFIG, adapters: [{ id: 'a.gguf', scale: 1 }] }
    expect(sameLoadConfig(a, { ...DEFAULT_LOAD_CONFIG, adapters: [] })).toBe(true)
    expect(sameLoadConfig(a, { ...DEFAULT_LOAD_CONFIG, adapters: [{ id: 'b.gguf', scale: 0.5 }] })).toBe(true)
    expect(sameLoadConfig(a, { ...a, contextLength: 4096 })).toBe(false)
    expect(sameLoadConfig(a, { ...a, gpuLayers: 12 })).toBe(false)
    // Key order does not matter; a changed nested value does.
    const shuffled = Object.fromEntries(Object.entries(DEFAULT_LOAD_CONFIG).reverse()) as typeof DEFAULT_LOAD_CONFIG
    expect(sameLoadConfig(DEFAULT_LOAD_CONFIG, shuffled)).toBe(true)
    expect(sameLoadConfig(DEFAULT_LOAD_CONFIG, { ...DEFAULT_LOAD_CONFIG, sampling: { ...DEFAULT_LOAD_CONFIG.sampling, temperature: 0.5 } })).toBe(false)
  })
  it('saves the edited values, else the chosen sampling, and clears adapters from the load config', () => {
    const chosen = { ...DEFAULT_SAMPLING, temperature: 0.9 }
    expect(candidateSettings({ sampling: null, load: null }, chosen)).toEqual({ sampling: chosen, load: null })
    const edited = { ...DEFAULT_SAMPLING, temperature: 1.4 }
    const load = { ...DEFAULT_LOAD_CONFIG, contextLength: 4096, adapters: [{ id: 'a.gguf', scale: 1 }] }
    const out = candidateSettings({ sampling: edited, load }, chosen)
    expect(out.sampling).toBe(edited)
    expect(out.load).toEqual({ ...load, adapters: [] })
  })
})

describe('votes and what the panel shows', () => {
  async function finished(): Promise<WritingBenchRun> {
    const r = rig(() => ok())
    await runWbenchLoop(r.deps)
    return r.run()
  }

  it('hides candidate names until the pair has a vote', async () => {
    const run = await finished()
    const pair = run.pairs[0]
    const before = pairView(run, pair)
    expect(before.voted).toBe(false)
    expect(before.a.candidate).toBeNull()
    expect(before.b.candidate).toBeNull()
    expect(before.a.letter).toBe('A')
    expect(before.promptText).not.toBe('')
    const after = pairView(applyVote(run, pair.id, 'a', Date.now()), applyVote(run, pair.id, 'a', Date.now()).pairs[0])
    expect(after.voted).toBe(true)
    expect(after.vote).toBe('a')
    expect([after.a.candidate, after.b.candidate].sort()).toEqual(['Label c1', 'Label c2'])
  })

  it('A and B follow the stored order, not the candidate order', async () => {
    const run = await finished()
    for (const p of run.pairs) {
      const v = pairView(applyVote(run, p.id, 'tie', 1), { ...p, vote: 'tie', votedAt: 'x' })
      const aKey = run.outputs.find((o) => o.key === p.a)
      expect(v.a.candidate).toBe(`Label ${aKey?.candidateId}`)
    }
  })

  it('records a vote once, with strictly increasing times, and ignores a second vote', async () => {
    const run = await finished()
    const [p1, p2] = run.pairs
    const once = applyVote(run, p1.id, 'b', 5_000)
    expect(once.pairs[0]).toMatchObject({ vote: 'b' })
    expect(once.pairs[0].votedAt).toBe(new Date(5_000).toISOString())
    expect(applyVote(once, p1.id, 'a', 9_000)).toBe(once)
    expect(applyVote(once, 'missing', 'a', 9_000)).toBe(once)
    // A second vote in the same millisecond still sorts after the first.
    const twice = applyVote(once, p2.id, 'a', 5_000)
    expect(Date.parse(twice.pairs[1].votedAt as string)).toBeGreaterThan(Date.parse(twice.pairs[0].votedAt as string))
  })

  it('shows the pair being looked at, else the first without a vote', async () => {
    const run = await finished()
    expect(pairToShow(run, null)?.id).toBe(run.pairs[0].id)
    const voted = applyVote(run, run.pairs[0].id, 'a', 1)
    expect(pairToShow(voted, null)?.id).toBe(run.pairs[1].id)
    // After voting, the panel keeps the voted pair on screen until Next.
    expect(pairToShow(voted, run.pairs[0].id)?.id).toBe(run.pairs[0].id)
    expect(runProgress(voted)).toMatchObject({ finished: 8, total: 8, voted: 1, pairs: 4 })
  })
})

describe('stores', () => {
  beforeEach(() => {
    invokeMock.mockClear()
    ;(globalThis as unknown as { window: unknown }).window = {
      rulz: { invoke: invokeMock, on: () => () => undefined },
      addEventListener: () => undefined,
      matchMedia: () => ({ matches: true, addEventListener: () => undefined })
    }
    ;(globalThis as unknown as { localStorage: unknown }).localStorage = { getItem: () => null, setItem: () => undefined, removeItem: () => undefined }
  })

  it('aiBusyReason names what is running, and lets a caller ignore its own kind', async () => {
    const { aiBusyReason } = await import('../src/renderer/src/lib/aiBusy')
    const { useBatch } = await import('../src/renderer/src/stores/batch')
    const { useChat } = await import('../src/renderer/src/stores/chat')
    const { useBench } = await import('../src/renderer/src/stores/bench')
    const { useNovel } = await import('../src/renderer/src/stores/novel')
    const { useWbench } = await import('../src/renderer/src/stores/wbench')
    expect(aiBusyReason()).toBeNull()

    useChat.setState({ autoLoadingModelId: 'm' })
    expect(aiBusyReason()).toBe('A chat reply is running.')
    useChat.setState({ autoLoadingModelId: null })
    expect(aiBusyReason()).toBeNull()

    useBatch.setState({ activeId: 'b1' })
    expect(aiBusyReason()).toBe('A batch run is running.')
    useBatch.setState({ activeId: null })

    useBench.setState({ starting: true })
    expect(aiBusyReason()).toBe('A hardware benchmark is running.')
    useBench.setState({ starting: false })

    const gen = { path: null, action: 'continue', label: 'Continue', phase: 'waiting', alt: 1, of: 1, progress: null, text: '' }
    useNovel.setState({ gen } as never)
    expect(aiBusyReason()).toBe('A Writing action is running.')
    // The Writing code asks with 'writing': its own action does not block it, the others do.
    expect(aiBusyReason('writing')).toBeNull()
    expect(aiBusyReason('wbench')).toBe('A Writing action is running.')
    useNovel.setState({ gen: null })

    useWbench.setState({ running: true })
    expect(aiBusyReason()).toBe('A writing benchmark is running.')
    expect(aiBusyReason('writing')).toBe('A writing benchmark is running.')
    // A job on an OpenRouter model skips only the model gate: this window's own jobs still block it.
    expect(aiBusyReason('writing', { cloud: true })).toBe('A writing benchmark is running.')
    expect(aiBusyReason('wbench')).toBeNull()
    useWbench.setState({ running: false })
    expect(aiBusyReason()).toBeNull()
  })

  it('does not save prompts over a file that could not be read', async () => {
    vi.resetModules()
    invokeMock.mockImplementation(async (channel) => {
      if (channel === 'wbench:prompts') throw new Error('locked')
      return channel === 'wbench:list' ? [] : undefined
    })
    try {
      const { useWbench } = await import('../src/renderer/src/stores/wbench')
      await useWbench.getState().init()
      expect(useWbench.getState().loaded).toBe(true)
      expect(await useWbench.getState().savePrompts([BUILTIN_PROMPTS[0]])).toBe(false)
      expect(invokeMock.mock.calls.some((c) => c[0] === 'wbench:savePrompts')).toBe(false)
    } finally {
      invokeMock.mockImplementation(async () => undefined)
      vi.resetModules()
    }
  })

  it('vote saves the run through wbench:save and keeps names hidden until then', async () => {
    const { useWbench } = await import('../src/renderer/src/stores/wbench')
    const r = rig(() => ok())
    await runWbenchLoop(r.deps)
    const run = r.run()
    useWbench.setState({ entries: [{ ok: true, run }], openId: run.id, running: false, activeId: null })
    const pair = run.pairs[0]
    expect(pairView(run, pair).a.candidate).toBeNull()

    useWbench.getState().vote(pair.id, 'a')
    const e = useWbench.getState().entries[0]
    expect(e.ok && e.run.pairs[0].vote).toBe('a')
    const saved = invokeMock.mock.calls.filter((c) => c[0] === 'wbench:save')
    expect(saved).toHaveLength(1)
    const sentRun = saved[0][1] as WritingBenchRun
    expect(sentRun.pairs[0]).toMatchObject({ vote: 'a' })
    expect(sentRun.pairs[0].votedAt).not.toBeNull()
    expect(e.ok && pairView(e.run, e.run.pairs[0]).a.candidate).not.toBeNull()

    // A second vote on the same pair neither changes it nor is written again.
    useWbench.getState().vote(pair.id, 'b')
    const again = useWbench.getState().entries[0]
    expect(again.ok && again.run.pairs[0].vote).toBe('a')
    expect(invokeMock.mock.calls.filter((c) => c[0] === 'wbench:save')).toHaveLength(1)
  })

  it('a vote whose save failed is written again later, with the run as it is in memory', async () => {
    const { useWbench } = await import('../src/renderer/src/stores/wbench')
    const r = rig(() => ok())
    await runWbenchLoop(r.deps)
    const run = r.run()
    useWbench.setState({ entries: [{ ok: true, run }], openId: run.id, running: false, activeId: null })
    vi.useFakeTimers()
    try {
      let fail = true
      invokeMock.mockImplementation(async (channel: string) => {
        if (channel === 'wbench:save' && fail) throw new Error('locked')
        return undefined
      })
      useWbench.getState().vote(run.pairs[0].id, 'a')
      await vi.advanceTimersByTimeAsync(0)
      fail = false
      await vi.advanceTimersByTimeAsync(5000)
      const saves = invokeMock.mock.calls.filter((c) => c[0] === 'wbench:save')
      expect(saves).toHaveLength(2)
      expect((saves[1][1] as WritingBenchRun).pairs[0].vote).toBe('a')
      // Written: no more retries.
      await vi.advanceTimersByTimeAsync(10000)
      expect(invokeMock.mock.calls.filter((c) => c[0] === 'wbench:save')).toHaveLength(2)
    } finally {
      vi.useRealTimers()
      invokeMock.mockImplementation(async () => undefined)
    }
  })

  it('a run holds the model gate from its start to its end, takes it again on resume, and is refused while it is held', async () => {
    const { toast } = await import('sonner')
    const { useWbench } = await import('../src/renderer/src/stores/wbench')
    // Main's gate:changed broadcasts reach the store as in the app (the window's own take included).
    const lock = gateFake(1, (s) => apiListeners.get('gate:changed')?.(s))
    const heldAtStart: (string | null)[] = []
    invokeMock.mockImplementation(async (channel: string, ...args: unknown[]) => {
      const g = lock.handle(channel, args)
      if (g) return g.value
      if (channel === 'instances:load') heldAtStart.push(lock.gate.heldBy())
      return undefined
    })
    try {
      useWbench.setState({ entries: [], running: false, activeId: null, starting: false, loaded: true })
      const { useModels } = await import('../src/renderer/src/stores/models')
      useModels.setState({ models: [{ id: 'c1.gguf' }, { id: 'c2.gguf' }] as never, instances: [] })
      const input = { label: 'x', prompts: BUILTIN_PROMPTS.slice(0, 1), candidates: [cand('c1'), cand('c2')], seeds: [1], maxTokens: 50 }
      // Another job holds the model: nothing starts, and the user is told why.
      const release = lock.gate.take('guided:1') as () => void
      await useWbench.getState().create(input)
      expect(useWbench.getState().entries).toHaveLength(0)
      expect(vi.mocked(toast.error)).toHaveBeenCalledWith('LLM Suite is already writing a guided writing step on the computer. Wait for it to finish first.')
      release()
      // Free: the run takes the gate as the writing benchmark, loads under it, and lets go when its loop ends.
      await useWbench.getState().create(input)
      expect(lock.taken).toEqual([expect.stringMatching(/^wbench:/)])
      for (let i = 0; i < 100 && useWbench.getState().running; i++) await new Promise((r) => setTimeout(r, 0))
      expect(useWbench.getState().running).toBe(false)
      expect(heldAtStart.length).toBeGreaterThan(0)
      expect(heldAtStart.every((h) => !!h && h.startsWith('wbench:'))).toBe(true)
      // Its own hold never reads as another job: the loop did not pause itself.
      expect(vi.mocked(toast).mock.calls.some((c) => String(c[0]).includes('paused'))).toBe(false)
      expect(lock.gate.heldBy()).toBeNull()
      // A resume takes the gate again (the loop ended above with outputs left, as a pause does).
      const id = useWbench.getState().entries.map((e) => (e.ok ? e.run.id : ''))[0]
      await useWbench.getState().resume(id)
      for (let i = 0; i < 100 && useWbench.getState().running; i++) await new Promise((r) => setTimeout(r, 0))
      expect(lock.taken).toHaveLength(2)
      expect(lock.gate.heldBy()).toBeNull()
    } finally {
      invokeMock.mockImplementation(async () => undefined)
      useWbench.setState({ entries: [], running: false, activeId: null, starting: false })
    }
  })

  it('every request says which run it belongs to, so that deleting the run deletes what was saved of it', async () => {
    const { useWbench } = await import('../src/renderer/src/stores/wbench')
    const { useModels } = await import('../src/renderer/src/stores/models')
    const lock = gateFake(1, (s) => apiListeners.get('gate:changed')?.(s))
    const keys: unknown[] = []
    invokeMock.mockImplementation(async (channel: string, ...args: unknown[]) => {
      const g = lock.handle(channel, args)
      if (g) return g.value
      if (channel !== 'chat:start') return undefined
      const req = args[0] as { requestId: string; resumeKey?: string }
      keys.push(req.resumeKey)
      setTimeout(() => apiListeners.get('chat:event')?.({ type: 'done', requestId: req.requestId, stats: { stopReason: 'stop' } }), 0)
      return undefined
    })
    try {
      const instances = ['c1', 'c2'].map((m) => ({ instanceId: m, modelId: `${m}.gguf`, status: 'ready', config: DEFAULT_LOAD_CONFIG, adapters: [] }))
      useModels.setState({ models: [{ id: 'c1.gguf' }, { id: 'c2.gguf' }] as never, instances: instances as never })
      useWbench.setState({ entries: [], running: false, activeId: null, starting: false, loaded: true })
      await useWbench.getState().create({ label: 'x', prompts: BUILTIN_PROMPTS.slice(0, 1), candidates: [cand('c1'), cand('c2')], seeds: [1], maxTokens: 50 })
      await vi.waitFor(() => expect(useWbench.getState().running).toBe(false))
      const id = useWbench.getState().entries.map((e) => (e.ok ? e.run.id : ''))[0]
      expect(keys).toEqual([`wbench:${id}`, `wbench:${id}`])
    } finally {
      invokeMock.mockImplementation(async () => undefined)
      useModels.setState({ instances: [] })
      useWbench.setState({ entries: [], running: false, activeId: null, starting: false })
    }
  })

  it('refuses to start a run while anything else is busy, and lists damaged runs after the good ones', async () => {
    const { useWbench, sortEntries } = await import('../src/renderer/src/stores/wbench')
    const { useChat } = await import('../src/renderer/src/stores/chat')
    useWbench.setState({ entries: [], running: false, activeId: null, starting: false })
    useChat.setState({ autoLoadingModelId: 'm' })
    const input = { label: 'x', prompts: BUILTIN_PROMPTS.slice(0, 1), candidates: [cand('c1'), cand('c2')], seeds: [1], maxTokens: 50 }
    await useWbench.getState().create(input)
    expect(useWbench.getState().entries).toHaveLength(0)
    expect(useWbench.getState().running).toBe(false)
    useChat.setState({ autoLoadingModelId: null })

    const older = newRun({ ...input, label: 'old' }, '2026-01-01T00:00:00.000Z', 'old')
    const newer = newRun({ ...input, label: 'new' }, '2026-02-01T00:00:00.000Z', 'new')
    const sorted = sortEntries([
      { ok: false, id: 'bad', file: 'bad.json', problem: 'Unreadable' },
      { ok: true, run: older },
      { ok: true, run: newer }
    ])
    expect(sorted.map((x) => (x.ok ? x.run.id : x.id))).toEqual(['new', 'old', 'bad'])
  })

  it('tells main once that a run finished, failed or paused, and nothing after Stop', async () => {
    const { useWbench } = await import('../src/renderer/src/stores/wbench')
    const { useModels } = await import('../src/renderer/src/stores/models')
    const { useChat } = await import('../src/renderer/src/stores/chat')
    const lock = gateFake(1, (s) => apiListeners.get('gate:changed')?.(s))
    const told: unknown[] = []
    let onStart = (): void => undefined
    invokeMock.mockImplementation(async (channel: string, ...args: unknown[]) => {
      const g = lock.handle(channel, args)
      if (g) return g.value
      if (channel === 'notify:job') {
        told.push(args[0])
        throw new Error('no notifications')
      }
      if (channel !== 'chat:start') return undefined
      const req = args[0] as { requestId: string }
      setTimeout(() => {
        onStart()
        apiListeners.get('chat:event')?.({ type: 'delta', requestId: req.requestId, content: 'secret reply' })
        apiListeners.get('chat:event')?.({ type: 'done', requestId: req.requestId, stats: { stopReason: 'stop' } })
      }, 0)
      return undefined
    })
    const instances = ['c1', 'c2'].map((m) => ({ instanceId: m, modelId: `${m}.gguf`, status: 'ready', config: DEFAULT_LOAD_CONFIG, adapters: [] }))
    const run = async (models: string[]): Promise<string> => {
      useModels.setState({ models: models.map((id) => ({ id })) as never, instances: instances.filter((i) => models.includes(i.modelId)) as never })
      useWbench.setState({ entries: [], running: false, activeId: null, starting: false, stopping: null, loaded: true })
      await useWbench.getState().create({ label: 'Mine', prompts: BUILTIN_PROMPTS.slice(0, 1), candidates: [cand('c1'), cand('c2')], seeds: [1], maxTokens: 50 })
      await vi.waitFor(() => expect(useWbench.getState().running).toBe(false))
      await vi.waitFor(() => expect(lock.gate.heldBy()).toBeNull())
      return useWbench.getState().entries.map((e) => (e.ok ? e.run.id : ''))[0]
    }
    try {
      let id = await run(['c1.gguf', 'c2.gguf'])
      expect(told).toEqual([{ kind: 'wbench', state: 'finished', id, name: 'Mine', done: 2, failed: 0, total: 2 }])
      // The second model is gone.
      id = await run(['c1.gguf'])
      expect(told.slice(1)).toEqual([{ kind: 'wbench', state: 'failed', id, name: 'Mine', done: 1, failed: 0, total: 2 }])
      // Another job of the window came in between.
      onStart = () => useChat.setState({ autoLoadingModelId: 'm' })
      id = await run(['c1.gguf', 'c2.gguf'])
      expect(told.slice(2)).toEqual([{ kind: 'wbench', state: 'paused', id, name: 'Mine', done: 1, failed: 0, total: 2 }])
      useChat.setState({ autoLoadingModelId: null })
      for (const mode of ['now', 'after'] as const) {
        onStart = () => useWbench.getState().stop(mode)
        await run(['c1.gguf', 'c2.gguf'])
      }
      expect(told).toHaveLength(3)
    } finally {
      invokeMock.mockImplementation(async () => undefined)
      useChat.setState({ autoLoadingModelId: null })
      useModels.setState({ models: [], instances: [] })
      useWbench.setState({ entries: [], running: false, activeId: null, starting: false, stopping: null })
    }
  })

  it('a clicked notification goes to its page and leaves what to open there, until another page is chosen', async () => {
    const { useApp } = await import('../src/renderer/src/stores/app')
    const { openTarget } = await import('../src/renderer/src/hooks/usePageTarget')
    // The field with the cursor saves when it loses it, as with any page change.
    const blur = vi.fn()
    class Field {
      blur = blur
    }
    vi.stubGlobal('HTMLElement', Field)
    vi.stubGlobal('document', { activeElement: new Field() })
    useApp.setState({ page: 'chat' })
    openTarget({ page: 'writing', view: 'wbench', id: 'r1' })
    vi.unstubAllGlobals()
    expect(blur).toHaveBeenCalledTimes(1)
    expect(useApp.getState()).toMatchObject({ page: 'writing', pageTarget: { page: 'writing', view: 'wbench', id: 'r1' } })
    useApp.getState().setPage('chat')
    expect(useApp.getState()).toMatchObject({ page: 'chat', pageTarget: null })
  })
})

describe('writing benchmark speeds', () => {
  it('saves the reply speeds on done outputs, nulls when absent, and clears them on Stop now', async () => {
    const withStats = (n: number): BenchReply => ({
      done: Promise.resolve({ text: 'x', error: null, stopped: false, finish: 'stop', stats: n === 1 ? { tokensPerSecond: 42.5, promptTokensPerSecond: 800, predictedTokens: 90 } : undefined }),
      abort: () => undefined
    })
    const r = rig((n) => withStats(n))
    await runWbenchLoop(r.deps)
    const outs = r.run().outputs
    expect(outs[0]).toMatchObject({ status: 'done', tokensPerSecond: 42.5, promptTokensPerSecond: 800, tokens: 90 })
    expect(outs[1]).toMatchObject({ status: 'done', tokensPerSecond: null, promptTokensPerSecond: null, tokens: null })
  })

  it('keeps speeds of a failed reply that has stats, and drops bad numbers', async () => {
    const res = rig((n) => ({ done: Promise.resolve({ text: 'p', error: 'boom', stopped: false, finish: null, stats: { tokensPerSecond: n === 1 ? 7 : -1, predictedTokens: Number.NaN } }), abort: () => undefined }))
    await runWbenchLoop(res.deps)
    expect(res.run().outputs[0]).toMatchObject({ status: 'failed', tokensPerSecond: 7, tokens: null })
    expect(res.run().outputs[1]).toMatchObject({ status: 'failed', tokensPerSecond: null })
  })

  it('Stop now resets the output to pending with null speeds', async () => {
    const r = rig((_n, _input, rg) => {
      let finish: (v: BenchReplyResult) => void = () => undefined
      const done = new Promise<BenchReplyResult>((res) => (finish = res))
      rg.stopping.value = 'now'
      return { done, abort: () => finish({ text: 'cut', error: null, stopped: true, finish: null, stats: { tokensPerSecond: 5, predictedTokens: 3 } }) }
    })
    await runWbenchLoop(r.deps)
    expect(r.run().outputs[0]).toMatchObject({ status: 'pending', text: '', tokensPerSecond: null, promptTokensPerSecond: null, tokens: null })
  })
})
