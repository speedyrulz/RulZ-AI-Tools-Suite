// Basalt's memory plan and the estimate made from it (src/main/basalt/planner.ts, estimate.ts). No Basalt runs here: its
// answers are given to the planner. The plan is the example of Basalt's docs/configuration/gpus.md.
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { BasaltLoad, LoadConfig, ModelEntry } from '@shared/types'
import { openContext, planJson, readPlan, type PlannedLoad } from '../src/main/basalt/estimate'
import { BasaltPlanner, openContextOf } from '../src/main/basalt/planner'
import type { RunResult } from '../src/main/basalt/run'
import type { BasaltLaunch } from '../src/main/basalt/runtime'
import { fitsPerGpu, type FreeMemory } from '../src/main/models/estimate'

const GB = 1024 ** 3
const TOTAL = 16660430848
const PLAN = {
  arch: 'qwen4exp',
  devices: ['1'],
  cards: [1],
  memory: {
    kv: 'int8',
    context: 262144,
    verdict: 'ram',
    why: '',
    experts: { total: 10240, bytes: 18119557120 },
    cards: [
      {
        device: 0,
        visible: 1,
        role: 'main',
        free: 16516710400,
        total: TOTAL,
        reclaimed: 0,
        reserve: 570425344,
        weights: 2732589056,
        kv: { bytes: 123153408, per_token: 12100, full: 3245534208 },
        workspace: 235979936,
        runtime: 494385984,
        vision: 0,
        experts: { count: 6984, full: 5219, bytes: 12359780352, share: 0.682 },
        used: 15945888736
      }
    ],
    host: { experts: 5021, expert_bytes: 18119557120, ple_mode: 'direct', ple: 0, pinned: 1264386048, total: 19383943168, available: 122246189056 },
    largest_context: { fp16: { starts: 537600, fits: 0 }, int8: { starts: 977920, fits: 0 } }
  }
}
type Card = (typeof PLAN.memory.cards)[number]
const withMemory = (memory: Partial<Omit<typeof PLAN.memory, 'cards'>>, card: Partial<Card> = {}): typeof PLAN => ({
  ...PLAN,
  memory: { ...PLAN.memory, ...memory, cards: [{ ...PLAN.memory.cards[0], ...card }] }
})

const model = (over: Partial<ModelEntry> = {}): ModelEntry =>
  ({
    id: 'a',
    name: 'Qwen4 Flash',
    path: join('models', 'a.basalt'),
    engine: 'basalt',
    sizeBytes: 23 * GB,
    modifiedAt: 1,
    basalt: { expertBytes: 18119557120, visionBytes: GB, drafterBytes: 0, drafters: [], vision: true, parts: 1 },
    info: { architecture: 'qwen4exp', contextLength: 262144, expertCount: 256, expertUsedCount: 8 },
    ...over
  }) as unknown as ModelEntry
const config = (contextLength: number | null = 262144, basalt: Partial<BasaltLoad> = {}): LoadConfig => ({ ...DEFAULT_LOAD_CONFIG, contextLength, basalt: { ...DEFAULT_LOAD_CONFIG.basalt, ...basalt } })
/** Card 1 is the 5060 Ti; nvidia-smi counts a little more memory than CUDA. */
const SMI_TOTAL = TOTAL + 200 * 1024 * 1024
const free = (bytes: number): FreeMemory => ({
  vramBytes: bytes + 8 * GB,
  ramBytes: 60 * GB,
  gpus: [
    { index: 0, name: '4060 Ti', freeBytes: 8 * GB, totalBytes: 16 * GB },
    { index: 1, name: '5060 Ti', freeBytes: bytes, totalBytes: SMI_TOTAL }
  ]
})
const LAUNCH: BasaltLaunch = {
  exe: join('basalt', 'bin', 'basalt.exe'),
  dir: 'basalt',
  version: '0.11.0',
  env: { PATH: 'cublas' },
  flags: new Set(['gpu', 'gpu-mode', 'kv', 'max-context', 'max-running', 'vision', 'spec', 'image-remote-only', 'gpu-plan', 'plan-reclaim-mib', 'temperature', 'vram-reserve-mib']),
  gpus: [
    { index: 0, name: '4060 Ti', arch: '8.9', vramMiB: 16380, main: false },
    { index: 1, name: '5060 Ti', arch: '12.0', vramMiB: 16311, main: true }
  ]
}
const said = (answer: unknown, over: Partial<RunResult> = {}): RunResult => ({ code: 0, stdout: `${JSON.stringify(answer)}\n`, lines: [], error: null, timedOut: false, ...over })

/** A planner whose Basalt answers with `answer` (a function sees the arguments); `runs` holds the arguments of every run. */
function planner(answer: unknown | ((args: string[]) => RunResult | Promise<RunResult>) = PLAN, over: Partial<ConstructorParameters<typeof BasaltPlanner>[0]> = {}) {
  const runs: string[][] = []
  const clock = { now: 1000 }
  const p = new BasaltPlanner({
    launch: async () => LAUNCH,
    now: () => clock.now,
    run: async (exe, args, o) => {
      expect(exe).toBe(LAUNCH.exe)
      expect(o).toMatchObject({ cwd: 'basalt', env: LAUNCH.env })
      expect(o.timeoutMs).toBeGreaterThan(0)
      runs.push(args)
      return typeof answer === 'function' ? await (answer as (a: string[]) => RunResult | Promise<RunResult>)(args) : said(answer)
    },
    ...over
  })
  return { p, runs, clock }
}
/** The example plan for the context a run asks about, as an elastic KV cache gives it. */
const forContext = (args: string[]): RunResult => {
  const context = Number(args[args.indexOf('--max-context') + 1])
  return said(withMemory({ context }, { kv: { ...PLAN.memory.cards[0].kv, full: 73_622_720 + context * 12100 } }))
}

afterEach(() => vi.useRealTimers())

describe('reading --gpu-plan', () => {
  it('takes the last line of JSON', () => {
    expect(planJson(`starting\n{"a":1}\n${JSON.stringify(PLAN)}\n\n`)).toEqual(PLAN)
    expect(planJson('{broken\nnothing')).toBeNull()
  })

  it('keeps the parts of a card and the number the app knows it by', () => {
    const plan = readPlan(PLAN, [1], model())
    expect(plan).toMatchObject({ verdict: 'ram', kv: 'int8', contextLength: 262144, expertBytes: 18119557120, hostBytes: 1264386048, largestContext: { fp16: 537600, int8: 977920 } })
    expect('cards' in plan && plan.cards).toMatchObject([
      { index: 1, freeBytes: 16516710400, reserveBytes: 570425344, baseBytes: 2732589056 + 3245534208 + 235979936 + 494385984, kvBytes: 3245534208, kvBytesPerToken: 12100, expertBytes: 18119557120 }
    ])
  })

  it('says why there is none', () => {
    expect(readPlan({ error: 'no GPU 7' }, [1], model())).toEqual({ why: 'Basalt could not plan the memory: no GPU 7', lasting: false })
    expect(readPlan({ memory: null, memory_reason: 'glm5next: no dry run' }, [1], model())).toEqual({ why: 'Basalt has no memory plan for this model: glm5next: no dry run', lasting: true })
    for (const memory of [undefined, {}, { verdict: 'maybe', cards: [] }, { verdict: 'fits', cards: 'x' }]) expect(readPlan({ memory }, [1], model())).toMatchObject({ lasting: false })
  })

  it('an open context is the longest that starts, a little below it, and never above what the model has', () => {
    expect(openContext(model(), 977920)).toBe(262144)
    expect(openContext(model(), 102400)).toBe(99328)
    expect(openContext(model(), null)).toBe(65536)
    expect(openContext(model({ info: { architecture: 'qwen4exp', contextLength: 40960 } as ModelEntry['info'] }), null)).toBe(40960)
  })
})

describe('asking Basalt', () => {
  it("runs the engine's own planner with the load's settings, against empty cards", async () => {
    const { p, runs } = planner()
    await p.prime(model(), { ...config(32768, { vision: 'cpu', drafter: 'off', vramReserveMiB: 900 }), parallel: 2, sampling: { ...DEFAULT_LOAD_CONFIG.sampling, temperature: 1 } })
    expect(runs).toEqual([
      ['--model', join('models', 'a.basalt'), '--serve', '--gpu', '1', '--kv', 'int8', '--max-running', '2', '--spec', '0', '--vram-reserve-mib', '900', '--vision-external', '--max-context', '32768', '--plan-reclaim-mib', '1:16311', '--gpu-plan']
    ])
  })

  it('right before a load it asks with the memory as it is, also for an open context', async () => {
    const { p, runs } = planner()
    const plan = await p.plan(LAUNCH, model(), config(null))
    expect(plan).toMatchObject({ verdict: 'ram', largestContext: { int8: 977920 } })
    expect(runs[0]).not.toContain('--plan-reclaim-mib')
    expect(runs[0][runs[0].indexOf('--max-context') + 1]).toBe('8192')
    expect(runs[0]).toContain('--vision')
  })

  it('a load goes on without a plan when Basalt cannot say, but a "no" is passed on', async () => {
    expect(await planner({ memory: null, memory_reason: 'x' }).p.plan(LAUNCH, model(), config())).toBeNull()
    expect(await planner(() => said({}, { stdout: '', code: 3 })).p.plan(LAUNCH, model(), config())).toBeNull()
    expect(await planner(() => Promise.reject(new Error('x'))).p.plan(LAUNCH, model(), config())).toBeNull()
    expect(await planner(withMemory({ verdict: 'no', why: 'too little free VRAM' })).p.plan(LAUNCH, model(), config())).toMatchObject({ verdict: 'no', why: 'too little free VRAM' })
  })

  it('asks once per pack, version and settings, and again for another context or a changed pack', async () => {
    const { p, runs } = planner(forContext)
    await Promise.all([p.prime(model(), config(32768)), p.prime(model(), config(32768))])
    await p.prime(model(), config(32768))
    expect(runs).toHaveLength(1)
    // What changes no memory asks nothing.
    await p.prime(model(), { ...config(32768), seed: 7, extraArgs: '--decode-timing' })
    expect(runs).toHaveLength(1)
    await p.prime(model(), config(65536))
    await p.prime(model({ modifiedAt: 2 }), config(32768))
    await p.prime(model(), { ...config(32768), extraArgs: '--expert-cache 100' })
    expect(runs).toHaveLength(4)
  })

  it('runs one at a time, and drops a context that was typed over while it waited', async () => {
    let busy = 0
    const open: (() => void)[] = []
    const { p, runs } = planner(async (args: string[]) => {
      expect(++busy).toBe(1)
      await new Promise<void>((r) => open.push(r))
      busy--
      return forContext(args)
    })
    const all = [p.prime(model(), config(1024))]
    await vi.waitFor(() => expect(open).toHaveLength(1))
    all.push(p.prime(model(), config(10240)), p.prime(model(), config(102400)))
    // Both wait for the first: only then is it decided which of them still matters.
    await new Promise((r) => setTimeout(r, 10))
    expect(open).toHaveLength(1)
    open[0]()
    await vi.waitFor(() => expect(open).toHaveLength(2))
    open[1]()
    await Promise.all(all)
    expect(runs.map((a) => a[a.indexOf('--max-context') + 1])).toEqual(['1024', '102400'])
  })

  it('a failure is remembered for a minute, so that typing starts no process per key, and then asked again', async () => {
    const { p, runs, clock } = planner(() => said({}, { stdout: '', code: 1, lines: ['basalt load: error: a.basalt: no such section'] }))
    await p.prime(model(), config(1024))
    await p.prime(model(), config(2048))
    expect(runs).toHaveLength(1)
    expect(p.estimate(model(), config(2048), free(15 * GB)).basalt).toMatchObject({ source: 'file', why: 'Basalt could not plan the memory: a.basalt: no such section' })
    clock.now += 61_000
    await p.prime(model(), config(2048))
    expect(runs).toHaveLength(2)
  })

  it('a model Basalt has no plan for is asked about once', async () => {
    const { p, runs, clock } = planner({ memory: null, memory_reason: 'no dry run' })
    await p.prime(model(), config())
    clock.now += 3_600_000
    await p.prime(model(), config())
    expect(runs).toHaveLength(1)
  })

  it('prime ends in time whatever Basalt does, and never throws', async () => {
    const stuck = planner(() => new Promise<RunResult>(() => undefined), { primeWaitMs: 30 })
    await stuck.p.prime(model(), config())
    expect(stuck.p.estimate(model(), config(), free(15 * GB))).toMatchObject({ verdict: 'unknown', perGpu: [] })
    const missing = planner(PLAN, { launch: () => Promise.reject(new Error('Basalt is not installed. Install it in Settings.')) })
    await missing.p.prime(model(), config())
    expect(missing.p.estimate(model(), config(), free(15 * GB))).toMatchObject({ verdict: 'unknown', perGpu: [], gpuBytes: 0, basalt: { source: 'file', why: 'Basalt is not installed. Install it in Settings.' } })
    const wrongCard = planner()
    await wrongCard.p.prime(model(), config(1024, { gpu: 0 }))
    expect(wrongCard.runs).toHaveLength(0)
    expect(wrongCard.p.estimate(model(), config(1024, { gpu: 0 }), free(15 * GB)).basalt?.why).toBeTruthy()
  })

  it('an older Basalt without the planner is not run', async () => {
    const { p, runs } = planner(PLAN, { launch: async () => ({ ...LAUNCH, version: '0.3.0', flags: new Set(['gpu', 'image-remote-only']) }) })
    await p.prime(model(), config())
    expect(runs).toHaveLength(0)
    expect(p.estimate(model(), config(), free(15 * GB)).basalt?.why).toBe('Basalt 0.3.0 cannot say what a model needs.')
  })
})

describe('the estimate from a plan', () => {
  const estimate = async (freeBytes: number, over: { answer?: unknown; model?: ModelEntry; config?: LoadConfig } = {}) => {
    const { p } = planner(over.answer ?? PLAN)
    await p.prime(over.model ?? model(), over.config ?? config())
    return p.estimate(over.model ?? model(), over.config ?? config(), free(freeBytes))
  }

  it('with the memory of the plan: the experts Basalt puts on the card, the rest in RAM', async () => {
    const e = await estimate(16516710400 + (SMI_TOTAL - TOTAL))
    expect(e.verdict).toBe('partial')
    expect(e.basalt).toMatchObject({ source: 'plan', kv: 'int8', expertBytes: 18119557120, maxContext: 262144 })
    expect(e.basalt!.why).toBeUndefined()
    // The plan's own number of experts, 6984 of 10240. The memory it names for them is a little more than their weights.
    expect(Math.abs(e.basalt!.expertGpuBytes - 18119557120 * (6984 / 10240))).toBeLessThan(1024)
    expect(e.cpuExpertBytes).toBe(18119557120 - e.basalt!.expertGpuBytes)
    expect(e.weightsBytes).toBe(2732589056 + 18119557120)
    expect(e.kvBytes).toBe(3245534208)
    // Only the card of the load, filled up but not beyond the rule that decides whether a load fits.
    expect(e.perGpu.map((g) => g.index)).toEqual([1])
    expect(e.perGpu[0].bytes).toBe(e.gpuBytes)
    expect(fitsPerGpu(e)).toBe(true)
    expect(e.gpuBytes).toBeGreaterThan(15 * 10 ** 9)
    expect(e.totalBytes).toBe(e.gpuBytes + e.cpuExpertBytes + 1264386048)
  })

  it('less free memory means fewer experts on the card, not a load that does not fit', async () => {
    const e = await estimate(9 * GB)
    expect(e.verdict).toBe('partial')
    expect(fitsPerGpu(e)).toBe(true)
    expect(e.basalt!.expertGpuBytes).toBeLessThan(6 * GB)
    expect(e.basalt!.expertGpuBytes).toBeGreaterThan(3 * GB)
  })

  it('a card too full for the base does not fit by the rule of auto-unload, and the longest context is named', async () => {
    const e = await estimate(5 * GB)
    expect(e.verdict).toBe('tight')
    expect(fitsPerGpu(e)).toBe(false)
    expect(e.basalt!.expertGpuBytes).toBe(0)
    expect(e.basalt!.maxContext).toBeLessThan(262144)
    expect(e.basalt!.maxContext! % 1024).toBe(0)
    expect(e.basalt!.why).toContain(`about ${e.basalt!.maxContext!.toLocaleString('en-US')} tokens`)
    // With that context it does.
    const shorter = await estimate(5 * GB, { config: config(e.basalt!.maxContext) })
    expect(fitsPerGpu(shorter)).toBe(true)
  })

  it('is right at once for another context: the KV part is scaled', async () => {
    const { p } = planner()
    await p.prime(model(), config())
    const e = p.estimate(model(), config(131072), free(15 * GB))
    expect(e.contextLength).toBe(131072)
    expect(e.kvBytes).toBe(3245534208 - 131072 * 12100)
    // An open context is the model's whole one here.
    expect(p.estimate(model(), config(null), free(15 * GB)).contextLength).toBe(262144)
  })

  it('fits when every expert is on the card, and a model without experts has none anywhere', async () => {
    const small = withMemory({ verdict: 'fits', experts: { total: 100, bytes: 2 * GB } }, { experts: { count: 100, full: 100, bytes: 2 * GB, share: 1 } })
    const e = await estimate(16 * GB, { answer: small })
    expect(e).toMatchObject({ verdict: 'fits', cpuExpertBytes: 0, basalt: { expertGpuBytes: 2 * GB } })
    const dense = withMemory({ verdict: 'fits', experts: { total: 0, bytes: 0 }, host: { ...PLAN.memory.host, expert_bytes: 0, total: GB } }, { experts: { count: 0, full: 0, bytes: 0, share: 0 } })
    const d = await estimate(16 * GB, { answer: dense })
    expect(d).toMatchObject({ verdict: 'fits', cpuExpertBytes: 0, gpuBytes: 2732589056 + 3245534208 + 235979936 + 494385984 })
    expect(fitsPerGpu(await estimate(6 * GB, { answer: dense }))).toBe(false)
  })

  it('keeps the reason of a model that does not fit an empty card', async () => {
    const e = await estimate(15 * GB, { answer: withMemory({ verdict: 'no', why: 'its KV leaves no room' }, { free: TOTAL }) })
    expect(e.verdict).toBe('tight')
    // The card has the room for it, so another model that is unloaded from it would be unloaded for nothing.
    expect(fitsPerGpu(e)).toBe(true)
    expect(e.basalt!.why).toBe('its KV leaves no room')
  })

  it('counts an image encoder that runs on the GPU beside the engine', async () => {
    const dynamic = await estimate(9 * GB)
    const beside = await estimate(9 * GB, { config: config(262144, { vision: 'gpu' }) })
    expect(Math.round((dynamic.basalt!.expertGpuBytes - beside.basalt!.expertGpuBytes) / GB)).toBe(1)
    expect(beside.overheadBytes - dynamic.overheadBytes).toBe(GB)
  })

  it('the open context of a load leaves room for such an encoder', () => {
    const long = model({ info: { architecture: 'qwen4exp', contextLength: 2_000_000 } as ModelEntry['info'] })
    /** What a load gets when Basalt names this as the longest context that starts. Its plan knows nothing of the encoder. */
    const open = (starts: number, vision: BasaltLoad['vision'], m = long): number =>
      openContextOf(m, config(null, { vision }), readPlan(withMemory({ largest_context: { ...PLAN.memory.largest_context, int8: { starts, fits: 0 } } }), [1], m) as PlannedLoad)
    for (const vision of ['dynamic', 'cpu', 'off'] as const) expect(open(393216, vision), vision).toBe(openContext(long, 393216))
    // The KV cache takes 12,100 bytes per token, and the encoder 1 GB.
    const room = 393216 - GB / 12100
    expect(open(393216, 'gpu')).toBeLessThanOrEqual(room)
    expect(open(393216, 'gpu')).toBeGreaterThan(room * 0.95)
    // With room for more than the model takes, nothing is lost.
    expect(open(977920, 'gpu', model())).toBe(262144)
    // Basalt never names more than the model's own maximum. Beside that one the card has 9 GB to spare, so nothing is lost.
    const capped = readPlan(withMemory({ largest_context: { ...PLAN.memory.largest_context, int8: { starts: 262144, fits: 0 } } }), [1], model()) as PlannedLoad
    const spare = (bytes: number): number => {
      const card = capped.cards[0]
      const freeBytes = card.baseBytes + card.reserveBytes + card.leastExpertBytes + bytes
      return openContextOf(model(), config(null, { vision: 'gpu' }), { ...capped, cards: [{ ...card, freeBytes }] })
    }
    expect(openContextOf(model(), config(null, { vision: 'gpu' }), capped)).toBe(262144)
    expect(spare(GB)).toBe(262144)
    // With 0.5 GB to spare, only the other half of the encoder costs context.
    expect(spare(GB / 2)).toBeLessThanOrEqual(262144 - GB / 2 / 12100)
    expect(spare(GB / 2)).toBeGreaterThan((262144 - GB / 2 / 12100) * 0.95)
    // Not even the encoder fits: as short as it gets, and not as long as without a plan.
    expect(open(2048, 'gpu')).toBeLessThanOrEqual(2048)
    expect(openContextOf(long, config(null, { vision: 'gpu' }), null)).toBe(openContext(long, null))
  })

  it('deals the experts over a helper card, and needs a reading of both', async () => {
    const main = PLAN.memory.cards[0]
    const two = {
      ...PLAN,
      memory: { ...PLAN.memory, cards: [main, { ...main, device: 1, visible: 0, role: 'peer', free: 16 * GB, total: 16 * GB, weights: 0, kv: { bytes: 0, per_token: 0, full: 0 }, workspace: 0, runtime: GB / 2, experts: { count: 3256, full: 3256, bytes: 5759776768, share: 0.318 } }] }
    }
    const { p } = planner(two)
    const cfg = config(262144, { moreGpus: [0] })
    await p.prime(model(), cfg)
    const both = p.estimate(model(), cfg, free(16 * GB))
    expect(both.perGpu.map((g) => g.index)).toEqual([1, 0])
    // Together they hold all experts at the start. Beside the whole KV cache it is 5219 and 3256 of the 10240, as Basalt says.
    expect(both.cpuExpertBytes).toBe(0)
    expect(both.verdict).toBe('partial')
    expect(both.perGpu.reduce((sum, g) => sum + g.share, 0)).toBeCloseTo(1)
    const one = p.estimate(model(), cfg, { vramBytes: GB, ramBytes: GB, gpus: [{ index: 1, name: 'x', freeBytes: GB, totalBytes: GB }] })
    expect(one).toMatchObject({ verdict: 'unknown', perGpu: [] })
    expect(fitsPerGpu(one)).toBeNull()
  })
})
