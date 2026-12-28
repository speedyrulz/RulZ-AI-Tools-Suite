// What a Basalt load needs: Basalt's own planner (--gpu-plan), remembered, and the app's memory estimate made from it.
//
// The estimate has to answer at once while someone changes the load form, and a plan starts a process. So `prime` asks
// for the plan ahead, against empty cards: what a model needs does not depend on what is loaded now, and the estimate
// works out the rest from the free memory it is given. `plan`, right before a load, asks with the memory as it is.
import { kvOf } from '@shared/basalt'
import type { LoadConfig, MemoryEstimate, ModelEntry } from '@shared/types'
import type { FreeMemory } from '../models/estimate'
import { estimateFromFile, estimateFromPlan, openContext, planJson, readPlan, type NoPlan, type PlannedLoad } from './estimate'
import { basaltCards, basaltReason, buildBasaltArgs, encoderBytes } from './launch'
import { Runner, type RunOptions, type RunResult } from './run'
import type { BasaltLaunch, BasaltPlan, BasaltRuntime } from './runtime'

export interface BasaltPlannerDeps {
  launch: (again?: boolean) => Promise<BasaltLaunch>
  /** Runs Basalt to its end; tests give their own. */
  run?: (exe: string, args: string[], o: RunOptions) => Promise<RunResult>
  now?: () => number
  /** The longest `prime` waits. */
  primeWaitMs?: number
}

/** The longest one plan may take. Reading a pack from a slow disk and starting CUDA take seconds. */
const RUN_LIMIT_MS = 45_000
const PRIME_WAIT_MS = 15_000
/** With a plan for another context at hand, the wait for the exact one is short: the estimate is close already. */
const REFINE_WAIT_MS = 1500
/** How long "no plan" and "does not fit" count before Basalt is asked again: both can change with the RAM in use or a new setting in Windows. */
const RETRY_MS = 60_000
/** Models and settings remembered, and contexts of each. */
const KEEP = 64
/** The context of the plan when the load settings leave it open; the plan names the longest one whatever it is asked. */
const OPEN_PLAN_CONTEXT = 8192
/** Basalt plans contexts in steps of this many tokens. */
const CONTEXT_STEP = 1024

/** The options that change what a load needs, all of them the engine's own; the rest means nothing to the planner. */
const PLAN_OPTIONS = new Set([
  'gpu', 'gpu-mode', 'gpu-share', 'max-context', 'kv', 'kv-pool', 'kv-resident', 'max-running', 'spec', 'drafter', 'suffix-draft', 'draft-vocab',
  'draft-experts', 'dmtp-weights', 'mtp-window', 'vram-reserve-mib', 'ram-reserve-mib', 'peer-reserve-mib', 'peer-exclusive', 'resident-budget-gib',
  'resident-experts', 'resident-cpu-experts', 'mmap-experts', 'expert-cache', 'expert-profile', 'conversation-cache-mib', 'checkpoint-pool-mib', 'ple-io',
  'ple-row-cache', 'prefill', 'vram-elastic', 'vram-segment-mib', 'no-prompt-split', 'no-pool', 'rope-scaling', 'rope-scale'
])

/** A question to the planner. */
interface Ask {
  launch: BasaltLaunch
  model: ModelEntry
  /** The cards, the main one first. */
  cards: number[]
  /** Everything the answer depends on, but the context. */
  key: string
  /** The options of `basalt.exe --model P --serve ... --gpu-plan`, without the context. */
  options: string[]
  context: number
}

interface Remembered {
  plans: Map<number, { plan: PlannedLoad; at: number }>
  none: (NoPlan & { at: number }) | null
}

/** The launch options a plan needs, in the engine's own form: `basalt serve` starts the engine with the same ones. */
function planOptions(args: readonly string[]): string[] {
  const out: string[] = []
  let vision: string[] = []
  for (let i = 0; i < args.length; i++) {
    if (!args[i].startsWith('--')) continue
    const [name, inline] = args[i].slice(2).split(/=(.*)/s)
    const values = inline === undefined ? [] : [inline]
    while (i + 1 < args.length && !args[i + 1].startsWith('--')) values.push(args[++i])
    // The server's `--vision WHERE` is a switch in the engine: images inside it, or from an encoder beside it.
    if (name === 'vision') vision = values[0] === 'off' ? [] : [values[0] === 'dynamic' ? '--vision' : '--vision-external']
    else if (PLAN_OPTIONS.has(name) && name !== 'max-context') out.push(`--${name}`, ...values)
  }
  return [...out, ...vision]
}

const planContext = (model: ModelEntry, config: LoadConfig): number => config.contextLength ?? Math.min(model.info?.contextLength ?? OPEN_PLAN_CONTEXT, OPEN_PLAN_CONTEXT)

export class BasaltPlanner implements BasaltRuntime {
  private readonly runner = new Runner()
  private readonly run: NonNullable<BasaltPlannerDeps['run']>
  private readonly now: () => number
  private readonly known = new Map<string, Remembered>()
  /** The Basalt last seen, so that an estimate, which cannot wait, knows what it would be started with. */
  private last: BasaltLaunch | null = null
  /** Why there was no Basalt to ask. */
  private problem: string | null = null
  /** One plan at a time: each starts CUDA, and two at once would count each other's memory. */
  private queue: Promise<unknown> = Promise.resolve()
  /** What was asked for last, per key: an older context still waiting is no longer of interest. */
  private readonly wanted = new Map<string, number>()
  private readonly asking = new Map<string, Promise<void>>()

  constructor(private readonly deps: BasaltPlannerDeps) {
    this.run = deps.run ?? ((exe, args, o) => this.runner.run(exe, args, o))
    this.now = deps.now ?? Date.now
  }

  async launch(again?: boolean): Promise<BasaltLaunch> {
    try {
      this.last = await this.deps.launch(again)
      this.problem = null
      return this.last
    } catch (err) {
      this.last = null
      this.problem = (err as Error).message
      throw err
    }
  }

  async plan(launch: BasaltLaunch, model: ModelEntry, config: LoadConfig): Promise<BasaltPlan | null> {
    try {
      const ask = this.ask(launch, model, config)
      const answer = await this.next(() => this.askBasalt(ask, false))
      if ('lasting' in answer) return null
      // It stands in for one that could not be made ahead. A "no" of now says nothing about later.
      const known = this.remembered(ask.key)
      if (answer.verdict !== 'no' && !known.plans.has(ask.context)) this.keep(known, ask.context, answer)
      return answer
    } catch {
      return null
    }
  }

  /** Makes sure a plan is known for these settings, so that the estimate below can use it. Never throws, and waits for a limited time only. */
  async prime(model: ModelEntry, config: LoadConfig): Promise<void> {
    const work = async (): Promise<void> => {
      const ask = this.ask(await this.launch(), model, config)
      const known = this.remembered(ask.key)
      const plan = known.plans.get(ask.context)
      const old = (at: number): boolean => this.now() - at >= RETRY_MS
      if (plan && (plan.plan.verdict !== 'no' || !old(plan.at))) return
      if (known.none && (known.none.lasting || !old(known.none.at))) return
      const asked = this.askAhead(ask, known)
      await (known.plans.size ? within(asked, REFINE_WAIT_MS) : asked)
    }
    // What goes wrong is said by the estimate.
    await within(work().catch(() => undefined), this.deps.primeWaitMs ?? PRIME_WAIT_MS)
  }

  /** The estimate from the plan last made for these settings and the free memory given; without a plan, only sizes ('unknown'). */
  estimate(model: ModelEntry, config: LoadConfig, free: FreeMemory): MemoryEstimate {
    const kv = kvOf(model.info?.architecture, config.basalt.kv)
    const nothing = (why: string): MemoryEstimate => estimateFromFile(model, config.contextLength, free, kv, why)
    if (!this.last) return nothing(this.problem ?? 'Basalt was not asked yet what this model needs.')
    let ask: Ask
    try {
      ask = this.ask(this.last, model, config)
    } catch (err) {
      return nothing((err as Error).message)
    }
    const known = this.known.get(ask.key)
    const plan = nearest(known, ask.context)
    if (!plan) return nothing(known?.none?.why ?? 'Basalt has not said yet what this model needs.')
    return estimateFromPlan({ model, plan, contextLength: config.contextLength, free, extraBytes: encoderBytes(model, config) })
  }

  /** Ends a plan being made, for the quit teardown. */
  disposeSync(): void {
    this.runner.killAllSync()
  }

  /** What to ask Basalt for these settings: the options its start would get. Throws the sentence for settings that cannot work. */
  private ask(launch: BasaltLaunch, model: ModelEntry, config: LoadConfig): Ask {
    const { main, more } = basaltCards(launch.gpus, config)
    const { args } = buildBasaltArgs({ launch, model, config, port: 0, alias: model.id, contextLength: null, gpus: { main, more } })
    const options = planOptions(args)
    return {
      launch,
      model,
      cards: [main, ...more],
      options,
      context: planContext(model, config),
      // The pack may be split or replaced in place, and a new Basalt places it differently.
      key: JSON.stringify([model.path, model.sizeBytes, model.modifiedAt, launch.exe, launch.version, launch.env.CUDA_VISIBLE_DEVICES ?? '', options])
    }
  }

  /** Asks for the plan of empty cards and remembers the answer. The same question is asked once, however many wait for it. */
  private askAhead(ask: Ask, known: Remembered): Promise<void> {
    this.wanted.set(ask.key, ask.context)
    const id = `${ask.context} ${ask.key}`
    const running = this.asking.get(id)
    if (running) return running
    const asked = this.next(async () => {
      if (this.wanted.get(ask.key) !== ask.context) return
      this.wanted.delete(ask.key)
      const answer = await this.askBasalt(ask, true)
      if ('lasting' in answer) known.none = { ...answer, at: this.now() }
      else {
        known.none = null
        this.keep(known, ask.context, answer)
      }
    }).finally(() => this.asking.delete(id))
    this.asking.set(id, asked)
    return asked
  }

  /** Runs Basalt's planner. `empty`: counts all memory of the cards as free, as far as this version can. Never throws. */
  private async askBasalt(ask: Ask, empty: boolean): Promise<PlannedLoad | NoPlan> {
    const { launch, model, cards } = ask
    const has = (flag: string): boolean => launch.flags === null || launch.flags.has(flag)
    if (!has('gpu-plan')) return { why: `Basalt ${launch.version ?? 'of this version'} cannot say what a model needs.`, lasting: true }
    const args = ['--model', model.path, '--serve', ...ask.options, '--max-context', String(ask.context)]
    // More than a card has counts as the whole card.
    if (empty && has('plan-reclaim-mib')) args.push('--plan-reclaim-mib', cards.map((c) => `${c}:${launch.gpus.find((g) => g.index === c)?.vramMiB || 999_999}`).join(','))
    args.push('--gpu-plan')
    const r = await this.run(launch.exe, args, { cwd: launch.dir, env: launch.env, timeoutMs: RUN_LIMIT_MS })
    if (r.error) return { why: `Basalt could not be started: ${r.error.message}`, lasting: false }
    if (r.timedOut) return { why: 'Basalt took too long to say what this model needs.', lasting: false }
    const answer = planJson(r.stdout)
    if (answer) return readPlan(answer, cards, model)
    const reason = basaltReason(r.lines)
    return { why: reason ? `Basalt could not plan the memory: ${reason}` : `Basalt gave no memory plan${r.code ? ` (code ${r.code})` : ''}.`, lasting: false }
  }

  /** Runs `job` after everything asked before it. */
  private next<T>(job: () => Promise<T>): Promise<T> {
    const turn = this.queue.then(job)
    this.queue = turn.catch(() => undefined)
    return turn
  }

  private remembered(key: string): Remembered {
    const known = this.known.get(key) ?? { plans: new Map(), none: null }
    // Used last goes to the end, so what is dropped is what nobody looked at for longest.
    this.known.delete(key)
    this.known.set(key, known)
    for (const oldest of this.known.keys()) {
      if (this.known.size <= KEEP) break
      this.known.delete(oldest)
    }
    return known
  }

  private keep(known: Remembered, context: number, plan: PlannedLoad): void {
    known.plans.set(context, { plan, at: this.now() })
    for (const oldest of known.plans.keys()) {
      if (known.plans.size <= KEEP) break
      known.plans.delete(oldest)
    }
  }
}

/**
 * The context of a load whose setting is left empty: what the plan made for it says starts, less what an image encoder on
 * the GPU takes, as the estimate counts it. That one takes its memory before the engine does.
 */
export function openContextOf(model: ModelEntry, config: LoadConfig, plan: BasaltPlan | null): number {
  const starts = plan?.kv ? (plan.largestContext[plan.kv] ?? null) : null
  // The main card is always the first.
  const main = plan?.cards[0]
  const encoder = encoderBytes(model, config)
  if (!plan || !starts || !main?.kvBytesPerToken || !encoder) return openContext(model, starts)
  // Basalt names no longer context than the model's own maximum, and the card can have room to spare at that one.
  const most = model.info?.contextLength
  const taken = main.baseBytes + (starts - plan.contextLength) * main.kvBytesPerToken + main.reserveBytes + (main.leastExpertBytes ?? 0)
  const spare = most && starts >= most ? Math.max(0, main.freeBytes - taken) : 0
  const lost = Math.max(0, encoder - spare) / main.kvBytesPerToken
  // At least one token, because 0 stands for "not known" there: a model that does not fit is refused by Basalt itself.
  return openContext(model, Math.max(1, Math.floor((starts - lost) / CONTEXT_STEP) * CONTEXT_STEP))
}

/** The plan for this context, else the one for the context closest to it, scaled by the estimate. */
function nearest(known: Remembered | undefined, context: number): PlannedLoad | null {
  let best: PlannedLoad | null = null
  let gap = Infinity
  for (const [at, { plan }] of known?.plans ?? []) {
    const away = Math.abs(at - context)
    // A "no" for another context has the figures of a start that was given up on.
    if (plan.verdict === 'no' && away) continue
    if (away < gap) [best, gap] = [plan, away]
  }
  return best
}

/** Waits for `work`, but no longer than `ms`; the work goes on. */
function within(work: Promise<unknown>, ms: number): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms)
    const done = (): void => {
      clearTimeout(timer)
      resolve()
    }
    work.then(done, done)
  })
}
