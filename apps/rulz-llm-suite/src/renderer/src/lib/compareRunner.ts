// One turn of a side-by-side compare: both candidates answer one prompt inside ONE hold of the model gate. Everything it
// touches comes in through `CompareRunDeps`, so it runs in tests without the app. Two candidates on two loaded instances
// (say one per GPU) answer at the same time; otherwise one after the other, and the second one is told to wait.
import type { CompareCandidate, CompareReply, CompareSlot } from '@shared/compare'
import type { GenerationStats, LoadAdapter, SamplingParams } from '@shared/types'

export interface CompareReplyResult {
  text: string
  reasoning: string
  error: string | null
  /** The reply was aborted. */
  stopped: boolean
  finish: 'stop' | 'length' | null
  stats?: GenerationStats
}

export interface CompareReplyHandle {
  done: Promise<CompareReplyResult>
  abort: () => void
}

export interface CompareReplyInput {
  slot: CompareSlot
  modelId: string
  messages: { role: 'system' | 'user' | 'assistant'; content: string }[]
  sampling: SamplingParams
  adapters: LoadAdapter[] | null
  /** The instance the request runs on (its model is ready). */
  instanceId: string | undefined
  /** The gate token of the hold. */
  token: string | undefined
  onText: (text: string, reasoning: string) => void
}

export interface PreparedSide {
  /** The adapter strengths this side's requests carry; null when the model has no adapters loaded. */
  adapters: LoadAdapter[] | null
  instanceId: string | undefined
}

/** A side that cannot be used: the sentence says why (it names models, so a blind turn hides it until the vote). */
export interface PrepareFailure {
  failed: string
}

export interface CompareRunDeps {
  /** Takes the model gate once for the whole turn. Rejects with the sentence saying who holds the model. */
  acquire: () => Promise<{ token: string | undefined; release: () => void }>
  /** The id of the ready instance of this candidate's model right now, or undefined when it has to be loaded. */
  readyInstanceId: (c: CompareCandidate) => string | undefined
  /**
   * Makes the candidate's model ready (loading it, and its adapters, if needed). A failure of one candidate (its own missing
   * adapter, say) is returned as `{ failed }` (or null) and never touches the other side. `signal` aborts: the load is cancelled
   * and the promise settles soon after; the gate stays held until it has.
   */
  prepare: (c: CompareCandidate, token: string | undefined, signal: AbortSignal) => Promise<PreparedSide | PrepareFailure | null>
  startReply: (input: CompareReplyInput) => CompareReplyHandle
  /** Changes one side's reply (memory only; the caller saves when the turn ends). */
  patch: (slot: CompareSlot, patch: Partial<CompareReply>) => void
  /** A line shown under a column ("waits for its model to load"); null clears it. */
  note: (slot: CompareSlot, text: string | null) => void
  now: () => number
}

export interface CompareRunInput {
  a: CompareCandidate
  b: CompareCandidate
  messages: Record<CompareSlot, CompareReplyInput['messages']>
  signal: AbortSignal
  /**
   * Which candidate is answered first when the two run one after the other: the COLUMN order of the turn (column A first), so
   * in a blind session the order follows the random flip and gives nothing away. Default: a, then b.
   */
  order?: [CompareSlot, CompareSlot]
  /**
   * Make both candidates ready (every load) before either one starts to answer. A blind turn needs it: a model load shows its
   * model's name app-wide, so loading B's model while column A is answering would tell which model wrote column B.
   */
  prepareFirst?: boolean
}

export interface CompareRunResult {
  /** The gate was not given (or the wait for it was stopped): nothing ran, no reply was touched. */
  refused?: string
  /** How the two sides were run. */
  mode?: 'parallel' | 'sequential'
}

const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e))

/** True when both candidates are ready on two different instances: then both can answer at once. */
export function runsInParallel(aInstance: string | undefined, bInstance: string | undefined): boolean {
  return !!aInstance && !!bInstance && aInstance !== bInstance
}

/** The speed fields of a reply from the server's stats: only finite numbers >= 0 are kept. */
function speedsOf(stats: GenerationStats | undefined): Pick<CompareReply, 'tokens' | 'tokensPerSecond'> {
  const num = (v: number | undefined): number | null => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : null)
  return { tokens: num(stats?.predictedTokens), tokensPerSecond: num(stats?.tokensPerSecond) }
}

/**
 * Runs one turn. The gate is taken once and given back once however the turn ends (both answered, an error, a stop).
 * One side failing never takes the other side's reply away; a stop ends both (the side that had not started stays empty).
 * Never throws.
 */
export async function runCompareTurn(deps: CompareRunDeps, input: CompareRunInput): Promise<CompareRunResult> {
  let hold: Awaited<ReturnType<CompareRunDeps['acquire']>>
  try {
    hold = await deps.acquire()
  } catch (e) {
    return { refused: errorText(e) }
  }
  const handles = new Set<CompareReplyHandle>()
  const onAbort = (): void => {
    for (const h of [...handles]) h.abort()
  }
  input.signal.addEventListener('abort', onAbort)
  try {
    const candidate = (slot: CompareSlot): CompareCandidate => input[slot]

    const preparing = new Map<CompareSlot, ReturnType<CompareRunDeps['prepare']>>()
    const prepareSide = (slot: CompareSlot): ReturnType<CompareRunDeps['prepare']> => {
      let p = preparing.get(slot)
      if (!p) preparing.set(slot, (p = deps.prepare(candidate(slot), hold.token, input.signal)))
      return p
    }

    const runSide = async (slot: CompareSlot): Promise<void> => {
      const c = candidate(slot)
      if (input.signal.aborted) return void deps.patch(slot, { status: 'stopped' })
      const started = deps.now()
      deps.patch(slot, { status: 'running', text: '', reasoning: '', error: null, finish: null, ms: null, tokens: null, tokensPerSecond: null })
      try {
        const prepared = await prepareSide(slot)
        deps.note(slot, null)
        if (input.signal.aborted) return void deps.patch(slot, { status: 'stopped' })
        if (!prepared || 'failed' in prepared) {
          const error = prepared ? prepared.failed : `Could not load ${c.modelName} for ${c.label}.`
          return void deps.patch(slot, { status: 'failed', error, ms: Math.max(0, deps.now() - started) })
        }
        const reply = deps.startReply({
          slot,
          modelId: c.modelId,
          messages: input.messages[slot],
          sampling: c.sampling,
          adapters: prepared.adapters,
          instanceId: prepared.instanceId,
          token: hold.token,
          onText: (text, reasoning) => deps.patch(slot, { text, reasoning })
        })
        handles.add(reply)
        // A stop that came while the request was being sent.
        if (input.signal.aborted) reply.abort()
        let res: CompareReplyResult
        try {
          res = await reply.done
        } catch (e) {
          res = { text: '', reasoning: '', error: errorText(e), stopped: false, finish: null }
        } finally {
          handles.delete(reply)
        }
        const ms = Math.max(0, deps.now() - started)
        if (res.error) deps.patch(slot, { status: 'failed', text: res.text, reasoning: res.reasoning, error: res.error, finish: null, ms, ...speedsOf(res.stats) })
        else if (res.stopped) deps.patch(slot, { status: 'stopped', text: res.text, reasoning: res.reasoning, error: null, finish: null, ms, ...speedsOf(res.stats) })
        else deps.patch(slot, { status: 'done', text: res.text, reasoning: res.reasoning, error: null, finish: res.finish ?? 'stop', ms, ...speedsOf(res.stats) })
      } catch (e) {
        deps.note(slot, null)
        deps.patch(slot, { status: 'failed', error: errorText(e), ms: Math.max(0, deps.now() - started) })
      }
    }

    if (input.prepareFirst) {
      // All loads first, in column order. A failure here is read back by runSide; it never throws (caught below).
      for (const slot of input.order ?? (['a', 'b'] as CompareSlot[])) {
        if (input.signal.aborted) break
        deps.note(slot, 'Getting this side\'s model ready.')
        await prepareSide(slot).catch(() => undefined)
        deps.note(slot, null)
      }
    }
    const instanceA = deps.readyInstanceId(input.a)
    const instanceB = deps.readyInstanceId(input.b)
    if (runsInParallel(instanceA, instanceB)) {
      await Promise.all([runSide('a'), runSide('b')])
      return { mode: 'parallel' }
    }
    // One after the other, in column order. The note under the second column says why it waits, in words that name no model
    // and no candidate (a blind turn shows it before the vote).
    const [first, second] = input.order ?? ['a', 'b']
    const instanceOf = (slot: CompareSlot): string | undefined => (slot === 'a' ? instanceA : instanceB)
    if (!instanceOf(second)) deps.note(second, 'This side waits for its model to load after the first side has answered.')
    else if (instanceOf(second) === instanceOf(first)) deps.note(second, 'This side starts after the first side has answered (the same model server).')
    else deps.note(second, 'This side starts after the first side has answered.')
    await runSide(first)
    await runSide(second)
    deps.note(second, null)
    return { mode: 'sequential' }
  } finally {
    input.signal.removeEventListener('abort', onAbort)
    hold.release()
  }
}
