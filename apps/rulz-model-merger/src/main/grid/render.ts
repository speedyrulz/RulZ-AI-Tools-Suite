// The part of a sweep cell that does not depend on a grid: queue one prompt, wait for its end, fetch its image. Shared by
// GridService (sweep cells) and the reference renderer (Model A alone). Behaviour is the one runCell always had.
import { randomUUID } from 'node:crypto'
import { ComfyError, type ComfyEventHandlers, type HistoryEntry, type HistoryImage, type QueuedPrompt } from '../comfy/client'
import type { MergeClient } from '../merge/runner'

/** The part of ComfyClient the grid uses: the runner's, plus a prompt id of its own and reading an image. */
export interface GridClient extends MergeClient {
  queuePrompt(
    prompt: Record<string, unknown>,
    clientId: string,
    extraData?: Record<string, unknown>,
    promptId?: string
  ): Promise<QueuedPrompt>
  viewImage(img: HistoryImage): Promise<Buffer>
}

export class ConnectionLost extends Error {}

export const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

/** How a prompt ended; `nodeId`: the node that failed, when the server names it. */
export interface PromptOutcome {
  ok: boolean
  message: string
  nodeId?: string | null
}

/** What one prompt's run needs to remember (a sweep's Ctx and the reference renderer's state both have it). */
export interface RenderState {
  client: GridClient
  promptId: string | null
  cancelled: boolean
  /** Outcomes of prompts seen on the websocket, by prompt id. */
  outcomes: Map<string, PromptOutcome>
  wake: (() => void) | null
  /** A cancel has begun; the run pauses before its next prompt. */
  cancelRequested: boolean
  cancelling: Promise<void> | null
  /** A cancel could not reach the server: from then on timeouts count like any failure, so the run ends soon. */
  cancelFailed?: boolean
  /** The queuePrompt call in flight (never rejects), or the last one. */
  submitting: Promise<void> | null
}

export interface RenderTiming {
  pollMs?: number
  historyRetryMs?: number
  /** How long a server may leave every request unanswered before it counts as lost (default 10 minutes). */
  silentMs?: number
}

export type RenderOutcome =
  /** `frames`: how many images the output returned (the first one is `bytes`). `extraError`: why an extra node failed. */
  | { status: 'ok'; bytes: Buffer; ext: string; frames: number; extraError?: string }
  /** `extra`: only the prompt with the extra nodes is known to fail, so it is worth a try without them. */
  | { status: 'error'; message: string; extra?: true }
  | { status: 'cancelled' }

export function wakeUp(st: Pick<RenderState, 'wake'>): void {
  const w = st.wake
  st.wake = null
  w?.()
}

const SILENT_MS = 10 * 60_000

/** The client's timeout: no HTTP status and not refused. A server that loads a big model can be this slow. */
const timedOut = (e: unknown): boolean => e instanceof ComfyError && e.status === undefined && e.unreachable !== true

/** A submit whose answer was lost on the way (connection reset, or a gateway's 502 and up): the server may have the prompt. */
const answerLost = (e: unknown): boolean => {
  const { maybeSent, status } = e as { maybeSent?: unknown; status?: unknown }
  return maybeSent === true && !(typeof status === 'number' && status < 400)
}

/** Counts failed requests in a row. Three failures mean the server is gone; timeouts only after silentMs without an answer. */
class Contact {
  private failures = 0
  private silentSince: number | null = null
  constructor(
    private readonly st: Pick<RenderState, 'cancelFailed'>,
    private readonly silentMs = SILENT_MS
  ) {}

  answered(): void {
    this.failures = 0
    this.silentSince = null
  }

  /** Throws ConnectionLost when it is time to give up. */
  failed(e: unknown): void {
    if (timedOut(e) && !this.st.cancelFailed) {
      this.failures = 0
      this.silentSince ??= Date.now()
      if (Date.now() - this.silentSince < this.silentMs) return
    } else if (++this.failures < 3) return
    throw new ConnectionLost(`Lost the connection to ComfyUI: ${(e as Error).message}`)
  }
}

/**
 * Waits for this prompt's end: websocket events first, with history looked at every pollMs as a safety net. `accepted` is
 * false when the server never answered the submit, so it may not have the prompt.
 */
export async function waitForPrompt(st: RenderState, promptId: string, timing: RenderTiming, accepted = true): Promise<PromptOutcome> {
  const pollMs = timing.pollMs ?? 3000
  const contact = new Contact(st, timing.silentMs)
  let missing = 0
  for (;;) {
    const seen = st.outcomes.get(promptId)
    if (seen) return seen
    if (st.cancelled) return { ok: false, message: 'Cancelled' }
    let due = false
    await Promise.race([
      new Promise<void>((r) => {
        st.wake = r
      }),
      sleep(pollMs).then(() => {
        due = true
      })
    ])
    st.wake = null
    if (st.outcomes.has(promptId) || st.cancelled || !due) continue
    let h: HistoryEntry | null
    try {
      h = await st.client.history(promptId)
      contact.answered()
    } catch (e) {
      contact.failed(e)
      continue
    }
    if (!h) {
      try {
        const q = await st.client.queue()
        const known = q.running.includes(promptId) || q.pending.includes(promptId)
        missing = known ? 0 : missing + 1
      } catch {
        continue
      }
      if (missing >= 3) {
        const message = accepted
          ? 'ComfyUI no longer knows this prompt; it may have been cleared or the server restarted.'
          : 'ComfyUI did not answer the request and did not take this prompt.'
        return { ok: false, message }
      }
      continue
    }
    missing = 0
    if (h.error) return { ok: false, message: h.error, nodeId: h.errorNode ?? null }
    if (h.completed) return { ok: true, message: '' }
  }
}

/**
 * Queues one prompt, waits for it and fetches the first image of one of `outputs`. The prompt id is stored in `st` the
 * moment the answer arrives, so a cancel that began meanwhile can still stop this prompt. `extras`: nodes the image does not
 * need (a clip's). When one of them fails the image is still fetched: ComfyUI keeps the outputs of the nodes that ran before.
 */
export async function renderPrompt(
  st: RenderState,
  prompt: Record<string, unknown>,
  outputs: Set<string>,
  clientId: string,
  timing: RenderTiming,
  extras?: ReadonlySet<string>
): Promise<RenderOutcome> {
  if (st.cancelled) return { status: 'cancelled' }
  let promptId: string
  let accepted = true
  /** Why the server leaves the extra nodes out, when it does. */
  let dropped: string | null = null
  // An id made here, so a submit that got no answer (too slow, or lost on the way) can still be found (and stopped) on the server.
  const wantedId = randomUUID()
  try {
    const submit = st.client.queuePrompt(prompt, clientId, undefined, wantedId).then(
      (r) => {
        st.promptId = r.promptId
        dropped = r.dropped?.find((d) => extras?.has(d.nodeId))?.message ?? null
        return r.promptId
      },
      (e: unknown) => {
        if (!timedOut(e) && !answerLost(e)) throw e
        accepted = false
        st.promptId = wantedId
        return wantedId
      }
    )
    st.submitting = submit.then(
      () => undefined,
      () => undefined
    )
    promptId = await submit
  } catch (e) {
    const status = (e as { status?: unknown }).status
    // A rejection by ComfyUI (HTTP status) is this cell's problem; no answer at all means the server is gone.
    if (typeof status === 'number') return { status: 'error', message: (e as Error).message, ...(extras ? { extra: true } : {}) }
    throw new ConnectionLost(`Lost the connection to ComfyUI: ${(e as Error).message}`)
  }
  st.promptId = promptId
  if (st.cancelled) return { status: 'cancelled' }
  const outcome = await waitForPrompt(st, promptId, timing, accepted)
  // The cancel's own interrupt ends the prompt with an "Interrupted" error: let the cancel finish first, and when it
  // worked the cell is cancelled (cancelUnfinished), not an error.
  if (!outcome.ok && st.cancelRequested && st.cancelling) await st.cancelling.catch(() => undefined)
  if (st.cancelled) return { status: 'cancelled' }
  const extraError = outcome.ok ? (dropped as string | null) : outcome.nodeId && extras?.has(outcome.nodeId) ? outcome.message : null
  if (!outcome.ok && extraError === null) return { status: 'error', message: outcome.message }
  // ComfyUI sends execution_success before it writes the history entry, so the entry may appear a moment later.
  let found: { nodeId: string; image: HistoryImage } | undefined
  let frames = 0
  const contact = new Contact(st, timing.silentMs)
  let lastHistoryError = ''
  let looks = 0
  for (let first = true; looks < 8; first = false) {
    if (!first) {
      await sleep(timing.historyRetryMs ?? 250)
      if (st.cancelled) return { status: 'cancelled' }
    }
    // Like waitForPrompt: one failed look is not a lost connection, and a timeout is not a look.
    try {
      const history = await st.client.history(promptId)
      looks++
      contact.answered()
      lastHistoryError = ''
      const images = history?.images.filter((i) => outputs.has(i.nodeId)) ?? []
      found = images[0]
      frames = images.length
    } catch (e) {
      contact.failed(e)
      if (!timedOut(e)) looks++
      lastHistoryError = (e as Error).message
      continue
    }
    if (found) break
  }
  if (!found) {
    if (extraError !== null) return { status: 'error', message: extraError, extra: true }
    // The last looks failed: say so, rather than claiming ComfyUI returned no image.
    return { status: 'error', message: lastHistoryError ? `ComfyUI's history could not be read: ${lastHistoryError}` : 'ComfyUI finished without returning an image.' }
  }
  contact.answered()
  let bytes: Buffer | undefined
  while (bytes === undefined) {
    try {
      bytes = await st.client.viewImage(found.image)
    } catch (e) {
      const status = (e as { status?: unknown }).status
      if (typeof status === 'number') return { status: 'error', message: `The image could not be fetched: ${(e as Error).message}` }
      contact.failed(e)
      await sleep(timing.historyRetryMs ?? 250)
      if (st.cancelled) return { status: 'cancelled' }
    }
  }
  const ext = /\.(png|jpe?g|webp)$/i.exec(found.image.filename)?.[1].toLowerCase() ?? 'png'
  return { status: 'ok', bytes, ext, frames, ...(extraError !== null ? { extraError } : {}) }
}

/**
 * Tells the server to drop this state's prompt: only its prompt id, never the whole queue, never /free. Both calls: the
 * prompt may have started between a look at the queue and the delete; /interrupt with an id only stops that prompt when
 * it is the running one. On a server the app did not start, interrupt is never called (it is for the app's own server
 * only). Throws when a call failed and the prompt may still be waiting, or (own server) still be running.
 */
export async function stopPrompt(st: RenderState, own: boolean): Promise<void> {
  // A prompt that is still being submitted has no id yet: wait for the answer, then cancel that id.
  if (st.submitting) await st.submitting
  const promptId = st.promptId
  if (promptId && !st.outcomes.has(promptId)) {
    const errors: Error[] = []
    let interruptFailed = false
    try {
      await st.client.deletePending([promptId])
    } catch (e) {
      errors.push(e as Error)
    }
    if (own) {
      try {
        await st.client.interrupt(promptId)
      } catch (e) {
        interruptFailed = true
        errors.push(e as Error)
      }
    }
    // One of the two is not enough: the delete does nothing for a prompt that runs, and interrupt with an id nothing for
    // one that still waits (it would run later, untracked). So after any failure the queue says whether the prompt is gone.
    if (errors.length > 0) {
      let settled = false
      try {
        const q = await st.client.queue()
        // On a shared server a running prompt is left to end by itself.
        settled = !q.pending.includes(promptId) && !(interruptFailed && q.running.includes(promptId))
      } catch {
        settled = false
      }
      if (!settled) throw errors[0]
    }
  }
}

/** The websocket of a state that only needs outcomes (no progress): used by the reference renderer. */
export function openOutcomeSocket(st: RenderState, clientId: string): { close(): void } {
  const handlers: ComfyEventHandlers = {
    onSuccess: (id) => {
      st.outcomes.set(id, { ok: true, message: '' })
      wakeUp(st)
    },
    onError: (p) => {
      st.outcomes.set(p.promptId, { ok: false, message: p.message })
      wakeUp(st)
    },
    onClose: () => wakeUp(st)
  }
  return st.client.openEvents(clientId, handlers)
}
