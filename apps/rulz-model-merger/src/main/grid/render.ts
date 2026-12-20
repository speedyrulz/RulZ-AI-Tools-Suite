// The part of a sweep cell that does not depend on a grid: queue one prompt, wait for its end, fetch its image. Shared by
// GridService (sweep cells) and the reference renderer (Model A alone). Behaviour is the one runCell always had.
import type { HistoryEntry, HistoryImage, ComfyEventHandlers } from '../comfy/client'
import type { MergeClient } from '../merge/runner'

/** The part of ComfyClient the grid uses: the runner's, plus reading an image. */
export interface GridClient extends MergeClient {
  viewImage(img: HistoryImage): Promise<Buffer>
}

export class ConnectionLost extends Error {}

export const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

/** What one prompt's run needs to remember (a sweep's Ctx and the reference renderer's state both have it). */
export interface RenderState {
  client: GridClient
  promptId: string | null
  cancelled: boolean
  /** Outcomes of prompts seen on the websocket, by prompt id. */
  outcomes: Map<string, { ok: boolean; message: string }>
  wake: (() => void) | null
  /** A cancel has begun; the run pauses before its next prompt. */
  cancelRequested: boolean
  cancelling: Promise<void> | null
  /** The queuePrompt call in flight (never rejects), or the last one. */
  submitting: Promise<void> | null
}

export interface RenderTiming {
  pollMs?: number
  historyRetryMs?: number
}

export type RenderOutcome = { status: 'ok'; bytes: Buffer; ext: string } | { status: 'error'; message: string } | { status: 'cancelled' }

export function wakeUp(st: Pick<RenderState, 'wake'>): void {
  const w = st.wake
  st.wake = null
  w?.()
}

/** Waits for this prompt's end: websocket events first, with history looked at every pollMs as a safety net. */
export async function waitForPrompt(st: RenderState, promptId: string, timing: RenderTiming): Promise<{ ok: boolean; message: string }> {
  const pollMs = timing.pollMs ?? 3000
  let failures = 0
  let missing = 0
  for (;;) {
    const seen = st.outcomes.get(promptId)
    if (seen) return seen
    if (st.cancelled) return { ok: false, message: 'Cancelled' }
    let timedOut = false
    await Promise.race([
      new Promise<void>((r) => {
        st.wake = r
      }),
      sleep(pollMs).then(() => {
        timedOut = true
      })
    ])
    st.wake = null
    if (st.outcomes.has(promptId) || st.cancelled || !timedOut) continue
    let h: HistoryEntry | null
    try {
      h = await st.client.history(promptId)
      failures = 0
    } catch (e) {
      if (++failures >= 3) throw new ConnectionLost(`Lost the connection to ComfyUI: ${(e as Error).message}`)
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
      if (missing >= 3) return { ok: false, message: 'ComfyUI no longer knows this prompt; it may have been cleared or the server restarted.' }
      continue
    }
    missing = 0
    if (h.error) return { ok: false, message: h.error }
    if (h.completed) return { ok: true, message: '' }
  }
}

/**
 * Queues one prompt, waits for it and fetches the first image of one of `outputs`. The prompt id is stored in `st` the
 * moment the answer arrives, so a cancel that began meanwhile can still stop this prompt.
 */
export async function renderPrompt(st: RenderState, prompt: Record<string, unknown>, outputs: Set<string>, clientId: string, timing: RenderTiming): Promise<RenderOutcome> {
  if (st.cancelled) return { status: 'cancelled' }
  let promptId: string
  try {
    const submit = st.client.queuePrompt(prompt, clientId).then((r) => {
      st.promptId = r.promptId
      return r.promptId
    })
    st.submitting = submit.then(
      () => undefined,
      () => undefined
    )
    promptId = await submit
  } catch (e) {
    const status = (e as { status?: unknown }).status
    // A rejection by ComfyUI (HTTP status) is this cell's problem; no answer at all means the server is gone.
    if (typeof status === 'number') return { status: 'error', message: (e as Error).message }
    throw new ConnectionLost(`Lost the connection to ComfyUI: ${(e as Error).message}`)
  }
  st.promptId = promptId
  if (st.cancelled) return { status: 'cancelled' }
  const outcome = await waitForPrompt(st, promptId, timing)
  // The cancel's own interrupt ends the prompt with an "Interrupted" error: let the cancel finish first, and when it
  // worked the cell is cancelled (cancelUnfinished), not an error.
  if (!outcome.ok && st.cancelRequested && st.cancelling) await st.cancelling.catch(() => undefined)
  if (st.cancelled) return { status: 'cancelled' }
  if (!outcome.ok) return { status: 'error', message: outcome.message }
  // ComfyUI sends execution_success before it writes the history entry, so the entry may appear a moment later.
  let found: { nodeId: string; image: HistoryImage } | undefined
  let historyFailures = 0
  let lastHistoryError = ''
  for (let attempt = 0; attempt < 8; attempt++) {
    if (attempt > 0) {
      await sleep(timing.historyRetryMs ?? 250)
      if (st.cancelled) return { status: 'cancelled' }
    }
    // Like waitForPrompt: one failed look is not a lost connection, three in a row are.
    try {
      const history = await st.client.history(promptId)
      historyFailures = 0
      found = history?.images.find((i) => outputs.has(i.nodeId))
    } catch (e) {
      if (++historyFailures >= 3) throw new ConnectionLost(`Lost the connection to ComfyUI: ${(e as Error).message}`)
      lastHistoryError = (e as Error).message
      continue
    }
    if (found) break
  }
  if (!found) {
    // The last looks failed: say so, rather than claiming ComfyUI returned no image.
    return { status: 'error', message: historyFailures > 0 ? `ComfyUI's history could not be read: ${lastHistoryError}` : 'ComfyUI finished without returning an image.' }
  }
  let bytes: Buffer | undefined
  for (let tries = 1; bytes === undefined; tries++) {
    try {
      bytes = await st.client.viewImage(found.image)
    } catch (e) {
      const status = (e as { status?: unknown }).status
      if (typeof status === 'number') return { status: 'error', message: `The image could not be fetched: ${(e as Error).message}` }
      if (tries >= 3) throw new ConnectionLost(`Lost the connection to ComfyUI: ${(e as Error).message}`)
      await sleep(timing.historyRetryMs ?? 250)
      if (st.cancelled) return { status: 'cancelled' }
    }
  }
  const ext = /\.(png|jpe?g|webp)$/i.exec(found.image.filename)?.[1].toLowerCase() ?? 'png'
  return { status: 'ok', bytes, ext }
}

/**
 * Tells the server to drop this state's prompt: only its prompt id, never the whole queue, never /free. Both calls: the
 * prompt may have started between a look at the queue and the delete; /interrupt with an id only stops that prompt when
 * it is the running one. On a server the app did not start, interrupt is never called (it is for the app's own server
 * only). Throws when nothing worked and the prompt may still be waiting.
 */
export async function stopPrompt(st: RenderState, own: boolean): Promise<void> {
  // A prompt that is still being submitted has no id yet: wait for the answer, then cancel that id.
  if (st.submitting) await st.submitting
  const promptId = st.promptId
  if (promptId && !st.outcomes.has(promptId)) {
    const errors: Error[] = []
    let deleteFailed = false
    try {
      await st.client.deletePending([promptId])
    } catch (e) {
      deleteFailed = true
      errors.push(e as Error)
    }
    if (own) {
      try {
        await st.client.interrupt(promptId)
      } catch (e) {
        errors.push(e as Error)
      }
    }
    // A failed delete with a working interrupt (own server) also looks at the queue: interrupt with an id does
    // nothing for a prompt that is still waiting, which would then run later untracked.
    if (deleteFailed) {
      // Nothing worked: fine when the prompt is no longer waiting (gone, or on a shared server already running),
      // otherwise the caller hears about it.
      let settled = false
      try {
        const q = await st.client.queue()
        const allFailed = errors.length === (own ? 2 : 1)
        settled = !q.pending.includes(promptId) && (allFailed && own ? !q.running.includes(promptId) : true)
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
