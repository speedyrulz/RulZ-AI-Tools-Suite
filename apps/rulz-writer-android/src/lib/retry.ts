import type { WritingJob, WritingRunRequest } from '@shared/phone'
import { actionProblem, isProseAction, PROSE_ACTIONS, type ActionDef } from './runs'

// Retry: the same request apart from the note. The positions of a request (cursor, selection) only fit the text they
// were made in, so they are sent again only with that very text; otherwise the passage is chosen anew.

/** A passage chosen for a retry, with the text it was chosen in. */
export interface Passage {
  text: string
  from: number
  to: number
}

/** What a retry reads and does, always as it is at that moment (wired to the stores in components/JobCards.tsx). */
export interface RetryEnv {
  job: (id: string) => WritingJob | undefined
  /** A job of any project is running: the computer takes one at a time. */
  busy: () => boolean
  /** The computer answers and the project is open there. */
  online: () => boolean
  /** The text the job was sent with, or null when the phone no longer has it. */
  original: (job: WritingJob) => string | null
  buffer: () => { folder: string; path: string; text: string; baseHash: string; readOnly: boolean } | null
  /** The file of the job's scene, when it is in the open project. */
  scenePath: (job: WritingJob) => string | null
  /** The chapter of a chapter action is in the open project. */
  chapterThere: (job: WritingJob) => boolean
  sceneText: (sceneId: string) => Promise<{ text: string; baseHash: string } | null>
  run: (req: WritingRunRequest) => Promise<WritingJob | null>
}

export type RetryNeed =
  /** Nothing to choose. */
  | { kind: 'same' }
  /** The scene of the job is not the one on screen. */
  | { kind: 'elsewhere' }
  /** The text changed: where to work has to be chosen again. */
  | { kind: 'passage'; selection: boolean }
  /** A changed scene, for an action on the whole scene. */
  | { kind: 'draft' }
  /** A scene summary reads the scene as it is now. */
  | { kind: 'summary' }

/** The computer takes no note with a summary. */
export const takesNote = (request: Pick<WritingRunRequest, 'action'>): boolean => request.action !== 'summarizeScene' && request.action !== 'summarizeChapter'

export function actionOf(request: Pick<WritingRunRequest, 'action' | 'variant' | 'selection'>): ActionDef | undefined {
  if (!isProseAction(request.action)) return undefined
  return (
    PROSE_ACTIONS.find((a) => a.action === request.action && a.variant === request.variant) ??
    // (A request this version doesn't know the like of: what it was sent with says whether it needs a passage.)
    { ...PROSE_ACTIONS.find((a) => a.action === request.action)!, needsSelection: !!request.selection, needsNote: false }
  )
}

/** The open buffer, when it holds the job's scene. */
function bufferOf(env: RetryEnv, job: WritingJob): ReturnType<RetryEnv['buffer']> {
  const b = env.buffer()
  return b && b.folder === job.folder && b.path === env.scenePath(job) ? b : null
}

/** Why Retry is off, or null. */
export function retryBlock(env: RetryEnv, job: WritingJob): string | null {
  if (env.busy()) return 'Retry waits until the running job is finished.'
  if (!env.online()) return 'Retry needs your computer.'
  if (job.request.sceneId !== null && !env.scenePath(job)) return 'The scene this was written for is not in the project any more.'
  if (job.request.chapterId && !env.chapterThere(job)) return 'The chapter this was written for is not in the project any more.'
  if (bufferOf(env, job)?.readOnly) return 'This scene is read-only, so Retry is off.'
  return null
}

export function retryNeed(env: RetryEnv, job: WritingJob): RetryNeed {
  if (job.request.action === 'summarizeScene') return { kind: 'summary' }
  const def = actionOf(job.request)
  if (!def) return { kind: 'same' }
  const b = bufferOf(env, job)
  if (!b) return { kind: 'elsewhere' }
  if (b.text === env.original(job)) return { kind: 'same' }
  return def.action === 'draftScene' ? { kind: 'draft' } : { kind: 'passage', selection: def.needsSelection }
}

export type RetryOutcome = { ok: true; id: string } | { ok: false; reason: string }

/** A retry is being sent: a second tap does nothing. */
let sending = false

/**
 * Starts the job again with this note. The old job is left as it is. Null: nothing was done, because one is being sent.
 */
export async function retryJob(env: RetryEnv, id: string, note: string, passage?: Passage): Promise<RetryOutcome | null> {
  if (sending) return null
  const job = env.job(id)
  if (!job) return { ok: false, reason: 'This result is gone.' }
  const blocked = retryBlock(env, job)
  if (blocked) return { ok: false, reason: blocked }
  const request = { ...job.request, note: note.trim() }
  const def = actionOf(job.request)
  if (def?.needsNote && !request.note) return { ok: false, reason: 'Write a note first.' }
  const need = retryNeed(env, job)
  const b = bufferOf(env, job)
  let req: WritingRunRequest
  sending = true
  try {
    if (need.kind === 'summary') {
      const now = job.request.sceneId ? await env.sceneText(job.request.sceneId) : null
      if (!now) return { ok: false, reason: 'The scene could not be read.' }
      if (!now.text.trim()) return { ok: false, reason: 'This scene has no text to summarize yet.' }
      req = { ...request, text: now.text, baseHash: now.baseHash, cursor: now.text.length, selection: null }
    } else if (!def) {
      // Chapter summaries and outline plans: the computer reads the project itself.
      req = { ...request, text: '' }
    } else if (need.kind === 'elsewhere' || !b) {
      return { ok: false, reason: 'Open the scene this was written for first.' }
    } else if (need.kind === 'same') {
      req = { ...request, text: b.text, baseHash: b.baseHash }
    } else if (need.kind === 'draft') {
      req = { ...request, text: b.text, baseHash: b.baseHash, cursor: b.text.length, selection: null }
    } else {
      if (!passage || passage.text !== b.text) return { ok: false, reason: 'The scene changed. Choose the passage again.' }
      const from = Math.min(passage.from, passage.to)
      const to = Math.min(Math.max(passage.from, passage.to), b.text.length)
      const problem = actionProblem(def, { text: b.text, baseHash: b.baseHash, selectionStart: from, selectionEnd: to }, request.note)
      if (problem) return { ok: false, reason: problem }
      req = { ...request, text: b.text, baseHash: b.baseHash, cursor: to, selection: to > from ? { from, to } : null }
    }
    const started = await env.run(req)
    return started ? { ok: true, id: started.id } : { ok: false, reason: 'Your computer did not start it. Your note is kept.' }
  } finally {
    sending = false
  }
}
