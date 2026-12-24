import type { WritingAlt, WritingJob } from '@shared/phone'
import { choose, partsOf, type Choice, type PickState } from './partial'

// Accepting a prose result: the alternative's text is the whole scene as it would be after the action, made on
// the text the phone sent. It is only safe to apply when the phone's buffer is still that text.

export const STALE_MESSAGE = 'The text changed since this was written.'
export const WRONG_SCENE_MESSAGE = 'Open the scene this was written for first.'
export const NOTHING_TICKED_MESSAGE = 'Nothing is ticked, so there is nothing to put in the scene.'
export const NO_TEXT_MESSAGE = 'There is no text to put in the scene.'
export const UNCHANGED_MESSAGE = 'Your scene already has this text, so there is nothing to change.'
export const NOT_SAVED_MESSAGE = 'It wasn’t saved. Look at the message above the text.'

export interface RunMemo {
  /** The buffer text the run was started with. */
  text: string
  baseHash: string
}

export interface AcceptInput {
  /** The file the editor holds, and the project and scene file the job was written for. */
  bufferFolder: string
  bufferPath: string
  expectedFolder: string
  expectedPath: string | null
  /** What the editor holds now. */
  bufferText: string
  bufferDirty: boolean
  /** The disk hash the editor is based on now. */
  bufferBaseHash: string
  job: WritingJob
  /** The text sent with the run, remembered on the phone; null when the phone no longer has it (app restarted). */
  memo: RunMemo | null
}

export type AcceptCheck = { ok: true } | { ok: false; reason: string }

/**
 * The accept check. With the remembered request text: the buffer must equal it. Without it (after a restart),
 * only a clean buffer on the same base as the job's is trusted.
 */
export function checkAccept(input: AcceptInput): AcceptCheck {
  const { job, memo } = input
  if (job.result?.kind !== 'prose') return { ok: false, reason: 'This result has no text to apply.' }
  // The buffer must be the scene file the result was written for, in the same project.
  if (!input.expectedPath || input.bufferFolder !== input.expectedFolder || input.bufferPath !== input.expectedPath) return { ok: false, reason: WRONG_SCENE_MESSAGE }
  if (memo) return input.bufferText === memo.text ? { ok: true } : { ok: false, reason: STALE_MESSAGE }
  if (!input.bufferDirty && input.bufferBaseHash === job.request.baseHash) return { ok: true }
  return { ok: false, reason: STALE_MESSAGE }
}

export function pickAlt(job: WritingJob, index: number): WritingAlt | null {
  if (job.result?.kind !== 'prose') return null
  return job.result.alts[index] ?? null
}

/** The sticky list a scene gets when a result's new sticky entries are accepted. */
export function mergeSticky(current: string[], added: string[]): string[] {
  const out = [...current]
  for (const id of added) if (!out.includes(id)) out.push(id)
  return out
}

/** The text a job was started with: remembered with the run, or with what the owner chose from its result. */
export function originalFor(memo: Pick<RunMemo, 'text'> | null | undefined, pick: { original: string } | undefined): string | null {
  return memo?.text ?? pick?.original ?? null
}

/** Why there is nothing to accept, or null. */
export function emptyReason(c: Choice): string | null {
  if (!c.unchanged) return null
  if (c.edited) return c.part.trim() ? UNCHANGED_MESSAGE : NO_TEXT_MESSAGE
  return c.ticks.length > 0 && !c.ticks.some(Boolean) ? NOTHING_TICKED_MESSAGE : UNCHANGED_MESSAGE
}

/** What accepting reads and changes, always as it is at that moment (wired to the stores in components/ResultParts.tsx). */
export interface AcceptEnv {
  job: (id: string) => WritingJob | undefined
  memo: (id: string) => RunMemo | null
  pick: (id: string, alt: number) => (PickState & { original: string }) | undefined
  buffer: () => { folder: string; path: string; text: string; baseHash: string; dirty: boolean } | null
  /** The file of the job's scene, when its project is open. */
  scenePath: (job: WritingJob) => string | null
  applyText: (text: string) => Promise<boolean>
  keepSticky: (job: WritingJob, ids: string[]) => Promise<void>
  /** The scene has the text (`typed`: by hand): the choice is used up, and text typed in the other alternatives is kept. */
  accepted: (id: string, alt: number, typed?: string) => void
  dismiss: (id: string) => Promise<void>
}

export type AcceptOutcome = { ok: true } | { ok: false; reason: string }

/** Whether a result could be put in the scene as it is now. */
export function checkNow(env: AcceptEnv, job: WritingJob, original: string | null): AcceptCheck {
  const b = env.buffer()
  return checkAccept({
    bufferFolder: b?.folder ?? '',
    bufferPath: b?.path ?? '',
    expectedFolder: job.folder,
    expectedPath: env.scenePath(job),
    bufferText: b?.text ?? '',
    bufferDirty: b?.dirty ?? true,
    bufferBaseHash: b?.baseHash ?? '',
    job,
    memo: original === null ? null : { text: original, baseHash: job.request.baseHash }
  })
}

/** Jobs whose result is being saved: a second tap does nothing. */
const accepting = new Set<string>()

/**
 * Puts the chosen parts (or the text typed over them) of a result in the scene. Everything is read here, not on
 * screen. When it is refused or not saved, the result and the choice stay as they are. Null: nothing was done, because
 * it is under way or was done already.
 */
export async function acceptResult(env: AcceptEnv, id: string, altIndex: number): Promise<AcceptOutcome | null> {
  const job = env.job(id)
  if (!job || accepting.has(id)) return null
  const alt = pickAlt(job, altIndex)
  if (!alt) return { ok: false, reason: 'This result has no text to apply.' }
  const pick = env.pick(id, altIndex)
  const original = originalFor(env.memo(id), pick)
  const check = checkNow(env, job, original)
  if (!check.ok) return check
  const choice = choose(partsOf(job.request, alt, original), pick)
  const nothing = emptyReason(choice)
  if (nothing) return { ok: false, reason: nothing }
  // (Also when the text it was written from is not known: the scene as it is now is what counts.)
  if (choice.text === env.buffer()?.text) return { ok: false, reason: UNCHANGED_MESSAGE }
  accepting.add(id)
  try {
    if (!(await env.applyText(choice.text))) return { ok: false, reason: NOT_SAVED_MESSAGE }
    env.accepted(id, altIndex, pick?.edit)
    const sticky = job.result?.kind === 'prose' ? job.result.newSticky : []
    if (sticky.length) await env.keepSticky(job, sticky)
    // (Gone from the phone at once. The computer hears it when it can.)
    void env.dismiss(id)
    return { ok: true }
  } finally {
    accepting.delete(id)
  }
}
