// What a call answers when it did not work: always a sentence for the person.
import type { Why } from '@shared/commands'
import type { Answer } from '@shared/types'

/** A message written for the person. Everything else that is thrown is a fault of the app. */
export class UserError extends Error {
  constructor(
    message: string,
    /** Given when it is not about one file alone. */
    readonly why?: Why
  ) {
    super(message)
  }
}

/** This one file cannot be used. Another one may. */
export class BadFile extends UserError {}

/** The engine ended before it answered. */
export class EngineEnded extends UserError {}

export const codeOf = (e: unknown): string => String((e as NodeJS.ErrnoException | null)?.code ?? '')

export const sentence = (e: unknown): string => {
  const text = e instanceof Error ? e.message : String(e)
  return /[.!?)]$/.test(text) ? text : `${text}.`
}

/** What a failed file operation means, for the common cases. */
export function fileProblem(e: unknown, what: string): string {
  switch (codeOf(e)) {
    case 'ENOSPC':
      return `${what}: the drive is full. Free some space and try again.`
    case 'EACCES':
    case 'EPERM':
    case 'EROFS':
      return `${what}: Windows does not allow it. Another program may have the file open, or the folder is protected.`
    case 'EBUSY':
      return `${what}: another program has the file open. Close it and try again.`
    case 'ENOENT':
      return `${what}: the file or folder is not there any more.`
    default:
      return `${what}: ${sentence(e)}`
  }
}

export const ok = <T>(value: T): Answer<T> => ({ ok: true, value })

/** Runs a call and turns whatever it throws into an answer. */
export async function answer<T>(run: () => Promise<T> | T): Promise<Answer<T>> {
  try {
    return ok(await run())
  } catch (e) {
    if (!(e instanceof UserError)) console.error('RulZ Video Upscaler:', e)
    if (!(e instanceof UserError)) return { ok: false, message: `Something unexpected went wrong. ${sentence(e)}` }
    return { ok: false, message: e.message, ...(e.why && { why: e.why }) }
  }
}
