// Sentences for the user instead of error codes.
import type { Result } from '@shared/types'
import { errorCode } from './fileSystem'

/** An error whose message is already a sentence for the user. */
export class Refused extends Error {}

/** The user pressed Cancel. */
export class Cancelled extends Error {
  constructor() {
    super('Cancelled.')
  }
}

const SENTENCES: Record<string, string> = {
  ENOENT: 'It could not be found. It may have been moved, renamed or deleted.',
  EACCES: 'Windows does not allow this. It may be in use, or you may not have the rights for it.',
  EPERM: 'Windows does not allow this. It may be in use, or you may not have the rights for it.',
  EBUSY: 'It is in use by another program.',
  ENOSPC: 'There is not enough free space on the drive.',
  EDQUOT: 'There is not enough free space on the drive.',
  ENAMETOOLONG: 'The name or the path is too long.',
  EEXIST: 'Something with this name already exists.',
  ENOTEMPTY: 'The folder is not empty.',
  ENOTDIR: 'This is not a folder.',
  EISDIR: 'This is a folder, or the drive does not support this.',
  EROFS: 'The drive is write-protected.',
  EMFILE: 'Too many files are open. Try again in a moment.',
  ENFILE: 'Too many files are open. Try again in a moment.',
  EIO: 'The drive reported an error while reading or writing.',
  EFBIG: 'The file is too large for this drive.',
  EINVAL: 'Windows does not accept this name or path.',
  ENXIO: 'The drive is not ready.',
  ENODEV: 'The drive is not ready.',
  ENOTCONN: 'The network place cannot be reached.',
  ETIMEDOUT: 'The network place did not answer in time.',
  EHOSTUNREACH: 'The network place cannot be reached.',
  ENETUNREACH: 'The network place cannot be reached.',
  ECONNRESET: 'The connection to the network place was lost.',
  ELOOP: 'The link points back to itself.',
  EXDEV: 'It is on another drive.'
}

export function reasonFor(e: unknown): string {
  if (e instanceof Refused || e instanceof Cancelled) return e.message
  const code = errorCode(e)
  return SENTENCES[code] ?? (code ? `Windows reported an error (${code}).` : 'Something unexpected went wrong.')
}

/** Runs a call and turns a thrown error into a failed Result. */
export async function toResult<T>(work: () => Promise<T>): Promise<Result<T>> {
  try {
    return { ok: true, value: await work() }
  } catch (e) {
    if (!(e instanceof Refused) && !errorCode(e)) console.error('RulZ File Manager:', e)
    return { ok: false, error: reasonFor(e) }
  }
}
