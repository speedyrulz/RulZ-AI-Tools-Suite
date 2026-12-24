// Shared by the run panel ("Fix this" button), the main process and the tests.
import type { RunPreview } from './types'

const ERROR_LINE =
  /\b\w*(?:Error|Exception)\b:|Traceback \(most recent call last\)|\bUncaught\b|Cannot find module|npm (?:ERR!|error)|\bERR_[A-Z_]+\b|\bfatal error\b/

/** True when app output looks like it contains an error message. */
export function outputLooksLikeError(output: string): boolean {
  return ERROR_LINE.test(output)
}

/** The page in the preview has something for "Fix this": its errors, or a page that crashed, hangs or did not load. */
export function pageHasProblems(preview: RunPreview | undefined): preview is RunPreview {
  return !!preview?.open && (!!preview.problem || preview.problems.length > 0)
}
