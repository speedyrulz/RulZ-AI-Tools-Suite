// The ComfyUI folder a user gives for a server on this PC: is it one?
import { stat } from 'node:fs/promises'
import { join } from 'node:path'

/** How long a folder may take to answer before it counts as "cannot be looked at" (a sleeping drive, a share). */
export const STAT_TIMEOUT_MS = 3000

/** Whether a path is a folder; false for a missing path, one that cannot be looked at, or one that does not answer
 *  within `timeoutMs`. Never blocks the main process: the look is asynchronous. */
export async function isDirectory(path: string, timeoutMs = STAT_TIMEOUT_MS): Promise<boolean> {
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    const answer = stat(path).then((s) => s.isDirectory())
    answer.catch(() => undefined) // a late failure after the timeout is not an unhandled rejection
    const late = new Promise<boolean>((resolve) => {
      timer = setTimeout(() => resolve(false), timeoutMs)
    })
    return await Promise.race([answer, late])
  } catch {
    return false
  } finally {
    if (timer) clearTimeout(timer)
  }
}

/** A full Windows path: a drive letter and a slash (`C:\ai`), or a UNC path with server and share (`\\server\share`).
 *  Not a rooted path without a drive (`\ai`, `/ai`) nor a drive-relative one (`C:ai`). */
export function isFullWindowsPath(path: string): boolean {
  return /^[A-Za-z]:[\\/]/.test(path) || /^[\\/]{2}[^\\/]+[\\/]+[^\\/]+/.test(path)
}

/** A folder as typed, cleaned: surrounding spaces and quotes off, no closing slash (`C:\` stays). */
export function cleanFolder(text: string): string {
  const t = text.trim().replace(/^"(.*)"$/, '$1').trim()
  const cut = t.replace(/[\\/]+$/, '')
  return /^[A-Za-z]:$/.test(cut) ? `${cut}\\` : cut
}

/** undefined when `folder` is a ComfyUI folder (exists and holds `models`), else the plain reason it is not. */
export async function comfyFolderProblem(folder: string, dir: (p: string) => Promise<boolean> = isDirectory): Promise<string | undefined> {
  if (!isFullWindowsPath(folder)) return 'Give the whole path, like C:\\ai\\ComfyUI.'
  if (!(await dir(folder))) return 'That folder does not exist.'
  if (!(await dir(join(folder, 'models')))) return 'That folder has no models folder, so it does not look like a ComfyUI folder.'
  return undefined
}
