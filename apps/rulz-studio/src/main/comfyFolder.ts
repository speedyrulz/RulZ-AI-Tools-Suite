// The ComfyUI folder a user gives for a server on this PC: is it one?
import { statSync } from 'node:fs'
import { isAbsolute, join } from 'node:path'

/** Whether a path is a folder; false for a missing path or one that cannot be looked at. */
export function isDirectory(path: string): boolean {
  try {
    return statSync(path).isDirectory()
  } catch {
    return false
  }
}

/** A folder as typed, cleaned: surrounding spaces and quotes off, no closing slash (`C:\` stays). */
export function cleanFolder(text: string): string {
  const t = text.trim().replace(/^"(.*)"$/, '$1').trim()
  const cut = t.replace(/[\\/]+$/, '')
  return /^[A-Za-z]:$/.test(cut) ? `${cut}\\` : cut
}

/** undefined when `folder` is a ComfyUI folder (exists and holds `models`), else the plain reason it is not. */
export function comfyFolderProblem(folder: string, dir: (p: string) => boolean = isDirectory): string | undefined {
  if (!isAbsolute(folder)) return 'Give the whole path, like C:\\ai\\ComfyUI.'
  if (!dir(folder)) return 'That folder does not exist.'
  if (!dir(join(folder, 'models'))) return 'That folder has no models folder, so it does not look like a ComfyUI folder.'
  return undefined
}
