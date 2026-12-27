// Windows paths: what a user may type, what a root is, and which names are allowed. No file access.
import { win32 } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Refused } from './errors'

const DRIVE_PATH = /^[A-Za-z]:\\/
const UNC_PATH = /^\\\\[^\\?.][^\\]*\\[^\\]+/
const RESERVED = /^(con|prn|aux|nul|conin\$|conout\$|com[0-9\u00b9\u00b2\u00b3]|lpt[0-9\u00b9\u00b2\u00b3])$/i
// eslint-disable-next-line no-control-regex
const BAD_CHARACTERS = /[\\/:*?"<>|\u0000-\u001f]/

export function isNetworkPath(path: string): boolean {
  return path.startsWith('\\\\')
}

/**
 * A full, tidy path ("C:\a\b", "\\server\share\a") or null. "C:\a\" loses its last backslash, a root keeps it.
 * Refused: relative paths, "C:a", device paths and names with characters Windows does not allow (also "file:stream").
 */
export function fullPath(value: string): string | null {
  if (typeof value !== 'string' || value.length === 0 || value.length > 32_000 || value.includes('\0')) return null
  let p = value.replace(/\//g, '\\')
  const long = /^\\\\\?\\(UNC\\)?/i.exec(p)
  if (long) p = long[1] ? `\\\\${p.slice(long[0].length)}` : p.slice(long[0].length)
  if (!DRIVE_PATH.test(p) && !UNC_PATH.test(p)) return null
  p = win32.normalize(p)
  if (!DRIVE_PATH.test(p) && !UNC_PATH.test(p)) return null
  const root = win32.parse(p).root
  const rest = p.slice(root.length).replace(/\\+$/, '')
  if (rest.split('\\').some((part) => BAD_CHARACTERS.test(part))) return null
  const tidyRoot = DRIVE_PATH.test(root) ? root[0].toUpperCase() + root.slice(1) : root.endsWith('\\') ? root : `${root}\\`
  return tidyRoot + rest
}

/** The top of a drive or of a network share. */
export function isRoot(path: string): boolean {
  const p = fullPath(path)
  return p !== null && win32.parse(p).root.length === p.length
}

/** The folder at the top of each drive in which Windows keeps what was deleted. */
export const RECYCLE_BIN = '$RECYCLE.BIN'

/** A drive's Recycle Bin folder, or something in it. */
export function isInRecycleBin(path: string): boolean {
  const root = win32.parse(path).root
  return sameText(path.slice(root.length).split('\\')[0], RECYCLE_BIN)
}

/** null at the top of a drive or share. */
export function parentOf(path: string): string | null {
  return isRoot(path) ? null : win32.dirname(path)
}

/** Joins without tidying, so that a name read from the disk stays exactly as it is. */
export function childOf(folder: string, name: string): string {
  return folder.endsWith('\\') ? folder + name : `${folder}\\${name}`
}

export function baseName(path: string): string {
  return path.slice(path.lastIndexOf('\\') + 1)
}

/** Windows compares names without case. */
export function sameText(a: string, b: string): boolean {
  return a.toLowerCase() === b.toLowerCase()
}

/** True when `path` is `folder` or anywhere inside it (as text, ignoring case). */
export function isAtOrInside(path: string, folder: string): boolean {
  const p = path.toLowerCase()
  const f = folder.toLowerCase()
  return p === f || p.startsWith(f.endsWith('\\') ? f : `${f}\\`)
}

/** As `isAtOrInside` for many folders (in lower case) in one step, so that 50,000 files take no 50,000 comparisons each. */
export function isAtOrInsideAny(path: string, folders: ReadonlySet<string>): boolean {
  if (folders.size === 0) return false
  for (let at = path.toLowerCase(); ; ) {
    if (folders.has(at)) return true
    const up = win32.dirname(at)
    if (up === at) return false
    at = up
  }
}

/**
 * The Windows shell (Recycle Bin, opening a file) drops a dot or space at the end of a name and takes "nul" as a device: it
 * would then work on ANOTHER file than the one shown. Such paths are never handed to it.
 */
export function isShellSafe(path: string): boolean {
  const root = win32.parse(path).root
  return path
    .slice(root.length)
    .split('\\')
    .every((part) => !/[. ]$/.test(part) && !RESERVED.test(part))
}

/** What is wrong with a new name, as a sentence, or null when it is fine. */
export function nameProblem(name: string): string | null {
  if (name.trim() === '') return 'Type a name.'
  if (name === '.' || name === '..') return 'This name is not allowed.'
  if (BAD_CHARACTERS.test(name)) return 'A name cannot contain any of these characters: \\ / : * ? " < > |'
  if (/[. ]$/.test(name)) return 'A name cannot end with a space or a dot.'
  if (RESERVED.test(name.split('.')[0].trimEnd())) return `Windows keeps the name "${name}" for itself. Choose another one.`
  if (name.length > 255) return 'The name is too long.'
  return null
}

function expand(text: string, env: Record<string, string | undefined>): string {
  return text.replace(/%([^%]+)%/g, (whole, name: string) => {
    const key = Object.keys(env).find((k) => k.toLowerCase() === name.toLowerCase())
    return (key && env[key]) || whole
  })
}

/**
 * The folders a typed address may mean, best first: the text exactly as it is (a folder may really be named "%TEMP%"), then
 * with quotes, spaces, %NAMES% and slashes worked out.
 */
export function addressCandidates(typed: string, env: Record<string, string | undefined>): string[] {
  let text = typed.trim()
  if (text === '') throw new Refused('Type the path of a folder.')
  const literal = fullPath(typed)
  const quoted = /^"([^"]*)"?$/.exec(text)
  if (quoted) text = quoted[1].trim()
  text = expand(text, env)
  if (/^file:/i.test(text)) {
    try {
      text = fileURLToPath(text, { windows: true })
    } catch {
      throw new Refused('This address could not be read. Type a full path, such as C:\\Users.')
    }
  }
  text = text.replace(/\//g, '\\')
  if (/^[A-Za-z]:$/.test(text)) text += '\\'
  if (/^\\\\[^\\?.][^\\]*\\?$/.test(text)) {
    throw new Refused('Add the name of a shared folder to the server, such as \\\\server\\share.')
  }
  const worked = fullPath(text)
  const all = [literal, worked].filter((p): p is string => p !== null)
  if (all.length === 0) throw new Refused('Type a full path, such as C:\\Users or \\\\server\\share.')
  return [...new Set(all)]
}

/**
 * The folder argument of a command line, or null. Switches are skipped, and so is what comes before the arguments
 * (`skip` texts without a dash: the program, and in development the app's folder).
 */
export function folderArgument(argv: readonly string[], cwd: string, skip: number): string | null {
  const plain = argv.filter((a, i) => i === 0 || !/^-/.test(a)).slice(skip)
  // "C:\" in quotes arrives as C:" (the backslash belongs to the quote)
  const arg = plain[0]?.replace(/"/g, '').trim()
  if (!arg) return null
  if (/^[A-Za-z]:$/.test(arg)) return fullPath(`${arg}\\`)
  return fullPath(win32.resolve(cwd, arg))
}
