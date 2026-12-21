// Windows path helpers. Every path here is a Windows path (path.win32), also when the tests run elsewhere.
import { homedir } from 'node:os'
import { win32 } from 'node:path'

/** `~`, `~\x` or `~/x` -> the home folder (os.homedir()) joined with the rest. Other paths are returned unchanged. */
export function expandHome(p: string, home: string = homedir()): string {
  if (p === '~') return home
  if (p.startsWith('~\\') || p.startsWith('~/')) return win32.join(home, p.slice(2))
  return p
}

/** True for a full Windows path: a drive (`C:\...`) or a share (`\\server\share\...`). Not `\x`, `C:x` or `~`. */
export function isFullWindowsPath(p: string): boolean {
  const t = p.trim()
  if (/^[A-Za-z]:[\\/]/.test(t)) return true
  return /^[\\/]{2}[^\\/?.][^\\/]*[\\/][^\\/]+/.test(t)
}

/** True for a path into WSL (`\\wsl.localhost\...`, `\\wsl$\...`), which this app no longer uses. */
export function isWslPath(p: string): boolean {
  return /^[\\/]{2}(wsl\.localhost|wsl\$)([\\/]|$)/i.test(p.trim())
}

const RESERVED = /^(con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³]|conin\$|conout\$)(\..*)?$/i
// Characters Windows does not allow in a file or folder name (control characters included).
// eslint-disable-next-line no-control-regex
const BAD_CHARS = /[<>:"|?*\u0000-\u001f]/

/** Why `part` cannot be one file or folder name on Windows, or null when it can. */
export function namePartProblem(part: string): string | null {
  if (part === '' || part === '.' || part === '..') return 'it is empty, "." or ".."'
  if (BAD_CHARS.test(part)) return 'it contains a character Windows does not allow in names (< > : " | ? * or a control character)'
  if (/[. ]$/.test(part)) return 'it ends with a dot or a space'
  if (RESERVED.test(part)) return `"${part}" is a name Windows reserves for a device`
  return null
}

/**
 * Splits a relative name (`a.safetensors`, `sub/a.safetensors`, `sub\a.safetensors`) into its parts. Throws for an
 * empty name, an absolute name (`C:...`, `\x`, `/x`), `.` or `..` parts, and parts Windows cannot use as names.
 */
export function relativeNameParts(name: string, what = 'name'): string[] {
  if (!name.trim()) throw new Error(`No ${what} was given.`)
  if (/^[\\/]/.test(name) || /^[A-Za-z]:/.test(name)) throw new Error(`"${name}" is not a ${what} inside the folder.`)
  const parts = name.split(/[\\/]+/)
  for (const p of parts) {
    if (p === '..' || p === '.' || p === '') throw new Error(`"${name}" is not a ${what} inside the folder.`)
    const problem = namePartProblem(p)
    if (problem) throw new Error(`"${name}" is not a valid ${what}: ${problem}.`)
  }
  return parts
}

/** `root` joined with a checked relative name (see relativeNameParts). */
export function joinInside(root: string, name: string, what?: string): string {
  return win32.join(root, ...relativeNameParts(name, what))
}

/** A path made comparable: resolved, backslashes, lower case, no trailing separator (except a drive root). */
export function comparablePath(p: string): string {
  let r = win32.resolve(p.trim()).replace(/\//g, '\\')
  if (r.length > 3 && r.endsWith('\\')) r = r.replace(/\\+$/, '')
  return r.toLowerCase()
}

/** Whether two Windows paths name the same place (case, slashes and a trailing separator do not matter). */
export function samePath(a: string, b: string): boolean {
  return comparablePath(a) === comparablePath(b)
}

/** True when `child` is `parent` itself or inside it. */
export function isInsideOrSame(child: string, parent: string): boolean {
  const c = comparablePath(child)
  const p = comparablePath(parent)
  if (c === p) return true
  return c.startsWith(p.endsWith('\\') ? p : `${p}\\`)
}
