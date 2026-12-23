// Windows path helpers for the address bar and the folder logic: C:\..., UNC \\server\share, \\wsl.localhost\Distro.

export interface Crumb {
  label: string
  path: string
}

interface Parsed {
  /** "C:\" or "\\server\share\". */
  root: string
  rootLabel: string
  parts: string[]
}

function normalize(path: string): string {
  return path.replace(/\//g, '\\')
}

export function parsePath(input: string): Parsed | null {
  const path = normalize(input.trim())
  const unc = /^\\\\([^\\]+)\\([^\\]+)(?:\\(.*))?$/.exec(path)
  if (unc) {
    const label = `\\\\${unc[1]}\\${unc[2]}`
    return { root: `${label}\\`, rootLabel: label, parts: (unc[3] ?? '').split('\\').filter(Boolean) }
  }
  const drive = /^([A-Za-z]):(?:\\(.*))?$/.exec(path)
  if (drive) {
    const letter = (drive[1] ?? '').toUpperCase()
    return { root: `${letter}:\\`, rootLabel: `${letter}:`, parts: (drive[2] ?? '').split('\\').filter(Boolean) }
  }
  return null
}

/** The clickable pieces of a path, from the drive or share down to the folder. */
export function breadcrumbs(path: string): Crumb[] {
  const p = parsePath(path)
  if (!p) return path ? [{ label: path, path }] : []
  const crumbs: Crumb[] = [{ label: p.rootLabel, path: p.root }]
  let at = p.root
  for (const part of p.parts) {
    at = at.endsWith('\\') ? at + part : `${at}\\${part}`
    crumbs.push({ label: part, path: at })
  }
  return crumbs
}

export function isRoot(path: string): boolean {
  const p = parsePath(path)
  return p !== null && p.parts.length === 0
}

/** The folder that holds `path`; null at a drive or share root (or for something that is not a path). */
export function dirName(path: string): string | null {
  const c = breadcrumbs(path)
  if (c.length < 2) return null
  return c[c.length - 2]?.path ?? null
}

export function baseName(path: string): string {
  const c = breadcrumbs(path)
  return c[c.length - 1]?.label ?? path
}

export function joinPath(dir: string, name: string): string {
  return dir.endsWith('\\') ? dir + name : `${dir}\\${name}`
}

function key(path: string): string {
  const p = normalize(path).replace(/\\+$/, '')
  return (p === '' ? '\\' : p).toLowerCase()
}

/** Windows paths compare without regard to case or a trailing backslash. */
export function samePath(a: string | null | undefined, b: string | null | undefined): boolean {
  if (a == null || b == null) return false
  return key(a) === key(b)
}
