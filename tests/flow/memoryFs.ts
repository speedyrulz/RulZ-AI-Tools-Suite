import type * as Fs from 'node:fs'
import { dirname, resolve, sep } from 'node:path'

// node:fs for tests that make thousands of run folders: what `mkdtempSync` makes, and everything in it, is kept in memory.
// On the disk they would slow down every other test file. Every other path goes to the real node:fs. Only the calls that
// the engine and its pretend commands use are here; any other one finds nothing in such a folder, and the test fails.

interface Entry {
  /** Null: a folder. */
  data: Buffer | null
  mtimeMs: number
}

const fail = (code: string, call: string, path: string): never => {
  throw Object.assign(new Error(`${code}: ${call} '${path}'`), { code, syscall: call, path })
}

export function memoryFs(real: typeof Fs): object {
  const all = new Map<string, Entry>()
  const roots: string[] = []
  // (two files are never of the same moment, so the order in which they were written is always certain)
  let clock = Date.now()
  let made = 0
  const now = (): number => (clock = Math.max(clock + 1, Date.now()))

  /** The path when it is kept in memory, else null. */
  const mine = (p: unknown): string | null => {
    if (typeof p !== 'string' || !roots.length) return null
    const path = resolve(p)
    return roots.some((r) => path === r || path.startsWith(r + sep)) ? path : null
  }
  const under = (dir: string): string[] => [...all.keys()].filter((k) => k.startsWith(dir + sep))
  const get = (path: string, call: string): Entry => all.get(path) ?? fail('ENOENT', call, path)
  const put = (path: string, data: Buffer, call: string): void => {
    if (all.get(dirname(path))?.data !== null) fail('ENOENT', call, path)
    if (all.get(path)?.data === null) fail('EISDIR', call, path)
    all.set(path, { data, mtimeMs: now() })
  }
  const bytes = (data: unknown): Buffer => (typeof data === 'string' ? Buffer.from(data, 'utf8') : Buffer.from(data as Uint8Array))
  /** The call for a path in memory, or the real one. */
  const either = <A extends unknown[], R>(name: string, act: (path: string, ...rest: A) => R) =>
    (p: unknown, ...rest: A): R => {
      const path = mine(p)
      return path === null ? (real as unknown as Record<string, (...a: unknown[]) => R>)[name](p, ...rest) : act(path, ...rest)
    }

  const native = either('realpathSync', (path) => (get(path, 'realpath'), path))
  const over = {
    mkdtempSync: (prefix: string): string => {
      const root = resolve(`${prefix}memory-${process.pid}-${++made}`)
      roots.push(root)
      all.set(root, { data: null, mtimeMs: now() })
      return root
    },
    existsSync: either('existsSync', (path) => all.has(path)),
    mkdirSync: either('mkdirSync', (path, o?: { recursive?: boolean }) => {
      if (!o?.recursive) {
        if (all.has(path)) fail('EEXIST', 'mkdir', path)
        if (!all.has(dirname(path))) fail('ENOENT', 'mkdir', path)
      }
      for (let at = path; !all.has(at); at = dirname(at)) all.set(at, { data: null, mtimeMs: now() })
      if (get(path, 'mkdir').data !== null) fail('EEXIST', 'mkdir', path)
    }),
    readFileSync: either('readFileSync', (path, o?: string | { encoding?: string }) => {
      const { data } = get(path, 'open')
      if (data === null) return fail('EISDIR', 'read', path)
      const encoding = typeof o === 'string' ? o : o?.encoding
      return encoding ? data.toString(encoding as BufferEncoding) : Buffer.from(data)
    }),
    writeFileSync: either('writeFileSync', (path, data: unknown, o?: { flag?: string }) => {
      if (o?.flag === 'wx' && all.has(path)) fail('EEXIST', 'open', path)
      put(path, bytes(data), 'open')
    }),
    appendFileSync: either('appendFileSync', (path, data: unknown) => put(path, Buffer.concat([all.get(path)?.data ?? Buffer.alloc(0), bytes(data)]), 'open')),
    renameSync: (from: string, to: string): void => {
      const [a, b] = [mine(from), mine(to)]
      if (a === null && b === null) return real.renameSync(from, to)
      if (a === null || b === null) return fail('EXDEV', 'rename', from)
      const file = get(a, 'rename')
      if (file.data === null) fail('EPERM', 'rename', a)
      if (all.get(dirname(b))?.data !== null) fail('ENOENT', 'rename', b)
      all.delete(a)
      all.set(b, file)
    },
    rmSync: either('rmSync', (path, o?: { force?: boolean; recursive?: boolean }) => {
      if (!all.has(path)) return o?.force ? undefined : fail('ENOENT', 'rm', path)
      if (get(path, 'rm').data === null && !o?.recursive) fail('ERR_FS_EISDIR', 'rm', path)
      for (const p of [path, ...under(path)]) all.delete(p)
      const n = roots.indexOf(path)
      if (n >= 0) roots.splice(n, 1)
    }),
    readdirSync: either('readdirSync', (path, o?: unknown) => {
      if (o !== undefined) throw new Error('memoryFs knows only the plain readdirSync')
      if (get(path, 'scandir').data !== null) fail('ENOTDIR', 'scandir', path)
      return under(path).map((k) => k.slice(path.length + 1)).filter((k) => !k.includes(sep)).sort()
    }),
    statSync: either('statSync', (path) => {
      const { data, mtimeMs } = get(path, 'stat')
      return { size: data?.length ?? 0, mtimeMs, isFile: () => data !== null, isDirectory: () => data === null }
    }),
    realpathSync: Object.assign(native, { native })
  }
  return { ...real, ...over, default: { ...real, ...over } }
}
