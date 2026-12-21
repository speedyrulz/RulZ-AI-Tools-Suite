// The own server's record file (<base folder>\server.json) and the rules that decide whether a running process is
// that server. A leftover of an earlier session (the app was killed in a way that skipped the job object, or the PC
// lost power mid-start) is stopped only when every rule holds; a process is never stopped by its port alone.
import { promises as fs } from 'node:fs'
import { win32 } from 'node:path'
import { samePath } from '../win/paths'
import { splitCommandLine, type WinProcessInfo } from '../win/processInfo'
import { unlinkWithRetry, writeFileAtomic } from '../win/retry'
import { EXTRA_PATHS_FILE, USER_COMFY_PORT } from './launch'

export const RECORD_FILE = 'server.json'

/** What the app writes when its server has started. */
export interface ServerRecord {
  /** The process ComfyUI runs as (the interpreter, not the venv launcher). */
  pid: number
  /** Its creation time as processInfo.ts gives it (same query and form as the later check). */
  creationDate: string
  port: number
  /** The absolute base folder it was given. */
  baseDir: string
}

export function parseServerRecord(text: string): ServerRecord | null {
  try {
    const o = JSON.parse(text.replace(/^\uFEFF/, '')) as Record<string, unknown>
    const pid = o.pid
    const port = o.port
    if (typeof pid !== 'number' || !Number.isInteger(pid) || pid <= 0) return null
    if (typeof port !== 'number' || !Number.isInteger(port) || port < 1 || port > 65535) return null
    if (typeof o.creationDate !== 'string' || !o.creationDate || typeof o.baseDir !== 'string' || !o.baseDir) return null
    return { pid, port, creationDate: o.creationDate, baseDir: o.baseDir }
  } catch {
    return null
  }
}

function hasValue(argv: string[], flag: string, ok: (v: string) => boolean): boolean {
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === flag && i + 1 < argv.length && ok(argv[i + 1])) return true
    if (argv[i].startsWith(`${flag}=`) && ok(argv[i].slice(flag.length + 1))) return true
  }
  return false
}

/** argv has `--base-directory <baseDir>` (or `=`), compared as Windows paths: case, slashes and a trailing separator do not matter. */
export function argvHasBase(argv: string[], baseDir: string): boolean {
  return hasValue(argv, '--base-directory', (v) => v.trim() !== '' && samePath(v, baseDir))
}

/** argv has `--port <port>` (or `=`). */
export function argvHasPort(argv: string[], port: number): boolean {
  return hasValue(argv, '--port', (v) => v === String(port))
}

/** One argument is ComfyUI's main.py (any folder). */
export function argvHasMain(argv: string[]): boolean {
  return argv.some((a) => win32.basename(a).toLowerCase() === 'main.py')
}

/**
 * Why a process is NOT the server a record names, or null when it is: same creation time, a main.py, exactly this
 * base folder and this port on its command line, never port 8188, and the record's base folder is this one.
 */
export function staleMismatch(rec: ServerRecord, baseDir: string, info: WinProcessInfo): string | null {
  if (rec.port === USER_COMFY_PORT) return `the record names port ${USER_COMFY_PORT}, which belongs to your own ComfyUI`
  if (!samePath(rec.baseDir, baseDir)) return 'the record is for another base folder'
  if (info.pid !== rec.pid) return 'another process number'
  if (info.creationDate !== rec.creationDate) return 'the process number belongs to another program now'
  if (!info.commandLine) return 'its command line cannot be read'
  const argv = splitCommandLine(info.commandLine)
  if (!argvHasMain(argv)) return 'it is not running main.py'
  if (!argvHasBase(argv, baseDir)) return 'it does not use this base folder'
  if (!argvHasPort(argv, rec.port)) return 'it does not use the recorded port'
  return null
}

/** Reads and writes the files the own server keeps in its base folder. Replaced by an in-memory fake in tests. */
export interface ServerFiles {
  /** Creates the base folder and writes (or removes) the extra model paths file. */
  prepare(baseDir: string, extraPathsYaml: string | null): Promise<void>
  readRecord(baseDir: string): Promise<ServerRecord | null>
  writeRecord(baseDir: string, rec: ServerRecord): Promise<void>
  /** Removes the record, but only when it still names this pid. */
  removeRecord(baseDir: string, pid: number): Promise<void>
}

export const fsServerFiles: ServerFiles = {
  async prepare(baseDir, yaml) {
    await fs.mkdir(baseDir, { recursive: true })
    const file = win32.join(baseDir, EXTRA_PATHS_FILE)
    if (yaml === null) await unlinkWithRetry(file)
    else await writeFileAtomic(file, yaml)
  },
  async readRecord(baseDir) {
    try {
      return parseServerRecord(await fs.readFile(win32.join(baseDir, RECORD_FILE), 'utf8'))
    } catch {
      return null
    }
  },
  async writeRecord(baseDir, rec) {
    await writeFileAtomic(win32.join(baseDir, RECORD_FILE), `${JSON.stringify(rec, null, 2)}\n`)
  },
  async removeRecord(baseDir, pid) {
    const now = await fsServerFiles.readRecord(baseDir)
    if (now && now.pid === pid) await unlinkWithRetry(win32.join(baseDir, RECORD_FILE))
  }
}
