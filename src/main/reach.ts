import { realpath as fsRealpath, stat as fsStat, statfs as fsStatfs } from 'node:fs/promises'
import { win32 } from 'node:path'

/**
 * Asking the disk about a path on a network share whose server is off blocks for about 21 seconds (measured on Windows:
 * stat fails with UNKNOWN after 21,069 ms; existsSync waits as long, and freezes the whole launcher). An async call does
 * not freeze anything, but each hung one holds one of Node's four file threads. Reach is the one place the launcher asks
 * about a path it does not own (an installed app's folder, a path from the registry or the user): it gives up after a
 * limit, asks each drive or share one thing at a time (so one that goes off can hold one thread, never all four), and
 * while a call is overdue it asks that drive nothing more. A drive that works answers in well under a millisecond.
 */

/** What a look found: the path is `there`, is `gone` (the drive answered that it is not there), or the drive was `silent`. */
export type Look = 'there' | 'gone' | 'silent'

/** How long a question may take before the answer is `silent`. */
export const REACH_LIMIT_MS = 3000
/** The same for an action of the user, which is worth waiting for: a hard disk that sleeps needs up to about 10 s to spin up. */
export const REACH_USER_LIMIT_MS = 10_000
/** A drive or share that did not answer is not asked by the regular looks more often than this. */
export const REACH_BACKOFF_MS = 60_000

/** The file calls Reach makes; tests give fakes. */
export interface ReachFs {
  stat(path: string): Promise<unknown>
  realpath(path: string): Promise<string>
  statfs(path: string): Promise<{ bavail: number; bsize: number }>
}

export interface ReachOptions {
  stat?: ReachFs['stat']
  realpath?: ReachFs['realpath']
  statfs?: ReachFs['statfs']
  /** The clock for the freshness and the back-off, in ms. */
  now?: () => number
  limitMs?: number
  userLimitMs?: number
  backoffMs?: number
}

/**
 * The drive or share a path is on, in lower case: `c:` or `\\server\share` (also written `\\?\C:\...` or
 * `\\?\UNC\server\share\...`). A path without either (a relative one) has the root `` and is treated as one local place.
 */
export function rootOf(path: string): string {
  let p = path.replace(/\//g, '\\')
  const unc = /^\\\\\?\\UNC\\/i.exec(p)
  if (unc) p = `\\\\${p.slice(unc[0].length)}`
  else if (/^\\\\[?.]\\/.test(p)) p = p.slice(4)
  const share = /^\\\\([^\\]+)\\([^\\]+)/.exec(p)
  if (share) return `\\\\${share[1]}\\${share[2]}`.toLowerCase()
  const drive = /^([a-z]):/i.exec(p)
  return drive ? `${drive[1].toLowerCase()}:` : ''
}

/** How many folders free() goes up to find one that exists. */
const FREE_STEPS = 64
/** The drive answered that it can't tell its free space: not a drive that is off, so the looks go on asking it. */
const NO_FREE_SPACE = new Set(['ENOSYS', 'ENOTSUP', 'EOPNOTSUPP', 'EINVAL'])

/** What an error code says about the path: not there, there (but not for us to read), or nothing (the drive did not answer properly). */
function sort(code: unknown): Look {
  if (code === 'ENOENT' || code === 'ENOTDIR') return 'gone'
  // Access denied or in use: the file is there, which is what the callers want to know (existsSync said false, so a
  // locked program file looked missing). Any other code (UNKNOWN, ETIMEDOUT, EIO...) is a drive that does not answer.
  if (code === 'EACCES' || code === 'EPERM' || code === 'EBUSY') return 'there'
  return 'silent'
}

type Answer<T> = { ok: true; value: T } | { ok: false; code: unknown } | null

interface Root {
  /** Calls past their limit that have not ended yet. */
  overdue: number
  /** The user's questions that wait for an overdue call to end. */
  waiting: Set<() => void>
  /** Regular looks do not ask before this time. */
  holdUntil: number
  /** The last call got no usable answer: regular looks do not wait for this root, they only start a call to find out. */
  suspect: boolean
  /** The one call in progress, until it has an outcome (an answer, or its limit). */
  probe: Promise<void> | null
}

export class Reach {
  private readonly stat: ReachFs['stat']
  private readonly realpath: ReachFs['realpath']
  private readonly statfs: ReachFs['statfs']
  private readonly now: () => number
  private readonly limit: number
  private readonly userLimit: number
  private readonly backoff: number
  private roots = new Map<string, Root>()

  constructor(o: ReachOptions = {}) {
    this.stat = o.stat ?? ((p) => fsStat(p))
    this.realpath = o.realpath ?? ((p) => fsRealpath(p))
    this.statfs = o.statfs ?? ((p) => fsStatfs(p))
    // A clock that never goes back: a corrected system time must not stretch a hold.
    this.now = o.now ?? (() => performance.now())
    this.limit = o.limitMs ?? REACH_LIMIT_MS
    this.userLimit = o.userLimitMs ?? o.limitMs ?? REACH_USER_LIMIT_MS
    this.backoff = o.backoffMs ?? REACH_BACKOFF_MS
  }

  /**
   * Whether the path is there. `user`: an action of the user (a start, a repair) may ask a drive that the regular looks leave
   * alone for now, and waits longer. While a call is overdue it waits for that one to end, and never adds another.
   */
  async look(path: string, user = false): Promise<Look> {
    const a = await this.ask(path, () => this.stat(path), user)
    if (!a) return 'silent'
    return a.ok ? 'there' : sort(a.code)
  }

  /** The real path of a file or folder (links followed); null when it can't be resolved or the drive did not answer. */
  async real(path: string, user = false): Promise<string | null> {
    const a = await this.ask(path, () => this.realpath(path), user)
    return a?.ok ? a.value : null
  }

  /**
   * The bytes free for this user where the path is, or would be: the nearest folder that exists is asked. Null when the
   * drive is not there or did not answer, and for a network share or a relative path, which are not asked at all.
   */
  async free(path: string, user = false): Promise<number | null> {
    if (!win32.isAbsolute(path) || rootOf(path).startsWith('\\\\')) return null
    const a = await this.ask(path, () => this.freeAt(path), user)
    return a?.ok ? a.value : null
  }

  private async freeAt(path: string): Promise<number | null> {
    let at = path
    for (let step = 0; ; step++) {
      try {
        const s = await this.statfs(at)
        return s.bavail * s.bsize
      } catch (e) {
        const code = (e as NodeJS.ErrnoException | null)?.code
        if (typeof code === 'string' && NO_FREE_SPACE.has(code)) return null
        const parent = win32.dirname(at)
        if ((code !== 'ENOENT' && code !== 'ENOTDIR') || parent === at || step >= FREE_STEPS) throw e
        at = parent
      }
    }
  }

  private rootFor(path: string): Root {
    const key = rootOf(path)
    let r = this.roots.get(key)
    if (!r) {
      r = { overdue: 0, waiting: new Set(), holdUntil: 0, suspect: false, probe: null }
      this.roots.set(key, r)
    }
    return r
  }

  private async ask<T>(path: string, call: () => Promise<T>, user: boolean): Promise<Answer<T>> {
    const root = this.rootFor(path)
    const limit = user ? this.userLimit : this.limit
    const deadline = this.now() + limit
    for (;;) {
      // A call that has not come back holds a file thread: no other question goes to that drive until it does.
      if (root.overdue > 0) {
        if (!user || !(await this.overdueEnds(root, deadline - this.now()))) return null
        continue
      }
      if (!user && this.now() < root.holdUntil) return null
      const probe = root.probe
      if (probe) {
        // A drive that failed before is not waited for by the regular looks (the running programs must not wait for it).
        if (root.suspect && !user) return null
        // Each call ends or reaches its limit, so the queue always moves. (The call may be a user's, with a longer limit.)
        if (!(await this.endsWithin(probe, limit))) return null
        continue
      }
      const outcome = this.send(root, call, limit)
      this.probeOf(root, outcome)
      // After a hold one call finds out whether the drive is back, but a regular look does not wait for it.
      return root.suspect && !user ? null : outcome
    }
  }

  /** Whether the promise (which never rejects) ends within the time. */
  private endsWithin(p: Promise<unknown>, ms: number): Promise<boolean> {
    if (ms <= 0) return Promise.resolve(false)
    return new Promise((resolve) => {
      const timer = setTimeout(() => resolve(false), ms)
      timer.unref?.()
      void p.then(() => {
        clearTimeout(timer)
        resolve(true)
      })
    })
  }

  /** Whether an overdue call of this drive ends within the time. */
  private async overdueEnds(root: Root, ms: number): Promise<boolean> {
    let wake = (): void => undefined
    const ended = new Promise<void>((resolve) => (wake = resolve))
    root.waiting.add(wake)
    try {
      return await this.endsWithin(ended, ms)
    } finally {
      root.waiting.delete(wake)
    }
  }

  private probeOf(root: Root, outcome: Promise<unknown>): void {
    const p: Promise<void> = outcome.then(
      () => undefined,
      () => undefined
    ).finally(() => {
      if (root.probe === p) root.probe = null
    })
    root.probe = p
  }

  /** Makes the call. Its answer comes within the limit; a call that is slower leaves the root overdue until it ends. */
  private send<T>(root: Root, call: () => Promise<T>, limit: number): Promise<Answer<T>> {
    return new Promise((resolve) => {
      let late = false
      let over = false
      const timer = setTimeout(() => {
        if (over) return
        late = true
        root.overdue++
        resolve(null)
      }, limit)
      timer.unref?.()
      let p: Promise<T>
      try {
        p = Promise.resolve(call())
      } catch (e) {
        p = Promise.reject(e)
      }
      p.then(
        (value): Answer<T> => ({ ok: true, value }),
        (e: unknown): Answer<T> => ({ ok: false, code: (e as NodeJS.ErrnoException | null)?.code })
      ).then((a) => {
        over = true
        clearTimeout(timer)
        const t = this.now()
        if (late) root.overdue--
        // Late but with a real answer is a slow drive (a hard disk that had to spin up), not one that is off: it is asked
        // again at the next look. Only a failure keeps the regular looks away.
        const failed = a !== null && !a.ok && sort(a.code) === 'silent'
        root.suspect = failed
        root.holdUntil = failed ? t + this.backoff : 0
        resolve(a)
        for (const wake of root.waiting) wake()
      })
    })
  }
}
