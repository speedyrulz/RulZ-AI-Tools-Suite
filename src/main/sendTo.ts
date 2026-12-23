// The launcher's side of "Send to" (docs/send-to-contract.md): reads the requests the apps left, checks them, asks the
// user, leaves a hand-over file for the receiving app, starts it if needed and waits until the file is taken.
//
// The rules this file keeps:
// - Everything outside (the folder, the clock, timers, the question, the apps, the shortcut) is given to the constructor;
//   nothing defaults to a real path. A null folder means this run reads and writes nothing.
// - A request is deleted as soon as it is read, before anything is asked. Files without one of our names, links and
//   folders are never touched.
// - One question at a time; what was agreed to is handed over beside the next question.
// - The receiver takes a hand-over by renaming it. So a file that is gone was taken, also when the launcher finds that
//   out while it tries to delete it.
// - Every wait has a limit, except the question: a windowless launcher must not be left running with nothing to see.
// - After close() (the launcher quits) the question counts as No, every wait ends, no timer is left, and a hand-over
//   whose app was not started yet is deleted (flush() waits for that).
// - No path from a request is ever logged.
import { randomBytes } from 'node:crypto'
import { lstat, mkdir, readdir, readFile, rename, stat, unlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import type { OpenAppRequest } from '@shared/launchRequest'
import {
  parseSend,
  REQUEST_MAX_AGE_MS,
  sameSend,
  SEND_LEFTOVER,
  SEND_LOOK_MAX,
  SEND_MAX_BYTES,
  SEND_NAME,
  SEND_RECEIVERS,
  SEND_STALE_MS,
  sendFileName,
  sendProblem,
  sendQuestion,
  WAITING_MAX,
  type SendQuestion,
  type SendRequest
} from '@shared/sendTo'
import type { SendKind } from '@shared/types'
import type { Timers } from './vastApi'

/** How long a running copy gets to take the file before the app is started (a second start opens a second window). */
export const RUNNING_WAIT_MS = 8000
/** An app this launcher started less than this ago, and that still runs, is still coming up: it is not started again. */
export const COMING_UP_MS = 60_000
/** How long the file waits to be taken once the app was started. */
export const TAKE_WAIT_MS = 3 * 60_000
/** How often it is looked whether the file was taken. */
export const TAKE_POLL_MS = 250
/** Limit for reading the requests, for looking at the receiver, and for its start. */
export const STEP_LIMIT_MS = 10_000
/** How long a drive gets to answer for its first path, and all paths together. */
export const DRIVE_LIMIT_MS = 10_000
export const PATHS_LIMIT_MS = 30_000
/** Paths asked for at once. Node has four threads for all file work: a dead network drive must not hold them all. */
export const PATHS_AT_ONCE = 2

/** What a path is (for a link: what it leads to). */
export type PathSort = 'file' | 'folder' | 'other' | 'missing'

/** What launcher.lnk starts, and how a shortcut is read and written. */
export interface SendShortcut {
  target: string
  args: string
  /** Null when there is none (or it cannot be read). */
  read(path: string): { target: string; args: string } | null
  write(path: string, to: { target: string; args: string }): void
}

export interface SendToDeps {
  /** The shared folder (created here); null: this run reads and writes nothing. */
  folder: string | null
  shortcut: SendShortcut
  /** Epoch ms. */
  now(): number
  timers: Timers
  /** Shows the question; true: open. It must close (and settle) when the signal is aborted. */
  ask(question: SendQuestion, signal: AbortSignal): Promise<boolean>
  /** Why the app cannot take this now, or null. */
  receiveProblem(id: string, kind: SendKind): Promise<string | null>
  /** The app runs, whoever started it; null when that cannot be told. */
  isRunning(id: string): Promise<boolean | null>
  /** The launcher's own last start of the app (AppManager.ownStart). */
  ownStart(id: string): { ago: number | null; alive: boolean; repeatLeft: number }
  /** Starts the app as Launch does (`background`: minimized, behind the user's work); rejects with the message to show. */
  start(id: string, background: boolean): Promise<void>
  log?(message: string): void
  /** What a path is (tests give their own); default: lstat. Rejects when that cannot be told. */
  sortOf?(path: string): Promise<PathSort>
  /** Deletes a file (tests make it fail); default: unlink. */
  remove?(path: string): Promise<void>
}

type Refuse = (problem: OpenAppRequest) => void

interface Item {
  request: SendRequest
  refuse: Refuse
}

/** A hand-over on its way. `started`: the app's start was made, so a quit leaves the file for it. */
interface HandOver {
  file: string
  started: boolean
  /** Writing the file took too long and was given up: a file that still comes is deleted. */
  late: boolean
}

const codeOf = (e: unknown): string => (e as NodeJS.ErrnoException)?.code ?? 'error'
/** A file that a virus scanner or a reader holds for a moment. */
const isLocked = (e: unknown): boolean => ['EPERM', 'EBUSY', 'EACCES'].includes(codeOf(e))

async function lstatSort(path: string): Promise<PathSort> {
  try {
    const own = await lstat(path)
    // A dataset folder is often a link or junction to another drive: what it leads to counts.
    const st = own.isSymbolicLink() ? await stat(path) : own
    return st.isFile() ? 'file' : st.isDirectory() ? 'folder' : 'other'
  } catch (e) {
    if (codeOf(e) === 'ENOENT' || codeOf(e) === 'ENOTDIR') return 'missing'
    throw e
  }
}

export class SendTo {
  private queue: Item[] = []
  /** The request whose question is open or being prepared. */
  private asking: Item | null = null
  private pumping = false
  /** Agreed to and not taken yet. */
  private delivering = new Set<Item>()
  /** Everything under way that a windowless launcher has to wait for. */
  private work = new Set<Promise<void>>()
  private looks: Promise<unknown> = Promise.resolve()
  /** Looks for requests that are waiting or under way. */
  private looking = 0
  /** Requests that were read but could not be deleted: not read again. */
  private undeletable = new Set<string>()
  /** Drives that have not answered yet. */
  private silentDrives = new Set<string>()
  private closed = false
  private readonly closing = new AbortController()
  private readonly sleeping = new Map<unknown, () => void>()

  constructor(private readonly deps: SendToDeps) {}

  /** True while requests are being read, checked, asked about or handed over. */
  get active(): boolean {
    return this.looking > 0 || this.work.size > 0
  }

  /**
   * Makes the folders and the shortcut the apps start, and deletes old leftovers. At every start of the launcher, also
   * one without a window. Never rejects.
   */
  async prepare(): Promise<void> {
    const folder = this.deps.folder
    if (!folder || this.closed) return
    const folders = [join(folder, 'requests'), ...[...SEND_RECEIVERS.keys()].map((id) => join(folder, 'inbox', id))]
    for (const dir of folders) {
      try {
        await mkdir(dir, { recursive: true })
      } catch (e) {
        this.warn(`A Send to folder could not be made: ${codeOf(e)}`)
      }
    }
    // After the folders: an app shows its button as soon as the shortcut is there.
    try {
      const { target, args } = this.deps.shortcut
      const path = join(folder, 'launcher.lnk')
      const have = this.deps.shortcut.read(path)
      if (!have || have.target.toLowerCase() !== target.toLowerCase() || have.args !== args) this.deps.shortcut.write(path, { target, args })
    } catch (e) {
      this.warn(`The Send to shortcut was not made: ${codeOf(e)}`)
    }
    for (const dir of folders) await this.sweep(dir)
  }

  /**
   * Reads the waiting requests and sees them through. Resolves once nothing is under way any more (also what another call
   * brought). `refuse` gets each problem to show on the receiver's page. Rejects only when the requests could not be read.
   */
  async run(refuse: Refuse): Promise<void> {
    if (!this.deps.folder || this.closed) return
    // One look after another, never joined: a request written while a look is under way would be missed.
    const look = this.looks.then(() => this.look(refuse))
    this.looks = look.catch(() => undefined)
    this.looking++
    let done: unknown
    try {
      done = await this.within(look, STEP_LIMIT_MS)
    } finally {
      this.looking--
    }
    if (!done && !this.closed) throw new Error('The Send to folder did not answer.')
    await this.idle()
  }

  /** The launcher quits: the question counts as No and every wait ends. Nothing is read, asked or started any more. */
  close(): void {
    if (this.closed) return
    this.closed = true
    this.queue = []
    this.closing.abort()
    for (const [handle, wake] of [...this.sleeping]) {
      this.deps.timers.clear(handle)
      wake()
    }
    this.sleeping.clear()
  }

  /** After close(): resolves when the hand-overs that nobody will take are deleted. */
  flush(): Promise<void> {
    return this.idle()
  }

  private async idle(): Promise<void> {
    while (this.work.size) await Promise.all([...this.work])
  }

  /** `task` must not reject. */
  private track(task: Promise<void>): void {
    this.work.add(task)
    void task.finally(() => this.work.delete(task))
  }

  // ---------- the requests ----------

  private async look(refuse: Refuse): Promise<void> {
    if (this.closed) return
    const dir = join(this.deps.folder!, 'requests')
    let names: string[]
    try {
      names = await this.patiently(() => readdir(dir))
    } catch (e) {
      if (codeOf(e) === 'ENOENT') return
      throw e
    }
    // The newest ones when there are too many, asked in the order they were made.
    for (const name of names.filter((n) => SEND_NAME.test(n)).sort().slice(-SEND_LOOK_MAX)) {
      if (this.closed) return
      const request = await this.take(join(dir, name), name)
      if (request && !this.closed) this.add({ request, refuse })
    }
  }

  /** Reads one request and deletes its file. Null when it is none, is too old, or cannot be read now. */
  private async take(path: string, name: string): Promise<SendRequest | null> {
    let request: SendRequest | null = null
    try {
      const st = await this.patiently(() => lstat(path))
      if (!st.isFile()) return null
      if (st.size <= SEND_MAX_BYTES && !this.undeletable.has(name)) {
        const body = await this.patiently(() => readFile(path))
        if (body.length <= SEND_MAX_BYTES) request = parseBody(body)
      }
    } catch (e) {
      // Gone, or held by another program for longer than we wait: the next look tries again.
      if (codeOf(e) !== 'ENOENT') this.warn(`A Send to request could not be read: ${codeOf(e)}`)
      return null
    }
    // (the launcher quits: the request stays, and is read by the next one or expires)
    if (this.closed) return null
    if ((await this.remove(path)) === 'stuck') this.undeletable.add(name)
    if (request && this.deps.now() - request.at > REQUEST_MAX_AGE_MS) return null
    return request
  }

  private add(item: Item): void {
    const open = [...this.queue, ...(this.asking ? [this.asking] : []), ...this.delivering]
    if (open.some((o) => sameSend(o.request, item.request))) return
    if (this.queue.length >= WAITING_MAX) {
      this.warn('A Send to request was dropped: too many are waiting.')
      return
    }
    this.queue.push(item)
    if (this.pumping) return
    this.pumping = true
    this.track(this.pump())
  }

  /** One request after another: check, ask. Never rejects. */
  private async pump(): Promise<void> {
    while (this.queue.length && !this.closed) {
      const item = this.queue.shift()!
      this.asking = item
      let open = false
      try {
        open = await this.agreed(item)
      } catch (e) {
        this.warn(`A Send to request failed: ${codeOf(e)}`)
        this.refuse(item, sendProblem.notChecked(item.request))
      }
      this.asking = null
      if (!open || this.closed) continue
      this.delivering.add(item)
      this.track(this.deliver(item).finally(() => this.delivering.delete(item)))
    }
    this.pumping = false
  }

  /** Checks the receiver and the paths, then asks. */
  private async agreed(item: Item): Promise<boolean> {
    const r = item.request
    const problem = (await this.receiver(r)) ?? (await this.pathProblem(r))
    if (this.closed) return false
    if (problem) {
      this.refuse(item, problem)
      return false
    }
    try {
      return await this.orClosed(this.deps.ask(sendQuestion(r), this.closing.signal), false)
    } catch (e) {
      this.warn(`The Send to question was not shown: ${codeOf(e)}`)
      this.refuse(item, sendProblem.notAsked(r))
      return false
    }
  }

  private async receiver(r: SendRequest): Promise<string | null> {
    const answer = await this.within(this.deps.receiveProblem(r.to, r.kind), STEP_LIMIT_MS)
    return answer ? answer.value : sendProblem.notChecked(r)
  }

  // ---------- the paths ----------

  /** Why the paths cannot be opened (the first one that is not there or of the wrong sort), or null. */
  private async pathProblem(r: SendRequest): Promise<string | null> {
    const wanted: PathSort = r.kind === 'folder' ? 'folder' : 'file'
    let problem: string | null = null
    const check = async (path: string): Promise<void> => {
      const sort = await (this.deps.sortOf ?? lstatSort)(path)
      if (sort !== wanted) problem ??= sendProblem.missing(r, path)
    }
    // One path of each drive first: a drive that does not answer then holds one thread, not all.
    const first = new Map<string, string>()
    for (const p of r.paths) if (!first.has(p[0].toUpperCase())) first.set(p[0].toUpperCase(), p)
    for (const [drive, path] of first) {
      if (this.silentDrives.has(drive)) return sendProblem.noAnswer(r, path)
      this.silentDrives.add(drive)
      const answer = check(path).finally(() => this.silentDrives.delete(drive))
      try {
        if (!(await this.within(answer, DRIVE_LIMIT_MS))) return sendProblem.noAnswer(r, path)
      } catch {
        return sendProblem.missing(r, path)
      }
      if (problem) return problem
    }
    let next = 0
    let over = false
    const worker = async (): Promise<void> => {
      while (!over && !problem && !this.closed && next < r.paths.length) {
        const path = r.paths[next++]
        try {
          await check(path)
        } catch {
          problem ??= sendProblem.missing(r, path)
        }
      }
    }
    const all = await this.within(Promise.all(Array.from({ length: PATHS_AT_ONCE }, worker)), PATHS_LIMIT_MS)
    over = true
    return problem ?? (all ? null : sendProblem.noAnswer(r, r.paths[Math.max(0, next - 1)]))
  }

  // ---------- handing over ----------

  /** Never rejects. */
  private async deliver(item: Item): Promise<void> {
    const r = item.request
    const h: HandOver = { file: '', started: false, late: false }
    let problem: string | null
    let writing: Promise<void> | null = null
    try {
      // The question may have been open for long: an update or an uninstall can have begun since.
      problem = await this.receiver(r)
      if (this.closed) return
      if (!problem) {
        // (a folder that does not answer must not keep a launcher without a window running for ever)
        writing = this.write(r, h)
        const written = await this.within(writing, STEP_LIMIT_MS)
        if (written) problem = await this.seeItTaken(r, h)
        else {
          h.late = true
          problem = sendProblem.notWritten(r)
        }
      }
    } catch (e) {
      this.warn(`A Send to hand-over failed: ${codeOf(e)}`)
      problem = sendProblem.notWritten(r)
    }
    if (this.closed) {
      // The app was started for it: it may still take the file, which expires otherwise. (The quit waits for this, but
      // has a limit of its own.)
      await writing?.catch(() => undefined)
      if (h.file && !h.started) await this.remove(h.file)
      return
    }
    if (!problem) return
    // Taken at the very last moment: it arrived after all.
    if (h.file && (await this.within(this.remove(h.file), STEP_LIMIT_MS))?.value === 'gone') return
    this.refuse(item, problem)
  }

  /** Writes the hand-over under its final name. Its time is now: a question can stay open longer than a hand-over lives. */
  private async write(r: SendRequest, h: HandOver): Promise<void> {
    const at = this.deps.now()
    const dir = join(this.deps.folder!, 'inbox', r.to)
    const file = join(dir, sendFileName(at, r.from, randomBytes(4).toString('hex')))
    const tmp = `${file}.tmp`
    await mkdir(dir, { recursive: true })
    try {
      await writeFile(tmp, JSON.stringify({ version: 1, ...r, at }), 'utf8')
      await this.patiently(() => rename(tmp, file))
    } catch (e) {
      await this.remove(tmp)
      throw e
    }
    // Finished after the time limit, or while the launcher quits: nobody is told about it any more.
    if (h.late) await this.remove(file)
    else h.file = file
  }

  /** Makes sure the app runs and waits for it to take the file. Null: taken (or the launcher quits); else the problem. */
  private async seeItTaken(r: SendRequest, h: HandOver): Promise<string | null> {
    const id = r.to
    const handOver = SEND_RECEIVERS.get(id) === 'hand-over'
    if (handOver) {
      // Whether it runs is looked up while a running copy may take the file already: the look takes a second or more.
      let running: boolean | null = null
      void this.within(this.deps.isRunning(id), RUNNING_WAIT_MS).then(
        (a) => void (running = a ? a.value : null),
        () => undefined
      )
      if (await this.taken(h, RUNNING_WAIT_MS, () => running === false)) return null
    }
    // Started by this launcher a moment ago, by an earlier request or the Launch button: a start now would be dropped as
    // a repeat, or open a second window beside the one that is still coming up.
    const soon = (): boolean => {
      const own = this.deps.ownStart(id)
      return own.repeatLeft > 0 || (handOver && own.alive && own.ago !== null && own.ago < COMING_UP_MS)
    }
    if (soon() && (await this.taken(h, COMING_UP_MS, () => !soon()))) return null
    if (this.closed) return null
    // From the last look at `soon` to the start nothing waits, so two requests for one app start it once.
    h.started = true
    try {
      await this.within(this.deps.start(id, r.background === true), STEP_LIMIT_MS)
    } catch (e) {
      h.started = false
      return e instanceof Error ? e.message : String(e)
    }
    if ((await this.taken(h, TAKE_WAIT_MS)) || this.closed) return null
    return sendProblem.notTaken(r)
  }

  /**
   * Waits until the file is gone (true), or `ms` have passed, `enough` says so or the launcher quits (false). Counted in
   * steps, not by the clock: a PC that slept or a corrected time must not end the wait.
   */
  private async taken(h: HandOver, ms: number, enough: () => boolean = () => false): Promise<boolean> {
    for (let waited = 0; ; waited += TAKE_POLL_MS) {
      // (one look that hangs ends the wait: the folder does not answer)
      const look = await this.within(this.isGone(h.file), STEP_LIMIT_MS)
      if (look?.value) return true
      if (!look) return false
      if (this.closed || waited >= ms || enough()) return false
      await this.sleep(TAKE_POLL_MS)
    }
  }

  private async isGone(file: string): Promise<boolean> {
    return lstat(file).then(
      () => false,
      (e) => codeOf(e) === 'ENOENT'
    )
  }

  private refuse(item: Item, message: string): void {
    if (this.closed) return
    try {
      item.refuse({ appId: item.request.to, message })
    } catch {
      // A window that is going away.
    }
  }

  // ---------- files ----------

  /** Deletes the old leftovers in one of our folders; nothing else is touched. */
  private async sweep(dir: string): Promise<void> {
    const names = await readdir(dir).catch(() => [])
    for (const name of names.filter((n) => SEND_NAME.test(n) || SEND_LEFTOVER.test(n)).sort().slice(0, SEND_LOOK_MAX)) {
      if (this.closed) return
      const path = join(dir, name)
      try {
        const st = await lstat(path)
        if (st.isFile() && this.deps.now() - st.mtimeMs > SEND_STALE_MS) await unlink(path)
      } catch {
        // Gone or locked: the next start tries again.
      }
    }
  }

  /** Deletes a file. `gone`: it was not there (a hand-over: the receiver took it). `stuck`: it could not be deleted. */
  private async remove(path: string): Promise<'removed' | 'gone' | 'stuck'> {
    try {
      await this.patiently(() => (this.deps.remove ?? unlink)(path))
      return 'removed'
    } catch (e) {
      if (codeOf(e) === 'ENOENT') return 'gone'
      this.warn(`A Send to file could not be deleted: ${codeOf(e)}`)
      return 'stuck'
    }
  }

  /** Tries again for a moment while another program holds the file. */
  private async patiently<T>(act: () => Promise<T>): Promise<T> {
    for (let attempt = 1; ; attempt++) {
      try {
        return await act()
      } catch (e) {
        if (attempt >= 6 || !isLocked(e)) throw e
        await this.sleep(50 * attempt)
      }
    }
  }

  // ---------- waiting ----------

  /** Resolves after `ms`, or at once when the launcher quits. */
  private sleep(ms: number): Promise<void> {
    if (this.closed) return Promise.resolve()
    return new Promise((resolve) => {
      const handle = this.deps.timers.set(() => {
        this.sleeping.delete(handle)
        resolve()
      }, ms)
      this.sleeping.set(handle, resolve)
    })
  }

  /** The value of `task`, or null when it took longer than `ms` or the launcher quits. Rejects as `task` does. */
  private within<T>(task: Promise<T>, ms: number): Promise<{ value: T } | null> {
    if (this.closed) {
      task.catch(() => undefined)
      return Promise.resolve(null)
    }
    return new Promise((resolve, reject) => {
      const late = (): void => {
        this.sleeping.delete(handle)
        resolve(null)
      }
      const handle = this.deps.timers.set(late, ms)
      this.sleeping.set(handle, late)
      const stop = (): void => {
        if (this.sleeping.delete(handle)) this.deps.timers.clear(handle)
      }
      task.then(
        (value) => {
          stop()
          resolve({ value })
        },
        (e: unknown) => {
          stop()
          reject(e)
        }
      )
    })
  }

  /** The value of `task`, or `otherwise` as soon as the launcher quits. */
  private orClosed<T>(task: Promise<T>, otherwise: T): Promise<T> {
    const signal = this.closing.signal
    if (signal.aborted) {
      task.catch(() => undefined)
      return Promise.resolve(otherwise)
    }
    return new Promise((resolve, reject) => {
      const end = (): void => resolve(otherwise)
      signal.addEventListener('abort', end, { once: true })
      task.then(resolve, reject).finally(() => signal.removeEventListener('abort', end))
    })
  }

  private warn(message: string): void {
    try {
      this.deps.log?.(message)
    } catch {
      // Logging must not matter.
    }
  }
}

/** UTF-8 JSON without a BOM, as the contract asks; null for anything else. */
function parseBody(body: Uint8Array): SendRequest | null {
  try {
    return parseSend(JSON.parse(new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(body)))
  } catch {
    return null
  }
}

/**
 * The shared folder of this run. The installed launcher on its normal profile ('real') uses the contract's: the one
 * RULZ_SEND_DIR names when that is set (blank: none), else `<appData>\RulZ AI Tools Suite\send`. Any other run uses a
 * folder of its own in its data folder, never the real one (a dev run's data folder can be the real profile, hence the
 * other name), so it cannot replace the real shortcut. A run that must write nothing ('off') has none.
 */
export function sendFolder(o: {
  mode: 'real' | 'preview' | 'off'
  env: Readonly<Record<string, string | undefined>>
  appData: string
  userData: string
}): string | null {
  if (o.mode === 'off') return null
  if (o.mode === 'preview') return join(o.userData, 'send-demo')
  const own = o.env.RULZ_SEND_DIR
  if (own !== undefined) return own.trim() ? own : null
  return join(o.appData, 'RulZ AI Tools Suite', 'send')
}
