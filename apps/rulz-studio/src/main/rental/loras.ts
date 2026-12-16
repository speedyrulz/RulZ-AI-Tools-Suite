// The user's own LoRAs on the rental: looked up on this PC, sent one after the other when a job needs them, and sent
// again when the file here changed. ask() is called at every look of the queue, so it answers at once from what is known
// and starts whatever has to be found out or sent.
import { promises as fs } from 'node:fs'
import type { RentalFiles } from './contract'
import type { SentLora } from './rentalFile'
import type { TransferProgress } from './transfer'

export interface LoraUpload {
  localPath: string
  /** Absolute path on the rental. */
  remotePath: string
  onProgress: (p: TransferProgress) => void
  signal: AbortSignal
}

export interface LoraSenderDeps {
  now(): number
  /** Path on this PC of a LoRA as a job names it. */
  local(file: string): Promise<string | null>
  /** The folder of Studio on the rental while something can be sent there, else null. */
  root(): string | null
  upload(u: LoraUpload): Promise<{ size: number; sha256: string }>
  /** What the rental has; kept by the manager. */
  sent(): readonly SentLora[]
  remember(l: SentLora): void
  /** Makes a sentence of an error, secrets taken out. */
  say(e: unknown): string
  note(line: string): void
  changed(): void
  spawn(run: () => Promise<void>): void
}

interface Entry {
  /** The name the job gave. */
  file: string
  state: 'looking' | 'missing' | 'here' | 'queued' | 'sending' | 'failed' | 'refused'
  at: number
  path: string
  reason: string
  fails: number
  nextAt: number
  /** Since when this PC could not read it; 0 = it could. */
  unreadSince: number
  done: number
  total: number
}

/** A file that was looked at longer ago is looked at again before a job may use it: it can have been trained anew. */
const FRESH_MS = 15_000
const MISSING_MS = 10_000
const REFUSED_MS = 60_000
/** A file this PC cannot read for this long ends the job: a rental costs money while it waits. */
const UNREAD_MS = 5 * 60_000
const PAUSES_MS = [15_000, 30_000, 60_000, 120_000, 300_000]
/** Reasons of transfer.ts that waiting does not change. */
const FOR_GOOD = /reads differently each time|is empty on this PC|does not fit on the rental/

const wait = (reason: string): RentalFiles => ({ state: 'wait', reason })
const refuse = (reason: string): RentalFiles => ({ state: 'refuse', reason })

/** The name of a file below a models folder with `/`, or null when it could lead out of that folder. */
export function remoteName(file: string): string | null {
  const name = file.split('\\').join('/')
  if (!name || name.length > 400 || /[\0-\x1f\x7f:]/.test(name)) return null
  return name.split('/').some((s) => s === '' || s === '.' || s === '..') ? null : name
}

export class LoraSender {
  private readonly entries = new Map<string, Entry>()
  private queue: string[] = []
  private sending: { name: string; abort: AbortController } | null = null

  constructor(private readonly deps: LoraSenderDeps) {}

  ask(file: string): RentalFiles {
    const name = remoteName(file)
    if (name === null) return refuse(`The LoRA name ${file.slice(0, 120)} cannot be used on a rental.`)
    const now = this.deps.now()
    const e = this.entries.get(name)
    if (!e) return this.look(name, { file, state: 'looking', at: now, path: '', reason: '', fails: 0, nextAt: 0, unreadSince: 0, done: 0, total: 0 })
    const age = now - e.at
    switch (e.state) {
      case 'here':
        return age <= FRESH_MS ? { state: 'ready' } : this.look(name, e)
      case 'missing':
        return age <= MISSING_MS ? refuse(`${name} is not on this PC, so it cannot be sent to the rental.`) : this.look(name, e)
      case 'refused':
        return age <= REFUSED_MS ? refuse(e.reason) : this.look(name, e)
      case 'failed':
        return now < e.nextAt ? wait(e.reason) : this.look(name, e)
      case 'sending':
        return wait(`Sending ${name} to the rental, ${e.total > 0 ? Math.floor((e.done / e.total) * 100) : 0} %`)
      case 'queued':
        return wait(`${name} is sent to the rental after ${this.sending ? this.sending.name : 'the connection is there'}.`)
      case 'looking':
        return wait(`Checking ${name} on this PC`)
    }
  }

  /** Finds the file on this PC and compares it with what was sent. */
  private look(name: string, e: Entry): RentalFiles {
    e.state = 'looking'
    this.entries.set(name, e)
    this.deps.spawn(async () => {
      let path: string | null = null
      let stat: { size: number; mtimeMs: number } | null = null
      try {
        path = await this.deps.local(e.file)
        stat = path === null ? null : await fs.stat(path)
      } catch (err) {
        if (this.entries.get(name) !== e) return
        // a file that cannot be read now (its WSL is starting, a program holds it) is not a file that is not there
        e.unreadSince ||= this.deps.now()
        if (this.deps.now() - e.unreadSince >= UNREAD_MS) {
          Object.assign(e, { state: 'refused', at: this.deps.now(), unreadSince: 0, reason: `${name} could not be read on this PC for ${UNREAD_MS / 60_000} minutes: ${this.deps.say(err)}` })
          return
        }
        Object.assign(e, { state: 'failed', at: this.deps.now(), nextAt: this.deps.now() + FRESH_MS, reason: `${name} could not be read on this PC and is tried again: ${this.deps.say(err)}` })
        return
      }
      if (this.entries.get(name) !== e) return
      e.at = this.deps.now()
      e.unreadSince = 0
      if (path === null || stat === null) {
        e.state = 'missing'
        return
      }
      const s = this.deps.sent().find((x) => x.name === name)
      if (s && s.size === stat.size && s.mtimeMs === stat.mtimeMs) {
        e.state = 'here'
        return
      }
      Object.assign(e, { state: 'queued', path, done: 0, total: stat.size })
      this.queue.push(name)
      this.pump()
    })
    return wait(`Checking ${name} on this PC`)
  }

  /** Sends the next one, when none is under way and the rental can be reached. */
  pump(): void {
    const root = this.deps.root()
    const name = this.queue[0]
    if (this.sending || root === null || name === undefined) return
    this.queue.shift()
    const e = this.entries.get(name)
    if (!e) return this.pump()
    const abort = new AbortController()
    const turn = { name, abort }
    this.sending = turn
    e.state = 'sending'
    this.deps.changed()
    this.deps.spawn(async () => {
      try {
        const before = await fs.stat(e.path)
        const r = await this.deps.upload({
          localPath: e.path,
          remotePath: `${root}/models/loras/${name}`,
          signal: abort.signal,
          onProgress: (p) => {
            // Reading and checking count bytes as well; only what was sent is progress here.
            if (p.stage.startsWith('Uploading') && this.sending === turn) Object.assign(e, { done: p.bytesDone, total: p.bytesTotal })
          }
        })
        if (this.sending !== turn) return
        // The times from before the upload: a file that changed since then is sent again.
        this.deps.remember({ name, size: r.size, mtimeMs: before.mtimeMs, sha256: r.sha256 })
        Object.assign(e, { state: 'here', at: this.deps.now(), fails: 0 })
        this.deps.note(`${name} is on the rental.`)
      } catch (err) {
        if (this.sending !== turn) return
        const why = this.deps.say(err)
        e.at = this.deps.now()
        if (FOR_GOOD.test(why)) Object.assign(e, { state: 'refused', reason: why })
        else {
          const pauseMs = PAUSES_MS[Math.min(e.fails, PAUSES_MS.length - 1)]
          Object.assign(e, { state: 'failed', fails: e.fails + 1, nextAt: this.deps.now() + pauseMs, reason: `Sending ${name} to the rental failed and is tried again: ${why}` })
        }
        this.deps.note(`Sending ${name} failed: ${why}`)
      } finally {
        if (this.sending === turn) this.sending = null
        this.deps.changed()
        this.pump()
      }
    })
  }

  /** The upload under way, for the progress bar. */
  active(): { name: string; done: number; total: number } | null {
    const e = this.sending && this.entries.get(this.sending.name)
    return this.sending && e ? { name: this.sending.name, done: e.done, total: e.total } : null
  }

  /** Size of a LoRA that is on the rental. */
  size(file: string): number | undefined {
    const name = remoteName(file)
    return this.deps.sent().find((x) => x.name === name)?.size
  }

  /** Ends the upload and forgets what was looked up (the rental stops, or Studio ends). What was sent stays known. */
  stop(): void {
    const s = this.sending
    this.sending = null
    this.queue = []
    this.entries.clear()
    s?.abort.abort()
  }
}
