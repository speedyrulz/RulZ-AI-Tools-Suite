// "Send to" for RulZ Studio, the receiving half (docs/send-to-contract.md in the suite repository): another RulZ app (the
// Trainer) hands over a LoRA, and the launcher leaves a hand-over file in Studio's inbox. This file looks in the inbox,
// takes what is there at once, checks it again and keeps it in memory until the window has dealt with it. The rules
// (path rule, LoRA name rule, request parser) are the launcher's, ported from src/shared/sendTo.ts of the suite
// repository; Studio cannot import them. tests/fixtures/send-to.json of the suite repository holds the shared cases.
//
// Rules this file keeps:
// - Everything outside is given in: the folder, the clock, the timers (and, for tests, the file operations). Nothing here
//   defaults to a real path; with no folder nothing is read or written and no timer runs.
// - It takes a file at once, also while the window is busy, by renaming it to <name>.json.taken (only one process can
//   win, see nodeFiles.claim), reads it, deletes it and keeps what it says in memory. A late take would make the launcher open a second window.
// - What arrived stays here until the window says it is done (`done`), so a page reload loses nothing.
// - Nothing is moved, copied, changed or deleted in the files the request names. Nothing is started, queued or rendered.
// - No path from a request is logged or handed to the window.
import { open, readdir, rename, stat, unlink } from 'node:fs/promises'
import { join } from 'node:path'
import type { LoraInfo } from '@shared/types'
import { shownName, type SendArrival } from '@shared/sendTo'
import type { Handler } from './ipc'
import { serverId as checkServerId, text } from './validate'

/** This app's id in the launcher's catalog: its inbox folder is named after it. */
export const OWN_ID = 'rulz-studio'
/** How often the inbox is looked at. */
export const POLL_MS = 2000
/** A hand-over file older than this is deleted unread. */
export const STALE_MS = 10 * 60_000
export const MAX_BYTES = 8 * 1024 * 1024
/** At most this many arrivals wait for the window; a sender cannot fill the memory. */
export const PENDING_MAX = 20
/** How long one look at a LoRA file may take: a drive that stops answering must not hold up the look, the next one, or the news of earlier arrivals. */
export const FILE_CHECK_MS = 4000

type Kind = 'folder' | 'pictures' | 'lora'

// ---------- where ----------

/**
 * The folder shared with the launcher, or null when this process has none. `RULZ_SEND_DIR` names it, and when it is set
 * and blank there is none (tests, demos). Otherwise only an installed app (not a development run, not the
 * no-servers screenshot mode) uses `%APPDATA%\RulZ AI Tools Suite\send`, so a run from the source never listens at the real
 * place. It may not exist: only the launcher makes it. Nothing is read from the process here: the caller passes it all.
 */
export function sendDir(opts: { env: Record<string, string | undefined>; platform: string; packaged: boolean }): string | null {
  const override = opts.env.RULZ_SEND_DIR
  if (override !== undefined) return override.trim() ? override : null
  if (!opts.packaged || opts.platform !== 'win32' || !opts.env.APPDATA) return null
  return join(opts.env.APPDATA, 'RulZ AI Tools Suite', 'send')
}

// ---------- the contract's rules (ported from the launcher; keep in step with src/shared/sendTo.ts there) ----------

interface SendPair {
  from: string
  to: string
  kinds: readonly Kind[]
}

/** The only pairs and kinds the launcher accepts. */
export const SEND_PAIRS: readonly SendPair[] = [
  { from: 'rulz-image-crawler', to: 'image-preparer', kinds: ['pictures'] },
  { from: 'image-organizer', to: 'image-preparer', kinds: ['pictures', 'folder'] },
  { from: 'image-tournament', to: 'image-preparer', kinds: ['pictures'] },
  { from: 'image-preparer', to: 'training-captioner', kinds: ['folder'] },
  { from: 'training-captioner', to: 'rulz-trainer', kinds: ['folder'] },
  { from: 'rulz-trainer', to: 'rulz-studio', kinds: ['lora'] }
]

/** The names of the apps, for a sentence. An id from a file is never looked up as a property (`__proto__`). */
const APP_NAMES: ReadonlyMap<string, string> = new Map([
  ['rulz-image-crawler', 'RulZ Image Crawler'],
  ['image-organizer', 'RulZ Image Organizer'],
  ['image-tournament', 'RulZ Image Tournament'],
  ['image-preparer', 'RulZ Image Preparer'],
  ['training-captioner', 'RulZ Training Captioner'],
  ['rulz-trainer', 'RulZ AI Trainer'],
  ['rulz-studio', 'RulZ Render']
])
export const appName = (id: string): string => APP_NAMES.get(id) ?? 'Another RulZ app'

const PICTURES_MAX = 20_000
const PATH_MAX = 1024
const LORA_NAME_MAX = 400

/** `<at>-<sender id>-<8 hex>.json` */
const NAME = /^(\d{13})-([a-z0-9][a-z0-9-]{0,63})-[0-9a-f]{8}\.json$/

// Whole characters, as the Python readers count them (an emoji is one, not two).
const longerThan = (value: string, max: number): boolean => value.length > max && (value.length > 2 * max || Array.from(value).length > max)

const PICTURE = /\.(jpe?g|png|webp|bmp|gif|tiff?|heic|heif|avif|jxl)$/i
const LORA = /\.safetensors$/i
const DEVICE = /^(con|prn|aux|nul|com[0-9]|lpt[0-9]) *(\.|$)/i

/** The contract's path rule, on the text alone. */
export function sendPathOk(kind: Kind, path: unknown): path is string {
  if (typeof path !== 'string' || !/^[A-Za-z]:\\/.test(path) || longerThan(path, PATH_MAX)) return false
  const rest = path.slice(3)
  // (Cs: half a character, which no UTF-8 file can hold)
  if (/[\p{Cc}\p{Cs}<>:"/|?*]/u.test(rest)) return false
  // (an empty part: nothing after the drive, a doubled or a trailing backslash; `.` and `..` end with a dot)
  if (!rest.split('\\').every((part) => part !== '' && !/[. ]$/.test(part) && !DEVICE.test(part))) return false
  return kind === 'folder' || (kind === 'lora' ? LORA : PICTURE).test(path)
}

/** The contract's rule for the name ComfyUI lists a LoRA by. */
export function loraNameOk(name: unknown): name is string {
  if (typeof name !== 'string' || !LORA.test(name) || longerThan(name, LORA_NAME_MAX)) return false
  if (/[\p{Cc}\p{Cs}\\:]/u.test(name)) return false
  return name.split('/').every((part) => part !== '' && part !== '.' && part !== '..')
}

/** The pair is in the table and may send this kind. */
export function sendPairOk(from: unknown, to: unknown, kind: unknown): kind is Kind {
  return SEND_PAIRS.some((p) => p.from === from && p.to === to && (p.kinds as readonly unknown[]).includes(kind))
}

/** What one request or hand-over says, after the rules. */
export interface SendRequest {
  from: string
  to: string
  kind: Kind
  paths: string[]
  /** Only with kind `lora`: the name ComfyUI lists it by. */
  lora?: string
  /** When it was written (epoch ms). */
  at: number
}

/** Reads the JSON value of a request or hand-over. Null when any rule of the contract is broken. */
export function parseSend(data: unknown): SendRequest | null {
  if (!data || typeof data !== 'object' || Array.isArray(data)) return null
  const o = data as Record<string, unknown>
  if (o.version !== 1) return null
  const kind = o.kind
  if (typeof o.from !== 'string' || typeof o.to !== 'string' || !sendPairOk(o.from, o.to, kind)) return null
  if (typeof o.at !== 'number' || !Number.isSafeInteger(o.at) || o.at < 0) return null
  const paths: unknown = o.paths
  if (!Array.isArray(paths) || !paths.length || paths.length > (kind === 'pictures' ? PICTURES_MAX : 1)) return null
  if (!paths.every((p) => sendPathOk(kind, p))) return null
  const request: SendRequest = { from: o.from, to: o.to, kind, paths: [...(paths as string[])], at: o.at }
  if (kind === 'lora') {
    if (!loraNameOk(o.lora)) return null
    request.lora = o.lora
  }
  return request
}

// ---------- the inbox ----------

/** The file work. Tests give their own; the default is Node's, and only touches the inbox and the paths of a request. */
export interface SendFiles {
  /** The names in a folder; rejects when it cannot be read (or is not there). */
  list(dir: string): Promise<string[]>
  /**
   * Takes a file by renaming it to `to`: of several callers (also in other processes) at the same time exactly one resolves,
   * the others reject. Also rejects when `from` is gone or `to` is there.
   */
  claim(from: string, to: string): Promise<void>
  /** The first `max` bytes of a file; rejects when it cannot be read. */
  read(path: string, max: number): Promise<Buffer>
  remove(path: string): Promise<void>
  /** A regular file (a link counts for what it leads to). */
  isFile(path: string): Promise<boolean>
}

export const nodeFiles: SendFiles = {
  list: (dir) => readdir(dir),
  // Node's rename replaces an existing target, and on Windows two renames of one file that start together can both
  // succeed (the second one moves the already renamed file onto its own new name). So the name to take it by is claimed
  // first, by creating it exclusively: only one caller can; the rename then replaces that empty file.
  async claim(from, to) {
    await (await open(to, 'wx')).close()
    try {
      await rename(from, to)
    } catch (e) {
      await unlink(to).catch(() => undefined)
      throw e
    }
  },
  async read(path, max) {
    const handle = await open(path, 'r')
    try {
      const buffer = Buffer.alloc(max)
      let got = 0
      while (got < max) {
        const { bytesRead } = await handle.read(buffer, got, max - got, got)
        if (bytesRead === 0) break
        got += bytesRead
      }
      return buffer.subarray(0, got)
    } finally {
      await handle.close()
    }
  },
  remove: (path) => unlink(path),
  async isFile(path) {
    try {
      return (await stat(path)).isFile()
    } catch {
      return false
    }
  }
}

export interface ReceiverTimers {
  set(fn: () => void, ms: number): unknown
  clear(handle: unknown): void
}

export interface ReceiverDeps {
  /** The shared folder (see sendDir); null: this run reads nothing, and no timer runs. */
  folder: string | null
  /** Epoch ms. */
  now(): number
  timers: ReceiverTimers
  files?: SendFiles
  /** Something new is waiting for the window: bring it forward and tell it. Never throws into the poll. */
  onArrived?(): void
  /** A short note without a path, for the log. */
  log?(message: string): void
}

const codeOf = (e: unknown): string => (e as NodeJS.ErrnoException)?.code ?? 'error'

export class SendReceiver {
  private readonly files: SendFiles
  private items: SendArrival[] = []
  private timer: unknown = null
  private polling: Promise<number> | null = null
  private running = false
  /** stop() was called (and start() has not run since): the app is quitting, so no further file is taken. A receiver that was never started is not stopped. */
  private stopped = false
  /** The file checks that wait for an answer; stop() ends them. */
  private readonly waits = new Set<() => void>()

  constructor(private readonly deps: ReceiverDeps) {
    this.files = deps.files ?? nodeFiles
  }

  /** What waits for the window, oldest first (a copy: the window cannot change it). */
  pending(): SendArrival[] {
    return this.items.map((a) => ({ ...a }))
  }

  /** The window has dealt with it (added, shown a problem, or the user dismissed it). */
  done(id: string): void {
    this.items = this.items.filter((a) => a.id !== id)
  }

  /** Looks now and then every POLL_MS until stop(). A second start changes nothing. With no folder it does nothing. */
  start(): void {
    if (this.running || !this.deps.folder) return
    this.running = true
    this.stopped = false
    void this.cycle()
  }

  stop(): void {
    this.running = false
    this.stopped = true
    for (const end of [...this.waits]) end() // a look held up by a drive goes on, and takes nothing more
    if (this.timer !== null) this.deps.timers.clear(this.timer)
    this.timer = null
  }

  private async cycle(): Promise<void> {
    await this.poll().catch(() => 0)
    if (!this.running) return
    this.timer = this.deps.timers.set(() => {
      this.timer = null
      if (this.running) void this.cycle()
    }, POLL_MS)
  }

  /** One look at the inbox; how many arrivals it added. Never rejects. Two looks never run at once. */
  poll(): Promise<number> {
    if (!this.polling) {
      const run = this.look().catch(() => 0)
      const settled = run.finally(() => {
        if (this.polling === settled) this.polling = null
      })
      this.polling = settled
    }
    return this.polling
  }

  private async look(): Promise<number> {
    const folder = this.deps.folder
    if (!folder) return 0
    const inbox = join(folder, 'inbox', OWN_ID)
    let names: string[]
    try {
      names = (await this.files.list(inbox)).sort()
    } catch {
      return 0 // no inbox yet (only the launcher makes it), or it cannot be read now
    }
    const now = this.deps.now()
    let added = 0
    for (const name of names) {
      if (this.stopped) break // the app is quitting: no further file is taken
      try {
        const left = name.endsWith('.json.taken')
        const m = NAME.exec(left ? name.slice(0, -'.taken'.length) : name)
        if (!m) continue // a file being written (.tmp), or not a hand-over file at all
        if (now - Number(m[1]) > STALE_MS) {
          await this.files.remove(join(inbox, name)).catch(() => undefined) // too old to be wanted, in any state
          continue
        }
        if (left) continue // another copy is reading it right now
        const arrival = await this.take(inbox, name, m[2])
        if (arrival) {
          this.items.push(arrival)
          if (this.items.length > PENDING_MAX) this.items.splice(0, this.items.length - PENDING_MAX)
          added++
        }
      } catch (e) {
        this.deps.log?.(`A Send to file was skipped: ${codeOf(e)}`)
      }
    }
    if (added && this.running) {
      try {
        this.deps.onArrived?.()
      } catch {
        /* the window may be closing */
      }
    }
    return added
  }

  /** Takes one file; null when another process won it (or it is gone). */
  private async take(inbox: string, name: string, sender: string): Promise<SendArrival | null> {
    const path = join(inbox, name)
    const taken = `${path}.taken`
    try {
      await this.files.claim(path, taken)
    } catch {
      return null
    }
    const id = name.slice(0, -'.json'.length)
    const who = appName(sender)
    let raw: Buffer
    try {
      raw = await this.files.read(taken, MAX_BYTES + 1)
    } catch {
      await this.files.remove(taken).catch(() => undefined)
      return { id, from: who, problem: `${who} sent something, but it could not be read.` }
    }
    await this.files.remove(taken).catch(() => undefined)
    const unusable = (why: string): SendArrival => ({ id, from: who, problem: `${who} sent something that cannot be used: ${why}.` })
    if (raw.length > MAX_BYTES) return unusable('it is too big')
    let data: unknown
    try {
      // ignoreBOM: a byte order mark is kept as a character, so JSON.parse refuses it (the contract says no BOM)
      data = JSON.parse(new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(raw))
    } catch {
      return unusable('it is damaged')
    }
    const request = parseSend(data)
    if (!request) return unusable('it breaks the rules of the hand-over')
    const from = appName(request.from)
    if (request.to !== OWN_ID) return { id, from, problem: `${from} sent something that cannot be used: it was meant for another app.` }
    if (request.kind !== 'lora' || !request.lora) return { id, from, problem: `${from} sent something that cannot be used: it is not a LoRA.` }
    const there = await this.fileThere(request.paths[0])
    if (there === null) return { id, from, problem: `${from} sent the LoRA ${shownName(request.lora)}, but the drive it is on does not answer.` }
    if (!there) return { id, from, problem: `${from} sent the LoRA ${shownName(request.lora)}, but its file is not there any more.` }
    return { id, from, lora: request.lora }
  }

  /**
   * Whether the file is there; null when the drive gave no answer within FILE_CHECK_MS (or the receiver was stopped meanwhile).
   * The timer is always cleared, and a late answer or failure of the check is swallowed here: nothing rejects afterwards.
   */
  private fileThere(path: string): Promise<boolean | null> {
    return new Promise((resolve) => {
      let over = false
      let handle: unknown = null
      const end = (value: boolean | null): void => {
        if (over) return
        over = true
        this.waits.delete(giveUp)
        if (handle !== null) this.deps.timers.clear(handle)
        resolve(value)
      }
      const giveUp = (): void => end(null)
      this.waits.add(giveUp)
      handle = this.deps.timers.set(giveUp, FILE_CHECK_MS)
      // (a check that throws at once, or rejects later, counts as no answer)
      new Promise<boolean>((ok) => ok(this.files.isFile(path))).then(end, giveUp)
    })
  }
}

// ---------- the window's calls ----------

export interface SendHandlerDeps {
  receiver: Pick<SendReceiver, 'pending' | 'done'>
  /** Reads the server's LoRA list again, without the model service's 30 s cache. */
  freshLoras(serverId?: string): Promise<LoraInfo[]>
}

/**
 * The window's calls, as ipcMain handlers on 'studio:sendTo.<name>'. They are registered for the window only: they are not
 * part of the handlers that phone access can reach (and none of them is in PHONE_INVOKE), so a phone cannot read, answer
 * or trigger a hand-over.
 */
export function createSendHandlers(d: SendHandlerDeps): Record<string, Handler> {
  return {
    'sendTo.pending': () => d.receiver.pending(),
    'sendTo.done': (id) => {
      d.receiver.done(text(id, 'The hand-over id', 120))
    },
    'sendTo.loras': (sid) => d.freshLoras(sid === undefined ? undefined : checkServerId(sid))
  }
}
