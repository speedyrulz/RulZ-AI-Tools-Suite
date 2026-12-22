// "Send to": one app hands pictures, a folder or a LoRA to the next. Contract: docs/send-to-contract.md. Pure: the rules,
// the parser and the texts; the main process (main/sendTo.ts) reads the files, asks and hands over.
import { findApp } from './catalog'
import type { SendKind } from './types'

/** One row of the contract's table: who may send what to whom. */
export interface SendPair {
  from: string
  to: string
  kinds: readonly SendKind[]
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

/**
 * How a receiver is made to look at its inbox.
 * - again: one copy each; a second start brings the running one forward, so it is simply started.
 * - hand-over: a second start opens a second window, so a running copy first gets the time to take the file.
 */
export type StartWay = 'again' | 'hand-over'

/** The receivers. A Map: an id from a file is never looked up as a property (`__proto__`). */
export const SEND_RECEIVERS: ReadonlyMap<string, StartWay> = new Map<string, StartWay>([
  ['rulz-trainer', 'again'],
  ['rulz-studio', 'again'],
  ['image-preparer', 'hand-over'],
  ['training-captioner', 'hand-over']
])

export const SEND_MAX_BYTES = 8 * 1024 * 1024
export const PICTURES_MAX = 20_000
export const PATH_MAX = 1024
export const LORA_NAME_MAX = 400
/** A request older than this is dropped. */
export const REQUEST_MAX_AGE_MS = 5 * 60_000
/** At most this many requests wait for their question. */
export const WAITING_MAX = 10
/** One look at the requests folder reads at most this many files. */
export const SEND_LOOK_MAX = 200
/** Leftovers with one of our names are deleted when their file time is this old. */
export const SEND_STALE_MS = 24 * 3600_000

const NAME = String.raw`\d{13}-[a-z0-9][a-z0-9-]{0,63}-[0-9a-f]{8}\.json`
/** `<at>-<sender id>-<8 hex>.json`: a request, or a hand-over in an inbox. */
export const SEND_NAME = new RegExp(`^${NAME}$`)
/** One that a writer has not renamed yet, or that a receiver has taken and not deleted. */
export const SEND_LEFTOVER = new RegExp(`^${NAME}\\.(tmp|taken)$`)

/** The name of a request or hand-over file. `random`: 8 hex digits. */
export function sendFileName(at: number, from: string, random: string): string {
  return `${String(Math.floor(at)).padStart(13, '0')}-${from}-${random}.json`
}

/** What one request or hand-over says, after the rules. */
export interface SendRequest {
  from: string
  to: string
  kind: SendKind
  paths: string[]
  /** Only with kind `lora`: the name ComfyUI lists it by. */
  lora?: string
  /** When it was written (epoch ms). */
  at: number
  /** The sender runs with RULZ_BACKGROUND (a coding agent is testing it): the receiver starts minimized and stays behind. */
  background?: true
}

// ---------- rules ----------

// Whole characters, as the Python readers count them (an emoji is one, not two).
const longerThan = (text: string, max: number): boolean => text.length > max && (text.length > 2 * max || Array.from(text).length > max)

const PICTURE = /\.(jpe?g|png|webp|bmp|gif|tiff?|heic|heif|avif|jxl)$/i
const LORA = /\.safetensors$/i
const DEVICE = /^(con|prn|aux|nul|com[0-9]|lpt[0-9]) *(\.|$)/i

/** The contract's path rule, on the text alone. */
export function sendPathOk(kind: SendKind, path: unknown): path is string {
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
export function sendPairOk(from: unknown, to: unknown, kind: unknown): kind is SendKind {
  return SEND_PAIRS.some((p) => p.from === from && p.to === to && (p.kinds as readonly unknown[]).includes(kind))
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
  if (o.background === true) request.background = true
  return request
}

/** The same thing sent twice (a double-click on the button). */
export function sameSend(a: SendRequest, b: SendRequest): boolean {
  return (
    a.from === b.from &&
    a.to === b.to &&
    a.kind === b.kind &&
    a.lora === b.lora &&
    a.background === b.background &&
    a.paths.length === b.paths.length &&
    a.paths.every((p, i) => p === b.paths[i])
  )
}

/** An app's rulz-receive.json says that it can receive this kind. */
export function receivesKind(data: unknown, kind: SendKind): boolean {
  if (!data || typeof data !== 'object' || Array.isArray(data)) return false
  const o = data as Record<string, unknown>
  return o.version === 1 && Array.isArray(o.kinds) && o.kinds.includes(kind)
}

// ---------- texts ----------

const SHOWN_MAX = 90
const FOLDERS_SHOWN = 3

/**
 * A path or name as the question shows it: without characters that are not seen or that turn the text around (control
 * and formatting characters, line separators), and a long one shortened in the middle.
 */
export function shownName(text: string, max = SHOWN_MAX): string {
  const chars = Array.from(text.replace(/[\p{Cc}\p{Cf}\p{Cs}\p{Zl}\p{Zp}]/gu, ''))
  if (chars.length <= max) return chars.join('')
  const head = Math.floor((max - 1) / 2)
  return `${chars.slice(0, head).join('')}…${chars.slice(chars.length - (max - 1 - head)).join('')}`
}

export function sendAppName(id: string): string {
  return findApp(id)?.name ?? id
}

/** The folder a file lies in ("F:\" for a file at the top of a drive). */
function folderOf(path: string): string {
  const folder = path.slice(0, path.lastIndexOf('\\'))
  return folder.length === 2 ? `${folder}\\` : folder
}

/** The folders of the files, each once (Windows does not tell upper from lower case), in order. */
function foldersOf(paths: readonly string[]): string[] {
  const seen = new Map<string, string>()
  for (const p of paths) {
    const folder = folderOf(p)
    const key = folder.toLowerCase()
    if (!seen.has(key)) seen.set(key, folder)
  }
  return [...seen.values()]
}

export interface SendQuestion {
  message: string
  detail: string
  /** The first one opens; the second is the default and what Esc answers. */
  buttons: [string, string]
}

/** The question the launcher asks before it hands anything over. */
export function sendQuestion(r: SendRequest): SendQuestion {
  let what: string
  const detail: string[] = []
  if (r.kind === 'folder') what = `the folder ${shownName(r.paths[0])}`
  else if (r.kind === 'lora') {
    what = `the LoRA ${shownName(r.lora ?? '')}`
    detail.push(`File: ${shownName(r.paths[0])}`)
  } else if (r.paths.length === 1) what = `the picture ${shownName(r.paths[0])}`
  else {
    const folders = foldersOf(r.paths)
    what = `${r.paths.length} pictures from ${folders.length === 1 ? shownName(folders[0]) : `${folders.length} folders`}`
    if (folders.length > 1) {
      detail.push(...folders.slice(0, FOLDERS_SHOWN).map((f) => shownName(f)))
      const more = folders.length - FOLDERS_SHOWN
      if (more > 0) detail.push(`and ${more} more ${more === 1 ? 'folder' : 'folders'}`)
    }
  }
  detail.push('Nothing is moved, copied or changed.')
  return {
    message: `${sendAppName(r.from)} wants to open ${what} in ${sendAppName(r.to)}.`,
    detail: detail.join('\n'),
    buttons: ['Open', 'Cancel']
  }
}

/** Why something was not opened, shown on the receiver's page. */
export const sendProblem = {
  missing: (r: SendRequest, path: string): string =>
    r.kind === 'folder'
      ? `The folder that ${sendAppName(r.from)} sent is not there, or is only a link: ${shownName(path)}`
      : `A file that ${sendAppName(r.from)} sent is not there, or is only a link: ${shownName(path)}. Nothing was opened.`,
  noAnswer: (r: SendRequest, path: string): string =>
    `The drive ${path.slice(0, 2)} did not answer in time, so what ${sendAppName(r.from)} sent was not opened.`,
  notChecked: (r: SendRequest): string =>
    `The launcher could not check what ${sendAppName(r.from)} sent. Send it again.`,
  notAsked: (r: SendRequest): string =>
    `The launcher could not ask about what ${sendAppName(r.from)} sent. Send it again.`,
  notWritten: (r: SendRequest): string =>
    `The launcher could not hand over what ${sendAppName(r.from)} sent. Send it again.`,
  notTaken: (r: SendRequest): string =>
    `${sendAppName(r.to)} did not pick up what ${sendAppName(r.from)} sent. Check that it starts, then send it again.`
}
