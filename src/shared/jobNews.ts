// Job notes and the launcher's news list. Contract: docs/job-notes-contract.md. Pure: the main process (main/jobNews.ts)
// reads the files, the window draws the list; the parser and the texts are here so both agree and tests can reach them.
import { findApp } from './catalog'

/** The catalog ids of the apps that write job notes (the contract's writers). */
export const JOB_APPS = [
  'rulz-trainer',
  'music-trainer',
  'llm-trainer',
  'training-captioner',
  'rulz-studio',
  'model-merger',
  'rulz-video-upscaler'
] as const

export const DAY_MS = 24 * 3600 * 1000
/** A note older than this is dropped; the list and the remembered keys keep an item this long. */
export const KEEP_MS = 7 * DAY_MS
/** A note older than this goes to the list without a notification. */
export const FRESH_MS = 10 * 60_000
/** A note that cannot be read, and a ".tmp" leftover, are deleted when their file time is this old. */
export const STALE_MS = DAY_MS
export const NOTE_MAX_BYTES = 4096
export const TITLE_LIMIT = 120
/** A job on vast.ai that ended at most this long ago is checked for a rental that is still billed. */
export const CHECK_FRESH_MS = 60 * 60_000
/** Such a check that could not be done is dropped this long after the job ended. */
export const CHECK_KEEP_MS = 3 * 3600_000
/** The list shows this many items. */
export const LIST_MAX = 50
/** One look reads at most this many files. */
export const LOOK_MAX_FILES = 200
/** From the end of one look to the next. */
export const LOOK_EVERY_MS = 5000

/** `<at>-<app>-<8 hex>.json`, and the same with `.tmp` while a writer has not renamed it yet. */
export const NOTE_NAME = /^(\d{13})-([a-z0-9][a-z0-9-]{0,63})-[0-9a-f]{8}\.json$/
export const TMP_NAME = /^(\d{13})-([a-z0-9][a-z0-9-]{0,63})-[0-9a-f]{8}\.json\.tmp$/

export function isJobApp(id: unknown): id is (typeof JOB_APPS)[number] {
  return typeof id === 'string' && (JOB_APPS as readonly string[]).includes(id)
}

export type JobResult = 'done' | 'failed' | 'ended'

/** What one job note says, after the reading rules (an unknown result is "ended"; counts that make no sense are null). */
export interface JobNote {
  app: string
  /** The opaque 32-digit key, or null when the note has none that can be used (the file name is compared then). */
  key: string | null
  result: JobResult
  title: string
  where: 'pc' | 'vast'
  /** When the job ended (epoch ms). */
  at: number
  seconds: number | null
  done: number | null
  failed: number | null
}

/** One entry of the news list. */
export interface JobNewsItem extends JobNote {
  /** `<app>:<key>`, or `file:<name>` for a note without a key. */
  id: string
  read: boolean
  /** 'billed': a rental that was still billed after the app's job (see main/stillBilled.ts). Absent: a job. */
  kind?: 'billed'
  /** For 'billed' only: what those rentals cost per hour together; null = not all prices were reported. */
  dollarsPerHour?: number | null
}

/** The news list as the window gets it. `seq` rises with every change. */
export interface JobNewsState {
  seq: number
  /** Newest first. */
  items: JobNewsItem[]
  unread: number
  /** The launcher reads job notes in this run (false in a run that must write nothing). */
  active: boolean
}

export interface TestNoticeAnswer {
  ok: boolean
  message: string
}

const KEY = /^[0-9a-f]{32}$/

/** One line: control characters and line breaks become spaces, runs of spaces one, at most 120 characters. */
export function cleanTitle(text: string): string {
  // eslint-disable-next-line no-control-regex
  const line = text.replace(/[\x00-\x1f\x7f-\x9f]/g, ' ').replace(/\s+/g, ' ').trim()
  return Array.from(line).slice(0, TITLE_LIMIT).join('').trim()
}

const count = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) && v >= 0 && v < 1e9 ? Math.floor(v) : null)

/** The time in the file name (13 digits), or null when the name is not a note's. */
export function noteNameParts(fileName: string): { at: number; app: string } | null {
  const m = NOTE_NAME.exec(fileName)
  return m ? { at: Number(m[1]), app: m[2] } : null
}

/**
 * Reads one note by the contract's rules. Null when it is no note: the name does not fit, the app is unknown or not the
 * one in the name, the body is too big, is no JSON object, or lacks a numeric version, a result or a time.
 */
export function parseJobNote(fileName: string, body: string): JobNote | null {
  const parts = noteNameParts(fileName)
  if (!parts || !isJobApp(parts.app)) return null
  if (new TextEncoder().encode(body).length > NOTE_MAX_BYTES) return null
  let data: unknown
  try {
    data = JSON.parse(body)
  } catch {
    return null
  }
  if (!data || typeof data !== 'object' || Array.isArray(data)) return null
  const o = data as Record<string, unknown>
  if (typeof o.version !== 'number' || !Number.isFinite(o.version)) return null
  if (o.app !== parts.app) return null
  if (typeof o.result !== 'string') return null
  if (typeof o.at !== 'number' || !Number.isFinite(o.at) || o.at <= 0) return null
  return {
    app: parts.app,
    key: typeof o.key === 'string' && KEY.test(o.key) ? o.key : null,
    result: o.result === 'done' || o.result === 'failed' ? o.result : 'ended',
    title: typeof o.title === 'string' ? cleanTitle(o.title) : '',
    where: o.where === 'vast' ? 'vast' : 'pc',
    at: Math.floor(o.at),
    seconds: count(o.seconds),
    done: count(o.done),
    failed: count(o.failed)
  }
}

/** What a note is remembered by: its app and key, or its file name when it has no key. */
export function noteId(note: Pick<JobNote, 'app' | 'key'>, fileName: string): string {
  return note.key ? `${note.app}:${note.key}` : `file:${fileName}`
}

/** The settings that decide whether an app's notes are shown. */
export interface JobNoticeSettings {
  jobNotifications?: boolean
  jobNotificationsOff?: readonly string[]
}

/** "Notify me when a job ends": on unless it was turned off. */
export function jobNotificationsOn(s: JobNoticeSettings): boolean {
  return s.jobNotifications !== false
}

/** An app's notes are shown: the main setting is on and the app is not muted. */
export function jobAppOn(s: JobNoticeSettings, app: string): boolean {
  return jobNotificationsOn(s) && !(Array.isArray(s.jobNotificationsOff) && s.jobNotificationsOff.includes(app))
}

/** A list of ids reduced to known apps, each once, in catalog order; undefined when nothing is left. */
export function cleanOffList(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined
  const list = JOB_APPS.filter((id) => value.includes(id))
  return list.length ? [...list] : undefined
}

// ---------- texts ----------

export function appNameOf(id: string): string {
  return findApp(id)?.name ?? id
}

/** "12 done, 1 failed", "3 done"; null when the note has no counts. */
export function countsText(i: Pick<JobNote, 'done' | 'failed'>): string | null {
  const parts: string[] = []
  if (i.done !== null) parts.push(`${i.done} done`)
  if (i.failed !== null) parts.push(`${i.failed} failed`)
  return parts.length ? parts.join(', ') : null
}

/** "Finished", "Failed" or "Ended". */
export function resultWord(result: JobResult): string {
  return result === 'done' ? 'Finished' : result === 'failed' ? 'Failed' : 'Ended'
}

/** What the Windows notification says, and which apps it is about (one: a click opens that app's page). */
export interface Notice {
  title: string
  body: string
  appIds: string[]
}

/**
 * The one notification for the notes that were fresh in one look. One note: the app and the result, then its title,
 * its counts and where it ran. Several: how many, and per app how many ended each way.
 */
export function noticeFor(items: readonly JobNote[]): Notice | null {
  if (!items.length) return null
  const appIds = [...new Set(items.map((i) => i.app))]
  if (items.length === 1) {
    const i = items[0]
    const verb = i.result === 'done' ? 'finished' : i.result === 'failed' ? 'failed' : 'ended'
    const lines = [i.title, [countsText(i), i.where === 'vast' ? 'on vast.ai' : null].filter(Boolean).join(', ')].filter(Boolean)
    return { title: `${appNameOf(i.app)}: job ${verb}`, body: lines.join('\n') || 'A job ended.', appIds }
  }
  const SHOWN = 4
  const lines = appIds.slice(0, SHOWN).map((id) => {
    const mine = items.filter((i) => i.app === id)
    const done = mine.filter((i) => i.result === 'done').length
    const failed = mine.filter((i) => i.result === 'failed').length
    const other = mine.length - done - failed
    const parts = [done ? `${done} finished` : '', failed ? `${failed} failed` : '', other ? `${other} ended` : ''].filter(Boolean)
    return `${appNameOf(id)}: ${parts.join(', ')}`
  })
  if (appIds.length > SHOWN) lines.push(`and ${appIds.length - SHOWN} more apps`)
  return { title: `${items.length} jobs ended`, body: lines.join('\n'), appIds }
}
