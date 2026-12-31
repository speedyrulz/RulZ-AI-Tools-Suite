// Job notes for the RulZ AI Tools Suite launcher: one small file when a long job ends (docs/job-notes-contract.md).
// The same file is in RulZ Studio and Model Merger, and rulz_events.py is its Python twin: change all copies together
// (the launcher's tests compare them). Nothing here throws.
import { createHash, randomBytes } from 'node:crypto'
import { readdirSync, renameSync, statSync, unlinkSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

/** A shorter job writes no note: you are still looking at it. */
export const MIN_SECONDS = 60
const KEEP_MS = 7 * 24 * 3600 * 1000
const MAX_FILES = 500
const TITLE_LIMIT = 120
const NAME = /^(\d{13})-([a-z0-9][a-z0-9-]{0,63})-[0-9a-f]{8}\.json(\.tmp)?$/

export interface JobNote {
  /** The app's id in the launcher's catalog. */
  app: string
  result: 'done' | 'failed'
  /** The job's name; never a path, an error, a prompt. */
  title: string
  /** From jobKey: the same job end always gives the same key. */
  key: string
  where?: 'pc' | 'vast'
  /** When it ended, epoch ms; now by default. */
  at?: number
  seconds?: number
  done?: number
  failed?: number
}

/** The folder for notes, or null when this process writes none. It may not exist: only the launcher makes it. */
export function eventsDir(env: NodeJS.ProcessEnv = process.env, platform: string = process.platform): string | null {
  const override = env.RULZ_EVENTS_DIR
  if (override !== undefined) return override.trim() ? override : null
  return platform === 'win32' && env.APPDATA ? join(env.APPDATA, 'RulZ AI Tools Suite', 'events') : null
}

/** An opaque key for one job end, from what makes it unique (its id and start time, say). */
export function jobKey(...parts: Array<string | number>): string {
  return createHash('sha256').update(parts.join('\x1f'), 'utf8').digest('hex').slice(0, 32)
}

/** One line, without folders: a name is wanted, never a path. */
function cleanTitle(text: string): string {
  // eslint-disable-next-line no-control-regex
  const line = String(text ?? '').replace(/[\x00-\x1f\x7f-\x9f]/g, ' ').replace(/\s+/g, ' ').trim()
  const name = line.replace(/[\\/ ]+$/, '').split(/[\\/]/).pop() ?? ''
  return Array.from(name.trim()).slice(0, TITLE_LIMIT).join('').trim()
}

const count = (v: unknown): number | undefined => (typeof v === 'number' && v >= 0 && v < 1e9 ? Math.floor(v) : undefined)

function remove(path: string): boolean {
  try {
    unlinkSync(path)
    return true
  } catch {
    return false
  }
}

/** Deletes this app's own notes older than 7 days; how many files are left. */
function tidy(folder: string, app: string, now: number): number {
  return readdirSync(folder).filter((name) => {
    const m = NAME.exec(name)
    return !(m && m[2] === app && now - Number(m[1]) > KEEP_MS && remove(join(folder, name)))
  }).length
}

/** Leaves a note that a job ended. True when it was written. Never throws. */
export function postJobNote(note: JobNote, folder: string | null = eventsDir()): boolean {
  let tmp: string | null = null
  try {
    if (!folder || !statSync(folder).isDirectory() || (note.result !== 'done' && note.result !== 'failed')) return false
    const seconds = count(note.seconds)
    if (seconds !== undefined && seconds < MIN_SECONDS) return false
    const now = Date.now()
    const at = note.at ? Math.min(Math.floor(note.at), now) : now
    if (now - at > KEEP_MS || at < 1e12 || tidy(folder, note.app, now) >= MAX_FILES) return false
    const name = `${at}-${note.app}-${randomBytes(4).toString('hex')}.json`
    if (!NAME.test(name)) return false
    const body = {
      version: 1,
      app: note.app,
      key: note.key,
      result: note.result,
      title: cleanTitle(note.title),
      where: note.where === 'vast' ? 'vast' : 'pc',
      at,
      seconds,
      done: count(note.done),
      failed: count(note.failed)
    }
    tmp = join(folder, `${name}.tmp`)
    writeFileSync(tmp, JSON.stringify(body), 'utf8')
    renameSync(tmp, join(folder, name))
    return true
  } catch {
    if (tmp) remove(tmp)
    return false
  }
}
