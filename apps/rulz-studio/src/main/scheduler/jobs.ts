// jobs.json: every job that has not been cleared, the speed table, and the graphs of jobs in flight.
import { constants as fsConstants, copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import type { ApiGraph, Job } from '@shared/types'

export interface Speed {
  /** Exponential moving average of seconds per picture. */
  s: number
  n: number
}

export interface Persisted {
  version: 1
  jobs: Job[]
  speeds: Record<string, Speed>
  /** What was sent for jobs that are queued, running or collecting, so a restart can still file the result. */
  built: Record<string, { graph: ApiGraph; modelKey: string }>
  /** Jobs whose POST /prompt got no answer yet (sent with their own prompt id, which may or may not be queued). */
  unconfirmed?: string[]
  /** Studio prompts that may still be on a server (cancelled, or abandoned after a lost answer), with the RAM they
   *  keep set aside until a /queue shows them gone. */
  stops?: PersistedStop[]
  /** RAM set aside for loads that may be in progress, as measured when the job was sent. */
  reserve?: PersistedReserve[]
  /** Workflow jobs on a server that must be the only Studio job on their machine. Missing while there are such jobs (a
   *  file an older Studio wrote): every workflow job on a server counts as one. */
  exclusive?: string[]
  /** What the rental's manager must still know after a restart; left out while there is nothing to say. */
  rental?: PersistedRental
}

export interface PersistedRental {
  /** Failed jobs that were rendered on a rental, but whose result never reached this PC. */
  missing: string[]
  /** Per rental (server id): the jobs of it that were cleared from the list. */
  cleared: Record<string, { done: number; missing: number }>
}

/** Undefined when there is nothing in it (also what a file of an older Studio gives). */
function rentalOf(x: unknown): PersistedRental | undefined {
  const r = x as Partial<PersistedRental> | null | undefined
  if (!r || typeof r !== 'object') return undefined
  const missing = Array.isArray(r.missing) ? r.missing.filter((id) => typeof id === 'string') : []
  const count = (n: unknown): number => (typeof n === 'number' && Number.isInteger(n) && n > 0 ? n : 0)
  const cleared: PersistedRental['cleared'] = {}
  for (const [id, c] of Object.entries(r.cleared && typeof r.cleared === 'object' ? r.cleared : {})) {
    cleared[id] = { done: count(c?.done), missing: count(c?.missing) }
  }
  return missing.length > 0 || Object.keys(cleared).length > 0 ? { missing, cleared } : undefined
}

export interface PersistedReserve {
  jobId: string
  gib: number
  /** hostKey() of the server's machine. */
  machine?: string
}

export interface PersistedStop {
  serverId: string
  promptId: string
  jobId: string
  gib: number
  /** Poll number after which a /queue counts as fresh (per process: reset to 0 on load). */
  since: number
  /** Not released before this time, ms epoch (an abandoned POST may still land). */
  notBefore?: number
  /** hostKey() of the server's machine, kept so the RAM counts even when the server is switched off or removed. */
  machine?: string
  /** The server's name when the stop was made (for wait reasons). */
  name?: string
  /** The prompt was a job that must be alone on its machine: nothing starts there until it is gone. */
  exclusive?: true
  /** Its server was silent for so long that the stop no longer holds the machine. Kept over a restart, so a server that
   *  is gone does not hold up the queue again each time; taken back when the server answers. */
  givenUp?: true
}

function validStop(x: unknown): x is PersistedStop {
  const s = x as PersistedStop | null
  return !!s && typeof s.serverId === 'string' && typeof s.promptId === 'string' && typeof s.jobId === 'string' &&
    typeof s.gib === 'number' && Number.isFinite(s.gib)
}

export function emptyState(): Persisted {
  return { version: 1, jobs: [], speeds: {}, built: {} }
}

/** Reads the file, trying a few times: a virus scanner can hold it for a moment (EBUSY, EACCES, EPERM). A read that
 *  keeps failing throws instead of returning an empty state, which the next save would write over the real file. */
function readJobsFile(file: string): string | null {
  for (let attempt = 0; ; attempt++) {
    try {
      return readFileSync(file, 'utf8')
    } catch (e) {
      if ((e as { code?: string } | null)?.code === 'ENOENT') return null
      if (attempt >= 2) {
        throw new Error(
          `jobs.json (${file}) could not be read: ${e instanceof Error ? e.message : String(e)}. ` +
            'It was left as it is; close whatever holds it and start RulZ Studio again.'
        )
      }
      // a short busy wait: this runs once at start, before anything else needs the main process
      const until = Date.now() + 100
      while (Date.now() < until) {
        /* wait */
      }
    }
  }
}

/** Keeps a damaged jobs.json under a name of its own (an earlier .bad is never replaced). Moves it, else copies it;
 *  throws when neither works, so the file is not overwritten by an empty state. */
function setAside(file: string): void {
  const first = `${file}.bad`
  let to = first
  for (let n = 0; existsSync(to); n++) to = `${file}.bad-${Date.now()}${n > 0 ? `-${n}` : ''}`
  try {
    renameSync(file, to)
    return
  } catch {
    // fall through to a copy
  }
  try {
    copyFileSync(file, to, fsConstants.COPYFILE_EXCL) // never over an earlier copy
  } catch (e) {
    throw new Error(
      `jobs.json (${file}) is damaged and could not be moved aside: ${e instanceof Error ? e.message : String(e)}. ` +
        'It was left as it is; start RulZ Studio again once it can be moved.'
    )
  }
}

export function loadState(file: string): Persisted {
  // no existsSync first: it says "missing" for a file it is not allowed to look at, and only ENOENT means missing
  const text = readJobsFile(file)
  if (text === null) return emptyState()
  try {
    const raw = JSON.parse(text) as Partial<Persisted>
    if (!raw || !Array.isArray(raw.jobs)) throw new Error('no jobs list')
    const rental = rentalOf(raw.rental)
    const jobs = raw.jobs.filter((j) => j && typeof j.id === 'string' && typeof j.state === 'string' && j.settings)
    return {
      version: 1,
      jobs,
      speeds: raw.speeds && typeof raw.speeds === 'object' ? raw.speeds : {},
      built: raw.built && typeof raw.built === 'object' ? raw.built : {},
      unconfirmed: Array.isArray(raw.unconfirmed) ? raw.unconfirmed.filter((x) => typeof x === 'string') : [],
      stops: Array.isArray(raw.stops)
        ? raw.stops.filter(validStop).map((st) => ({
            ...st,
            since: 0,
            notBefore: typeof st.notBefore === 'number' ? st.notBefore : undefined
          }))
        : [],
      reserve: Array.isArray(raw.reserve)
        ? raw.reserve.filter(
            (x: unknown): x is PersistedReserve =>
              !!x && typeof (x as PersistedReserve).jobId === 'string' && Number.isFinite((x as PersistedReserve).gib)
          )
        : [],
      ...(Array.isArray(raw.exclusive) ? { exclusive: raw.exclusive.filter((x) => typeof x === 'string') } : {}),
      ...(rental ? { rental } : {})
    }
  } catch {
    // keep the unreadable file for a look, and start empty
    setAside(file)
    return emptyState()
  }
}

/** Temp file + rename, so a crash never leaves half a file. */
export function saveState(file: string, state: Persisted): void {
  mkdirSync(dirname(file), { recursive: true })
  const tmp = `${file}.tmp`
  for (let attempt = 0; ; attempt++) {
    try {
      writeFileSync(tmp, JSON.stringify(state))
      renameSync(tmp, file)
      return
    } catch (e) {
      rmSync(tmp, { force: true })
      // Windows can refuse a rename for a moment while a virus scanner holds the file
      if (attempt >= 2) throw e
    }
  }
}
