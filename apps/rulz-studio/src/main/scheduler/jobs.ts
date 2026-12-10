// jobs.json: every job that has not been cleared, the speed table, and the graphs of jobs in flight.
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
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
}

function validStop(x: unknown): x is PersistedStop {
  const s = x as PersistedStop | null
  return !!s && typeof s.serverId === 'string' && typeof s.promptId === 'string' && typeof s.jobId === 'string' &&
    typeof s.gib === 'number' && Number.isFinite(s.gib)
}

export function emptyState(): Persisted {
  return { version: 1, jobs: [], speeds: {}, built: {} }
}

export function loadState(file: string): Persisted {
  if (!existsSync(file)) return emptyState()
  try {
    const raw = JSON.parse(readFileSync(file, 'utf8')) as Partial<Persisted>
    if (!raw || !Array.isArray(raw.jobs)) throw new Error('no jobs list')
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
        : []
    }
  } catch {
    // keep the unreadable file for a look, and start empty
    try {
      renameSync(file, `${file}.bad`)
    } catch {
      // ignore
    }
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
