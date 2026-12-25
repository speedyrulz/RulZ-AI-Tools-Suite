import { createHmac, randomBytes } from 'node:crypto'
import { join } from 'node:path'
import { obj, type Obj } from '@shared/flow/contract'
import { NO_ANSWER } from '@shared/flow/rentals'
import { createKeyStores } from '../main/keys'
import { readJson, type Disk } from './files'

// What the runner may ask vast.ai: which machines there are. Nothing else is in this file on purpose: the method is
// always GET, and the only two addresses are the list and one machine. Renting, stopping and deleting belong to the app
// that rents (docs/job-contract.md). A test keeps the client of the Rentals page, which can delete, out of the runner.
//
// The API key is read anew for each question and kept nowhere. It is in no error, log, event or run folder: every error
// is one of the fixed sentences below.

const BASE = 'https://console.vast.ai/api'
const PAGE_SIZE = 25
const MAX_PAGES = 200
const TIMEOUT_MS = 20_000
const SEEN_MAX = 500

export interface VastMachine {
  id: number
  label: string
  /** As vast.ai says it, in lower case. */
  status: string
  /** It costs its full price, or will in a moment. Null: what vast.ai says of it does not tell. */
  billing: boolean | null
  gpu: string
  /** With the disk in it; null when it is not said. */
  pricePerHour: number | null
  diskPerDay: number | null
}

/** The runner's eyes at vast.ai. None of these ever throws. */
export interface VastEyes {
  /** Every machine of the account, or why that is not known. */
  list(): Promise<{ ok: VastMachine[] } | { error: string }>
  /**
   * vast.ai itself says that it knows no such machine: a 404, or an answer with nothing in it. Null when it gave no answer
   * that counts. It proves something only together with two whole lists without the machine.
   */
  gone(instance: number): Promise<boolean | null>
  /** The key that is used now has seen this machine in a list. Another key would never list it, which proves nothing. */
  seen(instance: number): boolean
}

export type Get = (url: string, init: { method: 'GET'; headers: Record<string, string>; redirect: 'error'; cache: 'no-store'; signal: AbortSignal }) => Promise<{
  status: number
  text(): Promise<string>
}>

export interface VastListDeps {
  get: Get
  readKey(): Promise<string | null>
  /** Where it is noted which key saw which machine: in the launcher's own data, never in a run folder. */
  file: string
  disk: Pick<Disk, 'writeJson' | 'mkdir'>
  wait?(ms: number): Promise<void>
  timeoutMs?: number
}

const NO_KEY = 'There is no vast.ai API key on this PC.'
const REFUSED = 'vast.ai refused the API key.'
const UNREADABLE = 'vast.ai sent an answer that could not be read whole.'

/** Its text is always one of the sentences above. */
class Unknown extends Error {}

const num = (v: unknown): number | null => {
  const n = typeof v === 'number' ? v : typeof v === 'string' && v.trim() !== '' ? Number(v) : NaN
  return Number.isFinite(n) && n >= 0 ? n : null
}
const line = (v: unknown, max: number): string => (typeof v === 'string' ? v.replace(/\p{C}+/gu, ' ').trim().slice(0, max) : '')
const ON_THE_WAY = ['loading', 'created', 'scheduling', 'connecting', '']
/** Only these are known to cost nothing but the disk (as in vastmodel.py), and only while vast.ai does not mean to run it. */
const RESTS = ['exited', 'stopped', 'offline', 'inactive']

/** The fields above of one row; null when it has no id. Nothing else of the row is looked at. */
export function machineOf(row: unknown): VastMachine | null {
  if (!obj(row)) return null
  const id = num(row.id)
  if (id === null || !Number.isSafeInteger(id) || id === 0) return null
  const actual = line(row.actual_status, 40).toLowerCase()
  const intended = line(row.intended_status, 40).toLowerCase()
  const disk = num(row.storage_total_cost)
  return {
    id,
    label: line(row.label, 120),
    status: actual || 'unknown',
    billing: actual === 'running' || (intended === 'running' && ON_THE_WAY.includes(actual)) ? true : RESTS.includes(actual) && intended !== 'running' ? false : null,
    gpu: line(row.gpu_name, 60),
    pricePerHour: num(row.dph_total),
    // (storage_total_cost is per hour for the whole disk)
    diskPerDay: disk === null ? null : disk * 24
  }
}

export class VastList implements VastEyes {
  constructor(private readonly d: VastListDeps) {}

  private async key(): Promise<string> {
    const key = await this.d.readKey().catch(() => null)
    if (!key) throw new Unknown(NO_KEY)
    return key
  }

  private async get(path: string, key: string): Promise<{ status: number; json: unknown }> {
    const wait = this.d.wait ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms)))
    for (let n = 0; ; n++) {
      const abort = new AbortController()
      let timer: ReturnType<typeof setTimeout> | undefined
      let r: { status: number; text: string }
      try {
        const asked = (async () => {
          const a = await this.d.get(`${BASE}${path}`, {
            method: 'GET', headers: { Authorization: `Bearer ${key}`, Accept: 'application/json', 'User-Agent': 'rulz-ai-tools-suite' },
            // (a redirect could carry the key to another host)
            redirect: 'error', cache: 'no-store', signal: abort.signal
          })
          return { status: a.status, text: await a.text() }
        })()
        r = await Promise.race([
          asked,
          new Promise<never>((_, no) => {
            timer = setTimeout(() => {
              no(new Unknown(NO_ANSWER))
              abort.abort()
            }, this.d.timeoutMs ?? TIMEOUT_MS)
          })
        ])
      } catch {
        // (an error of fetch can quote the request)
        throw new Unknown(NO_ANSWER)
      } finally {
        clearTimeout(timer)
      }
      if (r.status === 429 && n < 3) {
        await wait(1000 * 2 ** n)
        continue
      }
      try {
        return { status: r.status, json: JSON.parse(r.text) as unknown }
      } catch {
        return { status: r.status, json: undefined }
      }
    }
  }

  private static answer(r: { status: number; json: unknown }): Obj {
    if (r.status === 401 || r.status === 403) throw new Unknown(REFUSED)
    if (r.status === 429 || r.status >= 500) throw new Unknown(NO_ANSWER)
    if (r.status < 200 || r.status >= 300 || !obj(r.json) || r.json.success === false) throw new Unknown(UNREADABLE)
    return r.json
  }

  /** All pages, or an error: half a list looks like machines that are gone. The rules are those of src/main/vastApi.ts. */
  private async all(key: string): Promise<VastMachine[]> {
    const all = new Map<number, VastMachine>()
    const tokens = new Set<string>()
    let after = ''
    let total: number | null = null
    let rows = 0
    for (let page = 0; page < MAX_PAGES; page++) {
      const json = VastList.answer(await this.get(`/v1/instances/?limit=${PAGE_SIZE}${after ? `&after_token=${encodeURIComponent(after)}` : ''}`, key))
      if (!Array.isArray(json.instances)) throw new Unknown(UNREADABLE)
      const next = json.next_token ?? ''
      const last = next === ''
      if (json.total_instances !== undefined && json.total_instances !== null) {
        const said = num(json.total_instances)
        if (said === null || (total !== null && said !== total)) throw new Unknown(UNREADABLE)
        total = said
      }
      if (!json.instances.length && (!last || (page > 0 && total !== rows))) throw new Unknown(UNREADABLE)
      rows += json.instances.length
      for (const row of json.instances as unknown[]) {
        const m = machineOf(row)
        // (one that cannot be read may be the one that costs money; the same one twice: another may have slipped through)
        if (!m || all.has(m.id)) throw new Unknown(UNREADABLE)
        all.set(m.id, m)
      }
      if (last) {
        if (total !== null && total !== rows) throw new Unknown(UNREADABLE)
        return [...all.values()]
      }
      if (typeof next !== 'string' || tokens.has(next)) throw new Unknown(UNREADABLE)
      tokens.add(next)
      after = next
    }
    throw new Unknown(UNREADABLE)
  }

  async list(): Promise<{ ok: VastMachine[] } | { error: string }> {
    try {
      const key = await this.key()
      const ok = await this.all(key)
      this.lastKey = key
      this.note(key, ok.map((m) => m.id))
      return { ok }
    } catch (e) {
      return { error: e instanceof Unknown ? e.message : UNREADABLE }
    }
  }

  async gone(instance: number): Promise<boolean | null> {
    if (!Number.isSafeInteger(instance) || instance <= 0) return null
    try {
      const r = await this.get(`/v0/instances/${instance}/`, await this.key())
      // (a 404 that is not vast.ai's own JSON, a proxy's page for one, says nothing)
      if (r.status === 404) return obj(r.json) ? true : null
      const { instances } = VastList.answer(r)
      // (what the Trainer sees of a machine that was deleted)
      if (instances === null || (Array.isArray(instances) && !instances.length)) return true
      return instances === undefined ? null : false
    } catch {
      return null
    }
  }

  // ---------- which key saw which machine ----------

  /** The key of the last whole list, only in memory: `seen` is asked right after it. */
  private lastKey: string | null = null

  private read(): { salt: string; seen: Record<string, string> } {
    try {
      const x = readJson(this.d.file, 1024 * 1024)
      if (obj(x) && x.version === 1 && typeof x.salt === 'string' && obj(x.seen)) {
        const seen = Object.entries(x.seen).filter((e): e is [string, string] => typeof e[1] === 'string')
        return { salt: x.salt, seen: Object.fromEntries(seen) }
      }
    } catch {
      // Damaged: then nothing was ever seen, which only makes the runner say less.
    }
    return { salt: randomBytes(16).toString('hex'), seen: {} }
  }

  private static mark(salt: string, key: string): string {
    return createHmac('sha256', salt).update(key).digest('hex').slice(0, 32)
  }

  private note(key: string, ids: number[]): void {
    const { salt, seen } = this.read()
    const mark = VastList.mark(salt, key)
    if (ids.every((id) => seen[id] === mark)) return
    for (const id of ids) seen[id] = mark
    // (ids only grow: the lowest are the oldest)
    const kept = Object.entries(seen).slice(-SEEN_MAX)
    try {
      this.d.disk.mkdir(join(this.d.file, '..'))
      this.d.disk.writeJson(this.d.file, { version: 1, salt, seen: Object.fromEntries(kept) })
    } catch {
      // Not noted: the next list tries again.
    }
  }

  seen(instance: number): boolean {
    const { salt, seen } = this.read()
    return this.lastKey !== null && Object.hasOwn(seen, String(instance)) && seen[instance] === VastList.mark(salt, this.lastKey)
  }
}

/** The real one, with the key the Trainer uses too (src/main/keys.ts reads it from the same places in the same order). */
export function realVast(userData: string, disk: Disk, home: string, env: NodeJS.ProcessEnv): VastEyes {
  const keys = createKeyStores({ home, env })
  return new VastList({ get: (url, init) => fetch(url, init), readKey: () => keys.readVast(), file: join(userData, 'flow', 'vast-seen.json'), disk })
}
