// The vast.ai calls of the Rentals page: list every instance, read the credit, show one, destroy one. A port of the LLM Suite's
// apps/rulz-llm-suite/src/main/remote/vastApi.ts, with the stricter list of the Trainer's rulz_market.py.
//
// What nothing here ever does: keep or log a key (it is an argument of each call), pass on a raw answer or vast.ai's
// own message (every error is one of the fixed sentences below), read an instance's environment, ssh or ip fields, or
// send a destroy twice. Fetch and timers are given by the caller; there is no default for either.

import { createHash } from 'node:crypto'

const BASE = 'https://console.vast.ai/api'
const USER_AGENT = 'rulz-ai-tools-suite'
const BACKOFF_SECONDS = [1, 2, 4, 8]
export const VAST_TIMEOUT_MS = 20_000
const PAGE_SIZE = 25
const MAX_PAGES = 200

export interface VastResponse {
  status: number
  text(): Promise<string>
}
export interface VastRequest {
  method: 'GET' | 'DELETE'
  headers: Record<string, string>
  /** A redirect could carry the key to another host. */
  redirect: 'error'
  /** An answer kept by an HTTP cache says nothing about what is rented now. */
  cache: 'no-store'
  signal: AbortSignal
}
export type VastFetch = (url: string, init: VastRequest) => Promise<VastResponse>

export interface Timers {
  set(fn: () => void, ms: number): unknown
  clear(handle: unknown): void
}

/** One instance: the only fields taken from a vast.ai row. */
export interface VastInstance {
  id: number
  /** 0 = not reported. */
  machineId: number
  /** For the window: one line, trimmed and cut. */
  label: string
  /** A hash of the label exactly as vast.ai sent it, to tell one label from another. Never leaves the main process. */
  labelHash: string
  /** actual_status in lower case, or 'unknown'. */
  status: string
  billing: boolean
  gpuName: string
  numGpus: number
  /** null = not reported. */
  dollarsPerHour: number | null
  storagePerHour: number | null
  /** Epoch ms. */
  startedAt: number | null
  /** 0 to 100; null = not reported. */
  gpuUtil: number | null
}

export type VastErrorKind = 'auth' | 'rate' | 'no' | 'server' | 'network' | 'timeout' | 'unreadable'

export const VAST_TEXT: Record<VastErrorKind, string> = {
  auth: 'vast.ai refused the API key.',
  rate: 'vast.ai says there are too many requests right now. Try again in a minute.',
  no: 'vast.ai refused the request.',
  server: 'vast.ai had an error.',
  network: 'Could not reach vast.ai.',
  timeout: 'vast.ai did not answer in time.',
  unreadable: 'vast.ai sent an answer the launcher could not read.'
}

/** Its text is always the fixed sentence of its kind. */
export class VastApiError extends Error {
  constructor(readonly kind: VastErrorKind) {
    super(VAST_TEXT[kind])
    this.name = 'VastApiError'
  }
}

/** What vast.ai made of the one DELETE. */
export type DestroyReply =
  | { kind: 'accepted' }
  /** It certainly did not act on it. */
  | { kind: 'refused'; reason: 'auth' | 'rate' | 'no' }
  /** 404: it knows no such instance (any more). */
  | { kind: 'gone' }
  /** No answer, or none that says: it may have been destroyed. */
  | { kind: 'unknown' }

export interface RentalsApi {
  /** Every instance of the account; throws unless all of it was read. */
  list(key: string): Promise<VastInstance[]>
  /** The account's credit in dollars; null when the answer does not say. Throws as `list` does. */
  credit(key: string): Promise<number | null>
  /** One instance; null only when vast.ai itself answered 404. Throws for an answer that could not be read. */
  show(key: string, id: number): Promise<VastInstance | null>
  /** Exactly one DELETE, never repeated. Never throws. */
  destroy(key: string, id: number): Promise<DestroyReply>
}

// ---------- reading a row ----------

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)

function num(v: unknown): number | null {
  if (typeof v === 'number') return Number.isFinite(v) ? v : null
  if (typeof v === 'string' && v.trim() !== '') {
    const n = Number(v)
    return Number.isFinite(n) ? n : null
  }
  return null
}
const notNegative = (v: unknown): number | null => {
  const n = num(v)
  return n !== null && n >= 0 ? n : null
}
const posInt = (v: unknown): number | null => {
  const n = num(v)
  return n !== null && Number.isSafeInteger(n) && n > 0 ? n : null
}
/** One line of plain text: control and invisible formatting characters become spaces. */
const str = (v: unknown, max: number): string => (typeof v === 'string' ? v.replace(/\p{C}+/gu, ' ').trim().slice(0, max) : '')

/** (JSON keeps every difference: spaces, control characters, length, and a text from no text.) */
export const labelHash = (label: unknown): string => createHash('sha256').update(JSON.stringify(label ?? null)).digest('hex')

/** actual_status values of an instance on its way to running (rulz_market.py, _ON_THE_WAY). */
const ON_THE_WAY = new Set(['loading', 'created', 'scheduling', 'connecting', ''])

/** The fields above of a vast.ai row, or null when it has no readable id. Nothing else of the row is looked at. */
export function parseInstance(raw: unknown): VastInstance | null {
  if (!isObject(raw)) return null
  const id = posInt(raw.id)
  if (id === null) return null
  const actual = str(raw.actual_status, 40).toLowerCase()
  const intended = str(raw.intended_status, 40).toLowerCase()
  const disk = notNegative(raw.disk_space) ?? 0
  // storage_total_cost is per hour for the whole disk; storage_cost is $/GB/month.
  const total = notNegative(raw.storage_total_cost)
  const perGbMonth = notNegative(raw.storage_cost)
  const start = num(raw.start_date)
  // (the vastai CLI takes a use below 0 as not reported: as 0 it would count as idle)
  const util = notNegative(raw.gpu_util)
  return {
    id,
    machineId: posInt(raw.machine_id) ?? 0,
    label: str(raw.label, 120),
    labelHash: labelHash(raw.label),
    status: actual || 'unknown',
    billing: actual === 'running' || (intended === 'running' && ON_THE_WAY.has(actual)),
    gpuName: str(raw.gpu_name, 80),
    numGpus: posInt(raw.num_gpus) ?? 1,
    dollarsPerHour: notNegative(raw.dph_total),
    storagePerHour: total ?? (perGbMonth !== null && disk > 0 ? (perGbMonth * disk) / 730 : null),
    startedAt: start !== null && start > 0 ? Math.round(start * 1000) : null,
    gpuUtil: util === null ? null : Math.min(100, util)
  }
}

// ---------- the client ----------

interface Reply {
  status: number
  /** undefined = not JSON. */
  json: unknown
}

export class VastApi implements RentalsApi {
  constructor(private readonly deps: { fetch: VastFetch; timers: Timers }) {}

  /** One request, sent once. Throws 'network' or 'timeout' only; any status is an answer. */
  private async send(method: 'GET' | 'DELETE', path: string, key: string): Promise<Reply> {
    const { fetch, timers } = this.deps
    const abort = new AbortController()
    let timer: unknown
    // (covers the body too: an answer whose text never ends is no answer)
    const timeout = new Promise<never>((_, reject) => {
      timer = timers.set(() => {
        reject(new VastApiError('timeout'))
        abort.abort()
      }, VAST_TIMEOUT_MS)
    })
    const request = async (): Promise<{ status: number; text: string }> => {
      const res = await fetch(`${BASE}${path}`, {
        method,
        headers: { Authorization: `Bearer ${key}`, Accept: 'application/json', 'User-Agent': USER_AGENT },
        redirect: 'error',
        cache: 'no-store',
        signal: abort.signal
      })
      return { status: res.status, text: await res.text() }
    }
    let answer: { status: number; text: string }
    try {
      answer = await Promise.race([request(), timeout])
    } catch (e) {
      // (a fetch error can quote the request: only its kind goes on)
      throw e instanceof VastApiError ? e : new VastApiError('network')
    } finally {
      timers.clear(timer)
    }
    let json: unknown
    try {
      json = JSON.parse(answer.text)
    } catch {
      json = undefined
    }
    return { status: answer.status, json }
  }

  /** A read: repeated after a wait on 429 only. */
  private async read(path: string, key: string): Promise<Reply> {
    for (let attempt = 0; ; attempt++) {
      const r = await this.send('GET', path, key)
      const wait = BACKOFF_SECONDS[attempt]
      if (r.status !== 429 || wait === undefined) return r
      await new Promise<void>((resolve) => void this.deps.timers.set(resolve, wait * 1000))
    }
  }

  /** The JSON object of a 2xx answer; throws for everything else. */
  private objectOf(r: Reply): Record<string, unknown> {
    if (r.status === 429) throw new VastApiError('rate')
    if (r.status === 401 || r.status === 403) throw new VastApiError('auth')
    if (r.status >= 500) throw new VastApiError('server')
    if (r.status >= 400) throw new VastApiError('no')
    if (r.status < 200 || r.status >= 300 || !isObject(r.json) || r.json.success === false) throw new VastApiError('unreadable')
    return r.json
  }

  async list(key: string): Promise<VastInstance[]> {
    const all = new Map<number, VastInstance>()
    const seen = new Set<string>()
    let token = ''
    let rows = 0
    /** vast.ai's own count, from the pages that give one. */
    let total: number | null = null
    for (let page = 0; page < MAX_PAGES; page++) {
      const after = token ? `&after_token=${encodeURIComponent(token)}` : ''
      const json = this.objectOf(await this.read(`/v1/instances/?limit=${PAGE_SIZE}${after}`, key))
      if (!Array.isArray(json.instances)) throw new VastApiError('unreadable')
      const next = json.next_token
      const last = next === undefined || next === null || next === ''
      if (json.total_instances !== undefined && json.total_instances !== null) {
        const said = num(json.total_instances)
        // (instances that came or went between two pages: the pages are not one list)
        if (said === null || (total !== null && said !== total)) throw new VastApiError('unreadable')
        total = said
      }
      // An empty page is a part that is missing, unless it is the only one (an account without instances) or the last
      // one after as many rows as vast.ai counts (the rows ended exactly at a page).
      if (!json.instances.length && (!last || (page > 0 && total !== rows))) throw new VastApiError('unreadable')
      rows += json.instances.length
      for (const row of json.instances) {
        const inst = parseInstance(row)
        // It might be an instance that bills: a list without it would not be all of them.
        if (!inst) throw new VastApiError('unreadable')
        // The same one twice: the pages moved while they were read, so another may have slipped through between them.
        if (all.has(inst.id)) throw new VastApiError('unreadable')
        all.set(inst.id, inst)
      }
      if (last) {
        if (total !== null && total !== rows) throw new VastApiError('unreadable')
        return [...all.values()]
      }
      if (typeof next !== 'string' || seen.has(next)) throw new VastApiError('unreadable')
      seen.add(next)
      token = next
    }
    throw new VastApiError('unreadable')
  }

  /** The answer also holds the name, e-mail and billing address of the account: only the two amounts are touched. */
  async credit(key: string): Promise<number | null> {
    const json = this.objectOf(await this.read('/v0/users/current/', key))
    const credit = num(json.credit)
    const balance = num(json.balance)
    // The formula of the AI Trainer: a positive balance is money on top of the credit.
    if (balance !== null && balance > 0) return (credit ?? 0) + balance
    return credit
  }

  async show(key: string, id: number): Promise<VastInstance | null> {
    const r = await this.read(`/v0/instances/${checkedId(id)}/`, key)
    // A 404 that is not vast.ai's own JSON (a proxy's page, say) says nothing about the instance.
    if (r.status === 404) {
      if (isObject(r.json)) return null
      throw new VastApiError('unreadable')
    }
    const raw = this.objectOf(r).instances
    const inst = parseInstance(Array.isArray(raw) ? raw[0] : raw)
    if (!inst || inst.id !== id) throw new VastApiError('unreadable')
    return inst
  }

  async destroy(key: string, id: number): Promise<DestroyReply> {
    let r: Reply
    try {
      checkedId(id)
    } catch {
      return { kind: 'refused', reason: 'no' }
    }
    try {
      r = await this.send('DELETE', `/v0/instances/${id}/`, key)
    } catch {
      return { kind: 'unknown' }
    }
    if (r.status === 404) return { kind: 'gone' }
    if (r.status === 401 || r.status === 403) return { kind: 'refused', reason: 'auth' }
    if (r.status === 429) return { kind: 'refused', reason: 'rate' }
    if (!isObject(r.json)) return { kind: 'unknown' }
    if (r.status >= 400 && r.status < 500) return { kind: 'refused', reason: 'no' }
    if (r.status < 200 || r.status >= 300) return { kind: 'unknown' }
    if (r.json.success === false) return { kind: 'refused', reason: 'no' }
    return r.json.success === true ? { kind: 'accepted' } : { kind: 'unknown' }
  }
}

function checkedId(id: number): number {
  if (!Number.isSafeInteger(id) || id <= 0) throw new VastApiError('no')
  return id
}

// ---------- the stand-in for every run that is not the installed launcher ----------

/**
 * Rentals from a file instead of vast.ai, for a dev or test run: `readRows` gives its content (an array of rows as
 * vast.ai sends them), or anything else when there is none, which is then as a PC without a key. A destroy takes the
 * row away in memory only. No request of any kind.
 */
export function demoRentals(readRows: () => Promise<unknown>): { api: RentalsApi; readKey: () => Promise<string | null> } {
  const destroyed = new Set<number>()
  const load = async (): Promise<unknown[] | null> => {
    const rows = await readRows().catch(() => null)
    return Array.isArray(rows) ? rows : null
  }
  const list = async (): Promise<VastInstance[]> => {
    const out = ((await load()) ?? []).map(parseInstance)
    if (out.some((i) => !i)) throw new VastApiError('unreadable')
    return (out as VastInstance[]).filter((i) => !destroyed.has(i.id))
  }
  return {
    readKey: async () => ((await load()) ? 'demo' : null),
    api: {
      list,
      credit: async () => 12.4,
      show: async (_key, id) => (await list()).find((i) => i.id === id) ?? null,
      destroy: async (_key, id) => {
        destroyed.add(id)
        return { kind: 'accepted' }
      }
    }
  }
}
