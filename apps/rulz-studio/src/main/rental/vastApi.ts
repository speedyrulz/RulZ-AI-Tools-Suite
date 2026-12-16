// vast.ai REST client. Ported from apps/rulz-llm-suite/src/main/remote/vastApi.ts (last changed in f74a3056).
// Only the rent call is dangerous: it has no idempotency key, so it is sent at most once and its failures are split into
// "definitely refused" and "may have been accepted". Different from the source: the offer filter is Studio's own (one
// RTX 50 card with enough memory), offers carry every price a rental has, and the key is taken out of vast.ai's answers.
import {
  RENTAL_GPUS,
  RENTAL_MIN_CUDA,
  RENTAL_MIN_RAM_MB,
  RENTAL_MIN_VRAM_MIB,
  RENTAL_OFFER_SORTS,
  type MachineLists,
  type RentalOffer,
  type RentalOfferFilter,
  type RentalOfferSearch,
  type RentalOfferSort
} from '@shared/rental'
import { pinFavorites } from './ignoredMachines'
import type { SshRoute } from './ssh'

const BASE = 'https://console.vast.ai/api/v0'
const USER_AGENT = 'rulz-studio'
const BACKOFF_SECONDS = [1, 2, 4, 8]
const READ_TIMEOUT_MS = 20_000
const RENT_TIMEOUT_MS = 30_000
const PAGE_SIZE = 25
const MAX_PAGES = 200
/** vast.ai quotes storage per month; this is its hours in a month. */
const HOURS_PER_MONTH = 730
/** Anything shorter is no vast.ai key, and taking it out of an answer could damage the answer. */
const MIN_KEY_LENGTH = 8

export interface FetchResponse {
  status: number
  text(): Promise<string>
}
export type FetchLike = (url: string, init: { method: string; headers: Record<string, string>; body?: string; signal?: AbortSignal }) => Promise<FetchResponse>

export interface VastApiDeps {
  key: () => Promise<string | null>
  fetch?: FetchLike
  sleep?: (ms: number) => Promise<void>
  now?: () => number
  /** The ignored-machines list, read fresh at every search. Absent = nothing is ignored (tests); the app passes readMachines. */
  ignored?: () => Promise<MachineLists>
}

export type VastErrorKind = 'no-key' | 'auth' | 'rate' | 'client' | 'server' | 'network' | 'unreadable'

export class VastApiError extends Error {
  constructor(
    message: string,
    readonly kind: VastErrorKind,
    /** True when vast.ai certainly did not act on the request (so a rent was not made). */
    readonly definite: boolean,
    readonly status?: number
  ) {
    super(message)
    this.name = 'VastApiError'
  }
}

/** An instance of the account. Main process only: it holds the ssh address. */
export interface VastInstanceDetail {
  id: number
  /** The physical computer; 0 = not reported. */
  machineId: number
  hostId: number | null
  label: string
  /** vast's actual_status: running, loading, exited, offline, ... */
  status: string
  statusMessage: string
  gpuName: string
  numGpus: number
  gpuRamMiB: number
  dollarsPerHour: number
  /** What it costs while stopped (its disk); null = not reported. */
  storageDollarsPerHour: number | null
  /** Price of a GB received / sent by the instance; null = not reported. */
  downloadPerGb: number | null
  uploadPerGb: number | null
  diskGb: number
  /** Epoch ms; null = not reported. */
  startedAt: number | null
  image: string
  /** vast's intended_status (running, stopped, ...), '' = not reported. */
  intended: string
  routes: SshRoute[]
}

/** What the rental manager needs of the client; tests pass a fake. */
export interface VastApiClient {
  /** Offers of the filter, minus those on ignored machines (returned separately in `hidden`). */
  searchOffers(filter: RentalOfferFilter): Promise<RentalOfferSearch>
  /** One offer as it is now; null = gone, or no longer inside the filter. Throws for an offer on an ignored machine. */
  findOffer(id: number, filter: RentalOfferFilter): Promise<RentalOffer | null>
  rent(req: { offerId: number; image: string; diskGb: number; label: string; onstart: string }): Promise<{ contractId: number }>
  showInstance(id: number): Promise<VastInstanceDetail | null>
  listInstances(): Promise<VastInstanceDetail[]>
  startInstance(id: number): Promise<void>
  stopInstance(id: number): Promise<void>
  destroyInstance(id: number): Promise<void>
  sshKeys(): Promise<string[]>
  addSshKey(publicKey: string): Promise<void>
  currentUser(): Promise<{ credit: number | null }>
}

// ---------- validation helpers ----------

export function num(v: unknown): number | null {
  if (typeof v === 'number') return Number.isFinite(v) ? v : null
  if (typeof v === 'string' && v.trim() !== '') {
    const n = Number(v)
    return Number.isFinite(n) ? n : null
  }
  return null
}
const clamp = (n: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, n))
const str = (v: unknown, max = 200): string => (typeof v === 'string' ? v.trim().slice(0, max) : '')
const posInt = (v: unknown): number | null => {
  const n = num(v)
  return n !== null && Number.isSafeInteger(n) && n > 0 ? n : null
}
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)

const isRentalGpu = (v: unknown): v is RentalOfferFilter['gpus'][number] => RENTAL_GPUS.some((g) => g === v)

/** An offer filter from the window with every value forced into a sane range. */
export function cleanOfferFilter(raw: unknown): RentalOfferFilter {
  const r = isObject(raw) ? raw : {}
  const n = (v: unknown, d: number, lo: number, hi: number): number => clamp(num(v) ?? d, lo, hi)
  const maxDph = r.maxDollarsPerHour === null ? null : num(r.maxDollarsPerHour)
  return {
    diskGb: Math.round(n(r.diskGb, 130, 10, 4000)),
    gpus: Array.isArray(r.gpus) ? [...new Set(r.gpus.filter(isRentalGpu))] : [],
    maxDollarsPerHour: maxDph === null ? null : clamp(maxDph, 0.01, 100),
    minReliability: n(r.minReliability, 0.98, 0, 1),
    minInetDownMbps: n(r.minInetDownMbps, 500, 0, 100_000),
    sort: RENTAL_OFFER_SORTS.find((s) => s === r.sort) ?? 'price'
  }
}

const SEARCH_ORDER: Record<RentalOfferSort, [string, 'asc' | 'desc']> = {
  price: ['dph_total', 'asc'],
  value: ['dlperf_per_dphtotal', 'desc'],
  reliability: ['reliability', 'desc'],
  down: ['inet_down', 'desc']
}

const wantedGpus = (f: RentalOfferFilter): readonly string[] => (f.gpus.length ? f.gpus : RENTAL_GPUS)

export function offerSearchBody(filter: RentalOfferFilter): Record<string, unknown> {
  const f = cleanOfferFilter(filter)
  const body: Record<string, unknown> = {
    limit: 64,
    type: 'ondemand',
    order: [SEARCH_ORDER[f.sort]],
    allocated_storage: f.diskGb,
    rentable: { eq: true },
    rented: { eq: false },
    verified: { eq: true },
    cpu_arch: { eq: 'amd64' },
    num_gpus: { eq: 1 },
    gpu_name: { in: [...wantedGpus(f)] },
    gpu_ram: { gte: RENTAL_MIN_VRAM_MIB },
    cuda_max_good: { gte: RENTAL_MIN_CUDA },
    // The whole machine's memory: a safe lower bound. This rental's share of it is checked on the answer.
    cpu_ram: { gte: RENTAL_MIN_RAM_MB },
    reliability: { gte: f.minReliability },
    inet_down: { gte: f.minInetDownMbps },
    disk_space: { gte: f.diskGb }
  }
  if (f.maxDollarsPerHour !== null) body.dph_total = { lte: f.maxDollarsPerHour }
  return body
}

const notNegative = (v: unknown): number | null => {
  const n = num(v)
  return n !== null && n >= 0 ? n : null
}

/** $/hour of a disk: storage_total_cost is already that for the whole disk, storage_cost is $/GB/month. */
function storagePerHour(raw: Record<string, unknown>, diskGb: number): number | null {
  const total = notNegative(raw.storage_total_cost)
  if (total !== null) return total
  const perGbMonth = notNegative(raw.storage_cost)
  return perGbMonth !== null && diskGb > 0 ? (perGbMonth * diskGb) / HOURS_PER_MONTH : null
}

/** `diskGb` is the disk size the search asked for: the storage price belongs to it. */
export function parseOffer(raw: unknown, diskGb: number): RentalOffer | null {
  if (!isObject(raw)) return null
  const id = posInt(raw.id)
  const dph = num(raw.dph_total)
  const gpuRam = num(raw.gpu_ram)
  // Only offers of exactly one card: anything else is not what was asked for.
  if (id === null || dph === null || dph < 0 || posInt(raw.num_gpus) !== 1 || gpuRam === null || gpuRam <= 0) return null
  const dur = num(raw.duration)
  const rel = num(raw.reliability2 ?? raw.reliability)
  const hostRam = Math.max(0, num(raw.cpu_ram) ?? 0)
  // cpu_ram is the whole machine's; a rental of one card of four gets its share of it. Not reported = the whole.
  const share = num(raw.gpu_frac)
  return {
    id,
    machineId: posInt(raw.machine_id) ?? 0,
    hostId: posInt(raw.host_id),
    gpuName: str(raw.gpu_name, 80),
    gpuRamMiB: gpuRam,
    cpuCores: Math.max(0, num(raw.cpu_cores_effective ?? raw.cpu_cores) ?? 0),
    ramMB: share !== null && share > 0 && share < 1 ? hostRam * share : hostRam,
    hostRamMB: hostRam,
    dollarsPerHour: dph,
    storageDollarsPerHour: storagePerHour(raw, diskGb),
    dlperf: notNegative(raw.dlperf),
    reliability: rel === null ? 0 : clamp(rel, 0, 1),
    inetDownMbps: Math.max(0, num(raw.inet_down) ?? 0),
    inetUpMbps: Math.max(0, num(raw.inet_up) ?? 0),
    downloadPerGb: notNegative(raw.inet_down_cost),
    uploadPerGb: notNegative(raw.inet_up_cost),
    cudaVersion: Math.max(0, num(raw.cuda_max_good) ?? 0),
    geolocation: str(raw.geolocation, 80),
    maxDays: dur !== null && dur > 0 ? dur / 86400 : null
  }
}

/** The hard requirements, checked again on the answer: a filter vast.ai ignored must not lead to a wrong rental. */
export function offerFits(o: RentalOffer, filter: RentalOfferFilter): boolean {
  return (
    wantedGpus(filter).includes(o.gpuName) &&
    o.gpuRamMiB >= RENTAL_MIN_VRAM_MIB &&
    o.ramMB >= RENTAL_MIN_RAM_MB &&
    o.cudaVersion >= RENTAL_MIN_CUDA &&
    (filter.maxDollarsPerHour === null || o.dollarsPerHour <= filter.maxDollarsPerHour)
  )
}

const HOST_RE = /^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$/
const validPort = (n: number | null): n is number => n !== null && Number.isInteger(n) && n >= 1 && n <= 65535

/** Direct port first, then vast's proxy. The array-of-int form of `ports` means no direct route. */
export function parseRoutes(raw: Record<string, unknown>): SshRoute[] {
  const routes: SshRoute[] = []
  const ip = str(raw.public_ipaddr, 100)
  const ports = raw.ports
  if (ip && HOST_RE.test(ip) && isObject(ports)) {
    const list = ports['22/tcp']
    const first = Array.isArray(list) ? list.find((p) => isObject(p) && validPort(num(p.HostPort))) : null
    if (isObject(first)) routes.push({ route: 'direct', host: ip, port: num(first.HostPort) as number })
  }
  const host = str(raw.ssh_host, 253)
  const port = num(raw.ssh_port)
  if (host && HOST_RE.test(host) && validPort(port)) routes.push({ route: 'proxy', host, port })
  return routes
}

export function parseInstance(raw: unknown): VastInstanceDetail | null {
  if (!isObject(raw)) return null
  const id = posInt(raw.id)
  if (id === null) return null
  const disk = Math.max(0, num(raw.disk_space) ?? 0)
  const start = num(raw.start_date)
  const dph = num(raw.dph_total)
  return {
    id,
    machineId: posInt(raw.machine_id) ?? 0,
    hostId: posInt(raw.host_id),
    label: str(raw.label, 120),
    status: str(raw.actual_status, 40).toLowerCase() || 'unknown',
    statusMessage: str(raw.status_msg, 400),
    gpuName: str(raw.gpu_name, 80),
    numGpus: Math.max(1, num(raw.num_gpus) ?? 1),
    gpuRamMiB: Math.max(0, num(raw.gpu_ram) ?? 0),
    dollarsPerHour: dph !== null && dph >= 0 ? dph : 0,
    storageDollarsPerHour: storagePerHour(raw, disk),
    downloadPerGb: notNegative(raw.inet_down_cost),
    uploadPerGb: notNegative(raw.inet_up_cost),
    diskGb: disk,
    startedAt: start !== null && start > 0 ? Math.round(start * 1000) : null,
    image: str(raw.image_uuid ?? raw.image, 200),
    intended: str(raw.intended_status, 40).toLowerCase(),
    routes: parseRoutes(raw)
  }
}

function messageOf(body: unknown): string {
  if (!isObject(body)) return ''
  for (const k of ['msg', 'error', 'detail', 'message']) {
    const v = body[k]
    if (typeof v === 'string' && v.trim()) return v.trim().slice(0, 200)
  }
  return ''
}

// ---------- client ----------

export class VastApi implements VastApiClient {
  private readonly fetchFn: FetchLike
  private readonly sleep: (ms: number) => Promise<void>

  constructor(private readonly deps: VastApiDeps) {
    this.fetchFn = deps.fetch ?? ((url, init) => fetch(url, init) as unknown as Promise<FetchResponse>)
    this.sleep = deps.sleep ?? ((ms) => new Promise((r) => setTimeout(r, ms)))
  }

  private async call(
    method: string,
    url: string,
    body: unknown,
    opts: { retry429: boolean; timeoutMs?: number }
  ): Promise<{ status: number; json: unknown; parsed: boolean }> {
    const key = await this.deps.key()
    if (!key) throw new VastApiError('Add your vast.ai API key first.', 'no-key', true)
    const headers: Record<string, string> = { Authorization: `Bearer ${key}`, Accept: 'application/json', 'User-Agent': USER_AGENT }
    if (body !== undefined) headers['Content-Type'] = 'application/json'
    for (let attempt = 0; ; attempt++) {
      let status: number
      let text: string
      try {
        const res = await this.withTimeout(opts.timeoutMs ?? READ_TIMEOUT_MS, (signal) =>
          this.fetchFn(url, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal }).then(async (r) => ({ status: r.status, text: await r.text() }))
        )
        status = res.status
        text = res.text
      } catch (e) {
        const timedOut = (e as Error).message === 'timeout'
        throw new VastApiError(timedOut ? 'vast.ai did not answer in time.' : 'Could not reach vast.ai.', 'network', false)
      }
      // An answer that repeats the key must not carry it into an error sentence.
      if (key.length >= MIN_KEY_LENGTH) text = text.split(key).join('***')
      let json: unknown
      let parsed = false
      try {
        json = JSON.parse(text)
        parsed = true
      } catch {
        json = undefined
      }
      if (status === 429) {
        const wait = BACKOFF_SECONDS[attempt]
        if (opts.retry429 && wait !== undefined) {
          await this.sleep(wait * 1000)
          continue
        }
        throw new VastApiError('vast.ai says there are too many requests right now. Try again in a minute.', 'rate', true, 429)
      }
      if (status === 401 || status === 403) {
        throw new VastApiError('vast.ai refused the API key. Check it on the vast.ai page.', 'auth', true, status)
      }
      if (status >= 500) throw new VastApiError(`vast.ai had an error (${status}).`, 'server', false, status)
      if (status >= 400) {
        const msg = messageOf(json)
        throw new VastApiError(msg ? `vast.ai said no: ${msg}` : `vast.ai answered ${status}.`, 'client', parsed && isObject(json), status)
      }
      return { status, json, parsed }
    }
  }

  private async withTimeout<T>(ms: number, run: (signal: AbortSignal) => Promise<T>): Promise<T> {
    const ac = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        ac.abort()
        reject(new Error('timeout'))
      }, ms)
    })
    try {
      return await Promise.race([run(ac.signal), timeout])
    } finally {
      clearTimeout(timer)
    }
  }

  private readJson(r: { json: unknown; parsed: boolean }): unknown {
    if (!r.parsed) throw new VastApiError('vast.ai sent an answer the app could not read.', 'unreadable', false)
    return r.json
  }

  /** Every search goes through here, so every caller skips ignored machines. The list is read fresh each time. */
  async searchOffers(filter: RentalOfferFilter): Promise<RentalOfferSearch> {
    const all = await this.bundles(filter)
    const list = await this.machineLists()
    const ids = new Set(list.ignored.map((m) => m.machineId))
    const offers: RentalOffer[] = []
    const hidden: RentalOffer[] = []
    for (const o of all) (o.machineId > 0 && ids.has(o.machineId) ? hidden : offers).push(o)
    // Favorites that passed the filters go first; the order inside each group is the search's own.
    return { offers: pinFavorites(offers, new Set(list.favorites.map((m) => m.machineId))), hidden, ignoreError: list.error }
  }

  private async machineLists(): Promise<MachineLists> {
    try {
      return await (this.deps.ignored ?? (async () => ({ ignored: [], favorites: [], error: null })))()
    } catch (e) {
      return { ignored: [], favorites: [], error: `The vast.ai machine list could not be read: ${e instanceof Error ? e.message : String(e)}` }
    }
  }

  async findOffer(id: number, filter: RentalOfferFilter): Promise<RentalOffer | null> {
    // A repeated search is not enough: vast.ai leaves most matching offers out of it. Asked for by id it is returned; the
    // second try is for a selection that left it out anyway.
    for (let i = 0; i < 2; i++) {
      const found = (await this.bundles(filter, { ask_contract_id: { eq: id } })).find((o) => o.id === id)
      if (found) {
        const list = await this.machineLists()
        // An ignored machine is never rented, so a list that cannot be read stops the rent.
        if (list.error) throw new VastApiError(`It is not certain that this machine is not on your ignored list. ${list.error}`, 'client', true)
        if (found.machineId > 0 && list.ignored.some((m) => m.machineId === found.machineId)) {
          throw new VastApiError('Hidden: this machine is on your ignored list. Un-ignore it to rent it.', 'client', true)
        }
        return found
      }
    }
    return null
  }

  private async bundles(filter: RentalOfferFilter, extra: Record<string, unknown> = {}): Promise<RentalOffer[]> {
    const f = cleanOfferFilter(filter)
    const json = this.readJson(await this.call('POST', `${BASE}/bundles/`, { ...offerSearchBody(f), ...extra }, { retry429: true }))
    const raw = isObject(json) ? json.offers : json
    const list = Array.isArray(raw) ? raw : isObject(raw) ? [raw] : []
    const out: RentalOffer[] = []
    for (const r of list) {
      const o = parseOffer(r, f.diskGb)
      if (o && offerFits(o, f)) out.push(o)
    }
    return out
  }

  /** Sent at most once, whatever happens. A 429 here means refused: nothing was rented. */
  async rent(req: { offerId: number; image: string; diskGb: number; label: string; onstart: string }): Promise<{ contractId: number }> {
    const id = posInt(req.offerId)
    if (id === null) throw new VastApiError('That offer id is not valid.', 'client', true)
    const body = {
      image: req.image,
      disk: req.diskGb,
      label: req.label,
      runtype: 'ssh_direct',
      target_state: 'running',
      cancel_unavail: true,
      onstart: req.onstart,
      env: {}
    }
    const r = await this.call('PUT', `${BASE}/asks/${id}/`, body, { retry429: false, timeoutMs: RENT_TIMEOUT_MS })
    if (!r.parsed || !isObject(r.json)) throw new VastApiError('vast.ai answered the rent request with something unreadable.', 'unreadable', false)
    if (r.json.success === false) {
      throw new VastApiError(`vast.ai refused the rent: ${messageOf(r.json) || 'no reason given'}.`, 'client', true, r.status)
    }
    const contract = posInt(r.json.new_contract)
    if (r.json.success !== true || contract === null) {
      throw new VastApiError('vast.ai answered the rent request without a contract number.', 'unreadable', false)
    }
    return { contractId: contract }
  }

  async showInstance(id: number): Promise<VastInstanceDetail | null> {
    const n = posInt(id)
    if (n === null) throw new VastApiError('That instance id is not valid.', 'client', true)
    let r: { json: unknown; parsed: boolean }
    try {
      r = await this.call('GET', `${BASE}/instances/${n}/`, undefined, { retry429: true })
    } catch (e) {
      if (e instanceof VastApiError && e.status === 404) return null
      throw e
    }
    const json = this.readJson(r)
    const raw = isObject(json) ? json.instances : null
    const inst = parseInstance(Array.isArray(raw) ? raw[0] : raw)
    return inst && inst.id === n ? inst : null
  }

  /** Every instance of the account; throws unless every page and every entry was read: "there is none" must be certain,
   *  because a rental that is overlooked goes on costing money. */
  async listInstances(): Promise<VastInstanceDetail[]> {
    const base = BASE.replace('/api/v0', '/api/v1')
    const all = new Map<number, VastInstanceDetail>()
    let token = ''
    for (let page = 0; page < MAX_PAGES; page++) {
      const url = `${base}/instances/?limit=${PAGE_SIZE}${token ? `&after_token=${encodeURIComponent(token)}` : ''}`
      const json = this.readJson(await this.call('GET', url, undefined, { retry429: true }))
      const raw = Array.isArray(json) ? json : isObject(json) ? json.instances : null
      if (!Array.isArray(raw)) throw new VastApiError('vast.ai sent an instance list the app could not read.', 'unreadable', false)
      for (const r of raw) {
        const inst = parseInstance(r)
        if (!inst) throw new VastApiError('vast.ai sent an instance the app could not read.', 'unreadable', false)
        all.set(inst.id, inst)
      }
      const next = isObject(json) ? str(json.next_token, 4000) : ''
      if (!next) return [...all.values()]
      if (next === token) break
      token = next
    }
    throw new VastApiError('vast.ai kept sending more pages of instances; the list may be incomplete.', 'unreadable', false)
  }

  private async put(id: number, state: 'running' | 'stopped'): Promise<void> {
    const n = posInt(id)
    if (n === null) throw new VastApiError('That instance id is not valid.', 'client', true)
    const r = await this.call('PUT', `${BASE}/instances/${n}/`, { state }, { retry429: true })
    if (isObject(r.json) && r.json.success === false) throw new VastApiError(`vast.ai refused: ${messageOf(r.json) || 'no reason given'}.`, 'client', true)
  }
  startInstance(id: number): Promise<void> {
    return this.put(id, 'running')
  }
  stopInstance(id: number): Promise<void> {
    return this.put(id, 'stopped')
  }
  async destroyInstance(id: number): Promise<void> {
    const n = posInt(id)
    if (n === null) throw new VastApiError('That instance id is not valid.', 'client', true)
    const r = await this.call('DELETE', `${BASE}/instances/${n}/`, undefined, { retry429: true })
    if (isObject(r.json) && r.json.success === false) throw new VastApiError(`vast.ai refused: ${messageOf(r.json) || 'no reason given'}.`, 'client', true)
  }

  async sshKeys(): Promise<string[]> {
    const json = this.readJson(await this.call('GET', `${BASE}/ssh/`, undefined, { retry429: true }))
    const raw = Array.isArray(json) ? json : isObject(json) ? (json.keys ?? json.ssh_keys) : null
    if (!Array.isArray(raw)) throw new VastApiError('vast.ai sent a key list the app could not read.', 'unreadable', false)
    const out: string[] = []
    for (const k of raw) {
      const v = typeof k === 'string' ? k : isObject(k) ? (k.key ?? k.public_key) : null
      if (typeof v === 'string' && v.trim()) out.push(v.trim())
    }
    return out
  }

  async addSshKey(publicKey: string): Promise<void> {
    await this.call('POST', `${BASE}/ssh/`, { ssh_key: publicKey.trim() }, { retry429: true })
  }

  async currentUser(): Promise<{ credit: number | null }> {
    const json = this.readJson(await this.call('GET', `${BASE}/users/current/`, undefined, { retry429: true }))
    if (!isObject(json)) return { credit: null }
    const c = num(json.credit ?? json.balance)
    return { credit: c }
  }
}
