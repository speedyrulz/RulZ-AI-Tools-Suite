// The GPUs place (phase 6): the shapes of /api/v1/vast and /api/v1/fleet answers and the plain logic of the page (what
// is drawn greyed and why, the start key of a press, the destroy steps, the order of offers, the spend alerts).
// Contracts: docs/new-ui-contract-p6-vast.md, -fleet.md, -relay.md. No React in this file.

import { startError } from './runsModel'
import { gbText } from './format'

// ---------------------------------------------------------------- shapes

export type Mark = '' | 'favorite' | 'ignored'

export interface Intent {
  label: string
  state: 'sending' | 'checking' | 'unresolved' | string
  gpu_name: string
  num_gpus: number | null
  price: number | null
  disk: number | null
  created: number | null
  message: string
}

export interface FleetLine {
  state: string
  accept: boolean
  error: string | null
  age: number | null
  /** The run that could not start and paused the instance's own queue (since 5.37.0). */
  queue_stopped?: QueueStop | null
  run: null | { job: string; stage: string | null; step: number | null; total: number | null; running: boolean; eta: number | null }
  trainer: { version: string | null; commit: string | null }
  newer: null | { version: string | null; behind: number | null }
  updating: boolean
  update: null | Record<string, string | number | null>
  disk_free_gb: number | null
  disk_total_gb: number | null
}

export type InstanceAction = 'stop' | 'start' | 'destroy' | 'reboot' | 'update' | 'remove_from_fleet' | 'favorite' | 'ignore'

export interface VastInstance {
  id: number
  label: string
  status: string
  actual_status?: string
  intended_status?: string
  gpu_name: string
  num_gpus: number | null
  dph_total: number | null
  storage_per_hour?: number | null
  disk_gb?: number | null
  billing: boolean
  per_hour: number | null
  geolocation?: string
  ours: boolean
  is_rulz?: boolean
  machine_id: number | null
  host_id?: number | null
  up: boolean
  stopped: boolean
  on_account: boolean
  /** not on the account, and the account's list can be believed on that (a whole read made well after it joined the Fleet) */
  left_account?: boolean
  in_fleet: boolean
  fleet: FleetLine | null
  mark: Mark
  stopping: boolean
  send: null | { id: string; job: string; state: string }
  update_job: null | { state: 'going' | 'done' | 'failed'; message: string; started: number | null; ended: number | null }
  /** Drawn by this page for an instance just rented that vast.ai does not list yet. */
  placeholder?: boolean
  actions: Record<InstanceAction, boolean>
  local_only: string[]
}

export interface InstancesAnswer {
  available: boolean
  why?: string | null
  local: boolean
  key?: boolean
  read_at?: number | null
  error?: string | null
  fleet_error?: string | null
  machines_error?: string | null
  intents?: Intent[]
  instances: VastInstance[]
}

export interface Alert { id: number | null; text: string; at: number | null }

export interface AccountAnswer {
  available: boolean
  why?: string | null
  local: boolean
  key: boolean | null
  credit?: number | null
  hours_left?: number | null
  empty_at?: number | null
  burn?: Record<string, number | null>
  error?: string | null
  read_at?: number | null
  alerts?: Alert[]
  intents?: Intent[]
  traffic_note?: string
}

export interface SpendPeriod { name: string; days: number; estimated: number | null; billed: number | null }
export interface SpendInstance { id: number; label: string; gpu: string; estimated: number | null; billed: number | null; idle: number | null; stopped: number | null; training: number | null; idle_hours: number | null }
export interface SpendRun { key: string; job: string; instance: number | null; cost: number | null; start: number | null }
export interface SpendSettings { daily_budget: number; low_hours: number }
export interface SpendAnswer {
  periods: SpendPeriod[]
  instances: SpendInstance[]
  runs: SpendRun[]
  lines: string[]
  billed: boolean
  charges_error: string | null
  settings: SpendSettings
  alerts_note: string
}

export interface Fit { level: 'ok' | 'unknown' | 'no'; text: string }

export interface Offer {
  id: number
  machine_id: number | null
  host_id: number | null
  gpu_name: string
  num_gpus: number | null
  gpu_ram_gb: number | null
  gpu_total_ram_gb: number | null
  dph_total: number | null
  storage_dph: number | null
  min_bid: number | null
  dlperf: number | null
  tflops: number | null
  reliability: number | null
  inet_up: number | null
  inet_down: number | null
  cpu_cores: number | null
  cpu_ram_gb: number | null
  disk_bw: number | null
  geolocation: string
  country: string
  verified: boolean
  datacenter: boolean
  static_ip: boolean
  type: string
  rentable: boolean
  favorite: boolean
  disk_gb: number
  can_rent: boolean
  why_not: string
  fit: Fit | null
  recommended: boolean
  within_margin: boolean | null
}

export interface Needs { family: string; vram_gb: number | null; disk_gb: number | null; unknown: string | null; basis: string; block_swap: number | null }

export interface OffersAnswer {
  mode: 'fit' | 'all'
  total: number
  offset: number
  offers: Offer[]
  hidden: number
  not_fitting: number
  machines_error: string | null
  filters: Record<string, unknown>
  template: { key: string; name: string; current: boolean } | null
  margin: number
  needs: Needs | null
}

export interface FilterDef {
  key: string
  group: string
  label: string
  kind: 'range' | 'min' | 'switch' | 'choice' | 'multi' | 'text'
  unit: string
  lo: number | null
  hi: number | null
  step: number | null
  default: unknown
  hint: string
  options: [string, string][]
}

export interface FiltersAnswer {
  groups: string[]
  filters: FilterDef[]
  defaults: Record<string, unknown>
  saved: Record<string, unknown> | null
  template: string | null
  catalog: { gpus: string[]; countries: { code: string; name: string; region: string }[]; live: boolean }
}

export interface RentPreview {
  offer: Offer
  disk_gb: number
  price_per_hour: number | null
  per_day: number | null
  bid: number | null
  min_bid: number | null
  credit: number | null
  burn_per_hour: number | null
  hours_after: number | null
  warnings: string[]
  ssh: 'missing' | 'on_account' | 'not_on_account' | null
  templates: { key: string; name: string; current: boolean }[]
  template: string
  templates_error: string | null
  intents: Intent[]
  blocked: string[]
  can_rent: boolean
  local: boolean
  billing_note: string
  /** The sentence for a rent that has no run (rulz_boot.LEAVE_TEXT): nothing stops this machine by itself. Absent from an older server. */
  no_timer_note?: string | null
}

export interface DestroyCheck {
  instance: { id: number; label: string; machine_id: number | null; gpu_name: string; num_gpus: number | null; status: string; per_hour: number | null; ours: boolean; disk_gb?: number | null }
  refusals: { code: string; text: string }[]
  warnings: { code: string; text: string }[]
  confirm: string | null
  expires_in: number
  message: string
}

export interface UpdatePlan {
  current: { version: string | null; commit: string | null }
  latest: { version: string | null; commit: string | null }
  branch: string | null
  behind: number | null
  ahead: number | null
  changed_count: number
  changed: string[]
  unfinished: boolean
  checkout: boolean
  up_to_date: boolean
  can_update: boolean
}

export interface RenderGpu { index: number; name: string; total_gb: number | null; free_gb: number | null }
export interface RenderView { running: boolean; word: string; icon: string; level: string; text: string; gpu_name: string; gpus: unknown[] }
export interface RenderAnswer { gpus: RenderGpu[]; quants: string[]; instances: Record<string, RenderView> }

export interface DownloadsAnswer {
  download: Record<string, string>
  every: number | null
  kinds: Record<string, string>
  modes: Record<string, string>
  states_modes: Record<string, string>
  folder: string
  /** Where each kind that can go to Google Drive goes (docs/fleet-drive-contract.md); the other kinds stay on this PC. */
  to?: Record<string, Destination>
  drive_kinds?: string[]
  destinations?: Record<string, string>
  going: { run: string; job: string; instance: number | null; kinds: string[]; state: string; manual: boolean; files_done: number | null; files_total: number | null; bytes_done: number | null; bytes_total: number | null; speed: number | null; error: string | null; to?: 'pc' | 'drive'; of?: string | null }[]
}

export type Destination = 'pc' | 'drive' | 'both'
export type DriveState = 'off' | 'waiting' | 'ready' | 'again'

/** GET /fleet/drive: never the client ID, the secret or a token. */
export interface DriveAnswer { connected: boolean; state: DriveState; client: boolean; folder_url: string; local: boolean; line: string; error: string; note?: string }
/** A download rule that names Google Drive (run null: the general rules). */
export interface DriveUse { run: string | null; job: string; kinds: string[] }

export interface Watch { id: string; metric: string; op: 'above' | 'below'; value: number; job?: string; instance?: number | null; repeat?: boolean; note?: string; by?: string; fired?: number | null }
export interface WatchesAnswer { watches: Watch[]; metrics: { run: string[]; probe: string[]; machine: string[] } }
export interface FleetEvent { seq: number; time?: number; kind?: string; instance?: number | string; job?: string; run?: string; metric?: string; op?: string; value?: number; actual?: number; note?: string; error?: string; [k: string]: unknown }
export interface EventsAnswer { events: FleetEvent[]; last_seq: number }

/** The live `fleet` topic (docs/new-ui-contract-p6-relay.md). */
export interface FleetTopic {
  available: boolean
  instances?: { id: number; label: string | null; gpu: string | null; dph: number | null; state: string; trainer: string | null; capability: string; age: number | null; job: string | null; error: string | null; queue_stopped?: QueueStop | null }[]
  runs?: Record<string, { state: string; step: number | null; total: number | null; loss: number | null; eta: number | null; stage: string | null; instance: number | null; label: string | null }>
}

/** The live `vast.credit` topic. */
export interface CreditTopic {
  available: boolean
  has_key?: boolean | null
  checked_at?: number | null
  error?: string | null
  dollars?: number | null
  per_hour?: number | null
  hours_left?: number | null
  empty_at?: number | null
  running?: number | null
  stopped?: number | null
  alerts?: Alert[]
  stopping?: number[]
}

// ---------------------------------------------------------------- local-only

export const LOCAL_REASON = 'Only from a browser on this PC.'

export interface Gate { disabled: boolean; reason: string }

/** An action only a browser on this PC may take: greyed with the reason on another device. */
export function localGate(local: boolean): Gate {
  return local ? { disabled: false, reason: '' } : { disabled: true, reason: LOCAL_REASON }
}

export function isLocalOnlyError(e: unknown): boolean {
  const o = e as { status?: number; code?: string } | null
  return !!o && o.status === 403 && o.code === 'local_only'
}

/** An error's text: the 403 local_only one is the same sentence as the greyed button's reason. */
export function errorText(e: unknown, fallback = 'The request failed'): string {
  if (isLocalOnlyError(e)) return LOCAL_REASON
  const o = e as { message?: string } | null
  return o && typeof o.message === 'string' && o.message ? o.message : fallback
}

// ---------------------------------------------------------------- start keys

const KEY_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'

/** A new start key: 8 to 80 of A-Za-z0-9_-, one per press (the server keeps the first answer of a key for 24 h). */
export function newStartKey(random: () => number = defaultRandom): string {
  let out = 'k'
  for (let i = 0; i < 31; i++) out += KEY_CHARS[Math.floor(random() * KEY_CHARS.length) % KEY_CHARS.length]
  return out
}

function defaultRandom(): number {
  const c = (globalThis as { crypto?: { getRandomValues?: (a: Uint32Array) => Uint32Array } }).crypto
  if (c?.getRandomValues) return c.getRandomValues(new Uint32Array(1))[0] / 4294967296
  return Math.random()
}

export const START_KEY_RE = /^[A-Za-z0-9_-]{8,80}$/

/** What a money or destroy press came to. */
export type Outcome =
  | 'done' // 200: it happened
  | 'pending' // 202 pending: it may have happened; being settled (rent)
  | 'unknown' // 502 unknown: it may have happened; never sent again for that key
  | 'refused' // a clear refusal: nothing happened
  | 'busy' // 409 in_progress: the first press is still on its way
  | 'no_answer' // no answer at all (the network): the press may or may not have arrived
  | 'local_only' // 403: not from this PC

interface ErrLike { status?: number; code?: string; body?: unknown }

/** The outcome of a press from its error (null: it did not fail) and, for a 2xx, the answer's `state`. */
export function pressOutcome(error: unknown, answer?: { state?: string } | null): Outcome {
  if (error == null) return answer?.state === 'pending' ? 'pending' : 'done'
  const e = error as ErrLike
  if (typeof e.status !== 'number') return 'no_answer'
  if (e.status === 403 && e.code === 'local_only') return 'local_only'
  const body = (e.body && typeof e.body === 'object' ? e.body : {}) as { state?: string }
  if (e.status === 502 && (body.state === 'unknown' || e.code === 'unknown')) return 'unknown'
  if (e.status === 409 && e.code === 'in_progress') return 'busy'
  if (e.status === 503 && (e.code === 'rent_keys_full' || e.code === 'rentals_unreadable')) return 'refused' // too many open rents: nothing was rented
  if (e.status >= 500 && e.status !== 502) return 'no_answer'
  if (e.status === 502 && e.code !== 'unknown') return 'no_answer' // vast.ai unreachable: the press may not have gone
  return 'refused'
}

/** What to tell the person when a press did not simply work (the outcome's own sentence, or the server's refusal). */
export function pressNote(outcome: Outcome, serverText = ''): string {
  switch (outcome) {
    case 'refused': return serverText || 'It was refused: nothing was done.'
    case 'busy': return 'The first press is still on its way. Wait a moment, then press again.'
    case 'no_answer': return 'No answer came, so it may have gone through. Press again to ask the same press once more: it is not done twice.'
    case 'unknown': return serverText || 'vast.ai gave no clear answer after the request may have gone. It may exist: look under Your instances before trying again.'
    case 'pending': return serverText || 'vast.ai gave no clear answer. It is being looked for on your account.'
    case 'local_only': return LOCAL_REASON
    default: return serverText
  }
}

/**
 * The start key of each press. A press gets a fresh key. When it got no answer (the network dropped, or the server said
 * the first press is still on its way) the same thing pressed again keeps its key, so the server answers the first one
 * instead of doing it twice; any clear answer (or a different thing, such as another offer) takes a new key.
 */
export class PressKeys {
  private held = new Map<string, { key: string; fp: string }>()
  constructor(private readonly make: () => string = newStartKey) {}

  take(action: string, fp: string): string {
    const h = this.held.get(action)
    if (h && h.fp === fp) return h.key
    const key = this.make()
    this.held.set(action, { key, fp })
    return key
  }

  finish(action: string, outcome: Outcome): void {
    if (outcome === 'no_answer' || outcome === 'busy') return
    this.held.delete(action)
  }

  has(action: string): boolean {
    return this.held.has(action)
  }
}

// ---------------------------------------------------------------- numbers and words

export function usd(n: number | null | undefined, digits = 2): string {
  return n == null || !Number.isFinite(n) ? '-' : `$${n.toFixed(digits)}`
}

export function perHour(n: number | null | undefined): string {
  return n == null || !Number.isFinite(n) ? '-' : `$${n.toFixed(n < 1 ? 3 : 2)}/h`
}

export function hoursText(h: number | null | undefined): string {
  if (h == null || !Number.isFinite(h) || h < 0) return ''
  if (h < 1) return `${Math.round(h * 60)} min`
  if (h < 48) return `${h.toFixed(1)} h`
  return `${Math.round(h / 24)} days`
}

// ---------------------------------------------------------------- instance cards

export interface StateLook { label: string; tone: 'ok' | 'warn' | 'danger' | 'accent' | 'neutral' }

export interface QueueStop { job: string; error: string }

/** What the GPUs page and the Fleet queue say of an instance whose own queue paused because a run could not start. */
export const queueStopText = (s: QueueStop): string => `The queue there paused because ${s.job || 'a run'} could not start. ${startError(s.error)}`

const FLEET_STATE_LABEL: Record<string, string> = {
  running: 'Training', idle: 'Idle', stale: 'Not heard from lately', unreachable: 'Not reachable', new: 'Looking', off: 'Fleet off', gone: 'Gone', updating: 'Updating'
}

/** What the card's badge says: the account's view first (stopped, stopping, gone), then the Fleet's. */
export function stateLook(i: VastInstance): StateLook {
  if (i.placeholder) return { label: 'Starting', tone: 'accent' }
  if (!i.on_account) return { label: 'Not on the account', tone: 'danger' }
  if (i.stopping) return { label: 'Stopping', tone: 'warn' }
  if (i.stopped) return { label: 'Stopped', tone: 'neutral' }
  if (i.update_job?.state === 'going' || i.fleet?.updating) return { label: 'Updating', tone: 'accent' }
  if (i.fleet) {
    const s = i.fleet.state
    if (i.fleet.queue_stopped && (s === 'idle' || s === 'starting')) return { label: 'Queue paused', tone: 'warn' }
    const tone = s === 'running' ? 'ok' : s === 'idle' ? 'neutral' : s === 'unreachable' || s === 'gone' ? 'danger' : s === 'stale' ? 'warn' : 'neutral'
    return { label: FLEET_STATE_LABEL[s] ?? (s || 'Unknown'), tone }
  }
  if (i.up) return { label: 'Running', tone: 'ok' }
  return { label: i.status || 'Unknown', tone: 'neutral' }
}

/** Lay the live `fleet` topic over the instances (it is newer than the list, which is read every half minute). */
export function overlayFleet(list: VastInstance[], topic: FleetTopic | null): VastInstance[] {
  if (!topic?.available || !topic.instances) return list
  const by = new Map(topic.instances.map((t) => [t.id, t]))
  return list.map((i) => {
    const t = by.get(i.id)
    if (!t || !i.fleet) return i
    const run = t.job ? { job: t.job, stage: i.fleet.run?.stage ?? null, step: i.fleet.run?.step ?? null, total: i.fleet.run?.total ?? null, running: true, eta: i.fleet.run?.eta ?? null } : null
    const trainer = t.trainer ? { ...i.fleet.trainer, version: t.trainer } : i.fleet.trainer
    return { ...i, fleet: { ...i.fleet, state: i.fleet.updating ? i.fleet.state : t.state, error: t.error, queue_stopped: t.queue_stopped, run, trainer, age: t.age } }
  })
}

/** The run page's id for the run going on instance `iid`, from the live topic; null while it is not known (no link then). */
export function runIdFor(topic: FleetTopic | null, iid: number): string | null {
  if (!topic?.runs) return null
  for (const [id, r] of Object.entries(topic.runs)) if (r.instance === iid && r.state === 'running') return id
  return null
}

export interface RunLine { job: string; progress: string; frac: number | null; eta: number | null }

export function runLine(i: VastInstance, topic: FleetTopic | null): RunLine | null {
  const r = i.fleet?.run
  if (!r || !r.job) return null
  const live = topic?.runs ? Object.values(topic.runs).find((x) => x.instance === i.id && x.state === 'running') : undefined
  const step = live?.step ?? r.step
  const total = live?.total ?? r.total
  const frac = step != null && total ? Math.max(0, Math.min(1, step / total)) : null
  const progress = step != null && total ? `step ${step} of ${total}` : r.stage ?? ''
  return { job: r.job, progress, frac, eta: live?.eta ?? r.eta }
}

/** What an instance's card says about the send that is going to it: which step it is on, that step's own words and share. */
export interface SendLine { job: string; headline: string; text: string; frac: number | null; tone: 'going' | 'waiting' | 'failed' }

const SEND_OVER = new Set(['done', 'cancelled'])

/**
 * `tag` is the instance's own note of its send ({id, job, state}); `send` the same send from the sends list, when it is
 * there (it holds the steps). null: no send to speak of (none, or it is over). Without the steps the line still names
 * the job and the state, so the card never says "No run going" while a send is on its way.
 */
export function sendLine(tag: { id: string; job: string; state: string } | null | undefined, send: { job: string; state: string; step: string | null; error: string | null; steps: { key: string; label: string; state: string; text: string | null; frac: number | null }[] } | null | undefined): SendLine | null {
  if (!tag && !send) return null
  const state = send?.state ?? tag?.state ?? ''
  if (SEND_OVER.has(state) || state === 'running') return null  // (running: the run line below says how far it is)
  const job = send?.job || tag?.job || ''
  if (state === 'failed' || state === 'interrupted') {
    return { job, headline: state === 'failed' ? 'The send failed' : 'The send was interrupted', text: send?.error ?? '', frac: null, tone: 'failed' }
  }
  const steps = (send?.steps ?? []).filter((s) => s.state !== 'skipped')
  const at = steps.findIndex((s) => s.state === 'going')
  const cur = at >= 0 ? steps[at] : steps.find((s) => s.key === send?.step) ?? null
  if (!cur) return { job, headline: state === 'waiting' ? 'Waiting for its turn' : 'Sending', text: '', frac: null, tone: state === 'waiting' ? 'waiting' : 'going' }
  const n = steps.indexOf(cur) + 1
  return { job, headline: `Step ${n} of ${steps.length}: ${cur.label || cur.key}`, text: cur.text ?? '', frac: cur.frac != null ? Math.max(0, Math.min(1, cur.frac)) : null, tone: state === 'waiting' ? 'waiting' : 'going' }
}

export function trainerText(i: VastInstance): string {
  const t = i.fleet?.trainer
  if (!t || (!t.version && !t.commit)) return i.in_fleet ? 'Trainer: not read yet' : 'Not in the Fleet'
  return `Trainer ${t.version ?? t.commit}`
}

export function newerText(i: VastInstance): string {
  const n = i.fleet?.newer
  if (!n) return ''
  return n.version ? `Newer: ${n.version}` : n.behind ? `${n.behind} commits behind` : 'A newer Trainer'
}

export function markText(m: Mark): string {
  return m === 'favorite' ? 'Favorite machine' : m === 'ignored' ? 'Ignored machine' : ''
}

export type MenuId = 'stop' | 'start' | 'reboot' | 'update' | 'favorite' | 'ignore' | 'fleet_remove' | 'render' | 'destroy'

export interface MenuEntry { id: MenuId; label: string; danger?: boolean; disabled: boolean; note?: string; sep?: boolean }

/** A card the Fleet still remembers of an instance that is not on the vast.ai account any more (destroyed, or its
 *  rental ended): nothing can be done with it but taking it off the list, so the card says so and offers it. Only
 *  when the server says the account's list can be believed (left_account): with no key, before the first read of the
 *  account, after a failed one or just after a rental, an instance missing from the list may well be alive. */
export function leftover(i: VastInstance): boolean {
  return !i.on_account && !!i.left_account && i.in_fleet && !i.placeholder && i.actions.remove_from_fleet
}

/** What taking an instance out of the Fleet is called: for a leftover card it is simply taking it off the list. */
export function removeLabel(i: VastInstance): string {
  return leftover(i) ? 'Remove from this list' : 'Remove from the Fleet'
}

/** The card's menu: every action, the ones that cannot be taken greyed with the reason (never silently left out). */
export function instanceMenu(i: VastInstance, local: boolean, render: RenderView | null): MenuEntry[] {
  const lo = localGate(local)
  const off = (id: MenuId, label: string, ok: boolean, why: string, extra: Partial<MenuEntry> = {}): MenuEntry => ({ id, label, disabled: !ok, note: ok ? undefined : why, ...extra })
  const updating = i.update_job?.state === 'going' || !!i.fleet?.updating
  const localOnly = (a: 'start' | 'destroy') => i.local_only.includes(a) && lo.disabled
  const out: MenuEntry[] = [
    off('stop', 'Stop', i.actions.stop, i.on_account ? 'It is not running.' : 'It is not on the account.'),
    off('start', 'Start', i.actions.start && !localOnly('start'), localOnly('start') ? LOCAL_REASON : i.stopped ? 'It cannot be started now.' : 'Only a stopped instance can start.'),
    off('reboot', 'Reboot', i.actions.reboot, 'It is not in the Fleet.'),
    off('update', updating ? 'Updating the Trainer' : 'Update the Trainer', i.actions.update && !updating, updating ? 'An update is going.' : 'It is not in the Fleet.'),
    off('render', render?.running ? 'Stop rendering on this PC' : 'Render on this PC', i.in_fleet && !!render, !i.in_fleet ? 'It is not in the Fleet.' : 'Rendering on this PC is not available here.'),
    { id: 'favorite', label: i.mark === 'favorite' ? 'Remove from favorite machines' : 'Favorite this machine', disabled: !i.actions.favorite, note: i.actions.favorite ? undefined : 'Its machine is not known.', sep: true },
    { id: 'ignore', label: i.mark === 'ignored' ? 'Stop ignoring this machine' : 'Ignore this machine', disabled: !i.actions.ignore, note: i.actions.ignore ? undefined : 'Its machine is not known.' },
    off('fleet_remove', removeLabel(i), i.actions.remove_from_fleet, 'It is not in the Fleet.', { sep: true }),
    off('destroy', 'Destroy', i.actions.destroy && !localOnly('destroy'), localOnly('destroy') ? LOCAL_REASON : 'It is not on the account.', { danger: true })
  ]
  return out
}

// ---------------------------------------------------------------- the instance's own WebUI

export interface WebuiLink { instance: number; url: string; signed_in: boolean; https: boolean; webui_running: boolean | null }

/** "Open the instance's WebUI" on a card: shown for a running instance of the Fleet (the address is asked of it at each press, never
 *  kept); only a browser on this PC may press it (the address carries the Instance Portal's token). */
export function webuiGate(i: VastInstance, local: boolean): { show: boolean; disabled: boolean; reason: string } {
  const show = i.in_fleet && i.up && !i.stopped && !i.stopping && !i.placeholder
  return { show, disabled: !local, reason: local ? '' : LOCAL_REASON }
}

export interface TabLike { closed?: boolean; opener?: unknown; location: { replace: (u: string) => void }; close: () => void }
export type OpenTab = (url: string, target: string, features?: string) => TabLike | null

export const WEBUI_NOT_RUNNING = (id: number): string => `Instance ${id}'s WebUI is not running at the moment: its page may not answer.`
export const WEBUI_NO_TOKEN = "The instance did not give its portal token: the page asks for a login (user vastai, password the instance's OPEN_BUTTON_TOKEN)."

/**
 * The classic Fleet's Open WebUI: a blank tab is opened by the press itself (so a pop-up blocker allows it) with its opener cut, then
 * pointed at the address the server asked the instance for. Nothing is kept or shown of the address; a failure closes the blank tab.
 */
export async function openInstanceWebui(id: number, ask: (id: number) => Promise<WebuiLink>, open: OpenTab): Promise<{ ok: true; notes: string[] } | { ok: false; text: string }> {
  const tab = open('', '_blank')
  if (tab) { try { tab.opener = null } catch { /* a tab of another origin */ } }
  let link: WebuiLink
  try {
    link = await ask(id)
  } catch (e) {
    if (tab && !tab.closed) tab.close()
    return { ok: false, text: errorText(e, 'The instance did not say where its WebUI is.') }
  }
  if (tab && !tab.closed) tab.location.replace(link.url)
  else open(link.url, '_blank', 'noopener,noreferrer')
  const notes: string[] = []
  if (link.webui_running === false) notes.push(WEBUI_NOT_RUNNING(id))
  else if (!link.signed_in) notes.push(WEBUI_NO_TOKEN)
  return { ok: true, notes }
}

export const STARTING_POLL_MS = 3000
export const STARTING_GIVE_UP_MS = 60_000

/** A card for an instance that was just rented and is not in vast.ai's list yet. */
export function placeholderInstance(id: number, gpu = ''): VastInstance {
  return {
    id, label: '', status: 'starting', gpu_name: gpu, num_gpus: null, dph_total: null, per_hour: null, billing: false, ours: true, machine_id: null, up: false, stopped: false,
    on_account: true, in_fleet: false, fleet: null, mark: '', stopping: false, send: null, update_job: null, placeholder: true,
    actions: { stop: false, start: false, destroy: false, reboot: false, update: false, remove_from_fleet: false, favorite: false, ignore: false }, local_only: []
  }
}

/**
 * What the page shows over the server's list: a destroyed instance is gone at once (even while the list still names it),
 * and a rented one that is not listed yet is a "starting" card (the list can lag behind a rent by a minute).
 * `pending` maps a rented id to what is known of it (its GPU name).
 */
export function applyOverrides(list: VastInstance[], pending: Record<number, string>, removed: number[], removedSince: Record<number, number> = {}, now = Date.now()): VastInstance[] {
  const gone = new Set(removed.filter((id) => !removedExpired(id, removedSince, now)))
  const out = list.filter((i) => !gone.has(i.id))
  const have = new Set(list.map((i) => i.id))
  const ids = Object.keys(pending).map(Number).filter((id) => !have.has(id) && !gone.has(id))
  return [...ids.map((id) => placeholderInstance(id, pending[id])), ...out]
}

/** How long a destroyed instance stays hidden if vast.ai keeps naming it (the destroy may have failed: show its real state then). */
export const REMOVED_HOLD_MS = 120_000
/** At most this many destroyed ids are remembered. */
export const REMOVED_MAX = 30

/** A destroyed id whose hiding time is over (an id without a time never expires). */
export function removedExpired(id: number, removedSince: Record<number, number>, now: number): boolean {
  const at = removedSince[id]
  return at !== undefined && now - at > REMOVED_HOLD_MS
}

/** Destroyed ids to stop remembering: vast.ai no longer lists them, or their hiding time is over. */
export function releasedRemoved(removed: number[], removedSince: Record<number, number>, listed: number[], now: number): number[] {
  const have = new Set(listed)
  return removed.filter((id) => !have.has(id) || removedExpired(id, removedSince, now))
}

/**
 * Ask again after each answer, never while a request is in flight: `step` runs `gap` ms after the previous one finished
 * (it answers true to stop). A failing step is tried again. Returns the stop function.
 */
export function chainedPoll(
  step: () => Promise<boolean | void>,
  gap: number,
  sched: { set: (f: () => void, ms: number) => unknown; clear: (h: unknown) => void } = { set: (f, ms) => setTimeout(f, ms), clear: (h) => clearTimeout(h as ReturnType<typeof setTimeout>) }
): () => void {
  let stopped = false
  let handle: unknown = null
  const run = () => {
    handle = null
    step().catch(() => false).then((done) => {
      if (!stopped && !done) handle = sched.set(run, gap)
    })
  }
  handle = sched.set(run, gap)
  return () => {
    stopped = true
    if (handle !== null) sched.clear(handle)
  }
}

/** Which pending ids to stop waiting for: they are listed now, or they have waited too long. */
export function settledPending(listed: number[], pendingSince: Record<number, number>, now: number): number[] {
  const have = new Set(listed)
  return Object.keys(pendingSince).map(Number).filter((id) => have.has(id) || now - pendingSince[id] > STARTING_GIVE_UP_MS)
}

// ---------------------------------------------------------------- reboot, update

export interface RebootAsk { kind: 'plain' | 'kill'; text: string }

/** The reboot dialog's text; after a 409 run_going it asks whether to end the run. */
export function rebootAsk(inst: Pick<VastInstance, 'id' | 'fleet'>, runGoing: boolean): RebootAsk {
  const job = inst.fleet?.run?.job
  if (runGoing) {
    return { kind: 'kill', text: `${job ? `"${job}" is running there` : 'A run is going there'}. Rebooting now ends it without a final save. Reboot and end the run?` }
  }
  return { kind: 'plain', text: `Reboot instance ${inst.id}? Its disk is kept; the Trainer starts again in a minute or two.` }
}

export function isRunGoing(e: unknown): boolean {
  const o = e as ErrLike | null
  return !!o && o.status === 409 && o.code === 'run_going'
}

export function updateLines(p: UpdatePlan): string[] {
  const out: string[] = []
  const ver = (v: { version: string | null; commit: string | null }) => v.version ?? v.commit ?? 'unknown'
  if (p.up_to_date) return [`Already on the newest Trainer (${ver(p.current)}).`]
  out.push(`${ver(p.current)} to ${ver(p.latest)}${p.behind ? `, ${p.behind} ${p.behind === 1 ? 'change' : 'changes'} behind` : ''}.`)
  if (p.changed_count) out.push(`${p.changed_count} ${p.changed_count === 1 ? 'file' : 'files'} changed there${p.changed.length ? `: ${p.changed.join(', ')}${p.changed_count > p.changed.length ? ', ...' : ''}` : ''}.`)
  if (p.unfinished) out.push('An update there was left unfinished.')
  return out
}

/** Files changed on the instance are replaced only when the person says so. */
export function updateNeedsDiscard(p: UpdatePlan): boolean {
  return p.changed_count > 0 || p.unfinished
}

// ---------------------------------------------------------------- destroy (check, acknowledge, type the id, destroy)

export type DestroyPhase = 'idle' | 'checking' | 'review' | 'destroying' | 'done'

export interface DestroyState {
  phase: DestroyPhase
  check: DestroyCheck | null
  acked: string[]
  typed: string
  error: string | null
  /** The server said the check no longer holds (changed / confirm expired): check again before anything else. */
  stale: boolean
  message: string | null
}

export const DESTROY_START: DestroyState = { phase: 'idle', check: null, acked: [], typed: '', error: null, stale: false, message: null }

export type DestroyEvent =
  | { type: 'check' }
  | { type: 'checked'; check: DestroyCheck }
  | { type: 'check_failed'; error: string }
  | { type: 'ack'; code: string; on: boolean }
  | { type: 'type'; text: string }
  | { type: 'destroy' }
  | { type: 'destroyed'; message: string }
  | { type: 'note'; error: string }
  | { type: 'failed'; error: string; code?: string; warnings?: { code: string; text: string }[] }

export function destroyReducer(s: DestroyState, e: DestroyEvent): DestroyState {
  switch (e.type) {
    case 'check':
      return { ...DESTROY_START, phase: 'checking' }
    case 'checked':
      return { ...DESTROY_START, phase: 'review', check: e.check }
    case 'check_failed':
      return { ...DESTROY_START, phase: 'idle', error: e.error }
    case 'ack': {
      const acked = e.on ? (s.acked.includes(e.code) ? s.acked : [...s.acked, e.code]) : s.acked.filter((c) => c !== e.code)
      return { ...s, acked }
    }
    case 'type':
      return { ...s, typed: e.text }
    case 'destroy':
      return canDestroy(s) ? { ...s, phase: 'destroying', error: null } : s
    case 'destroyed':
      return { ...s, phase: 'done', message: e.message, error: null }
    case 'note':
      return { ...s, phase: 'review', error: e.error }
    case 'failed': {
      // acknowledge: stay on the review, the warnings the server named are still to be ticked; changed / confirm /
      // refused (and anything else the server decided): the check is old, it must be done again.
      const stale = e.code !== 'acknowledge'
      return { ...s, phase: 'review', error: e.error, stale }
    }
  }
}

/** The destroy button is live only for a fresh check with no refusal, every warning ticked and the id typed. */
export function canDestroy(s: DestroyState): boolean {
  const c = s.check
  if (s.phase !== 'review' || !c || s.stale || !c.confirm || c.refusals.length > 0) return false
  if (!c.warnings.every((w) => s.acked.includes(w.code))) return false
  return s.typed.trim() === String(c.instance.id)
}

/** Why the destroy button is off, in words (the first thing still to do), or "" when it is on. */
export function destroyWhyNot(s: DestroyState): string {
  const c = s.check
  if (!c) return 'Check the instance first.'
  if (s.stale) return 'Check the instance again.'
  if (c.refusals.length) return c.refusals[0].text
  const open = c.warnings.filter((w) => !s.acked.includes(w.code))
  if (open.length) return `Tick what is lost: ${open.length} left.`
  if (s.typed.trim() !== String(c.instance.id)) return `Type ${c.instance.id} to confirm.`
  return ''
}

/** The body of the destroy POST (the confirm token, the ticked warnings, the typed id, a fresh start key). */
export function destroyBody(s: DestroyState, startKey: string): Record<string, unknown> {
  return { confirm: s.check?.confirm ?? null, start_key: startKey, acknowledged: [...s.acked], typed: s.typed.trim() }
}

// ---------------------------------------------------------------- offers

export function fitBadge(o: Offer): { label: string; tone: 'ok' | 'warn' | 'neutral'; title: string } | null {
  if (!o.fit) return null
  if (o.fit.level === 'ok') return { label: 'Fits', tone: 'ok', title: o.fit.text }
  if (o.fit.level === 'unknown') return { label: 'Fit unknown', tone: 'neutral', title: o.fit.text }
  return { label: 'Does not fit', tone: 'warn', title: o.fit.text }
}

/** The 15% rule in words, on a favorite or the recommended offer; "" otherwise. */
export function marginMark(o: Offer, margin: number): string {
  const pct = `${Math.round(margin * 100)}%`
  if (o.recommended) return o.favorite ? `Recommended: a favorite within ${pct} of the cheapest` : 'Recommended: what an automatic pick takes'
  if (o.favorite && o.within_margin === true) return `Favorite, within ${pct} of the cheapest`
  if (o.favorite && o.within_margin === false) return `Favorite, more than ${pct} dearer than the cheapest`
  if (o.favorite) return 'Favorite'
  return ''
}

/** Favorites first, the recommended offer on top of them; the server's order otherwise (stable). */
export function orderOffers(list: Offer[]): Offer[] {
  const rank = (o: Offer) => (o.recommended ? 0 : o.favorite ? 1 : 2)
  return list.map((o, n) => ({ o, n })).sort((a, b) => rank(a.o) - rank(b.o) || a.n - b.n).map((x) => x.o)
}

/** What the run being set up needs, as the Fit tab says it ("fit unknown" with the reason when it cannot be worked out). */
export function needsText(n: Needs | null): string {
  if (!n) return ''
  if (n.unknown) return `${n.unknown} Offers are shown with the disk the run needs${n.disk_gb ? ` (${gbText(n.disk_gb)})` : ''}; whether each fits is unknown.`
  const bits: string[] = []
  if (n.vram_gb) bits.push(`at least ${Math.floor(n.vram_gb)} GB of video memory`)
  if (n.disk_gb) bits.push(`${gbText(n.disk_gb)} of disk`)
  const swap = n.block_swap ? `, with ${n.block_swap} blocks swapped` : ''
  return `This run needs ${bits.join(' and ')}${swap}.`
}

export function offerTitle(o: Offer): string {
  return `${o.num_gpus && o.num_gpus > 1 ? `${o.num_gpus} x ` : ''}${o.gpu_name}`
}

export function offerFacts(o: Offer): string[] {
  const out: string[] = []
  if (o.gpu_ram_gb) out.push(`${Math.round(o.gpu_ram_gb)} GB per GPU`)
  if (o.cpu_ram_gb) out.push(`${Math.round(o.cpu_ram_gb)} GB RAM`)
  out.push(`${o.disk_gb} GB disk`)
  if (o.inet_down) out.push(`${Math.round(o.inet_down)} Mbps down`)
  if (o.reliability != null) out.push(`${(o.reliability * (o.reliability <= 1 ? 100 : 1)).toFixed(1)}% reliable`)
  const where = o.geolocation || o.country
  if (where) out.push(where)
  if (o.type === 'bid') out.push('Interruptible')
  if (o.type === 'reserved') out.push('Reserved')
  return out
}

/** Whether an offer's Rent button is live from this browser, and why not. */
export function rentGate(o: Offer, local: boolean, intentsOpen: boolean, lock: string | null = null): Gate {
  if (lock) return { disabled: true, reason: lock }
  if (!local) return { disabled: true, reason: LOCAL_REASON }
  if (!o.can_rent) return { disabled: true, reason: o.why_not || 'It cannot be rented now.' }
  if (intentsOpen) return { disabled: true, reason: 'Another rent is still open: check it or dismiss it first.' }
  return { disabled: false, reason: '' }
}

export const RENT_SENDING = 'A rent is being sent. Wait for its answer.'
export const RENT_UNSETTLED = 'A rent has no clear answer yet: look for it on your instances, or clear this notice once you have checked.'
export const RENTALS_UNREADABLE_TEXT = 'The list of your rentals on this PC could not be read, so nothing was rented. Try again in a moment.'
export const SEARCH_AGAIN_TEXT = 'This offer changed since you looked at it (its disk or price). Nothing was rented: search again and look at it anew.'
export const NOT_IN_FLEET_TEXT = 'This instance is not in the Fleet, so it cannot be updated from here.'
export const RENT_OPEN_TEXT = 'Another rent is still open on this PC. Check it or dismiss it first; nothing was rented.'

/** The page-wide rent lock after a press: set while it is sending and while its outcome is not settled; null when it is. */
export function rentLockAfter(outcome: Outcome | 'sending', code = ''): string | null {
  if (outcome === 'sending') return RENT_SENDING
  if (outcome === 'pending' || outcome === 'unknown' || outcome === 'no_answer' || outcome === 'busy') return RENT_UNSETTLED
  if (outcome === 'refused' && code === 'rent_open') return null // the server's open rent (the intents) blocks from now on
  return null
}

export function isRentOpen(e: unknown): boolean {
  const o = e as { status?: number; code?: string } | null
  return !!o && o.status === 409 && o.code === 'rent_open'
}

/** The rent confirm's lines: price, disk, what the credit lasts, then the warnings. */
export function previewLines(p: RentPreview): string[] {
  const out: string[] = []
  out.push(`${perHour(p.price_per_hour)} with ${p.disk_gb} GB of disk (${usd(p.per_day)} a day). ${p.billing_note}`)
  if (p.credit != null) {
    const after = p.hours_after != null ? ` Your credit lasts about ${hoursText(p.hours_after)} with it running` : ''
    out.push(`Credit ${usd(p.credit)}; now billing ${perHour(p.burn_per_hour)}.${after}${after ? '.' : ''}`)
  }
  return out.concat(p.warnings)
}

export function sshText(s: RentPreview['ssh']): { text: string; ok: boolean } {
  if (s === 'on_account') return { text: 'Your ssh key is on your vast.ai account.', ok: true }
  if (s === 'not_on_account') return { text: 'This PC has an ssh key, but it is not on your vast.ai account yet.', ok: false }
  if (s === 'missing') return { text: 'This PC has no ssh key yet. Make one, then add it to your vast.ai account.', ok: false }
  return { text: 'The ssh key could not be checked.', ok: false }
}

export function intentText(i: Intent): string {
  const what = [i.num_gpus && i.num_gpus > 1 ? `${i.num_gpus} x ${i.gpu_name}` : i.gpu_name, i.price != null ? perHour(i.price) : ''].filter(Boolean).join(', ')
  const state = i.state === 'sending' ? 'Sent; waiting for vast.ai' : i.state === 'checking' ? 'Looking for it on your account' : 'Not found yet'
  return `${i.label}${what ? ` (${what})` : ''}: ${state}.`
}

// ---------------------------------------------------------------- filters (the schema the panel draws)

export type FilterValues = Record<string, unknown>

export function groupFilters(defs: FilterDef[], groups: string[]): { group: string; items: FilterDef[] }[] {
  const order = [...groups, ...defs.map((d) => d.group).filter((g) => !groups.includes(g))]
  const seen = new Set<string>()
  const out: { group: string; items: FilterDef[] }[] = []
  for (const g of order) {
    if (seen.has(g)) continue
    seen.add(g)
    const items = defs.filter((d) => d.group === g)
    if (items.length) out.push({ group: g, items })
  }
  return out
}

function same(a: unknown, b: unknown): boolean {
  return JSON.stringify(a ?? null) === JSON.stringify(b ?? null)
}

export function isChanged(def: FilterDef, values: FilterValues, defaults: FilterValues): boolean {
  return !same(values[def.key], defaults[def.key])
}

export function changedCount(defs: FilterDef[], values: FilterValues, defaults: FilterValues): number {
  return defs.filter((d) => isChanged(d, values, defaults)).length
}

export function setFilter(values: FilterValues, key: string, value: unknown): FilterValues {
  return { ...values, [key]: value }
}

/** A number box's text to a number or null (empty). NaN is left out. */
export function parseBound(text: string): number | null {
  const t = text.trim()
  if (!t) return null
  const n = Number(t)
  return Number.isFinite(n) ? n : null
}

export function toggleIn(list: unknown, item: string): string[] {
  const l = Array.isArray(list) ? (list as string[]) : []
  return l.includes(item) ? l.filter((x) => x !== item) : [...l, item]
}

// ---------------------------------------------------------------- spend

export interface SpendNote { id: string; tone: 'warn' | 'info'; text: string }

/** The warnings of the Spend tab: low credit, today over the budget. Alerts, not a cap: nothing is stopped by them. */
export function spendNotes(acct: Pick<AccountAnswer, 'credit' | 'hours_left' | 'burn'> | null, spend: SpendAnswer | null): SpendNote[] {
  const out: SpendNote[] = []
  const low = spend?.settings.low_hours ?? 0
  if (acct && acct.hours_left != null && low > 0 && acct.hours_left < low) {
    out.push({ id: 'low', tone: 'warn', text: `Your credit lasts about ${hoursText(acct.hours_left)} at what is billing now: under the ${low} h you set.` })
  }
  if (acct && acct.credit != null && acct.credit <= 0) out.push({ id: 'empty', tone: 'warn', text: 'Your credit is used up: vast.ai stops billing instances by stopping them.' })
  const budget = spend?.settings.daily_budget ?? 0
  const today = spend?.periods.find((p) => p.name.toLowerCase() === 'today')
  const spent = today ? today.billed ?? today.estimated : null
  if (budget > 0 && spent != null && spent > budget) out.push({ id: 'budget', tone: 'warn', text: `Today so far is ${usd(spent)}: over the ${usd(budget)} daily budget you set.` })
  return out
}

export function parseMoneyInput(text: string): number | null {
  const n = parseBound(text.replace('$', ''))
  return n != null && n >= 0 ? n : null
}

// ---------------------------------------------------------------- automation

export function downloadRows(d: DownloadsAnswer): { kind: string; label: string; mode: string }[] {
  return Object.entries(d.kinds).map(([kind, label]) => ({ kind, label, mode: kind === 'states' ? (d.download.states ?? 'auto') : (d.download[kind] ?? 'off') }))
}

export function modesFor(d: DownloadsAnswer, kind: string): [string, string][] {
  return Object.entries(kind === 'states' ? d.states_modes : d.modes)
}

// ---------------------------------------------------------------- Google Drive

/** rulz_fleet.DRIVE_KINDS: logs and probe images always stay on this PC. */
export const DRIVE_KINDS = ['samples', 'maps', 'best', 'loras', 'states']
export const DESTINATION_LABELS: Record<Destination, string> = { pc: 'This PC', drive: 'Google Drive', both: 'Both' }
const DESTINATIONS: Destination[] = ['pc', 'drive', 'both']

export const STAYS_REASON = 'Always this PC: the run pages and reports read them here.'
export const STATES_DRIVE_ONLY = 'Training state goes to Google Drive only. A lost run cannot be continued on another machine from it, which matters most on interruptible rentals. Pick Both to keep a copy on this PC.'

export interface SaveTo { value: Destination; disabled: boolean; options: { value: Destination; label: string; disabled: boolean }[] }

/** The Save to select of a kind's rule; null for a kind that stays on this PC. While Drive is not connected it cannot be
 * picked, and a rule that already names it can still be set back to This PC. */
export function saveTo(d: DownloadsAnswer, kind: string, connected: boolean): SaveTo | null {
  if (!d.drive_kinds?.includes(kind)) return null
  const value = d.to?.[kind] ?? 'pc'
  return {
    value,
    disabled: !connected && value === 'pc',
    options: DESTINATIONS.map((v) => ({ value: v, label: d.destinations?.[v] ?? DESTINATION_LABELS[v], disabled: !connected && v !== 'pc' }))
  }
}

export function driveBadge(state: DriveState): { word: string; icon: 'Circle' | 'Clock' | 'Check' | 'Warn'; cls: string } {
  if (state === 'ready') return { word: 'Ready', icon: 'Check', cls: ' rz-badge--ok' }
  if (state === 'again') return { word: 'Connect again', icon: 'Warn', cls: ' rz-badge--warn' }
  if (state === 'waiting') return { word: 'Waiting', icon: 'Clock', cls: '' }
  return { word: 'Off', icon: 'Circle', cls: '' }
}

export function driveUseLine(use: DriveUse, kinds: Record<string, string>): string {
  return `${use.run ? use.job || use.run : 'Every run'}: ${use.kinds.map((k) => kinds[k] ?? k).join(', ')}`
}

/** A line of the going list: which run, where its files go, how far it is. */
export function goingLine(g: DownloadsAnswer['going'][number]): string {
  const where = g.to === 'drive' ? 'Google Drive' : 'this PC'
  const files = g.files_total ? `, ${g.files_done ?? 0} of ${g.files_total} files` : ''
  return `${g.job || g.of || g.run} to ${where}: ${g.state}${files}${g.error ? ` (${g.error})` : ''}`
}

export function watchText(w: Watch): string {
  const where = [w.job && w.job !== '*' ? `job ${w.job}` : '', w.instance ? `instance ${w.instance}` : ''].filter(Boolean).join(', ')
  return `${w.metric.replace(/_/g, ' ')} ${w.op} ${w.value}${where ? ` (${where})` : ''}, ${w.repeat ? 'every time' : 'once'}${w.note ? `: ${w.note}` : ''}`
}

const EVENT_LABEL: Record<string, string> = {
  watch: 'A watch fired', run_done: 'Run finished', run_failed: 'Run failed', run_ended: 'Run ended', run_lost: 'Run lost', dispatch_failed: 'Could not start a queued run',
  instance_down: 'Instance not reachable', instance_gone: 'Instance gone', download_failed: 'Download failed', queue_empty: 'Queue empty', update_failed: 'Update failed',
  send_failed: 'Send failed', send_alert: 'Send alert', run_started: 'Run started', run_continued: 'Run continued', dispatched: 'Queued run sent', instance_up: 'Instance up',
  instance_added: 'Instance added', instance_rebooting: 'Rebooting', instance_rebooted: 'Rebooted', instance_updated: 'Trainer updated', send_started: 'Send started',
  instance_stopped_after_run: 'Stopped after its run', instance_destroyed_after_run: 'Destroyed after its run',
  drive_waiting: 'Google Drive cannot take files now', drive_failed: 'Upload to Google Drive failed', drive_fell_back: 'Not in Google Drive, so copied to this PC'
}

export function eventText(e: FleetEvent): string {
  const head = EVENT_LABEL[e.kind ?? ''] ?? (e.kind ? e.kind.replace(/_/g, ' ') : 'Event')
  const bits = [e.job ? `${e.job}` : '', e.instance ? `instance ${e.instance}` : '', e.kind === 'watch' && e.metric ? `${e.metric} ${e.op ?? ''} ${e.value ?? ''}${e.actual != null ? ` (now ${e.actual})` : ''}`.trim() : '', e.error ?? '', e.note ?? ''].filter(Boolean)
  return bits.length ? `${head}: ${bits.join(', ')}` : head
}

// ---------------------------------------------------------------- this PC

export function diskLines(rows: { label: string; free: number; total: number }[] | null | undefined): { label: string; text: string; usedFrac: number }[] {
  return (rows ?? []).map((r) => ({ label: r.label, text: `${Math.round(r.free)} GB free of ${Math.round(r.total)}`, usedFrac: r.total > 0 ? Math.max(0, Math.min(1, 1 - r.free / r.total)) : 0 }))
}
