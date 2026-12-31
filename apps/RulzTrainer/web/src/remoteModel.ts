// Phase 6: runs on vast.ai instances, as plain functions (tested): what the relay's states say in words, a file the
// relay has not fetched yet (202 pending), and the start keys of the Fleet's posts.
// docs/new-ui-contract-p6-relay.md and docs/new-ui-contract-p6-fleet.md.
import { ApiError } from './api'
import { durationText, groupInt, whenText } from './format'
import type { Connection, RemoteBlock, RemoteDownload, RowRemote } from './runTypes'

export const OLD_PHRASE = 'Update the Trainer on this instance to see everything'
export const MISMATCH_PHRASE = "This run's folder on the instance now holds another run: nothing of it is shown from there."

/** The Fleet runs' progress and the instances, as the `fleet` topic sends them. */
export interface FleetRunLive extends RowRemote {
  state: 'running'
  step: number | null
  total: number | null
  loss: number | null
  eta: number | null
  stage: string | null
}

export interface FleetInstanceLive {
  id: number
  label: string | null
  gpu: string | null
  dph: number | null
  state: string
  trainer: string | null
  capability: string | null
}

export interface FleetTopic {
  available: boolean
  instances?: FleetInstanceLive[]
  runs?: Record<string, FleetRunLive>
  rev?: string | null
  error?: string
}

export const FLEET_PREFIX = 'fleet:'
export const isFleetId = (id: string): boolean => id.startsWith(FLEET_PREFIX)
/** The Fleet's record key of a `fleet:<key>` id. */
export const fleetKey = (id: string): string => (isFleetId(id) ? id.slice(FLEET_PREFIX.length) : id)

// ---------------------------------------------------------------- connection

/** "12 s ago", "3 min ago", "2 h 05 min ago"; the clock time for anything older than a day. */
export function agoText(epoch: number | null | undefined, now: number): string {
  if (epoch == null || !Number.isFinite(epoch) || epoch <= 0) return ''
  const s = Math.max(0, now - epoch)
  if (s >= 86_400) return whenText(epoch)
  if (s < 5) return 'just now'
  return `${durationText(s)} ago`
}

export interface ConnLook {
  label: string
  icon: 'play' | 'clock' | 'error' | 'stop'
  cls: string
}

/** How long a new run may wait for its first look before "no look yet" is a problem (seconds). */
export const CONNECTING_WINDOW = 90
/** A good look this young is not stale. */
export const FRESH_LOOK = 60

export interface ConnFacts { connection: Connection; stale_since: number | null; checked_at?: number | null; /** When the run began (epoch s): how young the record is. */ since?: number | null }

/**
 * "Connecting" only for a young run whose first look is still on its way: stale, no good look older than a minute, and
 * the run began under 90 s ago. Any good look older than 60 s, or a run of unknown or older age, is plain stale.
 */
export function isConnecting(r: ConnFacts, now: number): boolean {
  if (r.connection !== 'stale') return false
  if (r.stale_since != null) return now - r.stale_since < FRESH_LOOK
  return r.since != null && now - r.since < CONNECTING_WINDOW
}

/** Every state carries a word and an icon (never a colour alone). */
export function connectionLook(c: Connection, r?: Omit<ConnFacts, 'connection'>, now = Date.now() / 1000): ConnLook {
  if (r && isConnecting({ connection: c, ...r }, now)) return { label: 'Connecting', icon: 'clock', cls: '' }
  if (c === 'live') return { label: 'Live', icon: 'play', cls: 'rz-badge--ok' }
  if (c === 'stale') return { label: 'Not updated lately', icon: 'clock', cls: 'rz-badge--warn' }
  if (c === 'moving') return { label: 'Moving to another machine', icon: 'clock', cls: 'rz-badge--warn' }
  if (c === 'unreachable') return { label: 'Unreachable', icon: 'error', cls: 'rz-badge--danger' }
  return { label: 'Instance gone', icon: 'stop', cls: 'rz-badge--warn' }
}

/** "Live", "Last seen 3 min ago", "Unreachable, last seen 3 min ago", "Instance gone". */
export function connectionLine(r: ConnFacts, now: number): string {
  const seen = agoText(r.stale_since, now)
  if (r.connection === 'live') return 'Live'
  if (isConnecting(r, now)) return 'Connecting to the instance'
  if (r.connection === 'instance_gone') return seen ? `The instance is gone, last seen ${seen}` : 'The instance is gone'
  if (r.connection === 'moving') return seen ? `Last seen ${seen}` : '' // (its badge says the rest)
  const head = r.connection === 'unreachable' ? 'Unreachable' : 'Not updated lately'
  return seen ? `${head}, last seen ${seen}` : head
}

/** The words the run page shows besides the numbers: the server's note, or the one this capability always has. */
export function remoteNotes(r: Pick<RemoteBlock, 'capability' | 'identity' | 'connection' | 'note'> | null): string[] {
  if (!r) return []
  const out: string[] = []
  if (r.capability === 'old' && !(r.note ?? '').includes(OLD_PHRASE)) out.push(`${OLD_PHRASE}: only the Fleet's summary of this run is shown.`)
  if (r.identity === 'mismatch' && !(r.note ?? '').includes('another run')) out.push(MISMATCH_PHRASE)
  if (r.note) out.push(r.note)
  return out
}

/** The instance's own data (status, pictures, log, LoRA files) may be shown: a new enough Trainer, and this run's folder. */
export function showsInstanceData(r: Pick<RemoteBlock, 'capability' | 'identity'> | null | undefined): boolean {
  return !!r && r.capability === 'full' && r.identity === 'ok'
}

export const onSalad = (r: Pick<RowRemote, 'instance'> | null | undefined): boolean => typeof r?.instance === 'string'

/** A run id, or an address of one of its files, of a run on SaladCloud. */
export const saladRun = (idOrUrl: string): boolean => /fleet(:|%3A)salad_/i.test(idOrUrl)

/** vast.ai has instances and SaladCloud has machines: the same sentence in the words of where the run is. */
export function worded(text: string, salad: boolean): string {
  if (!salad) return text
  return text.replace(/\b(the|this|that|its|your|an?) instance\b/gi, (_, a: string) => `${/^an$/i.test(a) ? a[0] : a} machine`).replace(/^Instance\b/, 'Machine')
}

/** What Stop does with a run on SaladCloud whose machine this app ends. */
export const SALAD_FILES_THEN_END = 'Then its files come to this PC, and the machine ends.'
export const SALAD_STOP = `The run saves and stops. ${SALAD_FILES_THEN_END}`
export const SALAD_STOP_COST = `${SALAD_STOP} It costs money until the files are here.`

type Fate = RemoteBlock['machine']

/** What Stop run does there, by what becomes of the machine. */
export function saladStopText(machine: Fate): string {
  if (machine === 'ours') return SALAD_STOP_COST
  if (machine === 'ending') return 'Its machine is being ended already. What is not on this PC by then is lost.'
  if (machine === 'ended') return 'Its machine has ended, so there is nothing to stop.'
  if (machine === 'other') return 'The run saves and stops. This app does not look after the machine, so it goes on and costs money until you stop it on the GPUs page.'
  return 'The run saves and stops. It is not known now whether its machine ends after that: look at it on the GPUs page.'
}

/** Beside the LoRA files on the machine: which of them come here. `live`: the run goes on. */
export function saladFilesText(machine: Fate, live: boolean): string {
  if (machine === 'ours') return 'They come to this PC by themselves, while the run goes on and after it. Download fetches one now.'
  if (machine === 'ending') return 'The machine is being ended, and no more files come by themselves. Use Download now for the ones that you want to keep.'
  if (machine === 'ended') return 'The machine has ended.'
  if (machine === 'other' && !live) return 'This run has ended, but this app does not look after its machine: it goes on and costs money. Download the LoRA files that you want to keep, then stop the machine on the GPUs page.'
  if (machine === 'other') return 'This app does not look after the machine. Some files come to this PC by themselves, but not every LoRA: use Download for the ones that you want to keep.'
  return 'It is not known now whether they come to this PC by themselves: use Download for the ones that you want to keep.'
}

/** A run has ended on a machine that goes on: its page stays, because that is the way to the files there. */
export const saladGoesOn = (r: Pick<RemoteBlock, 'machine' | 'connection'>): boolean => r.machine === 'other' && r.connection !== 'instance_gone'

/** Between two machines nothing can be asked of a run, and only a stop of the search ends it. */
export const NOWHERE = 'No machine has this run now.'
export const NOWHERE_ASK = `${NOWHERE} This works again once another one trains it.`
export const NOWHERE_STOP = `${NOWHERE} To end it, open the GPUs page and press Stop the machine.`

/** Between the end of a run and the moment when it is a saved run. */
export const saladEndedText = (r: Pick<RemoteBlock, 'machine' | 'connection'>): string =>
  `This run has ended. What came to this PC is shown here once ${saladGoesOn(r) ? 'its machine is stopped' : 'it is a saved run, about a minute after its end'}.`

/** "Instance 42 (big)", "SaladCloud machine rulz-trainer-1a2b", or '' when nobody knows which. */
export function machineText(r: Pick<RowRemote, 'instance' | 'label'>): string {
  if (typeof r.instance === 'string') return `SaladCloud machine ${r.label ?? r.instance.replace(/^salad:/, '')}`
  return r.instance != null ? `Instance ${r.instance}${r.label ? ` (${r.label})` : ''}` : ''
}

/** One line for the list's sub line and cards: where it runs and how the connection stands. */
export function rowRemoteLine(r: RowRemote, now: number): { text: string; tone: 'ok' | 'warn' | 'err' } {
  const where = machineText(r) || (r.label ? `Instance (${r.label})` : 'vast.ai instance')
  const c = worded(connectionLine(r, now), onSalad(r))
  const tone = r.connection === 'live' ? 'ok' : r.connection === 'stale' || r.connection === 'moving' ? 'warn' : 'err'
  return { text: `${where}${c && `: ${c}`}${r.capability === 'old' ? ', Trainer too old for details' : ''}`, tone }
}

/** The last Stop run: sending, sent (with the agent's reply) or refused (with why). */
export function stopLine(s: RemoteBlock['stop'], now: number): { text: string; tone: 'info' | 'err' } | null {
  if (!s) return null
  const when = agoText(s.at, now)
  if (s.state === 'sending') return { text: 'Stop run: sending the stop to the instance.', tone: 'info' }
  if (s.state === 'sent') return { text: `Stop run: the instance got it${s.reply ? ` and says ${s.reply}` : ''}${when ? `, ${when}` : ''}. The trainer saves the LoRA after the current step.`, tone: 'info' }
  return { text: `Stop run: the instance refused${s.error ? `: ${s.error}` : ''}${when ? ` (${when})` : ''}. Nothing was stopped.`, tone: 'err' }
}

/** The last Save now or Sample now, in words that stay true while the line is there: what the instance answered then
    (a full fine-tune saves much later than a LoRA), and a lost answer is not a refusal. */
export function askLine(s: RemoteBlock['ask'], now: number): { text: string; tone: 'info' | 'err' } | null {
  if (!s) return null
  const name = s.what === 'save' ? 'Save now' : 'Sample now'
  const when = agoText(s.at, now)
  if (s.state === 'sending') return { text: `${name}: asking the instance.`, tone: 'info' }
  const asked = `${name} was asked for${when ? ` ${when}` : ''}.`
  if (s.state === 'sent') return { text: `${asked} The instance answered: ${s.note ?? ''}`, tone: 'info' }
  if (s.state === 'unknown') return { text: `${asked} ${s.note ?? ''}${s.error ? ` (${s.error})` : ''}`, tone: 'info' }
  return { text: `${name}: the instance refused${s.error ? `: ${s.error}` : ''}${when ? ` (${when})` : ''}`, tone: 'err' }
}

export function queuedLine(r: Pick<RemoteBlock, 'queued' | 'waiting_for_download'>): string {
  if (r.waiting_for_download) return 'Waiting for a download on this instance to finish before the next look.'
  if (r.queued) return 'The next look at the instance is queued.'
  return ''
}

// ---------------------------------------------------------------- downloads

export const DOWNLOAD_KINDS: { id: string; label: string; help: string }[] = [
  { id: 'logs', label: 'Logs', help: 'train.log and the settings' },
  { id: 'probes', label: 'Probe pictures', help: 'the likeness probe images' },
  { id: 'samples', label: 'Sample pictures', help: 'the sample images' },
  { id: 'maps', label: 'Maps', help: 'the attention and region maps' },
  { id: 'best', label: 'Best LoRA', help: 'the best-likeness LoRA file' },
  { id: 'loras', label: 'All LoRA files', help: 'every saved LoRA (large)' },
  { id: 'states', label: 'Training state', help: 'to continue the run later (large, on its own)' }
]
export const DEFAULT_KINDS = ['logs', 'probes', 'samples', 'best']

/** The kinds a press may send: any set, but `states` only alone (the server refuses otherwise). */
export function kindsToSend(picked: string[]): string[] {
  const set = DOWNLOAD_KINDS.map((k) => k.id).filter((k) => picked.includes(k))
  return set.includes('states') ? ['states'] : set
}

function sizeShort(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return ''
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`
}

export function downloadPercent(d: RemoteDownload): number | null {
  if (d.bytes_total && d.bytes_total > 0 && d.bytes_done != null) return Math.max(0, Math.min(100, Math.round((100 * d.bytes_done) / d.bytes_total)))
  if (d.files_total && d.files_total > 0 && d.files_done != null) return Math.max(0, Math.min(100, Math.round((100 * d.files_done) / d.files_total)))
  return null
}

export function downloadLine(d: RemoteDownload): string {
  const what = d.kinds?.length ? ` (${d.kinds.join(', ')})` : ''
  const files = d.files_total != null ? `${groupInt(d.files_done ?? 0)} of ${groupInt(d.files_total)} files` : ''
  const bytes = d.bytes_total ? `${sizeShort(d.bytes_done ?? 0)} of ${sizeShort(d.bytes_total)}` : ''
  const amount = [files, bytes].filter(Boolean).join(', ')
  const drive = d.to === 'drive'
  const noun = drive ? 'upload to Google Drive' : 'download'
  if (d.state === 'starting') return `Starting the ${noun}${what}`
  if (d.state === 'running') return `${drive ? 'Uploading to Google Drive' : 'Downloading'}${what}${amount ? `: ${amount}` : ''}`
  if (d.state === 'done') return `${drive ? 'Uploaded to Google Drive' : 'Downloaded'}${what}${amount ? `: ${amount}` : ''}`
  if (d.state === 'refused') return `The ${noun} was refused${d.error ? `: ${d.error}` : ''}`
  return `The ${noun} failed${d.error ? `: ${d.error}` : ''}`
}

// ---------------------------------------------------------------- a file the relay has not fetched yet

export interface PendingInfo {
  retryAfter: number
  queued: boolean
  waitingForDownload: boolean
}

export type FileOutcome =
  | { state: 'ready' }
  | { state: 'failed'; message: string; retryAfter: number }
  | { state: 'refused'; message: string }
  | { state: 'timeout' }
  | { state: 'aborted' }

export type ProbeResult = { state: 'ready' } | { state: 'pending'; info: PendingInfo } | { state: 'failed'; message: string; retryAfter: number } | { state: 'refused'; message: string }

const PENDING_FALLBACK_S = 2
const FAILED_FALLBACK_S = 30

async function jsonOf(r: Response): Promise<{ message?: string; retry_after?: number; queued?: boolean; waiting_for_download?: boolean }> {
  try {
    const v = await r.json()
    return v && typeof v === 'object' ? v : {}
  } catch {
    return {}
  }
}

/** One look at a file route: 200 ready, 202 pending (Retry-After), 503 failed, anything else refused. A 200's body is not read. */
export async function probeFile(url: string, fetchFn: typeof fetch, signal?: AbortSignal): Promise<ProbeResult> {
  const ctl = new AbortController()
  const off = () => ctl.abort()
  signal?.addEventListener('abort', off)
  try {
    const r = await fetchFn(url, { cache: 'no-store', signal: ctl.signal })
    if (r.status === 200) {
      try {
        await r.body?.cancel() // the headers are the answer; a 4 GB LoRA is not read here
      } catch {
        /* nothing to cancel */
      }
      return { state: 'ready' }
    }
    const body = await jsonOf(r)
    const header = Number(r.headers.get('Retry-After'))
    const retry = Number.isFinite(header) && header > 0 ? header : body.retry_after
    if (r.status === 202) {
      return { state: 'pending', info: { retryAfter: retry && retry > 0 ? retry : PENDING_FALLBACK_S, queued: !!body.queued, waitingForDownload: !!body.waiting_for_download } }
    }
    if (r.status === 503) return { state: 'failed', message: body.message || 'The instance could not send this file.', retryAfter: retry && retry > 0 ? retry : FAILED_FALLBACK_S }
    return { state: 'refused', message: body.message || `The server answered ${r.status}` }
  } finally {
    signal?.removeEventListener('abort', off)
  }
}

export interface AwaitOptions {
  fetchFn?: typeof fetch
  sleep?: (ms: number) => Promise<void>
  /** Give up waiting after this long (the page offers Try again). */
  maxWaitMs?: number
  signal?: AbortSignal
  onPending?: (info: PendingInfo) => void
}

export const FILE_WAIT_MS = 5 * 60_000

/** Ask for a fleet run's file until it is kept on this PC: 202 pending is asked again after its Retry-After. */
export async function awaitFile(url: string, o: AwaitOptions = {}): Promise<FileOutcome> {
  const fetchFn = o.fetchFn ?? ((u, i) => fetch(u, i))
  const sleep = o.sleep ?? ((ms: number) => new Promise<void>((res) => setTimeout(res, ms)))
  const limit = o.maxWaitMs ?? FILE_WAIT_MS
  let waited = 0
  for (;;) {
    if (o.signal?.aborted) return { state: 'aborted' }
    let p: ProbeResult
    try {
      p = await probeFile(url, fetchFn, o.signal)
    } catch (e) {
      if (o.signal?.aborted) return { state: 'aborted' }
      return { state: 'failed', message: e instanceof Error ? e.message : 'The request failed', retryAfter: FAILED_FALLBACK_S }
    }
    if (p.state !== 'pending') return p
    o.onPending?.(p.info)
    const ms = Math.max(500, p.info.retryAfter * 1000)
    waited += ms
    if (waited > limit) return { state: 'timeout' }
    await sleep(ms)
  }
}

export function pendingText(info: PendingInfo | null): string {
  if (!info) return 'Fetching it from the instance.'
  if (info.waitingForDownload) return 'Waiting for a download on the instance to finish.'
  if (info.queued) return 'Queued to be fetched from the instance.'
  return 'Fetching it from the instance.'
}

/** A file url of a run on a vast.ai instance (the id is one path segment, "fleet%3A<key>"). */
export function isFleetFileUrl(url: string): boolean {
  return /\/api\/v1\/runs\/fleet(:|%3A)/i.test(url)
}

// ---------------------------------------------------------------- start keys

const KEY_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'

/** A fresh start key: 8 to 80 of A-Za-z0-9_- (the Fleet routes' rule), one per press. */
export function newStartKey(random: () => number = Math.random): string {
  const bytes = globalThis.crypto?.getRandomValues ? globalThis.crypto.getRandomValues(new Uint8Array(24)) : null
  let s = 'ui-'
  for (let i = 0; i < 24; i++) s += KEY_CHARS[(bytes ? bytes[i] : Math.floor(random() * 256)) % KEY_CHARS.length]
  return s
}

export const START_KEY_OK = /^[A-Za-z0-9_-]{8,80}$/

/**
 * One start key per press. The key is kept while the answer is unknown (a lost connection: the same press may be sent
 * again and the server answers the first one), and dropped once the server answered, so the next press has its own.
 */
export class KeyHolder {
  private k: string | null = null
  constructor(private readonly make: () => string = () => newStartKey()) {}

  async run<T>(fn: (key: string) => Promise<T>): Promise<T> {
    const key = (this.k ??= this.make())
    try {
      const r = await fn(key)
      this.k = null
      return r
    } catch (e) {
      // the server answered: done with this key, except a repeat that is still on its way (409 in_progress)
      if (e instanceof ApiError && e.code !== 'in_progress') this.k = null
      throw e
    }
  }
}
