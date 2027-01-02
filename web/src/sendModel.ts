// Phase 6, slice S4: Send to vast.ai from Train (docs/new-ui-contract-p6-send.md) as plain functions and calls (tested).
import { ApiError, getJson, sendJson } from './api'
import { keyedPost, type Pressed } from './useGpus'
import { LOCAL_REASON, type Gate, type Offer, type Outcome, perHour, pressOutcome } from './gpusModel'

const API = '/api/v1/sends'

// ---------------------------------------------------------------- types

export interface SendTargetInstance {
  id: number
  gpu_name: string
  num_gpus: number | null
  gpu_ram_mb: number | null
  per_hour: number | null
  dph_total: number | null
  storage_per_hour: number | null
  status: string
  label: string | null
  ours: boolean
  is_rulz: boolean
  free_gb: number | null
  version: string | null
  job: string | null
  waiting: number | null
  sends: number | null
  selectable: boolean
  needs_start: boolean
  why: string
  route: string
}

export interface SendTargets {
  local: boolean
  key: boolean
  instances: SendTargetInstance[]
  rent: { available: boolean; why: string; offers_route: string; mode: string; route: string }
  version_here: string | null
}

export type SendTarget = { kind: 'instance'; id: number } | { kind: 'rent'; offer_id: number; bid?: number }

export interface PreviewFile {
  key: string
  name: string
  path: string | null
  keys: string[] | number | null
  bytes: number | null
  kind: 'file' | 'folder' | 'link'
  standard: { file: string; repo: string } | null
  source: Record<string, unknown> | null
  options: { key: string; label: string }[]
  default: string | null
}

export interface PreviewDataset {
  name: string
  /** Null for a zip of Google Drive whose folder is not on this PC. */
  path: string | null
  files: number | null
  bytes: number | null
  kind: 'folder' | 'hf_zip'
  /** `store` "drive": a zip in Google Drive, with `encrypted` and `cache` (a saved cache comes with it). */
  source: { repo_type?: string; repo_id?: string; path?: string; commit?: string; size?: number; store?: 'drive'; uid?: string; name?: string; encrypted?: boolean; cache?: boolean } | null
  uploads: boolean | number | null
  /** The server's words for where a zip of Google Drive comes from. */
  label?: string
}

export interface AfterOption { key: 'stop' | 'destroy' | 'leave' | string; label: string; available: boolean; why: string }
/** What the dialog says about the machine's own start-up timer (the sentences are the server's: rulz_boot's). `armed.text` with "{minutes}"
 *  in it follows the idle minutes (max(floor, idle minutes), as rulz_boot.wait_minutes); without it the text is final. */
export interface AfterTimer { floor: number; leave: string; armed: { text: string; warn: boolean; follows_idle: boolean } | null }

export interface RentPreviewTarget { kind: 'rent'; offer: Record<string, unknown>; bid: number | null; price_per_hour: number | null; disk_gb: number | null; can_send: boolean; why: string; route: string; warnings?: string[] }
export type InstancePreviewTarget = SendTargetInstance & { kind?: 'instance' }
export type PreviewTarget = InstancePreviewTarget | RentPreviewTarget
export const isRentTarget = (t: PreviewTarget): t is RentPreviewTarget => t.kind === 'rent'

/** What a send would take along, as every cloud's preview says it (sendroutes.plan_view). */
export interface PlanView {
  preview: string
  expires_in: number
  job: string
  uploads_hash: string
  needs_confirm: boolean
  datasets: PreviewDataset[]
  files: PreviewFile[]
  changes: { key: string; old: unknown; new: unknown; reason: string }[]
  blockers: { key: string; path: string; reason: string }[]
  notes: string[]
  datasets_upload_bytes: number
  datasets_disk_bytes: number
  files_bytes: number
  link_bytes: number
  warnings: string[]
  zip_notes: string[]
  upload_text: string
  bucket: { default: string | null; signed_in: boolean | null }
  can_send: boolean
  local: boolean
}

export interface SendPreview extends PlanView {
  gpus: unknown
  target: PreviewTarget
  assumed_mbps: number | null
  after: { options: AfterOption[]; default: string; idle_minutes: number; note: string; timer?: AfterTimer | null }
  cost: { per_hour: number | null; disk_per_hour: number | null; adds_per_hour: number | null; credit: number | null; burn_per_hour: number | null; hours_now: number | null; hours_after: number | null; run_hours: number | null; run_cost: number | null; note: string }
  update: { version_here: string | null }
}

export type StepState = 'waiting' | 'going' | 'done' | 'failed' | 'skipped'
export interface SendStep { key: string; label: string; state: StepState; text: string | null; frac: number | null; started: number | null; ended: number | null }
export type SendState = 'going' | 'waiting' | 'running' | 'done' | 'failed' | 'cancelled' | 'interrupted'

export interface Send {
  id: string
  job: string
  created: number
  instance: number | null
  label: string | null
  after: 'stop' | 'destroy' | 'leave'
  idle_minutes: number | null
  state: SendState
  step: string | null
  steps: SendStep[]
  error: string | null
  warnings: string[]
  per_hour: number | null
  rented: boolean
  started: number | null
  run_id: string | null
  entry: unknown
  countdown: number | null
  action: 'stop' | 'destroy' | null
  result: unknown
  origin: 'this_pc' | 'other_device' | 'unknown'
  actions: { cancel: boolean; retry: boolean; keep: boolean; dismiss: boolean; after: boolean; destroy: boolean }
  destroy_why?: string
}

export interface SendsAnswer { available: boolean; why?: string; local: boolean; runs_here: boolean; sends: Send[] }

// ---------------------------------------------------------------- reads

export const sendCalls = {
  targets: (): Promise<SendTargets> => getJson<SendTargets>(`${API}/targets`),
  list: (active: boolean): Promise<SendsAnswer> => getJson<SendsAnswer>(`${API}?active=${active ? 1 : 0}`),
  preview: (id: string, rev: number, target: SendTarget | null): Promise<SendPreview> =>
    sendJson<SendPreview>('POST', `${API}/preview`, { id, rev, ...(target ? { target } : {}) }),
  cancel: (sid: string, instance_action: 'keep' | 'stop') => sendJson<{ send: Send }>('POST', `${API}/${encodeURIComponent(sid)}/cancel`, { confirm: true, instance_action }),
  retry: (sid: string) => sendJson<{ send: Send }>('POST', `${API}/${encodeURIComponent(sid)}/retry`),
  keep: (sid: string) => sendJson<{ send: Send }>('POST', `${API}/${encodeURIComponent(sid)}/keep`),
  setAfter: (sid: string, after: 'stop' | 'leave') => sendJson<{ send: Send }>('POST', `${API}/${encodeURIComponent(sid)}/after`, { after }),
  destroy: (sid: string) => sendJson<{ send: Send }>('POST', `${API}/${encodeURIComponent(sid)}/after/destroy`, { confirm: true }),
  dismiss: (sid: string) => sendJson<{ ok: boolean; id: string }>('POST', `${API}/${encodeURIComponent(sid)}/dismiss`),
  hfState: (withBuckets: boolean): Promise<HfState> => getJson<HfState>(`${API}/hf/state${withBuckets ? '?buckets=1' : ''}`),
  hfLogin: (token: string) => sendJson<{ signed_in: boolean; user: string | null }>('POST', `${API}/hf/login`, { token }),
  hfCheck: (bucket: string, saveDefault: boolean): Promise<HfBucketCheck> => sendJson<HfBucketCheck>('POST', `${API}/hf/bucket`, { bucket, save_default: saveDefault }),
  hfCreate: (bucket: string) => sendJson<{ bucket: string; created: boolean; private: boolean; message: string }>('POST', `${API}/hf/buckets`, { bucket, confirm: true })
}

// ---------------------------------------------------------------- the Hugging Face bucket

export interface HfState { signed_in: boolean | null; default: string | null; buckets: { id: string; private: boolean | null }[]; local: boolean; error: string | null }
export interface HfBucketCheck { bucket: string; exists: boolean; private: boolean | null; saved_default: boolean; error: string | null; warning: string | null }

/** owner/name as the server reads it (sendroutes.BUCKET_RE). */
export const BUCKET_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/
export const bucketValid = (s: string): boolean => BUCKET_RE.test(s.trim())

export const HF_SIGN_IN_LOCAL = 'Signing in to Hugging Face needs a browser on this PC.'

/** What the bucket check came to, in words, and whether the bucket can be created (it does not exist). */
export function bucketCheckText(c: HfBucketCheck): { text: string; tone: 'ok' | 'warn' | 'err'; canCreate: boolean } {
  if (c.error) return { text: c.error, tone: 'err', canCreate: false }
  if (!c.exists) return { text: `${c.bucket} does not exist yet.`, tone: 'warn', canCreate: true }
  if (c.private === false) return { text: `Using ${c.bucket}. ${c.warning || 'It is a public bucket: anyone with the link can download your model files.'}`, tone: 'warn', canCreate: false }
  return { text: `Using ${c.bucket}.${c.saved_default ? ' Saved as your default bucket.' : ''}`, tone: 'ok', canCreate: false }
}

/** The words above the bucket box for the sign-in state: none while it is unknown. */
export function hfSignInNote(signed: boolean | null, local: boolean): string {
  if (signed !== false) return ''
  return local ? 'Not signed in to Hugging Face. Paste an access token with write access: it is used once and not kept by this page.' : `Not signed in to Hugging Face. ${HF_SIGN_IN_LOCAL}`
}

// ---------------------------------------------------------------- what the person picked

/** How each file goes up, and what was confirmed about it. */
export interface FileChoice {
  /** "f<n>": "upload" | "bucket" | "standard" */
  choices: Record<string, string>
  bucket: string
  bucketConfirmed: boolean
  confirmUploads: boolean
}

export interface SendChoice extends FileChoice {
  after: string
  idleMinutes: number
}

/** Each file's default way (none when it has none: the person must pick). */
export function firstChoice(p: PlanView): FileChoice {
  const choices: Record<string, string> = {}
  for (const f of p.files) if (f.default) choices[f.key] = f.default
  return { choices, bucket: p.bucket?.default ?? '', bucketConfirmed: false, confirmUploads: false }
}

/** The starting choices of a preview: its files' and the after-run default. */
export function initialChoice(p: SendPreview): SendChoice {
  return { ...firstChoice(p), after: p.after?.default ?? 'stop', idleMinutes: p.after?.idle_minutes ?? 60 }
}

export const IDLE_MIN = 10
export const IDLE_MAX = 1440
export const clampIdle = (n: number): number => (Number.isFinite(n) ? Math.max(IDLE_MIN, Math.min(IDLE_MAX, Math.round(n))) : 60)

/** The line about the machine's own start-up timer under the after-run choice: what the server said for this target and choice, with the
 *  minutes put in as the idle field stands (the idle minutes the send will use, never under the server's floor). null: nothing to say. */
export function timerLine(p: SendPreview, c: SendChoice): { text: string; warn: boolean } | null {
  const t = p.after?.timer
  if (!t) return null
  if (c.after === 'leave') return t.leave ? { text: t.leave, warn: false } : null
  const a = t.armed
  if (!a || !a.text) return null
  const minutes = Math.max(t.floor, clampIdle(c.idleMinutes))
  return { text: a.follows_idle ? a.text.split('{minutes}').join(String(minutes)) : a.text, warn: a.warn }
}

/** The route a send goes to: a running instance (any device), a stopped one (this PC) or a rent (this PC). */
export function sendRoute(p: SendPreview): { path: string; local: boolean; kind: 'send' | 'start' | 'rent' } {
  if (isRentTarget(p.target)) return { path: `${API}/rent`, local: true, kind: 'rent' }
  const t = p.target
  return t.needs_start ? { path: `${API}/start`, local: true, kind: 'start' } : { path: API, local: false, kind: 'send' }
}

/** What the dialog's last button does, in its own words: a send that starts to cost money says so, with the price. */
export function sendLabel(p: SendPreview): string {
  const kind = sendRoute(p).kind
  if (kind === 'rent') {
    const price = (p.target as RentPreviewTarget).price_per_hour
    return price == null ? 'Rent and send' : `Rent for ${perHour(price)} and send`
  }
  return kind === 'start' ? 'Start and send' : 'Send'
}

/** Why the Send button is off (empty: it can be pressed), in the order the person can fix them. */
/** The planner's blocker reasons (shared with the classic page) in the new UI's words; others are shown as given. */
/** The reasons the plan words for a zip of Google Drive: it sends them under the setting that named the dataset. */
const ZIP_REASON = /Google Drive zip|zip in Google Drive/

/** Where the send dialog also shows a blocker: at a dataset or at the LoRA to continue from, both named by its path (a
 *  path of this PC is not such a name). Null: only in the list at the top. */
export function blockerPlace(b: { key: string; path: string; reason: string }): 'dataset' | 'lora' | null {
  const named = !!b.path && !/[\\/]/.test(b.path)
  if (b.key === 'datasets' || (named && ZIP_REASON.test(b.reason))) return 'dataset'
  return b.key === 'resume_from' && named ? 'lora' : null
}

export function blockerText(b: { key: string; path: string; reason: string }): string {
  const r = b.reason || ''
  if (r === 'empty path') return b.key === 'dataset_dir' ? 'No dataset is picked. Pick one on the Train page first.' : `${b.key} is empty.`
  if (r === 'missing dataset folder') return `The dataset folder is not on this PC (${b.key}).`
  if (r === 'missing file or folder') return `A file or folder in the settings is not on this PC (${b.key}).`
  if (r === 'model link not checked yet') return 'The model link has not been checked yet. Check it on the Train page first.'
  // a dataset or the LoRA to continue from: the reason is about the one that path names
  if (blockerPlace(b) && b.path && r) return `${b.path}: ${r}`
  return r || 'Something in the settings blocks the send.'
}

export function sendBlocked(p: SendPreview, c: SendChoice, local: boolean, rentLock: string | null): string {
  const route = sendRoute(p)
  if (route.local && !local) return LOCAL_REASON
  if (route.kind === 'rent' && rentLock) return rentLock
  if (!p.can_send) return p.target.why || 'This cannot be sent now.'
  if (p.blockers.length) return blockerText(p.blockers[0])
  const files = filesBlocked(p, c, 'the instance')
  if (files) return files
  const after = p.after.options.find((o) => o.key === c.after)
  if (after && !after.available) return after.why || 'That after-run choice is not available.'
  return ''
}

/** What is still to be chosen or confirmed about the files that go to `place` (empty: nothing). */
export function filesBlocked(p: PlanView, c: FileChoice, place: string): string {
  const missing = p.files.find((f) => !c.choices[f.key])
  if (missing) return `Choose how ${missing.name} gets to ${place}.`
  if (p.files.some((f) => c.choices[f.key] === 'bucket')) {
    if (!c.bucket.trim()) return 'Name the Hugging Face bucket.'
    if (!bucketValid(c.bucket)) return 'A bucket is named owner/name.'
    if (!c.bucketConfirmed) return 'Confirm the Hugging Face bucket.'
  }
  if (p.needs_confirm && !c.confirmUploads) return 'Confirm the uploads: tick "Upload these files" under Uploads.'
  return ''
}

/** What identifies one send press: the same fingerprint after no answer keeps the key, any change takes a new one. */
export function sendFingerprint(p: SendPreview, c: SendChoice): string {
  return JSON.stringify([p.preview, p.uploads_hash, sendTargetOf(p), c.choices, c.bucket, c.bucketConfirmed, c.confirmUploads, c.after, c.idleMinutes])
}

export function sendTargetOf(p: SendPreview): SendTarget {
  const t = p.target
  if (isRentTarget(t)) {
    const o = t.offer as { id?: number } | undefined
    return { kind: 'rent', offer_id: Number(o?.id ?? 0), ...(t.bid != null ? { bid: t.bid } : {}) }
  }
  return { kind: 'instance', id: t.id }
}

/** The part of a send press that every cloud takes: the plan that was shown, and what was chosen and confirmed about its files. */
export function filesBody(p: PlanView, c: FileChoice, key: string): Record<string, unknown> {
  const usesBucket = p.files.some((f) => c.choices[f.key] === 'bucket')
  return {
    confirm: true, start_key: key, preview: p.preview, uploads_hash: p.uploads_hash, confirm_uploads: p.needs_confirm ? c.confirmUploads : false, choices: c.choices,
    ...(usesBucket ? { bucket: c.bucket.trim(), bucket_confirmed: c.bucketConfirmed } : {})
  }
}

/** The body of the send press (everything the contract names; `price` and `shown` only on their routes). */
export function sendBody(p: SendPreview, c: SendChoice, key: string): Record<string, unknown> {
  const route = sendRoute(p)
  const body: Record<string, unknown> = { ...filesBody(p, c, key), target: sendTargetOf(p), after: c.after, idle_minutes: clampIdle(c.idleMinutes) }
  if (route.kind === 'start') {
    const t = p.target as InstancePreviewTarget
    body.shown = { status: t.status, dph_total: t.dph_total }
  }
  if (isRentTarget(p.target)) body.price = p.target.price_per_hour
  return body
}

export interface SendAnswer { state: 'sent' | 'pending'; send?: Send; message?: string; repeat?: boolean }

export function postSend(p: SendPreview, c: SendChoice): Promise<Pressed<SendAnswer>> {
  const route = sendRoute(p)
  return keyedPost<SendAnswer>('send', sendFingerprint(p, c), route.path, (key) => sendBody(p, c, key))
}

// ---------------------------------------------------------------- what a press came to

export type SendResult =
  | { kind: 'sent'; send: Send | null; text: string }
  | { kind: 'pending'; send: Send | null; text: string }
  | { kind: 'uncertain'; send: Send | null; text: string }
  | { kind: 'unknown'; text: string }
  | { kind: 'changed'; text: string }
  | { kind: 'refused'; text: string }
  | { kind: 'no_answer'; text: string }
  | { kind: 'local_only'; text: string }

/** Words and next step for a press. `uncertain` and `unknown` are final: the send is never sent again from this dialog. */
export function sendResult(r: Pressed<SendAnswer>): SendResult {
  if (!r.error) {
    const a = r.answer
    if (r.outcome === 'pending' || a?.state === 'pending') return { kind: 'pending', send: a?.send ?? null, text: a?.message || 'The send may have started. It is being looked for: see the sends list.' }
    return { kind: 'sent', send: a?.send ?? null, text: a?.message || 'Sent. It moves on by itself; the steps show below.' }
  }
  const e = r.error as ApiError
  const body = (e.body && typeof e.body === 'object' ? e.body : {}) as { state?: string; send?: Send }
  if (e.status === 409 && body.state === 'uncertain') {
    return { kind: 'uncertain', send: body.send ?? null, text: 'The send exists although the server could not say how it went (it may have rented or started). Look at it below. It is never sent again from here.' }
  }
  if (r.outcome === 'unknown') return { kind: 'unknown', text: 'No clear answer came after the send may have gone. Look at the sends list before doing anything else: it is not sent again.' }
  if (r.outcome === 'local_only') return { kind: 'local_only', text: LOCAL_REASON }
  if (r.outcome === 'no_answer') return { kind: 'no_answer', text: 'No answer came, so it may have gone through. Press the same button again to ask once more: it is not done twice.' }
  if (r.outcome === 'busy') return { kind: 'no_answer', text: 'The first press is still on its way. Wait a moment, then press the same button again.' }
  if (e.status === 409 && (e.code === 'changed' || e.code === 'preview_gone' || e.code === 'price_changed' || e.code === 'search_again')) {
    return { kind: 'changed', text: `${e.message} Look at the plan again before sending.` }
  }
  return { kind: 'refused', text: e.message || 'It was refused: nothing was sent.' }
}

/** A final result: the dialog shows the send and offers no second Send. */
export const isFinalResult = (r: SendResult): boolean => r.kind === 'sent' || r.kind === 'uncertain' || r.kind === 'unknown' || r.kind === 'pending'

export { pressOutcome }

// ---------------------------------------------------------------- targets

/** Whether an instance can be picked from this browser: a stopped one needs this PC. */
export function instanceGate(i: SendTargetInstance, local: boolean): Gate {
  if (!i.selectable) return { disabled: true, reason: i.why || 'This instance cannot take a send now.' }
  if (i.needs_start && !local) return { disabled: true, reason: LOCAL_REASON }
  return { disabled: false, reason: '' }
}

export function instanceTitle(i: SendTargetInstance): string {
  return `${i.num_gpus && i.num_gpus > 1 ? `${i.num_gpus} x ` : ''}${i.gpu_name}${i.label ? `, ${i.label}` : ''}`
}

export function instanceNote(i: SendTargetInstance): string {
  const bits = [`Instance ${i.id}`, i.status]
  if (i.needs_start) bits.push('stopped: starting it costs money again')
  if (i.free_gb != null) bits.push(`${Math.round(i.free_gb)} GB free`)
  if (i.version) bits.push(`Trainer ${i.version}`)
  if (i.job) bits.push(`running ${i.job}`)
  if (i.waiting) bits.push(`${i.waiting} waiting`)
  return bits.join(' · ')
}

/** The rent choice: whether "Rent one that fits" can be used from here, and why not. */
export function rentGateForSend(t: SendTargets, local: boolean, lock: string | null): Gate {
  if (!local) return { disabled: true, reason: LOCAL_REASON }
  if (!t.rent.available) return { disabled: true, reason: t.rent.why || 'Renting is not available.' }
  if (lock) return { disabled: true, reason: lock }
  return { disabled: false, reason: '' }
}

export function chooseOfferGate(o: Offer, local: boolean, lock: string | null): Gate {
  if (!local) return { disabled: true, reason: LOCAL_REASON }
  if (lock) return { disabled: true, reason: lock }
  if (!o.can_rent) return { disabled: true, reason: o.why_not || 'It cannot be rented now.' }
  return { disabled: false, reason: '' }
}

// ---------------------------------------------------------------- progress

export const ACTIVE_STATES: SendState[] = ['going', 'waiting', 'running']
export const POLL_MS = 2000

export const isActiveSend = (s: Send): boolean => ACTIVE_STATES.includes(s.state)

/** How long a failed read waits before the next one, while the last answer held an active send. */
export const POLL_RETRY_MS = 5000

/** Poll every 2 s while a send is active and the page is shown; null: stop (nothing active, or the page is hidden). */
export function pollDelay(sends: Send[] | null, hidden: boolean): number | null {
  if (hidden || !sends) return null
  return sends.some(isActiveSend) ? POLL_MS : null
}

export const STEP_LABEL: Record<string, string> = {
  rent: 'Rent', boot: 'Boot', reach: 'Reach', setup: 'Set up', update: 'Update the Trainer', files: 'Files', datasets: 'Datasets', check: 'Check', queue: 'Queue', run: 'Run', download: 'Download', cache: 'Save dataset caches', after: 'After the run'
}

/** The step to show on one line: the one going, else the first waiting, else the last. */
export function currentStep(s: { steps: SendStep[] }): SendStep | null {
  return s.steps.find((x) => x.state === 'going') ?? s.steps.find((x) => x.state === 'failed') ?? s.steps.find((x) => x.state === 'waiting') ?? s.steps[s.steps.length - 1] ?? null
}

export function countdownText(seconds: number | null, action: Send['action']): string {
  if (seconds == null || seconds < 0 || !action) return ''
  const m = Math.floor(seconds / 60)
  const s = Math.round(seconds % 60)
  return `${action === 'destroy' ? 'Destroys' : 'Stops'} the instance in ${m ? `${m} min ` : ''}${String(s).padStart(m ? 2 : 1, '0')} s unless you keep it`
}

export function stateWord(s: SendState): string {
  return { going: 'Sending', waiting: 'Waiting', running: 'Running', done: 'Done', failed: 'Failed', cancelled: 'Cancelled', interrupted: 'Interrupted' }[s]
}

export const sendRunHref = (s: Send): string | null => (s.run_id ? `/app/runs/${encodeURIComponent(s.run_id)}` : null)

export const fmtBytes = (n: number | null | undefined): string => {
  if (n == null || !Number.isFinite(n) || n < 0) return ''
  if (n < 1024 * 1024) return `${Math.max(1, Math.round(n / 1024))} KB`
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`
  return `${(n / 1024 ** 3).toFixed(2)} GB`
}

export type { Outcome }
