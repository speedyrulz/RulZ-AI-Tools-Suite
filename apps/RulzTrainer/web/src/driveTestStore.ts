// Starting a LoRA test with a LoRA of Google Drive (docs/drive-to-rentals-contract.md, section 14). Such a start is a job:
// the instance first fetches the files, then the test starts. It is followed here, outside the Test LoRAs panel, so closing
// the panel does not stop it; after a page reload the panel picks a running one up again (GET /tests/starts). The other
// starts stay in testStore.ts.
import { ApiError, getJson, sendJson } from './api'
import { dropForm, savedForm, StartNote } from './testStore'
import { toast } from './toast'
import { Draft, DriveStartJob, StartAnswer, StartAttempt, StartOutcome, draftOf, draftSig, interpretStart, interpretStartError } from './testsModel'

export const DRIVE_POLL_MS = 1000
export const DRIVE_RETRY_MS = 5000
const HIDDEN_MS = 5000

export interface FollowedStart {
  job: DriveStartJob
  /** The draft this page sent for it; null for one picked up again after a reload. */
  sig: string | null
  /** Why it cannot be followed or cancelled now. */
  problem: string | null
  /** The server does not know it any more: it is not asked again. */
  gone: boolean
  cancelBusy: boolean
}

export interface DriveSnap { pressing: boolean; note: StartNote | null; starts: FollowedStart[] }

let snap: DriveSnap = { pressing: false, note: null, starts: [] }
const subs = new Set<() => void>()
const timers = new Map<string, ReturnType<typeof setTimeout>>()
let attempt = new StartAttempt()
/** The open panel: a start that ends well moves it to the test. */
let watcher: ((job: DriveStartJob) => void) | null = null
/** Raised by a reset: answers to what was asked before it are dropped. */
let generation = 0

const set = (patch: Partial<DriveSnap>): void => {
  snap = { ...snap, ...patch }
  subs.forEach((f) => f())
}
export const driveSnap = (): DriveSnap => snap
export const subscribeDrive = (f: () => void): (() => void) => {
  subs.add(f)
  return () => { subs.delete(f) }
}

/** For the tests. */
export function resetDriveStore(): void {
  generation++
  timers.forEach((t) => clearTimeout(t))
  timers.clear()
  attempt = new StartAttempt()
  watcher = null
  snap = { pressing: false, note: null, starts: [] }
  subs.clear()
}

export function watchDriveStarts(f: (job: DriveStartJob) => void): () => void {
  watcher = f
  return () => { if (watcher === f) watcher = null }
}

export const startRunning = (j: Pick<DriveStartJob, 'state'>): boolean => j.state === 'fetching' || j.state === 'starting'

const msg = (e: unknown): string => (e instanceof Error && e.message ? e.message : 'The request failed')
const find = (id: string): FollowedStart | undefined => snap.starts.find((s) => s.job.id === id)
const patch = (id: string, p: Partial<FollowedStart>): void => set({ starts: snap.starts.map((s) => (s.job.id === id ? { ...s, ...p } : s)) })
const stopTimer = (id: string): void => {
  const t = timers.get(id)
  if (t != null) clearTimeout(t)
  timers.delete(id)
}

/** The key of the press that made this start is not needed any more: the next press is a new one. */
function release(sig: string | null): void {
  if (sig != null && attempt.holds(sig)) attempt.reset()
}

/** The form a start was made from is taken by it, unless something else was set up in the panel meanwhile: then
 *  false. A start picked up after a reload is not known by its form: the form stays, and that is no reason to stay there. */
function takeForm(sig: string | null): boolean {
  const f = savedForm()
  if (!f || sig == null) return true
  if (draftSig(draftOf(f.state).draft) !== sig) return false
  dropForm()
  return true
}

/** The job has ended. 'unknown' keeps the key: pressing Start again for the same draft gets this job back, not a second test. */
function finish(s: FollowedStart): void {
  const j = s.job
  stopTimer(j.id)
  if (j.state !== 'unknown') release(s.sig)
  if (j.state === 'started') {
    const mine = takeForm(s.sig)
    toast(j.message || 'The test has started.', 'ok')
    // a panel in which another test is being set up stays open; the start's line links to the test
    if (mine && watcher && j.test_id && j.url) {
      set({ starts: snap.starts.filter((x) => x.job.id !== j.id) })
      watcher(j)
    }
  } else if (!watcher) {
    if (j.state === 'failed') toast(`Not started: ${j.error ?? 'the test could not be started.'}`, 'error')
    if (j.state === 'unknown') toast(j.message || 'The test may have started.', 'info')
  }
}

function schedule(id: string, ms: number): void {
  stopTimer(id)
  timers.set(id, setTimeout(() => { timers.delete(id); void poll(id) }, ms))
}

/** A newer state of a followed job. One that has ended stays as it ended (a late answer is older news). */
function apply(job: DriveStartJob): void {
  const s = find(job.id)
  if (!s || !startRunning(s.job)) return
  const next = { ...s, job, problem: null }
  patch(job.id, next)
  if (startRunning(job)) schedule(job.id, DRIVE_POLL_MS)
  else finish(next)
}

async function poll(id: string): Promise<void> {
  if (typeof document !== 'undefined' && document.visibilityState === 'hidden') { schedule(id, HIDDEN_MS); return }
  const g = generation
  try {
    const job = await getJson<DriveStartJob>(`/api/v1/tests/starts/${encodeURIComponent(id)}`)
    if (g === generation) apply(job)
  } catch (e) {
    const s = find(id)
    if (g !== generation || !s || !startRunning(s.job)) return
    if (e instanceof ApiError && e.status === 404) {
      stopTimer(id)
      release(s.sig)
      patch(id, { gone: true, problem: e.message, cancelBusy: false })
      return
    }
    patch(id, { problem: `It could not be followed: ${msg(e)}. Trying again.` })
    schedule(id, DRIVE_RETRY_MS)
  }
}

/** Follow a job from now on. One already followed only takes the newer state. */
function follow(job: DriveStartJob, sig: string | null): void {
  const s = find(job.id)
  if (s) {
    if (sig != null && s.sig == null) patch(job.id, { sig })
    if (startRunning(s.job)) apply(job)
    // the same press again after it ended: said again as it ended (an 'unknown' one stays where it is)
    return
  }
  const fresh: FollowedStart = { job, sig, problem: null, gone: false, cancelBusy: false }
  // the ended ones about this instance are old news now
  set({ starts: [...snap.starts.filter((x) => x.job.instance !== job.instance || (startRunning(x.job) && !x.gone)), fresh] })
  if (startRunning(job)) schedule(job.id, DRIVE_POLL_MS)
  else finish(fresh)
}

/** The starts that are still running on the server (a page that was reloaded finds its own). A failed read finds none. */
export async function pickUpDriveStarts(): Promise<void> {
  const g = generation
  try {
    const a = await getJson<{ starts: DriveStartJob[] }>('/api/v1/tests/starts')
    if (g !== generation || !Array.isArray(a?.starts)) return
    for (const job of [...a.starts].reverse()) if (startRunning(job) && !find(job.id)) follow(job, null)
  } catch {
    // nothing to pick up; a press for the same test still gets its job back
  }
}

function setNote(sig: string, outcome: StartOutcome): void {
  const link = outcome.kind === 'unknown' && outcome.where && outcome.id ? { where: outcome.where, id: outcome.id } : null
  const tone: StartNote['tone'] = outcome.kind === 'refused' || outcome.kind === 'busy' || outcome.kind === 'lost' || outcome.kind === 'unknown' ? 'info' : 'error'
  set({ pressing: false, note: { sig, text: outcome.message, tone, link } })
}

/** One Start press of a draft with a LoRA of Google Drive. A second press while one is on its way does nothing; a press
 *  whose answer was lost repeats its start key, so the server answers with the same job. */
export async function pressDriveStart(draft: Draft, sig: string): Promise<void> {
  if (snap.pressing) return
  const g = generation
  const key = attempt.begin(sig)
  set({ pressing: true, note: null })
  let answer: StartAnswer
  try {
    answer = await sendJson<StartAnswer>('POST', '/api/v1/tests', { draft, start_key: key, confirm: true })
  } catch (e) {
    if (g !== generation) return
    const outcome = interpretStartError(e)
    attempt.settle(outcome.kind)
    setNote(sig, outcome)
    return
  }
  if (g !== generation) return
  if (!answer.start) {
    const outcome = interpretStart(answer)
    attempt.settle(outcome.kind)
    setNote(sig, outcome)
    return
  }
  set({ pressing: false })
  follow(answer.start, sig)
}

export async function cancelDriveStart(id: string): Promise<void> {
  const s = find(id)
  if (!s || s.cancelBusy || !s.job.can_cancel) return
  const g = generation
  patch(id, { cancelBusy: true, problem: null })
  try {
    const job = await sendJson<DriveStartJob>('POST', `/api/v1/tests/starts/${encodeURIComponent(id)}/cancel`, { confirm: true })
    if (g !== generation) return
    patch(id, { cancelBusy: false })
    apply(job)
  } catch (e) {
    if (g !== generation) return
    patch(id, { cancelBusy: false, problem: msg(e) })
  }
}

export function dismissDriveStart(id: string): void {
  stopTimer(id)
  set({ starts: snap.starts.filter((s) => s.job.id !== id) })
}
