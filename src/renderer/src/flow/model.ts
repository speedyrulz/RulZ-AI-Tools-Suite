// What the screens say about a run, worked out from its files alone. Pure: no React, no window, so the tests can check the
// words. The rules for which buttons a run offers are not here: they are `offersOf` in src/shared/flow/view.ts.
import { nextStep, type JobStep, type Progress, type ReviewStep, type Step, type Workflow } from '@shared/flow/run'
import { unsureStep } from '@shared/flow/view'
import { usd } from '@shared/flow/rentals'
import type { ItemView, RowMachine, RunRow, RunView, Shown, StepReport, StepStateV } from '@shared/flow/window'
import { foundNone, leftMachines, limitText, purposeOf, rentedNow, rentedRows, settledSince, spentTile, vastPlace, whenText, type Rented } from './rent'
import { appName, hoursText, usdUp } from './workflow'

/**
 * What the items of a step (its pictures and captions) depend on, or null while they can still change by themselves: the
 * step is not done, or the run is not known yet. A run says it changed about once a second while any step works, and the
 * items of a done step need not be read again for that (hundreds of caption files).
 */
export function itemsKey(view: RunView | null, step: string | null): string | null {
  const st = view && step !== null ? view.state.steps[step] : undefined
  if (!view || !st || step === null || st.state !== 'done') return null
  return JSON.stringify([st.attempt, st.out, view.state.corrections[step] ?? null])
}

/** What a training that was stopped or broke off left in its folder. It is no result: the LoRA test did not try it. */
export const savedText = (files: number): string =>
  `The training did not finish, but ${files === 1 ? 'the LoRA it saved until then is' : `the ${files} LoRA files it saved until then are`} in its folder, under saved-so-far.`

export type Tone = 'neutral' | 'ok' | 'warn' | 'danger'
export type IconKey = 'globe' | 'eye' | 'wand' | 'captions' | 'shield' | 'dumbbell' | 'flask' | 'flag'
export type TintKey = 'neutral' | 'blue' | 'amber' | 'orange' | 'violet' | 'teal' | 'pink'

// ---------- times ----------

const two = (n: number): string => String(n).padStart(2, '0')

/** "13:41" in this PC's time. */
export function clock(ms: number): string {
  const d = new Date(ms)
  return `${two(d.getHours())}:${two(d.getMinutes())}`
}

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']

/** "Started 12:04", "Started yesterday 18:20", "Started 18 December". */
export function startedText(ms: number | null, now: number): string {
  if (ms === null) return 'Not started'
  const d = new Date(ms)
  const n = new Date(now)
  const day = (x: Date): number => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime()
  const diff = Math.round((day(n) - day(d)) / 86_400_000)
  if (diff === 0) return `Started ${clock(ms)}`
  if (diff === 1) return `Started yesterday ${clock(ms)}`
  return `Started ${d.getDate()} ${MONTHS[d.getMonth()]}`
}

/** "1 h 12 min", "9 min", "40 s". */
export function duration(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000))
  if (s < 60) return `${s} s`
  const m = Math.round(s / 60)
  if (m < 60) return `${m} min`
  const h = Math.floor(m / 60)
  return `${h} h ${two(m % 60)} min`
}

/**
 * How long a run has taken: from its first step's start to the end of its last, or to `now` while it works or waits for
 * the user (nothing runs for it then). Null when that is not known: it was cut off in its first step.
 */
export function elapsedMs(view: RunView, now: number): number | null {
  const steps = Object.values(view.state.steps)
  const starts = steps.map((s) => s.startedAt).filter((x): x is number => x !== null)
  if (starts.length === 0) return null
  const start = Math.min(...starts)
  const ends = steps.map((s) => s.endedAt).filter((x): x is number => x !== null)
  const goesOn = view.alive || steps.some((s) => s.state === 'waiting-for-you')
  if (!goesOn && ends.length === 0) return null
  const end = goesOn ? now : Math.max(...ends)
  return Math.max(0, end - start)
}

/** How long it waited for the user in its looks, up to `now` for one that still waits. */
export function waitedMs(view: RunView, now: number): number {
  return view.workflow.steps.reduce((sum, s) => {
    const st = view.state.steps[s.id]
    return s.type === 'review' && st.startedAt !== null ? sum + Math.max(0, (st.endedAt ?? (st.state === 'waiting-for-you' ? now : st.startedAt)) - st.startedAt) : sum
  }, 0)
}

// ---------- steps ----------

const KIND_NAME: Record<string, string> = { crawl: 'Collect', prepare: 'Prepare', caption: 'Caption', 'dataset-check': 'Check', train: 'Train', 'lora-test': 'Test' }

/** Pictures or captions: what the user looks at in a review step. */
export function reviewKind(w: Workflow, s: ReviewStep): 'pictures' | 'captions' {
  const of = w.steps.find((x) => x.id === s.of)
  return of && of.type === 'job' && (of.kind === 'crawl' || of.kind === 'prepare') ? 'pictures' : 'captions'
}

/** The short name of a step: Collect, Review, Prepare, Caption, Check, Train, Test. */
export function stepName(w: Workflow, s: Step, long = false): string {
  if (s.type === 'review') return long ? `Review the ${reviewKind(w, s)}` : 'Review'
  return KIND_NAME[s.kind] ?? s.id
}

/** The name of a step known only by its id (the Runs list has no workflow): "look-pictures" is Review. */
export function stepIdName(id: string): string {
  if (id.startsWith('look-')) return 'Review'
  const kind = Object.entries({ collect: 'crawl', prepare: 'prepare', caption: 'caption', check: 'dataset-check', train: 'train', test: 'lora-test' }).find(([k]) => k === id)?.[1]
  if (kind) return KIND_NAME[kind]
  const t = id.replace(/-/g, ' ')
  return t.charAt(0).toUpperCase() + t.slice(1)
}

export function stepLook(s: Step | 'finish'): { icon: IconKey; tint: TintKey } {
  if (s === 'finish') return { icon: 'flag', tint: 'neutral' }
  if (s.type === 'review') return { icon: 'eye', tint: 'neutral' }
  switch (s.kind) {
    case 'crawl': return { icon: 'globe', tint: 'blue' }
    case 'prepare': return { icon: 'wand', tint: 'violet' }
    case 'caption': return { icon: 'captions', tint: 'amber' }
    case 'dataset-check': return { icon: 'shield', tint: 'teal' }
    case 'train': return { icon: 'dumbbell', tint: 'orange' }
    default: return { icon: 'flask', tint: 'pink' }
  }
}

/** The route of the screen that answers a step that waits: reviewing pictures, or reviewing captions. */
export function answerRoute(w: Workflow, stepId: string): 'review' | 'captions' {
  const s = w.steps.find((x) => x.id === stepId)
  return s && s.type === 'review' && reviewKind(w, s) === 'pictures' ? 'review' : 'captions'
}

/** The step the run is at: the first that is not done; the last one when all are. */
export function currentStep(view: RunView): Step {
  return nextStep(view.workflow, view.state) ?? view.workflow.steps[view.workflow.steps.length - 1]
}

/** 0 to 1, or `busy` when a step works without a number, or null without progress. */
export function fracOf(p: Progress | null | undefined): number | 'busy' | null {
  if (!p) return null
  if (typeof p.total === 'number' && p.total > 0 && typeof p.done === 'number') return Math.min(1, Math.max(0, p.done / p.total))
  return 'busy'
}

const num = (n: number): string => n.toLocaleString('en-US')

// ---------- what a run shows ----------

export interface Badge {
  tone: Tone
  label: string
  dot?: boolean
  icon?: 'check' | 'clock' | 'warn' | 'stop'
}

const MACHINE_BADGE: Record<Exclude<RowMachine, 'closed-left'>, Badge> = {
  ending: { tone: 'neutral', label: 'Ending a machine', icon: 'stop' },
  left: { tone: 'warn', label: 'A machine is left', icon: 'warn' },
  unclear: { tone: 'warn', label: 'Look at vast.ai', icon: 'warn' },
  unread: { tone: 'warn', label: 'Machine not known', icon: 'warn' },
  'none-found': { tone: 'warn', label: 'No machine found', icon: 'warn' }
}

/**
 * The badge of a whole run. `start`: made but never begun. `unsure`: a close that did not end everything. `machine`: what its
 * rented machines need, said before what became of the steps. A run that can go on by itself or waits keeps its own word.
 */
export function runBadge(shown: Shown, start: boolean, unsure: boolean, machine?: RowMachine): Badge {
  // (a workflow whose state is lost is failed first of all; the line beside it says that its machines are not known)
  if (machine === 'unread' && shown === 'failed') machine = undefined
  // (closed anyway with a machine still listed: the row says it, the badge stays Closed)
  if (machine === 'closed-left') machine = undefined
  if (machine === 'ending' || (machine && ['failed', 'stopped', 'done', 'closed'].includes(shown))) return MACHINE_BADGE[machine]
  if (unsure) return { tone: 'warn', label: 'Not stopped for certain', icon: 'warn' }
  if (start) return { tone: 'neutral', label: 'Not started', icon: 'clock' }
  switch (shown) {
    case 'checking': return { tone: 'ok', label: 'Checking', dot: true }
    case 'working': return { tone: 'ok', label: 'Running', dot: true }
    case 'waiting-for-you': return { tone: 'warn', label: 'Waiting for you', icon: 'warn' }
    case 'paused': return { tone: 'neutral', label: 'Paused', icon: 'clock' }
    case 'interrupted': return { tone: 'warn', label: 'Interrupted', icon: 'warn' }
    case 'failed': return { tone: 'warn', label: 'Failed', icon: 'warn' }
    case 'stopped': return { tone: 'neutral', label: 'Stopped', icon: 'stop' }
    case 'done': return { tone: 'neutral', label: 'Finished', icon: 'check' }
    case 'closed': return { tone: 'neutral', label: 'Closed', icon: 'stop' }
  }
}

/** The badge of a run in a list: one that never started is `stopped` (or `interrupted`) with no start time. */
export const rowBadge = (r: RunRow): Badge => runBadge(r.shown, r.startedAt === null && (r.shown === 'interrupted' || r.shown === 'stopped'), false, r.machine)

/** What the band says: a heading, a text, and whether the text is the error of the step. */
export interface BandWords {
  heading: string
  text: string
  error?: true
}

/** The band of a run whose rented machine is what matters now; null when its steps are. */
export function rentedBand(view: RunView, r: Rented, now: number): BandWords | null {
  const m = view.money
  const s = view.state
  const here = nextStep(view.workflow, s)
  const at = here ? s.steps[here.id] : null
  const none = foundNone(view, r)
  // (a stopped machine of an earlier step has its own line and its own questions: the page says what this step needs)
  if (r.phase === 'left' && view.shown === 'waiting-for-you' && r.machine?.state === 'stopped') return null
  switch (none ? 'none-found' : r.phase) {
    case 'ending': {
      const by = !here ? 'All steps are done. ' : s.after === 'stopped' ? 'You stopped this workflow. ' : s.after === 'closed' ? 'You closed this workflow. ' : s.after === 'failed' ? 'This workflow could not go on. ' : ''
      const how = s.end?.how ?? s.asked?.how ?? 'delete'
      const many = r.machines.length > 1
      // (nobody knows whether it is there at all)
      if (r.machine?.instance === null) return { heading: 'Looking for the machine on vast.ai', text: `${by}This can take 10 minutes.` }
      return { heading: many ? 'Ending the rented machines' : 'Ending the rented machine', text: `${by}${how === 'delete' || how === 'end' ? `${many ? 'A machine' : 'The machine'} is deleted once every one of its files is on this PC.` : 'This takes a few minutes.'}` }
    }
    case 'none-found': {
      const nothing = m!.known && m!.spent === 0 && m!.rentals.every((x) => x.instance === null)
      return {
        heading: none && none.lookHours > 0 ? `No machine was found in ${hoursText(none.lookHours)}` : 'No machine was found',
        text: `${nothing ? 'Nothing was rented and nothing was spent. ' : ''}The steps before this one are done and stay as they are.`
      }
    }
    case 'unclear': {
      const x = r.machine!
      return { heading: 'Nobody knows whether a machine was rented', text: `${m!.questions.length ? 'vast.ai did not answer when it was asked' : 'This workflow was cut off after vast.ai was asked'} for one ${x.gpu}${x.startedAt === null ? '' : ` at ${whenText(x.startedAt, now)}`}. ${m!.questions.length ? 'Look there yourself, then say here what you saw.' : 'Resume or Stop looks there again, and ends the machine if it is there. You can look there yourself too.'}` }
    }
    case 'left': {
      if (view.shown === 'interrupted') return null
      if (view.lost) return null
      const said = here && at?.state === 'failed' && !settledSince(view, here) ? at.error : null
      if (said?.code === 'files-missing') return { heading: here!.type === 'job' && here!.kind === 'caption' ? 'The captions are not all here' : here!.type === 'job' && here!.kind === 'train' ? 'The training is not all here' : 'The test is not all here', text: said.message, error: true }
      const n = leftMachines(m!).length
      const plain = n > 1 ? `They are not deleted.${m!.questions.length ? ' Decide below what becomes of each.' : ''}` : `It is not deleted.${m!.questions.length ? ' Decide below what becomes of it.' : ''}`
      return { heading: n > 1 ? 'Rented machines are left' : r.machine?.state === 'stopped' ? 'A stopped machine is left' : 'A rented machine is left', text: `${here ? '' : 'All steps are done. '}${m!.error ?? said?.message ?? plain}` }
    }
    case 'unread':
      return { heading: 'Its machines are not known', text: m!.error ?? 'Some files of this workflow cannot be read.' }
    default:
      return null
  }
}

/** The tiles that are about a rented machine; the others are the page's own. */
export function rentedTiles(view: RunView, r: Rented): { first: { label: string; value: string; sub?: string; what: 'price' | 'training' } | null; money: { label: string; value: string; sub: string } } | null {
  const m = view.money
  if (!m || !r.step) return null
  // (captions have the page's own tiles)
  const train = r.step.kind === 'train' ? view.state.steps[r.step.id] : null
  const p = train?.progress
  const first =
    r.phase === 'none-found' && r.ask ? { label: 'Highest price', value: usdUp(r.ask.pricePerHour), sub: 'per hour, as you approved', what: 'price' as const } :
    train && p?.total && train.state !== 'waiting' ? { label: 'Training', value: num(p.done ?? 0), sub: `of ${num(p.total)} steps${train.state === 'stopped' ? ' when stopped' : train.state === 'failed' ? ' when last seen' : ''}`, what: 'training' as const } : null
  // (asked for and no answer yet: there may be a machine that costs money, so "Spent $0.00" would be too sure)
  const maybe = ['unclear', 'asked', 'ending'].includes(r.phase) ? r.machines.find((x) => x.state === 'asked' || x.state === 'unclear') : undefined
  if (maybe) {
    // (what earlier machines of the workflow cost stays in view)
    const spent = !m.known && !m.spent ? ' · spent so far not known' : m.spent > 0 ? ` · ${m.known ? '' : 'at least '}${usd(m.spent)} spent` : ''
    return { first, money: { label: 'Could cost', value: maybe.worst === null ? 'Not known' : usdUp(maybe.worst), sub: `at most, if it is there${spent}${spent ? ` · ${limitText(m)}` : ''}` } }
  }
  return { first, money: { label: 'Spent', ...spentTile(m) } }
}

/** The badge of one step. */
export function stepBadge(st: StepStateV): Badge {
  if (st.unsure) return { tone: 'warn', label: 'Not stopped for certain', icon: 'warn' }
  switch (st.state) {
    case 'done': return { tone: 'ok', label: 'Done', icon: 'check' }
    case 'running': return { tone: 'ok', label: 'Running', dot: true }
    case 'checking': return { tone: 'ok', label: 'Checking', dot: true }
    case 'waiting-for-you': return { tone: 'warn', label: 'Waiting for you', icon: 'warn' }
    case 'waiting-for-gpu': return { tone: 'warn', label: 'Waiting for the card', icon: 'clock' }
    case 'waiting-for-app': return { tone: 'warn', label: 'Waiting for the app', icon: 'clock' }
    case 'failed': return { tone: 'danger', label: 'Failed', icon: 'warn' }
    case 'stopped': return { tone: 'neutral', label: 'Stopped', icon: 'stop' }
    default: return st.attempt === 0 ? { tone: 'neutral', label: 'Waiting', icon: 'clock' } : { tone: 'neutral', label: 'Not started', icon: 'clock' }
  }
}

/** What the error of a step on vast.ai is called. */
const RENT_ERROR: Record<string, { badge: string; value: string }> = {
  'no-offer': { badge: 'No machine', value: 'No machine' },
  'rental-unclear': { badge: 'Not known', value: 'Not known' },
  'files-missing': { badge: 'Files missing', value: 'Failed' }
}
function rentError(view: RunView, s: Step): { badge: string; value: string } | null {
  const st = view.state.steps[s.id]
  if (st.state !== 'failed' || vastPlace(s) === null || !st.error) return null
  const now = settledSince(view, s)
  return now ? (now.none ? RENT_ERROR['no-offer'] : null) : (RENT_ERROR[st.error.code] ?? null)
}

/** The badge of a step in the list of a run: for a workflow with a rented machine also what became of that. */
export function stepBadgeIn(view: RunView, s: Step): Badge {
  const st = view.state.steps[s.id]
  const error = rentError(view, s)
  if (error && !st.unsure) return { tone: 'warn', label: error.badge, icon: 'warn' }
  const r = rentedNow(view)
  if (r.phase === 'ending' && r.machines.some((x) => x.step === s.id) && st.state === 'stopped') return { tone: 'neutral', label: 'Stopping', icon: 'stop' }
  if (st.state === 'waiting' && restsRented(view)) return { tone: 'neutral', label: 'Not started', icon: 'clock' }
  return stepBadge(st)
}
/** A workflow with a step on vast.ai that nobody works on, or that is only ending its machines: no step waits for its turn. */
export const restsRented = (view: RunView): boolean => !!view.money && (!view.alive || rentedNow(view).phase === 'ending')

const left = (view: RunView, review: ReviewStep): number => view.state.corrections[review.of]?.leaveOut.length ?? 0

/** Under a node of the run path: how far the step is. */
export function stepValue(view: RunView, s: Step, index: number): string {
  const st = view.state.steps[s.id]
  const res = view.results[s.id] ?? null
  const gpu = s.type === 'job' && typeof s.where.gpu === 'string' ? view.gpus[s.where.gpu] ?? null : null
  if (st.unsure) return 'Not stopped'
  const error = rentError(view, s)
  if (error) return error.value
  if (st.state === 'stopped' && rentedNow(view).phase === 'ending' && rentedNow(view).machines.some((x) => x.step === s.id)) return 'Stopping'
  switch (st.state) {
    case 'done':
      if (s.type === 'review') return `${num(Math.max(0, (view.results[s.of]?.done ?? 0) - left(view, s)))} kept`
      if (s.kind === 'crawl') return `${num(res?.done ?? 0)} found`
      if (s.kind === 'prepare') return `${num(res?.done ?? 0)} ready`
      if (s.kind === 'caption') return `${num(res?.done ?? 0)} written`
      if (s.kind === 'dataset-check') return 'Passed'
      return 'Done'
    case 'running':
    case 'checking':
      return st.progress?.total ? `${num(st.progress.done ?? 0)} of ${num(st.progress.total)}` : st.state === 'checking' ? 'Checking' : 'Running'
    case 'waiting-for-you': return 'Your turn'
    case 'waiting-for-gpu': return gpu ? `Waiting for GPU ${gpu.index}` : 'Waiting for the card'
    case 'waiting-for-app': return 'Waiting for the app'
    case 'failed': return 'Failed'
    case 'stopped': return 'Stopped'
    default: return restsRented(view) ? 'Not started' : index > 0 && st.attempt === 0 ? (vastPlace(s) !== null ? 'vast.ai' : 'Waiting') : 'Not started'
  }
}

const gpuText = (view: RunView, s: JobStep): string => {
  if (s.where.place === 'vast') return 'on vast.ai'
  const g = typeof s.where.gpu === 'string' ? view.gpus[s.where.gpu] ?? null : null
  return g ? `on this PC, GPU ${g.index}` : 'on this PC'
}

/** The line under a step's name in the list of steps. */
export function stepMeta(view: RunView, s: Step): string {
  const st = view.state.steps[s.id]
  const res = view.results[s.id] ?? null
  const took = st.startedAt !== null && st.endedAt !== null ? ` · ${duration(st.endedAt - st.startedAt)}` : ''
  if (st.unsure) return `Closed with ${st.unsure.programs.length} program${st.unsure.programs.length === 1 ? '' : 's'} that may still run`
  const since = settledSince(view, s)
  if (since) return `On vast.ai · ${since.text.charAt(0).toLowerCase()}${since.text.slice(1, -1)}`
  if (rentError(view, s)) {
    const r = view.money?.rentals.filter((x) => x.step === s.id).pop()
    if (st.error!.code === 'rental-unclear' && r?.startedAt) return `On vast.ai · asked for one ${r.gpu} at ${whenText(r.startedAt, Date.now())}`
    const p = st.progress
    if (st.error!.code === 'files-missing' && p?.total) return `On vast.ai · last seen at ${num(p.done ?? 0)} of ${num(p.total)}`
    return st.error!.code === 'no-offer' ? vastPlace(s)! : st.error!.message
  }
  if (st.state === 'failed') return st.error?.message ?? st.problems[0]?.message ?? 'It did not finish.'
  if (st.state === 'running' || st.state === 'checking') {
    const p = st.progress
    return p ? p.text : st.state === 'checking' ? 'Checking that everything is ready' : 'Working'
  }
  if (st.state === 'waiting-for-you') {
    if (s.type === 'review') return `You look at the ${reviewKind(view.workflow, s)} now`
    return st.verdict?.reasons[0] ?? 'The check wants you to look at the dataset'
  }
  if (st.state === 'waiting-for-gpu' || st.state === 'waiting-for-app') return st.waitingFor ?? (st.state === 'waiting-for-gpu' ? 'Another program uses the graphics card' : 'The app is busy')
  if (st.state === 'done') {
    if (s.type === 'review') {
      const k = reviewKind(view.workflow, s)
      const fixes = view.state.corrections[s.of]
      if (k === 'pictures') return fixes && fixes.leaveOut.length ? `You left out ${num(fixes.leaveOut.length)} picture${fixes.leaveOut.length === 1 ? '' : 's'}` : 'You kept every picture'
      const n = fixes ? Object.keys(fixes.captions).length : 0
      return n ? `You looked at the captions and corrected ${num(n)}` : 'You looked at the captions'
    }
    const out = res && res.leftOut > 0 ? `, ${num(res.leftOut)} left out` : ''
    switch (s.kind) {
      case 'crawl': return `${num(res?.done ?? 0)} pictures${out}${took}`
      case 'prepare': return `${num(res?.done ?? 0)} saved${out}${took}`
      case 'caption': return `${num(res?.done ?? 0)} captions${out}${took}`
      case 'dataset-check': return 'The dataset passed'
      case 'train': return `Trained ${gpuText(view, s)}${took}`
      default: return `Tested ${gpuText(view, s)}${took}`
    }
  }
  if (st.state === 'stopped') return vastPlace(s) !== null && st.progress?.total ? `On vast.ai · stopped at ${num(st.progress.done ?? 0)} of ${num(st.progress.total)}` : 'Stopped before it finished'
  if (s.type === 'review') return `You look at the ${reviewKind(view.workflow, s)} first`
  const vast = vastPlace(s)
  if (vast !== null) return vast
  switch (s.kind) {
    case 'crawl': return 'Collects the pictures'
    case 'prepare': return 'Crops and cleans them'
    case 'caption': return `Writes a caption for each, ${gpuText(view, s)}`
    case 'dataset-check': return 'Checks that the dataset is good enough'
    case 'train': return `Trains the LoRA, ${gpuText(view, s)}`
    default: return `Tests the saves at several strengths, ${gpuText(view, s)}`
  }
}

/** Whether somebody can see the window (not minimized, not covered): the PC's cards are asked about only then. */
export function windowShown(visibility: string): boolean {
  return visibility === 'visible'
}

/** Whether the saved prompts, configs and test sets are wanted: only the set-up page shows them (each read starts an app's Python). */
export function listsWanted(page: string): boolean {
  return page === 'setup'
}

// ---------- Close anyway ----------

export interface CloseRow {
  key: string
  title: string
  detail: string
}

/** One row for each program that may still run: what it is, and what to look for in Task Manager. */
export function closeRows(view: RunView): CloseRow[] {
  const u = unsureStep(view.workflow, view.state)
  if (!u?.unsure) return []
  const index = view.workflow.steps.findIndex((s) => view.state.steps[s.id] === u)
  const step = view.workflow.steps[index]
  if (!step) return []
  const gpu = step.type === 'job' && typeof step.where.gpu === 'string' ? view.gpus[step.where.gpu] ?? null : null
  return u.unsure.programs.map((p) => {
    const title =
      p.longJob && step.type === 'job' && step.kind === 'train' ? `The training of ${view.workflow.name}` :
      p.longJob && step.type === 'job' && step.kind === 'lora-test' ? 'The LoRA test' :
      `A program of step ${index + 1}, ${stepName(view.workflow, step)}`
    const bits = [
      [step.type === 'job' ? appName(step.app) : '', `${p.program}, process ${p.pid}`].filter(Boolean).join(' · '),
      gpu ? `GPU ${gpu.index}` : '',
      p.startedAt !== null ? `since ${clock(p.startedAt)}` : ''
    ].filter(Boolean)
    return { key: `${p.pid}`, title, detail: bits.join(' · ') }
  })
}

// ---------- the Runs list ----------

/** The two lines of a run's progress column in the Runs list. */
export function runProgressText(r: RunRow): { head: string; sub: string } {
  const head = r.shown === 'done' || r.allDone ? 'All steps done' : `Step ${r.stepNumber} of ${r.steps}, ${stepIdName(r.step)}`
  const p = r.progress
  const sub =
    r.machine === 'ending' ? 'Ending its machine' :
    r.machine === 'left' ? 'A rented machine is left' :
    r.machine === 'unclear' ? 'Maybe a machine was rented' :
    r.machine === 'unread' ? 'Its machines are not known' :
    r.machine === 'none-found' ? 'No machine was found' :
    r.machine === 'closed-left' ? 'vast.ai still listed a machine' :
    p && p.total ? `${num(p.done ?? 0)} of ${num(p.total)}` :
    p ? p.text :
    r.shown === 'waiting-for-you' ? 'Needs your answer' :
    r.shown === 'interrupted' ? 'Resume it to carry on' :
    r.shown === 'paused' ? 'Paused' :
    r.shown === 'stopped' ? 'Stopped' :
    r.shown === 'closed' ? 'Closed' :
    r.shown === 'failed' ? 'It did not finish' :
    r.shown === 'done' ? 'Open the result' : ''
  return { head, sub }
}

/** The run waits for an answer: a look, or something about a rented machine. */
export const needsUser = (r: RunRow): boolean => r.shown === 'waiting-for-you' || (r.machine !== undefined && r.machine !== 'ending' && r.machine !== 'closed-left')

/** The run the rail shows: the one that works, else one with a machine that costs money or may, else one that waits. */
export const runCardRow = (runs: RunRow[], live: string | null): RunRow | undefined =>
  runs.find((r) => r.id === live) ?? runs.find((r) => r.machine && r.machine !== 'none-found' && r.machine !== 'ending' && r.machine !== 'closed-left') ?? runs.find(needsUser)

export interface SearchEntry {
  key: string
  title: string
  sub: string
  /** `setup`, `runs`, or a run id. */
  to: { page: 'setup' } | { page: 'runs' } | { page: 'run'; id: string }
}

/** The places and the runs whose name holds every word of the query. */
export function searchEntries(runs: RunRow[], query: string): SearchEntry[] {
  const all: SearchEntry[] = [
    { key: 'place-workflows', title: 'Workflows', sub: 'Set up a new workflow', to: { page: 'setup' } },
    { key: 'place-runs', title: 'Runs', sub: 'Every workflow you started', to: { page: 'runs' } },
    ...runs.map((r): SearchEntry => ({ key: `run-${r.id}`, title: r.name, sub: `Run · ${rowBadge(r).label}`, to: { page: 'run', id: r.id } }))
  ]
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  return all.filter((e) => words.every((w) => `${e.title} ${e.sub}`.toLowerCase().includes(w)))
}

/** Why a finished run has no scores. (Not taken from its log: the last lines there are the runner's own.) */
export function unscoredNote(w: Workflow): string {
  const test = w.steps.find((s) => s.id === 'test')
  const refs = test?.type === 'job' ? test.settings.references : null
  return Array.isArray(refs) && refs.length > 0
    ? 'The pictures were not scored, so there is no best save. The run’s page may say why.'
    : 'No reference photos were given, so the pictures are not scored and there is no best save.'
}

// ---------- reviews ----------

/** The match the crawler gave a picture, 0 to 100; null when it gave none. */
export function matchOf(item: ItemView): number | null {
  const m = item.more.match
  if (typeof m !== 'number' || !Number.isFinite(m)) return null
  return Math.round(m <= 1 ? m * 100 : m)
}

/** The problems a check found in a caption (short phrases); empty when none. */
export function problemsOfItem(item: ItemView): string[] {
  return item.problems
}

/** What the user changed: the ids left out and the captions that differ from the original. */
export function corrections(items: ItemView[], leftOut: ReadonlySet<string>, typed: Readonly<Record<string, string>>): { leaveOut: string[]; captions: Record<string, string> } {
  const leaveOut = items.filter((i) => leftOut.has(i.id)).map((i) => i.id)
  const captions: Record<string, string> = {}
  for (const i of items) {
    // (only the beginning of a cut caption was ever shown: sent as the whole one, it would lose its end)
    if (leftOut.has(i.id) || i.captionCut) continue
    const t = typed[i.id]
    if (t !== undefined && t !== (i.caption ?? '')) captions[i.id] = t
  }
  return { leaveOut, captions }
}

// ---------- the result ----------

export const saveLabel = (save: string): string => {
  if (save === 'final') return 'Final'
  const m = /(\d+)\s*$/.exec(save)
  return m ? `Step ${num(Number(m[1]))}` : save
}

export const strengthLabel = (n: number): string => (n === 0 ? 'Without' : Number.isInteger(n * 10) ? n.toFixed(1) : String(Number(n.toFixed(2))))

export const scoreText = (n: number | null): string => (n === null ? '–' : n.toFixed(1))

const asNum = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
const asStr = (v: unknown): string | null => (typeof v === 'string' ? v : null)

/** The prompt of a test picture: a text, or an object that has one. */
export function promptText(v: unknown): string {
  if (typeof v === 'string') return v
  if (typeof v === 'object' && v !== null && typeof (v as { text?: unknown }).text === 'string') return (v as { text: string }).text
  return ''
}

export interface TestCell {
  item: ItemView
  save: string
  strength: number
  prompt: string
  face: number | null
  body: number | null
  combined: number | null
}

/** The test's pictures that are done, read as cells. */
export function testCells(items: ItemView[]): TestCell[] {
  const out: TestCell[] = []
  for (const item of items) {
    const save = asStr(item.more.save)
    const strength = asNum(item.more.strength)
    if (item.state !== 'done' || save === null || strength === null) continue
    out.push({ item, save, strength, prompt: promptText(item.more.prompt), face: asNum(item.more.face), body: asNum(item.more.body), combined: asNum(item.more.combined) })
  }
  return out
}

const byName = (a: string, b: string): number => a.localeCompare(b, 'en', { numeric: true })

/** The saves that were tested, in order. */
export const testSaves = (cells: TestCell[]): string[] => [...new Set(cells.map((c) => c.save))].sort(byName)

export interface Best {
  save: string
  strength: number
  score: number
}

/** `summary.best` of the test step, when it is one. */
export function bestOf(summary: Record<string, unknown> | undefined): Best | null {
  const b = summary?.best
  if (typeof b !== 'object' || b === null) return null
  const o = b as Record<string, unknown>
  const score = asNum(o.score)
  const strength = asNum(o.strength)
  return typeof o.save === 'string' && score !== null && strength !== null ? { save: o.save, strength, score } : null
}

export interface GridRow {
  strength: number
  label: string
  cells: (ItemView | null)[]
}

/** The grid of one save: a row for each strength (without first), a column for each prompt. */
export function testGrid(cells: TestCell[], save: string, bestStrength: number | null): { prompts: string[]; rows: (GridRow & { best: boolean })[] } {
  const mine = cells.filter((c) => c.save === save)
  const prompts = [...new Set(mine.map((c) => c.prompt))]
  const strengths = [...new Set(mine.map((c) => c.strength))].sort((a, b) => a - b)
  const rows = strengths.map((strength) => ({
    strength,
    label: strengthLabel(strength),
    best: bestStrength !== null && strength === bestStrength,
    cells: prompts.map((p) => mine.find((c) => c.strength === strength && c.prompt === p)?.item ?? null)
  }))
  return { prompts, rows }
}

const mean = (xs: (number | null)[]): number | null => {
  const v = xs.filter((x): x is number => x !== null)
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null
}

export interface Compared {
  save: string
  label: string
  strength: number
  face: number | null
  body: number | null
  combined: number
}

/** Each save with the strength at which it scored best (the mean over its prompts), best save first. Empty without scores. */
export function savesCompared(cells: TestCell[]): Compared[] {
  const out: Compared[] = []
  for (const save of testSaves(cells)) {
    let top: Compared | null = null
    for (const strength of new Set(cells.filter((c) => c.save === save && c.strength > 0).map((c) => c.strength))) {
      const here = cells.filter((c) => c.save === save && c.strength === strength)
      const combined = mean(here.map((c) => c.combined))
      if (combined === null) continue
      if (!top || combined > top.combined) top = { save, label: saveLabel(save), strength, face: mean(here.map((c) => c.face)), body: mean(here.map((c) => c.body)), combined }
    }
    if (top) out.push(top)
  }
  return out.sort((a, b) => b.combined - a.combined)
}

/** How many saves-at-a-strength were scored. */
export function triesCount(cells: TestCell[]): number {
  return new Set(cells.filter((c) => c.strength > 0 && c.combined !== null).map((c) => `${c.save}|${c.strength}`)).size
}

/** The face and body scores of the best save at the best strength. */
export function bestScores(cells: TestCell[], best: Best): { face: number | null; body: number | null } {
  const here = cells.filter((c) => c.save === best.save && c.strength === best.strength)
  return { face: mean(here.map((c) => c.face)), body: mean(here.map((c) => c.body)) }
}

/** The "How it went" rows of a finished run. */
export function howItWent(view: RunView, saves: number): { label: string; text: string }[] {
  const rows: { label: string; text: string }[] = []
  const found = view.results.collect?.done
  const trained = (view.results.check ?? view.results.caption)?.done
  if (typeof trained === 'number') rows.push({ label: 'Pictures', text: typeof found === 'number' ? `${num(trained)} trained on, of ${num(found)} found` : `${num(trained)} trained on` })
  const train = view.workflow.steps.find((s): s is JobStep => s.type === 'job' && s.kind === 'train')
  const config = train && typeof train.settings.config === 'object' && train.settings.config !== null ? (train.settings.config as { name?: unknown }).name : null
  if (typeof config === 'string') rows.push({ label: 'Training', text: `Config ${config}, ${gpuText(view, train!)}` })
  if (saves > 0) rows.push({ label: 'Tested', text: `${num(saves)} save${saves === 1 ? '' : 's'}` })
  for (const text of rentedRows(view.money, Date.now(), duration, (step) => purposeOf(view.workflow, step))) rows.push({ label: 'Rented', text })
  const ms = elapsedMs(view, Date.now())
  if (ms !== null) rows.push({ label: 'Total time', text: duration(ms) })
  return rows
}

// ---------- what the user did on a review screen, kept until they press the button ----------

const DRAFT_PREFIX = 'fl-review:'
/** Drafts nobody changed for this long are dropped. */
export const DRAFT_DAYS = 90

/** When a run began: its first step's start; 0 before that. */
export function beganAt(view: RunView): number {
  const starts = Object.values(view.state.steps).map((s) => s.startedAt).filter((x): x is number => x !== null)
  return starts.length > 0 ? Math.min(...starts) : 0
}

/**
 * The identity of one review: a new run, step or attempt is a new review with a fresh selection. `began` tells a run
 * from an earlier one in a folder of the same name (a run's id is made of its folder).
 */
export const reviewKey = (run: string, step: string, attempt: number, began: number): string => `${DRAFT_PREFIX}${run}:${began}:${step}:${attempt}`

/** The part of `Storage` the drafts need (a test gives it a map). */
export interface DraftStore {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
}

export interface Draft {
  /** The ids left out; null when the user has not touched the selection yet. */
  out: string[] | null
  typed: Record<string, string>
}

export function readDraft(store: DraftStore | null, key: string): Draft {
  const none: Draft = { out: null, typed: {} }
  try {
    const v: unknown = JSON.parse(store?.getItem(key) ?? 'null')
    if (typeof v !== 'object' || v === null) return none
    const o = v as { out?: unknown; typed?: unknown }
    const out = Array.isArray(o.out) && o.out.every((x) => typeof x === 'string') ? (o.out as string[]) : null
    const typed: Record<string, string> = {}
    if (typeof o.typed === 'object' && o.typed !== null) for (const [k, t] of Object.entries(o.typed)) if (typeof t === 'string') typed[k] = t
    return { out, typed }
  } catch {
    return none
  }
}

export function writeDraft(store: DraftStore | null, key: string, d: Draft, now = Date.now()): void {
  try {
    store?.setItem(key, JSON.stringify({ ...d, at: now }))
  } catch {
    /* no storage: the draft lives in memory only */
  }
}

/** Drops the drafts that were not changed for DRAFT_DAYS: they outlive the window, so nothing else would. */
export function dropOldDrafts(store: Pick<Storage, 'length' | 'key' | 'getItem' | 'removeItem'> | null, now = Date.now()): void {
  try {
    if (!store) return
    const keys = Array.from({ length: store.length }, (_, i) => store.key(i)).filter((k): k is string => !!k?.startsWith(DRAFT_PREFIX))
    for (const k of keys) {
      let at: unknown = null
      try {
        at = (JSON.parse(store.getItem(k) ?? 'null') as { at?: unknown } | null)?.at
      } catch {
        // Damaged: dropped.
      }
      if (typeof at !== 'number' || now - at > DRAFT_DAYS * 86_400_000) store.removeItem(k)
    }
  } catch {
    /* no storage */
  }
}

/** Whether the selection must be started again: only when the review itself is another one, never on a refresh of the same. */
export const shouldReset = (shownKey: string | null, key: string): boolean => shownKey !== key

// ---------- why a step stopped ----------

export interface ReportParts {
  /** The workflow's name. */
  name: string
  number: number
  step: string
  app: string
}

/** The text of Copy report. The report's strings are already cleaned in main; the run folder is not named. */
export function reportText(parts: ReportParts, report: StepReport): string {
  const log = report.logState === 'unreadable' ? ['The log cannot be read.'] : report.log.length ? report.log : ['No log for this step.']
  return [
    `Workflow: ${parts.name}`,
    `Step ${parts.number}: ${parts.step}`,
    `App: ${parts.app}`,
    `Attempt: ${report.attempt}`,
    '',
    'Error',
    report.error ?? 'No error was written down.',
    '',
    report.logCut ? "End of the step's log (earlier lines left out)" : "The step's log",
    ...log,
    ...(report.runner.length ? ['', "The runner's own lines", ...report.runner] : [])
  ].join('\n')
}
