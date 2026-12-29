// The made-up runs with a rented machine: one for every state of screens 11 to 17, and one that works, which can be shown in
// each of its phases. Nothing here rents anything. What the money comes to is worked out with the shared rules, from notes as
// the runner keeps them, so the numbers on the screens are the ones the launcher would show.
import { vastSteps } from '@shared/flow/approval'
import { HOUR_MS, NO_ANSWER, openNote, totalsOf, type LastLook, type RentalNote } from '@shared/flow/rentals'
import { newState, type RunState, type Workflow } from '@shared/flow/run'
import { rentalQuestions, rentalView } from '@shared/flow/view'
import type { LogLine, MoneyView, RowMachine, RunView, StepResult, StepStateV } from '@shared/flow/window'
import { rentedNow, rowMachine } from '../rent'

/** What the run that works is doing with its machine; `before`: it is still at the captions, or before them when those rent too. */
export const LIVE_PHASES = ['before', 'looking', 'asked', 'starting', 'running', 'held', 'ending'] as const
export type LivePhase = (typeof LIVE_PHASES)[number]

export interface FakeRun {
  n: number
  w: Workflow
  s: RunState
  alive?: boolean
  lost?: true
  limit: number
  unread?: string[]
  results?: Record<string, StepResult | null>
  log?: LogLine[]
  /** Its test is done, so it has test pictures. */
  tested?: true
  /** It waits for a look at its captions. */
  captioned?: true
}

/** The money of a run as main would give it (src/main/flowMoney.ts). */
export function fakeMoney(w: Workflow, s: RunState, alive: boolean, limit: number, now: number, lost = false): MoneyView | undefined {
  if (!vastSteps(w).length) return undefined
  const notes = s.rentals ?? []
  const unread = s.unread ?? []
  const { spent, committed, known } = totalsOf(notes, now)
  const working = s.status === 'checking' || s.status === 'working'
  const look = s.look ?? null
  return {
    limit, limitError: null, spent, committed, known: known && !unread.length && !lost, rentals: notes.map((n) => rentalView(n, now)), unread,
    look: look?.sure && !look.left.length && (notes.some(openNote) || unread.length || lost) ? null : look,
    ending: alive && !!s.end, error: s.rentalError ?? null, questions: alive || working || lost ? [] : rentalQuestions(w, notes)
  }
}

/** For the list of runs. */
export const fakeMachine = (v: RunView): RowMachine | undefined => (v.lost ? 'unread' : rowMachine(rentedNow(v)))

const MIN = 60_000
const key = (n: number): string => `rulz-flow-${String(n).padStart(16, '0')}`

interface Machine {
  state: RentalNote['rental']['state']
  startedAt: number
  /** When it was known to be stopped or gone. */
  settledAt?: number
  timer?: boolean
  traffic?: number
  held?: true
  missing?: string[]
  instance?: number
  /** Rented for the captions, for 2 hours, and not for the training. */
  captions?: true
}

function machine(n: number, m: Machine): RentalNote {
  const there = !['asked', 'unclear', 'none'].includes(m.state)
  const [app, step, hours] = m.captions ? ['cap', 'caption', 2] as const : ['trainer', 'train', 8] as const
  return {
    rental: {
      key: key(n), label: `rulz-${app}-${String(n).padStart(8, '0')}`, state: m.state, instance: there ? (m.instance ?? 31_415_926) : null, gpu: 'RTX 4090', pricePerHour: 0.74,
      diskPerDay: 0.5, mostTraffic: m.traffic ?? 0.15, startedAt: m.startedAt, timerEndsAt: there && m.timer !== false ? m.startedAt + (hours + 0.5) * HOUR_MS : null, ...(m.held ? { held: true as const } : {})
    },
    at: m.settledAt ?? m.startedAt, step, outs: [`steps/${step}`], hours, price: 0.74, settledAt: m.settledAt ?? null,
    ...(m.missing ? { missing: m.missing, missingCount: m.missing.length } : {})
  }
}

/** The steps up to `last` done, one after the other, the last of them over at `end`. */
function before(w: Workflow, last: string, end: number, minutes = 12): RunState {
  const s = newState(w)
  const steps = w.steps.slice(0, w.steps.findIndex((x) => x.id === last) + 1)
  steps.forEach((x, i) => Object.assign(s.steps[x.id], { state: 'done', attempt: 1, out: `steps/${x.id}`, startedAt: end - (steps.length - i) * minutes * MIN, endedAt: end - (steps.length - i - 1) * minutes * MIN }))
  return s
}
const at = (s: RunState, id: string, startedAt: number, more: Partial<StepStateV>): void => {
  Object.assign(s.steps[id], { state: 'running', attempt: 1, out: `steps/${id}`, startedAt }, more)
  s.step = id
}
const say = (t: number, text: string, step: string | null = null, level: LogLine['level'] = 'info'): LogLine => ({ at: t, level, text, step })
const RESULTS: Record<string, StepResult> = { collect: { done: 286, leftOut: 0, summary: {} }, prepare: { done: 240, leftOut: 8, summary: {} }, caption: { done: 240, leftOut: 0, summary: {} }, check: { done: 240, leftOut: 0, summary: { verdict: 'ok', reasons: [] } } }

/** The run that works, in one of the phases after `before`. */
export function liveRun(phase: Exclude<LivePhase, 'before'>, w: Workflow, now: number): FakeRun {
  const began = now - (phase === 'looking' || phase === 'asked' ? 25 * MIN : phase === 'starting' ? 6 * MIN : ((1.93 - 0.15) / 0.74) * HOUR_MS)
  const s = before(w, 'check', began - 2 * MIN)
  s.status = 'working'
  const log = [say(began, 'Looking for a machine with an RTX 4090 or 5090, at most $0.80 per hour.', 'train')]
  const rented = say(began + MIN, 'Rented: RTX 4090, number 31415926, at $0.74 per hour.', 'train')
  if (phase === 'looking') at(s, 'train', began, { progress: { text: 'Looking for a machine to rent' } })
  if (phase === 'asked') {
    at(s, 'train', began, { progress: { text: 'Renting a machine' } })
    s.rentals = [machine(1, { state: 'asked', startedAt: now - MIN, traffic: 1 })]
  }
  if (phase === 'starting') {
    at(s, 'train', began, { progress: { text: 'The rented machine is starting' } })
    s.rentals = [machine(1, { state: 'starting', startedAt: began, timer: false })]
  }
  if (phase === 'running') {
    at(s, 'train', began, { progress: { text: 'Training on the rented machine', done: 1260, total: 3000, secondsLeft: 11_800 } })
    s.rentals = [machine(1, { state: 'running', startedAt: began })]
  }
  if (phase === 'held') {
    at(s, 'train', began, { state: 'done', endedAt: now - 4 * MIN })
    at(s, 'test', now - 3 * MIN, { progress: { text: 'Testing on the rented machine', done: 4, total: 32 } })
    s.rentals = [machine(1, { state: 'running', startedAt: began, held: true })]
  }
  if (phase === 'ending') {
    at(s, 'train', began, { state: 'stopped', endedAt: now - 9 * MIN, progress: { text: 'Training on the rented machine', done: 1260, total: 3000 } })
    s.rentals = [machine(1, { state: 'running', startedAt: began, held: true })]
    s.after = 'stopped'
    s.end = { n: 1, keys: [key(1)], how: 'delete', command: null }
  }
  if (phase !== 'looking' && phase !== 'asked') log.unshift(rented)
  if (phase === 'ending') log.unshift(say(now - 9 * MIN, 'You stopped this workflow.'))
  return { n: 1, w, s, alive: true, limit: 8, results: RESULTS, log }
}

/** The same for a run that writes its captions on a rented machine too, at that step. Its training rents another one later. */
export function captionRun(phase: Exclude<LivePhase, 'held'>, w: Workflow, now: number): FakeRun {
  const began = now - (phase === 'starting' ? 6 : phase === 'running' || phase === 'ending' ? 40 : 25) * MIN
  const s = before(w, phase === 'before' ? 'look-pictures' : 'prepare', began - 2 * MIN)
  s.status = 'working'
  const log = [say(began, 'Looking for a machine with an RTX 4090 or 5090, at most $0.80 per hour.', 'caption')]
  const text = { looking: 'Looking for a machine to rent', asked: 'Renting a machine', starting: 'The rented machine is starting', running: 'Captioning on the rented machine', ending: 'Captioning on the rented machine' }
  if (phase === 'before') at(s, 'prepare', began, { progress: { text: 'Preparing 40 of 248', done: 40, total: 248 } })
  else at(s, 'caption', began, { progress: { text: text[phase], ...(phase === 'running' || phase === 'ending' ? { done: 132, total: 240 } : {}) } })
  if (phase === 'asked') s.rentals = [machine(21, { captions: true, state: 'asked', startedAt: now - MIN, traffic: 1 })]
  if (phase === 'starting') s.rentals = [machine(21, { captions: true, state: 'starting', startedAt: began, timer: false })]
  if (phase === 'running' || phase === 'ending') s.rentals = [machine(21, { captions: true, state: 'running', startedAt: began })]
  if (phase === 'ending') {
    Object.assign(s.steps.caption, { state: 'stopped', endedAt: now - MIN })
    s.after = 'stopped'
    s.end = { n: 1, keys: [key(21)], how: 'delete', command: null }
  }
  if (s.rentals && phase !== 'asked') log.unshift(say(began + MIN, 'Rented: RTX 4090, number 31415926, at $0.74 per hour.', 'caption'))
  const { collect, prepare } = RESULTS
  return { n: 1, w, s, alive: true, limit: 12, results: phase === 'before' ? { collect } : { collect, prepare }, log: phase === 'before' ? [] : log }
}

/** The runs with two machines, one for the captions and one for the training, only with `?odd=1`. */
export function twiceRuns(make: (name: string) => Workflow, now: number): FakeRun[] {
  const runs: FakeRun[] = []
  const { collect, prepare, caption } = RESULTS
  const one = (began: number, end: number): RentalNote => machine(22, { captions: true, state: 'deleted', startedAt: began, settledAt: end, instance: 16_180_339 })
  // the captions are written and their machine is deleted: it waits for a look, before the training rents another one
  {
    const w = make('nele_v1')
    const end = now - 20 * MIN
    const s = before(w, 'caption', end, 40)
    at(s, 'look-captions', end, { state: 'waiting-for-you' })
    s.status = 'waiting-for-you'
    s.rentals = [one(end - 40 * MIN, end)]
    s.look = SURE(end + MIN)
    runs.push({ n: 22, w, s, limit: 12, results: { collect, prepare: { ...prepare, done: 24 }, caption: { ...caption, done: 24 } }, captioned: true, log: [say(end, 'Captioning is done. Waiting for you to look at the captions.', 'look-captions')] })
  }
  // a stopped machine with captions that are only on it
  {
    const w = make('runa_v1')
    const settledAt = now - 5 * HOUR_MS
    const began = settledAt - 2.7 * HOUR_MS
    const s = before(w, 'prepare', began)
    const why = 'This PC was off when the machine reached its hours. It stopped by itself, and some of its captions are not on this PC.'
    at(s, 'caption', began, { state: 'failed', endedAt: now - 9 * MIN, progress: { text: 'Captioning on the rented machine', done: 180, total: 240 }, error: { code: 'files-missing', message: why } })
    s.status = 'failed'
    s.after = 'failed'
    s.rentals = [machine(23, { captions: true, state: 'stopped', startedAt: began, settledAt, missing: ['results-1.jsonl'] })]
    s.rentalError = why
    runs.push({ n: 23, w, s, limit: 12, results: { collect, prepare }, log: [say(now - 9 * MIN, 'The machine is stopped. Some of its captions are not on this PC, so it was not deleted.', 'caption', 'error')] })
  }
  // everything done, both machines deleted
  {
    const w = make('vera_v1')
    const s = before(w, 'test', now - 2 * HOUR_MS, 40)
    s.step = 'test'
    s.status = 'done'
    finishedOn(s, 24, true)
    s.rentals = [one(s.steps.caption.startedAt!, s.steps.caption.endedAt!), ...s.rentals!]
    runs.push({ n: 24, w, s, limit: 12, tested: true, results: { ...RESULTS, train: { done: 4, leftOut: 0, summary: {} }, test: { done: 60, leftOut: 0, summary: { best: null } } } })
  }
  return runs
}

const SURE = (now: number): LastLook => ({ at: now, sure: true, left: [], why: null })

/** The runs with a machine that nobody works on: screens 12 to 17, and what else can be left. */
export function restingRuns(make: (name: string) => Workflow, now: number): FakeRun[] {
  const runs: FakeRun[] = []
  // 12. no machine was found
  {
    const w = make('lena_v1')
    const began = now - 6 * HOUR_MS - 5 * MIN
    const s = before(w, 'check', began)
    at(s, 'train', began, { state: 'failed', endedAt: now - 5 * MIN, error: { code: 'no-offer', message: 'No machine within what you approved was found in 6 hours.' } })
    s.status = 'failed'
    runs.push({ n: 11, w, s, limit: 8, results: RESULTS, log: [say(now - 5 * MIN, 'No machine within what you approved was found in 6 hours.', 'train', 'warning'), say(began, 'Looking for a machine with an RTX 4090 or 5090, at most $0.80 per hour.', 'train')] })
  }
  // 13. nobody knows whether one was rented
  {
    const w = make('noor_v1')
    const asked = now - 9 * MIN
    const s = before(w, 'check', asked - MIN)
    at(s, 'train', asked - MIN, { state: 'failed', endedAt: asked + MIN, error: { code: 'rental-unclear', message: 'vast.ai did not answer whether the machine was rented.' } })
    s.status = 'failed'
    s.after = 'failed'
    s.rentals = [machine(2, { state: 'unclear', startedAt: asked, traffic: 1 })]
    s.rentalError = 'It is not known whether a machine was rented.'
    runs.push({ n: 12, w, s, limit: 8, results: RESULTS, log: [say(asked + MIN, 'vast.ai did not answer whether the machine was rented.', 'train', 'warning'), say(asked - MIN, 'Looking for a machine with an RTX 4090 or 5090, at most $0.80 per hour.', 'train')] })
  }
  // 14 to 16. a stopped machine with files that are only on it
  {
    const w = make('ivo_v1')
    // (seen to be stopped well after its own timer, so its hours are used up)
    const settledAt = now - 10 * HOUR_MS
    const began = settledAt - 8.7 * HOUR_MS
    const s = before(w, 'check', began)
    const why = 'This PC was off when the machine reached its hours. It stopped by itself, and 3 of its files are not on this PC.'
    at(s, 'train', began, { state: 'failed', endedAt: now - 9 * MIN, progress: { text: 'Training on the rented machine', done: 2100, total: 3000 }, error: { code: 'files-missing', message: why } })
    s.status = 'failed'
    s.after = 'failed'
    s.rentals = [machine(3, { state: 'stopped', startedAt: began, settledAt, missing: ['output/ivo_v1/ivo_v1_step2500.safetensors', 'output/ivo_v1/ivo_v1_step3000.safetensors', 'output/ivo_v1/train.log'] })]
    s.rentalError = why
    s.look = { at: now - 8 * MIN, sure: true, left: [{ key: key(3), instance: 31_415_926, label: 'rulz-trainer-00000003', gpu: 'RTX 4090', status: 'exited', billing: false, perDay: 0.5 }], why: null }
    runs.push({ n: 13, w, s, limit: 8, results: RESULTS, log: [say(now - 9 * MIN, 'The machine is stopped. 3 of its files are not on this PC, so it was not deleted.', 'train', 'error'), say(began, 'Rented: RTX 4090, number 31415926, at $0.74 per hour.', 'train')] })
  }
  // a close that left a machine running
  {
    const w = make('sana_v1')
    const began = now - 3 * HOUR_MS
    const s = before(w, 'check', began)
    at(s, 'train', began, { state: 'stopped', endedAt: now - 20 * MIN, progress: { text: 'Training on the rented machine', done: 900, total: 3000 } })
    s.status = 'failed'
    s.after = 'closed'
    s.rentals = [machine(4, { state: 'running', startedAt: began })]
    s.rentalError = 'vast.ai did not answer, so the machine could not be ended.'
    s.look = { at: now - 19 * MIN, sure: false, left: [], why: NO_ANSWER }
    runs.push({ n: 14, w, s, limit: 8, results: RESULTS, log: [say(now - 19 * MIN, 'vast.ai did not answer, so the machine could not be ended.', null, 'error'), say(now - 20 * MIN, 'You closed this workflow.')] })
  }
  // what it was doing cannot be read any more
  {
    const w = make('pia_v1')
    const s = newState(w)
    s.status = 'failed'
    s.rentalError = 'What this workflow was doing cannot be read any more. Stop or Close ends the machines that are still known. The Rentals page shows every machine.'
    s.unread = ['steps']
    runs.push({ n: 15, w, s, lost: true, limit: 8 })
  }
  return runs
}

/** A stopped machine of an earlier try, whose files the user has not decided about. */
export const earlier = (n: number, now: number, price = 0.5): RentalNote => {
  const x = machine(n, { state: 'stopped', startedAt: now - 30 * HOUR_MS, settledAt: now - 28 * HOUR_MS, missing: ['output/last.safetensors'], instance: 27_182_818 })
  return { ...x, rental: { ...x.rental, diskPerDay: price } }
}

/** What happens seldom, only with `?odd=1`: more than one machine, one that was cut off, and a machine left after the last step. */
export function oddRuns(make: (name: string) => Workflow, now: number): FakeRun[] {
  const runs: FakeRun[] = []
  const files = ['output/last.safetensors']
  const trained = (name: string, more: Partial<StepStateV>): { w: Workflow; s: RunState; began: number } => {
    const w = make(name)
    const began = now - 9 * HOUR_MS
    const s = before(w, 'check', began)
    at(s, 'train', began, more)
    s.status = 'failed'
    return { w, s, began }
  }
  // two stopped machines
  {
    const { w, s, began } = trained('two_v1', { state: 'failed', endedAt: now - 20 * MIN, error: { code: 'files-missing', message: 'One of its files is not on this PC, so the machine was not deleted.' } })
    s.rentals = [earlier(5, now, 0.7), machine(6, { state: 'stopped', startedAt: began, settledAt: now - 20 * MIN, missing: files })]
    runs.push({ n: 16, w, s, limit: 20, results: RESULTS })
  }
  // one that nobody knows of, and a stopped one beside it
  {
    const { w, s } = trained('mix_v1', { state: 'failed', endedAt: now - 5 * MIN, error: { code: 'rental-unclear', message: 'vast.ai did not answer whether the machine was rented.' } })
    s.rentals = [earlier(7, now), machine(8, { state: 'unclear', startedAt: now - 9 * MIN, traffic: 1 })]
    s.after = 'failed'
    s.rentalError = 'It is not known whether a machine was rented.'
    runs.push({ n: 17, w, s, limit: 20, results: RESULTS })
  }
  // cut off while it asked for a machine
  {
    const { w, s } = trained('cut_v1', { progress: { text: 'Renting a machine' } })
    s.status = 'working'
    s.rentals = [machine(9, { state: 'asked', startedAt: now - 9 * MIN, traffic: 1 })]
    runs.push({ n: 18, w, s, limit: 8, results: RESULTS })
  }
  // every step is done, and the machine could not be ended
  {
    const w = make('late_v1')
    const s = before(w, 'test', now - 10 * MIN, 40)
    s.step = 'test'
    s.status = 'failed'
    s.after = 'done'
    s.rentals = [machine(10, { state: 'running', startedAt: now - 90 * MIN })]
    s.rentalError = 'vast.ai did not answer, so the machine could not be ended.'
    s.look = { at: now - 8 * MIN, sure: false, left: [], why: NO_ANSWER }
    runs.push({ n: 19, w, s, limit: 8, tested: true, results: { ...RESULTS, train: { done: 4, leftOut: 0, summary: {} }, test: { done: 60, leftOut: 0, summary: { best: null } } } })
  }
  // closed anyway, with a machine that only vast.ai still lists
  {
    const { w, s, began } = trained('shut_v1', { state: 'stopped', endedAt: now - 60 * MIN })
    s.status = 'closed'
    s.after = 'closed'
    s.rentals = [machine(11, { state: 'deleted', startedAt: began, settledAt: now - 60 * MIN })]
    s.rentalError = 'vast.ai still lists the RTX 4090 (instance 31415926) as running, for $17.76 per day.'
    s.look = { at: now - 55 * MIN, sure: true, left: [{ key: key(11), instance: 31_415_926, label: 'rulz-trainer-00000011', gpu: 'RTX 4090', status: 'running', billing: true, perDay: 17.76 }], why: null }
    runs.push({ n: 20, w, s, limit: 8, results: RESULTS })
  }
  // stopped by its files, and running by vast.ai
  {
    const { w, s, began } = trained('wake_v1', { state: 'failed', endedAt: now - 30 * MIN, error: { code: 'files-missing', message: 'One of its files is not on this PC, so the machine was not deleted.' } })
    s.after = 'failed'
    s.rentals = [machine(13, { state: 'stopped', startedAt: began, settledAt: now - 30 * MIN, missing: files })]
    s.rentalError = 'vast.ai still lists the RTX 4090 (instance 31415926) as running, for $17.76 per day.'
    s.look = { at: now - 28 * MIN, sure: true, left: [{ key: key(13), instance: 31_415_926, label: 'rulz-trainer-00000013', gpu: 'RTX 4090', status: 'running', billing: true, perDay: 17.76 }], why: null }
    runs.push({ n: 21, w, s, limit: 8, results: RESULTS })
  }
  return runs
}

/** Gives a finished run the machine it was trained and tested on. `sure`: vast.ai was asked afterwards, and said that none is left. */
export function finishedOn(s: RunState, n: number, sure: boolean): void {
  const from = s.steps.train.startedAt!
  const end = s.steps.test.endedAt!
  s.rentals = [machine(n, { state: 'deleted', startedAt: from, settledAt: end, traffic: 4.12 - 0.74 * ((end - from) / HOUR_MS) })]
  s.look = sure ? SURE(end + MIN) : { at: end + MIN, sure: false, left: [], why: NO_ANSWER }
}

/** What the runner would come to with an answer about a machine. A machine that was not started stays as it is. */
export function carryOut(s: RunState, now: number): void {
  const n = s.rentals?.find((x) => x.rental.key === s.asked?.key)
  const how = s.asked?.how
  delete s.asked
  if (!n || !how) return
  if (how === 'end' && n.rental.state === 'stopped') {
    s.rentalError = `The machine is not running, so its files could not be fetched. Start it ${n.step === 'caption' ? 'on vast.ai' : 'in RulZ AI Trainer'} first.`
    return
  }
  n.rental = { ...n.rental, state: n.rental.instance === null ? 'none' : 'deleted' }
  // (the first time it was stopped or gone stays; the file that says it is deleted is written now)
  n.settledAt ??= now
  n.at = now
  delete n.missing
  delete n.missingCount
  s.look = SURE(now)
  delete s.rentalError
  if (s.after === 'closed') s.status = 'closed'
  delete s.after
}
