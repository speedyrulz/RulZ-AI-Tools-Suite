// What the screens say about rented machines. Pure, so the tests can check the words. Every amount comes from main's
// `MoneyView` or from the shared rules (src/shared/flow/rentals.ts); an unknown one is said to be unknown, never shown as 0.
import { rentalAsk, type RentalAsk } from '@shared/flow/approval'
import { appOfLabel, dollars, gone, NO_ANSWER, settled, unreadName, usd, worstOf } from '@shared/flow/rentals'
import { nextStep, usedStep, type JobStep, type RentalRequest, type Step, type Workflow } from '@shared/flow/run'
import { leftOfClosed } from '@shared/flow/view'
import type { MoneyView, RentalQuestion, RentalView, RowMachine, RunId, RunView } from '@shared/flow/window'
import { gpusText, hoursText, JOBS, rentingSteps, usdUp, type Renting } from './workflow'

const two = (n: number): string => String(n).padStart(2, '0')
/** "21:50" today, "21:50 on 25 Dec" on another day. */
export function whenText(ms: number, now: number): string {
  const d = new Date(ms)
  const time = `${two(d.getHours())}:${two(d.getMinutes())}`
  return d.toDateString() === new Date(now).toDateString() ? time : `${time} on ${d.getDate()} ${d.toLocaleString('en-US', { month: 'short' })}`
}

const files = (n: number): string => `${n.toLocaleString('en-US')} file${n === 1 ? '' : 's'}`

// ---------- one machine ----------

type Named = Pick<RentalView, 'gpu' | 'instance' | 'label'>
/** "RTX 4090, number 31415926" */
export const machineName = (r: Named): string => `${r.gpu}, ${r.instance === null ? `label ${r.label}` : `number ${r.instance}`}`

/** A price that may be missing: 0 is no price of a machine. */
const known = (v: number | null): v is number => v !== null && Number.isFinite(v) && v > 0
export const perHourText = (v: number | null): string => (known(v) ? `${usd(v)} per hour` : 'an amount per hour that is not known')
/** What several cost together; null as soon as one of them is not known. */
export const together = (list: (number | null)[]): number | null => (list.every(known) ? dollars(list.reduce<number>((a, v) => a + v!, 0)) : null)
/** Names in a sentence. */
const and = (list: string[]): string => (list.length < 2 ? list.join('') : `${list.slice(0, -1).join('; ')} and ${list[list.length - 1]}`)
const perDayWords = (v: number | null): string => (known(v) ? `${usd(v)} per day` : 'an amount per day that is not known')

/** `listed`: the files say that it is stopped, and vast.ai says this of it instead, such as "running". */
type Shown = RentalView & { listed?: string }

/**
 * A machine as it is shown: vast.ai's last look counts when it says more than the files. One that is stopped by the files and
 * costs its full price there is not ended, as the runner has it too. A look from before it was stopped says nothing of it.
 */
function asListed(m: MoneyView, r: RentalView): Shown {
  const l = m.look?.left.find((x) => x.key === r.key && x.instance === r.instance)
  if (!l || (r.endedAt !== null && m.look!.at < r.endedAt)) return r
  if (r.state !== 'stopped' || l.billing === false) return known(l.perDay) && (!known(r.perDay) || l.perDay > r.perDay) ? { ...r, perDay: l.perDay } : r
  return { ...r, state: l.billing ? 'running' : 'stopped', perDay: l.billing ? l.perDay : null, listed: l.status }
}
const listedText = (r: Shown): string => `vast.ai lists it as ${r.listed}, ${known(r.perDay) ? `for ${usd(r.perDay)} per day` : 'and what it costs per day is not known'}`

/** What a machine that is left costs until somebody ends it. */
export function costPerDay(r: Pick<Shown, 'state' | 'perDay' | 'instance' | 'listed'>): string {
  if (r.listed !== undefined) return `${listedText(r as Shown)}. It costs money until it is ended.`
  if (r.instance === null) return known(r.perDay) ? `If it is there, it costs ${usd(r.perDay)} per day until it is ended.` : 'If it is there, it costs money until it is ended. How much per day is not known.'
  if (!known(r.perDay)) return `What it costs per day is not known. It costs money until you delete it.`
  return r.state === 'stopped' ? `A stopped machine costs ${usd(r.perDay)} per day until you delete it.` : `It costs ${usd(r.perDay)} per day until it is ended.`
}

/** One that is not ended, in a sentence of its own with its name. */
function stays(r: Shown): string {
  if (r.listed !== undefined) return `${machineName(r)}: ${listedText(r)}. It is not known to be ended.`
  if (r.instance === null) return `It is not known whether a machine with the label ${r.label} was rented. ${costPerDay(r)}`
  const cost = known(r.perDay) ? ` and costs ${usd(r.perDay)} per day until ${r.state === 'stopped' ? 'you delete it' : 'it is ended'}.` : '. What it costs per day is not known.'
  return `${machineName(r)}, ${r.state === 'stopped' ? 'is stopped' : 'is not ended'}${cost}`
}

/** What the user is still to decide about comes first, then the newest machine: the line, the band and the panels all go by this. */
const maybe = (r: RentalView): boolean => r.state === 'asked' || r.state === 'unclear'
const notGone = (m: MoneyView): Shown[] => {
  const all = m.rentals.filter((r) => !gone(r)).map((r) => asListed(m, r)).reverse()
  return [...all.filter(maybe), ...all.filter((r) => !maybe(r))]
}

// ---------- money ----------

export function limitText(m: MoneyView): string {
  return m.limit === null ? 'limit not known' : `limit ${usd(m.limit)}`
}

/** The Spent tile. When one of the machines has no known cost, the sum is too low, and says so. */
export function spentTile(m: MoneyView): { value: string; sub: string } {
  // (one that still runs costs more than its files say)
  if (!m.known || m.rentals.some((r) => r.state === 'stopped' && asListed(m, r).state !== 'stopped')) return { value: m.spent > 0 ? `At least ${usd(m.spent)}` : 'Not known', sub: `not fully known · ${limitText(m)}` }
  return { value: usdUp(m.spent), sub: m.spent > 0 ? `at most · ${limitText(m)}` : limitText(m) }
}

// ---------- is a rental left ----------

const deletedText = (m: MoneyView, now: number): string => {
  const had = m.rentals.filter((r) => r.state !== 'none')
  if (!had.length || !had.every((r) => r.state === 'deleted' && !r.vanished)) return ''
  if (had.length > 1) return 'Its machines were deleted'
  return had[0].deletedAt === null ? 'The machine was deleted' : `The machine was deleted at ${whenText(had[0].deletedAt, now)}`
}

/**
 * Whether a rental of the workflow is left, once nobody works on it. "No rentals left" needs an answer of vast.ai that was
 * sure and named none. `rentals`: the Rentals page can say more.
 */
export function leftLine(m: MoneyView, now: number): { tone: 'ok' | 'warn'; text: string; rentals: boolean } {
  const { look } = m
  if (notGone(m).length) return { tone: 'warn', text: leftText(m, true), rentals: true }
  const lead = deletedText(m, now)
  if (!look) {
    if (!m.rentals.length && m.known && !m.unread.length) return { tone: 'ok', text: 'Nothing was rented.', rentals: false }
    return { tone: 'warn', text: `${lead ? `${lead}. ` : ''}It is not known yet whether a rental is left.`, rentals: true }
  }
  if (look.left.length) {
    const names = look.left.map((l) => `${machineName(l)} (${perDayWords(l.perDay)}${l.billing === null ? ', and its status does not say whether it costs its full price' : ''})`)
    return { tone: 'warn', text: `vast.ai still lists ${names.join(' and ')}.${look.sure ? '' : ` There may be more: ${look.why ?? 'its answer was not whole.'}`}`, rentals: true }
  }
  if (look.sure) return { tone: 'ok', text: `No rentals left. vast.ai was asked at ${whenText(look.at, now)}.`, rentals: false }
  if (!look.why || look.why === NO_ANSWER) {
    return { tone: 'warn', text: `${lead ? `${lead}, but vast.ai did not answer afterwards` : 'vast.ai did not answer'}, so it is not certain that no rental is left.`, rentals: true }
  }
  return { tone: 'warn', text: `${lead ? `${lead}. ` : ''}${look.why} So it is not certain that no rental is left.`, rentals: true }
}

/**
 * What is left and what it costs per day: of one machine its own cost, of several what they cost together. `name`: no panel on
 * the page names them.
 */
export function leftText(m: MoneyView, name: boolean): string {
  const mine = notGone(m)
  const all = leftMachines(m)
  if (all.length === 1 && mine.length === 1) return name ? stays(mine[0]) : costPerDay(mine[0])
  const cost = together(all.map((x) => x.perDay))
  const names = name || mine.length < all.length ? `: ${and(all.map((x) => x.title))}` : ''
  return `${all.length} machines are ${mine.some(maybe) ? 'or may be ' : ''}left${names}. ${cost === null ? 'What they cost together is not known. They cost money until you delete them.' : `Together they cost ${mine.some(maybe) ? 'up to ' : ''}${usd(cost)} per day until they are deleted.`}`
}

/** Result folders that cannot be read and may name a machine; null when there are none. */
export const unreadText = (m: MoneyView): string | null =>
  m.unread.length ? `It cannot be read whether a machine is named in ${m.unread.map(unreadName).join(', ')}. The Rentals page shows every machine.` : null

// ---------- where a workflow is with its machines ----------

export type Phase =
  /** Nothing is on vast.ai, or nothing of it matters now. */
  | 'none'
  /** While a runner works on it; `before` also while it waits before the step that rents. */
  | 'before' | 'looking' | 'asked' | 'starting' | 'running' | 'held' | 'ending'
  /** While nobody does. */
  | 'none-found' | 'unclear' | 'left' | 'unread' | 'closed-left'

export interface Rented {
  phase: Phase
  money: MoneyView | null
  /** The machine the phase is about; null when there is none, or more than one. */
  machine: RentalView | null
  /** All it is about: while machines are being ended, the very ones that are. */
  machines: RentalView[]
  /** The step that rents, and its number: that of the machine, else the one whose turn it is or that comes next. */
  step: JobStep | null
  n: number
  ask: RentalAsk | null
  /** What that step does with its machine, such as "captioning"; null when only one step of the workflow rents. */
  what: string | null
}

const open = (r: RentalView): boolean => !settled(r)

/** What a machine is rented for, in a sentence. */
const PURPOSE: Record<string, string> = { caption: 'captioning', train: 'the training' }
/** What the machine of a step was rented for, by the step's id; null when that is not known, or when only one step rents. */
export function purposeOf(w: Workflow, step: string | null): string | null {
  const all = rentingSteps(w)
  const mine = all.length > 1 ? all.find((x) => x.step.id === step) : undefined
  return mine ? (PURPOSE[mine.step.kind] ?? null) : null
}

export function rentedNow(view: RunView, now = Date.now()): Rented {
  const m = view.money ?? null
  const s = view.state
  const all = rentingSteps(view.workflow)
  const turn = all.find((x) => s.steps[x.step.id].state !== 'done') ?? all[all.length - 1]
  const step = turn?.step ?? null
  const is = (phase: Phase, ...machines: RentalView[]): Rented => {
    const at = all.find((x) => machines.some((r) => r.step === x.step.id)) ?? turn
    return { phase, money: m, machines, machine: machines.length === 1 ? machines[0] : null, step: at?.step ?? null, n: at?.n ?? 0, ask: at?.ask ?? null, what: at ? purposeOf(view.workflow, at.step.id) : null }
  }
  if (!m || !step) return is('none')
  const last = [...m.rentals].reverse()
  const here = nextStep(view.workflow, s)
  if (view.alive) {
    const r = last.find(open) ?? null
    if (m.ending || s.after !== undefined || s.asked) {
      // (the runner says which: the last one that is open may be another)
      const keys = s.end?.keys ?? (s.asked ? [s.asked.key] : null)
      return is('ending', ...m.rentals.filter((x) => (keys ? keys.includes(x.key) : open(x))))
    }
    if (r) return is(r.state === 'asked' || r.state === 'unclear' ? 'asked' : r.held ? 'held' : r.timerEndsAt === null ? 'starting' : 'running', r)
    const p = s.steps[step.id].progress
    // (all its work is done and its machine is gone: only the end of the command is waited for)
    const over = !!p?.total && (p.done ?? 0) >= p.total
    if (!over && here?.id === step.id && ['running', 'checking'].includes(s.steps[step.id].state) && s.status === 'working') return is('looking')
    return is(s.steps[step.id].attempt === 0 ? 'before' : 'none')
  }
  const [left] = notGone(m)
  if (left) return is(maybe(left) ? 'unclear' : 'left', left)
  // (as in the list of runs, src/main/flowMoney.ts: after Close anyway the user knows)
  if (m.look?.left.length) return is(s.status === 'closed' ? leftOfClosed(m.error, m.look, now) : 'left')
  if (s.status !== 'closed' && m.unread.length) return is('unread')
  if (s.status === 'failed' && here && s.steps[here.id].error?.code === 'no-offer') return is('none-found')
  // (what is known of an earlier step's machine is that it is gone: this step has rented none)
  const waits = !view.lost && !['done', 'closed'].includes(s.status) && s.steps[step.id].attempt === 0 && m.rentals.every((r) => r.step !== null && r.step !== step.id)
  return is(waits ? 'before' : 'none')
}

/** The step whose turn it is found no machine, whatever is left of an earlier step's: what may be rented for it; else null. */
export function foundNone(view: RunView, r: Rented): RentalAsk | null {
  const here = nextStep(view.workflow, view.state)
  if (view.alive || view.state.status !== 'failed' || !here || view.state.steps[here.id].error?.code !== 'no-offer') return null
  return r.phase === 'none-found' || (r.phase === 'left' && r.machines.every((x) => x.step !== null && x.step !== here.id)) ? rentalAsk(here) : null
}

/** The same in the words of the list of runs, for the badge. */
export function rowMachine(r: Rented): RowMachine | undefined {
  return r.phase === 'ending' || r.phase === 'none-found' || r.phase === 'unclear' || r.phase === 'left' || r.phase === 'unread' || r.phase === 'closed-left' ? r.phase : undefined
}

/** What is being ended now. Every machine that is named here is one of those. */
function endingText(view: RunView, r: Rented): string {
  const how = view.state.end?.how ?? view.state.asked?.how
  const m = r.machine
  const close = 'You can close this window.'
  if (how === 'dismiss') return `vast.ai is asked once more whether the machine is there. ${close}`
  if (r.machines.length > 1) {
    const runs = r.machines.filter((x) => open(x) && !maybe(x))
    const cost = together(runs.map((x) => x.pricePerHour))
    // (nobody knows whether these are there at all)
    const asked = r.machines.filter(maybe).map((x) => ` It is not known whether the one with the label ${x.label} was rented. If it is there, it costs ${perHourText(x.pricePerHour)}.`).join('')
    const names = and(r.machines.map(machineName))
    const timers = r.machines.every((x) => !open(x) || x.timerEndsAt !== null)
    return `${how === 'stop' ? `${r.machines.length} machines are being stopped, not deleted` : `${r.machines.length} machines are being ended`}: ${names}.${runs.length ? ` Those that still run cost ${cost === null ? 'an amount per hour that is not known' : `${usd(cost)} per hour together`}.` : ''}${asked} ${timers ? close : 'Keep this PC on until they are ended.'}`
  }
  if (!m) return `${view.money && notGone(view.money).length > 1 ? 'Its rented machines are' : 'Its rented machine is'} being ended. ${close}`
  if (m.instance === null) return `vast.ai is asked whether the machine it was asked for is there. If it is, it is ended. If it is there, it costs ${perHourText(m.pricePerHour)}. Keep this PC on until that is known.`
  const name = machineName(m)
  if (how === 'delete-anyway') return `${name}, is being deleted, with the files that are only on it. ${close}`
  if (how === 'stop') return `${name}, is being stopped. It is not deleted. ${close}`
  if (!open(m)) return `${name}, is being ended. ${close}`
  return `${name}, still costs ${perHourText(m.pricePerHour)}. With a file missing it is stopped instead of deleted. ${m.timerEndsAt === null ? 'Keep this PC on until it is ended: its own timer is not known to run.' : close}`
}

type Line = { tone: 'wait' | 'warn'; icon: 'cloud' | 'server' | null; text: string }

/** The line under the band, about the machine as it is now, and about any other of the workflow that still costs money. */
export function machineLine(view: RunView, r: Rented, now: number): Line | null {
  const line = lineOf(view, r, now)
  if (!r.money || !(view.alive || r.phase === 'unclear')) return line
  const others = notGone(r.money).filter((x) => !r.machines.some((y) => y.key === x.key)).map(stays)
  if (!others.length) return line
  // (of machines that are being ended without a word of which, nothing is said about the others)
  if (r.phase === 'ending' && !r.machines.length) return line
  return line ? { ...line, text: [line.text, ...others].join(' ') } : { tone: 'warn', icon: 'server', text: others.join(' ') }
}

function lineOf(view: RunView, r: Rented, now: number): Line | null {
  const m = r.machine
  const name = m ? machineName(m) : ''
  // (there was a machine before this)
  const had = !!r.money?.rentals.some((x) => x.state !== 'none')
  const forWhat = r.what ? ` for ${r.what}` : ''
  switch (r.phase) {
    case 'before': {
      const next = rentingSteps(view.workflow).find((x) => x.n > r.n)
      // (at rest the line about what is left stands beside this one)
      const lead = notGone(r.money!).length ? 'No new machine is rented yet. ' : !had ? 'Nothing is rented yet. ' : view.alive ? 'No machine is rented now. ' : ''
      return { tone: 'wait', icon: 'cloud', text: `${lead}${had ? 'Another machine' : 'A machine'} is rented when step ${r.n} starts${next ? `, and another one when step ${next.n} starts` : ''}.` }
    }
    case 'looking': {
      // (when this search began is in no file: the step keeps the start of its first try, also after a Resume)
      const until = r.ask && r.ask.lookHours > 0 ? `, for up to ${hoursText(r.ask.lookHours)}, then stops and asks you` : ''
      return { tone: 'wait', icon: 'server', text: `${had ? 'No new machine' : 'Nothing'} is rented yet. It looks for one ${gpusText(r.ask!.gpus)}${forWhat} at ${usdUp(r.ask!.pricePerHour)} per hour at most${until}. Keep this PC on.` }
    }
    case 'asked':
      return { tone: 'warn', icon: 'server', text: `vast.ai was asked for one ${m!.gpu}${forWhat} at ${perHourText(m!.pricePerHour)}, and it is not known yet whether it was rented. Keep this PC on.` }
    case 'starting':
      return { tone: 'warn', icon: 'server', text: `${name}, costs ${perHourText(m!.pricePerHour)}. Keep this PC on: the machine’s own timer is not known to run yet, so only this PC can stop it.` }
    case 'running':
    case 'held': {
      const timer = m!.timerEndsAt === null ? 'Keep this PC on: the machine’s own timer is not known to run yet, so only this PC can stop it.' : `Its own timer stops it at ${whenText(m!.timerEndsAt, now)} at the latest, even when this PC is off.`
      return { tone: m!.timerEndsAt === null ? 'warn' : 'wait', icon: 'server', text: `${name}, ${r.phase === 'held' ? 'is kept for the test and' : `is rented${forWhat} and`} costs ${perHourText(m!.pricePerHour)}. ${timer}` }
    }
    case 'ending': {
      return { tone: 'wait', icon: 'server', text: endingText(view, r) }
    }
    case 'none-found':
      return { tone: 'warn', icon: null, text: r.ask ? `No ${gpusText(r.ask.gpus)} was offered that fits your price, your data costs and your spending limit.` : 'No machine was offered that fits what you approved.' }
    case 'unclear':
      return { tone: 'warn', icon: null, text: 'Until this is settled, no other workflow can rent a machine.' }
    case 'left': {
      if (!m) return { tone: 'warn', icon: null, text: leftLine(r.money!, now).text }
      const asked = r.money!.look ? ` vast.ai was asked at ${whenText(r.money!.look.at, now)}.` : ''
      return { tone: 'warn', icon: null, text: `${leftText(r.money!, r.money!.questions.length === 0)}${asked}${view.shown === 'interrupted' ? ' This workflow was interrupted: resume, stop or close it.' : ''}` }
    }
    case 'unread':
      return { tone: 'warn', icon: null, text: unreadText(r.money!) ?? 'It is not known which machines this workflow rented. The Rentals page shows every machine.' }
    default:
      return null
  }
}

// ---------- steps ----------

/** What a step says of a machine it could not settle. It keeps saying so until it is begun anew, also after the user settled it. */
const ABOUT_MACHINE = ['rental-unclear', 'rental-left', 'files-missing']

/** What is true now of a step whose error speaks of a machine that is settled since; null when its error still holds. */
export function settledSince(view: RunView, s: Step): { none: boolean; text: string } | null {
  const st = view.state.steps[s.id]
  const m = view.money
  if (!m || s.type !== 'job' || st.state !== 'failed' || !ABOUT_MACHINE.includes(st.error?.code ?? '')) return null
  // (a test may have the machine of the training)
  const mine = m.rentals.filter((r) => r.step === (usedStep(s) ?? s.id))
  if (!mine.length || !mine.every(gone) || m.look?.left.some((l) => mine.some((r) => r.key === l.key))) return null
  const last = mine[mine.length - 1]
  if (last.state === 'none') return { none: true, text: 'No machine was rented.' }
  return { none: false, text: last.vanished ? 'vast.ai does not list its machine any more.' : 'Its machine was deleted.' }
}

/** A step's place, when that is vast.ai: "On vast.ai, at most $0.80 per hour". Null for a step on this PC. */
export function vastPlace(s: Step): string | null {
  if (s.type !== 'job' || s.where.place !== 'vast') return null
  const ask = rentalAsk(s)
  if (ask) return `On vast.ai, at most ${usdUp(ask.pricePerHour)} per hour`
  const value = (s.settings.prompts as { value?: { prompts?: unknown } } | null)?.value
  const prompts = Array.isArray(value?.prompts) ? value.prompts.length : 0
  const strengths = Array.isArray(s.settings.strengths) ? s.settings.strengths.length : 0
  const what = prompts && strengths ? `${prompts} prompt${prompts === 1 ? '' : 's'} at ${strengths} strength${strengths === 1 ? '' : 's'}, on` : 'On'
  return `${what} the same machine`
}

/** Whether the Trainer rented a machine, so that its Rent GPUs tab lists it: by the machine's step, else by its label. */
export function trainerMachine(w: Workflow, r: Pick<RentalView, 'step' | 'label'>): boolean {
  const step = w.steps.find((s) => s.id === r.step)
  return (step?.type === 'job' ? step.app : appOfLabel(r.label)) === JOBS.train.app
}

// ---------- questions ----------

/** The answer to a question: the values of that very question, so that nothing else is ever ended. */
export const rentalRequest = (q: RentalQuestion): RentalRequest => ({ request: 'rental', how: q.ask, key: q.key, label: q.label, instance: q.instance })

/** Changes with every request the runner took. */
export const requestMark = (view: RunView): string => JSON.stringify([view.state.handled.length, view.state.handled[view.state.handled.length - 1] ?? null])

/** What was answered, by run: the mark its view had then. An answered question stays locked until the runner took the answer. */
export type Answered = Readonly<Record<RunId, string>>
export const answerLocked = (a: Answered, view: RunView): boolean => a[view.id] === requestMark(view)

export type Box = 'dismiss' | 'save' | 'delete'

/**
 * The box that asks before this answer is sent; null when it is sent at once. What cannot be undone always has one, and so has
 * a machine that is stopped: only the user can start it.
 */
export function boxFor(q: Pick<RentalQuestion, 'ask'>, machine: Pick<RentalView, 'state'>): Box | null {
  if (q.ask === 'end') return machine.state === 'stopped' ? 'save' : null
  return q.ask === 'dismiss' ? 'dismiss' : 'delete'
}

/** Sends each answer once: the lock is there before anything is waited for, so a second press in the same moment finds it. */
export interface Answerer {
  /** True when the answer was taken. */
  answer(view: RunView, q: RentalQuestion): Promise<boolean>
  locks(): Answered
  /** Opens the lock of a run whose runner broke off before it took the answer; one that was set since then stays. */
  release(id: RunId, mark: string): void
}

/** `send`: null when it was taken, else why not. `changed`: the locks are others now. */
export function answerer(send: (id: RunId, r: RentalRequest) => Promise<string | null>, fail: (why: unknown) => void, changed: (a: Answered) => void): Answerer {
  let locks: Answered = {}
  const set = (id: RunId, mark: string | null): void => {
    const { [id]: _, ...others } = locks
    locks = mark === null ? others : { ...others, [id]: mark }
    changed(locks)
  }
  return {
    locks: () => locks,
    release: (id, mark) => {
      if (locks[id] === mark) set(id, null)
    },
    answer: async (view, q) => {
      if (answerLocked(locks, view)) return false
      set(view.id, requestMark(view))
      try {
        const no = await send(view.id, rentalRequest(q))
        if (no === null) return true
        set(view.id, null)
        fail(no)
      } catch (e) {
        set(view.id, null)
        fail(e)
      }
      return false
    }
  }
}

export interface Asked {
  machine: RentalView
  end: RentalQuestion | null
  deleteAnyway: RentalQuestion | null
  dismiss: RentalQuestion | null
}

/** The questions, one entry for each machine. */
export function askedOf(m: MoneyView | undefined): Asked[] {
  if (!m) return []
  return notGone(m).flatMap((machine): Asked[] => {
    const mine = m.questions.filter((q) => q.key === machine.key)
    const of = (ask: RentalQuestion['ask']): RentalQuestion | null => mine.find((q) => q.ask === ask) ?? null
    return mine.length ? [{ machine, end: of('end'), deleteAnyway: of('delete-anyway'), dismiss: of('dismiss') }] : []
  })
}

type Missing = Pick<RentalQuestion, 'missing' | 'missingCount'>
/** How many files are only on the machine; null when nobody could say. */
export const missingN = (q: Missing): number | null => q.missingCount ?? q.missing?.length ?? null
/** The names, and how many more there are than names. */
export function missingList(q: Missing): { names: string[]; more: string | null } {
  const names = q.missing ?? []
  const more = (missingN(q) ?? 0) - names.length
  return { names, more: more > 0 ? `and ${files(more)} more` : null }
}

export function machineHeading(a: Asked): string {
  if (a.machine.state !== 'stopped') return 'This machine is not ended yet'
  const n = missingN(a.deleteAnyway ?? a.end!)
  return n === null ? 'It is not known which files are only on the machine' : n === 0 ? 'This machine is not deleted yet' : `${files(n)} ${n === 1 ? 'is' : 'are'} only on the machine`
}

/** The line under the band already says what this one costs per day, so its panel need not. */
export const lineHasCost = (r: Rented): boolean => r.phase === 'left' && r.machine !== null && leftMachines(r.money!).length === 1

/** The clocks of vast.ai and of this PC, and the time until the runner saw it. */
const TIMER_SLACK_MS = 10 * 60_000

/** Screen 15: what it takes to save the files of a stopped machine. */
export function saveWords(a: Asked, m: MoneyView): { title: string; runs: string; costs: string; warn: string } {
  const r = a.machine
  const n = missingN(a.end ?? a.deleteAnyway!)
  // (stopped before its own timer did it, a new start goes on with the hours it has left. Only well after the timer are they gone.)
  const over = r.timerEndsAt !== null && r.endedAt !== null && r.endedAt >= r.timerEndsAt + TIMER_SLACK_MS
  const long = r.timerEndsAt === null ? 'It is not known whether its own timer runs, so it may run until you stop it.' : 'It may have approved hours left, so it may run longer than 30 minutes.'
  const half = known(r.pricePerHour) ? usdUp(worstOf({ pricePerHour: r.pricePerHour, hours: 0, mostTraffic: 0 })) : null
  const spent = m.known ? `the ${usdUp(m.spent)}` : 'what was spent so far, which is not fully known,'
  return {
    title: n ? `Start the machine to save ${files(n)}?` : 'Start the machine to save its files?',
    runs: !over ? `${long} Fetch the files as soon as it runs.` : 'Up to 30 minutes, then it stops by itself. You can start it again.',
    costs: half === null ? 'Its price per hour is not known, so nobody can say what a start costs.' : !over ? `${half} for each half hour it runs, plus the data that is fetched` : `At most ${half} per start, plus the data that is fetched`,
    warn: `This comes on top of ${spent} and may go past your limit${m.limit === null ? '' : ` of ${usd(m.limit)}`}.`
  }
}

/** Screen 16: what is lost. */
export function deleteWords(a: Asked): { title: string; desc: string; lead: string } {
  const n = missingN(a.deleteAnyway!)
  return {
    title: n ? `Delete the machine and lose ${files(n)}?` : 'Delete the machine and what is on it?',
    desc: `${machineName(a.machine)}, ${known(a.machine.perDay) ? `${usd(a.machine.perDay)} per day` : 'and what it costs per day is not known'}.`,
    lead: n ? 'These files are only on that machine:' : n === 0 ? 'No file is known to be only on that machine.' : 'Nobody could say which files are only on that machine. Whatever is only there is lost.'
  }
}

// ---------- Close anyway, and the result ----------

/** The machines a close left open, for the box that closes anyway. */
export function leftMachines(m: MoneyView | undefined): { key: string; title: string; detail: string; perDay: number | null }[] {
  if (!m) return []
  const left = notGone(m)
  const mine = left.map((r) => ({
    key: r.key, title: machineName(r), perDay: r.perDay,
    detail: r.listed !== undefined ? `${listedText(r)}.` : `${r.instance === null ? 'Not known whether it was rented. ' : r.state === 'stopped' ? 'Stopped. ' : ''}${known(r.perDay) ? `${r.instance === null ? 'If it is there, it costs' : 'Costs'} ${usd(r.perDay)} per day.` : 'What it costs per day is not known.'}`
  }))
  const more = (m.look?.left ?? []).filter((l) => !left.some((x) => x.key === l.key && (x.instance === null || x.instance === l.instance))).map((l) => ({ key: l.key, title: machineName(l), perDay: l.perDay, detail: known(l.perDay) ? `vast.ai still lists it. Costs ${usd(l.perDay)} per day.` : 'vast.ai still lists it. What it costs per day is not known.' }))
  return [...mine, ...more]
}

/**
 * "One RTX 4090, 5 h 02 min, deleted at 14:31", one for each machine there was. `endedAt` is when it was first seen to be ended,
 * so without a known time of the deletion it is the latest it can have been. `what`: what the machine of a step was rented for,
 * when the workflow rents for more than one.
 */
export function rentedRows(m: MoneyView | undefined, now: number, duration: (ms: number) => string, what: (step: string | null) => string | null = () => null): string[] {
  return (m?.rentals ?? []).filter((r) => r.instance !== null).map((raw) => {
    const r = asListed(m!, raw)
    const purpose = what(r.step)
    const one = `One ${r.gpu}${purpose ? ` for ${purpose}` : ''}`
    if (r.listed !== undefined) return `${one}, not known to be ended: ${listedText(r)}`
    const ran = r.startedAt !== null && r.endedAt !== null ? `, ${r.deletedAt === null ? 'at most ' : ''}${duration(r.endedAt - r.startedAt)}` : ''
    const end = r.vanished ? ', not on vast.ai any more' : r.state === 'deleted' ? (r.deletedAt === null ? ', deleted' : `, deleted at ${whenText(r.deletedAt, now)}`) : r.endedAt === null ? ', not ended yet' : `, stopped by ${whenText(r.endedAt, now)}`
    return `${one}${ran}${end}`
  })
}

/** "On vast.ai: Longest" on the approval page. */
export const longestText = (a: RentalAsk): string => `${hoursText(a.hours)} of work, then up to 30 minutes to fetch the files. Then the machine stops by itself, even when this PC is off.`
/** Beside the most it can cost, on the set-up page: how that comes about, for each machine. */
export function setupCostText(all: Renting[]): string {
  const of = (a: RentalAsk): string => `${hoursText(a.hours)} and 30 minutes to fetch the files at ${usdUp(a.pricePerHour)}, plus ${usdUp(a.mostTraffic)} for data`
  const texts = all.map((x) => (all.length > 1 ? `${x.step.kind === JOBS.caption.kind ? 'Captioning' : 'Training and test'}: ${of(x.ask)}.` : `${of(x.ask)}.`))
  return `${texts.join(' ')} How long the other steps take is not known yet.`
}
