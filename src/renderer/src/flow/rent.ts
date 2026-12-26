// What the screens say about rented machines. Pure, so the tests can check the words. Every amount comes from main's
// `MoneyView` or from the shared rules (src/shared/flow/rentals.ts); an unknown one is said to be unknown, never shown as 0.
import { rentalAsk, type RentalAsk } from '@shared/flow/approval'
import { gone, HOUR_MS, NO_ANSWER, settled, unreadName, usd, worstOf } from '@shared/flow/rentals'
import { nextStep, type JobStep, type RentalRequest, type Step } from '@shared/flow/run'
import type { MoneyView, RentalQuestion, RentalView, RowMachine, RunId, RunView } from '@shared/flow/window'
import { gpusText, hoursText, trainAsk, usdUp } from './workflow'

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
const perDayWords = (v: number | null): string => (known(v) ? `${usd(v)} per day` : 'an amount per day that is not known')

/** What a machine that is left costs until somebody ends it. */
export function costPerDay(r: Pick<RentalView, 'state' | 'perDay'>): string {
  if (!known(r.perDay)) return `What it costs per day is not known. It costs money until you delete it.`
  return r.state === 'stopped' ? `A stopped machine costs ${usd(r.perDay)} per day until you delete it.` : `It costs ${usd(r.perDay)} per day until it is ended.`
}

// ---------- money ----------

export function limitText(m: MoneyView): string {
  return m.limit === null ? 'limit not known' : `limit ${usd(m.limit)}`
}

/** The Spent tile. When one of the machines has no known cost, the sum is too low, and says so. */
export function spentTile(m: MoneyView): { value: string; sub: string } {
  if (!m.known) return { value: m.spent > 0 ? `At least ${usd(m.spent)}` : 'Not known', sub: `not fully known · ${limitText(m)}` }
  return { value: usdUp(m.spent), sub: m.spent > 0 ? `at most · ${limitText(m)}` : limitText(m) }
}

// ---------- is a rental left ----------

const deletedText = (m: MoneyView, now: number): string => {
  const last = m.rentals.filter((r) => r.state === 'deleted' && !r.vanished && r.endedAt !== null).sort((a, b) => b.endedAt! - a.endedAt!)[0]
  return last ? `The machine was deleted at ${whenText(last.endedAt!, now)}` : ''
}

/**
 * Whether a rental of the workflow is left, once nobody works on it. "No rentals left" needs an answer of vast.ai that was
 * sure and named none. `rentals`: the Rentals page can say more.
 */
export function leftLine(m: MoneyView, now: number): { tone: 'ok' | 'warn'; text: string; rentals: boolean } {
  const { look } = m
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
  | 'none-found' | 'unclear' | 'left' | 'unread'

export interface Rented {
  phase: Phase
  money: MoneyView | null
  /** The machine the phase is about. */
  machine: RentalView | null
  /** The step that rents, and its number. */
  step: JobStep | null
  n: number
  ask: RentalAsk | null
}

const open = (r: RentalView): boolean => !settled(r)

export function rentedNow(view: RunView): Rented {
  const m = view.money ?? null
  const i = view.workflow.steps.findIndex((s) => rentalAsk(s) !== null)
  const step = i >= 0 ? (view.workflow.steps[i] as JobStep) : null
  const base = { money: m, step, n: i + 1, ask: trainAsk(view.workflow) }
  const is = (phase: Phase, machine: RentalView | null = null): Rented => ({ ...base, phase, machine })
  if (!m || !step) return is('none')
  const s = view.state
  const last = [...m.rentals].reverse()
  const here = nextStep(view.workflow, s)
  if (view.alive) {
    const r = last.find(open) ?? null
    if (m.ending || s.after !== undefined) return is('ending', r ?? last.find((x) => !gone(x)) ?? null)
    if (r) return is(r.state === 'asked' || r.state === 'unclear' ? 'asked' : r.held ? 'held' : r.timerEndsAt === null ? 'starting' : 'running', r)
    if (here?.id === step.id && ['running', 'checking'].includes(s.steps[step.id].state) && s.status === 'working') return is('looking')
    return is(s.steps[step.id].attempt === 0 ? 'before' : 'none')
  }
  const unclear = last.find((r) => r.state === 'asked' || r.state === 'unclear')
  if (unclear) return is('unclear', unclear)
  const left = last.find((r) => !gone(r))
  if (left) return is('left', left)
  if (s.status !== 'closed' && m.look?.left.length) return is('left')
  if (s.status !== 'closed' && m.unread.length) return is('unread')
  if (s.status === 'failed' && here && s.steps[here.id].error?.code === 'no-offer') return is('none-found')
  const waits = !view.lost && !['done', 'closed'].includes(s.status) && s.steps[step.id].attempt === 0 && !m.rentals.length
  return is(waits ? 'before' : 'none')
}

/** The same in the words of the list of runs, for the badge. */
export function rowMachine(r: Rented): RowMachine | undefined {
  return r.phase === 'ending' || r.phase === 'none-found' || r.phase === 'unclear' || r.phase === 'left' || r.phase === 'unread' ? r.phase : undefined
}

const endingHow = (view: RunView, name: string): string => {
  switch (view.state.end?.how) {
    case 'delete-anyway': return `${name} is being deleted, with the files that are only on it.`
    case 'dismiss': return 'vast.ai is asked once more whether the machine is there.'
    case 'stop': return `${name} is being stopped. It is not deleted.`
    default: return ''
  }
}

/** The line under the band, about the machine as it is now. */
export function machineLine(view: RunView, r: Rented, now: number): { tone: 'wait' | 'warn'; icon: 'cloud' | 'server' | null; text: string } | null {
  const m = r.machine
  const name = m ? machineName(m) : ''
  switch (r.phase) {
    case 'before':
      return { tone: 'wait', icon: 'cloud', text: `Nothing is rented yet. A machine is rented when step ${r.n} starts.` }
    case 'looking': {
      const from = view.state.steps[r.step!.id].startedAt
      const until = r.ask && r.ask.lookHours > 0 && from !== null ? ` until about ${whenText(from + r.ask.lookHours * HOUR_MS, now)}, then stops and asks you` : ''
      return { tone: 'wait', icon: 'server', text: `Nothing is rented yet. It looks for one ${gpusText(r.ask!.gpus)} at ${usdUp(r.ask!.pricePerHour)} per hour at most${until}. Keep this PC on.` }
    }
    case 'asked':
      return { tone: 'warn', icon: 'server', text: `vast.ai was asked for one ${m!.gpu} at ${perHourText(m!.pricePerHour)}, and it is not known yet whether it was rented. Keep this PC on.` }
    case 'starting':
      return { tone: 'warn', icon: 'server', text: `${name}, costs ${perHourText(m!.pricePerHour)}. Keep this PC on: the machine’s own timer is not known to run yet, so only this PC can stop it.` }
    case 'running':
    case 'held': {
      const timer = m!.timerEndsAt === null ? 'Keep this PC on: the machine’s own timer is not known to run yet, so only this PC can stop it.' : `Its own timer stops it at ${whenText(m!.timerEndsAt, now)} at the latest, even when this PC is off.`
      return { tone: m!.timerEndsAt === null ? 'warn' : 'wait', icon: 'server', text: `${name}, ${r.phase === 'held' ? 'is kept for the test and' : 'is rented and'} costs ${perHourText(m!.pricePerHour)}. ${timer}` }
    }
    case 'ending': {
      const how = endingHow(view, name || 'The machine')
      if (how) return { tone: 'wait', icon: 'server', text: `${how} You can close this window.` }
      if (!m || !open(m)) return { tone: 'wait', icon: 'server', text: 'Its rented machine is being ended. You can close this window.' }
      return { tone: 'wait', icon: 'server', text: `${name}, still costs ${perHourText(m.pricePerHour)}. With a file missing it is stopped instead of deleted. ${m.timerEndsAt === null ? 'Keep this PC on until it is ended: its own timer is not known to run.' : 'You can close this window.'}` }
    }
    case 'none-found':
      return { tone: 'warn', icon: null, text: r.ask ? `No ${gpusText(r.ask.gpus)} was offered that fits your price, your data costs and your spending limit.` : 'No machine was offered that fits what you approved.' }
    case 'unclear':
      return { tone: 'warn', icon: null, text: 'Until this is settled, no other workflow can rent a machine.' }
    case 'left': {
      if (!m) return { tone: 'warn', icon: null, text: leftLine(r.money!, now).text }
      const asked = r.money!.look ? ` vast.ai was asked at ${whenText(r.money!.look.at, now)}.` : ''
      return { tone: 'warn', icon: null, text: `${costPerDay(m)}${asked}${view.shown === 'interrupted' ? ' This workflow was interrupted: resume, stop or close it.' : ''}` }
    }
    case 'unread':
      return { tone: 'warn', icon: null, text: unreadText(r.money!) ?? 'It is not known which machines this workflow rented. The Rentals page shows every machine.' }
    default:
      return null
  }
}

// ---------- steps ----------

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
  return m.rentals.flatMap((machine): Asked[] => {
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

/** Screen 15: what it takes to save the files of a stopped machine. */
export function saveWords(a: Asked, m: MoneyView): { title: string; runs: string; costs: string; warn: string } {
  const r = a.machine
  const n = missingN(a.end ?? a.deleteAnyway!)
  // (stopped before its own timer did it: a new start goes on with the hours it has left)
  const hoursLeft = r.timerEndsAt !== null && r.endedAt !== null && r.endedAt < r.timerEndsAt - 60_000
  const half = known(r.pricePerHour) ? usdUp(worstOf({ pricePerHour: r.pricePerHour, hours: 0, mostTraffic: 0 })) : null
  const spent = m.known ? `the ${usdUp(m.spent)}` : 'what was spent so far, which is not fully known,'
  return {
    title: n ? `Start the machine to save ${files(n)}?` : 'Start the machine to save its files?',
    runs: hoursLeft ? 'It has approved hours left, so it may run longer than 30 minutes. Fetch the files as soon as it runs.' : 'Up to 30 minutes, then it stops by itself. You can start it again.',
    costs: half === null ? 'Its price per hour is not known, so nobody can say what a start costs.' : hoursLeft ? `${half} for each half hour it runs, plus the data that is fetched` : `At most ${half} per start, plus the data that is fetched`,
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
export function leftMachines(m: MoneyView | undefined): { key: string; title: string; detail: string }[] {
  if (!m) return []
  const mine = m.rentals.filter((r) => !gone(r)).map((r) => ({
    key: r.key, title: machineName(r),
    detail: `${r.instance === null ? 'Not known whether it was rented. ' : r.state === 'stopped' ? 'Stopped. ' : ''}${known(r.perDay) ? `${r.instance === null ? 'If it is there, it costs' : 'Costs'} ${usd(r.perDay)} per day.` : 'What it costs per day is not known.'}`
  }))
  const more = (m.look?.left ?? []).filter((l) => !mine.some((x) => x.key === l.key)).map((l) => ({ key: l.key, title: machineName(l), detail: known(l.perDay) ? `vast.ai still lists it. Costs ${usd(l.perDay)} per day.` : 'vast.ai still lists it. What it costs per day is not known.' }))
  return [...mine, ...more]
}

/** "One RTX 4090, 5 h 02 min, deleted at 14:31", one for each machine there was. */
export function rentedRows(m: MoneyView | undefined, now: number, duration: (ms: number) => string): string[] {
  return (m?.rentals ?? []).filter((r) => r.instance !== null).map((r) => {
    const ran = r.startedAt !== null && r.endedAt !== null ? `, ${duration(r.endedAt - r.startedAt)}` : ''
    const end = r.vanished ? ', not on vast.ai any more' : r.endedAt === null ? ', not ended yet' : `, ${r.state === 'deleted' ? 'deleted' : 'stopped'} at ${whenText(r.endedAt, now)}`
    return `One ${r.gpu}${ran}${end}`
  })
}

/** "On vast.ai: Longest" on the approval page. */
export const longestText = (a: RentalAsk): string => `${hoursText(a.hours)} of work, then up to 30 minutes to fetch the files. Then the machine stops by itself, even when this PC is off.`
export const setupCostText = (a: RentalAsk): string => `${hoursText(a.hours)} and 30 minutes to fetch the files at ${usdUp(a.pricePerHour)}, plus ${usdUp(a.mostTraffic)} for data. How long the other steps take is not known yet.`
