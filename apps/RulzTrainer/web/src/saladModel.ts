// SaladCloud in the pages (docs/saladcloud-plan.md, "Phase 3 in detail", part 3): the answers of /api/v1/salad, its calls, and what
// the order form and a machine's card say, as plain functions (tested). Beside vast.ai's: a machine's id is a text here, a send
// orders its own machine, and that machine ends with the run.
import { ApiError, getJson, sendJson } from './api'
import { hoursText, LOCAL_REASON, localGate, perHour, usd, type Gate } from './gpusModel'
import { blockerText, filesBlocked, filesBody, firstChoice, type FileChoice, type PlanView, type SendState, type SendStep } from './sendModel'
import { keyedPost, type Pressed } from './useGpus'

export const SALAD = '/api/v1/salad'

// ---------------------------------------------------------------- types

export type Priority = 'high' | 'medium' | 'low' | 'batch'
export type Range = [number, number]
export interface Limits { cpu: Range; ram_gb: Range; disk_gb: Range }

export interface SaladAccount {
  ready: boolean
  key: boolean
  organization: string
  project: string
  /** The ones that an environment variable gives: they win over what is saved here. */
  from_env: ('key' | 'organization' | 'project')[]
  portal: string
  /** Machines that are open now, and what they cost per hour. */
  open: number | null
  per_hour: number | null
  /** Machines with RulZ AI Trainer that run there and that this app does not look after. (null: no look at them worked lately) */
  others: number | null
  message: string | null
  local: boolean
}

export interface SaladGpu {
  id: string
  name: string
  vram_gb: number | null
  type: string
  high_demand: boolean
  prices: Partial<Record<Priority, number>>
  limits: Limits
  fit?: { level: 'ok' | 'no' | 'unknown'; text: string }
}

export interface SaladPreview extends PlanView {
  gpus: SaladGpu[]
  gpus_message: string | null
  needs: { vram_gb: number | null; unknown: string | null }
  /** What the form begins with. */
  order: { priority: Priority; countries: string[]; cpu: number; ram_gb: number; disk_gb: number; window_hours: number; moves: number }
  goes_on: GoesOn
}

/** What a run has when its machine is taken away: whether it saves training states, and how often ("250 steps"). */
export interface GoesOn { states: boolean; every: string | null }

export interface SaladSend {
  id: string
  job: string
  created: number | null
  label: string
  state: SendState
  step: string
  steps: SendStep[]
  error: string | null
  warnings: string[]
  /** Stop the run was pressed, and it has not ended yet. */
  stopping: boolean
  per_hour: number | null
  result: string | null
  machine: string | null
  /** Its run on the Runs page, once there is one. */
  run_id: string | null
  /** How often SaladCloud took its machine away, and what the user must know of it (null: its step says it already). */
  moves: number
  moved: string | null
  /** The machine was taken away, and no other one has the run yet. */
  between: boolean
  actions: { cancel: boolean; stop: boolean; dismiss: boolean }
}

export interface SaladMachine {
  id: string
  /** Which project it is in: two may have a machine of the same name, so a click sends it back. */
  project: string
  label: string
  gpu: string | null
  state: string
  want: 'run' | 'stop' | 'gone' | null
  /** It is billed now. */
  on: boolean
  /** How many run now: the one before can still be there beside its replacement, and both are billed. */
  running: number
  open: boolean
  ours: boolean
  send: string | null
  job: string | null
  price: number | null
  limit: number | null
  starts: number | null
  created: number | null
  spent: number | null
  window_hours: number | null
  /** When SaladCloud ends it by itself, in seconds of this PC's clock; null until that is confirmed. */
  ends_at: number | null
  alert: string | null
  message: string | null
  can_forget: boolean
  /** How often SaladCloud took it away, and how often the run may go on on another one. */
  moves: number
  moves_max: number
  /** Taken off the list while nobody could see it: it may still run. */
  left_alone: boolean
}

/** One machine among all: two projects may have one of the same name. */
export const machineKey = (m: SaladMachine): string => `${m.project} ${m.id}`

export interface SaladSends { sends: SaladSend[]; runs_here: boolean }
export interface SaladMachines { machines: SaladMachine[] }

// ---------------------------------------------------------------- calls

const send = (sid: string, what: string, body?: object) => sendJson<{ send: SaladSend }>('POST', `${SALAD}/sends/${encodeURIComponent(sid)}/${what}`, body)
const machine = <T>(m: SaladMachine, what: string, body: object) => sendJson<T>('POST', `${SALAD}/machines/${encodeURIComponent(m.id)}/${what}`, { ...body, project: m.project })

export const saladCalls = {
  account: () => getJson<SaladAccount>(SALAD),
  saveAccount: (organization: string, project: string) => sendJson<SaladAccount>('PUT', `${SALAD}/account`, { organization, project }),
  check: () => sendJson<{ ok: boolean; machines: number | null; message: string | null }>('POST', `${SALAD}/check`),
  ssh: () => getJson<{ key: string | null; message: string | null }>(`${SALAD}/ssh`),
  free: (order: Record<string, unknown>) => sendJson<{ free: Partial<Record<Priority, number>> }>('POST', `${SALAD}/free`, { order }),
  preview: (id: string, rev: number) => sendJson<SaladPreview>('POST', `${SALAD}/preview`, { id, rev }),
  cancel: (sid: string) => send(sid, 'cancel', { confirm: true }),
  stopRun: (sid: string) => send(sid, 'stop', { confirm: true }),
  dismiss: (sid: string) => send(sid, 'dismiss'),
  look: () => getJson<SaladMachines>(`${SALAD}/machines?look=1`),
  stopMachine: (m: SaladMachine) => machine<{ ok: boolean; taken?: boolean }>(m, 'stop', { confirm: true }),
  setLimit: (m: SaladMachine, dollars: number) => machine<{ machine: SaladMachine }>(m, 'limit', { dollars }),
  forget: (m: SaladMachine) => machine<{ ok: boolean }>(m, 'forget', { confirm: true })
}

// ---------------------------------------------------------------- the order form

export const PRIORITIES: { id: Priority; label: string; note: string }[] = [
  { id: 'high', label: 'High', note: 'Not taken away for another order. The owner of the PC can still take it back. A lower priority costs less.' },
  { id: 'medium', label: 'Medium', note: 'Can be taken away for an order with high priority. A lower priority costs less.' },
  { id: 'low', label: 'Low', note: 'Can be taken away for an order with high or medium priority. A lower priority costs less.' },
  { id: 'batch', label: 'Batch', note: 'Can be taken away for any order with another priority.' }
]

/** The form as it is typed: texts, so that a field can be empty while the person writes. */
export interface OrderForm {
  gpus: string[]
  priority: Priority
  countries: string
  cpu: string
  ram: string
  disk: string
  dollars: string
  /** Hours the machine may go on without this PC. */
  hours: string
  /** Continue on another machine when SaladCloud takes this one away, and how often at most. */
  go: boolean
  moves: string
}

export { firstChoice }

export function firstForm(p: SaladPreview): OrderForm {
  const o = p.order
  return { gpus: [], priority: o.priority, countries: o.countries.join(', '), cpu: String(o.cpu), ram: String(o.ram_gb), disk: String(o.disk_gb), dollars: '', hours: String(o.window_hours), go: o.moves > 0, moves: String(o.moves || 1) }
}

/** A typed number (a comma is a decimal point too), or null. */
export function typed(s: string): number | null {
  const t = s.trim().replace(',', '.')
  return /^\d+(\.\d+)?$|^\.\d+$/.test(t) ? Number(t) : null
}

/** The same for an amount: its dollar sign may be there. */
export const money = (s: string): number | null => typed(s.replace(/^\s*\$/, ''))

export interface GpuRow { gpu: SaladGpu; price: number | null; why: string }
const FIT_ORDER = { ok: 0, unknown: 1, no: 2 }

/** The GPUs with their price at this priority: what fits first, then the cheapest. */
export function gpuRows(gpus: SaladGpu[], priority: Priority): GpuRow[] {
  const fit = (g: SaladGpu) => FIT_ORDER[g.fit?.level ?? 'unknown']
  return gpus
    .map((gpu) => {
      const price = gpu.prices[priority] ?? null
      return { gpu, price, why: price == null ? 'SaladCloud has no price for it at this priority.' : '' }
    })
    .sort((a, b) => fit(a.gpu) - fit(b.gpu) || (a.price ?? Infinity) - (b.price ?? Infinity) || a.gpu.name.localeCompare(b.gpu.name))
}

const chosen = (ids: string[], gpus: SaladGpu[]): SaladGpu[] => ids.flatMap((id) => gpus.find((g) => g.id === id) ?? [])

/** Dollars per hour of the order: SaladCloud picks one of the chosen GPUs, so the highest price counts. */
export function orderPrice(f: OrderForm, gpus: SaladGpu[]): number | null {
  const prices = chosen(f.gpus, gpus).map((g) => g.prices[f.priority])
  return prices.length && prices.length === f.gpus.length && prices.every((p) => p != null) ? Math.max(...(prices as number[])) : null
}

/** What every chosen GPU allows; null: none is chosen. */
export function limitsOf(ids: string[], gpus: SaladGpu[]): Limits | null {
  const list = chosen(ids, gpus)
  if (!list.length) return null
  const both = (k: keyof Limits): Range => [Math.max(...list.map((g) => g.limits[k][0])), Math.min(...list.map((g) => g.limits[k][1]))]
  return { cpu: both('cpu'), ram_gb: both('ram_gb'), disk_gb: both('disk_gb') }
}

export function paysFor(dollars: string, price: number | null): string {
  const d = money(dollars)
  return d == null || !price ? '' : `Pays for about ${hoursText(d / price)} at ${perHour(price)}.`
}

/** ['us', 'de'] from what was typed; null when something is not two letters. */
export function readCountries(text: string): string[] | null {
  const list = text.toLowerCase().split(/[\s,;]+/).filter(Boolean)
  return list.every((c) => /^[a-z]{2}$/.test(c)) ? [...new Set(list)] : null
}

const LEAST_HOURS = 0.25
const MOST_DOLLARS = 1000
const MOST_MOVES = 20

/** The first thing that is missing or wrong in the order (empty: nothing). The server checks all of it again. */
export function orderProblem(f: OrderForm, gpus: SaladGpu[]): string {
  if (!f.gpus.length) return 'Choose a GPU.'
  const list = chosen(f.gpus, gpus)
  if (list.length < f.gpus.length) return 'SaladCloud does not list a chosen GPU any more. Choose again.'
  const priceless = list.find((g) => g.prices[f.priority] == null)
  if (priceless) return `${priceless.name} has no price at this priority. Choose another priority or GPU.`
  if (!readCountries(f.countries)) return 'Countries: two letters each, such as us or de. Leave it empty for any country.'
  const limits = limitsOf(f.gpus, gpus) as Limits
  if (Object.values(limits).some(([low, high]) => low > high)) return 'These GPUs do not go together: no size of machine is allowed by all of them.'
  for (const [name, text, [low, high], unit] of [['CPUs', f.cpu, limits.cpu, ''], ['RAM', f.ram, limits.ram_gb, ' GB'], ['Disk', f.disk, limits.disk_gb, ' GB']] as const) {
    const n = typed(text)
    if (n == null || !Number.isInteger(n) || n < low || n > high) return `${name}: a whole number from ${low} to ${high}${unit}.`
  }
  const dollars = money(f.dollars)
  if (dollars == null) return f.dollars.trim() ? 'Type a spending limit in dollars, as a number such as 5.' : 'Type a spending limit in dollars.'
  const least = Math.ceil((orderPrice(f, gpus) as number) * LEAST_HOURS * 100) / 100
  if (dollars < least) return `The spending limit must pay for at least 15 minutes: ${usd(least)} or more.`
  if (dollars > MOST_DOLLARS) return `The spending limit can be $${MOST_DOLLARS} at most.`
  const hours = typed(f.hours)
  if (hours == null || hours < 0.5 || hours > 72) return 'The time without this PC must be from 0.5 to 72 hours.'
  const moves = typed(f.moves)
  if (f.go && (moves == null || !Number.isInteger(moves) || moves < 1 || moves > MOST_MOVES)) return `Other machines at most: a whole number from 1 to ${MOST_MOVES}.`
  return ''
}

/** The order as the server takes it, with the price that was shown. Only for a form without a problem. */
export function orderOf(f: OrderForm, gpus: SaladGpu[]): Record<string, unknown> {
  return {
    gpus: f.gpus, priority: f.priority, countries: readCountries(f.countries) ?? [], cpu: typed(f.cpu), ram_gb: typed(f.ram), disk_gb: typed(f.disk),
    price: orderPrice(f, gpus), dollars: money(f.dollars), window_hours: typed(f.hours), moves: f.go ? typed(f.moves) : 0
  }
}

/** Said again beside the Send button: a chosen GPU that the run does not fit (empty: all fit, or nobody knows). */
export function tooSmall(f: OrderForm, gpus: SaladGpu[]): string {
  const bad = chosen(f.gpus, gpus).find((g) => g.fit?.level === 'no')
  return bad ? `${bad.name} is too small for this run. It would probably stop with a memory error, and that time is paid too.` : ''
}

/** The choice what becomes of the run when SaladCloud takes its machine away. */
export const goOnLabel = (on: GoesOn): string => `${on.states ? 'Continue' : 'Begin again'} on another machine when SaladCloud takes this one away`

/** Beside that choice: from where it goes on, and what that costs. */
export function goOnText(on: GoesOn): string {
  const search = 'Nothing is billed while no machine runs. When none comes within 6 hours, the run ends.'
  if (!on.states) return `This kind of run saves no training state to go on from. It begins from the start on another machine, once at most, and the time before that is paid for too. ${search}`
  const from = on.every ? `from its last training state on this PC (it saves one every ${on.every})` : 'from its last training state on this PC'
  return `The run can then continue ${from}. If none is here yet, it begins from the start. The steps since that state are lost, and the files are copied again. That is paid time, within the same spending limit. ${search}`
}

/** What is different from a machine of your own, said before the send. */
export function truths(f: Pick<OrderForm, 'hours' | 'go'>, on: GoesOn): string[] {
  const h = typed(f.hours)
  const after = !f.go ? 'The run is over then, and what is not on this PC yet is lost.' : on.states ? 'The run can then continue on another machine, from its last training state on this PC. If none is here yet, it begins from the start.' : 'The run can then begin from the start on another machine, once at most.'
  return [
    'The machine belongs to someone else. Your pictures, captions and settings are copied to it.',
    `It can be taken away at any time. ${after}`,
    'Its disk is not kept. This app fetches the files during the run and ends the machine when all of them are here.',
    `Leave this app open. If this PC goes off, SaladCloud ends the machine ${h ? `after about ${h} ${h === 1 ? 'hour' : 'hours'}` : 'by itself'}, and files that are not here by then are lost.`,
    'Copying files there and back is paid time too.'
  ]
}

// ---------------------------------------------------------------- a send

/** Why the Send button is off (empty: it can be pressed). */
export function saladBlocked(p: SaladPreview, c: FileChoice, f: OrderForm, local: boolean): string {
  if (!local) return LOCAL_REASON
  if (p.blockers.length) return blockerText(p.blockers[0])
  if (!p.can_send) return 'This cannot be sent now.'
  if (!p.gpus.length) return p.gpus_message || 'SaladCloud lists no GPU right now.'
  return orderProblem(f, p.gpus) || filesBlocked(p, c, 'the machine')
}

export const sendBodyOf = (p: SaladPreview, c: FileChoice, f: OrderForm, key: string): Record<string, unknown> => ({ ...filesBody(p, c, key), order: orderOf(f, p.gpus) })

export interface SaladAnswer { state: 'sent' | 'uncertain'; send: SaladSend; message: string; repeat?: boolean }

export function postSaladSend(p: SaladPreview, c: FileChoice, f: OrderForm): Promise<Pressed<SaladAnswer>> {
  const about = JSON.stringify(sendBodyOf(p, c, f, ''))
  return keyedPost<SaladAnswer>('salad-send', about, `${SALAD}/sends`, (key) => sendBodyOf(p, c, f, key))
}

export type SaladResult =
  | { kind: 'sent' | 'uncertain'; send: SaladSend; text: string }
  | { kind: 'unknown' | 'changed' | 'refused' | 'no_answer' | 'local_only'; text: string }

const LOOK_AGAIN = ['price', 'changed', 'preview_gone']

/** What a press came to. After `uncertain` and `unknown` nothing is sent again from this dialog. */
export function saladResult(r: Pressed<SaladAnswer>): SaladResult {
  if (r.answer) {
    const { state, send: made, message } = r.answer
    if (state !== 'uncertain') return { kind: 'sent', send: made, text: message }
    return { kind: 'uncertain', send: made, text: `${message.replace(/\.?$/, '.')} The send is on record, and it may have ordered a machine. Look at it below: it is not sent again from here.` }
  }
  const e = r.error as ApiError
  const refused = (e.body as { state?: string } | null | undefined)?.state === 'refused'
  if (r.outcome === 'local_only') return { kind: 'local_only', text: LOCAL_REASON }
  if (r.outcome === 'unknown') return { kind: 'unknown', text: 'No clear answer came, and a machine may have been ordered. Look at the machines on the GPUs page before you do anything else: it is not sent again.' }
  if (r.outcome === 'busy') return { kind: 'no_answer', text: 'The first press is still on its way. Wait a moment, then press Send again.' }
  if (r.outcome === 'no_answer' && !refused) return { kind: 'no_answer', text: 'No answer came, so it may have gone through. Press Send again to ask about the same press: it is not done twice.' }
  if (LOOK_AGAIN.includes(e.code)) return { kind: 'changed', text: `${e.message} Look at the plan again before you send it.` }
  return { kind: 'refused', text: e.message || 'It was refused: nothing was ordered.' }
}

export const saladSendActive = (s: SaladSend): boolean => s.state === 'going' || s.state === 'waiting' || s.state === 'running'

// ---------------------------------------------------------------- a machine

export interface Look { label: string; tone: '' | 'ok' | 'warn' | 'danger' }

const STATES: Record<string, Look> = {
  asked: { label: 'Ordering (not billed)', tone: '' },
  preparing: { label: 'Preparing (not billed)', tone: '' },
  starting: { label: 'Starting (not billed)', tone: '' },
  loading: { label: 'Starting (not billed)', tone: '' },
  running: { label: 'Running', tone: 'ok' },
  leaving: { label: 'Moving to another machine', tone: 'warn' },
  moving: { label: 'Looking for another machine (not billed)', tone: 'warn' },
  stopping: { label: 'Stopping', tone: 'warn' },
  stopped: { label: 'Ended', tone: '' },
  exited: { label: 'Ended', tone: '' },
  gone: { label: 'Ended and removed', tone: '' }
}

export function machineLook(m: SaladMachine): Look {
  if (m.left_alone) return { label: 'Not looked after', tone: 'warn' }
  if (m.on && !m.open) return { label: 'Runs again', tone: 'danger' }
  const look = STATES[m.state] ?? { label: m.state || 'Unknown', tone: '' as const }
  if (!m.alert && !m.on) return look
  return { label: look.label.replace(' (not billed)', ''), tone: m.alert ? 'danger' : look.tone } // (it may have begun since the last look)
}

/** What it costs per hour now: two that run at once are both billed. */
export const burn = (m: SaladMachine): number => (m.price ?? 0) * Math.max(1, m.running)

export function machineMoney(m: SaladMachine): string {
  const bits = [m.running > 1 ? `${perHour(burn(m))} for ${m.running} machines` : perHour(m.price)]
  if (m.limit != null && m.spent != null) {
    bits.push(`${usd(m.spent)} of ${usd(m.limit)} spent`)
    if (m.on && m.price && m.want === 'run') bits.push(`about ${hoursText(Math.max(0, m.limit - m.spent) / burn(m))} left`)
  }
  return bits.join(' · ')
}

/** How often SaladCloud took the machine away (empty: never), and what happens when it does so again. */
export function machineMoves(m: SaladMachine): string {
  if (!m.moves) return ''
  const left = m.moves_max - m.moves
  const next = !m.open || m.want !== 'run' ? '' : left > 0 ? ` The run can move to another machine ${left === 1 ? 'once more' : `at most ${left} more times`}.` : ' If that happens again, the run is over.'
  return `SaladCloud took the machine away ${m.moves === 1 ? 'once' : `${m.moves} times`}.${next}`
}

/** What a stop of this machine does, before it is confirmed. */
export function stopText(m: SaladMachine, canStopRun: boolean): string {
  if (m.state === 'moving') return `The search for another machine ends, and the run does not go on. ${m.on ? 'The old machine is still listed as running: it ends too, and what is not on this PC yet is lost.' : 'What is on this PC stays here.'}`
  return `It ends at once, and its disk is deleted. What is not on this PC yet is lost.${m.job && canStopRun ? ` To keep the files of ${m.job}, use Stop the run instead.` : ''}`
}

/** What may be done with a machine from this browser. A stop only saves money, so any device may ask for it. */
export function machineMenu(m: SaladMachine, local: boolean): { stop: boolean; limit: Gate | null; forget: Gate | null } {
  const going = m.open && (m.want == null || m.want === 'run')
  return {
    stop: going || (m.open ? !!m.alert : m.on && !m.left_alone),
    limit: going && m.ours && m.limit != null ? localGate(local) : null,
    forget: m.open && m.can_forget ? localGate(local) : null
  }
}

/** The end that SaladCloud keeps by itself, for a PC that goes off. */
export function whenEnds(m: SaladMachine, now = Date.now()): string {
  if (m.want !== 'run' || m.ends_at == null || m.ends_at * 1000 <= now) return ''
  const t = new Date(m.ends_at * 1000)
  const day = t.toDateString() === new Date(now).toDateString() ? '' : `${t.toLocaleDateString(undefined, { weekday: 'short', day: 'numeric', month: 'short' })}, `
  return `If this PC goes off, SaladCloud ends it at ${day}${t.toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' })}.`
}
