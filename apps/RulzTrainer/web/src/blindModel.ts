// Blind compare and Your votes on the Compare page (phase 4, release 4b), as plain functions (tested): the chooser's
// defaults, the blind view's state machine (a reducer: keys, the one-request-at-a-time lock, reveal marking, the
// resync after a 409, a session that is gone, the done counts) and the Your votes rows. docs/new-ui-contract.md,
// "Phase 4, release 4b". The pictures' sides, the flip and every run name stay on the server.

export type Choice = 'x' | 'y' | 'same' | 'bad' | 'skip'

export const REVEAL_MS = 1600 // how long the two names show after a vote before the next pair

export const CHOICES: { choice: Exclude<Choice, 'skip'>; label: string; key: string }[] = [
  { choice: 'x', label: 'X better', key: '1' },
  { choice: 'y', label: 'Y better', key: '2' },
  { choice: 'same', label: 'Same', key: '3' },
  { choice: 'bad', label: 'Both bad', key: '4' }
]

export const NO_RECORD_NOTE = "Blind compare needs the run's kept pictures in its run record"
export const GONE_TEXT = 'This blind compare ended (the Trainer restarted or it sat unused); votes already cast are kept.'

// ---------- the chooser ----------

export interface BlindOption {
  id: string
  ok: boolean
  note: string
  steps: number[]
  default: number | null
}

export interface Side {
  run: string
  step: number | null
}

/** The step of `steps` nearest to `want` (the lower one when two are as near); null with no steps. */
export function nearestStep(steps: number[], want: number): number | null {
  let best: number | null = null
  for (const s of steps) if (best == null || Math.abs(s - want) < Math.abs(best - want) || (Math.abs(s - want) === Math.abs(best - want) && s < best)) best = s
  return best
}

/** The two sides the chooser starts with: the first two runs that can be compared, each at the slider's step snapped to a step with kept pictures. One usable run gives that run at two steps (the snapped one, then its last, or its first when that is the same). No usable run: nothing chosen. */
export function defaultSides(runs: string[], options: Record<string, BlindOption | undefined>, step: number): [Side, Side] {
  const usable = runs.filter((id) => options[id]?.ok && options[id]!.steps.length)
  const first = usable[0]
  if (!first) return [{ run: runs[0] ?? '', step: null }, { run: runs[1] ?? runs[0] ?? '', step: null }]
  const second = usable[1]
  const x: Side = { run: first, step: nearestStep(options[first]!.steps, step) }
  if (second) return [x, { run: second, step: nearestStep(options[second]!.steps, step) }]
  const steps = options[first]!.steps
  const last = steps[steps.length - 1]
  const other = last !== x.step ? last : steps[0]
  return [x, { run: first, step: other }]
}

/** Why Start cannot go yet (null: it can). */
export function sidesProblem(x: Side, y: Side, options: Record<string, BlindOption | undefined>): string | null {
  for (const [name, s] of [['X', x], ['Y', y]] as const) {
    const o = options[s.run]
    if (!s.run || !o) return `Pick a run for ${name}.`
    if (!o.ok) return o.note || NO_RECORD_NOTE
    if (s.step == null || !o.steps.includes(s.step)) return `Pick a step for ${name}.`
  }
  if (x.run === y.run && x.step === y.step) return 'Pick two different runs or two different steps.'
  return null
}

// ---------- the server's answers ----------

export interface BlindPair {
  id: string
  label: string
  x_img: string
  y_img: string
}

export interface BlindCounts {
  x: number
  y: number
  same: number
  bad: number
  skip: number
}

export interface Names {
  x: string
  y: string
}

/** What the start, state and vote routes answer (the parts the view uses). */
export interface BlindAnswer {
  session?: string
  total: number
  index: number
  counts: BlindCounts
  done: boolean
  pair: BlindPair | null
  revealed?: boolean
  names?: Names | null
  kept?: string | null
  voted?: boolean
}

export const NO_COUNTS: BlindCounts = { x: 0, y: 0, same: 0, bad: 0, skip: 0 }

// ---------- the blind view's state machine ----------

export interface BlindState {
  /** voting: a pair is up; after: the names of the pair just voted show for REVEAL_MS; done: no pair left; gone: the server forgot the session. */
  phase: 'voting' | 'after' | 'done' | 'gone'
  session: string
  total: number
  index: number
  pair: BlindPair | null
  counts: BlindCounts
  /** One request at a time: a vote or a reveal is on its way. */
  inFlight: boolean
  /** The Show names switch. */
  showNames: boolean
  /** The pairs the server marked revealed, with their names (a reveal stays on the server whatever the switch does). */
  revealed: Record<string, Names>
  after: { names: Names | null; next: BlindAnswer } | null
  note: string | null
  error: string | null
}

export type BlindEvent =
  | { t: 'begin'; answer: BlindAnswer & { session: string }; showNames?: boolean }
  | { t: 'toggle'; on: boolean }
  | { t: 'send' }
  | { t: 'voted'; choice: Choice; answer: BlindAnswer }
  | { t: 'advance' }
  | { t: 'failed'; message: string }
  | { t: 'resync'; answer: BlindAnswer; note: string }
  | { t: 'revealing' }
  | { t: 'revealed'; pair: string; names: Names }
  | { t: 'gone' }

function settle(s: BlindState, a: BlindAnswer): BlindState {
  const revealed = { ...s.revealed }
  if (a.pair && a.revealed && a.names) revealed[a.pair.id] = a.names
  return { ...s, phase: a.done || !a.pair ? 'done' : 'voting', total: a.total, index: a.index, pair: a.done ? null : a.pair, counts: a.counts, revealed, after: null, inFlight: false }
}

export function startState(): BlindState {
  return { phase: 'voting', session: '', total: 0, index: 0, pair: null, counts: { ...NO_COUNTS }, inFlight: false, showNames: false, revealed: {}, after: null, note: null, error: null }
}

export function blindReduce(s: BlindState, e: BlindEvent): BlindState {
  switch (e.t) {
    case 'begin':
      return settle({ ...startState(), session: e.answer.session, showNames: e.showNames ?? false }, e.answer)
    case 'toggle':
      return { ...s, showNames: e.on }
    case 'send':
      // one vote at a time: nothing is sent while a request is on its way, after the last pair, or while the names show
      return canVote(s) ? { ...s, inFlight: true, error: null, note: null } : s
    case 'revealing':
      return s.phase === 'voting' && !s.inFlight ? { ...s, inFlight: true, error: null } : s
    case 'revealed':
      return { ...s, inFlight: false, revealed: { ...s.revealed, [e.pair]: e.names } }
    case 'voted': {
      if (!s.inFlight) return s
      if (e.choice === 'skip' || e.answer.voted === false) return { ...settle(s, e.answer), note: e.answer.kept ? keptNote(e.answer.kept) : null }
      return { ...s, phase: 'after', inFlight: false, counts: e.answer.counts, after: { names: e.answer.names ?? null, next: e.answer }, note: e.answer.kept ? keptNote(e.answer.kept) : null }
    }
    case 'advance':
      return s.phase === 'after' && s.after ? settle(s, s.after.next) : s
    case 'failed':
      return { ...s, inFlight: false, error: e.message }
    case 'resync':
      return { ...settle(s, e.answer), note: e.note }
    case 'gone':
      return { ...s, phase: 'gone', inFlight: false, after: null, pair: null }
  }
}

export function keptNote(name: string): string {
  return `Your votes file could not be read; it was kept as ${name} and a new one started.`
}

/** May a vote or skip be sent now? A pair is up, nothing is in flight, and (with Show names on) its reveal has arrived, so the vote is recorded as it was seen. */
export function canVote(s: BlindState): boolean {
  if (s.phase !== 'voting' || s.inFlight || !s.pair) return false
  return !(s.showNames && !s.revealed[s.pair.id])
}

/** The pair to reveal on the server now: Show names is on, its names are not here yet and nothing is on its way. */
export function needsReveal(s: BlindState): string | null {
  if (s.phase !== 'voting' || s.inFlight || !s.pair || !s.showNames || s.revealed[s.pair.id]) return null
  return s.pair.id
}

/** The names on screen: the pair just voted shows its own for a moment; a pair on screen shows them while the switch is on. */
export function shownNames(s: BlindState): Names | null {
  if (s.phase === 'after') return s.after?.names ?? null
  if (s.phase === 'voting' && s.showNames && s.pair) return s.revealed[s.pair.id] ?? null
  return null
}

// ---------- keys ----------

export interface KeyInfo {
  key: string
  ctrlKey?: boolean
  metaKey?: boolean
  altKey?: boolean
  /** The element that has the focus (its tag, type and whether it is editable text). */
  tag?: string
  type?: string
  editable?: boolean
}

const TEXT_TYPES = new Set(['text', 'search', 'number', 'email', 'password', 'url', 'tel', ''])

/** The vote a key stands for: 1 X better, 2 Y better, 3 Same, 4 Both bad, S skip; null for anything else. Keys are ignored while the focus is in a text input (or a select or textarea) and with Ctrl, Alt or Meta held. Esc is the dialog's own (Stop). */
export function keyChoice(k: KeyInfo): Choice | null {
  if (k.ctrlKey || k.metaKey || k.altKey) return null
  const tag = (k.tag ?? '').toLowerCase()
  if (k.editable || tag === 'textarea' || tag === 'select') return null
  if (tag === 'input' && TEXT_TYPES.has((k.type ?? '').toLowerCase())) return null
  switch (k.key) {
    case '1': return 'x'
    case '2': return 'y'
    case '3': return 'same'
    case '4': return 'bad'
    case 's':
    case 'S': return 'skip'
    default: return null
  }
}

// ---------- the 409 and 404 of the routes ----------

/** The answer inside a 409 {error: 'stale', ...} body (the server's current pair), when it has one. */
export function staleAnswer(body: unknown): BlindAnswer | null {
  if (!body || typeof body !== 'object') return null
  const o = body as Record<string, unknown>
  if (o.error !== 'stale' || typeof o.total !== 'number' || !o.counts) return null
  return o as unknown as BlindAnswer
}

export const STALE_NOTE = 'That pair had already been answered; this is the one the Trainer is on.'

export function doneLines(c: BlindCounts): { label: string; n: number }[] {
  return [{ label: 'X better', n: c.x }, { label: 'Y better', n: c.y }, { label: 'Same', n: c.same }, { label: 'Both bad', n: c.bad }, { label: 'Skipped', n: c.skip }]
}

// ---------- Your votes ----------

export interface VoteRow {
  key: string
  item: string
  run: string | null
  step: number | null
  wins: number
  losses: number
  ties: number
  bad: number
  share: number | null
  share_text: string
}

export interface AgreementRow {
  n: number
  agree: number
  share: number | null
  share_text: string
}

export interface VotesAnswer {
  rows: VoteRow[]
  counted: number
  unblind: number
  total: number
  all: boolean
  agreement: Record<string, AgreementRow>
  combined_sentence: string
  unreadable: { reason: string; message: string } | null
  kept_aside: string | null
}

export const SCORER_LABEL: Record<string, string> = { face: 'Face', body: 'Body', gold: 'Gold', combined: 'Combined' }

/** The scorers that have votes, in the classic's order. */
export function agreementRows(a: VotesAnswer | null): { scorer: string; n: number; agree: number; share: string }[] {
  if (!a) return []
  return ['face', 'body', 'gold', 'combined'].filter((k) => a.agreement[k]?.n).map((k) => ({ scorer: SCORER_LABEL[k], n: a.agreement[k].n, agree: a.agreement[k].agree, share: a.agreement[k].share_text }))
}

/** The note under the table, as the classic words it. */
export function votesNote(a: VotesAnswer): string {
  const counted = a.counted
  const parts = [counted ? `${counted} blind vote${counted === 1 ? '' : 's'} counted.` : 'No blind votes yet.']
  parts.push(a.all ? 'Showing all your votes.' : 'Showing the votes that involve the compared runs.')
  if (a.unblind) parts.push(`${a.unblind} vote${a.unblind === 1 ? '' : 's'} with the names shown ${a.unblind === 1 ? 'is' : 'are'} not counted.`)
  return parts.join(' ')
}

export function forgetText(total: number): string {
  return `Forget all ${total} vote${total === 1 ? '' : 's'}? This also forgets Test LoRAs votes and cannot be undone.`
}

/** Which page run a row belongs to: the run whose record id the row names (`history:<id>`, or a run whose own answer says its record id). */
export function rowRunId(row: VoteRow, pageRuns: { id: string; recordId?: string | null }[]): string | null {
  if (!row.run) return null
  const hit = pageRuns.find((r) => r.recordId === row.run || r.id === `history:${row.run}`)
  return hit ? hit.id : null
}
