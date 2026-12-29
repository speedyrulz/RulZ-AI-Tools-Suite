// The job contract (docs/job-contract.md) as checks: what the runner asks an app's job command, and what it accepts from
// it. tests/fixtures/job-contract.json has the good and bad cases every app runs too.
import { sendPathOk } from '../sendTo'

export type Obj = Record<string, unknown>
const PREFIX = '@rulz-job '
/** The longest line of a command that counts, in bytes. */
export const LINE_MAX = 64 * 1024
/** The longest request, in bytes. */
export const REQUEST_MAX = 8 * 1024 * 1024
export const KINDS = ['crawl', 'prepare', 'caption', 'dataset-check', 'train', 'lora-test', 'rental-end'] as const
const ON_VAST = ['caption', 'train', 'lora-test']
const NO_INPUT = ['crawl', 'rental-end']
const ERRORS = ['bad-request', 'missing', 'nothing-left', 'busy', 'no-offer', 'over-limit', 'rental-unclear', 'rental-left', 'files-missing', 'job-lost', 'failed']
const RENTAL_STATES = ['asked', 'unclear', 'none', 'starting', 'running', 'stopped', 'deleted'] as const

export const obj = (v: unknown): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v)
const text = (v: unknown, max = 2000): v is string => typeof v === 'string' && v.trim() !== '' && v.length <= max
const num = (v: unknown, lo: number, hi: number): v is number => typeof v === 'number' && Number.isFinite(v) && v >= lo && v <= hi
const int = (v: unknown, lo: number, hi: number): v is number => num(v, lo, hi) && Number.isInteger(v)
const above0 = (v: unknown, hi: number): v is number => num(v, 0, hi) && v > 0
const one = (v: unknown, of: readonly string[]): v is string => typeof v === 'string' && of.includes(v)
const list = (v: unknown, lo: number, hi: number, each: (x: unknown) => boolean): v is unknown[] =>
  Array.isArray(v) && v.length >= lo && v.length <= hi && v.every(each)
const only = (v: Obj, fields: string[]): boolean => {
  const keys = Object.keys(v)
  return keys.length === fields.length && fields.every((f) => keys.includes(f))
}
const hasControl = (s: string): boolean => [...s].some((c) => c.charCodeAt(0) < 32 || c.charCodeAt(0) === 127)
/** The contract's rule for the name of a workflow and of a LoRA. */
export const name = (v: unknown): v is string => typeof v === 'string' && /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(v)
/** The contract's rule for the id of an item. */
export const id = (v: unknown): v is string => typeof v === 'string' && /^[A-Za-z0-9_-]{1,64}$/.test(v)
const key = (v: unknown): v is string => typeof v === 'string' && /^rulz-flow-[0-9a-f]{16}$/.test(v)
/** The contract's rule for a start key, for the runner's own record of the rentals. */
export const startKey = key
const sha = (v: unknown): v is string => typeof v === 'string' && /^[0-9a-f]{64}$/.test(v)
const folder = (v: unknown): v is string => typeof v === 'string' && sendPathOk('folder', v)
const trigger = (v: unknown): boolean => text(v, 100) && !hasControl(v)
const saved = (v: unknown): boolean => obj(v) && only(v, ['name', 'value']) && text(v.name, 200) && v.value !== null

/** Why a job cannot be done, as an app says it. */
export interface Problem {
  code: string
  message: string
}

/** What the user changed in the result of the step before. */
export interface Corrections {
  leaveOut: string[]
  captions: Record<string, string>
}

export interface JobRequest {
  contract: 1
  kind: string
  workflow: string
  input: ({ folder: string } & Corrections) | 'later' | null
  where: Obj
  settings: Obj
}

export interface JobItem {
  id: string
  state: 'done' | 'left-out'
  file: string
  sha256: string
  from: string | null
  reason?: string
  caption?: { file: string; sha256: string }
}

/** A `result.json` that resultOk accepted. */
export interface JobResult {
  kind: string
  items: JobItem[]
  summary: Obj
}

/** A rented machine, as a `rental` line and `job.json` have it. Prices are in dollars, times in ms since 1970. */
export interface Rental {
  key: string
  label: string
  state: (typeof RENTAL_STATES)[number]
  /** Null for `asked`, `unclear` and `none`. */
  instance: number | null
  gpu: string
  pricePerHour: number
  /** Null: not known. Never 0 for that. */
  diskPerDay: number | null
  /** The most its uploads and downloads may cost, as approved. */
  mostTraffic: number
  /** Right before the rent was sent. Null only for `none`. */
  startedAt: number | null
  /** The latest the machine's own timer lets it run, with the 30 minutes for fetching. */
  timerEndsAt: number | null
  /** The machine stays for the next step. From the end of the job on it is the runner's to end. */
  held?: true
}

/** A `job.json` that jobOk accepted. */
export interface JobFile {
  key: string
  state: 'asked' | 'started' | 'ended'
  programs: { pid: number; startedAt: number; exe: string }[]
  rentals: Rental[]
}

export type JobEvent = Obj & { event: string }

/** The kind reads the result of an earlier step. */
export const takesInput = (kind: string): boolean => !NO_INPUT.includes(kind)

/** A name inside `--out`: the path rule applied to it as if it lay in a plain folder. */
export function outNameOk(v: unknown): boolean {
  return typeof v === 'string' && !v.includes('\\') && sendPathOk('folder', 'D:\\out\\' + v.split('/').join('\\'))
}

function website(v: unknown): boolean {
  if (!text(v)) return false
  try {
    const u = new URL(v)
    return (u.protocol === 'https:' || u.protocol === 'http:') && u.username === '' && u.password === ''
  } catch {
    return false
  }
}

const SETTINGS: Record<string, [string[], (s: Obj) => boolean]> = {
  crawl: [
    ['source', 'keep', 'most', 'signIn'],
    (s) =>
      obj(s.source) &&
      ((only(s.source, ['website']) && website(s.source.website)) || (only(s.source, ['folder']) && folder(s.source.folder))) &&
      typeof s.keep === 'string' && int(s.most, 1, 5000) && typeof s.signIn === 'boolean'
  ],
  prepare: [
    ['cropAround', 'notFound', 'cleanUp'],
    (s) => typeof s.cropAround === 'string' && one(s.notFound, ['leave-out', 'keep-whole']) && one(s.cleanUp, ['none', 'light', 'strong'])
  ],
  caption: [['prompt', 'trigger'], (s) => saved(s.prompt) && trigger(s.trigger)],
  'dataset-check': [['fewest', 'flaggedPercent', 'trigger'], (s) => int(s.fewest, 1, 5000) && num(s.flaggedPercent, 0, 100) && trigger(s.trigger)],
  train: [['config', 'name', 'trigger'], (s) => saved(s.config) && name(s.name) && trigger(s.trigger)],
  'lora-test': [
    ['prompts', 'strengths', 'references', 'trigger'],
    (s) => saved(s.prompts) && list(s.strengths, 1, 10, (x) => above0(x, 2)) && list(s.references, 0, 100, folder) && trigger(s.trigger)
  ],
  'rental-end': [
    ['rentals', 'then'],
    (s) =>
      list(s.rentals, 1, 20, (x) => obj(x) && only(x, ['key', 'steps']) && key(x.key) && list(x.steps, 1, 20, folder)) &&
      one(s.then, ['stop', 'delete', 'delete-anyway', 'dismiss'])
  ]
}

function whereOk(verb: string, kind: string, w: unknown): boolean {
  if (!obj(w)) return false
  if (w.place === 'this-pc') {
    return only(w, ['place', 'gpu']) && (w.gpu === null || (typeof w.gpu === 'string' && /^GPU-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/.test(w.gpu)))
  }
  const r = w.rental
  if (w.place !== 'vast' || !ON_VAST.includes(kind) || !only(w, ['place', 'rental']) || !obj(r)) return false
  // (a machine an earlier step held: only the Trainer's test follows its training. A request names it by its start key; the
  // "step:<id>" of a workflow is for readWorkflow in run.ts. "later": nothing is rented yet, so there is no key)
  if ('use' in r) {
    return kind === 'lora-test' && only(r, ['use', 'then']) && (r.use === 'later' ? verb === 'check' : key(r.use)) && one(r.then, ['delete', 'stop'])
  }
  return (
    // (which model is downloaded there: a model on this PC is of no use to a rented machine)
    only(r, ['gpus', 'pricePerHour', 'hours', 'diskGb', 'mostTraffic', 'lookHours', 'mostCost', 'then', ...(kind === 'caption' ? ['model'] : [])]) &&
    (kind !== 'caption' || saved(r.model)) &&
    list(r.gpus, 1, 20, (g) => text(g, 60)) && above0(r.pricePerHour, 100) && above0(r.hours, 168) && int(r.diskGb, 1, 10000) &&
    num(r.mostTraffic, 0, 1000) && num(r.lookHours, 0, 168) && num(r.mostCost, 0, 100000) && one(r.then, kind === 'train' ? ['delete', 'stop', 'hold'] : ['delete', 'stop'])
  )
}

function inputOk(verb: string, kind: string, i: unknown): boolean {
  if (NO_INPUT.includes(kind)) return i === null
  if (i === 'later') return verb === 'check'
  return (
    obj(i) && only(i, ['folder', 'leaveOut', 'captions']) && folder(i.folder) && list(i.leaveOut, 0, 100000, id) &&
    obj(i.captions) && Object.entries(i.captions).every(([k, v]) => id(k) && typeof v === 'string')
  )
}

export function requestOk(verb: string, r: unknown): boolean {
  if (!obj(r) || !only(r, ['contract', 'kind', 'workflow', 'input', 'where', 'settings'])) return false
  if (r.contract !== 1 || !one(r.kind, KINDS) || !name(r.workflow) || !obj(r.settings)) return false
  const [fields, ok] = SETTINGS[r.kind]
  return only(r.settings, fields) && ok(r.settings) && inputOk(verb, r.kind, r.input) && whereOk(verb, r.kind, r.where)
}

const maybe = (v: unknown, ok: (x: unknown) => boolean): boolean => v === undefined || ok(v)
const count = (v: unknown): boolean => int(v, 0, 1e9)
const EVENTS: Record<string, (e: Obj) => boolean> = {
  options: (e) => obj(e.lists) && Object.values(e.lists).every((l) => list(l, 0, 10000, saved)),
  check: (e) =>
    e.contract === 1 && text(e.version, 50) && list(e.problems, 0, 100, (p) => obj(p) && one(p.code, ERRORS) && text(p.message)) &&
    obj(e.needs) && count(e.needs.vramMb) && count(e.needs.diskMb),
  progress: (e) =>
    text(e.text) && maybe(e.done, count) && maybe(e.total, count) && maybe(e.secondsLeft, count) &&
    (e.total === undefined || (e.done !== undefined && (e.done as number) <= (e.total as number))),
  item: (e) => id(e.id) && ((e.state === 'done' && outNameOk(e.file)) || (e.state === 'left-out' && text(e.reason))),
  rental: (e) => rentalOk(e),
  note: (e) => one(e.level, ['info', 'warning', 'waiting']) && text(e.message),
  error: (e) => one(e.code, ERRORS) && text(e.message) && typeof e.retry === 'boolean',
  done: () => true
}

/** One rental, as a line and as `job.json` have it. */
export function rentalOk(r: Obj): boolean {
  const exists = !one(r.state, ['asked', 'unclear', 'none'])
  return (
    key(r.key) && text(r.label, 100) && one(r.state, RENTAL_STATES) && (exists ? int(r.instance, 1, 1e15) : r.instance === null) && text(r.gpu, 60) &&
    above0(r.pricePerHour, 100) && (r.diskPerDay === null || num(r.diskPerDay, 0, 1000)) && num(r.mostTraffic, 0, 1000) &&
    (r.startedAt === null ? r.state === 'none' : int(r.startedAt, 1e12, 1e14)) &&
    (r.timerEndsAt === null ? r.state !== 'running' : int(r.timerEndsAt, 1e12, 1e14)) &&
    maybe(r.held, (h) => h === true && r.state === 'running')
  )
}

/** An event this version knows; others are valid and ignored. */
export const knownEvent = (event: string): boolean => Object.hasOwn(EVENTS, event)

/** The event in a line; null for a line of the log or one that is not valid. */
export function readLine(line: string): JobEvent | null {
  if (!line.startsWith(PREFIX) || line.length > LINE_MAX || new TextEncoder().encode(line).length > LINE_MAX) return null
  try {
    const e: unknown = JSON.parse(line.slice(PREFIX.length))
    if (!obj(e) || typeof e.event !== 'string') return null
    return !knownEvent(e.event) || EVENTS[e.event](e) ? (e as JobEvent) : null
  } catch {
    return null
  }
}

const NO_SOURCE = ['crawl', 'train', 'lora-test']
/** The kind makes its items from the items of its input, one by one. */
export const itemsFromInput = (kind: string): boolean => takesInput(kind) && !NO_SOURCE.includes(kind)

function itemOk(kind: string, i: Obj): boolean {
  if (NO_SOURCE.includes(kind) ? i.from !== null : !id(i.from)) return false
  if (i.state === 'left-out') return text(i.reason)
  if (i.state !== 'done' || !outNameOk(i.file) || !sha(i.sha256)) return false
  const c = i.caption
  if (kind === 'caption' || kind === 'dataset-check') {
    if (!obj(c) || !outNameOk(c.file) || !sha(c.sha256) || !list(c.problems, 0, 20, (p) => text(p, 200))) return false
  }
  if (kind === 'lora-test' && !(id(i.save) && num(i.strength, 0, 2) && text(i.prompt))) return false
  return true
}

export function resultOk(r: unknown): boolean {
  if (!obj(r) || r.contract !== 1 || !one(r.kind, KINDS) || !text(r.version, 50) || !Array.isArray(r.items) || !obj(r.summary)) return false
  const kind = r.kind
  const items: unknown[] = r.items
  const ids = new Set<string>()
  for (const i of items) {
    if (!obj(i) || !id(i.id) || ids.has(i.id) || !itemOk(kind, i)) return false
    ids.add(i.id)
  }
  const s = r.summary
  const done = new Set(items.filter((i): i is Obj => obj(i) && i.state === 'done').map((i) => i.id))
  if (kind === 'dataset-check') return one(s.verdict, ['ok', 'look', 'stop']) && list(s.reasons, 0, 100, (x) => text(x)) && (s.verdict === 'ok' || (s.reasons as unknown[]).length > 0)
  if (kind === 'train') {
    // (`config` came with the commands of the apps: a runner of launcher 1.51.0 did not ask for it)
    const c = s.config
    return (s.best === null || done.has(s.best as string)) && (c === undefined || (obj(c) && outNameOk(c.file) && sha(c.sha256)))
  }
  if (kind === 'lora-test') return s.best === null || (obj(s.best) && id(s.best.save) && above0(s.best.strength, 2) && num(s.best.score, 0, 100))
  if (kind === 'rental-end') return items.length === 0 && list(s.rentals, 1, 20, (x) => obj(x) && key(x.key) && one(x.state, RENTAL_STATES) && list(x.missing, 0, 100000, (m) => text(m)))
  return Object.keys(s).length === 0
}

/** The step was approved to leave its machine for the next one. */
const mayHold = (by: unknown): boolean =>
  obj(by) && by.kind === 'train' && obj(by.where) && by.where.place === 'vast' && obj(by.where.rental) && by.where.rental.then === 'hold'

/**
 * `job.json`: the truth about a long job and its rentals. `by` is the request it was started with, or the step of the
 * workflow. Without it, or with anything else, no rental may be held: such a file is refused, so the job counts as one that
 * may still run.
 */
export function jobOk(j: unknown, by?: unknown): boolean {
  return (
    obj(j) && j.contract === 1 && key(j.key) && one(j.state, ['asked', 'started', 'ended']) &&
    list(j.programs, 0, 20, (p) => obj(p) && int(p.pid, 1, 2 ** 32) && int(p.startedAt, 1e12, 1e14) && outNameOk(p.exe)) &&
    list(j.rentals, 0, 20, (r) => obj(r) && rentalOk(r)) &&
    new Set((j.rentals as Obj[]).map((r) => r.key)).size === (j.rentals as Obj[]).length &&
    // (only the machine of this very job, so one at most: the next step finds it by the job's key)
    (j.rentals as Obj[]).every((r) => !r.held || (r.key === j.key && mayHold(by))) &&
    // (an ended job leaves nothing that may still be running or is not settled, but for a machine that is held)
    (j.state !== 'ended' || (j.rentals as Obj[]).every((r) => r.held || one(r.state, ['stopped', 'deleted', 'none'])))
  )
}

/**
 * The finished items in `items.jsonl`, each id once, in the order they first appear; of two lines with the same id the
 * last one counts. Null when the file belongs to other work or is damaged.
 */
export function finishedItems(kind: string, work: string, lines: string[]): Obj[] | null {
  const read = (line: string): unknown => {
    try {
      return JSON.parse(line)
    } catch {
      return null
    }
  }
  const first = read(lines[0] ?? '')
  if (!obj(first) || first.contract !== 1 || first.work !== work) return null
  const found = new Map<string, Obj>()
  for (const [n, line] of lines.slice(1).entries()) {
    const i = read(line)
    const ok = obj(i) && id(i.id) && itemOk(kind, i) && (i.source === null || sha(i.source))
    // (only the last line may be cut off: the command was ended while it wrote)
    if (!ok && n < lines.length - 2) return null
    if (ok) found.set((i as Obj).id as string, i as Obj)
  }
  return [...found.values()]
}

/** What an ended command means: its exit code, its last valid line, and for `run` whether the result was accepted. */
export function ending(verb: string, code: number, last: string | null, result: boolean): 'done' | 'failed' | 'stopped' | 'crashed' {
  if (code === 0 && last === 'done' && (verb !== 'run' || result)) return 'done'
  if (code === 2 && last === 'error') return 'failed'
  if (code === 3) return 'stopped'
  return 'crashed'
}
