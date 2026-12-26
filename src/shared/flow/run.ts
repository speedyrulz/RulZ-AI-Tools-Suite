// The files of a run folder (docs/workflow-runner.md) and the rules that need nothing but them: what is a valid file,
// which step comes next, what a request may do, and what to show. Pure: the runner and the launcher read the same.
import { id as itemId, KINDS, name as nameOk, obj, startKey, takesInput, type Corrections, type JobRequest, type Obj, type Problem } from './contract'
import { END_HOW, keysOk, lookOk, noteOk, type EndHow, type LastLook, type RentalNote } from './rentals'
import type { Unsure } from './window'

// ---------- workflow.json ----------

export interface JobStep {
  id: string
  type: 'job'
  app: string
  kind: string
  input: string | null
  where: Obj
  settings: Obj
}

export interface ReviewStep {
  id: string
  type: 'review'
  /** The job step whose result the user looks at. */
  of: string
}

export type Step = JobStep | ReviewStep

export interface Workflow {
  version: 1
  name: string
  steps: Step[]
}

const STEPS_MAX = 50
// (it becomes a folder name, with the number of the attempt behind it)
const STEP_ID = /^[a-z0-9][a-z0-9-]{0,39}$/
const DEVICE = /^(con|prn|aux|nul|com\d|lpt\d)$/
const APP_ID = /^[a-z0-9][a-z0-9-]{0,63}$/

/** The workflow in a `workflow.json`; null when it is not one this version can run. */
export function readWorkflow(x: unknown): Workflow | null {
  if (!obj(x) || x.version !== 1 || !nameOk(x.name) || !Array.isArray(x.steps) || !x.steps.length || x.steps.length > STEPS_MAX) return null
  const steps: Step[] = []
  const jobs = new Set<string>()
  const ids = new Set<string>()
  for (const s of x.steps as unknown[]) {
    if (!obj(s) || typeof s.id !== 'string' || !STEP_ID.test(s.id) || DEVICE.test(s.id) || ids.has(s.id)) return null
    if (s.type === 'review') {
      if (typeof s.of !== 'string' || !jobs.has(s.of)) return null
      steps.push({ id: s.id, type: 'review', of: s.of })
    } else if (s.type === 'job') {
      if (typeof s.app !== 'string' || !APP_ID.test(s.app) || !(KINDS as readonly unknown[]).includes(s.kind)) return null
      const kind = s.kind as string
      if (takesInput(kind) ? typeof s.input !== 'string' || !jobs.has(s.input) : s.input !== null) return null
      if (!obj(s.where) || !obj(s.settings)) return null
      steps.push({ id: s.id, type: 'job', app: s.app, kind, input: s.input as string | null, where: s.where, settings: s.settings })
      jobs.add(s.id)
    } else return null
    ids.add(s.id)
  }
  if (!holdsFit(steps)) return null
  // The second attempt of "a" lies in "a-2", so no other step may have that name.
  for (const i of ids) {
    const base = /^(.+)-\d+$/.exec(i)?.[1]
    if (base !== undefined && ids.has(base)) return null
  }
  return { version: 1, name: x.name, steps }
}

const rentalOf = (s: Step | undefined): Obj | null => (s?.type === 'job' && s.where.place === 'vast' && obj(s.where.rental) ? s.where.rental : null)

const STEP_USED = 'step:'
/**
 * The training whose machine a step uses, by its id; null when it uses none. A workflow is written before anything is
 * rented, so it says `"use": "step:<id>"`. The request of that step gets the start key instead.
 */
export function usedStep(s: Step): string | null {
  const use = rentalOf(s)?.use
  return typeof use === 'string' && use.startsWith(STEP_USED) ? use.slice(STEP_USED.length) : null
}

/**
 * A machine is held only for the very next step, which is the test of that training and uses it: nothing else, not even a
 * review, may come between while it costs money. And a step uses only such a machine.
 */
function holdsFit(steps: Step[]): boolean {
  return steps.every((s, n) => {
    const r = rentalOf(s)
    const next = steps[n + 1]
    if (r?.then === 'hold' && !(s.type === 'job' && s.kind === 'train' && next && usedStep(next) === s.id)) return false
    if (!r || !('use' in r)) return true
    const before = steps[n - 1]
    return (
      s.type === 'job' && s.kind === 'lora-test' && Object.keys(r).length === 2 && (r.then === 'delete' || r.then === 'stop') &&
      before?.type === 'job' && usedStep(s) === before.id && s.input === before.id && rentalOf(before)?.then === 'hold'
    )
  })
}

/** The apps a workflow uses, each once. */
export function appsOf(w: Workflow): string[] {
  return [...new Set(w.steps.flatMap((s) => (s.type === 'job' ? [s.app] : [])))]
}

/** The name of a step's folder, request and log: its id, with the number of a later attempt. */
export const attemptName = (id: string, attempt: number): string => (attempt > 1 ? `${id}-${attempt}` : id)

// ---------- state.json ----------

export const STATUSES = ['checking', 'working', 'waiting-for-you', 'paused', 'stopped', 'failed', 'done', 'closed'] as const
export type Status = (typeof STATUSES)[number]
export const STEP_STATES = ['waiting', 'checking', 'waiting-for-gpu', 'waiting-for-app', 'running', 'waiting-for-you', 'done', 'failed', 'stopped'] as const
export type StepStateName = (typeof STEP_STATES)[number]
export type Wanted = 'pause' | 'stop' | 'close'

export interface Progress {
  text: string
  done?: number
  total?: number
  secondsLeft?: number
}

export interface StepState {
  state: StepStateName
  /** 0 until it is first begun. */
  attempt: number
  /** Its result folder inside the run folder, such as "steps/6-train-2"; null until the attempt begins. */
  out: string | null
  /** Only when a rerun changed them. */
  settings?: Obj
  startedAt: number | null
  endedAt: number | null
  progress: Progress | null
  waitingFor: string | null
  problems: Problem[]
  error: Problem | null
  /** What a `dataset-check` said. */
  verdict: { verdict: string; reasons: string[] } | null
  /** When its command last crashed and was started again by itself. */
  crashedAt: number | null
  /** What may still run after a stop or close that was not certain. Only then, from launcher 1.53.0 on. */
  unsure?: Unsure
}

/** The command that runs now. It started between the two times. */
export interface CommandId {
  pid: number
  startedAt: number
  /** The latest it can have started: the time right after the call that started it. */
  startedBy: number
  program: string
  /** Set when it was not certain that all of it had ended: what was known of it then, the command among them. */
  left?: Left[]
}

/** A program of a command that may still run, or may have left something running. */
export interface Left {
  pid: number
  startedAt: number
  startedBy: number
  program: string
  /** When it was seen to have ended. Only with this do programs count that it left behind: its id may be another's by now. */
  endedAt: number | null
  /** It is the command itself, not something the command started. */
  own: boolean
}

export interface RunState {
  version: 1
  status: Status
  wanted: Wanted | null
  /** With `close`: it is closed also when it is not certain that nothing of it runs any more. */
  anyway?: true
  step: string
  steps: Record<string, StepState>
  corrections: Record<string, Corrections>
  command: CommandId | null
  handled: string[]
  // (all below: only for a workflow with a step on vast.ai)
  /** Every machine this workflow ever rented, stopped and deleted ones too. */
  rentals?: RentalNote[]
  /** Folders of steps on vast.ai whose `job.json` cannot be read: a machine may be named there. */
  unread?: string[]
  /** The rental-end that runs now, or ran when the runner was cut off. */
  end?: RentalEnd
  /** What the user asked for one rental, and has not been carried out yet. */
  asked?: { key: string; how: 'end' | 'delete-anyway' | 'dismiss' }
  /** What the workflow comes to once its rentals are ended. Kept when that failed. */
  after?: Status
  /** Why the workflow is `failed`, or closed with something left: a rental that could not be ended. */
  rentalError?: string
  /** What vast.ai's list said last about the machines of this workflow. */
  look?: LastLook
}

/** The runner's own command that ends rentals, in `ends/<n>/`. */
export interface RentalEnd {
  n: number
  keys: string[]
  how: EndHow
  command: CommandId | null
}

export const HANDLED_MAX = 50

const newStep = (attempt = 0): StepState => ({
  state: 'waiting', attempt, out: null, startedAt: null, endedAt: null, progress: null, waitingFor: null, problems: [], error: null,
  verdict: null, crashedAt: null
})

export function newState(w: Workflow): RunState {
  return {
    version: 1, status: 'checking', wanted: null, step: w.steps[0].id, steps: Object.fromEntries(w.steps.map((s) => [s.id, newStep()])),
    corrections: {}, command: null, handled: []
  }
}

const text = (v: unknown): v is string => typeof v === 'string'
const time = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v >= 0
const orNull = (v: unknown, ok: (x: unknown) => boolean): boolean => v === null || ok(v)
const problem = (v: unknown): boolean => obj(v) && text(v.code) && text(v.message)
const texts = (v: unknown): v is string[] => Array.isArray(v) && v.every(text)

export function correctionsOk(v: unknown): v is Corrections {
  return (
    obj(v) && Array.isArray(v.leaveOut) && v.leaveOut.length <= 100_000 && v.leaveOut.every(itemId) && obj(v.captions) &&
    Object.entries(v.captions).every(([k, t]) => itemId(k) && text(t))
  )
}

const program = (c: unknown): boolean => obj(c) && Number.isInteger(c.pid) && time(c.startedAt) && time(c.startedBy) && text(c.program)
const left = (v: unknown): boolean => Array.isArray(v) && v.every((r) => program(r) && orNull((r as Obj).endedAt, time) && typeof (r as Obj).own === 'boolean')

/** At most this many programs are kept in `unsure`. */
export const UNSURE_MAX = 100

const still = (p: unknown): boolean =>
  obj(p) && Number.isInteger(p.pid) && (p.pid as number) > 0 && text(p.program) && orNull(p.startedAt, time) && typeof p.longJob === 'boolean'

export function unsureOk(v: unknown): v is Unsure {
  return obj(v) && (v.after === 'stop' || v.after === 'close') && time(v.at) && Array.isArray(v.programs) && v.programs.length <= UNSURE_MAX && v.programs.every(still)
}

function stepOk(v: unknown): boolean {
  return (
    obj(v) && (STEP_STATES as readonly unknown[]).includes(v.state) && Number.isInteger(v.attempt) && (v.attempt as number) >= 0 &&
    orNull(v.out, (o) => text(o) && /^steps\/[a-z0-9-]+$/.test(o)) && (v.settings === undefined || obj(v.settings)) &&
    orNull(v.startedAt, time) && orNull(v.endedAt, time) && orNull(v.progress, (p) => obj(p) && text(p.text)) && orNull(v.waitingFor, text) &&
    Array.isArray(v.problems) && v.problems.every(problem) && orNull(v.error, problem) &&
    orNull(v.verdict, (d) => obj(d) && text(d.verdict) && texts(d.reasons)) && orNull(v.crashedAt, time) &&
    (v.unsure === undefined || unsureOk(v.unsure))
  )
}

const maybe = (v: unknown, ok: (x: unknown) => boolean): boolean => v === undefined || ok(v)
const command = (c: unknown): boolean => program(c) && maybe((c as Obj).left, left)
const endOk = (e: unknown): boolean =>
  obj(e) && Number.isInteger(e.n) && (e.n as number) > 0 && keysOk(e.keys) && (END_HOW as readonly unknown[]).includes(e.how) && orNull(e.command, command)
const askedOk = (a: unknown): boolean => obj(a) && startKey(a.key) && ['end', 'delete-anyway', 'dismiss'].includes(a.how as string)

/** What the state says of the rentals. */
const rentalsOk = (x: Obj): boolean =>
  maybe(x.rentals, (v) => Array.isArray(v) && v.every(noteOk)) && maybe(x.unread, texts) && maybe(x.end, endOk) && maybe(x.asked, askedOk) &&
  maybe(x.after, (v) => (STATUSES as readonly unknown[]).includes(v)) && maybe(x.rentalError, text) && maybe(x.look, lookOk)

/** The state in a `state.json`, or why it cannot be used. One that cannot be used is never written over. */
export function readState(x: unknown, w: Workflow): RunState | 'newer' | 'damaged' {
  if (!obj(x)) return 'damaged'
  if (typeof x.version === 'number' && x.version > 1) return 'newer'
  const steps = x.steps
  const corrections = x.corrections
  const ok =
    x.version === 1 && (STATUSES as readonly unknown[]).includes(x.status) && orNull(x.wanted, (v) => ['pause', 'stop', 'close'].includes(v as string)) &&
    w.steps.some((s) => s.id === x.step) && obj(steps) && Object.keys(steps).length === w.steps.length &&
    w.steps.every((s) => Object.hasOwn(steps, s.id) && stepOk(steps[s.id])) && obj(corrections) &&
    Object.entries(corrections).every(([k, c]) => w.steps.some((s) => s.id === k && s.type === 'job') && correctionsOk(c)) &&
    orNull(x.command, command) && texts(x.handled) && (x.anyway === undefined || x.anyway === true) && rentalsOk(x)
  return ok ? (x as unknown as RunState) : 'damaged'
}

/** The first step that is not done; null when all are. */
export function nextStep(w: Workflow, s: RunState): Step | null {
  return w.steps.find((x) => s.steps[x.id].state !== 'done') ?? null
}

/** A step was begun, so all of them had passed their first check. */
export const hasStarted = (s: RunState): boolean => Object.values(s.steps).some((x) => x.attempt > 0)

/** What to show: a workflow that should be working while nobody works on it is interrupted. */
export function shownStatus(s: RunState, alive: boolean): Status | 'interrupted' {
  return !alive && (s.status === 'checking' || s.status === 'working') ? 'interrupted' : s.status
}

/** Kinds that a pause ends at once, since they carry on at the item where they were. */
export function pausesAtOnce(step: JobStep): boolean {
  return ['crawl', 'prepare', 'caption'].includes(step.kind) && step.where.place === 'this-pc'
}

/** Of a step on vast.ai, what `workflow.json` cannot know. */
export interface RentNow {
  /** The start key of the training whose machine the step uses. */
  use?: string
  /** What is still free of the user's limit. */
  mostCost?: number
}

function whereNow(step: JobStep, later: boolean, now: RentNow): Obj {
  const rental = rentalOf(step)
  if (!rental) return step.where
  // (without a key the "step:<id>" stays, which no app accepts; without a number nothing can be rented)
  const said = 'use' in rental ? { ...rental, use: later ? 'later' : (now.use ?? rental.use) } : { ...rental, mostCost: now.mostCost ?? 0 }
  return { ...step.where, rental: said }
}

/** The request a step is checked or started with. `later`: the pictures do not exist yet. */
export function jobRequest(w: Workflow, s: RunState, step: JobStep, folder: string, later = false, now: RentNow = {}): JobRequest {
  let input: JobRequest['input'] = null
  if (step.input !== null) {
    const fix = s.corrections[step.input]
    const leaveOut = [...(fix?.leaveOut ?? [])].sort()
    const captions = Object.fromEntries(Object.entries(fix?.captions ?? {}).filter(([k]) => !leaveOut.includes(k)))
    input = later ? 'later' : { folder: `${folder}\\${(s.steps[step.input].out ?? '').replaceAll('/', '\\')}`, leaveOut, captions }
  }
  return { contract: 1, kind: step.kind, workflow: w.name, input, where: whereNow(step, later, now), settings: s.steps[step.id].settings ?? step.settings }
}

// ---------- requests ----------

export type FlowRequest =
  | { request: 'start' | 'resume' | 'pause' | 'stop' }
  | { request: 'close'; anyway?: true }
  | ({ request: 'continue'; step: string; attempt: number; goOn?: boolean } & Corrections)
  | { request: 'rerun'; step: string; settings: Obj | null }
  | RentalRequest

/**
 * What the user wants with one rented machine, named as the window showed it. `end`: ends it as approved, once more.
 * `delete-anyway`: deletes it with the files that are not on this PC. `dismiss`: the user looked at vast.ai, and a rent
 * that was never answered did not happen.
 */
export interface RentalRequest {
  request: 'rental'
  how: 'end' | 'delete-anyway' | 'dismiss'
  key: string
  label: string
  /** Null for `dismiss` only. */
  instance: number | null
}

/** `<ms>-<8 hex>.json` */
export const REQUEST_NAME = /^\d{13}-[0-9a-f]{8}\.json$/

export const requestName = (at: number, random: string): string => `${String(Math.floor(at)).padStart(13, '0')}-${random}.json`

/** The request in a file; null when it is not one. */
export function readRequest(x: unknown): FlowRequest | null {
  if (!obj(x)) return null
  switch (x.request) {
    case 'start':
    case 'resume':
    case 'pause':
    case 'stop':
      return { request: x.request }
    case 'close':
      if (x.anyway !== undefined && x.anyway !== true) return null
      return { request: 'close', ...(x.anyway ? { anyway: true } : {}) }
    case 'continue': {
      const fix = { leaveOut: x.leaveOut, captions: x.captions }
      if (!text(x.step) || !Number.isInteger(x.attempt) || !correctionsOk(fix) || !(x.goOn === undefined || typeof x.goOn === 'boolean')) return null
      return { request: 'continue', step: x.step, attempt: x.attempt as number, ...fix, ...(x.goOn === undefined ? {} : { goOn: x.goOn }) }
    }
    case 'rerun':
      return text(x.step) && (x.settings === null || obj(x.settings)) ? { request: 'rerun', step: x.step, settings: x.settings } : null
    case 'rental': {
      const { how, key, label, instance } = x
      if ((how !== 'end' && how !== 'delete-anyway' && how !== 'dismiss') || !startKey(key) || !text(label)) return null
      if (!(instance === null ? how !== 'delete-anyway' : how !== 'dismiss' && Number.isInteger(instance))) return null
      return { request: 'rental', how, key, label, instance: instance as number | null }
    }
    default:
      return null
  }
}

/** What a request's rules need to know besides the state. */
export interface Around {
  /** The runner is working on the workflow right now. */
  live: boolean
  /** The step may have a long job that is not over (its `job.json` says so, or cannot be read). */
  openJob(step: string): boolean
  /** The items in the result of a step, each with the id it came from; null when it cannot be read. */
  items(step: string): Map<string, string | null> | null
  /** The settings fit the step. */
  settingsOk(step: JobStep, settings: Obj): boolean
  /** The step rented or used a machine that is not ended yet, in whatever attempt, or that cannot be told. */
  openRental?(step: string): boolean
}

/** `go`: the runner works on from the new state. `no`: why nothing is done. */
export type Answer = { state: RunState; go: boolean } | { no: string }

const ENDED = 'This workflow is over.'

/** Carries out a request on a copy of the state. */
export function answerRequest(w: Workflow, old: RunState | null, r: FlowRequest, a: Around): Answer {
  const s = old ? structuredClone(old) : newState(w)
  const over = s.status === 'done' || s.status === 'closed'
  const here = nextStep(w, s)
  // (whatever it was coming to before: the user goes on. What is still to be ended stays in `rentals`.)
  if (['start', 'resume', 'continue', 'rerun'].includes(r.request)) {
    delete s.after
    delete s.rentalError
  }
  switch (r.request) {
    case 'start':
      if (over) return { no: ENDED }
      if (a.live || hasStarted(s)) return { no: 'This workflow was started already.' }
      return { state: { ...s, status: 'checking', wanted: null }, go: true }
    case 'resume': {
      if (over) return { no: ENDED }
      if (!old) return { no: 'This workflow has not been started yet.' }
      if (a.live) {
        if (s.wanted === 'pause') return { state: { ...s, wanted: null }, go: true }
        return { no: s.wanted ? 'It is being stopped. Resume it after that.' : 'It is working already.' }
      }
      const at = here ? s.steps[here.id] : null
      if (at) at.crashedAt = null
      if (at?.state === 'waiting-for-you') return { state: { ...s, wanted: null, status: 'waiting-for-you' }, go: false }
      return { state: { ...s, wanted: null, status: hasStarted(s) ? 'working' : 'checking' }, go: true }
    }
    case 'pause':
      if (!a.live) return { no: 'Nothing is running, so there is nothing to pause.' }
      if (s.wanted) return { no: s.wanted === 'pause' ? 'It is being paused already.' : 'It is being stopped already.' }
      return { state: { ...s, wanted: 'pause' }, go: true }
    case 'stop':
      if (over || !old) return { no: 'Nothing is running, so there is nothing to stop.' }
      return { state: { ...s, wanted: s.wanted === 'close' ? 'close' : 'stop' }, go: true }
    case 'close':
      if (s.status === 'closed') return { no: ENDED }
      // (one that a runner did not get to finish is asked again, so the new answer counts)
      if (!a.live) delete s.anyway
      return { state: { ...s, wanted: 'close', ...(r.anyway ? { anyway: true } : {}) }, go: true }
    case 'continue': {
      const step = here && here.id === r.step ? here : null
      const at = step ? s.steps[step.id] : null
      const bad = step?.type === 'job' && at?.state === 'failed' && at.verdict?.verdict === 'stop'
      if (over || a.live || !step || !at || at.attempt !== r.attempt || !(at.state === 'waiting-for-you' || bad)) {
        return { no: 'That step is not waiting for an answer any more.' }
      }
      const fix: Corrections = { leaveOut: [...new Set(r.leaveOut)], captions: r.captions }
      const fixes = fix.leaveOut.length + Object.keys(fix.captions).length
      if (step.type === 'job') {
        if (r.goOn === undefined) return { no: 'The answer does not say whether to go on with the dataset as it is.' }
        if (r.goOn) {
          if (bad) return { no: 'This dataset is not good enough to go on with as it is.' }
          // Never leave out silently what the user corrected.
          if (fixes) return { no: 'Going on with the dataset as it is would drop the corrections.' }
        }
      }
      const looked = step.type === 'review' ? step.of : step.id
      const items = fixes ? a.items(looked) : new Map<string, string | null>()
      if (!items || ![...fix.leaveOut, ...Object.keys(fix.captions)].every((i) => items.has(i))) {
        return { no: 'The corrections do not fit the pictures of that step.' }
      }
      if (step.type === 'review') s.corrections[step.of] = fix
      else if (!r.goOn && step.input !== null) {
        // The dataset is made again from the same pictures. What was left out before stays out: it is not shown again.
        const was = s.corrections[step.input] ?? { leaveOut: [], captions: {} }
        const from = (i: string): string => items.get(i) ?? i
        s.corrections[step.input] = {
          leaveOut: [...new Set([...was.leaveOut, ...fix.leaveOut.map(from)])],
          captions: { ...was.captions, ...Object.fromEntries(Object.entries(fix.captions).map(([i, t]) => [from(i), t])) }
        }
      }
      if (step.type === 'job' && !r.goOn) s.steps[step.id] = { ...newStep(at.attempt), ...(at.settings ? { settings: at.settings } : {}) }
      else Object.assign(at, { state: 'done', waitingFor: null })
      return { state: { ...s, wanted: null, status: 'working' }, go: true }
    }
    case 'rerun': {
      const n = w.steps.findIndex((x) => x.id === r.step)
      const step = w.steps[n]
      if (!old || !step || !hasStarted(s)) return { no: 'There is no such step to make again.' }
      if (s.status === 'closed') return { no: ENDED }
      const later = w.steps.slice(n)
      if (a.live || s.command || s.status === 'checking' || s.status === 'working' || later.some((x) => a.openJob(x.id))) {
        return { no: 'Something of it may still be running. Stop it first, then make the step again.' }
      }
      if (later.some((x) => a.openRental?.(x.id))) {
        return { no: 'A machine that this step or a later one rented is not ended yet. End it first, then make the step again.' }
      }
      if (usedStep(step) !== null) return { no: 'This test needs the machine of the training, which was ended after it. Make the training again.' }
      if (w.steps.slice(0, n).some((x) => s.steps[x.id].state !== 'done')) return { no: 'The steps before it are not done yet.' }
      if (r.settings && (step.type !== 'job' || !a.settingsOk(step, r.settings))) return { no: 'The new settings do not fit that step.' }
      for (const x of later) {
        const was = s.steps[x.id]
        const settings = x.id === step.id && r.settings ? r.settings : was.settings
        s.steps[x.id] = { ...newStep(was.attempt), ...(settings ? { settings } : {}) }
        delete s.corrections[x.id]
      }
      return { state: { ...s, wanted: null, status: 'working', step: step.id }, go: true }
    }
    case 'rental': {
      if (a.live) return { no: 'The workflow is at work. Stop it first, or wait until it has ended the machine.' }
      if (s.status === 'checking' || s.status === 'working') return { no: 'The workflow was interrupted. Resume, stop or close it first.' }
      const n = s.rentals?.find((x) => x.rental.key === r.key)?.rental
      if (!n || n.label !== r.label || n.instance !== r.instance || n.state === 'deleted' || n.state === 'none') {
        return { no: 'That machine is not the one that was shown, so nothing was done with it.' }
      }
      if (r.how === 'dismiss' && n.state !== 'asked' && n.state !== 'unclear') return { no: 'That machine was rented, so it cannot be dismissed.' }
      return { state: { ...s, asked: { key: r.key, how: r.how } }, go: false }
    }
  }
}
