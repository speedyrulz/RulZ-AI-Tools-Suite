// What the user approved to spend on vast.ai: one limit for the whole workflow, and for each step the numbers of the
// machine it may rent. The launcher checks both together before anything is saved, writes them to `approval.json` and
// keeps a copy in its own data. The runner rents nothing unless the two are the same and fit `workflow.json`.
import { obj, requestOk, type Obj } from './contract'
import { dollars, usd, worstOf } from './rentals'
import { usedStep, type JobStep, type Step, type Workflow } from './run'

/** The highest limit that can be typed, in dollars. */
export const LIMIT_MAX = 10_000

/** The kinds that run on vast.ai so far. */
export const VAST_KINDS: readonly string[] = ['caption', 'train', 'lora-test']

/** The numbers of a step that rents its own machine. */
export interface RentalAsk {
  gpus: string[]
  /** With the disk in it. */
  pricePerHour: number
  hours: number
  diskGb: number
  mostTraffic: number
  lookHours: number
  /** Always 0 in `workflow.json` and in a draft: the runner works it out before each start. */
  mostCost: number
  then: 'delete' | 'stop' | 'hold'
  /** Captioning only: the model that is downloaded to the machine, as `options` of the Captioner gave it. */
  model?: { name: string; value: unknown }
}

/** `rent` of `approval.json`. */
export interface Rent {
  /** In dollars, for all rentals of the workflow together. */
  limit: number
  /** `where.rental` of each step on vast.ai, by step id. */
  rentals: Record<string, Obj>
}

export const onVast = (s: Step): s is JobStep => s.type === 'job' && s.where.place === 'vast'
export const vastSteps = (w: Workflow): JobStep[] => w.steps.filter(onVast)

/** The approval of a step that rents its own machine; null for one that uses the machine of a training, or none. */
export function rentalAsk(s: Step | undefined): RentalAsk | null {
  if (!s || !onVast(s) || !obj(s.where.rental) || 'use' in s.where.rental) return null
  return s.where.rental as unknown as RentalAsk
}

/** What becomes of a machine in the end: what the step that uses it last was approved to do with it. */
export function endOf(w: Workflow, step: string | null): 'stop' | 'delete' {
  const s = w.steps.find((x) => x.id === step)
  const rental = s && onVast(s) && obj(s.where.rental) ? s.where.rental : null
  if (rental?.then === 'hold') {
    const next = w.steps.find((x) => usedStep(x) === step)
    return next ? endOf(w, next.id) : 'stop'
  }
  return rental?.then === 'delete' ? 'delete' : 'stop'
}

/** The workflow without a limit in it: `mostCost` is 0 until the runner works it out. */
export function withoutCost(w: Workflow): Workflow {
  const steps = w.steps.map((s): Step => (onVast(s) && obj(s.where.rental) && !('use' in s.where.rental) ? { ...s, where: { ...s.where, rental: { ...s.where.rental, mostCost: 0 } } } : s))
  return { ...w, steps }
}

// (the settings are not looked at here: these always fit)
const SAVED = { name: 'a', value: 1 }
const FITS: Record<string, Obj> = {
  caption: { prompt: SAVED, trigger: 'a' },
  train: { config: SAVED, name: 'a', trigger: 'a' },
  'lora-test': { prompts: SAVED, strengths: [1], references: [], trigger: 'a' }
}

const rentalsOf = (w: Workflow): Record<string, Obj> => Object.fromEntries(vastSteps(w).map((s) => [s.id, s.where.rental as Obj]))

/** The most that all machines of a workflow can cost together; null when it rents none. */
export function worstOfAll(w: Workflow): number | null {
  const asks = vastSteps(w).flatMap((s) => rentalAsk(s) ?? [])
  return asks.length ? dollars(asks.reduce((sum, a) => sum + worstOf(a), 0)) : null
}

/** What `approveRent` says, but for the sum of several machines. */
function rentOf(w: Workflow, limit: unknown): Rent | string | null {
  const steps = vastSteps(w)
  if (!steps.length) return null
  if (steps.some((s) => !VAST_KINDS.includes(s.kind))) return 'Only captioning, the training and its test can run on vast.ai so far.'
  if (typeof limit !== 'number' || !Number.isFinite(limit) || limit <= 0) return 'Type how much this workflow may spend on vast.ai.'
  if (limit > LIMIT_MAX) return `The limit for vast.ai can be ${usd(LIMIT_MAX)} at most.`
  for (const s of steps) {
    const use = usedStep(s)
    // (readWorkflow made sure that the step it uses is there and holds its machine)
    const where = use === null ? s.where : { ...s.where, rental: { ...(s.where.rental as Obj), use: 'later' } }
    if (!requestOk('check', { contract: 1, kind: s.kind, workflow: w.name, input: 'later', where, settings: FITS[s.kind] })) {
      return `The numbers for the machine of step ${s.id} do not fit.`
    }
    const ask = rentalAsk(s)
    if (ask && worstOf(ask) > dollars(limit)) {
      return `The machine of step ${s.id} may cost ${usd(worstOf(ask))}, which is more than the limit of ${usd(limit)}.`
    }
  }
  return { limit: dollars(limit), rentals: rentalsOf(withoutCost(w)) }
}

/**
 * Checks the limit and every number of the rentals together. The limit must cover all machines at their most expensive, so that
 * no workflow stops half-way for want of money that was foreseen. Null when nothing of the workflow is on vast.ai; a sentence
 * when it cannot be approved like this.
 */
export function approveRent(w: Workflow, limit: unknown): Rent | string | null {
  const rent = rentOf(w, limit)
  if (rent === null || typeof rent === 'string') return rent
  const most = worstOfAll(w)
  return most !== null && most > rent.limit ? `The machines of this workflow may cost ${usd(most)} together, which is more than the limit of ${usd(rent.limit)}.` : rent
}

/** The same value, whatever the order of its fields. */
export function sameValue(a: unknown, b: unknown): boolean {
  if (Array.isArray(a) || Array.isArray(b)) return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((x, i) => sameValue(x, b[i]))
  if (!obj(a) || !obj(b)) return a === b
  const keys = Object.keys(a)
  return keys.length === Object.keys(b).length && keys.every((k) => Object.hasOwn(b, k) && sameValue(a[k], b[k]))
}

/**
 * The limit, when the approval in the run folder, its copy in the launcher's data and the workflow all say the same. Else
 * why nothing may be rented. Undefined for a file that is not there or cannot be read.
 */
export function approvedLimit(w: Workflow, approval: unknown, copy: unknown): { limit: number } | string {
  const no = 'so nothing is rented. Set this workflow up again.'
  if (!obj(approval) || !obj(approval.rent)) return `What you approved to spend on vast.ai cannot be read in the folder of this workflow, ${no}`
  if (!obj(copy) || !obj(copy.rent)) return `The launcher has no record of what you approved to spend on vast.ai, ${no}`
  if (approval.at !== copy.at || !sameValue(approval.rent, copy.rent)) return `The limit in the folder of this workflow is not the one you approved, ${no}`
  // (whether the limit covers all machines together was asked when it was approved. An older launcher asked for each alone, and what
  // it approved stays approved: the runner counts what is spent before each rent anyway)
  const again = rentOf(w, copy.rent.limit)
  if (again === null || typeof again === 'string' || !sameValue(again, copy.rent)) return `This workflow is not the one you approved, ${no}`
  return { limit: again.limit }
}
