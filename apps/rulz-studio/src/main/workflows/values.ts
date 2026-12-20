// Checks what the page wants to run and turns it into jobs. Every value is held against the snapshot's own field and
// against what the server offers right now; a value the workflow was saved with is always allowed, because the server
// itself decides about those. No message quotes a value: it may be a key typed into the wrong field.
import { MAX_SEED, type InputRef, type JobSettings, type LoraPick, type SeedMode } from '@shared/types'
import {
  WORKFLOW_COUNT_MAX,
  WORKFLOW_RECIPE_ID,
  WORKFLOW_TEXT_MAX,
  isInputRefValue,
  type WorkflowField,
  type WorkflowFieldId,
  type WorkflowRunRequest,
  type WorkflowValue
} from '@shared/workflows'
import { isRecord } from '../validate'
import { holdsKey, isKey, safeText } from './keys'
import type { Snapshot } from './store'

export type Values = Record<WorkflowFieldId, WorkflowValue>
export type SeedModes = Record<WorkflowFieldId, SeedMode>

const named = (f: WorkflowField): string => `"${safeText(f.label)}" (${safeText(f.group)})`

/** Why `value` cannot go into the field, or undefined. `choices` is undefined when no server could be asked. */
export function valueProblem(f: WorkflowField, value: unknown, choices: (string | number)[] | undefined, hasInput: (ref: InputRef) => boolean): string | undefined {
  if (value === f.value) return undefined
  switch (f.kind) {
    case 'readonly':
      return `${named(f)} cannot be changed here.`
    case 'boolean':
      return typeof value === 'boolean' ? undefined : `${named(f)} must be on or off.`
    case 'int':
    case 'float': {
      if (typeof value !== 'number' || !Number.isFinite(value)) return `${named(f)} must be a number.`
      if (f.kind === 'int' && !Number.isSafeInteger(value)) return `${named(f)} must be a whole number.`
      if (f.min !== undefined && value < f.min) return `${named(f)} must be at least ${f.min}.`
      if (f.max !== undefined && value > f.max) return `${named(f)} must be at most ${f.max}.`
      return undefined
    }
    case 'text':
    case 'multiline':
      if (typeof value !== 'string') return `${named(f)} must be text.`
      return value.length > WORKFLOW_TEXT_MAX ? `${named(f)} is too long (at most ${WORKFLOW_TEXT_MAX} characters).` : undefined
    case 'image':
    case 'choice':
      if (f.kind === 'image' && isInputRefValue(value)) {
        return hasInput(value) ? undefined : `The picture for ${named(f)} is gone from RulZ Render's input folder. Choose it again.`
      }
      if (typeof value !== 'string' && typeof value !== 'number') return `${named(f)} must be one of its choices.`
      return choices === undefined || choices.includes(value) ? undefined : `${named(f)}: the server no longer offers this choice. Pick another one.`
  }
}

/** The values of a run, checked: every field that can be set, with the saved value where the page gave none. */
export function checkValues(
  s: Snapshot,
  given: unknown,
  choicesFor: (f: WorkflowField) => (string | number)[] | undefined,
  hasInput: (ref: InputRef) => boolean
): Values {
  if (!isRecord(given)) throw new Error('The values of the form are missing.')
  const byId = new Map(s.fields.map((f) => [f.id, f]))
  for (const [id, value] of Object.entries(given)) {
    const f = byId.get(id)
    if (!f) throw new Error('This form has changed since the page opened it. Open the workflow again.')
    // the key check comes first: nothing else is said about a key
    if (value !== f.value && (holdsKey(value) || f.targets.some((t) => isKey(t.input, value)))) {
      throw new Error(`${named(f)} looks like it holds an API key or a password. RulZ Render never stores or sends keys: remove it.`)
    }
    const problem = valueProblem(f, value, choicesFor(f), hasInput)
    if (problem) throw new Error(problem)
  }
  const out: Values = {}
  for (const f of s.fields) {
    if (f.kind === 'readonly') continue
    const value = Object.hasOwn(given, f.id) ? (given[f.id] as WorkflowValue) : f.value
    if (value !== null) out[f.id] = value
  }
  return out
}

export function checkSeedModes(s: Snapshot, given: unknown): SeedModes {
  if (!isRecord(given)) throw new Error('The seed modes of the form are missing.')
  const out: SeedModes = {}
  for (const f of s.fields) {
    if (f.seedMode === undefined) continue
    const mode = Object.hasOwn(given, f.id) ? given[f.id] : f.seedMode
    if (mode !== 'random' && mode !== 'fixed' && mode !== 'increment') throw new Error(`${named(f)} has no such seed mode.`)
    out[f.id] = mode
  }
  return out
}

export function checkCount(v: unknown): number {
  if (typeof v !== 'number' || !Number.isInteger(v) || v < 1 || v > WORKFLOW_COUNT_MAX) {
    throw new Error(`Run between 1 and ${WORKFLOW_COUNT_MAX} at a time.`)
  }
  return v
}

/** The seed of job `index`: random within the field's own limits, or counted on from the typed one, around at the top. In
 *  Random mode the page has rolled the first one already and shows it, so the first job takes it, as on Create. */
export function seedOf(f: WorkflowField, mode: SeedMode, base: number, index: number, random: () => number): number {
  if (mode === 'fixed') return base
  const top = Math.min(MAX_SEED, f.max ?? MAX_SEED)
  if (mode === 'random') {
    // a negative seed means "pick one" to some nodes, so a random one is never negative unless the field allows no other
    const low = Math.min(top, Math.max(0, f.min ?? 0))
    if (index === 0 && Number.isSafeInteger(base) && base >= low && base <= top) return base
    return low + Math.min(top - low, Math.floor(random() * (top - low + 1)))
  }
  const low = Math.min(top, f.min ?? 0)
  const start = Math.min(top, Math.max(low, Number.isSafeInteger(base) ? base : top))
  const span = BigInt(top) - BigInt(low) + 1n
  return Number(BigInt(low) + ((BigInt(start) - BigInt(low) + BigInt(index)) % span))
}

/** One job's settings per run, each with its final values. Prompt, seed, models and LoRAs beside the workflow block are
 *  copies for the gallery; the job is built from the block alone. */
export function expandRun(s: Snapshot, id: string, values: Values, modes: SeedModes, count: number, random: () => number): JobSettings[] {
  const out: JobSettings[] = []
  for (let i = 0; i < count; i++) {
    const mine: Values = { ...values }
    for (const f of s.fields) {
      const base = values[f.id]
      if (f.seedMode !== undefined && typeof base === 'number') mine[f.id] = seedOf(f, modes[f.id] ?? f.seedMode, base, i, random)
    }
    out.push(settingsFor(s, id, mine))
  }
  return out
}

function settingsFor(s: Snapshot, id: string, values: Values): JobSettings {
  const of = (role: WorkflowField['role']): WorkflowField[] => s.fields.filter((f) => f.role === role)
  const at = (f: WorkflowField | undefined): WorkflowValue | undefined => (f ? values[f.id] : undefined)
  const settings: JobSettings = {
    recipeId: WORKFLOW_RECIPE_ID,
    recipeVersion: 1,
    variantId: WORKFLOW_RECIPE_ID,
    values: {},
    models: {},
    loras: [],
    workflow: { snapshot: id, name: s.name, values }
  }
  const prompt = at(of('prompt')[0])
  if (typeof prompt === 'string') settings.values.prompt = prompt
  const negative = at(of('negative')[0])
  if (typeof negative === 'string') settings.values.negative = negative
  const seed = at(of('seed')[0])
  if (typeof seed === 'number' && Number.isSafeInteger(seed) && seed >= 0) settings.values.seed = seed
  for (const f of of('model')) {
    const v = at(f)
    if (typeof v !== 'string') continue
    const input = f.targets[0]?.input ?? f.label
    // 'diffusion' is what the gallery's model filter looks at
    const slot = /unet|ckpt|diffusion/i.test(input) ? 'diffusion' : /vae/i.test(input) ? 'vae' : /clip|encoder/i.test(input) ? 'textEncoder' : input
    let name = slot
    for (let n = 2; Object.hasOwn(settings.models, name); n++) name = `${slot}${n}`
    settings.models[name] = v
  }
  for (const f of of('lora')) {
    const file = at(f)
    if (typeof file !== 'string' || !/\.[a-z]+$/i.test(file)) continue // 'None'
    const node = f.targets[0]?.node
    const strength = at(of('loraStrength').find((x) => x.targets.some((t) => t.node === node)))
    settings.loras.push({ file, strength: typeof strength === 'number' ? strength : 1, triggers: [] } satisfies LoraPick)
  }
  return settings
}

/** The shape of a run request from the window (its values are checked against the snapshot afterwards). */
export function requestParts(req: unknown): Pick<WorkflowRunRequest, 'snapshot'> & { values: unknown; seedModes: unknown; count: unknown; gpu: unknown } {
  if (!isRecord(req) || typeof req.snapshot !== 'string') throw new Error('That is not a run of a workflow form.')
  return { snapshot: req.snapshot, values: req.values, seedModes: req.seedModes ?? {}, count: req.count, gpu: req.gpu }
}
