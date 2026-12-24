// A LoRA test as cells: TestSpec -> one JobSettings per picture, plus the column and row labels. Pure (no I/O).
// Cells are row-major. Rows = y values x prompts x seeds (outer to inner); columns = x values.
import { MAX_SEED, TEST_MAX_CELLS, type JobSettings, type Recipe, type TestAxis, type TestSpec } from '@shared/types'
import { checkpointStep, stepLabel } from './groups'

export interface ExpandedTest {
  cols: string[]
  rows: string[]
  cells: { col: number; row: number; settings: JobSettings }[]
}

const MAX_AXIS_VALUES = 50

/** '0.75', 1 -> '1.0', 0.25 -> '0.25' (trailing zeros trimmed, one decimal at least). */
export function formatStrength(n: number): string {
  const r = parseFloat(n.toFixed(4))
  return Number.isInteger(r) ? r.toFixed(1) : String(r)
}

const plainNumber = (n: number): string => String(parseFloat(n.toFixed(4)))

function baseName(file: string): string {
  const name = file.split(/[\\/]/).pop() ?? file
  return name.replace(/\.safetensors$/i, '')
}

/** The shortened prompt shown in a row label: whitespace collapsed, at most 40 characters including the ellipsis. */
export function shortPrompt(p: string): string {
  const s = p.replace(/\s+/g, ' ').trim()
  return s.length > 40 ? `${s.slice(0, 39)}…` : s
}

/** The labels of a LoRA file axis, one per file. Two runs both have a 'step 1000': files whose labels would be the same
 *  also get the run's name, then its folder, then the whole path. Other labels stay as they are. */
function fileLabels(files: string[], loraLabel?: (file: string) => string): string[] {
  const choices = new Map<string, string[]>()
  for (const f of files) {
    if (f === '') {
      choices.set(f, ['no LoRA'])
      continue
    }
    const label = stepLabel(f) ?? loraLabel?.(f) ?? baseName(f)
    const path = f.replace(/\.safetensors$/i, '')
    const run = checkpointStep(f)?.stem ?? path
    const longer = [baseName(run), run, path].filter((n) => n !== label).map((n) => `${label} (${n})`)
    choices.set(f, [...new Set([label, ...longer])])
  }
  const level = new Map([...choices.keys()].map((f) => [f, 0]))
  const labelOf = (f: string): string => choices.get(f)![level.get(f)!]
  for (;;) {
    const same = new Map<string, string[]>()
    for (const f of choices.keys()) same.set(labelOf(f), [...(same.get(labelOf(f)) ?? []), f])
    let changed = false
    for (const clash of same.values()) {
      if (clash.length < 2) continue
      // a label that was never lengthened stays when a lengthened one runs into it
      const longer = clash.filter((f) => level.get(f)! > 0)
      for (const f of longer.length > 0 ? longer : clash) {
        if (level.get(f)! + 1 < choices.get(f)!.length) {
          level.set(f, level.get(f)! + 1)
          changed = true
        }
      }
    }
    if (!changed) break
  }
  // nothing longer is left to try (a catalog label that reads like another file's path): number them
  const used = new Set<string>()
  const out = new Map<string, string>()
  for (const f of choices.keys()) {
    let text = labelOf(f)
    for (let n = 2; used.has(text); n++) text = `${labelOf(f)} #${n}`
    used.add(text)
    out.set(f, text)
  }
  return files.map((f) => out.get(f)!)
}

interface Ctx {
  settings: JobSettings
  /** Indexes of base.loras to leave out (applied at the end, so the other axis' indexes stay valid). */
  removed: Set<number>
}

interface AxisValue {
  label: string
  apply(c: Ctx): void
}

function loraAt(c: Ctx, index: number): JobSettings['loras'][number] {
  const l = c.settings.loras[index]
  if (!l) throw new Error(`The test has no LoRA number ${index + 1}.`)
  return l
}

function axisValues(
  axis: TestAxis,
  recipe: Recipe,
  loraLabel?: (file: string) => string,
  triggersFor?: (file: string) => string[] | undefined
): AxisValue[] {
  switch (axis.kind) {
    case 'loraStrength':
      return axis.values.map((v) => ({
        label: formatStrength(v),
        apply: (c) => {
          loraAt(c, axis.loraIndex).strength = v
        }
      }))
    case 'loraFile': {
      const labels = fileLabels(axis.files, loraLabel)
      return axis.files.map((f, i) => ({
        label: labels[i],
        apply: (c) => {
          const l = loraAt(c, axis.loraIndex)
          if (f === '') c.removed.add(axis.loraIndex)
          else {
            l.file = f
            // another file has its own trigger words; a file the catalog does not know keeps the base ones
            const t = triggersFor?.(f)
            if (t) l.triggers = [...t]
          }
        }
      }))
    }
    case 'variant':
      return axis.variantIds.map((id) => {
        const v = recipe.variants.find((x) => x.id === id)
        if (!v) throw new Error(`The recipe has no variant "${id}".`)
        return {
          label: v.label,
          apply: (c) => {
            c.settings.variantId = v.id
            c.settings.models = { ...v.models }
          }
        }
      })
    case 'steps':
      return axis.values.map((v) => ({
        label: `${plainNumber(v)} steps`,
        apply: (c) => {
          c.settings.values.steps = v
        }
      }))
    case 'guidance':
      return axis.values.map((v) => ({
        label: `cfg ${plainNumber(v)}`,
        apply: (c) => {
          c.settings.values.guidance = v
        }
      }))
    case 'seed':
      return axis.values.map((v) => ({
        label: `seed ${v}`,
        apply: (c) => {
          c.settings.values.seed = v
        }
      }))
    case 'sampler':
      return axis.values.map((v) => ({
        label: v,
        apply: (c) => {
          c.settings.values.sampler = v
        }
      }))
    case 'promptReplace':
      return axis.replacements.map((r) => ({
        label: r === '' ? '(empty)' : r,
        apply: (c) => {
          c.settings.values.prompt = String(c.settings.values.prompt ?? '').split(axis.find).join(r)
        }
      }))
  }
}

const NONE: AxisValue = { label: '', apply: () => undefined }

function usesSeedAxis(spec: TestSpec): boolean {
  return spec.x.kind === 'seed' || spec.y?.kind === 'seed'
}

/** The seeds that make rows (the base seed alone when x or y is the seed). */
function rowSeeds(spec: TestSpec): (number | undefined)[] {
  return usesSeedAxis(spec) ? [undefined] : spec.seeds
}

/** `triggersFor`: the trigger words the LoRA catalog has for a file (undefined when it does not know the file). */
export function expandTest(
  spec: TestSpec,
  recipe: Recipe,
  loraLabel?: (file: string) => string,
  triggersFor?: (file: string) => string[] | undefined
): ExpandedTest {
  const xs = axisValues(spec.x, recipe, loraLabel, triggersFor)
  const ys = spec.y ? axisValues(spec.y, recipe, loraLabel, triggersFor) : [NONE]
  const prompts: (string | undefined)[] = spec.prompts && spec.prompts.length > 0 ? spec.prompts : [undefined]
  const seeds = rowSeeds(spec)
  const showY = spec.y !== undefined && ys.length > 1
  const showPrompt = prompts.length > 1
  const showSeed = seeds.length > 1

  const rows: string[] = []
  const rowDefs: { y: AxisValue; prompt: string | undefined; seed: number | undefined }[] = []
  for (const y of ys) {
    for (const prompt of prompts) {
      for (const seed of seeds) {
        const parts: string[] = []
        if (showY) parts.push(y.label)
        if (showPrompt) parts.push(shortPrompt(prompt ?? ''))
        if (showSeed) parts.push(`seed ${seed}`)
        rows.push(parts.join(' · '))
        rowDefs.push({ y, prompt, seed })
      }
    }
  }
  if (rows.length === 1) rows[0] = ''

  const cells: ExpandedTest['cells'] = []
  rowDefs.forEach((def, row) => {
    xs.forEach((x, col) => {
      const c: Ctx = { settings: structuredClone(spec.base), removed: new Set() }
      if (def.prompt !== undefined) c.settings.values.prompt = def.prompt
      if (def.seed !== undefined) c.settings.values.seed = def.seed
      def.y.apply(c)
      x.apply(c)
      if (c.removed.size > 0) c.settings.loras = c.settings.loras.filter((_l, i) => !c.removed.has(i))
      cells.push({ col, row, settings: c.settings })
    })
  })
  return { cols: xs.map((x) => x.label), rows, cells }
}

// ---------------------------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------------------------

function isNum(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v)
}

function axisCount(axis: TestAxis): number {
  switch (axis.kind) {
    case 'loraFile':
      return axis.files.length
    case 'variant':
      return axis.variantIds.length
    case 'promptReplace':
      return axis.replacements.length
    default:
      return (axis.values as unknown[]).length
  }
}

/** A plain-English problem with one axis, or undefined. `label` is 'The columns' / 'The rows'. */
function axisProblem(axis: TestAxis, label: string, spec: TestSpec, recipe: Recipe): string | undefined {
  if (!axis || typeof axis !== 'object') return `${label} axis is missing.`
  const listOf = (v: unknown): unknown[] | undefined => (Array.isArray(v) ? v : undefined)
  let list: unknown[] | undefined
  switch (axis.kind) {
    case 'loraFile':
      list = listOf(axis.files)
      break
    case 'variant':
      list = listOf(axis.variantIds)
      break
    case 'promptReplace':
      list = listOf(axis.replacements)
      break
    case 'loraStrength':
    case 'steps':
    case 'guidance':
    case 'seed':
    case 'sampler':
      list = listOf(axis.values)
      break
    default:
      return `${label} axis has an unknown kind.`
  }
  if (!list) return `${label} axis has no list of values.`
  if (list.length < 1 || list.length > MAX_AXIS_VALUES) return `${label} axis needs 1 to ${MAX_AXIS_VALUES} values.`

  const base = spec.base
  if (axis.kind === 'loraStrength' || axis.kind === 'loraFile') {
    if (!Number.isInteger(axis.loraIndex) || axis.loraIndex < 0 || axis.loraIndex >= (base.loras?.length ?? 0)) {
      return `${label} axis uses a LoRA that is not in the test (add the LoRA first).`
    }
  }
  switch (axis.kind) {
    case 'loraStrength':
      if (!axis.values.every((v) => isNum(v) && v >= -4 && v <= 4)) return `${label} axis: a LoRA strength must be a number from -4 to 4.`
      break
    case 'loraFile':
      if (!axis.files.every((f) => typeof f === 'string' && f.length <= 500 && !f.split(/[\\/]/).includes('..'))) {
        return `${label} axis: a LoRA file name is not valid.`
      }
      break
    case 'variant':
      for (const id of axis.variantIds) {
        if (typeof id !== 'string' || !recipe.variants.some((v) => v.id === id)) return `${label} axis: the recipe has no model variant "${String(id)}".`
      }
      break
    case 'steps':
      if (!axis.values.every((v) => isNum(v) && Number.isInteger(v) && v >= 1 && v <= 200)) return `${label} axis: steps must be whole numbers from 1 to 200.`
      break
    case 'guidance':
      if (!axis.values.every((v) => isNum(v) && v >= 0 && v <= 30)) return `${label} axis: guidance must be a number from 0 to 30.`
      break
    case 'seed':
      if (!axis.values.every((v) => isNum(v) && Number.isInteger(v) && v >= 0 && v <= MAX_SEED)) return `${label} axis: a seed must be a whole number from 0 to ${MAX_SEED}.`
      break
    case 'sampler':
      if (!axis.values.every((v) => typeof v === 'string' && v.trim() !== '')) return `${label} axis: a sampler name must not be empty.`
      break
    case 'promptReplace': {
      if (typeof axis.find !== 'string' || axis.find.trim() === '') return `${label} axis: the text to replace must not be empty.`
      if (!axis.replacements.every((r) => typeof r === 'string')) return `${label} axis: a replacement must be text.`
      // with a prompt set the base prompt is not used: the text must be in at least one of those prompts
      const prompts = spec.prompts && spec.prompts.length > 0 ? spec.prompts : [String(base.values?.prompt ?? '')]
      if (!prompts.some((p) => typeof p === 'string' && p.includes(axis.find))) {
        return `${label} axis: the text "${axis.find}" is not in the prompt.`
      }
      break
    }
  }
  return undefined
}

/** Plain-English reason a spec cannot be run, or undefined when it is fine. */
export function validateSpec(spec: TestSpec, recipe: Recipe): string | undefined {
  if (!spec || typeof spec !== 'object') return 'The test is missing.'
  if (typeof spec.name !== 'string' || spec.name.trim().length < 1 || spec.name.trim().length > 80) {
    return 'The test name must be 1 to 80 characters.'
  }
  const base = spec.base
  if (!base || typeof base !== 'object' || !base.values || typeof base.values !== 'object') return 'The test has no base settings.'
  if (base.recipeId !== recipe.id) return 'The base settings belong to a different recipe.'
  if (!recipe.variants.some((v) => v.id === base.variantId)) return `The recipe has no model variant "${String(base.variantId)}".`
  if (!Array.isArray(base.loras)) return 'The base settings have no LoRA list.'
  if (!Array.isArray(spec.seeds) || spec.seeds.length < 1 || spec.seeds.length > 16) return 'A test needs 1 to 16 seeds.'
  if (!spec.seeds.every((s) => isNum(s) && Number.isInteger(s) && s >= 0 && s <= MAX_SEED)) {
    return `A seed must be a whole number from 0 to ${MAX_SEED}.`
  }
  if (spec.prompts !== undefined) {
    if (!Array.isArray(spec.prompts) || spec.prompts.length < 1 || spec.prompts.length > 50) return 'A prompt set needs 1 to 50 prompts.'
    if (!spec.prompts.every((p) => typeof p === 'string' && p.trim() !== '')) return 'A prompt must not be empty.'
  }
  const xp = axisProblem(spec.x, 'The columns', spec, recipe)
  if (xp) return xp
  if (spec.y) {
    const yp = axisProblem(spec.y, 'The rows', spec, recipe)
    if (yp) return yp
    if (spec.x.kind === spec.y.kind) {
      const lora = spec.x.kind === 'loraStrength' || spec.x.kind === 'loraFile'
      const sameIndex = lora && (spec.x as { loraIndex: number }).loraIndex === (spec.y as { loraIndex: number }).loraIndex
      if (!lora || sameIndex) return 'The columns and the rows must vary different things.'
    }
  }
  const cells =
    axisCount(spec.x) *
    (spec.y ? axisCount(spec.y) : 1) *
    (spec.prompts && spec.prompts.length > 0 ? spec.prompts.length : 1) *
    (usesSeedAxis(spec) ? 1 : spec.seeds.length)
  if (cells < 1 || cells > TEST_MAX_CELLS) return `The test makes ${cells} pictures; the most is ${TEST_MAX_CELLS}.`
  return undefined
}
