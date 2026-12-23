// Fills a copy of a recipe graph with the user's settings. Values go into literal inputs by node id and input name;
// nothing else in the graph is touched (gate G1: that is what makes the job identical to ComfyUI's own).
import type { ApiGraph, ApiLink, ClipRef, InputRef, JobSettings, LoraInfo, LoraPick, ParamKey, Recipe, RecipeParam } from '@shared/types'
import { CLIP_REF_RE, INPUT_REF_RE, MAX_SEED, clipUploadName, inputUploadName } from '@shared/types'
import type { BuiltJob } from '../contracts'
import { paramValueProblem } from './load'
import { isLink } from './objectInfo'

/** RulZnodes loader for the Trainer's combined files (OFT + LoRA / LoKr). Its LoKr strength is optional on the
 *  server, so all three are written; the file's missing parts ignore their strength. It must sit straight after the
 *  model loader, because the OFT part rotates whatever patches came before it. */
const COMBINED_LOADER = 'RulZOFTLoRALoader'

function writeLiteral(graph: ApiGraph, node: string, input: string, value: string | number): void {
  const n = graph[node]
  if (!n) throw new Error(`Recipe target ${node}.${input}: node is missing from the graph`)
  if (!(input in n.inputs)) throw new Error(`Recipe target ${node}.${input}: the node has no such input`)
  if (isLink(n.inputs[input])) throw new Error(`Recipe target ${node}.${input} is a link, not a value`)
  n.inputs[input] = value
}

/** Model folders that are not part of the loaded base set: LoRAs patch it, upscale models are small and separate. */
const NOT_BASE = new Set(['loras', 'upscale_models'])

const isInputParam = (p: RecipeParam): boolean => p.kind === 'image' || p.kind === 'mask' || p.kind === 'video'

/** No value for an image, mask or clip param: undefined or ''. The build then leaves the recipe's literal alone (the
 *  server check builds every recipe with no values at all); the scheduler refuses such a job before it is queued. */
const noInput = (v: unknown): boolean => v === undefined || v === ''

const missingInputMessage = (p: RecipeParam): string =>
  p.kind === 'mask'
    ? 'Paint a mask first'
    : p.kind === 'video'
      ? 'Pick a clip to extend first'
      : /reference/i.test(p.label) ? 'Pick a reference picture first' : 'Pick a picture to edit first'

/** The InputRef of an image or mask param (a ClipRef for a clip param), or a plain message when it is not a ref of
 *  the right kind: a picture ref is never taken for a clip and the other way round. */
function checkInputRef(p: RecipeParam, v: unknown): InputRef | ClipRef {
  if (typeof v === 'string' && (p.kind === 'video' ? CLIP_REF_RE : INPUT_REF_RE).test(v)) return v
  throw new Error(missingInputMessage(p))
}

/** The input refs a job reads (image and mask params the variant does not hide), de-duplicated, in param order.
 *  Throws for a value that is there but not an InputRef; with `required`, also for a missing or '' value ("Pick a
 *  picture to edit first" / "Paint a mask first"). Empty for text-to-image recipes. */
export function jobInputRefs(recipe: Recipe, settings: JobSettings, o: { required?: boolean } = {}): (InputRef | ClipRef)[] {
  const variant = recipe.variants.find((v) => v.id === settings.variantId)
  const hidden = new Set<ParamKey>(variant?.hide ?? [])
  const given = settings.values ?? {}
  const refs: (InputRef | ClipRef)[] = []
  for (const p of recipe.params) {
    if (!isInputParam(p) || hidden.has(p.key)) continue
    const raw = given[p.key] ?? variant?.defaults[p.key] ?? p.default
    if (noInput(raw)) {
      if (o.required) throw new Error(missingInputMessage(p))
      continue
    }
    const ref = checkInputRef(p, raw)
    if (!refs.includes(ref)) refs.push(ref)
  }
  return refs
}

function checkValue(p: RecipeParam, v: unknown): string | number {
  if (isInputParam(p)) return p.kind === 'video' ? clipUploadName(checkInputRef(p, v)) : inputUploadName(checkInputRef(p, v))
  if (p.kind === 'seed') {
    if (typeof v !== 'number' || !Number.isInteger(v) || v < 0 || v > MAX_SEED) {
      throw new Error(`Seed must be a whole number from 0 to ${MAX_SEED}, got ${JSON.stringify(v)}`)
    }
    return v
  }
  const problem = paramValueProblem(p, v)
  if (problem) throw new Error(`${p.label} ${problem} (got ${JSON.stringify(v)})`)
  return v as string | number
}

function escapeRegex(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/** Trigger words of every LoRA in pick order, de-duplicated (case-insensitive), without those the prompt already has. */
export function sentPromptFor(prompt: string, triggerLists: string[][]): string {
  const words: string[] = []
  const seen = new Set<string>()
  for (const list of triggerLists) {
    for (const raw of list) {
      const w = raw.trim()
      if (!w || seen.has(w.toLowerCase())) continue
      seen.add(w.toLowerCase())
      const inPrompt = new RegExp(`(^|[^\\p{L}\\p{N}])${escapeRegex(w)}($|[^\\p{L}\\p{N}])`, 'iu').test(prompt)
      if (!inPrompt) words.push(w)
    }
  }
  if (words.length === 0) return prompt
  return prompt.trim() === '' ? words.join(', ') : `${words.join(', ')}, ${prompt}`
}

function insertLoras(graph: ApiGraph, recipe: Recipe, loras: LoraPick[], loraInfo: (f: string) => LoraInfo | undefined): void {
  if (loras.length === 0) return // nothing to insert; a recipe with no chain (plain upscale) may have no `from` at all
  const picks = loras.map((pick) => {
    if (typeof pick.strength !== 'number' || !Number.isFinite(pick.strength)) {
      throw new Error(`LoRA ${pick.file}: strength must be a number`)
    }
    return { pick, combined: loraInfo(pick.file)?.adapter === 'rulz-combined' }
  })
  // Combined files first (stable), so their OFT part rotates the plain base model and not other LoRAs' patches.
  const ordered = [...picks.filter((p) => p.combined), ...picks.filter((p) => !p.combined)]
  let last: ApiLink = [recipe.loraChain.from[0], recipe.loraChain.from[1]]
  ordered.forEach(({ pick, combined }, i) => {
    const id = `studio_lora_${i + 1}`
    if (graph[id]) throw new Error(`Recipe graph already has a node called ${id}`)
    graph[id] = combined
      ? {
          class_type: COMBINED_LOADER,
          inputs: {
            model: last, lora_name: pick.file,
            strength_oft: pick.strength, strength_lora: pick.strength, strength_lokr: pick.strength
          }
        }
      : { class_type: 'LoraLoaderModelOnly', inputs: { model: last, lora_name: pick.file, strength_model: pick.strength } }
    last = [id, 0]
  })
  if (ordered.length === 0) return
  for (const t of recipe.loraChain.to) {
    const cur = graph[t.node]?.inputs[t.input]
    if (!isLink(cur)) throw new Error(`Recipe loraChain target ${t.node}.${t.input} is not a link`)
    graph[t.node].inputs[t.input] = [last[0], last[1]]
  }
}

export function buildJob(
  recipe: Recipe | undefined,
  settings: JobSettings,
  jobId: string,
  loraInfo: (file: string) => LoraInfo | undefined
): BuiltJob {
  if (!recipe) throw new Error(`Unknown recipe "${settings.recipeId}"`)
  const variant = recipe.variants.find((v) => v.id === settings.variantId)
  if (!variant) throw new Error(`Recipe ${recipe.id} has no variant "${settings.variantId}"`)

  const graph = structuredClone(recipe.graph)
  const given = settings.values ?? {}
  for (const key of Object.keys(given)) {
    if (!recipe.params.some((p) => p.key === key)) throw new Error(`Recipe ${recipe.id} has no setting "${key}"`)
  }
  const hidden = new Set<ParamKey>(variant.hide ?? [])
  let prompt = ''
  const inputs: (InputRef | ClipRef)[] = []
  for (const p of recipe.params) {
    if (hidden.has(p.key)) continue
    // recipe default < variant default < the user's value
    const raw = given[p.key] ?? variant.defaults[p.key] ?? p.default
    if (isInputParam(p) && noInput(raw)) continue // no picture yet (a server check): the recipe's literal stays
    const value = checkValue(p, raw)
    if (isInputParam(p) && !inputs.includes(raw as InputRef)) inputs.push(raw as InputRef | ClipRef)
    if (p.key === 'prompt') {
      prompt = value as string
      continue // written below, with the trigger words
    }
    for (const t of p.targets) writeLiteral(graph, t.node, t.input, value)
  }

  const picks = settings.loras ?? []
  if (recipe.loraChain.to.length === 0 && picks.length > 0) throw new Error('This recipe takes no LoRAs')
  const promptParam = recipe.params.find((p) => p.key === 'prompt')
  // a recipe without a prompt (plain upscale) sends no text at all
  const sentPrompt = promptParam ? sentPromptFor(prompt, picks.map((l) => l.triggers ?? [])) : ''
  for (const t of promptParam?.targets ?? []) writeLiteral(graph, t.node, t.input, sentPrompt)

  const models: { folder: string; file: string }[] = []
  for (const slot of recipe.modelSlots) {
    const file = settings.models?.[slot.slot] ?? variant.models[slot.slot]
    if (typeof file !== 'string' || !file) throw new Error(`No model file chosen for ${slot.label}`)
    writeLiteral(graph, slot.target.node, slot.target.input, file)
    models.push({ folder: slot.folder, file })
  }
  for (const key of Object.keys(settings.models ?? {})) {
    if (!recipe.modelSlots.some((s) => s.slot === key)) throw new Error(`Recipe ${recipe.id} has no model slot "${key}"`)
  }

  insertLoras(graph, recipe, picks, loraInfo)
  for (const l of picks) if (!models.some((m) => m.folder === 'loras' && m.file === l.file)) models.push({ folder: 'loras', file: l.file })

  writeLiteral(graph, recipe.output.node, recipe.output.input, `RulZ Studio/${jobId}`)

  return { graph, sentPrompt, models, modelKey: modelKeyOf(models), inputs }
}

/** Affinity is about the big loads: the base model files only, as 'folder/file', sorted, joined with '|'. No recipe or
 *  variant id, so an edit recipe on the same files counts as the same loaded models. LoRAs (they patch the loaded
 *  model but do not reload it) and upscale models (small) are left out; a recipe with no base model at all (family
 *  'upscale-model') uses its upscale model files. */
export function modelKeyOf(models: { folder: string; file: string }[]): string {
  const name = (m: { folder: string; file: string }): string => `${m.folder}/${m.file}`
  let keyed = models.filter((m) => !NOT_BASE.has(m.folder)).map(name)
  if (keyed.length === 0) keyed = models.filter((m) => m.folder === 'upscale_models').map(name)
  return [...new Set(keyed)].sort().join('|')
}
