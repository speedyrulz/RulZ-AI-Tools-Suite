// Fills a copy of a recipe graph with the user's settings. Values go into literal inputs by node id and input name;
// nothing else in the graph is touched (gate G1: that is what makes the job identical to ComfyUI's own).
import type { ApiGraph, ApiLink, JobSettings, LoraInfo, LoraPick, ParamKey, Recipe, RecipeParam } from '@shared/types'
import { MAX_SEED } from '@shared/types'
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

function checkValue(p: RecipeParam, v: unknown): string | number {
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
  for (const p of recipe.params) {
    if (hidden.has(p.key)) continue
    // recipe default < variant default < the user's value
    const value = checkValue(p, given[p.key] ?? variant.defaults[p.key] ?? p.default)
    if (p.key === 'prompt') {
      prompt = value as string
      continue // written below, with the trigger words
    }
    for (const t of p.targets) writeLiteral(graph, t.node, t.input, value)
  }

  const picks = settings.loras ?? []
  const sentPrompt = sentPromptFor(prompt, picks.map((l) => l.triggers ?? []))
  for (const t of recipe.params.find((p) => p.key === 'prompt')?.targets ?? []) writeLiteral(graph, t.node, t.input, sentPrompt)

  const models: { folder: string; file: string }[] = []
  const baseFiles: string[] = []
  for (const slot of recipe.modelSlots) {
    const file = settings.models?.[slot.slot] ?? variant.models[slot.slot]
    if (typeof file !== 'string' || !file) throw new Error(`No model file chosen for ${slot.label}`)
    writeLiteral(graph, slot.target.node, slot.target.input, file)
    models.push({ folder: slot.folder, file })
    baseFiles.push(`${slot.folder}/${file}`)
  }
  for (const key of Object.keys(settings.models ?? {})) {
    if (!recipe.modelSlots.some((s) => s.slot === key)) throw new Error(`Recipe ${recipe.id} has no model slot "${key}"`)
  }

  insertLoras(graph, recipe, picks, loraInfo)
  for (const l of picks) if (!models.some((m) => m.folder === 'loras' && m.file === l.file)) models.push({ folder: 'loras', file: l.file })

  writeLiteral(graph, recipe.output.node, recipe.output.input, `RulZ Studio/${jobId}`)

  // Affinity is about the big loads, so LoRAs are left out: they patch the loaded model but do not reload it.
  const modelKey = [recipe.id, variant.id, ...baseFiles.sort()].join('|')
  return { graph, sentPrompt, models, modelKey }
}
