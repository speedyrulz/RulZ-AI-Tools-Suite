// Reads recipe files and checks that each is internally consistent (targets are literals, the LoRA chain points at
// real inputs, variant files match their slot filters, sizes fit the width and height limits).
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { PROMPT_STYLE_MAX, type ApiGraph, type ParamKey, type Recipe, type RecipeParam, type RecipeTask } from '@shared/types'
import { WORKFLOW_RECIPE_ID } from '@shared/workflows'
import { isLink, isRecord } from './objectInfo'

const PARAM_KEYS: ParamKey[] = [
  'prompt', 'negative', 'seed', 'steps', 'guidance', 'sampler', 'scheduler', 'width', 'height', 'shift',
  'image', 'mask', 'denoise', 'maskGrow', 'maskBlend', 'length', 'knots', 'clip'
]
const KINDS = ['text', 'int', 'float', 'choice', 'seed', 'image', 'mask', 'video']
const TASKS: RecipeTask[] = ['text-to-image', 'image-to-image', 'inpaint', 'upscale', 'edit', 'text-to-video', 'reference-to-video', 'extend-video']
/** A recipe of this family has no diffusion model, so no prompt or seed. */
const NO_DIFFUSION_FAMILY = 'upscale-model'
const FOLDERS = ['diffusion_models', 'text_encoders', 'vae', 'checkpoints', 'loras', 'upscale_models']
const PREVIEWS = ['auto', 'latent2rgb', 'taesd', 'none']

/** Whether a default or value suits a param's kind and limits; the reason when not. */
export function paramValueProblem(p: RecipeParam, v: unknown): string | undefined {
  switch (p.kind) {
    case 'text':
    case 'image': // an InputRef, or '' until the page fills it
    case 'mask':
    case 'video': // a ClipRef, or ''
      return typeof v === 'string' ? undefined : 'must be text'
    case 'choice':
      if (typeof v !== 'string') return 'must be text'
      return p.choices && !p.choices.includes(v) ? 'is not one of the choices' : undefined
    case 'seed':
    case 'int':
    case 'float': {
      if (typeof v !== 'number' || !Number.isFinite(v)) return 'must be a number'
      if (p.kind !== 'float' && !Number.isInteger(v)) return 'must be a whole number'
      if (p.kind === 'seed' && v < 0) return 'must not be negative'
      if (p.min !== undefined && v < p.min) return `is below the minimum ${p.min}`
      if (p.max !== undefined && v > p.max) return `is above the maximum ${p.max}`
      // a whole-number param with a step takes only its steps (the video length is 17 k + 5 frames)
      // (the size params have their own step check with its own message)
      if (p.kind === 'int' && p.key !== 'width' && p.key !== 'height' && p.step !== undefined && p.step > 1 && (v - (p.min ?? 0)) % p.step !== 0) {
        return `must be ${p.min ?? 0} plus a multiple of ${p.step}`
      }
      return undefined
    }
  }
}

function literalProblem(graph: ApiGraph, node: string, input: string): string | undefined {
  const n = graph[node]
  if (!n) return `node ${node} is not in the graph`
  if (!(input in n.inputs)) return `node ${node} has no input ${input}`
  if (isLink(n.inputs[input])) return `${node}.${input} is a link, not a literal`
  return undefined
}

export function validateRecipe(raw: unknown, fileId: string): string[] {
  const bad: string[] = []
  if (!isRecord(raw)) return ['not a JSON object']
  const r = raw as unknown as Recipe
  if (typeof r.id !== 'string' || !/^[a-z0-9][a-z0-9-]*$/.test(r.id)) bad.push('id must be lower-case letters, digits and dashes')
  else if (r.id !== fileId) bad.push(`id "${r.id}" must equal the file name "${fileId}"`)
  // jobs of workflow forms carry this id, and the queue treats them differently
  if (r.id === WORKFLOW_RECIPE_ID) bad.push(`id "${WORKFLOW_RECIPE_ID}" is kept for workflow forms`)
  if (!Number.isInteger(r.version) || r.version < 1) bad.push('version must be a whole number from 1')
  for (const k of ['family', 'label', 'source'] as const) if (typeof r[k] !== 'string' || !r[k]) bad.push(`${k} must be text`)
  if (!TASKS.includes(r.task)) bad.push('task must be one of ' + TASKS.join(', '))
  if (r.untested !== undefined && typeof r.untested !== 'boolean') bad.push('untested must be true or false')
  if (r.promptStyle !== undefined && (typeof r.promptStyle !== 'string' || !r.promptStyle.trim() || r.promptStyle.length > PROMPT_STYLE_MAX)) {
    bad.push(`promptStyle must be text of 1 to ${PROMPT_STYLE_MAX} characters`)
  }
  if (!PREVIEWS.includes(r.previewMethod)) bad.push('previewMethod must be one of ' + PREVIEWS.join(', '))
  if (!isRecord(r.graph) || Object.keys(r.graph).length === 0) return [...bad, 'graph is missing']

  const graph = r.graph
  for (const [id, n] of Object.entries(graph)) {
    if (!isRecord(n) || typeof n.class_type !== 'string' || !isRecord(n.inputs)) {
      bad.push(`graph node ${id} needs class_type and inputs`)
      continue
    }
    for (const [name, v] of Object.entries(n.inputs)) {
      if (isLink(v) && !graph[v[0]]) bad.push(`graph ${id}.${name} links to missing node ${v[0]}`)
    }
  }
  if (bad.length) return bad

  // params
  const params = Array.isArray(r.params) ? r.params : []
  if (!Array.isArray(r.params)) bad.push('params must be a list')
  const byKey = new Map<string, RecipeParam>()
  for (const p of params) {
    if (!PARAM_KEYS.includes(p.key)) { bad.push(`param key "${p.key}" is unknown`); continue }
    if (byKey.has(p.key)) bad.push(`param ${p.key} appears twice`)
    byKey.set(p.key, p)
    if (!KINDS.includes(p.kind)) bad.push(`param ${p.key}: kind "${p.kind}" is unknown`)
    if (typeof p.label !== 'string' || !p.label) bad.push(`param ${p.key}: label is missing`)
    if (!Array.isArray(p.targets) || p.targets.length === 0) bad.push(`param ${p.key}: no targets`)
    for (const t of p.targets ?? []) {
      const prob = literalProblem(graph, t.node, t.input)
      if (prob) bad.push(`param ${p.key}: ${prob}`)
    }
    if (p.min !== undefined && p.max !== undefined && p.min > p.max) bad.push(`param ${p.key}: min is above max`)
    const dp = paramValueProblem(p, p.default)
    if (dp) bad.push(`param ${p.key}: default ${dp}`)
  }
  if (r.family !== NO_DIFFUSION_FAMILY) {
    for (const need of ['prompt', 'seed'] as const) if (!byKey.has(need)) bad.push(`param ${need} is required`)
  }
  // task rules: which picture params a recipe has, and the node class each one writes into
  const nImage = params.filter((p) => p?.key === 'image').length
  const nMask = params.filter((p) => p?.key === 'mask').length
  const nClip = params.filter((p) => p?.key === 'clip').length
  if (r.task !== 'extend-video' && nClip) bad.push(`a ${r.task} recipe has no clip param`)
  if (r.task === 'extend-video') {
    if (nClip !== 1) bad.push('an extend-video recipe needs exactly one clip param')
    if (nImage || nMask) bad.push('an extend-video recipe has no image or mask param')
  } else if (r.task === 'text-to-image' || r.task === 'text-to-video') {
    if (nImage || nMask) bad.push(`a ${r.task} recipe has no image or mask param`)
  } else if (r.task === 'reference-to-video') {
    if (nImage !== 1) bad.push('a reference-to-video recipe needs exactly one image param')
    if (nMask) bad.push('a reference-to-video recipe has no mask param')
  } else if (TASKS.includes(r.task)) {
    if (nImage !== 1) bad.push(`a ${r.task} recipe needs exactly one image param`)
    if (r.task === 'inpaint' ? nMask !== 1 : nMask !== 0) {
      bad.push(r.task === 'inpaint' ? 'an inpaint recipe needs exactly one mask param' : `a ${r.task} recipe has no mask param`)
    }
  }
  for (const [key, cls] of [['image', 'LoadImage'], ['mask', 'LoadImageMask']] as const) {
    const p = byKey.get(key)
    if (!p) continue
    if (p.kind !== key) bad.push(`param ${key}: kind must be "${key}"`)
    for (const t of p.targets ?? []) {
      if (t.input !== 'image' || graph[t.node]?.class_type !== cls) bad.push(`param ${key}: target ${t.node}.${t.input} must be the image input of a ${cls} node`)
    }
  }
  const clipParam = byKey.get('clip')
  if (clipParam) {
    if (clipParam.kind !== 'video') bad.push('param clip: kind must be "video"')
    for (const t of clipParam.targets ?? []) {
      if (t.input !== 'file' || graph[t.node]?.class_type !== 'LoadVideo') bad.push(`param clip: target ${t.node}.${t.input} must be the file input of a LoadVideo node`)
    }
  }
  for (const p of params) if (p?.kind === 'video' && p.key !== 'clip') bad.push(`param ${p.key}: kind "video" is only for the clip param`)

  // model slots
  const slots = Array.isArray(r.modelSlots) ? r.modelSlots : []
  if (slots.length === 0) bad.push('modelSlots is empty')
  const slotNames = new Set<string>()
  const filters = new Map<string, RegExp>()
  for (const s of slots) {
    if (slotNames.has(s.slot)) bad.push(`model slot ${s.slot} appears twice`)
    slotNames.add(s.slot)
    if (!FOLDERS.includes(s.folder)) bad.push(`slot ${s.slot}: folder "${s.folder}" is unknown`)
    const prob = literalProblem(graph, s.target?.node, s.target?.input)
    if (prob) bad.push(`slot ${s.slot}: ${prob}`)
    if (s.filter !== undefined) {
      try {
        filters.set(s.slot, new RegExp(s.filter, 'i'))
      } catch {
        bad.push(`slot ${s.slot}: filter is not a valid regex`)
      }
    }
  }

  // variants
  const variants = Array.isArray(r.variants) ? r.variants : []
  if (variants.length === 0) bad.push('variants is empty')
  const variantIds = new Set<string>()
  for (const v of variants) {
    if (variantIds.has(v.id)) bad.push(`variant ${v.id} appears twice`)
    variantIds.add(v.id)
    for (const s of slots) {
      const file = v.models?.[s.slot]
      if (typeof file !== 'string' || !file) { bad.push(`variant ${v.id}: no file for slot ${s.slot}`); continue }
      if (filters.get(s.slot)?.test(file) === false) bad.push(`variant ${v.id}: ${file} does not match the ${s.slot} filter`)
    }
    if (v === variants[0]) {
      // the graph itself carries the first variant's files, so it is a valid job as it stands
      for (const s of slots) {
        const cur = graph[s.target?.node]?.inputs[s.target?.input]
        if (cur !== v.models?.[s.slot]) bad.push(`slot ${s.slot}: the graph holds "${String(cur)}", not the first variant's file`)
      }
    }
    for (const k of Object.keys(v.models ?? {})) if (!slotNames.has(k)) bad.push(`variant ${v.id}: unknown slot ${k}`)
    for (const [k, val] of Object.entries(v.defaults ?? {})) {
      const p = byKey.get(k)
      if (!p) { bad.push(`variant ${v.id}: default for unknown param ${k}`); continue }
      const prob = paramValueProblem(p, val)
      if (prob) bad.push(`variant ${v.id}: default ${k} ${prob}`)
    }
    for (const k of v.hide ?? []) if (!byKey.has(k)) bad.push(`variant ${v.id}: hides unknown param ${k}`)
    if (!(v.ramGiB > 0) || !(v.vramMiB > 0)) bad.push(`variant ${v.id}: ramGiB and vramMiB must be above 0`)
    if (v.requiresRtx50 !== undefined && typeof v.requiresRtx50 !== 'boolean') bad.push(`variant ${v.id}: requiresRtx50 must be true or false`)
  }

  // LoRA chain: `from` is a real output, every `to` input currently takes it
  const chain = r.loraChain
  if (!isRecord(chain) || !Array.isArray(chain.to)) bad.push('loraChain must have a "to" list')
  else if (chain.to.length === 0) {
    // a recipe that takes no LoRAs (no diffusion model): "from" is not used, so it is not checked
  } else if (!isLink(chain.from) || !graph[chain.from[0]]) bad.push('loraChain.from must link to a node')
  else {
    for (const t of chain.to ?? []) {
      const v = graph[t.node]?.inputs[t.input]
      if (!isLink(v) || v[0] !== chain.from[0] || v[1] !== chain.from[1]) {
        bad.push(`loraChain.to ${t.node}.${t.input} does not take ${chain.from[0]}:${chain.from[1]}`)
      }
    }
  }

  // output
  const videoTask = r.task === 'text-to-video' || r.task === 'reference-to-video' || r.task === 'extend-video'
  if (r.output?.input !== 'filename_prefix' || (r.output?.kind !== 'image' && r.output?.kind !== 'video')) bad.push('output must be { input: filename_prefix, kind: image }')
  else if ((r.output.kind === 'video') !== videoTask) bad.push(videoTask ? 'a video recipe needs output kind video' : 'output kind video is only for the video tasks')
  else {
    const prob = literalProblem(graph, r.output.node, 'filename_prefix')
    if (prob) bad.push(`output: ${prob}`)
  }

  // sizes
  if (!Array.isArray(r.sizes) || r.sizes.length === 0) bad.push('sizes is empty')
  else {
    const w = byKey.get('width')
    const h = byKey.get('height')
    for (const [sw, sh] of r.sizes) {
      if (!Number.isInteger(sw) || !Number.isInteger(sh)) { bad.push(`size ${sw}x${sh} must be whole numbers`); continue }
      for (const [p, val, name] of [[w, sw, 'width'], [h, sh, 'height']] as const) {
        if (!p) continue
        const prob = paramValueProblem(p, val)
        if (prob) bad.push(`size ${sw}x${sh}: ${name} ${prob}`)
        else if (p.step && (val - (p.min ?? 0)) % p.step !== 0) bad.push(`size ${sw}x${sh}: ${name} is not a multiple of ${p.step}`)
      }
    }
    if (w && w.default !== r.sizes[0][0]) bad.push('width default must equal the first size')
    if (h && h.default !== r.sizes[0][1]) bad.push('height default must equal the first size')
  }
  return bad
}

/** Reads and validates one recipe file's text. Throws an Error naming the file and every problem. */
export function parseRecipe(text: string, fileName: string): Recipe {
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch (e) {
    throw new Error(`Recipe ${fileName}: not valid JSON (${(e as Error).message})`)
  }
  const problems = validateRecipe(raw, fileName.replace(/\.json$/i, ''))
  if (problems.length) throw new Error(`Recipe ${fileName} is not valid: ${problems.join('; ')}`)
  const recipe = { ...(raw as Record<string, unknown>) }
  delete recipe.$comment // notes for people reading the file
  return recipe as unknown as Recipe
}

/** Every *.json file in `dir`, sorted by file name. */
export function loadRecipes(dir: string): Recipe[] {
  const files = readdirSync(dir).filter((f) => f.toLowerCase().endsWith('.json')).sort()
  return files.map((f) => parseRecipe(readFileSync(join(dir, f), 'utf8'), f))
}
