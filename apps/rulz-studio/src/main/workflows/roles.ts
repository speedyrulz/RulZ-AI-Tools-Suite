// What each field is for, so the page can show the main ones first. Only a matter of display: nothing here changes what
// is sent.
import type { ApiGraph } from '@shared/types'
import type { WorkflowField, WorkflowFieldRole } from '@shared/workflows'
import { isLink } from '../recipes/objectInfo'
import type { NodeDefinitions } from './convert'

export const MODEL_FILE = /\.(?:safetensors|sft|ckpt|pt|pth|bin|gguf|onnx|pkl)$/i
const MODEL_INPUT = /(?:^|_)(?:unet|ckpt|checkpoint|clip|vae|diffusion|model|text_encoder|control_?net|encoder)[a-z_]*_?name\d*$|^(?:unet|ckpt|clip|vae|model|diffusion_model)_?\d*$/i
const LORA_INPUT = /lora(?:_?name)?(?:_?\d+)?$/i
const SIZE_INPUT = /^(?:width|height)$/i

/** The text inputs that reach `starts` (inputs holding prompts) through links that carry text or conditioning, nearest
 *  first. At a node with a positive and a negative side the walk stays on the side it came in by. */
function textsBehind(graph: ApiGraph, defs: NodeDefinitions, starts: [string, number][], side: 'positive' | 'negative'): Map<string, number> {
  const found = new Map<string, number>()
  const seen = new Set<string>()
  const queue: { link: [string, number]; depth: number }[] = starts.map((link) => ({ link, depth: 0 }))
  for (let at = queue.shift(); at !== undefined; at = queue.shift()) {
    const [id, slot] = at.link
    const node = graph[id]
    const key = `${id}:${slot}`
    if (!node || seen.has(key)) continue
    seen.add(key)
    // the text behind a zeroed conditioning says nothing about the negative prompt
    if (side === 'negative' && node.class_type === 'ConditioningZeroOut') continue
    const out = defs.get(node.class_type)?.outputTypes ?? []
    const names = Object.keys(node.inputs)
    const sided = out.filter((t) => t === 'CONDITIONING').length >= 2 && names.some((n) => /negative/i.test(n))
    const wantNegative = sided && slot === 1
    for (const name of names) {
      if (sided && /^(?:positive|negative)|prompt$/i.test(name) && /negative/i.test(name) !== wantNegative) continue
      const v = node.inputs[name]
      if (isLink(v)) {
        const type = defs.get(graph[v[0]]?.class_type ?? '')?.outputTypes[v[1]] ?? ''
        if (type === 'CONDITIONING' || type === 'STRING' || type === '*' || type === 'COMFY_MATCHTYPE_V3') queue.push({ link: v, depth: at.depth + 1 })
      } else if (typeof v === 'string') {
        const ref = JSON.stringify([id, name])
        if (!found.has(ref)) found.set(ref, at.depth)
      }
    }
  }
  return found
}

/** The best multiline text of `fields` among the inputs in `near`: not a system prompt, then the nearest, then the longest. */
function best(fields: WorkflowField[], near: Map<string, number>, taken: Set<string>): WorkflowField | undefined {
  const depth = (f: WorkflowField): number => Math.min(...f.targets.map((t) => near.get(JSON.stringify([t.node, t.input])) ?? Infinity))
  const system = (f: WorkflowField): number => (f.targets.some((t) => /system/i.test(t.input)) ? 1 : 0)
  return fields
    .filter((f) => f.kind === 'multiline' && !taken.has(f.id) && depth(f) < Infinity)
    .sort((a, b) => system(a) - system(b) || depth(a) - depth(b) || String(b.value).length - String(a.value).length)[0]
}

function plainRole(f: WorkflowField, loraNodes: Set<string>): WorkflowFieldRole {
  if (f.seedMode !== undefined) return 'seed'
  if (f.kind === 'image') return 'picture'
  if (f.targets.length === 0) return 'other'
  const every = (test: (input: string, node: string) => boolean): boolean => f.targets.every((t) => test(t.input.split('.').pop() ?? t.input, t.node))
  if (f.kind === 'int' && every((i) => SIZE_INPUT.test(i))) return 'size'
  if (f.kind === 'choice') {
    if (every((i) => LORA_INPUT.test(i))) return 'lora'
    // 'name' alone (Model Patch Loader) or 'model' (an online model) counts only when the value is a model file
    if (every((i) => MODEL_INPUT.test(i)) && (typeof f.value !== 'string' || MODEL_FILE.test(f.value) || every((i) => /_name\d*$/i.test(i)))) return 'model'
    if (typeof f.value === 'string' && MODEL_FILE.test(f.value)) return 'model'
  }
  if (f.kind === 'float' && every((i, node) => /^(?:strength|lora_strength|strength_(?:model|clip)|lora_wt)(?:_?\d+)?$/i.test(i) && loraNodes.has(node))) return 'loraStrength'
  return 'other'
}

/** Sets the roles of `fields` (in place). */
export function assignRoles(fields: WorkflowField[], graph: ApiGraph, defs: NodeDefinitions): void {
  const loraNodes = new Set(
    Object.entries(graph)
      .filter(([, n]) => Object.keys(n.inputs).some((i) => LORA_INPUT.test(i)))
      .map(([id]) => id)
  )
  for (const f of fields) f.role = plainRole(f, loraNodes)

  const positive: [string, number][] = []
  const negative: [string, number][] = []
  for (const node of Object.values(graph)) {
    // a sampler or a guider is told from a node in between by what comes out: no conditioning
    if (defs.get(node.class_type)?.outputTypes.includes('CONDITIONING')) continue
    for (const [name, v] of Object.entries(node.inputs)) {
      if (!isLink(v)) continue
      if (name === 'positive' || name === 'conditioning') positive.push(v)
      else if (name === 'negative') negative.push(v)
    }
  }
  const taken = new Set<string>()
  const near = textsBehind(graph, defs, positive, 'positive')
  const prompt =
    best(fields, near, taken) ??
    // it cannot be told: the longest text is the likeliest prompt
    fields
      .filter((f) => f.kind === 'multiline' && !f.targets.some((t) => /system|negative/i.test(t.input)))
      .sort((a, b) => String(b.value).length - String(a.value).length)[0] ??
    fields.filter((f) => f.kind === 'multiline').sort((a, b) => String(b.value).length - String(a.value).length)[0]
  if (prompt) {
    prompt.role = 'prompt'
    taken.add(prompt.id)
  }
  const behind = textsBehind(graph, defs, negative, 'negative')
  for (const ref of near.keys()) behind.delete(ref)
  const not = best(fields, behind, taken)
  if (not) not.role = 'negative'
}
