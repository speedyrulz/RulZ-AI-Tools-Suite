// Model file names in subfolders. ComfyUI lists them with its own system's separator ('krea2\x.safetensors' on Windows)
// and only accepts that spelling in a job. RulZ Render uses '/' everywhere (recipes, LoRA filters, saved settings, trigger
// words), so lists are turned into that on the way in, and a job's names into the server's spelling on the way out.
import type { ApiGraph } from '@shared/types'
import { getInputSpecs } from '../recipes/objectInfo'

const MODEL_FILE = /\.(?:safetensors|sft|ckpt|pt|pth|bin|gguf|onnx|pkl)$/i

export const slashed = (name: string): string => name.replace(/\\/g, '/')

const inSubfolder = (v: unknown): v is string => typeof v === 'string' && MODEL_FILE.test(v) && /[\\/]/.test(v)

/** The model files in subfolders a graph names, by '/' name: only those can need another spelling. */
export function subfolderNames(graph: ApiGraph): string[] {
  return Object.values(graph).flatMap((n) => Object.values(n.inputs).filter(inSubfolder).map(slashed))
}

/**
 * The graph with every model name spelled as the server spells it: as in the input's own choices, else as in the model
 * lists read before (`listed`, by '/' name; a file added since the choices were read is only there). A name the server
 * does not know stays as it is, and so does the graph given.
 */
export function withServerNames(graph: ApiGraph, objectInfo: Record<string, unknown>, listed: ReadonlyMap<string, string>): ApiGraph {
  const out: ApiGraph = {}
  for (const [id, node] of Object.entries(graph)) {
    const inputs = { ...node.inputs }
    let specs: ReturnType<typeof getInputSpecs> | null = null
    for (const [input, value] of Object.entries(inputs)) {
      if (!inSubfolder(value)) continue
      if (specs === null) specs = getInputSpecs(objectInfo, node.class_type)
      const options = specs?.[input]?.options ?? []
      if (options.includes(value)) continue
      const same = options.find((o) => typeof o === 'string' && slashed(o) === slashed(value))
      inputs[input] = (same as string | undefined) ?? listed.get(slashed(value)) ?? value
    }
    out[id] = { ...node, inputs }
  }
  return out
}
