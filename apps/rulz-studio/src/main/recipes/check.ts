// Checks a built graph against one server's object info and model lists. Literal values only: links are not
// followed or type-checked (ComfyUI does that); a link input only has to name an input the node has.
import type { ApiGraph, RecipeCheck } from '@shared/types'
import { slashed } from '../comfy/modelNames'
import { getInputSpecs, hasDynamicInputs, isDynamicType, isLink, type InputSpec } from './objectInfo'

/** Loader input name -> the models folder its combo lists. */
const MODEL_FOLDERS: Record<string, string> = {
  unet_name: 'diffusion_models',
  clip_name: 'text_encoders',
  clip_name1: 'text_encoders',
  clip_name2: 'text_encoders',
  vae_name: 'vae',
  lora_name: 'loras',
  ckpt_name: 'checkpoints'
}

/** Loaders whose file input name is too general to map by name alone: "class.input" -> models folder. */
const CLASS_MODEL_FOLDERS: Record<string, string> = {
  'UpscaleModelLoader.model_name': 'upscale_models'
}

/** Picture and clip inputs of the edit and extend recipes. The file is uploaded to the server's input folder just
 *  before the job is sent (as 'rulz-studio/<sha>.png' or '.mp4'), so a server's file list cannot be checked against
 *  it; an empty value (the recipe as it stands, before the page fills it) is skipped too. Anything else still has to
 *  be in the list. */
function isUploadedInput(classType: string, input: string, value: unknown): boolean {
  const picture = input === 'image' && (classType === 'LoadImage' || classType === 'LoadImageMask')
  if (!picture && !(input === 'file' && classType === 'LoadVideo')) return false
  return value === '' || (typeof value === 'string' && value.startsWith('rulz-studio/'))
}

type BadValue = RecipeCheck['badValues'][number]

function checkLiteral(spec: InputSpec, value: unknown): string | undefined {
  const { min, max } = spec.config as { min?: unknown; max?: unknown }
  const range = (v: number): string | undefined => {
    if (typeof min === 'number' && v < min) return `below the minimum ${min}`
    if (typeof max === 'number' && v > max) return `above the maximum ${max}`
    return undefined
  }
  switch (spec.type) {
    case 'INT':
      if (typeof value !== 'number' || !Number.isInteger(value)) return 'expected a whole number'
      return range(value)
    case 'FLOAT':
      if (typeof value !== 'number' || !Number.isFinite(value)) return 'expected a number'
      return range(value)
    case 'STRING':
      return typeof value === 'string' ? undefined : 'expected text'
    case 'BOOLEAN':
      return typeof value === 'boolean' ? undefined : 'expected true or false'
    case 'COMBO':
      return spec.options?.includes(value) ? undefined : 'not one of the choices the server offers'
    default:
      return undefined // a link type or one this checker does not know: left to ComfyUI
  }
}

export function checkGraph(
  graph: ApiGraph,
  objectInfo: Record<string, unknown>,
  modelLists: Record<string, string[]>,
  serverId: string
): RecipeCheck {
  const missingNodes: string[] = []
  const missingModels: RecipeCheck['missingModels'] = []
  const badValues: BadValue[] = []
  const seenModels = new Set<string>()

  for (const [nodeId, node] of Object.entries(graph)) {
    const specs = getInputSpecs(objectInfo, node.class_type)
    if (!specs) {
      if (!missingNodes.includes(node.class_type)) missingNodes.push(node.class_type)
      continue
    }
    const dynamic = hasDynamicInputs(specs)
    for (const [input, value] of Object.entries(node.inputs)) {
      const spec = specs[input]
      if (!spec) {
        if (!dynamic) badValues.push({ node: nodeId, input, value, reason: 'the server has no such input on this node' })
        continue
      }
      if (isLink(value)) continue
      if (isUploadedInput(node.class_type, input, value)) continue
      const folder = CLASS_MODEL_FOLDERS[`${node.class_type}.${input}`] ?? MODEL_FOLDERS[input]
      if (folder && spec.type === 'COMBO') {
        if (typeof value !== 'string') {
          badValues.push({ node: nodeId, input, value, reason: 'expected a file name' })
          continue
        }
        const list = modelLists[folder]
        const known = (list ?? spec.options ?? []).some((o) => typeof o === 'string' && slashed(o) === slashed(value))
        const key = `${folder}\n${value}`
        if (!known && !seenModels.has(key)) {
          seenModels.add(key)
          missingModels.push({ folder, file: value })
        }
        continue
      }
      const reason = checkLiteral(spec, value)
      if (reason) badValues.push({ node: nodeId, input, value, reason })
    }
    for (const [input, spec] of Object.entries(specs)) {
      if (spec.required && !isDynamicType(spec.type) && !(input in node.inputs)) {
        badValues.push({ node: nodeId, input, value: undefined, reason: 'required input is missing' })
      }
    }
  }
  return {
    serverId,
    ok: missingNodes.length === 0 && missingModels.length === 0 && badValues.length === 0,
    missingNodes,
    missingModels,
    badValues
  }
}
