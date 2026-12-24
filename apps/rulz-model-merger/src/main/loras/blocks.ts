// Which block of the model a LoRA layer belongs to, from its name alone, and the strength set for that block. Pure.
// The merge, the check after saving and the page all use these names. The check cannot notice a layer put in the wrong
// block (it groups the same way), so the names are pinned by tests.
import { isLoraBlockKey } from '@shared/loraMerge'
import type { LoraLayer } from './merge'

export const TEXT_ENCODER_BLOCK = 'text_encoder'
export const OTHER_BLOCK = 'other'

type NamedLayer = Pick<LoraLayer, 'match' | 'textEncoder'>

/** What trainers put in front of the model's own names; one is taken off. */
const ROOT = /^(?:diffusion_model\.|transformer\.|unet\.|model\.|net\.|lora_unet_|lora_prior_unet_|lora_transformer_|lycoris_)/

// All patterns start at the front of the name, so the blocks inside a block (transformer_blocks in an SDXL block) never win.
// "." and "_" count as the same: kohya files write the whole name with "_".
/** Diffusers U-Net: resnet M and attention M of a down or up block are one block of the model. */
const DIFFUSERS_UNET = /^(down_blocks|up_blocks)[._](\d+)[._](?:attentions|resnets|motion_modules)[._](\d+)(?:[._]|$)/
const MIDDLE = /^(mid_block|middle_block)(?:[._]|$)/
/** Parts beside the main blocks that have numbered blocks of their own. With "." they never match NUMBERED; with "_" they would. */
const SIDE_PART = /^(?:llm_adapter|txt_in|img_in|context_embedder|distilled_guidance_layer)_/
const NUMBERED = /^([a-z_]*?(?:blocks|layers|refiner))[._](\d+)(?:[._]|$)/

const num = (digits: string): string => String(Number(digits))

/**
 * "input_blocks.4", "down_blocks.1.0", "middle_block", "double_blocks.7", "layers.12", "text_encoder" (every layer of
 * every text encoder) or "other" (layers outside the numbered blocks).
 */
export function blockOf(layer: NamedLayer): string {
  // First: the numbered layers of a text encoder are not blocks of the model.
  if (layer.textEncoder) return TEXT_ENCODER_BLOCK
  const name = layer.match.replace(ROOT, '')
  const unet = DIFFUSERS_UNET.exec(name)
  if (unet) return known(`${unet[1]}.${num(unet[2])}.${num(unet[3])}`)
  const middle = MIDDLE.exec(name)
  if (middle) return middle[1]
  const numbered = SIDE_PART.test(name) ? null : NUMBERED.exec(name)
  return numbered ? known(`${numbered[1]}.${num(numbered[2])}`) : OTHER_BLOCK
}

/** A name that could not be saved in a recipe (an absurd number or length) is no block of its own. */
function known(key: string): string {
  return isLoraBlockKey(key) ? key : OTHER_BLOCK
}

/** The strength set for the block of a layer; 1 when none is. */
export function blockStrength(blocks: Record<string, number> | null | undefined, layer: NamedLayer): number {
  if (!blocks) return 1
  const key = blockOf(layer)
  return Object.hasOwn(blocks, key) ? blocks[key] : 1
}

/** "Double blocks 7", "Down blocks 1.0", "Middle block", "Text encoder", "Other layers". */
export function blockLabel(key: string): string {
  if (key === TEXT_ENCODER_BLOCK) return 'Text encoder'
  if (key === OTHER_BLOCK) return 'Other layers'
  if (key === 'mid_block' || key === 'middle_block') return 'Middle block'
  const dot = key.indexOf('.')
  const family = (dot < 0 ? key : key.slice(0, dot)).replace(/_+/g, ' ').trim()
  return `${family.charAt(0).toUpperCase()}${family.slice(1)}${dot < 0 ? '' : ` ${key.slice(dot + 1)}`}`
}

/** Families in the order a model runs them; one that is not listed comes after these. */
const FAMILY_ORDER = [
  TEXT_ENCODER_BLOCK,
  'input_blocks',
  'down_blocks',
  'middle_block',
  'mid_block',
  'output_blocks',
  'up_blocks',
  'noise_refiner',
  'context_refiner',
  'double_blocks',
  'joint_blocks',
  'transformer_blocks',
  'single_blocks',
  'single_transformer_blocks',
  'blocks',
  'layers'
]

/** Order of the block names on the page: by family, then by number (2 before 10), "other" last. */
export function compareBlocks(a: string, b: string): number {
  const [fa, ...na] = a.split('.')
  const [fb, ...nb] = b.split('.')
  if (fa !== fb) {
    const place = (f: string): number => (f === OTHER_BLOCK ? FAMILY_ORDER.length + 1 : FAMILY_ORDER.includes(f) ? FAMILY_ORDER.indexOf(f) : FAMILY_ORDER.length)
    return place(fa) - place(fb) || (fa < fb ? -1 : 1)
  }
  for (let i = 0; i < Math.max(na.length, nb.length); i++) {
    const d = Number(na[i] ?? -1) - Number(nb[i] ?? -1)
    if (d !== 0) return d
  }
  return 0
}
