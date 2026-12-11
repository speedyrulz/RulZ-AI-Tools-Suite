// Helpers to read a ComfyUI /object_info answer: the input specs of a node class.
import type { ApiLink } from '@shared/types'

export interface InputSpec {
  /** 'INT', 'FLOAT', 'STRING', 'BOOLEAN', 'COMBO' or a link type such as 'MODEL'. */
  type: string
  /** The allowed values of a COMBO. */
  options?: unknown[]
  config: Record<string, unknown>
  required: boolean
}

export function isLink(v: unknown): v is ApiLink {
  return Array.isArray(v) && v.length === 2 && typeof v[0] === 'string' && typeof v[1] === 'number'
}

export function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

/** Reads one input spec. Both forms of a combo are understood: the old `[[...options], {...}]` and the new
 *  `['COMBO', { options: [...] }]`. */
export function parseSpec(raw: unknown, required: boolean): InputSpec | undefined {
  if (!Array.isArray(raw) || raw.length === 0) return undefined
  const first = raw[0]
  const config = isRecord(raw[1]) ? raw[1] : {}
  if (Array.isArray(first)) return { type: 'COMBO', options: first, config, required }
  if (typeof first !== 'string') return undefined
  if (first === 'COMBO') {
    return { type: 'COMBO', options: Array.isArray(config.options) ? config.options : [], config, required }
  }
  // A combo that also takes typed text ('COMBO,STRING', as the WAS Pika adapter's lora_name is declared): still a combo.
  if (/^COMBO\s*,/.test(first) && (config.widgetType === 'COMBO' || Array.isArray(config.options))) {
    return { type: 'COMBO', options: Array.isArray(config.options) ? config.options : [], config, required }
  }
  return { type: first, config, required }
}

/** All declared inputs of a class (required and optional). Undefined when the class is not in the object info. */
export function getInputSpecs(objectInfo: Record<string, unknown>, classType: string): Record<string, InputSpec> | undefined {
  const entry = objectInfo[classType]
  if (!isRecord(entry) || !isRecord(entry.input)) return undefined
  const out: Record<string, InputSpec> = {}
  for (const [group, required] of [['required', true], ['optional', false]] as const) {
    const g = entry.input[group]
    if (!isRecord(g)) continue
    for (const [name, raw] of Object.entries(g)) {
      const spec = parseSpec(raw, required)
      if (spec) out[name] = spec
    }
  }
  return out
}

/** Input types whose names are not fixed (autogrow, dynamic combos). */
export function isDynamicType(type: string): boolean {
  return /^COMFY_(AUTOGROW|DYNAMICCOMBO|MATCHTYPE|DYNAMICSLOT)/.test(type)
}

/** A node with such inputs may carry input names the object info does not list; they are not errors. */
export function hasDynamicInputs(specs: Record<string, InputSpec>): boolean {
  return Object.values(specs).some((s) => isDynamicType(s.type))
}
