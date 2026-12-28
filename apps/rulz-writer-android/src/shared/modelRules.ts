// Model rules (Developer page): an API request's model name that matches a rule is answered by the rule's local model.
import { isCloudModelId } from './cloud'
import { isRemoteModelId } from './remote'

export interface ModelNameRule {
  /** The name to match, the whole name and in any letter case; only `*` is special (any text, also none). */
  pattern: string
  /** Library id of a model on this PC. */
  modelId: string
  /** Load with this mode's settings; absent = the model's default settings. A model already loaded is used as it is. */
  mode?: 'coding' | 're'
  /** The rule applies only while its model is loaded; otherwise matching goes on. Absent = off. */
  onlyIfLoaded?: boolean
}

export const MAX_MODEL_RULES = 50
export const MAX_RULE_PATTERN = 200
/** A longer model name in a request is not compared with the rules. */
export const MAX_RULE_NAME = 300
const MAX_RULE_MODEL_ID = 1000

/** Whether a pattern matches a whole name. Plain string search: both come from outside, so no RegExp is built from them. */
export function matchesModelPattern(pattern: string, name: string): boolean {
  if (!pattern || !name || pattern.length > MAX_RULE_PATTERN || name.length > MAX_RULE_NAME) return false
  const parts = pattern.toLowerCase().split('*')
  const text = name.toLowerCase()
  if (parts.length === 1) return text === parts[0]
  const first = parts[0]
  const last = parts[parts.length - 1]
  if (text.length < first.length + last.length || !text.startsWith(first) || !text.endsWith(last)) return false
  // The earliest place for each middle part leaves the most room for the next one.
  let at = first.length
  const end = text.length - last.length
  for (const part of parts.slice(1, -1)) {
    const found = text.indexOf(part, at)
    if (found < 0 || found + part.length > end) return false
    at = found + part.length
  }
  return true
}

/** One saved rule, or null when anything in it is damaged or it points at an OpenRouter or rental model. */
function cleanModelRule(raw: unknown): ModelNameRule | null {
  if (!raw || typeof raw !== 'object') return null
  const { pattern, modelId, mode, onlyIfLoaded } = raw as Record<string, unknown>
  const text = typeof pattern === 'string' ? pattern.trim() : ''
  if (!text || text.length > MAX_RULE_PATTERN) return null
  if (typeof modelId !== 'string' || !modelId || modelId.length > MAX_RULE_MODEL_ID || isCloudModelId(modelId) || isRemoteModelId(modelId)) return null
  if (mode !== undefined && mode !== 'coding' && mode !== 're') return null
  if (onlyIfLoaded !== undefined && typeof onlyIfLoaded !== 'boolean') return null
  return { pattern: text, modelId, ...(mode ? { mode } : {}), ...(onlyIfLoaded ? { onlyIfLoaded } : {}) }
}

/** The saved rules; a damaged one is dropped on its own. Never throws. */
export function cleanModelRules(raw: unknown): ModelNameRule[] {
  if (!Array.isArray(raw)) return []
  return raw
    .map(cleanModelRule)
    .filter((r) => r !== null)
    .slice(0, MAX_MODEL_RULES)
}
