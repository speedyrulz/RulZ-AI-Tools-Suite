// Labels the user gives models on the My Models page: a friendly name shown in place of the file name, tags and a
// colour. They only change how a model is shown and found; the file, its id and its settings stay as they are.

export const LABEL_COLORS = ['red', 'orange', 'yellow', 'green', 'teal', 'blue', 'purple', 'pink'] as const
export type LabelColor = (typeof LABEL_COLORS)[number]

export interface ModelLabel {
  /** Shown in place of the model's name; '' = its own name. */
  name: string
  /** Short words to group and filter models by, e.g. "coding" or "favourite". */
  tags: string[]
  color: LabelColor | null
}

/** Every labelled model, by ModelEntry id. */
export type AllModelLabels = Record<string, ModelLabel>

export const MAX_LABEL_NAME = 120
export const MAX_TAG = 40
export const MAX_TAGS = 20

/** Tags as typed (commas separate them): trimmed, without repeats whatever their case, none empty. */
export function parseTags(raw: unknown): string[] {
  const list = Array.isArray(raw) ? raw : typeof raw === 'string' ? raw.split(',') : []
  const out: string[] = []
  const seen = new Set<string>()
  for (const t of list) {
    if (typeof t !== 'string') continue
    const tag = t.replace(/\s+/g, ' ').trim().slice(0, MAX_TAG)
    const key = tag.toLowerCase()
    if (!tag || seen.has(key)) continue
    seen.add(key)
    out.push(tag)
    if (out.length >= MAX_TAGS) break
  }
  return out
}

/** One label; never throws. */
export function parseLabel(raw: unknown): ModelLabel {
  const r = (raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {}) as Record<string, unknown>
  const name = typeof r.name === 'string' ? r.name.replace(/\s+/g, ' ').trim().slice(0, MAX_LABEL_NAME) : ''
  const color = typeof r.color === 'string' && (LABEL_COLORS as readonly string[]).includes(r.color) ? (r.color as LabelColor) : null
  return { name, tags: parseTags(r.tags), color }
}

/** Whether a label says anything; one that doesn't is not stored. */
export function labelEmpty(l: ModelLabel | null | undefined): boolean {
  return !l || (!l.name && !l.tags.length && !l.color)
}

/** The whole model-labels file. A bad entry never costs the others; empty ones are dropped. */
export function parseLabels(raw: unknown): AllModelLabels {
  const out: AllModelLabels = {}
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return out
  for (const [id, entry] of Object.entries(raw)) {
    const label = parseLabel(entry)
    if (id && !labelEmpty(label)) Object.defineProperty(out, id, { value: label, enumerable: true, writable: true, configurable: true })
  }
  return out
}

/** A model's label (own-property lookup, so ids like "constructor" are plain keys). */
export function labelOf(all: AllModelLabels, modelId: string | null | undefined): ModelLabel | undefined {
  return modelId && Object.prototype.hasOwnProperty.call(all, modelId) ? all[modelId] : undefined
}

/** The name to show for a model: its label's, else its own. */
export function displayName(model: { id: string; name: string }, all: AllModelLabels): string {
  return labelOf(all, model.id)?.name || model.name
}
