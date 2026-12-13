// Small pure rules the screens use, kept apart from React so tests can run them.

/** Was a scrollable box within `slack` px of its bottom? Used to follow new output only when the reader was at the end. */
export function nearBottom(scrollTop: number, clientHeight: number, scrollHeight: number, slack = 40): boolean {
  return scrollHeight - scrollTop - clientHeight <= slack
}

/** Most tokens of context the box accepts when the model's own limit is not known. */
export const MAX_CONTEXT_FALLBACK = 1_048_576
export const MIN_CONTEXT = 512

/** A typed context length: null (fit as much as possible) or a whole number from 512 up to the model's limit. */
export function validContext(v: number | null, max?: number | null): boolean {
  if (v === null) return true
  const top = max && max > 0 ? Math.max(max, MIN_CONTEXT) : MAX_CONTEXT_FALLBACK
  return Number.isInteger(v) && v >= MIN_CONTEXT && v <= top
}

export const MAX_GPU_LAYERS = 1000

/** A typed number of GPU layers: a whole number from 0 to 1000. */
export function validGpuLayers(v: number): boolean {
  return Number.isInteger(v) && v >= 0 && v <= MAX_GPU_LAYERS
}

/** The first line of a command, cut to `max` characters with an ellipsis, so the approval sheet shows what will run. */
export function firstLinePreview(text: string | undefined | null, max = 120): string {
  const line = (text ?? '').split(/\r?\n/).find((l) => l.trim()) ?? ''
  const t = line.trim()
  return t.length > max ? `${t.slice(0, max - 1).trimEnd()}…` : t
}

/** How many more non-empty lines follow the one firstLinePreview shows, so a short preview never looks like the whole command. */
export function moreLines(text: string | undefined | null): number {
  const lines = (text ?? '').split(/\r?\n/).filter((l) => l.trim())
  return Math.max(0, lines.length - 1)
}

/** A whole number inside [min, max] (for the number boxes in Settings). */
export function inIntRange(n: number, min: number, max: number): boolean {
  return Number.isInteger(n) && n >= min && n <= max
}
