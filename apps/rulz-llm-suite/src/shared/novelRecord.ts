// Recording for training data: the parts that the Editor (renderer) and guided writing (main) have in common, so the
// records of both are made the same way. Pure and free of node: imports. Design: docs/writing-mode-design.md, "Recording".
import type { RecordRegion } from './novel'

/** A new record id: 16 lowercase hex characters. */
export function newRecordId(): string {
  const bytes = globalThis.crypto.getRandomValues(new Uint8Array(8))
  return [...bytes].map((b) => b.toString(16).padStart(2, '0')).join('')
}

/**
 * The region's text after the user's later edits, or null when it cannot be told: the later document must
 * start with accepted[0:start] and end with accepted[end:].
 */
export function locateFinal(accepted: string, region: RecordRegion, later: string): string | null {
  const head = accepted.slice(0, region.start)
  const tail = accepted.slice(region.end)
  if (later.length < head.length + tail.length) return null
  if (!later.startsWith(head) || !later.endsWith(tail)) return null
  return later.slice(head.length, later.length - tail.length)
}
