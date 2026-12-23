import type { TimelineItem } from '@shared/types'

/** How many messages the chat shows at first, and adds at a time while scrolling up. */
export const PAGE = 20

/** Where the page starts once another PAGE of messages before `start` is on it. */
export const olderStart = (start: number): number => Math.max(0, start - PAGE)

/**
 * Where the chat starts: at the message `first`. When that one was deleted, at the next message of `before` (the chat as
 * it was) that is still there, so the page stays where the reader is; with none left (another project), at the newest ones.
 */
export function firstShown(timeline: TimelineItem[], first: string | undefined, before: TimelineItem[] = []): number {
  if (first === undefined) return olderStart(timeline.length)
  const i = timeline.findIndex((x) => x.id === first)
  if (i >= 0) return i
  const at = new Map(timeline.map((x, k) => [x.id, k]))
  const was = before.findIndex((x) => x.id === first)
  const next = was < 0 ? undefined : before.slice(was).find((x) => at.has(x.id))
  return next ? at.get(next.id)! : olderStart(timeline.length)
}
