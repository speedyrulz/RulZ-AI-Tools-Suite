/**
 * Opening a chat shows its newest messages at once and adds the older ones a few at a time: rendering a long chat's
 * Markdown in one go froze the window for a second or more. These say from which message on the list is rendered. An
 * adventure's passages are shown the same way (hooks/useGrowBack.ts does it for both).
 */
export const NEWEST_FIRST = 8

/** Where a chat of `count` messages starts when it is opened. */
export const openFrom = (count: number): number => Math.max(0, count - NEWEST_FIRST)

/** The next step back, towards 0 (the whole chat). */
export const olderFrom = (from: number, step: number): number => Math.max(0, from - step)

/** How many messages the next step adds, after one of `step` that took `ms`: a message with much code takes 50 ms alone. */
export const nextStep = (step: number, ms: number): number => (ms > 50 ? Math.max(1, step >> 1) : ms < 20 ? Math.min(32, step * 2) : step)

/** The start to render now: messages may have been deleted since `from` was set, and the newest are always shown. */
export const shownFrom = (from: number, count: number): number => Math.min(from, openFrom(count))

/** Whether a jump can go to message `target`: it is rendered, with a few above it, so it can be scrolled to the middle. */
export const canJumpTo = (target: number, start: number): boolean => target >= 0 && (start === 0 || target - start >= 2)
