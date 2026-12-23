// Asks for the model list again and again: often while someone may be looking, and at once when the owner comes back to the window.

/** Coming back to the window this soon after the last answer asks nothing: the answer is still fresh. */
const FRESH_MS = 2000

export class ModelPoll {
  private timer: ReturnType<typeof setTimeout> | null = null
  private polling = false
  private endedAt = -Infinity

  /** `nextDelay` is asked each time an answer is in. */
  constructor(
    private readonly refresh: () => Promise<void>,
    private readonly nextDelay: () => number
  ) {}

  start(delayMs: number): void {
    if (this.timer) clearTimeout(this.timer)
    this.timer = setTimeout(() => void this.poll(), delayMs)
  }

  /** Asks now instead of when the timer is due. Never two at a time: overlapping failures would count as "gone" too soon. */
  now(): void {
    if (this.polling || performance.now() - this.endedAt < FRESH_MS) return
    void this.poll()
  }

  private async poll(): Promise<void> {
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
    this.polling = true
    try {
      await this.refresh()
    } catch {
      // The next poll tries again.
    } finally {
      this.polling = false
      this.endedAt = performance.now()
      this.start(this.nextDelay())
    }
  }
}
