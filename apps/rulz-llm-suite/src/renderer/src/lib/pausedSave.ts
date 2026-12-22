/**
 * Saves a value after a short pause, so a slider does not write on every step. `settled` runs when a save has ended and
 * nothing newer was pushed since. `flush` sends a waiting value at once (the panel is being left).
 */
export class PausedSave<T> {
  private timer: ReturnType<typeof setTimeout> | null = null
  private waiting: { value: T } | null = null
  private edits = 0
  constructor(
    private save: (value: T) => Promise<unknown>,
    private settled: () => void,
    private pauseMs = 500
  ) {}

  push(value: T): void {
    this.edits++
    this.waiting = { value }
    if (this.timer) clearTimeout(this.timer)
    this.timer = setTimeout(() => this.flush(), this.pauseMs)
  }

  flush(): void {
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
    const next = this.waiting
    this.waiting = null
    if (!next) return
    const mine = this.edits
    void this.save(next.value).then(() => {
      if (this.edits === mine) this.settled()
    })
  }
}
