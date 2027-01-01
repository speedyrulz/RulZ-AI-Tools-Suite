// Shows how far a render is: one line that changes on a terminal, a line now and then anywhere else.

const NEW_STAGE_MS = 10_000
const SAME_STAGE_MS = 60_000

export interface Screen {
  write: (text: string) => void
  terminal: boolean
  columns: () => number
}

export class Progress {
  private shown = false
  private last: { stage: string; text: string; at: number } | null = null

  constructor(
    private readonly screen: Screen,
    private readonly now: () => number = Date.now
  ) {}

  update(stage: string, text: string): void {
    if (this.screen.terminal) {
      // A line that is as wide as the window would break, and the next one could not replace it.
      this.screen.write(`\r\x1b[2K${[...text].slice(0, Math.max(this.screen.columns() - 1, 20)).join('')}`)
      this.shown = true
      return
    }
    const at = this.now()
    if (this.last && (text === this.last.text || at - this.last.at < (stage === this.last.stage ? SAME_STAGE_MS : NEW_STAGE_MS))) return
    this.last = { stage, text, at }
    this.screen.write(`${text}\n`)
  }

  /** Takes the changing line away, so that the next text has a line of its own. */
  clear(): void {
    if (this.shown) this.screen.write('\r\x1b[2K')
    this.shown = false
    this.last = null
  }
}
