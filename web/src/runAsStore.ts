// The Run as seeds box's state, kept outside the card so both copies (All settings and Guided) show the same typed text,
// error and Start hold, and a view switch loses nothing. Writes go one at a time: while one is out only the newest wanted
// write waits, a 409 `rev` sends the newest text again, and an answer that is not for the newest write is ignored.
import { TYPED_MS } from './draftStore'
import { setRunAs } from './trainActions'
import { draftStore } from './trainData'

export interface RunAsSnap {
  /** Text typed and not yet taken by the server (the box shows it), or null: the box shows the draft's seeds. */
  typed: string | null
  /** The server's refusal of the latest write (a 400's text), or null. */
  error: string | null
  /** A write is out or waits. */
  busy: boolean
}

type Want = { mode: 'one' | 'seeds'; seeds: string }

const MAX_RETRIES = 3
const LABEL = 'Run as'

class RunAsStore {
  private id: string | null = null
  private mode: 'one' | 'seeds' = 'one'
  private seeds = ''
  private typed: string | null = null
  private error: string | null = null
  /** Counts the person's edits; `takenAt` is the count when the latest write was taken: more means typed since. */
  private edits = 0
  private takenAt = 0
  private want: Want | null = null
  private running = false
  private timer: ReturnType<typeof setTimeout> | null = null
  private listeners = new Set<() => void>()
  private owner = {}
  private holding = false
  private snap: RunAsSnap = { typed: null, error: null, busy: false }

  subscribe = (l: () => void): (() => void) => {
    this.listeners.add(l)
    return () => this.listeners.delete(l)
  }

  getSnapshot = (): RunAsSnap => this.snap

  private emit(): void {
    const busy = this.running || this.want != null
    if (this.snap.typed !== this.typed || this.snap.error !== this.error || this.snap.busy !== busy) {
      this.snap = { typed: this.typed, error: this.error, busy }
    }
    // Start and Add to queue wait while text is typed and not taken, or a write is out (a 400 keeps the hold with the text)
    const hold = this.typed !== null || busy || this.timer != null
    if (hold !== this.holding) {
      this.holding = hold
      draftStore.hold('run_as', this.owner, hold, LABEL)
    }
    this.listeners.forEach((l) => l())
  }

  /** Forget everything (another draft, or a test). */
  reset(): void {
    if (this.timer != null) clearTimeout(this.timer)
    this.timer = null
    this.id = null
    this.typed = null
    this.error = null
    this.want = null
    this.edits = this.takenAt = 0
    this.emit()
  }

  /** What the draft says now. A replacement from elsewhere (Load, Undo, another tab) takes the box unless it was typed in since the last write was taken. */
  observe(id: string, mode: 'one' | 'seeds', seeds: string): void {
    if (this.id !== id) this.reset()
    this.id = id
    this.mode = mode
    const changed = seeds !== this.seeds
    this.seeds = seeds
    if (changed && this.typed !== null && this.edits === this.takenAt && !this.running && this.want == null) {
      this.typed = null
      this.error = null
      this.emit()
    }
  }

  /** The person typed: the box shows it, and it is written 400 ms after the last key. */
  type(text: string): void {
    this.edits++
    this.typed = text
    this.error = null
    if (this.timer != null) clearTimeout(this.timer)
    this.timer = setTimeout(() => {
      this.timer = null
      this.flush()
    }, TYPED_MS)
    this.emit()
  }

  /** Write what was typed now (blur, Enter, leaving), when it was typed after the last write was taken. */
  flush(): void {
    if (this.timer != null) clearTimeout(this.timer)
    this.timer = null
    if (this.typed !== null && this.edits !== this.takenAt) this.write(this.mode, this.typed)
    else this.emit()
  }

  /** A write of a mode and a seeds text; the box's typed text (else the draft's) when none is given. */
  write(mode: 'one' | 'seeds', seeds: string = this.typed ?? this.seeds): void {
    if (this.timer != null) clearTimeout(this.timer)
    this.timer = null
    this.want = { mode, seeds }
    this.emit()
    void this.pump()
  }

  private async pump(): Promise<void> {
    if (this.running) return
    this.running = true
    let retries = 0
    try {
      while (this.want) {
        const w = this.want
        this.want = null
        const at = this.edits
        this.takenAt = at
        this.emit()
        const r = await setRunAs(w.mode, w.seeds)
        // 409 `rev`: the newer draft is taken; the NEWEST wanted write goes out on it (this one again when nothing newer waits)
        if (!r.ok && r.code === 'rev' && retries < MAX_RETRIES) {
          retries++
          this.want ??= w
          continue
        }
        retries = 0
        // a newer write waits: this answer is not for the latest write
        if (this.want) continue
        const unchanged = this.edits === at
        if (r.ok) {
          this.error = null
          if (unchanged || this.typed === w.seeds) this.typed = null
        } else if (unchanged) this.error = r.message
        this.emit()
      }
    } finally {
      this.running = false
      this.emit()
    }
  }
}

export const runAsStore = new RunAsStore()
