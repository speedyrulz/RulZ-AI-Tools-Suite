// The Run as seeds box's state, kept outside the card so both copies (All settings and Guided) show the same typed text,
// error and Start hold, and a view switch loses nothing.
//
// The model: the box holds (mode, text); the server's value is the draft's `run_as`. "Dirty" is computed, never counted:
// the box differs from the server's value. Start waits while the box is dirty, a write is out, or an error is shown.
// One write is out at a time and it always sends the box's CURRENT (mode, text); when it ends and the box is still
// dirty, the next one goes out. Blur, Enter, the typing pause and a mode click always send when dirty and nothing is out,
// so a retry after a failure works with the text unchanged.
import { TYPED_MS } from './draftStore'
import { setRunAs } from './trainActions'
import { draftStore } from './trainData'
import type { RunAs } from './trainTypes'

export interface RunAsSnap {
  /** The draft this state is for (null before the first sync). */
  id: string | null
  mode: 'one' | 'seeds'
  /** What the box shows. */
  text: string
  /** The latest refusal or failure, or null. */
  error: string | null
  /** A write is out. */
  busy: boolean
}

/** A write with no answer after this long counts as a network failure (Start must never wait for ever). */
export const RUN_AS_TIMEOUT_MS = 15_000
const MAX_409 = 3
const LABEL = 'Run as'

const serverOf = (): { id: string | null; mode: 'one' | 'seeds'; seeds: string } => {
  const d = draftStore.current()
  const r: Partial<RunAs> = d?.run_as ?? {}
  return { id: d?.id ?? null, mode: r.mode === 'seeds' ? 'seeds' : 'one', seeds: r.seeds ?? '' }
}

class RunAsStore {
  private id: string | null = null
  private mode: 'one' | 'seeds' = 'one'
  private text = ''
  private error: string | null = null
  private inFlight: { gen: number } | null = null
  private gen = 0
  private retries = 0
  /** The server's value the box last took or was compared with: an incoming change replaces the box only if the box still equals this. */
  private adopted: { mode: 'one' | 'seeds'; seeds: string } = { mode: 'one', seeds: '' }
  private timer: ReturnType<typeof setTimeout> | null = null
  private listeners = new Set<() => void>()
  private owner = {}
  private holding = false
  private snap: RunAsSnap = { id: null, mode: 'one', text: '', error: null, busy: false }

  subscribe = (l: () => void): (() => void) => {
    this.listeners.add(l)
    return () => this.listeners.delete(l)
  }

  getSnapshot = (): RunAsSnap => this.snap

  /** The box differs from the draft's `run_as` (the text counts in seeds mode only: one run keeps it on the server). */
  private dirty(): boolean {
    const s = serverOf()
    if (this.id === null || s.id !== this.id) return false
    return this.mode !== s.mode || (this.mode === 'seeds' && this.text !== s.seeds)
  }

  private emit(): void {
    const busy = this.inFlight != null
    const n = this.snap
    if (n.id !== this.id || n.mode !== this.mode || n.text !== this.text || n.error !== this.error || n.busy !== busy) {
      this.snap = { id: this.id, mode: this.mode, text: this.text, error: this.error, busy }
    }
    const hold = this.dirty() || busy || this.error != null
    if (hold !== this.holding) {
      this.holding = hold
      draftStore.hold('run_as', this.owner, hold, LABEL)
    }
    this.listeners.forEach((l) => l())
  }

  private clearTimer(): void {
    if (this.timer != null) clearTimeout(this.timer)
    this.timer = null
  }

  /** Forget everything (a test). */
  reset(): void {
    this.gen++
    this.clearTimer()
    this.id = null
    this.inFlight = null
    this.error = null
    this.retries = 0
    this.mode = 'one'
    this.text = ''
    this.emit()
  }

  /** The draft changed (another draft, or a new rev of this one): take its `run_as` as the rules say. */
  sync(): void {
    const s = serverOf()
    if (s.id == null) return
    if (s.id !== this.id) {
      // another draft: everything of the old one is over, its late answer is ignored
      this.gen++
      this.clearTimer()
      this.inFlight = null
      this.error = null
      this.retries = 0
      this.id = s.id
      this.mode = s.mode
      this.text = s.seeds
      this.adopted = { mode: s.mode, seeds: s.seeds }
      this.emit()
      return
    }
    if (s.mode !== this.adopted.mode || s.seeds !== this.adopted.seeds) {
      const untouched = this.mode === this.adopted.mode && this.text === this.adopted.seeds
      // the person has not typed since the last value: the new one takes the box; else their text stays (still dirty, it is sent)
      if (!this.inFlight) {
        if (untouched) {
          this.mode = s.mode
          this.text = s.seeds
          this.error = null
        }
        this.adopted = { mode: s.mode, seeds: s.seeds }
      }
    }
    // an error about text that is now the server's value is over
    if (!this.dirty() && !this.inFlight) this.error = null
    this.emit()
  }

  /** The person typed: the box shows it, and it is written 400 ms after the last key. */
  type(text: string): void {
    this.text = text
    this.error = null
    this.retries = 0
    this.clearTimer()
    this.timer = setTimeout(() => {
      this.timer = null
      this.kick()
    }, TYPED_MS)
    this.emit()
  }

  /** The person picked a mode: it is written at once. */
  setMode(mode: 'one' | 'seeds'): void {
    this.mode = mode
    this.error = null
    this.retries = 0
    this.kick()
  }

  /** Blur, Enter, leaving: write now when the box is dirty and nothing is out. */
  flush(): void {
    this.kick()
  }

  private kick(): void {
    this.clearTimer()
    if (this.inFlight || !this.dirty()) {
      this.emit()
      return
    }
    void this.send()
  }

  private async send(): Promise<void> {
    const me = { gen: this.gen }
    this.inFlight = me
    const { mode, text } = this
    this.emit()
    let done: ReturnType<typeof setTimeout> | null = null
    const gone = new Promise<'timeout'>((res) => { done = setTimeout(() => res('timeout'), RUN_AS_TIMEOUT_MS) })
    const r = await Promise.race([setRunAs(mode, text), gone])
    if (done != null) clearTimeout(done)
    // another draft, a reset, or a timeout already ended this write: its answer is not for the box any more
    if (this.inFlight !== me || me.gen !== this.gen) return
    this.inFlight = null
    if (r === 'timeout') {
      this.error = 'Could not save: the server did not answer. Try again.'
      this.retries = 0
      this.emit()
      return
    }
    if (r.ok) {
      this.error = null
      this.retries = 0
      this.sync()
      if (this.dirty()) this.kick()
      return
    }
    if (r.code === 'rev') {
      // the newer draft was taken: the CURRENT box goes out on it, up to three times in a row
      this.retries++
      if (this.retries >= MAX_409) {
        this.retries = 0
        this.error = 'Could not save: the settings keep changing; try again.'
        this.sync()
        return
      }
      this.sync()
      if (this.dirty()) this.kick()
      return
    }
    this.retries = 0
    this.error = r.status === 0 ? `Could not save: ${r.message}` : r.message
    this.sync()
  }
}

export const runAsStore = new RunAsStore()
