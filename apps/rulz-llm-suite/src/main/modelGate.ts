// One model job at a time, on the whole computer (docs/guided-writing-design.md, section 3). `chat.busy` is false
// while a job is preparing (loading the model, counting tokens) and in the gap between two requests of one job, so it
// cannot tell that a job is under way. A job takes the gate when it starts and gives it back when it ends; whoever asks
// while it is held gets a sentence saying who holds it. Main's own jobs take it directly; the window takes it over IPC
// (src/main/gateIpc.ts), and its requests to a model on this PC or a rental carry the holder's token.

export interface ModelGateLike {
  /** Returns the release function, or the sentence saying who holds the model. */
  take(holder: string): (() => void) | string
  /** Whether someone was refused since the gate was last taken: a job of many steps then leaves a pause after its step. */
  wanted?(): boolean
}

/** What each holder prefix is doing, as it reads in "LLM Suite is already writing <that> on the computer." */
const DESCRIPTIONS: readonly (readonly [string, string])[] = [
  ['adventure:', 'an adventure'],
  ['writing:', 'a Writing action from a phone'],
  ['chat:', 'a chat reply'],
  ['editor:', 'a Writing action'],
  ['wbench:', 'the writing benchmark'],
  ['compare:', 'a side-by-side compare'],
  ['bench:', 'the hardware benchmark'],
  ['batch:', 'a practice or batch run'],
  ['re:', 'a Reverse Engineering session'],
  ['guided:', 'a guided writing step'],
  ['dataset:', 'the dataset generator'],
  ['judge:', 'the judge model'],
  ['dataset-judge:', 'suggestions for a dataset']
]

/** "adventure:<id>" and "writing:<id>" read as what is running, not as an id. */
function describe(holder: string): string {
  return DESCRIPTIONS.find(([prefix]) => holder.startsWith(prefix))?.[1] ?? 'another job'
}

export class ModelGate implements ModelGateLike {
  private holder: string | null = null
  private seq = 0
  private refused = false
  private listeners = new Set<(heldBy: string | null) => void>()

  take(holder: string): (() => void) | string {
    if (this.holder !== null) {
      this.refused = true
      return this.sentence()
    }
    this.refused = false
    const mine = ++this.seq
    this.holder = holder
    this.changed()
    let released = false
    return () => {
      // Releasing twice (an error path and a finally) must not free the model for the next holder.
      if (released) return
      released = true
      if (this.seq === mine) {
        this.holder = null
        this.changed()
      }
    }
  }

  /** Called with the new holder (null = free) each time it changes, whoever took or released it. Returns the unsubscribe. */
  subscribe(listener: (heldBy: string | null) => void): () => void {
    this.listeners.add(listener)
    return () => void this.listeners.delete(listener)
  }

  private changed(): void {
    for (const l of [...this.listeners]) {
      try {
        l(this.holder)
      } catch {
        // A listener's failure must not change who holds the model.
      }
    }
  }

  wanted(): boolean {
    return this.refused
  }

  /** Who holds the model, or null. */
  heldBy(): string | null {
    return this.holder
  }

  /** The sentence for a refused request, or null when the gate is free. */
  busyReason(): string | null {
    return this.holder === null ? null : this.sentence()
  }

  private sentence(): string {
    if (this.holder?.startsWith('reload:')) return 'LLM Suite is loading a model.'
    if (this.holder?.startsWith('engine:')) return 'LLM Suite is switching the llama.cpp engine.'
    // A load from the window outside any job (src/main/gateIpc.ts, guardLoad).
    if (this.holder?.startsWith('load:')) return 'LLM Suite is loading a model on the computer.'
    return `LLM Suite is already writing ${describe(this.holder ?? '')} on the computer.`
  }
}
