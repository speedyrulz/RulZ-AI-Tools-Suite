// The llama.cpp checkout is shared by two jobs: a LoRA conversion runs convert_lora_to_gguf.py from it
// (src/main/models/convert.ts), and the updater's git steps change its files (src/main/engine/updater.ts). Each takes
// this lock first; check and take happen in one synchronous call, so the two can never both pass.

export type CheckoutUser = 'convert' | 'quantize' | 'git'

const SENTENCES: Record<CheckoutUser, string> = {
  convert: 'A LoRA conversion is running from the llama.cpp folder. Wait for it to finish.',
  quantize: 'A model is being converted for quantizing with convert_hf_to_gguf.py from the llama.cpp folder. Wait for it to finish.',
  git: 'The llama.cpp updater is changing the llama.cpp folder. Wait for its git steps to finish.'
}

/** After a killed git did not report that it ended: nothing may use the checkout until the app restarts. */
const ORPHANED = 'A git step of the llama.cpp updater may still be running in the llama.cpp folder. Restart the app first.'

export class CheckoutLock {
  private holder: CheckoutUser | null = null
  private orphaned = false

  /**
   * A killed git may still be running: from now on every take is refused, whoever holds the lock now and whenever
   * they release it.
   */
  markOrphaned(): void {
    this.orphaned = true
  }

  /** The release function, or the sentence saying who uses the checkout now. */
  take(user: CheckoutUser): (() => void) | string {
    if (this.orphaned) return ORPHANED
    if (this.holder) return SENTENCES[this.holder]
    this.holder = user
    let released = false
    return () => {
      if (released) return
      released = true
      this.holder = null
    }
  }

  heldBy(): CheckoutUser | null {
    return this.orphaned ? 'git' : this.holder
  }
}
