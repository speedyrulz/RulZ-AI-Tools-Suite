// The llama.cpp checkout is shared by two jobs: a LoRA conversion runs convert_lora_to_gguf.py from it
// (src/main/models/convert.ts), and the updater's git steps change its files (src/main/engine/updater.ts). Each takes
// this lock first; check and take happen in one synchronous call, so the two can never both pass.

export type CheckoutUser = 'convert' | 'git'

const SENTENCES: Record<CheckoutUser, string> = {
  convert: 'A LoRA conversion is running from the llama.cpp folder. Wait for it to finish.',
  git: 'The llama.cpp updater is changing the llama.cpp folder. Wait for its git steps to finish.'
}

export class CheckoutLock {
  private holder: CheckoutUser | null = null

  /** The release function, or the sentence saying who uses the checkout now. */
  take(user: CheckoutUser): (() => void) | string {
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
    return this.holder
  }
}
