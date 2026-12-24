// The LoRA weights ComfyUI reports as skipped, read from the log of the app's own server. Used by merges and sweeps.

/**
 * Keys ComfyUI reports as skipped while applying a LoRA: lines "lora key not loaded: <key>" or "NOT LOADED <key>".
 * Windows line endings are accepted; keys are returned once each, in order of appearance.
 */
export function parseLoraNotLoaded(text: string): string[] {
  const out: string[] = []
  const seen = new Set<string>()
  for (const line of text.split(/\r?\n/)) {
    const m = /lora key not loaded:\s*(\S+)/i.exec(line) ?? /\bNOT LOADED\s+(\S+)/.exec(line)
    if (!m || seen.has(m[1])) continue
    seen.add(m[1])
    out.push(m[1])
  }
  return out
}

/** Collects those keys from one server's log. Its text arrives in chunks that may split lines: complete lines are parsed,
 *  the rest waits for more. */
export class LoraLogReader {
  readonly keys = new Set<string>()
  /** The unfinished last line. */
  private partial = ''

  feed(text: string): void {
    const all = this.partial + text
    const cut = all.lastIndexOf('\n')
    if (cut < 0) {
      this.partial = all.length > 20_000 ? all.slice(-20_000) : all
      return
    }
    this.partial = all.slice(cut + 1)
    this.add(all.slice(0, cut))
  }

  /** Nothing more is coming: the unfinished line counts too. */
  flush(): void {
    this.add(this.partial)
  }

  private add(text: string): void {
    for (const k of parseLoraNotLoaded(text)) this.keys.add(k)
  }
}
