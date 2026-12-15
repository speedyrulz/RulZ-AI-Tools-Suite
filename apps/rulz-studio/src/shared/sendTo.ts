// "Send to" in RulZ Studio: what the window and the main process agree on (docs/send-to-contract.md in the suite
// repository). Only the window and the main process use this file: it is not part of the phone contract (phone.ts),
// and nothing here is sent to a phone.
import type { LoraInfo } from './types'

/** A LoRA (or a problem) that another RulZ app handed over, as the window sees it. Never carries a path. */
export interface SendArrival {
  /** Unique; the window gives it back to say it is done with it. */
  id: string
  /** The sending app's name, as the user knows it. */
  from: string
  /** The name ComfyUI lists the LoRA by, relative to its loras folder, with "/". Absent when `problem` is set. */
  lora?: string
  /** Why what arrived cannot be used: a sentence for the user. */
  problem?: string
}

/** A path or name as a message shows it: without characters that are not seen or that turn the text around, and a
 *  long one shortened in the middle. */
export function shownName(text: string, max = 90): string {
  const chars = Array.from(String(text).replace(/[\p{Cc}\p{Cf}\p{Cs}\p{Zl}\p{Zp}]/gu, ''))
  if (chars.length <= max) return chars.join('')
  const head = Math.floor((max - 1) / 2)
  return `${chars.slice(0, head).join('')}…${chars.slice(chars.length - (max - 1 - head)).join('')}`
}

/** A name ComfyUI lists, with "\" turned into "/" (a server on Windows lists folders with a backslash). */
export const slashed = (file: string): string => file.replace(/\\/g, '/')

/**
 * The LoRA the server lists under this name. The name must match exactly (after "\" became "/"); only when none does,
 * a name that differs in upper and lower case counts, and only if exactly one does.
 */
export function findLoraByName(list: readonly LoraInfo[], name: string): LoraInfo | undefined {
  const want = slashed(name)
  const exact = list.find((l) => slashed(l.file) === want)
  if (exact) return exact
  const lower = want.toLowerCase()
  const loose = list.filter((l) => slashed(l.file).toLowerCase() === lower)
  return loose.length === 1 ? loose[0] : undefined
}
