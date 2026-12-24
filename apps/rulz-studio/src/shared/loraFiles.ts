// What the window knows of a LoRA file on top of types.ts (which RulZ Render for Android keeps an exact copy of).
import type { LoraInfo } from './types'

export interface LoraEntry extends LoraInfo {
  /** Epoch ms: when the file came to this PC, the later of its modified and created time, so a copied file counts from the
   *  copy. Missing when the server's folder is not on this PC. */
  addedAt?: number
}
