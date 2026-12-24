// The order and length of the list in the LoRA picker: pure, so it can be tested without a DOM.
import type { LoraEntry } from '@shared/loraFiles'

export type LoraOrder = 'newest' | 'name'

/** How many the picker lists; the rest is reached by typing. */
export const LORA_LIST_CAP = 80

export const NO_DATES_NOTE = "This server's ComfyUI folder is not on this PC, so there are no dates. Sorted by name."

export function hasDates(loras: LoraEntry[]): boolean {
  return loras.some((l) => l.addedAt !== undefined)
}

/** Newest first, with the ones without a date after them by name; or all by name. */
export function orderLoras<T extends LoraEntry>(loras: T[], order: LoraOrder): T[] {
  const byName = (a: T, b: T): number => a.file.localeCompare(b.file)
  if (order === 'name') return [...loras].sort(byName)
  return [...loras].sort((a, b) => {
    if (a.addedAt === undefined || b.addedAt === undefined) {
      if (a.addedAt === b.addedAt) return byName(a, b)
      return a.addedAt === undefined ? 1 : -1
    }
    return b.addedAt - a.addedAt || byName(a, b)
  })
}

/** The line under a list that was cut, or null when all of it is shown. */
export function moreText(total: number): string | null {
  return total > LORA_LIST_CAP ? `${total - LORA_LIST_CAP} more, type to narrow` : null
}
