import { join } from 'node:path'
import { capture } from '../main/process'

/** One NVIDIA card, with its memory in MB. */
export interface Card {
  uuid: string
  name: string
  total: number
  free: number
}

/** The cards in nvidia-smi's answer (uuid, name, memory.total, memory.free); null when it is not one. */
export function parseCards(out: string | null): Card[] | null {
  const cards: Card[] = []
  for (const line of out?.split(/\r?\n/) ?? []) {
    const parts = line.split(',').map((p) => p.trim())
    const [total, free] = parts.slice(-2).map(Number)
    if (parts.length >= 4 && /^GPU-/i.test(parts[0]) && Number.isFinite(total) && Number.isFinite(free)) {
      cards.push({ uuid: parts[0], name: parts.slice(1, -2).join(', '), total, free })
    }
  }
  return cards.length ? cards : null
}

/** This PC's cards now; null when they cannot be read. */
export async function readCards(): Promise<Card[] | null> {
  const args = ['--query-gpu=uuid,name,memory.total,memory.free', '--format=csv,noheader,nounits']
  const old = join(process.env.ProgramFiles ?? 'C:\\Program Files', 'NVIDIA Corporation', 'NVSMI', 'nvidia-smi.exe')
  return parseCards(await capture('nvidia-smi', args)) ?? parseCards(await capture(old, args))
}

/**
 * Whether a step that needs `vramMb` can start on the card now. `wait`: it is too full at the moment, or cannot be read.
 * `never`: it is gone or too small, so waiting would not help.
 */
export function cardAnswer(cards: Card[] | null, uuid: string, vramMb: number): { ok: Card } | { wait: string } | { never: string } {
  if (!cards) return { wait: 'Waits: the graphics card cannot be read at the moment.' }
  const card = cards.find((c) => c.uuid.toLowerCase() === uuid.toLowerCase())
  if (!card) return { never: 'The graphics card this step was set to is not in this PC any more.' }
  if (card.total < vramMb) return { never: `The ${card.name} has ${gb(card.total)} of memory, and this step needs ${gb(vramMb)}.` }
  if (card.free < vramMb) return { wait: `Waits for the ${card.name}: ${gb(vramMb)} are needed and ${gb(card.free)} are free.` }
  return { ok: card }
}

/** "7.5 GB" */
export const gb = (mb: number): string => `${Math.round(mb / 102.4) / 10} GB`
