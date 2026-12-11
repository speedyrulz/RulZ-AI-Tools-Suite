// Job ids and seeds.
import { MAX_SEED, type SeedMode } from '@shared/types'

const p2 = (n: number): string => String(n).padStart(2, '0')
const SUFFIX_SPACE = 36 ** 4

/** yyyyMMdd-HHmmss in local time. */
export function stamp(ms: number): string {
  const d = new Date(ms)
  return (
    `${d.getFullYear()}${p2(d.getMonth() + 1)}${p2(d.getDate())}-` +
    `${p2(d.getHours())}${p2(d.getMinutes())}${p2(d.getSeconds())}`
  )
}

/** 'yyyyMMdd-HHmmss-<4 base36>', never one already in `used` (the suffix steps on when the random pick is taken). */
export function makeId(ms: number, random: () => number, used: Set<string>): string {
  let n = Math.floor(random() * SUFFIX_SPACE) % SUFFIX_SPACE
  if (!Number.isFinite(n) || n < 0) n = 0
  const prefix = stamp(ms)
  for (;;) {
    const id = `${prefix}-${n.toString(36).padStart(4, '0')}`
    if (!used.has(id)) {
      used.add(id)
      return id
    }
    n = (n + 1) % SUFFIX_SPACE
  }
}

export function normalizeSeed(v: unknown): number {
  const n = typeof v === 'number' ? v : Number(v)
  if (!Number.isFinite(n)) return 0
  return Math.min(MAX_SEED, Math.max(0, Math.floor(n)))
}

/** The seed of job `index` in a batch whose first seed is `base`. */
export function seedFor(mode: SeedMode, base: unknown, index: number, random: () => number): number {
  if (mode === 'random') return Math.min(MAX_SEED, Math.floor(random() * (MAX_SEED + 1)))
  const b = normalizeSeed(base)
  if (mode === 'fixed') return b
  return Number((BigInt(b) + BigInt(index)) % (BigInt(MAX_SEED) + 1n))
}
