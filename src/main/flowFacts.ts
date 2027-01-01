import { statfs } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import type { GpuFact } from '@shared/flow/window'
import { isFresh } from './fresh'
import { capture } from './process'

// What the Workflows window needs to know of this PC to set a workflow up: its graphics cards and the free space where
// new runs are saved. Only read: nothing here loads work onto a card.

/** The cards in nvidia-smi's answer (index, uuid, name, memory.total, memory.free); null when it is not one. */
export function parseGpuFacts(out: string | null): GpuFact[] | null {
  const cards: GpuFact[] = []
  for (const line of out?.split(/\r?\n/) ?? []) {
    const parts = line.split(',').map((p) => p.trim())
    if (parts.length < 5) continue
    const index = Number(parts[0])
    const [totalMb, freeMb] = parts.slice(-2).map(Number)
    if (Number.isInteger(index) && /^GPU-/i.test(parts[1]) && Number.isFinite(totalMb) && Number.isFinite(freeMb)) {
      cards.push({ index, uuid: parts[1], name: parts.slice(2, -2).join(', '), totalMb, freeMb })
    }
  }
  return cards.length ? cards : null
}

/** This PC's NVIDIA cards; null when there are none or nvidia-smi cannot be read. */
export async function readGpuFacts(): Promise<GpuFact[] | null> {
  const args = ['--query-gpu=index,uuid,name,memory.total,memory.free', '--format=csv,noheader,nounits']
  const old = join(process.env.ProgramFiles ?? 'C:\\Program Files', 'NVIDIA Corporation', 'NVSMI', 'nvidia-smi.exe')
  return parseGpuFacts(await capture('nvidia-smi', args)) ?? parseGpuFacts(await capture(old, args))
}

/** The cards, read at most every few seconds: the run page asks about once a second while a step works. */
export class GpuFacts {
  private last: { at: number; cards: GpuFact[] | null } | null = null
  private reading: Promise<GpuFact[] | null> | null = null

  constructor(
    private readonly read: () => Promise<GpuFact[] | null> = readGpuFacts,
    private readonly now: () => number = Date.now,
    private readonly keepMs = 5000
  ) {}

  get(): Promise<GpuFact[] | null> {
    if (this.last && isFresh(this.last.at, this.keepMs, this.now())) return Promise.resolve(this.last.cards)
    this.reading ??= this.read()
      .catch(() => null)
      .then((cards) => {
        this.last = { at: this.now(), cards }
        return cards
      })
      .finally(() => {
        this.reading = null
      })
    return this.reading
  }
}

/** Free space of the drive of `dir` in MB, also for a folder that is not made yet; null when it cannot be read. */
export async function freeMb(dir: string): Promise<number | null> {
  for (let d = dir, n = 0; n < 64; n++) {
    const s = await statfs(d).catch(() => null)
    if (s) return Math.floor((s.bavail * s.bsize) / (1024 * 1024))
    const up = dirname(d)
    if (up === d) return null
    d = up
  }
  return null
}
