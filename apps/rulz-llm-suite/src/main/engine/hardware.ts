import { execFile } from 'node:child_process'
import { freemem, totalmem } from 'node:os'
import type { HardwareSnapshot } from '@shared/types'
import { asListed, type GpuRow, type OrderedGpus } from './gpuOrder'
import { setCudaOrder } from './process'

/** How long a load waits for the first reading at most: three tries of nvidia-smi's own 5 s timeout, and some room. */
const FIRST_READING_MS = 20_000
const FIRST_READING_TRIES = 3
const FIRST_READING_PAUSE_MS = 300

/** The rows of nvidia-smi's answer; the uuid is the last column and may be missing. */
export function parseNvidiaSmi(csv: string): GpuRow[] {
  const gpus: GpuRow[] = []
  for (const line of csv.split(/\r?\n/)) {
    const cols = line.split(',').map((c) => c.trim())
    if (cols.length < 5 || !/^\d+$/.test(cols[0])) continue
    gpus.push({
      index: Number(cols[0]),
      name: cols[1],
      memUsedMiB: Number(cols[2]) || 0,
      memTotalMiB: Number(cols[3]) || 0,
      utilPct: Number(cols[4]) || 0,
      ...(cols[5] ? { uuid: cols[5] } : {})
    })
  }
  return gpus
}

/**
 * Polls nvidia-smi and system RAM. GPU numbering is nvidia-smi's (PCI bus order) or, with `order`, the app's own; engineEnv()
 * makes llama.cpp number the GPUs the same way.
 */
export class HardwareMonitor {
  private latest: HardwareSnapshot = { gpus: [], ramUsedBytes: 0, ramTotalBytes: totalmem(), at: 0 }
  private timer: NodeJS.Timeout | null = null
  private smiAvailable = true

  private running = false
  /** Bumped by start(), so a refresh still finishing from before a stop() can't restart its chain. */
  private generation = 0
  private pending: Promise<HardwareSnapshot> | null = null
  /** Whether the last nvidia-smi run answered (on an error or timeout the previous GPU reading is kept). */
  private lastReadOk = false
  /** The wait for the first reading; shared, and done for good once it ended. */
  private first: Promise<void> | null = null
  /** A reading was numbered. From then on only a change of the cards changes the numbering. */
  private numbered = false
  /**
   * The first reading was given up on, so loads may have started with nvidia-smi's numbering: it stays for the rest of this
   * run. Changing it later would leave those servers, their estimates and the device list with other numbers than the app.
   */
  private orderOff = false

  constructor(
    private readonly onUpdate: (s: HardwareSnapshot) => void,
    /** While false (window hidden or in the background, nothing loading), nvidia-smi runs less often. */
    private readonly isActive: () => boolean = () => true,
    /** Gives each reading the app's own GPU numbering (GpuOrderStore); without it the GPUs are numbered as nvidia-smi lists them. */
    private readonly order?: { number: (rows: readonly GpuRow[]) => Promise<OrderedGpus | null> }
  ) {}

  snapshot(): HardwareSnapshot {
    return this.latest
  }

  start(activeMs = 2000, idleMs = 10000): void {
    if (this.running) return
    this.running = true
    const generation = ++this.generation
    let ticking = false
    // Only one chain of ticks may exist: a poke while nvidia-smi is running would otherwise start a
    // second one, and every later poke another.
    const tick = async (): Promise<void> => {
      if (ticking) return
      ticking = true
      try {
        await this.refresh()
      } finally {
        ticking = false
      }
      if (this.running && generation === this.generation) {
        this.timer = setTimeout(() => void tick(), this.isActive() ? activeMs : idleMs)
      }
    }
    this.poke = () => {
      // A refresh already running reschedules itself, at the fast rate if now active.
      if (!this.running || ticking) return
      if (this.timer) clearTimeout(this.timer)
      this.timer = null
      void tick()
    }
    void tick()
  }

  /** Refreshes now and goes back to the fast rate if active again (e.g. the window was focused). */
  poke: () => void = () => undefined

  stop(): void {
    this.running = false
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
  }

  /** Refreshes now; calls made while a refresh is running share it instead of starting nvidia-smi again. */
  refresh(): Promise<HardwareSnapshot> {
    this.pending ??= this.doRefresh().finally(() => (this.pending = null))
    return this.pending
  }

  /**
   * A GPU reading taken from now on, for a decision that must not rest on an older one (VRAM-aware auto-unload). A
   * refresh already running may have started before the caller's change, so it is waited for and one more is run; in the
   * common case (none running) this is a single nvidia-smi run. True when that run answered, false when it failed or
   * nvidia-smi is missing (the snapshot then still holds the previous reading).
   */
  async readFresh(): Promise<boolean> {
    if (this.pending) await this.pending.catch(() => undefined)
    await this.refresh()
    return this.lastReadOk
  }

  /**
   * Resolves once GPU numbers and engineEnv() can be relied on: after the first reading, or when that was given up on (a few
   * failed tries, or `limitMs`). Runs nvidia-smi only when there is no reading yet, and joins a run under way. Never rejects.
   */
  firstReading(limitMs = FIRST_READING_MS): Promise<void> {
    this.first ??= this.waitFirstReading(limitMs)
    return this.first
  }

  private async waitFirstReading(limitMs: number): Promise<void> {
    let timer: NodeJS.Timeout | undefined
    let over = false
    const limit = new Promise<void>((r) => (timer = setTimeout(r, limitMs)))
    const tries = async (): Promise<void> => {
      for (let i = 0; i < FIRST_READING_TRIES && !this.numbered && !over; i++) {
        if (i) await new Promise((r) => setTimeout(r, FIRST_READING_PAUSE_MS))
        await this.refresh().catch(() => undefined)
        if (!this.smiAvailable) return
      }
    }
    await Promise.race([tries(), limit])
    over = true
    clearTimeout(timer)
    if (this.numbered) return
    this.orderOff = true
    if (this.order && this.smiAvailable) console.warn("The GPUs could not be read at the start; they keep nvidia-smi's numbers until the app is restarted.")
  }

  private async doRefresh(): Promise<HardwareSnapshot> {
    if (!this.smiAvailable) this.lastReadOk = false
    const rows = this.smiAvailable ? await this.queryGpus() : []
    const ordered = rows && this.smiAvailable && this.order && !this.orderOff ? await this.order.number(rows) : null
    // Given up on while this reading was being numbered: too late.
    const read = this.orderOff ? null : ordered
    // The saved order could not be read: not a first reading yet (it is tried again).
    if (rows && this.smiAvailable && (read || !this.order)) this.numbered = true
    // A reading that cannot be numbered after one that was: like a failed run.
    const odd = !!this.order && !this.orderOff && this.numbered && !read
    if (odd) this.lastReadOk = false
    const total = totalmem()
    // A failed run keeps the previous GPUs, which are numbered already, and the order llama.cpp gets with them.
    const gpus = read?.gpus ?? (rows && !(odd && this.smiAvailable) ? asListed(rows) : this.latest.gpus)
    // In one step: the numbers shown and the ones llama.cpp uses always come from the same reading.
    this.latest = { gpus, ramUsedBytes: total - freemem(), ramTotalBytes: total, at: Date.now() }
    if (read) setCudaOrder(read.visibleDevices)
    this.onUpdate(this.latest)
    return this.latest
  }

  /** Null when nvidia-smi failed. */
  private queryGpus(): Promise<GpuRow[] | null> {
    return new Promise((resolve) => {
      execFile(
        'nvidia-smi',
        ['--query-gpu=index,name,memory.used,memory.total,utilization.gpu,uuid', '--format=csv,noheader,nounits'],
        { windowsHide: true, timeout: 5000 },
        (err, stdout) => {
          if (err) {
            if ((err as NodeJS.ErrnoException).code === 'ENOENT') this.smiAvailable = false
            this.lastReadOk = false
            resolve(null)
            return
          }
          this.lastReadOk = true
          resolve(parseNvidiaSmi(stdout))
        }
      )
    })
  }
}
