// After a job on vast.ai: is a rental of that app still billed and doing nothing? Two looks at the account, at least ten
// minutes apart, and one notification with an entry behind the bell. The pending checks live in the news file
// (jobNews.ts), so a restart goes on where it was.
//
// The rules this file keeps:
// - It only reads and tells. Nothing is stopped, destroyed or changed on vast.ai.
// - vast.ai is read only while a check is due, the money warning is on and a read by itself is allowed (the reader
//   says so). Otherwise the check waits until it expires.
// - A check is ended and saved before anything is shown, so nothing is told twice.
// - A GPU load that was not reported never counts as quiet, and a price that was not reported is never shown as $0.
// - Everything outside is given to the constructor; nothing here imports Electron.
import { appNameOf, jobAppOn, type JobNewsItem, type JobNoticeSettings } from '@shared/jobNews'
import { duration, IDLE_UTIL, moneyWarningOn, type RentalView } from '@shared/rentals'
import type { BilledCheck } from './jobNews'
import type { Timers } from './vastApi'

/** From the end of one look to the next. */
export const CHECK_LOOK_MS = 60_000
/** The first read is this long after the job ended, the second this long after the first. */
export const CHECK_WAIT_MS = 10 * 60_000
/** After a read or a save that failed. */
export const CHECK_RETRY_MS = 5 * 60_000

export interface CheckSource {
  checks(): BilledCheck[]
  updateCheck(app: string, endedAt: number, seen: { firstAt: number; quiet: number[] }): Promise<boolean>
  finishCheck(app: string, endedAt: number, item: JobNewsItem | null): Promise<boolean>
}

/** What is asked of Rentals (rentals.ts). */
export interface RentalsReader {
  mayReadNow(): boolean
  freshList(): Promise<RentalView[] | null>
  keyMark(): number
  isDestroying(id: number): boolean
  idleNamed(id: number): boolean
  claimIdle(ids: number[]): () => void
}

export interface BilledNote {
  title: string
  body: string
}

export interface StillBilledDeps {
  /** Epoch ms. */
  now(): number
  timers: Timers
  source: CheckSource
  rentals: RentalsReader
  settings(): JobNoticeSettings & { warnVastMoney?: boolean; warnIdleRentals?: boolean }
  notify(note: BilledNote): void
}

/** "$0.80 per hour", "at least $0.80 per hour" when a price is missing, or "price not reported". */
function priceText(rentals: readonly RentalView[]): { text: string; total: number | null } {
  const known = rentals.flatMap((r) => (r.dollarsPerHour === null ? [] : [r.dollarsPerHour]))
  if (!known.length) return { text: 'price not reported', total: null }
  const sum = known.reduce((a, b) => a + b, 0)
  const all = known.length === rentals.length
  const together = rentals.length > 1 ? ' together' : ''
  return { text: `${all ? '' : 'at least '}$${sum.toFixed(2)} per hour${together}`, total: all ? sum : null }
}

/** The notification and the bell entry for the rentals of one app that are still billed. */
export function billedNews(check: Pick<BilledCheck, 'app' | 'endedAt'>, rentals: readonly RentalView[], now: number): { note: BilledNote; item: JobNewsItem } {
  const price = priceText(rentals)
  const name = appNameOf(check.app)
  const one = rentals.length === 1
  const minutes = Math.max(0, Math.floor((now - check.endedAt) / 60_000))
  const ago = minutes < 60 ? `${minutes} minutes` : duration(now - check.endedAt)
  const who = one ? `A rental of ${name} is` : `${rentals.length} rentals of ${name} are`
  return {
    note: { title: 'Still billed on vast.ai', body: `${who} still billed, ${price.text}. Its job ended ${ago} ago.` },
    item: {
      id: `billed:${check.app}:${check.endedAt}`,
      kind: 'billed',
      dollarsPerHour: price.total,
      app: check.app,
      key: null,
      result: 'ended',
      title: `${one ? '1 rental' : `${rentals.length} rentals`}, ${price.text}`,
      where: 'vast',
      at: now,
      seconds: null,
      done: null,
      failed: null,
      read: false
    }
  }
}

export class StillBilled {
  private timer: unknown = null
  private started = false
  private disposed = false
  private looking = false
  /** No read before this time: the last one (or the save after it) failed. */
  private retryAt = 0

  constructor(private readonly deps: StillBilledDeps) {}

  /** Starts looking once a minute. */
  start(): void {
    if (this.started || this.disposed) return
    this.started = true
    this.arm()
  }

  dispose(): void {
    this.disposed = true
    if (this.timer !== null) this.deps.timers.clear(this.timer)
    this.timer = null
  }

  private arm(): void {
    if (this.disposed) return
    this.timer = this.deps.timers.set(() => {
      void this.look().finally(() => this.arm())
    }, CHECK_LOOK_MS)
    // The next look alone must not keep the process running.
    ;(this.timer as { unref?(): void } | null)?.unref?.()
  }

  private allowed(): boolean {
    return !this.disposed && moneyWarningOn(this.deps.settings()) && this.deps.rentals.mayReadNow()
  }

  private due(c: BilledCheck): boolean {
    return this.deps.now() - (c.firstAt ?? c.endedAt) >= CHECK_WAIT_MS
  }

  /** One look: reads vast.ai once when a check is due, for all of them. A look under way is not joined. Never throws. */
  async look(): Promise<void> {
    if (this.looking || !this.allowed() || this.deps.now() < this.retryAt) return
    const due = this.deps.source.checks().filter((c) => this.due(c))
    if (!due.length) return
    this.looking = true
    try {
      const list = await this.deps.rentals.freshList()
      if (list === null) return this.later()
      const key = this.deps.rentals.keyMark()
      for (const check of due) {
        // (the setting, the tray or the key may have changed meanwhile)
        if (!this.allowed() || key !== this.deps.rentals.keyMark()) return
        await this.settle(check, list, key)
      }
    } catch {
      this.later()
    } finally {
      this.looking = false
    }
  }

  private later(): void {
    this.retryAt = this.deps.now() + CHECK_RETRY_MS
  }

  private quiet(r: RentalView, check: BilledCheck): boolean {
    return (
      r.app === check.app &&
      r.billing &&
      r.status === 'running' &&
      r.gpuUtil !== null &&
      r.gpuUtil < IDLE_UTIL &&
      r.startedAt !== null &&
      r.startedAt <= check.endedAt &&
      !this.deps.rentals.isDestroying(r.id)
    )
  }

  private async settle(check: BilledCheck, list: RentalView[], key: number): Promise<void> {
    const { source, rentals } = this.deps
    const found = list.filter((r) => this.quiet(r, check) && !rentals.idleNamed(r.id) && (check.firstAt === null || check.quiet.includes(r.id)))
    if (!found.length) {
      if (!(await source.finishCheck(check.app, check.endedAt, null))) this.later()
      return
    }
    if (check.firstAt === null) {
      const saved = await source.updateCheck(check.app, check.endedAt, { firstAt: this.deps.now(), quiet: found.map((r) => r.id) })
      // (not saved, or replaced by a newer job: in the first case this keeps a failing disk from causing a read a minute)
      if (!saved) this.later()
      return
    }
    const { note, item } = billedNews(check, found, this.deps.now())
    // Claimed before the save, so a reading that comes during it does not name them as idle.
    const release = rentals.claimIdle(found.map((r) => r.id))
    const listed = jobAppOn(this.deps.settings(), check.app) ? item : null
    if (!(await source.finishCheck(check.app, check.endedAt, listed))) {
      release()
      this.later()
      return
    }
    if (this.disposed || key !== rentals.keyMark()) return
    try {
      this.deps.notify(note)
    } catch {
      // Windows shows none: the list behind the bell still says it.
    }
  }
}
