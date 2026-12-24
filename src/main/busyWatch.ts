// Keeps Windows from going to sleep by itself while a browser app reports a job, and says what each app is working on.
// The apps answer GET /_rulz/status with {busy, what}; the answer does not name the app, and busy:false does not prove
// the app is idle (some runs are not reported). No Electron here: what it needs from the PC is handed in.
import { statusPageAnswers, type StatusAnswer } from '@shared/running'
import type { AppWork } from '@shared/types'
import type { Timers } from './vastApi'

/** How often the ports are asked. */
export const BUSY_EVERY_MS = 30_000

/**
 * How long a port that was busy is still believed busy while it gives no readable answer: a heavy job can block the
 * app's web server, and one slow answer must never let the PC sleep.
 */
export const BUSY_SILENT_MS = 10 * 60_000

/** How many refused connections in a row mean the app is gone. */
const REFUSALS = 2

/** What asking a port gave: the page's answer, nothing listening there, or no answer in time. */
export type WorkAnswer = StatusAnswer | 'refused' | 'silent'

/** A port to ask. Only a confirmed one is known to be that app's, so only its answer is shown on the app. */
export interface BusyTarget {
  id: string
  port: number
  confirmed: boolean
}

export interface BusyWatchDeps {
  targets(): Promise<BusyTarget[]>
  ask(port: number): Promise<WorkAnswer>
  /** Keeps the PC awake, or lets it sleep again. */
  awake: { set(on: boolean): void }
  /** The setting is on and this is a real run. */
  enabled(): boolean
  visible(): boolean
  emit(id: string, work: AppWork | null): void
  log(line: string): void
  now(): number
  timers: Timers
}

/** A port that reported a job: what has been heard from it since. */
interface Hold {
  refused: number
  silentSince: number | null
}

/** A good answer that came from the look at the running apps. */
interface Seen {
  at: number
  work: AppWork
}

/** 200 with a JSON object that says whether it is busy. */
function good(answer: WorkAnswer): answer is StatusAnswer {
  return typeof answer !== 'string' && statusPageAnswers(answer) && answer.busyKnown
}

function workOf(answer: WorkAnswer): AppWork | null {
  if (answer === 'refused') return null
  if (!good(answer)) return { state: 'unknown' }
  return answer.busy === null ? { state: 'none' } : { state: 'busy', what: answer.busy }
}

const RANK = { busy: 3, none: 2, unknown: 1 }

/** Of several ports of one app: busy wins, then none, then unknown. */
function best(a: AppWork | null, b: AppWork | null): AppWork | null {
  if (!a) return b
  if (!b) return a
  return RANK[b.state] > RANK[a.state] ? b : a
}

export class BusyWatch {
  /** Kept per port, not per app: the answer does not say which app it is. */
  private holds = new Map<number, Hold>()
  private observed = new Map<number, Seen>()
  /** The apps something was said about that has not been taken back. */
  private shown = new Set<string>()
  /** The apps `observe` said something about since the look in progress began: newer than what that look knew. */
  private told = new Set<string>()
  private held = false
  private started = false
  private disposed = false
  private cycling = false
  private again = false
  private run: Promise<void> | null = null
  private timer: unknown = null

  constructor(private readonly d: BusyWatchDeps) {}

  start(): void {
    if (this.started || this.disposed) return
    this.started = true
    this.kick()
  }

  /** Looks now; while a look is in progress, once more after it. */
  kick(): void {
    if (!this.started || this.disposed) return
    if (this.cycling) {
      this.again = true
      return
    }
    void this.cycle()
  }

  private async cycle(): Promise<void> {
    this.cycling = true
    this.clearTimer()
    do {
      this.again = false
      await this.tick().catch((e) => this.d.log(`looking for running jobs failed: ${e instanceof Error ? e.message : String(e)}`))
    } while (this.again && !this.disposed)
    this.cycling = false
    if (this.disposed) return
    this.timer = this.d.timers.set(() => {
      this.timer = null
      this.kick()
    }, BUSY_EVERY_MS)
    ;(this.timer as { unref?: () => void } | null)?.unref?.()
  }

  private clearTimer(): void {
    if (this.timer !== null) this.d.timers.clear(this.timer)
    this.timer = null
  }

  /** One look. Never two at once. */
  tick(): Promise<void> {
    if (this.run) return this.run
    const run: Promise<void> = this.look().finally(() => {
      if (this.run === run) this.run = null
    })
    this.run = run
    return run
  }

  private async look(): Promise<void> {
    if (this.disposed) return
    if (!this.d.enabled()) {
      this.holds.clear()
      this.apply()
      if (!this.d.visible()) return
    }
    this.told.clear()
    // A list that can't be had says nothing about the apps: the held ports are still asked.
    const targets = await this.d.targets().catch(() => null)
    if (this.disposed) return
    const startedAt = this.d.now()
    /** By port: the app it is confirmed to be, or null. */
    const ports = new Map<number, string | null>()
    for (const t of targets ?? []) if (!ports.get(t.port)) ports.set(t.port, t.confirmed ? t.id : null)
    for (const port of this.holds.keys()) if (!ports.has(port)) ports.set(port, null)
    const results = new Map<string, AppWork | null>()
    await Promise.all(
      [...ports].map(async ([port, id]) => {
        let seen = this.observed.get(port)
        let work: AppWork | null
        if (seen && startedAt - seen.at < BUSY_EVERY_MS) {
          work = seen.work
        } else {
          const answer = await this.d.ask(port).catch((): WorkAnswer => 'silent')
          if (this.disposed) return
          // The look at the running apps may have had a newer answer meanwhile.
          seen = this.observed.get(port)
          if (seen && seen.at > startedAt) {
            work = seen.work
          } else {
            this.hear(port, answer)
            work = workOf(answer)
          }
        }
        if (id) results.set(id, best(results.get(id) ?? null, work))
      })
    )
    if (this.disposed) return
    this.apply()
    if (!targets) return
    for (const [id, work] of results) this.say(id, work)
    // An app with no confirmed port any more: what was said about it is taken back, once.
    for (const id of [...this.shown]) if (!results.has(id) && !this.told.has(id)) this.say(id, null)
  }

  /** What the look at the running apps read from a port it knows to be the app's. Anything but a good answer is ignored. */
  observe(id: string, port: number, answer: StatusAnswer | null): void {
    if (this.disposed || !answer || !good(answer)) return
    const work = workOf(answer)!
    this.observed.set(port, { at: this.d.now(), work })
    if (!this.d.enabled()) this.holds.clear()
    this.hear(port, answer)
    this.apply()
    this.told.add(id)
    this.say(id, work)
  }

  /** What an answer does to the port's hold. */
  private hear(port: number, answer: WorkAnswer): void {
    const hold = this.holds.get(port)
    if (good(answer)) {
      if (answer.busy !== null && this.d.enabled()) this.holds.set(port, { refused: 0, silentSince: null })
      else this.holds.delete(port)
      return
    }
    if (!hold) return
    if (answer === 'refused') {
      if (++hold.refused >= REFUSALS) this.holds.delete(port)
      return
    }
    hold.refused = 0
    hold.silentSince ??= this.d.now()
    if (this.d.now() - hold.silentSince >= BUSY_SILENT_MS) {
      this.holds.delete(port)
      this.d.log(`port ${port} has not said whether it is busy for 10 minutes: it no longer keeps the PC awake`)
    }
  }

  private apply(): void {
    const on = this.holds.size > 0
    if (on === this.held) return
    this.d.awake.set(on)
    this.held = on
  }

  private say(id: string, work: AppWork | null): void {
    if (!work && !this.shown.has(id)) return
    if (work) this.shown.add(id)
    else this.shown.delete(id)
    this.d.emit(id, work)
  }

  dispose(): void {
    this.disposed = true
    this.clearTimer()
    this.holds.clear()
    this.observed.clear()
    this.held = false
    this.d.awake.set(false)
  }
}
