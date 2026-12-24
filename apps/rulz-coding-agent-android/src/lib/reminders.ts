// "Remind me again": a waiting notification sounds again 5 and 15 minutes after it was posted, if the question is still
// open and the notification still there. Only the timing is here: what is known of the computer, the sound and the clock
// come in from outside, so it can be tested without a phone.
//
// Everything is judged by the clock when a reminder comes due or can go at last, never by which timer fired: Android can
// freeze the app, the phone can be away from the computer, or the owner can have the app open. What was missed meanwhile
// becomes one sound.

/** When a waiting notification sounds again, after it was posted. */
export const REMIND_AFTER_MS: readonly number[] = [5 * 60_000, 15 * 60_000]
/** At least this long between two reminders, also when the first one came late. */
export const REMIND_GAP_MS = 10 * 60_000
/** A press on the notification was being sent just then: looked at again after this (its end looks again too). */
export const REMIND_RETRY_MS = 10_000

/**
 * What is known of a prompt now. `waiting`: still open, and a sound is right. `hold`: not now (not connected or not read
 * yet, on screen with the app open, or a button press on it is being sent): `check` is called when that changes.
 * `gone`: answered, replaced, or its computer was forgotten.
 */
export type ReminderLook = 'waiting' | 'hold' | 'gone'

export interface ReminderDeps {
  now: () => number
  setTimer: (fn: () => void, ms: number) => unknown
  clearTimer: (timer: unknown) => void
  look: (computerId: string, promptId: string) => ReminderLook
  /** Makes sure the connection really works, so an answer given elsewhere has arrived before `look` is asked again. */
  confirm: (computerId: string) => Promise<unknown>
  /**
   * Sounds the notification again, if `still()` holds right before. `held`: not now. `gone`: the owner swiped it away or
   * tapped it, so it stays away.
   */
  sound: (r: { computerId: string; promptId: string; id: number }, still: () => boolean) => Promise<'sounded' | 'held' | 'gone'>
}

interface Entry {
  computerId: string
  /** The notification's id. */
  id: number
  promptId: string
  postedAt: number
  /** Reminders used up: sounded, or missed and made up for by a later one. */
  used: number
  lastAt: number | null
  /** When the owner last had to do with it without answering (see attended): it is left alone for a while. */
  attendedAt: number | null
  timer: unknown
  /** A sound is on its way. */
  busy: boolean
  /** The prompt is gone, or its notification is: nothing sounds until it is posted again. */
  over: boolean
}

export class Reminders {
  /** One per computer, like its waiting notification. Kept once it is done with, so the same prompt never gets more than its share. */
  private readonly entries = new Map<string, Entry>()

  constructor(private readonly deps: ReminderDeps) {}

  /** A waiting notification was posted (it sounded). The same prompt posted again keeps what it used up. */
  posted(computerId: string, promptId: string, id: number): void {
    const old = this.entries.get(computerId)
    if (old) this.stopTimer(old)
    const same = old?.promptId === promptId ? old : null
    this.entries.set(computerId, { computerId, id, promptId, postedAt: this.deps.now(), used: same?.used ?? 0, lastAt: same?.lastAt ?? null, attendedAt: null, timer: null, busy: false, over: false })
    this.check(computerId)
  }

  /** Something about the computer changed (its state was read, the app was opened or left, a press ended): looks again. */
  check(computerId: string): void {
    const e = this.entries.get(computerId)
    if (!e || e.busy || e.over || e.used >= REMIND_AFTER_MS.length) return
    this.stopTimer(e)
    const look = this.deps.look(computerId, e.promptId)
    if (look === 'gone') {
      // Not used up: an answer that couldn't be sent brings the same prompt back, and it is posted again.
      e.over = true
      return
    }
    const wait = this.dueIn(e)
    if (wait > 0) e.timer = this.deps.setTimer(() => this.fire(e), wait)
    // Held back: whatever ends that calls check.
    else if (look === 'waiting') void this.remind(e)
  }

  /**
   * The owner was just there and didn't answer: a button press ended (the reason it failed stays readable for a while), or
   * they went on to another computer with the app open. No reminder for the next minutes.
   */
  attended(computerId: string): void {
    const e = this.entries.get(computerId)
    if (e) e.attendedAt = this.deps.now()
    this.check(computerId)
  }

  /** Reminders were turned off: none for any prompt notified until now, also after they are turned on again. */
  stopAll(): void {
    for (const e of this.entries.values()) this.finish(e)
  }

  /** A forgotten computer. */
  forget(computerId: string): void {
    const e = this.entries.get(computerId)
    if (e) this.finish(e)
    this.entries.delete(computerId)
  }

  private dueIn(e: Entry): number {
    const now = this.deps.now()
    // The phone's clock was set back: counted from now, rather than waiting for the old time to come round again.
    if (e.postedAt > now) e.postedAt = now
    if (e.lastAt !== null && e.lastAt > now) e.lastAt = now
    if (e.attendedAt !== null && e.attendedAt > now) e.attendedAt = now
    return Math.max(e.postedAt + REMIND_AFTER_MS[e.used], e.lastAt === null ? 0 : e.lastAt + REMIND_GAP_MS, e.attendedAt === null ? 0 : e.attendedAt + REMIND_AFTER_MS[0]) - now
  }

  private async remind(e: Entry): Promise<void> {
    const current = (): boolean => this.entries.get(e.computerId) === e && !e.over
    const still = (): boolean => current() && this.deps.look(e.computerId, e.promptId) === 'waiting'
    e.busy = true
    let r: 'sounded' | 'held' | 'gone' = 'held'
    try {
      await this.deps.confirm(e.computerId).catch(() => undefined)
      if (still()) r = await this.deps.sound(e, still)
    } catch {
      r = 'gone'
    }
    e.busy = false
    if (!current()) return
    if (r === 'gone') return this.finish(e)
    if (r === 'sounded') {
      const now = this.deps.now()
      // One sound for all that came due by now.
      e.used = Math.max(e.used + 1, REMIND_AFTER_MS.filter((d) => now - e.postedAt >= d).length)
      e.lastAt = now
    } else if (still()) {
      // Native held it, and nothing here knows why yet: not at once again.
      e.timer = this.deps.setTimer(() => this.fire(e), REMIND_RETRY_MS)
      return
    }
    this.check(e.computerId)
  }

  private fire(e: Entry): void {
    e.timer = null
    if (this.entries.get(e.computerId) === e) this.check(e.computerId)
  }

  /** No more reminders for this prompt, also when it is posted again. */
  private finish(e: Entry): void {
    this.stopTimer(e)
    e.over = true
    e.used = REMIND_AFTER_MS.length
  }

  private stopTimer(e: Entry): void {
    if (e.timer !== null) this.deps.clearTimer(e.timer)
    e.timer = null
  }
}
