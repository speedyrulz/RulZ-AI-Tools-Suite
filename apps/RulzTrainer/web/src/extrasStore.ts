// What the Compare extras keep outside their components (phase 4, release 4d), so closing a dialog does not lose what
// matters:
//  - the key of a press whose outcome is not known (a lost reply, "still on its way", a 502 "may have started"), per
//    kind of press, so the next press of the same body repeats the key instead of starting a second run, scoring or
//    upload (as 4c's testStore does for tests);
//  - the averaging job and the scoring being followed, so a panel opened again shows them.
// Module-level on purpose: it lives as long as the page does. A Hugging Face token is NEVER kept here, nor in any other
// store or storage: it lives in the upload dialog's own state and goes with the dialog.
import { randomKey } from './testsModel'

/** Like 4c's StartAttempt, but it remembers the key of EVERY body whose outcome is not known (up to `max`), so pressing
 *  A (lost reply), then B (started), then A again repeats A's own key. A key is dropped only by a clear answer. */
export class KeptAttempts {
  private kept = new Map<string, string>()
  private cur: { sig: string; key: string } | null = null
  constructor(private gen: () => string, private max = 50) {}
  begin(sig: string): string {
    const key = this.kept.get(sig) ?? this.gen()
    this.cur = { sig, key }
    return key
  }
  settle(outcome: 'lost' | 'busy' | 'unknown' | string): void {
    const c = this.cur
    if (!c) return
    if (outcome === 'lost' || outcome === 'busy' || outcome === 'unknown') {
      this.kept.delete(c.sig)
      this.kept.set(c.sig, c.key)
      while (this.kept.size > this.max) this.kept.delete(this.kept.keys().next().value as string)
    } else this.kept.delete(c.sig)
    this.cur = null
  }
  holds(sig: string): boolean { return this.kept.has(sig) }
  reset(): void { this.kept.clear(); this.cur = null }
}

export const soupRunAttempt = new KeptAttempts(randomKey)
export const scoreAttempt = new KeptAttempts(randomKey)
export const uploadAttempt = new KeptAttempts(randomKey)

interface Followed { job: string | null; score: string | null; upload: Map<string, string> }
const followed: Followed = { job: null, score: null, upload: new Map() }

export const followedJob = (): string | null => followed.job
export const followJob = (id: string | null): void => { followed.job = id }
export const followedScore = (): string | null => followed.score
export const followScore = (id: string | null): void => { followed.score = id }
/** The upload job of a run, so the dialog can be closed and opened again (the job id only, never the token). */
export const uploadJobOf = (run: string): string | null => followed.upload.get(run) ?? null
export const setUploadJob = (run: string, id: string | null): void => { if (id) followed.upload.set(run, id); else followed.upload.delete(run) }

/** For the tests. */
export function resetExtrasStore(): void {
  soupRunAttempt.reset()
  scoreAttempt.reset()
  uploadAttempt.reset()
  followed.job = null
  followed.score = null
  followed.upload.clear()
}
