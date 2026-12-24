// The hidden check window's one door. Every page visit (check_page, saved checks, practice grading, and a picture for the
// phone) uses the same browser storage and the same request filter, and clears both when it ends. A picture beside a check
// would take the other's filter away, so the two never run at once, and the agent's check always goes first.
import type { PageReport, PageTarget } from '../agent/pageCheck'
import type { checkPageInWindow, CheckPageOptions } from './pageWindow'

type CheckPage = typeof checkPageInWindow

/** A refusal of the gate's own: a plain sentence for the owner. */
export class PageBusy extends Error {}

export const CHECK_BUSY = 'The agent is checking a page right now. Try again in a moment.'
export const SHOT_BUSY = 'A picture is already being taken.'

export interface PageGate {
  /** checkPageInWindow for the agent: stops a picture in progress, waits until it is fully cleared away, then runs as always. */
  check: CheckPage
  /** A picture for the phone: refused while a check or another picture runs, and dropped when a check starts meanwhile. */
  shot: (target: PageTarget, waitMs: number, opts: CheckPageOptions) => Promise<PageReport>
}

export function createPageGate(run: CheckPage): PageGate {
  /** Checks running or waiting for a picture to clear away. Also one its caller no longer waits for: its window is still there. */
  let checks = 0
  let picture: { stop: AbortController; gone: Promise<void> } | null = null
  return {
    check: async (target, waitMs, signal, actions, opts) => {
      checks++
      try {
        // Pressing Stop meanwhile does not cut this short: `run` then ends at once by itself. Clearing away takes a few seconds at most.
        if (picture) {
          picture.stop.abort()
          await picture.gone
        }
        return await run(target, waitMs, signal, actions, opts)
      } finally {
        checks--
      }
    },
    shot: async (target, waitMs, opts) => {
      if (checks > 0) throw new PageBusy(CHECK_BUSY)
      if (picture) throw new PageBusy(SHOT_BUSY)
      // Taken before anything is waited for, so a second request sees it.
      const stop = new AbortController()
      let clearedAway!: () => void
      picture = { stop, gone: new Promise<void>((resolve) => (clearedAway = resolve)) }
      try {
        const report = await run(target, waitMs, stop.signal, [], opts)
        if (stop.signal.aborted) throw new PageBusy(CHECK_BUSY)
        return report
      } catch (e) {
        throw stop.signal.aborted ? new PageBusy(CHECK_BUSY) : e
      } finally {
        picture = null
        clearedAway()
      }
    }
  }
}
