import type { JobState } from '@shared/types'

/** How one app of a queue ended. `refused`: its job never started, with the reason. */
export type QueueResult = { id: string; name: string } & (
  | { end: 'done' | 'failed' | 'cancelled' }
  | { end: 'refused'; error: unknown }
)

export interface QueueSteps {
  /** The next app to do, asked again before each one, so an app that became ready meanwhile is still taken. */
  next(tried: ReadonlySet<string>): { id: string; name: string } | null
  /** Starts the app's job; throws when it is refused. */
  start(id: string): Promise<void>
  /** The final phase of the job just started. */
  wait(id: string): Promise<JobState['phase']>
  /** Told right after each app, before the next one starts. */
  onResult?(result: QueueResult): void
}

/**
 * Does apps one at a time: several setup programs running at once tend to get in each other's way. Each app is tried
 * once, even if it fails and is still offered. A failure does not stop the rest; cancelling one does.
 */
export async function runQueue(steps: QueueSteps): Promise<QueueResult[]> {
  const tried = new Set<string>()
  const results: QueueResult[] = []
  const add = (result: QueueResult): void => {
    results.push(result)
    steps.onResult?.(result)
  }
  for (;;) {
    const app = steps.next(tried)
    // (an app given twice would go round for ever)
    if (!app || tried.has(app.id)) return results
    const { id, name } = app
    tried.add(id)
    try {
      await steps.start(id)
    } catch (error) {
      add({ id, name, end: 'refused', error })
      continue
    }
    const phase = await steps.wait(id)
    add({ id, name, end: phase === 'done' || phase === 'cancelled' ? phase : 'failed' })
    if (phase === 'cancelled') return results
  }
}
