// The Fleet's background jobs (a report, a download) looked at until they end.
import { ApiError } from './api'
import { fleetCalls } from './fleetQueueModel'
import { toast } from './toast'

/** The report is made in the background: look at its job until it ends, then say how it went. */
export function watchReport(job: string, sleep: (ms: number) => Promise<void> = (ms) => new Promise((r) => setTimeout(r, ms))): Promise<void> {
  const look = async (left: number): Promise<void> => {
    try {
      const j = await fleetCalls.job(job)
      if (j.state === 'done') return void toast(j.message || 'The run report was made.')
      if (j.state === 'failed') return void toast(j.message || 'The report could not be made.', 'error')
    } catch (e) {
      return void toast(e instanceof ApiError ? e.message : 'The report job could not be read.', 'error')
    }
    if (left <= 0) return void toast('The report is still being made. Look in the run folder in a minute.')
    await sleep(2000)
    return look(left - 1)
  }
  return look(90)
}
