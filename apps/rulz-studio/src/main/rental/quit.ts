// The question when Studio is closed while a rental runs: it goes on costing money, so closing says so and offers to end
// it. No Electron imports, so tests can run it.
import type { RentalService } from './contract'

export interface QuitQuestion {
  message: string
  detail: string
  buttons: string[]
  /** Index of the button for Enter, and for Esc. */
  defaultId: number
  cancelId: number
}

export type QuitChoice = 'leave' | 'stop' | 'destroy' | 'cancel'
const CHOICES: QuitChoice[] = ['leave', 'stop', 'destroy', 'cancel']

const timeOf = (ms: number): string => new Date(ms).toLocaleString('en-US', { weekday: 'short', hour: 'numeric', minute: '2-digit' })

export function quitQuestion(info: NonNullable<ReturnType<RentalService['quitInfo']>>): QuitQuestion {
  const jobs = info.openJobs
  const limit =
    info.stopsAt !== null && info.selfStopArmed
      ? `It stops itself on ${timeOf(info.stopsAt)} at the latest, and sooner when nothing has run on it for 30 minutes.`
      : 'It has not confirmed that it can stop itself, so without RulZ Render it may go on costing money until you end it.'
  return {
    message: `Your rental is still running and costs $${info.dollarsPerHour.toFixed(2)} per hour.`,
    detail: [
      `Leave it running: ${limit}${jobs > 0 ? ' Pictures it finishes meanwhile are fetched when you open RulZ Render again, as long as it still runs then.' : ''}`,
      `Stop it: ${jobs > 0 ? `${jobs === 1 ? 'the job that is' : `the ${jobs} jobs that are`} still open on it will fail, and ` : ''}its disk goes on costing a little until you destroy it.`,
      'Destroy it: it costs nothing any more. This is refused while jobs are open or results are missing.'
    ].join('\n\n'),
    buttons: ['Leave it running', 'Stop it and quit', 'Destroy it and quit', 'Cancel'],
    defaultId: 3,
    cancelId: 3
  }
}

/** Asks, and does what was chosen. True: Studio may close. A failed stop or destroy is shown, and Studio stays open. */
export async function askBeforeQuit(
  rental: Pick<RentalService, 'quitInfo' | 'stop' | 'destroy'>,
  ask: (q: QuitQuestion) => Promise<number>,
  fail: (sentence: string) => Promise<unknown>
): Promise<boolean> {
  const info = rental.quitInfo()
  if (!info) return true
  const choice = CHOICES[await ask(quitQuestion(info))] ?? 'cancel'
  if (choice === 'cancel') return false
  try {
    if (choice === 'stop') await rental.stop(true)
    if (choice === 'destroy') await rental.destroy(info.label, false)
    return true
  } catch (e) {
    await fail(e instanceof Error ? e.message : String(e))
    return false
  }
}
