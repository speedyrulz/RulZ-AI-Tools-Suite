import { exists, machineText, openNote, perDayText, type RentalNote } from '@shared/flow/rentals'
import type { Notice } from './flowNotices'

// Rented machines that a workflow left behind, because the PC went off or the runner was ended: at the start of the launcher
// a runner is started that only ends them, and the user is told which machine it is and what it costs per day. Such a runner
// never rents (`--ends-only`, docs/workflow-runner.md). What could not be ended is tried again every half hour.

/** A workflow that has a rented machine while no runner works on it. */
export interface LeftRental {
  folder: string
  name: string
  notes: RentalNote[]
  /**
   * `left`: nobody works on it, so it can be ended. `interrupted`: the workflow was cut off, and its own job may be on the
   * machine: only Resume, Stop or Close know what to do with that. `broken`: its files are damaged, so nothing can be done.
   */
  state: 'left' | 'interrupted' | 'broken'
}

export interface TenderDeps {
  left(): Promise<LeftRental[]>
  /** Starts a runner that only ends rentals; null when it was started, else why not. */
  tend(folder: string): Promise<string | null>
  /** Nobody works on the workflow any more, or never did. */
  idle(folder: string): Promise<void>
  notify(n: Notice): void
  log?(line: string): void
  firstMs?: number
  everyMs?: number
}

const EVERY_MS = 30 * 60_000
/** The start of the launcher has other things to do first. */
const FIRST_MS = 10_000

/** `how`: a runner ends it now, one tried it, or none can be started for the reason given. */
export function leftNotice(l: LeftRental, how: 'now' | 'tried' | { no: string }): Notice {
  const what = l.notes
    .filter(openNote)
    .map((n) => (exists(n.rental) ? `The ${machineText(n.rental)} on vast.ai is not ended, ${perDayText(n.rental, n.price)}.` : `It is not known whether vast.ai rented a machine with the label ${n.rental.label}.`))
  const then =
    l.state === 'broken' ? 'The files of the workflow are damaged: end it on the Rentals page.'
    : l.state === 'interrupted' ? 'Resume, stop or close the workflow.'
    : how === 'now' ? 'It is being ended now.'
    : how === 'tried' ? 'Open Workflows, or the Rentals page.'
    : `It cannot be ended now: ${how.no} The launcher tries again every half hour.`
  if (!what.length) return { title: `${l.name} may have a rented machine`, body: ['It cannot be read from its files.', then].join(' ') }
  return { title: `${l.name} has a rented machine`, body: [...what, then].join(' ') }
}

export class RentalTender {
  private timer: ReturnType<typeof setTimeout> | null = null
  private over = false
  private busy = false
  private readonly told = new Set<string>()
  private readonly once = new Set<string>()

  constructor(private readonly d: TenderDeps) {}

  start(): void {
    if (this.timer || this.over) return
    this.again(this.d.firstMs ?? FIRST_MS)
  }

  private again(ms: number): void {
    this.timer = setTimeout(() => void this.tick().finally(() => void (this.over || this.again(this.d.everyMs ?? EVERY_MS))), ms)
    this.timer.unref?.()
  }

  dispose(): void {
    this.over = true
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
  }

  private tell(l: LeftRental, how: Parameters<typeof leftNotice>[1]): void {
    const key = [l.folder, l.state, typeof how === 'string' ? how : 'no', ...l.notes.filter(openNote).map((n) => `${n.rental.key} ${n.rental.state}`)].join('|')
    if (this.told.has(key)) return
    this.told.add(key)
    this.d.notify(leftNotice(l, how))
  }

  async tick(): Promise<void> {
    if (this.busy) return
    this.busy = true
    try {
      for (const l of await this.d.left()) {
        if (this.over) return
        // (told first where nothing is ended: that notice waits for nothing)
        if (l.state !== 'left') this.tell(l, 'now')
        if (l.state === 'broken') continue
        // (its machine stays with its job: looked at once, so that the user finds what vast.ai says of it)
        if (l.state === 'interrupted' && this.once.has(l.folder)) continue
        const no = await this.d.tend(l.folder)
        if (l.state === 'left') this.tell(l, no ? { no } : 'now')
        if (no) {
          this.d.log?.(`Rented machines of ${l.name}: ${no}`)
          continue
        }
        if (l.state === 'interrupted') this.once.add(l.folder)
        else this.once.delete(l.folder)
        await this.d.idle(l.folder)
        const still = (await this.d.left()).find((x) => x.folder === l.folder)
        if (still?.state === 'left') this.tell(still, 'tried')
      }
    } catch (e) {
      this.d.log?.(`Rented machines: ${String(e)}`)
    } finally {
      this.busy = false
    }
  }
}
