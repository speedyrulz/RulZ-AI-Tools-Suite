import { exists, machineText, openNote, perDayText, type RentalNote } from '@shared/flow/rentals'
import type { Notice } from './flowNotices'

// Rented machines that a workflow left behind, because the PC went off or the runner was ended: at the start of the launcher
// a runner is started that only ends them, and the user is told which machine it is and what it costs per day. Such a runner
// never rents (`--ends-only`, docs/workflow-runner.md). What could not be ended is tried again every half hour until it is,
// and sooner while vast.ai cannot be reached.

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
  /** There is something that a runner can end: of an interrupted one, a machine that its own step does not work on. */
  toEnd: boolean
  /** The last time vast.ai could not be reached. */
  offline: boolean
  /** Another one once the user asked something of the workflow, so that one that is cut off again is looked after again. */
  mark: string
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
  soonMs?: number
}

const EVERY_MS = 30 * 60_000
/** The first try again after vast.ai could not be reached; each one after that waits twice as long, up to EVERY_MS. */
const SOON_MS = 2 * 60_000
/** The start of the launcher has other things to do first. */
const FIRST_MS = 10_000

/** `how`: a runner ends it now, one tried it, or none can be started for the reason given. */
export function leftNotice(l: LeftRental, how: 'now' | 'tried' | { no: string }): Notice {
  const what = l.notes
    .filter(openNote)
    .map((n) => (exists(n.rental) ? `The ${machineText(n.rental)} on vast.ai is not ended, ${perDayText(n.rental, n.price)}.` : `It is not known whether vast.ai rented a machine with the label ${n.rental.label}.`))
  const interrupted = l.state === 'interrupted'
  const then =
    l.state === 'broken' ? 'The files of the workflow are damaged: end it on the Rentals page.'
    : interrupted && !l.toEnd ? 'Resume, stop or close the workflow.'
    : how === 'now' ? (interrupted ? 'What nobody works on is being ended now. Resume, stop or close the workflow.' : 'It is being ended now.')
    : how === 'tried' ? `Ending it failed. The launcher tries again until it is ended.${interrupted ? ' You can also resume, stop or close the workflow.' : ''} Open Workflows, or the Rentals page.`
    : `It cannot be ended now: ${how.no} The launcher tries again every half hour.`
  if (!what.length) return { title: `${l.name} may have a rented machine`, body: ['It cannot be read from its files.', then].join(' ') }
  return { title: `${l.name} has a rented machine`, body: [...what, then].join(' ') }
}

export class RentalTender {
  private timer: ReturnType<typeof setTimeout> | null = null
  private over = false
  private busy = false
  private readonly told = new Set<string>()
  /** Interrupted workflows with nothing to end that were looked at, each with its mark. */
  private readonly once = new Map<string, string>()
  /** How long the next try waits after vast.ai could not be reached; null when it was not that. */
  private soon: number | null = null

  constructor(private readonly d: TenderDeps) {}

  start(): void {
    if (this.timer || this.over) return
    this.again(this.d.firstMs ?? FIRST_MS)
  }

  private again(ms: number): void {
    this.timer = setTimeout(() => void this.tick().finally(() => void (this.over || this.again(this.soon ?? this.d.everyMs ?? EVERY_MS))), ms)
    this.timer.unref?.()
  }

  dispose(): void {
    this.over = true
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
  }

  private tell(l: LeftRental, how: Parameters<typeof leftNotice>[1]): void {
    const key = [l.folder, l.state, l.mark, typeof how === 'string' ? how : 'no', ...l.notes.filter(openNote).map((n) => `${n.rental.key} ${n.rental.state}`)].join('|')
    if (this.told.has(key)) return
    this.told.add(key)
    this.d.notify(leftNotice(l, how))
  }

  async tick(): Promise<void> {
    if (this.busy) return
    this.busy = true
    let offline = false
    try {
      for (const l of await this.d.left()) {
        if (this.over) return
        // (told first where nothing is ended: that notice waits for nothing)
        if (!l.toEnd) this.tell(l, 'now')
        if (l.state === 'broken') continue
        // (its machine stays with its job: looked at once, so that the user finds what vast.ai says of it)
        if (!l.toEnd && this.once.get(l.folder) === l.mark) continue
        const no = await this.d.tend(l.folder)
        if (l.toEnd) this.tell(l, no ? { no } : 'now')
        if (no) {
          this.d.log?.(`Rented machines of ${l.name}: ${no}`)
          continue
        }
        await this.d.idle(l.folder)
        // (only what is there now says whether it is ended: that a runner was started does not)
        const still = (await this.d.left()).find((x) => x.folder === l.folder)
        if (still && !still.toEnd) this.once.set(still.folder, still.mark)
        if (!still?.toEnd) continue
        this.tell(still, 'tried')
        offline ||= still.offline
      }
      const every = this.d.everyMs ?? EVERY_MS
      this.soon = offline ? Math.min(every, this.soon === null ? (this.d.soonMs ?? SOON_MS) : this.soon * 2) : null
    } catch (e) {
      this.d.log?.(`Rented machines: ${String(e)}`)
    } finally {
      this.busy = false
    }
  }
}
