// The Rentals page: what the main process tells the window about the instances on the vast.ai account. Never a key, an
// instance's environment (it can hold tokens), an ssh address or a raw vast.ai answer.

/** Which RulZ app's label an instance carries (a label says who named it, not who rented it). */
export type RentalApp = 'rulz-trainer' | 'music-trainer' | 'training-captioner' | 'llm-suite' | 'model-merger' | 'quantization-optimizer'

/** The labels the apps give, exactly as each app makes them (the catalog id on the right). */
const LABELS: Array<[RegExp, RentalApp]> = [
  [/^rulz-trainer-[0-9a-f]{8}$/, 'rulz-trainer'],
  [/^rulz-music-[0-9a-f]{8}$/, 'music-trainer'],
  [/^rulz-cap-[0-9a-f]{10}$/, 'training-captioner'],
  [/^rulz-llm-[0-9a-f]{8}$/, 'llm-suite'],
  // (first: the Model Merger's labels also fit the Optimizer's form)
  [/^mqo-rmm-[A-Za-z0-9._-]{1,64}-[0-9a-f]{8}$/, 'model-merger'],
  [/^mqo-[A-Za-z0-9._-]{1,40}-[0-9a-f]{8}$/, 'quantization-optimizer']
]

export function rentalApp(label: string): RentalApp | null {
  return LABELS.find(([re]) => re.test(label))?.[1] ?? null
}

/** The apps that write job notes and whose rentals can be told by their label: only these are checked after a job. */
export function checkedAfterJob(app: string): boolean {
  return app === 'rulz-trainer' || app === 'music-trainer' || app === 'training-captioner' || app === 'model-merger'
}

export interface RentalView {
  id: number
  /** 0 = vast.ai did not say. */
  machineId: number
  label: string
  app: RentalApp | null
  /** vast.ai's actual_status in lower case (running, loading, exited, offline...), or 'unknown'. */
  status: string
  /** Billed at the full price now (running, or on its way to it); false = only its disk is billed. */
  billing: boolean
  gpuName: string
  numGpus: number
  /** The full price per hour, disk included; what is billed per hour while `billing`. null = not reported (never shown as $0). */
  dollarsPerHour: number | null
  /** What the disk costs per hour (billed also while stopped); null = not reported. */
  storagePerHour: number | null
  /** Epoch ms; null = not reported. */
  startedAt: number | null
  /** Price x time since the start: an upper bound, as time spent stopped bills only the disk. Without traffic. */
  costUpTo: number | null
  /** 0 to 100; null = not reported (then it never counts as idle). */
  gpuUtil: number | null
  /** Epoch ms since when every reading was under the idle limit, once that lasted long enough; null = no warning. */
  idleSince: number | null
  /** The machine's mark in the shared machine lists. */
  mark: 'favorite' | 'ignored' | null
}

export type RentalsProblem =
  /** No vast.ai key on this PC: nothing was asked. */
  | 'no-key'
  /** vast.ai refused the key. */
  | 'auth'
  /** vast.ai could not be reached, or its answer could not be read. */
  | 'unreachable'

export interface RentalsState {
  /** Goes up with every state: the window ignores an older one that arrives late. */
  seq: number
  /** The last complete list (kept while `problem` is 'unreachable'); null = none read yet. */
  rentals: RentalView[] | null
  /** Epoch ms of that list; null = none. */
  at: number | null
  loading: boolean
  problem: RentalsProblem | null
  /** One plain sentence for `problem`; never a raw answer. */
  message: string | null
  /** The account's credit in dollars, read after the list; null = not known (never shown as $0). */
  credit: number | null
  /** Epoch ms of that reading; null = none. */
  creditAt: number | null
  /** Why the favorite / ignored lists could not be read; null = fine. */
  listError: string | null
  /** Ids a Destroy is under way for. */
  destroying: number[]
  /** The newest Destroy outcome since the launcher started, so it is not lost with the dialog; null = none. */
  lastDestroy: DestroyOutcome | null
}

export interface DestroyOutcome {
  id: number
  /** The label, or '' when it had none. */
  label: string
  result: DestroyResult
  /** Epoch ms. */
  at: number
}

export interface DestroyAsk {
  /** Single use, for this instance as it is now; expires at `expiresAt` (epoch ms). */
  confirmId: string
  expiresAt: number
  /** Read again from vast.ai just now. */
  rental: RentalView
}

export type DestroyResult =
  /** A complete list read afterwards no longer has it. */
  | { outcome: 'destroyed'; message: string }
  /** Nothing was sent, or vast.ai said no: the instance is still there and still billed. */
  | { outcome: 'refused'; message: string }
  /** Not proven gone (sent, or vast.ai's answers do not settle it): check vast.ai. Never sent again without a new confirm. */
  | { outcome: 'unclear'; message: string }

export type RentalsAnswer<T> = { ok: true; value: T } | { ok: false; message: string }

export const VAST_INSTANCES_URL = 'https://cloud.vast.ai/instances/'
/** An instance counts as idle after this long with every reading under IDLE_UTIL percent. */
export const IDLE_MS = 30 * 60_000
export const IDLE_UTIL = 5

/** The money warnings: their own setting, else as the idle warning, so turning that off brings no background checks back. */
export function moneyWarningOn(settings: { warnVastMoney?: boolean; warnIdleRentals?: boolean }): boolean {
  return settings.warnVastMoney ?? settings.warnIdleRentals !== false
}

// ---------- how long the credit lasts ----------

/** The credit counts as low under this many hours. */
export const LOW_CREDIT_HOURS = 2
/** A warning that was given is given again only after the time left was back at this many hours. */
export const LOW_CREDIT_CLEAR_HOURS = 3

export interface CreditLeft {
  /** What is billed per hour, as far as the prices are reported. */
  perHour: number
  /** How many billed prices were not reported (then `perHour` is too low and `hours` is an upper bound). */
  unknownPrices: number
  /** null = nothing is billed, or no price is known. */
  hours: number | null
  low: boolean
}

type Billed = Pick<RentalView, 'billing' | 'dollarsPerHour' | 'storagePerHour'>

/** Whether anything costs money now. A price that was not reported counts as billed: it is not known to be free. */
export function somethingBilled(rentals: readonly Billed[]): boolean {
  return rentals.some((r) => r.billing || r.storagePerHour !== 0)
}

export function creditLeft(credit: number, rentals: readonly Billed[]): CreditLeft {
  let perHour = 0
  let unknownPrices = 0
  for (const r of rentals) {
    // (the full price has the disk in it)
    const price = r.billing ? r.dollarsPerHour : r.storagePerHour
    if (price === null) unknownPrices++
    else perHour += price
  }
  const hours = !somethingBilled(rentals) ? null : credit <= 0 ? 0 : perHour > 0 ? credit / perHour : null
  return { perHour, unknownPrices, hours, low: hours !== null && hours < LOW_CREDIT_HOURS }
}

/** "5 min", "2 h 10 min", "3 d 4 h". Never negative, never rounded up. */
export function duration(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 60_000))
  if (total < 1) return 'less than a minute'
  if (total < 60) return `${total} min`
  const hours = Math.floor(total / 60)
  if (hours < 24) {
    const m = total % 60
    return m ? `${hours} h ${m} min` : `${hours} h`
  }
  const days = Math.floor(hours / 24)
  const h = hours % 24
  return h ? `${days} d ${h} h` : `${days} d`
}

/** "about 1 h 20 min", "at most 12 days" (when some price is not reported) or "less than a minute". */
export function timeLeft(hours: number, unknownPrices: number): string {
  if (hours * 60 < 1) return 'less than a minute'
  const time = hours >= 48 ? `${Math.floor(hours / 24)} days` : duration(hours * 3_600_000)
  return `${unknownPrices ? 'at most' : 'about'} ${time}`
}

/** The sentence of the low-credit warning, on the page and in the notification. */
export function lowCreditLine(left: CreditLeft): string {
  return left.hours === 0 ? 'Your vast.ai credit is used up' : `Your vast.ai credit lasts ${timeLeft(left.hours ?? 0, left.unknownPrices)}`
}

export const LOW_CREDIT_ADVICE = 'Add credit on vast.ai, or destroy instances you no longer need.'
