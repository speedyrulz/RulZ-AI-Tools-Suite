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
