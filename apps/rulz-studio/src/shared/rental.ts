// The rented vast.ai card: the types the window may see. Nothing in here ever holds a key, a token or an ssh address.

/** Every instance Studio rents carries a label that starts with this; it is how a lost rent request is found again. */
export const RENTAL_LABEL_PREFIX = 'rulz-studio-'

// ---------- Offers ----------

/** The cards Studio rents, by the exact names vast.ai uses. The 8 GB version of the 5060 Ti is left out by its memory. */
export const RENTAL_GPUS = ['RTX 5060 Ti', 'RTX 5070 Ti', 'RTX 5080', 'RTX 5090'] as const
export type RentalGpu = (typeof RENTAL_GPUS)[number]

/** What every offer must have; the window shows these, it cannot change them. */
export const RENTAL_MIN_VRAM_MIB = 15.5 * 1024
/** vast.ai counts a GB of memory as 1000 MB. */
export const RENTAL_MIN_RAM_MB = 60_000
export const RENTAL_MIN_CUDA = 13.2

export const RENTAL_OFFER_SORTS = ['price', 'value', 'reliability', 'down'] as const
/** `value` is DLPerf per $/hour. */
export type RentalOfferSort = (typeof RENTAL_OFFER_SORTS)[number]

export interface RentalOfferFilter {
  /** Disk to rent, GB. It is part of the hourly price. */
  diskGb: number
  /** Which cards; empty = all of RENTAL_GPUS. */
  gpus: RentalGpu[]
  maxDollarsPerHour: number | null
  /** 0..1 */
  minReliability: number
  minInetDownMbps: number
  /** Which offers vast.ai puts first: it returns at most 64 of the matches, a different selection on every search. */
  sort: RentalOfferSort
}

export const DEFAULT_RENTAL_OFFER_FILTER: RentalOfferFilter = {
  diskGb: 130,
  gpus: [],
  maxDollarsPerHour: 1,
  minReliability: 0.98,
  minInetDownMbps: 500,
  sort: 'price'
}

export interface RentalOffer {
  id: number
  /** The physical computer; 0 = not reported. */
  machineId: number
  hostId: number | null
  gpuName: string
  gpuRamMiB: number
  /** CPU cores this rental gets, not those of the whole machine. */
  cpuCores: number
  /** Memory this rental can count on, in vast.ai's MB: the machine's memory times its share of the machine. */
  ramMB: number
  /** Memory of the whole machine, in vast.ai's MB. */
  hostRamMB: number
  /** While running, including the disk size asked for. */
  dollarsPerHour: number
  /** What the disk costs per hour, also while the instance is stopped; null = not reported. */
  storageDollarsPerHour: number | null
  /** vast.ai's deep learning speed score; null = not reported. */
  dlperf: number | null
  /** 0..1 */
  reliability: number
  inetDownMbps: number
  inetUpMbps: number
  /** Price of a GB the rental downloads / uploads, on top of the hourly price; null = not reported. */
  downloadPerGb: number | null
  uploadPerGb: number | null
  cudaVersion: number
  geolocation: string
  /** Longest the host rents it out, in days; null = not reported. */
  maxDays: number | null
  /** The machine is on the favorites list (set by the search). */
  favorite?: boolean
}

/** Result of an offer search: the offers to show, and the ones hidden because their machine is on the ignored list. */
export interface RentalOfferSearch {
  offers: RentalOffer[]
  hidden: RentalOffer[]
  /** Set when the machine list could not be read (it then hides and pins nothing); shown once. */
  ignoreError: string | null
}

// ---------- Ignored and favorite machines (docs/vast-ignore-contract.md) ----------

/** One entry of the ignored-machines list shared by all RulZ apps. */
export interface IgnoredMachine {
  machineId: number
  /** ISO 8601 UTC. */
  added: string
  note: string
  /** Catalog id of the app that added it; '' = unknown. */
  app: string
  gpu: string
  hostId: number | null
}

/** A favorite; `dph` is the total $/hour seen when it was starred, null = not recorded. */
export interface FavoriteMachine extends IgnoredMachine {
  dph: number | null
}

export interface MachineLists {
  ignored: IgnoredMachine[]
  favorites: FavoriteMachine[]
  error: string | null
}

export interface MarkMachineRequest {
  machineId: number
  note: string
  gpu: string
  hostId: number | null
  /** Favorites only; null = not known. */
  dph: number | null
}

// ---------- Keys ----------

/** Whether a key is set. The window never gets the key itself, nor where it was found. */
export interface RentalSecretsState {
  vastKeySet: boolean
  hfTokenSet: boolean
}

// ---------- The rental (one at a time) ----------

/**
 * renting: the request is being sent. settling: it got no clear answer, the account is searched for the label.
 * unresolved: ten minutes of searching found nothing; the user looks on vast.ai, then checks again or dismisses it.
 * starting: vast.ai boots it. installing / downloading: the setup runs. ready: ComfyUI answered on it (it stays `ready`
 * while the connection is down for a moment: see `connected`). ending: a stop or destroy was sent and vast.ai does not
 * confirm it yet; it still bills. stopped: its disk still bills.
 */
export const RENTAL_PHASES = ['renting', 'settling', 'unresolved', 'starting', 'installing', 'downloading', 'ready', 'ending', 'stopped'] as const
export type RentalPhase = (typeof RENTAL_PHASES)[number]

/** One recipe and variant the rental gets the model files of. */
export interface RentalChoice {
  recipeId: string
  variantId: string
}

/** What can be rendered on a rental, for the rent form. */
export interface RentalChoiceInfo extends RentalChoice {
  label: string
  /** Bytes of its files, shared ones included. */
  bytes: number
  /** Its files as `<folder>/<name>`, so the page can count a shared file once. */
  files: { key: string; bytes: number; gated: boolean }[]
  /** Set when a rental cannot get one of its files; a sentence for the user. */
  unavailable: string | null
}

export interface RentalLimits {
  /** Hours from now until it stops itself whatever runs. */
  hours: number
  /** Dollars it may cost from now on, download fees and disk included. An estimate: vast.ai's invoice counts. */
  dollars: number
}
export const DEFAULT_RENTAL_LIMITS: RentalLimits = { hours: 4, dollars: 5 }
export const RENTAL_MAX_HOURS = 24
export const RENTAL_MAX_DOLLARS = 100
/** Without an answer to "the work is done", it is ended after this long. */
export const RENTAL_ASK_MINUTES = 30

export interface RentalEstimate {
  /** Disk to rent for this choice, GB. */
  diskGb: number
  downloadBytes: number
  /** What the downloads cost at this offer; null = the offer does not say. */
  downloadDollars: number | null
  /** Boot, install and downloads, minutes: a rough guess from measured runs and the offer's speed. */
  setupMinutes: number
  /** One hour of rendering, setup and downloads included. */
  firstHourDollars: number
  /** When the limits would stop it, hours from now: the smaller of the hours and what the dollars buy. */
  stopsAfterHours: number
}

export interface RentRequest {
  offerId: number
  /** The price on the page when the user said yes; a higher one now is refused. */
  shownDollarsPerHour: number
  filter: RentalOfferFilter
  choices: RentalChoice[]
  limits: RentalLimits
}

/**
 * Why a rental was stopped (or is being ended). user: Stop or Destroy was chosen. hours / dollars: that limit was reached;
 * limit: a limit was reached and which is not known (a rental that was found again). idle: it stopped while RulZ Render
 * was not connected for so long that it stops itself; somebody on vast.ai may have been first. no-answer: nobody answered the question after the work. unknown: anything
 * else, stopped on vast.ai's site for example.
 */
export const RENTAL_STOP_REASONS = ['user', 'hours', 'dollars', 'limit', 'idle', 'no-answer', 'unknown'] as const
export type RentalStopReason = (typeof RENTAL_STOP_REASONS)[number]

/** "The work is done. What now?" */
export interface RentalAsk {
  /** Epoch ms. */
  since: number
  /** Epoch ms: without an answer it is ended then, as `action` says. */
  actsAt: number
  /** destroy only when every result is on this PC and checked; else stop, which keeps its disk (and bills for it). */
  action: 'destroy' | 'stop'
  /** Results that are not safely on this PC. */
  missing: number
}

export interface RentalView {
  /** Also the server id: `rental:<label>`. */
  label: string
  /** null until vast.ai gave it a number. */
  instanceId: number | null
  machineId: number
  gpuName: string
  geolocation: string
  phase: RentalPhase
  /** The tunnel is up and ComfyUI on the rental answers. */
  connected: boolean
  /** What goes on now, for the progress bar; bytes are null when the step has none. */
  step: { text: string; bytesDone: number | null; bytesTotal: number | null } | null
  /** A sentence for the user; null = no problem. */
  error: string | null
  /** The setup failed and can be tried again. */
  canRetry: boolean
  /** ssh refused a changed host key: offer Forget host key. */
  hostKeyChanged: boolean
  choices: RentalChoice[]
  /** Now: the running price, or only the disk while it is stopped. */
  dollarsPerHour: number
  runningDollarsPerHour: number
  storageDollarsPerHour: number | null
  /** Estimated cost since it was rented; vast.ai's invoice counts. */
  spentDollars: number
  /** Epoch ms. */
  rentedAt: number
  limits: RentalLimits
  /** Epoch ms when it stops itself; null while it does not run. */
  stopsAt: number | null
  /** The rental confirmed that it can stop itself. */
  selfStopArmed: boolean
  ask: RentalAsk | null
  /** Set while phase is `ending`. */
  endAction: 'stop' | 'destroy' | null
  /** vast.ai no longer has it, and Studio did not destroy it: there is nothing left to start. Phase is `stopped`. */
  gone?: true
  /** A setup failed and nothing has tried it again yet. A connection that is down for a moment is not this. */
  setupFailed?: true
  /** Set while stopped or ending, when known: notes written by an older version of RulZ Render have none. */
  stopReason?: RentalStopReason
}

export interface RentalState {
  keys: RentalSecretsState
  /** This PC's ssh key: `onAccount` is null while not checked. */
  ssh: { available: boolean; onAccount: boolean | null; error: string | null }
  /** vast.ai credit in dollars; null = not known. */
  credit: number | null
  rental: RentalView | null
  /** A sentence that belongs to no rental: notes about one that could not be read, or how the last one ended. */
  notice?: string | null
}

/** Window only: none of these is open to the phone. Calls that change something resolve with the new state. */
export interface RentalApi {
  state(): Promise<RentalState>
  /** '' removes the saved key. */
  setVastKey(key: string): Promise<RentalState>
  setHfToken(token: string): Promise<RentalState>
  /** Puts this PC's public key on the vast.ai account. */
  addSshKey(): Promise<RentalState>
  choices(): Promise<RentalChoiceInfo[]>
  /** The filter's diskGb is replaced by what the choices need. */
  searchOffers(filter: RentalOfferFilter, choices: RentalChoice[]): Promise<RentalOfferSearch>
  estimate(offer: RentalOffer, choices: RentalChoice[], limits: RentalLimits): Promise<RentalEstimate>
  rent(req: RentRequest): Promise<RentalState>
  /** phase settling / unresolved: look for the label now, or forget it once the user checked vast.ai. */
  checkRent(): Promise<RentalState>
  dismissRent(): Promise<RentalState>
  /** Adds models to a rental that is ready. */
  addChoices(choices: RentalChoice[]): Promise<RentalState>
  retrySetup(): Promise<RentalState>
  forgetHostKey(): Promise<RentalState>
  /** A stopped rental, with new limits from now. */
  start(limits: RentalLimits): Promise<RentalState>
  /** `force`: also while jobs are open on it (they fail with "run on my card"). */
  stop(force: boolean): Promise<RentalState>
  /** `label` is what the user confirmed; a different rental is never destroyed. */
  destroy(label: string, force: boolean): Promise<RentalState>
  /** Answer to the ask: one more hour. Moves the limits when they would end it sooner. */
  keepOneHour(): Promise<RentalState>
  setLimits(limits: RentalLimits): Promise<RentalState>
  /** The last lines of its log, secrets taken out. */
  log(): Promise<string[]>
  machines(): Promise<MachineLists>
  ignoreMachine(req: MarkMachineRequest): Promise<MachineLists>
  unignoreMachine(machineId: number): Promise<MachineLists>
  favoriteMachine(req: MarkMachineRequest): Promise<MachineLists>
  unfavoriteMachine(machineId: number): Promise<MachineLists>
}
