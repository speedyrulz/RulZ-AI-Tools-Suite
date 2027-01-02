// The one rented card: renting it, finding it again after a lost answer or a crash, setting it up, keeping its limits,
// sending files to it, and ending it. The rent, intent, adopt and destroy rules are those of LLM Suite's
// apps/rulz-llm-suite/src/main/remote/rentals.ts (last changed in f74a3056), written for a single rental.
//
// How it runs: one tick every 5 seconds looks at what is due and starts named jobs; a job of the same name never runs
// twice at once. What the user asks for (and what the limits and the ask do) goes through one line, one after the other.
// Two rules stand above everything else: never a second rent while one may exist, and an answer that fails says nothing.
import {
  DEFAULT_RENTAL_LIMITS,
  RENTAL_ASK_MINUTES,
  RENTAL_MAX_DOLLARS,
  RENTAL_MAX_HOURS,
  type MachineLists,
  type MarkMachineRequest,
  type RentalChoice,
  type RentalChoiceInfo,
  type RentalEstimate,
  type RentalLimits,
  type RentalOffer,
  type RentalOfferFilter,
  type RentalOfferSearch,
  type RentalSecretsState,
  type RentalState,
  type RentalStopReason,
  type RentalView,
  type RentRequest
} from '@shared/rental'
import type { Recipe, ServerConfig } from '@shared/types'
import { RENTAL_SERVER_PREFIX, isRentalServerId, type RentalDeps, type RentalFileRef, type RentalFiles, type RentalJobs, type RentalService } from './contract'
import {
  betweenAnswers,
  estimateRental,
  feeDollars,
  HOUR,
  hourlyRate,
  INSTALL_BYTES,
  MINUTE,
  PRICE_RISE_REFUSE,
  PRICE_RISE_REPORT,
  rentalDiskGb,
  stopTime,
  timeDollars,
  type Billing
} from './cost'
import { HfLinkError, signedLink, type HfFetch } from './hfLinks'
import { LoraSender, remoteName, type LoraUpload } from './loras'
import { filesFor, fileUrl, recipeFileRefs, type Manifest, type ManifestFile } from './manifest'
import { PROBLEM_KINDS, RentalFile, type LimitsSet, type ProblemKind, type RentalRecord } from './rentalFile'
import type { Secrets } from './secrets'
import {
  downloadScript,
  installScript,
  installSteps,
  parseLaunchResult,
  parseStatus,
  setupStatusScript,
  startComfyScript,
  type DownloadItem,
  type FileStatus,
  type InstallStep
} from './setupScript'
import { SshError, type RentalDirectory, type RentalInfo, type ScriptRunner, type SshKeyInfo, type SshProcess, type SshRoute, type TunnelSsh, type TunnelState } from './ssh'
import { cleanOfferFilter, VastApiError, type VastApiClient, type VastInstanceDetail } from './vastApi'
import { armScript, isRentalLabel, KEEP_LINE, keepaliveLoopScript, newRentalLabel, onstartScript, parseArm, parseProbe, probeScript, WORK_LINE } from './watchdog'

const SECOND = 1000
export const TICK_MS = 5 * SECOND
const POLL_FAST_MS = 10 * SECOND
const POLL_MS = 30 * SECOND
const POLL_STOPPED_MS = 60 * SECOND
const CREDIT_EVERY_MS = 10 * MINUTE
/** Seconds after a lost rent answer at which the account is searched for the label. */
const CHECK_OFFSETS = [5, 15, 30, 60, 120, 180, 240, 300, 360, 420, 480, 540, 600]
/** An unresolved rent is looked for again now and then: it may still exist, and then it bills. */
const UNRESOLVED_EVERY_MS = 10 * MINUTE
const LOST_EVERY_MS = MINUTE
const BOOT_LIMIT_MS = 10 * MINUTE
/** A new contract can be missing from vast.ai's answers for a moment. */
const NEW_CONTRACT_MS = 2 * MINUTE
const MISSES_FOR_GONE = 2
/** How long it must be missing from vast.ai's answers: one that is called gone is not looked after any more. */
const GONE_AFTER_MS = 5 * MINUTE
/** Nothing new is sent so shortly before the limit: its result would be lost with the stop. */
const LAST_JOBS_MS = 2 * MINUTE
const STOP_AGAIN_MS = 2 * MINUTE
const DESTROY_AGAIN_MS = 10 * MINUTE
/** A stop and start this close together is a status that flapped, not a new start by somebody. */
const FLAP_MS = 10 * MINUTE
const CONTACT_EVERY_MS = 5 * MINUTE
const SSH_RETRY_MS = 10 * SECOND
const TUNNEL_DOWN_LOOK_MS = 30 * SECOND
const ARM_RETRY_MS = 30 * SECOND
const ARM_LIMIT_MS = 10 * MINUTE
const KEEP_EVERY_MS = 30 * SECOND
const END_RETRY_MS = 30 * SECOND
const COMFY_PROBE_MS = 15 * SECOND
const COMFY_RETRY_MS = MINUTE
const COMFY_LIMIT_MS = 5 * MINUTE
const DOWNLOAD_PAUSE_MS = 5 * MINUTE
/** The rental stops itself after this long without Studio and without work. */
export const IDLE_MINUTES = 30
/** A download that brings nothing for this long does not keep the rental: curl alone can wait for more than an hour. */
const DOWNLOAD_STALLED_MS = 15 * MINUTE
/** A file that is fetched again and again, such as one with a wrong checksum, is work only for so many times its size. */
const FETCHES_THAT_COUNT = 3
/** Less than this share of a file is no progress yet: a trickle would keep the rental until its limit. */
const STEP_THAT_COUNTS = 0.01
/** Downloads that bring nothing for this long end the jobs that wait for them: they would keep the rental until its limit. */
const DOWNLOAD_HOPELESS_MS = 30 * MINUTE
/** Two looks at the rental further apart than this say nothing about the time between them: the PC slept, or ssh was gone. */
const LOOKS_APART_MS = MINUTE
/** A rental that runs but cannot be reached for this long ends its jobs: they would keep it until its limit. */
const DOWN_MS = 30 * MINUTE
/** vast.ai has said so this recently that the rental runs; without that it may be this PC that has no internet. */
const VAST_FRESH_MS = 2 * MINUTE
/** An upload got further this recently: the rental can be reached. */
const UPLOAD_MOVES_MS = 5 * MINUTE
/** A connection that holds for less than this is no return: each short one would give it the whole time again. */
const BACK_MS = 2 * MINUTE
const ASK_AFTER_WORK_MS = 2 * MINUTE
const ASK_WITHOUT_WORK_MS = 15 * MINUTE
const ASK_AFTER_FAILURE_MS = 15 * MINUTE
const ASK_MS = RENTAL_ASK_MINUTES * MINUTE
/** No tick for this long: the PC slept. */
const SLEPT_MS = 5 * MINUTE
/** A stop time closer than this is as good as none. */
const LEAST_TIME_MS = 2 * MINUTE
const SAVE_EVERY_MS = MINUTE
const DISPOSE_MS = 2500
const MAX_LOG_LINES = 300
/** How long an offer that vast.ai would not rent is not shown again. */
const REFUSED_FOR_MS = 30 * 60_000
const MAX_OFFERS = 2000
const KEEP_FREE_BYTES = 3e9

/** The ssh side; SshRunner fits. */
export interface RentalSsh extends ScriptRunner, TunnelSsh {
  open(rentalId: number, script: string): SshProcess
  forgetHostKey(rentalId: number): void
}

/** RentalTunnel fits. */
export interface TunnelLike {
  start(): void
  stop(): void
  current(): TunnelState
  onState(fn: (s: TunnelState) => void): () => void
}

/** Both return what ends them. */
export interface RentalTimers {
  every(ms: number, fn: () => void): () => void
  after(ms: number, fn: () => void): () => void
}

export interface RentalServiceDeps {
  /** Studio's user data folder: rental.json goes there. */
  userDataDir: string
  api: VastApiClient
  secrets: Secrets
  /** This PC's public key. */
  sshKey: () => SshKeyInfo | Promise<SshKeyInfo>
  /** Makes the ssh side; it asks the directory it is given for the rental's address. */
  ssh: (directory: RentalDirectory) => RentalSsh
  /** A tunnel to ComfyUI on the rental that comes back by itself; the port is the one to take again when it is free. */
  tunnel: (ssh: RentalSsh, rentalId: number, port: number | null) => TunnelLike
  upload: (u: LoraUpload & { ssh: RentalSsh; rentalId: number }) => Promise<{ size: number; sha256: string }>
  /** Node's fetch; see hfLinks.ts. */
  hfFetch: HfFetch
  /** Whether ComfyUI answers /system_stats at this address. */
  comfyProbe: (url: string) => Promise<boolean>
  machines: {
    read(): Promise<MachineLists>
    ignore(req: MarkMachineRequest): Promise<MachineLists>
    unignore(machineId: number): Promise<MachineLists>
    favorite(req: MarkMachineRequest): Promise<MachineLists>
    unfavorite(machineId: number): Promise<MachineLists>
  }
  recipes: () => readonly Recipe[]
  manifest: Manifest
  /** The text of constraints.txt. */
  constraints: string
  now?: () => number
  timers?: RentalTimers
  newLabel?: () => string
}

const realTimers: RentalTimers = {
  every: (ms, fn) => {
    const t = setInterval(fn, ms)
    return () => clearInterval(t)
  },
  after: (ms, fn) => {
    const t = setTimeout(fn, ms)
    return () => clearTimeout(t)
  }
}

/** What is known only while Studio runs and the rental is up; a new one after every stop, start and changed host key. */
interface Link {
  abort: AbortController
  /** Studio's folder on the rental; null until ssh answered. */
  root: string | null
  /** When ssh first answered. */
  sshSince: number | null
  contactAt: number
  nextSshAt: number
  /** The rental's clock minus this PC's, seconds. */
  clockAhead: number
  nextArmAt: number
  armWhy: string
  keep: SshProcess | null
  keepAt: number
  nextKeepAt: number
  tunnel: TunnelLike | null
  tunnelDownAt: number
  connected: boolean
  comfySince: number | null
  comfyUp: boolean
  nextComfyAt: number
  comfyFails: number
  nextProbeAt: number
  probeFails: number
  /** What the last look at the setup said about each file, by `<folder>/<name>`. */
  files: Map<string, FileStatus>
  installed: boolean
  stepName: string
  installs: number
  downloads: number
  downloading: boolean
  filesDone: number
  nextDownloadAt: number
  downloadWhy: string
  /** When a download last brought something new, or was asked for. */
  movedAt: number
  /** What arrived of each file so far, with everything that was fetched again, and how much of it was counted as progress. */
  fetched: Map<string, { got: number; counted: number }>
  /** How long the looks at the rental, once it was ready, saw nothing new of the files that are still to come. */
  stalledMs: number
  lookedAt: number
  /** Why a file got no link, by file. */
  noLink: Map<string, string>
  /** Files that were asked for at least once. One that waits for a running worker to end was not tried yet. */
  tried: Set<string>
  /** Files that began again, with what was there before, until more of them arrives. */
  again: Map<string, number>
  diskFree: number | null
}

const newLink = (): Link => ({
  abort: new AbortController(),
  root: null,
  sshSince: null,
  contactAt: 0,
  nextSshAt: 0,
  clockAhead: 0,
  nextArmAt: 0,
  armWhy: '',
  keep: null,
  keepAt: 0,
  nextKeepAt: 0,
  tunnel: null,
  tunnelDownAt: 0,
  connected: false,
  comfySince: null,
  comfyUp: false,
  nextComfyAt: 0,
  comfyFails: 0,
  nextProbeAt: 0,
  probeFails: 0,
  files: new Map(),
  installed: false,
  stepName: '',
  installs: 0,
  downloads: 0,
  downloading: false,
  filesDone: -1,
  nextDownloadAt: 0,
  downloadWhy: '',
  movedAt: 0,
  fetched: new Map(),
  stalledMs: 0,
  lookedAt: 0,
  noLink: new Map(),
  tried: new Set(),
  again: new Map(),
  diskFree: null
})

type RecordStart = 'label' | 'instanceId' | 'offerId' | 'machineId' | 'hostId' | 'gpuName' | 'geolocation' | 'diskGb' | 'prices' | 'agreedPrice' | 'phase'

const keyOf = (f: { folder: string; name: string }): string => `${f.folder}/${f.name}`
const money = (n: number): string => `$${n.toFixed(n < 0.1 ? 3 : 2)}`
const gb = (bytes: number): string => `${(bytes / 1e9).toFixed(1)} GB`

/** Text of vast.ai or the rental is data: one line, no control characters, not endless. */
const oneLine = (text: string, max = 500): string =>
  text
    .replace(/[\p{Cc}\p{Zl}\p{Zp}]+/gu, ' ')
    .trim()
    .slice(0, max)

const sameKey = (a: string, b: string): boolean => {
  const x = a.trim().split(/\s+/).slice(0, 2).join(' ')
  return !!x && x === b.trim().split(/\s+/).slice(0, 2).join(' ')
}

const isUp = (status: string): boolean => status === 'running'
const isDown = (status: string): boolean => status === 'exited' || status === 'stopped'
const ON_THE_WAY = ['loading', 'created', 'creating', 'starting', 'scheduling', 'pending', 'connecting', 'rebooting', 'stopping']
/** An answer like "offline" or "unknown" says nothing about the bill: what held before goes on. */
const billingOf = (status: string, before: Billing): Billing => (isUp(status) || ON_THE_WAY.includes(status) ? 'running' : isDown(status) ? 'stopped' : before)

export function cleanLimits(raw: unknown): RentalLimits {
  const { hours, dollars } = (typeof raw === 'object' && raw !== null ? raw : {}) as Record<string, unknown>
  if (typeof hours !== 'number' || !Number.isFinite(hours) || hours < 0.25 || hours > RENTAL_MAX_HOURS) {
    throw new Error(`The hours must be between a quarter of an hour and ${RENTAL_MAX_HOURS}.`)
  }
  if (typeof dollars !== 'number' || !Number.isFinite(dollars) || dollars < 0.1 || dollars > RENTAL_MAX_DOLLARS) {
    throw new Error(`The dollars must be between $0.10 and $${RENTAL_MAX_DOLLARS}.`)
  }
  return { hours, dollars }
}

export class RentalManager implements RentalService, RentalDirectory {
  private readonly file: RentalFile
  private readonly ssh: RentalSsh
  private readonly loras: LoraSender
  private readonly steps: InstallStep[]
  private readonly byKey: Map<string, ManifestFile>
  private readonly listeners = new Set<(s: RentalState) => void>()
  private readonly jobs = new Map<string, Promise<void>>()
  private readonly notes: string[] = []
  /** The offers the user has seen, as vast.ai listed them: the prices a yes was given to. */
  private readonly offers = new Map<number, RentalOffer>()
  /** Offers vast.ai still lists but would not rent, and when: they are left out of a search for a while. */
  private readonly refused = new Map<number, number>()
  private rest: RentalDeps | null = null
  private rec: RentalRecord | null = null
  private link = newLink()
  /** Goes up when a start, stop or destroy was sent: an answer asked for before that is old. */
  private epoch = 0
  /** Another vast.ai key is being tried: what the account shows meanwhile may be somebody else's. */
  private tryingKey = false
  private begun = false
  /** rental.json did not read and the account was not searched yet: there may be a rental. */
  private lost = false
  private notice: string | null = null
  private keys: RentalSecretsState = { vastKeySet: false, hfTokenSet: false }
  private sshState: RentalState['ssh'] = { available: false, onAccount: null, error: null }
  private credit: number | null = null
  private creditAt = 0
  private vastStatus = ''
  /** Since when vast.ai says it runs; null while it does not. */
  private upSince: number | null = null
  /** When vast.ai last said how the rental is. */
  private vastAt = 0
  /** How long the ready rental has been running without an answer from its ComfyUI. */
  private downMs = 0
  /** How long it has answered since. */
  private backMs = 0
  private routes: SshRoute[] = []
  private nextPollAt = 0
  private misses = 0
  private settleFrom = 0
  private settleChecks = 0
  private nextSettleAt = 0
  private nextLostAt = 0
  private nextEndAt = 0
  private lastOpenAt = 0
  /** When vast.ai's answers began to leave the rental out. */
  private missedSince = 0
  /** The port on this PC that leads to the rental's ComfyUI; null until this run of Studio has opened it. */
  private openedPort: number | null = null
  private lastTickAt = 0
  private savedAt = 0
  private dirty = false
  private line: Promise<unknown> = Promise.resolve()
  private jobSeq = 0
  private stopTicking: (() => void) | null = null
  private disposed = false

  constructor(private readonly deps: RentalServiceDeps) {
    this.file = new RentalFile(deps.userDataDir)
    this.steps = installSteps(deps.manifest.pins, deps.constraints)
    this.byKey = new Map(deps.manifest.files.map((f) => [keyOf(f), f]))
    this.ssh = deps.ssh(this)
    this.loras = new LoraSender({
      now: () => this.now(),
      local: async (f) => (this.rest ? this.rest.localLora(f) : null),
      root: () => (this.rec && this.live(this.rec) && this.canSsh(this.rec) ? this.link.root : null),
      upload: (u) => this.deps.upload({ ...u, ssh: this.ssh, rentalId: this.rec?.instanceId ?? 0 }),
      sent: () => this.rec?.loras ?? [],
      remember: (l) => {
        if (!this.rec) return
        this.rec.loras = [...this.rec.loras.filter((x) => x.name !== l.name), l]
        this.rec.downBytes += l.size
        this.save()
      },
      say: (e) => this.say(e),
      note: (l) => this.addNote(l),
      changed: () => this.emit(),
      spawn: (fn) => void this.job(`lora-${++this.jobSeq}`, fn)
    })
  }

  private now(): number {
    return (this.deps.now ?? Date.now)()
  }

  // ---------- jobs, saving, words ----------

  /** Runs in the background under a name; one that still runs is not started again. Never rejects. */
  private job(name: string, fn: () => Promise<void>): Promise<void> {
    const running = this.jobs.get(name)
    if (running) return running
    const p = (async () => fn())()
      .catch((e) => this.addNote(`Something went wrong: ${this.say(e)}`))
      .finally(() => this.jobs.delete(name))
    this.jobs.set(name, p)
    return p
  }

  /** Resolves when no background job runs (except those whose name starts with one of `except`); for tests and closing. */
  async idle(except: readonly string[] = []): Promise<void> {
    for (;;) {
      const open = [...this.jobs].filter(([n]) => !except.some((x) => n.startsWith(x))).map(([, p]) => p)
      if (!open.length) return
      await Promise.all(open)
    }
  }

  /** One after the other, so two of them never act on the same state. */
  private inLine<T>(fn: () => Promise<T>): Promise<T> {
    const run = this.line.then(fn)
    this.line = run.catch(() => undefined)
    return run
  }

  private save(): void {
    this.dirty = true
    void this.job('save', async () => {
      // A file that did not read stays as it is until the account was searched.
      while (this.dirty && !this.lost) {
        this.dirty = false
        try {
          await this.file.save(this.rec)
          this.savedAt = this.now()
        } catch (e) {
          this.dirty = true
          this.addNote(`rental.json could not be saved: ${this.say(e)}`)
          return
        }
      }
    })
  }

  private saveNow(): Promise<void> {
    this.savedAt = this.now()
    return this.file.save(this.rec)
  }

  private say(e: unknown): string {
    return oneLine(this.deps.secrets.scrub(e instanceof Error ? e.message : String(e))) || 'Something went wrong.'
  }

  /** A name or place as a host wrote it: a host can write anything there. */
  private hostText(text: string): string {
    return oneLine(this.deps.secrets.scrub(text), 80)
  }

  /** An error for the user, secrets taken out. */
  private error(e: unknown, before = ''): Error {
    return new Error(`${before}${before ? ' ' : ''}${this.say(e)}`)
  }

  private addNote(line: string): void {
    const t = new Date(this.now()).toLocaleTimeString('en-GB')
    this.notes.push(`${t} ${oneLine(this.deps.secrets.scrub(line))}`)
    if (this.notes.length > MAX_LOG_LINES) this.notes.splice(0, this.notes.length - MAX_LOG_LINES)
  }

  private problem(rec: RentalRecord, kind: ProblemKind, text: string | null): void {
    const t = text === null ? undefined : oneLine(this.deps.secrets.scrub(text), 1000)
    if (rec.problems[kind] === t) return
    if (t === undefined) delete rec.problems[kind]
    else {
      rec.problems[kind] = t
      this.addNote(t)
    }
    this.save()
  }

  // ---------- RentalDirectory (asked by the ssh side) ----------

  info(rentalId: number): RentalInfo | null {
    const rec = this.rec
    if (!rec || rec.instanceId !== rentalId || rec.gone) return null
    return { rentalId, label: 'The rental', running: isUp(this.vastStatus) && this.live(rec), routes: this.routes.map((r) => ({ ...r })) }
  }

  note(_rentalId: number, line: string): void {
    this.addNote(line)
  }

  // ---------- what is where ----------

  /** It runs, or is on its way up. */
  private live(rec: RentalRecord): boolean {
    return ['starting', 'installing', 'downloading', 'ready'].includes(rec.phase)
  }

  private canSsh(rec: RentalRecord): boolean {
    return isUp(this.vastStatus) && !rec.hostKeyChanged && this.routes.length > 0
  }

  private selection(raw: unknown, atLeast: number): { choices: RentalChoice[]; files: ManifestFile[] } {
    const choices: RentalChoice[] = []
    const refs: { folder: string; file: string }[] = []
    for (const c of Array.isArray(raw) ? (raw as Partial<RentalChoice>[]) : []) {
      const recipe = this.deps.recipes().find((r) => r.id === c?.recipeId)
      const variant = recipe?.variants.find((v) => v.id === c?.variantId)
      if (!recipe || !variant) throw new Error('One of the chosen models is not known any more. Choose again.')
      if (choices.some((x) => x.recipeId === recipe.id && x.variantId === variant.id)) continue
      choices.push({ recipeId: recipe.id, variantId: variant.id })
      refs.push(...recipeFileRefs(recipe, variant.id))
    }
    if (choices.length < atLeast) throw new Error('Choose at least one model for the rental.')
    const { files, missing } = filesFor(this.deps.manifest, refs)
    if (missing.length) throw new Error(`A rental cannot get ${missing[0].file}, so this model cannot be chosen.`)
    return { choices, files }
  }

  /** Every file the rental is to have. */
  private wanted(rec: RentalRecord): ManifestFile[] {
    const keys = new Set<string>()
    for (const c of rec.choices) {
      const recipe = this.deps.recipes().find((r) => r.id === c.recipeId)
      // A recipe that is gone after an update of Studio: its files are just not asked for any more.
      if (recipe) for (const r of recipeFileRefs(recipe, c.variantId)) keys.add(`${r.folder}/${r.file}`)
    }
    for (const k of rec.extraFiles) keys.add(k)
    return [...keys].map((k) => this.byKey.get(k)).filter((f): f is ManifestFile => f !== undefined)
  }

  private isThere(f: ManifestFile): boolean {
    return this.link.files.get(keyOf(f))?.state === 'done'
  }

  // ---------- money ----------

  /** Settles the cost up to now: vast.ai has just said what it is billed as. */
  private bill(rec: RentalRecord, after: Billing): void {
    const now = this.now()
    // One that had not confirmed that it can stop itself may have run the whole time.
    rec.timeSpent += betweenAnswers(rec.prices, rec.billing, after, rec.billedAt, now, rec.armed ? (rec.held?.stopsAt ?? null) : null)
    rec.billing = after
    rec.billedAt = now
  }

  private spent(rec: RentalRecord): number {
    if (rec.instanceId === null) return 0
    return rec.timeSpent + timeDollars(hourlyRate(rec.prices, rec.billing), this.now() - rec.billedAt) + feeDollars(rec.downBytes, rec.prices.downloadPerGb)
  }

  /** What is still to be downloaded costs. */
  private feesToCome(rec: RentalRecord, more: readonly ManifestFile[] = []): number {
    const all = new Map([...this.wanted(rec), ...more].map((f) => [keyOf(f), f]))
    let bytes = rec.installCounted ? 0 : INSTALL_BYTES
    for (const [k, f] of all) bytes += Math.max(0, f.size - (rec.seenBytes[k] ?? 0))
    return feeDollars(bytes, rec.prices.downloadPerGb)
  }

  private limitsFromNow(rec: RentalRecord, limits: RentalLimits): LimitsSet {
    const now = this.now()
    const stopsAt = stopTime({ now, limits, since: now, spentSince: 0, dollarsPerHour: rec.prices.dollarsPerHour, feesToCome: this.feesToCome(rec) })
    if (stopsAt < now + LEAST_TIME_MS) throw new Error(`These limits would stop it at once: ${money(limits.dollars)} does not pay for the downloads and any time after them. Nothing was changed.`)
    return { limits, at: now, spent: this.spent(rec), stopsAt }
  }

  /** The limits with more to download: the dollars are used up sooner. Null = nothing to move. */
  private limitsWith(rec: RentalRecord, more: readonly ManifestFile[]): LimitsSet | null {
    const set = rec.pending ?? rec.held
    if (!set) return null
    const now = this.now()
    const stopsAt = stopTime({ now, limits: set.limits, since: set.at, spentSince: this.spent(rec) - set.spent, dollarsPerHour: rec.prices.dollarsPerHour, feesToCome: this.feesToCome(rec, more) })
    if (stopsAt >= set.stopsAt - MINUTE) return null
    if (stopsAt < now + LEAST_TIME_MS) throw new Error(`The limit of ${money(set.limits.dollars)} does not leave enough for this download. Raise the limit first.`)
    return { ...set, stopsAt }
  }

  /** It costs more than it did: the dollars are used up sooner, so the end moves forward. It never moves back. */
  private tighten(rec: RentalRecord, why = 'It costs more than it did'): void {
    const set = rec.pending ?? rec.held
    if (!set) return
    const now = this.now()
    const stopsAt = stopTime({ now, limits: set.limits, since: set.at, spentSince: this.spent(rec) - set.spent, dollarsPerHour: rec.prices.dollarsPerHour, feesToCome: this.feesToCome(rec) })
    if (stopsAt >= set.stopsAt - MINUTE) return
    rec.pending = { ...set, stopsAt: Math.max(stopsAt, now + LEAST_TIME_MS) }
    this.link.nextArmAt = 0
    this.addNote(`${why}, so its limit in dollars is reached sooner.`)
  }

  /** When Studio ends it: the earlier of what the rental confirmed and what it was asked for. */
  private dueAt(rec: RentalRecord): number {
    // A found rental whose own limit could not be read yet still must not run for ever.
    const held = rec.held?.stopsAt ?? rec.bootAt + DEFAULT_RENTAL_LIMITS.hours * HOUR
    return Math.min(held, rec.pending?.stopsAt ?? Number.POSITIVE_INFINITY)
  }

  // ---------- state for the window ----------

  private stepOf(rec: RentalRecord): RentalView['step'] {
    const files = this.wanted(rec)
    const allThere = files.every((f) => this.isThere(f))
    const plain = (text: string): RentalView['step'] => ({ text, bytesDone: null, bytesTotal: null })
    const bytes = (text: string): RentalView['step'] => {
      if (!files.length) return plain(text)
      const done = files.reduce((n, f) => n + Math.min(f.size, this.link.files.get(keyOf(f))?.bytes ?? rec.seenBytes[keyOf(f)] ?? 0), 0)
      return { text, bytesDone: done, bytesTotal: files.reduce((n, f) => n + f.size, 0) }
    }
    switch (rec.phase) {
      case 'renting':
        return plain('Renting it on vast.ai')
      case 'settling':
        return plain('Looking for it on your vast.ai account')
      case 'starting':
        return plain(isUp(this.vastStatus) ? 'Waiting until it can be reached' : 'vast.ai starts it')
      case 'ending':
        return plain(rec.endAction === 'destroy' ? 'Waiting until vast.ai has destroyed it' : 'Waiting until vast.ai has stopped it')
      case 'installing':
        return rec.failedAt !== null ? null : bytes(this.link.stepName || 'Installing ComfyUI')
      case 'downloading':
        if (rec.failedAt !== null) return null
        return this.link.installed && allThere ? plain('Starting ComfyUI') : bytes('Downloading the models')
      case 'ready': {
        if (!this.link.connected) return plain('Connecting to it again')
        const up = this.loras.active()
        if (up) return { text: `Sending ${up.name}`, bytesDone: up.done, bytesTotal: up.total }
        return allThere ? null : bytes('Downloading more models')
      }
      default:
        return null
    }
  }

  private view(rec: RentalRecord): RentalView {
    const live = this.live(rec)
    const problems = PROBLEM_KINDS.map((k) => rec.problems[k]).filter((t): t is string => t !== undefined)
    return {
      label: rec.label,
      instanceId: rec.instanceId,
      machineId: rec.machineId,
      gpuName: rec.gpuName,
      geolocation: rec.geolocation,
      phase: rec.phase,
      connected: rec.phase === 'ready' && this.link.connected,
      step: this.stepOf(rec),
      error: problems.length ? this.deps.secrets.scrub(problems.join(' ')) : null,
      canRetry: rec.failedAt !== null || rec.problems.comfy !== undefined || this.tooLongDown(rec),
      hostKeyChanged: rec.hostKeyChanged,
      choices: rec.choices.map((c) => ({ ...c })),
      dollarsPerHour: hourlyRate(rec.prices, rec.gone ? 'none' : rec.phase === 'stopped' ? 'stopped' : rec.billing),
      runningDollarsPerHour: rec.prices.dollarsPerHour,
      storageDollarsPerHour: rec.prices.storageDollarsPerHour,
      spentDollars: Math.max(0, this.spent(rec)),
      rentedAt: rec.rentedAt,
      limits: { ...(rec.held?.limits ?? DEFAULT_RENTAL_LIMITS) },
      stopsAt: live && rec.held ? this.dueAt(rec) : null,
      selfStopArmed: live && rec.armed,
      ask: rec.ask ? { ...rec.ask } : null,
      endAction: rec.phase === 'ending' ? rec.endAction : null,
      ...(rec.gone ? { gone: true as const } : {}),
      ...(live && rec.failedAt !== null ? { setupFailed: true as const } : {}),
      ...this.reasonOf(rec)
    }
  }

  private reasonOf(rec: RentalRecord): { stopReason?: RentalStopReason } {
    const why = rec.gone ? null : rec.phase === 'ending' ? rec.endCause : rec.phase === 'stopped' ? rec.stopReason : null
    return why ? { stopReason: why } : {}
  }

  /** Which of the two limits of a set ends it. A found rental's limit was read off the rental, so it is not known. */
  private limitCause(rec: RentalRecord, set: LimitsSet | null): RentalStopReason {
    if (!set || rec.offerId === 0) return 'limit'
    return set.stopsAt >= set.at + set.limits.hours * HOUR - MINUTE ? 'hours' : 'dollars'
  }

  private snapshot(): RentalState {
    return {
      keys: { ...this.keys },
      ssh: { ...this.sshState },
      credit: this.credit,
      rental: this.rec ? this.view(this.rec) : null,
      notice: this.notice === null ? null : this.deps.secrets.scrub(this.notice)
    }
  }

  private emit(): void {
    if (this.disposed || !this.listeners.size) return
    const s = this.snapshot()
    for (const fn of [...this.listeners]) {
      try {
        fn(s)
      } catch {
        // a listener's problem
      }
    }
  }

  onState(fn: (s: RentalState) => void): () => void {
    this.listeners.add(fn)
    return () => void this.listeners.delete(fn)
  }

  /** What this PC knows by itself; no request leaves. */
  private async localFacts(): Promise<void> {
    try {
      this.keys = await this.deps.secrets.state()
    } catch {
      this.keys = { vastKeySet: false, hfTokenSet: false }
    }
    try {
      const k = await this.deps.sshKey()
      this.sshState = { available: k.available, onAccount: k.available ? this.sshState.onAccount : null, error: k.error ? this.say(k.error) : null }
    } catch (e) {
      this.sshState = { available: false, onAccount: null, error: this.say(e) }
    }
  }

  async state(): Promise<RentalState> {
    await this.localFacts()
    return this.snapshot()
  }

  /** Credit, and whether the ssh key is on the account: niceties, so a failure is not an error. */
  private accountFacts(): void {
    void this.job('account', async () => {
      this.creditAt = this.now()
      try {
        this.credit = (await this.deps.api.currentUser()).credit
        const k = await this.deps.sshKey()
        if (k.available) this.sshState = { ...this.sshState, onAccount: (await this.deps.api.sshKeys()).some((a) => sameKey(a, k.publicKey)) }
      } catch {
        return
      }
      this.emit()
    })
  }

  async log(): Promise<string[]> {
    return this.notes.map((l) => this.deps.secrets.scrub(l))
  }

  // ---------- keys ----------

  setVastKey(key: string): Promise<RentalState> {
    return this.inLine(async () => {
      const value = typeof key === 'string' ? key.trim() : ''
      const rec = this.rec
      const bound = rec !== null && !rec.gone
      if (bound && !value) throw new Error('RulZ Render needs the key to stop the rental. Destroy the rental first, then remove the key.')
      const old = bound ? await this.deps.secrets.vastKey() : null
      this.tryingKey = bound
      try {
        await this.tryKey(value, old, bound ? rec : null)
      } finally {
        this.tryingKey = false
        this.epoch++
      }
      await this.localFacts()
      this.sshState = { ...this.sshState, onAccount: null }
      this.credit = null
      if (this.keys.vastKeySet) {
        this.accountFacts()
        // Its sentence is in the notice.
        if (this.lost) await this.findLost().catch(() => undefined)
      }
      this.emit()
      return this.snapshot()
    })
  }

  private async putKeyBack(old: NonNullable<Awaited<ReturnType<Secrets['vastKey']>>>): Promise<void> {
    await this.deps.secrets.setVastKey(old.source === 'saved in this app' ? old.value : '').catch(() => undefined)
  }

  /** Saves the key; one that does not show the rental is taken back. */
  private async tryKey(value: string, old: Awaited<ReturnType<Secrets['vastKey']>>, rec: RentalRecord | null): Promise<void> {
    await this.deps.secrets.setVastKey(value).catch((e) => {
      throw this.error(e)
    })
    if (!rec || rec.gone || !old || old.value === value) return
    if (rec.instanceId === null) {
      // The search would go on in the other account, find nothing there, and the rental would bill on unseen.
      await this.putKeyBack(old)
      throw new Error('RulZ Render still looks for a rent that was made with the old key, so the old key was kept. Change the key when the search has ended or was dismissed.')
    }
    // Another account does not show the rental, and "not there" would be taken for "gone" while it goes on billing.
    let inst: VastInstanceDetail | null = null
    let why = ''
    try {
      inst = await this.deps.api.showInstance(rec.instanceId)
    } catch (e) {
      why = ` ${this.say(e)}`
    }
    if (inst?.label === rec.label) return
    await this.putKeyBack(old)
    throw new Error(`This key does not show the rental that is there now, so the old key was kept.${why}`)
  }

  async setHfToken(token: string): Promise<RentalState> {
    await this.deps.secrets.setHfToken(typeof token === 'string' ? token : '').catch((e) => {
      throw this.error(e)
    })
    await this.localFacts()
    this.emit()
    return this.snapshot()
  }

  async addSshKey(): Promise<RentalState> {
    const k = await this.deps.sshKey()
    if (!k.available || !k.publicKey) throw this.error(k.error || 'There is no ssh key on this PC to add. Make one with ssh-keygen first.')
    await this.deps.api.addSshKey(k.publicKey).catch((e) => {
      throw this.error(e)
    })
    this.sshState = { available: true, onAccount: true, error: null }
    this.emit()
    return this.snapshot()
  }

  // ---------- the rent form ----------

  async choices(): Promise<RentalChoiceInfo[]> {
    const out: RentalChoiceInfo[] = []
    for (const recipe of this.deps.recipes()) {
      // An extension loads the very files of the other two video recipes: a rental holding them runs it, so it is not
      // a choice of its own (the same files would be listed, and counted, twice).
      if (recipe.task === 'extend-video') continue
      for (const v of recipe.variants) {
        const { files, missing } = filesFor(this.deps.manifest, recipeFileRefs(recipe, v.id))
        out.push({
          recipeId: recipe.id,
          variantId: v.id,
          label: recipe.variants.length > 1 ? `${recipe.label}, ${v.label}` : recipe.label,
          bytes: files.reduce((n, f) => n + f.size, 0),
          files: files.map((f) => ({ key: keyOf(f), bytes: f.size, gated: f.gated })),
          unavailable: missing.length ? `A rental cannot get ${missing.map((m) => m.file).join(', ')}.` : null
        })
      }
    }
    return out
  }

  async searchOffers(filter: RentalOfferFilter, choices: RentalChoice[]): Promise<RentalOfferSearch> {
    const { files } = this.selection(choices, 0)
    let found: RentalOfferSearch
    try {
      found = await this.deps.api.searchOffers({ ...cleanOfferFilter(filter), diskGb: rentalDiskGb(files) })
    } catch (e) {
      throw this.error(e)
    }
    for (const [id, at] of this.refused) if (this.now() - at >= REFUSED_FOR_MS) this.refused.delete(id)
    found = { ...found, offers: found.offers.filter((o) => !this.refused.has(o.id)) }
    // Some of the cheapest per hour charge more for the download of the models than for hours of rendering.
    if (cleanOfferFilter(filter).sort === 'price') {
      // An offer that does not say what a download costs comes after those that do: its number leaves the fee out.
      const cost = new Map(found.offers.map((o) => [o.id, estimateRental(o, files, DEFAULT_RENTAL_LIMITS).firstHourDollars + (o.downloadPerGb === null ? 1e6 : 0)]))
      found = { ...found, offers: [...found.offers].sort((a, b) => (cost.get(a.id) ?? 0) - (cost.get(b.id) ?? 0)) }
    }
    for (const o of [...found.offers, ...found.hidden]) {
      this.offers.delete(o.id)
      this.offers.set(o.id, o)
    }
    for (const id of this.offers.keys()) {
      if (this.offers.size <= MAX_OFFERS) break
      this.offers.delete(id)
    }
    if (this.sshState.onAccount === null || this.now() - this.creditAt >= CREDIT_EVERY_MS) this.accountFacts()
    return { ...found, ignoreError: found.ignoreError === null ? null : this.say(found.ignoreError) }
  }

  async estimate(offer: RentalOffer, choices: RentalChoice[], limits: RentalLimits): Promise<RentalEstimate> {
    const o = this.offers.get(offer?.id) ?? offer
    if (!o || typeof o.dollarsPerHour !== 'number' || !(o.dollarsPerHour >= 0)) throw new Error('That offer is not valid.')
    return estimateRental(o, this.selection(choices, 0).files, cleanLimits(limits))
  }

  // ---------- renting ----------

  rent(req: RentRequest): Promise<RentalState> {
    return this.inLine(() => this.rentNow(req))
  }

  /** The order matters: everything that can say no comes before the intent is written, and the request goes out once. */
  private async rentNow(req: RentRequest): Promise<RentalState> {
    const nothing = 'Nothing was rented.'
    const { offerId, shownDollarsPerHour: shown } = req ?? {}
    if (!Number.isSafeInteger(offerId) || offerId <= 0) throw new Error('That offer is not valid.')
    if (typeof shown !== 'number' || !Number.isFinite(shown) || shown <= 0) throw new Error('The price shown is not valid.')
    const limits = cleanLimits(req.limits)
    const { choices, files } = this.selection(req.choices, 1)
    const filter = { ...cleanOfferFilter(req.filter), diskGb: rentalDiskGb(files) }
    if (!this.begun || this.disposed) throw new Error(`RulZ Render is still starting. Try again in a moment. ${nothing}`)
    // There may be one that Studio lost sight of.
    if (this.lost) await this.findLost()
    if (this.rec && !this.rec.gone) throw new Error(`There is a rental already. RulZ Render keeps one at a time: destroy it before renting another. ${nothing}`)

    const { api, secrets } = this.deps
    if (!(await secrets.vastKey())) throw new Error('Add your vast.ai API key first.')
    const key = await this.deps.sshKey()
    if (!key.available || !key.publicKey) throw this.error(key.error || 'There is no ssh key on this PC. Make one with ssh-keygen, then use Add ssh key.')
    let onAccount: boolean
    try {
      onAccount = (await api.sshKeys()).some((k) => sameKey(k, key.publicKey))
    } catch (e) {
      throw this.error(e, `Could not check the ssh keys on your vast.ai account. ${nothing}`)
    }
    this.sshState = { available: true, onAccount, error: null }
    if (!onAccount) throw new Error(`Your ssh key is not on your vast.ai account yet, so the rental could not be reached. Use Add ssh key first. ${nothing}`)
    await this.checkGated(files).catch((e) => {
      throw this.error(e, nothing)
    })
    const seen = this.offers.get(offerId)
    if (!seen) throw new Error(`RulZ Render has not listed this offer since it was started. Search again. ${nothing}`)
    let offer: RentalOffer | null
    try {
      offer = await api.findOffer(offerId, filter)
    } catch (e) {
      throw this.error(e, `Could not look the offer up again. ${nothing}`)
    }
    if (!offer) throw new Error(`That offer is not there any more, or no longer fits the filter. ${nothing} Search again.`)
    if (offer.dollarsPerHour > shown * PRICE_RISE_REFUSE) {
      throw new Error(`The price rose from $${shown.toFixed(3)} to $${offer.dollarsPerHour.toFixed(3)} per hour. ${nothing} Search again to see the prices of now.`)
    }
    const rose = (before: number | null, after: number | null): boolean => (after ?? 0) > (before ?? 0) * PRICE_RISE_REFUSE
    if (rose(seen.downloadPerGb, offer.downloadPerGb) || rose(seen.uploadPerGb, offer.uploadPerGb)) {
      throw new Error(`What this offer charges for each GB sent or received rose since it was shown. ${nothing} Search again to see the prices of now.`)
    }
    const est = estimateRental(offer, files, limits)
    if (est.stopsAfterHours * 60 <= est.setupMinutes) {
      throw new Error(`These limits would stop it before its models are there (about ${Math.ceil(est.setupMinutes)} minutes). ${nothing} Raise the limits.`)
    }

    const now = this.now()
    const before = this.rec
    const held: LimitsSet = { limits, at: now, spent: 0, stopsAt: now + est.stopsAfterHours * HOUR }
    const rec: RentalRecord = {
      ...this.blank(now),
      label: (this.deps.newLabel ?? newRentalLabel)(),
      instanceId: null,
      offerId,
      machineId: offer.machineId,
      hostId: offer.hostId,
      gpuName: this.hostText(offer.gpuName),
      geolocation: this.hostText(offer.geolocation),
      diskGb: filter.diskGb,
      prices: { dollarsPerHour: offer.dollarsPerHour, storageDollarsPerHour: offer.storageDollarsPerHour, downloadPerGb: offer.downloadPerGb, uploadPerGb: offer.uploadPerGb },
      agreedPrice: offer.dollarsPerHour,
      phase: 'renting',
      choices,
      held
    }
    const onstart = onstartScript({ idleMinutes: IDLE_MINUTES, capAt: Math.floor(held.stopsAt / 1000) })
    this.rec = rec
    this.notice = null
    this.fresh()
    try {
      // On disk before the request leaves: after a crash the rental is found by its label.
      await this.saveNow()
    } catch (e) {
      this.rec = before
      throw this.error(e, `RulZ Render could not write down the rent. ${nothing}`)
    }
    this.emit()
    let contractId: number
    try {
      contractId = (await api.rent({ offerId, image: this.deps.manifest.pins.image, diskGb: rec.diskGb, label: rec.label, onstart })).contractId
    } catch (e) {
      if (e instanceof VastApiError && e.definite) {
        this.rec = null
        await this.saveNow().catch(() => this.save())
        this.emit()
        if (e.status === 404) {
          // seen 2026-12-16: listed as free, refused every time
          this.refused.set(offerId, now)
          throw new Error(`vast.ai lists this offer but does not rent it out: someone else may just have taken it. ${nothing} Search again and pick another one.`)
        }
        throw new Error(`${this.say(e)} ${nothing}`)
      }
      // Never sent again: the account is searched for the label instead.
      this.settle(rec, 'The rent request got no clear answer. It may have been rented: RulZ Render looks for it on your vast.ai account.')
      await this.saveNow().catch(() => this.save())
      this.emit()
      return this.snapshot()
    }
    await this.adopt(rec, contractId, null)
    return this.snapshot()
  }

  /** The fields that start out the same for every rental. */
  private blank(now: number): Omit<RentalRecord, RecordStart> {
    return {
      endAction: null,
      endSentAt: null,
      endReason: '',
      endCause: null,
      stopReason: null,
      gone: false,
      choices: [],
      extraFiles: [],
      rentedAt: now,
      bootAt: now,
      seenRunning: false,
      billing: 'running',
      billedAt: now,
      timeSpent: 0,
      downBytes: 0,
      installCounted: false,
      seenBytes: {},
      held: null,
      pending: null,
      armed: false,
      lastSeenAt: now,
      stoppedAt: null,
      readyAt: null,
      lastPort: null,
      failedAt: null,
      loras: [],
      ask: null,
      noAskUntil: 0,
      problems: {},
      hostKeyChanged: false
    }
  }

  /** Forgets what vast.ai said about another rental. */
  private fresh(): void {
    this.drop()
    this.vastStatus = ''
    this.upSince = null
    this.routes = []
    this.misses = 0
    this.nextPollAt = 0
    this.epoch++
  }

  private settle(rec: RentalRecord, why: string): void {
    rec.phase = 'settling'
    this.settleFrom = this.now()
    this.settleChecks = 0
    this.nextSettleAt = this.settleFrom + CHECK_OFFSETS[0] * SECOND
    this.addNote(why)
  }

  /** The rental exists: that goes on the disk first, then its details are read. */
  private async adopt(rec: RentalRecord, id: number, found: VastInstanceDetail | null): Promise<void> {
    rec.instanceId = id
    rec.phase = 'starting'
    rec.bootAt = this.now()
    rec.problems = {}
    this.fresh()
    this.addNote(`Rented at $${rec.prices.dollarsPerHour.toFixed(3)} per hour; vast.ai's number for it is ${id}.`)
    // Not a reason to fail: it is rented. The next tick writes again.
    await this.saveNow().catch(() => this.save())
    const inst = found ?? (await this.deps.api.showInstance(id).catch(() => null))
    if (inst && this.rec === rec && rec.phase === 'starting') this.apply(rec, inst)
    this.accountFacts()
    this.save()
    this.emit()
  }

  /** One search of the whole account for the label. False: not there. Throws when the account could not be read. */
  private async searchLabel(rec: RentalRecord): Promise<boolean> {
    const hit = (await this.deps.api.listInstances()).find((i) => i.label === rec.label)
    if (this.rec !== rec || rec.instanceId !== null) return true
    if (!hit) return false
    await this.adopt(rec, hit.id, hit)
    return true
  }

  private async settleLook(rec: RentalRecord): Promise<void> {
    let found: boolean
    try {
      found = await this.searchLabel(rec)
    } catch {
      // Says nothing about whether it was rented, so it is not one of the checks.
      this.nextSettleAt = this.now() + 10 * SECOND
      return
    }
    if (found) return
    if (rec.phase === 'settling') {
      this.settleChecks++
      if (this.settleChecks < CHECK_OFFSETS.length) {
        this.nextSettleAt = this.settleFrom + CHECK_OFFSETS[this.settleChecks] * SECOND
        return
      }
      rec.phase = 'unresolved'
      this.problem(rec, 'boot', `No rental named ${rec.label} was found in 10 minutes, but one may still exist. Look on vast.ai's site, then check again, or dismiss this when there is none.`)
      this.emit()
    }
    this.nextSettleAt = this.now() + UNRESOLVED_EVERY_MS
  }

  async checkRent(): Promise<RentalState> {
    const rec = this.rec
    if (!rec || (rec.phase !== 'settling' && rec.phase !== 'unresolved')) return this.snapshot()
    let found: boolean
    try {
      found = await this.searchLabel(rec)
    } catch (e) {
      throw this.error(e, 'Could not read your vast.ai account.')
    }
    if (!found && rec.phase === 'unresolved') {
      this.problem(rec, 'boot', `Still no rental named ${rec.label} on your account. Look on vast.ai's site, then dismiss this when there is none.`)
    }
    this.emit()
    return this.snapshot()
  }

  dismissRent(): Promise<RentalState> {
    return this.inLine(async () => {
      // A search that is under way may be finding it just now.
      await this.jobs.get('settle')
      const rec = this.rec
      if (!rec) return this.snapshot()
      if (!rec.gone && rec.phase !== 'unresolved') throw new Error('RulZ Render still looks for this rent. It can be dismissed once the search has ended.')
      await this.clear()
      return this.snapshot()
    })
  }

  /** No rental any more. */
  private async clear(): Promise<void> {
    const id = this.rec?.instanceId ?? null
    this.rec = null
    this.fresh()
    if (id !== null) {
      try {
        this.ssh.forgetHostKey(id)
      } catch {
        // Only tidying up.
      }
    }
    await this.saveNow().catch(() => this.save())
    this.emit()
  }

  // ---------- a rental.json that did not read ----------

  /** Looks for a rental on the account. Throws a sentence while it is not certain whether there is one. */
  private async findLost(): Promise<void> {
    const start = 'RulZ Render could not read its notes about a rental (rental.json).'
    this.nextLostAt = this.now() + LOST_EVERY_MS
    const unsure = (text: string): Error => {
      this.notice = `${start} ${text}`
      this.emit()
      return new Error(this.notice)
    }
    if (!(await this.deps.secrets.vastKey())) throw unsure("Add your vast.ai API key so that it can look for one, or look on vast.ai's site.")
    let hits: VastInstanceDetail[]
    try {
      hits = (await this.deps.api.listInstances()).filter((i) => isRentalLabel(i.label))
    } catch (e) {
      throw unsure(`It could not look on your vast.ai account either: ${this.say(e)} It tries again every minute.`)
    }
    if (!this.lost) return
    if (hits.length > 1) {
      throw unsure(`There are ${hits.length} rentals of RulZ Render on your vast.ai account (${hits.map((h) => h.label).join(', ')}), and it does not know which is the right one. Destroy the ones you do not need on vast.ai's site.`)
    }
    this.lost = false
    if (!hits.length) {
      this.notice = `${start} There is none on your vast.ai account. A copy of the file was kept beside it.`
      this.addNote(this.notice)
      await this.saveNow().catch(() => this.save())
      this.emit()
      return
    }
    const inst = hits[0]
    const now = this.now()
    const since = Math.min(now, inst.startedAt ?? now)
    const rec: RentalRecord = {
      ...this.blank(now),
      label: inst.label,
      instanceId: inst.id,
      offerId: 0,
      machineId: inst.machineId,
      hostId: inst.hostId,
      gpuName: this.hostText(inst.gpuName),
      geolocation: '',
      diskGb: inst.diskGb,
      prices: { dollarsPerHour: inst.dollarsPerHour, storageDollarsPerHour: inst.storageDollarsPerHour, downloadPerGb: inst.downloadPerGb, uploadPerGb: inst.uploadPerGb },
      agreedPrice: null,
      phase: isDown(inst.status) ? 'stopped' : 'starting',
      stopReason: isDown(inst.status) ? 'unknown' : null,
      rentedAt: since,
      billedAt: since,
      billing: isDown(inst.status) ? 'stopped' : 'running'
    }
    this.notice = null
    this.rec = rec
    this.fresh()
    this.problem(rec, 'file', `${start} It took the rental from your vast.ai account: the limit is read from the rental, and what it has cost is a guess.`)
    this.apply(rec, inst)
    await this.saveNow().catch(() => this.save())
    this.emit()
  }

  // ---------- what vast.ai says ----------

  private async poll(rec: RentalRecord): Promise<void> {
    const id = rec.instanceId
    if (id === null) return
    const epoch = this.epoch
    const old = (): boolean => this.disposed || this.tryingKey || this.rec !== rec || this.epoch !== epoch
    this.nextPollAt = this.now() + (rec.phase === 'stopped' ? POLL_STOPPED_MS : rec.phase === 'starting' || rec.phase === 'ending' ? POLL_FAST_MS : POLL_MS)
    let inst: VastInstanceDetail | null
    try {
      inst = await this.deps.api.showInstance(id)
      if (old()) return
      // Only the full list without it makes it certain.
      inst ??= (await this.deps.api.listInstances()).find((i) => i.id === id) ?? null
    } catch {
      // An answer that fails says nothing about the rental.
      return
    }
    if (old()) return
    if (inst) {
      this.misses = 0
      this.apply(rec, inst)
    } else await this.notThere(rec)
    this.emit()
  }

  private async notThere(rec: RentalRecord): Promise<void> {
    if (rec.phase === 'ending' && rec.endAction === 'destroy') {
      this.addNote('vast.ai no longer has the rental: it is destroyed.')
      if (rec.endReason) this.notice = rec.endReason
      return this.clear()
    }
    const now = this.now()
    if (!rec.seenRunning && now - rec.bootAt < NEW_CONTRACT_MS) return
    if (this.misses++ === 0) this.missedSince = now
    if (this.misses < MISSES_FOR_GONE || now - this.missedSince < GONE_AFTER_MS) return
    this.bill(rec, 'none')
    this.drop()
    Object.assign(rec, { gone: true, phase: 'stopped', endAction: null, ask: null, armed: false, pending: null, failedAt: null, hostKeyChanged: false, problems: {} } satisfies Partial<RentalRecord>)
    this.problem(rec, 'gone', 'vast.ai no longer has this rental, and RulZ Render did not destroy it. It costs nothing any more, and what was on it is lost.')
  }

  private apply(rec: RentalRecord, inst: VastInstanceDetail): void {
    const now = this.now()
    const key = (): string => JSON.stringify([rec.phase, rec.prices, rec.billing, rec.machineId, rec.seenRunning])
    const was = key()
    this.bill(rec, billingOf(inst.status, rec.billing))
    this.upSince = isUp(inst.status) ? (this.upSince ?? this.now()) : null
    this.vastAt = now
    if (inst.status !== this.vastStatus) this.addNote(`vast.ai: ${inst.status}${inst.statusMessage ? ` (${inst.statusMessage.slice(0, 160)})` : ''}`)
    this.vastStatus = inst.status
    this.routes = inst.routes
    if (inst.machineId > 0) rec.machineId = inst.machineId
    if (inst.gpuName) rec.gpuName = this.hostText(inst.gpuName)
    const p = rec.prices
    const paid = { ...p }
    // An answer without a price says nothing about it, and a stopped one may show the price of its disk.
    if (isUp(inst.status) && inst.dollarsPerHour > 0) {
      p.dollarsPerHour = inst.dollarsPerHour
      if (rec.agreedPrice !== null && inst.dollarsPerHour > rec.agreedPrice * PRICE_RISE_REPORT) {
        this.problem(rec, 'price', `It costs $${inst.dollarsPerHour.toFixed(3)} per hour, more than the $${rec.agreedPrice.toFixed(3)} shown. Destroy it if that is too much.`)
      }
      rec.agreedPrice = null
    }
    p.storageDollarsPerHour = inst.storageDollarsPerHour ?? p.storageDollarsPerHour
    p.downloadPerGb = inst.downloadPerGb ?? p.downloadPerGb
    p.uploadPerGb = inst.uploadPerGb ?? p.uploadPerGb
    const dearer = p.dollarsPerHour > paid.dollarsPerHour || (p.downloadPerGb ?? 0) > (paid.downloadPerGb ?? 0)
    if (dearer && this.live(rec)) this.tighten(rec)

    if (rec.phase === 'ending') {
      if (rec.endAction === 'stop' && isDown(inst.status)) this.isStopped(rec, rec.endReason, rec.endCause ?? 'unknown')
      else if (now - (rec.endSentAt ?? 0) >= (rec.endAction === 'stop' ? STOP_AGAIN_MS : DESTROY_AGAIN_MS)) this.sendAgain(rec, inst)
    } else if (rec.phase === 'stopped') {
      if (isUp(inst.status)) this.startedElsewhere(rec)
    } else if (this.live(rec)) {
      if (isUp(inst.status)) rec.seenRunning = true
      else if (isDown(inst.status) && rec.seenRunning) {
        const why = this.whyStopped(rec)
        this.isStopped(rec, why.text, why.cause)
      }
      else if (inst.status === 'offline') this.problem(rec, 'ssh', 'vast.ai says that the machine of this rental is offline. RulZ Render keeps trying.')
    }
    if (was !== key()) this.save()
  }

  private whyStopped(rec: RentalRecord): { text: string; cause: RentalStopReason } {
    const now = this.now()
    const cap = now >= (rec.held?.stopsAt ?? Number.POSITIVE_INFINITY) - MINUTE
    const idle = now >= rec.lastSeenAt + IDLE_MINUTES * MINUTE
    if (idle && cap) return { text: `It stopped itself while RulZ Render was not connected: nothing ran for ${IDLE_MINUTES} minutes, or it reached its limit.`, cause: 'unknown' }
    if (cap) return { text: 'It reached its limit and stopped itself.', cause: this.limitCause(rec, rec.held) }
    if (idle) return { text: `It stopped itself: RulZ Render was not connected for ${IDLE_MINUTES} minutes and nothing ran.`, cause: 'idle' }
    return { text: 'It was stopped, and not by RulZ Render: on vast.ai, or by the host of the machine.', cause: 'unknown' }
  }

  private isStopped(rec: RentalRecord, why: string, cause: RentalStopReason): void {
    this.drop()
    const { price } = rec.problems
    Object.assign(rec, {
      phase: 'stopped',
      endAction: null,
      endSentAt: null,
      endReason: '',
      endCause: null,
      stopReason: cause,
      stoppedAt: this.now(),
      readyAt: null,
      failedAt: null,
      ask: null,
      armed: false,
      pending: null,
      hostKeyChanged: false,
      problems: price ? { price } : {}
    } satisfies Partial<RentalRecord>)
    const disk = rec.prices.storageDollarsPerHour
    if (why) this.problem(rec, 'stopped', `${why} Its disk still costs ${disk === null ? 'money' : `$${disk.toFixed(3)} per hour`} until it is destroyed.`)
    else this.addNote('The rental is stopped.')
    this.save()
  }

  /** It runs although Studio had it as stopped: somebody started it on vast.ai's site. */
  private startedElsewhere(rec: RentalRecord): void {
    const now = this.now()
    const flap = rec.stoppedAt !== null && now - rec.stoppedAt < FLAP_MS
    this.addNote('It runs again, and was not started by RulZ Render.')
    this.beginRun(rec)
    rec.seenRunning = true
    // A status that flapped must not bring new hours. A real start gets the old limits from now.
    if (flap || !rec.held) return
    const { limits } = rec.held
    const stopsAt = stopTime({ now, limits, since: now, spentSince: 0, dollarsPerHour: rec.prices.dollarsPerHour, feesToCome: this.feesToCome(rec) })
    rec.held = { limits, at: now, spent: this.spent(rec), stopsAt }
  }

  private beginRun(rec: RentalRecord): void {
    this.drop()
    const now = this.now()
    Object.assign(rec, {
      phase: 'starting',
      bootAt: now,
      seenRunning: false,
      stopReason: null,
      stoppedAt: null,
      readyAt: null,
      failedAt: null,
      ask: null,
      noAskUntil: 0,
      armed: false,
      pending: null,
      hostKeyChanged: false,
      lastSeenAt: now,
      problems: {}
    } satisfies Partial<RentalRecord>)
    this.nextPollAt = 0
    this.misses = 0
    this.save()
  }

  // ---------- stop, destroy, start ----------

  private jobsOf(rec: RentalRecord): RentalJobs {
    try {
      const j = this.rest?.jobs(RENTAL_SERVER_PREFIX + rec.label)
      if (j) return j
    } catch (e) {
      this.addNote(`The jobs of the rental could not be counted: ${this.say(e)}`)
    }
    // Not known: as if there were some, so that nothing is ended or lost because of it.
    return { open: 1, done: 0, missing: 1 }
  }

  /** Reads it again right before something is done to it, and makes sure that it is ours. */
  private async reread(rec: RentalRecord): Promise<{ id: number; inst: VastInstanceDetail }> {
    const id = rec.instanceId
    if (id === null) throw new Error('vast.ai has not confirmed this rent yet, so there is nothing to act on.')
    let inst: VastInstanceDetail | null
    try {
      inst = await this.deps.api.showInstance(id)
    } catch (e) {
      throw this.error(e, 'Could not read the rental from vast.ai, so nothing was changed.')
    }
    if (this.rec !== rec) throw new Error('This rental is not there any more.')
    if (!inst) {
      this.nextPollAt = 0
      throw new Error('vast.ai does not show this rental just now, so nothing was changed. RulZ Render looks again in a moment.')
    }
    if (inst.label !== rec.label) throw new Error('The name of this rental on vast.ai is not the one RulZ Render gave it, so nothing was changed.')
    return { id, inst }
  }

  /** Sends the stop or the destroy. `still` is asked right before it goes out. */
  private async end(rec: RentalRecord, action: 'stop' | 'destroy', reason: string, cause: RentalStopReason, still: () => boolean = () => true): Promise<void> {
    const { id, inst } = await this.reread(rec)
    if (action === 'stop' && isDown(inst.status)) {
      this.vastStatus = inst.status
      this.bill(rec, 'stopped')
      // It was down before anything was sent, so an unanswered question is not what stopped it.
      if (rec.phase !== 'stopped') this.isStopped(rec, reason, cause === 'no-answer' ? 'unknown' : cause)
      this.emit()
      return
    }
    if (!still()) return
    let unclear = false
    try {
      await (action === 'stop' ? this.deps.api.stopInstance(id) : this.deps.api.destroyInstance(id))
    } catch (e) {
      if (!(e instanceof VastApiError) || e.definite) throw this.error(e)
      // It may have arrived. Both can be sent twice, so it counts as sent and goes out again in a minute.
      unclear = true
      this.addNote(`The ${action} got no clear answer: ${this.say(e)}`)
    }
    const now = this.now()
    this.bill(rec, rec.billing)
    this.drop()
    const again = action === 'stop' ? STOP_AGAIN_MS : DESTROY_AGAIN_MS
    Object.assign(rec, {
      phase: 'ending',
      endAction: action,
      endReason: reason,
      endCause: cause,
      endSentAt: unclear ? now - again + MINUTE : now,
      ask: null,
      pending: null,
      failedAt: null,
      hostKeyChanged: false,
      problems: {}
    } satisfies Partial<RentalRecord>)
    this.epoch++
    this.misses = 0
    this.nextPollAt = 0
    this.addNote(action === 'stop' ? 'Stop sent.' : 'Destroy sent.')
    await this.saveNow().catch(() => this.save())
    this.emit()
  }

  /** It is still there long after the request. */
  private sendAgain(rec: RentalRecord, inst: VastInstanceDetail): void {
    const { endAction: action, instanceId: id } = rec
    if (id === null || action === null) return
    if (inst.label !== rec.label) {
      this.problem(rec, 'end', `The name of this rental on vast.ai is not the one RulZ Render gave it any more, so it is not ${action === 'stop' ? 'stopped' : 'destroyed'} again. Look on vast.ai's site: it may still cost money.`)
      return
    }
    rec.endSentAt = this.now()
    this.problem(rec, 'end', `vast.ai still ${action === 'stop' ? 'runs it although a stop' : 'shows it although a destroy'} was sent, so it was sent again. It may cost money until it is gone here; if it stays, look on vast.ai's site.`)
    void this.job('again', async () => {
      await (action === 'stop' ? this.deps.api.stopInstance(id) : this.deps.api.destroyInstance(id))
    })
  }

  private refuseWithJobs(rec: RentalRecord, action: 'stop' | 'destroy'): void {
    const { open, missing } = this.jobsOf(rec)
    if (open > 0) throw new Error(`${open === 1 ? 'A job is' : `${open} jobs are`} still open on the rental. ${action === 'stop' ? 'Stop' : 'Destroy'} it anyway and ${open === 1 ? 'it fails' : 'they fail'}.`)
    if (action === 'destroy' && missing > 0) {
      throw new Error(`${missing === 1 ? 'A result is' : `${missing} results are`} not safely on this PC yet. Destroy it anyway and ${missing === 1 ? 'it is' : 'they are'} lost.`)
    }
  }

  stop(force: boolean): Promise<RentalState> {
    return this.inLine(async () => {
      const rec = this.rec
      if (!rec) throw new Error('There is no rental.')
      if (rec.phase === 'stopped' || rec.phase === 'ending') return this.snapshot()
      if (force !== true) this.refuseWithJobs(rec, 'stop')
      await this.end(rec, 'stop', '', 'user')
      return this.snapshot()
    })
  }

  destroy(label: string, force: boolean): Promise<RentalState> {
    return this.inLine(async () => {
      const rec = this.rec
      if (!rec) throw new Error('There is no rental.')
      if (typeof label !== 'string' || label !== rec.label) throw new Error('This is not the rental that was confirmed, so nothing was destroyed.')
      if (rec.gone) {
        await this.clear()
        return this.snapshot()
      }
      if (rec.phase === 'ending' && rec.endAction === 'destroy') {
        // Now it is what the user wants too: nothing needs to tell them about it.
        rec.endCause = 'user'
        this.save()
        this.emit()
        return this.snapshot()
      }
      if (force !== true) this.refuseWithJobs(rec, 'destroy')
      await this.end(rec, 'destroy', '', 'user')
      // Shown as ending until vast.ai no longer has it: until then it may cost money.
      await this.job('poll', () => this.poll(rec))
      return this.snapshot()
    })
  }

  start(raw: RentalLimits): Promise<RentalState> {
    return this.inLine(async () => {
      const rec = this.rec
      if (!rec || rec.phase !== 'stopped' || rec.gone) throw new Error('Only a stopped rental can be started.')
      const limits = cleanLimits(raw)
      const { id, inst } = await this.reread(rec)
      if (!isDown(inst.status)) {
        this.apply(rec, inst)
        throw new Error('vast.ai does not have it as stopped just now. Try again in a moment.')
      }
      this.bill(rec, 'stopped')
      const held = this.limitsFromNow(rec, limits)
      const before = rec.held
      // On disk first: if Studio ends between the request and its answer, the next start finds it running and takes the
      // limits of this start, not the old ones.
      rec.held = held
      await this.saveNow().catch(() => this.save())
      try {
        await this.deps.api.startInstance(id)
      } catch (e) {
        if (!(e instanceof VastApiError) || e.definite) {
          rec.held = before
          this.save()
          throw this.error(e)
        }
        // It may run and bill, so it is looked after as if it did.
        this.addNote(`The start got no clear answer: ${this.say(e)}`)
      }
      this.epoch++
      this.beginRun(rec)
      rec.billing = 'running'
      rec.billedAt = this.now()
      this.vastStatus = ''
      this.upSince = null
      this.addNote('Start sent.')
      await this.saveNow().catch(() => this.save())
      this.emit()
      return this.snapshot()
    })
  }

  // ---------- limits ----------

  async setLimits(raw: RentalLimits): Promise<RentalState> {
    const limits = cleanLimits(raw)
    const rec = this.rec
    if (!rec || !this.live(rec)) throw new Error('Limits can be changed while the rental runs.')
    await this.moveLimits(rec, this.limitsFromNow(rec, limits))
    return this.snapshot()
  }

  async keepOneHour(): Promise<RentalState> {
    const rec = this.rec
    if (!rec || !this.live(rec)) return this.snapshot()
    const now = this.now()
    rec.ask = null
    rec.noAskUntil = now + HOUR
    this.save()
    if (this.dueAt(rec) < now + HOUR) {
      // Dollars that reach for the hour, with a cent to spare for the rounding.
      const dollars = Math.ceil((rec.prices.dollarsPerHour + this.feesToCome(rec)) * 100 + 1) / 100
      await this.moveLimits(rec, { limits: { hours: 1, dollars }, at: now, spent: this.spent(rec), stopsAt: now + HOUR })
    }
    this.emit()
    return this.snapshot()
  }

  /** New limits count once the rental has them. Until then the earlier end holds. */
  private async moveLimits(rec: RentalRecord, set: LimitsSet): Promise<void> {
    rec.pending = set
    await this.saveNow().catch(() => this.save())
    const link = this.link
    // One that is on its way with the old limits sees the new ones when it is back, and goes again.
    if (link.root !== null && this.canSsh(rec)) await this.job('arm', () => this.arm(rec, link))
    if (rec.pending === set) this.problem(rec, 'arm', 'The rental has not confirmed the new limits yet. Until it does, the earlier end counts. RulZ Render keeps trying.')
    this.emit()
  }

  /** Hands the rental the time it must stop itself, in its own clock, and reads back what it took. */
  private async arm(rec: RentalRecord, link: Link): Promise<void> {
    const on = (): boolean => this.link === link && this.rec === rec
    for (let n = 0; n < 4; n++) {
      const set = rec.pending ?? rec.held
      if (!set || !on()) return
      link.nextArmAt = this.now() + ARM_RETRY_MS
      const used = link.clockAhead
      const capAt = Math.floor(set.stopsAt / 1000 + used)
      let why: string
      try {
        const res = parseArm((await this.run(rec, link, armScript({ idleMinutes: IDLE_MINUTES, capAt }))).stdout)
        if (!on()) return
        if (res.clock !== null) link.clockAhead = res.clock - this.now() / 1000
        // Its clock is not where it was thought to be: the same time again, in the right clock.
        if (res.clock !== null && Math.abs(link.clockAhead - used) > 30) continue
        if (res.clock !== null && res.capAt === capAt) {
          // The time has moved there, also when the rental says that it cannot act on it: then Studio does.
          rec.held = set
          rec.armed = res.armed
          const moved = rec.pending === set
          if (moved) rec.pending = null
          if (moved || res.armed) this.problem(rec, 'arm', null)
          if (res.armed) {
            link.armWhy = ''
            this.addNote(`The rental stops itself at ${new Date(set.stopsAt).toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })}.`)
          }
          this.save()
        }
        // Set again while this one was on its way.
        if (rec.pending !== null && rec.pending !== set) continue
        if (rec.armed && rec.pending === null) return
        why = res.error ?? 'The rental did not confirm its limits.'
      } catch (e) {
        if (!on()) return
        why = this.say(e)
      }
      if (why !== link.armWhy) this.addNote(`The rental is not set to stop itself yet: ${why}`)
      link.armWhy = why
      return
    }
  }

  private checkLimits(rec: RentalRecord): void {
    const now = this.now()
    const link = this.link
    if (now >= this.dueAt(rec) && now >= this.nextEndAt) {
      this.nextEndAt = now + END_RETRY_MS
      const due = (): boolean => this.rec === rec && this.live(rec) && this.now() >= this.dueAt(rec)
      void this.job('limit', () =>
        this.inLine(async () => {
          if (!due()) return
          try {
            const set = rec.pending && rec.pending.stopsAt <= (rec.held?.stopsAt ?? Number.POSITIVE_INFINITY) ? rec.pending : rec.held
            await this.end(rec, 'stop', 'It reached its limit and was stopped.', this.limitCause(rec, set), due)
          } catch (e) {
            this.problem(rec, 'end', `It reached its limit, but could not be stopped: ${this.say(e)} RulZ Render tries again every half minute.`)
            this.emit()
          }
        })
      )
    }
    if (!rec.armed && rec.pending === null && link.sshSince !== null && now - link.sshSince >= ARM_LIMIT_MS) {
      this.problem(rec, 'arm', `The rental cannot stop itself (${link.armWhy || 'it did not confirm its limits'}). RulZ Render stops it at the limit instead, but only while the app runs.`)
    }
  }

  // ---------- the connection ----------

  private run(rec: RentalRecord, link: Link, script: string, timeoutMs = 60_000): Promise<{ stdout: string }> {
    return this.ssh.run(rec.instanceId ?? 0, script, { signal: link.abort.signal, timeoutMs })
  }

  /** Ends everything that hangs on the connection and starts from nothing. */
  private drop(): void {
    const l = this.link
    // A connection that drops now and then must not start that wait again each time.
    this.link = { ...newLink(), stalledMs: l.stalledMs, tried: l.tried }
    this.openedPort = null
    l.abort.abort()
    l.tunnel?.stop()
    l.keep?.end()
    l.keep?.kill()
    this.loras.stop()
  }

  /** The first word with the rental, and every few minutes again: where it is, its clock, and its watchdog. */
  private async contact(rec: RentalRecord, link: Link): Promise<void> {
    const p = parseProbe((await this.run(rec, link, probeScript())).stdout)
    if (this.link !== link) return
    if (!p.root.startsWith('/')) throw new SshError('transport', 'The rental gave no answer.')
    const now = this.now()
    link.root = p.root
    link.contactAt = now
    link.sshSince ??= now
    rec.lastSeenAt = now
    if (p.clock !== null) link.clockAhead = p.clock - now / 1000
    if (p.diskFreeBytes !== null) link.diskFree = p.diskFreeBytes
    this.problem(rec, 'ssh', null)
    this.problem(rec, 'boot', null)
    const cap = p.watchdog.capAt === null ? null : (p.watchdog.capAt - link.clockAhead) * 1000
    if (rec.held === null) {
      const stopsAt = cap !== null && cap > now ? cap : now + DEFAULT_RENTAL_LIMITS.hours * HOUR
      const hours = (stopsAt - now) / HOUR
      rec.held = { limits: { hours, dollars: hours * rec.prices.dollarsPerHour }, at: now, spent: this.spent(rec), stopsAt }
    }
    if (rec.armed && rec.pending === null && (!p.watchdog.running || cap === null || Math.abs(cap - rec.held.stopsAt) > 90 * SECOND)) {
      rec.armed = false
      link.nextArmAt = 0
      this.addNote('The rental has lost its limits; they are set again.')
    }
    if (rec.phase === 'starting') rec.phase = 'installing'
    this.save()
  }

  private sshFailed(rec: RentalRecord, link: Link, e: unknown): void {
    if (this.link !== link || this.disposed) return
    link.nextSshAt = this.now() + SSH_RETRY_MS
    if (e instanceof SshError && e.kind === 'hostkey') {
      // Never taken silently, also not after our own start: the user says whether it is the same rental.
      this.drop()
      rec.hostKeyChanged = true
      this.problem(rec, 'ssh', e.message)
    } else if (e instanceof SshError && (e.kind === 'auth' || e.kind === 'missing-ssh')) this.problem(rec, 'ssh', e.message)
    else this.addNote(`The rental: ${this.say(e)}`)
  }

  async forgetHostKey(): Promise<RentalState> {
    const rec = this.rec
    if (rec?.hostKeyChanged && rec.instanceId !== null) {
      this.ssh.forgetHostKey(rec.instanceId)
      rec.hostKeyChanged = false
      this.problem(rec, 'ssh', null)
      this.save()
      this.emit()
    }
    return this.snapshot()
  }

  /** Everything over ssh, one step after the other. */
  private async work(rec: RentalRecord, link: Link): Promise<void> {
    const on = (): boolean => this.link === link && this.rec === rec && !this.disposed
    try {
      const t = link.tunnel?.current()
      const cut = t !== undefined && !t.up && this.now() - Math.max(link.tunnelDownAt, link.contactAt) >= TUNNEL_DOWN_LOOK_MS
      if (link.root === null || cut || this.now() - link.contactAt >= CONTACT_EVERY_MS) await this.contact(rec, link)
      if (!on()) return
      if ((!rec.armed || rec.pending) && this.now() >= link.nextArmAt) void this.job('arm', () => this.arm(rec, link))
      this.loras.pump()
      if (rec.failedAt !== null) return
      const files = this.wanted(rec)
      if (rec.phase !== 'ready' || !link.installed || !files.every((f) => this.isThere(f))) await this.setup(rec, link, files)
      if (!on() || rec.failedAt !== null) return
      if (link.installed && (rec.phase === 'ready' || this.wanted(rec).every((f) => this.isThere(f)))) await this.comfy(rec, link)
    } catch (e) {
      this.sshFailed(rec, link, e)
    } finally {
      this.emit()
    }
  }

  /** Tells the rental that Studio is there; without it, it stops itself after a while. */
  private keepAlive(rec: RentalRecord, link: Link): void {
    const now = this.now()
    if (link.root === null || !this.canSsh(rec)) return
    if (!link.keep) {
      if (now < link.nextKeepAt) return
      link.nextKeepAt = now + 15 * SECOND
      let p: SshProcess
      try {
        p = this.ssh.open(rec.instanceId ?? 0, keepaliveLoopScript())
      } catch {
        return
      }
      link.keep = p
      link.keepAt = 0
      void p.done.then(() => {
        if (link.keep === p) link.keep = null
      })
    }
    if (now - link.keepAt < KEEP_EVERY_MS) return
    link.keepAt = now
    const working = (rec.phase !== 'ready' && rec.failedAt === null) || this.fetching(link) || this.loras.active() !== null
    link.keep.write(working ? WORK_LINE : KEEP_LINE)
    rec.lastSeenAt = now
  }

  // ---------- setup ----------

  private setupFailed(rec: RentalRecord, why: string): void {
    rec.failedAt = this.now()
    this.problem(rec, 'setup', `The setup stopped: ${why} The rental goes on costing money: try again, or destroy it.`)
    this.save()
  }

  /** One look at the setup on the rental, and the next push when nothing works there. The workers live on the rental. */
  private async setup(rec: RentalRecord, link: Link, files: readonly ManifestFile[]): Promise<void> {
    const st = parseStatus((await this.run(rec, link, setupStatusScript(this.steps, files))).stdout)
    // Cut off in the middle: says nothing.
    if (this.link !== link || !st.complete || st.steps.length !== this.steps.length) return
    if (st.diskFreeBytes !== null) link.diskFree = st.diskFreeBytes
    link.installed = st.steps.every((s) => s.state === 'done')
    let moved = false
    let again = ''
    if (rec.phase !== 'ready') link.tried.clear()
    for (const f of st.files) {
      const k = keyOf(f)
      const was = link.files.get(k)
      if (f.state === 'done' && was && was.state !== 'done') moved = true
      link.files.set(k, f)
      if (f.state === 'running' || f.state === 'failed') link.tried.add(k)
      // A file that starts again from nothing is paid for again, so what is new is added and never taken away.
      let before = rec.seenBytes[k] ?? 0
      // Just put in its place: a look in between saw no bytes, but nothing was fetched again.
      if (f.state === 'done' && before === 0 && link.again.get(k) === f.bytes) before = f.bytes
      if (f.bytes > before) rec.downBytes += f.bytes - before
      if (f.bytes !== rec.seenBytes[k]) rec.seenBytes[k] = f.bytes
      // Only once more of it comes: a file that is just put in its place has no bytes for a moment either.
      if (f.state === 'done') link.again.delete(k)
      else if (f.bytes < before) link.again.set(k, before)
      else if (f.bytes > before && link.again.delete(k)) again = f.name
      if (f.bytes > before) {
        const so = link.fetched.get(k) ?? { got: 0, counted: 0 }
        so.got += f.bytes - before
        link.fetched.set(k, so)
        if (so.got <= f.size * FETCHES_THAT_COUNT && so.got - so.counted >= f.size * STEP_THAT_COUNTS) {
          so.counted = so.got
          moved = true
        }
      }
    }
    if (again) this.tighten(rec, `${again} is downloaded again`)
    const open = files.filter((f) => !this.isThere(f))
    const now = this.now()
    if (moved || rec.phase !== 'ready' || !open.length) link.stalledMs = 0
    else if (now - link.lookedAt <= LOOKS_APART_MS) link.stalledMs += Math.max(0, now - link.lookedAt)
    link.lookedAt = now
    if (moved) this.downloadMoved(rec, link)
    // With nothing left to fetch, a worker that is just ending is no work any more: it must not keep the rental busy.
    link.downloading = st.downloadRunning && open.length > 0
    const phase = link.installed ? 'downloading' : 'installing'
    if (rec.phase !== 'ready' && rec.phase !== phase) {
      rec.phase = phase
      this.save()
    }
    link.stepName = this.steps.find((s) => st.steps.find((x) => x.name === s.name)?.state !== 'done')?.label ?? ''

    if (!link.installed && !st.installRunning) {
      const broken = st.steps.find((s) => s.state === 'failed')
      if (link.installs >= 2) return this.setupFailed(rec, broken?.reason ?? 'The installation ended before it was finished.')
      link.installs++
      if (!rec.installCounted) {
        rec.installCounted = true
        rec.downBytes += INSTALL_BYTES
        this.save()
      }
      if (broken) this.addNote(`${broken.reason ?? `The step ${broken.name} failed.`} Trying once more.`)
      const r = parseLaunchResult((await this.run(rec, link, installScript(this.deps.manifest.pins, this.deps.constraints))).stdout)
      if (this.link !== link) return
      this.addNote(`Install: ${r?.result ?? 'no answer'}.`)
    }
    // A download that runs takes no new files and no new links: what is open goes out when it has ended.
    if (open.length && !st.downloadRunning && this.now() >= link.nextDownloadAt) await this.download(rec, link, open, files.length - open.length)
  }

  /** Something new arrived: that is work, so the question is taken back at once. It could act before the next tick. */
  private downloadMoved(rec: RentalRecord, link: Link): void {
    link.movedAt = this.now()
    if (rec.phase !== 'ready') return
    this.lastOpenAt = this.now()
    if (!rec.ask) return
    rec.ask = null
    this.save()
    this.emit()
  }

  /** Whether a download runs that is worth keeping the rental for. */
  private fetching(link: Link): boolean {
    return link.downloading && this.now() - link.movedAt < DOWNLOAD_STALLED_MS
  }

  private async download(rec: RentalRecord, link: Link, open: readonly ManifestFile[], done: number): Promise<void> {
    const failed = open.map((f) => link.files.get(keyOf(f))).find((f) => f?.state === 'failed')
    if (failed) link.downloadWhy = `${failed.name}: ${failed.reason ?? 'the download failed.'}`
    if (done > link.filesDone) link.downloads = 0
    link.filesDone = done
    const giveUp = (why: string): void => {
      if (rec.phase !== 'ready') return this.setupFailed(rec, why)
      // It renders already: the jobs that need the file wait, the others go on.
      link.downloadWhy = why
      link.downloads = 0
      link.nextDownloadAt = this.now() + DOWNLOAD_PAUSE_MS
      this.addNote(why)
    }
    if (link.downloads >= 3) return giveUp(link.downloadWhy || 'The downloads ended before they were finished.')
    link.downloads++
    const items: DownloadItem[] = []
    let needsUser = ''
    link.noLink.clear()
    for (const k of open.map(keyOf)) {
      // Its first try: the time before it was for other files.
      if (!link.tried.has(k)) link.stalledMs = 0
      link.tried.add(k)
    }
    for (const f of open) {
      let url: string
      try {
        // Signed right before it is used: such a link expires.
        url = f.gated ? await this.linkFor(f) : fileUrl(f)
      } catch (e) {
        const why = this.say(e)
        if (this.link !== link) return
        link.noLink.set(keyOf(f), why)
        if (e instanceof HfLinkError && e.needsUser) {
          if (rec.phase !== 'ready') return giveUp(why)
          // The other files do not need it, and the jobs that use them can run.
          needsUser ||= why
        }
        link.downloadWhy = why
        this.addNote(why)
        continue
      }
      items.push({ folder: f.folder, name: f.name, url, size: f.size, sha256: f.sha256 })
    }
    if (this.link !== link) return
    if (!items.length) {
      if (needsUser) return giveUp(needsUser)
      link.nextDownloadAt = this.now() + 30 * SECOND
      return
    }
    let script: string
    try {
      script = downloadScript(items)
    } catch (e) {
      return giveUp(this.say(e))
    }
    const r = parseLaunchResult((await this.run(rec, link, script)).stdout)
    if (this.link !== link) return
    link.downloading = r?.result === 'started' || r?.result === 'already-running'
    this.addNote(`Download of ${items.length} ${items.length === 1 ? 'file' : 'files'}: ${r?.result ?? 'no answer'}.`)
  }

  private async linkFor(f: ManifestFile): Promise<string> {
    const token = await this.deps.secrets.hfToken()
    if (!token) throw new HfLinkError(`${f.name} needs a Hugging Face token. Add yours first.`, true)
    return signedLink(f, token.value, this.deps.hfFetch)
  }

  /** Before money is spent: the user's token really opens every file that needs it. */
  private async checkGated(files: readonly ManifestFile[]): Promise<void> {
    for (const f of files) if (f.gated) await this.linkFor(f)
  }

  async retrySetup(): Promise<RentalState> {
    const rec = this.rec
    if (rec && this.live(rec) && (rec.failedAt !== null || rec.problems.comfy || this.tooLongDown(rec))) {
      rec.failedAt = null
      rec.ask = null
      this.downMs = 0
      this.problem(rec, 'setup', null)
      this.problem(rec, 'comfy', null)
      Object.assign(this.link, {
        installs: 0,
        downloads: 0,
        nextDownloadAt: 0,
        downloadWhy: '',
        movedAt: this.now(),
        stalledMs: 0,
        comfySince: null,
        comfyUp: false,
        nextComfyAt: 0,
        comfyFails: 0,
        nextSshAt: 0
      } satisfies Partial<Link>)
      this.addNote('The setup is tried again.')
      this.save()
      this.emit()
    }
    return this.snapshot()
  }

  /** Starts ComfyUI and the tunnel, and asks through it whether ComfyUI answers. */
  private async comfy(rec: RentalRecord, link: Link): Promise<void> {
    const failed = (why: string): void => {
      if (rec.phase !== 'ready') this.setupFailed(rec, why)
      else this.problem(rec, 'comfy', `ComfyUI on the rental does not answer. ${why} RulZ Render keeps trying.`)
    }
    if (!link.comfyUp && this.now() >= link.nextComfyAt) {
      link.comfySince ??= this.now()
      link.nextComfyAt = this.now() + COMFY_RETRY_MS
      const r = parseLaunchResult((await this.run(rec, link, startComfyScript({ waitSeconds: 60 }), 150_000)).stdout)
      if (this.link !== link) return
      this.addNote(`ComfyUI: ${r ? `${r.result} ${r.detail}`.trim() : 'no answer'}.`)
      if (r?.result === 'not-installed') link.installed = false
      const why = r?.result === 'not-up' && r.detail ? r.detail : r?.result === 'failed-to-start' || r?.result === 'not-installed' ? 'ComfyUI could not be started.' : ''
      if (why && ++link.comfyFails >= 2) failed(why)
      if (rec.failedAt !== null) return
      if (!link.tunnel) this.openTunnel(rec, link)
      link.nextProbeAt = 0
    }
    const late = link.comfySince !== null && this.now() - link.comfySince >= COMFY_LIMIT_MS
    const t = link.tunnel?.current()
    if (!t?.up || t.localPort === null) {
      if (late) failed('The connection to it could not be made.')
      return
    }
    if (this.now() < link.nextProbeAt) return
    link.nextProbeAt = this.now() + (link.connected ? COMFY_PROBE_MS : 0)
    const ok = await this.deps.comfyProbe(`http://127.0.0.1:${t.localPort}`).catch(() => false)
    if (this.link !== link) return
    if (!ok) {
      link.probeFails++
      // One slow answer while it loads a model is not a lost connection.
      if (link.probeFails >= 2) link.connected = false
      if (link.probeFails >= 4) link.comfyUp = false
      if (late) failed('It did not answer for 5 minutes.')
      return
    }
    // The tunnel can have dropped while the answer was on its way.
    link.connected = link.tunnel?.current().up === true
    Object.assign(link, { comfyUp: true, comfySince: null, comfyFails: 0, probeFails: 0 } satisfies Partial<Link>)
    this.problem(rec, 'comfy', null)
    if (rec.phase !== 'ready') {
      rec.phase = 'ready'
      rec.readyAt = this.now()
      this.addNote('ComfyUI answers: the rental is ready.')
      this.save()
    }
  }

  private openTunnel(rec: RentalRecord, link: Link): void {
    const t = this.deps.tunnel(this.ssh, rec.instanceId ?? 0, rec.lastPort)
    link.tunnel = t
    link.tunnelDownAt = this.now()
    t.onState((s) => {
      if (this.link !== link || this.rec !== rec) return
      if (s.up && s.localPort !== null) {
        link.nextProbeAt = 0
        this.openedPort = s.localPort
        if (rec.lastPort !== s.localPort) {
          rec.lastPort = s.localPort
          this.save()
        }
      } else {
        if (s.error) this.addNote(`The connection to ComfyUI: ${s.error}`)
        link.tunnelDownAt = this.now()
        link.connected = false
      }
      this.emit()
    })
    t.start()
  }

  // ---------- files ----------

  addChoices(raw: RentalChoice[]): Promise<RentalState> {
    return this.inLine(async () => {
      const rec = this.rec
      if (!rec || rec.phase !== 'ready') throw new Error('Models can be added once the rental is ready.')
      const { choices, files } = this.selection(raw, 1)
      await this.checkGated(files).catch((e) => {
        throw this.error(e)
      })
      if (this.rec !== rec || rec.phase !== 'ready') throw new Error('The rental is not ready any more.')
      this.addFiles(rec, files)
      rec.choices = [...rec.choices, ...choices.filter((c) => !rec.choices.some((x) => x.recipeId === c.recipeId && x.variantId === c.variantId))]
      // Somebody is here and has plans for it.
      rec.ask = null
      this.lastOpenAt = this.now()
      this.save()
      this.emit()
      return this.snapshot()
    })
  }

  /** Makes sure that there is room and money for more files, and has them downloaded. Throws a sentence when not. */
  private addFiles(rec: RentalRecord, files: readonly ManifestFile[]): void {
    const wanted = this.wanted(rec)
    const have = new Set(wanted.map(keyOf))
    const more = files.filter((f) => !have.has(keyOf(f)))
    if (!more.length) return
    const free = this.link.diskFree
    if (free !== null) {
      const bytes = more.reduce((n, f) => n + f.size, 0)
      const coming = wanted.reduce((n, f) => n + (this.isThere(f) ? 0 : Math.max(0, f.size - (rec.seenBytes[keyOf(f)] ?? 0))), 0)
      if (bytes + coming + KEEP_FREE_BYTES > free) {
        throw new Error(`The disk of the rental is too small for ${more.length === 1 ? more[0].name : 'these models'}: ${gb(bytes)} are needed and ${gb(Math.max(0, free - coming - KEEP_FREE_BYTES))} are free.`)
      }
    }
    const set = this.limitsWith(rec, more)
    rec.extraFiles = [...rec.extraFiles, ...more.map(keyOf)]
    if (set) {
      rec.pending = set
      this.link.nextArmAt = 0
    }
    Object.assign(this.link, { downloads: 0, nextDownloadAt: 0, downloadWhy: '', movedAt: this.now(), stalledMs: 0 } satisfies Partial<Link>)
    this.save()
  }

  /** A job may name a file with `\`; the list uses `/`. */
  private listed(ref: RentalFileRef): ManifestFile | undefined {
    return this.byKey.get(`${ref.folder}/${ref.file.split('\\').join('/')}`)
  }

  canHave(ref: RentalFileRef): boolean {
    return this.listed(ref) !== undefined
  }

  fileSize(serverId: string, ref: RentalFileRef): number | undefined {
    const rec = this.rec
    if (!rec || serverId !== RENTAL_SERVER_PREFIX + rec.label) return undefined
    const f = this.listed(ref)
    if (f) return this.isThere(f) ? f.size : undefined
    return ref.folder === 'loras' ? this.loras.size(ref.file) : undefined
  }

  files(serverId: string, refs: readonly RentalFileRef[]): RentalFiles {
    const off = this.unavailable(serverId)
    if (off) return { state: off.state === 'wait' ? 'wait' : 'refuse', reason: off.reason }
    const rec = this.rec
    if (!rec) return { state: 'refuse', reason: 'This rental is gone.' }
    // All names first: when one file can never come, nothing is started for the others.
    for (const r of refs) {
      if (this.listed(r)) continue
      if (r.folder !== 'loras') return { state: 'refuse', reason: `${oneLine(r.file, 120)} is not one of the model files a rental can get. Run this on your own card.` }
      if (remoteName(r.file) === null) return { state: 'refuse', reason: `The LoRA name ${oneLine(r.file, 120)} cannot be used on a rental.` }
    }
    let result: RentalFiles = { state: 'ready' }
    for (const r of refs) {
      const f = this.listed(r)
      const a = f ? this.modelFile(rec, f) : this.loras.ask(r.file)
      if (a.state === 'refuse') return a
      if (result.state === 'ready') result = a
    }
    return result
  }

  private modelFile(rec: RentalRecord, f: ManifestFile): RentalFiles {
    if (this.isThere(f)) return { state: 'ready' }
    try {
      this.addFiles(rec, [f])
    } catch (e) {
      return { state: 'refuse', reason: this.say(e) }
    }
    const link = this.link
    const seen = link.files.get(keyOf(f))
    const own = link.noLink.get(keyOf(f)) ?? (seen?.state === 'failed' ? seen.reason : undefined)
    if (link.stalledMs >= DOWNLOAD_HOPELESS_MS && link.tried.has(keyOf(f))) {
      return {
        state: 'refuse',
        reason: `${f.name} could not be downloaded to the rental for ${DOWNLOAD_HOPELESS_MS / MINUTE} minutes: ${own ?? (link.downloadWhy || 'nothing arrived.')} RulZ Render goes on trying while the rental runs. Start the job again once the model is there.`
      }
    }
    const why = link.noLink.get(keyOf(f)) ?? (link.downloading ? '' : link.downloadWhy)
    if (why) return { state: 'wait', reason: `A download to the rental failed and is tried again: ${why}` }
    return { state: 'wait', reason: `Downloading ${f.name} to the rental, ${Math.floor(((link.files.get(keyOf(f))?.bytes ?? 0) / f.size) * 100)} %` }
  }

  // ---------- for the server list and the queue ----------

  server(): ServerConfig | undefined {
    const rec = this.rec
    // Only an address this run of Studio has opened itself: the one of an earlier run can be another program's by now.
    if (!rec || rec.phase !== 'ready' || this.openedPort === null) return undefined
    const id = RENTAL_SERVER_PREFIX + rec.label
    return { id, name: `Rental ${rec.gpuName}`.trim(), url: `http://127.0.0.1:${this.openedPort}`, source: 'rental', enabled: true, machineId: id }
  }

  unavailable(serverId: string): ReturnType<RentalService['unavailable']> {
    if (!isRentalServerId(serverId)) return null
    // Nothing may fail before it is certain that the rental is gone.
    if (!this.begun || this.lost) return { state: 'wait', reason: 'RulZ Render is looking for the rental.' }
    const rec = this.rec
    if (!rec || rec.gone || serverId !== RENTAL_SERVER_PREFIX + rec.label) return { state: 'gone', reason: 'This rental is gone.' }
    switch (rec.phase) {
      case 'stopped':
        return { state: 'gone', reason: 'The rental is stopped.' }
      case 'ending':
        return { state: 'gone', reason: rec.endAction === 'destroy' ? 'The rental is being destroyed.' : 'The rental is being stopped.' }
      case 'ready':
        if (this.tooLongDown(rec)) {
          return { state: 'down', reason: `ComfyUI on the rental could not be reached for ${DOWN_MS / MINUTE} minutes. RulZ Render goes on trying while the rental runs. Start the job again once it is connected.` }
        }
        if (!this.link.connected) return { state: 'wait', reason: 'The connection to the rental is being made again.' }
        if (this.now() >= this.dueAt(rec) - LAST_JOBS_MS) return { state: 'wait', reason: 'The rental is about to reach its limit. Give it more time on the Rental page to go on.' }
        return null
      case 'installing':
      case 'downloading':
        return { state: 'wait', reason: rec.failedAt !== null ? 'The setup of the rental stopped. Try it again on the Rental page.' : 'The rental is being set up.' }
      default:
        return { state: 'wait', reason: 'The rental is starting.' }
    }
  }

  jobsChanged(): void {
    const rec = this.rec
    if (!rec || rec.phase !== 'ready' || this.jobsOf(rec).open === 0) return
    this.lastOpenAt = this.now()
    if (!rec.ask) return
    rec.ask = null
    this.save()
    this.emit()
  }

  quitInfo(): { label: string; dollarsPerHour: number; stopsAt: number | null; selfStopArmed: boolean; openJobs: number } | null {
    const rec = this.rec
    if (!rec || rec.phase === 'stopped' || rec.phase === 'unresolved') return null
    if (rec.phase === 'ending' && rec.billing !== 'running') return null
    const live = this.live(rec)
    return {
      label: rec.label,
      dollarsPerHour: rec.prices.dollarsPerHour,
      stopsAt: live && rec.held ? this.dueAt(rec) : null,
      selfStopArmed: live && rec.armed,
      openJobs: this.rest ? this.jobsOf(rec).open : 0
    }
  }

  // ---------- the work is done: what now? ----------

  private askStep(rec: RentalRecord): void {
    const now = this.now()
    const j = this.jobsOf(rec)
    // Jobs that wait for a setup that failed cannot run, so they do not keep it: it would bill until its limit.
    const failed = rec.failedAt !== null && rec.phase !== 'ready'
    if (!failed && (j.open > 0 || this.fetching(this.link))) this.lastOpenAt = now
    let due: number | null = null
    if (failed) due = (rec.failedAt ?? now) + ASK_AFTER_FAILURE_MS
    else if (rec.phase === 'ready' && j.open === 0 && !this.fetching(this.link)) due = Math.max(rec.readyAt ?? now, this.lastOpenAt) + (j.done > 0 ? ASK_AFTER_WORK_MS : ASK_WITHOUT_WORK_MS)
    if (due === null || now < rec.noAskUntil) {
      if (rec.ask) {
        rec.ask = null
        this.save()
      }
      return
    }
    const action = j.missing > 0 ? 'stop' : 'destroy'
    if (!rec.ask) {
      if (now < due) return
      rec.ask = { since: now, actsAt: now + ASK_MS, action, missing: j.missing }
      this.addNote(`${failed ? 'The setup failed' : 'The work is done'}: without an answer the rental is ${action === 'stop' ? 'stopped' : 'destroyed'} in ${RENTAL_ASK_MINUTES} minutes.`)
      this.save()
      return
    }
    if (rec.ask.action !== action || rec.ask.missing !== j.missing) {
      Object.assign(rec.ask, { action, missing: j.missing })
      this.save()
    }
    if (now < rec.ask.actsAt || now < this.nextEndAt) return
    this.nextEndAt = now + END_RETRY_MS
    const ask = rec.ask
    // Asked again right before it goes out: a job or a lost result can have come in between.
    const still = (): boolean => {
      const n = this.jobsOf(rec)
      return this.rec === rec && rec.ask === ask && (failed ? rec.failedAt !== null : n.open === 0) && (action === 'stop' || n.missing === 0)
    }
    void this.job('ask', () =>
      this.inLine(async () => {
        if (!still()) return
        const what = action === 'stop' ? 'stopped' : 'destroyed'
        try {
          await this.end(rec, action, `${failed ? 'The setup had failed' : 'The work was done'} and nobody answered for ${RENTAL_ASK_MINUTES} minutes, so the rental was ${what}.`, 'no-answer', still)
        } catch (e) {
          this.problem(rec, 'end', `The rental could not be ${what}: ${this.say(e)} RulZ Render tries again every half minute.`)
          this.emit()
        }
      })
    )
  }

  /** Nothing acts while Studio is closed or the PC sleeps, and nothing acts at once when it is back. */
  private renewAsk(rec: RentalRecord): void {
    const now = this.now()
    if (!rec.ask || rec.ask.actsAt > now) return
    rec.ask = { ...rec.ask, since: now, actsAt: now + ASK_MS }
    this.save()
  }

  // ---------- begin, tick, end ----------

  async begin(rest: RentalDeps): Promise<void> {
    if (this.rest) return
    this.rest = rest
    try {
      const loaded = await this.file.load()
      const now = this.now()
      this.lastOpenAt = now
      this.lastTickAt = now
      if (loaded.state === 'damaged') {
        this.lost = true
        this.notice = 'RulZ Render could not read its notes about a rental (rental.json) and looks on your vast.ai account.'
        this.addNote(this.notice)
      } else if (loaded.rental?.gone) {
        // That was said once.
        await this.saveNow().catch(() => this.save())
      } else if (loaded.rental) {
        const rec = loaded.rental
        this.rec = rec
        if (rec.phase === 'renting' || rec.phase === 'settling') {
          this.settle(rec, 'RulZ Render was closed while the rent request was open. It may have been rented: the app looks for it on your vast.ai account.')
          await this.saveNow().catch(() => this.save())
        }
        this.renewAsk(rec)
      }
      await this.localFacts()
    } catch (e) {
      this.addNote(`The rental could not be read: ${this.say(e)}`)
    }
    if (this.disposed) return
    this.begun = true
    this.stopTicking = (this.deps.timers ?? realTimers).every(TICK_MS, () => this.tick())
    this.tick()
    this.emit()
  }

  private tick(): void {
    if (this.disposed) return
    try {
      this.tickNow()
    } catch (e) {
      this.addNote(`Something went wrong: ${this.say(e)}`)
    }
  }

  /** Adds up the time the rental costs money without taking a job. Time the PC slept or had no internet does not count. */
  private watchDown(rec: RentalRecord, passed: number): void {
    this.backMs = this.link.connected ? this.backMs + Math.max(0, passed) : 0
    if (rec.phase !== 'ready' || this.backMs >= BACK_MS) this.downMs = 0
    // An upload that gets on shows that it is there; on a slow line it can leave no room for an answer of ComfyUI.
    else if (!this.link.connected && this.now() - this.loras.movedAt > UPLOAD_MOVES_MS && passed <= LOOKS_APART_MS && !isDown(this.vastStatus) && this.now() - this.vastAt <= VAST_FRESH_MS) this.downMs += Math.max(0, passed)
  }

  private tooLongDown(rec: RentalRecord): boolean {
    return rec.phase === 'ready' && !this.link.connected && this.downMs >= DOWN_MS
  }

  private tickNow(): void {
    const now = this.now()
    const passed = now - this.lastTickAt
    const slept = passed >= SLEPT_MS
    this.lastTickAt = now
    if (this.lost) {
      if (now < this.nextLostAt) return
      this.nextLostAt = now + LOST_EVERY_MS
      // Its sentence is in the notice.
      void this.job('lost', () => this.inLine(async () => (this.lost ? this.findLost().catch(() => undefined) : undefined)))
      return
    }
    const rec = this.rec
    if (this.dirty) this.save()
    if (!rec || rec.phase === 'renting' || rec.gone) return
    if (rec.phase === 'settling' || rec.phase === 'unresolved') {
      if (now >= this.nextSettleAt) void this.job('settle', () => this.settleLook(rec))
      return
    }
    if (slept) this.renewAsk(rec)
    if (now >= this.nextPollAt) void this.job('poll', () => this.poll(rec))
    if (now - this.creditAt >= CREDIT_EVERY_MS) this.accountFacts()
    if (this.live(rec)) {
      this.checkLimits(rec)
      if (rec.phase === 'starting' && now - rec.bootAt >= BOOT_LIMIT_MS) {
        // a machine that took long to start gets its ten minutes to answer, too
        const up = this.upSince === null ? null : now - this.upSince
        this.problem(
          rec,
          'boot',
          up !== null
            ? up < BOOT_LIMIT_MS
              ? null
              : 'The rental could not be reached for 10 minutes. Destroy it so that it costs nothing more, and ignore this machine so that it is not offered again. RulZ Render keeps trying.'
            : 'vast.ai has been starting this machine for 10 minutes. Some are only slow, and RulZ Render goes on waiting; or destroy it, so that it costs nothing more, and rent another one.'
        )
      }
      const link = this.link
      if (this.canSsh(rec) && now >= link.nextSshAt) void this.job('work', () => this.work(rec, link))
      this.keepAlive(rec, link)
      this.watchDown(rec, passed)
      if (rec.phase === 'ready' && link.connected && passed <= LOOKS_APART_MS) this.loras.passed(Math.max(0, passed))
      this.askStep(rec)
      if (now - this.savedAt >= SAVE_EVERY_MS) this.save()
    }
    this.emit()
  }

  async dispose(): Promise<void> {
    if (this.disposed) return
    this.disposed = true
    this.stopTicking?.()
    this.drop()
    if (this.rec && !this.lost) this.save()
    // Requests to vast.ai cannot be called back; what they answer is found out at the next start.
    let off = (): void => undefined
    const limit = new Promise<void>((resolve) => {
      off = (this.deps.timers ?? realTimers).after(DISPOSE_MS, resolve)
    })
    await Promise.race([this.idle(), limit])
    off()
  }

  // ---------- machine lists ----------

  private async lists(run: () => Promise<MachineLists>): Promise<MachineLists> {
    try {
      const l = await run()
      return { ...l, error: l.error === null ? null : this.say(l.error) }
    } catch (e) {
      throw this.error(e)
    }
  }
  machines(): Promise<MachineLists> {
    return this.lists(() => this.deps.machines.read())
  }
  ignoreMachine(req: MarkMachineRequest): Promise<MachineLists> {
    return this.lists(() => this.deps.machines.ignore(req))
  }
  unignoreMachine(machineId: number): Promise<MachineLists> {
    return this.lists(() => this.deps.machines.unignore(machineId))
  }
  favoriteMachine(req: MarkMachineRequest): Promise<MachineLists> {
    return this.lists(() => this.deps.machines.favorite(req))
  }
  unfavoriteMachine(machineId: number): Promise<MachineLists> {
    return this.lists(() => this.deps.machines.unfavorite(machineId))
  }
}

export function createRentalService(deps: RentalServiceDeps): RentalService {
  return new RentalManager(deps)
}
