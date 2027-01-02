// The scheduler: turns batches into jobs, feeds them to the ComfyUI servers under the feed and RAM rules, follows
// them through the servers' events, files the pictures in the library, and recovers after a restart.
import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import {
  CLIP_REF_RE,
  TEST_MAX_CELLS,
  clipUploadName,
  inputUploadName,
  type ApiGraph,
  type BatchRequest,
  type ClipInfo,
  type ClipRef,
  type InputRef,
  type Job,
  type JobSettings,
  type JobListRequest,
  type LibraryItem,
  type OtherJob,
  type ParamKey,
  type RecipeVariant,
  type ServerConfig,
  type ServerStatus
} from '@shared/types'
import {
  ComfyHttpError,
  type ComfyClient,
  type ComfyEvent,
  type HistoryEntry,
  type HistoryOutputFile,
  type QueueState,
  type Scheduler,
  type SchedulerDeps,
  type ServerHandle,
  type SystemStats
} from '../contracts'
import type { RetryRequest } from '@shared/ipc'
import { uploadExtraMs, type StudioComfyClient } from '../comfy/client'
import { jobInputRefs } from '../recipes/build'
import { isRentalServerId, type RentalJobs, type RentalService } from '../rental/contract'
import { makeId, normalizeSeed, seedFor } from './ids'
import { loadState, saveState, type Persisted, type PersistedStop, type Speed } from './jobs'
import { EXTEND_OVERLAP, VIDEO_FPS, extendProblem, extendedFrames, isRtx50 } from '@shared/video'
import { WORKFLOW_COUNT_MAX, WORKFLOW_FAMILY, WORKFLOW_RECIPE_ID } from '@shared/workflows'
import { readMp4Facts } from '../workflows/mp4'
import { WORKFLOW_NOT_RENTED, isWorkflowJob, type WorkflowRunner } from '../workflows/runner'
import { outputsOf } from '../workflows/savers'
import { blocker, pickServer, type PickCandidate, type PickRequest } from './pick'
import { cleanGpuName, describeComfyError, errMsg, hostKey, sleep, sniffExt, toGiB, wholeFile, WSL_POOL } from './util'

/** What a render queue that has run empty did: for the job note (one per queue, not one per picture). */
export interface QueueDone {
  /** Jobs that ended done / failed since the queue was last empty (cancelled ones are not counted). */
  done: number
  failed: number
  /** The earliest start (startedAt, else createdAt; ms) of those jobs, and when the queue ran empty (ms). */
  startedAt: number
  endedAt: number
  /** Ids of the first and the last of those jobs to end. */
  firstId: string
  lastId: string
}

export interface SchedulerExtras {
  /** Called once each time the queue runs empty: after a job ends and no job is left unfinished. Not called when the
   *  last job to end was cancelled (you emptied the queue yourself). A job still waiting (for a server that is off, say)
   *  keeps the queue from being empty. The tally lives in memory only: when the app quits with work
   *  unfinished (nothing is reported then), jobs that ended before the quit are not counted after the restart, so the
   *  next call counts only what ends after it (low, never twice, as each job ends once). Errors thrown are ignored. */
  onQueueDone?: (r: QueueDone) => void
  /** Builds and measures the jobs of workflow forms. Without it no such job can run. */
  workflows?: WorkflowRunner
  /** The rented card. Its unavailable() must say 'wait', never 'gone', until it has read its own state after a start:
   *  'gone' and 'down' fail the jobs. Without it, jobs of a rental wait. */
  rental?: Pick<RentalService, 'unavailable' | 'files' | 'fileSize' | 'jobsChanged'>
  /** Reads the LoRAs of a server (for a rental: those of this PC), so that loraInfo knows them. Asked before a job with a
   *  LoRA nobody has listed in this run is built: the kind of LoRA decides which node loads it. */
  readLoras?: (serverId: string) => Promise<unknown>
  /** Whether a LoRA test is still in the test list. Its pictures are then not queued again one by one: the test names
   *  each by its job's id. Without it every test counts as listed. */
  hasTest?: (testId: string) => boolean
  /** Tries to read a finished job's history before falling back to the file name (default 6). */
  collectAttempts?: number
  /** Wait between those tries, ms (default 2000, so about 10 s in all). */
  collectRetryMs?: number
  /** The client's POST /prompt timeout, ms (default 10 s): an abandoned POST may land until then. */
  postTimeoutMs?: number
  /** How long stop() waits for collects and polls in flight, ms (default 5 s). */
  stopWaitMs?: number
  /** Wait before a job whose input upload failed (network, 5xx) is tried again, ms (default 10 s). */
  uploadRetryMs?: number
  /** Longest time all of one job's input uploads may take before the job goes back to waiting, ms (default 120 s). */
  uploadTimeoutMs?: number
}

/** The scheduler as created here: stop() resolves once work in flight has settled (or after stopWaitMs), so the caller
 *  can close the library after it. */
export type StudioScheduler = Omit<Scheduler, 'stop'> & {
  stop(): Promise<void>
  /** Queues the jobs of a workflow form, each with its final values. Kept off the Scheduler contract on purpose: what
   *  the phone can reach has no way to make such a job. */
  submitWorkflow(req: { jobs: JobSettings[]; gpu: string }): { batchId: string; jobIds: string[] }
  /** What the rental's manager asks about the jobs of one rental (RentalDeps.jobs). */
  rentalJobs(serverId: string): RentalJobs
}

/** /system_stats with unknown RAM figures as undefined (the parser gives NaN for a missing field). */
type Stats = Omit<SystemStats, 'ramTotalGiB' | 'ramFreeGiB'> & { ramTotalGiB?: number; ramFreeGiB?: number }

const known = (x: number | undefined): number | undefined => (typeof x === 'number' && Number.isFinite(x) ? x : undefined)

/** Wildcard machine key: a reservation whose server is not known counts on every machine (the safe side). */
const ANY_MACHINE = '*'

/** RAM set aside for a load that may be in progress. */
interface Reservation {
  gib: number
  serverId: string
  /** hostKey() of the server's machine when the reservation was made. */
  machine: string
  name: string
  /** Stats ticket current at the job's first progress: released by a later successful read on the same machine. */
  afterTicket?: number
}

interface ServerRt {
  handle: ServerHandle
  disconnect?: () => void
  polled: boolean
  online: boolean
  error?: string
  /** Since when it has not answered. */
  silentAt?: number
  /** It had anything to do when it was last heard of, from any program. */
  atWork?: boolean
  checkedAt: number
  stats?: Stats
  queue?: QueueState
  /** Studio's record of the model set the server holds: set only when a Studio job with these models succeeded. */
  held?: string
  /** The prompt whose success set `held`; affinity is believed only while it is the server's latest finished one. */
  heldPrompt?: string
  /** comfyui_version + argv from /system_stats: a change means another server process. */
  ident?: string
  /** Bumped whenever the record is cleared or the socket changes state: a proof taken before is void. */
  heldEpoch: number
  /** The prompt this server's socket last saw executing (preview frames carry no prompt id). */
  lastPromptId?: string
  needsReconcile: boolean
  sawClose: boolean
  orphans: ComfyEvent[]
  /** Consecutive polls in which a tracked job was in neither queue list. */
  misses: Map<string, number>
}

/** What a workflow job meets on one server. */
interface WorkflowFit {
  /** Node classes the server lacks. */
  missing: string[]
  ramNeedGiB: number
  /** Why the job must be the only Studio job on the machine, if it must. */
  alone?: string
  /** The server could not be asked. */
  error?: string
}

interface Built {
  graph: ApiGraph
  modelKey: string
  models?: { folder: string; file: string }[]
  /** The input refs to upload before sending. Undefined for a graph restored from jobs.json (not kept there): such a
   *  job is built again before it is sent anew, so its inputs are uploaded again. */
  inputs?: (InputRef | ClipRef)[]
}

/** A retried workflow run keeps the choices its first job made in `{a|b}` texts, which come from that job's id. It is kept
 *  in jobs.json; types.ts has no place for it. */
type RetriedJob = Job & { pickId?: string }

/** Everything the queue takes from the recipe of a job. planOf() is the only place that looks a recipe up. */
interface Plan {
  label: string
  family: string
  /** Tags every picture of this kind gets, before the request's own. */
  tags: string[]
  /** Whether a batch writes a seed into the job's values (a plain upscale has none). */
  takesSeed: boolean
  previewMethod?: string
  /** The chosen variant's memory figures and card rules. Undefined: the recipe has no such variant. */
  variant?: Pick<RecipeVariant, 'ramGiB' | 'vramMiB' | 'prefersNvfp4' | 'requiresRtx50'>
  /** The node whose files are the result. */
  output: { node: string; kind: 'image' | 'video' }
  /** The job of a workflow form: its outputs are read from the job itself (`output` means nothing), its models are
   *  never reused and never counted as held, and it may have to run alone on its machine. */
  workflow?: boolean
  /** The stored pictures (and clip) the job reads; throws when a required one is missing. */
  refs(): (InputRef | ClipRef)[]
  /** An extension only: the clip it goes on from and the sizes it was asked for (what the settings and the recipe's
   *  defaults say). Throws like refs() when there is no clip. */
  extend?(): { clip: ClipRef; width: number; height: number; length: number }
  build(jobId: string, pickId?: string): Built & { inputs: (InputRef | ClipRef)[]; sentPrompt: string }
}

type EventWithPrompt = Extract<ComfyEvent, { promptId: string }>

/** A cancelled or abandoned prompt of Studio's that may still be on a server. It keeps its RAM reservation until a
 *  /queue fetched after `since` (a poll number) no longer lists it. */
type Stop = PersistedStop

const TERMINAL = new Set(['done', 'failed', 'cancelled'])
const MISS_LIMIT = 3
const LOST = 'Lost: the server restarted before this job finished'
const SIZE_RETRY_MS = 30_000
/** A stop whose server has not answered for this long without a break no longer holds its machine: a server that is gone
 *  for good never confirms it, and the queue would wait for ever. By then a load that went on shows in the free RAM. */
const SILENT_STOP_MS = 300_000
const EMA_ALPHA = 0.3
const MAX_ORPHANS = 100
/** A job whose POST keeps getting no usable answer (5xx, not JSON, nothing) is failed after this many resends. */
const MAX_RESENDS = 3
/** RAM counted for a LoRA file whose size cannot be read. */
const LORA_FALLBACK_GIB = 2
/** Where the inputs go in a server's input folder (inputUploadName() names them 'rulz-studio/<sha>.png'). */
const UPLOAD_SUBFOLDER = 'rulz-studio'
const INPUT_GONE = "The picture to edit is gone from RulZ Render's input folder"
const CLIP_GONE = "The clip to extend is gone from RulZ Render's input folder"
/** The hash in a stored input's reference ('input:<sha>' or 'clip:<sha>'). */
const shaOf = (ref: string): string => ref.slice(ref.indexOf(':') + 1)
const isClipRef = (ref: string): boolean => CLIP_REF_RE.test(ref)
/** The name a server gave an uploaded file, as a graph names it ('rulz-studio/<file>'). */
const uploadedAs = (r: { name: string; subfolder: string }): string => [r.subfolder, r.name].filter((x) => !!x).join('/').replace(/\\/g, '/')
const WORKFLOW_LOST = 'This job has lost its workflow. Run it again from the Workflows page.'
const WORKFLOW_ONLY_FORM = 'A workflow can only be run from its own form on the Workflows page.'
const ON_OWN_CARD = 'You can run it again on your own card.'
const RETRY_OF_TEST = 'This picture belongs to a LoRA test. Go on with it on the Test page.'
const RENTAL_AWAY = 'Waiting for the rental to be connected'
/** How long an emptied rental gets until its numbers are believed, until it is asked again, and how often. */
const ROOM_SETTLES_MS = 15_000
const ROOM_AGAIN_MS = 60_000
const ROOM_TRIES = 3
const EMPTIED_MARGIN_GIB = 2
/** After the user had a server's memory freed: how long until the button is offered on that machine again. */
const FREE_AGAIN_MS = 60_000
/** Files looked for by name per picture output of a workflow whose history is gone. */
const PROBE_MAX = 64
/** The shortest and the longest time between two notices of the job list. */
const EMIT_GAP_MS = 200
const EMIT_GAP_MAX_MS = 2000
/** How long the queue stands still for a server's LoRA list. After that only the jobs that need it wait. */
const LORA_READ_MS = 15_000

export function createScheduler(deps: SchedulerDeps & SchedulerExtras): StudioScheduler {
  const now = deps.now ?? Date.now
  const random = deps.random ?? Math.random
  const pollMs = deps.pollMs ?? 2000
  const attempts = Math.max(1, deps.collectAttempts ?? 6)
  const retryMs = deps.collectRetryMs ?? 2000
  const jobsFile = join(deps.appDataDir, 'jobs.json')
  const postTimeoutMs = deps.postTimeoutMs ?? 10_000
  const stopWaitMs = deps.stopWaitMs ?? 5000
  const uploadRetryMs = deps.uploadRetryMs ?? 10_000
  const uploadTimeoutMs = deps.uploadTimeoutMs ?? 120_000

  let jobs: Job[] = []
  let speeds: Record<string, Speed> = {}
  const builts = new Map<string, Built>()
  const rts = new Map<string, ServerRt>()
  const sizeCache = new Map<string, { size: number | undefined; at: number }>()
  /** GiB a job is still loading: held back from free RAM until its first progress event and a successful stats read
   *  of the same machine started after it. */
  const reserve = new Map<string, Reservation>()
  /** Workflow jobs on a server that must be alone on its machine (persisted). */
  const exclusive = new Set<string>()
  /** Machines kept free in this dispatch pass, and the job they are kept for: it must run alone and waits only for
   *  that. Without it, the jobs behind it could keep the machine busy for ever. */
  const heldFree = new Map<string, string>()
  /** Number of the last stats read started, and per machine the newest started read that succeeded with RAM figures. */
  let statsTicket = 0
  const machineFresh = new Map<string, number>()
  /** stop()'s promise (a second call gets the same one), and whether collects may still file pictures. */
  let stopping: Promise<void> | undefined
  let addsClosed = false
  /** Jobs that loaded their models (their time says nothing about the server's speed). */
  const cold = new Set<string>()
  const collecting = new Set<string>()
  const queuedSeq = new Map<string, number>()
  const stops: Stop[] = []
  /** Servers that were switched off or removed while Studio runs: one may still be at work on a prompt of ours. */
  const formerHandles = new Map<string, ServerHandle>()
  /** Since when the server of a stop has not answered, without a break. Counted anew after a restart of Studio. */
  const silentSince = new WeakMap<Stop, number>()
  /** Jobs sent with their own prompt id whose POST got no answer yet (persisted). */
  const unconfirmed = new Set<string>()
  /** Jobs whose POST /prompt is in flight right now. */
  const inflight = new Set<string>()
  /** Per job: how often it was sent again, and the last error its POST got. */
  const resends = new Map<string, { n: number; error?: string }>()
  /** Per collecting job: how often fetching a picture from the server threw (an error, not a missing file). */
  const fetchFails = new Map<string, number>()
  const FETCH_TRIES = 5
  const usedIds = new Set<string>()
  const usedBatchIds = new Set<string>()
  /** Failed jobs that were rendered on a rental, but whose result never reached this PC (persisted). */
  const missing = new Set<string>()
  /** Per rental: its jobs that were cleared from the list (persisted). */
  const cleared = new Map<string, { done: number; missing: number }>()
  /** Per server: sha256 of the inputs uploaded to it in this run of Studio (never saved). Forgotten when the server
   *  goes offline, restarts or is replaced, so a resend after that uploads again. */
  const uploaded = new Map<string, Set<string>>()
  /** Per server: bumped by every forgetUploads, so an upload that was in flight across a forget is not recorded. */
  const uploadEpoch = new Map<string, number>()
  /** Per job whose input upload failed: not tried again before this time (ms, deps.now clock). */
  const uploadRetryAt = new Map<string, number>()
  /** Rentals asked to let go of the models they keep, so that the next job fits: for which job, when, how often in a
   *  row, and whether the rental took the request. */
  const roomAsked = new Map<string, { job: string; at: number; times: number; done: boolean }>()
  /** Waiting jobs that lack only RAM on an idle server of the user's own, and the servers whose models could go. Made
   *  anew in every dispatch pass; one job per machine, since freeing it once serves them all. */
  let freeOffers = new Map<string, string[]>()
  let nextOffers = new Map<string, string[]>()
  /** Servers that are being asked to unload right now: nothing is sent there meanwhile. */
  const freeing = new Set<string>()
  /** Per machine: when the user last had its memory freed, until the next job starts there. */
  const freedAt = new Map<string, number>()
  /** Why no job is sent to the servers of this PC now (holdLocal). In memory only: a restart begins without a hold. */
  let localHold: string | undefined
  /** Waiting jobs that a server of this PC would be there for without the hold. */
  const heldBack = new Set<string>()
  /** When a server of this PC was last known to have anything to do, from any program. */
  let localBusyAt = now()
  let dispatchSeq = 0
  let pollsStarted = 0
  let started = false
  let stopped = false
  /** What has ended since the queue was last empty (for onQueueDone). */
  let episode: { done: number; failed: number; startedAt: number; firstId: string; lastId: string } | undefined
  let pollTimer: ReturnType<typeof setTimeout> | undefined
  let requestTimer: ReturnType<typeof setTimeout> | undefined
  let saveTimer: ReturnType<typeof setTimeout> | undefined
  /** The longer debounce for progress-only updates (see touchProgress). */
  let progressTimer: ReturnType<typeof setTimeout> | undefined
  let emitTimer: ReturnType<typeof setTimeout> | undefined
  let lastEmit = 0
  let emitGap = EMIT_GAP_MS
  let pollChain: Promise<unknown> = Promise.resolve()
  let dispatching: Promise<void> | undefined
  let again = false
  /** Set by stop() after its final write: nothing is written after that. */
  let flushed = false
  /** Set when start() refused to read jobs.json (locked, or damaged and not movable): from then on nothing is written,
   *  so the stop() of the quit that follows never writes an empty list over the real file. */
  let loadFailed = false
  /** Collects in flight (stop() waits for them). */
  const running = new Set<Promise<void>>()
  /** Per server: its LoRA list being read for a waiting job. */
  const loraReads = new Map<string, Promise<boolean>>()
  /** Per waiting job: the servers whose LoRA list was read for it. */
  const lorasAsked = new Map<string, Set<string>>()
  /** The copies list() hands out of jobs that have ended: they do not change any more, and there can be thousands. */
  const endedCopies = new WeakMap<Job, Job>()
  /** While together() runs: what its jobs ask for, done once at its end. */
  let holding = 0
  let due = { save: false, emit: false, kick: false }

  /** What the queue needs to know about a job of this kind; undefined when its recipe is not there. */
  const pickIdOf = (job: Job): string | undefined => (job as RetriedJob).pickId

  function planOf(settings: JobSettings): Plan | undefined {
    if (isWorkflowJob(settings)) {
      const runner = deps.workflows
      const { workflow } = settings
      if (!runner || !workflow) return undefined
      return {
        label: workflow.name,
        family: WORKFLOW_FAMILY,
        tags: ['workflow'],
        takesSeed: false, // the form's seeds are final already
        previewMethod: 'auto',
        variant: { ramGiB: 0, vramMiB: 0 },
        output: { node: '', kind: 'image' },
        workflow: true,
        refs: () => runner.build(settings, 'check').inputs,
        build: (jobId, pickId) => {
          const b = runner.build(settings, jobId, pickId)
          // a key of its own per job: what a workflow leaves on a server is never taken as held
          return { graph: b.graph, modelKey: `workflow:${jobId}`, inputs: b.inputs, sentPrompt: b.sentPrompt }
        }
      }
    }
    const recipe = deps.recipes.get(settings.recipeId)
    if (!recipe) return undefined
    const { task } = recipe
    return {
      label: recipe.label,
      family: String(recipe.family ?? ''),
      // a video is tagged 'video' and 'video: text' / 'video: reference' / 'video: extend' (an extension also
      // 'extended'), never as an edit
      tags:
        task === 'text-to-video'
          ? ['video', 'video: text']
          : task === 'reference-to-video'
            ? ['video', 'video: reference']
            : task === 'extend-video'
              ? ['video', 'video: extend', 'extended']
              : task && task !== 'text-to-image' ? ['edit', `edit: ${task}`] : [],
      takesSeed: recipe.params.some((p) => p.key === 'seed'),
      previewMethod: recipe.previewMethod,
      variant: recipe.variants.find((v) => v.id === settings.variantId),
      output: { node: recipe.output.node, kind: recipe.output.kind === 'video' ? 'video' : 'image' },
      refs: () => jobInputRefs(recipe, settings, { required: true }),
      ...(task === 'extend-video'
        ? {
            extend: () => {
              const variant = recipe.variants.find((v) => v.id === settings.variantId)
              const value = (key: ParamKey): unknown => settings.values[key] ?? variant?.defaults[key] ?? recipe.params.find((p) => p.key === key)?.default
              const clip = jobInputRefs(recipe, settings, { required: true }).find(isClipRef)
              if (!clip) throw new Error('Pick a clip to extend first')
              return { clip, width: Number(value('width')), height: Number(value('height')), length: Number(value('length')) }
            }
          }
        : {}),
      build: (jobId) => {
        const b = deps.recipes.build(settings, jobId, deps.loraInfo)
        return { graph: b.graph, modelKey: b.modelKey, models: b.models, inputs: b.inputs ?? [], sentPrompt: b.sentPrompt }
      }
    }
  }

  const find = (id: string): Job | undefined => jobs.find((j) => j.id === id)
  const unref = <T>(t: T): T => {
    ;(t as { unref?: () => void }).unref?.()
    return t
  }

  // ------------------------------------------------------------------ persistence and change notices

  function persistedState(): Persisted {
    const built: Persisted['built'] = {}
    for (const j of jobs) {
      const b = builts.get(j.id)
      if (b && (j.state === 'queued' || j.state === 'running' || j.state === 'collecting')) {
        built[j.id] = { graph: b.graph, modelKey: b.modelKey }
      }
    }
    const open = [...unconfirmed].filter((id) => jobs.some((j) => j.id === id && isTracked(j)))
    const res: NonNullable<Persisted['reserve']> = []
    for (const [jobId, r] of reserve) {
      if (liveReserve(r) && jobs.some((j) => j.id === jobId && isTracked(j))) res.push({ jobId, gib: r.gib, machine: r.machine })
    }
    const flows = jobs.filter((j) => isTracked(j) && isWorkflowJob(j.settings))
    const alone = flows.length > 0 ? { exclusive: flows.filter((j) => exclusive.has(j.id)).map((j) => j.id) } : {}
    const rental = missing.size > 0 || cleared.size > 0 ? { rental: { missing: [...missing], cleared: Object.fromEntries(cleared) } } : {}
    return { version: 1, jobs, speeds, built, unconfirmed: open, stops: stops.map((st) => ({ ...st })), reserve: res, ...alone, ...rental }
  }

  /** Why the last writeNow failed (when it returned false). */
  let lastSaveError = ''
  /** What jobs.json holds since the last write that worked. Undefined: not known. */
  let savedText: string | undefined

  /** Writes jobs.json now. True when it is on disk; false when the write failed (logged, and the reason is kept). */
  function writeNow(): boolean {
    if (holding > 0) {
      due.save = true
      return true
    }
    if (flushed) return true // after stop()'s final write: the file stays as it was flushed
    if (loadFailed) return false // jobs.json could not be read: leave it as it is
    if (saveTimer) clearTimeout(saveTimer)
    saveTimer = undefined
    if (progressTimer) clearTimeout(progressTimer)
    progressTimer = undefined
    try {
      savedText = saveState(jobsFile, persistedState(), savedText)
      return true
    } catch (e) {
      savedText = undefined
      lastSaveError = errMsg(e)
      console.warn(`RulZ Render: could not save jobs.json: ${lastSaveError}`)
      return false
    }
  }

  function doEmit(): void {
    const began = (lastEmit = Date.now())
    deps.onJobs(list())
    try {
      deps.rental?.jobsChanged()
    } catch (e) {
      console.warn(`RulZ Render: telling the rental about the jobs failed: ${errMsg(e)}`)
    }
    lastEmit = Date.now()
    emitGap = Math.min(EMIT_GAP_MAX_MS, Math.max(EMIT_GAP_MS, 10 * (lastEmit - began)))
  }

  /** At most five notices a second, and fewer when the list is so long that one takes a while: they get about a tenth of
   *  the time. The last state is always delivered. */
  function emitJobs(): void {
    if (stopped) return
    if (holding > 0) {
      due.emit = true
      return
    }
    const wait = emitGap - (Date.now() - lastEmit)
    if (wait <= 0) doEmit()
    else if (!emitTimer) {
      emitTimer = unref(
        setTimeout(() => {
          emitTimer = undefined
          if (!stopped) doEmit()
        }, wait)
      )
    }
  }

  function kick(): void {
    if (holding > 0) {
      due.kick = true
      return
    }
    if (started && !stopped) void dispatch().catch(() => undefined)
  }

  function touch(): void {
    if (!saveTimer) saveTimer = unref(setTimeout(writeNow, 250))
    emitJobs()
  }

  /** The sampling of a job began or ended (job.sampling, which the time-left estimate needs after a restart): the file
   *  follows within 2 s. The steps between are not saved, as the next event replaces their number; a write for any other
   *  reason (touch, writeNow) takes them along, and the pending one over. */
  function touchProgress(): void {
    if (!saveTimer && !progressTimer) progressTimer = unref(setTimeout(writeNow, 2000))
    emitJobs()
  }

  /** State changes are written at once; only progress-type updates go through the debounce of touch(). */
  function saveNow(): void {
    writeNow()
    emitJobs()
  }

  /** Ends many jobs as one step: jobs.json is written once, the window is told once, and nothing is sent to a server
   *  before all of them have ended. `work` must not await. */
  function together(work: () => void): void {
    holding++
    try {
      work()
    } finally {
      holding--
      if (holding === 0) {
        const { save, emit, kick: wake } = due
        due = { save: false, emit: false, kick: false }
        if (save) writeNow()
        if (emit) emitJobs()
        if (wake) kick()
      }
    }
  }

  function copyOf(job: Job): Job {
    if (!TERMINAL.has(job.state)) return structuredClone(job)
    let copy = endedCopies.get(job)
    if (!copy) endedCopies.set(job, (copy = Object.freeze(structuredClone(job))))
    return copy
  }

  function list(): Job[] {
    const out = jobs.map(copyOf)
    for (const j of out) {
      const ids = j.state === 'waiting' ? freeOffers.get(j.id) : undefined
      if (ids) j.canFreeMemory = ids.map((id) => rts.get(id)?.handle.config.name ?? id).join(' and ')
    }
    return out
  }

  // ------------------------------------------------------------------ servers

  function newRt(handle: ServerHandle): ServerRt {
    return {
      handle,
      polled: false,
      online: false,
      checkedAt: 0,
      heldEpoch: 0,
      needsReconcile: jobs.some((j) => j.serverId === handle.config.id && isTracked(j)),
      sawClose: false,
      orphans: [],
      misses: new Map()
    }
  }

  function connect(rt: ServerRt): void {
    rt.disconnect = rt.handle.client.connect((e) => onEvent(rt, e))
  }

  /** Brings the server records in line with deps.servers(); returns them in configured order. */
  function syncServers(): ServerRt[] {
    const handles = deps.servers()
    const out: ServerRt[] = []
    const keep = new Set<string>()
    for (const h of handles) {
      const id = h.config.id
      keep.add(id)
      let rt = rts.get(id)
      if (rt && rt.handle.client !== h.client) {
        rt.disconnect?.()
        rts.delete(id)
        forgetUploads(id)
        rt = undefined
      }
      if (!rt) {
        rt = newRt(h)
        rts.set(id, rt)
        // what was noted while the rental was away did not know its machine
        if (isRental(h.config)) {
          for (const r of reserve.values()) if (r.serverId === id) r.machine = machineOf(h.config)
          for (const st of stops) if (st.serverId === id) st.machine = machineOf(h.config)
        }
        if (started && !stopped) connect(rt)
      } else rt.handle = h
      out.push(rt)
    }
    for (const [id, rt] of [...rts]) {
      if (keep.has(id)) continue
      rt.disconnect?.()
      rts.delete(id)
      forgetUploads(id)
      // a rental that is away is not asked at its old address: that port may be another program's by now
      if (!isRentalServerId(id)) formerHandles.set(id, rt.handle)
    }
    return out
  }

  const isTracked = (j: Job): boolean =>
    !!j.promptId && (j.state === 'queued' || j.state === 'running' || j.state === 'collecting')

  const tracked = (rt: ServerRt): Job[] => jobs.filter((j) => j.serverId === rt.handle.config.id && isTracked(j))

  /** A prompt of a cancelled job that may still be there. The job itself can be gone from the list (cleared, or retried). */
  const isStopped = (rt: ServerRt, promptId: string): boolean => stops.some((st) => st.serverId === rt.handle.config.id && st.promptId === promptId)

  function isStudio(rt: ServerRt, item: { promptId: string; clientId?: string }): boolean {
    if (item.clientId !== undefined && item.clientId === rt.handle.client.clientId) return true
    return jobs.some((j) => j.serverId === rt.handle.config.id && j.promptId === item.promptId) || isStopped(rt, item.promptId)
  }

  /** RAM a queued job's models take, from sizes already read (no new reads); the variant's figure otherwise. */
  function cachedNeedGiB(rt: ServerRt, j: Job): number {
    const fallback = planOf(j.settings)?.variant?.ramGiB ?? 0
    const models = builts.get(j.id)?.models
    if (!models || models.length === 0) return fallback
    let total = 0
    for (const m of models) {
      const hit = sizeCache.get(sizeKey(rt, m.folder, m.file))
      if (hit?.size === undefined) return fallback
      total += hit.size
    }
    return toGiB(total)
  }

  const isRental = (c: ServerConfig): boolean => c.source === 'rental' || isRentalServerId(c.id)

  /** A rental is never this PC, even if it does not say which computer it is. */
  const machineOf = (c: ServerConfig): string => hostKey(c.url, c.wslDistro, c.machineId ?? (isRental(c) ? c.id : undefined))

  /** A server on this PC: one in WSL, or at a loopback address. A rental's tunnel is at one too, but is never this PC. */
  const isLocal = (c: ServerConfig): boolean => !isRental(c) && machineOf(c) === WSL_POOL

  /** The machine key and name of a server by id, also when it is not enabled right now. */
  function serverInfo(serverId: string): { machine: string; name: string } {
    const c = rts.get(serverId)?.handle.config ?? deps.servers().find((h) => h.config.id === serverId)?.config
    if (c) return { machine: machineOf(c), name: c.name }
    // a rental that is away takes nothing from the cards of this PC
    return isRentalServerId(serverId) ? { machine: serverId, name: 'the rental' } : { machine: ANY_MACHINE, name: serverId }
  }

  function setReserve(jobId: string, serverId: string, gib: number): void {
    reserve.set(jobId, { gib, serverId, ...serverInfo(serverId) })
  }

  /** Whether a reservation still holds RAM back. */
  function liveReserve(r: Reservation): boolean {
    if (r.afterTicket === undefined) return true
    const fresh = r.machine === ANY_MACHINE ? Math.max(0, ...machineFresh.values()) : (machineFresh.get(r.machine) ?? 0)
    return fresh <= r.afterTicket
  }

  /** Reads /system_stats for rt and notes it; a read that started after a load's first progress releases its RAM. */
  async function readStats(rt: ServerRt): Promise<void> {
    const ticket = ++statsTicket
    noteStats(rt, await rt.handle.client.systemStats(), ticket)
  }

  function setHeld(rt: ServerRt, job: Job): void {
    const b = builts.get(job.id)
    if (!b || !job.promptId) return
    rt.held = b.modelKey
    rt.heldPrompt = job.promptId
  }

  /** The server may have lost its input folder's files (restart, another process, offline): upload again next time. */
  function forgetUploads(serverId: string): void {
    uploaded.delete(serverId)
    uploadEpoch.set(serverId, (uploadEpoch.get(serverId) ?? 0) + 1)
  }

  /** Studio no longer knows what the server holds. Jobs that went there because it held their models will load them
   *  now, unchecked: their RAM is counted as a cold load from here on. */
  function clearHeld(rt: ServerRt): void {
    rt.heldEpoch++
    if (rt.held === undefined && rt.heldPrompt === undefined) return
    rt.held = undefined
    rt.heldPrompt = undefined
    const id = rt.handle.config.id
    for (const j of jobs) {
      if (j.serverId !== id || cold.has(j.id)) continue
      if (j.state !== 'queued' && !(j.state === 'running' && !j.progress)) continue
      cold.add(j.id)
      setReserve(j.id, id, cachedNeedGiB(rt, j))
    }
  }

  function noteStats(rt: ServerRt, raw: SystemStats, ticket: number): void {
    const stats: Stats = { ...raw, ramTotalGiB: known(raw.ramTotalGiB), ramFreeGiB: known(raw.ramFreeGiB) }
    const ident = JSON.stringify([stats.comfyVersion, stats.argv])
    if (rt.ident !== undefined && rt.ident !== ident) {
      clearHeld(rt) // another server process
      forgetUploads(rt.handle.config.id)
    }
    rt.ident = ident
    rt.stats = stats
    if (stats.ramFreeGiB !== undefined) {
      const m = machineOf(rt.handle.config)
      machineFresh.set(m, Math.max(machineFresh.get(m) ?? 0, ticket))
    }
  }

  /** The job left the "sent, no answer" state: the server has it. */
  function confirm(job: Job): void {
    if (inflight.has(job.id) || !unconfirmed.delete(job.id)) return
    if (job.state === 'queued') job.waitReason = undefined
    writeNow()
    emitJobs()
  }

  function statusOf(rt: ServerRt): ServerStatus {
    const id = rt.handle.config.id
    const q = rt.online ? rt.queue : undefined
    let studioRunning: number
    let studioPending: number
    let otherJobs = 0
    if (q) {
      const mine = (x: { promptId: string; clientId?: string }): boolean => isStudio(rt, x)
      studioRunning = q.running.filter(mine).length
      studioPending = q.pending.filter(mine).length
      otherJobs = q.running.filter((x) => !mine(x)).length + q.pending.filter((x) => !mine(x)).length
    } else {
      studioRunning = jobs.filter((j) => j.serverId === id && j.state === 'running').length
      studioPending = jobs.filter((j) => j.serverId === id && j.state === 'queued').length
    }
    return {
      id,
      online: rt.online,
      // a rental that is away: what its manager says, not the bare network error of its tunnel
      error: rt.online ? undefined : ((isRental(rt.handle.config) ? deps.rental?.unavailable(id)?.reason : undefined) ?? rt.error),
      checkedAt: rt.checkedAt,
      comfyVersion: rt.stats?.comfyVersion,
      gpuName: cleanGpuName(rt.stats?.gpuName),
      vramTotalMiB: rt.stats?.vramTotalMiB,
      vramFreeMiB: rt.stats?.vramFreeMiB,
      ramTotalGiB: rt.stats?.ramTotalGiB,
      ramFreeGiB: rt.stats?.ramFreeGiB,
      queueRunning: q?.running.length ?? 0,
      queuePending: q?.pending.length ?? 0,
      studioRunning,
      studioPending,
      otherJobs,
      heldModelKey: rt.held
    }
  }

  function status(): ServerStatus[] {
    return syncServers().map(statusOf)
  }

  function emitServers(): void {
    if (!stopped) deps.onServers(status())
  }

  function others(): OtherJob[] {
    const out: OtherJob[] = []
    for (const rt of syncServers()) {
      if (!rt.online || !rt.queue) continue
      for (const x of rt.queue.running) {
        if (!isStudio(rt, x)) out.push({ serverId: rt.handle.config.id, promptId: x.promptId, state: 'running' })
      }
      for (const x of rt.queue.pending) {
        if (!isStudio(rt, x)) out.push({ serverId: rt.handle.config.id, promptId: x.promptId, state: 'pending' })
      }
    }
    return out
  }

  // ------------------------------------------------------------------ events

  function requestPoll(): void {
    if (requestTimer || stopped || !started) return
    requestTimer = unref(
      setTimeout(() => {
        requestTimer = undefined
        void refresh().catch(() => undefined)
      }, 100)
    )
  }

  function onEvent(rt: ServerRt, e: ComfyEvent): void {
    if (stopped) return
    if (e.type === 'socket') {
      // the server may have restarted while the socket was down: what it holds is unknown
      clearHeld(rt)
      forgetUploads(rt.handle.config.id)
      if (e.state === 'closed') rt.sawClose = true
      else if (rt.sawClose) {
        rt.sawClose = false
        rt.needsReconcile = true
        requestPoll()
      }
      return
    }
    if (e.type === 'status') {
      // work of another program can come and go between two polls
      rt.atWork = e.queueRemaining > 0
      if (rt.atWork && isLocal(rt.handle.config)) localBusyAt = now()
      requestPoll()
      return
    }
    if (e.type === 'preview') {
      const pid = e.promptId ?? rt.lastPromptId
      const job = pid ? jobs.find((j) => j.serverId === rt.handle.config.id && j.promptId === pid) : undefined
      if (!job || (job.state !== 'running' && job.state !== 'queued')) return
      deps.onPreview({
        jobId: job.id,
        serverId: rt.handle.config.id,
        mime: e.mime,
        dataUrl: `data:${e.mime};base64,${Buffer.from(e.bytes).toString('base64')}`
      })
      return
    }
    if (!('promptId' in e)) return
    const job = jobs.find((j) => j.serverId === rt.handle.config.id && j.promptId === e.promptId)
    if (!job) {
      if (isStopped(rt, e.promptId)) {
        // its job is not in the list any more, but what it did to the server's models counts as before
        if (e.type === 'execution_success' || e.type === 'execution_error' || e.type === 'execution_interrupted') clearHeld(rt)
        return
      }
      rt.orphans.push(e)
      if (rt.orphans.length > MAX_ORPHANS) rt.orphans.shift()
      return
    }
    noteOutcome(job, rt, e)
    applyEvent(job, rt, e)
  }

  /** Affinity follows what really happened on the server, also for jobs Studio no longer follows (cancelled). */
  function noteOutcome(job: Job, rt: ServerRt, e: EventWithPrompt): void {
    if (e.type === 'execution_success' && isWorkflowJob(job.settings)) clearHeld(rt) // it may have loaded anything
    else if (e.type === 'execution_success') setHeld(rt, job) // the models were loaded and the job ran through
    else if (e.type === 'execution_error' || e.type === 'execution_interrupted') clearHeld(rt)
    if (!TERMINAL.has(job.state)) confirm(job)
  }

  function replayOrphans(rt: ServerRt, job: Job): void {
    const mine = rt.orphans.filter((e) => 'promptId' in e && e.promptId === job.promptId)
    rt.orphans = rt.orphans.filter((e) => !mine.includes(e))
    for (const e of mine) {
      noteOutcome(job, rt, e as EventWithPrompt)
      applyEvent(job, rt, e as EventWithPrompt)
    }
  }

  function markRunning(job: Job, _rt: ServerRt): void {
    if (job.state !== 'queued') return
    job.state = 'running'
    job.startedAt ??= now()
    job.waitReason = undefined
    confirm(job)
    saveNow()
    kick() // the server's waiting slot is free again
  }

  function applyEvent(job: Job, rt: ServerRt, e: EventWithPrompt): void {
    if (TERMINAL.has(job.state) || job.state === 'collecting') return
    switch (e.type) {
      case 'execution_start':
        rt.lastPromptId = e.promptId
        markRunning(job, rt)
        break
      case 'executing':
        rt.lastPromptId = e.promptId
        if (e.node === null) toCollecting(job)
        else markRunning(job, rt)
        break
      case 'progress': {
        rt.lastPromptId = e.promptId
        markRunning(job, rt)
        {
          // sampling has begun, so the models are loaded; free RAM is trusted again after the next good stats read.
          // Not for a workflow: it may load more models after its first sampler, so its RAM stays set aside to the end
          const r = isWorkflowJob(job.settings) ? undefined : reserve.get(job.id)
          if (r && r.afterTicket === undefined) {
            r.afterTicket = statsTicket
            requestPoll()
          }
        }
        const began = !job.progress || !job.sampling
        job.progress = { value: e.value, max: e.max, node: e.node }
        // for the time-left estimate: when sampling began and ended (a video then decodes for about a minute in silence)
        if (!job.sampling) job.sampling = { startedAt: now() }
        // a workflow can have several samplers: the end of one says nothing about the job
        const ended = e.max > 0 && e.value >= e.max && job.sampling.doneAt === undefined && !isWorkflowJob(job.settings)
        if (ended) job.sampling.doneAt = now()
        if (began || ended) touchProgress()
        else emitJobs()
        break
      }
      case 'execution_success':
        toCollecting(job)
        break
      case 'execution_error':
        finish(job, 'failed', `${e.message}${e.nodeType ? ` (in ${e.nodeType}${e.nodeId ? ` ${e.nodeId}` : ''})` : ''}`)
        break
      case 'execution_interrupted':
        finish(job, 'failed', 'Stopped on the server before it finished')
        break
      default:
        break
    }
  }

  // ------------------------------------------------------------------ job state changes

  function finish(job: Job, state: 'done' | 'failed' | 'cancelled', error?: string): void {
    if (stopped) return // the app is quitting: the state flushed to jobs.json is what the next start picks up
    job.state = state
    job.error = error
    job.finishedAt = now()
    job.waitReason = undefined
    if (state !== 'done') job.progress = undefined
    unconfirmed.delete(job.id)
    resends.delete(job.id)
    fetchFails.delete(job.id)
    reserve.delete(job.id)
    exclusive.delete(job.id)
    cold.delete(job.id)
    queuedSeq.delete(job.id)
    builts.delete(job.id)
    uploadRetryAt.delete(job.id)
    lorasAsked.delete(job.id)
    saveNow()
    noteEnded(job, state)
    kick()
  }

  /** Tallies a job's end and, when no unfinished job is left, tells deps.onQueueDone once. */
  function noteEnded(job: Job, state: 'done' | 'failed' | 'cancelled'): void {
    if (!deps.onQueueDone) return
    try {
      if (state !== 'cancelled') {
        const begun = job.startedAt ?? job.createdAt
        episode ??= { done: 0, failed: 0, startedAt: begun, firstId: job.id, lastId: job.id }
        episode[state] += 1
        episode.startedAt = Math.min(episode.startedAt, begun)
        episode.lastId = job.id
      }
      if (jobs.some((j) => !TERMINAL.has(j.state))) return
      const ep = episode
      episode = undefined
      // the last job was cancelled: you ended this queue yourself, so there is nothing to tell you
      if (ep && state !== 'cancelled') deps.onQueueDone({ ...ep, endedAt: job.finishedAt ?? now() })
    } catch {
      // a note never touches the queue
    }
  }

  function toCollecting(job: Job): void {
    if (job.state === 'collecting' || TERMINAL.has(job.state)) return
    job.state = 'collecting'
    job.progress = undefined
    saveNow()
    void collect(job, {})
  }

  // ------------------------------------------------------------------ the rented card

  /** The rental a job is for, if it is for one. */
  const rentalIdOf = (j: Job): string | undefined => [j.pinnedServerId, j.serverId].find(isRentalServerId)

  const goneText = (reason: string): string => (/own card/i.test(reason) ? reason : `${reason.trim().replace(/([^.!?])$/, '$1.')} ${ON_OWN_CARD}`)

  /** Ends the jobs of a rental that cannot come back, or has been away for too long. They are never moved to a card of this PC. Nothing is ended while
   *  the rental is only away. */
  function failGone(): void {
    const { rental } = deps
    if (!rental || stopped) return
    const asked = new Map<string, string | undefined>()
    const down = new Set<string>()
    const gone = (id: string): string | undefined => {
      if (!asked.has(id)) {
        const u = rental.unavailable(id)
        asked.set(id, u && u.state !== 'wait' ? goneText(u.reason) : undefined)
        if (u?.state === 'down') down.add(id)
      }
      return asked.get(id)
    }
    together(() => {
      for (const job of jobs) {
        // a result being filed right now is let through; if that fails, the next look ends the job
        if (TERMINAL.has(job.state) || collecting.has(job.id)) continue
        const id = rentalIdOf(job)
        const why = id ? gone(id) : undefined
        if (why === undefined) continue
        const have = job.state === 'collecting' ? filed(job.id, 1) : null
        if (have) {
          // its picture was filed before Studio could note that it is done (a recipe's job has one output)
          job.resultIds = [have.id]
          finish(job, 'done')
        } else if (job.state === 'collecting') finishMissing(job, why)
        // Nobody could look: it may have been rendered there meanwhile, so the rental is not destroyed for having no results.
        else if (down.has(id!) && job.promptId) finishMissing(job, why)
        else finish(job, 'failed', why)
      }
    })
    const left = stops.filter((st) => !isRentalServerId(st.serverId) || gone(st.serverId) === undefined || down.has(st.serverId))
    if (left.length === stops.length) return
    stops.splice(0, stops.length, ...left)
    writeNow()
  }

  /** A job that ends without its result, though the server had rendered it. */
  function finishMissing(job: Job, error: string): void {
    if (isRentalServerId(job.serverId) && !stopped) missing.add(job.id)
    finish(job, 'failed', error)
  }

  /** Why a job cannot go to its rental now. `fail`: never. */
  function rentalHold(id: string, refs?: Built['models']): { fail: boolean; reason: string } | undefined {
    const { rental } = deps
    if (!rental) return { fail: false, reason: RENTAL_AWAY }
    const u = rental.unavailable(id)
    if (u) return u.state !== 'wait' ? { fail: true, reason: goneText(u.reason) } : { fail: false, reason: u.reason }
    if (!rts.has(id)) return { fail: false, reason: RENTAL_AWAY }
    const files = refs ? rental.files(id, refs) : { state: 'ready' as const }
    return files.state === 'ready' ? undefined : { fail: files.state === 'refuse', reason: files.reason }
  }

  /** Puts the job on hold (or ends it) when its rental cannot take it now. True when it may go on. */
  function rentalTakes(job: Job, id: string, refs?: Built['models']): boolean {
    const hold = rentalHold(id, refs)
    if (!hold) return true
    if (hold.fail) finish(job, 'failed', hold.reason)
    else setWait(job, hold.reason)
    return false
  }

  function rentalJobs(serverId: string): RentalJobs {
    const before = cleared.get(serverId)
    const out: RentalJobs = { open: 0, done: before?.done ?? 0, missing: before?.missing ?? 0 }
    for (const j of jobs) {
      if (rentalIdOf(j) !== serverId) continue
      if (!TERMINAL.has(j.state)) out.open++
      else if (j.state === 'failed' && missing.has(j.id)) {
        out.done++
        out.missing++
      } else if (j.state === 'done') out.done++
    }
    return out
  }

  /** Looks for this server's jobs again at the next poll. Set on the record of now: the one a long request began with
   *  may have been replaced meanwhile (another address), and nobody polls that one any more. */
  function lookAgain(job: Job, rt: ServerRt): void {
    rt.needsReconcile = true
    const cur = job.serverId ? rts.get(job.serverId) : undefined
    if (cur) cur.needsReconcile = true
  }

  // ------------------------------------------------------------------ collecting results

  async function builtFor(job: Job): Promise<Built | undefined> {
    const have = builts.get(job.id)
    if (have) return have
    try {
      const b = planOf(job.settings)?.build(job.id, pickIdOf(job))
      if (!b) return undefined
      const made = { graph: b.graph, modelKey: b.modelKey, models: b.models }
      builts.set(job.id, made)
      return made
    } catch {
      return undefined
    }
  }

  /** The output files of the recipe's output node: pictures for an image recipe, the .mp4 for a video recipe. */
  function filesOf(entry: HistoryEntry | null, plan: Plan | undefined): HistoryOutputFile[] {
    if (!entry) return []
    const nodes = plan ? [plan.output.node] : Object.keys(entry.outputs)
    const want = plan?.output.kind ?? 'image'
    const out: HistoryOutputFile[] = []
    for (const n of nodes) for (const f of entry.outputs[n] ?? []) if (f.type === 'output' && f.kind === want) out.push(f)
    return out
  }

  const filed = (jobId: string, n: number): LibraryItem | null => deps.library.get(`${jobId}-${n}`)

  /** The output files by their name: the output node's prefix is 'RulZ Studio/<jobId>'. Outputs already in the
   *  library are not fetched again. */
  async function probeByName(client: ComfyClient, jobId: string, video: boolean): Promise<{ file: HistoryOutputFile; bytes?: Uint8Array }[]> {
    const found: { file: HistoryOutputFile; bytes?: Uint8Array }[] = []
    // SaveVideo with format auto writes <prefix>_00001_.mp4; a clip is one file
    for (let n = 1; n <= (video ? 1 : 16); n++) {
      const file: HistoryOutputFile = {
        filename: `${jobId}_${String(n).padStart(5, '0')}_.${video ? 'mp4' : 'png'}`,
        subfolder: 'RulZ Studio',
        type: 'output',
        kind: video ? 'video' : 'image'
      }
      if (filed(jobId, n)) {
        found.push({ file })
        continue
      }
      const bytes = await client.fetchFile(file)
      if (!bytes) break
      found.push({ file, bytes })
    }
    return found
  }

  /** A workflow's files, output by output in the order of its form. Only what its own save nodes wrote. */
  function workflowFiles(entry: HistoryEntry, graph: ApiGraph, jobId: string): HistoryOutputFile[] {
    return outputsOf(graph, jobId).flatMap((o) => (entry.outputs[o.node] ?? []).filter((f) => f.type === 'output' && f.kind === o.kind))
  }

  /** The same files by their names, when the server's history does not know the job (it was restarted). In the same
   *  order, so a picture keeps its number when this pass takes over from one that read the history. */
  async function probeWorkflow(client: ComfyClient, graph: ApiGraph, jobId: string): Promise<{ file: HistoryOutputFile; bytes?: Uint8Array }[]> {
    const found: { file: HistoryOutputFile; bytes?: Uint8Array }[] = []
    for (const o of outputsOf(graph, jobId)) {
      const cut = o.prefix.lastIndexOf('/')
      const stem = o.prefix.slice(cut + 1)
      for (let n = 1; n <= (o.kind === 'video' ? 1 : PROBE_MAX); n++) {
        const no = String(n).padStart(5, '0')
        // with sound, Video Combine writes the silent clip first and the finished one beside it
        const names =
          o.kind === 'image'
            ? [`${stem}_${no}_.png`]
            : o.vhs
              ? [`${stem}_${no}-audio.mp4`, `${stem}_${no}.mp4`, `${stem}_${no}-audio.webm`, `${stem}_${no}.webm`]
              : [`${stem}_${no}_.mp4`, `${stem}_${no}_.webm`]
        let hit: { file: HistoryOutputFile; bytes: Uint8Array } | undefined
        for (const filename of names) {
          const file: HistoryOutputFile = { filename, subfolder: o.prefix.slice(0, Math.max(0, cut)), type: 'output', kind: o.kind }
          const bytes = await client.fetchFile(file)
          if (!bytes) continue
          hit = { file, bytes }
          break
        }
        if (!hit) break
        // filed before: its place in the order counts, its bytes are not needed
        found.push(filed(jobId, found.length + 1) ? { file: hit.file } : hit)
      }
    }
    return found
  }

  /** Where the parts of an extended clip start. The stored clip says it; when that is gone by now, the clip's gallery item
   *  and the sum of the join do. */
  function extendedJoins(job: Job, from: { length: number; info: ClipInfo | null }, frames: number): { clip?: { joins: number[] } } {
    if (from.info) return { clip: { joins: [...from.info.joins, from.info.frames] } }
    const start = frames - (from.length - EXTEND_OVERLAP)
    if (!(start > 0)) return {}
    const before = (job.sourceItemId ? deps.library.get(job.sourceItemId)?.clip?.joins : undefined) ?? []
    return { clip: { joins: [...before.filter((j) => j < start), start] } }
  }

  function collect(job: Job, o: { immediate?: boolean; lost?: boolean }): Promise<void> {
    const p = collectNow(job, o)
    running.add(p)
    void p.finally(() => running.delete(p))
    return p
  }

  async function collectNow(job: Job, o: { immediate?: boolean; lost?: boolean }): Promise<void> {
    if (collecting.has(job.id) || stopped) return
    collecting.add(job.id)
    const added: LibraryItem[] = []
    /** The server said before that it had finished the job. */
    const wasDone = job.state === 'collecting'
    try {
      if (!job.promptId || !job.serverId) {
        finish(job, 'failed', LOST)
        return
      }
      const rt = rts.get(job.serverId)
      if (!rt) return // the server is not enabled right now: stays tracked until it is back
      if (job.state !== 'collecting') {
        job.state = 'collecting'
        job.progress = undefined
        saveNow()
      }
      const client = rt.handle.client
      const plan = planOf(job.settings)
      let entry: HistoryEntry | null = null
      try {
        for (let i = 0; i < (o.immediate ? 1 : attempts); i++) {
          entry = await client.history(job.promptId)
          if (entry || o.immediate || i === attempts - 1 || stopped) break
          await sleep(retryMs)
        }
      } catch {
        lookAgain(job, rt) // the server cannot be reached: try again when it answers
        return
      }
      if (TERMINAL.has(job.state) || stopped) return
      if (entry?.status === 'error') {
        finish(job, 'failed', entry.error ?? 'The server reported an error')
        return
      }
      // a workflow's outputs are told from the job that was sent
      const flow = plan?.workflow ? (await builtFor(job))?.graph : undefined
      if (plan?.workflow && !flow) {
        finish(job, 'failed', 'Could not rebuild the job to file its pictures')
        return
      }
      const listed = flow ? (entry ? workflowFiles(entry, flow, job.id) : []) : filesOf(entry, plan)
      let pics: { file: HistoryOutputFile; bytes?: Uint8Array }[] = listed.map((file) => ({ file }))
      if (pics.length === 0) {
        try {
          pics = flow ? await probeWorkflow(client, flow, job.id) : await probeByName(client, job.id, plan?.output.kind === 'video')
        } catch {
          lookAgain(job, rt)
          return
        }
      }
      if (pics.length === 0) {
        // with a history entry the workflow is not lost, even when nobody was watching it end
        if (flow && entry) finish(job, 'failed', 'The workflow ran through, but its save nodes wrote no picture or video.')
        else {
          const why = o.lost ? LOST : 'The server finished, but no picture was found'
          if (entry || wasDone) finishMissing(job, why)
          else finish(job, 'failed', why)
        }
        return
      }
      const built = await builtFor(job)
      if (!built) {
        finishMissing(job, 'Could not rebuild the job to file its pictures')
        return
      }
      const cfg = rt.handle.config
      const execS = entry?.execStartMs !== undefined && entry.execEndMs !== undefined ? (entry.execEndMs - entry.execStartMs) / 1000 : undefined
      // set once: the library names files from this time, and a retried collect must find the files it wrote before
      if (job.finishedAt === undefined) {
        // stop() may have run during the awaits above: its final write is done, so this time could not be saved
        if (stopped || TERMINAL.has(job.state)) return
        job.finishedAt = now()
        // the files are named from it: a restart after the first one is filed must pick the same time, so nothing is
        // filed until jobs.json holds it
        if (!writeNow()) {
          job.finishedAt = undefined
          job.waitReason = `Filing the picture again soon: jobs.json could not be saved (${lastSaveError || 'unknown error'})`
          lookAgain(job, rt)
          touch()
          return
        }
        emitJobs()
      }
      // An extension is filed from the joined file itself: the render length in its settings is not the clip's.
      let extendFrom: { clip: ClipRef; length: number; info: ClipInfo | null } | undefined
      if (plan?.extend) {
        try {
          const e = plan.extend()
          extendFrom = { clip: e.clip, length: e.length, info: deps.inputs?.clipInfo(e.clip) ?? null }
        } catch {
          extendFrom = undefined // no clip to tell the joins from: filed as an ordinary video
        }
      }
      const items: LibraryItem[] = []
      // done only when every output is filed; outputs filed before (a restart while collecting) are kept as they are
      for (let i = 0; i < pics.length; i++) {
        const have = filed(job.id, i + 1)
        if (have) {
          items.push(have)
          continue
        }
        const rented = isRentalServerId(job.serverId)
        let bytes: Uint8Array | null | undefined = pics[i].bytes
        if (bytes && rented && !wholeFile(bytes)) bytes = undefined
        if (!bytes) {
          try {
            bytes = await client.fetchFile(pics[i].file)
            // a tunnel breaks more often than a cable: half a picture is fetched again, never filed
            if (bytes && rented && !wholeFile(bytes)) throw new Error('only a part of it arrived')
          } catch (e) {
            // the output still sits on the server (timeout, reset, 5xx): stay collecting and try again, a few times
            if (TERMINAL.has(job.state) || stopped) return
            // a definite refusal (403, 404, ...) will not change on a retry; 408 and 429 are only "later"
            if (e instanceof ComfyHttpError && e.status >= 400 && e.status < 500 && e.status !== 408 && e.status !== 429) {
              fetchFails.delete(job.id)
              finishMissing(job, errMsg(e))
              return
            }
            const n = (fetchFails.get(job.id) ?? 0) + 1
            if (n >= FETCH_TRIES) {
              fetchFails.delete(job.id)
              finishMissing(job, rented ? `Could not fetch ${pics[i].file.filename} from the rental: ${errMsg(e)}` : errMsg(e))
              return
            }
            fetchFails.set(job.id, n)
            job.waitReason = `Could not fetch ${pics[i].file.filename} (try ${n} of ${FETCH_TRIES}): ${errMsg(e)}; trying again soon`
            lookAgain(job, rt)
            touch()
            return
          }
          fetchFails.delete(job.id) // the tries count per picture: a fetch that worked starts the next one afresh
        }
        if (!bytes) {
          finishMissing(job, `The server no longer has ${pics[i].file.filename}`)
          return
        }
        if (addsClosed) return // quitting: the library may be closed; the job stays collecting for the next start
        const meta = pics[i].file.meta
        // Video Combine tells nothing about its clip, so the clip itself is asked; what stays unknown stays out
        const isExtend = !!plan?.extend && pics[i].file.kind === 'video'
        const facts = (flow || isExtend) && pics[i].file.kind === 'video' ? readMp4Facts(bytes) : undefined
        // An extended clip: the frames are those of the file, else the server's, else what the join adds up to. The
        // joined file reads 24.003 fps, so the rate is the recipe's 24 and the length follows from the frames.
        const extendedFacts = isExtend
          ? (() => {
              const frames =
                facts?.frames ?? meta?.frames ?? (extendFrom?.info ? extendedFrames(extendFrom.info.frames, extendFrom.length) : undefined)
              return {
                width: facts?.width ?? meta?.width,
                height: facts?.height ?? meta?.height,
                fps: VIDEO_FPS,
                frames,
                durationS: frames !== undefined ? frames / VIDEO_FPS : undefined
              }
            })()
          : undefined
        if (extendedFacts && extendedFacts.frames === undefined) {
          // the length setting is the render, not the joined clip: never file the clip with that
          finishMissing(job, 'The length of the extended clip could not be read')
          return
        }
        const item = await deps.library.add({
          job: { ...job },
          outputIndex: i + 1,
          bytes,
          ext: sniffExt(bytes, pics[i].file.filename),
          ...(extendedFacts
            ? {
                video: extendedFacts,
                ...(extendFrom && extendedFacts.frames !== undefined ? extendedJoins(job, extendFrom, extendedFacts.frames) : {})
              }
            : facts || plan?.output.kind === 'video'
              ? {
                  video: {
                    width: meta?.width ?? facts?.width,
                    height: meta?.height ?? facts?.height,
                    fps: meta?.fps ?? facts?.fps,
                    frames: meta?.frames ?? facts?.frames,
                    durationS: meta?.duration ?? facts?.durationS
                  }
                }
              : {}),
          apiPrompt: built.graph,
          server: { id: cfg.id, name: cfg.name, url: cfg.url, gpuName: cleanGpuName(rt.stats?.gpuName) },
          recipeLabel: plan?.label ?? job.settings.recipeId,
          family: plan?.family ?? ''
        })
        items.push(item)
        added.push(item)
      }
      // a workflow loads its models every time, so its time with the loads is its time
      const wasCold = cold.has(job.id) && !plan?.workflow
      const seconds = execS ?? (job.startedAt !== undefined ? (job.finishedAt - job.startedAt) / 1000 : undefined)
      job.resultIds = items.map((i) => i.id)
      finish(job, 'done')
      if (!wasCold && seconds !== undefined && Number.isFinite(seconds) && seconds > 0) {
        const key = speedKey(job, cfg.id)
        const prev = speeds[key]
        speeds[key] = { s: prev ? prev.s * (1 - EMA_ALPHA) + seconds * EMA_ALPHA : seconds, n: (prev?.n ?? 0) + 1 }
      }
    } catch (e) {
      // after stop() a failure is the library closing under us: the job stays collecting for the next start
      if (TERMINAL.has(job.state) || stopped) return
      if ((e as { code?: string } | null)?.code === 'STUDIO_INDEX_WRITE') {
        // the files are written but the index refused them: stay collecting and try again on the next poll (the
        // library finds the written files by their name instead of writing them again)
        job.waitReason = `Filing the picture again soon: ${errMsg(e)}`
        const rt = job.serverId ? rts.get(job.serverId) : undefined
        if (rt) rt.needsReconcile = true
        touch()
        return
      }
      finishMissing(job, errMsg(e))
    } finally {
      // pictures filed in this pass are announced on every way out (done, failed, retry later): a retry finds them
      // filed and skips them, so nothing is announced twice
      // not after stop(): the library may be closed by then, and the window is going away
      if (added.length > 0 && !stopped) deps.onLibraryAdded(added)
      collecting.delete(job.id)
    }
  }

  const speedKey = (job: Job, serverId: string): string =>
    `${job.settings.recipeId}/${job.settings.workflow?.snapshot ?? job.settings.variantId}@${serverId}`

  // ------------------------------------------------------------------ polling, verifying and recovery

  async function pollServer(rt: ServerRt, seq: number, pollNo: number): Promise<void> {
    const wasOnline = rt.online
    const client = rt.handle.client
    try {
      const ticket = ++statsTicket
      const [stats, queue] = await Promise.all([client.systemStats(), client.queue()])
      noteStats(rt, stats, ticket)
      rt.queue = queue
      rt.online = true
      rt.error = undefined
      rt.silentAt = undefined
    } catch (e) {
      rt.online = false
      rt.error = errMsg(e)
      rt.polled = true
      rt.checkedAt = now()
      rt.silentAt ??= rt.checkedAt
      clearHeld(rt) // it may restart while out of reach
      forgetUploads(rt.handle.config.id)
      return
    }
    if (stopped) return
    rt.polled = true
    rt.checkedAt = now()
    rt.atWork = rt.queue.running.length + rt.queue.pending.length > 0
    if (rt.atWork && isLocal(rt.handle.config)) localBusyAt = rt.checkedAt
    if (!wasOnline && tracked(rt).length > 0) rt.needsReconcile = true
    // the tries to fetch a result were lost to the connection: they start afresh on the new one
    if (!wasOnline && isRental(rt.handle.config)) for (const j of tracked(rt)) fetchFails.delete(j.id)
    const queue = rt.queue as QueueState
    if (rt.needsReconcile) {
      rt.needsReconcile = false
      await reconcile(rt, queue)
    }
    await verifyTracked(rt, queue, seq)
    if (queue.running.some((x) => !isStudio(rt, x)) || queue.pending.some((x) => !isStudio(rt, x))) clearHeld(rt)
    await retryStops(rt, queue, pollNo)
  }

  const inQueue = (q: QueueState, promptId: string): 'running' | 'pending' | undefined =>
    q.running.some((x) => x.promptId === promptId) ? 'running' : q.pending.some((x) => x.promptId === promptId) ? 'pending' : undefined

  /** The server's queue is the check on our event-driven view: a job that is in neither list has ended or been lost. */
  async function verifyTracked(rt: ServerRt, queue: QueueState, seq: number): Promise<void> {
    for (const job of tracked(rt)) {
      if (job.state === 'collecting') continue
      if (inflight.has(job.id)) continue // its POST has not answered yet
      if ((queuedSeq.get(job.id) ?? 0) > seq) continue // queued after this poll began: not in its snapshot
      const where = inQueue(queue, job.promptId as string)
      if (where) {
        rt.misses.delete(job.id)
        confirm(job)
        if (where === 'running') markRunning(job, rt)
        continue
      }
      const n = (rt.misses.get(job.id) ?? 0) + 1
      rt.misses.set(job.id, n)
      if (n >= MISS_LIMIT) {
        rt.misses.delete(job.id)
        await resolveAbsent(job, rt)
      }
    }
  }

  /** A job we followed is not in the server's queue: finished (history), or the server restarted (file by name). */
  async function resolveAbsent(job: Job, rt: ServerRt): Promise<void> {
    let entry: HistoryEntry | null
    try {
      entry = await rt.handle.client.history(job.promptId as string)
    } catch {
      rt.needsReconcile = true
      return
    }
    if (TERMINAL.has(job.state) || inflight.has(job.id) || stopped) return
    if (entry) confirm(job)
    if (entry?.status === 'error') {
      finish(job, 'failed', entry.error ?? 'The server reported an error')
      return
    }
    if (!entry && unconfirmed.has(job.id)) {
      // sent, but the answer was lost and the server has never seen it: send it again
      sendAgain(job)
      return
    }
    if (!entry) {
      clearHeld(rt) // the server forgot our prompt: it restarted
      forgetUploads(rt.handle.config.id)
    }
    await collect(job, { immediate: true, lost: true })
  }

  /** Back to waiting. The old id stays on the stop list in case the lost request turns up after all. */
  function sendAgain(job: Job): void {
    if (stopped) return
    if (job.serverId && job.promptId) {
      // the old POST may still land and load models: its stop keeps the job's RAM until well after it could
      const r = reserve.get(job.id)
      stops.push({
        serverId: job.serverId,
        promptId: job.promptId,
        jobId: job.id,
        gib: r && liveReserve(r) ? r.gib : 0,
        since: pollsStarted,
        notBefore: now() + postTimeoutMs + 2 * pollMs,
        ...serverInfo(job.serverId),
        ...(exclusive.has(job.id) ? { exclusive: true as const } : {})
      })
    }
    const r = resends.get(job.id) ?? { n: 0 }
    r.n++
    resends.set(job.id, r)
    if (r.n > MAX_RESENDS) {
      // the server answers but never takes it: stop, so the jobs behind it get the server
      finish(job, 'failed', `The server did not take this job (sent ${r.n} times)${r.error ? `: ${r.error}` : ''}`)
      return
    }
    unconfirmed.delete(job.id)
    reserve.delete(job.id)
    exclusive.delete(job.id)
    cold.delete(job.id)
    queuedSeq.delete(job.id)
    job.state = 'waiting'
    job.serverId = undefined
    job.promptId = undefined
    job.queuedAt = undefined
    job.sampling = undefined
    job.waitReason = 'Sending again: the server never received it'
    writeNow()
    emitJobs()
    kick()
  }

  async function reconcile(rt: ServerRt, queue: QueueState): Promise<void> {
    for (const job of tracked(rt)) {
      if (inflight.has(job.id)) continue
      if (job.state === 'collecting') {
        await collect(job, { immediate: true, lost: true })
        continue
      }
      const where = inQueue(queue, job.promptId as string)
      if (where) {
        confirm(job)
        if (where === 'running') markRunning(job, rt)
        continue
      }
      await resolveAbsent(job, rt)
    }
  }

  /** Asks the server to drop a prompt of Studio's; on failure the next poll tries again. */
  async function tryStop(stop: Stop): Promise<void> {
    const rt = rts.get(stop.serverId)
    // a server switched off in Studio may still be at work on it
    const client = (rt?.handle ?? formerHandles.get(stop.serverId))?.client
    if (!client) return
    try {
      await client.deletePending([stop.promptId])
      if ((await client.interruptIfRunning(stop.promptId)) && rt) clearHeld(rt)
    } catch {
      // unreachable: retried at the next poll
    }
  }

  /** A stop (and its RAM) is released only once a /queue fetched after it shows the prompt neither running nor
   *  pending; until then the delete and interrupt are tried again. */
  async function retryStops(rt: ServerRt, queue: QueueState, pollNo: number): Promise<void> {
    for (const s of stops.filter((p) => p.serverId === rt.handle.config.id)) {
      if (inflight.has(s.jobId)) continue
      if (!inQueue(queue, s.promptId)) {
        const graceOver = s.notBefore === undefined || now() >= s.notBefore
        if (pollNo > s.since && graceOver && stops.includes(s)) {
          stops.splice(stops.indexOf(s), 1)
          writeNow()
        }
        continue
      }
      await tryStop(s)
    }
  }

  /** Notes which stops wait for a server that does not answer. One that was switched off or removed is asked here, as
   *  no poll reaches it. */
  async function watchSilence(): Promise<void> {
    await Promise.all(
      [...stops].map(async (st) => {
        const rt = rts.get(st.serverId)
        let answers = rt?.online === true
        const former = rt ? undefined : formerHandles.get(st.serverId)
        if (former && !inflight.has(st.jobId)) {
          try {
            const asked = now()
            const queue = await former.client.queue()
            answers = true
            if (inQueue(queue, st.promptId)) await tryStop(st)
            else if (asked >= (st.notBefore ?? 0) && stops.includes(st)) {
              stops.splice(stops.indexOf(st), 1)
              writeNow()
            }
          } catch {
            // gone, or only slow: the silence is counted
          }
        }
        if (answers) {
          silentSince.delete(st)
          if (st.givenUp) {
            delete st.givenUp
            writeNow()
          }
          return
        }
        const since = silentSince.get(st)
        if (since === undefined) silentSince.set(st, now())
        else if (!st.givenUp && now() - since >= SILENT_STOP_MS && now() >= (st.notBefore ?? 0)) {
          st.givenUp = true
          writeNow()
        }
      })
    )
  }

  /** Whether a stop still holds its machine. It stays on the list either way, and counts again once its server answers. */
  const holds = (st: Stop): boolean => st.givenUp !== true

  async function pollOnce(): Promise<void> {
    const servers = syncServers()
    failGone()
    const seq = dispatchSeq
    const mine = ++pollsStarted
    await Promise.all(servers.map((rt) => pollServer(rt, seq, mine).catch(() => undefined)))
    await watchSilence()
    emitServers()
  }

  /** One poll at a time. */
  function poll(): Promise<void> {
    const run = pollChain.then(pollOnce)
    pollChain = run.catch(() => undefined)
    return run
  }

  async function refresh(): Promise<ServerStatus[]> {
    await poll()
    await dispatch()
    return status()
  }

  function schedulePoll(): void {
    if (stopped) return
    pollTimer = unref(
      setTimeout(() => {
        void refresh()
          .catch(() => undefined)
          .then(schedulePoll)
      }, pollMs)
    )
  }

  // ------------------------------------------------------------------ dispatching

  /** The jobs that may be on a server: those queued or running when the pass began to hand out jobs, and those it sent
   *  since (only claim() makes a job queued). A pass asks about them for every waiting job and server, and the whole
   *  list can hold thousands of ended ones. One that has ended meanwhile is told by its state. */
  let sent: Job[] = []

  /** The job takes rt's feed slot. */
  function claim(job: Job, rt: ServerRt): void {
    job.state = 'queued'
    job.serverId = rt.handle.config.id
    sent.push(job)
    rt.atWork = true
    if (isLocal(rt.handle.config)) localBusyAt = now()
  }

  /** RAM still set aside on rt's machine, in all and per server that holds it. Counted by the machine key kept with
   *  each reservation, so a server switched off or removed from the list still counts. */
  function reservations(rt: ServerRt): { gib: number; by: Map<string, { gib: number; name: string }> } {
    const machine = machineOf(rt.handle.config)
    const by = new Map<string, { gib: number; name: string }>()
    const add = (serverId: string, m: string | undefined, name: string, gib: number): void => {
      if (gib <= 0) return
      if (m !== undefined && m !== ANY_MACHINE && m !== machine) return
      const cur = by.get(serverId)
      by.set(serverId, { gib: (cur?.gib ?? 0) + gib, name })
    }
    for (const [jobId, r] of reserve) {
      if (!liveReserve(r)) continue
      const j = sent.find((x) => x.id === jobId)
      if (!j || (j.state !== 'queued' && j.state !== 'running')) continue
      add(r.serverId, r.machine, r.name, r.gib)
    }
    // cancelled or abandoned prompts the server may still be loading
    for (const st of stops) if (holds(st)) add(st.serverId, st.machine, st.name ?? st.serverId, st.gib)
    let gib = 0
    for (const v of by.values()) gib += v.gib
    return { gib, by }
  }

  const reservedGiB = (rt: ServerRt): number => reservations(rt).gib

  /** " (22.0 GiB is still set aside for X, which is offline: cancel its jobs to release it)" when that applies. */
  function offlineNote(pool: ServerRt[]): string {
    const seen = new Map<string, { gib: number; name: string; why: string }>()
    for (const rt of pool) {
      if (!rt.online) continue
      for (const [serverId, v] of reservations(rt).by) {
        const other = rts.get(serverId)
        if (other?.online) continue
        const why = other ? 'offline' : 'switched off or removed'
        const prev = seen.get(serverId)
        seen.set(serverId, { gib: Math.max(prev?.gib ?? 0, v.gib), name: other?.handle.config.name ?? v.name, why })
      }
    }
    const parts = [...seen.values()].map((v) => `${v.gib.toFixed(1)} GiB is still set aside for ${v.name}, which is ${v.why}`)
    if (parts.length === 0) return ''
    return ` (${parts.join('; ')}: cancel its jobs to release it)`
  }

  const sizeKey = (rt: ServerRt, folder: string, file: string): string => `${rt.handle.config.id}\0${folder}\0${file}`

  async function sizeOf(rt: ServerRt, folder: string, file: string): Promise<number | undefined> {
    const key = sizeKey(rt, folder, file)
    if (isRental(rt.handle.config)) {
      // no file to look at: the rental's manager knows what it put there
      const size = deps.rental?.fileSize(rt.handle.config.id, { folder, file })
      sizeCache.set(key, { size, at: now() })
      return size
    }
    const hit = sizeCache.get(key)
    if (hit && (hit.size !== undefined || now() - hit.at < SIZE_RETRY_MS)) return hit.size
    let size: number | undefined
    try {
      size = await deps.fileSize(rt.handle, folder, file)
    } catch {
      size = undefined
    }
    sizeCache.set(key, { size, at: now() })
    return size
  }

  async function ramNeedGiB(rt: ServerRt, built: Built, variant: NonNullable<Plan['variant']>): Promise<number> {
    const models = built.models ?? []
    let total = 0
    for (const m of models) {
      const s = await sizeOf(rt, m.folder, m.file)
      if (s === undefined) return variant.ramGiB
      total += s
    }
    return models.length === 0 ? variant.ramGiB : toGiB(total)
  }

  /** What a job's LoRA files add when the base models are held (unknown sizes count LORA_FALLBACK_GIB each). */
  async function loraNeedGiB(rt: ServerRt, built: Built): Promise<number> {
    let total = 0
    for (const m of built.models ?? []) {
      if (m.folder !== 'loras') continue
      const size = await sizeOf(rt, m.folder, m.file)
      total += size === undefined ? LORA_FALLBACK_GIB : toGiB(size)
    }
    return total
  }

  /**
   * Whether the server still holds the job's models. Studio's record alone is not proof: another program's prompt
   * may have run and finished between two polls, and its events go only to that program. So the server's latest
   * finished prompt must be the one that set the record, and its queue may hold only Studio jobs with these models.
   * Anything else (or no answer) clears the record and the full RAM rule applies.
   */
  async function provenHeld(rt: ServerRt, built: Built): Promise<boolean> {
    const heldPrompt = rt.heldPrompt
    if (rt.held === undefined || rt.held !== built.modelKey || !heldPrompt) return false
    const id = rt.handle.config.id
    const sameModels = (j: Job): boolean => builts.get(j.id)?.modelKey === built.modelKey
    const lose = (): false => {
      if (rt.heldPrompt === heldPrompt) clearHeld(rt)
      return false
    }
    // a Studio job with other models was sent here since: the server will not hold these
    if (jobs.some((j) => j.serverId === id && (j.state === 'queued' || j.state === 'running') && !sameModels(j))) return lose()
    const client = rt.handle.client as ComfyClient & Partial<Pick<StudioComfyClient, 'latestHistoryId'>>
    if (typeof client.latestHistoryId !== 'function') return lose()
    let latest: string | null
    let queue: QueueState
    try {
      ;[latest, queue] = await Promise.all([client.latestHistoryId(), client.queue()])
    } catch {
      return lose()
    }
    rt.queue = queue
    const ours = (x: { promptId: string }): boolean =>
      jobs.some((j) => j.serverId === id && j.promptId === x.promptId && sameModels(j))
    if (latest !== heldPrompt || ![...queue.running, ...queue.pending].every(ours)) return lose()
    return rt.held === built.modelKey && rt.heldPrompt === heldPrompt
  }

  function setWait(job: Job, reason: string): void {
    if (job.waitReason === reason) return
    job.waitReason = reason
    // for display only, and made anew by the first pass after a restart: it can hold the free RAM, which changes at
    // almost every look, so the file is not written for it
    emitJobs()
  }

  /** What a workflow job meets on rt. */
  async function workflowFit(rt: ServerRt, graph: ApiGraph): Promise<WorkflowFit> {
    const runner = deps.workflows as WorkflowRunner
    try {
      const missing = await runner.missing(rt.handle, graph)
      if (missing.length > 0) return { missing, ramNeedGiB: 0 }
      const need = await runner.need(rt.handle, graph, (folder, file) => sizeOf(rt, folder, file))
      const all = toGiB(need.bytes)
      const total = rt.stats?.ramTotalGiB
      // more than the machine has: ComfyUI swaps the models in and out, as when you run it there yourself. It then gets
      // the machine to itself, and its largest file must fit
      const over = total !== undefined && all + deps.getSettings().ramMarginGiB > total
      const alone = need.exclusive ?? (over ? 'its models need more memory than the machine has' : undefined)
      return { missing, ramNeedGiB: over ? toGiB(need.largest) : all, ...(alone ? { alone } : {}) }
    } catch {
      return { missing: [], ramNeedGiB: 0, error: `${rt.handle.config.name} did not say which nodes it has` }
    }
  }

  /** Why `job` cannot start on rt's machine because a job there must be alone, or because it must be itself. A job that
   *  is only being collected is off the server, so it does not count. */
  function notAlone(job: Job, rt: ServerRt, alone: string | undefined): string | undefined {
    const { name } = rt.handle.config
    const machine = machineOf(rt.handle.config)
    const here = (m: string | undefined): boolean => m === undefined || m === ANY_MACHINE || m === machine
    const answers = (serverId: string): boolean => rts.get(serverId)?.online === true
    const others = sent.filter(
      (j) => j !== job && j.serverId !== undefined && (j.state === 'queued' || j.state === 'running') && here(reserve.get(j.id)?.machine ?? serverInfo(j.serverId).machine)
    )
    const stopping = stops.filter((st) => here(st.machine) && holds(st))
    const own = others.find((j) => exclusive.has(j.id))
    if (own || stopping.some((st) => st.exclusive)) {
      const silent = own?.serverId !== undefined && !answers(own.serverId) ? `, on ${serverInfo(own.serverId).name}, which does not answer: cancel that job to go on` : ''
      return `${name}: a workflow that must run alone is on this machine${silent}`
    }
    if (alone && (others.length > 0 || stopping.length > 0)) return `${name}: other RulZ Render jobs are on this machine, and this workflow must run alone (${alone})`
    return undefined
  }

  /** The hold, when it is about rt. */
  const holdOn = (rt: ServerRt): string | undefined => (isLocal(rt.handle.config) ? localHold : undefined)

  /** The reasons outside the RAM and feed rules why rt cannot take the job now. */
  function blockedBy(job: Job, rt: ServerRt, fit: WorkflowFit | undefined): string | undefined {
    return holdOn(rt) ?? blockedOtherwise(job, rt, fit)
  }

  function blockedOtherwise(job: Job, rt: ServerRt, fit: WorkflowFit | undefined): string | undefined {
    const { name } = rt.handle.config
    if (freeing.has(rt.handle.config.id)) return `${name} is freeing its memory`
    if (fit?.error) return fit.error
    if (fit && fit.missing.length > 0) return `${name} lacks nodes this workflow uses (${fit.missing.join(', ')})`
    const keeper = heldFree.get(machineOf(rt.handle.config))
    if (keeper !== undefined && keeper !== job.id) return `${name} is kept free for a workflow that must run alone`
    return notAlone(job, rt, fit?.alone)
  }

  /** Notes whether the job would have a server of this PC without the hold. RAM does not count: what was started under the
   *  hold fills it, and such a job must not wait for that for ever. */
  function noteHeldBack(job: Job, cands: PickCandidate[], req: PickRequest, fits: Map<string, WorkflowFit>): void {
    const waits = cands.some((c) => {
      const rt = rts.get(c.id)
      if (!rt || !c.online || holdOn(rt) === undefined) return false
      return blocker({ ...c, blockedBy: blockedOtherwise(job, rt, fits.get(c.id)), ramFreeGiB: Infinity }, req) === undefined
    })
    if (waits) heldBack.add(job.id)
    else heldBack.delete(job.id)
  }

  /** A job that must run alone could not start because others are on the machine: nothing new starts there in this pass,
   *  so its turn comes. */
  function keepFree(job: Job, pool: ServerRt[], fits: Map<string, WorkflowFit>): void {
    for (const rt of pool) {
      const fit = fits.get(rt.handle.config.id)
      const machine = machineOf(rt.handle.config)
      if (!rt.online || !fit?.alone || heldFree.has(machine)) continue
      if (notAlone(job, rt, fit.alone)) heldFree.set(machine, job.id)
    }
  }

  /**
   * A rental runs nothing but Studio's jobs, so what fills its memory while it is idle are the models of the job before.
   * ComfyUI keeps those until something makes it let go: without this the next job would wait for ever, and the rental
   * would cost money until its limit (seen live on 2026-12-16, H3 video after Krea 2). True when the job was dealt with.
   */
  async function makeRoom(job: Job, rt: ServerRt, c: PickCandidate, margin: number): Promise<boolean> {
    const free = rt.handle.client.freeMemory
    if (!free || !c.online || c.feedBusy || c.blockedBy || c.studioJobs > 0 || c.ramFreeGiB === undefined) return false
    if (c.ramFreeGiB - c.reservedGiB >= c.ramNeedGiB + margin) return false // it waits for something else
    const last = roomAsked.get(c.id)
    const asked = last?.job === job.id ? last : undefined
    if (asked && now() - asked.at >= ROOM_AGAIN_MS && asked.times >= ROOM_TRIES) {
      roomAsked.delete(c.id)
      finish(job, 'failed', `This needs ${c.ramNeedGiB.toFixed(1)} GiB of free RAM on ${c.name}, which has only ${Math.max(0, c.ramFreeGiB).toFixed(1)}, ${asked.done ? 'even with no other model loaded' : 'and ComfyUI there did not let go of the models it keeps'}.`)
      return true
    }
    setWait(job, `Making room in the memory of ${c.name}`)
    if (asked && now() - asked.at < ROOM_AGAIN_MS) return true
    const ask = { job: job.id, at: now(), times: (asked?.times ?? 0) + 1, done: false }
    roomAsked.set(c.id, ask)
    clearHeld(rt) // whatever it held is gone after this
    try {
      await free.call(rt.handle.client)
      ask.done = true
    } catch {
      // asked again in a minute
    }
    return true
  }

  /** Nothing runs or waits on this server, from any program, as far as its last /queue and Studio's own list say. */
  function idle(rt: ServerRt): boolean {
    const q = rt.queue
    if (!rt.online || !q || q.running.length > 0 || q.pending.length > 0) return false
    return !sent.some((j) => j.serverId === rt.handle.config.id && (j.state === 'queued' || j.state === 'running'))
  }

  /** Lacks RAM on a server of the user's own that could otherwise take the job now. */
  function onlyLacksRam(c: PickCandidate, req: PickRequest): boolean {
    if (c.rental || c.holds || !c.online || c.feedBusy || c.blockedBy || c.ramFreeGiB === undefined) return false
    if (req.requiresRtx50 && !isRtx50(c.gpuName)) return false
    return c.ramFreeGiB - c.reservedGiB < c.ramNeedGiB + req.ramMarginGiB
  }

  /**
   * ComfyUI keeps the last models in RAM until its next job, so a job that needs more than is left would wait for ever
   * (seen live on 2026-12-22, H3 video after Krea 2). On the user's own PC Studio does not unload them by itself: other
   * programs may use that ComfyUI. It offers the user a button on the job instead, while the server is idle.
   */
  function offerRoom(job: Job, cands: PickCandidate[], req: PickRequest): void {
    for (const c of cands) {
      const rt = rts.get(c.id)
      if (!rt || !onlyLacksRam(c, req) || !idle(rt)) continue
      const machine = machineOf(rt.handle.config)
      const freed = freedAt.get(machine)
      if (freed !== undefined && now() - freed < FREE_AGAIN_MS) continue
      // servers on one PC share its RAM: what an idle neighbour keeps loaded is in the way as well
      const ids = [...rts.values()]
        .filter((r) => r.handle.config.enabled && !isRental(r.handle.config) && machineOf(r.handle.config) === machine && !!r.handle.client.freeMemory && idle(r))
        .map((r) => r.handle.config.id)
      if (ids.length === 0) continue
      const taken = [...nextOffers.values()].flat()
      if (!ids.some((id) => taken.includes(id))) nextOffers.set(job.id, ids)
      return
    }
  }

  /** What the wait reason adds once the user has had the memory freed and it is still not enough. */
  function freedNote(cands: PickCandidate[], req: PickRequest): string {
    for (const c of cands) {
      const rt = rts.get(c.id)
      const freed = rt && onlyLacksRam(c, req) ? freedAt.get(machineOf(rt.handle.config)) : undefined
      if (freed === undefined) continue
      if (now() - freed < ROOM_SETTLES_MS) return '. ComfyUI is unloading its models'
      return '. ComfyUI was asked to unload its models and that was not enough: close other programs, or lower the RAM margin in Settings'
    }
    return ''
  }

  /** The user pressed the button of offerRoom(). */
  async function freeMemory(jobId: string): Promise<void> {
    const job = find(jobId)
    const ids = job?.state === 'waiting' ? freeOffers.get(jobId) : undefined
    if (!ids) throw new Error('This job does not wait for the memory of ComfyUI any more.')
    const targets = ids.filter((id) => !freeing.has(id)).flatMap((id) => rts.get(id) ?? [])
    if (targets.length === 0) return // a second click while the first is on its way
    for (const rt of targets) freeing.add(rt.handle.config.id) // from here on no job is sent there
    let done = 0
    let failed: string | undefined
    try {
      for (const rt of targets) {
        const { client, config } = rt.handle
        try {
          rt.queue = await client.queue() // the offer rests on a poll that may be seconds old
          if (stopped || !syncServers().includes(rt)) continue // closing, or the server was switched off meanwhile
          if (!idle(rt) || !client.freeMemory) continue
          clearHeld(rt)
          await client.freeMemory()
          clearHeld(rt)
          freedAt.set(machineOf(config), now())
          done++
        } catch (e) {
          failed = `${config.name} did not free its memory: ${errMsg(e)}`
        }
      }
    } finally {
      for (const rt of targets) freeing.delete(rt.handle.config.id)
      if (done > 0) for (const offers of [freeOffers, nextOffers]) offers.delete(jobId) // a pass may be under way
      emitJobs()
      kick()
    }
    if (failed) throw new Error(failed)
    if (done === 0 && !stopped) throw new Error('ComfyUI is busy with another job or was switched off, so its models were left loaded.')
  }

  // ------------------------------------------------------------------ this PC's cards for another program

  function holdLocal(reason: string): void {
    localHold = reason
    kick() // the jobs that wait say why
  }

  function releaseLocal(): void {
    if (localHold === undefined) return
    localHold = undefined
    // those jobs go first: until they are sent, or the usual time has passed, this PC does not count as idle
    if (localWaiting()) localBusyAt = now()
    heldBack.clear()
    kick()
  }

  const localWaiting = (): boolean => jobs.some((j) => j.state === 'waiting' && heldBack.has(j.id))

  function localIdleFor(): number {
    const local = syncServers().filter((rt) => isLocal(rt.handle.config))
    const atWork = (rt: ServerRt): boolean => {
      const { id } = rt.handle.config
      if (freeing.has(id)) return true
      // a server at work on a job can miss a few looks; one that is silent for long is off, and its job with it
      if (rt.silentAt !== undefined && now() - rt.silentAt >= SILENT_STOP_MS) return false
      if (rt.silentAt !== undefined && rt.atWork) return true
      return jobs.some((j) => j.serverId === id && (j.state === 'queued' || j.state === 'running'))
    }
    if (local.some(atWork)) localBusyAt = now()
    if (!started || local.some((rt) => !rt.polled)) return 0
    // known up to the oldest of the last looks
    return Math.max(0, Math.min(now(), ...local.map((rt) => rt.checkedAt)) - localBusyAt)
  }

  async function freeLocal(): Promise<void> {
    const targets = syncServers().filter((rt) => isLocal(rt.handle.config) && !!rt.handle.client.freeMemory && !freeing.has(rt.handle.config.id) && idle(rt))
    for (const rt of targets) freeing.add(rt.handle.config.id)
    try {
      await Promise.all(
        targets.map(async (rt) => {
          const { client, config } = rt.handle
          try {
            rt.queue = await client.queue()
            if (stopped || !idle(rt)) return
            clearHeld(rt)
            await client.freeMemory?.()
            clearHeld(rt)
            freedAt.set(machineOf(config), now())
          } catch (e) {
            console.warn(`RulZ Render: ${config.name} did not free its memory: ${errMsg(e)}`)
          }
        })
      )
    } finally {
      for (const rt of targets) freeing.delete(rt.handle.config.id)
      kick()
    }
  }

  /** Has the LoRA lists of these servers read until every LoRA of the job is known. Returns why the job cannot be built
   *  yet, when a list could not be read: which node loads a LoRA is never guessed. */
  async function learnLoras(job: Job, pool: ServerRt[], unknown: () => boolean): Promise<string | undefined> {
    const read = deps.readLoras
    if (!read) return undefined
    let problem: string | undefined
    for (const rt of pool) {
      if (!unknown()) return undefined
      const { id, name } = rt.handle.config
      if (!rt.online || lorasAsked.get(job.id)?.has(id)) continue
      let list = loraReads.get(id)
      const slow = list !== undefined // an earlier wait for it was given up: it wakes the queue when it is there
      if (!list) {
        list = Promise.resolve()
          .then(() => read(id))
          .then(
            () => true,
            () => false
          )
        loraReads.set(id, list)
        void list.then(() => loraReads.delete(id))
      }
      const noteAsked = (): void => void lorasAsked.set(job.id, (lorasAsked.get(job.id) ?? new Set<string>()).add(id))
      const got = slow ? undefined : await Promise.race([list, new Promise<undefined>((r) => unref(setTimeout(() => r(undefined), LORA_READ_MS)))])
      if (got) {
        noteAsked()
        continue
      }
      if (got === undefined)
        void list.then((ok) => {
          // This read counts: with a list that always takes this long, a LoRA it does not have would be asked for for ever.
          if (ok && job.state === 'waiting') noteAsked()
          if (!slow) kick()
        })
      problem = got === false ? `The LoRA list of ${name} could not be read; trying again` : `Waiting for the LoRA list of ${name}`
    }
    return unknown() ? problem : undefined
  }

  async function tryDispatch(job: Job, servers: ServerRt[]): Promise<void> {
    const plan = planOf(job.settings)
    const variant = plan?.variant
    if (!plan && isWorkflowJob(job.settings)) {
      finish(job, 'failed', WORKFLOW_LOST)
      return
    }
    if (!plan || !variant) {
      finish(job, 'failed', `Unknown recipe or variant: ${job.settings.recipeId} / ${job.settings.variantId}`)
      return
    }
    // an extension is checked again before it goes out: its clip may be gone from the input folder meanwhile
    if (plan.extend) {
      try {
        checkExtend(plan)
      } catch (e) {
        finish(job, 'failed', errMsg(e))
        return
      }
    }
    // an input upload failed a moment ago: wait out the pause (the wait reason says why) instead of spinning
    const retryAt = uploadRetryAt.get(job.id)
    if (retryAt !== undefined && now() < retryAt) return
    const rentalId = isRentalServerId(job.pinnedServerId) ? job.pinnedServerId : undefined
    if (rentalId) {
      if (plan.workflow) {
        finish(job, 'failed', WORKFLOW_NOT_RENTED)
        return
      }
      if (!rentalTakes(job, rentalId)) return
      if (!builts.get(job.id)?.inputs && deps.readLoras && job.settings.loras.some((l) => !deps.loraInfo(l.file))) {
        await deps.readLoras(rentalId).catch(() => undefined) // a LoRA that stays unknown is for files() to judge
        if (job.state !== 'waiting' || stopped) return
      }
    }
    // a rental bills by the hour: only a job that names it goes there
    const pool = servers.filter((s) => (job.pinnedServerId ? s.handle.config.id === job.pinnedServerId : !isRental(s.handle.config)))
    const loraUnknown = (): boolean => !plan.workflow && job.settings.loras.some((l) => !deps.loraInfo(l.file))
    let built = builts.get(job.id)
    if (!built || built.inputs === undefined) {
      if (!rentalId && loraUnknown()) {
        const why = await learnLoras(job, pool, loraUnknown)
        if (job.state !== 'waiting' || stopped) return
        if (why) {
          setWait(job, why)
          return
        }
      }
      try {
        const b = plan.build(job.id, pickIdOf(job))
        built = { graph: b.graph, modelKey: b.modelKey, models: b.models, inputs: b.inputs }
        // with a LoRA no server has listed yet it is built anew at the next try: another server may know its kind by then
        if (rentalId || !deps.readLoras || !loraUnknown()) builts.set(job.id, built)
        else builts.delete(job.id)
        job.sentPrompt = b.sentPrompt
      } catch (e) {
        finish(job, 'failed', `Could not build the job: ${errMsg(e)}`)
        return
      }
    }
    // its model files first: their sizes are known once they are there
    if (rentalId && !rentalTakes(job, rentalId, built.models ?? [])) return
    if (job.pinnedServerId && pool.length === 0) {
      setWait(job, rentalId ? RENTAL_AWAY : `${job.pinnedServerId} is not enabled`)
      return
    }
    const cands: PickCandidate[] = []
    /** What each holds-proof rested on: checked again right before the send. */
    const proofs = new Map<string, { heldPrompt?: string; epoch: number }>()
    /** For a workflow job: what each online server has and needs for it. */
    const fits = new Map<string, WorkflowFit>()
    for (const rt of pool) {
      const id = rt.handle.config.id
      const feedBusy = sent.some((j) => j.serverId === id && j.state === 'queued')
      // the proof costs two requests: only for a server that could take the job now
      const holds = !plan.workflow && rt.online && !feedBusy && (await provenHeld(rt, built))
      if (holds) proofs.set(id, { heldPrompt: rt.heldPrompt, epoch: rt.heldEpoch })
      const fit = plan.workflow && rt.online ? await workflowFit(rt, built.graph) : undefined
      if (fit) fits.set(id, fit)
      const ramNeed = !rt.online ? 0 : fit ? fit.ramNeedGiB : holds ? await loraNeedGiB(rt, built) : await ramNeedGiB(rt, built, variant)
      cands.push({
        id,
        name: rt.handle.config.name,
        order: servers.indexOf(rt),
        online: rt.online,
        feedBusy,
        holds,
        rental: isRental(rt.handle.config),
        ramFreeGiB: rt.stats?.ramFreeGiB,
        vramFreeMiB: rt.stats?.vramFreeMiB,
        reservedGiB: reservedGiB(rt),
        ramNeedGiB: ramNeed,
        gpuName: cleanGpuName(rt.stats?.gpuName),
        studioJobs: sent.filter((j) => j.serverId === id && (j.state === 'queued' || j.state === 'running')).length,
        secondsPerJob: speeds[speedKey(job, id)]?.s
      })
    }
    if (job.state !== 'waiting' || stopped) return
    const req = {
      vramNeedMiB: variant.vramMiB,
      ramMarginGiB: deps.getSettings().ramMarginGiB,
      prefersNvfp4: !!variant.prefersNvfp4,
      requiresRtx50: !!variant.requiresRtx50
    }
    if (req.requiresRtx50 && job.pinnedServerId && cands.length === 1 && cands[0].online && cands[0].gpuName && !isRtx50(cands[0].gpuName)) {
      // pinned to a card this can never run on: waiting would be forever
      finish(job, 'failed', `${cands[0].name} is an ${cands[0].gpuName}, and ${plan.label} needs an RTX 50 card. Pick a different card.`)
      return
    }
    const lacks = (id: string): boolean => (fits.get(id)?.missing.length ?? 0) > 0
    if (cands.length > 0 && cands.every((c) => c.online && lacks(c.id))) {
      // every server was asked (an offline one would still be waited for)
      const what = cands.map((c) => `${c.name}: ${fits.get(c.id)?.missing.join(', ')}`).join('; ')
      finish(job, 'failed', `No server has every node this workflow uses. Missing on ${what}`)
      return
    }
    const able = cands.filter((c) => !lacks(c.id))
    const never = neverFits(req.requiresRtx50 ? able.filter((c) => !c.gpuName || isRtx50(c.gpuName)) : able, req.ramMarginGiB, built.modelKey)
    if (never) {
      finish(job, 'failed', never)
      return
    }
    // nothing is awaited between this and the pick, so what is on the machines cannot change
    for (const c of cands) {
      const rt = rts.get(c.id)
      if (rt && c.online) c.blockedBy = blockedBy(job, rt, fits.get(c.id))
    }
    noteHeldBack(job, cands, req, fits)
    // emptied a moment ago: what is free now is all it can have, so the margin for other programs is not asked for
    const emptied = rentalId ? roomAsked.get(rentalId) : undefined
    if (emptied?.done && emptied.job === job.id && now() - emptied.at >= ROOM_SETTLES_MS) req.ramMarginGiB = Math.min(req.ramMarginGiB, EMPTIED_MARGIN_GIB)
    const pick = pickServer(cands, req)
    if (!('reason' in pick)) heldBack.delete(job.id)
    if ('reason' in pick) {
      keepFree(job, pool, fits)
      if (rentalId && pool.length === 1 && (await makeRoom(job, pool[0], cands[0], req.ramMarginGiB))) return
      offerRoom(job, cands, req)
      setWait(job, /GiB free RAM, has/.test(pick.reason) ? pick.reason + offlineNote(pool) + freedNote(cands, req) : pick.reason)
      return
    }
    const chosen = cands.find((c) => c.id === pick.id) as PickCandidate
    const rt = rts.get(pick.id)
    if (!rt) {
      again = true // it left the list during this pass
      return
    }
    if (chosen.ramNeedGiB > 0 || plan.workflow) {
      // the pass awaited file sizes and proofs since the stats were read: the RAM line is checked on fresh numbers
      try {
        await readStats(rt)
      } catch {
        rt.online = false
        rt.error = 'The server stopped answering'
        clearHeld(rt)
        forgetUploads(rt.handle.config.id)
        setWait(job, `${rt.handle.config.name} is offline`)
        return
      }
      if (job.state !== 'waiting' || stopped) return
      const fresh: PickCandidate = {
        ...chosen,
        online: rt.online,
        feedBusy: sent.some((j) => j.serverId === pick.id && j.state === 'queued'),
        ramFreeGiB: rt.stats?.ramFreeGiB,
        vramFreeMiB: rt.stats?.vramFreeMiB,
        reservedGiB: reservedGiB(rt),
        blockedBy: blockedBy(job, rt, fits.get(pick.id))
      }
      const why = blocker(fresh, req)
      if (why) {
        noteHeldBack(job, [fresh], req, fits)
        keepFree(job, [rt], fits)
        offerRoom(job, [fresh], req)
        setWait(job, `Waiting: ${why}${/GiB free RAM, has/.test(why) ? offlineNote(pool) + freedNote([fresh], req) : ''}`)
        return
      }
    }
    // the affinity may have been lost while this pass awaited (socket, foreign prompt, restart): decide again
    const proof = proofs.get(pick.id)
    if (chosen.holds && (!proof || !rt.online || rt.held !== built.modelKey || rt.heldPrompt !== proof.heldPrompt || rt.heldEpoch !== proof.epoch)) {
      again = true
      return
    }
    // this pass awaited: the rental may have been stopped, or may be losing its files, since it was asked
    if (rentalId && !rentalTakes(job, rentalId, built.models ?? [])) return
    if (!builts.has(job.id)) {
      if (!loraUnknown() || !lorasAsked.get(job.id)?.has(pick.id)) {
        again = true // the kind became known, or the server came online, during this pass: build it with what is known now
        return
      }
      builts.set(job.id, built)
    }
    if (fits.get(pick.id)?.alone) exclusive.add(job.id)
    roomAsked.delete(pick.id)
    freedAt.delete(machineOf(rt.handle.config))
    await send(job, rt, built, plan, chosen)
  }

  /** A message when the job can never be sent: its RAM need plus the margin is more than every server's machine has
   *  (all online servers with a known total, none holding the models). */
  function neverFits(cands: PickCandidate[], margin: number, modelKey: string): string | undefined {
    // a server that holds the models (even one busy now) can take it warm later
    if (cands.length === 0 || cands.some((c) => !c.online || c.holds || rts.get(c.id)?.held === modelKey)) return undefined
    const totals = cands.map((c) => rts.get(c.id)?.stats?.ramTotalGiB)
    if (totals.some((t) => t === undefined)) return undefined
    if (!cands.every((c, i) => c.ramNeedGiB + margin > (totals[i] as number))) return undefined
    const c = cands[0]
    if (c.rental) {
      return (
        `Needs ${(c.ramNeedGiB + margin).toFixed(1)} GiB of RAM on ${c.name} (models + ${margin} GiB margin), ` +
        `more than it has in all (${(totals[0] as number).toFixed(1)} GiB)`
      )
    }
    return (
      `Needs ${(c.ramNeedGiB + margin).toFixed(1)} GiB of RAM (models + ${margin} GiB margin), ` +
      `more than the server's machine has in all (${(totals[0] as number).toFixed(1)} GiB)`
    )
  }

  /**
   * Studio picks the prompt id itself and saves it with the job before the POST, so a lost answer (timeout, dropped
   * connection) is looked up by that id instead of guessed: only a definite 4xx fails the job. Until the server
   * confirms, the job stays queued there and keeps its RAM reservation.
   *
   * A job with inputs (edits) claims the server first (queued there in memory, with its reservation, so no other
   * dispatch takes the slot), uploads them, and only then gets its prompt id: while it uploads it has none, so
   * nothing on disk can say it was sent (a crash then sends it again after the restart), polls do not follow it,
   * and a cancel ends it without anything to take back.
   */
  async function send(job: Job, rt: ServerRt, built: Built, plan: Plan, cand: PickCandidate): Promise<void> {
    claim(job, rt)
    job.promptId = undefined
    job.queuedAt = now()
    job.waitReason = undefined
    job.error = undefined
    queuedSeq.set(job.id, ++dispatchSeq)
    if (!cand.holds) {
      clearHeld(rt) // the server loads other models now
      cold.add(job.id)
    }
    if (cand.ramNeedGiB > 0) setReserve(job.id, rt.handle.config.id, cand.ramNeedGiB)
    const inputs = built.inputs ?? []
    if (inputs.length === 0) {
      await post(job, rt, built, plan)
      return
    }
    // Uploads run beside the dispatch pass, so one slow upload does not hold back the other servers: the job stays
    // queued on rt in memory (its feed slot and reservation keep other jobs off it) until it is posted or put back.
    const epoch = rt.heldEpoch
    emitJobs()
    const p = (async () => {
      if (!(await uploadInputs(job, rt, inputs))) return
      if (cand.holds && (rt.heldEpoch !== epoch || !rt.online)) {
        // the warm pick was proven before the upload; the server may have restarted or run another prompt since,
        // and a cold load was never checked against the RAM line: decide again
        uploadRollback(job, rt, `${rt.handle.config.name} changed while the ${inputs.some(isClipRef) ? 'clip' : 'picture'} was sent; choosing again`, false)
        return
      }
      // the hold came during the upload
      const hold = holdOn(rt)
      if (hold) {
        uploadRollback(job, rt, `Waiting: ${hold}`, false)
        return
      }
      // a poll that began during the upload has a snapshot from before the POST: it must not count a miss
      queuedSeq.set(job.id, ++dispatchSeq)
      await post(job, rt, built, plan)
    })().catch((e) => console.warn(`RulZ Render: sending ${job.id} failed: ${errMsg(e)}`))
    running.add(p) // stop() waits for it (bounded)
    void p.finally(() => running.delete(p))
  }

  /** POST /prompt with Studio's own prompt id (the job is already claimed on rt and its inputs are there). */
  async function post(job: Job, rt: ServerRt, built: Built, plan: Plan): Promise<void> {
    uploadRetryAt.delete(job.id)
    const promptId = randomUUID()
    job.promptId = promptId
    unconfirmed.add(job.id)
    inflight.add(job.id)
    if (!writeNow()) {
      // the intent could not be saved: a crash now would lose the prompt id and the RAM reservation. Nothing is sent;
      // the job goes back to waiting and is tried again after a pause.
      uploadRollback(job, rt, `The queue file (jobs.json) could not be saved: ${lastSaveError}; trying again`, true)
      return
    }
    // the intent with its prompt id is on disk before the server can have it
    emitJobs()
    const extra: { previewMethod?: string; promptId?: string } = { previewMethod: plan.previewMethod, promptId }
    let res: { promptId: string; number: number }
    try {
      res = await rt.handle.client.queuePrompt(built.graph, extra)
    } catch (e) {
      inflight.delete(job.id)
      if (e instanceof ComfyHttpError && e.status >= 400 && e.status < 500) {
        // a definite no: nothing was queued
        unconfirmed.delete(job.id)
        for (const st of stops.filter((x) => x.jobId === job.id && x.promptId === promptId)) stops.splice(stops.indexOf(st), 1)
        // the refusal may be about an input the server no longer has (its input folder cleaned): this job's inputs
        // are uploaded again next time. Only its own hashes go (no epoch bump), so other uploads are not disturbed.
        const mine = uploaded.get(rt.handle.config.id)
        for (const ref of built.inputs ?? []) mine?.delete(shaOf(ref))
        if (!TERMINAL.has(job.state)) finish(job, 'failed', describeComfyError(e))
        writeNow()
        return
      }
      // no answer: the server may have queued it; the polls look for it by its id
      rt.error = errMsg(e)
      if (!TERMINAL.has(job.state)) resends.set(job.id, { n: resends.get(job.id)?.n ?? 0, error: errMsg(e) })
      for (const st of stops) if (st.jobId === job.id) st.since = pollsStarted
      if (!TERMINAL.has(job.state)) setWait(job, `${rt.handle.config.name} did not answer; looking for the job there`)
      requestPoll()
      return
    }
    inflight.delete(job.id)
    unconfirmed.delete(job.id)
    if (res.promptId !== promptId) {
      // a server that makes its own ids
      for (const st of stops) if (st.jobId === job.id && st.promptId === promptId) st.promptId = res.promptId
      if (job.promptId === promptId) job.promptId = res.promptId
      endedCopies.delete(job) // it may have been cancelled meanwhile
    }
    if (TERMINAL.has(job.state)) {
      // cancelled (or ended) while the request was in flight: make sure it is taken back out
      for (const st of stops.filter((x) => x.jobId === job.id)) {
        st.since = pollsStarted
        await tryStop(st)
      }
      writeNow()
      return
    }
    writeNow()
    touch()
    replayOrphans(rt, job)
  }

  /** Whether a job that is uploading its inputs still owns its claim on the server (not cancelled, not quitting). */
  const stillUploading = (job: Job, serverId: string): boolean =>
    !stopped && job.state === 'queued' && job.serverId === serverId && !job.promptId

  /** Back to waiting after an upload that did not go through: nothing was sent, so nothing is counted as sent or
   *  searched for. With a pause, the job is not tried again before uploadRetryMs. */
  function uploadRollback(job: Job, rt: ServerRt, reason: string, pause: boolean): void {
    reserve.delete(job.id)
    exclusive.delete(job.id)
    cold.delete(job.id)
    queuedSeq.delete(job.id)
    unconfirmed.delete(job.id)
    inflight.delete(job.id)
    rt.misses.delete(job.id)
    job.state = 'waiting'
    job.serverId = undefined
    job.promptId = undefined
    job.queuedAt = undefined
    job.sampling = undefined
    job.waitReason = reason
    if (pause) {
      const at = now() + uploadRetryMs
      uploadRetryAt.set(job.id, at)
      unref(
        setTimeout(() => {
          // the timer is the wake-up: end the pause here so a clock that disagrees by a little cannot skip it
          if (uploadRetryAt.get(job.id) === at) uploadRetryAt.delete(job.id)
          kick()
        }, uploadRetryMs)
      )
    } else kick()
    writeNow()
    emitJobs()
  }

  /** Uploads the job's inputs to rt (those not uploaded there in this run yet). True when all are there and the job
   *  may be sent; false when it was failed, put back to waiting, cancelled meanwhile, or Studio is quitting. */
  async function uploadInputs(job: Job, rt: ServerRt, refs: (InputRef | ClipRef)[]): Promise<boolean> {
    const serverId = rt.handle.config.id
    const serverName = rt.handle.config.name
    const epoch0 = uploadEpoch.get(serverId) ?? 0
    /** The server restarted, went offline or was replaced since the uploads began: what is there is unknown. */
    const changed = (): boolean => rts.get(serverId) !== rt || (uploadEpoch.get(serverId) ?? 0) !== epoch0
    let allowedMs = uploadTimeoutMs // grows with the size of the files
    const started = Date.now()
    const TIMED_OUT = Symbol('timeout')
    /** Resolves with TIMED_OUT once the job's whole upload time is used up (the late answer is ignored). */
    const bounded = <T>(work: Promise<T>): Promise<T | typeof TIMED_OUT> => {
      let timer: ReturnType<typeof setTimeout> | undefined
      const late = new Promise<typeof TIMED_OUT>((r) => {
        timer = unref(setTimeout(() => r(TIMED_OUT), Math.max(0, started + allowedMs - Date.now())))
      })
      work.catch(() => undefined) // a loser that fails later must not be an unhandled rejection
      return Promise.race([work, late]).finally(() => clearTimeout(timer))
    }
    const timedOut = (what: string): false => {
      if (stillUploading(job, serverId)) {
        uploadRollback(job, rt, `Sending the ${what} to ${serverName} took longer than ${Math.round(allowedMs / 1000)} s; trying again`, true)
      }
      return false
    }
    for (const ref of refs) {
      const clip = isClipRef(ref)
      const want = clip ? clipUploadName(ref) : inputUploadName(ref) // 'rulz-studio/<sha>.png' or '.mp4'
      const sha = shaOf(ref)
      // what the file is called in the messages
      const sent = clip ? 'clip' : 'picture'
      const thing = clip ? 'clip to extend' : 'picture to edit'
      if (uploaded.get(serverId)?.has(sha)) continue
      const store = deps.inputs
      if (!store) {
        finish(job, 'failed', `RulZ Render's input folder is not available, so the ${thing} cannot be sent`)
        return false
      }
      let bytes: Uint8Array | null
      try {
        const got = await bounded(store.read(ref))
        if (got === TIMED_OUT) return timedOut(sent)
        bytes = got
      } catch (e) {
        if (!stillUploading(job, serverId)) return false
        uploadRollback(job, rt, `Could not read the ${thing}: ${errMsg(e)}; trying again`, true)
        return false
      }
      if (!stillUploading(job, serverId)) return false
      if (!bytes) {
        finish(job, 'failed', clip ? CLIP_GONE : INPUT_GONE)
        return false
      }
      allowedMs += uploadExtraMs(bytes.length)
      let res: { name: string; subfolder: string }
      try {
        const send = (overwrite: boolean): Promise<{ name: string; subfolder: string } | typeof TIMED_OUT> =>
          bounded(rt.handle.client.uploadImage(want.slice(UPLOAD_SUBFOLDER.length + 1), bytes, { subfolder: UPLOAD_SUBFOLDER, overwrite }))
        // ComfyUI overwrites in place, and an extension reads its clip again at its very end: a clip sent once more while
        // another job runs on it must not be rewritten. Without overwrite the server keeps an identical file as it is and
        // answers with its name; another name means the file there is damaged, and only then is it replaced.
        let answer = await send(!clip)
        if (clip && answer !== TIMED_OUT && uploadedAs(answer) !== want) {
          if (!stillUploading(job, serverId)) return false
          allowedMs += uploadExtraMs(bytes.length)
          answer = await send(true)
        }
        if (answer === TIMED_OUT) return timedOut(sent)
        res = answer
      } catch (e) {
        if (!stillUploading(job, serverId)) return false
        if (e instanceof ComfyHttpError && e.status >= 400 && e.status < 500) {
          finish(job, 'failed', `${serverName} refused the ${thing}: ${describeComfyError(e)}`)
          return false
        }
        uploadRollback(job, rt, `Could not send the ${sent} to ${serverName}: ${errMsg(e)}; trying again`, true)
        return false
      }
      if (!stillUploading(job, serverId)) return false
      const got = uploadedAs(res)
      if (got !== want) {
        // the server renamed it: sending would render whatever picture has the expected name
        finish(job, 'failed', `${serverName} stored the ${thing} as "${got}" instead of "${want}", so the job was not sent`)
        return false
      }
      if (changed()) {
        // restarted, offline or replaced meanwhile: the file may be gone and the cache was just cleared, so it is
        // not recorded; choose again (a cold load also gets its RAM check again)
        uploadRollback(job, rt, `${serverName} changed while the ${sent} was sent; choosing again`, false)
        return false
      }
      let set = uploaded.get(serverId)
      if (!set) uploaded.set(serverId, (set = new Set()))
      set.add(sha)
    }
    if (changed()) {
      uploadRollback(job, rt, `${serverName} changed while the ${refs.some(isClipRef) ? 'clip' : 'picture'} was sent; choosing again`, false)
      return false
    }
    return true
  }

  /** Free RAM is the safety line for loading models, so look again before handing out jobs. */
  async function freshStats(servers: ServerRt[]): Promise<void> {
    await Promise.all(
      servers
        .filter((r) => r.online)
        .map(async (rt) => {
          try {
            await readStats(rt)
          } catch {
            rt.online = false
            rt.error = 'The server stopped answering'
            clearHeld(rt)
            forgetUploads(rt.handle.config.id)
          }
        })
    )
  }

  async function dispatchPass(): Promise<void> {
    const servers = syncServers()
    failGone()
    if (servers.some((r) => !r.polled)) await poll()
    else if (jobs.some((j) => j.state === 'waiting')) await freshStats(servers)
    heldFree.clear()
    nextOffers = new Map()
    // after the awaits above, in one step with the list of waiting jobs: no job is in both
    sent = jobs.filter((j) => j.state === 'queued' || j.state === 'running')
    for (const job of jobs.filter((j) => j.state === 'waiting')) {
      if (job.state !== 'waiting' || stopped) continue
      try {
        await tryDispatch(job, servers)
      } catch (e) {
        console.warn(`RulZ Render: dispatch of ${job.id} failed: ${errMsg(e)}`)
      }
    }
    const changed = JSON.stringify([...nextOffers]) !== JSON.stringify([...freeOffers])
    freeOffers = nextOffers
    if (changed) emitJobs()
  }

  function dispatch(): Promise<void> {
    if (dispatching) {
      again = true
      return dispatching
    }
    dispatching = (async () => {
      try {
        do {
          again = false
          await dispatchPass()
        } while (again && !stopped)
      } finally {
        dispatching = undefined
      }
    })()
    return dispatching
  }

  // ------------------------------------------------------------------ cancelling

  /** Ends the jobs as one step, so no waiting one is sent while the others are being stopped, and then takes what is on
   *  the servers back out. */
  async function cancelJobs(list: Job[]): Promise<void> {
    const made: Stop[] = []
    together(() => {
      for (const job of list) {
        const stop = endCancelled(job)
        if (stop) made.push(stop)
      }
    })
    for (const stop of made) await tryStop(stop)
  }

  /** Marks one job cancelled. Returns the stop of its prompt when it may be on a server. */
  function endCancelled(job: Job): Stop | undefined {
    if (job.state === 'waiting') {
      finish(job, 'cancelled')
      return undefined
    }
    // collecting and finished jobs: nothing left to stop
    if (job.state !== 'queued' && job.state !== 'running') return undefined
    const r = reserve.get(job.id)
    // the RAM a load in progress takes stays reserved until the server has really dropped the prompt
    const gib = r && liveReserve(r) ? r.gib : 0
    const wasRunning = job.state === 'running'
    const serverId = job.serverId
    const promptId = job.promptId
    const alone = exclusive.has(job.id) ? { exclusive: true as const } : {}
    finish(job, 'cancelled')
    const rt = serverId ? rts.get(serverId) : undefined
    if (wasRunning && rt) clearHeld(rt) // stopped part-way: what is loaded is unknown
    if (!serverId || !promptId) return undefined
    const stop: Stop = { serverId, promptId, jobId: job.id, gib, since: pollsStarted, ...serverInfo(serverId), ...alone }
    stops.push(stop)
    writeNow()
    return stop
  }

  // ------------------------------------------------------------------ public interface

  /** Edits read stored inputs: each must be in the input store, or the request is refused in plain words. */
  function checkInputs(settings: JobSettings): void {
    const plan = planOf(settings)
    if (!plan) return // the dispatch fails the job with its own message
    const refs = plan.refs() // also refuses a missing picture, mask or clip
    if (refs.length === 0) return
    if (!deps.inputs) throw new Error(`RulZ Render's input folder is not available, so the ${plan.extend ? 'clip to extend' : 'picture to edit'} cannot be sent`)
    for (const ref of refs) {
      if (isClipRef(ref) ? !deps.inputs.clipInfo(ref) : !deps.inputs.info(ref)) throw new Error(isClipRef(ref) ? CLIP_GONE : INPUT_GONE)
    }
    if (plan.extend) checkExtend(plan)
  }

  /** An extension: the settings' size must be the clip's own, and the clip must have room for the length asked for.
   *  Refused in plain words, before anything is queued or sent. */
  function checkExtend(plan: Plan): void {
    const want = plan.extend?.()
    if (!want) return
    const info = deps.inputs?.clipInfo(want.clip)
    if (!info) throw new Error(CLIP_GONE)
    if (want.width !== info.width || want.height !== info.height) {
      throw new Error(`The extension is set to ${want.width} x ${want.height}, but the clip is ${info.width} x ${info.height}. An extension has to be the size of its clip.`)
    }
    const problem = extendProblem(info.frames, want.length)
    if (problem) throw new Error(problem)
  }

  /** Whether the job's recipe has a seed (a plain upscale has none: no seed may be written into its values). An
   *  unknown recipe keeps the old behaviour; its job fails at dispatch anyway. */
  function takesSeed(settings: JobSettings): boolean {
    return planOf(settings)?.takesSeed ?? true
  }

  /** 'edit' and 'edit: <task>' for edit recipes, before the given tags (no duplicates); undefined when none. */
  function tagsFor(settings: JobSettings, given: string[] | undefined): string[] | undefined {
    const out: string[] = []
    for (const t of [...(planOf(settings)?.tags ?? []), ...(given ?? [])]) if (!out.some((x) => x.toLowerCase() === t.toLowerCase())) out.push(t)
    return out.length > 0 ? out : undefined
  }

  function submit(req: BatchRequest): { batchId: string; jobIds: string[] } {
    if (isWorkflowJob(req.settings)) throw new Error(WORKFLOW_ONLY_FORM)
    checkInputs(req.settings)
    const tags = tagsFor(req.settings, undefined)
    // the picture may have been trashed since the edit began: the job is kept, the link is dropped
    const sourceItemId =
      typeof req.sourceItemId === 'string' && req.sourceItemId && deps.library.get(req.sourceItemId) ? req.sourceItemId : undefined
    const t = now()
    const count = Math.min(64, Math.max(1, Math.floor(Number(req.count)) || 1))
    const batchId = makeId(t, random, usedBatchIds)
    const jobIds: string[] = []
    for (let i = 0; i < count; i++) {
      const id = makeId(t, random, usedIds)
      const settings = structuredClone(req.settings)
      if (takesSeed(settings)) settings.values.seed = seedFor(req.seedMode, req.settings.values.seed, i, random)
      jobs.push({
        id,
        batchId,
        index: i,
        settings,
        sentPrompt: String(settings.values.prompt ?? ''),
        state: 'waiting',
        pinnedServerId: req.gpu === 'both' ? undefined : req.gpu,
        createdAt: t,
        resultIds: [],
        ...(tags ? { tags: [...tags] } : {}),
        ...(sourceItemId ? { sourceItemId } : {})
      })
      jobIds.push(id)
    }
    saveNow()
    syncServers()
    void dispatch().catch(() => undefined)
    return { batchId, jobIds }
  }

  /** One batch of jobs with their own settings (test cells): seeds exactly as given (clamped like submit's). */
  function submitJobs(req: JobListRequest): { batchId: string; jobIds: string[] } {
    const entries = Array.isArray(req.jobs) ? req.jobs : []
    if (entries.length < 1 || entries.length > TEST_MAX_CELLS) {
      throw new Error(`A test queues 1 to ${TEST_MAX_CELLS} pictures, not ${entries.length}.`)
    }
    if (entries.some((entry) => isWorkflowJob(entry.settings))) throw new Error(WORKFLOW_ONLY_FORM)
    for (const entry of entries) checkInputs(entry.settings)
    // like submit(): a picture trashed since the clip began only drops the link
    const sourceItemId =
      typeof req.sourceItemId === 'string' && req.sourceItemId && deps.library.get(req.sourceItemId) ? req.sourceItemId : undefined
    const t = now()
    const batchId = makeId(t, random, usedBatchIds)
    // the test's own id names its grid picture ('<testId>-1'): no job may get the same id
    if (req.testId) usedIds.add(req.testId)
    const jobIds: string[] = []
    entries.forEach((entry, i) => {
      const id = makeId(t, random, usedIds)
      const tags = tagsFor(entry.settings, req.tags)
      const settings = structuredClone(entry.settings)
      if (takesSeed(settings)) settings.values.seed = normalizeSeed(settings.values.seed)
      const promptPattern = entry.promptPattern ? structuredClone(entry.promptPattern) : undefined
      jobs.push({
        id,
        batchId,
        index: i,
        settings,
        sentPrompt: String(settings.values.prompt ?? ''),
        state: 'waiting',
        pinnedServerId: req.gpu === 'both' ? undefined : req.gpu,
        createdAt: t,
        resultIds: [],
        ...(req.testId ? { testId: req.testId } : {}),
        ...(tags ? { tags: [...tags] } : {}),
        ...(sourceItemId ? { sourceItemId } : {}),
        ...(promptPattern ? { promptPattern } : {})
      })
      jobIds.push(id)
    })
    // The jobs are queued from here on: nothing below may make the call fail (a caller that sees a throw takes the
    // pictures as not queued), so a failure to save, announce or look at the servers is left to the next pass.
    try {
      saveNow()
      syncServers()
    } catch (e) {
      console.warn(`RulZ Render: after queueing a test: ${errMsg(e)}`)
    }
    void dispatch().catch(() => undefined)
    return { batchId, jobIds }
  }

  /** One batch of workflow jobs. All are checked before the first is queued: the snapshot is there, every value has its
   *  place, and the pictures are in the input store. */
  function submitWorkflow(req: { jobs: JobSettings[]; gpu: string }): { batchId: string; jobIds: string[] } {
    if (req.jobs.length < 1 || req.jobs.length > WORKFLOW_COUNT_MAX) throw new Error(`Run between 1 and ${WORKFLOW_COUNT_MAX} at a time.`)
    if (isRentalServerId(req.gpu)) throw new Error(WORKFLOW_NOT_RENTED)
    for (const settings of req.jobs) {
      if (settings.recipeId !== WORKFLOW_RECIPE_ID || !settings.workflow || !deps.workflows) throw new Error('That is not a run of a workflow form.')
      checkInputs(settings)
    }
    const t = now()
    const batchId = makeId(t, random, usedBatchIds)
    const jobIds: string[] = []
    req.jobs.forEach((given, i) => {
      const id = makeId(t, random, usedIds)
      const settings = structuredClone(given)
      const tags = tagsFor(settings, undefined)
      jobs.push({
        id,
        batchId,
        index: i,
        settings,
        sentPrompt: String(settings.values.prompt ?? ''),
        state: 'waiting',
        pinnedServerId: req.gpu === 'both' ? undefined : req.gpu,
        createdAt: t,
        resultIds: [],
        ...(tags ? { tags } : {})
      })
      jobIds.push(id)
    })
    saveNow()
    syncServers()
    void dispatch().catch(() => undefined)
    return { batchId, jobIds }
  }

  /** Why an ended job cannot be queued again, in plain words; undefined when it can. */
  function retryProblem(job: Job | undefined, gpu: string, listed: (testId: string) => boolean): string | undefined {
    if (!job) return 'This job is not in the queue any more. It was retried already, or cleared.'
    if (job.state === 'done') return 'This job is done, so there is nothing to retry.'
    if (!TERMINAL.has(job.state)) return 'This job has not ended yet.'
    if (job.testId && listed(job.testId)) return RETRY_OF_TEST
    const { settings } = job
    if (isWorkflowJob(settings)) {
      if (settings.recipeId !== WORKFLOW_RECIPE_ID || !settings.workflow || !deps.workflows) return WORKFLOW_LOST
      if (isRentalServerId(gpu)) return WORKFLOW_NOT_RENTED
    } else if (!planOf(settings)?.variant) return `Unknown recipe or variant: ${settings.recipeId} / ${settings.variantId}`
    try {
      checkInputs(settings) // for a workflow this also reads its snapshot
      return undefined
    } catch (e) {
      return errMsg(e)
    }
  }

  /** Why nothing can be queued for this card, or undefined. One that is only offline is waited for. */
  function cardProblem(gpu: string): string | undefined {
    if (gpu === 'both') return undefined
    if (isRentalServerId(gpu)) {
      const off = deps.rental ? deps.rental.unavailable(gpu) : { state: 'gone', reason: 'This rental is gone.' }
      return off && off.state !== 'wait' ? goneText(off.reason) : undefined
    }
    return deps.servers().some((h) => h.config.id === gpu) ? undefined : 'That card is switched off or not in the server list any more. Choose another one.'
  }

  /** An ended job leaves the list for its retry. A result of it that is still on a rental stays counted there, as in
   *  clearFinished: with nothing missing the rental may be destroyed, and the result with it. */
  function keepCounted(job: Job): void {
    const id = rentalIdOf(job)
    if (!missing.delete(job.id) || id === undefined) return
    const before = cleared.get(id) ?? { done: 0, missing: 0 }
    cleared.set(id, { done: before.done + 1, missing: before.missing + 1 })
  }

  /**
   * Failed and cancelled jobs are queued again: each new job takes the place of the old one in the list and in its batch,
   * with the same settings and seed. All are checked first, so one problem leaves everything as it was. The id is a new
   * one, because it names the files on the server. The stop of a cancelled prompt is kept apart from its job, and holds.
   */
  function retry(req: RetryRequest): { jobIds: string[] } {
    if (stopped) throw new Error('RulZ Render is closing.')
    const ids = [...new Set(req.jobIds)]
    if (ids.length === 0) throw new Error('No job to retry was given.')
    const card = cardProblem(req.gpu)
    if (card) throw new Error(card)
    const tests = new Map<string, boolean>()
    const listed = (testId: string): boolean => {
      if (!tests.has(testId)) tests.set(testId, deps.hasTest?.(testId) ?? true)
      return tests.get(testId) === true
    }
    const olds: Job[] = []
    for (const id of ids) {
      const job = find(id)
      const why = retryProblem(job, req.gpu, listed)
      if (why || !job) throw new Error(ids.length > 1 && job ? `Nothing was retried, because of number ${job.index + 1}: ${why}` : why)
      olds.push(job)
    }
    const t = now()
    const fresh = new Map<string, RetriedJob>()
    for (const old of olds) {
      fresh.set(old.id, {
        id: makeId(t, random, usedIds),
        batchId: old.batchId,
        index: old.index,
        settings: structuredClone(old.settings),
        sentPrompt: old.sentPrompt,
        state: 'waiting',
        pinnedServerId: req.gpu === 'both' ? undefined : req.gpu,
        createdAt: t,
        resultIds: [],
        ...(old.settings.workflow ? { pickId: pickIdOf(old) ?? old.id } : {}),
        // no testId: a test that is still listed was refused above
        ...(old.tags ? { tags: [...old.tags] } : {}),
        ...(old.sourceItemId ? { sourceItemId: old.sourceItemId } : {}),
        ...(old.promptPattern ? { promptPattern: structuredClone(old.promptPattern) } : {})
      })
    }
    for (const old of olds) {
      keepCounted(old)
      freeOffers.delete(old.id)
      for (const rt of rts.values()) rt.misses.delete(old.id)
    }
    jobs = jobs.map((j) => fresh.get(j.id) ?? j)
    // They are queued from here on, so nothing below may make the call fail (as in submitJobs).
    try {
      saveNow()
      syncServers()
    } catch (e) {
      console.warn(`RulZ Render: after a retry: ${errMsg(e)}`)
    }
    void dispatch().catch(() => undefined)
    return { jobIds: [...fresh.values()].map((j) => j.id) }
  }

  /** The variant's RAM figure (no file sizes are known yet at start). */
  function ramGiBOf(j: Job): number {
    return planOf(j.settings)?.variant?.ramGiB ?? 0
  }

  async function start(): Promise<void> {
    if (started) return
    let saved: Persisted
    try {
      saved = loadState(jobsFile)
    } catch (e) {
      loadFailed = true
      throw e
    }
    // Pictures written just before a crash may be missing from the index: let the library see them first. Only these jobs'
    // own files are looked at, and nothing is awaited: the window is open, and a job queued now would be lost.
    const filing = saved.jobs.filter((j) => j.state === 'collecting')
    if (filing.length > 0) {
      try {
        deps.library.indexFiled(filing)
      } catch (e) {
        console.warn(`RulZ Render: looking for pictures filed before the restart failed: ${errMsg(e)}`)
      }
    }
    jobs = saved.jobs
    speeds = saved.speeds
    for (const id of saved.rental?.missing ?? []) missing.add(id)
    for (const [id, c] of Object.entries(saved.rental?.cleared ?? {})) cleared.set(id, { ...c })
    for (const j of jobs) {
      usedIds.add(j.id)
      usedBatchIds.add(j.batchId)
      const b = saved.built[j.id]
      if (b) builts.set(j.id, b)
      if (!isTracked(j)) continue
      if (saved.unconfirmed?.includes(j.id)) unconfirmed.add(j.id)
      // some outputs were filed before the restart: collect the rest (the server says how many there are)
      if (deps.library.has(j.id)) j.state = 'collecting'
      // a load that may be in progress keeps its RAM set aside, as before the restart; the usual events release it
      // a workflow's load is never over before it ends
      const flow = isWorkflowJob(j.settings)
      if ((j.state === 'queued' || (j.state === 'running' && (!j.progress || flow))) && j.serverId) {
        cold.add(j.id)
        if (flow && (saved.exclusive === undefined || saved.exclusive.includes(j.id))) exclusive.add(j.id)
        const was = saved.reserve?.find((r) => r.jobId === j.id)
        setReserve(j.id, j.serverId, Math.max(was?.gib ?? 0, ramGiBOf(j)))
        const r = reserve.get(j.id) as Reservation
        if ((r.machine === ANY_MACHINE || r.machine === j.serverId) && was?.machine) r.machine = was.machine
      }
    }
    for (const st of saved.stops ?? []) {
      // stops from before machine keys were kept: look the server up, or count them everywhere
      stops.push(st.machine ? st : { ...st, ...serverInfo(st.serverId) })
    }
    for (const j of jobs) {
      if ((j.state === 'queued' || j.state === 'running' || j.state === 'collecting') && !j.promptId) {
        // never confirmed by a server: send it again
        j.state = 'waiting'
        j.serverId = undefined
      }
    }
    started = true
    localBusyAt = now()
    for (const rt of syncServers()) if (!rt.disconnect) connect(rt)
    touch()
    await poll()
    await dispatch()
    schedulePoll()
  }

  /** Flushes jobs.json once and then changes nothing; resolves when collects and polls in flight have settled, or
   *  after stopWaitMs, so the library can be closed after it. */
  function stop(): Promise<void> {
    stopping ??= stopNow()
    return stopping
  }

  async function stopNow(): Promise<void> {
    stopped = true
    for (const t of [pollTimer, requestTimer, emitTimer, saveTimer, progressTimer]) if (t) clearTimeout(t)
    for (const rt of rts.values()) rt.disconnect?.()
    writeNow()
    flushed = true
    const inFlight: Promise<unknown>[] = [...running, pollChain]
    if (dispatching) inFlight.push(dispatching)
    await Promise.race([Promise.allSettled(inFlight), sleep(stopWaitMs)])
    addsClosed = true // the caller closes the library next: a late collect must not file into it
    rts.clear()
  }

  return {
    start,
    stop,
    submit,
    submitJobs,
    submitWorkflow,
    retry,
    rentalJobs,
    list,
    others,
    status,
    refresh,
    async cancel(jobId) {
      const ids = new Set(typeof jobId === 'string' ? [jobId] : jobId)
      await cancelJobs(jobs.filter((x) => ids.has(x.id)))
    },
    async cancelBatch(batchId) {
      await cancelJobs(jobs.filter((x) => x.batchId === batchId))
    },
    async cancelAll() {
      await cancelJobs([...jobs])
    },
    freeMemory,
    holdLocal,
    releaseLocal,
    localIdleFor,
    localWaiting,
    freeLocal,
    clearFinished() {
      // a rental's finished jobs stay counted: its manager decides by them what may be thrown away
      for (const id of new Set(jobs.map(rentalIdOf))) {
        if (id === undefined) continue
        const { done, missing: lost } = rentalJobs(id)
        if (done > 0) cleared.set(id, { done, missing: lost })
      }
      jobs = jobs.filter((j) => !TERMINAL.has(j.state))
      missing.clear() // only ended jobs are in it, and those are counted in `cleared` now
      saveNow()
    }
  }
}
