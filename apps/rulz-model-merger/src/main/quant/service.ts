// Quantize: runs the bundled Model Quantization Optimizer (mqo) with the ComfyUI venv's Python.
//
// Quick quantize and mix builds run on Windows, on the CPU only, one run at a time, through the engine layer of
// winEngine.ts (engine/win/mqo_run.py in the process host, the engine's memory guard, Ctrl+C / job close / tree kill).
// A run builds in its own folder `<base folder>\quant\<jobId>\` and publishes the result into
// `<models>\diffusion_models\quantized\` with moveNoOverwrite (a free name, x-2..., the recipe file along; never
// overwrites). The service only ever deletes its own run's `<stem>.safetensors.partial`, built `<stem>.safetensors` and
// its `<stem>.safetensors.recipe.json`, and only once the engine's process tree has ended; it never touches the models folder except for the move. It never
// talks to a ComfyUI server.
//
// Measuring and verifying run through the same layer, on the CPU or on a chosen GPU (checked by name and UUID; never the
// card the ComfyUI server on port 8188 uses).
//
// Measuring on a rented vast.ai GPU: the engine (mqo run, target "vast") rents, runs, copies the results back and always
// destroys the machine. It runs as a rental process (win/processHost.ts), which this service can only ask to stop. Every
// started rental has a record in <userData>\quant\rentals (rentals.ts), written before the engine starts and open until
// vast.ai itself shows that the machine is gone; open records are checked after every rental run, at app start and when
// Windows wakes up, and shown on the page (rentals()).
import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { execFile } from 'node:child_process'
import { readFileSync, type Stats } from 'node:fs'
import { chmod, link, lstat, mkdir, mkdtemp, readdir, readFile, realpath, rename, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir, totalmem } from 'node:os'
import { dirname, join, resolve, win32 } from 'node:path'
import type { GridTemplateInfo } from '@shared/grid'
import type { LpipsInstallResult } from '@shared/scores'
import type { GpuInfo, OwnServerSettings } from '@shared/types'
import { QUANT_KEY_NAMES } from '@shared/quant'
import type {
  QuantFormat,
  QuantInspect,
  QuantJob,
  QuantKeyName,
  QuantKeySource,
  QuantKeysStatus,
  QuantOpenRental,
  QuantRentalCheck,
  QuantRentalDestroy,
  QuantRentals,
  QuantRentalStranger,
  QuantVastOffer,
  QuantLogEvent,
  QuantLpipsStatus,
  QuantVerifyCheck,
  QuantVerifyJob,
  QuantVerifyRequest,
  QuantVerifyResult,
  QuantMeasureCheck,
  QuantMeasureIssue,
  QuantMeasureJob,
  QuantMeasureRequest,
  QuantMix,
  QuantMixBuildRequest,
  QuantOptimizerSettings,
  QuantProbe,
  QuantRecord,
  QuantReport,
  QuantReportMeta,
  QuantSourceInfo,
  QuickQuantRecipe
} from '@shared/quant'
import type { MixAssignment, MixEstimate } from '@shared/quantOptimizer'
import * as realOptimizer from '@shared/quantOptimizer'
import { matchGpuIndexes, parseSystemStats } from '../comfy/parse'
import { minKnown } from '../extract/scripts'
import { buildMeasureWorkflow, inspectTemplate } from '../grid/template'
import {
  moveNoOverwrite as moveWin,
  resolveModelsDir as resolveModelsWin,
  sidecarKeptNote,
  sourcePath as sourcePathWin
} from '../merge/modelFiles'
import { stopChild, type ChildContext, type ChildState } from '../proc/childRun'
import { lpipsInstalledIn } from '../lpips/lpips'
import { BusyError } from '../queue/busy'
import { baseDirOf, comfyDirOf, pythonOf } from '../server/launch'
import { pythonEnv } from '../win/env'
import { startRentalProcess, type RentalProcess, type RentalSpec } from '../win/processHost'
import { Leftovers, withNote } from '../win/leftovers'
import { namePartProblem } from '../win/paths'
import { rmdirWithRetry, unlinkWithRetry, writeFileAtomic } from '../win/retry'
import { freeMemoryBytes, freeSpaceBytes } from '../win/system'
import { compareNames, walkFileNames, walkFiles, type WalkName } from '../win/walk'
import { ignoredFilePath, readMachines } from './ignoredMachines'
import {
  addSshKeyToVast,
  vastAccountId,
  vastHasSshKey,
  emptyRental,
  makeMasker,
  mapUploads,
  normalizeVastRequest,
  parseVastLine,
  parseVastOffer,
  parseVastTools,
  maskJsonText,
  UPLOAD_WARN_BYTES,
  VAST_TOOLS_PY,
  vastSourceName,
  type HttpFn
} from './vast'
import {
  keepAlive,
  newRentalLabel,
  parseDestroy,
  parseRentals,
  RENTAL_CHECK,
  RENTAL_NAMESPACE,
  RentalLedger,
  rentalText,
  rentalVerdict,
  VAST_CONSOLE,
  type RentalAnswer,
  type RentalEntry,
  type RentalVerdict
} from './rentals'
import { probeAnswerIsGood, probeKey } from './probeCache'
import { opensshDir, type AppSshKeys } from './sshKey'
import {
  baseName,
  CAPTURE_DIR,
  buildJobJson,
  deviceIssues,
  flattenLoaderNames,
  flattenInputNames,
  formatNodePacksConfirm,
  nodePacksConfirmCode,
  formatPackBytes,
  measureJobName,
  measureRuns,
  measureWarnings,
  measureWorkflowProblem,
  nameClashes,
  NODE_PACKS_MAX_BYTES,
  parseMeasureLine,
  parseNodePacks,
  parseSourceCheck,
  safeModelName,
  shadowedFiles,
  validateMeasureRequest,
  workflowFiles,
  workflowInputFiles,
  type CustomNodePackSpec,
  type NodePacksResult,
  type SourceCheckEntry,
  type WorkflowFile
} from './measure'
import {
  buildVerifyJobJson,
  mapVerifyJson,
  parseSidecar,
  parseUpToDate,
  parseVerifyLine,
  MISMATCH_MESSAGE,
  referenceFileName,
  REBUILT_MESSAGE,
  resultImages,
  safeLinkName,
  validateVerifyRequest,
  verifyImages,
  verifyJobName,
  type SidecarFacts
} from './verify'
import {
  analyzeSource,
  buildMqoRecipe,
  isQuickFormat,
  LineSplitter,
  outputStem,
  parseBuildSummary,
  parseInspect,
  parseProbe,
  parseProgressLine
} from './logic'
import {
  isWinRunDir,
  manifestDigest,
  parseManifest,
  WIN_PROBE_PY,
  WIN_QUANT_FOLDER,
  winRunDir,
  type EngineManifest
} from './scripts'
import {
  checkEngineHelpers,
  engineExitMessage,
  engineQuickFailure,
  engineSpec,
  fileIdentity,
  EXIT_ENGINE_CHANGED,
  gpuDevice,
  onlineSpec,
  parseGpuUuids,
  runEngine,
  sameIdentity,
  sha256File,
  SHA_CACHE_FILE,
  readShaCacheText,
  shaCacheText,
  verifyEngineFiles,
  VERIFY_REUSE,
  type EngineDevice,
  type EngineOutcome,
  type FileIdentity,
  type KeyValues
} from './winEngine'

export const LOG_MAX_LINES = 2000
const LOGS_KEPT = 20


/** The ignored and favorite vast.ai machine ids (one read); `error` is set when the list file could not be read. */
export interface MachineLists {
  ignored: number[]
  favorites: number[]
  error: string | null
}

/** What a short Python call (the probe) printed. `code` is null when it could not start or ran out of time. */
export interface PythonRunOptions {
  cwd?: string
  env: NodeJS.ProcessEnv
  timeoutMs: number
}

export interface PythonResult {
  code: number | null
  stdout: string
  stderr: string
  /** The process was stopped but may still be running: keep its files. */
  lost?: boolean
}

export interface QuantServiceDeps {
  settings: () => OwnServerSettings
  appVersion: string
  /** Windows folder that holds `mqo/` and `MQO_VERSION.json`. */
  engineDir: () => string
  /** engine/win: mqo_run.py, winhost.py and ctrlc.py (default `<engineDir>\win`). */
  helpersDir?: string
  /** The folder of the rental records (<userData>\quant\rentals); without it no rental can start. */
  rentalsDir?: string
  /** The app's SSH key for rented machines (<userData>\ssh). */
  sshKeys?: Pick<AppSshKeys, 'file' | 'status' | 'create' | 'problem'>
  /** Starts a rental run (default: startRentalProcess). There is no hook to end one by force, as there is no way to. */
  startRental?: (spec: RentalSpec) => RentalProcess
  /** Test hook: writes one rental record so that it is on the disk when this resolves (default: rentals.ts writeFlushed). */
  writeRental?: (path: string, text: string) => Promise<void>
  /** Keeps Windows from going to sleep by itself while a rental runs and is checked afterwards (powerSaveBlocker). */
  keepAwake?: (on: boolean) => void
  /** Where the short-lived request files of the rental check go (default: the temp folder of this PC). */
  tempDir?: string
  /** Folder with Windows' own ssh.exe and scp.exe (default: opensshDir()). */
  opensshDir?: string
  /** Checks that engine/win/rental_check.py is there before a rental starts (default: a stat). */
  hasRentalCheck?: (path: string) => Promise<boolean>
  /** Windows test hooks: starts an engine process (default: the process host), and the rest of the Windows layer. */
  start?: ChildContext['start']
  /** Checks the bundled engine files against the manifest (default verifyEngineFiles + checkEngineHelpers). */
  verifyEngine?: (engineDir: string, manifest: EngineManifest, helpersDir: string) => Promise<void>
  /** sha256 of a file (default: read in Node; stops when the signal fires). */
  hashFile?: (path: string, signal?: AbortSignal) => Promise<string>
  /**
   * Runs `python <args>` hidden and waits (the probe, the reuse check). Default: through the process host (a job object),
   * tracked so a cancel and dispose() stop it and dispose() waits for it.
   */
  runPython?: (python: string, args: string[], opts: { cwd?: string; env: NodeJS.ProcessEnv; timeoutMs: number }) => Promise<PythonResult>
  moveFile?: typeof moveWin
  /** Asks the app's own ComfyUI server to unload its models when nothing runs on it; true when it was asked. */
  freeOwnServer?: () => Promise<boolean>
  /** Free bytes of the drive holding a folder. */
  freeSpace?: (dir: string) => Promise<number | null>
  /** Memory free for new programs, in bytes. */
  freeMemory?: () => number | null
  /** This PC's physical memory in bytes (default: os.totalmem()); a memory cap never raises the guard's limit above 70 % of it. */
  totalMemory?: () => number | null
  /** Deletes one of a run's own files (default: unlink, retried while locked; a missing file counts as deleted). */
  unlinkFile?: (path: string) => Promise<void>
  /** Makes a hard link `newPath` to `existing` (default fs.link): a verification's view of the quantized file. */
  linkFile?: (existing: string, newPath: string) => Promise<void>
  /**
   * What the ComfyUI server on 127.0.0.1:8188 reports (GET /system_stats, short timeout): the indexes of the cards it
   * uses, matched by name. null only when nothing listens there (connection refused); throws when the server is there
   * but its card is unknown (timeout, a reply that is not OK or not ComfyUI's). Default: askComfyServerStats. A GPU run
   * on such a card, or while the card is unknown, is refused.
   */
  comfyServerStats?: (gpus: GpuInfo[]) => Promise<{ gpuIndexes: number[] } | null>
  /** The folder the app installs lpips into (lpipsDirOf(userData)); verifications put it at the end of PYTHONPATH. */
  lpipsDir?: string
  /** Installs lpips into lpipsDir (the app's LpipsService.install); never into ComfyUI's venv. */
  installLpips?: () => Promise<LpipsInstallResult>
  /**
   * True while the app's lpips installer works on lpipsDir for another page (LpipsService.status().busy): a verification,
   * which puts that folder on PYTHONPATH, does not start then.
   */
  lpipsBusy?: () => boolean
  /** Where notes about files a run could not remove go (default: the run's log). */
  log?: (text: string) => void
  /** The ignored and favorite vast.ai machine ids for job.json from ONE read (default: the shared list file). */
  machineLists?: () => MachineLists
  /** Test hooks. */
  readManifest?: (engineDir: string) => string
  newId?: () => string
  now?: () => number
  /**
   * How long each step of a stop waits before the next one: Ctrl+C, closing the job, ending the host (default 5000). Never
   * used for a rental.
   */
  killMs?: number
  /** Milliseconds between batched log events. Default 250. */
  logMs?: number
  /** Minimum milliseconds between progress events. Default 200. */
  progressMs?: number
  /** The report store (Q2/Q3); calls that need it fail with a plain message when it is missing. */
  reports?: QuantReportsApi
  /** The optimizer (defaults to src/shared/quantOptimizer). */
  optimizer?: QuantOptimizerApi
  /** NVIDIA cards (nvidia-smi on Windows); default listGpus. */
  listGpus?: () => Promise<GpuInfo[]>
  /** Compute capability per GPU index; missing = unknown. */
  computeCaps?: () => Promise<Record<number, number>>
  /**
   * The UUID of each NVIDIA card by index (`nvidia-smi --query-gpu=index,uuid`, read-only; default: that query, {} when
   * it fails). A GPU run passes the chosen card's UUID to the wrapper, which tells two cards of the same model apart.
   */
  gpuUuids?: () => Promise<Record<number, string>>
  /** Index of the GPU the app's own ComfyUI server is starting or running on, or null. */
  ownServerGpu?: () => number | null
  /** Index of the GPU held by the second server of a sweep on two cards (also while it starts or stops), or null. */
  secondServerGpu?: () => number | null
  /** Reads a Windows file as text; throws a plain Error when it is too large or unreadable. */
  readFileText?: (path: string, maxBytes: number) => Promise<string>
  /** Windows file dialogs (null = cancelled). */
  pickOpen?: (what: 'workflow' | 'report') => Promise<string | null>
  pickSave?: (defaultName: string) => Promise<string | null>
  /** Writes a Windows file (utf8). */
  writeLocal?: (path: string, text: string) => Promise<void>
  /** Windows folder of the stored verifications (<userData>/quant/verify); calls that need it fail when it is missing. */
  verifyDir?: string
  /** Reads a verification's image as bytes (default readFile). */
  readBinary?: (path: string) => Promise<Buffer>
  /** Q5: the encrypted key store (src/main/keys.ts). Values stay in the main process. */
  keys?: QuantKeysApi
  /** Q5: HTTPS for the vast.ai account calls (adding the app SSH key). Default: fetch. */
  http?: HttpFn
  /** Q5: milliseconds between spend updates of a rental. Default 5000. */
  spendMs?: number
  /** Q5: how long quitting waits for a vast run to stop and destroy its machine (never killed). Default 10 minutes. */
  disposeWaitMs?: number
  /** Q5: how long a cancel waits for mqo's create call to answer before it asks for the stop anyway. Default 120000. */
  createWaitMs?: number
  /** Q5: the growing pauses (ms) between looks at a rental that is not known to be gone yet. Default RENTAL_RETRY_MS. */
  rentalRetryMs?: number[]
  /** Q5: the pauses (ms) between the looks after a rental was dismissed. Default DISMISSED_RETRY_MS. */
  dismissedRetryMs?: number[]
  /** Q5: a measurement stored in history.json (for rentals of earlier sessions); null when not there. */
  historyJob?: (id: string) => Promise<QuantMeasureJob | null>
}

/** What the service needs from src/main/keys.ts. */
export interface QuantKeysApi {
  status(): QuantKeysStatus
  get(name: QuantKeyName): string | null
  /** The key in use and where it comes from, from one lookup (the value and its source cannot disagree). */
  read(name: QuantKeyName): { value: string | null; from: QuantKeySource | null; envVar: string | null }
}

const KEY_IN_REQUEST = 'A source contains one of your keys. Remove it from the path; the app uses the saved key itself.'

/** Every string in the request (names and values, nested), so a key typed anywhere in it is found. */
function requestHoldsKey(req: unknown, secrets: Array<string | null>): boolean {
  const list = secrets.filter((x): x is string => typeof x === 'string' && x.length >= 4)
  if (!list.length) return false
  const seen = new Set<unknown>()
  const walk = (v: unknown, depth: number): boolean => {
    if (typeof v === 'string') return list.some((k) => v.includes(k))
    if (!v || typeof v !== 'object' || depth > 8 || seen.has(v)) return false
    seen.add(v)
    return Object.entries(v as Record<string, unknown>).some(([name, x]) => walk(name, depth + 1) || walk(x, depth + 1))
  }
  return walk(req, 0)
}

const NO_KEY_OR_SSH = 'Set the vast.ai API key and make the app SSH key first (Settings, Cloud keys).'

/** Where each token that would go to a rented machine comes from (null = no such token). */
export type TokenSources = Record<'HF_TOKEN' | 'CIVITAI_TOKEN', { from: QuantKeySource; envVar: string | null } | null>

/**
 * The "tokens go to the rented machine" confirmation. Its code names the source of each token, so a token that is
 * cleared in the app (and replaced by the one saved on this PC) or that appears later needs a fresh confirm. A token
 * that is not the app's own is shared with other programs on this PC, and the text says so. Null when none would be sent.
 */
export function tokensSentConfirm(sources: TokenSources): { code: string; message: string } | null {
  if (!sources.HF_TOKEN && !sources.CIVITAI_TOKEN) return null
  const part = (s: TokenSources['HF_TOKEN']): string => (s ? (s.from === 'env' ? `env:${s.envVar ?? ''}` : s.from) : 'none')
  const shared = (
    [
      ['the Hugging Face token', sources.HF_TOKEN],
      ['the Civitai token', sources.CIVITAI_TOKEN]
    ] as const
  )
    .filter(([, s]) => s && s.from !== 'app')
    .map(([label, s]) =>
      s?.from === 'env'
        ? `${label} comes from the environment variable ${s.envVar ?? 'of this PC'} (set for every program on this PC)`
        : `${label} is the one saved on this PC (shared with the suite launcher and other RulZ apps)`
    )
  return {
    code: `vast-tokens-sent:hf=${part(sources.HF_TOKEN)},civitai=${part(sources.CIVITAI_TOKEN)}`,
    message:
      'HF_TOKEN and CIVITAI_TOKEN are given to the rented machine (mqo puts them in its environment). Use a Hugging Face token that can only write to the bucket.' +
      (shared.length ? ` Not stored in this app: ${shared.join('; ')}. It is sent to the rented machine all the same.` : '')
  }
}

const defaultHttp: HttpFn = async (method, url, headers, body) => {
  const r = await fetch(url, { method, headers, body, redirect: 'error', signal: AbortSignal.timeout(30000) })
  return { status: r.status, text: await r.text() }
}

/** Order of a rental's stages; a vast run only ever moves forward (mqo reprints old progress lines). */
const VAST_STAGES = ['install', 'rent', 'upload', 'prepare', 'calibrate', 'measure', 'build', 'fetch', 'destroy']
/** rental_check.py ends by itself within about two minutes; a destroy within about ten. */
const RENTAL_CHECK_MS = 4 * 60_000
const RENTAL_DESTROY_MS = 13 * 60_000
/** mqo_run.py's marks around the engine's one request that rents. Only on stderr: stdout carries text of the machine.
 *  A mark can follow a piece of a line that was not finished. */
const RENT_MARK = /^(.*?)RULZ_RENT_(ASKED|REFUSED|ID (\d{1,15}))\s*$/
/** Exit codes of the engine's command line and its launcher: the program ended by itself and all it printed was passed on. */
const OWN_EXITS: ReadonlySet<number | null> = new Set([0, 2, 130, EXIT_ENGINE_CHANGED])
/** Pauses between looks at an open rental after its run, at app start and after waking up: about eight minutes in all. */
const RENTAL_RETRY_MS = [15_000, 30_000, 60_000, 120_000, 240_000]
/** After "I checked the vast.ai console": one look at once, then after about 5 and 30 minutes. */
const DISMISSED_RETRY_MS = [5 * 60_000, 25 * 60_000]
/** Windows' exit code of a console program ended by Ctrl+C (0xC000013A, also signed): a stop in Python's first instants. */
const CTRL_C_EXITS: ReadonlySet<number> = new Set([3221225786, -1073741510])
/** winhost says that it had to leave a part of the output out: a line this service reads for may be missing. */
const OUTPUT_LEFT_OUT = /^\[winhost: \d+ bytes of output were left out here\]/
const NO_VAST_KEY = 'Set the vast.ai API key first.'
const NO_RECORDS = 'The records of rented machines are not available, so nothing can be rented.'

/** A running vast measurement: its keys (main process only), and what mqo's lines told so far. */
interface VastRun {
  keys: KeyValues
  /** The exact label of its machine, as the rental record has it. */
  label: string
  /** The engine's process; null before it started. */
  host: RentalProcess | null
  /** The request that rents is out or was made (the mark RULZ_RENT_ASKED). */
  asked: boolean
  /** The create call answered (created or unclear line) or the process ended: a stop can no longer orphan a rental. */
  createAnswered: boolean
  /** mqo printed "Vast instance ... created". What comes after it can hold text of the rented machine. */
  created: boolean
  /** The Ctrl+C was delivered (or is being delivered). */
  stopSent: boolean
  /** The rental record's changes, one after another. */
  saves: Promise<void>
  deferTimer: ReturnType<typeof setTimeout> | null
  deferExpired: boolean
  spendTimer: ReturnType<typeof setInterval> | null
  capped: boolean
  notRetrieved: boolean
  builds: Set<string>
}

/** What the service needs from src/main/quant/reports.ts. */
export interface QuantReportsApi {
  list(): Promise<QuantReportMeta[]>
  get(id: string): Promise<{ meta: QuantReportMeta; report: QuantReport; mixes: QuantMix[] }>
  add(text: string, opts: { origin: 'measured' | 'imported'; source: string | null; measureJobId: string | null }): Promise<QuantReportMeta>
  setSource(id: string, source: string | null): Promise<QuantReportMeta>
  saveMixes(id: string, mixes: QuantMix[]): Promise<QuantMix[]>
  remove(id: string): Promise<void>
}

export interface QuantOptimizerApi {
  computeAssignments(report: QuantReport, settings: QuantOptimizerSettings): MixAssignment
  computeEstimates(report: QuantReport, assignments: Record<string, QuantFormat>): MixEstimate
  makeRecipe(report: QuantReport, reportSha256: string, settings: QuantOptimizerSettings, assignment: MixAssignment, outputStem: string): Record<string, unknown>
}

const WORKFLOW_MAX_BYTES = 5 * 1024 * 1024
const REPORT_MAX_BYTES = 64 * 1024 * 1024
const SOURCE_OK_MS = 10 * 60000
const SOURCE_BAD_MS = 45000
/** Model files whose `mqo inspect` answer is kept. */
const INSPECTS_KEPT = 8
/** Source files whose checksum is kept. */
const HASHES_KEPT = 8
/** A file changed less than this ago gets no kept checksum: a coarse clock could give the next write the same time. */
const HASH_SETTLED_MS = 2000
/** How long a check of the form may use a node pack list again; a price check and a start always read the packs. */
const NODE_PACKS_MS = 60000
const NODE_PACKS_KEPT = 8

type AnyJob = QuantJob | QuantMeasureJob | QuantVerifyJob

const ID_RULE = /^[A-Za-z0-9-]{1,64}$/
const SIDECAR_MAX_BYTES = 16 * 1024 * 1024

/** Writes a Windows text file through a unique temp sibling and a rename, so the target is never left half written. */
async function writeTextAtomic(path: string, text: string): Promise<void> {
  const tmp = `${path}.${process.pid}.${Date.now().toString(36)}.tmp`
  try {
    await writeFile(tmp, text, 'utf8')
    await rename(tmp, path)
  } catch (e) {
    await rm(tmp, { force: true }).catch(() => undefined)
    throw e
  }
}
const LPIPS_JOB_ID = 'lpips-install'
/** The ComfyUI server a GPU run must not share a card with. */
const COMFY_SERVER_URL = 'http://127.0.0.1:8188'
const COMFY_SERVER_SAME_CARD = 'Your ComfyUI server on port 8188 uses this card. Choose another card or the CPU.'
const COMFY_SERVER_UNKNOWN =
  'Your ComfyUI server on port 8188 did not answer in time, so the card it uses is unknown. Try again, or choose another card or the CPU.'

/** True when a fetch failed because nothing listens on the port (ECONNREFUSED, also inside undici's cause or an AggregateError). */
function connectionRefused(e: unknown, depth = 0): boolean {
  if (!e || typeof e !== 'object' || depth > 4) return false
  const x = e as { code?: unknown; cause?: unknown; errors?: unknown }
  if (x.code === 'ECONNREFUSED') return true
  if (Array.isArray(x.errors) && x.errors.length > 0 && x.errors.every((y) => connectionRefused(y, depth + 1))) return true
  return connectionRefused(x.cause, depth + 1)
}

/**
 * What the ComfyUI server at `url` reports (GET /system_stats): the indexes of the cards it uses. null ONLY when nothing
 * listens on the port (the connection was refused). Throws for everything else that leaves the card unknown: a timeout,
 * a reply that is not OK, a reply that is not ComfyUI's system_stats, a device that is neither a CPU nor a listed card.
 */
export async function askComfyServerStats(
  url: string,
  gpus: GpuInfo[],
  opts: { fetch?: typeof fetch; timeoutMs?: number } = {}
): Promise<{ gpuIndexes: number[] } | null> {
  const f = opts.fetch ?? ((input: Parameters<typeof fetch>[0], init?: RequestInit) => fetch(input, init))
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), opts.timeoutMs ?? 1500)
  let raw: unknown
  try {
    let res: Response
    try {
      res = await f(`${url.replace(/\/+$/, '')}/system_stats`, { signal: ctrl.signal })
    } catch (e) {
      if (connectionRefused(e)) return null
      throw e
    }
    if (!res.ok) throw new Error(`system_stats answered HTTP ${res.status}`)
    raw = await res.json()
  } finally {
    clearTimeout(timer)
  }
  const r = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {}
  if (!r.system || typeof r.system !== 'object' || !Array.isArray(r.devices)) throw new Error('system_stats is not a ComfyUI reply')
  // Every device it reports must be known: a CPU, or a card of this PC's list. Anything else leaves its card unknown.
  const names = parseSystemStats(raw).devices
  const known = (d: string): boolean => /^\s*cpu\b/i.test(d) || matchGpuIndexes([d], gpus).length > 0
  if (names.length === 0 || names.length !== r.devices.length || !names.every(known)) throw new Error('system_stats names a device that is not in the list of cards')
  return { gpuIndexes: matchGpuIndexes(names, gpus) }
}
const LPIPS_BUSY = 'lpips is being installed. Wait for it to finish.'
/** fs.link errors that mean "no hard link here": another drive, or a drive without hard links (FAT, exFAT, some shares). */
const NO_HARD_LINK = new Set(['EXDEV', 'EPERM', 'ENOSYS', 'ENOTSUP', 'UNKNOWN', 'EINVAL', 'EISDIR'])

/** What a measurement needs after its start checks. */
interface MeasurePrep {
  /** The settings snapshot the checks ran with; the start uses the same one. */
  settings: OwnServerSettings
  modelsAbs: string
  modelPath: string
  modelNode: string
  workflow: Record<string, unknown>
  extraFiles: Array<{ comfy_folder: string; name: string; source: string }>
  inputFiles: Array<{ source: string; name: string }>
  /** target "vast" only: local custom node packs to upload and install on the rental. */
  customNodePacks?: CustomNodePackSpec[]
  /** target "vast": bytes of the local files mqo uploads. */
  uploadBytes?: number | null
}

/** What a verification needs after its start checks. */
interface VerifyPrep {
  /** The settings snapshot the checks ran with; the start uses the same one. */
  settings: OwnServerSettings
  modelsAbs: string
  /** Absolute path of the quantized file. */
  targetPath: string
  /** Absolute path of the original. */
  sourcePath: string
  facts: SidecarFacts
  modelNode: string
  workflow: Record<string, unknown>
  extraFiles: Array<{ comfy_folder: string; name: string; source: string }>
  inputFiles: Array<{ source: string; name: string }>
  lpips: boolean
}

interface Active {
  job: AnyJob
  s: OwnServerSettings
  modelsAbs: string
  stem: string
  /** null for a measurement. */
  insp: QuantInspect | null
  /** A saved mix: its mqo recipe and the checksum the source file must have. */
  mixPlan: { recipe: Record<string, unknown>; modelSha256: string } | null
  /** A measurement: its request, the device of a local run (Windows) and, for a rental, its state. */
  measure: { req: QuantMeasureRequest; vast: VastRun | null; device: EngineDevice | null } | null
  /** Hides every line that holds a key; applied to each output line before it is kept or logged. */
  mask: (text: string) => string
  /**
   * A verification: its request, the sidecar facts, its device and the hard link to the quantized file in the run
   * folder (with the file's identity, so only that very file's link is ever removed).
   */
  verify: { req: QuantVerifyRequest; prep: VerifyPrep; images: number; device: EngineDevice; link: VerifyLink | null } | null
  /** Every run but a rental: its engine process and the stop of its checksum. */
  win: WinRun | null
  cancelled: boolean
  /** Set once the move into the models folder has begun (a cancel then no longer applies). */
  moving: boolean
  logLines: string[]
  pending: string[]
  logTimer: ReturnType<typeof setTimeout> | null
  lastProgressAt: number
  finished: Promise<void>
}

/** Starts the note on a job's error that its rental's destroy is not confirmed; always the last part of the error, so a
 *  later confirmed check can take it away again. */
const NOT_DESTROYED = 'Rental not confirmed destroyed:'
/** Starts the note that takes its place when the owner closed the rental after looking at the vast.ai console. */
const OWNER_CHECKED = 'Rental closed by you:'
const withoutDestroyNote = (e: string | null): string | null => {
  if (!e) return e
  const at = [NOT_DESTROYED, OWNER_CHECKED].map((n) => e.indexOf(n)).filter((i) => i >= 0)
  return at.length ? e.slice(0, Math.min(...at)).trim() || null : e
}
const withDestroyNote = (e: string | null, note: string): string => {
  const base = withoutDestroyNote(e)
  return base ? `${base} ${note}` : note
}

/** A vast request with its remote sources in mqo's plain form (Civitai links -> civitai:<id>); others unchanged. */
const normalized = (req: QuantMeasureRequest): QuantMeasureRequest =>
  req && typeof req === 'object' && req.target === 'vast' ? normalizeVastRequest(req) : req

const measureOf = (a: Active): NonNullable<Active['measure']> => a.measure as NonNullable<Active['measure']>

class Cancelled extends Error {
  constructor() {
    super('The run was cancelled.')
  }
}

/** The hard link a verification made: its path and the identity (volume and file id) of the quantized file. */
interface VerifyLink {
  path: string
  dev: bigint
  ino: bigint
  /** The quantized file's own path (realpath: a symbolic link or junction to it resolved), another name of the same file. */
  target?: string
  /** The file was read-only when it was linked (the attribute is the file's, so all its names share it). */
  readOnly?: boolean
}

/** A file mqo left under the link's name in the run folder: not the quantized file (another file id). */
interface LinkLeftover {
  path: string
  bytes: number
  dev: bigint
  ino: bigint
}

const leftoverNote = (l: LinkLeftover): string =>
  `The engine left a new file under the link's name: ${l.path} (${l.bytes} bytes). It is not the quantized file; Delete files removes it.`

/** The same file (volume serial and file id from a bigint stat); never decided by name. */
async function sameFile(path: string, id: { dev: bigint; ino: bigint }): Promise<boolean> {
  const st = await lstat(path, { bigint: true }).catch(() => null)
  return !!st && st.isFile() && st.dev === id.dev && st.ino === id.ino && st.ino !== 0n
}

/** A Windows run's engine process (childRun's state, so stopChild can end it) and the stop of its checksum. */
interface WinRun extends ChildState {
  abort: AbortController
}

/** The engine did not answer the stop steps, so it is not known whether it ended: its files stay. */
class StopUnconfirmedError extends Error {
  constructor() {
    super('The run was stopped, but Windows did not confirm that the engine process ended. It may go on using the processor and memory for a while; nothing will be saved.')
  }
}

/** The ComfyUI folder that the probe checks ("comfy" inside it). */
async function isComfyFolder(dir: string): Promise<boolean> {
  return (await stat(win32.join(dir, 'comfy')).catch(() => null))?.isDirectory() ?? false
}

/** The UUID of each NVIDIA card by index, read with nvidia-smi (no work on the GPU); {} when it cannot be read. */
const defaultGpuUuids = (): Promise<Record<number, string>> =>
  new Promise((resolve) => {
    execFile('nvidia-smi.exe', ['--query-gpu=index,uuid', '--format=csv,noheader'], { windowsHide: true, timeout: 10000 }, (err, stdout) => {
      resolve(err ? {} : parseGpuUuids(String(stdout ?? '')))
    })
  })

/** A relative name below `dir` with "/" separators (as ComfyUI lists models), or null when `p` is not inside it. */
export function relName(dir: string, p: string): string | null {
  const rel = win32.relative(dir, p)
  // Only a ".." part leads out: "..x.safetensors" is a name inside the folder.
  const out = rel === '..' || rel.startsWith('..\\') || rel.startsWith('../')
  return rel && !out && !win32.isAbsolute(rel) ? rel.split('\\').join('/') : null
}

export class QuantService extends EventEmitter {
  private readonly jobs_: AnyJob[] = []
  private readonly logs = new Map<string, string[]>()
  private active: Active | null = null
  private busy = false
  /** Set by dispose(): a start whose checks are still running gives up instead of launching a build. */
  private disposed = false

  constructor(private readonly d: QuantServiceDeps) {
    super()
  }

  private installingLpips = false
  /** startVerify is between its checks and launch (the run is not `active` yet). */
  private verifyStarting = false

  /** A quantize, mix build, measurement, verification or lpips install is starting or running. The flag is cleared after the
   *  last job event, so an event is not proof that the service is free. */
  isBusy(): boolean {
    return this.busy
  }

  /** The GPU index a measurement or verification on this PC is using, or null (a sweep on two cards does not take it). */
  gpuInUse(): number | null {
    const device = this.active?.measure?.device ?? this.active?.verify?.device
    return device?.kind === 'gpu' ? device.index : null
  }

  /**
   * A verification is starting or running: it reads the app's lpips folder, so the app's lpips installer must not replace
   * that folder now (LpipsService's isBusy in index.ts). This service's own lpips install is not counted.
   */
  usesLpipsFolder(): boolean {
    return this.busy && !this.installingLpips && (this.verifyStarting || this.active?.job.kind === 'verify')
  }

  private busyText(): string {
    return this.installingLpips
      ? 'lpips is being installed. Wait for it to finish.'
      : 'A quantize, measuring or verifying run is already going. Wait for it or cancel it first.'
  }

  private now(): number {
    return (this.d.now ?? Date.now)()
  }

  jobs(): QuantJob[] {
    return this.jobs_
      .filter((j): j is QuantJob => j.kind === 'quick' || j.kind === 'mix')
      .map((j) => ({ ...j }))
      .sort((a, b) => b.createdAt - a.createdAt)
  }

  log(jobId: string): string {
    const lines = this.logs.get(jobId)
    if (!lines) throw new Error('That run is not known.')
    return lines.length ? `${lines.join('\n')}\n` : ''
  }

  // ---- engine ----

  private manifest(): EngineManifest {
    const dir = this.d.engineDir()
    let text: string
    try {
      text = (this.d.readManifest ?? ((e) => readFileSync(join(e, 'MQO_VERSION.json'), 'utf8')))(dir)
    } catch {
      throw new Error('The bundled engine is missing from this app (engine/MQO_VERSION.json).')
    }
    return parseManifest(text)
  }

  // ---- the engine on Windows ----

  private helpersDir(): string {
    return this.d.helpersDir ?? win32.join(this.d.engineDir(), 'win')
  }

  /** One in-flight check per engine folder and manifest; a check that passed is not repeated. */
  private engineChecks = new Map<string, Promise<{ dir: string; manifest: EngineManifest }>>()

  /**
   * The bundled engine, checked in place: every file of MQO_VERSION.json matches its hash and the Windows helpers
   * (mqo_run.py, winhost.py, ctrlc.py) are there. No copy is made: mqo_run.py imports the engine from the app's own
   * engine folder. Calls that overlap (the page probes and inspects at once) share one check; a failed check is tried
   * again next time.
   */
  private ensureEngine(): Promise<{ dir: string; manifest: EngineManifest }> {
    let manifest: EngineManifest
    try {
      manifest = this.manifest()
    } catch (e) {
      return Promise.reject(e)
    }
    const dir = this.d.engineDir()
    const helpers = this.helpersDir()
    const key = `${win32.resolve(dir).toLowerCase()}|${win32.resolve(helpers).toLowerCase()}|${manifestDigest(manifest)}`
    let p = this.engineChecks.get(key)
    if (!p) {
      const verify = this.d.verifyEngine ?? (async (d: string, m: EngineManifest, h: string) => {
        await verifyEngineFiles(d, m)
        await checkEngineHelpers(h)
      })
      const mine: Promise<{ dir: string; manifest: EngineManifest }> = verify(dir, manifest, helpers).then(
        () => ({ dir, manifest }),
        (e) => {
          if (this.engineChecks.get(key) === mine) this.engineChecks.delete(key)
          throw e
        }
      )
      p = mine
      this.engineChecks.set(key, p)
    }
    return p
  }

  /** Short Python children that are no job's process (the probe, `mqo inspect`, the reuse check), for dispose(). */
  private readonly side = new Set<{ state: ChildState; done: Promise<void>; finishFirst: boolean }>()

  /** Runs `work` (one process with `state`) tracked; after dispose() it starts nothing (the state is cancelled first). */
  private async tracked<T>(state: ChildState, work: () => Promise<T>, finishFirst = false): Promise<T> {
    if (this.disposed) state.cancelled = true
    const p = work()
    const entry = { state, done: p.then(() => undefined, () => undefined), finishFirst }
    this.side.add(entry)
    try {
      return await p
    } finally {
      this.side.delete(entry)
    }
  }

  /**
   * Runs `python <args>` through the process host (hidden, in a job object, so its whole tree ends with a stop), tracked
   * for dispose(); `state` lets a run's cancel stop it too. Never throws: a run that did not end or answer has code null.
   */
  private async hostedPython(python: string, args: string[], o: PythonRunOptions, state: ChildState = { proc: null, cancelled: false }): Promise<PythonResult> {
    return this.tracked(state, async () => {
      try {
        const r = await runEngine(state, this.winCtx(), { python, args, cwd: o.cwd, env: o.env }, { command: 'python', timeoutMs: o.timeoutMs })
        if (r.lost) return { code: null, stdout: r.stdout, stderr: 'The process did not end when it was stopped.', lost: true }
        if (r.timedOut) return { code: null, stdout: r.stdout, stderr: 'It did not answer in time.' }
        return { code: r.code, stdout: r.stdout, stderr: r.lines.join('\n') }
      } catch (e) {
        return { code: null, stdout: '', stderr: (e as Error).message }
      }
    })
  }

  private winCtx(): ChildContext {
    return { helpersDir: this.helpersDir(), killMs: this.d.killMs ?? 5000, start: this.d.start }
  }

  /** `<base folder>\quant`, where the run folders are. A base folder that is not set is refused (it would be the app's folder). */
  private quantRoot(s: OwnServerSettings): string {
    if (!s.baseDir?.trim()) throw new Error('The base folder is not set. Set it on the Server page first.')
    return win32.join(baseDirOf(s), WIN_QUANT_FOLDER)
  }

  /** Makes `<base folder>\quant\<id>` (it must not exist yet) and returns it. */
  private async makeRunDirWin(s: OwnServerSettings, id: string): Promise<string> {
    // A start that is still being checked when the app closes makes no files.
    if (this.disposed) throw new Error('The app is closing.')
    const root = this.quantRoot(s)
    const dir = winRunDir(root, id)
    try {
      await mkdir(root, { recursive: true })
      await mkdir(dir)
    } catch (e) {
      throw new Error(`The run folder ${dir} was not made: ${(e as Error).message}`)
    }
    return dir
  }

  /** The smaller free space of the models folder's drive and the run folders' drive (a build is staged, then moved). */
  private async diskFree(modelsAbs: string | null, s: OwnServerSettings): Promise<number | null> {
    const free = this.d.freeSpace ?? freeSpaceBytes
    let root: string | null = null
    try {
      root = this.quantRoot(s)
    } catch {
      root = null
    }
    return minKnown(await Promise.all([modelsAbs ? free(modelsAbs) : null, root ? free(root) : null]))
  }

  private totalMemory(): number | null {
    try {
      const n = (this.d.totalMemory ?? totalmem)()
      return typeof n === 'number' && Number.isFinite(n) && n > 0 ? n : null
    } catch {
      return null
    }
  }

  private memoryFree(): number | null {
    const n = (this.d.freeMemory ?? freeMemoryBytes)()
    return typeof n === 'number' && Number.isFinite(n) && n > 0 ? n : null
  }

  /** The last good answer of the probe's Python, and what it depends on. In memory only. */
  private probed: { key: string; out: string } | null = null
  private probeRuns = 0

  /** After a failed engine run: the next probe asks Python again (also when one is running now). */
  private forgetProbe(): void {
    this.probed = null
    this.probeRuns++
  }

  /** What WIN_PROBE_PY prints; the last good answer while nothing it depends on changed (see probeKey), unless `fresh`. */
  private async probePython(s: OwnServerSettings, comfyDir: string | null, fresh: boolean): Promise<string> {
    const python = pythonOf(s)
    const key = await probeKey(python, comfyDir)
    if (!fresh && key && this.probed?.key === key) return this.probed.out
    this.forgetProbe()
    const mine = this.probeRuns
    const run = this.d.runPython ?? ((py: string, args: string[], o: PythonRunOptions) => this.hostedPython(py, args, o))
    const r = await run(python, ['-c', WIN_PROBE_PY], {
      cwd: comfyDir ?? undefined,
      env: pythonEnv({ CUDA_VISIBLE_DEVICES: '-1' }),
      timeoutMs: 100000
    }).catch((e: unknown): PythonResult => ({ code: null, stdout: '', stderr: (e as Error).message }))
    const same = key !== null && probeAnswerIsGood(r) && (await probeKey(python, comfyDir)) === key
    if (same && mine === this.probeRuns) this.probed = { key, out: r.stdout }
    return r.stdout
  }

  /**
   * Checks the engine, ComfyUI's Python (no GPU), the ComfyUI folder, the GPUs, free disk and free memory. Read-only.
   * `fresh` (the Check button): ask Python now, never use its last answer.
   */
  async probe(fresh = false): Promise<QuantProbe> {
    const s = structuredClone(this.d.settings())
    let manifest: EngineManifest | null = null
    let installed = false
    let installError: string | null = null
    try {
      const r = await this.ensureEngine()
      manifest = r.manifest
      installed = true
    } catch (e) {
      installError = (e as Error).message
      try {
        manifest = this.manifest()
      } catch {
        manifest = null
      }
    }
    const comfy = comfyDirOf(s)
    const comfyDir = await isComfyFolder(comfy)
    const gpuNames = async (): Promise<string[] | null> => {
      try {
        return (await (this.d.listGpus ?? (async () => []))()).map((g) => g.name)
      } catch {
        return null
      }
    }
    const [out, gpus] = await Promise.all([this.probePython(s, comfyDir ? comfy : null, fresh), gpuNames()])
    let modelsAbs: string | null = null
    try {
      modelsAbs = await resolveModelsWin(s)
    } catch {
      modelsAbs = null
    }
    return parseProbe(out, {
      engineVersion: manifest?.version ?? null,
      engineCommit: manifest?.commit ?? null,
      installed,
      installError,
      comfyDir,
      gpus,
      freeDiskBytes: await this.diskFree(modelsAbs, s),
      freeRamBytes: this.memoryFree(),
      // Verify uses lpips from the app's own folder, not ComfyUI's Python.
      lpips: await this.lpipsVersion()
    })
  }

  // ---- files ----

  /**
   * Every `.safetensors` file below `<models>\diffusion_models` (junctions and links followed, loops skipped), relative
   * to that folder with "/" separators, sorted.
   */
  async list(): Promise<string[]> {
    const s = this.d.settings()
    const modelsAbs = await resolveModelsWin(s)
    const files = await walkFileNames(win32.join(modelsAbs, 'diffusion_models'), { include: (_rel, name) => /\.safetensors$/i.test(name) })
    const out = new Set<string>()
    for (const f of files) {
      // eslint-disable-next-line no-control-regex
      if (/[\x00-\x1f]/.test(f.rel)) continue
      out.add(f.rel.split('\\').join('/'))
    }
    return [...out].sort(compareNames)
  }

  async inspect(name: string): Promise<QuantSourceInfo> {
    return (await this.inspectWin(name, structuredClone(this.d.settings()))).info
  }

  /**
   * The source check on Windows: the file in `<models>\diffusion_models`, its size, the free disk, and `mqo inspect
   * --json` (no GPU, at most 3 minutes; the answer for an unchanged file is used again, see inspectFile). A name outside
   * the folder throws; a missing file or a failed inspect is a problem of the result.
   */
  private async inspectWin(name: string, s: OwnServerSettings): Promise<{ info: QuantSourceInfo; insp: QuantInspect | null; modelsAbs: string; file: string }> {
    const modelsAbs = await resolveModelsWin(s)
    const diffusion = win32.join(modelsAbs, 'diffusion_models')
    const file = sourcePathWin(modelsAbs, 'diffusion', name)
    const rel = relName(diffusion, file) ?? name
    const [st, freeBytes] = await Promise.all([stat(file).catch(() => null), this.diskFree(modelsAbs, s)])
    if (!st?.isFile()) {
      return { info: analyzeSource(rel, null, null, 'The file was not found in the diffusion models folder.', freeBytes), insp: null, modelsAbs, file }
    }
    let manifest: EngineManifest
    try {
      manifest = (await this.ensureEngine()).manifest
    } catch (e) {
      return { info: analyzeSource(rel, st.size, null, `The engine cannot be used: ${(e as Error).message}`, freeBytes), insp: null, modelsAbs, file }
    }
    // The check runs in the run folders' parent (it writes nothing there): it needs the base folder too.
    let root: string
    try {
      root = this.quantRoot(s)
      await mkdir(root, { recursive: true })
    } catch (e) {
      return { info: analyzeSource(rel, st.size, null, (e as Error).message, freeBytes), insp: null, modelsAbs, file }
    }
    const { insp, error } = await this.inspectFile(s, file, st, root, manifest)
    return { info: analyzeSource(rel, st.size, insp, error, freeBytes), insp, modelsAbs, file }
  }

  /** `mqo inspect` answers and runs still going, by file, size, times, Python, ComfyUI folder and engine; oldest first. */
  private readonly inspects = new Map<string, Promise<{ insp: QuantInspect | null; error: string | null }>>()

  /**
   * One `mqo inspect` per unchanged file: calls that overlap share the run, later ones its answer (treat it as read-only).
   * Only a good answer is kept, and only when the file did not change meanwhile. A build also needs the checksum of the
   * whole file, which is read once per unchanged file and session (see hashSource).
   */
  private async inspectFile(s: OwnServerSettings, file: string, st: Stats, root: string, manifest: EngineManifest): Promise<{ insp: QuantInspect | null; error: string | null }> {
    if (this.disposed) return { insp: null, error: 'The app is closing.' }
    const keyOf = (x: Stats): string =>
      JSON.stringify([win32.resolve(file), x.size, x.mtimeMs, x.ctimeMs, x.ino, pythonOf(s), comfyDirOf(s), manifestDigest(manifest)])
    const key = keyOf(st)
    let run = this.inspects.get(key)
    if (!run) {
      const mine = this.runInspect(s, file, root).then(async (r) => {
        const after = r.insp ? await stat(file).catch(() => null) : null
        if (this.inspects.get(key) === mine && (!after || keyOf(after) !== key)) this.inspects.delete(key)
        return r
      })
      run = mine
    }
    // Put (back) at the end, so the one that was not used for longest goes first.
    this.inspects.delete(key)
    this.inspects.set(key, run)
    for (const k of this.inspects.keys()) {
      if (this.inspects.size <= INSPECTS_KEPT) break
      this.inspects.delete(k)
    }
    return run
  }

  /** Runs `mqo inspect --json` once. Never throws. */
  private async runInspect(s: OwnServerSettings, file: string, root: string): Promise<{ insp: QuantInspect | null; error: string | null }> {
    let insp: QuantInspect | null = null
    let error: string | null = null
    try {
      const spec = engineSpec(s, { helpersDir: this.helpersDir(), cwd: root, args: ['inspect', file, '--json'], device: { kind: 'cpu' } })
      // Tracked: dispose() stops it and waits for it (it is no job's process).
      const state: ChildState = { proc: null, cancelled: false }
      const r = await this.tracked(state, () => runEngine(state, this.winCtx(), spec, { command: 'inspect', timeoutMs: 180000 }))
      if (state.cancelled && this.disposed) error = 'The app is closing.'
      else if (r.lost) error = 'The engine did not end after its check, so the file was not checked.'
      else if (r.guardFailure) error = r.guardFailure
      else if (r.timedOut) error = 'The engine did not answer within 3 minutes.'
      else if (r.code === 0) insp = parseInspect(r.stdout)
      else error = engineQuickFailure(r.code, r.lines)
    } catch (e) {
      error = (e as Error).message
    }
    if (error) this.forgetProbe()
    return { insp, error }
  }

  // ---- run ----

  /** Everything a quantize or mix build needs is checked before this: registers the run and starts it. */
  private launch(a: Active, exec: (a: Active) => Promise<void>): void {
    this.active = a
    this.jobs_.push(a.job)
    this.logs.set(a.job.id, a.logLines)
    while (this.logs.size > LOGS_KEPT) {
      const oldest = this.logs.keys().next().value
      if (oldest === undefined || oldest === a.job.id) break
      this.logs.delete(oldest)
    }
    this.emitJob(a)
    a.finished = exec(a).finally(() => {
      // Something is wrong with the engine, its Python or the model: look at them again instead of trusting what is kept.
      if (a.job.status === 'error') {
        this.forgetProbe()
        this.hashes.clear()
      }
      this.active = null
      this.busy = false
    })
  }

  private newActive(job: AnyJob, s: OwnServerSettings, modelsAbs: string, stem: string, insp: QuantInspect | null): Active {
    return {
      job,
      s,
      modelsAbs,
      stem,
      insp,
      mixPlan: null,
      measure: null,
      mask: (t) => t,
      verify: null,
      win: null,
      cancelled: false,
      moving: false,
      logLines: [],
      pending: [],
      logTimer: null,
      lastProgressAt: 0,
      finished: Promise.resolve()
    }
  }

  private newJobId(): string {
    return (this.d.newId ?? (() => `q-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`))()
  }

  /** A name such as "con" is a device on Windows, whatever comes after it: refused before anything starts. */
  private checkStemName(stem: string): void {
    const problem = namePartProblem(`${stem}.safetensors`)
    if (problem) throw new Error(`The name "${stem}" cannot be used as a file name on Windows: ${problem}.`)
  }

  /** A local start that failed after its run folder was made: removes the files it wrote there, then the empty folder. */
  private async dropRunDirWin(dir: string | null, names: string[]): Promise<void> {
    if (!dir) return
    for (const n of names) await unlinkWithRetry(win32.join(dir, n)).catch(() => undefined)
    await this.dropEmptyRunDir(dir)
  }

  /** A start that failed after its (still empty) run folder was made removes that folder again. */
  private async dropEmptyRunDir(dir: string | null): Promise<void> {
    if (dir) await rmdirWithRetry(dir).catch(() => undefined)
  }

  async start(recipe: QuickQuantRecipe): Promise<QuantJob> {
    if (this.busy) throw new BusyError(this.busyText())
    this.busy = true
    let a: Active
    let runDir: string | null = null
    try {
      if (!recipe || typeof recipe !== 'object') throw new Error('No recipe was given.')
      if (!isQuickFormat(recipe.format)) throw new Error('Choose int8_convrot, w6a8 or nvfp4.')
      const stem = outputStem(String(recipe.outputName ?? ''))
      this.checkStemName(stem)
      const s = structuredClone(this.d.settings())
      const checked = await this.inspectWin(String(recipe.source ?? ''), s)
      if (checked.info.problems.length || !checked.insp) throw new Error(checked.info.problems.join(' ') || 'The source file cannot be quantized.')
      const id = this.newJobId()
      if (this.disposed) throw new Error('The app is closing.')
      runDir = await this.makeRunDirWin(s, id)
      const job: QuantJob = {
        id,
        kind: 'quick',
        recipe: { source: checked.info.name, format: recipe.format, outputName: stem },
        status: 'running',
        stage: 'install',
        createdAt: this.now(),
        finishedAt: null,
        progress: null,
        error: null,
        output: null,
        runDir
      }
      a = this.newActive(job, s, checked.modelsAbs, stem, checked.insp)
      a.win = { proc: null, cancelled: false, abort: new AbortController() }
      // The app began to quit while the checks above ran: start nothing that would outlive it.
      if (this.disposed) throw new Error('The app is closing.')
    } catch (e) {
      await this.dropEmptyRunDir(runDir)
      this.busy = false
      throw e
    }
    this.launch(a, (x) => this.executeWin(x))
    return { ...(a.job as QuantJob) }
  }

  /** Builds a saved mix of a report into a model file. The recipe is made here from the saved mix, never taken from the page. */
  async buildMix(req: QuantMixBuildRequest): Promise<QuantJob> {
    if (this.busy) throw new BusyError(this.busyText())
    this.busy = true
    let a: Active
    let runDir: string | null = null
    try {
      if (!req || typeof req !== 'object') throw new Error('No mix was given.')
      const { meta, report, mixes } = await this.storedReport(String(req.reportId ?? ''))
      const mix = mixes.find((m) => m.id === req.mixId)
      if (!mix) throw new Error('That mix is not known.')
      if (!meta.source) throw new Error('Pick the model file this report was measured on first.')
      const stem = outputStem(String(req.outputName ?? ''))
      const opt = this.optimizer()
      const assignment = opt.computeAssignments(report, mix.settings)
      const estimate = opt.computeEstimates(report, assignment.assignments)
      const mqoRecipe = opt.makeRecipe(report, meta.reportSha256, mix.settings, assignment, stem)
      const layers = (mqoRecipe.layers ?? {}) as Record<string, string>
      if (Object.keys(layers).length === 0) throw new Error('This mix leaves every layer as stored, so there is nothing to build.')
      this.checkStemName(stem)
      const s = structuredClone(this.d.settings())
      const checked = await this.inspectWin(meta.source, s)
      if (checked.info.problems.length || !checked.insp) throw new Error(checked.info.problems.join(' ') || 'The source file cannot be quantized.')
      const id = this.newJobId()
      if (this.disposed) throw new Error('The app is closing.')
      runDir = await this.makeRunDirWin(s, id)
      const job: QuantJob = {
        id,
        kind: 'mix',
        mix: { reportId: meta.id, mixId: mix.id, mixName: mix.name, estimate: { bytes: estimate.bytes, stepMs: estimate.stepMs, sumRelMse: estimate.sumRelMse } },
        recipe: { source: checked.info.name, format: 'mix', outputName: stem },
        status: 'running',
        stage: 'install',
        createdAt: this.now(),
        finishedAt: null,
        progress: null,
        error: null,
        output: null,
        runDir
      }
      a = this.newActive(job, s, checked.modelsAbs, stem, checked.insp)
      a.mixPlan = { recipe: mqoRecipe, modelSha256: meta.modelSha256.toLowerCase() }
      a.win = { proc: null, cancelled: false, abort: new AbortController() }
      if (this.disposed) throw new Error('The app is closing.')
    } catch (e) {
      await this.dropEmptyRunDir(runDir)
      this.busy = false
      throw e
    }
    this.launch(a, (x) => this.executeWin(x))
    return { ...(a.job as QuantJob) }
  }

  // ---- measuring: workflow and check ----

  private reportStore(): QuantReportsApi {
    if (!this.d.reports) throw new Error('The report store is not available.')
    return this.d.reports
  }

  private optimizer(): QuantOptimizerApi {
    return this.d.optimizer ?? realOptimizer
  }

  private async readLocal(path: string, maxBytes: number): Promise<string> {
    if (this.d.readFileText) return this.d.readFileText(path, maxBytes)
    const st = await stat(path)
    if (!st.isFile()) throw new Error('That is not a file.')
    if (st.size > maxBytes) throw new Error(`The file is larger than ${Math.round(maxBytes / 1024 / 1024)} MB.`)
    const text = await readFile(path, 'utf8')
    return text.charCodeAt(0) === 0xfeff ? text.slice(1) : text
  }

  /** Reads a calibration workflow like the Sweep page reads a template. */
  async loadWorkflow(path?: string): Promise<GridTemplateInfo | null> {
    const p = path ?? (this.d.pickOpen ? await this.d.pickOpen('workflow') : null)
    if (!p) return null
    const failed = (error: string): GridTemplateInfo => ({
      path: p,
      name: baseName(p),
      error,
      warnings: [],
      modelLoader: null,
      promptInput: null,
      seedInputs: [],
      imageOutputs: [],
      defaultPrompt: null
    })
    let json: unknown
    try {
      const text = await this.readLocal(p, WORKFLOW_MAX_BYTES)
      try {
        json = JSON.parse(text)
      } catch {
        return failed('The file is not valid JSON.')
      }
    } catch (e) {
      return failed((e as Error).message)
    }
    const info = inspectTemplate(json, p)
    if (!info.error) {
      const problem = measureWorkflowProblem(info)
      if (problem) info.error = problem
    }
    info.warnings = measureWarnings(info.warnings)
    return info
  }

  /**
   * The lpips package in the app's own folder (lpipsDir, where the Engine card and the Sweep page install it): its
   * version from the dist-info folder pip leaves, "installed" when only the package is there, null when it is not.
   * Read each time (a folder listing): an install from the Sweep page is seen at once. ComfyUI's venv is never looked at.
   */
  private async lpipsVersion(): Promise<string | null> {
    const dir = this.d.lpipsDir
    if (!dir || !lpipsInstalledIn(dir)) return null
    try {
      for (const name of await readdir(dir)) {
        const m = /^lpips-([0-9][A-Za-z0-9.+_-]*)\.dist-info$/i.exec(name)
        if (m) return m[1]
      }
    } catch {
      // The package is there; its version is only informational.
    }
    return 'installed'
  }

  /**
   * A GPU run must not share its card with the ComfyUI server on port 8188 (GET /system_stats, short timeout): a block
   * when that server reports the chosen card, and a block when it is there but did not tell which card it uses (a
   * timeout, a reply that is not OK or not ComfyUI's). Only a refused connection (nothing listening) means no server.
   * A CPU run never asks.
   */
  private async comfyServerIssue(device: { kind?: string; index?: number } | null | undefined, gpus: GpuInfo[]): Promise<QuantMeasureIssue | null> {
    if (device?.kind !== 'gpu' || typeof device.index !== 'number') return null
    const ask = this.d.comfyServerStats ?? ((g: GpuInfo[]) => askComfyServerStats(COMFY_SERVER_URL, g, { timeoutMs: 1500 }))
    let stats: { gpuIndexes: number[] } | null = null
    try {
      stats = await ask(gpus)
    } catch {
      return { level: 'block', code: 'gpu-comfy-server', message: COMFY_SERVER_UNKNOWN }
    }
    return stats?.gpuIndexes.includes(device.index) ? { level: 'block', code: 'gpu-comfy-server', message: COMFY_SERVER_SAME_CARD } : null
  }

  /** The NVIDIA cards; [] when they cannot be read. Its callers ask nvidia-smi their second question at the same time. */
  private async gpusOrNone(): Promise<GpuInfo[]> {
    try {
      return await (this.d.listGpus ?? (async () => []))()
    } catch {
      return []
    }
  }

  /** The device a local run uses: the CPU, or the chosen card with the exact name the engine must report (fails closed). */
  private async runDevice(device: { kind?: string; index?: number } | null | undefined): Promise<EngineDevice> {
    if (device?.kind !== 'gpu') return { kind: 'cpu' }
    const uuidsOrNone = async (): Promise<Record<number, string>> => {
      try {
        return await (this.d.gpuUuids ?? defaultGpuUuids)()
      } catch {
        return {}
      }
    }
    const [gpus, uuids] = await Promise.all([this.gpusOrNone(), uuidsOrNone()])
    return gpuDevice(device.index as number, gpus, uuids)
  }

  /** A text file of a local run or the models folder, at most `maxBytes` (looked at before it is read). */
  private async readLocalText(path: string, maxBytes: number): Promise<string> {
    const st = await stat(path)
    if (!st.isFile()) throw new Error(`${path} is not a file.`)
    if (st.size > maxBytes) throw new Error(`${path} is too large.`)
    const text = await readFile(path, 'utf8')
    return text.charCodeAt(0) === 0xfeff ? text.slice(1) : text
  }

  /** Model files a workflow loads, found below the models folder (Windows): candidate index -> absolute path. */
  private async findModelFilesWin(modelsAbs: string, wanted: string[][]): Promise<Map<number, string>> {
    const out = new Map<number, string>()
    for (let i = 0; i < wanted.length; i++) {
      for (const c of wanted[i]) {
        const p = win32.join(modelsAbs, ...c.split(/[\\/]+/))
        if (relName(modelsAbs, p) === null) continue
        if ((await stat(p).catch(() => null))?.isFile()) {
          out.set(i, p)
          break
        }
      }
    }
    return out
  }

  /**
   * Input files a workflow reads from ComfyUI's folders (Windows). A file counts only when its real path (links and
   * junctions followed) stays inside its real ComfyUI folder, so a link in ComfyUI\input never sends a file from elsewhere.
   * The real path is reported.
   */
  private async findInputFilesWin(files: Array<{ path: string; base: string }>): Promise<Map<number, string>> {
    const out = new Map<number, string>()
    for (let i = 0; i < files.length; i++) {
      const f = files[i]
      try {
        if (!(await stat(f.path)).isFile()) continue
        const [real, realBase] = await Promise.all([realpath(f.path), realpath(f.base)])
        if (relName(realBase, real) !== null) out.set(i, real)
      } catch {
        // Not there or not readable: not found.
      }
    }
    return out
  }

  /** The workflow of a measurement or verification: read, pruned, and the model files it loads looked up in the models folder. */
  private async checkWorkflow(
    s: OwnServerSettings,
    workflowPath: unknown,
    prompts: unknown,
    modelsAbs: string | null,
    add: (level: QuantMeasureIssue['level'], code: string, message: string) => void,
    /** A rental: "<comfyFolder>/<name as the workflow has it>" -> a remote source; such files need not be on this PC. */
    remoteSources: Record<string, string> | null = null
  ): Promise<{
    workflow: Record<string, unknown> | null
    modelNode: string | null
    resolved: Array<{ comfy_folder: string; name: string; source: string }>
    inputFiles: Array<{ source: string; name: string }>
    extraFiles: QuantMeasureCheck['extraFiles']
    workflowWarnings: string[]
  }> {
    let workflow: Record<string, unknown> | null = null
    let modelNode: string | null = null
    let workflowWarnings: string[] = []
    const extraFiles: QuantMeasureCheck['extraFiles'] = []
    const resolved: Array<{ comfy_folder: string; name: string; source: string }> = []
    const inputFiles: Array<{ source: string; name: string }> = []
    if (typeof workflowPath === 'string' && workflowPath.trim() !== '') {
      try {
        const text = await this.readLocal(workflowPath, WORKFLOW_MAX_BYTES)
        let json: unknown
        try {
          json = JSON.parse(text)
        } catch {
          throw new Error('The workflow file is not valid JSON.')
        }
        const info = inspectTemplate(json, workflowPath)
        const problem = measureWorkflowProblem(info)
        if (problem) throw new Error(problem)
        workflowWarnings = measureWarnings(info.warnings)
        const loaderId = (info.modelLoader as { id: string }).id
        const firstPrompt = Array.isArray(prompts) && typeof prompts[0] === 'string' && prompts[0].trim() ? prompts[0].trim() : info.defaultPrompt || 'a photo'
        const pruned = buildMeasureWorkflow(json as Record<string, unknown>, info, firstPrompt)
        const found = workflowFiles(pruned as never, loaderId)
        for (const name of found.unknown) {
          add('info', 'unknown-loader', `The workflow uses ${name}, which this app does not know. The model files it loads are not checked or copied.`)
        }
        for (const name of found.pairedVaes) {
          // Made from files whose names this app cannot know, so they cannot be sent to a rental: it would fail there after it was paid for.
          if (remoteSources) add('block', 'vae-approx', `The workflow's VAE ${name} is made from two files in models\\vae_approx, which are not copied to a rented machine. Choose a VAE file instead.`)
          else add('info', 'vae-approx', `The workflow's VAE ${name} is made from two files in models\\vae_approx. This app does not check that they are there.`)
        }
        const badName = found.files.find((f) => !safeModelName(f.name))
        const clashes = nameClashes(found.files)
        if (badName) add('block', 'file-name', `The workflow names a model file ("${badName.name}") that is not inside the models folder.`)
        else if (clashes.length) add('block', 'name-clash', `The workflow loads two different files named ${clashes.join(', ')}. Give them different names.`)
        else {
          const wanted = found.files.map((f) => f.candidates)
          const locations = !found.files.length || !modelsAbs ? new Map<number, string>() : await this.findModelFilesWin(modelsAbs, wanted)
          found.files.forEach((f: WorkflowFile, i) => {
            const at = locations.get(i)
            const remote = remoteSources?.[`${f.comfyFolder}/${f.name}`]
            extraFiles.push({ comfyFolder: f.comfyFolder, name: f.name, found: !!at })
            if (remote && remote !== 'local') resolved.push({ comfy_folder: f.comfyFolder, name: baseName(f.name), source: remote })
            else if (at) resolved.push({ comfy_folder: f.comfyFolder, name: baseName(f.name), source: at })
            else add('block', 'file-missing', `The workflow loads ${f.name} (${f.comfyFolder}), which was not found in the models folder.`)
          })
          // A rental gets its files in one folder per kind, so only this PC's folders can hide a chosen file.
          if (!remoteSources) {
            for (const h of await shadowedFiles(resolved, async (p) => !!(await stat(p).catch(() => null))?.isFile())) {
              add('block', 'file-shadowed', `The workflow loads ${h.name}, but ComfyUI would take another file with that name (${h.other}), because the workflow also uses a file from that folder. Rename one of the two.`)
            }
          }
          workflow = flattenLoaderNames(pruned, found.files)
          const inputs = workflowInputFiles(pruned as never)
          const badInput = inputs.find((f) => !safeModelName(f.relativePath) || /[\x00-\x1f]/.test(f.relativePath))
          if (badInput) add('block', 'input-name', `The workflow names an input file ("${badInput.relativePath}") that is not inside a ComfyUI folder.`)
          else if (inputs.length) {
            const root = comfyDirOf(s)
            if (!(await isComfyFolder(root))) throw new Error(`The ComfyUI folder was not found at ${root}. Set it on the Server page.`)
            const paths = inputs.map((f) => {
              const base = win32.join(root, f.folder)
              return { base, path: win32.join(base, ...f.relativePath.split(/[\\/]+/)) }
            })
            const locations = await this.findInputFilesWin(paths)
            inputs.forEach((f, i) => {
              const source = locations.get(i)
              if (source) inputFiles.push({ source, name: f.name })
              else add('block', 'input-missing', `The workflow reads ${f.relativePath} from ComfyUI's ${f.folder} folder, which was not found.`)
            })
            workflow = flattenInputNames(workflow, inputs)
          }
          modelNode = loaderId
        }
      } catch (e) {
        add('block', 'workflow', (e as Error).message)
      }
    }
    return { workflow, modelNode, resolved, inputFiles, extraFiles, workflowWarnings }
  }

  /** The NVIDIA cards and their compute capabilities when a GPU is chosen. */
  private async deviceFacts(device: { kind?: string } | null | undefined): Promise<{ gpus: GpuInfo[]; caps: Record<number, number> }> {
    if (device?.kind !== 'gpu') return { gpus: [], caps: {} }
    const capsOrNone = async (): Promise<Record<number, number>> => {
      try {
        return (await this.d.computeCaps?.()) ?? {}
      } catch {
        return {}
      }
    }
    const [gpus, caps] = await Promise.all([this.gpusOrNone(), capsOrNone()])
    return { gpus, caps }
  }

  /**
   * The checks of quant:checkMeasure; `prep` is set when nothing blocks. `fresh`: read the custom node packs now (a price
   * check and a start), never from an earlier check.
   */
  private async checkInternal(req: QuantMeasureRequest, ignoreBusy: boolean, fresh: boolean): Promise<{ check: QuantMeasureCheck; prep: MeasurePrep | null }> {
    const issues: QuantMeasureIssue[] = []
    const add = (level: QuantMeasureIssue['level'], code: string, message: string): void => {
      issues.push({ level, code, message })
    }
    const problems = validateMeasureRequest(req)
    for (const m of problems) add('block', 'invalid-request', m)
    const valid = req && typeof req === 'object'
    const runs = valid && Array.isArray(req.prompts) && Array.isArray(req.seeds) ? measureRuns(req) : 0
    const extraFiles: QuantMeasureCheck['extraFiles'] = []
    let workflowWarnings: string[] = []
    if (!ignoreBusy && this.busy) add('block', 'busy', this.busyText())
    if (!valid) return { check: { issues, extraFiles, workflowWarnings, runs }, prep: null }
    if (req.target === 'vast') {
      return this.checkVast(req, issues, add, runs, problems.length > 0, fresh)
    }

    const s = structuredClone(this.d.settings())
    // source
    let modelsAbs: string | null = null
    let modelPath: string | null = null
    if (typeof req.source === 'string' && req.source.trim() !== '') {
      try {
        const checked = await this.inspectWin(req.source, s)
        modelsAbs = checked.modelsAbs
        modelPath = checked.file
        for (const m of checked.info.problems) add('block', 'source', m)
        for (const m of checked.info.warnings) add('info', 'source-warning', m)
      } catch (e) {
        add('block', 'source', (e as Error).message)
      }
    }
    if (!modelsAbs) {
      try {
        modelsAbs = await resolveModelsWin(s)
      } catch {
        modelsAbs = null
      }
    }

    // workflow and the files it loads
    const wf = await this.checkWorkflow(s, req.workflowPath, req.prompts, modelsAbs, add)
    workflowWarnings = wf.workflowWarnings
    extraFiles.push(...wf.extraFiles)
    const { workflow, modelNode, resolved } = wf

    // device, memory, tools
    const { gpus, caps } = await this.deviceFacts(req.device)
    const lpips = await this.lpipsVersion()
    for (const i of deviceIssues(req, { gpus, computeCaps: caps, ownServerGpu: this.d.ownServerGpu?.() ?? null, secondServerGpu: this.d.secondServerGpu?.() ?? null, lpips })) {
      issues.push(i)
    }
    const server = await this.comfyServerIssue(req.device, gpus)
    if (server) issues.push(server)

    const blocked = issues.some((i) => i.level === 'block')
    const prep: MeasurePrep | null =
      blocked || !modelsAbs || !modelPath || !workflow || !modelNode
        ? null
        : { settings: s, modelsAbs, modelPath, modelNode, workflow, extraFiles: resolved, inputFiles: wf.inputFiles }
    return { check: { issues, extraFiles, workflowWarnings, runs }, prep }
  }

  async checkMeasure(req: QuantMeasureRequest, fresh = false): Promise<QuantMeasureCheck> {
    return (await this.checkInternal(normalized(req), false, fresh)).check
  }

  // ---- vast.ai (Q5) ----
  //
  // Issue codes of a vast check (quant:checkMeasure with target "vast"):
  //   block  invalid-request, busy, machine-list-unreadable (the shared list of ignored machines),
  //          model-source-missing (neither remoteSource nor local source given), source, workflow,
  //          file-name, name-clash, file-missing (as for a local run; extra files with a remote source are not looked
  //          for), keys-unreadable (the key store cannot be read),
  //          vast-key-missing, ssh-key-missing (the app SSH key is not made), ssh-missing (Windows' own ssh or scp is
  //          missing), key-in-source (a key typed into a source or name), python-tools (ComfyUI's Python did not answer),
  //          python-requests (requests missing in the ComfyUI venv), hf-hub-missing
  //          (huggingface_hub missing while a bucket is used), hf-token-missing (builds upload with it), node-missing
  //          (workflow uses a node not installed locally), pack-problem (a node pack cannot be sent), packs-too-large
  //          (node packs exceed 800 MB), node-packs-failed (custom node pack check failed),
  //          source-not-found (an hf: or civitai: source does not exist), source-denied (it exists but cannot be
  //          downloaded), source-invalid (mqo cannot read the source text)
  //   confirm  vast-tokens-sent:hf=<source>,civitai=<source> (HF_TOKEN / CIVITAI_TOKEN go to the rented machine; the code names where each comes from), node-packs (custom node packs that
  //          will be uploaded and installed on the rental)
  //   info   source-unchecked (a source could not be looked up now; mqo checks it again before renting), upload-large (over 2 GiB of local files to upload; traffic is billed apart from the cap),
  //          hf-hub-old (no bucket support on this PC: mqo skips its bucket check before renting), hf-token-unset, civitai-token-unset

  private keysApi(): QuantKeysApi {
    if (!this.d.keys) throw new Error('The key store is not available.')
    return this.d.keys
  }

  /** Masker for any currently stored cloud keys (used when showing the engine's output or errors). */
  private storedKeysMasker(): (text: string) => string {
    return makeMasker(this.readSecrets())
  }

  /** Every key in use, each looked up in its own try: one key that cannot be read never hides the others from the masker. */
  private readSecrets(): Array<string | null> {
    const k = this.d.keys
    if (!k) return []
    return QUANT_KEY_NAMES.map((name) => {
      try {
        return k.get(name)
      } catch {
        return null
      }
    })
  }

  /** The three keys for a rental (VAST_API_KEY required). Main process only; never stored in a job. */
  private rentalKeys(): Record<QuantKeyName, string | null> {
    return this.rentalRead().keys
  }

  /** The same, with where each token comes from, all from one read per key (so the source matches the value sent). */
  private rentalRead(): { keys: Record<QuantKeyName, string | null>; tokens: TokenSources } {
    const k = this.keysApi()
    const r = { VAST_API_KEY: k.read('VAST_API_KEY'), HF_TOKEN: k.read('HF_TOKEN'), CIVITAI_TOKEN: k.read('CIVITAI_TOKEN') }
    const keys = { VAST_API_KEY: r.VAST_API_KEY.value, HF_TOKEN: r.HF_TOKEN.value, CIVITAI_TOKEN: r.CIVITAI_TOKEN.value }
    if (!keys.VAST_API_KEY) throw new Error(NO_VAST_KEY)
    const source = (x: (typeof r)['HF_TOKEN']): TokenSources['HF_TOKEN'] => (x.value && x.from ? { from: x.from, envVar: x.envVar } : null)
    return { keys, tokens: { HF_TOKEN: source(r.HF_TOKEN), CIVITAI_TOKEN: source(r.CIVITAI_TOKEN) } }
  }

  /** Lookups of hf:/civitai: sources: "<source>\n<tokens>" -> answer. ok/skipped stay 10 minutes, the rest 45 seconds. */
  private sourceCache = new Map<string, { at: number; entry: SourceCheckEntry }>()
  private sourceInflight = new Map<string, Promise<SourceCheckEntry[]>>()

  private sourceFresh(key: string): SourceCheckEntry | null {
    const hit = this.sourceCache.get(key)
    if (!hit) return null
    const ttl = hit.entry.status === 'ok' || hit.entry.status === 'skipped' ? SOURCE_OK_MS : SOURCE_BAD_MS
    if (this.now() - hit.at >= ttl) {
      this.sourceCache.delete(key)
      return null
    }
    return hit.entry
  }

  /**
   * A short engine call that goes online (source and node-pack check, price check, rental check): through the ordinary
   * process host, tracked for dispose(). It rents nothing, so unlike a rental it is ended when it takes too long.
   */
  private async online(
    s: OwnServerSettings,
    o: { command: string; args: string[]; cwd: string; keys: KeyValues; timeoutMs: number; script?: string; whileClosing?: boolean; finishFirst?: boolean }
  ): Promise<EngineOutcome> {
    const state: ChildState = { proc: null, cancelled: false }
    const spec = onlineSpec(s, { helpersDir: this.helpersDir(), engineDir: o.script ? this.d.engineDir() : undefined, cwd: o.cwd, args: o.args, script: o.script, keys: o.keys })
    // rental_check.py's answer is one JSON line that is only parsed, never kept or logged: hiding the whole line because
    // some label in it holds a key would lose the answer. Its text fields are masked where they are used.
    const mask = o.script === RENTAL_CHECK ? undefined : makeMasker([...Object.values(o.keys), ...this.readSecrets()])
    const run = (): Promise<EngineOutcome> => runEngine(state, this.winCtx(), spec, { command: o.command, timeoutMs: o.timeoutMs, mask })
    // The check after a rental also runs while the app closes: dispose() waits for that run as a whole. A destroy on the
    // user's click is let finish first (bounded).
    return o.whileClosing ? run() : this.tracked(state, run, !!o.finishFirst)
  }

  /** `<base folder>\quant`, made when it is missing: the working folder of the short checks. */
  private async quantRootMade(s: OwnServerSettings): Promise<string> {
    const root = this.quantRoot(s)
    await mkdir(root, { recursive: true })
    return root
  }

  /** Removes a folder a check made for itself (`<base>\quant\<id>`), with what ComfyUI put into it. */
  private async dropOwnFolder(s: OwnServerSettings, dir: string | null): Promise<void> {
    if (!dir || !isWinRunDir(dir, this.quantRoot(s))) return
    // rm does not follow links or junctions inside the folder.
    await rm(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }).catch(() => undefined)
  }

  /**
   * Looks the sources up with `mqo check-sources` (anonymous unless `tokens`; then HF_TOKEN / CIVITAI_TOKEN go in the
   * environment only). Throws with an exit code only (no output) when the engine cannot answer.
   */
  private async lookUpSources(s: OwnServerSettings, sources: string[], tokens: boolean): Promise<{ found: Map<string, SourceCheckEntry>; mask: (text: string) => string }> {
    const found = new Map<string, SourceCheckEntry>()
    const todo: string[] = []
    // The token values this lookup will use, read once: they are part of the cache keys, so a changed or removed key
    // never reuses an answer made with the old one. Only a short digest is kept, and it is never shown.
    let hf: string | null = null
    let civitai: string | null = null
    if (tokens) {
      // Each token in its own try, and only one the masker can really hide is used: a token that cannot be read or hidden
      // from the output makes that lookup anonymous for it, never an authenticated one.
      const usable = (name: QuantKeyName): string | null => {
        try {
          const value = this.keysApi().get(name)
          if (!value) return null
          const sample = `x ${value} y`
          return makeMasker([value])(sample) === sample ? null : value
        } catch {
          return null
        }
      }
      hf = usable('HF_TOKEN')
      civitai = usable('CIVITAI_TOKEN')
    }
    // The masker of what this lookup is given: built from these very values, not from a second read of the keys.
    const mask = makeMasker([hf, civitai])
    const who = tokens ? createHash('sha256').update(hf ?? '').update('\0').update(civitai ?? '').digest('hex').slice(0, 16) : 'anon'
    for (const src of new Set(sources)) {
      const hit = this.sourceFresh(`${src}\n${who}`)
      if (hit) found.set(src, hit)
      else todo.push(src)
    }
    if (todo.length) {
      const flightKey = `${who}\n${[...todo].sort().join('\n')}`
      let flight = this.sourceInflight.get(flightKey)
      if (!flight) {
        flight = (async () => {
          await this.ensureEngine()
          const r = await this.online(s, {
            command: 'check-sources',
            args: ['check-sources', ...(tokens ? ['--tokens'] : []), ...todo],
            cwd: await this.quantRootMade(s),
            keys: { HF_TOKEN: hf, CIVITAI_TOKEN: civitai },
            timeoutMs: 45000
          })
          if (r.code !== 0) throw new Error(`mqo check-sources stopped with exit code ${r.code ?? 'unknown (it did not answer in time)'}.`)
          const entries = parseSourceCheck(r.stdout)
          const at = this.now()
          for (const e of entries) if (todo.includes(e.source)) this.sourceCache.set(`${e.source}\n${who}`, { at, entry: e })
          return entries
        })().finally(() => {
          this.sourceInflight.delete(flightKey)
        })
        this.sourceInflight.set(flightKey, flight)
      }
      for (const e of await flight) if (todo.includes(e.source)) found.set(e.source, e)
    }
    return { found, mask }
  }

  private async checkVast(
    req: QuantMeasureRequest,
    issues: QuantMeasureIssue[],
    add: (level: QuantMeasureIssue['level'], code: string, message: string) => void,
    runs: number,
    invalid: boolean,
    fresh: boolean
  ): Promise<{ check: QuantMeasureCheck; prep: MeasurePrep | null }> {
    const s = structuredClone(this.d.settings())
    const remoteModel = typeof req.remoteSource === 'string' && req.remoteSource !== ''
    const sources = [
      remoteModel ? (req.remoteSource as string) : '',
      ...Object.values(req.extraSources && typeof req.extraSources === 'object' ? req.extraSources : {}),
      req.build?.upload ?? ''
    ].filter((x): x is string => typeof x === 'string')
    const usesBucket = sources.some((x) => x.startsWith('hf-bucket:'))
    const usesHf = sources.some((x) => x.startsWith('hf:') || x.startsWith('hf-bucket:'))
    const usesCivitai = sources.some((x) => x.startsWith('civitai:'))

    const lists = this.listProblem(this.machineLists())
    if (lists) add('block', 'machine-list-unreadable', lists)

    // keys (set or not; the values are not read here)
    let keys: QuantKeysStatus | null = null
    try {
      keys = this.keysApi().status()
    } catch (e) {
      add('block', 'keys-unreadable', `The stored keys could not be read: ${(e as Error).message}`)
    }
    if (keys) {
      // Encryption is needed only to keep a key in this app. A key from the environment or the PC key files works without it.
      if (!keys.set.VAST_API_KEY) {
        add(
          'block',
          'vast-key-missing',
          'Set the vast.ai API key first' +
            (keys.appUnreadable.VAST_API_KEY ? ' (the one saved in this app cannot be read)' : '') +
            (keys.encryptionAvailable ? '.' : ': this PC cannot encrypt keys for the app, so use the VAST_API_KEY environment variable or the vastai key file.')
        )
      }
      if (req.build && !keys.set.HF_TOKEN) add('block', 'hf-token-missing', 'The builds are uploaded to the bucket with HF_TOKEN. Set it first.')
      else if (usesHf && !keys.set.HF_TOKEN) add('info', 'hf-token-unset', 'HF_TOKEN is not set, so only public Hugging Face files can be downloaded.')
      if (usesCivitai && !keys.set.CIVITAI_TOKEN) add('info', 'civitai-token-unset', 'CIVITAI_TOKEN is not set; Civitai files that need a login cannot be downloaded.')
      if (req.vast?.sendTokens) {
        const source = (n: 'HF_TOKEN' | 'CIVITAI_TOKEN'): TokenSources['HF_TOKEN'] => {
          const from = keys?.set[n] ? keys.from[n] : null
          return from ? { from, envVar: keys?.envVar[n] ?? null } : null
        }
        const confirm = tokensSentConfirm({ HF_TOKEN: source('HF_TOKEN'), CIVITAI_TOKEN: source('CIVITAI_TOKEN') })
        if (confirm) add('confirm', confirm.code, confirm.message)
      }
    }

    // A key typed into a source path would end up in job.json and the remote job: block it (the value is never shown).
    if (requestHoldsKey(req, this.readSecrets())) add('block', 'key-in-source', KEY_IN_REQUEST)

    // the model file (not needed when it comes from a remote source)
    let modelsAbs: string | null = null
    let modelPath: string | null = null
    let modelBytes = 0
    const localModel = typeof req.source === 'string' && req.source.trim() !== ''
    if (!remoteModel && localModel) {
      try {
        const checked = await this.inspectWin(req.source, s)
        modelsAbs = checked.modelsAbs
        modelPath = checked.file
        modelBytes = checked.info.sizeBytes ?? 0
        for (const m of checked.info.problems) add('block', 'source', m)
        for (const m of checked.info.warnings) add('info', 'source-warning', m)
      } catch (e) {
        add('block', 'source', (e as Error).message)
      }
    } else if (!remoteModel && !localModel) {
      // Replace the generic local-worded block from validateMeasureRequest with the vast message.
      const idx = issues.findIndex((i) => i.level === 'block' && i.code === 'invalid-request' && i.message === 'Choose the model file to measure.')
      if (idx >= 0) issues.splice(idx, 1)
      if (!issues.some((i) => i.level === 'block' && i.code === 'invalid-request' && /model source/i.test(i.message))) {
        add('block', 'model-source-missing', "Give the model's remote source, or pick This file.")
      }
    }
    if (!modelsAbs) {
      try {
        modelsAbs = await resolveModelsWin(s)
      } catch {
        modelsAbs = null
      }
    }

    // workflow and the files it loads (remote ones are not looked for)
    const remoteExtras = req.extraSources && typeof req.extraSources === 'object' ? req.extraSources : {}
    const wf = await this.checkWorkflow(s, req.workflowPath, req.prompts, modelsAbs, add, remoteExtras)
    const { workflow, modelNode, resolved } = wf

    // local files that go up to the machine
    let uploadBytes = remoteModel ? 0 : modelBytes
    const localExtras = [...resolved.filter((f) => win32.isAbsolute(f.source)), ...wf.inputFiles]
    for (const f of localExtras) uploadBytes += (await stat(f.source).catch(() => null))?.size ?? 0

    // Windows' own ssh and scp, the app's SSH key, and the packages of ComfyUI's Python
    const sshDir = this.d.opensshDir ?? opensshDir()
    const tools = await Promise.all(['ssh.exe', 'scp.exe'].map(async (n) => (await stat(win32.join(sshDir, n)).catch(() => null))?.isFile() ?? false))
    if (!tools.every(Boolean)) add('block', 'ssh-missing', `Windows' own ssh and scp were not found (${sshDir}). Add "OpenSSH Client" under Windows Settings, System, Optional features.`)
    if (!(await this.sshKey()).exists) add('block', 'ssh-key-missing', 'Make the app SSH key and add it to your vast.ai account first.')
    const run = this.d.runPython ?? ((py: string, args: string[], o: PythonRunOptions) => this.hostedPython(py, args, o))
    const py = await run(pythonOf(s), ['-c', VAST_TOOLS_PY], { env: pythonEnv({ CUDA_VISIBLE_DEVICES: '-1' }), timeoutMs: 60000 }).catch(() => null)
    const f = py && py.code === 0 ? parseVastTools(py.stdout) : null
    if (!f) add('block', 'python-tools', "ComfyUI's Python did not answer, so the packages a rental needs could not be checked. Check the ComfyUI folder and Python on the Server page.")
    else {
      if (!f.requests) add('block', 'python-requests', 'The Python package requests is missing in the ComfyUI venv.')
      if (usesBucket && !f.hub) add('block', 'hf-hub-missing', 'The Python package huggingface_hub is missing in the ComfyUI venv; it is needed for Hugging Face buckets.')
      else if (usesBucket && !f.hubBuckets) add('info', 'hf-hub-old', 'The huggingface_hub of this PC has no bucket support, so mqo cannot check the bucket before renting; the rented machine installs a newer one.')
    }

    // custom node packs used by the pruned workflow (only when prep would otherwise be non-null)
    let customNodePacks: CustomNodePackSpec[] = []
    const readyForPacks = !invalid && !issues.some((i) => i.level === 'block') && !!workflow && !!modelNode && (remoteModel || !!modelPath)
    if (readyForPacks) {
      try {
        const comfyRoot = comfyDirOf(s)
        if (!(await isComfyFolder(comfyRoot))) throw new Error(`The ComfyUI folder was not found at ${comfyRoot}.`)
        const { manifest } = await this.ensureEngine()
        const foundPacks = await this.nodePacksOf(s, comfyRoot, workflow, manifest, fresh)
        if (foundPacks.missing.length > 0) {
          const cls = foundPacks.missing.join(', ')
          const verb = foundPacks.missing.length === 1 ? 'is' : 'are'
          add('block', 'node-missing', `The workflow uses ${cls}, which ${verb} not installed in your ComfyUI either, so a rented machine cannot run it.`)
        }
        const problemPacks = foundPacks.packs.filter((p) => p.problem)
        if (problemPacks.length > 0) {
          const mask = this.storedKeysMasker()
          for (const p of problemPacks) add('block', 'pack-problem', mask(p.problem as string))
        }
        const totalPackBytes = foundPacks.packs.reduce((sum, p) => sum + p.bytes, 0)
        uploadBytes += totalPackBytes
        if (totalPackBytes > NODE_PACKS_MAX_BYTES) {
          add('block', 'packs-too-large', `The workflow's node packs add up to ${formatPackBytes(totalPackBytes)}, which is over the 800 MB limit for a rented machine.`)
        } else if (foundPacks.missing.length === 0 && foundPacks.packs.length > 0 && problemPacks.length === 0) {
          add('confirm', nodePacksConfirmCode(foundPacks.packs), formatNodePacksConfirm(foundPacks.packs))
          customNodePacks = foundPacks.packs.map((p) => ({ name: p.name, source: p.path }))
        }
      } catch (e) {
        const mask = this.storedKeysMasker()
        const reason = mask((e as Error).message || 'The engine did not answer.').replace(/\s+/g, ' ').trim().slice(0, 300)
        add('block', 'node-packs-failed', `Could not check custom node packs: ${reason}`)
      }
    }

    // hf: and civitai: sources: look every one up before renting (a typo costs a rental otherwise)
    if (!invalid) {
      const labelled: Array<{ label: string; source: string }> = []
      if (remoteModel) labelled.push({ label: 'the model', source: req.remoteSource as string })
      for (const [name, src] of Object.entries(remoteExtras)) labelled.push({ label: name, source: src })
      // A source that holds a key is blocked above and never looked up: it would be an argument of the lookup.
      const secrets = this.readSecrets()
      const remote = labelled.filter(
        (x) => typeof x.source === 'string' && (x.source.startsWith('hf:') || x.source.startsWith('civitai:')) && !requestHoldsKey(x.source, secrets)
      )
      if (remote.length) {
        const stored = this.storedKeysMasker()
        // Once the lookup has run, its own credentials are hidden too (the exact values it was given).
        let lookupMask: (text: string) => string = (t) => t
        const mask = (text: string): string => lookupMask(stored(text))
        const tokens = !!req.vast?.sendTokens
        const clean = (text: string): string => mask(text).replace(/\s+/g, ' ').trim()
        const one = (text: string): string => clean(text).slice(0, 300)
        // The whole message is masked, not just the detail: a stored key can sit in a path the user typed.
        const addClean: typeof add = (level, code, message) => add(level, code, clean(message))
        try {
          const looked = await this.lookUpSources(s, remote.map((x) => x.source), tokens)
          lookupMask = looked.mask
          const found = looked.found
          for (const { label, source } of remote) {
            const e = found.get(source)
            if (!e) {
              addClean('info', 'source-unchecked', `${label}: ${source} could not be checked (no answer for it); it is checked again before renting.`)
            } else if (e.status === 'not-found') {
              addClean('block', 'source-not-found', `${label}: ${source} was not found (${one(e.detail)}). Check the path.`)
            } else if (e.status === 'denied') {
              const needs = source.startsWith('hf:') ? keys?.set.HF_TOKEN : keys?.set.CIVITAI_TOKEN
              const hint = !tokens && needs ? ' The rental gets no tokens: tick the box that sends your Hugging Face and Civitai tokens.' : ''
              addClean('block', 'source-denied', `${label}: ${source} cannot be downloaded (${one(e.detail)}).${hint}`)
            } else if (e.status === 'invalid') {
              addClean('block', 'source-invalid', `${label}: ${source} is not a source mqo can read (${one(e.detail)}).`)
            } else if (e.status === 'unreachable') {
              addClean('info', 'source-unchecked', `${label}: ${source} could not be checked (${one(e.detail)}); it is checked again before renting.`)
            }
          }
        } catch (e) {
          // Exit code only: its output is never shown.
          addClean('info', 'source-unchecked', `The Hugging Face and Civitai sources could not be checked now (${one((e as Error).message)}); they are checked again before renting.`)
        }
      }
    }

    if (uploadBytes > UPLOAD_WARN_BYTES) {
      add('info', 'upload-large', `${(uploadBytes / 1024 ** 3).toFixed(1)} GiB of local files are uploaded to the rented machine first. That takes a while and its traffic is billed apart from the spend cap; a remote source (hf:, hf-bucket:, civitai:) is faster.`)
    }

    const blocked = invalid || issues.some((i) => i.level === 'block')
    const prep: MeasurePrep | null =
      blocked || !workflow || !modelNode || (!remoteModel && !modelPath)
        ? null
        : {
            settings: s,
            modelsAbs: modelsAbs ?? '',
            modelPath: modelPath ?? '',
            modelNode,
            workflow,
            extraFiles: resolved,
            inputFiles: wf.inputFiles,
            ...(customNodePacks.length ? { customNodePacks } : {}),
            uploadBytes
          }
    return { check: { issues, extraFiles: wf.extraFiles, workflowWarnings: wf.workflowWarnings, runs, uploadBytes }, prep }
  }

  /** Node pack lists of the form's checks, and runs still going (`at` null); see nodePacksOf. */
  private readonly nodePacks = new Map<string, { at: number | null; run: Promise<NodePacksResult> }>()

  /**
   * The custom node packs this workflow uses. A run loads all of the user's custom nodes and depends only on the node
   * types, so the checks of the form share a run and use a good answer again for a minute. `fresh` always runs, and its
   * answer replaces the kept one: the next check then shows the packs (and their confirm code) as they are now. An
   * answer that blocks the rental (a failure, a missing node, a bad or too large pack) is not kept: a repair shows at once.
   */
  private nodePacksOf(s: OwnServerSettings, comfyRoot: string, workflow: Record<string, unknown>, manifest: EngineManifest, fresh: boolean): Promise<NodePacksResult> {
    const types = [...new Set(Object.values(workflow).map((n) => String((n as { class_type?: unknown } | null)?.class_type)))].sort()
    const key = JSON.stringify([win32.resolve(comfyRoot), pythonOf(s), types, manifestDigest(manifest)])
    const hit = fresh ? undefined : this.nodePacks.get(key)
    if (hit) {
      const age = hit.at === null ? 0 : this.now() - hit.at
      if (age >= 0 && age < NODE_PACKS_MS) return hit.run
    }
    const entry: { at: number | null; run: Promise<NodePacksResult> } = { at: null, run: this.runNodePacks(s, comfyRoot, workflow) }
    this.nodePacks.delete(key)
    this.nodePacks.set(key, entry)
    for (const k of this.nodePacks.keys()) {
      if (this.nodePacks.size <= NODE_PACKS_KEPT) break
      this.nodePacks.delete(k)
    }
    const drop = (): void => {
      if (this.nodePacks.get(key) === entry) this.nodePacks.delete(key)
    }
    entry.run.then((r) => {
      entry.at = this.now()
      if (r.missing.length || r.packs.some((p) => p.problem) || r.packs.reduce((sum, p) => sum + p.bytes, 0) > NODE_PACKS_MAX_BYTES) drop()
    }, drop)
    return entry.run
  }

  /** Runs `mqo node-packs` once, in a folder of its own that is removed again. */
  private async runNodePacks(s: OwnServerSettings, comfyRoot: string, workflow: Record<string, unknown>): Promise<NodePacksResult> {
    const scratchDir = await this.makeRunDirWin(s, `packs-${this.newJobId()}`.slice(0, 64))
    try {
      const workflowFile = win32.join(scratchDir, 'workflow.json')
      await writeFileAtomic(workflowFile, `${JSON.stringify(workflow, null, 2)}\n`)
      // No key goes along: this loads the user's own custom nodes.
      const r = await this.online(s, { command: 'node-packs', args: ['node-packs', '--comfy-root', comfyRoot, '--workflow', workflowFile], cwd: scratchDir, keys: {}, timeoutMs: 120000 })
      // Not its output: a custom node's own error text could hold its own API key, which no masker knows.
      if (r.code !== 0) throw new Error(`mqo node-packs stopped with exit code ${r.code ?? 'unknown (it did not answer in time)'} while loading your custom nodes.`)
      return parseNodePacks(r.stdout)
    } finally {
      await this.dropOwnFolder(s, scratchDir)
    }
  }

  /** Why nothing may be rented or priced now: without the list of ignored machines one of them could be picked. */
  private listProblem(lists: MachineLists): string | null {
    if (!lists.error) return null
    const why = lists.error.replace(/^The vast\.ai machine list could not be read:\s*/, '').replace(/\.$/, '')
    return `The list of ignored machines could not be read, so nothing was rented (an ignored machine could be picked). Repair or remove the file ${ignoredFilePath()} and try again. (${why})`
  }

  /** Ignored and favorite vast.ai machine ids from one fresh read (the lists are shared with the other RulZ apps). */
  private machineLists(): MachineLists {
    if (this.d.machineLists) return this.d.machineLists()
    const r = readMachines()
    const ids = (l: Array<{ machineId: number }>): number[] => l.map((m) => m.machineId).sort((x, y) => x - y)
    return { ignored: ids(r.ignored), favorites: ids(r.favorites), error: r.error }
  }

  /** Reads the keys once and checks the app SSH key against the vast.ai key just read; returns those keys. */
  private async keysForRental(req: QuantMeasureRequest): Promise<Record<QuantKeyName, string | null>> {
    let read: ReturnType<QuantService['rentalRead']> | null = null
    try {
      read = this.rentalRead()
    } catch (e) {
      if ((e as Error).message !== NO_VAST_KEY) throw e
    }
    if (!read) throw new Error(NO_KEY_OR_SSH)
    this.assertNoKeyInRequest(req, Object.values(read.keys))
    await this.assertSshKeyOnVast(read.keys.VAST_API_KEY as string)
    return read.keys
  }

  /** Refuses a request whose free text (a source path, a name, a prompt...) holds one of the keys in use. Never says which. */
  private assertNoKeyInRequest(req: QuantMeasureRequest, secrets: Array<string | null>): void {
    if (requestHoldsKey(req, secrets)) throw new Error(KEY_IN_REQUEST)
  }

  /** A rental that cannot log in over SSH only spends money: Windows' ssh must accept the app key, and it must be on the
   *  account of this vast.ai key. */
  private async assertSshKeyOnVast(vastKey: string): Promise<void> {
    const appSsh = await this.sshKey()
    if (!vastKey || !this.d.sshKeys || !appSsh.exists || !appSsh.publicKey) throw new Error(NO_KEY_OR_SSH)
    const problem = await this.d.sshKeys.problem()
    if (problem) throw new Error(problem)
    if (!(await vastHasSshKey(appSsh.publicKey, vastKey, this.d.http ?? defaultHttp))) {
      throw new Error('The app SSH key is not on your vast.ai account yet, so a rented machine could not be reached. Add it in Settings, Cloud keys, then check the price again.')
    }
  }

  /** What `mqo run job.json --dry-run` would rent now. Rents nothing; the real start searches again (the cap binds). */
  async vastDryRun(raw: QuantMeasureRequest): Promise<QuantVastOffer> {
    if (!raw || typeof raw !== 'object' || raw.target !== 'vast') throw new Error('The dry run is for a measurement on vast.ai.')
    const req = normalized(raw)
    if (this.disposed) throw new Error('The app is closing.')
    const { check, prep } = await this.checkInternal(req, true, true)
    const blocks = check.issues.filter((i) => i.level === 'block')
    if (blocks.length) throw new Error(blocks.map((i) => i.message).join(' '))
    if (!prep) throw new Error('The measurement cannot be planned.')
    // A rental that cannot log in over SSH only spends money: the app key must be on the vast.ai account first.
    // One read of the keys serves the SSH check and the run below: the key that was checked is the key that is used.
    const s = structuredClone(prep.settings)
    const keys = await this.keysForRental(req)
    const mask = makeMasker(Object.values(keys))
    await this.ensureEngine()
    const lists = this.machineLists()
    const unlisted = this.listProblem(lists)
    if (unlisted) throw new Error(unlisted)
    const runDir = await this.makeRunDirWin(s, `dry-${this.newJobId()}`.slice(0, 64))
    let r: EngineOutcome
    try {
      const jobJson = this.vastJobJson(req, prep, s, runDir, lists, null)
      await writeFileAtomic(win32.join(runDir, 'workflow.json'), `${JSON.stringify(prep.workflow, null, 2)}\n`)
      await writeFileAtomic(win32.join(runDir, 'job.json'), `${JSON.stringify(jobJson, null, 2)}\n`)
      // "dry-run", not "run": it loads no model here, so no memory guard is expected.
      r = await this.online(s, { command: 'dry-run', args: ['run', 'job.json', '--dry-run'], cwd: runDir, keys, timeoutMs: 180000 })
    } finally {
      await this.dropOwnFolder(s, runDir)
    }
    for (const line of r.stdout.split(/\r?\n/)) {
      const offer = line.startsWith('Offer ') ? parseVastOffer(line) : null
      if (offer) return offer
    }
    const said = r.lines.join('\n')
    if (/No matching Vast offer/.test(said)) throw new Error('No vast.ai offer matches these settings now (GPU, price, memory, disk, countries). Change them or try again later.')
    const allIgnored = /Every matching Vast offer \((\d+)\) is on a machine on your ignored list/.exec(said)
    if (allIgnored) throw new Error(`Every vast.ai offer that matches these settings (${allIgnored[1]}) is on a machine on your ignored list. Un-ignore a machine in Settings, Ignored vast.ai machines, or change the settings.`)
    throw new Error(mask(`No offer was found: ${engineQuickFailure(r.code, r.lines)}`))
  }

  /** job.json of a price check (no label) or a rental (its label). */
  private vastJobJson(req: QuantMeasureRequest, prep: MeasurePrep, s: OwnServerSettings, runDir: string, lists: MachineLists, label: string | null): Record<string, unknown> {
    return buildJobJson(
      req,
      {
        name: measureJobName(vastSourceName(req)),
        modelPath: prep.modelPath,
        modelNode: prep.modelNode,
        extraFiles: prep.extraFiles,
        inputFiles: prep.inputFiles,
        customNodePacks: prep.customNodePacks,
        vastLabel: label,
        runDir,
        comfyRoot: ''
      },
      s.loadCustomNodes,
      lists.ignored,
      lists.favorites
    )
  }

  // ---- keys and the app SSH key ----

  private async sshKey(): Promise<QuantKeysStatus['sshKey']> {
    const none = { exists: false, publicKey: null, fingerprint: null }
    return this.d.sshKeys ? this.d.sshKeys.status().catch(() => none) : none
  }

  /** Which keys are set (never their values) and the app SSH key. */
  async keysStatus(): Promise<QuantKeysStatus> {
    return { ...this.keysApi().status(), sshKey: await this.sshKey() }
  }

  /** Makes the app SSH key (on the user's click); an existing one stays as it is. */
  async createSshKey(): Promise<QuantKeysStatus> {
    if (!this.d.sshKeys) throw new Error('The app SSH key is not available.')
    const sshKey = await this.d.sshKeys.create()
    return { ...this.keysApi().status(), sshKey }
  }

  /** Adds the app SSH public key to the vast.ai account (on the user's click); nothing when it is listed already. */
  async addSshKeyToVast(): Promise<QuantKeysStatus> {
    const apiKey = this.keysApi().get('VAST_API_KEY')
    if (!apiKey) throw new Error(NO_VAST_KEY)
    const sshKey = await this.sshKey()
    if (!sshKey.exists || !sshKey.publicKey) throw new Error('Make the app SSH key first.')
    await addSshKeyToVast(sshKey.publicKey, apiKey, this.d.http ?? defaultHttp)
    return { ...this.keysApi().status(), sshKey }
  }

  // ---- rental records and checks (rentals.ts) ----

  private ledger: RentalLedger | null = null
  /** What vast.ai said in this session about each open rental. */
  private readonly verdicts = new Map<string, { v: RentalVerdict; at: number }>()
  private strangers: QuantRentalStranger[] = []
  /** The rental whose run is starting or going now: its machine is the engine's business, never this service's. */
  private currentRental: string | null = null
  /** Why the last check got no (whole) answer. */
  private checkError: string | null = null
  /** Records whose last change could not be saved (by id), as sentences for the page; tried again at the next check. */
  private readonly unsaved = new Map<string, string>()
  private checkedAt: number | null = null
  private checking = 0
  private checkChain: Promise<unknown> = Promise.resolve()
  private openCheck: Promise<void> | null = null
  private awake = false
  /** Rentals whose run, or the checks right after it, are going: Windows is kept awake for these only. */
  private readonly watched = new Set<string>()
  private readonly destroying = new Set<string>()

  /** The records, read from disk once. Throws when there is no folder for them or it cannot be read. */
  private async records(): Promise<RentalLedger> {
    if (!this.d.rentalsDir) throw new Error(NO_RECORDS)
    this.ledger ??= new RentalLedger(this.d.rentalsDir, this.d.writeRental)
    await this.ledger.load()
    this.syncAwake()
    return this.ledger
  }

  private syncAwake(): void {
    const on = [...this.watched].some((id) => this.rentalRunning(id) || this.ledger?.get(id)?.state === 'open')
    if (on === this.awake) return
    this.awake = on
    try {
      this.d.keepAwake?.(on)
    } catch {
      // Staying awake is a help, not a condition.
    }
  }

  private rentalsChanged(): void {
    this.syncAwake()
    this.emit('rentals', this.rentalsNow())
  }

  /** Changes a record; the change counts in this session also when the disk refuses it, and the page then says so.
   *  `trouble`: what to say instead of the usual sentence. */
  private async saveRental(id: string, patch: Parameters<RentalLedger['update']>[1], trouble?: string): Promise<boolean> {
    try {
      await this.ledger?.update(id, patch)
      this.unsaved.delete(id)
      return true
    } catch (e) {
      const why = (e as Error).message
      if (trouble || !this.unsaved.has(id)) {
        this.unsaved.set(id, `${trouble ?? 'A change to the record of a rented machine could not be saved'} (${why}). It is tried again at the next check. If the app closes before that, look at the vast.ai console: ${VAST_CONSOLE}`)
      }
      return false
    } finally {
      this.rentalsChanged()
    }
  }

  /** Refuses a start whose machine could not be recorded or looked for afterwards. */
  private async assertRentalsWork(): Promise<void> {
    await this.records()
    const script = win32.join(this.helpersDir(), RENTAL_CHECK)
    const there = await (this.d.hasRentalCheck ?? (async (p: string) => (await stat(p).catch(() => null))?.isFile() ?? false))(script)
    if (!there) throw new Error(`The engine's Windows helper ${RENTAL_CHECK} is missing from this app (${script}), so nothing was rented. Reinstall the app.`)
  }

  /** Writes the record of a run that is about to start. Resolves only when it is on the disk; a failure refuses the start. */
  private async recordStart(a: Active, req: QuantMeasureRequest, account: string | null): Promise<void> {
    const v = a.measure?.vast as VastRun
    const ledger = await this.records()
    this.currentRental = a.job.id
    try {
      await ledger.create({
        version: 1,
        id: a.job.id,
        label: v.label,
        startedAt: this.now(),
        runDir: a.job.runDir as string,
        name: a.mask(baseName(vastSourceName(req))),
        capUsd: req.vast?.maxTotalUsd ?? 0,
        maxHours: req.vast?.maxHours ?? 0,
        offer: null,
        account,
        instances: [],
        state: 'open',
        closedAt: null,
        seenAlive: null
      })
    } catch (e) {
      throw new Error(`The record of this rental could not be written (${(e as Error).message}), so nothing was rented: without it a machine could be left running unseen.`)
    }
    this.watched.add(a.job.id)
    this.syncAwake()
  }

  /** The run and the checks after it are over: whatever is still open is on the page, and Windows may sleep. */
  private unwatch(id: string): void {
    this.watched.delete(id)
    this.syncAwake()
  }

  private rentalRunning(id: string): boolean {
    return this.currentRental === id
  }

  /** Every open rental and unknown machine, as this app knows them now (quant:rentals). Asks nobody. */
  async rentals(): Promise<QuantRentals> {
    if (this.d.rentalsDir) await this.records().catch(() => undefined)
    return this.rentalsNow()
  }

  private rentalsNow(): QuantRentals {
    const entries = this.ledger?.all() ?? []
    const labels = new Set(entries.map((e) => e.label))
    const problems = this.ledger?.problems().map((p) => `${p} Check the vast.ai console: ${VAST_CONSOLE}`) ?? []
    problems.push(...this.unsaved.values(), ...(this.checkError ? [this.checkError] : []))
    return {
      open: entries
        .filter((e) => e.state === 'open')
        .sort((x, y) => y.startedAt - x.startedAt)
        .map((e) => this.openRental(e)),
      strangers: this.strangers.filter((s) => !labels.has(s.label)).map((s) => ({ ...s })),
      problems,
      checking: this.checking > 0,
      checkedAt: this.checkedAt
    }
  }

  private openRental(e: RentalEntry): QuantOpenRental {
    const running = this.rentalRunning(e.id)
    const found = running ? undefined : this.verdicts.get(e.id)
    let seen: { v: Exclude<RentalVerdict, { state: 'gone' }>; at: number | null } | null = found && found.v.state !== 'gone' ? { v: found.v, at: found.at } : null
    // Not asked in this session yet, but it was seen alive in an earlier one.
    if (!seen && !running && e.seenAlive) seen = { v: { state: 'alive', machines: e.seenAlive.machines, lastSeen: e.seenAlive.at }, at: null }
    const state = running ? 'running' : (seen?.v.state ?? 'unchecked')
    const dph = e.offer?.dph ?? null
    let text = `It has not been checked in this session whether this machine is gone (${e.label}). Check it now, or look at the vast.ai console: ${VAST_CONSOLE}`
    if (seen) text = rentalText(seen.v, e.label, seen.at !== null)
    if (running) {
      text = this.active?.cancelled
        ? 'The run is being stopped. Its machine is destroyed before the run ends.'
        : 'Rented for the measurement that is going now. The machine is destroyed when the run ends.'
    }
    return {
      id: e.id,
      label: e.label,
      name: e.name,
      startedAt: e.startedAt,
      state,
      text,
      machines: seen?.v.state === 'alive' ? seen.v.machines.map((m) => ({ ...m, dph: m.dph ?? dph })) : e.instances.map((id) => ({ id, status: null, dph })),
      gpuName: e.offer?.gpuName ?? null,
      dph,
      capUsd: e.capUsd,
      maxHours: e.maxHours,
      checkedAt: seen?.at ?? null,
      canDestroy: state === 'alive' && !this.destroying.has(e.id),
      canDismiss: state === 'unknown'
    }
  }

  /** What the engine wrote about a finished rental into its run folder (remote_run.json), when it is about this label. */
  private async remoteRun(runDir: string, label: string): Promise<{ instance: number | null; cost: number | null } | null> {
    try {
      const o = JSON.parse(await this.readLocalText(win32.join(runDir, 'remote_run.json'), 1024 * 1024)) as { label?: unknown; instance_id?: unknown; cost_usd?: unknown } | null
      if (!o || o.label !== label) return null
      return {
        instance: typeof o.instance_id === 'number' && Number.isSafeInteger(o.instance_id) && o.instance_id > 0 ? o.instance_id : null,
        cost: typeof o.cost_usd === 'number' && Number.isFinite(o.cost_usd) ? o.cost_usd : null
      }
    } catch {
      return null
    }
  }

  /** Runs rental_check.py --request. Throws a plain sentence (never its output) when it gave no readable answer. */
  private async askRentals(key: string, entries: Array<Pick<RentalEntry, 'id' | 'label' | 'instances'>>, whileClosing: boolean): Promise<RentalAnswer> {
    await this.ensureEngine()
    // Labels and numbers only. In a temp folder of its own: a check must also work when the ledger cannot be written.
    const dir = await mkdtemp(win32.join(this.d.tempDir ?? tmpdir(), 'rulz-rental-check-'))
    const file = win32.join(dir, 'request.json')
    try {
      await writeFile(file, `${JSON.stringify({ entries: entries.map(({ id, label, instances }) => ({ id, label, instances })), namespace: RENTAL_NAMESPACE })}\n`, 'utf8')
      const r = await this.online(this.d.settings(), {
        command: 'rental-check',
        script: RENTAL_CHECK,
        args: ['--request', file],
        cwd: dir,
        keys: { VAST_API_KEY: key },
        timeoutMs: RENTAL_CHECK_MS,
        whileClosing
      })
      const answer = r.code === 0 ? parseRentals(r.stdout) : null
      if (!answer) throw new Error(r.timedOut || r.code === null ? 'the check did not end in time' : `the check stopped with exit code ${r.code} or gave no readable answer`)
      return answer
    } finally {
      await rm(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }).catch(() => undefined)
    }
  }

  /**
   * Asks vast.ai about every open rental that is not running, and looks for machines of closed and unknown ones. Checks run
   * one after another. `key`: the key a run rented with (the stored one may have changed since); `own`: that run, which
   * is asked about with its own key; `also`: a dismissed rental to look up again; `closing`: goes on
   * while the app closes (the look right after a run, which dispose() waits for); `quiet`: a look nobody waits for while
   * nothing is open, so one without an answer is no problem to show.
   */
  private checkRentalsNow(o: { key?: string; own?: string; also?: string; closing?: boolean; quiet?: boolean } = {}): Promise<void> {
    const p = this.checkChain.then(() => this.checkOnce(o))
    this.checkChain = p.catch(() => undefined)
    return p
  }

  private async checkOnce(o: { key?: string; own?: string; also?: string; closing?: boolean; quiet?: boolean }): Promise<void> {
    const ledger = await this.records()
    this.checking++
    this.rentalsChanged()
    try {
      for (const id of await ledger.saveAgain()) this.unsaved.delete(id)
      const wanted = (e: RentalEntry): boolean => !this.rentalRunning(e.id) && (e.state === 'open' || (e.state === 'dismissed' && e.id === o.also))
      for (const e of ledger.all().filter(wanted)) {
        const id = (await this.remoteRun(e.runDir, e.label))?.instance
        if (id) await this.saveRental(e.id, { addInstances: [id] })
      }
      const entries = ledger.all()
      const asked = new Set(entries.filter(wanted).map((e) => e.id))
      let answer: RentalAnswer | null = null
      let error: string | null = null
      const mask = makeMasker([o.key ?? null, ...this.readSecrets()])
      try {
        const key = o.key || this.rentalKeys().VAST_API_KEY
        if (!key) throw new Error(NO_VAST_KEY)
        // Closed rentals go along by label only: a machine of one that turns up again must be seen.
        answer = await this.askRentals(key, entries.map((e) => (asked.has(e.id) ? e : { ...e, instances: [] })), !!o.closing)
        if (!answer.complete) error = answer.error ?? 'vast.ai did not send the whole list of machines'
      } catch (e) {
        error = (e as Error).message
      }
      const short = error?.replace(/\s+/g, ' ').replace(/\.$/, '').slice(0, 300)
      const unseen = o.quiet && !ledger.problems().length && !ledger.all().some((e) => e.state === 'open')
      this.checkError = error === null || unseen ? null : mask(`Open rentals could not be checked fully (${short}). Check again, or look at the vast.ai console: ${VAST_CONSOLE}`)
      const at = this.now()
      if (answer) {
        this.checkedAt = at
        // A partial list may leave out a machine seen before: it stays named until a whole list says otherwise.
        const seen = answer.strangers.map((s) => ({ ...s, label: mask(s.label), status: s.status === null ? null : mask(s.status) }))
        this.strangers = answer.complete ? seen : [...seen, ...this.strangers.filter((s) => !seen.some((x) => x.id === s.id))]
      }
      for (const { id, state } of entries) {
        if (this.rentalRunning(id)) continue
        const listed = answer?.entries.get(id)?.listed.map((m) => m.id) ?? []
        if (!asked.has(id) && !listed.length) continue
        const own = id === o.own
        if (own && ledger.get(id)?.account === null && answer?.account) await this.saveRental(id, { account: answer.account })
        const now = ledger.get(id)
        if (!now || now.state !== state) continue // closed while the question was out
        const raw = rentalVerdict(now, answer, own)
        if (raw.state === 'alive') raw.machines = raw.machines.map((m) => ({ ...m, status: m.status === null ? null : mask(m.status) }))
        const v = keepAlive(now, raw, answer, own)
        // The key of one run may be of another account than the other rentals: what it cannot tell about them is no news.
        if (o.own && !own && raw.state === 'unknown') continue
        if (state === 'dismissed' && v.state === 'unknown') continue // the owner's word stands until vast.ai says more
        this.verdicts.set(id, { v, at })
        if (v.state === 'gone') await this.saveRental(id, { state: 'gone', closedAt: at, seenAlive: null })
        else {
          const seenAlive = v.state === 'alive' ? { at: v.lastSeen ?? at, machines: v.machines } : null
          const back = state !== 'open' ? `A machine of a rental that was closed is there again (${now.label}), and its record could not be opened again` : undefined
          await this.saveRental(id, { state: 'open', closedAt: null, addInstances: listed, seenAlive }, back)
        }
        if (!own) await this.noteOnJob(id, v)
      }
    } finally {
      this.checking--
      this.rentalsChanged()
    }
  }

  /** Puts a verdict on the measurement it belongs to. */
  private noteOnJob(id: string, v: RentalVerdict): Promise<void> {
    return this.settleJob(id, (job, label) => {
      const error = v.state === 'gone' ? withoutDestroyNote(job.error) : withDestroyNote(job.error, `${NOT_DESTROYED} ${rentalText(v, label)}`)
      return { destroyed: v.state === 'gone', error: !error && job.status === 'error' ? 'The rented machine is confirmed destroyed now.' : error }
    })
  }

  /** Changes what a measurement (one of this session, or a stored one in History) says about its rental, and tells the page
   *  and History when that is news. The machine's number, its label and the cost stay. */
  private async settleJob(id: string, change: (job: QuantMeasureJob, label: string | null) => { destroyed: boolean | null; error: string | null }): Promise<void> {
    const session = this.jobs_.find((j): j is QuantMeasureJob => j.kind === 'measure' && j.id === id) ?? null
    const job = session ?? (await this.d.historyJob?.(id).catch(() => null)) ?? null
    if (!job || job.status === 'running' || job.request?.target !== 'vast') return
    const entry = this.ledger?.get(id)
    const rental = { ...emptyRental(), ...(job.rental ?? {}) }
    rental.label = rental.label ?? entry?.label ?? null
    rental.instanceId = rental.instanceId ?? entry?.instances[0] ?? null
    const { destroyed, error } = change(job, rental.label)
    rental.destroyed = destroyed
    if (error === job.error && JSON.stringify(rental) === JSON.stringify(job.rental ?? null)) return
    if (session) Object.assign(session, { rental, error })
    this.emit('measureJob', structuredClone({ ...job, rental, error }))
  }

  /** Asks vast.ai about every open rental now (quant:checkRentals). */
  async checkRentals(): Promise<QuantRentals> {
    await this.checkRentalsNow()
    return this.rentalsNow()
  }

  /** Asks vast.ai whether the rental of a measurement (this or an earlier session) is gone; updates the job. */
  async checkRental(jobId: string): Promise<QuantRentalCheck> {
    if (typeof jobId !== 'string' || !ID_RULE.test(jobId)) throw new Error('That measurement is not known.')
    const ledger = await this.records()
    if (this.rentalRunning(jobId)) throw new Error('The measurement is still running; its rental is watched until it ends.')
    if (!ledger.get(jobId)) {
      const job = this.jobs_.find((j) => j.kind === 'measure' && j.id === jobId) ?? (await this.d.historyJob?.(jobId)) ?? null
      if (!job || job.kind !== 'measure' || job.request?.target !== 'vast') throw new Error('That measurement has no rental of this app.')
      throw new Error(`The app has no record of this rental (it ran with an earlier version), so it cannot be checked here. Check the vast.ai console now: ${VAST_CONSOLE}`)
    }
    await this.checkRentalsNow({ also: jobId })
    const entry = ledger.get(jobId) as RentalEntry
    const result = (destroyed: boolean | null, instances: number[] | null, message: string): QuantRentalCheck => ({ jobId, label: entry.label, instances, destroyed, message })
    if (entry.state === 'gone') {
      return entry.instances.length ? result(true, [], rentalText({ state: 'gone' }, entry.label)) : result(null, [], 'Nothing was rented for this run.')
    }
    const seen = this.verdicts.get(jobId)?.v
    if (entry.state === 'dismissed' || !seen || seen.state === 'gone') {
      return result(null, null, `It is still not known whether the machine of this run is gone. You closed it after looking at the vast.ai console: ${VAST_CONSOLE}`)
    }
    const why = seen.state === 'unknown' && this.checkError ? ` ${this.checkError}` : ''
    return result(false, seen.state === 'alive' ? seen.machines.map((m) => m.id) : null, `${rentalText(seen, entry.label)}${why}`)
  }

  /**
   * App start and after Windows woke up: checks the rentals that are still open. When vast.ai does not answer fully (the
   * network is often not back yet) it is tried again with growing pauses; what is still not known then stays open and on
   * the page. With no open one it looks once, for machines of closed records and ones without a record, but only for
   * somebody who has rented with this app before and has a key. Everybody else is asked nothing, and no call is made.
   */
  checkOpenRentals(): Promise<void> {
    this.openCheck ??= this.checkOpenOnce().finally(() => {
      this.openCheck = null
    })
    return this.openCheck
  }

  private async checkOpenOnce(): Promise<void> {
    let ledger: RentalLedger
    try {
      ledger = await this.records()
    } catch {
      this.rentalsChanged() // the page shows why the records cannot be read
      return
    }
    if (ledger.problems().length) this.rentalsChanged()
    const waiting = (): boolean => ledger.all().some((e) => e.state === 'open' && !this.rentalRunning(e.id))
    if (!waiting()) {
      if ((ledger.all().length || ledger.problems().length) && this.hasVastKey()) await this.checkRentalsNow({ quiet: true })
      return
    }
    for (const pause of [0, ...(this.d.rentalRetryMs ?? RENTAL_RETRY_MS)]) {
      if (pause) await this.pause(pause)
      if (this.disposed || !waiting()) return
      await this.checkRentalsNow()
      if (this.checkError === null || !this.hasVastKey()) return
    }
  }

  /** The owner closed a rental: looks at once and twice more in this session whether a machine of it turns up after all. */
  private async lookAfterDismissal(id: string): Promise<void> {
    for (const pause of [0, ...(this.d.dismissedRetryMs ?? DISMISSED_RETRY_MS)]) {
      if (pause) await this.pause(pause)
      if (this.disposed || this.ledger?.get(id)?.state !== 'dismissed' || !this.hasVastKey()) return
      await this.checkRentalsNow({ also: id, quiet: true }).catch(() => undefined)
    }
  }

  /** Pauses still running; dispose() ends them, so nothing holds the app. */
  private readonly pauses = new Map<ReturnType<typeof setTimeout>, () => void>()

  private pause(ms: number): Promise<void> {
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        this.pauses.delete(timer)
        resolve()
      }, ms)
      this.pauses.set(timer, resolve)
    })
  }

  /**
   * After a rental run whose machine is not known to be gone: looks again with growing pauses, with the key it rented with.
   * The engine's backup may still be destroying it, vast.ai may answer only later, and a machine of a request without a
   * clear answer can turn up late. Ends when the rental is closed; if it never is, it stays open and on the page.
   */
  private async followUp(id: string, key: string | undefined): Promise<void> {
    try {
      for (const pause of this.d.rentalRetryMs ?? RENTAL_RETRY_MS) {
        await this.pause(pause)
        if (this.disposed || this.ledger?.get(id)?.state !== 'open') return
        await this.checkRentalsNow({ key, own: id }).catch(() => undefined)
        const v = this.verdicts.get(id)?.v
        if (v && !this.rentalRunning(id) && this.ledger?.get(id)?.state !== 'dismissed') await this.noteOnJob(id, v)
      }
    } finally {
      this.unwatch(id)
    }
  }

  private hasVastKey(): boolean {
    try {
      return !!this.rentalKeys().VAST_API_KEY
    } catch {
      return false
    }
  }

  /** An open rental whose run is over, for a button of the page. */
  private async settledRental(id: unknown): Promise<{ ledger: RentalLedger; entry: RentalEntry }> {
    const ledger = await this.records()
    const entry = typeof id === 'string' ? ledger.get(id) : null
    if (!entry || entry.state !== 'open') throw new Error('That rental is not open any more.')
    if (this.rentalRunning(entry.id)) throw new Error('The run of this rental is still going. Cancel the run: it destroys the machine itself.')
    return { ledger, entry }
  }

  /** "Destroy it now" for one machine of one open rental, on the user's confirmed click (quant:destroyRental). */
  async destroyRental(rentalId: string, instanceId: number): Promise<QuantRentalDestroy> {
    const { ledger, entry } = await this.settledRental(rentalId)
    if (typeof instanceId !== 'number' || !entry.instances.includes(instanceId)) throw new Error('That machine is not in the record of this rental, so the app does not destroy it.')
    if (this.destroying.has(entry.id)) throw new Error('A machine of this rental is being destroyed already.')
    const key = this.rentalKeys().VAST_API_KEY as string
    const mask = makeMasker([key, ...this.readSecrets()])
    this.destroying.add(entry.id)
    this.checking++
    this.rentalsChanged()
    let error: string | null = null
    try {
      await this.ensureEngine()
      // rental_check.py reads the machine first and goes on only when it has exactly this label.
      const r = await this.online(this.d.settings(), {
        command: 'rental-destroy',
        script: RENTAL_CHECK,
        args: ['--destroy', String(instanceId), '--label', entry.label],
        cwd: this.d.tempDir ?? tmpdir(),
        keys: { VAST_API_KEY: key },
        timeoutMs: RENTAL_DESTROY_MS,
        finishFirst: true
      })
      const said = r.code === 0 ? parseDestroy(r.stdout) : null
      if (!said) error = 'the destroy request did not end in time or gave no readable answer'
      else if (!said.ok) error = said.error ?? 'vast.ai did not confirm it'
      else {
        // vast.ai itself confirmed it for this very machine and label: an answer that ends "alive" for it.
        const left = ledger.get(entry.id)?.seenAlive ?? null
        const machines = left?.machines.filter((m) => m.id !== instanceId) ?? []
        this.verdicts.delete(entry.id)
        await this.saveRental(entry.id, { seenAlive: left && machines.length ? { at: left.at, machines } : null })
      }
    } catch (e) {
      error = (e as Error).message
    } finally {
      this.checking--
      this.destroying.delete(entry.id)
      this.rentalsChanged()
    }
    // Whatever was answered: only a fresh look at the account says what is still there. While the app closes there is no
    // time for one: vast.ai's confirmation to the script stands, and the record stays open for the next start.
    const looked = !this.disposed
    if (looked) await this.checkRentalsNow()
    const gone = ledger.get(entry.id)?.state === 'gone'
    const seen = this.verdicts.get(entry.id)?.v
    const still = looked && seen?.state === 'alive' && seen.machines.some((m) => m.id === instanceId)
    const ok = gone || (error === null && !still)
    let message = `Instance ${instanceId} is destroyed.`
    if (ok && looked && !gone && seen && seen.state !== 'gone') message += ` ${rentalText(seen, entry.label)}`
    if (!ok) message = `Instance ${instanceId} is not confirmed destroyed${error ? ` (${error.replace(/\.$/, '')})` : ''}. Destroy it in the vast.ai console now: ${VAST_CONSOLE}`
    return { ok, message: mask(message), rentals: this.rentalsNow() }
  }

  /** "I checked the vast.ai console": closes a rental whose state is unknown, never one whose machine is still
   *  listed, and settles its measurement: not "not confirmed" any more, but checked by the owner. */
  async dismissRental(rentalId: string): Promise<QuantRentals> {
    const { entry } = await this.settledRental(rentalId)
    const seen = this.verdicts.get(entry.id)?.v
    if (seen?.state === 'alive' || entry.seenAlive) {
      const now = seen?.state === 'alive' && seen.lastSeen === undefined
      throw new Error(`vast.ai ${now ? 'still lists the machine of this rental' : 'still listed the machine of this rental when it last answered'}. Destroy it first.`)
    }
    if (seen?.state !== 'unknown') throw new Error('Check this rental first.')
    const at = this.now()
    await this.saveRental(entry.id, { state: 'dismissed', closedAt: at })
    const d = new Date(at)
    const day = [d.getFullYear(), d.getMonth() + 1, d.getDate()].map((n) => String(n).padStart(2, '0')).join('-')
    await this.settleJob(entry.id, (job) => ({ destroyed: null, error: withDestroyNote(job.error, `${OWNER_CHECKED} you checked the vast.ai console yourself on ${day}.`) }))
    void this.lookAfterDismissal(entry.id)
    return this.rentalsNow()
  }

  async startMeasure(raw: QuantMeasureRequest): Promise<QuantMeasureJob> {
    if (this.busy) throw new BusyError(this.busyText())
    this.busy = true
    let a: Active
    let madeRunDir: string | null = null
    try {
      const req = normalized(raw)
      const { check, prep } = await this.checkInternal(req, true, true)
      const blocks = check.issues.filter((i) => i.level === 'block')
      if (blocks.length) throw new Error(blocks.map((i) => i.message).join(' '))
      const confirmed = Array.isArray(req.confirmed) ? req.confirmed : []
      const unconfirmed = check.issues.filter((i) => i.level === 'confirm' && !confirmed.includes(i.code))
      if (unconfirmed.length) throw new Error(`Confirm first: ${unconfirmed.map((i) => i.message).join(' ')}`)
      if (!prep) throw new Error('The measurement cannot start.')
      const s = structuredClone(prep.settings)
      const vast = req.target === 'vast'
      let keys: Record<QuantKeyName, string | null> | null = null
      if (vast) {
        // The cap the user ticked for this start must be the one mqo gets.
        const cap = req.vast?.maxTotalUsd
        if (typeof req.confirmedCapUsd !== 'number' || req.confirmedCapUsd !== cap) {
          throw new Error(`Confirm the spend cap first: up to $${cap}, plus traffic.`)
        }
        const read = this.rentalRead()
        keys = read.keys
        // The same SSH check as the dry run, with this very vast.ai key, before anything is rented.
        // A key value typed into a source path would be written to job.json and sent on: refuse it (the read used for the rental).
        this.assertNoKeyInRequest(req, Object.values(read.keys))
        await this.assertSshKeyOnVast(read.keys.VAST_API_KEY as string)
        // The tokens that go to the machine are the ones read just now, not the ones the check saw: one that appeared (or
        // came from another source) since then needs its own confirm.
        if (req.vast?.sendTokens) {
          const need = tokensSentConfirm(read.tokens)
          if (need && !confirmed.includes(need.code)) throw new Error(`Confirm first: ${need.message}`)
        }
      }
      const id = this.newJobId()
      // A local run: its device (a card is checked by its exact name before the run starts) and ComfyUI's folder.
      const device = vast ? null : await this.runDevice(req.device)
      let comfyRoot = ''
      if (!vast) {
        comfyRoot = comfyDirOf(s)
        if (!(await isComfyFolder(comfyRoot))) throw new Error(`The ComfyUI folder was not found at ${comfyRoot}. Set it on the Server page.`)
      }
      const lists: MachineLists = vast ? this.machineLists() : { ignored: [], favorites: [], error: null }
      const unlisted = this.listProblem(lists)
      if (unlisted) throw new Error(unlisted)
      if (vast) await this.assertRentalsWork()
      // Known before the run, so a later check can tell whether it asks the same account.
      const account = keys ? await vastAccountId(keys.VAST_API_KEY as string, this.d.http ?? defaultHttp) : null
      const label = vast ? newRentalLabel(id) : null
      const runDir = await this.makeRunDirWin(s, id)
      madeRunDir = runDir
      const jobJson = vast
        ? this.vastJobJson(req, prep, s, runDir, lists, label)
        : buildJobJson(
            req,
            {
              name: measureJobName(req.source),
              modelPath: prep.modelPath,
              modelNode: prep.modelNode,
              extraFiles: prep.extraFiles,
              inputFiles: prep.inputFiles,
              runDir,
              comfyRoot,
              totalRamBytes: this.totalMemory()
            },
            s.loadCustomNodes
          )
      await writeFileAtomic(win32.join(runDir, 'workflow.json'), `${JSON.stringify(prep.workflow, null, 2)}\n`)
      await writeFileAtomic(win32.join(runDir, 'job.json'), `${JSON.stringify(jobJson, null, 2)}\n`)
      const job: QuantMeasureJob = {
        id,
        kind: 'measure',
        request: structuredClone(req),
        status: 'running',
        stage: 'install',
        createdAt: this.now(),
        finishedAt: null,
        progress: null,
        error: null,
        runDir,
        captureBytes: null,
        reportId: null,
        ...(vast ? { rental: emptyRental() } : {})
      }
      a = this.newActive(job, s, prep.modelsAbs, '', null)
      a.measure = { req: job.request, vast: null, device }
      if (!vast) a.win = { proc: null, cancelled: false, abort: new AbortController() }
      if (keys) {
        a.mask = makeMasker(Object.values(keys))
        a.measure.vast = {
          keys,
          label: label as string,
          host: null,
          asked: false,
          createAnswered: false,
          created: false,
          stopSent: false,
          saves: Promise.resolve(),
          deferTimer: null,
          deferExpired: false,
          spendTimer: null,
          capped: false,
          notRetrieved: false,
          builds: new Set()
        }
      }
      if (this.disposed) throw new Error('The app is closing.')
      if (keys) {
        // The last step before the engine: from here on this machine can be found again. No record, no rental.
        await this.recordStart(a, req, account)
        if (this.disposed) {
          await this.saveRental(id, { state: 'gone', closedAt: this.now() })
          throw new Error('The app is closing.')
        }
      }
    } catch (e) {
      // A refused start: the next check reads the node packs again, so a tick is always asked for what is there now.
      this.nodePacks.clear()
      if (this.currentRental) this.unwatch(this.currentRental)
      this.currentRental = null
      await this.dropRunDirWin(madeRunDir, ['workflow.json', 'job.json'])
      this.busy = false
      throw e
    }
    this.launch(a, (x) => this.executeMeasure(x))
    return { ...(a.job as QuantMeasureJob) }
  }

  measureJobs(): QuantMeasureJob[] {
    return this.jobs_
      .filter((j): j is QuantMeasureJob => j.kind === 'measure')
      .map((j) => ({ ...j }))
      .sort((a, b) => b.createdAt - a.createdAt)
  }

  /** Deletes the calibration captures of a finished measurement of this session; report.json, job.json and logs stay. */
  async deleteCaptures(jobId: string): Promise<QuantMeasureJob> {
    const job = this.jobs_.find((j): j is QuantMeasureJob => j.kind === 'measure' && j.id === jobId)
    if (!job) throw new Error('That measurement is not known.')
    if (job.status === 'running') throw new Error('The measurement is still running.')
    const s = this.d.settings()
    const runDir = await this.ownRunDirWin(job.runDir, s)
    if (!runDir) throw new Error('This measurement has no run folder of this app.')
    const dir = win32.join(runDir, CAPTURE_DIR)
    const st = await lstat(dir).catch(() => null)
    if (st?.isSymbolicLink()) throw new Error('The captures folder is a link and was left alone.')
    if (st?.isDirectory()) {
      try {
        // rm does not follow links or junctions inside the folder: only this run's own capture files go.
        await rm(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
      } catch (e) {
        throw new Error(`The captures could not be deleted: ${(e as Error).message}`)
      }
    }
    job.captureBytes = 0
    this.emit('measureJob', { ...job })
    return { ...job }
  }

  /**
   * A run folder of this app on Windows (`<base>\quant\<id>`), reached as it is: refused when it is a WSL path of an
   * earlier version, outside the run folders, or reached through a link or junction (its real path differs). Null then.
   */
  private async ownRunDirWin(runDir: string | null, s: OwnServerSettings): Promise<string | null> {
    if (!runDir || !win32.isAbsolute(runDir) || !/^[A-Za-z]:\\/.test(runDir)) return null
    let root: string
    try {
      root = this.quantRoot(s)
    } catch {
      return null
    }
    if (!isWinRunDir(runDir, root)) return null
    try {
      const real = await realpath(runDir)
      if (win32.resolve(real).toLowerCase() !== win32.resolve(runDir).toLowerCase()) return null
    } catch {
      return null
    }
    return runDir
  }

  /** Bytes of a run's layer captures (`<run>\calibration`); 0 when there are none, null when they cannot be counted. */
  private async captureBytesWin(runDir: string): Promise<number | null> {
    const dir = win32.join(runDir, CAPTURE_DIR)
    const st = await lstat(dir).catch(() => null)
    if (!st) return 0
    if (!st.isDirectory()) return null
    try {
      return (await walkFiles(dir)).reduce((n, f) => n + f.sizeBytes, 0)
    } catch {
      return null
    }
  }

  // ---- verifying ----

  /** Quantized files this app built (a valid sidecar next to them), relative to diffusion_models, sorted. */
  async verifiableFiles(): Promise<string[]> {
    const s = this.d.settings()
    const modelsAbs = await resolveModelsWin(s)
    const diffusion = win32.join(modelsAbs, 'diffusion_models')
    let files: WalkName[]
    try {
      files = await walkFileNames(diffusion, { include: (_rel, name) => /\.safetensors$/i.test(name) })
    } catch (e) {
      throw new Error(`Could not list the diffusion models folder: ${(e as Error).message}`)
    }
    const out = new Set<string>()
    for (const f of files) {
      // eslint-disable-next-line no-control-regex
      if (/[\x00-\x1f]/.test(f.rel)) continue
      try {
        const text = await this.readLocalText(`${f.path}.recipe.json`, SIDECAR_MAX_BYTES)
        if (!('error' in parseSidecar(text))) out.add(f.rel.split('\\').join('/'))
      } catch {
        // No readable sidecar: not verifiable.
      }
    }
    return [...out].sort()
  }

  /** The checks of quant:checkVerify; `prep` is set when nothing blocks. */
  private async checkVerifyInternal(req: QuantVerifyRequest, ignoreBusy: boolean): Promise<{ check: QuantVerifyCheck; prep: VerifyPrep | null }> {
    const issues: QuantMeasureIssue[] = []
    const add = (level: QuantMeasureIssue['level'], code: string, message: string): void => {
      issues.push({ level, code, message })
    }
    const valid = !!req && typeof req === 'object'
    for (const m of validateVerifyRequest(req)) add('block', 'invalid-request', m)
    const images = valid && Array.isArray(req.seeds) ? verifyImages(req) : 0
    const extraFiles: QuantVerifyCheck['extraFiles'] = []
    let workflowWarnings: string[] = []
    let source: string | null = null
    let targetLabel: string | null = null
    const done = (prep: VerifyPrep | null): { check: QuantVerifyCheck; prep: VerifyPrep | null } => ({
      check: { issues, source, targetLabel, extraFiles, workflowWarnings, images },
      prep
    })
    if (!ignoreBusy && this.busy) add('block', 'busy', this.busyText())
    else if (this.d.lpipsBusy?.()) add('block', 'busy', LPIPS_BUSY)
    if (!valid) return done(null)

    const s = structuredClone(this.d.settings())
    let modelsAbs: string | null = null
    try {
      modelsAbs = await resolveModelsWin(s)
    } catch (e) {
      add('block', 'models-folder', (e as Error).message)
    }

    // the quantized file and its sidecar
    let facts: SidecarFacts | null = null
    let targetPath: string | null = null
    let sourceAbs: string | null = null
    if (modelsAbs && typeof req.target === 'string' && /\.safetensors$/i.test(req.target.trim())) {
      try {
        const tp = sourcePathWin(modelsAbs, 'diffusion', req.target)
        if (!(await stat(tp).catch(() => null))?.isFile()) add('block', 'target-missing', 'The quantized file was not found in the diffusion models folder.')
        else {
          targetPath = tp
          const name = baseName(req.target)
          let text: string | null = null
          try {
            text = await this.readLocalText(`${tp}.recipe.json`, SIDECAR_MAX_BYTES)
          } catch {
            text = null
          }
          if (text === null) add('block', 'no-recipe', `Only files this app built can be verified: ${name} has no recipe file.`)
          else {
            const p = parseSidecar(text)
            if ('error' in p) add('block', 'bad-recipe', `${name} cannot be verified because ${p.error}`)
            else facts = p
          }
        }
      } catch (e) {
        add('block', 'target', (e as Error).message)
      }
    }
    if (facts) {
      source = facts.source
      targetLabel = facts.label
      if (modelsAbs) {
        try {
          sourceAbs = sourcePathWin(modelsAbs, 'diffusion', facts.source)
          if (!(await stat(sourceAbs).catch(() => null))?.isFile()) {
            add('block', 'source-missing', `The original model (${facts.source}) was not found in the diffusion models folder. It is needed to compare against.`)
            sourceAbs = null
          }
        } catch (e) {
          add('block', 'source', (e as Error).message)
          sourceAbs = null
        }
      }
    }

    // workflow and the files it loads
    const wf = await this.checkWorkflow(s, req.workflowPath, req.prompts, modelsAbs, add)
    workflowWarnings = wf.workflowWarnings
    extraFiles.push(...wf.extraFiles)

    // device, memory, tools
    const { gpus, caps } = await this.deviceFacts(req.device)
    const lpips = await this.lpipsVersion()
    const facts_ = { gpus, computeCaps: caps, ownServerGpu: this.d.ownServerGpu?.() ?? null, secondServerGpu: this.d.secondServerGpu?.() ?? null, lpips }
    for (const i of deviceIssues({ device: req.device, memCapGb: req.memCapGb, benchmark: false } as never, facts_)) {
      if (i.code === 'lpips-missing') continue
      issues.push({ ...i, message: i.message.replace('Measuring on the CPU takes hours and gives no speed numbers.', 'Verifying on the CPU takes hours and gives no speed numbers.').replace('the measurement may run out of memory', 'the verification may run out of memory').replace('The measurement may run out of memory.', 'The verification may run out of memory.') })
    }
    const server = await this.comfyServerIssue(req.device, gpus)
    if (server) issues.push(server)
    if (!lpips) add('info', 'lpips-missing', 'LPIPS will be empty: install lpips on the Engine card.')

    const blocked = issues.some((i) => i.level === 'block')
    const prep: VerifyPrep | null =
      blocked || !modelsAbs || !targetPath || !sourceAbs || !facts || !wf.workflow || !wf.modelNode
        ? null
        : { settings: s, modelsAbs, targetPath, sourcePath: sourceAbs, facts, modelNode: wf.modelNode, workflow: wf.workflow, extraFiles: wf.resolved, inputFiles: wf.inputFiles, lpips: !!lpips }
    return done(prep)
  }

  async checkVerify(req: QuantVerifyRequest): Promise<QuantVerifyCheck> {
    return (await this.checkVerifyInternal(req, false)).check
  }

  /**
   * Makes the quantized file visible in the run folder under its output name, as mqo verify expects: a HARD link (same
   * file, no copy, no symlink rights needed), so it must be on the same drive as the run folder. Returns the link with
   * the file's identity. Refuses with a plain message when the drive cannot hold a hard link to it.
   */
  private async linkTarget(target: string, runDir: string, name: string): Promise<VerifyLink> {
    if (!safeLinkName(name)) throw new Error('The output name in the recipe file is not a plain file name.')
    const path = win32.join(runDir, name)
    // A model reached through a symbolic link or junction: link the file itself (a hard link to a symbolic link would be
    // a second symbolic link, not the file).
    const real = await realpath(target)
    const id = await stat(real, { bigint: true })
    if (this.disposed) throw new Error('The app is closing.')
    // Without a file id the link could not be told from another file later, so it could not be removed safely.
    if (id.ino === 0n) throw new Error('The drive of the quantized file gives files no ID, so it cannot be linked safely. Move the models folder to an NTFS drive and try again.')
    try {
      await (this.d.linkFile ?? link)(real, path)
    } catch (e) {
      const code = (e as NodeJS.ErrnoException).code ?? ''
      if (NO_HARD_LINK.has(code)) {
        throw new Error(
          `The quantized file cannot be linked into the run folder (${code}): it is on another drive than the base folder, or its drive does not support hard links. Set the base folder on the drive of the models folder and try again.`
        )
      }
      throw new Error(`The quantized file could not be linked into the run folder: ${(e as Error).message}`)
    }
    const made: VerifyLink = { path, dev: id.dev, ino: id.ino, target: real, readOnly: (Number(id.mode) & 0o200) === 0 }
    if (!(await sameFile(path, made))) {
      // The run must not use it. The name did not exist before (a link never replaces a name), so the entry there is the
      // one just made: remove it, so no stray link stays and the run folder can go. Never the target itself.
      const st = await lstat(path, { bigint: true }).catch(() => null)
      const isTarget = !!st && st.dev === id.dev && st.ino === id.ino
      if (st && !st.isDirectory() && !isTarget && win32.resolve(path).toLowerCase() !== win32.resolve(real).toLowerCase()) {
        await (this.d.unlinkFile ?? unlinkWithRetry)(path).catch(() => undefined)
      }
      throw new Error('The link in the run folder is not the quantized file, so the verification was not started.')
    }
    return made
  }

  /**
   * Removes a verification's hard link, only when it is still the very file it was made to (identity, never the name).
   * When the name holds another plain file now (mqo built the target again and replaced the name), that file is returned
   * as a leftover with its size; it stays here (Delete files removes it). A read-only quantized file stays read-only:
   * measured with Node 24 / Electron 44 (libuv 1.52.1), unlinking one name of a read-only file leaves the attribute on
   * the other names, so this only puts it back if a runtime ever clears it.
   */
  private async unlinkOwnLink(l: VerifyLink, note: (text: string) => void): Promise<LinkLeftover | null> {
    if (!(await sameFile(l.path, l))) {
      const st = await lstat(l.path, { bigint: true }).catch(() => null)
      if (!st) return null
      note(`${win32.basename(l.path)} in the run folder is not the quantized file any more, so it was left there.`)
      return st.isFile() && !st.isSymbolicLink() ? { path: l.path, bytes: Number(st.size), dev: st.dev, ino: st.ino } : null
    }
    try {
      await (this.d.unlinkFile ?? unlinkWithRetry)(l.path)
    } catch (e) {
      note(`The link ${l.path} could not be removed (${(e as Error).message}). It is a second name of the quantized file, not a copy: delete it by hand.`)
      return null
    }
    if (l.readOnly && l.target) {
      try {
        const t = await stat(l.target, { bigint: true })
        if (t.dev === l.dev && t.ino === l.ino && (Number(t.mode) & 0o200) !== 0) await chmod(l.target, 0o444)
      } catch {
        // The attribute is the user's; nothing else to do when the file cannot be read.
      }
    }
    return null
  }

  async startVerify(req: QuantVerifyRequest): Promise<QuantVerifyJob> {
    if (this.busy) throw new BusyError(this.busyText())
    if (this.d.lpipsBusy?.()) throw new BusyError(LPIPS_BUSY)
    this.busy = true
    this.verifyStarting = true
    let a: Active
    let madeRunDir: string | null = null
    let made: VerifyLink | null = null
    try {
      const { check, prep } = await this.checkVerifyInternal(req, true)
      const blocks = check.issues.filter((i) => i.level === 'block')
      if (blocks.length) throw new Error(blocks.map((i) => i.message).join(' '))
      const confirmed = Array.isArray(req.confirmed) ? req.confirmed : []
      const unconfirmed = check.issues.filter((i) => i.level === 'confirm' && !confirmed.includes(i.code))
      if (unconfirmed.length) throw new Error(`Confirm first: ${unconfirmed.map((i) => i.message).join(' ')}`)
      if (!prep) throw new Error('The verification cannot start.')
      const s = structuredClone(prep.settings)
      const device = await this.runDevice(req.device)
      const comfyRoot = comfyDirOf(s)
      if (!(await isComfyFolder(comfyRoot))) throw new Error(`The ComfyUI folder was not found at ${comfyRoot}. Set it on the Server page.`)
      const id = this.newJobId()
      const runDir = await this.makeRunDirWin(s, id)
      madeRunDir = runDir
      const jobJson = buildVerifyJobJson(
        req,
        { name: verifyJobName(req.target), modelPath: prep.sourcePath, modelNode: prep.modelNode, extraFiles: prep.extraFiles, inputFiles: prep.inputFiles, runDir, comfyRoot, lpips: prep.lpips, totalRamBytes: this.totalMemory() },
        s.loadCustomNodes
      )
      await writeFileAtomic(win32.join(runDir, 'workflow.json'), `${JSON.stringify(prep.workflow, null, 2)}\n`)
      await writeFileAtomic(win32.join(runDir, 'job.json'), `${JSON.stringify(jobJson, null, 2)}\n`)
      // The sidecar's mqo recipe as it is: its canonical hash (mqo's recipe_sha256) is what the target's header holds.
      await writeFileAtomic(win32.join(runDir, 'recipe.json'), `${JSON.stringify(prep.facts.record.mqoRecipe, null, 2)}\n`)
      made = await this.linkTarget(prep.targetPath, runDir, prep.facts.outputName)
      const job: QuantVerifyJob = {
        id,
        kind: 'verify',
        request: structuredClone(req),
        source: prep.facts.source,
        targetLabel: prep.facts.label,
        status: 'running',
        stage: 'install',
        createdAt: this.now(),
        finishedAt: null,
        progress: null,
        error: null,
        runDir,
        referenceBytes: null,
        result: null
      }
      a = this.newActive(job, s, prep.modelsAbs, '', null)
      a.verify = { req: job.request, prep, images: check.images, device, link: made }
      a.win = { proc: null, cancelled: false, abort: new AbortController() }
      if (this.disposed) throw new Error('The app is closing.')
    } catch (e) {
      // Nothing ran: the link (only if it is still the quantized file) and the files written go, then the empty folder.
      if (made) await this.unlinkOwnLink(made, () => undefined)
      await this.dropRunDirWin(madeRunDir, ['workflow.json', 'job.json', 'recipe.json'])
      this.verifyStarting = false
      this.busy = false
      throw e
    }
    this.verifyStarting = false
    this.launch(a, (x) => this.executeVerify(x))
    return { ...(a.job as QuantVerifyJob) }
  }

  // ---- verifying: stored results ----

  private verifyRoot(): string {
    if (!this.d.verifyDir) throw new Error('The verification store is not available.')
    return this.d.verifyDir
  }

  /** The folder of one stored verification; the id must be a plain id and the folder directly inside the store. */
  private verifyFolder(id: string): string {
    if (typeof id !== 'string' || !ID_RULE.test(id)) throw new Error('That verification is not known.')
    const root = resolve(this.verifyRoot())
    const dir = resolve(join(root, id))
    if (dirname(dir) !== root) throw new Error('That verification is not known.')
    return dir
  }

  private async writeJsonAtomic(path: string, data: unknown): Promise<void> {
    const tmp = `${path}.${process.pid}.tmp`
    try {
      await writeFile(tmp, `${JSON.stringify(data, null, 2)}\n`, 'utf8')
      await rename(tmp, path)
    } catch (e) {
      await rm(tmp, { force: true }).catch(() => undefined)
      throw e
    }
  }

  private static storedJob(raw: unknown, id: string): QuantVerifyJob | null {
    const j = raw as Partial<QuantVerifyJob> | null
    if (!j || typeof j !== 'object' || j.kind !== 'verify' || j.id !== id) return null
    if (typeof j.createdAt !== 'number' || !Number.isFinite(j.createdAt)) return null
    if (!j.request || typeof j.request !== 'object') return null
    if (j.status !== 'done' && j.status !== 'error' && j.status !== 'cancelled') return null
    const r = j.result as { samples?: unknown; original?: unknown; target?: unknown } | null
    if (r !== null && (typeof r !== 'object' || !Array.isArray(r.samples) || !r.original || !r.target)) return null
    return j as QuantVerifyJob
  }

  private async readStored(id: string): Promise<QuantVerifyJob | null> {
    try {
      const text = await readFile(join(this.verifyFolder(id), 'job.json'), 'utf8')
      return QuantService.storedJob(JSON.parse(text.charCodeAt(0) === 0xfeff ? text.slice(1) : text), id)
    } catch {
      return null
    }
  }

  private async findVerifyJob(id: string): Promise<QuantVerifyJob | null> {
    const live = this.jobs_.find((j): j is QuantVerifyJob => j.kind === 'verify' && j.id === id)
    if (live) return live
    return this.readStored(id)
  }

  /** Verifications of this session and the stored ones (broken ones are skipped, never deleted), newest first. */
  async verifications(): Promise<QuantVerifyJob[]> {
    const byId = new Map<string, QuantVerifyJob>()
    if (this.d.verifyDir) {
      let names: string[] = []
      try {
        names = (await readdir(this.d.verifyDir, { withFileTypes: true })).filter((e) => e.isDirectory() && ID_RULE.test(e.name)).map((e) => e.name)
      } catch {
        names = []
      }
      for (const n of names) {
        const j = await this.readStored(n)
        if (j) byId.set(n, j)
      }
    }
    for (const j of this.jobs_) if (j.kind === 'verify') byId.set(j.id, { ...j })
    return [...byId.values()].sort((a, b) => b.createdAt - a.createdAt)
  }

  /** One stored image as a data: URL. The name must be one the verification's samples name. */
  async verifyImage(jobId: string, file: string): Promise<string> {
    const dir = this.verifyFolder(jobId)
    if (typeof file !== 'string' || !/^[A-Za-z0-9._-]{1,120}\.png$/.test(file) || file.startsWith('.')) throw new Error('That is not a verification image name.')
    const job = await this.findVerifyJob(jobId)
    if (!job?.result) throw new Error('That verification has no images.')
    const names = new Set(resultImages(job.result))
    if (!names.has(file)) throw new Error('That image is not part of this verification.')
    const bytes = await readFile(join(dir, file))
    return `data:image/png;base64,${bytes.toString('base64')}`
  }

  /** Removes a stored verification (its folder in the app's data). The quantized file and the run folder stay. */
  async deleteVerification(jobId: string): Promise<void> {
    const dir = this.verifyFolder(jobId)
    const live = this.jobs_.findIndex((j) => j.kind === 'verify' && j.id === jobId)
    if (live >= 0 && this.jobs_[live].status === 'running') throw new Error('The verification is still running.')
    await rm(dir, { recursive: true, force: true })
    if (live >= 0) {
      this.jobs_.splice(live, 1)
      this.logs.delete(jobId)
    }
  }

  /**
   * Deletes the all-int8 reference file a verification left in its run folder (plain files only), and the hard link to
   * the quantized file when one is still there: only when it is that very file now (same volume and file id). A name that
   * holds anything else is deleted only when it is the file this run saw the engine write (job.engineFile). The quantized
   * file itself and the results stay.
   */
  async deleteVerifyFiles(jobId: string): Promise<QuantVerifyJob> {
    if (typeof jobId !== 'string' || !ID_RULE.test(jobId)) throw new Error('That verification is not known.')
    const job = await this.findVerifyJob(jobId)
    if (!job) throw new Error('That verification is not known.')
    if (job.status === 'running') throw new Error('The verification is still running.')
    const s = this.d.settings()
    const runDir = await this.ownRunDirWin(job.runDir, s)
    if (!runDir) throw new Error('This verification has no run folder of this app.')
    if (!job.source) throw new Error('This verification does not say which model it was made from.')
    const refName = referenceFileName(job.source)
    for (const name of [refName, `${refName}.partial`]) {
      const p = win32.join(runDir, name)
      const st = await lstat(p).catch(() => null)
      if (!st) continue
      if (st.isSymbolicLink() || !st.isFile()) {
        if (name === refName) throw new Error('The reference file is a link and was left alone.')
        continue
      }
      try {
        await (this.d.unlinkFile ?? unlinkWithRetry)(p)
      } catch (e) {
        throw new Error(`The reference file could not be deleted: ${(e as Error).message}`)
      }
    }
    let linkName: string | null = null
    try {
      const rec = JSON.parse(await this.readLocalText(win32.join(runDir, 'recipe.json'), SIDECAR_MAX_BYTES)) as { output_name?: unknown }
      if (safeLinkName(rec.output_name)) linkName = rec.output_name
    } catch {
      linkName = null
    }
    if (linkName && typeof job.request?.target === 'string') {
      try {
        const target = await realpath(sourcePathWin(await resolveModelsWin(s), 'diffusion', job.request.target))
        const id = await stat(target, { bigint: true })
        const l: VerifyLink = { path: win32.join(runDir, linkName), dev: id.dev, ino: id.ino, target, readOnly: (Number(id.mode) & 0o200) === 0 }
        const leftover = await this.unlinkOwnLink(l, () => undefined)
        // Deleted only when it is the very file this run saw the engine write (its identity is in the job). Without that it
        // can be the link of a run that crashed, and the last copy of a model the user has replaced since: it stays.
        const wrote = job.engineFile
        if (leftover && wrote) {
          const st = await lstat(leftover.path, { bigint: true })
          const same = String(st.dev) === wrote.dev && String(st.ino) === wrote.ino && st.ino !== 0n
          if (same && st.isFile() && !st.isSymbolicLink() && !(st.dev === id.dev && st.ino === id.ino) && win32.dirname(leftover.path) === runDir) {
            await (this.d.unlinkFile ?? unlinkWithRetry)(leftover.path)
            job.engineFile = null
          }
        }
      } catch {
        // The quantized file is not there to compare with: whatever has that name stays (it may be the only copy).
      }
    }
    job.referenceBytes = null
    // Keep the stored copy in step (only when the verification is stored: a run that did not finish has no folder).
    if (this.d.verifyDir) {
      try {
        const dir = this.verifyFolder(jobId)
        if ((await stat(dir)).isDirectory()) await this.writeJsonAtomic(join(dir, 'job.json'), job)
      } catch {
        // The files are gone; the stored number is only informational.
      }
    }
    // A verification of this session is announced (it also updates its history entry); a stored one is only returned.
    if (this.jobs_.some((j) => j.kind === 'verify' && j.id === jobId)) this.emit('verifyJob', { ...job })
    return { ...job }
  }

  // ---- lpips ----

  async lpipsStatus(): Promise<QuantLpipsStatus> {
    const version = await this.lpipsVersion()
    return { installed: !!version, version }
  }

  /**
   * Installs lpips into the app's own folder (lpipsDir) with the app's installer (the one the Sweep page's scores use:
   * `pip install --target`, never into ComfyUI's venv). Only on this explicit call and never while a quantize run goes;
   * no run starts while it installs. The installer's output goes to the log of 'lpips-install'. Resolves with the new
   * status; rejects with the installer's message and the last lines of its output on failure. The installer has its
   * own time limit and stops pip itself.
   */
  async installLpips(): Promise<QuantLpipsStatus> {
    if (this.busy) throw new BusyError(this.busyText())
    if (this.disposed) throw new Error('The app is closing.')
    const install = this.d.installLpips
    if (!install || !this.d.lpipsDir) throw new Error('The lpips installer is not available.')
    this.busy = true
    this.installingLpips = true
    const s = structuredClone(this.d.settings())
    const dummy: QuantJob = {
      id: LPIPS_JOB_ID,
      kind: 'quick',
      recipe: { source: '', format: 'int8_convrot', outputName: '' },
      status: 'running',
      stage: 'install',
      createdAt: this.now(),
      finishedAt: null,
      progress: null,
      error: null,
      output: null,
      runDir: null
    }
    const a = this.newActive(dummy, s, '', '', null)
    this.logs.set(LPIPS_JOB_ID, a.logLines)
    while (this.logs.size > LOGS_KEPT) {
      const oldest = this.logs.keys().next().value
      if (oldest === undefined || oldest === LPIPS_JOB_ID) break
      this.logs.delete(oldest)
    }
    this.active = a
    let release: () => void = () => undefined
    a.finished = new Promise<void>((r) => {
      release = r
    })
    try {
      let r: LpipsInstallResult
      try {
        r = await install()
      } catch (e) {
        r = { ok: false, message: (e as Error).message, missing: [], output: '' }
      }
      for (const line of r.output.split(/\r?\n/)) if (line.trim()) this.addLog(a, line)
      const tail = (): string => a.logLines.slice(-20).join('\n')
      if (!r.ok) throw new Error(`${r.message}${tail() ? `\n${tail()}` : ''}`)
      const version = await this.lpipsVersion()
      if (!version) throw new Error(`The install finished but lpips still cannot be found in the app's lpips folder.${tail() ? `\n${tail()}` : ''}`)
      return { installed: true, version }
    } finally {
      this.flushLog(a)
      this.active = null
      this.busy = false
      this.installingLpips = false
      release()
    }
  }

  // ---- reports and mixes ----

  reports(): Promise<QuantReportMeta[]> {
    return this.reportStore().list()
  }

  report(id: string): Promise<{ meta: QuantReportMeta; report: QuantReport; mixes: QuantMix[] }> {
    return this.storedReport(id)
  }

  /** A stored report, checked and normalised by the optimizer's own rules (layer names, allowed formats, numbers), so
   *  an imported report never reaches the optimizer, a recipe or a build in a shape the engine cannot use. */
  private async storedReport(id: string): Promise<{ meta: QuantReportMeta; report: QuantReport; mixes: QuantMix[] }> {
    const got = await this.reportStore().get(id)
    return { ...got, report: realOptimizer.normalizeReport(got.report) }
  }

  /** Throws the optimizer's plain message when report.json text is not a usable report. */
  private checkReportText(text: string): void {
    let raw: unknown
    try {
      raw = JSON.parse(text)
    } catch {
      throw new Error('This file is not valid JSON.')
    }
    realOptimizer.normalizeReport(raw)
  }

  saveMixes(id: string, mixes: QuantMix[]): Promise<QuantMix[]> {
    return this.reportStore().saveMixes(id, mixes)
  }

  async deleteReport(id: string): Promise<void> {
    await this.reportStore().remove(id)
    this.emit('reportsChanged')
  }

  async importReport(path?: string): Promise<QuantReportMeta | null> {
    const p = path ?? (this.d.pickOpen ? await this.d.pickOpen('report') : null)
    if (!p) return null
    const text = await this.readLocal(p, REPORT_MAX_BYTES)
    this.checkReportText(text)
    const meta = await this.reportStore().add(text, { origin: 'imported', source: null, measureJobId: null })
    this.emit('reportsChanged')
    return meta
  }

  /** Sets a report's source file after checking the file exists in diffusion_models and its sha256 equals the report's. */
  async setReportSource(reportId: string, source: string): Promise<QuantReportMeta> {
    const store = this.reportStore()
    const { meta } = await store.get(reportId)
    const s = structuredClone(this.d.settings())
    const modelsAbs = await resolveModelsWin(s)
    const diffusion = win32.join(modelsAbs, 'diffusion_models')
    const file = sourcePathWin(modelsAbs, 'diffusion', String(source ?? ''))
    const rel = relName(diffusion, file)
    if (!rel) throw new Error('The file is not inside the diffusion models folder.')
    const st = await stat(file).catch(() => null)
    if (!st?.isFile()) throw new Error('The file was not found in the diffusion models folder.')
    let sha: string
    try {
      ;({ sha } = await this.hashSource(file))
    } catch (e) {
      throw new Error(`The file could not be read for its checksum: ${(e as Error).message}`)
    }
    if (sha.toLowerCase() !== meta.modelSha256.toLowerCase()) {
      this.hashes.delete(win32.resolve(file)) // a second try reads the file again
      throw new Error('That file is not the one this report was measured on: its checksum differs.')
    }
    const next = await store.setSource(reportId, rel)
    this.emit('reportsChanged')
    return next
  }

  /** Writes a mix's mqo recipe through a save dialog; returns the path, or null if cancelled. */
  async exportRecipe(reportId: string, mixId: string): Promise<string | null> {
    const { meta, report, mixes } = await this.storedReport(reportId)
    const mix = mixes.find((m) => m.id === mixId)
    if (!mix) throw new Error('That mix is not known.')
    let stem = ''
    try {
      stem = outputStem(`${meta.modelName.replace(/\.safetensors$/i, '')}_${mix.name}`)
    } catch {
      stem = ''
    }
    if (!stem) stem = 'mix'
    const opt = this.optimizer()
    const recipe = opt.makeRecipe(report, meta.reportSha256, mix.settings, opt.computeAssignments(report, mix.settings), stem)
    const target = this.d.pickSave ? await this.d.pickSave(`${stem}.recipe.json`) : null
    if (!target) return null
    await (this.d.writeLocal ?? writeTextAtomic)(target, `${JSON.stringify(recipe, null, 2)}\n`)
    return target
  }

  // ---- cancel / dispose ----

  private cancelJob(jobId: string): AnyJob {
    const a = this.active
    if (!a || a.job.id !== jobId || a.job.status !== 'running') {
      const known = this.jobs_.find((j) => j.id === jobId)
      if (!known) throw new Error('That run is not known.')
      return { ...known }
    }
    // Once the finished file is being moved into the models folder the run completes; there is nothing left to stop.
    if (!a.moving) {
      a.cancelled = true
      void this.terminate(a)
    }
    return { ...a.job }
  }

  cancel(jobId: string): QuantJob {
    const known = this.jobs_.find((j) => j.id === jobId)
    if (known && known.kind === 'measure') throw new Error('That run is a measurement; cancel it with cancelMeasure.')
    if (known && known.kind === 'verify') throw new Error('That run is a verification; cancel it with cancelVerify.')
    return this.cancelJob(jobId) as QuantJob
  }

  cancelVerify(jobId: string): QuantVerifyJob {
    const known = this.jobs_.find((j) => j.id === jobId)
    if (known && known.kind !== 'verify') throw new Error('That run is not a verification.')
    return this.cancelJob(jobId) as QuantVerifyJob
  }

  cancelMeasure(jobId: string): QuantMeasureJob {
    const known = this.jobs_.find((j) => j.id === jobId)
    if (known && known.kind !== 'measure') throw new Error('That run is not a measurement.')
    return this.cancelJob(jobId) as QuantMeasureJob
  }

  /** Cancels the running quantize or measurement (if any) and waits until it has cleaned up. */
  async dispose(): Promise<void> {
    this.disposed = true
    // The short children that are no job's process (probe, inspect, reuse check): stopped now, waited for at the end. A
    // machine that is being destroyed on the user's click is waited for (bounded) before its helper is stopped. Pauses
    // before another look at a rental end now: its record is open, so the next start looks.
    for (const [timer, resolve] of this.pauses) {
      clearTimeout(timer)
      resolve()
    }
    this.pauses.clear()
    const side = Promise.all(
      [...this.side].map(async (x) => {
        if (x.finishFirst) await this.within(x.done, this.d.disposeWaitMs ?? 10 * 60 * 1000)
        x.state.cancelled = true
        await stopChild(x.state, this.winCtx())
        await x.done
      })
    )
    try {
      await this.disposeActive()
    } finally {
      await side
    }
  }

  private async disposeActive(): Promise<void> {
    const a = this.active
    if (!a) return
    const end = Date.now() + (this.d.disposeWaitMs ?? 10 * 60 * 1000)
    if (!a.moving) {
      a.cancelled = true
      await this.terminate(a)
    }
    const v = a.measure?.vast
    if (!v) {
      await a.finished.catch(() => undefined)
      return
    }
    // A rental is never ended by force: the engine destroys the machine after the Ctrl+C. Wait for that, bounded; then let
    // go of it: winhost and the engine go on without the app, and the record stays open for the next start.
    if (!(await this.within(a.finished, Math.max(0, end - Date.now()))) && a.job.status === 'running') {
      const job = a.job as QuantMeasureJob
      job.status = 'error'
      job.finishedAt = this.now()
      if (job.rental) job.rental.destroyed = false
      const why = this.rentalRunning(job.id)
        ? 'the app closed while the engine was still stopping the rental. The engine and its backup go on without the app, and the app checks again when it starts.'
        : 'the run had ended, and the app closed while it was still asking vast.ai whether the rented machine is gone. It checks again when it starts.'
      job.error = `${NOT_DESTROYED} ${why} Check the vast.ai console now: ${VAST_CONSOLE}`
      this.addLog(a, job.error)
      this.flushLog(a)
      this.emitJob(a)
      v.host?.letGo()
      // What was learned about the machine must be on the disk before the app is gone.
      await this.within(v.saves, 5000)
    }
  }

  /** Whether `p` settled within `ms`. */
  private within(p: Promise<unknown>, ms: number): Promise<boolean> {
    return new Promise((resolve) => {
      const timer = setTimeout(() => resolve(false), ms)
      const settled = (): void => {
        clearTimeout(timer)
        resolve(true)
      }
      p.then(settled, settled)
    })
  }

  /** Asks a rental run to stop, once. While mqo's create call is out (RULZ_RENT_ASKED, no instance line yet) it waits
   *  for the answer (at most createWaitMs): a stop then could leave a machine whose number nobody learned. The engine
   *  destroys the machine on that one Ctrl+C; there is no second one and no other way to end it. */
  private async terminateVast(a: Active, v: VastRun): Promise<void> {
    const host = v.host
    if (!host || host.hasExited() || v.stopSent) return
    if (v.asked && !v.createAnswered && !v.deferExpired) {
      if (!v.deferTimer) {
        this.addLog(a, 'Cancel: waiting for vast.ai to answer the rental request, then the machine is destroyed.')
        v.deferTimer = setTimeout(() => {
          v.deferExpired = true
          void this.terminateVast(a, v)
        }, this.d.createWaitMs ?? 120000)
      }
      return
    }
    if (v.deferTimer) clearTimeout(v.deferTimer)
    v.deferTimer = null
    v.stopSent = true
    this.rentalsChanged()
    const r = await host.requestStop().catch(() => ({ delivered: false, ended: host.hasExited() }))
    if (r.delivered || r.ended || host.hasExited()) return
    v.stopSent = false
    if (this.disposed) {
      // Nobody is left to press Cancel again: once let go, winhost keeps trying to deliver it by itself.
      this.addLog(a, 'The stop could not be delivered to the engine yet. The process host goes on trying without the app.')
      host.letGo()
    } else {
      this.addLog(a, 'The stop could not be delivered to the engine. Press Cancel again.')
      // Tells the page to make its Cancel button usable again.
      const rental = (a.job as QuantMeasureJob).rental
      if (rental) rental.stopFailed = (rental.stopFailed ?? 0) + 1
      this.emitJob(a)
    }
  }

  private async terminate(a: Active): Promise<void> {
    const v = a.measure?.vast
    if (v) return this.terminateVast(a, v)
    if (!a.win) return
    // Stop the checksum, then Ctrl+C, closing the job, ending the host (each after killMs).
    a.win.cancelled = true
    a.win.abort.abort()
    return stopChild(a.win, this.winCtx())
  }

  private emitJob(a: Active): void {
    const copy = { ...a.job, progress: a.job.progress ? { ...a.job.progress } : null }
    if ('rental' in copy && copy.rental) copy.rental = structuredClone(copy.rental)
    this.emit(a.job.kind === 'measure' ? 'measureJob' : a.job.kind === 'verify' ? 'verifyJob' : 'job', copy)
  }

  /** Right before the engine starts on this PC: the own idle server gives back the memory its last job left in use. */
  private async freeOwnServer(a: Active): Promise<void> {
    const asked = await this.d.freeOwnServer?.().catch(() => false)
    if (asked) this.addLog(a, "The app's own ComfyUI server was asked to unload its models.")
  }

  private setStage(a: Active, stage: string): void {
    ;(a.job as { stage: string }).stage = stage
    this.emitJob(a)
  }

  private addLog(a: Active, line: string): void {
    a.logLines.push(line)
    if (a.logLines.length > LOG_MAX_LINES) a.logLines.splice(0, a.logLines.length - LOG_MAX_LINES)
    a.pending.push(line)
    if (!a.logTimer) a.logTimer = setTimeout(() => this.flushLog(a), this.d.logMs ?? 250)
  }

  private flushLog(a: Active): void {
    if (a.logTimer) clearTimeout(a.logTimer)
    a.logTimer = null
    if (a.pending.length === 0) return
    // Every batch ends with a line break, so the renderer can append batches as they come.
    const text = `${a.pending.join('\n')}\n`
    a.pending = []
    const ev: QuantLogEvent = { jobId: a.job.id, text }
    this.emit('log', ev)
  }

  private onProgress(a: Active, done: number, total: number): void {
    const t = this.now()
    a.job.progress = { done, total: a.job.progress?.total || total }
    if (done >= a.job.progress.total || t - a.lastProgressAt >= (this.d.progressMs ?? 200)) {
      a.lastProgressAt = t
      this.emitJob(a)
    }
  }

  /** Checksums of source files by path; the one not used for longest goes first. In memory only, never on disk. */
  private readonly hashes = new Map<string, { id: FileIdentity; sha: string }>()

  /**
   * sha256 of a whole file, and which file that was: null when it changed (or could not be looked at) meanwhile. A file
   * read before in this session is not read again while its number, size and both times are the same. So damage on the
   * disk between two runs, which changes no time, is not seen; every write is.
   */
  private async hashSource(path: string, signal?: AbortSignal): Promise<{ sha: string; id: FileIdentity | null }> {
    const key = win32.resolve(path)
    const startedAt = Date.now()
    const before = await fileIdentity(path)
    const kept = this.hashes.get(key)
    this.hashes.delete(key)
    if (kept && before && sameIdentity(before, kept.id)) {
      this.hashes.set(key, kept)
      return { sha: kept.sha, id: before }
    }
    const sha = await (this.d.hashFile ?? sha256File)(path, signal)
    const after = await fileIdentity(path)
    const id = before && after && sameIdentity(before, after) ? after : null
    if (id) await this.keepHash(path, id, sha, startedAt)
    return { sha, id }
  }

  private async keepHash(path: string, id: FileIdentity, sha: string, readAt: number): Promise<void> {
    if (!(await this.mayKeepHash(path, id, readAt))) return
    const key = win32.resolve(path)
    this.hashes.delete(key) // a kept one was used just now, so it goes to the end
    this.hashes.set(key, { id, sha })
    for (const k of this.hashes.keys()) {
      if (this.hashes.size <= HASHES_KEPT) break
      this.hashes.delete(k)
    }
  }

  /** Whether a later write to this file is sure to show in its identity. Not on a network drive (its clock may be coarse). */
  private async mayKeepHash(path: string, id: FileIdentity, readAt: number): Promise<boolean> {
    if (id.ino === 0n || id.ctimeNs === 0n) return false
    const changedAt = Number((id.ctimeNs > id.mtimeNs ? id.ctimeNs : id.mtimeNs) / 1_000_000n)
    if (readAt - changedAt < HASH_SETTLED_MS) return false
    // A mapped drive, or a link to a share, shows it in its real path.
    const isNetwork = (p: string): boolean => /^[\\/]{2}/.test(p)
    if (isNetwork(path)) return false
    const real = await realpath(path).catch(() => null)
    return real !== null && !isNetwork(real)
  }

  /**
   * Leaves the checksum just made in the run folder for the engine, which would read the whole file again otherwise. The
   * engine compares path, size and modification time and hashes by itself when one differs. Returns the file, or null
   * when none was written (then the engine hashes as well).
   */
  private async saveSourceHash(runDir: string, source: string, sha: string, id: FileIdentity | null): Promise<string | null> {
    const text = id ? shaCacheText(source, id, sha) : null
    if (!text) return null
    const file = win32.join(runDir, SHA_CACHE_FILE)
    try {
      await writeFileAtomic(file, text)
      return file
    } catch {
      return null
    }
  }

  /** Leaves a kept checksum in the run folder of a measurement. Without one nothing is read: the engine makes its own. */
  private async handKeptHash(runDir: string, source: string): Promise<void> {
    const kept = this.hashes.get(win32.resolve(source))
    const now = kept ? await fileIdentity(source) : null
    if (kept && now && sameIdentity(now, kept.id)) await this.saveSourceHash(runDir, source, kept.sha, now)
  }

  /** Keeps the checksum the engine made in a run that began at `startedAt`, for the next build or verification. */
  private async takeEngineHash(runDir: string, source: string, startedAt: number): Promise<void> {
    const now = await fileIdentity(source)
    const text = await this.readLocalText(win32.join(runDir, SHA_CACHE_FILE), 64 * 1024).catch(() => null)
    const made = now && text ? readShaCacheText(text, source, now) : null
    if (now && made) await this.keepHash(source, now, made, startedAt)
  }

  /**
   * A quick quantize or mix build on Windows: check the engine, checksum the source (in Node), write the recipe, run
   * `mqo build` (CPU, memory guard), write the recipe file next to the result, and publish it with moveNoOverwrite.
   * A run that failed or was cancelled removes only its own partial and built files, and only once the engine's process
   * tree has ended; when Windows did not confirm that, every file stays.
   */
  private async executeWin(a: Active): Promise<void> {
    const job = a.job as QuantJob
    const { s } = a
    const insp = a.insp as QuantInspect
    const win = a.win as WinRun
    const runDir = job.runDir as string
    const ensureNotCancelled = (): void => {
      if (a.cancelled) throw new Cancelled()
    }
    let failedInMove = false
    let lost = false
    const builtPath = win32.join(runDir, `${a.stem}.safetensors`)
    try {
      // install: the bundled engine, checked in place
      const { manifest } = await this.ensureEngine()
      ensureNotCancelled()

      // hash
      this.setStage(a, 'hash')
      const source = sourcePathWin(a.modelsAbs, 'diffusion', job.recipe.source)
      let sha: string
      let hashed: FileIdentity | null
      try {
        ;({ sha, id: hashed } = await this.hashSource(source, win.abort.signal))
      } catch (e) {
        ensureNotCancelled()
        throw new Error(`The source file could not be read for its checksum: ${(e as Error).message}`)
      }
      ensureNotCancelled()
      if (a.mixPlan && sha.toLowerCase() !== a.mixPlan.modelSha256) {
        throw new Error('The source file is not the one this report was measured on: its checksum differs. Pick the right file for the report.')
      }

      // recipe
      let mqoRecipe: Record<string, unknown>
      if (a.mixPlan) mqoRecipe = a.mixPlan.recipe
      else {
        if (!isQuickFormat(job.recipe.format)) throw new Error('Choose int8_convrot, w6a8 or nvfp4.')
        mqoRecipe = buildMqoRecipe(insp, job.recipe.source, sha, job.recipe.format, a.stem)
      }
      const total = Object.keys((mqoRecipe.layers ?? {}) as Record<string, string>).length
      if (total === 0) throw new Error('No layer of this file accepts that format.')
      const recipePath = win32.join(runDir, 'recipe.json')
      await writeFileAtomic(recipePath, `${JSON.stringify(mqoRecipe, null, 2)}\n`)

      const shaCache = await this.saveSourceHash(runDir, source, sha, hashed)

      // build (CPU only: quick quantize and mix builds never use a GPU)
      this.setStage(a, 'build')
      job.progress = { done: 0, total }
      this.emitJob(a)
      await this.freeOwnServer(a)
      ensureNotCancelled()
      const spec = engineSpec(s, { helpersDir: this.helpersDir(), cwd: runDir, args: ['build', recipePath, '--model', source, '--out', builtPath], device: { kind: 'cpu' }, shaCache })
      let b: EngineOutcome
      try {
        b = await runEngine(win, this.winCtx(), spec, {
          command: 'build',
          mask: a.mask,
          isProgress: (line) => parseProgressLine(line) !== null,
          onLine: (line, stream) => {
            this.addLog(a, line)
            if (stream !== 'err') return
            const p = parseProgressLine(line)
            if (p) this.onProgress(a, p.done, total)
          }
        })
      } catch (e) {
        ensureNotCancelled()
        throw e
      }
      if (b.lost) {
        lost = true
        throw new StopUnconfirmedError()
      }
      ensureNotCancelled()
      if (b.guardFailure) throw new Error(b.guardFailure)
      if (b.code !== 0) throw new Error(engineExitMessage(b.code, b.lines, b.guardLine))
      if (!(await stat(builtPath).catch(() => null))?.isFile()) throw new Error('mqo ended without writing the quantized file.')
      job.progress = { done: total, total }
      this.emitJob(a)
      const summary = parseBuildSummary(b.stdout)

      // sidecar
      const record: QuantRecord = {
        app: 'RulZ Model Merger',
        appVersion: this.d.appVersion,
        kind: a.mixPlan ? 'mix-quantize' : 'quick-quantize',
        ...(a.mixPlan && job.mix ? { mix: job.mix } : {}),
        createdAt: new Date(this.now()).toISOString(),
        recipe: job.recipe,
        engineCommit: manifest.commit,
        sourceSha256: sha,
        mqoRecipe
      }
      await writeFileAtomic(`${builtPath}.recipe.json`, `${JSON.stringify(record, null, 2)}\n`)

      // move: never overwrites (x, x-2, ...); the recipe file goes along
      ensureNotCancelled()
      a.moving = true
      this.setStage(a, 'move')
      failedInMove = true
      const diffusionDir = win32.join(a.modelsAbs, 'diffusion_models')
      const moved = await (this.d.moveFile ?? moveWin)(builtPath, win32.join(diffusionDir, 'quantized'))
      failedInMove = false
      for (const note of [moved.sourceKept, moved.leftover, sidecarKeptNote(moved)]) if (note) this.addLog(a, note)
      let sizeBytes = summary?.bytes ?? 0
      if (!sizeBytes) sizeBytes = (await stat(moved.path).catch(() => null))?.size ?? 0
      job.output = {
        wslPath: moved.path,
        modelName: relName(diffusionDir, moved.path) ?? `quantized/${win32.basename(moved.path)}`,
        sizeBytes,
        layers: summary?.layers ?? {},
        sidecarPath: moved.sidecar
      }
      job.status = 'done'
    } catch (e) {
      if (e instanceof StopUnconfirmedError) {
        // The engine may still be running and holding these files: nothing is deleted.
        job.status = 'error'
        job.error = withNote(e.message, `The job files were kept in ${runDir} because the process may still be running. Delete that folder by hand once it has ended.`)
      } else if (e instanceof Cancelled) {
        job.status = 'cancelled'
        job.error = null
      } else {
        job.status = 'error'
        job.error = (e as Error).message
        // A move that failed or ran out of time (MoveUnfinishedError) leaves the built file in place: it is kept.
        if (failedInMove) job.error += ` The built file was kept in ${runDir}.`
      }
    }
    // Cleanup: only this run's own partial and built files (the built file stays when it could not be moved), and only
    // after the engine's process tree has ended (runEngine returned without `lost`).
    let ownRunDir = false
    try {
      ownRunDir = isWinRunDir(runDir, this.quantRoot(s))
    } catch {
      ownRunDir = false
    }
    if (job.status !== 'done' && !lost && ownRunDir) {
      const left = new Leftovers(this.d.log ?? ((t) => this.addLog(a, t)))
      const files = [`${builtPath}.partial`, ...(failedInMove ? [] : [builtPath, `${builtPath}.recipe.json`])]
      for (const f of files) await left.attempt(f, () => (this.d.unlinkFile ?? unlinkWithRetry)(f))
      const note = left.sentence()
      if (note) {
        this.addLog(a, note)
        if (job.status === 'error') job.error = withNote(job.error ?? '', note)
        else if (job.status === 'cancelled') job.error = note
      }
    }
    job.finishedAt = this.now()
    this.flushLog(a)
    try {
      await writeFileAtomic(win32.join(runDir, 'run.log'), `${a.logLines.join('\n')}\n`)
    } catch {
      // The log file is a convenience.
    }
    this.emitJob(a)
  }

  /**
   * A local measurement on Windows: check the engine, run `mqo run job.json` in the run folder (CPU or the chosen card,
   * memory guard), follow its stages, store report.json in the report store, count the captures and write run.log.
   * The run folder stays (captures are deleted on the user's click); nothing outside it is written.
   */
  private async executeMeasure(a: Active): Promise<void> {
    const job = a.job as QuantMeasureJob
    const m = a.measure as NonNullable<Active['measure']>
    if (m.vast) return this.executeMeasureVast(a, m.vast)
    const { s } = a
    const win = a.win as WinRun
    const runDir = job.runDir as string
    const ensureNotCancelled = (): void => {
      if (a.cancelled) throw new Cancelled()
    }
    let lost = false
    try {
      await this.ensureEngine()
      ensureNotCancelled()

      this.setStage(a, 'prepare')
      await this.freeOwnServer(a)
      ensureNotCancelled()
      const source = sourcePathWin(a.modelsAbs, 'diffusion', m.req.source)
      await this.handKeptHash(runDir, source)
      ensureNotCancelled()
      const spec = engineSpec(s, { helpersDir: this.helpersDir(), cwd: runDir, args: ['run', 'job.json'], device: m.device ?? { kind: 'cpu' } })
      const startedAt = Date.now()
      let r: EngineOutcome
      try {
        r = await runEngine(win, this.winCtx(), spec, {
          command: 'run',
          mask: a.mask,
          isProgress: (line) => parseMeasureLine(line) !== null,
          onLine: (line) => {
            this.addLog(a, line)
            const p = parseMeasureLine(line)
            if (!p) return
            if (job.stage !== p.stage) {
              job.progress = null
              this.setStage(a, p.stage)
            }
            this.onProgress(a, p.done, p.total)
          }
        })
      } catch (e) {
        ensureNotCancelled()
        throw e
      }
      if (r.lost) {
        lost = true
        throw new StopUnconfirmedError()
      }
      ensureNotCancelled()
      if (r.guardFailure) throw new Error(r.guardFailure)
      if (r.code !== 0) throw new Error(engineExitMessage(r.code, r.lines, r.guardLine))

      // The engine is done: from here the run only stores its report, so a cancel no longer applies (as for a move).
      a.moving = true
      await this.takeEngineHash(runDir, source, startedAt)
      const reportPath = win32.join(runDir, 'report.json')
      let text: string
      try {
        text = await this.readLocalText(reportPath, REPORT_MAX_BYTES)
      } catch (e) {
        throw new Error(`The measurement finished but its report could not be read: ${(e as Error).message} It is in ${reportPath}.`)
      }
      try {
        const meta = await this.reportStore().add(text, { origin: 'measured', source: m.req.source, measureJobId: job.id })
        job.reportId = meta.id
        this.emit('reportsChanged')
      } catch (e) {
        throw new Error(`The measurement finished but its report could not be stored: ${(e as Error).message} It is in ${reportPath}.`)
      }
      job.status = 'done'
    } catch (e) {
      if (e instanceof StopUnconfirmedError) {
        job.status = 'error'
        job.error = withNote(e.message, `The run folder ${runDir} was kept because the process may still be running.`)
      } else if (e instanceof Cancelled) {
        job.status = 'cancelled'
        job.error = null
      } else {
        job.status = 'error'
        job.error = (e as Error).message
      }
    }
    job.finishedAt = this.now()
    job.captureBytes = lost ? null : await this.captureBytesWin(runDir)
    this.flushLog(a)
    try {
      await writeFileAtomic(win32.join(runDir, 'run.log'), `${a.logLines.join('\n')}\n`)
    } catch {
      // The log file is a convenience.
    }
    this.emitJob(a)
  }

  // ---- vast run (Q5) ----

  /** Moves a vast run's stage forward only (mqo reprints the remote log tail, so old lines come again). */
  private advanceVast(a: Active, stage: string): boolean {
    const job = a.job as QuantMeasureJob
    if (VAST_STAGES.indexOf(stage) <= VAST_STAGES.indexOf(job.stage)) return false
    job.progress = null
    this.setStage(a, stage)
    return true
  }

  /** Elapsed time x rate since the instance was created (traffic not included). */
  private updateSpend(a: Active): void {
    const r = (a.job as QuantMeasureJob).rental
    if (!r || r.rentedAt === null) return
    const rate = r.rate ?? r.offer?.dph ?? null
    if (rate === null) return
    r.spentUsd = Math.round((Math.max(0, this.now() - r.rentedAt) / 3600000) * rate * 10000) / 10000
  }

  private stopVastTimers(a: Active, v: VastRun): void {
    if (v.spendTimer) clearInterval(v.spendTimer)
    if (v.deferTimer) clearTimeout(v.deferTimer)
    v.spendTimer = null
    v.deferTimer = null
    this.updateSpend(a)
  }

  /** Changes this run's rental record, one change after another. */
  private noteRental(a: Active, v: VastRun, patch: Parameters<RentalLedger['update']>[1]): void {
    v.saves = v.saves.then(async () => {
      if (!(await this.saveRental(a.job.id, patch))) this.addLog(a, `The record of this rental could not be saved. If the app closes, check the vast.ai console: ${VAST_CONSOLE}`)
    })
  }

  private onVastLine(a: Active, v: VastRun, line: string): void {
    const job = a.job as QuantMeasureJob
    const rental = job.rental as NonNullable<QuantMeasureJob['rental']>
    const p = parseMeasureLine(line)
    if (p) {
      this.advanceVast(a, p.stage)
      if (job.stage !== p.stage) return
      if (job.progress && p.done < job.progress.done) return
      this.onProgress(a, p.done, p.total)
      return
    }
    const e = parseVastLine(line)
    if (!e) return
    // Once the machine exists, the engine also prints the machine's own log: a line there must not change what is rented.
    if (v.created && (e.kind === 'offer' || e.kind === 'created' || e.kind === 'unclear' || e.kind === 'found')) return
    const builds = measureOf(a).req.build?.targets.length ?? 0
    switch (e.kind) {
      case 'offer':
        rental.offer = e.offer
        this.noteRental(a, v, { offer: { gpuName: e.offer.gpuName, dph: e.offer.dph } })
        this.emitJob(a)
        break
      case 'created':
        v.createAnswered = true
        v.created = true
        rental.instanceId = e.instanceId
        rental.label = e.label
        this.noteRental(a, v, { addInstances: [e.instanceId] })
        rental.rentedAt = this.now()
        rental.rate = rental.rate ?? rental.offer?.dph ?? null
        rental.spentUsd = 0
        if (!v.spendTimer) {
          v.spendTimer = setInterval(() => {
            this.updateSpend(a)
            this.emitJob(a)
          }, this.d.spendMs ?? 5000)
        }
        if (!this.advanceVast(a, 'upload')) this.emitJob(a)
        if (a.cancelled) void this.terminate(a)
        break
      case 'unclear':
        v.createAnswered = true
        rental.label = e.label
        this.emitJob(a)
        if (a.cancelled) void this.terminate(a)
        break
      case 'found':
        // The engine looked its label up after a request without a clear answer: now the numbers are known.
        rental.instanceId = rental.instanceId ?? e.instanceIds[0] ?? null
        rental.label = rental.label ?? v.label
        this.noteRental(a, v, { addInstances: e.instanceIds })
        this.emitJob(a)
        break
      case 'rate':
        rental.rate = e.rate
        this.updateSpend(a)
        this.emitJob(a)
        break
      case 'status':
        this.advanceVast(a, e.status === 'complete' ? 'fetch' : e.status === 'failed' ? 'destroy' : 'prepare')
        break
      case 'capped':
        v.capped = true
        this.advanceVast(a, 'destroy')
        break
      case 'notRetrieved':
        v.notRetrieved = true
        break
      case 'built':
      case 'uploaded':
      case 'buildFailed':
        if (this.advanceVast(a, 'build') && builds) this.onProgress(a, 0, builds)
        if (e.kind !== 'built' && job.stage === 'build' && builds) {
          v.builds.add(e.name)
          this.onProgress(a, Math.min(v.builds.size, builds), builds)
        }
        break
    }
  }

  /** After a rental run ended: whether its machine is gone, from vast.ai itself. Returns the note for the job's error. */
  private async confirmRental(a: Active, v: VastRun, nothingRented: boolean): Promise<string | null> {
    await v.saves
    const job = a.job as QuantMeasureJob
    const rental = job.rental as NonNullable<QuantMeasureJob['rental']>
    if (nothingRented) {
      rental.destroyed = null
      await this.saveRental(job.id, { state: 'gone', closedAt: this.now() })
      return null
    }
    this.advanceVast(a, 'destroy')
    // With the very key it rented with, also when another one is stored by now.
    await this.checkRentalsNow({ key: v.keys.VAST_API_KEY ?? undefined, own: job.id, closing: true }).catch(() => undefined)
    const entry = this.ledger?.get(job.id) ?? null
    const verdict: RentalVerdict = entry?.state === 'gone' ? { state: 'gone' } : (this.verdicts.get(job.id)?.v ?? { state: 'unknown', why: 'no-answer' })
    rental.destroyed = verdict.state === 'gone'
    rental.label = rental.label ?? v.label
    rental.instanceId = rental.instanceId ?? entry?.instances[0] ?? null
    const cost = (await this.remoteRun(job.runDir as string, v.label))?.cost
    if (typeof cost === 'number') rental.spentUsd = Math.round(cost * 10000) / 10000
    const msg = rentalText(verdict, rental.label) + (verdict.state === 'unknown' && this.checkError ? ` ${this.checkError}` : '')
    this.addLog(a, a.mask(msg))
    return verdict.state === 'gone' ? null : `${NOT_DESTROYED} ${msg}`
  }

  private async storeMeasuredReport(a: Active): Promise<string> {
    const job = a.job as QuantMeasureJob
    const req = measureOf(a).req
    let text = await this.readLocalText(win32.join(job.runDir as string, 'report.json'), REPORT_MAX_BYTES)
    // The rented machine wrote it, and it may have had the tokens.
    text = maskJsonText(text, Object.values(measureOf(a).vast?.keys ?? {}))
    // A model from a remote source has no local file yet: the user picks it later (its sha256 is checked then).
    const source = req.remoteSource ? null : req.source
    const meta = await this.reportStore().add(text, { origin: 'measured', source, measureJobId: job.id })
    this.emit('reportsChanged')
    return meta.id
  }

  /**
   * Runs `mqo run job.json` for a rental to its end. `nothingRented`: it is certain that this run has no machine: the
   * program never ran; vast.ai definitely refused; or the program ended by itself, all its output was read, and the mark
   * of the request that rents (RULZ_RENT_ASKED) is not in it. A run that vanished, or whose output is not whole, may have
   * asked.
   */
  private async runRental(a: Active, v: VastRun, spec: RentalSpec): Promise<{ code: number | null; lines: string[]; startError: string | null; nothingRented: boolean }> {
    const lines: string[] = []
    let ownWord = false
    let refused = false
    let complete = true
    let host: RentalProcess
    try {
      host = (this.d.startRental ?? startRentalProcess)(spec)
    } catch (e) {
      return { code: null, lines, startError: `The engine could not be started: ${a.mask((e as Error).message)}`, nothingRented: true }
    }
    v.host = host
    let numbered = false
    const handle = (raw: string, stream: 'out' | 'err'): void => {
      const mark = stream === 'err' ? RENT_MARK.exec(raw) : null
      // "Refused" closes the record, so it must be a line of its own, as the launcher writes it: behind other text it could
      // be anybody's. Missing it is safe (the rental then stays "not known").
      if (mark && !(mark[2] === 'REFUSED' && mark[1] !== '')) {
        if (mark[1].trim()) handle(mark[1], stream)
        // For this service only: never logged. The number is kept at once, before the engine's own line about it. An
        // answer counts only after the request.
        if (mark[2] === 'ASKED') v.asked = true
        else if (!v.asked) return
        else if (mark[2] === 'REFUSED') refused = true
        else {
          numbered = true
          this.noteRental(a, v, { addInstances: [Number(mark[3])] })
        }
        return
      }
      // Keys are hidden before a line is parsed, kept, logged or shown.
      const line = a.mask(raw.replace(/\0/g, ''))
      if (/^mqo: error: |^Traceback \(most recent call last\):/.test(line)) ownWord = true
      if (OUTPUT_LEFT_OUT.test(line)) complete = false
      lines.push(line)
      if (lines.length > 400) lines.splice(0, lines.length - 400)
      this.addLog(a, line)
      try {
        this.onVastLine(a, v, line)
      } catch (e) {
        // A listener that fails must not cut the reading of a rental's output short.
        console.error('A line of the rental run could not be handled:', a.mask((e as Error).message))
      }
    }
    const out = new LineSplitter()
    const err = new LineSplitter()
    // Attached in the same tick as the start: nothing is buffered before a listener exists.
    host.on('stdout', (text: string) => out.push(text).forEach((l) => handle(l, 'out')))
    host.on('stderr', (text: string) => err.push(text).forEach((l) => handle(l, 'err')))
    const exit = await host.done
    out.flush().forEach((l) => handle(l, 'out'))
    err.flush().forEach((l) => handle(l, 'err'))
    const startError = await host.started.then(
      () => null,
      (e: unknown) => a.mask((e as Error).message)
    )
    const code = exit.code !== null && CTRL_C_EXITS.has(exit.code) ? 130 : exit.code
    const endedItself = startError === null && complete && (OWN_EXITS.has(code) || ownWord)
    const nothingRented = host.neverStarted() || (!numbered && !v.createAnswered && (v.asked ? refused : endedItself))
    return { code, lines, startError, nothingRented }
  }

  private async executeMeasureVast(a: Active, v: VastRun): Promise<void> {
    const job = a.job as QuantMeasureJob
    const mm = measureOf(a)
    const { s } = a
    const runDir = job.runDir as string
    const rental = job.rental as NonNullable<QuantMeasureJob['rental']>
    let status: QuantMeasureJob['status'] = 'error'
    let error: string | null = null
    let nothingRented = true // until the engine is started
    this.rentalsChanged()
    try {
      await this.ensureEngine()
      if (a.cancelled) throw new Cancelled()
      this.advanceVast(a, 'rent')
      const spec = onlineSpec(s, { helpersDir: this.helpersDir(), cwd: runDir, args: ['run', 'job.json'], keys: v.keys, sshKeyFile: this.d.sshKeys?.file })
      nothingRented = false
      const r = await this.runRental(a, v, { python: spec.python, helpersDir: this.helpersDir(), target: [spec.python, ...spec.args], cwd: spec.cwd, env: spec.env })
      nothingRented = r.nothingRented
      this.stopVastTimers(a, v)
      if (a.cancelled) throw new Cancelled()
      if (r.startError) throw new Error(r.startError)
      if (r.code !== 0) throw new Error(engineExitMessage(r.code, r.lines, null))
      if (v.capped) throw new Error('The rental reached its time or spend cap and was stopped before the measurement finished.')
      a.moving = true
      try {
        job.reportId = await this.storeMeasuredReport(a)
      } catch (e) {
        throw new Error(`The measurement finished but its report could not be kept: ${(e as Error).message} It is in ${win32.join(runDir, 'report.json')}.`)
      }
      status = 'done'
    } catch (e) {
      if (e instanceof Cancelled) status = 'cancelled'
      else error = (e as Error).message
    }
    v.createAnswered = true
    // The engine has ended: from here on this service may look its machine up, and the user may destroy it.
    this.currentRental = null
    this.stopVastTimers(a, v)

    // Always: is the machine gone?
    const destroyNote = await this.confirmRental(a, v, nothingRented)

    // A failed, capped or cancelled run may still have brought report.json back (mqo copies it as soon as it exists).
    if (status !== 'done' && !job.reportId) {
      try {
        job.reportId = await this.storeMeasuredReport(a)
        const kept = 'The measured report was brought back and kept.'
        error = error ? `${error} ${kept}` : null
        this.addLog(a, kept)
      } catch {
        // No report came back.
      }
    }
    if (mm.req.build) {
      try {
        rental.uploads = mapUploads(JSON.parse(await this.readLocalText(win32.join(runDir, 'uploads.json'), SIDECAR_MAX_BYTES)), a.mask)
      } catch {
        rental.uploads = []
      }
    }
    job.captureBytes = await this.captureBytesWin(runDir)
    if (destroyNote) error = error ? `${error} ${destroyNote}` : destroyNote
    job.status = status
    job.error = error === null ? null : a.mask(error)
    job.finishedAt = this.now()
    const key = v.keys.VAST_API_KEY ?? undefined
    v.keys = {}
    this.flushLog(a)
    try {
      await writeFileAtomic(win32.join(runDir, 'run.log'), `${a.logLines.join('\n')}\n`)
    } catch {
      // The log file is a convenience.
    }
    this.emitJob(a)
    if (destroyNote && !this.disposed) void this.followUp(job.id, key)
    else this.unwatch(job.id)
  }

  /** Bytes of the all-int8 reference file in the run folder (a plain file only); null when none is there. */
  private async referenceBytes(runDir: string, refName: string): Promise<number | null> {
    const st = await lstat(win32.join(runDir, refName)).catch(() => null)
    return st && st.isFile() && st.size > 0 ? st.size : null
  }

  /** Copies the images a result names into <verifyDir>/<id>/ and writes the final job.json last (atomically). */
  private async storeVerification(final: QuantVerifyJob): Promise<void> {
    const dir = this.verifyFolder(final.id)
    const result = final.result as NonNullable<QuantVerifyJob['result']>
    await mkdir(dir, { recursive: true })
    try {
      for (const name of resultImages(result)) {
        const bytes = await (this.d.readBinary ?? ((p) => readFile(p)))(win32.join(final.runDir as string, 'verify', name))
        await writeFile(join(dir, name), bytes)
      }
      await this.writeJsonAtomic(join(dir, 'job.json'), final)
    } catch (e) {
      await rm(dir, { recursive: true, force: true }).catch(() => undefined)
      throw e
    }
  }

  /**
   * Asks the engine (engine/win/verify_reuse.py: mqo's own _up_to_date) whether `mqo verify` will use the linked file as
   * it is. true only on a clear yes; false when the file does not match its recipe; null when it could not be answered.
   */
  private async reuseCheck(s: OwnServerSettings, runDir: string, linkName: string, modelSha: string, state: ChildState): Promise<boolean | null> {
    // The run's own state: a cancel (terminate -> stopChild) stops the check, and a run cancelled before it starts nothing.
    const run = this.d.runPython ?? ((py: string, args: string[], o: PythonRunOptions) => this.hostedPython(py, args, o, state))
    try {
      const r = await run(pythonOf(s), [win32.join(this.helpersDir(), VERIFY_REUSE), runDir, linkName, modelSha, 'recipe.json'], {
        cwd: runDir,
        env: pythonEnv({ CUDA_VISIBLE_DEVICES: '-1', HF_HUB_OFFLINE: '1', RULZ_EXPECT_GPU: undefined, RULZ_EXPECT_GPU_UUID: undefined }),
        timeoutMs: 180000
      })
      if (r.lost) throw new StopUnconfirmedError()
      return r.code === 0 ? parseUpToDate(r.stdout) : null
    } catch (e) {
      if (e instanceof StopUnconfirmedError) throw e
      return null
    }
  }

  /**
   * A verification on Windows: check the engine, checksum the original (it must be the file the target was made from),
   * ask the engine whether it reuses the linked target (fail closed), run `mqo verify` (CPU or the chosen card, memory
   * guard, the app's lpips folder at the end of PYTHONPATH), map verify.json and store the images. Afterwards, once the
   * engine's process tree has ended, the hard link to the target is removed (only while it is still that very file),
   * and a run that did not finish removes mqo's `.partial` files. The quantized file and the original are only read.
   */
  private async executeVerify(a: Active): Promise<void> {
    const job = a.job as QuantVerifyJob
    const v = a.verify as NonNullable<Active['verify']>
    const { s } = a
    const win = a.win as WinRun
    const runDir = job.runDir as string
    const { facts } = v.prep
    const refName = referenceFileName(facts.source)
    const ensureNotCancelled = (): void => {
      if (a.cancelled) throw new Cancelled()
    }
    const sameName = (p: string, name: string): boolean => {
      const n = p.trim().replace(/\\/g, '/').toLowerCase()
      return n === win32.join(runDir, name).replace(/\\/g, '/').toLowerCase() || n.endsWith(`/${name.toLowerCase()}`) || n === name.toLowerCase()
    }
    let rebuilt = false
    let lost = false
    try {
      await this.ensureEngine()
      ensureNotCancelled()

      this.setStage(a, 'prepare')
      // The original must be the file the target was made from (the sidecar holds its checksum).
      let sha: string
      let hashed: FileIdentity | null
      try {
        ;({ sha, id: hashed } = await this.hashSource(v.prep.sourcePath, win.abort.signal))
      } catch (e) {
        ensureNotCancelled()
        throw new Error(`The original model could not be read for its checksum: ${(e as Error).message}`)
      }
      ensureNotCancelled()
      if (sha.toLowerCase() !== facts.sourceSha256) {
        throw new Error(`The original model (${facts.source}) is not the file this one was made from: its checksum differs from the one in the recipe file.`)
      }
      await this.saveSourceHash(runDir, v.prep.sourcePath, sha, hashed)
      // mqo's own check, so a target that does not match its recipe is found before anything is built.
      const upToDate = await this.reuseCheck(s, runDir, facts.outputName, sha.toLowerCase(), win)
      ensureNotCancelled()
      if (upToDate === false) throw new Error(MISMATCH_MESSAGE)
      // Fail closed: without a clear "up to date" mqo could start building the target again (minutes, GBs), so a check
      // that could not answer stops here too.
      if (upToDate !== true) {
        throw new Error('The engine could not confirm that the file matches its recipe, so nothing was rendered. Try again; if it repeats, check the engine on the Engine card.')
      }

      await this.freeOwnServer(a)
      ensureNotCancelled()
      let rendered = 0
      const spec = engineSpec(s, {
        helpersDir: this.helpersDir(),
        cwd: runDir,
        args: ['verify', 'job.json', '--recipe', 'recipe.json'],
        device: v.device,
        extraPythonPath: v.prep.lpips && this.d.lpipsDir ? this.d.lpipsDir : null
      })
      let r: EngineOutcome
      try {
        r = await runEngine(win, this.winCtx(), spec, {
          command: 'verify',
          mask: a.mask,
          isProgress: (line) => {
            const p = parseVerifyLine(line)
            return !!p && p.stage !== 'wrote'
          },
          onLine: (line) => {
            this.addLog(a, line)
            const p = parseVerifyLine(line)
            if (!p) return
            if (p.stage === 'reference') {
              if (job.stage !== 'reference') {
                job.progress = null
                this.setStage(a, 'reference')
              }
              this.onProgress(a, p.done, p.total)
            } else if (p.stage === 'render') {
              rendered++
              if (job.stage !== 'render') {
                job.progress = { done: 0, total: v.images }
                this.setStage(a, 'render')
              }
              // A line means that image has just begun, so the ones before it are done.
              this.onProgress(a, Math.min(Math.max(0, rendered - 1), v.images), v.images)
            } else if (!rebuilt && sameName(p.path, facts.outputName)) {
              // mqo wrote the target itself: it did not count the linked file as built from this recipe. It writes a
              // temp file and replaces the link's name, never the file behind it, but the run is not a verification of
              // that file.
              rebuilt = true
              a.cancelled = true
              void this.terminate(a)
            }
          }
        })
      } catch (e) {
        if (rebuilt) throw new Error(REBUILT_MESSAGE)
        ensureNotCancelled()
        throw e
      }
      if (r.lost) {
        lost = true
        throw new StopUnconfirmedError()
      }
      job.referenceBytes = await this.referenceBytes(runDir, refName)
      if (rebuilt) throw new Error(REBUILT_MESSAGE)
      ensureNotCancelled()
      if (r.guardFailure) throw new Error(r.guardFailure)
      if (r.code !== 0) throw new Error(engineExitMessage(r.code, r.lines, r.guardLine))

      // The engine is done: from here the run only stores its result, so a cancel no longer applies (as for a move).
      a.moving = true
      this.setStage(a, 'score')
      job.progress = { done: v.images, total: v.images }
      this.emitJob(a)
      const verifyJson = win32.join(runDir, 'verify.json')
      let text: string
      try {
        text = await this.readLocalText(verifyJson, SIDECAR_MAX_BYTES)
      } catch (e) {
        throw new Error(`The verification finished but verify.json could not be read: ${(e as Error).message}`)
      }
      let result: QuantVerifyResult
      try {
        result = mapVerifyJson(text, { original: 'Original', target: job.targetLabel || baseName(v.req.target) })
      } catch (e) {
        throw new Error(`The verification finished but ${(e as Error).message} It is in ${verifyJson}.`)
      }
      job.finishedAt = this.now()
      try {
        await this.storeVerification({ ...job, status: 'done', progress: null, error: null, result })
      } catch (e) {
        throw new Error(`The verification finished but its results could not be stored: ${(e as Error).message} They are in ${verifyJson}.`)
      }
      job.result = result
      job.status = 'done'
    } catch (e) {
      if (e instanceof StopUnconfirmedError) {
        lost = true // also from the reuse check: its process may still read the link
        job.status = 'error'
        job.error = withNote(e.message, `The run folder ${runDir} was kept, with the link to the quantized file, because the process may still be running. Delete that folder by hand once it has ended.`)
      } else if (e instanceof Cancelled) {
        job.status = 'cancelled'
        job.error = null
      } else {
        job.status = 'error'
        job.error = (e as Error).message
      }
    }
    // Only once the engine's process tree has ended (runEngine returned without `lost`): nothing may still read the link.
    if (!lost) {
      if (job.referenceBytes === null) job.referenceBytes = await this.referenceBytes(runDir, refName)
      const notes: string[] = []
      const leftover = v.link ? await this.unlinkOwnLink(v.link, (t) => notes.push(t)) : null
      if (leftover) {
        job.engineFile = { dev: String(leftover.dev), ino: String(leftover.ino) }
        notes.push(leftoverNote(leftover))
        if (job.status !== 'done') job.error = withNote(job.error ?? '', leftoverNote(leftover)).trim()
      }
      // A run that did not finish: only mqo's unfinished `.partial` files (a finished reference file stays for re-use).
      if (job.status !== 'done') {
        for (const name of [facts.outputName, refName]) {
          const p = win32.join(runDir, `${name}.partial`)
          const st = await lstat(p).catch(() => null)
          if (!st?.isFile()) continue
          try {
            await (this.d.unlinkFile ?? unlinkWithRetry)(p)
          } catch (e) {
            notes.push(`Could not remove the partial file ${p}: ${(e as Error).message}`)
          }
        }
      }
      for (const n of notes) this.addLog(a, n)
    }
    if (job.finishedAt === null) job.finishedAt = this.now()
    job.progress = job.status === 'done' ? null : job.progress
    this.flushLog(a)
    try {
      await writeFileAtomic(win32.join(runDir, 'run.log'), `${a.logLines.join('\n')}\n`)
    } catch {
      // The log file is a convenience.
    }
    this.emitJob(a)
  }
}
