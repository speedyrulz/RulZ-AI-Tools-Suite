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
// card the ComfyUI server on port 8188 uses). Only the vast.ai code still uses the WSL path (the `wsl` dependency, the
// bash builders); rentals are refused in this release (QUANT_VAST_UNAVAILABLE).
import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { execFile } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { chmod, link, lstat, mkdir, readdir, readFile, realpath, rename, rm, stat, writeFile } from 'node:fs/promises'
import { totalmem } from 'node:os'
import { dirname, join, resolve, win32 } from 'node:path'
import { StringDecoder } from 'node:string_decoder'
import type { GridTemplateInfo } from '@shared/grid'
import type { LpipsInstallResult } from '@shared/scores'
import type { GpuInfo, OwnServerSettings } from '@shared/types'
import { DEFAULT_MEASURE, QUANT_KEY_NAMES, QUANT_VAST_UNAVAILABLE } from '@shared/quant'
import type {
  QuantFormat,
  QuantInspect,
  QuantJob,
  QuantKeyName,
  QuantKeySource,
  QuantKeysStatus,
  QuantRentalCheck,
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
import { resolveModelsDir, sourcePath, toUncPath } from '../merge/wslFiles'
import { stopChild, type ChildContext, type ChildState } from '../proc/childRun'
import { lpipsInstalledIn } from '../lpips/lpips'
import { BusyError } from '../queue/busy'
import { baseDirOf, comfyDirOf, pythonOf } from '../server/launch'
import { shellQuote, toWslPath, type WslOptions, type WslRunner } from '../server/wsl'
import { pythonEnv } from '../win/env'
import { Leftovers, withNote } from '../win/leftovers'
import { namePartProblem } from '../win/paths'
import { rmdirWithRetry, unlinkWithRetry, writeFileAtomic } from '../win/retry'
import { freeMemoryBytes, freeSpaceBytes } from '../win/system'
import { walkFiles } from '../win/walk'
import { readMachines } from './ignoredMachines'
import {
  addSshKeyToVast,
  vastHasSshKey,
  buildFileSizesScript,
  buildOpenRentalsScript,
  buildRentalCheckScript,
  buildSshKeyScript,
  buildVastCheckScript,
  buildVastScript,
  emptyRental,
  makeMasker,
  mapUploads,
  maskRentalFields,
  normalizeVastRequest,
  parseFileSizes,
  parseOpenRentals,
  parseRentalCheck,
  parseSshKey,
  parseVastCheck,
  parseVastLine,
  parseVastOffer,
  rentalCheckComplete,
  rentalEnv,
  maskJsonText,
  rentalVerdict,
  UPLOAD_WARN_BYTES,
  vastSourceName,
  type HttpFn
} from './vast'
import {
  baseName,
  buildCaptureSizeScript,
  buildDeleteCapturesScript,
  CAPTURE_DIR,
  buildFindFilesScript,
  buildFindInputFilesScript,
  buildJobJson,
  buildNodePacksScript,
  buildSourceCheckScript,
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
  parseCaptureSize,
  parseFoundFiles,
  parseFoundInputFiles,
  parseMeasureLine,
  parseNodePacks,
  parseSourceCheck,
  safeModelName,
  validateMeasureRequest,
  workflowFiles,
  workflowInputFiles,
  type CustomNodePackSpec,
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
  exitMessage,
  isQuickFormat,
  LineSplitter,
  outputStem,
  parseBuildSummary,
  parseInspect,
  parseProbe,
  parseProgressLine,
  quickFailure
} from './logic'
import {
  buildInstallScript,
  buildMqoScript,
  buildQuantStopScript,
  buildResolveComfyScript,
  buildRunDirScript,
  buildStatScript,
  isRunDir,
  isWinRunDir,
  manifestDigest,
  parseComfyRoot,
  parseInstall,
  parseManifest,
  parseRunDir,
  parseStat,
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
  gpuDevice,
  parseGpuUuids,
  runEngine,
  sha256File,
  verifyEngineFiles,
  VERIFY_REUSE,
  type EngineDevice,
  type EngineOutcome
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
  /**
   * WSL, only for the vast.ai rental code until it is ported (its bash builders; on Windows the app passes a runner
   * that refuses every script). Quick quantize, mix builds, local measuring and verifying, the probe, the model list,
   * the source check and the report's source check never use it.
   */
  wsl: WslRunner
  settings: () => OwnServerSettings
  appVersion: string
  /** Windows folder that holds `mqo/` and `MQO_VERSION.json`. */
  engineDir: () => string
  /** engine/win: mqo_run.py, winhost.py and ctrlc.py (default `<engineDir>\win`). */
  helpersDir?: string
  /**
   * vast.ai rentals (default false: off in this release). Off, every rental, SSH-key and dry-run entry point answers
   * QUANT_VAST_UNAVAILABLE before it reaches WSL, SSH or the vast.ai API. On, the rental code runs as it is (still on
   * the WSL layer until it is ported); its tests turn it on.
   */
  vastAvailable?: boolean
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
  toUnc?: (distro: string, absWslPath: string) => string
  /** Writes a text file of a WSL run (measuring, verifying). */
  writeText?: (uncPath: string, text: string) => Promise<void>
  /**
   * WSL runs: milliseconds between SIGINT and SIGKILL (default 10000). Windows runs: how long each step of a stop
   * waits before the next one: Ctrl+C, closing the job, ending the host (default 5000).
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
  /** Reads a Windows file as text; throws a plain Error when it is too large or unreadable. */
  readFileText?: (path: string, maxBytes: number) => Promise<string>
  /** Windows file dialogs (null = cancelled). */
  pickOpen?: (what: 'workflow' | 'report') => Promise<string | null>
  pickSave?: (defaultName: string) => Promise<string | null>
  /** Writes a Windows file (utf8). */
  writeLocal?: (path: string, text: string) => Promise<void>
  /** Reads a WSL file as text (a vast run's report). Default: through the UNC path, then `cat` in WSL. */
  readText?: (uncPath: string) => Promise<string>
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
  /** Q5: how long a cancel waits for mqo's create call to answer before it interrupts anyway. Default 120000. */
  createWaitMs?: number
  /** Q5: pause between retries of the app-start rental folder list. Default 20000. */
  openRetryMs?: number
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
const VAST_CONSOLE = 'https://cloud.vast.ai/instances/'

/** A running vast measurement: its keys (main process only), and what mqo's lines told so far. */
interface VastRun {
  opts: WslOptions
  pendingWrite: Promise<void> | null
  offerSeen: boolean
  /** The create call answered (created or unclear line) or the process ended: a SIGINT can no longer orphan a rental. */
  createAnswered: boolean
  /** mqo printed "Vast instance … created" or the "unclear" lookup line: the rental has a label this app knows. */
  createLineSeen: boolean
  /** mqo's create answer was unclear ("looking for instance labelled" / "no instance labelled … was found"). */
  unclear: boolean
  intSent: boolean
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

interface Proc {
  pid: number | null
  start: string | null
  killTimer: ReturnType<typeof setTimeout> | null
  exited: boolean
}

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
  systemdRun: boolean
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
  systemdRun: boolean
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
  measure: { req: QuantMeasureRequest; systemdRun: boolean; installDir: string; vast: VastRun | null; device: EngineDevice | null } | null
  /** Hides every line that holds a key; applied to each output line before it is kept or logged. */
  mask: (text: string) => string
  /**
   * A verification: its request, the sidecar facts, its device and the hard link to the quantized file in the run
   * folder (with the file's identity, so only that very file's link is ever removed).
   */
  verify: { req: QuantVerifyRequest; prep: VerifyPrep; installDir: string; images: number; device: EngineDevice; link: VerifyLink | null } | null
  /** A WSL run's process (measuring, verifying). */
  proc: Proc | null
  /** A Windows run (quick quantize, mix build): its engine process and the stop of its checksum. */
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
const withoutDestroyNote = (e: string | null): string | null => {
  if (!e) return e
  const i = e.indexOf(NOT_DESTROYED)
  return i < 0 ? e : e.slice(0, i).trim() || null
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

  /**
   * A verification is starting or running: it reads the app's lpips folder, so the app's lpips installer must not replace
   * that folder now (LpipsService's isBusy in index.ts). This service's own lpips install is not counted.
   */
  usesLpipsFolder(): boolean {
    return this.busy && !this.installingLpips && (this.verifyStarting || this.active?.job.kind === 'verify')
  }

  /** Throws QUANT_VAST_UNAVAILABLE while rentals are off (deps.vastAvailable). */
  private refuseVast(): void {
    if (!this.d.vastAvailable) throw new Error(QUANT_VAST_UNAVAILABLE)
  }

  private busyText(): string {
    return this.installingLpips
      ? 'lpips is being installed. Wait for it to finish.'
      : 'A quantize, measuring or verifying run is already going. Wait for it or cancel it first.'
  }

  private now(): number {
    return (this.d.now ?? Date.now)()
  }

  private unc(distro: string, p: string): string {
    return (this.d.toUnc ?? toUncPath)(distro, p)
  }

  private writeText(distro: string, absWslPath: string, text: string): Promise<void> {
    const unc = this.unc(distro, absWslPath)
    return (this.d.writeText ?? ((p, t) => writeFile(p, t, 'utf8')))(unc, text)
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

  /** One in-flight install per distro. */
  private installing = new Map<string, Promise<{ dir: string; manifest: EngineManifest }>>()

  /** Installs the bundled engine in WSL when it is missing or differs; returns the absolute install folder. Calls for
   *  the same distro that overlap (the page probes and inspects at once) share one install, so two copies never replace
   *  each other; another distro gets its own. */
  private ensureInstalled(distro: string): Promise<{ dir: string; manifest: EngineManifest }> {
    let p = this.installing.get(distro)
    if (!p) {
      const mine: Promise<{ dir: string; manifest: EngineManifest }> = this.installOnce(distro).finally(() => {
        if (this.installing.get(distro) === mine) this.installing.delete(distro)
      })
      p = mine
      this.installing.set(distro, p)
    }
    return p
  }

  private async installOnce(distro: string): Promise<{ dir: string; manifest: EngineManifest }> {
    const manifest = this.manifest()
    const src = toWslPath(join(this.d.engineDir(), 'mqo'))
    const r = await this.d.wsl.run(distro, buildInstallScript(manifest, src), { timeoutMs: 180000 })
    const parsed = parseInstall(r.stdout)
    if ('error' in parsed) throw new Error(parsed.error)
    if (r.code !== 0) throw new Error(`The engine install failed: ${r.stderr.trim() || 'WSL did not answer'}`)
    return { dir: parsed.dir, manifest }
  }

  /** The installed engine folder in WSL (the one that holds `mqo/`), installing the bundled copy first when needed. Used by
   *  the sweep scorer, which imports the engine's image metrics. */
  async engineInstallDir(distro: string): Promise<string> {
    return (await this.ensureInstalled(distro)).dir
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
  private readonly side = new Set<{ state: ChildState; done: Promise<void> }>()

  /** Runs `work` (one process with `state`) tracked; after dispose() it starts nothing (the state is cancelled first). */
  private async tracked<T>(state: ChildState, work: () => Promise<T>): Promise<T> {
    if (this.disposed) state.cancelled = true
    const p = work()
    const entry = { state, done: p.then(() => undefined, () => undefined) }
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

  /** Checks the engine, ComfyUI's Python (no GPU), the ComfyUI folder, the GPUs, free disk and free memory. Read-only. */
  async probe(): Promise<QuantProbe> {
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
    const run = this.d.runPython ?? ((py: string, args: string[], o: PythonRunOptions) => this.hostedPython(py, args, o))
    const py = await run(pythonOf(s), ['-c', WIN_PROBE_PY], {
      cwd: comfyDir ? comfy : undefined,
      env: pythonEnv({ CUDA_VISIBLE_DEVICES: '-1' }),
      timeoutMs: 100000
    }).catch((e: unknown): PythonResult => ({ code: null, stdout: '', stderr: (e as Error).message }))
    let gpus: string[] | null = null
    try {
      gpus = (await (this.d.listGpus ?? (async () => []))()).map((g) => g.name)
    } catch {
      gpus = null
    }
    let modelsAbs: string | null = null
    try {
      modelsAbs = await resolveModelsWin(s)
    } catch {
      modelsAbs = null
    }
    return parseProbe(py.stdout, {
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
    const files = await walkFiles(win32.join(modelsAbs, 'diffusion_models'), { include: (_rel, name) => /\.safetensors$/i.test(name) })
    const out = new Set<string>()
    for (const f of files) {
      // eslint-disable-next-line no-control-regex
      if (/[\x00-\x1f]/.test(f.rel)) continue
      out.add(f.rel.split('\\').join('/'))
    }
    return [...out].sort((a, b) => a.localeCompare(b, 'en', { sensitivity: 'base', numeric: true }) || (a < b ? -1 : a > b ? 1 : 0))
  }

  async inspect(name: string): Promise<QuantSourceInfo> {
    return (await this.inspectWin(name, structuredClone(this.d.settings()))).info
  }

  /**
   * The source check on Windows: the file in `<models>\diffusion_models`, its size, the free disk, and `mqo inspect
   * --json` (no GPU, at most 3 minutes). A name outside the folder throws; a missing file or a failed inspect is a
   * problem of the result.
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
    try {
      await this.ensureEngine()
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
    return { info: analyzeSource(rel, st.size, insp, error, freeBytes), insp, modelsAbs, file }
  }

  /** The source check of a measurement or verification (WSL, until they are ported). */
  private async inspectFull(
    name: string,
    s: OwnServerSettings
  ): Promise<{ info: QuantSourceInfo; insp: QuantInspect | null; modelsAbs: string; file: string }> {
    const modelsAbs = await resolveModelsDir(this.d.wsl, s.distro, s)
    const file = sourcePath(modelsAbs, 'diffusion', name)
    const rel = file.slice(`${modelsAbs.replace(/\/+$/, '')}/diffusion_models/`.length)
    const stat = parseStat((await this.d.wsl.run(s.distro, buildStatScript(file, modelsAbs), { timeoutMs: 20000 })).stdout)
    if (stat.sizeBytes === null) {
      return { info: analyzeSource(rel, null, null, 'The file was not found in the diffusion models folder.', stat.freeBytes), insp: null, modelsAbs, file }
    }
    let installDir: string
    try {
      installDir = (await this.ensureInstalled(s.distro)).dir
    } catch (e) {
      return { info: analyzeSource(rel, stat.sizeBytes, null, `The engine could not be installed in WSL: ${(e as Error).message}`, stat.freeBytes), insp: null, modelsAbs, file }
    }
    const script = buildMqoScript(s, { cwd: installDir, installDir, args: ['inspect', file, '--json'], identity: false })
    const r = await this.d.wsl.run(s.distro, script, { timeoutMs: 180000 })
    let insp: QuantInspect | null = null
    let error: string | null = null
    if (r.code === 0) {
      try {
        insp = parseInspect(r.stdout)
      } catch (e) {
        error = (e as Error).message
      }
    } else {
      error = quickFailure(r.code, r.stderr, r.stdout)
    }
    return { info: analyzeSource(rel, stat.sizeBytes, insp, error, stat.freeBytes), insp, modelsAbs, file }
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
      proc: null,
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

  private async makeRunDir(s: OwnServerSettings, id: string): Promise<string> {
    const rd = await this.d.wsl.run(s.distro, buildRunDirScript(id), { timeoutMs: 15000 })
    const runDir = parseRunDir(rd.stdout)
    if (!runDir) throw new Error(`The run folder was not made: ${/RULZ_ERR=([^\r\n]*)/.exec(rd.stdout)?.[1] ?? (rd.stderr.trim() || 'WSL did not answer')}`)
    return runDir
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
      if (!isQuickFormat(recipe.format)) throw new Error('Choose int8_convrot or nvfp4.')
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

  /** What a local run needs from this PC besides the files: no systemd-run any more (the memory cap goes to the engine's guard). */
  private async envFacts(): Promise<{ systemdRun: boolean; lpips: string | null }> {
    return { systemdRun: false, lpips: await this.lpipsVersion() }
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

  /** The device a local run uses: the CPU, or the chosen card with the exact name the engine must report (fails closed). */
  private async runDevice(device: { kind?: string; index?: number } | null | undefined): Promise<EngineDevice> {
    if (device?.kind !== 'gpu') return { kind: 'cpu' }
    let gpus: GpuInfo[] = []
    try {
      gpus = await (this.d.listGpus ?? (async () => []))()
    } catch {
      gpus = []
    }
    let uuids: Record<number, string> = {}
    try {
      uuids = await (this.d.gpuUuids ?? defaultGpuUuids)()
    } catch {
      uuids = {}
    }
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
    remoteSources: Record<string, string> | null = null,
    /** A local run: the files are looked up on Windows. A rental (still on the WSL layer) looks them up in WSL. */
    win = false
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
        const badName = found.files.find((f) => !safeModelName(f.name))
        const clashes = nameClashes(found.files)
        if (badName) add('block', 'file-name', `The workflow names a model file ("${badName.name}") that is not inside the models folder.`)
        else if (clashes.length) add('block', 'name-clash', `The workflow loads two different files named ${clashes.join(', ')}. Give them different names.`)
        else {
          const wanted = found.files.map((f) => f.candidates)
          const locations = !found.files.length || !modelsAbs
            ? new Map<number, string>()
            : win
              ? await this.findModelFilesWin(modelsAbs, wanted)
              : parseFoundFiles((await this.d.wsl.run(s.distro, buildFindFilesScript(modelsAbs, wanted), { timeoutMs: 30000 })).stdout)
          found.files.forEach((f: WorkflowFile, i) => {
            const at = locations.get(i)
            const remote = remoteSources?.[`${f.comfyFolder}/${f.name}`]
            extraFiles.push({ comfyFolder: f.comfyFolder, name: f.name, found: !!at })
            if (remote && remote !== 'local') resolved.push({ comfy_folder: f.comfyFolder, name: baseName(f.name), source: remote })
            else if (at) resolved.push({ comfy_folder: f.comfyFolder, name: baseName(f.name), source: at })
            else add('block', 'file-missing', `The workflow loads ${f.name} (${f.comfyFolder}), which was not found in the models folder.`)
          })
          workflow = flattenLoaderNames(pruned, found.files)
          const inputs = workflowInputFiles(pruned as never)
          const badInput = inputs.find((f) => !safeModelName(f.relativePath) || /[\x00-\x1f]/.test(f.relativePath))
          if (badInput) add('block', 'input-name', `The workflow names an input file ("${badInput.relativePath}") that is not inside a ComfyUI folder.`)
          else if (inputs.length && win) {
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
          } else if (inputs.length) {
            const root = parseComfyRoot((await this.d.wsl.run(s.distro, buildResolveComfyScript(s), { timeoutMs: 15000 })).stdout)
            if (!root) throw new Error('The ComfyUI folder was not found.')
            const paths = inputs.map((f) => {
              const base = `${root.replace(/\/+$/, '')}/${f.folder}`
              return { base, path: `${base}/${f.relativePath.replace(/\\/g, '/')}` }
            })
            const locations = parseFoundInputFiles((await this.d.wsl.run(s.distro, buildFindInputFilesScript(paths), { timeoutMs: 30000 })).stdout)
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
    let gpus: GpuInfo[] = []
    let caps: Record<number, number> = {}
    if (device?.kind === 'gpu') {
      try {
        gpus = await (this.d.listGpus ?? (async () => []))()
      } catch {
        gpus = []
      }
      try {
        caps = (await this.d.computeCaps?.()) ?? {}
      } catch {
        caps = {}
      }
    }
    return { gpus, caps }
  }

  /** The checks of quant:checkMeasure; `prep` is set when nothing blocks. */
  private async checkInternal(req: QuantMeasureRequest, ignoreBusy: boolean): Promise<{ check: QuantMeasureCheck; prep: MeasurePrep | null }> {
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
      // No rental is checked, planned or started in this release; the vast checks stay for a later one.
      if (!this.d.vastAvailable) {
        add('block', 'vast-unavailable', QUANT_VAST_UNAVAILABLE)
        return { check: { issues, extraFiles, workflowWarnings, runs }, prep: null }
      }
      return this.checkVast(req, issues, add, runs, problems.length > 0)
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
    const wf = await this.checkWorkflow(s, req.workflowPath, req.prompts, modelsAbs, add, null, true)
    workflowWarnings = wf.workflowWarnings
    extraFiles.push(...wf.extraFiles)
    const { workflow, modelNode, resolved } = wf

    // device, memory, tools
    const { gpus, caps } = await this.deviceFacts(req.device)
    const env = await this.envFacts()
    for (const i of deviceIssues(req, { gpus, computeCaps: caps, ownServerGpu: this.d.ownServerGpu?.() ?? null, lpips: env.lpips })) {
      issues.push(i)
    }
    const server = await this.comfyServerIssue(req.device, gpus)
    if (server) issues.push(server)

    const blocked = issues.some((i) => i.level === 'block')
    const prep: MeasurePrep | null =
      blocked || !modelsAbs || !modelPath || !workflow || !modelNode
        ? null
        : { settings: s, modelsAbs, modelPath, modelNode, workflow, extraFiles: resolved, inputFiles: wf.inputFiles, systemdRun: env.systemdRun }
    return { check: { issues, extraFiles, workflowWarnings, runs }, prep }
  }

  async checkMeasure(req: QuantMeasureRequest): Promise<QuantMeasureCheck> {
    return (await this.checkInternal(normalized(req), false)).check
  }

  // ---- vast.ai (Q5) ----
  //
  // Issue codes of a vast check (quant:checkMeasure with target "vast"):
  //   block  invalid-request, busy, model-source-missing (neither remoteSource nor local source given), source, workflow,
  //          file-name, name-clash, file-missing (as for a local run; extra files with a remote source are not looked
  //          for), keys-unreadable (the key store cannot be read),
  //          vast-key-missing, ssh-key-missing (the app SSH key is not made), ssh-missing (ssh, scp, ssh-agent or
  //          ssh-add missing in WSL), python-requests (requests missing in the ComfyUI venv), hf-hub-missing
  //          (huggingface_hub missing while a bucket is used), hf-token-missing (builds upload with it), node-missing
  //          (workflow uses a node not installed locally), pack-problem (a node pack cannot be sent), packs-too-large
  //          (node packs exceed 800 MB), node-packs-failed (custom node pack check failed),
  //          source-not-found (an hf: or civitai: source does not exist), source-denied (it exists but cannot be
  //          downloaded), source-invalid (mqo cannot read the source text)
  //   confirm  vast-tokens-sent:hf=<source>,civitai=<source> (HF_TOKEN / CIVITAI_TOKEN go to the rented machine; the code names where each comes from), node-packs (custom node packs that
  //          will be uploaded and installed on the rental)
  //   info   source-unchecked (a source could not be looked up now, or WSL could not run the lookup; mqo checks it again
  //          before renting), upload-large (over 2 GiB of local files to upload; traffic is billed apart from the cap),
  //          hf-hub-old (no bucket support on this PC: mqo skips its bucket check before renting), hf-token-unset, civitai-token-unset

  private keysApi(): QuantKeysApi {
    if (!this.d.keys) throw new Error('The key store is not available.')
    return this.d.keys
  }

  /** Masker for any currently stored cloud keys (used when surfacing WSL output/errors). */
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
    if (!keys.VAST_API_KEY) throw new Error('Set the vast.ai API key first.')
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
   * Looks the sources up with `mqo check-sources` in WSL (anonymous unless `tokens`; then HF_TOKEN / CIVITAI_TOKEN go in
   * the environment only). Throws with an exit code only (no stderr) when WSL cannot answer.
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
          const { dir: installDir } = await this.ensureInstalled(s.distro)
          const env: WslOptions = tokens ? rentalEnv({ HF_TOKEN: hf, CIVITAI_TOKEN: civitai }) : {}
          const r = await this.d.wsl.run(s.distro, buildSourceCheckScript(s, { installDir, sources: todo, tokens }), { ...env, timeoutMs: 45000 })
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
    invalid: boolean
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
        const checked = await this.inspectFull(req.source, s)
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
        modelsAbs = await resolveModelsDir(this.d.wsl, s.distro, s)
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
    const localExtras = [...resolved.filter((f) => f.source.startsWith('/')), ...wf.inputFiles]
    if (localExtras.length) {
      try {
        const r = await this.d.wsl.run(s.distro, buildFileSizesScript(localExtras.map((f) => f.source)), { timeoutMs: 30000 })
        for (const n of parseFileSizes(r.stdout).values()) uploadBytes += n
      } catch {
        // Sizes are a note only.
      }
    }

    // tools in WSL
    try {
      const f = parseVastCheck((await this.d.wsl.run(s.distro, buildVastCheckScript(s), { timeoutMs: 30000 })).stdout)
      if (!f.ssh || !f.scp || !f.agent) add('block', 'ssh-missing', 'ssh, scp, ssh-agent and ssh-add are needed in WSL (sudo apt install openssh-client).')
      if (!f.sshKey) add('block', 'ssh-key-missing', 'Make the app SSH key and add it to your vast.ai account first.')
      if (!f.requests) add('block', 'python-requests', 'The Python package requests is missing in the ComfyUI venv.')
      if (usesBucket && !f.hub) add('block', 'hf-hub-missing', 'The Python package huggingface_hub is missing in the ComfyUI venv; it is needed for Hugging Face buckets.')
      else if (usesBucket && !f.hubBuckets) add('info', 'hf-hub-old', 'The huggingface_hub of this PC has no bucket support, so mqo cannot check the bucket before renting; the rented machine installs a newer one.')
    } catch (e) {
      add('block', 'ssh-missing', `WSL could not be checked: ${(e as Error).message}`)
    }

    // custom node packs used by the pruned workflow (only when prep would otherwise be non-null)
    let customNodePacks: CustomNodePackSpec[] = []
    const readyForPacks = !invalid && !issues.some((i) => i.level === 'block') && !!workflow && !!modelNode && (remoteModel || !!modelPath)
    if (readyForPacks) {
      let scratchDir: string | null = null
      try {
        const rc = await this.d.wsl.run(s.distro, buildResolveComfyScript(s), { timeoutMs: 15000 })
        const comfyRoot = parseComfyRoot(rc.stdout)
        if (!comfyRoot) throw new Error('The ComfyUI folder was not found in WSL.')
        const { dir: installDir } = await this.ensureInstalled(s.distro)
        scratchDir = await this.makeRunDir(s, `packs-${this.newJobId()}`.slice(0, 64))
        const wfWslPath = `${scratchDir}/workflow.json`
        await this.writeText(s.distro, wfWslPath, `${JSON.stringify(workflow, null, 2)}\n`)
        const r = await this.d.wsl.run(s.distro, buildNodePacksScript(s, { comfyRoot, workflowPath: wfWslPath, installDir }), { timeoutMs: 120000 })
        // Not stderr: a custom node's own error text could hold its own API key, which no masker knows.
        if (r.code !== 0) throw new Error(`mqo node-packs stopped with exit code ${r.code ?? 'unknown'} while loading your custom nodes in WSL.`)
        const foundPacks = parseNodePacks(r.stdout)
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
        const reason = mask((e as Error).message || 'WSL did not answer.').replace(/\s+/g, ' ').trim().slice(0, 300)
        add('block', 'node-packs-failed', `Could not check custom node packs: ${reason}`)
      } finally {
        if (scratchDir && isRunDir(scratchDir)) {
          await this.d.wsl
            .run(s.distro, `rm -f -- ${shellQuote(`${scratchDir}/workflow.json`)} && rmdir -- ${shellQuote(scratchDir)} 2>/dev/null || true\n`, { timeoutMs: 10000 })
            .catch(() => undefined)
        }
      }
    }

    // hf: and civitai: sources: look every one up before renting (a typo costs a rental otherwise)
    if (!invalid) {
      const labelled: Array<{ label: string; source: string }> = []
      if (remoteModel) labelled.push({ label: 'the model', source: req.remoteSource as string })
      for (const [name, src] of Object.entries(remoteExtras)) labelled.push({ label: name, source: src })
      const remote = labelled.filter((x) => typeof x.source === 'string' && (x.source.startsWith('hf:') || x.source.startsWith('civitai:')))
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
          // Exit code only: stderr is never shown.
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
            systemdRun: false,
            uploadBytes
          }
    return { check: { issues, extraFiles: wf.extraFiles, workflowWarnings: wf.workflowWarnings, runs, uploadBytes }, prep }
  }

  /** Ignored and favorite vast.ai machine ids from one fresh read (the lists are shared with the other RulZ apps). */
  private machineLists(): MachineLists {
    if (this.d.machineLists) return this.d.machineLists()
    const r = readMachines()
    const ids = (l: Array<{ machineId: number }>): number[] => l.map((m) => m.machineId).sort((x, y) => x - y)
    return { ignored: ids(r.ignored), favorites: ids(r.favorites), error: r.error }
  }

  /** Reads the keys once and checks the app SSH key against the vast.ai key just read; returns those keys. */
  private async keysForRental(req: QuantMeasureRequest, s: OwnServerSettings): Promise<Record<QuantKeyName, string | null>> {
    let read: ReturnType<QuantService['rentalRead']> | null = null
    try {
      read = this.rentalRead()
    } catch (e) {
      if ((e as Error).message !== 'Set the vast.ai API key first.') throw e
    }
    if (!read) throw new Error(NO_KEY_OR_SSH)
    this.assertNoKeyInRequest(req, Object.values(read.keys))
    await this.assertSshKeyOnVast(read.keys.VAST_API_KEY as string, s)
    return read.keys
  }

  /** Refuses a request whose free text (a source path, a name, a prompt...) holds one of the keys in use. Never says which. */
  private assertNoKeyInRequest(req: QuantMeasureRequest, secrets: Array<string | null>): void {
    if (requestHoldsKey(req, secrets)) throw new Error(KEY_IN_REQUEST)
  }

  /** A rental that cannot log in over SSH only spends money: the app key must be on the account of this vast.ai key. */
  private async assertSshKeyOnVast(vastKey: string, s: OwnServerSettings): Promise<void> {
    const appSsh = await this.sshKey(false, s)
    if (!vastKey || !appSsh.exists || !appSsh.publicKey) throw new Error(NO_KEY_OR_SSH)
    if (!(await vastHasSshKey(appSsh.publicKey, vastKey, this.d.http ?? defaultHttp))) {
      throw new Error('The app SSH key is not on your vast.ai account yet, so a rented machine could not be reached. Add it in Settings, Cloud keys, then check the price again.')
    }
  }

  /** What `mqo run job.json --dry-run` would rent now. Rents nothing; the real start searches again (the cap binds). */
  async vastDryRun(raw: QuantMeasureRequest): Promise<QuantVastOffer> {
    this.refuseVast()
    if (!raw || typeof raw !== 'object' || raw.target !== 'vast') throw new Error('The dry run is for a measurement on vast.ai.')
    const req = normalized(raw)
    if (this.disposed) throw new Error('The app is closing.')
    const { check, prep } = await this.checkInternal(req, true)
    const blocks = check.issues.filter((i) => i.level === 'block')
    if (blocks.length) throw new Error(blocks.map((i) => i.message).join(' '))
    if (!prep) throw new Error('The measurement cannot be planned.')
    // A rental that cannot log in over SSH only spends money: the app key must be on the vast.ai account first.
    // One read of the keys serves the SSH check and the run below: the key that was checked is the key that is used.
    // The same settings snapshot serves the SSH check and the run (the distribution cannot change in between).
    const s = structuredClone(prep.settings)
    const keys = await this.keysForRental(req, s)
    const mask = makeMasker(Object.values(keys))
    const { dir: installDir } = await this.ensureInstalled(s.distro)
    const runDir = await this.makeRunDir(s, `dry-${this.newJobId()}`.slice(0, 64))
    const lists = this.machineLists()
    const jobJson = buildJobJson(
      req,
      {
        name: measureJobName(vastSourceName(req)),
        modelPath: prep.modelPath,
        modelNode: prep.modelNode,
        extraFiles: prep.extraFiles,
        inputFiles: prep.inputFiles,
        customNodePacks: prep.customNodePacks,
        runDir,
        comfyRoot: ''
      },
      s.loadCustomNodes,
      lists.ignored,
      lists.favorites
    )
    await this.writeText(s.distro, `${runDir}/workflow.json`, `${JSON.stringify(prep.workflow, null, 2)}\n`)
    await this.writeText(s.distro, `${runDir}/job.json`, `${JSON.stringify(jobJson, null, 2)}\n`)
    const r = await this.d.wsl.run(s.distro, buildVastScript(s, { cwd: runDir, installDir, dryRun: true }), { ...rentalEnv(keys), timeoutMs: 180000 })
    const stdout = mask(r.stdout)
    const stderr = mask(r.stderr)
    // The machine-list read error is not lost when the price check finds nothing: it goes into the message too.
    const listNote = lists.error ? ` ${lists.error.replace(/\.$/, '')}. This check ignored your favorite and ignored machines.` : ''
    for (const line of stdout.split(/\r?\n/)) {
      const offer = line.startsWith('Offer ') ? parseVastOffer(line) : null
      if (offer) return lists.error ? { ...offer, machineListError: lists.error } : offer
    }
    if (/No matching Vast offer/.test(stderr)) throw new Error('No vast.ai offer matches these settings now (GPU, price, memory, disk, countries). Change them or try again later.' + listNote)
    const allIgnored = /Every matching Vast offer \((\d+)\) is on a machine on your ignored list/.exec(stderr)
    if (allIgnored) throw new Error(`Every vast.ai offer that matches these settings (${allIgnored[1]}) is on a machine on your ignored list. Un-ignore a machine in Settings, Ignored vast.ai machines, or change the settings.`)
    const err = /RULZ_ERR=([^\r\n]*)/.exec(stdout)?.[1]
    throw new Error(mask(err ?? `No offer was found: ${quickFailure(r.code, stderr, stdout)}`) + listNote)
  }

  // ---- keys and the app SSH key ----

  private async sshKey(create: boolean, s: OwnServerSettings = this.d.settings()): Promise<QuantKeysStatus['sshKey']> {
    const r = await this.d.wsl.run(s.distro, buildSshKeyScript(create), { timeoutMs: 60000 })
    const k = parseSshKey(r.stdout)
    if (create && (k.error || !k.exists)) throw new Error(k.error ?? `The SSH key was not made: ${r.stderr.trim() || 'WSL did not answer'}`)
    return { exists: k.exists, publicKey: k.publicKey, fingerprint: k.fingerprint }
  }

  /** Which keys are set (never their values) and the app SSH key. While rentals are off the SSH key is not looked up
   *  (it lived in WSL) and shows as not made; the key status itself still answers. */
  async keysStatus(): Promise<QuantKeysStatus> {
    const st = this.keysApi().status()
    if (!this.d.vastAvailable) {
      st.sshKey = { exists: false, publicKey: null, fingerprint: null }
      return st
    }
    try {
      st.sshKey = await this.sshKey(false)
    } catch {
      st.sshKey = { exists: false, publicKey: null, fingerprint: null }
    }
    return st
  }

  async createSshKey(): Promise<QuantKeysStatus> {
    this.refuseVast()
    const sshKey = await this.sshKey(true)
    return { ...this.keysApi().status(), sshKey }
  }

  /** Adds the app SSH public key to the vast.ai account (on the user's click); nothing when it is listed already. */
  async addSshKeyToVast(): Promise<QuantKeysStatus> {
    this.refuseVast()
    const apiKey = this.keysApi().get('VAST_API_KEY')
    if (!apiKey) throw new Error('Set the vast.ai API key first.')
    const sshKey = await this.sshKey(false)
    if (!sshKey.exists || !sshKey.publicKey) throw new Error('Make the app SSH key first.')
    await addSshKeyToVast(sshKey.publicKey, apiKey, this.d.http ?? defaultHttp)
    return { ...this.keysApi().status(), sshKey }
  }

  // ---- rental checks ----

  /** Runs mqo's own label lookup for run folders and labels; rows per marker / label. */
  private async askRentals(q: { dirs: string[]; labels: string[]; always: boolean }, runKey?: string): Promise<ReturnType<typeof parseRentalCheck>> {
    const s = this.d.settings()
    // A run asks with the key it rented with (the stored one may have changed meanwhile).
    const key = runKey || this.rentalKeys().VAST_API_KEY
    if (!key) throw new Error('Set the vast.ai API key first.')
    // Label and error text can come from files the remote run wrote. Hide every stored key, not only the vast key
    // this call used (a changed key, or HF_TOKEN echoed in an error, must not land in the job).
    const mask = makeMasker([key, ...this.readSecrets()])
    const { dir } = await this.ensureInstalled(s.distro)
    const r = await this.d.wsl.run(s.distro, buildRentalCheckScript(s, dir, q), { ...rentalEnv({ VAST_API_KEY: key }), timeoutMs: 300000 })
    // Mask text fields after parsing. Masking the whole line first would drop a row that merely quoted a key.
    // A check that ended early (a cut-off ssh, a killed script) shows only some rows: that is not an answer.
    if (!rentalCheckComplete(r.stdout)) {
      throw new Error(mask(`vast.ai could not be asked fully (${r.stderr.trim().split(/\r?\n/).pop() || `exit code ${r.code}`}).`))
    }
    const rows = parseRentalCheck(r.stdout).map((row) => maskRentalFields(row, mask))
    if (!rows.length && r.code !== 0) throw new Error(mask(`vast.ai could not be asked: ${r.stderr.trim().split(/\r?\n/).slice(-3).join(' ') || 'WSL did not answer'}`))
    return rows
  }

  private rentalMessage(destroyed: boolean | null, label: string | null, alive: number[] | null): string {
    if (destroyed === true) return 'vast.ai lists no machine of this run any more: the rental is destroyed.'
    if (destroyed === null) return 'Nothing was rented for this run.'
    if (alive && alive.length) return `vast.ai still lists instance ${alive.join(', ')}${label ? ` (${label})` : ''}. Destroy it in the vast.ai console now: ${VAST_CONSOLE}`
    return `The destroy could not be confirmed${label ? ` for ${label}` : ''}. Check the vast.ai console now: ${VAST_CONSOLE}`
  }

  /** Asks vast.ai whether the rental of a measurement (this or an earlier session) is gone; updates the job. */
  async checkRental(jobId: string): Promise<QuantRentalCheck> {
    this.refuseVast()
    if (typeof jobId !== 'string' || !ID_RULE.test(jobId)) throw new Error('That measurement is not known.')
    let job: QuantMeasureJob | null = this.jobs_.find((j): j is QuantMeasureJob => j.kind === 'measure' && j.id === jobId) ?? null
    const own = !!job
    if (job && job.status === 'running') throw new Error('The measurement is still running; its rental is watched until it ends.')
    if (!job) job = (await this.d.historyJob?.(jobId)) ?? null
    if (!job || job.request?.target !== 'vast') throw new Error('That measurement has no rental of this app.')
    if (!job.runDir || !isRunDir(job.runDir)) {
      throw new Error(`This measurement has no run folder, so its rental cannot be checked here. Check the vast.ai console now: ${VAST_CONSOLE}`)
    }
    const rental = { ...emptyRental(), ...(job.rental ?? {}) }
    let rows: ReturnType<typeof parseRentalCheck>
    try {
      rows = await this.askRentals({ dirs: [job.runDir], labels: rental.label ? [rental.label] : [], always: true })
    } catch (e) {
      return { jobId, label: rental.label, instances: null, destroyed: rental.destroyed, message: (e as Error).message }
    }
    const v = rentalVerdict(rows, rental.instanceId !== null || rental.label !== null || rows.some((r) => r.run !== null || r.state === 'pending'))
    rental.destroyed = v.destroyed
    rental.label = rental.label ?? rows.find((r) => r.label)?.label ?? null
    rental.instanceId = rental.instanceId ?? rows.find((r) => r.instance !== null)?.instance ?? null
    const message = this.rentalMessage(v.destroyed, rental.label, v.alive)
    let error = v.destroyed === false ? withDestroyNote(job.error, `${NOT_DESTROYED} ${message}`) : withoutDestroyNote(job.error)
    if (!error && job.status === 'error') error = 'The rented machine is confirmed destroyed now.'
    const updated: QuantMeasureJob = { ...job, rental, error }
    if (own) Object.assign(job, { rental, error })
    this.emit('measureJob', structuredClone(updated))
    return { jobId, label: rental.label, instances: v.alive, destroyed: v.destroyed, message }
  }

  /**
   * App start: every run folder whose mqo marker does not say "destroyed" (and which this app has not already confirmed
   * gone) is checked through the API. A rental that is confirmed gone updates its stored history entry. One that is
   * not confirmed gone is listed in quant:measureJobs (its history entry, or a minimal job rebuilt from the folder)
   * with rental.destroyed false, so the page can show it and ask again with quant:checkRental.
   * A failed folder list is retried; it is never treated as "no open rentals".
   */
  async checkEarlierRentals(): Promise<void> {
    // Refused before anything is listed: no error job is added to History on every start.
    this.refuseVast()
    const listed = await this.listOpenRentalDirs()
    // A failed scan still checks the folders it did list (one bad folder must not hide the others), and warns.
    if (listed.failed !== null) this.warnRentalsUnchecked(listed.failed)
    const running = this.active?.job.runDir ?? null
    const dirs = listed.dirs.filter((d) => isRunDir(d) && d !== running)
    if (!dirs.length) return
    let rows: ReturnType<typeof parseRentalCheck> = []
    let failure: string | null = null
    try {
      rows = await this.askRentals({ dirs, labels: [], always: false })
    } catch (e) {
      failure = (e as Error).message
    }
    for (const dir of dirs) {
      const id = dir.split('/').pop() as string
      const mine = rows.filter((x) => x.dir === dir)
      const v = failure ? { destroyed: false, alive: null } : rentalVerdict(mine, true)
      const known = this.jobs_.find((j): j is QuantMeasureJob => j.kind === 'measure' && j.id === id) ?? null
      const stored = known ? null : ((await this.d.historyJob?.(id).catch(() => null)) ?? null)
      const label = mine.find((x) => x.label)?.label ?? null
      if (v.destroyed === true && !known && !stored) continue
      const base: QuantMeasureJob = known ?? stored ?? {
        id,
        kind: 'measure',
        request: { ...structuredClone(DEFAULT_MEASURE), source: '', workflowPath: '', device: { kind: 'cpu' }, target: 'vast', vast: null },
        status: 'error',
        stage: 'destroy',
        createdAt: this.now(),
        finishedAt: this.now(),
        progress: null,
        error: 'A vast.ai rental of an earlier session.',
        runDir: dir,
        captureBytes: null,
        reportId: null
      }
      const rental = { ...emptyRental(), ...(base.rental ?? {}) }
      rental.destroyed = v.destroyed
      rental.label = rental.label ?? label
      rental.instanceId = rental.instanceId ?? mine.find((x) => x.instance !== null)?.instance ?? null
      const job: QuantMeasureJob = { ...base, rental }
      if (v.destroyed !== true) {
        const note = failure ? `its destroy could not be checked: ${failure}` : this.rentalMessage(v.destroyed, rental.label, v.alive)
        job.error = withDestroyNote(job.error, `${NOT_DESTROYED} ${note}`)
        if (!known) this.jobs_.push(job)
      } else {
        job.error = withoutDestroyNote(job.error)
        if (!job.error && job.status === 'error') job.error = 'The rented machine is confirmed destroyed now.'
      }
      if (known) Object.assign(known, job)
      this.emit('measureJob', structuredClone(job))
    }
  }

  /** The run folders the open-rentals script listed. Retries a throw, a non-zero exit, or an empty answer with a
   *  non-zero exit. Only a zero exit is "this is the list" (an empty list included). */
  private async listOpenRentalDirs(): Promise<{ dirs: string[]; failed: string | null }> {
    const s = this.d.settings()
    const wait = this.d.openRetryMs ?? 20000
    let reason = 'WSL did not answer'
    const partial = new Set<string>()
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        const r = await this.d.wsl.run(s.distro, buildOpenRentalsScript(), { timeoutMs: 60000 })
        if (r.code === 0) return { dirs: parseOpenRentals(r.stdout), failed: null }
        for (const d of parseOpenRentals(r.stdout)) partial.add(d)
        const err = `${r.stderr}\n${r.stdout.split(/\r?\n/).filter((line) => line.startsWith('RULZ_SCANERR|')).join(' ')}`.trim().split(/\r?\n/).filter(Boolean).slice(-3).join(' ')
        reason = err || (r.code === null ? 'WSL did not answer' : `the check stopped (code ${r.code})`)
      } catch (e) {
        reason = (e as Error).message || 'WSL did not answer'
      }
      if (attempt < 3 && wait > 0) await new Promise((resolve) => setTimeout(resolve, wait))
    }
    return { dirs: [...partial], failed: reason }
  }

  /** One error job when app start could not list earlier rentals. No run folder: checkRental refuses it. */
  private warnRentalsUnchecked(detail: string): void {
    let text = 'WSL did not answer'
    try {
      text = makeMasker(this.readSecrets())(detail).slice(0, 240)
    } catch {
      text = 'WSL did not answer'
    }
    const stamp = Math.trunc(this.now())
    let id = `rental-check-${stamp}`
    if (this.jobs_.some((j) => j.id === id)) id = `rental-check-${stamp}-b`
    if (!ID_RULE.test(id)) id = `rental-check-${stamp.toString(36)}`.slice(0, 64)
    const job: QuantMeasureJob = {
      id,
      kind: 'measure',
      request: { ...structuredClone(DEFAULT_MEASURE), source: '', workflowPath: '', device: { kind: 'cpu' }, target: 'vast', vast: null },
      status: 'error',
      stage: 'destroy',
      createdAt: this.now(),
      finishedAt: this.now(),
      progress: null,
      error: `Earlier vast.ai rentals could not be checked (${text}). Check the vast.ai console now: ${VAST_CONSOLE}`,
      runDir: null,
      captureBytes: null,
      reportId: null,
      rental: { ...emptyRental(), destroyed: false }
    }
    this.jobs_.push(job)
    this.emit('measureJob', structuredClone(job))
  }

  async startMeasure(raw: QuantMeasureRequest): Promise<QuantMeasureJob> {
    if (raw && typeof raw === 'object' && raw.target === 'vast') this.refuseVast()
    if (this.busy) throw new BusyError(this.busyText())
    this.busy = true
    let a: Active
    let madeRunDir: string | null = null
    try {
      const req = normalized(raw)
      const { check, prep } = await this.checkInternal(req, true)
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
        await this.assertSshKeyOnVast(read.keys.VAST_API_KEY as string, s)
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
      const runDir = vast ? await this.makeRunDir(s, id) : await this.makeRunDirWin(s, id)
      if (!vast) madeRunDir = runDir
      const lists: MachineLists = vast ? this.machineLists() : { ignored: [], favorites: [], error: null }
      const jobJson = buildJobJson(
        req,
        {
          name: measureJobName(vast ? vastSourceName(req) : req.source),
          modelPath: prep.modelPath,
          modelNode: prep.modelNode,
          extraFiles: prep.extraFiles,
          inputFiles: prep.inputFiles,
          customNodePacks: prep.customNodePacks,
          runDir,
          comfyRoot,
          totalRamBytes: vast ? null : this.totalMemory()
        },
        s.loadCustomNodes,
        lists.ignored,
        lists.favorites
      )
      if (vast) {
        await this.writeText(s.distro, `${runDir}/workflow.json`, `${JSON.stringify(prep.workflow, null, 2)}\n`)
        await this.writeText(s.distro, `${runDir}/job.json`, `${JSON.stringify(jobJson, null, 2)}\n`)
      } else {
        await writeFileAtomic(win32.join(runDir, 'workflow.json'), `${JSON.stringify(prep.workflow, null, 2)}\n`)
        await writeFileAtomic(win32.join(runDir, 'job.json'), `${JSON.stringify(jobJson, null, 2)}\n`)
      }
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
      if (lists.error) this.addLog(a, `${lists.error}. This run ignores the ignored and favorite machine lists.`)
      a.measure = { req: job.request, systemdRun: false, installDir: '', vast: null, device }
      if (!vast) a.win = { proc: null, cancelled: false, abort: new AbortController() }
      if (keys) {
        a.mask = makeMasker(Object.values(keys))
        a.measure.vast = {
          opts: rentalEnv(keys),
          pendingWrite: null,
          offerSeen: false,
          createAnswered: false,
          createLineSeen: false,
          unclear: false,
          intSent: false,
          deferTimer: null,
          deferExpired: false,
          spendTimer: null,
          capped: false,
          notRetrieved: false,
          builds: new Set()
        }
      }
      if (this.disposed) throw new Error('The app is closing.')
    } catch (e) {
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
    if (job.rental && job.runDir && isRunDir(job.runDir)) {
      // A rental's run folder (the vast.ai code, still on the WSL layer).
      const r = await this.d.wsl.run(s.distro, buildDeleteCapturesScript(job.runDir), { timeoutMs: 300000 })
      const err = /RULZ_ERR=([^\r\n]*)/.exec(r.stdout)
      if (err) throw new Error(err[1])
      if (r.code !== 0 || !/RULZ_DELETED=1/.test(r.stdout)) throw new Error(`The captures were not deleted: ${r.stderr.trim() || 'the delete did not answer'}`)
    } else {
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

  /** A WSL file as text: through the UNC path, else `cat` in WSL. */
  private async readWslText(s: OwnServerSettings, path: string): Promise<string> {
    const unc = this.unc(s.distro, path)
    let tooLarge = false
    try {
      // Look at the size first: the whole file is never read into memory when it is over the cap.
      if (!this.d.readText && (await stat(unc)).size > SIDECAR_MAX_BYTES) {
        tooLarge = true
        throw new Error('too large')
      }
      const text = this.d.readText ? await this.d.readText(unc) : await readFile(unc, 'utf8')
      if (text.length > SIDECAR_MAX_BYTES) {
        tooLarge = true
        throw new Error('too large')
      }
      return text.charCodeAt(0) === 0xfeff ? text.slice(1) : text
    } catch {
      if (tooLarge) throw new Error(`${path} is too large.`)
      const r = await this.d.wsl.run(s.distro, `cat -- ${shellQuote(path)}\n`, { timeoutMs: 60000 })
      if (r.code !== 0) throw new Error(`${path} could not be read: ${r.stderr.trim() || `exit code ${r.code}`}`)
      if (r.stdout.length > SIDECAR_MAX_BYTES) throw new Error(`${path} is too large.`)
      return r.stdout
    }
  }

  /** Quantized files this app built (a valid sidecar next to them), relative to diffusion_models, sorted. */
  async verifiableFiles(): Promise<string[]> {
    const s = this.d.settings()
    const modelsAbs = await resolveModelsWin(s)
    const diffusion = win32.join(modelsAbs, 'diffusion_models')
    let files: Awaited<ReturnType<typeof walkFiles>>
    try {
      files = await walkFiles(diffusion, { include: (_rel, name) => /\.safetensors$/i.test(name) })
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
    const wf = await this.checkWorkflow(s, req.workflowPath, req.prompts, modelsAbs, add, null, true)
    workflowWarnings = wf.workflowWarnings
    extraFiles.push(...wf.extraFiles)

    // device, memory, tools
    const { gpus, caps } = await this.deviceFacts(req.device)
    const env = await this.envFacts()
    const facts_ = { gpus, computeCaps: caps, ownServerGpu: this.d.ownServerGpu?.() ?? null, lpips: env.lpips }
    for (const i of deviceIssues({ device: req.device, memCapGb: req.memCapGb, benchmark: false } as never, facts_)) {
      if (i.code === 'lpips-missing') continue
      issues.push({ ...i, message: i.message.replace('Measuring on the CPU takes hours and gives no speed numbers.', 'Verifying on the CPU takes hours and gives no speed numbers.').replace('the measurement may run out of memory', 'the verification may run out of memory').replace('The measurement may run out of memory.', 'The verification may run out of memory.') })
    }
    const server = await this.comfyServerIssue(req.device, gpus)
    if (server) issues.push(server)
    if (!env.lpips) add('info', 'lpips-missing', 'LPIPS will be empty: install lpips on the Engine card.')

    const blocked = issues.some((i) => i.level === 'block')
    const prep: VerifyPrep | null =
      blocked || !modelsAbs || !targetPath || !sourceAbs || !facts || !wf.workflow || !wf.modelNode
        ? null
        : { settings: s, modelsAbs, targetPath, sourcePath: sourceAbs, facts, modelNode: wf.modelNode, workflow: wf.workflow, extraFiles: wf.resolved, inputFiles: wf.inputFiles, systemdRun: false, lpips: !!env.lpips }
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
      a.verify = { req: job.request, prep, installDir: '', images: check.images, device, link: made }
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
      sha = await (this.d.hashFile ?? sha256File)(file)
    } catch (e) {
      throw new Error(`The file could not be read for its checksum: ${(e as Error).message}`)
    }
    if (sha.toLowerCase() !== meta.modelSha256.toLowerCase()) {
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
    // The short children that are no job's process (probe, inspect, reuse check): stopped now, waited for at the end.
    const side = Promise.all(
      [...this.side].map(async (x) => {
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
    if (!a.moving) {
      a.cancelled = true
      await this.terminate(a)
    }
    const v = a.measure?.vast
    if (!v) {
      await a.finished.catch(() => undefined)
      return
    }
    // One more try when WSL did not take the first stop signal.
    if (!a.moving && !v.intSent) await this.terminate(a)
    // A rental is never killed: mqo destroys the machine on SIGINT. Wait for that, bounded; then leave it running.
    let timer: ReturnType<typeof setTimeout> | null = null
    const gaveUp = await Promise.race([
      a.finished.then(
        () => false,
        () => false
      ),
      new Promise<boolean>((resolve) => {
        timer = setTimeout(() => resolve(true), this.d.disposeWaitMs ?? 10 * 60 * 1000)
      })
    ])
    if (timer) clearTimeout(timer)
    if (gaveUp && a.job.status === 'running') {
      const job = a.job as QuantMeasureJob
      job.status = 'error'
      job.finishedAt = this.now()
      if (job.rental) job.rental.destroyed = false
      job.error = `${NOT_DESTROYED} the app closed while mqo was still stopping the rental; mqo and its reaper go on in WSL. Check the vast.ai console now: ${VAST_CONSOLE}`
      this.addLog(a, job.error)
      this.flushLog(a)
      this.emitJob(a)
    }
  }

  /** SIGINT to a vast run, once. While mqo's create call is out (an offer was printed, no instance line yet) it waits
   *  for the answer (at most createWaitMs): an interrupt then could leave a machine that no label lookup finds. Never
   *  SIGKILL: mqo's handler destroys the machine. */
  private async terminateVast(a: Active, v: VastRun): Promise<void> {
    const p = a.proc
    if (!p || p.exited || p.pid === null || p.start === null || v.intSent) return
    if (v.offerSeen && !v.createAnswered && !v.deferExpired) {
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
    v.intSent = true
    let delivered = false
    try {
      const r = await this.d.wsl.run(a.s.distro, buildQuantStopScript(p.pid, 'INT', p.start), { timeoutMs: 15000 })
      // The script used to end in `true`, so a failed kill still exited 0. Only these lines mean it arrived.
      delivered = /^RULZ_SENT\r?$/m.test(r.stdout) || /^RULZ_GONE\r?$/m.test(r.stdout)
    } catch {
      delivered = false
    }
    if (!delivered && !p.exited) {
      // WSL did not answer: the stop may not have arrived. Allow another try (Cancel again); never a kill.
      v.intSent = false
      this.addLog(a, 'The stop signal could not be delivered to mqo (WSL did not answer). Press Cancel again.')
    }
    // No SIGTERM fallback: after a SIGINT mqo is almost always inside _destroy, which survives only one interruption,
    // so a second signal could cut the DELETE short. If mqo hangs, its detached reaper destroys the machine at the
    // deadline (max hours).
  }

  private async terminate(a: Active): Promise<void> {
    if (a.win) {
      // A Windows run: stop the checksum, then Ctrl+C, closing the job, ending the host (each after killMs).
      a.win.cancelled = true
      a.win.abort.abort()
      return stopChild(a.win, this.winCtx())
    }
    const v = a.measure?.vast
    if (v) return this.terminateVast(a, v)
    const p = a.proc
    if (!p || p.exited || p.pid === null || p.start === null) return
    if (p.killTimer) return
    try {
      await this.d.wsl.run(a.s.distro, buildQuantStopScript(p.pid, 'INT', p.start), { timeoutMs: 15000 })
    } catch {
      // The process may be gone already.
    }
    if (p.exited || p.killTimer) return
    const pid = p.pid
    const start = p.start
    p.killTimer = setTimeout(() => {
      if (p.exited) return
      void this.d.wsl.run(a.s.distro, buildQuantStopScript(pid, 'KILL', start), { timeoutMs: 15000 }).catch(() => undefined)
    }, this.d.killMs ?? 10000)
  }

  private emitJob(a: Active): void {
    const copy = { ...a.job, progress: a.job.progress ? { ...a.job.progress } : null }
    if ('rental' in copy && copy.rental) copy.rental = structuredClone(copy.rental)
    this.emit(a.job.kind === 'measure' ? 'measureJob' : a.job.kind === 'verify' ? 'verifyJob' : 'job', copy)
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

  /** Spawns a script, keeps its pid + start time (for cancel), logs every line and returns what it printed. */
  private runTracked(
    a: Active,
    script: string,
    onLine: (line: string, stream: 'out' | 'err') => void,
    opts?: WslOptions
  ): Promise<{ code: number | null; stdout: string; stderr: string }> {
    return new Promise((resolve) => {
      const proc: Proc = { pid: null, start: null, killTimer: null, exited: false }
      a.proc = proc
      let stdout = ''
      let stderr = ''
      let done = false
      // One decoder per stream: a multi-byte character split across two chunks stays whole.
      const outDec = new StringDecoder('utf8')
      const errDec = new StringDecoder('utf8')
      const finish = (code: number | null): void => {
        if (done) return
        done = true
        proc.exited = true
        if (proc.killTimer) clearTimeout(proc.killTimer)
        for (const l of outS.push(outDec.end())) handle(l.replace(/\0/g, ''), 'out')
        for (const l of errS.push(errDec.end())) handle(l.replace(/\0/g, ''), 'err')
        for (const l of outS.flush()) handle(l, 'out')
        for (const l of errS.flush()) handle(l, 'err')
        if (a.proc === proc) a.proc = null
        resolve({ code, stdout, stderr })
      }
      const outS = new LineSplitter()
      const errS = new LineSplitter()
      const handle = (raw: string, stream: 'out' | 'err'): void => {
        // Keys are hidden before a line is parsed, kept, logged or shown.
        const line = a.mask(raw)
        if (stream === 'out') {
          const pid = /^RULZ_PID=(\d+)$/.exec(line)
          if (pid) {
            proc.pid = Number(pid[1])
            if (a.cancelled) void this.terminate(a)
            return
          }
          const st = /^RULZ_START=(\d*)$/.exec(line)
          if (st) {
            proc.start = st[1] || null
            if (a.cancelled) void this.terminate(a)
            return
          }
          stdout += `${line}\n`
        } else stderr += `${line}\n`
        this.addLog(a, line)
        onLine(line, stream)
      }
      let child: ReturnType<WslRunner['spawn']>
      try {
        // Never detached: a detached wsl.exe delivered no output at all on this PC (2026-12-01 harness), so the app
        // could neither read RULZ_PID nor cancel. If quitting the app ends wsl.exe, mqo's guard turns SIGHUP into
        // SystemExit (destroy), and its detached reaper destroys at the deadline.
        child = opts ? this.d.wsl.spawn(a.s.distro, script, opts) : this.d.wsl.spawn(a.s.distro, script)
      } catch (e) {
        stderr = a.mask((e as Error).message)
        this.addLog(a, stderr)
        finish(null)
        return
      }
      child.stdout?.on('data', (c: Buffer | string) => {
        for (const l of outS.push(typeof c === 'string' ? c : outDec.write(c))) handle(l.replace(/\0/g, ''), 'out')
      })
      child.stderr?.on('data', (c: Buffer | string) => {
        for (const l of errS.push(typeof c === 'string' ? c : errDec.write(c))) handle(l.replace(/\0/g, ''), 'err')
      })
      child.on('error', (e) => {
        stderr += `${a.mask(e.message)}\n`
        finish(null)
      })
      child.on('close', (code) => finish(code))
    })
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
      try {
        sha = await (this.d.hashFile ?? sha256File)(source, win.abort.signal)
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
        if (!isQuickFormat(job.recipe.format)) throw new Error('Choose int8_convrot or nvfp4.')
        mqoRecipe = buildMqoRecipe(insp, job.recipe.source, sha, job.recipe.format, a.stem)
      }
      const total = Object.keys((mqoRecipe.layers ?? {}) as Record<string, string>).length
      if (total === 0) throw new Error('No layer of this file accepts that format.')
      const recipePath = win32.join(runDir, 'recipe.json')
      await writeFileAtomic(recipePath, `${JSON.stringify(mqoRecipe, null, 2)}\n`)

      // build (CPU only: quick quantize and mix builds never use a GPU)
      this.setStage(a, 'build')
      job.progress = { done: 0, total }
      this.emitJob(a)
      const spec = engineSpec(s, { helpersDir: this.helpersDir(), cwd: runDir, args: ['build', recipePath, '--model', source, '--out', builtPath], device: { kind: 'cpu' } })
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

  /** The finished report as text: through the UNC path, else `cat` in WSL. */
  private async readReport(a: Active, runDir: string): Promise<string> {
    const path = `${runDir}/report.json`
    const unc = this.unc(a.s.distro, path)
    try {
      const text = this.d.readText ? await this.d.readText(unc) : await readFile(unc, 'utf8')
      return text.charCodeAt(0) === 0xfeff ? text.slice(1) : text
    } catch {
      const r = await this.d.wsl.run(a.s.distro, `cat -- ${shellQuote(path)}\n`, { timeoutMs: 60000 })
      if (r.code !== 0) throw new Error(`report.json could not be read: ${r.stderr.trim() || `exit code ${r.code}`}`)
      return r.stdout
    }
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
      const spec = engineSpec(s, { helpersDir: this.helpersDir(), cwd: runDir, args: ['run', 'job.json'], device: m.device ?? { kind: 'cpu' } })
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
    const builds = measureOf(a).req.build?.targets.length ?? 0
    switch (e.kind) {
      case 'offer':
        v.offerSeen = true
        rental.offer = e.offer
        this.emitJob(a)
        break
      case 'created':
        v.createAnswered = true
        v.createLineSeen = true
        rental.instanceId = e.instanceId
        rental.label = e.label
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
        v.createLineSeen = true
        v.unclear = true
        rental.label = e.label
        if (!v.pendingWrite && job.runDir && /^mqo-[A-Za-z0-9._-]+$/.test(e.label)) {
          const pending = `${job.runDir}/.rulz-rental-pending`
          const script = `rm -f -- ${shellQuote(`${pending}-confirmed`)} && printf %s ${shellQuote(e.label)} > ${shellQuote(pending)}\n`
          v.pendingWrite = this.d.wsl.run(a.s.distro, script, { timeoutMs: 15000 }).then((r) => {
            if (r.code !== 0) throw new Error('Could not save the pending rental check.')
          }).catch(() => {
            this.addLog(a, `Could not save the pending rental check. Check the vast.ai console now: ${VAST_CONSOLE}`)
          })
        }
        this.emitJob(a)
        if (a.cancelled) void this.terminate(a)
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

  /** After a vast run ended: mqo's marker and the API (mqo's own label lookup) say whether the machine is gone. */
  private async confirmRental(a: Active, v: VastRun): Promise<string | null> {
    await v.pendingWrite
    const job = a.job as QuantMeasureJob
    const rental = job.rental as NonNullable<QuantMeasureJob['rental']>
    const createAttempted = rental.instanceId !== null || rental.label !== null
    if (!v.offerSeen && !createAttempted) {
      rental.destroyed = null
      return null
    }
    this.advanceVast(a, 'destroy')
    let rows: ReturnType<typeof parseRentalCheck> | null = null
    let failure: string | null = null
    try {
      rows = await this.askRentals({ dirs: [job.runDir as string], labels: rental.label ? [rental.label] : [], always: true }, v.opts.env?.VAST_API_KEY)
    } catch (e) {
      failure = (e as Error).message
    }
    const verdict = rows ? rentalVerdict(rows, createAttempted || rows.some((r) => r.run !== null)) : { destroyed: createAttempted ? false : null, alive: null }
    let msg = failure ? `${failure} ${this.rentalMessage(verdict.destroyed, rental.label, null)}` : this.rentalMessage(verdict.destroyed, rental.label, verdict.alive)
    // mqo's create answer was unclear. An empty label lookup is not proof the machine is gone.
    if (v.unclear && verdict.destroyed !== true && !(verdict.alive && verdict.alive.length)) {
      verdict.destroyed = false
      msg = `The rental request's answer was unclear, so a machine may still exist${rental.label ? ` (${rental.label})` : ''}. Check the vast.ai console now: ${VAST_CONSOLE}`
    } else if (verdict.destroyed === null && v.intSent && v.offerSeen && !v.createLineSeen) {
      verdict.destroyed = false
      msg = `The run was stopped while vast.ai was answering the rental request, so a machine may exist without a label this app knows. Check the vast.ai console now: ${VAST_CONSOLE}`
    }
    rental.destroyed = verdict.destroyed
    const cost = rows?.find((r) => r.cost !== null)?.cost
    if (typeof cost === 'number') rental.spentUsd = Math.round(cost * 10000) / 10000
    if (rental.instanceId === null) rental.instanceId = rows?.find((r) => r.instance !== null)?.instance ?? null
    this.addLog(a, msg)
    return verdict.destroyed === false ? `${NOT_DESTROYED} ${msg}` : null
  }

  private async storeMeasuredReport(a: Active): Promise<string> {
    const job = a.job as QuantMeasureJob
    const req = measureOf(a).req
    const runDir = job.runDir as string
    let text = await this.readReport(a, runDir)
    if (req.target === 'vast') {
      const secrets = Object.values(measureOf(a).vast?.opts.env ?? {}).filter((s): s is string => typeof s === 'string' && s.length >= 4)
      text = maskJsonText(text, secrets)
    }
    // A model from a remote source has no local file yet: the user picks it later (its sha256 is checked then).
    const source = req.target === 'vast' && req.remoteSource ? null : req.source
    const meta = await this.reportStore().add(text, { origin: 'measured', source, measureJobId: job.id })
    this.emit('reportsChanged')
    return meta.id
  }

  private async executeMeasureVast(a: Active, v: VastRun): Promise<void> {
    const job = a.job as QuantMeasureJob
    const mm = measureOf(a)
    const { s } = a
    const runDir = job.runDir as string
    const rental = job.rental as NonNullable<QuantMeasureJob['rental']>
    let status: QuantMeasureJob['status'] = 'error'
    let error: string | null = null
    try {
      const { dir: installDir } = await this.ensureInstalled(s.distro)
      mm.installDir = installDir
      if (a.cancelled) throw new Cancelled()
      this.advanceVast(a, 'rent')
      const script = buildVastScript(s, { cwd: runDir, installDir, dryRun: false })
      const r = await this.runTracked(a, script, (line) => this.onVastLine(a, v, line), v.opts)
      v.createAnswered = true
      this.stopVastTimers(a, v)
      if (a.cancelled) throw new Cancelled()
      const rulzErr = /^RULZ_ERR=(.*)$/m.exec(r.stdout)?.[1]
      if (rulzErr) throw new Error(rulzErr)
      if (r.code !== 0) throw new Error(exitMessage(r.code, `${r.stderr}${r.stdout}`))
      if (v.capped) throw new Error('The rental reached its time or spend cap and was stopped before the measurement finished.')
      a.moving = true
      try {
        job.reportId = await this.storeMeasuredReport(a)
      } catch (e) {
        throw new Error(`The measurement finished but its report could not be kept: ${(e as Error).message} It is in ${runDir}/report.json.`)
      }
      status = 'done'
    } catch (e) {
      if (e instanceof Cancelled) status = 'cancelled'
      else error = (e as Error).message
    }
    v.createAnswered = true
    this.stopVastTimers(a, v)

    // Always: is the machine gone?
    const destroyNote = await this.confirmRental(a, v)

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
        rental.uploads = mapUploads(JSON.parse(await this.readWslText(s, `${runDir}/uploads.json`)), a.mask)
      } catch {
        rental.uploads = []
      }
    }
    try {
      const r = await this.d.wsl.run(s.distro, buildCaptureSizeScript(runDir), { timeoutMs: 120000 })
      job.captureBytes = parseCaptureSize(r.stdout)
    } catch {
      job.captureBytes = null
    }
    if (destroyNote) error = error ? `${error} ${destroyNote}` : destroyNote
    job.status = status
    job.error = error === null ? null : a.mask(error)
    job.finishedAt = this.now()
    v.opts = { env: {}, wslenv: [] }
    this.flushLog(a)
    try {
      await this.writeText(s.distro, `${runDir}/run.log`, `${a.logLines.join('\n')}\n`)
    } catch {
      // The log file is a convenience.
    }
    this.emitJob(a)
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
      try {
        sha = await (this.d.hashFile ?? sha256File)(v.prep.sourcePath, win.abort.signal)
      } catch (e) {
        ensureNotCancelled()
        throw new Error(`The original model could not be read for its checksum: ${(e as Error).message}`)
      }
      ensureNotCancelled()
      if (sha.toLowerCase() !== facts.sourceSha256) {
        throw new Error(`The original model (${facts.source}) is not the file this one was made from: its checksum differs from the one in the recipe file.`)
      }
      // mqo's own check, so a target that does not match its recipe is found before anything is built.
      const upToDate = await this.reuseCheck(s, runDir, facts.outputName, sha.toLowerCase(), win)
      ensureNotCancelled()
      if (upToDate === false) throw new Error(MISMATCH_MESSAGE)
      // Fail closed: without a clear "up to date" mqo could start building the target again (minutes, GBs), so a check
      // that could not answer stops here too.
      if (upToDate !== true) {
        throw new Error('The engine could not confirm that the file matches its recipe, so nothing was rendered. Try again; if it repeats, check the engine on the Engine card.')
      }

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
