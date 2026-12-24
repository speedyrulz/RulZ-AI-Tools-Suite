// Sample grids: render a merge at several values of one setting (columns) for 1 to 4 prompts (rows) with the user's own
// ComfyUI workflow as the template. Each cell is one ComfyUI prompt (merge + the template's sampler); no model file is
// saved. Cells run one at a time, column by column, so ComfyUI can keep the loaded models between prompts.
//
// Only this app's own prompts are touched: cancelling deletes this grid's pending prompt by id and interrupts by id
// (ComfyUI interrupts only when that id is the running one). The queue is never cleared and models are never freed.
import { EventEmitter } from 'node:events'
import { mkdir, readdir, readFile, stat, unlink, writeFile } from 'node:fs/promises'
import { basename, extname, join } from 'node:path'
import type { ServerCapabilities } from '@shared/types'
import {
  GRID_MAX_PROMPTS,
  GRID_MAX_SEEDS,
  GRID_MAX_VALUES,
  GRID_MIN_VALUES,
  GRID_PROMPT_MAX,
  GRID_START_CANCELLED,
  GRID_LORA_FILE_VERSION,
  GRID_TWO_GPU_VERSION,
  GRID_VERSION,
  axisPairProblem,
  gridCellPrompt,
  gridCellSeed,
  gridClipName,
  gridPageCount,
  gridRecordVersion,
  gridRowCount,
  gridRowOf,
  gridRowParts,
  gridYCount,
  lorasOfSweep,
  ratioHasEffect,
  recipeForCell,
  recipeForValue,
  splitPages,
  GRID_UNKNOWN,
  type GridAxis,
  type GridCard,
  type GridCell,
  type GridCellClip,
  type GridCellRef,
  type GridFileRecord,
  type GridJob,
  type GridLane,
  type GridProgress,
  type GridRecord,
  type GridRequest,
  type GridTemplateInfo,
  type GridTwoGpuCheck,
  type GridTwoGpus,
  type GridTwoGpuState
} from '@shared/grid'
import { ADD_TWO_CARDS, applyAdd, type GridAddPlan } from '@shared/gridAdd'
import { resumedAtOf, type GridFinishPlan } from '@shared/gridFinish'
import { applyZoom } from '@shared/zoom'
import { MAX_LORAS, type MergeRecipe } from '@shared/merge'
import { PURE_A_NAME, PURE_A_TEMP_NAME, type PureARender } from '@shared/scores'
import { ObjectInfoCache } from '../comfy/objectInfoCache'
import { comboOptions, parseCapabilities } from '../comfy/parse'
import {
  ADD_DAMAGED,
  ADD_NOTHING_NEW,
  ADD_NOTHING_OLD,
  addedNote,
  carriedNotes,
  dropDamagedReuse,
  recordsForBoth,
  sharedFiles,
  takesFor,
  usableImages,
  wholeImage,
  type Take
} from './add'
import {
  CLIP_FAILED,
  CLIP_GONE,
  CLIP_NAME,
  CLIPS_MAX_BYTES,
  CLIPS_NO_FOLDERS,
  CLIPS_NO_NODES,
  CLIPS_NO_SOUND,
  CLIPS_NONE,
  CLIPS_NONE_NEW,
  carriedClipNote,
  CLIPS_NOT_OWN,
  CLIPS_RATE_ASSUMED,
  CLIPS_RATE_UNREAD,
  CLIPS_TOO_MANY,
  ClipLeftOut,
  clipBytes,
  clipFailedNote,
  clipServerOf,
  clipsMutedNote,
  dropDamagedClips,
  fetchServerClip,
  hasSound,
  newServerClip,
  rateLinkFits,
  readClip,
  removeClipParts,
  removeOldServerClips,
  removeServerClip,
  secondFolders,
  storeClip,
  type ServerClip
} from './clips'
import {
  FINISH_DAMAGED,
  FINISH_NOTHING,
  FINISH_TWO_CARDS,
  addNote,
  appDifferences,
  cellsSound,
  checkStagedInputs,
  compareFiles,
  laterNote,
  missingCells,
  mustAgree,
  resumedJob,
  serverDifferences,
  type FinishDifference
} from './finish'
import { applyInputNames, modelRecords, stageInputs, type InputRename, type OwnFolders } from './inputs'
import { LORAS_UNCHECKED, checkSweepLoras } from './loraCheck'
import { placeReferences, pureARecipe, quietly, referenceName, referenceTempName } from './references'
import { ConnectionLost, renderPrompt, sleep, stopPrompt, wakeUp, type GridClient, type RenderOutcome, type RenderState } from './render'
import { ScoreStore } from './scoreStore'
import { filesOf, ONE_PAGE, pageCountOf, sameCard, serverDifference, twoCardRecordReadable, twoGpuProblems } from './twoGpu'
import { blockNodeOptions, isTextEncoderLoraKey } from '../merge/inspect'
import { completeBlocks, validateRecipe } from '../merge/graph'
import { LoraLogReader } from '../merge/loraLog'
import type { MergeConnection } from '../merge/runner'
import { BusyError, TargetError } from '../queue/busy'
import { sourcePath } from '../merge/modelFiles'
import { SECOND_STOPPING, type SecondServer } from '../server/secondServer'
import { renameWithRetry, rmdirWithRetry, unlinkWithRetry } from '../win/retry'
import { buildGridPrompt, buildModelFilePrompt, checkTemplateForModelFile, checkTemplateForRecipe, inspectTemplate, type ClipNodes, type ClipServer } from './template'

export type { GridClient }

export interface GridServiceDeps {
  client: (url: string) => GridClient
  getConnection: () => Promise<MergeConnection>
  appVersion: string
  /** Folder holding one sub folder per grid. */
  gridsDir: string
  /** Open dialog for a template .json; null when cancelled. */
  pickFile: () => Promise<string | null>
  /** Save dialog; null when cancelled. */
  pickSavePath: (suggestedName: string) => Promise<string | null>
  trashItem: (path: string) => Promise<void>
  openPath: (path: string) => Promise<void>
  now?: () => number
  newId?: () => string
  /** Template functions (default: the real ones). */
  template?: {
    inspectTemplate: typeof inspectTemplate
    checkTemplateForRecipe: typeof checkTemplateForRecipe
    buildGridPrompt: typeof buildGridPrompt
    /** Model file sweeps (default: the real ones). */
    buildModelFilePrompt?: typeof buildModelFilePrompt
    checkTemplateForModelFile?: typeof checkTemplateForModelFile
  }
  /** Lists <models>/diffusion_models/**.safetensors of the app's own server (relative names). Absent: no disk listing. */
  listModelFiles?: () => Promise<string[]>
  /** Wait between looks at ComfyUI's history while a cell runs. Default 3000 ms. */
  pollMs?: number
  /** Wait between looks for the history entry after success (up to 8 looks). Default 250 ms. */
  historyRetryMs?: number
  objectInfoTtlMs?: number
  /** Shared with the other users of the node lists (default: a cache of its own). */
  objectInfoCache?: ObjectInfoCache
  /** A reason the grid service cannot start a sweep now (a reference image is being rendered), or null. */
  externalBusy?: () => string | null
  /** A reason this grid cannot be deleted now (it is being scored or its reference renders), or null. */
  deleteBlocked?: (id: string) => string | null
  /** Minimum milliseconds between progress events. Default 200. */
  progressIntervalMs?: number
  /** The server on the other card, for sweeps on two cards. Absent: that option is not offered. */
  second?: SecondServer
  /** The folders of the own server that runs, or null. Absent: sweeps bring no input files over and record no files. */
  ownFolders?: () => OwnFolders | null
  /** Subscribes to the own server's log text; returns the unsubscribe function. Used to count the LoRA weights ComfyUI skipped. */
  onServerLog?: (listener: (text: string) => void) => () => void
}

export const GRID_TEMPLATE_MAX_BYTES = 5 * 1024 * 1024
export const GRID_SAVE_MAX_BYTES = 64 * 1024 * 1024
const IMAGE_NAME = /^c\d+-r\d+\.(png|jpe?g|webp)$/
const ID_PATTERN = /^[A-Za-z0-9_-]+$/
const MAX_SEED = Number.MAX_SAFE_INTEGER

const MIME: Record<string, string> = { png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp' }

/** validateRecipe's messages about a file the server does not list (a recently added file may be missing from a cached list). */
const MISSING_FILE_PROBLEM = /^(Model [ABC] "[\s\S]*" is not in the server's (checkpoints|diffusion models) list\.|LoRA "[\s\S]*" is not in the server's loras list\.)$/

/** A sweep. What one server renders of it is a Lane: a sweep on one card has one with every page, one on two cards has two. */
interface Ctx {
  job: GridJob
  dir: string
  template: Record<string, unknown>
  info: GridTemplateInfo
  serverVersion: string | null
  /** The app version that made the sweep's first images ('': not known). It stays when missing images are made later. */
  appVersion: string
  blockInputs: string[] | null
  /** Model file sweeps: the server's own spelling of a file (backslashes on Windows), by its name with forward slashes. */
  serverNames: Map<string, string>
  /** Input files the own server reads under another name than the workflow's (see inputs.ts). */
  inputs: InputRename[]
  /** [the server the sweep was started on, the second server]. */
  lanes: Lane[]
  writing: Promise<void>
  finishPromise: Promise<void> | null
  cancelling: Promise<void> | null
  /** Two cards: the reference images rendered so far, by page, and why the set cannot be complete (null: nothing wrong). */
  refs: Map<number, { temp: string; file: string; card: GridCard }>
  refError: string | null
  /** Stops listening to the server logs; null when the sweep does not listen (any more). */
  stopLog: (() => void) | null
  /** Only while the missing images of an old sweep are made; `note`: under which other conditions, or null. */
  later?: { note: string | null }
  /** Goes to the sweep's notes once a first image was made ("Add to this sweep"). */
  firstNote?: string | null
  /** Settles when the run has let go of the folder, which can be a moment after a cancel. */
  ended?: Promise<void>
  /** How clips are made and what they take so far; null: this sweep keeps none. */
  clips: (ClipPlan & { bytes: number; /** Without sound a clip failed too, so the sound is not what is wrong. */ silentFailed?: true }) | null
}

/** How the clips of a sweep are made (see clips.ts). */
interface ClipPlan {
  server: ClipServer
  /** The own server's; the second server's follow from them. */
  folders: OwnFolders
  /** The frame rate comes from the workflow's own link. */
  fpsLink: boolean
  sound: boolean
}

/** A prompt that also saves a clip, and how it ended. */
interface ClipTry {
  clip: ServerClip
  rendered: RenderOutcome
}

/** What a look at a stopped sweep found (see finishPlan). `run` and `prompts` are there when nothing blocks it. */
interface FinishCheck {
  job: GridJob
  serverVersion: string | null
  appVersion: string
  missing: number[]
  blocks: string[]
  differences: FinishDifference[]
  run: RunCheck | null
  prompts: Array<Record<string, unknown>>
}

/** What a look at a sweep found that others are added to (see addPlan). `run`, `req` and `prompts` are there when nothing blocks it. */
interface AddCheck {
  source: GridJob
  serverVersion: string | null
  appVersion: string
  templateText: string
  req: GridRequest | null
  /** One for every cell of the new sweep. */
  takes: Take[]
  blocks: string[]
  differences: FinishDifference[]
  run: RunCheck | null
}

/** What checkRun found: all that is needed to build the prompts and send them. */
interface RunCheck {
  conn: MergeConnection
  url: string
  client: GridClient
  objectInfo: Record<string, unknown>
  /** The same checks against another server's node list (the second server of a sweep on two cards). */
  check: (objectInfo: Record<string, unknown>, fromDisk?: boolean) => Promise<{ error: string | null }>
  template: Record<string, unknown>
  info: GridTemplateInfo
  blockInputs: string[] | null
  serverNames: Map<string, string>
  /** The folders of the own server, or null (another server, or not known). */
  folders: OwnFolders | null
  /** What could not be checked about the LoRAs, and what the user has to know about the clips. */
  notes: string[]
  /** Null: no clips, because none are wanted or for a reason that is in the notes. */
  clips: ClipPlan | null
}

/** One server's part of a sweep: its prompts, its websocket and its own cancel (RenderState). */
interface Lane extends RenderState {
  index: number
  own: boolean
  /** The pages it renders; null: all of them. */
  pages: ReadonlySet<number> | null
  ws: { close(): void } | null
  /** The prompt sent last, for naming the node in progress events. */
  lastPrompt: Record<string, unknown> | null
  lastProgressAt: number
  /** How it ended: everything rendered, or (the second server only) its server was lost. Null while it runs or was stopped. */
  outcome: 'done' | 'lost' | null
  /** The server refused a prompt with a clip and took it without: no more are asked of it. */
  noClips?: boolean
}

/** A sweep on two cards between grid:start and its answer. */
interface PendingStart {
  two: GridTwoGpus
  /** The second server's ticket, taken before anything is awaited. */
  ticket: number
  /** Why the start must stop (cancelled, the first server went down, the app closes), or null. */
  abort: Error | null
}

function recOf(v: unknown): Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {}
}

function round4(n: number): number {
  return Math.round(n * 10000) / 10000
}

/** A model file name as ComfyUI lists it: trimmed, forward slashes. */
function normalizeModelName(name: string): string {
  return name.trim().replace(/\\/g, '/')
}

/** Problems with the files of a Model file sweep (empty when fine). */
function modelFileProblems(models: unknown, values: number[]): string[] {
  if (!Array.isArray(models) || models.length < GRID_MIN_VALUES || models.length > GRID_MAX_VALUES) {
    return [`Choose ${GRID_MIN_VALUES} to ${GRID_MAX_VALUES} model files.`]
  }
  const problems: string[] = []
  if (!models.every((m) => typeof m === 'string' && m.trim() !== '')) return ['Every model file needs a name.']
  const names = (models as string[]).map(normalizeModelName)
  for (const n of names) {
    try {
      sourcePath('C:\\models', 'diffusion', n)
    } catch {
      problems.push(`"${n}" is not a file name inside the diffusion_models folder.`)
      continue
    }
    if (!/\.safetensors$/i.test(n)) problems.push(`"${n}" is not a .safetensors file.`)
  }
  if (new Set(names).size !== names.length) problems.push('The model files must all be different.')
  if (values.length !== names.length || !values.every((v, i) => v === i)) problems.push('The values of a model file sweep are the column numbers 0, 1, 2 and so on.')
  return problems
}

/**
 * Problems with the files and the slot of a sweep over LoRA files (empty when fine). Also decides whether a saved one can be
 * read, so nothing about the axis is taken for granted. The names stay as they are: the server knows them in its own spelling.
 */
function loraFileProblems(axis: GridAxis, recipe: MergeRecipe): string[] {
  const files: unknown = axis.loraFiles
  if (!Array.isArray(files) || files.length < GRID_MIN_VALUES || files.length > GRID_MAX_VALUES) return [`Choose ${GRID_MIN_VALUES} to ${GRID_MAX_VALUES} LoRA files.`]
  if (!files.every((f): f is string => typeof f === 'string' && f.trim() !== '')) return ['Every LoRA file needs a name.']
  const problems: string[] = []
  for (const f of files) {
    try {
      sourcePath('C:\\models', 'lora', f)
    } catch {
      problems.push(`"${f}" is not a file name inside the loras folder.`)
    }
  }
  if (new Set(files.map(normalizeModelName)).size !== files.length) problems.push('The LoRA files must all be different.')
  if (axis.values.length !== files.length || !axis.values.every((v, i) => v === i)) problems.push('The values of a LoRA file sweep are the column numbers 0, 1, 2 and so on.')
  const loras: unknown = recipe.loras
  const count = Array.isArray(loras) ? loras.length : 0
  const i = axis.loraIndex
  const extra: unknown = axis.extraSlot
  if (typeof i !== 'number' || !Number.isInteger(i) || i < 0 || i >= count) problems.push('Choose which LoRA the files take the place of.')
  else if (extra !== undefined && (extra !== true || i !== count - 1)) problems.push('The extra LoRA of this sweep is not valid.')
  if (extra === true && count > MAX_LORAS) problems.push(`A merge can have at most ${MAX_LORAS} LoRAs, so there is no room for an extra one. Choose which LoRA the files take the place of.`)
  return problems
}

/** The UNETLoader's file list from /object_info, or null when the server does not give one. */
function unetNamesFromObjectInfo(info: Record<string, unknown>): string[] | null {
  const required = recOf(recOf(recOf(info.UNETLoader).input).required)
  const spec = required.unet_name
  // Both encodings: [["a","b"], {...}] and ["COMBO", {"options": [...]}]. Anything else is "no list".
  const isList = Array.isArray(spec) && (Array.isArray(spec[0]) || (spec[0] === 'COMBO' && Array.isArray(recOf(spec[1]).options)))
  return isList ? comboOptions(spec) : null
}

/** Cells that never finished become cancelled (a grid stopped by the user or by the app closing). */
function cancelUnfinished(job: GridJob): void {
  for (const c of job.cells) if (c.status === 'pending' || c.status === 'running') c.status = 'cancelled'
}

function newLane(index: number, client: GridClient, own: boolean, pages: ReadonlySet<number> | null): Lane {
  return {
    index,
    client,
    own,
    pages,
    ws: null,
    promptId: null,
    cancelled: false,
    outcomes: new Map(),
    wake: null,
    lastPrompt: null,
    lastProgressAt: 0,
    outcome: null,
    cancelRequested: false,
    cancelling: null,
    submitting: null
  }
}

export class GridService extends EventEmitter {
  private jobs: Ctx[] = []
  private starting = false
  /** The sweep whose folder is being written while it starts: not shown (its record would read as cut off) and not touched. */
  private startingId: string | null = null
  /** The sweep whose missing images are about to be made: its record and its stars do not change until it runs. `before` is
   *  its state while grid.json is being written (a reader would take the new record for a cut-off one). */
  private finishing: { id: string; before: GridJob | null } | null = null
  /** The sweep whose images are being copied into a new one: it is not deleted meanwhile. `abort`: why the start must stop. */
  private adding: { id: string; abort: Error | null } | null = null
  /** Sweeps on their way to the Recycle Bin. */
  private deleting = new Set<string>()
  private closing = false
  private readonly infoCache: ObjectInfoCache
  private seq = 0
  /** Pending favourite writes of grids from earlier sessions, by grid id. */
  private oldGridWrites = new Map<string, Promise<void>>()
  /** Cut-off sweeps of earlier sessions whose unfinished reference images were removed. */
  private cleaned = new Set<string>()
  /** The start of a sweep on two cards that has not answered yet. */
  private pendingStart: PendingStart | null = null
  /** The second card, from the moment its server may be started until that server is known to be gone. */
  private secondCard: GridCard | null = null
  private releasing = false
  private twoState: GridTwoGpuState | null = null
  /** Clips that are or may be in ComfyUI's output folder and have to go from there. */
  private readonly serverClips = new Set<ServerClip>()
  /** Clips that are being fetched or removed; clipsIdle waits for them. */
  private readonly clipWork = new Set<Promise<unknown>>()
  /** Settles when the app closes. */
  private readonly closed: Promise<void>
  private markClosed: () => void = () => undefined
  private readonly store: ScoreStore

  constructor(private readonly d: GridServiceDeps) {
    super()
    this.store = new ScoreStore(d.gridsDir, d.appVersion)
    this.closed = new Promise((r) => {
      this.markClosed = r
    })
    d.second?.on('firstDown', (reason: string) => this.firstServerDown(reason))
    this.infoCache = d.objectInfoCache ?? new ObjectInfoCache({ ttlMs: d.objectInfoTtlMs, now: () => this.now() })
  }

  private now(): number {
    return (this.d.now ?? Date.now)()
  }
  private newId(): string {
    return (this.d.newId ?? (() => `grid-${this.now()}-${++this.seq}`))()
  }
  private tpl(): NonNullable<GridServiceDeps['template']> {
    return this.d.template ?? { inspectTemplate, checkTemplateForRecipe, buildGridPrompt }
  }

  /** The app is closing: no new sweep starts and no further image is sent to the server. */
  close(): void {
    this.closing = true
    this.markClosed()
    // A sweep that runs now is not ended any more, so its log listeners go here.
    for (const ctx of this.jobs) ctx.stopLog?.()
    this.abortStart(new Error('The app is closing.'))
  }

  private emitJob(ctx: Ctx): void {
    this.emit('job', structuredClone(ctx.job))
  }

  /** Forget the cached node lists, for example after the app's own server was restarted (it may have other nodes now). */
  clearObjectInfoCache(): void {
    this.infoCache.clear()
  }

  /** True when objectInfo(url) would answer from the cache or from a request already under way. */
  private infoCached(url: string): boolean {
    return this.infoCache.has(url)
  }

  private objectInfo(url: string, client: GridClient, fresh = false): Promise<Record<string, unknown>> {
    return this.infoCache.get(url, client, fresh)
  }

  /** True while a sweep runs or is starting (a reference image is not rendered then), and after a sweep on two cards until the
   *  second server is known to be gone. */
  isBusy(): boolean {
    return this.starting || this.secondCard !== null || this.jobs.some((c) => c.job.status === 'running')
  }

  /** The server's node lists, cached like the sweep start does (used by the reference renderer). */
  serverObjectInfo(url: string, client: GridClient, fresh = false): Promise<Record<string, unknown>> {
    return this.objectInfo(url, client, fresh)
  }

  isObjectInfoCached(url: string): boolean {
    return this.infoCached(url)
  }

  /** The ComfyUI version the grid ran on: this session's, or the one in grid.json. */
  async serverVersionOf(id: string): Promise<string | null> {
    return (await this.versionsOf(id)).serverVersion
  }

  /** The ComfyUI version (null: not known) and the app version ('': not known) a grid was made with. */
  private async versionsOf(id: string): Promise<Pick<Ctx, 'serverVersion' | 'appVersion'>> {
    const none = { serverVersion: null, appVersion: '' }
    if (typeof id !== 'string' || !ID_PATTERN.test(id)) return none
    const ctx = this.jobs.find((c) => c.job.id === id)
    if (ctx) return { serverVersion: ctx.serverVersion, appVersion: ctx.appVersion }
    try {
      const { serverVersion, appVersion } = recOf(JSON.parse(await readFile(join(this.d.gridsDir, id, 'grid.json'), 'utf8')))
      return { serverVersion: typeof serverVersion === 'string' ? serverVersion : null, appVersion: typeof appVersion === 'string' ? appVersion : '' }
    } catch {
      return none
    }
  }

  /** The grid's job, from this session or from disk; null when unknown. */
  async getJob(id: string): Promise<GridJob | null> {
    if (typeof id !== 'string' || !ID_PATTERN.test(id)) return null
    const ctx = this.jobs.find((c) => c.job.id === id)
    if (ctx) return structuredClone(ctx.job)
    return this.readRecord(id)
  }

  // ---------------------------------------------------------------- template

  async loadTemplate(path?: string): Promise<GridTemplateInfo | null> {
    const p = path ?? (await this.d.pickFile())
    if (!p) return null
    const { json, error } = await this.readTemplateFile(p)
    if (error !== null) {
      return {
        path: p,
        name: basename(p),
        error,
        warnings: [],
        modelLoader: null,
        promptInput: null,
        seedInputs: [],
        imageOutputs: [],
        defaultPrompt: null
      }
    }
    return this.tpl().inspectTemplate(json, p)
  }

  private async readTemplateFile(p: string): Promise<{ json: unknown; text: string; error: string | null }> {
    try {
      const st = await stat(p)
      if (!st.isFile()) return { json: null, text: '', error: 'That is not a file.' }
      if (st.size > GRID_TEMPLATE_MAX_BYTES) return { json: null, text: '', error: 'The template file is larger than 5 MB.' }
      const text = (await readFile(p, 'utf8')).replace(/^﻿/, '')
      try {
        return { json: JSON.parse(text), text, error: null }
      } catch {
        return { json: null, text: '', error: 'The file is not valid JSON.' }
      }
    } catch (e) {
      return { json: null, text: '', error: `The template could not be read: ${(e as Error).message}` }
    }
  }

  /** Diffusion-model files the Sweep page can offer (read from disk through WSL). */
  async listModelFiles(): Promise<string[]> {
    if (!this.d.listModelFiles) throw new Error('Listing model files is not available.')
    return this.d.listModelFiles()
  }

  /**
   * Own server: the files must be in the models folder on disk. Other servers: they must be in the UNETLoader list of
   * /object_info. When neither source answers the check is skipped and ComfyUI rejects a missing file for that cell.
   */
  private async checkModelFilesExist(models: string[], own: boolean, objectInfo: Record<string, unknown>): Promise<void> {
    let known: string[] | null = null
    let from = ''
    if (own && this.d.listModelFiles) {
      try {
        known = await this.d.listModelFiles()
        from = 'in the diffusion_models folder'
      } catch {
        known = null
      }
    }
    if (!known) {
      known = unetNamesFromObjectInfo(objectInfo)
      from = 'in the server\'s list of diffusion models'
    }
    if (!known) return
    const have = new Set(known.map(normalizeModelName))
    const missing = models.filter((m) => !have.has(m))
    if (missing.length) throw new Error(`Not found ${from}: ${missing.join(', ')}.`)
  }

  // ---------------------------------------------------------------- start

  /** Problems with one swept setting. `who` ('Across setting', 'Down setting') prefixes each message when there are two. */
  private axisProblems(axis: GridAxis | undefined, recipe: MergeRecipe, who: string, isY: boolean): string[] {
    const out: string[] = []
    const add = (m: string): void => {
      out.push(who ? `${who}: ${m}` : m)
    }
    const n = Array.isArray(axis?.values) ? (axis as GridAxis).values.length : 0
    if (!axis || typeof axis !== 'object') {
      add(`Use ${GRID_MIN_VALUES} to ${GRID_MAX_VALUES} values.`)
      return out
    }
    if (n < GRID_MIN_VALUES || n > GRID_MAX_VALUES) add(`Use ${GRID_MIN_VALUES} to ${GRID_MAX_VALUES} values.`)
    else if (!axis.values.every((v) => typeof v === 'number' && Number.isFinite(v))) add('Every value must be a number.')
    else if (axis.kind === 'modelFile') {
      if (isY) add('A Model file sweep cannot vary a second setting.')
      else out.push(...modelFileProblems(axis.models, axis.values).map((m) => (who ? `${who}: ${m}` : m)))
    } else if (axis.kind === 'loraFile') {
      if (isY) add('LoRA file can only be the first setting.')
      else loraFileProblems(axis, recipe).forEach(add)
    } else {
      const [lo, hi, what] =
        axis.kind === 'ratio'
          ? [0, 1, 'The ratio']
          : axis.kind === 'multiplier'
            ? [0, 2, 'The multiplier']
            : axis.kind === 'blockRatio'
              ? [0, 1, 'A block ratio']
              : [-10, 10, 'A LoRA strength']
      if (axis.kind !== 'ratio' && axis.kind !== 'multiplier' && axis.kind !== 'loraStrength' && axis.kind !== 'blockRatio') add('Unknown setting to vary.')
      else if (axis.values.some((v) => v < lo || v > hi)) add(`${what} must be between ${lo} and ${hi}.`)
    }
    if (axis.kind === 'ratio' && recipe.mode !== 'weighted' && recipe.mode !== 'blocks') add('The ratio can only vary in weighted or blocks mode.')
    if (axis.kind === 'multiplier' && recipe.mode !== 'addDifference') add('The multiplier can only vary in add difference mode.')
    if (axis.kind === 'loraStrength') {
      const i = axis.loraIndex
      if (i === null || !Number.isInteger(i) || i < 0 || i >= (recipe.loras ?? []).length) add('Choose which LoRA to vary.')
    }
    if (axis.kind === 'blockRatio') {
      if (recipe.mode !== 'blocks') add('A block ratio can only vary in blocks mode.')
      const keys: unknown = axis.blockKeys
      if (!Array.isArray(keys) || keys.length === 0) add('Choose which blocks to vary.')
      else if (!keys.every((k) => typeof k === 'string' && k.trim() !== '' && k !== '__proto__')) add('Every block needs a name.')
      else if (new Set(keys).size !== keys.length) add('The blocks must all be different.')
    }
    return out
  }

  private validateRequest(req: GridRequest): string[] {
    const problems: string[] = []
    const { axis, recipe } = req
    const hasY = req.axisY !== undefined
    problems.push(...this.axisProblems(axis, recipe, hasY ? 'Across setting' : '', false))
    if (hasY) {
      const y: unknown = req.axisY
      if (y === null || typeof y !== 'object' || Array.isArray(y)) problems.push('The second setting is not valid.')
      else {
        const yAxis = y as GridAxis
        const own = this.axisProblems(yAxis, recipe, 'Down setting', true)
        problems.push(...own)
        // The pair rules read blockKeys and loraIndex, so they run once each setting is sound.
        // (A Model file setting down the page already has its message from axisProblems.)
        const pair =
          axis?.kind === 'modelFile' && yAxis.kind !== 'modelFile' ? axisPairProblem(axis, yAxis) : problems.length === 0 ? axisPairProblem(axis, yAxis) : null
        if (pair) problems.push(pair)
      }
    }
    const kind: unknown = req.rowKind === undefined ? 'prompts' : req.rowKind
    if (kind !== 'prompts' && kind !== 'seeds') {
      problems.push('Unknown kind of rows.')
    } else if (kind === 'seeds') {
      if (!Array.isArray(req.prompts) || req.prompts.length !== 1) problems.push('Seed rows use exactly 1 prompt.')
      else {
        const p = req.prompts[0]
        if (typeof p !== 'string' || p.trim() === '') problems.push('Every prompt needs text.')
        else if (p.length > GRID_PROMPT_MAX) problems.push(`A prompt can have at most ${GRID_PROMPT_MAX} characters.`)
      }
      const seeds: unknown = req.seeds
      if (!Array.isArray(seeds) || seeds.length < 1 || seeds.length > GRID_MAX_SEEDS) problems.push(`Use 1 to ${GRID_MAX_SEEDS} seeds.`)
      else if (!seeds.every((s) => typeof s === 'number' && Number.isInteger(s) && s >= 0 && s <= MAX_SEED)) {
        problems.push('Every seed must be a whole number from 0 to 9007199254740991.')
      } else if (new Set(seeds).size !== seeds.length) problems.push('The seeds must all be different.')
    } else if (!Array.isArray(req.prompts) || req.prompts.length < 1 || req.prompts.length > GRID_MAX_PROMPTS) {
      problems.push(`Use 1 to ${GRID_MAX_PROMPTS} prompts.`)
    } else {
      if (req.prompts.some((p) => typeof p !== 'string' || p.trim() === '')) problems.push('Every prompt needs text.')
      if (req.prompts.some((p) => typeof p === 'string' && p.length > GRID_PROMPT_MAX)) problems.push(`A prompt can have at most ${GRID_PROMPT_MAX} characters.`)
    }
    // With seed rows the single `seed` is only kept for display.
    if (kind !== 'seeds' && (!Number.isInteger(req.seed) || req.seed < 0 || req.seed > MAX_SEED)) problems.push('The seed must be a whole number from 0 to 9007199254740991.')
    if (req.twoGpus !== undefined) problems.push(...(this.d.second ? twoGpuProblems(req) : ['A sweep on two cards is not available.']))
    return problems
  }

  // ---------------------------------------------------------------- two cards: check and start

  /** What the second server is doing for a sweep, or null. */
  twoGpuState(): GridTwoGpuState | null {
    return this.twoState ? structuredClone(this.twoState) : null
  }

  private setTwoState(state: GridTwoGpuState | null): void {
    if (state === null && this.twoState === null) return
    this.twoState = state
    this.emit('twoGpuState', this.twoGpuState())
  }

  /** Stops the second server and holds its card (isBusy) until it is known to be gone. */
  private releaseSecond(): void {
    const card = this.secondCard
    if (!card || !this.d.second || this.releasing) return
    this.releasing = true
    this.setTwoState({ phase: 'stopping', card, message: `Stopping the second server on ${card.name}.` })
    void this.d.second
      .release()
      .catch(() => undefined)
      .then(() => {
        this.releasing = false
        this.secondCard = null
        this.setTwoState(null)
      })
  }

  /** Ends a start that has not answered yet, on two cards or of "Add to this sweep"; false when there is none. */
  private abortStart(why: Error): boolean {
    if (this.adding) {
      this.adding.abort ??= why
      return true
    }
    const p = this.pendingStart
    if (!p) return false
    p.abort ??= why
    this.releaseSecond()
    return true
  }

  /** Cancels such a start: the second server is stopped, what was copied is removed, and the start rejects. */
  cancelStart(): boolean {
    return this.abortStart(new Error(GRID_START_CANCELLED))
  }

  /** The app's own server was stopped or lost: a sweep on two cards ends with it (one card notices by its lost connection). */
  private firstServerDown(reason: string): void {
    if (this.closing) return
    // One card notices by its lost connection, also when its images are still being copied.
    if (!this.adding) this.abortStart(new TargetError(reason))
    for (const ctx of this.jobs) {
      if (ctx.lanes.length < 2 || ctx.job.status !== 'running') continue
      if (ctx.job.cells.some((c) => c.status === 'pending' || c.status === 'running')) void this.failSweep(ctx, reason)
      else {
        // Every image is made: only Model A alone is lost, and that never fails a sweep.
        ctx.refError ??= reason
        for (const lane of ctx.lanes) lane.cancelled = true
        for (const lane of ctx.lanes) this.dropPrompt(lane)
        void this.finish(ctx, 'done', null)
        for (const lane of ctx.lanes) wakeUp(lane)
      }
    }
  }

  /** Whether a request (it may be unfinished) can run on two cards, and what the user must confirm. Starts nothing. */
  async checkTwoGpus(req: GridRequest, secondIndex?: number | null): Promise<GridTwoGpuCheck> {
    const out: GridTwoGpuCheck = {
      possible: false,
      reason: null,
      first: null,
      second: null,
      choices: [],
      pages: { first: [], second: [] },
      issues: [],
      memory: { needBytes: null, freeBytes: null }
    }
    const no = (reason: string): GridTwoGpuCheck => ({ ...out, possible: false, reason })
    const second = this.d.second
    if (!second) return no('A sweep on two cards is not available.')
    const conn = await this.d.getConnection()
    if (!conn.own) return no("Both cards need the app's own server. Choose it on the Server page.")
    if (!conn.url || !conn.reachable) return no('The own server is not running. Start it on the Server page.')
    out.first = second.firstCard()
    if (!out.first) return no('The own server runs on the CPU. Start it on a graphics card first (Server page).')
    out.choices = await second.otherCards(out.first)
    out.second = out.choices.find((c) => c.index === secondIndex) ?? out.choices[0] ?? null
    if (!out.second) return no('No second NVIDIA card was found in this PC.')
    const pages = pageCountOf(req)
    if (pages < 2) return no(ONE_PAGE)
    const [a, b] = await this.splitFor(pages, out.first, out.second)
    out.pages = { first: a, second: b }
    try {
      const found = await second.check(out.second, filesOf(req))
      out.issues = found.issues
      out.memory = found.memory
    } catch (e) {
      return no((e as Error).message)
    }
    const blocks = out.issues.filter((i) => i.level === 'block')
    return blocks.length ? no(blocks.map((i) => i.message).join(' ')) : { ...out, possible: true }
  }

  /** The memory warning of a sweep on two cards at this moment, or null (the job queue waits for memory before it starts one). */
  async twoGpuMemory(req: GridRequest): Promise<string | null> {
    return (await this.d.second?.memory(filesOf(req)))?.issue?.message ?? null
  }

  private async splitFor(pages: number, first: GridCard, second: GridCard): Promise<[number[], number[]]> {
    const caps = (await this.d.second?.computeCaps()) ?? {}
    return splitPages(pages, caps[first.index], caps[second.index])
  }

  /** Throws when a start must not go on (the app closes, or the start was stopped). */
  private checkpoint(start: PendingStart | null): void {
    if (start?.abort) throw start.abort
    if (this.adding?.abort) throw this.adding.abort
    if (this.closing) throw new Error('The app is closing.')
  }

  /** The app's own server must still run on the card the sweep was set up for. */
  private checkFirstCard(two: GridTwoGpus, conn: MergeConnection): void {
    if (!conn.own) throw new TargetError("A sweep on two cards needs the app's own server. Choose it on the Server page.")
    const now = this.d.second?.firstCard() ?? null
    if (!now) throw new TargetError(`The own server does not run on a graphics card now. Start it on ${two.first.name} (Server page).`)
    if (!sameCard(now, two.first)) {
      throw new TargetError(
        `This sweep was set up with the own server on ${two.first.name} (GPU ${two.first.index}), but it runs on ${now.name} (GPU ${now.index}). Start it on that card again, or set the sweep up again.`
      )
    }
  }

  /**
   * Starts the second server and makes sure it can render its part: the same ComfyUI version, every node and file the sweep
   * uses, and the start checks of the first server. Whatever fails here refuses the sweep; there is no way back to one card.
   */
  private async startSecond(
    req: GridRequest,
    start: PendingStart,
    f: {
      conn: MergeConnection
      objectInfo: Record<string, unknown>
      template: Record<string, unknown>
      info: GridTemplateInfo
      blockInputs: string[] | null
      serverNames: Map<string, string>
      inputs: InputRename[]
      check: (objectInfo: Record<string, unknown>) => Promise<{ error: string | null }>
    }
  ): Promise<{ client: GridClient; lanes: GridLane[] }> {
    const second = this.d.second as SecondServer
    const card = start.two.second
    const [a, b] = await this.splitFor(gridPageCount(req), start.two.first, card)
    this.checkpoint(start)
    this.secondCard = card
    const up = await second.start({
      card,
      confirmed: start.two.confirmed,
      files: filesOf(req),
      ticket: start.ticket,
      onStarting: () => this.setTwoState({ phase: 'starting', card, message: `Starting the second server on ${card.name}.` })
    })
    this.checkpoint(start)
    if (up.version !== f.conn.version) {
      throw new TargetError(
        `The two servers run different ComfyUI versions (${f.conn.version ?? 'unknown'} and ${up.version ?? 'unknown'}), so their images cannot be compared. Restart the own server on the Server page and try again.`
      )
    }
    const client = this.d.client(up.url)
    let objectInfo: Record<string, unknown>
    try {
      objectInfo = await client.objectInfo()
    } catch (e) {
      throw new TargetError(`The second server did not answer: ${(e as Error).message}`)
    }
    this.checkpoint(start)
    const missing = serverDifference(f.objectInfo, objectInfo, f.template, this.pagePrompts(req, f))
    if (missing) throw new Error(missing)
    const { error } = await f.check(objectInfo)
    if (error) throw new Error(`The second server cannot run this sweep: ${error}`)
    this.checkpoint(start)
    const lane = (c: GridCard, pages: number[]): GridLane => ({ card: { ...c }, pages, status: 'running', phase: 'cells', progress: null, error: null })
    return { client, lanes: [lane(start.two.first, a), lane(card, b)] }
  }

  // ---------------------------------------------------------------- start

  /** Why nothing can be rendered for a sweep at this moment, or null. */
  private busyReason(): string | null {
    if (this.starting || this.jobs.some((c) => c.job.status === 'running')) return 'A grid is already running. Wait for it to finish or cancel it first.'
    if (this.secondCard) return SECOND_STOPPING
    return this.d.externalBusy?.() ?? null
  }

  async start(req: GridRequest): Promise<GridJob> {
    return this.claimStart(() => this.startInner(req))
  }

  /** One start at a time, for a sweep of the Sweep page and for a zoomed one. */
  private async claimStart(go: () => Promise<GridJob>): Promise<GridJob> {
    const busy = this.busyReason()
    if (busy) throw new BusyError(busy)
    this.starting = true
    try {
      return await go()
    } catch (e) {
      // Nothing was made: the second server goes, and a start that was stopped says why it was stopped, not what broke by it.
      const why = this.pendingStart?.abort ?? null
      this.releaseSecond()
      throw why ?? e
    } finally {
      this.starting = false
      this.startingId = null
      this.pendingStart = null
      if (!this.releasing) this.setTwoState(null)
    }
  }

  private async startInner(requested: GridRequest): Promise<GridJob> {
    const req: GridRequest = structuredClone(requested)
    this.tidyRequest(req)
    if (typeof req.templatePath !== 'string' || req.templatePath === '') throw new Error('Choose a template workflow first.')
    const start: PendingStart | null = req.twoGpus && this.d.second ? { two: req.twoGpus, ticket: this.d.second.begin(), abort: null } : null
    if (start) {
      this.pendingStart = start
      this.setTwoState({ phase: 'checking', card: start.two.second, message: `Checking the sweep and ${start.two.second.name}.` })
    }

    // Asked before anything is awaited, so the sweep goes to the server chosen when it was started, also when the settings
    // change while the workflow file is read.
    const connection = this.d.getConnection()
    connection.catch(() => undefined)
    const { json, text: templateText, error: readError } = await this.readTemplateFile(req.templatePath)
    if (readError !== null) throw new Error(readError)
    return this.launch(req, templateText, start, await this.checkRun(req, json, connection, start))
  }

  /**
   * "Zoom in": a new sweep made from a saved one. The window sends only what changes (values, rows); everything else, the
   * workflow included, is what was saved with the source. From here it is a start like any other.
   */
  async zoom(id: unknown, changes: unknown): Promise<GridJob> {
    const sourceId = this.cleanId(id)
    return this.claimStart(() => this.zoomInner(sourceId, changes))
  }

  private async zoomInner(sourceId: string, changes: unknown): Promise<GridJob> {
    // Asked before anything is awaited, as a start does.
    const connection = this.d.getConnection()
    connection.catch(() => undefined)
    const source = await this.getJob(sourceId)
    if (!source) throw new Error(GRID_UNKNOWN)
    if (this.deleting.has(sourceId)) throw new Error('This sweep is being deleted.')
    const req = applyZoom(source.request, changes)
    this.tidyRequest(req)
    // The workflow as it was when the source started, never the file it came from.
    const { json, text, error } = await this.readTemplateFile(join(this.d.gridsDir, sourceId, 'template.json'))
    if (error !== null) throw new Error(`The workflow that was saved with this sweep cannot be used. ${error}`)
    return this.launch(req, text, null, await this.checkRun(req, json, connection, null), sourceId)
  }

  /** Whether the files a sweep read are known to be others now. False also when that cannot be told: it only words a hint. */
  async filesChanged(id: unknown): Promise<boolean> {
    const gridId = this.cleanId(id)
    const conn = await this.d.getConnection()
    const folders = conn.own ? (this.d.ownFolders?.() ?? null) : null
    const job = await this.getJob(gridId)
    if (!job || !folders) return false
    const { json, error } = await this.readTemplateFile(join(this.d.gridsDir, gridId, 'template.json'))
    if (error !== null) return false
    try {
      const req = structuredClone(job.request)
      delete req.twoGpus
      this.tidyRequest(req)
      const info = this.tpl().inspectTemplate(json, req.templatePath)
      const prompts = this.pagePrompts(req, { template: recOf(json), info, blockInputs: null, serverNames: new Map(), inputs: [] })
      const found = await compareFiles(job, req, prompts, folders)
      // Without records nothing is known to be another file, also when one is not found now.
      if (found.differences.some((d) => d.code.startsWith('no-records:'))) return false
      return found.blocks.length > 0 || found.differences.some((d) => d.code.startsWith('file-time:'))
    } catch {
      return false
    }
  }

  /** Refuses a request that is not valid, and brings its values and file names into the form the rest relies on. */
  private tidyRequest(req: GridRequest): void {
    const early = this.validateRequest(req)
    if (early.length) throw new Error(early.join(' '))
    req.axis.values = req.axis.values.map(round4)
    if (req.axisY) req.axisY.values = req.axisY.values.map(round4)
    if (req.axis.kind === 'modelFile') req.axis.models = (req.axis.models as string[]).map(normalizeModelName)
  }

  /**
   * Everything that must be right before images are made, for a new sweep and for the missing images of an old one: the
   * workflow fits, the server is there and may be used, it has the nodes and files, and the LoRAs fit. Copies and writes
   * nothing. Throws the first problem in plain words.
   */
  private async checkRun(req: GridRequest, json: unknown, connection: Promise<MergeConnection>, start: PendingStart | null): Promise<RunCheck> {
    const modelFile = req.axis.kind === 'modelFile'
    const loraFile = req.axis.kind === 'loraFile'
    const t = this.tpl()
    const info = t.inspectTemplate(json, req.templatePath)
    if (info.error) throw new Error(info.error)
    const fit = modelFile ? (t.checkTemplateForModelFile ?? checkTemplateForModelFile)(info) : t.checkTemplateForRecipe(info, req.recipe)
    if (fit) throw new Error(fit)

    const conn = await connection
    if (!conn.url || !conn.reachable) throw new TargetError('No ComfyUI server is reachable. Start the own server or check the connection.')
    if (!conn.own && !conn.sharedQueueAccepted) {
      throw new TargetError('This server was not started by the app. Accept its shared queue first (Server page) before queueing a grid.')
    }
    if (start) {
      this.checkpoint(start)
      this.checkFirstCard(start.two, conn)
    }
    const url = conn.url
    const client = this.d.client(url)
    const wasCached = this.infoCached(url)
    const axes: GridAxis[] = req.axisY ? [req.axis, req.axisY] : [req.axis]
    // A grid saves no model file, so the output name does not matter.
    const checked: MergeRecipe = { ...req.recipe, outputName: req.recipe.outputName?.trim() ? req.recipe.outputName : 'grid' }
    // `fromDisk`: the files of a Model file sweep are looked up in the own server's models folder instead of the server's list.
    const check = async (
      objectInfo: Record<string, unknown>,
      fromDisk = conn.own
    ): Promise<{ blockInputs: string[] | null; error: string | null; onlyMissingFiles: boolean }> => {
      if (modelFile) {
        try {
          await this.checkModelFilesExist(req.axis.models as string[], fromDisk, objectInfo)
        } catch (e) {
          return { blockInputs: null, error: (e as Error).message, onlyMissingFiles: true }
        }
      }
      const caps: ServerCapabilities = parseCapabilities(objectInfo)
      // A Model file sweep builds no merge: the recipe is ignored.
      const blockInputs =
        !modelFile && req.recipe.mode === 'blocks' && req.recipe.blockNode
          ? (blockNodeOptions(objectInfo, null).find((o) => o.node === req.recipe.blockNode)?.inputs ?? null)
          : null
      // A block ratio can only write to inputs the block node has (this also turns away names such as __proto__).
      if (blockInputs && blockInputs.length > 0) {
        const have = new Set(blockInputs)
        const unknown = axes.flatMap((a) => (a.kind === 'blockRatio' ? (a.blockKeys ?? []) : [])).filter((k) => !have.has(k))
        if (unknown.length > 0) {
          const shown = unknown.slice(0, 5).join(', ')
          const more = unknown.length > 5 ? ` and ${unknown.length - 5} more` : ''
          return { blockInputs, error: `These blocks are not inputs of ${req.recipe.blockNode}: ${shown}${more}.`, onlyMissingFiles: false }
        }
      }
      // Block inputs without their own value take the ratio; when every one has a value (on the Merge page or from a block
      // ratio setting) the ratio setting changes nothing.
      if (axes.some((a) => a.kind === 'ratio') && blockInputs && !ratioHasEffect(req.recipe, axes, blockInputs)) {
        return {
          blockInputs,
          error: 'Every block has its own value (on the Merge page, or set by the other setting), so changing the ratio changes nothing. Clear some block values or sweep a LoRA strength.',
          onlyMissingFiles: false
        }
      }
      // Grids build no save node, so a missing ModelSave / CheckpointSave node is no problem.
      // With LoRA files as columns every column is a recipe of its own; what they have in common is said once.
      const recipes = loraFile ? req.axis.values.map((v) => recipeForValue(checked, req.axis, v)) : [checked]
      const problems = modelFile
        ? []
        : [...new Set(recipes.flatMap((r) => validateRecipe(r, caps, blockInputs)))].filter((p) => !/^The server has no (ModelSave|CheckpointSave) node\.?$/.test(p))
      return { blockInputs, error: problems.length ? problems.join(' ') : null, onlyMissingFiles: problems.length > 0 && problems.every((p) => MISSING_FILE_PROBLEM.test(p)) }
    }
    let objectInfo = await this.objectInfo(url, client)
    let checkedInfo = await check(objectInfo)
    // A model file added to the server less than a minute ago is missing from the cached node list: look again without
    // the cache before reporting a missing file.
    // An empty LoRA list skips the LoRA check, so a first LoRA added to an empty folder would never be looked for.
    const lorasUnlisted =
      !modelFile && (checked.loras ?? []).some((l) => !!l.name) && parseCapabilities(objectInfo).loras.length === 0
    let refetched = false
    if (wasCached && ((checkedInfo.error !== null && checkedInfo.onlyMissingFiles) || lorasUnlisted)) {
      objectInfo = await this.objectInfo(url, client, true)
      refetched = true
      checkedInfo = await check(objectInfo)
    }
    if (checkedInfo.error !== null) throw new Error(checkedInfo.error)
    const blockInputs = checkedInfo.blockInputs
    // The own server's files are checked on disk, so a cached node list may still lack one: its spelling is needed too.
    const lacksModel = (names: string[]): boolean => {
      const have = new Set(names.map(normalizeModelName))
      return (req.axis.models as string[]).some((m) => !have.has(m))
    }
    let unetNames = modelFile ? (unetNamesFromObjectInfo(objectInfo) ?? []) : []
    if (modelFile && wasCached && !refetched && lacksModel(unetNames)) {
      const fresh = await this.objectInfo(url, client, true).catch(() => null)
      if (fresh) unetNames = unetNamesFromObjectInfo(fresh) ?? []
    }
    const serverNames = new Map(unetNames.map((n) => [normalizeModelName(n), n]))
    const template = recOf(json)

    const folders = conn.own ? (this.d.ownFolders?.() ?? null) : null

    // A LoRA for another model changes nothing and the columns come out the same: refused like on the Merge page, before
    // anything is copied, started or written.
    let notes: string[] = []
    if (!modelFile && (req.recipe.loras ?? []).length > 0) {
      if (!conn.own) notes = ['The app could not check whether the LoRAs fit: it did not start this server, so it does not read its files.']
      else if (!folders) notes = ['The app could not check whether the LoRAs fit: the folders of the own server are not known.']
      else {
        const loraCheck = await checkSweepLoras({ ...req.recipe, loras: lorasOfSweep(req) }, folders)
        this.checkpoint(start)
        if (loraCheck.problems.length) throw new Error(loraCheck.problems.join(' '))
        notes = loraCheck.notes
      }
    }
    const { plan: clips, notes: aboutClips } = this.clipPlan(req, info, conn.own, folders, objectInfo, template)
    return { conn, url, client, objectInfo, check, template, info, blockInputs, serverNames, folders, notes: [...notes, ...aboutClips], clips }
  }

  /** Whether this sweep keeps clips, and what the user has to know about that. Never a reason not to start. */
  private clipPlan(req: GridRequest, info: GridTemplateInfo, own: boolean, folders: OwnFolders | null, objectInfo: Record<string, unknown>, template: Record<string, unknown>): { plan: ClipPlan | null; notes: string[] } {
    if (req.clips !== true || !info.clip) return { plan: null, notes: [] }
    const no = (why: string): { plan: null; notes: string[] } => ({ plan: null, notes: [why] })
    if (!own) return no(CLIPS_NOT_OWN)
    if (!folders) return no(CLIPS_NO_FOLDERS)
    const server = clipServerOf(objectInfo)
    if (!server) return no(CLIPS_NO_NODES)
    const fpsLink = rateLinkFits(objectInfo, template, info.clip.fpsLink)
    const notes = !info.clip.fpsAssumed || fpsLink ? [] : [info.clip.fpsLink ? CLIPS_RATE_UNREAD : CLIPS_RATE_ASSUMED]
    return { plan: { server, folders, fpsLink, sound: info.clip.audio !== null }, notes }
  }

  /**
   * Brings over the input files that only the clips read, for their frame rate and their sound. The images do not need them, so
   * whatever is missing there costs the rate or the sound and never the sweep.
   */
  private async stageClips(req: GridRequest, run: RunCheck, inputs: InputRename[]): Promise<{ clips: ClipPlan | null; inputs: InputRename[]; notes: string[] }> {
    const { folders } = run
    if (!run.clips || !folders) return { clips: run.clips, inputs, notes: [] }
    const clips = { ...run.clips }
    const notes: string[] = []
    /** What the second one needs and the first one does not. False: something of that is not there. */
    const bring = async (less: Pick<ClipNodes, 'fpsLink' | 'sound'>, more: Pick<ClipNodes, 'fpsLink' | 'sound'>): Promise<boolean> => {
      try {
        const prompt = (want: typeof less): Record<string, unknown> => this.cellPrompt(req, { ...run, inputs: [] }, { col: 0, row: 0 }, { prefix: 'x', ...clips.server, ...want })
        const without = prompt(less)
        const only = Object.fromEntries(Object.entries(prompt(more)).filter(([id]) => !(id in without)))
        if (Object.values(only).some((n) => !(String(recOf(n).class_type) in run.objectInfo))) return false
        inputs = [...inputs, ...(await stageInputs([only], folders)).renames]
        return true
      } catch {
        return false
      }
    }
    if (clips.fpsLink && !(await bring({ fpsLink: false, sound: false }, { fpsLink: true, sound: false }))) {
      clips.fpsLink = false
      notes.push(CLIPS_RATE_UNREAD)
    }
    if (clips.sound && !(await bring({ ...clips, sound: false }, clips))) {
      clips.sound = false
      notes.push(CLIPS_NO_SOUND)
    }
    return { clips, inputs, notes }
  }

  /** The rest of a start: brings the input files over, starts the second server, writes the folder and lets the sweep run. */
  private async launch(req: GridRequest, templateText: string, start: PendingStart | null, run: RunCheck, sourceId?: string, add?: AddCheck): Promise<GridJob> {
    const { conn, url, client, objectInfo, check, template, info, blockInputs, serverNames, folders } = run
    // The own server has its own input folder: what the workflow reads is brought over before anything else is made.
    let inputs: InputRename[] = []
    let files: GridFileRecord[] | undefined
    if (folders) {
      const prompts = this.pagePrompts(req, { template, info, blockInputs, serverNames, inputs })
      const [staged, models] = await Promise.all([stageInputs(prompts, folders), modelRecords(filesOf(req), folders)])
      if (add) checkStagedInputs(add.source, staged.records)
      inputs = staged.renames
      files = [...models, ...staged.records]
    }
    if (add) {
      const both = recordsForBoth(add.source, req, files ?? [])
      files = both.length ? both : undefined
    }
    const forClips = await this.stageClips(req, run, inputs)
    inputs = forClips.inputs
    const notes = [...run.notes, ...forClips.notes]

    this.checkpoint(start)
    const two = start ? await this.startSecond(req, start, { conn, objectInfo, template, info, blockInputs, serverNames, inputs, check: (i) => check(i, false) }) : null
    const id = this.newId()
    if (!ID_PATTERN.test(id)) throw new Error('The grid id is not valid.')
    const dir = join(this.d.gridsDir, id)

    // Row-major: row 0 first, with every page's Y rows in order (see gridRowParts).
    const cells: GridCell[] = []
    for (let row = 0; row < gridRowCount(req); row++) {
      for (let col = 0; col < req.axis.values.length; col++) {
        cells.push({ col, row, status: 'pending', file: null, error: null, seconds: null })
      }
    }
    const job: GridJob = {
      id,
      request: req,
      templateName: info.name || basename(req.templatePath),
      status: 'running',
      serverUrl: url,
      own: conn.own,
      createdAt: this.now(),
      finishedAt: null,
      cells,
      progress: null,
      error: null,
      ...(files ? { files } : {}),
      ...(notes.length ? { notes } : {}),
      ...(sourceId ? { sourceId } : {}),
      ...(two ? { lanes: two.lanes, referencesError: null } : {})
    }
    if (add) this.describeAdded(job, add)
    const ctx: Ctx = {
      job,
      dir,
      template,
      info,
      // Those of the oldest images, as when missing images are made later.
      serverVersion: add ? add.serverVersion : conn.version,
      appVersion: add ? add.appVersion : this.d.appVersion,
      blockInputs,
      serverNames,
      inputs,
      lanes: two
        ? [newLane(0, client, true, new Set(two.lanes[0].pages)), newLane(1, two.client, true, new Set(two.lanes[1].pages))]
        : [newLane(0, client, conn.own, null)],
      writing: Promise.resolve(),
      finishPromise: null,
      cancelling: null,
      refs: new Map(),
      refError: null,
      stopLog: null,
      clips: forClips.clips ? { ...forClips.clips, bytes: 0 } : null,
      ...(add ? { firstNote: addedNote(add.differences) } : {})
    }
    const copied: string[] = []
    this.startingId = id
    // undefined: the folder was there before, so it is not this start's to remove.
    const made = await mkdir(dir, { recursive: true })
    try {
      // The same text that was parsed and checked above.
      await writeFile(join(dir, 'template.json'), templateText, 'utf8')
      this.checkpoint(start)
      await this.persist(ctx).catch((e: Error) => {
        throw new Error(`The grid could not be saved: ${e.message}`)
      })
      this.checkpoint(start)
      // The record is there first and calls no image made: a crash half way leaves a sweep without images, never a wrong one.
      if (add) await this.copyImages(ctx, add, copied)
      // The copied clips count for the limit too.
      if (ctx.clips) ctx.clips.bytes = clipBytes(job.cells)
      this.checkpoint(start)
    } catch (e) {
      // A sweep that never ran leaves no folder behind.
      if (made !== undefined) {
        // The record goes first: a stop in between must not leave one that names images which are gone.
        for (const name of ['grid.json', 'grid.json.tmp', ...copied, 'template.json']) await quietly(() => unlinkWithRetry(join(dir, name)))
        await quietly(() => rmdirWithRetry(dir))
      }
      throw e
    }
    // Nothing is awaited from here on: now it is a running sweep, which a cancel reaches through cancel(id) and a stopped
    // first server ends as one. Until now both ended the start.
    this.pendingStart = null
    this.startingId = null
    this.jobs.push(ctx)
    // ComfyUI only says in its log that it skipped LoRA weights, and only the own server's log is seen.
    if (conn.own) this.watchLoraLog(ctx)
    this.emitJob(ctx)
    const snapshot = structuredClone(job)
    ctx.ended = this.run(ctx)
    return snapshot
  }

  // ---------------------------------------------------------------- add to this sweep

  /** What "Add to this sweep" would copy and make, what stops it and what the user has to agree to. Changes nothing. */
  async addPlan(id: unknown, changes: unknown): Promise<GridAddPlan> {
    const busy = this.busyReason()
    const c = await this.checkAdd(this.cleanId(id), changes)
    const blocks = busy && c.source.status !== 'running' && !this.deleting.has(c.source.id) ? [busy, ...c.blocks] : c.blocks
    return {
      cells: c.takes.length,
      reused: c.takes.filter((t) => t.from !== null).length,
      blocks,
      confirms: c.differences.map(({ code, message }) => ({ code, message }))
    }
  }

  /** "Add to this sweep": a new sweep made from a saved one. What exists already is copied into it; from there on it is a start
   *  like any other. The source is only read. */
  async addTo(id: unknown, changes: unknown, confirmed: unknown): Promise<GridJob> {
    const sourceId = this.cleanId(id)
    const codes = this.cleanCodes(confirmed)
    return this.claimStart(async () => {
      this.checkpoint(null)
      if (this.deleting.has(sourceId)) throw new Error('This sweep is being deleted.')
      this.adding = { id: sourceId, abort: null }
      try {
        const old = this.jobs.find((c) => c.job.id === sourceId)
        // A run that was just cancelled may still remove the image it was writing, and stars that are being saved come along.
        await old?.ended
        await old?.writing
        await this.oldGridWrites.get(sourceId)
        const c = await this.checkAdd(sourceId, changes)
        this.checkpoint(null)
        if (c.blocks.length || !c.run || !c.req) throw new Error(c.blocks.join(' '))
        mustAgree(c.differences, codes)
        return await this.launch(c.req, c.templateText, null, c.run, undefined, c)
      } finally {
        this.adding = null
      }
    })
  }

  private async checkAdd(id: string, changes: unknown): Promise<AddCheck> {
    // Asked before anything is awaited, as a start does.
    const connection = this.d.getConnection()
    connection.catch(() => undefined)
    const source = await this.getJob(id)
    if (!source) throw new Error(GRID_UNKNOWN)
    const made = await this.versionsOf(id)
    const out: AddCheck = { source, serverVersion: made.serverVersion || null, appVersion: made.appVersion, templateText: '', req: null, takes: [], blocks: [], differences: [], run: null }
    const no = (why: string): AddCheck => ({ ...out, blocks: [why] })
    if (this.deleting.has(id)) return no('This sweep is being deleted.')
    if (source.status === 'running') return no('This sweep is running. Wait for it to finish or cancel it first.')
    if (source.lanes || source.request.twoGpus) return no(ADD_TWO_CARDS)
    if (!cellsSound(source)) return no(ADD_DAMAGED)
    const scoring = this.d.deleteBlocked?.(id) ?? null
    if (scoring) return no(scoring)
    const dir = join(this.d.gridsDir, id)
    // The workflow as it was when the sweep started, never the file it came from.
    const { json, text, error } = await this.readTemplateFile(join(dir, 'template.json'))
    if (error !== null) return no(`The workflow that was saved with this sweep cannot be used. ${error}`)
    out.templateText = text
    try {
      // The cells are told apart by what the source says of them, so that has to be sound first.
      if (this.validateRequest(source.request).length) return no(ADD_DAMAGED)
      const req = applyAdd(source.request, changes)
      this.tidyRequest(req)
      const usable = await usableImages(source, dir, (name) => IMAGE_NAME.test(name))
      const stars = this.cleanFavourites(source, source.favourites ?? [])
      const find = (blockInputs: string[] | null): Take[] => takesFor(source, usable, stars, req, blockInputs)
      // Also without a server the window can say how many images there would be.
      out.takes = find(null)
      const run = await this.checkRun(req, json, connection, null)
      out.takes = find(run.blockInputs)
      if (!out.takes.some((t) => t.from !== null)) return no(ADD_NOTHING_OLD)
      if (out.takes.every((t) => t.from !== null)) return no(ADD_NOTHING_NEW)
      const shared = sharedFiles(source, req)
      const files = await compareFiles(shared.job, shared.req, this.pagePrompts(req, { ...run, inputs: [] }), run.folders)
      out.blocks = files.blocks
      out.differences = [
        ...appDifferences(made.appVersion, this.d.appVersion, 'new images'),
        ...serverDifferences(source, out.serverVersion, { own: run.conn.own, url: run.url, version: run.conn.version }, 'new images'),
        ...files.differences
      ]
      out.req = req
      out.run = run
    } catch (e) {
      return no((e as Error).message)
    }
    return out
  }

  /** What the record of the new sweep says before anything is copied. Server and versions are those of the source, as when its
   *  missing images are made later: a later look then asks about every difference again. */
  private describeAdded(job: GridJob, { source }: AddCheck): void {
    job.own = source.own
    job.serverUrl = source.serverUrl
    job.continuedFrom = { id: source.id, reused: 0 }
  }

  /** Copies the images that exist already under the names of their new cells, then records them, with the stars and what the
   *  source says about them. `copied` gets every name that may be there, for a start that fails. */
  private async copyImages(ctx: Ctx, { source, takes }: AddCheck, copied: string[]): Promise<void> {
    const { job } = ctx
    const byPlace = new Map(job.cells.map((c) => [`${c.row}:${c.col}`, c]))
    const used: GridCell[] = []
    for (const t of takes) {
      const cell = byPlace.get(`${t.row}:${t.col}`)
      if (t.from === null || !cell) continue
      this.checkpoint(null)
      const from = source.cells[t.from]
      const name = from.file as string
      const bytes = await readFile(join(this.d.gridsDir, source.id, name)).catch(() => null)
      // It was there a moment ago: this image is made like the others.
      if (!bytes || !wholeImage(bytes)) continue
      const file = `c${cell.col}-r${cell.row}${extname(name)}`
      copied.push(file)
      await writeFile(join(ctx.dir, file), bytes, { flush: true }).catch((e: Error) => {
        throw new Error(`The images could not be copied, so nothing was started: ${e.message}`)
      })
      cell.status = 'done'
      cell.file = file
      cell.seconds = typeof from.seconds === 'number' && Number.isFinite(from.seconds) ? from.seconds : null
      cell.reused = true
      used.push(from)
      if (job.request.clips === true && from.clip) await this.copyClip(ctx, cell, join(this.d.gridsDir, source.id), from.clip, copied)
    }
    if (!used.length) throw new Error(ADD_NOTHING_OLD)
    job.continuedFrom = { id: source.id, reused: used.length }
    // Not before: after a crash half way there would be stars and notes about images that are not there.
    const stars = takes.filter((t) => t.starred).map(({ col, row }) => ({ col, row }))
    if (stars.length) job.favourites = stars
    const workflowLoras = Object.values(ctx.template).some((n) => /lora/i.test(String(recOf(n).class_type)))
    const unchecked = job.notes?.some((n) => n.startsWith(LORAS_UNCHECKED)) ? lorasOfSweep(job.request).map((l) => l.name) : []
    // Its own note, about the images still to be made.
    if (job.cells.some((c) => c.clip)) job.notes = job.notes?.map((n) => (n.startsWith(CLIPS_NONE) ? CLIPS_NONE_NEW + n.slice(CLIPS_NONE.length) : n))
    for (const n of carriedNotes(source, used, workflowLoras, unchecked)) {
      const note = carriedClipNote(n, !!ctx.clips, used.some((c) => !c.clip))
      if (note) addNote(job, note)
    }
    await this.persist(ctx).catch((e: Error) => {
      throw new Error(`The grid could not be saved: ${e.message}`)
    })
  }

  /** The clip of a copied image comes along when it is there and whole. Without it the image is copied all the same. */
  private async copyClip(ctx: Ctx, cell: GridCell, from: string, clip: GridCellClip, copied: string[]): Promise<void> {
    const bytes = await readClip(from, clip.file)
    if (!bytes) return
    if (clipBytes(ctx.job.cells) + bytes.length > CLIPS_MAX_BYTES) return addNote(ctx.job, CLIPS_TOO_MANY)
    const file = gridClipName(cell)
    copied.push(file)
    try {
      if (await storeClip(ctx.dir, file, bytes)) cell.clip = { file, bytes: bytes.length, ...(hasSound(bytes) ? { sound: true } : {}) }
    } catch (e) {
      this.noteClip(ctx, e as Error)
    }
  }

  // ---------------------------------------------------------------- the missing images of an old sweep

  /** What "Finish missing images" would do, what stops it and what the user has to agree to. Changes nothing. */
  async finishPlan(id: unknown): Promise<GridFinishPlan> {
    const busy = this.busyReason()
    const c = await this.checkFinish(this.cleanId(id))
    // The sweep's own state says more than "a sweep is running".
    const blocks = busy && c.job.status !== 'running' && !this.deleting.has(c.job.id) ? [busy, ...c.blocks] : c.blocks
    return { missing: c.missing.length, blocks, confirms: c.differences.map(({ code, message }) => ({ code, message })) }
  }

  /**
   * Makes the missing images of a stopped, failed or partly failed sweep, in the same sweep. Everything is checked again and
   * every file is copied before grid.json is written, so a refusal leaves the sweep exactly as it was.
   */
  async finishMissing(id: unknown, confirmed: unknown): Promise<GridJob> {
    const gridId = this.cleanId(id)
    const codes = this.cleanCodes(confirmed)
    const busy = this.busyReason()
    if (busy) throw new BusyError(busy)
    this.checkpoint(null)
    this.starting = true
    this.finishing = { id: gridId, before: null }
    try {
      return await this.finishMissingInner(gridId, codes)
    } finally {
      this.starting = false
      this.finishing = null
    }
  }

  private cleanId(id: unknown): string {
    if (typeof id !== 'string' || !ID_PATTERN.test(id)) throw new Error(GRID_UNKNOWN)
    return id
  }

  private cleanCodes(confirmed: unknown): string[] {
    if (!Array.isArray(confirmed) || confirmed.length > 50 || !confirmed.every((c) => typeof c === 'string')) throw new Error('The confirmed points are not valid.')
    return confirmed as string[]
  }

  private async checkFinish(id: string): Promise<FinishCheck> {
    // Asked before anything is awaited, as a start does.
    const connection = this.d.getConnection()
    connection.catch(() => undefined)
    const job = await this.getJob(id)
    if (!job) throw new Error(GRID_UNKNOWN)
    const made = await this.versionsOf(id)
    const serverVersion = made.serverVersion || null
    const out: FinishCheck = { job, serverVersion, appVersion: made.appVersion, missing: [], blocks: [], differences: [], run: null, prompts: [] }
    const no = (why: string): FinishCheck => ({ ...out, blocks: [why] })
    if (this.deleting.has(id)) return no('This sweep is being deleted.')
    if (job.status === 'running') return no('This sweep is running. Wait for it to finish or cancel it first.')
    if (!cellsSound(job)) return no(FINISH_DAMAGED)
    const dir = join(this.d.gridsDir, id)
    out.missing = await missingCells(job, dir, (name) => IMAGE_NAME.test(name))
    if (!out.missing.length) return no(FINISH_NOTHING)
    if (job.lanes || job.request.twoGpus) return no(FINISH_TWO_CARDS)
    const scoring = this.d.deleteBlocked?.(id) ?? null
    if (scoring) return no(scoring)

    // The workflow as it was when the sweep started, never the file it came from.
    const { json, error } = await this.readTemplateFile(join(dir, 'template.json'))
    if (error !== null) return no(`The workflow that was saved with this sweep cannot be used. ${error}`)
    try {
      const req = structuredClone(job.request)
      this.tidyRequest(req)
      const run = await this.checkRun(req, json, connection, null)
      out.prompts = this.pagePrompts(req, { ...run, inputs: [] })
      const files = await compareFiles(job, req, out.prompts, run.folders)
      out.blocks = files.blocks
      out.differences = [
        ...appDifferences(made.appVersion, this.d.appVersion),
        ...serverDifferences(job, serverVersion, { own: run.conn.own, url: run.url, version: run.conn.version }),
        ...files.differences
      ]
      out.run = run
    } catch (e) {
      return no((e as Error).message)
    }
    return out
  }

  private async finishMissingInner(id: string, confirmed: string[]): Promise<GridJob> {
    const old = this.jobs.find((c) => c.job.id === id)
    // A run that was just cancelled may still remove the image it was writing.
    await old?.ended
    // Stars that are being saved come first. No new ones are taken from here on (see setFavourites).
    await old?.writing
    await this.oldGridWrites.get(id)
    const c = await this.checkFinish(id)
    if (c.blocks.length || !c.run) throw new Error(c.blocks.join(' '))
    mustAgree(c.differences, confirmed)
    const { run } = c

    let inputs: InputRename[] = []
    if (run.folders) {
      const staged = await stageInputs(c.prompts, run.folders)
      checkStagedInputs(c.job, staged.records)
      inputs = staged.renames
    }
    const forClips = await this.stageClips(c.job.request, run, inputs)
    inputs = forClips.inputs
    const dir = join(this.d.gridsDir, id)
    const file = join(dir, 'grid.json')
    const saved = await readFile(file)

    // Looked at last: nothing is awaited between this and the write.
    this.checkpoint(null)
    const scoring = this.d.deleteBlocked?.(id) ?? null
    if (scoring) throw new Error(scoring)
    const ctx: Ctx = {
      job: resumedJob(c.job, c.missing, this.now(), [...run.notes, ...forClips.notes]),
      dir,
      template: run.template,
      info: run.info,
      // The ones the finished images were made with. Others now are told in the notes, and asked about again next time.
      serverVersion: c.serverVersion,
      appVersion: c.appVersion,
      blockInputs: run.blockInputs,
      serverNames: run.serverNames,
      inputs,
      lanes: [newLane(0, run.client, run.conn.own, null)],
      writing: Promise.resolve(),
      finishPromise: null,
      cancelling: null,
      refs: new Map(),
      refError: null,
      stopLog: null,
      clips: forClips.clips ? { ...forClips.clips, bytes: 0 } : null,
      later: { note: laterNote(c.differences) }
    }
    if (ctx.clips) ctx.clips.bytes = clipBytes(ctx.job.cells)
    this.finishing = { id, before: c.job }
    try {
      await this.persist(ctx)
    } catch (e) {
      await quietly(() => unlinkWithRetry(`${file}.tmp`))
      throw new Error(`The sweep could not be saved, so nothing was changed: ${(e as Error).message}`)
    }
    if (this.closing) {
      // Nothing was sent yet: the sweep is put back as it was.
      await quietly(async () => {
        await writeFile(`${file}.tmp`, saved, { flush: true })
        await renameWithRetry(`${file}.tmp`, file)
      })
      this.checkpoint(null)
    }
    // Nothing is awaited from here on. The new one takes the old one's place, so every lookup by id finds the one that runs.
    this.jobs = [...this.jobs.filter((j) => j.job.id !== id), ctx]
    if (run.conn.own) this.watchLoraLog(ctx)
    this.emitJob(ctx)
    const snapshot = structuredClone(ctx.job)
    ctx.ended = this.run(ctx)
    return snapshot
  }

  // ---------------------------------------------------------------- running

  /**
   * Counts the LoRA weights ComfyUI reports as not loaded, on every server of the sweep, until ctx.stopLog. The lines name
   * no job, so another job on the same server (a merge, say) counts too; the text the user sees says so.
   */
  private watchLoraLog(ctx: Ctx): void {
    const sources: Array<(listener: (text: string) => void) => () => void> = []
    if (this.d.onServerLog) sources.push(this.d.onServerLog)
    const second = this.d.second
    if (ctx.lanes.length > 1 && second) {
      sources.push((listener) => {
        second.on('log', listener)
        return () => {
          second.off('log', listener)
        }
      })
    }
    // A diffusion model has no text encoder, so those keys are always left out (as a merge does).
    const { axis, recipe } = ctx.job.request
    const countTextEncoder = axis.kind !== 'modelFile' && recipe.kind === 'checkpoint'
    // One reader per server: their logs must not be joined in the middle of a line.
    const readers = sources.map(() => new LoraLogReader())
    // The missing images of an old sweep: the same weights are reported again, so the larger count is kept, not the sum.
    const before = Number(ctx.job.loraNotLoaded?.count) || 0
    const count = (): void => {
      const all = readers.flatMap((r) => [...r.keys]).filter((k) => countTextEncoder || !isTextEncoderLoraKey(k))
      const keys = [...new Set(all)]
      if (keys.length > before) ctx.job.loraNotLoaded = { count: keys.length, sample: keys.slice(0, 5) }
    }
    const offs = sources.map((subscribe, i) =>
      subscribe((text) => {
        const had = readers[i].keys.size
        readers[i].feed(text)
        if (readers[i].keys.size > had) count()
      })
    )
    ctx.stopLog = () => {
      ctx.stopLog = null
      for (const off of offs) off()
      for (const r of readers) r.flush()
      count()
    }
  }

  private persist(ctx: Ctx, job: GridJob = ctx.job): Promise<void> {
    const version = gridRecordVersion(job.request)
    const record: GridRecord = { ...(version !== undefined ? { version } : {}), app: 'RulZ Model Merger', appVersion: ctx.appVersion, serverVersion: ctx.serverVersion, job: structuredClone(job) }
    const text = `${JSON.stringify(record, null, 2)}\n`
    const file = join(ctx.dir, 'grid.json')
    const tmp = `${file}.tmp`
    const next = ctx.writing.then(async () => {
      // On the disk (flush) before it takes the old one's place, or a power cut could leave an empty record. That is once per
      // image and at the start and end, never per progress step.
      await writeFile(tmp, text, { encoding: 'utf8', flush: true })
      // A reader (a virus scanner, the indexer) can hold the old file for a moment.
      await renameWithRetry(tmp, file)
    })
    ctx.writing = next.catch(() => undefined)
    return next
  }

  private async safePersist(ctx: Ctx, job: GridJob = ctx.job): Promise<void> {
    try {
      await this.persist(ctx, job)
    } catch {
      /* the folder may be gone; the run goes on */
    }
  }

  private openSocket(ctx: Ctx, lane: Lane): void {
    const clientId = `rulz-model-merger-${ctx.job.id}`
    lane.ws = lane.client.openEvents(clientId, {
      onExecuting: (p) => {
        if (!lane.promptId || p.promptId !== lane.promptId || !p.node) return
        this.setProgress(ctx, lane, { node: this.classOf(lane, p.node), value: 0, max: 0 }, true)
      },
      onProgress: (p) => {
        if (!lane.promptId || p.promptId !== lane.promptId) return
        const node = (p.node ? this.classOf(lane, p.node) : null) ?? this.progressOf(ctx, lane)?.node ?? null
        this.setProgress(ctx, lane, { node, value: p.value, max: p.max }, false)
      },
      onSuccess: (id) => {
        lane.outcomes.set(id, { ok: true, message: '' })
        wakeUp(lane)
      },
      onError: (p) => {
        lane.outcomes.set(p.promptId, { ok: false, message: p.message, nodeId: p.nodeId })
        wakeUp(lane)
      },
      onClose: () => wakeUp(lane)
    })
  }

  private classOf(lane: Lane, nodeId: string): string | null {
    const c = recOf(lane.lastPrompt)[nodeId]
    const t = recOf(c).class_type
    return typeof t === 'string' ? t : null
  }

  private progressOf(ctx: Ctx, lane: Lane): GridProgress | null {
    return ctx.job.lanes ? ctx.job.lanes[lane.index].progress : ctx.job.progress
  }

  /** `job.progress` is the first lane's (the only one on one card); on two cards each lane also has its own. */
  private putProgress(ctx: Ctx, lane: Lane, progress: GridProgress | null): void {
    if (lane.index === 0) ctx.job.progress = progress
    if (ctx.job.lanes) ctx.job.lanes[lane.index].progress = progress
  }

  private setProgress(ctx: Ctx, lane: Lane, progress: GridProgress, force: boolean): void {
    if (lane.cancelled || ctx.job.status !== 'running') return
    this.putProgress(ctx, lane, progress)
    const t = this.now()
    if (!force && t - lane.lastProgressAt < (this.d.progressIntervalMs ?? 200)) return
    lane.lastProgressAt = t
    this.emitJob(ctx)
  }

  /**
   * Cells in run order: column by column, then Y value, then page, so every prompt or seed of one merge runs one after the
   * other and ComfyUI keeps the merged model. Without a second setting that is column, then row. On two cards each server runs
   * its own pages in this order, so it too makes every merge once.
   */
  private order(job: GridJob, pages: ReadonlySet<number> | null): GridCell[] {
    const key = (c: GridCell): { yi: number; page: number } => gridRowParts(job.request, c.row)
    return job.cells
      .filter((c) => pages === null || pages.has(key(c).page))
      .sort((a, b) => {
        const ka = key(a)
        const kb = key(b)
        return a.col - b.col || ka.yi - kb.yi || ka.page - kb.page
      })
  }

  private async run(ctx: Ctx): Promise<void> {
    await Promise.all(ctx.lanes.map((lane) => this.runLane(ctx, lane)))
    // A lane without an outcome was stopped: by a cancel or a failure that ends the sweep itself, or by the app closing.
    const [first, second] = ctx.lanes
    if (first.outcome !== 'done') return
    if (second && second.outcome === null && !second.cancelled) return
    // The second card was stopped by a cancel that did not reach the first one, which then went on to its end.
    await this.finish(ctx, second?.cancelled ? 'cancelled' : 'done', null)
  }

  /** Renders one server's part. Never rejects; how it ended is in lane.outcome. */
  private async runLane(ctx: Ctx, lane: Lane): Promise<void> {
    const job = ctx.job
    try {
      this.openSocket(ctx, lane)
      // A new sweep has only pending cells; when missing images are made, or some were copied, the finished ones are left alone.
      for (const cell of this.order(job, lane.pages).filter((c) => c.status === 'pending')) {
        // A cancel in progress holds the next cell back; if it fails the run goes on, if it works the run ends.
        while (lane.cancelRequested && !lane.cancelled) await sleep(5)
        if (lane.cancelled || this.closing) return
        const keepClip = await this.runCell(ctx, lane, cell)
        if (lane.cancelled) {
          // It keeps nothing now and only removes ComfyUI's copy.
          await keepClip?.()
          return
        }
        await this.safePersist(ctx)
        this.emitJob(ctx)
        // Only now, with the image safe: a clip can take a moment, and it may fail.
        if (!keepClip) continue
        await this.clipJob(keepClip().then(() => (lane.cancelled ? undefined : this.safePersist(ctx))))
        if (lane.cancelled) return
        this.emitJob(ctx)
      }
      if (job.lanes) {
        await this.renderLaneReferences(ctx, lane)
        if (lane.cancelled) return
        this.endLane(ctx, lane, 'done', null)
      }
      lane.outcome = 'done'
    } catch (e) {
      if (lane.cancelled) return
      const message = (e as Error).message
      // failSweep does this for both cards.
      if (!job.lanes || lane.index !== 0) this.dropPrompt(lane)
      if (!job.lanes) await this.finish(ctx, 'error', message)
      // The app stops both servers when it closes: that is no loss.
      else if (this.closing) return
      else if (lane.index === 0) await this.failSweep(ctx, message)
      else await this.loseSecond(ctx, lane, message)
    } finally {
      lane.ws?.close()
      lane.ws = null
    }
  }

  /**
   * The lane ends without a cancel (its connection is lost, or the other server is gone), but its server may still be there and
   * render: the prompt it was sent is taken back. Tried once in the background, with the timeouts of the client, so the end of
   * the sweep neither waits for it nor depends on it.
   */
  private dropPrompt(lane: Lane): void {
    void stopPrompt(lane, lane.own).catch(() => undefined)
  }

  // ---------------------------------------------------------------- two cards: the end of a lane

  /** Shows how one card's part ended. */
  private endLane(ctx: Ctx, lane: Lane, status: GridLane['status'], error: string | null): void {
    const state = ctx.job.lanes?.[lane.index]
    if (!state || ctx.job.status !== 'running') return
    state.status = status
    state.error = error
    this.putProgress(ctx, lane, null)
    this.emitJob(ctx)
  }

  /** The cells of a lane that never finished. */
  private unfinished(ctx: Ctx, lane: Lane): GridCell[] {
    return this.order(ctx.job, lane.pages).filter((c) => c.status === 'pending' || c.status === 'running')
  }

  /** The first server is gone: the sweep ends in error and nothing goes on on the second card. */
  private async failSweep(ctx: Ctx, message: string): Promise<void> {
    if (ctx.finishPromise) return ctx.finishPromise
    for (const lane of ctx.lanes) lane.cancelled = true
    for (const lane of ctx.lanes) this.dropPrompt(lane)
    const done = this.finish(ctx, 'error', message)
    for (const lane of ctx.lanes) wakeUp(lane)
    await done
  }

  /** The second server is gone: its cells that never finished say so, the first card goes on with its own pages. */
  private async loseSecond(ctx: Ctx, lane: Lane, message: string): Promise<void> {
    const name = ctx.job.lanes?.[lane.index].card.name ?? 'the second card'
    const state = this.d.second?.state()
    const why = state?.status === 'error' && state.error ? state.error.split('\n')[0] : message
    const reason = `The second server (${name}) was lost: ${why}`
    lane.outcome = 'lost'
    if (ctx.finishPromise) return
    ctx.refError ??= 'The second server was lost, so Model A alone could not be rendered for its pages.'
    for (const c of this.unfinished(ctx, lane)) {
      c.status = 'error'
      c.error = reason
    }
    this.endLane(ctx, lane, 'error', reason)
    // It may only have stopped answering: ending it makes sure no prompt of it goes on.
    this.releaseSecond()
    await this.safePersist(ctx)
  }

  /**
   * Model A alone for the lane's pages, on its own card. The images only count once both cards made theirs (keepReferences), and
   * a failure here is told on the job and never fails the sweep.
   */
  private async renderLaneReferences(ctx: Ctx, lane: Lane): Promise<void> {
    const req = ctx.job.request
    const state = ctx.job.lanes?.[lane.index]
    if (!state || !req.twoGpus?.references || req.axis.kind === 'modelFile' || ctx.refError !== null) return
    if (!this.order(ctx.job, lane.pages).some((c) => c.status === 'done')) {
      ctx.refError = `No image worked on ${state.card.name}, so Model A alone was not rendered.`
      return
    }
    state.phase = 'references'
    this.putProgress(ctx, lane, null)
    this.emitJob(ctx)
    const recipe = pureARecipe(req.recipe)
    try {
      for (const page of state.pages) {
        while (lane.cancelRequested && !lane.cancelled) await sleep(5)
        // The other card's part failed or was stopped: the set can no longer be complete.
        if (lane.cancelled || ctx.refError !== null || ctx.lanes.some((l) => l.cancelled)) return
        if (this.closing) throw new Error('The app was closed.')
        const row = gridRowOf(req, page, 0)
        const prompt = applyInputNames(this.tpl().buildGridPrompt(ctx.template, ctx.info, recipe, gridCellPrompt(req, row), gridCellSeed(req, row)), ctx.inputs)
        lane.promptId = null
        lane.lastPrompt = prompt
        const r = await renderPrompt(lane, prompt, new Set(ctx.info.imageOutputs), `rulz-model-merger-${ctx.job.id}`, {
          pollMs: this.d.pollMs,
          historyRetryMs: this.d.historyRetryMs
        })
        if (r.status === 'cancelled' || lane.cancelled) return
        if (r.status === 'error') throw new Error(r.message)
        const temp = referenceTempName(page, r.ext)
        const failed = await writeFile(join(ctx.dir, temp), r.bytes).then(
          () => null,
          (e: Error) => e
        )
        if (failed || lane.cancelled) {
          await quietly(() => unlinkWithRetry(join(ctx.dir, temp)))
          if (lane.cancelled) return
          throw failed as Error
        }
        ctx.refs.set(page, { temp, file: referenceName(page, r.ext), card: { ...state.card } })
      }
    } catch (e) {
      ctx.refError ??= `Model A alone could not be rendered on ${state.card.name}: ${(e as Error).message}`
      // The server may only be silent: its prompt should not go on unseen.
      if (e instanceof ConnectionLost) this.dropPrompt(lane)
    }
  }

  /** Records the reference images when every page has one, else removes what was rendered. Never rejects. */
  private async keepReferences(ctx: Ctx, status: 'done' | 'error' | 'cancelled'): Promise<void> {
    const { job } = ctx
    if (!job.lanes || !job.request.twoGpus?.references || job.request.axis.kind === 'modelFile') return
    const refs = Array.from({ length: gridPageCount(job.request) }, (_, page) => ctx.refs.get(page)).filter((r) => r !== undefined)
    let error = ctx.refError
    if (error === null && status === 'done' && refs.length === gridPageCount(job.request)) {
      const render: PureARender = {
        files: refs.map((r) => r.file),
        serverUrl: job.serverUrl,
        serverVersion: ctx.serverVersion,
        renderedAt: this.now(),
        cards: refs.map((r) => r.card)
      }
      try {
        await placeReferences(this.store, ctx.dir, job, refs.map((r) => r.temp), render)
        return
      } catch (e) {
        error = (e as Error).message
      }
    }
    for (const r of refs) await quietly(() => unlink(join(ctx.dir, r.temp)))
    job.referencesError = error ?? 'The sweep was stopped before Model A alone was rendered for every page.'
  }

  /** Writes the final state to grid.json first, then shows it, so a reader of the folder never sees an older state. */
  private async finish(ctx: Ctx, status: 'done' | 'error' | 'cancelled', error: string | null): Promise<void> {
    if (ctx.finishPromise) return ctx.finishPromise
    if (ctx.job.status !== 'running') return
    ctx.finishPromise = ctx.lanes.length > 1 ? this.finishBoth(ctx, status, error) : this.finishInner(ctx, status, error)
    return ctx.finishPromise
  }

  /** Two cards: the second server is stopped whatever happens to the files. */
  private async finishBoth(ctx: Ctx, status: 'done' | 'error' | 'cancelled', error: string | null): Promise<void> {
    if (status !== 'done') this.releaseSecond()
    try {
      await this.keepReferences(ctx, status)
      await this.finishInner(ctx, status, error)
    } finally {
      this.releaseSecond()
    }
  }

  private async finishInner(ctx: Ctx, status: 'done' | 'error' | 'cancelled', error: string | null): Promise<void> {
    const job = ctx.job
    // Before the copy below, so the count is in what is saved.
    ctx.stopLog?.()
    const next = structuredClone(job)
    if (status !== 'done') cancelUnfinished(next)
    next.status = status === 'done' && next.cells.every((c) => c.status === 'error') ? 'error' : status
    next.error = next.status === 'error' && error === null ? 'Every cell failed.' : error
    next.finishedAt = this.now()
    next.progress = null
    for (const l of next.lanes ?? []) {
      l.progress = null
      if (l.status === 'running') l.status = status
    }
    await this.safePersist(ctx, next)
    Object.assign(job, next)
    this.emitJob(ctx)
  }

  /** The prompts of one page's cells, as they are sent. That is enough to see what a sweep uses: the pages differ only in the
   *  prompt text and the seed. */
  private pagePrompts(req: GridRequest, f: Pick<Ctx, 'template' | 'info' | 'blockInputs' | 'serverNames' | 'inputs'>): Array<Record<string, unknown>> {
    const prompts: Array<Record<string, unknown>> = []
    for (let row = 0; row < gridYCount(req); row++) {
      for (let col = 0; col < req.axis.values.length; col++) {
        try {
          prompts.push(this.cellPrompt(req, f, { col, row }))
        } catch {
          /* a cell that cannot be built fails on its own */
        }
      }
    }
    return prompts
  }

  /** The prompt of one cell; with `clip` one that also saves its clip. Throws a plain message when the cell has no value or the
   *  workflow does not fit. */
  private cellPrompt(req: GridRequest, f: Pick<Ctx, 'template' | 'info' | 'blockInputs' | 'serverNames' | 'inputs'>, cell: GridCellRef, clip?: ClipNodes): Record<string, unknown> {
    const axis = req.axis
    if (axis.kind === 'modelFile') {
      const model = axis.models?.[Math.round(axis.values[cell.col])]
      if (!model) throw new Error('This column has no model file.')
      const name = f.serverNames.get(model) ?? model
      return applyInputNames((this.tpl().buildModelFilePrompt ?? buildModelFilePrompt)(f.template, f.info, name, gridCellPrompt(req, cell.row), gridCellSeed(req, cell.row), clip), f.inputs)
    }
    const yi = gridRowParts(req, cell.row).yi
    const missing = (v: unknown): boolean => typeof v !== 'number' || !Number.isFinite(v)
    if (missing(axis.values[cell.col])) throw new Error('This column has no value.')
    if (axis.kind === 'loraFile' && !axis.loraFiles?.[Math.round(axis.values[cell.col])]) throw new Error('This column has no LoRA file.')
    if (req.axisY && missing(req.axisY.values[yi])) throw new Error('This row has no value.')
    let recipe = recipeForCell(req, cell)
    if (recipe.mode === 'blocks' && f.blockInputs) recipe = completeBlocks(recipe, f.blockInputs)
    return applyInputNames(this.tpl().buildGridPrompt(f.template, f.info, recipe, gridCellPrompt(req, cell.row), gridCellSeed(req, cell.row), clip), f.inputs)
  }

  // ---------------------------------------------------------------- clips

  /** Work with clip files that a quit waits for. */
  private clipJob<T>(work: Promise<T>): Promise<T> {
    this.clipWork.add(work)
    const done = (): void => void this.clipWork.delete(work)
    work.then(done, done)
    return work
  }

  /** The app closes, and its servers are stopped: waits for the clip being fetched and removes what is left in ComfyUI's folder. */
  async clipsIdle(): Promise<void> {
    while (this.clipWork.size > 0) await Promise.allSettled([...this.clipWork])
    for (const c of [...this.serverClips]) if (await removeServerClip(c)) this.serverClips.delete(c)
  }

  /** The own server (or the second one) is about to start in this base folder: clips a crash left there go. Never while a sweep
   *  runs, which may still fetch one. */
  async removeOldClips(base: string, path?: OwnFolders['path']): Promise<void> {
    if (!this.jobs.some((c) => c.job.status === 'running')) await removeOldServerClips(base, path)
  }

  /** One failed clip is told once per sweep, a limit too. */
  private noteClip(ctx: Ctx, e: Error): void {
    if (e instanceof ClipLeftOut) addNote(ctx.job, e.message)
    else if (!(ctx.job.notes ?? []).some((n) => n.startsWith(CLIP_FAILED))) addNote(ctx.job, clipFailedNote(e.message))
  }

  /**
   * Removes a clip from ComfyUI's output folder. `lane`: its prompt was given up (a cancel, a lost connection), so ComfyUI may
   * still be writing the file; it is removed once the server no longer works on that prompt or is gone.
   */
  private async dropServerClip(c: ServerClip, lane?: Lane): Promise<void> {
    const promptId = lane?.promptId ?? null
    let silent = 0
    for (let look = 0; look < 200; look++) {
      if (look > 0) await Promise.race([sleep(this.d.pollMs ?? 3000), this.closed])
      // clipsIdle does it, after the servers were stopped.
      if (this.closing) return
      if (lane && promptId) {
        try {
          const q = await lane.client.queue()
          silent = 0
          if (q.running.includes(promptId) || q.pending.includes(promptId)) continue
        } catch {
          if (++silent < 3) continue
        }
      }
      if (await removeServerClip(c)) {
        // The server did not say that it is done with it: a file it still writes goes when the app closes.
        if (silent < 3) this.serverClips.delete(c)
        return
      }
    }
  }

  /** Before one more prompt for the same cell: false when the sweep was stopped. */
  private async mayGoOn(lane: Lane): Promise<boolean> {
    while (lane.cancelRequested && !lane.cancelled) await sleep(5)
    if (lane.cancelled || this.closing) return false
    lane.promptId = null
    return true
  }

  private render(ctx: Ctx, lane: Lane, prompt: Record<string, unknown>, extras?: Set<string>): Promise<RenderOutcome> {
    lane.lastPrompt = prompt
    return renderPrompt(lane, prompt, new Set(ctx.info.imageOutputs), `rulz-model-merger-${ctx.job.id}`, { pollMs: this.d.pollMs, historyRetryMs: this.d.historyRetryMs }, extras)
  }

  /** Makes a cell's image together with its clip. `plain`: the prompt of the image alone. */
  private async renderWithClip(ctx: Ctx, lane: Lane, cell: GridCell, plain: Record<string, unknown>, sound: boolean): Promise<ClipTry> {
    const { server, folders, fpsLink } = ctx.clips as ClipPlan
    const clip = newServerClip(lane.index === 0 ? folders : secondFolders(folders))
    const prompt = this.cellPrompt(ctx.job.request, ctx, cell, { ...server, prefix: clip.prefix, fpsLink, sound })
    this.serverClips.add(clip)
    let rendered: RenderOutcome | null = null
    try {
      rendered = await this.render(ctx, lane, prompt, new Set(Object.keys(prompt).filter((id) => !(id in plain))))
      return { clip, rendered }
    } finally {
      // Given up, or lost: nobody waits for this clip any more.
      if (!rendered || rendered.status === 'cancelled' || lane.cancelled) void this.clipJob(this.dropServerClip(clip, lane))
      else if (rendered.status === 'error') void this.clipJob(this.dropServerClip(clip))
    }
  }

  /**
   * A clip with sound failed because of `why`. That may be all about the sound (a video without a sound track, say), so it is made
   * once more without. When that works the rest of the sweep goes without sound; when not, no later cell tries it. Null: not tried.
   */
  private async renderSilent(ctx: Ctx, lane: Lane, cell: GridCell, plain: Record<string, unknown>, why: string): Promise<ClipTry | null> {
    const clips = ctx.clips as NonNullable<Ctx['clips']>
    // The other card may have found out about the sound while this clip was made with it.
    if (clips.sound && clips.silentFailed) return null
    if (!(await this.mayGoOn(lane))) return null
    const made = await this.renderWithClip(ctx, lane, cell, plain, false)
    const { rendered } = made
    if (lane.cancelled || rendered.status === 'cancelled') return made
    // An error may be about the image just as well: the caller finds out.
    if (rendered.status === 'error') return made
    if (rendered.extraError !== undefined) clips.silentFailed = true
    else if (clips.sound) {
      clips.sound = false
      addNote(ctx.job, clipsMutedNote(why))
    }
    return made
  }

  /** Copies the clip of a finished cell into the sweep's folder. `silent`: makes it once more without its sound. Never rejects, and
   *  never changes the cell's image. */
  private async keepClip(ctx: Ctx, lane: Lane, cell: GridCell, from: ServerClip, extraError: string | undefined, silent: ((why: string) => Promise<ClipTry | null>) | null): Promise<void> {
    const clips = ctx.clips as NonNullable<Ctx['clips']>
    const stopped = (): boolean => lane.cancelled || this.closing
    let taken = 0
    try {
      if (extraError !== undefined) {
        // A quit does not wait for a server that has stopped.
        const again = stopped() ? null : await Promise.race([silent?.(extraError), this.closed])
        if (stopped()) return
        if (again?.rendered.status !== 'ok' || again.rendered.extraError !== undefined) {
          // The same image was made before, so an error is about the clip.
          if (again?.rendered.status === 'error' && again.rendered.extra) clips.silentFailed = true
          // What it saved of the clip before it failed.
          if (again?.rendered.status === 'ok') void this.clipJob(this.dropServerClip(again.clip))
          throw new Error(extraError)
        }
        // Its image is the one that is kept already.
        void this.clipJob(this.dropServerClip(from))
        from = again.clip
      }
      if (stopped()) return
      const bytes = await fetchServerClip(from, CLIPS_MAX_BYTES - clips.bytes)
      // Counted before anything else is awaited: the other card keeps clips too.
      if (clips.bytes + bytes.length > CLIPS_MAX_BYTES) throw new ClipLeftOut(CLIPS_TOO_MANY)
      taken = bytes.length
      clips.bytes += taken
      const file = gridClipName(cell)
      if (!(await storeClip(ctx.dir, file, bytes, stopped))) return
      cell.clip = { file, bytes: bytes.length, ...(hasSound(bytes) ? { sound: true } : {}) }
    } catch (e) {
      if (!stopped()) this.noteClip(ctx, e as Error)
      // The server may only be silent: what it was sent should not hold up the next image.
      if (e instanceof ConnectionLost) this.dropPrompt(lane)
    } finally {
      if (!cell.clip) clips.bytes -= taken
      void this.clipJob(this.dropServerClip(from))
    }
  }

  // ---------------------------------------------------------------- one cell

  /** Makes one image. Returns what is left to do for its clip, once the image is recorded. */
  private async runCell(ctx: Ctx, lane: Lane, cell: GridCell): Promise<(() => Promise<void>) | null> {
    const job = ctx.job
    const started = this.now()
    lane.promptId = null
    this.putProgress(ctx, lane, null)
    cell.status = 'running'
    this.emitJob(ctx)
    const fail = (message: string): void => {
      cell.status = 'error'
      cell.error = message
    }
    let prompt: Record<string, unknown>
    try {
      prompt = this.cellPrompt(job.request, ctx, cell)
    } catch (e) {
      fail((e as Error).message)
      return null
    }
    lane.lastPrompt = prompt
    if (lane.cancelled) return null
    let rendered: RenderOutcome
    let clip: ServerClip | null = null
    let silent: ((why: string) => Promise<ClipTry | null>) | null = null
    if (ctx.clips && !lane.noClips) {
      if (ctx.clips.sound) silent = (why) => this.renderSilent(ctx, lane, cell, prompt, why)
      let made = await this.renderWithClip(ctx, lane, cell, prompt, ctx.clips.sound)
      if (made.rendered.status === 'error' && made.rendered.extra && !lane.cancelled) {
        // The clip's part may be all that is wrong: first only its sound is left out, then all of it.
        const why = made.rendered.message
        const quiet = (await silent?.(why)) ?? null
        made = quiet ?? made
        silent = null
        if (made.rendered.status === 'error' && !lane.cancelled) {
          const refused = lane.promptId === null
          if (!(await this.mayGoOn(lane))) return null
          const plain = await this.render(ctx, lane, prompt)
          if (plain.status === 'ok') {
            lane.noClips = refused
            if (quiet?.rendered.status === 'error' && quiet.rendered.extra) ctx.clips.silentFailed = true
            this.noteClip(ctx, new Error(why))
          }
          made = { ...made, rendered: plain }
          clip = null
        } else clip = made.clip
      } else if (made.rendered.status === 'ok') clip = made.clip
      rendered = made.rendered
    } else rendered = await this.render(ctx, lane, prompt)
    // A lane that was stopped meanwhile: the end of the sweep has recorded this cell already, so nothing about it may change.
    if (rendered.status === 'cancelled' || lane.cancelled) return null
    if (rendered.status === 'error') {
      fail(rendered.message)
      return null
    }
    const bytes = rendered.bytes
    const file = `c${cell.col}-r${cell.row}.${rendered.ext}`
    // On the disk (flush) before grid.json calls the cell done: after a stop half way the cell is not done and is made again.
    const failed = await writeFile(join(ctx.dir, file), bytes, { flush: true }).then(
      () => null,
      (e: Error) => e
    )
    // Stopped while it was written, or written in part: no file stays that grid.json does not name.
    if (failed || lane.cancelled) {
      await quietly(() => unlinkWithRetry(join(ctx.dir, file)))
      if (failed && !lane.cancelled) fail(`The image could not be saved: ${failed.message}`)
      if (clip) void this.clipJob(this.dropServerClip(clip))
      return null
    }
    cell.status = 'done'
    cell.file = file
    cell.error = null
    cell.seconds = Math.max(0, Math.round(((this.now() - started) / 1000) * 10) / 10)
    if (ctx.later) {
      cell.madeAt = this.now()
      // Only once an image was really made that way.
      if (ctx.later.note) addNote(job, ctx.later.note)
    }
    if (ctx.firstNote) addNote(job, ctx.firstNote)
    this.putProgress(ctx, lane, null)
    // The clip of a lost image, when this one replaces it.
    if (ctx.later) await quietly(() => unlink(join(ctx.dir, gridClipName(cell))))
    if (!clip) return null
    const [from, { frames, extraError }] = [clip, rendered]
    if (frames > 1) return () => this.keepClip(ctx, lane, cell, from, extraError, silent)
    // A single frame is no video: the image is all of it.
    void this.clipJob(this.dropServerClip(from))
    return null
  }

  // ---------------------------------------------------------------- cancel

  async cancel(id: string): Promise<GridJob> {
    const ctx = this.jobs.find((c) => c.job.id === id)
    if (!ctx) throw new Error('That grid is not running in this session.')
    const job = ctx.job
    if (job.status !== 'running') return structuredClone(job)
    if (ctx.finishPromise) {
      await ctx.finishPromise
      return structuredClone(job)
    }
    if (!ctx.cancelling) {
      ctx.cancelling = this.cancelInner(ctx).finally(() => {
        ctx.cancelling = null
      })
    }
    await ctx.cancelling
    return structuredClone(job)
  }

  /**
   * The run keeps going (it only pauses before queueing the next cell) until the server has been told: `cancelRequested`
   * holds the loop, `cancelled` ends it. A cancel that did not reach the server throws and the run carries on. On two cards
   * each server is told on its own.
   */
  private async cancelInner(ctx: Ctx): Promise<void> {
    // Only the first lane's can fail: the second server is stopped when its prompt cannot be.
    const [failed] = await Promise.all(
      ctx.lanes.map((lane) =>
        this.cancelLane(lane).then(
          () => null,
          (e: Error) => e
        )
      )
    )
    if (failed && ctx.lanes.length === 1) throw failed
    if (failed) {
      if (!ctx.finishPromise) throw await this.halfCancelled(ctx, failed)
      return ctx.finishPromise
    }
    await this.finish(ctx, 'cancelled', null)
    for (const lane of ctx.lanes) {
      lane.ws?.close()
      lane.ws = null
    }
  }

  /** Tells one server to drop the lane's prompt. Rejects when it could not be told; the lane then goes on. */
  private cancelLane(lane: Lane): Promise<void> {
    if (lane.cancelled || lane.outcome !== null) return Promise.resolve()
    lane.cancelRequested = true
    lane.cancelling = (async () => {
      try {
        await stopPrompt(lane, lane.own)
      } catch (e) {
        if (lane.index === 0) {
          lane.cancelRequested = false
          lane.cancelFailed = true
          throw e
        }
        // This server is only here for the sweep: ending it ends the prompt.
        this.releaseSecond()
      }
      lane.cancelled = true
      wakeUp(lane)
    })().finally(() => {
      lane.cancelling = null
    })
    return lane.cancelling
  }

  /** A cancel that did not reach the first card, which goes on; the second card's part stays cancelled. The error to show. */
  private async halfCancelled(ctx: Ctx, failed: Error): Promise<Error> {
    const second = ctx.lanes[1]
    const cards = ctx.job.lanes as GridLane[]
    const told = `The cancel did not reach the server on ${cards[0].card.name}, so that card goes on: ${failed.message}`
    if (!second.cancelled) return new Error(told)
    for (const c of this.unfinished(ctx, second)) c.status = 'cancelled'
    this.endLane(ctx, second, 'cancelled', null)
    this.releaseSecond()
    await this.safePersist(ctx)
    return new Error(`${told} ${cards[1].card.name} was stopped. Cancel again to stop the rest.`)
  }

  // ---------------------------------------------------------------- reading

  /** Grids of this session and earlier ones, newest first. A grid found on disk as running was cut off by closing the app. */
  async list(): Promise<GridJob[]> {
    const byId = new Map<string, GridJob>()
    for (const c of this.jobs) byId.set(c.job.id, structuredClone(c.job))
    let names: string[] = []
    try {
      names = await readdir(this.d.gridsDir)
    } catch {
      names = []
    }
    const todo = names.filter((name) => !byId.has(name) && ID_PATTERN.test(name))
    const read: Array<GridJob | null> = new Array(todo.length).fill(null)
    // Bounded concurrency: hundreds of grids are read in a fraction of the time one after the other takes.
    let nextIndex = 0
    const worker = async (): Promise<void> => {
      while (nextIndex < todo.length) {
        const i = nextIndex++
        read[i] = await this.readRecord(todo[i])
      }
    }
    await Promise.all(Array.from({ length: Math.min(16, todo.length) }, worker))
    for (const job of read) if (job) byId.set(job.id, job)
    return [...byId.values()].sort((a, b) => b.createdAt - a.createdAt)
  }

  /**
   * Fields decide, not the version. A grid with a second setting must have what the pages rely on (known settings with 2 to 8
   * values, a pair that works, one cell for every column and row); one without it only needs block names where a block ratio is.
   * A sweep over LoRA files is always checked in full: a wrong file or slot would put another LoRA in a column.
   */
  private settingsReadable(request: Record<string, unknown>, cells: unknown[]): boolean {
    const blockKeysOk = (a: Record<string, unknown>): boolean => a.kind !== 'blockRatio' || (Array.isArray(a.blockKeys) && a.blockKeys.length > 0 && a.blockKeys.every((k) => typeof k === 'string' && k !== ''))
    const x = recOf(request.axis)
    if (!blockKeysOk(x)) return false
    const loraFile = x.kind === 'loraFile'
    if (request.axisY === undefined && !loraFile) return true
    const KINDS = ['ratio', 'multiplier', 'loraStrength', 'blockRatio']
    const sound = (a: Record<string, unknown>): boolean =>
      typeof a.kind === 'string' &&
      KINDS.includes(a.kind) &&
      Array.isArray(a.values) &&
      a.values.length >= GRID_MIN_VALUES &&
      a.values.length <= GRID_MAX_VALUES &&
      a.values.every((v) => typeof v === 'number' && Number.isFinite(v)) &&
      blockKeysOk(a)
    if (loraFile) {
      const loras = recOf(request.recipe).loras
      const number = (v: unknown): boolean => typeof v === 'number' && Number.isFinite(v)
      if (!Array.isArray(loras) || !loras.map(recOf).every((l) => typeof l.name === 'string' && number(l.strength) && number(l.clipStrength))) return false
      if (loraFileProblems(x as unknown as GridAxis, request.recipe as MergeRecipe).length > 0) return false
    } else if (!sound(x)) return false
    const y = recOf(request.axisY)
    if (request.axisY !== undefined && !sound(y)) return false
    // A LoRA strength down the page needs a LoRA of the recipe to act on (the first setting is not checked: older records stay listed).
    if (y.kind === 'loraStrength') {
      const loras = recOf(request.recipe).loras
      if (typeof y.loraIndex !== 'number' || !Number.isInteger(y.loraIndex) || y.loraIndex < 0 || !Array.isArray(loras) || y.loraIndex >= loras.length) return false
    }
    if (request.axisY !== undefined && axisPairProblem(x as unknown as GridAxis, y as unknown as GridAxis) !== null) return false
    const cols = (x.values as unknown[]).length
    const rows = gridRowCount(request as unknown as GridRequest)
    if (cells.length !== cols * rows) return false
    const seen = new Set<string>()
    for (const c of cells) {
      const { col, row } = recOf(c)
      if (typeof col !== 'number' || typeof row !== 'number' || !Number.isInteger(col) || !Number.isInteger(row)) return false
      if (col < 0 || col >= cols || row < 0 || row >= rows) return false
      seen.add(`${row}:${col}`)
    }
    return seen.size === cells.length
  }

  /**
   * Model A images a sweep on two cards had not recorded yet when the app was closed or crashed. Nothing names them, so they
   * would stay for ever. Called only for a record that still says "running" and is no sweep of this session; the renderer of
   * scores uses the same names, so a folder it works in is left for a later look.
   */
  private async removeCutOffReferences(id: string): Promise<void> {
    if (this.cleaned.has(id)) return
    const dir = join(this.d.gridsDir, id)
    for (const name of await readdir(dir).catch(() => [] as string[])) {
      if (!PURE_A_TEMP_NAME.test(name)) continue
      if (this.d.deleteBlocked?.(id)) return
      await quietly(() => unlink(join(dir, name)))
    }
    this.cleaned.add(id)
  }

  private async readRecord(folder: string): Promise<GridJob | null> {
    try {
      const raw = JSON.parse(await readFile(join(this.d.gridsDir, folder, 'grid.json'), 'utf8')) as unknown
      // A sweep that started while the folder was read is not a cut-off one.
      if (folder === this.startingId) return null
      const live = this.jobs.find((c) => c.job.id === folder)
      if (live) return structuredClone(live.job)
      // Its missing images are about to be made: the new record is written, but nothing runs yet.
      if (this.finishing?.id === folder && this.finishing.before) return structuredClone(this.finishing.before)
      // A grid written by a newer app (or with a version that is no number) is not shown: it may hold things this app cannot read.
      const version = recOf(raw).version
      if (version !== undefined && (typeof version !== 'number' || !(version <= GRID_TWO_GPU_VERSION || version === GRID_LORA_FILE_VERSION))) return null
      const job = recOf(recOf(raw).job) as unknown as GridJob
      if (typeof job.id !== 'string' || job.id !== folder || !Array.isArray(job.cells) || typeof job.status !== 'string') return null
      // The shape the pages rely on; a record that lacks it is skipped rather than shown broken.
      const request = recOf(job.request)
      if (
        typeof job.createdAt !== 'number' ||
        !Number.isFinite(job.createdAt) ||
        job.request === null ||
        typeof job.request !== 'object' ||
        Object.keys(recOf(request.recipe)).length === 0 ||
        !Array.isArray(recOf(request.axis).values) ||
        !Array.isArray(request.prompts) ||
        !job.cells.every((c) => c !== null && typeof c === 'object' && !Array.isArray(c))
      ) {
        return null
      }
      // Version 4 and LoRA files as columns belong together: one without the other is damaged.
      if ((version === GRID_LORA_FILE_VERSION) !== (recOf(request.axis).kind === 'loraFile')) return null
      if (!this.settingsReadable(request, job.cells)) return null
      // Version 3 means two cards, and a sweep over LoRA files (version 4) says so itself: its cards and pages must be sound, or
      // scores could mix images of different cards.
      const twoCards = (typeof version === 'number' && version > GRID_VERSION && version !== GRID_LORA_FILE_VERSION) || request.twoGpus !== undefined || job.lanes !== undefined
      if (twoCards && !twoCardRecordReadable(request, job)) return null
      // Only a hint where it came from: a damaged one is dropped, not the sweep.
      if (job.sourceId !== undefined && !(typeof job.sourceId === 'string' && ID_PATTERN.test(job.sourceId))) delete job.sourceId
      dropDamagedReuse(job, (id) => ID_PATTERN.test(id))
      dropDamagedClips(job)
      if (job.status === 'running') {
        job.status = 'cancelled'
        cancelUnfinished(job)
        job.progress = null
        for (const l of job.lanes ?? []) {
          if (l.status === 'running') l.status = 'cancelled'
          l.progress = null
        }
        if (job.finishedAt === null) job.finishedAt = resumedAtOf(job) || job.createdAt
        if (job.lanes) await this.removeCutOffReferences(folder)
        await removeClipParts(join(this.d.gridsDir, folder))
      }
      return job
    } catch {
      return null
    }
  }

  private async knownFolder(id: string): Promise<string> {
    if (typeof id !== 'string' || !ID_PATTERN.test(id)) throw new Error(GRID_UNKNOWN)
    const dir = join(this.d.gridsDir, id)
    if (this.jobs.some((c) => c.job.id === id)) return dir
    try {
      await stat(join(dir, 'grid.json'))
    } catch {
      throw new Error(GRID_UNKNOWN)
    }
    return dir
  }

  async image(id: string, file: string): Promise<string> {
    if (typeof file !== 'string' || !(IMAGE_NAME.test(file) || PURE_A_NAME.test(file))) throw new Error('That is not a grid image name.')
    const dir = await this.knownFolder(id)
    const bytes = await readFile(join(dir, file))
    const ext = file.slice(file.lastIndexOf('.') + 1).toLowerCase()
    return `data:${MIME[ext] ?? 'image/png'};base64,${bytes.toString('base64')}`
  }

  /** The clip of one cell, for the window to play. Throws a plain message when it is missing or damaged. */
  async clip(id: string, file: string): Promise<Uint8Array> {
    if (typeof file !== 'string' || !CLIP_NAME.test(file)) throw new Error('That is not the name of a clip.')
    const bytes = await readClip(await this.knownFolder(id), file)
    if (!bytes) throw new Error(CLIP_GONE)
    return bytes
  }

  async saveImage(dataUrl: string, suggestedName: string): Promise<string | null> {
    const prefix = 'data:image/png;base64,'
    if (typeof dataUrl !== 'string' || !dataUrl.startsWith(prefix)) throw new Error('Only PNG images can be saved.')
    const b64 = dataUrl.slice(prefix.length)
    if (!/^[A-Za-z0-9+/]*={0,2}$/.test(b64)) throw new Error('The image data is not valid.')
    if (Math.floor((b64.length * 3) / 4) > GRID_SAVE_MAX_BYTES) throw new Error('The image is larger than 64 MB.')
    const stem =
      String(suggestedName ?? '')
        .replace(/\.png$/i, '')
        .replace(/[^A-Za-z0-9 _.-]/g, '_')
        .replace(/^\.+/, '')
        .trim()
        .slice(0, 100) || 'grid'
    const path = await this.d.pickSavePath(`${stem}.png`)
    if (!path) return null
    await writeFile(path, Buffer.from(b64, 'base64'))
    return path
  }

  /** Cells the grid really has, without duplicates, sorted by row then column. */
  private cleanFavourites(job: GridJob, cells: GridCellRef[]): GridCellRef[] {
    const cols = Array.isArray(job.request?.axis?.values) ? job.request.axis.values.length : 0
    const rows = gridRowCount(job.request)
    const seen = new Set<string>()
    const out: GridCellRef[] = []
    for (const c of Array.isArray(cells) ? cells : []) {
      const col = (c as { col?: unknown } | null)?.col
      const row = (c as { row?: unknown } | null)?.row
      if (typeof col !== 'number' || typeof row !== 'number' || !Number.isInteger(col) || !Number.isInteger(row)) continue
      if (col < 0 || col >= cols || row < 0 || row >= rows) continue
      const key = `${row}:${col}`
      if (seen.has(key)) continue
      seen.add(key)
      out.push({ col, row })
    }
    return out.sort((a, b) => a.row - b.row || a.col - b.col)
  }

  /** Saves the starred cells in grid.json and tells listeners (the 'job' event). Rejects for a running or unknown grid. */
  async setFavourites(id: string, cells: GridCellRef[]): Promise<GridJob> {
    const FINISHING = 'The missing images of this grid are about to be made. Wait for them to finish first.'
    if (this.finishing?.id === id) throw new Error(FINISHING)
    if (this.jobs.some((c) => c.job.id === id)) {
      await this.knownFolder(id)
      if (this.finishing?.id === id) throw new Error(FINISHING)
      // Looked up after the wait: the sweep may be a running one by now.
      const ctx = this.jobs.find((c) => c.job.id === id)
      if (!ctx) throw new Error(GRID_UNKNOWN)
      if (ctx.job.status === 'running') throw new Error('This grid is still running. Wait for it to finish first.')
      ctx.job.favourites = this.cleanFavourites(ctx.job, cells)
      await this.persist(ctx)
      this.emitJob(ctx)
      return structuredClone(ctx.job)
    }
    // A grid from an earlier session: rewrite its grid.json, keeping the rest of the record as it is. Calls for the same
    // grid run one after the other (like persist() does for this session's grids), so two of them never write at once.
    // The call takes its place in that queue before anything is awaited, so the queue keeps the order of the calls.
    const previous = this.oldGridWrites.get(id) ?? Promise.resolve()
    const run = previous.then(async () => {
      const dir = await this.knownFolder(id)
      const file = join(dir, 'grid.json')
      let raw: Record<string, unknown>
      try {
        raw = recOf(JSON.parse(await readFile(file, 'utf8')))
      } catch {
        throw new Error(GRID_UNKNOWN)
      }
      const job = await this.readRecord(id)
      if (!job) throw new Error(GRID_UNKNOWN)
      job.favourites = this.cleanFavourites(job, cells)
      const record = { ...raw, job }
      const tmp = `${file}.${++this.seq}.tmp`
      await writeFile(tmp, `${JSON.stringify(record, null, 2)}\n`, { encoding: 'utf8', flush: true })
      await renameWithRetry(tmp, file)
      return job
    })
    const settled = run.then(
      () => undefined,
      () => undefined
    )
    this.oldGridWrites.set(id, settled)
    void settled.then(() => {
      if (this.oldGridWrites.get(id) === settled) this.oldGridWrites.delete(id)
    })
    const job = await run
    const out = structuredClone(job)
    this.emit('job', out)
    return structuredClone(out)
  }

  async openFolder(id: string): Promise<void> {
    const dir = await this.knownFolder(id)
    await this.d.openPath(dir)
  }

  async delete(id: string): Promise<void> {
    if (id === this.startingId) throw new Error('This sweep is starting. Wait for it, or cancel it first.')
    if (id === this.finishing?.id) throw new Error('The missing images of this sweep are about to be made, so it cannot be deleted now. Try again in a moment.')
    if (id === this.adding?.id) throw new Error('The images of this sweep are being copied into a new one, so it cannot be deleted now. Try again in a moment.')
    // The end of a second delete would lift the guard of the first one.
    if (this.deleting.has(id)) throw new Error('This sweep is being deleted.')
    this.deleting.add(id)
    try {
      await this.deleteInner(id)
    } finally {
      this.deleting.delete(id)
    }
  }

  private async deleteInner(id: string): Promise<void> {
    const dir = await this.knownFolder(id)
    if (this.jobs.some((c) => c.job.id === id && c.job.status === 'running')) throw new Error('This grid is still running. Cancel it first.')
    const blocked = this.d.deleteBlocked?.(id) ?? null
    if (blocked) throw new Error(blocked)
    // A folder deleted outside the app is nothing to move to the bin; the sweep only has to leave the list.
    const missing = await stat(dir).then(
      () => false,
      (e: NodeJS.ErrnoException) => e.code === 'ENOENT'
    )
    if (!missing) await this.d.trashItem(dir)
    this.jobs = this.jobs.filter((c) => c.job.id !== id)
  }
}
