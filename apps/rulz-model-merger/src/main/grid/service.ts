// Sample grids: render a merge at several values of one setting (columns) for 1 to 4 prompts (rows) with the user's own
// ComfyUI workflow as the template. Each cell is one ComfyUI prompt (merge + the template's sampler); no model file is
// saved. Cells run one at a time, column by column, so ComfyUI can keep the loaded models between prompts.
//
// Only this app's own prompts are touched: cancelling deletes this grid's pending prompt by id and interrupts by id
// (ComfyUI interrupts only when that id is the running one). The queue is never cleared and models are never freed.
import { EventEmitter } from 'node:events'
import { mkdir, readdir, readFile, rename, stat, writeFile } from 'node:fs/promises'
import { basename, join } from 'node:path'
import type { ServerCapabilities } from '@shared/types'
import {
  GRID_MAX_PROMPTS,
  GRID_MAX_SEEDS,
  GRID_MAX_VALUES,
  GRID_MIN_VALUES,
  GRID_PROMPT_MAX,
  GRID_VERSION,
  axisPairProblem,
  gridCellPrompt,
  gridCellSeed,
  gridRecordVersion,
  gridRowCount,
  gridRowParts,
  ratioHasEffect,
  recipeForCell,
  type GridAxis,
  type GridCell,
  type GridCellRef,
  type GridJob,
  type GridRecord,
  type GridRequest,
  type GridTemplateInfo
} from '@shared/grid'
import type { MergeRecipe } from '@shared/merge'
import { comboOptions, parseCapabilities } from '../comfy/parse'
import type { HistoryEntry, HistoryImage } from '../comfy/client'
import { blockNodeOptions } from '../merge/inspect'
import { completeBlocks, validateRecipe } from '../merge/graph'
import type { MergeClient, MergeConnection } from '../merge/runner'
import { sourcePath } from '../merge/wslFiles'
import { buildGridPrompt, buildModelFilePrompt, checkTemplateForModelFile, checkTemplateForRecipe, inspectTemplate } from './template'

/** The part of ComfyClient the grid uses: the runner's, plus reading an image. */
export interface GridClient extends MergeClient {
  viewImage(img: HistoryImage): Promise<Buffer>
}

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
  /** Minimum milliseconds between progress events. Default 200. */
  progressIntervalMs?: number
}

export const GRID_TEMPLATE_MAX_BYTES = 5 * 1024 * 1024
export const GRID_SAVE_MAX_BYTES = 64 * 1024 * 1024
const IMAGE_NAME = /^c\d+-r\d+\.(png|jpe?g|webp)$/
const ID_PATTERN = /^[A-Za-z0-9_-]+$/
const MAX_SEED = Number.MAX_SAFE_INTEGER

const MIME: Record<string, string> = { png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp' }

class ConnectionLost extends Error {}

/** validateRecipe's messages about a file the server does not list (a recently added file may be missing from a cached list). */
const MISSING_FILE_PROBLEM = /^(Model [ABC] "[\s\S]*" is not in the server's (checkpoints|diffusion models) list\.|LoRA "[\s\S]*" is not in the server's loras list\.)$/

interface Ctx {
  job: GridJob
  client: GridClient
  dir: string
  template: Record<string, unknown>
  info: GridTemplateInfo
  serverVersion: string | null
  blockInputs: string[] | null
  ws: { close(): void } | null
  promptId: string | null
  cancelled: boolean
  /** Outcomes of prompts seen on the websocket, by prompt id. */
  outcomes: Map<string, { ok: boolean; message: string }>
  wake: (() => void) | null
  lastProgressAt: number
  writing: Promise<void>
  finishing: boolean
  finishPromise: Promise<void> | null
  /** A cancel has begun; the run pauses before its next cell. */
  cancelRequested: boolean
  cancelling: Promise<void> | null
  /** The queuePrompt call in flight (never rejects), or the last one. */
  submitting: Promise<void> | null
}

function recOf(v: unknown): Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {}
}

const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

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
      sourcePath('/models', 'diffusion', n)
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

export class GridService extends EventEmitter {
  private jobs: Ctx[] = []
  private starting = false
  private infoCache = new Map<string, { at: number; data: Record<string, unknown> }>()
  /** Bumped by clearObjectInfoCache: a request that was already under way then does not refill the cache. */
  private infoGen = 0
  private seq = 0
  /** Pending favourite writes of grids from earlier sessions, by grid id. */
  private oldGridWrites = new Map<string, Promise<void>>()

  constructor(private readonly d: GridServiceDeps) {
    super()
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

  private emitJob(ctx: Ctx): void {
    this.emit('job', structuredClone(ctx.job))
  }

  /** Forget the cached node lists, for example after the app's own server was restarted (it may have other nodes now). */
  clearObjectInfoCache(): void {
    this.infoCache.clear()
    this.infoGen++
  }

  /** True when objectInfo(url) would answer from the cache. */
  private infoCached(url: string): boolean {
    const hit = this.infoCache.get(url)
    return !!hit && this.now() - hit.at < (this.d.objectInfoTtlMs ?? 60_000)
  }

  private async objectInfo(url: string, client: GridClient, fresh = false): Promise<Record<string, unknown>> {
    const ttl = this.d.objectInfoTtlMs ?? 60_000
    const hit = this.infoCache.get(url)
    if (!fresh && hit && this.now() - hit.at < ttl) return hit.data
    const gen = this.infoGen
    const data = await client.objectInfo()
    if (gen === this.infoGen) this.infoCache.set(url, { at: this.now(), data })
    return data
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
    return problems
  }

  async start(req: GridRequest): Promise<GridJob> {
    if (this.starting || this.jobs.some((c) => c.job.status === 'running')) {
      throw new Error('A grid is already running. Wait for it to finish or cancel it first.')
    }
    this.starting = true
    try {
      return await this.startInner(req)
    } finally {
      this.starting = false
    }
  }

  private async startInner(requested: GridRequest): Promise<GridJob> {
    const req: GridRequest = structuredClone(requested)
    const early = this.validateRequest(req)
    if (early.length) throw new Error(early.join(' '))
    req.axis.values = req.axis.values.map(round4)
    if (req.axisY) req.axisY.values = req.axisY.values.map(round4)
    const modelFile = req.axis.kind === 'modelFile'
    if (modelFile) req.axis.models = (req.axis.models as string[]).map(normalizeModelName)
    if (typeof req.templatePath !== 'string' || req.templatePath === '') throw new Error('Choose a template workflow first.')

    const { json, text: templateText, error: readError } = await this.readTemplateFile(req.templatePath)
    if (readError !== null) throw new Error(readError)
    const t = this.tpl()
    const info = t.inspectTemplate(json, req.templatePath)
    if (info.error) throw new Error(info.error)
    const fit = modelFile ? (t.checkTemplateForModelFile ?? checkTemplateForModelFile)(info) : t.checkTemplateForRecipe(info, req.recipe)
    if (fit) throw new Error(fit)

    const conn = await this.d.getConnection()
    if (!conn.url || !conn.reachable) throw new Error('No ComfyUI server is reachable. Start the own server or check the connection.')
    if (!conn.own && !conn.sharedQueueAccepted) {
      throw new Error('This server was not started by the app. Accept its shared queue first (Server page) before queueing a grid.')
    }
    const url = conn.url
    const client = this.d.client(url)
    const wasCached = this.infoCached(url)
    const axes: GridAxis[] = req.axisY ? [req.axis, req.axisY] : [req.axis]
    // A grid saves no model file, so the output name does not matter.
    const checked: MergeRecipe = { ...req.recipe, outputName: req.recipe.outputName?.trim() ? req.recipe.outputName : 'grid' }
    const check = async (objectInfo: Record<string, unknown>): Promise<{ blockInputs: string[] | null; error: string | null; onlyMissingFiles: boolean }> => {
      if (modelFile) {
        try {
          await this.checkModelFilesExist(req.axis.models as string[], conn.own, objectInfo)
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
      const problems = modelFile
        ? []
        : validateRecipe(checked, caps, blockInputs).filter((p) => !/^The server has no (ModelSave|CheckpointSave) node\.?$/.test(p))
      return { blockInputs, error: problems.length ? problems.join(' ') : null, onlyMissingFiles: problems.length > 0 && problems.every((p) => MISSING_FILE_PROBLEM.test(p)) }
    }
    let objectInfo = await this.objectInfo(url, client)
    let checkedInfo = await check(objectInfo)
    // A model file added to the server less than a minute ago is missing from the cached node list: look again without
    // the cache before reporting a missing file.
    // An empty LoRA list skips the LoRA check, so a first LoRA added to an empty folder would never be looked for.
    const lorasUnlisted =
      !modelFile && (checked.loras ?? []).some((l) => !!l.name) && parseCapabilities(objectInfo).loras.length === 0
    if (wasCached && ((checkedInfo.error !== null && checkedInfo.onlyMissingFiles) || lorasUnlisted)) {
      objectInfo = await this.objectInfo(url, client, true)
      checkedInfo = await check(objectInfo)
    }
    if (checkedInfo.error !== null) throw new Error(checkedInfo.error)
    const blockInputs = checkedInfo.blockInputs

    const id = this.newId()
    if (!ID_PATTERN.test(id)) throw new Error('The grid id is not valid.')
    const dir = join(this.d.gridsDir, id)
    await mkdir(dir, { recursive: true })
    // The same text that was parsed and checked above.
    await writeFile(join(dir, 'template.json'), templateText, 'utf8')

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
      error: null
    }
    const ctx: Ctx = {
      job,
      client,
      dir,
      template: recOf(json),
      info,
      serverVersion: conn.version,
      blockInputs,
      ws: null,
      promptId: null,
      cancelled: false,
      outcomes: new Map(),
      wake: null,
      lastProgressAt: 0,
      writing: Promise.resolve(),
      finishing: false,
      finishPromise: null,
      cancelRequested: false,
      cancelling: null,
      submitting: null
    }
    this.jobs.push(ctx)
    await this.persist(ctx)
    this.emitJob(ctx)
    const snapshot = structuredClone(job)
    void this.run(ctx)
    return snapshot
  }

  // ---------------------------------------------------------------- running

  private persist(ctx: Ctx, job: GridJob = ctx.job): Promise<void> {
    const version = gridRecordVersion(job.request)
    const record: GridRecord = { ...(version !== undefined ? { version } : {}), app: 'RulZ Model Merger', appVersion: this.d.appVersion, serverVersion: ctx.serverVersion, job: structuredClone(job) }
    const text = `${JSON.stringify(record, null, 2)}\n`
    const file = join(ctx.dir, 'grid.json')
    const tmp = `${file}.tmp`
    const next = ctx.writing.then(async () => {
      await writeFile(tmp, text, 'utf8')
      await rename(tmp, file)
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

  private wakeUp(ctx: Ctx): void {
    const w = ctx.wake
    ctx.wake = null
    w?.()
  }

  private openSocket(ctx: Ctx): void {
    const clientId = `rulz-model-merger-${ctx.job.id}`
    ctx.ws = ctx.client.openEvents(clientId, {
      onExecuting: (p) => {
        if (!ctx.promptId || p.promptId !== ctx.promptId || !p.node) return
        const cell = this.runningCell(ctx)
        if (cell && cell.status === 'pending') cell.status = 'running'
        this.setProgress(ctx, { node: this.classOf(ctx, p.node), value: 0, max: 0 }, true)
      },
      onProgress: (p) => {
        if (!ctx.promptId || p.promptId !== ctx.promptId) return
        const node = (p.node ? this.classOf(ctx, p.node) : null) ?? ctx.job.progress?.node ?? null
        this.setProgress(ctx, { node, value: p.value, max: p.max }, false)
      },
      onSuccess: (id) => {
        ctx.outcomes.set(id, { ok: true, message: '' })
        this.wakeUp(ctx)
      },
      onError: (p) => {
        ctx.outcomes.set(p.promptId, { ok: false, message: p.message })
        this.wakeUp(ctx)
      },
      onClose: () => this.wakeUp(ctx)
    })
  }

  private classOf(ctx: Ctx, nodeId: string): string | null {
    const c = recOf(this.lastPrompt.get(ctx))[nodeId]
    const t = recOf(c).class_type
    return typeof t === 'string' ? t : null
  }
  /** The prompt of the running cell, for naming the node in progress events. */
  private lastPrompt = new WeakMap<Ctx, Record<string, unknown>>()

  private runningCell(ctx: Ctx): GridCell | undefined {
    return ctx.job.cells.find((c) => c.status === 'running') ?? ctx.job.cells.find((c) => c.status === 'pending' && ctx.promptId !== null)
  }

  private setProgress(ctx: Ctx, progress: GridJob['progress'], force: boolean): void {
    if (ctx.cancelled || ctx.job.status !== 'running') return
    ctx.job.progress = progress
    const t = this.now()
    if (!force && t - ctx.lastProgressAt < (this.d.progressIntervalMs ?? 200)) return
    ctx.lastProgressAt = t
    this.emitJob(ctx)
  }

  /**
   * Cells in run order: column by column, then Y value, then page, so every prompt or seed of one merge runs one after the
   * other and ComfyUI keeps the merged model. Without a second setting that is column, then row.
   */
  private order(job: GridJob): GridCell[] {
    const key = (c: GridCell): { yi: number; page: number } => gridRowParts(job.request, c.row)
    return [...job.cells].sort((a, b) => {
      const ka = key(a)
      const kb = key(b)
      return a.col - b.col || ka.yi - kb.yi || ka.page - kb.page
    })
  }

  private async run(ctx: Ctx): Promise<void> {
    const job = ctx.job
    try {
      this.openSocket(ctx)
      for (const cell of this.order(job)) {
        // A cancel in progress holds the next cell back; if it fails the run goes on, if it works the run ends.
        while (ctx.cancelRequested && !ctx.cancelled) await sleep(5)
        if (ctx.cancelled) return
        await this.runCell(ctx, cell)
        if (ctx.cancelled) return
        await this.safePersist(ctx)
        this.emitJob(ctx)
      }
      await this.finish(ctx, 'done', null)
    } catch (e) {
      if (ctx.cancelled) return
      await this.finish(ctx, 'error', (e as Error).message)
    } finally {
      ctx.ws?.close()
      ctx.ws = null
    }
  }

  /** Writes the final state to grid.json first, then shows it, so a reader of the folder never sees an older state. */
  private async finish(ctx: Ctx, status: 'done' | 'error' | 'cancelled', error: string | null): Promise<void> {
    if (ctx.finishPromise) return ctx.finishPromise
    if (ctx.job.status !== 'running') return
    ctx.finishing = true
    ctx.finishPromise = this.finishInner(ctx, status, error)
    return ctx.finishPromise
  }

  private async finishInner(ctx: Ctx, status: 'done' | 'error' | 'cancelled', error: string | null): Promise<void> {
    const job = ctx.job
    const next = structuredClone(job)
    if (status !== 'done') cancelUnfinished(next)
    next.status = status === 'done' && next.cells.every((c) => c.status === 'error') ? 'error' : status
    next.error = next.status === 'error' && error === null ? 'Every cell failed.' : error
    next.finishedAt = this.now()
    next.progress = null
    await this.safePersist(ctx, next)
    Object.assign(job, next)
    this.emitJob(ctx)
  }

  private async runCell(ctx: Ctx, cell: GridCell): Promise<void> {
    const job = ctx.job
    const started = this.now()
    ctx.promptId = null
    job.progress = null
    cell.status = 'running'
    this.emitJob(ctx)
    const fail = (message: string): void => {
      cell.status = 'error'
      cell.error = message
    }
    const axis = job.request.axis
    let prompt: Record<string, unknown>
    try {
      if (axis.kind === 'modelFile') {
        const model = axis.models?.[Math.round(axis.values[cell.col])]
        if (!model) throw new Error('This column has no model file.')
        prompt = (this.tpl().buildModelFilePrompt ?? buildModelFilePrompt)(
          ctx.template,
          ctx.info,
          model,
          gridCellPrompt(job.request, cell.row),
          gridCellSeed(job.request, cell.row)
        )
      } else {
        const yi = gridRowParts(job.request, cell.row).yi
        const missing = (v: unknown): boolean => typeof v !== 'number' || !Number.isFinite(v)
        if (missing(axis.values[cell.col])) throw new Error('This column has no value.')
        if (job.request.axisY && missing(job.request.axisY.values[yi])) throw new Error('This row has no value.')
        let recipe = recipeForCell(job.request, cell)
        if (recipe.mode === 'blocks' && ctx.blockInputs) recipe = completeBlocks(recipe, ctx.blockInputs)
        prompt = this.tpl().buildGridPrompt(ctx.template, ctx.info, recipe, gridCellPrompt(job.request, cell.row), gridCellSeed(job.request, cell.row))
      }
    } catch (e) {
      fail((e as Error).message)
      return
    }
    this.lastPrompt.set(ctx, prompt)
    if (ctx.cancelled) return
    let promptId: string
    try {
      const clientId = `rulz-model-merger-${job.id}`
      // The id is stored the moment the answer arrives, so a cancel that began meanwhile can still stop this prompt.
      const submit = ctx.client.queuePrompt(prompt, clientId).then((r) => {
        ctx.promptId = r.promptId
        return r.promptId
      })
      ctx.submitting = submit.then(
        () => undefined,
        () => undefined
      )
      promptId = await submit
    } catch (e) {
      const status = (e as { status?: unknown }).status
      // A rejection by ComfyUI (HTTP status) is this cell's problem; no answer at all means the server is gone.
      if (typeof status === 'number') {
        fail((e as Error).message)
        return
      }
      throw new ConnectionLost(`Lost the connection to ComfyUI: ${(e as Error).message}`)
    }
    ctx.promptId = promptId
    if (ctx.cancelled) return
    const outcome = await this.waitForPrompt(ctx, promptId)
    // The cancel's own interrupt ends the prompt with an "Interrupted" error: let the cancel finish first, and when it
    // worked the cell is cancelled (cancelUnfinished), not an error.
    if (!outcome.ok && ctx.cancelRequested && ctx.cancelling) await ctx.cancelling.catch(() => undefined)
    if (ctx.cancelled) return
    if (!outcome.ok) {
      fail(outcome.message)
      return
    }
    // ComfyUI sends execution_success before it writes the history entry, so the entry may appear a moment later.
    const outputs = new Set(ctx.info.imageOutputs)
    let found: { nodeId: string; image: HistoryImage } | undefined
    let historyFailures = 0
    let lastHistoryError = ''
    for (let attempt = 0; attempt < 8; attempt++) {
      if (attempt > 0) {
        await sleep(this.d.historyRetryMs ?? 250)
        if (ctx.cancelled) return
      }
      // Like waitForPrompt: one failed look is not a lost connection, three in a row are.
      try {
        const history = await ctx.client.history(promptId)
        historyFailures = 0
        found = history?.images.find((i) => outputs.has(i.nodeId))
      } catch (e) {
        if (++historyFailures >= 3) throw new ConnectionLost(`Lost the connection to ComfyUI: ${(e as Error).message}`)
        lastHistoryError = (e as Error).message
        continue
      }
      if (found) break
    }
    if (!found) {
      // The last looks failed: say so, rather than claiming ComfyUI returned no image.
      fail(historyFailures > 0 ? `ComfyUI's history could not be read: ${lastHistoryError}` : 'ComfyUI finished without returning an image.')
      return
    }
    let bytes: Buffer | undefined
    for (let tries = 1; bytes === undefined; tries++) {
      try {
        bytes = await ctx.client.viewImage(found.image)
      } catch (e) {
        const status = (e as { status?: unknown }).status
        if (typeof status === 'number') {
          fail(`The image could not be fetched: ${(e as Error).message}`)
          return
        }
        if (tries >= 3) throw new ConnectionLost(`Lost the connection to ComfyUI: ${(e as Error).message}`)
        await sleep(this.d.historyRetryMs ?? 250)
        if (ctx.cancelled) return
      }
    }
    const ext = /\.(png|jpe?g|webp)$/i.exec(found.image.filename)?.[1].toLowerCase() ?? 'png'
    const file = `c${cell.col}-r${cell.row}.${ext}`
    try {
      await writeFile(join(ctx.dir, file), bytes)
    } catch (e) {
      fail(`The image could not be saved: ${(e as Error).message}`)
      return
    }
    cell.status = 'done'
    cell.file = file
    cell.error = null
    cell.seconds = Math.max(0, Math.round(((this.now() - started) / 1000) * 10) / 10)
    job.progress = null
  }

  /** Waits for this prompt's end: websocket events first, with history looked at every pollMs as a safety net. */
  private async waitForPrompt(ctx: Ctx, promptId: string): Promise<{ ok: boolean; message: string }> {
    const pollMs = this.d.pollMs ?? 3000
    let failures = 0
    let missing = 0
    for (;;) {
      const seen = ctx.outcomes.get(promptId)
      if (seen) return seen
      if (ctx.cancelled) return { ok: false, message: 'Cancelled' }
      let timedOut = false
      await Promise.race([
        new Promise<void>((r) => {
          ctx.wake = r
        }),
        sleep(pollMs).then(() => {
          timedOut = true
        })
      ])
      ctx.wake = null
      if (ctx.outcomes.has(promptId) || ctx.cancelled || !timedOut) continue
      let h: HistoryEntry | null
      try {
        h = await ctx.client.history(promptId)
        failures = 0
      } catch (e) {
        if (++failures >= 3) throw new ConnectionLost(`Lost the connection to ComfyUI: ${(e as Error).message}`)
        continue
      }
      if (!h) {
        try {
          const q = await ctx.client.queue()
          const known = q.running.includes(promptId) || q.pending.includes(promptId)
          missing = known ? 0 : missing + 1
        } catch {
          continue
        }
        if (missing >= 3) return { ok: false, message: 'ComfyUI no longer knows this prompt; it may have been cleared or the server restarted.' }
        continue
      }
      missing = 0
      if (h.error) return { ok: false, message: h.error }
      if (h.completed) return { ok: true, message: '' }
    }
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
   * holds the loop, `cancelled` ends it. A cancel that did not reach the server throws and the run carries on.
   */
  private async cancelInner(ctx: Ctx): Promise<void> {
    ctx.cancelRequested = true
    try {
      // A prompt that is still being submitted has no id yet: wait for the answer, then cancel that id.
      if (ctx.submitting) await ctx.submitting
      const promptId = ctx.promptId
      if (promptId && !ctx.outcomes.has(promptId)) {
        // Only this grid's prompt id, never the whole queue, never /free. Both calls: the prompt may have started between
        // a look at the queue and the delete; /interrupt with an id only stops that prompt when it is the running one.
        // On a server the app did not start, interrupt is never called (it is for the app's own server only): a prompt that
        // is already running there is left to finish and its result is ignored.
        const errors: Error[] = []
        let deleteFailed = false
        try {
          await ctx.client.deletePending([promptId])
        } catch (e) {
          deleteFailed = true
          errors.push(e as Error)
        }
        if (ctx.job.own) {
          try {
            await ctx.client.interrupt(promptId)
          } catch (e) {
            errors.push(e as Error)
          }
        }
        // A failed delete with a working interrupt (own server) also looks at the queue: interrupt with an id does
        // nothing for a prompt that is still waiting, which would then run later untracked.
        if (deleteFailed) {
          // Nothing worked: fine when the prompt is no longer waiting (gone, or on a shared server already running),
          // otherwise the caller hears about it.
          let settled = false
          try {
            const q = await ctx.client.queue()
            const allFailed = errors.length === (ctx.job.own ? 2 : 1)
            settled = !q.pending.includes(promptId) && (allFailed && ctx.job.own ? !q.running.includes(promptId) : true)
          } catch {
            settled = false
          }
          if (!settled) throw errors[0]
        }
      }
    } catch (e) {
      ctx.cancelRequested = false
      throw e
    }
    ctx.cancelled = true
    this.wakeUp(ctx)
    await this.finish(ctx, 'cancelled', null)
    ctx.ws?.close()
    ctx.ws = null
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
   */
  private settingsReadable(request: Record<string, unknown>, cells: unknown[]): boolean {
    const blockKeysOk = (a: Record<string, unknown>): boolean => a.kind !== 'blockRatio' || (Array.isArray(a.blockKeys) && a.blockKeys.length > 0 && a.blockKeys.every((k) => typeof k === 'string' && k !== ''))
    const x = recOf(request.axis)
    if (!blockKeysOk(x)) return false
    if (request.axisY === undefined) return true
    const KINDS = ['ratio', 'multiplier', 'loraStrength', 'blockRatio']
    const sound = (a: Record<string, unknown>): boolean =>
      typeof a.kind === 'string' &&
      KINDS.includes(a.kind) &&
      Array.isArray(a.values) &&
      a.values.length >= GRID_MIN_VALUES &&
      a.values.length <= GRID_MAX_VALUES &&
      a.values.every((v) => typeof v === 'number' && Number.isFinite(v)) &&
      blockKeysOk(a)
    const y = recOf(request.axisY)
    if (!sound(x) || !sound(y)) return false
    // A LoRA strength down the page needs a LoRA of the recipe to act on (the first setting is not checked: older records stay listed).
    if (y.kind === 'loraStrength') {
      const loras = recOf(request.recipe).loras
      if (typeof y.loraIndex !== 'number' || !Number.isInteger(y.loraIndex) || y.loraIndex < 0 || !Array.isArray(loras) || y.loraIndex >= loras.length) return false
    }
    if (axisPairProblem(x as unknown as GridAxis, y as unknown as GridAxis) !== null) return false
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

  private async readRecord(folder: string): Promise<GridJob | null> {
    try {
      const raw = JSON.parse(await readFile(join(this.d.gridsDir, folder, 'grid.json'), 'utf8')) as unknown
      // A grid written by a newer app (or with a version that is no number) is not shown: it may hold things this app cannot read.
      const version = recOf(raw).version
      if (version !== undefined && (typeof version !== 'number' || !(version <= GRID_VERSION))) return null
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
      if (!this.settingsReadable(request, job.cells)) return null
      if (job.status === 'running') {
        job.status = 'cancelled'
        cancelUnfinished(job)
        job.progress = null
        if (job.finishedAt === null) job.finishedAt = job.createdAt
      }
      return job
    } catch {
      return null
    }
  }

  private async knownFolder(id: string): Promise<string> {
    if (typeof id !== 'string' || !ID_PATTERN.test(id)) throw new Error('That grid is not known.')
    const dir = join(this.d.gridsDir, id)
    if (this.jobs.some((c) => c.job.id === id)) return dir
    try {
      await stat(join(dir, 'grid.json'))
    } catch {
      throw new Error('That grid is not known.')
    }
    return dir
  }

  async image(id: string, file: string): Promise<string> {
    if (typeof file !== 'string' || !IMAGE_NAME.test(file)) throw new Error('That is not a grid image name.')
    const dir = await this.knownFolder(id)
    const bytes = await readFile(join(dir, file))
    const ext = file.slice(file.lastIndexOf('.') + 1).toLowerCase()
    return `data:${MIME[ext] ?? 'image/png'};base64,${bytes.toString('base64')}`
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
    const ctx = this.jobs.find((c) => c.job.id === id)
    if (ctx) {
      await this.knownFolder(id)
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
        throw new Error('That grid is not known.')
      }
      const job = await this.readRecord(id)
      if (!job) throw new Error('That grid is not known.')
      job.favourites = this.cleanFavourites(job, cells)
      const record = { ...raw, job }
      const tmp = `${file}.${++this.seq}.tmp`
      await writeFile(tmp, `${JSON.stringify(record, null, 2)}\n`, 'utf8')
      await rename(tmp, file)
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
    const dir = await this.knownFolder(id)
    if (this.jobs.some((c) => c.job.id === id && c.job.status === 'running')) throw new Error('This grid is still running. Cancel it first.')
    await this.d.trashItem(dir)
    this.jobs = this.jobs.filter((c) => c.job.id !== id)
  }
}
