// Similarity scores of a sweep. One job at a time: (for Model A alone) render one reference image per page on the
// connected ComfyUI server, then score every cell on the CPU with score_images.py (ComfyUI's Python on Windows, its own
// process inside a job object). Results go to scores.json in the grid's folder (scoreStore.ts); grid.json is never written.
//
// The reference render has its own small loop, state, cancel and event. It does not use GridService's run(): that one
// writes grid.json and is listed as a grid. Busy rules are shared with GridService through its deps (externalBusy,
// deleteBlocked) and this class's checks.
import { EventEmitter } from 'node:events'
import { statSync } from 'node:fs'
import { mkdir, readdir, rmdir, stat, unlink, writeFile, readFile } from 'node:fs/promises'
import { join, win32 } from 'node:path'
import { gridCardOfPage, gridCellPrompt, gridCellSeed, gridPageCount, gridRowOf, type GridJob, type GridTemplateInfo } from '@shared/grid'
import type { MergeRecipe } from '@shared/merge'
import {
  PURE_A_TEMP_NAME,
  referenceKey,
  referenceProblem,
  referenceRenderProblem,
  referenceTarget,
  type GridScores,
  type PureARender,
  type ScoreEntry,
  type ScoreJobState,
  type ScoreReference
} from '@shared/scores'
import type { OwnServerSettings } from '@shared/types'
import { parseCapabilities } from '../comfy/parse'
import { resolveStagingDir } from '../loras/files'
import { lpipsInstalledIn } from '../lpips/lpips'
import type { MergeConnection } from '../merge/runner'
import { ranOutOfMemory, runChild, stopChild, type ChildContext, type ChildSpec, type Proc } from '../proc/childRun'
import { pythonOf } from '../server/launch'
import { applyInputNames, stageInputs, type OwnFolders } from './inputs'
import { placeReferences, pureARecipe, quietly, referenceName, referenceTempName } from './references'
import { ConnectionLost, openOutcomeSocket, renderPrompt, sleep, stopPrompt, wakeUp, type GridClient, type RenderState } from './render'
import { freshScores } from './scoreFresh'
import { buildScoreSpec, parseScoreLine, type ScoreSummary } from './scoreScripts'
import pythonScript from './score_images.py?raw'
import { NEWER_TEXT, ScoreStore } from './scoreStore'
import { buildGridPrompt, checkTemplateForRecipe, inspectTemplate } from './template'

export { pureARecipe }

const ID_PATTERN = /^[A-Za-z0-9_-]+$/

/** What the scorer needs of the grid service. */
export interface ScoreGrids {
  getJob(id: string): Promise<GridJob | null>
  isBusy(): boolean
  serverObjectInfo(url: string, client: GridClient, fresh?: boolean): Promise<Record<string, unknown>>
  isObjectInfoCached(url: string): boolean
  /** The ComfyUI version recorded for the sweep (grid.json), or null. */
  serverVersionOf(id: string): Promise<string | null>
}

export interface ScoreServiceDeps {
  settings: () => OwnServerSettings
  appVersion: string
  gridsDir: string
  grids: ScoreGrids
  client: (url: string) => GridClient
  getConnection: () => Promise<MergeConnection>
  /** The app's own engine folder (the one that holds `mqo/`): put on sys.path of the script as it is, never copied. */
  engineDir: () => string
  /** The folder with winhost.py and ctrlc.py (engine/win), which start and stop the script. */
  helpersDir: string
  /** Why nothing may be scored now (the likeness of a grid is being scored), or null. */
  blocked?: () => string | null
  /** The folder the app installs lpips into (<app data>\python-libs\lpips); it is used when it holds the package. */
  lpipsDir: string
  /** The folders of the own server that runs, or null. Absent: no input files are brought over. */
  ownFolders?: () => OwnFolders | null
  now?: () => number
  newId?: () => string
  template?: {
    inspectTemplate: typeof inspectTemplate
    buildGridPrompt: typeof buildGridPrompt
    checkTemplateForRecipe: typeof checkTemplateForRecipe
  }
  pollMs?: number
  historyRetryMs?: number
  killMs?: number
  disposeWaitMs?: number
  progressMs?: number
  /** Test hooks. */
  stagingDir?: () => Promise<string>
  /** Starts the program (default: through the process host). */
  start?: ChildContext['start']
  pythonExists?: (path: string) => boolean
  lpipsInstalled?: (dir: string) => boolean
  /** The environment the script inherits (default: this process's). */
  baseEnv?: NodeJS.ProcessEnv
}

interface Run {
  job: GridJob
  state: ScoreJobState
  rerender: boolean
  own: boolean
  /** The settings of this run, taken once at its start: they never change under a running job. */
  s: OwnServerSettings
  /** Reference render only. */
  render: RenderState | null
  cancelled: boolean
  proc: Proc | null
  finished: Promise<void>
}

/** The kept images can be used: one per page and, for a sweep on two cards, each from the card that rendered its page. */
function rendersFit(job: GridJob, render: PureARender): boolean {
  if (render.files.length !== gridPageCount(job.request)) return false
  return !job.request.twoGpus || render.files.every((_, page) => render.cards?.[page]?.index === gridCardOfPage(job, page)?.index)
}

class StopUnconfirmed extends Error {
  constructor() {
    super('The scoring was cancelled, but Windows did not confirm that its process ended. It may go on using the processor for a while; nothing was saved.')
  }
}

export class ScoreService extends EventEmitter {
  private run: Run | null = null
  private starting = false
  /** The start in progress is for Model A alone (it may render, so a sweep waits). */
  private startingPure = false
  private disposed = false
  private last: ScoreJobState | null = null
  readonly store: ScoreStore

  constructor(private readonly d: ScoreServiceDeps) {
    super()
    this.store = new ScoreStore(d.gridsDir, d.appVersion)
  }

  private now(): number {
    return (this.d.now ?? Date.now)()
  }
  private tpl(): NonNullable<ScoreServiceDeps['template']> {
    return this.d.template ?? { inspectTemplate, buildGridPrompt, checkTemplateForRecipe }
  }
  private running(): Run | null {
    return this.run && this.run.state.status === 'running' ? this.run : null
  }

  /** Scores or a reference image are being made, or about to be (the job queue waits for this to end). */
  isBusy(): boolean {
    return this.starting || this.running() !== null
  }

  // ---------------------------------------------------------------- busy rules (read by GridService)

  /** A sweep may not start while a reference image renders. */
  renderingMessage(): string | null {
    const r = this.running()
    if (this.starting && this.startingPure) return 'Model A alone is being prepared for a grid. Wait for it to finish or cancel it first.'
    return r && r.state.phase === 'rendering' ? 'Model A alone is being rendered for a grid. Wait for it to finish or cancel it first.' : null
  }

  /** A grid may not be deleted while it is being scored or its reference renders. */
  deleteMessage(id: string): string | null {
    const r = this.running()
    if (!r || r.state.gridId !== id) return null
    return r.state.phase === 'rendering' ? 'The reference image of this grid is being rendered. Cancel it first.' : 'This grid is being scored. Cancel the scoring first.'
  }

  // ---------------------------------------------------------------- reading

  /** Why scoring cannot run at all (ComfyUI's Python is not there), or null. */
  setupProblem(s: OwnServerSettings = this.d.settings()): string | null {
    const python = pythonOf(s)
    if (!s.comfyDir.trim() || !s.python.trim() || !this.pythonExists(python)) {
      return `Scoring runs ComfyUI’s Python, which was not found at ${python}. Set the ComfyUI folder and Python on the Server page first.`
    }
    return null
  }

  private pythonExists(path: string): boolean {
    if (this.d.pythonExists) return this.d.pythonExists(path)
    try {
      return statSync(path).isFile()
    } catch {
      return false
    }
  }

  async scores(gridId: string): Promise<GridScores> {
    const job = await this.d.grids.getJob(gridId)
    if (!job) throw new Error('That grid is not known.')
    let read: Awaited<ReturnType<ScoreStore['read']>>
    try {
      read = await this.store.read(job)
    } catch (e) {
      // The page stays usable; scoring is off with this reason.
      return { entries: [], pureA: null, blocked: (e as Error).message, setupProblem: this.setupProblem(), sweepServerVersion: null }
    }
    const entries = read.file ? Object.values(read.file.entries).map((e) => freshScores(job, e)) : []
    let pureA: PureARender | null = null
    const render = read.file?.pureARender
    if (render && rendersFit(job, render) && (await this.filesExist(job.id, render.files))) pureA = render
    const sweepServerVersion = await this.d.grids.serverVersionOf(gridId).catch(() => null)
    return { entries, pureA, blocked: read.newer ? NEWER_TEXT : null, setupProblem: this.setupProblem(), sweepServerVersion }
  }

  private async filesExist(gridId: string, files: string[]): Promise<boolean> {
    for (const f of files) {
      try {
        if (!(await stat(join(this.d.gridsDir, gridId, f))).isFile()) return false
      } catch {
        return false
      }
    }
    return true
  }

  /** The state of the job that is running, or of the last one that ended (for a page that was opened later). */
  state(): ScoreJobState | null {
    return this.run ? { ...this.run.state } : this.last ? { ...this.last } : null
  }

  private emitState(run: Run): void {
    this.emit('state', { ...run.state, reference: { ...run.state.reference } })
  }

  // ---------------------------------------------------------------- start

  async start(gridIdIn: unknown, referenceIn: unknown, rerenderIn: unknown): Promise<ScoreJobState> {
    if (this.disposed) throw new Error('The app is closing.')
    if (this.starting || this.running()) throw new Error('Scores are already being made. Wait for them to finish or cancel them first.')
    const other = this.d.blocked?.() ?? null
    if (other) throw new Error(other)
    this.starting = true
    this.startingPure = (referenceIn as { kind?: unknown } | null)?.kind === 'pureA'
    try {
      return await this.startInner(gridIdIn, referenceIn, rerenderIn === true)
    } finally {
      this.starting = false
      this.startingPure = false
    }
  }

  private async startInner(gridId: unknown, referenceIn: unknown, rerender: boolean): Promise<ScoreJobState> {
    if (typeof gridId !== 'string' || !ID_PATTERN.test(gridId)) throw new Error('That grid is not known.')
    const ref = this.cleanReference(referenceIn)
    const job = await this.d.grids.getJob(gridId)
    if (!job) throw new Error('That grid is not known.')
    if (job.status === 'running') throw new Error('This grid is still running. Wait for it to finish first.')
    const problem = referenceProblem(job.request, ref)
    if (problem) throw new Error(problem)
    // Taken once: everything of this run (cancel, stop script, cleanup) uses these, never the current settings.
    const s = structuredClone(this.d.settings())
    const setup = this.setupProblem(s)
    if (setup) throw new Error(setup)
    const read = await this.store.read(job)
    if (read.newer) throw new Error(NEWER_TEXT)
    if (ref.kind === 'column') {
      const have = job.cells.some((c) => c.col === ref.col && c.status === 'done' && c.file)
      if (!have) throw new Error('That column has no images to compare with.')
    }
    if (!job.cells.some((c) => c.status === 'done' && c.file)) throw new Error('This grid has no images to score.')
    let renderNeeded = false
    if (ref.kind === 'pureA') {
      const have = read.file?.pureARender
      const kept = !!have && rendersFit(job, have) && (await this.filesExist(job.id, have.files))
      renderNeeded = rerender || !kept
      // The render below uses one server, so for a sweep on two cards it would compare images of different cards.
      const twoCards = renderNeeded ? referenceRenderProblem(job.request) : null
      if (twoCards) throw new Error(twoCards)
    }
    // Checked last, right before the job is registered, so nothing can start in between.
    // A column reference only uses the CPU, so it may run beside a sweep; a needed render may not.
    if (renderNeeded && this.d.grids.isBusy()) throw new Error('A sweep is running. Wait for it to finish first.')
    if (this.disposed) throw new Error('The app is closing.')
    const total = renderNeeded ? gridPageCount(job.request) : job.cells.length
    const state: ScoreJobState = {
      gridId,
      reference: ref,
      phase: renderNeeded ? 'rendering' : 'scoring',
      done: 0,
      total,
      status: 'running',
      error: null
    }
    const run: Run = { job, state, rerender: renderNeeded, own: false, s, render: null, cancelled: false, proc: null, finished: Promise.resolve() }
    this.run = run
    this.emitState(run)
    run.finished = this.execute(run).finally(() => {
      this.last = { ...run.state }
      if (this.run === run) this.run = null
    })
    return { ...state }
  }

  private cleanReference(v: unknown): ScoreReference {
    if (v === null || typeof v !== 'object') throw new Error('Choose what to compare with.')
    const r = v as { kind?: unknown; col?: unknown }
    if (r.kind === 'pureA') return { kind: 'pureA' }
    if (r.kind === 'column' && typeof r.col === 'number' && Number.isInteger(r.col) && r.col >= 0) return { kind: 'column', col: r.col }
    throw new Error('Choose what to compare with.')
  }

  private end(run: Run, status: 'done' | 'error' | 'cancelled', error: string | null): void {
    run.state = { ...run.state, status, error }
    this.emitState(run)
  }

  private progress(run: Run, phase: 'rendering' | 'scoring', done: number, total: number, force = false): void {
    run.state = { ...run.state, phase, done, total }
    const t = this.now()
    if (!force && done > 0 && done < total && t - this.lastEmit < (this.d.progressMs ?? 200)) return
    this.lastEmit = t
    this.emitState(run)
  }
  private lastEmit = 0

  private async execute(run: Run): Promise<void> {
    const { job } = run
    const ref = run.state.reference
    try {
      let render: PureARender | null = null
      if (ref.kind === 'pureA') {
        if (run.rerender) {
          render = await this.renderReferences(run)
          if (!render) {
            this.end(run, 'cancelled', null)
            return
          }
          this.progress(run, 'scoring', 0, job.cells.length, true)
        } else {
          render = (await this.store.read(job)).file?.pureARender ?? null
          if (!render) throw new Error('The reference images are missing. Render them again.')
        }
      }
      if (run.cancelled) {
        this.end(run, 'cancelled', null)
        return
      }
      const summary = await this.score(run, render)
      if (!summary) {
        this.end(run, 'cancelled', null)
        return
      }
      const entry: ScoreEntry = {
        reference: ref,
        ssim: summary.ssim,
        lpips: summary.lpips ?? summary.ssim.map(() => null),
        lpipsAbsent: summary.lpips ? null : summary.lpipsAbsent,
        notes: summary.notes,
        createdAt: this.now(),
        ...(render ? { pureA: render } : {})
      }
      await this.store.update(job, (f) => {
        f.entries[referenceKey(ref)] = entry
      })
      this.end(run, 'done', null)
    } catch (e) {
      if (run.cancelled && !(e instanceof StopUnconfirmed)) this.end(run, 'cancelled', null)
      else this.end(run, 'error', (e as Error).message || 'The scoring failed.')
    }
  }

  // ---------------------------------------------------------------- rendering Model A alone

  /** Renders one image per page; replaces the old reference only when every page is done. Null when cancelled. */
  private async renderReferences(run: Run): Promise<PureARender | null> {
    const { job } = run
    const dir = join(this.d.gridsDir, job.id)
    const conn = await this.d.getConnection()
    if (!conn.url || !conn.reachable) throw new Error('No ComfyUI server is reachable. Start the own server or check the connection.')
    if (!conn.own && !conn.sharedQueueAccepted) {
      throw new Error('This server was not started by the app. Accept its shared queue first (Server page) before rendering.')
    }
    const url = conn.url
    const client = this.d.client(url)
    run.own = conn.own
    const recipe = pureARecipe(job.request.recipe)
    let templateJson: unknown
    try {
      templateJson = JSON.parse((await readFile(join(dir, 'template.json'), 'utf8')).replace(/^﻿/, ''))
    } catch (e) {
      throw new Error(`The template of this grid could not be read: ${(e as Error).message}`)
    }
    const t = this.tpl()
    const info: GridTemplateInfo = t.inspectTemplate(templateJson, join(dir, 'template.json'))
    if (info.error) throw new Error(info.error)
    const fit = t.checkTemplateForRecipe(info, recipe)
    if (fit) throw new Error(fit)
    await this.checkServer(url, client, recipe)
    if (run.cancelled) return null

    const pagePrompt = (page: number): Record<string, unknown> => {
      const row = gridRowOf(job.request, page, 0)
      return t.buildGridPrompt(templateJson as Record<string, unknown>, info, recipe, gridCellPrompt(job.request, row), gridCellSeed(job.request, row))
    }
    // The same input files as the sweep's cells read (see inputs.ts). The pages differ only in the prompt text and the seed.
    const folders = conn.own ? (this.d.ownFolders?.() ?? null) : null
    const inputs = folders ? (await stageInputs([pagePrompt(0)], folders)).renames : []
    if (run.cancelled) return null

    const pages = gridPageCount(job.request)
    const st: RenderState = {
      client,
      promptId: null,
      cancelled: false,
      outcomes: new Map(),
      wake: null,
      cancelRequested: false,
      cancelling: null,
      submitting: null
    }
    run.render = st
    const ws = openOutcomeSocket(st, `rulz-model-merger-ref-${job.id}`)
    // Files a render of an earlier crash left behind.
    for (const name of await readdir(dir).catch(() => [] as string[])) if (PURE_A_TEMP_NAME.test(name)) await quietly(() => unlink(join(dir, name)))
    const temps: string[] = []
    const cleanTemps = async (): Promise<void> => {
      for (const f of temps) await quietly(() => unlink(join(dir, f)))
    }
    try {
      const files: string[] = []
      const outputs = new Set(info.imageOutputs)
      for (let page = 0; page < pages; page++) {
        // A cancel in progress holds the next image back; if it fails the render goes on, if it works the render ends.
        while (st.cancelRequested && !st.cancelled) await sleep(5)
        if (st.cancelled || run.cancelled) {
          await cleanTemps()
          return null
        }
        this.progress(run, 'rendering', page, pages, true)
        const prompt = applyInputNames(pagePrompt(page), inputs)
        st.promptId = null
        const r = await renderPrompt(st, prompt, outputs, `rulz-model-merger-ref-${job.id}`, { pollMs: this.d.pollMs, historyRetryMs: this.d.historyRetryMs })
        if (r.status === 'cancelled') {
          await cleanTemps()
          return null
        }
        if (r.status === 'error') throw new Error(`Image ${page + 1} of ${pages} failed: ${r.message}`)
        const tempName = referenceTempName(page, r.ext)
        try {
          await writeFile(join(dir, tempName), r.bytes)
        } catch (e) {
          throw new Error(`The reference image could not be saved: ${(e as Error).message}`)
        }
        temps.push(tempName)
        files.push(referenceName(page, r.ext))
      }
      if (st.cancelled) {
        await cleanTemps()
        return null
      }
      // All pages are rendered: the old scores and images are replaced as one step (see placeReferences).
      const render: PureARender = { files, serverUrl: url, serverVersion: conn.version, renderedAt: this.now() }
      await placeReferences(this.store, dir, job, temps, render)
      this.progress(run, 'rendering', pages, pages, true)
      return render
    } catch (e) {
      // The server may only be silent: its prompt should not go on unseen. Nobody waits for this.
      if (e instanceof ConnectionLost) void stopPrompt(st, run.own).catch(() => undefined)
      await cleanTemps()
      throw e
    } finally {
      ws.close()
      run.render = null
    }
  }

  /** Model A is in the server's list for its kind and the loader node exists (looked at again without the cache when not). */
  private async checkServer(url: string, client: GridClient, recipe: MergeRecipe): Promise<void> {
    const loader = recipe.kind === 'checkpoint' ? 'CheckpointLoaderSimple' : 'UNETLoader'
    const listName = recipe.kind === 'checkpoint' ? 'checkpoints' : 'diffusion models'
    const problem = (info: Record<string, unknown>): string | null => {
      const caps = parseCapabilities(info)
      const list = recipe.kind === 'checkpoint' ? caps.checkpoints : caps.diffusionModels
      if (!caps.nodes[loader]) return `The server has no ${loader} node.`
      if (!recipe.a) return 'Choose model A on the Merge page.'
      if (!list.includes(recipe.a)) return `Model A "${recipe.a}" is not in the server's ${listName} list.`
      return null
    }
    const cached = this.d.grids.isObjectInfoCached(url)
    let p = problem(await this.d.grids.serverObjectInfo(url, client))
    if (p && cached) p = problem(await this.d.grids.serverObjectInfo(url, client, true))
    if (p) throw new Error(p)
  }

  // ---------------------------------------------------------------- scoring

  private async score(run: Run, render: PureARender | null): Promise<ScoreSummary | null> {
    const { job, s } = run
    const imagePath = (file: string): string => win32.join(this.d.gridsDir, job.id, file)
    const byCell = new Map(job.cells.map((c) => [`${c.col}/${c.row}`, c]))
    const pairs = job.cells.map((c) => {
      if (c.status !== 'done' || !c.file) return null
      const target = referenceTarget(job.request, run.state.reference, c)
      const refFile = target.kind === 'pureA' ? (render?.files[target.page] ?? null) : (() => {
        const rc = byCell.get(`${target.col}/${target.row}`)
        return rc && rc.status === 'done' && rc.file ? rc.file : null
      })()
      if (!refFile) return null
      return { a: imagePath(refFile), b: imagePath(c.file) }
    })
    if (run.cancelled) return null
    const engine = this.d.engineDir()
    const staging = await (this.d.stagingDir ?? (() => resolveStagingDir(s.baseDir)))()
    if (this.disposed || run.cancelled) return null
    const id = (this.d.newId ?? (() => `score-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`))()
    const jobDir = win32.join(staging, id)
    const scriptPath = win32.join(jobDir, 'score_images.py')
    const jobPath = win32.join(jobDir, 'job.json')
    let ownsDir = false
    const remove = async (): Promise<void> => {
      if (!ownsDir) return
      for (const p of [scriptPath, jobPath]) await quietly(() => unlink(p))
      await quietly(() => rmdir(jobDir))
    }
    // The app's own LPIPS folder, when it is there: its package may be imported, and its weights may be downloaded.
    const lpipsDir = (this.d.lpipsInstalled ?? lpipsInstalledIn)(this.d.lpipsDir) ? this.d.lpipsDir : null
    this.progress(run, 'scoring', 0, pairs.length, true)
    try {
      await mkdir(jobDir)
      ownsDir = true
      // A Windows checkout bundles the script with CRLF; it is written with LF as the repository has it.
      await writeFile(scriptPath, pythonScript.replace(/\r\n/g, '\n'), 'utf8')
      await writeFile(jobPath, `${JSON.stringify({ engine, pairs, allowDownload: lpipsDir !== null })}\n`, 'utf8')
      if (this.disposed || run.cancelled) return null
      return await this.compute(run, buildScoreSpec(s, { jobDir, scriptPath, jobPath, lpipsDir }, this.d.baseEnv), pairs.length)
    } finally {
      await remove()
    }
  }

  private ctx(): ChildContext {
    return { helpersDir: this.d.helpersDir, killMs: this.d.killMs ?? 5000, start: this.d.start }
  }

  /** Runs the Python process to its end. Resolves with its result, or null when it was cancelled. */
  private async compute(run: Run, spec: ChildSpec, expected: number): Promise<ScoreSummary | null> {
    let error: string | null = null
    let result: { summary: ScoreSummary | null } | null = null
    const onOut = (line: string): void => {
      const l = parseScoreLine(line, expected)
      if (l?.type === 'error') error = l.message
      else if (l?.type === 'result') result = l
      else if (l?.type === 'progress' && !run.cancelled) this.progress(run, 'scoring', l.done, expected)
    }
    const { code, lost, lastErrLine } = await runChild(run, this.ctx(), spec, onOut)
    if (lost) throw new StopUnconfirmed()
    if (run.cancelled) return null
    if (error) throw new Error(error)
    const summary = (result as { summary: ScoreSummary | null } | null)?.summary
    if (code === 0 && summary) return summary
    if (code === 0) throw new Error('The scoring ended without a usable result. Nothing was saved.')
    if (ranOutOfMemory(code, lastErrLine)) throw new Error('The scoring was stopped because it ran out of memory. Close other programs.')
    throw new Error(`The scoring stopped unexpectedly${code === null ? '' : ` (code ${code})`}${lastErrLine ? `: ${lastErrLine.slice(0, 300)}` : '.'}`)
  }

  // ---------------------------------------------------------------- cancel

  /**
   * Stops the running job of this grid. Rendering: only this renderer's prompt id is deleted, and interrupted on the
   * app's own server only; when that fails the error is reported and the render goes on. Scoring: the Python process of
   * this job is stopped by pid and start time. Earlier saved scores stay.
   */
  async cancel(gridId: unknown): Promise<ScoreJobState | null> {
    const run = this.running()
    if (!run || typeof gridId !== 'string' || run.state.gridId !== gridId) return this.state()
    const st = run.render
    if (run.state.phase === 'rendering' && st) {
      if (st.cancelled) {
        await run.finished
        return { ...run.state }
      }
      // One shared promise for repeated cancels; the prompt's own "interrupted" event waits for it (see renderPrompt), so it
      // ends as cancelled, not as an error.
      if (!st.cancelling) {
        st.cancelRequested = true
        st.cancelling = (async () => {
          try {
            await stopPrompt(st, run.own)
          } catch (e) {
            st.cancelRequested = false
            st.cancelFailed = true
            throw new Error(`The cancel did not reach ComfyUI, so the render goes on: ${(e as Error).message}`)
          }
          st.cancelled = true
          run.cancelled = true
          wakeUp(st)
        })().finally(() => {
          st.cancelling = null
        })
      }
      await st.cancelling
      // The render may have moved on to scoring while the cancel was on its way: that process is stopped too.
      const now = run.state as ScoreJobState
      if (now.status === 'running' && now.phase === 'scoring') void stopChild(run, this.ctx())
    } else {
      run.cancelled = true
      void stopChild(run, this.ctx())
    }
    await run.finished
    return { ...run.state }
  }

  /** For app quit: no new job starts; a running one is cancelled and its files removed. */
  async dispose(): Promise<void> {
    this.disposed = true
    const run = this.running()
    if (!run) return
    const ended = this.cancel(run.state.gridId).then(() => undefined, () => run.finished)
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([
      ended,
      new Promise<void>((r) => {
        timer = setTimeout(r, this.d.disposeWaitMs ?? 60_000)
        timer.unref?.()
      })
    ])
    clearTimeout(timer)
  }
}
