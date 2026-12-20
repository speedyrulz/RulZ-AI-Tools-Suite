// Similarity scores of a sweep. One job at a time: (for Model A alone) render one reference image per page on the
// connected ComfyUI server, then score every cell on the CPU in WSL with score_images.py (ComfyUI's Python, its own
// process, nothing downloaded). Results go to scores.json in the grid's folder (scoreStore.ts); grid.json is never written.
//
// The reference render has its own small loop, state, cancel and event. It does not use GridService's run(): that one
// writes grid.json and is listed as a grid. Busy rules are shared with GridService through its deps (externalBusy,
// deleteBlocked) and this class's checks.
import { EventEmitter } from 'node:events'
import { mkdir, readdir, rename, rmdir, stat, unlink, writeFile, readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { StringDecoder } from 'node:string_decoder'
import { gridCellPrompt, gridCellSeed, gridPageCount, gridRowOf, type GridJob, type GridTemplateInfo } from '@shared/grid'
import type { MergeRecipe } from '@shared/merge'
import {
  PURE_A_NAME,
  PURE_A_TEMP_NAME,
  referenceKey,
  referenceProblem,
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
import type { MergeConnection } from '../merge/runner'
import { toUncPath } from '../merge/wslFiles'
import { LineSplitter } from '../quant/logic'
import { buildQuantStopScript } from '../quant/scripts'
import { toWslPath, type WslRunner } from '../server/wsl'
import { openOutcomeSocket, renderPrompt, sleep, stopPrompt, wakeUp, type GridClient, type RenderState } from './render'
import { buildScoreScript, parseScoreLine, type ScoreSummary } from './scoreScripts'
import pythonScript from './score_images.py?raw'
import { NEWER_TEXT, ScoreStore } from './scoreStore'
import { buildGridPrompt, checkTemplateForRecipe, inspectTemplate } from './template'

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
  wsl: WslRunner
  settings: () => OwnServerSettings
  appVersion: string
  gridsDir: string
  grids: ScoreGrids
  client: (url: string) => GridClient
  getConnection: () => Promise<MergeConnection>
  /** The installed engine folder in WSL (the one that holds `mqo/`) of this distro. */
  engineDir: (distro: string) => Promise<string>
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
  toUnc?: (distro: string, absWslPath: string) => string
  toWsl?: (winPath: string) => string
}

interface Proc {
  pid: number | null
  start: string | null
  exited: boolean
  stopping: boolean
  giveUp: () => void
}

interface Run {
  job: GridJob
  state: ScoreJobState
  rerender: boolean
  own: boolean
  /** The settings of this run, taken once at its start: the distro never changes under a running job. */
  s: OwnServerSettings
  /** Reference render only. */
  render: RenderState | null
  cancelled: boolean
  proc: Proc | null
  finished: Promise<void>
}

const quietly = async (fn: () => Promise<unknown>): Promise<void> => {
  try {
    await fn()
  } catch {
    /* already gone */
  }
}

class StopUnconfirmed extends Error {
  constructor() {
    super('The scoring was cancelled, but WSL did not confirm that its process ended. It may go on using the processor for a while; nothing was saved.')
  }
}

/** The recipe of the pure A image: model A alone, loaded with the recipe's weight type, no LoRAs. */
export function pureARecipe(recipe: MergeRecipe): MergeRecipe {
  return { ...recipe, mode: 'bake', loras: [], clip: 'a', vae: 'a' }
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
  private unc(s: OwnServerSettings, p: string): string {
    return (this.d.toUnc ?? toUncPath)(s.distro, p)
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

  /** Why scoring cannot run at all (no WSL setup of the app's own), or null. */
  setupProblem(s: OwnServerSettings = this.d.settings()): string | null {
    if (!s.distro.trim() || !s.comfyDir.trim() || !s.python.trim()) {
      return 'Scoring runs in the app’s own WSL set-up with ComfyUI’s Python. Set the WSL distro, the ComfyUI folder and Python on the Server page first.'
    }
    return null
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
    const entries = read.file ? Object.values(read.file.entries) : []
    let pureA: PureARender | null = null
    const render = read.file?.pureARender
    if (render && render.files.length === gridPageCount(job.request) && (await this.filesExist(job.id, render.files))) pureA = render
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
      const kept = !!have && have.files.length === gridPageCount(job.request) && (await this.filesExist(job.id, have.files))
      renderNeeded = rerender || !kept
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
        const row = gridRowOf(job.request, page, 0)
        const prompt = t.buildGridPrompt(templateJson as Record<string, unknown>, info, recipe, gridCellPrompt(job.request, row), gridCellSeed(job.request, row))
        st.promptId = null
        const r = await renderPrompt(st, prompt, outputs, `rulz-model-merger-ref-${job.id}`, { pollMs: this.d.pollMs, historyRetryMs: this.d.historyRetryMs })
        if (r.status === 'cancelled') {
          await cleanTemps()
          return null
        }
        if (r.status === 'error') throw new Error(`Image ${page + 1} of ${pages} failed: ${r.message}`)
        const tempName = `ref-a-new-p${page}.${r.ext}`
        try {
          await writeFile(join(dir, tempName), r.bytes)
        } catch (e) {
          throw new Error(`The reference image could not be saved: ${(e as Error).message}`)
        }
        temps.push(tempName)
        files.push(`ref-a-p${page}.${r.ext}`)
      }
      if (st.cancelled) {
        await cleanTemps()
        return null
      }
      // All pages are rendered. The old scores go FIRST, then the images are swapped, then the new render is recorded: a
      // failure or a crash at any point leaves "no Model A alone scores", never old scores next to new images.
      await this.store.update(job, (f) => {
        delete f.entries.pureA
        delete f.pureARender
      })
      try {
        for (const name of await readdir(dir)) if (PURE_A_NAME.test(name)) await unlink(join(dir, name))
        for (let page = 0; page < pages; page++) await rename(join(dir, temps[page]), join(dir, files[page]))
      } catch (e) {
        for (const name of await readdir(dir).catch(() => [] as string[])) if (PURE_A_NAME.test(name)) await quietly(() => unlink(join(dir, name)))
        throw new Error(`The new reference images could not be put in place, so Model A alone has no reference now: ${(e as Error).message}`)
      }
      const render: PureARender = { files, serverUrl: url, serverVersion: conn.version, renderedAt: this.now() }
      await this.store.update(job, (f) => {
        f.pureARender = render
      })
      this.progress(run, 'rendering', pages, pages, true)
      return render
    } catch (e) {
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
    const toWsl = this.d.toWsl ?? toWslPath
    const imagePath = (file: string): string => toWsl(join(this.d.gridsDir, job.id, file))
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
    const engine = await this.d.engineDir(s.distro)
    const staging = await (this.d.stagingDir ?? (() => resolveStagingDir(this.d.wsl, s.distro, s.baseDir)))()
    if (this.disposed || run.cancelled) return null
    const id = (this.d.newId ?? (() => `score-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`))()
    const jobDir = `${staging}/${id}`
    const scriptPath = `${jobDir}/score_images.py`
    const jobPath = `${jobDir}/job.json`
    let ownsDir = false
    const remove = async (): Promise<void> => {
      if (!ownsDir) return
      for (const p of [scriptPath, jobPath]) await quietly(() => unlink(this.unc(s, p)))
      await quietly(() => rmdir(this.unc(s, jobDir)))
    }
    this.progress(run, 'scoring', 0, pairs.length, true)
    try {
      await mkdir(this.unc(s, jobDir))
      ownsDir = true
      // A Windows checkout bundles the script with CRLF.
      await writeFile(this.unc(s, scriptPath), pythonScript.replace(/\r\n/g, '\n'), 'utf8')
      await writeFile(this.unc(s, jobPath), `${JSON.stringify({ engine, pairs })}\n`, 'utf8')
      if (this.disposed || run.cancelled) return null
      return await this.compute(run, s, buildScoreScript(s, { jobDir, scriptPath, jobPath }), pairs.length)
    } finally {
      await remove()
    }
  }

  /** Runs the Python process to its end. Resolves with its result, or null when it was cancelled. */
  private async compute(run: Run, s: OwnServerSettings, script: string, expected: number): Promise<ScoreSummary | null> {
    let error: string | null = null
    let result: { summary: ScoreSummary | null } | null = null
    let lastErrLine = ''
    let lost = false
    const code = await new Promise<number | null>((resolve, reject) => {
      const child = this.d.wsl.spawn(s.distro, script)
      const proc: Proc = { pid: null, start: null, exited: false, stopping: false, giveUp: () => undefined }
      run.proc = proc
      // Cancelled while the process was starting: it is named by its first lines, or given up on after a while.
      if (run.cancelled) void this.stopProc(run, s)
      const onOut = (line: string): void => {
        const l = parseScoreLine(line, expected)
        if (l?.type === 'pid') proc.pid = l.pid
        else if (l?.type === 'start') {
          proc.start = l.start
          // Cancelled before the process could be named.
          if (run.cancelled) void this.stopProc(run, s)
        } else if (l?.type === 'error') error = l.message
        else if (l?.type === 'result') result = l
        else if (l?.type === 'progress' && !run.cancelled) this.progress(run, 'scoring', l.done, expected)
      }
      const onErr = (line: string): void => {
        if (line.trim()) lastErrLine = line.trim()
      }
      const streams = [
        { from: child.stdout, dec: new StringDecoder('utf8'), split: new LineSplitter(), handle: onOut },
        { from: child.stderr, dec: new StringDecoder('utf8'), split: new LineSplitter(), handle: onErr }
      ]
      for (const st of streams) {
        st.from?.on('data', (c: Buffer | string) => {
          for (const l of st.split.push(typeof c === 'string' ? c : st.dec.write(c))) st.handle(l.replace(/\0/g, ''))
        })
      }
      const finish = (exit: number | null): void => {
        if (proc.exited) return
        for (const st of streams) for (const l of [...st.split.push(st.dec.end()), ...st.split.flush()]) st.handle(l.replace(/\0/g, ''))
        proc.exited = true
        run.proc = null
        resolve(exit)
      }
      proc.giveUp = () => {
        lost = true
        child.kill()
        finish(null)
      }
      child.on('error', (e) => {
        proc.exited = true
        run.proc = null
        reject(new Error(`WSL could not be started: ${e.message}`))
      })
      child.on('close', finish)
    })
    if (lost) throw new StopUnconfirmed()
    if (run.cancelled) return null
    if (error) throw new Error(error)
    const summary = (result as { summary: ScoreSummary | null } | null)?.summary
    if (code === 0 && summary) return summary
    if (code === 0) throw new Error('The scoring ended without a usable result. Nothing was saved.')
    throw new Error(`The scoring stopped unexpectedly${code === null ? '' : ` (code ${code})`}${lastErrLine ? `: ${lastErrLine.slice(0, 300)}` : '.'}`)
  }

  /** SIGINT to this job's process, SIGKILL when it is still there after killMs; then stop waiting for it. */
  private async stopProc(run: Run, s: OwnServerSettings): Promise<void> {
    const p = run.proc
    if (!p || p.exited || p.stopping) return
    const named = p.pid !== null && p.start !== null
    const wait = (): Promise<void> => new Promise((r) => setTimeout(r, this.d.killMs ?? 5000))
    if (!named) {
      await wait()
      if (!p.exited && !p.stopping) p.giveUp()
      return
    }
    p.stopping = true
    for (const signal of ['INT', 'KILL'] as const) {
      await this.d.wsl.run(s.distro, buildQuantStopScript(p.pid as number, signal, p.start as string), { timeoutMs: 15000 }).catch(() => undefined)
      if (p.exited) return
      await wait()
      if (p.exited) return
    }
    p.giveUp()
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
      if (now.status === 'running' && now.phase === 'scoring') void this.stopProc(run, run.s)
    } else {
      run.cancelled = true
      void this.stopProc(run, run.s)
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
