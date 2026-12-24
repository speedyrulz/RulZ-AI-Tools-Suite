// The likeness score of a sweep: how much each image looks like a person, from reference photos. One run at a time (a
// scoring, or the download of the scoring models), with RulZ AI Trainer's command on the CPU (run.ts). Results go to
// likeness.json in the grid's folder (store.ts). Nothing of the photos is logged; the request file with their paths lives
// in the app's data only while the scoring runs, and one left by a crash is removed when the app starts.
import { EventEmitter } from 'node:events'
import { rmSync } from 'node:fs'
import { mkdir, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { gridRowParts, type GridJob } from '@shared/grid'
import {
  groupKey,
  MAX_IMAGES,
  SCORE_CONTRACT,
  type GroupScore,
  type LikenessJobState,
  type LikenessPhoto,
  type LikenessStatus,
  type LikenessView,
  type PictureScore,
  type ScorerState
} from '@shared/likeness'
import type { ChildContext } from '../proc/childRun'
import { baselineGroups } from './baseline'
import { PhotoList, photoPathOk, photoStamps, samePhotos } from './photos'
import { BadResult, buildRequest, mapResult, type SentImage } from './result'
import { CHECK_MS, IDLE_MS, runCli, STALL_MS, type CliEvent, type CliOutcome, type CliRun } from './run'
import { LikenessStore, NEWER_TEXT, type LikenessFile, type UsedPhoto } from './store'
import { findTrainer, type Trainer } from './trainer'

export const BUSY_TEXT = 'The likeness of a grid is being scored. Wait for it to finish or cancel it first.'
export const DOWNLOADING_TEXT = 'The scoring models are being downloaded. Wait for it to finish first.'
export const DOES_NOT_START = 'RulZ AI Trainer is installed, but its scoring command does not start. Update or reinstall it from the RulZ AI Tools Suite launcher.'
export const WRONG_CONTRACT = 'RulZ AI Trainer and RulZ Model Merger do not use the same scoring version. Update both from the RulZ AI Tools Suite launcher.'
export const BAD_RESULT = 'The likeness result could not be used. Update RulZ AI Trainer and RulZ Model Merger from the launcher, then score again.'
const CLOSING = 'The app is closing.'
const ID_PATTERN = /^[A-Za-z0-9_-]+$/
/** A plain image file name in the grid's folder. */
const CELL_FILE = /^[^\\/:]+\.(png|jpe?g|webp)$/i

export interface LikenessDeps {
  /** The app's data folder (the chosen photos and the files of a run go into <it>\likeness). */
  userDataDir: string
  /** %APPDATA%, where the launcher keeps installed.json. */
  appData: string
  gridsDir: string
  appVersion: string
  /** The folder with winhost.py and ctrlc.py (engine/win). */
  helpersDir: string
  grids: { getJob(id: string): Promise<GridJob | null>; isBusy(): boolean }
  /** SSIM / LPIPS scoring. */
  scores: { isBusy(): boolean }
  /** The file dialog: the chosen paths, null when cancelled. */
  pickPhotos: () => Promise<string[] | null>
  exists?: (path: string) => boolean
  readText?: (path: string) => string
  /** Test hooks. */
  start?: ChildContext['start']
  killMs?: number
  idleMs?: number
  stallMs?: number
  checkMs?: number
  disposeWaitMs?: number
  now?: () => number
  baseEnv?: NodeJS.ProcessEnv
}

interface Run {
  state: LikenessJobState
  cancelled: boolean
  cli: CliRun | null
  finished: Promise<void>
}

interface Plan {
  job: GridJob
  trainer: Trainer
  images: SentImage[]
  /** The groups made without any LoRA. */
  baseline: Set<string>
  photos: string[]
  stamps: UsedPhoto[]
}

/** What `check` said, or why it cannot be used. */
export function readCheck(o: CliOutcome, trainerVersion: string): ScorerState {
  const unavailable = (reason: string): ScorerState => ({ state: 'unavailable', reason })
  if (o.kind === 'error') {
    // its own error event says why; anything else means that it does not run
    const said = o.events.some((e) => e.event === 'error')
    return unavailable(said && o.message ? o.message : DOES_NOT_START)
  }
  const ev = o.events.find((e) => e.event === 'check')
  if (o.kind !== 'ok' || !ev) return unavailable(DOES_NOT_START)
  if (ev.contract !== SCORE_CONTRACT) return unavailable(WRONG_CONTRACT)
  const models = (ev.models ?? {}) as Record<string, { present?: unknown; mb?: unknown } | null | undefined>
  const model = (k: string): { present: boolean; mb: number } => {
    const m = models[k]
    return { present: m?.present === true, mb: typeof m?.mb === 'number' && Number.isFinite(m.mb) && m.mb > 0 ? m.mb : 0 }
  }
  const [face, second, body] = [model('face'), model('secondFace'), model('body')]
  const base = {
    trainerVersion: typeof ev.version === 'string' && ev.version ? ev.version : trainerVersion,
    secondFace: second.present,
    missingMB: Math.round([face, second, body].reduce((n, m) => n + (m.present ? 0 : m.mb), 0))
  }
  return face.present && body.present ? { state: 'ready', ...base } : { state: 'needs-models', ...base }
}

export class LikenessService extends EventEmitter {
  private current: Run | null = null
  private last: LikenessJobState | null = null
  /** `check` runs on their way (the quit stops them). */
  private checks = new Set<CliRun>()
  private checking: Promise<ScorerState> | null = null
  private disposed = false
  private readonly store: LikenessStore
  private readonly photoList: PhotoList

  constructor(private readonly d: LikenessDeps) {
    super()
    this.store = new LikenessStore(d.gridsDir)
    this.photoList = new PhotoList(join(d.userDataDir, 'likeness'))
    // Before any run can start: the request of a crashed one names the photos.
    try {
      rmSync(this.runDir(), { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
    } catch {
      // the next scoring removes it
    }
  }

  /** The files of one scoring. */
  private runDir(): string {
    return join(this.d.userDataDir, 'likeness', 'run')
  }

  // ---------------------------------------------------------------- busy rules

  /** A grid is being scored, or about to be (sweeps, SSIM / LPIPS scoring and the queue wait for this). */
  isBusy(): boolean {
    return this.current?.state.kind === 'score'
  }

  /** Scoring or downloading: the PC is kept awake. */
  isActive(): boolean {
    return this.current !== null
  }

  busyMessage(): string | null {
    return this.isBusy() ? BUSY_TEXT : null
  }

  deleteMessage(id: string): string | null {
    return this.isBusy() && this.current?.state.gridId === id ? 'The likeness of this grid is being scored. Cancel it first.' : null
  }

  private refuseSecond(): void {
    if (this.disposed) throw new Error(CLOSING)
    if (this.current) throw new Error(this.current.state.kind === 'download' ? DOWNLOADING_TEXT : BUSY_TEXT)
  }

  // ---------------------------------------------------------------- reading

  async status(): Promise<LikenessStatus> {
    const [scorer, photos] = await Promise.all([this.scorer(), this.photoList.photos()])
    return { scorer, photos }
  }

  private trainer(): ReturnType<typeof findTrainer> {
    return findTrainer({ appData: this.d.appData, exists: this.d.exists, readText: this.d.readText })
  }

  private ctx(): ChildContext {
    return { helpersDir: this.d.helpersDir, killMs: this.d.killMs ?? 5000, start: this.d.start }
  }

  private cli(trainer: Trainer, args: string[], idleMs: number, timeoutMessage: string, onEvent?: (e: CliEvent) => void): CliRun {
    return runCli({ ctx: this.ctx(), trainer, args, idleMs, stallMs: this.d.stallMs ?? STALL_MS, timeoutMessage, baseEnv: this.d.baseEnv, onEvent })
  }

  /** Whether the Trainer and its models are there. Calls that overlap share one `check`. */
  private scorer(): Promise<ScorerState> {
    const found = this.trainer()
    if (!found.ok) return Promise.resolve({ state: 'unavailable', reason: found.reason })
    if (this.disposed) return Promise.resolve({ state: 'unavailable', reason: CLOSING })
    if (this.checking) return this.checking
    const run = this.cli(found.trainer, ['check'], this.d.checkMs ?? CHECK_MS, DOES_NOT_START)
    this.checks.add(run)
    this.checking = run.done
      .then((o) => (o.kind === 'cancelled' ? ({ state: 'unavailable', reason: CLOSING } as ScorerState) : readCheck(o, found.trainer.version)))
      .finally(() => {
        this.checks.delete(run)
        this.checking = null
      })
    return this.checking
  }

  async pickPhotos(): Promise<LikenessPhoto[]> {
    const paths = await this.d.pickPhotos()
    if (paths && paths.length > 0) {
      if (!paths.some(photoPathOk)) throw new Error('Choose image files (png, jpg, webp or bmp).')
      await this.photoList.set(paths)
    }
    return this.photoList.photos()
  }

  /** The finished images of a grid that are on disk, with their size and modified time. */
  private async images(job: GridJob): Promise<SentImage[]> {
    const out = await Promise.all(
      job.cells.map(async (c, index): Promise<SentImage | null> => {
        if (c.status !== 'done' || !c.file || !CELL_FILE.test(c.file)) return null
        try {
          const s = await stat(join(this.d.gridsDir, job.id, c.file))
          return s.isFile() ? { index, file: c.file, size: s.size, mtimeMs: Math.floor(s.mtimeMs) } : null
        } catch {
          return null
        }
      })
    )
    return out.filter((x): x is SentImage => x !== null)
  }

  private async job(gridId: unknown): Promise<GridJob> {
    const job = typeof gridId === 'string' && ID_PATTERN.test(gridId) ? await this.d.grids.getJob(gridId) : null
    if (!job) throw new Error('That grid is not known.')
    return job
  }

  /** The saved scores as far as they belong to the images that are there now. */
  async view(gridId: unknown): Promise<LikenessView> {
    const job = await this.job(gridId)
    const view: LikenessView = { cells: job.cells.map(() => null), groups: [], outdated: 0, meta: null, otherPhotos: null, blocked: null }
    let file: LikenessFile | null
    try {
      const read = await this.store.read(job.id)
      if (read.newer) return { ...view, blocked: NEWER_TEXT }
      file = read.file
    } catch (e) {
      return { ...view, blocked: (e as Error).message }
    }
    if (!file) return view
    const stored = new Map(file.images.map((im) => [im.file, im]))
    const members = new Map<string, Array<{ index: number; file: string }>>()
    for (const now of await this.images(job)) {
      const key = groupKey(job.request, job.cells[now.index])
      members.set(key, [...(members.get(key) ?? []), now])
      const was = stored.get(now.file)
      if (!was || was.size !== now.size || was.mtimeMs !== now.mtimeMs) {
        view.outdated++
        continue
      }
      const { file: _file, size: _size, mtimeMs: _mtime, ...score } = was
      view.cells[now.index] = score satisfies PictureScore
    }
    // A group's score counts only when it was made from exactly the images the group has now, none of them changed.
    for (const [key, images] of members) {
      if (images.some((im) => view.cells[im.index] === null)) continue
      const names = new Set(images.map((im) => im.file))
      const saved = file.groups.find((g) => g.files.length === names.size && g.files.every((f) => names.has(f)))
      if (!saved) continue
      const cell = job.cells[images[0].index]
      const { files: _files, ...score } = saved
      view.groups.push({
        ...score,
        key,
        col: cell.col,
        yi: job.request.axisY ? gridRowParts(job.request, cell.row).yi : 0
      } satisfies GroupScore)
    }
    view.groups.sort((a, b) => a.yi - b.yi || a.col - b.col)
    // A group without a current score (an image of it is gone, say, or all of them) must not let another one be called
    // the best.
    if ((view.groups.length < members.size || view.groups.length < file.groups.length) && view.outdated === 0) view.outdated = 1
    const chosen = await this.photoList.photos()
    const here = await photoStamps(chosen.filter((p) => !p.missing).map((p) => p.path))
    const gone = chosen.filter((p) => p.missing).map((p) => p.name)
    // Without any photo there is nothing to score again with.
    if (file.photos.length > 0 && here.length > 0 && !samePhotos(file.photos, here, gone)) view.otherPhotos = file.photos.map((p) => p.name)
    const { at, trainerVersion, secondFace, zeroPoint, faceUsed, faceFound, bodyUsed, bodyFound, notes } = file
    view.meta = { at, trainerVersion, secondFace, zeroPoint, faceUsed, faceFound, bodyUsed, bodyFound, notes }
    return view
  }

  /** The job that is running, or the last one that ended (for a page that was opened later). */
  jobState(): LikenessJobState | null {
    const s = this.current?.state ?? this.last
    return s ? { ...s } : null
  }

  // ---------------------------------------------------------------- running

  private put(run: Run, change: Partial<LikenessJobState>): void {
    run.state = { ...run.state, ...change }
    this.emit('state', { ...run.state })
  }

  private register(kind: 'score' | 'download', gridId: string | null): Run {
    const run: Run = {
      state: { kind, gridId, status: 'running', step: 'Starting', done: null, total: null, error: null },
      cancelled: false,
      cli: null,
      finished: Promise.resolve()
    }
    this.current = run
    return run
  }

  private launch(run: Run, work: () => Promise<void>): LikenessJobState {
    this.put(run, {})
    run.finished = work()
      .then(
        () => this.put(run, { status: run.cancelled ? 'cancelled' : 'done' }),
        (e) => this.put(run, { status: 'error', error: (e as Error).message || 'The scoring failed.' })
      )
      .finally(() => {
        this.last = { ...run.state }
        if (this.current === run) this.current = null
      })
    return { ...run.state }
  }

  /** One command of a run. Null when the run was cancelled; throws its error. */
  private async step(run: Run, trainer: Trainer, args: string[], idleMs: number, timeoutMessage: string): Promise<CliOutcome | null> {
    if (run.cancelled) return null
    run.cli = this.cli(trainer, args, idleMs, timeoutMessage, (ev) => {
      if (ev.event !== 'progress' || run.cancelled) return
      const total = typeof ev.total === 'number' && ev.total > 0 ? ev.total : null
      const done = total !== null && typeof ev.done === 'number' && Number.isFinite(ev.done) ? Math.min(total, Math.max(0, ev.done)) : null
      this.put(run, { step: typeof ev.step === 'string' ? ev.step.slice(0, 200) : run.state.step, done, total: done === null ? null : total })
    })
    const o = await run.cli.done
    // An error also of a cancelled run: the process could not be ended.
    if (o.kind === 'error') throw new Error(o.message)
    return o.kind === 'cancelled' || run.cancelled ? null : o
  }

  async start(gridId: unknown): Promise<LikenessJobState> {
    this.refuseSecond()
    if (this.d.grids.isBusy()) throw new Error('A sweep is running. Wait for it to finish first.')
    if (this.d.scores.isBusy()) throw new Error('SSIM and LPIPS scores are being made. Wait for them to finish or cancel them first.')
    // Registered before anything is awaited, so nothing can start in between.
    const run = this.register('score', typeof gridId === 'string' ? gridId : null)
    let plan: Plan
    try {
      plan = await this.plan(gridId)
      if (this.disposed) throw new Error(CLOSING)
    } catch (e) {
      this.current = null
      throw e
    }
    return this.launch(run, () => this.score(run, plan))
  }

  private async plan(gridId: unknown): Promise<Plan> {
    const job = await this.job(gridId)
    if (job.status === 'running') throw new Error('This grid is still running. Wait for it to finish first.')
    const images = await this.images(job)
    if (images.length === 0) throw new Error('This grid has no images to score.')
    if (images.length > MAX_IMAGES) throw new Error(`RulZ AI Trainer scores up to ${MAX_IMAGES} images at a time.`)
    const chosen = await this.photoList.photos()
    const photos = chosen.filter((p) => !p.missing).map((p) => p.path)
    if (photos.length === 0) throw new Error(chosen.length === 0 ? 'Choose reference photos first.' : 'None of the chosen photos is there anymore. Choose photos again.')
    const found = this.trainer()
    if (!found.ok) throw new Error(found.reason)
    if ((await this.store.read(job.id)).newer) throw new Error(NEWER_TEXT)
    return { job, trainer: found.trainer, images, baseline: await baselineGroups(job, this.d.gridsDir), photos, stamps: await photoStamps(photos) }
  }

  private async score(run: Run, plan: Plan): Promise<void> {
    const { job, trainer, images, baseline, photos, stamps } = plan
    this.put(run, { step: 'Checking RulZ AI Trainer' })
    const check = await this.step(run, trainer, ['check'], this.d.checkMs ?? CHECK_MS, DOES_NOT_START)
    if (!check) return
    const scorer = readCheck(check, trainer.version)
    if (scorer.state === 'unavailable') throw new Error(scorer.reason)
    if (scorer.state === 'needs-models') throw new Error('The scoring models are not downloaded. Download them first.')
    const dir = this.runDir()
    const request = join(dir, 'request.json')
    const result = join(dir, 'result.json')
    try {
      await rm(dir, { recursive: true, force: true })
      await mkdir(dir, { recursive: true })
      await writeFile(request, JSON.stringify(buildRequest(job, images, baseline, photos, (f) => join(this.d.gridsDir, job.id, f))), 'utf8')
      const done = await this.step(run, trainer, ['score', '--request', request, '--out', result], this.d.idleMs ?? IDLE_MS, 'The scoring did not answer for 10 minutes, so it was stopped.')
      if (!done) return
      let file: LikenessFile
      try {
        file = mapResult(JSON.parse(await readFile(result, 'utf8')) as unknown, job, images, baseline, stamps, (this.d.now ?? Date.now)(), this.d.appVersion)
      } catch (e) {
        // Why it was refused: only the reason, never the text of the file.
        console.warn('The likeness result was refused:', e instanceof BadResult ? e.message : 'it could not be read')
        throw new Error(BAD_RESULT)
      }
      if (run.cancelled) return
      await this.store.write(job.id, file)
    } finally {
      // A folder that cannot be removed now goes with the next run.
      await rm(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }).catch(() => undefined)
    }
  }

  /** Downloads the missing scoring models with the Trainer's own code. Only ever called from the user's click. */
  download(): LikenessJobState {
    this.refuseSecond()
    const found = this.trainer()
    if (!found.ok) throw new Error(found.reason)
    const run = this.register('download', null)
    return this.launch(run, async () => {
      await this.step(run, found.trainer, ['download'], this.d.idleMs ?? IDLE_MS, 'The download did not make progress for 10 minutes, so it was stopped.')
    })
  }

  async cancel(): Promise<LikenessJobState | null> {
    const run = this.current
    if (!run) return this.jobState()
    run.cancelled = true
    run.cli?.cancel()
    await run.finished
    return this.jobState()
  }

  /** For app quit: no new run starts, and every program of this service is stopped. */
  async dispose(): Promise<void> {
    this.disposed = true
    const checks = [...this.checks]
    for (const c of checks) c.cancel()
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([
      Promise.all([this.cancel(), ...checks.map((c) => c.done)]),
      new Promise<void>((r) => {
        timer = setTimeout(r, this.d.disposeWaitMs ?? 30_000)
        timer.unref?.()
      })
    ])
    clearTimeout(timer)
  }
}
