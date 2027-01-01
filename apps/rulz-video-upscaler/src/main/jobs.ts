// A render: the checks before it, the command for the engine, its events, and what is done at the end. It works on the
// project as it was at the start, so the person can close the source or open another one meanwhile.
import { promises as fs } from 'node:fs'
import { basename } from 'node:path'
import { cleanCuts, HDR_LONGEST } from '@shared/geometry'
import { H3_LICENCE, LICENCES, type Download, type Job, type JobState, type Mode, type OpenSource, type Project, type SourceInfo } from '@shared/types'
import type { EngineControl } from './engine/control'
import { explainExit } from './engine/failure'
import type { EngineExit, EngineHost } from './engine/host'
import { fileProblem, UserError } from './errors'
import { mustBeWritable } from './folders'
import { freeBytes, isFullPath, isRecord } from './files'
import type { Photos } from './photos'
import { cleanSpots, type Results } from './results'
import type { SettingsStore } from './settings'
import { skinFields } from './projects'
import type { Sources } from './sources'
import type { AppStore } from './store'

const GB = 1e9
const OUTPUT_FREE = 2 * GB
const WORK_FREE = 5 * GB
/** The engine is asked to stop first, and ended after this time. */
const STOP_MS = 20_000
const THUMB_WIDTH = 480

export interface JobsDeps {
  store: AppStore
  settings: SettingsStore
  engine: EngineControl
  host: EngineHost
  sources: Sources
  photos: Photos
  results: Results
  awake: (reason: string, on: boolean) => void
  /** Has others give back the graphics card before a render with this mode. Never throws. */
  makeRoom?: (mode: Mode, signal: AbortSignal) => Promise<void>
  /** The render ended by itself, well or not. */
  ended?: (job: Job) => void
  stopMs?: number
}

const FINAL: readonly JobState[] = ['done', 'stopped', 'error']
const STATES: readonly JobState[] = ['starting', 'running', 'stopping', ...FINAL]

const isNumber = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const text = (v: unknown, otherwise: string): string => (typeof v === 'string' ? v : otherwise)
const pair = (v: unknown): Job['part'] => (isRecord(v) && isNumber(v.n) && isNumber(v.of) ? { n: v.n, of: v.of } : null)

function readDownload(v: unknown): Download | null {
  if (!isRecord(v) || typeof v.name !== 'string' || !isNumber(v.done)) return null
  return { name: v.name, done: v.done, total: isNumber(v.total) ? v.total : null, speed: isNumber(v.speed) ? v.speed : 0 }
}

/** Real skin is a step of this render. */
const withSkin = (p: Project): boolean => p.mode === 'skin' || (p.skin.on && p.mode !== 'hdr')

/** The job in the engine's words (docs/engine-protocol.md). */
export function startCommand(info: SourceInfo, project: Project, output: string, photoPath: (id: string) => string): Record<string, unknown> {
  const cuts = cleanCuts(project.cuts ?? [0], info.frames)
  return {
    source: info.path,
    mode: project.mode,
    speed: project.speed,
    size: project.size,
    how: project.how,
    faithful: project.faithful && (project.mode === 'upscale' || project.mode === 'objects'),
    cuts,
    skipped: project.skipped.filter((s) => cuts.includes(s)),
    output,
    ...(project.mode === 'taomate'
      ? { taomate: { text: project.taomate.text, repaint: project.taomate.repaint, photos: project.taomate.photos.map((p) => ({ photo: photoPath(p.photo.id), text: p.text, shot: p.shot })) } }
      : {}),
    ...(withSkin(project) ? { skin: skinFields(project.skin) } : {}),
    boxes: project.mode !== 'upscale' && project.mode !== 'objects' ? [] : project.boxes.map((b) => ({ ...b, photo: b.photo ? photoPath(b.photo.id) : null }))
  }
}

interface Work {
  /** The engine's name of the job, null until it answered. */
  id: string | null
  info: SourceInfo
  project: Project
  /** A copy the window can play, when it cannot play the source. */
  copy: string | null
  /** The person asked to stop. */
  stopping: boolean
  /** Comes with `stopping`. */
  stop: AbortController
  /** The files are made; only the entry in the list is missing. */
  made: boolean
  over: Promise<void>
  finish: () => void
}

export class Jobs {
  private work: Work | null = null
  private count = 0

  constructor(private readonly d: JobsDeps) {
    d.host.on('job', (job) => this.event(job))
    d.host.on('exit', (exit) => this.engineGone(exit))
  }

  /** A render runs or is being stopped. */
  get running(): boolean {
    return this.work !== null
  }

  private get job(): Job | null {
    return this.d.store.get().job
  }

  private set(change: Partial<Job>): void {
    if (this.job) this.d.store.update({ job: { ...this.job, ...change } })
  }

  /** Throws a sentence when the open project cannot be rendered now. The files and the drives are looked at by `start`. */
  check(): OpenSource {
    if (this.work) throw new UserError('A render is running already. Wait until it is finished, or stop it.', 'app')
    const source = this.d.sources.mustBeOpen()
    const { info, project, looking } = source
    this.d.engine.mustBeReady()
    const { licences, h3Licence } = this.d.settings.get()
    if (project.mode === 'taomate') {
      if (h3Licence?.version !== H3_LICENCE) throw new UserError('TaoMate draws with MiniMax H3. Read its license and say which case is yours first: press Start with TaoMate chosen.', 'mode')
    } else if (project.mode !== 'skin' && licences.ltx !== LICENCES.ltx) throw new UserError('The first render downloads the LTX models, about 43 GB. Read and agree to their license on the Engine page, then press Start again.', 'mode')
    if (looking) throw new UserError('The app is still looking for the cuts in this video. Start again when they are found.')
    const cuts = cleanCuts(project.cuts ?? [0], info.frames)
    if (project.mode === 'objects' && project.boxes.length === 0) throw new UserError('Refine objects needs at least one box. Draw a box around what should become sharper, then start again.')
    if (project.mode === 'hdr' && info.kind === 'image') throw new UserError('HDR works with videos only. Choose Upscale for a picture.')
    if (project.mode === 'hdr' && info.hdr) throw new UserError('This video is HDR already. Choose Upscale.')
    if (project.mode === 'hdr' && info.frames > HDR_LONGEST) throw new UserError(`HDR takes videos of up to ${HDR_LONGEST} frames, and this one has ${info.frames}. Shorten it in another program first.`)
    if (project.mode === 'taomate' && info.kind === 'image') throw new UserError('TaoMate works with videos only. Choose Upscale for a picture.')
    if (project.mode === 'taomate' && info.hdr) throw new UserError('TaoMate works on normal videos, and this one is HDR. Choose Upscale.')
    if (project.mode === 'skin' && info.hdr) throw new UserError('Real skin works on normal videos, and this one is HDR. Choose Upscale and switch Real skin on there.')
    if (project.mode !== 'hdr' && cuts.every((c) => project.skipped.includes(c))) throw new UserError('Every shot is left out, so there is nothing to render. Switch at least one shot on.')
    return source
  }

  /** Throws a sentence when the render cannot start. Ends when the engine took it. `into`: a folder for this result only. */
  async start(into?: string): Promise<void> {
    const { info, project } = this.check()
    let finish: () => void = () => undefined
    const over = new Promise<void>((done) => (finish = done))
    const work: Work = { id: null, info, project, copy: this.d.sources.playableCopy, stopping: false, stop: new AbortController(), made: false, over, finish }
    // Set before anything is waited for, so that a second press of Start never starts a second render.
    this.work = work
    this.count++
    const job: Job = {
      id: `job-${Date.now().toString(36)}-${this.count}`,
      state: 'starting',
      stage: 'Starting the engine',
      detail: '',
      progress: 0,
      elapsed: 0,
      left: null,
      part: null,
      shot: null,
      download: null,
      kept: 0,
      error: null,
      sourceName: info.name,
      sourceStamp: info.stamp,
      mode: project.mode,
      resultId: null,
      note: null
    }
    const before = this.job
    this.d.store.update({ job })
    this.d.awake('render', true)
    this.d.engine.planRelease()
    try {
      const output = into ?? this.d.settings.get().outputDir
      await this.checkFiles(info, output)
      await this.d.makeRoom?.(project.mode, work.stop.signal)
      // The engine can end meanwhile, and that was the end of this render too.
      if (this.work !== work) return
      if (work.stopping) return this.close({ state: 'stopped' })
      await this.d.engine.start(true)
      if (this.work !== work) return
      if (work.stopping) return this.close({ state: 'stopped' })
      const command = startCommand(info, project, output, (id) => this.d.photos.path(id))
      // The answer comes once the engine has checked the job; WanGP is loaded after it.
      const answer = await this.d.host.request('start', { job: command }, 5 * 60_000)
      if (isRecord(answer) && typeof answer.job === 'string') work.id = answer.job
      if (work.stopping && this.work === work) await this.askToStop(work)
    } catch (e) {
      // The engine's end was already reported as the end of the job.
      if (this.work !== work) return
      this.end()
      this.d.store.update({ job: before })
      throw e
    }
  }

  private async checkFiles(info: SourceInfo, output: string): Promise<void> {
    const now = await fs.stat(info.path).catch((e) => {
      throw new UserError(fileProblem(e, `${info.name} could not be read`))
    })
    if (now.size !== info.bytes) throw new UserError(`${info.name} was changed since you opened it. Open it again, then start.`)
    await mustBeWritable(output, 'the results')
    const free = await freeBytes(output)
    if (free !== null && free < OUTPUT_FREE) throw new UserError(`Less than 2 GB are free on the drive of ${output}. Free some space, or choose another folder for results in Settings.`, 'app')
    const { engineDir } = this.d.settings.get()
    const work = await freeBytes(engineDir)
    if (work !== null && work < WORK_FREE) throw new UserError(`Less than 5 GB are free on the drive of ${engineDir}, where the finished parts are kept. Free some space or delete kept parts on the Engine page.`, 'app')
  }

  // ---------- Events ----------

  private event(e: Record<string, unknown>): void {
    const work = this.work
    // Events can come before the answer that names the job.
    if (!work || work.made || !this.job || (work.id !== null && e.id !== work.id)) return
    const state = STATES.find((s) => s === e.state) ?? this.job.state
    const now: Partial<Job> = {
      stage: text(e.stage, this.job.stage),
      detail: text(e.detail, ''),
      progress: isNumber(e.progress) ? Math.min(Math.max(e.progress, this.job.progress), 1) : this.job.progress,
      elapsed: isNumber(e.elapsed) ? e.elapsed : this.job.elapsed,
      left: isNumber(e.left) ? e.left : null,
      part: pair(e.part),
      shot: pair(e.shot),
      download: readDownload(e.download),
      kept: isNumber(e.kept) ? e.kept : this.job.kept
    }
    if (!FINAL.includes(state)) return this.set({ ...now, state: work.stopping ? 'stopping' : state })
    if (state === 'done') void this.done(work, now, e.result)
    else if (state === 'stopped') this.close({ ...now, state, left: null, download: null })
    else this.close({ ...now, state, left: null, download: null, error: text(e.error, 'The render failed. Look at the log on the Engine page.') }, true)
  }

  private async done(work: Work, now: Partial<Job>, given: unknown): Promise<void> {
    const files = isRecord(given) && Array.isArray(given.files) ? given.files.filter((f) => isFullPath(f)) : []
    if (!isRecord(given) || files.length === 0) return this.close({ ...now, state: 'error', left: null, error: 'The render ended without a file. Look at the log on the Engine page.' }, true)
    work.made = true
    const { info, project } = work
    const id = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`
    const compare = isFullPath(given.before) ? given.before : info.path
    const note = typeof given.note === 'string' && given.note ? given.note : null
    const kind = given.kind === 'image' ? 'image' : 'video'
    try {
      await this.d.results.add(
        {
          id,
          name: basename(files[0]),
          kind,
          mode: project.mode,
          speed: project.speed,
          size: project.size,
          width: isNumber(given.width) ? given.width : 0,
          height: isNumber(given.height) ? given.height : 0,
          hdr: given.hdr === true,
          faithful: project.faithful || (project.mode !== 'upscale' && project.mode !== 'objects'),
          skin: given.skin === true,
          fps: kind === 'video' ? info.fps : null,
          created: Date.now(),
          seconds: Math.round(now.elapsed ?? 0),
          files,
          playable: given.playable !== false,
          before: { name: info.name, path: compare === info.path ? (work.copy ?? compare) : compare, source: info.path },
          spots: cleanSpots(given.spots),
          note
        },
        await this.picture(files[0], kind === 'image' ? 1 : info.frames)
      )
    } catch (e) {
      // The file is made and in the list; only the list could not be written to the disk.
      console.error('RulZ Video Upscaler: the results could not be saved:', e)
    }
    this.d.store.update({ results: this.d.results.view() })
    this.d.engine.modelsAreThere(project.mode)
    this.close({ ...now, state: 'done', progress: 1, left: null, download: null, resultId: id, note }, true)
  }

  /** A small picture from the first third of the result, which says more than its first frame. */
  private async picture(file: string, frames: number): Promise<string | null> {
    try {
      // The first file can be shorter than the source, so the first frame is asked for too.
      const answer = await this.d.host.request('thumbs', { path: file, frames: [Math.floor((frames - 1) / 3), 0], width: THUMB_WIDTH }, 60_000)
      const made = isRecord(answer) && Array.isArray(answer.files) ? answer.files : []
      return made.find((f): f is string => isFullPath(f)) ?? null
    } catch {
      return null
    }
  }

  private engineGone(exit: EngineExit): void {
    const work = this.work
    if (!work || work.made) return
    if (exit.wanted) this.close({ state: 'stopped', left: null, download: null, detail: '' })
    else this.close({ state: 'error', left: null, download: null, detail: '', error: explainExit(exit.code, this.d.host.log(), 'during the render') }, true)
  }

  private close(last: Partial<Job>, tell = false): void {
    // The state first: whoever looks at it when the render is over sees its end.
    this.set(last)
    this.end()
    if (tell && this.job) this.d.ended?.(this.job)
    this.d.store.flush()
  }

  private end(): void {
    const work = this.work
    this.work = null
    this.d.awake('render', false)
    this.d.engine.planRelease()
    work?.finish()
  }

  // ---------- Stopping ----------

  /** `force`: end the engine instead of waiting for it. Ends when the render has ended, or when the engine was asked. */
  async stop(force: boolean): Promise<void> {
    const work = this.work
    if (!work) return
    if (force) {
      work.stopping = true
      work.stop.abort()
      await this.d.host.kill()
      return
    }
    if (work.stopping) return
    work.stopping = true
    work.stop.abort()
    this.set({ state: 'stopping' })
    if (work.id !== null) await this.askToStop(work)
  }

  private async askToStop(work: Work): Promise<void> {
    const limit = setTimeout(() => {
      if (this.work === work) void this.d.host.kill()
    }, this.d.stopMs ?? STOP_MS)
    void work.over.then(() => clearTimeout(limit))
    await this.d.host.request('stop', {}, 15_000).catch(() => undefined)
  }

  /** For the end of the app: asks the render to stop and waits for it. */
  async stopAndWait(): Promise<void> {
    const work = this.work
    if (!work) return
    await this.stop(false)
    await work.over
  }
}
