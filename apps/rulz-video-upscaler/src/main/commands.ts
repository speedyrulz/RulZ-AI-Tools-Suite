// Carries out the commands from outside the window (docs/commands.md). What changes the project runs in the window, the rest here.
import { askedFrame, checkArgs, COMMANDS, isCommand, type Command, type CommandArgs, type CommandName, type CommandSpec, type FacesView, type JobView, type Only, type ProjectView, type ResultsView, type SavedView, type StatusView } from '@shared/commands'
import type { Answer, AppState, EngineState, MissingModel, Mode } from '@shared/types'
import { answer, UserError } from './errors'
import { isFullPath, isRecord } from './files'
import type { EngineControl } from './engine/control'
import type { Jobs } from './jobs'
import type { Photos } from './photos'
import type { Sources } from './sources'
import type { AppStore } from './store'

export interface WindowAsk {
  id: number
  command: Command
}

export interface CommandLimits {
  /** A window that is still being loaded. */
  readyMs: number
  /** What the window does at once. Following a face has no limit. */
  askMs: number
}
const LIMITS: CommandLimits = { readyMs: 60_000, askMs: 60_000 }

const GONE = 'The window of the app was closed or loaded anew before it answered. Look at the setup with show, then try again.'
const CLOSING = 'The app is closing.'
const stopped = (): UserError => new UserError('The render was stopped before it began.', 'stopped')
const otherFile = (): UserError => new UserError('The file was closed in the app meanwhile, or another one was opened, so nothing more was done with it.', 'app')

interface Waiting {
  done: (given: Answer<unknown>) => void
  failed: (e: Error) => void
  timer: NodeJS.Timeout | null
}

/** The way to the window and back. Each ask has a number, and the window answers with it. */
export class WindowLink {
  private listening = false
  private closed = false
  private count = 0
  private readonly asks = new Map<number, Waiting>()
  private readonly waiting = new Set<{ done: () => void; failed: (e: Error) => void }>()

  constructor(
    /** False when there is no window. */
    private readonly send: (ask: WindowAsk) => boolean,
    private readonly limits: CommandLimits
  ) {}

  get listens(): boolean {
    return this.listening
  }

  /** The window listens. Once more means that it was loaded anew, and then nobody answers what was asked before. */
  ready(): void {
    this.left()
    this.listening = true
    for (const one of this.waiting) one.done()
    this.waiting.clear()
  }

  /** The window is gone, or its page is being loaded anew. */
  left(why = GONE): void {
    this.listening = false
    for (const one of this.asks.values()) one.failed(new UserError(why))
  }

  close(): void {
    this.closed = true
    this.left(CLOSING)
    for (const one of this.waiting) one.failed(new UserError(CLOSING))
  }

  /** An answer that comes too late is of no use to anybody. */
  done(id: number, given: Answer<unknown>): void {
    this.asks.get(id)?.done(given)
  }

  fail(id: number, why: string): void {
    this.asks.get(id)?.failed(new UserError(why))
  }

  /** What the window answers. Throws its sentence when it refused. */
  async ask(command: WindowAsk['command'], limit = true): Promise<unknown> {
    if (!this.listening) await this.untilReady()
    const given = await new Promise<Answer<unknown>>((done, failed) => {
      const id = ++this.count
      const end = <T>(run: (v: T) => void) => (v: T): void => {
        if (one.timer) clearTimeout(one.timer)
        this.asks.delete(id)
        run(v)
      }
      const one: Waiting = { done: end(done), failed: end(failed), timer: null }
      if (limit) one.timer = setTimeout(() => one.failed(new UserError('The window did not answer in time. It may still do what was asked: look at the setup with show before you try again.')), this.limits.askMs)
      this.asks.set(id, one)
      if (!this.send({ id, command })) one.failed(new UserError(GONE))
    })
    if (!given.ok) throw new UserError(given.message)
    return given.value
  }

  private untilReady(): Promise<void> {
    if (this.closed) throw new UserError(CLOSING)
    return new Promise((done, failed) => {
      const end = <T extends unknown[]>(run: (...v: T) => void) => (...v: T): void => {
        clearTimeout(timer)
        this.waiting.delete(one)
        run(...v)
      }
      const one = { done: end(done), failed: end(failed) }
      const timer = setTimeout(() => one.failed(new UserError('The window of the app is not ready. Look at the app, then try again.')), this.limits.readyMs)
      this.waiting.add(one)
    })
  }
}

export interface CommandsDeps {
  store: AppStore
  engine: Pick<EngineControl, 'checkModels' | 'release'>
  jobs: Jobs
  sources: Sources
  photos: Photos
  /** Opens a video, a picture or a project without a question. False when something else was opened meanwhile. `replace`: a project may take
   *  the place of another setup. */
  open: (path: string, replace: boolean) => Promise<boolean>
  /** `check` comes right before the render, and throws when it must not begin. */
  start: (into: string | undefined, check: () => void) => Promise<void>
  lookAtResults: () => Promise<void>
  busy: () => 'render' | 'install' | null
  quit: () => void
  /** The first look at the PC; before its end nobody knows whether the engine is there. */
  begun: () => Promise<unknown> | null
  send: (ask: WindowAsk) => boolean
  limits?: Partial<CommandLimits>
}

/** These never wait, so that a long command can be watched and a render can be stopped. */
const AT_ONCE: readonly CommandName[] = ['status', 'stop', 'results']
/** The app answers first and goes then. */
const QUIT_MS = 300
/** A box that is this many times as wide as the face in it. */
const AROUND_FACE = 3

const percent = (share: number, digits = 1): number => Number((share * 100).toFixed(digits))

/** How much a render with this mode downloads first, in words. none: nothing. null: nobody looked yet. */
export function downloadText(engine: Parameters<typeof toDownload>[0], mode: Mode): string | null {
  const need = toDownload(engine, mode)
  if (!need) return null
  return need.models.length === 0 && !need.all ? 'none' : sizeOf(need.models, mode, need.all)
}

export const NO_TAOMATE_HERE = 'This WanGP has no TaoMate that fits this app. Let the app install its own on the Engine page, or choose upscale.'

/** What a render with this mode downloads first. null: nobody looked yet. */
export function toDownload(engine: Pick<EngineState, 'models' | 'modelsMissing' | 'hdrMissing' | 'taomateMissing'>, mode: Mode): { models: MissingModel[]; all: boolean } | null {
  if (mode === 'skin') return { models: [], all: false }
  if (mode === 'taomate') return engine.taomateMissing && { models: engine.taomateMissing, all: false }
  if (engine.models === 'unknown' || engine.models === 'checking') return null
  if (mode === 'hdr' && !engine.hdrMissing) return null
  const models = [...(engine.models === 'ready' ? [] : engine.modelsMissing), ...(mode === 'hdr' ? (engine.hdrMissing ?? []) : [])]
  return { models, all: engine.models === 'missing' || (engine.models === 'partial' && engine.modelsMissing.length === 0) }
}

function sizeOf(models: readonly MissingModel[], mode: Mode, all: boolean): string {
  const known = models.reduce((sum, m) => sum + (m.bytes ?? 0), 0)
  const size = known >= 1e9 ? `${(known / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(known / 1e6))} MB`
  if (known > 0) return models.some((m) => m.bytes === null) ? `more than ${size}` : size
  return all ? `about ${mode === 'taomate' ? 42 : 43} GB` : 'of a size that is not known'
}

export function jobView({ job, results }: Pick<AppState, 'job' | 'results'>): JobView | null {
  if (!job) return null
  const { id, sourceName, state, stage, detail, progress, elapsed, left, download, error, note, resultId } = job
  return {
    id,
    file: sourceName,
    state,
    stage,
    detail,
    percent: percent(progress),
    elapsed,
    left,
    download: download && { name: download.name, done: download.done, total: download.total },
    error,
    note,
    files: results.find((r) => r.id === resultId)?.files.map((f) => f.path) ?? []
  }
}

export class Commands {
  private readonly link: WindowLink
  private last: Promise<unknown> = Promise.resolve()
  private closed = false
  /** How often stop came, also when nothing was running: a row of files has to hear of it between two renders too. */
  private stops = 0
  /** Commands that lead to a render and are not over yet, and which of them is the start itself. */
  private readonly coming = new Set<{ start: boolean }>()

  constructor(private readonly d: CommandsDeps) {
    this.link = new WindowLink(d.send, { ...LIMITS, ...d.limits })
  }

  // ---------- the window ----------

  windowReady(): void {
    this.link.ready()
  }

  windowLeft(): void {
    this.link.left()
  }

  /** What the window says about a command. Throws when it is no answer at all. */
  windowDone(id: unknown, given: unknown): void {
    const refuse = (): never => {
      throw new UserError('This call is not valid.')
    }
    if (!Number.isSafeInteger(id) || (id as number) < 1) return refuse()
    if (isRecord(given) && given.ok === true) return this.link.done(id as number, { ok: true, value: given.value ?? null })
    if (isRecord(given) && given.ok === false && typeof given.message === 'string' && given.message) return this.link.done(id as number, { ok: false, message: given.message })
    // Whoever waits would wait for ever.
    this.link.fail(id as number, 'The window gave no usable answer.')
    return refuse()
  }

  /** The app is going away, or `quit` was answered and it goes in a moment. */
  get closing(): boolean {
    return this.closed
  }

  /** The app is going away. */
  close(): void {
    this.closed = true
    this.link.close()
  }

  // ---------- one after the other ----------

  /** Carries out what came from outside, whatever it is. Always answers. `agreed`: only for start. It comes right before the render, and
   *  throws when what the person said yes to does not hold any more. `begins`: it is the turn of this command. It throws when nobody wants it
   *  any more. */
  run(given: unknown, agreed?: () => void, begins?: () => void): Promise<Answer<unknown>> {
    const asked = readCommand(given)
    if (!asked.ok) return Promise.resolve(asked)
    const { cmd, args, only = {} } = asked.value
    // Counted from now: what waits behind another command can be stopped too.
    const stops = only.stops ?? this.stops
    const coming = { start: cmd === 'start' }
    if (coming.start || only.stops !== undefined) this.coming.add(coming)
    const work = (): Promise<Answer<unknown>> =>
      answer(async () => {
        if (this.closed) throw new UserError(CLOSING)
        if (!AT_ONCE.includes(cmd)) await this.d.begun()
        this.mustHold(only)
        begins?.()
        try {
          const value = await this.carryOut(cmd, args, only, stops, agreed)
          // It took its time, and somebody may have said stop meanwhile.
          if (cmd === 'open') this.mustHold(only)
          return value
        } catch (e) {
          // `start` looks at it itself: once the render has begun, its own end is what counts.
          if (cmd !== 'start') this.mustHold(only)
          throw e
        }
      }).finally(() => this.coming.delete(coming))
    if (AT_ONCE.includes(cmd)) return work()
    const mine = this.last.then(work)
    this.last = mine
    return mine
  }

  private mustHold({ open, stops }: Only): void {
    if (stops !== undefined && stops !== this.stops) throw stopped()
    if (open !== undefined && open !== this.d.store.get().source?.turn) throw otherFile()
  }

  private carryOut(cmd: CommandName, args: CommandArgs, only: Only, stops: number, agreed?: () => void): Promise<unknown> | unknown {
    if (COMMANDS[cmd].side === 'window') return this.inWindow(cmd, args, only.open)
    switch (cmd) {
      case 'open':
        return this.open(args.path as string, args.replace === true)
      case 'close':
        return this.closeFile()
      case 'faces':
        return this.faces(args)
      case 'box-photo':
        return this.boxPhoto(args)
      case 'start':
        return this.start(args, stops, agreed)
      case 'stop':
        return this.stop()
      case 'results':
        return this.results((args.most as number | undefined) ?? 10)
      case 'save-project':
        return this.saveProject(args.path as string, args.replace === true)
      case 'release':
        return this.release()
      case 'quit':
        return this.quit()
      default:
        return this.status()
    }
  }

  /** `turn`: only for this opening. The window looks at it once more, because the person can open another file while this is on its way. */
  private inWindow(cmd: CommandName, args: CommandArgs, turn?: number): Promise<unknown> {
    // The window has to know what the last command changed here.
    this.d.store.flush()
    return this.link.ask({ cmd, args, ...(turn !== undefined && { only: { open: turn } }) }, !(cmd === 'follow' || (cmd === 'add-box' && args.follow === true)))
  }

  private show(): Promise<ProjectView> {
    return this.inWindow('show', {}) as Promise<ProjectView>
  }

  /** Has the window hand over what it did not save yet. null: no file is open. */
  private async handedOver(): Promise<ProjectView | null> {
    return this.d.store.get().source ? this.show() : null
  }

  // ---------- each ----------

  private status(said?: string): StatusView {
    const now = this.d.store.get()
    const { engine: e, source } = now
    return {
      ...(said ? { said } : {}),
      stops: this.stops,
      starting: !this.d.jobs.running && [...this.coming].some((c) => c.start),
      version: now.version,
      file: source && { name: source.info.name, path: source.info.path, kind: source.info.kind, looking: source.looking },
      engine: { status: e.status, problem: e.problem, models: e.models, busy: e.install?.text ?? e.busy ?? (this.d.begun() ? 'Looking at the PC and the engine' : null) },
      job: jobView(now)
    }
  }

  private async open(path: string, replace: boolean): Promise<ProjectView> {
    await this.handedOver()
    if (!(await this.d.open(path, replace))) throw otherFile()
    const { turn } = this.d.sources.mustBeOpen()
    await this.d.sources.whenLooked()
    const view = await this.show()
    this.mustHold({ open: turn })
    return { ...view, said: `${this.d.sources.mustBeOpen().info.name} is open.`, turn }
  }

  private async closeFile(): Promise<StatusView> {
    const { name } = this.d.sources.mustBeOpen().info
    await this.handedOver()
    this.d.sources.close()
    return this.status(`${name} was closed. Its setup is kept.`)
  }

  private async faces(args: CommandArgs): Promise<FacesView> {
    const { info, looking } = this.d.sources.mustBeOpen()
    // Until then the frames can still get other numbers.
    if (looking && info.kind === 'video') throw new UserError('Wait until the cuts are found.')
    const asked = askedFrame(args, info)
    if (!asked.ok) throw new UserError(asked.message)
    const frame = asked.frame ?? (await this.show()).frame - 1
    const faces = await this.d.sources.faces(frame)
    return {
      frame: frame + 1,
      faces: faces.map((f, i) => ({ number: i + 1, x: percent(f.x, 2), y: percent(f.y, 2), width: Math.min(Math.max(percent(f.width * AROUND_FACE), 5), 100) }))
    }
  }

  /** The window gets the kept photo and never the path. */
  private async boxPhoto({ box, path }: CommandArgs): Promise<unknown> {
    const { turn } = this.d.sources.mustBeOpen()
    const { id, name, url } = await this.d.photos.add(path as string)
    // Another file can be open by now, and its first box has the same id.
    this.mustHold({ open: turn })
    return this.inWindow('box-photo', { box, id, name, url }, turn)
  }

  /** `stops`: how often stop had come when this was asked for. */
  private async start(args: CommandArgs, stops: number, agreed?: () => void): Promise<StatusView> {
    const { turn } = this.d.sources.mustBeOpen()
    /** What was checked can be another file, mode or setup after every wait. */
    const still = (): Mode => {
      this.mustHold({ open: turn, stops })
      agreed?.()
      return this.d.jobs.check().project.mode
    }
    /** Whatever broke first: that somebody said stop or opened another file is the reason that counts. */
    const wait = <T>(work: Promise<T>): Promise<T> =>
      work.catch((e: unknown) => {
        this.mustHold({ open: turn, stops })
        throw e
      })
    let wanted: Mode | null = null
    for (let looked = false; ; looked = true) {
      const { problem } = await wait(this.show())
      const mode = still()
      wanted ??= mode
      if (mode !== wanted) throw new UserError(`The mode was changed to ${mode} meanwhile, so nothing was started. Look at the setup with show, then start again.`)
      if (problem) throw new UserError(problem)
      if (args.download === true || this.isHere(mode, looked)) break
      // After a start of the app nobody knows it. WanGP has to be loaded for the answer, which the render does as well.
      await wait(this.d.engine.checkModels())
    }
    await this.d.start(args.out as string | undefined, () => {
      const mode = still()
      if (args.download !== true) this.isHere(mode, true)
    })
    // The engine took it, or it ended before that.
    const { job } = this.d.store.get()
    if (job?.state === 'stopped' || job?.state === 'stopping') throw stopped()
    if (job?.state === 'error') throw new UserError(job.error ?? 'The render failed. Look at the log on the Engine page.')
    return this.status(this.d.jobs.running ? 'The render has started.' : 'The render is finished.')
  }

  /** Refuses when a render would download something first. False: nobody knows yet, and somebody has to look. */
  private isHere(mode: Mode, looked: boolean): boolean {
    const { engine } = this.d.store.get()
    if (mode === 'taomate' && engine.taomateFits === false) throw new UserError(NO_TAOMATE_HERE, 'mode')
    const need = toDownload(engine, mode) ?? (looked ? { models: [], all: true } : null)
    if (!need) return false
    if (need.models.length === 0 && !need.all) return true
    throw new UserError(`Nothing was started: models have to be downloaded first, ${sizeOf(need.models, mode, need.all)}. Start once more with download (--download on the command line) to allow that.`, 'mode')
  }

  private async stop(): Promise<StatusView> {
    this.stops++
    if (!this.d.jobs.running && this.coming.size === 0) throw new UserError('No render is running.')
    await this.d.jobs.stop(false)
    return this.status('The render is being stopped. Finished parts are kept.')
  }

  private async results(most: number): Promise<ResultsView> {
    await this.d.lookAtResults()
    return {
      results: this.d.store.get().results.slice(0, most).map((r) => ({
        name: r.name,
        created: new Date(r.created).toISOString(),
        mode: r.mode,
        width: r.width,
        height: r.height,
        seconds: r.seconds,
        files: r.files.map((f) => f.path),
        exists: r.files.every((f) => f.exists),
        gone: r.files.filter((f) => !f.exists).map((f) => f.path)
      }))
    }
  }

  private async saveProject(path: string, replace: boolean): Promise<SavedView> {
    await this.handedOver()
    const saved = await this.d.sources.saveFileAs(path, replace)
    const { photos, noted, missing } = saved
    const said = [
      `Saved as ${saved.path}. It holds the setup with all names, words and photos, and the name and date of the video, not the video itself.`,
      photos > 0 && 'Share it only with people who may see the photos.',
      noted.length > 0 && `The notes in ${noted.join(', ')} could not be taken out. They can say where the photo was taken.`,
      missing.length > 0 && `It was saved without ${missing.join(', ')}, because the app does not have ${missing.length === 1 ? 'this photo' : 'these photos'} any more.`
    ]
    return { said: said.filter(Boolean).join(' '), ...saved }
  }

  private async release(): Promise<StatusView> {
    const busy = this.d.busy()
    if (busy) throw new UserError(busy === 'render' ? 'A render is running. Stop it first, or wait until it is finished.' : 'The engine is being installed.')
    await this.d.engine.release()
    return this.status('The models are out of the memory.')
  }

  private async quit(): Promise<StatusView> {
    const mayNot = (): void => {
      const busy = this.d.busy()
      if (busy) throw new UserError(busy === 'render' ? 'A render is running. Stop it first, or wait until it is finished.' : 'The engine is being installed. Close the app when that is done.')
    }
    mayNot()
    // A window that does not answer any more is a reason to close the app, and one that crashed has nothing to hand over.
    if (this.link.listens) await this.handedOver().catch(() => undefined)
    mayNot()
    const last = this.status(CLOSING)
    // From now on nothing begins any more, neither from here nor by a click: it would be ended without a question.
    this.closed = true
    setTimeout(() => this.d.quit(), QUIT_MS)
    return last
  }
}

function readCommand(given: unknown): Answer<Command> {
  if (!isRecord(given) || typeof given.cmd !== 'string') return { ok: false, message: 'This is not a command.' }
  const { cmd } = given
  if (!isCommand(cmd)) return { ok: false, message: `There is no command "${cmd.slice(0, 40)}".` }
  const checked = checkArgs(cmd, given.args ?? {})
  if (!checked.ok) return checked
  const spec: CommandSpec = COMMANDS[cmd]
  // Only the command line knows the folder it was called in.
  const short = Object.entries(checked.args).find(([name, value]) => spec.args[name].type === 'path' && !isFullPath(value))
  if (short) return { ok: false, message: `"${short[0]}" of ${cmd} has to be a full path.` }
  const only = readOnly(given.only)
  if (!only) return { ok: false, message: '"only" of a command holds whole numbers.' }
  return { ok: true, value: { cmd, args: checked.args, only } }
}

function readOnly(given: unknown): Only | null {
  if (given === undefined) return {}
  if (!isRecord(given) || ![given.open, given.stops].every((v) => v === undefined || Number.isSafeInteger(v))) return null
  return { open: given.open as number | undefined, stops: given.stops as number | undefined }
}
