// Upscales finished clips with RulZ Video Upscaler, one after the other. src/shared/clipUpscale.ts says how it goes.
// While a clip is worked on, the scheduler sends nothing to the servers of this PC (holdLocal): both need the whole card.
import { randomUUID } from 'node:crypto'
import { existsSync } from 'node:fs'
import { isAbsolute, normalize } from 'node:path'
import { ALREADY_UPSCALED, CLIP_UPSCALE_MAX, IDLE_BEFORE_MS, type ClipUpscale, type ClipUpscaleApi, type ClipUpscaleSettings } from '@shared/clipUpscale'
import type { ClipUpscaleHow, LibraryItem } from '@shared/types'
import { isVideoFile, isVideoTask } from '@shared/video'
import { WORKFLOW_RECIPE_ID } from '@shared/workflows'
import type { Library, Scheduler } from '../contracts'
import { Aborted, abortableSleep, Lost, NotRunning, Refused, Unreachable, type RenderView, type StatusView, type UpscalerClient } from './client'
import type { Upscaler, UpscalerLookup } from './find'
import { createUpscaleStore, ENDED_MAX, isEnded, type StoredUpscale } from './store'

const LOOK_MS = 1000
const BUSY_LOOK_MS = 5000
/** How often the app is asked what it does while it opens a clip or begins a render. */
const WATCH_MS = 3000
/** How long a cancelled render gets to end, and the app to close. */
const STOP_MS = 60_000
const QUIT_MS = 10_000
/** How long the app may leave a running render without an answer before it counts as gone. */
const SILENT_MS = 5 * 60_000
const PROGRESS_MS = 500
const TITLE_MAX = 80

export const HOLD_REASON = 'RulZ Video Upscaler is upscaling a clip on this PC'
export const WAITS_IDLE = 'Waits until ComfyUI on this PC has nothing to do'
export const WAITS_OTHER = 'Waits because RulZ Video Upscaler is busy with another render'
export const STOPPED = 'The render was stopped in RulZ Video Upscaler. What it finished is kept, so a second try goes on from there.'
export const CLOSED = 'RulZ Video Upscaler was closed before the clip was finished. What it finished is kept, so a second try goes on from there.'
export const NEEDS_SETUP = 'RulZ Video Upscaler is not ready yet: a license or models are missing. Open it and start one upscale there. It asks for the license and downloads the models. Then try again here.'
export const OTHER_FILE = 'Somebody opened or closed a file in RulZ Video Upscaler, so this clip was not finished. Try again when it is free.'
export const CLIP_GONE = 'The clip is not in the library any more.'
export const TOO_MANY = `At most ${CLIP_UPSCALE_MAX} clips can wait to be upscaled.`
const NO_ANSWER = 'Waits for an answer from RulZ Video Upscaler'
const LOST_SIGHT = 'RulZ Video Upscaler works on something else by now, so the end of this render was not seen. Look at its results.'

export interface ClipUpscaleDeps {
  appDataDir: string
  find: () => UpscalerLookup
  connect: (upscaler: Upscaler) => UpscalerClient
  scheduler: Pick<Scheduler, 'holdLocal' | 'releaseLocal' | 'localIdleFor' | 'localWaiting' | 'freeLocal' | 'refresh'>
  library: Pick<Library, 'get' | 'hasItem' | 'filePath' | 'addUpscaled'>
  recipeTask: (recipeId: string) => string | undefined
  settings: { clipUpscale(): ClipUpscaleSettings; setClipUpscale(s: ClipUpscaleSettings): ClipUpscaleSettings }
  /** The full list after a change, newest first. */
  onList: (list: ClipUpscale[]) => void
  /** A new clip is in the library. */
  onAdded: (items: LibraryItem[]) => void
  now?: () => number
  /** Waits; throws Aborted when the signal comes first. */
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>
}

export interface ClipUpscaleService extends ClipUpscaleApi {
  /** Call it before the scheduler starts: a render that went on in the upscaler then keeps the cards of this PC. */
  start(): void
  /** RulZ Render closes. The upscaler goes on, and the next start looks for its render. */
  stop(): Promise<void>
  /** New pictures and clips in the library: adds the clips when that is switched on. Never throws. */
  libraryAdded(items: LibraryItem[]): void
}

/** Ends this clip with a plain sentence. `all`: every other one would fail the same way. */
class Fail extends Error {
  constructor(
    message: string,
    readonly all = false
  ) {
    super(message)
  }
}

interface Run {
  entry: StoredUpscale
  abort: AbortController
  /** The connection of `start` outlives a cancel: its answer says whether a render began after all. */
  leave: AbortController
  cancelled: boolean
  /** The result is being copied: too late to cancel. */
  filing: boolean
  client?: UpscalerClient
  path: string
  /** How far it is in the upscaler: what has to be stopped there depends on it. */
  phase: 'none' | 'start' | 'render'
  turn?: number
  /** The running app it was opened in (StatusView.app). */
  app?: string
  /** `start` has been answered, or nobody waits for its answer. */
  startOver: boolean
  /** The render that was there before ours. */
  before?: string
  renderId?: string
}

const isOver = (job: RenderView): boolean => job.state === 'done' || job.state === 'stopped' || job.state === 'error'
const isActive = (job: RenderView | null): job is RenderView => job !== null && !isOver(job)
const isBusy = (s: StatusView): boolean => s.starting || isActive(s.job)
/** It runs, but did not answer this time: it may still be at work. */
const isSilent = (e: unknown): boolean => e instanceof Unreachable && !(e instanceof Lost || e instanceof NotRunning)
const messageOf = (e: unknown): string => (e instanceof Error ? e.message : String(e))

function samePath(a: string | null, b: string): boolean {
  if (a === null) return false
  const plain = (p: string): string => (process.platform === 'win32' ? normalize(p).toLowerCase() : normalize(p))
  return plain(a) === plain(b)
}

/** What an entry keeps to find its render again. */
const TRACE = ['begun', 'renderId', 'before', 'turn', 'app', 'ownApp'] as const

function forget(u: StoredUpscale): void {
  for (const key of TRACE) delete u[key]
}

/** What the app says when its file is not ours any more. */
const isOtherFile = (message: string): boolean => /another (one|file) was opened|file was closed/i.test(message)

/** Some sentences of the upscaler are for its command line, or name a button that is only there. */
const forPeople = (message: string): string => (/--[a-z]|start once more with|licen[sc]e/i.test(message) ? NEEDS_SETUP : `RulZ Video Upscaler says: ${message}`)

function titleOf(item: LibraryItem): string {
  const line = (item.sentPrompt || String(item.settings.values.prompt ?? '')).replace(/\s+/g, ' ').trim()
  return line.length > TITLE_MAX ? `${line.slice(0, TITLE_MAX - 3).trimEnd()}...` : line
}

export function createClipUpscaleService(d: ClipUpscaleDeps): ClipUpscaleService {
  const now = d.now ?? Date.now
  const sleep = d.sleep ?? abortableSleep
  const store = createUpscaleStore(d.appDataDir)
  /** Oldest first. */
  let entries = store.load()
  let started = false
  let stopping = false
  let working: Promise<void> | undefined
  let run: Run | undefined
  let holding = false
  /** When the servers of this PC were last asked to unload their models, under this hold. */
  let freedAt: number | undefined
  /** The running app that was started from here (StatusView.app), as long as nobody else uses it: it is closed again. */
  let ourApp: string | undefined
  /** It was started from here and has not answered yet. */
  let launching = false
  /** The upscaler worked for us and may still have its models in the memory. */
  let loaded = false
  /** The clips it was told to open. */
  let opened: string[] = []
  let toldAt = -Infinity

  // ------------------------------------------------------------------ the list

  const list = (): ClipUpscale[] => entries
      .map((u) => {
        const shown = structuredClone(u)
        forget(shown)
        return shown
      })
      .reverse()

  function tell(): void {
    toldAt = now()
    try {
      d.onList(list())
    } catch {
      // the page may be closing
    }
  }

  function changed(): void {
    let over = entries.filter(isEnded).length - ENDED_MAX
    if (over > 0) entries = entries.filter((u) => !isEnded(u) || over-- <= 0)
    store.save(entries)
    tell()
  }

  /** What it does and how far it is: told at most twice a second and not saved. */
  function say(r: Run, doing: string, progress?: number, left?: number): void {
    const u = r.entry
    if (r.cancelled || (u.doing === doing && u.progress === progress && u.left === left)) return
    const news = u.doing !== doing && progress === undefined
    Object.assign(u, { doing, progress, left })
    if (progress === undefined) delete u.progress
    if (left === undefined) delete u.left
    if (news || now() - toldAt >= PROGRESS_MS) tell()
  }

  function end(u: StoredUpscale, state: 'done' | 'failed' | 'cancelled', more: { error?: string; resultId?: string } = {}): void {
    for (const key of ['doing', 'progress', 'left', 'error'] as const) delete u[key]
    forget(u)
    Object.assign(u, { state, finishedAt: now(), ...more })
  }

  const waiting = (): StoredUpscale[] => entries.filter((u) => u.state === 'waiting')
  const isOpen = (itemId: string): boolean => entries.some((u) => u.itemId === itemId && !isEnded(u))
  /** One that was begun before a restart comes first: its render may still be going on. */
  const next = (): StoredUpscale | undefined => waiting().find((u) => u.begun) ?? waiting()[0]

  /** Waiting clips that were moved to the Recycle Bin meanwhile. */
  function dropGone(): void {
    const gone = waiting().filter((u) => !d.library.hasItem(u.itemId))
    for (const u of gone) end(u, 'failed', { error: CLIP_GONE })
    if (gone.length > 0) changed()
  }

  // ------------------------------------------------------------------ this PC's cards

  function hold(): void {
    if (holding) return
    holding = true
    d.scheduler.holdLocal(HOLD_REASON)
  }

  function release(): void {
    // at quit the upscaler may go on, so the queue must not get the cards for its last moment
    if (!holding || stopping) return
    holding = false
    freedAt = undefined
    d.scheduler.releaseLocal()
  }

  /** Waits until no server of this PC has anything to do, then keeps them so and has them unload their models. Each clip
   *  asks again: the hold stops only the jobs of RulZ Render. */
  async function quiet(r: Run, client: UpscalerClient): Promise<void> {
    for (;;) {
      say(r, WAITS_IDLE)
      if (d.scheduler.localIdleFor() < IDLE_BEFORE_MS) {
        await letGo(client)
        while (d.scheduler.localIdleFor() < IDLE_BEFORE_MS) await pause(r, LOOK_MS)
      }
      hold()
      // something may have begun since the last look
      await d.scheduler.refresh().catch(() => undefined)
      if (d.scheduler.localIdleFor() >= IDLE_BEFORE_MS) break
      await letGo(client)
      await pause(r, LOOK_MS)
    }
    // another program may have had models loaded since the last clip
    if (freedAt === undefined || d.scheduler.localIdleFor() + LOOK_MS < now() - freedAt) {
      await d.scheduler.freeLocal()
      freedAt = now()
    }
    r.abort.signal.throwIfAborted()
  }

  // ------------------------------------------------------------------ one clip

  async function pause(r: Run, ms: number): Promise<void> {
    await sleep(ms, r.abort.signal)
    dropGone()
    if (!d.library.hasItem(r.entry.itemId)) throw new Fail(CLIP_GONE)
  }

  /** What the app does. A render goes on while the app is too busy to answer, so that is waited for. */
  async function patientStatus(r: Run, client: UpscalerClient): Promise<StatusView> {
    const since = now()
    for (;;) {
      try {
        const s = await client.status(r.abort.signal)
        notice(s)
        return s
      } catch (e) {
        if (!isSilent(e) || now() - since >= SILENT_MS) throw e
      }
      say(r, NO_ANSWER)
      await pause(r, LOOK_MS)
    }
  }

  /** Waits for something that may take minutes. Asks the app meanwhile, so that one that hangs or was closed is noticed. */
  async function watched<T>(r: Run, client: UpscalerClient, work: Promise<T>): Promise<T> {
    let over = false
    const look = async (): Promise<never> => {
      for (;;) {
        await pause(r, WATCH_MS)
        if (over) throw new Aborted()
        const { busy } = r.phase === 'start' ? await patientStatus(r, client) : await client.status(r.abort.signal)
        if (!over && busy) say(r, busy)
      }
    }
    const looking = look()
    looking.catch(() => undefined)
    work.catch(() => undefined)
    try {
      return await Promise.race([work, looking])
    } finally {
      over = true
    }
  }

  /** The render of this clip that began before a restart, if it is there. */
  async function goesOn(r: Run, client: UpscalerClient): Promise<RenderView | null> {
    const u = r.entry
    // from here on a cancel has to stop it
    Object.assign(r, { phase: u.renderId ? 'render' : 'start', renderId: u.renderId, before: u.before, turn: u.turn, app: u.app, startOver: true })
    opened.push(r.path)
    hold()
    const find = async (): Promise<RenderView | null> => {
      for (;;) {
        const s = await patientStatus(r, client).catch((e: unknown) => {
          if (e instanceof NotRunning || e instanceof Lost || e instanceof Refused) return null
          throw e
        })
        // another run of the app has nothing of ours
        if (!s || !isSameApp(r, s)) return null
        if (u.ownApp && isOurFile(s.path)) ourApp = s.app
        const { job } = s
        // with a known id every other render is somebody else's, also one of the same file
        if (u.renderId) return job?.id === u.renderId && job.state !== 'error' ? job : null
        if (!samePath(s.path, r.path)) return null
        if (isActive(job) && job.id !== r.before) return job
        if (!s.starting) return null
        await pause(r, LOOK_MS)
      }
    }
    const job = await find()
    if (!job) r.phase = 'none'
    return job
  }

  /** Gets the clip's render going. */
  async function begin(r: Run, client: UpscalerClient): Promise<RenderView> {
    for (;;) {
      await quiet(r, client)
      let s: StatusView | null
      try {
        s = await client.ensure(r.abort.signal, () => {
          launching = true
          say(r, 'Starting RulZ Video Upscaler')
        })
      } catch (e) {
        throw e instanceof Unreachable ? new Fail(e.message, true) : e
      }
      notice(s)
      if (!isBusy(s)) {
        const job = await openAndStart(r, client, s)
        if (job) return job
      }
      // somebody else renders there: this PC goes on with its own work until that is done
      release()
      say(r, WAITS_OTHER)
      do {
        await pause(r, BUSY_LOOK_MS)
        s = await patientStatus(r, client).catch((e: unknown) => {
          if (e instanceof NotRunning || e instanceof Lost || e instanceof Refused) return null
          throw e
        })
      } while (s && isBusy(s))
    }
  }

  /** null: somebody else's render began first. */
  async function openAndStart(r: Run, client: UpscalerClient, s: StatusView): Promise<RenderView | null> {
    const u = r.entry
    const { signal } = r.abort
    const { stops } = s
    r.before = s.job?.id
    r.app = s.app
    opened.push(r.path)
    forget(u)
    Object.assign(u, { state: 'running', startedAt: now(), doing: 'Opening the clip', begun: true, app: s.app })
    if (r.before) u.before = r.before
    if (ourApp === s.app) u.ownApp = true
    changed()
    let isOpened = false
    try {
      r.turn = u.turn = await watched(r, client, client.open(r.path, { stops }, signal))
      isOpened = true
      changed()
      const only = { open: r.turn, stops }
      await watched(r, client, client.setup(u.how, only, signal))
      signal.throwIfAborted()
      say(r, 'Starting the render')
      r.phase = 'start'
      loaded = true // it may load its models before it answers
      r.startOver = false
      const answer = client.start(only, r.leave.signal).finally(() => (r.startOver = true))
      const { job } = await watched(r, client, answer)
      if (!job) throw new Fail('The render did not start in RulZ Video Upscaler.')
      return job
    } catch (e) {
      if (!(e instanceof Refused)) throw e
      r.phase = 'none'
      if (e.why !== 'app') throw e
      const at = await client.status(signal).catch((x: unknown) => {
        if (x instanceof Aborted) throw x
        return null
      })
      if (at) notice(at)
      // one that refused to open the clip never had it, and its own sentence says why
      if (isOtherFile(e.message) || (isOpened && !samePath(at?.path ?? null, r.path))) throw new Fail(OTHER_FILE)
      if (!at || !isBusy(at)) throw new Fail(forPeople(e.message), true)
      for (const key of ['startedAt', 'doing'] as const) delete u[key]
      forget(u)
      u.state = 'waiting'
      changed()
      return null
    }
  }

  /** Waits for the end of the render. Returns its file. */
  async function follow(r: Run, client: UpscalerClient, first: RenderView): Promise<string> {
    const u = r.entry
    let job = first
    r.phase = 'render'
    loaded = true
    r.renderId = job.id
    if (u.state !== 'running' || u.renderId !== job.id) {
      Object.assign(u, { state: 'running', startedAt: u.startedAt ?? now(), begun: true, renderId: job.id })
      changed()
    }
    for (;;) {
      if (isOver(job)) break
      const doing = [job.stage, job.detail].filter(Boolean).join(': ').slice(0, 200) || 'Rendering'
      say(r, doing, Math.min(1, Math.max(0, job.percent / 100)), job.left === null ? undefined : Math.max(0, job.left))
      await pause(r, LOOK_MS)
      const s = await patientStatus(r, client)
      if (s.job?.id !== job.id) throw new Fail(LOST_SIGHT)
      job = s.job
    }
    r.phase = 'none'
    if (job.state === 'stopped') throw new Refused(STOPPED, 'stopped')
    if (job.state === 'error') throw new Fail(job.error ? forPeople(job.error) : 'The render failed in RulZ Video Upscaler. Look at its window.')
    const file = job.files.find((f) => isAbsolute(f) && /\.mp4$/i.test(f))
    if (!file || !existsSync(file)) throw new Fail('RulZ Video Upscaler finished, but its file is not there any more.')
    return file
  }

  async function upscale(r: Run): Promise<void> {
    const u = r.entry
    const found = d.find()
    if (!found.ok) throw new Fail(found.reason, true)
    const path = d.library.filePath(u.itemId)
    if (!path) throw new Fail(CLIP_GONE)
    if (!existsSync(path)) throw new Fail('The file of this clip is not there any more.')
    r.path = path
    const client = (r.client = d.connect(found.upscaler))
    let job = u.begun ? await goesOn(r, client) : null
    if (!job) {
      if (u.begun) await letGo(client)
      forget(u)
      job = await begin(r, client)
    }
    const file = await follow(r, client, job)
    r.abort.signal.throwIfAborted()
    r.filing = true
    say(r, 'Copying the clip to the library')
    const source = d.library.get(u.itemId)
    if (!source) throw new Fail(CLIP_GONE)
    let item: LibraryItem
    try {
      item = await d.library.addUpscaled({ source, file, how: u.how, now: now() })
    } catch (e) {
      throw new Fail(`The upscaled clip could not be copied to the library: ${messageOf(e)} It is still in the results of RulZ Video Upscaler.`)
    }
    end(u, 'done', { resultId: item.id })
    changed()
    try {
      d.onAdded([item])
    } catch (e) {
      console.error('RulZ Render: a new clip could not be announced:', messageOf(e))
    }
  }

  /** Ends our render, or the start of it, and waits until it is over. Never anybody else's. */
  async function stopOurs(r: Run): Promise<void> {
    const { client, phase } = r
    if (!client || phase === 'none') return
    const until = now() + STOP_MS
    let asked = false
    try {
      while (!stopping && now() < until) {
        // read before the look: a render that began is then surely seen by it
        const over = phase === 'render' || r.startOver
        const s = await client.status().catch((e: unknown) => {
          if (!isSilent(e)) throw e
          return null
        })
        if (!s) {
          await sleep(LOOK_MS / 2)
          continue
        }
        const ours =
          isSameApp(r, s) &&
          (phase === 'render' ? isActive(s.job) && s.job.id === r.renderId : samePath(s.path, r.path) && (s.starting || (isActive(s.job) && s.job.id !== r.before)))
        if (ours && !asked && s.job?.state !== 'stopping') {
          asked = true
          await client.stop(phase === 'start' && r.turn !== undefined ? { open: r.turn } : undefined).catch((e: unknown) => {
            if (!(e instanceof Refused || isSilent(e))) throw e
            asked = false // it ended, or was not there yet: the next look tells
          })
        }
        if (!ours && over) return
        await sleep(LOOK_MS / 2)
      }
    } catch {
      // the app is gone or does not answer: nothing more can be done
    } finally {
      r.leave.abort()
    }
  }

  async function failed(r: Run, e: unknown): Promise<void> {
    if (stopping) return
    // a clip that was moved to the Recycle Bin needs no render any more
    if (r.cancelled || (e instanceof Fail && e.message === CLIP_GONE)) await stopOurs(r)
    if (r.cancelled || stopping) return
    const u = r.entry
    let error: string
    let all = false
    if (e instanceof Fail) ({ message: error, all } = e)
    else if (e instanceof Refused) {
      error = e.why === 'stopped' ? STOPPED : e.why === 'mode' ? NEEDS_SETUP : forPeople(e.message)
      all = e.why === 'mode'
    } else if (e instanceof Lost || e instanceof NotRunning) error = CLOSED
    else if (e instanceof Unreachable) error = e.message
    else {
      console.error('RulZ Render: upscaling a clip failed unexpectedly:', messageOf(e))
      error = 'The clip could not be upscaled: something unexpected went wrong.'
    }
    // an app that only did not answer may still be at work on it, and a second try then finds its render
    const trace = Object.fromEntries(TRACE.filter((key) => u[key] !== undefined).map((key) => [key, u[key]]))
    end(u, 'failed', { error })
    if (isSilent(e)) Object.assign(u, trace)
    if (all) for (const other of waiting()) end(other, 'failed', { error })
    changed()
  }

  const isSameApp = (r: Run, s: StatusView): boolean => r.app === undefined || s.app === r.app
  const isOurFile = (path: string | null): boolean => path === null || opened.some((p) => samePath(path, p))

  /** Notes which app runs, and whether somebody else uses the one that was started from here. */
  function notice(s: StatusView): void {
    if (launching) {
      launching = false
      ourApp = s.app
      opened = opened.slice(-1)
    }
    if (ourApp !== undefined && (s.app !== ourApp || !isOurFile(s.path))) ourApp = undefined
  }

  /** Empties the cards, because the app keeps its models in the memory for a while. It is closed when it was started from here
   *  and nobody else uses it; one that the person uses only lets go of its models. `keep` is asked right before. */
  async function emptyCards(client: UpscalerClient | undefined, keep: () => boolean = () => false): Promise<void> {
    if (!client || stopping) return
    try {
      const s = await client.status()
      notice(s)
      if (isBusy(s) || keep()) return
      if (ourApp === undefined) {
        if (loaded) await client.release()
        loaded = false
        return
      }
      await client.quit()
      ourApp = undefined
      loaded = false
      for (const until = now() + QUIT_MS; now() < until && !stopping; await sleep(LOOK_MS / 2)) await client.status().catch((e: unknown) => {
        if (!(e instanceof Refused)) throw e
      })
    } catch {
      // closed by now, or it does not want to: it lets go of its models by itself later
    } finally {
      launching = false
    }
  }

  /** Gives the cards back, empty. */
  async function letGo(client: UpscalerClient | undefined): Promise<void> {
    if (!holding) return
    await emptyCards(client)
    release()
  }

  // ------------------------------------------------------------------ one after the other

  async function work(): Promise<void> {
    try {
      for (;;) {
        dropGone()
        const entry = next()
        if (!entry || stopping) return
        const r: Run = (run = { entry, abort: new AbortController(), leave: new AbortController(), cancelled: false, filing: false, path: '', phase: 'none', startOver: false })
        try {
          await upscale(r)
        } catch (e) {
          await failed(r, e)
        } finally {
          r.abort.abort(new Aborted())
          r.leave.abort()
          run = undefined
        }
        if (stopping) return
        // jobs of the queue that wait have their turn before the next clip
        const goOn = (): boolean => next() !== undefined && !d.scheduler.localWaiting()
        if (!goOn()) {
          await emptyCards(r.client, goOn)
          release()
        }
      }
    } finally {
      run = undefined
      release()
    }
  }

  function pump(): void {
    if (!started || stopping || working || !next()) return
    working = work()
      .then(() => true)
      .catch((e: unknown) => {
        console.error('RulZ Render: upscaling clips ended unexpectedly:', messageOf(e))
        return false // the next click tries again
      })
      .then((fine) => {
        working = undefined
        if (fine) pump()
      })
  }

  function put(items: LibraryItem[], how: ClipUpscaleHow, auto: boolean): number {
    const fresh = items.filter((item, i) => !isOpen(item.id) && items.findIndex((x) => x.id === item.id) === i)
    let room = CLIP_UPSCALE_MAX - entries.filter((u) => !isEnded(u)).length
    if (fresh.length > room && !auto) throw new Error(TOO_MANY)
    for (const item of fresh) {
      const u: StoredUpscale = { id: randomUUID(), itemId: item.id, title: titleOf(item), how: { size: how.size, speed: how.speed }, state: 'waiting', auto, addedAt: now() }
      // nobody is there to read a refusal: the clip stands in the list as failed and can be tried again
      if (room-- <= 0) end(u, 'failed', { error: `${TOO_MANY} Try this one again when some are finished.` })
      entries.push(u)
    }
    if (fresh.length > 0) changed()
    pump()
    return fresh.length
  }

  const need = (id: string): StoredUpscale => {
    const u = entries.find((x) => x.id === id)
    if (!u) throw new Error('This clip is not in the list any more.')
    return u
  }

  return {
    async state() {
      const found = d.find()
      return found.ok ? { ok: true } : found
    },
    list: async () => list(),
    async add(itemIds, how) {
      const found = d.find()
      if (!found.ok) throw new Error(found.reason)
      const items = itemIds.map((itemId) => {
        const item = d.library.get(itemId)
        if (!item) throw new Error(CLIP_GONE)
        if (item.kind !== 'video' || !isVideoFile(item.file)) throw new Error('Only clips can be upscaled here.')
        if (item.upscaled) throw new Error(ALREADY_UPSCALED)
        return item
      })
      return { added: put(items, how, false) }
    },
    async cancel(id) {
      const u = need(id)
      if (isEnded(u) || (run?.entry === u && run.filing)) return
      end(u, 'cancelled')
      changed()
      if (run?.entry === u) {
        run.cancelled = true
        run.abort.abort(new Aborted())
      }
    },
    async retry(id) {
      const u = need(id)
      if (u.state !== 'failed' && u.state !== 'cancelled') throw new Error('Only a clip that failed or was cancelled can be tried again.')
      if (isOpen(u.itemId)) throw new Error('This clip is waiting to be upscaled already.')
      if (!d.library.hasItem(u.itemId)) throw new Error(CLIP_GONE)
      if (entries.filter((x) => !isEnded(x)).length >= CLIP_UPSCALE_MAX) throw new Error(TOO_MANY)
      for (const key of ['error', 'startedAt', 'finishedAt'] as const) delete u[key]
      u.state = 'waiting'
      changed()
      pump()
    },
    async clearFinished() {
      entries = entries.filter((u) => !isEnded(u))
      changed()
    },
    getSettings: async () => d.settings.clipUpscale(),
    setSettings: async (s) => d.settings.setClipUpscale(s),
    libraryAdded(items) {
      try {
        const { auto, size, speed } = d.settings.clipUpscale()
        if (!auto) return
        const clips = items.filter(
          (i) => i.kind === 'video' && !i.upscaled && !i.testId && i.settings.recipeId !== WORKFLOW_RECIPE_ID && isVideoTask(d.recipeTask(i.settings.recipeId))
        )
        if (clips.length > 0) put(clips, { size, speed }, true)
      } catch (e) {
        console.error('RulZ Render: a new clip could not be added to the clips to upscale:', messageOf(e))
      }
    },
    start() {
      started = true
      pump()
    },
    async stop() {
      stopping = true
      run?.abort.abort(new Aborted())
      run?.leave.abort()
      await working
    }
  }
}
