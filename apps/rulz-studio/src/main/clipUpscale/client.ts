// Talks to the running RulZ Video Upscaler over its named pipe, and starts the app when none runs. The lines are described
// in apps/rulz-video-upscaler/docs/commands.md. The name of the pipe and the key never stand in a message or in a log.
import { spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { connect } from 'node:net'
import { basename, dirname, join, resolve } from 'node:path'
import type { ClipUpscaleHow } from '@shared/types'
import type { Upscaler } from './find'

export const START_MS = 60_000
/** For everything that the app answers at once. */
export const ANSWER_MS = 30_000
const LOOK_MS = 250
const MAX_ANSWER = 1024 * 1024
const MAX_MESSAGE = 600

/** Why the app said no when it is not about this one clip (Why in its src/shared/commands.ts). */
export type Why = 'stopped' | 'app' | 'mode'

/** The app said no. The message is its own sentence. */
export class Refused extends Error {
  constructor(
    message: string,
    readonly why?: Why
  ) {
    super(message)
  }
}

/** The app cannot be used now: it does not start, does not answer, or answers something else. A plain sentence. */
export class Unreachable extends Error {}

/** No app runs. */
export class NotRunning extends Unreachable {
  constructor() {
    super('RulZ Video Upscaler is not running.')
  }
}

/** The app went away before it answered. */
export class Lost extends Unreachable {
  constructor() {
    super('RulZ Video Upscaler was closed before it answered.')
  }
}

/** Nobody waits for the answer any more. */
export class Aborted extends Error {
  constructor() {
    super('No longer wanted.')
  }
}

/** What has to hold for a command to be carried out. */
export interface Only {
  open?: number
  stops?: number
}

/** The render of the app, as far as it is used here. */
export interface RenderView {
  id: string
  state: string
  stage: string
  detail: string
  /** 0..100 */
  percent: number
  left: number | null
  error: string | null
  files: string[]
}

export interface StatusView {
  /** Which running app this is: every start of it has another one. */
  app: string
  stops: number
  /** A start is under way and its render has not begun yet. */
  starting: boolean
  /** The open file. */
  path: string | null
  /** What keeps the engine busy, in words. */
  busy: string | null
  job: RenderView | null
}

export interface UpscalerClient {
  /** Starts the app when it does not run. `onStart`: it did not. */
  ensure(signal: AbortSignal, onStart: () => void): Promise<StatusView>
  status(signal?: AbortSignal): Promise<StatusView>
  /** Answers with the number of this opening. No time limit: the app looks for the shots first. */
  open(path: string, only: Only, signal: AbortSignal): Promise<number>
  setup(how: ClipUpscaleHow, only: Only, signal: AbortSignal): Promise<void>
  /** Answers when the render has begun, which can take minutes: no time limit. It never allows a download. */
  start(only: Only, signal: AbortSignal): Promise<StatusView>
  stop(only?: Only): Promise<void>
  /** Takes its models out of the memory. Versions before 0.6.1 do not know it and refuse. */
  release(): Promise<void>
  quit(): Promise<void>
}

export interface ClientDeps {
  upscaler: Upscaler
  env: NodeJS.ProcessEnv
  platform?: NodeJS.Platform
  /** Starts the program on its own. Throws when it cannot. */
  launch?: (file: string, args: string[], env: NodeJS.ProcessEnv) => Promise<void>
  /** Waits; throws Aborted when the signal comes first. */
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>
  now?: () => number
  answerMs?: number
}

interface Door {
  pipe: string
  key: string
}

const isRecord = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)
const text = (v: unknown): string => (typeof v === 'string' ? v : '')
const textOrNull = (v: unknown): string | null => (typeof v === 'string' && v ? v : null)
const STRANGE = 'RulZ Video Upscaler answered something RulZ Render does not understand. Update both from the RulZ AI Tools Suite launcher.'

/** The environment for the app. ELECTRON_RUN_AS_NODE would make it a Node without a window, ELECTRON_RENDERER_URL would show
 *  the page of a RulZ Render in development. Windows does not care about the case of these names, a copied one does. */
export function appEnvironment(env: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const kept = Object.entries(env).filter(([name]) => !/^ELECTRON_(RUN_AS_NODE|NO_ATTACH_CONSOLE|RENDERER_URL)$/i.test(name))
  return { ...Object.fromEntries(kept), ELECTRON_NO_ATTACH_CONSOLE: '1' }
}

/** Starts the program on its own: it stays when RulZ Render is closed. */
function launchDetached(file: string, args: string[], env: NodeJS.ProcessEnv): Promise<void> {
  return new Promise((done, fail) => {
    const child = spawn(file, args, { cwd: dirname(file), env, detached: true, stdio: 'ignore' })
    child.once('error', fail)
    child.once('spawn', () => {
      child.unref()
      done()
    })
  })
}

export function abortableSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((done, fail) => {
    if (signal?.aborted) return fail(new Aborted())
    const stop = (): void => {
      clearTimeout(timer)
      fail(new Aborted())
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', stop)
      done()
    }, ms)
    signal?.addEventListener('abort', stop, { once: true })
  })
}

/** Only a pipe of the documented form is opened: the file could name anything. */
function isPipe(pipe: string, dataDir: string, platform: NodeJS.Platform): boolean {
  if (platform === 'win32') return /^\\\\\.\\pipe\\rulz-upscaler-[0-9a-f]{32}$/.test(pipe)
  return /^rulz-upscaler-[0-9a-f]{32}$/.test(basename(pipe)) && dirname(pipe) === resolve(dataDir)
}

function readStatus(v: unknown, app: string): StatusView {
  if (!isRecord(v) || !Number.isSafeInteger(v.stops)) throw new Unreachable(STRANGE)
  const job = isRecord(v.job) && typeof v.job.id === 'string' ? v.job : null
  const number = (x: unknown): number | null => (typeof x === 'number' && Number.isFinite(x) ? x : null)
  return {
    app,
    stops: v.stops as number,
    starting: v.starting === true,
    path: isRecord(v.file) ? textOrNull(v.file.path) : null,
    busy: isRecord(v.engine) ? textOrNull(v.engine.busy) : null,
    job: job && {
      id: job.id as string,
      state: text(job.state),
      stage: text(job.stage),
      detail: text(job.detail),
      percent: number(job.percent) ?? 0,
      left: number(job.left),
      error: textOrNull(job.error),
      files: Array.isArray(job.files) ? job.files.filter((f): f is string => typeof f === 'string') : []
    }
  }
}

export function createUpscalerClient(d: ClientDeps): UpscalerClient {
  const platform = d.platform ?? process.platform
  const sleep = d.sleep ?? abortableSleep
  const now = d.now ?? Date.now
  const launch = d.launch ?? launchDetached
  const answerMs = d.answerMs ?? ANSWER_MS
  const { file, args: programArgs, dataDir } = d.upscaler

  /** null: no app runs, or it is just writing the file. */
  async function findDoor(): Promise<Door | null> {
    let read: unknown
    try {
      read = JSON.parse(await readFile(join(dataDir, 'command-line.json'), 'utf8'))
    } catch {
      return null
    }
    if (!isRecord(read)) return null
    if (read.version !== 1) throw new Unreachable('RulZ Video Upscaler and RulZ Render do not fit together. Update both from the RulZ AI Tools Suite launcher.')
    const { pipe, key } = read
    if (typeof pipe !== 'string' || typeof key !== 'string' || !/^[0-9a-f]{64}$/.test(key) || !isPipe(pipe, dataDir, platform)) throw new Unreachable(STRANGE)
    return { pipe, key }
  }

  /** One command on a line of its own. Who leaves does not stop what was asked. */
  async function ask(cmd: string, args: object, o: { only?: Only; signal?: AbortSignal; limit?: boolean; onDoor?: (door: Door) => void } = {}): Promise<unknown> {
    const { only, signal, limit = true } = o
    const door = await findDoor()
    if (!door) throw new NotRunning()
    o.onDoor?.(door)
    return new Promise((done, fail) => {
      if (signal?.aborted) return fail(new Aborted())
      const socket = connect(door.pipe)
      let sent = false
      let size = 0
      const chunks: Buffer[] = []
      const end = (finish: () => void): void => {
        signal?.removeEventListener('abort', stop)
        clearTimeout(timer)
        socket.destroy()
        finish()
      }
      const stop = (): void => end(() => fail(new Aborted()))
      const late = (): void => end(() => fail(new Unreachable('RulZ Video Upscaler does not answer. Look at its window, or close it and try again.')))
      let timer: NodeJS.Timeout | undefined = setTimeout(late, answerMs)
      const gone = (): void => end(() => fail(sent ? new Lost() : new NotRunning()))
      signal?.addEventListener('abort', stop, { once: true })
      socket.on('connect', () => {
        sent = true
        if (!limit) {
          clearTimeout(timer)
          timer = undefined
        }
        socket.write(`${JSON.stringify({ id: 1, key: door.key, cmd, args, ...(only ? { only } : {}) })}\n`)
      })
      socket.on('data', (chunk: Buffer) => {
        const at = chunk.indexOf(0x0a)
        const part = at < 0 ? chunk : chunk.subarray(0, at)
        size += part.length
        if (size > MAX_ANSWER) return end(() => fail(new Unreachable(STRANGE)))
        chunks.push(part)
        if (at < 0) return
        let answer: unknown
        try {
          answer = JSON.parse(Buffer.concat(chunks).toString('utf8'))
        } catch {
          answer = null
        }
        if (isRecord(answer) && answer.ok === true) {
          const { value } = answer
          return end(() => done(value))
        }
        if (isRecord(answer) && answer.ok === false && typeof answer.message === 'string') {
          const message = answer.message.replaceAll(door.key, '').slice(0, MAX_MESSAGE)
          const why = (['stopped', 'app', 'mode'] as const).find((w) => w === (answer as Record<string, unknown>).why)
          return end(() => fail(new Refused(message, why)))
        }
        end(() => fail(new Unreachable(STRANGE)))
      })
      socket.on('error', (e: NodeJS.ErrnoException) => {
        if (!sent && (e.code === 'EPERM' || e.code === 'EACCES')) {
          return end(() => fail(new Unreachable('Windows does not let RulZ Render talk to RulZ Video Upscaler. Start both as the same user, and both with or without administrator rights.')))
        }
        gone()
      })
      socket.on('close', gone)
    })
  }

  async function view(cmd: string, o: { only?: Only; signal?: AbortSignal; limit?: boolean } = {}): Promise<StatusView> {
    let app = ''
    // the name of the pipe is new at every start, and only its hash leaves this file
    const value = await ask(cmd, {}, { ...o, onDoor: ({ pipe }) => (app = createHash('sha256').update(pipe).digest('hex').slice(0, 16)) })
    return readStatus(value, app)
  }

  const status = (signal?: AbortSignal): Promise<StatusView> => view('status', { signal })

  return {
    status,
    async ensure(signal, onStart) {
      const until = now() + START_MS
      let started = false
      for (;;) {
        try {
          return await status(signal)
        } catch (e) {
          // one that is being closed still refuses for a moment
          const comes = e instanceof NotRunning || e instanceof Lost || e instanceof Refused
          if (!comes) throw e
          if (e instanceof NotRunning && !started) {
            started = true
            onStart()
            try {
              await launch(file, [...programArgs, '--minimized'], appEnvironment(d.env))
            } catch {
              throw new Unreachable('RulZ Video Upscaler could not be started. Install it again from the RulZ AI Tools Suite launcher.')
            }
          }
          if (now() >= until) throw new Unreachable('RulZ Video Upscaler did not answer within a minute after its start. Look at its window. If it was open all the time, close it and try again.')
        }
        await sleep(LOOK_MS, signal)
      }
    },
    async open(path, only, signal) {
      const view = await ask('open', { path }, { only, signal, limit: false })
      if (!isRecord(view) || !Number.isSafeInteger(view.turn)) throw new Unreachable(STRANGE)
      return view.turn as number
    },
    async setup(how, only, signal) {
      // the app itself waits up to a minute for its window
      await ask('set', { mode: 'upscale', size: how.size, speed: how.speed, save: 'one', faithful: true }, { only, signal, limit: false })
      await ask('skin', { on: false }, { only, signal, limit: false })
    },
    start: (only, signal) => view('start', { only, signal, limit: false }),
    stop: async (only) => void (await ask('stop', {}, { only })),
    release: async () => void (await ask('release', {})),
    quit: async () => void (await ask('quit', {}))
  }
}
