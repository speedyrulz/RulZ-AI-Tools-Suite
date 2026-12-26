import { statfs } from 'node:fs/promises'
import { homedir } from 'node:os'
import { isAbsolute, join, resolve } from 'node:path'
import { vastSteps } from '@shared/flow/approval'
import { appsOf, readWorkflow, REQUEST_NAME, type RunState, type Workflow } from '@shared/flow/run'
import { actOnProcesses } from '../main/process'
import { findJobApp } from './apps'
import { readKeepAwake, startHelper, Waker } from './awake'
import { startCommand } from './command'
import { Engine, SaveError, type EngineDeps } from './engine'
import { approvalCopy, hashFile, logFile, namesIn, readJson, realDisk } from './files'
import { readCards } from './gpu'
import { stateFrom } from './ledger'
import { pipeName, takeLock, type RunnerInfo } from './lock'
import { listAll } from './processes'
import { realVast } from './vastList'

/** How the runner ends. */
export const EXIT = { ok: 0, error: 1, usage: 2, unreadable: 3, otherRunner: 4, notSaved: 5 } as const

/** How long another runner is waited for. */
export const LOCK_MS = 10_000

/** `rent`: the launcher said that this run may use vast.ai. Without it nothing here can even ask for the key. */
export function realDeps(userData: string, log: (line: string) => void, rent = false): EngineDeps {
  const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))
  return {
    now: Date.now,
    sleep,
    disk: realDisk,
    app: (id) => findJobApp(userData, id),
    start: startCommand,
    list: listAll,
    act: (items) => actOnProcesses(items, log),
    cards: readCards,
    freeDisk: async (dir) => {
      const s = await statfs(dir).catch(() => null)
      return s && Math.floor((s.bavail * s.bsize) / (1024 * 1024))
    },
    hash: hashFile,
    log,
    // (its folder is the launcher's data, never the install folder, which it would keep from being replaced)
    awake: new Waker({
      setting: () => readKeepAwake(userData),
      start: () => startHelper(join(userData, 'flow')),
      list: listAll,
      act: (items) => actOnProcesses(items, log),
      sleep,
      log
    }),
    ...(rent ? { rent: Object.assign(realVast(userData, realDisk, homedir(), process.env), { approval: (folder: string) => readJson(approvalCopy(userData, folder), 1024 * 1024) }) } : {})
  }
}

/** `lost`: why the state cannot be used, of a workflow that may have rented machines all the same. */
function load(folder: string): { workflow: Workflow; state: RunState | null; lost?: string } | string {
  try {
    const workflow = readWorkflow(readJson(join(folder, 'workflow.json'), 64 * 1024 * 1024))
    if (!workflow) return 'workflow.json is missing, damaged or from a newer version.'
    let x: unknown
    try {
      x = readJson(join(folder, 'state.json'))
    } catch (e) {
      if (!vastSteps(workflow).length) throw e
      x = null
    }
    const { state, lost } = stateFrom(folder, workflow, x)
    if (lost === undefined) return { workflow, state }
    return vastSteps(workflow).length ? { workflow, state, lost } : lost
  } catch (e) {
    return `The workflow cannot be read: ${e instanceof Error ? e.message : String(e)}`
  }
}

export interface ServeOptions {
  userData: string
  folder: string
  version: string
  /** It may use vast.ai. */
  rent?: boolean
  /**
   * Only ends rented machines that nobody works on. What the user asks from now on is done after that; an old request that
   * nobody took is never carried out by it, besides a stop or a close.
   */
  endsOnly?: boolean
  lockMs?: number
  /** Tests only. */
  deps?: EngineDeps
  log?: (line: string) => void
}

/** The runner's own log. */
export function runnerLog(folder: string): (line: string) => void {
  const write = logFile(join(folder, 'runner.log'), 1024 * 1024)
  return (line) => write(`${new Date().toISOString()} ${line}`)
}

const whole = (e: unknown): string => (e instanceof Error ? (e.stack ?? e.message) : String(e))

/** An error that nothing caught ends the runner, but never without a word. */
export function logLastError(from: { on(event: string, then: (e: unknown) => void): unknown }, log: (line: string) => void, exit: (code: number) => void): void {
  for (const event of ['uncaughtException', 'unhandledRejection']) {
    from.on(event, (e) => {
      log(`Ended by an error (${event}): ${whole(e)}`)
      exit(EXIT.error)
    })
  }
}

/** Works on one run folder until nothing is left to do there. Answers the exit code. */
export async function serve(o: ServeOptions): Promise<number> {
  const log = o.log ?? runnerLog(o.folder)
  let deps: EngineDeps | null = null
  try {
    deps = o.deps ?? realDeps(o.userData, log, o.rent)
    return await work(o, deps, log)
  } catch (e) {
    log(e instanceof SaveError ? e.message : `Ended by an error: ${whole(e)}`)
    return e instanceof SaveError ? EXIT.notSaved : EXIT.error
  } finally {
    // The PC may sleep again once the runner is gone: its helper is waited for, or ended.
    await deps?.awake?.close().catch(() => undefined)
  }
}

async function work(o: ServeOptions, deps: EngineDeps, log: (line: string) => void): Promise<number> {
  const dealt = new Set<string>()
  const waiting = (): string[] => namesIn(join(o.folder, 'requests')).filter((n) => REQUEST_NAME.test(n) && !dealt.has(n))
  // (the launcher asks nothing before this runner answers, so what is there now is left from another time)
  const old = new Set(o.endsOnly ? waiting() : [])
  for (let endsOnly = o.endsOnly === true; ; endsOnly = false) {
    // (before the lock: who asks the pipe is told which apps the workflow uses)
    const first = load(o.folder)
    if (typeof first === 'string') {
      log(first)
      return EXIT.unreadable
    }
    const info: RunnerInfo = { pid: process.pid, version: o.version, folder: o.folder, apps: appsOf(first.workflow), ...(endsOnly ? { endsOnly: true } : {}) }
    const lock = await takeLock(pipeName(o.userData), info, o.lockMs ?? LOCK_MS)
    if (!lock) {
      log('Another workflow is running.')
      return EXIT.otherRunner
    }
    try {
      // Read again: another runner may have worked on it while this one waited for the pipe.
      const now = load(o.folder)
      if (typeof now === 'string') {
        log(now)
        return EXIT.unreadable
      }
      await new Engine(o.folder, now.workflow, now.state, deps, dealt, { endsOnly, lost: now.lost !== undefined, old }).run()
      if (now.lost !== undefined) {
        log(now.lost)
        return EXIT.unreadable
      }
    } finally {
      await lock.release()
    }
    // A request written just before the pipe was given back found a runner alive, so nobody else will carry it out.
    if (!waiting().length) return EXIT.ok
  }
}

/** `--data <userData> --folder <run folder> [--rent] [--ends-only]` */
export function readArgs(argv: string[]): { userData: string; folder: string; rent?: true; endsOnly?: true } | null {
  const of = (flag: string): string | null => {
    const i = argv.indexOf(flag)
    const v = i < 0 ? undefined : argv[i + 1]
    return v && isAbsolute(v) ? resolve(v) : null
  }
  const userData = of('--data')
  const folder = of('--folder')
  if (!userData || !folder) return null
  return { userData, folder, ...(argv.includes('--rent') ? { rent: true } : {}), ...(argv.includes('--ends-only') ? { endsOnly: true } : {}) }
}
