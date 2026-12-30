// Tries out a desktop (Electron) app the agent wrote: starts it with an empty data folder of its own, clicks and types
// in it through the DevTools protocol (over two pipes, no network port), reads what it shows, and ends it. The steps
// and the report are check_page's. The app is not trusted: whatever it answers is cut and checked (desktopApp.ts), and
// it and everything it started are ended afterwards, also when it hides, hangs or starts itself again.
import { spawn, type ChildProcess } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { createServer, type Server, type Socket } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { Readable, Writable } from 'node:stream'
import { MAX_IMAGE_INPUT_BYTES, SCREENSHOT_MAX_SIDE } from '../../shared/pdf'
import { childPids, killProcesses, listProcesses, ownProcesses, sameProgram, windowsPowerShell, type KnownProcess, type ProcessInfo } from '../agent/childPids'
import { powershellArgs } from '../agent/commands'
import { processImage, type ImageDecoder } from '../agent/imageProcess'
import {
  PAGE_ACT_SCRIPT,
  PAGE_COLLECT_SCRIPT,
  PAGE_SNAPSHOT_SCRIPT,
  resolveTarget,
  textChanges,
  type PageAction,
  type PageMessage,
  type PagePopup,
  type PageReport,
  type PageStepResult
} from '../agent/pageCheck'
import {
  boxScript,
  consoleText,
  desktopEnv,
  hookScript,
  linkScript,
  mainLine,
  MessageReader,
  plainText,
  readCollected,
  readHookNote,
  readOutcome,
  readSnapshot,
  realInside,
  type DesktopTarget,
  type HookNote,
  type Incoming
} from './desktopApp'

/** The whole check: start, load and steps together (check_page's is 60 s; an app takes longer to start). */
const CHECK_LIMIT_MS = 90_000
/** Until the first window is there. The first start after an install is slow: the virus scanner reads all of Electron. */
const START_TIMEOUT_MS = 30_000
const FAILED_START_MS = 3_000
const LOAD_TIMEOUT_MS = 20_000
const SNAPSHOT_TIMEOUT_MS = 5_000
const STEP_SCRIPT_TIMEOUT_MS = 5_000
const SETTLE_MS = 300
/** An app that ends with its last window may take this long on a busy computer; after that it counts as running in the background. */
const LAST_WINDOW_MS = 5_000
const NAVIGATION_TIMEOUT_MS = 10_000
/** A new window that is still hidden is waited for this long: many apps show one only once it is painted. */
const SHOW_MS = 3_000
/** How long the app may take to close when asked, before it is ended. */
const CLOSE_MS = 3_000
/** How long is tried to end everything the app started. */
const END_ALL_MS = 15_000
/** A reply on its way when a box opens still counts, so the step that opened the box is not the one that fails. */
const BOX_GRACE_MS = 500
const MAX_WINDOWS = 50
/** An app that sends more than this in one check is flooding it. */
const MAX_TOTAL_BYTES = 300 * 1024 * 1024
const MAX_OUTPUT_CHARS = 20_000
const FOLDER_PREFIX = 'rulz-app-check-'
const FOLDER_NAME = /^rulz-app-check-[0-9a-f]{32}$/
/** Temporary folders a crash left behind are deleted once they are this old (another copy of this program may be using a younger one). */
const OLD_FOLDER_MS = 60 * 60_000

export interface DesktopWindow {
  /** 1 is the first window the app opened. */
  number: number
  title: string
  url: string
  open: boolean
  /** The app has not shown it on the screen, or has hidden it. */
  hidden?: true
}

export interface DesktopReport extends PageReport {
  /** The windows the app opened (views inside a window count too), oldest first. */
  windows: DesktopWindow[]
  /** The window `title`, `text`, `controls` and the screenshot are of; 0 when none is open. */
  window: number
  /** The text and controls are from before the steps: the window could not be read after them. */
  beforeSteps?: true
  /** What the app's main process wrote as error output (its start, when it is long). */
  mainOutput: string
  /** Plain sentences: what could not be tried, and how the app ended. */
  notes: string[]
  /** Set when something the app started may still be running. */
  leftRunning?: string
}

export interface CheckDesktopOptions {
  limitMs?: number
  /** Take a picture of the window when the steps are over (at most SCREENSHOT_MAX_SIDE on its long side). */
  screenshot?: boolean
  /** Which window to use: its number, or (a part of) its title. Default: the newest one that can be seen. */
  window?: number | string
  /** Opens the picture; the app's own by default. */
  decoder?: ImageDecoder
  /** Only for tests: extra arguments in front (--no-sandbox when run as root), and a stand-in program outside the project. */
  forTests?: { args?: string[]; anyProgram?: boolean }
}

/** Stop was pressed, or the check was ended (time limit, a flood). */
class Stopped extends Error {}
class TimedOut extends Error {}
/** The app has closed. */
class AppGone extends Error {}
/** The window has closed. */
class WindowGone extends Error {}
/** The app stands still at a message or file box. */
class AtBox extends Error {}

const ENDLESS = 'the window stopped answering (a script may be stuck in an endless loop)'
const SLOW = `the window took more than ${LOAD_TIMEOUT_MS / 1000} seconds to load`
const NO_PAGE = `the window is empty: the app did not load a page in it within ${LOAD_TIMEOUT_MS / 1000} seconds`
const MAIN_STUCK = "the app stopped answering (its main process may be stuck in an endless loop, or waiting at a box that can't be seen from here)"

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) return resolve()
    const done = (): void => {
      clearTimeout(t)
      signal?.removeEventListener('abort', done)
      resolve()
    }
    const t = setTimeout(done, ms)
    signal?.addEventListener('abort', done, { once: true })
  })
}

/** Settles with `p`, or rejects with TimedOut after `ms`, or with Stopped as soon as `signal` fires. */
function bounded<T>(p: Promise<T>, ms: number, signal?: AbortSignal): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const settle = (): void => {
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
    }
    const onAbort = (): void => {
      settle()
      reject(new Stopped())
    }
    const timer = setTimeout(() => {
      settle()
      reject(new TimedOut('no answer'))
    }, ms)
    p.then(
      (v) => {
        settle()
        resolve(v)
      },
      (e: unknown) => {
        settle()
        reject(e)
      }
    )
    if (signal?.aborted) onAbort()
    else signal?.addEventListener('abort', onAbort, { once: true })
  })
}

// ---- Talking to the app ----

/** The DevTools protocol over the app's pipes 3 (to it) and 4 (from it). */
class Connection {
  private id = 0
  private pending = new Map<number, { resolve: (r: Record<string, unknown>) => void; reject: (e: Error) => void; sessionId?: string }>()
  private closed: Error | null = null

  constructor(
    private readonly to: Writable,
    from: Readable,
    onEvent: (m: Incoming) => void,
    onFlood: () => void
  ) {
    const reader = new MessageReader((m) => {
      if (m.id === undefined) {
        try {
          if (m.method) onEvent(m)
        } catch {
          // A message made to break its reader is skipped: nothing else here would catch that, and this whole program would fail.
        }
        return
      }
      const p = this.pending.get(m.id)
      if (!p) return
      this.pending.delete(m.id)
      if (m.error) p.reject(new Error(m.error))
      else p.resolve(m.result)
    })
    from.on('data', (d: Buffer) => {
      reader.push(d)
      if (reader.total <= MAX_TOTAL_BYTES) return
      from.destroy()
      onFlood()
    })
    // The app may close its end at any moment; its exit is what counts.
    from.on('error', () => undefined)
    to.on('error', () => undefined)
  }

  send(method: string, params: Record<string, unknown> = {}, sessionId?: string): Promise<Record<string, unknown>> {
    if (this.closed) return Promise.reject(this.closed)
    return new Promise((resolve, reject) => {
      const id = ++this.id
      this.pending.set(id, { resolve, reject, sessionId })
      this.to.write(`${JSON.stringify({ id, method, params, sessionId })}\0`)
    })
  }

  /** Nothing waits for an answer any more: of one window, or (with no session) of the whole app. */
  fail(e: Error, sessionId?: string): void {
    for (const [id, p] of this.pending) {
      if (sessionId !== undefined && p.sessionId !== sessionId) continue
      this.pending.delete(id)
      p.reject(e)
    }
  }

  close(e: Error): void {
    this.closed = e
    this.fail(e)
  }
}

interface Win {
  sessionId: string
  targetId: string
  url: string
  title: string
  open: boolean
  openedAt: number
  loading: boolean
  /**
   * A page is on its way and the window still shows the one before it (at first an empty one). Undefined: nothing was
   * heard yet. The first window starts loading before this check listens, so `loading` misses that.
   */
  coming?: boolean
  /** The page that was on its way last: its address, and its request, which a frame inside a page has one of its own for. */
  address?: string
  loader?: string
  navigations: number
  loadError?: string
  status?: number
  /** Why the page's own file failed to load, seen just before its error page. */
  lastFailure?: string
  crashed?: boolean
  waiters: Set<() => void>
}

// ---- Ending everything ----

/** Windows' way to end a program with everything it started, whatever that does to get away: a job object, held by a PowerShell of ours. */
export interface Guard {
  add(pid: number): Promise<boolean>
  /** Ends everything in it at once. */
  end(): Promise<void>
}

const JOB_SOURCE = `
using System;
using System.Runtime.InteropServices;
public static class RulzJob {
  [StructLayout(LayoutKind.Sequential)] public struct Basic { public long A; public long B; public uint Flags; public UIntPtr C; public UIntPtr D; public uint E; public UIntPtr F; public uint G; public uint H; }
  [StructLayout(LayoutKind.Sequential)] public struct Io { public ulong A; public ulong B; public ulong C; public ulong D; public ulong E; public ulong F; }
  [StructLayout(LayoutKind.Sequential)] public struct Extended { public Basic Basic; public Io Io; public UIntPtr A; public UIntPtr B; public UIntPtr C; public UIntPtr D; }
  [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr CreateJobObjectW(IntPtr security, string name);
  [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr job, int kind, ref Extended info, int size);
  [DllImport("kernel32.dll")] static extern IntPtr OpenProcess(uint access, bool inherit, int pid);
  [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
  [DllImport("kernel32.dll")] static extern bool TerminateJobObject(IntPtr job, uint code);
  [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
  static IntPtr job;
  public static bool Make() {
    job = CreateJobObjectW(IntPtr.Zero, null);
    Extended info = new Extended();
    info.Basic.Flags = 0x2000; // everything in it ends when this PowerShell does
    return job != IntPtr.Zero && SetInformationJobObject(job, 9, ref info, Marshal.SizeOf(info));
  }
  public static bool Add(int pid) {
    IntPtr process = OpenProcess(0x0101, false, pid);
    if (process == IntPtr.Zero) return false;
    bool ok = AssignProcessToJobObject(job, process);
    CloseHandle(process);
    return ok;
  }
  public static void End() { TerminateJobObject(job, 1); }
}
`

/** The guard's PowerShell. It talks over a named pipe; when that closes (this program crashed), it ends, and the job with it. */
export function guardScript(pipe: string): string {
  return [
    `$source = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('${Buffer.from(JOB_SOURCE).toString('base64')}'))`,
    'Add-Type -TypeDefinition $source',
    `$pipe = New-Object System.IO.Pipes.NamedPipeClientStream('.', '${pipe}', [System.IO.Pipes.PipeDirection]::InOut)`,
    '$pipe.Connect(5000)',
    '$in = New-Object System.IO.StreamReader($pipe)',
    '$out = New-Object System.IO.StreamWriter($pipe)',
    '$out.AutoFlush = $true',
    "if ([RulzJob]::Make()) { $out.WriteLine('ready') } else { exit 1 }",
    'while ($null -ne ($line = $in.ReadLine())) {',
    "  if ($line -match '^add (\\d+)$') { if ([RulzJob]::Add([int]$Matches[1])) { $out.WriteLine('added') } else { $out.WriteLine('failed') } }",
    "  elseif ($line -eq 'end') { [RulzJob]::End(); $out.WriteLine('ended'); break }",
    '}'
  ].join('\n')
}

/** Starts the guard, or null when this computer won't let it (then the process list is all there is). */
export async function startGuard(signal?: AbortSignal, timeoutMs = 10_000, shell = windowsPowerShell(), address = (name: string): string => `\\\\.\\pipe\\${name}`): Promise<Guard | null> {
  const name = `rulz-guard-${randomBytes(16).toString('hex')}`
  let server: Server | undefined
  let socket: Socket | undefined
  let child: ChildProcess | undefined
  let buffer = ''
  const lines: string[] = []
  const wake = new Set<() => void>()
  const poke = (): void => {
    for (const w of wake) w()
  }
  let over = false
  const line = (ms: number, sig?: AbortSignal): Promise<string> =>
    bounded(
      new Promise<string>((resolve, reject) => {
        const look = (): void => {
          const l = lines.shift()
          if (l === undefined && !over) return
          wake.delete(look)
          if (l === undefined) reject(new Error('the guard ended'))
          else resolve(l)
        }
        wake.add(look)
        look()
      }),
      ms,
      sig
    )
  const stop = (): void => {
    over = true
    poke()
    server?.close()
    socket?.destroy()
    child?.kill()
  }
  try {
    server = createServer((s) => {
      if (socket) return void s.destroy()
      socket = s
      server?.close()
      s.on('data', (d) => {
        buffer += d.toString('latin1')
        for (let i = buffer.indexOf('\n'); i >= 0; i = buffer.indexOf('\n')) {
          lines.push(buffer.slice(0, i).trim())
          buffer = buffer.slice(i + 1)
        }
        poke()
      })
      s.on('error', stop)
      s.on('close', stop)
    })
    server.on('error', stop)
    await bounded(new Promise<void>((resolve) => server!.listen(address(name), resolve)), timeoutMs, signal)
    child = spawn(shell, powershellArgs(guardScript(name)), { env: desktopEnv(), windowsHide: true, stdio: 'ignore' })
    const own = child
    childPids.add(own.pid)
    own.on('error', stop)
    own.on('exit', () => {
      childPids.remove(own.pid)
      stop()
    })
    if ((await line(timeoutMs, signal)) !== 'ready') throw new Error('not ready')
  } catch (e) {
    stop()
    if (e instanceof Stopped) throw e
    return null
  }
  return {
    add: async (pid) => {
      socket?.write(`add ${pid}\n`)
      return (await line(3000).catch(() => '')) === 'added'
    },
    end: async () => {
      if (!over) socket?.write('end\n')
      await line(3000).catch(() => '')
      // Its end closes the job, which ends what is in it even when the line above got no answer.
      stop()
    }
  }
}

/** Knows which running programs belong to the app, by looking at the process list now and then while it runs. */
class Tracker {
  readonly known: KnownProcess[] = []
  private looping = true
  private watching: Promise<void> = Promise.resolve()

  constructor(
    private readonly dataArg: string,
    private readonly mark: string | undefined,
    private readonly program: string,
    app: KnownProcess
  ) {
    this.known.push(app)
  }

  /** What is running now and belongs to the app; null when that can't be found out. */
  async look(): Promise<ProcessInfo[] | null> {
    const list = await listProcesses(this.mark).catch(() => null)
    if (!list) return null
    // No other program has this data folder's random name after that switch.
    const ours = ownProcesses(list, this.known, (p) => p.marked === true || p.command.includes(this.dataArg))
    const now = Date.now()
    for (const k of this.known) if (k.ended === undefined && !ours.some((p) => p.pid === k.pid)) k.ended = now
    for (const p of ours) {
      if (this.known.some((k) => k.pid === p.pid && k.ended === undefined)) continue
      this.known.push({ pid: p.pid, started: p.started })
    }
    // Electron's helper processes end with it; the others are written down, in case this program crashes.
    for (const p of ours.filter((x) => !/ --type=/.test(x.command)).slice(0, 20)) childPids.addApp(p.pid, p.program || this.program, p.started)
    return ours
  }

  /** The app's own process ended at `at` (its id may be given to another program from then on). */
  ended(pid: number, at: number): void {
    for (const k of this.known) if (k.pid === pid) k.ended ??= at
  }

  /** Looks once, or again and again: what is started by something that has ended since can only be found while that runs. */
  watch(everyMs: number | null): void {
    this.watching = (async () => {
      while (this.looping) {
        await this.look()
        if (everyMs === null) return
        for (let t = 0; t < everyMs && this.looping; t += 100) await sleep(100)
      }
    })()
  }

  async endWatch(): Promise<void> {
    this.looping = false
    await this.watching
  }

  /** Ends everything that is the app's until nothing of it is left. False: something is; null: can't be found out. */
  async endAll(sure: boolean): Promise<boolean | null> {
    const until = Date.now() + END_ALL_MS
    // A program that starts itself again is not there for a moment, so once is not enough.
    for (let clean = 0; ; ) {
      const ours = await this.look()
      if (!ours) return null
      if (!ours.length) {
        if (++clean >= (sure ? 1 : 3)) return true
      } else {
        clean = 0
        if (Date.now() > until) return false
        await killProcesses(ours)
      }
      await sleep(200)
    }
  }

  forget(): void {
    for (const k of this.known) childPids.remove(k.pid)
  }
}

// ---- The temporary folder ----

/** Deletes a folder made by a check. Links in it are removed, never followed, also when the folder itself was swapped for one. */
export async function removeCheckFolder(base: string): Promise<boolean> {
  try {
    const st = await fs.lstat(base)
    if (st.isDirectory()) await fs.rm(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 })
    else await fs.unlink(base)
    return true
  } catch (e) {
    return (e as NodeJS.ErrnoException).code === 'ENOENT'
  }
}

/** Deletes what checks that crashed left in the temporary folder. */
export async function sweepCheckFolders(dir: string, now = Date.now()): Promise<void> {
  for (const name of await fs.readdir(dir).catch((): string[] => [])) {
    if (!FOLDER_NAME.test(name)) continue
    const st = await fs.lstat(join(dir, name)).catch(() => null)
    if (st && now - st.mtimeMs > OLD_FOLDER_MS) await removeCheckFolder(join(dir, name))
  }
}

// ---- The check ----

let busy = false

/** Whether an app is being tried out right now (only one at a time). */
export const desktopCheckRunning = (): boolean => busy

const emptyReport = (): DesktopReport => ({ url: '', title: '', messages: [], failedRequests: [], text: '', controls: [], visuals: 0, windows: [], window: 0, mainOutput: '', notes: [] })

/** Starts the app, does the steps, reports, and ends the app. The owner must have agreed first; the caller asks. */
export async function checkDesktopApp(target: DesktopTarget, waitMs: number, signal?: AbortSignal, actions: PageAction[] = [], opts: CheckDesktopOptions = {}): Promise<DesktopReport> {
  if (busy) return { ...emptyReport(), loadError: 'another app is being tried out right now, and only one can be at a time. Try again when that is done.' }
  busy = true
  try {
    return await check(target, waitMs, signal, actions, opts)
  } finally {
    busy = false
  }
}

async function check(target: DesktopTarget, waitMs: number, signal: AbortSignal | undefined, actions: PageAction[], opts: CheckDesktopOptions): Promise<DesktopReport> {
  const report = emptyReport()
  if (actions.length) report.steps = actions.map((action) => ({ action, status: 'not run' }))
  const limitMs = opts.limitMs ?? CHECK_LIMIT_MS
  const limit = new AbortController()
  const onStop = (): void => limit.abort()
  const stopped = (): boolean => !!signal?.aborted

  let currentStep = 0
  let loaded = false
  let closing = false
  let stepProblem: string | undefined
  let child: ChildProcess | undefined
  let conn: Connection | undefined
  let guard: Guard | null = null
  let tracker: Tracker | undefined
  let base: string | undefined
  let exit: { code: number | null; signal: NodeJS.Signals | null } | undefined
  let limitTimer: ReturnType<typeof setTimeout> | undefined
  const token = `\u0001rulz-${randomBytes(12).toString('hex')}:`
  const windows: Win[] = []
  const boxes = new Map<number, HookNote>()
  /** Address → why it did not load, as the app's main process saw it. */
  const loadFailures = new Map<string, string>()
  /** Windows (their DevTools target) that are not on the screen. A view inside a window is never in here. */
  const hidden = new Set<string>()
  /** The main process failed (its first uncaught error), and when that was. */
  let mainFailure: { text: string; at: number } | undefined
  /** alert boxes of a page that opened before our script was in it: answered, but Electron's box stays, which is no reason to stop. */
  let answeredBoxes = 0
  const stepOf = (): number | undefined => (currentStep > 0 ? currentStep : undefined)

  // ---- What goes in the report ----

  const levels = { error: 0, warning: 0 }
  const addMessage = (m: PageMessage): void => {
    if (closing || levels[m.level] >= 200) return
    levels[m.level]++
    if (currentStep > 0) m.step = currentStep
    report.messages.push(m)
  }
  const addPopup = (p: PagePopup): void => {
    const list = (report.popups ??= [])
    if (closing || (p.kind === 'leave' && list.some((x) => x.kind === 'leave' && x.step === p.step))) return
    if (list.length < 50) list.push(p)
  }
  const failed = new Set<string>()
  const addFailure = (url: string, problem: string): void => {
    if (closing || !url || failed.has(url) || failed.size >= 200) return
    failed.add(url)
    report.failedRequests.push({ url, problem })
  }
  const addNote = (text: string): void => {
    if (report.notes.length < 30 && !report.notes.includes(text)) report.notes.push(text)
  }
  const stepNotes: string[] = []
  const addStepNote = (text: string): void => {
    if (stepNotes.length < 15 && !stepNotes.includes(text)) stepNotes.push(text)
  }
  /** A link or file the app wanted to open in another program. */
  const onOpen = (what: string): void => {
    if (closing) return
    const text = `the app wanted to open ${plainText(what, 300) || 'something'} in another program; that is not done during a check`
    addStepNote(text)
    addNote(`${text[0].toUpperCase()}${text.slice(1)}.`)
  }
  /** Ends the check because of something the app did. */
  const giveUp = (why: string): void => {
    report.crashed ??= why
    limit.abort()
  }

  const boxText = (b: HookNote): string => `a ${b.what}${b.text ? ` ("${plainText(b.text, 300)}")` : ''}`
  /** The box the app is waiting at, if any. */
  const openBox = (): HookNote | undefined => [...boxes.values()].slice(answeredBoxes).at(-1) ?? [...boxes.values()].find((b) => b.blocks)
  const atBox = (b: HookNote): string => `the app is waiting at ${boxText(b)}, which can't be answered during a check`

  const onHookNote = (n: HookNote): void => {
    if (closing) return
    if (n.kind === 'error') {
      mainFailure ??= { text: n.text.split('\n')[0], at: Date.now() }
      addMessage({ level: 'error', message: `Uncaught in the main process: ${plainText(n.text, 2000)}`, source: 'main process' })
    } else if (n.kind === 'relaunch') {
      const text = 'the app asked to start itself again; that is not done during a check'
      addStepNote(text)
      addNote(`${text[0].toUpperCase()}${text.slice(1)}.`)
    } else if (n.kind === 'open') onOpen(n.text)
    else if (n.kind === 'window') {
      if (n.shown) hidden.delete(n.what)
      else if (hidden.size < 200) hidden.add(n.what)
    } else if (n.kind === 'load') {
      if (loadFailures.size < 50) loadFailures.set(plainText(n.text, 500), n.what)
    } else if (n.kind === 'boxend') boxes.delete(n.id)
    else if (boxes.size < 20) {
      boxes.set(n.id, n)
      addStepNote(`the app opened ${boxText(n)}, which can't be answered during a check`)
      addNote(`The app opened ${boxText(n)}. Boxes like that can't be answered during a check, so what comes after it was not tried.`)
      if (n.blocks) setTimeout(() => boxes.has(n.id) && conn?.fail(new AtBox(atBox(n))), BOX_GRACE_MS).unref()
    }
  }

  let output = ''
  const onMainLine = (line: string): void => {
    const note = readHookNote(line, token)
    if (note) return onHookNote(note)
    const kind = mainLine(line)
    if (!kind || closing) return
    const text = plainText(line, 2000)
    // Kept from the start, where the first error is; the rest of a flood is dropped.
    if (output.length < MAX_OUTPUT_CHARS) output += `${text}\n`
    if (kind !== 'error') return
    // Electron's words before an error at the start of the app's code; the error itself is the next line.
    if (/^(?:App threw an error|Error launching app)/.test(text)) return void (mainFailure ??= { text: '', at: Date.now() })
    if (mainFailure && !mainFailure.text) mainFailure.text = text
    if (!report.messages.some((m) => m.source === 'main process' && m.message.endsWith(text) && m.step === stepOf())) addMessage({ level: 'error', message: text, source: 'main process' })
  }

  /** From the page: boxScript's notes. */
  const onPageNote = (raw: string): void => {
    let p: Record<string, unknown>
    try {
      p = JSON.parse(raw) as Record<string, unknown>
    } catch {
      return
    }
    const message = plainText(p?.message, 1000)
    if (p?.kind === 'alert' || p?.kind === 'confirm') addPopup({ kind: p.kind, message, answer: p.kind === 'confirm' ? 'OK' : undefined, step: stepOf() })
    else if (p?.kind === 'open') onOpen(message)
    else if (p?.kind === 'print' || p?.kind === 'file') addPopup({ kind: p.kind, message: '', step: stepOf() })
  }

  // ---- Windows ----

  const isDevTools = (w: Win): boolean => w.url.startsWith('devtools:') || w.url.startsWith('chrome-extension:')
  const appWindows = (): Win[] => windows.filter((w) => !isDevTools(w))
  const openWindows = (): Win[] => appWindows().filter((w) => w.open)
  const isHidden = (w: Win): boolean => hidden.has(w.targetId)
  const numberOf = (w: Win): number => appWindows().indexOf(w) + 1
  const nameOf = (w: Win): string => `window ${numberOf(w)}${w.title ? ` ("${plainText(w.title, 60)}")` : ''}`

  const refreshTitles = async (): Promise<void> => {
    const r = await bounded(conn!.send('Target.getTargets'), 2000, limit.signal).catch((e: unknown) => {
      if (e instanceof Stopped) throw e
      return {} as Record<string, unknown>
    })
    for (const t of Array.isArray(r.targetInfos) ? (r.targetInfos.slice(0, 200) as Record<string, unknown>[]) : []) {
      const w = windows.find((x) => x.targetId === t?.targetId)
      if (w) w.title = plainText(t.title, 300)
    }
  }

  /** The window to use now: the one asked for, or the newest one that can be seen and shows something. A hidden one only when there is no other. */
  const pick = async (): Promise<Win> => {
    const open = openWindows()
    if (opts.window !== undefined && opts.window !== '') {
      await refreshTitles()
      const want = String(opts.window).trim().toLowerCase()
      const found = /^\d+$/.test(want) ? appWindows()[Number(want) - 1] : (open.findLast((w) => w.title.toLowerCase() === want) ?? open.findLast((w) => w.title.toLowerCase().includes(want)))
      if (found?.open) return found
      throw new WindowGone(`${found ? `${nameOf(found)} is closed` : `the app has no window "${plainText(String(opts.window), 60)}"`}. Open windows: ${open.map(nameOf).join(', ') || 'none'}`)
    }
    const filled = open.filter((x) => x.url && x.url !== 'about:blank')
    const w = filled.findLast((x) => !isHidden(x)) ?? filled.at(-1) ?? open.at(-1)
    if (!w) throw new WindowGone('the app has no open window any more')
    return w
  }

  const opened = (sessionId: string, info: Record<string, unknown>): void => {
    if (windows.length >= MAX_WINDOWS) return giveUp(`the app opened more than ${MAX_WINDOWS} windows, so the check was ended.`)
    const w: Win = { sessionId, targetId: plainText(info.targetId, 100), url: plainText(info.url, 500), title: plainText(info.title, 300), open: true, openedAt: Date.now(), loading: false, navigations: 0, waiters: new Set() }
    windows.push(w)
    const c = conn!
    const setup: [string, Record<string, unknown>?][] = [
      ['Page.enable'],
      ['Runtime.enable'],
      ['Log.enable'],
      ['Network.enable', { maxTotalBufferSize: 0, maxResourceBufferSize: 0 }],
      ['Page.addScriptToEvaluateOnNewDocument', { source: boxScript(token) }],
      // Also in a page that was there already, before this check could reach it.
      ['Runtime.evaluate', { expression: boxScript(token) }],
      ['Page.setInterceptFileChooserDialog', { enabled: true }],
      // New windows wait for this, so their first errors and boxes are seen.
      ['Runtime.runIfWaitingForDebugger']
    ]
    for (const [method, params] of setup) c.send(method, params, sessionId).catch(() => undefined)
  }

  /** Addresses of requests that are running, to name the ones that fail. */
  const requests = new Map<string, string>()

  /** The window shows another page now, or the browser's error page for one that did not load. */
  const arrived = (w: Win, url: string, failed: boolean): void => {
    w.navigations++
    w.coming = false
    w.url = url
    // The app's developer tools: looking at them would say nothing about the app.
    if (isDevTools(w)) return void conn?.send('Target.detachFromTarget', { sessionId: w.sessionId }).catch(() => undefined)
    w.loadError = failed ? `${loadFailures.get(url) ?? w.lastFailure ?? 'the address could not be opened'} (${url})` : undefined
    if (failed && loaded) {
      if (currentStep > 0) stepProblem ??= `the window did not load: ${w.loadError}`
      else report.crashed ??= `a window moved to an address that did not load: ${w.loadError}.`
    }
    for (const wake of w.waiters) wake()
  }

  const onEvent = (m: Incoming): void => {
    const p = m.params
    const obj = (v: unknown): Record<string, unknown> => (v && typeof v === 'object' ? (v as Record<string, unknown>) : {})
    if (!m.sessionId) {
      if (m.method === 'Target.attachedToTarget' && typeof p.sessionId === 'string' && p.sessionId.length <= 100) {
        const info = obj(p.targetInfo)
        if (info.type === 'page' && !windows.some((w) => w.sessionId === p.sessionId)) opened(p.sessionId, info)
      } else if (m.method === 'Target.detachedFromTarget') {
        const w = windows.find((x) => x.sessionId === p.sessionId)
        if (!w) return
        w.open = false
        conn?.fail(new WindowGone('the window closed'), w.sessionId)
        for (const wake of w.waiters) wake()
      }
      return
    }
    const w = windows.find((x) => x.sessionId === m.sessionId)
    if (!w || isDevTools(w)) return
    const main = (frameId: unknown): boolean => frameId === w.targetId
    switch (m.method) {
      case 'Page.frameStartedNavigating':
        // Also sent when this check begins to listen, for one that is under way. Older versions of Electron don't have it.
        if (main(p.frameId) && p.navigationType !== 'sameDocument' && p.navigationType !== 'historySameDocument') {
          w.coming = true
          w.address = plainText(p.url, 500)
          w.loader = plainText(p.loaderId, 200)
          w.lastFailure = undefined
        }
        break
      case 'Page.frameStartedLoading':
        if (main(p.frameId)) w.loading = true
        break
      case 'Page.frameStoppedLoading':
        if (!main(p.frameId)) return
        // A window that was opened without a page never says that its first page arrived (Page.frameNavigated).
        // ERR_ABORTED: no page came, for example because the address sent a file to save.
        if (w.coming && !w.navigations && !w.url && w.address && w.lastFailure !== 'net::ERR_ABORTED') arrived(w, w.address, !!w.lastFailure)
        w.loading = w.coming = false
        break
      case 'Page.frameNavigated': {
        const frame = obj(p.frame)
        if (frame.parentId !== undefined) return
        const failedUrl = plainText(frame.unreachableUrl, 500)
        arrived(w, failedUrl || plainText(frame.url, 500), !!failedUrl)
        break
      }
      case 'Page.javascriptDialogOpening': {
        if (p.type === 'beforeunload') return addPopup({ kind: 'leave', message: '', step: stepOf() })
        const kind = p.type === 'confirm' ? 'confirm' : 'alert'
        answeredBoxes++
        addPopup({ kind, message: plainText(p.message, 1000), answer: kind === 'confirm' ? 'OK' : undefined, step: stepOf() })
        conn?.send('Page.handleJavaScriptDialog', { accept: true }, w.sessionId).catch(() => undefined)
        break
      }
      case 'Page.fileChooserOpened':
        addPopup({ kind: 'file', message: '', step: stepOf() })
        break
      case 'Runtime.consoleAPICalled': {
        const first = obj(Array.isArray(p.args) ? p.args[0] : undefined).value
        if (typeof first === 'string' && first.startsWith(token)) return onPageNote(first.slice(token.length, token.length + 20_000))
        const level = p.type === 'error' || p.type === 'assert' ? 'error' : p.type === 'warning' ? 'warning' : null
        if (!level || levels[level] >= 200) return
        const frames = obj(p.stackTrace).callFrames
        const at = obj(Array.isArray(frames) ? frames[0] : undefined)
        addMessage({ level, message: consoleText(p.args), ...place(at.url, at.lineNumber) })
        break
      }
      case 'Runtime.exceptionThrown': {
        const d = obj(p.exceptionDetails)
        const what = plainText(obj(d.exception).description, 4000).split('\n    at ')[0]
        const text = plainText(d.text, 2000)
        addMessage({ level: 'error', message: plainText(what && !text.includes(what) ? `${text} ${what}` : text, 2000), ...place(d.url, d.lineNumber) })
        break
      }
      case 'Log.entryAdded': {
        const e = obj(p.entry)
        // The console's own messages come as Runtime events.
        if (e.level !== 'error' && e.level !== 'warning') return
        addMessage({ level: e.level, message: plainText(e.text, 2000), ...place(e.url, e.lineNumber) })
        // The first window doesn't wait for this check: what it asked for before Network was on is only in this log.
        if (e.source === 'network' && typeof e.url === 'string' && plainText(e.url, 500) !== w.url) {
          const why = /^Failed to load resource: (?:(net::ERR_\w+)|.*\bstatus of (\d{3})\b)/.exec(plainText(e.text, 2000))
          if (why && why[1] !== 'net::ERR_ABORTED') addFailure(plainText(e.url, 500), why[1] ?? `status ${why[2]}`)
        }
        break
      }
      case 'Network.requestWillBeSent':
        if (typeof p.requestId === 'string' && p.requestId.length < 200) {
          if (requests.size > 2000) requests.clear()
          requests.set(`${w.sessionId} ${p.requestId}`, plainText(obj(p.request).url, 500))
        }
        break
      case 'Network.responseReceived': {
        const r = obj(p.response)
        const status = r.status
        if (typeof status !== 'number' || !(status > 0) || typeof r.url !== 'string' || !/^https?:/i.test(r.url)) return
        if (p.type === 'Document' && main(p.frameId)) w.status = status
        else if (status >= 400) addFailure(plainText(r.url, 500), `status ${status}`)
        break
      }
      case 'Network.loadingFailed': {
        const why = plainText(p.errorText, 200)
        if (p.type === 'Document') {
          if (!w.loader || p.requestId === w.loader) w.lastFailure = why
        }
        else if (why !== 'net::ERR_ABORTED' && p.canceled !== true) addFailure((typeof p.requestId === 'string' && requests.get(`${w.sessionId} ${p.requestId}`)) || '', why)
        break
      }
      case 'Inspector.targetCrashed':
        w.crashed = true
        report.crashed ??= `${nameOf(w)} crashed.`
        conn?.fail(new Error('the window crashed'), w.sessionId)
        break
    }
  }

  const place = (url: unknown, line: unknown): Pick<PageMessage, 'source' | 'line'> => ({ source: plainText(url, 500) || undefined, line: typeof line === 'number' && line >= 0 ? line + 1 : undefined })

  // ---- Working in a window ----

  const evaluate = async (w: Win, expression: string, ms: number): Promise<unknown> => {
    const r = await bounded(conn!.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true, userGesture: true }, w.sessionId), ms, limit.signal)
    const bad = r.exceptionDetails as Record<string, unknown> | undefined
    if (bad) throw new Error(plainText((bad.exception as Record<string, unknown> | undefined)?.description, 500) || plainText(bad.text, 500) || 'the script failed')
    return (r.result as Record<string, unknown> | undefined)?.value
  }

  /** Runs a script in the window; 'moved' when it moved to another page first. */
  const inWindow = async (w: Win, code: string): Promise<{ value: unknown } | 'moved'> => {
    let wake!: () => void
    const moved = new Promise<'moved'>((resolve) => {
      wake = () => resolve('moved')
      w.waiters.add(wake)
    })
    try {
      return await Promise.race([evaluate(w, code, STEP_SCRIPT_TIMEOUT_MS).then((value) => ({ value })), moved])
    } catch (e) {
      if (e instanceof Error && /navigated or closed|context was destroyed|Cannot find (?:default )?(?:execution )?context/i.test(e.message)) return 'moved'
      throw e
    } finally {
      w.waiters.delete(wake)
    }
  }

  /** Waits until `ok`, or throws: TimedOut, Stopped, AppGone, or AtBox when the app stands still at a box. */
  const until = async (ok: () => boolean, ms: number): Promise<void> => {
    const end = Date.now() + ms
    while (!ok()) {
      if (limit.signal.aborted) throw new Stopped()
      if (exit) throw new AppGone('the app has closed')
      const box = openBox()
      if (box?.blocks) throw new AtBox(atBox(box))
      if (Date.now() > end) throw new TimedOut('no answer')
      await sleep(50, limit.signal)
    }
  }

  /** Waits for the window in use to finish loading; one that is still empty gets a moment to be given its page. */
  const waitForLoad = async (ms: number): Promise<void> => {
    await until(() => !newest() || !!newest()!.url, Math.min(ms, 3000)).catch(ignoreSlow)
    await until(() => !openWindows().some((w) => w.loading || w.coming), ms).catch(ignoreSlow)
    await until(() => !openWindows().some((w) => isHidden(w) && Date.now() - w.openedAt < SHOW_MS), SHOW_MS).catch(ignoreSlow)
  }
  const newest = (): Win | undefined => openWindows().findLast((w) => !isHidden(w)) ?? openWindows().at(-1)

  const ignoreSlow = (e: unknown): void => {
    if (!(e instanceof TimedOut)) throw e
  }
  /** For a wait where a box is told about afterwards anyway. */
  const ignoreBox = (e: unknown): void => {
    if (!(e instanceof AtBox)) ignoreSlow(e)
  }

  /** The app's main process doesn't answer any more, so it can't be asked to close either. */
  let mainStuck = false
  /** Why nothing answered: a box, the whole app, or only the window (the report then says so too), for which `why` is the reason. */
  const whyStuck = async (why = ENDLESS): Promise<string> => {
    const box = openBox()
    if (box?.blocks) return atBox(box)
    const alive = await bounded(conn!.send('Browser.getVersion'), 1500, limit.signal).then(
      () => true,
      (e: unknown) => {
        if (e instanceof Stopped) throw e
        return false
      }
    )
    if (!alive) mainStuck = true
    report.crashed ??= `${alive ? why : MAIN_STUCK}.`
    return alive ? why : MAIN_STUCK
  }

  const runStep = async (a: PageAction, result: PageStepResult, w: Win): Promise<{ ok: boolean; error?: string; notes?: string[] }> => {
    if (a.do === 'wait') {
      await sleep((a.seconds ?? 1) * 1000, limit.signal)
      if (limit.signal.aborted) throw new Stopped()
      return { ok: true }
    }
    if (a.do === 'reload') {
      const before = w.navigations
      await bounded(conn!.send('Page.reload', {}, w.sessionId), STEP_SCRIPT_TIMEOUT_MS, limit.signal)
      try {
        await until(() => !w.open || (w.navigations > before && !w.loading), LOAD_TIMEOUT_MS)
      } catch (e) {
        ignoreSlow(e)
        return { ok: false, error: `the window took more than ${LOAD_TIMEOUT_MS / 1000} seconds to load again` }
      }
      return { ok: true }
    }
    let req: { source: 'control' | 'css' | 'focus'; index: number }
    if (a.do === 'press' && !a.target) req = { source: 'focus', index: 0 }
    else {
      const found = await inWindow(w, `(${PAGE_COLLECT_SCRIPT})(${JSON.stringify(a.target ?? '')})`)
      if (found === 'moved') return { ok: false, error: 'the window moved to another page before this step could run' }
      const choice = resolveTarget(a.target ?? '', readCollected(found.value))
      if ('error' in choice) return { ok: false, error: choice.error }
      result.what = choice.what
      req = { source: choice.source, index: choice.index }
    }
    const done = await inWindow(w, `(${PAGE_ACT_SCRIPT})(${JSON.stringify({ ...req, action: a })})`)
    return done === 'moved' ? { ok: true } : readOutcome(done.value)
  }

  /** Reads what the window in use shows into the report. False when it can't be read. */
  const snapshot = async (): Promise<boolean> => {
    let w: Win
    try {
      const box = openBox()
      if (box?.blocks) throw new AtBox(atBox(box))
      w = await pick()
      Object.assign(report, readSnapshot(await evaluate(w, PAGE_SNAPSHOT_SCRIPT, SNAPSHOT_TIMEOUT_MS)))
    } catch (e) {
      if (e instanceof Stopped || e instanceof AppGone) throw e
      if (e instanceof AtBox) addNote(`What the app shows could not be read: ${e.message}.`)
      else if (e instanceof WindowGone) {
        // An app that ends with its last window needs a moment for that.
        if (!openWindows().length) await until(() => false, LAST_WINDOW_MS).catch(ignoreBox)
        Object.assign(report, { title: '', text: '', controls: [], visuals: 0, window: 0 })
        const box = openBox()
        if (box?.blocks) addNote(`The app has no open window any more: ${atBox(box)}.`)
        else addNote(openWindows().length ? `${e.message}.` : 'The app has no open window any more, but it was still running in the background.')
      } else report.crashed ??= `${e instanceof TimedOut ? await whyStuck() : `reading the window failed: ${(e as Error).message}`}.`
      return false
    }
    w.title = report.title
    report.url = w.url
    report.window = numberOf(w)
    if (w.status) report.status = w.status
    if (isHidden(w)) addNote(`Window ${numberOf(w)} is hidden: the app has not shown it on the screen, so the user of the app can't see what was read in it.`)
    return true
  }

  const screenshot = async (): Promise<void> => {
    if (report.loadError || report.crashed) return void (report.screenshotProblem = 'the app did not work well enough to take a picture')
    if (openBox()?.blocks) return void (report.screenshotProblem = 'the app was waiting at a box')
    try {
      const w = await pick()
      const size = (await evaluate(w, '[innerWidth, innerHeight, scrollX, scrollY]', SNAPSHOT_TIMEOUT_MS)) as unknown[]
      const [width, height, x, y] = (Array.isArray(size) ? size : []).map(Number)
      if (!(width > 0 && height > 0 && width < 20_000 && height < 20_000 && x >= 0 && y >= 0)) return void (report.screenshotProblem = 'the window had nothing to capture')
      const scale = Math.min(1, SCREENSHOT_MAX_SIDE / Math.max(width, height))
      // Only a window that is too big is scaled by the app itself: that lays it out again for a moment.
      const clip = scale < 1 ? { clip: { x, y, width, height, scale } } : {}
      let bytes = Buffer.alloc(0)
      for (const format of [{ format: 'png' }, { format: 'jpeg', quality: 85 }]) {
        const r = await bounded(conn!.send('Page.captureScreenshot', { ...format, ...clip }, w.sessionId), SNAPSHOT_TIMEOUT_MS, limit.signal)
        bytes = Buffer.from(typeof r.data === 'string' ? r.data : '', 'base64')
        if (bytes.length <= MAX_IMAGE_INPUT_BYTES) break
      }
      // Loaded only here: it needs this program's Electron.
      const decoder = opts.decoder ?? (await import('./nativeImages')).nativeDecoder
      // Checked like a picture from anywhere and written anew, so nothing the app put in the file goes on.
      report.screenshot = await bounded(processImage(bytes, decoder, { maxSide: SCREENSHOT_MAX_SIDE }), 10_000, limit.signal)
    } catch (e) {
      if (e instanceof Stopped) throw e
      report.screenshotProblem = e instanceof TimedOut ? 'the capture took too long' : 'the capture failed'
    }
  }

  // ---- The parts of a check ----

  /** Null when it was started, else why not. */
  const start = async (): Promise<string | null> => {
    const [program, entry] = opts.forTests?.anyProgram ? [target.program, target.entry] : await Promise.all([realInside(target.root, target.program), realInside(target.root, target.entry)])
    if (!program || !entry) return "the app's program is not inside the project's own folder any more, so it was not started."
    if (target.onlyOneCopy && target.movesData) {
      // Both would use the owner's real data folder: ours would close at once, and wake up the one that is open.
      const running = await listProcesses()
      if (running?.some((p) => sameProgram(p.program, program) && !/ --type=/.test(p.command))) {
        return 'this app is already open, and it only allows one copy of itself. It was not touched. Close it, then the app can be tried out.'
      }
    }
    const temp = await fs.realpath(tmpdir())
    await sweepCheckFolders(temp)
    const id = randomBytes(16).toString('hex')
    const folder = join(temp, FOLDER_PREFIX + id)
    await fs.mkdir(folder, { mode: 0o700 })
    base = folder
    const data = join(folder, 'data')
    await fs.mkdir(data)
    const hook = join(folder, 'watch.cjs')
    const links = join(folder, 'links.cjs')
    await fs.writeFile(links, linkScript(token))
    await fs.writeFile(hook, hookScript(token, links))
    if (process.platform === 'win32') guard = await startGuard(limit.signal)
    if (limit.signal.aborted) throw new Stopped()

    const mark = process.platform === 'linux' ? `RULZ_APP_CHECK=${id}` : undefined
    const args = [
      ...(opts.forTests?.args ?? []),
      '--remote-debugging-pipe',
      `--user-data-dir=${data}`,
      '--mute-audio',
      // A window behind this program's own must go on drawing, or steps and pictures would wait for good.
      '--disable-features=CalculateNativeWinOcclusion',
      '--disable-backgrounding-occluded-windows',
      '--disable-renderer-backgrounding',
      '-r',
      hook,
      entry
    ]
    let app: ChildProcess
    const startedAt = Date.now()
    try {
      // Not windowsHide: that would hide the app's first window too.
      app = spawn(program, args, { cwd: entry, env: { ...desktopEnv(), ...(mark ? { RULZ_APP_CHECK: id } : {}) }, stdio: ['ignore', 'ignore', 'pipe', 'pipe', 'pipe'] })
    } catch (e) {
      return `the app could not be started (${plainText((e as Error).message, 200)}).`
    }
    child = app
    tracker = new Tracker(`--user-data-dir=${data}`, mark, program, { pid: app.pid ?? -1, started: startedAt })
    const ending = (why: string | null): void => {
      if (app.pid) tracker?.ended(app.pid, Date.now())
      exit ??= { code: app.exitCode, signal: app.signalCode }
      if (why) startProblem = why
      conn?.close(new AppGone('the app has closed'))
      for (const w of windows) w.open = false
    }
    app.on('error', (e) => app.pid === undefined && ending(e.message))
    app.on('exit', () => ending(null))
    readLines(app.stderr!, onMainLine)
    conn = new Connection(app.stdio[3] as Writable, app.stdio[4] as Readable, onEvent, () => giveUp('the app sent far more than a check can read, so the check was ended.'))
    childPids.addApp(app.pid, program)
    if (guard && app.pid && !(await guard.add(app.pid))) {
      await guard.end()
      guard = null
    }
    tracker.watch(guard ? null : process.platform === 'win32' ? 1500 : 300)
    conn.send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: true, flatten: true, filter: [{ type: 'page' }] }).catch(() => undefined)
    return null
  }
  let startProblem: string | undefined

  const exitText = (): string => {
    const code = exit?.code
    return exit?.signal ? `signal ${exit.signal}` : `code ${code !== null && code !== undefined && code > 255 ? `0x${code.toString(16).toUpperCase()}` : code}`
  }

  /** The first window is there and has loaded. False: the report says why not. */
  const openFirst = async (): Promise<boolean> => {
    try {
      // An app whose main process failed is not waited for that long: usually it stays open with nothing to show.
      await until(() => openWindows().length > 0 || (!!mainFailure && Date.now() - mainFailure.at > FAILED_START_MS), START_TIMEOUT_MS)
      if (!openWindows().length) {
        report.loadError = `the app showed no window, because its main process failed: ${plainText(mainFailure?.text, 300)}`
        return false
      }
    } catch (e) {
      if (e instanceof Stopped) throw e
      if (e instanceof AtBox) report.loadError = `the app showed no window: ${e.message}.`
      else if (e instanceof AppGone) {
        if (startProblem) report.loadError = `the app could not be started (${plainText(startProblem, 200)}).`
        else if (target.onlyOneCopy && exit?.code === 0) report.loadError = 'the app closed again before it showed a window. It only allows one copy of itself, so it is probably open already. Close it, then the app can be tried out.'
        else report.loadError = `the app closed by itself before it showed a window (${exitText()}).`
      } else report.loadError = `the app started, but it showed no window within ${START_TIMEOUT_MS / 1000} seconds.`
      return false
    }
    const end = Date.now() + LOAD_TIMEOUT_MS
    for (;;) {
      const w = newest()
      if (exit) throw new AppGone('the app has closed')
      if (w?.loadError) {
        report.loadError = w.loadError
        report.url = w.url
        return false
      }
      if (w) {
        const left = end - Date.now()
        if (left <= 0) {
          report.crashed ??= `${SLOW}.`
          return false
        }
        try {
          // At least a second: running out of time here means that the window doesn't answer, not that it loads slowly.
          const state = await evaluate(w, 'document.readyState + " " + location.href.slice(0, 20)', Math.max(left, 1000))
          if (typeof state === 'string' && state.startsWith('complete ') && !w.loading) {
            if (state.includes('chrome-error:')) {
              // It failed before this check could look; the main process saw why.
              await until(() => (w.url ? loadFailures.has(w.url) : loadFailures.size > 0), 1000).catch(ignoreSlow)
              // No address: an older version of Electron, which doesn't say what is on its way to a window without a page.
              w.url ||= [...loadFailures.keys()].at(-1) ?? ''
              w.loadError ??= `${loadFailures.get(w.url) ?? 'the address could not be opened'}${w.url ? ` (${w.url})` : ''}`
              continue
            }
            // A window whose page isn't there yet shows an empty one, which has "loaded" too. While the page is on its way
            // that is waited for; else the window gets a moment, because some are meant to stay empty.
            const coming = w.coming ?? (w.url !== '' && w.url !== 'about:blank')
            if (!state.endsWith(' about:blank') || (!coming && left < LOAD_TIMEOUT_MS - 3000)) return true
          }
        } catch (e) {
          if (e instanceof Stopped || e instanceof AppGone) throw e
          if (e instanceof AtBox) {
            report.crashed ??= `${e.message}.`
            return false
          }
          if (e instanceof TimedOut) {
            // A window that never had a page can't answer.
            report.crashed ??= `${await whyStuck(w.navigations || w.url ? ENDLESS : w.coming ? SLOW : NO_PAGE)}.`
            return false
          }
          // It moved to another page or closed: look again.
          if (w.crashed) return false
        }
      }
      if (Date.now() > end) {
        report.loadError = 'the app closed its window again while it was starting.'
        return false
      }
      await sleep(100, limit.signal)
      if (limit.signal.aborted) throw new Stopped()
    }
  }

  const runSteps = async (steps: PageStepResult[]): Promise<void> => {
    for (let i = 0; i < steps.length; i++) {
      const result = steps[i]
      const a = result.action
      currentStep = i + 1
      stepProblem = undefined
      stepNotes.length = 0
      const windowsBefore = openWindows()
      let w: Win | undefined
      let navBefore = 0
      let outcome: { ok: boolean; error?: string; notes?: string[] }
      try {
        if (exit) throw new AppGone('the app had closed')
        const box = openBox()
        if (box) throw new AtBox(atBox(box))
        w = await pick()
        navBefore = w.navigations
        outcome = await runStep(a, result, w).catch((e: unknown) => {
          // Closing the window or the app, or opening a box, is what some buttons are for. The answer that the click was
          // done then never comes.
          if ((e instanceof WindowGone || e instanceof AppGone || e instanceof AtBox) && (a.do === 'click' || a.do === 'press')) return { ok: true }
          throw e
        })
        await sleep(SETTLE_MS, limit.signal)
        // A box, or the app closing now, is told below; the step itself was done.
        if (!exit && !openBox()) await waitForLoad(NAVIGATION_TIMEOUT_MS).catch(ignoreGone)
        if (limit.signal.aborted) throw new Stopped()
      } catch (e) {
        if (e instanceof Stopped) throw e
        const error = e instanceof TimedOut ? await whyStuck() : e instanceof AtBox || e instanceof AppGone || e instanceof WindowGone ? e.message : (report.crashed ?? `the step's script failed in the window: ${(e as Error).message}`)
        outcome = { ok: false, error }
      }
      if (outcome.ok && stepProblem) outcome = { ok: false, error: stepProblem }
      if (exit && exit.code !== 0) report.crashed ??= `the app stopped unexpectedly (${exitText()}).`
      const after = openWindows()
      const fresh = after.filter((x) => !windowsBefore.includes(x))
      const closed = windowsBefore.filter((x) => !after.includes(x) && !isDevTools(x))
      if (fresh.length && !exit) await refreshTitles().catch(ignoreGone)
      const notes = [...(outcome.notes ?? []), ...stepNotes]
      if (w && appWindows().length > 1) notes.unshift(`in ${nameOf(w)}`)
      if (w && w.navigations > navBefore && a.do !== 'reload') notes.push(`the window moved to ${w.url}`)
      for (const x of fresh) notes.push(`the app opened ${nameOf(x)}${isHidden(x) ? ', which is hidden' : ''}`)
      if (exit) notes.push('the app closed')
      else for (const x of closed) notes.push(`${nameOf(x)} closed`)
      if (notes.length) result.notes = notes.slice(0, 15)
      if (!outcome.ok) {
        result.status = 'failed'
        result.error = outcome.error ?? 'unknown problem'
        break
      }
      result.status = 'done'
      if (report.crashed) break
    }
  }

  const ignoreGone = (e: unknown): void => {
    if (e instanceof Stopped) throw e
  }

  const work = async (): Promise<void> => {
    const problem = await start()
    if (problem) return void (report.loadError = problem)
    if (!(await openFirst())) return
    loaded = true
    await sleep(waitMs, limit.signal)
    if (limit.signal.aborted) throw new Stopped()
    await waitForLoad(NAVIGATION_TIMEOUT_MS).catch(ignoreBox)
    if (!(await snapshot()) && (report.crashed || openBox()?.blocks)) {
      if (!report.crashed) report.crashed = `${atBox(openBox()!)}.`
      return
    }
    if (report.steps) {
      const before = report.text
      report.beforeSteps = true
      await runSteps(report.steps)
      if (exit && !report.crashed) throw new AppGone('the app has closed')
      if (!report.crashed && (await snapshot())) {
        delete report.beforeSteps
        report.changes = textChanges(before, report.text)
      }
    }
    if (opts.screenshot && !exit) await screenshot()
  }

  const limitReached = (): void => {
    const why = `the check took more than ${limitMs / 1000} seconds, so it was ended`
    const running = currentStep > 0 ? report.steps?.[currentStep - 1] : undefined
    if (running && running.status === 'not run') {
      running.status = 'failed'
      running.error = why
    } else report.crashed ??= `${why}${loaded ? '' : ' (the app had not finished starting)'}.`
  }

  /** Closes the app, kindly when there is no hurry, then ends whatever is left of it, and deletes its folder. */
  const end = async (kindly: boolean): Promise<void> => {
    closing = true
    if (child?.pid && kindly && !exit && !mainStuck && !openBox()?.blocks) {
      conn?.send('Browser.close').catch(() => undefined)
      for (const until = Date.now() + CLOSE_MS; !exit && Date.now() < until && !stopped(); ) await sleep(50)
      if (!exit && !stopped()) addNoteAtEnd(`The app did not close within ${CLOSE_MS / 1000} seconds when asked (it may keep running in the background), so it was ended.`)
    }
    if (child && !exit) child.kill('SIGKILL')
    await guard?.end()
    let clean: boolean | null = true
    if (tracker && child?.pid) {
      await tracker.endWatch()
      clean = await tracker.endAll(!!guard)
      if (clean !== false && !exit) await sleep(200)
      if (clean === true || (clean === null && exit)) tracker.forget()
      if (clean === true || exit) childPids.remove(child.pid)
    }
    conn?.close(new AppGone('the check is over'))
    for (const s of child?.stdio ?? []) s?.destroy()
    if (clean === false) report.leftRunning = 'Something the app started could not be ended and may still be running. It is tried again when this program starts the next time.'
    else if (clean === null) report.leftRunning = "The app was ended, but this computer didn't say whether something it started is still running."
    if (base && !(await removeCheckFolder(base))) addNoteAtEnd(`The app's temporary folder could not be deleted yet (${base}). A later check deletes it.`)
  }
  const addNoteAtEnd = (text: string): void => void report.notes.push(text)

  let kindly = false
  try {
    limitTimer = setTimeout(() => limit.abort(), limitMs)
    if (signal?.aborted) limit.abort()
    else signal?.addEventListener('abort', onStop, { once: true })
    if (limit.signal.aborted) throw new Stopped()
    await work()
    kindly = true
  } catch (e) {
    if (e instanceof AppGone) {
      const byStep = report.steps?.some((x) => x.status === 'done') && exit?.code === 0
      if (byStep) addNote('The app closed during the steps, so there is nothing left to show.')
      // The same words as after a step: which of the two hears of it first differs from run to run.
      else report.crashed ??= exit && exit.code !== 0 ? `the app stopped unexpectedly (${exitText()}).` : `the app closed by itself (${exitText()}).`
      Object.assign(report, { title: '', text: '', controls: [], visuals: 0, window: 0 })
    }
    else if (e instanceof AtBox) report.crashed ??= `${e.message}.`
    else if (!(e instanceof Stopped)) throw e
    else if (!stopped() && !report.crashed) limitReached()
  } finally {
    clearTimeout(limitTimer)
    if (conn && !exit && kindly && windows.length) await refreshTitles().catch(() => undefined)
    report.windows = appWindows().slice(0, MAX_WINDOWS).map((w) => ({ number: numberOf(w), title: w.title, url: w.url, open: w.open, ...(isHidden(w) ? { hidden: true as const } : {}) }))
    // Only the window in use is looked at while the app starts.
    for (const w of appWindows()) if (w.loadError && numberOf(w) !== report.window && !report.loadError && !report.crashed) addNote(`${nameOf(w)[0].toUpperCase()}${nameOf(w).slice(1)} did not load: ${w.loadError}.`)
    // One that never got its page looks like any other window that opened.
    for (const w of openWindows()) if (w.coming && !w.navigations && !report.loadError && !report.crashed) addNote(`${nameOf(w)[0].toUpperCase()}${nameOf(w).slice(1)} was still empty at the end: its page had not loaded yet.`)
    await end(kindly)
    signal?.removeEventListener('abort', onStop)
    report.mainOutput = output.trimEnd()
  }
  return report
}

/** Calls `onLine` for each line of `stream`; a line longer than any real one is cut, so it can't fill the memory. */
function readLines(stream: Readable, onLine: (line: string) => void): void {
  const decoder = new TextDecoder()
  const max = 16_384
  let rest = ''
  let skipping = false
  stream.on('data', (d: Buffer) => {
    const parts = (rest + decoder.decode(d, { stream: true })).split('\n')
    rest = parts.pop() ?? ''
    for (const p of parts) {
      if (!skipping) onLine(p.slice(0, max).replace(/\r$/, ''))
      skipping = false
    }
    if (rest.length > max) {
      if (!skipping) onLine(rest.slice(0, max))
      skipping = true
      rest = ''
    }
  })
  stream.on('error', () => undefined)
}
