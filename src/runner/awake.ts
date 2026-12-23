import { spawn } from 'node:child_process'
import { mkdirSync } from 'node:fs'
import { join } from 'node:path'
import { readFlowSettings } from '@shared/flow/settings'
import type { ActItem, ActOutcome } from '@shared/running'
import { readJson } from './files'
import { findRoot, type Proc } from './processes'

// Keeps Windows from going to sleep by itself while a workflow works (docs/workflow-runner.md, "Keeping the PC awake").
// A hidden PowerShell asks for it with SetThreadExecutionState and then waits on its input; when the input ends it takes
// the request back and ends. The runner holds the input open, so the request also ends with the runner, however that
// ends. Closing the lid or pressing the sleep button still puts the PC to sleep: Windows only stops doing it by itself.

export interface KeepAwake {
  /** Keeps the PC awake (true, when the setting says so) or lets it sleep again (false). Never throws. */
  set(on: boolean): void
  /** Lets go, and resolves once the helper is gone or was ended. */
  close(): Promise<void>
}

/** A started helper. */
export interface Helper {
  /** Null when it could not be started. */
  pid: number | null
  /** It started between these two times. */
  startedAt: number
  startedBy: number
  /** Its program file. */
  program: string
  /** Resolves when it has ended. */
  exited: Promise<void>
  /** Ends its input: it takes the request back and ends. */
  closeInput(): void
}

export interface WakerDeps {
  /** The `keepAwake` setting, read again every time the PC is to be kept awake. */
  setting(): boolean
  /** Starts a helper. May throw. */
  start(): Helper
  list(marks: string[]): Promise<Proc[] | null>
  act(items: ActItem[]): Promise<ActOutcome[] | null>
  sleep(ms: number): Promise<void>
  log(line: string): void
}

/** How long a helper may take to end once its input is closed, before it is ended. */
export const LET_GO_MS = 5000

const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export class Waker implements KeepAwake {
  private helper: Helper | null = null
  private readonly ending = new Set<Promise<void>>()

  constructor(private readonly d: WakerDeps) {}

  /** A helper is held now. */
  get holding(): boolean {
    return this.helper !== null
  }

  set(on: boolean): void {
    let want = false
    if (on) {
      try {
        want = this.d.setting()
      } catch {
        // (the default)
        want = true
      }
    }
    if (want && !this.helper) this.hold()
    else if (!want && this.helper) this.letGo()
  }

  private hold(): void {
    let h: Helper
    try {
      h = this.d.start()
    } catch (e) {
      this.d.log(`The PC cannot be kept awake: ${message(e)}`)
      return
    }
    if (h.pid === null) {
      this.d.log('The PC cannot be kept awake: its helper did not start.')
      return
    }
    this.helper = h
    void h.exited.then(() => {
      if (this.helper !== h) return
      // (it is started again at the next change of the status)
      this.helper = null
      this.d.log('The helper that keeps the PC awake ended by itself.')
    })
  }

  private letGo(): void {
    const h = this.helper!
    this.helper = null
    try {
      h.closeInput()
    } catch (e) {
      this.d.log(`The helper that keeps the PC awake: ${message(e)}`)
    }
    let gone = false
    const done: Promise<void> = Promise.race([h.exited.then(() => void (gone = true)), this.d.sleep(LET_GO_MS)])
      .then(() => (gone ? undefined : this.end(h)))
      .catch((e: unknown) => this.d.log(`The helper that keeps the PC awake: ${message(e)}`))
      .finally(() => void this.ending.delete(done))
    this.ending.add(done)
  }

  /** Ends a helper that is still there: by its id, start time and program together, never by its id alone. */
  private async end(h: Helper): Promise<void> {
    const all = await this.d.list([])
    const p = all && findRoot(all, { pid: h.pid!, startedAt: h.startedAt, startedBy: h.startedBy, program: h.program })
    if (!all) {
      this.d.log('The helper that keeps the PC awake did not end, and the programs cannot be listed.')
      return
    }
    // (gone meanwhile, or its id is another program's by now)
    if (!p) return
    if (!p.path || !p.created) {
      this.d.log(`The helper that keeps the PC awake did not end, and Windows does not say enough to end it (process ${p.pid}).`)
      return
    }
    const [o] = (await this.d.act([{ pid: p.pid, path: p.path, created: p.created, mode: 'kill' }])) ?? []
    if (o?.status !== 'done' && o?.status !== 'gone') this.d.log(`The helper that keeps the PC awake could not be ended (process ${p.pid}).`)
  }

  async close(): Promise<void> {
    this.set(false)
    await Promise.all([...this.ending])
  }
}

/** The `keepAwake` setting as the launcher saved it; on when it is missing or cannot be read. */
export function readKeepAwake(userData: string): boolean {
  try {
    return readFlowSettings(readJson(join(userData, 'flow', 'settings.json'), 1024 * 1024)).keepAwake
  } catch {
    return true
  }
}

/** ES_CONTINUOUS | ES_SYSTEM_REQUIRED, then ES_CONTINUOUS alone to take it back. */
export const AWAKE_SCRIPT = [
  "$ErrorActionPreference = 'Stop'",
  "$k = Add-Type -PassThru -Name Awake -Namespace RulzFlow -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint flags);'",
  '$null = $k::SetThreadExecutionState([uint32]2147483649)',
  '$null = [Console]::In.ReadToEnd()',
  '$null = $k::SetThreadExecutionState([uint32]2147483648)'
].join('\n')

/** Windows PowerShell of this PC. */
export function powershellPath(env: NodeJS.ProcessEnv = process.env): string {
  return join(env.SystemRoot ?? env.windir ?? 'C:\\Windows', 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe')
}

/** Starts the helper, hidden and without a console, in `cwd` (never the launcher's own folder: that would keep it from being replaced). */
export function startHelper(cwd: string): Helper {
  mkdirSync(cwd, { recursive: true })
  const program = powershellPath()
  const encoded = Buffer.from(AWAKE_SCRIPT, 'utf16le').toString('base64')
  const startedAt = Date.now()
  const child = spawn(program, ['-NoProfile', '-NonInteractive', '-EncodedCommand', encoded], {
    cwd,
    stdio: ['pipe', 'ignore', 'ignore'],
    windowsHide: true
  })
  const startedBy = Date.now()
  const exited = new Promise<void>((done) => {
    child.once('exit', () => done())
    child.once('error', () => done())
  })
  child.stdin?.on('error', () => undefined)
  return { pid: child.pid ?? null, startedAt, startedBy, program, exited, closeInput: () => void child.stdin?.end() }
}
