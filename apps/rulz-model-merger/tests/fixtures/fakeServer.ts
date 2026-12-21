// Fakes for the own server on Windows: a hosted ComfyUI process, Windows' process facts and the files in the base
// folder. No process is started and no file is written.
import { EventEmitter } from 'node:events'
import type { ServerLaunch } from '../../src/main/server/launch'
import type { ServerFiles, ServerRecord } from '../../src/main/server/serverRecord'
import type { StopOptions, StopResult, StopStep, WinhostInfo } from '../../src/main/win/processHost'
import type { ProcessQuery, WinProcessInfo } from '../../src/main/win/processInfo'

export class FakeServerProcess extends EventEmitter {
  exited = false
  readonly stopCalls: StopOptions[] = []
  /** How stop() ends: the step that ends the process, or 'never' (not even taskkill confirms it gone). */
  stopEnds: Exclude<StopStep, 'already'> | 'never' = 'ctrl-c'
  /** Fake-timer time stop() takes before it answers. */
  stopTakesMs = 0
  private inf: WinhostInfo | null = null

  constructor(readonly launch: ServerLaunch) {
    super()
  }

  /** winhost's first line: the process ComfyUI runs as. */
  announce(realPid = 42): void {
    this.inf = { winhostPid: realPid + 1000, targetPid: realPid + 2000, realPid, launcher: true, memLimit: 0 }
    this.emit('info', this.inf)
  }

  say(text: string): void {
    this.emit('stdout', text)
  }

  sayErr(text: string): void {
    this.emit('stderr', text)
  }

  exit(code: number | null = 0): void {
    if (this.exited) return
    this.exited = true
    this.emit('exit', { code, signal: null })
  }

  info(): WinhostInfo | null {
    return this.inf
  }

  hasExited(): boolean {
    return this.exited
  }

  async stop(opts: StopOptions): Promise<StopResult> {
    this.stopCalls.push(opts)
    if (this.exited) return { exited: true, step: 'already' }
    if (this.stopTakesMs > 0) await new Promise((r) => setTimeout(r, this.stopTakesMs))
    if (this.stopEnds === 'never') return { exited: false, step: 'taskkill' }
    this.exit(0)
    return { exited: true, step: this.stopEnds }
  }
}

/** server.json files in memory, by base folder. */
export class MemServerFiles implements ServerFiles {
  readonly records = new Map<string, ServerRecord>()
  readonly prepared: Array<{ baseDir: string; yaml: string | null }> = []
  readonly removed: Array<{ baseDir: string; pid: number }> = []

  async prepare(baseDir: string, yaml: string | null): Promise<void> {
    this.prepared.push({ baseDir, yaml })
  }

  async readRecord(baseDir: string): Promise<ServerRecord | null> {
    return this.records.get(baseDir) ?? null
  }

  async writeRecord(baseDir: string, rec: ServerRecord): Promise<void> {
    this.records.set(baseDir, { ...rec })
  }

  async removeRecord(baseDir: string, pid: number): Promise<void> {
    const now = this.records.get(baseDir)
    if (now && now.pid === pid) {
      this.records.delete(baseDir)
      this.removed.push({ baseDir, pid })
    }
  }
}

/** Windows' process table as Get-CimInstance would report it. */
export class FakeProcessTable {
  readonly procs = new Map<number, WinProcessInfo>()
  /** When set, every query fails (PowerShell could not run). */
  broken: string | null = null
  readonly queries: number[] = []

  add(pid: number, creationDate: string, commandLine: string): void {
    this.procs.set(pid, { pid, creationDate, commandLine })
  }

  remove(pid: number): void {
    this.procs.delete(pid)
  }

  query = async (pid: number): Promise<ProcessQuery> => {
    this.queries.push(pid)
    if (this.broken) return { status: 'unknown', error: this.broken }
    const p = this.procs.get(pid)
    return p ? { status: 'found', info: { ...p } } : { status: 'none' }
  }
}

/** A Windows command line for a ComfyUI started by the app (quoted the way Windows shows it). */
export function comfyCommandLine(baseDir: string, port: number, main = 'C:\\ai\\ComfyUI\\main.py'): string {
  return `"C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe" "${main}" --base-directory "${baseDir}" --port ${port} --listen 127.0.0.1`
}
