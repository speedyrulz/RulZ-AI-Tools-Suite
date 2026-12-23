import { spawn, type ChildProcess } from 'node:child_process'

/** A PowerShell answer: its output lines, or null when the script failed. */
type Answer = string | null

export interface KeptOptions {
  /**
   * The PowerShell code that answers one question. The question arrives as JSON in the environment variable `variable`,
   * never in the code. Its output is a list of single-line strings; an error it throws is a failed answer.
   */
  body: string
  variable: string
  /** How long one answer may take before the PowerShell is given up (also the first, which includes its start). */
  timeoutMs?: number
  /** After this many answers a new PowerShell takes over, so one that slowly grows never stays for days. */
  maxAnswers?: number
  /** How long it stays after keep(false): a window covered for a moment does not cost a new start. */
  lingerMs?: number
  /** After three failures in a row it is not tried again for this long. */
  restMs?: number
  /** Tests give their own. */
  start?: (script: string) => ChildProcess
  now?: () => number
}

const FAILURES = 3

/** Starts a PowerShell that reads its questions from stdin. */
function startPowerShell(script: string): ChildProcess {
  return spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', script], {
    // Not the launcher's own folder: a program keeps its working folder in use, and the launcher's setup replaces it.
    cwd: process.env.SystemRoot ?? 'C:\\Windows',
    stdio: ['pipe', 'pipe', 'ignore'],
    windowsHide: true
  })
}

/**
 * The script of the kept PowerShell: one question per line, answered between two lines that carry its number. It ends by
 * itself when stdin closes, so also when the launcher is killed. Everything goes out through one writer, in order.
 */
export function keptScript(body: string, variable: string): string {
  return (
    "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $ErrorActionPreference = 'Stop'; " +
    "while ($null -ne ($rulzLine = [Console]::In.ReadLine())) { $rulzId = ''; $rulzOut = $null; try { " +
    `$rulzId = [string]($rulzLine | ConvertFrom-Json).id; $env:${variable} = $rulzLine; ` +
    `$rulzOut = @(${body}); ` +
    "[Console]::Out.WriteLine('<<rulz ' + $rulzId); foreach ($rulzText in $rulzOut) { [Console]::Out.WriteLine([string]$rulzText) }; " +
    "[Console]::Out.WriteLine('rulz ' + $rulzId + ' ok>>') } catch { [Console]::Out.WriteLine('rulz ' + $rulzId + ' failed>>') } }"
  )
}

/** JSON in plain ASCII: PowerShell reads stdin in the console's code page, which would garble other letters. */
export function asciiJson(value: unknown): string {
  return JSON.stringify(value).replace(/[^\x20-\x7e]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`)
}

/** One PowerShell process and the question it is working on. */
interface Host {
  child: ChildProcess
  answers: number
  /** Ends the wait for the current answer; null while nothing is asked. */
  settle: ((ok: boolean, text: Answer) => void) | null
  buffer: string
  dead: boolean
}

/**
 * A PowerShell that stays open and answers one question after the other. Starting PowerShell costs about 0.25 s of
 * processor time and loading its CIM commands as much again, the question itself about 0.03 s (measured 2026-12-23), so
 * a look every 10 seconds is kept cheap this way. `ask` says 'unusable' whenever the kept one cannot answer: the caller
 * then runs a PowerShell of its own, as it would without this.
 */
export class KeptPowerShell {
  private host: Host | null = null
  private wanted = false
  private linger: ReturnType<typeof setTimeout> | null = null
  private failures = 0
  private restUntil = 0
  private nextId = 1
  private readonly script: string
  private readonly now: () => number

  constructor(private readonly o: KeptOptions) {
    this.script = keptScript(o.body, o.variable)
    this.now = o.now ?? (() => performance.now())
  }

  /** On: questions are answered by a kept PowerShell, started by the first one. Off: it ends after a short while. */
  keep(on: boolean): void {
    this.wanted = on
    if (this.linger) clearTimeout(this.linger)
    this.linger = null
    if (on || !this.host) return
    this.linger = setTimeout(() => {
      this.linger = null
      this.retire()
    }, this.o.lingerMs ?? 30_000)
    this.linger.unref?.()
  }

  /** Answers one question at a time (a second one meanwhile is 'unusable'). Never rejects. */
  async ask(question: Record<string, unknown>): Promise<{ text: string } | 'unusable'> {
    if (!this.wanted || this.now() < this.restUntil || this.host?.settle) return 'unusable'
    const host = this.host ?? this.open()
    const answer = host ? await this.askHost(host, question) : null
    if (answer === null) {
      if (++this.failures >= FAILURES) {
        this.failures = 0
        this.restUntil = this.now() + (this.o.restMs ?? 10 * 60_000)
        this.retire()
      }
      return 'unusable'
    }
    this.failures = 0
    if (host && ++host.answers >= (this.o.maxAnswers ?? 360) && this.host === host) this.retire()
    return { text: answer }
  }

  private open(): Host | null {
    let child: ChildProcess
    try {
      child = (this.o.start ?? startPowerShell)(this.script)
    } catch {
      return null
    }
    const host: Host = { child, answers: 0, settle: null, buffer: '', dead: false }
    const gone = (): void => {
      host.dead = true
      if (this.host === host) this.host = null
      host.settle?.(false, null)
    }
    child.on('error', gone)
    child.on('exit', gone)
    // A write to one that has just ended.
    child.stdin?.on('error', gone)
    child.stdout?.setEncoding('utf8')
    child.stdout?.on('data', (text: string) => {
      // Nothing is asked: whatever it says belongs to no question.
      if (!host.settle) return
      host.buffer += text
      host.settle(true, null)
    })
    // It never keeps the launcher from ending.
    child.unref()
    this.host = host
    return host
  }

  private askHost(host: Host, question: Record<string, unknown>): Promise<Answer> {
    return new Promise((resolve) => {
      const id = String(this.nextId++)
      const finish = (answer: Answer): void => {
        clearTimeout(timer)
        host.settle = null
        host.buffer = ''
        resolve(answer)
      }
      const timer = setTimeout(() => {
        // It hangs: ended, and the next question starts another.
        this.drop(host)
        finish(null)
      }, this.o.timeoutMs ?? 20_000)
      host.buffer = ''
      host.settle = (alive) => {
        if (!alive) return finish(null)
        const end = new RegExp(`^\\ufeff?rulz ${id} (ok|failed)>>\\r?\\n`, 'm').exec(host.buffer)
        if (!end) return
        if (end[1] === 'failed') return finish(null)
        const begin = new RegExp(`<<rulz ${id}\\r?\\n`).exec(host.buffer)
        finish(begin && begin.index < end.index ? host.buffer.slice(begin.index + begin[0].length, end.index).trim() : null)
      }
      host.child.stdin?.write(`${asciiJson({ ...question, id })}\n`)
    })
  }

  /** Closes its stdin: it ends by itself, after the answer it may be working on. */
  private retire(): void {
    const host = this.host
    if (!host) return
    this.host = null
    host.child.stdin?.end()
    // One that does not end is ended.
    const timer = setTimeout(() => {
      if (!host.dead) host.child.kill()
    }, (this.o.timeoutMs ?? 20_000) + 5000)
    timer.unref?.()
  }

  private drop(host: Host): void {
    if (this.host === host) this.host = null
    if (!host.dead) host.child.kill()
  }
}
