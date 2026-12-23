// "Run my app": works out how to start the project and runs it with its output in a panel.
import type { ChildProcess } from 'node:child_process'
import { existsSync, promises as fs } from 'node:fs'
import { join } from 'node:path'
import type { RunEvent, RunState } from '@shared/types'
import { childPids } from '../agent/childPids'
import { cleanOutput, lastChars, startShell, stopShell } from '../agent/commands'
import { classifyCommand, classifyStartCommand } from '../agent/safety'

/** A plain web page: opened in the browser rather than run. */
export const OPEN_PREFIX = 'open:'

/** Guesses the start command from the project's files. */
export async function detectRunCommand(root: string): Promise<string | null> {
  try {
    // PowerShell 5.1 writes UTF-8 files with a byte-order mark, which npm accepts but JSON.parse doesn't.
    const pkg = JSON.parse((await fs.readFile(join(root, 'package.json'), 'utf8')).replace(/^\uFEFF/, '')) as { scripts?: Record<string, string> }
    const script = pkg.scripts?.start ? 'npm start' : pkg.scripts?.dev ? 'npm run dev' : null
    if (script) return existsSync(join(root, 'node_modules')) ? script : `npm install; if ($LASTEXITCODE -eq 0) { ${script} }`
  } catch {
    // no package.json
  }
  for (const entry of ['main.py', 'app.py', 'gui.py', 'run.py']) {
    if (!existsSync(join(root, entry))) continue
    const venv = ['.venv', 'venv'].find((v) => existsSync(join(root, v, 'Scripts', 'python.exe')))
    return venv ? `& .\\${venv}\\Scripts\\python.exe ${entry}` : `python ${entry}`
  }
  for (const page of ['index.html', 'public/index.html', 'src/index.html']) {
    if (existsSync(join(root, page))) return `${OPEN_PREFIX}${page}`
  }
  return null
}

const LOCAL_URL = /https?:\/\/(?:localhost|127\.0\.0\.1|\[::1\]|0\.0\.0\.0):\d+[^\s'"<>)]*/i

export function findLocalUrl(text: string): string | undefined {
  const m = text.match(LOCAL_URL)
  return m ? m[0].replace('0.0.0.0', 'localhost').replace(/[.,;]+$/, '') : undefined
}

const MAX_OUTPUT = 100_000

/** A start that hasn't spawned yet: `cancelled` is set by stop(). */
interface StartToken {
  cancelled: boolean
  promise: Promise<RunState>
}

export class AppRunner {
  private child: ChildProcess | null = null
  private childStartedAt = 0
  private starting: StartToken | null = null
  private state: RunState = { running: false, command: null, source: 'none', output: '' }

  constructor(
    private readonly root: string,
    private readonly emit: (e: RunEvent) => void,
    private readonly openFile: (abs: string) => Promise<void>
  ) {}

  get(): RunState {
    // The kept output runs a little over the limit between cuts (see take below); what is shown never does.
    return { ...this.state, output: lastChars(this.state.output, MAX_OUTPUT) }
  }

  private set(patch: Partial<RunState>): void {
    this.state = { ...this.state, ...patch }
    this.emit({ type: 'state', projectPath: this.root, state: this.get() })
  }

  /** `byOwner`: the owner typed the saved command (the AI didn't write it). */
  start(saved: string | null, byOwner = false): Promise<RunState> {
    if (this.child) return Promise.resolve(this.get())
    // A second start while the first is still working out its command joins it instead of spawning another app.
    // One that Stop cancelled is waited out first: Run, Stop, Run again must still start the app.
    if (this.starting?.cancelled) return this.starting.promise.catch(() => undefined).then(() => this.start(saved, byOwner))
    if (this.starting) return this.starting.promise
    const token: StartToken = { cancelled: false, promise: Promise.resolve(this.get()) }
    token.promise = this.doStart(saved, byOwner, token).finally(() => {
      if (this.starting === token) this.starting = null
    })
    this.starting = token
    return token.promise
  }

  private async doStart(saved: string | null, byOwner: boolean, token: StartToken): Promise<RunState> {
    const detected = saved ? null : await detectRunCommand(this.root)
    // Stop (project switch, quit) came while the command was being worked out: nothing starts afterwards.
    if (token.cancelled) return this.get()
    const command = saved ?? detected
    const source = saved ? 'saved' : detected ? 'detected' : 'none'
    if (!command) {
      this.set({ command: null, source, running: false, unknown: true })
      return this.get()
    }
    // A saved command the AI wrote (its RUN: line, also one saved by an older version) gets the same
    // check as when it is saved; one the owner typed is only refused like any command would be.
    // Other risks run: the owner clicked Run. `open:` only ever opens a web page in the project.
    const verdict = byOwner && !command.startsWith(OPEN_PREFIX) ? classifyCommand(command, this.root) : classifyStartCommand(command, this.root)
    if (verdict.verdict === 'refuse') {
      // Shown like a command that isn't known, so the owner can type the right one or ask the AI again.
      this.set({ command: null, source: 'none', running: false, unknown: true })
      const shown = command.length > 120 ? `${command.slice(0, 117)}…` : command
      throw new Error(
        `I didn't start your app, because its start command (${shown}) isn't safe to run. ${verdict.reason} ` +
          'Type the right command, or ask the AI to work it out again.'
      )
    }
    if (command.startsWith(OPEN_PREFIX)) {
      const page = command.slice(OPEN_PREFIX.length)
      await this.openFile(join(this.root, page))
      if (token.cancelled) return this.get()
      this.set({ command, source, running: false, opened: page, output: '', exitCode: undefined, url: undefined, unknown: false })
      return this.get()
    }
    this.set({ command, source, running: true, output: '', exitCode: undefined, url: undefined, opened: undefined, unknown: false, stoppedByOwner: false })
    // Waits for a program with a window or one started by Start-Process, so it shows as running and Stop closes it.
    this.childStartedAt = Date.now()
    const child = startShell(command, this.root, { waitForStarted: true })
    this.child = child
    childPids.add(child.pid)
    // One decoder per stream: a character split across two chunks of one stream must not take bytes from the other.
    const take = (): ((buf: Buffer) => void) => {
      const decoder = new TextDecoder()
      return (buf: Buffer): void => {
        const chunk = cleanOutput(decoder.decode(buf, { stream: true }))
        if (!chunk) return
        let output = this.state.output + chunk
        // Cut only once it is a quarter over: cutting copies it all, too much for every line of a chatty app.
        if (output.length > MAX_OUTPUT * 1.25) output = lastChars(output, MAX_OUTPUT)
        this.state.output = output
        this.emit({ type: 'output', projectPath: this.root, chunk })
        if (!this.state.url) {
          const url = findLocalUrl(chunk)
          if (url) this.set({ url })
        }
      }
    }
    child.stdout?.on('data', take())
    child.stderr?.on('data', take())
    child.on('error', (e) => {
      this.state.output += `\n${e.message}`
    })
    child.on('close', (code) => {
      childPids.remove(child.pid)
      if (this.child === child) this.child = null
      this.set({ running: false, exitCode: code })
    })
    return this.get()
  }

  async stop(): Promise<RunState> {
    if (this.starting) {
      // A start still working out its command: cancel it, and wait until it has given up.
      this.starting.cancelled = true
      await this.starting.promise.catch(() => undefined)
    }
    const child = this.child
    if (child) {
      this.state.stoppedByOwner = true
      await stopShell(child, this.childStartedAt)
      // Letting go of an exited shell's output ends it a moment later: wait, so the state returned is right.
      for (let i = 0; i < 20 && this.child === child && (child.exitCode !== null || child.signalCode !== null); i++) await new Promise((r) => setTimeout(r, 50))
    }
    return this.get()
  }

  forgetCommand(): void {
    this.set({ command: null, source: 'none', unknown: false })
  }
}
