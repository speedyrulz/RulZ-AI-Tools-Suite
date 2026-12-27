// "Run my app": works out how to start the project and runs it with its output in a panel.
import type { ChildProcess } from 'node:child_process'
import { existsSync, promises as fs } from 'node:fs'
import { join } from 'node:path'
import type { Readable } from 'node:stream'
import type { PageProblem, RunEvent, RunPreview, RunState } from '@shared/types'
import { childPids } from '../agent/childPids'
import { cleanOutput, lastChars, startShell, stopShell } from '../agent/commands'
import { classifyCommand, classifyStartCommand } from '../agent/safety'
import { wellFormed } from '../rulz/wellFormed'
import type { PointedPart, PreviewState } from './previewWindow'
import { PreviewError, projectPage, type PreviewTarget, UnsafePreviewError } from './previewPolicy'

/** A plain web page: shown in the preview (or the browser) rather than run. */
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
/** How much of an unfinished line is kept to look for the app's address. */
const MAX_URL_LINE = 2000
/** An address at the very end of the output may go on in the next piece: this long is waited for it. */
const URL_WAIT_MS = 500

/** The preview window as the runner uses it: PreviewWindow (previewWindow.ts), which needs Electron. */
export interface AppPreview {
  readonly isOpen: boolean
  state(): PreviewState
  open(target: PreviewTarget): Promise<void>
  reload(): Promise<void>
  close(): Promise<void>
  point(): Promise<PointedPart>
  cancelPoint(): void
}

export interface PreviewHooks {
  /** Makes the project's preview; `changed` must be called whenever its state changed. */
  make: (changed: () => void) => AppPreview
  openUrl: (url: string) => Promise<void>
}

/** What the preview was last asked to show: a page in the project, or the address of the app's server. */
type Shown = { kind: 'file'; page: string } | { kind: 'server'; url: string }

/** Kept short: every state goes to the window and the phone as a whole. */
const MAX_PAGE_PROBLEMS = 20
const MAX_PROBLEM_MESSAGE = 400
const MAX_PROBLEM_COUNT = 100
/** A page that logs without end is told about at most this often. */
const PREVIEW_TELL_MS = 400
const OPENED_INSTEAD = 'I could not open the preview window safely, so I opened the page in your web browser instead.'

/** Why the page is in the browser: the preview's own reason when it is about the page. */
const openedInstead = (e: unknown): string =>
  e instanceof PreviewError && !(e instanceof UnsafePreviewError) ? `${e.message} I opened it in your web browser instead.` : OPENED_INSTEAD

const shownProblem = (p: PageProblem): PageProblem => ({
  ...p,
  message: p.message.length > MAX_PROBLEM_MESSAGE ? wellFormed(`${p.message.slice(0, MAX_PROBLEM_MESSAGE - 1)}…`) : p.message,
  count: Math.min(p.count, MAX_PROBLEM_COUNT)
})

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
  /** One per project, made when it is first needed. */
  private preview: AppPreview | null = null
  private shown: Shown | null = null
  /** An open() is on its way: until its window is there the preview is neither open nor closed. */
  private opening = 0
  private instead: string | undefined
  /** The preview as the screens were last told of it, and when. */
  private told = { preview: 'null', open: false, at: 0 }
  private teller: ReturnType<typeof setTimeout> | null = null

  /** Without `hooks` there is no preview: a plain page opens in the browser. */
  constructor(
    private readonly root: string,
    private readonly emit: (e: RunEvent) => void,
    private readonly openFile: (abs: string) => Promise<void>,
    private readonly hooks?: PreviewHooks
  ) {}

  get(): RunState {
    // The kept output runs a little over the limit between cuts (see take below); what is shown never does.
    return { ...this.state, output: lastChars(this.state.output, MAX_OUTPUT), preview: this.previewState() }
  }

  private set(patch: Partial<RunState>): void {
    this.state = { ...this.state, ...patch }
    if (this.teller) clearTimeout(this.teller)
    this.teller = null
    const state = this.get()
    this.told = { preview: JSON.stringify(state.preview ?? null), open: !!state.preview?.open, at: Date.now() }
    this.emit({ type: 'state', projectPath: this.root, state })
  }

  // ---- The preview window ----

  private previewState(): RunPreview | undefined {
    const shown = this.shown
    if (!shown) return undefined
    const { kind } = shown
    const own = shown.kind === 'file' ? shown.page : shown.url
    const now = this.preview?.state()
    if (now?.open) {
      return {
        open: true,
        kind,
        page: now.page ?? own,
        ...(now.problem ? { problem: now.problem } : {}),
        problems: now.errors.slice(0, MAX_PAGE_PROBLEMS).map(shownProblem),
        ...(now.errors.length > MAX_PAGE_PROBLEMS ? { moreProblems: true } : {})
      }
    }
    if (this.opening && !this.instead) return undefined
    // A closed page keeps its line in the panel, as it has nothing else there; an app with a server has.
    if (kind === 'server' && !this.instead) return undefined
    // Opened in the browser since: that is the page the panel names, and the one "Open in browser" means.
    return { open: false, kind, page: (kind === 'file' && this.state.opened) || own, problems: [], ...(this.instead ? { instead: this.instead } : {}) }
  }

  private previewChanged(): void {
    const next = this.previewState()
    if (JSON.stringify(next ?? null) === this.told.preview) return
    const wait = this.told.at + PREVIEW_TELL_MS - Date.now()
    if (!!next?.open !== this.told.open || wait <= 0) this.set({})
    else this.teller ??= setTimeout(() => this.set({}), wait)
  }

  /** Shows it in the preview window. False when that could not be opened (or `cancelled` says it is not wanted any more). */
  private async show(target: Shown, cancelled: () => boolean): Promise<boolean> {
    this.shown = target
    this.instead = undefined
    this.opening++
    try {
      this.preview ??= this.hooks!.make(() => this.previewChanged())
      await this.preview.open(target.kind === 'file' ? { kind: 'file', rel: target.page } : { kind: 'server', url: target.url })
      return true
    } catch (e) {
      console.error('[preview]', e)
      // A page shown before is not the one asked for now: the panel would name one and open the other.
      await this.closePreview()
      if (cancelled()) return false
      try {
        if (target.kind === 'file') await this.openFile(join(this.root, target.page))
        else await this.hooks!.openUrl(target.url)
      } catch {
        this.shown = null
        this.set({})
        // The preview's own sentence says more: there is no such page, for example.
        throw e
      }
      this.instead = openedInstead(e)
      return false
    } finally {
      this.opening--
    }
  }

  /** "Preview": the running app's own address, in the preview window. */
  async openPreview(): Promise<RunState> {
    const child = this.child
    const { url } = this.state
    if (!child || !url || !this.hooks) throw new Error('Your app has no page to show yet. Run it first, and wait until it has started.')
    await this.show({ kind: 'server', url }, () => this.child !== child)
    this.set({})
    return this.get()
  }

  /** "Open in browser" for a plain page: the one the panel names, which may have moved on from the one "Run my app" opened. */
  async openInBrowser(): Promise<RunState> {
    if (this.shown?.kind !== 'file') throw new Error('Press Run my app first.')
    const page = this.previewState()?.page ?? this.shown.page
    let path = join(this.root, page)
    if (page !== this.shown.page) {
      // Where the page went by itself. Windows runs a program or a script it is handed, so only a web page of the project is.
      path = await projectPage(this.root, page).then(
        (p) => p.path,
        () => {
          throw new Error(`I can't open "${page}" in your browser: I only open web pages from your project folder there.`)
        }
      )
    }
    await this.openFile(path)
    this.set({ opened: page })
    return this.get()
  }

  /** "Point": the part of the page the owner clicks next. */
  async point(): Promise<PointedPart> {
    if (!this.preview?.isOpen) throw new Error('The preview is closed. Open your page again, then press Point.')
    return this.preview.point()
  }

  cancelPoint(): void {
    this.preview?.cancelPoint()
  }

  /**
   * The project's page to show the phone: the one in the preview, or the one it started with. A page can give itself any
   * address without leaving (a route of its own, or one that reads like another server's), so only a real web page counts.
   */
  async previewPage(): Promise<string | null> {
    if (this.shown?.kind !== 'file') return null
    const own = this.shown.page
    const now = this.previewState()?.page
    if (!now || now === own) return own
    return projectPage(this.root, now).then(() => now, () => own)
  }

  /** Closes the preview, also one that is still opening. Never fails, and takes about a second at most. */
  async closePreview(): Promise<void> {
    await this.preview?.close().catch(() => undefined)
  }

  /** A task changed files: a page of the project in the preview is loaded again, where it is. */
  async filesChanged(): Promise<void> {
    if (this.shown?.kind === 'file' && this.preview?.isOpen) await this.preview.reload().catch(() => undefined)
  }

  // ---- Starting and stopping ----

  /** `byOwner`: the owner typed the saved command (the AI didn't write it). `inPreview`: a plain page opens in the preview window. */
  start(saved: string | null, byOwner = false, inPreview = false): Promise<RunState> {
    if (this.child) return Promise.resolve(this.get())
    // A second start while the first is still working out its command joins it instead of spawning another app.
    // One that Stop cancelled is waited out first: Run, Stop, Run again must still start the app.
    if (this.starting?.cancelled) return this.starting.promise.catch(() => undefined).then(() => this.start(saved, byOwner, inPreview))
    if (this.starting) return this.starting.promise
    const token: StartToken = { cancelled: false, promise: Promise.resolve(this.get()) }
    token.promise = this.doStart(saved, byOwner, inPreview, token).finally(() => {
      if (this.starting === token) this.starting = null
    })
    this.starting = token
    return token.promise
  }

  private async doStart(saved: string | null, byOwner: boolean, inPreview: boolean, token: StartToken): Promise<RunState> {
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
      const state = { command, source, running: false, output: '', exitCode: undefined, url: undefined, unknown: false } as const
      if (inPreview && this.hooks) {
        // Told before: the panel follows the page while it loads.
        this.set({ ...state, opened: undefined })
        const shown = await this.show({ kind: 'file', page }, () => token.cancelled)
        // Opened in the browser instead, unless Stop came first.
        this.set(shown || token.cancelled ? {} : { opened: page })
        return this.get()
      }
      await this.openFile(join(this.root, page))
      if (token.cancelled) return this.get()
      // "Open in browser" in the panel opens this page, too.
      this.shown = { kind: 'file', page }
      this.instead = undefined
      this.set({ ...state, opened: page })
      return this.get()
    }
    // A page shown before is not this app.
    await this.closePreview()
    if (token.cancelled) return this.get()
    this.shown = null
    this.instead = undefined
    this.set({ command, source, running: true, output: '', exitCode: undefined, url: undefined, opened: undefined, unknown: false, stoppedByOwner: false })
    // Waits for a program with a window or one started by Start-Process, so it shows as running and Stop closes it.
    this.childStartedAt = Date.now()
    const child = startShell(command, this.root, { waitForStarted: true })
    this.child = child
    childPids.add(child.pid)
    // One decoder per stream: a character split across two chunks of one stream must not take bytes from the other.
    const take = (stream: Readable | null): void => {
      const decoder = new TextDecoder()
      let line = ''
      let found: string | undefined
      let wait: ReturnType<typeof setTimeout> | undefined
      const tell = (): void => {
        clearTimeout(wait)
        if (found && !this.state.url && this.child === child) this.set({ url: found })
      }
      /** An address can come in two pieces, so the unfinished line before this piece is looked at with it. */
      const lookForUrl = (raw: string): void => {
        clearTimeout(wait)
        // A line that is written over (\r) has ended, too.
        const text = line + raw.replace(/\r/g, '\n')
        line = text.slice(text.lastIndexOf('\n') + 1).slice(-MAX_URL_LINE)
        const clean = cleanOutput(text)
        found = findLocalUrl(clean)
        const m = clean.match(LOCAL_URL)
        if (m && m.index! + m[0].length === clean.length) wait = setTimeout(tell, URL_WAIT_MS)
        else tell()
      }
      stream?.on('end', tell)
      stream?.on('data', (buf: Buffer): void => {
        const raw = decoder.decode(buf, { stream: true })
        const chunk = cleanOutput(raw)
        if (chunk) add(chunk)
        // After the output, so the state with the address has it. Also for a piece that is only a line's end.
        if (raw && !this.state.url) lookForUrl(raw)
      })
      const add = (chunk: string): void => {
        let output = this.state.output + chunk
        // Cut only once it is a quarter over: cutting copies it all, too much for every line of a chatty app.
        if (output.length > MAX_OUTPUT * 1.25) output = lastChars(output, MAX_OUTPUT)
        this.state.output = output
        this.emit({ type: 'output', projectPath: this.root, chunk })
      }
    }
    take(child.stdout)
    take(child.stderr)
    child.on('error', (e) => {
      this.state.output += `\n${e.message}`
    })
    child.on('close', (code) => {
      childPids.remove(child.pid)
      if (this.child === child) this.child = null
      this.set({ running: false, exitCode: code })
      // There is nothing left for it to show.
      if (this.shown?.kind === 'server') void this.closePreview()
    })
    return this.get()
  }

  /** Stops the app and closes its preview: whatever needs the project's files to itself calls this. */
  async stop(): Promise<RunState> {
    if (this.starting) this.starting.cancelled = true
    // Before the start is waited for: a page that is still loading would hold it up.
    const closed = this.closePreview()
    try {
      await this.stopApp()
    } finally {
      await closed
    }
    return this.get()
  }

  private async stopApp(): Promise<void> {
    // A start still working out its command (cancelled above): wait until it has given up.
    if (this.starting) await this.starting.promise.catch(() => undefined)
    const child = this.child
    if (child) {
      this.state.stoppedByOwner = true
      await stopShell(child, this.childStartedAt)
      // Letting go of an exited shell's output ends it a moment later: wait, so the state returned is right.
      for (let i = 0; i < 20 && this.child === child && (child.exitCode !== null || child.signalCode !== null); i++) await new Promise((r) => setTimeout(r, 50))
    }
  }

  forgetCommand(): void {
    this.set({ command: null, source: 'none', unknown: false })
  }
}
