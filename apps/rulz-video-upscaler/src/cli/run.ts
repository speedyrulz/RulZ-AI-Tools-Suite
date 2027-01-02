// Carries out what was typed: one command, or the ones made of several.
import { basename } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import type { CommandArgs, CommandName, JobView, Only, ProjectView, StatusView } from '@shared/commands'
import { readArguments, type Asked } from './arguments'
import { Client } from './client'
import { CliError, EXIT, Interrupted, Lost, NotRunning, Refused, Unreachable } from './errors'
import { guide, helpFor, helpForAll } from './help'
import { Progress } from './progress'
import { answerLines, isOver, jobLine, jsonLine, plain, saidIn } from './text'

const LOOK_MS = 1000
/** A start that takes longer than this says what the app is doing. */
const HINT_MS = 3000

export interface RunDeps {
  cwd: string
  dataDir: string
  version: string
  /** How this program is called, for the guide. */
  program: string
  startApp: () => Promise<void>
  out: (text: string) => void
  err: (text: string) => void
  terminal: boolean
  columns: () => number
  /** Ctrl+C. */
  signal: AbortSignal
  lookMs?: number
  hintMs?: number
  startMs?: number
}

const STOPPED = 'The render was stopped. Finished parts are kept.'

/** They would only start the app to say that nothing runs. */
const WITHOUT_START: readonly CommandName[] = ['quit', 'release', 'stop']

const isRunning = (job: JobView | null): job is JobView => job !== null && !isOver(job)

class Runner {
  private readonly client: Client
  private readonly progress: Progress
  /** What goes on in the app when this program ends now: a render, or the start of one that has not begun yet. */
  private watching: 'render' | 'start' | null = null

  constructor(
    private readonly d: RunDeps,
    private readonly json: boolean
  ) {
    this.progress = new Progress({ write: d.err, terminal: d.terminal, columns: d.columns })
    this.client = new Client({ dataDir: d.dataDir, start: d.startApp, note: (text) => this.note(text), signal: d.signal, startMs: d.startMs })
  }

  async run(asked: Extract<Asked, { json: boolean }>): Promise<number> {
    try {
      if (asked.do === 'render') return await this.render(asked)
      if (asked.do === 'wait') return this.finished(await this.wait(null))
      return await this.command(asked.cmd, asked.args, asked.wait)
    } catch (e) {
      return this.failed(e)
    }
  }

  note(text: string): void {
    this.progress.clear()
    this.d.err(`${plain(text)}\n`)
  }

  private lines(lines: readonly string[]): void {
    this.progress.clear()
    for (const line of lines) this.d.out(`${plain(line)}\n`)
  }

  private value(value: unknown): void {
    this.d.out(`${jsonLine({ ok: true, value: value ?? null })}\n`)
  }

  private failed(e: unknown): number {
    const goesOn = e instanceof Interrupted ? this.watching : null
    const what = { render: 'The render goes on in the app.', start: 'The app goes on and begins the render when it is ready.' }
    const message = goesOn ? `${what[goesOn]} Watch it again with: rulz-upscale wait. Stop it with: rulz-upscale stop.` : e instanceof Error ? e.message : String(e)
    if (this.json) this.d.out(`${jsonLine({ ok: false, message })}\n`)
    this.note(message)
    return e instanceof CliError ? e.code : EXIT.no
  }

  private async command(cmd: CommandName, args: CommandArgs, wait: boolean): Promise<number> {
    if (wait) return this.finished(await this.startAndWait(args, true))
    let value: unknown
    try {
      value = cmd === 'start' ? await this.begin(args, true) : await this.client.ask(cmd, args, !WITHOUT_START.includes(cmd))
    } catch (e) {
      // Then it is closed, which is what was asked for.
      if ((cmd === 'quit' || cmd === 'release') && e instanceof NotRunning) value = { said: e.message }
      else if (cmd === 'quit' && e instanceof Lost) value = { said: 'The app was closed.' }
      else throw e
    }
    if (this.json) this.value(value)
    else {
      const lines = answerLines(cmd, value)
      this.lines(lines)
      // stdout has only paths.
      if (cmd === 'results' && lines.length === 0) this.note('There are no results yet, or their files are gone.')
    }
    return EXIT.fine
  }

  /** Prints a render that was waited for. */
  private finished(job: JobView): number {
    if (this.json) this.value(job)
    else {
      this.note(jobLine(job))
      if (job.note) this.note(job.note)
      this.lines(job.files)
    }
    return EXIT.fine
  }

  /** Sends `start`, which the app answers when the render has begun. Before that it may have to look for the models. */
  private async begin(args: CommandArgs, start: boolean, only?: Only): Promise<unknown> {
    this.watching = 'start'
    let open = true
    const hint = setInterval(() => {
      const say = ({ engine }: StatusView): void => {
        if (!open || !engine.busy) return
        clearInterval(hint)
        this.note(`${engine.busy}. This can take minutes.`)
      }
      void this.client.ask<StatusView>('status').then(say, () => undefined)
    }, this.d.hintMs ?? HINT_MS)
    try {
      const value = await this.client.ask<unknown>('start', args, start, only)
      this.watching = null
      return value
    } catch (e) {
      if (!(e instanceof Interrupted)) this.watching = null
      throw e
    } finally {
      open = false
      clearInterval(hint)
    }
  }

  /** `start`: whether the app may be started for it. Ends when the render is done; any other end is thrown. */
  private async startAndWait(args: CommandArgs, start: boolean, only?: Only): Promise<JobView> {
    const value = await this.begin(args, start, only)
    this.watching = 'render'
    let id = idIn(value)
    if (id === null) {
      const { job } = await this.client.ask<StatusView>('status')
      if (!isRunning(job)) {
        this.watching = null
        throw new Refused(saidIn(value) ?? 'The render did not start.')
      }
      id = job.id
    }
    return this.wait(id)
  }

  /** Waits for a render, or for the one that runs when `id` is null. */
  private async wait(id: string | null): Promise<JobView> {
    /** The render that was there before one that is about to begin. */
    let before: string | null | undefined
    for (;;) {
      const { job, starting } = await this.client.ask<StatusView>('status').catch((e: unknown) => {
        if (e instanceof Unreachable && this.watching) throw new Unreachable('The app was closed during the render. Finished parts are kept, and the next start goes on from there.')
        throw e
      })
      if (id === null && starting) {
        before = job?.id ?? null
        this.watching = 'start'
        this.progress.update('start', 'The render is about to begin. When the app has to look for the models first, that can take minutes.')
        await this.pause()
        continue
      }
      if (id === null && before !== undefined && before === (job?.id ?? null)) {
        this.watching = null
        throw new Refused('The render did not begin. Start it once more to see why.')
      }
      if (!job) throw new Refused('There is no render to wait for.')
      id ??= job.id
      if (job.id !== id) throw new Refused('The app works on another render by now, so the end of this one was not seen. Look at: rulz-upscale results')
      if (isOver(job)) {
        this.watching = null
        this.progress.clear()
        if (job.state === 'done') return job
        throw job.state === 'stopped' ? new Refused(STOPPED, 'stopped') : new Refused(job.error ?? 'The render failed.')
      }
      this.watching = 'render'
      this.progress.update(job.stage, plain(jobLine(job)))
      await this.pause()
    }
  }

  private async pause(): Promise<void> {
    await sleep(this.d.lookMs ?? LOOK_MS, undefined, { signal: this.d.signal }).catch(() => {
      throw new Interrupted()
    })
  }

  private async render({ files, replace, set, skin, start }: Extract<Asked, { do: 'render' }>): Promise<number> {
    const { job, starting, stops } = await this.client.ask<StatusView>('status', {}, true)
    // Otherwise every file would fail for the same reason.
    if (isRunning(job)) throw new Refused(`A render is running already: ${jobLine(job)}. Wait for it with: rulz-upscale wait`)
    if (starting) throw new Refused('A render is about to begin already. Wait for it with: rulz-upscale wait')
    const failed: string[] = []
    let done = 0
    let code: number = EXIT.fine
    for (const [i, file] of files.entries()) {
      const name = basename(file)
      try {
        this.note(files.length > 1 ? `File ${i + 1} of ${files.length}: ${name}` : name)
        const { turn } = await this.client.ask<ProjectView>('open', { path: file, ...(replace !== undefined && { replace }) }, false, { stops })
        // Somebody else can open another file at any time. What is meant for this one must not reach that one.
        const only = { open: turn, stops }
        if (Object.keys(set).length > 0) await this.client.ask('set', set, false, only)
        if (Object.keys(skin).length > 0) await this.client.ask('skin', skin, false, only)
        const made = await this.startAndWait(start, false, only)
        done++
        if (this.json) this.d.out(`${jsonLine({ file, ok: true, value: made })}\n`)
        else this.finished(made)
      } catch (e) {
        if (!(e instanceof Refused)) {
          // The app is gone, or the person pressed Ctrl+C: nothing more can be done.
          code = this.failed(e)
          break
        }
        failed.push(name)
        code = e.code
        if (this.json) this.d.out(`${jsonLine({ file, ok: false, message: e.message })}\n`)
        this.note(e.message.startsWith(name) ? e.message : `${name}: ${e.message}`)
        // Somebody wanted the graphics card free, somebody else works in the app, or no file can be rendered now.
        if (e.why === 'stopped' || e.why === 'app') break
        // The models for this mode are missing. After a render that went well it is about a file with another mode.
        if (e.why === 'mode' && done === 0) break
      }
    }
    const notStarted = files.length - done - failed.length
    if (files.length > 1 || notStarted > 0) this.note([`${done} of ${files.length} finished`, ...(failed.length > 0 ? [`failed: ${failed.join(', ')}`] : []), ...(notStarted > 0 ? [`not finished or not started: ${notStarted}`] : [])].join('; ') + '.')
    if (this.json) this.d.out(`${jsonLine({ done, failed: failed.length, notStarted })}\n`)
    return code
  }
}

/** The id of the job in the answer of start, which is the job or has it. */
function idIn(value: unknown): string | null {
  const { id, job } = (value ?? {}) as { id?: unknown; job?: unknown }
  if (typeof id === 'string') return id
  return job ? idIn(job) : null
}

/** Does what was typed and gives the exit code. */
export async function run(words: readonly string[], d: RunDeps): Promise<number> {
  let asked: Asked
  try {
    asked = readArguments(words, d.cwd)
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e)
    if (words.includes('--json')) d.out(`${jsonLine({ ok: false, message })}\n`)
    d.err(`${plain(message)}\n`)
    return e instanceof CliError ? e.code : EXIT.wrong
  }
  switch (asked.do) {
    case 'help':
      d.out(asked.about === null ? helpForAll() : helpFor(asked.about))
      return EXIT.fine
    case 'version':
      d.out(`${d.version}\n`)
      return EXIT.fine
    case 'guide':
      d.out(guide(d.program))
      return EXIT.fine
    default:
      return new Runner(d, asked.json).run(asked)
  }
}
