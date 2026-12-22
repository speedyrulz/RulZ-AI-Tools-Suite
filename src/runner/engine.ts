import { existsSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { ending, obj, REQUEST_MAX, requestOk, takesInput, type JobEvent, type JobResult, type Problem } from '@shared/flow/contract'
import {
  answerRequest, attemptName, HANDLED_MAX, hasStarted, jobRequest, nextStep, pausesAtOnce, readRequest, REQUEST_NAME, UNSURE_MAX, type CommandId,
  type JobStep, type RunState, type Status, type Step, type StepState, type Workflow
} from '@shared/flow/run'
import type { ActItem, ActOutcome } from '@shared/running'
import type { StillRunning } from '@shared/flow/window'
import type { JobApp } from './apps'
import type { KeepAwake } from './awake'
import type { CommandEnd, CommandSpec, Running } from './command'
import { logFile, namesIn, readJson, type Disk } from './files'
import { cardAnswer, gb, type Card } from './gpu'
import { aliveOf, endTree, familyOf, fileName, remainingProcs, type Proc, type Root } from './processes'
import { checkResult, mayHaveJob, readJob, readResult } from './result'

// Runs the steps of one workflow (docs/workflow-runner.md). One thing at a time: every wait passes through `idle`, which
// also looks for new requests. A change is saved before it is acted on, so a runner that ends anywhere is carried on by
// the next one.

export interface EngineDeps {
  now(): number
  sleep(ms: number): Promise<void>
  disk: Disk
  /** The app of a step, or why it cannot be used. */
  app(id: string): JobApp | string
  start(spec: CommandSpec): Running
  list(marks: string[]): Promise<Proc[] | null>
  act(items: ActItem[]): Promise<ActOutcome[] | null>
  cards(): Promise<Card[] | null>
  /** Free space of the drive in MB; null when it cannot be read. */
  freeDisk(dir: string): Promise<number | null>
  hash(file: string): Promise<string>
  /** The runner's own log. */
  log(line: string): void
  /** Keeps the PC from going to sleep by itself while the workflow works (awake.ts). None: nothing does. */
  awake?: KeepAwake
}

/** The state could not be saved for a minute: the runner must end, since nobody could tell what it did. */
export class SaveError extends Error {}

const TICK_MS = 500
const PROGRESS_MS = 1000
const RETRY_MS = 30_000
const CHECK_MS = 90_000
const STOP_MS = 60_000
const STOP_JOB_MS = 10 * 60_000
const LEFTOVER_MS = 60_000
const SAVE_MS = 60_000
const CRASH_MS = 30 * 60_000
/** When the programs behind a running command are looked at, so that they can be found after a crash. */
const FAMILY_MS = [3000, 60_000]
/** Less than this missing after a GPU step is not worth a word. */
const GPU_SLACK_MB = 500
const EVENTS_MAX = 20 * 1024 * 1024
/** This many notes of one command are passed on; the log has them all. */
const NOTES_MAX = 1000

const UNSURE = 'This step could not be stopped for certain.'
const NO_VAST = 'This step needs vast.ai, which workflows cannot use yet.'

type Level = 'info' | 'warning' | 'waiting' | 'error'
interface Needs {
  vramMb: number
  diskMb: number
}
type Checked = { needs: Needs } | { problems: Problem[] } | { busy: string } | 'wanted'

interface Ran {
  /** Null when it would not end. */
  end: CommandEnd | null
  /** The runner had asked it to end. */
  asked: boolean
  roots: Root[]
}

export class Engine {
  /** The runner is at work, so a request may only change what is wanted. */
  private live = false
  /** What the user was told already: a new version of an app, and what a step waits for. */
  private told = new Set<string>()
  /** What the last look at a command that may still run found, for the user. */
  private mayRun: Proc[] = []
  /** The status the PC is kept awake for, or not: told to `awake` at each change. */
  private awakeFor: Status | null = null

  constructor(
    private readonly folder: string,
    private readonly w: Workflow,
    private s: RunState | null,
    private readonly d: EngineDeps,
    /** Requests that were dealt with, for the case that their file cannot be deleted. */
    private readonly dealt = new Set<string>()
  ) {}

  /** Carries out what was asked until there is nothing left to do. */
  async run(): Promise<void> {
    try {
      for (;;) {
        const go = await this.poll()
        if (!this.s) return
        this.live = true
        try {
          if (this.ending()) await this.halt()
          else if (go) await this.work()
          else return
        } finally {
          this.live = false
        }
      }
    } finally {
      // (also when it ends by an error: nobody works on the workflow any more)
      this.awakeFor = null
      this.keepAwake(false)
    }
  }

  // ---------- Small things ----------

  private get state(): RunState {
    if (!this.s) throw new Error('There is no state yet.')
    return this.s
  }

  private at(step: Step): StepState {
    return this.state.steps[step.id]
  }

  private ending(): boolean {
    return this.state.wanted === 'stop' || this.state.wanted === 'close'
  }

  private outDir(step: Step): string | null {
    const out = this.at(step).out
    return out === null ? null : join(this.folder, ...out.split('/'))
  }

  private requestFile(step: Step): string {
    return join(this.folder, 'jobs', `${attemptName(step.id, this.at(step).attempt)}.json`)
  }

  private openJob(step: Step): boolean {
    const out = this.outDir(step)
    return out !== null && mayHaveJob(readJob(out))
  }

  private async save(): Promise<void> {
    const from = this.d.now()
    for (;;) {
      try {
        this.d.disk.writeJson(join(this.folder, 'state.json'), this.state)
      } catch (e) {
        if (this.d.now() - from >= SAVE_MS) throw new SaveError(`state.json could not be saved: ${String(e)}`)
        await this.d.sleep(2000)
        continue
      }
      // Every change of the status passes through here, once it is saved.
      const { status } = this.state
      if (status !== this.awakeFor) {
        this.awakeFor = status
        this.keepAwake(status === 'checking' || status === 'working')
      }
      return
    }
  }

  /** Keeps the PC awake or lets it sleep. The helper reads its setting again each time; nothing of it stops the work. */
  private keepAwake(on: boolean): void {
    try {
      this.d.awake?.set(on)
    } catch (e) {
      this.d.log(`Keeping the PC awake: ${String(e)}`)
    }
  }

  private event(text: string, level: Level = 'info', step: Step | null = null): void {
    const file = join(this.folder, 'events.jsonl')
    try {
      if (existsSync(file) && statSync(file).size > EVENTS_MAX) return
      this.d.disk.append(file, `${JSON.stringify({ at: this.d.now(), step: step?.id ?? null, level, text })}\n`)
    } catch (e) {
      this.d.log(`events.jsonl: ${String(e)}`)
    }
  }

  private remove(file: string): void {
    try {
      this.d.disk.remove(file)
    } catch (e) {
      this.d.log(String(e))
    }
  }

  /** Puts STOP into the result folder. Whoever relies on it looks whether it is there. */
  private askToStop(out: string): void {
    try {
      this.d.disk.mkdir(out)
      this.d.disk.touch(join(out, 'STOP'))
    } catch (e) {
      this.d.log(`STOP: ${String(e)}`)
    }
  }

  // ---------- Requests ----------

  /** Carries out the waiting requests. True when one of them wants the workflow to go on. */
  private async poll(): Promise<boolean> {
    let go = false
    const dir = join(this.folder, 'requests')
    for (const name of namesIn(dir)) {
      if (!REQUEST_NAME.test(name) || this.dealt.has(name)) continue
      const file = join(dir, name)
      if (!this.s?.handled.includes(name)) {
        let x: unknown = null
        try {
          x = readJson(file, REQUEST_MAX)
        } catch {
          // Damaged, too long or not readable: dropped below.
        }
        if (x === undefined) continue
        const r = readRequest(x)
        const answer = r
          ? answerRequest(this.w, this.s, r, {
              live: this.live,
              openJob: (id) => this.openJob(this.w.steps.find((s) => s.id === id)!),
              items: (id) => this.itemsOf(id),
              settingsOk: (step, settings) => requestOk('check', { ...jobRequest(this.w, this.state, step, this.folder, true), settings })
            })
          : { no: 'A request could not be read, so nothing was done.' }
        if ('state' in answer) {
          if (this.live) {
            this.state.wanted = answer.state.wanted
            if (answer.state.anyway) this.state.anyway = true
          } else this.s = answer.state
          if (this.state.wanted !== 'close') delete this.state.anyway
          go ||= answer.go
        } else this.event(answer.no, 'warning')
        if (this.s) {
          this.s.handled = [...this.s.handled, name].slice(-HANDLED_MAX)
          await this.save()
        }
      }
      this.dealt.add(name)
      this.remove(file)
    }
    return go
  }

  private itemsOf(id: string): Map<string, string | null> | null {
    const step = this.w.steps.find((s) => s.id === id)
    const out = step && this.outDir(step)
    const result = out ? readResult(out) : null
    return result && new Map(result.items.map((i) => [i.id, i.from]))
  }

  /** Waits, looking for requests, until the time is over, `until` is settled, or `early` says so. */
  private async idle(ms: number, early: () => boolean = () => false, until?: Promise<unknown>): Promise<void> {
    const end = this.d.now() + ms
    let settled = false
    const other = until?.then(() => void (settled = true))
    while (!settled && !early() && this.d.now() < end) {
      const nap = this.d.sleep(Math.min(TICK_MS, end - this.d.now()))
      await (other ? Promise.race([other, nap]) : nap)
      if (!settled) await this.poll()
    }
  }

  // ---------- The workflow ----------

  /** The status the workflow comes to rest in. */
  private async rest(status: RunState['status']): Promise<false> {
    const s = this.state
    s.status = status
    if (s.wanted === 'pause') s.wanted = null
    if (!s.wanted) delete s.anyway
    await this.save()
    return false
  }

  private fail(step: Step, error: Problem, problems: Problem[] = []): Promise<false> {
    Object.assign(this.at(step), { state: 'failed', error, problems, waitingFor: null, endedAt: this.d.now() })
    this.state.step = step.id
    this.event(error.message, 'error', step)
    return this.rest('failed')
  }

  private async work(): Promise<void> {
    for (;;) {
      await this.poll()
      if (this.ending()) return
      const s = this.state
      const step = nextStep(this.w, s)
      if (!step) {
        this.event('The workflow is done.')
        await this.rest('done')
        return
      }
      if (s.wanted === 'pause' && !this.openJob(step)) {
        this.settleWaiting('waiting')
        this.event('Paused.', 'info', step)
        await this.rest('paused')
        return
      }
      const at = this.at(step)
      s.step = step.id
      if (step.type === 'review' || at.state === 'waiting-for-you') {
        if (at.state !== 'waiting-for-you') {
          Object.assign(at, { state: 'waiting-for-you', attempt: at.attempt + 1, startedAt: this.d.now(), endedAt: null })
          this.event('Waits for you to look at the result.', 'waiting', step)
        }
        await this.rest('waiting-for-you')
        return
      }
      if (!hasStarted(s) && !(await this.checkAll())) {
        if (this.ending() || s.wanted === 'pause') continue
        return
      }
      if (!(await this.step(step))) return
    }
  }

  /** Steps that only waited are put back; a command that ran is settled by whoever ended it. */
  private settleWaiting(to: 'waiting' | 'stopped'): void {
    for (const at of Object.values(this.state.steps)) {
      if (at.state === 'checking' || at.state === 'waiting-for-gpu' || at.state === 'waiting-for-app') Object.assign(at, { state: to, waitingFor: null })
    }
  }

  // ---------- Checks ----------

  /** The app of a step, or why the step cannot be done. */
  private usable(step: JobStep): JobApp | Problem {
    if (step.where.place === 'vast' || step.kind === 'rental-end') return { code: 'over-limit', message: NO_VAST }
    const app = this.d.app(step.app)
    if (typeof app === 'string') return { code: 'missing', message: app }
    return app.kinds.includes(step.kind) ? app : { code: 'missing', message: `Update ${app.name} first.` }
  }

  /** Before anything is made: every step is checked, and the disk space of all of them added up. */
  private async checkAll(): Promise<boolean> {
    const s = this.state
    s.status = 'checking'
    const jobs = this.w.steps.filter((x): x is JobStep => x.type === 'job')
    for (const step of jobs) Object.assign(this.at(step), { state: 'waiting', problems: [], error: null, endedAt: null })
    this.event('Checks every step before the first one starts.')
    let disk = 0
    const bad: [JobStep, Problem[]][] = []
    for (const step of jobs) {
      s.step = step.id
      this.at(step).state = 'checking'
      await this.save()
      const c = await this.checkLater(step)
      if (c === 'wanted') return false
      this.at(step).state = 'waiting'
      if ('needs' in c) disk += c.needs.diskMb
      else bad.push([step, 'busy' in c ? [{ code: 'busy', message: c.busy }] : c.problems])
    }
    if (!bad.length) {
      const room = await this.noRoom(disk, 'This workflow')
      if (room) bad.push([jobs[0], [room]])
    }
    if (!bad.length) return true
    for (const [step, problems] of bad) {
      Object.assign(this.at(step), { state: 'failed', problems, error: problems[0] })
      for (const p of problems) this.event(p.message, 'error', step)
    }
    s.step = bad[0][0].id
    return this.rest('failed')
  }

  private async checkLater(step: JobStep): Promise<Checked> {
    const app = this.usable(step)
    if ('code' in app) return { problems: [app] }
    const request = jobRequest(this.w, this.state, step, this.folder, true)
    if (!requestOk('check', request)) return { problems: [{ code: 'bad-request', message: `The settings of this step do not fit ${app.name}.` }] }
    const input = takesInput(step.kind) ? { folder: `${this.folder}\\steps\\${step.input}`, leaveOut: [], captions: {} } : null
    if (!requestOk('run', { ...request, input })) {
      return { problems: [{ code: 'bad-request', message: 'The folder of this workflow has a name that the apps cannot use.' }] }
    }
    const file = join(this.folder, 'jobs', `${step.id}.check.json`)
    try {
      this.d.disk.mkdir(join(this.folder, 'jobs'))
      this.d.disk.writeJson(file, request)
    } catch (e) {
      this.d.log(String(e))
      return { problems: [{ code: 'failed', message: 'The folder of this workflow cannot be written to.' }] }
    }
    const c = await this.check(step, app, file)
    if (typeof c !== 'object' || !('needs' in c)) return c
    const { gpu } = step.where
    if (typeof gpu !== 'string') return c.needs.vramMb > 0 ? { problems: [this.noCard()] } : c
    const answer = cardAnswer(await this.d.cards(), gpu, c.needs.vramMb)
    return 'never' in answer ? { problems: [{ code: 'missing', message: answer.never }] } : c
  }

  private noCard(): Problem {
    return { code: 'bad-request', message: 'This step needs a graphics card, and none was chosen for it.' }
  }

  private async noRoom(needMb: number, who: string): Promise<Problem | null> {
    const free = await this.d.freeDisk(this.folder)
    if (free === null || free >= needMb) return null
    return { code: 'failed', message: `${who} needs ${gb(needMb)} of free disk space, and ${gb(free)} are free.` }
  }

  /** Asks the app whether the step can run. Ended at once when something else is wanted: it changes nothing. */
  private async check(step: JobStep, app: JobApp, file: string): Promise<Checked> {
    let said: JobEvent | null = null
    const c = this.d.start({
      program: app.program,
      args: [...app.args, 'check', '--kind', step.kind, '--request', file],
      cwd: app.dir,
      onLine: this.logOf(step),
      onEvent: (e) => {
        if (e.event === 'check') said = e
      }
    })
    try {
      const wanted = (): boolean => this.ending() || this.state.wanted === 'pause'
      let end: CommandEnd | null = null
      await this.idle(CHECK_MS, wanted, c.ended.then((e) => (end = e)))
      if (!end) {
        const { clean } = await endTree([{ ...this.idOf(c, app), endedAt: null, own: true }], [file], () => 'none', this.d)
        if (!clean) c.kill()
        if (wanted()) return 'wanted'
        return { problems: [{ code: 'failed', message: `${app.name} did not answer in time when it was asked about this step.` }] }
      }
      const { code, last, notStarted } = end as CommandEnd
      if (notStarted !== undefined) return { problems: [this.notStarted(app, notStarted)] }
      const means = ending('check', code ?? -1, last?.event ?? null, false)
      if (means === 'failed' && last) {
        if (last.code === 'busy' && last.retry === true) return { busy: String(last.message) }
        return { problems: [{ code: String(last.code), message: String(last.message) }] }
      }
      const answer = said as JobEvent | null
      if (means !== 'done' || !answer) {
        return { problems: [{ code: 'failed', message: `${app.name} could not say whether it can do this step.` }] }
      }
      const problems = answer.problems as Problem[]
      return problems.length ? { problems } : { needs: answer.needs as Needs }
    } finally {
      c.letGo()
    }
  }

  private notStarted(app: JobApp, why: string): Problem {
    this.d.log(`${app.program}: ${why}`)
    return { code: 'missing', message: `${app.name} could not be started. Repair it first.` }
  }

  private idOf(c: Running, app: JobApp): CommandId {
    return { pid: c.pid ?? 0, startedAt: c.startedAt, startedBy: c.startedBy, program: app.program }
  }

  private logOf(step: JobStep): (line: string) => void {
    try {
      this.d.disk.mkdir(join(this.folder, 'logs'))
    } catch {
      // (then there is no log)
    }
    return logFile(join(this.folder, 'logs', `${attemptName(step.id, this.at(step).attempt)}.log`))
  }

  // ---------- One step ----------

  /** Does one step. True: look again what comes next. False: the workflow has come to rest. */
  private async step(step: JobStep): Promise<boolean> {
    const s = this.state
    s.status = 'working'
    s.step = step.id
    if (s.command && !(await this.leftover(LEFTOVER_MS))) {
      return this.fail(step, { code: 'failed', message: `It is not certain that the last try of this step has ended.${this.still(step)} Resume looks again.` })
    }
    // Nothing of an earlier try's command runs any more. Its long job may: what was not certain is settled only when none is
    // open, or once a command of this try has run and none is open after it (below).
    if (!this.openJob(step)) delete this.at(step).unsure
    if (this.ending()) return true
    const app = this.usable(step)
    if ('code' in app) return this.fail(step, app)

    const at = this.at(step)
    // Only a runner that was cut off leaves a step like this. After a stop or a failure the app decides what is missing.
    let again = at.out !== null && at.state === 'running'
    if (at.out === null) {
      const attempt = at.attempt + 1
      Object.assign(at, { attempt, out: `steps/${attemptName(step.id, attempt)}`, startedAt: this.d.now(), progress: null, verdict: null, crashedAt: null })
    }
    Object.assign(at, { error: null, problems: [], endedAt: null })
    await this.save()
    this.noteVersion(step, app)
    const out = this.outDir(step)!
    const file = this.requestFile(step)
    const request = this.requestOf(step, file)
    if ('code' in request) return this.fail(step, request)

    let needs: Needs | null = null
    for (;;) {
      if (this.leaves(step)) return true
      const job = readJob(out)
      if (job === 'damaged') {
        return this.fail(step, { code: 'failed', message: 'It cannot be read whether a long job of this step still runs, so it was not started again.' })
      }
      if (again && !mayHaveJob(job) && existsSync(join(out, 'result.json'))) {
        // The last runner may have ended while it looked at the result of a command that was through.
        const made = await this.resultOf(step, out, request.leaveOut)
        if (typeof made === 'object') return this.finish(step, made, null)
      }
      again = false
      let before: Card | null = null
      // (an open job is what uses the card and the disk: its command only has to find it again)
      if (!mayHaveJob(job)) {
        if (!needs) {
          at.state = 'checking'
          await this.save()
          const c = await this.check(step, app, file)
          if (c === 'wanted') return true
          if ('problems' in c) return this.fail(step, c.problems[0], c.problems)
          if ('busy' in c) {
            await this.waits(step, 'waiting-for-app', c.busy)
            continue
          }
          needs = c.needs
        }
        const card = await this.waitForCard(step, needs.vramMb)
        if (card === 'wanted') return true
        if (card && 'code' in card) return this.fail(step, card)
        const room = await this.noRoom(needs.diskMb, 'This step')
        if (room) return this.fail(step, room)
        before = card
      }
      try {
        this.d.disk.mkdir(out)
        this.d.disk.remove(join(out, 'STOP'))
        // So a result that is there later is the one of this start, not of one that was stopped.
        this.d.disk.remove(join(out, 'result.json'))
      } catch (e) {
        this.d.log(String(e))
        return this.fail(step, { code: 'failed', message: 'The folder of this step cannot be written to.' })
      }
      const ran = await this.command(step, app, file, false)
      if (!ran.end) return this.unsure(step)
      const { code, last, notStarted } = ran.end
      if (notStarted !== undefined) return this.fail(step, this.notStarted(app, notStarted))
      const result = code === 0 && last?.event === 'done' ? await this.resultOf(step, out, request.leaveOut) : null
      const means = ending('run', code ?? -1, last?.event ?? null, typeof result === 'object' && result !== null)

      // Its word that all is over counts only when job.json says the same.
      const open = this.openJob(step)
      // A command of this try ran, and no long job is open: nothing of the earlier try runs any more. (A command that could
      // not start, or a long job still open, leaves what was not certain as it is.)
      if (!open) delete at.unsure
      if (means === 'done' && open) {
        s.command = null
        return this.fail(step, { code: 'failed', message: `${app.name} says this step is done, but its long job may still run. Resume looks again.` })
      }
      if (means === 'done') return this.finish(step, result as JobResult, before)
      if (ran.asked) {
        if (means === 'stopped') return this.stopped(step)
        return (await this.cleanUp(out, file, ran)) ? this.halt() : this.unsure(step)
      }
      if (means === 'stopped' && open) {
        // Stopped in the app, but not all of it: the rest is stopped as if the user had asked here.
        s.command = null
        this.event('This step was stopped in the app, and its long job may still run.', 'warning', step)
        if (!this.ending()) s.wanted = 'stop'
        await this.save()
        return this.halt()
      }
      if (means === 'stopped') {
        s.command = null
        Object.assign(at, { state: 'stopped', endedAt: this.d.now(), waitingFor: null })
        this.event('This step was stopped in the app.', 'warning', step)
        return this.rest('stopped')
      }
      if (means === 'failed' && last) {
        s.command = null
        if (last.code === 'busy' && last.retry === true) {
          await this.waits(step, 'waiting-for-app', String(last.message))
          continue
        }
        return this.fail(step, { code: String(last.code), message: String(last.message) })
      }
      const why = typeof result === 'string' ? result : 'This step ended unexpectedly.'
      if (!(await this.cleanUp(out, file, ran))) {
        return this.fail(step, { code: 'failed', message: `${why} It is not certain that nothing of it still runs.` })
      }
      if (at.crashedAt !== null && this.d.now() - at.crashedAt <= CRASH_MS) {
        return this.fail(step, { code: 'failed', message: `${why} It was tried twice, and its log says more.` })
      }
      at.crashedAt = this.d.now()
      this.event(`${why} It is started once more.`, 'warning', step)
      await this.save()
    }
  }

  /** Something else is wanted, and the step can be left as it is: nothing of it runs. */
  private leaves(step: JobStep): boolean {
    return this.ending() || (this.state.wanted === 'pause' && !this.openJob(step))
  }

  /** The request this attempt is started with. It is written once, so that a result folder always belongs to one request. */
  private requestOf(step: JobStep, file: string): { leaveOut: string[] } | Problem {
    let request: unknown
    try {
      request = readJson(file, REQUEST_MAX)
      if (request === undefined) {
        request = jobRequest(this.w, this.state, step, this.folder)
        if (!requestOk('run', request) || Buffer.byteLength(JSON.stringify(request, null, 1)) > REQUEST_MAX) {
          return { code: 'bad-request', message: 'The settings or corrections of this step cannot be given to the app.' }
        }
        this.d.disk.mkdir(join(this.folder, 'jobs'))
        this.d.disk.writeJson(file, request)
      }
    } catch (e) {
      this.d.log(`${file}: ${String(e)}`)
      request = null
    }
    if (!requestOk('run', request)) return { code: 'failed', message: 'What this step is started with cannot be read or written. Make the step again.' }
    const { input } = request as { input: unknown }
    return { leaveOut: obj(input) ? (input.leaveOut as string[]) : [] }
  }

  private noteVersion(step: JobStep, app: JobApp): void {
    if (this.told.has(step.app)) return
    this.told.add(step.app)
    try {
      const approval = readJson(join(this.folder, 'approval.json'), 1024 * 1024)
      const was = obj(approval) && obj(approval.apps) && Object.hasOwn(approval.apps, step.app) ? approval.apps[step.app] : null
      if (typeof was === 'string' && app.version && was !== app.version) {
        this.event(`${app.name} is another version now (${app.version}) than when you approved the workflow (${was}).`, 'info', step)
      }
    } catch {
      // Only a note: the check of the step decides.
    }
  }

  private resultOf(step: JobStep, out: string, leaveOut: string[]): Promise<JobResult | string> {
    const before = this.w.steps.find((x) => x.id === step.input)
    return checkResult({ out, kind: step.kind, input: before ? this.outDir(before) : null, leaveOut, hash: (f) => this.d.hash(f) })
  }

  private async waits(step: JobStep, state: 'waiting-for-gpu' | 'waiting-for-app', why: string): Promise<void> {
    const key = `${step.id} ${this.at(step).attempt} ${state}`
    if (!this.told.has(key)) this.event(why, 'waiting', step)
    this.told.add(key)
    Object.assign(this.at(step), { state, waitingFor: why })
    await this.save()
    await this.idle(RETRY_MS, () => this.leaves(step))
  }

  /** Waits until the card has room. The card as it is then; null when the step needs none. */
  private async waitForCard(step: JobStep, vramMb: number): Promise<Card | null | Problem | 'wanted'> {
    if (!vramMb) return null
    const { gpu } = step.where
    if (typeof gpu !== 'string') return this.noCard()
    for (;;) {
      const answer = cardAnswer(await this.d.cards(), gpu, vramMb)
      if ('ok' in answer) return answer.ok
      if ('never' in answer) return { code: 'missing', message: answer.never }
      await this.waits(step, 'waiting-for-gpu', answer.wait)
      if (this.leaves(step)) return 'wanted'
    }
  }

  private async finish(step: JobStep, result: JobResult, before: Card | null): Promise<boolean> {
    const at = this.at(step)
    this.state.command = null
    this.remove(join(this.outDir(step)!, 'STOP'))
    Object.assign(at, { waitingFor: null, crashedAt: null, endedAt: this.d.now() })
    delete at.unsure
    if (step.kind === 'dataset-check' && result.summary.verdict !== 'ok') {
      const reasons = result.summary.reasons as string[]
      at.verdict = { verdict: String(result.summary.verdict), reasons }
      if (at.verdict.verdict === 'stop') return this.fail(step, { code: 'failed', message: reasons.join(' ') })
      at.state = 'waiting-for-you'
      for (const r of reasons) this.event(r, 'warning', step)
      this.event('Waits for you to look at the result.', 'waiting', step)
      return this.rest('waiting-for-you')
    }
    at.state = 'done'
    const made = result.items.filter((i) => i.state === 'done').length
    const left = result.items.length - made
    this.event(`Done: ${made} made${left ? `, ${left} left out` : ''}.`, 'info', step)
    await this.save()
    if (before) await this.cardIsFree(step, before)
    return true
  }

  /** The memory a step used should be back; a driver needs a moment for it. */
  private async cardIsFree(step: JobStep, before: Card): Promise<void> {
    let missing = 0
    for (let n = 0; n < 5; n++) {
      if (n) await this.idle(2000)
      const now = (await this.d.cards())?.find((c) => c.uuid === before.uuid)
      if (!now) return
      missing = before.free - now.free
      if (missing < GPU_SLACK_MB) return
    }
    this.event(`The ${before.name} has ${gb(missing)} less free memory than before this step.`, 'warning', step)
  }

  // ---------- One command ----------

  /** Starts the job command and stays with it to its end. `stopOnly`: STOP is there already, so it only ends what is left. */
  private async command(step: JobStep, app: JobApp, file: string, stopOnly: boolean): Promise<Ran> {
    const s = this.state
    const at = this.at(step)
    const out = this.outDir(step)!
    Object.assign(at, { state: 'running', waitingFor: null, ...(stopOnly ? {} : { progress: null, verdict: null }) })
    await this.save()

    let dirty = false
    let notes = 0
    const c = this.d.start({
      program: app.program,
      args: [...app.args, 'run', '--kind', step.kind, '--request', file, '--out', out, '--watch-stdin'],
      cwd: app.dir,
      onLine: this.logOf(step),
      onEvent: (e) => {
        if (e.event === 'progress') {
          at.progress = { text: String(e.text) }
          for (const k of ['done', 'total', 'secondsLeft'] as const) if (typeof e[k] === 'number') at.progress[k] = e[k]
          at.waitingFor = null
          dirty = true
        } else if (e.event === 'note') {
          if (e.level === 'waiting') {
            at.waitingFor = String(e.message)
            dirty = true
          }
          if (notes++ < NOTES_MAX) this.event(String(e.message), e.level as Level, step)
        }
      }
    })
    try {
      const id = this.idOf(c, app)
      let end: CommandEnd | null = null
      void c.ended.then((e) => (end = e))
      const got = (): CommandEnd | null => end
      if (c.pid === null) return { end: await c.ended, asked: false, roots: [] }
      s.command = id
      await this.save()

      const marks = [file, out, '--watch-stdin']
      const started = this.d.now()
      let saved = started
      let family: Root[] = []
      const looks = [...FAMILY_MS]
      let askedAt = stopOnly ? started : null
      let limit = STOP_MS
      const wantsEnd = (): boolean => askedAt === null && (this.ending() || (s.wanted === 'pause' && pausesAtOnce(step)))
      while (!got()) {
        await this.idle(TICK_MS, wantsEnd, c.ended)
        if (got()) break
        const now = this.d.now()
        if (dirty && now - saved >= PROGRESS_MS) {
          dirty = false
          saved = now
          await this.save()
        }
        if (wantsEnd()) {
          askedAt = now
          this.askToStop(out)
        }
        if (looks.length && now - started >= looks[0]) {
          looks.shift()
          const all = await this.d.list(marks)
          if (all && !got()) family = familyOf(all, id)
        }
        if (askedAt === null) continue
        if (this.openJob(step)) limit = STOP_JOB_MS
        if (now - askedAt < limit || got()) continue
        this.event('It did not stop by itself in time, so it is ended.', 'warning', step)
        const roots: Root[] = [{ ...id, endedAt: null, own: true }, ...family]
        const { clean, known } = await endTree(roots, marks, () => readJob(out), this.d)
        if (clean) await this.idle(10_000, undefined, c.ended)
        if (!got()) this.keep(known)
        return { end: got(), asked: true, roots: known }
      }
      const { endedAt } = got()!
      // (only its own programs are known to have ended with it)
      const roots = [{ ...id, endedAt, own: true }, ...family.map((r) => (r.own ? { ...r, endedAt } : r))]
      return { end: got(), asked: askedAt !== null, roots }
    } catch (e) {
      // The runner is about to end, and Node ends the programs it started with it (those not started as detached, on
      // Windows). So the command gets the time to end as agreed before that.
      c.letGo()
      await Promise.race([c.ended, this.d.sleep(LEFTOVER_MS)])
      throw e
    } finally {
      c.letGo()
    }
  }

  /** After a command that ended in any other way than agreed: ends what it left, besides its long job. */
  private async cleanUp(out: string, file: string, ran: Ran): Promise<boolean> {
    const { clean, known } = await endTree(ran.roots, [file, out, '--watch-stdin'], () => readJob(out), this.d)
    if (clean) this.state.command = null
    else this.keep(known)
    return clean
  }

  /** It is not certain that the command and all it started have ended, so they stay in the state until a look finds nothing. */
  private keep(roots: Root[]): void {
    if (this.state.command) this.state.command.left = roots
    this.mayRun = []
  }

  /**
   * The command of a runner that is gone, or one that would not end for certain, gets a moment to end by itself, then its
   * tree is ended. True when nothing is left.
   */
  private async leftover(ms: number): Promise<boolean> {
    const s = this.state
    const id = s.command!
    const step = this.w.steps.find((x) => x.id === s.step)!
    const out = this.outDir(step)
    if (out) {
      const marks = [this.requestFile(step), out, '--watch-stdin']
      const saved: Root[] = id.left ?? [{ pid: id.pid, startedAt: id.startedAt, startedBy: id.startedBy, program: id.program, endedAt: null, own: true }]
      const rest = (all: Proc[], roots: Root[]): ReturnType<typeof remainingProcs> => {
        const job = readJob(out)
        return remainingProcs(all, roots, typeof job === 'object' ? job.programs : [])
      }
      const from = this.d.now()
      /** The command and its family, as this runner saw them run. Only these are ended. */
      let seen: Root[] = []
      for (;;) {
        const all = await this.d.list(marks)
        const now = this.d.now()
        const alive = all ? aliveOf(all, saved) : []
        const gone = seen.filter((r) => !alive.some((a) => a.pid === r.pid))
        if (!all) {
          this.mayRun = []
          if (now - from >= ms) return false
        } else if (alive.length ? now - from >= ms : gone.length) {
          const roots = [...alive, ...gone.map((r) => (r.own ? { ...r, endedAt: now } : r))]
          const { known } = await endTree(roots, marks, () => readJob(out), this.d)
          const kept = [...saved.filter((r) => !known.some((k) => k.pid === r.pid)), ...known]
          const after = await this.d.list(marks)
          const left = after && rest(after, kept)
          if (left?.over) break
          this.keep(kept)
          this.mayRun = left?.procs ?? []
          return false
        } else if (!alive.length) {
          const left = rest(all, saved)
          if (left.over) break
          this.mayRun = left.procs
          if (now - from >= LEFTOVER_MS) return false
        }
        seen = [...alive, ...gone]
        await this.idle(5000)
      }
    }
    s.command = null
    await this.save()
    return true
  }

  // ---------- Stop ----------

  /** Ends whatever the workflow still has running. True only when the work goes on: a pause that was taken back meanwhile. */
  private async halt(): Promise<boolean> {
    const s = this.state
    const step = nextStep(this.w, s)
    if (!step) {
      // (the last step was done before the stop came)
      const { wanted } = s
      s.wanted = null
      this.event(wanted === 'close' ? 'The workflow was closed. Its files stay.' : 'The workflow is done.')
      return this.rest(wanted === 'close' ? 'closed' : 'done')
    }
    if (step.type === 'review') return this.nothingRan(step)
    const out = this.outDir(step)
    if (!out || !(s.command || this.at(step).state === 'running' || this.openJob(step))) return this.nothingRan(step)

    s.status = 'working'
    s.step = step.id
    this.event('The step is being stopped.', 'info', step)
    await this.save()
    this.askToStop(out)
    if (s.command) {
      if (!(await this.leftover(this.openJob(step) ? STOP_JOB_MS : STOP_MS))) return this.unsure(step)
      // Nothing of it runs, and it left no long job: there is nothing to start the app for.
      if (!this.openJob(step)) return this.stopped(step)
    }
    const app = this.usable(step)
    const file = this.requestFile(step)
    // Without STOP in its place the command would begin to work.
    if ('code' in app || readJob(out) === 'damaged' || !existsSync(join(out, 'STOP')) || 'code' in this.requestOf(step, file)) return this.unsure(step)
    const ran = await this.command(step, app, file, true)
    if (!ran.end) return this.unsure(step)
    const { code, last } = ran.end
    if (ending('run', code ?? -1, last?.event ?? null, false) === 'stopped') return this.stopped(step)
    if (last?.event === 'error') this.event(String(last.message), 'error', step)
    await this.cleanUp(out, file, ran)
    return this.unsure(step)
  }

  /** The command ended as asked, with 3: nothing of the step runs any more. Unless its job.json says otherwise. */
  private async stopped(step: JobStep): Promise<boolean> {
    const s = this.state
    const { wanted } = s
    s.command = null
    if (this.openJob(step)) return this.unsure(step)
    Object.assign(this.at(step), { state: 'stopped', waitingFor: null, endedAt: this.d.now() })
    delete this.at(step).unsure
    if (!wanted) return true
    s.wanted = null
    this.event(wanted === 'pause' ? 'Paused.' : 'Stopped.', 'info', step)
    return this.rest(wanted === 'pause' ? 'paused' : wanted === 'close' ? 'closed' : 'stopped')
  }

  private nothingRan(step: Step): Promise<false> {
    const s = this.state
    const { wanted } = s
    s.wanted = null
    // Nothing of the step runs: what was not certain before is settled now.
    delete this.at(step).unsure
    this.settleWaiting(hasStarted(s) ? 'stopped' : 'waiting')
    if (wanted === 'close') {
      this.event('The workflow was closed. Its files stay.')
      return this.rest('closed')
    }
    // (a step that failed stays failed: there is nothing to stop)
    const failed = s.status === 'failed'
    this.event(failed ? 'Nothing is running, so there is nothing to stop.' : 'Stopped.', 'info', step)
    return this.rest(failed ? 'failed' : 'stopped')
  }

  /** What of the step may still run, as a sentence. */
  private still(step: JobStep): string {
    const job = readJob(this.outDir(step)!)
    const names = typeof job === 'object' ? job.programs.map((p) => `${p.exe}, process ${p.pid}`).join('; ') : ''
    const parts = [
      ...(this.state.command ? [this.mayRun.length ? this.mayRun.map((p) => `${fileName(p.path) || 'a program'}, process ${p.pid}`).join('; ') : 'its command'] : []),
      ...(mayHaveJob(job) ? [`its long job${names ? ` (${names})` : ''}`] : [])
    ]
    return parts.length ? ` This may still run: ${parts.join(' and ')}.` : ''
  }

  /** What may still run of the step, one entry per program, for the window (`unsure` of the step). */
  private stillRunning(step: JobStep): StillRunning[] {
    const list: StillRunning[] = []
    const add = (p: StillRunning): void => {
      if (p.pid > 0 && Number.isInteger(p.pid) && !list.some((x) => x.pid === p.pid)) list.push(p)
    }
    const time = (t: number): number | null => (Number.isFinite(t) && t >= 0 ? t : null)
    const job = readJob(this.outDir(step)!)
    if (typeof job === 'object' && mayHaveJob(job)) {
      for (const p of job.programs) add({ pid: p.pid, program: p.exe, startedAt: time(p.startedAt), longJob: true })
    }
    const c = this.state.command
    if (c && this.mayRun.length) {
      for (const p of this.mayRun) add({ pid: p.pid, program: fileName(p.path) || 'a program', startedAt: p.created ? time(Date.parse(p.created)) : null, longJob: false })
    } else if (c) {
      const open = c.left?.filter((r) => r.endedAt === null) ?? []
      for (const r of open.length ? open : [c]) add({ pid: r.pid, program: fileName(r.program) || 'a program', startedAt: time(r.startedAt), longJob: false })
    }
    return list.slice(0, UNSURE_MAX)
  }

  /** Never shown as stopped. Only a close that was asked for anyway still ends the workflow, with what may still run. */
  private unsure(step: JobStep): Promise<false> {
    const s = this.state
    const anyway = s.wanted === 'close' && s.anyway === true
    // (read before the wish is taken back below)
    this.at(step).unsure = { after: s.wanted === 'close' ? 'close' : 'stop', at: this.d.now(), programs: this.stillRunning(step) }
    s.wanted = null
    const error = { code: 'failed', message: UNSURE + this.still(step) }
    if (!anyway) return this.fail(step, error)
    Object.assign(this.at(step), { state: 'failed', error, problems: [], waitingFor: null, endedAt: this.d.now() })
    this.event(`The workflow was closed anyway. ${error.message}`, 'error', step)
    return this.rest('closed')
  }
}
