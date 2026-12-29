import { join } from 'node:path'
import { approvedLimit, endOf, onVast, rentalAsk, sameValue, vastSteps } from '@shared/flow/approval'
import { ending, obj, REQUEST_MAX, requestOk, type JobEvent, type Problem } from '@shared/flow/contract'
import {
  appOfLabel, changeText, costOf, CUT, dollars, exists, foldNotes, gone, HOUR_MS, joinNotes, machineText, MISSING_MAX, openNote, perDay, perDayText, settled, totalsOf, unreadName, usd, worstOf,
  type EndHow, type LeftMachine, type RentalNote
} from '@shared/flow/rentals'
import { jobRequest, usedStep, type CommandId, type JobStep, type RunState, type Step, type Workflow } from '@shared/flow/run'
import type { JobApp } from './apps'
import type { CommandEnd, Running } from './command'
import type { EngineDeps } from './engine'
import { listed, logFile, readJson } from './files'
import { holderFor, readRentals, readSpend, renterOf, spendLost, straysOf, type Spend } from './ledger'
import { endLeftover, endUnnamed } from './leftover'
import { endTree, type Root } from './processes'
import { readJob, readResult } from './result'
import type { VastEyes, VastMachine } from './vastList'

// The rented machines of one workflow (docs/workflow-runner.md, "Rented machines"): what they are, what they cost, and
// that every one of them is ended. The runner itself never rents, stops or deletes. It starts the app that rented, once
// more, as `rental-end`, and asks vast.ai only for its list.

/** What a runner needs to work with rented machines. Without it no step may rent. */
export interface RentDeps extends VastEyes {
  /** The copy of the approval in the launcher's own data; undefined when there is none. It may throw. */
  approval(folder: string): unknown
}

/** The parts of the engine this needs. */
export interface Host {
  folder: string
  w: Workflow
  d: EngineDeps
  state(): RunState
  save(): Promise<void>
  event(text: string, level?: 'info' | 'warning' | 'waiting' | 'error', step?: Step | null): void
  idle(ms: number, early?: () => boolean, until?: Promise<unknown>): Promise<void>
  askToStop(out: string): void
}

const TICK_MS = 500
/** A rental-end that says nothing for so long hangs. (Working out the SHA-256 of all files on a machine may take 25 minutes.) */
export const END_QUIET_MS = 30 * 60_000
/** No rental-end takes longer than this, whatever it says. */
export const END_MOST_MS = 3 * HOUR_MS
/** So long it is tried again while the app says that it is busy. */
export const END_BUSY_MS = 30 * 60_000
const RETRY_MS = 30_000
const STOP_MS = 60_000
/** vast.ai's list may be a moment behind. */
const LOOK_AGAIN_MS = 20_000
const LOOK_TRIES = 3
/** Two whole lists without a machine count only when they are this far apart. */
export const GONE_MS = 60_000
const SPOT_MS = 5 * 60_000
const NOTES_MAX = 1000
/** So many machines fit into one request (docs/job-contract.md). */
const ENDS_MAX = 20
/** What was spent goes into `spend.jsonl` this often while a machine runs, besides at every change. */
const COUNT_MS = 30 * 60_000

const NOT_HERE = 'Only the installed launcher may use vast.ai.'
const NOT_KNOWN = 'It is not known which app rented the machine, so none was asked to end it.'
export const NO_MACHINE: Problem = { code: 'missing', message: 'The machine of the training is not there any more. Make the training again.' }

interface Ended {
  /** Nothing of the command runs any more. */
  clean: boolean
  means: ReturnType<typeof ending>
  error: Problem | null
  busy: boolean
}

export class RentedMachines {
  /** A step of the workflow is on vast.ai. Without one nothing in here does anything. */
  readonly any: boolean
  /** Something changed that is not in the record yet. */
  dirty = false
  private spotAt = -Infinity
  private spotting = false
  /** The spending record as it was found. */
  private before: Spend = { notes: [], file: 'none', cut: false }
  /** The time of what was counted last in `spend.jsonl`, by start key. */
  private readonly written = new Map<string, number>()

  constructor(private readonly h: Host) {
    this.any = vastSteps(h.w).length > 0
  }

  private get notes(): RentalNote[] {
    return this.h.state().rentals ?? []
  }

  private get now(): number {
    return this.h.d.now()
  }

  // ---------- the record ----------

  /** What an earlier runner knew and the state does not have, or has older. */
  load(): void {
    if (!this.any) return
    const spend = readSpend(this.h.folder)
    this.before = spend
    if (spend.cut) this.write(CUT)
    const all = joinNotes(this.notes, spend.notes)
    for (const n of spend.notes) this.written.set(n.rental.key, n.last?.at ?? 0)
    if (all.length) this.h.state().rentals = all
    this.refresh()
  }

  /** Reads every job.json again. A change goes to `spend.jsonl` and to the run page; the state is saved by whoever asked. */
  refresh(): void {
    if (!this.any) return
    this.dirty = false
    const s = this.h.state()
    const { files, unread } = readRentals(this.h.folder, this.h.w)
    this.take(foldNotes(this.notes, files, renterOf(this.h.w), this.now))
    if (unread.length) s.unread = unread
    else delete s.unread
  }

  private take(notes: RentalNote[]): void {
    const old = this.notes
    if (notes.length) this.h.state().rentals = notes
    for (const n of notes) {
      const was = old.find((o) => o.rental.key === n.rental.key)
      const facts = (x: RentalNote): string => JSON.stringify([x.rental, x.price, x.settledAt === null, x.vanished])
      const same = was && facts(was) === facts(n)
      if (same && (n.last?.at ?? 0) - (this.written.get(n.rental.key) ?? 0) < COUNT_MS) continue
      this.spend(n)
      if (same) continue
      // (what vast.ai said before knows nothing of a machine that is new, or runs again)
      if (openNote(n) && (!was || !openNote(was))) delete this.h.state().look
      const r = n.rental
      if (!was || was.rental.state !== r.state || was.rental.held !== r.held) {
        const step = this.h.w.steps.find((x) => x.id === n.step)
        const { wanted } = this.h.state()
        this.h.event(changeText(n, wanted === 'stop' || wanted === 'close'), r.state === 'unclear' ? 'warning' : 'info', step)
      }
    }
  }

  private spend(n: RentalNote): void {
    this.written.set(n.rental.key, n.last?.at ?? this.now)
    this.write(`${JSON.stringify({ at: this.now, ...(costOf(n, this.now) ?? { spent: null, committed: null }), note: n })}\n`)
  }

  private write(text: string): void {
    try {
      this.h.d.disk.append(join(this.h.folder, 'spend.jsonl'), text)
    } catch (e) {
      this.h.d.log(`spend.jsonl: ${String(e)}`)
    }
  }

  open(): RentalNote[] {
    return this.notes.filter(openNote)
  }

  /** There is something to end, to look at, or that cannot be told. */
  needed(): boolean {
    const s = this.h.state()
    return this.any && (this.notes.length > 0 || !!s.unread?.length || !!s.end)
  }

  /** Something is still to be ended, or may be. */
  unsettled(): boolean {
    const s = this.h.state()
    return this.any && (this.open().length > 0 || !!s.unread?.length || !!s.end)
  }

  /** Of a workflow whose state is lost: its record of what it rented is lost too. */
  spendLost(): boolean {
    return spendLost(this.h.folder, this.h.w, null, this.before)
  }

  private usedBy(n: RentalNote, step: string): boolean {
    return n.step === step || n.outs.some((o) => this.isOut(o, step))
  }

  private isOut(out: string, step: string): boolean {
    return out === `steps/${step}` || (out.startsWith(`steps/${step}-`) && /^\d+$/.test(out.slice(`steps/${step}-`.length)))
  }

  /** The step rented or used a machine that is not ended, in whatever attempt, or that cannot be told. */
  openOf(step: string): boolean {
    return this.open().some((n) => this.usedBy(n, step)) || !!this.h.state().unread?.some((o) => !o.includes('/') || this.isOut(o, step))
  }

  /** The machine that is held for this step, which has not taken it over yet. One whose training is not done is held for nobody. */
  heldFor(step: Step): RentalNote | null {
    const from = this.any && usedStep(step) !== null ? holderFor(this.h.folder, this.h.state(), step) : null
    return from === null ? null : (this.notes.find((n) => n.step === from && n.rental.held && n.rental.state === 'running') ?? null)
  }

  /** What is still to be ended and does not belong to this step: neither its own nor, with `keep`, held for it. */
  private strays(step: Step | null, keep: boolean): RentalNote[] {
    return straysOf(this.h.folder, this.h.state(), this.notes, step, keep)
  }

  // ---------- before a step ----------

  /** Ends whatever does not belong to the step that comes now. Null when nothing of it is left. */
  async clear(step: Step | null, keep = true): Promise<Problem | null> {
    if (!this.any) return null
    this.refresh()
    const strays = this.strays(step, keep)
    if (!strays.length && !this.h.state().end) return null
    const why = await this.end(strays)
    await this.h.save()
    const left = this.strays(step, keep)
    return left.length || this.h.state().end ? { code: 'rental-left', message: this.sentence(left, why) } : null
  }

  /** The user's limit, when it is certain what was approved. */
  private limit(): { limit: number } | string {
    const read = (from: () => unknown): unknown => {
      try {
        return from()
      } catch {
        return undefined
      }
    }
    const { d, folder, w } = this.h
    if (!d.rent) return NOT_HERE
    return approvedLimit(w, read(() => readJson(join(folder, 'approval.json'), 1024 * 1024)), read(() => d.rent!.approval(folder)))
  }

  /** What is still free of the limit, for a step that rents; a problem when it may not rent. */
  budget(step: JobStep): { mostCost: number } | Problem {
    const no = (message: string): Problem => ({ code: 'over-limit', message })
    const said = this.limit()
    if (typeof said === 'string') return no(said)
    const ask = rentalAsk(step)
    if (!ask) return { mostCost: 0 }
    const s = this.h.state()
    if (s.unread?.length) return no(`It cannot be read whether ${s.unread.map(unreadName).join(' and ')} still has a rented machine, so nothing is rented.`)
    if (readSpend(this.h.folder).file === 'unreadable') return no('The record of what this workflow spent (spend.jsonl) cannot be read, so nothing is rented.')
    const { spent, committed, known } = totalsOf(this.notes, this.now)
    if (!known) return no('It is not known what an earlier machine of this workflow cost, so nothing is rented.')
    const free = Math.max(0, dollars(said.limit - spent - committed))
    const { out } = s.steps[step.id]
    // (a try that rented already may only have its files to fetch: the app is told what is free, and rents nothing above it)
    if (!(out && this.notes.some((n) => n.outs.includes(out))) && worstOf(ask) > free) {
      return no(`The machine for this step may cost ${usd(worstOf(ask))}, and ${usd(free)} of your limit of ${usd(said.limit)} is left.`)
    }
    return { mostCost: free }
  }

  /**
   * The request file says what the approved workflow and the state say now, besides `mostCost`: the run folder may come from
   * elsewhere, and the app rents by this file alone.
   */
  private sameRequest(step: JobStep, x: unknown): x is { where: { rental: { mostCost: number } } } {
    const s = this.h.state()
    const rental = obj(x) && obj(x.where) && obj(x.where.rental) ? x.where.rental : null
    if (!rental) return false
    const from = usedStep(step)
    if (from !== null && !this.notes.some((n) => n.rental.key === rental.use && n.step === from && n.outs.includes(String(s.steps[from].out)))) return false
    const now = from === null ? { mostCost: rental.mostCost as number } : { use: rental.use as string }
    return sameValue(JSON.parse(JSON.stringify(jobRequest(this.h.w, s, step, this.h.folder, false, now))), x)
  }

  /**
   * Right before every start of the command of a step on vast.ai: its request must still be the approved one, and what is
   * still free of the limit is worked out again and written into it, the one number there that changes. A machine it is to
   * use must still be there. What vast.ai said before counts no more from here on.
   */
  ready(step: JobStep, file: string, out: string): Problem | null {
    if (!onVast(step)) return null
    this.refresh()
    const free = this.budget(step)
    if ('code' in free) return free
    // (one that began has the machine in its own job.json, and its app knows what became of it)
    if (usedStep(step) !== null && !this.heldFor(step) && readJob(out, step) === 'none') return NO_MACHINE
    try {
      const request = readJson(file, REQUEST_MAX)
      if (!this.sameRequest(step, request)) {
        return { code: 'over-limit', message: 'What this step would be started with is not what you approved, so it was not started and nothing is rented. Set this workflow up again.' }
      }
      delete this.h.state().look
      if (usedStep(step) !== null || request.where.rental.mostCost === free.mostCost) return null
      request.where.rental.mostCost = free.mostCost
      if (!requestOk('run', request)) throw new Error('it does not fit any more')
      this.h.d.disk.writeJson(file, request)
      return null
    } catch (e) {
      this.h.d.log(`${file}: ${String(e)}`)
      return { code: 'over-limit', message: 'What is left of your limit cannot be written into the request of this step, so nothing is rented.' }
    }
  }

  /** The start key of the machine that is held for the step. */
  keyFor(step: JobStep): string | undefined {
    return this.heldFor(step)?.rental.key
  }

  // ---------- while a command runs ----------

  /** The key of this PC sees a new machine once, so that a later list without it says something. Never waited for. */
  spot(): void {
    const eyes = this.h.d.rent
    if (!eyes || this.spotting || this.now - this.spotAt < SPOT_MS || !this.open().some((n) => exists(n.rental) && !eyes.seen(n.rental.instance!))) return
    this.spotAt = this.now
    this.spotting = true
    void eyes
      .list()
      .then((a) => void ('ok' in a && this.prices(a.ok)))
      .catch(() => undefined)
      .finally(() => (this.spotting = false))
  }

  /** The higher price counts: the app's or vast.ai's own. */
  private prices(list: VastMachine[]): void {
    const notes = this.notes.map((n) => {
      const m = openNote(n) ? list.find((x) => x.id === n.rental.instance) : undefined
      return m?.pricePerHour && m.pricePerHour > n.price ? { ...n, price: m.pricePerHour } : n
    })
    if (notes.some((n, i) => n !== this.notes[i])) {
      this.take(notes)
      this.dirty = true
    }
  }

  // ---------- rental-end ----------

  /**
   * The app that rented a machine: that of its step. When its step is not known, the one its label names, and for a label that
   * names none the only app of this workflow that rents. Null when nobody can say: an app knows nothing of another one's machine.
   */
  private renter(n: RentalNote): string | null {
    const step = this.h.w.steps.find((s): s is JobStep => s.type === 'job' && s.id === n.step)
    if (step) return step.app
    const apps = new Set(vastSteps(this.h.w).map((s) => s.app))
    return appOfLabel(n.rental.label) ?? (apps.size === 1 ? [...apps][0] : null)
  }

  private appOf(n: RentalNote): JobApp | string {
    if (!this.h.d.rent) return NOT_HERE
    const id = this.renter(n)
    if (id === null) return NOT_KNOWN
    const app = this.h.d.app(id)
    if (typeof app === 'string') return app
    return app.kinds.includes('rental-end') ? app : `Update ${app.name} first.`
  }

  /**
   * Has the app end these machines, as approved or as the user asks. What did not work is tried once more, with a plain
   * stop. Answers why not all of it worked.
   */
  private async end(notes: RentalNote[], how?: EndHow): Promise<string | null> {
    const s = this.h.state()
    if (s.end && !(await this.lastEndIsOver())) return 'It is not certain that the last try to end it is over.'
    const reasons: string[] = []
    const groups = new Map<string, RentalNote[]>()
    for (const n of notes) {
      const g = `${this.renter(n)} ${n.step} ${how ?? endOf(this.h.w, n.step)}`
      groups.set(g, [...(groups.get(g) ?? []), n])
    }
    const parts = [...groups.values()].flatMap((g) => Array.from({ length: Math.ceil(g.length / ENDS_MAX) }, (_, i) => g.slice(i * ENDS_MAX, (i + 1) * ENDS_MAX)))
    for (const group of parts) {
      let why: string | null = null
      const keys = group.map((n) => n.rental.key)
      const app = this.appOf(group[0])
      if (typeof app === 'string') {
        reasons.push(app)
        continue
      }
      const now = (): RentalNote[] => this.notes.filter((n) => keys.includes(n.rental.key))
      let next: EndHow | null = how ?? endOf(this.h.w, group[0].step)
      const from = this.now
      while (next) {
        const r = await this.endOnce(app, next, now())
        this.refresh()
        await this.h.save()
        if (r.error) why = r.error.message
        else if (r.means !== 'done') why = `${app.name} did not end it as agreed.`
        // (it may still run: nothing else is started beside it)
        if (!r.clean) return why
        const left = now().filter(openNote)
        if (!left.length) {
          why = null
          break
        }
        if (r.busy && this.now - from < END_BUSY_MS) {
          await this.h.idle(RETRY_MS)
          continue
        }
        // (the user's own request is never turned into another one; a search that found nothing is not repeated at once)
        const searched = r.means === 'failed' && left.every((n) => !exists(n.rental))
        next = how || searched || next === 'stop' ? null : 'stop'
      }
      if (why) reasons.push(why)
    }
    return reasons[0] ?? null
  }

  /** One `rental-end`, each in a folder of its own. A runner that was cut off starts another one. */
  private async endOnce(app: JobApp, how: EndHow, notes: RentalNote[]): Promise<Ended> {
    const { d, folder, w } = this.h
    const s = this.h.state()
    const dir = join(folder, 'ends')
    const names = listed(dir)
    // (when the numbers that were used cannot be read, one that never was: the machine is ended all the same)
    const n = names ? Math.max(0, ...names.map((x) => Number(/^(\d+)/.exec(x)?.[1] ?? 0))) + 1 : Math.floor(this.now / 1000)
    const file = join(dir, `${n}.json`)
    const out = join(dir, String(n))
    const not = (message: string): Ended => ({ clean: true, means: 'failed', error: { code: 'failed', message }, busy: false })
    // (a machine of which not even a folder is known: the first step of its app)
    const first = (x: RentalNote): string => (vastSteps(w).find((v) => v.app === this.renter(x)) ?? vastSteps(w)[0]).id
    const rentals = notes.map((x) => ({
      key: x.rental.key,
      steps: (x.outs.length ? x.outs : [`steps/${x.step ?? first(x)}`]).map((o) => join(folder, ...o.split('/')))
    }))
    const request = { contract: 1, kind: 'rental-end', workflow: w.name, input: null, where: { place: 'this-pc', gpu: null }, settings: { rentals, then: how } }
    if (!requestOk('run', request)) return not('The folder of this workflow has a name that the apps cannot use.')
    // (before anything is made: whoever comes after a cut finds what was under way)
    s.end = { n, keys: rentals.map((r) => r.key), how, command: null }
    await this.h.save()
    try {
      d.disk.mkdir(out)
      d.disk.writeJson(file, request)
    } catch (e) {
      d.log(String(e))
      delete s.end
      return not('The folder of this workflow cannot be written to.')
    }
    this.h.event(`${app.name} ${how === 'stop' ? 'stops' : how === 'dismiss' ? 'closes' : 'ends'} ${notes.map((x) => `the ${machineText(x.rental)}`).join(' and ')}.`)

    const log = logFile(join(dir, `${n}.log`))
    let heard = this.now
    let said = 0
    const c = d.start({
      program: app.program,
      args: [...app.args, 'run', '--kind', 'rental-end', '--request', file, '--out', out, '--watch-stdin'],
      cwd: app.dir,
      onLine: (l) => {
        heard = this.now
        log(l)
      },
      onEvent: (e) => {
        if (e.event === 'rental') this.dirty = true
        else if (e.event === 'note' && said++ < NOTES_MAX) this.h.event(String(e.message), e.level as 'info' | 'warning' | 'waiting')
      }
    })
    const id: CommandId = { pid: c.pid ?? 0, startedAt: c.startedAt, startedBy: c.startedBy, program: app.program }
    try {
      const { end, clean, late } = await this.follow(c, id, file, out, () => heard)
      if (clean) delete s.end
      if (!end || late) {
        this.refresh()
        return { clean, means: 'crashed', error: { code: 'failed', message: `${app.name} did not answer in time when it was asked to end it.` }, busy: false }
      }
      if (end.notStarted !== undefined) {
        d.log(`${app.program}: ${end.notStarted}`)
        return not(`${app.name} could not be started. Repair it first.`)
      }
      const result = readResult(out)
      const means = ending('run', end.code ?? -1, end.last?.event ?? null, result?.kind === 'rental-end')
      this.refresh()
      if (means === 'done' && result) this.noteMissing(result.summary.rentals)
      const last: JobEvent | null = means === 'failed' ? end.last : null
      return { clean, means, error: last && { code: String(last.code), message: String(last.message) }, busy: last?.code === 'busy' && last.retry === true }
    } catch (e) {
      // The runner is about to end, and its command with it: it gets the time to end as agreed before that.
      c.letGo()
      await Promise.race([c.ended, d.sleep(STOP_MS)])
      throw e
    } finally {
      c.letGo()
    }
  }

  private async follow(c: Running, id: CommandId, file: string, out: string, heard: () => number): Promise<{ end: CommandEnd | null; clean: boolean; late: boolean }> {
    const { d } = this.h
    let end: CommandEnd | null = null
    void c.ended.then((e) => (end = e))
    const got = (): CommandEnd | null => end
    if (c.pid === null) return { end: await c.ended, clean: true, late: false }
    const s = this.h.state()
    if (s.end) s.end.command = id
    await this.h.save()
    const marks = [file, out, '--watch-stdin']
    const started = this.now
    let askedAt: number | null = null
    // (what the user asks meanwhile changes nothing here: a stop or a close wants the machine ended too)
    while (!got()) {
      await this.h.idle(TICK_MS, undefined, c.ended)
      if (this.dirty) {
        this.refresh()
        await this.h.save()
      }
      if (got()) break
      const { now } = this
      if (askedAt === null) {
        if (now - heard() < END_QUIET_MS && now - started < END_MOST_MS) continue
        askedAt = now
        this.h.askToStop(out)
      }
      if (now - askedAt < STOP_MS) continue
      this.h.event('Ending the rented machine took too long, so the command for it is ended.', 'warning')
      break
    }
    const over = got()
    if (over && over.code !== null && over.last && ['done', 'error'].includes(over.last.event)) return { end: over, clean: true, late: false }
    const root: Root = { ...id, endedAt: over?.endedAt ?? null, own: true }
    const { clean, known } = await endTree([root], marks, () => readJob(out), d)
    if (clean) await this.h.idle(10_000, undefined, c.ended)
    else if (s.end?.command) s.end.command.left = known
    return { end: got(), clean, late: askedAt !== null }
  }

  /** The state is lost, and with it which rental-end ran last: the newest one there is looked for before another is started. */
  lastEnd(): void {
    const n = Math.max(0, ...(listed(join(this.h.folder, 'ends')) ?? []).map((x) => Number(/^(\d+)/.exec(x)?.[1] ?? 0)))
    if (this.any && n) this.h.state().end = { n, keys: [], how: 'stop', command: null }
  }

  /** The rental-end of a runner that is gone has ended for certain. Another one is started then, so its folder is left as it is. */
  private async lastEndIsOver(): Promise<boolean> {
    const s = this.h.state()
    const last = s.end!
    const out = join(this.h.folder, 'ends', String(last.n))
    const marks = [join(this.h.folder, 'ends', `${last.n}.json`), out, '--watch-stdin']
    const { list, act, sleep, now } = this.h.d
    const tools = { list, act, sleep, now, idle: (ms: number) => this.h.idle(ms) }
    // (a runner that was cut off right after the start could not save which program it is)
    const left = last.command ? await endLeftover(last.command, marks, () => readJob(out), STOP_MS, tools) : await endUnnamed(marks, () => readJob(out), STOP_MS, tools)
    if (!left.over) {
      const [first] = left.known ?? []
      if (last.command && left.known) last.command.left = left.known
      else if (first) last.command = { pid: first.pid, startedAt: first.startedAt, startedBy: first.startedBy, program: first.program, left: left.known }
      return false
    }
    delete s.end
    this.refresh()
    await this.h.save()
    return true
  }

  private noteMissing(list: unknown): void {
    if (!Array.isArray(list)) return
    for (const x of list as { key: string; missing: string[] }[]) {
      const n = this.notes.find((y) => y.rental.key === x.key)
      if (!n) continue
      delete n.missing
      delete n.missingCount
      if (!x.missing.length || gone(n.rental)) continue
      Object.assign(n, { missing: x.missing.slice(0, MISSING_MAX), missingCount: x.missing.length })
      this.h.event(`${x.missing.length === 1 ? 'One file' : `${x.missing.length} files`} of the ${machineText(n.rental)} ${x.missing.length === 1 ? 'is' : 'are'} not on this PC, so it was not deleted.`, 'warning')
    }
  }

  // ---------- when the workflow comes to rest ----------

  /** Ends every machine that is left, and looks at vast.ai. Null when nothing is left to end, else what is, in a sentence. */
  async settle(): Promise<string | null> {
    this.refresh()
    const s = this.h.state()
    // A step that is stopped leaves its machine stopped too. It is deleted when that was approved and every file is on this PC.
    // (first those that cost their full price: ending a stopped one can take hours, or be all that is done)
    const stopped = this.notes.filter((n) => !openNote(n) && n.rental.state === 'stopped' && endOf(this.h.w, n.step) === 'delete')
    const todo = [...this.notes.filter(openNote), ...stopped]
    const why = todo.length || s.end ? await this.end(todo) : null
    await this.look()
    await this.h.save()
    const billing = s.look?.left.filter((m) => m.billing !== false && !this.open().some((n) => n.rental.key === m.key)) ?? []
    if (!this.unsettled() && !billing.length) return null
    return this.sentence(this.open(), why, billing)
  }

  /** Ends the machines that nobody works on, and leaves the job of an interrupted step alone. */
  async tend(step: Step | null): Promise<void> {
    // (one that was held for a step costs money for nothing until somebody comes and resumes)
    const p = await this.clear(step, false)
    if (p) this.h.event(p.message, 'error')
    for (const n of this.open()) {
      this.h.event(`The ${machineText(n.rental)} still works for this workflow, ${perDayText(n.rental, n.price)}. Resume, stop or close the workflow.`, 'warning')
    }
    await this.look()
    await this.h.save()
  }

  /** What the user asked for one machine. */
  async asked(): Promise<void> {
    const s = this.h.state()
    const { key, how } = s.asked!
    this.refresh()
    const n = this.notes.find((x) => x.rental.key === key)
    if (n && !gone(n.rental)) {
      const why = await this.end([n], how === 'end' ? undefined : how)
      if (why) this.h.event(why, 'error')
    }
    // (one whose end is not certain is asked for again only by the user)
    delete s.asked
    await this.h.save()
  }

  private sentence(open: RentalNote[], why: string | null, billing: LeftMachine[] = []): string {
    const s = this.h.state()
    const parts = open.map((n) =>
      exists(n.rental)
        ? `The rented ${machineText(n.rental)} could not be ended, ${perDayText(n.rental, n.price)}.`
        : `It is not known whether a machine with the label ${n.rental.label} was rented on vast.ai.`
    )
    for (const m of billing) parts.push(`vast.ai still lists the ${m.gpu} (instance ${m.instance}) as ${m.status}${m.perDay === null ? '' : `, for ${usd(m.perDay)} per day`}.`)
    for (const o of s.unread ?? []) parts.push(`It cannot be read whether ${unreadName(o)} still has a rented machine.`)
    if (s.end && !open.length) parts.push('It is not certain that the command that ends the machine is over.')
    if (why) parts.push(why)
    parts.push('The Rentals page of the launcher shows every machine.')
    return parts.join(' ')
  }

  // ---------- the last look ----------

  /** Asks vast.ai which machines of this workflow are left. Whatever is not certain is said, never taken for "none". */
  private async look(): Promise<void> {
    const s = this.h.state()
    if (!this.notes.length && !s.unread?.length) return
    const eyes = this.h.d.rent
    const of = (list: VastMachine[], n: RentalNote): VastMachine[] => list.filter((m) => m.id === n.rental.instance || (m.label !== '' && m.label === n.rental.label))
    const behind = (list: VastMachine[]): boolean => this.notes.some((n) => settled(n.rental) && of(list, n).some((m) => m.billing !== false || gone(n.rental)))
    const missing = (list: VastMachine[]): RentalNote[] => this.notes.filter((n) => exists(n.rental) && !gone(n.rental) && !of(list, n).length)

    let a: Awaited<ReturnType<VastEyes['list']>> = eyes ? await eyes.list() : { error: NOT_HERE }
    for (let n = 1; eyes && n < LOOK_TRIES && ('error' in a || behind(a.ok)); n++) {
      await this.h.idle(LOOK_AGAIN_MS)
      a = await eyes.list()
    }
    if (eyes && 'ok' in a) {
      const first = missing(a.ok).filter((n) => eyes.seen(n.rental.instance!)).map((n) => n.rental.key)
      if (first.length) {
        await this.h.idle(GONE_MS)
        const b = await eyes.list()
        if ('ok' in b) {
          a = b
          for (const n of missing(b.ok)) {
            if (first.includes(n.rental.key) && eyes.seen(n.rental.instance!) && (await eyes.gone(n.rental.instance!)) === true) this.vanished(n)
          }
        }
      }
      this.prices(a.ok)
    }

    const doubts: string[] = 'error' in a ? [a.error] : []
    const left: LeftMachine[] = []
    if (eyes && 'ok' in a) {
      const list = a.ok
      for (const n of this.notes) {
        const r = n.rental
        const found = of(list, n)
        for (const m of found) {
          if (m.billing === null) doubts.push(`vast.ai says "${m.status}" of the ${machineText(r)}, which does not tell whether it costs its full price.`)
          const day = m.billing === null ? null : m.billing ? (m.pricePerHour === null ? perDay({ ...r, state: 'running' }, n.price) : dollars(m.pricePerHour * 24)) : (m.diskPerDay ?? r.diskPerDay)
          left.push({ key: r.key, instance: m.id, label: r.label, gpu: m.gpu || r.gpu, status: m.status, billing: m.billing, perDay: day === null ? null : dollars(day) })
        }
        if (found.length || r.state === 'none') continue
        if (!exists(r)) doubts.push(`It is not known whether a machine with the label ${r.label} was rented.`)
        else if (!eyes.seen(r.instance!)) doubts.push(`The vast.ai key of this PC never saw the ${machineText(r)}. The app that rented it may use another key.`)
        else if (!gone(r)) doubts.push(`vast.ai does not list the ${machineText(r)}, and that could not be confirmed.`)
      }
    }
    for (const o of s.unread ?? []) doubts.push(`It cannot be read whether ${unreadName(o)} still has a rented machine.`)

    const was = s.look
    s.look = { at: this.now, sure: !doubts.length, left, why: doubts[0] ?? null }
    if (was && JSON.stringify([was.sure, was.left, was.why]) === JSON.stringify([s.look.sure, s.look.left, s.look.why])) return
    for (const m of left) {
      const cost = m.perDay === null ? 'and its price is not known' : `for ${usd(m.perDay)} per day`
      this.h.event(`Still on vast.ai: ${m.gpu} (instance ${m.instance}), ${m.status}, ${cost}.`, 'warning')
    }
    if (doubts.length) this.h.event(`It is not certain what is left on vast.ai. ${doubts[0]}`, 'warning')
    else if (!left.length) this.h.event('No rentals of this workflow are left on vast.ai.')
  }

  private vanished(n: RentalNote): void {
    const { held: _, ...r } = n.rental
    const over: RentalNote = { ...n, rental: { ...r, state: 'deleted' }, at: this.now, settledAt: n.settledAt ?? this.now, vanished: true }
    this.take(this.notes.map((x) => (x.rental.key === n.rental.key ? over : x)))
  }
}
