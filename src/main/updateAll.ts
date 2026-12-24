import { randomUUID } from 'node:crypto'
import { findApp } from '@shared/catalog'
import { runQueue, type QueueResult } from '@shared/queue'
import { stopKind } from '@shared/running'
import type { CatalogApp, JobState } from '@shared/types'
import {
  ALL_RUNNING,
  answerOld,
  answerText,
  ASK_ALL_AGAIN,
  endLater,
  grantHolds,
  leftClosed,
  planGroups,
  queueOrder,
  undecided,
  updateAllSummary,
  type Grant,
  type GrantFacts,
  type LookedAt,
  type Moment,
  type QueuedApp,
  type UpdateAllPlan,
  type UpdateAllResult,
  type UpdateAllState,
  type UpdateAllSummary
} from '@shared/updateAll'
import type { ReopenEnd } from '@shared/updateReopen'

// "Update all" while an app with an update is open: the question, the queue and its one summary. It lives in the main
// process so that a reload of the window, or closing it to the tray, neither stops the queue nor loses what became of an
// app that was closed for it.
//
// The rules this file keeps:
// - The owner's answer is kept here and nowhere else (never among the questions of Stop): per app, used once, and gone when
//   the queue ends, is cancelled or the launcher quits. It closes nothing by itself: see grantHolds and closeForUpdate.
// - One app at a time, and nothing waits between the end of one job and the reservation of the next, so that the launcher
//   counts as busy all the way through.
// - Every app of the question is in the summary, but for one that got its newest version some other way meanwhile.

/** A job as the queue sees it. */
export interface BatchJob {
  /** When the job is over and all of its own work after it, its last state and (for a ticked app) how it ended. */
  ended: Promise<{ state: JobState; end: ReopenEnd | null }>
}

/** Uses up the owner's answer for one app: null when it is good for closing the app as it is now, else why not. */
export type TakeGrant = (now: GrantFacts) => string | null

export interface UpdateAllDeps {
  /** The apps that Update all is about now, as the top bar counts them, without those at work. */
  candidates(): { app: CatalogApp; size: number | null }[]
  /** Whether they run, with one look at the PC; null where it can't be told. */
  runs(ids: string[]): Promise<ReadonlyMap<string, boolean | null>>
  /** Everything that stands against closing, updating and opening an open browser app. `fresh`: ask the requirements anew. */
  look(app: CatalogApp, fresh: boolean): Promise<{ refusal: string } | { notRunning: true } | { facts: GrantFacts }>
  /** What the drives are short of for these updates. */
  space(ids: string[]): Promise<string[]>
  /** True: there is an update to make. Null: it has its newest version. A text: why it is left out by now. */
  offered(id: string): true | null | string
  /** Start one app's job; they throw when it is refused. */
  plain(id: string): Promise<BatchJob>
  reopen(id: string, take: TakeGrant): Promise<BatchJob>
  abort(id: string): void
  /** Why nothing at all may be updated now (Clean up is at work, say), or null. */
  blocked(): string | null
  /** Keeps on disk that an app was left closed, until its summary was seen. */
  keep(id: string, end: ReopenEnd): Promise<void>
  release(id: string): void
  /** `news`: a summary that has just been made. */
  emit(state: UpdateAllState, news: UpdateAllSummary | null): void
  now(): Moment
  errorText(e: unknown): string
}

interface Batch {
  grants: Map<string, Grant>
  /** The app that is being worked on. */
  current: string | null
  stopped: boolean
}

export class UpdateAll {
  /** The question that was shown last, until it is answered. */
  private plan: { view: UpdateAllPlan; at: Moment; facts: Map<string, GrantFacts> } | null = null
  private batch: Batch | null = null
  private summaries: UpdateAllSummary[] = []
  /** The apps with a mark on disk that each of them tells of. */
  private left = new Map<string, string[]>()
  private looks = 0
  private seq = 0
  private quitting = false

  constructor(private readonly d: UpdateAllDeps) {}

  state(): UpdateAllState {
    return { seq: this.seq, running: this.batch !== null, summaries: [...this.summaries] }
  }

  /** The question, or a plan without a dialog when nothing is open. Closes and changes nothing. */
  async info(): Promise<UpdateAllPlan> {
    if (this.batch) throw new Error(ALL_RUNNING)
    const mine = ++this.looks
    this.plan = null
    // A page that was reloaded asks again: the older look has nobody to answer.
    const wanted = (): void => {
      if (mine !== this.looks || this.quitting) throw new Error('Looking was stopped. Click Update all again.')
    }
    const apps = this.d.candidates()
    // One look for all of them. A look that fails tells nothing of any.
    const runs = await this.d.runs(apps.map((a) => a.app.id)).catch(() => new Map<string, boolean | null>())
    wanted()
    const runsOf = (id: string): boolean | null => runs.get(id) ?? null
    const blocked = apps.some((a) => runsOf(a.app.id) !== false) ? this.d.blocked() : null
    if (blocked) throw new Error(blocked)
    const facts = new Map<string, GrantFacts>()
    const looked: LookedAt[] = []
    let fresh = true
    for (const { app, size } of apps) {
      const found: LookedAt = { app, size, runs: runsOf(app.id), refusal: null, port: null }
      looked.push(found)
      if (found.runs !== true || stopKind(app) !== 'browser') continue
      const l = await this.d.look(app, fresh)
      wanted()
      fresh = false
      if ('refusal' in l) found.refusal = l.refusal
      else if ('notRunning' in l) found.runs = false
      else {
        facts.set(app.id, l.facts)
        found.port = l.facts.portChange
      }
    }
    const view = planGroups(randomUUID(), looked, [])
    if (!view.dialog) return view
    const updates = [...view.now, ...view.reopen].map((a) => a.id)
    if (updates.length) view.space = await this.d.space(updates)
    wanted()
    if (this.batch) throw new Error(ALL_RUNNING)
    this.plan = { view, at: this.d.now(), facts }
    return view
  }

  /** The answer. Not async: a second click finds the question gone. The queue goes on by itself. */
  start(planId: unknown, ticked: unknown): void {
    if (this.batch) throw new Error(ALL_RUNNING)
    const plan = this.plan
    if (!plan || planId !== plan.view.id) throw new Error(ASK_ALL_AGAIN)
    if (!Array.isArray(ticked) || !ticked.every((id) => plan.view.reopen.some((a) => a.id === id))) throw new Error(ASK_ALL_AGAIN)
    this.plan = null
    if (this.quitting) throw new Error('The launcher is closing.')
    const blocked = this.d.blocked()
    if (blocked) throw new Error(blocked)
    if (answerOld(plan.at, this.d.now())) throw new Error(ASK_ALL_AGAIN)
    const order = queueOrder(plan.view, ticked as string[])
    if (!order.length) throw new Error('No app was chosen to update.')
    // Only the ticked apps have an answer.
    const grants = new Map(order.filter((a) => a.reopen).map((a) => [a.id, { at: plan.at, facts: plan.facts.get(a.id)! }]))
    const batch: Batch = { grants, current: null, stopped: false }
    this.batch = batch
    this.tell(null)
    void this.run(plan.view, order, batch)
  }

  /** Cancel of an app's job: the queue stops when that app is the one it is at, also in the moments without a job. */
  cancel(appId: string): void {
    if (this.batch && this.batch.current === appId) this.batch.stopped = true
  }

  /** The launcher quits: nothing more is started, told or closed. What was left closed is kept on disk for the next start. */
  quit(): void {
    this.quitting = true
    this.plan = null
    this.batch?.grants.clear()
  }

  seen(summaryId: unknown, closed: boolean): void {
    const s = this.summaries.find((x) => x.id === summaryId)
    if (!s) return
    for (const id of this.left.get(s.id) ?? []) this.d.release(id)
    this.left.delete(s.id)
    if (!closed) return
    this.summaries = this.summaries.filter((x) => x !== s)
    this.tell(null)
  }

  private tell(news: UpdateAllSummary | null): void {
    this.seq++
    this.d.emit(this.state(), news)
  }

  private take(batch: Batch, app: QueuedApp, now: GrantFacts): string | null {
    const grant = batch.grants.get(app.id)
    batch.grants.delete(app.id)
    if (!grant || batch !== this.batch || batch.stopped) return answerText(app.name, 'changed')
    const verdict = grantHolds(grant, now, this.d.now())
    return verdict === 'ok' ? null : answerText(app.name, verdict)
  }

  private async run(plan: UpdateAllPlan, order: QueuedApp[], batch: Batch): Promise<void> {
    const { d } = this
    const results: UpdateAllResult[] = []
    /** The apps that are done with, however they ended. */
    const over = new Set<string>()
    let job: BatchJob | null = null
    let last: Awaited<BatchJob['ended']> | null = null
    const resultOf = (r: QueueResult): UpdateAllResult => {
      const { id, name } = r
      if (r.end === 'refused') return { id, name, how: 'failed', reason: d.errorText(r.error) }
      const app = findApp(id)
      if (last?.end && app) return { id, name, how: 'reopen', app, end: last.end }
      if (r.end === 'done') return { id, name, how: 'updated' }
      return r.end === 'cancelled' ? { id, name, how: 'cancelled' } : { id, name, how: 'failed', reason: last?.state.error ?? 'It failed' }
    }
    try {
      await runQueue({
        // Not a moment is waited in here (see the rules above).
        next: () => {
          for (const a of order) {
            if (batch.stopped || this.quitting) return null
            if (over.has(a.id)) continue
            const offered = d.offered(a.id)
            if (offered === true) return a
            over.add(a.id)
            if (offered !== null) results.push({ id: a.id, name: a.name, how: 'failed', reason: offered })
          }
          return null
        },
        start: async (id) => {
          const app = order.find((a) => a.id === id)!
          batch.current = id
          job = null
          last = null
          job = await (app.reopen ? d.reopen(id, (now) => this.take(batch, app, now)) : d.plain(id))
          // Cancelled during the checks before the job, when there was nothing to abort yet.
          if (batch.stopped) d.abort(id)
        },
        wait: async () => {
          last = await job!.ended
          return last.state.phase
        },
        onResult: (r) => {
          over.add(r.id)
          batch.current = null
          batch.grants.delete(r.id)
          results.push(resultOf(r))
        }
      })
    } catch (e) {
      // Not expected; the app it happened at and those after it are named all the same.
      for (const a of order.filter((x) => !over.has(x.id))) {
        over.add(a.id)
        results.push({ id: a.id, name: a.name, how: 'failed', reason: d.errorText(e) })
      }
    }
    batch.grants.clear()
    batch.current = null
    if (this.quitting) return
    await this.lookLater(results)
    if (this.quitting) return
    for (const a of order) if (!over.has(a.id)) results.push({ id: a.id, name: a.name, how: 'not-reached' })
    // The owner may have updated one of these meanwhile, as the dialog advises.
    const still = (id: string): boolean => d.offered(id) !== null
    for (const a of plan.reopen) if (!order.some((o) => o.id === a.id) && still(a.id)) results.push({ id: a.id, name: a.name, how: 'unticked' })
    for (const a of plan.alone) if (still(a.id)) results.push({ id: a.id, name: a.name, how: 'alone', reason: a.reason, window: a.window })
    const summary = updateAllSummary(randomUUID(), results)
    this.left.set(summary.id, results.flatMap((r) => (r.how === 'reopen' && (leftClosed(r.end) || undecided(r.end)) ? [r.id] : [])))
    this.summaries.push(summary)
    this.batch = null
    this.tell(summary)
  }

  /** An app that would not close, or had not come up yet, may have closed since: then nobody opens it again, and it is named. */
  private async lookLater(results: UpdateAllResult[]): Promise<void> {
    const ids = results.flatMap((r) => (r.how === 'reopen' && undecided(r.end) ? [r.id] : []))
    if (!ids.length) return
    const runs = await this.d.runs(ids).catch(() => new Map<string, boolean | null>())
    for (const r of results) {
      if (r.how !== 'reopen' || !ids.includes(r.id)) continue
      const end = endLater(r.end, runs.get(r.id))
      if (end !== r.end && leftClosed(end)) await this.d.keep(r.id, end)
      r.end = end
    }
  }
}
