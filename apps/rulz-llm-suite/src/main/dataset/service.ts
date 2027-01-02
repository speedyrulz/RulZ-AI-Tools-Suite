// Dataset generator (0.74.0): runs live here, so a run goes on while the window shows another page. One file per run in
// "<app data>\datasets". Each item takes the model gate on its own, so chats and other jobs get the model between items;
// when the gate is taken, the run waits and tries again. Everything outside (chat, models, gate, clock) is injected.
// A judge model can read the finished outputs and suggest a verdict; it works on a run only while nothing is written there.
import { randomUUID } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import {
  cleanRun,
  DATASET_ID_RE,
  datasetProblems,
  fillTemplate,
  itemText,
  MAX_DATASET_INPUTS,
  MAX_DATASET_ITEMS,
  MAX_DATASET_MODELS,
  MAX_DATASET_SAMPLES,
  MAX_TEMPLATE_CHARS,
  planItems,
  summarize,
  type DatasetCreate,
  type DatasetItem,
  type DatasetItemEvent,
  type DatasetJudging,
  type DatasetJudgeRequest,
  type DatasetRun,
  type DatasetSummary,
  type DatasetVerdict
} from '@shared/dataset'
import { awaitsVerdict, canGoBackTo, criteriaHash, gradeCriteria, judgeTargets } from '@shared/datasetJudge'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import { GRADE_RESPONSE_CHARS, GRADE_TASK_CHARS, gradeMessages, parseGradeAnswer } from '@shared/judge'
import type { StreamEvent, WireMessage } from '@shared/types'
import { upperBoundTokens } from '../chat/context'
import { askJudge, JUDGE_MAX_TOKENS } from '../judge/ask'
import type { ModelGateLike } from '../modelGate'
import { retryTransient } from '../novel/files'
import { writeJsonAtomic } from '../util/jsonFile'
import type { WritingChat, WritingModel, WritingModels } from '../writing/runs'

export interface DatasetDeps {
  userData: string
  chat: WritingChat
  models: WritingModels
  gate: ModelGateLike
  /** The whole run, when more than one item or its status changed. */
  onChange: (run: DatasetRun) => void
  /** One item changed. A run can hold thousands, so the others are not sent with it. */
  onItem?: (e: DatasetItemEvent) => void
  onDelta: (d: { id: string; itemId: string; text: string }) => void
  /** Writing or judging a run ended, however it ended. For notifications only. */
  onEnded?: (e: DatasetEnded) => void
  now?: () => number
  newId?: () => string
  sleep?: (ms: number) => Promise<void>
  /** How long to wait between tries while the model gate is taken (default 2 s). */
  gateRetryMs?: number
}

export interface DatasetEnded {
  kind: 'write' | 'judge'
  id: string
  title: string
  /** The user stopped it (or deleted the run, or wrote outputs again while it was judged). */
  stopped: boolean
  /** It got through all of its outputs, failed ones included. */
  complete: boolean
  /** Outputs written (of the whole run), or outputs that got a suggestion in this job. */
  done: number
  /** Outputs that failed; for the judge also those without a clear answer. */
  failed: number
  total: number
}

/** What works on a run now. One at a time, so there is one writer of its items. */
interface Active {
  kind: 'write' | 'judge'
  stop: 'after' | 'now' | null
  abort: (() => void) | null
  done: Promise<void>
  /** A judge without a suggestion yet: the setup from before it. The file keeps that one, in case the app is closed now. */
  before?: { judge: DatasetRun['judge'] } | null
}

const isVerdict = (v: unknown): v is DatasetVerdict => v === null || v === 'keep' || v === 'reject'

const DELTA_EVERY_MS = 250
/** Finished items are saved together: after this wait, longer for a run whose file takes long to write. */
const SAVE_MIN_MS = 1000
const SAVE_MAX_MS = 30_000
const SAVE_WAIT_FACTOR = 100
/** Every save copies and writes the whole run, so the verdicts on a run with this much text are saved together, this long after the first. */
const BIG_RUN_CHARS = 1_000_000
const VERDICT_SAVE_MS = 2500
/** After this many failed outputs in a row the judge stops: the model or its server is the problem, not the output. */
const JUDGE_FAILS_IN_A_ROW = 5
/** How long the judge leaves the model alone after an output when someone else asked for it: longer than others wait between tries. */
const JUDGE_PAUSE_MS = 2500

const count = (n: number): string => `${n.toLocaleString()} output${n === 1 ? '' : 's'}`

export class DatasetService {
  private runs = new Map<string, DatasetRun>()
  private loaded: Promise<void> | null = null
  private active = new Map<string, Active>()
  /** The last save of each run, until it ended. */
  private saving = new Map<string, Promise<void>>()
  /** Runs with finished items or verdicts that are not saved yet, and when they will be. */
  private saveTimers = new Map<string, { timer: NodeJS.Timeout; due: number }>()
  /** How long the last save of a run took. */
  private saveMs = new Map<string, number>()
  /** Runs whose last save failed, with the sentence for the user. */
  private saveErrors = new Map<string, string>()
  private closing = false
  private readonly dir: string
  private readonly now: () => number
  private readonly newId: () => string

  constructor(private readonly deps: DatasetDeps) {
    this.dir = join(deps.userData, 'datasets')
    this.now = deps.now ?? Date.now
    this.newId = deps.newId ?? randomUUID
  }

  private file(id: string): string {
    if (!DATASET_ID_RE.test(id)) throw new Error('That run id is not valid.')
    return join(this.dir, `${id}.json`)
  }

  private load(): Promise<void> {
    this.loaded ??= (async () => {
      let names: string[] = []
      try {
        names = await retryTransient(() => fs.readdir(this.dir))
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code !== 'ENOENT') throw err
      }
      for (const n of names.filter((x) => x.endsWith('.json'))) {
        try {
          const run = cleanRun(JSON.parse(await retryTransient(() => fs.readFile(join(this.dir, n), 'utf8'))))
          if (run && `${run.id}.json` === n) this.runs.set(run.id, run)
        } catch (err) {
          // A damaged file, or one that stays locked, is left alone and not listed.
          console.warn(`Could not read dataset run ${n}: ${(err as Error).message}`)
        }
      }
    })().catch((err) => {
      // Read again at the next use.
      this.loaded = null
      throw err
    })
    return this.loaded
  }

  /** The run as the window sees it: a failed save is said in its note until a save works again. */
  private view(run: DatasetRun, data = structuredClone(run)): DatasetRun {
    const err = this.saveErrors.get(run.id)
    return err ? { ...data, note: data.note ? `${err} ${data.note}` : err } : data
  }

  /** Saves the run. A failure does not throw: it is shown in the run's note, and the next save tries again. */
  private async save(run: DatasetRun, data = structuredClone(run)): Promise<void> {
    let failed: string | undefined
    try {
      await this.writeFile(run, data)
    } catch (err) {
      console.warn(`Could not save dataset run ${run.id}: ${(err as Error).message}`)
      failed = `The results could not be saved: ${(err as Error).message}. They are lost when the app closes. Free some disk space or check the app data folder; the next change saves again.`
    }
    if (!this.runs.has(run.id) || this.saveErrors.get(run.id) === failed) return
    if (failed) this.saveErrors.set(run.id, failed)
    else this.saveErrors.delete(run.id)
    this.deps.onChange(this.view(run))
  }

  /** Writes the run after its earlier writes. Throws when the file could not be written. */
  private writeFile(run: DatasetRun, data: DatasetRun): Promise<void> {
    this.dropTimer(run.id)
    const before = this.active.get(run.id)?.before
    const next = (this.saving.get(run.id) ?? Promise.resolve()).then(async () => {
      if (!this.runs.has(run.id)) return
      const t = performance.now()
      // How the judge is doing is not kept.
      await writeJsonAtomic(this.file(run.id), { ...data, judging: undefined, ...(before ? { judge: before.judge } : {}) })
      this.saveMs.set(run.id, performance.now() - t)
    })
    const tail = next.catch(() => undefined)
    this.saving.set(run.id, tail)
    void tail.then(() => {
      if (this.saving.get(run.id) === tail) this.saving.delete(run.id)
    })
    return next
  }

  private dropTimer(id: string): void {
    clearTimeout(this.saveTimers.get(id)?.timer)
    this.saveTimers.delete(id)
  }

  private saveSoon(run: DatasetRun, wait = Math.min(SAVE_MAX_MS, Math.max(SAVE_MIN_MS, (this.saveMs.get(run.id) ?? 0) * SAVE_WAIT_FACTOR))): void {
    if (this.closing) return void this.save(run)
    const due = performance.now() + wait
    // One save for all that waits, at the earliest time asked for.
    if ((this.saveTimers.get(run.id)?.due ?? Infinity) <= due) return
    this.dropTimer(run.id)
    const timer = setTimeout(() => void this.save(run), wait)
    timer.unref()
    this.saveTimers.set(run.id, { timer, due })
  }

  private isBig(run: DatasetRun): boolean {
    let chars = 0
    return run.items.some((i) => (chars += i.output.length + (i.edited?.length ?? 0)) > BIG_RUN_CHARS)
  }

  private changed(run: DatasetRun): void {
    run.updatedAt = this.now()
    const data = structuredClone(run)
    void this.save(run, data)
    this.deps.onChange(this.view(run, data))
  }

  /** Tells that a job ended. Whatever goes wrong there is not the job's problem. */
  private ended(run: DatasetRun, a: Active, e: Pick<DatasetEnded, 'complete' | 'done' | 'failed' | 'total'>): void {
    try {
      this.deps.onEnded?.({ kind: a.kind, id: run.id, title: run.title, stopped: a.stop !== null || !this.runs.has(run.id), ...e })
    } catch (err) {
      console.warn(`After the dataset run: ${(err as Error).message}`)
    }
  }

  private itemChanged(run: DatasetRun, item: DatasetItem): void {
    run.updatedAt = this.now()
    this.deps.onItem?.({ item: structuredClone(item), summary: summarize(run), ...(run.judging ? { judging: { ...run.judging } } : {}) })
  }

  /** Whether something waits to be saved, is being written now or could not be saved. False once flush() was called: it is asked for once. */
  get unsaved(): boolean {
    return !this.closing && (this.saveTimers.size > 0 || this.saving.size > 0 || this.saveErrors.size > 0)
  }

  /** Saves what waits, tries failed saves once more, and from now on every finished item at once (the app is closing). */
  async flush(): Promise<void> {
    this.closing = true
    for (const id of new Set([...this.saveTimers.keys(), ...this.saveErrors.keys()])) {
      const run = this.runs.get(id)
      if (run) void this.save(run)
    }
    await Promise.all(this.saving.values())
  }

  private async get(id: string): Promise<DatasetRun> {
    await this.load()
    const run = this.runs.get(id)
    if (!run) throw new Error('That run was deleted.')
    return run
  }

  async list(): Promise<DatasetSummary[]> {
    await this.load()
    return [...this.runs.values()].map(summarize).sort((a, b) => b.createdAt - a.createdAt)
  }

  async read(id: string): Promise<DatasetRun> {
    return this.view(await this.get(id))
  }

  async create(raw: DatasetCreate): Promise<DatasetRun> {
    await this.load()
    const req = cleanCreate(raw)
    const problems = datasetProblems(req)
    if (problems.length) throw new Error(problems.join(' '))
    const known = new Set(this.deps.models.list().map((m) => m.id))
    const unknown = req.config.models.find((m) => !known.has(m.modelId))
    if (unknown) throw new Error(`The model ${unknown.modelId} is not in the library.`)
    const t = this.now()
    const id = this.newId().replace(/[^A-Za-z0-9_-]/g, '').slice(0, 64)
    const run: DatasetRun = { id, title: req.title.trim().slice(0, 120), createdAt: t, updatedAt: t, config: req.config, inputs: req.inputs, items: planItems(req.inputs, req.config, this.newId), status: 'idle', note: null }
    this.runs.set(id, run)
    try {
      await this.writeFile(run, structuredClone(run))
    } catch (err) {
      this.runs.delete(id)
      throw new Error(`The run could not be saved, so it was not created: ${(err as Error).message}. Free some disk space or check the app data folder, then try again.`)
    }
    return structuredClone(run)
  }

  async remove(id: string): Promise<void> {
    const run = await this.get(id)
    const a = this.active.get(id)
    if (a) {
      a.stop = 'now'
      a.abort?.()
      await a.done
    }
    this.runs.delete(run.id)
    this.dropTimer(id)
    await this.saving.get(id)
    this.saving.delete(id)
    this.saveMs.delete(id)
    try {
      await retryTransient(() => fs.rm(this.file(id), { force: true }))
    } catch (err) {
      // The file is still there, so the run is too, and the delete can be tried again. Saves that waited were skipped.
      this.runs.set(run.id, run)
      this.changed(run)
      throw new Error(`The run could not be deleted: ${(err as Error).message}. Another program may be using its file. Try again in a moment.`)
    }
    this.saveErrors.delete(id)
  }

  async mark(id: string, itemId: string, patch: { verdict?: DatasetVerdict; edited?: string | null }): Promise<DatasetItem> {
    const run = await this.get(id)
    const item = run.items.find((i) => i.id === itemId)
    if (!item) throw new Error('That output is not in the run.')
    if (patch.verdict !== undefined) {
      if (!isVerdict(patch.verdict)) throw new Error('That verdict is not valid.')
      item.verdict = patch.verdict
    }
    if (patch.edited !== undefined) {
      if (patch.edited !== null && (typeof patch.edited !== 'string' || patch.edited.length > 200000)) throw new Error('That text is not valid.')
      if (item.state === 'running') throw new Error('Wait until the output is written.')
      const before = itemText(item)
      item.edited = patch.edited === null || patch.edited.trim() === item.output.trim() ? null : patch.edited
      // The suggestion was about the other text.
      if (itemText(item) !== before) delete item.judged
    }
    this.itemChanged(run, item)
    // A text the user typed is never left waiting.
    if (patch.edited === undefined && this.isBig(run)) this.saveSoon(run, VERDICT_SAVE_MS)
    else void this.save(run)
    return structuredClone(item)
  }

  /** One verdict for many finished items, only where it is still `from`. Returns the ids it changed, for the undo. */
  async markMany(id: string, itemIds: string[], from: DatasetVerdict, to: DatasetVerdict): Promise<string[]> {
    if (!Array.isArray(itemIds) || itemIds.length > MAX_DATASET_ITEMS || !itemIds.every((x) => typeof x === 'string')) throw new Error('That list of outputs is not valid.')
    if (!isVerdict(from) || !isVerdict(to)) throw new Error('That verdict is not valid.')
    const run = await this.get(id)
    if (from === to) return []
    const ids = new Set(itemIds)
    const hit = run.items.filter((i) => ids.has(i.id) && i.state === 'done' && i.verdict === from)
    if (!hit.length) return []
    for (const i of hit) i.verdict = to
    this.changed(run)
    return hit.map((i) => i.id)
  }

  async retry(id: string, itemIds: string[]): Promise<DatasetRun> {
    const run = await this.get(id)
    const ids = new Set(itemIds)
    for (const item of run.items.filter((i) => ids.has(i.id) && i.state !== 'running')) {
      Object.assign(item, { state: 'pending', output: '', edited: null, verdict: null, error: null, stopReason: null, tokens: null, tokensPerSecond: null, seed: Math.floor(Math.random() * 2_000_000_000) })
      delete item.judged
    }
    if (run.status === 'done') run.status = 'idle'
    // A judge never writes, so it has to be gone before the outputs can be written.
    for (let a = this.active.get(id); a?.kind === 'judge'; a = this.active.get(id)) {
      this.changed(run)
      this.stop(id, true)
      await a.done
    }
    // start() reports the change itself.
    if (!this.active.has(id)) return this.start(id)
    this.changed(run)
    return this.view(run)
  }

  stop(id: string, now: boolean): void {
    const a = this.active.get(id)
    if (!a) return
    a.stop = now ? 'now' : 'after'
    if (now) a.abort?.()
  }

  /** Starts (or continues) the pending items in the background. */
  async start(id: string): Promise<DatasetRun> {
    const run = await this.get(id)
    const now = this.active.get(id)
    if (now?.kind === 'judge') throw new Error('The judge is reading this run. Stop it first.')
    if (now) return this.view(run)
    delete run.judging
    if (!run.items.some((i) => i.state === 'pending' || i.state === 'stopped')) {
      run.status = 'done'
      this.changed(run)
      return this.view(run)
    }
    for (const i of run.items) if (i.state === 'stopped') i.state = 'pending'
    const a: Active = { kind: 'write', stop: null, abort: null, done: Promise.resolve() }
    this.active.set(id, a)
    run.status = 'running'
    run.note = null
    this.changed(run)
    a.done = this.loop(run, a).finally(() => this.active.delete(id))
    return this.view(run)
  }

  /** Starts the judge model on the undecided outputs without an up-to-date suggestion, in the background. */
  async judge(id: string, raw: DatasetJudgeRequest): Promise<DatasetRun> {
    const req = (raw ?? {}) as Partial<DatasetJudgeRequest>
    if (typeof req.modelId !== 'string' || !req.modelId) throw new Error('Pick a judge model.')
    if (typeof req.criteria !== 'string') throw new Error('Those criteria are not valid.')
    const run = await this.get(id)
    const now = this.active.get(id)
    if (now) throw new Error(now.kind === 'judge' ? 'The judge is already reading this run. Stop it first.' : 'This run is still being written. Wait until it is done, or stop it first.')
    const model = this.deps.models.list().find((m) => m.id === req.modelId)
    if (!model) throw new Error('The judge model is not in your models any more.')
    const setup = { modelId: model.id, criteria: gradeCriteria(req.criteria) }
    // Copies: the flags remember the objects they saw, and items change in place here.
    const targets = new Set(judgeTargets(run.items.map((i) => ({ ...i })), { ...setup, again: req.again === true }).map((i) => i.id))
    if (!targets.size) {
      if (!canGoBackTo(run, setup.criteria)) throw new Error('There is nothing left to judge.')
      run.judge = setup
      this.changed(run)
      return this.view(run)
    }
    if (model.cloud && !(typeof req.agreed === 'number' && targets.size <= req.agreed)) throw new Error(`This judge runs at OpenRouter: ${count(targets.size)} would be sent there. Nothing was sent, because you have not agreed to that number.`)
    const a: Active = { kind: 'judge', stop: null, abort: null, done: Promise.resolve(), before: { judge: run.judge } }
    this.active.set(id, a)
    const judging: DatasetJudging = { modelId: model.id, done: 0, total: targets.size, ended: null, note: null }
    run.judging = judging
    run.judge = setup
    this.changed(run)
    a.done = this.judgeLoop(run, a, judging, setup, run.items.filter((i) => targets.has(i.id)), !!model.cloud).finally(() => this.active.delete(id))
    return this.view(run)
  }

  /** Waits for every run to stop (for tests). */
  async stopAll(): Promise<void> {
    for (const id of this.active.keys()) this.stop(id, true)
    await Promise.all([...this.active.values()].map((a) => a.done))
    await Promise.all(this.saving.values())
  }

  private async loop(run: DatasetRun, a: Active): Promise<void> {
    const sleep = this.deps.sleep ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms)))
    try {
      for (;;) {
        if (a.stop || !this.runs.has(run.id)) break
        const item = run.items.find((i) => i.state === 'pending')
        if (!item) break
        const taken = this.deps.gate.take(`dataset:${run.id}`)
        if (typeof taken === 'string') {
          const note = `Waiting: ${taken}`
          if (run.status !== 'waiting' || run.note !== note) {
            run.status = 'waiting'
            run.note = note
            this.changed(run)
          }
          await sleep(this.deps.gateRetryMs ?? 2000)
          continue
        }
        if (run.status !== 'running') {
          run.status = 'running'
          run.note = null
          this.changed(run)
        }
        try {
          await this.write(run, item, a)
        } finally {
          taken()
        }
        this.itemChanged(run, item)
        this.saveSoon(run)
        // A model that could not be loaded fails every item of that model: say it once, and skip them.
        if (item.state === 'error' && item.error?.startsWith('Could not load')) {
          for (const x of run.items) if (x.state === 'pending' && x.modelId === item.modelId) Object.assign(x, { state: 'error', error: item.error })
          this.changed(run)
        }
      }
    } finally {
      for (const i of run.items) if (i.state === 'running') i.state = 'stopped'
      const left = run.items.some((i) => i.state === 'pending' || i.state === 'stopped')
      run.status = left ? 'idle' : 'done'
      run.note = left && a.stop ? 'Stopped. Start continues where it left off.' : null
      if (this.runs.has(run.id)) this.changed(run)
      const of = (state: DatasetItem['state']): number => run.items.filter((i) => i.state === state).length
      this.ended(run, a, { complete: !left, done: of('done'), failed: of('error'), total: run.items.length })
    }
  }

  private async judgeLoop(run: DatasetRun, a: Active, p: DatasetJudging, setup: { modelId: string; criteria: string }, items: DatasetItem[], cloud: boolean): Promise<void> {
    const sleep = this.deps.sleep ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms)))
    const hash = criteriaHash(setup.criteria)
    const say = (note: string | null): void => {
      if (p.note === note) return
      p.note = note
      this.changed(run)
    }
    let suggested = 0
    let unclear = 0
    let failed = 0
    let inARow = 0
    let lastError = ''
    let fatal: string | null = null
    try {
      for (const item of items) {
        if (a.stop) break
        let release: (() => void) | null = null
        // An OpenRouter judge uses nothing on this PC, so it never waits for the gate.
        while (!cloud && awaitsVerdict(item) && !a.stop) {
          const taken = this.deps.gate.take(`dataset-judge:${run.id}`)
          if (typeof taken !== 'string') {
            release = taken
            break
          }
          say(`Waiting: ${taken}`)
          await sleep(this.deps.gateRetryMs ?? 2000)
        }
        let stored = false
        try {
          if (a.stop) break
          // The user decided on it since the job started.
          if (!awaitsVerdict(item)) {
            p.done++
            continue
          }
          say(null)
          let model: WritingModel
          try {
            model = await this.deps.models.ensure(setup.modelId, 'chat')
          } catch (err) {
            fatal = `Could not load the judge model: ${(err as Error).message}`
            break
          }
          const text = itemText(item)
          try {
            const answer = awaitsVerdict(item) ? await this.grade(run, item, a, model, setup.criteria) : null
            if (answer === 'stopped') break
            inARow = 0
            // Decided, edited or reset meanwhile: the answer is about something else.
            if (awaitsVerdict(item) && itemText(item) === text) {
              if (!answer) unclear++
              else {
                item.judged = { ...answer, model: setup.modelId, criteria: hash, at: new Date(this.now()).toISOString() }
                stored = true
                suggested++
                a.before = null
              }
            }
          } catch (err) {
            if (a.stop === 'now') break
            failed++
            lastError = (err as Error).message
            if (++inARow >= JUDGE_FAILS_IN_A_ROW) {
              fatal = `Stopped, because ${inARow} outputs in a row failed. The last error: ${lastError}`
              break
            }
          }
        } finally {
          release?.()
        }
        p.done++
        this.itemChanged(run, item)
        if (stored) this.saveSoon(run)
        // Chats get the model here. Someone who was refused is on the way to ask again.
        await sleep(release && this.deps.gate.wanted?.() ? JUDGE_PAUSE_MS : 0)
      }
    } finally {
      const stopped = !!a.stop && p.done < p.total
      // Ended before its first suggestion: the criteria from before count again, and with them the older suggestions.
      if (a.before && (fatal || stopped)) {
        if (a.before.judge) run.judge = a.before.judge
        else delete run.judge
      }
      a.before = null
      p.ended = fatal ? 'error' : stopped ? 'stopped' : 'done'
      p.note =
        [
          fatal ?? (stopped ? 'Stopped. Judge goes on with the rest.' : ''),
          unclear ? `${count(unclear)} got no clear answer.` : '',
          failed && !(fatal && failed === inARow) ? `${count(failed)} failed${fatal ? '' : ` (${lastError})`}.` : ''
        ]
          .filter(Boolean)
          .join(' ') || null
      if (this.runs.has(run.id)) this.changed(run)
      this.ended(run, a, { complete: p.ended === 'done', done: suggested, failed: unclear + failed, total: p.total })
    }
  }

  /** The judge's answer about one output; null when it is not clear after a second try. Throws when a request fails. */
  private async grade(run: DatasetRun, item: DatasetItem, a: Active, model: WritingModel, criteria: string): Promise<ReturnType<typeof parseGradeAnswer> | 'stopped'> {
    const user = fillTemplate(run.config.template, run.inputs[item.input] ?? {})
    const system = run.config.systemPrompt.trim()
    const messages = await this.fitGrade(model, system ? `System prompt:\n${system}\n\nUser message:\n${user}` : user, itemText(item), criteria)
    for (let attempt = 0; attempt < 2; attempt++) {
      if (a.stop === 'now') return 'stopped'
      // The same request at temperature 0 would get the same answer.
      const answer = await askJudge(this.deps.chat, { requestId: this.newId(), modelId: model.modelId, instanceId: model.instanceId, messages, resumeKey: `dataset:${run.id}`, temperature: attempt ? 0.4 : 0 }, a)
      if (answer === null) {
        if (a.stop) return 'stopped'
        throw new Error('The request was stopped.')
      }
      const parsed = parseGradeAnswer(answer)
      if (parsed) return parsed
    }
    return null
  }

  /** The request with the prompt and the output cut until it fits the judge's context, with the room for a reply the chat service keeps. */
  private async fitGrade(model: WritingModel, task: string, response: string, criteria: string): Promise<WireMessage[]> {
    const MIN = 200
    let limits = { task: Math.min(task.length, GRADE_TASK_CHARS), response: Math.min(response.length, GRADE_RESPONSE_CHARS) }
    for (;;) {
      const messages = gradeMessages(task, response, criteria, { task: Math.max(MIN, limits.task), response: Math.max(MIN, limits.response) })
      if (!model.contextLength) return messages
      const budget = model.contextLength - Math.min(JUDGE_MAX_TOKENS, Math.floor(model.contextLength / 3))
      if (upperBoundTokens(messages) <= budget) return messages
      const tokens = (await this.deps.chat.countTokens(model.modelId, messages).catch(() => null)) ?? messages.reduce((n, m) => n + Math.ceil(Buffer.byteLength(String(m.content), 'utf8') / 3), 0)
      if (tokens <= budget) return messages
      if (limits.task <= MIN && limits.response <= MIN) throw new Error("The judge model's context is too small for these criteria. Load it with a larger context.")
      const scale = Math.min(0.8, (budget / tokens) * 0.95)
      limits = { task: Math.floor(limits.task * scale), response: Math.floor(limits.response * scale) }
    }
  }

  private async write(run: DatasetRun, item: DatasetItem, a: Active): Promise<void> {
    const m = run.config.models.find((x) => x.modelId === item.modelId)
    item.state = 'running'
    item.error = null
    // Not saved: a run read from its file starts an item that was being written again anyway.
    this.itemChanged(run, item)
    let instanceId: string
    try {
      instanceId = (await this.deps.models.ensure(item.modelId, 'chat')).instanceId
    } catch (err) {
      item.state = 'error'
      item.error = `Could not load the model: ${(err as Error).message}`
      return
    }
    if (a.stop === 'now') {
      item.state = 'stopped'
      return
    }
    const messages: WireMessage[] = [
      ...(run.config.systemPrompt.trim() ? [{ role: 'system' as const, content: run.config.systemPrompt }] : []),
      { role: 'user' as const, content: fillTemplate(run.config.template, run.inputs[item.input] ?? {}) }
    ]
    const requestId = this.newId()
    let text = ''
    let lastDelta = 0
    const result = await new Promise<{ error: string | null; stopReason: string | null; tokens: number | null; tps: number | null }>((resolve) => {
      let ended = false
      const end = (r: { error: string | null; stopReason: string | null; tokens: number | null; tps: number | null }): void => {
        if (ended) return
        ended = true
        off()
        resolve(r)
      }
      const off = this.deps.chat.subscribe(requestId, (e: StreamEvent) => {
        if (e.type === 'delta' && e.content) {
          text += e.content
          const t = this.now()
          if (t - lastDelta >= DELTA_EVERY_MS) {
            lastDelta = t
            this.deps.onDelta({ id: run.id, itemId: item.id, text })
          }
        } else if (e.type === 'error') end({ error: e.error, stopReason: null, tokens: null, tps: null })
        else if (e.type === 'done') end({ error: null, stopReason: e.stats.stopReason ?? null, tokens: e.stats.predictedTokens ?? null, tps: e.stats.tokensPerSecond ?? null })
      })
      a.abort = () => this.deps.chat.abort(requestId)
      this.deps.chat
        .start({
          requestId,
          modelId: item.modelId,
          instanceId,
          messages,
          sampling: {
            ...DEFAULT_SAMPLING,
            temperature: m?.temperature ?? 0.8,
            ...(m?.topP !== null && m?.topP !== undefined ? { topP: m.topP } : {}),
            maxTokens: m?.maxTokens ?? 1024,
            seed: item.seed
          },
          adapters: null,
          overflow: 'stop',
          disableThinking: run.config.thinkingOff,
          resumeKey: `dataset:${run.id}`
        })
        .catch((err) => end({ error: (err as Error).message, stopReason: null, tokens: null, tps: null }))
    })
    a.abort = null
    item.output = text.trim()
    item.tokens = result.tokens
    item.tokensPerSecond = result.tps
    item.stopReason = result.stopReason
    if (result.stopReason === 'stopped' || ((a.stop as Active['stop']) === 'now' && !result.error)) item.state = 'stopped'
    else if (result.error) {
      item.state = 'error'
      item.error = result.error
    } else item.state = 'done'
    this.deps.onDelta({ id: run.id, itemId: item.id, text: item.output })
  }
}

/** A create request with its parts checked and trimmed to the limits. */
export function cleanCreate(raw: DatasetCreate): DatasetCreate {
  const r = (raw ?? {}) as Partial<DatasetCreate>
  const c = (r.config ?? {}) as Partial<DatasetCreate['config']>
  if (typeof c.template !== 'string' || c.template.length > MAX_TEMPLATE_CHARS) throw new Error('The prompt is not valid.')
  if (!Array.isArray(r.inputs) || !Array.isArray(c.models)) throw new Error('That run is not valid.')
  if (r.inputs.length > MAX_DATASET_INPUTS) throw new Error(`At most ${MAX_DATASET_INPUTS.toLocaleString()} inputs per run.`)
  const run = cleanRun({
    id: 'x',
    title: typeof r.title === 'string' ? r.title : '',
    config: { ...c, models: c.models.slice(0, MAX_DATASET_MODELS), samples: Math.min(MAX_DATASET_SAMPLES, Number(c.samples) || 1) },
    inputs: r.inputs,
    items: []
  })
  if (!run) throw new Error('That run is not valid.')
  // Each model once.
  const models = run.config.models.filter((m, i, all) => all.findIndex((x) => x.modelId === m.modelId) === i)
  return { title: run.title, config: { ...run.config, models }, inputs: run.inputs }
}
