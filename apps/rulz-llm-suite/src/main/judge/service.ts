// Judge model (0.76.0): runs judge jobs in main, so judging goes on while the window shows another page. One request per
// pair (two with both orders), each taking the model gate on its own, so chats get the model between pairs. Verdicts go
// to the window as they come; the window keeps them in the compare session or benchmark run.
import { randomUUID } from 'node:crypto'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import { cleanJob, combineOrders, judgeMessages, parseJudgeAnswer, winnerOf, type JudgeJob, type JudgeProgress, type JudgeVerdict, type JudgeVerdictEvent, type JudgeWinner } from '@shared/judge'
import type { StreamEvent } from '@shared/types'
import type { ModelGateLike } from '../modelGate'
import type { WritingChat, WritingModels } from '../writing/runs'

export interface JudgeDeps {
  chat: WritingChat
  models: WritingModels
  gate: ModelGateLike
  onProgress: (p: JudgeProgress) => void
  onVerdict: (v: JudgeVerdictEvent) => void
  now?: () => number
  newId?: () => string
  sleep?: (ms: number) => Promise<void>
  gateRetryMs?: number
}

interface Running {
  job: JudgeJob
  progress: JudgeProgress
  stop: boolean
  abort: (() => void) | null
  done: Promise<void>
}

/** The most a judge may write (thinking included) for one verdict. */
const JUDGE_MAX_TOKENS = 4096

export class JudgeService {
  private jobs = new Map<string, Running>()
  private readonly now: () => number
  private readonly newId: () => string

  constructor(private readonly deps: JudgeDeps) {
    this.now = deps.now ?? Date.now
    this.newId = deps.newId ?? randomUUID
  }

  active(): JudgeProgress[] {
    return [...this.jobs.values()].map((r) => ({ ...r.progress }))
  }

  start(raw: JudgeJob): string {
    const job = cleanJob(raw)
    if (!this.deps.models.list().some((m) => m.id === job.modelId)) throw new Error('The judge model is not in your models any more.')
    for (const r of this.jobs.values()) {
      if (r.job.source === job.source && r.job.sourceId === job.sourceId) throw new Error('The judge is already working on this. Stop it first.')
    }
    const jobId = this.newId()
    const r: Running = {
      job,
      progress: { jobId, source: job.source, sourceId: job.sourceId, done: 0, total: job.items.length, note: null },
      stop: false,
      abort: null,
      done: Promise.resolve()
    }
    this.jobs.set(jobId, r)
    r.done = this.loop(r).finally(() => this.jobs.delete(jobId))
    this.deps.onProgress({ ...r.progress })
    return jobId
  }

  stop(jobId: string): void {
    const r = this.jobs.get(jobId)
    if (!r) return
    r.stop = true
    r.abort?.()
  }

  async stopAll(): Promise<void> {
    for (const id of this.jobs.keys()) this.stop(id)
    await Promise.all([...this.jobs.values()].map((r) => r.done))
  }

  private note(r: Running, note: string | null): void {
    if (r.progress.note === note) return
    r.progress.note = note
    this.deps.onProgress({ ...r.progress })
  }

  private async loop(r: Running): Promise<void> {
    const sleep = this.deps.sleep ?? ((ms: number) => new Promise<void>((res) => setTimeout(res, ms)))
    const cloud = !!this.deps.models.list().find((m) => m.id === r.job.modelId)?.cloud
    const modelName = this.deps.models.list().find((m) => m.id === r.job.modelId)?.name ?? r.job.modelId
    let noVerdict = 0
    let ended: JudgeProgress['ended'] = 'done'
    try {
      for (const item of r.job.items) {
        if (r.stop) break
        // An OpenRouter judge uses nothing on this PC, so it never waits for the gate.
        let release: (() => void) | null = null
        if (!cloud) {
          for (;;) {
            if (r.stop) break
            const taken = this.deps.gate.take(`judge:${r.progress.jobId}`)
            if (typeof taken !== 'string') {
              release = taken
              break
            }
            this.note(r, `Waiting: ${taken}`)
            await sleep(this.deps.gateRetryMs ?? 2000)
          }
          if (r.stop) break
        }
        try {
          this.note(r, null)
          let instanceId: string
          try {
            instanceId = (await this.deps.models.ensure(r.job.modelId, 'chat')).instanceId
          } catch (err) {
            ended = { error: `Could not load the judge model: ${(err as Error).message}` }
            break
          }
          const once = async (swapped: boolean): Promise<{ winner: JudgeWinner; reason: string } | null> => {
            const [first, second] = swapped ? [item.b, item.a] : [item.a, item.b]
            // One more try when the answer has no verdict in it.
            for (let attempt = 0; attempt < 2 && !r.stop; attempt++) {
              const text = await this.ask(r, instanceId, judgeMessages(item.task, first, second, r.job.criteria))
              const parsed = text === null ? null : parseJudgeAnswer(text)
              if (parsed) return { winner: winnerOf(parsed.pick, swapped), reason: parsed.reason }
            }
            return null
          }
          // With both orders, which comes first alternates, so a judge's lean to one position evens out.
          const swapFirst = r.job.bothOrders && r.progress.done % 2 === 1
          const first = await once(swapFirst)
          const second = first && r.job.bothOrders && !r.stop ? await once(!swapFirst) : null
          if (r.stop) break
          if (!first || (r.job.bothOrders && !second)) noVerdict++
          else {
            const both = second ? combineOrders(first, second) : null
            const v = both ?? first
            const verdict: JudgeVerdict = { winner: v.winner, reason: v.reason, model: modelName, at: new Date(this.now()).toISOString(), ...(both ? { consistent: both.consistent } : {}) }
            this.deps.onVerdict({ jobId: r.progress.jobId, source: r.job.source, sourceId: r.job.sourceId, key: item.key, verdict })
          }
        } catch (err) {
          ended = { error: (err as Error).message }
          break
        } finally {
          release?.()
        }
        r.progress.done++
        this.deps.onProgress({ ...r.progress })
      }
    } finally {
      if (r.stop && ended === 'done') ended = 'stopped'
      r.progress.note = noVerdict ? `${noVerdict} ${noVerdict === 1 ? 'pair' : 'pairs'} got no clear verdict from the judge.` : null
      r.progress.ended = ended
      this.deps.onProgress({ ...r.progress })
    }
  }

  /** One judge request; the answer's text, or null when it was stopped. Throws on an error. */
  private ask(r: Running, instanceId: string, messages: ReturnType<typeof judgeMessages>): Promise<string | null> {
    const requestId = this.newId()
    let text = ''
    return new Promise<string | null>((resolve, reject) => {
      let settled = false
      const finish = (fn: () => void): void => {
        if (settled) return
        settled = true
        off()
        r.abort = null
        fn()
      }
      const off = this.deps.chat.subscribe(requestId, (e: StreamEvent) => {
        if (e.type === 'delta' && e.content) text += e.content
        else if (e.type === 'error') finish(() => reject(new Error(e.error)))
        else if (e.type === 'done') finish(() => resolve(e.stats.stopReason === 'stopped' ? null : text))
      })
      r.abort = () => this.deps.chat.abort(requestId)
      this.deps.chat
        .start({
          requestId,
          modelId: r.job.modelId,
          instanceId,
          messages,
          sampling: { ...DEFAULT_SAMPLING, temperature: 0, maxTokens: JUDGE_MAX_TOKENS, seed: 1 },
          adapters: null,
          overflow: 'truncateMiddle',
          resumeKey: `${r.job.source}:${r.job.sourceId}`
        })
        .catch((err) => finish(() => reject(err as Error)))
    })
  }
}
