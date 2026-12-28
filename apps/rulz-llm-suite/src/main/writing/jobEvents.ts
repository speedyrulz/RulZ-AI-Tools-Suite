// The events of a generation job, shared by the runners of Writing (runs.ts), Adventure (../adventure/runs.ts) and
// Guided (../guided/runs.ts): a status change goes out at once, streaming text and progress at most once per throttle
// gap. What a job's event holds, which jobs are kept and how a job ends is each runner's own.
import type { GenBackend } from '@shared/novelRun'
import type { WritingChat } from './runs'

/** The part of a runner's job record that the events use. */
export interface JobEventRec {
  job: { status: string }
  lastEmit: number
  timer: ReturnType<typeof setTimeout> | null
}

export interface JobEventsDeps<R extends JobEventRec> {
  now: () => number
  /** Least gap between two streaming events. */
  throttleMs: number
  /** Whether the runner still keeps the job; a dismissed one sends nothing more. */
  has: (rec: R) => boolean
  emit: (rec: R) => void
}

export class JobEvents<R extends JobEventRec> {
  constructor(private readonly deps: JobEventsDeps<R>) {}

  send(rec: R): void {
    if (rec.timer) clearTimeout(rec.timer)
    rec.timer = null
    rec.lastEmit = this.deps.now()
    this.deps.emit(rec)
  }

  /** A status change goes out at once; streaming text and progress at most once per throttle gap. */
  touch(rec: R, immediate = false): void {
    if (!this.deps.has(rec)) return
    const wait = this.deps.throttleMs - (this.deps.now() - rec.lastEmit)
    if (immediate || wait <= 0) return this.send(rec)
    if (rec.timer) return
    rec.timer = setTimeout(() => {
      rec.timer = null
      if (this.deps.has(rec)) this.send(rec)
    }, wait)
    rec.timer.unref?.()
  }

  setStatus(rec: R, status: R['job']['status'], over: Partial<R['job']> = {}): void {
    Object.assign(rec.job, over, { status })
    this.touch(rec, true)
  }
}

/** The chat service as startGeneration (@shared/novelRun) uses it. */
export function chatBackend(chat: Pick<WritingChat, 'start' | 'abort' | 'subscribe'>, newId: () => string): GenBackend {
  return {
    start: (req) => chat.start(req),
    abort: (id) => chat.abort(id),
    subscribe: (id, handler) => chat.subscribe(id, handler),
    newId
  }
}
