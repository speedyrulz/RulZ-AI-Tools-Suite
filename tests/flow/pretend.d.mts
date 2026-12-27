/** What one run of a kind does other than working well. */
export interface PretendPlan {
  hang?: boolean | 'once'
  child?: boolean
  crash?: 'start' | 'mid' | 'long' | true
  error?: string
  retry?: boolean
  exit?: number
  /** With STOP: it says that it cannot end its long job, or ends with 3 though that still runs. */
  stop?: 'error' | 'lie'
  /** Ends with 3 by itself, or says it is done, while its long job still runs. */
  quit?: boolean
  early?: boolean
  rubbish?: boolean
  deaf?: boolean
  badJob?: boolean
  slowStop?: number
  busyLong?: boolean
  longMs?: number
  items?: number
  verdict?: 'ok' | 'look' | 'stop'
  noResult?: boolean
  result?: (items: Record<string, unknown>[], out: string) => Record<string, unknown>[]
  problems?: { code: string; message: string }[]
  needs?: { vramMb: number; diskMb: number }
}

export interface PretendHost {
  print(line: string): void
  sleep(ms: number): Promise<void>
  inputClosed(): boolean
  plan(verb: string, kind: string): PretendPlan
  made(out: string, id: string): void
  child(): void
  lock(out: string): boolean | Promise<boolean>
  unlock(out: string): void
  long: {
    start(key: string, ms: number): void
    program(key: string): { pid: number; startedAt: number; exe: string }
    state(key: string): 'running' | 'done' | null
    stop(key: string): void
  }
}

export function pretend(argv: string[], host: PretendHost): Promise<number>
