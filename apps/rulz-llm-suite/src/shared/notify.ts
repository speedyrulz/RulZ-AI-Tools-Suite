// Windows notifications for long jobs: where a click goes, and what the window may tell main about a job that runs in the
// window. The text and the decision to show it are main's (src/main/notify.ts).

/** The pages a notification can open; each is a page of the window (stores/app.ts). */
export type NotifyPage = 'chat' | 'writing' | 're' | 'models' | 'settings' | 'discover' | 'datasets'

export interface NotifyTarget {
  page: NotifyPage
  /** A view inside the page; absent = the page itself. */
  view?: 'compare' | 'wbench' | 'benchmark' | 'quantize' | 'engine'
  /** What to open there: a dataset run, a compare session, a writing benchmark run, or the model of a benchmark. */
  id?: string
}

/** The jobs that run in the window. Main refuses any other. */
export const WINDOW_JOBS = ['wbench'] as const
export const WINDOW_JOB_STATES = ['finished', 'failed', 'paused'] as const

/** A job in the window ended by itself. */
export interface WindowJobEnd {
  kind: (typeof WINDOW_JOBS)[number]
  state: (typeof WINDOW_JOB_STATES)[number]
  id: string
  /** The run's name ('' = none). */
  name: string
  done: number
  failed: number
  total: number
}

export interface NotifyIpcInvoke {
  'notify:job': (job: WindowJobEnd) => void
}

export interface NotifyIpcEvents {
  /** A notification was clicked. */
  'notify:open': NotifyTarget
}
